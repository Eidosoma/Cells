"""One BLAS thread for every run (D190; execution/blas_threads.py).

`import cells` loads scipy's LAPACK (jaxlib's) and sets every loaded BLAS to 1 thread. Each run
entry point pins again and reads the count back, refusing the run if any loaded BLAS is not at 1,
which is the failure the read-back exists for: a library the limit does not reach. Planted here as
threadpoolctl reporting a library still at 4 threads after the entry's pin, it is refused at each
of the five run paths' entry points, before any work. The run manifest records each loaded
library's version, kernel architecture and thread count as threadpoolctl reads them: after a run,
both OpenBLAS builds at 1 thread, and a planted further library appears in the record, so the
record is read, not written from a fixed list.
"""

import json
import os
from pathlib import Path

import pytest
import threadpoolctl

from cells.definitions.specs import ConfigError, load_spec
from cells.execution import blas_threads
from cells.execution.batch import BatchSpec, WorldSpec, run_batch
from cells.execution.batch_windows import iter_batch_windows, run_batch_windowed
from cells.execution.runner import run
from cells.execution.vector_windows import iter_vector_windows, run_vector_windowed
from cells.execution.windows import WindowPolicy, iter_windows, run_windowed
from cells.records.io import write_run

ROOT = Path(__file__).resolve().parents[2]
POLICY = WindowPolicy(5, "checkpoints")


def spec():
    return load_spec(ROOT / "configs/reaction_transport_single.json")


def batch():
    return BatchSpec((WorldSpec(1, spec()),), 1, 10**6, 2**31)


ENTRIES = {
    "run": lambda: run(spec()),
    "run_windowed": lambda: run_windowed(spec(), POLICY),
    "iter_windows": lambda: iter_windows(spec(), POLICY),
    "run_batch": lambda: run_batch(batch()),
    "run_batch_windowed": lambda: run_batch_windowed(batch(), POLICY),
    "iter_batch_windows": lambda: iter_batch_windows(batch(), POLICY),
    "run_vector_windowed": lambda: run_vector_windowed(batch(), POLICY),
    "iter_vector_windows": lambda: iter_vector_windows(batch(), POLICY),
}


def with_library(info, **planted):
    """threadpoolctl's info with one more BLAS library, `planted` over a copy of the first."""
    first = next(i for i in info if i.get("user_api") == "blas")
    return [*info, dict(first, prefix="planted", version="0.0.planted", **planted)]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_library_left_above_one_thread_after_the_pin_is_refused_at_entry(entry, monkeypatch):
    real = threadpoolctl.threadpool_info
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info", lambda: with_library(real(), num_threads=4)
    )
    with pytest.raises(ConfigError, match=r"D190.*0\.0\.planted"):
        ENTRIES[entry]()
    monkeypatch.undo()
    assert all(lib["num_threads"] == 1 for lib in blas_threads.require_pinned(entry))


def test_the_run_manifest_records_each_library_as_read(tmp_path, monkeypatch):
    write_run(tmp_path / "run", run(spec()))
    record = json.loads((tmp_path / "run" / "manifest.json").read_text())["blas"]
    assert record["threadpoolctl"] == threadpoolctl.__version__
    libraries = record["libraries"]
    assert libraries == blas_threads.libraries() and len(libraries) >= 2  # numpy's and scipy's.
    for lib in libraries:
        assert lib["num_threads"] == 1 and lib["version"] and lib["architecture"], lib
    real = threadpoolctl.threadpool_info
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info", lambda: with_library(real(), num_threads=1)
    )
    write_run(tmp_path / "planted", run(spec()))
    manifest = json.loads((tmp_path / "planted" / "manifest.json").read_text())
    versions = [lib["version"] for lib in manifest["blas"]["libraries"]]
    assert versions[-1] == "0.0.planted" and len(versions) == len(libraries) + 1


def test_verify_pinned_caches_handles_detects_unpinned_and_fails_closed(monkeypatch):
    """Item 5 #6: verify_pinned checks live C thread counts on cached BLAS handles without
    re-scanning /proc/self/maps, re-pins if thread counts rise, and fails closed on patches."""
    first = blas_threads.verify_pinned("unit-first")
    assert first == blas_threads.libraries() and all(lib["num_threads"] == 1 for lib in first)
    assert blas_threads._CACHED_BLAS_CONTROLLERS
    # Fast-path verification matches full libraries() identically.
    second = blas_threads.verify_pinned("unit-second")
    assert second == first
    # Live unpinning (when >= 2 CPUs are available) is caught via C get_num_threads() and re-pinned.
    if len(os.sched_getaffinity(0)) >= 2:
        threadpoolctl.threadpool_limits(limits=2, user_api="blas")
        try:
            assert any(lib["num_threads"] != 1 for lib in blas_threads.libraries())
            repinned = blas_threads.verify_pinned("unit-repin")
            assert all(lib["num_threads"] == 1 for lib in repinned)
            assert all(lib["num_threads"] == 1 for lib in blas_threads.libraries())
        finally:
            blas_threads.pin()
    # Monkeypatching threadpool_info forces full fail-closed verification.
    real_info = threadpoolctl.threadpool_info
    with monkeypatch.context() as patch:
        patch.setattr(
            threadpoolctl, "threadpool_info", lambda: with_library(real_info(), num_threads=4)
        )
        with pytest.raises(ConfigError, match=r"D190.*0\.0\.planted"):
            blas_threads.verify_pinned("unit-planted")
    # Monkeypatching blas_threads.require_pinned is respected by verify_pinned.
    seen = []
    with monkeypatch.context() as patch:
        patch.setattr(
            blas_threads,
            "require_pinned",
            lambda where: seen.append(where) or first,
        )
        assert blas_threads.verify_pinned("unit-hook") == first
    assert seen == ["unit-hook"]

    # Round 2 regression (D190): @functools.wraps around threadpool_info preserves __module__ and
    # __name__ but must NEVER stay on the cached fast path; a planted 4-thread library must refuse.
    import functools

    real_info = threadpoolctl.threadpool_info

    @functools.wraps(real_info)
    def wrapped_bad_info():
        return [{**entry, "num_threads": 4} for entry in real_info()]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(threadpoolctl, "threadpool_info", wrapped_bad_info)
        with pytest.raises(ConfigError, match="D190"):
            blas_threads.verify_pinned("unit-wrapped-d190")

    # Fail closed to unpatched require_pinned when _dl_generation reports unsupported (None).
    assert blas_threads.verify_pinned("unit-warm-dlgen") == first
    assert blas_threads._CACHED_DL_GENERATION is not None
    dlgen_calls = []
    with monkeypatch.context() as patch:
        patch.setattr(blas_threads, "_dl_generation", lambda: dlgen_calls.append(1) or None)
        assert blas_threads.verify_pinned("unit-no-dlgen") == first
    assert len(dlgen_calls) == 2
    assert blas_threads._CACHED_BLAS_CONTROLLERS is None
    assert blas_threads._CACHED_TCTL_IDENTITY is None
    assert blas_threads._CACHED_DL_GENERATION is None


def test_verify_pinned_detects_newly_dlopened_openblas_library(tmp_path):
    """Finding 15 regression: caching NumPy/SciPy OpenBLAS handles must still detect a later
    dlopen'd third OpenBLAS library set to 3 threads and restore all loaded libraries to 1."""
    import subprocess
    import sys

    script = """
import ctypes, json, os, shutil, sys
import threadpoolctl
from cells.execution import blas_threads

first = blas_threads.verify_pinned("dlopen-first")
assert blas_threads._CACHED_BLAS_CONTROLLERS and blas_threads._CACHED_DL_GENERATION is not None
openblas_path = next(
    i["filepath"] for i in threadpoolctl.threadpool_info() if i.get("user_api") == "blas"
)
dup_path = os.path.join(sys.argv[1], "libopenblas_third_test.so")
shutil.copy2(openblas_path, dup_path)
lib3 = ctypes.CDLL(dup_path)
for lc in threadpoolctl.ThreadpoolController().lib_controllers:
    if lc.filepath == dup_path:
        lc.set_num_threads(3)
live_before = [lib["num_threads"] for lib in blas_threads.libraries()]
checked = [lib["num_threads"] for lib in blas_threads.verify_pinned("dlopen-after")]
live_after = [lib["num_threads"] for lib in blas_threads.libraries()]
print(json.dumps({
    "initial_count": len(first),
    "live_before": live_before,
    "checked": checked,
    "live_after": live_after,
}))
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(out["live_before"]) == out["initial_count"] + 1
    assert 3 in out["live_before"], out
    assert out["checked"] == [1] * len(out["live_before"]), out
    assert out["live_after"] == [1] * len(out["live_before"]), out
