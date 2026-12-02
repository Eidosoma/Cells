"""This VM's shared JAX compilation cache for development runs and ordinary gates (D321 steps 1 & 2):
scripts/jax_cache.py, scripts/run_detached.sh --jax-cache, scripts/with_jax_cache.sh, and D321
step 2 integration in scripts/gates/gate.sh and scripts/gates/stack.sh. Host only, no JAX.

- One folder per jaxlib version and CPU: another jaxlib or another CPU's flags is another folder.
- The opt-in environment is the qualified mode (every compile written) on the CPU only.
- run_detached.sh disables the cache in every unit without --jax-cache, after the caller's --env, so
  it wins. --jax-cache gives the opt-in environment, and is refused with a visible GPU.
- with_jax_cache.sh gives one command the same environment, and refuses a visible GPU.
- The sweep removes other folders, torn entries old enough (never a young one, which may still be
  being written), and above the cap the least recently read entries down to 90% of it. It reads
  without touching an access time, only entries written since the last sweep, and a dry run
  removes nothing.
- Ordinary gates (gate.sh, stack.sh) adopt GATE_JAX_CACHE=shared by default on CPU (explicit path
  supported, cache inside OUT refused, stray entries under OUT still refused, stack bisect/restack
  propagate the exact resolved cache folder).
"""

import importlib.util
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("jax_cache", SCRIPTS / "jax_cache.py")
jc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jc)
_tg_spec = importlib.util.spec_from_file_location(
    "_gates_gate_helpers", Path(__file__).resolve().with_name("test_gates_gate.py")
)
_tg = importlib.util.module_from_spec(_tg_spec)
_tg_spec.loader.exec_module(_tg)
world = _tg.world
gate = _tg.gate
stack = _tg.stack
needs_venv = pytest.mark.skipif(not jc.PYTHON.exists(), reason="no venv-cpu (its jaxlib names the folder)")
CPUINFO = ("processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 85\n"
           "flags\t\t: fpu sse avx512f avx512_vnni\n\nprocessor\t: 1\nvendor_id\t: GenuineIntel\n")


def venv(tmp_path, version):
    meta = (tmp_path / f"venv-{version}" / "lib" / "python3.13" / "site-packages"
            / f"jaxlib-{version}.dist-info" / "METADATA")
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(f"Metadata-Version: 2.1\nName: jaxlib\nVersion: {version}\n")
    return tmp_path / f"venv-{version}" / "bin" / "python"


def test_one_folder_per_jaxlib_version_and_cpu(tmp_path):
    info, other = tmp_path / "cpuinfo", tmp_path / "cpuinfo-2"
    info.write_text(CPUINFO)
    other.write_text(CPUINFO.replace(" avx512_vnni", ""))
    one = jc.folder(tmp_path / "root", venv(tmp_path, "0.11.1"), info)
    assert one.parent == tmp_path / "root" and one.name.startswith("cpu-jaxlib0.11.1-intel-6-85-")
    assert jc.folder(tmp_path / "root", venv(tmp_path, "0.12.0"), info) != one
    assert jc.folder(tmp_path / "root", venv(tmp_path, "0.11.1"), other) != one
    assert jc.environment(one) == {
        "JAX_ENABLE_COMPILATION_CACHE": "true", "JAX_COMPILATION_CACHE_DIR": str(one),
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0", "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "", "CELLS_JAX_CACHE": str(one)}


def dry(*args, **env):
    done = subprocess.run(["bash", str(SCRIPTS / "run_detached.sh"), "t", "1G", "--dry-run", *args,
                           "--", "true"], capture_output=True, text=True, timeout=60,
                          env=dict(os.environ, **env))
    return done.returncode, done.stdout.splitlines(), done.stderr


@needs_venv
def test_run_detached_disables_the_cache_unless_a_unit_opts_in(tmp_path):
    code, argv, _ = dry("--env", "JAX_ENABLE_COMPILATION_CACHE=true", "--env", "X=1")
    sets = [a for a in argv if a.startswith("--setenv=")]
    assert code == 0 and "--setenv=X=1" in sets
    assert sets[-1] == "--setenv=JAX_ENABLE_COMPILATION_CACHE=false"  # After the caller's: it wins.
    code, argv, _ = dry("--jax-cache", CELLS_JAX_CACHE_ROOT=str(tmp_path))
    want = {f"--setenv={k}={v}" for k, v in jc.environment(jc.folder(tmp_path)).items()}
    assert code == 0 and want <= set(argv), argv
    assert "--setenv=JAX_ENABLE_COMPILATION_CACHE=false" not in argv
    assert not any(tmp_path.iterdir())  # A dry run makes no folder.
    for bad in ("CUDA_VISIBLE_DEVICES=0", "JAX_PLATFORMS=cuda"):
        code, argv, err = dry("--jax-cache", "--env", bad, CELLS_JAX_CACHE_ROOT=str(tmp_path))
        assert code == 2 and "CPU-only" in err and not argv
    code, argv, _ = dry("--jax-cache", "--env", "JAX_PLATFORMS=cpu", "--env", "CUDA_VISIBLE_DEVICES=",
                        CELLS_JAX_CACHE_ROOT=str(tmp_path))
    assert code == 0


@needs_venv
def test_with_jax_cache_gives_one_command_the_opt_in_and_refuses_a_gpu(tmp_path):
    base = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS")}
    base["CELLS_JAX_CACHE_ROOT"] = str(tmp_path)

    def wrapped(**env):
        return subprocess.run(["bash", str(SCRIPTS / "with_jax_cache.sh"), "env"], capture_output=True,
                              text=True, timeout=60, env=dict(base, **env))

    done = wrapped()
    assert done.returncode == 0, done.stderr
    seen = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    folder = jc.folder(tmp_path)
    assert {k: seen.get(k) for k in jc.environment(folder)} == jc.environment(folder)
    assert folder.is_dir()
    for bad in ({"CUDA_VISIBLE_DEVICES": "0"}, {"JAX_PLATFORMS": "gpu"}):
        done = wrapped(**bad)
        assert done.returncode == 2 and "CPU-only" in done.stderr and not done.stdout


def entry(folder, name, data, age, read_ago=None):
    """A cache entry written AGE seconds ago and last read READ_AGO seconds ago (default: AGE)."""
    path = folder / f"{name}-{'0' * 64}-cache"
    path.write_bytes(data)
    now = time.time()
    os.utime(path, (now - (age if read_ago is None else read_ago), now - age))
    return path


def test_the_sweep_keeps_one_folder_drops_torn_entries_and_caps_by_last_read(tmp_path):
    root = tmp_path / "root"
    current, other = root / "cpu-jaxlib0.11.1-intel-6-85-aaaaaaaa", root / "cpu-jaxlib0.10.0-x"
    current.mkdir(parents=True)
    other.mkdir()
    good = zlib.compress(os.urandom(4000))
    size = len(good)
    a = entry(current, "jit_a", good, 7200, read_ago=3 * 86400)
    b = entry(current, "jit_b", good, 7200, read_ago=86400)
    c = entry(current, "jit_c", good, 7200, read_ago=0)
    torn_old, torn_young = entry(current, "jit_t", good[:-9], 7200), entry(current, "jit_y", good[:-9], 5)
    atimes = {p: p.stat().st_atime_ns for p in (a, b, c)}

    dry_run = jc.sweep(root, current, cap=10**9, dry_run=True)
    assert dry_run["removed_folders"] == [other.name] and dry_run["removed_torn"] == [torn_old.name]
    assert other.is_dir() and torn_old.exists()
    report = jc.sweep(root, current, cap=10**9)
    assert not other.exists() and not torn_old.exists() and torn_young.exists()
    assert report["removed_lru"] == 0 and report["checked"] == 4
    assert {p: p.stat().st_atime_ns for p in (a, b, c)} == atimes  # Read without touching them.
    assert jc.sweep(root, current, cap=10**9, since=time.time())["checked"] == 0

    # Above the cap: the least recently read first (a, then b), down to 90% of it.
    report = jc.sweep(root, current, cap=int(2.5 * size))
    assert report["removed_lru"] == 2 and not a.exists() and not b.exists()
    assert c.exists() and torn_young.exists() and report["bytes_after"] <= 0.9 * 2.5 * size


def test_the_sweep_command_records_each_sweep_and_where_its_checks_reached(tmp_path):
    root, py = tmp_path / "root", venv(tmp_path, "0.11.1")
    folder = jc.folder(root, py)
    folder.mkdir(parents=True)
    entry(folder, "jit_a", zlib.compress(b"a" * 100), 7200)
    assert jc.main(["sweep", "--root", str(root), "--python", str(py), "--cap", "1G"]) == 0
    first = json.loads((root / "sweep.jsonl").read_text().splitlines()[-1])
    assert first["checked"] == 1 and first["entries_after"] == 1
    assert jc.main(["sweep", "--root", str(root), "--python", str(py), "--cap", "1G"]) == 0
    assert json.loads((root / "sweep.jsonl").read_text().splitlines()[-1])["checked"] == 0


def _fake_venv_python(tmp, stub_py, version="0.11.1"):
    """A fake venv layout with jaxlib dist-info metadata whose bin/python runs STUB_PY."""
    py = venv(tmp, version)
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f'#!/bin/bash\nexec "{sys.executable}" -I "{stub_py}" "$@"\n')
    py.chmod(0o755)
    return py


def test_the_gate_adopts_qualified_cpu_cache_by_default_and_with_explicit_folder(gate):
    """D321 Step 2: ordinary gates default to GATE_JAX_CACHE=shared (resolved via jax_cache.py
    folder --python PY), accept an explicit folder path, export the qualified CPU env to G1 and
    crossrev, pass --jax-cache to test_tiers.py in pre-lock and tiers, ignore ambient caller cache
    settings, refuse a cache folder inside OUT, and still reject stray cache entries under OUT."""
    tmp = gate["tmp"]
    fake_py = _fake_venv_python(tmp, tmp / "stub.py", "0.11.1")
    cache_root = tmp / "jax-root"
    expected_shared = jc.folder(cache_root, fake_py)
    rogue = tmp / "ambient-rogue"
    env_log = tmp / "shared-env.jsonl"
    out_shared = tmp / "out-shared"

    # 1. Default GATE_JAX_CACHE=shared (unset in caller) with CELLS_JAX_CACHE_ROOT and fake venv PY.
    code, _, log = _tg.run_gate(
        gate, out_shared, PY=str(fake_py), CELLS_JAX_CACHE_ROOT=str(cache_root),
        STUB_ENV_LOG=str(env_log), JAX_ENABLE_COMPILATION_CACHE="false",
        JAX_COMPILATION_CACHE_DIR=str(rogue), JAX_COMPILATION_CACHE_MAX_SIZE="99")
    assert code == 0, log
    assert expected_shared.is_dir() and not rogue.exists()
    assert f"enabled on CPU (qualified shared folder {expected_shared}; D321 step 2)" in log
    for stage in ("the pre-lock tests", "crossrev", "the tiers", "G1"):
        assert f"cold check after {stage}: " in log, stage
    records = [json.loads(line) for line in env_log.read_text().splitlines()]
    want_env = {
        "JAX_ENABLE_COMPILATION_CACHE": "true",
        "JAX_COMPILATION_CACHE_DIR": str(expected_shared),
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
        "JAX_COMPILATION_CACHE_MAX_SIZE": None,
        "CELLS_JAX_CACHE": str(expected_shared),
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    tier_calls = [r for r in records if r["argv"][:2] == ["scripts/test_tiers.py", "run"]]
    save_calls = [r for r in records if r["argv"][:2] == ["validation/results_baseline.py", "save"]]
    xrev_calls = [r for r in records if r["argv"][:1] == ["-m"] and r["argv"][1] != "pytest"]
    assert len(tier_calls) == 2 and save_calls and xrev_calls, records
    for rec in tier_calls + save_calls + xrev_calls:
        assert rec["env"] == want_env, rec
    for rec in tier_calls:
        i = rec["argv"].index("--jax-cache")
        assert rec["argv"][i + 1] == str(expected_shared), rec
    assert json.loads((out_shared / "prelock" / "tests" / "run.json").read_text())[
        "jax_compilation_cache"] == str(expected_shared)
    assert json.loads((out_shared / "tiers-1+2" / "run.json").read_text())[
        "jax_compilation_cache"] == str(expected_shared)
    cfg = (out_shared / "config.env").read_text()
    assert "GATE_JAX_CACHE=shared\n" in cfg and f"JAX_CACHE_DIR={expected_shared}\n" in cfg

    # 2. Explicit GATE_JAX_CACHE=<dir> works even with cache entries already present in <dir>.
    explicit = tmp / "explicit-jax-cache"
    explicit.mkdir()
    (explicit / ("jit_existing-" + "a" * 64 + "-cache")).write_bytes(b"cached")
    env_log2 = tmp / "explicit-env.jsonl"
    out_explicit = tmp / "out-explicit"
    code2, _, log2 = _tg.run_gate(
        gate, out_explicit, CHECKS="tiers g1", GATE_JAX_CACHE=str(explicit),
        STUB_ENV_LOG=str(env_log2))
    assert code2 == 0, log2
    assert f"enabled on CPU (explicit folder {explicit}; D321 step 2)" in log2
    recs2 = [json.loads(line) for line in env_log2.read_text().splitlines()]
    tiers2 = [r for r in recs2 if r["argv"][:2] == ["scripts/test_tiers.py", "run"]]
    assert len(tiers2) == 2 and all(
        r["argv"][r["argv"].index("--jax-cache") + 1] == str(explicit) for r in tiers2)
    saves2 = [r for r in recs2 if r["argv"][:2] == ["validation/results_baseline.py", "save"]]
    assert saves2 and all(r["env"]["JAX_COMPILATION_CACHE_DIR"] == str(explicit) for r in saves2)

    # 3. Stray cache entry under OUT is STILL refused while running warm.
    (gate["head"] / "jax_entry.txt").write_text("prelock")
    out_stray = tmp / "out-warm-stray"
    code3, _, log3 = _tg.run_gate(gate, out_stray, PRELOCK_ONLY="1", GATE_JAX_CACHE=str(explicit))
    assert code3 == 1, log3
    assert "JAX compilation cache entries appeared after the pre-lock tests (the cold check)" in log3
    assert _tg.steps.stack_failure(out_stray)["stage"] is None
    (gate["head"] / "jax_entry.txt").unlink()

    # 4. GATE_JAX_CACHE inside OUT is refused before running anything.
    out_bad = tmp / "out-bad-cache"
    done = subprocess.run(
        ["bash", str(_tg.GATE), str(gate["head"]), str(gate["base"]), str(out_bad)],
        env=_tg.clean_env(gate["envs"], GATE_JAX_CACHE=str(out_bad / "inside")),
        capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "must not be inside OUT" in done.stderr


def test_stack_propagates_jax_cache_to_gate_bisect_and_restack(stack):
    """D321 Step 2 in stack.sh: GATE_JAX_CACHE propagates to gate.sh, OUT/gate/config.env records
    JAX_CACHE_DIR, bisect reruns apply the exact same cache setting, and restack inherits it."""
    heads = [_tg.add_head(stack, "h1", _tg.H1),
             _tg.add_head(stack, "h2", {"fail.txt": "tests/unit/test_other.py\n"}),
             _tg.add_head(stack, "h3", {"docs/h3.md": "three\n"})]
    declared = [{"name": f"h{k}", "rev": rev} for k, rev in enumerate(heads, 1)]
    declared[0]["additions_from"] = ["tests/unit/test_h1.py"]
    cache_dir = stack["tmp"] / "stack-jax-cache"
    env_log = stack["tmp"] / "stack-env.jsonl"
    code, _, out, doc = _tg.run_stack(
        stack, declared, name="warm-stack", RESTACK="1",
        GATE_JAX_CACHE=str(cache_dir), STUB_ENV_LOG=str(env_log))
    log = (out / "stack.log").read_text()
    assert code == 1 and doc["failure"]["stage"] == "tiers", log
    assert doc["bisect"]["blamed_heads"] == [2], log
    assert doc["restack"]["without"] == ["h2"] and doc["restack"]["done"] == "0", log
    assert f"JAX_CACHE_DIR={cache_dir}\n" in (out / "gate" / "config.env").read_text()
    assert f"JAX_CACHE_DIR={cache_dir}\n" in (out / "restack" / "gate" / "config.env").read_text()
    assert f"jax_cache {cache_dir}" in log
    assert "cold check after the bisect:" in log
    records = [json.loads(line) for line in env_log.read_text().splitlines()]
    bisect_tiers = [
        r for r in records
        if r["argv"][:2] == ["scripts/test_tiers.py", "run"]
        and "/bisect/" in r["argv"][r["argv"].index("--out") + 1]
    ]
    restack_tiers = [
        r for r in records
        if r["argv"][:2] == ["scripts/test_tiers.py", "run"]
        and "/restack/gate/" in r["argv"][r["argv"].index("--out") + 1]
    ]
    assert len(bisect_tiers) == 2 and len(restack_tiers) == 2, records
    for rec in bisect_tiers + restack_tiers:
        assert rec["argv"][rec["argv"].index("--jax-cache") + 1] == str(cache_dir), rec
        assert rec["env"]["JAX_ENABLE_COMPILATION_CACHE"] == "true", rec
        assert rec["env"]["JAX_COMPILATION_CACHE_DIR"] == str(cache_dir), rec
        assert rec["env"]["CELLS_JAX_CACHE"] == str(cache_dir), rec
