"""Checkpoint continuity end to end, through admit.py and the loader (design section 10, 4 and 8).

Scratch copies of src/cells in tmp_path, never trees under /mnt/workspaces:
- S0, an unchanged copy, runs the first consumer's cohort uninterrupted (dev_run.py: the
  probe-5 cohort, five rounds of 8 steps) and writes a snapshot after each round. The
  checkpoint is the one after round 1 (step 8): both worlds' next events and the next
  observation are still ahead.
- Each S1 variant is the same copy with one edit, ported from the design's probe patches with
  a count-equals-one check, and is admitted or refused by admit.py propose:

  | Variant  | Edit                                                       | Outcome        |
  | -------- | ---------------------------------------------------------- | -------------- |
  | host     | a phase helper; a host attribute of vector_windows._Round   | admitted       |
  | benign   | a DEBUG phase marker per round in the driving loop          | admitted       |
  | comment  | docstring and comment edits inside traced model code        | admitted       |
  | ulp      | the driving loop feeds round 2 a pump table one ulp lower   | refused by O   |
  | builder  | _Round raises later rounds' pump table by 1e-6              | refused by B   |
  | program  | an optimization barrier on dt in the composite step         | refused by P   |
  | constant | the device-check constant arrays one ulp up                 | refused (P, B) |
  | binding  | control_values one ulp lower on the pump table              | refused by B   |
  | observer | one ulp on every floating observation column but times      | refused by H   |
  | missing  | no _Round in core/vector_windows (renamed)                  | cannot decide  |

- GPU definitions (section 13.4): the same cohort as GPU definitions, a step-0 snapshot
  written under S0 with the probe's device patch (a test artifact: its "gpu" runtime describes
  the CPU). The host variant is admitted with the patch noted, its to runtime the checkpoint's,
  and the record loads in the host tree's process with the device patched; the program variant
  is refused on both lowerings, the native and the cuda one.

- The host variant's record admits the resume through batch_io.load_batch_snapshot; the
  resumed run is bitwise equal to the uninterrupted run at every round, and verify_run.py
  passes. The same record is refused under another tree, and a tampered run fails
  verify_run.py.

S0's own probe outputs depend only on S0, the checkpoint, the policy and the probe, so an
injected launcher computes them once. Slow: about seven compiles of the vector window, and
twelve probe processes; run it deliberately, not as a gate.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from validation.continuity import admit

ROOT = Path(__file__).resolve().parents[2]
WINDOW = ["--window-steps", "8", "--recording", "checkpoints"]
APPEND = None  # An edit that appends to its file.
EDITS = {
    "host": [
        ("execution/phases.py", APPEND, '\n\ndef acceptance_note():\n    return "host only"\n'),
        (
            "execution/vector_windows.py",
            "        self.seconds = perf_counter() - tick\n",
            "        self.seconds = perf_counter() - tick\n"
            "        self.host_note = worlds  # Acceptance-test edit: host only.\n",
        ),
    ],
    "comment": [  # The design's comment-edit.patch: lines move inside traced code.
        (
            "models/pump_composite.py",
            '        """The composite step (module docstring); RK4 for an empty tableau."""\n',
            '        """The composite step (module docstring); RK4 for an empty tableau.\n\n'
            "        Acceptance-test edit: a longer docstring, which moves every later line.\n"
            '        """\n'
            "        # Acceptance-test edit: a comment line inside traced code.\n",
        ),
        (
            "models/surface_tissue.py",
            "def capacitor_change(state, p, *, xp):\n",
            "# Acceptance-test edit: a comment above traced code.\n\n\n"
            "def capacitor_change(state, p, *, xp):\n",
        ),
    ],
    "benign": [
        (
            "execution/vector_windows.py",
            "        following = _Round(plan, grids, starts, ids, current.stops, False)\n",
            "        following = _Round(plan, grids, starts, ids, current.stops, False)\n"
            '        phases.detail("acceptance.round", index=round_index + 1)  # Host only.\n',
        )
    ],
    "ulp": [
        (
            "execution/vector_windows.py",
            "        following = _Round(plan, grids, starts, ids, current.stops, False)\n",
            "        following = _Round(plan, grids, starts, ids, current.stops, False)\n"
            "        moved = following.arrays[2]._replace(\n"
            "            pump=np.nextafter(following.arrays[2].pump, 0.0)\n"
            "        )  # Acceptance-test edit: the loop's own control, one ulp.\n"
            "        following.arrays = (*following.arrays[:2], moved, *following.arrays[3:])\n",
        )
    ],
    "builder": [
        (
            "execution/vector_windows.py",
            "        self.arrays = (steps, counts, _stack(tables), index, slots, origin)\n",
            "        table = _stack(tables)\n"
            "        if not first_round:  # Acceptance-test edit: pump controls 1e-6 higher.\n"
            "            table = table._replace(pump=table.pump * (1.0 + 1e-6))\n"
            "        self.arrays = (steps, counts, table, index, slots, origin)\n",
        )
    ],
    "program": [
        (
            "models/pump_composite.py",
            '        """The composite step (module docstring); RK4 for an empty tableau."""\n',
            '        """The composite step (module docstring); RK4 for an empty tableau."""\n'
            "        dt = jax.lax.optimization_barrier(dt)  # Acceptance-test edit: program.\n",
        )
    ],
    "constant": [
        (
            "models/pump_composite.py",
            "    device_check_constants = staticmethod(pump3.device_check_constants)\n",
            "    @staticmethod\n"
            "    def device_check_constants(spec):  # Acceptance-test edit: arrays one ulp up.\n"
            "        return jax.tree.map(  # A scalar would print in the jaxpr text: arrays only.\n"
            "            lambda v: np.nextafter(np.asarray(v), np.inf) if np.ndim(v) else v,\n"
            "            pump3.device_check_constants(spec),\n"
            "        )\n",
        )
    ],
    "binding": [
        (
            "execution/schedule.py",
            "        return _replacement_control_values(spec, times)\n",
            "        table = _replacement_control_values(spec, times)  # Acceptance-test edit:\n"
            "        return table._replace(pump=np.nextafter(table.pump, 0.0))  # one ulp.\n",
        )
    ],
    "observer": [
        (
            "models/pump_composite.py",
            "            row = {k: v[0] for k, v in vars(observed).items()}\n",
            "            row = {k: v[0] for k, v in vars(observed).items()}\n"
            "            for k in row:  # Acceptance-test edit: an observer change, host only.\n"
            '                if k != "times" and np.issubdtype(np.asarray(row[k]).dtype, '
            "np.floating):\n"
            "                    row[k] = row[k] * (1.0 + 2.0**-52)\n",
        )
    ],
}


def writable_copy(source, target):
    """copytree, then owner-writable: a run from a frozen snapshot copies its read-only modes, and
    every variant edits its copy (the tier-3 refreeze, 18 November 2026)."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    for folder, dirs, files in os.walk(target):
        for name in [*dirs, *files]:
            path = Path(folder) / name
            os.chmod(path, os.stat(path).st_mode | 0o200)
    os.chmod(target, os.stat(target).st_mode | 0o200)


def edit(path, text):
    """Write an edit and read it back: the variant runs only what was really written."""
    path.write_text(text)
    assert path.read_text() == text, (path, "the edit did not take")


def tree(base, name, edits=()):
    """A scratch source root holding a copy of this checkout's src/cells, edited."""
    target = base / name
    writable_copy(ROOT / "src" / "cells", target / "src" / "cells")
    for relative, old, new in edits:
        path = target / "src" / "cells" / relative
        text = path.read_text()
        if old is APPEND:
            text += new
        else:
            assert text.count(old) == 1, (name, relative, "the edit's anchor moved")
            text = text.replace(old, new)
        edit(path, text)
    return target


def test_a_read_only_source_is_copied_writable_and_edited(tmp_path):
    """The plant: a read-only tree, as in a frozen snapshot. Its copy takes the edit, read back,
    while the source keeps its bytes and its modes."""
    source = tmp_path / "frozen" / "cells"
    (source / "execution").mkdir(parents=True)
    module = source / "execution" / "vector_windows.py"
    module.write_text("class _Round:\n    pass\n")
    for path in (module, source / "execution", source):
        os.chmod(path, 0o444 if path.is_file() else 0o555)
    try:
        if os.geteuid() != 0:
            with pytest.raises(PermissionError):
                module.write_text("planted")  # The plant holds: a plain write is refused.
        writable_copy(source, tmp_path / "copy" / "cells")
        copied = tmp_path / "copy" / "cells" / "execution" / "vector_windows.py"
        edit(copied, copied.read_text().replace("_Round", "_RoundBuilder"))
        assert "class _RoundBuilder:" in copied.read_text()
        assert module.read_text() == "class _Round:\n    pass\n"
        assert not os.access(module, os.W_OK) or os.geteuid() == 0
    finally:
        for path in (source, source / "execution", module):
            os.chmod(path, 0o755 if path.is_dir() else 0o644)


def run_tool(module, *args, source):
    env = dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
        PYTHONPATH=f"{source / 'src'}:{ROOT}",
        JAX_PLATFORMS="cpu",
        PYTHONDONTWRITEBYTECODE="1",
    )  # The runtime identity's environment fields pass through, as admit.py passes them.
    env.update({k: os.environ[k] for k in admit.ENVIRONMENT if k in os.environ})
    return subprocess.run(
        [sys.executable, "-B", "-m", f"validation.continuity.{module}", *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
    )


class Launcher:
    """admit.py's subprocess launcher; S0's outputs are computed once and copied."""

    def __init__(self, s0):
        self.s0, self.cache = str(s0 / "src"), {}

    def __call__(self, command, env, log, label, args):
        out = Path(command[command.index("--out") + 1])
        key = (command[command.index("--checkpoint") + 1], command[command.index("--parts") + 1])
        if env["PYTHONPATH"].startswith(self.s0 + ":") and key in self.cache:
            shutil.copytree(self.cache[key][0], out)
            shutil.copy(self.cache[key][1], log)
            return 0
        code = admit.launch_subprocess(command, env, log, label, args)
        if env["PYTHONPATH"].startswith(self.s0 + ":"):
            self.cache[key] = (out, log)
        return code


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("continuity")
    s0 = tree(base, "s0")
    done = run_tool("dev_run", "cohort", "--out", base / "cohort.json", source=s0)
    assert done.returncode == 0, done.stderr
    done = run_tool(
        "dev_run", "run", "--batch", base / "cohort.json", "--out", base / "run0", *WINDOW,
        source=s0,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return dict(base=base, s0=s0, launcher=Launcher(s0), run0=base / "run0")


def admission(world, s1, out, checkpoint=None, run=None):
    """admit.py propose's arguments: by default the checkpoint after round 1, S0 against s1."""
    argv = [
        "propose",
        "--checkpoint", checkpoint or world["run0"] / "snapshots" / "round-000001",
        "--checkpoint-run", run or world["run0"],
        "--from-tree", world["s0"],
        "--to-tree", s1,
        "--out", out,
        *WINDOW,
        "--tool-root", ROOT,
    ]  # fmt: skip
    return admit.arguments([str(a) for a in argv])


def propose(world, name, edits=None, checkpoint=None, run=None):
    s1 = tree(world["base"], name, EDITS.get(edits or name, ()))
    out = world["base"] / f"run-{name}" / "continuity"
    code = admit.propose(admission(world, s1, out, checkpoint, run), launcher=world["launcher"])
    verdict = json.loads((out / ("proposed.json" if code == 0 else "refusal.json")).read_text())
    return code, verdict, s1, out


# A qualified GPU-definition composite cohort snapshot written on this CPU host, as the probe runs
# it: the device patched (section 13.4). A test artifact: its manifest's "gpu" runtime describes
# the CPU. Uses cells.model.resolved_pump_composite@1 under dense @2 (GPU-qualified with
# --xla_gpu_deterministic_ops=true; docs/GPU_DEVICE_CHECKS_QUALIFICATION.md).
GPU_FLAG = "--xla_gpu_deterministic_ops=true"
GPU_CHECKPOINT = (
    "import sys\n"
    "from validation.continuity import probe\n"
    "probe.patch_execution_device()\n"
    "from cells.definitions.specs import parse_spec\n"
    "from cells.execution.batch import BatchSpec, WorldSpec\n"
    "from cells.execution.state import initialise\n"
    "from cells.records.batch_io import write_batch_snapshot\n"
    "from validation.gap_junction_tissue import neither\n"
    "dt = neither.step(1e-13, 2)\n"
    "obs = [k * dt for k in (0, 12, 24, 36, 40)]\n"
    "worlds = []\n"
    "for i, d in enumerate((1e-13, 5e-14), start=1):\n"
    "    raw = neither.coupled_world(d, neither.STAGE1_END_UNITS, end=40 * dt, dt=dt, shape='line')\n"
    "    raw['execution'].update(\n"
    "        backend='gpu',\n"
    "        field_solver='cells.solver.capacitive_reduction_gauged_damped_newton@2',\n"
    "    )\n"
    "    raw['experiment']['observation_times'] = obs\n"
    "    worlds.append(WorldSpec(i, parse_spec(raw)))\n"
    "spec = BatchSpec(tuple(worlds), 2, 10**6, 2**31)\n"
    "write_batch_snapshot(sys.argv[1], spec, {w.world_id: initialise(w.simulation)\n"
    "                                         for w in spec.worlds})\n"
)
# The admitted record's load, in a process of the resuming tree with the device patched.
GPU_LOAD = (
    "import sys\n"
    "from validation.continuity import probe\n"
    "probe.patch_execution_device()\n"
    "from cells.execution import continuity\n"
    "from cells.records.batch_io import load_batch_snapshot\n"
    "request = continuity.Request(sys.argv[2], path='vector_windows',\n"
    "                             policy={'window_steps': 8, 'recording': 'checkpoints'})\n"
    "saved = load_batch_snapshot(sys.argv[1], continuity=request)\n"
    "print(saved.admission.case, saved.spec.worlds[0].simulation.execution.backend)\n"
)


def run_code(code, *args, source, extra_env=None):
    env = dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
        PYTHONPATH=f"{source / 'src'}:{ROOT}",
        JAX_PLATFORMS="cpu",
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.update({k: os.environ[k] for k in admit.ENVIRONMENT if k in os.environ})
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-B", "-c", code, *map(str, args)], env=env, capture_output=True, text=True
    )


@pytest.fixture(scope="module")
def gpu(world):
    """A step-0 qualified GPU cohort (observations ahead), written under S0 with the patch."""
    checkpoint = world["base"] / "gpu-run0" / "snapshot"
    done = run_code(GPU_CHECKPOINT, checkpoint, source=world["s0"], extra_env={"XLA_FLAGS": GPU_FLAG})
    assert done.returncode == 0, done.stderr
    manifest = world["base"] / "gpu-run0" / "manifest.json"
    manifest.write_text(json.dumps({"provenance": {"operation": "fresh"}}))
    return dict(checkpoint=checkpoint, run=manifest.parent)


def test_host_only_edits_are_admitted_and_resume_bitwise(world):
    code, proposed, s1, out = propose(world, "host")
    assert code == 0
    assert proposed["changed_files"] == ["execution/phases.py", "execution/vector_windows.py"]
    assert proposed["scope"]["horizon_rounds"] == 4 and proposed["scope"]["overlap_rounds"] == 2
    done = run_tool(
        "admit", "finalise", "--proposed", out / "proposed.json",
        "--admitted-by", "test suite", "--role", "test",
        source=s1,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    run = out.parent
    checkpoint = world["run0"] / "snapshots" / "round-000001"
    done = run_tool(
        "dev_run", "resume", "--snapshot", checkpoint, "--checkpoint-run", world["run0"],
        "--out", run, *WINDOW, "--continuity", out / "record.json",
        source=s1,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    done = run_tool(
        "dev_run", "compare", world["run0"], run, "--out", world["base"] / "host-compare.json",
        source=s1,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr  # Bitwise equal at every round.
    report = world["base"] / "host-verify.json"
    done = run_tool("verify_run", run, "--out", report, source=s1)
    assert done.returncode == 0, done.stdout
    assert json.loads(report.read_text())["verdict"] == "verified"
    # A tampered run fails the check of its schedule.
    tampered = world["base"] / "tampered"
    shutil.copytree(run, tampered)
    lines = (tampered / "windows.jsonl").read_text().splitlines()
    (tampered / "windows.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    done = run_tool("verify_run", tampered, source=s1)
    assert done.returncode == 1 and "run.files" in done.stdout
    world["host_record"] = out / "record.json"


def test_the_record_is_refused_under_any_other_tree(world):
    """In this process (this checkout, S0's source) the host record binds nothing."""
    from cells.definitions.specs import ConfigError
    from cells.execution import continuity
    from cells.records.batch_io import load_batch_snapshot

    checkpoint = world["run0"] / "snapshots" / "round-000001"
    assert load_batch_snapshot(checkpoint).admission is None  # Same source: no record needed.
    record = world.get("host_record")
    if record is None:
        pytest.skip("needs the host variant's record")
    request = continuity.Request(
        record, path="vector_windows", policy={"window_steps": 8, "recording": "checkpoints"}
    )
    with pytest.raises(ConfigError, match="to source is not this installation's"):
        load_batch_snapshot(checkpoint, continuity=request)


def test_a_benign_loop_edit_is_admitted(world):
    code, proposed, _, _ = propose(world, "benign")
    assert code == 0, proposed.get("reason")
    assert proposed["changed_files"] == ["execution/vector_windows.py"]


def test_comment_and_docstring_edits_in_traced_code_are_admitted(world):
    """Neither jaxpr text nor StableHLO carries source positions (design probe 3b)."""
    code, proposed, _, _ = propose(world, "comment")
    assert code == 0, proposed.get("reason")
    assert proposed["changed_files"] == ["models/pump_composite.py", "models/surface_tissue.py"]


def test_a_one_ulp_loop_control_is_refused_by_the_overlap_arguments(world):
    code, refusal, _, _ = propose(world, "ulp")
    assert code == 2
    comparison = refusal["comparison"]
    assert all(comparison[p]["identical"] for p in ("P0", "P", "B", "H", "texts"))
    checks = comparison["O"]["checks"]
    assert not checks["arguments_identical"] and not checks["arguments_equal_own_rounds_S1"]
    assert checks["arguments_equal_own_rounds_S0"]


@pytest.mark.parametrize(
    ("name", "differ", "same"),
    [
        ("builder", {"B"}, {"P0", "P", "H", "texts"}),  # Later rounds only.
        ("program", {"P0", "P", "texts"}, {"B", "H"}),
        # The texts do not carry a closed-over array's values; its digests and bindings do.
        # (A scalar constant prints as a literal, so the edit leaves the scalar alone.)
        ("constant", {"P0", "P", "B"}, {"H", "texts"}),
        ("binding", {"P0", "B"}, {"P", "H", "texts"}),
        ("observer", {"H"}, {"P0", "P", "B", "texts"}),
    ],
)
def test_an_edit_reaching_the_run_is_refused_before_the_overlap(world, name, differ, same):
    code, refusal, _, out = propose(world, name)
    assert code == 2
    comparison = refusal["comparison"]
    differing = {p for p, row in comparison.items() if not row["identical"]}
    assert differ <= differing and not same & differing, differing
    assert comparison["first_round_equals_P0_S1"]["identical"]  # Its own builders, as captured.
    assert not (out / "overlap-s1").exists()  # O is not run once P, B or H refuses.


def test_a_tree_without_an_entry_point_cannot_decide(world):
    s1 = tree(world["base"], "missing")
    path = s1 / "src" / "cells" / "execution" / "vector_windows.py"
    text = path.read_text()
    assert text.count("_Round(") == 2 and text.count("class _Round:") == 1
    edit(path, text.replace("_Round", "_RoundBuilder"))
    out = world["base"] / "run-missing" / "continuity"
    assert admit.propose(admission(world, s1, out), launcher=world["launcher"]) == 3
    refusal = json.loads((out / "refusal.json").read_text())
    assert refusal["verdict"] == "cannot_decide"
    assert "cells.execution.vector_windows._Round" in refusal["reason"]


def test_a_gpu_checkpoint_is_admitted_with_the_patch_noted(world, gpu, monkeypatch):
    """Section 13.4: probed on the CPU host with no GPU; the record notes the patch."""
    monkeypatch.setenv("XLA_FLAGS", GPU_FLAG)
    code, proposed, s1, out = propose(
        world, "gpu-host", "host", checkpoint=gpu["checkpoint"], run=gpu["run"]
    )
    assert code == 0, proposed.get("reason")
    patch = proposed["probe"]["execution_device"]
    assert patch["backend"] == "gpu" and patch["lowering_platforms"] == ["cpu", "cuda"]
    manifest = json.loads((gpu["checkpoint"] / "manifest.json").read_text())
    assert proposed["to"]["runtime"] == manifest["runtime"]  # The checkpoint's, cells_version too.
    assert "gpu" in proposed["to"]["runtime"] and "gpu" not in proposed["probe"]["runtime"]
    for side in ("probe-s0", "probe-s1"):
        summary = json.loads((out / side / "summary.json").read_text())
        assert summary["execution_device"] == patch
        assert summary["P0"]["program"]["cuda_stablehlo_chars"] > 0  # The program the GPU runs.
    assert any("cuda cross-lowering" in line for line in proposed["residual"])
    done = run_tool(
        "admit", "finalise", "--proposed", out / "proposed.json",
        "--admitted-by", "test suite", "--role", "test",
        source=s1,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    done = run_code(GPU_LOAD, gpu["checkpoint"], out / "record.json", source=s1)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["identical_programs", "gpu"]


def test_a_gpu_program_edit_is_refused_on_both_lowerings(world, gpu, monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", GPU_FLAG)
    code, refusal, _, out = propose(
        world, "gpu-program", "program", checkpoint=gpu["checkpoint"], run=gpu["run"]
    )
    assert code == 2
    texts = refusal["comparison"]["texts"]["differences"]
    assert "vector_window.cuda.stablehlo.txt" in texts and "vector_window.stablehlo.txt" in texts
    assert not (out / "overlap-s1").exists()
