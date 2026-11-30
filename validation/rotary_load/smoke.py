"""The rotary-load step smoke (the protocol's §8): invented worlds at every registered step, with X2 on at the
registered cap, so that a step or a stage the engine or X2 refuses is found before the judge's tag.

**The worlds** are the references' invented ones (`inputs_invented.json`, the one file of their folder the builder
reads), each on the registered steps of its arm: the steps of the registered inputs' runs of that arm, and arm 4's
retry step. Where an invented time is not a multiple of the arm's coarsest registered step, the smoke moves it to the
nearest multiple (its schedule's times, its horizon, its outputs), so that each smoke world is on the registered grid
and still differs from every registered world (TABLE.md §7: by its schedule's structure, or its rates). The register's
invented worlds run as they are (arm 6 has no step).

**What it records,** per world and step, from the driver's own record (validation/rotary_load/driver.py): the status
and any refusal with its kind and message; X2's end pair (its |C| against its allowance) and its largest ratio over
the rows; and the largest material residual. The protocol asks two more of it, both shown by a completed run: in the
exact-step worlds of arms 3 and 5, the energy ledger's residual within X2's floor at every row (X2's per-row check,
whose integration-error term is then 0, would stop the run otherwise); in arm 4, the material ledger within the
registered 10⁻¹¹ fmol (the material check, at that tolerance, would stop it otherwise). The only heat booking a rotor
admits is the tableau's (the trapezoid is refused beside a rotor), and a plant's run, with no X2, meets no check the
smoke's runs do not.

The first-run rule binds it: no registered world is stepped, and every smoke world is checked against the
registered inputs by value before it runs.

Usage (PYTHONPATH at a snapshot or the checkout, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu, ROTARY_LOAD_INPUTS the
registered inputs.json where the spec folder is not beside this module):
  python -B -m validation.rotary_load.smoke jobs INVENTED_JSON OUT_DIR      (OUT_DIR/jobs/*.job.json)
  python -B -m validation.rotary_load.smoke run OUT_DIR [--arms 3 4 ...]    (one process; records and summary.json)
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

from validation.rotary_load import worlds
from validation.rotary_load.driver import JOB_KIND

CAP = 2e-3  # X2's registered cap (the protocol's §7).


def registered_steps():
    """{arm: sorted steps} of the registered inputs' runs, arm 4's retry step among them."""
    data = worlds.registered_inputs()
    if data is None:
        raise worlds.WorldError("the smoke reads the registered steps from the registered inputs.json")
    out = {}
    for run in data["runs"]:
        if run["step"] is not None:
            out.setdefault(run["arm"], set()).add(run["step"]["s"])
    out.setdefault(4, set()).add(data["retry"]["arm4_step_s"])
    return {arm: sorted(steps) for arm, steps in out.items()}


def on_grid_block(block, h):
    """The block with every time moved to the nearest multiple of h (the module docstring)."""
    out = copy.deepcopy(block)

    def snap(t):
        return round(t / h) * h

    out["end_s"] = max(h, snap(block["end_s"]))
    for key in ("torque_pN_nm", "lock"):
        series, seen = [], set()
        for t, v in block[key]:
            moved = snap(t)
            if moved in seen or moved >= out["end_s"]:
                continue
            seen.add(moved)
            series.append([moved, v])
        out[key] = series
    for key in ("outputs_s", "compare_s"):
        if key in block:
            out[key] = sorted({snap(t) for t in block[key] if snap(t) <= out["end_s"]})
    return out


def jobs(invented, out):
    """The smoke's jobs (the module docstring), written to out/jobs/."""
    steps = registered_steps()
    folder = Path(out) / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for name, block in sorted(invented["worlds"].items()):
        if "register" in block:
            seed = next(r["seed"] for r in invented["runs"] if r["world"] == name and r["seed"] is not None)
            made.append(dict(kind=JOB_KIND, run=f"smoke {name}", arm=6, world=name, block=block, step_s=None,
                             role="smoke", variant=None, plant=None, energy_check=None, seed=seed, registered=False))  # fmt: skip
            continue
        arm = next(r["arm"] for r in invented["runs"] if r["world"] == name)
        coarse = max(steps[arm])
        moved = on_grid_block(block, coarse)
        if worlds.registered(moved) is not None:
            raise worlds.WorldError(f"the smoke world of {name} is a registered world")
        for h in steps[arm]:
            made.append(dict(kind=JOB_KIND, run=f"smoke {name} h={h!r}", arm=arm, world=name, block=moved,
                             step_s=h, role="smoke", variant=None, plant=None, energy_check={"cap": CAP},
                             seed=None, registered=False))  # fmt: skip
    for k, job in enumerate(made):
        (folder / f"{k:03d}.job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
    print(len(made), "smoke jobs")
    return made


def run(out, arms=None):
    """Run the smoke's jobs in this process, in order, and write out/records/ and out/summary.json."""
    from validation.rotary_load import driver

    folder = Path(out)
    summary = {}
    for path in sorted((folder / "jobs").glob("*.job.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if arms and job["arm"] not in arms:
            continue
        started = time.time()
        safe = job["run"].replace(" ", "_").replace("=", "_")
        try:
            record = driver.run(job, folder / "records" / f"{safe}.json")
        except Exception as error:  # noqa: BLE001 - the smoke records its own failures too.
            summary[job["run"]] = dict(status="driver failed", error=f"{type(error).__name__}: {error}"[:600])
            continue
        entry, extra = record["entry"], record["extra"]
        checks = entry.get("checks") or {}
        diagnostics = extra.get("diagnostics", {})
        summary[job["run"]] = dict(
            status=entry["status"], refusal=entry["refusal"], energy=checks.get("energy"),
            x2_largest_ratio=diagnostics.get("max_step_doubled_energy_ratio"),
            material=max((abs(checks[k]["residual"]) for k in ("local", "outside", "total") if k in checks),
                         default=None),
            rotor_energy=checks.get("rotor_energy"), rotor_turns=checks.get("rotor_turns"),
            seconds=round(time.time() - started, 1),
        )  # fmt: skip
        print(job["run"], summary[job["run"]]["status"], summary[job["run"]]["seconds"], "s", flush=True)
        (folder / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=True) + "\n", encoding="utf-8")
    refused = {k: v for k, v in summary.items() if v["status"] != "completed"}
    print(len(summary), "smoke runs,", len(refused), "not completed")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    made = sub.add_parser("jobs")
    made.add_argument("invented")
    made.add_argument("out")
    ran = sub.add_parser("run")
    ran.add_argument("out")
    ran.add_argument("--arms", type=int, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "jobs":
        jobs(json.loads(Path(args.invented).read_text(encoding="utf-8")), args.out)
    else:
        run(args.out, args.arms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
