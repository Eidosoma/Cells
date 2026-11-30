"""The rotary-load jobs: one per run of an inputs file in `inputs.json`'s schema (the registered file, or the
references' `inputs_invented.json` for the rehearsal), for validation/rotary_load/driver.py.

A job holds its run's name, arm, world and the world's block, its step (null in arm 6), role, variant, plant, X2's cap
(`energy_check`) and seed, and `registered`: true only where the lead builds the registered runs' jobs at the
registration tag (`--registered`); the driver refuses a registered world's job without it (the first-run rule).

Usage: python -B -m validation.rotary_load.jobs INPUTS_JSON OUT_DIR [--registered] [--only NAME ...]
writes OUT_DIR/<index>.job.json, one per run, and OUT_DIR/jobs.json, their list.
"""

import argparse
import json
import sys
from pathlib import Path

from validation.rotary_load.driver import JOB_KIND


def jobs(inputs, *, registered=False, only=None):
    """The jobs of an inputs file's runs (the module docstring), in its order."""
    out = []
    for run in inputs["runs"]:
        if only and run["name"] not in only:
            continue
        out.append(dict(
            kind=JOB_KIND, run=run["name"], arm=run["arm"], world=run["world"],
            block=inputs["worlds"][run["world"]], step_s=None if run["step"] is None else run["step"]["s"],
            role=run["role"], variant=run["variant"], plant=run["plant"], energy_check=run["energy_check"],
            seed=run["seed"], registered=bool(registered),
        ))  # fmt: skip
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs")
    parser.add_argument("out")
    parser.add_argument("--registered", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args(argv)
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for k, job in enumerate(jobs(inputs, registered=args.registered, only=args.only)):
        path = out / f"{k:03d}.job.json"
        path.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        listed.append(dict(job=path.name, run=job["run"], arm=job["arm"]))
    (out / "jobs.json").write_text(json.dumps(listed, indent=1) + "\n", encoding="utf-8")
    print(len(listed), "jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
