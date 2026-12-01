"""The rotary-load-v2 jobs: one per run of a worlds.json-schema file for driver.runner.

A job holds its run's name, arm, world, world block, step (null in arm 6), role, variant, plant,
X2 cap (`energy_check`), seed, and `registered` (true only when built with `--registered` at the
registration tag; driver.runner refuses any unregistered job targeting a registered world).

Usage:
  python -B -m validation.rotary_load_v2.driver.jobs WORLDS OUT_DIR [--registered] [--only ...]
"""

import argparse
import json
import sys
from pathlib import Path

from validation.rotary_load_v2.driver.runner import JOB_KIND


def jobs(inputs, *, registered=False, only=None):
    """Build the ordered job dicts for every run of an inputs file."""
    out = []
    for run in inputs["runs"]:
        if only and run["name"] not in only:
            continue
        out.append(
            {
                "kind": JOB_KIND,
                "run": run["name"],
                "arm": run["arm"],
                "world": run["world"],
                "block": inputs["worlds"][run["world"]],
                "step_s": None if run["step"] is None else run["step"]["s"],
                "role": run["role"],
                "variant": run["variant"],
                "plant": run["plant"],
                "energy_check": run["energy_check"],
                "seed": run["seed"],
                "registered": bool(registered),
            }
        )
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
        listed.append({"job": path.name, "run": job["run"], "arm": job["arm"]})
    (out / "jobs.json").write_text(json.dumps(listed, indent=1) + "\n", encoding="utf-8")
    print(len(listed), "jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
