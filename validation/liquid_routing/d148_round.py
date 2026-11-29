"""D148's round for a change to cells.operator.liquid_routing@1: the glue only, its router-native
worlds written once as definitions for validation/fr43_part3/pair_check.py.

pair_check `trace` reads a folder of definitions (DEFS/NAME.json) at each revision's snapshot and
records the four traced programs after dead-code elimination, their constants, the bindings and
every state field at every step of a full-recording window; `compare` then holds every program and
field equal, bit for bit. Its first use is the wash's retirement (D437): its commit A2 puts an ion's
removed record behind the router's barrier, so a world with no wash-form exchange must keep its
programs and bits, and a world with one is reported where its bits move (the lead's ruling of 29
November 2026).

The worlds, each built by the registered tooling as the driver builds it (driver.definition_of):
- liquid-routing-v1's arms 1 to 6 (validation/liquid_routing/spec/inputs.json): one run per
  (world, heat, variant), at its coarsest registered step, since the step is a value of the layout
  and the clock, not of a program's structure; a run whose role is an expected refusal or stop, or
  a plant, is left out (SKIPPED);
- arm 7's router sides (takeover_pairs.json through takeover.router_side), the wash-form exchanges.
Each is named by its run, with the characters a path refuses replaced. worlds.json lists them, with
their arm, whether the router's layout holds a wash-form exchange, and every builder that failed.

Usage (PYTHONPATH at a snapshot, JAX_ENABLE_X64=1, the CPUs the lead assigns):
  python -B -m validation.liquid_routing.d148_round defs DEFS
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Runs left out: an expected refusal is refused at parse and an expected stop stops its run, each by
# design, and a plant's world is its honest one with the driver's code change, which pair_check
# does not apply.
SKIPPED = ("expected refusal", "expected stop", "plant")


def _file_name(run):
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", run)


def runs():
    """{name: (arm, job)}: one registered run per (world, heat, variant) at its coarsest step, and
    each arm 7 pair's router side (the module docstring)."""
    from validation.liquid_routing import jobs, takeover

    inputs = json.loads((HERE / "spec" / "inputs.json").read_text())
    chosen = {}
    for job in jobs.world_jobs(inputs, judged=False):
        if job.get("role") in SKIPPED:
            continue
        key = (job["world"], job["heat"], job["variant"])
        if key not in chosen or job["step_s"] > chosen[key]["step_s"]:
            chosen[key] = job
    out = {job["run"]: (job["arm"], job) for job in chosen.values()}
    pairs = json.loads((HERE / "takeover_pairs.json").read_text())
    for name, wash in pairs.items():
        out[f"{name} router"] = (7, dict(definition=takeover.router_side(wash)))
    return out


def defs(out):
    """Write each run's definition as DEFS/NAME.json (sorted keys) and DEFS/worlds.json; exit 1 when
    a builder failed."""
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.definitions.specs import parse_spec
    from cells.registry.models import get_model
    from validation.liquid_routing import driver

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written, failed = {}, {}
    for run, (arm, job) in runs().items():
        try:
            raw, _ = driver.definition_of(job)
            text = json.dumps(raw, sort_keys=True)
            spec = parse_spec(json.loads(text))
        except Exception as error:  # Recorded by name: a builder that fails is never dropped.
            failed[run] = f"{type(error).__name__}: {error}"[:600]
            continue
        name = _file_name(run)
        (out / f"{name}.json").write_text(text)
        laws = [op.LAW_ID for op, _, _ in composite_spec.entries(spec)]
        wash_form = False
        if "cells.operator.liquid_routing@1" in laws:  # The layout's own static mark (A2's branch).
            _, layout = get_model(spec.model).initial_values(spec)
            wash_form = bool(layout.routing_event_wash.shape[0])
        written[name] = dict(run=run, arm=arm, laws=laws, wash_form=wash_form)
    (out / "worlds.json").write_text(json.dumps(dict(written=written, failed=failed), indent=1))
    print(json.dumps(dict(written=len(written), failed=sorted(failed))))
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defs").add_argument("out")
    args = parser.parse_args(argv)
    return defs(args.out)


if __name__ == "__main__":
    sys.exit(main())
