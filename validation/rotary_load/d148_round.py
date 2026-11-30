"""D148's round for FR-61 and FR-62's build: the rotorless worlds that reach the code it changed, the
glue only (docs/ROTARY_LOAD_DESIGN.md §14.6, §15).

The build adds a rotor axis to cells.kind.transporter@1 behind static switches (its fields, hooks
and columns exist only where rotors are declared), the composite's allow-list, X2's stop clauses,
and refusals in the batch and projective paths. A world without rotors must keep every program and
every field bit for bit. Every world here is written once as JSON (`defs`), and the checkout's
existing tool reads the definitions at each revision's snapshot:
validation/fr43_part3/pair_check.py `trace` and `compare`, the four traced programs after dead-code
elimination, their constants, the bindings, and every state field at every step of a
full-recording window. The build adds no leaf to a rotorless world, so `compare` runs with no
`--new` field.

The worlds, in the default registries, one per path of the kind the build touched:
- `v1_neutral` and `v1_proton`: version 1's layout, the neutral law and the proton pump beside its
  buffer (tests/unit/test_transporter_kind.py's held and charged worlds);
- `exchange`, `pump`, `nkcc`, `salt`: the population axis's built-in laws on the closed core world
  (tests/unit/test_cycle_kind.py's RUNS), with the trapezoid booking on two of them;
- `exchange_records`, `exchange_current`, `exchange_scheduled`: FR-50's one-way records, FR-34's
  current readout, and an availability schedule, on the exchange;
- `exchange_composite`: the exchange under the composite with no operator;
- `exchange_x2`: the exchange under X2;
- `labels_kinds`: FR-42's labels beside the kinds (tests/unit/test_neutral_labels_kinds.py).
A builder that fails is reported by name, never dropped silently.

Usage (PYTHONPATH at the head's checkout or snapshot, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
  python -B -m validation.rotary_load.d148_round defs DEFS     (DEFS/NAME.json, DEFS-worlds.json beside)
then at each revision's snapshot:
  python -B -m validation.fr43_part3.pair_check trace DEFS OUT
  python -B -m validation.fr43_part3.pair_check compare BASE_OUT HEAD_OUT OUT_JSON
"""

import argparse
import copy
import json
import sys
from pathlib import Path


def _core(name, *, booking=False, **entry):
    """One of test_cycle_kind's RUNS worlds, with its entry's extra keys."""
    from tests.unit import test_cycle_kind as tc

    case, mM, volts, _ = tc.RUNS[name]
    ends = {"cell_0": dict(Ca=2e-4), "bath_0": dict(Ca=1.8)}
    for s, values in mM.items():
        for node, value in zip(ends, values, strict=True):
            ends[node][s] = value
    raw = tc.core_world(dict(case.entry, **entry), mM=ends, volts=volts)
    return tc.trapezoid_booked(raw) if booking else raw


def _scheduled():
    raw = _core("exchange out")
    population = raw["model"]["transporters"][0]["id"]
    raw["experiment"]["transporter_controls"] = [
        dict(transporter_id=population, schedule=[{"time": 0.0, "availability": 1.0},
                                                  {"time": 4e-4, "availability": 0.25}])
    ]  # fmt: skip
    return raw


def _composite():
    from cells.definitions import pump_composite_spec as cs

    return cs.frozen_definition(_core("exchange out"))


def _x2():
    raw = _core("exchange out")
    raw["execution"]["energy_check"] = {
        "check": "cells.execution.step_doubled_energy@1", "integration_error_cap": 2e-3,
    }
    return raw


def builders():
    """{name: a builder of its raw definition} (the module docstring)."""
    from tests.unit import test_neutral_labels_kinds as labels
    from tests.unit import test_transporter_kind as tk

    return {
        "v1_neutral": tk.held_world,
        "v1_proton": tk.charged_world,
        "exchange": lambda: _core("exchange out"),
        "exchange_trapezoid": lambda: _core("exchange in", booking=True),
        "pump": lambda: _core("pump out"),
        "nkcc": lambda: _core("NKCC in"),
        "salt": lambda: _core("salt out", booking=True),
        "exchange_records": lambda: _core("exchange out", one_way=True),
        "exchange_current": lambda: _core("exchange out", current_readout=True),
        "exchange_scheduled": _scheduled,
        "exchange_composite": _composite,
        "exchange_x2": _x2,
        "labels_kinds": labels.kinds_world,
    }


def defs(out):
    """Write each world as DEFS/NAME.json (sorted keys), and beside DEFS its steps and every builder
    that failed with its error (DEFS-worlds.json: the trace reads every JSON file in DEFS); exit 1
    when any failed."""
    from cells.definitions.specs import parse_spec

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written, failed = {}, {}
    for name, build in builders().items():
        try:
            raw = copy.deepcopy(build())
            text = json.dumps(raw, sort_keys=True)
            parse_spec(json.loads(text))  # The definition as the trace reads it parses.
            if "rotors" in json.dumps(raw["model"].get("transporters", [])):
                raise ValueError("a rotor world: the round holds rotorless worlds")
        except Exception as error:  # Reported by name, never dropped silently.
            failed[name] = f"{type(error).__name__}: {error}"[:400]
            continue
        (out / f"{name}.json").write_text(text)
        written[name] = round(raw["experiment"]["end_time"] / raw["execution"]["dt"])
    (out.parent / f"{out.name}-worlds.json").write_text(
        json.dumps(dict(steps=written, failed=failed), indent=1)
    )
    print(len(written), "worlds:", " ".join(sorted(written)))
    for name, why in failed.items():
        print("FAILED", name, why)
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defs").add_argument("out")
    args = parser.parse_args(argv)
    return defs(args.out)


if __name__ == "__main__":
    sys.exit(main())
