"""D148's round for FR-59's landing 1 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §15 and §16): the
worlds that reach the code the landing changed, the glue only.

**What the landing changes.** It adds the exact charged booking behind static switches:
- seam D's table admits it for membranes, channels and pumps;
- @3's step has a branch for it after the trapezoid's, sharing the end state's rates;
- its recorded excess is a state field present only where it is picked: in the types, initial
  values, domain, derivative builders, trace estimate and run view;
- the definition check carries its scope;
- the step checks refuse it beside the projective mode;
- the composite refuses every operator beside it, and the water and replacement families refuse
  it.

**The round's claim.** A world that does not pick the booking keeps every program and every field
bit for bit. Every world here is written once as JSON (`defs`). The checkout's existing tool reads
the definitions at each revision's snapshot (validation/fr43_part3/pair_check.py `trace` and
`compare`). It checks:
- the four traced programs after dead-code elimination, with their constants;
- the bindings;
- every state field at every step of a full-recording window.

The landing adds no leaf to such a world, so `compare` runs with no `--new` field.

**The worlds,** one per path the landing touched, none picking the booking:
- `heredity_default`, `heredity_trapezoid` and `heredity_n2_trapezoid`: the booking probe's world
  (tests/unit/test_heat_bookings.py), by the tableau, by the trapezoid on channels, and by the
  trapezoid under N2, which runs only under X2 (at 2e-3). These reach the restructured end-state
  evaluation.
- `faces_default` and `faces_exact`: the faces' world, by the tableau at 0.1 mM (it refuses the
  trace start, by design) and by D280's exact booking at the trace.
- `pool_default`, `bath_default` and `bath_trapezoid`: FR-59's invented worlds
  (validation/empty_pool_transport/worlds.py) at positive starts, by the tableau and by the
  trapezoid on every class.
- `junctions_x2`: FR-18's network under X2 at 3e-2 (tests/unit/test_step_doubled_energy_windows.py),
  X2's own world.
- `exchange_x2`: the cycle kind's exchange under X2 at 2e-3, as the registered protocols carry it
  (validation/rotary_load/d148_round.py's builders).
- `passive_exact`: the passive routes' exact booking (tests/unit/test_passive_routes_kind.py).
- `water_composite`: the water operator under the composite
  (validation/tissue/pump_water_fixtures.py).
- `fr51_blocked`: FR-51's blocked population (validation/fr51/engine.py).
- `fr64_shifted`: FR-64's shifted pair (validation/fr64/worlds.py).
- `exchange_trapezoid` and `exchange_records`: the cycle kind by the trapezoid, and with its one-way
  records (validation/rotary_load/d148_round.py's builders).

**X2's records and its doubled program.** The landing's X2 hold is decided on the host, and the
doubled step's sixth value (the halves' excess flag) exists only where the state carries the
recorded excess. pair_check does not trace X2's doubled step. So `x2` runs each world that selects
X2 through the scalar windows at a tree, and writes:
- its final record and X2's diagnostics;
- the doubled step's jaxpr text (energy_check.doubled_step, traced by jax.make_jaxpr at the world's
  initial state), beside the record as WORLD.doubled.txt, with its sha256 in the record.

`x2-compare` then holds the two revisions' records and programs equal, exactly.

A builder that fails is reported by name, never dropped silently.

Usage (PYTHONPATH at the head's checkout or snapshot, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
  python -B -m validation.empty_pool_transport.d148_round defs DEFS
      (writes DEFS/NAME.json, and DEFS-worlds.json beside DEFS)
then at each revision's snapshot:
  python -B -m validation.fr43_part3.pair_check trace DEFS OUT
  python -B -m validation.fr43_part3.pair_check compare BASE_OUT HEAD_OUT OUT_JSON
  python -B -m validation.empty_pool_transport.d148_round x2 DEFS OUT.json
  python -B -m validation.empty_pool_transport.d148_round x2-compare BASE.json HEAD.json OUT.json
"""

import argparse
import copy
import json
import sys
from pathlib import Path

TRAPEZOID = "cells.heat.trapezoid_nonnegative@1"
EXACT = "cells.heat.exact_free_energy_heat@1"
N2 = "cells.solver.imex_ars222_implicit_conductances@1"
X2 = {"check": "cells.execution.step_doubled_energy@1", "integration_error_cap": 2e-3}


def _n2_trapezoid():
    from tests.unit import test_heat_bookings as hb

    raw = hb.probe_world(hb.CROSSING, bookings={"channels": TRAPEZOID}, steps=8)
    raw["execution"]["solver"] = N2
    raw["execution"]["energy_check"] = dict(X2)  # N2 runs only under X2.
    return raw


def _water_composite():
    from cells.definitions import pump_composite_spec as cs
    from validation.tissue import pump_water_fixtures as water

    return cs.frozen_definition(water.with_water(water.heredity_cell("D", end_time=0.008)))


def builders():
    """{name: a builder of its raw definition} (the module docstring)."""
    from tests.unit import test_heat_bookings as hb
    from tests.unit import test_passive_routes_kind as passive
    from tests.unit.test_step_doubled_energy_windows import step_doubled_world
    from validation.empty_pool_transport import worlds
    from validation.fr51 import engine as fr51
    from validation.fr64 import worlds as fr64
    from validation.rotary_load import d148_round as rotary

    trapezoids = {mover: TRAPEZOID for mover in ("channels", "membranes", "pumps")}
    kinds = rotary.builders()
    return {
        "heredity_default": lambda: hb.probe_world(hb.CROSSING, steps=8),
        "heredity_trapezoid": lambda: hb.probe_world(
            hb.CROSSING, bookings={"channels": TRAPEZOID}, steps=8
        ),
        "heredity_n2_trapezoid": _n2_trapezoid,
        "faces_default": lambda: hb.face_world(0.1, steps=5),  # The tableau refuses a trace.
        "faces_exact": lambda: hb.face_world(bookings={"faces": EXACT}, steps=5),
        "pool_default": lambda: worlds.cell_pool(1e-3, steps=8),
        "bath_default": lambda: worlds.cell_pool(5.0, bath=True, phi_b=0.02, steps=8),
        "bath_trapezoid": lambda: worlds.cell_pool(
            5.0, bath=True, phi_b=0.02, steps=8, bookings=trapezoids
        ),
        "junctions_x2": step_doubled_world,
        "passive_exact": passive.closed_pair,
        "water_composite": _water_composite,
        "fr51_blocked": lambda: fr51.run_world(steps=8),
        "fr64_shifted": lambda: fr64.pair_world(dt=1e-4, end=8e-4),
        "exchange_trapezoid": kinds["exchange_trapezoid"],
        "exchange_records": kinds["exchange_records"],
        "exchange_x2": kinds["exchange_x2"],
    }


def defs(out):
    """Write each world as DEFS/NAME.json (sorted keys), and beside DEFS its steps and every builder
    that failed with its error (DEFS-worlds.json: the trace reads every JSON file in DEFS); exit 1
    when any failed."""
    from cells.definitions.specs import parse_spec
    from cells.execution.windows import WindowPolicy, plan_windows

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written, failed = {}, {}
    for name, build in builders().items():
        try:
            raw = copy.deepcopy(build())
            text = json.dumps(raw, sort_keys=True)
            spec = parse_spec(json.loads(text))  # The definition as the trace reads it parses,
            steps = round(spec.experiment.end_time / spec.execution.dt)
            plan_windows(spec, WindowPolicy(steps, "full"))  # and its windows plan.
            bookings = dict(getattr(spec.model, "heat_bookings", ()))
            picks = {mover for mover, booking in bookings.items() if booking == EXACT}
            if picks & {"channels", "membranes", "pumps"}:
                raise ValueError("a world picks the exact charged booking: the round holds none")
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


def x2(directory, out_path):
    """Each world in DIRECTORY that selects X2, run through the scalar windows (one window of all
    its steps, host checks): {world: its final record (to_dict), its counted q's bytes in hex, X2's
    diagnostics}, written to OUT_PATH."""
    import hashlib

    import numpy as np

    from cells.definitions.specs import parse_spec
    from cells.execution import energy_check as energy
    from cells.execution.windows import WindowPolicy, iter_windows

    out = {}
    for path in sorted(Path(directory).glob("*.json")):
        spec = parse_spec(json.loads(path.read_text()))
        if not energy.selected(spec):
            continue
        text = _doubled_text(spec)
        (Path(out_path).parent / f"{Path(out_path).stem}-{path.stem}.doubled.txt").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        steps = round(spec.experiment.end_time / spec.execution.dt)
        windows = list(iter_windows(spec, WindowPolicy(steps, "checkpoints", "host"), None))
        record = windows[-1].final.energy_check
        diagnostics = {k: windows[-1].diagnostics[k] for k in energy.DIAGNOSTICS}
        out[path.stem] = dict(
            record=record.to_dict(),
            counted_q=np.asarray(record.counted_q).tobytes().hex(),
            diagnostics=diagnostics,
            doubled_program_sha256=digest,
        )
        print(path.stem, "X2 record written", flush=True)
    Path(out_path).write_text(json.dumps(out, indent=1, sort_keys=True))
    return 0


def _doubled_text(spec):
    """The jaxpr text of X2's doubled step for a world (energy_check.doubled_step), traced at its
    initial state, control and parameters."""
    import jax
    import numpy as np

    from cells.execution import energy_check as energy
    from cells.execution.schedule import control_values
    from cells.registry.models import get_model

    model = get_model(spec.model)
    state, layout = model.initial_values(spec)
    params = model.parameters(spec, layout)
    controls = control_values(spec, [0.0])
    control = type(controls)(*(np.asarray(v)[0] for v in controls))
    step = energy.doubled_step(model, spec, layout)
    traced = jax.make_jaxpr(step)(state, spec.execution.dt, control, params, layout.active)
    return str(traced)


def x2_compare(base, head, out_path):
    """Exact equality of the two revisions' X2 records (x2's files); exit 1 where any differs."""
    a, b = (json.loads(Path(p).read_text()) for p in (base, head))
    result = dict(
        worlds=sorted(a),
        same={name: a.get(name) == b.get(name) for name in sorted(set(a) | set(b))},
    )
    Path(out_path).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["same"]))
    return 0 if all(result["same"].values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defs").add_argument("out")
    run = sub.add_parser("x2")
    run.add_argument("directory")
    run.add_argument("out")
    compare = sub.add_parser("x2-compare")
    for name in ("base", "head", "out"):
        compare.add_argument(name)
    args = parser.parse_args(argv)
    if args.command == "x2":
        return x2(args.directory, args.out)
    if args.command == "x2-compare":
        return x2_compare(args.base, args.head, args.out)
    return defs(args.out)


if __name__ == "__main__":
    sys.exit(main())
