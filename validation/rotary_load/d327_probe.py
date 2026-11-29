"""D327's probe for FR-61 and FR-62 (docs/ROTARY_LOAD_DESIGN.md §14.4): the inner model's options
and the composite's operators beside a rotor. Host only: parses, bindings, plans and a few of @3's
own host steps; nothing is compiled.

**The worlds,** invented, each written once as JSON at the build's head (`defs`) and read by `probe`
at any tree, so that a base tree, which has no rotor axis, reads the same definitions:
- `A`: two free rotors on a population axis of length zero, one switching its torque and one
  locked at breakpoints (tests/unit/test_rotary_load_runs.py's world A), on @3 alone;
- `T`: a turned rotor at a held drive, on @3 alone (tests/unit/test_cycle_kind.py's);
- `B`: the composite with a compartment's pool, a K+ leak and a turned rotor moving K into the pool
  (test_rotary_load_runs.py's world B).

**The options** (§14.4's second table), each applied to each world as an edit of its JSON:
X2; RK4; IMEX Euler and the implicit-conductances tableau; each field solver (N2's, the floor and
the sparse one); the projective mode; the batch and vector paths (a batch of the world alone,
planned); the device row checks (a window plan); @3's own one-way records, FR-51's block and
FR-64's shift, on a K leak channel on the owner's wall beside the rotor; and every registered
composite operator, by the composite's allow-list (pump_composite.rotor_errors) on world B.

**Each outcome:** `stepped` (it parses, binds and takes three valid host steps, and the host's
checks pass on its rows), `parses` (it parses and plans, where nothing is stepped), `refused` with
its message, or `failed` with an error that names nothing (which the landing must not carry). At a
base tree the rotor declaration itself is refused at the parse, so each admission at the head is
new, and the landing carries a check for each (D327).

Usage (PYTHONPATH at the tree, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
    python -B validation/rotary_load/d327_probe.py defs DIR        (at the head: DIR/{A,T,B}.json)
    python -B validation/rotary_load/d327_probe.py probe TREE DIR OUT.json
"""

import copy
import json
import subprocess
import sys
import time
from pathlib import Path

STEPS = 3
X2 = {"check": "cells.execution.step_doubled_energy@1", "integration_error_cap": 2e-3}
RK4 = "rk4"
EULER = "cells.solver.imex_euler_face_electromigration@1"
IMPLICIT = "cells.solver.imex_ars222_implicit_conductances@1"
FIELD_SOLVERS = (
    "cells.solver.capacitive_reduction_gauged_damped_newton@1",
    "cells.solver.capacitive_reduction_gauged_damped_newton@2",
    "cells.solver.capacitive_reduction_gauged_damped_newton@3",
    "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1",
)
PROJECTIVE = {  # execution.projective (definitions/projective_spec.py), a short fixed jump.
    "method": "cells.execution.projective_forward_euler@1",
    "windows": [{"start_time": 0.0, "end_time": 0.004}],
    "burst_steps": 2,
    "slope_steps": 1,
    "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
    "tolerance": {"concentration_mM": 1.0, "membrane_voltage_V": 1.0, "gate": 1.0},
    "safety": {
        "max_membrane_voltage_rate_V_per_s": 1e9, "max_gate_distance": 1.0, "max_correction": 1.0,
        "energy_defect_rtol": 1.0, "energy_defect_atol_pJ": 1.0, "rejection_shrink": 0.5,
        "cooldown_bursts": 0,
    },
    "row_checks": "host",
}  # fmt: skip
BLOCK = {  # FR-51's B1 (FR-64's probe's), on a gate-free K leak.
    "law": "cells.channel_block.open_channel_block_weighted_modes@1",
    "blocker": {"id": "blocker", "valence": 4, "side": "inside", "concentration_mM": 5e-3},
    "modes": [
        {"weight": 0.6, "k0_mM": 1e-3, "electrical_distance": 0.85},
        {"weight": 0.4, "k0_mM": 1e-1, "electrical_distance": 0.30},
    ],
}
LEAK = "cells.channel.kleak_always_open@1"


def git(tree, *args):
    return subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True).stdout.strip()


def identity(tree):
    """The tree's revision and dirty files, or a frozen snapshot's (SNAPSHOT.json)."""
    manifest = Path(tree) / "SNAPSHOT.json"
    if manifest.is_file():
        snapshot = json.loads(manifest.read_text(encoding="utf-8"))
        return dict(revision=snapshot["git_revision"], snapshot=str(tree),
                    patch_sha256=snapshot.get("patch_sha256"))  # fmt: skip
    return dict(revision=git(tree, "rev-parse", "HEAD"), dirty=git(tree, "status", "--short").splitlines())


def defs(directory):
    """Write the three worlds (the module docstring) from the head's test fixtures."""
    from tests.unit import test_cycle_kind as tc
    from tests.unit import test_rotary_load_runs as runs

    turned = tc.rotor_world(
        [tc.held_drive()], [tc.shaft("r0", "m0", (0.01, "Hz"), 2)], [tc.torque("r0", (0.0, -1.0))],
        end=0.005,
    )  # fmt: skip
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in (("A", runs.world_a()), ("T", turned), ("B", runs.world_b())):
        (out / f"{name}.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    print("wrote", sorted(p.name for p in out.iterdir()))


def _wall_leak(raw, *, block=False, shift=False, records=False):
    """B's owner's wall with a gate-free K leak population, and its options."""
    m, e, x = raw["model"], raw["experiment"], raw["execution"]
    wall = next(p for p in m["membranes"] if p["id"].startswith("wall_"))
    channel = dict(
        id="leak_0", membrane_id=wall["id"], kinetic_law=LEAK, max_permeability_m_per_s=1e-10,
        abundance=1.0, initial_gate=[], permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
    )  # fmt: skip
    if block:
        channel["block"] = copy.deepcopy(BLOCK)
    if shift:
        channel["voltage_shift"] = {"block": {"reversal_of": "K"}}
    m["channels"] = [channel]
    e["channel_controls"] = [dict(channel_id="leak_0", schedule=[dict(time=0.0, availability=1.0)])]
    x["channel_capacity"] = 1
    if records:
        m["one_way_records"] = [
            dict(entity="membrane", id=wall["id"], species=["K"]),
            dict(entity="channel", id="leak_0", species=["K"]),
        ]
    return raw


def options(name, raw):
    """{option: (the edited definition, how it is tried)} for one world."""
    def edit(change):
        out = copy.deepcopy(raw)
        change(out)
        return out

    out = {
        "as declared": (raw, "step"),
        "X2": (edit(lambda r: r["execution"].update(energy_check=copy.deepcopy(X2))), "step"),
        "RK4": (edit(lambda r: r["execution"].update(solver=RK4)), "step"),
        "IMEX Euler": (edit(lambda r: r["execution"].update(solver=EULER)), "step"),
        "implicit conductances": (edit(lambda r: r["execution"].update(solver=IMPLICIT)), "step"),
        "projective": (edit(lambda r: r["execution"].update(projective=copy.deepcopy(PROJECTIVE))), "parse"),
        "batch": (raw, "batch"),
        "vector windows": (raw, "vector"),
        "device row checks": (raw, "device"),
    }
    for solver in FIELD_SOLVERS:
        out[f"field solver {solver}"] = (edit(lambda r, s=solver: r["execution"].update(field_solver=s)), "step")
    if name == "B":
        out["FR-51's block"] = (edit(lambda r: _wall_leak(r, block=True)), "step")
        out["FR-64's shift"] = (edit(lambda r: _wall_leak(r, block=True, shift=True)), "step")
        out["@3's own one-way records"] = (edit(lambda r: _wall_leak(r, records=True)), "step")
    return out


def tried(raw, how):
    """The outcome of one option: (stepped | parses | refused | failed, detail)."""
    import numpy as np

    from cells.definitions.specs import ConfigError, parse_spec
    from cells.execution.errors import NumericalError
    from cells.execution.schedule import control_values
    from cells.registry.models import get_model

    try:
        spec = parse_spec(copy.deepcopy(raw))
        if how == "parse":
            from cells.execution.runner import timeline

            timeline(spec, energy_check=True)
            return "parses", None
        if how in ("batch", "vector"):
            from cells.execution import batch

            data = dict(
                schema_version=1, kind="independent_worlds",
                worlds=[dict(world_id=1, simulation=spec.to_dict())],
                execution=dict(mapping="lax_map", max_worlds=1, max_padded_steps=10**6,
                               max_working_bytes=2**33),
            )  # fmt: skip
            plan = batch.parse_batch(data)
            if how == "batch":
                batch.plan_batch(plan)
            else:
                from cells.execution import vector_windows

                vector_windows.plan_vector_windows(plan)
            return "parses", "planned"
        if how == "device":
            from cells.execution.windows import WindowPolicy, plan_windows

            plan_windows(spec, WindowPolicy(4, "checkpoints", "device"))
            return "parses", "planned"
        model = get_model(spec.model)
        state, p = model.initial_values(spec)
        dt, rows = spec.execution.dt, [state]
        with np.errstate(all="ignore"):
            for k in range(STEPS):
                controls = control_values(spec, [k * dt])
                control = type(controls)(*(v[0] for v in controls))
                state, valid = host_step(model, state, dt, control, p)
                if not bool(valid):
                    return "failed", f"step {k + 1} refused its validity"
                rows.append(state)
        history = model.STATE_TYPE(*(np.stack(v) for v in zip(*rows, strict=True)))
        model.check_values(history, spec, steps=np.arange(STEPS + 1))
        return "stepped", None
    except (ConfigError, NumericalError, ValueError) as error:
        return "refused", f"{type(error).__name__}: {error}"[:700]
    except Exception as error:  # Recorded: an error that names nothing.
        return "failed", f"{type(error).__name__}: {error}"[:700]


def host_step(model, state, dt, control, p):
    """@3's own IMEX step on the host in NumPy; a composition's that holds declarations alone (no
    operator that steps, as world B's compartments) is its inner's, through its own maps."""
    import numpy as np

    if hasattr(model, "inner_state"):
        if model.stepping:
            raise ValueError("the probe steps a composition of declarations alone")
        inner = model.inner  # The adapter, whose implementation is @3's for the inner structure.
        moved, valid = inner.implementation.imex_step(
            inner.inner_state(state), dt, inner.inner_control(control), inner.inner_layout(p), xp=np
        )
        return state._replace(**moved._asdict()), valid
    return model.imex_step(state, dt, control, p, xp=np)


def allow_list(raw):
    """{operator: [its refusals]} of the composite's allow-list beside world B's rotor."""
    from types import SimpleNamespace

    from cells.definitions.specs import parse_spec
    from cells.models import pump_composite
    from cells.registry import operators

    spec = parse_spec(copy.deepcopy(raw))
    if not hasattr(pump_composite, "rotor_errors"):
        return "no allow-list at this tree"
    return {
        op.LAW_ID: pump_composite.rotor_errors([(SimpleNamespace(LAW_ID=op.LAW_ID), None)], spec)
        for op in operators.active().operators()
    }


def probe(tree, directory, out_path):
    started = time.time()
    record = dict(**identity(tree), worlds={})
    for path in sorted(Path(directory).glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = {}
        for option, (edited, how) in options(path.stem, raw).items():
            outcome, detail = tried(edited, how)
            rows[option] = [outcome, detail]
            print(path.stem, option, outcome, (detail or "")[:160], flush=True)
        record["worlds"][path.stem] = rows
        if path.stem == "B":
            try:
                record["allow_list"] = allow_list(raw)
            except Exception as error:  # A tree without the rotor axis refuses B at its parse.
                record["allow_list"] = f"{type(error).__name__}: {error}"[:700]
    record["seconds"] = round(time.time() - started, 1)
    Path(out_path).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(record["revision"][:8], record["seconds"], "s")


if __name__ == "__main__":
    if sys.argv[1] == "defs":
        defs(sys.argv[2])
    else:
        probe(sys.argv[2], sys.argv[3], sys.argv[4])
