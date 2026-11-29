"""D327's probe for FR-59's landing 1 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §15 and §16): the inner
model's options and the composite's operators beside the exact charged booking. Host only: parses,
plans and a few of @3's own host steps; nothing is compiled.

**The worlds,** invented (validation/empty_pool_transport/worlds.py). Each is written once as JSON
at the build's head (`defs`) and read by `probe` at any tree, so a base tree reads the same
definitions:
- `E`: a cell, a finite pool at a potassium trace of 1e-15 mM, and a held bath at +20 mV, with the
  Na/K pump, a Cl route and K and Na leak populations. It picks the exact booking for membranes,
  channels and pumps.
- `C`: E under the composite, with no operator.

**The options,** each applied to E as an edit of its JSON:
- X2; RK4; IMEX Euler; N2 (implicit conductances); each field solver;
- the projective mode; the batch and vector paths (a batch of the world alone, planned); the
  device's row checks (a window plan);
- @3's own one-way records, FR-51's block and FR-64's shift, on the K leak population;
- a calcium pump on rows no exact mover moves; a neutral species carried by a face between the pool
  and the bath, on rows no exact mover moves;
- the water family.

On C: the device's row checks, and every registered composite operator, through the composite's
refusal beside the booking (pump_composite.exact_patch_errors, the lead's ruling L3).

**Each outcome:** `stepped`, `parses`, `refused` or `failed`.
- `stepped`: it parses, binds and takes three valid host steps, and the host's checks pass on its
  rows.
- `parses`: it parses and plans, where nothing is stepped.
- `refused`: refused, with its message.
- `failed`: an error that names nothing, which the landing must not carry.

At a base tree the exact pick is refused at the parse, so each admission at the head is new, and the
landing carries a check for each (D327).

Usage (PYTHONPATH at the tree, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
    python -B validation/empty_pool_transport/d327_probe.py defs DIR     (at the head: E, C)
    python -B validation/empty_pool_transport/d327_probe.py probe TREE DIR OUT.json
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
BLOCK = {  # FR-51's B1 (FR-64's probe's), on the gate-free K leak population.
    "law": "cells.channel_block.open_channel_block_weighted_modes@1",
    "blocker": {"id": "blocker", "valence": 4, "side": "inside", "concentration_mM": 5e-3},
    "modes": [
        {"weight": 0.6, "k0_mM": 1e-3, "electrical_distance": 0.85},
        {"weight": 0.4, "k0_mM": 1e-1, "electrical_distance": 0.30},
    ],
}


def git(tree, *args):
    return subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True).stdout.strip()


def identity(tree):
    """The tree's revision and dirty files, or a frozen snapshot's (SNAPSHOT.json)."""
    manifest = Path(tree) / "SNAPSHOT.json"
    if manifest.is_file():
        snapshot = json.loads(manifest.read_text(encoding="utf-8"))
        return dict(revision=snapshot["git_revision"], snapshot=str(tree),
                    patch_sha256=snapshot.get("patch_sha256"))  # fmt: skip
    dirty = git(tree, "status", "--short").splitlines()
    return dict(revision=git(tree, "rev-parse", "HEAD"), dirty=dirty)


def defs(directory):
    """Write the two worlds (the module docstring) from the head's builders."""
    from cells.definitions import pump_composite_spec as cs
    from validation.empty_pool_transport import worlds

    picked = worlds.cell_pool(
        1e-15, dt=2e-2, steps=4, bath=True, phi_b=0.02, bookings=worlds.EXACT_PICKS
    )
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in (("E", picked), ("C", cs.frozen_definition(picked))):
        (out / f"{name}.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    print("wrote", sorted(p.name for p in out.iterdir()))


def _leak(raw, *, block=False, shift=False, records=False):
    """E's K leak population with an option: FR-51's block, FR-64's shift, @3's own records."""
    m = raw["model"]
    channel = next(c for c in m["channels"] if c["id"] == "k_leak")
    if block:
        channel["block"] = copy.deepcopy(BLOCK)
    if shift:
        channel["voltage_shift"] = {"block": {"reversal_of": "K"}}
    if records:
        m["one_way_records"] = [
            dict(entity="membrane", id="wall", species=["Cl"]),
            dict(entity="channel", id="k_leak", species=["K"]),
        ]
    return raw


def _calcium(raw):
    """A calcium pump on the patch, moving Ca that no exact mover moves."""
    from validation.tissue import surface_pump_v2_fixtures as calcium

    m = raw["model"]
    m["species"].append(dict(id="Ca", valence=2))
    for owner, mM in ((m["cells"][0], 1e-4), *((node, 2.0) for node in m["extracellular"])):
        owner["initial_amount_fmol"]["Ca"] = mM  # 1 pL.
        owner["fixed_charge_equivalent_fmol"] -= 2 * mM
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["Ca"] = 0.0
    m["membranes"][0]["calcium_pump"] = calcium.calcium_pump(0)
    raw["experiment"]["calcium_pump_controls"] = [
        dict(pump_id="calcium_pump_0", schedule=[dict(time=0.0, availability=1.0)])
    ]
    raw["execution"]["material_balance_atol_fmol"]["Ca"] = 1e-10
    return raw


def _neutral_face(raw):
    """A neutral species S at every node, carried by a face from the pool to the bath alone."""
    m = raw["model"]
    m["species"].append(dict(id="S", valence=0))
    for owner in (*m["cells"], *m["extracellular"]):
        owner["initial_amount_fmol"]["S"] = 0.5
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["S"] = 0.0
    m["faces"] = [
        dict(id="drain", sender="pool", receiver="bath", area_m2=1e-10, length_m=1e-5,
             diffusivity_m2_per_s=dict(Na=0.0, K=0.0, Cl=0.0, S=1e-12),
             law="cells.route.logmean_electrodiffusion@1")
    ]  # fmt: skip
    raw["execution"]["face_capacity"] = 1
    raw["execution"]["material_balance_atol_fmol"]["S"] = 1e-10
    return raw


def _water(raw):
    from validation.tissue import pump_water_fixtures as water

    return water.with_water(raw)


def options(name, raw):
    """{option: (the edited definition, how it is tried)} for one world."""

    def edit(change):
        out = copy.deepcopy(raw)
        changed = change(out)
        return out if changed is None else changed

    if name == "C":
        return {"as declared": (raw, "step"), "device row checks": (raw, "device")}
    out = {
        "as declared": (raw, "step"),
        "X2": (edit(lambda r: r["execution"].update(energy_check=copy.deepcopy(X2))), "step"),
        "RK4": (edit(lambda r: r["execution"].update(solver=RK4)), "step"),
        "IMEX Euler": (edit(lambda r: r["execution"].update(solver=EULER)), "step"),
        "implicit conductances": (edit(lambda r: r["execution"].update(solver=IMPLICIT)), "step"),
        "projective": (
            edit(lambda r: r["execution"].update(projective=copy.deepcopy(PROJECTIVE))),
            "parse",
        ),
        "batch": (raw, "batch"),
        "vector windows": (raw, "vector"),
        "device row checks": (raw, "device"),
        "FR-51's block": (edit(lambda r: _leak(r, block=True)), "step"),
        "FR-64's shift": (edit(lambda r: _leak(r, block=True, shift=True)), "step"),
        "@3's own one-way records": (edit(lambda r: _leak(r, records=True)), "step"),
        "a calcium pump on other rows": (edit(_calcium), "step"),
        "a neutral face on other rows": (edit(_neutral_face), "step"),
        "the water family": (edit(_water), "step"),
    }
    for solver in FIELD_SOLVERS:
        changed = edit(lambda r, s=solver: r["execution"].update(field_solver=s))
        out[f"field solver {solver}"] = (changed, "step")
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
    operator) is its inner's, through its own maps."""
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


def operators_refused(raw):
    """{operator: [its refusals]} of the composite's refusal beside the booking, for C."""
    from types import SimpleNamespace

    from cells.definitions.specs import parse_spec
    from cells.models import pump_composite
    from cells.registry import operators

    spec = parse_spec(copy.deepcopy(raw))
    if not hasattr(pump_composite, "exact_patch_errors"):
        return "no refusal at this tree"
    return {
        op.LAW_ID: pump_composite.exact_patch_errors(
            [(SimpleNamespace(LAW_ID=op.LAW_ID), None)], spec
        )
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
        if path.stem == "C":
            try:
                record["operators"] = operators_refused(raw)
            except Exception as error:  # A base tree refuses the pick at C's parse.
                record["operators"] = f"{type(error).__name__}: {error}"[:700]
    record["seconds"] = round(time.time() - started, 1)
    Path(out_path).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(record["revision"][:8], record["seconds"], "s")


if __name__ == "__main__":
    if sys.argv[1] == "defs":
        defs(sys.argv[2])
    else:
        probe(sys.argv[2], sys.argv[3], sys.argv[4])
