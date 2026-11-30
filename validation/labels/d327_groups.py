"""D327's probe for FR-58's L1 (groups; /mnt/workspaces/Cells/fr58-plan-20261129/PLAN.md §6.2): what
newly parses beside the label owner's groups, each with its check or a refusal by name. Host only:
parses, bindings, plans and a few of the composite's own host steps (split_step, NumPy); nothing is
compiled.

**The worlds,** invented, each written once as JSON at the build's head (`defs`) and read by `probe`
at any tree, so that a base tree, which refuses `groups` at its parse, reads the same definitions:
- each of the nine admitted partners beside groups (validation/labels/group_fixtures.partner_world:
  the reactions alone, turnover, exchange, replacement@1, the compartments, water, the coupling's
  two versions and the router), stepped four times;
- a carrier moved inside the inner step: the example on the base fixture's face (face_0, ecs_0 to
  the held bath), which every carrier crosses, an uncharged face that in_step_errors follows;
- FR-58's option (b) (L2; validation/labels/cycle_fixtures.py, registered laws only):
  host_p_world's NAD, Q and cytochrome c bodies as complete-cycle groups, together and each
  alone, stepped twice (a host step of that world takes about 28 s); the bodies without the
  statement, refused; and the bodies beside the inner model's options and FR-50's records on the
  converting populations (cycles_options);
- the example beside the inner model's options: X2, RK4, IMEX Euler, the implicit-conductances
  tableau, each field solver, the projective mode, fine windows, batches, vector windows, the
  device's row checks, and, on a gate-free K leak on the cell's wall, FR-51's block, FR-64's shift
  and @3's own one-way records (validation/rotary_load/d327_probe.py's forms).

**The refused operators:** every operator law the registry holds outside GROUP_PARTNERS, each given
to the allow-list beside the example's groups (species_labels.partner_errors), which must refuse it
by name.

**Each outcome:** `stepped` (it parses, binds and takes its host steps, every one valid, the host's
checks pass on its rows, and, where rows are labelled, the closure diagnostic stays within CLOSURE
and every row's shares a partition within PARTITION at every row), `parses` (it parses and plans,
where nothing is stepped), `refused` with its message, or `failed` with an error that names nothing
(which the landing must not carry), or with what the labelled rows gave beyond their bounds.

Usage (PYTHONPATH at the tree and the checkout's root, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
    python -B -m validation.labels.d327_groups defs DIR          (at the head: DIR/*.json)
    python -B -m validation.labels.d327_groups probe TREE DIR OUT.json
"""

import copy
import json
import sys
import time
from pathlib import Path

STEPS = 4
CYCLE_STEPS = 2  # Option (b)'s worlds: host_p_world's host step takes about 28 s.
CLOSURE = 1e-12  # The rounding class's bound over four steps is 5.7e-14 (32 (8 + 8) u); a lost or
# misrouted carry is at least 1e-6 of these worlds' amounts.
PARTITION = 64 * 2.0**-52
FINE = {"method": "cells.execution.fixed_fine_windows@1", "dt": 1 / 128,
        "windows": [{"start_time": 0.0, "end_time": 2 / 64}]}  # fmt: skip


def defs(directory):
    """Write every world (the module docstring) from the head's fixtures."""
    from validation.labels import group_fixtures as gf

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for partner in gf.PARTNERS:
        (out / f"partner_{partner}.json").write_text(
            json.dumps(gf.partner_world(partner), indent=1), encoding="utf-8"
        )
    raw, groups = gf.example(nodes=gf.BOTH, end=4 / 64, face=True)
    (out / "carrier_on_a_face.json").write_text(json.dumps(gf.with_groups(raw, groups), indent=1),
                                                encoding="utf-8")  # fmt: skip
    raw, groups = gf.example(nodes=gf.BOTH, end=4 / 64)
    (out / "options.json").write_text(json.dumps(gf.with_groups(raw, groups), indent=1),
                                      encoding="utf-8")  # fmt: skip
    try:  # FR-58's option (b) (L2), where the head has it.
        from validation.labels import cycle_fixtures as cf
    except ImportError:
        cf = None
    if cf is not None:
        bodies = cf.bodies()
        worlds = {"cycles_bodies": bodies, "cycles_options": bodies}
        worlds.update({f"cycles_{g['id']}": [g] for g in bodies})
        worlds["cycles_no_statement"] = [{k: v for k, v in g.items() if k != "cycles"}
                                         for g in bodies]  # fmt: skip
        for name, chosen in worlds.items():
            world = cf.bodies_world(steps=CYCLE_STEPS, groups=chosen, one_way=False)
            (out / f"{name}.json").write_text(json.dumps(world, indent=1), encoding="utf-8")
    print("wrote", sorted(p.name for p in out.iterdir()))


def cycle_options(raw):
    """{option: (the edited definition, how it is tried)} for option (b)'s bodies world: the inner
    model's options as for L1's, and FR-50's one-way records on the converting populations."""
    from validation.rotary_load import d327_probe as rotary

    def edit(change):
        out = copy.deepcopy(raw)
        change(out)
        return out

    def records(r):
        for t in r["model"]["transporters"]:
            if t["id"] in ("c1", "c3", "c4", "dh"):
                t["one_way"] = True

    out = {
        "as declared": (raw, "step"),
        "X2": (edit(lambda r: r["execution"].update(energy_check=copy.deepcopy(rotary.X2))),
               "step"),  # fmt: skip
        "RK4": (edit(lambda r: r["execution"].update(solver=rotary.RK4)), "step"),
        "IMEX Euler": (edit(lambda r: r["execution"].update(solver=rotary.EULER)), "step"),
        "implicit conductances": (edit(lambda r: r["execution"].update(solver=rotary.IMPLICIT)),
                                  "step"),  # fmt: skip
        "projective": (edit(lambda r: r["execution"].update(
            projective=copy.deepcopy(rotary.PROJECTIVE))), "step"),  # fmt: skip
        "fine windows": (edit(lambda r: r["execution"].update(fine_windows=copy.deepcopy(FINE))),
                         "step"),  # fmt: skip
        "batch": (raw, "batch"),
        "vector windows": (raw, "vector"),
        "device row checks": (raw, "device"),
        "FR-50's records on the converting populations": (edit(records), "step"),
    }
    for solver in rotary.FIELD_SOLVERS:
        out[f"field solver {solver}"] = (
            edit(lambda r, s=solver: r["execution"].update(field_solver=s)), "step"
        )
    return out


def options(raw):
    """{option: (the edited definition, how it is tried)} for the options world."""
    from validation.rotary_load import d327_probe as rotary

    def edit(change):
        out = copy.deepcopy(raw)
        change(out)
        return out

    out = {
        "as declared": (raw, "step"),
        "X2": (
            edit(lambda r: r["execution"].update(energy_check=copy.deepcopy(rotary.X2))),
            "step",
        ),
        "RK4": (edit(lambda r: r["execution"].update(solver=rotary.RK4)), "step"),
        "IMEX Euler": (edit(lambda r: r["execution"].update(solver=rotary.EULER)), "step"),
        "implicit conductances": (edit(lambda r: r["execution"].update(solver=rotary.IMPLICIT)),
                                  "step"),  # fmt: skip
        "projective": (edit(lambda r: r["execution"].update(
            projective=copy.deepcopy(rotary.PROJECTIVE))), "step"),  # fmt: skip
        "fine windows": (edit(lambda r: r["execution"].update(fine_windows=copy.deepcopy(FINE))),
                         "step"),  # fmt: skip
        "batch": (raw, "batch"),
        "vector windows": (raw, "vector"),
        "device row checks": (raw, "device"),
        "FR-51's block": (edit(lambda r: rotary._wall_leak(r, block=True)), "step"),
        "FR-64's shift": (edit(lambda r: rotary._wall_leak(r, block=True, shift=True)), "step"),
        "@3's own one-way records": (edit(lambda r: rotary._wall_leak(r, records=True)), "step"),
    }
    for solver in rotary.FIELD_SOLVERS:
        out[f"field solver {solver}"] = (
            edit(lambda r, s=solver: r["execution"].update(field_solver=s)), "step"
        )
    return out


def tried(raw, how, steps=STEPS):
    """The outcome of one definition: (stepped | parses | refused | failed, detail)."""
    import numpy as np

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError, parse_spec
    from cells.execution.errors import NumericalError
    from cells.registry.models import get_model

    try:
        spec = parse_spec(copy.deepcopy(raw))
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
            for k in range(steps):
                values = cs.control_values(spec, [k * dt])
                control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in values))
                state, valid = model.split_step(state, dt, control, p, xp=np)
                if not bool(valid):
                    return "failed", f"step {k + 1} refused its validity"
                rows.append(state)
        history = model.STATE_TYPE(*(np.stack(v) for v in zip(*rows, strict=True)))
        model.check_values(history, spec, steps=np.arange(steps + 1))
        return labelled_rows_hold(history)
    except (ConfigError, NumericalError, ValueError) as error:
        return "refused", f"{type(error).__name__}: {error}"[:700]
    except Exception as error:  # Recorded: an error that names nothing.
        return "failed", f"{type(error).__name__}: {error}"[:700]


def labelled_rows_hold(history):
    """("stepped", what the labelled rows gave) where the closure diagnostic stays within CLOSURE
    and every row's shares a partition within PARTITION at every saved row; ("failed", why)
    otherwise. A world without labelled rows is stepped as it is."""
    import numpy as np

    closure = np.asarray(getattr(history, "label_closure_relative", np.zeros((1, 0))))
    if closure.size == 0:
        return "stepped", None
    worst = float(closure.max())
    partition = 0.0
    for name in ("label_share", "label_outside_share"):
        shares = np.asarray(getattr(history, name))  # [row, labelled, label, node]
        if shares.size:
            partition = max(partition, float(np.abs(shares.sum(axis=2) - 1.0).max()))
            if shares.min() < 0:
                return "failed", f"{name} has a negative share, {float(shares.min())!r}"
    detail = f"closure at most {worst:.3e}, partition within {partition:.3e}"
    if worst > CLOSURE or partition > PARTITION:
        return "failed", detail
    return "stepped", detail


def refused_operators(raw):
    """{law: the allow-list's message} for every registered operator law outside GROUP_PARTNERS,
    each given beside the example's groups (species_labels.partner_errors), or a note at a tree
    without the allow-list."""
    from types import SimpleNamespace

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import parse_spec
    from cells.operators import OPERATORS
    from cells.operators import species_labels as sl

    if not hasattr(sl, "partner_errors"):
        return "no allow-list at this tree"
    spec = parse_spec(copy.deepcopy(raw))
    real = cs.entries
    out = {}
    try:
        for law in OPERATORS:
            if law in sl.GROUP_PARTNERS or law == sl.LAW_ID:
                continue
            fake = (SimpleNamespace(LAW_ID=law, LABEL_OWNER=False), None, None)
            sl.composite_spec.entries = lambda s, fake=fake: [*real(s), fake]
            errors = sl.partner_errors(spec)
            out[law] = errors[0] if errors else "ADMITTED (no refusal)"
    finally:
        sl.composite_spec.entries = real
    return out


def identity(tree):
    from validation.rotary_load import d327_probe as rotary

    return rotary.identity(tree)


def probe(tree, directory, out_path):
    started = time.time()
    record = dict(**identity(tree), worlds={})
    for path in sorted(Path(directory).glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        trials = options(raw) if path.stem == "options" else {"as declared": (raw, "step")}
        if path.stem == "cycles_options":
            trials = cycle_options(raw)
        steps = CYCLE_STEPS if path.stem.startswith("cycles_") else STEPS
        rows = {}
        for option, (edited, how) in trials.items():
            outcome, detail = tried(edited, how, steps)
            rows[option] = [outcome, detail]
            print(path.stem, option, outcome, (detail or "")[:160], flush=True)
        record["worlds"][path.stem] = rows
        if path.stem == "options":
            try:
                record["refused_operators"] = refused_operators(raw)
            except Exception as error:  # A tree that refuses groups at its parse.
                record["refused_operators"] = f"{type(error).__name__}: {error}"[:700]
    record["seconds"] = round(time.time() - started, 1)
    Path(out_path).write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    failed = [(w, o) for w, rows in record["worlds"].items()
              for o, (outcome, _) in rows.items() if outcome == "failed"]  # fmt: skip
    print("failed:", failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1] == "defs":
        defs(sys.argv[2])
    else:
        sys.exit(probe(sys.argv[2], sys.argv[3], sys.argv[4]))
