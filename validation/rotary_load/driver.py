"""The rotary-load driver: one run of rotary-load-v1 in its own process, written as one record (its spec folder's
TABLE.md §3).

The record holds the run's table entry, every key of TABLE §3 but `record` and `record_sha256`, which the exporter
(validation/rotary_load/exporter.py) adds. Every value is read from the engine's own states, readouts, definitions,
ledgers and messages; the driver forms nothing that needs a second run (TABLE §1).

**A run of arms 3 to 5.** The world is `worlds.definition` of the job's block at its step, X2 declared where the
job's `energy_check` is, and the job's `submitted` edits, where it has any, made to that declaration alone
(`declaration`: the format sample's refusals, TABLE §7). It is parsed and bound, then stepped in windows of one step
with full recording and host row checks (`iter_windows(spec, WindowPolicy(1, "full"))`), so that a refused or stopped
run keeps every row before the one that failed, and that row's time is exact.
- **The echo** (TABLE §4): read back from the parsed definition, projected onto the block's keys; a plant whose
  patch declares a change there (P3's slip) gives it by its module's `echoed`. A run refused before any step echoes
  its world's block as registered, with its step_s (`worlds.expected_echo`), whatever it submitted: the declaration
  submitted is its `definition`.
- **Rows:** t = 0 and every registered output the step divides (`worlds.output_times`).
- **Series** (READOUTS.md §1), each from the engine's own field of the row's saved state, or its readout at the row:
  `theta` rotor_angle_rad, `drag_heat` rotor_dissipated_energy_pJ, `external_work` rotor_external_work_pJ,
  `population_work` rotor_population_energy_pJ, `kinetic_heat` cycle_dissipated_energy_pJ, `forward` and `reverse`
  the turning mode's cycle_forward_fmol and cycle_backward_fmol, `omega` the readout rotor_speed_rad_s
  (observe_history: the root at the row's state, with the controls in force at its time), `n_P` and `n_N` the ion's
  physical amounts in the cell and the outside node (fmol), `V_PN` the patch's membrane_voltage_V × 1000 (mV: φ_P −
  φ_N, the cell being end a and P).
- **checks:** the engine's end-of-run pairs at the last row (cells.execution.ledger_pairs.end_pairs): each ledger's
  residual and its tolerance, X2's pair for the energy ledger under X2.
- **A restart** (variant "restart at <t> s"): the first leg runs to t and writes its checkpoint, X2's record with it
  (cells.records.io.write_snapshot); a second process (`resume`) loads it (load_snapshot) and runs to the end. The
  entry is the second leg's: its rows from t on, t's row first (reading 2's P16), and `restart`.
- **A plant:** its patch, validation/rotary_load/plants/<id>.py, whose ID and CHANGE are the job's plant and
  variant, is applied in the run's own process (each leg's) before the world is built, and named in `host_patch`
  with its sha256.

**A run of arm 6,** the register: `worlds.register_definition` for each of the block's lanes, each parsed, and run
as lanes of one program (cells.models.assembly_lineages_v2.runner.run_lanes). `t` is [end_s], `series` is {}, and
`lanes` holds READOUTS.md §2's arrays from each lane's final state, in lane order.

**The first-run rule** (the protocol's §8): a registered world, recognised by value (`worlds.registered`: its block
equals one of the registered inputs.json's), is stepped only by a job marked `registered`, whose strings note (the
ROTARY_LOAD_STRINGS path, the registered strings note) names as its `revision` the very code that runs (`source`'s
engine_revision, from the registration tag's frozen snapshot). Every other job of a registered world is refused before
any step, and the rule fails closed where the registered inputs are not found.

**The refusal kinds** (TABLE §5; README.md lists them):
- `definition`: a refusal at parse or binding that names no value outside a declared domain;
- `domain`: at parse or binding, a refusal by a domain's name (DOMAIN_REFUSALS: a population's parameter outside its
  range, a number below its bound, a lock that is not the integer 0 or 1, a free rotor without drag); at admission,
  the step's explicit-rate bounds; at run time, a step whose stage the engine's validity refuses where its conditions,
  run on the refused step's start state, name it: the rotor axis's (cells.kinds.transporter.turning_refusals: the
  argument bound, the root's check) and the populations' stage domain (their evaluation's validity), every name found
  recorded after NAMES_SEPARATOR in the order run;
- `check`: the engine's own ledger, dissipation or X2 check stopped the run at a completed row; `time_s` is that row's;
- `harness`: anything the engine did not raise (the driver, memory, a crash, its time limit), and a run-time refusal
  that no condition names.

Usage (PYTHONPATH at a snapshot or the checkout, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
  python -B -m validation.rotary_load.driver run JOB_JSON RECORD_JSON
  python -B -m validation.rotary_load.driver parse JOB_JSON PARSE_JSON   (a parse-only pass: no step)
"""

import argparse
import copy
import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from validation.rotary_load import worlds

JOB_KIND = "rotary-load job, version 1"
RECORD_KIND = "rotary-load engine run record, version 1"
PARSE_KIND = "rotary-load parse-only record, version 1"
HERE = Path(__file__).resolve().parent
RESTART = re.compile(r"restart at (?P<t>[0-9.eE+-]+) s")
NAMES_SEPARATOR = " || names: "
THROUGH = (
    "cells.records.io.write_snapshot at the restart's time, X2's record with it, loaded by "
    "cells.records.io.load_snapshot in a second process"
)
DOMAIN_REFUSALS = (  # A refusal at parse or binding by a domain's name (TABLE §5), each a pattern of its message.
    r"parameter \w+ is (at least|at most|positive|an integer)",
    r"must be finite and (nonnegative|positive)",
    r"must be an integer in \[",
    r"is the integer 0 \(free\) or 1",
    r"a free rotor's drag is positive",
    r"exceeds float64 range",
    r"IMEX step exceeds",
)
LOCKED_SERIES = ("theta", "omega", "drag_heat", "external_work")
TURNED_SERIES = ("population_work", "kinetic_heat", "forward", "reverse")
POOL_SERIES = ("n_P", "n_N", "V_PN")


class TimeLimit(Exception):
    """A harness condition of the driver: the run stopped before a given step (no engine exception)."""


class Refused(Exception):
    """The first-run rule: a registered world is stepped only by the registered run."""


# ------------------------------------------------------------------ provenance


def source():
    """TABLE §3 `source`: the code on PYTHONPATH, from its snapshot's record or the checkout's git state."""
    import jax
    import scipy

    import cells
    from cells.execution import blas_threads

    root = Path(cells.__file__).resolve().parents[2]
    snap = root / "SNAPSHOT.json"
    if snap.exists():
        data = json.loads(snap.read_text())
        revision = data.get("git_revision")
        dirty = not bool(data.get("clean", not data.get("selected_status_porcelain_v1_z")))
        patch = data.get("patch_sha256")
    else:
        git = ["git", "-C", str(root)]
        revision = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        diff = subprocess.run([*git, "diff", "HEAD", "--binary"], capture_output=True).stdout
        status = subprocess.run([*git, "status", "--porcelain", "--untracked-files=all", "--", "src", "validation"],
                                capture_output=True).stdout  # fmt: skip
        dirty, patch = bool(diff or status), hashlib.sha256(diff).hexdigest()
    threads = {lib.get("num_threads") for lib in blas_threads.libraries()}
    return dict(
        engine_revision=revision,
        checkout_dirty=bool(dirty),
        snapshot=str(root),
        snapshot_patch_sha256=patch or hashlib.sha256(b"").hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        jax=jax.__version__,
        blas_threads=int(next(iter(threads))) if len(threads) == 1 else -1,
        machine=platform.machine(),
    )


def runtime_extra():
    import jax
    import jaxlib

    return dict(jaxlib=jaxlib.__version__, jax_enable_x64=bool(jax.config.jax_enable_x64),
                jax_platforms=os.environ.get("JAX_PLATFORMS", ""), cpu_affinity=sorted(os.sched_getaffinity(0)))  # fmt: skip


# ------------------------------------------------------------------ the first-run rule


def strings_note():
    path = os.environ.get("ROTARY_LOAD_STRINGS")
    return json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).is_file() else None


def first_run_rule(job):
    """Refuse, before any step, a job of a registered world (by value) that is not the registered run at the
    registration tag's code (the module docstring), and a registered job that would submit an edited declaration."""
    if job.get("registered") and job.get("submitted"):
        raise Refused("refused: a registered run submits its world's declaration as built, with no edit")
    world = worlds.registered(job["block"])
    if world is None:
        return
    if not job.get("registered"):
        raise Refused(f"refused: the job's world is the registered {world!r}; only its registered run steps it")
    note = strings_note()
    revision = source()["engine_revision"]
    if note is None or note.get("revision") != revision:
        raise Refused(
            f"refused: the registered {world!r} steps only at the strings note's revision (ROTARY_LOAD_STRINGS), "
            f"and the code here is {revision}"
        )


# ------------------------------------------------------------------ the entry


def ids_of(raw):
    """TABLE §3 `ids` of a definition (the engine's spec.to_dict(), or the declaration submitted where the parse
    refused it): the model and solver, and the kinds, laws and operators it declares (the README's rule: the cycle
    laws of the declared populations; the reaction laws of the register's steps)."""
    raw = raw.to_dict() if hasattr(raw, "to_dict") else raw
    if "world" in raw["model"]:  # The register.
        steps = raw["model"]["world"]["steps"]
        return dict(model=raw["model"]["id"], solver="", kinds=[], laws=sorted({s["law"] for s in steps}),
                    operators=[])  # fmt: skip
    declared = raw["model"].get("transporters") or {"populations": []}
    laws = sorted({p["law"] for p in declared.get("populations", [])})
    kinds = [worlds.KIND] if "transporters" in raw["model"] else []
    operators = sorted(op["law"] for op in raw["model"].get("operators", []))
    return dict(model=raw["model"]["id"], solver=raw["execution"]["solver"], kinds=kinds, laws=laws,
                operators=operators)  # fmt: skip


def execution_of(raw):
    """TABLE §3 `execution`, read back from the execution the engine ran (or the one submitted where the parse
    refused it): X2's block as {id, cap, other}, `other` every key of X2's declared block but its two (so exactly
    {}), and the material tolerance."""
    raw = (raw.to_dict() if hasattr(raw, "to_dict") else raw)["execution"]
    if "material_balance_atol_fmol" not in raw:  # The register: no X2, no material tolerance.
        return dict(energy_check=None, material_tolerance_fmol=None)
    block = raw.get("energy_check")
    check = None
    if block is not None:
        check = dict(id=block["check"], cap=float(block["integration_error_cap"]),
                     other={k: v for k, v in block.items() if k not in ("check", "integration_error_cap")})  # fmt: skip
    tolerances = set(raw["material_balance_atol_fmol"].values())
    if len(tolerances) != 1:
        raise worlds.WorldError("a world of this registration holds one material tolerance")
    return dict(energy_check=check, material_tolerance_fmol=float(tolerances.pop()))


def declaration(job):
    """The declaration a job submits: its world's definition at its step (worlds.definition), with each of the job's
    `submitted` edits, [path, value], made to the declaration alone. The block stays the world's as registered, so a
    run the edit refuses at parse echoes that block, and its `definition` holds the edit (TABLE §4)."""
    definition = worlds.definition(job["block"], job["step_s"], energy_check=job.get("energy_check"))
    for path, value in job.get("submitted") or ():
        *parents, last = path
        node = definition
        try:
            for key in parents:
                node = node[key]
            node[last]  # noqa: B018 - an edit replaces a value the declaration holds.
        except (KeyError, IndexError, TypeError):
            raise worlds.WorldError(f"the submitted edit {path!r} names no value of the declaration") from None
        node[last] = copy.deepcopy(value)
    return definition


def _entry(job):
    """The entry's keys that come from the job alone; the rest are filled as the run goes. `inputs` starts as the
    echo of a run refused before any step: the world's block as registered, with step_s (TABLE §4)."""
    return dict(
        status="completed",
        world=job["world"],
        variant=job.get("variant"),
        plant=job.get("plant"),
        ids=None,
        step_s=None if job["step_s"] is None else float(job["step_s"]),
        steps=None if job["step_s"] is None else worlds.on_grid(job["block"]["end_s"], job["step_s"]),
        seed=job.get("seed"),
        execution=None,
        t=[],
        series={},
        lanes={},
        inputs=worlds.expected_echo(job["block"], job["step_s"]),
        definition=None,
        checks={},
        restart=None,
        host_patch=None,
        refusal=None,
        source=source(),
    )


def _plant(job):
    """The plant's patch module for the job's plant, applied now, or None (each process applies its own)."""
    plant = job.get("plant")
    if plant is None:
        return None
    module = importlib.import_module(f"validation.rotary_load.plants.{plant.lower()}")
    if (module.ID, module.CHANGE) != (plant, job.get("variant")):
        raise RuntimeError(f"the patch {module.__name__} is {module.ID!r}, {module.CHANGE!r}, not the job's plant and variant")
    module.apply()
    return module


def host_patch(module, job):
    path = Path(module.__file__)
    return dict(id=job["plant"], change=job.get("variant"), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def restart_time(job):
    match = RESTART.fullmatch(job.get("variant") or "")
    return None if match is None else float(match["t"])


# ------------------------------------------------------------------ the series


class Reader:
    """READOUTS.md §1's series at saved rows, from the engine's own fields and readouts (the module docstring)."""

    def __init__(self, spec, model, p, block):
        self.spec, self.model, self.p, self.block = spec, model, p, block
        self.turned = block["rotor"]["turned"]
        self.pools = block.get("membrane") is not None
        self.ids = list(spec.model.species_ids)
        self.cells = [c.id for c in spec.model.cells]
        self.outside = [c.id for c in spec.model.extracellular]

    def names(self):
        return [*LOCKED_SERIES, *(TURNED_SERIES if self.turned else ()), *(POOL_SERIES if self.pools else ())]

    def series(self, rows):
        """{name: [value per row]} at rows [(t, state)], in the rows' order."""
        if not rows:
            return {}
        times = np.array([t for t, _ in rows])
        history = type(rows[0][1])(*(np.stack([np.asarray(getattr(s, f)) for _, s in rows])
                                     for f in type(rows[0][1])._fields))  # fmt: skip
        observed = self.model.observe_history(times, history, self.p, times, self.spec)
        omega = np.asarray(observed.rotor_speed_rad_s)[:, 0]
        out = {name: [] for name in self.names()}
        for k, (_, state) in enumerate(rows):
            out["theta"].append(float(np.asarray(state.rotor_angle_rad)[0]))
            out["omega"].append(float(omega[k]))
            out["drag_heat"].append(float(np.asarray(state.rotor_dissipated_energy_pJ)[0]))
            out["external_work"].append(float(np.asarray(state.rotor_external_work_pJ)[0]))
            if self.turned:
                out["population_work"].append(float(np.asarray(state.rotor_population_energy_pJ)[0]))
                out["kinetic_heat"].append(float(np.asarray(state.cycle_dissipated_energy_pJ)[0]))
                out["forward"].append(float(np.asarray(state.cycle_forward_fmol)[0, 0]))
                out["reverse"].append(float(np.asarray(state.cycle_backward_fmol)[0, 0]))
            if self.pools:
                cells, outside = self.model.physical_amounts(state, self.p)
                ion = self.ids.index(worlds.ION)
                out["n_P"].append(float(np.asarray(cells)[ion, self.cells.index(worlds.CELL)]))
                out["n_N"].append(float(np.asarray(outside)[ion, self.outside.index(worlds.NODE)]))
                out["V_PN"].append(float(np.asarray(observed.membrane_voltage_V)[k, 0]) * 1e3)
        return out


# ------------------------------------------------------------------ refusals


def domain_name(message):
    """The domain refusal's pattern that `message` meets, or None."""
    for pattern in DOMAIN_REFUSALS:
        if re.search(pattern, message):
            return pattern
    return None


def classify(error, model=None, condition=None):
    """(kind, details) of a refusal (the module docstring's mapping). `condition`: a callable giving the engine's own
    names for a run-time refusal that no check names, or None."""
    from cells.definitions.specs import ConfigError
    from cells.execution import energy_check
    from cells.execution.errors import NumericalError, failed_check

    message = str(error)
    raised = f"{type(error).__module__}.{type(error).__qualname__}"
    if isinstance(error, TimeLimit):
        return "harness", dict(raised=None, named=True, name="the driver's time limit")
    if isinstance(error, ConfigError):
        name = domain_name(message)
        return ("domain" if name else "definition"), dict(raised=raised, named=name is not None, name=name)
    if isinstance(error, NumericalError):
        if message.startswith(energy_check.MESSAGE):
            return "check", dict(raised=raised, named=True, name="X2")
        if model is not None:
            check = failed_check(message, tuple(model.DEVICE_CHECKS), model.device_failure_message)
            if check is not None and check != "domain":
                return "check", dict(raised=raised, named=True, name=check)
        found, failed = [], None
        if condition is not None:
            try:
                found = condition()
            except Exception as problem:  # noqa: BLE001 - a naming that fails names nothing, and is recorded.
                failed = f"{type(problem).__name__}: {problem}"[:500]
        if found:
            return "domain", dict(raised=raised, named=True, name=found[0], names=list(found))
        return "harness", dict(raised=raised, named=False, name=None, condition_failed=failed)
    return "harness", dict(raised=raised, named=False, name=f"the driver: {type(error).__name__}")


def control_at(spec, t):
    from cells.definitions.surface_pump_v3_spec import control_values

    controls = control_values(spec, [t])
    return type(controls)(*(np.asarray(v[0]) for v in controls))


def _condition(spec, model, p, last):
    """A callable giving the engine's own names for a refused step's stage, run on the step's start state `last`
    ((step, t, state)): the rotor axis's turning_refusals, then the populations' stage domain."""

    def names():
        from cells.kinds import transporter
        from cells.models import surface_pump_v3

        _, t, state = last
        control = control_at(spec, t)
        structure = model.structure
        values = surface_pump_v3.readouts(state, control, p, xp=np, structure=structure)
        potentials = np.asarray(values.field.potential_V)
        found = [f"{name} (population {k})" for k, name in transporter.turning_refusals(state, potentials, control, p)]
        e = transporter._evaluate(state, potentials, control, p, xp=np)
        invalid = [int(k) for k in np.flatnonzero(~np.asarray(e.valid))]
        found += [f"the cycle kind's stage domain (population {k})" for k in invalid if not found]
        return found

    return names


# ------------------------------------------------------------------ the run


def run(job, out, *, leg=None):
    """Run one job and write its record to `out`. `leg`: the resumed leg of a restart ({"snapshot"})."""
    import jax

    jax.config.update("jax_enable_x64", True)
    started = time.time()
    first_run_rule(job)
    if "register" in job["block"]:
        return run_register(job, out, started)
    from cells.definitions.specs import parse_spec
    from cells.execution import runner
    from cells.execution.ledger_pairs import end_pairs
    from cells.execution.state import initialise
    from cells.execution.windows import WindowPolicy, iter_windows, merge_diagnostics
    from cells.registry.models import get_model

    plant = _plant(job)
    record = dict(kind=RECORD_KIND, run=job["run"], arm=job["arm"], job=job, entry=_entry(job),
                  extra=dict(runtime=runtime_extra()))  # fmt: skip
    entry = record["entry"]
    if plant is not None:
        entry["host_patch"] = host_patch(plant, job)
    try:
        definition = declaration(job)
    except worlds.WorldError as error:  # The tooling's: no engine refusal.
        return _refused(record, "harness", str(error), dict(name="the worlds' builder"), started, out)
    entry["definition"] = definition
    entry["ids"], entry["execution"] = ids_of(definition), execution_of(definition)
    try:
        spec = parse_spec(copy.deepcopy(definition))
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
        grid = np.asarray(runner.timeline(spec, energy_check=True))
    except Exception as error:  # noqa: BLE001 - every refusal at parse, binding or admission is an entry.
        kind, details = classify(error)
        return _refused(record, kind, str(error), details, started, out)
    entry["definition"] = spec.to_dict()
    entry["inputs"] = worlds.echo(entry["definition"], job["block"])
    if plant is not None and hasattr(plant, "echoed"):  # The plant's declared change of the echo alone (TABLE §4).
        entry["inputs"] = plant.echoed(entry["inputs"], entry["definition"])
    entry["ids"] = ids_of(spec)
    entry["execution"] = execution_of(spec)
    reader = Reader(spec, model, p, job["block"])
    dt = float(spec.execution.dt)
    saved = {worlds.on_grid(t, dt): t for t in worlds.output_times(job["block"], dt)}
    stop_at = None
    checkpoint = None
    if leg is not None:
        from cells.records.io import load_snapshot

        checkpoint = load_snapshot(leg["snapshot"]).checkpoint
        entry["restart"] = dict(time_s=float(checkpoint.time), step_index=int(checkpoint.step_index),
                                through=THROUGH)  # fmt: skip
    elif restart_time(job) is not None:
        stop_at = worlds.on_grid(restart_time(job), dt)
    start = checkpoint if checkpoint is not None else initialise(spec)
    state0 = type(start.state)(*(np.asarray(v) for v in start.state))
    rows = [(float(start.time), state0)] if int(start.step_index) in saved else []
    last = (int(start.step_index), float(start.time), state0)
    final = start
    diagnostics = {}
    limit = job.get("time_limit_step")
    try:
        for window in iter_windows(spec, WindowPolicy(1, "full"), checkpoint):
            merge_diagnostics(diagnostics, window.diagnostics)
            history = window.history
            for i, t in enumerate(np.asarray(window.times)):
                step = window.start_step + i
                if step <= last[0]:
                    continue  # A window's first row is the start, or the previous window's last.
                state = type(history)(*(np.asarray(v)[i] for v in history))
                if step in saved:
                    rows.append((float(t), state))
                last = (step, float(t), state)
            final = window.final
            if stop_at is not None and last[0] >= stop_at:
                return _first_leg(record, job, spec, final, out, started)
            if limit is not None and last[0] + 1 >= limit:
                raise TimeLimit(f"the driver's time limit stops the run before step {limit}")
    except Exception as error:  # noqa: BLE001 - a refusal at run time keeps its rows (TABLE §3).
        kind, details = classify(error, model, condition=_condition(spec, model, p, last))
        message = str(error)
        if details.get("names"):
            message += NAMES_SEPARATOR + "; ".join(details["names"])
        failed = last[0] + 1
        entry["status"] = "refused"
        entry["refusal"] = dict(kind=kind, message=message,
                                time_s=float(grid[failed]) if kind == "check" and failed < len(grid) else None)  # fmt: skip
        record["extra"]["refusal"] = details | dict(failed_step=failed, raised_message=str(error))
    entry["t"] = [t for t, _ in rows]
    entry["series"] = reader.series(rows)
    try:
        entry["checks"] = {name: dict(residual=r, tolerance=t)
                           for name, (r, t) in end_pairs(SimpleNamespace(spec=spec, final=final)).items()}  # fmt: skip
    except Exception as error:  # noqa: BLE001 - recorded only: a reading that fails is recorded as such.
        record["extra"]["checks_unread"] = f"{type(error).__name__}: {error}"[:300]
    record["extra"]["diagnostics"] = diagnostics
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def _refused(record, kind, message, details, started, out):
    """A refusal before any step: no rows, the definition as submitted, and the world's block as registered with
    the run's step_s (TABLE §4)."""
    entry = record["entry"]
    entry["status"] = "refused"
    entry["refusal"] = dict(kind=kind, message=message, time_s=None)
    record["extra"]["refusal"] = details
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def _first_leg(record, job, spec, checkpoint, out, started):
    """A restart's first leg: its checkpoint written, the second leg run in its own process, whose record is the
    run's (the module docstring)."""
    from cells.records.io import write_snapshot

    out = Path(out)
    snapshot = out.with_name(out.stem + ".checkpoint")
    write_snapshot(snapshot, spec, checkpoint)
    leg = dict(snapshot=str(snapshot), first_leg_seconds=time.time() - started)
    leg_path = out.with_name(out.stem + ".leg.json")
    leg_path.write_text(json.dumps(leg, indent=1) + "\n")
    job_path = out.with_name(out.stem + ".job.json")
    job_path.write_text(json.dumps(job, indent=1) + "\n")
    done = subprocess.run([sys.executable, "-B", "-m", "validation.rotary_load.driver", "resume", str(job_path),
                           str(leg_path), str(out)], capture_output=True, text=True, env=os.environ)  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f"the restart's second leg failed: {done.stderr[-2000:]}")
    return json.loads(out.read_text())


def _write(record, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=True) + "\n")
    return record


# ------------------------------------------------------------------ arm 6


LANE_ARRAYS = ("start", "final", "forward", "reverse", "supplied_drive_hi", "supplied_drive_lo", "supplied_load_lo",
               "supplied_load_hi", "reservoir_work", "heat")  # fmt: skip


def run_register(job, out, started):
    """Arm 6: the register's lanes as one program (the module docstring)."""
    from cells.definitions.specs import parse_spec
    from cells.models.assembly_lineages_v2 import runner as lanes_runner

    record = dict(kind=RECORD_KIND, run=job["run"], arm=job["arm"], job=job, entry=_entry(job),
                  extra=dict(runtime=runtime_extra()))  # fmt: skip
    entry = record["entry"]
    block = job["block"]
    count = block["register"]["lanes"]
    try:
        if job.get("submitted"):
            raise worlds.WorldError("the register's lanes take no submitted edit")
        definitions = [worlds.register_definition(block, lane, job["seed"]) for lane in range(count)]
    except worlds.WorldError as error:
        return _refused(record, "harness", str(error), dict(name="the worlds' builder"), started, out)
    entry["definition"] = dict(lanes=count, lane_0=definitions[0],
                               lanes_differ_in="execution.stream.lineage = the lane, model.world.founder's state "
                                               "the lane mod 3")  # fmt: skip
    entry["ids"], entry["execution"] = ids_of(definitions[0]), execution_of(definitions[0])
    try:
        specs = [parse_spec(copy.deepcopy(d)) for d in definitions]
    except Exception as error:  # noqa: BLE001
        kind, details = classify(error)
        return _refused(record, kind, str(error), details, started, out)
    lane0 = specs[0].to_dict()
    entry["definition"]["lane_0"] = lane0
    entry["inputs"] = worlds.register_echo(lane0, block, lanes=len(specs))
    entry["ids"] = ids_of(specs[0])
    entry["execution"] = execution_of(specs[0])
    try:
        runs = lanes_runner.run_lanes(specs)
    except Exception as error:  # noqa: BLE001
        kind, details = classify(error)
        return _refused(record, kind, str(error), details, started, out)
    names = list(specs[0].model.world.place_names)
    states = [names.index(f"R{i}@pool") for i in range(3)]
    holds = {key: names.index(f"{species}@pool") for key, species in (
        ("supplied_drive_hi", worlds.DRIVE[0]), ("supplied_drive_lo", worlds.DRIVE[1]),
        ("supplied_load_lo", worlds.LOAD[0]), ("supplied_load_hi", worlds.LOAD[1]))}  # fmt: skip
    lanes = {name: [] for name in LANE_ARRAYS}
    statuses, closures = set(), []
    for lane, one in enumerate(runs):
        final = one.final
        statuses.add(one.status)
        closures.append(one.closure)
        counts = np.asarray(final["counts"])
        fired = np.asarray(final["fired"])
        steps = fired.shape[0] // 2
        supplied = np.asarray(final["supplied"])
        (state,) = [i for i, k in enumerate(states) if counts[k] == 1]
        lanes["start"].append(lane % 3)
        lanes["final"].append(int(state))
        lanes["forward"].append(int(fired[:steps].sum()))
        lanes["reverse"].append(int(fired[steps:].sum()))
        for key, place in holds.items():
            lanes[key].append(int(round(float(supplied[place]))))
        lanes["reservoir_work"].append(float(final["work"]))
        lanes["heat"].append(float(final["heat"]))
    entry["t"] = [float(block["end_s"])]
    entry["lanes"] = lanes
    record["extra"]["statuses"] = sorted(statuses)
    record["extra"]["closures"] = closures[:4]
    if statuses != {"complete"}:
        entry["status"] = "refused"
        entry["refusal"] = dict(kind="harness", message=f"lanes ended {sorted(statuses)}", time_s=None)
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


# ------------------------------------------------------------------ a parse-only pass


def parse(job, out):
    """A parse-only pass: the world built, parsed and bound, with no step. It records pass or refuse, the echo and
    the IDs, and no number of the engine's (the protocol's §8: the builder's echo check)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from cells.definitions.specs import parse_spec
    from cells.registry.models import get_model

    record = dict(kind=PARSE_KIND, run=job["run"], status="parsed", refusal=None, inputs=None, ids=None,
                  source=source())  # fmt: skip
    try:
        if "register" in job["block"]:
            definition = worlds.register_definition(job["block"], 0, job["seed"])
            spec = parse_spec(definition)
            record["inputs"] = worlds.register_echo(spec.to_dict(), job["block"], lanes=job["block"]["register"]["lanes"])
        else:
            spec = parse_spec(declaration(job))
            get_model(spec.model).initial_values(spec)
            record["inputs"] = worlds.echo(spec.to_dict(), job["block"])
        record["ids"] = ids_of(spec)
        record["execution"] = execution_of(spec)
    except Exception as error:  # noqa: BLE001
        kind, details = classify(error)
        record["status"] = "refused"
        record["refusal"] = dict(kind=kind, message=str(error), name=details.get("name"))
        record["inputs"] = worlds.expected_echo(job["block"], job["step_s"])  # TABLE §4's, as the run's entry.
    return _write(record, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "parse"):
        one = sub.add_parser(command)
        one.add_argument("job")
        one.add_argument("out")
    resume = sub.add_parser("resume")
    resume.add_argument("job")
    resume.add_argument("leg")
    resume.add_argument("out")
    args = parser.parse_args(argv)
    job = json.loads(Path(args.job).read_text())
    if job.get("kind") != JOB_KIND:
        raise SystemExit(f"refused: a job is a {JOB_KIND!r}")
    try:
        if args.command == "run":
            run(job, args.out)
        elif args.command == "parse":
            parse(job, args.out)
        else:
            run(job, args.out, leg=json.loads(Path(args.leg).read_text()))
    except Refused as error:
        raise SystemExit(str(error)) from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
