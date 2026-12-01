"""The rotary-load-v2 cold driver: one run in its own process, written as one version-2 record.

Implements spec/CRITERIA.md §4 & baseline TABLE.md §3-§5:
- Strictly enforces cold execution (`JAX_ENABLE_COMPILATION_CACHE=false`, no cache dir env vars)
  before importing JAX and verifies `jax.config.jax_enable_compilation_cache` is False.
- Exports `cycle_one_way_gap_relative` alongside `forward` and `reverse` on every turned-rotor
  world across Arms 3, 4, and 5.
- Supports honest Arms 3-6, two-process checkpoint restart (`restart at <t> s`), X2 (`cap = 0.002`)
  on honest Arms 3-5 runs, and X2 off (`null`) on all plant runs (D417 reading 1) and Arm 6.
- Enforces the first-run rule: any registered world from `spec/worlds.json` (recognized by value)
  is refused before any step unless `registered=True` and `ROTARY_LOAD_V2_STRINGS` matches the
  running `engine_revision`.

Usage (PYTHONPATH at snapshot or checkout, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu,
       JAX_ENABLE_COMPILATION_CACHE=false):
  python -B -m validation.rotary_load_v2.driver run JOB_JSON RECORD_JSON
  python -B -m validation.rotary_load_v2.driver parse JOB_JSON PARSE_JSON
  python -B -m validation.rotary_load_v2.driver resume JOB_JSON LEG_JSON RECORD_JSON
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

from validation.rotary_load_v2.driver import worlds

JOB_KIND = "rotary-load job, version 2"
RECORD_KIND = "rotary-load engine run record, version 2"
PARSE_KIND = "rotary-load parse-only record, version 2"
STRINGS_KIND = "rotary-load registered strings, version 2"

RESTART = re.compile(r"restart at (?P<t>[0-9.eE+-]+) s")
NAMES_SEPARATOR = " || names: "
THROUGH = (
    "cells.records.io.write_snapshot at the restart's time, X2's record with it, loaded by "
    "cells.records.io.load_snapshot in a second process"
)
CACHE_ENV_VARS = (
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
    "JAX_COMPILATION_CACHE_MAX_SIZE",
    "CELLS_JAX_CACHE",
)
TRUTHY = frozenset({"1", "true", "yes", "on"})

DOMAIN_REFUSALS = (  # Parse/binding refusals by a domain's name (TABLE §5).
    r"parameter \w+ is (at least|at most|positive|an integer)",
    r"must be finite and (nonnegative|positive)",
    r"must be an integer in \[",
    r"is the integer 0 \(free\) or 1",
    r"a free rotor's drag is positive",
    r"exceeds float64 range",
    r"IMEX step exceeds",
)
LOCKED_SERIES = ("theta", "omega", "drag_heat", "external_work")
TURNED_SERIES = (
    "population_work",
    "kinetic_heat",
    "forward",
    "reverse",
    "cycle_one_way_gap_relative",
)
POOL_SERIES = ("n_P", "n_N", "V_PN")


class TimeLimit(Exception):
    """A harness condition of the driver: the run stopped before a given step."""


class Refused(Exception):
    """First-run, cold-execution, or job-contract refusal before stepping."""


# ------------------------------------------------------------------ cold execution


def enforce_cold_env(env=None):
    """Refuse if JAX compilation caching was enabled; otherwise force cold env settings.

    Must be called before importing `jax`.
    """
    target = os.environ if env is None else env
    flag = str(target.get("JAX_ENABLE_COMPILATION_CACHE", "")).strip().lower()
    if flag in TRUTHY or str(target.get("CELLS_JAX_CACHE", "")).strip():
        raise Refused(
            "refused: rotary-load-v2 requires cold execution (JAX_ENABLE_COMPILATION_CACHE=false)"
        )
    target["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    for key in CACHE_ENV_VARS:
        target.pop(key, None)
    return target


def cold_subprocess_env(base=None):
    """Return a sanitized cold environment dict for child processes."""
    env = dict(os.environ if base is None else base)
    enforce_cold_env(env)
    env.setdefault("JAX_ENABLE_X64", "1")
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def _configure_jax_cold():
    enforce_cold_env()
    import jax

    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_enable_x64", True)
    if bool(jax.config.jax_enable_compilation_cache):
        raise Refused("refused: jax_enable_compilation_cache remained True")
    return jax


# ------------------------------------------------------------------ provenance


def source():
    """TABLE §3 `source`: the code on PYTHONPATH, from SNAPSHOT.json or git state."""
    import jax
    import scipy

    import cells
    from cells.execution import blas_threads

    root = Path(cells.__file__).resolve().parents[2]
    snap = root / "SNAPSHOT.json"
    if snap.exists():
        data = json.loads(snap.read_text(encoding="utf-8"))
        revision = data.get("git_revision")
        dirty = not bool(data.get("clean", not data.get("selected_status_porcelain_v1_z")))
        patch = data.get("patch_sha256")
    else:
        git = ["git", "-C", str(root)]
        revision = subprocess.run(
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        diff = subprocess.run([*git, "diff", "HEAD", "--binary"], capture_output=True).stdout
        status = subprocess.run(
            [*git, "status", "--porcelain", "--untracked-files=all", "--", "src", "validation"],
            capture_output=True,
        ).stdout
        dirty, patch = bool(diff or status), hashlib.sha256(diff).hexdigest()
    threads = {lib.get("num_threads") for lib in blas_threads.libraries()}
    return {
        "engine_revision": revision,
        "checkout_dirty": bool(dirty),
        "snapshot": str(root),
        "snapshot_patch_sha256": patch or hashlib.sha256(b"").hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "jax": jax.__version__,
        "blas_threads": int(next(iter(threads))) if len(threads) == 1 else -1,
        "machine": platform.machine(),
    }


def runtime_extra():
    import jax
    import jaxlib

    return {
        "jaxlib": jaxlib.__version__,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_enable_compilation_cache": bool(jax.config.jax_enable_compilation_cache),
        "jax_compilation_cache": "disabled",
        "jax_platforms": os.environ.get("JAX_PLATFORMS", ""),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }


# ------------------------------------------------------------------ the first-run rule & X2 guard


def strings_note():
    path = os.environ.get("ROTARY_LOAD_V2_STRINGS")
    if path and Path(path).is_file():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return None


def first_run_rule(job):
    """Refuse unregistered execution of any registered world and enforce X2 rules."""
    if job.get("registered") and job.get("submitted"):
        raise Refused(
            "refused: a registered run submits its world's declaration as built, with no edit"
        )
    if (job.get("plant") is not None or job.get("role") == "plant") and job.get(
        "energy_check"
    ) is not None:
        raise Refused("refused: plant runs must omit energy_check (D417 reading 1)")
    if "register" in job["block"] and job.get("energy_check") is not None:
        raise Refused("refused: arm 6 register runs are exempt from X2 (energy_check must be null)")
    world = worlds.registered(job["block"])
    if world is None:
        return
    if not job.get("registered"):
        raise Refused(
            f"refused: the job's world is the registered {world!r}; "
            "only its registered run steps it"
        )
    note = strings_note()
    revision = source()["engine_revision"]
    if (
        note is None
        or note.get("kind") != STRINGS_KIND
        or note.get("revision") != revision
    ):
        raise Refused(
            f"refused: the registered {world!r} steps only at the version-2 strings note's "
            f"revision (ROTARY_LOAD_V2_STRINGS), and the code here is {revision}"
        )


# ------------------------------------------------------------------ the entry


def ids_of(raw):
    """TABLE §3 `ids` of a definition (spec.to_dict() or submitted declaration)."""
    raw = raw.to_dict() if hasattr(raw, "to_dict") else raw
    if "world" in raw["model"]:  # Arm 6 register.
        steps = raw["model"]["world"]["steps"]
        return {
            "model": raw["model"]["id"],
            "solver": "",
            "kinds": [],
            "laws": sorted({s["law"] for s in steps}),
            "operators": [],
        }
    declared = raw["model"].get("transporters") or {"populations": []}
    laws = sorted({p["law"] for p in declared.get("populations", [])})
    kinds = [worlds.KIND] if "transporters" in raw["model"] else []
    operators = sorted(op["law"] for op in raw["model"].get("operators", []))
    return {
        "model": raw["model"]["id"],
        "solver": raw["execution"]["solver"],
        "kinds": kinds,
        "laws": laws,
        "operators": operators,
    }


def execution_of(raw):
    """TABLE §3 `execution`: X2 block as {id, cap, other} and material_tolerance_fmol."""
    raw = (raw.to_dict() if hasattr(raw, "to_dict") else raw)["execution"]
    if "material_balance_atol_fmol" not in raw:  # Arm 6 register.
        return {"energy_check": None, "material_tolerance_fmol": None}
    block = raw.get("energy_check")
    check = None
    if block is not None:
        check = {
            "id": block["check"],
            "cap": float(block["integration_error_cap"]),
            "other": {
                k: v for k, v in block.items() if k not in ("check", "integration_error_cap")
            },
        }
    tolerances = set(raw["material_balance_atol_fmol"].values())
    if len(tolerances) != 1:
        raise worlds.WorldError("a world of this registration holds one material tolerance")
    return {"energy_check": check, "material_tolerance_fmol": float(tolerances.pop())}


def declaration(job):
    """Build the declaration a job submits, applying any `submitted` refusal edits."""
    definition = worlds.definition(
        job["block"], job["step_s"], energy_check=job.get("energy_check")
    )
    for path, value in job.get("submitted") or ():
        *parents, last = path
        node = definition
        try:
            for key in parents:
                node = node[key]
            node[last]  # noqa: B018 - verify target exists before replacing.
        except (KeyError, IndexError, TypeError):
            raise worlds.WorldError(
                f"the submitted edit {path!r} names no value of the declaration"
            ) from None
        node[last] = copy.deepcopy(value)
    return definition


def _entry(job):
    """Initial table entry skeleton from the job alone."""
    return {
        "status": "completed",
        "world": job["world"],
        "variant": job.get("variant"),
        "plant": job.get("plant"),
        "ids": None,
        "step_s": None if job["step_s"] is None else float(job["step_s"]),
        "steps": (
            None
            if job["step_s"] is None
            else worlds.on_grid(job["block"]["end_s"], job["step_s"])
        ),
        "seed": job.get("seed"),
        "execution": None,
        "t": [],
        "series": {},
        "lanes": {},
        "inputs": worlds.expected_echo(job["block"], job["step_s"]),
        "definition": None,
        "checks": {},
        "restart": None,
        "host_patch": None,
        "refusal": None,
        "source": source(),
    }


def _plant(job):
    """Load and apply the plant patch module for this process, or return None."""
    plant = job.get("plant")
    if plant is None:
        return None
    module = importlib.import_module(f"validation.rotary_load_v2.plants.{plant.lower()}")
    if (module.ID, module.CHANGE) != (plant, job.get("variant")):
        raise RuntimeError(
            f"the patch {module.__name__} is ({module.ID!r}, {module.CHANGE!r}), "
            f"not the job's ({plant!r}, {job.get('variant')!r})"
        )
    module.apply()
    return module


def host_patch(module, job):
    path = Path(module.__file__)
    return {
        "id": job["plant"],
        "change": job.get("variant"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def restart_time(job):
    match = RESTART.fullmatch(job.get("variant") or "")
    return None if match is None else float(match["t"])


# ------------------------------------------------------------------ the series


class Reader:
    """Readout extraction for Arms 3-5, including `cycle_one_way_gap_relative` on turned rotors."""

    def __init__(self, spec, model, p, block):
        self.spec, self.model, self.p, self.block = spec, model, p, block
        self.turned = block["rotor"]["turned"]
        self.pools = block.get("membrane") is not None
        self.ids = list(spec.model.species_ids)
        self.cells = [c.id for c in spec.model.cells]
        self.outside = [c.id for c in spec.model.extracellular]

    def names(self):
        return [
            *LOCKED_SERIES,
            *(TURNED_SERIES if self.turned else ()),
            *(POOL_SERIES if self.pools else ()),
        ]

    def series(self, rows):
        """Return `{name: [value per row]}` at rows `[(t, state)]`, in row order."""
        if not rows:
            return {}
        times = np.array([t for t, _ in rows])
        state_cls = type(rows[0][1])
        history = state_cls(
            *(np.stack([np.asarray(getattr(s, f)) for _, s in rows]) for f in state_cls._fields)
        )
        observed = self.model.observe_history(times, history, self.p, times, self.spec)
        omega = np.asarray(observed.rotor_speed_rad_s)[:, 0]
        out = {name: [] for name in self.names()}
        for k, (_, state) in enumerate(rows):
            out["theta"].append(float(np.asarray(state.rotor_angle_rad)[0]))
            out["omega"].append(float(omega[k]))
            out["drag_heat"].append(float(np.asarray(state.rotor_dissipated_energy_pJ)[0]))
            out["external_work"].append(float(np.asarray(state.rotor_external_work_pJ)[0]))
            if self.turned:
                out["population_work"].append(
                    float(np.asarray(state.rotor_population_energy_pJ)[0])
                )
                out["kinetic_heat"].append(float(np.asarray(state.cycle_dissipated_energy_pJ)[0]))
                out["forward"].append(float(np.asarray(state.cycle_forward_fmol)[0, 0]))
                out["reverse"].append(float(np.asarray(state.cycle_backward_fmol)[0, 0]))
                out["cycle_one_way_gap_relative"].append(
                    float(np.asarray(state.cycle_one_way_gap_relative)[0, 0])
                )
            if self.pools:
                cells_amt, outside_amt = self.model.physical_amounts(state, self.p)
                ion = self.ids.index(worlds.ION)
                out["n_P"].append(
                    float(np.asarray(cells_amt)[ion, self.cells.index(worlds.CELL)])
                )
                out["n_N"].append(
                    float(np.asarray(outside_amt)[ion, self.outside.index(worlds.NODE)])
                )
                out["V_PN"].append(float(np.asarray(observed.membrane_voltage_V)[k, 0]) * 1e3)
        return out


# ------------------------------------------------------------------ refusals


def domain_name(message):
    """Return the matching domain-refusal regex pattern, or None."""
    for pattern in DOMAIN_REFUSALS:
        if re.search(pattern, message):
            return pattern
    return None


def classify(error, model=None, condition=None):
    """Classify a refusal into `(kind, details)` per TABLE.md §5."""
    from cells.definitions.specs import ConfigError
    from cells.execution import energy_check
    from cells.execution.errors import NumericalError, failed_check

    message = str(error)
    raised = f"{type(error).__module__}.{type(error).__qualname__}"
    if isinstance(error, TimeLimit):
        return "harness", {"raised": None, "named": True, "name": "the driver's time limit"}
    if isinstance(error, ConfigError):
        name = domain_name(message)
        return (
            "domain" if name else "definition",
            {"raised": raised, "named": name is not None, "name": name},
        )
    if isinstance(error, NumericalError):
        if message.startswith(energy_check.MESSAGE):
            return "check", {"raised": raised, "named": True, "name": "X2"}
        if model is not None:
            check = failed_check(message, tuple(model.DEVICE_CHECKS), model.device_failure_message)
            if check is not None and check != "domain":
                return "check", {"raised": raised, "named": True, "name": check}
        found, failed = [], None
        if condition is not None:
            try:
                found = condition()
            except Exception as problem:  # noqa: BLE001 - record failed naming pass.
                failed = f"{type(problem).__name__}: {problem}"[:500]
        if found:
            return (
                "domain",
                {"raised": raised, "named": True, "name": found[0], "names": list(found)},
            )
        return (
            "harness",
            {"raised": raised, "named": False, "name": None, "condition_failed": failed},
        )
    return "harness", {
        "raised": raised,
        "named": False,
        "name": f"the driver: {type(error).__name__}",
    }


def control_at(spec, t):
    from cells.definitions.surface_pump_v3_spec import control_values

    controls = control_values(spec, [t])
    return type(controls)(*(np.asarray(v[0]) for v in controls))


def _condition(spec, model, p, last):
    """Build a naming-pass callable run on a refused step's start state `last`."""

    def names():
        from cells.kinds import transporter
        from cells.models import surface_pump_v3

        _, t, state = last
        control = control_at(spec, t)
        structure = model.structure
        values = surface_pump_v3.readouts(state, control, p, xp=np, structure=structure)
        potentials = np.asarray(values.field.potential_V)
        found = [
            f"{name} (population {k})"
            for k, name in transporter.turning_refusals(state, potentials, control, p)
        ]
        e = transporter._evaluate(state, potentials, control, p, xp=np)
        invalid = [int(k) for k in np.flatnonzero(~np.asarray(e.valid))]
        found += [f"the cycle kind's stage domain (population {k})" for k in invalid if not found]
        return found

    return names


# ------------------------------------------------------------------ the run


def run(job, out, *, leg=None):
    """Run one job cold and write its version-2 record to `out`."""
    _configure_jax_cold()
    started = time.time()
    first_run_rule(job)
    if "register" in job["block"]:
        return run_register(job, out, started)
    from cells.definitions.specs import parse_spec
    from cells.execution import runner as exec_runner
    from cells.execution.ledger_pairs import end_pairs
    from cells.execution.state import initialise
    from cells.execution.windows import WindowPolicy, iter_windows, merge_diagnostics
    from cells.registry.models import get_model

    plant = _plant(job)
    record = {
        "kind": RECORD_KIND,
        "run": job["run"],
        "arm": job["arm"],
        "job": job,
        "entry": _entry(job),
        "extra": {"runtime": runtime_extra()},
    }
    entry = record["entry"]
    if plant is not None:
        entry["host_patch"] = host_patch(plant, job)
    try:
        defn = declaration(job)
    except worlds.WorldError as error:
        return _refused(
            record, "harness", str(error), {"name": "the worlds' builder"}, started, out
        )
    entry["definition"] = defn
    entry["ids"], entry["execution"] = ids_of(defn), execution_of(defn)
    try:
        spec = parse_spec(copy.deepcopy(defn))
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
        grid = np.asarray(exec_runner.timeline(spec, energy_check=True))
    except Exception as error:  # noqa: BLE001 - every refusal at parse/binding/admission is an entry.
        kind, details = classify(error)
        return _refused(record, kind, str(error), details, started, out)
    entry["definition"] = spec.to_dict()
    entry["inputs"] = worlds.echo(entry["definition"], job["block"])
    if plant is not None and hasattr(plant, "echoed"):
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
        entry["restart"] = {
            "time_s": float(checkpoint.time),
            "step_index": int(checkpoint.step_index),
            "through": THROUGH,
        }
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
                    continue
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
        entry["refusal"] = {
            "kind": kind,
            "message": message,
            "time_s": float(grid[failed]) if kind == "check" and failed < len(grid) else None,
        }
        record["extra"]["refusal"] = details | {"failed_step": failed, "raised_message": str(error)}
    entry["t"] = [t for t, _ in rows]
    entry["series"] = reader.series(rows)
    try:
        entry["checks"] = {
            name: {"residual": r, "tolerance": t}
            for name, (r, t) in end_pairs(SimpleNamespace(spec=spec, final=final)).items()
        }
    except Exception as error:  # noqa: BLE001 - recorded only.
        record["extra"]["checks_unread"] = f"{type(error).__name__}: {error}"[:300]
    record["extra"]["diagnostics"] = diagnostics
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def _refused(record, kind, message, details, started, out):
    """Record a refusal before any step (TABLE §4)."""
    entry = record["entry"]
    entry["status"] = "refused"
    entry["refusal"] = {"kind": kind, "message": message, "time_s": None}
    record["extra"]["refusal"] = details
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def _first_leg(record, job, spec, checkpoint, out, started):
    """Write checkpoint at restart time and launch second leg in a separate cold process."""
    from cells.records.io import write_snapshot

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    snapshot = out.with_name(out.stem + ".checkpoint")
    write_snapshot(snapshot, spec, checkpoint)
    leg = {"snapshot": str(snapshot), "first_leg_seconds": time.time() - started}
    leg_path = out.with_name(out.stem + ".leg.json")
    leg_path.write_text(json.dumps(leg, indent=1) + "\n", encoding="utf-8")
    job_path = out.with_name(out.stem + ".job.json")
    job_path.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "validation.rotary_load_v2.driver",
            "resume",
            str(job_path),
            str(leg_path),
            str(out),
        ],
        capture_output=True,
        text=True,
        env=cold_subprocess_env(),
    )
    if done.returncode != 0:
        raise RuntimeError(f"the restart's second leg failed: {done.stderr[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def _write(record, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(record, indent=1, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8"
    )
    return record


# ------------------------------------------------------------------ arm 6


LANE_ARRAYS = (
    "start",
    "final",
    "forward",
    "reverse",
    "supplied_drive_hi",
    "supplied_drive_lo",
    "supplied_load_lo",
    "supplied_load_hi",
    "reservoir_work",
    "heat",
)


def run_register(job, out, started):
    """Run Arm 6 register lanes as one compiled program (cold)."""
    from cells.definitions.specs import parse_spec
    from cells.models.assembly_lineages_v2 import runner as lanes_runner

    record = {
        "kind": RECORD_KIND,
        "run": job["run"],
        "arm": job["arm"],
        "job": job,
        "entry": _entry(job),
        "extra": {"runtime": runtime_extra()},
    }
    entry = record["entry"]
    block = job["block"]
    count = block["register"]["lanes"]
    try:
        if job.get("submitted"):
            raise worlds.WorldError("the register's lanes take no submitted edit")
        definitions = [
            worlds.register_definition(block, lane, job["seed"]) for lane in range(count)
        ]
    except worlds.WorldError as error:
        return _refused(
            record, "harness", str(error), {"name": "the worlds' builder"}, started, out
        )
    entry["definition"] = {
        "lanes": count,
        "lane_0": definitions[0],
        "lanes_differ_in": (
            "execution.stream.lineage = the lane, model.world.founder's state the lane mod 3"
        ),
    }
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
    holds = {
        key: names.index(f"{species}@pool")
        for key, species in (
            ("supplied_drive_hi", worlds.DRIVE[0]),
            ("supplied_drive_lo", worlds.DRIVE[1]),
            ("supplied_load_lo", worlds.LOAD[0]),
            ("supplied_load_hi", worlds.LOAD[1]),
        )
    }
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
        entry["refusal"] = {
            "kind": "harness",
            "message": f"lanes ended {sorted(statuses)}",
            "time_s": None,
        }
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


# ------------------------------------------------------------------ parse-only pass


def parse(job, out):
    """Parse and bind a world without stepping; record pass/refuse, echo, IDs, execution."""
    _configure_jax_cold()
    from cells.definitions.specs import parse_spec
    from cells.registry.models import get_model

    record = {
        "kind": PARSE_KIND,
        "run": job["run"],
        "status": "parsed",
        "refusal": None,
        "inputs": None,
        "ids": None,
        "source": source(),
    }
    try:
        if "register" in job["block"]:
            defn = worlds.register_definition(job["block"], 0, job["seed"])
            spec = parse_spec(defn)
            record["inputs"] = worlds.register_echo(
                spec.to_dict(), job["block"], lanes=job["block"]["register"]["lanes"]
            )
        else:
            spec = parse_spec(declaration(job))
            get_model(spec.model).initial_values(spec)
            record["inputs"] = worlds.echo(spec.to_dict(), job["block"])
        record["ids"] = ids_of(spec)
        record["execution"] = execution_of(spec)
    except Exception as error:  # noqa: BLE001
        kind, details = classify(error)
        record["status"] = "refused"
        record["refusal"] = {"kind": kind, "message": str(error), "name": details.get("name")}
        record["inputs"] = worlds.expected_echo(job["block"], job["step_s"])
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
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    if job.get("kind") != JOB_KIND:
        raise SystemExit(f"refused: a job is a {JOB_KIND!r}")
    try:
        if args.command == "run":
            run(job, args.out)
        elif args.command == "parse":
            parse(job, args.out)
        else:
            run(job, args.out, leg=json.loads(Path(args.leg).read_text(encoding="utf-8")))
    except Refused as error:
        raise SystemExit(str(error)) from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
