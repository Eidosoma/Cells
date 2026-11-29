"""Liquid routing's driver: one run of liquid-routing-v1 in its own process, written as one record (TABLE.md §3).

The record holds the run's table entry, every key of TABLE §3 but `record` and `record_sha256`, which the exporter
(validation/liquid_routing/exporter.py) adds. The driver reads every value from the engine's own states,
definitions and messages, and forms none that needs a second run (TABLE §1).

**The run.** The world is the job's: `worlds.build` of its block at its step and heat (the router left out for the
variant "no router"), or, in arm 7, the job's definition as given (amendment 5 V5). It is parsed and bound, then
stepped in windows of one step with full recording (`iter_windows(spec, WindowPolicy(1, "full"))`, host row
checks), so a refused or stopped run keeps every row before the one that failed, and that row's time is exact.
- **Rows** (the builder's reading, G7): t = 0 and each registered output the step divides (SPEC §2); every step in
  arm 7.
- **A restart** (variant "restart at <t> s"): the first leg runs to t, writes its checkpoint
  (cells.records.io.write_snapshot), and a second process (`resume`) loads it (load_snapshot) and runs to the end.
  The entry is the resumed leg's: its rows from t on, `restart` {time_s, step_index, through}.
- **A plant** (variant "event heat not booked" or "flow heat not booked"): its patch, validation/liquid_routing/
  plants/, is applied in the run's own process before the world is built, and named in `host_patch`.

**The first-run rule** (the protocol's §3 and §5): `run` refuses to step a registered world unless the job is
judged. A world is registered when its block equals one of inputs.json's, or its definition one of
takeover_pairs.json's registered pairs, by value, whatever the run's name.

**The refusal kinds** (TABLE §3, the builder's mapping, G17; README.md lists it):
- `check`: the engine's own ledger check, inner or an operator's own, or its dissipation check, failed a completed
  row (the lead's ruling on G17, 28 November 2026); `time_s` is that row's time;
- `domain`: the engine refused, by name, a value outside a declared domain: at parse or binding, a refusal the
  router or the site operator names as one of its DOMAIN_REFUSALS (liquid_routing.refusal_name, A4); at run time,
  where the engine's host-side refusal conditions name it on the refused step's start state, every one that applies
  run and every name recorded, the router's first and then the site operator's (amendment 7, item 16), or else the
  composite's inventory domain check;
- `definition`: any other refusal at parse or at binding (cells.definitions.specs.ConfigError);
- `harness`: anything the engine did not raise (the driver, memory, a crash, the driver's time limit), and an engine
  NumericalError that no check, no operator name and no refusal_condition names, recorded with `named` false, so
  that it can never meet an expected `domain` refusal (the lead, 28 November 2026, on G26, until amendment 7).

Usage (PYTHONPATH at a snapshot or the checkout, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
  python -B -m validation.liquid_routing.driver run JOB_JSON RECORD_JSON
  python -B -m validation.liquid_routing.driver parse JOB_JSON PARSE_JSON   (a parse-only pass: no step)
"""

import argparse
import base64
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

import numpy as np

from validation.liquid_routing import worlds

JOB_KIND = "liquid-routing job, version 1"
RECORD_KIND = "liquid-routing engine run record, version 1"
PARSE_KIND = "liquid-routing parse-only record, version 1"
HERE = Path(__file__).resolve().parent
INPUTS = HERE / "spec" / "inputs.json"
PAIRS = HERE / "takeover_pairs.json"
RESTART = re.compile(r"restart at (?P<t>[0-9.eE+-]+) s")
PLANTS = {"event heat not booked": "p8_event", "flow heat not booked": "p8_flow"}
NO_ROUTER = "no router"
# Amendment 7, item 16 (the lead's reading, 28 November 2026): a run-time refusal that the engine's conditions name
# holds, in its message, the raised text, this separator, and every name found in the order run, joined by "; ". It is
# not M1's " | ", so a message's head (cells.execution.errors.message_head) is the raised one.
NAMES_SEPARATOR = " || names: "
# TABLE §3 `restart.through`: how the checkpoint was saved.
THROUGH = "cells.records.io.write_snapshot, loaded by load_snapshot in a second process"


class TimeLimit(Exception):
    """A harness condition of the driver: the run stopped before a given step (no engine exception)."""


class Refused(Exception):
    """The first-run rule: a registered world is stepped only in judged mode."""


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
        dirty = bool(data.get("selected_status_porcelain_v1_z"))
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
        checkout_dirty=dirty,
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


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def registered_world(job):
    """The registered world the job's block or definition equals, or None (by value, never by name)."""
    if job.get("block") is not None and INPUTS.exists():
        mine = _canonical(job["block"])
        for name, block in json.loads(INPUTS.read_text())["worlds"].items():
            if _canonical(block) == mine:
                return name
    if job.get("definition") is not None and PAIRS.exists():
        mine = _canonical(job["definition"])
        from validation.liquid_routing import takeover

        for name, definition in json.loads(PAIRS.read_text()).items():
            if name not in takeover.REGISTERED_PAIRS:
                continue
            sides = [definition]
            try:
                sides.append(takeover.router_side(definition))
            except NotImplementedError:  # No router side can be made before builder A's form.
                pass
            if mine in (_canonical(side) for side in sides):
                return name
    return None


def first_run_rule(job):
    world = registered_world(job)
    if world is not None and not job.get("judged"):
        raise Refused(f"refused: the job's world is the registered {world!r}; the driver steps it only when judged")


# ------------------------------------------------------------------ the definition's readings


def definition_of(job):
    """(raw definition, its block or None): the world of the job."""
    if job.get("definition") is not None:
        return copy.deepcopy(job["definition"]), None
    router = job.get("variant") != NO_ROUTER
    return worlds.build(job["block"], step_s=job["step_s"], heat=job["heat"], router=router), job["block"]


def operators_of(definition):
    """TABLE §3 `operators` (G4): the sorted laws of the composite's declared operators."""
    return sorted(op["law"] for op in definition["model"].get("operators", []))


def heat_id_of(definition):
    """TABLE §3 `heat_id` (R6(3), L3): the face-heat string the declaration holds, or ""."""
    return (definition["model"].get(worlds.HEAT_BOOKINGS_KEY) or {}).get("faces", "")


def heat_of(definition):
    """TABLE §3 `heat` (G5): "default" where a face takes the default booking, "exact" otherwise."""
    faces = definition["model"].get("faces", [])
    return "default" if faces and not heat_id_of(definition) else "exact"


def steps_of(definition):
    """TABLE §3 `steps` (R7): the declared grid's count."""
    return int(round(definition["experiment"]["end_time"] / definition["execution"]["dt"]))


# ------------------------------------------------------------------ readers


class Reader:
    """Reads one saved state into TABLE §3's series, by READOUTS.md's names, for the world of `block`, from the
    engine's own fields (builder A's A2 for the router's, A-FORMS-2026-11-28.md)."""

    def __init__(self, spec, block, model, p, definition=None):
        self.spec, self.block, self.model, self.p = spec, block, model, p
        self.ids = list(spec.model.species_ids)
        self.valence = list(spec.model.valence)
        self.cells = [c.id for c in spec.model.cells]
        self.outside = [c.id for c in spec.model.extracellular]
        self.neutral = [s for s, z in zip(self.ids, self.valence, strict=True) if z == 0]
        self.ions = [i for i, z in enumerate(self.valence) if z != 0]
        self.nodes = list(block["volumes_pL"]) if block is not None else []
        self.faces = [f.id for f in spec.model.faces]
        definition = definition if definition is not None else spec.to_dict()
        laws = {op["law"]: op for op in definition["model"].get("operators", [])}
        self.routing = laws.get(worlds.ROUTER)
        self.router = self.routing is not None
        self.events = definition["experiment"].get("liquid_routing_events", []) if self.router else []
        self.labels = laws.get(worlds.LABELS)
        self.sites = laws.get(worlds.SITES)
        # TABLE §3: the router's series in arms 3 to 6 (a block with a link, an inlet or a collector).
        self.flowing = self.router and block is not None and bool(
            block["links_pL_per_s"] or block["inlets_mM"] or block["collectors"])  # fmt: skip
        if self.router:
            touched = {end for link in self.routing["links"] for end in (link["from"], link["to"])}
            self.holders = [n for n in self.routing["nodes"] if n in touched]  # H_<i> (amendment 3 item 1, C18).

    def amounts(self, state):
        if hasattr(self.model, "physical_amounts"):
            cells, outside = self.model.physical_amounts(state, self.p)
        else:
            from cells.models import surface_tissue

            cells, outside = surface_tissue.physical_amounts(state, self.p)
        return np.asarray(cells), np.asarray(outside)

    def series(self, state):
        """{READOUTS name: value} at one saved state."""
        _, outside = self.amounts(state)
        out = {}
        for s in self.neutral:
            row = self.ids.index(s)
            for node in self.nodes:
                out[f"n_{s}_{node}"] = float(outside[row, self.outside.index(node)])
        if self.faces:
            if len(self.faces) != 1:
                raise worlds.WorldError("a world of this registration has at most one face")
            heat = np.asarray(state.face_dissipated_energy_pJ)
            moved = np.asarray(state.face_transferred)
            out["H_face"] = float(heat[0])
            for s in self.neutral:
                out[f"transfer_{s}"] = float(moved[self.ids.index(s), 0])
        if self.flowing:
            out.update(router_series(self, state))
        if self.labels is not None:
            out.update(label_series(self, state, outside))
        if self.sites is not None:
            out.update(site_series(self, state))
        return out

    def ion_amounts(self, state):
        cells, outside = self.amounts(state)
        return np.concatenate([cells[self.ions].ravel(), outside[self.ions].ravel()])


def router_series(reader, state):
    """The router's series (TABLE §3), from its fields (A2): n_<x>_<K> (routing_collector_fmol), V_<K>
    (routing_collector_volume_pL), H_<K> (routing_collector_mixing_heat_pJ), H_<node> (routing_mixing_heat_pJ) at
    each node a link touches, and supplied_<x>, the sum over the inlets, in declared order, of
    routing_inlet_supplied_fmol."""
    out = {}
    collected = np.asarray(state.routing_collector_fmol)
    for k, c in enumerate(reader.routing["collectors"]):
        for s in reader.neutral:
            out[f"n_{s}_{c}"] = float(collected[reader.ids.index(s), k])
        out[f"V_{c}"] = float(np.asarray(state.routing_collector_volume_pL)[k])
        out[f"H_{c}"] = float(np.asarray(state.routing_collector_mixing_heat_pJ)[k])
    heat = np.asarray(state.routing_mixing_heat_pJ)
    for node in reader.holders:
        out[f"H_{node}"] = float(heat[reader.outside.index(node)])
    supplied = np.asarray(state.routing_inlet_supplied_fmol)
    if reader.routing["inlets"]:
        for s in reader.neutral:
            total = 0.0
            for i in range(len(reader.routing["inlets"])):
                total += float(supplied[reader.ids.index(s), i])
            out[f"supplied_{s}"] = total
    return out


def label_series(reader, state, outside):
    """label_<x>_<label>_<i> (TABLE §3, the labels in F1L and F6L): at a node, the amount times its share
    (label_outside_share); at a collector, label_collected_fmol, by origin (A2, c8)."""
    out = {}
    shares = np.asarray(state.label_outside_share)
    collected = np.asarray(state.label_collected_fmol) if hasattr(state, "label_collected_fmol") else None
    collectors = reader.routing["collectors"] if reader.router else []
    for m, entry in enumerate(reader.labels["species"]):
        s = entry["id"]
        for k, label in enumerate(entry["labels"]):
            for node in reader.nodes:
                amount = float(outside[reader.ids.index(s), reader.outside.index(node)])
                out[f"label_{s}_{label}_{node}"] = amount * float(shares[m, k, reader.outside.index(node)])
            for c, name in enumerate(collectors):
                out[f"label_{s}_{label}_{name}"] = float(collected[m, k, c])
    return out


def site_series(reader, state):
    """F7's site node (TABLE §3): free_sites_<node> and bound_<ligand>_<node>, from the site operator's own
    free_sites and bound_sites, its one private population."""
    from cells.operators import site_occupancy as so

    (population,) = reader.sites["populations"]
    node, ligand = population["owner"]["node"], population["ligand"]
    free = np.asarray(so.free_sites(state, reader.p, xp=np))
    bound = np.asarray(so.bound_sites(state, reader.p, xp=np))
    return {f"free_sites_{node}": float(free[0]), f"bound_{ligand}_{node}": float(bound[0])}


def router_events(reader, before, after):
    """The events applied between two consecutive accepted rows (TABLE §3), by routing_events_applied, each in
    its form: an exchange (a wash-form pair) {kind, time_s, node, before, sample, supplied, heat}, `before` the
    row's own amounts (R9) and the rest the router's latest-event records on the next row
    (routing_last_removed_fmol, routing_last_supplied_fmol, routing_last_mixing_heat_pJ); a delivery {kind,
    time_s, volume, amount, loss, resident, arriving} from the collector's latest-delivery records."""
    if not reader.events:
        return []
    done = int(np.asarray(before[2].routing_events_applied)[0])
    now = int(np.asarray(after[2].routing_events_applied)[0])
    if now == done:
        return []
    _, outside = reader.amounts(before[2])
    state = after[2]
    out = []
    sinks, collectors = reader.routing["sinks"], reader.routing["collectors"]
    for event in reader.events[done:now]:
        t = float(event["time"])
        for p in event["portions"]:
            if p["to"] in sinks:
                k = reader.outside.index(p["from"])
                out.append(dict(
                    kind="exchange", time_s=t, node=p["from"],
                    before={s: float(outside[reader.ids.index(s), k]) for s in reader.neutral},
                    sample={s: float(np.asarray(state.routing_last_removed_fmol)[reader.ids.index(s), k])
                            for s in reader.neutral},
                    supplied={s: float(np.asarray(state.routing_last_supplied_fmol)[reader.ids.index(s), k])
                              for s in reader.neutral},
                    heat=float(np.asarray(state.routing_last_mixing_heat_pJ)[k])))  # fmt: skip
            elif p["to"] in collectors:
                c = collectors.index(p["to"])
                out.append(dict(
                    kind="delivery", time_s=t,
                    volume=float(np.asarray(state.routing_collector_last_volume_pL)[c]),
                    amount={s: float(np.asarray(state.routing_collector_last_fmol)[reader.ids.index(s), c])
                            for s in reader.neutral},
                    loss=float(np.asarray(state.routing_collector_last_loss_pJ)[c]),
                    resident=float(np.asarray(state.routing_collector_last_resident_pJ)[c]),
                    arriving=float(np.asarray(state.routing_collector_last_arriving_pJ)[c])))  # fmt: skip
    return out


# ------------------------------------------------------------------ refusals


def failed_check(message, model):
    """The check whose failure the engine raised. From builder A's c4, the engine's own helper
    (cells.execution.errors.failed_check: the message's head before " | ", compared whole). Before it, the longest
    failure-message head among the model's checks that the message begins with, followed by its end or by a
    character that cannot continue a check's name, so that electrode_work's failure is never read as electrode's
    (D424's last line). None for any other message."""
    from cells.execution import errors

    helper = getattr(errors, "failed_check", None)
    if helper is not None:
        return helper(message, tuple(model.DEVICE_CHECKS), model.device_failure_message)
    best, size = None, -1
    for check in model.DEVICE_CHECKS:
        head = model.device_failure_message(check)
        rest = message[len(head):] if message.startswith(head) else None
        if rest is not None and (not rest or not (rest[0].isalnum() or rest[0] == "_")) and len(head) > size:
            best, size = check, len(head)
    return best


def named_refusal(message):
    """(name, is a domain refusal) of a refusal at parse or binding, by the operators' own names: the router's
    (liquid_routing.refusal_name, DOMAIN_REFUSALS; A4) and the site operator's (REFUSALS, DOMAIN_REFUSALS);
    (None, False) where no operator names it."""
    try:
        from cells.operators import liquid_routing
    except ImportError:  # Before the router's landing.
        liquid_routing = None
    if liquid_routing is not None:
        name = liquid_routing.refusal_name(message)
        if name is not None:
            return name, name in liquid_routing.DOMAIN_REFUSALS
    from cells.operators import site_occupancy as so

    for name in so.REFUSALS:
        if name in message:
            return name, name in so.DOMAIN_REFUSALS
    return None, False


def classify(error, model=None, condition=None):
    """(kind, details) of a refusal (the module docstring's mapping). `condition`: a callable giving the engine's
    own names for a run-time refusal that no ledger check names (_condition; amendment 7, item 16), or None."""
    from cells.definitions.specs import ConfigError
    from cells.execution.errors import NumericalError

    message = str(error)
    raised = f"{type(error).__module__}.{type(error).__qualname__}"
    if isinstance(error, TimeLimit):
        return "harness", dict(raised=None, named=True, name="driver time limit")
    if isinstance(error, ConfigError):
        name, domain = named_refusal(message)
        return ("domain" if domain else "definition"), dict(raised=raised, named=name is not None, name=name)
    if isinstance(error, NumericalError):
        check = failed_check(message, model) if model is not None else None
        if check is not None and check != "domain":
            return "check", dict(raised=raised, named=True, name=check)
        found, failed = [], None
        if condition is not None:
            try:
                found = condition()
            except Exception as error:  # noqa: BLE001 - a naming that fails names nothing, and is recorded.
                failed = f"{type(error).__name__}: {error}"[:500]
        if failed is not None:
            return "harness", dict(raised=raised, named=False, name=None, condition_failed=failed)
        if found:  # Amendment 7, item 16: every name found, in the order run; the kind is domain where any names it.
            return "domain", dict(raised=raised, named=True, name=found[0][0], names=[n for n, _ in found],
                                  details=[d for _, d in found])  # fmt: skip
        if check == "domain":
            return "domain", dict(raised=raised, named=True, name="domain")
        name, domain = named_refusal(message)
        if name is not None:
            return ("domain" if domain else "definition"), dict(raised=raised, named=True, name=name)
        # An engine NumericalError that nothing names is harness, so that it can never meet an expected domain
        # refusal (the lead, 28 November 2026, on G26, until amendment 7).
        return "harness", dict(raised=raised, named=False, name=None)
    return "harness", dict(raised=raised, named=False, name=f"driver: {type(error).__name__}")


# ------------------------------------------------------------------ the run


def _entry(job, definition, block):
    """The entry's keys that come from the job and the definition alone."""
    return dict(
        status="completed",
        world=job["world"],
        heat=heat_of(definition),
        variant=job.get("variant"),
        solver=definition["execution"]["solver"],
        heat_id=heat_id_of(definition),
        operators=operators_of(definition),
        step_s=float(definition["execution"]["dt"]),
        steps=steps_of(definition),
        t=[],
        series={},
        events=[],
        inputs={} if block is None else worlds.echo(definition),
        definition=definition,
        checks=None,
        restart=None,
        digests={},
        host_patch=None,
        largest_ion_change_fmol=0.0,
        refusal=None,
        source=source(),
    )


def _plant(job):
    """The plant's patch module for the job's variant, applied now, or None."""
    name = PLANTS.get(job.get("variant") or "")
    if name is None:
        return None
    plant = importlib.import_module(f"validation.liquid_routing.plants.{name}")
    plant.apply()
    return plant


def restart_time(job):
    match = RESTART.fullmatch(job.get("variant") or "")
    return None if match is None else float(match["t"])


def saved_steps(block, definition):
    """{step: time} of the rows the entry holds (G7): t = 0 and each output the step divides."""
    dt = float(definition["execution"]["dt"])
    if block is None:  # Arm 7: every step.
        return {k: k * dt for k in range(steps_of(definition) + 1)}
    out = {0: 0.0}
    for t in worlds.output_times(block, dt):
        out[worlds.on_grid(t, dt)] = t
    return out


def run(job, out, *, leg=None):
    """Run one job and write its record to `out`. `leg`: the resumed leg of a restart ({"snapshot", "first"})."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from cells.definitions.specs import parse_spec
    from cells.execution import runner
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.registry.models import get_model

    started = time.time()
    first_run_rule(job)
    if job.get("pair") is not None:
        return run_pair(job, out)
    plant = _plant(job)  # Each process applies its own patch, a restart's second leg too.
    definition, block = definition_of(job)
    record = dict(kind=RECORD_KIND, run=job["run"], arm=job["arm"], job=job, entry=_entry(job, definition, block),
                  extra=dict(runtime=runtime_extra()))  # fmt: skip
    entry = record["entry"]
    if plant is not None:
        entry["host_patch"] = dict(id=plant.ID, change=plant.CHANGE)
    try:
        spec = parse_spec(definition)
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
    except Exception as error:  # noqa: BLE001 - every refusal at parse or binding is an entry (TABLE §3).
        return _refused_at_parse(record, error, started, out)
    entry["definition"] = definition if block is None else spec.to_dict()
    if block is not None:
        entry["inputs"] = worlds.echo(entry["definition"])
    reader = Reader(spec, block, model, p, entry["definition"])
    grid = np.asarray(runner.timeline(spec))
    saved = saved_steps(block, definition)
    restart_at = restart_time(job)
    checkpoint, start_step = None, 0
    if leg is not None:
        from cells.records.io import load_snapshot

        checkpoint = load_snapshot(leg["snapshot"]).checkpoint
        start_step = checkpoint.step_index
        entry["restart"] = dict(time_s=float(checkpoint.time), step_index=int(start_step), through=THROUGH)
        manifest = Path(leg["snapshot"]) / "manifest.json"
        record["extra"]["restart_leg"] = dict(snapshot=leg["snapshot"], first=leg["first"] | dict(ion0=None),
                                              manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())  # fmt: skip
    from cells.execution.state import initialise

    # The first row: the state every window begins from (the start, or the checkpoint a resumed leg loads), so a
    # refusal at the first step keeps it and names the row that failed (FR-45's driver's form).
    start = checkpoint if checkpoint is not None else initialise(spec)
    state0 = type(start.state)(*(np.asarray(v) for v in start.state))
    diagnostics, rows = {}, []
    ion0 = reader.ion_amounts(state0) if leg is None else np.asarray(leg["first"]["ion0"])
    largest = 0.0 if leg is None else float(leg["first"]["largest_ion_change_fmol"])
    largest = max(largest, float(np.max(np.abs(reader.ion_amounts(state0) - ion0), initial=0.0)))
    if int(start.step_index) in saved:
        rows.append((int(start.step_index), float(start.time), reader.series(state0)))
    last = (int(start.step_index), float(start.time), state0)
    limit = job.get("time_limit_step")
    stop_at = None if (restart_at is None or leg is not None) else worlds.on_grid(restart_at, float(spec.execution.dt))
    from cells.execution.windows import merge_diagnostics

    try:
        for window in iter_windows(spec, WindowPolicy(1, "full"), checkpoint):
            merge_diagnostics(diagnostics, window.diagnostics)
            history = window.history
            for i, t in enumerate(np.asarray(window.times)):
                step = window.start_step + i
                if step <= last[0]:
                    continue  # A window's first row is the start, or the previous window's last.
                state = type(history)(*(np.asarray(v)[i] for v in history))
                largest = max(largest, float(np.max(np.abs(reader.ion_amounts(state) - ion0), initial=0.0)))
                if reader.router:
                    entry["events"].extend(router_events(reader, last, (step, float(t), state)))
                if step in saved:
                    rows.append((step, float(t), reader.series(state)))
                last = (step, float(t), state)
            if stop_at is not None and last[0] >= stop_at:
                return _first_leg(record, job, spec, window.final, rows, ion0, largest, out, started)
            if limit is not None and last[0] + 1 >= limit:
                raise TimeLimit(f"the driver's time limit stops the run before step {limit}")
    except Exception as error:  # noqa: BLE001 - a refusal at run time keeps its rows (TABLE §3).
        kind, details = classify(error, model, condition=_condition(spec, reader, p, last))
        failed = last[0] + 1
        from cells.definitions.specs import ConfigError

        if isinstance(error, ConfigError) and last[0] == int(start.step_index):
            rows = []  # Refused before any step, as the windows were planned: a refusal at parse has no rows.
        entry["status"] = "refused"
        message = str(error)
        if details.get("names"):  # Named at run time by the engine's conditions (amendment 7, item 16).
            message += NAMES_SEPARATOR + "; ".join(details["names"])
        entry["refusal"] = dict(kind=kind, message=message,
                                time_s=float(grid[failed]) if kind == "check" and failed is not None else None)  # fmt: skip
        record["extra"]["refusal"] = details | dict(failed_step=failed, raised_message=str(error))
    refusal = record["extra"].get("refusal") or {}
    entry["checks"] = dict(device_checks=list(model.DEVICE_CHECKS), diagnostics=diagnostics,
                           ledgers_at_end=final_ledgers(model, p, last[2]),
                           failed=None if entry["refusal"] is None else dict(
                               check=refusal.get("name"), names=refusal.get("names", []),
                               message=entry["refusal"]["message"]))  # fmt: skip
    entry["largest_ion_change_fmol"] = largest
    _rows_into(entry, rows)
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def control_at(spec, t):
    """The composite's controls at time t, one row (FR-45's driver's form)."""
    from cells.definitions import pump_composite_spec as cs

    controls = cs.control_values(spec, [t])
    return type(controls)(*(np.asarray(v[0]) for v in controls))


def _condition(spec, reader, p, last):
    """A callable giving the engine's own names for a run-time refusal (amendment 7, item 16): every host-side
    refusal condition that applies, run on the refused step's start state, whatever an earlier one found, in this
    order: the router's (cells.operators.liquid_routing.refusal_condition, (name, details) or None; A4), then, in a
    world with sites, the site operator's (site_occupancy.refusal_condition, a name or None). It returns the
    (name, details) of every condition that names the step, in order, or []. None where no condition applies."""
    if not reader.router and reader.sites is None:
        return None

    def names():
        control = control_at(spec, last[1])
        dt = float(spec.execution.dt)
        found = []
        if reader.router:
            from cells.operators import liquid_routing

            one = liquid_routing.refusal_condition(last[2], control, p, dt)
            if one is not None:
                found.append((one[0], one[1]))
        if reader.sites is not None:
            from cells.operators import site_occupancy as so

            one = so.refusal_condition(last[2], control, p, dt)
            if one is not None:
                found.append((one, None))
        return found

    return names


def final_ledgers(model, p, state):
    """TABLE §3 `checks`' "ledgers at the end": the composite's own ledgers on the last accepted row."""
    try:
        values = model.balances(state, p)
    except Exception as error:  # noqa: BLE001 - recorded only: a reading that fails is recorded as such.
        return dict(unread=f"{type(error).__name__}: {error}"[:300])
    return {name: np.asarray(value).tolist() for name, value in values.items()}


def _rows_into(entry, rows):
    entry["t"] = [t for _, t, _ in rows]
    names = list(rows[0][2]) if rows else []
    entry["series"] = {name: [values[name] for _, _, values in rows] for name in names}


def _refused_at_parse(record, error, started, out):
    """A refusal at parse or binding (TABLE §3): no rows; the definition as submitted (V2); and, in arms 1 to 6, the
    world's block as registered echoed key for key, with the run's step_s (amendment 7's further commit, as the
    lead relays the spec audit: never the engine's raw definition read back), the no-router form for a "no router"
    run (amendment 4 item 3)."""
    kind, details = classify(error)
    entry = record["entry"]
    job = record["job"]
    if job.get("block") is not None:
        block = worlds.no_router(job["block"]) if job.get("variant") == NO_ROUTER else job["block"]
        entry["inputs"] = worlds.expected_echo(block, job["step_s"])
    entry["status"] = "refused"
    entry["refusal"] = dict(kind=kind, message=str(error), time_s=None)
    entry["checks"] = dict(device_checks=[], diagnostics={}, failed=dict(check=details["name"], message=str(error)))
    record["extra"]["refusal"] = details
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def _first_leg(record, job, spec, checkpoint, rows, ion0, largest, out, started):
    """A restart's first leg: its checkpoint written, the second leg run in its own process, whose record is the
    run's (the module docstring)."""
    from cells.records.io import write_snapshot

    out = Path(out)
    snapshot = out.with_name(out.stem + ".checkpoint")
    write_snapshot(snapshot, spec, checkpoint)
    leg = dict(snapshot=str(snapshot), first=dict(ion0=[float(v) for v in ion0], largest_ion_change_fmol=largest,
                                                  rows=len(rows), seconds=time.time() - started))  # fmt: skip
    leg_path = out.with_name(out.stem + ".leg.json")
    leg_path.write_text(json.dumps(leg, indent=1) + "\n")
    job_path = out.with_name(out.stem + ".job.json")
    job_path.write_text(json.dumps(job, indent=1) + "\n")
    done = subprocess.run([sys.executable, "-B", "-m", "validation.liquid_routing.driver", "resume", str(job_path),
                           str(leg_path), str(out)], capture_output=True, text=True, env=os.environ)  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f"the restart's second leg failed: {done.stderr[-2000:]}")
    return json.loads(out.read_text())


def _write(record, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=True) + "\n")
    return record


# ------------------------------------------------------------------ arm 7


def encoded(array):
    """An array in the record, exactly: its dtype, its shape and its C-order bytes in base64."""
    array = np.asarray(array)
    return dict(dtype=array.dtype.str, shape=list(array.shape),
                data_base64=base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii"))  # fmt: skip


def decoded(item):
    data = base64.b64decode(item["data_base64"])
    return np.frombuffer(data, dtype=np.dtype(item["dtype"])).reshape(item["shape"])


def saved_arrays(result, model, p, directory):
    """Every array the run saves (G14): the engine's own trajectory, written by cells.records.io.write_run into
    `directory` and read back from its file; then `ledger:<name>`, each ledger of the composite's own balances on
    every saved row, and `diagnostic:<key>`, each of the run's diagnostics."""
    from cells.records.io import write_run

    write_run(directory, result)
    with np.load(Path(directory) / "trajectory.npz") as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    history = result.history
    rows = [type(history)(*(np.asarray(v)[i] for v in history)) for i in range(len(result.times))]
    ledgers = [model.balances(row, p) for row in rows]
    for name in ledgers[0]:
        arrays[f"ledger:{name}"] = np.stack([np.asarray(values[name]) for values in ledgers])
    for name, value in result.diagnostics.items():
        arrays[f"diagnostic:{name}"] = np.asarray(value)
    return arrays, rows


def run_pair(job, out):
    """One side of an arm 7 pair (CRITERIA §3.8, V5): its definition as given, run through the runner, every
    saved array kept exactly and digested, and each mapped meaning's part digested as `mapped:<meaning>`."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from cells.definitions.specs import parse_spec
    from cells.execution import runner
    from cells.registry.models import get_model
    from validation.liquid_routing import takeover

    started = time.time()
    pair = job["pair"]
    definition = copy.deepcopy(job["definition"])
    record = dict(kind=RECORD_KIND, run=job["run"], arm=job["arm"], job=job, entry=_entry(job, definition, None),
                  arrays={}, extra=dict(runtime=runtime_extra(), pair=dict(name=pair["name"], side=pair["side"])))  # fmt: skip
    entry = record["entry"]
    try:
        spec = parse_spec(definition)
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
    except Exception as error:  # noqa: BLE001
        return _refused_at_parse(record, error, started, out)
    try:
        result = runner.run(spec)
    except Exception as error:  # noqa: BLE001
        kind, details = classify(error, model)
        entry["status"] = "refused"
        failed = _failing_step(spec) if kind == "check" else None
        grid = np.asarray(runner.timeline(spec))
        entry["refusal"] = dict(kind=kind, message=str(error),
                                time_s=float(grid[failed]) if failed is not None else None)  # fmt: skip
        entry["checks"] = dict(device_checks=list(model.DEVICE_CHECKS), diagnostics={},
                               failed=dict(check=details["name"], message=str(error)))  # fmt: skip
        record["extra"]["refusal"] = details | dict(failed_step=failed)
        record["extra"]["seconds"] = time.time() - started
        return _write(record, out)
    out = Path(out)
    arrays, rows = saved_arrays(result, model, p, out.with_name(out.stem + ".run"))
    side = pair["side"]
    digests = {name: takeover.digest(value) for name, value in arrays.items()}
    unmapped = []
    for meaning, names in sorted(pair["records"].items()):
        name = names[side]
        if name not in arrays:
            unmapped.append(meaning)
            continue
        part = arrays[name] if side == "wash" else takeover.select(arrays[name], names["index"])
        digests[f"mapped:{meaning}"] = takeover.digest(part)
    reader = Reader(spec, None, model, p)
    ions = [reader.ion_amounts(row) for row in rows]
    entry["t"] = [float(t) for t in result.times]
    entry["digests"] = digests
    entry["largest_ion_change_fmol"] = float(max(np.max(np.abs(i - ions[0]), initial=0.0) for i in ions))
    entry["checks"] = dict(device_checks=list(model.DEVICE_CHECKS), diagnostics=dict(result.diagnostics), failed=None)
    record["arrays"] = {name: encoded(value) for name, value in arrays.items()}
    record["extra"]["unmapped"] = unmapped
    record["extra"]["seconds"] = time.time() - started
    return _write(record, out)


def _failing_step(spec):
    """The step whose row failed, found by stepping the run again in windows of one step (only after the runner
    refused it, for the refusal's `time_s`)."""
    from cells.execution.windows import WindowPolicy, iter_windows

    last = 0
    try:
        for window in iter_windows(spec, WindowPolicy(1, "full")):
            last = window.start_step + len(np.asarray(window.times)) - 1
    except Exception:  # noqa: BLE001 - the refusal the runner raised.
        return last + 1
    return None


def parse(job, out):
    """A parse-only pass: the world built, parsed and bound, with no step. It records pass or refuse, the echo and
    the IDs, and no number of the engine's."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from cells.definitions.specs import parse_spec
    from cells.registry.models import get_model

    try:
        definition, block = definition_of(job)
    except worlds.WorldError as error:  # The builder's tooling cannot build it yet: no engine refusal.
        return _write(dict(kind=PARSE_KIND, run=job["run"], status="unbuilt", refusal=None, why=str(error)), out)
    record = dict(kind=PARSE_KIND, run=job["run"], status="parsed", refusal=None, operators=operators_of(definition),
                  solver=definition["execution"]["solver"], heat=heat_of(definition), heat_id=heat_id_of(definition),
                  inputs=None, fields=None, source=source())  # fmt: skip
    try:
        spec = parse_spec(definition)
        model = get_model(spec.model)
        state, _ = model.initial_values(spec)
    except Exception as error:  # noqa: BLE001
        kind, details = classify(error)
        record["status"] = "refused"
        record["refusal"] = dict(kind=kind, message=str(error), name=details["name"])
        return _write(record, out)
    record["inputs"] = None if block is None else worlds.echo(spec.to_dict())
    record["fields"] = list(type(state)._fields)
    # The names of what a run saves beside its state (G14), for the takeover map's check: the layout write_run saves,
    # and the ledgers and diagnostics of the composite's own host checks on the start, with no step.
    from cells.execution.state import initialise

    start = initialise(spec)
    _, p = model.initial_values(spec)
    record["layout"] = list(type(start.layout)._fields)
    record["ledgers"] = list(model.balances(state, p))
    record["diagnostics"] = list(model.check_values(type(state)(*(np.asarray(v) for v in state)), spec))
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
