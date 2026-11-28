"""cells.operator.potential_change@1: the work done by a scheduled change of a state's energy
(FR-60; D365, D430; docs/STATE_ENERGY_WORK_DESIGN.md, form 2 and its answers in §13).

**The declaration** (the experiment's): `{index, kind: potential_change, times_s, external_kT}`.
`external_kT` holds one set per time, each `{place: u}`: an external potential u, in k_BT per
molecule at the world's temperature, at finite places. Each set is absolute, the whole set in force
from its time on; a place it does not list is at 0, as every place is at the start, so restoring
the levels is `{}`. The controller is the experiment's: μ° keeps its one authority (D174, R7), and
u is added to it where the family forms a place's potential (model.place_arrays), so every copy
(log_ratio, entry_mu0, tables.mu0) is made by the one builder, and a segment's arrays are, leaf by
leaf, those of a world declared at that level.

**The change** acts at its declared time t on the state held then: after every event at or before
t, before any later one. The draw that crosses t is discarded and counted, the clock moves to t,
and the next wait is drawn at the next counter, as at every stop (§0.2d item 6); nothing else is
drawn. Every count, key, slot and reservoir supply is kept. The work

    W = Σ_p n_p (u′_p − u_p)

over the places of the two sets, at the counts held at t, is formed from integer counts and
declared values and summed by math.fsum (+0.0 at an empty place), never as a remainder (D246).
It is booked as the schedule's work, paid by `source:potential_change/<index>`. F holds u
(F(n; u) = F(n; 0) + Σ_p n_p u_p), so F after less F before is W, its check, and no heat is booked
at the change; each later event books its heat from the new rates, so q = −ΔF + w with the new u in
F, and F(n_t; u_t) − F(n_0; 0) = W − Q − S at every row. Then the segment's arrays are rebuilt and
the cached rates recomputed from them. With stale rates the ledger is off by n Δu (the note's §4).

**One booking per controller.** F holds u, so the work is n du at the change, and an event that
moves a molecule into a raised place books nothing external: the bath or the reservoir pays its u,
and the event's heat shows it (the note's §3). The work at a change says which state the
controller moves (the gauge, §2), so a declaration names the places it raises.

**Version 1** (D430's answers, Q1 to Q5 (a)): exact events, in a single lineage and in a
population, in a world without a geometry or in a prescribed shell. A population's restart (FR-22,
rung P) derives the set in force from the definition and the applied stops; it is never stored.
Refused by name:
- at the parse: a held or unknown place; a value that is not a finite number; a number of sets
  other than the number of times; a step whose Σ ν u leaves ±80 k_BT at any declared set (the
  family's event domain, §2.1, on the change's own part); times not positive, not strictly
  increasing, or beyond the horizon; a second schedule of the kind; a time another stop shares (the
  table's `alone`); and beside it a bilayer geometry, a hazard, a tension hold, shear or size
  division, or a serial transfer, whose lysis, division and pore clock read F;
- `cells.assembly_representation.rate_equations@1` (rate_equations.refusals).
A ramp, a rate of change or a set that follows the state has no key. A change of size zero is
admitted: it books +0.0 and only redraws the crossing wait, a paired control.
"""

import math

import numpy as np

from cells.definitions.specs import ConfigError, bounded_integer, finite_number
from cells.models.assembly_lineages_v2 import MODEL_ID
from cells.models.assembly_lineages_v2.interfaces import AssemblyOperator
from cells.modules import Citation
from cells.registry import operators as operator_registry

POTENTIAL_CHANGE = "cells.operator.potential_change@1"
KIND = "potential_change"
KEYS = {"index", "kind", "times_s", "external_kT"}
EVENT_DOMAIN_KT = 80.0  # §2.1: the family's event domain, applied to a step's Σ ν u
BESIDE = (  # (what, its reason): each refused beside the kind in version 1 (Q4 (a))
    "a bilayer geometry, a hazard, a tension hold, shear or size division, or a serial transfer: "
    "lysis, division and the pore clock read F, and need the segment's arrays"
)


def parse(entry, world):
    """A potential change's schedule (division.Schedule), its sets in place order."""
    from cells.models.assembly_lineages_v2 import BILAYER_GEOMETRY, division

    if set(entry) != KEYS:
        raise ConfigError(f"experiment: a potential change's keys are {sorted(KEYS)}")
    index = bounded_integer(entry["index"], "experiment: schedule index", minimum=0,
                            maximum=2**31 - 1)  # fmt: skip
    times = entry["times_s"]
    if type(times) is not list or not times:
        raise ConfigError("experiment: a potential change's times_s is a non-empty list")
    times = tuple(
        finite_number(t, "experiment: a potential change's time", positive=True) for t in times
    )
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ConfigError("experiment: a potential change's times_s are strictly increasing")
    raw = entry["external_kT"]
    if type(raw) is not list or len(raw) != len(times):
        raise ConfigError(
            "experiment: a potential change's external_kT holds one set per time, each "
            f"{{place: u}}: {len(times)} here"
        )
    finite = {p.name: i for i, p in enumerate(world.places) if not p.held}
    held = {p.name for p in world.places if p.held}
    sets = []
    for n, values in enumerate(raw):
        if not isinstance(values, dict):
            raise ConfigError(f"experiment: external_kT[{n}] is an object {{place: u}}")
        for name in values:
            if name in held:
                raise ConfigError(
                    f"experiment: external_kT[{n}] names {name}, a held place: it has no count, "
                    "and moving it would change its reservoir's work"
                )
            if name not in finite:
                raise ConfigError(f"experiment: external_kT[{n}] names {name!r}, not a place")
            value = values[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ConfigError(f"experiment: external_kT[{n}][{name}] is a finite number")
        sets.append(tuple(sorted(((name, float(values[name])) for name in values),
                                 key=lambda item: finite[item[0]])))  # fmt: skip
    for n, the_set in enumerate(sets):  # §2.1's event domain, on each step's change of u
        u = dict(the_set)
        for step in world.steps:
            change = math.fsum(
                [c * u.get(name, 0.0) for name, c in step.products]
                + [-c * u.get(name, 0.0) for name, c in step.reactants]
            )
            if abs(change) > EVENT_DOMAIN_KT:
                raise ConfigError(
                    f"experiment: external_kT[{n}] moves step {step.id}'s Σνu to {change:g} "
                    f"k_BT, beyond ±{EVENT_DOMAIN_KT:g} (the family's event domain, §2.1)"
                )
    if world.geometry is not None and world.geometry[0] == BILAYER_GEOMETRY:
        raise ConfigError(f"experiment: {POTENTIAL_CHANGE} is refused in version 1 beside {BESIDE}")
    if world.hazard is not None or world.division is not None or world.size_division is not None:
        raise ConfigError(f"experiment: {POTENTIAL_CHANGE} is refused in version 1 beside {BESIDE}")
    return division.Schedule(index, KIND, None, times, None, None, sets=tuple(sets))


def to_dict(s):
    """A potential change's declaration (division.SCHEDULE_KINDS' writer)."""
    return {"index": s.index, "kind": s.kind, "times_s": list(s.times),
            "external_kT": [dict(the_set) for the_set in s.sets]}  # fmt: skip


def refuse_beside(schedules):
    """parse_schedules' checks across schedules: one schedule of the kind, and no serial transfer
    beside it."""
    changes = [s for s in schedules if s.kind == KIND]
    if len(changes) > 1:
        raise ConfigError(
            "experiment: one potential change schedule holds the whole set at each time, so a "
            f"second could disagree about a place: schedules {[s.index for s in changes]}"
        )
    if changes and any(s.kind == "transfer" for s in schedules):
        raise ConfigError(f"experiment: {POTENTIAL_CHANGE} is refused in version 1 beside {BESIDE}")


def cross_checks(experiment):
    """parse_experiment's checks, once the horizon is parsed: no change beyond it (it would
    silently never happen, D339's count), and no tension hold beside it."""
    for s in experiment.schedules:
        if s.kind != KIND:
            continue
        late = [t for t in s.times if t > experiment.time_horizon_s]
        if late:
            raise ConfigError(
                f"experiment: potential change {s.index}'s time {late[0]:g} s is beyond the "
                f"horizon, {experiment.time_horizon_s:g} s, so it would never happen"
            )
        if experiment.tension_holds:
            raise ConfigError(
                f"experiment: {POTENTIAL_CHANGE} is refused in version 1 beside {BESIDE}"
            )


def schedule_of(spec):
    """The experiment's potential change schedule, or None."""
    found = [s for s in spec.experiment.schedules if s.kind == KIND]
    return found[0] if found else None


def external(world, capacity, the_set):
    """The set in force as a [P] vector (u at its places, 0 elsewhere), or None for the empty set,
    whose arrays are today's (model.place_arrays)."""
    if not the_set:
        return None
    out = np.zeros(capacity, dtype=np.float64)
    for name, u in the_set:
        out[world.place_index(name)] = u
    return out


def in_force(schedule, applied):
    """The set in force after the schedule's first `applied` changes: () before the first."""
    return () if applied == 0 else schedule.sets[applied - 1]


def work(world, counts, before, after):
    """(W, {place: n_p (u′_p − u_p)}) at the held counts: per place, an integer count times a
    declared difference, summed by math.fsum; +0.0 at an empty place."""
    old, new = dict(before), dict(after)
    names = sorted(set(old) | set(new), key=world.place_index)
    terms = {name: int(counts[world.place_index(name)]) * (new.get(name, 0.0) - old.get(name, 0.0))
             for name in names}  # fmt: skip
    return math.fsum(terms.values()) + 0.0, terms


def payer(schedule):
    return f"source:potential_change/{schedule.index}"


def record(world, schedule, n, time, event, counts, before, after, f_before, f_after):
    """One change's record (run.json's potential_changes): its time, schedule, the event index it
    follows, the two sets, the counts at the sets' places, W, and F before and after."""
    total, terms = work(world, counts, before, after)
    names = sorted(set(dict(before)) | set(dict(after)), key=world.place_index)
    return {
        "change": n,
        "kind": KIND,
        "time_s": time,
        "schedule": schedule.index,
        "event": int(event),
        "before_kT": dict(before),
        "after_kT": dict(after),
        "counts": {name: int(counts[world.place_index(name)]) for name in names},
        "work_by_place_kT": terms,
        "work_kT": total,
        "free_energy_before_kT": f_before,
        "free_energy_after_kT": f_after,
        "payer": payer(schedule),
    }


FORMULAS = {
    "external": "u_p, declared per place and per change (k_BT per molecule), added to mu0_p",
    "work": "W = sum_p n_p (u'_p - u_p) at the held counts (math.fsum), at each change",
    "free_energy": "F(n; u) = F(n; 0) + sum_p n_p u_p",
    "heat": "none at the change; each later event's q = ln a - ln a' from the new rates",
}

CONTRACT = {
    "declaration": "experiment.schedules: {index, kind: potential_change, times_s, external_kT}, "
    "one absolute set {place: u} per time; one schedule of the kind",
    "trigger": "each declared time, which no other stop shares; after every event at or before "
    "it, before any later one",
    "draw": "none: the draw that crosses the time is discarded and counted, as at every stop",
    "keep": "every count, key, slot and reservoir supply",
    "arrays": "the segment's arrays from model.place_arrays with the set in force; the cached "
    "rates recomputed from them",
    "booking": "W = sum_p n_p (u'_p - u_p), the schedule's work, paid by "
    "source:potential_change/<index>; no heat at the change",
    "scope": "version 1: exact events; no geometry or a prescribed shell; no hazard, hold, "
    "division or serial transfer beside it; refused by the rate equations",
}

OPERATOR = operator_registry.BUILTIN.register(
    AssemblyOperator(
        POTENTIAL_CHANGE,
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "docs/STATE_ENERGY_WORK_DESIGN.md (FR-60, form 2; answered by the user in D430); "
            "the vertex model's control work (cells.model.apical_vertex_mechanics@1) for the same "
            "booking of mechanical parameters",
            "an outside controller changes a state's energy at a declared time while every "
            "molecule stays in place; its work is the new state free energy less the old",
            "no numbers taken",
            (
                "a staircase of changes only: a ramp, a rate or feedback has no key",
                "the controller's own dissipation and source are not modelled",
            ),
        ),
        test="tests/unit/test_assembly_lineages_v2_ledger.py::"
        "test_a_potential_change_books_its_work_at_the_held_counts",
        reads="the counts at the set's places",
        writes="the segment's standard potentials (every copy, by the one builder)",
        energy_role="work: W = sum_p n_p (u'_p - u_p), paid by source:potential_change/<index>",
        rules={"keep": ["every count, key, slot and reservoir supply"]},
        stream="none: no draw, and the crossing draw is discarded and counted",
        contract=CONTRACT,
    )
)
DECLARATION = OPERATOR.record()
assert OPERATOR.operator_id == POTENTIAL_CHANGE
