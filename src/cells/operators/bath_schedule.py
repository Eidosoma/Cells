"""Operator cells.operator.scheduled_bath_composition@1: a held bath's composition changed on the dt grid (FR-10).

docs/BATH_SCHEDULE_DESIGN.md (accepted by the lead with the advisor, D169). At declared times on the
dt grid, an event map sets each scheduled held bath's composition to its declared one plus a sum of
neutral formula units, c = c0 + sum_f a_f nu_f. Each unit's counts nu_f are integers, and its charge
sum_s z_s nu_sf is checked to be exactly 0 in integer arithmetic (D152's integer moiety form), so
every step is electroneutral by construction and a net-charged step is refused. The offsets a_f of
an event are absolute against the declared composition, so successive events never accumulate
rounding. The bath's held content is this operator's state. @3 reads it through the view of
extracellular_amount_reference at that bath (an adapter view field), so @3's transport, its IMEX
face weights and reservoir potential mu_b, RK4's derivative and the run-time membrane rate all see
the scheduled composition (models/surface_pump_v3.imex_step,
models/surface_tissue.derivative_from_field).

The frame (design §2.1). @3 pins a held bath's increment at zero (surface_tissue.domain_valid, the
mask outside_active & ~reservoir), and a held bath's exchange with the tissue is supply
(numerics/surface_transport.transport), so a held bath's content lies outside @3's tissue: its free
energy is in no ledger, and @3 books every supply at the view's mu_b. So:
* records, with no heat or work role (the reservoir's content is outside the energy ledger, and its
  free energy scales with the bath's nominal volume, which as work would loosen the IMEX bound):
  - bath_dose_fmol, the dose: the controller's supply to the reservoir, kept apart from @3's
    reservoir_supplied (the reservoir's supply to the tissue);
  - bath_dose_free_energy_pJ, its exact free-energy change at the declared volume
    (adapter.species_chemical_free_energy_pJ; the older law's chemical work of a dose, models/
    surface_bath_events.signal_values). A neutral step has no electrical part, so this is the
    composition change's whole external work;
  - bath_compensation_charge_C, the older rule's compensating electrode charge, -F sum_s z_s dn_s
    (surface_bath_events.Adapter.balances: "Its held electrode supplies the opposite charge"). A
    neutral step makes it zero to rounding, which this operator's own ledger checks. The bath's
    charge anchor is not changed, so neither the field (a held bath is a fixed node) nor @3's
    electrode ledger moves;
* the reconciliation term K of @3's reservoir-work ledger, this operator's own ledger term, never a
  write into @3's reservoir_work_pJ. @3's ledger is W - 1e-3 sum_s mu0_s S_s at the declared mu0,
  while @3 books each epoch's supply at that epoch's mu: K = B + 1e-3 sum_s (mu_now - mu0) S_s, with
  B updated at each event by 1e-3 sum_s (mu_old - mu_new) S_s(t_e). The electrical parts z F phi_b
  cancel in the differences, so only RT ln(c / c0) enters;
* the energy ledger needs no term: at an event nothing in the tissue moves.

Step checks (R5): @3's bounds on the definition with each scheduled bath at its per-species maximum
over the schedule (inner_check_spec): the explicit-rate bound's slope term grows with max(c).

Refusals. At the definition: a target that is not a held bath; a formula unit with a count that is
not a positive int, an unknown species, or a nonzero integer charge; an event at or before 0, at or
beyond the end, off the dt grid, out of time order for a bath, naming an unscheduled bath or an
undeclared unit, or leaving a species of a bath non-positive; more than 1,024 species (the shared
cap, FR-43 / D315); an anisosmotic step beside water@1, whose bath water potential is bound at the
definition (the design's door W); and (milestone 2, the design's §8) a step outside the measured
region: a step is admitted only if a measured passing point of its key (neutral species by class,
ions by species ID) and direction dominates its ratio and level, under ARS(2,2,2) at dt <= 1 ms or
RK4 at dt <= 0.1 ms, beside faces at kappa/V <= 10/s (and, in §8.4's face-free neutral region where
no active diffusive face conducts the neutral species beside the bath, at per-cell membrane rate
sum(P*A)/V <= 1/s including cells.kind.passive_routes@1 patch permeabilities). The composite's own
structure check refuses cells.operator.local_species_reactions@1 (it reads the field as declared, a nominal
conflict: the design's door S), cells.operator.scheduled_membrane_insertion@1 (a second provider of the field),
the closers (the field is padded beside them) and so the lumens. The stationary analysis does not
admit the composite (its own ID check). At run time: a target that is not finite and positive.

Idle: a step with no event due selects the start state, and before a bath's first event its control
is its declared reference amounts themselves, so with no event the view is the declared array bit
for bit.

A dose from nothing is D150's unresolved switch-on at the face beside the bath, a known limit
(D169): the host energy ledger refuses it in species-only worlds and a mixed one runs it unseen
(FR-10's probe 1), so milestone 2 refuses it at the definition, with every other step outside the
measured region (MEASURED_POINTS: §7's staircase probe and milestone 2's probes I and D). Dose
through stairs inside the region.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.laws.electrochemistry import CHARGE_PER_FMOL, R
from cells.models import pump_composite_adapter as adapter
from cells.models import surface_pump as first
from cells.numerics import osmotic_water as water_law
from cells.numerics.clock_instants import ON_THE_GRID, on_grid  # D283's one predicate.
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import species_common as common
from cells.operators.contract import Change, Operator, check_declarations

LAW_ID = "cells.operator.scheduled_bath_composition@1"
EVENTS_KEY = "bath_composition_events"
WATER_LAWS = (water_law.LAW_ID,)  # Their bath water potential is bound at the definition.
ISOSMOTIC_RTOL = 1e-12  # |sum_s dc_s| against sum_s c0_s beside water@1.
DOSE_FLOOR_FMOL = 1e-12  # Floors of the own ledgers (plus the per-step rounding).
ENERGY_FLOOR_PJ = 3e-12
CHARGE_FLOOR_C = 3e-25
# Milestone 2 (the design's §8): a step is admitted only inside the measured region.
ARS_LAW = "cells.solver.imex_ars222_face_electromigration@1"
MEASURED_DT = {ARS_LAW: 1e-3, "rk4": 1e-4}  # Solver: its largest measured step (s).
MEASURED_FACE_RATE = 10.0  # 1/s: the fastest face (kappa / V of its other node) measured.
MEASURED_FACE_FREE_MEMBRANE_RATE = 1.0  # 1/s: fastest membrane P*A/V measured on face-free baths.
NEUTRAL = "neutral"  # The key of every species of valence 0.
# {(key, direction): ((ratio, level mM), ...)}: each point passed under both solvers, ARS at 1 ms
# and RK4 at 0.1 ms (the design's §7). Neutral species are keyed by class, ions by species ID.
MEASURED_POINTS = {
    # The staircase probe (run-2a7e594/staircase): stairs of 100 and single steps of 10.
    (NEUTRAL, "up"): ((100.0, 1e-3), (10.0, 1e-2), (3.0, 3e-3), (1.5, 1.5e-3)),
    # Milestone 2's probe D (m2-probes/run-3d16980): steps down from 1e-2 and 1e-3 mM.
    (NEUTRAL, "down"): ((10.0, 1e-3), (100.0, 1e-3), (10.0, 1e-2), (100.0, 1e-2)),
    # Milestone 2's probe I: KCl for NaCl from K 5 mM; K rises, Na falls.
    ("K", "up"): ((1.5, 7.5), (3.0, 15.0), (10.0, 50.0)),
    ("Na", "down"): ((145.0 / 142.5, 145.0), (145.0 / 135.0, 145.0), (1.45, 145.0)),
}
# FR-77: neutral steps at a bath with no active diffusive face conducting that species (face rates
# all zero) and every membrane patch touching the bath at P*A/V <= MEASURED_FACE_FREE_MEMBRANE_RATE.
# Each corner passed under both ARS(2,2,2) at 1 ms and RK4 at 0.1 ms from midpoint and equilibrium.
FACE_FREE_MEASURED_POINTS = {
    (NEUTRAL, "up"): ((400.0, 0.02), (100.0, 5.0)),
    (NEUTRAL, "down"): ((1e5, 5.0),),
}
# FR-83: closure-changing steps on a face-free buffered held bath (cells.kind.rapid_proton_buffer@1
# v1 or cells.binding.rapid_binding@1), CPU only, ARS(2,2,2) at dt <= 1 ms, per-cell membrane rate
# sum(P*A)/V <= MEASURED_BUFFERED_MEMBRANE_RATE (1/s). Closure-held species are measured on their
# equilibrium free concentration c_free; accompanying monovalent titration counter-ions on total c.
MEASURED_BUFFERED_MEMBRANE_RATE = 1.0  # 1/s
BUFFERED_PROTON = "buffered_proton"
BUFFERED_SPECIES = "buffered_species"
BUFFERED_COUNTERION = "buffered_counterion"
BUFFERED_FACE_FREE_MEASURED_POINTS = {
    (BUFFERED_PROTON, "up"): ((10.0, 1e-2),),
    (BUFFERED_PROTON, "down"): ((10.0, 1e-2),),
    (BUFFERED_SPECIES, "up"): ((10.0, 50.0),),
    (BUFFERED_SPECIES, "down"): ((10.0, 50.0),),
    (BUFFERED_COUNTERION, "up"): ((1.5, 200.0),),
    (BUFFERED_COUNTERION, "down"): ((1.5, 200.0),),
}
REGION_RTOL = 1e-9  # A step on a measured corner, to representation.

STATE_AXES = {
    "bath_held_amount_fmol": ["species", "extracellular_slot"],  # Held content; 0 off the baths.
    "bath_dose_fmol": ["species", "extracellular_slot"],  # Cumulative dose (a record).
    "bath_dose_free_energy_pJ": ["extracellular_slot"],  # Its free-energy change (a record).
    "bath_compensation_charge_C": ["extracellular_slot"],  # -F sum z dose (a record, ~0).
    "bath_reservoir_work_term_pJ": ["extracellular_slot"],  # B of K.
    "bath_energy_magnitude_pJ": ["extracellular_slot"],  # Magnitudes of the bookings.
}
LAYOUT_FIELDS = ("bath_scheduled",)  # [outside] bool: the scheduled held baths.
CONTROL_FIELDS = ("bath_target_amount_fmol",)  # [species, outside]: the held content in force.
# FR-83 (D148 static-absence): appended ONLY when a scheduled held bath is held by a rapid-binding
# stage read (BufferedScheduledBathComposition); unbuffered bath-schedule worlds and static buffered
# held-bath worlds never carry these fields or trace their branches.
BUFFERED_STATE_AXES = STATE_AXES | {
    "bath_held_free_concentration_mM": ["species", "extracellular_slot"],
    "bath_held_speciation_energy_pJ": ["extracellular_slot"],
}
BUFFERED_CONTROL_FIELDS = (
    *CONTROL_FIELDS,
    "bath_target_free_concentration_mM",
    "bath_target_speciation_energy_pJ",
)
LEDGERS = ("bath_dose", "bath_dose_free_energy", "bath_neutrality")
LEDGER_DIAGNOSTICS = (
    "bath_dose_balance_error_fmol",
    "bath_dose_free_energy_error_pJ",
    "bath_neutrality_error_C",
)
LEDGER_MESSAGE = "Bath schedule accounting failed: "


@dataclass(frozen=True)
class FormulaUnit:
    name: str
    counts: tuple  # ((species id, positive int count), ...) as declared.


@dataclass(frozen=True)
class BathScheduleDeclaration:
    law: str
    baths: tuple  # Held bath IDs, in declared order.
    formula_units: tuple  # FormulaUnit, in declared order.


@dataclass(frozen=True)
class BathEvent:
    time: float
    baths: tuple
    offsets: tuple  # ((unit name, mM), ...) as declared; units not named are 0.


@dataclass(frozen=True)
class BathProgram:
    events: tuple  # BathEvent, as declared.
    held: (
        tuple  # Per scheduled bath: ((time, amounts), ...) from time 0, the declared content first.
    )


# ------------------------------------------------------------------ definition


def _finite(value, what):
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ConfigError(f"{LAW_ID}: {what} is a finite number")
    return float(value)


def parse_declaration(raw, base):
    _fields(raw, {"law", "baths", "formula_units"}, "bath schedule")
    if raw["law"] != LAW_ID:
        raise ConfigError("A bath schedule requires law " + LAW_ID)
    m = base.model
    outside = {c.id: c for c in m.extracellular}
    if type(raw["baths"]) is not list or not raw["baths"]:
        raise ConfigError(f"{LAW_ID} declares the held baths it schedules in a non-empty list")
    baths = []
    for name in raw["baths"]:
        bath = identifier(name)
        if bath not in outside:
            raise ConfigError(f"{LAW_ID} schedules an undeclared outside node {bath!r}")
        if not outside[bath].reservoir:
            raise ConfigError(
                f"{LAW_ID} schedules held baths only; {bath!r} is a finite node, which cannot be "
                "clamped"
            )
        baths.append(bath)
    if len(set(baths)) != len(baths):
        raise ConfigError(f"{LAW_ID} lists a bath twice")
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    if not isinstance(raw["formula_units"], dict) or not raw["formula_units"]:
        raise ConfigError(f"{LAW_ID} declares its formula units as a non-empty object")
    units = []
    for name, counts in raw["formula_units"].items():
        unit = identifier(name)
        if not isinstance(counts, dict) or not counts:
            raise ConfigError(f"{LAW_ID}: formula unit {unit} declares its species counts")
        rows, charge = [], 0
        for species, count in counts.items():
            if species not in valence:
                raise ConfigError(
                    f"{LAW_ID}: formula unit {unit} names a species the model does not declare: "
                    f"{species!r}"
                )
            if type(count) is not int or count < 1:
                raise ConfigError(
                    f"{LAW_ID}: formula unit {unit}'s counts are positive integers (as D152's "
                    "moieties)"
                )
            rows.append((species, count))
            charge += valence[species] * count  # Integer arithmetic: exact.
        if charge != 0:
            raise ConfigError(
                f"{LAW_ID}: formula unit {unit} carries a net charge of {charge} (integer valences "
                "times counts); a net-charged step is refused in version 1, so every step is "
                "electroneutral by construction"
            )
        units.append(FormulaUnit(unit, tuple(rows)))
    return BathScheduleDeclaration(LAW_ID, tuple(baths), tuple(units))


def declaration_to_dict(declaration):
    if type(declaration) is not BathScheduleDeclaration or any(
        type(u) is not FormulaUnit for u in declaration.formula_units
    ):
        raise ConfigError("Require explicit immutable bath schedule declaration types")
    return dict(
        law=declaration.law,
        baths=list(declaration.baths),
        formula_units={u.name: dict(u.counts) for u in declaration.formula_units},
    )


def unit_change(declaration, offsets, species_ids):
    """[species] the concentration change sum_f a_f nu_f (mM) of one event's offsets.

    Each species' terms a_f nu_f are summed by math.fsum, correctly rounded, so the change does not
    depend on the order of the recipe's entries. A left-to-right running total lost a small term
    between a large one and its negative: with +A, +d and -A it gave A + d = A, then 0, and the
    dose was erased (the independent Lean project's finding, lean/PROGRESS.md "Bath recipe order",
    20 November 2026). With two terms or fewer per species the two sums are equal bit for bit, as
    in every registered world (45 worlds, 87 sums, 20 November 2026)."""
    counts = {u.name: dict(u.counts) for u in declaration.formula_units}
    terms = {}
    for unit, amount in offsets:
        for species, count in counts[unit].items():
            terms.setdefault(species, []).append(count * amount)
    change = np.zeros(len(species_ids))
    for species, values in terms.items():
        change[species_ids.index(species)] = math.fsum(values)
    return change


def parse_events(raw, base, declaration):
    """The events (module docstring) and each scheduled bath's held content over time (host)."""
    events_raw = raw[EVENTS_KEY]
    if type(events_raw) is not list:
        raise ConfigError(f"{EVENTS_KEY} requires an explicit list")
    dt, end = base.execution.dt, base.experiment.end_time
    m = base.model
    species_ids = list(m.species_ids)
    known = {u.name for u in declaration.formula_units}
    events = []
    for entry in events_raw:
        _fields(entry, {"time", "baths", "formula_units_mM"}, f"{EVENTS_KEY} entry")
        time = _finite(entry["time"], "an event time")
        if not 0.0 < time < end:
            raise ConfigError(
                f"{LAW_ID}: an event lies after time 0 and before the end time (the declared "
                "composition is the initial one)"
            )
        if on_grid(time, dt) is None:
            raise ConfigError(f"{LAW_ID}: an event time must be {ON_THE_GRID}")
        if type(entry["baths"]) is not list or not entry["baths"]:
            raise ConfigError(f"{LAW_ID}: an event names the baths it sets")
        baths = tuple(identifier(b) for b in entry["baths"])
        for bath in baths:
            if bath not in declaration.baths:
                raise ConfigError(f"{LAW_ID}: an event names an unscheduled bath {bath!r}")
        if len(set(baths)) != len(baths):
            raise ConfigError(f"{LAW_ID}: an event names a bath twice")
        offsets_raw = entry["formula_units_mM"]
        if not isinstance(offsets_raw, dict):
            raise ConfigError(f"{LAW_ID}: an event's formula_units_mM is an object")
        offsets = []
        for unit, amount in offsets_raw.items():
            if unit not in known:
                raise ConfigError(f"{LAW_ID}: an event names an undeclared formula unit {unit!r}")
            offsets.append((unit, _finite(amount, f"the offset of {unit}")))
        events.append(BathEvent(time, baths, tuple(offsets)))
    outside = {c.id: c for c in m.extracellular}
    held = []
    for bath in declaration.baths:
        node = outside[bath]
        declared = tuple(node.initial_amount_fmol)
        series = [(0.0, declared)]
        for event in events:
            if bath not in event.baths:
                continue
            if event.time <= series[-1][0]:
                raise ConfigError(f"{LAW_ID}: the events of bath {bath} increase strictly in time")
            change = unit_change(declaration, event.offsets, species_ids)
            amounts = tuple(
                float(n + node.volume_pL * c) for n, c in zip(declared, change, strict=True)
            )
            if not all(np.isfinite(a) and a > 0 for a in amounts):
                raise ConfigError(
                    f"{LAW_ID}: the event at {event.time} s leaves a species of bath {bath} "
                    "non-positive (every species stays positive, at least at its trace)"
                )
            series.append((event.time, amounts))
        held.append(tuple(series))
    return BathProgram(tuple(events), tuple(held))


def events_to_dict(schedule):
    if type(schedule) is not BathProgram or any(type(e) is not BathEvent for e in schedule.events):
        raise ConfigError("Require explicit immutable bath schedule types")
    return {
        EVENTS_KEY: [
            dict(time=e.time, baths=list(e.baths), formula_units_mM=dict(e.offsets))
            for e in schedule.events
        ]
    }


def held_at(schedule, time):
    """Each scheduled bath's held content in force at `time` (hashable)."""
    out = []
    for series in schedule.held:
        k = bisect_right([t for t, _ in series], time)
        out.append(series[max(k, 1) - 1][1])
    return tuple(out)


def steps(spec, declaration, schedule):
    """Every step of every scheduled bath: (bath, time, species, valence, c, c') in mM."""
    m = spec.model
    volumes = {c.id: c.volume_pL for c in m.extracellular}
    out = []
    for bath, series in zip(declaration.baths, schedule.held, strict=True):
        for (_, before), (time, after) in zip(series[:-1], series[1:], strict=True):
            for s, (a, b) in enumerate(zip(before, after, strict=True)):
                if a != b:
                    v = volumes[bath]
                    out.append((bath, time, m.species_ids[s], m.valence[s], a / v, b / v))
    return out


def face_rates(spec, bath, s):
    """[1/s] kappa / V of the other node, for species row s, over every face touching `bath`."""
    m = spec.model
    nodes = {c.id: c for c in m.extracellular}
    rates = []
    for f in (*m.faces, *getattr(m, "forms_faces", ())):
        if bath not in (f.sender, f.receiver):
            continue
        other = nodes[f.receiver if f.sender == bath else f.sender]
        if other.reservoir:
            continue
        kappa = 1e15 * f.diffusivity_m2_per_s[s] * f.area_m2 / f.length_m  # pL/s
        rates.append(kappa / other.volume_pL)
    return rates


def membrane_rates(spec, bath, s):
    """[1/s] per-cell total 1e15 * P_s * A / V_cell summed over all membrane patches touching
    `bath` (own + cells.kind.passive_routes@1 patch permeabilities)."""
    m = spec.model
    species_name = m.species_ids[s]
    cells = {c.id: c for c in m.cells}
    extra_perm = {}
    for kind_id, decl in getattr(m, "kinds", ()):
        if kind_id != "cells.kind.passive_routes@1":
            continue
        routes = decl if isinstance(decl, (tuple, list)) else getattr(decl, "routes", ())
        for route in routes:
            if getattr(route, "host_kind", None) == "patch" and route.species == species_name:
                perm = getattr(route, "permeability", 0.0)
                if (
                    not isinstance(perm, bool)
                    and isinstance(perm, (int, float))
                    and math.isfinite(perm)
                    and perm > 0.0
                ):
                    extra_perm[route.host] = extra_perm.get(route.host, 0.0) + float(perm)
    by_cell = {}
    for patch in m.membranes:
        if patch.outside != bath:
            continue
        perm = float(patch.permeability_m_per_s[s]) + extra_perm.get(patch.id, 0.0)
        rate = 1e15 * perm * patch.area_m2 / cells[patch.inside].volume_pL
        by_cell[patch.inside] = by_cell.get(patch.inside, 0.0) + rate
    return list(by_cell.values())


def scheduled_buffered_baths(model):
    """Sorted held bath IDs that are both held by a stage read and scheduled by this operator
    (FR-83). Empty when no buffered held bath is scheduled."""
    operators = getattr(model, "operators", ())
    if not operators:
        return ()
    from cells.models.surface_pump_v3 import _buffered_held_bath_kinds

    buffered = {bath for _, baths in _buffered_held_bath_kinds(model) for bath in baths}
    if not buffered:
        return ()
    scheduled = set()
    for decl in operators:
        if getattr(decl, "law", None) == LAW_ID:
            scheduled |= set(getattr(decl, "baths", ()))
    return tuple(sorted(scheduled & buffered))


def bath_has_active_face(spec, bath):
    """Whether `bath` touches any face to a finite outside node with positive diffusivity."""
    m = spec.model
    nodes = {c.id: c for c in m.extracellular}
    for f in (*m.faces, *getattr(m, "forms_faces", ())):
        if bath not in (f.sender, f.receiver):
            continue
        other = nodes[f.receiver if f.sender == bath else f.sender]
        if other.reservoir:
            continue
        if any(d > 0.0 for d in f.diffusivity_m2_per_s):
            return True
    return False


def bath_has_inward_rectifier(spec, bath):
    """Whether any membrane patch facing `bath` carries an inward rectifier passive route
    (unconditional across species; FR-83)."""
    m = spec.model
    bath_patches = {p.id for p in m.membranes if p.outside == bath}
    for kind_id, decl in getattr(m, "kinds", ()):
        if kind_id != "cells.kind.passive_routes@1":
            continue
        routes = decl if isinstance(decl, (tuple, list)) else getattr(decl, "routes", ())
        for route in routes:
            if (
                getattr(route, "host_kind", None) == "patch"
                and route.host in bath_patches
                and getattr(route, "law", None)
                == "cells.route.inward_rectifier_linear_driving_force@1"
            ):
                return True
    return False


def buffered_membrane_rates(spec, bath, s):
    """Per-cell passive membrane rates [1/s] for species row `s` across every membrane patch
    touching `bath`, summing own patch permeability, cells.kind.passive_routes@1 patch routes, and
    @3 channel populations (max_permeability * relative_permeability * abundance). Active pumps and
    cells.kind.transporter@1 / rotary motors are bounded at every IMEX stage by their runtime
    stage_term and material_term limits."""
    m = spec.model
    species_name = m.species_ids[s]
    cells = {c.id: c for c in m.cells}
    bath_patches = {p.id for p in m.membranes if p.outside == bath}
    extra_perm = {}
    for kind_id, decl in getattr(m, "kinds", ()):
        if kind_id != "cells.kind.passive_routes@1":
            continue
        routes = decl if isinstance(decl, (tuple, list)) else getattr(decl, "routes", ())
        for route in routes:
            if (
                getattr(route, "host_kind", None) == "patch"
                and route.host in bath_patches
                and route.species == species_name
            ):
                if getattr(route, "law", None) == "cells.route.inward_rectifier_linear_driving_force@1":
                    continue
                perm = getattr(route, "permeability", 0.0)
                if (
                    not isinstance(perm, bool)
                    and isinstance(perm, (int, float))
                    and math.isfinite(perm)
                    and perm > 0.0
                ):
                    extra_perm[route.host] = extra_perm.get(route.host, 0.0) + float(perm)
    for ch in getattr(m, "channels", ()):
        if ch.membrane_id not in bath_patches:
            continue
        for ion in ch.permeant_ions:
            if ion.species_id == species_name:
                perm = (
                    float(ch.max_permeability_m_per_s)
                    * float(ion.relative_permeability)
                    * float(ch.abundance)
                )
                if math.isfinite(perm) and perm > 0.0:
                    extra_perm[ch.membrane_id] = extra_perm.get(ch.membrane_id, 0.0) + perm
    by_cell = {}
    for patch in m.membranes:
        if patch.outside != bath:
            continue
        perm = float(patch.permeability_m_per_s[s]) + extra_perm.get(patch.id, 0.0)
        rate = 1e15 * perm * patch.area_m2 / cells[patch.inside].volume_pL
        by_cell[patch.inside] = by_cell.get(patch.inside, 0.0) + rate
    return list(by_cell.values())


def admitted(key, direction, ratio, level, *, table=MEASURED_POINTS):
    """Whether a measured point of (key, direction) in `table` dominates (ratio, level)."""
    bound = 1.0 + REGION_RTOL
    return any(
        ratio <= r * bound and level <= c * bound
        for r, c in table.get((key, direction), ())
    )


def _check_standard_step(spec, bath, time, species, valence, c, c_new, ids):
    """Check one unbuffered species step against MEASURED_POINTS and FACE_FREE_MEASURED_POINTS."""
    key = NEUTRAL if valence == 0 else species
    direction = "up" if c_new > c else "down"
    ratio, level = max(c, c_new) / min(c, c_new), max(c, c_new)
    s_idx = ids.index(species)
    rates = face_rates(spec, bath, s_idx)
    fast = [r for r in rates if r > MEASURED_FACE_RATE]
    if fast:
        raise ConfigError(
            f"{LAW_ID}: the step of {species} at bath {bath} at {time} s crosses a face at "
            f"{max(fast):g}/s beside it; steps are measured only beside faces at "
            f"kappa/V <= {MEASURED_FACE_RATE:g}/s (the design's §8)"
        )
    if admitted(key, direction, ratio, level):
        return
    face_free = key == NEUTRAL and not any(r > 0.0 for r in rates)
    if face_free:
        mem_rates = membrane_rates(spec, bath, s_idx)
        fast_mem = [
            r
            for r in mem_rates
            if r > MEASURED_FACE_FREE_MEMBRANE_RATE * (1.0 + REGION_RTOL)
        ]
        if fast_mem:
            raise ConfigError(
                f"{LAW_ID}: the face-free {direction} step of {species} at bath {bath} at "
                f"{time} s crosses membrane patches at {max(fast_mem):g}/s on a cell beside "
                "it; face-free neutral steps beyond the face-attached region are measured "
                f"only at per-cell membrane rate sum(P*A)/V <= "
                f"{MEASURED_FACE_FREE_MEMBRANE_RATE:g}/s (the design's §8.4)"
            )
        if admitted(key, direction, ratio, level, table=FACE_FREE_MEASURED_POINTS):
            return
    points = MEASURED_POINTS.get((key, direction), ())
    ff_points = FACE_FREE_MEASURED_POINTS.get((key, direction), ()) if face_free else ()
    all_points = (*points, *ff_points)
    raise ConfigError(
        f"{LAW_ID}: the {direction} step of {species} at bath {bath} at {time} s, from "
        f"{c:g} to {c_new:g} mM (ratio {ratio:g}, level {level:g} mM), lies outside the "
        f"measured region for ({key}, {direction}): "
        + (
            "admitted steps have a ratio and a level both within one of "
            + ", ".join(f"(ratio {r:g}, level {lv:g} mM)" for r, lv in all_points)
            if all_points
            else "no step of that kind is measured"
        )
        + ". Dose through stairs inside the region (the design's §7 and §8)"
    )


def _check_buffered_closure_event(spec, bath, bath_slot, time, before, after, proton_name,
                                  closure_species, all_free_before, all_free_after, ids):
    """FR-83 admission for a closure-changing event on a buffered held bath:
    CPU + ARS(2,2,2) at dt <= 1 ms, face-free bath topology, per-cell membrane rate <= 1/s,
    closure-held rows checked on equilibrium free concentrations against
    BUFFERED_FACE_FREE_MEASURED_POINTS, and unheld species checked against measured neutral /
    ion / monovalent counter-ion bounds."""
    x = spec.execution
    if x.solver != ARS_LAW or x.dt > MEASURED_DT[ARS_LAW] * (1.0 + REGION_RTOL):
        raise ConfigError(
            f"{LAW_ID}: buffered held-bath closure steps are measured only under ARS(2,2,2) at "
            f"dt <= 1 ms; this definition runs {x.solver} at {x.dt} s (FR-83)"
        )
    if bath_has_active_face(spec, bath):
        raise ConfigError(
            f"{LAW_ID}: buffered held-bath closure step at bath {bath} at {time} s is attached to "
            "an active diffusive face; closure-changing steps on buffered held baths are qualified "
            "only on face-free held baths (FR-83; refused, fail closed)"
        )
    if bath_has_inward_rectifier(spec, bath):
        raise ConfigError(
            f"{LAW_ID}: buffered held-bath closure step at bath {bath} at {time} s sits beside "
            "an inward rectifier route, which is unmeasured (FR-83; refused, fail closed)"
        )
    m = spec.model
    v_bath = float(m.extracellular[bath_slot].volume_pL)
    for s_idx, species in enumerate(ids):
        in_closure = species in closure_species
        if in_closure:
            c_old = float(
                all_free_before[s_idx]
                if all_free_before.ndim == 1
                else all_free_before[s_idx, bath_slot]
            )
            c_new = float(
                all_free_after[s_idx]
                if all_free_after.ndim == 1
                else all_free_after[s_idx, bath_slot]
            )
        else:
            c_old = float(before[s_idx]) / v_bath
            c_new = float(after[s_idx]) / v_bath
        if c_old == c_new:
            continue
        direction = "up" if c_new > c_old else "down"
        ratio = max(c_old, c_new) / min(c_old, c_new)
        level = max(c_old, c_new)
        mem_rates = buffered_membrane_rates(spec, bath, s_idx)
        fast_mem = [
            r for r in mem_rates if r > MEASURED_BUFFERED_MEMBRANE_RATE * (1.0 + REGION_RTOL)
        ]
        if fast_mem:
            raise ConfigError(
                f"{LAW_ID}: buffered held-bath {direction} step of {species} at bath {bath} at "
                f"{time} s crosses membrane patches at {max(fast_mem):g}/s on a cell beside it; "
                "buffered held-bath closure steps are measured only at per-cell membrane rate "
                f"sum(P*A)/V <= {MEASURED_BUFFERED_MEMBRANE_RATE:g}/s (FR-83)"
            )
        if in_closure:
            key = BUFFERED_PROTON if species == proton_name else BUFFERED_SPECIES
            if not admitted(key, direction, ratio, level, table=BUFFERED_FACE_FREE_MEASURED_POINTS):
                pts = BUFFERED_FACE_FREE_MEASURED_POINTS.get((key, direction), ())
                raise ConfigError(
                    f"{LAW_ID}: buffered held-bath equilibrium free {direction} step of {species} "
                    f"at bath {bath} at {time} s, from {c_old:g} to {c_new:g} mM (ratio {ratio:g}, "
                    f"level {level:g} mM), lies outside the measured region for ({key}, "
                    f"{direction}): admitted steps have ratio and level within "
                    + ", ".join(f"(ratio {r:g}, level {lv:g} mM)" for r, lv in pts)
                    + ". Step through stairs inside the region (FR-83)"
                )
        else:
            valence = m.valence[s_idx]
            if valence == 0:
                if admitted(NEUTRAL, direction, ratio, level, table=MEASURED_POINTS) or admitted(
                    NEUTRAL, direction, ratio, level, table=FACE_FREE_MEASURED_POINTS
                ):
                    continue
            elif admitted(species, direction, ratio, level, table=MEASURED_POINTS):
                continue
            elif abs(valence) == 1 and admitted(
                BUFFERED_COUNTERION, direction, ratio, level, table=BUFFERED_FACE_FREE_MEASURED_POINTS
            ):
                continue
            raise ConfigError(
                f"{LAW_ID}: the {direction} step of {species} at buffered held bath {bath} at "
                f"{time} s, from {c_old:g} to {c_new:g} mM (ratio {ratio:g}, level {level:g} mM), "
                "lies outside the measured region for a buffered held-bath titration step (FR-83)"
            )


_BUFFERED_EVAL_MAX_BATCH = 32
_BUFFERED_EVAL_TARGET_BYTES = 65_536
_BUFFERED_EVAL_CACHE_LIMIT = 64


def _buffered_eval_batch_limit(species_count, extracellular_capacity):
    row_bytes = max(1, 8 * (3 * species_count + 1) * extracellular_capacity)
    return max(1, min(_BUFFERED_EVAL_MAX_BATCH, _BUFFERED_EVAL_TARGET_BYTES // row_bytes))


def refuse_unmeasured_steps(spec, declaration, schedule):
    """Milestone 2's rule (the design's §8), FR-77's face-free neutral region (§8.4), and FR-83's
    face-free buffered held-bath closure region: every step inside its measured region, or
    refused."""
    has_step = any(
        a != b
        for series in schedule.held
        for (_, before), (_, after) in zip(series[:-1], series[1:], strict=True)
        for a, b in zip(before, after, strict=True)
    )
    if not has_step:
        return
    x = spec.execution
    if x.solver not in MEASURED_DT or x.dt > MEASURED_DT[x.solver] * (1.0 + REGION_RTOL):
        raise ConfigError(
            f"{LAW_ID}: dose steps are measured only under ARS(2,2,2) at dt <= 1 ms and RK4 at "
            f"dt <= 0.1 ms; this definition runs {x.solver} at {x.dt} s (the design's §8)"
        )
    from cells.kinds import proton_buffer

    m = spec.model
    ids = list(m.species_ids)
    outside_ids = [c.id for c in m.extracellular]
    buffered_closure = proton_buffer.held_bath_closure_rows(m)
    if not (set(declaration.baths) & set(buffered_closure)):
        for bath, series in zip(declaration.baths, schedule.held, strict=True):
            v_bath = float(m.extracellular[outside_ids.index(bath)].volume_pL)
            for (_, before), (time, after) in zip(series[:-1], series[1:], strict=True):
                for s_idx, (a, b) in enumerate(zip(before, after, strict=True)):
                    if a != b:
                        _check_standard_step(
                            spec, bath, time, ids[s_idx], m.valence[s_idx], a / v_bath, b / v_bath,
                            ids,
                        )
        return

    s, o = len(ids), x.extracellular_capacity
    base_outside = np.zeros((s, o), dtype=float)
    for j, node in enumerate(m.extracellular):
        base_outside[:, j] = np.asarray(node.initial_amount_fmol, dtype=float)
    batch_limit = _buffered_eval_batch_limit(s, o)

    for bath, series in zip(declaration.baths, schedule.held, strict=True):
        bath_slot = outside_ids.index(bath)
        v_bath = float(m.extracellular[bath_slot].volume_pL)
        if bath not in buffered_closure:
            for (_, before), (time, after) in zip(series[:-1], series[1:], strict=True):
                for s_idx, (a, b) in enumerate(zip(before, after, strict=True)):
                    if a != b:
                        _check_standard_step(
                            spec, bath, time, ids[s_idx], m.valence[s_idx], a / v_bath, b / v_bath,
                            ids,
                        )
            continue
        proton_name, closure_species = buffered_closure[bath]
        # Evaluate equilibrium free concentrations in bounded chunks, retaining only the (s,)
        # bath_slot column (plus a small bounded cache for repeating compositions) so neither
        # parse_spec nor applied_definition allocates (N_changes, s, o).
        free_cache: dict[tuple[float, ...], np.ndarray] = {}
        prev_amounts = None
        prev_free = None
        for start in range(0, len(series), batch_limit):
            chunk = series[start : start + batch_limit]
            missing_keys = []
            missing_seen = set()
            states_outside = []
            for _, amounts in chunk:
                key = amounts if type(amounts) is tuple else tuple(amounts)
                if key not in free_cache and key not in missing_seen:
                    missing_seen.add(key)
                    missing_keys.append(key)
                    arr = base_outside.copy()
                    arr[:, bath_slot] = np.asarray(key, dtype=float)
                    states_outside.append(arr)
            if states_outside:
                _, _, _, all_free = proton_buffer.evaluate_held_bath_targets(spec, states_outside)
                batch_free = {
                    key: np.array(all_free[i, :, bath_slot], dtype=float, copy=True)
                    for i, key in enumerate(missing_keys)
                }
                del all_free, states_outside
                for key, col in batch_free.items():
                    if len(free_cache) < _BUFFERED_EVAL_CACHE_LIMIT:
                        free_cache[key] = col
            else:
                batch_free = {}
            for time, after in chunk:
                key = after if type(after) is tuple else tuple(after)
                cur_free = free_cache[key] if key in free_cache else batch_free[key]
                if prev_amounts is not None:
                    changed = {
                        ids[s_idx] for s_idx in range(s) if prev_amounts[s_idx] != after[s_idx]
                    }
                    if changed:
                        if changed.isdisjoint(closure_species):
                            for s_idx, (a, b) in enumerate(zip(prev_amounts, after, strict=True)):
                                if a != b:
                                    _check_standard_step(
                                        spec,
                                        bath,
                                        time,
                                        ids[s_idx],
                                        m.valence[s_idx],
                                        a / v_bath,
                                        b / v_bath,
                                        ids,
                                    )
                        else:
                            _check_buffered_closure_event(
                                spec,
                                bath,
                                bath_slot,
                                time,
                                prev_amounts,
                                after,
                                proton_name,
                                closure_species,
                                prev_free,
                                cur_free,
                                ids,
                            )
                prev_amounts = after
                prev_free = cur_free
            del batch_free


def check_definition(spec, declaration, schedule, model):
    """The species cap (as every species operator); buffered held-bath qualification gate (FR-83:
    only cells.kind.rapid_proton_buffer@1 on CPU; unknown stage reads and non-CPU backends fail
    closed); beside water@1, every step is isosmotic (door W); then every step inside its measured
    region (milestone 2, FR-77, and FR-83)."""
    common.check_species_cap(spec, LAW_ID)
    from cells.kinds import proton_buffer
    from cells.models.surface_pump_v3 import _buffered_held_bath_kinds

    buffered_hit = []
    for kind_id, baths in _buffered_held_bath_kinds(spec.model):
        hit = sorted(set(declaration.baths) & set(baths))
        if not hit:
            continue
        if kind_id != proton_buffer.KIND_ID:
            raise ConfigError(
                f"{LAW_ID} schedules held bath {hit[0]}, which is held by the stage read of "
                f"{kind_id}: only {proton_buffer.KIND_ID} is qualified for scheduled buffered "
                "held baths (FR-83; refused, fail closed)"
            )
        buffered_hit.extend(hit)
    if buffered_hit and spec.execution.backend != "cpu":
        raise ConfigError(
            f"{LAW_ID}: scheduled buffered held bath {buffered_hit[0]} requires the cpu backend "
            f"(got {spec.execution.backend!r}; FR-83, refused fail closed)"
        )
    if any(op.LAW_ID in WATER_LAWS for op in model.operators):
        check_isosmotic(declaration, schedule)
    refuse_unmeasured_steps(spec, declaration, schedule)


def check_isosmotic(declaration, schedule):
    for bath, series in zip(declaration.baths, schedule.held, strict=True):
        declared = np.asarray(series[0][1])
        for time, amounts in series[1:]:
            change = abs(
                float(
                    entity_sum(species_sum(np.asarray(amounts) - declared, xp=np), axis=None, xp=np)
                )
            )
            if change > ISOSMOTIC_RTOL * float(
                entity_sum(species_sum(declared, xp=np), axis=None, xp=np)
            ):
                raise ConfigError(
                    f"{LAW_ID}: the step of bath {bath} at {time} s is anisosmotic; beside water@1 "
                    "only isosmotic steps are admitted, since water reads the declared bath "
                    "(door W)"
                )


def bind(spec, declaration, inner_layout):
    m, x = spec.model, spec.execution
    o = x.extracellular_capacity
    outside = [c.id for c in m.extracellular]
    scheduled = np.zeros(o, dtype=bool)
    for bath in declaration.baths:
        scheduled[outside.index(bath)] = True
    reference = np.asarray(inner_layout.extracellular_amount_reference)
    s = reference.shape[0]
    state = {
        "bath_held_amount_fmol": np.where(scheduled[None, :], reference, 0.0),
        "bath_dose_fmol": np.zeros((s, o)),
        "bath_dose_free_energy_pJ": np.zeros(o),
        "bath_compensation_charge_C": np.zeros(o),
        "bath_reservoir_work_term_pJ": np.zeros(o),
        "bath_energy_magnitude_pJ": np.zeros(o),
    }
    return state, dict(bath_scheduled=scheduled)


# ------------------------------------------------------------------ the law


def _masked(mask, value, fill, *, xp):
    return xp.where(mask, value, fill)


def apply_events(state, control, p, *, xp=jnp):
    """(state after the events due at the step start, the targets' validity)."""
    scheduled = p.bath_scheduled
    held = state.bath_held_amount_fmol
    target = control.bath_target_amount_fmol
    due = scheduled & xp.any(held != target, axis=0)  # [outside]
    on = due[None, :]
    anchor = _masked(on, held, 1.0, xp=xp)
    goal = _masked(on, target, 1.0, xp=xp)
    change = _masked(on, target - held, 0.0, xp=xp)
    volume = p.extracellular_volume[None, :]
    t = p.temperature
    energy = adapter.species_chemical_free_energy_pJ(anchor, change, volume, t, xp=xp)
    magnitude = adapter.species_chemical_magnitude_pJ(anchor, change, volume, t, xp=xp)
    if hasattr(state, "bath_held_free_concentration_mM"):
        # FR-83 (static): exact 53-bit precomputed equilibrium free concentrations and ΔS_c.
        mask = on & p.reservoir_free_mask
        old_free = _masked(mask, state.bath_held_free_concentration_mM, 1.0, xp=xp)
        new_free = _masked(mask, control.bath_target_free_concentration_mM, 1.0, xp=xp)
        ratio = xp.where(mask, old_free / new_free, anchor / goal)
        shift = 1e-3 * R * t * xp.log(ratio) * state.reservoir_supplied
        charge = CHARGE_PER_FMOL * species_sum(p.valence * change, xp=xp)
        target_sc = control.bath_target_speciation_energy_pJ
        held_sc = state.bath_held_speciation_energy_pJ
        delta_sc = xp.where(due, target_sc - held_sc, 0.0)
        sc_mag = xp.where(due, xp.abs(target_sc) + xp.abs(held_sc), 0.0)
        target_free = control.bath_target_free_concentration_mM
        new = state._replace(
            bath_held_amount_fmol=xp.where(on, target, held),
            bath_dose_fmol=state.bath_dose_fmol + change,
            bath_dose_free_energy_pJ=state.bath_dose_free_energy_pJ
            + species_sum(_masked(on, energy, 0.0, xp=xp), xp=xp)
            + delta_sc,
            bath_compensation_charge_C=state.bath_compensation_charge_C - xp.where(due, charge, 0.0),
            bath_reservoir_work_term_pJ=state.bath_reservoir_work_term_pJ
            + species_sum(_masked(on, shift, 0.0, xp=xp), xp=xp),
            bath_energy_magnitude_pJ=state.bath_energy_magnitude_pJ
            + species_sum(_masked(on, magnitude + xp.abs(shift), 0.0, xp=xp), xp=xp)
            + sc_mag,
            bath_held_free_concentration_mM=xp.where(
                on, target_free, state.bath_held_free_concentration_mM
            ),
            bath_held_speciation_energy_pJ=xp.where(due, target_sc, held_sc),
        )
        valid = (
            xp.all(xp.where(scheduled[None, :], xp.isfinite(target) & (target > 0), True))
            & xp.all(
                xp.where(scheduled[None, :], xp.isfinite(target_free) & (target_free > 0), True)
            )
            & xp.all(xp.where(scheduled, xp.isfinite(target_sc), True))
        )
    else:
        # B: 1e-3 sum_s (mu_old - mu_new) S_s, with mu_old - mu_new = RT ln(n_old / n_new).
        shift = 1e-3 * R * t * xp.log(anchor / goal) * state.reservoir_supplied
        charge = CHARGE_PER_FMOL * species_sum(p.valence * change, xp=xp)
        new = state._replace(
            bath_held_amount_fmol=xp.where(on, target, held),
            bath_dose_fmol=state.bath_dose_fmol + change,
            bath_dose_free_energy_pJ=state.bath_dose_free_energy_pJ
            + species_sum(_masked(on, energy, 0.0, xp=xp), xp=xp),
            bath_compensation_charge_C=state.bath_compensation_charge_C - xp.where(due, charge, 0.0),
            bath_reservoir_work_term_pJ=state.bath_reservoir_work_term_pJ
            + species_sum(_masked(on, shift, 0.0, xp=xp), xp=xp),
            bath_energy_magnitude_pJ=state.bath_energy_magnitude_pJ
            + species_sum(_masked(on, magnitude + xp.abs(shift), 0.0, xp=xp), xp=xp),
        )
        valid = xp.all(xp.where(scheduled[None, :], xp.isfinite(target) & (target > 0), True))
    flowing = xp.any(due)  # Nothing due: the start state, bitwise.
    selected = type(state)(*(xp.where(flowing, a, b) for a, b in zip(new, state, strict=True)))
    return selected, valid


def held_view(state, p, *, xp):
    """@3's extracellular_amount_reference: the held content at the scheduled baths, the declared
    array elsewhere (selected, never offset)."""
    return xp.where(
        p.bath_scheduled[None, :], state.bath_held_amount_fmol, p.extracellular_amount_reference
    )


def reconciliation(row, p, *, xp):
    """([outside] K, [outside] its magnitude): K = B + 1e-3 sum_s RT ln(c_now / c0) S_s, using
    equilibrium free concentrations on buffered held-bath rows (FR-83)."""
    on = p.bath_scheduled[None, :]
    now = _masked(on, row.bath_held_amount_fmol, 1.0, xp=xp)
    declared = _masked(on, p.extracellular_amount_reference, 1.0, xp=xp)
    if hasattr(row, "bath_held_free_concentration_mM"):
        mask = on & p.reservoir_free_mask
        now_free = _masked(mask, row.bath_held_free_concentration_mM, 1.0, xp=xp)
        decl_free = _masked(mask, p.reservoir_free_concentration_mM, 1.0, xp=xp)
        ratio = xp.where(mask, now_free / decl_free, now / declared)
        term = 1e-3 * R * p.temperature * xp.log(ratio) * row.reservoir_supplied
    else:
        term = 1e-3 * R * p.temperature * xp.log(now / declared) * row.reservoir_supplied
    term = _masked(on, term, 0.0, xp=xp)
    k = row.bath_reservoir_work_term_pJ + species_sum(term, xp=xp)
    return k, xp.abs(row.bath_reservoir_work_term_pJ) + species_sum(xp.abs(term), xp=xp)


def own_valid(state, p, *, xp):
    scheduled = p.bath_scheduled
    on = scheduled[None, :]
    held = state.bath_held_amount_fmol
    valid = xp.all(xp.where(on, xp.isfinite(held) & (held > 0), held == 0))
    valid &= xp.all(xp.isfinite(state.bath_dose_fmol))
    valid &= xp.all(xp.where(on, True, state.bath_dose_fmol == 0))
    for name in (
        "bath_dose_free_energy_pJ",
        "bath_compensation_charge_C",
        "bath_reservoir_work_term_pJ",
        "bath_energy_magnitude_pJ",
    ):
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value)) & xp.all(xp.where(scheduled, True, value == 0))
    if hasattr(state, "bath_held_free_concentration_mM"):
        free = state.bath_held_free_concentration_mM
        valid &= xp.all(xp.where(on, xp.isfinite(free) & (free > 0), free == 0))
        sc = state.bath_held_speciation_energy_pJ
        valid &= xp.all(xp.isfinite(sc)) & xp.all(xp.where(scheduled, True, sc == 0))
    return valid & xp.all(state.bath_energy_magnitude_pJ >= 0)


def worst_case(check_spec, declaration, schedule):
    """The definition with each scheduled bath at its per-species maximum over the schedule."""
    m = check_spec.model
    maxima = {
        bath: tuple(float(v) for v in np.max(np.asarray([a for _, a in series]), axis=0))
        for bath, series in zip(declaration.baths, schedule.held, strict=True)
    }
    outside = tuple(
        replace(c, initial_amount_fmol=maxima[c.id]) if c.id in maxima else c
        for c in m.extracellular
    )
    return replace(check_spec, model=replace(m, extracellular=outside))


class ScheduledBathComposition(Operator):
    LAW_ID = LAW_ID
    EVENT = True
    STATE_AXES = STATE_AXES
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = CONTROL_FIELDS
    EXPERIMENT_KEYS = (EVENTS_KEY,)
    VIEW_FIELDS = ("extracellular_amount_reference",)
    # Door S (docs/SCOPED_COMPOSITION_DESIGN.md §5): it replaces the anchors at its held baths only.
    VIEW_CHANGES = {"extracellular_amount_reference": Change("replace", "event", scoped=True)}
    LEDGERS = LEDGERS
    LEDGER_DIAGNOSTICS = LEDGER_DIAGNOSTICS
    LEDGER_MESSAGE = LEDGER_MESSAGE

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_declaration(raw, base)

    def to_dict(self, declaration, base):
        return declaration_to_dict(declaration)

    def parse_schedule(self, raw, base, declaration):
        return parse_events(raw, base, declaration)

    def schedule_to_dict(self, schedule, base, declaration):
        return events_to_dict(schedule)

    def schedule_times(self, schedule):
        return tuple(sorted({e.time for e in schedule.events}))

    def value_at(self, schedule, time):
        return held_at(schedule, time)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        outside = [c.id for c in spec.model.extracellular]
        slots = [outside.index(b) for b in declaration.baths]
        x = spec.execution
        idx_arr = np.asarray(indices, dtype=np.intp)
        values = np.zeros(
            (int(idx_arr.shape[0]), len(spec.model.species_ids), x.extracellular_capacity),
            dtype=np.float64,
        )
        for row, rec_idx in enumerate(idx_arr.tolist()):
            record = records[rec_idx]
            for slot, amounts in zip(slots, record, strict=True):
                values[row, :, slot] = amounts
        return (values,)

    def check_definition(self, spec, declaration, schedule, model):
        check_definition(spec, declaration, schedule, model)

    def inner_check_spec(self, check_spec, spec, declaration, schedule):
        return worst_case(check_spec, declaration, schedule)

    def batch_signature(self, declaration):
        """The scheduled baths and the formula units; event times and offsets are controls."""
        return (
            LAW_ID,
            declaration.baths,
            tuple((u.name, u.counts) for u in declaration.formula_units),
        )

    def working_size(self, spec):
        x = spec.execution
        return 8 * (3 * len(spec.model.species_ids) + 5) * x.extracellular_capacity

    def summary(self, spec, declaration, schedule, history):
        outside = [c.id for c in spec.model.extracellular]
        records = {}
        for bath in declaration.baths:
            j = outside.index(bath)
            records[bath] = dict(
                dose_fmol=dict(
                    zip(
                        spec.model.species_ids,
                        np.asarray(history.bath_dose_fmol)[-1][:, j].tolist(),
                        strict=True,
                    )
                ),
                dose_free_energy_pJ=float(np.asarray(history.bath_dose_free_energy_pJ)[-1][j]),
                compensation_charge_C=float(np.asarray(history.bath_compensation_charge_C)[-1][j]),
            )
        return {
            "bath_schedule_law": LAW_ID,
            "bath_schedule_baths": list(declaration.baths),
            "bath_schedule_formula_units": {
                u.name: dict(u.counts) for u in declaration.formula_units
            },
            "bath_schedule_events": events_to_dict(schedule)[EVENTS_KEY],
            "bath_schedule_records": records,
            "bath_schedule_frame": (
                "@3 pins a held bath's increment at zero, so its content is outside the tissue's "
                "ledgers: the dose, its free-energy change at the declared volume and the "
                "compensating charge are this operator's records, and its reconciliation term "
                "closes @3's reservoir-work ledger"
            ),
            "bath_schedule_known_limit": (
                "a dose from nothing is D150's unresolved switch-on at the face beside the bath "
                "(D169): refused by the host energy ledger in species-only worlds, unseen in mixed "
                "ones"
            ),
        }

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(spec, declaration, inner_layout)

    # ------------------------------------------------------------ step parts

    def view(self, state, p, q, *, xp):
        if hasattr(state, "bath_held_free_concentration_mM"):
            # FR-83 (intentional structural bypass): ``reservoir_free_concentration_mM`` exists in
            # ``LAYOUT_TYPE`` only when ``structure.buffered_held_baths`` is active, so it is NOT
            # added to static ``VIEW_FIELDS`` (preserving ``test_run_view.py`` and D148
            # static-absence on unbuffered worlds). ``pump_composite_adapter._view`` merges the
            # returned key while this mask scopes the write strictly to
            # ``bath_scheduled & reservoir_free_mask``, leaving unscheduled buffered baths and
            # unbuffered rows verbatim.
            base_free = (
                p.reservoir_free_concentration_mM
                if q is None
                else q.reservoir_free_concentration_mM
            )
            return dict(
                extracellular_amount_reference=held_view(state, p, xp=xp),
                reservoir_free_concentration_mM=xp.where(
                    p.bath_scheduled[None, :] & p.reservoir_free_mask,
                    state.bath_held_free_concentration_mM,
                    base_free,
                ),
            )
        return dict(extracellular_amount_reference=held_view(state, p, xp=xp))

    def changed_slots(self, spec, declaration):
        outside = [c.id for c in spec.model.extracellular]
        baths = tuple(outside.index(b) for b in declaration.baths)
        return {"extracellular_amount_reference": baths}

    def view_slots(self, p, *, xp):
        return {"extracellular_amount_reference": p.bath_scheduled}

    def event(self, state, control, p, *, xp):
        return apply_events(state, control, p, xp=xp)

    def control_valid(self, control, p, *, xp):
        target = control.bath_target_amount_fmol
        on = p.bath_scheduled[None, :]
        valid = xp.all(xp.where(on, xp.isfinite(target) & (target > 0), True))
        if hasattr(control, "bath_target_free_concentration_mM"):
            target_free = control.bath_target_free_concentration_mM
            target_sc = control.bath_target_speciation_energy_pJ
            valid &= xp.all(xp.where(on, xp.isfinite(target_free) & (target_free > 0), True))
            valid &= xp.all(xp.where(p.bath_scheduled, xp.isfinite(target_sc), True))
        return valid

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        """K in @3's reservoir-work ledger (this operator's own term), and its own ledgers."""
        k, _ = reconciliation(row, p, xp=xp)
        result["reservoir_work"] = result["reservoir_work"] - k
        return result, self.own_ledgers(row, p, xp=xp)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        """K's magnitude in the reservoir-work bound (zero until a bath's first event)."""
        _, magnitude = reconciliation(row, p, xp=xp)
        magnitudes[7] = magnitude if magnitudes[7] is None else magnitudes[7] + magnitude
        return magnitudes

    def own_ledgers(self, row, p, *, xp):
        """The dose against the held content, the free-energy record against its endpoint
        difference (the terms telescope exactly, including ΔS_c on buffered held baths), and the
        compensating charge against zero."""
        on = p.bath_scheduled[None, :]
        declared = _masked(on, p.extracellular_amount_reference, 0.0, xp=xp)
        held = row.bath_held_amount_fmol
        anchor = _masked(on, p.extracellular_amount_reference, 1.0, xp=xp)
        change = _masked(on, held - declared, 0.0, xp=xp)
        volume = p.extracellular_volume[None, :]
        energy = adapter.species_chemical_free_energy_pJ(
            anchor, change, volume, p.temperature, xp=xp
        )
        if hasattr(row, "bath_held_speciation_energy_pJ"):
            endpoint = species_sum(_masked(on, energy, 0.0, xp=xp), xp=xp) + xp.where(
                p.bath_scheduled, row.bath_held_speciation_energy_pJ, 0.0
            )
            return dict(
                bath_dose=held - declared - row.bath_dose_fmol,
                bath_dose_free_energy=row.bath_dose_free_energy_pJ - endpoint,
                bath_neutrality=row.bath_compensation_charge_C,
            )
        return dict(
            bath_dose=held - declared - row.bath_dose_fmol,
            bath_dose_free_energy=row.bath_dose_free_energy_pJ
            - species_sum(_masked(on, energy, 0.0, xp=xp), xp=xp),
            bath_neutrality=row.bath_compensation_charge_C,
        )

    def own_magnitudes(self, row, p, *, xp):
        on = p.bath_scheduled[None, :]
        declared = _masked(on, p.extracellular_amount_reference, 0.0, xp=xp)
        held = row.bath_held_amount_fmol
        anchor = _masked(on, p.extracellular_amount_reference, 1.0, xp=xp)
        change = _masked(on, held - declared, 0.0, xp=xp)
        volume = p.extracellular_volume[None, :]
        energy = adapter.species_chemical_magnitude_pJ(anchor, change, volume, p.temperature, xp=xp)
        amounts = xp.abs(held) + xp.abs(declared)
        if hasattr(row, "bath_held_speciation_energy_pJ"):
            energy_mag = (
                xp.abs(row.bath_dose_free_energy_pJ)
                + species_sum(_masked(on, energy, 0.0, xp=xp), xp=xp)
                + row.bath_energy_magnitude_pJ
                + xp.abs(xp.where(p.bath_scheduled, row.bath_held_speciation_energy_pJ, 0.0))
            )
            return (
                amounts + xp.abs(row.bath_dose_fmol),
                energy_mag,
                CHARGE_PER_FMOL * species_sum(xp.abs(p.valence) * amounts, xp=xp),
            )
        return (
            amounts + xp.abs(row.bath_dose_fmol),
            xp.abs(row.bath_dose_free_energy_pJ)
            + species_sum(_masked(on, energy, 0.0, xp=xp), xp=xp)
            + row.bath_energy_magnitude_pJ,
            CHARGE_PER_FMOL * species_sum(xp.abs(p.valence) * amounts, xp=xp),
        )

    def own_bounds(self, magnitudes, steps):
        rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
        return (
            DOSE_FLOOR_FMOL + rounding * magnitudes[0],
            ENERGY_FLOOR_PJ + rounding * magnitudes[1],
            CHARGE_FLOOR_C + rounding * magnitudes[2],
        )


class BufferedScheduledBathComposition(ScheduledBathComposition):
    """FR-83 variant of ``cells.operator.scheduled_bath_composition@1`` used statically ONLY when
    at least one scheduled held bath is held by ``cells.kind.rapid_proton_buffer@1`` (v1 or
    ``cells.binding.rapid_binding@1``). Precomputes exact 53-bit host equilibrium free
    concentrations and cumulative ΔS_c per schedule event so ``event``, ``view``,
    ``reconciliation``, and ``own_ledgers`` run with zero device root-finding loops while
    preserving strict D148 static-absence on every unbuffered and static buffered world."""

    STATE_AXES = BUFFERED_STATE_AXES
    CONTROL_FIELDS = BUFFERED_CONTROL_FIELDS

    def working_size(self, spec):
        x = spec.execution
        return 8 * (5 * len(spec.model.species_ids) + 7) * x.extracellular_capacity

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        state, layout = bind(spec, declaration, inner_layout)
        scheduled = layout["bath_scheduled"]
        reference = np.asarray(inner_layout.extracellular_amount_reference)
        outside_active = np.asarray(inner_layout.outside_active, dtype=bool)
        volume = np.asarray(inner_layout.extracellular_volume)
        safe_v = np.where(outside_active, volume, 1.0)[None, :]
        tot_conc = np.where(outside_active[None, :], reference / safe_v, 1.0)
        free_conc = np.where(
            np.asarray(inner_layout.reservoir_free_mask),
            np.asarray(inner_layout.reservoir_free_concentration_mM),
            tot_conc,
        )
        state["bath_held_free_concentration_mM"] = np.where(scheduled[None, :], free_conc, 0.0)
        state["bath_held_speciation_energy_pJ"] = np.zeros(spec.execution.extracellular_capacity)
        return state, layout

    def control_values(self, spec, declaration, schedule, records, indices, times):
        from cells.kinds import proton_buffer

        m, x = spec.model, spec.execution
        outside = [c.id for c in m.extracellular]
        slots = [outside.index(b) for b in declaration.baths]
        s, o = len(m.species_ids), x.extracellular_capacity
        idx_arr = np.asarray(indices, dtype=np.intp)
        n_rows = int(idx_arr.shape[0])
        if n_rows == 0:
            return (
                np.zeros((0, s, o), dtype=float),
                np.zeros((0, s, o), dtype=float),
                np.zeros((0, o), dtype=float),
            )
        scheduled = np.zeros(o, dtype=bool)
        for slot in slots:
            scheduled[slot] = True
        base_outside = np.zeros((s, o), dtype=float)
        for j, node in enumerate(m.extracellular):
            base_outside[:, j] = np.asarray(node.initial_amount_fmol, dtype=float)
        unique_records = []
        rec_to_pos: dict[int, int] = {}
        val_to_pos: dict[tuple[tuple[float, ...], ...], int] = {}
        local_idx = np.empty(n_rows, dtype=np.intp)
        for out_row, rec_idx in enumerate(idx_arr.tolist()):
            pos = rec_to_pos.get(rec_idx)
            if pos is None:
                record = records[rec_idx]
                key = (
                    record
                    if type(record) is tuple and all(type(a) is tuple for a in record)
                    else tuple(tuple(float(v) for v in a) for a in record)
                )
                pos = val_to_pos.get(key)
                if pos is None:
                    pos = len(unique_records)
                    val_to_pos[key] = pos
                    unique_records.append(key)
                rec_to_pos[rec_idx] = pos
            local_idx[out_row] = pos
        n_uniq = len(unique_records)
        unique_values = np.zeros((n_uniq, s, o), dtype=float)
        free_targets = np.zeros((n_uniq, s, o), dtype=float)
        sc_targets = np.zeros((n_uniq, o), dtype=float)
        batch_limit = _buffered_eval_batch_limit(s, o)
        for start in range(0, n_uniq, batch_limit):
            stop = min(start + batch_limit, n_uniq)
            outside_list = []
            for pos in range(start, stop):
                record = unique_records[pos]
                arr = base_outside.copy()
                for slot, amounts in zip(slots, record, strict=True):
                    amt = np.asarray(amounts, dtype=float)
                    unique_values[pos, :, slot] = amt
                    arr[:, slot] = amt
                outside_list.append(arr)
            _, free_concs, delta_scs, _ = proton_buffer.evaluate_held_bath_targets(
                spec, outside_list
            )
            free_targets[start:stop] = np.where(scheduled[None, None, :], free_concs, 0.0)
            sc_targets[start:stop] = np.where(scheduled[None, :], delta_scs, 0.0)
            del outside_list, free_concs, delta_scs
        if n_uniq == n_rows and bool(np.array_equal(local_idx, np.arange(n_rows, dtype=np.intp))):
            return (unique_values, free_targets, sc_targets)
        return (unique_values[local_idx], free_targets[local_idx], sc_targets[local_idx])


BUFFERED_OPERATOR = check_declarations(BufferedScheduledBathComposition)()
