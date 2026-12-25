"""Operator cells.operator.moving_slot_division@1: conserved Option-2 monotonic-awakening cell
division for growing and moving-field populations (FR-65 / FR-73 Phase B1).

Design specification: docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md §3.1, §3.2, §4.1–§4.4.

Option 2 monotonic awakening:
* The world pre-allocates static capacity N_max (compile_count == 1), with N_init initially live
  founder slots and D = N_max - N_init initially dormant slots (division_active_cell_mask[d] == 0
  at t = 0). Each dormant cell d and its exclusive finite continuum outside port o_d (if finite)
  are closed at t = 0 via CLOSES = ("active", "outside_active") (RETIRES = False).
* At each scheduled division event (strictly at exchange-interval boundaries step_index % K_exch == 0
  when composed with cells.operator.continuum_field_exchange@1, running immediately BEFORE continuum
  restaging at the unstage -> diffuse -> [DIVIDE & AWAKEN] -> restage seam), live mother slot m
  remains live as Daughter 1 with fractions (f, a) and dormant slot d awakens monotonically
  (0 -> 1) as Daughter 2 with fractions (1 - f, 1 - a):
  - Cell volume (growth_volume_increment_pL), membrane area (membrane_area_increment_m2),
    capacitance (membrane_capacitance_increment_F), channel units (population_abundance_increment),
    and channel gates (channel_gate copied to d) split conservatively with exact zero-sum
    conservation (X'_m + X'_d == X_m).
  - Intracellular species totals and immobile fixed charge split by volume fraction (f, 1 - f),
    preserving exact rapid-buffer speciation invariance (pH'_m == pH'_d == pH_m, Delta F_chem == 0)
    when a == f. When a != f, declared non-buffered intracellular mismatch carriers transfer
    delta_n_s = t_s (a - f) Q_{c,m} / (z_s F) to keep both daughters strictly isopotential
    (V'_{m,m} == V'_{m,d} == V_{m,m}, Delta U_cap == 0.0 pJ), booking exact cancellation-free
    non-negative unmixing work Delta F_cell,unmix >= 0 (bitwise 0.0 when a == f) in
    division_split_work_pJ (H_div = 0.0).
  - On grounded finite Phase 2b continuum ports, exterior plate charge transfers
    delta_n_ci,ext = -(1 - a) Q_{c,m} / (z_ci F) of the declared Phase 2b monovalent counter_ion
    from o_m to awakened o_d, conserving Q'_{c,m} + Q'_{o,m} == 0 and Q'_{c,d} + Q'_{o,d} == 0,
    with exact cancellation-free counter-ion chemical work Delta F_ext,ci booked in
    division_split_work_pJ.
  - When cells.kind.transporter@1 is declared (static variants TransporterMovingSlotDivision /
    RotaryMovingSlotDivision), cycle_capacity_fmol_s splits by (a, 1 - a), rotor_count splits
    continuously or by exact integer split (with allow_nonmotile_daughter guard), cycle_rotor_scale
    updates to N_PER_FMOL / rotor_count, daughter rotor_angle_rad resets to 0.0, and rotor_turns
    closes identically across arbitrary generations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields, _number, canonical_json
from cells.execution.row_checks import GPU_DETERMINISTIC_FLAG, has_gpu_deterministic_ops_flag
from cells.laws.mechanics import overdamped_rotor as rotor_law
from cells.models import surface_pump as first
from cells.numerics import continuum_grid as cg
from cells.numerics import gpu_eft, ideal_mixing
from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY, add_outside_term, add_total_term
from cells.numerics.extracellular_field import scatter
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import cell_growth, membrane_state
from cells.operators.contract import Change, Operator, check_declarations
from cells.registry import kind_registry

LAW_ID = "cells.operator.moving_slot_division@1"
STEP_ID = "exact_moving_slot_division_events@1"
EVENTS_KEY = "moving_slot_division_events"

ROTOR_SPLIT_CONTINUOUS = "continuous"
ROTOR_SPLIT_INTEGER = "integer"
ROTOR_SPLIT_MODES = (ROTOR_SPLIT_CONTINUOUS, ROTOR_SPLIT_INTEGER)

TRANSPORTER_KIND_ID = "cells.kind.transporter@1"
CONTINUUM_LAW_ID = "cells.operator.continuum_field_exchange@1"

R = first.R
CHARGE_PER_FMOL = first.CHARGE_PER_FMOL

# Floors for the two own ledgers (fmol, dimensionless normalized geometry).
MATERIAL_FLOOR_FMOL = 1e-18
GEOMETRY_FLOOR = 1e-15

# Fixed-radius spherocylinder minimum volume (sphere limit L = 2R, V_min = (4/3) pi R^3).
_ROD_SPHERE_COEFF = (4.0 / 3.0) * math.pi
_ROD_VOLUME_REL_TOL = 4.0 * float(np.finfo(np.float64).eps)


def _rod_min_volume_m3(radius_m):
    """Exact spherocylinder sphere-limit volume (4/3) pi R^3 (m^3), evaluated via r*r*r so
    NumPy and compiled XLA/JAX agree bitwise across float64 radii."""
    return _ROD_SPHERE_COEFF * (radius_m * radius_m * radius_m)


def _rod_min_volume_pL(radius_m):
    """Exact spherocylinder sphere-limit volume (4/3) pi R^3 in pL (cell_growth's 1e15 pL/m^3)."""
    return _rod_min_volume_m3(radius_m) * 1e15


def _rod_volume_ok(volume_pL, radius_m, *, xp=None):
    """True iff fixed-radius spherocylinder volume (pL) satisfies V >= (4/3) pi R^3 (L >= 2R)
    within 4 binary64 ULPs of m^3 <-> pL conversion rounding."""
    v_m3 = 1e-15 * volume_pL
    v_min_m3 = _rod_min_volume_m3(radius_m)
    min_bound = v_min_m3 * (1.0 - _ROD_VOLUME_REL_TOL)
    if xp is None:
        return bool(math.isfinite(v_m3) and math.isfinite(v_min_m3) and v_m3 >= min_bound)
    return xp.isfinite(v_m3) & xp.isfinite(v_min_m3) & (v_m3 >= min_bound)

INTEGER_FIELDS = (
    "division_active_cell_mask",
    "division_active_outside_mask",
    "division_event_count",
)

STATE_AXES = {
    "division_active_cell_mask": ["cell_slot"],
    "division_active_outside_mask": ["extracellular_slot"],
    "division_moved_fmol": ["species", "cell_slot"],
    "division_ext_moved_fmol": ["species", "extracellular_slot"],
    "division_fixed_charge_increment_C": ["cell_slot"],
    "division_volume_moved_pL": ["cell_slot"],
    "division_area_moved_m2": ["membrane_slot"],
    "division_capacitance_moved_F": ["membrane_slot"],
    "division_units_moved": ["channel_slot"],
    "division_split_work_pJ": ["cell_slot"],
    "division_energy_magnitude_pJ": ["cell_slot"],
    "division_event_count": ["cell_slot"],
}

TRANSPORTER_STATE_AXES = {
    **STATE_AXES,
    "division_cycle_capacity_increment_fmol_s": ["cycle_population"],
}

ROTARY_STATE_AXES = {
    **TRANSPORTER_STATE_AXES,
    "division_rotor_count_increment": ["cycle_rotor"],
    "division_rotor_turns_offset_rad": ["cycle_rotor"],
}

LAYOUT_FIELDS = (
    "division_initial_active_cells",  # [cell] bool
    "division_initial_active_outside",  # [outside] bool
    "division_dormant_cells",  # [D] int64
    "division_cell_outside_slot",  # [cell] int64 (-1 when no exclusive grounded finite outside node)
    "division_cell_patches",  # [cell, P_cell] int64
    "division_cell_patch_mask",  # [cell, P_cell] bool
    "division_cell_channels",  # [cell, C_cell] int64
    "division_cell_channel_mask",  # [cell, C_cell] bool
    "division_mismatch_weight",  # [species] float64
    "division_has_mismatch_carriers",  # scalar bool
    "division_anchor_energy_pJ",  # [cell] float64
    "division_has_counter_ion",  # scalar bool
    "division_counter_ion_row",  # scalar int64
    "division_counter_ion_valence",  # scalar float64
    "division_rotor_split_integer",  # scalar bool
    "division_allow_nonmotile_daughter",  # scalar bool
)

TRANSPORTER_LAYOUT_FIELDS = (
    *LAYOUT_FIELDS,
    "division_cell_transporters",  # [cell, T_cell] int64
    "division_cell_transporter_mask",  # [cell, T_cell] bool
)

ROTARY_LAYOUT_FIELDS = (
    *TRANSPORTER_LAYOUT_FIELDS,
    "division_cell_rotors",  # [cell, W_cell] int64
    "division_cell_rotor_mask",  # [cell, W_cell] bool
)

CONTROL_FIELDS = (
    "division_due",  # [D] float64 (0.0 or 1.0)
    "division_mother_slot",  # [D] int64
    "division_volume_fraction",  # [D] float64
    "division_area_fraction",  # [D] float64
    "division_rotor_fraction",  # [D] float64
)

LEDGERS = ("division_material_split", "division_geometry_split")
LEDGER_DIAGNOSTICS = (
    "division_material_split_error_fmol",
    "division_geometry_split_error",
)
LEDGER_MESSAGE = "Moving-slot division conservation failed: "

UNITS = {
    "division_active_cell_mask": "1",
    "division_active_outside_mask": "1",
    "division_units_moved": "units",
    "division_event_count": "1",
}

TRANSPORTER_UNITS = {
    **UNITS,
    "division_cycle_capacity_increment_fmol_s": "fmol/s",
}

ROTARY_UNITS = {
    **TRANSPORTER_UNITS,
    "division_rotor_count_increment": "1",
}

RECORD_KINDS = {
    "division_active_cell_mask": "level",
    "division_active_outside_mask": "level",
    "division_moved_fmol": "cumulative",
    "division_ext_moved_fmol": "cumulative",
    "division_fixed_charge_increment_C": "amount",
    "division_volume_moved_pL": "cumulative",
    "division_area_moved_m2": "cumulative",
    "division_capacitance_moved_F": "cumulative",
    "division_units_moved": "cumulative",
    "division_split_work_pJ": "cumulative",
    "division_energy_magnitude_pJ": "cumulative",
    "division_event_count": "cumulative",
}

TRANSPORTER_RECORD_KINDS = {
    **RECORD_KINDS,
    "division_cycle_capacity_increment_fmol_s": "amount",
}

ROTARY_RECORD_KINDS = {
    **TRANSPORTER_RECORD_KINDS,
    "division_rotor_count_increment": "amount",
    "division_rotor_turns_offset_rad": "cumulative",
}


# ------------------------------------------------------------------ declaration & schedule types


@dataclass(frozen=True)
class MismatchCarrier:
    species: str
    weight: float


@dataclass(frozen=True)
class MovingSlotDivisionDeclaration:
    law: str
    dormant_cells: tuple  # (str, ...)
    mismatch_carriers: tuple = ()  # (MismatchCarrier, ...)
    rotor_split_mode: str = ROTOR_SPLIT_CONTINUOUS
    allow_nonmotile_daughter: bool = False
    explicit_mismatch_carriers: bool = False
    explicit_rotor_split_mode: bool = False
    explicit_allow_nonmotile_daughter: bool = False


@dataclass(frozen=True)
class DivisionEvent:
    time: float
    mother: str
    daughter: str
    volume_fraction: float
    area_fraction: float
    rotor_fraction: float
    explicit_area_fraction: bool = False
    explicit_rotor_fraction: bool = False


class DivisionEventPayload(NamedTuple):
    """Fixed-shape pure-JAX payload for one Option-2 division event (shared by Phase B1 scheduled
    events and Phase B2 LiveMotorSession online division with compile_count == 1)."""

    mother_idx: object  # int64 scalar
    daughter_idx: object  # int64 scalar
    volume_fraction: object  # float64 scalar
    area_fraction: object  # float64 scalar
    rotor_fraction: object  # float64 scalar
    do_divide: object  # bool scalar


# ------------------------------------------------------------------ parsing & serialization


def _fields_opt(value, required, name, *, optional=()):
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object")
    allowed = required | set(optional)
    missing = required - value.keys()
    unknown = value.keys() - allowed
    if missing or unknown:
        raise ConfigError(f"{name}: missing={sorted(missing)}, unknown={sorted(unknown)}")
    return value


def parse_declaration(raw, base) -> MovingSlotDivisionDeclaration:
    _fields_opt(
        raw,
        {"law", "dormant_cells"},
        f"{LAW_ID} declaration",
        optional=("mismatch_carriers", "rotor_split_mode", "allow_nonmotile_daughter"),
    )
    if raw["law"] != LAW_ID:
        raise ConfigError(f"{LAW_ID} declaration requires law {LAW_ID!r}")
    raw_dormant = raw["dormant_cells"]
    if type(raw_dormant) is not list:
        raise ConfigError(f"{LAW_ID}: dormant_cells must be a list of cell IDs")
    cell_ids = [c.id for c in base.model.cells]
    cell_set = set(cell_ids)
    dormant = []
    seen = set()
    for item in raw_dormant:
        cid = identifier(item)
        if cid not in cell_set:
            raise ConfigError(f"{LAW_ID}: dormant cell {cid!r} is not a declared cell")
        if cid in seen:
            raise ConfigError(f"{LAW_ID}: duplicate dormant cell {cid!r}")
        seen.add(cid)
        dormant.append(cid)
    if len(dormant) >= len(cell_ids):
        raise ConfigError(f"{LAW_ID}: at least one founder cell must remain initially active")

    explicit_carriers = "mismatch_carriers" in raw
    carriers = []
    if explicit_carriers:
        raw_carriers = raw["mismatch_carriers"]
        if type(raw_carriers) is not list:
            raise ConfigError(f"{LAW_ID}: mismatch_carriers must be a list")
        valence = dict(zip(base.model.species_ids, base.model.valence, strict=True))
        seen_sp = set()
        for entry in raw_carriers:
            _fields(entry, {"species", "weight"}, f"{LAW_ID} mismatch carrier")
            sp = identifier(entry["species"])
            if sp not in valence:
                raise ConfigError(f"{LAW_ID}: mismatch carrier {sp!r} is not a declared species")
            if valence[sp] == 0:
                raise ConfigError(
                    f"{LAW_ID}: mismatch carrier {sp!r} must be charged (valence != 0)"
                )
            if sp in seen_sp:
                raise ConfigError(f"{LAW_ID}: duplicate mismatch carrier {sp!r}")
            seen_sp.add(sp)
            w = _number(entry["weight"], f"{LAW_ID} mismatch carrier {sp!r} weight", positive=True)
            carriers.append(MismatchCarrier(sp, w))
        if carriers:
            w_sum = sum(c.weight for c in carriers)
            if abs(w_sum - 1.0) > 1e-12:
                raise ConfigError(
                    f"{LAW_ID}: mismatch_carriers weights must sum to 1.0 (got {w_sum!r})"
                )

    explicit_mode = "rotor_split_mode" in raw
    mode = raw.get("rotor_split_mode", ROTOR_SPLIT_CONTINUOUS)
    if type(mode) is not str or mode not in ROTOR_SPLIT_MODES:
        raise ConfigError(
            f"{LAW_ID}: rotor_split_mode must be one of {ROTOR_SPLIT_MODES}, not {mode!r}"
        )

    explicit_nonmotile = "allow_nonmotile_daughter" in raw
    allow_nonmotile = raw.get("allow_nonmotile_daughter", False)
    if type(allow_nonmotile) is not bool:
        raise ConfigError(f"{LAW_ID}: allow_nonmotile_daughter must be a bool")

    return MovingSlotDivisionDeclaration(
        law=LAW_ID,
        dormant_cells=tuple(dormant),
        mismatch_carriers=tuple(carriers),
        rotor_split_mode=mode,
        allow_nonmotile_daughter=allow_nonmotile,
        explicit_mismatch_carriers=explicit_carriers,
        explicit_rotor_split_mode=explicit_mode,
        explicit_allow_nonmotile_daughter=explicit_nonmotile,
    )


def declaration_to_dict(declaration: MovingSlotDivisionDeclaration) -> dict:
    if type(declaration) is not MovingSlotDivisionDeclaration or declaration.law != LAW_ID:
        raise ConfigError(f"Require an explicit {LAW_ID} declaration")
    out = {
        "law": declaration.law,
        "dormant_cells": list(declaration.dormant_cells),
    }
    if declaration.explicit_mismatch_carriers or declaration.mismatch_carriers:
        out["mismatch_carriers"] = [
            {"species": c.species, "weight": c.weight} for c in declaration.mismatch_carriers
        ]
    if declaration.explicit_rotor_split_mode or declaration.rotor_split_mode != ROTOR_SPLIT_CONTINUOUS:
        out["rotor_split_mode"] = declaration.rotor_split_mode
    if declaration.explicit_allow_nonmotile_daughter or declaration.allow_nonmotile_daughter:
        out["allow_nonmotile_daughter"] = declaration.allow_nonmotile_daughter
    return out


def parse_events(raw, base, declaration: MovingSlotDivisionDeclaration) -> tuple[DivisionEvent, ...]:
    if EVENTS_KEY not in raw:
        raise ConfigError(f"{LAW_ID}: experiment requires {EVENTS_KEY!r}")
    items = raw[EVENTS_KEY]
    if type(items) is not list:
        raise ConfigError(f"{LAW_ID}: {EVENTS_KEY} must be a list of division events")
    cell_set = {c.id for c in base.model.cells}
    dormant_set = set(declaration.dormant_cells)
    end_time = float(base.experiment.end_time)
    events = []
    awakened = set()
    for idx, entry in enumerate(items):
        where = f"{EVENTS_KEY}[{idx}]"
        _fields_opt(
            entry,
            {"time", "mother", "daughter", "volume_fraction"},
            where,
            optional=("area_fraction", "rotor_fraction"),
        )
        t = _number(entry["time"], f"{where}.time", positive=True)
        if not (0.0 < t < end_time):
            raise ConfigError(f"{where}.time={t!r} must satisfy 0 < time < end_time ({end_time!r})")
        mother = identifier(entry["mother"])
        daughter = identifier(entry["daughter"])
        if mother not in cell_set:
            raise ConfigError(f"{where}: mother {mother!r} is not a declared cell")
        if daughter not in dormant_set:
            raise ConfigError(
                f"{where}: daughter {daughter!r} must be listed in declaration.dormant_cells"
            )
        if mother == daughter:
            raise ConfigError(f"{where}: mother and daughter must be distinct cells")
        if daughter in awakened:
            raise ConfigError(
                f"{where}: dormant slot {daughter!r} cannot be awakened more than once"
            )
        awakened.add(daughter)
        f = _number(entry["volume_fraction"], f"{where}.volume_fraction", positive=True)
        if not (0.0 < f < 1.0):
            raise ConfigError(f"{where}.volume_fraction={f!r} must lie strictly in (0, 1)")
        explicit_a = "area_fraction" in entry
        a = _number(entry["area_fraction"], f"{where}.area_fraction", positive=True) if explicit_a else f
        if not (0.0 < a < 1.0):
            raise ConfigError(f"{where}.area_fraction={a!r} must lie strictly in (0, 1)")
        explicit_r = "rotor_fraction" in entry
        if explicit_r:
            rf = _number(entry["rotor_fraction"], f"{where}.rotor_fraction")
            if not (0.0 <= rf <= 1.0):
                raise ConfigError(f"{where}.rotor_fraction={rf!r} must lie in [0, 1]")
            if (
                declaration.rotor_split_mode == ROTOR_SPLIT_CONTINUOUS
                or not declaration.allow_nonmotile_daughter
            ) and not (0.0 < rf < 1.0):
                raise ConfigError(
                    f"{where}.rotor_fraction={rf!r} must lie strictly in (0, 1) unless "
                    "rotor_split_mode='integer' and allow_nonmotile_daughter=True"
                )
        else:
            rf = a
        if a != f and not declaration.mismatch_carriers:
            raise ConfigError(
                f"{where}: asymmetric division (area_fraction={a!r} != volume_fraction={f!r}) "
                "requires non-empty declaration.mismatch_carriers"
            )
        events.append(
            DivisionEvent(
                time=t,
                mother=mother,
                daughter=daughter,
                volume_fraction=f,
                area_fraction=a,
                rotor_fraction=rf,
                explicit_area_fraction=explicit_a,
                explicit_rotor_fraction=explicit_r,
            )
        )
    # Sort deterministically by (time, dormant slot order) and verify causality: a dormant slot
    # cannot divide as a mother before (or at the exact same instant as) it is awakened, and no
    # mother may divide twice at the exact same instant.
    dormant_order = {cid: i for i, cid in enumerate(declaration.dormant_cells)}
    events.sort(key=lambda e: (e.time, dormant_order[e.daughter]))
    live = set(cell_set) - dormant_set
    by_time = {}
    for ev in events:
        by_time.setdefault(ev.time, []).append(ev)
    for t, batch in sorted(by_time.items()):
        mothers_here = set()
        for ev in batch:
            if ev.mother not in live:
                raise ConfigError(
                    f"{LAW_ID}: event at t={t!r} has mother {ev.mother!r} which is not yet active"
                )
            if ev.mother in mothers_here:
                raise ConfigError(
                    f"{LAW_ID}: mother {ev.mother!r} cannot divide more than once at t={t!r}"
                )
            mothers_here.add(ev.mother)
        for ev in batch:
            live.add(ev.daughter)
    return tuple(events)


def events_to_dict(schedule: tuple[DivisionEvent, ...]) -> dict:
    out = []
    for ev in schedule:
        if type(ev) is not DivisionEvent:
            raise ConfigError(f"Require explicit {LAW_ID} DivisionEvent entries")
        item = {
            "time": ev.time,
            "mother": ev.mother,
            "daughter": ev.daughter,
            "volume_fraction": ev.volume_fraction,
        }
        if ev.explicit_area_fraction or ev.area_fraction != ev.volume_fraction:
            item["area_fraction"] = ev.area_fraction
        if ev.explicit_rotor_fraction or ev.rotor_fraction != ev.area_fraction:
            item["rotor_fraction"] = ev.rotor_fraction
        out.append(item)
    return {EVENTS_KEY: out}


# ------------------------------------------------------------------ model & topology inspection


def _find_declaration(model) -> MovingSlotDivisionDeclaration | None:
    for entry in getattr(model, "operators", ()):
        if getattr(entry, "law", None) == LAW_ID:
            return entry
    return None


def _find_continuum_declaration(spec):
    for entry in getattr(spec.model, "operators", ()):
        if getattr(entry, "law", None) == CONTINUUM_LAW_ID:
            return entry
    return None


def _exclusive_cell_outside_map(spec) -> dict[str, str]:
    """Return {cell_id: outside_id} for cells attached exclusively to a non-reservoir finite
    outside node that touches no other cell (typical 1-to-1 cell<->continuum port layout)."""
    m = spec.model
    reservoirs = {ex.id for ex in m.extracellular if getattr(ex, "reservoir", False)}
    out_cells: dict[str, set[str]] = {}
    cell_outs: dict[str, set[str]] = {c.id: set() for c in m.cells}
    for patch in m.membranes:
        out_cells.setdefault(patch.outside, set()).add(patch.inside)
        cell_outs.setdefault(patch.inside, set()).add(patch.outside)
    result = {}
    for cid, outs in cell_outs.items():
        finite_excl = [
            oid for oid in outs if oid not in reservoirs and out_cells.get(oid) == {cid}
        ]
        if len(finite_excl) == 1 and len(outs) == 1:
            result[cid] = finite_excl[0]
    return result


def initial_dormant_outside_nodes(spec) -> frozenset[str]:
    """Return the set of exclusive finite outside node IDs initially closed because their sole
    attached cell is declared in moving_slot_division@1.dormant_cells."""
    decl = _find_declaration(spec.model)
    if decl is None or not decl.dormant_cells:
        return frozenset()
    excl = _exclusive_cell_outside_map(spec)
    return frozenset(excl[cid] for cid in decl.dormant_cells if cid in excl)


def _transporter_declaration(model):
    for raw_id, decl in getattr(model, "kinds", ()):
        if kind_registry.qualified(raw_id) == TRANSPORTER_KIND_ID:
            return decl
    return None


def _uses_transporter_axis(model) -> tuple[bool, bool]:
    """Return (has_cycle_population, has_rotors) statically from spec.model.kinds."""
    from cells.kinds import transporter

    decl = _transporter_declaration(model)
    if decl is None:
        return False, False
    if isinstance(decl, transporter.RotorDeclaration):
        return True, bool(decl.rotors)
    if isinstance(decl, transporter.PopulationAxis):
        return True, False
    return False, False


def _stage_read_species(spec) -> set[str]:
    registry = kind_registry.active()
    held = set()
    for kind_id, decl in getattr(spec.model, "kinds", ()):
        kind = registry.lookup(kind_id)
        if kind.stage_read is not None and kind.stage_rows is not None:
            for row in kind.stage_rows(decl):
                if isinstance(row, (tuple, list)) and len(row) >= 1:
                    held.add(row[0])
    return held


def _find_operator_entry(spec, law_id: str):
    """Return (declaration, schedule_data) for operator `law_id`, or (None, None)."""
    ops = getattr(spec.model, "operators", ())
    scheds = getattr(spec.experiment, "operators", ())
    for idx, decl in enumerate(ops):
        if getattr(decl, "law", None) == law_id:
            sched = (
                scheds[idx].data
                if idx < len(scheds) and getattr(scheds[idx], "law", None) == law_id
                else None
            )
            return decl, sched
    return None, None


def _buffer_members_by_node(spec) -> dict[str, tuple[str, ...]]:
    """Return {node_id: sorted buffer row names} for cells and extracellular nodes."""
    from cells.kinds import proton_buffer

    out = {c.id: () for c in spec.model.cells}
    for ex in spec.model.extracellular:
        out[ex.id] = ()
    for kind_id, decl in getattr(spec.model, "kinds", ()):
        if kind_registry.qualified(kind_id) != proton_buffer.KIND_ID:
            continue
        if isinstance(decl, proton_buffer.GeneralDeclaration):
            by_node = {node: tuple(sorted(rows)) for node, rows in decl.binders}
        else:
            by_node = {node: tuple(sorted(rows)) for node, rows in decl.buffers}
        for nid in out:
            out[nid] = by_node.get(nid, ())
    return out


def _buffer_members_by_cell(spec) -> dict[str, tuple[str, ...]]:
    """Return {cell_id: sorted buffer row names} for proton_buffer / rapid_binding homology checks."""
    by_node = _buffer_members_by_node(spec)
    return {c.id: by_node[c.id] for c in spec.model.cells}


# ------------------------------------------------------------------ template homology & correspondence


def _float_norm(value) -> float:
    return float(value) + 0.0


def _canonical_sort_value(val):
    """Total-order sort key for nested static template structures (safe across None/bool/num/str)."""
    if val is None:
        return (0,)
    if isinstance(val, bool):
        return (1, int(val))
    if isinstance(val, (int, float)):
        return (2, _float_norm(val))
    if isinstance(val, str):
        return (3, val)
    if isinstance(val, (tuple, list)):
        return (4, tuple(_canonical_sort_value(v) for v in val))
    if isinstance(val, dict):
        return (5, tuple((k, _canonical_sort_value(v)) for k, v in sorted(val.items())))
    return (6, repr(val))


def _diff_template_dicts(d1: dict, d2: dict, prefix: str = "") -> list[str]:
    """Return human-readable field mismatches between two static template dicts."""
    diffs = []
    for key in sorted(set(d1) | set(d2)):
        path = f"{prefix}.{key}" if prefix else key
        v1 = d1.get(key)
        v2 = d2.get(key)
        if v1 == v2:
            continue
        if isinstance(v1, dict) and isinstance(v2, dict):
            diffs.extend(_diff_template_dicts(v1, v2, path))
        elif (
            key == "parameters"
            and isinstance(v1, tuple)
            and isinstance(v2, tuple)
            and all(isinstance(item, tuple) and len(item) == 2 for item in v1)
            and all(isinstance(item, tuple) and len(item) == 2 for item in v2)
        ):
            sub = _diff_template_dicts(dict(v1), dict(v2), path)
            diffs.extend(sub if sub else [f"{path} ({v1!r} vs {v2!r})"])
        else:
            diffs.append(f"{path} ({v1!r} vs {v2!r})")
    return diffs


def _pump_static_fields(pump):
    if pump is None:
        return None
    met = pump.metabolism
    return dict(
        law=pump.law,
        roles=tuple(pump.roles),
        stoichiometry=tuple(int(v) for v in pump.stoichiometry),
        capacity_fmol_per_s=_float_norm(pump.capacity_fmol_per_s),
        km_na_mM=_float_norm(pump.km_na_mM),
        km_k_mM=_float_norm(pump.km_k_mM),
        km_atp_mM=_float_norm(pump.km_atp_mM),
        metabolism=dict(
            kind=met.kind,
            atp_mM=_float_norm(met.atp_mM),
            adp_mM=_float_norm(met.adp_mM),
            pi_mM=_float_norm(met.pi_mM),
            delta_g0_J_per_mol=_float_norm(met.delta_g0_J_per_mol),
        ),
    )


def _calcium_pump_static_fields(cpump):
    if cpump is None:
        return None
    met = cpump.metabolism
    return dict(
        law=cpump.law,
        role=cpump.role,
        capacity_fmol_per_s=_float_norm(cpump.capacity_fmol_per_s),
        km_ca_mM=_float_norm(cpump.km_ca_mM),
        km_atp_mM=_float_norm(cpump.km_atp_mM),
        metabolism=dict(
            kind=met.kind,
            atp_mM=_float_norm(met.atp_mM),
            adp_mM=_float_norm(met.adp_mM),
            pi_mM=_float_norm(met.pi_mM),
            delta_g0_J_per_mol=_float_norm(met.delta_g0_J_per_mol),
        ),
    )


def _block_static_fields(block):
    if block is None:
        return None
    return dict(
        law=block.law,
        blocker_id=block.blocker_id,
        valence=int(block.valence),
        side=block.side,
        concentration_mM=_float_norm(block.concentration_mM),
        modes=tuple(
            (
                _float_norm(mode.weight),
                _float_norm(mode.k0_mM),
                None if mode.electrical_distance is None else _float_norm(mode.electrical_distance),
                None if mode.effective_valence is None else _float_norm(mode.effective_valence),
            )
            for mode in block.modes
        ),
    )


def _vshift_static_fields(vshift):
    if vshift is None:
        return None
    return canonical_json(vshift.to_dict())


def _channel_static_fields(ch, ch_idx: int, spec, mem_pop_by_ch: dict, growth_dens_by_ch: dict) -> dict:
    mem_pop = mem_pop_by_ch.get(ch.id)
    ch_scheds = getattr(spec.experiment, "channels", ())
    init_avail = (
        _float_norm(ch_scheds[ch_idx][0].availability)
        if ch_idx < len(ch_scheds) and ch_scheds[ch_idx]
        else 1.0
    )
    return dict(
        kinetic_law=ch.kinetic_law,
        permeant_ions=tuple(
            (ion.species_id, _float_norm(ion.relative_permeability)) for ion in ch.permeant_ions
        ),
        max_permeability_m_per_s=_float_norm(ch.max_permeability_m_per_s),
        factors=tuple(getattr(ch, "factors", ())),
        block=_block_static_fields(getattr(ch, "block", None)),
        voltage_shift=_vshift_static_fields(getattr(ch, "voltage_shift", None)),
        functional_unit=None if mem_pop is None else mem_pop.functional_unit,
        catalogue=None if mem_pop is None else mem_pop.catalogue,
        reference_density_per_m2=(
            None if mem_pop is None else _float_norm(mem_pop.reference_density_per_m2)
        ),
        growth_density_per_m2=_float_norm(growth_dens_by_ch.get(ch.id, 0.0)),
        initial_availability=init_avail,
    )


def _transporter_own_fields(pop, t_series: dict, transporter_mod) -> dict:
    avail_key = transporter_mod.series_name(pop.id)
    init_avail = _float_norm(t_series[avail_key][0][1]) if avail_key in t_series else 1.0
    norm_params = tuple(
        (
            name,
            _float_norm(val)
            if isinstance(val, (int, float)) and not isinstance(val, bool)
            else val,
        )
        for name, val in pop.parameters
    )
    return dict(
        law=pop.law,
        orientation_N=pop.n_end,
        roles=tuple(pop.roles),
        parameters=norm_params,
        held_rows=tuple(sorted(pop.held_rows)),
        proton_readout=pop.proton_readout,
        charged_roles=tuple(pop.charged_roles),
        current_readout=bool(pop.current_readout),
        one_way=bool(pop.one_way),
        initial_availability=init_avail,
    )


def _t0_series_value(t_series: dict, key: str, default: float) -> float:
    pts = t_series.get(key)
    if pts and float(pts[0][0]) == 0.0:
        return _float_norm(pts[0][1])
    return _float_norm(default)


def _rotor_own_fields(rot, coupling_size_of: dict) -> dict:
    """Immutable static rotor template fields (excluding live/dynamic t=0 rotor_controls so
    founder-side LiveMotorSession overrides at t=0 do not break template correspondence)."""
    return dict(
        drag_per=rot.drag_per,
        drag_value=_float_norm(rot.drag_value),
        gamma=_float_norm(rot.gamma),
        external_source=rot.external_source,
        turned=bool(rot.turned),
        coupled_group_size=int(coupling_size_of.get(rot.id, 0)),
    )


def _patch_static_fields(
    patch,
    pi: int,
    spec,
    excl_out: dict[str, str],
    reservoirs: set[str],
    growth_patch,
    ch_items: list[tuple[int, str, dict]],
    pop_items: list[tuple[int, str, dict]],
    rot_items: list[tuple[int, str, dict]],
) -> dict:
    """Canonical static template signature for a membrane patch, independent of declaration order."""
    m = spec.model
    exp_mems = getattr(spec.experiment, "membranes", ())
    exp_pumps = getattr(spec.experiment, "pumps", ())
    exp_cpumps = getattr(spec.experiment, "calcium_pumps", ())

    pump = getattr(patch, "pump", None)
    cpump = getattr(patch, "calcium_pump", None)
    init_avail = (
        _float_norm(exp_mems[pi][0].availability)
        if pi < len(exp_mems) and exp_mems[pi]
        else 1.0
    )
    pump_init_avail = (
        _float_norm(exp_pumps[pi][0].availability)
        if pump is not None and pi < len(exp_pumps) and exp_pumps[pi]
        else None
    )
    cpump_init_avail = (
        _float_norm(exp_cpumps[pi][0].availability)
        if cpump is not None and pi < len(exp_cpumps) and exp_cpumps[pi]
        else None
    )
    if patch.inside in excl_out:
        outside_sig = ("exclusive_finite",)
    elif patch.outside in reservoirs:
        outside_sig = ("reservoir", patch.outside)
    else:
        outside_sig = ("outside", patch.outside)

    gp_sig = (
        None
        if growth_patch is None
        else dict(
            specific_capacitance_F_per_m2=_float_norm(growth_patch.specific_capacitance_F_per_m2),
            area_fraction=_float_norm(growth_patch.area_fraction),
        )
    )
    return dict(
        membrane_type=f"{type(patch).__module__}.{type(patch).__qualname__}",
        law=getattr(patch, "law", None),
        outside=outside_sig,
        permeability_m_per_s=tuple(
            (s_id, _float_norm(perm))
            for s_id, perm in zip(m.species_ids, patch.permeability_m_per_s, strict=True)
        ),
        pump=_pump_static_fields(pump),
        calcium_pump=_calcium_pump_static_fields(cpump),
        initial_availability=init_avail,
        pump_initial_availability=pump_init_avail,
        calcium_pump_initial_availability=cpump_init_avail,
        growth_patch=gp_sig,
        channels=tuple(
            it[2] for it in sorted(ch_items, key=lambda it: _canonical_sort_value(it[2]))
        ),
        transporters=tuple(
            it[2] for it in sorted(pop_items, key=lambda it: _canonical_sort_value(it[2]))
        ),
        rotors=tuple(
            it[2] for it in sorted(rot_items, key=lambda it: _canonical_sort_value(it[2]))
        ),
    )


def _reaction_static_fields(rxn) -> dict:
    return dict(
        law=rxn.law,
        kind=rxn.kind,
        reactants=tuple(sorted((sp, int(cnt)) for sp, cnt in rxn.reactants)),
        products=tuple(sorted((sp, int(cnt)) for sp, cnt in rxn.products)),
        rate_constant=_float_norm(rxn.rate_constant),
        saturation_mM=None if rxn.saturation_mM is None else _float_norm(rxn.saturation_mM),
        catalyst=rxn.catalyst,
        factors=tuple(
            sorted(
                (
                    fac.law,
                    fac.species,
                    _float_norm(fac.half_saturation_mM),
                    _float_norm(fac.hill_coefficient),
                    _float_norm(getattr(fac, "basal_fraction", 0.0)),
                )
                for fac in rxn.factors
            )
        ),
        saturation_map=tuple(
            sorted((sp, _float_norm(km)) for sp, km in getattr(rxn, "saturation_map", ()))
        ),
        denominator=getattr(rxn, "denominator", None),
        affinity_share=int(getattr(rxn, "affinity_share", 1)),
    )


def _match_patch_entities(
    kind_label: str,
    pm_id: str,
    pd_id: str,
    m_items: list[tuple[int, str, dict]],
    d_items: list[tuple[int, str, dict]],
    *,
    container_label: str = "patch",
) -> list[tuple[tuple[int, str, dict], tuple[int, str, dict]]]:
    """Validate and pair homologous entities on paired containers (pm_id, pd_id) purely by static
    template signature, independent of global declaration order.

    Fails closed with ConfigError on count mismatch, indistinguishable duplicate entities on the
    same container, or any static template mismatch (naming the exact mismatched property/slot).
    """
    plural = "patches" if container_label == "patch" else f"{container_label}s"
    if len(m_items) != len(d_items):
        raise ConfigError(
            f"{LAW_ID}: homologous {plural} {pm_id!r} ({len(m_items)}) and {pd_id!r} "
            f"({len(d_items)}) have different {kind_label} counts"
        )
    if not m_items:
        return []

    m_by_sig: dict[tuple, tuple[int, str, dict]] = {}
    for item in m_items:
        key = _canonical_sort_value(item[2])
        if key in m_by_sig:
            raise ConfigError(
                f"{LAW_ID}: ambiguous {kind_label} correspondence on {container_label} {pm_id!r}: "
                f"{m_by_sig[key][1]!r} and {item[1]!r} share identical static templates and "
                "cannot be paired unambiguously independent of declaration order"
            )
        m_by_sig[key] = item

    d_by_sig: dict[tuple, tuple[int, str, dict]] = {}
    for item in d_items:
        key = _canonical_sort_value(item[2])
        if key in d_by_sig:
            raise ConfigError(
                f"{LAW_ID}: ambiguous {kind_label} correspondence on {container_label} {pd_id!r}: "
                f"{d_by_sig[key][1]!r} and {item[1]!r} share identical static templates and "
                "cannot be paired unambiguously independent of declaration order"
            )
        d_by_sig[key] = item

    if m_by_sig.keys() != d_by_sig.keys():
        unmatched_m = [m_by_sig[k] for k in sorted(m_by_sig.keys() - d_by_sig.keys())]
        unmatched_d = [d_by_sig[k] for k in sorted(d_by_sig.keys() - m_by_sig.keys())]
        if len(unmatched_m) == 1 and len(unmatched_d) == 1:
            m_it, d_it = unmatched_m[0], unmatched_d[0]
            diffs = _diff_template_dicts(m_it[2], d_it[2])
            detail = "; ".join(diffs) if diffs else "template mismatch"
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant {kind_label} template between {m_it[1]!r} "
                f"({container_label} {pm_id!r}) and {d_it[1]!r} ({container_label} {pd_id!r}): "
                f"{detail}"
            )
        m_names = [it[1] for it in unmatched_m]
        d_names = [it[1] for it in unmatched_d]
        sample = _diff_template_dicts(unmatched_m[0][2], unmatched_d[0][2])
        detail = (
            f" (e.g. {unmatched_m[0][1]!r} vs {unmatched_d[0][1]!r}: {'; '.join(sample)})"
            if sample
            else ""
        )
        raise ConfigError(
            f"{LAW_ID}: incompatible dormant {kind_label} templates on homologous {plural} "
            f"{pm_id!r} ({m_names}) and {pd_id!r} ({d_names}){detail}"
        )

    return [(m_by_sig[k], d_by_sig[k]) for k in sorted(m_by_sig)]


def _resolve_and_validate_correspondence(
    spec,
    declaration: MovingSlotDivisionDeclaration,
    schedule: tuple[DivisionEvent, ...] | None = None,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Validate full static-template homology across dividing (mother, daughter) pairs and build
    declaration-order-independent per-cell index tables:
    (patches_by_cell, ch_by_cell, t_by_cell, w_by_cell)."""
    from cells.kinds import transporter
    from cells.operators import species_reactions

    m, x = spec.model, spec.execution
    n = x.capacity
    cells = [c.id for c in m.cells]
    cells_by_id = {c.id: c for c in m.cells}
    dormant_set = set(declaration.dormant_cells)
    excl_out = _exclusive_cell_outside_map(spec)
    reservoirs = {ex.id for ex in m.extracellular if getattr(ex, "reservoir", False)}

    t_decl = _transporter_declaration(m)
    if t_decl is not None and not isinstance(t_decl, transporter.PopulationAxis):
        raise ConfigError(
            f"{LAW_ID}: version-1 per-patch {TRANSPORTER_KIND_ID} layout is refused; declare "
            "transporters in population-axis/general form so cycle_capacity_fmol_s splits conservatively"
        )

    # Operator declarations & schedules relevant to per-slot static templates.
    mem_state_decl, _ = _find_operator_entry(spec, membrane_state.LAW_ID)
    mem_pop_by_ch = (
        {pop.channel_id: pop for pop in mem_state_decl.populations}
        if mem_state_decl is not None
        else {}
    )
    growth_decl, _ = _find_operator_entry(spec, cell_growth.LAW_ID)
    growth_by_cell = (
        {gc.cell_id: gc for gc in growth_decl.cells} if growth_decl is not None else {}
    )
    growth_patch_by_id = (
        {gp.membrane_id: gp for gc in growth_decl.cells for gp in gc.patches}
        if growth_decl is not None
        else {}
    )
    growth_dens_by_ch: dict[str, float] = {}
    if growth_decl is not None:
        for gc in growth_decl.cells:
            for gp in gc.patches:
                for ch_id, rho in gp.densities:
                    growth_dens_by_ch[ch_id] = float(rho)
    field_decl = _find_continuum_declaration(spec)
    port_by_outside = (
        {pt.outside_node: pt for pt in field_decl.ports} if field_decl is not None else {}
    )
    rxn_decl, rxn_sched = _find_operator_entry(spec, species_reactions.LAW_ID)
    buf_by_node = _buffer_members_by_node(spec)

    # Transporter/rotor schedule series (t=0 defaults) and coupling metadata.
    t_sched = dict(getattr(spec.experiment, "kinds", ())).get(TRANSPORTER_KIND_ID)
    t_series = dict(t_sched.series) if t_sched is not None else {}
    pops = tuple(t_decl) if isinstance(t_decl, transporter.PopulationAxis) else ()
    rotors = t_decl.rotors if isinstance(t_decl, transporter.RotorDeclaration) else ()
    couplings = (
        getattr(t_decl, "couplings", ())
        if isinstance(t_decl, transporter.RotorDeclaration)
        else ()
    )

    patch_cell = {p.id: p.inside for p in m.membranes}
    patch_index = {p.id: pi for pi, p in enumerate(m.membranes)}
    rot_cell = {r.id: patch_cell.get(r.host) for r in rotors}
    coupling_size_of: dict[str, int] = {}
    couplings_by_cell: dict[str, list] = {c.id: [] for c in m.cells}
    for grp in couplings:
        cells_in_grp = {rot_cell.get(rid) for rid in grp.rotors}
        if len(cells_in_grp) > 1:
            raise ConfigError(
                f"{LAW_ID}: rotor coupling group spans multiple cells "
                f"{sorted(c for c in cells_in_grp if c is not None)}; each cell slot "
                "requires its own disjoint coupling block"
            )
        for rid in grp.rotors:
            coupling_size_of[rid] = len(grp.rotors)
        owner = next(iter(cells_in_grp), None)
        if owner in couplings_by_cell:
            couplings_by_cell[owner].append(grp)

    # Index channels, transporters, and rotors by patch using immutable static templates.
    ch_items_by_patch: dict[str, list[tuple[int, str, dict]]] = {p.id: [] for p in m.membranes}
    for ci, ch in enumerate(m.channels):
        ch_items_by_patch[ch.membrane_id].append(
            (ci, ch.id, _channel_static_fields(ch, ci, spec, mem_pop_by_ch, growth_dens_by_ch))
        )

    pop_own_by_id = {
        pop.id: _transporter_own_fields(pop, t_series, transporter) for pop in pops
    }
    rot_own_by_id = {
        rot.id: _rotor_own_fields(rot, coupling_size_of) for rot in rotors
    }
    rot_by_pop_id = {rot.turned_by: rot for rot in rotors if rot.turned_by is not None}
    rot_by_id = {rot.id: rot for rot in rotors}

    pop_items_by_patch: dict[str, list[tuple[int, str, dict]]] = {p.id: [] for p in m.membranes}
    for ti, pop in enumerate(pops):
        if pop.host in pop_items_by_patch:
            linked_rot = rot_by_pop_id.get(pop.id)
            full_pop = dict(pop_own_by_id[pop.id])
            full_pop["turned_rotor"] = None if linked_rot is None else rot_own_by_id[linked_rot.id]
            pop_items_by_patch[pop.host].append((ti, pop.id, full_pop))

    rot_items_by_patch: dict[str, list[tuple[int, str, dict]]] = {p.id: [] for p in m.membranes}
    for wi, rot in enumerate(rotors):
        if rot.host in rot_items_by_patch:
            full_rot = dict(rot_own_by_id[rot.id])
            full_rot["turning_population"] = (
                None if rot.turned_by is None else pop_own_by_id[rot.turned_by]
            )
            rot_items_by_patch[rot.host].append((wi, rot.id, full_rot))

    # Build canonical static template signatures per patch, grouped by owning cell.
    patch_items_by_cell: dict[str, list[tuple[int, str, dict]]] = {c.id: [] for c in m.cells}
    for pi, patch in enumerate(m.membranes):
        patch_sig = _patch_static_fields(
            patch,
            pi,
            spec,
            excl_out,
            reservoirs,
            growth_patch_by_id.get(patch.id),
            ch_items_by_patch[patch.id],
            pop_items_by_patch[patch.id],
            rot_items_by_patch[patch.id],
        )
        patch_items_by_cell[patch.inside].append((pi, patch.id, patch_sig))

    # Build (mother, daughter) pairs to validate. Every scheduled division pair AND every
    # unscheduled dormant slot (against all founders, regardless of founder count) is validated.
    founders = [c.id for c in m.cells if c.id not in dormant_set]
    pairs_to_check: list[tuple[str, str]] = []
    if schedule:
        pairs_to_check.extend((ev.mother, ev.daughter) for ev in schedule)
        scheduled_daughters = {ev.daughter for ev in schedule}
    else:
        scheduled_daughters = set()
    if founders and declaration.dormant_cells:
        for d_cid in declaration.dormant_cells:
            if d_cid not in scheduled_daughters:
                for f_cid in founders:
                    pairs_to_check.append((f_cid, d_cid))

    # Precompute reaction static signatures per node when cells.operator.local_species_reactions@1 is declared.
    rxn_sigs_by_node: dict[tuple[str, str], list[tuple]] = {}
    if rxn_decl is not None:
        rxn_by_id = {r.id: r for r in rxn_decl.reactions}
        sched_map = (
            {(rc.reaction_id, rc.site): rc.changes for rc in rxn_sched}
            if rxn_sched is not None
            else {}
        )
        for rt in rxn_decl.routes:
            rxn = rxn_by_id[rt.reaction]
            changes = sched_map.get((rt.reaction, rt.node)) or sched_map.get((rt.reaction, None))
            init_mult = _float_norm(changes[0][1]) if changes else 1.0
            entry_sig = _canonical_sort_value(
                dict(reaction=_reaction_static_fields(rxn), initial_multiplier=init_mult)
            )
            rxn_sigs_by_node.setdefault((rt.kind, rt.node), []).append(entry_sig)
        for key in rxn_sigs_by_node:
            rxn_sigs_by_node[key].sort()

    exp_mems = getattr(spec.experiment, "membranes", ())
    exp_pumps = getattr(spec.experiment, "pumps", ())
    exp_cpumps = getattr(spec.experiment, "calcium_pumps", ())

    def _validate_rod_cell_initial_geometry(cid_chk: str, g_chk) -> None:
        r_chk = float(g_chk.radius_m)
        v_chk_pL = float(cells_by_id[cid_chk].volume_pL)
        if not _rod_volume_ok(v_chk_pL, r_chk):
            v_min_pL = _rod_min_volume_pL(r_chk)
            raise ConfigError(
                f"{LAW_ID}: rod cell {cid_chk!r} declared volume_pL={v_chk_pL:.6g} pL is "
                f"smaller than the fixed-radius sphere minimum (4/3)*pi*R^3 = "
                f"{v_min_pL:.6g} pL for radius_m={r_chk!r} m (L < 2*R = {2.0 * r_chk!r} m)"
            )
        v_chk_m3 = 1e-15 * v_chk_pL
        exp_len = v_chk_m3 / (math.pi * r_chk * r_chk) + (2.0 / 3.0) * r_chk
        if not math.isclose(
            float(g_chk.initial_length_m), exp_len, rel_tol=1e-9, abs_tol=0.0
        ):
            raise ConfigError(
                f"{LAW_ID}: rod cell {cid_chk!r} initial_length_m="
                f"{g_chk.initial_length_m!r} m is inconsistent with its declared "
                f"volume_pL={v_chk_pL!r} and radius_m={r_chk!r} m "
                f"(expected {exp_len!r} m)"
            )

    def _validate_patch_pair(pm, pd, m_excl, gm_patches: dict, gd_patches: dict):
        if m_excl is None and (pm.outside != pd.outside or pm.outside not in reservoirs):
            raise ConfigError(
                f"{LAW_ID}: non-exclusive mother/daughter patches ({pm.id!r}, {pd.id!r}) "
                "must share the same reservoir bath"
            )
        pi_m, pi_d = patch_index[pm.id], patch_index[pd.id]
        if type(pm) is not type(pd) or getattr(pm, "law", None) != getattr(pd, "law", None):
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant membrane law between {pm.id!r} and {pd.id!r}"
            )
        for s_id, perm_m, perm_d in zip(
            m.species_ids, pm.permeability_m_per_s, pd.permeability_m_per_s, strict=True
        ):
            if _float_norm(perm_m) != _float_norm(perm_d):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant membrane permeability_m_per_s[{s_id!r}] "
                    f"between {pm.id!r} ({perm_m!r}) and {pd.id!r} ({perm_d!r})"
                )
        cm_m = float(pm.capacitance_F) / float(pm.area_m2)
        cm_d = float(pd.capacitance_F) / float(pd.area_m2)
        if not math.isclose(cm_m, cm_d, rel_tol=1e-12, abs_tol=0.0):
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant membrane specific_capacitance (C/A) "
                f"between {pm.id!r} ({cm_m!r} F/m^2) and {pd.id!r} ({cm_d!r} F/m^2)"
            )
        pump_m = _pump_static_fields(getattr(pm, "pump", None))
        pump_d = _pump_static_fields(getattr(pd, "pump", None))
        if pump_m != pump_d:
            detail = (
                "; ".join(_diff_template_dicts(pump_m, pump_d, "pump"))
                if isinstance(pump_m, dict) and isinstance(pump_d, dict)
                else f"pump ({pump_m is not None} vs {pump_d is not None})"
            )
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant membrane pump template between "
                f"{pm.id!r} and {pd.id!r}: {detail}"
            )
        cpump_m = _calcium_pump_static_fields(getattr(pm, "calcium_pump", None))
        cpump_d = _calcium_pump_static_fields(getattr(pd, "calcium_pump", None))
        if cpump_m != cpump_d:
            detail = (
                "; ".join(_diff_template_dicts(cpump_m, cpump_d, "calcium_pump"))
                if isinstance(cpump_m, dict) and isinstance(cpump_d, dict)
                else f"calcium_pump ({cpump_m is not None} vs {cpump_d is not None})"
            )
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant membrane calcium_pump template between "
                f"{pm.id!r} and {pd.id!r}: {detail}"
            )
        if pi_m < len(exp_mems) and pi_d < len(exp_mems) and exp_mems[pi_m] and exp_mems[pi_d]:
            av_m = _float_norm(exp_mems[pi_m][0].availability)
            av_d = _float_norm(exp_mems[pi_d][0].availability)
            if av_m != av_d:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant membrane initial availability between "
                    f"{pm.id!r} ({av_m!r}) and {pd.id!r} ({av_d!r})"
                )
        if (
            pump_m is not None
            and pi_m < len(exp_pumps)
            and pi_d < len(exp_pumps)
            and exp_pumps[pi_m]
            and exp_pumps[pi_d]
        ):
            pav_m = _float_norm(exp_pumps[pi_m][0].availability)
            pav_d = _float_norm(exp_pumps[pi_d][0].availability)
            if pav_m != pav_d:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant pump initial availability between "
                    f"{pm.id!r} ({pav_m!r}) and {pd.id!r} ({pav_d!r})"
                )
        if (
            cpump_m is not None
            and pi_m < len(exp_cpumps)
            and pi_d < len(exp_cpumps)
            and exp_cpumps[pi_m]
            and exp_cpumps[pi_d]
        ):
            cpav_m = _float_norm(exp_cpumps[pi_m][0].availability)
            cpav_d = _float_norm(exp_cpumps[pi_d][0].availability)
            if cpav_m != cpav_d:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant calcium_pump initial availability between "
                    f"{pm.id!r} ({cpav_m!r}) and {pd.id!r} ({cpav_d!r})"
                )

        # Growth patch template compatibility on paired (pm, pd).
        gpm = gm_patches.get(pm.id)
        gpd = gd_patches.get(pd.id)
        if (gpm is None) != (gpd is None):
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant cell_growth patch presence between "
                f"{pm.id!r} and {pd.id!r}"
            )
        if gpm is not None and gpd is not None:
            if not math.isclose(
                float(gpm.specific_capacitance_F_per_m2),
                float(gpd.specific_capacitance_F_per_m2),
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant cell_growth specific_capacitance_F_per_m2 "
                    f"between {pm.id!r} ({gpm.specific_capacitance_F_per_m2!r}) and "
                    f"{pd.id!r} ({gpd.specific_capacitance_F_per_m2!r})"
                )
            if not math.isclose(
                float(gpm.area_fraction),
                float(gpd.area_fraction),
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant cell_growth area_fraction between "
                    f"{pm.id!r} ({gpm.area_fraction!r}) and {pd.id!r} ({gpd.area_fraction!r})"
                )

        # Match channels, transporters, and rotors on paired (pm, pd) by static signature.
        _match_patch_entities(
            "channel", pm.id, pd.id, ch_items_by_patch[pm.id], ch_items_by_patch[pd.id]
        )
        paired_pops = _match_patch_entities(
            "transporter", pm.id, pd.id, pop_items_by_patch[pm.id], pop_items_by_patch[pd.id]
        )
        paired_rots = _match_patch_entities(
            "rotor", pm.id, pd.id, rot_items_by_patch[pm.id], rot_items_by_patch[pd.id]
        )
        return paired_pops, paired_rots

    checked_rod_cells: set[str] = set()
    for mother_id, daughter_id in pairs_to_check:
        pm_items = patch_items_by_cell[mother_id]
        pd_items = patch_items_by_cell[daughter_id]
        if len(pm_items) != len(pd_items) or not pm_items:
            raise ConfigError(
                f"{LAW_ID}: mother {mother_id!r} ({len(pm_items)} patches) and daughter "
                f"{daughter_id!r} ({len(pd_items)} patches) must have equal non-zero patch counts"
            )
        if buf_by_node[mother_id] != buf_by_node[daughter_id]:
            raise ConfigError(
                f"{LAW_ID}: mother {mother_id!r} buffers {buf_by_node[mother_id]} differ from "
                f"daughter {daughter_id!r} buffers {buf_by_node[daughter_id]}"
            )

        # Exterior topology, outside buffers, and continuum port template check.
        m_excl, d_excl = excl_out.get(mother_id), excl_out.get(daughter_id)
        if (m_excl is None) != (d_excl is None):
            raise ConfigError(
                f"{LAW_ID}: mother {mother_id!r} and daughter {daughter_id!r} have mismatched "
                "exterior node topology"
            )
        if m_excl is not None:
            if buf_by_node[m_excl] != buf_by_node[d_excl]:
                raise ConfigError(
                    f"{LAW_ID}: mother outside node {m_excl!r} buffers {buf_by_node[m_excl]} "
                    f"differ from daughter outside node {d_excl!r} buffers {buf_by_node[d_excl]}"
                )
            if field_decl is not None:
                pt_m, pt_d = port_by_outside.get(m_excl), port_by_outside.get(d_excl)
                if (pt_m is None) != (pt_d is None):
                    raise ConfigError(
                        f"{LAW_ID}: continuum port presence mismatch between {m_excl!r} and {d_excl!r}"
                    )
                if pt_m is not None and pt_d is not None:
                    if pt_m.footprint != pt_d.footprint:
                        raise ConfigError(
                            f"{LAW_ID}: incompatible dormant continuum port footprint between "
                            f"{pt_m.id!r} ({pt_m.footprint!r}) and {pt_d.id!r} ({pt_d.footprint!r})"
                        )
                    if pt_m.exchange_interval_steps != pt_d.exchange_interval_steps:
                        raise ConfigError(
                            f"{LAW_ID}: incompatible dormant continuum port exchange_interval_steps "
                            f"between {pt_m.id!r} ({pt_m.exchange_interval_steps}) and "
                            f"{pt_d.id!r} ({pt_d.exchange_interval_steps})"
                        )

        # Cell growth template check (area_coupling, rod radius & length consistency, patch params).
        gm = growth_by_cell.get(mother_id)
        gd = growth_by_cell.get(daughter_id)
        if (gm is None) != (gd is None):
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant cell_growth declaration between mother "
                f"{mother_id!r} and daughter {daughter_id!r}"
            )
        gm_patches = {gp.membrane_id: gp for gp in gm.patches} if gm is not None else {}
        gd_patches = {gp.membrane_id: gp for gp in gd.patches} if gd is not None else {}
        if gm is not None and gd is not None:
            if gm.area_coupling != gd.area_coupling:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant cell_growth area_coupling between "
                    f"{mother_id!r} ({gm.area_coupling!r}) and {daughter_id!r} ({gd.area_coupling!r})"
                )
            if gm.area_coupling == cell_growth.AREA_COUPLING_ROD:
                if not math.isclose(
                    float(gm.radius_m), float(gd.radius_m), rel_tol=1e-12, abs_tol=0.0
                ):
                    raise ConfigError(
                        f"{LAW_ID}: incompatible dormant rod radius_m between "
                        f"{mother_id!r} ({gm.radius_m!r} m) and {daughter_id!r} ({gd.radius_m!r} m)"
                    )
                for cid_chk, g_chk in ((mother_id, gm), (daughter_id, gd)):
                    _validate_rod_cell_initial_geometry(cid_chk, g_chk)
                    checked_rod_cells.add(cid_chk)

        # Intracellular (and exclusive outside) reaction template check.
        if rxn_decl is not None:
            if rxn_sigs_by_node.get(("cell", mother_id), []) != rxn_sigs_by_node.get(
                ("cell", daughter_id), []
            ):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant {species_reactions.LAW_ID} configuration "
                    f"between mother {mother_id!r} and daughter {daughter_id!r}"
                )
            if m_excl is not None and rxn_sigs_by_node.get(("outside", m_excl), []) != (
                rxn_sigs_by_node.get(("outside", d_excl), [])
            ):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant {species_reactions.LAW_ID} configuration "
                    f"between outside node {m_excl!r} and {d_excl!r}"
                )

        # Canonical patch correspondence (independent of m.membranes declaration order; fails closed
        # on indistinguishable multi-patch templates) followed by detailed per-patch validation.
        if len(pm_items) == 1:
            paired_patches = [(pm_items[0], pd_items[0])]
        else:
            try:
                paired_patches = _match_patch_entities(
                    "patch",
                    mother_id,
                    daughter_id,
                    pm_items,
                    pd_items,
                    container_label="cell",
                )
            except ConfigError:
                m_by_k = {_canonical_sort_value(it[2]): it for it in pm_items}
                d_by_k = {_canonical_sort_value(it[2]): it for it in pd_items}
                if len(m_by_k) == len(pm_items) and len(d_by_k) == len(pd_items):
                    unmatched_m = [m_by_k[k] for k in sorted(m_by_k.keys() - d_by_k.keys())]
                    unmatched_d = [d_by_k[k] for k in sorted(d_by_k.keys() - m_by_k.keys())]
                    if len(unmatched_m) == 1 and len(unmatched_d) == 1:
                        _validate_patch_pair(
                            m.membranes[unmatched_m[0][0]],
                            m.membranes[unmatched_d[0][0]],
                            m_excl,
                            gm_patches,
                            gd_patches,
                        )
                raise

        pop_map: dict[str, str] = {}
        rotor_map: dict[str, str] = {}
        for pm_it, pd_it in paired_patches:
            pm = m.membranes[pm_it[0]]
            pd = m.membranes[pd_it[0]]
            paired_pops, paired_rots = _validate_patch_pair(pm, pd, m_excl, gm_patches, gd_patches)
            for m_it, d_it in paired_pops:
                pop_map[m_it[1]] = d_it[1]
            for m_it, d_it in paired_rots:
                rotor_map[m_it[1]] = d_it[1]

        # Verify turned_by bijection, dormant t=0 rotor control consistency, and rotor coupling
        # homology across (mother_id, daughter_id).
        for rm_id, rd_id in rotor_map.items():
            rm_obj, rd_obj = rot_by_id[rm_id], rot_by_id[rd_id]
            if rm_obj.turned_by is not None and pop_map.get(rm_obj.turned_by) != rd_obj.turned_by:
                raise ConfigError(
                    f"{LAW_ID}: incompatible turned_by linkage between rotor {rm_id!r} "
                    f"(turned_by={rm_obj.turned_by!r}) and {rd_id!r} (turned_by={rd_obj.turned_by!r})"
                )
            # Dynamic t=0 FR-85 rotor controls: active founders may carry live t=0 overrides (e.g.,
            # LiveMotorSession.set_rotor_controls -> export_replay_spec / save_snapshot), while a
            # dormant slot may not override its static defaults inconsistently with its mother.
            dir_m = _t0_series_value(t_series, transporter.direction_series(rm_id), 1.0)
            dir_d = _t0_series_value(t_series, transporter.direction_series(rd_id), 1.0)
            if dir_d != 1.0 and dir_d != dir_m:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant rotor initial direction at t=0 on {rd_id!r} "
                    f"({dir_d!r} vs mother {rm_id!r} {dir_m!r} and static default 1.0)"
                )
            dk_m = transporter.drag_series(rm_id)
            dk_d = transporter.drag_series(rd_id)
            drag_m = (
                _float_norm(rotor_law.drag_per_rad(float(t_series[dk_m][0][1]), rm_obj.drag_per))
                if dk_m in t_series and t_series[dk_m] and float(t_series[dk_m][0][0]) == 0.0
                else _float_norm(rm_obj.gamma)
            )
            drag_d_def = _float_norm(rd_obj.gamma)
            drag_d = (
                _float_norm(rotor_law.drag_per_rad(float(t_series[dk_d][0][1]), rd_obj.drag_per))
                if dk_d in t_series and t_series[dk_d] and float(t_series[dk_d][0][0]) == 0.0
                else drag_d_def
            )
            if not math.isclose(
                drag_d, drag_d_def, rel_tol=1e-12, abs_tol=0.0
            ) and not math.isclose(drag_d, drag_m, rel_tol=1e-12, abs_tol=0.0):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant rotor initial drag at t=0 on {rd_id!r} "
                    f"({drag_d!r} vs mother {rm_id!r} {drag_m!r} and static default "
                    f"{drag_d_def!r} pN*nm*s/rad)"
                )
            lock_m = _t0_series_value(t_series, transporter.lock_series(rm_id), 0.0)
            lock_d = _t0_series_value(t_series, transporter.lock_series(rd_id), 0.0)
            if lock_d != 0.0 and lock_d != lock_m:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant rotor initial lock at t=0 on {rd_id!r} "
                    f"({lock_d!r} vs mother {rm_id!r} {lock_m!r} and static default 0.0)"
                )
            tq_m = _t0_series_value(t_series, transporter.torque_series(rm_id), 0.0)
            tq_d = _t0_series_value(t_series, transporter.torque_series(rd_id), 0.0)
            if tq_d != 0.0 and not math.isclose(tq_d, tq_m, rel_tol=1e-12, abs_tol=0.0):
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant rotor initial torque at t=0 on {rd_id!r} "
                    f"({tq_d!r} vs mother {rm_id!r} {tq_m!r} and static default 0.0 pN*nm)"
                )

        m_coups = couplings_by_cell[mother_id]
        d_coups = couplings_by_cell[daughter_id]
        if len(m_coups) != len(d_coups):
            raise ConfigError(
                f"{LAW_ID}: incompatible dormant rotor_couplings count between {mother_id!r} "
                f"({len(m_coups)}) and {daughter_id!r} ({len(d_coups)})"
            )
        d_coup_by_set = {frozenset(grp.rotors): grp for grp in d_coups}
        for cm_grp in m_coups:
            mapped_rotors = [rotor_map[rid] for rid in cm_grp.rotors]
            cd_grp = d_coup_by_set.get(frozenset(mapped_rotors))
            if cd_grp is None:
                raise ConfigError(
                    f"{LAW_ID}: mother rotor coupling {cm_grp.id!r} on {mother_id!r} has no "
                    f"matching coupling block on daughter {daughter_id!r} for rotors {mapped_rotors}"
                )
            if cm_grp.resistance_per != cd_grp.resistance_per:
                raise ConfigError(
                    f"{LAW_ID}: incompatible dormant rotor coupling resistance.per between "
                    f"{cm_grp.id!r} ({cm_grp.resistance_per!r}) and "
                    f"{cd_grp.id!r} ({cd_grp.resistance_per!r})"
                )
            d_pos = {rid: idx for idx, rid in enumerate(cd_grp.rotors)}
            g_size = len(cm_grp.rotors)
            for a_i in range(g_size):
                da = d_pos[mapped_rotors[a_i]]
                for b_i in range(g_size):
                    db = d_pos[mapped_rotors[b_i]]
                    r_m_ab = float(cm_grp.resistance_rad[a_i][b_i])
                    r_d_ab = float(cd_grp.resistance_rad[da][db])
                    if not math.isclose(r_m_ab, r_d_ab, rel_tol=1e-12, abs_tol=0.0):
                        raise ConfigError(
                            f"{LAW_ID}: incompatible dormant rotor coupling resistance matrix "
                            f"between {cm_grp.id!r} and {cd_grp.id!r} at entry ({a_i},{b_i}): "
                            f"{r_m_ab!r} vs {r_d_ab!r} pN*nm*s/rad"
                        )
                    # Check initial t=0 scheduled coupled resistance: dormant slot may not override
                    # its own static resistance matrix inconsistently with its mother.
                    lo_m, hi_m = (a_i, b_i) if a_i <= b_i else (b_i, a_i)
                    lo_d, hi_d = (da, db) if da <= db else (db, da)
                    mk = transporter.resistance_series(cm_grp.id, lo_m, hi_m)
                    dk = transporter.resistance_series(cd_grp.id, lo_d, hi_d)
                    sr_m = (
                        rotor_law.drag_per_rad(float(t_series[mk][0][1]), cm_grp.resistance_per)
                        if mk in t_series and t_series[mk] and float(t_series[mk][0][0]) == 0.0
                        else r_m_ab
                    )
                    sr_d = (
                        rotor_law.drag_per_rad(float(t_series[dk][0][1]), cd_grp.resistance_per)
                        if dk in t_series and t_series[dk] and float(t_series[dk][0][0]) == 0.0
                        else r_d_ab
                    )
                    if not math.isclose(
                        sr_d, r_d_ab, rel_tol=1e-12, abs_tol=0.0
                    ) and not math.isclose(sr_d, sr_m, rel_tol=1e-12, abs_tol=0.0):
                        raise ConfigError(
                            f"{LAW_ID}: incompatible dormant initial scheduled rotor coupling "
                            f"resistance on {cd_grp.id!r} at ({a_i},{b_i}): {sr_d!r} vs mother "
                            f"{cm_grp.id!r} {sr_m!r} and static default {r_d_ab!r} pN*nm*s/rad"
                        )

    # Also enforce the rod sphere-minimum volume and initial_length_m invariant on any rod cell
    # not already visited in pairs_to_check (e.g. worlds with 0 dormant slots or un-paired founders).
    for cid_chk, g_chk in growth_by_cell.items():
        if cid_chk not in checked_rod_cells and g_chk.area_coupling == cell_growth.AREA_COUPLING_ROD:
            _validate_rod_cell_initial_geometry(cid_chk, g_chk)

    # Assemble declaration-order-independent per-cell patch and entity tables ordered by canonical
    # patch static template signature (and canonical entity signature within each patch).
    patches_by_cell_idx: list[list[int]] = [[] for _ in range(n)]
    ch_by_cell: list[list[int]] = [[] for _ in range(n)]
    t_by_cell: list[list[int]] = [[] for _ in range(n)]
    w_by_cell: list[list[int]] = [[] for _ in range(n)]
    for cell_i, cid in enumerate(cells):
        p_sorted = sorted(
            patch_items_by_cell[cid],
            key=lambda it: (_canonical_sort_value(it[2]), it[0]),
        )
        patches_by_cell_idx[cell_i] = [it[0] for it in p_sorted]
        for pi in patches_by_cell_idx[cell_i]:
            pid = m.membranes[pi].id
            ch_sorted = sorted(
                ch_items_by_patch[pid], key=lambda it: (_canonical_sort_value(it[2]), it[0])
            )
            ch_by_cell[cell_i].extend(it[0] for it in ch_sorted)
            pop_sorted = sorted(
                pop_items_by_patch[pid], key=lambda it: (_canonical_sort_value(it[2]), it[0])
            )
            t_by_cell[cell_i].extend(it[0] for it in pop_sorted)
            rot_sorted = sorted(
                rot_items_by_patch[pid], key=lambda it: (_canonical_sort_value(it[2]), it[0])
            )
            w_by_cell[cell_i].extend(it[0] for it in rot_sorted)

    return patches_by_cell_idx, ch_by_cell, t_by_cell, w_by_cell


def _integrated_growth_volume_pL(sched, t_start: float, t_end: float) -> float:
    """Exact piecewise-constant integral of cell_growth volume_rate_pL_per_s over [t_start, t_end]."""
    if t_end <= t_start or sched is None:
        return 0.0
    changes = sched.changes
    total = 0.0
    for idx, ch in enumerate(changes):
        seg_a = float(ch.time)
        seg_b = float(changes[idx + 1].time) if idx + 1 < len(changes) else float("inf")
        lo = max(t_start, seg_a)
        hi = min(t_end, seg_b)
        if hi > lo:
            total += float(ch.volume_rate_pL_per_s) * (hi - lo)
    return total


def _check_static_rod_schedule_volumes(
    spec,
    declaration: MovingSlotDivisionDeclaration,
    schedule: tuple[DivisionEvent, ...],
    model,
):
    """Statically validate fixed-radius spherocylinder minimum volume V >= (4/3) pi R^3 across
    all scheduled division events whenever cell volume evolution is statically determined by
    cells.operator.cell_growth@1 and cells.operator.moving_slot_division@1 alone."""
    if not schedule:
        return
    growth_decl, growth_sched = _find_operator_entry(spec, cell_growth.LAW_ID)
    if growth_decl is None or growth_sched is None:
        return
    # Skip static volume simulation if another operator (e.g., osmotic water) also changes volume.
    for op in model.operators:
        if op.LAW_ID in (cell_growth.LAW_ID, LAW_ID):
            continue
        if "volume" in getattr(op, "VIEW_FIELDS", ()) or "growth_volume_increment_pL" in getattr(
            op, "ENTITY_WRITES", {}
        ):
            return

    rod_radius = {
        gc.cell_id: float(gc.radius_m)
        for gc in growth_decl.cells
        if gc.area_coupling == cell_growth.AREA_COUPLING_ROD
    }
    if not rod_radius:
        return

    sched_by_cell = {gs.cell_id: gs for gs in growth_sched}
    dormant_set = set(declaration.dormant_cells)
    live = {c.id for c in spec.model.cells if c.id not in dormant_set}
    vol = {c.id: float(c.volume_pL) for c in spec.model.cells}

    by_time: dict[float, list[DivisionEvent]] = {}
    for ev in schedule:
        by_time.setdefault(float(ev.time), []).append(ev)

    t_cur = 0.0
    for t_ev, batch in sorted(by_time.items()):
        for cid in live:
            vol[cid] += _integrated_growth_volume_pL(sched_by_cell.get(cid), t_cur, t_ev)
        t_cur = t_ev
        for ev in batch:
            v_m = vol[ev.mother]
            v_m_new = float(ev.volume_fraction) * v_m
            v_d_new = v_m - v_m_new
            for role_label, cid_post, v_post in (
                ("mother", ev.mother, v_m_new),
                ("daughter", ev.daughter, v_d_new),
            ):
                r_rod = rod_radius.get(cid_post)
                if r_rod is not None and not _rod_volume_ok(v_post, r_rod):
                    v_min_pL = _rod_min_volume_pL(r_rod)
                    raise ConfigError(
                        f"{LAW_ID}: scheduled division at t={t_ev!r} s produces post-split "
                        f"{role_label} rod {cid_post!r} volume {v_post:.6g} pL smaller than the "
                        f"fixed-radius sphere minimum (4/3)*pi*R^3 = {v_min_pL:.6g} pL for "
                        f"radius_m={r_rod!r} m (L < 2*R = {2.0 * r_rod!r} m)"
                    )
            vol[ev.mother] = v_m_new
            vol[ev.daughter] = v_d_new
            live.add(ev.daughter)


# ------------------------------------------------------------------ definition & rotor admission


def _backend_refusal(execution, *, beside_rotors: bool = False) -> str | None:
    """Admit CPU FP64 or deterministic GPU FP64 (``--xla_gpu_deterministic_ops=true``); fail
    closed otherwise."""
    backend = getattr(execution, "backend", None) if execution is not None else None
    if backend == "cpu":
        return None
    if backend == "gpu":
        if has_gpu_deterministic_ops_flag():
            return None
        if beside_rotors:
            return (
                f"{LAW_ID} beside rotors is qualified on the cpu backend only unless XLA_FLAGS "
                f"unambiguously sets {GPU_DETERMINISTIC_FLAG} (D335, D482)"
            )
        return (
            f"{LAW_ID}: cpu backend required (cpu backend only unless XLA_FLAGS unambiguously "
            f"sets {GPU_DETERMINISTIC_FLAG}, got {backend!r}) (D335, D482)"
        )
    if beside_rotors:
        return f"{LAW_ID} beside rotors is qualified on the cpu backend only"
    return f"{LAW_ID}: cpu backend required (got {backend!r})"


def refuse_attached(spec) -> None:
    """Refuse unqualified/non-deterministic GPU backend, RK4 solver, and attached execution
    options (X2, projective, fine_windows)."""
    ex = getattr(spec, "execution", None)
    reason = _backend_refusal(ex, beside_rotors=False)
    if reason is not None:
        raise ConfigError(reason)
    if getattr(ex, "solver", None) == "rk4":
        raise ConfigError(f"{LAW_ID}: IMEX solver required (rk4 refused)")
    for attr, label in (
        ("energy_check", "execution.energy_check (X2)"),
        ("projective", "execution.projective"),
        ("fine_windows", "execution.fine_windows"),
    ):
        if getattr(spec, attr, None) is not None:
            raise ConfigError(f"{LAW_ID}: {label} is refused")


def admitted_beside_rotors(
    spec, declaration: MovingSlotDivisionDeclaration
) -> tuple[bool, str | None]:
    """Guarded Phase B1 admission predicate called by pump_composite.rotor_errors."""
    if type(declaration) is not MovingSlotDivisionDeclaration or declaration.law != LAW_ID:
        return False, f"requires a parsed {LAW_ID} declaration"
    ex = getattr(spec, "execution", None)
    backend_err = _backend_refusal(ex, beside_rotors=True)
    if backend_err is not None:
        return False, backend_err
    if getattr(ex, "solver", None) == "rk4":
        return False, f"{LAW_ID} beside rotors requires an IMEX solver (rk4 refused)"
    for attr, label in (
        ("energy_check", "execution.energy_check (X2)"),
        ("projective", "execution.projective"),
        ("fine_windows", "execution.fine_windows"),
    ):
        if getattr(spec, attr, None) is not None:
            return False, f"{LAW_ID} beside rotors refuses {label}"
    laws = [getattr(d, "law", None) for d in getattr(spec.model, "operators", ())]
    if LAW_ID not in laws:
        return False, f"{LAW_ID} not found in model.operators"
    pos_div = laws.index(LAW_ID)
    for req in (membrane_state.LAW_ID, cell_growth.LAW_ID):
        if req not in laws or laws.index(req) > pos_div:
            return False, f"{LAW_ID} requires {req} before it"
    if CONTINUUM_LAW_ID in laws and laws.index(CONTINUUM_LAW_ID) < pos_div:
        return False, f"{LAW_ID} must precede {CONTINUUM_LAW_ID}"
    return True, None


def check_definition(
    spec,
    declaration: MovingSlotDivisionDeclaration,
    schedule: tuple[DivisionEvent, ...],
    model,
):
    from cells.execution.grid import on_grid

    refuse_attached(spec)
    m, x = spec.model, spec.execution

    # Refuse floating capacitor components (every component must have a reservoir or gauge).
    if cell_growth._has_floating_capacitor_components(spec):
        raise ConfigError(
            f"{LAW_ID}: floating capacitor components are refused; every cell component must "
            "attach to a reservoir or declared closure gauge reference"
        )

    # Refuse other closers / retirers beside moving_slot_division@1.
    for op in model.operators:
        if op.LAW_ID == LAW_ID:
            continue
        if op.CLOSES or op.RETIRES:
            raise ConfigError(f"{LAW_ID}: incompatible closer/retirer {op.LAW_ID}")

    # Refuse buffered mismatch carriers.
    held = _stage_read_species(spec)
    for mc in declaration.mismatch_carriers:
        if mc.species in held:
            raise ConfigError(
                f"{LAW_ID}: mismatch carrier {mc.species!r} is held by a stage_read buffer "
                "(mismatch carriers must be non-buffered charged species)"
            )

    # Dormant cells and their exclusive finite outside nodes must have electroneutral declared anchors
    # and no intercellular junctions.
    dormant_set = set(declaration.dormant_cells)
    cells_by_id = {c.id: c for c in m.cells}
    outside_by_id = {o.id: o for o in m.extracellular}
    excl_out = _exclusive_cell_outside_map(spec)

    for junc in getattr(m, "junctions", ()):
        if junc.sender in dormant_set or junc.receiver in dormant_set:
            raise ConfigError(
                f"{LAW_ID}: intercellular junction {junc.id!r} on dormant cell is refused in Phase B1"
            )

    for cid in declaration.dormant_cells:
        c = cells_by_id[cid]
        if abs(float(c.initial_charge_C)) > 1e-25:
            raise ConfigError(
                f"{LAW_ID}: dormant cell {cid!r} must declare electroneutral initial_charge_C == 0.0 "
                f"(got {c.initial_charge_C!r} C)"
            )
        oid = excl_out.get(cid)
        if oid is not None:
            ex = outside_by_id[oid]
            if abs(float(ex.initial_charge_C)) > 1e-25:
                raise ConfigError(
                    f"{LAW_ID}: dormant outside node {oid!r} must declare electroneutral "
                    f"initial_charge_C == 0.0 (got {ex.initial_charge_C!r} C)"
                )

    # Continuum exchange partner checks: division must precede continuum_field_exchange@1 and all
    # scheduled division times must lie on exchange-interval boundaries (step_index % K_exch == 0).
    field_decl = _find_continuum_declaration(spec)
    if field_decl is not None:
        laws = [op.LAW_ID for op in model.operators]
        if laws.index(LAW_ID) > laws.index(CONTINUUM_LAW_ID):
            raise ConfigError(
                f"{LAW_ID} must be declared before {CONTINUUM_LAW_ID} so division awakening and "
                "exterior plate-charge split run before continuum restaging"
            )
        k_exch = field_decl.ports[0].exchange_interval_steps
        dt = float(x.dt)
        for ev in schedule:
            snapped = on_grid(ev.time, dt)
            step_idx = None if snapped is None else int(round(snapped / dt))
            if step_idx is None or (step_idx % k_exch) != 0:
                raise ConfigError(
                    f"{LAW_ID}: division event at t={ev.time!r} s (step {step_idx}) must lie on "
                    f"a continuum exchange boundary (step_index % {k_exch} == 0)"
                )

    # Validate full homologous static-template correspondence across mother/daughter pairs
    # (independent of global channel/transporter/rotor declaration order) and rod schedule volumes.
    _resolve_and_validate_correspondence(spec, declaration, schedule)
    _check_static_rod_schedule_volumes(spec, declaration, schedule, model)


# ------------------------------------------------------------------ binding


def bind(
    spec,
    declaration: MovingSlotDivisionDeclaration,
    inner_layout,
    *,
    has_transporters: bool,
    has_rotors: bool,
    schedule: tuple[DivisionEvent, ...] | None = None,
):
    from cells.kinds import transporter

    refuse_attached(spec)
    m, x = spec.model, spec.execution
    s_cnt = len(m.species_ids)
    n, o, nm, nc = (
        x.capacity,
        x.extracellular_capacity,
        x.membrane_capacity,
        x.channel_capacity,
    )
    cells = [c.id for c in m.cells]
    outsides = [e.id for e in m.extracellular]
    dormant_set = set(declaration.dormant_cells)
    dormant_out_set = initial_dormant_outside_nodes(spec)
    excl_out = _exclusive_cell_outside_map(spec)

    patches_by_cell, ch_by_cell, t_by_cell, w_by_cell = _resolve_and_validate_correspondence(
        spec, declaration, schedule
    )

    init_act_cells = np.zeros(n, dtype=bool)
    for i, cid in enumerate(cells):
        init_act_cells[i] = cid not in dormant_set
    init_act_out = np.zeros(o, dtype=bool)
    for j, oid in enumerate(outsides):
        init_act_out[j] = oid not in dormant_out_set

    dormant_idx = np.array([cells.index(cid) for cid in declaration.dormant_cells], dtype=np.int64)
    cell_out_slot = np.full(n, -1, dtype=np.int64)
    for i, cid in enumerate(cells):
        oid = excl_out.get(cid)
        if oid is not None:
            cell_out_slot[i] = outsides.index(oid)

    # Homologous patch & channel maps per cell (ordered along validated patch correspondence).
    p_cell = max((len(lst) for lst in patches_by_cell), default=0)
    cell_patches = np.zeros((n, p_cell), dtype=np.int64)
    cell_patch_mask = np.zeros((n, p_cell), dtype=bool)
    for i, lst in enumerate(patches_by_cell):
        for j, pi in enumerate(lst):
            cell_patches[i, j] = pi
            cell_patch_mask[i, j] = True

    c_cell = max((len(lst) for lst in ch_by_cell), default=0)
    cell_channels = np.zeros((n, c_cell), dtype=np.int64)
    cell_channel_mask = np.zeros((n, c_cell), dtype=bool)
    for i, lst in enumerate(ch_by_cell):
        for j, ci in enumerate(lst):
            cell_channels[i, j] = ci
            cell_channel_mask[i, j] = True

    # Mismatch carrier weights
    species_ids = list(m.species_ids)
    mis_w = np.zeros(s_cnt, dtype=np.float64)
    for mc in declaration.mismatch_carriers:
        mis_w[species_ids.index(mc.species)] = float(mc.weight)

    # Exact awakening anchor energy E_anchor(c) = F_ideal(n_c^ref, V_{c,0}) + buf_initial_pJ[c]
    rt = 1e-3 * R * float(m.temperature_K)
    ref_amt = np.asarray(inner_layout.amount_reference, dtype=np.float64)
    ref_vol = np.asarray(inner_layout.volume, dtype=np.float64)
    anchor_e = np.zeros(n, dtype=np.float64)
    has_v1_buf = hasattr(inner_layout, "proton_buffer_initial_pJ")
    has_gen_buf = hasattr(inner_layout, "binding_initial_pJ")
    for i in range(len(cells)):
        a_i = ref_amt[:, i]
        v_i = float(ref_vol[i])
        pos = a_i > 0.0
        safe_a = np.where(pos, a_i, 1.0)
        f_id = rt * float(
            species_sum(np.where(pos, a_i * (np.log(safe_a / v_i) - 1.0), 0.0), xp=np)
        )
        buf_i = 0.0
        if has_v1_buf:
            buf_i = float(np.asarray(inner_layout.proton_buffer_initial_pJ)[i])
        elif has_gen_buf:
            buf_i = float(np.asarray(inner_layout.binding_initial_pJ)[i])
        anchor_e[i] = f_id + buf_i

    # Phase 2b exterior counter-ion metadata (if continuum_field_exchange@1 declares an electrolyte)
    field_decl = _find_continuum_declaration(spec)
    has_ci = field_decl is not None and getattr(field_decl, "electrolyte", None) is not None
    if has_ci:
        ci_row = species_ids.index(field_decl.electrolyte.counter_ion)
        ci_z = float(m.valence[ci_row])
    else:
        ci_row = 0
        ci_z = 1.0

    state = {
        "division_active_cell_mask": init_act_cells.astype(np.int64),
        "division_active_outside_mask": init_act_out.astype(np.int64),
        "division_moved_fmol": np.zeros((s_cnt, n), dtype=np.float64),
        "division_ext_moved_fmol": np.zeros((s_cnt, o), dtype=np.float64),
        "division_fixed_charge_increment_C": np.zeros(n, dtype=np.float64),
        "division_volume_moved_pL": np.zeros(n, dtype=np.float64),
        "division_area_moved_m2": np.zeros(nm, dtype=np.float64),
        "division_capacitance_moved_F": np.zeros(nm, dtype=np.float64),
        "division_units_moved": np.zeros(nc, dtype=np.float64),
        "division_split_work_pJ": np.zeros(n, dtype=np.float64),
        "division_energy_magnitude_pJ": np.zeros(n, dtype=np.float64),
        "division_event_count": np.zeros(n, dtype=np.int64),
    }

    layout = {
        "division_initial_active_cells": init_act_cells,
        "division_initial_active_outside": init_act_out,
        "division_dormant_cells": dormant_idx,
        "division_cell_outside_slot": cell_out_slot,
        "division_cell_patches": cell_patches,
        "division_cell_patch_mask": cell_patch_mask,
        "division_cell_channels": cell_channels,
        "division_cell_channel_mask": cell_channel_mask,
        "division_mismatch_weight": mis_w,
        "division_has_mismatch_carriers": np.asarray(bool(declaration.mismatch_carriers), dtype=bool),
        "division_anchor_energy_pJ": anchor_e,
        "division_has_counter_ion": np.asarray(has_ci, dtype=bool),
        "division_counter_ion_row": np.asarray(ci_row, dtype=np.int64),
        "division_counter_ion_valence": np.asarray(ci_z, dtype=np.float64),
        "division_rotor_split_integer": np.asarray(
            declaration.rotor_split_mode == ROTOR_SPLIT_INTEGER, dtype=bool
        ),
        "division_allow_nonmotile_daughter": np.asarray(
            declaration.allow_nonmotile_daughter, dtype=bool
        ),
    }

    if has_transporters:
        t_decl = _transporter_declaration(m)
        n_pop = len(t_decl) if isinstance(t_decl, transporter.PopulationAxis) else 0
        t_cell = max((len(lst) for lst in t_by_cell), default=0)
        cell_t = np.zeros((n, t_cell), dtype=np.int64)
        cell_t_mask = np.zeros((n, t_cell), dtype=bool)
        for i, lst in enumerate(t_by_cell):
            for j, ti in enumerate(lst):
                cell_t[i, j] = ti
                cell_t_mask[i, j] = True
        state["division_cycle_capacity_increment_fmol_s"] = np.zeros(n_pop, dtype=np.float64)
        layout["division_cell_transporters"] = cell_t
        layout["division_cell_transporter_mask"] = cell_t_mask

    if has_rotors:
        t_decl = _transporter_declaration(m)
        rotors = t_decl.rotors if isinstance(t_decl, transporter.RotorDeclaration) else ()
        n_rot = len(rotors)
        w_cell = max((len(lst) for lst in w_by_cell), default=0)
        cell_w = np.zeros((n, w_cell), dtype=np.int64)
        cell_w_mask = np.zeros((n, w_cell), dtype=bool)
        for i, lst in enumerate(w_by_cell):
            for j, wi in enumerate(lst):
                cell_w[i, j] = wi
                cell_w_mask[i, j] = True
        state["division_rotor_count_increment"] = np.zeros(n_rot, dtype=np.float64)
        state["division_rotor_turns_offset_rad"] = np.zeros(n_rot, dtype=np.float64)
        layout["division_cell_rotors"] = cell_w
        layout["division_cell_rotor_mask"] = cell_w_mask

    return state, layout


# ------------------------------------------------------------------ array helpers


def _set_1d(arr, idx, val, *, xp):
    if xp is np:
        out = np.array(arr, copy=True)
        out[int(idx)] = val
        return out
    return arr.at[idx].set(val)


def _add_1d(arr, idx, delta, *, xp):
    if xp is np:
        out = np.array(arr, copy=True)
        out[int(idx)] = out[int(idx)] + delta
        return out
    return arr.at[idx].add(delta)


def _set_col(arr, col, vals, *, xp):
    if xp is np:
        out = np.array(arr, copy=True)
        out[:, int(col)] = vals
        return out
    return arr.at[:, col].set(vals)


def _add_col(arr, col, delta, *, xp):
    if xp is np:
        out = np.array(arr, copy=True)
        out[:, int(col)] = out[:, int(col)] + delta
        return out
    return arr.at[:, col].add(delta)


def _add_2d(arr, row, col, delta, *, xp):
    if xp is np:
        out = np.array(arr, copy=True)
        out[int(row), int(col)] = out[int(row), int(col)] + delta
        return out
    return arr.at[row, col].add(delta)


def _current_rotor_scale(state, p, *, xp):
    """Live cycle_rotor_scale [P] from current rotor_count = p.rotor_count + increment."""
    rc = p.rotor_count + state.division_rotor_count_increment
    idx = p.cycle_rotor_index
    rc_p = rc[idx]
    inc_p = state.division_rotor_count_increment[idx]
    safe_rc = xp.where(rc_p > 0.0, rc_p, 1.0)
    updated = xp.where(p.cycle_turns & (rc_p > 0.0), rotor_law.N_PER_FMOL / safe_rc, 0.0)
    return xp.where(inc_p == 0.0, p.cycle_rotor_scale, updated)


def _turning_cycles_for_rotor(state, p, *, xp):
    """Cumulative net cycles [W] on each rotor's turning mode (0 for free rotors)."""
    if not p.cycle_turns.shape[0]:
        return xp.zeros(p.rotor_count.shape, dtype=xp.float64)
    pop = p.rotor_population
    mode = p.cycle_turning_mode
    m_cnt = state.cycle_count.shape[0]
    mode_oh = xp.arange(m_cnt)[:, None] == mode[None, :]
    by_pop = entity_sum(xp.where(mode_oh, state.cycle_count, 0.0), axis=0, xp=xp)
    return xp.where(p.rotor_turned, by_pop[pop], 0.0)


def _unmixing_work_pJ(n_m_base, n_d_base, dn_mis, temperature_K, *, xp):
    """Exact cancellation-free non-negative intracellular unmixing work Delta F_cell,unmix (pJ):
        1e-3 RT sum_s [n_m_base * phi(dn / n_m_base) + n_d_base * phi(-dn / n_d_base)] >= 0.

    Returns (df_pJ scalar, mag_pJ scalar); identically 0.0 when dn_mis == 0.
    """
    rt = 1e-3 * R * temperature_K
    nz = dn_mis != 0.0
    safe_mb = xp.where(nz & (n_m_base > 0.0), n_m_base, 1.0)
    safe_db = xp.where(nz & (n_d_base > 0.0), n_d_base, 1.0)
    safe_dn = xp.where(nz, dn_mis, 0.0)
    em = safe_dn / safe_mb
    ed = -safe_dn / safe_db
    em_ok = nz & (1.0 + em > 0.0)
    ed_ok = nz & (1.0 + ed > 0.0)
    em_s = xp.where(em_ok, em, 0.0)
    ed_s = xp.where(ed_ok, ed, 0.0)
    rm = xp.where(em_ok, 1.0 + em_s, 1.0)
    rd = xp.where(ed_ok, 1.0 + ed_s, 1.0)
    term_s = xp.where(
        nz,
        rt * (safe_mb * ideal_mixing.phi(em_s, rm, xp=xp) + safe_db * ideal_mixing.phi(ed_s, rd, xp=xp)),
        0.0,
    )
    df = species_sum(term_s, xp=xp)
    mag = species_sum(xp.abs(term_s), xp=xp)
    return df, mag


def _exact_product_floor(count, share, *, xp):
    """Exact floor(count * share) for binary64 inputs via Veltkamp-Dekker two-product."""
    p, e = cell_growth._two_prod(count, share, xp=xp)
    k = xp.floor(p)
    return xp.where((p == k) & (e < 0.0), k - 1.0, k)


def _exact_split(total, frac, *, xp):
    """FMA-immune binary64 zero-sum split returning ``(part_m, part_d)`` with
    ``part_m = fl(frac * total)`` and ``part_d = fl(total - part_m)``.

    Barrier-protecting both operations prevents CUDA/PTX FMA contraction of
    ``total - frac * total`` from breaking zero-sum daughter conservation.
    """
    part_m = gpu_eft.barrier_mul(frac, total, xp=xp)
    part_d = gpu_eft.barrier_sub(total, part_m, xp=xp)
    return part_m, part_d


# ------------------------------------------------------------------ pure-JAX fixed-shape division kernel


def apply_division_event(
    state,
    p,
    payload: DivisionEventPayload,
    *,
    xp,
    view=None,
    include_ext_plate_split: bool = True,
):
    """Pure-JAX fixed-shape Option-2 division kernel (Phase B1 scheduled & Phase B2 online).

    Divides live mother cell `payload.mother_idx` into Daughter 1 (in-place at mother slot `m`,
    fractions `f, a`) and Daughter 2 (awakening dormant slot `d = payload.daughter_idx`,
    fractions `1 - f, 1 - a`).

    `include_ext_plate_split=False` is exposed ONLY for Planted Failure 2 testing (missing exterior
    counter-ion plate split); production always runs with the default `True`.
    """
    del view  # State carries all live division/growth/membrane increments directly.
    do_div = xp.asarray(payload.do_divide, dtype=bool)
    n_cells = p.active.shape[0]
    m_idx = xp.asarray(payload.mother_idx, dtype=xp.int64)
    d_idx = xp.asarray(payload.daughter_idx, dtype=xp.int64)
    f = xp.asarray(payload.volume_fraction, dtype=xp.float64)
    a = xp.asarray(payload.area_fraction, dtype=xp.float64)
    rf = xp.asarray(payload.rotor_fraction, dtype=xp.float64)

    idx_ok = (m_idx >= 0) & (m_idx < n_cells) & (d_idx >= 0) & (d_idx < n_cells) & (m_idx != d_idx)
    safe_m = xp.where((m_idx >= 0) & (m_idx < n_cells), m_idx, 0)
    safe_d = xp.where((d_idx >= 0) & (d_idx < n_cells), d_idx, 0)

    act_cells = state.division_active_cell_mask > 0
    slots_ok = idx_ok & act_cells[safe_m] & (~act_cells[safe_d]) & p.active[safe_m] & p.active[safe_d]
    frac_ok = xp.isfinite(f) & (f > 0.0) & (f < 1.0) & xp.isfinite(a) & (a > 0.0) & (a < 1.0)
    frac_ok = frac_ok & xp.isfinite(rf) & (rf >= 0.0) & (rf <= 1.0)

    # Exchange-boundary guard when continuum_field_exchange@1 is composed
    if "field_step_count" in type(state)._fields:
        boundary_ok = (
            ((state.field_step_count[0] % p.field_exchange_interval_steps) == 0)
            & (state.field_half_phase[0] == 0)
            & (state.field_substep_elapsed_s[0] == 0.0)
        )
    else:
        boundary_ok = xp.asarray(True)

    valid = slots_ok & frac_ok & boundary_ok

    # ---------------- 1. Cell volume split (writes cell_growth.growth_volume_increment_pL)
    v_m = p.volume[safe_m] + state.growth_volume_increment_pL[safe_m]
    v_m_new, v_d_new = _exact_split(v_m, f, xp=xp)
    valid = valid & xp.isfinite(v_m) & (v_m > 0.0) & (v_m_new > 0.0) & (v_d_new > 0.0)
    if (
        hasattr(p, "growth_cell")
        and hasattr(p, "growth_area_coupling")
        and hasattr(p, "growth_radius_m")
    ):
        rod_code = cell_growth.AREA_COUPLING_CODES[cell_growth.AREA_COUPLING_ROD]
        is_rod_m = p.growth_cell[safe_m] & (p.growth_area_coupling[safe_m] == rod_code)
        is_rod_d = p.growth_cell[safe_d] & (p.growth_area_coupling[safe_d] == rod_code)
        rod_ok_m = xp.where(is_rod_m, _rod_volume_ok(v_m_new, p.growth_radius_m[safe_m], xp=xp), True)
        rod_ok_d = xp.where(is_rod_d, _rod_volume_ok(v_d_new, p.growth_radius_m[safe_d], xp=xp), True)
        valid = valid & rod_ok_m & rod_ok_d
    dv_m = (v_m_new - p.volume[safe_m]) - state.growth_volume_increment_pL[safe_m]
    dv_d = (v_d_new - p.volume[safe_d]) - state.growth_volume_increment_pL[safe_d]

    v_inc = _add_1d(_add_1d(state.growth_volume_increment_pL, safe_m, dv_m, xp=xp), safe_d, dv_d, xp=xp)
    v_mov = _add_1d(_add_1d(state.division_volume_moved_pL, safe_m, dv_m, xp=xp), safe_d, dv_d, xp=xp)

    # ---------------- 2. Membrane area, capacitance, channel units & gates
    area_inc = state.membrane_area_increment_m2
    area_mov = state.division_area_moved_m2
    cap_inc = state.membrane_capacitance_increment_F
    cap_mov = state.division_capacitance_moved_F
    p_cell = p.division_cell_patches.shape[1]
    for j in range(p_cell):
        pm = p.division_cell_patches[safe_m, j]
        pd = p.division_cell_patches[safe_d, j]
        p_ok_j = p.division_cell_patch_mask[safe_m, j] & p.division_cell_patch_mask[safe_d, j]
        mismatch_j = p.division_cell_patch_mask[safe_m, j] != p.division_cell_patch_mask[safe_d, j]
        valid = valid & (~mismatch_j)

        a_m = p.membrane_area[pm] + area_inc[pm]
        a_m_new, a_d_new = _exact_split(a_m, a, xp=xp)
        da_m = xp.where(p_ok_j, (a_m_new - p.membrane_area[pm]) - area_inc[pm], 0.0)
        da_d = xp.where(p_ok_j, (a_d_new - p.membrane_area[pd]) - area_inc[pd], 0.0)
        area_inc = _add_1d(_add_1d(area_inc, pm, da_m, xp=xp), pd, da_d, xp=xp)
        area_mov = _add_1d(_add_1d(area_mov, pm, da_m, xp=xp), pd, da_d, xp=xp)

        c_m = p.membrane_capacitance[pm] + cap_inc[pm]
        c_m_new, c_d_new = _exact_split(c_m, a, xp=xp)
        dc_m = xp.where(p_ok_j, (c_m_new - p.membrane_capacitance[pm]) - cap_inc[pm], 0.0)
        dc_d = xp.where(p_ok_j, (c_d_new - p.membrane_capacitance[pd]) - cap_inc[pd], 0.0)
        cap_inc = _add_1d(_add_1d(cap_inc, pm, dc_m, xp=xp), pd, dc_d, xp=xp)
        cap_mov = _add_1d(_add_1d(cap_mov, pm, dc_m, xp=xp), pd, dc_d, xp=xp)
        valid = valid & xp.where(
            p_ok_j, (a_m_new > 0.0) & (a_d_new > 0.0) & (c_m_new > 0.0) & (c_d_new > 0.0), True
        )

    u_inc = state.population_abundance_increment
    u_mov = state.division_units_moved
    ch_gate = state.channel_gate
    c_cell = p.division_cell_channels.shape[1]
    for j in range(c_cell):
        ch_m = p.division_cell_channels[safe_m, j]
        ch_d = p.division_cell_channels[safe_d, j]
        c_ok_j = p.division_cell_channel_mask[safe_m, j] & p.division_cell_channel_mask[safe_d, j]
        valid = valid & (
            p.division_cell_channel_mask[safe_m, j] == p.division_cell_channel_mask[safe_d, j]
        )
        u_m0 = gpu_eft.barrier_mul(
            gpu_eft.barrier_mul(
                p.channel_abundance[ch_m],
                p.membrane_area[p.channel_membranes[ch_m]],
                xp=xp,
            ),
            p.population_reference_density_per_m2[ch_m],
            xp=xp,
        )
        u_d0 = gpu_eft.barrier_mul(
            gpu_eft.barrier_mul(
                p.channel_abundance[ch_d],
                p.membrane_area[p.channel_membranes[ch_d]],
                xp=xp,
            ),
            p.population_reference_density_per_m2[ch_d],
            xp=xp,
        )
        u_m = u_m0 + u_inc[ch_m]
        u_m_new, u_d_new = _exact_split(u_m, a, xp=xp)
        du_m = xp.where(c_ok_j, (u_m_new - u_m0) - u_inc[ch_m], 0.0)
        du_d = xp.where(c_ok_j, (u_d_new - u_d0) - u_inc[ch_d], 0.0)
        u_inc = _add_1d(_add_1d(u_inc, ch_m, du_m, xp=xp), ch_d, du_d, xp=xp)
        u_mov = _add_1d(_add_1d(u_mov, ch_m, du_m, xp=xp), ch_d, du_d, xp=xp)
        ch_gate = _set_col(ch_gate, ch_d, xp.where(c_ok_j, ch_gate[:, ch_m], ch_gate[:, ch_d]), xp=xp)
        valid = valid & xp.where(c_ok_j, (u_m_new >= 0.0) & (u_d_new >= 0.0), True)

    # ---------------- 3. Intracellular species, fixed charge & isopotential mismatch split
    z_vec = p.valence[:, 0]
    n_m = p.amount_reference[:, safe_m] + state.amount_increment[:, safe_m]
    n_d_ref = p.amount_reference[:, safe_d]
    q_m = (
        p.initial_cell_charge_C[safe_m]
        + state.division_fixed_charge_increment_C[safe_m]
        + CHARGE_PER_FMOL * species_sum(z_vec * state.amount_increment[:, safe_m], xp=xp)
    )
    q_mob_m = CHARGE_PER_FMOL * species_sum(z_vec * n_m, xp=xp)
    q_fix_m = q_m - q_mob_m

    q_fix_m_new, q_fix_d_new = _exact_split(q_fix_m, f, xp=xp)
    # Declared immobile background on m and d: q_fix_decl = initial_cell_charge_C - F sum z n_ref
    q_fix_m0 = p.initial_cell_charge_C[safe_m] - CHARGE_PER_FMOL * species_sum(
        z_vec * p.amount_reference[:, safe_m], xp=xp
    )
    q_fix_d0 = p.initial_cell_charge_C[safe_d] - CHARGE_PER_FMOL * species_sum(
        z_vec * n_d_ref, xp=xp
    )
    fix_inc_m_new = xp.where((q_fix_m == 0.0) & (q_fix_m0 == 0.0), 0.0, q_fix_m_new - q_fix_m0)
    fix_inc_d_new = xp.where((q_fix_m == 0.0) & (q_fix_d0 == 0.0), 0.0, q_fix_d_new - q_fix_d0)
    fix_inc = _set_1d(
        _set_1d(state.division_fixed_charge_increment_C, safe_m, fix_inc_m_new, xp=xp),
        safe_d,
        fix_inc_d_new,
        xp=xp,
    )

    is_sym = a == f
    need_mis = (~is_sym) & (q_m != 0.0)
    valid = valid & xp.where(need_mis, p.division_has_mismatch_carriers, True)

    dq_mis = xp.where(is_sym, 0.0, (a - f) * q_m)
    safe_z = xp.where(z_vec != 0.0, z_vec, 1.0)
    dn_mis = xp.where(
        (~is_sym) & (p.division_mismatch_weight > 0.0),
        p.division_mismatch_weight * dq_mis / (safe_z * CHARGE_PER_FMOL),
        0.0,
    )

    n_m_base, n_d_base = _exact_split(n_m, f, xp=xp)
    n_m_new = n_m_base + dn_mis
    n_d_new = n_d_base - dn_mis
    pos_cell_ok = xp.all(xp.isfinite(n_m_new) & (n_m_new > 0.0)) & xp.all(
        xp.isfinite(n_d_new) & (n_d_new > 0.0)
    )
    valid = valid & pos_cell_ok

    # Exact cancellation-free Delta F_cell,unmix (bitwise 0.0 when a == f)
    df_cell_raw, mag_cell_raw = _unmixing_work_pJ(n_m_base, n_d_base, dn_mis, p.temperature, xp=xp)
    df_cell_unmix = xp.where(is_sym, 0.0, df_cell_raw)
    mag_cell_unmix = xp.where(is_sym, 0.0, mag_cell_raw)

    dn_m = (n_m_new - p.amount_reference[:, safe_m]) - state.amount_increment[:, safe_m]
    dn_d = (n_d_new - n_d_ref) - state.amount_increment[:, safe_d]
    amt_inc = _add_col(_add_col(state.amount_increment, safe_m, dn_m, xp=xp), safe_d, dn_d, xp=xp)
    amt_mov = _add_col(_add_col(state.division_moved_fmol, safe_m, dn_m, xp=xp), safe_d, dn_d, xp=xp)

    # ---------------- 4. Exterior plate-charge counter-ion split (grounded finite Phase 2b ports)
    o_m = p.division_cell_outside_slot[safe_m]
    o_d = p.division_cell_outside_slot[safe_d]
    has_excl_out = (o_m >= 0) & (o_d >= 0) & (o_m != o_d)
    safe_om = xp.where(o_m >= 0, o_m, 0)
    safe_od = xp.where(o_d >= 0, o_d, 0)

    ext_inc = state.extracellular_amount_increment
    ext_mov = state.division_ext_moved_fmol
    df_ext_ci = xp.asarray(0.0, dtype=xp.float64)
    mag_ext_ci = xp.asarray(0.0, dtype=xp.float64)

    need_ext_plate = has_excl_out & (xp.abs(q_m) > 1e-30)
    if include_ext_plate_split:
        valid = valid & xp.where(need_ext_plate, p.division_has_counter_ion, True)
        do_ci = has_excl_out & p.division_has_counter_ion & (q_m != 0.0)
        ci_row = p.division_counter_ion_row
        ci_z = p.division_counter_ion_valence
        delta_ci = xp.where(do_ci, -(1.0 - a) * q_m / (ci_z * CHARGE_PER_FMOL), 0.0)

        n_ci_om = p.extracellular_amount_reference[ci_row, safe_om] + ext_inc[ci_row, safe_om]
        n_ci_od = p.extracellular_amount_reference[ci_row, safe_od] + ext_inc[ci_row, safe_od]
        n_ci_om_new = n_ci_om - delta_ci
        n_ci_od_new = n_ci_od + delta_ci
        ci_pos_ok = xp.where(
            do_ci,
            xp.isfinite(n_ci_om_new)
            & (n_ci_om_new > 0.0)
            & xp.isfinite(n_ci_od_new)
            & (n_ci_od_new > 0.0),
            True,
        )
        valid = valid & ci_pos_ok
        safe_om_0 = xp.where(do_ci & (n_ci_om > 0.0), n_ci_om, 1.0)
        safe_om_1 = xp.where(do_ci & (n_ci_om_new > 0.0), n_ci_om_new, 1.0)
        safe_od_0 = xp.where(do_ci & (n_ci_od > 0.0), n_ci_od, 1.0)
        safe_od_1 = xp.where(do_ci & (n_ci_od_new > 0.0), n_ci_od_new, 1.0)
        v_om = p.extracellular_volume[safe_om]
        v_od = p.extracellular_volume[safe_od]
        df_ext_ci = xp.where(
            do_ci,
            cg.ideal_dF_endpoints_pJ(safe_om_0, safe_om_1, v_om, p.temperature, xp=xp)
            + cg.ideal_dF_endpoints_pJ(safe_od_0, safe_od_1, v_od, p.temperature, xp=xp),
            0.0,
        )
        mag_ext_ci = xp.where(
            do_ci,
            cg.ideal_dF_endpoints_magnitude_pJ(safe_om_0, safe_om_1, v_om, p.temperature, xp=xp)
            + cg.ideal_dF_endpoints_magnitude_pJ(safe_od_0, safe_od_1, v_od, p.temperature, xp=xp),
            0.0,
        )
        ext_inc = _add_2d(_add_2d(ext_inc, ci_row, safe_om, -delta_ci, xp=xp), ci_row, safe_od, delta_ci, xp=xp)
        ext_mov = _add_2d(_add_2d(ext_mov, ci_row, safe_om, -delta_ci, xp=xp), ci_row, safe_od, delta_ci, xp=xp)

    # Book exact signed external split work on mother slot (H_div = 0.0)
    w_split_ev = df_cell_unmix + df_ext_ci
    mag_ev = mag_cell_unmix + mag_ext_ci
    valid = valid & xp.isfinite(w_split_ev) & xp.isfinite(mag_ev)
    work_arr = _add_1d(state.division_split_work_pJ, safe_m, w_split_ev, xp=xp)
    mag_arr = _add_1d(state.division_energy_magnitude_pJ, safe_m, mag_ev, xp=xp)

    # ---------------- 5. Awaken dormant cell & exclusive outside port monotonically (0 -> 1)
    act_c_new = _set_1d(state.division_active_cell_mask, safe_d, xp.asarray(1, dtype=xp.int64), xp=xp)
    act_o_new = _set_1d(
        state.division_active_outside_mask,
        safe_od,
        xp.where(has_excl_out, xp.asarray(1, dtype=xp.int64), state.division_active_outside_mask[safe_od]),
        xp=xp,
    )
    ev_cnt = _add_1d(
        _add_1d(state.division_event_count, safe_m, xp.asarray(1, dtype=xp.int64), xp=xp),
        safe_d,
        xp.asarray(1, dtype=xp.int64),
        xp=xp,
    )

    updates = dict(
        division_active_cell_mask=act_c_new,
        division_active_outside_mask=act_o_new,
        amount_increment=amt_inc,
        extracellular_amount_increment=ext_inc,
        growth_volume_increment_pL=v_inc,
        membrane_area_increment_m2=area_inc,
        membrane_capacitance_increment_F=cap_inc,
        population_abundance_increment=u_inc,
        channel_gate=ch_gate,
        division_moved_fmol=amt_mov,
        division_ext_moved_fmol=ext_mov,
        division_fixed_charge_increment_C=fix_inc,
        division_volume_moved_pL=v_mov,
        division_area_moved_m2=area_mov,
        division_capacitance_moved_F=cap_mov,
        division_units_moved=u_mov,
        division_split_work_pJ=work_arr,
        division_energy_magnitude_pJ=mag_arr,
        division_event_count=ev_cnt,
    )

    # ---------------- 6. Transporter cycle_population & cycle_rotor splits (static variants)
    if "division_cycle_capacity_increment_fmol_s" in type(state)._fields:
        k_inc = state.division_cycle_capacity_increment_fmol_s
        t_cell = p.division_cell_transporters.shape[1]
        for j in range(t_cell):
            tm = p.division_cell_transporters[safe_m, j]
            td = p.division_cell_transporters[safe_d, j]
            t_ok_j = (
                p.division_cell_transporter_mask[safe_m, j]
                & p.division_cell_transporter_mask[safe_d, j]
            )
            valid = valid & (
                p.division_cell_transporter_mask[safe_m, j]
                == p.division_cell_transporter_mask[safe_d, j]
            )
            k_m = p.cycle_capacity_fmol_s[tm] + k_inc[tm]
            k_m_new, k_d_new = _exact_split(k_m, a, xp=xp)
            dk_m = xp.where(t_ok_j, (k_m_new - p.cycle_capacity_fmol_s[tm]) - k_inc[tm], 0.0)
            dk_d = xp.where(t_ok_j, (k_d_new - p.cycle_capacity_fmol_s[td]) - k_inc[td], 0.0)
            k_inc = _add_1d(_add_1d(k_inc, tm, dk_m, xp=xp), td, dk_d, xp=xp)
            valid = valid & xp.where(t_ok_j, (k_m_new >= 0.0) & (k_d_new >= 0.0), True)
        updates["division_cycle_capacity_increment_fmol_s"] = k_inc

    if "division_rotor_count_increment" in type(state)._fields:
        rc_inc = state.division_rotor_count_increment
        r_off = state.division_rotor_turns_offset_rad
        r_ang = state.rotor_angle_rad
        cycles_before = _turning_cycles_for_rotor(state, p, xp=xp)
        scale_old_all = _current_rotor_scale(state, p, xp=xp)
        w_cell = p.division_cell_rotors.shape[1]
        for j in range(w_cell):
            wm = p.division_cell_rotors[safe_m, j]
            wd = p.division_cell_rotors[safe_d, j]
            w_ok_j = (
                p.division_cell_rotor_mask[safe_m, j] & p.division_cell_rotor_mask[safe_d, j]
            )
            valid = valid & (
                p.division_cell_rotor_mask[safe_m, j] == p.division_cell_rotor_mask[safe_d, j]
            )
            nr_m = p.rotor_count[wm] + rc_inc[wm]
            # Continuous vs exact integer split
            nr_m_cont, nr_d_cont = _exact_split(nr_m, rf, xp=xp)
            nr_m_round = xp.rint(nr_m)
            is_int_m = xp.abs(nr_m - nr_m_round) <= 1e-9
            nr_m_int = _exact_product_floor(nr_m_round, rf, xp=xp)
            nr_d_int = nr_m_round - nr_m_int

            use_int = p.division_rotor_split_integer
            nr_m_new = xp.where(use_int, nr_m_int, nr_m_cont)
            nr_d_new = xp.where(use_int, nr_d_int, nr_d_cont)

            int_ok = xp.where(use_int, is_int_m & (nr_m_round >= 0.0), True)
            pos_both = (nr_m_new > 0.0) & (nr_d_new > 0.0)
            nonneg_both = (nr_m_new >= 0.0) & (nr_d_new >= 0.0)
            motile_ok = xp.where(p.division_allow_nonmotile_daughter, nonneg_both, pos_both)
            valid = valid & xp.where(w_ok_j, int_ok & motile_ok, True)

            drc_m = xp.where(w_ok_j, (nr_m_new - p.rotor_count[wm]) - rc_inc[wm], 0.0)
            drc_d = xp.where(w_ok_j, (nr_d_new - p.rotor_count[wd]) - rc_inc[wd], 0.0)
            rc_inc = _add_1d(_add_1d(rc_inc, wm, drc_m, xp=xp), wd, drc_d, xp=xp)
            # Reset newly awakened daughter cumulative angle to 0.0
            r_ang = _set_1d(r_ang, wd, xp.where(w_ok_j, 0.0, r_ang[wd]), xp=xp)

            # Update rotor_turns ledger offset on mother slot wm for scale change s_old -> s_new
            if p.cycle_turns.shape[0]:
                pop_wm = p.rotor_population[wm]
                theta_wm = p.cycle_step_angle[pop_wm]
                s_old_wm = scale_old_all[pop_wm]
                safe_nr_m_new = xp.where(nr_m_new > 0.0, nr_m_new, 1.0)
                s_new_wm = xp.where(nr_m_new > 0.0, rotor_law.N_PER_FMOL / safe_nr_m_new, 0.0)
                d_off_wm = xp.where(
                    w_ok_j & p.rotor_turned[wm],
                    theta_wm * (s_old_wm - s_new_wm) * cycles_before[wm],
                    0.0,
                )
                r_off = _add_1d(r_off, wm, d_off_wm, xp=xp)

        updates["division_rotor_count_increment"] = rc_inc
        updates["division_rotor_turns_offset_rad"] = r_off
        updates["rotor_angle_rad"] = r_ang

    candidate = state._replace(**updates)
    apply_now = do_div & valid
    out_state = type(state)(
        *(xp.where(apply_now, new, old) for new, old in zip(candidate, state, strict=True))
    )
    out_valid = xp.where(do_div, valid, True)
    return out_state, xp.asarray(out_valid, dtype=bool)


def apply_events(state, control, p, *, xp, view=None):
    """Apply all due scheduled division events at the start of a step (compile_count == 1)."""
    d_cnt = p.division_dormant_cells.shape[0]
    if d_cnt == 0:
        return state, xp.asarray(True)

    due = control.division_due
    mothers = control.division_mother_slot
    f_arr = control.division_volume_fraction
    a_arr = control.division_area_fraction
    rf_arr = control.division_rotor_fraction
    daughters = p.division_dormant_cells

    if xp is np:
        cur = state
        ok_all = True
        for k in range(d_cnt):
            d_k = int(daughters[k])
            fire_k = bool(due[k] > 0.5) and (int(cur.division_active_cell_mask[d_k]) == 0)
            if not fire_k:
                continue
            payload = DivisionEventPayload(
                mother_idx=int(mothers[k]),
                daughter_idx=d_k,
                volume_fraction=float(f_arr[k]),
                area_fraction=float(a_arr[k]),
                rotor_fraction=float(rf_arr[k]),
                do_divide=True,
            )
            cur, ok_k = apply_division_event(cur, p, payload, xp=np, view=view)
            ok_all = ok_all and bool(ok_k)
        return cur, np.asarray(ok_all, dtype=bool)

    import jax

    def body(carry, inputs):
        cur, ok_so_far = carry
        due_k, m_k, d_k, f_k, a_k, rf_k = inputs
        fire_k = (due_k > 0.5) & (cur.division_active_cell_mask[d_k] == 0)

        def do_one(s):
            payload = DivisionEventPayload(
                mother_idx=m_k,
                daughter_idx=d_k,
                volume_fraction=f_k,
                area_fraction=a_k,
                rotor_fraction=rf_k,
                do_divide=xp.asarray(True),
            )
            return apply_division_event(s, p, payload, xp=xp, view=view)

        nxt, ok_k = jax.lax.cond(
            fire_k,
            do_one,
            lambda s: (s, xp.asarray(True)),
            cur,
        )
        return (nxt, ok_so_far & ok_k), None

    (out_state, ok_all), _ = jax.lax.scan(
        body,
        (state, xp.asarray(True)),
        (due, mothers, daughters, f_arr, a_arr, rf_arr),
    )
    return out_state, ok_all


# ------------------------------------------------------------------ domain & ledger helpers


def own_valid(state, p, *, xp):
    act_c = state.division_active_cell_mask
    act_o = state.division_active_outside_mask
    ok = xp.all((act_c == 0) | (act_c == 1)) & xp.all((act_o == 0) | (act_o == 1))
    # Monotonic awakening: initially active slots never close, undeclared padding stays 0.
    ok &= xp.all(xp.where(p.division_initial_active_cells, act_c == 1, True))
    ok &= xp.all(xp.where(p.active, True, act_c == 0))
    ok &= xp.all(xp.where(p.division_initial_active_outside, act_o == 1, True))
    ok &= xp.all(xp.where(p.outside_active, True, act_o == 0))
    ok &= xp.all(state.division_event_count >= 0)
    for name in (
        "division_moved_fmol",
        "division_ext_moved_fmol",
        "division_fixed_charge_increment_C",
        "division_volume_moved_pL",
        "division_area_moved_m2",
        "division_capacitance_moved_F",
        "division_units_moved",
        "division_split_work_pJ",
        "division_energy_magnitude_pJ",
    ):
        ok &= xp.all(xp.isfinite(getattr(state, name)))
    ok &= xp.all(state.division_energy_magnitude_pJ >= 0.0)
    if (
        hasattr(p, "growth_cell")
        and hasattr(p, "growth_area_coupling")
        and hasattr(p, "growth_radius_m")
        and "growth_volume_increment_pL" in type(state)._fields
    ):
        rod_code = cell_growth.AREA_COUPLING_CODES[cell_growth.AREA_COUPLING_ROD]
        is_live_rod = (act_c > 0) & p.growth_cell & (p.growth_area_coupling == rod_code)
        v_cur = p.volume + state.growth_volume_increment_pL
        ok &= xp.all(xp.where(is_live_rod, _rod_volume_ok(v_cur, p.growth_radius_m, xp=xp), True))
    if "division_cycle_capacity_increment_fmol_s" in type(state)._fields:
        k_cur = p.cycle_capacity_fmol_s + state.division_cycle_capacity_increment_fmol_s
        ok &= xp.all(xp.isfinite(k_cur) & (k_cur >= 0.0))
    if "division_rotor_count_increment" in type(state)._fields:
        rc_cur = p.rotor_count + state.division_rotor_count_increment
        ok &= xp.all(xp.isfinite(rc_cur) & (rc_cur >= 0.0))
        ok &= xp.all(xp.isfinite(state.division_rotor_turns_offset_rad))
    return ok


def _awakened_masks(row, p, *, xp):
    act_c = row.division_active_cell_mask > 0
    awakened_cell = act_c & (~p.division_initial_active_cells)
    awakened_patch = awakened_cell[p.membrane_cell] & p.membrane_active
    awakened_ch = awakened_patch[p.channel_membranes] & p.channel_active
    return awakened_cell, awakened_patch, awakened_ch


def _own_ledgers_and_magnitudes(row, p, *, xp):
    awakened_cell, awakened_patch, awakened_ch = _awakened_masks(row, p, xp=xp)

    # 1. Physical material conservation across intracellular & exterior splits [S] (fmol)
    cell_ref_awakened = xp.where(awakened_cell[None, :], p.amount_reference, 0.0)
    mat_res = (
        entity_sum(row.division_moved_fmol, axis=1, xp=xp)
        + entity_sum(cell_ref_awakened, axis=1, xp=xp)
        + entity_sum(row.division_ext_moved_fmol, axis=1, xp=xp)
    )
    mat_mag = (
        entity_sum(xp.abs(row.division_moved_fmol), axis=1, xp=xp)
        + entity_sum(xp.abs(cell_ref_awakened), axis=1, xp=xp)
        + entity_sum(xp.abs(row.division_ext_moved_fmol), axis=1, xp=xp)
    )

    # 2. Normalized dimensionless geometry & unit conservation [4]: (V, A, C, N_units)
    v_ref_aw = xp.where(awakened_cell, p.volume, 0.0)
    v_scale = xp.maximum(entity_sum(xp.where(p.active, p.volume, 0.0), axis=None, xp=xp), 1.0)
    v_res = (entity_sum(row.division_volume_moved_pL, axis=None, xp=xp) + entity_sum(v_ref_aw, axis=None, xp=xp)) / v_scale
    v_mag = (
        entity_sum(xp.abs(row.division_volume_moved_pL), axis=None, xp=xp)
        + entity_sum(xp.abs(v_ref_aw), axis=None, xp=xp)
    ) / v_scale

    a_ref_aw = xp.where(awakened_patch, p.membrane_area, 0.0)
    a_scale = xp.maximum(
        entity_sum(xp.where(p.membrane_active, p.membrane_area, 0.0), axis=None, xp=xp), 1e-30
    )
    a_res = (entity_sum(row.division_area_moved_m2, axis=None, xp=xp) + entity_sum(a_ref_aw, axis=None, xp=xp)) / a_scale
    a_mag = (
        entity_sum(xp.abs(row.division_area_moved_m2), axis=None, xp=xp)
        + entity_sum(xp.abs(a_ref_aw), axis=None, xp=xp)
    ) / a_scale

    c_ref_aw = xp.where(awakened_patch, p.membrane_capacitance, 0.0)
    c_scale = xp.maximum(
        entity_sum(xp.where(p.membrane_active, p.membrane_capacitance, 0.0), axis=None, xp=xp),
        1e-30,
    )
    c_res = (
        entity_sum(row.division_capacitance_moved_F, axis=None, xp=xp)
        + entity_sum(c_ref_aw, axis=None, xp=xp)
    ) / c_scale
    c_mag = (
        entity_sum(xp.abs(row.division_capacitance_moved_F), axis=None, xp=xp)
        + entity_sum(xp.abs(c_ref_aw), axis=None, xp=xp)
    ) / c_scale

    u_decl = (
        p.channel_abundance
        * p.membrane_area[p.channel_membranes]
        * p.population_reference_density_per_m2
    )
    u_ref_aw = xp.where(awakened_ch, u_decl, 0.0)
    u_scale = xp.maximum(
        entity_sum(xp.where(p.channel_active, u_decl, 0.0), axis=None, xp=xp), 1.0
    )
    u_res = (entity_sum(row.division_units_moved, axis=None, xp=xp) + entity_sum(u_ref_aw, axis=None, xp=xp)) / u_scale
    u_mag = (
        entity_sum(xp.abs(row.division_units_moved), axis=None, xp=xp)
        + entity_sum(xp.abs(u_ref_aw), axis=None, xp=xp)
    ) / u_scale

    geom_res = xp.stack((v_res, a_res, c_res, u_res))
    geom_mag = xp.stack((v_mag, a_mag, c_mag, u_mag))
    return (
        dict(division_material_split=mat_res, division_geometry_split=geom_res),
        (mat_mag, geom_mag),
    )


def _charge_ledger_offset(row, p, *, xp):
    """Immobile fixed-charge offset scattered onto each active cell's grounded finite outside node."""
    n = p.active.shape[0]
    o = p.outside_active.shape[0]
    slots = p.division_cell_outside_slot
    has_out = (slots >= 0) & (row.division_active_cell_mask > 0)
    safe_slots = xp.where(has_out, slots, 0)
    vals = xp.where(has_out, row.division_fixed_charge_increment_C, 0.0)
    out_adj = scatter(vals, xp.zeros(o, dtype=xp.float64), (safe_slots,), xp=xp)
    return xp.concatenate((xp.zeros(n, dtype=xp.float64), out_adj))


# ------------------------------------------------------------------ operator classes


class MovingSlotDivision(Operator):
    LAW_ID = LAW_ID
    STEP_ID = STEP_ID
    EVENT = True
    SPLIT = False
    PROCESS = False
    BOOKS_AT_VIEW = True
    CLOSES = ("active", "outside_active")
    RETIRES = False
    REQUIRES = (membrane_state.LAW_ID, cell_growth.LAW_ID)
    REQUIRES_KINDS = ()
    STATE_AXES = STATE_AXES
    STATE_DTYPES = {k: np.int64 for k in INTEGER_FIELDS}
    WORK_FIELDS = ("division_split_work_pJ",)
    HEAT_FIELDS = ()
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = CONTROL_FIELDS
    EXPERIMENT_KEYS = (EVENTS_KEY,)
    VIEW_FIELDS = ("initial_cell_charge_C",)
    VIEW_CHANGES = {
        "active": Change("and", "event"),
        "outside_active": Change("and", "event"),
        "initial_cell_charge_C": Change("replace", "event"),
    }
    ENTITY_WRITES = {
        "amount_increment": ("division_moved_fmol",),
        "extracellular_amount_increment": ("division_ext_moved_fmol",),
        "growth_volume_increment_pL": ("division_volume_moved_pL",),
        "membrane_area_increment_m2": ("division_area_moved_m2",),
        "membrane_capacitance_increment_F": ("division_capacitance_moved_F",),
        "population_abundance_increment": ("division_units_moved",),
    }
    STATE_RESETS = ("channel_gate",)
    LEDGERS = LEDGERS
    LEDGER_DIAGNOSTICS = LEDGER_DIAGNOSTICS
    LEDGER_MESSAGE = LEDGER_MESSAGE
    UNITS = UNITS
    RECORD_KINDS = RECORD_KINDS
    VIEW_LAYERS = (
        {
            "id": "moving_slot_division",
            "label": "Option-2 moving-slot cell division",
            "representation": "simulated",
        },
    )

    _HAS_TRANSPORTERS = False
    _HAS_ROTORS = False

    # ------------------------------------------------------------ run view metadata

    def view_events(self, spec, declaration, schedule):
        layer = self.VIEW_LAYERS[0]["id"]
        return tuple(
            dict(
                time=float(ev.time),
                kind="cell_division",
                layer=layer,
                at={"cell": ev.mother},
                label=f"{ev.mother} divides into ({ev.mother}, {ev.daughter}) f={ev.volume_fraction:.4g} a={ev.area_fraction:.4g}",
            )
            for ev in schedule
        )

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
        return tuple(sorted({ev.time for ev in schedule}))

    def value_at(self, schedule, time):
        return tuple(ev for ev in schedule if ev.time <= time)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        d_cnt = len(declaration.dormant_cells)
        n_rec = len(records)
        cells = [c.id for c in spec.model.cells]
        d_pos = {cid: i for i, cid in enumerate(declaration.dormant_cells)}
        due = np.zeros((n_rec, d_cnt), dtype=np.float64)
        mothers = np.zeros((n_rec, d_cnt), dtype=np.int64)
        f_arr = np.full((n_rec, d_cnt), 0.5, dtype=np.float64)
        a_arr = np.full((n_rec, d_cnt), 0.5, dtype=np.float64)
        rf_arr = np.full((n_rec, d_cnt), 0.5, dtype=np.float64)
        for i, rec in enumerate(records):
            for ev in rec:
                k = d_pos[ev.daughter]
                due[i, k] = 1.0
                mothers[i, k] = cells.index(ev.mother)
                f_arr[i, k] = ev.volume_fraction
                a_arr[i, k] = ev.area_fraction
                rf_arr[i, k] = ev.rotor_fraction
        return due[indices], mothers[indices], f_arr[indices], a_arr[indices], rf_arr[indices]

    def check_definition(self, spec, declaration, schedule, model):
        check_definition(spec, declaration, schedule, model)

    def bind_check_steps(self, spec, declaration, schedule, model):
        refuse_attached(spec)

        def check(steps):
            del steps
            refuse_attached(spec)

        return check

    def check_steps(self, spec, declaration, schedule, steps, controls, model):
        self.bind_check_steps(spec, declaration, schedule, model)(steps)

    def living_intervals(self, spec, declaration, schedule):
        end = float(spec.experiment.end_time)
        dormant = set(declaration.dormant_cells)
        birth = {ev.daughter: float(ev.time) for ev in schedule}
        out = {}
        for c in spec.model.cells:
            if c.id not in dormant:
                out[c.id] = (0.0, end)
            elif c.id in birth:
                out[c.id] = (birth[c.id], end)
        return out

    def batch_signature(self, declaration):
        return (
            LAW_ID,
            len(declaration.dormant_cells),
            declaration.rotor_split_mode,
            declaration.allow_nonmotile_daughter,
            self._HAS_TRANSPORTERS,
            self._HAS_ROTORS,
        )

    def working_size(self, spec):
        x = spec.execution
        s = len(spec.model.species_ids)
        return 4 * s * (x.capacity + x.extracellular_capacity) + 12 * (
            x.capacity + x.membrane_capacity + x.channel_capacity
        )

    def summary(self, spec, declaration, schedule, history):
        last_act = np.asarray(history.division_active_cell_mask)[-1]
        last_work = np.asarray(history.division_split_work_pJ)[-1]
        last_cnt = np.asarray(history.division_event_count)[-1]
        cells = [c.id for c in spec.model.cells]
        return {
            "moving_slot_division_law": LAW_ID,
            "moving_slot_division_step": STEP_ID,
            "moving_slot_division_dormant_cells": list(declaration.dormant_cells),
            "moving_slot_division_rotor_split_mode": declaration.rotor_split_mode,
            "moving_slot_division_events_count": len(schedule),
            "moving_slot_division_final_active_cells": [
                cid for i, cid in enumerate(cells) if int(last_act[i]) > 0
            ],
            "moving_slot_division_split_work_pJ": {
                cid: float(last_work[i]) for i, cid in enumerate(cells)
            },
            "moving_slot_division_event_counts": {
                cid: int(last_cnt[i]) for i, cid in enumerate(cells)
            },
        }

    # ------------------------------------------------------------ binding & view

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(
            spec,
            declaration,
            inner_layout,
            has_transporters=self._HAS_TRANSPORTERS,
            has_rotors=self._HAS_ROTORS,
            schedule=schedule,
        )

    def closures(self, state, p, q, *, xp):
        return dict(
            active=state.division_active_cell_mask > 0,
            outside_active=state.division_active_outside_mask > 0,
        )

    def view(self, state, p, q, *, xp):
        return dict(
            initial_cell_charge_C=p.initial_cell_charge_C + state.division_fixed_charge_increment_C,
        )

    # ------------------------------------------------------------ step parts

    def event(self, state, control, p, *, xp, view=None):
        return apply_events(state, control, p, xp=xp, view=view)

    def control_valid(self, control, p, *, xp):
        due = control.division_due
        mothers = control.division_mother_slot
        f = control.division_volume_fraction
        a = control.division_area_fraction
        rf = control.division_rotor_fraction
        n_cells = p.active.shape[0]
        ok = xp.all(xp.isfinite(due) & ((due == 0.0) | (due == 1.0)))
        ok &= xp.all((mothers >= 0) & (mothers < n_cells))
        ok &= xp.all(xp.isfinite(f) & (f > 0.0) & (f < 1.0))
        ok &= xp.all(xp.isfinite(a) & (a > 0.0) & (a < 1.0))
        ok &= xp.all(xp.isfinite(rf) & (rf >= 0.0) & (rf <= 1.0))
        return ok

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        result["local"] = result["local"] - row.division_moved_fmol
        if OUTSIDE_PAIR_KEY in result:
            add_outside_term(result, row.division_ext_moved_fmol, xp=xp, sign=-1)
        else:
            result["outside"] = result["outside"] - row.division_ext_moved_fmol
        add_total_term(result, row.division_moved_fmol, xp=xp, sign=-1)
        add_total_term(result, row.division_ext_moved_fmol, xp=xp, sign=-1)
        if "charge" in result:
            result["charge"] = result["charge"] - _charge_ledger_offset(row, p, xp=xp)
        awakened_cell, _, _ = _awakened_masks(row, p, xp=xp)
        anchor_offset = entity_sum(
            xp.where(awakened_cell, p.division_anchor_energy_pJ, 0.0), axis=None, xp=xp
        )
        split_work = entity_sum(row.division_split_work_pJ, axis=None, xp=xp)
        result["energy"] = result["energy"] + anchor_offset - split_work
        own, _ = _own_ledgers_and_magnitudes(row, p, xp=xp)
        return result, own

    def own_ledgers(self, row, p, *, xp):
        return _own_ledgers_and_magnitudes(row, p, xp=xp)[0]

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        mov_abs = xp.abs(row.division_moved_fmol)
        ext_abs = xp.abs(row.division_ext_moved_fmol)
        magnitudes[0] = magnitudes[0] + mov_abs
        magnitudes[1] = magnitudes[1] + ext_abs
        magnitudes[2] = (
            magnitudes[2]
            + entity_sum(mov_abs, axis=1, xp=xp)
            + entity_sum(ext_abs, axis=1, xp=xp)
        )
        q_abs = xp.abs(_charge_ledger_offset(row, p, xp=xp))
        magnitudes[3] = q_abs if magnitudes[3] is None else magnitudes[3] + q_abs
        awakened_cell, _, _ = _awakened_masks(row, p, xp=xp)
        e_mag = entity_sum(
            xp.abs(xp.where(awakened_cell, p.division_anchor_energy_pJ, 0.0)), axis=None, xp=xp
        ) + entity_sum(
            xp.abs(row.division_split_work_pJ) + row.division_energy_magnitude_pJ, axis=None, xp=xp
        )
        magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
        return magnitudes

    def own_magnitudes(self, row, p, *, xp):
        return _own_ledgers_and_magnitudes(row, p, xp=xp)[1]

    def own_bounds(self, magnitudes, steps):
        rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
        mat_mag, geom_mag = magnitudes
        return (
            MATERIAL_FLOOR_FMOL + rounding * mat_mag,
            GEOMETRY_FLOOR + rounding * geom_mag,
        )

    def external_ledger_terms(self, ledgers, row, p, *, xp):
        out = dict(ledgers)
        if "growth_volume" in out:
            out["growth_volume"] = out["growth_volume"] - row.division_volume_moved_pL
        if "membrane_area_entity" in out:
            out["membrane_area_entity"] = out["membrane_area_entity"] - row.division_area_moved_m2
        if "membrane_capacitance_entity" in out:
            out["membrane_capacitance_entity"] = (
                out["membrane_capacitance_entity"] - row.division_capacitance_moved_F
            )
        if "population_abundance_entity" in out:
            out["population_abundance_entity"] = (
                out["population_abundance_entity"] - row.division_units_moved
            )
        return out

    def external_magnitude_terms(self, magnitudes, row, p, *, xp):
        out = dict(magnitudes)
        if "growth_volume" in out:
            out["growth_volume"] = out["growth_volume"] + xp.abs(row.division_volume_moved_pL)
        if "membrane_area_entity" in out:
            out["membrane_area_entity"] = out["membrane_area_entity"] + xp.abs(
                row.division_area_moved_m2
            )
        if "membrane_capacitance_entity" in out:
            out["membrane_capacitance_entity"] = out["membrane_capacitance_entity"] + xp.abs(
                row.division_capacitance_moved_F
            )
        if "population_abundance_entity" in out:
            out["population_abundance_entity"] = out["population_abundance_entity"] + xp.abs(
                row.division_units_moved
            )
        return out


class TransporterMovingSlotDivision(MovingSlotDivision):
    """Static subclass selected ONLY when cells.kind.transporter@1 (CycleAxis) is declared."""

    REQUIRES_KINDS = (TRANSPORTER_KIND_ID,)
    STATE_AXES = TRANSPORTER_STATE_AXES
    LAYOUT_FIELDS = TRANSPORTER_LAYOUT_FIELDS
    VIEW_FIELDS = ("initial_cell_charge_C", "cycle_capacity_fmol_s")
    VIEW_CHANGES = {
        **MovingSlotDivision.VIEW_CHANGES,
        "cycle_capacity_fmol_s": Change("replace", "event"),
    }
    UNITS = TRANSPORTER_UNITS
    RECORD_KINDS = TRANSPORTER_RECORD_KINDS
    _HAS_TRANSPORTERS = True
    _HAS_ROTORS = False

    def view(self, state, p, q, *, xp):
        out = super().view(state, p, q, xp=xp)
        out["cycle_capacity_fmol_s"] = (
            p.cycle_capacity_fmol_s + state.division_cycle_capacity_increment_fmol_s
        )
        return out


class RotaryMovingSlotDivision(TransporterMovingSlotDivision):
    """Static subclass selected ONLY when cells.kind.transporter@1 declares cycle rotors."""

    STATE_AXES = ROTARY_STATE_AXES
    LAYOUT_FIELDS = ROTARY_LAYOUT_FIELDS
    VIEW_FIELDS = (
        "initial_cell_charge_C",
        "cycle_capacity_fmol_s",
        "rotor_count",
        "rotor_present",
        "cycle_rotor_scale",
    )
    VIEW_CHANGES = {
        **TransporterMovingSlotDivision.VIEW_CHANGES,
        "rotor_count": Change("replace", "event"),
        "rotor_present": Change("replace", "event"),
        "cycle_rotor_scale": Change("replace", "event"),
    }
    STATE_RESETS = ("channel_gate", "rotor_angle_rad")
    UNITS = ROTARY_UNITS
    RECORD_KINDS = ROTARY_RECORD_KINDS
    _HAS_TRANSPORTERS = True
    _HAS_ROTORS = True

    def view(self, state, p, q, *, xp):
        out = super().view(state, p, q, xp=xp)
        rc = p.rotor_count + state.division_rotor_count_increment
        out["rotor_count"] = rc
        out["rotor_present"] = p.rotor_present & (rc > 0.0)
        out["cycle_rotor_scale"] = _current_rotor_scale(state, p, xp=xp)
        return out

    def ledger_terms(self, result, row, p, *, xp):
        result, own = super().ledger_terms(result, row, p, xp=xp)
        if "rotor_turns" in result and "rotor_geared_turn_rad" not in type(row)._fields:
            corr = row.division_rotor_turns_offset_rad
            if p.cycle_turns.shape[0]:
                scale_cur = _current_rotor_scale(row, p, xp=xp)
                pop = p.rotor_population
                cycles_now = _turning_cycles_for_rotor(row, p, xp=xp)
                corr = corr + xp.where(
                    p.rotor_turned,
                    p.cycle_step_angle[pop]
                    * (scale_cur[pop] - p.cycle_rotor_scale[pop])
                    * cycles_now,
                    0.0,
                )
            result["rotor_turns"] = result["rotor_turns"] - corr
        return result, own


MovingSlotDivision.MANIFEST_VARIANTS = (
    TransporterMovingSlotDivision,
    RotaryMovingSlotDivision,
)

OPERATOR = check_declarations(MovingSlotDivision)()
TRANSPORTER_OPERATOR = check_declarations(TransporterMovingSlotDivision)()
ROTARY_OPERATOR = check_declarations(RotaryMovingSlotDivision)()


def variant_key(model):
    """Static variant key for pump_composite._implementation caching: 'rotary', 'transporter',
    or None (base / not declared)."""
    if not any(getattr(d, "law", None) == LAW_ID for d in getattr(model, "operators", ())):
        return None
    has_t, has_r = _uses_transporter_axis(model)
    if has_r:
        return "rotary"
    if has_t:
        return "transporter"
    return None


def operator_for(model):
    """Static dispatch between base, transporter, and rotary division variants."""
    has_t, has_r = _uses_transporter_axis(model)
    if has_r:
        return ROTARY_OPERATOR
    if has_t:
        return TRANSPORTER_OPERATOR
    return OPERATOR
