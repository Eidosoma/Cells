"""Operator cells.operator.cell_growth@1: continuous cell volume and membrane growth.

Design specification: docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md §2.2–§2.6.

Per Strang half-step h on each live declared growing cell i with non-negative volume rate
r_{V,i} >= 0 (pL/s) and optional explicit area rate r_{A,i} >= 0 (m^2/s):
* Cell volume expands by dV_i = r_{V,i} * h >= 0 (zeroed on inactive slots ~view.active),
  providing VIEW_FIELDS = ("volume",).
* Cell membrane area expands by dA_i >= 0 according to the cell's declared area_coupling:
  - "rod_constant_radius": exact dA_i = (2 / R_i) * (1e-15 * dV_i), dL_i = (1e-15 * dV_i) / (pi R_i^2);
  - "isotropic_sphere": exact cancellation-free
    dA_i = (36 pi)^(1/3) 10^-10 V_i^(2/3) expm1((2/3) log1p(dV_i / V_i));
  - "explicit": dA_i = r_{A,i} * h.
  dA_i is distributed across the cell's declared patches by area_fraction, writing
  membrane_area_increment_m2, membrane_capacitance_increment_F (dC_k = c_{m,k} dA_k), and
  optional population_abundance_increment (dN_j = rho_j dA_k) into
  cells.operator.membrane_entity_state@1 via ENTITY_WRITES.
* Exact buffered/unbuffered chemical dilution work is computed via
  cells.numerics.buffered_volume_gauge.buffered_volume_change_pJ:
  - half-step work: growth_volume_work_pJ += Psi_cell(n_i; V_old -> V_new);
  - composite energy ledger bridge: +Psi_cell(n_i(t); V_{i,0} -> V_i(t)), telescoping
    @3 balances + proton_buffer.ledger_terms + cell_growth.ledger_terms identically to
    F_eq(n(t), V(t)) - F_eq(n_0, V_0) with zero edits to @3 or proton_buffer.py.
* Exact fixed-charge electrostatic capacitance relaxation energy
  H_cap = (1/2) sum_k [C_k (V'_k - V_k)^2 + dC_k (V'_k)^2] >= 0 is booked either as:
  - Mode 1 ("dissipated_heat", default, matching cells.operator.scheduled_membrane_insertion@2):
    monotone non-negative heat in growth_cap_dissipated_energy_pJ (exposed also via readout
    growth_cap_heat_pJ), zero cap work;
  - Mode 2 ("electromechanical_work"): reversible signed work W_cap = -H_cap <= 0 in
    growth_cap_work_pJ, zero cap heat.
  Held baths supply image charge booked in electrode_charge_transferred_C and electrode_work_pJ;
  grounded finite continuum ports (reservoir=False, gauge=True) book 0.0 C electrode charge and
  strictly conserve Q_c + Q_o = 0.
* When composed with cells.operator.continuum_field_exchange@1, enforces the dilute-suspension
  validity cap max_dilute_volume_fraction (default 0.10) on local voxel volume fraction
  phi_vol(v, t) = V_vox^-1 sum_{i active} w_{i,v}(t) V_i(t), failing closed if phi_vol > cap.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.spec_values import identifier, signed_number
from cells.definitions.specs import ConfigError, _fields, _number
from cells.execution.row_checks import GPU_DETERMINISTIC_FLAG, has_gpu_deterministic_ops_flag
from cells.laws.reactions import rapid_binding as rb
from cells.models import pump_composite_adapter as adapter
from cells.models import surface_pump as first
from cells.models import surface_tissue as tissue
from cells.numerics import buffered_volume_gauge as bvg
from cells.numerics import surface_field as field
from cells.numerics.compensated_sum import pair_add, two_sum
from cells.numerics.extracellular_field import scatter
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import membrane_insertion as insertion_v1
from cells.operators import membrane_state
from cells.operators.contract import Operator

LAW_ID = "cells.operator.cell_growth@1"
STEP_ID = "exact_volume_area_growth_half_steps@1"
CONTROLS_KEY = "growth_controls"

AREA_COUPLING_EXPLICIT = "explicit"
AREA_COUPLING_ROD = "rod_constant_radius"
AREA_COUPLING_SPHERE = "isotropic_sphere"
AREA_COUPLINGS = (AREA_COUPLING_EXPLICIT, AREA_COUPLING_ROD, AREA_COUPLING_SPHERE)
AREA_COUPLING_CODES = {
    AREA_COUPLING_EXPLICIT: 0,
    AREA_COUPLING_ROD: 1,
    AREA_COUPLING_SPHERE: 2,
}

CAP_MODE_HEAT = "dissipated_heat"
CAP_MODE_WORK = "electromechanical_work"
CAP_MODES = (CAP_MODE_HEAT, CAP_MODE_WORK)
CAP_MODE_CODES = {CAP_MODE_HEAT: 0, CAP_MODE_WORK: 1}

DEFAULT_MAX_DILUTE_VOLUME_FRACTION = 0.10
# (36 * pi)^(1/3) * (10^-15 m^3 / pL)^(2/3) = (36 * pi)^(1/3) * 10^-10 m^2 / pL^(2/3)
SPHERE_AREA_COEFF = float((36.0 * math.pi) ** (1.0 / 3.0) * 1e-10)
_RATIO_ABOVE = insertion_v1.RATIO_ABOVE
_VELTKAMP_SPLIT = 134217729.0  # 2**27 + 1 (exact binary64 Veltkamp splitter)

STATE_AXES = {
    "growth_volume_increment_pL": ["cell_slot"],
    "growth_booked_volume_pL": ["cell_slot"],
    "growth_inserted_area_m2": ["membrane_slot"],
    "growth_inserted_capacitance_F": ["membrane_slot"],
    "growth_inserted_units": ["channel_slot"],
    "growth_image_charge_C": ["extracellular_slot"],
    "growth_volume_work_pJ": ["cell_slot"],
    "growth_cap_dissipated_energy_pJ": ["membrane_slot"],
    "growth_cap_work_pJ": ["membrane_slot"],
    "growth_energy_magnitude_pJ": ["cell_slot"],
    "growth_cap_energy_magnitude_pJ": ["membrane_slot"],
}

LAYOUT_FIELDS = (
    "growth_cell",  # [cell] bool
    "growth_cell_has_patch",  # [cell] bool
    "growth_area_coupling",  # [cell] int64 (0=explicit, 1=rod, 2=sphere)
    "growth_radius_m",  # [cell] float64 (rod radius R; 1.0 elsewhere)
    "growth_initial_length_m",  # [cell] float64 (initial rod length L_0; 0.0 elsewhere)
    "growth_patch",  # [membrane] bool
    "growth_patch_area_fraction",  # [membrane] float64
    "growth_specific_capacitance",  # [membrane] float64 (F/m^2)
    "growth_density",  # [channel] float64 (units/m^2)
    "growth_capacitance_mode",  # scalar int64 (0=dissipated_heat, 1=electromechanical_work)
    "growth_max_dilute_volume_fraction",  # scalar float64
    "growth_port_cell_weights",  # [P, cell] float64 ((0, cell) without continuum field)
    "growth_buf_lig_idx",  # [L] int64
    "growth_buf_bind_idx",  # [B] int64
    "growth_buf_unheld_idx",  # [U] int64
    "growth_buf_nonmember_mask",  # [S, cell] bool
    "growth_buf_cell_mask",  # [cell] bool
    "growth_buf_comp_l",  # [L, L] float64
    "growth_buf_comp_b",  # [L, B] float64
)

CONTROL_FIELDS = ("growth_volume_rate_pL_s", "growth_area_rate_m2_s")
LEDGERS = ("growth_volume",)
LEDGER_DIAGNOSTICS = ("growth_volume_balance_error_pL",)
LEDGER_MESSAGE = "Cell growth volume accounting failed: "
FLOORS = (1e-18,)  # pL

READOUT_COLUMNS = (
    "growth_cell_volume_pL",
    "growth_cell_length_m",
    "growth_cap_heat_pJ",
    "growth_cap_electromechanical_work_equiv_pJ",
    "max_voxel_volume_fraction",
)

OBSERVATION_AXES = {
    "growth_cell_volume_pL": ("cell_slot",),
    "growth_cell_length_m": ("cell_slot",),
    "growth_cap_heat_pJ": ("membrane_slot",),
    "growth_cap_electromechanical_work_equiv_pJ": ("membrane_slot",),
    "max_voxel_volume_fraction": ("growth_summary",),
}

UNITS = {
    "growth_inserted_units": "units",
    "max_voxel_volume_fraction": "1",
}

RECORD_KINDS = {
    "growth_volume_increment_pL": "amount",
    "growth_booked_volume_pL": "cumulative",
    "growth_inserted_area_m2": "cumulative",
    "growth_inserted_capacitance_F": "cumulative",
    "growth_inserted_units": "cumulative",
    "growth_image_charge_C": "cumulative",
    "growth_volume_work_pJ": "cumulative",
    "growth_cap_dissipated_energy_pJ": "cumulative",
    "growth_cap_work_pJ": "cumulative",
    "growth_energy_magnitude_pJ": "cumulative",
    "growth_cap_energy_magnitude_pJ": "cumulative",
    "growth_cell_volume_pL": "level",
    "growth_cell_length_m": "level",
    "growth_cap_heat_pJ": "cumulative",
    "growth_cap_electromechanical_work_equiv_pJ": "cumulative",
    "max_voxel_volume_fraction": "level",
}


# ------------------------------------------------------------------ declaration & schedule types


@dataclass(frozen=True)
class GrowthPatch:
    membrane_id: str
    specific_capacitance_F_per_m2: float
    area_fraction: float = 1.0
    densities: tuple = ()  # ((channel_id, units/m^2), ...)
    explicit_area_fraction: bool = False
    explicit_densities: bool = False


@dataclass(frozen=True)
class GrowingCell:
    cell_id: str
    area_coupling: str
    radius_m: float | None = None
    initial_length_m: float | None = None
    patches: tuple = ()  # (GrowthPatch, ...)
    explicit_initial_length: bool = False


@dataclass(frozen=True)
class CellGrowthDeclaration:
    law: str
    cells: tuple  # (GrowingCell, ...)
    capacitance_accounting: str = CAP_MODE_HEAT
    max_dilute_volume_fraction: float = DEFAULT_MAX_DILUTE_VOLUME_FRACTION
    explicit_capacitance_accounting: bool = False
    explicit_max_dilute_volume_fraction: bool = False


@dataclass(frozen=True)
class GrowthRateChange:
    time: float
    volume_rate_pL_per_s: float
    area_rate_m2_per_s: float = 0.0
    explicit_area_rate: bool = False


@dataclass(frozen=True)
class CellGrowthSchedule:
    cell_id: str
    changes: tuple  # (GrowthRateChange, ...)


# ------------------------------------------------------------------ parsing helpers


def _fields_opt(value, required, name, *, optional=()):
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object")
    allowed = required | set(optional)
    missing = required - value.keys()
    unknown = value.keys() - allowed
    if missing or unknown:
        raise ConfigError(f"{name}: missing={sorted(missing)}, unknown={sorted(unknown)}")
    return value


def _infer_rod_initial_length_m(volume_pL: float, radius_m: float, cell_id: str) -> float:
    """Exact spherocylinder tip-to-tip length L = V/(pi R^2) + (2/3) R from volume and radius."""
    v_m3 = 1e-15 * float(volume_pL)
    sphere_v = (4.0 / 3.0) * math.pi * radius_m**3
    if v_m3 < sphere_v * (1.0 - 1e-9):
        raise ConfigError(
            f"{LAW_ID}: cell {cell_id!r} volume {volume_pL} pL is smaller than a sphere of "
            f"radius {radius_m} m ({sphere_v * 1e15:.6g} pL) for rod_constant_radius"
        )
    length_m = max(2.0 * radius_m, v_m3 / (math.pi * radius_m**2) + (2.0 / 3.0) * radius_m)
    return float(length_m)


def parse_declaration(raw, base) -> CellGrowthDeclaration:
    _fields_opt(
        raw,
        {"law", "cells"},
        f"{LAW_ID} declaration",
        optional={"capacitance_accounting", "max_dilute_volume_fraction"},
    )
    if raw["law"] != LAW_ID:
        raise ConfigError(f"Cell growth requires law {LAW_ID}")
    if "capacitance_accounting" in raw:
        cap_mode = raw["capacitance_accounting"]
        if type(cap_mode) is not str or cap_mode not in CAP_MODES:
            raise ConfigError(
                f"{LAW_ID}: capacitance_accounting {cap_mode!r} must be one of {CAP_MODES}"
            )
        explicit_cap_mode = True
    else:
        cap_mode = CAP_MODE_HEAT
        explicit_cap_mode = False

    if "max_dilute_volume_fraction" in raw:
        max_dilute = _number(
            raw["max_dilute_volume_fraction"], "max_dilute_volume_fraction", positive=True
        )
        if max_dilute > 1.0:
            raise ConfigError(
                f"{LAW_ID}: max_dilute_volume_fraction must lie in (0, 1], got {max_dilute}"
            )
        explicit_max_dilute = True
    else:
        max_dilute = DEFAULT_MAX_DILUTE_VOLUME_FRACTION
        explicit_max_dilute = False

    raw_cells = raw["cells"]
    if type(raw_cells) is not list or not raw_cells:
        raise ConfigError(f"{LAW_ID} declares growing cells in a non-empty list")

    m = base.model
    cell_by_id = {c.id: c for c in m.cells}
    patch_by_id = {p.id: p for p in m.membranes}
    channel_patch = {c.id: c.membrane_id for c in m.channels}
    seen_cells = set()
    seen_patches = set()
    parsed_cells = []

    for entry in raw_cells:
        _fields_opt(
            entry,
            {"cell_id", "area_coupling", "patches"},
            f"{LAW_ID} cell entry",
            optional={"radius_m", "initial_length_m"},
        )
        cid = identifier(entry["cell_id"])
        if cid not in cell_by_id:
            raise ConfigError(f"{LAW_ID}: unknown cell {cid!r}")
        if cid in seen_cells:
            raise ConfigError(f"{LAW_ID}: cell {cid!r} is declared twice")
        seen_cells.add(cid)

        coupling = entry["area_coupling"]
        if type(coupling) is not str or coupling not in AREA_COUPLINGS:
            raise ConfigError(
                f"{LAW_ID}: cell {cid!r} area_coupling {coupling!r} must be one of {AREA_COUPLINGS}"
            )
        if coupling == AREA_COUPLING_ROD:
            if "radius_m" not in entry or entry["radius_m"] is None:
                raise ConfigError(
                    f"{LAW_ID}: cell {cid!r} with area_coupling='rod_constant_radius' requires "
                    "radius_m"
                )
            radius_m = _number(entry["radius_m"], f"{LAW_ID} cell {cid} radius_m", positive=True)
            if "initial_length_m" in entry and entry["initial_length_m"] is not None:
                init_len = _number(
                    entry["initial_length_m"],
                    f"{LAW_ID} cell {cid} initial_length_m",
                    positive=True,
                )
                if init_len < 2.0 * radius_m * (1.0 - 1e-12):
                    raise ConfigError(
                        f"{LAW_ID}: cell {cid!r} initial_length_m ({init_len}) must be >= 2 * "
                        f"radius_m ({2.0 * radius_m})"
                    )
                explicit_len = True
            else:
                init_len = _infer_rod_initial_length_m(cell_by_id[cid].volume_pL, radius_m, cid)
                explicit_len = False
        else:
            if entry.get("radius_m") is not None:
                raise ConfigError(
                    f"{LAW_ID}: cell {cid!r} radius_m is only valid for "
                    "area_coupling='rod_constant_radius'"
                )
            if entry.get("initial_length_m") is not None:
                raise ConfigError(
                    f"{LAW_ID}: cell {cid!r} initial_length_m is only valid for "
                    "area_coupling='rod_constant_radius'"
                )
            radius_m = None
            init_len = None
            explicit_len = False

        raw_patches = entry["patches"]
        if type(raw_patches) is not list:
            raise ConfigError(f"{LAW_ID}: cell {cid!r} patches must be an explicit list")
        if coupling != AREA_COUPLING_EXPLICIT and not raw_patches:
            raise ConfigError(
                f"{LAW_ID}: cell {cid!r} with area_coupling={coupling!r} requires at least one patch"
            )

        cell_patches = []
        for p_entry in raw_patches:
            _fields_opt(
                p_entry,
                {"membrane_id", "specific_capacitance_F_per_m2"},
                f"{LAW_ID} patch entry",
                optional={"area_fraction", "population_densities_per_m2"},
            )
            pid = identifier(p_entry["membrane_id"])
            if pid not in patch_by_id:
                raise ConfigError(f"{LAW_ID}: unknown membrane patch {pid!r}")
            if patch_by_id[pid].inside != cid:
                raise ConfigError(
                    f"{LAW_ID}: membrane patch {pid!r} belongs to {patch_by_id[pid].inside!r}, "
                    f"not {cid!r}"
                )
            if pid in seen_patches:
                raise ConfigError(f"{LAW_ID}: membrane patch {pid!r} is declared twice")
            seen_patches.add(pid)
            cm = _number(
                p_entry["specific_capacitance_F_per_m2"],
                f"{LAW_ID} patch {pid} specific_capacitance_F_per_m2",
                positive=True,
            )
            if "area_fraction" in p_entry:
                frac = _number(
                    p_entry["area_fraction"],
                    f"{LAW_ID} patch {pid} area_fraction",
                    positive=True,
                )
                explicit_frac = True
            else:
                frac = 1.0
                explicit_frac = False
            if "population_densities_per_m2" in p_entry:
                raw_dens = p_entry["population_densities_per_m2"]
                if type(raw_dens) is not dict:
                    raise ConfigError(
                        f"{LAW_ID}: patch {pid!r} population_densities_per_m2 must be an object"
                    )
                dens_rows = []
                for ch_id, rho in raw_dens.items():
                    if channel_patch.get(ch_id) != pid:
                        raise ConfigError(
                            f"{LAW_ID}: population {ch_id!r} is not on membrane patch {pid!r}"
                        )
                    dens_rows.append((ch_id, _number(rho, "inserted population density")))
                densities = tuple(dens_rows)
                explicit_dens = True
            else:
                densities = ()
                explicit_dens = False
            cell_patches.append(
                GrowthPatch(pid, cm, frac, densities, explicit_frac, explicit_dens)
            )

        if cell_patches:
            frac_sum = sum(p.area_fraction for p in cell_patches)
            if abs(frac_sum - 1.0) > 1e-12:
                raise ConfigError(
                    f"{LAW_ID}: cell {cid!r} patch area_fractions must sum to 1.0 (got {frac_sum})"
                )

        parsed_cells.append(
            GrowingCell(
                cell_id=cid,
                area_coupling=coupling,
                radius_m=radius_m,
                initial_length_m=init_len,
                patches=tuple(cell_patches),
                explicit_initial_length=explicit_len,
            )
        )

    return CellGrowthDeclaration(
        law=LAW_ID,
        cells=tuple(parsed_cells),
        capacitance_accounting=cap_mode,
        max_dilute_volume_fraction=max_dilute,
        explicit_capacitance_accounting=explicit_cap_mode,
        explicit_max_dilute_volume_fraction=explicit_max_dilute,
    )


def declaration_to_dict(declaration: CellGrowthDeclaration) -> dict:
    if type(declaration) is not CellGrowthDeclaration or any(
        type(c) is not GrowingCell
        or any(type(p) is not GrowthPatch for p in c.patches)
        for c in declaration.cells
    ):
        raise ConfigError("Require explicit immutable cell growth declaration types")
    cells_out = []
    for c in declaration.cells:
        patches_out = []
        for p in c.patches:
            item = {
                "membrane_id": p.membrane_id,
                "specific_capacitance_F_per_m2": p.specific_capacitance_F_per_m2,
            }
            if p.explicit_area_fraction or p.area_fraction != 1.0:
                item["area_fraction"] = p.area_fraction
            if p.explicit_densities or p.densities:
                item["population_densities_per_m2"] = dict(p.densities)
            patches_out.append(item)
        c_dict = {
            "cell_id": c.cell_id,
            "area_coupling": c.area_coupling,
            "patches": patches_out,
        }
        if c.radius_m is not None:
            c_dict["radius_m"] = c.radius_m
        if c.explicit_initial_length and c.initial_length_m is not None:
            c_dict["initial_length_m"] = c.initial_length_m
        cells_out.append(c_dict)
    out = {"law": declaration.law, "cells": cells_out}
    if declaration.explicit_capacitance_accounting or (
        declaration.capacitance_accounting != CAP_MODE_HEAT
    ):
        out["capacitance_accounting"] = declaration.capacitance_accounting
    if declaration.explicit_max_dilute_volume_fraction or (
        declaration.max_dilute_volume_fraction != DEFAULT_MAX_DILUTE_VOLUME_FRACTION
    ):
        out["max_dilute_volume_fraction"] = declaration.max_dilute_volume_fraction
    return out


def parse_controls(raw, base, declaration: CellGrowthDeclaration) -> tuple[CellGrowthSchedule, ...]:
    entries = raw[CONTROLS_KEY]
    if type(entries) is not list:
        raise ConfigError(f"{CONTROLS_KEY} requires an explicit list")
    end = base.experiment.end_time
    cell_map = {c.cell_id: c for c in declaration.cells}
    by_cell = {}
    for entry in entries:
        _fields(entry, {"cell_id", "schedule"}, f"{LAW_ID} growth control")
        cid = identifier(entry["cell_id"])
        if cid not in cell_map:
            raise ConfigError(f"{LAW_ID}: growth control names undeclared cell {cid!r}")
        if cid in by_cell:
            raise ConfigError(f"{LAW_ID}: duplicate growth control for cell {cid!r}")
        raw_sched = entry["schedule"]
        if type(raw_sched) is not list or not raw_sched:
            raise ConfigError(f"{LAW_ID}: cell {cid!r} schedule must be a non-empty list")
        cell_decl = cell_map[cid]
        changes = []
        for c in raw_sched:
            _fields_opt(
                c,
                {"time", "volume_rate_pL_per_s"},
                f"{LAW_ID} growth rate change",
                optional={"area_rate_m2_per_s"},
            )
            t = _number(c["time"], "growth rate change time")
            vr = signed_number(c["volume_rate_pL_per_s"], "volume_rate_pL_per_s")
            if vr < 0.0:
                raise ConfigError(
                    f"{LAW_ID}: negative growth volume_rate_pL_per_s ({vr}) is refused in Phase A1"
                )
            if "area_rate_m2_per_s" in c:
                ar = signed_number(c["area_rate_m2_per_s"], "area_rate_m2_per_s")
                if ar < 0.0:
                    raise ConfigError(
                        f"{LAW_ID}: negative growth area_rate_m2_per_s ({ar}) is refused in Phase A1"
                    )
                if ar > 0.0 and cell_decl.area_coupling != AREA_COUPLING_EXPLICIT:
                    raise ConfigError(
                        f"{LAW_ID}: cell {cid!r} declares explicit area_rate_m2_per_s > 0 with "
                        f"area_coupling={cell_decl.area_coupling!r}"
                    )
                if ar > 0.0 and not cell_decl.patches:
                    raise ConfigError(
                        f"{LAW_ID}: cell {cid!r} declares area_rate_m2_per_s > 0 with no patches"
                    )
                explicit_ar = True
            else:
                ar = 0.0
                explicit_ar = False
            changes.append(GrowthRateChange(t, vr, ar, explicit_ar))
        times = [c.time for c in changes]
        if times[0] != 0.0 or any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ConfigError(
                f"{LAW_ID}: cell {cid!r} schedule must start at time 0.0 with strictly increasing times"
            )
        if times[-1] > end:
            raise ConfigError(
                f"{LAW_ID}: cell {cid!r} schedule time {times[-1]} exceeds end_time {end}"
            )
        by_cell[cid] = CellGrowthSchedule(cid, tuple(changes))
    declared_ids = [c.cell_id for c in declaration.cells]
    if set(by_cell) != set(declared_ids):
        raise ConfigError(
            f"{LAW_ID}: {CONTROLS_KEY} must schedule every declared growing cell exactly once"
        )
    return tuple(by_cell[cid] for cid in declared_ids)


def controls_to_dict(schedule: tuple[CellGrowthSchedule, ...]) -> dict:
    if any(
        type(s) is not CellGrowthSchedule
        or any(type(c) is not GrowthRateChange for c in s.changes)
        for s in schedule
    ):
        raise ConfigError("Require explicit immutable cell growth schedule types")
    out = []
    for s in schedule:
        sched_out = []
        for c in s.changes:
            row = {"time": c.time, "volume_rate_pL_per_s": c.volume_rate_pL_per_s}
            if c.explicit_area_rate or c.area_rate_m2_per_s != 0.0:
                row["area_rate_m2_per_s"] = c.area_rate_m2_per_s
            sched_out.append(row)
        out.append({"cell_id": s.cell_id, "schedule": sched_out})
    return {CONTROLS_KEY: out}


def rates_at(s: CellGrowthSchedule, time: float) -> tuple[float, float]:
    c = s.changes[bisect_right([x.time for x in s.changes], time) - 1]
    return (c.volume_rate_pL_per_s, c.area_rate_m2_per_s)


def scheduled_volume_added_pL(spec, declaration: CellGrowthDeclaration, schedule) -> dict[str, float]:
    """Total scheduled volume added per growing cell over [0, end_time] (pL)."""
    end = float(spec.experiment.end_time)
    added = {}
    for s in schedule:
        times = [c.time for c in s.changes] + [end]
        dv = sum(
            c.volume_rate_pL_per_s * max(0.0, b - a)
            for c, a, b in zip(s.changes, times, times[1:], strict=False)
        )
        added[s.cell_id] = float(dv)
    return added


def scheduled_area_added_m2(spec, declaration: CellGrowthDeclaration, schedule) -> dict[str, float]:
    """Total scheduled area added per membrane patch over [0, end_time] (m^2)."""
    end = float(spec.experiment.end_time)
    v0_by_cell = {c.id: float(c.volume_pL) for c in spec.model.cells}
    sched_by_cell = {s.cell_id: s for s in schedule}
    added_patch = {}
    for cell_decl in declaration.cells:
        s = sched_by_cell[cell_decl.cell_id]
        times = [c.time for c in s.changes] + [end]
        dv = sum(
            c.volume_rate_pL_per_s * max(0.0, b - a)
            for c, a, b in zip(s.changes, times, times[1:], strict=False)
        )
        if cell_decl.area_coupling == AREA_COUPLING_ROD:
            da_cell = (2.0 / cell_decl.radius_m) * (1e-15 * dv)
        elif cell_decl.area_coupling == AREA_COUPLING_SPHERE:
            v0 = v0_by_cell[cell_decl.cell_id]
            da_cell = (
                SPHERE_AREA_COEFF * (v0 ** (2.0 / 3.0)) * math.expm1((2.0 / 3.0) * math.log1p(dv / v0))
                if dv > 0.0
                else 0.0
            )
        else:
            da_cell = sum(
                c.area_rate_m2_per_s * max(0.0, b - a)
                for c, a, b in zip(s.changes, times, times[1:], strict=False)
            )
        for p in cell_decl.patches:
            added_patch[p.membrane_id] = float(p.area_fraction * da_cell)
    return added_patch


# ------------------------------------------------------------------ dilute suspension helpers


def _find_continuum_declaration(spec):
    for decl in getattr(spec.model, "operators", ()):
        if getattr(decl, "law", None) == "cells.operator.continuum_field_exchange@1":
            return decl
    return None


def effective_dilute_cap(growth_decl: CellGrowthDeclaration, field_decl) -> float:
    cap = float(growth_decl.max_dilute_volume_fraction)
    field_cap = getattr(field_decl, "max_dilute_volume_fraction", None)
    if field_cap is not None:
        cap = min(cap, float(field_cap))
    return cap


def _port_cell_weight_matrix(spec, field_decl) -> np.ndarray:
    """[P, cell_capacity] float64 mapping active cell volumes to continuum ports without
    double-counting a cell that attaches multiple continuum ports."""
    n = spec.execution.capacity
    if field_decl is None:
        return np.zeros((0, n), dtype=np.float64)
    p_cnt = len(field_decl.ports)
    port_by_out = {pt.outside_node: idx for idx, pt in enumerate(field_decl.ports)}
    cell_idx = {c.id: idx for idx, c in enumerate(spec.model.cells)}
    cell_ports: dict[int, set[int]] = {}
    for patch in spec.model.membranes:
        p_i = port_by_out.get(patch.outside)
        if p_i is not None:
            c_i = cell_idx[patch.inside]
            cell_ports.setdefault(c_i, set()).add(p_i)
    weights = np.zeros((p_cnt, n), dtype=np.float64)
    for c_i, p_set in cell_ports.items():
        w = 1.0 / len(p_set)
        for p_i in p_set:
            weights[p_i, c_i] = w
    return weights


def _barrier(value, xp):
    """jax.lax.optimization_barrier on JAX; identity on NumPy."""
    if xp is np:
        return value
    return jax.lax.optimization_barrier(value)


def _veltkamp_split(a, *, xp):
    c = _barrier(_VELTKAMP_SPLIT * a, xp)
    a_hi = _barrier(c - _barrier(c - a, xp), xp)
    a_lo = _barrier(a - a_hi, xp)
    return a_hi, a_lo


def _two_prod(a, b, *, xp):
    """Exact Veltkamp-Dekker error-free product (p, e) with p + e == a * b in binary64."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            p = a * b
            ca = _VELTKAMP_SPLIT * a
            a_hi = ca - (ca - a)
            a_lo = a - a_hi
            cb = _VELTKAMP_SPLIT * b
            b_hi = cb - (cb - b)
            b_lo = b - b_hi
            e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
        return p, e
    a_b = _barrier(a, xp)
    b_b = _barrier(b, xp)
    p = _barrier(a_b * b_b, xp)
    a_hi, a_lo = _veltkamp_split(a_b, xp=xp)
    b_hi, b_lo = _veltkamp_split(b_b, xp=xp)
    t1 = _barrier(_barrier(a_hi * b_hi, xp) - p, xp)
    t2 = _barrier(t1 + _barrier(a_hi * b_lo, xp), xp)
    t3 = _barrier(t2 + _barrier(a_lo * b_hi, xp), xp)
    e = _barrier(t3 + _barrier(a_lo * b_lo, xp), xp)
    return p, e


def _pair_add_scalar(sa: float, ca: float, sb: float, cb: float) -> tuple[float, float]:
    """Scalar binary64 pair_add matching cells.numerics.compensated_sum.pair_add bitwise."""
    s = sa + sb
    v = s - sa
    e = (sa - (s - v)) + (sb - v)
    c = (ca + cb) + e
    s2 = s + c
    v2 = s2 - s
    e2 = (s - (s2 - v2)) + (c - v2)
    return s2, e2


def _compensated_pair_axis_reduce(s, c, *, xp):
    """Fixed-depth O(log2 N) binary pair_add tree reduction over axis=-1."""
    n = s.shape[-1]
    if n == 0:
        z = xp.zeros(s.shape[:-1], dtype=xp.float64)
        return z, z
    if n == 1:
        return s[..., 0], c[..., 0]
    while s.shape[-1] > 1:
        w = s.shape[-1]
        half = w // 2
        sn, cn = pair_add(
            (s[..., : 2 * half : 2], c[..., : 2 * half : 2]),
            (s[..., 1 : 2 * half : 2], c[..., 1 : 2 * half : 2]),
            xp=xp,
        )
        if w % 2 == 1:
            sn = xp.concatenate((sn, s[..., -1:]), axis=-1)
            cn = xp.concatenate((cn, c[..., -1:]), axis=-1)
        s, c = sn, cn
    return s[..., 0], c[..., 0]


def _compensated_voxel_volumes(
    port_cell_weights,
    volumes_c,
    active_c,
    idx,
    w,
    n_vox: int,
    *,
    active_port_mask=None,
    xp,
):
    """Canonical O(M log M) compensated TwoSum voxel volume accumulation (M = P * K).

    Sorts flattened (voxel_idx, val_hi, val_lo) canonically so every permutation of
    ports yields the exact same sequence, then runs a segmented TwoSum scan returning
    normalized (seg_hi, seg_lo) pairs with non-segment-end slots zeroed. Never
    allocates [n_vox, P, K].
    """
    pcw = xp.asarray(port_cell_weights, dtype=xp.float64)
    vols = xp.asarray(volumes_c, dtype=xp.float64)
    act_c = xp.asarray(active_c, dtype=bool)
    idx_arr = xp.asarray(idx, dtype=xp.int64)
    w_arr = xp.asarray(w, dtype=xp.float64)

    vols_finite = xp.isfinite(vols) & (vols >= 0.0)
    vols_pos = xp.isfinite(vols) & (vols > 0.0)
    pcw_ok = xp.all(xp.isfinite(pcw) & (pcw >= 0.0))
    safe_pcw = xp.where(xp.isfinite(pcw) & (pcw >= 0.0), pcw, 0.0)
    safe_vols = xp.where(act_c & vols_finite, vols, 0.0)

    term_hi, term_lo = _two_prod(safe_pcw, safe_vols[None, :], xp=xp)
    pv_hi, pv_lo = _compensated_pair_axis_reduce(term_hi, term_lo, xp=xp)

    if active_port_mask is not None:
        port_act = xp.asarray(active_port_mask, dtype=bool)
        pv_hi = xp.where(port_act, pv_hi, 0.0)
        pv_lo = xp.where(port_act, pv_lo, 0.0)
        w_eff = xp.where(port_act[:, None], w_arr, 0.0)
    else:
        w_eff = w_arr

    w_ok = xp.isfinite(w_eff) & (w_eff >= 0.0)
    idx_ok = (idx_arr >= 0) & (idx_arr < n_vox)
    safe_w = xp.where(w_ok, w_eff, 0.0)
    safe_idx = xp.where(idx_ok, idx_arr, 0)

    prod_hi, prod_lo = _two_prod(pv_hi[:, None], safe_w, xp=xp)
    tail = _barrier(prod_lo + _barrier(pv_lo[:, None] * safe_w, xp), xp)
    val_hi_raw, val_lo_raw = two_sum(prod_hi, tail, xp=xp)
    val_finite = xp.isfinite(val_hi_raw) & xp.isfinite(val_lo_raw)

    base_ok = pcw_ok & xp.all(w_ok) & xp.all(idx_ok) & xp.all(val_finite)
    finite_ok = xp.all(xp.where(act_c, vols_finite, True)) & base_ok
    inputs_ok = xp.all(xp.where(act_c, vols_pos, True)) & base_ok

    keep = idx_ok & val_finite
    # Normalize -0.0 -> +0.0 so NumPy lexsort and JAX lax.sort agree identically on zeros.
    val_hi = xp.where(keep, val_hi_raw, 0.0).reshape(-1) + 0.0
    val_lo = xp.where(keep, val_lo_raw, 0.0).reshape(-1) + 0.0
    idx_flat = safe_idx.reshape(-1)

    m = idx_flat.size
    if m == 0:
        z = xp.zeros((0,), dtype=xp.float64)
        return z, z, inputs_ok, finite_ok
    if m == 1:
        return val_hi, val_lo, inputs_ok, finite_ok

    if xp is np:
        order = np.lexsort((val_lo, val_hi, idx_flat))
        s_idx = idx_flat[order]
        s_hi = val_hi[order]
        s_lo = val_lo[order]
        same_prev = s_idx[1:] == s_idx[:-1]
        if not np.any(same_prev):
            return s_hi, s_lo, inputs_ok, finite_ok
        seg_hi = s_hi.copy()
        seg_lo = s_lo.copy()
        run_starts = np.flatnonzero(np.concatenate(([True], ~same_prev)))
        run_ends = np.concatenate((run_starts[1:], [m]))
        with np.errstate(invalid="ignore", over="ignore"):
            for start, end in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
                if end - start > 1:
                    ahi = float(s_hi[start])
                    alo = float(s_lo[start])
                    seg_hi[start] = 0.0
                    seg_lo[start] = 0.0
                    for j in range(start + 1, end):
                        ahi, alo = _pair_add_scalar(ahi, alo, float(s_hi[j]), float(s_lo[j]))
                        seg_hi[j] = 0.0
                        seg_lo[j] = 0.0
                    seg_hi[end - 1] = ahi
                    seg_lo[end - 1] = alo
        return seg_hi, seg_lo, inputs_ok, finite_ok

    s_idx, s_hi, s_lo = jax.lax.sort((idx_flat, val_hi, val_lo), num_keys=3)

    def _seg_step(carry, elem):
        prev_idx, acc_hi, acc_lo = carry
        cur_idx, x_hi, x_lo = elem
        same = cur_idx == prev_idx
        sum_hi, sum_lo = pair_add((acc_hi, acc_lo), (x_hi, x_lo), xp=jnp)
        new_hi = jnp.where(same, sum_hi, x_hi)
        new_lo = jnp.where(same, sum_lo, x_lo)
        return (cur_idx, new_hi, new_lo), (new_hi, new_lo)

    init = (
        jnp.asarray(-1, dtype=jnp.int64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    _, (scan_hi, scan_lo) = jax.lax.scan(_seg_step, init, (s_idx, s_hi, s_lo))
    is_seg_end = jnp.concatenate((s_idx[:-1] != s_idx[1:], jnp.asarray([True])))
    seg_hi = jnp.where(is_seg_end, scan_hi, 0.0)
    seg_lo = jnp.where(is_seg_end, scan_lo, 0.0)
    return seg_hi, seg_lo, inputs_ok, finite_ok


def dilute_volume_fraction_ok(
    port_cell_weights,
    volumes_c,
    active_c,
    idx,
    w,
    n_vox: int,
    voxel_volume_pL,
    cap,
    *,
    active_port_mask=None,
    xp,
):
    """Fail-closed canonical compensated dilute-suspension voxel volume cap check.

    Compares each voxel's normalized compensated cellular volume (seg_hi, seg_lo)
    against exact Veltkamp TwoProd(cap, V_vox) -> (cap_hi, cap_lo), ensuring
    order-independent admission across NumPy and compiled CPU JAX.
    """
    cap_arr = xp.asarray(cap, dtype=xp.float64)
    vox_arr = xp.asarray(voxel_volume_pL, dtype=xp.float64)
    cap_ok = xp.isfinite(cap_arr) & (cap_arr > 0.0) & (cap_arr <= 1.0)
    vox_ok = xp.isfinite(vox_arr) & (vox_arr > 0.0)
    safe_cap = xp.where(cap_ok, cap_arr, 0.0)
    safe_vox = xp.where(vox_ok, vox_arr, 1.0)
    cap_hi, cap_lo = _two_prod(safe_cap, safe_vox, xp=xp)
    cap_prod_ok = xp.isfinite(cap_hi) & xp.isfinite(cap_lo)

    seg_hi, seg_lo, inputs_ok, _ = _compensated_voxel_volumes(
        port_cell_weights,
        volumes_c,
        active_c,
        idx,
        w,
        n_vox,
        active_port_mask=active_port_mask,
        xp=xp,
    )
    seg_finite = xp.all(xp.isfinite(seg_hi) & xp.isfinite(seg_lo))
    within_cap = xp.all((seg_hi < cap_hi) | ((seg_hi == cap_hi) & (seg_lo <= cap_lo)))
    return inputs_ok & cap_ok & vox_ok & cap_prod_ok & seg_finite & within_cap


def _growth_dilute_cap_ok(state, volumes_c, active_c, p, *, xp):
    """Exact compensated dilute-suspension cap check for cell_growth@1 runtime admission."""
    if not hasattr(p, "field_voxel_volume_pL") or p.growth_port_cell_weights.shape[0] == 0:
        return xp.asarray(True)
    field_grid = getattr(state, "field_amount_fmol", None)
    if field_grid is None:
        field_grid = getattr(state, "field_amount_increment_fmol", None)
    if field_grid is None:
        return xp.asarray(True)
    _, nz, ny, nx = field_grid.shape
    active_port_mask = (
        state.division_active_outside_mask[p.field_port_outside_slots] > 0
        if (
            "division_active_outside_mask" in type(state)._fields
            and hasattr(p, "field_port_outside_slots")
        )
        else None
    )
    return dilute_volume_fraction_ok(
        p.growth_port_cell_weights,
        volumes_c,
        active_c,
        state.field_anchored_voxels,
        state.field_anchored_weights,
        nx * ny * nz,
        p.field_voxel_volume_pL,
        p.growth_max_dilute_volume_fraction,
        active_port_mask=active_port_mask,
        xp=xp,
    )


def max_voxel_volume_fraction(state, volumes_c, active_c, p, *, xp):
    """Maximum local cellular volume fraction phi_vol(v, t) = V_vox^-1 sum_{p} w_{p,v} V_port(p)
    across all continuum voxels; 0.0 when no continuum field is composed."""
    if not hasattr(p, "field_voxel_volume_pL") or p.growth_port_cell_weights.shape[0] == 0:
        return xp.asarray(0.0, dtype=xp.float64)
    field_grid = getattr(state, "field_amount_fmol", None)
    if field_grid is None:
        field_grid = getattr(state, "field_amount_increment_fmol", None)
    if field_grid is None:
        return xp.asarray(0.0, dtype=xp.float64)
    _, nz, ny, nx = field_grid.shape
    n_vox = nx * ny * nz
    active_port_mask = (
        state.division_active_outside_mask[p.field_port_outside_slots] > 0
        if (
            "division_active_outside_mask" in type(state)._fields
            and hasattr(p, "field_port_outside_slots")
        )
        else None
    )
    seg_hi, _, _, finite_ok = _compensated_voxel_volumes(
        p.growth_port_cell_weights,
        volumes_c,
        active_c,
        state.field_anchored_voxels,
        state.field_anchored_weights,
        n_vox,
        active_port_mask=active_port_mask,
        xp=xp,
    )
    if seg_hi.size == 0:
        return xp.asarray(0.0, dtype=xp.float64)
    denom = _barrier(xp.asarray(p.field_voxel_volume_pL, dtype=xp.float64), xp)
    max_hi = xp.max(seg_hi)
    return xp.where(finite_ok & xp.isfinite(max_hi), max_hi / denom, xp.nan)


def check_dilute_volume_fraction_at_init(spec, growth_decl: CellGrowthDeclaration, field_decl):
    """Fail closed at definition time if initial cellular voxel volume fraction exceeds cap."""
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    if field_decl is None:
        return
    cap = effective_dilute_cap(growth_decl, field_decl)
    g = field_decl.grid
    v_vox = float(g.voxel_volume_pL)
    if not (math.isfinite(cap) and 0.0 < cap <= 1.0):
        raise ConfigError(
            f"{LAW_ID}: initial voxel cellular volume fraction check requires finite "
            f"max_dilute_volume_fraction in (0, 1], got {cap!r}"
        )
    if not (math.isfinite(v_vox) and v_vox > 0.0):
        raise ConfigError(
            f"{LAW_ID}: initial voxel cellular volume fraction check requires positive finite "
            f"voxel volume, got {v_vox!r}"
        )
    nx, ny, nz = g.shape
    n_vox = nx * ny * nz
    k_st = cfe._max_stencil_size(field_decl)
    p_cnt = len(field_decl.ports)
    # Locate initial port positions from the field schedule (or port initial_position_m).
    field_sched = None
    for d, s in zip(spec.model.operators, spec.experiment.operators, strict=True):
        if d.law == cfe.LAW_ID:
            field_sched = s.data
            break
    pos0 = np.zeros((p_cnt, 3), dtype=np.float64)
    for i, pt in enumerate(field_decl.ports):
        if field_sched is not None:
            pos0[i] = field_sched.resolved[i][0].position_m
        elif pt.initial_position_m is not None:
            pos0[i] = pt.initial_position_m
        else:
            pos0[i] = g.low_m
    fp_kinds = np.array([cg.FOOTPRINT_NAMES[pt.footprint.law] for pt in field_decl.ports], dtype=np.int64)
    fp_sigmas = np.array(
        [1.0 if pt.footprint.sigma_m is None else pt.footprint.sigma_m for pt in field_decl.ports],
        dtype=np.float64,
    )
    periodic = np.array([g.boundaries[2 * d].kind == "periodic" for d in range(3)], dtype=bool)
    box_span = cfe._declaration_box_span_xyz(field_decl)
    box_sizes = cfe._declaration_box_sizes_m(field_decl) if box_span is not None else None
    idx, w = cg.compute_stencils(
        pos0,
        np.asarray(g.low_m, dtype=np.float64),
        np.asarray(g.spacing_m, dtype=np.float64),
        (nx, ny, nz),
        periodic,
        fp_kinds,
        fp_sigmas,
        k_st,
        box_sizes_m=box_sizes,
        box_span_xyz=box_span,
        xp=np,
    )
    initial_port_active = cfe._initial_port_active(spec, field_decl)
    if initial_port_active is not None:
        idx = np.where(initial_port_active[:, None], idx, 0)
        w = np.where(initial_port_active[:, None], w, 0.0)
    if not (
        bool(np.all(np.isfinite(w)))
        and bool(np.all(w >= 0.0))
        and bool(np.all((idx >= 0) & (idx < n_vox)))
    ):
        raise ConfigError(
            f"{LAW_ID}: initial voxel cellular volume fraction check encountered invalid "
            "initial port footprint stencil"
        )
    weights = _port_cell_weight_matrix(spec, field_decl)
    vols = np.zeros(spec.execution.capacity, dtype=np.float64)
    dormant_ids = set()
    for decl in getattr(spec.model, "operators", ()):
        if getattr(decl, "law", None) == "cells.operator.moving_slot_division@1":
            dormant_ids.update(getattr(decl, "dormant_cells", ()))
    for i, c in enumerate(spec.model.cells):
        if c.id in dormant_ids:
            vols[i] = 0.0
        else:
            vc = float(c.volume_pL)
            if not (math.isfinite(vc) and vc > 0.0):
                raise ConfigError(
                    f"{LAW_ID}: initial voxel cellular volume fraction check requires positive "
                    f"finite cell volume for {c.id!r}, got {vc!r}"
                )
            vols[i] = vc
    # Exact rational accumulation per voxel (order-independent across all port permutations).
    vox_exact: dict[int, Fraction] = {}
    for p_i in range(p_cnt):
        if initial_port_active is not None and not bool(initial_port_active[p_i]):
            continue
        p_vol = Fraction(0)
        row_w = weights[p_i]
        for c_i in range(len(spec.model.cells)):
            wc = float(row_w[c_i])
            vc = float(vols[c_i])
            if wc != 0.0 and vc != 0.0:
                p_vol += Fraction(wc) * Fraction(vc)
        if p_vol == 0:
            continue
        for k_i in range(k_st):
            wk = float(w[p_i, k_i])
            if wk != 0.0:
                v_i = int(idx[p_i, k_i])
                vox_exact[v_i] = vox_exact.get(v_i, Fraction(0)) + p_vol * Fraction(wk)
    max_exact = max(vox_exact.values(), default=Fraction(0))
    cap_limit = Fraction(float(cap)) * Fraction(v_vox)
    if max_exact > cap_limit:
        max_phi = float(max_exact / Fraction(v_vox))
        raise ConfigError(
            f"{LAW_ID}: initial voxel cellular volume fraction {max_phi:.6g} exceeds "
            f"max_dilute_volume_fraction={cap:.6g} (dilute-suspension validity cap)"
        )


# ------------------------------------------------------------------ admission & definition checks


def _has_floating_capacitor_components(spec) -> bool:
    """Host check mirroring surface_field.bind's offset_free detection: True if any active
    capacitor component holds neither a reservoir outside node nor a declared gauge reference."""
    m = spec.model
    n = len(m.cells)
    o = len(m.extracellular)
    size = n + o
    cell_idx = {c.id: i for i, c in enumerate(m.cells)}
    out_idx = {c.id: n + i for i, c in enumerate(m.extracellular)}
    parent = list(range(size))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb_ = root(a), root(b)
        if ra != rb_:
            parent[ra] = rb_

    for patch in m.membranes:
        union(cell_idx[patch.inside], out_idx[patch.outside])
    for junc in getattr(m, "junctions", ()):
        union(cell_idx[junc.sender], cell_idx[junc.receiver])

    reservoirs = {out_idx[c.id] for c in m.extracellular if c.reservoir}
    raw_gauge = getattr(m, "gauge_reference", None)
    if isinstance(raw_gauge, str):
        gauges = {out_idx[raw_gauge]} if raw_gauge in out_idx else set()
    elif isinstance(raw_gauge, tuple):
        gauges = {out_idx[g] for g in raw_gauge if g in out_idx}
    else:
        gauges = set()
    grounded = reservoirs | gauges

    groups: dict[int, set[int]] = {}
    for i in range(size):
        groups.setdefault(root(i), set()).add(i)
    for members in groups.values():
        if not (members & grounded):
            return True
    return False


def _backend_refusal(execution, *, beside_rotors: bool = False) -> str | None:
    """Admit CPU FP64 or deterministic GPU FP64 (``--xla_gpu_deterministic_ops=true``); fail
    closed otherwise."""
    subject = f"{LAW_ID} beside rotors" if beside_rotors else LAW_ID
    if execution is None:
        return f"{subject} is qualified on the cpu backend only"
    backend = getattr(execution, "backend", None)
    if backend == "cpu":
        return None
    if backend == "gpu":
        if has_gpu_deterministic_ops_flag():
            return None
        return (
            f"{subject} is qualified on the cpu backend only unless XLA_FLAGS unambiguously "
            f"sets {GPU_DETERMINISTIC_FLAG} (D335, D482)"
        )
    return f"{subject} is qualified on the cpu backend only"


def refuse_attached(spec) -> None:
    """Fail closed on unqualified or non-deterministic GPU execution."""
    reason = _backend_refusal(getattr(spec, "execution", None), beside_rotors=False)
    if reason is not None:
        raise ConfigError(reason)


def admitted_beside_rotors(spec, declaration: CellGrowthDeclaration) -> tuple[bool, str | None]:
    """Guarded Phase A1 admission predicate called by pump_composite.rotor_errors."""
    if type(declaration) is not CellGrowthDeclaration or declaration.law != LAW_ID:
        return False, f"requires a parsed {LAW_ID} declaration"
    ex = getattr(spec, "execution", None)
    backend_err = _backend_refusal(ex, beside_rotors=True)
    if backend_err is not None:
        return False, backend_err
    if getattr(ex, "solver", None) == "rk4":
        return False, f"{LAW_ID} beside rotors requires an IMEX solver (rk4 refused)"
    if _has_floating_capacitor_components(spec):
        return (
            False,
            f"{LAW_ID} requires every capacitor component to hold a reservoir or declared gauge "
            "reference (no floating components)",
        )
    field_decl = _find_continuum_declaration(spec)
    if field_decl is not None:
        from cells.operators import continuum_field_exchange as cfe

        ok_field, reason = cfe.admitted_beside_rotors(spec, field_decl)
        if not ok_field:
            return False, f"continuum partner refused: {reason}"
        try:
            check_dilute_volume_fraction_at_init(spec, declaration, field_decl)
        except ConfigError as exc:
            return False, str(exc)
    return True, None


def check_definition(spec, declaration: CellGrowthDeclaration, schedule, model):
    """Composition and dilute-suspension checks at definition time."""
    refuse_attached(spec)
    has_closer = any(bool(op.CLOSES) for op in model.operators)
    for op in model.operators:
        if op.LAW_ID == LAW_ID:
            continue
        books_elec = "electrode_charge_transferred_C" in op.ENTITY_WRITES
        if books_elec and not op.BOOKS_AT_VIEW:
            raise ConfigError(
                f"{LAW_ID} cannot run with {op.LAW_ID}, which books image charge on the declared layout"
            )
        if not has_closer and "membrane_capacitance_increment_F" in op.ENTITY_WRITES:
            raise ConfigError(
                f"{LAW_ID} cannot share membrane_capacitance_increment_F with {op.LAW_ID} "
                "without a composite-owned view-energy closer"
            )
    field_decl = _find_continuum_declaration(spec)
    if field_decl is not None:
        check_dilute_volume_fraction_at_init(spec, declaration, field_decl)


# ------------------------------------------------------------------ binding


def bind(spec, declaration: CellGrowthDeclaration, inner_layout):
    refuse_attached(spec)
    m, x = spec.model, spec.execution
    n, nm, nc, o = (
        x.capacity,
        x.membrane_capacity,
        x.channel_capacity,
        x.extracellular_capacity,
    )
    s_cnt = len(m.species_ids)
    cells = [c.id for c in m.cells]
    membranes = [p.id for p in m.membranes]
    channels = [c.id for c in m.channels]

    growth_cell = np.zeros(n, dtype=bool)
    growth_cell_has_patch = np.zeros(n, dtype=bool)
    area_coupling = np.zeros(n, dtype=np.int64)
    radius_m = np.ones(n, dtype=np.float64)
    init_length_m = np.zeros(n, dtype=np.float64)
    growth_patch = np.zeros(nm, dtype=bool)
    patch_frac = np.zeros(nm, dtype=np.float64)
    spec_cap = np.zeros(nm, dtype=np.float64)
    density = np.zeros(nc, dtype=np.float64)

    for c_decl in declaration.cells:
        ci = cells.index(c_decl.cell_id)
        growth_cell[ci] = True
        growth_cell_has_patch[ci] = bool(c_decl.patches)
        area_coupling[ci] = AREA_COUPLING_CODES[c_decl.area_coupling]
        if c_decl.radius_m is not None:
            radius_m[ci] = float(c_decl.radius_m)
        if c_decl.initial_length_m is not None:
            init_length_m[ci] = float(c_decl.initial_length_m)
        for p_decl in c_decl.patches:
            ki = membranes.index(p_decl.membrane_id)
            growth_patch[ki] = True
            patch_frac[ki] = float(p_decl.area_fraction)
            spec_cap[ki] = float(p_decl.specific_capacitance_F_per_m2)
            for ch_id, rho in p_decl.densities:
                density[channels.index(ch_id)] = float(rho)

    field_decl = _find_continuum_declaration(spec)
    if field_decl is not None:
        check_dilute_volume_fraction_at_init(spec, declaration, field_decl)
    max_dilute = effective_dilute_cap(declaration, field_decl)
    port_cell_weights = _port_cell_weight_matrix(spec, field_decl)

    # Extract rapid-binding buffer layout metadata for cells (unbuffered, v1, or general).
    inner_fields = type(inner_layout)._fields
    nonmember_mask = np.zeros((s_cnt, n), dtype=bool)
    buf_cell_mask = np.zeros(n, dtype=bool)
    comp_l = np.zeros((0, 0), dtype=np.float64)
    comp_b = np.zeros((0, 0), dtype=np.float64)

    if "binding_rows" in inner_fields:
        nl = int(inner_layout.binding_held.shape[0])
        rows = np.asarray(inner_layout.binding_rows, dtype=np.int64)
        lig_idx = rows[:nl]
        bind_idx = rows[nl:]
        held_set = set(rows.tolist())
        unheld_idx = np.asarray([s for s in range(s_cnt) if s not in held_set], dtype=np.int64)
        member_cells = np.asarray(inner_layout.binding_member[:, :n], dtype=bool)
        buf_cell_mask = np.any(member_cells, axis=0)
        for b_i, s_row in enumerate(bind_idx.tolist()):
            nonmember_mask[s_row, :] = buf_cell_mask & (~member_cells[b_i])
        counts = np.asarray(inner_layout.binding_counts, dtype=np.float64)
        _, cl, cb = rb.connected_sets(np.ones((bind_idx.size, 1), dtype=bool), counts)
        comp_l = np.asarray(cl[:, :, 0], dtype=np.float64)
        comp_b = np.asarray(cb[:, :, 0], dtype=np.float64)
    elif "proton_buffer_rows" in inner_fields:
        rows = np.asarray(inner_layout.proton_buffer_rows, dtype=np.int64)
        lig_idx = rows[:1]
        bind_idx = rows[1:]
        held_set = set(rows.tolist())
        unheld_idx = np.asarray([s for s in range(s_cnt) if s not in held_set], dtype=np.int64)
        member_cells = np.asarray(inner_layout.proton_buffer_member[:, :n], dtype=bool)
        buf_cell_mask = np.any(member_cells, axis=0)
        for b_i, s_row in enumerate(bind_idx.tolist()):
            nonmember_mask[s_row, :] = buf_cell_mask & (~member_cells[b_i])
    else:
        lig_idx = np.zeros((0,), dtype=np.int64)
        bind_idx = np.zeros((0,), dtype=np.int64)
        unheld_idx = np.arange(s_cnt, dtype=np.int64)

    layout = dict(
        growth_cell=growth_cell,
        growth_cell_has_patch=growth_cell_has_patch,
        growth_area_coupling=area_coupling,
        growth_radius_m=radius_m,
        growth_initial_length_m=init_length_m,
        growth_patch=growth_patch,
        growth_patch_area_fraction=patch_frac,
        growth_specific_capacitance=spec_cap,
        growth_density=density,
        growth_capacitance_mode=np.asarray(
            CAP_MODE_CODES[declaration.capacitance_accounting], dtype=np.int64
        ),
        growth_max_dilute_volume_fraction=np.asarray(max_dilute, dtype=np.float64),
        growth_port_cell_weights=port_cell_weights,
        growth_buf_lig_idx=lig_idx,
        growth_buf_bind_idx=bind_idx,
        growth_buf_unheld_idx=unheld_idx,
        growth_buf_nonmember_mask=nonmember_mask,
        growth_buf_cell_mask=buf_cell_mask,
        growth_buf_comp_l=comp_l,
        growth_buf_comp_b=comp_b,
    )
    sizes = dict(cell_slot=n, membrane_slot=nm, channel_slot=nc, extracellular_slot=o)
    state = {k: np.zeros([sizes[a] for a in axes], dtype=np.float64) for k, axes in STATE_AXES.items()}
    return state, layout


# ------------------------------------------------------------------ thermodynamic kernels


def cell_volume_change_pJ(n_sc, v0_c, v1_c, p, active_c, *, xp):
    """Exact cancellation-free Psi_cell(n_i; V0 -> V1) [cell] (pJ), magnitude [cell], ok [cell]
    across unbuffered, monoprotic v1, and general cells.binding.rapid_binding@1 cells (including
    heterogeneous per-cell buffer subsets)."""
    s_cnt = n_sc.shape[0]
    fields = type(p)._fields
    is_general = "binding_rows" in fields
    is_v1 = "proton_buffer_rows" in fields

    if not is_general and not is_v1:
        bp_unbuf = bvg.unbuffered_params(s_cnt)
        return bvg.buffered_volume_change_pJ(
            n_sc, v0_c, v1_c, p.temperature, bp_unbuf, active_mask=active_c, xp=xp
        )

    buf_mask = active_c & p.growth_buf_cell_mask
    unbuf_mask = active_c & (~p.growth_buf_cell_mask)

    n_nonmember = xp.where(p.growth_buf_nonmember_mask, n_sc, 0.0)
    n_imp = species_sum(n_nonmember, xp=xp)
    n_mod = xp.where(p.growth_buf_nonmember_mask, 0.0, n_sc)

    if is_general:
        bp_buf = bvg.BufferedVolumeParams(
            is_general=True,
            lig_idx=p.growth_buf_lig_idx,
            bind_idx=p.growth_buf_bind_idx,
            unheld_idx=p.growth_buf_unheld_idx,
            k_mM=xp.zeros((0,), dtype=xp.float64),
            log_beta=p.binding_log_beta,
            counts=p.binding_counts,
            present=p.binding_present,
            comp_l=p.growth_buf_comp_l,
            comp_b=p.growth_buf_comp_b,
            margin_vertices=p.binding_margin_vertices,
        )
    else:
        bp_buf = bvg.BufferedVolumeParams(
            is_general=False,
            lig_idx=p.growth_buf_lig_idx,
            bind_idx=p.growth_buf_bind_idx,
            unheld_idx=p.growth_buf_unheld_idx,
            k_mM=p.proton_buffer_k_mM,
            log_beta=xp.zeros((0, 0), dtype=xp.float64),
            counts=xp.zeros((0, 0, 0), dtype=xp.float64),
            present=xp.zeros((0, 0), dtype=bool),
            comp_l=xp.zeros((0, 0), dtype=xp.float64),
            comp_b=xp.zeros((0, 0), dtype=xp.float64),
            margin_vertices=None,
        )

    psi_b, mag_b, ok_b = bvg.buffered_volume_change_pJ(
        n_mod,
        v0_c,
        v1_c,
        p.temperature,
        bp_buf,
        n_imp_m=n_imp,
        active_mask=buf_mask,
        xp=xp,
    )
    bp_unbuf = bvg.unbuffered_params(s_cnt)
    psi_u, mag_u, ok_u = bvg.buffered_volume_change_pJ(
        n_sc,
        v0_c,
        v1_c,
        p.temperature,
        bp_unbuf,
        active_mask=unbuf_mask,
        xp=xp,
    )
    psi = xp.where(buf_mask, psi_b, xp.where(unbuf_mask, psi_u, 0.0))
    mag = xp.where(buf_mask, mag_b, xp.where(unbuf_mask, mag_u, 0.0))
    ok = xp.where(buf_mask, ok_b, xp.where(unbuf_mask, ok_u, True))
    return psi, mag, ok


def _capacitance_exact_branch(operands, *, xp):
    """Exact branch when a free node gains > RATIO_ABOVE times its capacitance in one half-step."""
    state, q, dc, c_new, bound = operands
    n, o = q.active.size, q.outside_active.size
    added = xp.where(q.membrane_active, dc, 0.0)
    q1 = adapter.refresh_field(q._replace(membrane_capacitance=c_new), bound, xp=xp)
    held = q.field_fixed[n:] & bound.reservoir
    ok = xp.all(xp.where(held & insertion_v1._gains_above(q, dc, xp=xp)[n:], q.boundary_V == 0, True))
    phi0 = adapter.node_potentials(state, q, xp=xp)
    phi1 = adapter.node_potentials(state, q1, xp=xp)
    v0 = adapter.patch_voltages(phi0, q, xp=xp)
    v1 = adapter.patch_voltages(phi1, q1, xp=xp)
    c = xp.where(q.membrane_active, q.membrane_capacitance, 0.0)
    c1 = xp.where(q.membrane_active, c_new, 0.0)
    squares = 0.5e12 * (c * (v1 - v0) ** 2 + added * v1**2)
    plates0 = scatter(-c * v0, xp.zeros(o), (q.membrane_outside,), xp=xp)
    plates1 = scatter(-c1 * v1, xp.zeros(o), (q.membrane_outside,), xp=xp)
    return squares, xp.where(held, plates1 - plates0, 0.0), ok


def _capacitance_change(state, q, dc, c_new, bound, *, xp):
    """Exact cancellation-free fixed-charge capacitance expansion (Design §2.3):
    returns (image_C [outside], squares_pJ [membrane], cap_mag_pJ [membrane], ok)."""
    n, o = q.active.size, q.outside_active.size
    phi0 = adapter.node_potentials(state, q, xp=xp)
    v0 = adapter.patch_voltages(phi0, q, xp=xp)
    q1 = adapter.refresh_field(q._replace(membrane_capacitance=c_new), bound, xp=xp)
    c_act = xp.where(q.membrane_active, q.membrane_capacitance, 0.0)
    dc_act = xp.where(q.membrane_active, dc, 0.0)
    s = dc_act * v0
    dk = xp.concatenate(
        (
            scatter(s, xp.zeros(n), (q.membrane_cell,), xp=xp),
            -scatter(s, xp.zeros(o), (q.membrane_outside,), xp=xp),
        )
    )
    delta = field._capacitor_solve(-dk, xp.zeros_like(dk), tissue.field_layout(q1), xp=xp)
    dv = adapter.patch_voltages(delta, q1, xp=xp)
    v1 = v0 + dv
    image = xp.where(
        bound.reservoir,
        (field.capacitor_product(tissue.field_layout(q1), delta, xp=xp) + dk)[n:],
        0.0,
    )
    squares = 0.5e12 * (c_act * dv**2 + dc_act * v1**2)
    first_mag = 0.5e12 * xp.abs(s * v0)

    extreme = xp.any(~q.field_fixed & insertion_v1._gains_above(q, dc, xp=xp))
    idle = (xp.zeros_like(squares), xp.zeros(o, dtype=xp.float64), xp.asarray(True))
    operands = (state, q, dc, c_new, bound)
    if xp is np:
        sq_ex, img_ex, ok_ex = _capacitance_exact_branch(operands, xp=np) if extreme else idle
    else:
        sq_ex, img_ex, ok_ex = jax.lax.cond(
            extreme, lambda a: _capacitance_exact_branch(a, xp=jnp), lambda a: idle, operands
        )
    squares = xp.where(extreme, sq_ex, squares)
    image = xp.where(extreme, img_ex, image)
    cap_mag = squares + first_mag
    return image, squares, cap_mag, ok_ex


def cell_lengths_m(state, p, *, xp):
    """Instantaneous cell length L_i(t) [cell] in metres:
    - rod_constant_radius: L_0 + (1e-15 dV_i) / (pi R_i^2);
    - isotropic_sphere: sphere diameter 2 * (3 * 1e-15 V_i / (4 pi))^(1/3);
    - explicit / non-growing: 0.0."""
    active_c = (
        state.division_active_cell_mask > 0
        if "division_active_cell_mask" in type(state)._fields
        else p.active
    )
    v = p.volume + state.growth_volume_increment_pL
    dv_m3 = 1e-15 * state.growth_volume_increment_pL
    rod_len = p.growth_initial_length_m + dv_m3 / (math.pi * p.growth_radius_m**2)
    safe_v_m3 = xp.where(active_c & (v > 0.0), 1e-15 * v, 0.0)
    sph_diam = 2.0 * ((3.0 * safe_v_m3) / (4.0 * math.pi)) ** (1.0 / 3.0)
    out = xp.where(
        p.growth_area_coupling == 1,
        rod_len,
        xp.where(p.growth_area_coupling == 2, sph_diam, 0.0),
    )
    return xp.where(active_c & p.growth_cell, out, 0.0)


# ------------------------------------------------------------------ step & domain logic


def grow_half_step(state, h, control, p, view, *, xp):
    """Exact Strang half-step of length h for continuous cell volume + area/capacitance growth."""
    v_rate = control.growth_volume_rate_pL_s
    a_rate = control.growth_area_rate_m2_s
    active_c = view.active
    active_m = view.membrane_active
    active_ch = view.channel_active

    h_ok = xp.isfinite(h) & (h >= 0.0)
    vr_ok = xp.isfinite(v_rate) & (v_rate >= 0.0)
    ar_ok = xp.isfinite(a_rate) & (a_rate >= 0.0)
    valid = h_ok & xp.all(vr_ok) & xp.all(ar_ok)
    valid &= xp.all(xp.where(vr_ok & (v_rate > 0.0), p.growth_cell, True))
    is_explicit = p.growth_area_coupling == 0
    valid &= xp.all(
        xp.where(
            ar_ok & (a_rate > 0.0),
            p.growth_cell & is_explicit & p.growth_cell_has_patch,
            True,
        )
    )

    has_div = "division_active_cell_mask" in type(state)._fields
    live_grow = p.growth_cell & active_c
    v_inc_raw = state.growth_volume_increment_pL
    v_inc_ok = xp.isfinite(v_inc_raw) if has_div else (xp.isfinite(v_inc_raw) & (v_inc_raw >= 0.0))
    valid &= xp.all(xp.where(active_c, v_inc_ok, True))
    safe_v_inc_old = xp.where(v_inc_ok, v_inc_raw, 0.0)
    v_old_raw = p.volume + safe_v_inc_old
    v_old_ok = xp.isfinite(v_old_raw) & (v_old_raw > 0.0)
    valid &= xp.all(xp.where(active_c, v_old_ok, True))

    # Sanitize step size, rates, and starting volume BEFORE any downstream arithmetic so
    # invalid/negative/NaN/±Inf runtime inputs return valid=False with 0 RuntimeWarnings and
    # never feed negative capacitance increments into dense-Cholesky field refresh.
    safe_h = xp.where(h_ok, h, 0.0)
    safe_v_rate = xp.where(vr_ok, v_rate, 0.0)
    safe_a_rate = xp.where(ar_ok, a_rate, 0.0)
    safe_v_old = xp.where(active_c & v_old_ok, v_old_raw, 1.0)

    dv_raw = xp.where(live_grow, safe_v_rate * safe_h, 0.0)
    dv_ok = xp.isfinite(dv_raw) & (dv_raw >= 0.0)
    valid &= xp.all(dv_ok)
    dv = xp.where(dv_ok, dv_raw, 0.0)
    # Form the next volume increment once and reconstruct v_new = p.volume + safe_v_inc_new so
    # validity, dilution gauge work, dilute-cap checks, and the stored state/ledger share the
    # exact same representable volume endpoints (telescoping cleanly even for sub-ULP dv).
    v_inc_new_raw = safe_v_inc_old + dv
    v_inc_new_ok = (
        xp.isfinite(v_inc_new_raw)
        if has_div
        else (xp.isfinite(v_inc_new_raw) & (v_inc_new_raw >= 0.0))
    )
    valid &= xp.all(xp.where(active_c, v_inc_new_ok, True))
    safe_v_inc_new = xp.where(v_inc_new_ok, v_inc_new_raw, safe_v_inc_old)
    v_new_raw = p.volume + safe_v_inc_new
    v_new_ok = xp.isfinite(v_new_raw) & (v_new_raw > 0.0)
    valid &= xp.all(xp.where(active_c, v_new_ok, True))
    safe_v_new = xp.where(active_c & v_new_ok, v_new_raw, safe_v_old)

    # Exact geometry-coupled area increment per cell.
    dv_m3 = 1e-15 * dv
    da_exp_raw = xp.where(live_grow, safe_a_rate * safe_h, 0.0)
    da_rod_raw = xp.where(live_grow, (2.0 / p.growth_radius_m) * dv_m3, 0.0)
    ratio_raw = xp.where(live_grow & v_old_ok & v_new_ok, dv / safe_v_old, 0.0)
    safe_ratio = xp.where(xp.isfinite(ratio_raw) & (ratio_raw >= 0.0), ratio_raw, 0.0)
    da_sph_raw = xp.where(
        live_grow,
        SPHERE_AREA_COEFF * (safe_v_old ** (2.0 / 3.0)) * xp.expm1((2.0 / 3.0) * xp.log1p(safe_ratio)),
        0.0,
    )
    da_cell_raw = xp.where(
        p.growth_area_coupling == 1,
        da_rod_raw,
        xp.where(p.growth_area_coupling == 2, da_sph_raw, da_exp_raw),
    )
    da_cell_ok = xp.isfinite(da_cell_raw) & (da_cell_raw >= 0.0)
    valid &= xp.all(da_cell_ok)
    da_cell = xp.where(da_cell_ok, da_cell_raw, 0.0)

    patch_live = p.growth_patch & active_m & active_c[p.membrane_cell]
    da_patch_raw = xp.where(
        patch_live, p.growth_patch_area_fraction * da_cell[p.membrane_cell], 0.0
    )
    dc_patch_raw = p.growth_specific_capacitance * da_patch_raw
    du_chan_raw = xp.where(active_ch, p.growth_density * da_patch_raw[p.channel_membranes], 0.0)

    da_patch_ok = xp.isfinite(da_patch_raw) & (da_patch_raw >= 0.0)
    dc_patch_ok = xp.isfinite(dc_patch_raw) & (dc_patch_raw >= 0.0)
    du_chan_ok = xp.isfinite(du_chan_raw) & (du_chan_raw >= 0.0)
    valid &= xp.all(da_patch_ok) & xp.all(dc_patch_ok) & xp.all(du_chan_ok)

    da_patch = xp.where(da_patch_ok, da_patch_raw, 0.0)
    dc_patch = xp.where(dc_patch_ok, dc_patch_raw, 0.0)
    du_chan = xp.where(du_chan_ok, du_chan_raw, 0.0)

    # Form next area/capacitance increments once and reconstruct endpoints from declared
    # anchors so validity, capacitance field refresh, and stored state agree bitwise.
    a_inc_raw = state.membrane_area_increment_m2
    a_inc_ok = xp.isfinite(a_inc_raw)
    valid &= xp.all(xp.where(active_m, a_inc_ok, True))
    safe_a_inc_old = xp.where(a_inc_ok, a_inc_raw, 0.0)
    a_inc_new_raw = safe_a_inc_old + da_patch
    a_inc_new_ok = xp.isfinite(a_inc_new_raw)
    valid &= xp.all(xp.where(active_m, a_inc_new_ok, True))
    safe_a_inc_new = xp.where(a_inc_new_ok, a_inc_new_raw, safe_a_inc_old)
    a_new_raw = p.membrane_area + safe_a_inc_new
    a_new_ok = xp.isfinite(a_new_raw) & (a_new_raw > 0.0)
    valid &= xp.all(xp.where(active_m, a_new_ok, True))

    c_inc_raw = state.membrane_capacitance_increment_F
    c_inc_ok = xp.isfinite(c_inc_raw)
    valid &= xp.all(xp.where(active_m, c_inc_ok, True))
    safe_c_inc_old = xp.where(c_inc_ok, c_inc_raw, 0.0)
    c_inc_new_raw = safe_c_inc_old + dc_patch
    c_inc_new_ok = xp.isfinite(c_inc_new_raw)
    valid &= xp.all(xp.where(active_m, c_inc_new_ok, True))
    safe_c_inc_new = xp.where(c_inc_new_ok, c_inc_new_raw, safe_c_inc_old)
    c_new_raw = p.membrane_capacitance + safe_c_inc_new
    c_new_ok = xp.isfinite(c_new_raw) & (c_new_raw > 0.0)
    valid &= xp.all(xp.where(active_m, c_new_ok, True))
    safe_c_new = xp.where(active_m & c_new_ok, c_new_raw, view.membrane_capacitance)

    # Exact chemical volume-dilution work Psi_cell(n; V_old -> V_new).
    n_sc = p.amount_reference + state.amount_increment
    psi_step, psi_mag, psi_ok = cell_volume_change_pJ(
        n_sc, safe_v_old, safe_v_new, p, active_c, xp=xp
    )
    valid &= xp.all(psi_ok) & xp.all(xp.isfinite(psi_step)) & xp.all(xp.isfinite(psi_mag))

    # Exact fixed-charge capacitance relaxation energy (guaranteed dc_patch >= 0 and finite).
    bound = adapter.inner_layout(p)
    moving_cap = xp.any(dc_patch > 0.0)
    image, squares, cap_mag, cap_exact = _capacitance_change(
        state, view, dc_patch, safe_c_new, bound, xp=xp
    )
    image = xp.where(moving_cap, image, 0.0)
    squares = xp.where(moving_cap, squares, 0.0)
    cap_mag = xp.where(moving_cap, cap_mag, 0.0)
    work_elec = 1e12 * p.boundary_V * image
    n_act_m = xp.maximum(entity_sum(active_m, axis=None, xp=xp), 1)
    spread_elec = entity_sum(xp.abs(work_elec), axis=None, xp=xp) / n_act_m
    cap_mag = cap_mag + xp.where(moving_cap & active_m, spread_elec, 0.0)

    is_work_mode = p.growth_capacitance_mode == 1
    cap_heat = xp.where(is_work_mode, 0.0, squares)
    cap_work = xp.where(is_work_mode, -squares, 0.0)

    valid &= (
        xp.all(xp.isfinite(image))
        & xp.all(xp.isfinite(squares) & (squares >= 0.0))
        & xp.all(xp.isfinite(cap_mag) & (cap_mag >= 0.0))
        & xp.where(moving_cap, cap_exact, True)
    )

    # Enforce dilute-suspension volume fraction cap when composed with continuum_field_exchange@1.
    valid &= _growth_dilute_cap_ok(state, safe_v_new, active_c, p, xp=xp)

    new = state._replace(
        growth_volume_increment_pL=safe_v_inc_new,
        growth_booked_volume_pL=state.growth_booked_volume_pL + dv,
        membrane_area_increment_m2=safe_a_inc_new,
        membrane_capacitance_increment_F=safe_c_inc_new,
        population_abundance_increment=state.population_abundance_increment + du_chan,
        growth_inserted_area_m2=state.growth_inserted_area_m2 + da_patch,
        growth_inserted_capacitance_F=state.growth_inserted_capacitance_F + dc_patch,
        growth_inserted_units=state.growth_inserted_units + du_chan,
        electrode_charge_transferred_C=state.electrode_charge_transferred_C + image,
        electrode_work_pJ=state.electrode_work_pJ + work_elec,
        growth_image_charge_C=state.growth_image_charge_C + xp.abs(image),
        growth_volume_work_pJ=state.growth_volume_work_pJ + psi_step,
        growth_cap_dissipated_energy_pJ=state.growth_cap_dissipated_energy_pJ + cap_heat,
        growth_cap_work_pJ=state.growth_cap_work_pJ + cap_work,
        growth_energy_magnitude_pJ=state.growth_energy_magnitude_pJ + psi_mag,
        growth_cap_energy_magnitude_pJ=state.growth_cap_energy_magnitude_pJ + cap_mag,
    )
    moving = valid & (xp.any(dv > 0.0) | xp.any(da_patch > 0.0))
    out = type(state)(*(xp.where(moving, a, b) for a, b in zip(new, state, strict=True)))
    return out, valid


def own_valid(state, p, *, xp):
    has_div = "division_active_cell_mask" in type(state)._fields
    active_c = (state.division_active_cell_mask > 0) if has_div else p.active
    valid = xp.asarray(True)
    for name, mask, nonneg in (
        ("growth_volume_increment_pL", active_c if has_div else p.growth_cell, not has_div),
        ("growth_booked_volume_pL", p.growth_cell, True),
        ("growth_inserted_area_m2", p.growth_patch, True),
        ("growth_inserted_capacitance_F", p.growth_patch, True),
        ("growth_inserted_units", p.channel_active, True),
        ("growth_image_charge_C", p.reservoir, True),
        ("growth_volume_work_pJ", p.growth_cell, False),
        ("growth_cap_dissipated_energy_pJ", p.membrane_active, True),
        ("growth_cap_work_pJ", p.membrane_active, False),
        ("growth_energy_magnitude_pJ", p.growth_cell, True),
        ("growth_cap_energy_magnitude_pJ", p.membrane_active, True),
    ):
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value))
        if nonneg:
            valid &= xp.all(value >= 0.0)
        valid &= xp.all(xp.where(mask, True, value == 0.0))
    vols = p.volume + state.growth_volume_increment_pL
    vols_ok = xp.isfinite(vols) & (vols > 0.0)
    valid &= xp.all(xp.where(active_c, vols_ok, True))
    valid &= _growth_dilute_cap_ok(state, vols, active_c, p, xp=xp)
    return valid


def _capacitor_view(state, p, *, xp):
    """(@3 layout with current membrane capacitances & field arrays refreshed, declared layout)."""
    bound = adapter.inner_layout(p)
    values = dict(membrane_capacitance=membrane_state.capacitance(state, p, xp=xp))
    return adapter.refresh_field(bound._replace(**values), bound, xp=xp), bound


# ------------------------------------------------------------------ the operator class


class CellGrowth(Operator):
    LAW_ID = LAW_ID
    STEP_ID = STEP_ID
    SPLIT = True
    RK4 = "split"
    BOOKS_AT_VIEW = True
    VIEW_FOLLOWS_SPLIT = True
    STATE_AXES = STATE_AXES
    HEAT_FIELDS = ("growth_cap_dissipated_energy_pJ",)
    WORK_FIELDS = ("growth_volume_work_pJ", "growth_cap_work_pJ")
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = CONTROL_FIELDS
    EXPERIMENT_KEYS = (CONTROLS_KEY,)
    VIEW_FIELDS = ("volume",)
    VIEW_READS = ("membrane_area", "membrane_capacitance")
    ACCEPTS_WRITES = {"growth_volume_increment_pL": ("growth_volume",)}
    ENTITY_WRITES = {
        "membrane_area_increment_m2": ("growth_inserted_area_m2",),
        "membrane_capacitance_increment_F": ("growth_inserted_capacitance_F",),
        "population_abundance_increment": ("growth_inserted_units",),
        "electrode_charge_transferred_C": ("growth_image_charge_C",),
        "electrode_work_pJ": (
            "growth_cap_dissipated_energy_pJ",
            "growth_cap_work_pJ",
            "growth_cap_energy_magnitude_pJ",
        ),
    }
    REQUIRES = (membrane_state.LAW_ID,)
    LEDGERS = LEDGERS
    LEDGER_DIAGNOSTICS = LEDGER_DIAGNOSTICS
    LEDGER_MESSAGE = LEDGER_MESSAGE
    READOUT_COLUMNS = READOUT_COLUMNS
    OBSERVATION_AXES = OBSERVATION_AXES
    UNITS = UNITS
    RECORD_KINDS = RECORD_KINDS
    VIEW_LAYERS = (
        {
            "id": "cell_growth",
            "label": "Continuous cell volume and membrane growth",
            "representation": "simulated",
        },
    )

    # ------------------------------------------------------------ run view metadata

    def view_sets(self, spec, declaration):
        return {
            "growth_summary": {
                "id": "growth_summary",
                "ids": ("world",),
                "holds": "world-wide growth diagnostic summary",
            }
        }

    def view_events(self, spec, declaration, schedule):
        layer = self.VIEW_LAYERS[0]["id"]
        events = list(super().view_events(spec, declaration, schedule))
        for s in schedule:
            for c in s.changes:
                if c.time > 0.0:
                    events.append(
                        dict(
                            time=float(c.time),
                            kind="growth_rate_change",
                            layer=layer,
                            at={"cell": s.cell_id},
                            label=(
                                f"{s.cell_id} growth rate -> "
                                f"{c.volume_rate_pL_per_s:.6g} pL/s"
                            ),
                        )
                    )
        return tuple(sorted(events, key=lambda e: (e["time"], e["kind"], e["label"])))

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_declaration(raw, base)

    def to_dict(self, declaration, base):
        return declaration_to_dict(declaration)

    def parse_schedule(self, raw, base, declaration):
        return parse_controls(raw, base, declaration)

    def schedule_to_dict(self, schedule, base, declaration):
        return controls_to_dict(schedule)

    def schedule_times(self, schedule):
        return tuple(sorted({c.time for s in schedule for c in s.changes if c.time > 0.0}))

    def value_at(self, schedule, time):
        return tuple(rates_at(s, time) for s in schedule)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        cells = [c.id for c in spec.model.cells]
        slots = [cells.index(s.cell_id) for s in schedule]
        v_rates = np.zeros((len(records), spec.execution.capacity), dtype=np.float64)
        a_rates = np.zeros((len(records), spec.execution.capacity), dtype=np.float64)
        for i, rec in enumerate(records):
            for k, slot in enumerate(slots):
                v_rates[i, slot] = rec[k][0]
                a_rates[i, slot] = rec[k][1]
        return v_rates[indices], a_rates[indices]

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

    def inner_check_spec(self, check_spec, spec, declaration, schedule):
        """Largest scheduled membrane area over smallest (declared) capacitance & volume (R5)."""
        added = scheduled_area_added_m2(spec, declaration, schedule)
        if not any(v > 0.0 for v in added.values()):
            return check_spec
        m = check_spec.model
        membranes = tuple(
            replace(p, area_m2=p.area_m2 + added[p.id]) if added.get(p.id) else p
            for p in m.membranes
        )
        return replace(check_spec, model=replace(m, membranes=membranes))

    def batch_signature(self, declaration):
        return (
            LAW_ID,
            tuple(
                (c.cell_id, c.area_coupling, tuple(p.membrane_id for p in c.patches))
                for c in declaration.cells
            ),
            declaration.capacitance_accounting,
        )

    def working_size(self, spec):
        x = spec.execution
        return 8 * (x.capacity + x.extracellular_capacity) ** 2 + 12 * (
            x.capacity + x.membrane_capacity
        )

    def summary(self, spec, declaration, schedule, history):
        return {
            "cell_growth_law": LAW_ID,
            "cell_growth_step": STEP_ID,
            "cell_growth_capacitance_accounting": declaration.capacitance_accounting,
            "cell_growth_max_dilute_volume_fraction": declaration.max_dilute_volume_fraction,
            "cell_growth_cells": {
                c.cell_id: {
                    "area_coupling": c.area_coupling,
                    "radius_m": c.radius_m,
                    "initial_length_m": c.initial_length_m,
                    "patches": {
                        p.membrane_id: {
                            "specific_capacitance_F_per_m2": p.specific_capacitance_F_per_m2,
                            "area_fraction": p.area_fraction,
                            "population_densities_per_m2": dict(p.densities),
                        }
                        for p in c.patches
                    },
                }
                for c in declaration.cells
            },
            "cell_growth_rk4": "exact half-steps around the inner RK4 step",
        }

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(spec, declaration, inner_layout)

    # ------------------------------------------------------------ step parts

    def view(self, state, p, q, *, xp):
        return dict(volume=p.volume + state.growth_volume_increment_pL)

    def half_step(self, state, h, control, p, *, xp, view=None):
        if view is None:
            raise ConfigError(f"{LAW_ID} requires the composite's view (BOOKS_AT_VIEW)")
        return grow_half_step(state, h, control, p, view, xp=xp)

    def control_valid(self, control, p, *, xp):
        vr = control.growth_volume_rate_pL_s
        ar = control.growth_area_rate_m2_s
        vr_ok = xp.isfinite(vr) & (vr >= 0.0)
        ar_ok = xp.isfinite(ar) & (ar >= 0.0)
        ok = xp.all(vr_ok) & xp.all(ar_ok)
        ok &= xp.all(xp.where(vr_ok & (vr > 0.0), p.growth_cell, True))
        ok &= xp.all(
            xp.where(
                ar_ok & (ar > 0.0),
                p.growth_cell & (p.growth_area_coupling == 0) & p.growth_cell_has_patch,
                True,
            )
        )
        return ok

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid(state, p, xp=xp) & self.control_valid(control, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        active_c = (
            row.division_active_cell_mask > 0
            if "division_active_cell_mask" in type(row)._fields
            else p.active
        )
        n_sc = p.amount_reference + row.amount_increment
        v_cur = p.volume + row.growth_volume_increment_pL
        psi_bridge, _, psi_ok = cell_volume_change_pJ(n_sc, p.volume, v_cur, p, active_c, xp=xp)
        psi_bridge = xp.where(psi_ok, psi_bridge, xp.nan)
        cap_energy = xp.asarray(0.0, dtype=xp.float64)
        cap_electrode = xp.zeros_like(p.boundary_V)
        if "view_energy_reference_pJ" not in type(p)._fields:
            view, bound = _capacitor_view(row, p, xp=xp)
            cap_energy, cap_electrode, _, _ = adapter.view_capacitor_terms(row, view, bound, xp=xp)
        result["energy"] = (
            result["energy"]
            + cap_energy
            + entity_sum(psi_bridge, axis=None, xp=xp)
            + entity_sum(row.growth_cap_dissipated_energy_pJ, axis=None, xp=xp)
            - entity_sum(row.growth_volume_work_pJ, axis=None, xp=xp)
            - entity_sum(row.growth_cap_work_pJ, axis=None, xp=xp)
        )
        result["electrode"] = result["electrode"] - cap_electrode
        return result, self.own_ledgers(row, p, xp=xp)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        active_c = (
            row.division_active_cell_mask > 0
            if "division_active_cell_mask" in type(row)._fields
            else p.active
        )
        n_sc = p.amount_reference + row.amount_increment
        v_cur = p.volume + row.growth_volume_increment_pL
        _, psi_mag, _ = cell_volume_change_pJ(n_sc, p.volume, v_cur, p, active_c, xp=xp)
        cap_e_mag = xp.asarray(0.0, dtype=xp.float64)
        cap_q_mag = xp.zeros_like(p.boundary_V)
        if "view_energy_reference_pJ" not in type(p)._fields:
            view, bound = _capacitor_view(row, p, xp=xp)
            _, _, cap_e_mag, cap_q_mag = adapter.view_capacitor_terms(row, view, bound, xp=xp)
        image = row.growth_image_charge_C + cap_q_mag
        magnitudes[4] = image if magnitudes[4] is None else magnitudes[4] + image
        charge = entity_sum(row.growth_image_charge_C, axis=None, xp=xp)
        magnitudes[5] = charge if magnitudes[5] is None else magnitudes[5] + charge
        energy_mag = (
            cap_e_mag
            + entity_sum(psi_mag, axis=None, xp=xp)
            + entity_sum(row.growth_energy_magnitude_pJ, axis=None, xp=xp)
            + entity_sum(row.growth_cap_energy_magnitude_pJ, axis=None, xp=xp)
        )
        magnitudes[6] = energy_mag if magnitudes[6] is None else magnitudes[6] + energy_mag
        return magnitudes

    def own_ledgers(self, row, p, *, xp):
        return dict(growth_volume=row.growth_volume_increment_pL - row.growth_booked_volume_pL)

    def own_magnitudes(self, row, p, *, xp):
        return (xp.abs(row.growth_volume_increment_pL) + xp.abs(row.growth_booked_volume_pL),)

    def own_bounds(self, magnitudes, steps):
        rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
        return (FLOORS[0] + rounding * magnitudes[0],)

    def external_ledger_terms(self, ledgers, row, p, *, xp):
        booked = dict(
            membrane_area_entity=row.growth_inserted_area_m2,
            membrane_capacitance_entity=row.growth_inserted_capacitance_F,
            population_abundance_entity=row.growth_inserted_units,
        )
        return {k: v - booked[k] for k, v in ledgers.items()}

    def external_magnitude_terms(self, magnitudes, row, p, *, xp):
        booked = dict(
            membrane_area_entity=row.growth_inserted_area_m2,
            membrane_capacitance_entity=row.growth_inserted_capacitance_F,
            population_abundance_entity=row.growth_inserted_units,
        )
        return {k: v + xp.abs(booked[k]) for k, v in magnitudes.items()}

    # ------------------------------------------------------------ observations

    def observe(self, row, state, control, p, view, model, spec):
        active_c = (
            state.division_active_cell_mask > 0
            if "division_active_cell_mask" in type(state)._fields
            else p.active
        )
        vols = np.asarray(p.volume + state.growth_volume_increment_pL, dtype=np.float64)
        lengths = np.asarray(cell_lengths_m(state, p, xp=np), dtype=np.float64)
        cap_heat = np.asarray(state.growth_cap_dissipated_energy_pJ, dtype=np.float64)
        cap_work = np.asarray(state.growth_cap_work_pJ, dtype=np.float64)
        max_phi = float(max_voxel_volume_fraction(state, vols, active_c, p, xp=np))
        columns = {k: getattr(state, k) for k in self.STATE_AXES}
        columns.update(
            growth_cell_volume_pL=vols,
            growth_cell_length_m=lengths,
            growth_cap_heat_pJ=cap_heat,
            growth_cap_electromechanical_work_equiv_pJ=-cap_heat + cap_work,
            max_voxel_volume_fraction=np.asarray([max_phi], dtype=np.float64),
        )
        return columns
