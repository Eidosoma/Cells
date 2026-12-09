"""Operator cells.operator.continuum_field_exchange@1: conservative moving-cell <-> 3D/nD
reaction-diffusion continuum field exchange via Coupled Finite-Extracellular-Node Staging (FR-84).

Design specification: docs/MOVING_FIELD_EXCHANGE_DESIGN.md (D142).

Each declared continuum port p binds 1-to-1 to a live finite @3 extracellular staging node o_p
(reservoir = False, V_{o_p} = V_vox). Over each exchange interval [t_m, t_{m+1}) of
K_exch * dt seconds (`exchange_then_diffuse` ordering):
1. Start-of-interval event (step_count % K_exch == 0): evaluates the compact normalized overlap
   footprint (`nearest`, `trilinear`, or `gaussian_3x3x3`) directly on raw voxel inventories
   N(t_m), stages o_p via ENTITY_WRITES (`extracellular_amount_increment`), books exact restage
   amount and free-energy jumps (`field_restage_delta_fmol`, `field_restage_free_energy_pJ`), and
   latches the 6 audit fields (`field_interval_sample_time_s`, `field_anchored_voxels`,
   `field_anchored_weights`, `field_sampled_concentration_mM`, ...).
2. Inner @3 steps: live finite staging node o_p depletes or loads self-consistently inside @3's
   IMEX stages (zero holding-work discrepancy), closing both mid-interval and boundary ledgers.
3. End-of-interval second half-step ((step_count + 1) % K_exch == 0): unstages signed net
   transfer dS = n_in - n_out onto the anchored stencil voxels using Theorem 3 exact
   finite-amplitude uptake/secretion thermodynamics (booking manifestly non-negative
   `field_stencil_dissipated_energy_pJ >= 0`), then advances 3D Strang-split ADI Crank-Nicolson
   diffusion (booking `field_diff_dissipated_energy_pJ >= 0`, `field_bc_source_fmol`,
   `field_bc_sink_fmol`, and `field_bc_work_pJ`).

Phase 1 scope (CPU FP64, single cell with 1 shared port or P >= 2 disjoint-footprint ports,
neutral grid species only). GPU, RK4, projective, fine_windows, X2 (energy_check), multi-cell
continuum coupling, overlapping footprints, charged continuum species, and stage-read continuum
species are refused fail-closed with named errors.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.laws.electrochemistry import R
from cells.models import surface_pump as first
from cells.numerics import continuum_grid as cg
from cells.numerics.clock_instants import ON_THE_GRID, on_grid
from cells.numerics.compensated_sum import add_total_term, compensated_axis_sum
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import species_common as common
from cells.operators.contract import Change, Operator, Read, check_declarations
from cells.registry import species_registry

LAW_ID = "cells.operator.continuum_field_exchange@1"
STEP_ID = "adi_cn_finite_staging_exchange@1"
TRAJECTORIES_KEY = "continuum_field_trajectories"

STEP_RTOL = 1e-6
VOLUME_RTOL = 1e-12
INITIAL_STAGE_RTOL = 1e-12
MATERIAL_FLOOR_FMOL = 1e-12
ENERGY_FLOOR_PJ = 3e-12
WEIGHT_SUM_ULPS = 16.0

FACE_KEYS = ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")
INITIAL_FORMS = ("uniform", "linear_gradient", "gaussian_pulse", "explicit_array")
OVERLAP_DISJOINT = "disjoint_only"
OVERLAP_PARTITIONED = "volume_partitioned"
OVERLAP_MODES = (OVERLAP_DISJOINT, OVERLAP_PARTITIONED)

# Named fail-closed refusal prefixes (§4.2 & Phase 2a §5.4)
CHARGED_SPECIES = "charged_species_phase1"
STAGE_READ_SPECIES = "stage_read_species_phase1"
PORT_MUST_BE_FINITE = "port_must_be_finite"
PORT_VOLUME_MISMATCH = "port_volume_mismatch"
PORT_NON_NEUTRAL = "port_non_neutral_membrane_phase1"
MULTI_CELL = "multi_cell_phase1"
INITIAL_STAGE_MISMATCH = "initial_stage_mismatch"
INVALID_GRID = "invalid_grid"
TRAJECTORY_OOB = "trajectory_out_of_bounds"
INVALID_INTERVAL = "invalid_exchange_interval"
STIFF_SUBSTEPS = "stiff_diffusion_substeps"
UNSUPPORTED_COMP = "unsupported_composition"
OVERLAPPING_PORTS = "overlapping_port_footprints_phase1"
PORT_NONGRID_MOVER = "port_nongrid_mover_on_overlapping_port"
INVALID_OVERLAP_MODE = "invalid_overlap_mode"
VOLUME_PARTITION_INVARIANT = "volume_partition_invariant"

STATE_AXES = {
    "field_amount_fmol": ["field_species", "field_z", "field_y", "field_x"],
    "field_bc_source_fmol": ["field_species"],
    "field_bc_sink_fmol": ["field_species"],
    "field_bc_work_pJ": ["field_species"],
    "field_diff_dissipated_energy_pJ": ["field_species"],
    "field_stencil_dissipated_energy_pJ": ["field_port"],
    "field_restage_delta_fmol": ["field_species", "field_port"],
    "field_restage_free_energy_pJ": ["field_port"],
    "field_stage_inner_energy_pJ": ["field_port"],
    "field_stage_in_amount_fmol": ["field_species", "field_port"],
    "field_sampled_concentration_mM": ["field_species", "field_port"],
    "field_post_exchange_concentration_mM": ["field_species", "field_port"],
    "field_interval_uptake_fmol": ["field_species", "field_port"],
    "field_last_interval_uptake_fmol": ["field_species", "field_port"],
    "field_debited_fmol": ["field_species", "field_port"],
    "field_interval_sample_time_s": ["field_port"],
    "field_anchored_voxels": ["field_port", "field_stencil"],
    "field_anchored_weights": ["field_port", "field_stencil"],
    "field_energy_magnitude_pJ": ["field_species"],
    "field_step_count": ["field_clock"],
    "field_half_phase": ["field_clock"],
}

INTEGER_FIELDS = ("field_anchored_voxels", "field_step_count", "field_half_phase")

WORK_FIELDS = ("field_bc_work_pJ",)
HEAT_FIELDS = ("field_diff_dissipated_energy_pJ", "field_stencil_dissipated_energy_pJ")

LAYOUT_FIELDS = (
    "field_species_rows",
    "field_port_outside_slots",
    "field_port_footprint_kind",
    "field_port_gaussian_sigma_m",
    "field_low_m",
    "field_high_m",
    "field_spacing_m",
    "field_voxel_volume_pL",
    "field_dt_s",
    "field_exchange_interval_steps",
    "field_periodic_xyz",
    "field_bc_kind",
    "field_bc_dirichlet_mM",
    "field_substeps_xyz",
    "field_r_xyz",
    "field_thomas_x_cp",
    "field_thomas_x_inv_d",
    "field_thomas_x_sm_z",
    "field_thomas_x_sm_v0",
    "field_thomas_x_sm_vn",
    "field_thomas_x_sm_inv_denom",
    "field_thomas_x_sub_neg",
    "field_thomas_y_cp",
    "field_thomas_y_inv_d",
    "field_thomas_y_sm_z",
    "field_thomas_y_sm_v0",
    "field_thomas_y_sm_vn",
    "field_thomas_y_sm_inv_denom",
    "field_thomas_y_sub_neg",
    "field_thomas_z_cp",
    "field_thomas_z_inv_d",
    "field_thomas_z_sm_z",
    "field_thomas_z_sm_v0",
    "field_thomas_z_sm_vn",
    "field_thomas_z_sm_inv_denom",
    "field_thomas_z_sub_neg",
    "field_initial_amount_fmol",
)

CONTROL_FIELDS = (
    "field_port_anchor_time_s",
    "field_port_anchor_position_m",
    "field_port_velocity_m_per_s",
)

LEDGERS = ("field_material", "field_debit_sync", "field_grid_energy")
LEDGER_DIAGNOSTICS = (
    "field_material_error_fmol",
    "field_debit_sync_error_fmol",
    "field_grid_energy_error_pJ",
)
LEDGER_MESSAGE = "Continuum field exchange accounting failed: "

RECORD_KINDS = MappingProxyType(
    {
        "field_amount_fmol": "amount",
        "field_bc_source_fmol": "cumulative",
        "field_bc_sink_fmol": "cumulative",
        "field_bc_work_pJ": "cumulative",
        "field_diff_dissipated_energy_pJ": "cumulative",
        "field_stencil_dissipated_energy_pJ": "cumulative",
        "field_restage_delta_fmol": "cumulative",
        "field_restage_free_energy_pJ": "cumulative",
        "field_stage_inner_energy_pJ": "cumulative",
        "field_stage_in_amount_fmol": "level",
        "field_sampled_concentration_mM": "level",
        "field_post_exchange_concentration_mM": "level",
        "field_interval_uptake_fmol": "amount",
        "field_last_interval_uptake_fmol": "level",
        "field_debited_fmol": "cumulative",
        "field_interval_sample_time_s": "level",
        "field_anchored_voxels": "level",
        "field_anchored_weights": "level",
        "field_energy_magnitude_pJ": "cumulative",
        "field_step_count": "cumulative",
        "field_half_phase": "level",
    }
)

UNITS = MappingProxyType(
    {
        "field_anchored_voxels": "1",
        "field_anchored_weights": "1",
        "field_step_count": "1",
        "field_half_phase": "1",
    }
)

ORIENTATION = MappingProxyType(
    {
        "field_debited_fmol": {
            "from": "field",
            "to": "cell",
            "says": "positive for cumulative signed net solute uptake from the staging node into the cell (and debited from the continuum field footprint)",
        },
        "field_interval_uptake_fmol": {
            "from": "staging",
            "to": "cell",
            "says": "positive for pending mid-interval signed net solute uptake from the staging node into the cell (to be debited from the continuum field footprint at interval end)",
        },
        "field_last_interval_uptake_fmol": {
            "from": "field",
            "to": "cell",
            "says": "positive for signed net solute uptake from the staging node into the cell (and debited from the continuum field footprint) over the most recently completed exchange interval",
        },
    }
)

OVERLAP_STATE_AXES = STATE_AXES | {
    "field_stage_volume_scale": ["field_port"],
    "field_volume_gauge_energy_pJ": ["field_port"],
    "field_last_interval_slot_debit_fmol": ["field_species", "field_port", "field_stencil"],
}

OVERLAP_LAYOUT_FIELDS = (
    *LAYOUT_FIELDS,
    "field_port_outside_mask",
)

OVERLAP_RECORD_KINDS = MappingProxyType(
    dict(RECORD_KINDS)
    | {
        "field_stage_volume_scale": "level",
        "field_volume_gauge_energy_pJ": "cumulative",
        "field_last_interval_slot_debit_fmol": "level",
    }
)

OVERLAP_UNITS = MappingProxyType(
    dict(UNITS)
    | {
        "field_stage_volume_scale": "1",
    }
)

OVERLAP_ORIENTATION = MappingProxyType(
    dict(ORIENTATION)
    | {
        "field_last_interval_slot_debit_fmol": {
            "from": "field",
            "to": "cell",
            "says": "positive for signed net solute debited from this stencil slot's voxel toward the cell over the most recently completed exchange interval (positive = from_field, summing over stencil slots to field_last_interval_uptake_fmol)",
        },
    }
)


def refusal(name: str, detail: str) -> ConfigError:
    return ConfigError(f"{LAW_ID}: {name}: {detail}")


# ------------------------------------------------------------------ immutable declaration types


@dataclass(frozen=True)
class BoundarySpec:
    kind: str  # "neumann" | "periodic" | "dirichlet"
    concentrations_mM: tuple = ()  # ((species_id, float), ...) for dirichlet


@dataclass(frozen=True)
class GridSpec:
    shape: tuple  # (nx, ny, nz) ints >= 1
    low_m: tuple  # (x0, y0, z0) floats
    spacing_m: tuple  # (dx, dy, dz) positive floats
    boundaries: tuple  # 6 BoundarySpecs in FACE_KEYS order

    @property
    def high_m(self) -> tuple:
        return tuple(
            self.low_m[d] + self.shape[d] * self.spacing_m[d] for d in range(3)
        )

    @property
    def voxel_volume_pL(self) -> float:
        return cg.PL_PER_M3 * self.spacing_m[0] * self.spacing_m[1] * self.spacing_m[2]


@dataclass(frozen=True)
class GaussianPulse:
    amplitude_mM: float
    center_m: tuple  # (cx, cy, cz)
    sigma_m: tuple  # (sx, sy, sz)


@dataclass(frozen=True)
class InitialFieldSpec:
    form: str  # one of INITIAL_FORMS
    concentration_mM: float | None = None  # uniform
    base_mM: float | None = None  # linear_gradient
    gradient_mM_per_m: tuple | None = None  # linear_gradient (gx, gy, gz)
    origin_m: tuple | None = None  # linear_gradient optional origin (ox, oy, oz)
    baseline_mM: float | None = None  # gaussian_pulse
    pulses: tuple = ()  # gaussian_pulse (GaussianPulse, ...)
    explicit_values_mM: tuple = ()  # explicit_array flat (Nz*Ny*Nx,) floats


@dataclass(frozen=True)
class FieldSpeciesSpec:
    identity: common.SpeciesIdentity
    diffusivity_m2_per_s: tuple  # (Dx, Dy, Dz) floats >= 0
    anisotropic: bool  # True if declared as 3-list, False if scalar
    initial: InitialFieldSpec


@dataclass(frozen=True)
class FootprintSpec:
    law: str  # "nearest" | "trilinear" | "gaussian_3x3x3"
    sigma_m: float | None = None


@dataclass(frozen=True)
class PortSpec:
    id: str
    outside_node: str
    footprint: FootprintSpec
    exchange_interval_steps: int
    initial_position_m: tuple | None = None


@dataclass(frozen=True)
class ContinuumFieldDeclaration:
    law: str
    grid: GridSpec
    species: tuple  # (FieldSpeciesSpec, ...)
    ports: tuple  # (PortSpec, ...)
    overlap_mode: str = OVERLAP_DISJOINT
    explicit_overlap_mode: bool = False


@dataclass(frozen=True)
class Waypoint:
    time: float
    position_m: tuple  # (x, y, z)


@dataclass(frozen=True)
class PortTrajectory:
    port_id: str
    waypoints: tuple  # (Waypoint, ...) strictly increasing times, starting at 0.0


@dataclass(frozen=True)
class TrajectorySchedule:
    # Only ports declared in experiment[TRAJECTORIES_KEY] appear in `trajectories`;
    # `resolved` holds one tuple of Waypoints per declared port in declaration.ports order.
    trajectories: tuple  # (PortTrajectory, ...) as declared
    resolved: tuple  # (tuple[Waypoint, ...], ...) per port in declaration.ports order
    end_time: float  # horizon end time (waypoints at t == end_time are terminal, not event times)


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


def _finite_float(value, what, *, name=INVALID_GRID):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise refusal(name, f"{what} must be a finite number")
    return float(value)


def _pos_float(value, what, *, name=INVALID_GRID):
    val = _finite_float(value, what, name=name)
    if val <= 0.0:
        raise refusal(name, f"{what} must be strictly positive, got {val!r}")
    return val


def _nonneg_float(value, what, *, name=INVALID_GRID):
    val = _finite_float(value, what, name=name)
    if val < 0.0:
        raise refusal(name, f"{what} must be non-negative, got {val!r}")
    return val


def _vec3(raw, what, *, positive=False, name=INVALID_GRID):
    if type(raw) is not list or len(raw) != 3:
        raise refusal(name, f"{what} must be a 3-element list")
    fn = _pos_float if positive else _finite_float
    return tuple(fn(v, f"{what}[{i}]", name=name) for i, v in enumerate(raw))


def _pos_in_box(pos, grid: GridSpec, what: str):
    low, high = grid.low_m, grid.high_m
    for d, axis in enumerate(("x", "y", "z")):
        if not (low[d] <= pos[d] <= high[d]):
            raise refusal(
                TRAJECTORY_OOB,
                f"{what} {axis}-coordinate {pos[d]!r} lies outside [{low[d]!r}, {high[d]!r}]",
            )


def _evaluate_initial_grid(grid: GridSpec, init: InitialFieldSpec, species_id: str) -> np.ndarray:
    """Deterministically build [Nz, Ny, Nx] initial concentration array (mM) on host."""
    nx, ny, nz = grid.shape
    low = np.asarray(grid.low_m, dtype=np.float64)
    dx = np.asarray(grid.spacing_m, dtype=np.float64)
    if init.form == "uniform":
        arr = np.full((nz, ny, nx), init.concentration_mM, dtype=np.float64)
    elif init.form == "linear_gradient":
        origin = np.asarray(init.origin_m if init.origin_m is not None else grid.low_m, dtype=np.float64)
        gx, gy, gz = init.gradient_mM_per_m
        xs = low[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx[0] - origin[0]
        ys = low[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dx[1] - origin[1]
        zs = low[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dx[2] - origin[2]
        # Left-associated scalar arithmetic matching FIELDS.md
        arr = ((init.base_mM + gx * xs[None, None, :]) + gy * ys[None, :, None]) + gz * zs[:, None, None]
    elif init.form == "gaussian_pulse":
        xs = low[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx[0]
        ys = low[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dx[1]
        zs = low[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dx[2]
        arr = np.full((nz, ny, nx), init.baseline_mM, dtype=np.float64)
        for pulse in init.pulses:
            cx, cy, cz = pulse.center_m
            sx, sy, sz = pulse.sigma_m
            r2 = (
                ((xs[None, None, :] - cx) / sx) ** 2
                + ((ys[None, :, None] - cy) / sy) ** 2
                + ((zs[:, None, None] - cz) / sz) ** 2
            )
            arr = arr + pulse.amplitude_mM * np.exp(-0.5 * r2)
    elif init.form == "explicit_array":
        arr = np.asarray(init.explicit_values_mM, dtype=np.float64).reshape((nz, ny, nx))
    else:
        raise refusal(INVALID_GRID, f"unknown initial form {init.form!r}")
    if not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        raise refusal(
            INVALID_GRID,
            f"initial concentration field for species {species_id!r} must be strictly positive and finite everywhere",
        )
    return arr


def _parse_initial_field(raw, grid: GridSpec, species_id: str) -> InitialFieldSpec:
    if not isinstance(raw, dict) or "form" not in raw:
        raise refusal(INVALID_GRID, f"species {species_id!r} initial must be an object with 'form'")
    form = raw["form"]
    if form not in INITIAL_FORMS:
        raise refusal(
            INVALID_GRID,
            f"species {species_id!r} initial form {form!r} must be one of {INITIAL_FORMS}",
        )
    if form == "uniform":
        _fields(raw, {"form", "concentration_mM"}, f"{LAW_ID} uniform initial")
        c = _pos_float(raw["concentration_mM"], f"species {species_id!r} concentration_mM")
        spec = InitialFieldSpec(form="uniform", concentration_mM=c)
    elif form == "linear_gradient":
        _fields_opt(
            raw,
            {"form", "base_mM", "gradient_mM_per_m"},
            f"{LAW_ID} linear_gradient initial",
            optional={"origin_m"},
        )
        base_mM = _finite_float(raw["base_mM"], f"species {species_id!r} base_mM")
        grad = _vec3(raw["gradient_mM_per_m"], f"species {species_id!r} gradient_mM_per_m")
        origin = (
            _vec3(raw["origin_m"], f"species {species_id!r} origin_m")
            if "origin_m" in raw and raw["origin_m"] is not None
            else None
        )
        spec = InitialFieldSpec(
            form="linear_gradient", base_mM=base_mM, gradient_mM_per_m=grad, origin_m=origin
        )
    elif form == "gaussian_pulse":
        _fields(raw, {"form", "baseline_mM", "pulses"}, f"{LAW_ID} gaussian_pulse initial")
        baseline = _pos_float(raw["baseline_mM"], f"species {species_id!r} baseline_mM")
        raw_pulses = raw["pulses"]
        if type(raw_pulses) is not list or not raw_pulses:
            raise refusal(INVALID_GRID, f"species {species_id!r} pulses must be a non-empty list")
        pulses = []
        for idx, entry in enumerate(raw_pulses):
            _fields(
                entry,
                {"amplitude_mM", "center_m", "sigma_m"},
                f"{LAW_ID} gaussian pulse {idx}",
            )
            amp = _finite_float(entry["amplitude_mM"], f"pulse {idx} amplitude_mM")
            center = _vec3(entry["center_m"], f"pulse {idx} center_m")
            raw_sig = entry["sigma_m"]
            if type(raw_sig) is list:
                sigma = _vec3(raw_sig, f"pulse {idx} sigma_m", positive=True)
            else:
                s_val = _pos_float(raw_sig, f"pulse {idx} sigma_m")
                sigma = (s_val, s_val, s_val)
            pulses.append(GaussianPulse(amp, center, sigma))
        spec = InitialFieldSpec(form="gaussian_pulse", baseline_mM=baseline, pulses=tuple(pulses))
    else:  # explicit_array
        _fields(raw, {"form", "concentration_mM"}, f"{LAW_ID} explicit_array initial")
        nx, ny, nz = grid.shape
        expected_n = nx * ny * nz
        raw_vals = raw["concentration_mM"]
        if type(raw_vals) is not list:
            raise refusal(INVALID_GRID, f"species {species_id!r} explicit_array must be a list")
        try:
            arr = np.asarray(raw_vals, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise refusal(
                INVALID_GRID, f"species {species_id!r} explicit_array values must be numeric"
            ) from exc
        if arr.ndim == 1 and arr.shape == (expected_n,):
            flat = arr
        elif arr.ndim == 3 and arr.shape == (nz, ny, nx):
            flat = arr.ravel()
        else:
            raise refusal(
                INVALID_GRID,
                f"species {species_id!r} explicit_array shape {arr.shape} does not match "
                f"({nz}, {ny}, {nx}) or ({expected_n},)",
            )
        if not np.all(np.isfinite(flat)) or not np.all(flat > 0.0):
            raise refusal(
                INVALID_GRID,
                f"species {species_id!r} explicit_array values must be strictly positive and finite",
            )
        spec = InitialFieldSpec(
            form="explicit_array", explicit_values_mM=tuple(float(v) for v in flat)
        )
    # Validate positivity across the entire grid at parse time.
    _evaluate_initial_grid(grid, spec, species_id)
    return spec


def _initial_field_to_dict(init: InitialFieldSpec) -> dict:
    if init.form == "uniform":
        return {"form": "uniform", "concentration_mM": init.concentration_mM}
    if init.form == "linear_gradient":
        out = {
            "form": "linear_gradient",
            "base_mM": init.base_mM,
            "gradient_mM_per_m": list(init.gradient_mM_per_m),
        }
        if init.origin_m is not None:
            out["origin_m"] = list(init.origin_m)
        return out
    if init.form == "gaussian_pulse":
        return {
            "form": "gaussian_pulse",
            "baseline_mM": init.baseline_mM,
            "pulses": [
                {
                    "amplitude_mM": p.amplitude_mM,
                    "center_m": list(p.center_m),
                    "sigma_m": (
                        p.sigma_m[0]
                        if p.sigma_m[0] == p.sigma_m[1] == p.sigma_m[2]
                        else list(p.sigma_m)
                    ),
                }
                for p in init.pulses
            ],
        }
    return {"form": "explicit_array", "concentration_mM": list(init.explicit_values_mM)}


def parse_declaration(raw, base) -> ContinuumFieldDeclaration:
    _fields_opt(
        raw,
        {"law", "grid", "species", "ports"},
        f"{LAW_ID} declaration",
        optional={"overlap_mode"},
    )
    if raw["law"] != LAW_ID:
        raise refusal(INVALID_GRID, f"requires law {LAW_ID}")
    if "overlap_mode" in raw:
        overlap_mode = raw["overlap_mode"]
        if type(overlap_mode) is not str or overlap_mode not in OVERLAP_MODES:
            raise refusal(
                INVALID_OVERLAP_MODE,
                f"overlap_mode {overlap_mode!r} must be one of {OVERLAP_MODES}",
            )
        explicit_overlap_mode = True
    else:
        overlap_mode = OVERLAP_DISJOINT
        explicit_overlap_mode = False

    # -------------------- grid --------------------
    raw_grid = raw["grid"]
    _fields(raw_grid, {"shape", "low_m", "spacing_m", "boundaries"}, f"{LAW_ID} grid")
    raw_shape = raw_grid["shape"]
    if type(raw_shape) is not list or len(raw_shape) != 3:
        raise refusal(INVALID_GRID, "grid.shape must be a 3-element list [Nx, Ny, Nz]")
    shape = []
    for i, n in enumerate(raw_shape):
        if type(n) is not int or n < 1:
            raise refusal(INVALID_GRID, f"grid.shape[{i}] must be a positive integer, got {n!r}")
        shape.append(n)
    shape = tuple(shape)
    total_voxels = shape[0] * shape[1] * shape[2]
    if total_voxels > cg.MAX_VOXELS:
        raise refusal(
            INVALID_GRID,
            f"grid has {total_voxels} voxels, exceeding MAX_VOXELS={cg.MAX_VOXELS}",
        )
    low_m = _vec3(raw_grid["low_m"], "grid.low_m")
    spacing_m = _vec3(raw_grid["spacing_m"], "grid.spacing_m", positive=True)

    # -------------------- species --------------------
    m = base.model
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    raw_species = raw["species"]
    if type(raw_species) is not list or not raw_species:
        raise refusal(INVALID_GRID, "species must be a non-empty list")

    # Pre-build temporary grid without boundaries so initial fields can validate coordinates
    dummy_grid = GridSpec(shape, low_m, spacing_m, ())
    species_list = []
    seen_species = set()
    for entry in raw_species:
        _fields(
            entry,
            {"id", "diffusivity_m2_per_s", "initial", "catalogue", "evidence"},
            f"{LAW_ID} species entry",
        )
        sid = identifier(entry["id"])
        if sid in seen_species:
            raise refusal(INVALID_GRID, f"species {sid!r} declared twice")
        if sid not in valence:
            raise refusal(INVALID_GRID, f"species {sid!r} is not declared by the inner model")
        if valence[sid] != 0:
            raise refusal(
                CHARGED_SPECIES,
                f"species {sid!r} has valence {valence[sid]}; Phase 1 admits neutral grid species only",
            )
        seen_species.add(sid)
        raw_d = entry["diffusivity_m2_per_s"]
        if type(raw_d) is list:
            if len(raw_d) != 3:
                raise refusal(INVALID_GRID, f"species {sid!r} diffusivity_m2_per_s list must have length 3")
            diff_xyz = tuple(
                _nonneg_float(v, f"species {sid!r} diffusivity_m2_per_s[{i}]")
                for i, v in enumerate(raw_d)
            )
            anisotropic = True
        else:
            d_val = _nonneg_float(raw_d, f"species {sid!r} diffusivity_m2_per_s")
            diff_xyz = (d_val, d_val, d_val)
            anisotropic = False
        ident = species_registry.parse_identity(entry["catalogue"], entry["evidence"], LAW_ID)
        init_spec = _parse_initial_field(entry["initial"], dummy_grid, sid)
        species_list.append(
            FieldSpeciesSpec(
                identity=common.SpeciesIdentity(sid, ident.catalogue, ident.evidence),
                diffusivity_m2_per_s=diff_xyz,
                anisotropic=anisotropic,
                initial=init_spec,
            )
        )
    species_tuple = tuple(species_list)
    species_order = tuple(s.identity.id for s in species_tuple)

    # -------------------- boundaries --------------------
    raw_bcs = raw_grid["boundaries"]
    _fields(raw_bcs, set(FACE_KEYS), f"{LAW_ID} grid.boundaries")
    bcs = []
    for face in FACE_KEYS:
        entry = raw_bcs[face]
        if not isinstance(entry, dict) or "kind" not in entry:
            raise refusal(INVALID_GRID, f"boundary {face} must be an object with 'kind'")
        kind = entry["kind"]
        if kind not in cg.BC_NAMES:
            raise refusal(
                INVALID_GRID,
                f"boundary {face} kind {kind!r} must be one of {tuple(cg.BC_NAMES)}",
            )
        if kind == "dirichlet":
            _fields(entry, {"kind", "concentration_mM"}, f"{LAW_ID} dirichlet boundary {face}")
            raw_c = entry["concentration_mM"]
            if not isinstance(raw_c, dict) or set(raw_c) != set(species_order):
                raise refusal(
                    INVALID_GRID,
                    f"dirichlet boundary {face} concentration_mM must map every grid species {list(species_order)}",
                )
            concs = tuple(
                (sid, _pos_float(raw_c[sid], f"boundary {face} concentration_mM[{sid!r}]"))
                for sid in species_order
            )
            bcs.append(BoundarySpec(kind="dirichlet", concentrations_mM=concs))
        else:
            _fields(entry, {"kind"}, f"{LAW_ID} boundary {face}")
            bcs.append(BoundarySpec(kind=kind))

    for axis_idx, (low_k, high_k) in enumerate((("x_low", "x_high"), ("y_low", "y_high"), ("z_low", "z_high"))):
        bl, bh = bcs[2 * axis_idx].kind, bcs[2 * axis_idx + 1].kind
        if (bl == "periodic") != (bh == "periodic"):
            raise refusal(
                INVALID_GRID,
                f"periodic boundary condition must be declared on both {low_k} and {high_k}",
            )
    grid = GridSpec(shape, low_m, spacing_m, tuple(bcs))
    v_vox = grid.voxel_volume_pL
    dx_min, dx_max = min(spacing_m), max(spacing_m)

    # -------------------- ports --------------------
    raw_ports = raw["ports"]
    if type(raw_ports) is not list or not raw_ports:
        raise refusal(INVALID_GRID, "ports must be a non-empty list")
    outside_map = {c.id: c for c in m.extracellular}
    ports = []
    seen_port_ids = set()
    seen_nodes = set()
    interval_steps_seen = None
    for entry in raw_ports:
        _fields_opt(
            entry,
            {"id", "outside_node", "footprint", "exchange_interval_steps"},
            f"{LAW_ID} port",
            optional={"initial_position_m"},
        )
        pid = identifier(entry["id"])
        if pid in seen_port_ids:
            raise refusal(INVALID_GRID, f"port id {pid!r} declared twice")
        seen_port_ids.add(pid)

        node_id = identifier(entry["outside_node"])
        if node_id not in outside_map:
            raise refusal(PORT_MUST_BE_FINITE, f"port {pid!r} references unknown outside_node {node_id!r}")
        if node_id in seen_nodes:
            raise refusal(PORT_MUST_BE_FINITE, f"outside_node {node_id!r} bound by more than one port")
        seen_nodes.add(node_id)
        node = outside_map[node_id]
        if node.reservoir:
            raise refusal(
                PORT_MUST_BE_FINITE,
                f"port {pid!r} outside_node {node_id!r} has reservoir=True; "
                "Coupled Finite-Extracellular-Node Staging requires reservoir=False",
            )
        if abs(node.volume_pL - v_vox) > VOLUME_RTOL * v_vox:
            raise refusal(
                PORT_VOLUME_MISMATCH,
                f"port {pid!r} outside_node {node_id!r} has volume {node.volume_pL!r} pL, "
                f"which does not match grid voxel volume {v_vox!r} pL",
            )

        raw_fp = entry["footprint"]
        if not isinstance(raw_fp, dict) or "law" not in raw_fp:
            raise refusal(INVALID_GRID, f"port {pid!r} footprint must be an object with 'law'")
        fp_law = raw_fp["law"]
        if fp_law not in cg.FOOTPRINT_NAMES:
            raise refusal(
                INVALID_GRID,
                f"port {pid!r} footprint law {fp_law!r} must be one of {tuple(cg.FOOTPRINT_NAMES)}",
            )
        if fp_law == "gaussian_3x3x3":
            _fields(raw_fp, {"law", "sigma_m"}, f"{LAW_ID} gaussian_3x3x3 footprint")
            sigma_m = _pos_float(raw_fp["sigma_m"], f"port {pid!r} footprint sigma_m")
            if not (0.25 * dx_min <= sigma_m <= 2.0 * dx_max):
                raise refusal(
                    INVALID_GRID,
                    f"port {pid!r} gaussian_3x3x3 sigma_m={sigma_m!r} must lie in "
                    f"[{0.25 * dx_min!r}, {2.0 * dx_max!r}]",
                )
            fp_spec = FootprintSpec(law=fp_law, sigma_m=sigma_m)
        else:
            _fields(raw_fp, {"law"}, f"{LAW_ID} footprint")
            fp_spec = FootprintSpec(law=fp_law)

        k_exch = entry["exchange_interval_steps"]
        if type(k_exch) is not int or k_exch < 1:
            raise refusal(
                INVALID_INTERVAL,
                f"port {pid!r} exchange_interval_steps must be an integer >= 1, got {k_exch!r}",
            )
        if interval_steps_seen is None:
            interval_steps_seen = k_exch
        elif k_exch != interval_steps_seen:
            raise refusal(
                INVALID_INTERVAL,
                f"Phase 1 requires uniform exchange_interval_steps across ports "
                f"({k_exch} != {interval_steps_seen})",
            )

        init_pos = None
        if "initial_position_m" in entry and entry["initial_position_m"] is not None:
            init_pos = _vec3(entry["initial_position_m"], f"port {pid!r} initial_position_m", name=TRAJECTORY_OOB)
            _pos_in_box(init_pos, grid, f"port {pid!r} initial_position_m")

        ports.append(PortSpec(pid, node_id, fp_spec, k_exch, init_pos))

    return ContinuumFieldDeclaration(
        LAW_ID,
        grid,
        species_tuple,
        tuple(ports),
        overlap_mode=overlap_mode,
        explicit_overlap_mode=explicit_overlap_mode,
    )


def declaration_to_dict(declaration: ContinuumFieldDeclaration) -> dict:
    if type(declaration) is not ContinuumFieldDeclaration:
        raise ConfigError("Require explicit immutable continuum field declaration")
    g = declaration.grid
    bcs_out = {}
    for face, bc in zip(FACE_KEYS, g.boundaries, strict=True):
        if bc.kind == "dirichlet":
            bcs_out[face] = {
                "kind": "dirichlet",
                "concentration_mM": dict(bc.concentrations_mM),
            }
        else:
            bcs_out[face] = {"kind": bc.kind}
    species_out = []
    for sp in declaration.species:
        cat = (
            None
            if sp.identity.catalogue is None
            else {"catalogue": sp.identity.catalogue[0], "entry": sp.identity.catalogue[1]}
        )
        species_out.append(
            {
                "id": sp.identity.id,
                "diffusivity_m2_per_s": (
                    list(sp.diffusivity_m2_per_s) if sp.anisotropic else sp.diffusivity_m2_per_s[0]
                ),
                "initial": _initial_field_to_dict(sp.initial),
                "catalogue": cat,
                "evidence": sp.identity.evidence,
            }
        )
    ports_out = []
    for pt in declaration.ports:
        fp = {"law": pt.footprint.law}
        if pt.footprint.sigma_m is not None:
            fp["sigma_m"] = pt.footprint.sigma_m
        item = {
            "id": pt.id,
            "outside_node": pt.outside_node,
            "footprint": fp,
            "exchange_interval_steps": pt.exchange_interval_steps,
        }
        if pt.initial_position_m is not None:
            item["initial_position_m"] = list(pt.initial_position_m)
        ports_out.append(item)
    out = {
        "law": declaration.law,
        "grid": {
            "shape": list(g.shape),
            "low_m": list(g.low_m),
            "spacing_m": list(g.spacing_m),
            "boundaries": bcs_out,
        },
        "species": species_out,
        "ports": ports_out,
    }
    if declaration.explicit_overlap_mode or declaration.overlap_mode != OVERLAP_DISJOINT:
        out["overlap_mode"] = declaration.overlap_mode
    return out


def parse_trajectories(raw, base, declaration: ContinuumFieldDeclaration) -> TrajectorySchedule:
    raw_traj = raw[TRAJECTORIES_KEY]
    if not isinstance(raw_traj, dict):
        raise refusal(TRAJECTORY_OOB, f"{TRAJECTORIES_KEY} must be an object mapping port id to waypoints")
    dt, end = base.execution.dt, base.experiment.end_time
    ports_by_id = {pt.id: pt for pt in declaration.ports}
    declared = []
    declared_map = {}
    for pid, wps_raw in raw_traj.items():
        if pid not in ports_by_id:
            raise refusal(TRAJECTORY_OOB, f"{TRAJECTORIES_KEY} names unknown port {pid!r}")
        if type(wps_raw) is not list or not wps_raw:
            raise refusal(TRAJECTORY_OOB, f"trajectory for port {pid!r} must be a non-empty list")
        wps = []
        for idx, item in enumerate(wps_raw):
            _fields(item, {"time", "position_m"}, f"{TRAJECTORIES_KEY}[{pid!r}][{idx}]")
            t = _finite_float(item["time"], f"port {pid!r} waypoint {idx} time", name=TRAJECTORY_OOB)
            if t < 0.0 or t > end:
                raise refusal(
                    TRAJECTORY_OOB,
                    f"port {pid!r} waypoint {idx} time {t!r} lies outside [0, {end!r}]",
                )
            if t > 0.0 and on_grid(t, dt) is None:
                raise refusal(
                    TRAJECTORY_OOB,
                    f"port {pid!r} waypoint {idx} time {t!r} must be {ON_THE_GRID}",
                )
            if idx == 0 and t != 0.0:
                raise refusal(TRAJECTORY_OOB, f"port {pid!r} trajectory must begin at time 0.0")
            if idx > 0 and t <= wps[-1].time:
                raise refusal(
                    TRAJECTORY_OOB,
                    f"port {pid!r} waypoint times must strictly increase ({t!r} <= {wps[-1].time!r})",
                )
            pos = _vec3(item["position_m"], f"port {pid!r} waypoint {idx} position_m", name=TRAJECTORY_OOB)
            _pos_in_box(pos, declaration.grid, f"port {pid!r} waypoint {idx} position_m")
            wps.append(Waypoint(t, pos))
        pt = ports_by_id[pid]
        if pt.initial_position_m is not None and pt.initial_position_m != wps[0].position_m:
            raise refusal(
                TRAJECTORY_OOB,
                f"port {pid!r} initial_position_m {pt.initial_position_m!r} does not match "
                f"trajectory t=0 position {wps[0].position_m!r}",
            )
        traj = PortTrajectory(pid, tuple(wps))
        declared.append(traj)
        declared_map[pid] = traj.waypoints

    resolved = []
    for pt in declaration.ports:
        if pt.id in declared_map:
            resolved.append(declared_map[pt.id])
        else:
            if pt.initial_position_m is None:
                raise refusal(
                    TRAJECTORY_OOB,
                    f"stationary port {pt.id!r} omitted from {TRAJECTORIES_KEY} must declare initial_position_m",
                )
            resolved.append((Waypoint(0.0, pt.initial_position_m),))
    return TrajectorySchedule(tuple(declared), tuple(resolved), float(end))


def trajectories_to_dict(schedule: TrajectorySchedule) -> dict:
    if type(schedule) is not TrajectorySchedule:
        raise ConfigError("Require explicit immutable trajectory schedule")
    return {
        TRAJECTORIES_KEY: {
            traj.port_id: [
                {"time": wp.time, "position_m": list(wp.position_m)} for wp in traj.waypoints
            ]
            for traj in schedule.trajectories
        }
    }


def _segment_at(waypoints: tuple, time: float) -> tuple:
    """Piecewise-constant linear segment (anchor_time, pos0_xyz, vel_xyz) active at `time`."""
    times = [wp.time for wp in waypoints]
    k = bisect_right(times, time) - 1
    if k < 0:
        k = 0
    wp0 = waypoints[k]
    if k + 1 < len(waypoints):
        wp1 = waypoints[k + 1]
        dt_seg = wp1.time - wp0.time
        vel = tuple((wp1.position_m[d] - wp0.position_m[d]) / dt_seg for d in range(3))
    else:
        vel = (0.0, 0.0, 0.0)
    return (wp0.time, wp0.position_m, vel)


def segments_at(schedule: TrajectorySchedule, time: float) -> tuple:
    return tuple(_segment_at(wps, time) for wps in schedule.resolved)


def _max_stencil_size(declaration: ContinuumFieldDeclaration) -> int:
    return max(cg.FOOTPRINT_SIZES[cg.FOOTPRINT_NAMES[pt.footprint.law]] for pt in declaration.ports)


def uses_overlapping_staging(spec_model) -> bool:
    """True iff spec_model declares continuum_field_exchange@1 with Law A* overlapping staging
    (`overlap_mode == 'volume_partitioned'`). Returns False on every non-field and Phase 1 world
    to preserve exact D148 static-absence."""
    for decl in getattr(spec_model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            return getattr(decl, "overlap_mode", OVERLAP_DISJOINT) == OVERLAP_PARTITIONED
    return False


# ------------------------------------------------------------------ definition & rotor checks


def _stage_read_nodes(spec) -> set[str]:
    """Return every node (cell or outside) named by a declared stage_read kind."""
    from cells.registry import kind_registry

    registry = kind_registry.active()
    nodes = set()
    for kind_id, decl in getattr(spec.model, "kinds", ()):
        kind = registry.lookup(kind_id)
        if kind.stage_read is not None and kind.stage_rows is not None:
            for row in kind.stage_rows(decl):
                if isinstance(row, (tuple, list)) and len(row) >= 2:
                    nodes.add(row[1])
    return nodes


def _stage_read_species(spec) -> set[str]:
    """Return every species row held by a declared stage_read kind (e.g. cells.kind.rapid_proton_buffer@1)."""
    from cells.registry import kind_registry

    registry = kind_registry.active()
    held = set()
    for kind_id, decl in getattr(spec.model, "kinds", ()):
        kind = registry.lookup(kind_id)
        if kind.stage_read is not None and kind.stage_rows is not None:
            for row in kind.stage_rows(decl):
                if isinstance(row, (tuple, list)) and len(row) >= 2:
                    held.add(row[0])
    return held


def _check_port_membranes_and_multi_cell(spec, declaration: ContinuumFieldDeclaration):
    """Enforce neutral-only continuum port membranes, Phase 1 single-cell limit (when
    overlap_mode == 'disjoint_only'), and Phase 2a grid-only port movers (when
    overlap_mode == 'volume_partitioned')."""
    m = spec.model
    overlapping = declaration.overlap_mode == OVERLAP_PARTITIONED
    grid_species = {sp.identity.id for sp in declaration.species}
    port_nodes = {pt.outside_node for pt in declaration.ports}
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    cells_touching = set()
    port_patches = {}

    for patch in m.membranes:
        if patch.outside not in port_nodes:
            continue
        cells_touching.add(patch.inside)
        port_patches[patch.id] = patch
        # Check native membrane permeability for charged or (under Law A*) non-grid species
        for sid, perm in zip(m.species_ids, patch.permeability_m_per_s, strict=True):
            if valence[sid] != 0 and perm > 0.0:
                raise refusal(
                    PORT_NON_NEUTRAL,
                    f"membrane patch {patch.id!r} on continuum port {patch.outside!r} conducts "
                    f"charged species {sid!r} (valence {valence[sid]})",
                )
            if overlapping and perm > 0.0 and sid not in grid_species:
                raise refusal(
                    PORT_NONGRID_MOVER,
                    f"membrane patch {patch.id!r} on overlapping continuum port {patch.outside!r} "
                    f"conducts non-grid species {sid!r}",
                )
        if getattr(patch, "pump", None) is not None:
            raise refusal(
                PORT_NON_NEUTRAL,
                f"membrane patch {patch.id!r} on continuum port {patch.outside!r} declares a pump; "
                "Phase 1/2a continuum ports admit neutral routes only",
            )
        if getattr(patch, "calcium_pump", None) is not None:
            raise refusal(
                PORT_NON_NEUTRAL,
                f"membrane patch {patch.id!r} on continuum port {patch.outside!r} declares a calcium pump",
            )

    if not overlapping and len(cells_touching) > 1:
        if declaration.explicit_overlap_mode:
            raise refusal(
                INVALID_OVERLAP_MODE,
                f"cells {sorted(cells_touching)} attach to continuum ports with "
                "overlap_mode='disjoint_only'; declare overlap_mode='volume_partitioned' for "
                "multi-cell continuum exchange",
            )
        raise refusal(
            MULTI_CELL,
            f"cells {sorted(cells_touching)} attach to continuum ports; Phase 1 admits at most one cell",
        )

    # Check channels attached to continuum port patches
    for ch in m.channels:
        if ch.membrane_id in port_patches:
            raise refusal(
                PORT_NON_NEUTRAL,
                f"channel {ch.id!r} sits on continuum port patch {ch.membrane_id!r}; "
                "Phase 1/2a continuum ports admit neutral routes only",
            )

    # Refuse any @3 extracellular face (m.faces or m.forms_faces) touching a continuum port node:
    # faces can leak charged ions into o_p (distorting V_m) or bypass cellular uptake and isolation.
    for face in (*getattr(m, "faces", ()), *getattr(m, "forms_faces", ())):
        if face.sender in port_nodes or face.receiver in port_nodes:
            touching = face.sender if face.sender in port_nodes else face.receiver
            raise refusal(
                UNSUPPORTED_COMP,
                f"extracellular face {face.id!r} ({face.sender!r} -> {face.receiver!r}) touches "
                f"continuum port {touching!r}; extracellular faces on continuum ports are refused",
            )

    # Check declared kinds (cells.kind.passive_routes@1, cells.kind.transporter@1) on continuum port patches
    from cells.registry import kind_registry

    for raw_kind_id, decl in getattr(m, "kinds", ()):
        kind_id = kind_registry.qualified(raw_kind_id)
        if kind_id == "cells.kind.passive_routes@1":
            routes = decl if isinstance(decl, (tuple, list)) else getattr(decl, "routes", ())
            for route in routes:
                if getattr(route, "host_kind", None) == "patch" and route.host in port_patches:
                    sp = getattr(route, "species", None)
                    if sp is not None and valence.get(sp, 0) != 0:
                        raise refusal(
                            PORT_NON_NEUTRAL,
                            f"passive route {route.id!r} on continuum port patch {route.host!r} "
                            f"carries charged species {sp!r}",
                        )
                    if overlapping and sp is not None and sp not in grid_species:
                        raise refusal(
                            PORT_NONGRID_MOVER,
                            f"passive route {route.id!r} on overlapping continuum port patch "
                            f"{route.host!r} moves non-grid species {sp!r}",
                        )
        elif kind_id == "cells.kind.transporter@1":
            rotors = getattr(decl, "rotors", ())
            for rotor in rotors:
                if getattr(rotor, "host", None) in port_patches:
                    raise refusal(
                        PORT_NON_NEUTRAL,
                        f"rotor {rotor.id!r} sits on continuum port patch {rotor.host!r}; "
                        "Phase 1/2a continuum ports admit neutral routes only",
                    )
            rotor_pops = {r.turned_by for r in rotors if getattr(r, "turned_by", None) is not None}
            pops = tuple(decl) if isinstance(decl, (tuple, list)) else getattr(decl, "populations", ())
            for pop in pops:
                host_patch = getattr(pop, "host", None) or getattr(pop, "patch", None)
                if host_patch in port_patches:
                    if pop.id in rotor_pops:
                        raise refusal(
                            PORT_NON_NEUTRAL,
                            f"rotary population {pop.id!r} sits on continuum port patch {host_patch!r}; "
                            "Phase 1/2a continuum ports admit neutral routes only",
                        )
                    if hasattr(pop, "roles"):
                        species_names = tuple(sp for _, sp in pop.roles)
                    else:
                        species_names = tuple(
                            sp
                            for sp in (getattr(pop, "role", None), *getattr(pop, "fuel_rows", ()))
                            if sp is not None
                        )
                    for sp in species_names:
                        if valence.get(sp, 0) != 0:
                            raise refusal(
                                PORT_NON_NEUTRAL,
                                f"transporter population {pop.id!r} on continuum port patch {host_patch!r} "
                                f"moves charged species {sp!r}",
                            )
                        if overlapping and sp not in grid_species:
                            raise refusal(
                                PORT_NONGRID_MOVER,
                                f"transporter population {pop.id!r} on overlapping continuum port "
                                f"patch {host_patch!r} moves non-grid species {sp!r}",
                            )


def refuse_attached(spec):
    """Refuse execution options attached after definition checks (X2, projective, fine_windows)
    plus non-CPU backend and RK4 solver."""
    x = spec.execution
    if x.backend != "cpu":
        raise refusal(
            UNSUPPORTED_COMP,
            f"backend {x.backend!r} is refused in Phase 1 (CPU FP64 only)",
        )
    if x.solver == "rk4":
        raise refusal(
            UNSUPPORTED_COMP,
            "solver 'rk4' is refused in Phase 1 (IMEX solvers only)",
        )
    attached = (
        (getattr(spec, "energy_check", None), "execution.energy_check (X2)"),
        (getattr(spec, "projective", None), "execution.projective"),
        (getattr(spec, "fine_windows", None), "execution.fine_windows"),
    )
    for value, what in attached:
        if value is not None:
            raise refusal(UNSUPPORTED_COMP, f"{what} is refused in Phase 1")


def _check_composition_partners(spec, declaration: ContinuumFieldDeclaration, model):
    from cells.operators import compartments

    volume_fields = frozenset({"volume", "extracellular_volume"})
    for op in model.operators:
        if op.LAW_ID == LAW_ID:
            continue
        if op.LAW_ID == "cells.operator.liquid_routing@1":
            raise refusal(UNSUPPORTED_COMP, f"{op.LAW_ID} is refused beside {LAW_ID}")
        if op.CLOSES or op.RETIRES:
            raise refusal(
                UNSUPPORTED_COMP,
                f"slot closer/retirer {op.LAW_ID} is refused beside {LAW_ID}",
            )
        if (volume_fields & set(op.VIEW_FIELDS)) or (
            "volume_increment_pL" in op.ENTITY_WRITES
        ):
            raise refusal(
                UNSUPPORTED_COMP,
                f"volume-changing operator {op.LAW_ID} is refused beside {LAW_ID}",
            )
    comp_nodes = compartments.compartment_nodes(spec)
    for pt in declaration.ports:
        if pt.outside_node in comp_nodes:
            raise refusal(
                PORT_MUST_BE_FINITE,
                f"port {pt.id!r} outside_node {pt.outside_node!r} is a cell-owned compartment",
            )


def check_definition(spec, declaration: ContinuumFieldDeclaration, schedule: TrajectorySchedule, model):
    common.check_species_cap(spec, LAW_ID)
    refuse_attached(spec)
    _check_composition_partners(spec, declaration, model)

    held_stage = _stage_read_species(spec)
    for sp in declaration.species:
        if sp.identity.id in held_stage:
            raise refusal(
                STAGE_READ_SPECIES,
                f"grid species {sp.identity.id!r} is held by a stage_read closure (refused in Phase 1/2a)",
            )

    if declaration.overlap_mode == OVERLAP_PARTITIONED:
        port_nodes = {pt.outside_node for pt in declaration.ports}
        buffered_ports = sorted(port_nodes & _stage_read_nodes(spec))
        if buffered_ports:
            raise refusal(
                STAGE_READ_SPECIES,
                f"overlapping continuum port(s) {buffered_ports} are held by a stage_read closure "
                "(refused in Phase 2a; buffered exterior ports are Phase 2b)",
            )
        for decl in getattr(spec.model, "operators", ()):
            if getattr(decl, "law", None) == "cells.operator.local_species_reactions@1":
                for route in getattr(decl, "routes", ()):
                    if getattr(route, "kind", None) == "outside" and route.node in port_nodes:
                        raise refusal(
                            UNSUPPORTED_COMP,
                            f"reaction route {route.reaction!r} on overlapping continuum port "
                            f"{route.node!r} is refused in Phase 2a",
                        )

    _check_port_membranes_and_multi_cell(spec, declaration)
    species_registry.check_row_writers(spec, LAW_ID)


def admitted_beside_rotors(spec, declaration: ContinuumFieldDeclaration) -> tuple[bool, str | None]:
    """Guarded Phase 1 predicate called by pump_composite.rotor_errors."""
    if type(declaration) is not ContinuumFieldDeclaration or declaration.law != LAW_ID:
        return False, f"requires a parsed {LAW_ID} declaration"
    try:
        refuse_attached(spec)
        held_stage = _stage_read_species(spec)
        m = spec.model
        valence = dict(zip(m.species_ids, m.valence, strict=True))
        for sp in declaration.species:
            if valence.get(sp.identity.id, 0) != 0:
                return False, f"charged grid species {sp.identity.id!r} is refused in Phase 1"
            if sp.identity.id in held_stage:
                return False, f"stage-read grid species {sp.identity.id!r} is refused in Phase 1"
        _check_port_membranes_and_multi_cell(spec, declaration)
        from cells.operators import OPERATORS

        volume_fields = frozenset({"volume", "extracellular_volume"})
        for entry in getattr(m, "operators", ()):
            law_id = getattr(entry, "law", None)
            if law_id == LAW_ID:
                continue
            if law_id == "cells.operator.liquid_routing@1":
                return False, f"incompatible operator {law_id} beside {LAW_ID} and rotors"
            op = OPERATORS.get(law_id)
            if op is None:
                continue
            if op.CLOSES or op.RETIRES or (volume_fields & set(op.VIEW_FIELDS)) or (
                "volume_increment_pL" in op.ENTITY_WRITES
            ):
                return False, f"incompatible operator {op.LAW_ID} beside {LAW_ID} and rotors"
    except ConfigError as exc:
        return False, str(exc)
    return True, None


# ------------------------------------------------------------------ binding


def _bind_base(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    check_initial_overlap: bool,
):
    refuse_attached(spec)
    m, x = spec.model, spec.execution
    g = declaration.grid
    nx, ny, nz = g.shape
    s_g = len(declaration.species)
    p_cnt = len(declaration.ports)
    k_st = _max_stencil_size(declaration)
    v_vox = g.voxel_volume_pL
    dt = float(x.dt)
    k_exch = declaration.ports[0].exchange_interval_steps
    dt_exch = dt * k_exch

    species_ids = list(m.species_ids)
    outside_ids = [c.id for c in m.extracellular]
    species_rows = np.array([species_ids.index(s.identity.id) for s in declaration.species], dtype=np.int64)
    port_slots = np.array([outside_ids.index(pt.outside_node) for pt in declaration.ports], dtype=np.int64)
    fp_kinds = np.array([cg.FOOTPRINT_NAMES[pt.footprint.law] for pt in declaration.ports], dtype=np.int64)
    fp_sigmas = np.array(
        [pt.footprint.sigma_m if pt.footprint.sigma_m is not None else 1.0 for pt in declaration.ports],
        dtype=np.float64,
    )

    bc_kind = np.zeros((3, 2), dtype=np.int64)
    bc_dir_mM = np.ones((s_g, 3, 2), dtype=np.float64)
    periodic_xyz = np.zeros(3, dtype=bool)
    for dim in range(3):
        for end in range(2):
            bc = g.boundaries[2 * dim + end]
            code = cg.BC_NAMES[bc.kind]
            bc_kind[dim, end] = code
            if code == cg.BC_DIRICHLET:
                conc_map = dict(bc.concentrations_mM)
                for s_i, sp in enumerate(declaration.species):
                    bc_dir_mM[s_i, dim, end] = conc_map[sp.identity.id]
        periodic_xyz[dim] = bc_kind[dim, 0] == cg.BC_PERIODIC

    # Precompute 1D ADI-CN Thomas / Sherman-Morrison factors
    diffs_xyz = np.array([s.diffusivity_m2_per_s for s in declaration.species], dtype=np.float64)  # [S_g, 3]
    axis_taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
    axis_factors = []
    for dim, axis_name in enumerate(("x", "y", "z")):
        try:
            fac = cg.precompute_adi_axis(
                g.shape[dim],
                int(bc_kind[dim, 0]),
                int(bc_kind[dim, 1]),
                diffs_xyz[:, dim],
                g.spacing_m[dim],
                axis_taus[dim],
            )
        except ValueError as exc:
            raise refusal(STIFF_SUBSTEPS, f"axis {axis_name}: {exc}") from exc
        axis_factors.append(fac)
    fx, fy, fz = axis_factors

    # Build initial voxel inventory N0 [S_g, Nz, Ny, Nx] in fmol
    n0_grid = np.stack(
        [
            _evaluate_initial_grid(g, sp.initial, sp.identity.id) * v_vox
            for sp in declaration.species
        ],
        axis=0,
    ).astype(np.float64)

    # Initial port positions at t = 0 and initial footprints
    low_m = np.asarray(g.low_m, dtype=np.float64)
    high_m = np.asarray(g.high_m, dtype=np.float64)
    spacing_m = np.asarray(g.spacing_m, dtype=np.float64)
    pos0 = np.array([wps[0].position_m for wps in schedule.resolved], dtype=np.float64)
    idx0, w0 = cg.compute_stencils(
        pos0, low_m, spacing_m, g.shape, periodic_xyz, fp_kinds, fp_sigmas, k_st, xp=np
    )
    if check_initial_overlap and bool(cg.footprints_overlap(idx0, w0, xp=np)):
        raise refusal(
            OVERLAPPING_PORTS,
            "initial footprints of distinct ports overlap in Phase 1",
        )
    n_stage_in_0 = cg.sample_ports(n0_grid, idx0, w0, xp=np)  # [S_g, P]
    c_sample_0 = n_stage_in_0 / v_vox

    # Verify declared staging node initial amounts match initial grid sample (zero phantom initial jump)
    ext_ref = np.asarray(inner_layout.extracellular_amount_reference, dtype=np.float64)
    declared_stage_0 = ext_ref[np.ix_(species_rows, port_slots)]
    for s_i, sp in enumerate(declaration.species):
        for p_i, pt in enumerate(declaration.ports):
            decl_n = float(declared_stage_0[s_i, p_i])
            samp_n = float(n_stage_in_0[s_i, p_i])
            scale = max(abs(samp_n), 1e-300)
            if abs(decl_n - samp_n) > INITIAL_STAGE_RTOL * scale:
                raise refusal(
                    INITIAL_STAGE_MISMATCH,
                    f"port {pt.id!r} ({pt.outside_node!r}) species {sp.identity.id!r} declared "
                    f"initial amount {decl_n!r} fmol deviates from initial grid sample "
                    f"{samp_n!r} fmol beyond {INITIAL_STAGE_RTOL:g} relative",
                )

    state = {
        "field_amount_fmol": n0_grid,
        "field_bc_source_fmol": np.zeros(s_g, dtype=np.float64),
        "field_bc_sink_fmol": np.zeros(s_g, dtype=np.float64),
        "field_bc_work_pJ": np.zeros(s_g, dtype=np.float64),
        "field_diff_dissipated_energy_pJ": np.zeros(s_g, dtype=np.float64),
        "field_stencil_dissipated_energy_pJ": np.zeros(p_cnt, dtype=np.float64),
        "field_restage_delta_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
        "field_restage_free_energy_pJ": np.zeros(p_cnt, dtype=np.float64),
        "field_stage_inner_energy_pJ": np.zeros(p_cnt, dtype=np.float64),
        "field_stage_in_amount_fmol": n_stage_in_0.astype(np.float64),
        "field_sampled_concentration_mM": c_sample_0.astype(np.float64),
        "field_post_exchange_concentration_mM": c_sample_0.astype(np.float64),
        "field_interval_uptake_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
        "field_last_interval_uptake_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
        "field_debited_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
        "field_interval_sample_time_s": np.zeros(p_cnt, dtype=np.float64),
        "field_anchored_voxels": idx0.astype(np.int64),
        "field_anchored_weights": w0.astype(np.float64),
        "field_energy_magnitude_pJ": np.zeros(s_g, dtype=np.float64),
        "field_step_count": np.zeros(1, dtype=np.int64),
        "field_half_phase": np.zeros(1, dtype=np.int64),
    }

    layout = {
        "field_species_rows": species_rows,
        "field_port_outside_slots": port_slots,
        "field_port_footprint_kind": fp_kinds,
        "field_port_gaussian_sigma_m": fp_sigmas,
        "field_low_m": low_m,
        "field_high_m": high_m,
        "field_spacing_m": spacing_m,
        "field_voxel_volume_pL": np.asarray(v_vox, dtype=np.float64),
        "field_dt_s": np.asarray(dt, dtype=np.float64),
        "field_exchange_interval_steps": np.asarray(k_exch, dtype=np.int64),
        "field_periodic_xyz": periodic_xyz,
        "field_bc_kind": bc_kind,
        "field_bc_dirichlet_mM": bc_dir_mM,
        "field_substeps_xyz": np.array([fx.substeps, fy.substeps, fz.substeps], dtype=np.int64),
        "field_r_xyz": np.stack([fx.r_int, fy.r_int, fz.r_int], axis=1).astype(np.float64),
        "field_thomas_x_cp": fx.cp,
        "field_thomas_x_inv_d": fx.inv_d,
        "field_thomas_x_sm_z": fx.sm_z,
        "field_thomas_x_sm_v0": fx.sm_v0,
        "field_thomas_x_sm_vn": fx.sm_vn,
        "field_thomas_x_sm_inv_denom": fx.sm_inv_denom,
        "field_thomas_x_sub_neg": fx.sub_neg,
        "field_thomas_y_cp": fy.cp,
        "field_thomas_y_inv_d": fy.inv_d,
        "field_thomas_y_sm_z": fy.sm_z,
        "field_thomas_y_sm_v0": fy.sm_v0,
        "field_thomas_y_sm_vn": fy.sm_vn,
        "field_thomas_y_sm_inv_denom": fy.sm_inv_denom,
        "field_thomas_y_sub_neg": fy.sub_neg,
        "field_thomas_z_cp": fz.cp,
        "field_thomas_z_inv_d": fz.inv_d,
        "field_thomas_z_sm_z": fz.sm_z,
        "field_thomas_z_sm_v0": fz.sm_v0,
        "field_thomas_z_sm_vn": fz.sm_vn,
        "field_thomas_z_sm_inv_denom": fz.sm_inv_denom,
        "field_thomas_z_sub_neg": fz.sub_neg,
        "field_initial_amount_fmol": n0_grid.copy(),
    }
    return state, layout


def bind(spec, declaration: ContinuumFieldDeclaration, schedule: TrajectorySchedule, inner_layout):
    return _bind_base(spec, declaration, schedule, inner_layout, check_initial_overlap=True)


def bind_overlapping(
    spec, declaration: ContinuumFieldDeclaration, schedule: TrajectorySchedule, inner_layout
):
    """Law A* Phase 2a binding: skips O(P^2 K^2) overlap refusal, initializes sigma_p = 1.0 at
    row 0 (step 0 event applies sigma_p(0) and books the exact restage jump), and binds
    field_port_outside_mask for Door S scoped extracellular_volume."""
    state, layout = _bind_base(
        spec, declaration, schedule, inner_layout, check_initial_overlap=False
    )
    s_g = len(declaration.species)
    p_cnt = len(declaration.ports)
    k_st = _max_stencil_size(declaration)
    state["field_stage_volume_scale"] = np.ones(p_cnt, dtype=np.float64)
    state["field_volume_gauge_energy_pJ"] = np.zeros(p_cnt, dtype=np.float64)
    state["field_last_interval_slot_debit_fmol"] = np.zeros((s_g, p_cnt, k_st), dtype=np.float64)
    port_mask = np.zeros(spec.execution.extracellular_capacity, dtype=bool)
    port_mask[layout["field_port_outside_slots"]] = True
    layout["field_port_outside_mask"] = port_mask
    return state, layout


# ------------------------------------------------------------------ array step parts


def _scatter_species_port(values_sg_p, s_total: int, o_cap: int, species_rows, port_slots, *, xp):
    """Place [S_g, P] values at unique (species_rows[s], port_slots[p]) slots of [S_total, O]."""
    if xp is np:
        out = np.zeros((s_total, o_cap), dtype=np.float64)
        out[np.ix_(species_rows, port_slots)] = values_sg_p
        return out
    out = xp.zeros((s_total, o_cap), dtype=xp.float64)
    return out.at[species_rows[:, None], port_slots[None, :]].set(values_sg_p)


def _gather_species_port(arr_s_o, species_rows, port_slots, *, xp):
    """Gather [S_g, P] slice from [S_total, O] array."""
    if xp is np:
        return arr_s_o[np.ix_(species_rows, port_slots)]
    return arr_s_o[species_rows[:, None], port_slots[None, :]]


def apply_event(state, control, p, *, xp):
    """Start-of-step event: at interval start (step_count % K_exch == 0), sample raw grid
    N(t_m) at current port positions, re-stage finite staging nodes o_p via ENTITY_WRITES,
    book restage delta and free-energy shift, and latch all interval audit fields.
    """
    _, nz, ny, nx = state.field_amount_fmol.shape
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape

    step_count = state.field_step_count[0]
    clock_ok = (state.field_half_phase[0] == 0) & (step_count >= 0)
    t_k = step_count.astype(xp.float64) * p.field_dt_s
    pos_m = (
        control.field_port_anchor_position_m
        + (t_k - control.field_port_anchor_time_s)[:, None] * control.field_port_velocity_m_per_s
    )
    pos_ok = xp.all(
        xp.isfinite(pos_m)
        & (pos_m >= p.field_low_m[None, :])
        & (pos_m <= p.field_high_m[None, :])
    )
    at_start = (step_count % p.field_exchange_interval_steps) == 0

    safe_pos = xp.where(
        xp.isfinite(pos_m),
        xp.clip(pos_m, p.field_low_m[None, :], p.field_high_m[None, :]),
        p.field_low_m[None, :],
    )
    idx, w = cg.compute_stencils(
        safe_pos,
        p.field_low_m,
        p.field_spacing_m,
        shape_xyz,
        p.field_periodic_xyz,
        p.field_port_footprint_kind,
        p.field_port_gaussian_sigma_m,
        k_st,
        xp=xp,
    )
    disjoint_ok = ~cg.footprints_overlap(idx, w, xp=xp)

    n_in = cg.sample_ports(state.field_amount_fmol, idx, w, xp=xp)  # [S_g, P]
    c_sample = n_in / p.field_voxel_volume_pL
    sample_ok = xp.all(xp.isfinite(n_in) & (n_in > 0.0))

    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_prev = ref_sp + inc_sp
    prev_ok = xp.all(xp.isfinite(n_prev) & (n_prev > 0.0))

    dn = n_in - n_prev
    restage_nonzero = dn != 0.0
    safe_prev = xp.where(xp.isfinite(n_prev) & (n_prev > 0.0), n_prev, 1.0)
    safe_in = xp.where(xp.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, p.field_voxel_volume_pL, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(
            safe_prev, safe_in, p.field_voxel_volume_pL, p.temperature, xp=xp
        ),
        0.0,
    )
    restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
    staged_after = ref_sp + (inc_sp + dn)
    staged_pos_ok = xp.all(xp.isfinite(staged_after) & (staged_after > 0.0))
    df_restage_p = species_sum(df_restage_sp, xp=xp)
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=state.field_restage_delta_fmol + dn,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=n_in,
        field_sampled_concentration_mM=c_sample,
        field_interval_sample_time_s=xp.full((p_cnt,), t_k, dtype=xp.float64),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
    )

    start_ok = disjoint_ok & sample_ok & prev_ok & restage_ok & staged_pos_ok
    valid = clock_ok & pos_ok & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _first_half(state, h, p, *, xp):
    step_ok = xp.isfinite(h) & (h > 0.0) & (xp.abs(2.0 * h - p.field_dt_s) <= STEP_RTOL * p.field_dt_s)
    phase_ok = state.field_half_phase[0] == 0
    valid = step_ok & phase_ok
    nxt = state._replace(field_half_phase=xp.ones((1,), dtype=xp.int64))
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_mid(state, pending, valid, *, xp):
    nxt = state._replace(
        field_interval_uptake_fmol=pending,
        field_step_count=state.field_step_count + 1,
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_boundary(state, n_now, pending, base_valid, p, *, xp):
    v_vox = p.field_voxel_volume_pL
    ds = pending  # n_stage_in - n_stage_out
    c_post = n_now / v_vox

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, ok_exch = cg.unstage_ports(
        state.field_amount_fmol,
        state.field_anchored_voxels,
        state.field_anchored_weights,
        state.field_stage_in_amount_fmol,
        n_now,
        v_vox,
        p.temperature,
        xp=xp,
    )
    grid_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = cg.adi_cn_3d_step(
        grid_exch, p, p.temperature, xp=xp
    )
    valid = base_valid & ok_exch & ok_diff
    nxt = state._replace(
        field_amount_fmol=grid_next,
        field_bc_source_fmol=state.field_bc_source_fmol + bc_src_s,
        field_bc_sink_fmol=state.field_bc_sink_fmol + bc_sink_s,
        field_bc_work_pJ=state.field_bc_work_pJ + bc_work_s,
        field_diff_dissipated_energy_pJ=state.field_diff_dissipated_energy_pJ + q_diff_s,
        field_stencil_dissipated_energy_pJ=state.field_stencil_dissipated_energy_pJ + q_stencil_p,
        field_stage_inner_energy_pJ=state.field_stage_inner_energy_pJ + df_stage_p,
        field_post_exchange_concentration_mM=c_post,
        field_interval_uptake_fmol=xp.zeros_like(state.field_interval_uptake_fmol),
        field_last_interval_uptake_fmol=ds,
        field_debited_fmol=state.field_debited_fmol + ds,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_stage_s + mag_diff_s,
        field_step_count=state.field_step_count + 1,
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half(state, h, p, *, xp):
    step_ok = xp.isfinite(h) & (h > 0.0) & (xp.abs(2.0 * h - p.field_dt_s) <= STEP_RTOL * p.field_dt_s)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.isfinite(n_now) & (n_now > 0.0))
    pending = state.field_stage_in_amount_fmol - n_now
    base_valid = step_ok & phase_ok & now_ok
    at_end = ((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0

    if xp is np:
        if bool(at_end):
            return _second_half_boundary(state, n_now, pending, base_valid, p, xp=np)
        return _second_half_mid(state, pending, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary(args[0], args[1], args[2], args[3], p, xp=xp),
        lambda args: _second_half_mid(args[0], args[2], args[3], xp=xp),
        (state, n_now, pending, base_valid),
    )


def apply_half_step(state, h, control, p, *, xp):
    """Dispatch first half-step (phase 0 -> 1) and second half-step (phase 1 -> 0)."""
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half(state, h, p, xp=np)
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half(s, h, p, xp=xp),
        state,
    )


# ------------------------------------------------------------------ Law A* overlapping step parts


def apply_event_overlapping(state, control, p, *, xp):
    """Law A* start-of-step event: at interval start (step_count % K_exch == 0), compute O(V + PK)
    overlap partitions sigma_p, sample partitioned stocks n_in = sigma_p * sum_k w_{p,k} N_{v_{p,k}},
    re-stage o_p via ENTITY_WRITES (booking declared-V_0 restage free-energy shift), and latch
    field_stage_volume_scale = sigma_p so Door S exposes V_{o_p}^{eff} = sigma_p V_vox."""
    _, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape

    step_count = state.field_step_count[0]
    clock_ok = (state.field_half_phase[0] == 0) & (step_count >= 0)
    t_k = step_count.astype(xp.float64) * p.field_dt_s
    pos_m = (
        control.field_port_anchor_position_m
        + (t_k - control.field_port_anchor_time_s)[:, None] * control.field_port_velocity_m_per_s
    )
    pos_ok = xp.all(
        xp.isfinite(pos_m)
        & (pos_m >= p.field_low_m[None, :])
        & (pos_m <= p.field_high_m[None, :])
    )
    at_start = (step_count % p.field_exchange_interval_steps) == 0

    safe_pos = xp.where(
        xp.isfinite(pos_m),
        xp.clip(pos_m, p.field_low_m[None, :], p.field_high_m[None, :]),
        p.field_low_m[None, :],
    )
    idx, w = cg.compute_stencils(
        safe_pos,
        p.field_low_m,
        p.field_spacing_m,
        shape_xyz,
        p.field_periodic_xyz,
        p.field_port_footprint_kind,
        p.field_port_gaussian_sigma_m,
        k_st,
        xp=xp,
    )
    sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, xp=xp)
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)

    n_in = cg.sample_ports_partitioned(state.field_amount_fmol, idx, w, safe_sigma, xp=xp)
    c_sample = n_in / (safe_sigma[None, :] * p.field_voxel_volume_pL)
    sample_ok = xp.all(xp.isfinite(n_in) & (n_in > 0.0)) & xp.all(
        xp.isfinite(c_sample) & (c_sample > 0.0)
    )

    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_prev = ref_sp + inc_sp
    prev_ok = xp.all(xp.isfinite(n_prev) & (n_prev > 0.0))

    safe_prev = xp.where(xp.isfinite(n_prev) & (n_prev > 0.0), n_prev, 1.0)
    safe_in = xp.where(xp.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    dn = safe_in - safe_prev
    restage_nonzero = dn != 0.0
    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, p.field_voxel_volume_pL, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(
            safe_prev, safe_in, p.field_voxel_volume_pL, p.temperature, xp=xp
        ),
        0.0,
    )
    restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
    staged_after = ref_sp + (inc_sp + dn)
    staged_pos_ok = xp.all(xp.isfinite(staged_after) & (staged_after > 0.0))
    df_restage_p = species_sum(df_restage_sp, xp=xp)
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=state.field_restage_delta_fmol + dn,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=safe_in,
        field_sampled_concentration_mM=c_sample,
        field_interval_sample_time_s=xp.full((p_cnt,), t_k, dtype=xp.float64),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
        field_stage_volume_scale=safe_sigma,
    )

    start_ok = sigma_ok & sample_ok & prev_ok & restage_ok & staged_pos_ok
    valid = clock_ok & pos_ok & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_overlapping(state, n_now, pending, base_valid, p, *, xp):
    v_vox = p.field_voxel_volume_pL
    sigma = state.field_stage_volume_scale
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    ds = pending  # n_stage_in - n_stage_out
    c_post = n_now / (safe_sigma[None, :] * v_vox)

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
        cg.unstage_ports_overlapping(
            state.field_amount_fmol,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            sigma,
            state.field_stage_in_amount_fmol,
            n_now,
            v_vox,
            p.temperature,
            xp=xp,
        )
    )
    grid_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = cg.adi_cn_3d_step(
        grid_exch, p, p.temperature, xp=xp
    )
    rt = 1e-3 * R * p.temperature
    df_vol_gauge_p = rt * species_sum(ds, xp=xp) * xp.log(safe_sigma)
    vol_gauge_ok = xp.all(xp.isfinite(df_vol_gauge_p)) & xp.all(
        xp.isfinite(c_post) & (c_post > 0.0)
    )
    valid = base_valid & sigma_ok & ok_exch & ok_diff & vol_gauge_ok
    nxt = state._replace(
        field_amount_fmol=grid_next,
        field_bc_source_fmol=state.field_bc_source_fmol + bc_src_s,
        field_bc_sink_fmol=state.field_bc_sink_fmol + bc_sink_s,
        field_bc_work_pJ=state.field_bc_work_pJ + bc_work_s,
        field_diff_dissipated_energy_pJ=state.field_diff_dissipated_energy_pJ + q_diff_s,
        field_stencil_dissipated_energy_pJ=state.field_stencil_dissipated_energy_pJ + q_stencil_p,
        field_stage_inner_energy_pJ=state.field_stage_inner_energy_pJ + df_stage_p,
        field_post_exchange_concentration_mM=c_post,
        field_interval_uptake_fmol=xp.zeros_like(state.field_interval_uptake_fmol),
        field_last_interval_uptake_fmol=ds,
        field_debited_fmol=state.field_debited_fmol + ds,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_stage_s + mag_diff_s,
        field_step_count=state.field_step_count + 1,
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        field_volume_gauge_energy_pJ=state.field_volume_gauge_energy_pJ + df_vol_gauge_p,
        field_last_interval_slot_debit_fmol=slot_debit,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_overlapping(state, h, p, *, xp):
    step_ok = xp.isfinite(h) & (h > 0.0) & (xp.abs(2.0 * h - p.field_dt_s) <= STEP_RTOL * p.field_dt_s)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.isfinite(n_now) & (n_now > 0.0))
    pending = state.field_stage_in_amount_fmol - n_now
    base_valid = step_ok & phase_ok & now_ok
    at_end = ((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_overlapping(state, n_now, pending, base_valid, p, xp=np)
        return _second_half_mid(state, pending, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_overlapping(args[0], args[1], args[2], args[3], p, xp=xp),
        lambda args: _second_half_mid(args[0], args[2], args[3], xp=xp),
        (state, n_now, pending, base_valid),
    )


def apply_half_step_overlapping(state, h, control, p, *, xp):
    """Law A* half-step dispatch: first half-step (phase 0 -> 1) and second half-step (phase 1 -> 0)."""
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_overlapping(state, h, p, xp=np)
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_overlapping(s, h, p, xp=xp),
        state,
    )


def own_valid_overlapping(state, p, *, xp):
    ok = own_valid(state, p, xp=xp)
    sigma = state.field_stage_volume_scale
    ok &= xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    ok &= xp.all(xp.isfinite(state.field_volume_gauge_energy_pJ))
    ok &= xp.all(xp.isfinite(state.field_last_interval_slot_debit_fmol))
    return ok


def _live_volume_gauge_bridge_pJ(row, p, *, xp):
    """Exact mid-interval volume-gauge bridge +1e-3 RT sum_{s,p} S_{s,p}^{pending} ln(sigma_p)
    and its absolute term magnitude (both identically 0.0 at interval boundaries and when sigma == 1)."""
    sigma = row.field_stage_volume_scale
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    rt_log_sigma = (1e-3 * R * p.temperature) * xp.log(safe_sigma)
    bridge_p = species_sum(row.field_interval_uptake_fmol, xp=xp) * rt_log_sigma
    mag_p = species_sum(xp.abs(row.field_interval_uptake_fmol), xp=xp) * xp.abs(rt_log_sigma)
    return entity_sum(bridge_p, axis=None, xp=xp), entity_sum(mag_p, axis=None, xp=xp)


# ------------------------------------------------------------------ domain & ledger helpers


def own_valid(state, p, *, xp):
    _, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nx * ny * nz
    ok = xp.all(xp.isfinite(state.field_amount_fmol) & (state.field_amount_fmol > 0.0))
    ok &= xp.all(xp.isfinite(state.field_bc_source_fmol) & (state.field_bc_source_fmol >= 0.0))
    ok &= xp.all(xp.isfinite(state.field_bc_sink_fmol) & (state.field_bc_sink_fmol >= 0.0))
    ok &= xp.all(xp.isfinite(state.field_bc_work_pJ))
    ok &= xp.all(
        xp.isfinite(state.field_diff_dissipated_energy_pJ)
        & (state.field_diff_dissipated_energy_pJ >= -cg.HEAT_FLOOR_PJ)
    )
    ok &= xp.all(
        xp.isfinite(state.field_stencil_dissipated_energy_pJ)
        & (state.field_stencil_dissipated_energy_pJ >= -cg.HEAT_FLOOR_PJ)
    )
    for name in (
        "field_restage_delta_fmol",
        "field_restage_free_energy_pJ",
        "field_stage_inner_energy_pJ",
        "field_interval_uptake_fmol",
        "field_last_interval_uptake_fmol",
        "field_debited_fmol",
        "field_interval_sample_time_s",
    ):
        ok &= xp.all(xp.isfinite(getattr(state, name)))
    for name in (
        "field_stage_in_amount_fmol",
        "field_sampled_concentration_mM",
        "field_post_exchange_concentration_mM",
    ):
        arr = getattr(state, name)
        ok &= xp.all(xp.isfinite(arr) & (arr > 0.0))
    ok &= xp.all(xp.isfinite(state.field_energy_magnitude_pJ) & (state.field_energy_magnitude_pJ >= 0.0))
    ok &= xp.all((state.field_anchored_voxels >= 0) & (state.field_anchored_voxels < n_vox))
    w = state.field_anchored_weights
    w_sum = entity_sum(w, axis=1, xp=xp)
    ok &= xp.all(xp.isfinite(w) & (w >= 0.0)) & xp.all(
        xp.abs(w_sum - 1.0) <= WEIGHT_SUM_ULPS * np.finfo(float).eps
    )
    ok &= xp.all(state.field_step_count >= 0) & xp.all(state.field_half_phase == 0)
    return ok


def _grid_energy_residual(row, p, *, xp):
    """Exact grid-isolated energy ledger residual (pJ):
        dF_grid - sum_p F_stage_inner + sum_s Q_diff + sum_p Q_stencil - sum_s W_bc.
    """
    s_g = row.field_amount_fmol.shape[0]
    df_vox = cg.ideal_dF_endpoints_pJ(
        p.field_initial_amount_fmol,
        row.field_amount_fmol,
        p.field_voxel_volume_pL,
        p.temperature,
        xp=xp,
    )
    df_grid_s = compensated_axis_sum(df_vox.reshape((s_g, -1)), axis=1, xp=xp)
    df_grid = species_sum(df_grid_s, xp=xp)
    sum_stage_inner = entity_sum(row.field_stage_inner_energy_pJ, axis=None, xp=xp)
    sum_q_diff = species_sum(row.field_diff_dissipated_energy_pJ, xp=xp)
    sum_q_stencil = entity_sum(row.field_stencil_dissipated_energy_pJ, axis=None, xp=xp)
    sum_w_bc = species_sum(row.field_bc_work_pJ, xp=xp)
    return df_grid - sum_stage_inner + sum_q_diff + sum_q_stencil - sum_w_bc


def _grid_energy_magnitude(row, p, *, xp):
    df_mag_vox = cg.ideal_dF_endpoints_magnitude_pJ(
        p.field_initial_amount_fmol,
        row.field_amount_fmol,
        p.field_voxel_volume_pL,
        p.temperature,
        xp=xp,
    )
    df_mag = species_sum(entity_sum(df_mag_vox, axis=(1, 2, 3), xp=xp), xp=xp)
    return (
        df_mag
        + entity_sum(xp.abs(row.field_stage_inner_energy_pJ), axis=None, xp=xp)
        + species_sum(
            xp.abs(row.field_diff_dissipated_energy_pJ)
            + xp.abs(row.field_bc_work_pJ)
            + row.field_energy_magnitude_pJ,
            xp=xp,
        )
        + entity_sum(xp.abs(row.field_stencil_dissipated_energy_pJ), axis=None, xp=xp)
    )


def _own_entry(spec):
    from cells.definitions import pump_composite_spec as composite_spec

    (found,) = [(d, s) for op, d, s in composite_spec.entries(spec) if op.LAW_ID == LAW_ID]
    return found


# ------------------------------------------------------------------ the operator


class ContinuumFieldExchange(Operator):
    LAW_ID = LAW_ID
    STEP_ID = STEP_ID
    EVENT = True
    SPLIT = True
    PROCESS = False
    RK4 = "split"
    ROW_MOVES = "conversion"
    IDENTITY_ROLE = "user"
    STATE_AXES = STATE_AXES
    STATE_DTYPES = {k: np.int64 for k in INTEGER_FIELDS}
    WORK_FIELDS = WORK_FIELDS
    HEAT_FIELDS = HEAT_FIELDS
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = CONTROL_FIELDS
    EXPERIMENT_KEYS = (TRAJECTORIES_KEY,)
    VIEW_FIELDS = ()
    CONFLICTS_VIEW = ("extracellular_volume", "extracellular_amount_reference", "outside_active")
    SCOPED_READS = {name: Read("fixed", "event", scoped=True) for name in CONFLICTS_VIEW}
    ENTITY_WRITES = {
        "extracellular_amount_increment": ("field_restage_delta_fmol",),
    }
    QUANTITIES = MappingProxyType({"port_concentration_mM": ("field_port_species", "mM")})
    LEDGERS = LEDGERS
    LEDGER_DIAGNOSTICS = LEDGER_DIAGNOSTICS
    LEDGER_MESSAGE = LEDGER_MESSAGE
    VIEW_LAYERS = (
        {
            "id": "continuum_field",
            "label": "Continuum reaction-diffusion field",
            "representation": "simulated",
        },
    )
    UNITS = UNITS
    RECORD_KINDS = RECORD_KINDS
    ORIENTATION = ORIENTATION

    # ------------------------------------------------------------ run view metadata

    def view_sets(self, spec, declaration):
        nx, ny, nz = declaration.grid.shape
        k_st = _max_stencil_size(declaration)
        return {
            "field_species": {
                "id": "field_species",
                "ids": tuple(s.identity.id for s in declaration.species),
                "holds": "grid-carried species",
            },
            "field_z": {
                "id": "field_z",
                "ids": tuple(f"z_{k}" for k in range(nz)),
                "holds": "voxel index along z",
            },
            "field_y": {
                "id": "field_y",
                "ids": tuple(f"y_{j}" for j in range(ny)),
                "holds": "voxel index along y",
            },
            "field_x": {
                "id": "field_x",
                "ids": tuple(f"x_{i}" for i in range(nx)),
                "holds": "voxel index along x",
            },
            "field_port": {
                "id": "field_port",
                "ids": tuple(pt.id for pt in declaration.ports),
                "holds": "continuum exchange port",
                "at": [{"outside": pt.outside_node} for pt in declaration.ports],
                "roles": {
                    "field": "continuum voxel footprint",
                    "staging": "finite extracellular staging node",
                    "cell": "intracellular compartment attached to the staging port",
                },
            },
            "field_stencil": {
                "id": "field_stencil",
                "ids": tuple(f"slot_{k}" for k in range(k_st)),
                "holds": "footprint stencil slot",
                "roles": {
                    "field": "continuum voxel addressed by the stencil slot",
                    "cell": "intracellular compartment attached to the port",
                },
            },
            "field_clock": {
                "id": "field_clock",
                "ids": ("clock",),
                "holds": "exchange interval clock",
            },
        }

    def view_events(self, spec, declaration, schedule):
        """Each declared port trajectory waypoint in time order, at its continuum port."""
        layer = self.VIEW_LAYERS[0]["id"]
        events = []
        for traj in schedule.trajectories:
            for wp in traj.waypoints:
                pos = ", ".join(f"{x:.6g}" for x in wp.position_m)
                events.append(
                    dict(
                        time=float(wp.time),
                        kind="trajectory_waypoint",
                        layer=layer,
                        at={"field_port": traj.port_id},
                        label=f"port {traj.port_id} waypoint ({pos}) m",
                    )
                )
        return tuple(sorted(events, key=lambda e: (e["time"], e["label"])))

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_declaration(raw, base)

    def to_dict(self, declaration, base):
        return declaration_to_dict(declaration)

    def parse_schedule(self, raw, base, declaration):
        return parse_trajectories(raw, base, declaration)

    def schedule_to_dict(self, schedule, base, declaration):
        return trajectories_to_dict(schedule)

    def schedule_times(self, schedule):
        times = {
            wp.time
            for wps in schedule.resolved
            for wp in wps
            if 0.0 < wp.time < schedule.end_time
        }
        return tuple(sorted(times))

    def value_at(self, schedule, time):
        return segments_at(schedule, time)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        p_cnt = len(declaration.ports)
        n_rec = len(records)
        anchor_t = np.zeros((n_rec, p_cnt), dtype=np.float64)
        anchor_pos = np.zeros((n_rec, p_cnt, 3), dtype=np.float64)
        vel = np.zeros((n_rec, p_cnt, 3), dtype=np.float64)
        for i, rec in enumerate(records):
            for p_i, (t0, pos0, v0) in enumerate(rec):
                anchor_t[i, p_i] = t0
                anchor_pos[i, p_i] = pos0
                vel[i, p_i] = v0
        return anchor_t[indices], anchor_pos[indices], vel[indices]

    def check_definition(self, spec, declaration, schedule, model):
        check_definition(spec, declaration, schedule, model)

    def bind_check_steps(self, spec, declaration, schedule, model):
        dt = float(spec.execution.dt)

        def check(steps):
            steps_arr = np.asarray(steps, dtype=np.float64)
            off = np.flatnonzero(np.abs(steps_arr - dt) > STEP_RTOL * dt)
            if off.size:
                raise refusal(
                    "step_size_mismatch",
                    f"clock step {float(steps_arr[off[0]])!r} s deviates from bound dt={dt!r} s",
                )

        return check

    def check_steps(self, spec, declaration, schedule, steps, controls, model):
        self.bind_check_steps(spec, declaration, schedule, model)(steps)

    def read_slots(self, spec, declaration):
        outside = [c.id for c in spec.model.extracellular]
        slots = tuple(sorted(outside.index(pt.outside_node) for pt in declaration.ports))
        return dict.fromkeys(self.SCOPED_READS, slots)

    def species_identities(self, declaration):
        return tuple(s.identity for s in declaration.species)

    def written_rows(self, spec, declaration):
        return tuple(
            (s.identity.id, pt.outside_node)
            for s in declaration.species
            for pt in declaration.ports
        )

    def sole_rows(self, spec, declaration):
        reason = "staged from the continuum field grid"
        return tuple((s, node, reason) for s, node in self.written_rows(spec, declaration))

    def quantity_entities(self, spec, declaration):
        m = spec.model
        cell_by_outside = {}
        for patch in m.membranes:
            cell_by_outside.setdefault(patch.outside, patch.inside)
        return {
            "field_port_species": tuple(
                (f"{pt.id}:{sp.identity.id}", cell_by_outside.get(pt.outside_node))
                for sp in declaration.species
                for pt in declaration.ports
            )
        }

    def quantities(self, state, p, *, xp):
        return {"port_concentration_mM": state.field_sampled_concentration_mM.reshape(-1)}

    def batch_signature(self, declaration):
        return (
            LAW_ID,
            declaration.grid.shape,
            len(declaration.species),
            len(declaration.ports),
            _max_stencil_size(declaration),
        )

    def working_size(self, spec):
        declaration, _ = _own_entry(spec)
        nx, ny, nz = declaration.grid.shape
        s_g = len(declaration.species)
        p_cnt = len(declaration.ports)
        k_st = _max_stencil_size(declaration)
        return s_g * nx * ny * nz + 5 * s_g + 4 * p_cnt + 7 * s_g * p_cnt + 2 * p_cnt * k_st + 2

    def fixed_working_size(self, spec):
        declaration, _ = _own_entry(spec)
        nx, ny, nz = declaration.grid.shape
        s_g = len(declaration.species)
        p_cnt = len(declaration.ports)
        return s_g * nx * ny * nz + s_g * (3 * (nx + ny + nz) + 18) + 3 * p_cnt + 20

    def summary(self, spec, declaration, schedule, history):
        def last(name):
            return np.asarray(getattr(history, name))[-1]

        s_ids = [s.identity.id for s in declaration.species]
        p_ids = [pt.id for pt in declaration.ports]
        return {
            "continuum_field_law": LAW_ID,
            "continuum_field_step": STEP_ID,
            "continuum_field_grid_shape": list(declaration.grid.shape),
            "continuum_field_voxel_volume_pL": float(declaration.grid.voxel_volume_pL),
            "continuum_field_species": s_ids,
            "continuum_field_ports": p_ids,
            "continuum_field_debited_fmol": {
                sid: {pid: float(last("field_debited_fmol")[s_i, p_i]) for p_i, pid in enumerate(p_ids)}
                for s_i, sid in enumerate(s_ids)
            },
            "continuum_field_diff_dissipated_energy_pJ": {
                sid: float(last("field_diff_dissipated_energy_pJ")[s_i])
                for s_i, sid in enumerate(s_ids)
            },
            "continuum_field_stencil_dissipated_energy_pJ": {
                pid: float(last("field_stencil_dissipated_energy_pJ")[p_i])
                for p_i, pid in enumerate(p_ids)
            },
            "continuum_field_bc_work_pJ": {
                sid: float(last("field_bc_work_pJ")[s_i]) for s_i, sid in enumerate(s_ids)
            },
        }

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(spec, declaration, schedule, inner_layout)

    # ------------------------------------------------------------ step parts

    def event(self, state, control, p, *, xp):
        return apply_event(state, control, p, xp=xp)

    def half_step(self, state, h, control, p, *, xp):
        return apply_half_step(state, h, control, p, xp=xp)

    def control_valid(self, control, p, *, xp):
        t0 = control.field_port_anchor_time_s
        pos0 = control.field_port_anchor_position_m
        vel = control.field_port_velocity_m_per_s
        ok = xp.all(xp.isfinite(t0) & (t0 >= 0.0))
        ok &= xp.all(
            xp.isfinite(pos0)
            & (pos0 >= p.field_low_m[None, :])
            & (pos0 <= p.field_high_m[None, :])
        )
        ok &= xp.all(xp.isfinite(vel))
        return ok

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        s_total, o_cap = row.extracellular_amount_increment.shape
        out = _scatter_species_port(
            -row.field_restage_delta_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        result["outside"] = result["outside"] + out
        add_total_term(result, out, xp=xp)
        grid_energy = _grid_energy_residual(row, p, xp=xp)
        sum_restage_f = entity_sum(row.field_restage_free_energy_pJ, axis=None, xp=xp)
        result["energy"] = result["energy"] - sum_restage_f + grid_energy
        return result, self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

    def _own_ledgers_with_energy(self, row, p, grid_energy, *, xp):
        s_g = row.field_amount_fmol.shape[0]
        dn = row.field_amount_fmol - p.field_initial_amount_fmol
        grid_delta = compensated_axis_sum(dn.reshape((s_g, -1)), axis=1, xp=xp)
        debited_s = entity_sum(row.field_debited_fmol, axis=1, xp=xp)
        material = grid_delta + debited_s + row.field_bc_sink_fmol - row.field_bc_source_fmol

        inc_sp = _gather_species_port(
            row.extracellular_amount_increment,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        debit_sync = (
            row.field_debited_fmol
            + row.field_interval_uptake_fmol
            - (row.field_restage_delta_fmol - inc_sp)
        )
        return dict(
            field_material=material,
            field_debit_sync=debit_sync,
            field_grid_energy=grid_energy,
        )

    def own_ledgers(self, row, p, *, xp):
        grid_energy = _grid_energy_residual(row, p, xp=xp)
        return self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        s_total, o_cap = row.extracellular_amount_increment.shape
        out_abs = _scatter_species_port(
            xp.abs(row.field_restage_delta_fmol),
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        magnitudes[1] = magnitudes[1] + out_abs
        magnitudes[2] = magnitudes[2] + entity_sum(out_abs, axis=1, xp=xp)
        e_mag = _grid_energy_magnitude(row, p, xp=xp) + entity_sum(
            xp.abs(row.field_restage_free_energy_pJ), axis=None, xp=xp
        )
        magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
        return magnitudes

    def own_magnitudes(self, row, p, *, xp):
        mat_mag = (
            entity_sum(
                xp.abs(row.field_amount_fmol) + xp.abs(p.field_initial_amount_fmol),
                axis=(1, 2, 3),
                xp=xp,
            )
            + entity_sum(xp.abs(row.field_debited_fmol), axis=1, xp=xp)
            + xp.abs(row.field_bc_sink_fmol)
            + xp.abs(row.field_bc_source_fmol)
        )
        ref_sp = _gather_species_port(
            p.extracellular_amount_reference,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        inc_sp = _gather_species_port(
            row.extracellular_amount_increment,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        sync_mag = (
            xp.abs(row.field_debited_fmol)
            + xp.abs(row.field_interval_uptake_fmol)
            + xp.abs(row.field_restage_delta_fmol)
            + xp.abs(inc_sp)
            + xp.abs(ref_sp)
        )
        e_mag = _grid_energy_magnitude(row, p, xp=xp)
        return (mat_mag, sync_mag, e_mag)

    def own_bounds(self, magnitudes, steps):
        rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
        mat_mag, sync_mag, e_mag = magnitudes
        return (
            MATERIAL_FLOOR_FMOL + rounding * mat_mag,
            MATERIAL_FLOOR_FMOL + rounding * sync_mag,
            ENERGY_FLOOR_PJ + rounding * e_mag,
        )


class OverlappingContinuumFieldExchange(ContinuumFieldExchange):
    """FR-84 Phase 2a static variant of ``cells.operator.continuum_field_exchange@1`` selected ONLY
    when ``overlap_mode == 'volume_partitioned'``. Implements Law A* (Volume-Partitioned
    Simultaneous Finite Staging, docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §2.3) using Door S
    scoped ``VIEW_FIELDS = ("extracellular_volume",)`` on continuum ports {o_p} only, exact
    mid-interval and boundary volume-gauge telescoping, O(S_g(V + PK)) scatter-gather kernels, and
    direct ``field_last_interval_slot_debit_fmol`` export, while preserving exact D148
    static-absence (0-diff jaxprs) on every Phase 1 and non-field world."""

    STATE_AXES = OVERLAP_STATE_AXES
    LAYOUT_FIELDS = OVERLAP_LAYOUT_FIELDS
    VIEW_FIELDS = ("extracellular_volume",)
    VIEW_CHANGES = {"extracellular_volume": Change("replace", "event", scoped=True)}
    CONFLICTS_VIEW = ("extracellular_amount_reference", "outside_active")
    SCOPED_READS = {name: Read("fixed", "event", scoped=True) for name in CONFLICTS_VIEW}
    UNITS = OVERLAP_UNITS
    RECORD_KINDS = OVERLAP_RECORD_KINDS
    ORIENTATION = OVERLAP_ORIENTATION

    def batch_signature(self, declaration):
        return (*super().batch_signature(declaration), declaration.overlap_mode)

    def working_size(self, spec):
        declaration, _ = _own_entry(spec)
        s_g = len(declaration.species)
        p_cnt = len(declaration.ports)
        k_st = _max_stencil_size(declaration)
        return super().working_size(spec) + 2 * p_cnt + s_g * p_cnt * k_st

    def fixed_working_size(self, spec):
        return super().fixed_working_size(spec) + spec.execution.extracellular_capacity

    def changed_slots(self, spec, declaration):
        outside = [c.id for c in spec.model.extracellular]
        slots = tuple(sorted(outside.index(pt.outside_node) for pt in declaration.ports))
        return {"extracellular_volume": slots}

    def view_slots(self, p, *, xp):
        return {"extracellular_volume": p.field_port_outside_mask}

    def changed_volume_nodes(self, spec, declaration):
        outside = [c.id for c in spec.model.extracellular]
        return tuple(sorted(outside.index(pt.outside_node) for pt in declaration.ports))

    def view(self, state, p, q, *, xp):
        base_vol = p.extracellular_volume if q is None else q.extracellular_volume
        eff_vol = state.field_stage_volume_scale * p.field_voxel_volume_pL
        if xp is np:
            out = np.asarray(base_vol, dtype=np.float64).copy()
            out[p.field_port_outside_slots] = eff_vol
        else:
            out = xp.asarray(base_vol, dtype=xp.float64).at[p.field_port_outside_slots].set(eff_vol)
        return dict(extracellular_volume=out)

    def summary(self, spec, declaration, schedule, history):
        base = super().summary(spec, declaration, schedule, history)
        p_ids = [pt.id for pt in declaration.ports]
        last_sigma = np.asarray(history.field_stage_volume_scale)[-1]
        base["continuum_field_overlap_mode"] = declaration.overlap_mode
        base["continuum_field_stage_volume_scale"] = {
            pid: float(last_sigma[p_i]) for p_i, pid in enumerate(p_ids)
        }
        return base

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind_overlapping(spec, declaration, schedule, inner_layout)

    def event(self, state, control, p, *, xp):
        return apply_event_overlapping(state, control, p, xp=xp)

    def half_step(self, state, h, control, p, *, xp):
        return apply_half_step_overlapping(state, h, control, p, xp=xp)

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid_overlapping(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid_overlapping(state, p, xp=xp)
        return own if valid is None else valid & own

    def ledger_terms(self, result, row, p, *, xp):
        s_total, o_cap = row.extracellular_amount_increment.shape
        out = _scatter_species_port(
            -row.field_restage_delta_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        result["outside"] = result["outside"] + out
        add_total_term(result, out, xp=xp)
        grid_energy = _grid_energy_residual(row, p, xp=xp)
        sum_restage_f = entity_sum(row.field_restage_free_energy_pJ, axis=None, xp=xp)
        sum_vol_gauge = entity_sum(row.field_volume_gauge_energy_pJ, axis=None, xp=xp)
        live_bridge, _ = _live_volume_gauge_bridge_pJ(row, p, xp=xp)
        result["energy"] = (
            result["energy"] - sum_restage_f + sum_vol_gauge + live_bridge + grid_energy
        )
        return result, self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        magnitudes = super().magnitude_terms(magnitudes, row, p, xp=xp)
        _, live_bridge_mag = _live_volume_gauge_bridge_pJ(row, p, xp=xp)
        vol_gauge_mag = entity_sum(xp.abs(row.field_volume_gauge_energy_pJ), axis=None, xp=xp)
        magnitudes[6] = magnitudes[6] + vol_gauge_mag + live_bridge_mag
        return magnitudes


OVERLAP_OPERATOR = check_declarations(OverlappingContinuumFieldExchange)()
