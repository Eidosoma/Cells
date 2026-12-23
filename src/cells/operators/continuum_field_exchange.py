"""Operator cells.operator.continuum_field_exchange@1: conservative moving-cell <-> 3D/nD
reaction-diffusion continuum field exchange via Coupled Finite-Extracellular-Node Staging (FR-84).

Design specifications: docs/MOVING_FIELD_EXCHANGE_DESIGN.md (Phase 1; D142, D491, D493) and
docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md (Phases 2a/2b/2c; D494, D496, D497).

Each declared continuum port p binds 1-to-1 to a live finite @3 extracellular staging node o_p
(reservoir = False, declared V_{o_p} = V_vox). Over each exchange interval [t_m, t_{m+1}) of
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
   transfer dS = n_in - n_out onto the anchored stencil voxels using exact finite-amplitude
   uptake/secretion thermodynamics (booking manifestly non-negative
   `field_stencil_dissipated_energy_pJ >= 0`), then advances 3D Strang-split ADI Crank-Nicolson
   diffusion (booking `field_diff_dissipated_energy_pJ >= 0`, `field_bc_source_fmol`,
   `field_bc_sink_fmol`, and `field_bc_work_pJ`).

Staged static-variant scope (all variants share LAW_ID and dispatch statically in pump_composite
to preserve D148 0-diff jaxprs on non-field and lower-phase worlds):
- Phase 1 (`ContinuumFieldExchange`, default `overlap_mode="disjoint_only"`): CPU FP64, single
  cell with 1 shared port or P >= 2 disjoint-footprint ports, neutral grid species only,
  `neumann` / `periodic` / `dirichlet` walls, `VIEW_FIELDS = ()`.
- Phase 2a (`OverlappingContinuumFieldExchange`, `overlap_mode="volume_partitioned"`): multi-cell
  overlapping footprints via Law A* volume-partitioned simultaneous finite staging
  (sigma_p in [1/P, 1], Door S scoped `VIEW_FIELDS = ("extracellular_volume",)` on continuum ports
  only), exact mid-interval and boundary volume-gauge telescoping (`field_stage_volume_scale`,
  `field_volume_gauge_energy_pJ`), O(S_g(V + PK)) scatter-gather kernels, and per-slot signed
  debit export (`field_last_interval_slot_debit_fmol`).
- Phase 2b (`BufferedContinuumFieldExchange`, `electrolyte` block declared): buffered and/or
  charged exterior voxels coupled to `cells.kind.rapid_proton_buffer@1` /
  `cells.binding.rapid_binding@1`, exact fractional-volume well-mixed return with speciation heat
  Phi_spec >= 0, facilitated buffered diffusion (equal-D, immobile-B, and unequal-D 1D tridiagonal
  M-matrix Newton), two-plate membrane capacitance Q_{o_p} = -C_p V_m under uniform exterior gauge
  phi_o == 0, electroneutral bulk re-staging via a declared unmoved monovalent `counter_ion`
  (`field_counter_ion_restage_delta_fmol`), fail-closed swamping-salt liquid-junction envelope
  (`field_max_lj_potential_V <= max_liquid_junction_V`), and electrogenic/rotary membrane ports
  (at most one charged/buffered port per cell).
- Phase 2c (`phase2c_operator`, opt-in): canonical `(x, y, z)` directional signed face-transfer
  readouts (`grid.face_flux_readout` in `{"none", "axis_totals", "full_faces"}`) across Phases
  1/2a/2b, and neutral `finite_reservoir` box boundary faces (`field_reservoir_amount_fmol`,
  `field_reservoir_amount_increment_fmol`, exact EE convex mixing and BE host-precomputed rank-2
  Schur solve; refused on charged/buffered grids).

Fail-closed refusals retained across all phases: non-deterministic GPU backend (GPU FP64 requires
``XLA_FLAGS`` to unambiguously set ``--xla_gpu_deterministic_ops=true``, D335/D482), RK4 solver,
`projective`, `fine_windows`, X2 (`energy_check`), volume-changing / slot-closing / retiring /
`cells.operator.liquid_routing@1` partners, cell-owned compartment ports, extracellular faces on
continuum ports, non-uniform `exchange_interval_steps`, multiple charged/buffered continuum ports
on one cell, `finite_reservoir` on charged/buffered grids, multi-ligand unequal-mobile-D
`cells.binding.rapid_binding@1`, and spatially varying exterior electrostatic potential
phi_o(x, t) (full 3D PNP).
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import cache
from types import MappingProxyType

import numpy as np

from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.laws.electrochemistry import R
from cells.models import surface_pump as first
from cells.numerics import continuum_grid as cg
from cells.numerics.clock_instants import ON_THE_GRID, on_grid
from cells.numerics.compensated_sum import (
    add_outside_pair,
    add_total_term,
    compensated_axis_sum,
    pair_add,
    two_sum,
)
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import species_common as common
from cells.operators.contract import Change, Operator, Read, check_declarations
from cells.registry import species_registry

LAW_ID = "cells.operator.continuum_field_exchange@1"
STEP_ID = "adi_cn_finite_staging_exchange@1"
TRAJECTORIES_KEY = "continuum_field_trajectories"

STEP_RTOL = 1e-6
SUBSTEP_END_RTOL = 1e-9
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
FACE_FLUX_NONE = cg.FACE_FLUX_NONE
FACE_FLUX_AXIS_TOTALS = cg.FACE_FLUX_AXIS_TOTALS
FACE_FLUX_FULL_FACES = cg.FACE_FLUX_FULL_FACES
FACE_FLUX_READOUTS = cg.FACE_FLUX_READOUTS
STORAGE_TOTAL = "total"
STORAGE_INCREMENT = "increment"
STORAGE_MODES = (STORAGE_TOTAL, STORAGE_INCREMENT)

# Named fail-closed refusal prefixes (§4.2 & Phase 2a/2b/2c §5.4)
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
MISSING_ELECTROLYTE = "missing_electrolyte_spec"
INVALID_COUNTER_ION = "invalid_counter_ion"
BUFFERED_PORT_CLOSURE_MISMATCH = "buffered_port_closure_mismatch"
MULTI_CHARGED_PORTS_SAME_CELL = "multi_charged_ports_same_cell_phase2"
UNSUPPORTED_BUFFERED_DIFFUSIVITY = "unsupported_buffered_diffusivity_phase2"
BUFFERED_VOXEL_CLOSURE = "buffered_voxel_closure"
LIQUID_JUNCTION_ENVELOPE = "liquid_junction_envelope"
UNSUPPORTED_FINITE_RESERVOIR_BUFFERED = "unsupported_finite_reservoir_buffered_phase2c"

DEFAULT_MAX_LIQUID_JUNCTION_V = 1e-4

STATE_AXES = {
    "field_amount_fmol": ["field_species", "field_z", "field_y", "field_x"],
    "field_bc_source_fmol": ["field_species"],
    "field_bc_sink_fmol": ["field_species"],
    "field_bc_work_pJ": ["field_species"],
    "field_diff_dissipated_energy_pJ": ["field_species"],
    "field_stencil_dissipated_energy_pJ": ["field_port"],
    "field_restage_delta_fmol": ["field_species", "field_port"],
    "field_restage_delta_comp_fmol": ["field_species", "field_port"],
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
    "field_substep_elapsed_s": ["field_clock"],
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
        "field_restage_delta_comp_fmol": "cumulative",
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
        "field_substep_elapsed_s": "level",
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

BUFFERED_STATE_AXES = OVERLAP_STATE_AXES | {
    "field_counter_ion_restage_delta_fmol": ["field_port"],
    "field_counter_ion_restage_delta_comp_fmol": ["field_port"],
    "field_max_lj_potential_V": ["field_clock"],
}

BUFFERED_LAYOUT_FIELDS = (
    *OVERLAP_LAYOUT_FIELDS,
    "field_enforce_disjoint",
    "field_species_valence",
    "field_counter_ion_row",
    "field_counter_ion_valence",
    "field_background_ionic_strength_mM",
    "field_max_liquid_junction_V",
    "field_buf_ligand_grid_idx",
    "field_buf_binder_grid_idx",
    "field_unheld_grid_idx",
    "field_initial_free_u",
    "field_bc_free_u",
    "field_bc_forms_mM",
    "field_buf_k_mM",
    "field_buf_k_on",
    "field_buf_mu_base_prime",
    "field_buf_equal_d_xyz",
    "field_buf_immobile_binders_xyz",
    "field_buf_is_b4",
    "field_buf_counts",
    "field_buf_present",
    "field_buf_log_beta",
    "field_buf_comp_l",
    "field_buf_comp_b",
    "field_buf_margin_vertices",
    "field_buf_step_matrix",
    "field_buf_step_from",
    "field_buf_step_ligand",
    "field_buf_step_kon",
    "field_buf_conservation",
)

BUFFERED_RECORD_KINDS = MappingProxyType(
    dict(OVERLAP_RECORD_KINDS)
    | {
        "field_counter_ion_restage_delta_fmol": "cumulative",
        "field_counter_ion_restage_delta_comp_fmol": "cumulative",
        "field_max_lj_potential_V": "level",
    }
)

AXIS_TOTALS_STATE_AXES = {
    "field_last_interval_plane_transfer_x_fmol": ["field_species", "field_x_face"],
    "field_last_interval_plane_transfer_y_fmol": ["field_species", "field_y_face"],
    "field_last_interval_plane_transfer_z_fmol": ["field_species", "field_z_face"],
}
FULL_FACES_STATE_AXES = {
    "field_last_interval_face_transfer_x_fmol": ["field_species", "field_z", "field_y", "field_x_face"],
    "field_last_interval_face_transfer_y_fmol": ["field_species", "field_z", "field_y_face", "field_x"],
    "field_last_interval_face_transfer_z_fmol": ["field_species", "field_z_face", "field_y", "field_x"],
}
RESERVOIR_STATE_AXES = {
    "field_reservoir_amount_fmol": ["field_species", "field_reservoir"],
    "field_reservoir_amount_increment_fmol": ["field_species", "field_reservoir"],
}
RESERVOIR_LAYOUT_FIELDS = (
    "field_reservoir_face_indices",
    "field_reservoir_volume_pL",
    "field_reservoir_initial_amount_fmol",
    "field_bc_reservoir_volume_pL",
    "field_res_x_z_low",
    "field_res_x_z_high",
    "field_res_x_inv_s00",
    "field_res_x_inv_s01",
    "field_res_x_inv_s10",
    "field_res_x_inv_s11",
    "field_res_y_z_low",
    "field_res_y_z_high",
    "field_res_y_inv_s00",
    "field_res_y_inv_s01",
    "field_res_y_inv_s10",
    "field_res_y_inv_s11",
    "field_res_z_z_low",
    "field_res_z_z_high",
    "field_res_z_inv_s00",
    "field_res_z_inv_s01",
    "field_res_z_inv_s10",
    "field_res_z_inv_s11",
)
AXIS_TOTALS_RECORD_KINDS = MappingProxyType(dict.fromkeys(AXIS_TOTALS_STATE_AXES, "level"))
FULL_FACES_RECORD_KINDS = MappingProxyType(dict.fromkeys(FULL_FACES_STATE_AXES, "level"))
RESERVOIR_RECORD_KINDS = MappingProxyType(
    {
        "field_reservoir_amount_fmol": "amount",
        "field_reservoir_amount_increment_fmol": "amount",
    }
)
RESERVOIR_RECORD_REFERENCES = MappingProxyType(
    {"field_reservoir_amount_increment_fmol": "field_reservoir_initial_amount_fmol"}
)
INCREMENT_RECORD_REFERENCES = MappingProxyType(
    {
        "field_amount_increment_fmol": "field_baseline_grid_fmol",
        "field_stage_in_increment_fmol": "field_port_reference_amount_fmol",
    }
)
INCREMENT_EXTRA_LAYOUT_FIELDS = (
    "field_baseline_amount_fmol",
    "field_baseline_grid_fmol",
    "field_initial_increment_fmol",
    "field_bc_dirichlet_increment_fmol",
    "field_port_reference_amount_fmol",
    "field_port_baseline_offset_fmol",
)
INCREMENT_RESERVOIR_EXTRA_LAYOUT_FIELDS = ("field_bc_reservoir_base_increment_fmol",)
DILUTE_CAP_LAYOUT_FIELDS = (
    "field_port_cell_weights",
    "field_max_dilute_volume_fraction",
)
PHYSICAL_CONTACT_LAYOUT_FIELDS = (
    "field_port_box_size_m",
    "field_port_volume_pL",
    "field_port_volume_ratio",
)
AXIS_TOTALS_ORIENTATION = MappingProxyType(
    {
        "field_last_interval_plane_transfer_x_fmol": {
            "from": "low_side",
            "to": "high_side",
            "says": "positive for signed net solute transfer across this x-normal face plane in the +x direction over the most recently completed exchange interval",
        },
        "field_last_interval_plane_transfer_y_fmol": {
            "from": "low_side",
            "to": "high_side",
            "says": "positive for signed net solute transfer across this y-normal face plane in the +y direction over the most recently completed exchange interval",
        },
        "field_last_interval_plane_transfer_z_fmol": {
            "from": "low_side",
            "to": "high_side",
            "says": "positive for signed net solute transfer across this z-normal face plane in the +z direction over the most recently completed exchange interval",
        },
    }
)


def refusal(name: str, detail: str) -> ConfigError:
    return ConfigError(f"{LAW_ID}: {name}: {detail}")


# ------------------------------------------------------------------ immutable declaration types


@dataclass(frozen=True)
class BoundarySpec:
    kind: str  # "neumann" | "periodic" | "dirichlet" | "finite_reservoir"
    concentrations_mM: tuple = ()  # ((species_id, float), ...) for dirichlet or finite_reservoir
    volume_pL: float | None = None  # strictly positive float for finite_reservoir


@dataclass(frozen=True)
class GridSpec:
    shape: tuple  # (nx, ny, nz) ints >= 1
    low_m: tuple  # (x0, y0, z0) floats
    spacing_m: tuple  # (dx, dy, dz) positive floats
    boundaries: tuple  # 6 BoundarySpecs in FACE_KEYS order
    face_flux_readout: str = FACE_FLUX_NONE
    explicit_face_flux_readout: bool = False
    storage_mode: str = STORAGE_TOTAL
    explicit_storage_mode: bool = False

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
    baseline_concentration_mM: float | None = None


@dataclass(frozen=True)
class FootprintSpec:
    law: str  # "nearest" | "trilinear" | "gaussian_3x3x3" | "box"
    sigma_m: float | None = None
    size_m: tuple[float, float, float] | None = None
    anisotropic_size: bool = field(default=False, compare=False)

    def contact_volume_pL(self, grid: GridSpec) -> float:
        if self.law == "box":
            if self.size_m is None:
                raise ConfigError("box footprint requires size_m")
            return cg.PL_PER_M3 * self.size_m[0] * self.size_m[1] * self.size_m[2]
        return grid.voxel_volume_pL

    def box_span_xyz(self, grid: GridSpec) -> tuple[int, int, int]:
        if self.law != "box" or self.size_m is None:
            raise ConfigError(f"box_span_xyz requires law='box', got {self.law!r}")
        return (
            int(math.ceil(self.size_m[0] / grid.spacing_m[0])) + 1,
            int(math.ceil(self.size_m[1] / grid.spacing_m[1])) + 1,
            int(math.ceil(self.size_m[2] / grid.spacing_m[2])) + 1,
        )


@dataclass(frozen=True)
class PortSpec:
    id: str
    outside_node: str
    footprint: FootprintSpec
    exchange_interval_steps: int
    initial_position_m: tuple | None = None


@dataclass(frozen=True)
class ElectrolyteSpec:
    counter_ion: str
    background_ionic_strength_mM: float
    max_liquid_junction_V: float = DEFAULT_MAX_LIQUID_JUNCTION_V
    explicit_max_lj: bool = False


@dataclass(frozen=True)
class ContinuumFieldDeclaration:
    law: str
    grid: GridSpec
    species: tuple  # (FieldSpeciesSpec, ...)
    ports: tuple  # (PortSpec, ...)
    overlap_mode: str = OVERLAP_DISJOINT
    explicit_overlap_mode: bool = False
    electrolyte: ElectrolyteSpec | None = None
    max_dilute_volume_fraction: float | None = None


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


def _port_box_margin_m(footprint: FootprintSpec | None, grid: GridSpec) -> tuple[float, float, float]:
    if footprint is None or footprint.law != "box" or footprint.size_m is None:
        return (0.0, 0.0, 0.0)
    return (
        0.0 if grid.boundaries[0].kind == "periodic" else 0.5 * footprint.size_m[0],
        0.0 if grid.boundaries[2].kind == "periodic" else 0.5 * footprint.size_m[1],
        0.0 if grid.boundaries[4].kind == "periodic" else 0.5 * footprint.size_m[2],
    )


def _pos_in_box(pos, grid: GridSpec, what: str, *, footprint: FootprintSpec | None = None):
    low, high = grid.low_m, grid.high_m
    margin = _port_box_margin_m(footprint, grid)
    for d, axis in enumerate(("x", "y", "z")):
        lo_d = low[d] + margin[d]
        hi_d = high[d] - margin[d]
        if not (lo_d <= pos[d] <= hi_d):
            raise refusal(
                TRAJECTORY_OOB,
                f"{what} {axis}-coordinate {pos[d]!r} lies outside [{lo_d!r}, {hi_d!r}]",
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


def _evaluate_initial_increment_grid(
    grid: GridSpec, sp: FieldSpeciesSpec
) -> tuple[float, np.ndarray]:
    """Deterministically build `(c_base_mM, dc0_mM [Nz, Ny, Nx])` on host with zero bulk
    cancellation across all four `INITIAL_FORMS`, applying any optional user
    `baseline_concentration_mM` override cleanly."""
    init = sp.initial
    species_id = sp.identity.id
    nx, ny, nz = grid.shape
    low = np.asarray(grid.low_m, dtype=np.float64)
    dx = np.asarray(grid.spacing_m, dtype=np.float64)

    if init.form == "uniform":
        c_nat = float(init.concentration_mM)
        dc_nat = np.zeros((nz, ny, nx), dtype=np.float64)
    elif init.form == "gaussian_pulse":
        c_nat = float(init.baseline_mM)
        xs = low[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx[0]
        ys = low[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dx[1]
        zs = low[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dx[2]
        dc_nat = np.zeros((nz, ny, nx), dtype=np.float64)
        for pulse in init.pulses:
            cx, cy, cz = pulse.center_m
            sx, sy, sz = pulse.sigma_m
            r2 = (
                ((xs[None, None, :] - cx) / sx) ** 2
                + ((ys[None, :, None] - cy) / sy) ** 2
                + ((zs[:, None, None] - cz) / sz) ** 2
            )
            dc_nat = dc_nat + pulse.amplitude_mM * np.exp(-0.5 * r2)
    elif init.form == "linear_gradient":
        origin = np.asarray(
            init.origin_m if init.origin_m is not None else grid.low_m, dtype=np.float64
        )
        gx, gy, gz = init.gradient_mM_per_m
        xc = low[0] + 0.5 * nx * dx[0]
        yc = low[1] + 0.5 * ny * dx[1]
        zc = low[2] + 0.5 * nz * dx[2]
        c_nat = float(
            ((init.base_mM + gx * (xc - origin[0])) + gy * (yc - origin[1])) + gz * (zc - origin[2])
        )
        dx_c = (low[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx[0]) - xc
        dy_c = (low[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dx[1]) - yc
        dz_c = (low[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dx[2]) - zc
        dc_nat = (gx * dx_c[None, None, :] + gy * dy_c[None, :, None]) + gz * dz_c[:, None, None]
    elif init.form == "explicit_array":
        arr = np.asarray(init.explicit_values_mM, dtype=np.float64).reshape((nz, ny, nx))
        if sp.baseline_concentration_mM is not None:
            c_base = float(sp.baseline_concentration_mM)
            dc_0 = arr - c_base
        else:
            c_base = float(math.fsum(init.explicit_values_mM) / (nx * ny * nz))
            dc_0 = arr - c_base
    else:
        raise refusal(INVALID_GRID, f"unknown initial form {init.form!r}")

    if init.form != "explicit_array":
        if sp.baseline_concentration_mM is not None:
            c_base = float(sp.baseline_concentration_mM)
            dc_0 = (c_nat - c_base) + dc_nat
        else:
            c_base = c_nat
            dc_0 = dc_nat

    c_tot = c_base + dc_0
    if not (
        math.isfinite(c_base)
        and c_base >= 0.0
        and np.all(np.isfinite(dc_0))
        and np.all(dc_0 > -c_base)
        and np.all(np.isfinite(c_tot))
        and np.all(c_tot > 0.0)
    ):
        raise refusal(
            INVALID_GRID,
            f"initial increment concentration field for species {species_id!r} must be strictly "
            "positive and finite everywhere",
        )
    return c_base, dc_0.astype(np.float64)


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
        optional={"overlap_mode", "electrolyte", "max_dilute_volume_fraction"},
    )
    if raw["law"] != LAW_ID:
        raise refusal(INVALID_GRID, f"requires law {LAW_ID}")
    max_dilute_volume_fraction = None
    if "max_dilute_volume_fraction" in raw:
        max_dilute_volume_fraction = _pos_float(
            raw["max_dilute_volume_fraction"], "max_dilute_volume_fraction"
        )
        if max_dilute_volume_fraction > 1.0:
            raise refusal(
                INVALID_GRID,
                f"max_dilute_volume_fraction must lie in (0, 1], got {max_dilute_volume_fraction}",
            )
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
    _fields_opt(
        raw_grid,
        {"shape", "low_m", "spacing_m", "boundaries"},
        f"{LAW_ID} grid",
        optional={"face_flux_readout", "storage_mode"},
    )
    if "face_flux_readout" in raw_grid:
        face_flux_readout = raw_grid["face_flux_readout"]
        if type(face_flux_readout) is not str or face_flux_readout not in FACE_FLUX_READOUTS:
            raise refusal(
                INVALID_GRID,
                f"grid.face_flux_readout {face_flux_readout!r} must be one of {FACE_FLUX_READOUTS}",
            )
        explicit_face_flux_readout = True
    else:
        face_flux_readout = FACE_FLUX_NONE
        explicit_face_flux_readout = False
    if "storage_mode" in raw_grid:
        storage_mode = raw_grid["storage_mode"]
        if type(storage_mode) is not str or storage_mode not in STORAGE_MODES:
            raise refusal(
                INVALID_GRID,
                f"grid.storage_mode {storage_mode!r} must be one of {STORAGE_MODES}",
            )
        explicit_storage_mode = True
    else:
        storage_mode = STORAGE_TOTAL
        explicit_storage_mode = False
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
    held_stage = _stage_read_species(base)
    raw_species = raw["species"]
    if type(raw_species) is not list or not raw_species:
        raise refusal(INVALID_GRID, "species must be a non-empty list")

    # Pre-build temporary grid without boundaries so initial fields can validate coordinates
    dummy_grid = GridSpec(shape, low_m, spacing_m, ())
    species_list = []
    seen_species = set()
    for entry in raw_species:
        _fields_opt(
            entry,
            {"id", "diffusivity_m2_per_s", "initial", "catalogue", "evidence"},
            f"{LAW_ID} species entry",
            optional={"baseline_concentration_mM"},
        )
        sid = identifier(entry["id"])
        if sid in seen_species:
            raise refusal(INVALID_GRID, f"species {sid!r} declared twice")
        if sid not in valence:
            raise refusal(INVALID_GRID, f"species {sid!r} is not declared by the inner model")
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
        baseline_c = None
        if "baseline_concentration_mM" in entry and entry["baseline_concentration_mM"] is not None:
            if storage_mode != STORAGE_INCREMENT:
                raise refusal(
                    INVALID_GRID,
                    f"species {sid!r}: baseline_concentration_mM is only admitted when "
                    f"grid.storage_mode == {STORAGE_INCREMENT!r}",
                )
            baseline_c = _nonneg_float(
                entry["baseline_concentration_mM"],
                f"species {sid!r} baseline_concentration_mM",
            )
        ident = species_registry.parse_identity(entry["catalogue"], entry["evidence"], LAW_ID)
        init_spec = _parse_initial_field(entry["initial"], dummy_grid, sid)
        species_list.append(
            FieldSpeciesSpec(
                identity=common.SpeciesIdentity(sid, ident.catalogue, ident.evidence),
                diffusivity_m2_per_s=diff_xyz,
                anisotropic=anisotropic,
                initial=init_spec,
                baseline_concentration_mM=baseline_c,
            )
        )
    species_tuple = tuple(species_list)
    species_order = tuple(s.identity.id for s in species_tuple)

    # -------------------- electrolyte (Phase 2b) --------------------
    has_charged_grid = any(valence[sid] != 0 for sid in species_order)
    has_stage_read_grid = any(sid in held_stage for sid in species_order)
    needs_electrolyte = has_charged_grid or has_stage_read_grid

    electrolyte = None
    if "electrolyte" in raw:
        raw_el = raw["electrolyte"]
        if not isinstance(raw_el, dict):
            raise refusal(
                MISSING_ELECTROLYTE,
                "electrolyte must be an object declaring counter_ion and background_ionic_strength_mM",
            )
        missing_el = {"counter_ion", "background_ionic_strength_mM"} - set(raw_el)
        unknown_el = set(raw_el) - {
            "counter_ion",
            "background_ionic_strength_mM",
            "max_liquid_junction_V",
        }
        if missing_el:
            raise refusal(
                MISSING_ELECTROLYTE,
                f"electrolyte missing required keys {sorted(missing_el)}",
            )
        if unknown_el:
            raise refusal(
                INVALID_GRID,
                f"electrolyte has unknown keys {sorted(unknown_el)}",
            )
        if not needs_electrolyte:
            raise refusal(
                INVALID_GRID,
                "electrolyte block is refused on a purely neutral unbuffered continuum grid",
            )
        bg_ion = identifier(raw_el["counter_ion"])
        if bg_ion not in valence:
            raise refusal(
                INVALID_COUNTER_ION,
                f"counter_ion {bg_ion!r} is not declared by the inner model",
            )
        if abs(valence[bg_ion]) != 1:
            raise refusal(
                INVALID_COUNTER_ION,
                f"counter_ion {bg_ion!r} has valence {valence[bg_ion]}; must be monovalent (|z| == 1)",
            )
        if bg_ion in seen_species:
            raise refusal(
                INVALID_COUNTER_ION,
                f"counter_ion {bg_ion!r} cannot also be listed in continuum grid species",
            )
        if bg_ion in held_stage:
            raise refusal(
                INVALID_COUNTER_ION,
                f"counter_ion {bg_ion!r} cannot be held by a stage_read closure",
            )
        reg = species_registry.declared(base)
        if reg is not None:
            bg_entry = reg.entry(bg_ion)
            if bg_entry is not None and (
                bg_entry.protonated_standard_mu_RT is not None or bg_entry.forms
            ):
                raise refusal(
                    INVALID_COUNTER_ION,
                    f"counter_ion {bg_ion!r} cannot be a buffered/multi-form species",
                )
        bg_ionic_strength = _pos_float(
            raw_el["background_ionic_strength_mM"],
            "electrolyte.background_ionic_strength_mM",
            name=MISSING_ELECTROLYTE,
        )
        if "max_liquid_junction_V" in raw_el:
            max_lj = _pos_float(
                raw_el["max_liquid_junction_V"],
                "electrolyte.max_liquid_junction_V",
                name=LIQUID_JUNCTION_ENVELOPE,
            )
            explicit_max_lj = True
        else:
            max_lj = DEFAULT_MAX_LIQUID_JUNCTION_V
            explicit_max_lj = False
        electrolyte = ElectrolyteSpec(
            counter_ion=bg_ion,
            background_ionic_strength_mM=bg_ionic_strength,
            max_liquid_junction_V=max_lj,
            explicit_max_lj=explicit_max_lj,
        )
    elif needs_electrolyte:
        charged_list = [sid for sid in species_order if valence[sid] != 0]
        stage_list = [sid for sid in species_order if sid in held_stage]
        raise refusal(
            MISSING_ELECTROLYTE,
            f"charged ({charged_list}) or stage_read ({stage_list}) grid species require an "
            "electrolyte block declaring counter_ion and background_ionic_strength_mM",
        )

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
        elif kind == "finite_reservoir":
            _fields(
                entry,
                {"kind", "volume_pL", "initial_concentration_mM"},
                f"{LAW_ID} finite_reservoir boundary {face}",
            )
            vol_pL = _pos_float(entry["volume_pL"], f"boundary {face} volume_pL")
            raw_c = entry["initial_concentration_mM"]
            if not isinstance(raw_c, dict) or set(raw_c) != set(species_order):
                raise refusal(
                    INVALID_GRID,
                    f"finite_reservoir boundary {face} initial_concentration_mM must map every "
                    f"grid species {list(species_order)}",
                )
            concs = tuple(
                (
                    sid,
                    _pos_float(raw_c[sid], f"boundary {face} initial_concentration_mM[{sid!r}]"),
                )
                for sid in species_order
            )
            bcs.append(
                BoundarySpec(kind="finite_reservoir", concentrations_mM=concs, volume_pL=vol_pL)
            )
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
    if electrolyte is not None and any(bc.kind == "finite_reservoir" for bc in bcs):
        raise refusal(
            UNSUPPORTED_FINITE_RESERVOIR_BUFFERED,
            "finite_reservoir box boundary faces are refused on charged/buffered (electrolyte) "
            "continuum grids in Phase 2c; neutral Phase 1/2a continuum grids support finite_reservoir",
        )
    grid = GridSpec(
        shape,
        low_m,
        spacing_m,
        tuple(bcs),
        face_flux_readout=face_flux_readout,
        explicit_face_flux_readout=explicit_face_flux_readout,
        storage_mode=storage_mode,
        explicit_storage_mode=explicit_storage_mode,
    )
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
        elif fp_law == "box":
            _fields(raw_fp, {"law", "size_m"}, f"{LAW_ID} box footprint")
            raw_size = raw_fp["size_m"]
            if type(raw_size) is list:
                size_xyz = _vec3(raw_size, f"port {pid!r} footprint size_m", positive=True)
                aniso_size = True
            else:
                s_val = _pos_float(raw_size, f"port {pid!r} footprint size_m")
                size_xyz = (s_val, s_val, s_val)
                aniso_size = False
            for d, axis_name in enumerate(("x", "y", "z")):
                extent_d = grid.shape[d] * grid.spacing_m[d]
                if size_xyz[d] > extent_d:
                    raise refusal(
                        INVALID_GRID,
                        f"port {pid!r} box footprint size_m[{axis_name}]={size_xyz[d]!r} exceeds "
                        f"grid {axis_name}-extent {extent_d!r}",
                    )
            fp_spec = FootprintSpec(
                law=fp_law,
                size_m=size_xyz,
                anisotropic_size=aniso_size,
            )
            span_xyz = fp_spec.box_span_xyz(grid)
            if math.prod(span_xyz) > cg.MAX_BOX_STENCIL_SIZE:
                raise refusal(
                    INVALID_GRID,
                    f"port {pid!r} box footprint stencil span {span_xyz!r} "
                    f"({math.prod(span_xyz)} slots) exceeds MAX_BOX_STENCIL_SIZE="
                    f"{cg.MAX_BOX_STENCIL_SIZE}",
                )
        else:
            _fields(raw_fp, {"law"}, f"{LAW_ID} footprint")
            fp_spec = FootprintSpec(law=fp_law)

        v_port = fp_spec.contact_volume_pL(grid)
        if abs(node.volume_pL - v_port) > VOLUME_RTOL * v_port:
            expected_desc = (
                f"box contact volume {v_port!r} pL"
                if fp_spec.law == "box"
                else f"grid voxel volume {v_port!r} pL"
            )
            raise refusal(
                PORT_VOLUME_MISMATCH,
                f"port {pid!r} outside_node {node_id!r} has volume {node.volume_pL!r} pL, "
                f"which does not match {expected_desc}",
            )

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
                f"uniform exchange_interval_steps across ports is required "
                f"({k_exch} != {interval_steps_seen})",
            )

        init_pos = None
        if "initial_position_m" in entry and entry["initial_position_m"] is not None:
            init_pos = _vec3(entry["initial_position_m"], f"port {pid!r} initial_position_m", name=TRAJECTORY_OOB)
            _pos_in_box(init_pos, grid, f"port {pid!r} initial_position_m", footprint=fp_spec)

        ports.append(PortSpec(pid, node_id, fp_spec, k_exch, init_pos))

    box_spans = [pt.footprint.box_span_xyz(grid) for pt in ports if pt.footprint.law == "box"]
    if box_spans:
        combined_span = tuple(max(sp[d] for sp in box_spans) for d in range(3))
        if math.prod(combined_span) > cg.MAX_BOX_STENCIL_SIZE:
            raise refusal(
                INVALID_GRID,
                f"combined box footprint stencil span {combined_span!r} "
                f"({math.prod(combined_span)} slots) exceeds MAX_BOX_STENCIL_SIZE="
                f"{cg.MAX_BOX_STENCIL_SIZE}",
            )

    return ContinuumFieldDeclaration(
        LAW_ID,
        grid,
        species_tuple,
        tuple(ports),
        overlap_mode=overlap_mode,
        explicit_overlap_mode=explicit_overlap_mode,
        electrolyte=electrolyte,
        max_dilute_volume_fraction=max_dilute_volume_fraction,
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
        elif bc.kind == "finite_reservoir":
            bcs_out[face] = {
                "kind": "finite_reservoir",
                "volume_pL": bc.volume_pL,
                "initial_concentration_mM": dict(bc.concentrations_mM),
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
        sp_entry = {
            "id": sp.identity.id,
            "diffusivity_m2_per_s": (
                list(sp.diffusivity_m2_per_s) if sp.anisotropic else sp.diffusivity_m2_per_s[0]
            ),
            "initial": _initial_field_to_dict(sp.initial),
            "catalogue": cat,
            "evidence": sp.identity.evidence,
        }
        if sp.baseline_concentration_mM is not None:
            sp_entry["baseline_concentration_mM"] = sp.baseline_concentration_mM
        species_out.append(sp_entry)
    ports_out = []
    for pt in declaration.ports:
        fp = {"law": pt.footprint.law}
        if pt.footprint.sigma_m is not None:
            fp["sigma_m"] = pt.footprint.sigma_m
        if pt.footprint.size_m is not None:
            fp["size_m"] = (
                list(pt.footprint.size_m)
                if pt.footprint.anisotropic_size
                else pt.footprint.size_m[0]
            )
        item = {
            "id": pt.id,
            "outside_node": pt.outside_node,
            "footprint": fp,
            "exchange_interval_steps": pt.exchange_interval_steps,
        }
        if pt.initial_position_m is not None:
            item["initial_position_m"] = list(pt.initial_position_m)
        ports_out.append(item)
    grid_out = {
        "shape": list(g.shape),
        "low_m": list(g.low_m),
        "spacing_m": list(g.spacing_m),
        "boundaries": bcs_out,
    }
    if g.explicit_face_flux_readout or g.face_flux_readout != FACE_FLUX_NONE:
        grid_out["face_flux_readout"] = g.face_flux_readout
    if g.explicit_storage_mode or g.storage_mode != STORAGE_TOTAL:
        grid_out["storage_mode"] = g.storage_mode
    out = {
        "law": declaration.law,
        "grid": grid_out,
        "species": species_out,
        "ports": ports_out,
    }
    if declaration.explicit_overlap_mode or declaration.overlap_mode != OVERLAP_DISJOINT:
        out["overlap_mode"] = declaration.overlap_mode
    if declaration.electrolyte is not None:
        el = declaration.electrolyte
        el_dict = {
            "counter_ion": el.counter_ion,
            "background_ionic_strength_mM": el.background_ionic_strength_mM,
        }
        if el.explicit_max_lj or el.max_liquid_junction_V != DEFAULT_MAX_LIQUID_JUNCTION_V:
            el_dict["max_liquid_junction_V"] = el.max_liquid_junction_V
        out["electrolyte"] = el_dict
    if declaration.max_dilute_volume_fraction is not None:
        out["max_dilute_volume_fraction"] = declaration.max_dilute_volume_fraction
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
            _pos_in_box(
                pos,
                declaration.grid,
                f"port {pid!r} waypoint {idx} position_m",
                footprint=ports_by_id[pid].footprint,
            )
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


def _declaration_box_span_xyz(declaration: ContinuumFieldDeclaration) -> tuple[int, int, int] | None:
    """Combined static 3D box-overlap stencil span `(Mx, My, Mz)` when any port declares
    `footprint.law == 'box'`, else `None` (preserving exact D148 static absence)."""
    spans = [pt.footprint.box_span_xyz(declaration.grid) for pt in declaration.ports if pt.footprint.law == "box"]
    if not spans:
        return None
    return (
        max(sp[0] for sp in spans),
        max(sp[1] for sp in spans),
        max(sp[2] for sp in spans),
    )


def physical_box_span_xyz(spec_model) -> tuple[int, int, int] | None:
    """Return static `(Mx, My, Mz)` iff `spec_model` declares any `'box'` physical-contact
    continuum port, else `None` for exact D148 static-absence on all non-box worlds."""
    for decl in getattr(spec_model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            return _declaration_box_span_xyz(decl)
    return None


def _declaration_box_sizes_m(declaration: ContinuumFieldDeclaration) -> np.ndarray:
    """[P, 3] physical box sizes (m); (0, 0, 0) on non-box ports in mixed-footprint worlds."""
    return np.array(
        [
            pt.footprint.size_m if pt.footprint.law == "box" and pt.footprint.size_m is not None else (0.0, 0.0, 0.0)
            for pt in declaration.ports
        ],
        dtype=np.float64,
    )


def _declaration_port_volumes_pL(declaration: ContinuumFieldDeclaration) -> np.ndarray:
    """[P] declared physical contact volumes V_{0,p} (pL)."""
    return np.array(
        [pt.footprint.contact_volume_pL(declaration.grid) for pt in declaration.ports],
        dtype=np.float64,
    )


def _has_port_volumes(p) -> bool:
    """Static trace-time predicate: True iff layout `p` carries physical-contact port fields."""
    return hasattr(p, "field_port_volume_pL")


def _port_volumes(p):
    return p.field_port_volume_pL if _has_port_volumes(p) else p.field_voxel_volume_pL


def _port_volume_ratios(p):
    return p.field_port_volume_ratio if _has_port_volumes(p) else None


def _port_box_sizes(p):
    return p.field_port_box_size_m if _has_port_volumes(p) else None


def _port_pos_bounds_m(p, *, xp):
    if not _has_port_volumes(p):
        return p.field_low_m[None, :], p.field_high_m[None, :]
    margin = xp.where(p.field_periodic_xyz[None, :], 0.0, 0.5 * p.field_port_box_size_m)
    return p.field_low_m[None, :] + margin, p.field_high_m[None, :] - margin


def _max_stencil_size(declaration: ContinuumFieldDeclaration) -> int:
    k_max = 1
    for pt in declaration.ports:
        if pt.footprint.law != "box":
            k_max = max(k_max, cg.FOOTPRINT_SIZES[cg.FOOTPRINT_NAMES[pt.footprint.law]])
    box_span = _declaration_box_span_xyz(declaration)
    if box_span is not None:
        k_max = max(k_max, math.prod(box_span))
    return k_max


def uses_overlapping_staging(spec_model) -> bool:
    """True iff spec_model declares continuum_field_exchange@1 with Law A* overlapping staging
    (`overlap_mode == 'volume_partitioned'`). Returns False on every non-field and Phase 1 world
    to preserve exact D148 static-absence."""
    for decl in getattr(spec_model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            return getattr(decl, "overlap_mode", OVERLAP_DISJOINT) == OVERLAP_PARTITIONED
    return False


def uses_buffered_staging(spec_model) -> bool:
    """True iff spec_model declares continuum_field_exchange@1 with an electrolyte block
    (Phase 2b buffered and/or charged exterior voxels). Returns False on every non-field,
    Phase 1, and Phase 2a neutral world to preserve exact D148 static-absence."""
    for decl in getattr(spec_model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            return getattr(decl, "electrolyte", None) is not None
    return False


def phase2c_variant_key(spec_model):
    """Return `(base_mode, face_flux_readout, has_finite_reservoir[, has_dilute_cap[, box_span]])`
    iff spec_model declares a Phase 2c opt-in feature (`grid.face_flux_readout != 'none'`, any
    `finite_reservoir` box boundary face, standalone `max_dilute_volume_fraction`, or a physical
    `'box'` contact footprint), else `None` so every non-field, Phase 1, Phase 2a, and Phase 2b
    world keeps exact D148 static-absence (0-diff jaxprs and 0 extra state/layout bytes)."""
    for decl in getattr(spec_model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            grid = getattr(decl, "grid", None)
            if grid is None:
                return None
            readout = getattr(grid, "face_flux_readout", FACE_FLUX_NONE)
            has_res = any(bc.kind == "finite_reservoir" for bc in grid.boundaries)
            has_dilute_cap = getattr(decl, "max_dilute_volume_fraction", None) is not None
            box_span = _declaration_box_span_xyz(decl)
            if readout == FACE_FLUX_NONE and not has_res and not has_dilute_cap and box_span is None:
                return None
            if getattr(decl, "electrolyte", None) is not None:
                base_mode = "buffered"
            elif getattr(decl, "overlap_mode", OVERLAP_DISJOINT) == OVERLAP_PARTITIONED:
                base_mode = "overlapping"
            else:
                base_mode = "disjoint"
            if box_span is not None:
                return (base_mode, readout, has_res, has_dilute_cap, box_span)
            if has_dilute_cap:
                return (base_mode, readout, has_res, True)
            return (base_mode, readout, has_res)
    return None


def increment_variant_key(spec_model):
    """Return `(base_mode, face_flux_readout, has_finite_reservoir[, has_dilute_cap[, box_span]])`
    iff spec_model declares `cells.operator.continuum_field_exchange@1` with
    `grid.storage_mode == 'increment'`, else `None` so every non-field and `storage_mode == 'total'`
    world (Phases 1/2a/2b/2c) keeps exact D148 static-absence (0-diff jaxprs and 0 extra
    state/layout bytes)."""
    for decl in getattr(spec_model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            grid = getattr(decl, "grid", None)
            if grid is None or getattr(grid, "storage_mode", STORAGE_TOTAL) != STORAGE_INCREMENT:
                return None
            readout = getattr(grid, "face_flux_readout", FACE_FLUX_NONE)
            has_res = any(bc.kind == "finite_reservoir" for bc in grid.boundaries)
            has_dilute_cap = getattr(decl, "max_dilute_volume_fraction", None) is not None
            box_span = _declaration_box_span_xyz(decl)
            if getattr(decl, "electrolyte", None) is not None:
                base_mode = "buffered"
            elif getattr(decl, "overlap_mode", OVERLAP_DISJOINT) == OVERLAP_PARTITIONED:
                base_mode = "overlapping"
            else:
                base_mode = "disjoint"
            if box_span is not None:
                return (base_mode, readout, has_res, has_dilute_cap, box_span)
            if has_dilute_cap:
                return (base_mode, readout, has_res, True)
            return (base_mode, readout, has_res)
    return None


MOVING_SLOT_DIVISION_LAW_ID = "cells.operator.moving_slot_division@1"


def uses_dormant_ports(spec_model) -> bool:
    """True iff spec_model declares cells.operator.moving_slot_division@1 alongside
    continuum_field_exchange@1 (FR-65/FR-73 Phase B1). Returns False on every non-dividing
    world to preserve exact D148 static absence (0-diff jaxprs)."""
    ops = getattr(spec_model, "operators", ())
    return any(getattr(d, "law", None) == MOVING_SLOT_DIVISION_LAW_ID for d in ops)


def _initial_port_active(spec, declaration: ContinuumFieldDeclaration):
    """Return boolean [P] initial active-port mask when moving_slot_division@1 is declared,
    else None (exact D148 static-absence path)."""
    if not uses_dormant_ports(spec.model):
        return None
    from cells.operators import moving_slot_division

    dormant_out = moving_slot_division.initial_dormant_outside_nodes(spec)
    return np.asarray([pt.outside_node not in dormant_out for pt in declaration.ports], dtype=bool)


def _port_cell_weight_matrix(spec, declaration: ContinuumFieldDeclaration) -> np.ndarray:
    """[P, cell_capacity] float64 mapping active cell volumes to continuum ports without
    double-counting a cell that attaches multiple continuum ports (matching cell_growth@1)."""
    n = spec.execution.capacity
    p_cnt = len(declaration.ports)
    port_by_out = {pt.outside_node: idx for idx, pt in enumerate(declaration.ports)}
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


def _has_dilute_cap(p) -> bool:
    """Static trace-time predicate: True iff layout `p` carries an active dilute-cap bound."""
    if not hasattr(p, "field_max_dilute_volume_fraction"):
        return False
    cap = p.field_max_dilute_volume_fraction
    return not (cap.ndim > 0 and cap.shape[0] == 0)


def _bind_dilute_cap_layout(
    layout: dict,
    spec,
    declaration: ContinuumFieldDeclaration,
    *,
    allow_empty: bool = False,
) -> None:
    """Populate dilute-volume-fraction layout arrays on `layout`."""
    if declaration.max_dilute_volume_fraction is not None:
        from cells.operators import cell_growth

        cap_decl = cell_growth.CellGrowthDeclaration(
            law=cell_growth.LAW_ID,
            cells=(),
            max_dilute_volume_fraction=declaration.max_dilute_volume_fraction,
        )
        cell_growth.check_dilute_volume_fraction_at_init(spec, cap_decl, declaration)
        layout["field_port_cell_weights"] = _port_cell_weight_matrix(spec, declaration)
        cap_val = float(declaration.max_dilute_volume_fraction)
        layout["field_max_dilute_volume_fraction"] = (
            np.asarray([cap_val], dtype=np.float64)
            if allow_empty
            else np.asarray(cap_val, dtype=np.float64)
        )
    elif allow_empty:
        layout["field_port_cell_weights"] = np.zeros(
            (0, spec.execution.capacity), dtype=np.float64
        )
        layout["field_max_dilute_volume_fraction"] = np.zeros((0,), dtype=np.float64)


def _dilute_volume_fraction_ok(state, idx, w, n_vox: int, p, *, active_port_mask=None, xp):
    """Fail-closed canonical compensated dilute-suspension voxel volume fraction check.

    Delegates to the shared cell_growth.dilute_volume_fraction_ok helper (sorted
    TwoSum/TwoProd with JAX optimization barriers) so host init, NumPy, and compiled
    CPU JAX agree across every port permutation and cap neighbor. Respects active cell
    and active port masks on dormant-port worlds and live cell volumes when
    `growth_volume_increment_pL` is present.
    """
    from cells.operators import cell_growth

    cap_arr = p.field_max_dilute_volume_fraction
    cap = cap_arr[0] if cap_arr.ndim > 0 else cap_arr
    has_div = "division_active_cell_mask" in type(state)._fields
    active_c = (state.division_active_cell_mask > 0) if has_div else p.active
    if "growth_volume_increment_pL" in type(state)._fields:
        volumes_c = p.volume + state.growth_volume_increment_pL
    else:
        volumes_c = p.volume
    return cell_growth.dilute_volume_fraction_ok(
        p.field_port_cell_weights,
        volumes_c,
        active_c,
        idx,
        w,
        n_vox,
        p.field_voxel_volume_pL,
        cap,
        active_port_mask=active_port_mask,
        xp=xp,
    )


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


def _resolve_grid_closure(spec, declaration: ContinuumFieldDeclaration):
    """Resolve and validate the Phase 2b rapid-binding closure on continuum ports.

    Returns ``None`` for an unbuffered charged continuum grid (Mode 0), or
    ``(is_general, lig_names, binder_names, closure_decl)`` when the continuum grid is governed by
    ``cells.kind.rapid_proton_buffer@1`` (v1 monoprotic or ``cells.binding.rapid_binding@1``).
    Fails closed with ``buffered_port_closure_mismatch`` on any mismatch between the grid's
    species, the declared closure, and the continuum ports.
    """
    from cells.kinds import proton_buffer
    from cells.registry import kind_registry

    registry = kind_registry.active()
    grid_species = {sp.identity.id for sp in declaration.species}
    port_nodes = [pt.outside_node for pt in declaration.ports]
    port_set = set(port_nodes)

    closure = None
    for raw_kind_id, decl in getattr(spec.model, "kinds", ()):
        q_id = kind_registry.qualified(raw_kind_id)
        kind = registry.lookup(raw_kind_id)
        if kind.stage_read is None or kind.stage_rows is None:
            continue
        if q_id == proton_buffer.KIND_ID:
            closure = decl
            continue
        for row in kind.stage_rows(decl):
            if isinstance(row, (tuple, list)) and len(row) >= 2:
                sp_id, node_id = row[0], row[1]
                if sp_id in grid_species or node_id in port_set:
                    raise refusal(
                        BUFFERED_PORT_CLOSURE_MISMATCH,
                        f"unsupported stage_read kind {q_id} holds ({sp_id!r}, {node_id!r}); "
                        f"Phase 2b admits only {proton_buffer.KIND_ID}",
                    )

    if closure is None:
        return None

    is_general = isinstance(closure, proton_buffer.GeneralDeclaration)
    by_node = {}
    held_all = set()
    if is_general:
        binds = {row: tuple(lig for lig, _ in rates) for row, rates in closure.k_on}
        for node, rows in closure.binders:
            b_sorted = tuple(sorted(rows))
            l_sorted = tuple(sorted({lig for row in b_sorted for lig in binds[row]}))
            by_node[node] = (l_sorted, b_sorted)
            held_all.update(l_sorted)
            held_all.update(b_sorted)
    else:
        for node, rows in closure.buffers:
            b_sorted = tuple(sorted(rows))
            by_node[node] = ((closure.proton,), b_sorted)
            held_all.add(closure.proton)
            held_all.update(b_sorted)

    grid_held = grid_species & held_all
    ports_in = [n for n in port_nodes if n in by_node]
    if not grid_held and not ports_in:
        return None

    missing_ports = [n for n in port_nodes if n not in by_node]
    if missing_ports:
        raise refusal(
            BUFFERED_PORT_CLOSURE_MISMATCH,
            f"continuum grid species {sorted(grid_held)} are held by {proton_buffer.KIND_ID}, "
            f"but continuum port(s) {missing_ports} are not declared in that closure",
        )

    first_ligs, first_binders = by_node[port_nodes[0]]
    for node in port_nodes[1:]:
        if by_node[node] != (first_ligs, first_binders):
            raise refusal(
                BUFFERED_PORT_CLOSURE_MISMATCH,
                f"continuum port {node!r} declares closure {by_node[node]}, which differs from "
                f"port {port_nodes[0]!r} closure {(first_ligs, first_binders)}",
            )

    expected_held = set(first_ligs) | set(first_binders)
    if grid_held != expected_held:
        missing_sp = sorted(expected_held - grid_held)
        extra_sp = sorted(grid_held - expected_held)
        raise refusal(
            BUFFERED_PORT_CLOSURE_MISMATCH,
            f"continuum grid held species {sorted(grid_held)} do not match continuum port "
            f"closure species {sorted(expected_held)} (missing={missing_sp}, extra={extra_sp})",
        )

    return is_general, first_ligs, first_binders, closure


def admits_buffered_grid_species(spec, declaration: ContinuumFieldDeclaration, species_id: str) -> bool:
    """Guarded admission for species_registry.check_two_form_rows / check_stage_read_rows when
    Phase 2b buffered continuum field exchange declares species held by
    cells.kind.rapid_proton_buffer@1."""
    if type(declaration) is not ContinuumFieldDeclaration or declaration.electrolyte is None:
        return False
    info = _resolve_grid_closure(spec, declaration)
    if info is None:
        return False
    _, lig_names, binder_names, _ = info
    return species_id in set(lig_names) or species_id in set(binder_names)


def _check_phase2b_diffusivity(spec, declaration: ContinuumFieldDeclaration, closure_info):
    """Refuse general multi-ligand / polyprotic cells.binding.rapid_binding@1 with unequal mobile
    binder diffusivities (`unsupported_buffered_diffusivity_phase2`); admit v1 monoprotic, general
    monoprotic b4, equal-D, and immobile-binder (D_B = 0) facilitated diffusion."""
    if closure_info is None:
        return
    is_general, lig_names, binder_names, closure = closure_info
    if not is_general:
        return
    from cells.kinds import proton_buffer

    sub_k_on = tuple((row, rates) for row, rates in closure.k_on if row in binder_names)
    sub_decl = proton_buffer.GeneralDeclaration(
        lig_names,
        tuple((pt.outside_node, binder_names) for pt in declaration.ports),
        sub_k_on,
        closure.proton if closure.proton in lig_names else None,
    )
    net = proton_buffer._general_network(spec, sub_decl)
    if net["path"] == "b4":
        return

    diff_map = {sp.identity.id: sp.diffusivity_m2_per_s for sp in declaration.species}
    buf_ids = (*lig_names, *binder_names)
    for dim, axis_name in enumerate(("x", "y", "z")):
        d_buf = [diff_map[sid][dim] for sid in buf_ids]
        d_bind = [diff_map[sid][dim] for sid in binder_names]
        all_equal = all(d == d_buf[0] for d in d_buf)
        all_immobile = all(d == 0.0 for d in d_bind)
        if not (all_equal or all_immobile):
            raise refusal(
                UNSUPPORTED_BUFFERED_DIFFUSIVITY,
                f"general cells.binding.rapid_binding@1 continuum on axis {axis_name} declares "
                f"unequal mobile diffusivities (buf={dict(zip(buf_ids, d_buf, strict=True))}); "
                "Phase 2b admits equal-D or immobile-binder (D_B = 0) general "
                "cells.binding.rapid_binding@1, or monoprotic facilitated diffusion",
            )


def _check_phase2b_definition(spec, declaration: ContinuumFieldDeclaration):
    """Phase 2b definition checks when ``declaration.electrolyte is not None``."""
    if any(bc.kind == "finite_reservoir" for bc in declaration.grid.boundaries):
        raise refusal(
            UNSUPPORTED_FINITE_RESERVOIR_BUFFERED,
            "finite_reservoir box boundary faces are refused on charged/buffered (electrolyte) "
            "continuum grids in Phase 2c; neutral Phase 1/2a continuum grids support finite_reservoir",
        )
    m = spec.model
    el = declaration.electrolyte
    bg_ion = el.counter_ion
    overlapping = declaration.overlap_mode == OVERLAP_PARTITIONED
    grid_species = {sp.identity.id for sp in declaration.species}
    port_nodes = {pt.outside_node for pt in declaration.ports}

    closure_info = _resolve_grid_closure(spec, declaration)
    _check_phase2b_diffusivity(spec, declaration, closure_info)

    # Check single charged continuum port per cell and multi-cell vs overlap_mode.
    cells_touching = set()
    cell_ports = {}
    for patch in m.membranes:
        if patch.outside not in port_nodes:
            continue
        cells_touching.add(patch.inside)
        cell_ports.setdefault(patch.inside, set()).add(patch.outside)

    for cell_id, nodes_set in sorted(cell_ports.items()):
        if len(nodes_set) > 1:
            raise refusal(
                MULTI_CHARGED_PORTS_SAME_CELL,
                f"cell {cell_id!r} attaches membrane patches to multiple charged/buffered "
                f"continuum ports {sorted(nodes_set)}; Phase 2b admits at most one charged/"
                "buffered continuum port per cell",
            )

    # Phase 2b uniform exterior electrostatic gauge (phi_o == 0 V across the continuum):
    # every charged/buffered continuum port must be a declared closure gauge reference with
    # boundary_potential_V == 0.0, and no cell component attached to a charged/buffered
    # continuum port may also attach to a reservoir bath or another grounded outside node.
    raw_gauge = getattr(m, "gauge_reference", None)
    if isinstance(raw_gauge, str):
        declared_gauges = {raw_gauge}
    elif isinstance(raw_gauge, tuple):
        declared_gauges = set(raw_gauge)
    else:
        declared_gauges = set()
    ungrounded_ports = sorted(port_nodes - declared_gauges)
    if ungrounded_ports:
        raise refusal(
            UNSUPPORTED_COMP,
            f"charged/buffered continuum ports {ungrounded_ports} must be declared as "
            "closure gauge references (phi_o == 0 V) to enforce the Phase 2b uniform "
            "exterior gauge; floating or reservoir-only clamping is refused",
        )
    outside_by_id = {ex.id: ex for ex in m.extracellular}
    for p_node in sorted(port_nodes):
        ex = outside_by_id.get(p_node)
        if ex is not None and float(getattr(ex, "boundary_potential_V", 0.0)) != 0.0:
            raise refusal(
                UNSUPPORTED_COMP,
                f"charged/buffered continuum port {p_node!r} has non-zero "
                f"boundary_potential_V={ex.boundary_potential_V}; Phase 2b requires uniform "
                "exterior gauge phi_o == 0 V",
            )
    reservoirs = {ex.id for ex in m.extracellular if getattr(ex, "reservoir", False)}
    grounded_outside = declared_gauges | reservoirs
    cell_adj = {c.id: set() for c in m.cells}
    for junc in getattr(m, "junctions", ()):
        cell_adj.setdefault(junc.sender, set()).add(junc.receiver)
        cell_adj.setdefault(junc.receiver, set()).add(junc.sender)
    cell_outside = {c.id: set() for c in m.cells}
    for patch in m.membranes:
        cell_outside.setdefault(patch.inside, set()).add(patch.outside)
    visited_cells = set()
    for start_cell in sorted(cells_touching):
        if start_cell in visited_cells:
            continue
        comp_cells = set()
        stack = [start_cell]
        while stack:
            cid = stack.pop()
            if cid in comp_cells:
                continue
            comp_cells.add(cid)
            stack.extend(cell_adj.get(cid, ()) - comp_cells)
        visited_cells.update(comp_cells)
        comp_outs = set()
        for cid in comp_cells:
            comp_outs.update(cell_outside.get(cid, ()))
        comp_ports = sorted(comp_outs & port_nodes)
        extra_grounded = sorted((comp_outs & grounded_outside) - set(comp_ports))
        if len(comp_ports) > 1 or extra_grounded:
            raise refusal(
                MULTI_CHARGED_PORTS_SAME_CELL if len(comp_ports) > 1 else UNSUPPORTED_COMP,
                f"cell component {sorted(comp_cells)} attaches charged/buffered continuum "
                f"ports {comp_ports} alongside other grounded/reservoir outside nodes "
                f"{extra_grounded}; Phase 2b requires each charged continuum port to be the "
                "sole grounded outside reference of its cell component",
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
            f"cells {sorted(cells_touching)} attach to continuum ports; declare "
            "overlap_mode='volume_partitioned' for multi-cell continuum exchange",
        )

    # Refuse extracellular faces touching continuum ports.
    for face in (*getattr(m, "faces", ()), *getattr(m, "forms_faces", ())):
        if face.sender in port_nodes or face.receiver in port_nodes:
            touching = face.sender if face.sender in port_nodes else face.receiver
            raise refusal(
                UNSUPPORTED_COMP,
                f"extracellular face {face.id!r} ({face.sender!r} -> {face.receiver!r}) touches "
                f"continuum port {touching!r}; extracellular faces on continuum ports are refused",
            )

    # Refuse cells.operator.local_species_reactions@1 outside routes sitting on continuum port nodes.
    for decl in getattr(m, "operators", ()):
        if getattr(decl, "law", None) == "cells.operator.local_species_reactions@1":
            for route in getattr(decl, "routes", ()):
                if getattr(route, "kind", None) == "outside" and route.node in port_nodes:
                    raise refusal(
                        UNSUPPORTED_COMP,
                        f"reaction route {route.reaction!r} on continuum port {route.node!r} "
                        "is refused",
                    )

    # Check every inner mover actually touching a continuum port node:
    # - counter_ion must never be moved on any continuum port;
    # - under volume_partitioned overlap, non-grid species cannot be moved on continuum ports
    #   (cytosolic-only fuel rows on cell_i are unaffected and admitted).
    m_inner, movers = species_registry.inner_movers(spec)
    ends = species_registry._entity_ends(m_inner)
    for species, entries in movers.items():
        for kind, law, entities in entries:
            for entity in entities:
                nodes = (
                    ends.get(entity, (entity,))
                    if kind in species_registry.INNER_MOVERS
                    else (entity,)
                )
                for node in nodes:
                    if node not in port_nodes:
                        continue
                    if species == bg_ion:
                        raise refusal(
                            INVALID_COUNTER_ION,
                            f"counter_ion {bg_ion!r} is moved on continuum port {node!r} by "
                            f"{kind} ({law}) on {entity!r}; counter_ion must be unmoved on "
                            "continuum ports",
                        )
                    if overlapping and species not in grid_species:
                        raise refusal(
                            PORT_NONGRID_MOVER,
                            f"species {species!r} moved on overlapping continuum port {node!r} "
                            f"by {kind} ({law}) on {entity!r} is not in continuum grid species",
                        )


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
    plus unqualified/non-deterministic GPU backend and RK4 solver."""
    x = spec.execution
    if x.backend != "cpu":
        from cells.execution.row_checks import (
            GPU_DETERMINISTIC_FLAG,
            has_gpu_deterministic_ops_flag,
        )

        if x.backend != "gpu" or not has_gpu_deterministic_ops_flag():
            raise refusal(
                UNSUPPORTED_COMP,
                f"backend {x.backend!r} without XLA_FLAGS={GPU_DETERMINISTIC_FLAG} is refused "
                "(CPU FP64 or deterministic GPU FP64 only)",
            )
    if x.solver == "rk4":
        raise refusal(
            UNSUPPORTED_COMP,
            "solver 'rk4' is refused (IMEX solvers only)",
        )
    attached = (
        (getattr(spec, "energy_check", None), "execution.energy_check (X2)"),
        (getattr(spec, "projective", None), "execution.projective"),
        (getattr(spec, "fine_windows", None), "execution.fine_windows"),
    )
    for value, what in attached:
        if value is not None:
            raise refusal(UNSUPPORTED_COMP, f"{what} is refused")


def _check_composition_partners(spec, declaration: ContinuumFieldDeclaration, model):
    from cells.operators import cell_growth, compartments

    growth_decl = None
    for entry in getattr(spec.model, "operators", ()):
        if getattr(entry, "law", None) == cell_growth.LAW_ID:
            growth_decl = entry
            break

    div_idx = None
    cfe_idx = None
    for idx_op, op in enumerate(model.operators):
        if op.LAW_ID == LAW_ID:
            cfe_idx = idx_op
            continue
        if op.LAW_ID == MOVING_SLOT_DIVISION_LAW_ID:
            div_idx = idx_op
            continue
        if op.LAW_ID == "cells.operator.liquid_routing@1":
            raise refusal(UNSUPPORTED_COMP, f"{op.LAW_ID} is refused beside {LAW_ID}")
        if op.CLOSES or op.RETIRES:
            raise refusal(
                UNSUPPORTED_COMP,
                f"slot closer/retirer {op.LAW_ID} is refused beside {LAW_ID}",
            )
        view_fields = set(op.VIEW_FIELDS)
        if ("extracellular_volume" in view_fields) or ("volume_increment_pL" in op.ENTITY_WRITES):
            raise refusal(
                UNSUPPORTED_COMP,
                f"volume-changing operator {op.LAW_ID} is refused beside {LAW_ID}",
            )
        if "volume" in view_fields and op.LAW_ID != cell_growth.LAW_ID:
            raise refusal(
                UNSUPPORTED_COMP,
                f"volume-changing operator {op.LAW_ID} is refused beside {LAW_ID}",
            )
    if div_idx is not None:
        if cfe_idx is not None and div_idx > cfe_idx:
            raise refusal(
                UNSUPPORTED_COMP,
                f"{MOVING_SLOT_DIVISION_LAW_ID} must be declared before {LAW_ID} so "
                "division awakening and exterior plate-charge split precede continuum restaging",
            )
        if (
            declaration.grid.storage_mode not in (STORAGE_TOTAL, STORAGE_INCREMENT)
            or declaration.grid.face_flux_readout != FACE_FLUX_NONE
            or any(bc.kind == "finite_reservoir" for bc in declaration.grid.boundaries)
        ):
            raise refusal(
                UNSUPPORTED_COMP,
                f"{MOVING_SLOT_DIVISION_LAW_ID} beside {LAW_ID} requires "
                "face_flux_readout='none' and no finite_reservoir boundary faces",
            )
    if growth_decl is not None:
        cell_growth.check_dilute_volume_fraction_at_init(spec, growth_decl, declaration)
    elif declaration.max_dilute_volume_fraction is not None:
        cap_decl = cell_growth.CellGrowthDeclaration(
            law=cell_growth.LAW_ID,
            cells=(),
            max_dilute_volume_fraction=declaration.max_dilute_volume_fraction,
        )
        cell_growth.check_dilute_volume_fraction_at_init(spec, cap_decl, declaration)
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

    if declaration.electrolyte is not None:
        _check_phase2b_definition(spec, declaration)
        species_registry.check_row_writers(spec, LAW_ID)
        return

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
    """Guarded Phase 1 / Phase 2a / Phase 2b predicate called by pump_composite.rotor_errors."""
    if type(declaration) is not ContinuumFieldDeclaration or declaration.law != LAW_ID:
        return False, f"requires a parsed {LAW_ID} declaration"
    try:
        refuse_attached(spec)
        m = spec.model
        if declaration.electrolyte is not None:
            _check_phase2b_definition(spec, declaration)
        else:
            held_stage = _stage_read_species(spec)
            valence = dict(zip(m.species_ids, m.valence, strict=True))
            for sp in declaration.species:
                if valence.get(sp.identity.id, 0) != 0:
                    return False, f"charged grid species {sp.identity.id!r} is refused without electrolyte"
                if sp.identity.id in held_stage:
                    return False, f"stage-read grid species {sp.identity.id!r} is refused without electrolyte"
            _check_port_membranes_and_multi_cell(spec, declaration)
        from cells.operators import OPERATORS, cell_growth

        growth_decl = None
        div_pos = None
        cfe_pos = None
        for idx_op, entry in enumerate(getattr(m, "operators", ())):
            law_id = getattr(entry, "law", None)
            if law_id == LAW_ID:
                cfe_pos = idx_op
                continue
            if law_id == MOVING_SLOT_DIVISION_LAW_ID:
                div_pos = idx_op
                continue
            if law_id == "cells.operator.liquid_routing@1":
                return False, f"incompatible operator {law_id} beside {LAW_ID} and rotors"
            op = OPERATORS.get(law_id)
            if op is None:
                continue
            view_fields = set(op.VIEW_FIELDS)
            if op.CLOSES or op.RETIRES or ("extracellular_volume" in view_fields) or (
                "volume_increment_pL" in op.ENTITY_WRITES
            ):
                return False, f"incompatible operator {op.LAW_ID} beside {LAW_ID} and rotors"
            if "volume" in view_fields:
                if op.LAW_ID == cell_growth.LAW_ID:
                    growth_decl = entry
                    continue
                return False, f"incompatible operator {op.LAW_ID} beside {LAW_ID} and rotors"
        if div_pos is not None:
            if cfe_pos is not None and div_pos > cfe_pos:
                return (
                    False,
                    f"{MOVING_SLOT_DIVISION_LAW_ID} must precede {LAW_ID} beside rotors",
                )
            if (
                declaration.grid.storage_mode not in (STORAGE_TOTAL, STORAGE_INCREMENT)
                or declaration.grid.face_flux_readout != FACE_FLUX_NONE
                or any(bc.kind == "finite_reservoir" for bc in declaration.grid.boundaries)
            ):
                return (
                    False,
                    f"{MOVING_SLOT_DIVISION_LAW_ID} beside {LAW_ID} requires "
                    "face_flux_readout='none' and no finite_reservoir boundary faces",
                )
        if growth_decl is not None:
            cell_growth.check_dilute_volume_fraction_at_init(spec, growth_decl, declaration)
        elif declaration.max_dilute_volume_fraction is not None:
            cap_decl = cell_growth.CellGrowthDeclaration(
                law=cell_growth.LAW_ID,
                cells=(),
                max_dilute_volume_fraction=declaration.max_dilute_volume_fraction,
            )
            cell_growth.check_dilute_volume_fraction_at_init(spec, cap_decl, declaration)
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
    initial_port_active=None,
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
    box_span = _declaration_box_span_xyz(declaration)
    if box_span is not None:
        box_sizes = _declaration_box_sizes_m(declaration)
        port_vols = _declaration_port_volumes_pL(declaration)
        port_ratios = (port_vols / v_vox).astype(np.float64)
    else:
        box_sizes = None
        port_vols = None
        port_ratios = None
    low_m = np.asarray(g.low_m, dtype=np.float64)
    high_m = np.asarray(g.high_m, dtype=np.float64)
    spacing_m = np.asarray(g.spacing_m, dtype=np.float64)
    pos0 = np.array([wps[0].position_m for wps in schedule.resolved], dtype=np.float64)
    idx0, w0 = cg.compute_stencils(
        pos0,
        low_m,
        spacing_m,
        g.shape,
        periodic_xyz,
        fp_kinds,
        fp_sigmas,
        k_st,
        box_sizes_m=box_sizes,
        box_span_xyz=box_span,
        xp=np,
    )
    if initial_port_active is not None:
        idx0 = np.where(initial_port_active[:, None], idx0, 0)
        w0 = np.where(initial_port_active[:, None], w0, 0.0)
    if not bool(np.all(np.isfinite(w0))):
        raise refusal(INVALID_GRID, "initial port footprint stencil produced non-finite weights")
    if check_initial_overlap and bool(cg.footprints_overlap(idx0, w0, xp=np)):
        raise refusal(
            OVERLAPPING_PORTS,
            "initial footprints of distinct ports overlap in Phase 1",
        )
    n_stage_in_0 = cg.sample_ports(n0_grid, idx0, w0, volume_ratios=port_ratios, xp=np)  # [S_g, P]
    c_sample_0 = n_stage_in_0 / (v_vox if port_vols is None else port_vols[None, :])
    if initial_port_active is not None:
        n_stage_in_0 = np.where(initial_port_active[None, :], n_stage_in_0, 0.0)
        c_sample_0 = np.where(initial_port_active[None, :], c_sample_0, 0.0)

    # Verify declared staging node initial amounts match initial grid sample (zero phantom initial jump)
    ext_ref = np.asarray(inner_layout.extracellular_amount_reference, dtype=np.float64)
    declared_stage_0 = ext_ref[np.ix_(species_rows, port_slots)]
    for s_i, sp in enumerate(declaration.species):
        for p_i, pt in enumerate(declaration.ports):
            if initial_port_active is not None and not bool(initial_port_active[p_i]):
                continue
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
        "field_restage_delta_comp_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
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
        "field_substep_elapsed_s": np.zeros(1, dtype=np.float64),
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
    if box_span is not None:
        layout["field_port_box_size_m"] = box_sizes
        layout["field_port_volume_pL"] = port_vols
        layout["field_port_volume_ratio"] = port_ratios
    return state, layout


def bind(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    initial_port_active=None,
):
    return _bind_base(
        spec,
        declaration,
        schedule,
        inner_layout,
        check_initial_overlap=True,
        initial_port_active=initial_port_active,
    )


def bind_overlapping(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    initial_port_active=None,
):
    """Law A* Phase 2a binding: skips O(P^2 K^2) overlap refusal, initializes sigma_p = 1.0 at
    row 0 (step 0 event applies sigma_p(0) and books the exact restage jump), and binds
    field_port_outside_mask for Door S scoped extracellular_volume."""
    state, layout = _bind_base(
        spec,
        declaration,
        schedule,
        inner_layout,
        check_initial_overlap=False,
        initial_port_active=initial_port_active,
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


def _scatter_row_port(values_p, s_total: int, o_cap: int, row_idx, port_slots, *, xp):
    """Place [P] values at unique (row_idx, port_slots[p]) slots of [S_total, O]."""
    if xp is np:
        out = np.zeros((s_total, o_cap), dtype=np.float64)
        out[int(row_idx), port_slots] = values_p
        return out
    out = xp.zeros((s_total, o_cap), dtype=xp.float64)
    return out.at[row_idx, port_slots].set(values_p)


def _gather_species_port(arr_s_o, species_rows, port_slots, *, xp):
    """Gather [S_g, P] slice from [S_total, O] array."""
    if xp is np:
        return arr_s_o[np.ix_(species_rows, port_slots)]
    return arr_s_o[species_rows[:, None], port_slots[None, :]]


def _field_tick_span_s(step_count, field_dt_s, *, xp):
    """Exact binary64 span fl((k + 1) * dt) - fl(k * dt) of field tick `k = step_count`.

    Optimization barriers under JAX prevent XLA FMA contraction so host and device compute
    identical binary64 tick spans independent of `k`.
    """
    t_start = step_count.astype(xp.float64) * field_dt_s
    t_end = (step_count + 1).astype(xp.float64) * field_dt_s
    if xp is not np:
        import jax

        t_start = jax.lax.optimization_barrier(t_start)
        t_end = jax.lax.optimization_barrier(t_end)
    return t_end - t_start


def _substep_clock_check(state, h, p, *, xp):
    """Validate sub-step duration `2 * h` against the current fixed field tick `[k*dt, (k+1)*dt]`."""
    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    tol = SUBSTEP_END_RTOL * p.field_dt_s
    dt_sub = 2.0 * h
    elapsed_next = elapsed + dt_sub
    step_ok = (
        (step_count >= 0)
        & xp.isfinite(h)
        & (h > 0.0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
        & (elapsed_next <= tick_span + tol)
    )
    at_tick_end = elapsed_next >= (tick_span - tol)
    return step_ok, elapsed_next, at_tick_end


def _evaluate_port_positions_m(step_count, control, p, *, xp):
    """Evaluate exact step time and piecewise-linear port positions at `step_count`.

    Under JAX (`xp is not np`), insert optimization barriers on `t_k` and
    `dt_rel` so XLA CPU LLVM cannot FMA-contract
    `step_count * field_dt_s - field_port_anchor_time_s` into
    `fma(step_count, field_dt_s, -anchor_time_s)` (which is nonzero by ~1e-18 s
    at non-dyadic step times, causing multi-ULP replay drift or shifting an
    exact box-wall anchor outside `[field_low_m, field_high_m]`).
    """
    t_k = step_count.astype(xp.float64) * p.field_dt_s
    if xp is not np:
        import jax

        t_k = jax.lax.optimization_barrier(t_k)
    dt_rel = t_k - control.field_port_anchor_time_s
    if xp is not np:
        dt_rel = jax.lax.optimization_barrier(dt_rel)
    pos_m = (
        control.field_port_anchor_position_m
        + dt_rel[:, None] * control.field_port_velocity_m_per_s
    )
    return t_k, pos_m


def apply_event(state, control, p, *, box_span_xyz=None, xp):
    """Start-of-step event: at interval start (step_count % K_exch == 0), sample raw grid
    N(t_m) at current port positions, re-stage finite staging nodes o_p via ENTITY_WRITES,
    book restage delta and free-energy shift, and latch all interval audit fields.
    """
    _, nz, ny, nx = state.field_amount_fmol.shape
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        pos_ok = xp.all(xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        pos_ok = xp.all(
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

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
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    disjoint_ok = ~cg.footprints_overlap(idx, w, xp=xp)

    n_in = cg.sample_ports(state.field_amount_fmol, idx, w, volume_ratios=rho, xp=xp)  # [S_g, P]
    c_sample = n_in / v_port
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
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(
            safe_prev, safe_in, v_port, p.temperature, xp=xp
        ),
        0.0,
    )
    restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
    inc_new_sp = inc_sp + dn
    staged_after = ref_sp + inc_new_sp
    staged_pos_ok = xp.all(xp.isfinite(staged_after) & (staged_after > 0.0))
    df_restage_p = species_sum(df_restage_sp, xp=xp)
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
    dn_act_hi, dn_act_lo = two_sum(inc_new_sp, -inc_sp, xp=xp)
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_act_hi, dn_act_lo),
        xp=xp,
    )

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=n_in,
        field_sampled_concentration_mM=c_sample,
        field_interval_sample_time_s=xp.full((p_cnt,), t_k, dtype=xp.float64),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
    )

    start_ok = disjoint_ok & sample_ok & prev_ok & restage_ok & staged_pos_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(state, idx, w, nx * ny * nz, p, xp=xp)
    valid = clock_ok & xp.where(elapsed == 0.0, pos_ok, True) & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _first_half(state, h, p, *, xp):
    step_ok, _, _ = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 0
    valid = step_ok & phase_ok
    nxt = state._replace(field_half_phase=xp.ones((1,), dtype=xp.int64))
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_mid(state, pending, elapsed_next, at_tick_end, valid, *, xp):
    nxt = state._replace(
        field_interval_uptake_fmol=pending,
        field_step_count=xp.where(at_tick_end, state.field_step_count + 1, state.field_step_count),
        field_substep_elapsed_s=xp.where(
            at_tick_end,
            xp.zeros_like(state.field_substep_elapsed_s),
            xp.reshape(xp.asarray(elapsed_next, dtype=xp.float64), (1,)),
        ),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_boundary(state, n_now, pending, base_valid, p, *, xp):
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    ds = pending  # n_stage_in - n_stage_out
    c_post = n_now / v_port

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, ok_exch = cg.unstage_ports(
        state.field_amount_fmol,
        state.field_anchored_voxels,
        state.field_anchored_weights,
        state.field_stage_in_amount_fmol,
        n_now,
        v_vox,
        p.temperature,
        volume_ratios=rho,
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half(state, h, p, *, xp):
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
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
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary(state, n_now, pending, base_valid, p, xp=np)
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary(args[0], args[1], args[2], args[3], p, xp=xp),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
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


def apply_event_overlapping(state, control, p, *, box_span_xyz=None, xp):
    """Law A* start-of-step event: at interval start (step_count % K_exch == 0), compute O(V + PK)
    overlap partitions sigma_p, sample partitioned stocks n_in = sigma_p * rho_p * sum_k w_{p,k} N_{v_{p,k}},
    re-stage o_p via ENTITY_WRITES (booking declared-V_0 restage free-energy shift), and latch
    field_stage_volume_scale = sigma_p so Door S exposes V_{o_p}^{eff} = sigma_p V_{0,p}."""
    _, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        pos_ok = xp.all(xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        pos_ok = xp.all(
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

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
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=xp)
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)

    n_in = cg.sample_ports_partitioned(
        state.field_amount_fmol, idx, w, safe_sigma, volume_ratios=rho, xp=xp
    )
    c_sample = n_in / (safe_sigma[None, :] * v_port)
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
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(
            safe_prev, safe_in, v_port, p.temperature, xp=xp
        ),
        0.0,
    )
    restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
    inc_new_sp = inc_sp + dn
    staged_after = ref_sp + inc_new_sp
    staged_pos_ok = xp.all(xp.isfinite(staged_after) & (staged_after > 0.0))
    df_restage_p = species_sum(df_restage_sp, xp=xp)
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
    dn_act_hi, dn_act_lo = two_sum(inc_new_sp, -inc_sp, xp=xp)
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_act_hi, dn_act_lo),
        xp=xp,
    )

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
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
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(state, idx, w, n_vox, p, xp=xp)
    valid = clock_ok & xp.where(elapsed == 0.0, pos_ok, True) & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_overlapping(state, n_now, pending, base_valid, p, *, xp):
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    sigma = state.field_stage_volume_scale
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    ds = pending  # n_stage_in - n_stage_out
    c_post = n_now / (safe_sigma[None, :] * v_port)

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
            volume_ratios=rho,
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        field_volume_gauge_energy_pJ=state.field_volume_gauge_energy_pJ + df_vol_gauge_p,
        field_last_interval_slot_debit_fmol=slot_debit,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_overlapping(state, h, p, *, xp):
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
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
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_overlapping(state, n_now, pending, base_valid, p, xp=np)
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_overlapping(args[0], args[1], args[2], args[3], p, xp=xp),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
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
        "field_restage_delta_comp_fmol",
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
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(state.field_step_count[0], p.field_dt_s, xp=xp)
    ok &= xp.isfinite(elapsed) & (elapsed >= 0.0) & (elapsed < tick_span)
    if _has_dilute_cap(p):
        ok &= _dilute_volume_fraction_ok(
            state, state.field_anchored_voxels, state.field_anchored_weights, n_vox, p, xp=xp
        )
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
    COMPENSATED_OUTSIDE = True
    ENTITY_WRITES = {
        "extracellular_amount_increment": (
            "field_restage_delta_fmol",
            "field_restage_delta_comp_fmol",
        ),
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
            bad = (~np.isfinite(steps_arr)) | (steps_arr <= 0.0) | (steps_arr > (1.0 + STEP_RTOL) * dt)
            off = np.flatnonzero(bad)
            if off.size:
                raise refusal(
                    "step_size_mismatch",
                    f"clock step {float(steps_arr[off[0]])!r} s must lie in "
                    f"(0, (1 + {STEP_RTOL:g}) * dt] for bound dt={dt!r} s",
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
        return s_g * nx * ny * nz + 5 * s_g + 4 * p_cnt + 8 * s_g * p_cnt + 2 * p_cnt * k_st + 3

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
        if _has_port_volumes(p):
            lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
            ok &= xp.all(xp.isfinite(pos0) & (pos0 >= lo_b) & (pos0 <= hi_b))
        else:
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
        out_hi = _scatter_species_port(
            -row.field_restage_delta_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        out_lo = _scatter_species_port(
            -row.field_restage_delta_comp_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        add_outside_pair(result, (out_hi, out_lo), xp=xp)
        add_total_term(result, out_hi, xp=xp)
        add_total_term(result, out_lo, xp=xp)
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
        net_hi, net_lo = pair_add(
            (row.field_restage_delta_fmol, row.field_restage_delta_comp_fmol),
            (-inc_sp, xp.zeros_like(inc_sp)),
            xp=xp,
        )
        du_hi, du_lo = two_sum(row.field_debited_fmol, row.field_interval_uptake_fmol, xp=xp)
        sync_hi, sync_lo = pair_add((du_hi, du_lo), (-net_hi, -net_lo), xp=xp)
        debit_sync = sync_hi + sync_lo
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
            xp.abs(row.field_restage_delta_fmol) + xp.abs(row.field_restage_delta_comp_fmol),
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
            + xp.abs(row.field_restage_delta_comp_fmol)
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
        eff_vol = state.field_stage_volume_scale * _port_volumes(p)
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
        out_hi = _scatter_species_port(
            -row.field_restage_delta_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        out_lo = _scatter_species_port(
            -row.field_restage_delta_comp_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        )
        add_outside_pair(result, (out_hi, out_lo), xp=xp)
        add_total_term(result, out_hi, xp=xp)
        add_total_term(result, out_lo, xp=xp)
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


# ------------------------------------------------------------------ Phase 2b buffered & charged continuum


def _closure_params_from_layout(p) -> cg.BufferedClosureParams:
    """Reconstruct static + bound BufferedClosureParams from layout `p` (static Mode 0/1/2 dispatch)."""
    is_general = "binding_rows" in type(p)._fields
    return cg.BufferedClosureParams(
        is_general=is_general,
        is_b4=p.field_buf_is_b4,
        lig_idx=p.field_buf_ligand_grid_idx,
        bind_idx=p.field_buf_binder_grid_idx,
        unheld_idx=p.field_unheld_grid_idx,
        k_mM=p.field_buf_k_mM,
        k_on=p.field_buf_k_on,
        mu_base_prime=p.field_buf_mu_base_prime,
        counts=p.field_buf_counts,
        present=p.field_buf_present,
        log_beta=p.field_buf_log_beta,
        comp_l=p.field_buf_comp_l,
        comp_b=p.field_buf_comp_b,
        margin_vertices=p.field_buf_margin_vertices,
        step_matrix=p.field_buf_step_matrix,
        step_from=p.field_buf_step_from,
        step_ligand=p.field_buf_step_ligand,
        step_kon=p.field_buf_step_kon,
        conservation=p.field_buf_conservation,
    )


def bind_buffered(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    initial_port_active=None,
):
    """Phase 2b binding for buffered and/or charged exterior voxels."""
    from cells.kinds import proton_buffer
    from cells.laws.reactions import rapid_binding as rb

    if declaration.electrolyte is None:
        raise refusal(MISSING_ELECTROLYTE, "Phase 2b buffered binding requires an electrolyte block")

    closure_info = _resolve_grid_closure(spec, declaration)
    _check_phase2b_diffusivity(spec, declaration, closure_info)

    state, layout = _bind_base(
        spec,
        declaration,
        schedule,
        inner_layout,
        check_initial_overlap=(declaration.overlap_mode == OVERLAP_DISJOINT),
        initial_port_active=initial_port_active,
    )
    g = declaration.grid
    nx, ny, nz = g.shape
    n_vox = nx * ny * nz
    s_g = len(declaration.species)
    p_cnt = len(declaration.ports)
    k_st = _max_stencil_size(declaration)
    v_vox = g.voxel_volume_pL

    state["field_stage_volume_scale"] = np.ones(p_cnt, dtype=np.float64)
    state["field_volume_gauge_energy_pJ"] = np.zeros(p_cnt, dtype=np.float64)
    state["field_last_interval_slot_debit_fmol"] = np.zeros((s_g, p_cnt, k_st), dtype=np.float64)
    port_mask = np.zeros(spec.execution.extracellular_capacity, dtype=bool)
    port_mask[layout["field_port_outside_slots"]] = True
    layout["field_port_outside_mask"] = port_mask
    layout["field_enforce_disjoint"] = np.asarray(
        declaration.overlap_mode == OVERLAP_DISJOINT, dtype=bool
    )

    m = spec.model
    el = declaration.electrolyte
    species_ids = list(m.species_ids)
    valence_all = np.asarray(m.valence, dtype=np.float64)
    species_valence = np.asarray(
        [valence_all[species_ids.index(sp.identity.id)] for sp in declaration.species],
        dtype=np.float64,
    )
    bg_row = species_ids.index(el.counter_ion)
    bg_valence = float(valence_all[bg_row])
    ext_ref = np.asarray(inner_layout.extracellular_amount_reference, dtype=np.float64)
    bg_init = ext_ref[bg_row, layout["field_port_outside_slots"]]
    if not (np.all(np.isfinite(bg_init)) and np.all(bg_init > 0.0)):
        raise refusal(
            INVALID_COUNTER_ION,
            f"counter_ion {el.counter_ion!r} initial amount on continuum ports must be strictly "
            "positive and finite",
        )

    state["field_counter_ion_restage_delta_fmol"] = np.zeros(p_cnt, dtype=np.float64)
    state["field_counter_ion_restage_delta_comp_fmol"] = np.zeros(p_cnt, dtype=np.float64)
    state["field_max_lj_potential_V"] = np.zeros(1, dtype=np.float64)

    layout["field_species_valence"] = species_valence
    layout["field_counter_ion_row"] = np.asarray(bg_row, dtype=np.int64)
    layout["field_counter_ion_valence"] = np.asarray(bg_valence, dtype=np.float64)
    layout["field_background_ionic_strength_mM"] = np.asarray(
        el.background_ionic_strength_mM, dtype=np.float64
    )
    layout["field_max_liquid_junction_V"] = np.asarray(el.max_liquid_junction_V, dtype=np.float64)

    grid_ids = [sp.identity.id for sp in declaration.species]
    if closure_info is None:
        layout["field_buf_ligand_grid_idx"] = np.zeros((0,), dtype=np.int64)
        layout["field_buf_binder_grid_idx"] = np.zeros((0,), dtype=np.int64)
        layout["field_unheld_grid_idx"] = np.arange(s_g, dtype=np.int64)
        layout["field_initial_free_u"] = np.zeros((0, n_vox), dtype=np.float64)
        layout["field_bc_free_u"] = np.zeros((0, 3, 2), dtype=np.float64)
        layout["field_bc_forms_mM"] = np.zeros((0, 2, 3, 2), dtype=np.float64)
        layout["field_buf_k_mM"] = np.zeros((0,), dtype=np.float64)
        layout["field_buf_k_on"] = np.zeros((0,), dtype=np.float64)
        layout["field_buf_mu_base_prime"] = np.zeros((0,), dtype=np.float64)
        layout["field_buf_equal_d_xyz"] = np.ones((3,), dtype=bool)
        layout["field_buf_immobile_binders_xyz"] = np.ones((3,), dtype=bool)
        layout["field_buf_is_b4"] = np.asarray(False, dtype=bool)
        layout["field_buf_counts"] = np.zeros((0, 2, 0), dtype=np.float64)
        layout["field_buf_present"] = np.zeros((0, 2), dtype=bool)
        layout["field_buf_log_beta"] = np.zeros((0, 2), dtype=np.float64)
        layout["field_buf_comp_l"] = np.zeros((0, 0), dtype=np.float64)
        layout["field_buf_comp_b"] = np.zeros((0, 0), dtype=np.float64)
        layout["field_buf_margin_vertices"] = np.zeros((0, 0), dtype=np.float64)
        layout["field_buf_step_matrix"] = np.zeros((0, 0), dtype=np.float64)
        layout["field_buf_step_from"] = np.zeros((0,), dtype=np.int64)
        layout["field_buf_step_ligand"] = np.zeros((0,), dtype=np.int64)
        layout["field_buf_step_kon"] = np.zeros((0,), dtype=np.float64)
        layout["field_buf_conservation"] = np.zeros((0, 0), dtype=np.float64)
        return state, layout

    is_general, lig_names, binder_names, closure = closure_info
    lig_idx = np.asarray([grid_ids.index(s) for s in lig_names], dtype=np.int64)
    bind_idx = np.asarray([grid_ids.index(s) for s in binder_names], dtype=np.int64)
    held_set = set(lig_names) | set(binder_names)
    unheld_idx = np.asarray([i for i, s in enumerate(grid_ids) if s not in held_set], dtype=np.int64)
    l_g = len(lig_names)
    b_g = len(binder_names)

    if not is_general:
        k_mM = np.asarray(
            [species_registry.dissociation_constant_mM(spec, r, closure.proton) for r in binder_names],
            dtype=np.float64,
        )
        k_on_map = dict(closure.k_on)
        k_on = np.asarray([k_on_map[r] for r in binder_names], dtype=np.float64)
        _, c0_mM = species_registry.standard_potential(spec, closure.proton)
        mu_base_prime = np.asarray(
            [species_registry.standard_potential(spec, r)[0] - math.log(c0_mM) for r in binder_names],
            dtype=np.float64,
        )
        is_b4 = True
        f_g = 2
        counts = np.zeros((b_g, 2, 1), dtype=np.float64)
        present = np.ones((b_g, 2), dtype=bool)
        log_beta = np.zeros((b_g, 2), dtype=np.float64)
        comp_l = np.ones((1, 1), dtype=np.float64)
        comp_b = np.ones((1, b_g), dtype=np.float64)
        margin_vertices = np.zeros((0, 1), dtype=np.float64)
        step_matrix = np.zeros((0, 0), dtype=np.float64)
        step_from = np.zeros((0,), dtype=np.int64)
        step_ligand = np.zeros((0,), dtype=np.int64)
        step_kon = np.zeros((0,), dtype=np.float64)
        conservation = np.zeros((1 + b_g, 0), dtype=np.float64)
    else:
        sub_k_on = tuple((row, rates) for row, rates in closure.k_on if row in binder_names)
        sub_decl = proton_buffer.GeneralDeclaration(
            lig_names,
            tuple((pt.outside_node, binder_names) for pt in declaration.ports),
            sub_k_on,
            closure.proton if closure.proton in lig_names else None,
        )
        net = proton_buffer._general_network(spec, sub_decl)
        is_b4 = net["path"] == "b4"
        k_mM = (
            np.exp(-net["log_beta"][:, 1]).astype(np.float64)
            if is_b4
            else np.ones((b_g,), dtype=np.float64)
        )
        k_on = np.ones((b_g,), dtype=np.float64)
        mu_base_prime = np.zeros((b_g,), dtype=np.float64)
        counts = np.asarray(net["counts"], dtype=np.float64)
        present = np.asarray(net["present"], dtype=bool)
        log_beta = np.asarray(net["log_beta"], dtype=np.float64)
        f_g = present.shape[1]
        member_1 = np.ones((b_g, 1), dtype=bool)
        _, comp_l_1, comp_b_1 = rb.connected_sets(member_1, counts)
        comp_l = np.asarray(comp_l_1[:, :, 0], dtype=np.float64)
        comp_b = np.asarray(comp_b_1[:, :, 0], dtype=np.float64)
        margin_vertices = np.asarray(net["margin_vertices"], dtype=np.float64)
        step_matrix = np.asarray(net["step_matrix"], dtype=np.float64)
        step_from = np.asarray(net["step_from"], dtype=np.int64)
        step_ligand = np.asarray(net["step_ligand"], dtype=np.int64)
        step_kon = np.asarray(net["step_kon"], dtype=np.float64)
        conservation = np.asarray(net["conservation"], dtype=np.float64)

    diffs_xyz = np.array([sp.diffusivity_m2_per_s for sp in declaration.species], dtype=np.float64)
    buf_idx = np.concatenate((lig_idx, bind_idx), axis=0)
    equal_d_xyz = np.ones((3,), dtype=bool)
    immobile_binders_xyz = np.ones((3,), dtype=bool)
    for dim in range(3):
        r_buf = layout["field_r_xyz"][buf_idx, dim]
        if np.all(r_buf == 0.0):
            equal_d_xyz[dim] = True
            immobile_binders_xyz[dim] = True
        else:
            d_buf = diffs_xyz[buf_idx, dim]
            d_bind = diffs_xyz[bind_idx, dim]
            equal_d_xyz[dim] = bool(np.all(d_buf == d_buf[0]))
            immobile_binders_xyz[dim] = bool(np.all(d_bind == 0.0))

    bp = cg.BufferedClosureParams(
        is_general=is_general,
        is_b4=np.asarray(is_b4, dtype=bool),
        lig_idx=lig_idx,
        bind_idx=bind_idx,
        unheld_idx=unheld_idx,
        k_mM=k_mM,
        k_on=k_on,
        mu_base_prime=mu_base_prime,
        counts=counts,
        present=present,
        log_beta=log_beta,
        comp_l=comp_l,
        comp_b=comp_b,
        margin_vertices=margin_vertices,
        step_matrix=step_matrix,
        step_from=step_from,
        step_ligand=step_ligand,
        step_kon=step_kon,
        conservation=conservation,
    )

    n0_flat = state["field_amount_fmol"].reshape((s_g, n_vox))
    u0_flat, _, _, ok_vox0 = cg.solve_buffered_equilibrium(
        n0_flat[lig_idx] / v_vox, n0_flat[bind_idx] / v_vox, bp, xp=np
    )
    if not bool(np.all(ok_vox0)):
        raise refusal(
            BUFFERED_VOXEL_CLOSURE,
            "initial continuum voxel grid fails rapid-binding equilibrium / joint-margin t* > 0",
        )

    bc_kind = layout["field_bc_kind"]
    bc_dir_mM = layout["field_bc_dirichlet_mM"]
    bc_free_u = np.zeros((l_g, 3, 2), dtype=np.float64)
    bc_forms_mM = np.ones((b_g, f_g, 3, 2), dtype=np.float64)
    for dim in range(3):
        for end in range(2):
            if int(bc_kind[dim, end]) == cg.BC_DIRICHLET:
                u_bc, _, forms_bc, ok_bc = cg.solve_buffered_equilibrium(
                    bc_dir_mM[lig_idx, dim, end : end + 1],
                    bc_dir_mM[bind_idx, dim, end : end + 1],
                    bp,
                    xp=np,
                )
                if not (
                    bool(np.all(ok_bc))
                    and bool(np.all(np.isfinite(forms_bc)))
                    and bool(np.all(forms_bc[:, 0, 0] > 0.0))
                ):
                    raise refusal(
                        BUFFERED_VOXEL_CLOSURE,
                        f"dirichlet boundary ({FACE_KEYS[2 * dim + end]}) fails rapid-binding "
                        "equilibrium / joint-margin t* > 0",
                    )
                bc_free_u[:, dim, end] = u_bc[:, 0]
                bc_forms_mM[:, :, dim, end] = forms_bc[:, :, 0]

    # Report equilibrium free concentrations on ligand and binder rows at t = 0
    v_port_0 = (
        layout["field_port_volume_pL"][None, :] if "field_port_volume_pL" in layout else v_vox
    )
    c_sample_tot_0 = state["field_stage_in_amount_fmol"] / v_port_0
    if initial_port_active is not None:
        c_vox0 = n0_flat[:, :1] / v_vox
        c_eval_0 = np.where(initial_port_active[None, :], c_sample_tot_0, c_vox0)
    else:
        c_eval_0 = c_sample_tot_0
    _, x_s0, forms_s0, ok_s0 = cg.solve_buffered_equilibrium(
        c_eval_0[lig_idx], c_eval_0[bind_idx], bp, xp=np
    )
    c_sample_free_0 = c_eval_0.copy()
    c_sample_free_0[lig_idx] = x_s0
    c_sample_free_0[bind_idx] = forms_s0[:, 0, :]
    if initial_port_active is not None:
        ok_ports = bool(np.all(np.where(initial_port_active, ok_s0, True)))
        pos_ports = bool(
            np.all(
                np.where(
                    initial_port_active[None, :],
                    np.isfinite(c_sample_free_0) & (c_sample_free_0 > 0.0),
                    True,
                )
            )
        )
        if not (ok_ports and pos_ports):
            raise refusal(
                BUFFERED_VOXEL_CLOSURE,
                "initial sampled continuum port composition fails rapid-binding equilibrium",
            )
        c_sample_free_0 = np.where(initial_port_active[None, :], c_sample_free_0, 0.0)
    else:
        if not (
            bool(np.all(ok_s0))
            and bool(np.all(np.isfinite(c_sample_free_0)))
            and bool(np.all(c_sample_free_0 > 0.0))
        ):
            raise refusal(
                BUFFERED_VOXEL_CLOSURE,
                "initial sampled continuum port composition fails rapid-binding equilibrium",
            )
    state["field_sampled_concentration_mM"] = c_sample_free_0
    state["field_post_exchange_concentration_mM"] = c_sample_free_0.copy()

    layout["field_buf_ligand_grid_idx"] = lig_idx
    layout["field_buf_binder_grid_idx"] = bind_idx
    layout["field_unheld_grid_idx"] = unheld_idx
    layout["field_initial_free_u"] = u0_flat.astype(np.float64)
    layout["field_bc_free_u"] = bc_free_u
    layout["field_bc_forms_mM"] = bc_forms_mM
    layout["field_buf_k_mM"] = k_mM
    layout["field_buf_k_on"] = k_on
    layout["field_buf_mu_base_prime"] = mu_base_prime
    layout["field_buf_equal_d_xyz"] = equal_d_xyz
    layout["field_buf_immobile_binders_xyz"] = immobile_binders_xyz
    layout["field_buf_is_b4"] = np.asarray(is_b4, dtype=bool)
    layout["field_buf_counts"] = counts
    layout["field_buf_present"] = present
    layout["field_buf_log_beta"] = log_beta
    layout["field_buf_comp_l"] = comp_l
    layout["field_buf_comp_b"] = comp_b
    layout["field_buf_margin_vertices"] = margin_vertices
    layout["field_buf_step_matrix"] = step_matrix
    layout["field_buf_step_from"] = step_from
    layout["field_buf_step_ligand"] = step_ligand
    layout["field_buf_step_kon"] = step_kon
    layout["field_buf_conservation"] = conservation
    return state, layout


def _disjoint_ok_if_enforced(enforce_disjoint, idx, w, *, xp):
    """Check port disjointness only when `enforce_disjoint` is True, skipping the check
    completely when overlap is permitted (`overlap_mode == 'volume_partitioned'`)."""
    if idx.shape[0] <= 1:
        return xp.asarray(True, dtype=bool)
    if xp is np:
        if not bool(enforce_disjoint):
            return np.asarray(True, dtype=bool)
        return ~cg.footprints_overlap(idx, w, xp=np)
    if isinstance(enforce_disjoint, (bool, np.bool_)):
        if not bool(enforce_disjoint):
            return xp.asarray(True, dtype=bool)
        return ~cg.footprints_overlap(idx, w, xp=xp)
    import jax

    return jax.lax.cond(
        enforce_disjoint,
        lambda args: ~cg.footprints_overlap(args[0], args[1], xp=xp),
        lambda _: xp.asarray(True, dtype=bool),
        (idx, w),
    )


def apply_event_buffered(state, control, p, *, box_span_xyz=None, xp):
    """Phase 2b start-of-step event: sample partitioned stocks, perform electroneutral bulk
    re-staging via declared unmoved monovalent counter_ion (0.0 C charge shift), book exact
    declared-V_0 restage free energy (ideal + speciation + v1 base standard part + counter-ion),
    and report equilibrium free concentrations on field_sampled_concentration_mM."""
    bp = _closure_params_from_layout(p)
    b_g = bp.bind_idx.shape[0]
    _, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        pos_ok = xp.all(xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        pos_ok = xp.all(
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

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
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    disjoint_ok = _disjoint_ok_if_enforced(p.field_enforce_disjoint, idx, w, xp=xp)
    sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=xp)
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)

    n_in = cg.sample_ports_partitioned(
        state.field_amount_fmol, idx, w, safe_sigma, volume_ratios=rho, xp=xp
    )
    c_tot_in = n_in / (safe_sigma[None, :] * v_port)
    sample_ok = xp.all(xp.isfinite(n_in) & (n_in > 0.0)) & xp.all(
        xp.isfinite(c_tot_in) & (c_tot_in > 0.0)
    )
    safe_in = xp.where(xp.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    safe_c_tot_in = safe_in / (safe_sigma[None, :] * v_port)

    if b_g > 0:
        _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
            cg._gather_rows(safe_c_tot_in, bp.lig_idx, xp=xp),
            cg._gather_rows(safe_c_tot_in, bp.bind_idx, xp=xp),
            bp,
            xp=xp,
        )
        c_sample = cg._place_rows(safe_c_tot_in, bp.lig_idx, x_in_free, xp=xp)
        c_sample = cg._place_rows(c_sample, bp.bind_idx, forms_in_free[:, 0, :], xp=xp)
        sample_ok = sample_ok & xp.all(ok_samp_eq) & xp.all(xp.isfinite(c_sample) & (c_sample > 0.0))
    else:
        c_sample = safe_c_tot_in

    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_prev = ref_sp + inc_sp
    prev_ok = xp.all(xp.isfinite(n_prev) & (n_prev > 0.0))
    safe_prev = xp.where(xp.isfinite(n_prev) & (n_prev > 0.0), n_prev, 1.0)

    dn = safe_in - safe_prev
    restage_nonzero = dn != 0.0
    inc_new_sp = inc_sp + dn
    dn_act_hi, dn_act_lo = two_sum(inc_new_sp, -inc_sp, xp=xp)
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_act_hi, dn_act_lo),
        xp=xp,
    )

    # Electroneutral bulk counter-ion restaging (0.0 C net charge shift)
    z_dn_p = species_sum(p.field_species_valence[:, None] * dn_act_hi, xp=xp) + species_sum(
        p.field_species_valence[:, None] * dn_act_lo, xp=xp
    )
    dn_bg = xp.where(z_dn_p != 0.0, -z_dn_p / p.field_counter_ion_valence, 0.0)
    ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
    inc_bg = state.extracellular_amount_increment[
        p.field_counter_ion_row, p.field_port_outside_slots
    ]
    inc_bg_new = inc_bg + dn_bg
    n_bg_prev = ref_bg + inc_bg
    n_bg_after = ref_bg + inc_bg_new
    dn_bg_hi, dn_bg_lo = two_sum(inc_bg_new, -inc_bg, xp=xp)
    restage_bg_hi, restage_bg_lo = pair_add(
        (
            state.field_counter_ion_restage_delta_fmol,
            state.field_counter_ion_restage_delta_comp_fmol,
        ),
        (dn_bg_hi, dn_bg_lo),
        xp=xp,
    )
    bg_ok = (
        xp.all(xp.isfinite(n_bg_prev) & (n_bg_prev > 0.0))
        & xp.all(xp.isfinite(dn_bg))
        & xp.all(xp.isfinite(n_bg_after) & (n_bg_after > 0.0))
    )
    safe_bg_prev = xp.where(xp.isfinite(n_bg_prev) & (n_bg_prev > 0.0), n_bg_prev, 1.0)
    safe_bg_after = xp.where(xp.isfinite(n_bg_after) & (n_bg_after > 0.0), n_bg_after, 1.0)

    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    bg_nz = dn_bg != 0.0
    df_restage_bg = xp.where(
        bg_nz,
        cg.ideal_dF_endpoints_pJ(safe_bg_prev, safe_bg_after, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_bg = xp.where(
        bg_nz,
        cg.ideal_dF_endpoints_magnitude_pJ(safe_bg_prev, safe_bg_after, v_port, p.temperature, xp=xp),
        0.0,
    )

    if b_g > 0:
        buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
        buf_changed = xp.any(cg._gather_rows(dn, buf_idx, xp=xp) != 0.0, axis=0)
        n_l_prev = cg._gather_rows(safe_prev, bp.lig_idx, xp=xp)
        n_l_in = cg._gather_rows(safe_in, bp.lig_idx, xp=xp)
        n_b_prev = cg._gather_rows(safe_prev, bp.bind_idx, xp=xp)
        n_b_in = cg._gather_rows(safe_in, bp.bind_idx, xp=xp)
        u_p0, _, _, ok_p0 = cg.solve_buffered_equilibrium(
            n_l_prev / v_port, n_b_prev / v_port, bp, xp=xp
        )
        u_i0, _, _, ok_i0 = cg.solve_buffered_equilibrium(
            n_l_in / v_port, n_b_in / v_port, bp, xp=xp
        )
        d_sc_p, ok_sc_r = cg.buffered_speciation_change_pJ(
            u_p0, u_i0, n_l_prev, n_l_in, n_b_prev, n_b_in, v_port, p.temperature, bp, xp=xp
        )
        dn_b = n_b_in - n_b_prev
        df_v1_base_p = (1e-3 * R * p.temperature) * species_sum(
            dn_b * bp.mu_base_prime[:, None], xp=xp
        )
        df_sc_tot_p = xp.where(buf_changed, d_sc_p + df_v1_base_p, 0.0)
        mag_sc_tot_p = xp.where(buf_changed, xp.abs(d_sc_p) + xp.abs(df_v1_base_p), 0.0)
        buf_restage_ok = xp.all(
            xp.where(buf_changed, ok_p0 & ok_i0 & ok_sc_r & xp.isfinite(df_sc_tot_p), True)
        )
    else:
        df_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
        mag_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
        buf_restage_ok = xp.asarray(True)

    restage_ok = (
        xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
        & xp.all(xp.isfinite(df_restage_bg) & xp.isfinite(mag_restage_bg))
        & buf_restage_ok
    )
    staged_after = ref_sp + inc_new_sp
    staged_pos_ok = xp.all(xp.isfinite(staged_after) & (staged_after > 0.0))

    df_restage_p = species_sum(df_restage_sp, xp=xp) + df_restage_bg + df_sc_tot_p
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
    extra_mag = entity_sum(mag_restage_bg + mag_sc_tot_p, axis=None, xp=xp)
    if xp is np:
        mag_restage_s = mag_restage_s.copy()
        mag_restage_s[0] = mag_restage_s[0] + extra_mag
    else:
        mag_restage_s = mag_restage_s.at[0].add(extra_mag)

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    ) + _scatter_row_port(
        dn_bg, s_total, o_cap, p.field_counter_ion_row, p.field_port_outside_slots, xp=xp
    )

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_counter_ion_restage_delta_fmol=restage_bg_hi,
        field_counter_ion_restage_delta_comp_fmol=restage_bg_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=safe_in,
        field_sampled_concentration_mM=c_sample,
        field_interval_sample_time_s=xp.full((p_cnt,), t_k, dtype=xp.float64),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
        field_stage_volume_scale=safe_sigma,
    )

    start_ok = disjoint_ok & sigma_ok & sample_ok & prev_ok & bg_ok & restage_ok & staged_pos_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(state, idx, w, n_vox, p, xp=xp)
    valid = clock_ok & xp.where(elapsed == 0.0, pos_ok, True) & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_buffered(state, n_now, pending, base_valid, p, *, xp):
    bp = _closure_params_from_layout(p)
    b_g = bp.bind_idx.shape[0]
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    sigma = state.field_stage_volume_scale
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    ds = pending
    safe_now = xp.where(xp.isfinite(n_now) & (n_now > 0.0), n_now, 1.0)
    c_tot_post = safe_now / (safe_sigma[None, :] * v_port)

    if b_g > 0:
        _, x_post, forms_post, ok_post_eq = cg.solve_buffered_equilibrium(
            cg._gather_rows(c_tot_post, bp.lig_idx, xp=xp),
            cg._gather_rows(c_tot_post, bp.bind_idx, xp=xp),
            bp,
            xp=xp,
        )
        c_post = cg._place_rows(c_tot_post, bp.lig_idx, x_post, xp=xp)
        c_post = cg._place_rows(c_post, bp.bind_idx, forms_post[:, 0, :], xp=xp)
        c_post_ok = xp.all(ok_post_eq) & xp.all(xp.isfinite(c_post) & (c_post > 0.0))
    else:
        c_post = c_tot_post
        c_post_ok = xp.all(xp.isfinite(c_post) & (c_post > 0.0))

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
        cg.unstage_ports_buffered(
            state.field_amount_fmol,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            safe_sigma,
            state.field_stage_in_amount_fmol,
            safe_now,
            v_vox,
            p.temperature,
            bp,
            volume_ratios=rho,
            xp=xp,
        )
    )
    grid_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = (
        cg.adi_cn_3d_step_buffered(grid_exch, p, p.temperature, bp, xp=xp)
    )

    dt_exch = p.field_dt_s * p.field_exchange_interval_steps.astype(xp.float64)
    _, ok_lag_exch = cg.buffered_voxel_lag_check(
        grid_exch, (grid_exch - state.field_amount_fmol) / dt_exch, v_vox, bp, xp=xp
    )
    _, ok_lag_next = cg.buffered_voxel_lag_check(
        grid_next,
        (grid_next - grid_exch) / dt_exch,
        v_vox,
        bp,
        extra_rate_amounts_per_s=(grid_next - state.field_amount_fmol) / dt_exch,
        xp=xp,
    )

    lj_v = cg.liquid_junction_potential_V(
        grid_next,
        p.field_initial_amount_fmol,
        p.field_species_valence,
        v_vox,
        p.temperature,
        p.field_background_ionic_strength_mM,
        xp=xp,
    )
    lj_ok = xp.isfinite(lj_v) & (lj_v >= 0.0) & (lj_v <= p.field_max_liquid_junction_V)
    max_lj_next = xp.maximum(
        state.field_max_lj_potential_V, xp.where(xp.isfinite(lj_v), lj_v, xp.inf)
    )

    df_vol_gauge_p, _, ok_vol_gauge = cg.volume_gauge_bridge_diff_pJ(
        state.field_stage_in_amount_fmol,
        safe_now,
        safe_sigma,
        v_port,
        p.temperature,
        bp,
        xp=xp,
    )
    vol_gauge_ok = xp.all(ok_vol_gauge) & xp.all(xp.isfinite(df_vol_gauge_p))

    valid = (
        base_valid
        & sigma_ok
        & c_post_ok
        & ok_exch
        & ok_diff
        & ok_lag_exch
        & ok_lag_next
        & lj_ok
        & vol_gauge_ok
    )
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        field_volume_gauge_energy_pJ=state.field_volume_gauge_energy_pJ + df_vol_gauge_p,
        field_last_interval_slot_debit_fmol=slot_debit,
        field_max_lj_potential_V=max_lj_next,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_buffered(state, h, p, *, xp):
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.isfinite(n_now) & (n_now > 0.0))
    n_bg = (
        p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        + state.extracellular_amount_increment[p.field_counter_ion_row, p.field_port_outside_slots]
    )
    bg_ok = xp.all(xp.isfinite(n_bg) & (n_bg > 0.0))
    pending = state.field_stage_in_amount_fmol - n_now
    base_valid = step_ok & phase_ok & now_ok & bg_ok
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_buffered(state, n_now, pending, base_valid, p, xp=np)
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_buffered(args[0], args[1], args[2], args[3], p, xp=xp),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_buffered(state, h, control, p, *, xp):
    """Phase 2b half-step dispatch: first half-step (phase 0 -> 1) and second half-step (phase 1 -> 0)."""
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_buffered(state, h, p, xp=np)
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_buffered(s, h, p, xp=xp),
        state,
    )


def own_valid_buffered(state, p, *, check_voxels: bool = True, xp):
    ok = own_valid_overlapping(state, p, xp=xp)
    ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_fmol))
    ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_comp_fmol))
    n_bg = (
        p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        + state.extracellular_amount_increment[p.field_counter_ion_row, p.field_port_outside_slots]
    )
    ok &= xp.all(xp.isfinite(n_bg) & (n_bg > 0.0))
    lj_rec = state.field_max_lj_potential_V
    ok &= xp.all(xp.isfinite(lj_rec) & (lj_rec >= 0.0) & (lj_rec <= p.field_max_liquid_junction_V))
    lj_now = cg.liquid_junction_potential_V(
        state.field_amount_fmol,
        p.field_initial_amount_fmol,
        p.field_species_valence,
        p.field_voxel_volume_pL,
        p.temperature,
        p.field_background_ionic_strength_mM,
        xp=xp,
    )
    ok &= xp.isfinite(lj_now) & (lj_now >= 0.0) & (lj_now <= p.field_max_liquid_junction_V)
    if check_voxels:
        bp = _closure_params_from_layout(p)
        if bp.bind_idx.shape[0] > 0:
            s_g = state.field_amount_fmol.shape[0]
            flat = state.field_amount_fmol.reshape((s_g, -1))
            _, _, _, ok_vox = cg.solve_buffered_equilibrium(
                cg._gather_rows(flat, bp.lig_idx, xp=xp) / p.field_voxel_volume_pL,
                cg._gather_rows(flat, bp.bind_idx, xp=xp) / p.field_voxel_volume_pL,
                bp,
                xp=xp,
            )
            ok &= xp.all(ok_vox)
    return ok


def _grid_energy_residual_buffered(row, p, *, xp):
    bp = _closure_params_from_layout(p)
    df_grid, _, _ = cg.buffered_grid_free_energy_change_pJ(
        p.field_initial_amount_fmol,
        row.field_amount_fmol,
        p.field_initial_free_u,
        p.field_voxel_volume_pL,
        p.temperature,
        bp,
        xp=xp,
    )
    sum_stage_inner = entity_sum(row.field_stage_inner_energy_pJ, axis=None, xp=xp)
    sum_q_diff = species_sum(row.field_diff_dissipated_energy_pJ, xp=xp)
    sum_q_stencil = entity_sum(row.field_stencil_dissipated_energy_pJ, axis=None, xp=xp)
    sum_w_bc = species_sum(row.field_bc_work_pJ, xp=xp)
    return df_grid - sum_stage_inner + sum_q_diff + sum_q_stencil - sum_w_bc


def _grid_energy_magnitude_buffered(row, p, *, xp):
    bp = _closure_params_from_layout(p)
    _, df_mag, _ = cg.buffered_grid_free_energy_change_pJ(
        p.field_initial_amount_fmol,
        row.field_amount_fmol,
        p.field_initial_free_u,
        p.field_voxel_volume_pL,
        p.temperature,
        bp,
        xp=xp,
    )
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


def _live_volume_gauge_bridge_buffered_pJ(row, p, *, xp):
    bp = _closure_params_from_layout(p)
    n_in = row.field_stage_in_amount_fmol
    n_now = n_in - row.field_interval_uptake_fmol
    d_psi_p, mag_p, _ = cg.volume_gauge_bridge_diff_pJ(
        n_in,
        n_now,
        row.field_stage_volume_scale,
        _port_volumes(p),
        p.temperature,
        bp,
        xp=xp,
    )
    return entity_sum(d_psi_p, axis=None, xp=xp), entity_sum(mag_p, axis=None, xp=xp)


class BufferedContinuumFieldExchange(OverlappingContinuumFieldExchange):
    """FR-84 Phase 2b static variant of ``cells.operator.continuum_field_exchange@1`` selected ONLY
    when an ``electrolyte`` block is declared (charged and/or rapid-binding buffered exterior
    voxels). Preserves exact D148 static-absence (0-diff jaxprs) on every non-field, Phase 1, and
    Phase 2a neutral world."""

    STATE_AXES = BUFFERED_STATE_AXES
    LAYOUT_FIELDS = BUFFERED_LAYOUT_FIELDS
    ENTITY_WRITES = {
        "extracellular_amount_increment": (
            "field_restage_delta_fmol",
            "field_restage_delta_comp_fmol",
            "field_counter_ion_restage_delta_fmol",
            "field_counter_ion_restage_delta_comp_fmol",
        ),
    }
    RECORD_KINDS = BUFFERED_RECORD_KINDS

    def written_rows(self, spec, declaration):
        rows = list(super().written_rows(spec, declaration))
        if declaration.electrolyte is not None:
            bg = declaration.electrolyte.counter_ion
            rows.extend((bg, pt.outside_node) for pt in declaration.ports)
        return tuple(rows)

    def batch_signature(self, declaration):
        return (
            *super().batch_signature(declaration),
            "buffered",
            tuple(sp.identity.id for sp in declaration.species),
            declaration.electrolyte.counter_ion if declaration.electrolyte is not None else None,
        )

    def working_size(self, spec):
        declaration, _ = _own_entry(spec)
        return super().working_size(spec) + 2 * len(declaration.ports) + 1

    def fixed_working_size(self, spec):
        declaration, _ = _own_entry(spec)
        nx, ny, nz = declaration.grid.shape
        s_g = len(declaration.species)
        return super().fixed_working_size(spec) + s_g * nx * ny * nz + 128

    def summary(self, spec, declaration, schedule, history):
        base = super().summary(spec, declaration, schedule, history)
        p_ids = [pt.id for pt in declaration.ports]
        last_bg = (
            np.asarray(history.field_counter_ion_restage_delta_fmol)[-1]
            + np.asarray(history.field_counter_ion_restage_delta_comp_fmol)[-1]
        )
        last_lj = float(np.asarray(history.field_max_lj_potential_V)[-1, 0])
        if declaration.electrolyte is not None:
            base["continuum_field_counter_ion"] = declaration.electrolyte.counter_ion
        base["continuum_field_counter_ion_restage_delta_fmol"] = {
            pid: float(last_bg[p_i]) for p_i, pid in enumerate(p_ids)
        }
        base["continuum_field_max_lj_potential_V"] = last_lj
        return base

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind_buffered(spec, declaration, schedule, inner_layout)

    def event(self, state, control, p, *, xp):
        return apply_event_buffered(state, control, p, xp=xp)

    def half_step(self, state, h, control, p, *, xp):
        return apply_half_step_buffered(state, h, control, p, xp=xp)

    def rate_checks(self, state, control, p, valid, *, xp):
        # field_amount_fmol is frozen across inner IMEX stages (checked at step endpoints in
        # domain_valid and at every boundary unstage/diffusion step).
        return valid & own_valid_buffered(state, p, check_voxels=False, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid_buffered(state, p, check_voxels=True, xp=xp)
        return own if valid is None else valid & own

    def ledger_terms(self, result, row, p, *, xp):
        s_total, o_cap = row.extracellular_amount_increment.shape
        out_hi = _scatter_species_port(
            -row.field_restage_delta_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        ) + _scatter_row_port(
            -row.field_counter_ion_restage_delta_fmol,
            s_total,
            o_cap,
            p.field_counter_ion_row,
            p.field_port_outside_slots,
            xp=xp,
        )
        out_lo = _scatter_species_port(
            -row.field_restage_delta_comp_fmol,
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        ) + _scatter_row_port(
            -row.field_counter_ion_restage_delta_comp_fmol,
            s_total,
            o_cap,
            p.field_counter_ion_row,
            p.field_port_outside_slots,
            xp=xp,
        )
        add_outside_pair(result, (out_hi, out_lo), xp=xp)
        add_total_term(result, out_hi, xp=xp)
        add_total_term(result, out_lo, xp=xp)
        grid_energy = _grid_energy_residual_buffered(row, p, xp=xp)
        sum_restage_f = entity_sum(row.field_restage_free_energy_pJ, axis=None, xp=xp)
        sum_vol_gauge = entity_sum(row.field_volume_gauge_energy_pJ, axis=None, xp=xp)
        live_bridge, _ = _live_volume_gauge_bridge_buffered_pJ(row, p, xp=xp)
        result["energy"] = (
            result["energy"] - sum_restage_f + sum_vol_gauge + live_bridge + grid_energy
        )
        return result, self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

    def own_ledgers(self, row, p, *, xp):
        grid_energy = _grid_energy_residual_buffered(row, p, xp=xp)
        return self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        s_total, o_cap = row.extracellular_amount_increment.shape
        out_abs = _scatter_species_port(
            xp.abs(row.field_restage_delta_fmol) + xp.abs(row.field_restage_delta_comp_fmol),
            s_total,
            o_cap,
            p.field_species_rows,
            p.field_port_outside_slots,
            xp=xp,
        ) + _scatter_row_port(
            xp.abs(row.field_counter_ion_restage_delta_fmol)
            + xp.abs(row.field_counter_ion_restage_delta_comp_fmol),
            s_total,
            o_cap,
            p.field_counter_ion_row,
            p.field_port_outside_slots,
            xp=xp,
        )
        magnitudes[1] = magnitudes[1] + out_abs
        magnitudes[2] = magnitudes[2] + entity_sum(out_abs, axis=1, xp=xp)
        _, live_bridge_mag = _live_volume_gauge_bridge_buffered_pJ(row, p, xp=xp)
        vol_gauge_mag = entity_sum(xp.abs(row.field_volume_gauge_energy_pJ), axis=None, xp=xp)
        e_mag = (
            _grid_energy_magnitude_buffered(row, p, xp=xp)
            + entity_sum(xp.abs(row.field_restage_free_energy_pJ), axis=None, xp=xp)
            + vol_gauge_mag
            + live_bridge_mag
        )
        magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
        return magnitudes

    def own_magnitudes(self, row, p, *, xp):
        mat_mag, sync_mag, _ = super().own_magnitudes(row, p, xp=xp)
        e_mag = _grid_energy_magnitude_buffered(row, p, xp=xp)
        return (mat_mag, sync_mag, e_mag)


BUFFERED_OPERATOR = check_declarations(BufferedContinuumFieldExchange)()


# ------------------------------------------------------------------ Phase 2c face-flux readouts & finite reservoirs


def _reservoir_material_delta(row, p, *, xp):
    """Per-species conserved inventory change across all declared finite_reservoir faces [S_g]."""
    return entity_sum(
        row.field_reservoir_amount_increment_fmol,
        axis=1,
        xp=xp,
    )


def _reservoir_material_magnitude(row, p, *, xp):
    """Per-species absolute change-scale of finite_reservoir inventories for material ledger bounds [S_g]."""
    return entity_sum(
        xp.abs(row.field_reservoir_amount_increment_fmol),
        axis=1,
        xp=xp,
    )


def _reservoir_energy_delta_pJ(row, p, *, xp):
    """Exact cancellation-free change-scale free-energy change across all declared finite_reservoir faces (pJ)."""
    df_res_sr = cg.ideal_dF_anchor_change_pJ(
        p.field_reservoir_initial_amount_fmol,
        row.field_reservoir_amount_increment_fmol,
        p.field_reservoir_volume_pL[None, :],
        p.temperature,
        xp=xp,
    )
    return species_sum(entity_sum(df_res_sr, axis=1, xp=xp), xp=xp)


def _reservoir_energy_magnitude_pJ(row, p, *, xp):
    """Absolute term scale of finite_reservoir free-energy change for ledger rounding bounds (pJ)."""
    df_res_mag_sr = cg.ideal_dF_anchor_change_magnitude_pJ(
        p.field_reservoir_initial_amount_fmol,
        row.field_reservoir_amount_increment_fmol,
        p.field_reservoir_volume_pL[None, :],
        p.temperature,
        xp=xp,
    )
    return species_sum(entity_sum(df_res_mag_sr, axis=1, xp=xp), xp=xp)


def bind_phase2c(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    has_dilute_cap: bool = False,
):
    """Phase 2c binding extending Phase 1/2a/2b state and layout with opt-in face-flux readout
    arrays and/or finite_reservoir boundary inventories and Rank-2 Schur precomputed factors."""
    if base_mode == "buffered":
        if has_finite_reservoir:
            raise refusal(
                UNSUPPORTED_FINITE_RESERVOIR_BUFFERED,
                "finite_reservoir box boundary faces are refused on charged/buffered (electrolyte) "
                "continuum grids in Phase 2c",
            )
        state, layout = bind_buffered(spec, declaration, schedule, inner_layout)
    elif base_mode == "overlapping":
        state, layout = bind_overlapping(spec, declaration, schedule, inner_layout)
    else:
        state, layout = bind(spec, declaration, schedule, inner_layout)

    g = declaration.grid
    nx, ny, nz = g.shape
    s_g = len(declaration.species)

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        state["field_last_interval_plane_transfer_x_fmol"] = np.zeros((s_g, nx + 1), dtype=np.float64)
        state["field_last_interval_plane_transfer_y_fmol"] = np.zeros((s_g, ny + 1), dtype=np.float64)
        state["field_last_interval_plane_transfer_z_fmol"] = np.zeros((s_g, nz + 1), dtype=np.float64)
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        state["field_last_interval_face_transfer_x_fmol"] = np.zeros(
            (s_g, nz, ny, nx + 1), dtype=np.float64
        )
        state["field_last_interval_face_transfer_y_fmol"] = np.zeros(
            (s_g, nz, ny + 1, nx), dtype=np.float64
        )
        state["field_last_interval_face_transfer_z_fmol"] = np.zeros(
            (s_g, nz + 1, ny, nx), dtype=np.float64
        )

    if has_finite_reservoir:
        v_vox = g.voxel_volume_pL
        dt = float(spec.execution.dt)
        k_exch = declaration.ports[0].exchange_interval_steps
        dt_exch = dt * k_exch

        bc_kind = layout["field_bc_kind"]
        res_indices = []
        res_vols = []
        res_init_cols = []
        bc_res_vol_3x2 = np.ones((3, 2), dtype=np.float64)
        for face_idx, bc in enumerate(g.boundaries):
            dim, end = divmod(face_idx, 2)
            if bc.kind == "finite_reservoir":
                res_indices.append(face_idx)
                res_vols.append(float(bc.volume_pL))
                bc_res_vol_3x2[dim, end] = float(bc.volume_pL)
                conc_map = dict(bc.concentrations_mM)
                col = np.array(
                    [float(bc.volume_pL) * conc_map[sp.identity.id] for sp in declaration.species],
                    dtype=np.float64,
                )
                res_init_cols.append(col)

        res_face_indices = np.asarray(res_indices, dtype=np.int64)
        res_volume_pL = np.asarray(res_vols, dtype=np.float64)
        res_init_fmol = np.stack(res_init_cols, axis=1).astype(np.float64)  # [S_g, N_res]
        if not (np.all(np.isfinite(res_init_fmol)) and np.all(res_init_fmol > 0.0)):
            raise refusal(
                INVALID_GRID,
                "finite_reservoir initial inventory must be strictly positive and finite",
            )

        diffs_xyz = np.array([s.diffusivity_m2_per_s for s in declaration.species], dtype=np.float64)
        axis_taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
        m_faces = (ny * nz, nx * nz, nx * ny)
        res_factors = []
        for dim, axis_name in enumerate(("x", "y", "z")):
            try:
                rfac = cg.precompute_adi_axis_reservoir(
                    g.shape[dim],
                    int(bc_kind[dim, 0]),
                    int(bc_kind[dim, 1]),
                    diffs_xyz[:, dim],
                    g.spacing_m[dim],
                    axis_taus[dim],
                    m_faces[dim],
                    v_vox,
                    float(bc_res_vol_3x2[dim, 0]),
                    float(bc_res_vol_3x2[dim, 1]),
                )
            except ValueError as exc:
                raise refusal(STIFF_SUBSTEPS, f"axis {axis_name}: {exc}") from exc
            res_factors.append(rfac)
        rx, ry, rz = res_factors
        fx, fy, fz = rx.axis, ry.axis, rz.axis

        state["field_reservoir_amount_fmol"] = res_init_fmol.copy()
        state["field_reservoir_amount_increment_fmol"] = np.zeros_like(res_init_fmol)
        layout["field_substeps_xyz"] = np.array([fx.substeps, fy.substeps, fz.substeps], dtype=np.int64)
        layout["field_r_xyz"] = np.stack([fx.r_int, fy.r_int, fz.r_int], axis=1).astype(np.float64)
        for tag, rfac in (("x", rx), ("y", ry), ("z", rz)):
            ax = rfac.axis
            layout[f"field_thomas_{tag}_cp"] = ax.cp
            layout[f"field_thomas_{tag}_inv_d"] = ax.inv_d
            layout[f"field_thomas_{tag}_sm_z"] = ax.sm_z
            layout[f"field_thomas_{tag}_sm_v0"] = ax.sm_v0
            layout[f"field_thomas_{tag}_sm_vn"] = ax.sm_vn
            layout[f"field_thomas_{tag}_sm_inv_denom"] = ax.sm_inv_denom
            layout[f"field_thomas_{tag}_sub_neg"] = ax.sub_neg
            layout[f"field_res_{tag}_z_low"] = rfac.res_z_low
            layout[f"field_res_{tag}_z_high"] = rfac.res_z_high
            layout[f"field_res_{tag}_inv_s00"] = rfac.inv_s00
            layout[f"field_res_{tag}_inv_s01"] = rfac.inv_s01
            layout[f"field_res_{tag}_inv_s10"] = rfac.inv_s10
            layout[f"field_res_{tag}_inv_s11"] = rfac.inv_s11
        layout["field_reservoir_face_indices"] = res_face_indices
        layout["field_reservoir_volume_pL"] = res_volume_pL
        layout["field_reservoir_initial_amount_fmol"] = res_init_fmol.copy()
        layout["field_bc_reservoir_volume_pL"] = bc_res_vol_3x2

    if has_dilute_cap:
        _bind_dilute_cap_layout(layout, spec, declaration, allow_empty=False)

    return state, layout


def _second_half_boundary_phase2c(
    state,
    n_now,
    pending,
    base_valid,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    xp,
):
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    ds = pending
    updates = {}

    if base_mode == "buffered":
        bp = _closure_params_from_layout(p)
        b_g = bp.bind_idx.shape[0]
        sigma = state.field_stage_volume_scale
        sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_now = xp.where(xp.isfinite(n_now) & (n_now > 0.0), n_now, 1.0)
        c_tot_post = safe_now / (safe_sigma[None, :] * v_port)
        if b_g > 0:
            _, x_post, forms_post, ok_post_eq = cg.solve_buffered_equilibrium(
                cg._gather_rows(c_tot_post, bp.lig_idx, xp=xp),
                cg._gather_rows(c_tot_post, bp.bind_idx, xp=xp),
                bp,
                xp=xp,
            )
            c_post = cg._place_rows(c_tot_post, bp.lig_idx, x_post, xp=xp)
            c_post = cg._place_rows(c_post, bp.bind_idx, forms_post[:, 0, :], xp=xp)
            c_post_ok = xp.all(ok_post_eq) & xp.all(xp.isfinite(c_post) & (c_post > 0.0))
        else:
            c_post = c_tot_post
            c_post_ok = xp.all(xp.isfinite(c_post) & (c_post > 0.0))

        grid_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
            cg.unstage_ports_buffered(
                state.field_amount_fmol,
                state.field_anchored_voxels,
                state.field_anchored_weights,
                safe_sigma,
                state.field_stage_in_amount_fmol,
                safe_now,
                v_vox,
                p.temperature,
                bp,
                volume_ratios=rho,
                xp=xp,
            )
        )
        grid_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, fluxes, ok_diff = (
            cg.adi_cn_3d_step_buffered_readout(
                grid_exch,
                p,
                p.temperature,
                bp,
                face_flux_readout=face_flux_readout,
                xp=xp,
            )
        )

        dt_exch = p.field_dt_s * p.field_exchange_interval_steps.astype(xp.float64)
        _, ok_lag_exch = cg.buffered_voxel_lag_check(
            grid_exch, (grid_exch - state.field_amount_fmol) / dt_exch, v_vox, bp, xp=xp
        )
        _, ok_lag_next = cg.buffered_voxel_lag_check(
            grid_next,
            (grid_next - grid_exch) / dt_exch,
            v_vox,
            bp,
            extra_rate_amounts_per_s=(grid_next - state.field_amount_fmol) / dt_exch,
            xp=xp,
        )
        lj_v = cg.liquid_junction_potential_V(
            grid_next,
            p.field_initial_amount_fmol,
            p.field_species_valence,
            v_vox,
            p.temperature,
            p.field_background_ionic_strength_mM,
            xp=xp,
        )
        lj_ok = xp.isfinite(lj_v) & (lj_v >= 0.0) & (lj_v <= p.field_max_liquid_junction_V)
        max_lj_next = xp.maximum(
            state.field_max_lj_potential_V, xp.where(xp.isfinite(lj_v), lj_v, xp.inf)
        )
        df_vol_gauge_p, _, ok_vol_gauge = cg.volume_gauge_bridge_diff_pJ(
            state.field_stage_in_amount_fmol,
            safe_now,
            safe_sigma,
            v_port,
            p.temperature,
            bp,
            xp=xp,
        )
        vol_gauge_ok = xp.all(ok_vol_gauge) & xp.all(xp.isfinite(df_vol_gauge_p))
        valid = (
            base_valid
            & sigma_ok
            & c_post_ok
            & ok_exch
            & ok_diff
            & ok_lag_exch
            & ok_lag_next
            & lj_ok
            & vol_gauge_ok
        )
        updates["field_volume_gauge_energy_pJ"] = state.field_volume_gauge_energy_pJ + df_vol_gauge_p
        updates["field_last_interval_slot_debit_fmol"] = slot_debit
        updates["field_max_lj_potential_V"] = max_lj_next
    elif base_mode == "overlapping":
        sigma = state.field_stage_volume_scale
        sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        c_post = n_now / (safe_sigma[None, :] * v_port)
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
                volume_ratios=rho,
                xp=xp,
            )
        )
        res_inc_in = state.field_reservoir_amount_increment_fmol if has_finite_reservoir else None
        res_ref_in = p.field_reservoir_initial_amount_fmol if has_finite_reservoir else None
        grid_next, res_inc_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, fluxes, ok_diff = (
            cg.adi_cn_3d_step_phase2c(
                grid_exch,
                res_inc_in,
                p,
                p.temperature,
                has_reservoirs=has_finite_reservoir,
                face_flux_readout=face_flux_readout,
                res_ref=res_ref_in,
                xp=xp,
            )
        )
        rt = 1e-3 * R * p.temperature
        df_vol_gauge_p = rt * species_sum(ds, xp=xp) * xp.log(safe_sigma)
        vol_gauge_ok = xp.all(xp.isfinite(df_vol_gauge_p)) & xp.all(
            xp.isfinite(c_post) & (c_post > 0.0)
        )
        valid = base_valid & sigma_ok & ok_exch & ok_diff & vol_gauge_ok
        updates["field_volume_gauge_energy_pJ"] = state.field_volume_gauge_energy_pJ + df_vol_gauge_p
        updates["field_last_interval_slot_debit_fmol"] = slot_debit
        if has_finite_reservoir:
            updates["field_reservoir_amount_increment_fmol"] = res_inc_next
            updates["field_reservoir_amount_fmol"] = p.field_reservoir_initial_amount_fmol + res_inc_next
    else:  # disjoint
        c_post = n_now / v_port
        grid_exch, q_stencil_p, df_stage_p, mag_stage_s, ok_exch = cg.unstage_ports(
            state.field_amount_fmol,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            state.field_stage_in_amount_fmol,
            n_now,
            v_vox,
            p.temperature,
            volume_ratios=rho,
            xp=xp,
        )
        res_inc_in = state.field_reservoir_amount_increment_fmol if has_finite_reservoir else None
        res_ref_in = p.field_reservoir_initial_amount_fmol if has_finite_reservoir else None
        grid_next, res_inc_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, fluxes, ok_diff = (
            cg.adi_cn_3d_step_phase2c(
                grid_exch,
                res_inc_in,
                p,
                p.temperature,
                has_reservoirs=has_finite_reservoir,
                face_flux_readout=face_flux_readout,
                res_ref=res_ref_in,
                xp=xp,
            )
        )
        valid = base_valid & ok_exch & ok_diff
        if has_finite_reservoir:
            updates["field_reservoir_amount_increment_fmol"] = res_inc_next
            updates["field_reservoir_amount_fmol"] = p.field_reservoir_initial_amount_fmol + res_inc_next

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        updates["field_last_interval_plane_transfer_x_fmol"] = fluxes[0]
        updates["field_last_interval_plane_transfer_y_fmol"] = fluxes[1]
        updates["field_last_interval_plane_transfer_z_fmol"] = fluxes[2]
        valid = valid & xp.all(xp.isfinite(fluxes[0])) & xp.all(xp.isfinite(fluxes[1])) & xp.all(
            xp.isfinite(fluxes[2])
        )
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        updates["field_last_interval_face_transfer_x_fmol"] = fluxes[0]
        updates["field_last_interval_face_transfer_y_fmol"] = fluxes[1]
        updates["field_last_interval_face_transfer_z_fmol"] = fluxes[2]
        valid = valid & xp.all(xp.isfinite(fluxes[0])) & xp.all(xp.isfinite(fluxes[1])) & xp.all(
            xp.isfinite(fluxes[2])
        )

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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        **updates,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_phase2c(
    state,
    h,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    xp,
):
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.isfinite(n_now) & (n_now > 0.0))
    base_valid = step_ok & phase_ok & now_ok
    if base_mode == "buffered":
        n_bg = (
            p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
            + state.extracellular_amount_increment[
                p.field_counter_ion_row, p.field_port_outside_slots
            ]
        )
        base_valid = base_valid & xp.all(xp.isfinite(n_bg) & (n_bg > 0.0))
    pending = state.field_stage_in_amount_fmol - n_now
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_phase2c(
                state,
                n_now,
                pending,
                base_valid,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                xp=np,
            )
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_phase2c(
            args[0],
            args[1],
            args[2],
            args[3],
            p,
            base_mode=base_mode,
            face_flux_readout=face_flux_readout,
            has_finite_reservoir=has_finite_reservoir,
            xp=xp,
        ),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_phase2c(
    state,
    h,
    control,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    xp,
):
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_phase2c(
                state,
                h,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                xp=np,
            )
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_phase2c(
            s,
            h,
            p,
            base_mode=base_mode,
            face_flux_readout=face_flux_readout,
            has_finite_reservoir=has_finite_reservoir,
            xp=xp,
        ),
        state,
    )


def own_valid_phase2c(state, p, *, face_flux_readout: str, has_finite_reservoir: bool, xp):
    ok = xp.asarray(True)
    if has_finite_reservoir:
        n_res = p.field_reservoir_initial_amount_fmol + state.field_reservoir_amount_increment_fmol
        ok = (
            ok
            & xp.all(xp.isfinite(state.field_reservoir_amount_increment_fmol))
            & xp.all(xp.isfinite(n_res) & (n_res > 0.0))
            & xp.all(
                xp.isfinite(state.field_reservoir_amount_fmol)
                & (state.field_reservoir_amount_fmol > 0.0)
            )
            & xp.all(
                xp.abs(state.field_reservoir_amount_fmol - n_res)
                <= 4.0 * np.finfo(float).eps * xp.maximum(xp.abs(n_res), 1e-300)
            )
        )
    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        ok = (
            ok
            & xp.all(xp.isfinite(state.field_last_interval_plane_transfer_x_fmol))
            & xp.all(xp.isfinite(state.field_last_interval_plane_transfer_y_fmol))
            & xp.all(xp.isfinite(state.field_last_interval_plane_transfer_z_fmol))
        )
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        ok = (
            ok
            & xp.all(xp.isfinite(state.field_last_interval_face_transfer_x_fmol))
            & xp.all(xp.isfinite(state.field_last_interval_face_transfer_y_fmol))
            & xp.all(xp.isfinite(state.field_last_interval_face_transfer_z_fmol))
        )
    return ok


@cache
def phase2c_operator(
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    has_dilute_cap: bool = False,
    box_span_xyz: tuple[int, int, int] | None = None,
):
    """Return the cached static Phase 2c variant operator for
    `(base_mode, face_flux_readout, has_finite_reservoir[, has_dilute_cap[, box_span_xyz]])`
    when at least one Phase 2c feature, standalone `max_dilute_volume_fraction`, or physical
    `'box'` contact footprint is enabled. Preserves exact D148 static-absence on all non-field,
    Phase 1, Phase 2a, and Phase 2b worlds."""
    if base_mode not in ("disjoint", "overlapping", "buffered"):
        raise ConfigError(f"Unknown continuum base_mode {base_mode!r}")
    if face_flux_readout not in FACE_FLUX_READOUTS:
        raise refusal(
            INVALID_GRID,
            f"grid.face_flux_readout {face_flux_readout!r} must be one of {FACE_FLUX_READOUTS}",
        )
    if base_mode == "buffered" and has_finite_reservoir:
        raise refusal(
            UNSUPPORTED_FINITE_RESERVOIR_BUFFERED,
            "finite_reservoir box boundary faces are refused on charged/buffered (electrolyte) "
            "continuum grids in Phase 2c",
        )
    base_cls = {
        "disjoint": ContinuumFieldExchange,
        "overlapping": OverlappingContinuumFieldExchange,
        "buffered": BufferedContinuumFieldExchange,
    }[base_mode]

    state_axes = dict(base_cls.STATE_AXES)
    record_kinds = dict(base_cls.RECORD_KINDS)
    record_references = dict(base_cls.RECORD_REFERENCES)
    orientation = dict(base_cls.ORIENTATION)
    layout_fields = list(base_cls.LAYOUT_FIELDS)

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        state_axes.update(AXIS_TOTALS_STATE_AXES)
        record_kinds.update(AXIS_TOTALS_RECORD_KINDS)
        orientation.update(AXIS_TOTALS_ORIENTATION)
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        state_axes.update(FULL_FACES_STATE_AXES)
        record_kinds.update(FULL_FACES_RECORD_KINDS)

    if has_finite_reservoir:
        state_axes.update(RESERVOIR_STATE_AXES)
        record_kinds.update(RESERVOIR_RECORD_KINDS)
        record_references.update(RESERVOIR_RECORD_REFERENCES)
        layout_fields.extend(RESERVOIR_LAYOUT_FIELDS)

    if has_dilute_cap:
        layout_fields.extend(DILUTE_CAP_LAYOUT_FIELDS)

    if box_span_xyz is not None:
        layout_fields.extend(PHYSICAL_CONTACT_LAYOUT_FIELDS)

    has_p2c_features = face_flux_readout != FACE_FLUX_NONE or has_finite_reservoir

    class Phase2cContinuumFieldExchange(base_cls):
        _PHASE2C_KEY = (
            (base_mode, face_flux_readout, has_finite_reservoir, has_dilute_cap, box_span_xyz)
            if box_span_xyz is not None
            else (
                (base_mode, face_flux_readout, has_finite_reservoir, True)
                if has_dilute_cap
                else (base_mode, face_flux_readout, has_finite_reservoir)
            )
        )
        _BASE_MODE = base_mode
        _FACE_FLUX_READOUT = face_flux_readout
        _HAS_FINITE_RESERVOIR = has_finite_reservoir
        _HAS_DILUTE_CAP = has_dilute_cap
        _BOX_SPAN_XYZ = box_span_xyz

        STATE_AXES = state_axes
        LAYOUT_FIELDS = tuple(layout_fields)
        RECORD_KINDS = MappingProxyType(record_kinds)
        RECORD_REFERENCES = MappingProxyType(record_references)
        ORIENTATION = MappingProxyType(orientation)

        def view_sets(self, spec, declaration):
            sets = super().view_sets(spec, declaration)
            nx, ny, nz = declaration.grid.shape
            if face_flux_readout != FACE_FLUX_NONE:
                for axis_name, n_axis in (("x", nx), ("y", ny), ("z", nz)):
                    sets[f"field_{axis_name}_face"] = {
                        "id": f"field_{axis_name}_face",
                        "ids": tuple(f"{axis_name}_face_{i}" for i in range(n_axis + 1)),
                        "holds": f"grid face plane index along {axis_name}",
                        "roles": {
                            "low_side": f"lower-{axis_name} side of face",
                            "high_side": f"higher-{axis_name} side of face",
                        },
                    }
            if has_finite_reservoir:
                sets["field_reservoir"] = {
                    "id": "field_reservoir",
                    "ids": tuple(
                        face
                        for face, bc in zip(FACE_KEYS, declaration.grid.boundaries, strict=True)
                        if bc.kind == "finite_reservoir"
                    ),
                    "holds": "finite boundary reservoir face",
                }
            return sets

        def batch_signature(self, declaration):
            sig = (
                *super().batch_signature(declaration),
                declaration.grid.face_flux_readout,
                tuple(bc.kind for bc in declaration.grid.boundaries),
            )
            if has_dilute_cap:
                sig = (*sig, ("dilute_cap", True))
            if box_span_xyz is not None:
                sig = (*sig, ("box_span_xyz", box_span_xyz))
            return sig

        def working_size(self, spec):
            declaration, _ = _own_entry(spec)
            nx, ny, nz = declaration.grid.shape
            s_g = len(declaration.species)
            extra = 0
            if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
                extra += s_g * ((nx + 1) + (ny + 1) + (nz + 1))
            elif face_flux_readout == FACE_FLUX_FULL_FACES:
                extra += s_g * (nz * ny * (nx + 1) + nz * (ny + 1) * nx + (nz + 1) * ny * nx)
            if has_finite_reservoir:
                n_res = sum(1 for bc in declaration.grid.boundaries if bc.kind == "finite_reservoir")
                extra += 2 * s_g * n_res
            return super().working_size(spec) + extra

        def fixed_working_size(self, spec):
            extra = 0
            if has_finite_reservoir or has_dilute_cap or box_span_xyz is not None:
                declaration, _ = _own_entry(spec)
                if has_finite_reservoir:
                    nx, ny, nz = declaration.grid.shape
                    s_g = len(declaration.species)
                    n_res = sum(
                        1 for bc in declaration.grid.boundaries if bc.kind == "finite_reservoir"
                    )
                    extra += s_g * n_res + 2 * n_res + 6 + s_g * (2 * (nx + ny + nz) + 12)
                if has_dilute_cap:
                    extra += len(declaration.ports) * spec.execution.capacity + 1
                if box_span_xyz is not None:
                    extra += 5 * len(declaration.ports)
            return super().fixed_working_size(spec) + extra

        def summary(self, spec, declaration, schedule, history):
            out = super().summary(spec, declaration, schedule, history)
            if face_flux_readout != FACE_FLUX_NONE:
                out["continuum_field_face_flux_readout"] = declaration.grid.face_flux_readout
            if has_finite_reservoir:
                s_ids = [s.identity.id for s in declaration.species]
                res_faces = [
                    face
                    for face, bc in zip(FACE_KEYS, declaration.grid.boundaries, strict=True)
                    if bc.kind == "finite_reservoir"
                ]
                last_res = np.asarray(history.field_reservoir_amount_fmol)[-1]
                out["continuum_field_reservoir_amount_fmol"] = {
                    sid: {face: float(last_res[s_i, r_i]) for r_i, face in enumerate(res_faces)}
                    for s_i, sid in enumerate(s_ids)
                }
            return out

        def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
            return bind_phase2c(
                spec,
                declaration,
                schedule,
                inner_layout,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                has_dilute_cap=has_dilute_cap,
            )

        if box_span_xyz is not None:

            def event(self, state, control, p, *, xp):
                if base_mode == "buffered":
                    return apply_event_buffered(state, control, p, box_span_xyz=box_span_xyz, xp=xp)
                if base_mode == "overlapping":
                    return apply_event_overlapping(state, control, p, box_span_xyz=box_span_xyz, xp=xp)
                return apply_event(state, control, p, box_span_xyz=box_span_xyz, xp=xp)

        if has_p2c_features:

            def half_step(self, state, h, control, p, *, xp):
                return apply_half_step_phase2c(
                    state,
                    h,
                    control,
                    p,
                    base_mode=base_mode,
                    face_flux_readout=face_flux_readout,
                    has_finite_reservoir=has_finite_reservoir,
                    xp=xp,
                )

            def rate_checks(self, state, control, p, valid, *, xp):
                return super().rate_checks(state, control, p, valid, xp=xp) & own_valid_phase2c(
                    state,
                    p,
                    face_flux_readout=face_flux_readout,
                    has_finite_reservoir=has_finite_reservoir,
                    xp=xp,
                )

            def domain_valid(self, state, p, valid, *, xp):
                base_ok = super().domain_valid(state, p, valid, xp=xp)
                return base_ok & own_valid_phase2c(
                    state,
                    p,
                    face_flux_readout=face_flux_readout,
                    has_finite_reservoir=has_finite_reservoir,
                    xp=xp,
                )

        if has_finite_reservoir:

            def ledger_terms(self, result, row, p, *, xp):
                result, own = super().ledger_terms(result, row, p, xp=xp)
                df_res = _reservoir_energy_delta_pJ(row, p, xp=xp)
                res_delta = _reservoir_material_delta(row, p, xp=xp)
                result["energy"] = result["energy"] + df_res
                own["field_material"] = own["field_material"] + res_delta
                own["field_grid_energy"] = own["field_grid_energy"] + df_res
                return result, own

            def own_ledgers(self, row, p, *, xp):
                own = super().own_ledgers(row, p, xp=xp)
                own["field_material"] = own["field_material"] + _reservoir_material_delta(
                    row, p, xp=xp
                )
                own["field_grid_energy"] = own["field_grid_energy"] + _reservoir_energy_delta_pJ(
                    row, p, xp=xp
                )
                return own

            def magnitude_terms(self, magnitudes, row, p, *, xp):
                magnitudes = super().magnitude_terms(magnitudes, row, p, xp=xp)
                magnitudes[6] = magnitudes[6] + _reservoir_energy_magnitude_pJ(row, p, xp=xp)
                return magnitudes

            def own_magnitudes(self, row, p, *, xp):
                mat_mag, sync_mag, e_mag = super().own_magnitudes(row, p, xp=xp)
                return (
                    mat_mag + _reservoir_material_magnitude(row, p, xp=xp),
                    sync_mag,
                    e_mag + _reservoir_energy_magnitude_pJ(row, p, xp=xp),
                )

    res_tag = "Res" if has_finite_reservoir else ""
    cap_tag = "Cap" if has_dilute_cap else ""
    box_tag = (
        f"Box{box_span_xyz[0]}x{box_span_xyz[1]}x{box_span_xyz[2]}"
        if box_span_xyz is not None
        else ""
    )
    readout_tag = {"none": "", "axis_totals": "AxisTotals", "full_faces": "FullFaces"}[
        face_flux_readout
    ]
    Phase2cContinuumFieldExchange.__name__ = (
        f"Phase2c{base_mode.title()}{readout_tag}{res_tag}{cap_tag}{box_tag}ContinuumFieldExchange"
    )
    return check_declarations(Phase2cContinuumFieldExchange)()


# ------------------------------------------------------------------ FR-84 Phase 2d increment-form storage


def grid_amounts_fmol(state, p, *, xp=np):
    """Return total voxel inventories `[S_g, Nz, Ny, Nx]` (fmol) for either `'total'` or
    `'increment'` storage mode."""
    if hasattr(state, "field_amount_increment_fmol"):
        return p.field_baseline_amount_fmol[:, None, None, None] + state.field_amount_increment_fmol
    return state.field_amount_fmol


def _set_species_port(arr_s_o, values_sg_p, species_rows, port_slots, *, xp):
    """Directly assign [S_g, P] target values at unique (species_rows[s], port_slots[p]) slots."""
    if xp is np:
        out = np.asarray(arr_s_o, dtype=np.float64).copy()
        out[np.ix_(species_rows, port_slots)] = values_sg_p
        return out
    return arr_s_o.at[species_rows[:, None], port_slots[None, :]].set(values_sg_p)


def _set_row_port(arr_s_o, values_p, row_idx, port_slots, *, xp):
    """Directly assign [P] target values at unique (row_idx, port_slots[p]) slots."""
    if xp is np:
        out = np.asarray(arr_s_o, dtype=np.float64).copy()
        out[int(row_idx), port_slots] = values_p
        return out
    return arr_s_o.at[row_idx, port_slots].set(values_p)


def _bind_increment_base(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    check_initial_overlap: bool,
    initial_port_active=None,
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
    species_rows = np.array(
        [species_ids.index(s.identity.id) for s in declaration.species], dtype=np.int64
    )
    port_slots = np.array(
        [outside_ids.index(pt.outside_node) for pt in declaration.ports], dtype=np.int64
    )
    fp_kinds = np.array(
        [cg.FOOTPRINT_NAMES[pt.footprint.law] for pt in declaration.ports], dtype=np.int64
    )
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

    diffs_xyz = np.array([s.diffusivity_m2_per_s for s in declaration.species], dtype=np.float64)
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

    c_base_list = []
    dc0_list = []
    for sp in declaration.species:
        cb, dc0 = _evaluate_initial_increment_grid(g, sp)
        c_base_list.append(cb)
        dc0_list.append(dc0)
    c_base_arr = np.asarray(c_base_list, dtype=np.float64)  # [S_g]
    n_base = (c_base_arr * v_vox).astype(np.float64)  # [S_g]
    d0_grid = (np.stack(dc0_list, axis=0) * v_vox).astype(np.float64)  # [S_g, Nz, Ny, Nx]
    if not bool(np.all(cg._increment_pos_ok(n_base[:, None, None, None], d0_grid, xp=np))):
        raise refusal(
            INVALID_GRID,
            "initial increment voxel inventory must be strictly positive and finite everywhere",
        )

    bc_dir_inc_fmol = np.zeros((s_g, 3, 2), dtype=np.float64)
    for dim in range(3):
        for end in range(2):
            if int(bc_kind[dim, end]) == cg.BC_DIRICHLET:
                for s_i in range(s_g):
                    bc_dir_inc_fmol[s_i, dim, end] = v_vox * (
                        bc_dir_mM[s_i, dim, end] - c_base_arr[s_i]
                    )

    box_span = _declaration_box_span_xyz(declaration)
    if box_span is not None:
        box_sizes = _declaration_box_sizes_m(declaration)
        port_vols = _declaration_port_volumes_pL(declaration)
        port_ratios = (port_vols / v_vox).astype(np.float64)
    else:
        box_sizes = None
        port_vols = None
        port_ratios = None

    low_m = np.asarray(g.low_m, dtype=np.float64)
    high_m = np.asarray(g.high_m, dtype=np.float64)
    spacing_m = np.asarray(g.spacing_m, dtype=np.float64)
    pos0 = np.array([wps[0].position_m for wps in schedule.resolved], dtype=np.float64)
    idx0, w0 = cg.compute_stencils(
        pos0,
        low_m,
        spacing_m,
        g.shape,
        periodic_xyz,
        fp_kinds,
        fp_sigmas,
        k_st,
        box_sizes_m=box_sizes,
        box_span_xyz=box_span,
        xp=np,
    )
    if initial_port_active is not None:
        idx0 = np.where(initial_port_active[:, None], idx0, 0)
        w0 = np.where(initial_port_active[:, None], w0, 0.0)
    if not bool(np.all(np.isfinite(w0))):
        raise refusal(INVALID_GRID, "initial port footprint stencil produced non-finite weights")
    if check_initial_overlap and bool(cg.footprints_overlap(idx0, w0, xp=np)):
        raise refusal(
            OVERLAPPING_PORTS,
            "initial footprints of distinct ports overlap in Phase 1",
        )
    delta_samp_0 = cg.sample_ports_increment(d0_grid, idx0, w0, xp=np)  # [S_g, P]
    n_base_port = (
        n_base[:, None] if port_ratios is None else (port_ratios[None, :] * n_base[:, None])
    )
    delta_samp_port_0 = (
        delta_samp_0 if port_ratios is None else (port_ratios[None, :] * delta_samp_0)
    )
    n_stage_in_0 = n_base_port + delta_samp_port_0
    c_sample_0 = (n_base[:, None] + delta_samp_0) / v_vox

    ext_ref = np.asarray(inner_layout.extracellular_amount_reference, dtype=np.float64)
    declared_stage_0 = ext_ref[np.ix_(species_rows, port_slots)]
    for s_i, sp in enumerate(declaration.species):
        for p_i, pt in enumerate(declaration.ports):
            if initial_port_active is not None and not bool(initial_port_active[p_i]):
                continue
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

    port_ref_fmol = declared_stage_0.astype(np.float64).copy()
    port_baseline_offset = (n_base_port - port_ref_fmol).astype(np.float64)
    i_in_0 = (port_baseline_offset + delta_samp_port_0).astype(np.float64)
    stage_in_amount_0 = (port_ref_fmol + i_in_0).astype(np.float64)
    if initial_port_active is not None:
        i_in_0 = np.where(initial_port_active[None, :], i_in_0, 0.0)
        stage_in_amount_0 = np.where(initial_port_active[None, :], stage_in_amount_0, 0.0)
        c_sample_0 = np.where(initial_port_active[None, :], c_sample_0, 0.0)
    baseline_grid = np.broadcast_to(n_base[:, None, None, None], (s_g, nz, ny, nx)).copy()

    state = {
        "field_amount_increment_fmol": d0_grid,
        "field_bc_source_fmol": np.zeros(s_g, dtype=np.float64),
        "field_bc_sink_fmol": np.zeros(s_g, dtype=np.float64),
        "field_bc_work_pJ": np.zeros(s_g, dtype=np.float64),
        "field_diff_dissipated_energy_pJ": np.zeros(s_g, dtype=np.float64),
        "field_stencil_dissipated_energy_pJ": np.zeros(p_cnt, dtype=np.float64),
        "field_restage_delta_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
        "field_restage_delta_comp_fmol": np.zeros((s_g, p_cnt), dtype=np.float64),
        "field_restage_free_energy_pJ": np.zeros(p_cnt, dtype=np.float64),
        "field_stage_inner_energy_pJ": np.zeros(p_cnt, dtype=np.float64),
        "field_stage_in_amount_fmol": stage_in_amount_0,
        "field_stage_in_increment_fmol": i_in_0,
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
        "field_substep_elapsed_s": np.zeros(1, dtype=np.float64),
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
        "field_baseline_amount_fmol": n_base,
        "field_baseline_grid_fmol": baseline_grid,
        "field_initial_increment_fmol": d0_grid.copy(),
        "field_bc_dirichlet_increment_fmol": bc_dir_inc_fmol,
        "field_port_reference_amount_fmol": port_ref_fmol,
        "field_port_baseline_offset_fmol": port_baseline_offset,
    }
    if box_span is not None:
        layout["field_port_box_size_m"] = box_sizes
        layout["field_port_volume_pL"] = port_vols
        layout["field_port_volume_ratio"] = port_ratios
    return state, layout, c_base_arr


def bind_increment(
    spec,
    declaration: ContinuumFieldDeclaration,
    schedule: TrajectorySchedule,
    inner_layout,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    has_dilute_cap: bool = False,
    initial_port_active=None,
):
    """FR-84 Phase 2d increment-form binding covering all 15 valid combinations of
    `(base_mode, face_flux_readout, has_finite_reservoir)`."""
    if base_mode == "buffered" and has_finite_reservoir:
        raise refusal(
            UNSUPPORTED_FINITE_RESERVOIR_BUFFERED,
            "finite_reservoir box boundary faces are refused on charged/buffered (electrolyte) "
            "continuum grids",
        )
    if base_mode == "buffered":
        if declaration.electrolyte is None:
            raise refusal(
                MISSING_ELECTROLYTE, "Phase 2b buffered binding requires an electrolyte block"
            )
        closure_info = _resolve_grid_closure(spec, declaration)
        _check_phase2b_diffusivity(spec, declaration, closure_info)
    else:
        closure_info = None

    check_init_overlap = (
        declaration.overlap_mode == OVERLAP_DISJOINT
        if base_mode == "buffered"
        else (base_mode == "disjoint")
    )
    state, layout, c_base_arr = _bind_increment_base(
        spec,
        declaration,
        schedule,
        inner_layout,
        check_initial_overlap=check_init_overlap,
        initial_port_active=initial_port_active,
    )

    g = declaration.grid
    nx, ny, nz = g.shape
    n_vox = nx * ny * nz
    s_g = len(declaration.species)
    p_cnt = len(declaration.ports)
    k_st = _max_stencil_size(declaration)
    v_vox = g.voxel_volume_pL

    if base_mode in ("overlapping", "buffered"):
        state["field_stage_volume_scale"] = np.ones(p_cnt, dtype=np.float64)
        state["field_volume_gauge_energy_pJ"] = np.zeros(p_cnt, dtype=np.float64)
        state["field_last_interval_slot_debit_fmol"] = np.zeros(
            (s_g, p_cnt, k_st), dtype=np.float64
        )
        port_mask = np.zeros(spec.execution.extracellular_capacity, dtype=bool)
        port_mask[layout["field_port_outside_slots"]] = True
        layout["field_port_outside_mask"] = port_mask

    if base_mode == "buffered":
        from cells.kinds import proton_buffer
        from cells.laws.reactions import rapid_binding as rb

        layout["field_enforce_disjoint"] = np.asarray(
            declaration.overlap_mode == OVERLAP_DISJOINT, dtype=bool
        )
        m = spec.model
        el = declaration.electrolyte
        species_ids = list(m.species_ids)
        valence_all = np.asarray(m.valence, dtype=np.float64)
        species_valence = np.asarray(
            [valence_all[species_ids.index(sp.identity.id)] for sp in declaration.species],
            dtype=np.float64,
        )
        bg_row = species_ids.index(el.counter_ion)
        bg_valence = float(valence_all[bg_row])
        ext_ref = np.asarray(inner_layout.extracellular_amount_reference, dtype=np.float64)
        bg_init = ext_ref[bg_row, layout["field_port_outside_slots"]]
        if not (np.all(np.isfinite(bg_init)) and np.all(bg_init > 0.0)):
            raise refusal(
                INVALID_COUNTER_ION,
                f"counter_ion {el.counter_ion!r} initial amount on continuum ports must be strictly "
                "positive and finite",
            )

        state["field_counter_ion_restage_delta_fmol"] = np.zeros(p_cnt, dtype=np.float64)
        state["field_counter_ion_restage_delta_comp_fmol"] = np.zeros(p_cnt, dtype=np.float64)
        state["field_max_lj_potential_V"] = np.zeros(1, dtype=np.float64)
        layout["field_species_valence"] = species_valence
        layout["field_counter_ion_row"] = np.asarray(bg_row, dtype=np.int64)
        layout["field_counter_ion_valence"] = np.asarray(bg_valence, dtype=np.float64)
        layout["field_background_ionic_strength_mM"] = np.asarray(
            el.background_ionic_strength_mM, dtype=np.float64
        )
        layout["field_max_liquid_junction_V"] = np.asarray(
            el.max_liquid_junction_V, dtype=np.float64
        )

        grid_ids = [sp.identity.id for sp in declaration.species]
        if closure_info is None:
            layout["field_buf_ligand_grid_idx"] = np.zeros((0,), dtype=np.int64)
            layout["field_buf_binder_grid_idx"] = np.zeros((0,), dtype=np.int64)
            layout["field_unheld_grid_idx"] = np.arange(s_g, dtype=np.int64)
            layout["field_initial_free_u"] = np.zeros((0, n_vox), dtype=np.float64)
            layout["field_bc_free_u"] = np.zeros((0, 3, 2), dtype=np.float64)
            layout["field_bc_forms_mM"] = np.zeros((0, 2, 3, 2), dtype=np.float64)
            layout["field_buf_k_mM"] = np.zeros((0,), dtype=np.float64)
            layout["field_buf_k_on"] = np.zeros((0,), dtype=np.float64)
            layout["field_buf_mu_base_prime"] = np.zeros((0,), dtype=np.float64)
            layout["field_buf_equal_d_xyz"] = np.ones((3,), dtype=bool)
            layout["field_buf_immobile_binders_xyz"] = np.ones((3,), dtype=bool)
            layout["field_buf_is_b4"] = np.asarray(False, dtype=bool)
            layout["field_buf_counts"] = np.zeros((0, 2, 0), dtype=np.float64)
            layout["field_buf_present"] = np.zeros((0, 2), dtype=bool)
            layout["field_buf_log_beta"] = np.zeros((0, 2), dtype=np.float64)
            layout["field_buf_comp_l"] = np.zeros((0, 0), dtype=np.float64)
            layout["field_buf_comp_b"] = np.zeros((0, 0), dtype=np.float64)
            layout["field_buf_margin_vertices"] = np.zeros((0, 0), dtype=np.float64)
            layout["field_buf_step_matrix"] = np.zeros((0, 0), dtype=np.float64)
            layout["field_buf_step_from"] = np.zeros((0,), dtype=np.int64)
            layout["field_buf_step_ligand"] = np.zeros((0,), dtype=np.int64)
            layout["field_buf_step_kon"] = np.zeros((0,), dtype=np.float64)
            layout["field_buf_conservation"] = np.zeros((0, 0), dtype=np.float64)
        else:
            is_general, lig_names, binder_names, closure = closure_info
            lig_idx = np.asarray([grid_ids.index(s) for s in lig_names], dtype=np.int64)
            bind_idx = np.asarray([grid_ids.index(s) for s in binder_names], dtype=np.int64)
            held_set = set(lig_names) | set(binder_names)
            unheld_idx = np.asarray(
                [i for i, s in enumerate(grid_ids) if s not in held_set], dtype=np.int64
            )
            l_g = len(lig_names)
            b_g = len(binder_names)
            if not is_general:
                k_mM = np.asarray(
                    [
                        species_registry.dissociation_constant_mM(spec, r, closure.proton)
                        for r in binder_names
                    ],
                    dtype=np.float64,
                )
                k_on_map = dict(closure.k_on)
                k_on = np.asarray([k_on_map[r] for r in binder_names], dtype=np.float64)
                _, c0_mM = species_registry.standard_potential(spec, closure.proton)
                mu_base_prime = np.asarray(
                    [
                        species_registry.standard_potential(spec, r)[0] - math.log(c0_mM)
                        for r in binder_names
                    ],
                    dtype=np.float64,
                )
                is_b4 = True
                f_g = 2
                counts = np.zeros((b_g, 2, 1), dtype=np.float64)
                present = np.ones((b_g, 2), dtype=bool)
                log_beta = np.zeros((b_g, 2), dtype=np.float64)
                comp_l = np.ones((1, 1), dtype=np.float64)
                comp_b = np.ones((1, b_g), dtype=np.float64)
                margin_vertices = np.zeros((0, 1), dtype=np.float64)
                step_matrix = np.zeros((0, 0), dtype=np.float64)
                step_from = np.zeros((0,), dtype=np.int64)
                step_ligand = np.zeros((0,), dtype=np.int64)
                step_kon = np.zeros((0,), dtype=np.float64)
                conservation = np.zeros((1 + b_g, 0), dtype=np.float64)
            else:
                sub_k_on = tuple((row, rates) for row, rates in closure.k_on if row in binder_names)
                sub_decl = proton_buffer.GeneralDeclaration(
                    lig_names,
                    tuple((pt.outside_node, binder_names) for pt in declaration.ports),
                    sub_k_on,
                    closure.proton if closure.proton in lig_names else None,
                )
                net = proton_buffer._general_network(spec, sub_decl)
                is_b4 = net["path"] == "b4"
                k_mM = (
                    np.exp(-net["log_beta"][:, 1]).astype(np.float64)
                    if is_b4
                    else np.ones((b_g,), dtype=np.float64)
                )
                k_on = np.ones((b_g,), dtype=np.float64)
                mu_base_prime = np.zeros((b_g,), dtype=np.float64)
                counts = np.asarray(net["counts"], dtype=np.float64)
                present = np.asarray(net["present"], dtype=bool)
                log_beta = np.asarray(net["log_beta"], dtype=np.float64)
                f_g = present.shape[1]
                member_1 = np.ones((b_g, 1), dtype=bool)
                _, comp_l_1, comp_b_1 = rb.connected_sets(member_1, counts)
                comp_l = np.asarray(comp_l_1[:, :, 0], dtype=np.float64)
                comp_b = np.asarray(comp_b_1[:, :, 0], dtype=np.float64)
                margin_vertices = np.asarray(net["margin_vertices"], dtype=np.float64)
                step_matrix = np.asarray(net["step_matrix"], dtype=np.float64)
                step_from = np.asarray(net["step_from"], dtype=np.int64)
                step_ligand = np.asarray(net["step_ligand"], dtype=np.int64)
                step_kon = np.asarray(net["step_kon"], dtype=np.float64)
                conservation = np.asarray(net["conservation"], dtype=np.float64)

            diffs_xyz = np.array(
                [sp.diffusivity_m2_per_s for sp in declaration.species], dtype=np.float64
            )
            buf_idx = np.concatenate((lig_idx, bind_idx), axis=0)
            equal_d_xyz = np.ones((3,), dtype=bool)
            immobile_binders_xyz = np.ones((3,), dtype=bool)
            for dim in range(3):
                r_buf = layout["field_r_xyz"][buf_idx, dim]
                if np.all(r_buf == 0.0):
                    equal_d_xyz[dim] = True
                    immobile_binders_xyz[dim] = True
                else:
                    d_buf = diffs_xyz[buf_idx, dim]
                    d_bind = diffs_xyz[bind_idx, dim]
                    equal_d_xyz[dim] = bool(np.all(d_buf == d_buf[0]))
                    immobile_binders_xyz[dim] = bool(np.all(d_bind == 0.0))

            bp = cg.BufferedClosureParams(
                is_general=is_general,
                is_b4=np.asarray(is_b4, dtype=bool),
                lig_idx=lig_idx,
                bind_idx=bind_idx,
                unheld_idx=unheld_idx,
                k_mM=k_mM,
                k_on=k_on,
                mu_base_prime=mu_base_prime,
                counts=counts,
                present=present,
                log_beta=log_beta,
                comp_l=comp_l,
                comp_b=comp_b,
                margin_vertices=margin_vertices,
                step_matrix=step_matrix,
                step_from=step_from,
                step_ligand=step_ligand,
                step_kon=step_kon,
                conservation=conservation,
            )
            n0_grid = (
                layout["field_baseline_amount_fmol"][:, None, None, None]
                + state["field_amount_increment_fmol"]
            )
            n0_flat = n0_grid.reshape((s_g, n_vox))
            u0_flat, _, _, ok_vox0 = cg.solve_buffered_equilibrium(
                n0_flat[lig_idx] / v_vox, n0_flat[bind_idx] / v_vox, bp, xp=np
            )
            if not bool(np.all(ok_vox0)):
                raise refusal(
                    BUFFERED_VOXEL_CLOSURE,
                    "initial continuum voxel grid fails rapid-binding equilibrium / joint-margin t* > 0",
                )

            bc_kind = layout["field_bc_kind"]
            bc_dir_mM = layout["field_bc_dirichlet_mM"]
            bc_free_u = np.zeros((l_g, 3, 2), dtype=np.float64)
            bc_forms_mM = np.ones((b_g, f_g, 3, 2), dtype=np.float64)
            for dim in range(3):
                for end in range(2):
                    if int(bc_kind[dim, end]) == cg.BC_DIRICHLET:
                        u_bc, _, forms_bc, ok_bc = cg.solve_buffered_equilibrium(
                            bc_dir_mM[lig_idx, dim, end : end + 1],
                            bc_dir_mM[bind_idx, dim, end : end + 1],
                            bp,
                            xp=np,
                        )
                        if not (
                            bool(np.all(ok_bc))
                            and bool(np.all(np.isfinite(forms_bc)))
                            and bool(np.all(forms_bc[:, 0, 0] > 0.0))
                        ):
                            raise refusal(
                                BUFFERED_VOXEL_CLOSURE,
                                f"dirichlet boundary ({FACE_KEYS[2 * dim + end]}) fails "
                                "rapid-binding equilibrium / joint-margin t* > 0",
                            )
                        bc_free_u[:, dim, end] = u_bc[:, 0]
                        bc_forms_mM[:, :, dim, end] = forms_bc[:, :, 0]

            v_port_0 = (
                layout["field_port_volume_pL"][None, :]
                if "field_port_volume_pL" in layout
                else v_vox
            )
            c_sample_tot_0 = state["field_stage_in_amount_fmol"] / v_port_0
            if initial_port_active is not None:
                c_vox0 = n0_flat[:, :1] / v_vox
                c_eval_0 = np.where(initial_port_active[None, :], c_sample_tot_0, c_vox0)
            else:
                c_eval_0 = c_sample_tot_0
            _, x_s0, forms_s0, ok_s0 = cg.solve_buffered_equilibrium(
                c_eval_0[lig_idx], c_eval_0[bind_idx], bp, xp=np
            )
            c_sample_free_0 = c_eval_0.copy()
            c_sample_free_0[lig_idx] = x_s0
            c_sample_free_0[bind_idx] = forms_s0[:, 0, :]
            if initial_port_active is not None:
                ok_ports = bool(np.all(np.where(initial_port_active, ok_s0, True)))
                pos_ports = bool(
                    np.all(
                        np.where(
                            initial_port_active[None, :],
                            np.isfinite(c_sample_free_0) & (c_sample_free_0 > 0.0),
                            True,
                        )
                    )
                )
                if not (ok_ports and pos_ports):
                    raise refusal(
                        BUFFERED_VOXEL_CLOSURE,
                        "initial sampled continuum port composition fails rapid-binding equilibrium",
                    )
                c_sample_free_0 = np.where(initial_port_active[None, :], c_sample_free_0, 0.0)
            else:
                if not (
                    bool(np.all(ok_s0))
                    and bool(np.all(np.isfinite(c_sample_free_0)))
                    and bool(np.all(c_sample_free_0 > 0.0))
                ):
                    raise refusal(
                        BUFFERED_VOXEL_CLOSURE,
                        "initial sampled continuum port composition fails rapid-binding equilibrium",
                    )
            state["field_sampled_concentration_mM"] = c_sample_free_0
            state["field_post_exchange_concentration_mM"] = c_sample_free_0.copy()

            layout["field_buf_ligand_grid_idx"] = lig_idx
            layout["field_buf_binder_grid_idx"] = bind_idx
            layout["field_unheld_grid_idx"] = unheld_idx
            layout["field_initial_free_u"] = u0_flat.astype(np.float64)
            layout["field_bc_free_u"] = bc_free_u
            layout["field_bc_forms_mM"] = bc_forms_mM
            layout["field_buf_k_mM"] = k_mM
            layout["field_buf_k_on"] = k_on
            layout["field_buf_mu_base_prime"] = mu_base_prime
            layout["field_buf_equal_d_xyz"] = equal_d_xyz
            layout["field_buf_immobile_binders_xyz"] = immobile_binders_xyz
            layout["field_buf_is_b4"] = np.asarray(is_b4, dtype=bool)
            layout["field_buf_counts"] = counts
            layout["field_buf_present"] = present
            layout["field_buf_log_beta"] = log_beta
            layout["field_buf_comp_l"] = comp_l
            layout["field_buf_comp_b"] = comp_b
            layout["field_buf_margin_vertices"] = margin_vertices
            layout["field_buf_step_matrix"] = step_matrix
            layout["field_buf_step_from"] = step_from
            layout["field_buf_step_ligand"] = step_ligand
            layout["field_buf_step_kon"] = step_kon
            layout["field_buf_conservation"] = conservation

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        state["field_last_interval_plane_transfer_x_fmol"] = np.zeros(
            (s_g, nx + 1), dtype=np.float64
        )
        state["field_last_interval_plane_transfer_y_fmol"] = np.zeros(
            (s_g, ny + 1), dtype=np.float64
        )
        state["field_last_interval_plane_transfer_z_fmol"] = np.zeros(
            (s_g, nz + 1), dtype=np.float64
        )
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        state["field_last_interval_face_transfer_x_fmol"] = np.zeros(
            (s_g, nz, ny, nx + 1), dtype=np.float64
        )
        state["field_last_interval_face_transfer_y_fmol"] = np.zeros(
            (s_g, nz, ny + 1, nx), dtype=np.float64
        )
        state["field_last_interval_face_transfer_z_fmol"] = np.zeros(
            (s_g, nz + 1, ny, nx), dtype=np.float64
        )

    if has_finite_reservoir:
        dt = float(spec.execution.dt)
        k_exch = declaration.ports[0].exchange_interval_steps
        dt_exch = dt * k_exch
        bc_kind = layout["field_bc_kind"]
        res_indices = []
        res_vols = []
        res_init_cols = []
        bc_res_vol_3x2 = np.ones((3, 2), dtype=np.float64)
        bc_res_base_inc = np.zeros((s_g, 3, 2), dtype=np.float64)
        for face_idx, bc in enumerate(g.boundaries):
            dim, end = divmod(face_idx, 2)
            if bc.kind == "finite_reservoir":
                res_indices.append(face_idx)
                res_vols.append(float(bc.volume_pL))
                bc_res_vol_3x2[dim, end] = float(bc.volume_pL)
                conc_map = dict(bc.concentrations_mM)
                col = np.array(
                    [float(bc.volume_pL) * conc_map[sp.identity.id] for sp in declaration.species],
                    dtype=np.float64,
                )
                res_init_cols.append(col)
                for s_i, sp in enumerate(declaration.species):
                    bc_res_base_inc[s_i, dim, end] = v_vox * (
                        conc_map[sp.identity.id] - c_base_arr[s_i]
                    )

        res_face_indices = np.asarray(res_indices, dtype=np.int64)
        res_volume_pL = np.asarray(res_vols, dtype=np.float64)
        res_init_fmol = np.stack(res_init_cols, axis=1).astype(np.float64)
        if not (np.all(np.isfinite(res_init_fmol)) and np.all(res_init_fmol > 0.0)):
            raise refusal(
                INVALID_GRID,
                "finite_reservoir initial inventory must be strictly positive and finite",
            )

        diffs_xyz = np.array([s.diffusivity_m2_per_s for s in declaration.species], dtype=np.float64)
        axis_taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
        m_faces = (ny * nz, nx * nz, nx * ny)
        res_factors = []
        for dim, axis_name in enumerate(("x", "y", "z")):
            try:
                rfac = cg.precompute_adi_axis_reservoir(
                    g.shape[dim],
                    int(bc_kind[dim, 0]),
                    int(bc_kind[dim, 1]),
                    diffs_xyz[:, dim],
                    g.spacing_m[dim],
                    axis_taus[dim],
                    m_faces[dim],
                    v_vox,
                    float(bc_res_vol_3x2[dim, 0]),
                    float(bc_res_vol_3x2[dim, 1]),
                )
            except ValueError as exc:
                raise refusal(STIFF_SUBSTEPS, f"axis {axis_name}: {exc}") from exc
            res_factors.append(rfac)
        rx, ry, rz = res_factors
        fx, fy, fz = rx.axis, ry.axis, rz.axis

        state["field_reservoir_amount_fmol"] = res_init_fmol.copy()
        state["field_reservoir_amount_increment_fmol"] = np.zeros_like(res_init_fmol)
        layout["field_substeps_xyz"] = np.array([fx.substeps, fy.substeps, fz.substeps], dtype=np.int64)
        layout["field_r_xyz"] = np.stack([fx.r_int, fy.r_int, fz.r_int], axis=1).astype(np.float64)
        for tag, rfac in (("x", rx), ("y", ry), ("z", rz)):
            ax = rfac.axis
            layout[f"field_thomas_{tag}_cp"] = ax.cp
            layout[f"field_thomas_{tag}_inv_d"] = ax.inv_d
            layout[f"field_thomas_{tag}_sm_z"] = ax.sm_z
            layout[f"field_thomas_{tag}_sm_v0"] = ax.sm_v0
            layout[f"field_thomas_{tag}_sm_vn"] = ax.sm_vn
            layout[f"field_thomas_{tag}_sm_inv_denom"] = ax.sm_inv_denom
            layout[f"field_thomas_{tag}_sub_neg"] = ax.sub_neg
            layout[f"field_res_{tag}_z_low"] = rfac.res_z_low
            layout[f"field_res_{tag}_z_high"] = rfac.res_z_high
            layout[f"field_res_{tag}_inv_s00"] = rfac.inv_s00
            layout[f"field_res_{tag}_inv_s01"] = rfac.inv_s01
            layout[f"field_res_{tag}_inv_s10"] = rfac.inv_s10
            layout[f"field_res_{tag}_inv_s11"] = rfac.inv_s11
        layout["field_reservoir_face_indices"] = res_face_indices
        layout["field_reservoir_volume_pL"] = res_volume_pL
        layout["field_reservoir_initial_amount_fmol"] = res_init_fmol.copy()
        layout["field_bc_reservoir_volume_pL"] = bc_res_vol_3x2
        layout["field_bc_reservoir_base_increment_fmol"] = bc_res_base_inc

    if has_dilute_cap:
        _bind_dilute_cap_layout(layout, spec, declaration, allow_empty=False)

    return state, layout


def apply_event_increment(state, control, p, *, base_mode: str, box_span_xyz=None, xp):
    """Increment-form start-of-interval event across disjoint, overlapping, and buffered modes.

    Samples increments directly without bulk baseline rounding, assigns `extracellular_amount_increment`
    and `field_stage_in_increment_fmol` directly to target `i_in` (never `inc_prev + (i_in - inc_prev)`),
    inserts `jax.lax.optimization_barrier` on `(sigma - 1.0) * n_base_port` in JAX mode, and books exact
    change-scale restage energy via `ideal_dF_increment_change_pJ` (plus buffered speciation & counter-ion).
    """
    _, nz, ny, nx = state.field_amount_increment_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    n_base = p.field_baseline_amount_fmol
    ref_sp = p.field_port_reference_amount_fmol

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        pos_ok = xp.all(xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        pos_ok = xp.all(
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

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
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )

    if base_mode == "disjoint":
        disjoint_ok = ~cg.footprints_overlap(idx, w, xp=xp)
        sigma_ok = xp.asarray(True)
        safe_sigma = None
        delta_samp = cg.sample_ports_increment(state.field_amount_increment_fmol, idx, w, xp=xp)
        delta_samp_port = delta_samp if rho is None else (rho[None, :] * delta_samp)
        i_in = p.field_port_baseline_offset_fmol + delta_samp_port
        n_in_from_ref = ref_sp + i_in
        c_tot_in = (n_base[:, None] + delta_samp) / v_vox
        sample_ok = (
            xp.all(cg._increment_pos_ok(n_base[:, None], delta_samp, xp=xp))
            & xp.all(cg._increment_pos_ok(ref_sp, i_in, xp=xp))
            & xp.all(xp.isfinite(c_tot_in) & (c_tot_in > 0.0))
        )
        c_sample = xp.where(xp.isfinite(c_tot_in) & (c_tot_in > 0.0), c_tot_in, 1.0)
    else:
        disjoint_ok = (
            _disjoint_ok_if_enforced(p.field_enforce_disjoint, idx, w, xp=xp)
            if base_mode == "buffered"
            else xp.asarray(True)
        )
        sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=xp)
        sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        n_in_samp, delta_samp = cg.sample_ports_partitioned_increment(
            state.field_amount_increment_fmol, n_base, idx, w, safe_sigma, volume_ratios=rho, xp=xp
        )
        if rho is None:
            shift_base = (safe_sigma[None, :] - 1.0) * n_base[:, None]
            if xp is not np:
                import jax

                shift_base = jax.lax.optimization_barrier(shift_base)
            i_in_overlap = (
                shift_base + p.field_port_baseline_offset_fmol
            ) + safe_sigma[None, :] * delta_samp
            i_in_unit = p.field_port_baseline_offset_fmol + delta_samp
        else:
            n_base_port = rho[None, :] * n_base[:, None]
            shift_base = (safe_sigma[None, :] - 1.0) * n_base_port
            if xp is not np:
                import jax

                shift_base = jax.lax.optimization_barrier(shift_base)
            scale_d = (safe_sigma * rho)[None, :]
            delta_samp_port = rho[None, :] * delta_samp
            i_in_overlap = (shift_base + p.field_port_baseline_offset_fmol) + scale_d * delta_samp
            i_in_unit = p.field_port_baseline_offset_fmol + delta_samp_port
        i_in = xp.where(safe_sigma[None, :] == 1.0, i_in_unit, i_in_overlap)
        n_in_from_ref = ref_sp + i_in
        c_tot_in = (n_base[:, None] + delta_samp) / v_vox
        sample_ok = (
            xp.all(cg._increment_pos_ok(n_base[:, None], delta_samp, xp=xp))
            & xp.all(xp.isfinite(n_in_samp) & (n_in_samp > 0.0))
            & xp.all(cg._increment_pos_ok(ref_sp, i_in, xp=xp))
            & xp.all(xp.isfinite(c_tot_in) & (c_tot_in > 0.0))
        )
        safe_c_tot_in = xp.where(xp.isfinite(c_tot_in) & (c_tot_in > 0.0), c_tot_in, 1.0)
        if base_mode == "buffered":
            bp = _closure_params_from_layout(p)
            b_g = bp.bind_idx.shape[0]
            if b_g > 0:
                _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
                    cg._gather_rows(safe_c_tot_in, bp.lig_idx, xp=xp),
                    cg._gather_rows(safe_c_tot_in, bp.bind_idx, xp=xp),
                    bp,
                    xp=xp,
                )
                c_sample = cg._place_rows(safe_c_tot_in, bp.lig_idx, x_in_free, xp=xp)
                c_sample = cg._place_rows(c_sample, bp.bind_idx, forms_in_free[:, 0, :], xp=xp)
                sample_ok = (
                    sample_ok & xp.all(ok_samp_eq) & xp.all(xp.isfinite(c_sample) & (c_sample > 0.0))
                )
            else:
                c_sample = safe_c_tot_in
        else:
            c_sample = safe_c_tot_in

    inc_prev = _gather_species_port(
        state.extracellular_amount_increment,
        p.field_species_rows,
        p.field_port_outside_slots,
        xp=xp,
    )
    prev_ok = xp.all(cg._increment_pos_ok(ref_sp, inc_prev, xp=xp))
    safe_inc_prev = xp.where(cg._increment_pos_ok(ref_sp, inc_prev, xp=xp), inc_prev, 0.0)
    safe_i_in = xp.where(cg._increment_pos_ok(ref_sp, i_in, xp=xp), i_in, 0.0)
    dn_hi, dn_lo = two_sum(safe_i_in, -safe_inc_prev, xp=xp)
    dn = dn_hi
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_hi, dn_lo),
        xp=xp,
    )
    restage_nonzero = dn != 0.0

    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_increment_change_pJ(ref_sp, safe_inc_prev, safe_i_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_increment_change_magnitude_pJ(
            ref_sp, safe_inc_prev, safe_i_in, v_port, p.temperature, xp=xp
        ),
        0.0,
    )

    # Direct restage target assignment (never prev + (target - prev))
    ext_inc_new = _set_species_port(
        state.extracellular_amount_increment,
        safe_i_in,
        p.field_species_rows,
        p.field_port_outside_slots,
        xp=xp,
    )
    extra_updates = {}
    if safe_sigma is not None:
        extra_updates["field_stage_volume_scale"] = safe_sigma

    if base_mode == "buffered":
        z_dn_p = species_sum(p.field_species_valence[:, None] * dn_hi, xp=xp) + species_sum(
            p.field_species_valence[:, None] * dn_lo, xp=xp
        )
        dn_bg = xp.where(z_dn_p != 0.0, -z_dn_p / p.field_counter_ion_valence, 0.0)
        ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        inc_bg = state.extracellular_amount_increment[
            p.field_counter_ion_row, p.field_port_outside_slots
        ]
        inc_bg_target = inc_bg + dn_bg
        bg_ok = (
            xp.all(cg._increment_pos_ok(ref_bg, inc_bg, xp=xp))
            & xp.all(xp.isfinite(dn_bg))
            & xp.all(cg._increment_pos_ok(ref_bg, inc_bg_target, xp=xp))
        )
        safe_inc_bg = xp.where(cg._increment_pos_ok(ref_bg, inc_bg, xp=xp), inc_bg, 0.0)
        safe_inc_bg_t = xp.where(
            cg._increment_pos_ok(ref_bg, inc_bg_target, xp=xp), inc_bg_target, 0.0
        )
        dn_bg_hi, dn_bg_lo = two_sum(safe_inc_bg_t, -safe_inc_bg, xp=xp)
        restage_bg_hi, restage_bg_lo = pair_add(
            (
                state.field_counter_ion_restage_delta_fmol,
                state.field_counter_ion_restage_delta_comp_fmol,
            ),
            (dn_bg_hi, dn_bg_lo),
            xp=xp,
        )
        bg_nz = dn_bg != 0.0
        df_restage_bg = xp.where(
            bg_nz,
            cg.ideal_dF_increment_change_pJ(
                ref_bg, safe_inc_bg, safe_inc_bg_t, v_port, p.temperature, xp=xp
            ),
            0.0,
        )
        mag_restage_bg = xp.where(
            bg_nz,
            cg.ideal_dF_increment_change_magnitude_pJ(
                ref_bg, safe_inc_bg, safe_inc_bg_t, v_port, p.temperature, xp=xp
            ),
            0.0,
        )
        if b_g > 0:
            dn_l = cg._gather_rows(dn, bp.lig_idx, xp=xp)
            dn_b = cg._gather_rows(dn, bp.bind_idx, xp=xp)
            buf_changed = xp.any(dn_l != 0.0, axis=0) | xp.any(dn_b != 0.0, axis=0)
            n_prev_safe = ref_sp + safe_inc_prev
            n_in_safe = ref_sp + safe_i_in
            n_l_prev = cg._gather_rows(n_prev_safe, bp.lig_idx, xp=xp)
            n_l_in = cg._gather_rows(n_in_safe, bp.lig_idx, xp=xp)
            n_b_prev = cg._gather_rows(n_prev_safe, bp.bind_idx, xp=xp)
            n_b_in = cg._gather_rows(n_in_safe, bp.bind_idx, xp=xp)
            u_p0, _, _, ok_p0 = cg.solve_buffered_equilibrium(
                n_l_prev / v_port, n_b_prev / v_port, bp, xp=xp
            )
            u_i0, _, _, ok_i0 = cg.solve_buffered_equilibrium(
                n_l_in / v_port, n_b_in / v_port, bp, xp=xp
            )
            d_sc_p, ok_sc_r = cg.buffered_speciation_change_increment_pJ(
                u_p0, u_i0, n_l_prev, dn_l, n_b_prev, dn_b, v_port, p.temperature, bp, xp=xp
            )
            df_v1_base_p = (1e-3 * R * p.temperature) * species_sum(
                dn_b * bp.mu_base_prime[:, None], xp=xp
            )
            df_sc_tot_p = xp.where(buf_changed, d_sc_p + df_v1_base_p, 0.0)
            mag_sc_tot_p = xp.where(buf_changed, xp.abs(d_sc_p) + xp.abs(df_v1_base_p), 0.0)
            buf_restage_ok = xp.all(
                xp.where(buf_changed, ok_p0 & ok_i0 & ok_sc_r & xp.isfinite(df_sc_tot_p), True)
            )
        else:
            df_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
            mag_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
            buf_restage_ok = xp.asarray(True)

        restage_ok = (
            xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
            & xp.all(xp.isfinite(df_restage_bg) & xp.isfinite(mag_restage_bg))
            & buf_restage_ok
        )
        df_restage_p = species_sum(df_restage_sp, xp=xp) + df_restage_bg + df_sc_tot_p
        mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
        extra_mag = entity_sum(mag_restage_bg + mag_sc_tot_p, axis=None, xp=xp)
        if xp is np:
            mag_restage_s = mag_restage_s.copy()
            mag_restage_s[0] = mag_restage_s[0] + extra_mag
        else:
            mag_restage_s = mag_restage_s.at[0].add(extra_mag)
        ext_inc_new = _set_row_port(
            ext_inc_new,
            safe_inc_bg_t,
            p.field_counter_ion_row,
            p.field_port_outside_slots,
            xp=xp,
        )
        extra_updates["field_counter_ion_restage_delta_fmol"] = restage_bg_hi
        extra_updates["field_counter_ion_restage_delta_comp_fmol"] = restage_bg_lo
    else:
        bg_ok = xp.asarray(True)
        restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
        df_restage_p = species_sum(df_restage_sp, xp=xp)
        mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)

    safe_stage_in_amount = xp.where(cg._increment_pos_ok(ref_sp, i_in, xp=xp), n_in_from_ref, 1.0)
    staged = state._replace(
        extracellular_amount_increment=ext_inc_new,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=safe_stage_in_amount,
        field_stage_in_increment_fmol=safe_i_in,
        field_sampled_concentration_mM=c_sample,
        field_interval_sample_time_s=xp.full((p_cnt,), t_k, dtype=xp.float64),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
        **extra_updates,
    )

    grid_ok = xp.all(
        cg._increment_pos_ok(
            n_base[:, None, None, None], state.field_amount_increment_fmol, xp=xp
        )
    )
    start_ok = disjoint_ok & sigma_ok & sample_ok & prev_ok & bg_ok & restage_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(state, idx, w, n_vox, p, xp=xp)
    valid = (
        clock_ok
        & xp.where(elapsed == 0.0, pos_ok, True)
        & grid_ok
        & xp.where(at_start, start_ok, True)
    )
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_increment(
    state,
    n_now,
    pending,
    base_valid,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    xp,
):
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    n_base = p.field_baseline_amount_fmol
    nb4 = n_base[:, None, None, None]
    ds = pending
    updates = {}

    if base_mode == "buffered":
        bp = _closure_params_from_layout(p)
        b_g = bp.bind_idx.shape[0]
        sigma = state.field_stage_volume_scale
        sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_now = xp.where(xp.isfinite(n_now) & (n_now > 0.0), n_now, 1.0)
        c_tot_post = safe_now / (safe_sigma[None, :] * v_port)
        if b_g > 0:
            _, x_post, forms_post, ok_post_eq = cg.solve_buffered_equilibrium(
                cg._gather_rows(c_tot_post, bp.lig_idx, xp=xp),
                cg._gather_rows(c_tot_post, bp.bind_idx, xp=xp),
                bp,
                xp=xp,
            )
            c_post = cg._place_rows(c_tot_post, bp.lig_idx, x_post, xp=xp)
            c_post = cg._place_rows(c_post, bp.bind_idx, forms_post[:, 0, :], xp=xp)
            c_post_ok = xp.all(ok_post_eq) & xp.all(xp.isfinite(c_post) & (c_post > 0.0))
        else:
            c_post = c_tot_post
            c_post_ok = xp.all(xp.isfinite(c_post) & (c_post > 0.0))

        d_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
            cg.unstage_ports_buffered_increment(
                state.field_amount_increment_fmol,
                n_base,
                state.field_anchored_voxels,
                state.field_anchored_weights,
                safe_sigma,
                state.field_stage_in_amount_fmol,
                ds,
                v_vox,
                p.temperature,
                bp,
                volume_ratios=rho,
                xp=xp,
            )
        )
        if face_flux_readout == FACE_FLUX_NONE:
            d_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = (
                cg.adi_cn_3d_step_buffered_increment(d_exch, p, p.temperature, bp, xp=xp)
            )
            fluxes = (None, None, None)
        else:
            d_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, fluxes, ok_diff = (
                cg.adi_cn_3d_step_buffered_readout_increment(
                    d_exch, p, p.temperature, bp, face_flux_readout=face_flux_readout, xp=xp
                )
            )

        dt_exch = p.field_dt_s * p.field_exchange_interval_steps.astype(xp.float64)
        _, ok_lag_exch = cg.buffered_voxel_lag_check(
            nb4 + d_exch,
            (d_exch - state.field_amount_increment_fmol) / dt_exch,
            v_vox,
            bp,
            xp=xp,
        )
        _, ok_lag_next = cg.buffered_voxel_lag_check(
            nb4 + d_next,
            (d_next - d_exch) / dt_exch,
            v_vox,
            bp,
            extra_rate_amounts_per_s=(d_next - state.field_amount_increment_fmol) / dt_exch,
            xp=xp,
        )
        lj_v = cg.liquid_junction_potential_V(
            d_next,
            p.field_initial_increment_fmol,
            p.field_species_valence,
            v_vox,
            p.temperature,
            p.field_background_ionic_strength_mM,
            xp=xp,
        )
        lj_ok = xp.isfinite(lj_v) & (lj_v >= 0.0) & (lj_v <= p.field_max_liquid_junction_V)
        max_lj_next = xp.maximum(
            state.field_max_lj_potential_V, xp.where(xp.isfinite(lj_v), lj_v, xp.inf)
        )
        df_vol_gauge_p, _, ok_vol_gauge = cg.volume_gauge_bridge_diff_increment_pJ(
            state.field_stage_in_amount_fmol,
            ds,
            safe_sigma,
            v_port,
            p.temperature,
            bp,
            xp=xp,
        )
        vol_gauge_ok = xp.all(ok_vol_gauge) & xp.all(xp.isfinite(df_vol_gauge_p))
        valid = (
            base_valid
            & sigma_ok
            & c_post_ok
            & ok_exch
            & ok_diff
            & ok_lag_exch
            & ok_lag_next
            & lj_ok
            & vol_gauge_ok
        )
        updates["field_volume_gauge_energy_pJ"] = state.field_volume_gauge_energy_pJ + df_vol_gauge_p
        updates["field_last_interval_slot_debit_fmol"] = slot_debit
        updates["field_max_lj_potential_V"] = max_lj_next
    elif base_mode == "overlapping":
        sigma = state.field_stage_volume_scale
        sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        c_post = n_now / (safe_sigma[None, :] * v_port)
        d_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
            cg.unstage_ports_overlapping_increment(
                state.field_amount_increment_fmol,
                n_base,
                state.field_anchored_voxels,
                state.field_anchored_weights,
                sigma,
                state.field_stage_in_amount_fmol,
                ds,
                v_vox,
                p.temperature,
                volume_ratios=rho,
                xp=xp,
            )
        )
        res_inc_in = state.field_reservoir_amount_increment_fmol if has_finite_reservoir else None
        res_ref_in = p.field_reservoir_initial_amount_fmol if has_finite_reservoir else None
        d_next, res_inc_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, fluxes, ok_diff = (
            cg.adi_cn_3d_step_phase2c_increment(
                d_exch,
                res_inc_in,
                p,
                p.temperature,
                has_reservoirs=has_finite_reservoir,
                face_flux_readout=face_flux_readout,
                res_ref=res_ref_in,
                xp=xp,
            )
        )
        rt = 1e-3 * R * p.temperature
        df_vol_gauge_p = rt * species_sum(ds, xp=xp) * xp.log(safe_sigma)
        vol_gauge_ok = xp.all(xp.isfinite(df_vol_gauge_p)) & xp.all(
            xp.isfinite(c_post) & (c_post > 0.0)
        )
        valid = base_valid & sigma_ok & ok_exch & ok_diff & vol_gauge_ok
        updates["field_volume_gauge_energy_pJ"] = state.field_volume_gauge_energy_pJ + df_vol_gauge_p
        updates["field_last_interval_slot_debit_fmol"] = slot_debit
        if has_finite_reservoir:
            updates["field_reservoir_amount_increment_fmol"] = res_inc_next
            updates["field_reservoir_amount_fmol"] = p.field_reservoir_initial_amount_fmol + res_inc_next
    else:  # disjoint
        c_post = n_now / v_port
        d_exch, q_stencil_p, df_stage_p, mag_stage_s, ok_exch = cg.unstage_ports_increment(
            state.field_amount_increment_fmol,
            n_base,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            state.field_stage_in_amount_fmol,
            ds,
            v_vox,
            p.temperature,
            volume_ratios=rho,
            xp=xp,
        )
        res_inc_in = state.field_reservoir_amount_increment_fmol if has_finite_reservoir else None
        res_ref_in = p.field_reservoir_initial_amount_fmol if has_finite_reservoir else None
        d_next, res_inc_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, fluxes, ok_diff = (
            cg.adi_cn_3d_step_phase2c_increment(
                d_exch,
                res_inc_in,
                p,
                p.temperature,
                has_reservoirs=has_finite_reservoir,
                face_flux_readout=face_flux_readout,
                res_ref=res_ref_in,
                xp=xp,
            )
        )
        valid = base_valid & ok_exch & ok_diff
        if has_finite_reservoir:
            updates["field_reservoir_amount_increment_fmol"] = res_inc_next
            updates["field_reservoir_amount_fmol"] = p.field_reservoir_initial_amount_fmol + res_inc_next

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        updates["field_last_interval_plane_transfer_x_fmol"] = fluxes[0]
        updates["field_last_interval_plane_transfer_y_fmol"] = fluxes[1]
        updates["field_last_interval_plane_transfer_z_fmol"] = fluxes[2]
        valid = (
            valid
            & xp.all(xp.isfinite(fluxes[0]))
            & xp.all(xp.isfinite(fluxes[1]))
            & xp.all(xp.isfinite(fluxes[2]))
        )
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        updates["field_last_interval_face_transfer_x_fmol"] = fluxes[0]
        updates["field_last_interval_face_transfer_y_fmol"] = fluxes[1]
        updates["field_last_interval_face_transfer_z_fmol"] = fluxes[2]
        valid = (
            valid
            & xp.all(xp.isfinite(fluxes[0]))
            & xp.all(xp.isfinite(fluxes[1]))
            & xp.all(xp.isfinite(fluxes[2]))
        )

    nxt = state._replace(
        field_amount_increment_fmol=d_next,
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        **updates,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_increment(
    state,
    h,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    xp,
):
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = p.field_port_reference_amount_fmol
    inc_now = _gather_species_port(
        state.extracellular_amount_increment,
        p.field_species_rows,
        p.field_port_outside_slots,
        xp=xp,
    )
    now_ok = xp.all(cg._increment_pos_ok(ref_sp, inc_now, xp=xp))
    n_now = ref_sp + inc_now
    base_valid = step_ok & phase_ok & now_ok
    if base_mode == "buffered":
        ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        inc_bg = state.extracellular_amount_increment[
            p.field_counter_ion_row, p.field_port_outside_slots
        ]
        base_valid = base_valid & xp.all(cg._increment_pos_ok(ref_bg, inc_bg, xp=xp))
    # Pure increment-scale pending transfer (never forms ref_sp + inc_now subtraction)
    pending = state.field_stage_in_increment_fmol - inc_now
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_increment(
                state,
                n_now,
                pending,
                base_valid,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                xp=np,
            )
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_increment(
            args[0],
            args[1],
            args[2],
            args[3],
            p,
            base_mode=base_mode,
            face_flux_readout=face_flux_readout,
            has_finite_reservoir=has_finite_reservoir,
            xp=xp,
        ),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_increment(
    state,
    h,
    control,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    xp,
):
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_increment(
                state,
                h,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                xp=np,
            )
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_increment(
            s,
            h,
            p,
            base_mode=base_mode,
            face_flux_readout=face_flux_readout,
            has_finite_reservoir=has_finite_reservoir,
            xp=xp,
        ),
        state,
    )


def own_valid_increment(
    state,
    p,
    *,
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    check_voxels: bool,
    xp,
):
    _, nz, ny, nx = state.field_amount_increment_fmol.shape
    n_vox = nx * ny * nz
    nb4 = p.field_baseline_amount_fmol[:, None, None, None]
    ok = xp.all(cg._increment_pos_ok(nb4, state.field_amount_increment_fmol, xp=xp))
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
        "field_restage_delta_comp_fmol",
        "field_restage_free_energy_pJ",
        "field_stage_inner_energy_pJ",
        "field_interval_uptake_fmol",
        "field_last_interval_uptake_fmol",
        "field_debited_fmol",
        "field_interval_sample_time_s",
    ):
        ok &= xp.all(xp.isfinite(getattr(state, name)))
    for name in ("field_sampled_concentration_mM", "field_post_exchange_concentration_mM"):
        arr = getattr(state, name)
        ok &= xp.all(xp.isfinite(arr) & (arr > 0.0))

    # Staging increment & exact sync check vs field_stage_in_amount_fmol
    n_stage_expected = p.field_port_reference_amount_fmol + state.field_stage_in_increment_fmol
    ok &= (
        xp.all(
            cg._increment_pos_ok(
                p.field_port_reference_amount_fmol,
                state.field_stage_in_increment_fmol,
                xp=xp,
            )
        )
        & xp.all(
            xp.isfinite(state.field_stage_in_amount_fmol) & (state.field_stage_in_amount_fmol > 0.0)
        )
        & xp.all(
            xp.abs(state.field_stage_in_amount_fmol - n_stage_expected)
            <= 4.0 * np.finfo(float).eps * xp.maximum(xp.abs(n_stage_expected), 1e-300)
        )
    )

    ok &= xp.all(
        xp.isfinite(state.field_energy_magnitude_pJ) & (state.field_energy_magnitude_pJ >= 0.0)
    )
    ok &= xp.all((state.field_anchored_voxels >= 0) & (state.field_anchored_voxels < n_vox))
    w = state.field_anchored_weights
    w_sum = entity_sum(w, axis=1, xp=xp)
    ok &= xp.all(xp.isfinite(w) & (w >= 0.0)) & xp.all(
        xp.abs(w_sum - 1.0) <= WEIGHT_SUM_ULPS * np.finfo(float).eps
    )
    ok &= xp.all(state.field_step_count >= 0) & xp.all(state.field_half_phase == 0)
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(state.field_step_count[0], p.field_dt_s, xp=xp)
    ok &= xp.isfinite(elapsed) & (elapsed >= 0.0) & (elapsed < tick_span)

    if base_mode in ("overlapping", "buffered"):
        sigma = state.field_stage_volume_scale
        ok &= xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        ok &= xp.all(xp.isfinite(state.field_volume_gauge_energy_pJ))
        ok &= xp.all(xp.isfinite(state.field_last_interval_slot_debit_fmol))

    if base_mode == "buffered":
        ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_fmol))
        ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_comp_fmol))
        ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        inc_bg = state.extracellular_amount_increment[
            p.field_counter_ion_row, p.field_port_outside_slots
        ]
        ok &= xp.all(cg._increment_pos_ok(ref_bg, inc_bg, xp=xp))
        lj_rec = state.field_max_lj_potential_V
        ok &= xp.all(
            xp.isfinite(lj_rec) & (lj_rec >= 0.0) & (lj_rec <= p.field_max_liquid_junction_V)
        )
        lj_now = cg.liquid_junction_potential_V(
            state.field_amount_increment_fmol,
            p.field_initial_increment_fmol,
            p.field_species_valence,
            p.field_voxel_volume_pL,
            p.temperature,
            p.field_background_ionic_strength_mM,
            xp=xp,
        )
        ok &= xp.isfinite(lj_now) & (lj_now >= 0.0) & (lj_now <= p.field_max_liquid_junction_V)
        if check_voxels:
            bp = _closure_params_from_layout(p)
            if bp.bind_idx.shape[0] > 0:
                s_g = state.field_amount_increment_fmol.shape[0]
                flat = (nb4 + state.field_amount_increment_fmol).reshape((s_g, -1))
                _, _, _, ok_vox = cg.solve_buffered_equilibrium(
                    cg._gather_rows(flat, bp.lig_idx, xp=xp) / p.field_voxel_volume_pL,
                    cg._gather_rows(flat, bp.bind_idx, xp=xp) / p.field_voxel_volume_pL,
                    bp,
                    xp=xp,
                )
                ok &= xp.all(ok_vox)

    ok &= own_valid_phase2c(
        state,
        p,
        face_flux_readout=face_flux_readout,
        has_finite_reservoir=has_finite_reservoir,
        xp=xp,
    )
    if _has_dilute_cap(p):
        ok &= _dilute_volume_fraction_ok(
            state, state.field_anchored_voxels, state.field_anchored_weights, n_vox, p, xp=xp
        )
    return ok


def _grid_energy_residual_increment(row, p, *, xp):
    s_g = row.field_amount_increment_fmol.shape[0]
    df_vox = cg.ideal_dF_increment_change_pJ(
        p.field_baseline_amount_fmol[:, None, None, None],
        p.field_initial_increment_fmol,
        row.field_amount_increment_fmol,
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


def _grid_energy_magnitude_increment(row, p, *, xp):
    df_mag_vox = cg.ideal_dF_increment_change_magnitude_pJ(
        p.field_baseline_amount_fmol[:, None, None, None],
        p.field_initial_increment_fmol,
        row.field_amount_increment_fmol,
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


def _grid_energy_residual_buffered_increment(row, p, *, xp):
    bp = _closure_params_from_layout(p)
    df_grid, _, _ = cg.buffered_grid_free_energy_change_increment_pJ(
        p.field_baseline_amount_fmol,
        p.field_initial_increment_fmol,
        row.field_amount_increment_fmol,
        p.field_initial_free_u,
        p.field_voxel_volume_pL,
        p.temperature,
        bp,
        xp=xp,
    )
    sum_stage_inner = entity_sum(row.field_stage_inner_energy_pJ, axis=None, xp=xp)
    sum_q_diff = species_sum(row.field_diff_dissipated_energy_pJ, xp=xp)
    sum_q_stencil = entity_sum(row.field_stencil_dissipated_energy_pJ, axis=None, xp=xp)
    sum_w_bc = species_sum(row.field_bc_work_pJ, xp=xp)
    return df_grid - sum_stage_inner + sum_q_diff + sum_q_stencil - sum_w_bc


def _grid_energy_magnitude_buffered_increment(row, p, *, xp):
    bp = _closure_params_from_layout(p)
    _, df_mag, _ = cg.buffered_grid_free_energy_change_increment_pJ(
        p.field_baseline_amount_fmol,
        p.field_initial_increment_fmol,
        row.field_amount_increment_fmol,
        p.field_initial_free_u,
        p.field_voxel_volume_pL,
        p.temperature,
        bp,
        xp=xp,
    )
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


def _live_volume_gauge_bridge_buffered_increment_pJ(row, p, *, xp):
    bp = _closure_params_from_layout(p)
    d_psi_p, mag_p, _ = cg.volume_gauge_bridge_diff_increment_pJ(
        row.field_stage_in_amount_fmol,
        row.field_interval_uptake_fmol,
        row.field_stage_volume_scale,
        _port_volumes(p),
        p.temperature,
        bp,
        xp=xp,
    )
    return entity_sum(d_psi_p, axis=None, xp=xp), entity_sum(mag_p, axis=None, xp=xp)


@cache
def increment_operator(
    base_mode: str,
    face_flux_readout: str,
    has_finite_reservoir: bool,
    has_dilute_cap: bool = False,
    box_span_xyz: tuple[int, int, int] | None = None,
):
    """Return the cached static FR-84 Phase 2d increment-form variant operator for
    `(base_mode, face_flux_readout, has_finite_reservoir[, has_dilute_cap[, box_span_xyz]])`
    when `grid.storage_mode == 'increment'`. Preserves exact D148 static-absence (0-diff jaxprs)
    on all non-field and `'total'`-mode worlds."""
    if base_mode not in ("disjoint", "overlapping", "buffered"):
        raise ConfigError(f"Unknown continuum base_mode {base_mode!r}")
    if face_flux_readout not in FACE_FLUX_READOUTS:
        raise refusal(
            INVALID_GRID,
            f"grid.face_flux_readout {face_flux_readout!r} must be one of {FACE_FLUX_READOUTS}",
        )
    if base_mode == "buffered" and has_finite_reservoir:
        raise refusal(
            UNSUPPORTED_FINITE_RESERVOIR_BUFFERED,
            "finite_reservoir box boundary faces are refused on charged/buffered (electrolyte) "
            "continuum grids",
        )
    base_cls = {
        "disjoint": ContinuumFieldExchange,
        "overlapping": OverlappingContinuumFieldExchange,
        "buffered": BufferedContinuumFieldExchange,
    }[base_mode]

    state_axes = {}
    for k, v in base_cls.STATE_AXES.items():
        if k == "field_amount_fmol":
            state_axes["field_amount_increment_fmol"] = v
        else:
            state_axes[k] = v
    state_axes["field_stage_in_increment_fmol"] = ["field_species", "field_port"]

    record_kinds = {}
    for k, v in base_cls.RECORD_KINDS.items():
        if k == "field_amount_fmol":
            record_kinds["field_amount_increment_fmol"] = "amount"
        else:
            record_kinds[k] = v
    record_kinds["field_stage_in_increment_fmol"] = "level"

    record_references = dict(INCREMENT_RECORD_REFERENCES)
    orientation = dict(base_cls.ORIENTATION)
    layout_fields = []
    for k in base_cls.LAYOUT_FIELDS:
        if k == "field_initial_amount_fmol":
            layout_fields.extend(INCREMENT_EXTRA_LAYOUT_FIELDS)
        else:
            layout_fields.append(k)

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        state_axes.update(AXIS_TOTALS_STATE_AXES)
        record_kinds.update(AXIS_TOTALS_RECORD_KINDS)
        orientation.update(AXIS_TOTALS_ORIENTATION)
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        state_axes.update(FULL_FACES_STATE_AXES)
        record_kinds.update(FULL_FACES_RECORD_KINDS)

    if has_finite_reservoir:
        state_axes.update(RESERVOIR_STATE_AXES)
        record_kinds.update(RESERVOIR_RECORD_KINDS)
        record_references.update(RESERVOIR_RECORD_REFERENCES)
        layout_fields.extend(RESERVOIR_LAYOUT_FIELDS)
        layout_fields.extend(INCREMENT_RESERVOIR_EXTRA_LAYOUT_FIELDS)

    if has_dilute_cap:
        layout_fields.extend(DILUTE_CAP_LAYOUT_FIELDS)

    if box_span_xyz is not None:
        layout_fields.extend(PHYSICAL_CONTACT_LAYOUT_FIELDS)

    class IncrementContinuumFieldExchange(base_cls):
        _INCREMENT_KEY = (
            (base_mode, face_flux_readout, has_finite_reservoir, has_dilute_cap, box_span_xyz)
            if box_span_xyz is not None
            else (
                (base_mode, face_flux_readout, has_finite_reservoir, True)
                if has_dilute_cap
                else (base_mode, face_flux_readout, has_finite_reservoir)
            )
        )
        _STORAGE_MODE = STORAGE_INCREMENT
        _BASE_MODE = base_mode
        _FACE_FLUX_READOUT = face_flux_readout
        _HAS_FINITE_RESERVOIR = has_finite_reservoir
        _HAS_DILUTE_CAP = has_dilute_cap
        _BOX_SPAN_XYZ = box_span_xyz

        STATE_AXES = state_axes
        LAYOUT_FIELDS = tuple(layout_fields)
        RECORD_KINDS = MappingProxyType(record_kinds)
        RECORD_REFERENCES = MappingProxyType(record_references)
        ORIENTATION = MappingProxyType(orientation)

        def view_sets(self, spec, declaration):
            sets = super().view_sets(spec, declaration)
            nx, ny, nz = declaration.grid.shape
            if face_flux_readout != FACE_FLUX_NONE:
                for axis_name, n_axis in (("x", nx), ("y", ny), ("z", nz)):
                    sets[f"field_{axis_name}_face"] = {
                        "id": f"field_{axis_name}_face",
                        "ids": tuple(f"{axis_name}_face_{i}" for i in range(n_axis + 1)),
                        "holds": f"grid face plane index along {axis_name}",
                        "roles": {
                            "low_side": f"lower-{axis_name} side of face",
                            "high_side": f"higher-{axis_name} side of face",
                        },
                    }
            if has_finite_reservoir:
                sets["field_reservoir"] = {
                    "id": "field_reservoir",
                    "ids": tuple(
                        face
                        for face, bc in zip(FACE_KEYS, declaration.grid.boundaries, strict=True)
                        if bc.kind == "finite_reservoir"
                    ),
                    "holds": "finite boundary reservoir face",
                }
            return sets

        def batch_signature(self, declaration):
            sig = (
                *super().batch_signature(declaration),
                declaration.grid.storage_mode,
                declaration.grid.face_flux_readout,
                tuple(bc.kind for bc in declaration.grid.boundaries),
            )
            if has_dilute_cap:
                sig = (*sig, ("dilute_cap", True))
            if box_span_xyz is not None:
                sig = (*sig, ("box_span_xyz", box_span_xyz))
            return sig

        def working_size(self, spec):
            declaration, _ = _own_entry(spec)
            nx, ny, nz = declaration.grid.shape
            s_g = len(declaration.species)
            p_cnt = len(declaration.ports)
            extra = s_g * p_cnt  # field_stage_in_increment_fmol (grid is 1-for-1 replacement)
            if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
                extra += s_g * ((nx + 1) + (ny + 1) + (nz + 1))
            elif face_flux_readout == FACE_FLUX_FULL_FACES:
                extra += s_g * (nz * ny * (nx + 1) + nz * (ny + 1) * nx + (nz + 1) * ny * nx)
            if has_finite_reservoir:
                n_res = sum(1 for bc in declaration.grid.boundaries if bc.kind == "finite_reservoir")
                extra += 2 * s_g * n_res
            return super().working_size(spec) + extra

        def fixed_working_size(self, spec):
            declaration, _ = _own_entry(spec)
            nx, ny, nz = declaration.grid.shape
            s_g = len(declaration.species)
            p_cnt = len(declaration.ports)
            extra = s_g * nx * ny * nz + s_g + 6 * s_g + 2 * s_g * p_cnt
            if has_finite_reservoir:
                n_res = sum(1 for bc in declaration.grid.boundaries if bc.kind == "finite_reservoir")
                extra += s_g * n_res + 2 * n_res + 6 + s_g * (2 * (nx + ny + nz) + 12) + 6 * s_g
            if has_dilute_cap:
                extra += p_cnt * spec.execution.capacity + 1
            if box_span_xyz is not None:
                extra += 5 * p_cnt
            return super().fixed_working_size(spec) + extra

        def summary(self, spec, declaration, schedule, history):
            out = super().summary(spec, declaration, schedule, history)
            out["continuum_field_storage_mode"] = declaration.grid.storage_mode
            if face_flux_readout != FACE_FLUX_NONE:
                out["continuum_field_face_flux_readout"] = declaration.grid.face_flux_readout
            if has_finite_reservoir:
                s_ids = [s.identity.id for s in declaration.species]
                res_faces = [
                    face
                    for face, bc in zip(FACE_KEYS, declaration.grid.boundaries, strict=True)
                    if bc.kind == "finite_reservoir"
                ]
                last_res = np.asarray(history.field_reservoir_amount_fmol)[-1]
                out["continuum_field_reservoir_amount_fmol"] = {
                    sid: {face: float(last_res[s_i, r_i]) for r_i, face in enumerate(res_faces)}
                    for s_i, sid in enumerate(s_ids)
                }
            return out

        def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
            return bind_increment(
                spec,
                declaration,
                schedule,
                inner_layout,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                has_dilute_cap=has_dilute_cap,
            )

        def event(self, state, control, p, *, xp):
            return apply_event_increment(
                state, control, p, base_mode=base_mode, box_span_xyz=box_span_xyz, xp=xp
            )

        def half_step(self, state, h, control, p, *, xp):
            return apply_half_step_increment(
                state,
                h,
                control,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                xp=xp,
            )

        def rate_checks(self, state, control, p, valid, *, xp):
            return valid & own_valid_increment(
                state,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                check_voxels=False,
                xp=xp,
            )

        def domain_valid(self, state, p, valid, *, xp):
            own = own_valid_increment(
                state,
                p,
                base_mode=base_mode,
                face_flux_readout=face_flux_readout,
                has_finite_reservoir=has_finite_reservoir,
                check_voxels=(base_mode == "buffered"),
                xp=xp,
            )
            return own if valid is None else valid & own

        def _own_ledgers_with_energy(self, row, p, grid_energy, *, xp):
            s_g = row.field_amount_increment_fmol.shape[0]
            dn_init = row.field_amount_increment_fmol - p.field_initial_increment_fmol
            grid_delta = compensated_axis_sum(dn_init.reshape((s_g, -1)), axis=1, xp=xp)
            debited_s = entity_sum(row.field_debited_fmol, axis=1, xp=xp)
            material = grid_delta + debited_s + row.field_bc_sink_fmol - row.field_bc_source_fmol
            if has_finite_reservoir:
                material = material + _reservoir_material_delta(row, p, xp=xp)

            inc_sp = _gather_species_port(
                row.extracellular_amount_increment,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            net_hi, net_lo = pair_add(
                (row.field_restage_delta_fmol, row.field_restage_delta_comp_fmol),
                (-inc_sp, xp.zeros_like(inc_sp)),
                xp=xp,
            )
            du_hi, du_lo = two_sum(row.field_debited_fmol, row.field_interval_uptake_fmol, xp=xp)
            sync_hi, sync_lo = pair_add((du_hi, du_lo), (-net_hi, -net_lo), xp=xp)
            debit_sync = sync_hi + sync_lo
            return dict(
                field_material=material,
                field_debit_sync=debit_sync,
                field_grid_energy=grid_energy,
            )

        def ledger_terms(self, result, row, p, *, xp):
            s_total, o_cap = row.extracellular_amount_increment.shape
            out_hi = _scatter_species_port(
                -row.field_restage_delta_fmol,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            out_lo = _scatter_species_port(
                -row.field_restage_delta_comp_fmol,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            if base_mode == "buffered":
                out_hi = out_hi + _scatter_row_port(
                    -row.field_counter_ion_restage_delta_fmol,
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
                out_lo = out_lo + _scatter_row_port(
                    -row.field_counter_ion_restage_delta_comp_fmol,
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
            add_outside_pair(result, (out_hi, out_lo), xp=xp)
            add_total_term(result, out_hi, xp=xp)
            add_total_term(result, out_lo, xp=xp)
            if base_mode == "buffered":
                grid_energy = _grid_energy_residual_buffered_increment(row, p, xp=xp)
            else:
                grid_energy = _grid_energy_residual_increment(row, p, xp=xp)
            if has_finite_reservoir:
                grid_energy = grid_energy + _reservoir_energy_delta_pJ(row, p, xp=xp)
            sum_restage_f = entity_sum(row.field_restage_free_energy_pJ, axis=None, xp=xp)
            if base_mode == "buffered":
                sum_vol_gauge = entity_sum(row.field_volume_gauge_energy_pJ, axis=None, xp=xp)
                live_bridge, _ = _live_volume_gauge_bridge_buffered_increment_pJ(row, p, xp=xp)
                result["energy"] = (
                    result["energy"] - sum_restage_f + sum_vol_gauge + live_bridge + grid_energy
                )
            elif base_mode == "overlapping":
                sum_vol_gauge = entity_sum(row.field_volume_gauge_energy_pJ, axis=None, xp=xp)
                live_bridge, _ = _live_volume_gauge_bridge_pJ(row, p, xp=xp)
                result["energy"] = (
                    result["energy"] - sum_restage_f + sum_vol_gauge + live_bridge + grid_energy
                )
            else:
                result["energy"] = result["energy"] - sum_restage_f + grid_energy
            return result, self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

        def own_ledgers(self, row, p, *, xp):
            if base_mode == "buffered":
                grid_energy = _grid_energy_residual_buffered_increment(row, p, xp=xp)
            else:
                grid_energy = _grid_energy_residual_increment(row, p, xp=xp)
            if has_finite_reservoir:
                grid_energy = grid_energy + _reservoir_energy_delta_pJ(row, p, xp=xp)
            return self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

        def magnitude_terms(self, magnitudes, row, p, *, xp):
            s_total, o_cap = row.extracellular_amount_increment.shape
            restage_mag = xp.abs(row.field_restage_delta_fmol) + xp.abs(
                row.field_restage_delta_comp_fmol
            )
            if base_mode != "disjoint":
                restage_mag = restage_mag + xp.abs(p.field_port_reference_amount_fmol)
            out_abs = _scatter_species_port(
                restage_mag,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            if base_mode == "buffered":
                out_abs = out_abs + _scatter_row_port(
                    xp.abs(row.field_counter_ion_restage_delta_fmol)
                    + xp.abs(row.field_counter_ion_restage_delta_comp_fmol),
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
            magnitudes[1] = magnitudes[1] + out_abs
            magnitudes[2] = magnitudes[2] + entity_sum(out_abs, axis=1, xp=xp)
            if base_mode == "buffered":
                e_mag = _grid_energy_magnitude_buffered_increment(row, p, xp=xp)
                _, live_bridge_mag = _live_volume_gauge_bridge_buffered_increment_pJ(row, p, xp=xp)
                vol_gauge_mag = entity_sum(xp.abs(row.field_volume_gauge_energy_pJ), axis=None, xp=xp)
                e_mag = e_mag + vol_gauge_mag + live_bridge_mag
            elif base_mode == "overlapping":
                e_mag = _grid_energy_magnitude_increment(row, p, xp=xp)
                _, live_bridge_mag = _live_volume_gauge_bridge_pJ(row, p, xp=xp)
                vol_gauge_mag = entity_sum(xp.abs(row.field_volume_gauge_energy_pJ), axis=None, xp=xp)
                e_mag = e_mag + vol_gauge_mag + live_bridge_mag
            else:
                e_mag = _grid_energy_magnitude_increment(row, p, xp=xp)
            if has_finite_reservoir:
                e_mag = e_mag + _reservoir_energy_magnitude_pJ(row, p, xp=xp)
            e_mag = e_mag + entity_sum(xp.abs(row.field_restage_free_energy_pJ), axis=None, xp=xp)
            magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
            return magnitudes

        def own_magnitudes(self, row, p, *, xp):
            mat_mag = (
                entity_sum(
                    xp.abs(row.field_amount_increment_fmol) + xp.abs(p.field_initial_increment_fmol),
                    axis=(1, 2, 3),
                    xp=xp,
                )
                + entity_sum(xp.abs(row.field_debited_fmol), axis=1, xp=xp)
                + xp.abs(row.field_bc_sink_fmol)
                + xp.abs(row.field_bc_source_fmol)
            )
            if has_finite_reservoir:
                mat_mag = mat_mag + _reservoir_material_magnitude(row, p, xp=xp)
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
                + xp.abs(row.field_restage_delta_comp_fmol)
                + xp.abs(inc_sp)
            )
            if base_mode == "buffered":
                e_mag = _grid_energy_magnitude_buffered_increment(row, p, xp=xp)
            else:
                e_mag = _grid_energy_magnitude_increment(row, p, xp=xp)
            if has_finite_reservoir:
                e_mag = e_mag + _reservoir_energy_magnitude_pJ(row, p, xp=xp)
            return (mat_mag, sync_mag, e_mag)

    res_tag = "Res" if has_finite_reservoir else ""
    cap_tag = "Cap" if has_dilute_cap else ""
    box_tag = (
        f"Box{box_span_xyz[0]}x{box_span_xyz[1]}x{box_span_xyz[2]}"
        if box_span_xyz is not None
        else ""
    )
    readout_tag = {"none": "", "axis_totals": "AxisTotals", "full_faces": "FullFaces"}[
        face_flux_readout
    ]
    IncrementContinuumFieldExchange.__name__ = (
        f"Increment{base_mode.title()}{readout_tag}{res_tag}{cap_tag}{box_tag}ContinuumFieldExchange"
    )
    return check_declarations(IncrementContinuumFieldExchange)()


# ------------------------------------------------------------------ FR-65/FR-73 Phase B1 dormant-port variants


def _resolve_active_ports(state, p, view):
    """Active-port boolean mask [P] from the current reader view (or division state fallback)."""
    if view is None:
        return state.division_active_outside_mask[p.field_port_outside_slots] > 0
    q = view(state) if callable(view) else view
    return q.outside_active[p.field_port_outside_slots]


def apply_event_dormant(state, control, p, active_port_mask, *, box_span_xyz=None, xp):
    """Dormant-port masked Phase 1 start-of-step event (FR-65/FR-73 Phase B1)."""
    _, nz, ny, nx = state.field_amount_fmol.shape
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)

    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        in_box = xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b)
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        in_box = (
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, p.field_low_m[None, :], p.field_high_m[None, :]),
            p.field_low_m[None, :],
        )
    idx_raw, w_raw = cg.compute_stencils(
        safe_pos,
        p.field_low_m,
        p.field_spacing_m,
        shape_xyz,
        p.field_periodic_xyz,
        p.field_port_footprint_kind,
        p.field_port_gaussian_sigma_m,
        k_st,
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    idx = xp.where(port_act[:, None], idx_raw, 0)
    w = xp.where(port_act[:, None], w_raw, 0.0)
    disjoint_ok = ~cg.footprints_overlap(idx, w, xp=xp)

    n_in_raw = cg.sample_ports(state.field_amount_fmol, idx, w, volume_ratios=rho, xp=xp)
    n_in = xp.where(act_sp, n_in_raw, 0.0)
    c_sample = xp.where(act_sp, n_in_raw / v_port, 0.0)
    sample_ok = xp.all(xp.where(act_sp, xp.isfinite(n_in) & (n_in > 0.0), True))

    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_prev = ref_sp + inc_sp
    prev_ok = xp.all(xp.where(act_sp, xp.isfinite(n_prev) & (n_prev > 0.0), xp.isfinite(n_prev)))

    safe_prev = xp.where(act_sp & xp.isfinite(n_prev) & (n_prev > 0.0), n_prev, 1.0)
    safe_in = xp.where(act_sp & xp.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    dn = xp.where(act_sp, safe_in - safe_prev, 0.0)
    restage_nonzero = act_sp & (dn != 0.0)
    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(
            safe_prev, safe_in, v_port, p.temperature, xp=xp
        ),
        0.0,
    )
    restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
    inc_new_sp = inc_sp + dn
    staged_after = ref_sp + inc_new_sp
    staged_pos_ok = xp.all(
        xp.where(act_sp, xp.isfinite(staged_after) & (staged_after > 0.0), xp.isfinite(staged_after))
    )
    df_restage_p = xp.where(port_act, species_sum(df_restage_sp, xp=xp), 0.0)
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
    dn_act_hi_raw, dn_act_lo_raw = two_sum(inc_new_sp, -inc_sp, xp=xp)
    dn_act_hi = xp.where(act_sp, dn_act_hi_raw, 0.0)
    dn_act_lo = xp.where(act_sp, dn_act_lo_raw, 0.0)
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_act_hi, dn_act_lo),
        xp=xp,
    )
    restage_hi = xp.where(act_sp, restage_hi, state.field_restage_delta_fmol)
    restage_lo = xp.where(act_sp, restage_lo, state.field_restage_delta_comp_fmol)

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    just_awakened = port_act & xp.all(state.field_post_exchange_concentration_mM == 0.0, axis=0)
    post_conc = xp.where(just_awakened[None, :], c_sample, state.field_post_exchange_concentration_mM)
    post_conc = xp.where(act_sp, post_conc, 0.0)

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=xp.where(act_sp, safe_in, 0.0),
        field_sampled_concentration_mM=c_sample,
        field_post_exchange_concentration_mM=post_conc,
        field_interval_sample_time_s=xp.where(port_act, t_k, state.field_interval_sample_time_s),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
    )

    start_ok = disjoint_ok & sample_ok & prev_ok & restage_ok & staged_pos_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(
            state, idx, w, nx * ny * nz, p, active_port_mask=port_act, xp=xp
        )
    valid = clock_ok & xp.where(elapsed == 0.0, pos_ok, True) & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_dormant(state, n_now, pending, base_valid, p, active_port_mask, *, xp):
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    ds = xp.where(act_sp, pending, 0.0)
    c_post = xp.where(act_sp, n_now / v_port, 0.0)

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, ok_exch = cg.unstage_ports(
        state.field_amount_fmol,
        state.field_anchored_voxels,
        state.field_anchored_weights,
        state.field_stage_in_amount_fmol,
        n_now,
        v_vox,
        p.temperature,
        active_port_mask=port_act,
        volume_ratios=rho,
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_dormant(state, h, p, active_port_mask, *, xp):
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.where(act_sp, xp.isfinite(n_now) & (n_now > 0.0), xp.isfinite(n_now)))
    pending = xp.where(act_sp, state.field_stage_in_amount_fmol - n_now, 0.0)
    base_valid = step_ok & phase_ok & now_ok
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_dormant(state, n_now, pending, base_valid, p, port_act, xp=np)
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_dormant(args[0], args[1], args[2], args[3], p, port_act, xp=xp),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_dormant(state, h, control, p, active_port_mask, *, xp):
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_dormant(state, h, p, active_port_mask, xp=np)
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_dormant(s, h, p, active_port_mask, xp=xp),
        state,
    )


def apply_event_overlapping_dormant(state, control, p, active_port_mask, *, box_span_xyz=None, xp):
    """Dormant-port masked Law A* Phase 2a start-of-step event (FR-65/FR-73 Phase B1)."""
    _, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)

    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        in_box = xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b)
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        in_box = (
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, p.field_low_m[None, :], p.field_high_m[None, :]),
            p.field_low_m[None, :],
        )
    idx_raw, w_raw = cg.compute_stencils(
        safe_pos,
        p.field_low_m,
        p.field_spacing_m,
        shape_xyz,
        p.field_periodic_xyz,
        p.field_port_footprint_kind,
        p.field_port_gaussian_sigma_m,
        k_st,
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    idx = xp.where(port_act[:, None], idx_raw, 0)
    w = xp.where(port_act[:, None], w_raw, 0.0)
    sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=xp)
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)

    n_in_raw = cg.sample_ports_partitioned(
        state.field_amount_fmol, idx, w, safe_sigma, volume_ratios=rho, xp=xp
    )
    n_in = xp.where(act_sp, n_in_raw, 0.0)
    c_sample = xp.where(act_sp, n_in_raw / (safe_sigma[None, :] * v_port), 0.0)
    sample_ok = xp.all(xp.where(act_sp, xp.isfinite(n_in) & (n_in > 0.0), True)) & xp.all(
        xp.where(act_sp, xp.isfinite(c_sample) & (c_sample > 0.0), True)
    )

    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_prev = ref_sp + inc_sp
    prev_ok = xp.all(xp.where(act_sp, xp.isfinite(n_prev) & (n_prev > 0.0), xp.isfinite(n_prev)))

    safe_prev = xp.where(act_sp & xp.isfinite(n_prev) & (n_prev > 0.0), n_prev, 1.0)
    safe_in = xp.where(act_sp & xp.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    dn = xp.where(act_sp, safe_in - safe_prev, 0.0)
    restage_nonzero = act_sp & (dn != 0.0)
    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(
            safe_prev, safe_in, v_port, p.temperature, xp=xp
        ),
        0.0,
    )
    restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
    inc_new_sp = inc_sp + dn
    staged_after = ref_sp + inc_new_sp
    staged_pos_ok = xp.all(
        xp.where(act_sp, xp.isfinite(staged_after) & (staged_after > 0.0), xp.isfinite(staged_after))
    )
    df_restage_p = xp.where(port_act, species_sum(df_restage_sp, xp=xp), 0.0)
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
    dn_act_hi_raw, dn_act_lo_raw = two_sum(inc_new_sp, -inc_sp, xp=xp)
    dn_act_hi = xp.where(act_sp, dn_act_hi_raw, 0.0)
    dn_act_lo = xp.where(act_sp, dn_act_lo_raw, 0.0)
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_act_hi, dn_act_lo),
        xp=xp,
    )
    restage_hi = xp.where(act_sp, restage_hi, state.field_restage_delta_fmol)
    restage_lo = xp.where(act_sp, restage_lo, state.field_restage_delta_comp_fmol)

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    just_awakened = port_act & xp.all(state.field_post_exchange_concentration_mM == 0.0, axis=0)
    post_conc = xp.where(just_awakened[None, :], c_sample, state.field_post_exchange_concentration_mM)
    post_conc = xp.where(act_sp, post_conc, 0.0)

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=xp.where(act_sp, safe_in, 0.0),
        field_sampled_concentration_mM=c_sample,
        field_post_exchange_concentration_mM=post_conc,
        field_interval_sample_time_s=xp.where(port_act, t_k, state.field_interval_sample_time_s),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
        field_stage_volume_scale=safe_sigma,
    )

    start_ok = sigma_ok & sample_ok & prev_ok & restage_ok & staged_pos_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(
            state, idx, w, n_vox, p, active_port_mask=port_act, xp=xp
        )
    valid = clock_ok & xp.where(elapsed == 0.0, pos_ok, True) & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_overlapping_dormant(
    state, n_now, pending, base_valid, p, active_port_mask, *, xp
):
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    sigma = state.field_stage_volume_scale
    sigma_ok = xp.all(xp.where(port_act, xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma == 1.0))
    safe_sigma = xp.where(port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    ds = xp.where(act_sp, pending, 0.0)
    c_post = xp.where(act_sp, n_now / (safe_sigma[None, :] * v_port), 0.0)

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
        cg.unstage_ports_overlapping(
            state.field_amount_fmol,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            safe_sigma,
            state.field_stage_in_amount_fmol,
            n_now,
            v_vox,
            p.temperature,
            active_port_mask=port_act,
            volume_ratios=rho,
            xp=xp,
        )
    )
    grid_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = cg.adi_cn_3d_step(
        grid_exch, p, p.temperature, xp=xp
    )
    rt = 1e-3 * R * p.temperature
    df_vol_gauge_p = xp.where(port_act, rt * species_sum(ds, xp=xp) * xp.log(safe_sigma), 0.0)
    vol_gauge_ok = xp.all(xp.isfinite(df_vol_gauge_p)) & xp.all(
        xp.where(act_sp, xp.isfinite(c_post) & (c_post > 0.0), True)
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        field_volume_gauge_energy_pJ=state.field_volume_gauge_energy_pJ + df_vol_gauge_p,
        field_last_interval_slot_debit_fmol=slot_debit,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_overlapping_dormant(state, h, p, active_port_mask, *, xp):
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.where(act_sp, xp.isfinite(n_now) & (n_now > 0.0), xp.isfinite(n_now)))
    pending = xp.where(act_sp, state.field_stage_in_amount_fmol - n_now, 0.0)
    base_valid = step_ok & phase_ok & now_ok
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_overlapping_dormant(
                state, n_now, pending, base_valid, p, port_act, xp=np
            )
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_overlapping_dormant(
            args[0], args[1], args[2], args[3], p, port_act, xp=xp
        ),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_overlapping_dormant(state, h, control, p, active_port_mask, *, xp):
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_overlapping_dormant(state, h, p, active_port_mask, xp=np)
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_overlapping_dormant(s, h, p, active_port_mask, xp=xp),
        state,
    )


def apply_event_buffered_dormant(state, control, p, active_port_mask, *, box_span_xyz=None, xp):
    """Dormant-port masked Phase 2b start-of-step event (FR-65/FR-73 Phase B1)."""
    bp = _closure_params_from_layout(p)
    b_g = bp.bind_idx.shape[0]
    s_g, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    s_total, o_cap = state.extracellular_amount_increment.shape
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)

    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        in_box = xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b)
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        in_box = (
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, p.field_low_m[None, :], p.field_high_m[None, :]),
            p.field_low_m[None, :],
        )
    idx_raw, w_raw = cg.compute_stencils(
        safe_pos,
        p.field_low_m,
        p.field_spacing_m,
        shape_xyz,
        p.field_periodic_xyz,
        p.field_port_footprint_kind,
        p.field_port_gaussian_sigma_m,
        k_st,
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    idx = xp.where(port_act[:, None], idx_raw, 0)
    w = xp.where(port_act[:, None], w_raw, 0.0)
    disjoint_ok = _disjoint_ok_if_enforced(p.field_enforce_disjoint, idx, w, xp=xp)
    sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=xp)
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    safe_sigma = xp.where(port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)

    v_vox = p.field_voxel_volume_pL
    n_in_raw = cg.sample_ports_partitioned(
        state.field_amount_fmol, idx, w, safe_sigma, volume_ratios=rho, xp=xp
    )
    n_in = xp.where(act_sp, n_in_raw, 0.0)
    c_tot_in = xp.where(act_sp, n_in_raw / (safe_sigma[None, :] * v_port), 0.0)
    sample_ok = xp.all(xp.where(act_sp, xp.isfinite(n_in) & (n_in > 0.0), True)) & xp.all(
        xp.where(act_sp, xp.isfinite(c_tot_in) & (c_tot_in > 0.0), True)
    )
    safe_in = xp.where(act_sp & xp.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    safe_c_tot_in = safe_in / (safe_sigma[None, :] * v_port)
    flat_vox0 = state.field_amount_fmol.reshape((s_g, n_vox))[:, :1]
    safe_vox0 = xp.where(xp.isfinite(flat_vox0) & (flat_vox0 > 0.0), flat_vox0, 1.0)

    if b_g > 0:
        c_eval_in = xp.where(act_sp, safe_c_tot_in, safe_vox0 / v_vox)
        _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
            cg._gather_rows(c_eval_in, bp.lig_idx, xp=xp),
            cg._gather_rows(c_eval_in, bp.bind_idx, xp=xp),
            bp,
            xp=xp,
        )
        c_sample_raw = cg._place_rows(c_eval_in, bp.lig_idx, x_in_free, xp=xp)
        c_sample_raw = cg._place_rows(c_sample_raw, bp.bind_idx, forms_in_free[:, 0, :], xp=xp)
        c_sample = xp.where(act_sp, c_sample_raw, 0.0)
        sample_ok = (
            sample_ok
            & xp.all(xp.where(port_act, ok_samp_eq, True))
            & xp.all(xp.where(act_sp, xp.isfinite(c_sample) & (c_sample > 0.0), True))
        )
    else:
        c_sample = xp.where(act_sp, safe_c_tot_in, 0.0)

    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_prev = ref_sp + inc_sp
    prev_ok = xp.all(xp.where(act_sp, xp.isfinite(n_prev) & (n_prev > 0.0), xp.isfinite(n_prev)))
    safe_prev = xp.where(act_sp & xp.isfinite(n_prev) & (n_prev > 0.0), n_prev, 1.0)

    dn = xp.where(act_sp, safe_in - safe_prev, 0.0)
    restage_nonzero = act_sp & (dn != 0.0)
    inc_new_sp = inc_sp + dn
    dn_act_hi_raw, dn_act_lo_raw = two_sum(inc_new_sp, -inc_sp, xp=xp)
    dn_act_hi = xp.where(act_sp, dn_act_hi_raw, 0.0)
    dn_act_lo = xp.where(act_sp, dn_act_lo_raw, 0.0)
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_act_hi, dn_act_lo),
        xp=xp,
    )
    restage_hi = xp.where(act_sp, restage_hi, state.field_restage_delta_fmol)
    restage_lo = xp.where(act_sp, restage_lo, state.field_restage_delta_comp_fmol)

    z_dn_p = species_sum(p.field_species_valence[:, None] * dn_act_hi, xp=xp) + species_sum(
        p.field_species_valence[:, None] * dn_act_lo, xp=xp
    )
    dn_bg = xp.where(port_act & (z_dn_p != 0.0), -z_dn_p / p.field_counter_ion_valence, 0.0)
    ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
    inc_bg = state.extracellular_amount_increment[
        p.field_counter_ion_row, p.field_port_outside_slots
    ]
    inc_bg_new = inc_bg + dn_bg
    n_bg_prev = ref_bg + inc_bg
    n_bg_after = ref_bg + inc_bg_new
    dn_bg_hi_raw, dn_bg_lo_raw = two_sum(inc_bg_new, -inc_bg, xp=xp)
    dn_bg_hi = xp.where(port_act, dn_bg_hi_raw, 0.0)
    dn_bg_lo = xp.where(port_act, dn_bg_lo_raw, 0.0)
    restage_bg_hi, restage_bg_lo = pair_add(
        (
            state.field_counter_ion_restage_delta_fmol,
            state.field_counter_ion_restage_delta_comp_fmol,
        ),
        (dn_bg_hi, dn_bg_lo),
        xp=xp,
    )
    restage_bg_hi = xp.where(port_act, restage_bg_hi, state.field_counter_ion_restage_delta_fmol)
    restage_bg_lo = xp.where(
        port_act, restage_bg_lo, state.field_counter_ion_restage_delta_comp_fmol
    )
    bg_ok = (
        xp.all(xp.where(port_act, xp.isfinite(n_bg_prev) & (n_bg_prev > 0.0), xp.isfinite(n_bg_prev)))
        & xp.all(xp.isfinite(dn_bg))
        & xp.all(
            xp.where(port_act, xp.isfinite(n_bg_after) & (n_bg_after > 0.0), xp.isfinite(n_bg_after))
        )
    )
    safe_bg_prev = xp.where(port_act & xp.isfinite(n_bg_prev) & (n_bg_prev > 0.0), n_bg_prev, 1.0)
    safe_bg_after = xp.where(
        port_act & xp.isfinite(n_bg_after) & (n_bg_after > 0.0), n_bg_after, 1.0
    )

    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_endpoints_magnitude_pJ(safe_prev, safe_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    bg_nz = port_act & (dn_bg != 0.0)
    df_restage_bg = xp.where(
        bg_nz,
        cg.ideal_dF_endpoints_pJ(safe_bg_prev, safe_bg_after, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_bg = xp.where(
        bg_nz,
        cg.ideal_dF_endpoints_magnitude_pJ(safe_bg_prev, safe_bg_after, v_port, p.temperature, xp=xp),
        0.0,
    )

    if b_g > 0:
        buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
        buf_changed = port_act & xp.any(cg._gather_rows(dn, buf_idx, xp=xp) != 0.0, axis=0)
        vox0_l = cg._gather_rows(safe_vox0, bp.lig_idx, xp=xp)
        vox0_b = cg._gather_rows(safe_vox0, bp.bind_idx, xp=xp)
        if rho is not None:
            vox0_l = vox0_l * rho[None, :]
            vox0_b = vox0_b * rho[None, :]
        n_l_prev = xp.where(buf_changed[None, :], cg._gather_rows(safe_prev, bp.lig_idx, xp=xp), vox0_l)
        n_l_in = xp.where(buf_changed[None, :], cg._gather_rows(safe_in, bp.lig_idx, xp=xp), vox0_l)
        n_b_prev = xp.where(buf_changed[None, :], cg._gather_rows(safe_prev, bp.bind_idx, xp=xp), vox0_b)
        n_b_in = xp.where(buf_changed[None, :], cg._gather_rows(safe_in, bp.bind_idx, xp=xp), vox0_b)
        u_p0, _, _, ok_p0 = cg.solve_buffered_equilibrium(
            n_l_prev / v_port, n_b_prev / v_port, bp, xp=xp
        )
        u_i0, _, _, ok_i0 = cg.solve_buffered_equilibrium(
            n_l_in / v_port, n_b_in / v_port, bp, xp=xp
        )
        d_sc_p, ok_sc_r = cg.buffered_speciation_change_pJ(
            u_p0, u_i0, n_l_prev, n_l_in, n_b_prev, n_b_in, v_port, p.temperature, bp, xp=xp
        )
        dn_b = n_b_in - n_b_prev
        df_v1_base_p = (1e-3 * R * p.temperature) * species_sum(
            dn_b * bp.mu_base_prime[:, None], xp=xp
        )
        df_sc_tot_p = xp.where(buf_changed, d_sc_p + df_v1_base_p, 0.0)
        mag_sc_tot_p = xp.where(buf_changed, xp.abs(d_sc_p) + xp.abs(df_v1_base_p), 0.0)
        buf_restage_ok = xp.all(
            xp.where(buf_changed, ok_p0 & ok_i0 & ok_sc_r & xp.isfinite(df_sc_tot_p), True)
        )
    else:
        df_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
        mag_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
        buf_restage_ok = xp.asarray(True)

    restage_ok = (
        xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
        & xp.all(xp.isfinite(df_restage_bg) & xp.isfinite(mag_restage_bg))
        & buf_restage_ok
    )
    staged_after = ref_sp + inc_new_sp
    staged_pos_ok = xp.all(
        xp.where(act_sp, xp.isfinite(staged_after) & (staged_after > 0.0), xp.isfinite(staged_after))
    )

    df_restage_p = xp.where(
        port_act, species_sum(df_restage_sp, xp=xp) + df_restage_bg + df_sc_tot_p, 0.0
    )
    mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
    extra_mag = entity_sum(mag_restage_bg + mag_sc_tot_p, axis=None, xp=xp)
    if xp is np:
        mag_restage_s = mag_restage_s.copy()
        mag_restage_s[0] = mag_restage_s[0] + extra_mag
    else:
        mag_restage_s = mag_restage_s.at[0].add(extra_mag)

    delta_ext = _scatter_species_port(
        dn, s_total, o_cap, p.field_species_rows, p.field_port_outside_slots, xp=xp
    ) + _scatter_row_port(
        dn_bg, s_total, o_cap, p.field_counter_ion_row, p.field_port_outside_slots, xp=xp
    )
    just_awakened = port_act & xp.all(state.field_post_exchange_concentration_mM == 0.0, axis=0)
    post_conc = xp.where(just_awakened[None, :], c_sample, state.field_post_exchange_concentration_mM)
    post_conc = xp.where(act_sp, post_conc, 0.0)

    staged = state._replace(
        extracellular_amount_increment=state.extracellular_amount_increment + delta_ext,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_counter_ion_restage_delta_fmol=restage_bg_hi,
        field_counter_ion_restage_delta_comp_fmol=restage_bg_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=xp.where(act_sp, safe_in, 0.0),
        field_sampled_concentration_mM=c_sample,
        field_post_exchange_concentration_mM=post_conc,
        field_interval_sample_time_s=xp.where(port_act, t_k, state.field_interval_sample_time_s),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
        field_stage_volume_scale=safe_sigma,
    )

    start_ok = disjoint_ok & sigma_ok & sample_ok & prev_ok & bg_ok & restage_ok & staged_pos_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(
            state, idx, w, n_vox, p, active_port_mask=port_act, xp=xp
        )
    valid = clock_ok & xp.where(elapsed == 0.0, pos_ok, True) & xp.where(at_start, start_ok, True)
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_buffered_dormant(
    state, n_now, pending, base_valid, p, active_port_mask, *, xp
):
    bp = _closure_params_from_layout(p)
    b_g = bp.bind_idx.shape[0]
    s_g, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nz * ny * nx
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    sigma = state.field_stage_volume_scale
    sigma_ok = xp.all(xp.where(port_act, xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma == 1.0))
    safe_sigma = xp.where(port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    ds = xp.where(act_sp, pending, 0.0)
    safe_now = xp.where(act_sp & xp.isfinite(n_now) & (n_now > 0.0), n_now, 1.0)
    c_tot_post = safe_now / (safe_sigma[None, :] * v_port)
    flat_vox0 = state.field_amount_fmol.reshape((s_g, n_vox))[:, :1]
    safe_vox0 = xp.where(xp.isfinite(flat_vox0) & (flat_vox0 > 0.0), flat_vox0, 1.0)

    if b_g > 0:
        c_eval_post = xp.where(act_sp, c_tot_post, safe_vox0 / v_vox)
        _, x_post, forms_post, ok_post_eq = cg.solve_buffered_equilibrium(
            cg._gather_rows(c_eval_post, bp.lig_idx, xp=xp),
            cg._gather_rows(c_eval_post, bp.bind_idx, xp=xp),
            bp,
            xp=xp,
        )
        c_post_raw = cg._place_rows(c_eval_post, bp.lig_idx, x_post, xp=xp)
        c_post_raw = cg._place_rows(c_post_raw, bp.bind_idx, forms_post[:, 0, :], xp=xp)
        c_post = xp.where(act_sp, c_post_raw, 0.0)
        c_post_ok = xp.all(xp.where(port_act, ok_post_eq, True)) & xp.all(
            xp.where(act_sp, xp.isfinite(c_post) & (c_post > 0.0), True)
        )
    else:
        c_post = xp.where(act_sp, c_tot_post, 0.0)
        c_post_ok = xp.all(xp.where(act_sp, xp.isfinite(c_post) & (c_post > 0.0), True))

    grid_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
        cg.unstage_ports_buffered(
            state.field_amount_fmol,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            safe_sigma,
            state.field_stage_in_amount_fmol,
            safe_now,
            v_vox,
            p.temperature,
            bp,
            active_port_mask=port_act,
            volume_ratios=rho,
            xp=xp,
        )
    )
    grid_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = (
        cg.adi_cn_3d_step_buffered(grid_exch, p, p.temperature, bp, xp=xp)
    )

    dt_exch = p.field_dt_s * p.field_exchange_interval_steps.astype(xp.float64)
    _, ok_lag_exch = cg.buffered_voxel_lag_check(
        grid_exch, (grid_exch - state.field_amount_fmol) / dt_exch, v_vox, bp, xp=xp
    )
    _, ok_lag_next = cg.buffered_voxel_lag_check(
        grid_next,
        (grid_next - grid_exch) / dt_exch,
        v_vox,
        bp,
        extra_rate_amounts_per_s=(grid_next - state.field_amount_fmol) / dt_exch,
        xp=xp,
    )

    lj_v = cg.liquid_junction_potential_V(
        grid_next,
        p.field_initial_amount_fmol,
        p.field_species_valence,
        v_vox,
        p.temperature,
        p.field_background_ionic_strength_mM,
        xp=xp,
    )
    lj_ok = xp.isfinite(lj_v) & (lj_v >= 0.0) & (lj_v <= p.field_max_liquid_junction_V)
    max_lj_next = xp.maximum(
        state.field_max_lj_potential_V, xp.where(xp.isfinite(lj_v), lj_v, xp.inf)
    )

    df_vol_gauge_p, _, ok_vol_gauge = cg.volume_gauge_bridge_diff_pJ(
        state.field_stage_in_amount_fmol,
        safe_now,
        safe_sigma,
        v_port,
        p.temperature,
        bp,
        active_port_mask=port_act,
        xp=xp,
    )
    vol_gauge_ok = xp.all(ok_vol_gauge) & xp.all(xp.isfinite(df_vol_gauge_p))

    valid = (
        base_valid
        & sigma_ok
        & c_post_ok
        & ok_exch
        & ok_diff
        & ok_lag_exch
        & ok_lag_next
        & lj_ok
        & vol_gauge_ok
    )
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        field_volume_gauge_energy_pJ=state.field_volume_gauge_energy_pJ + df_vol_gauge_p,
        field_last_interval_slot_debit_fmol=slot_debit,
        field_max_lj_potential_V=max_lj_next,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_buffered_dormant(state, h, p, active_port_mask, *, xp):
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = _gather_species_port(
        p.extracellular_amount_reference, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    inc_sp = _gather_species_port(
        state.extracellular_amount_increment, p.field_species_rows, p.field_port_outside_slots, xp=xp
    )
    n_now = ref_sp + inc_sp
    now_ok = xp.all(xp.where(act_sp, xp.isfinite(n_now) & (n_now > 0.0), xp.isfinite(n_now)))
    n_bg = (
        p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        + state.extracellular_amount_increment[p.field_counter_ion_row, p.field_port_outside_slots]
    )
    bg_ok = xp.all(xp.where(port_act, xp.isfinite(n_bg) & (n_bg > 0.0), xp.isfinite(n_bg)))
    pending = xp.where(act_sp, state.field_stage_in_amount_fmol - n_now, 0.0)
    base_valid = step_ok & phase_ok & now_ok & bg_ok
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_buffered_dormant(
                state, n_now, pending, base_valid, p, port_act, xp=np
            )
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_buffered_dormant(
            args[0], args[1], args[2], args[3], p, port_act, xp=xp
        ),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_buffered_dormant(state, h, control, p, active_port_mask, *, xp):
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_buffered_dormant(state, h, p, active_port_mask, xp=np)
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_buffered_dormant(s, h, p, active_port_mask, xp=xp),
        state,
    )


def own_valid_dormant(state, p, *, xp):
    _, nz, ny, nx = state.field_amount_fmol.shape
    n_vox = nx * ny * nz
    port_act = state.division_active_outside_mask[p.field_port_outside_slots] > 0
    act_sp = port_act[None, :]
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
        "field_restage_delta_comp_fmol",
        "field_restage_free_energy_pJ",
        "field_stage_inner_energy_pJ",
        "field_last_interval_uptake_fmol",
        "field_debited_fmol",
        "field_interval_sample_time_s",
    ):
        ok &= xp.all(xp.isfinite(getattr(state, name)))
    ok &= xp.all(
        xp.where(
            act_sp,
            xp.isfinite(state.field_interval_uptake_fmol),
            state.field_interval_uptake_fmol == 0.0,
        )
    )
    for name in (
        "field_stage_in_amount_fmol",
        "field_sampled_concentration_mM",
        "field_post_exchange_concentration_mM",
    ):
        arr = getattr(state, name)
        ok &= xp.all(xp.where(act_sp, xp.isfinite(arr) & (arr > 0.0), arr == 0.0))
    ok &= xp.all(xp.isfinite(state.field_energy_magnitude_pJ) & (state.field_energy_magnitude_pJ >= 0.0))
    ok &= xp.all((state.field_anchored_voxels >= 0) & (state.field_anchored_voxels < n_vox))
    w = state.field_anchored_weights
    w_sum = entity_sum(w, axis=1, xp=xp)
    ok &= xp.all(xp.isfinite(w) & (w >= 0.0)) & xp.all(
        xp.where(
            port_act,
            xp.abs(w_sum - 1.0) <= WEIGHT_SUM_ULPS * np.finfo(float).eps,
            w_sum == 0.0,
        )
    )
    ok &= xp.all(state.field_step_count >= 0) & xp.all(state.field_half_phase == 0)
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(state.field_step_count[0], p.field_dt_s, xp=xp)
    ok &= xp.isfinite(elapsed) & (elapsed >= 0.0) & (elapsed < tick_span)
    if _has_dilute_cap(p):
        ok &= _dilute_volume_fraction_ok(
            state,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            n_vox,
            p,
            active_port_mask=port_act,
            xp=xp,
        )
    return ok


def own_valid_overlapping_dormant(state, p, *, xp):
    port_act = state.division_active_outside_mask[p.field_port_outside_slots] > 0
    ok = own_valid_dormant(state, p, xp=xp)
    sigma = state.field_stage_volume_scale
    ok &= xp.all(
        xp.where(port_act, xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma == 1.0)
    )
    ok &= xp.all(xp.isfinite(state.field_volume_gauge_energy_pJ))
    ok &= xp.all(xp.isfinite(state.field_last_interval_slot_debit_fmol))
    return ok


def own_valid_buffered_dormant(state, p, *, check_voxels: bool = True, xp):
    port_act = state.division_active_outside_mask[p.field_port_outside_slots] > 0
    ok = own_valid_overlapping_dormant(state, p, xp=xp)
    ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_fmol))
    ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_comp_fmol))
    n_bg = (
        p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        + state.extracellular_amount_increment[p.field_counter_ion_row, p.field_port_outside_slots]
    )
    ok &= xp.all(xp.where(port_act, xp.isfinite(n_bg) & (n_bg > 0.0), xp.isfinite(n_bg)))
    lj_rec = state.field_max_lj_potential_V
    ok &= xp.all(xp.isfinite(lj_rec) & (lj_rec >= 0.0) & (lj_rec <= p.field_max_liquid_junction_V))
    lj_now = cg.liquid_junction_potential_V(
        state.field_amount_fmol,
        p.field_initial_amount_fmol,
        p.field_species_valence,
        p.field_voxel_volume_pL,
        p.temperature,
        p.field_background_ionic_strength_mM,
        xp=xp,
    )
    ok &= xp.isfinite(lj_now) & (lj_now >= 0.0) & (lj_now <= p.field_max_liquid_junction_V)
    if check_voxels:
        bp = _closure_params_from_layout(p)
        if bp.bind_idx.shape[0] > 0:
            s_g = state.field_amount_fmol.shape[0]
            flat = state.field_amount_fmol.reshape((s_g, -1))
            _, _, _, ok_vox = cg.solve_buffered_equilibrium(
                cg._gather_rows(flat, bp.lig_idx, xp=xp) / p.field_voxel_volume_pL,
                cg._gather_rows(flat, bp.bind_idx, xp=xp) / p.field_voxel_volume_pL,
                bp,
                xp=xp,
            )
            ok &= xp.all(ok_vox)
    return ok


def _live_volume_gauge_bridge_dormant_pJ(row, p, *, xp):
    port_act = row.division_active_outside_mask[p.field_port_outside_slots] > 0
    sigma = row.field_stage_volume_scale
    safe_sigma = xp.where(port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    rt_log_sigma = (1e-3 * R * p.temperature) * xp.log(safe_sigma)
    uptake = xp.where(port_act[None, :], row.field_interval_uptake_fmol, 0.0)
    bridge_p = xp.where(port_act, species_sum(uptake, xp=xp) * rt_log_sigma, 0.0)
    mag_p = xp.where(port_act, species_sum(xp.abs(uptake), xp=xp) * xp.abs(rt_log_sigma), 0.0)
    return entity_sum(bridge_p, axis=None, xp=xp), entity_sum(mag_p, axis=None, xp=xp)


def _live_volume_gauge_bridge_buffered_dormant_pJ(row, p, *, xp):
    port_act = row.division_active_outside_mask[p.field_port_outside_slots] > 0
    bp = _closure_params_from_layout(p)
    n_in = row.field_stage_in_amount_fmol
    n_now = n_in - row.field_interval_uptake_fmol
    d_psi_p, mag_p, _ = cg.volume_gauge_bridge_diff_pJ(
        n_in,
        n_now,
        row.field_stage_volume_scale,
        _port_volumes(p),
        p.temperature,
        bp,
        active_port_mask=port_act,
        xp=xp,
    )
    return entity_sum(d_psi_p, axis=None, xp=xp), entity_sum(mag_p, axis=None, xp=xp)


@cache
def dormant_ports_operator(base_mode: str, box_span_xyz: tuple[int, int, int] | None = None):
    """Static dormant-port variant of cells.operator.continuum_field_exchange@1 selected ONLY
    when cells.operator.moving_slot_division@1 is declared alongside it (FR-65/FR-73 Phase B1).
    Leaves OPERATOR / OVERLAP_OPERATOR / BUFFERED_OPERATOR untouched for exact D148 static absence."""
    base_cls = {
        "disjoint": ContinuumFieldExchange,
        "overlapping": OverlappingContinuumFieldExchange,
        "buffered": BufferedContinuumFieldExchange,
    }[base_mode]
    scoped_reads = {
        "outside_active": (
            Read("current", "event"),
            Read("current", "split"),
            Read("reference", "end"),
        ),
        "extracellular_amount_reference": Read("reference", "event"),
    }
    if base_mode == "disjoint":
        conflicts_view = ("extracellular_volume",)
        scoped_reads["extracellular_volume"] = Read("fixed", "event", scoped=True)
    else:
        conflicts_view = ()

    layout_fields = (*base_cls.LAYOUT_FIELDS, *DILUTE_CAP_LAYOUT_FIELDS)
    if box_span_xyz is not None:
        layout_fields = (*layout_fields, *PHYSICAL_CONTACT_LAYOUT_FIELDS)

    class DormantContinuumFieldExchange(base_cls):
        _DORMANT_KEY = (
            (STORAGE_TOTAL, base_mode, box_span_xyz)
            if box_span_xyz is not None
            else (STORAGE_TOTAL, base_mode)
        )
        _BOX_SPAN_XYZ = box_span_xyz
        LAYOUT_FIELDS = layout_fields
        CONFLICTS_VIEW = conflicts_view
        VIEW_READS = ("outside_active",)
        SCOPED_READS = scoped_reads

        def batch_signature(self, declaration):
            sig = (
                *super().batch_signature(declaration),
                "dormant_ports",
                declaration.max_dilute_volume_fraction is not None,
            )
            if box_span_xyz is not None:
                sig = (*sig, ("box_span_xyz", box_span_xyz))
            return sig

        def fixed_working_size(self, spec):
            declaration, _ = _own_entry(spec)
            extra = (
                len(declaration.ports) * spec.execution.capacity + 1
                if declaration.max_dilute_volume_fraction is not None
                else 0
            )
            if box_span_xyz is not None:
                extra += 5 * len(declaration.ports)
            return super().fixed_working_size(spec) + extra

        def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
            init_act = _initial_port_active(spec, declaration)
            if base_mode == "buffered":
                state, layout = bind_buffered(
                    spec, declaration, schedule, inner_layout, initial_port_active=init_act
                )
            elif base_mode == "overlapping":
                state, layout = bind_overlapping(
                    spec, declaration, schedule, inner_layout, initial_port_active=init_act
                )
            else:
                state, layout = bind(
                    spec, declaration, schedule, inner_layout, initial_port_active=init_act
                )
            _bind_dilute_cap_layout(layout, spec, declaration, allow_empty=True)
            return state, layout

        def event(self, state, control, p, *, xp, view=None):
            port_act = _resolve_active_ports(state, p, view)
            if base_mode == "buffered":
                return apply_event_buffered_dormant(
                    state, control, p, port_act, box_span_xyz=box_span_xyz, xp=xp
                )
            if base_mode == "overlapping":
                return apply_event_overlapping_dormant(
                    state, control, p, port_act, box_span_xyz=box_span_xyz, xp=xp
                )
            return apply_event_dormant(
                state, control, p, port_act, box_span_xyz=box_span_xyz, xp=xp
            )

        def half_step(self, state, h, control, p, *, xp, view=None):
            port_act = _resolve_active_ports(state, p, view)
            if base_mode == "buffered":
                return apply_half_step_buffered_dormant(state, h, control, p, port_act, xp=xp)
            if base_mode == "overlapping":
                return apply_half_step_overlapping_dormant(state, h, control, p, port_act, xp=xp)
            return apply_half_step_dormant(state, h, control, p, port_act, xp=xp)

        def rate_checks(self, state, control, p, valid, *, xp):
            if base_mode == "buffered":
                return valid & own_valid_buffered_dormant(state, p, check_voxels=False, xp=xp)
            if base_mode == "overlapping":
                return valid & own_valid_overlapping_dormant(state, p, xp=xp)
            return valid & own_valid_dormant(state, p, xp=xp)

        def domain_valid(self, state, p, valid, *, xp):
            if base_mode == "buffered":
                own = own_valid_buffered_dormant(state, p, check_voxels=True, xp=xp)
            elif base_mode == "overlapping":
                own = own_valid_overlapping_dormant(state, p, xp=xp)
            else:
                own = own_valid_dormant(state, p, xp=xp)
            return own if valid is None else valid & own

        def ledger_terms(self, result, row, p, *, xp):
            if base_mode == "disjoint":
                return super().ledger_terms(result, row, p, xp=xp)
            s_total, o_cap = row.extracellular_amount_increment.shape
            out_hi = _scatter_species_port(
                -row.field_restage_delta_fmol,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            out_lo = _scatter_species_port(
                -row.field_restage_delta_comp_fmol,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            if base_mode == "buffered":
                out_hi = out_hi + _scatter_row_port(
                    -row.field_counter_ion_restage_delta_fmol,
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
                out_lo = out_lo + _scatter_row_port(
                    -row.field_counter_ion_restage_delta_comp_fmol,
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
            add_outside_pair(result, (out_hi, out_lo), xp=xp)
            add_total_term(result, out_hi, xp=xp)
            add_total_term(result, out_lo, xp=xp)
            if base_mode == "buffered":
                grid_energy = _grid_energy_residual_buffered(row, p, xp=xp)
                live_bridge, _ = _live_volume_gauge_bridge_buffered_dormant_pJ(row, p, xp=xp)
            else:
                grid_energy = _grid_energy_residual(row, p, xp=xp)
                live_bridge, _ = _live_volume_gauge_bridge_dormant_pJ(row, p, xp=xp)
            sum_restage_f = entity_sum(row.field_restage_free_energy_pJ, axis=None, xp=xp)
            sum_vol_gauge = entity_sum(row.field_volume_gauge_energy_pJ, axis=None, xp=xp)
            result["energy"] = (
                result["energy"] - sum_restage_f + sum_vol_gauge + live_bridge + grid_energy
            )
            return result, self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

        def magnitude_terms(self, magnitudes, row, p, *, xp):
            if base_mode == "disjoint":
                return super().magnitude_terms(magnitudes, row, p, xp=xp)
            s_total, o_cap = row.extracellular_amount_increment.shape
            out_abs = _scatter_species_port(
                xp.abs(row.field_restage_delta_fmol) + xp.abs(row.field_restage_delta_comp_fmol),
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            if base_mode == "buffered":
                out_abs = out_abs + _scatter_row_port(
                    xp.abs(row.field_counter_ion_restage_delta_fmol)
                    + xp.abs(row.field_counter_ion_restage_delta_comp_fmol),
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
            magnitudes[1] = magnitudes[1] + out_abs
            magnitudes[2] = magnitudes[2] + entity_sum(out_abs, axis=1, xp=xp)
            if base_mode == "buffered":
                _, live_bridge_mag = _live_volume_gauge_bridge_buffered_dormant_pJ(row, p, xp=xp)
                base_e = _grid_energy_magnitude_buffered(row, p, xp=xp)
            else:
                _, live_bridge_mag = _live_volume_gauge_bridge_dormant_pJ(row, p, xp=xp)
                base_e = _grid_energy_magnitude(row, p, xp=xp)
            vol_gauge_mag = entity_sum(xp.abs(row.field_volume_gauge_energy_pJ), axis=None, xp=xp)
            e_mag = (
                base_e
                + entity_sum(xp.abs(row.field_restage_free_energy_pJ), axis=None, xp=xp)
                + vol_gauge_mag
                + live_bridge_mag
            )
            magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
            return magnitudes

    box_tag = (
        f"Box{box_span_xyz[0]}x{box_span_xyz[1]}x{box_span_xyz[2]}"
        if box_span_xyz is not None
        else ""
    )
    DormantContinuumFieldExchange.__name__ = (
        f"Dormant{base_mode.title()}{box_tag}ContinuumFieldExchange"
    )
    return check_declarations(DormantContinuumFieldExchange)()


def apply_event_increment_dormant(
    state, control, p, active_port_mask, *, base_mode: str, box_span_xyz=None, xp
):
    """Dormant-port masked FR-84 Phase 2d increment-form start-of-interval event across
    disjoint, overlapping, and buffered modes (FR-65/FR-73 Phase B1)."""
    s_g, nz, ny, nx = state.field_amount_increment_fmol.shape
    n_vox = nz * ny * nx
    shape_xyz = (nx, ny, nz)
    p_cnt, k_st = state.field_anchored_voxels.shape
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    n_base = p.field_baseline_amount_fmol
    ref_sp = p.field_port_reference_amount_fmol

    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]

    step_count = state.field_step_count[0]
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(step_count, p.field_dt_s, xp=xp)
    clock_ok = (
        (state.field_half_phase[0] == 0)
        & (step_count >= 0)
        & xp.isfinite(elapsed)
        & (elapsed >= 0.0)
        & (elapsed < tick_span)
    )
    t_k, pos_m = _evaluate_port_positions_m(step_count, control, p, xp=xp)
    if _has_port_volumes(p):
        lo_b, hi_b = _port_pos_bounds_m(p, xp=xp)
        in_box = xp.isfinite(pos_m) & (pos_m >= lo_b) & (pos_m <= hi_b)
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, lo_b, xp.maximum(lo_b, hi_b)),
            lo_b,
        )
    else:
        in_box = (
            xp.isfinite(pos_m)
            & (pos_m >= p.field_low_m[None, :])
            & (pos_m <= p.field_high_m[None, :])
        )
        pos_ok = xp.all(xp.where(port_act[:, None], in_box, xp.isfinite(pos_m)))
        at_start = (elapsed == 0.0) & ((step_count % p.field_exchange_interval_steps) == 0)

        safe_pos = xp.where(
            xp.isfinite(pos_m),
            xp.clip(pos_m, p.field_low_m[None, :], p.field_high_m[None, :]),
            p.field_low_m[None, :],
        )
    idx_raw, w_raw = cg.compute_stencils(
        safe_pos,
        p.field_low_m,
        p.field_spacing_m,
        shape_xyz,
        p.field_periodic_xyz,
        p.field_port_footprint_kind,
        p.field_port_gaussian_sigma_m,
        k_st,
        box_sizes_m=_port_box_sizes(p),
        box_span_xyz=box_span_xyz,
        xp=xp,
    )
    idx = xp.where(port_act[:, None], idx_raw, 0)
    w = xp.where(port_act[:, None], w_raw, 0.0)

    flat_vox0 = n_base[:, None] + state.field_amount_increment_fmol.reshape((s_g, n_vox))[:, :1]
    safe_vox0 = xp.where(xp.isfinite(flat_vox0) & (flat_vox0 > 0.0), flat_vox0, 1.0)

    if base_mode == "disjoint":
        disjoint_ok = ~cg.footprints_overlap(idx, w, xp=xp)
        sigma_ok = xp.asarray(True)
        safe_sigma = None
        delta_samp = cg.sample_ports_increment(state.field_amount_increment_fmol, idx, w, xp=xp)
        delta_samp_port = delta_samp if rho is None else (rho[None, :] * delta_samp)
        i_in = p.field_port_baseline_offset_fmol + delta_samp_port
        n_in_from_ref = ref_sp + i_in
        c_tot_in = (n_base[:, None] + delta_samp) / v_vox
        sample_ok = (
            xp.all(xp.where(act_sp, cg._increment_pos_ok(n_base[:, None], delta_samp, xp=xp), True))
            & xp.all(xp.where(act_sp, cg._increment_pos_ok(ref_sp, i_in, xp=xp), True))
            & xp.all(xp.where(act_sp, xp.isfinite(c_tot_in) & (c_tot_in > 0.0), True))
        )
        c_sample = xp.where(act_sp & xp.isfinite(c_tot_in) & (c_tot_in > 0.0), c_tot_in, 0.0)
    else:
        disjoint_ok = (
            _disjoint_ok_if_enforced(p.field_enforce_disjoint, idx, w, xp=xp)
            if base_mode == "buffered"
            else xp.asarray(True)
        )
        sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=xp)
        sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
        safe_sigma = xp.where(
            port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0
        )
        n_in_samp, delta_samp = cg.sample_ports_partitioned_increment(
            state.field_amount_increment_fmol, n_base, idx, w, safe_sigma, volume_ratios=rho, xp=xp
        )
        if rho is None:
            shift_base = (safe_sigma[None, :] - 1.0) * n_base[:, None]
            if xp is not np:
                import jax

                shift_base = jax.lax.optimization_barrier(shift_base)
            i_in_overlap = (
                shift_base + p.field_port_baseline_offset_fmol
            ) + safe_sigma[None, :] * delta_samp
            i_in_unit = p.field_port_baseline_offset_fmol + delta_samp
        else:
            n_base_port = rho[None, :] * n_base[:, None]
            shift_base = (safe_sigma[None, :] - 1.0) * n_base_port
            if xp is not np:
                import jax

                shift_base = jax.lax.optimization_barrier(shift_base)
            scale_d = (safe_sigma * rho)[None, :]
            delta_samp_port = rho[None, :] * delta_samp
            i_in_overlap = (shift_base + p.field_port_baseline_offset_fmol) + scale_d * delta_samp
            i_in_unit = p.field_port_baseline_offset_fmol + delta_samp_port
        i_in = xp.where(safe_sigma[None, :] == 1.0, i_in_unit, i_in_overlap)
        n_in_from_ref = ref_sp + i_in
        c_tot_in = (n_base[:, None] + delta_samp) / v_vox
        sample_ok = (
            xp.all(xp.where(act_sp, cg._increment_pos_ok(n_base[:, None], delta_samp, xp=xp), True))
            & xp.all(xp.where(act_sp, xp.isfinite(n_in_samp) & (n_in_samp > 0.0), True))
            & xp.all(xp.where(act_sp, cg._increment_pos_ok(ref_sp, i_in, xp=xp), True))
            & xp.all(xp.where(act_sp, xp.isfinite(c_tot_in) & (c_tot_in > 0.0), True))
        )
        safe_c_tot_in = xp.where(act_sp & xp.isfinite(c_tot_in) & (c_tot_in > 0.0), c_tot_in, 1.0)
        if base_mode == "buffered":
            bp = _closure_params_from_layout(p)
            b_g = bp.bind_idx.shape[0]
            if b_g > 0:
                c_eval_in = xp.where(act_sp, safe_c_tot_in, safe_vox0 / v_vox)
                _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
                    cg._gather_rows(c_eval_in, bp.lig_idx, xp=xp),
                    cg._gather_rows(c_eval_in, bp.bind_idx, xp=xp),
                    bp,
                    xp=xp,
                )
                c_sample_raw = cg._place_rows(c_eval_in, bp.lig_idx, x_in_free, xp=xp)
                c_sample_raw = cg._place_rows(c_sample_raw, bp.bind_idx, forms_in_free[:, 0, :], xp=xp)
                c_sample = xp.where(act_sp, c_sample_raw, 0.0)
                sample_ok = (
                    sample_ok
                    & xp.all(xp.where(port_act, ok_samp_eq, True))
                    & xp.all(xp.where(act_sp, xp.isfinite(c_sample) & (c_sample > 0.0), True))
                )
            else:
                c_sample = xp.where(act_sp, safe_c_tot_in, 0.0)
        else:
            c_sample = xp.where(act_sp, safe_c_tot_in, 0.0)

    inc_prev = _gather_species_port(
        state.extracellular_amount_increment,
        p.field_species_rows,
        p.field_port_outside_slots,
        xp=xp,
    )
    prev_ok = xp.all(
        xp.where(act_sp, cg._increment_pos_ok(ref_sp, inc_prev, xp=xp), xp.isfinite(inc_prev))
    )
    safe_inc_prev = xp.where(act_sp & cg._increment_pos_ok(ref_sp, inc_prev, xp=xp), inc_prev, 0.0)
    safe_i_in = xp.where(act_sp & cg._increment_pos_ok(ref_sp, i_in, xp=xp), i_in, 0.0)
    dn_hi_raw, dn_lo_raw = two_sum(safe_i_in, -safe_inc_prev, xp=xp)
    dn_hi = xp.where(act_sp, dn_hi_raw, 0.0)
    dn_lo = xp.where(act_sp, dn_lo_raw, 0.0)
    dn = dn_hi
    restage_hi, restage_lo = pair_add(
        (state.field_restage_delta_fmol, state.field_restage_delta_comp_fmol),
        (dn_hi, dn_lo),
        xp=xp,
    )
    restage_hi = xp.where(act_sp, restage_hi, state.field_restage_delta_fmol)
    restage_lo = xp.where(act_sp, restage_lo, state.field_restage_delta_comp_fmol)
    restage_nonzero = act_sp & (dn != 0.0)

    df_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_increment_change_pJ(ref_sp, safe_inc_prev, safe_i_in, v_port, p.temperature, xp=xp),
        0.0,
    )
    mag_restage_sp = xp.where(
        restage_nonzero,
        cg.ideal_dF_increment_change_magnitude_pJ(
            ref_sp, safe_inc_prev, safe_i_in, v_port, p.temperature, xp=xp
        ),
        0.0,
    )

    ext_inc_target = xp.where(act_sp, safe_i_in, inc_prev)
    ext_inc_new = _set_species_port(
        state.extracellular_amount_increment,
        ext_inc_target,
        p.field_species_rows,
        p.field_port_outside_slots,
        xp=xp,
    )
    extra_updates = {}
    if safe_sigma is not None:
        extra_updates["field_stage_volume_scale"] = safe_sigma

    if base_mode == "buffered":
        z_dn_p = species_sum(p.field_species_valence[:, None] * dn_hi, xp=xp) + species_sum(
            p.field_species_valence[:, None] * dn_lo, xp=xp
        )
        dn_bg = xp.where(port_act & (z_dn_p != 0.0), -z_dn_p / p.field_counter_ion_valence, 0.0)
        ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        inc_bg = state.extracellular_amount_increment[
            p.field_counter_ion_row, p.field_port_outside_slots
        ]
        inc_bg_target = xp.where(port_act, inc_bg + dn_bg, inc_bg)
        bg_ok = (
            xp.all(xp.where(port_act, cg._increment_pos_ok(ref_bg, inc_bg, xp=xp), xp.isfinite(inc_bg)))
            & xp.all(xp.isfinite(dn_bg))
            & xp.all(
                xp.where(
                    port_act,
                    cg._increment_pos_ok(ref_bg, inc_bg_target, xp=xp),
                    xp.isfinite(inc_bg_target),
                )
            )
        )
        safe_inc_bg = xp.where(port_act & cg._increment_pos_ok(ref_bg, inc_bg, xp=xp), inc_bg, 0.0)
        safe_inc_bg_t = xp.where(
            port_act & cg._increment_pos_ok(ref_bg, inc_bg_target, xp=xp), inc_bg_target, 0.0
        )
        dn_bg_hi_raw, dn_bg_lo_raw = two_sum(safe_inc_bg_t, -safe_inc_bg, xp=xp)
        dn_bg_hi = xp.where(port_act, dn_bg_hi_raw, 0.0)
        dn_bg_lo = xp.where(port_act, dn_bg_lo_raw, 0.0)
        restage_bg_hi, restage_bg_lo = pair_add(
            (
                state.field_counter_ion_restage_delta_fmol,
                state.field_counter_ion_restage_delta_comp_fmol,
            ),
            (dn_bg_hi, dn_bg_lo),
            xp=xp,
        )
        restage_bg_hi = xp.where(
            port_act, restage_bg_hi, state.field_counter_ion_restage_delta_fmol
        )
        restage_bg_lo = xp.where(
            port_act, restage_bg_lo, state.field_counter_ion_restage_delta_comp_fmol
        )
        bg_nz = port_act & (dn_bg != 0.0)
        df_restage_bg = xp.where(
            bg_nz,
            cg.ideal_dF_increment_change_pJ(
                ref_bg, safe_inc_bg, safe_inc_bg_t, v_port, p.temperature, xp=xp
            ),
            0.0,
        )
        mag_restage_bg = xp.where(
            bg_nz,
            cg.ideal_dF_increment_change_magnitude_pJ(
                ref_bg, safe_inc_bg, safe_inc_bg_t, v_port, p.temperature, xp=xp
            ),
            0.0,
        )
        if b_g > 0:
            dn_l = cg._gather_rows(dn, bp.lig_idx, xp=xp)
            dn_b = cg._gather_rows(dn, bp.bind_idx, xp=xp)
            buf_changed = port_act & (xp.any(dn_l != 0.0, axis=0) | xp.any(dn_b != 0.0, axis=0))
            vox0_l = cg._gather_rows(safe_vox0, bp.lig_idx, xp=xp)
            vox0_b = cg._gather_rows(safe_vox0, bp.bind_idx, xp=xp)
            if rho is not None:
                vox0_l = vox0_l * rho[None, :]
                vox0_b = vox0_b * rho[None, :]
            n_prev_safe = ref_sp + safe_inc_prev
            n_in_safe = ref_sp + safe_i_in
            n_l_prev = xp.where(
                buf_changed[None, :], cg._gather_rows(n_prev_safe, bp.lig_idx, xp=xp), vox0_l
            )
            n_l_in = xp.where(
                buf_changed[None, :], cg._gather_rows(n_in_safe, bp.lig_idx, xp=xp), vox0_l
            )
            n_b_prev = xp.where(
                buf_changed[None, :], cg._gather_rows(n_prev_safe, bp.bind_idx, xp=xp), vox0_b
            )
            n_b_in = xp.where(
                buf_changed[None, :], cg._gather_rows(n_in_safe, bp.bind_idx, xp=xp), vox0_b
            )
            dn_l_eval = xp.where(buf_changed[None, :], dn_l, 0.0)
            dn_b_eval = xp.where(buf_changed[None, :], dn_b, 0.0)
            u_p0, _, _, ok_p0 = cg.solve_buffered_equilibrium(
                n_l_prev / v_port, n_b_prev / v_port, bp, xp=xp
            )
            u_i0, _, _, ok_i0 = cg.solve_buffered_equilibrium(
                n_l_in / v_port, n_b_in / v_port, bp, xp=xp
            )
            d_sc_p, ok_sc_r = cg.buffered_speciation_change_increment_pJ(
                u_p0, u_i0, n_l_prev, dn_l_eval, n_b_prev, dn_b_eval, v_port, p.temperature, bp, xp=xp
            )
            df_v1_base_p = (1e-3 * R * p.temperature) * species_sum(
                dn_b_eval * bp.mu_base_prime[:, None], xp=xp
            )
            df_sc_tot_p = xp.where(buf_changed, d_sc_p + df_v1_base_p, 0.0)
            mag_sc_tot_p = xp.where(buf_changed, xp.abs(d_sc_p) + xp.abs(df_v1_base_p), 0.0)
            buf_restage_ok = xp.all(
                xp.where(buf_changed, ok_p0 & ok_i0 & ok_sc_r & xp.isfinite(df_sc_tot_p), True)
            )
        else:
            df_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
            mag_sc_tot_p = xp.zeros((p_cnt,), dtype=xp.float64)
            buf_restage_ok = xp.asarray(True)

        restage_ok = (
            xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
            & xp.all(xp.isfinite(df_restage_bg) & xp.isfinite(mag_restage_bg))
            & buf_restage_ok
        )
        df_restage_p = xp.where(
            port_act, species_sum(df_restage_sp, xp=xp) + df_restage_bg + df_sc_tot_p, 0.0
        )
        mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)
        extra_mag = entity_sum(mag_restage_bg + mag_sc_tot_p, axis=None, xp=xp)
        if xp is np:
            mag_restage_s = mag_restage_s.copy()
            mag_restage_s[0] = mag_restage_s[0] + extra_mag
        else:
            mag_restage_s = mag_restage_s.at[0].add(extra_mag)
        ext_inc_new = _set_row_port(
            ext_inc_new,
            xp.where(port_act, safe_inc_bg_t, inc_bg),
            p.field_counter_ion_row,
            p.field_port_outside_slots,
            xp=xp,
        )
        extra_updates["field_counter_ion_restage_delta_fmol"] = restage_bg_hi
        extra_updates["field_counter_ion_restage_delta_comp_fmol"] = restage_bg_lo
    else:
        bg_ok = xp.asarray(True)
        restage_ok = xp.all(xp.isfinite(df_restage_sp) & xp.isfinite(mag_restage_sp))
        df_restage_p = xp.where(port_act, species_sum(df_restage_sp, xp=xp), 0.0)
        mag_restage_s = entity_sum(mag_restage_sp, axis=1, xp=xp)

    safe_stage_in_amount = xp.where(
        act_sp & cg._increment_pos_ok(ref_sp, i_in, xp=xp), n_in_from_ref, 0.0
    )
    just_awakened = port_act & xp.all(state.field_post_exchange_concentration_mM == 0.0, axis=0)
    post_conc = xp.where(just_awakened[None, :], c_sample, state.field_post_exchange_concentration_mM)
    post_conc = xp.where(act_sp, post_conc, 0.0)

    staged = state._replace(
        extracellular_amount_increment=ext_inc_new,
        field_restage_delta_fmol=restage_hi,
        field_restage_delta_comp_fmol=restage_lo,
        field_restage_free_energy_pJ=state.field_restage_free_energy_pJ + df_restage_p,
        field_stage_in_amount_fmol=safe_stage_in_amount,
        field_stage_in_increment_fmol=xp.where(act_sp, safe_i_in, 0.0),
        field_sampled_concentration_mM=c_sample,
        field_post_exchange_concentration_mM=post_conc,
        field_interval_sample_time_s=xp.where(port_act, t_k, state.field_interval_sample_time_s),
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_energy_magnitude_pJ=state.field_energy_magnitude_pJ + mag_restage_s,
        **extra_updates,
    )

    grid_ok = xp.all(
        cg._increment_pos_ok(
            n_base[:, None, None, None], state.field_amount_increment_fmol, xp=xp
        )
    )
    start_ok = disjoint_ok & sigma_ok & sample_ok & prev_ok & bg_ok & restage_ok
    if _has_dilute_cap(p):
        start_ok = start_ok & _dilute_volume_fraction_ok(
            state, idx, w, n_vox, p, active_port_mask=port_act, xp=xp
        )
    valid = (
        clock_ok
        & xp.where(elapsed == 0.0, pos_ok, True)
        & grid_ok
        & xp.where(at_start, start_ok, True)
    )
    apply_mask = at_start & valid
    out_state = type(state)(
        *(xp.where(apply_mask, new, old) for new, old in zip(staged, state, strict=True))
    )
    return out_state, xp.asarray(valid, dtype=bool)


def _second_half_boundary_increment_dormant(
    state,
    n_now,
    pending,
    base_valid,
    p,
    active_port_mask,
    *,
    base_mode: str,
    xp,
):
    s_g, nz, ny, nx = state.field_amount_increment_fmol.shape
    n_vox = nz * ny * nx
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    v_vox = p.field_voxel_volume_pL
    v_port = _port_volumes(p)
    rho = _port_volume_ratios(p)
    n_base = p.field_baseline_amount_fmol
    nb4 = n_base[:, None, None, None]
    ds = xp.where(act_sp, pending, 0.0)
    updates = {}

    if base_mode == "buffered":
        bp = _closure_params_from_layout(p)
        b_g = bp.bind_idx.shape[0]
        sigma = state.field_stage_volume_scale
        sigma_ok = xp.all(
            xp.where(port_act, xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma == 1.0)
        )
        safe_sigma = xp.where(
            port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0
        )
        safe_now = xp.where(act_sp & xp.isfinite(n_now) & (n_now > 0.0), n_now, 1.0)
        c_tot_post = safe_now / (safe_sigma[None, :] * v_port)
        flat_vox0 = n_base[:, None] + state.field_amount_increment_fmol.reshape((s_g, n_vox))[:, :1]
        safe_vox0 = xp.where(xp.isfinite(flat_vox0) & (flat_vox0 > 0.0), flat_vox0, 1.0)
        if b_g > 0:
            c_eval_post = xp.where(act_sp, c_tot_post, safe_vox0 / v_vox)
            _, x_post, forms_post, ok_post_eq = cg.solve_buffered_equilibrium(
                cg._gather_rows(c_eval_post, bp.lig_idx, xp=xp),
                cg._gather_rows(c_eval_post, bp.bind_idx, xp=xp),
                bp,
                xp=xp,
            )
            c_post_raw = cg._place_rows(c_eval_post, bp.lig_idx, x_post, xp=xp)
            c_post_raw = cg._place_rows(c_post_raw, bp.bind_idx, forms_post[:, 0, :], xp=xp)
            c_post = xp.where(act_sp, c_post_raw, 0.0)
            c_post_ok = xp.all(xp.where(port_act, ok_post_eq, True)) & xp.all(
                xp.where(act_sp, xp.isfinite(c_post) & (c_post > 0.0), True)
            )
        else:
            c_post = xp.where(act_sp, c_tot_post, 0.0)
            c_post_ok = xp.all(xp.where(act_sp, xp.isfinite(c_post) & (c_post > 0.0), True))

        d_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
            cg.unstage_ports_buffered_increment(
                state.field_amount_increment_fmol,
                n_base,
                state.field_anchored_voxels,
                state.field_anchored_weights,
                safe_sigma,
                state.field_stage_in_amount_fmol,
                ds,
                v_vox,
                p.temperature,
                bp,
                active_port_mask=port_act,
                volume_ratios=rho,
                xp=xp,
            )
        )
        d_next, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok_diff = (
            cg.adi_cn_3d_step_buffered_increment(d_exch, p, p.temperature, bp, xp=xp)
        )
        dt_exch = p.field_dt_s * p.field_exchange_interval_steps.astype(xp.float64)
        _, ok_lag_exch = cg.buffered_voxel_lag_check(
            nb4 + d_exch,
            (d_exch - state.field_amount_increment_fmol) / dt_exch,
            v_vox,
            bp,
            xp=xp,
        )
        _, ok_lag_next = cg.buffered_voxel_lag_check(
            nb4 + d_next,
            (d_next - d_exch) / dt_exch,
            v_vox,
            bp,
            extra_rate_amounts_per_s=(d_next - state.field_amount_increment_fmol) / dt_exch,
            xp=xp,
        )
        lj_v = cg.liquid_junction_potential_V(
            d_next,
            p.field_initial_increment_fmol,
            p.field_species_valence,
            v_vox,
            p.temperature,
            p.field_background_ionic_strength_mM,
            xp=xp,
        )
        lj_ok = xp.isfinite(lj_v) & (lj_v >= 0.0) & (lj_v <= p.field_max_liquid_junction_V)
        max_lj_next = xp.maximum(
            state.field_max_lj_potential_V, xp.where(xp.isfinite(lj_v), lj_v, xp.inf)
        )
        df_vol_gauge_p, _, ok_vol_gauge = cg.volume_gauge_bridge_diff_increment_pJ(
            state.field_stage_in_amount_fmol,
            ds,
            safe_sigma,
            v_port,
            p.temperature,
            bp,
            active_port_mask=port_act,
            xp=xp,
        )
        vol_gauge_ok = xp.all(ok_vol_gauge) & xp.all(xp.isfinite(df_vol_gauge_p))
        valid = (
            base_valid
            & sigma_ok
            & c_post_ok
            & ok_exch
            & ok_diff
            & ok_lag_exch
            & ok_lag_next
            & lj_ok
            & vol_gauge_ok
        )
        updates["field_volume_gauge_energy_pJ"] = state.field_volume_gauge_energy_pJ + df_vol_gauge_p
        updates["field_last_interval_slot_debit_fmol"] = slot_debit
        updates["field_max_lj_potential_V"] = max_lj_next
    elif base_mode == "overlapping":
        sigma = state.field_stage_volume_scale
        sigma_ok = xp.all(
            xp.where(port_act, xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma == 1.0)
        )
        safe_sigma = xp.where(
            port_act & xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0
        )
        c_post = xp.where(act_sp, n_now / (safe_sigma[None, :] * v_port), 0.0)
        d_exch, q_stencil_p, df_stage_p, mag_stage_s, slot_debit, ok_exch = (
            cg.unstage_ports_overlapping_increment(
                state.field_amount_increment_fmol,
                n_base,
                state.field_anchored_voxels,
                state.field_anchored_weights,
                safe_sigma,
                state.field_stage_in_amount_fmol,
                ds,
                v_vox,
                p.temperature,
                active_port_mask=port_act,
                volume_ratios=rho,
                xp=xp,
            )
        )
        d_next, _, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, _, ok_diff = (
            cg.adi_cn_3d_step_phase2c_increment(
                d_exch,
                None,
                p,
                p.temperature,
                has_reservoirs=False,
                face_flux_readout=FACE_FLUX_NONE,
                res_ref=None,
                xp=xp,
            )
        )
        rt = 1e-3 * R * p.temperature
        df_vol_gauge_p = xp.where(port_act, rt * species_sum(ds, xp=xp) * xp.log(safe_sigma), 0.0)
        vol_gauge_ok = xp.all(xp.isfinite(df_vol_gauge_p)) & xp.all(
            xp.where(act_sp, xp.isfinite(c_post) & (c_post > 0.0), True)
        )
        valid = base_valid & sigma_ok & ok_exch & ok_diff & vol_gauge_ok
        updates["field_volume_gauge_energy_pJ"] = state.field_volume_gauge_energy_pJ + df_vol_gauge_p
        updates["field_last_interval_slot_debit_fmol"] = slot_debit
    else:
        c_post = xp.where(act_sp, n_now / v_port, 0.0)
        d_exch, q_stencil_p, df_stage_p, mag_stage_s, ok_exch = cg.unstage_ports_increment(
            state.field_amount_increment_fmol,
            n_base,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            state.field_stage_in_amount_fmol,
            ds,
            v_vox,
            p.temperature,
            active_port_mask=port_act,
            volume_ratios=rho,
            xp=xp,
        )
        d_next, _, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, _, ok_diff = (
            cg.adi_cn_3d_step_phase2c_increment(
                d_exch,
                None,
                p,
                p.temperature,
                has_reservoirs=False,
                face_flux_readout=FACE_FLUX_NONE,
                res_ref=None,
                xp=xp,
            )
        )
        valid = base_valid & ok_exch & ok_diff

    nxt = state._replace(
        field_amount_increment_fmol=d_next,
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
        field_substep_elapsed_s=xp.zeros_like(state.field_substep_elapsed_s),
        field_half_phase=xp.zeros((1,), dtype=xp.int64),
        **updates,
    )
    out = type(state)(*(xp.where(valid, a, b) for a, b in zip(nxt, state, strict=True)))
    return out, xp.asarray(valid, dtype=bool)


def _second_half_increment_dormant(state, h, p, active_port_mask, *, base_mode: str, xp):
    port_act = xp.asarray(active_port_mask, dtype=bool)
    act_sp = port_act[None, :]
    step_ok, elapsed_next, at_tick_end = _substep_clock_check(state, h, p, xp=xp)
    phase_ok = state.field_half_phase[0] == 1
    ref_sp = p.field_port_reference_amount_fmol
    inc_now = _gather_species_port(
        state.extracellular_amount_increment,
        p.field_species_rows,
        p.field_port_outside_slots,
        xp=xp,
    )
    now_ok = xp.all(
        xp.where(act_sp, cg._increment_pos_ok(ref_sp, inc_now, xp=xp), xp.isfinite(inc_now))
    )
    n_now = ref_sp + inc_now
    base_valid = step_ok & phase_ok & now_ok
    if base_mode == "buffered":
        ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        inc_bg = state.extracellular_amount_increment[
            p.field_counter_ion_row, p.field_port_outside_slots
        ]
        base_valid = base_valid & xp.all(
            xp.where(port_act, cg._increment_pos_ok(ref_bg, inc_bg, xp=xp), xp.isfinite(inc_bg))
        )
    pending = xp.where(act_sp, state.field_stage_in_increment_fmol - inc_now, 0.0)
    at_end = at_tick_end & (((state.field_step_count[0] + 1) % p.field_exchange_interval_steps) == 0)

    if xp is np:
        if bool(at_end):
            return _second_half_boundary_increment_dormant(
                state, n_now, pending, base_valid, p, port_act, base_mode=base_mode, xp=np
            )
        return _second_half_mid(state, pending, elapsed_next, at_tick_end, base_valid, xp=np)

    import jax

    return jax.lax.cond(
        at_end,
        lambda args: _second_half_boundary_increment_dormant(
            args[0], args[1], args[2], args[3], p, port_act, base_mode=base_mode, xp=xp
        ),
        lambda args: _second_half_mid(args[0], args[2], args[4], args[5], args[3], xp=xp),
        (state, n_now, pending, base_valid, elapsed_next, at_tick_end),
    )


def apply_half_step_increment_dormant(state, h, control, p, active_port_mask, *, base_mode: str, xp):
    if xp is np:
        phase = int(state.field_half_phase[0])
        if phase == 0:
            return _first_half(state, h, p, xp=np)
        if phase == 1:
            return _second_half_increment_dormant(
                state, h, p, active_port_mask, base_mode=base_mode, xp=np
            )
        return state, np.asarray(False, dtype=bool)

    import jax

    return jax.lax.cond(
        state.field_half_phase[0] == 0,
        lambda s: _first_half(s, h, p, xp=xp),
        lambda s: _second_half_increment_dormant(
            s, h, p, active_port_mask, base_mode=base_mode, xp=xp
        ),
        state,
    )


def own_valid_increment_dormant(state, p, *, base_mode: str, check_voxels: bool, xp):
    _, nz, ny, nx = state.field_amount_increment_fmol.shape
    n_vox = nx * ny * nz
    nb4 = p.field_baseline_amount_fmol[:, None, None, None]
    port_act = state.division_active_outside_mask[p.field_port_outside_slots] > 0
    act_sp = port_act[None, :]
    ok = xp.all(cg._increment_pos_ok(nb4, state.field_amount_increment_fmol, xp=xp))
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
        "field_restage_delta_comp_fmol",
        "field_restage_free_energy_pJ",
        "field_stage_inner_energy_pJ",
        "field_last_interval_uptake_fmol",
        "field_debited_fmol",
        "field_interval_sample_time_s",
    ):
        ok &= xp.all(xp.isfinite(getattr(state, name)))
    ok &= xp.all(
        xp.where(
            act_sp,
            xp.isfinite(state.field_interval_uptake_fmol),
            state.field_interval_uptake_fmol == 0.0,
        )
    )
    for name in ("field_sampled_concentration_mM", "field_post_exchange_concentration_mM"):
        arr = getattr(state, name)
        ok &= xp.all(xp.where(act_sp, xp.isfinite(arr) & (arr > 0.0), arr == 0.0))

    n_stage_expected = p.field_port_reference_amount_fmol + state.field_stage_in_increment_fmol
    stage_active_ok = (
        cg._increment_pos_ok(
            p.field_port_reference_amount_fmol, state.field_stage_in_increment_fmol, xp=xp
        )
        & xp.isfinite(state.field_stage_in_amount_fmol)
        & (state.field_stage_in_amount_fmol > 0.0)
        & (
            xp.abs(state.field_stage_in_amount_fmol - n_stage_expected)
            <= 4.0 * np.finfo(float).eps * xp.maximum(xp.abs(n_stage_expected), 1e-300)
        )
    )
    stage_dormant_ok = (state.field_stage_in_increment_fmol == 0.0) & (
        state.field_stage_in_amount_fmol == 0.0
    )
    ok &= xp.all(xp.where(act_sp, stage_active_ok, stage_dormant_ok))

    ok &= xp.all(
        xp.isfinite(state.field_energy_magnitude_pJ) & (state.field_energy_magnitude_pJ >= 0.0)
    )
    ok &= xp.all((state.field_anchored_voxels >= 0) & (state.field_anchored_voxels < n_vox))
    w = state.field_anchored_weights
    w_sum = entity_sum(w, axis=1, xp=xp)
    ok &= xp.all(xp.isfinite(w) & (w >= 0.0)) & xp.all(
        xp.where(
            port_act,
            xp.abs(w_sum - 1.0) <= WEIGHT_SUM_ULPS * np.finfo(float).eps,
            w_sum == 0.0,
        )
    )
    ok &= xp.all(state.field_step_count >= 0) & xp.all(state.field_half_phase == 0)
    elapsed = state.field_substep_elapsed_s[0]
    tick_span = _field_tick_span_s(state.field_step_count[0], p.field_dt_s, xp=xp)
    ok &= xp.isfinite(elapsed) & (elapsed >= 0.0) & (elapsed < tick_span)

    if base_mode in ("overlapping", "buffered"):
        sigma = state.field_stage_volume_scale
        ok &= xp.all(
            xp.where(port_act, xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma == 1.0)
        )
        ok &= xp.all(xp.isfinite(state.field_volume_gauge_energy_pJ))
        ok &= xp.all(xp.isfinite(state.field_last_interval_slot_debit_fmol))

    if base_mode == "buffered":
        ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_fmol))
        ok &= xp.all(xp.isfinite(state.field_counter_ion_restage_delta_comp_fmol))
        ref_bg = p.extracellular_amount_reference[p.field_counter_ion_row, p.field_port_outside_slots]
        inc_bg = state.extracellular_amount_increment[
            p.field_counter_ion_row, p.field_port_outside_slots
        ]
        ok &= xp.all(
            xp.where(port_act, cg._increment_pos_ok(ref_bg, inc_bg, xp=xp), xp.isfinite(inc_bg))
        )
        lj_rec = state.field_max_lj_potential_V
        ok &= xp.all(
            xp.isfinite(lj_rec) & (lj_rec >= 0.0) & (lj_rec <= p.field_max_liquid_junction_V)
        )
        lj_now = cg.liquid_junction_potential_V(
            state.field_amount_increment_fmol,
            p.field_initial_increment_fmol,
            p.field_species_valence,
            p.field_voxel_volume_pL,
            p.temperature,
            p.field_background_ionic_strength_mM,
            xp=xp,
        )
        ok &= xp.isfinite(lj_now) & (lj_now >= 0.0) & (lj_now <= p.field_max_liquid_junction_V)
        if check_voxels:
            bp = _closure_params_from_layout(p)
            if bp.bind_idx.shape[0] > 0:
                s_g = state.field_amount_increment_fmol.shape[0]
                flat = (nb4 + state.field_amount_increment_fmol).reshape((s_g, -1))
                _, _, _, ok_vox = cg.solve_buffered_equilibrium(
                    cg._gather_rows(flat, bp.lig_idx, xp=xp) / p.field_voxel_volume_pL,
                    cg._gather_rows(flat, bp.bind_idx, xp=xp) / p.field_voxel_volume_pL,
                    bp,
                    xp=xp,
                )
                ok &= xp.all(ok_vox)
    if _has_dilute_cap(p):
        ok &= _dilute_volume_fraction_ok(
            state,
            state.field_anchored_voxels,
            state.field_anchored_weights,
            n_vox,
            p,
            active_port_mask=port_act,
            xp=xp,
        )
    return ok


def _live_volume_gauge_bridge_buffered_increment_dormant_pJ(row, p, *, xp):
    port_act = row.division_active_outside_mask[p.field_port_outside_slots] > 0
    bp = _closure_params_from_layout(p)
    d_psi_p, mag_p, _ = cg.volume_gauge_bridge_diff_increment_pJ(
        row.field_stage_in_amount_fmol,
        row.field_interval_uptake_fmol,
        row.field_stage_volume_scale,
        _port_volumes(p),
        p.temperature,
        bp,
        active_port_mask=port_act,
        xp=xp,
    )
    return entity_sum(d_psi_p, axis=None, xp=xp), entity_sum(mag_p, axis=None, xp=xp)


@cache
def dormant_increment_operator(base_mode: str, box_span_xyz: tuple[int, int, int] | None = None):
    """Static dormant-port increment-form variant of cells.operator.continuum_field_exchange@1
    selected ONLY when cells.operator.moving_slot_division@1 is declared alongside
    grid.storage_mode == 'increment' (FR-65/FR-73 Phase B1 + FR-84 Phase 2d).
    Preserves exact D148 static-absence (0-diff jaxprs) on all non-dividing worlds."""
    if base_mode not in ("disjoint", "overlapping", "buffered"):
        raise ConfigError(f"Unknown continuum base_mode {base_mode!r}")
    inc_cls = (
        type(increment_operator(base_mode, FACE_FLUX_NONE, False, False, box_span_xyz))
        if box_span_xyz is not None
        else type(increment_operator(base_mode, FACE_FLUX_NONE, False))
    )
    scoped_reads = {
        "outside_active": (
            Read("current", "event"),
            Read("current", "split"),
            Read("reference", "end"),
        ),
        "extracellular_amount_reference": Read("reference", "event"),
    }
    if base_mode == "disjoint":
        conflicts_view = ("extracellular_volume",)
        scoped_reads["extracellular_volume"] = Read("fixed", "event", scoped=True)
    else:
        conflicts_view = ()

    class DormantIncrementContinuumFieldExchange(inc_cls):
        _DORMANT_KEY = (
            (STORAGE_INCREMENT, base_mode, box_span_xyz)
            if box_span_xyz is not None
            else (STORAGE_INCREMENT, base_mode)
        )
        _BOX_SPAN_XYZ = box_span_xyz
        LAYOUT_FIELDS = (*inc_cls.LAYOUT_FIELDS, *DILUTE_CAP_LAYOUT_FIELDS)
        CONFLICTS_VIEW = conflicts_view
        VIEW_READS = ("outside_active",)
        SCOPED_READS = scoped_reads

        def batch_signature(self, declaration):
            return (
                *super().batch_signature(declaration),
                "dormant_ports",
                declaration.max_dilute_volume_fraction is not None,
            )

        def fixed_working_size(self, spec):
            declaration, _ = _own_entry(spec)
            extra = (
                len(declaration.ports) * spec.execution.capacity + 1
                if declaration.max_dilute_volume_fraction is not None
                else 0
            )
            return super().fixed_working_size(spec) + extra

        def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
            init_act = _initial_port_active(spec, declaration)
            state, layout = bind_increment(
                spec,
                declaration,
                schedule,
                inner_layout,
                base_mode=base_mode,
                face_flux_readout=FACE_FLUX_NONE,
                has_finite_reservoir=False,
                initial_port_active=init_act,
            )
            _bind_dilute_cap_layout(layout, spec, declaration, allow_empty=True)
            return state, layout

        def event(self, state, control, p, *, xp, view=None):
            port_act = _resolve_active_ports(state, p, view)
            return apply_event_increment_dormant(
                state,
                control,
                p,
                port_act,
                base_mode=base_mode,
                box_span_xyz=box_span_xyz,
                xp=xp,
            )

        def half_step(self, state, h, control, p, *, xp, view=None):
            port_act = _resolve_active_ports(state, p, view)
            return apply_half_step_increment_dormant(
                state, h, control, p, port_act, base_mode=base_mode, xp=xp
            )

        def rate_checks(self, state, control, p, valid, *, xp):
            return valid & own_valid_increment_dormant(
                state, p, base_mode=base_mode, check_voxels=False, xp=xp
            )

        def domain_valid(self, state, p, valid, *, xp):
            own = own_valid_increment_dormant(
                state, p, base_mode=base_mode, check_voxels=(base_mode == "buffered"), xp=xp
            )
            return own if valid is None else valid & own

        def ledger_terms(self, result, row, p, *, xp):
            if base_mode == "disjoint":
                return super().ledger_terms(result, row, p, xp=xp)
            s_total, o_cap = row.extracellular_amount_increment.shape
            out_hi = _scatter_species_port(
                -row.field_restage_delta_fmol,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            out_lo = _scatter_species_port(
                -row.field_restage_delta_comp_fmol,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            if base_mode == "buffered":
                out_hi = out_hi + _scatter_row_port(
                    -row.field_counter_ion_restage_delta_fmol,
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
                out_lo = out_lo + _scatter_row_port(
                    -row.field_counter_ion_restage_delta_comp_fmol,
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
            add_outside_pair(result, (out_hi, out_lo), xp=xp)
            add_total_term(result, out_hi, xp=xp)
            add_total_term(result, out_lo, xp=xp)
            if base_mode == "buffered":
                grid_energy = _grid_energy_residual_buffered_increment(row, p, xp=xp)
                live_bridge, _ = _live_volume_gauge_bridge_buffered_increment_dormant_pJ(
                    row, p, xp=xp
                )
            else:
                grid_energy = _grid_energy_residual_increment(row, p, xp=xp)
                live_bridge, _ = _live_volume_gauge_bridge_dormant_pJ(row, p, xp=xp)
            sum_restage_f = entity_sum(row.field_restage_free_energy_pJ, axis=None, xp=xp)
            sum_vol_gauge = entity_sum(row.field_volume_gauge_energy_pJ, axis=None, xp=xp)
            result["energy"] = (
                result["energy"] - sum_restage_f + sum_vol_gauge + live_bridge + grid_energy
            )
            return result, self._own_ledgers_with_energy(row, p, grid_energy, xp=xp)

        def magnitude_terms(self, magnitudes, row, p, *, xp):
            if base_mode == "disjoint":
                return super().magnitude_terms(magnitudes, row, p, xp=xp)
            s_total, o_cap = row.extracellular_amount_increment.shape
            restage_mag = (
                xp.abs(row.field_restage_delta_fmol)
                + xp.abs(row.field_restage_delta_comp_fmol)
                + xp.abs(p.field_port_reference_amount_fmol)
            )
            out_abs = _scatter_species_port(
                restage_mag,
                s_total,
                o_cap,
                p.field_species_rows,
                p.field_port_outside_slots,
                xp=xp,
            )
            if base_mode == "buffered":
                out_abs = out_abs + _scatter_row_port(
                    xp.abs(row.field_counter_ion_restage_delta_fmol)
                    + xp.abs(row.field_counter_ion_restage_delta_comp_fmol),
                    s_total,
                    o_cap,
                    p.field_counter_ion_row,
                    p.field_port_outside_slots,
                    xp=xp,
                )
            magnitudes[1] = magnitudes[1] + out_abs
            magnitudes[2] = magnitudes[2] + entity_sum(out_abs, axis=1, xp=xp)
            if base_mode == "buffered":
                e_mag = _grid_energy_magnitude_buffered_increment(row, p, xp=xp)
                _, live_bridge_mag = _live_volume_gauge_bridge_buffered_increment_dormant_pJ(
                    row, p, xp=xp
                )
            else:
                e_mag = _grid_energy_magnitude_increment(row, p, xp=xp)
                _, live_bridge_mag = _live_volume_gauge_bridge_dormant_pJ(row, p, xp=xp)
            vol_gauge_mag = entity_sum(xp.abs(row.field_volume_gauge_energy_pJ), axis=None, xp=xp)
            e_mag = (
                e_mag
                + vol_gauge_mag
                + live_bridge_mag
                + entity_sum(xp.abs(row.field_restage_free_energy_pJ), axis=None, xp=xp)
            )
            magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
            return magnitudes

    box_tag = (
        f"Box{box_span_xyz[0]}x{box_span_xyz[1]}x{box_span_xyz[2]}"
        if box_span_xyz is not None
        else ""
    )
    DormantIncrementContinuumFieldExchange.__name__ = (
        f"DormantIncrement{base_mode.title()}{box_tag}ContinuumFieldExchange"
    )
    return check_declarations(DormantIncrementContinuumFieldExchange)()


# Static subclass variants surfaced ONLY by cells.registry.declarations (cells.declarations@3);
# runtime OPERATOR / OVERLAP_OPERATOR / BUFFERED_OPERATOR / phase2c_operator / increment_operator
# declarations stay minimal per world for exact D148 static-absence (0-diff jaxprs).
ContinuumFieldExchange.MANIFEST_VARIANTS = (
    OverlappingContinuumFieldExchange,
    BufferedContinuumFieldExchange,
    type(phase2c_operator("overlapping", FACE_FLUX_AXIS_TOTALS, False)),
    type(phase2c_operator("overlapping", FACE_FLUX_FULL_FACES, True)),
    type(increment_operator("overlapping", FACE_FLUX_NONE, False)),
    type(dormant_ports_operator("buffered")),
    type(dormant_increment_operator("buffered")),
)



# ------------------------------------------------------------------ GPU batched field helpers

ANALYTICAL_MODE_SLOPE = 0
ANALYTICAL_MODE_BAND = 1
FIELD_MODE_GRID = 2
ANALYTICAL_PARAMS_LEN = 12


@dataclass(frozen=True)
class AnalyticalFieldParams:
    """Dynamic runtime analytical field parameters passed as a JAX array (0-recompile per geometry).

    Supports:
    - ``mode == ANALYTICAL_MODE_SLOPE`` (0): sigmoidal spatial concentration profile
      ``floor_uM + span_uM / (1 + exp(-dist / (length_scale_um * scale)))``
    - ``mode == ANALYTICAL_MODE_BAND`` (1): diffusing and drifting Gaussian concentration band
      ``floor_uM + (amplitude_uM * sigma_um / width(t)) * exp(-0.5 * dq(t)^2)``
    """

    mode: int
    offset_um: float
    scale: float
    velocity_um_per_s: float
    diffusivity_um2_per_s: float
    sigma_um: float
    center0_um: float
    floor_uM: float
    amplitude_uM: float
    baseline_uM: float
    span_uM: float = 27.0
    length_scale_um: float = 64.0

    @classmethod
    def slope(
        cls,
        *,
        offset_um: float = 0.0,
        scale: float = 1.0,
        floor_uM: float = 5.0,
        span_uM: float = 27.0,
        length_scale_um: float = 64.0,
        baseline_uM: float = 18.5,
    ) -> AnalyticalFieldParams:
        if scale <= 0.0 or length_scale_um <= 0.0 or floor_uM <= 0.0 or baseline_uM <= 0.0:
            raise refusal(
                INVALID_GRID,
                "analytical slope requires positive scale, length_scale_um, floor_uM, baseline_uM",
            )
        return cls(
            mode=ANALYTICAL_MODE_SLOPE,
            offset_um=float(offset_um),
            scale=float(scale),
            velocity_um_per_s=0.0,
            diffusivity_um2_per_s=0.0,
            sigma_um=1.0,
            center0_um=0.0,
            floor_uM=float(floor_uM),
            amplitude_uM=0.0,
            baseline_uM=float(baseline_uM),
            span_uM=float(span_uM),
            length_scale_um=float(length_scale_um),
        )

    @classmethod
    def band(
        cls,
        *,
        offset_um: float = 0.0,
        velocity_um_per_s: float = 0.0,
        diffusivity_um2_per_s: float = 0.0,
        sigma_um: float = 100.0,
        center0_um: float = 0.0,
        floor_uM: float = 5.0,
        amplitude_uM: float = 27.0,
        baseline_uM: float = 18.5,
    ) -> AnalyticalFieldParams:
        if sigma_um <= 0.0 or diffusivity_um2_per_s < 0.0 or floor_uM <= 0.0 or baseline_uM <= 0.0:
            raise refusal(
                INVALID_GRID,
                "analytical band requires sigma_um > 0, diffusivity >= 0, "
                "floor_uM > 0, baseline > 0",
            )
        return cls(
            mode=ANALYTICAL_MODE_BAND,
            offset_um=float(offset_um),
            scale=1.0,
            velocity_um_per_s=float(velocity_um_per_s),
            diffusivity_um2_per_s=float(diffusivity_um2_per_s),
            sigma_um=float(sigma_um),
            center0_um=float(center0_um),
            floor_uM=float(floor_uM),
            amplitude_uM=float(amplitude_uM),
            baseline_uM=float(baseline_uM),
            span_uM=0.0,
            length_scale_um=1.0,
        )

    def to_array(self) -> np.ndarray:
        """Pack into a contiguous length-12 float64 array for dynamic JIT/GPU argument passing."""
        return np.array(
            [
                float(self.mode),
                self.offset_um,
                self.scale,
                self.velocity_um_per_s,
                self.diffusivity_um2_per_s,
                self.sigma_um,
                self.center0_um,
                self.floor_uM,
                self.amplitude_uM,
                self.baseline_uM,
                self.span_uM,
                self.length_scale_um,
            ],
            dtype=np.float64,
        )


def evaluate_analytical_field_uM(
    params_array,
    pos_x_um,
    heading_x,
    speed_um_per_s,
    exchange_dt_s,
    edge_time_s,
    direction_sign,
    *,
    xp=None,
):
    """Evaluate dynamic analytical field concentration (uM) without recompiling per geometry.

    Fully compatible with ``jax.jit``, ``jax.vmap``, and NumPy in binary64.
    """
    if xp is None:
        import jax.numpy as jnp

        xp = jnp
    p = xp.asarray(params_array, dtype=xp.float64)
    mode = p[0]
    offset_um = p[1]
    scale = p[2]
    velocity = p[3]
    diff = p[4]
    sigma = p[5]
    center0 = p[6]
    floor_uM = p[7]
    amplitude = p[8]
    baseline_uM = p[9]
    span_uM = p[10]
    length_scale_um = p[11]

    x0 = xp.asarray(pos_x_um, dtype=xp.float64)
    hx = xp.asarray(heading_x, dtype=xp.float64)
    spd = xp.asarray(speed_um_per_s, dtype=xp.float64)
    dt_ex = xp.asarray(exchange_dt_s, dtype=xp.float64)
    t_edge = xp.asarray(edge_time_s, dtype=xp.float64)
    sgn = xp.asarray(direction_sign, dtype=xp.float64)

    loc = x0 + 0.5 * dt_ex * hx * spd
    dist = offset_um + sgn * loc

    denom_slope = xp.maximum(length_scale_um * scale, 1e-30)
    slope_val = floor_uM + span_uM / (1.0 + xp.exp(-dist / denom_slope))

    tm = t_edge + 0.5 * dt_ex
    width = xp.sqrt(xp.maximum(sigma * sigma + 2.0 * diff * tm, 1e-30))
    dq = (dist - (center0 + velocity * tm)) / width
    band_val = floor_uM + (amplitude * sigma) * xp.exp(-0.5 * dq * dq) / width

    is_slope = mode < 0.5
    spatial_val = xp.where(is_slope, slope_val, band_val)
    return xp.where(sgn == 0.0, baseline_uM, spatial_val)


def _batched_trilinear_stencil(
    positions_m,
    grid_shape_zyx: tuple[int, int, int],
    low_m,
    spacing_m,
    periodic_xyz,
    *,
    xp,
):
    """Compute normalized 8-corner trilinear indices ``(iz, iy, ix)`` and weights ``w``."""
    nz, ny, nx = grid_shape_zyx
    pos = xp.asarray(positions_m, dtype=xp.float64)
    low = xp.asarray(low_m, dtype=xp.float64)
    dx = xp.asarray(spacing_m, dtype=xp.float64)
    per = xp.asarray(periodic_xyz, dtype=bool)
    pos_ok = xp.all(xp.isfinite(pos), axis=-1)
    safe_pos = xp.where(pos_ok[..., None], pos, low)
    if xp is not np:
        import jax

        dx = jax.lax.optimization_barrier(dx)

    def _axis_pair(coord, lo_d, h_d, n_d, is_per):
        u = (coord - lo_d) / h_d - 0.5
        u_np = xp.clip(u, 0.0, float(n_d - 1))
        u_eff = xp.where(is_per, u, u_np)
        i0_raw = xp.floor(u_eff).astype(xp.int32)
        frac_raw = u_eff - i0_raw.astype(xp.float64)
        frac = xp.where(is_per, frac_raw, xp.clip(frac_raw, 0.0, 1.0))
        i0_per = xp.mod(i0_raw, n_d)
        i1_per = xp.mod(i0_raw + 1, n_d)
        i0_cl = xp.clip(i0_raw, 0, n_d - 1)
        i1_cl = xp.clip(i0_raw + 1, 0, n_d - 1)
        i0 = xp.where(is_per, i0_per, i0_cl)
        i1 = xp.where(is_per, i1_per, i1_cl)
        return i0, i1, 1.0 - frac, frac

    ix0, ix1, wx0, wx1 = _axis_pair(safe_pos[..., 0], low[0], dx[0], nx, per[0])
    iy0, iy1, wy0, wy1 = _axis_pair(safe_pos[..., 1], low[1], dx[1], ny, per[1])
    iz0, iz1, wz0, wz1 = _axis_pair(safe_pos[..., 2], low[2], dx[2], nz, per[2])

    iz = xp.stack([iz0, iz0, iz0, iz0, iz1, iz1, iz1, iz1], axis=-1)
    iy = xp.stack([iy0, iy0, iy1, iy1, iy0, iy0, iy1, iy1], axis=-1)
    ix = xp.stack([ix0, ix1, ix0, ix1, ix0, ix1, ix0, ix1], axis=-1)
    w = xp.stack(
        [
            wz0 * wy0 * wx0,
            wz0 * wy0 * wx1,
            wz0 * wy1 * wx0,
            wz0 * wy1 * wx1,
            wz1 * wy0 * wx0,
            wz1 * wy0 * wx1,
            wz1 * wy1 * wx0,
            wz1 * wy1 * wx1,
        ],
        axis=-1,
    )
    return iz, iy, ix, w, pos_ok


def _batched_nearest_indices(
    positions_m,
    grid_shape_zyx: tuple[int, int, int],
    low_m,
    spacing_m,
    periodic_xyz,
    *,
    xp,
):
    """Compute barrier-protected nearest-voxel indices ``(iz, iy, ix)`` and ``pos_ok`` mask."""
    nz, ny, nx = grid_shape_zyx
    pos = xp.asarray(positions_m, dtype=xp.float64)
    low = xp.asarray(low_m, dtype=xp.float64)
    dx = xp.asarray(spacing_m, dtype=xp.float64)
    per = xp.asarray(periodic_xyz, dtype=bool)
    pos_ok = xp.all(xp.isfinite(pos), axis=-1)
    safe_pos = xp.where(pos_ok[..., None], pos, low)
    if xp is not np:
        import jax

        # Prevent XLA constant-folded reciprocal multiplication (1 / dx) on face boundaries;
        # broadcasting to safe_pos.shape preserves exact binary64 division on XLA-CPU B > 1 too.
        dx_b = jax.lax.optimization_barrier(xp.broadcast_to(dx, safe_pos.shape))
        raw_x = xp.floor((safe_pos[..., 0] - low[0]) / dx_b[..., 0]).astype(xp.int32)
        raw_y = xp.floor((safe_pos[..., 1] - low[1]) / dx_b[..., 1]).astype(xp.int32)
        raw_z = xp.floor((safe_pos[..., 2] - low[2]) / dx_b[..., 2]).astype(xp.int32)
    else:
        raw_x = xp.floor((safe_pos[..., 0] - low[0]) / dx[0]).astype(xp.int32)
        raw_y = xp.floor((safe_pos[..., 1] - low[1]) / dx[1]).astype(xp.int32)
        raw_z = xp.floor((safe_pos[..., 2] - low[2]) / dx[2]).astype(xp.int32)
    ix = xp.where(per[0], xp.mod(raw_x, nx), xp.clip(raw_x, 0, nx - 1))
    iy = xp.where(per[1], xp.mod(raw_y, ny), xp.clip(raw_y, 0, ny - 1))
    iz = xp.where(per[2], xp.mod(raw_z, nz), xp.clip(raw_z, 0, nz - 1))
    return iz, iy, ix, pos_ok


def batched_grid_sample_uM(
    grid_conc_uM,
    positions_m,
    *,
    low_m,
    spacing_m,
    periodic_xyz=(False, False, False),
    footprint_kind: str = "trilinear",
    xp=None,
):
    """Sample a 3D ``[Nz, Ny, Nx]`` concentration grid at batched positions ``[..., 3]``."""
    if xp is None:
        import jax.numpy as jnp

        xp = jnp
    grid = xp.asarray(grid_conc_uM, dtype=xp.float64)
    if grid.ndim != 3:
        raise refusal(
            INVALID_GRID, f"batched_grid_sample_uM expects [Nz, Ny, Nx], got {grid.shape}"
        )
    nz, ny, nx = grid.shape
    if footprint_kind == "nearest":
        iz, iy, ix, pos_ok = _batched_nearest_indices(
            positions_m, (nz, ny, nx), low_m, spacing_m, periodic_xyz, xp=xp
        )
        return xp.where(pos_ok, grid[iz, iy, ix], xp.nan)
    if footprint_kind != "trilinear":
        raise refusal(INVALID_GRID, f"unsupported batched footprint_kind {footprint_kind!r}")
    iz, iy, ix, w, pos_ok = _batched_trilinear_stencil(
        positions_m, (nz, ny, nx), low_m, spacing_m, periodic_xyz, xp=xp
    )
    vals = grid[iz, iy, ix]
    # Explicit fixed-order 8-corner sum (deterministic on CPU/GPU and species-sum-guard clean).
    sampled = sum(w[..., k] * vals[..., k] for k in range(8))
    return xp.where(pos_ok, sampled, xp.nan)


def batched_grid_exchange_debit(
    grid_amount_fmol,
    positions_m,
    uptake_fmol,
    *,
    low_m,
    spacing_m,
    periodic_xyz=(False, False, False),
    footprint_kind: str = "trilinear",
    xp=None,
):
    """Conservatively sample and debit ``uptake_fmol [B]`` from a 3D ``[Nz, Ny, Nx]`` grid.

    Returns ``(new_grid_amount_fmol, sampled_amount_fmol, valid)`` preserving exact material
    conservation ``sum(new_grid_amount_fmol) + sum(uptake_fmol) == sum(grid_amount_fmol)`` across
    overlapping swimmer footprints on both CPU and deterministic GPU.
    """
    if xp is None:
        import jax.numpy as jnp

        xp = jnp
    grid = xp.asarray(grid_amount_fmol, dtype=xp.float64)
    if grid.ndim != 3:
        raise refusal(
            INVALID_GRID, f"batched_grid_exchange_debit expects [Nz, Ny, Nx], got {grid.shape}"
        )
    nz, ny, nx = grid.shape
    uptake = xp.asarray(uptake_fmol, dtype=xp.float64)
    grid_in_ok = xp.all(xp.isfinite(grid) & (grid > 0.0))
    uptake_ok = xp.all(xp.isfinite(uptake))

    if footprint_kind == "nearest":
        iz, iy, ix, pos_ok = _batched_nearest_indices(
            positions_m, (nz, ny, nx), low_m, spacing_m, periodic_xyz, xp=xp
        )
        sampled = xp.where(pos_ok, grid[iz, iy, ix], xp.nan)
        eff_uptake = xp.where(pos_ok, uptake, xp.nan)
        if xp is np:
            new_grid = np.array(grid, dtype=np.float64, copy=True)
            np.add.at(new_grid, (iz, iy, ix), -eff_uptake)
        else:
            new_grid = grid.at[iz, iy, ix].add(-eff_uptake)
    elif footprint_kind == "trilinear":
        iz, iy, ix, w, pos_ok = _batched_trilinear_stencil(
            positions_m, (nz, ny, nx), low_m, spacing_m, periodic_xyz, xp=xp
        )
        vals = grid[iz, iy, ix]
        # Explicit fixed-order 8-corner sum (deterministic on CPU/GPU and species-sum-guard clean).
        sampled = xp.where(pos_ok, sum(w[..., k] * vals[..., k] for k in range(8)), xp.nan)
        eff_uptake = xp.where(pos_ok, uptake, xp.nan)
        debits = eff_uptake[..., None] * w
        if xp is np:
            new_grid = np.array(grid, dtype=np.float64, copy=True)
            np.add.at(
                new_grid,
                (iz.reshape(-1), iy.reshape(-1), ix.reshape(-1)),
                -debits.reshape(-1),
            )
        else:
            new_grid = grid.at[iz.reshape(-1), iy.reshape(-1), ix.reshape(-1)].add(
                -debits.reshape(-1)
            )
    else:
        raise refusal(INVALID_GRID, f"unsupported batched footprint_kind {footprint_kind!r}")

    valid = (
        grid_in_ok
        & uptake_ok
        & xp.all(pos_ok)
        & xp.all(xp.isfinite(new_grid) & (new_grid > 0.0))
        & xp.all(xp.isfinite(sampled))
    )
    return new_grid, sampled, valid
