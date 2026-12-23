"""Live / event-time public motor control, moving-port field coupling, and propulsion readouts
(FR-87 + FR-88).

See docs/LIVE_MOTOR_CONTROL_DESIGN.md (FR-87) and docs/LIVE_MOVING_FIELD_SESSION_DESIGN.md (FR-88).
Provides `LiveMotorSession` and immutable readout/coupling types for online, closed-loop, or
event-driven control of `cells.kind.transporter@1` rotors and `cells.operator.continuum_field_exchange@1`
moving ports on `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1`
(CPU FP64):

- Compiles the fixed-width masked rollout (`runner._compiled_window_rollout`) and optional
  `row_checks.DeviceRowChecks` executable **once** (`compile_count == 1`,
  `row_checks_compile_count == 1`), executing arbitrary sequences of live rotor and moving-port
  updates with zero JAX re-tracing or XLA recompilation.
- Uses the exact zero-anchored event-split lattice matching `cells.execution.grid.EventGrid` and
  D283 same-instant / near-miss rules so online trajectories agree bit-for-bit with offline FR-84 +
  FR-85 replay (`export_replay_spec()`), preserving any prescribed piecewise-linear trajectory
  prefix verbatim and appending exact hold-waypoint live suffixes.
- Enforces atomic validation (strong exception guarantee) across `set_rotor_controls`,
  `set_port_positions`, `set_controls`, and `set_propulsion_couplings`, including complete-block
  `GrandResistanceCoupling` Schur-complement mechanical consistency across every load-changing API.
- Persists and restores complete checkpoints through untouched `cells.records.io.write_snapshot`
  and `load_snapshot` (`cells_complete_numerical_checkpoint`, schema v1; zero D239 `continuity=`
  bypass). Standard schema-v1 snapshots guarantee bitwise-identical numerical continuation under
  identical subsequent control/position inputs; autonomous closed-loop restart additionally
  requires the caller to persist and restore external pose/orientation, controller memory/RNG, and
  runtime propulsion bindings / host boundary counters (`load_snapshot(..., propulsion=...)`).
"""

from __future__ import annotations

import copy
import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions import surface_pump_v3_spec as pump_v3_spec
from cells.definitions.specs import ConfigError, SimulationSpec, parse_spec
from cells.execution import blas_threads, row_checks, runner, schedule, windows
from cells.execution import energy_check as energy
from cells.execution import grid as event_grid
from cells.execution.devices import execution_device
from cells.execution.errors import NumericalError
from cells.execution.resources import fixed_bytes, row_bytes
from cells.execution.state import Checkpoint, initialise
from cells.execution.windows import DEFAULT_POLICY, WindowPolicy
from cells.kinds import proton_buffer, transporter
from cells.laws.electrochemistry import F, R
from cells.laws.mechanics import overdamped_rotor as rotor_law
from cells.laws.reactions import rapid_proton_buffer as proton_closure
from cells.models import surface_pump_v3
from cells.numerics import clock_instants, gpu_eft, surface_imex
from cells.numerics import continuum_grid as cg
from cells.operators import cell_growth as growth_op_mod
from cells.operators import continuum_field_exchange as cfe
from cells.operators import moving_slot_division as msd_op
from cells.operators import species_reactions as rxn_op_mod
from cells.records import io as records_io
from cells.records import relations as rel
from cells.registry import buffered_proton_composition as bpc
from cells.registry.models import get_model

SUPPORTED_MODELS = frozenset((pump_v3_spec.MODEL_ID, composite_spec.MODEL_ID))
_FIXED_DT_ALWAYS = frozenset()
_LIQUID_ROUTING_ID = "cells.operator.liquid_routing@1"
_PN_NM_PER_N_M = 1e21
_AXIS_BOUNDARY_RULES = ("strict", "periodic", "reflect", "clamp")
_EQUIL_SYM_RTOL = 1e-12
_EQUIL_MIN_EIG = 1e-12
_ORIENTATION_TOL = 1e-10
_DIVISION_META_FILE = "live_division_meta.json"
_DIVISION_RECORDS_FILE = "division_records.npz"
_RELATIONS_STATUS_FILE = "session_status.json"
_UNMODELLED_AGENT_SOURCE = "source:unmodelled_agent"
_ROD_VOLUME_REL_TOL = 4.0 * float(np.finfo(np.float64).eps)


def _lineage_carrier_id(key_int: int) -> str:
    s, c = rel.key_parts(int(key_int))
    return rel.entity_id("carrier", f"{s}_{c}")


def _lineage_event_id(parent_key_int: int) -> str:
    s, c = rel.key_parts(int(parent_key_int))
    return rel.entity_id("event", f"division/{s}_{c}")


def _rodrigues_so3(rot_vec: np.ndarray) -> np.ndarray:
    """Exact SO(3) matrix exponential exp([rot_vec]_x) for a 3D rotation vector."""
    v = np.asarray(rot_vec, dtype=np.float64)
    theta2 = float(np.dot(v, v))
    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    if theta2 < 1e-12:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        theta = math.sqrt(theta2)
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * k + b * (k @ k)


def _norm_zero(x: float) -> float:
    return 0.0 if x == 0.0 else float(x)


def _readonly_copy(arr: Any, *, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _solve_lower(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact forward substitution L @ Y = B for lower-triangular L [n, n] and RHS B [n, m]."""
    n = L.shape[0]
    Y = np.zeros_like(B, dtype=np.float64)
    for i in range(n):
        s = L[i, :i] @ Y[:i, :] if i > 0 else 0.0
        Y[i, :] = (B[i, :] - s) / L[i, i]
    return Y


def _solve_upper_from_lower_T(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact back substitution L.T @ X = B for lower-triangular L [n, n] and RHS B [n, m]."""
    n = L.shape[0]
    X = np.zeros_like(B, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        s = L[i + 1 :, i] @ X[i + 1 :, :] if i + 1 < n else 0.0
        X[i, :] = (B[i, :] - s) / L[i, i]
    return X


def _parse_rotor_ids_tuple(rotor_ids: Any, where: str) -> tuple[str, ...]:
    if isinstance(rotor_ids, (str, bytes, bytearray)) or not isinstance(rotor_ids, Sequence):
        raise ConfigError(f"live_session_invalid_propulsion: {where} must be a non-empty sequence of rotor IDs")
    out = tuple(rotor_ids)
    if not out:
        raise ConfigError(f"live_session_invalid_propulsion: {where} must be non-empty")
    seen: set[str] = set()
    for rid in out:
        if type(rid) is not str or not rid:
            raise ConfigError(
                f"live_session_invalid_propulsion: {where} entries must be non-empty strings (got {rid!r})"
            )
        if rid in seen:
            raise ConfigError(
                f"live_session_invalid_propulsion: duplicate rotor ID {rid!r} in {where}"
            )
        seen.add(rid)
    return out


def _parse_real_matrix_2d(
    mat: Any, rows: int, cols: int, where: str, prefix: str = "live_session_invalid_propulsion"
) -> np.ndarray:
    if isinstance(mat, np.ndarray):
        if mat.ndim != 2 or mat.shape != (rows, cols):
            raise ConfigError(f"{prefix}: {where} must have shape ({rows}, {cols}), got {mat.shape}")
        if mat.dtype.kind not in ("f", "i", "u"):
            raise ConfigError(f"{prefix}: {where} requires real numeric dtype, got {mat.dtype}")
        arr = np.array(mat, dtype=np.float64, copy=True)
        if not bool(np.all(np.isfinite(arr))):
            raise ConfigError(f"{prefix}: {where} contains non-finite values")
        return arr
    if isinstance(mat, Sequence) and not isinstance(mat, (str, bytes, bytearray)):
        if len(mat) != rows:
            raise ConfigError(f"{prefix}: {where} must have {rows} rows, got {len(mat)}")
        parsed_rows: list[list[float]] = []
        for i, row in enumerate(mat):
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or row.shape != (cols,):
                    raise ConfigError(f"{prefix}: {where}[{i}] must have length {cols}")
                if row.dtype.kind not in ("f", "i", "u"):
                    raise ConfigError(f"{prefix}: {where}[{i}] requires real numeric dtype, got {row.dtype}")
                vals = [_finite_real(v.item(), f"{where}[{i}][{j}]", prefix=prefix) for j, v in enumerate(row)]
            elif isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)):
                if len(row) != cols:
                    raise ConfigError(f"{prefix}: {where}[{i}] must have length {cols}, got {len(row)}")
                vals = [_finite_real(v, f"{where}[{i}][{j}]", prefix=prefix) for j, v in enumerate(row)]
            else:
                raise ConfigError(f"{prefix}: {where}[{i}] must be a length-{cols} numeric sequence")
            parsed_rows.append(vals)
        return np.asarray(parsed_rows, dtype=np.float64)
    raise ConfigError(f"{prefix}: {where} must be a {rows}x{cols} numeric 2D array or sequence")


def _parse_vec3(val: Any, where: str, prefix: str = "live_session_invalid_port_position") -> tuple[float, float, float]:
    if isinstance(val, np.ndarray):
        if val.ndim != 1 or val.shape != (3,):
            raise ConfigError(f"{prefix}: {where} must have shape (3,), got {val.shape}")
        if val.dtype.kind not in ("f", "i", "u"):
            raise ConfigError(f"{prefix}: {where} requires real numeric dtype, got {val.dtype}")
        raw_vals = [val[0].item(), val[1].item(), val[2].item()]
    elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        if len(val) != 3:
            raise ConfigError(f"{prefix}: {where} must have length 3, got {len(val)}")
        raw_vals = list(val)
    else:
        raise ConfigError(f"{prefix}: {where} must be a length-3 numeric vector")
    return (
        _finite_real(raw_vals[0], f"{where}[0]", prefix=prefix),
        _finite_real(raw_vals[1], f"{where}[1]", prefix=prefix),
        _finite_real(raw_vals[2], f"{where}[2]", prefix=prefix),
    )


def _validate_orientation_matrix(val: Any, where: str) -> np.ndarray:
    q = _parse_real_matrix_2d(val, 3, 3, where, prefix="live_session_invalid_orientation")
    orth_err = float(np.max(np.abs(q.T @ q - np.eye(3, dtype=np.float64))))
    det_val = float(np.linalg.det(q))
    if not (math.isfinite(orth_err) and math.isfinite(det_val)):
        raise ConfigError(f"live_session_invalid_orientation: {where} is not a valid rotation matrix")
    if orth_err > _ORIENTATION_TOL or abs(det_val - 1.0) > _ORIENTATION_TOL:
        raise ConfigError(
            f"live_session_invalid_orientation: {where} must be in SO(3) "
            f"(||Q^T Q - I||_inf={orth_err:.3e}, det={det_val:.6f})"
        )
    q.setflags(write=False)
    return q


def _equilibrated_grand_resistance_solve(
    mat: np.ndarray, g: int
) -> tuple[tuple[tuple[float, ...], ...], np.ndarray, np.ndarray, np.ndarray]:
    """Validate and factor a mixed-unit SI (6+G)x(6+G) SPD grand resistance matrix strictly in
    symmetrically Jacobi-equilibrated coordinates, returning (sym_tuple, M_v, M_Omega, R_eff_pN_nm)."""
    n = 6 + g
    diag = np.diag(mat)
    if not bool(np.all(np.isfinite(diag) & (diag > 0.0))):
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling diagonal entries must be strictly positive"
        )
    for i in range(n):
        for j in range(i + 1, n):
            scale_ij = math.sqrt(float(diag[i]) * float(diag[j]))
            if abs(float(mat[i, j] - mat[j, i])) > _EQUIL_SYM_RTOL * scale_ij:
                raise ConfigError(
                    "live_session_invalid_propulsion: GrandResistanceCoupling matrix_si is not "
                    f"symmetric at ({i},{j}): {mat[i, j]!r} vs {mat[j, i]!r}"
                )
    r_sym = 0.5 * (mat + mat.T)
    diag_sym = np.diag(r_sym)
    inv_sqrt_d = 1.0 / np.sqrt(diag_sym)
    r_hat = r_sym * inv_sqrt_d[:, None] * inv_sqrt_d[None, :]
    r_hat = 0.5 * (r_hat + r_hat.T)

    eigvals = np.linalg.eigvalsh(r_hat)
    if not bool(np.all(np.isfinite(eigvals))) or float(eigvals[0]) <= _EQUIL_MIN_EIG:
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling matrix_si is not symmetric "
            f"positive definite in equilibrated coordinates (lambda_min={float(eigvals[0]):.3e})"
        )
    try:
        l_hat_full = np.linalg.cholesky(r_hat)
    except np.linalg.LinAlgError:
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling equilibrated Cholesky failed"
        ) from None
    if not bool(np.all(np.isfinite(l_hat_full) & (np.diag(l_hat_full) > 0.0))):
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling equilibrated Cholesky has non-positive pivot"
        )

    r_bb = r_sym[:6, :6]
    r_bs = r_sym[:6, 6:]
    r_ss = r_sym[6:, 6:]
    inv_sqrt_db = inv_sqrt_d[:6]
    r_hat_bb = r_bb * inv_sqrt_db[:, None] * inv_sqrt_db[None, :]
    r_hat_bb = 0.5 * (r_hat_bb + r_hat_bb.T)
    try:
        l_hat_bb = np.linalg.cholesky(r_hat_bb)
    except np.linalg.LinAlgError:
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling body block R_BB Cholesky failed"
        ) from None

    rhs_scaled = inv_sqrt_db[:, None] * r_bs  # [6, G]
    Y = _solve_lower(l_hat_bb, rhs_scaled)
    Z = _solve_upper_from_lower_T(l_hat_bb, Y)
    m_uw = -inv_sqrt_db[:, None] * Z  # [6, G]
    r_eff_si = r_ss - Y.T @ Y
    r_eff_si = 0.5 * (r_eff_si + r_eff_si.T)
    r_eff_pn_nm = _PN_NM_PER_N_M * r_eff_si

    if not bool(np.all(np.isfinite(m_uw))) or not bool(np.all(np.isfinite(r_eff_pn_nm))):
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling Schur complement produced non-finite values"
        )
    try:
        l_eff = np.linalg.cholesky(r_eff_pn_nm)
    except np.linalg.LinAlgError:
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling Schur complement R_eff is not SPD"
        ) from None
    if not bool(np.all(np.isfinite(l_eff) & (np.diag(l_eff) > 0.0))):
        raise ConfigError(
            "live_session_invalid_propulsion: GrandResistanceCoupling Schur complement R_eff Cholesky failed"
        )

    m_v = _readonly_copy(m_uw[:3, :])
    m_omega = _readonly_copy(m_uw[3:, :])
    r_eff_ro = _readonly_copy(r_eff_pn_nm)
    sym_tuple = tuple(tuple(_norm_zero(float(r_sym[i, j])) for j in range(n)) for i in range(n))
    return sym_tuple, m_v, m_omega, r_eff_ro


@dataclass(frozen=True)
class LiveRotorControlSnapshot:
    """Immutable record of staged physical rotor controls effective from `time` onward."""

    time: float
    directions: Mapping[str, int]
    coupling_resistance: Mapping[str, tuple[tuple[float, ...], ...]]
    coupling_per: Mapping[str, str]
    drag: Mapping[str, float]
    drag_per: Mapping[str, str]
    torque: Mapping[str, float]
    locked: Mapping[str, int]
    is_control_change: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": float(self.time),
            "directions": {k: int(v) for k, v in self.directions.items()},
            "coupling_resistance": {
                k: [list(row) for row in mat] for k, mat in self.coupling_resistance.items()
            },
            "coupling_per": dict(self.coupling_per),
            "drag": {k: float(v) for k, v in self.drag.items()},
            "drag_per": dict(self.drag_per),
            "torque": {k: float(v) for k, v in self.torque.items()},
            "locked": {k: int(v) for k, v in self.locked.items()},
            "is_control_change": bool(self.is_control_change),
        }


@dataclass(frozen=True)
class LivePortPositionSnapshot:
    """Immutable record of staged canonical port positions effective from `time` onward."""

    time: float
    step_index: int
    positions_m: Mapping[str, tuple[float, float, float]]
    wrap_increments: Mapping[str, tuple[int, int, int]]
    reflection_increments: Mapping[str, tuple[int, int, int]]
    clamped_axes: Mapping[str, tuple[bool, bool, bool]]
    is_position_change: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": float(self.time),
            "step_index": int(self.step_index),
            "positions_m": {k: [float(c) for c in v] for k, v in self.positions_m.items()},
            "wrap_increments": {k: [int(c) for c in v] for k, v in self.wrap_increments.items()},
            "reflection_increments": {
                k: [int(c) for c in v] for k, v in self.reflection_increments.items()
            },
            "clamped_axes": {k: [bool(c) for c in v] for k, v in self.clamped_axes.items()},
            "is_position_change": bool(self.is_position_change),
        }


@dataclass(frozen=True)
class PortBoundaryMapping:
    """Pure, side-effect-free result of `LiveMotorSession.map_port_positions`."""

    positions_m: Mapping[str, tuple[float, float, float]]
    positions_array_m: np.ndarray
    velocities_m_per_s: Mapping[str, tuple[float, float, float]] | None
    velocities_array_m_per_s: np.ndarray | None
    wrap_counts: Mapping[str, tuple[int, int, int]]
    reflection_counts: Mapping[str, tuple[int, int, int]]
    velocity_signs: Mapping[str, tuple[int, int, int]]
    clamped: Mapping[str, tuple[bool, bool, bool]]


@dataclass(frozen=True)
class LiveGrowthRateSnapshot:
    """Immutable record of staged physical cell-growth rates effective from `time` onward."""

    time: float
    step_index: int
    volume_rates_pL_per_s: Mapping[str, float]
    area_rates_m2_per_s: Mapping[str, float]
    is_rate_change: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": float(self.time),
            "step_index": int(self.step_index),
            "volume_rates_pL_per_s": {k: float(v) for k, v in self.volume_rates_pL_per_s.items()},
            "area_rates_m2_per_s": {k: float(v) for k, v in self.area_rates_m2_per_s.items()},
            "is_rate_change": bool(self.is_rate_change),
        }


@dataclass(frozen=True)
class LiveControlUpdateResult:
    """Result of an atomic combined `LiveMotorSession.set_controls(...)` transaction."""

    rotors: LiveRotorControlSnapshot | None
    ports: LivePortPositionSnapshot | None
    growth: LiveGrowthRateSnapshot | None = None


@dataclass(frozen=True)
class LiveFieldReadout:
    """Read-only, alias-free snapshot of continuum-port and local extracellular concentrations."""

    time: float
    species_ids: tuple[str, ...]
    outside_node_ids: tuple[str, ...]
    field_species_ids: tuple[str, ...]
    port_ids: tuple[str, ...]
    port_outside_nodes: tuple[str, ...]
    port_cell_ids: tuple[tuple[str, ...], ...]
    sample_time_s: np.ndarray
    sampled_concentration_mM: np.ndarray
    post_exchange_concentration_mM: np.ndarray
    stage_volume_scale: np.ndarray
    anchored_voxels: np.ndarray
    anchored_weights: np.ndarray
    sampled_pH: np.ndarray | None
    max_liquid_junction_V: float | None
    live_outside_concentration_mM: np.ndarray
    live_port_concentration_mM: np.ndarray
    live_outside_pH: np.ndarray | None
    live_cell_pH: np.ndarray | None


@dataclass(frozen=True)
class LiveFieldSample:
    """Read-only raw-voxel (and optional buffered-equilibrium) field preview at candidate positions."""

    time: float
    field_species_ids: tuple[str, ...]
    port_ids: tuple[str, ...]
    positions_m: Mapping[str, tuple[float, float, float]]
    staged_amount_fmol: np.ndarray
    sampled_concentration_mM: np.ndarray
    stage_volume_scale: np.ndarray
    anchored_voxels: np.ndarray
    anchored_weights: np.ndarray
    sampled_pH: np.ndarray | None
    mapping: PortBoundaryMapping | None = None


@dataclass(frozen=True)
class LiveExtentsReadout:
    """Cumulative signed transport, reaction, rotary, and field-exchange extents at `time`."""

    time: float
    cycle_population_ids: tuple[str, ...]
    rotor_ids: tuple[str, ...]
    cycle_extent_fmol: np.ndarray
    rotor_angle_rad: np.ndarray
    rotor_geared_turn_rad: np.ndarray | None
    reaction_route_ids: tuple[tuple[str, str], ...]
    reaction_extent_fmol: np.ndarray | None
    field_species_ids: tuple[str, ...]
    port_ids: tuple[str, ...]
    field_debited_fmol: np.ndarray | None
    field_interval_uptake_fmol: np.ndarray | None
    field_last_interval_uptake_fmol: np.ndarray | None
    field_last_interval_slot_debit_fmol: np.ndarray | None


@dataclass(frozen=True)
class LiveSegmentExtents:
    """End-of-segment cumulative extents paired with exact signed per-segment increments."""

    start_time: float
    end_time: float
    end: LiveExtentsReadout
    delta_cycle_extent_fmol: np.ndarray
    delta_rotor_angle_rad: np.ndarray
    delta_reaction_extent_fmol: np.ndarray | None
    delta_field_uptake_fmol: np.ndarray | None


@dataclass(frozen=True)
class GrandResistanceCoupling:
    """General linear low-Reynolds rigid-body + G-shaft SPD grand resistance matrix (SI units).

    `matrix_si` has shape (6 + G, 6 + G) in basis (v_x, v_y, v_z [m/s], Omega_x, Omega_y,
    Omega_z [rad/s], omega_0, ..., omega_{G-1} [rad/s]) with conjugate wrench/torque
    (F [N], T [N*m], tau_shaft [N*m]).

    In FR-88 v1, must match a complete supported physical rotor-load block in the session's
    `RotorDeclaration` (either a complete declared `RotorCoupling` group or a single uncoupled
    rotor); Schur-complement consistency against active/candidate physical resistance is enforced
    across every load-changing API (`__init__`, `load_snapshot`, `set_propulsion_couplings`,
    `set_controls`, and inherited `set_rotor_controls`).
    """

    rotor_ids: tuple[str, ...]
    matrix_si: tuple[tuple[float, ...], ...]
    coupling_id: str | None = None
    tolerance_rtol: float = 1e-10
    _m_v: np.ndarray = field(init=False, repr=False, compare=False)
    _m_omega: np.ndarray = field(init=False, repr=False, compare=False)
    _r_eff_pn_nm: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        rids = _parse_rotor_ids_tuple(self.rotor_ids, "GrandResistanceCoupling.rotor_ids")
        if self.coupling_id is not None and (type(self.coupling_id) is not str or not self.coupling_id):
            raise ConfigError(
                "live_session_invalid_propulsion: GrandResistanceCoupling.coupling_id must be None or a non-empty string"
            )
        rtol = _positive_real(
            self.tolerance_rtol,
            "GrandResistanceCoupling.tolerance_rtol",
            prefix="live_session_invalid_propulsion",
        )
        g = len(rids)
        arr = _parse_real_matrix_2d(
            self.matrix_si, 6 + g, 6 + g, "GrandResistanceCoupling.matrix_si"
        )
        sym_tuple, m_v, m_omega, r_eff_pn_nm = _equilibrated_grand_resistance_solve(arr, g)
        object.__setattr__(self, "rotor_ids", rids)
        object.__setattr__(self, "matrix_si", sym_tuple)
        object.__setattr__(self, "tolerance_rtol", rtol)
        object.__setattr__(self, "_m_v", m_v)
        object.__setattr__(self, "_m_omega", m_omega)
        object.__setattr__(self, "_r_eff_pn_nm", r_eff_pn_nm)

    def effective_shaft_resistance_pN_nm_s_per_rad(self) -> np.ndarray:
        """Return a read-only copy of the equilibrated Schur complement 1e21 * R_eff [G, G]."""
        return _readonly_copy(self._r_eff_pn_nm)

    def propulsion_mobility(self) -> tuple[np.ndarray, np.ndarray]:
        """Return read-only copies of (M_v [3, G] in m/rad, M_Omega [3, G] dimensionless)."""
        return _readonly_copy(self._m_v), _readonly_copy(self._m_omega)


@dataclass(frozen=True)
class PropulsionMobilityCoupling:
    """Direct general linear kinematic propulsion map: v_body = M_v @ omega, Omega_body = M_Omega @ omega.

    Declared purely as a kinematic velocity projection carrying no resistance blocks; validation
    checks rotor-ID membership, matrix shape/finiteness, and optional `coupling_id` rotor-set
    match, and explicitly does NOT cross-check against `coupling_resistance` or `drag`.
    """

    rotor_ids: tuple[str, ...]
    linear_m_per_rad: tuple[tuple[float, ...], ...]
    angular_per_rad: tuple[tuple[float, ...], ...]
    coupling_id: str | None = None
    _m_v: np.ndarray = field(init=False, repr=False, compare=False)
    _m_omega: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        rids = _parse_rotor_ids_tuple(self.rotor_ids, "PropulsionMobilityCoupling.rotor_ids")
        if self.coupling_id is not None and (type(self.coupling_id) is not str or not self.coupling_id):
            raise ConfigError(
                "live_session_invalid_propulsion: PropulsionMobilityCoupling.coupling_id must be None or a non-empty string"
            )
        g = len(rids)
        m_v = _parse_real_matrix_2d(
            self.linear_m_per_rad, 3, g, "PropulsionMobilityCoupling.linear_m_per_rad"
        )
        m_omega = _parse_real_matrix_2d(
            self.angular_per_rad, 3, g, "PropulsionMobilityCoupling.angular_per_rad"
        )
        lin_tuple = tuple(tuple(_norm_zero(float(m_v[i, j])) for j in range(g)) for i in range(3))
        ang_tuple = tuple(tuple(_norm_zero(float(m_omega[i, j])) for j in range(g)) for i in range(3))
        object.__setattr__(self, "rotor_ids", rids)
        object.__setattr__(self, "linear_m_per_rad", lin_tuple)
        object.__setattr__(self, "angular_per_rad", ang_tuple)
        object.__setattr__(self, "_m_v", _readonly_copy(m_v))
        object.__setattr__(self, "_m_omega", _readonly_copy(m_omega))

    def propulsion_mobility(self) -> tuple[np.ndarray, np.ndarray]:
        """Return read-only copies of (M_v [3, G] in m/rad, M_Omega [3, G] dimensionless)."""
        return _readonly_copy(self._m_v), _readonly_copy(self._m_omega)


def spherocylinder_body_resistance_si(
    length_m: float,
    radius_m: float,
    viscosity_Pa_s: float,
    *,
    body_axis: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Pure deterministic closed-form Stokes resistance tensor R_BB(L, R; eta) [6, 6] in SI units
    for a rod / spherocylinder of total length L and radius R (Tirado & Garcia de la Torre
    1979, 1980; Design §2.5).

    Supported diameter-based aspect ratios p = L / (2 * R):
    - Exact isotropic Stokes sphere limit at L = 2 * R (|p - 1| <= 1e-12):
      gamma_par = gamma_perp = 6 * pi * eta * R,
      gamma_r_par = gamma_r_perp = 8 * pi * eta * R^3.
    - Tirado & Garcia de la Torre cylinder range p in [2, 30] (with 1e-12 endpoint tolerance),
      with cylinder axial roll resistance gamma_r_par = 4 * pi * eta * R^2 * L.

    Aspect ratios outside {p = 1} U [2, 30] are refused with ConfigError.
    Basis: (v_x, v_y, v_z [m/s], Omega_x, Omega_y, Omega_z [rad/s]).
    """
    L = _positive_real(length_m, "length_m", prefix="live_session_invalid_propulsion")
    R = _positive_real(radius_m, "radius_m", prefix="live_session_invalid_propulsion")
    eta = _positive_real(viscosity_Pa_s, "viscosity_Pa_s", prefix="live_session_invalid_propulsion")
    if L < 2.0 * R * (1.0 - 1e-12):
        raise ConfigError(
            f"live_session_invalid_propulsion: spherocylinder length_m={L!r} must satisfy "
            f"exact sphere limit L = 2*radius_m={2.0 * R!r} or Tirado range p = L/(2R) in [2, 30]"
        )
    axis_t = _parse_vec3(body_axis, "body_axis", prefix="live_session_invalid_propulsion")
    axis = np.asarray(axis_t, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ConfigError("live_session_invalid_propulsion: body_axis must be a non-zero 3-vector")
    e = axis / norm

    p = L / (2.0 * R)
    if abs(p - 1.0) <= 1e-12:
        gamma_trans = 6.0 * math.pi * eta * R
        gamma_rot = 8.0 * math.pi * eta * (R**3)
        r_bb = np.zeros((6, 6), dtype=np.float64)
        r_bb[:3, :3] = gamma_trans * np.eye(3, dtype=np.float64)
        r_bb[3:, 3:] = gamma_rot * np.eye(3, dtype=np.float64)
        return _readonly_copy(r_bb)

    if p < 2.0 - 1e-12 or p > 30.0 * (1.0 + 1e-12):
        raise ConfigError(
            f"live_session_invalid_propulsion: spherocylinder aspect ratio p = L/(2R) = {p!r} "
            f"(length_m={L!r}, radius_m={R!r}) is outside the supported Tirado range "
            "p = L/(2R) in [2, 30] and exact sphere limit L = 2R"
        )

    inv_p = 1.0 / p
    ln_p = math.log(p)
    d_par = ln_p - 0.207 + 0.980 * inv_p - 0.133 * inv_p * inv_p
    d_perp = ln_p + 0.839 + 0.185 * inv_p + 0.233 * inv_p * inv_p
    d_rperp = ln_p - 0.662 + 0.917 * inv_p - 0.050 * inv_p * inv_p
    if d_par <= 0.0 or d_perp <= 0.0 or d_rperp <= 0.0:
        raise ConfigError(
            f"live_session_invalid_propulsion: invalid aspect ratio p=L/(2R)={p!r} yields "
            "non-positive drag denominator"
        )
    gamma_par = (2.0 * math.pi * eta * L) / d_par
    gamma_perp = (4.0 * math.pi * eta * L) / d_perp
    gamma_r_par = 4.0 * math.pi * eta * R * R * L
    gamma_r_perp = (math.pi * eta * (L**3)) / (3.0 * d_rperp)

    p_par = np.outer(e, e)
    p_perp = np.eye(3, dtype=np.float64) - p_par
    r_bb = np.zeros((6, 6), dtype=np.float64)
    r_bb[:3, :3] = gamma_par * p_par + gamma_perp * p_perp
    r_bb[3:, 3:] = gamma_r_par * p_par + gamma_r_perp * p_perp
    return _readonly_copy(r_bb)


def spherocylinder_grand_resistance(
    length_m: float,
    radius_m: float,
    viscosity_Pa_s: float,
    flagellar_blocks: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    body_axis: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
    coupling_id: str | None = None,
    tolerance_rtol: float = 1e-10,
) -> GrandResistanceCoupling:
    """Build an SPD `GrandResistanceCoupling` combining the closed-form spherocylinder body
    resistance R_BB(L, R; eta) with caller-supplied flagellar shaft blocks (Design §2.5).

    `flagellar_blocks` may be either:
    - a mapping with keys `rotor_ids`, `R_BW` (or `r_bw`, shape `[6, G]`), `R_WW` (or `r_ww`,
      shape `[G, G]`), and optional `R_BB_extra` (or `r_bb_extra`, shape `[6, 6]`), `coupling_id`,
      `tolerance_rtol`; or
    - a non-empty sequence of per-flagellum mappings, each with `rotor_id`, `R_BW` (or `r_bw`,
      length-6 vector), `R_WW` (or `r_ww`, positive scalar), and optional `R_BB_extra` (`[6, 6]`).
    """
    r_bb = np.array(
        spherocylinder_body_resistance_si(length_m, radius_m, viscosity_Pa_s, body_axis=body_axis),
        dtype=np.float64,
        copy=True,
    )
    eff_cid = coupling_id
    eff_rtol = tolerance_rtol

    if isinstance(flagellar_blocks, Mapping):
        if "rotor_ids" not in flagellar_blocks:
            raise ConfigError(
                "live_session_invalid_propulsion: flagellar_blocks mapping requires 'rotor_ids'"
            )
        rids = _parse_rotor_ids_tuple(flagellar_blocks["rotor_ids"], "flagellar_blocks.rotor_ids")
        g = len(rids)
        raw_bw = flagellar_blocks.get("R_BW", flagellar_blocks.get("r_bw"))
        raw_ww = flagellar_blocks.get("R_WW", flagellar_blocks.get("r_ww"))
        if raw_bw is None or raw_ww is None:
            raise ConfigError(
                "live_session_invalid_propulsion: flagellar_blocks mapping requires 'R_BW' and 'R_WW'"
            )
        r_bw = _parse_real_matrix_2d(raw_bw, 6, g, "flagellar_blocks.R_BW")
        r_ww = _parse_real_matrix_2d(raw_ww, g, g, "flagellar_blocks.R_WW")
        raw_extra = flagellar_blocks.get("R_BB_extra", flagellar_blocks.get("r_bb_extra"))
        if raw_extra is not None:
            r_bb = r_bb + _parse_real_matrix_2d(raw_extra, 6, 6, "flagellar_blocks.R_BB_extra")
        if eff_cid is None and "coupling_id" in flagellar_blocks:
            eff_cid = flagellar_blocks["coupling_id"]
        if "tolerance_rtol" in flagellar_blocks:
            eff_rtol = flagellar_blocks["tolerance_rtol"]
    elif isinstance(flagellar_blocks, Sequence) and not isinstance(
        flagellar_blocks, (str, bytes)
    ):
        if not flagellar_blocks:
            raise ConfigError(
                "live_session_invalid_propulsion: flagellar_blocks sequence must be non-empty"
            )
        rids_list: list[str] = []
        bw_cols: list[np.ndarray] = []
        ww_diag: list[float] = []
        for idx, blk in enumerate(flagellar_blocks):
            if not isinstance(blk, Mapping):
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}] must be a mapping"
                )
            rid = blk.get("rotor_id")
            if type(rid) is not str or not rid:
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}].rotor_id must be a non-empty string"
                )
            raw_bw = blk.get("R_BW", blk.get("r_bw"))
            raw_ww = blk.get("R_WW", blk.get("r_ww"))
            if raw_bw is None or raw_ww is None:
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}] requires 'R_BW' and 'R_WW'"
                )
            if isinstance(raw_bw, (str, bytes)):
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}].R_BW must be a 1D finite length-6 vector"
                )
            raw_bw_obj = np.asarray(raw_bw)
            if raw_bw_obj.ndim != 1 or raw_bw_obj.shape != (6,):
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}].R_BW must have 1D shape (6,) (got {raw_bw_obj.shape})"
                )
            if raw_bw_obj.dtype == bool or any(isinstance(v, bool) for v in raw_bw_obj.tolist()):
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}].R_BW entries must be finite reals"
                )
            try:
                bw_arr = np.asarray(raw_bw_obj, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}].R_BW must contain finite reals"
                ) from exc
            if not np.all(np.isfinite(bw_arr)):
                raise ConfigError(
                    f"live_session_invalid_propulsion: flagellar_blocks[{idx}].R_BW must be a finite length-6 vector"
                )
            ww_val = _positive_real(
                raw_ww, f"flagellar_blocks[{idx}].R_WW", prefix="live_session_invalid_propulsion"
            )
            raw_extra = blk.get("R_BB_extra", blk.get("r_bb_extra"))
            if raw_extra is not None:
                r_bb = r_bb + _parse_real_matrix_2d(
                    raw_extra, 6, 6, f"flagellar_blocks[{idx}].R_BB_extra"
                )
            rids_list.append(rid)
            bw_cols.append(bw_arr)
            ww_diag.append(ww_val)
        rids = _parse_rotor_ids_tuple(rids_list, "flagellar_blocks.rotor_ids")
        g = len(rids)
        r_bw = np.column_stack(bw_cols)
        r_ww = np.diag(np.asarray(ww_diag, dtype=np.float64))
    else:
        raise ConfigError(
            "live_session_invalid_propulsion: flagellar_blocks must be a mapping or sequence of mappings"
        )

    mat = np.zeros((6 + g, 6 + g), dtype=np.float64)
    mat[:6, :6] = r_bb
    mat[:6, 6:] = r_bw
    mat[6:, :6] = r_bw.T
    mat[6:, 6:] = r_ww
    return GrandResistanceCoupling(
        rotor_ids=rids,
        matrix_si=mat,
        coupling_id=eff_cid,
        tolerance_rtol=eff_rtol,
    )


PropulsionCoupling = GrandResistanceCoupling | PropulsionMobilityCoupling


@dataclass(frozen=True)
class BodyPropulsionState:
    """Instantaneous (and optional exact angle-integrated body-frame) rigid-body propulsion state.

    `body_frame_integrated_displacement_m = M_v @ delta_theta_phys` is the exact integral of
    body-frame linear velocity under a constant coupling map; it equals fixed-lab displacement ONLY
    when body orientation is constant (Omega == 0). For a turning body, lab-frame displacement
    requires integrating evolving orientation in the outer caller:
    Delta_x_lab = integral Q(t) M_v omega_phys(t) dt with dQ/dt = Q [Omega_body]_x.
    """

    body_id: str
    rotor_ids: tuple[str, ...]
    frame: Literal["body", "lab"]
    rotor_speed_rad_s: np.ndarray
    linear_velocity_m_per_s: np.ndarray
    angular_velocity_rad_per_s: np.ndarray
    body_frame_integrated_displacement_m: np.ndarray | None = None
    body_frame_integrated_rotation_rad: np.ndarray | None = None
    body_frame_mean_linear_velocity_m_per_s: np.ndarray | None = None
    body_frame_mean_angular_velocity_rad_per_s: np.ndarray | None = None
    total_viscous_power_pJ_s: float | None = None


@dataclass(frozen=True)
class BodyPropulsionStep:
    """Side-effect-free rigid-body pose integration step returned by `step_propulsion(...)`."""

    body_id: str
    rotor_ids: tuple[str, ...]
    position_m: np.ndarray
    raw_position_m: np.ndarray
    orientation: np.ndarray
    displacement_lab_m: np.ndarray
    rotation_body_rad: np.ndarray
    propulsion_state: BodyPropulsionState
    mapping: PortBoundaryMapping | None = None


@dataclass(frozen=True)
class LiveDivisionEvent:
    """Immutable record of one realized Option-2 division event on `LiveMotorSession`."""

    time: float
    step_index: int
    mother_cell_id: str
    daughter_cell_id: str
    mother_slot_index: int
    daughter_slot_index: int
    volume_fraction: float
    area_fraction: float
    rotor_fraction: float
    mother_carrier_id: str
    daughter1_carrier_id: str
    daughter2_carrier_id: str
    event_id: str
    mother_position_m: tuple[float, float, float] | None = None
    daughter_position_m: tuple[float, float, float] | None = None
    split_work_pJ: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": float(self.time),
            "step_index": int(self.step_index),
            "mother_cell_id": self.mother_cell_id,
            "daughter_cell_id": self.daughter_cell_id,
            "mother_slot_index": int(self.mother_slot_index),
            "daughter_slot_index": int(self.daughter_slot_index),
            "volume_fraction": float(self.volume_fraction),
            "area_fraction": float(self.area_fraction),
            "rotor_fraction": float(self.rotor_fraction),
            "mother_carrier_id": self.mother_carrier_id,
            "daughter1_carrier_id": self.daughter1_carrier_id,
            "daughter2_carrier_id": self.daughter2_carrier_id,
            "event_id": self.event_id,
            "mother_position_m": (
                [float(c) for c in self.mother_position_m]
                if self.mother_position_m is not None
                else None
            ),
            "daughter_position_m": (
                [float(c) for c in self.daughter_position_m]
                if self.daughter_position_m is not None
                else None
            ),
            "split_work_pJ": float(self.split_work_pJ),
        }


@dataclass(frozen=True)
class _DivisionPlacement:
    """Chronological rigid-body split placement recorded at a realized division instant."""

    mother_cell_id: str
    daughter_cell_id: str
    volume_fraction: float
    separation_axis: tuple[float, float, float]
    separation_m: float


@dataclass(frozen=True)
class LiveDivisionResult:
    """Result of one `LiveMotorSession.divide_cell(...)` or triggered division evaluation."""

    executed: bool
    status: Literal["active", "incomplete"]
    incomplete_reason: str | None
    trigger_cell_id: str
    time: float
    step_index: int
    event: LiveDivisionEvent | None = None
    rotors: LiveRotorControlSnapshot | None = None
    ports: LivePortPositionSnapshot | None = None
    growth: LiveGrowthRateSnapshot | None = None
    _placement: _DivisionPlacement | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class DivisionThresholdRule:
    """Host size-threshold trigger configuration evaluated at exchange boundaries (FR-73 Phase B2)."""

    volume_pL: float | None = None
    area_m2: float | None = None
    length_m: float | None = None
    volume_fraction: float = 0.5
    area_fraction: float | None = None
    rotor_fraction: float | None = None
    separation_axis: tuple[float, float, float] | None = None
    separation_m: float | None = None
    boundary_mode: str | tuple[str, str, str] = "grid_reflect"
    wall_margin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    auto_trigger: bool = False


@dataclass(frozen=True)
class _PropulsionSubSegment:
    """Chronological per-sub-interval propulsion coupling, rotor travel, and boundary splits."""

    couplings: Mapping[str, PropulsionCoupling]
    delta_rotor_angle_rad: np.ndarray
    dt: float
    end_propulsion: Mapping[str, BodyPropulsionState] | None = None
    divisions: tuple[_DivisionPlacement, ...] = ()


@dataclass(frozen=True)
class _BoundarySnapshot:
    """Immutable sparse boundary state persisted at a mutation instant `time`."""

    time: float
    step_index: int
    placements: tuple[_DivisionPlacement, ...]
    propulsion: Mapping[str, PropulsionCoupling]
    end_propulsion: Mapping[str, BodyPropulsionState] | None
    port_positions: LivePortPositionSnapshot | None = None


@dataclass(frozen=True)
class LiveSegmentResult:
    """Checked result of one `LiveMotorSession.advance_to` / `advance_by` call."""

    start_time: float
    end_time: float
    start_step: int
    end_step: int
    executed_steps: int
    times: np.ndarray
    checkpoint: Checkpoint
    controls: LiveRotorControlSnapshot
    observations: Any
    diagnostics: dict[str, float]
    timings: dict[str, float]
    snapped_events: tuple[tuple[float, float], ...] = ()
    row_checks: dict[str, Any] | None = None
    port_positions: LivePortPositionSnapshot | None = None
    field_readout: LiveFieldReadout | None = None
    extents: LiveSegmentExtents | None = None
    propulsion: Mapping[str, BodyPropulsionState] | None = None
    divisions: tuple[LiveDivisionResult, ...] = ()
    _propulsion_subsegments: tuple[_PropulsionSubSegment, ...] | None = field(
        default=None, repr=False, compare=False
    )
    _start_port_positions: LivePortPositionSnapshot | None = field(
        default=None, repr=False, compare=False
    )
    _end_port_positions: LivePortPositionSnapshot | None = field(
        default=None, repr=False, compare=False
    )
    _start_active_cell_ids: tuple[str, ...] | None = field(
        default=None, repr=False, compare=False
    )
    _session_token: object | None = field(
        default=None, repr=False, compare=False
    )


def _strict_int(
    value: Any, where: str, prefix: str = "live_session_invalid_control"
) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{prefix}: {where} must be a strict integer")
    if type(value) is int:
        return value
    if isinstance(value, np.integer):
        return int(value)
    raise ConfigError(f"{prefix}: {where} must be a strict integer, got {value!r}")


def _finite_real(value: Any, where: str, prefix: str = "live_session_invalid_control") -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{prefix}: {where} must be a finite real number")
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            out = float(value)
        except OverflowError as exc:
            raise ConfigError(f"{prefix}: {where} exceeds float64 range") from exc
        if math.isfinite(out):
            return out
    raise ConfigError(f"{prefix}: {where} must be a finite real number, got {value!r}")


def _positive_real(value: Any, where: str, prefix: str = "live_session_invalid_control") -> float:
    out = _finite_real(value, where, prefix=prefix)
    if out <= 0.0:
        raise ConfigError(f"{prefix}: {where} must be strictly positive, got {value!r}")
    return out


def _capability_flag(value: Any, name: str) -> bool | Literal["auto"]:
    if value == "auto" or type(value) is bool:
        return value
    raise ConfigError(
        f"live_session_invalid_control: {name} must be 'auto', True, or False (got {value!r})"
    )


def _extract_rotor_declaration(spec: SimulationSpec) -> transporter.RotorDeclaration:
    model_id = getattr(spec.model, "id", None)
    if isinstance(spec.model, composite_spec.CompositeModel):
        model_id = composite_spec.MODEL_ID
    elif isinstance(spec.model, pump_v3_spec.SurfacePumpChannelModel):
        model_id = pump_v3_spec.MODEL_ID
    if model_id not in SUPPORTED_MODELS:
        raise ConfigError(
            "live_session_unsupported_model: LiveMotorSession supports only "
            f"{pump_v3_spec.MODEL_ID} and {composite_spec.MODEL_ID} (got {model_id!r})"
        )
    kinds = dict(getattr(spec.model, "kinds", ()))
    declaration = kinds.get(transporter.KIND_ID)
    if not isinstance(declaration, transporter.RotorDeclaration) or not declaration.rotors:
        raise ConfigError(
            "live_session_no_rotors: LiveMotorSession requires a declared "
            f"{transporter.KIND_ID} RotorDeclaration with at least one rotor"
        )
    return declaration


def _rotor_schedule_series_names(declaration: transporter.RotorDeclaration) -> set[str]:
    names: set[str] = set()
    for r in declaration.rotors:
        names.add(transporter.torque_series(r.id))
        names.add(transporter.lock_series(r.id))
        names.add(transporter.direction_series(r.id))
        names.add(transporter.drag_series(r.id))
    for c in declaration.couplings:
        g = len(c.rotors)
        for i in range(g):
            for j in range(i, g):
                names.add(transporter.resistance_series(c.id, i, j))
    return names


def _check_no_future_rotor_schedules(
    spec: SimulationSpec, declaration: transporter.RotorDeclaration, start_time: float
) -> None:
    kind_sched = dict(getattr(spec.experiment, "kinds", ())).get(transporter.KIND_ID)
    if kind_sched is None:
        return
    rotor_names = _rotor_schedule_series_names(declaration)
    for series_id, points in kind_sched.series:
        if series_id not in rotor_names:
            continue
        for t, _ in points:
            if t > start_time and not clock_instants.same_instant(t, start_time):
                raise ConfigError(
                    f"live_session_future_rotor_schedule: input spec declares offline rotor "
                    f"schedule {series_id!r} at t={t!r} s > start_time={start_time!r} s; omit "
                    "future offline rotor schedules when driving a LiveMotorSession"
                )


def _fixed_dt_operators(spec: SimulationSpec) -> tuple[str, ...]:
    if not isinstance(spec.model, composite_spec.CompositeModel):
        return ()
    found: list[str] = []
    for op, _, sched_data in composite_spec.entries(spec):
        if op.LAW_ID in _FIXED_DT_ALWAYS:
            found.append(op.LAW_ID)
        elif op.LAW_ID == _LIQUID_ROUTING_ID:
            if bool(getattr(sched_data, "events", ())) or bool(getattr(sched_data, "flows", ())):
                found.append(op.LAW_ID)
    return tuple(found)


def _normalize_spec_capabilities(
    spec: SimulationSpec,
    declaration: transporter.RotorDeclaration,
    *,
    enable_direction: bool,
    enable_resistance: bool,
    enable_drag: bool,
    live_drag_ids: frozenset[str],
) -> SimulationSpec:
    """Seed trivial t=0.0 FR-85 entries on a copy of `spec` so `ScheduledRotorEntry` exposes the
    enabled dynamic control leaves with zero changes to offline models or traced kernels."""
    need_dir = enable_direction and not declaration.scheduled_direction
    need_res = enable_resistance and not declaration.scheduled_resistance
    need_drag = enable_drag and not declaration.scheduled_drag
    if not (need_dir or need_res or need_drag):
        return spec

    raw = copy.deepcopy(spec.to_dict())
    exp = raw["experiment"]

    if need_dir or need_drag:
        existing_rc = exp.get(transporter.ROTOR_SCHEDULE_KEY, [])
        by_rotor = {entry["rotor_id"]: copy.deepcopy(entry) for entry in existing_rc}
        if need_dir:
            for r in declaration.rotors:
                if not r.turned:
                    continue
                entry = by_rotor.setdefault(r.id, {"rotor_id": r.id})
                if "direction" not in entry:
                    entry["direction"] = [{"time": 0.0, transporter.DIRECTION_VALUE: 1}]
        if need_drag:
            for r in declaration.rotors:
                if r.id not in live_drag_ids:
                    continue
                entry = by_rotor.setdefault(r.id, {"rotor_id": r.id})
                if "drag" not in entry:
                    entry["drag"] = [{"time": 0.0, transporter.DRAG_VALUE: float(r.drag_value)}]
        exp[transporter.ROTOR_SCHEDULE_KEY] = [
            by_rotor[r.id] for r in declaration.rotors if r.id in by_rotor
        ]

    if need_res:
        existing_rcc = exp.get(transporter.ROTOR_COUPLING_SCHEDULE_KEY, [])
        by_coupling = {entry["coupling_id"]: copy.deepcopy(entry) for entry in existing_rcc}
        for c in declaration.couplings:
            if c.id not in by_coupling:
                by_coupling[c.id] = {
                    "coupling_id": c.id,
                    "per": c.resistance_per,
                    "resistance": [
                        {
                            "time": 0.0,
                            "matrix": [list(row) for row in c.resistance_value],
                        }
                    ],
                }
        exp[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
            by_coupling[c.id] for c in declaration.couplings if c.id in by_coupling
        ]

    return parse_spec(raw)


def _snapshot_values_equal(a: LiveRotorControlSnapshot, b: LiveRotorControlSnapshot) -> bool:
    return (
        dict(a.directions) == dict(b.directions)
        and dict(a.coupling_resistance) == dict(b.coupling_resistance)
        and dict(a.drag) == dict(b.drag)
        and dict(a.torque) == dict(b.torque)
        and dict(a.locked) == dict(b.locked)
    )


def _reconstruct_history_from_spec(
    spec: SimulationSpec,
    declaration: transporter.RotorDeclaration,
    coupled_ids: frozenset[str],
    up_to_time: float,
) -> list[LiveRotorControlSnapshot]:
    """Reconstruct canonical `LiveRotorControlSnapshot` history up to `up_to_time` from `spec`."""
    kind_sched = dict(getattr(spec.experiment, "kinds", ())).get(transporter.KIND_ID)
    sched_names = set() if kind_sched is None else set(kind_sched.names)
    rotor_names = _rotor_schedule_series_names(declaration)

    times_set = {0.0}
    if kind_sched is not None:
        for sid, pts in kind_sched.series:
            if sid not in rotor_names:
                continue
            for t, _ in pts:
                if t <= up_to_time or clock_instants.same_instant(t, up_to_time):
                    times_set.add(float(t))
    times_sorted = sorted(times_set)

    coupling_per = MappingProxyType({c.id: c.resistance_per for c in declaration.couplings})
    uncoupled = tuple(r for r in declaration.rotors if r.id not in coupled_ids)
    drag_per = MappingProxyType({r.id: r.drag_per for r in uncoupled})

    def eval_series(name: str, t_val: float, default: float) -> float:
        if name in sched_names:
            return float(kind_sched.values(name, [t_val])[0])
        return float(default)

    history: list[LiveRotorControlSnapshot] = []
    for idx_t, t_val in enumerate(times_sorted):
        dirs = MappingProxyType(
            {
                r.id: int(round(eval_series(transporter.direction_series(r.id), t_val, 1.0)))
                for r in declaration.rotors
            }
        )
        drags = MappingProxyType(
            {
                r.id: float(eval_series(transporter.drag_series(r.id), t_val, r.drag_value))
                for r in uncoupled
            }
        )
        torques = MappingProxyType(
            {
                r.id: float(eval_series(transporter.torque_series(r.id), t_val, 0.0))
                for r in declaration.rotors
            }
        )
        locks = MappingProxyType(
            {
                r.id: int(round(eval_series(transporter.lock_series(r.id), t_val, 0.0)))
                for r in declaration.rotors
            }
        )
        res_dict: dict[str, tuple[tuple[float, ...], ...]] = {}
        for c in declaration.couplings:
            g = len(c.rotors)
            if transporter.resistance_series(c.id, 0, 0) in sched_names:
                mat = [[0.0] * g for _ in range(g)]
                for i in range(g):
                    for j in range(i, g):
                        v = eval_series(transporter.resistance_series(c.id, i, j), t_val, 0.0)
                        mat[i][j] = v
                        mat[j][i] = v
                res_dict[c.id] = tuple(tuple(row) for row in mat)
            else:
                # Use symmetrized declared resistance value for consistency.
                _, sym_decl, _ = transporter.validate_live_spd_matrix(
                    [list(row) for row in c.resistance_value],
                    g,
                    c.resistance_per,
                    f"coupling {c.id!r}",
                )
                res_dict[c.id] = sym_decl
        res = MappingProxyType(res_dict)

        snap = LiveRotorControlSnapshot(
            time=float(t_val),
            directions=dirs,
            coupling_resistance=res,
            coupling_per=coupling_per,
            drag=drags,
            drag_per=drag_per,
            torque=torques,
            locked=locks,
            is_control_change=True,
        )
        if idx_t > 0 and _snapshot_values_equal(history[-1], snap):
            snap = replace(snap, is_control_change=False)
        history.append(snap)
    return history


def _extract_cell_growth(
    spec: SimulationSpec,
) -> tuple[Any, growth_op_mod.CellGrowthDeclaration, tuple[growth_op_mod.CellGrowthSchedule, ...]] | None:
    if not isinstance(spec.model, composite_spec.CompositeModel):
        return None
    for op, decl, sched in composite_spec.entries(spec):
        if op.LAW_ID == growth_op_mod.LAW_ID:
            return op, decl, sched
    return None


def _extract_moving_slot_division(
    spec: SimulationSpec,
) -> (
    tuple[
        Any,
        msd_op.MovingSlotDivisionDeclaration,
        tuple[msd_op.DivisionEvent, ...],
    ]
    | None
):
    if not isinstance(spec.model, composite_spec.CompositeModel):
        return None
    for op, decl, sched in composite_spec.entries(spec):
        if op.LAW_ID == msd_op.LAW_ID:
            return op, decl, sched
    return None


def _reconstruct_growth_history(
    declaration: growth_op_mod.CellGrowthDeclaration,
    schedules: tuple[growth_op_mod.CellGrowthSchedule, ...],
    start_time: float,
    grid: event_grid.EventGrid,
) -> list[LiveGrowthRateSnapshot]:
    times: set[float] = {0.0}
    for s in schedules:
        for c in s.changes:
            if c.time <= start_time or clock_instants.same_instant(c.time, start_time):
                times.add(float(c.time))
    ordered = sorted(times)
    sched_by_cell = {s.cell_id: s for s in schedules}
    history: list[LiveGrowthRateSnapshot] = []
    for t_val in ordered:
        step_k = int(grid.exact_index(t_val))
        if history and history[-1].step_index == step_k:
            continue
        t_exact = float(grid[step_k])
        vols: dict[str, float] = {}
        areas: dict[str, float] = {}
        for c in declaration.cells:
            vr, ar = growth_op_mod.rates_at(sched_by_cell[c.cell_id], t_exact)
            vols[c.cell_id] = _norm_zero(float(vr))
            areas[c.cell_id] = _norm_zero(float(ar))
        is_change = (
            not history
            or vols != dict(history[-1].volume_rates_pL_per_s)
            or areas != dict(history[-1].area_rates_m2_per_s)
        )
        history.append(
            LiveGrowthRateSnapshot(
                time=t_exact,
                step_index=step_k,
                volume_rates_pL_per_s=MappingProxyType(vols),
                area_rates_m2_per_s=MappingProxyType(areas),
                is_rate_change=is_change,
            )
        )
    return history


def _extract_continuum_field(
    spec: SimulationSpec,
) -> tuple[Any, cfe.ContinuumFieldDeclaration, cfe.TrajectorySchedule] | None:
    if not isinstance(spec.model, composite_spec.CompositeModel):
        return None
    for op, decl, sched in composite_spec.entries(spec):
        if op.LAW_ID == cfe.LAW_ID:
            return op, decl, sched
    return None


def _extract_reactions(spec: SimulationSpec) -> tuple[Any, rxn_op_mod.Reactions] | None:
    if not isinstance(spec.model, composite_spec.CompositeModel):
        return None
    for op, decl, _ in composite_spec.entries(spec):
        if op.LAW_ID == rxn_op_mod.LAW_ID:
            return op, decl
    return None


def _extract_proton_buffer(
    spec: SimulationSpec,
) -> proton_buffer.Declaration | proton_buffer.GeneralDeclaration | None:
    kinds = dict(getattr(spec.model, "kinds", ()))
    decl = kinds.get(proton_buffer.KIND_ID)
    if isinstance(decl, (proton_buffer.Declaration, proton_buffer.GeneralDeclaration)):
        return decl
    return None


def _eval_waypoints_at_step(
    waypoints: tuple[cfe.Waypoint, ...], step_index: int, dt: float
) -> tuple[float, float, float]:
    """Evaluate piecewise-linear `waypoints` at exact integer step `step_index` using the exact
    FP64 arithmetic of `continuum_field_exchange.apply_event`."""
    t_k = float(step_index) * dt
    t0, p0, vel = cfe._segment_at(waypoints, t_k)
    return tuple(_norm_zero(float(p0[d]) + (t_k - float(t0)) * float(vel[d])) for d in range(3))


def _resolve_boundary_rules(
    boundary_mode: Any,
    wall_margin_m: Any,
    low_m: tuple[float, float, float],
    high_m: tuple[float, float, float],
    periodic_xyz: tuple[bool, bool, bool],
) -> tuple[tuple[str, str, str], tuple[float, float, float]]:
    """Validate and resolve per-axis kinematic boundary rules and wall margins fail-closed against
    the grid's PDE boundary topology (`grid.boundaries`)."""
    margins = _parse_vec3(
        wall_margin_m, "wall_margin_m", prefix="live_session_boundary_rule_mismatch"
    )
    if isinstance(boundary_mode, str):
        if boundary_mode == "strict":
            rules: tuple[str, str, str] = ("strict", "strict", "strict")
        elif boundary_mode == "grid_reflect":
            rules = tuple("periodic" if periodic_xyz[d] else "reflect" for d in range(3))  # type: ignore[assignment]
        else:
            raise ConfigError(
                "live_session_boundary_rule_mismatch: unknown boundary_mode "
                f"{boundary_mode!r}; expected 'strict', 'grid_reflect', or a 3-tuple of axis rules"
            )
    elif isinstance(boundary_mode, Sequence) and not isinstance(boundary_mode, (bytes, bytearray)):
        if len(boundary_mode) != 3:
            raise ConfigError(
                "live_session_boundary_rule_mismatch: per-axis boundary_mode must have length 3, "
                f"got {len(boundary_mode)}"
            )
        parsed_rules: list[str] = []
        for d, rule in enumerate(boundary_mode):
            if type(rule) is not str or rule not in _AXIS_BOUNDARY_RULES:
                raise ConfigError(
                    f"live_session_boundary_rule_mismatch: axis {d} rule {rule!r} must be one of "
                    f"{_AXIS_BOUNDARY_RULES}"
                )
            parsed_rules.append(rule)
        rules = (parsed_rules[0], parsed_rules[1], parsed_rules[2])
    else:
        raise ConfigError(
            "live_session_boundary_rule_mismatch: boundary_mode must be 'strict', 'grid_reflect', "
            f"or a 3-tuple of axis rules (got {boundary_mode!r})"
        )

    for d in range(3):
        axis_name = ("x", "y", "z")[d]
        span = float(high_m[d]) - float(low_m[d])
        m_d = margins[d]
        if m_d < 0.0:
            raise ConfigError(
                f"live_session_boundary_rule_mismatch: wall_margin_m[{axis_name}]={m_d!r} must be >= 0"
            )
        if periodic_xyz[d] and m_d != 0.0:
            raise ConfigError(
                f"live_session_boundary_rule_mismatch: periodic axis {axis_name!r} requires "
                f"wall_margin_m=0.0 (got {m_d!r})"
            )
        if 2.0 * m_d >= span:
            raise ConfigError(
                f"live_session_boundary_rule_mismatch: 2 * wall_margin_m[{axis_name}]={2.0 * m_d!r} "
                f"must be strictly less than axis length {span!r}"
            )
        r_d = rules[d]
        if r_d == "periodic" and not periodic_xyz[d]:
            raise ConfigError(
                f"live_session_boundary_rule_mismatch: rule 'periodic' refused on non-periodic "
                f"PDE axis {axis_name!r}"
            )
        if r_d in ("reflect", "clamp") and periodic_xyz[d]:
            raise ConfigError(
                f"live_session_boundary_rule_mismatch: rule {r_d!r} refused on periodic PDE axis "
                f"{axis_name!r}"
            )
    return rules, tuple(_norm_zero(m) for m in margins)  # type: ignore[return-value]


def _map_axis_coord(
    x: float, low: float, high: float, rule: str, margin: float, where: str
) -> tuple[float, int, int, int, bool]:
    """Map one 1D coordinate into [low + margin, high - margin] (or half-open [low, high) for
    periodic) using exact cancellation-free wall-distance reflection and IEEE-754 wrap guards.
    Returns (mapped_x, wrap_count, reflection_count, velocity_sign, clamped)."""
    lo_eff = low + margin
    hi_eff = high - margin
    span = hi_eff - lo_eff
    if rule == "strict":
        if not (lo_eff <= x <= hi_eff):
            raise ConfigError(
                f"live_session_port_out_of_bounds: {where}={x!r} m lies outside "
                f"[{lo_eff!r}, {hi_eff!r}] m under boundary_mode='strict'"
            )
        return _norm_zero(x), 0, 0, 1, False
    if rule == "periodic":
        length = high - low
        ratio = (x - low) / length
        if not math.isfinite(ratio):
            raise ConfigError(
                f"live_session_invalid_port_position: {where}={x!r} m overflows periodic "
                f"reduction over domain length {length!r} m"
            )
        wrap = math.floor(ratio)
        u = (x - low) - wrap * length
        if u < 0.0:
            u += length
            wrap -= 1
        mapped = low + u
        if mapped >= high:
            mapped = low
            wrap += 1
        elif mapped < low:
            mapped = low
        return _norm_zero(mapped), int(wrap), 0, 1, False
    if rule == "reflect":
        if lo_eff <= x <= hi_eff:
            return _norm_zero(x), 0, 0, 1, False
        if x < lo_eff:
            d_wall = lo_eff - x
            ratio = d_wall / span
            if not math.isfinite(ratio):
                raise ConfigError(
                    f"live_session_invalid_port_position: {where}={x!r} m overflows reflection "
                    f"reduction over span {span!r} m"
                )
            q = math.floor(ratio)
            r = max(0.0, min(span, d_wall - q * span))
            mapped = (lo_eff + r) if (q % 2 == 0) else (hi_eff - r)
        else:
            d_wall = x - hi_eff
            ratio = d_wall / span
            if not math.isfinite(ratio):
                raise ConfigError(
                    f"live_session_invalid_port_position: {where}={x!r} m overflows reflection "
                    f"reduction over span {span!r} m"
                )
            q = math.floor(ratio)
            r = max(0.0, min(span, d_wall - q * span))
            mapped = (hi_eff - r) if (q % 2 == 0) else (lo_eff + r)
        count = int(q) + 1
        vel_sign = -1 if (count % 2 == 1) else 1
        mapped = min(hi_eff, max(lo_eff, mapped))
        return _norm_zero(mapped), 0, count, vel_sign, False
    if rule == "clamp":
        if x < lo_eff:
            return _norm_zero(lo_eff), 0, 0, 0, True
        if x > hi_eff:
            return _norm_zero(hi_eff), 0, 0, 0, True
        return _norm_zero(x), 0, 0, 1, False
    raise ConfigError(f"live_session_boundary_rule_mismatch: unknown axis rule {rule!r}")


def _reconstruct_prefix_and_port_history(
    field_decl: cfe.ContinuumFieldDeclaration,
    field_sched: cfe.TrajectorySchedule,
    dt: float,
) -> tuple[
    dict[str, tuple[tuple[int, float, tuple[float, float, float]], ...]],
    dict[str, tuple[cfe.Waypoint, ...]],
    list[LivePortPositionSnapshot],
]:
    """Preserve every port's original parsed waypoints verbatim (never reinterpreting a
    piecewise-linear prescribed trajectory as a piecewise-constant hold history), and build the
    canonical `LivePortPositionSnapshot` history marking pure synthetic hold points with
    `is_position_change=False`."""
    port_ids = tuple(pt.id for pt in field_decl.ports)
    prefix_waypoints: dict[str, tuple[tuple[int, float, tuple[float, float, float]], ...]] = {}
    orig_waypoints: dict[str, tuple[cfe.Waypoint, ...]] = {}
    all_steps: set[int] = {0}

    for pt, wps in zip(field_decl.ports, field_sched.resolved, strict=True):
        orig_waypoints[pt.id] = tuple(wps)
        entries: list[tuple[int, float, tuple[float, float, float]]] = []
        for wp in wps:
            snapped = clock_instants.on_grid(wp.time, dt)
            step_i = 0 if wp.time == 0.0 else int(round((wp.time if snapped is None else snapped) / dt))
            pos_clean = tuple(_norm_zero(float(c)) for c in wp.position_m)
            entries.append((step_i, float(wp.time), pos_clean))  # type: ignore[arg-type]
            all_steps.add(step_i)
        prefix_waypoints[pt.id] = tuple(entries)

    zero_i3 = MappingProxyType({pid: (0, 0, 0) for pid in port_ids})
    false_b3 = MappingProxyType({pid: (False, False, False) for pid in port_ids})

    history: list[LivePortPositionSnapshot] = []
    for idx_s, step_i in enumerate(sorted(all_steps)):
        pos_map: dict[str, tuple[float, float, float]] = {}
        for pid in port_ids:
            pos_map[pid] = _eval_waypoints_at_step(orig_waypoints[pid], step_i, dt)
        is_change = True
        if idx_s > 0 and dict(history[-1].positions_m) == pos_map:
            is_change = False
        history.append(
            LivePortPositionSnapshot(
                time=float(step_i) * dt,
                step_index=int(step_i),
                positions_m=MappingProxyType(pos_map),
                wrap_increments=zero_i3,
                reflection_increments=zero_i3,
                clamped_axes=false_b3,
                is_position_change=is_change,
            )
        )
    return prefix_waypoints, orig_waypoints, history


class LiveMotorSession:
    """Compile-once stateful session for online / event-driven rotor control, live moving-port
    continuum field exchange, and hydrodynamic propulsion readouts (FR-87 + FR-88)."""

    def __init__(
        self,
        spec: SimulationSpec | dict[str, Any],
        *,
        policy: WindowPolicy = DEFAULT_POLICY,
        live_direction: bool | Literal["auto"] = "auto",
        live_resistance: bool | Literal["auto"] = "auto",
        live_drag: bool | Literal["auto"] = "auto",
        live_ports: bool | Literal["auto"] = "auto",
        live_growth: bool | Literal["auto"] = "auto",
        live_division: bool | Literal["auto"] = "auto",
        propulsion: Mapping[str, PropulsionCoupling] | None = None,
        checkpoint: Checkpoint | None = None,
    ) -> None:
        if type(policy) is not WindowPolicy:
            raise ConfigError("Expected a WindowPolicy")
        policy = WindowPolicy(**policy.to_dict())

        req_dir = _capability_flag(live_direction, "live_direction")
        req_res = _capability_flag(live_resistance, "live_resistance")
        req_drag = _capability_flag(live_drag, "live_drag")
        req_ports = _capability_flag(live_ports, "live_ports")
        req_growth = _capability_flag(live_growth, "live_growth")
        req_div = _capability_flag(live_division, "live_division")

        validated = windows._validate_simulation_spec(spec)
        declaration = _extract_rotor_declaration(validated)

        # Execution preflight checks (fail-closed, §5.2) before touching EventGrid.
        if validated.execution.backend != "cpu":
            if (
                validated.execution.backend != "gpu"
                or not row_checks.has_gpu_deterministic_ops_flag()
            ):
                raise ConfigError(
                    "live_session_cpu_only: LiveMotorSession on GPU requires XLA_FLAGS to "
                    f"unambiguously set {row_checks.GPU_DETERMINISTIC_FLAG} "
                    f"(got backend={validated.execution.backend!r})"
                )
        if getattr(validated, "projective", None) is not None:
            raise ConfigError(
                "live_session_projective_refused: LiveMotorSession does not run execution.projective"
            )
        if validated.execution.solver == "rk4":
            raise ConfigError(
                "live_session_rk4_refused: LiveMotorSession requires an IMEX solver (rk4 refused)"
            )
        if (
            energy.selected(validated)
            or validated.execution.solver in surface_imex.IMPLICIT_CONDUCTANCE_IDS
        ):
            raise ConfigError(
                "live_session_energy_check_refused: LiveMotorSession does not run "
                "execution.energy_check or N2 implicit conductances in v1; replay "
                "export_replay_spec() on runner.run or windows.run_windowed when X2 is required"
            )
        if getattr(validated, "fine_windows", None) is not None:
            raise ConfigError(
                "live_session_fine_windows_refused: LiveMotorSession does not run "
                "execution.fine_windows"
            )

        _, (validated, init_snapped) = validated, event_grid.applied_definition(validated)
        declaration = _extract_rotor_declaration(validated)

        if checkpoint is not None and type(checkpoint) is not Checkpoint:
            raise ConfigError("Expected a complete Checkpoint")
        start_time = (
            0.0
            if checkpoint is None
            else _finite_real(checkpoint.time, "checkpoint time", prefix="live_session_invalid_time")
        )
        _check_no_future_rotor_schedules(validated, declaration, start_time)

        # Resolve capability flags against the declaration.
        has_turned = any(r.turned for r in declaration.rotors)
        has_couplings = bool(declaration.couplings)
        coupled_ids = frozenset(rid for c in declaration.couplings for rid in c.rotors)
        live_drag_ids = frozenset(
            r.id for r in declaration.rotors if r.id not in coupled_ids and r.drag_value > 0.0
        )
        has_live_drag = bool(live_drag_ids)

        is_gpu_backend = validated.execution.backend == "gpu"
        if req_dir == "auto":
            enable_dir = (
                has_turned and bool(declaration.scheduled_direction)
                if is_gpu_backend
                else has_turned
            )
        elif req_dir:
            if not has_turned:
                raise ConfigError(
                    "live_session_capability_unavailable: live_direction=True requires at least "
                    "one turned rotor"
                )
            enable_dir = True
        else:
            enable_dir = False

        if req_res == "auto":
            enable_res = (
                has_couplings and bool(declaration.scheduled_resistance)
                if is_gpu_backend
                else has_couplings
            )
        elif req_res:
            if not has_couplings:
                raise ConfigError(
                    "live_session_capability_unavailable: live_resistance=True requires at least "
                    "one declared rotor_coupling"
                )
            enable_res = True
        else:
            enable_res = False

        if req_drag == "auto":
            enable_drag = (
                has_live_drag and bool(declaration.scheduled_drag)
                if is_gpu_backend
                else has_live_drag
            )
        elif req_drag:
            if not has_live_drag:
                raise ConfigError(
                    "live_session_capability_unavailable: live_drag=True requires at least one "
                    "uncoupled rotor with positive initial drag"
                )
            enable_drag = True
        else:
            enable_drag = False

        # Resolve FR-88 live_ports capability against continuum_field_exchange@1 (backwards-compatible).
        field_entry_init = _extract_continuum_field(validated)
        if field_entry_init is None:
            if req_ports is True:
                raise ConfigError(
                    "live_session_capability_unavailable: live_ports=True requires "
                    f"{cfe.LAW_ID}"
                )
            enable_ports = False
        else:
            _, _, field_sched_init = field_entry_init
            has_future_waypoints = any(
                wp.time > start_time and not clock_instants.same_instant(wp.time, start_time)
                for wps in field_sched_init.resolved
                for wp in wps
            )
            if req_ports is False:
                enable_ports = False
            elif req_ports is True:
                if has_future_waypoints:
                    raise ConfigError(
                        "live_session_future_port_trajectory: input spec declares offline "
                        f"{cfe.TRAJECTORIES_KEY} waypoints strictly after start_time={start_time!r} s; "
                        "pass live_ports=False for prescribed trajectories or omit future waypoints"
                    )
                enable_ports = True
            else:  # "auto"
                enable_ports = not has_future_waypoints

        # Resolve FR-65 Phase A1 live_growth capability against cell_growth@1.
        growth_entry_init = _extract_cell_growth(validated)
        if growth_entry_init is None:
            if req_growth is True:
                raise ConfigError(
                    "live_session_capability_unavailable: live_growth=True requires "
                    f"{growth_op_mod.LAW_ID}"
                )
            enable_growth = False
        else:
            _, _, growth_sched_init = growth_entry_init
            has_future_growth = any(
                c.time > start_time and not clock_instants.same_instant(c.time, start_time)
                for s in growth_sched_init
                for c in s.changes
            )
            if req_growth is False:
                enable_growth = False
            elif req_growth is True:
                if has_future_growth:
                    raise ConfigError(
                        "live_session_future_growth_schedule: input spec declares offline "
                        f"{growth_op_mod.CONTROLS_KEY} changes strictly after start_time={start_time!r} s; "
                        "pass live_growth=False for prescribed growth schedules or omit future changes"
                    )
                enable_growth = True
            else:  # "auto"
                enable_growth = not has_future_growth

        # Resolve FR-65/FR-73 Phase B2 live_division capability against moving_slot_division@1.
        div_entry_init = _extract_moving_slot_division(validated)
        if div_entry_init is None:
            if req_div is True:
                raise ConfigError(
                    "live_session_capability_unavailable: live_division=True requires "
                    f"{msd_op.LAW_ID}"
                )
            enable_div = False
        else:
            _, _, div_sched_init = div_entry_init
            has_future_div = any(
                ev.time > start_time and not clock_instants.same_instant(ev.time, start_time)
                for ev in div_sched_init
            )
            if req_div is False:
                enable_div = False
            elif req_div is True:
                if has_future_div:
                    raise ConfigError(
                        "live_session_future_division_schedule: input spec declares offline "
                        f"{msd_op.EVENTS_KEY} strictly after start_time={start_time!r} s; "
                        "pass live_division=False for prescribed divisions or omit future events"
                    )
                enable_div = True
            else:  # "auto"
                enable_div = not has_future_div

        base_spec = _normalize_spec_capabilities(
            validated,
            declaration,
            enable_direction=enable_dir,
            enable_resistance=enable_res,
            enable_drag=enable_drag,
            live_drag_ids=live_drag_ids,
        )
        base_declaration = _extract_rotor_declaration(base_spec)

        if policy.row_checks == "device":
            row_checks.admit(base_spec)

        base_grid = event_grid.EventGrid(base_spec)
        window_width = min(policy.window_steps, max(1, int(base_spec.execution.max_steps)))
        estimate = (
            fixed_bytes(base_spec)
            + 2 * row_bytes(base_spec, window_width, 1)
            + 2 * row_bytes(base_spec, 0, 0)
        )
        if estimate > base_spec.execution.max_trace_bytes:
            raise ConfigError("Estimated window working storage exceeds max_trace_bytes")

        # Validate complete base clock & bind step checks once.
        event_grid.checked_grid(base_spec, grid=base_grid)
        model = get_model(base_spec.model)
        step_checks = model.bind_step_checks(base_spec)

        device = execution_device(base_spec.execution.backend)
        if checkpoint is None:
            ckpt = initialise(base_spec)
        else:
            runner.validate_checkpoint(base_spec, checkpoint, base_grid)
            ckpt = Checkpoint(
                jax.device_put(checkpoint.state, device),
                jax.device_put(checkpoint.layout, device),
                float(checkpoint.time),
                int(checkpoint.step_index),
                int(checkpoint.event_index),
                checkpoint.energy_check,
            )

        host_layout = type(ckpt.layout)(*(np.asarray(v) for v in ckpt.layout))
        base_clock_tuple = tuple(float(c.time) for c in base_spec.experiment.changes)
        base_clock = np.asarray(base_clock_tuple, dtype=np.float64)
        raw_base_controls = schedule.control_values(base_spec, base_clock)
        control_type = type(raw_base_controls)
        control_fields = control_type._fields
        base_change_controls = control_type(*(np.asarray(v) for v in raw_base_controls))

        self._base_spec: SimulationSpec = base_spec
        self._policy: WindowPolicy = policy
        self._model: Any = model
        self._is_composite: bool = isinstance(base_spec.model, composite_spec.CompositeModel)
        self._declaration: transporter.RotorDeclaration = base_declaration
        self._rotors_by_id = {r.id: r for r in base_declaration.rotors}
        self._rotor_index_by_id = {r.id: idx for idx, r in enumerate(base_declaration.rotors)}
        self._couplings_by_id = {c.id: c for c in base_declaration.couplings}
        self._coupled_ids: frozenset[str] = coupled_ids
        self._live_drag_ids: frozenset[str] = live_drag_ids
        self._live_direction: bool = enable_dir
        self._live_resistance: bool = enable_res
        self._live_drag: bool = enable_drag
        self._live_ports: bool = enable_ports
        self._live_growth: bool = enable_growth
        self._live_division: bool = enable_div
        self._fixed_dt_operators: tuple[str, ...] = _fixed_dt_operators(base_spec)

        # FR-65 Phase A1 cell_growth@1 metadata.
        growth_entry = _extract_cell_growth(base_spec)
        self._has_cell_growth: bool = growth_entry is not None
        self._growth_op: Any = growth_entry[0] if growth_entry is not None else None
        self._growth_decl: growth_op_mod.CellGrowthDeclaration | None = (
            growth_entry[1] if growth_entry is not None else None
        )
        self._growth_schedule: tuple[growth_op_mod.CellGrowthSchedule, ...] | None = (
            growth_entry[2] if growth_entry is not None else None
        )

        # FR-65/FR-73 Phase B2 moving_slot_division@1 metadata.
        div_entry = _extract_moving_slot_division(base_spec)
        self._has_moving_slot_division: bool = div_entry is not None
        self._division_op: Any = div_entry[0] if div_entry is not None else None
        self._division_decl: msd_op.MovingSlotDivisionDeclaration | None = (
            div_entry[1] if div_entry is not None else None
        )
        self._division_schedule: tuple[msd_op.DivisionEvent, ...] | None = (
            div_entry[2] if div_entry is not None else None
        )

        # FR-88 continuum field, reactions, and proton-buffer metadata.
        field_entry = _extract_continuum_field(base_spec)
        self._has_continuum_field: bool = field_entry is not None
        self._field_op: Any = field_entry[0] if field_entry is not None else None
        self._field_decl: cfe.ContinuumFieldDeclaration | None = (
            field_entry[1] if field_entry is not None else None
        )
        self._field_schedule: cfe.TrajectorySchedule | None = (
            field_entry[2] if field_entry is not None else None
        )
        rxn_entry = _extract_reactions(base_spec)
        self._reaction_decl: rxn_op_mod.Reactions | None = (
            rxn_entry[1] if rxn_entry is not None else None
        )
        self._reaction_route_ids: tuple[tuple[str, str], ...] = (
            tuple((rt.reaction, rt.node) for rt in self._reaction_decl.routes)
            if self._reaction_decl is not None
            else ()
        )
        self._proton_buffer_decl: (
            proton_buffer.Declaration | proton_buffer.GeneralDeclaration | None
        ) = _extract_proton_buffer(base_spec)

        self._species_ids: tuple[str, ...] = tuple(base_spec.model.species_ids)
        self._cell_ids: tuple[str, ...] = tuple(c.id for c in base_spec.model.cells)
        self._outside_node_ids: tuple[str, ...] = tuple(c.id for c in base_spec.model.extracellular)
        self._cycle_population_ids: tuple[str, ...] = tuple(pop.id for pop in base_declaration)

        if self._field_decl is not None:
            g_spec = self._field_decl.grid
            self._port_ids: tuple[str, ...] = tuple(pt.id for pt in self._field_decl.ports)
            self._port_index_by_id: dict[str, int] = {
                pid: idx for idx, pid in enumerate(self._port_ids)
            }
            self._field_species_ids: tuple[str, ...] = tuple(
                sp.identity.id for sp in self._field_decl.species
            )
            self._port_outside_nodes: tuple[str, ...] = tuple(
                pt.outside_node for pt in self._field_decl.ports
            )
            self._port_outside_slots: tuple[int, ...] = tuple(
                self._outside_node_ids.index(pt.outside_node) for pt in self._field_decl.ports
            )
            cells_by_out: dict[str, list[str]] = {}
            for patch in base_spec.model.membranes:
                bucket = cells_by_out.setdefault(patch.outside, [])
                if patch.inside not in bucket:
                    bucket.append(patch.inside)
            self._port_cell_ids: tuple[tuple[str, ...], ...] = tuple(
                tuple(cells_by_out.get(pt.outside_node, ())) for pt in self._field_decl.ports
            )
            self._exchange_interval_steps: int | None = int(
                self._field_decl.ports[0].exchange_interval_steps
            )
            self._field_low_m: tuple[float, float, float] = tuple(float(v) for v in g_spec.low_m)  # type: ignore[assignment]
            self._field_high_m: tuple[float, float, float] = tuple(float(v) for v in g_spec.high_m)  # type: ignore[assignment]
            self._field_periodic_xyz: tuple[bool, bool, bool] = tuple(
                g_spec.boundaries[2 * d].kind == "periodic" for d in range(3)
            )  # type: ignore[assignment]
        else:
            self._port_ids = ()
            self._port_index_by_id = {}
            self._field_species_ids = ()
            self._port_outside_nodes = ()
            self._port_outside_slots = ()
            self._port_cell_ids = ()
            self._exchange_interval_steps = None
            self._field_low_m = (0.0, 0.0, 0.0)
            self._field_high_m = (0.0, 0.0, 0.0)
            self._field_periodic_xyz = (False, False, False)

        self._device: Any = device
        self._window_width: int = window_width
        self._base_grid: event_grid.EventGrid = base_grid
        self._base_clock: np.ndarray = base_clock
        self._base_clock_tuple: tuple[float, ...] = base_clock_tuple
        self._base_change_controls: Any = base_change_controls
        self._control_type: type = control_type
        self._control_fields: tuple[str, ...] = control_fields
        self._step_checks: Any = step_checks

        self._checkpoint: Checkpoint = ckpt
        self._max_executed_step: float = (
            self._max_grid_step_between(0.0, float(ckpt.time)) if ckpt.step_index > 0 else 0.0
        )
        self._host_layout: Any = host_layout
        self._inner_host_layout: Any = (
            model.inner.inner_layout(host_layout) if self._is_composite else host_layout
        )
        self._takes_steps: bool = runner.takes_steps(model)
        self._takes_layout: bool = runner.takes_layout(model)
        self._parameters: Any = jax.device_put(model.parameters(base_spec, ckpt.layout), device)
        self._active: Any = ckpt.layout.active
        self._enabled_cache: dict[int, Any] = {}
        self._base_dev_leaves_cache: dict[tuple[int, int], tuple[Any, ...]] = {}
        self._overlay_dev_cache: dict[
            str, tuple[tuple[int, tuple[int, ...], str, bytes], Any]
        ] = {}

        self._compiled_rollout: Any = None
        self._compile_count: int = 0
        self._row_checks: row_checks.DeviceRowChecks | None = (
            row_checks.DeviceRowChecks.build(base_spec, ckpt, device)
            if policy.row_checks == "device"
            else None
        )
        self._row_checks_compile_count: int = 0
        self._row_checks_report: dict[str, Any] | None = (
            row_checks.new_report() if policy.row_checks == "device" else None
        )
        self._diagnostics: dict[str, float] = {}
        self._snapped_events: list[tuple[float, float]] = list(init_snapped)
        self._closed: bool = False

        # Reconstruct live control history & stage active overlay at start_time.
        history = _reconstruct_history_from_spec(
            base_spec, base_declaration, coupled_ids, ckpt.time
        )
        self._control_history: list[LiveRotorControlSnapshot] = history
        active_snap = history[-1]
        self._current_directions: dict[str, int] = dict(active_snap.directions)
        self._current_resistance: dict[str, tuple[tuple[float, ...], ...]] = dict(
            active_snap.coupling_resistance
        )
        self._current_drag: dict[str, float] = dict(active_snap.drag)
        self._current_torque: dict[str, float] = dict(active_snap.torque)
        self._current_locked: dict[str, int] = dict(active_snap.locked)
        self._rotor_overlay: dict[str, np.ndarray] = self._assemble_rotor_overlay(
            directions=self._current_directions,
            resistance=self._current_resistance,
            drag=self._current_drag,
            torque=self._current_torque,
            locked=self._current_locked,
        )

        # Reconstruct FR-88 port trajectory prefix & live port overlay (Adviser Amendment 1).
        self._prefix_waypoints: dict[str, tuple[tuple[int, float, tuple[float, float, float]], ...]] = {}
        self._orig_port_waypoints: dict[str, tuple[cfe.Waypoint, ...]] = {}
        self._port_history: list[LivePortPositionSnapshot] = []
        self._live_port_updates: list[LivePortPositionSnapshot] = []
        self._current_port_pos: dict[str, tuple[float, float, float]] = {}
        self._cumulative_wraps: dict[str, tuple[int, int, int]] = {
            pid: (0, 0, 0) for pid in self._port_ids
        }
        self._cumulative_reflections: dict[str, tuple[int, int, int]] = {
            pid: (0, 0, 0) for pid in self._port_ids
        }
        self._port_overlay: dict[str, np.ndarray] = {}

        if self._field_decl is not None and self._field_schedule is not None:
            pref_wps, orig_wps, port_hist = _reconstruct_prefix_and_port_history(
                self._field_decl, self._field_schedule, self.dt
            )
            self._prefix_waypoints = pref_wps
            self._orig_port_waypoints = orig_wps
            if self._live_ports:
                self._port_history = port_hist
                self._current_port_pos = {
                    pid: pref_wps[pid][-1][2] for pid in self._port_ids
                }
                anchor_t = (
                    float(self.field_step_count) * self.dt
                    if self.field_step_count is not None
                    else float(ckpt.time)
                )
                self._port_overlay = self._assemble_port_overlay(
                    self._current_port_pos, anchor_t
                )

        # Reconstruct FR-65 Phase A1 live growth history & overlay.
        self._growth_cell_ids: tuple[str, ...] = (
            tuple(c.cell_id for c in self._growth_decl.cells)
            if self._growth_decl is not None
            else ()
        )
        self._growth_cells_by_id: dict[str, growth_op_mod.GrowingCell] = (
            {c.cell_id: c for c in self._growth_decl.cells}
            if self._growth_decl is not None
            else {}
        )
        self._growth_cell_slot_by_id: dict[str, int] = {
            cid: self._cell_ids.index(cid) for cid in self._growth_cell_ids
        }
        self._growth_history: list[LiveGrowthRateSnapshot] = []
        self._current_growth_vol_rates: dict[str, float] = {}
        self._current_growth_area_rates: dict[str, float] = {}
        self._growth_overlay: dict[str, np.ndarray] = {}
        if self._growth_decl is not None and self._growth_schedule is not None:
            g_hist = _reconstruct_growth_history(
                self._growth_decl, self._growth_schedule, ckpt.time, self._base_grid
            )
            self._growth_history = g_hist
            self._current_growth_vol_rates = dict(g_hist[-1].volume_rates_pL_per_s)
            self._current_growth_area_rates = dict(g_hist[-1].area_rates_m2_per_s)
            if self._live_growth:
                self._growth_overlay = self._assemble_growth_overlay(
                    self._current_growth_vol_rates, self._current_growth_area_rates
                )

        # Reconstruct FR-65/FR-73 Phase B2 moving-slot division topology, realized events & overlay.
        self._cell_index_by_id: dict[str, int] = {
            cid: idx for idx, cid in enumerate(self._cell_ids)
        }
        self._dormant_cell_ids: tuple[str, ...] = (
            tuple(self._division_decl.dormant_cells) if self._division_decl is not None else ()
        )
        self._dormant_pos_by_id: dict[str, int] = {
            cid: idx for idx, cid in enumerate(self._dormant_cell_ids)
        }
        patch_to_cell: dict[str, str] = {
            patch.id: patch.inside for patch in base_spec.model.membranes
        }
        self._cell_to_patch_indices: dict[str, tuple[int, ...]] = {
            cid: tuple(
                idx for idx, patch in enumerate(base_spec.model.membranes) if patch.inside == cid
            )
            for cid in self._cell_ids
        }
        self._rotor_to_cell_id: dict[str, str] = {
            r.id: patch_to_cell[r.host] for r in base_declaration.rotors if r.host in patch_to_cell
        }
        self._cell_to_rotor_ids: dict[str, tuple[str, ...]] = {
            cid: tuple(
                r.id for r in base_declaration.rotors if self._rotor_to_cell_id.get(r.id) == cid
            )
            for cid in self._cell_ids
        }
        cell_coupling: dict[str, str | None] = {cid: None for cid in self._cell_ids}
        for c in base_declaration.couplings:
            c_cells = {self._rotor_to_cell_id.get(rid) for rid in c.rotors}
            if len(c_cells) == 1:
                only_cid = next(iter(c_cells))
                if only_cid is not None:
                    cell_coupling[only_cid] = c.id
        self._cell_to_coupling_id: dict[str, str | None] = cell_coupling
        cell_port: dict[str, str] = {}
        for pid, cids in zip(self._port_ids, self._port_cell_ids, strict=True):
            if len(cids) == 1:
                cell_port[cids[0]] = pid
        self._cell_to_port_id: dict[str, str] = cell_port

        self._incomplete_reason: str | None = None
        self._incomplete_detail: dict[str, Any] | None = None
        self._origin_fingerprint: str = str(base_spec.fingerprint)
        self._division_thresholds: DivisionThresholdRule | None = None
        self._division_propulsion_factory: Callable[..., Any] | None = None
        self._division_growth_rate_factory: Callable[..., Any] | None = None
        self._division_events: list[LiveDivisionEvent] = []
        self._division_placements_by_daughter: dict[str, _DivisionPlacement] = {}
        self._boundary_snapshots: dict[float, _BoundarySnapshot] = {}
        self._boundary_times: list[float] = []
        self._session_token: object = object()
        self._division_work_rows: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._division_overlay: dict[str, np.ndarray] = {}

        if (
            self._has_moving_slot_division
            and self._division_decl is not None
            and self._division_schedule is not None
        ):
            state_act = np.asarray(ckpt.state.division_active_cell_mask, dtype=np.int64) > 0
            past_raw = [
                ev
                for ev in self._division_schedule
                if ev.time <= ckpt.time or clock_instants.same_instant(ev.time, ckpt.time)
            ]
            past_daughters = {ev.daughter for ev in past_raw}
            for ev in past_raw:
                d_i = self._cell_index_by_id[ev.daughter]
                if (
                    ev.time < ckpt.time
                    and not clock_instants.same_instant(ev.time, ckpt.time)
                    and not bool(state_act[d_i])
                ):
                    raise ConfigError(
                        f"live_session_division_state_mismatch: checkpoint at t={ckpt.time!r} s "
                        f"has dormant cell {ev.daughter!r} despite past division event at t={ev.time!r} s"
                    )
            for d_cid in self._dormant_cell_ids:
                d_i = self._cell_index_by_id[d_cid]
                if bool(state_act[d_i]) and d_cid not in past_daughters:
                    raise ConfigError(
                        f"live_session_division_state_mismatch: checkpoint at t={ckpt.time!r} s "
                        f"has active slot {d_cid!r} with no matching division event in spec"
                    )
            self._division_events = self._reconstruct_division_events(past_raw)
            if hasattr(ckpt.state, "division_split_work_pJ"):
                past_fired_times: list[float] = []
                for ev in self._division_events:
                    if ev.time < ckpt.time and not clock_instants.same_instant(ev.time, ckpt.time):
                        if not any(
                            clock_instants.same_instant(ev.time, t_f) for t_f in past_fired_times
                        ):
                            past_fired_times.append(float(ev.time))
                if len(past_fired_times) == 1:
                    t_only = past_fired_times[0]
                    w_post_init = np.array(
                        ckpt.state.division_split_work_pJ, dtype=np.float64, copy=True
                    )
                    w_pre_init = np.zeros_like(w_post_init)
                    self._division_work_rows[t_only] = (w_pre_init, w_post_init)
                    self._division_events = [
                        replace(
                            ev,
                            split_work_pJ=float(w_post_init[ev.mother_slot_index]),
                        )
                        if clock_instants.same_instant(ev.time, t_only)
                        else ev
                        for ev in self._division_events
                    ]
            if self._live_division:
                self._division_overlay = self._assemble_division_overlay(self._division_events)

        # Validate optional propulsion couplings against initial active physical loads.
        self._propulsion: Mapping[str, PropulsionCoupling] = MappingProxyType({})
        if propulsion is not None:
            self._propulsion = self._validate_propulsion_map(
                propulsion, self._current_resistance, self._current_drag
            )

        self._verify_control_domain(self._combined_overlay(), ckpt.time)

    # ------------------------------------------------------------------ lifecycle & properties

    def close(self) -> None:
        """Release compiled executables and mark the session closed."""
        self._compiled_rollout = None
        self._row_checks = None
        self._enabled_cache.clear()
        self._base_dev_leaves_cache.clear()
        self._overlay_dev_cache.clear()
        self._boundary_snapshots.clear()
        self._boundary_times.clear()
        self._closed = True

    def __enter__(self) -> LiveMotorSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise ConfigError("live_session_closed: LiveMotorSession has been closed")

    def _require_not_incomplete(self) -> None:
        if self._incomplete_reason is not None:
            detail = self._incomplete_detail or {}
            raise ConfigError(
                f"live_session_{self._incomplete_reason}: session terminated incomplete "
                f"(reason={self._incomplete_reason!r}, trigger_cell_id="
                f"{detail.get('trigger_cell_id')!r}, step_index={detail.get('step_index')!r}, "
                f"time={detail.get('time')!r})"
            )

    def _require_continuum_field(self) -> None:
        if not self._has_continuum_field or self._field_decl is None:
            raise ConfigError(
                f"live_session_no_continuum_field: session does not declare {cfe.LAW_ID}"
            )

    def _require_moving_slot_division(self) -> None:
        if not self._has_moving_slot_division or self._division_decl is None:
            raise ConfigError(
                f"live_session_capability_unavailable: requires {msd_op.LAW_ID}"
            )
        if not self._live_division:
            raise ConfigError(
                "live_session_capability_disabled: live_division is disabled on this session"
            )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def spec(self) -> SimulationSpec:
        return self._base_spec

    @property
    def policy(self) -> WindowPolicy:
        return self._policy

    @property
    def checkpoint(self) -> Checkpoint:
        return self._checkpoint

    @property
    def final(self) -> Checkpoint:
        """Alias of `checkpoint` enabling `cells.execution.ledger_pairs.end_pairs(session)`."""
        return self._checkpoint

    @property
    def time(self) -> float:
        return float(self._checkpoint.time)

    @property
    def step_index(self) -> int:
        return int(self._checkpoint.step_index)

    @property
    def dt(self) -> float:
        return float(self._base_spec.execution.dt)

    @property
    def end_time(self) -> float:
        return float(self._base_spec.experiment.end_time)

    @property
    def window_width(self) -> int:
        return self._window_width

    @property
    def compile_count(self) -> int:
        return self._compile_count

    @property
    def row_checks_compile_count(self) -> int:
        return self._row_checks_compile_count

    @property
    def current_controls(self) -> LiveRotorControlSnapshot:
        return self._control_history[-1]

    @property
    def control_history(self) -> tuple[LiveRotorControlSnapshot, ...]:
        return tuple(self._control_history)

    @property
    def diagnostics(self) -> dict[str, float]:
        return dict(self._diagnostics)

    @property
    def row_checks_report(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._row_checks_report) if self._row_checks_report is not None else None

    @property
    def snapped_events(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._snapped_events)

    @property
    def fixed_dt_operators(self) -> tuple[str, ...]:
        return self._fixed_dt_operators

    @property
    def rotor_ids(self) -> tuple[str, ...]:
        return tuple(r.id for r in self._declaration.rotors)

    @property
    def coupling_ids(self) -> tuple[str, ...]:
        return tuple(c.id for c in self._declaration.couplings)

    @property
    def has_continuum_field(self) -> bool:
        return self._has_continuum_field

    @property
    def port_ids(self) -> tuple[str, ...]:
        return self._port_ids

    @property
    def exchange_interval_steps(self) -> int | None:
        return self._exchange_interval_steps

    @property
    def field_step_count(self) -> int | None:
        if not self._has_continuum_field or not hasattr(self._checkpoint.state, "field_step_count"):
            return None
        return int(np.asarray(self._checkpoint.state.field_step_count).reshape(-1)[0])

    @property
    def field_substep_elapsed_s(self) -> float | None:
        if not self._has_continuum_field or not hasattr(
            self._checkpoint.state, "field_substep_elapsed_s"
        ):
            return None
        return float(np.asarray(self._checkpoint.state.field_substep_elapsed_s).reshape(-1)[0])

    def _at_field_exchange_boundary(self) -> bool:
        if not self._has_continuum_field or self._exchange_interval_steps is None:
            return False
        f_step = self.field_step_count
        f_elapsed = self.field_substep_elapsed_s
        if f_step is None or f_elapsed is None:
            return False
        return f_elapsed == 0.0 and (f_step % self._exchange_interval_steps) == 0

    @property
    def current_port_positions(self) -> LivePortPositionSnapshot | None:
        if not self._has_continuum_field:
            return None
        if self._live_ports:
            return self._port_history[-1]
        f_step = self.field_step_count
        assert f_step is not None
        pos_map = {
            pid: _eval_waypoints_at_step(self._orig_port_waypoints[pid], f_step, self.dt)
            for pid in self._port_ids
        }
        zero_i3 = MappingProxyType({pid: (0, 0, 0) for pid in self._port_ids})
        false_b3 = MappingProxyType({pid: (False, False, False) for pid in self._port_ids})
        return LivePortPositionSnapshot(
            time=self.time,
            step_index=f_step,
            positions_m=MappingProxyType(pos_map),
            wrap_increments=zero_i3,
            reflection_increments=zero_i3,
            clamped_axes=false_b3,
            is_position_change=False,
        )

    @property
    def port_position_history(self) -> tuple[LivePortPositionSnapshot, ...]:
        if not self._has_continuum_field:
            return ()
        return tuple(self._port_history)

    @property
    def cumulative_port_wraps(self) -> Mapping[str, tuple[int, int, int]]:
        return MappingProxyType({pid: self._cumulative_wraps[pid] for pid in self._port_ids})

    @property
    def cumulative_port_reflections(self) -> Mapping[str, tuple[int, int, int]]:
        return MappingProxyType({pid: self._cumulative_reflections[pid] for pid in self._port_ids})

    @property
    def has_cell_growth(self) -> bool:
        return self._has_cell_growth

    @property
    def growth_cell_ids(self) -> tuple[str, ...]:
        return self._growth_cell_ids

    @property
    def current_growth_rates(self) -> LiveGrowthRateSnapshot | None:
        if not self._has_cell_growth:
            return None
        if self._live_growth:
            return self._growth_history[-1]
        assert self._growth_decl is not None and self._growth_schedule is not None
        sched_by_cell = {s.cell_id: s for s in self._growth_schedule}
        vols: dict[str, float] = {}
        areas: dict[str, float] = {}
        for c in self._growth_decl.cells:
            vr, ar = growth_op_mod.rates_at(sched_by_cell[c.cell_id], self.time)
            vols[c.cell_id] = _norm_zero(float(vr))
            areas[c.cell_id] = _norm_zero(float(ar))
        return LiveGrowthRateSnapshot(
            time=self.time,
            step_index=self.step_index,
            volume_rates_pL_per_s=MappingProxyType(vols),
            area_rates_m2_per_s=MappingProxyType(areas),
            is_rate_change=False,
        )

    @property
    def growth_rate_history(self) -> tuple[LiveGrowthRateSnapshot, ...]:
        if not self._has_cell_growth:
            return ()
        return tuple(self._growth_history)

    @property
    def propulsion_couplings(self) -> Mapping[str, PropulsionCoupling]:
        return self._propulsion

    @property
    def has_moving_slot_division(self) -> bool:
        return self._has_moving_slot_division

    @property
    def status(self) -> Literal["active", "complete", "incomplete"]:
        if self._incomplete_reason is not None:
            return "incomplete"
        if self.time >= self.end_time or clock_instants.same_instant(self.time, self.end_time):
            return "complete"
        return "active"

    @property
    def incomplete_reason(self) -> str | None:
        return self._incomplete_reason

    @property
    def incomplete_detail(self) -> Mapping[str, Any] | None:
        if self._incomplete_detail is None:
            return None
        return MappingProxyType(dict(self._incomplete_detail))

    @property
    def active_cell_ids(self) -> tuple[str, ...]:
        mask = self._effective_active_cell_mask()
        return tuple(cid for idx, cid in enumerate(self._cell_ids) if bool(mask[idx]))

    @property
    def dormant_cell_ids(self) -> tuple[str, ...]:
        if not self._has_moving_slot_division:
            return ()
        mask = self._effective_active_cell_mask()
        return tuple(
            cid for cid in self._dormant_cell_ids if not bool(mask[self._cell_index_by_id[cid]])
        )

    @property
    def division_history(self) -> tuple[LiveDivisionEvent, ...]:
        return tuple(self._division_events)

    @property
    def division_thresholds(self) -> DivisionThresholdRule | None:
        return self._division_thresholds

    @property
    def lineage_lives(self) -> tuple[rel.Life, ...]:
        if not self._has_moving_slot_division:
            return ()
        lives, _, _, _, _, _ = self._build_lineage_tables()
        return tuple(lives)

    @property
    def capabilities(self) -> Mapping[str, bool]:
        caps: dict[str, bool] = {
            "direction": self._live_direction,
            "resistance": self._live_resistance,
            "drag": self._live_drag,
            "torque": any(r.external_source is not None for r in self._declaration.rotors),
            "locked": True,
            "ports": self._live_ports,
        }
        if self._has_cell_growth:
            caps["growth"] = self._live_growth
        if self._has_moving_slot_division:
            caps["division"] = self._live_division
        return MappingProxyType(caps)

    # ------------------------------------------------------------------ control assembly helpers

    def _merge_overlays(
        self,
        *,
        rotor: Mapping[str, np.ndarray] | None = None,
        port: Mapping[str, np.ndarray] | None = None,
        growth: Mapping[str, np.ndarray] | None = None,
        division: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        r_ov = self._rotor_overlay if rotor is None else rotor
        p_ov = self._port_overlay if port is None else port
        g_ov = self._growth_overlay if growth is None else growth
        d_ov = self._division_overlay if division is None else division
        if not p_ov and not g_ov and not d_ov:
            return dict(r_ov) if r_ov is not self._rotor_overlay else self._rotor_overlay
        out = dict(r_ov)
        if p_ov:
            out.update(p_ov)
        if g_ov:
            out.update(g_ov)
        if d_ov:
            out.update(d_ov)
        return out

    def _combined_overlay(self) -> dict[str, np.ndarray]:
        return self._merge_overlays()

    def _state_active_cell_mask(self, state: Any | None = None) -> np.ndarray:
        n_cells = len(self._cell_ids)
        st = self._checkpoint.state if state is None else state
        if not self._has_moving_slot_division:
            return np.ones((n_cells,), dtype=bool)
        return np.asarray(st.division_active_cell_mask, dtype=np.int64)[:n_cells] > 0

    def _pending_division_events(self, at_time: float | None = None) -> tuple[LiveDivisionEvent, ...]:
        if not self._has_moving_slot_division or not self._division_events:
            return ()
        t_ref = self.time if at_time is None else float(at_time)
        st_mask = self._state_active_cell_mask()
        return tuple(
            ev
            for ev in self._division_events
            if clock_instants.same_instant(ev.time, t_ref)
            and not bool(st_mask[ev.daughter_slot_index])
        )

    def _effective_active_cell_mask(self) -> np.ndarray:
        mask = self._state_active_cell_mask().copy()
        if self._has_moving_slot_division:
            for ev in self._pending_division_events():
                mask[ev.daughter_slot_index] = True
        return mask

    def _active_port_mask_for_cells(self, cell_mask: np.ndarray) -> np.ndarray:
        p_cnt = len(self._port_ids)
        if not self._has_moving_slot_division:
            return np.ones((p_cnt,), dtype=bool)
        st_out = np.asarray(self._checkpoint.state.division_active_outside_mask, dtype=np.int64) > 0
        out = np.array([bool(st_out[slot]) for slot in self._port_outside_slots], dtype=bool)
        for idx_p, cids in enumerate(self._port_cell_ids):
            if len(cids) == 1 and bool(cell_mask[self._cell_index_by_id[cids[0]]]):
                out[idx_p] = True
        return out

    def _effective_active_port_mask(self) -> np.ndarray:
        return self._active_port_mask_for_cells(self._effective_active_cell_mask())

    def _assemble_division_overlay(
        self, events: Sequence[LiveDivisionEvent]
    ) -> dict[str, np.ndarray]:
        d_cnt = len(self._dormant_cell_ids)
        due = np.zeros((d_cnt,), dtype=np.float64)
        mothers = np.zeros((d_cnt,), dtype=np.int64)
        f_arr = np.full((d_cnt,), 0.5, dtype=np.float64)
        a_arr = np.full((d_cnt,), 0.5, dtype=np.float64)
        rf_arr = np.full((d_cnt,), 0.5, dtype=np.float64)
        for ev in events:
            k = self._dormant_pos_by_id[ev.daughter_cell_id]
            due[k] = 1.0
            mothers[k] = int(ev.mother_slot_index)
            f_arr[k] = float(ev.volume_fraction)
            a_arr[k] = float(ev.area_fraction)
            rf_arr[k] = float(ev.rotor_fraction)
        overlay: dict[str, np.ndarray] = {
            "division_due": due,
            "division_mother_slot": mothers,
            "division_volume_fraction": f_arr,
            "division_area_fraction": a_arr,
            "division_rotor_fraction": rf_arr,
        }
        for arr in overlay.values():
            arr.setflags(write=False)
        return overlay

    def _reconstruct_division_events(
        self,
        raw_events: Sequence[msd_op.DivisionEvent],
        *,
        step_indices_by_daughter: Mapping[str, int] | None = None,
    ) -> list[LiveDivisionEvent]:
        """Deterministically assign lineage carrier & event IDs via `relations.Keys` and
        reconstruct exact step indices from `self._base_grid.exact_index` (Finding 13)."""
        keys = rel.Keys()
        dormant_set = set(self._dormant_cell_ids)
        occupant: dict[str, tuple[int, int]] = {}
        for cid in self._cell_ids:
            if cid not in dormant_set:
                occupant[cid] = keys.open()
        ordered = sorted(
            raw_events,
            key=lambda e: (float(e.time), self._dormant_pos_by_id[e.daughter]),
        )
        out: list[LiveDivisionEvent] = []
        dt = self.dt
        for ev in ordered:
            parent_key, parent_lin = occupant[ev.mother]
            (k1, lin1), (k2, lin2) = keys.split(parent_lin, [True, True], continues=0)
            occupant[ev.mother] = (k1, lin1)
            occupant[ev.daughter] = (k2, lin2)
            if step_indices_by_daughter is not None and ev.daughter in step_indices_by_daughter:
                step_i = int(step_indices_by_daughter[ev.daughter])
                t_exact = float(ev.time)
            else:
                step_i = int(self._base_grid.exact_index(ev.time))
                t_exact = float(self._base_grid[step_i])
            m_pos = None
            d_pos = None
            if self._has_continuum_field and self._orig_port_waypoints:
                snapped_t = clock_instants.on_grid(t_exact, dt)
                field_k = int(round((t_exact if snapped_t is None else snapped_t) / dt))
                m_pid = self._cell_to_port_id.get(ev.mother)
                d_pid = self._cell_to_port_id.get(ev.daughter)
                if m_pid in self._orig_port_waypoints:
                    m_pos = _eval_waypoints_at_step(self._orig_port_waypoints[m_pid], field_k, dt)
                if d_pid in self._orig_port_waypoints:
                    d_pos = _eval_waypoints_at_step(self._orig_port_waypoints[d_pid], field_k, dt)
            out.append(
                LiveDivisionEvent(
                    time=t_exact,
                    step_index=step_i,
                    mother_cell_id=ev.mother,
                    daughter_cell_id=ev.daughter,
                    mother_slot_index=self._cell_index_by_id[ev.mother],
                    daughter_slot_index=self._cell_index_by_id[ev.daughter],
                    volume_fraction=float(ev.volume_fraction),
                    area_fraction=float(ev.area_fraction),
                    rotor_fraction=float(ev.rotor_fraction),
                    mother_carrier_id=_lineage_carrier_id(parent_key),
                    daughter1_carrier_id=_lineage_carrier_id(k1),
                    daughter2_carrier_id=_lineage_carrier_id(k2),
                    event_id=_lineage_event_id(parent_key),
                    mother_position_m=m_pos,
                    daughter_position_m=d_pos,
                    split_work_pJ=0.0,
                )
            )
        return out

    def _preview_state_with_pending_divisions(self) -> Any:
        """Return a host copy of `self._checkpoint.state` with any pending divisions staged at
        `self.time` applied sequentially via `moving_slot_division.apply_division_event`."""
        cur = self._model.STATE_TYPE(*(np.asarray(v) for v in self._checkpoint.state))
        if not self._has_moving_slot_division:
            return cur
        pending = self._pending_division_events()
        if not pending:
            return cur
        for ev in sorted(pending, key=lambda e: self._dormant_pos_by_id[e.daughter_cell_id]):
            payload = msd_op.DivisionEventPayload(
                mother_idx=int(ev.mother_slot_index),
                daughter_idx=int(ev.daughter_slot_index),
                volume_fraction=float(ev.volume_fraction),
                area_fraction=float(ev.area_fraction),
                rotor_fraction=float(ev.rotor_fraction),
                do_divide=True,
            )
            cur, _ = msd_op.apply_division_event(cur, self._host_layout, payload, xp=np)
        return cur

    def _live_rotor_counts(self, state: Any | None = None) -> np.ndarray:
        st = self._checkpoint.state if state is None else state
        base_rc = np.asarray([float(r.count) for r in self._declaration.rotors], dtype=np.float64)
        if hasattr(st, "division_rotor_count_increment"):
            return np.asarray(self._host_layout.rotor_count, dtype=np.float64) + np.asarray(
                st.division_rotor_count_increment, dtype=np.float64
            )
        return base_rc

    def _assemble_growth_overlay(
        self,
        volume_rates_pL_per_s: Mapping[str, float],
        area_rates_m2_per_s: Mapping[str, float],
    ) -> dict[str, np.ndarray]:
        cap = int(self._base_spec.execution.capacity)
        v_arr = np.zeros(cap, dtype=np.float64)
        a_arr = np.zeros(cap, dtype=np.float64)
        for cid in self._growth_cell_ids:
            slot = self._growth_cell_slot_by_id[cid]
            v_arr[slot] = _norm_zero(float(volume_rates_pL_per_s[cid]))
            a_arr[slot] = _norm_zero(float(area_rates_m2_per_s[cid]))
        v_arr.setflags(write=False)
        a_arr.setflags(write=False)
        return {
            "growth_volume_rate_pL_s": v_arr,
            "growth_area_rate_m2_s": a_arr,
        }

    def _assemble_port_overlay(
        self, positions_m: Mapping[str, tuple[float, float, float]], at_time: float
    ) -> dict[str, np.ndarray]:
        p_cnt = len(self._port_ids)
        pos_arr = np.asarray(
            [[_norm_zero(c) for c in positions_m[pid]] for pid in self._port_ids],
            dtype=np.float64,
        )
        overlay: dict[str, np.ndarray] = {
            "field_port_anchor_time_s": np.full((p_cnt,), float(at_time), dtype=np.float64),
            "field_port_anchor_position_m": pos_arr,
            "field_port_velocity_m_per_s": np.zeros((p_cnt, 3), dtype=np.float64),
        }
        for arr in overlay.values():
            arr.setflags(write=False)
        return overlay

    def _assemble_rotor_overlay(
        self,
        *,
        directions: Mapping[str, int],
        resistance: Mapping[str, tuple[tuple[float, ...], ...]],
        drag: Mapping[str, float],
        torque: Mapping[str, float],
        locked: Mapping[str, int],
    ) -> dict[str, np.ndarray]:
        rotors = self._declaration.rotors
        overlay: dict[str, np.ndarray] = {
            "rotor_torque_pN_nm": np.asarray([float(torque[r.id]) for r in rotors], dtype=np.float64),
            "rotor_lock": np.asarray([float(locked[r.id]) for r in rotors], dtype=np.float64),
        }
        if "rotor_direction" in self._control_fields:
            overlay["rotor_direction"] = np.asarray(
                [float(directions[r.id]) for r in rotors], dtype=np.float64
            )
        if "rotor_resistance_matrix_ctrl" in self._control_fields:
            drag_override = (
                {rid: drag[rid] for rid in self._live_drag_ids if rid in drag}
                if self._declaration.scheduled_drag
                else None
            )
            res_override = (
                {c.id: resistance[c.id] for c in self._declaration.couplings}
                if self._declaration.scheduled_resistance
                else None
            )
            r_mat, chol_t = transporter.assemble_coupled_resistance_step(
                self._declaration,
                drag_by_id=drag_override or None,
                resistance_by_id=res_override,
            )
            overlay["rotor_resistance_matrix_ctrl"] = r_mat
            overlay["rotor_resistance_chol_ctrl"] = chol_t
        elif "rotor_drag_gamma" in self._control_fields:
            gamma_vals = []
            for r in rotors:
                if r.id in drag and r.id in self._live_drag_ids:
                    v = float(drag[r.id])
                    gamma_vals.append(v / (2.0 * math.pi) if r.drag_per == "Hz" else v)
                else:
                    gamma_vals.append(float(r.gamma))
            overlay["rotor_drag_gamma"] = np.asarray(gamma_vals, dtype=np.float64)
        for arr in overlay.values():
            arr.setflags(write=False)
        return overlay

    def _build_control_row(
        self, at_time: float, *, overlay: Mapping[str, np.ndarray] | None = None
    ) -> Any:
        ov = self._combined_overlay() if overlay is None else overlay
        idx = int(np.searchsorted(self._base_clock, at_time, side="right") - 1)
        idx = max(0, min(idx, len(self._base_clock) - 1))
        fields = [
            ov[name] if name in ov else self._base_change_controls[k][idx]
            for k, name in enumerate(self._control_fields)
        ]
        return self._control_type(*fields)

    def _build_controls_batch(
        self, times: np.ndarray, *, overlay: Mapping[str, np.ndarray] | None = None
    ) -> Any:
        ov = self._combined_overlay() if overlay is None else overlay
        t_arr = np.asarray(times, dtype=np.float64)
        n = len(t_arr)
        idx = np.searchsorted(self._base_clock, t_arr, side="right") - 1
        idx = np.clip(idx, 0, len(self._base_clock) - 1)
        fields = []
        for k, name in enumerate(self._control_fields):
            if name in ov:
                arr = ov[name]
                out = np.empty((n, *arr.shape), dtype=arr.dtype)
                out[:] = arr
                fields.append(out)
            else:
                fields.append(self._base_change_controls[k][idx])
        return self._control_type(*fields)

    def _prepare_chunk_dev_inputs(
        self, chunk_times_start: np.ndarray, chunk_steps: np.ndarray, real_steps: int, width: int
    ) -> tuple[Any, Any, Any]:
        """Build/reuse device-resident (dev_steps, dev_controls, enabled) for one JIT chunk
        without np.pad or redundant device_put on unchanged leaves (exact 0-ULP parity)."""
        if width != self._window_width:
            raise ValueError(
                f"_prepare_chunk_dev_inputs width={width} does not match session "
                f"window_width={self._window_width}"
            )
        enabled = self._enabled_cache.get(real_steps)
        if enabled is None:
            enabled = jax.device_put(np.arange(width) < real_steps, self._device)
            jax.block_until_ready(enabled)
            if len(self._enabled_cache) >= 64:
                del self._enabled_cache[next(iter(self._enabled_cache))]
            self._enabled_cache[real_steps] = enabled

        padding = width - real_steps
        if padding:
            padded_steps = np.zeros(width, dtype=chunk_steps.dtype)
            padded_steps[:real_steps] = chunk_steps
        else:
            padded_steps = chunk_steps

        ov = self._combined_overlay()
        t0 = float(chunk_times_start[0])
        base_idx = bisect_right(self._base_clock_tuple, t0) - 1
        base_idx = max(0, min(base_idx, len(self._base_clock_tuple) - 1))
        single_regime = (
            base_idx == len(self._base_clock_tuple) - 1
            or float(chunk_times_start[-1]) < self._base_clock_tuple[base_idx + 1]
        )
        if single_regime:
            base_key = (base_idx, real_steps)
            base_dev = self._base_dev_leaves_cache.get(base_key)
            fields: list[Any] = [None] * len(self._control_fields)
            pending_indices: list[int] = []
            pending_host: list[np.ndarray] = []
            pending_ov_keys: list[tuple[str, tuple[int, tuple[int, ...], str, bytes]]] = []
            build_base = base_dev is None
            base_indices_to_put: list[int] = []

            for k, name in enumerate(self._control_fields):
                if name in ov:
                    arr = ov[name]
                    sig = (real_steps, arr.shape, arr.dtype.str, arr.tobytes())
                    cached_ov = self._overlay_dev_cache.get(name)
                    if cached_ov is not None and cached_ov[0] == sig:
                        fields[k] = cached_ov[1]
                    else:
                        if padding:
                            out = np.zeros((width, *arr.shape), dtype=arr.dtype)
                            out[:real_steps] = arr
                        else:
                            out = np.empty((width, *arr.shape), dtype=arr.dtype)
                            out[:] = arr
                        pending_indices.append(k)
                        pending_host.append(out)
                        pending_ov_keys.append((name, sig))
                elif not build_base and base_dev[k] is not None:
                    fields[k] = base_dev[k]
                else:
                    row = self._base_change_controls[k][base_idx]
                    if padding:
                        out = np.zeros((width, *row.shape), dtype=row.dtype)
                        out[:real_steps] = row
                    else:
                        out = np.empty((width, *row.shape), dtype=row.dtype)
                        out[:] = row
                    base_indices_to_put.append(k)
                    pending_indices.append(k)
                    pending_host.append(out)
                    pending_ov_keys.append(("", (0, (), "", b"")))

            if pending_host:
                put_results = jax.device_put((padded_steps, *pending_host), self._device)
                jax.block_until_ready(put_results)
                dev_steps = put_results[0]
                for idx_p, (k, (ov_name, sig)) in enumerate(
                    zip(pending_indices, pending_ov_keys, strict=True), start=1
                ):
                    dev_arr = put_results[idx_p]
                    fields[k] = dev_arr
                    if ov_name:
                        self._overlay_dev_cache[ov_name] = (sig, dev_arr)
            else:
                dev_steps = jax.device_put(padded_steps, self._device)
                jax.block_until_ready(dev_steps)

            if build_base or base_indices_to_put:
                new_base = (
                    list(base_dev)
                    if base_dev is not None
                    else [None] * len(self._control_fields)
                )
                for k in base_indices_to_put:
                    new_base[k] = fields[k]
                if (
                    base_key not in self._base_dev_leaves_cache
                    and len(self._base_dev_leaves_cache) >= 16
                ):
                    del self._base_dev_leaves_cache[next(iter(self._base_dev_leaves_cache))]
                self._base_dev_leaves_cache[base_key] = tuple(new_base)

            return dev_steps, self._control_type(*fields), enabled

        idx = np.searchsorted(self._base_clock, chunk_times_start, side="right") - 1
        idx = np.clip(idx, 0, len(self._base_clock) - 1)
        host_fields = []
        for k, name in enumerate(self._control_fields):
            if name in ov:
                arr = ov[name]
                if padding:
                    out = np.zeros((width, *arr.shape), dtype=arr.dtype)
                    out[:real_steps] = arr
                else:
                    out = np.empty((width, *arr.shape), dtype=arr.dtype)
                    out[:] = arr
                host_fields.append(out)
            else:
                sliced = self._base_change_controls[k][idx]
                if padding:
                    out = np.zeros((width, *sliced.shape[1:]), dtype=sliced.dtype)
                    out[:real_steps] = sliced
                    host_fields.append(out)
                else:
                    host_fields.append(sliced)
        dev_steps, dev_controls = jax.device_put(
            (padded_steps, self._control_type(*host_fields)), self._device
        )
        jax.block_until_ready((dev_steps, dev_controls))
        return dev_steps, dev_controls, enabled

    def _verify_control_domain(self, overlay: Mapping[str, np.ndarray], at_time: float) -> None:
        ctrl_row = self._build_control_row(at_time, overlay=overlay)
        if self._is_composite:
            inner_ctrl = self._model.inner.inner_control(ctrl_row)
        else:
            inner_ctrl = ctrl_row
        inner_layout = self._inner_host_layout
        with np.errstate(all="ignore"):
            ok = bool(transporter.control_domain(inner_ctrl, inner_layout, xp=np))
        if not ok:
            raise ConfigError(
                "live_session_control_domain_invalid: staged live rotor control row failed "
                "transporter.control_domain validation"
            )
        if self._field_op is not None:
            with np.errstate(all="ignore"):
                field_ok = bool(self._field_op.control_valid(ctrl_row, self._host_layout, xp=np))
            if not field_ok:
                raise ConfigError(
                    "live_session_control_domain_invalid: staged live continuum field control row "
                    "failed continuum_field_exchange.control_valid validation"
                )
        if self._growth_op is not None:
            with np.errstate(all="ignore"):
                growth_ok = bool(self._growth_op.control_valid(ctrl_row, self._host_layout, xp=np))
            if not growth_ok:
                raise ConfigError(
                    "live_session_control_domain_invalid: staged live cell growth control row "
                    "failed cell_growth.control_valid validation"
                )
        if self._division_op is not None:
            with np.errstate(all="ignore"):
                div_ok = bool(self._division_op.control_valid(ctrl_row, self._host_layout, xp=np))
            if not div_ok:
                raise ConfigError(
                    "live_session_control_domain_invalid: staged live division control row "
                    "failed moving_slot_division.control_valid validation"
                )

    def _validate_propulsion_against_loads(
        self,
        propulsion: Mapping[str, PropulsionCoupling],
        resistance: Mapping[str, tuple[tuple[float, ...], ...]],
        drag: Mapping[str, float],
        *,
        active_cell_mask: np.ndarray | None = None,
        live_rotor_count: np.ndarray | None = None,
    ) -> None:
        """Enforce complete-block matching and equilibrated Schur-complement consistency for every
        attached `GrandResistanceCoupling` against candidate `(resistance, drag)` before committing,
        and refuse dormant or inactive rotor attachment across both `GrandResistanceCoupling` and
        `PropulsionMobilityCoupling`. `PropulsionMobilityCoupling` otherwise checks rotor-ID
        membership and optional `coupling_id` rotor-set match without cross-checking loads."""
        check_dormant = self._has_moving_slot_division
        eff_cells = (
            (self._effective_active_cell_mask() if active_cell_mask is None else active_cell_mask)
            if check_dormant
            else None
        )
        eff_rc = (
            (
                self._live_rotor_counts(self._preview_state_with_pending_divisions())
                if live_rotor_count is None
                else live_rotor_count
            )
            if check_dormant
            else None
        )
        for body_id, coupling in propulsion.items():
            for rid in coupling.rotor_ids:
                if rid not in self._rotors_by_id:
                    raise ConfigError(
                        f"live_session_invalid_propulsion: body {body_id!r} references unknown "
                        f"rotor {rid!r}"
                    )
            if coupling.coupling_id is not None:
                if coupling.coupling_id not in self._couplings_by_id:
                    raise ConfigError(
                        f"live_session_invalid_propulsion: body {body_id!r} references unknown "
                        f"coupling_id {coupling.coupling_id!r}"
                    )
                c_decl = self._couplings_by_id[coupling.coupling_id]
                if frozenset(coupling.rotor_ids) != frozenset(c_decl.rotors):
                    raise ConfigError(
                        f"live_session_invalid_propulsion: body {body_id!r} rotor_ids "
                        f"{coupling.rotor_ids!r} do not match declared coupling "
                        f"{coupling.coupling_id!r} rotors {c_decl.rotors!r}"
                    )
            if check_dormant and eff_cells is not None and eff_rc is not None:
                for rid in coupling.rotor_ids:
                    cid = self._rotor_to_cell_id.get(rid)
                    r_idx = self._rotor_index_by_id[rid]
                    cell_live = (
                        bool(eff_cells[self._cell_index_by_id[cid]])
                        if cid is not None
                        else True
                    )
                    rotor_live = bool(eff_rc[r_idx] > 0.0)
                    if not cell_live or not rotor_live:
                        raise ConfigError(
                            f"live_session_dormant_propulsion_refused: body {body_id!r} "
                            f"cannot attach {type(coupling).__name__} to dormant or inactive "
                            f"rotor {rid!r} (cell={cid!r}, cell_active={cell_live}, "
                            f"rotor_count={float(eff_rc[r_idx])!r})"
                        )
            if isinstance(coupling, GrandResistanceCoupling):
                r_set = frozenset(coupling.rotor_ids)
                matched_coupling = None
                for c in self._declaration.couplings:
                    if frozenset(c.rotors) == r_set:
                        matched_coupling = c
                        break
                if matched_coupling is not None:
                    if coupling.coupling_id is not None and coupling.coupling_id != matched_coupling.id:
                        raise ConfigError(
                            f"live_session_invalid_propulsion: body {body_id!r} coupling_id "
                            f"{coupling.coupling_id!r} does not match matched coupling "
                            f"{matched_coupling.id!r}"
                        )
                    raw_mat = np.asarray(resistance[matched_coupling.id], dtype=np.float64)
                    r_rad = (
                        raw_mat / (2.0 * math.pi)
                        if matched_coupling.resistance_per == "Hz"
                        else raw_mat
                    )
                    perm = [matched_coupling.rotors.index(rid) for rid in coupling.rotor_ids]
                    r_expected = r_rad[np.ix_(perm, perm)]
                elif len(coupling.rotor_ids) == 1 and coupling.rotor_ids[0] not in self._coupled_ids:
                    rid = coupling.rotor_ids[0]
                    r_obj = self._rotors_by_id[rid]
                    if rid in drag:
                        val = float(drag[rid])
                        gamma = val / (2.0 * math.pi) if r_obj.drag_per == "Hz" else val
                    else:
                        gamma = float(r_obj.gamma)
                    r_expected = np.asarray([[gamma]], dtype=np.float64)
                else:
                    raise ConfigError(
                        f"live_session_invalid_propulsion: body {body_id!r} "
                        f"GrandResistanceCoupling rotor_ids={coupling.rotor_ids!r} must match a "
                        "complete declared rotor_coupling group or a single uncoupled rotor in v1"
                    )
                r_eff = coupling.effective_shaft_resistance_pN_nm_s_per_rad()
                scale = max(
                    float(np.max(np.abs(r_expected))),
                    float(np.max(np.abs(r_eff))),
                    1e-30,
                )
                err = float(np.max(np.abs(r_eff - r_expected)))
                if not math.isfinite(err) or err > coupling.tolerance_rtol * scale:
                    raise ConfigError(
                        f"live_session_propulsion_resistance_mismatch: body {body_id!r} "
                        f"GrandResistanceCoupling Schur complement R_eff disagrees with active "
                        f"physical resistance (max_abs_err={err:.3e}, rel_err={err / scale:.3e} > "
                        f"tolerance_rtol={coupling.tolerance_rtol:.3e})"
                    )

    def _validate_propulsion_map(
        self,
        propulsion: Any,
        resistance: Mapping[str, tuple[tuple[float, ...], ...]],
        drag: Mapping[str, float],
        *,
        active_cell_mask: np.ndarray | None = None,
        live_rotor_count: np.ndarray | None = None,
    ) -> Mapping[str, PropulsionCoupling]:
        if not isinstance(propulsion, Mapping):
            raise ConfigError(
                "live_session_invalid_propulsion: propulsion must be a mapping "
                "{body_id: GrandResistanceCoupling | PropulsionMobilityCoupling}"
            )
        checked: dict[str, PropulsionCoupling] = {}
        for body_id, coupling in propulsion.items():
            if type(body_id) is not str or not body_id:
                raise ConfigError(
                    "live_session_invalid_propulsion: propulsion body_id must be a non-empty "
                    f"string (got {body_id!r})"
                )
            if not isinstance(coupling, (GrandResistanceCoupling, PropulsionMobilityCoupling)):
                raise ConfigError(
                    f"live_session_invalid_propulsion: propulsion[{body_id!r}] must be a "
                    "GrandResistanceCoupling or PropulsionMobilityCoupling"
                )
            checked[body_id] = coupling
        self._validate_propulsion_against_loads(
            checked,
            resistance,
            drag,
            active_cell_mask=active_cell_mask,
            live_rotor_count=live_rotor_count,
        )
        return MappingProxyType(checked)

    def _make_control_snapshot(
        self, at_time: float, *, is_control_change: bool
    ) -> LiveRotorControlSnapshot:
        uncoupled = tuple(r for r in self._declaration.rotors if r.id not in self._coupled_ids)
        return LiveRotorControlSnapshot(
            time=float(at_time),
            directions=MappingProxyType(
                {r.id: int(self._current_directions[r.id]) for r in self._declaration.rotors}
            ),
            coupling_resistance=MappingProxyType(
                {c.id: self._current_resistance[c.id] for c in self._declaration.couplings}
            ),
            coupling_per=MappingProxyType(
                {c.id: c.resistance_per for c in self._declaration.couplings}
            ),
            drag=MappingProxyType({r.id: float(self._current_drag[r.id]) for r in uncoupled}),
            drag_per=MappingProxyType({r.id: r.drag_per for r in uncoupled}),
            torque=MappingProxyType(
                {r.id: float(self._current_torque[r.id]) for r in self._declaration.rotors}
            ),
            locked=MappingProxyType(
                {r.id: int(self._current_locked[r.id]) for r in self._declaration.rotors}
            ),
            is_control_change=is_control_change,
        )

    # ------------------------------------------------------------------ atomic live control update

    def _prepare_rotor_update(
        self,
        *,
        directions: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_resistance: Mapping[str, Any] | np.ndarray | Sequence[Sequence[float]] | None = None,
        drag: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        torque: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        locked: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_per: Mapping[str, str] | str | None = None,
    ) -> tuple[
        dict[str, int],
        dict[str, tuple[tuple[float, ...], ...]],
        dict[str, float],
        dict[str, float],
        dict[str, int],
        dict[str, np.ndarray],
    ]:
        if coupling_per is not None and coupling_resistance is None:
            raise ConfigError(
                "live_session_invalid_control: coupling_per may only be supplied alongside "
                "coupling_resistance"
            )

        rotors = self._declaration.rotors
        n_rotors = len(rotors)

        new_dirs = dict(self._current_directions)
        new_res = dict(self._current_resistance)
        new_drag = dict(self._current_drag)
        new_torque = dict(self._current_torque)
        new_locked = dict(self._current_locked)

        # 1. directions
        if directions is not None:
            if not self._live_direction:
                raise ConfigError(
                    "live_session_capability_not_enabled: live_direction is disabled on this session"
                )
            if isinstance(directions, Mapping):
                for rid, val in directions.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    if not self._rotors_by_id[rid].turned:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} is a free rotor "
                            "(no turned_by); direction applies only to turned rotors"
                        )
                    d = _strict_int(val, f"directions[{rid!r}]")
                    if d not in (-1, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: directions[{rid!r}] must be strict "
                            f"integer -1 or +1, got {val!r}"
                        )
                    new_dirs[rid] = d
            elif isinstance(directions, np.ndarray):
                if directions.ndim != 1 or directions.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: directions array must have shape "
                        f"({n_rotors},), got {directions.shape}"
                    )
                if directions.dtype.kind not in ("i", "u"):
                    raise ConfigError(
                        "live_session_invalid_control: directions array requires integer dtype, "
                        f"got {directions.dtype}"
                    )
                for r, val in zip(rotors, directions.tolist(), strict=True):
                    d = _strict_int(val, f"directions[{r.id!r}]")
                    if d not in (-1, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: directions[{r.id!r}] must be -1 or +1, "
                            f"got {val!r}"
                        )
                    if not r.turned and d != 1:
                        raise ConfigError(
                            f"live_session_invalid_control: free rotor {r.id!r} direction must be +1"
                        )
                    new_dirs[r.id] = d
            elif isinstance(directions, Sequence) and not isinstance(
                directions, (str, bytes, bytearray)
            ):
                if len(directions) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: directions sequence length {len(directions)} "
                        f"does not match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, directions, strict=True):
                    d = _strict_int(val, f"directions[{r.id!r}]")
                    if d not in (-1, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: directions[{r.id!r}] must be -1 or +1, "
                            f"got {val!r}"
                        )
                    if not r.turned and d != 1:
                        raise ConfigError(
                            f"live_session_invalid_control: free rotor {r.id!r} direction must be +1"
                        )
                    new_dirs[r.id] = d
            else:
                raise ConfigError(
                    "live_session_invalid_control: directions must be a mapping or length-W "
                    "sequence of strict integers in {-1, +1}"
                )

        # 2. coupling_resistance (+ optional coupling_per)
        if coupling_resistance is not None:
            if not self._live_resistance or not self._declaration.couplings:
                raise ConfigError(
                    "live_session_capability_not_enabled: live_resistance is disabled or the world "
                    "declares no rotor_couplings"
                )
            per_map: dict[str, str] = {}
            if coupling_per is not None:
                if isinstance(coupling_per, str):
                    if len(self._declaration.couplings) != 1:
                        raise ConfigError(
                            "live_session_invalid_control: scalar string coupling_per requires "
                            f"exactly 1 coupling group (got {len(self._declaration.couplings)})"
                        )
                    per_map[self._declaration.couplings[0].id] = coupling_per
                elif isinstance(coupling_per, Mapping):
                    for cid, pv in coupling_per.items():
                        if cid not in self._couplings_by_id:
                            raise ConfigError(
                                f"live_session_invalid_control: unknown coupling {cid!r} in coupling_per"
                            )
                        if type(pv) is not str:
                            raise ConfigError(
                                f"live_session_invalid_control: coupling_per[{cid!r}] must be a string"
                            )
                        per_map[cid] = pv
                else:
                    raise ConfigError(
                        "live_session_invalid_control: coupling_per must be a string or mapping"
                    )

            if isinstance(coupling_resistance, Mapping):
                if not coupling_resistance:
                    raise ConfigError(
                        "live_session_invalid_control: coupling_resistance mapping cannot be empty"
                    )
                for cid in coupling_resistance:
                    if cid not in self._couplings_by_id:
                        raise ConfigError(
                            f"live_session_invalid_control: unknown rotor coupling {cid!r}"
                        )
                res_map = dict(coupling_resistance)
            else:
                if len(self._declaration.couplings) != 1:
                    raise ConfigError(
                        "live_session_invalid_control: bare coupling_resistance matrix is allowed "
                        f"only when exactly 1 coupling group is declared (got "
                        f"{len(self._declaration.couplings)}); pass a mapping {{coupling_id: matrix}}"
                    )
                res_map = {self._declaration.couplings[0].id: coupling_resistance}

            for cid, pv in per_map.items():
                decl_per = self._couplings_by_id[cid].resistance_per
                if pv not in rotor_law.DRAG_CONVENTIONS or pv != decl_per:
                    raise ConfigError(
                        f"live_session_invalid_control: coupling {cid!r} per={pv!r} does not match "
                        f"declared resistance.per={decl_per!r}"
                    )

            for cid, mat in res_map.items():
                c = self._couplings_by_id[cid]
                per = per_map.get(cid, c.resistance_per)
                _, sym_decl, _ = transporter.validate_live_spd_matrix(
                    mat,
                    len(c.rotors),
                    per,
                    f"live_session_invalid_control: coupling {cid!r}",
                )
                new_res[cid] = sym_decl

        # 3. drag
        if drag is not None:
            if not self._live_drag:
                raise ConfigError(
                    "live_session_capability_not_enabled: live_drag is disabled on this session"
                )
            if isinstance(drag, Mapping):
                for rid, val in drag.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    if rid in self._coupled_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} belongs to a coupled "
                            "group; update its resistance via coupling_resistance instead of drag"
                        )
                    if rid not in self._live_drag_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} has zero initial drag and "
                            "cannot take a live scalar drag schedule"
                        )
                    new_drag[rid] = _positive_real(val, f"drag[{rid!r}]")
            elif isinstance(drag, np.ndarray):
                if self._coupled_ids:
                    raise ConfigError(
                        "live_session_invalid_control: positional drag array is refused when any "
                        "rotor is coupled; pass a mapping {rotor_id: drag} for uncoupled rotors"
                    )
                if drag.ndim != 1 or drag.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: drag array must have shape ({n_rotors},), "
                        f"got {drag.shape}"
                    )
                if drag.dtype.kind not in ("f", "i", "u"):
                    raise ConfigError(
                        f"live_session_invalid_control: drag array requires real numeric dtype, "
                        f"got {drag.dtype}"
                    )
                for r, val in zip(rotors, drag.tolist(), strict=True):
                    if r.id not in self._live_drag_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {r.id!r} has zero initial drag"
                        )
                    new_drag[r.id] = _positive_real(val, f"drag[{r.id!r}]")
            elif isinstance(drag, Sequence) and not isinstance(drag, (str, bytes, bytearray)):
                if self._coupled_ids:
                    raise ConfigError(
                        "live_session_invalid_control: positional drag sequence is refused when any "
                        "rotor is coupled; pass a mapping {rotor_id: drag} for uncoupled rotors"
                    )
                if len(drag) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: drag sequence length {len(drag)} does not "
                        f"match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, drag, strict=True):
                    if r.id not in self._live_drag_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {r.id!r} has zero initial drag"
                        )
                    new_drag[r.id] = _positive_real(val, f"drag[{r.id!r}]")
            else:
                raise ConfigError(
                    "live_session_invalid_control: drag must be a mapping or length-W sequence of "
                    "positive finite numbers"
                )

        # 4. torque
        if torque is not None:
            if isinstance(torque, Mapping):
                for rid, val in torque.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    if self._rotors_by_id[rid].external_source is None:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} declares no "
                            "external_source and cannot accept applied external torque"
                        )
                    new_torque[rid] = _finite_real(val, f"torque[{rid!r}]")
            elif isinstance(torque, np.ndarray):
                if any(r.external_source is None for r in rotors):
                    raise ConfigError(
                        "live_session_invalid_control: positional torque array requires every rotor "
                        "to declare external_source; pass a mapping {rotor_id: torque}"
                    )
                if torque.ndim != 1 or torque.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: torque array must have shape ({n_rotors},), "
                        f"got {torque.shape}"
                    )
                if torque.dtype.kind not in ("f", "i", "u"):
                    raise ConfigError(
                        f"live_session_invalid_control: torque array requires real numeric dtype, "
                        f"got {torque.dtype}"
                    )
                for r, val in zip(rotors, torque.tolist(), strict=True):
                    new_torque[r.id] = _finite_real(val, f"torque[{r.id!r}]")
            elif isinstance(torque, Sequence) and not isinstance(torque, (str, bytes, bytearray)):
                if any(r.external_source is None for r in rotors):
                    raise ConfigError(
                        "live_session_invalid_control: positional torque sequence requires every "
                        "rotor to declare external_source; pass a mapping {rotor_id: torque}"
                    )
                if len(torque) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: torque sequence length {len(torque)} does "
                        f"not match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, torque, strict=True):
                    new_torque[r.id] = _finite_real(val, f"torque[{r.id!r}]")
            else:
                raise ConfigError(
                    "live_session_invalid_control: torque must be a mapping or length-W sequence "
                    "of finite numbers"
                )

        # 5. locked
        if locked is not None:
            if isinstance(locked, Mapping):
                for rid, val in locked.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    lk = _strict_int(val, f"locked[{rid!r}]")
                    if lk not in (0, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: locked[{rid!r}] must be strict integer "
                            f"0 or 1, got {val!r}"
                        )
                    new_locked[rid] = lk
            elif isinstance(locked, np.ndarray):
                if locked.ndim != 1 or locked.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: locked array must have shape ({n_rotors},), "
                        f"got {locked.shape}"
                    )
                if locked.dtype.kind not in ("i", "u"):
                    raise ConfigError(
                        "live_session_invalid_control: locked array requires integer dtype, "
                        f"got {locked.dtype}"
                    )
                for r, val in zip(rotors, locked.tolist(), strict=True):
                    lk = _strict_int(val, f"locked[{r.id!r}]")
                    if lk not in (0, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: locked[{r.id!r}] must be 0 or 1, "
                            f"got {val!r}"
                        )
                    new_locked[r.id] = lk
            elif isinstance(locked, Sequence) and not isinstance(locked, (str, bytes, bytearray)):
                if len(locked) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: locked sequence length {len(locked)} does "
                        f"not match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, locked, strict=True):
                    lk = _strict_int(val, f"locked[{r.id!r}]")
                    if lk not in (0, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: locked[{r.id!r}] must be 0 or 1, "
                            f"got {val!r}"
                        )
                    new_locked[r.id] = lk
            else:
                raise ConfigError(
                    "live_session_invalid_control: locked must be a mapping or length-W sequence "
                    "of strict integers in {0, 1}"
                )

        new_overlay = self._assemble_rotor_overlay(
            directions=new_dirs,
            resistance=new_res,
            drag=new_drag,
            torque=new_torque,
            locked=new_locked,
        )
        return new_dirs, new_res, new_drag, new_torque, new_locked, new_overlay

    def _commit_rotor_update(
        self,
        new_dirs: dict[str, int],
        new_res: dict[str, tuple[tuple[float, ...], ...]],
        new_drag: dict[str, float],
        new_torque: dict[str, float],
        new_locked: dict[str, int],
        new_overlay: dict[str, np.ndarray],
        *,
        refresh_boundary: bool = True,
    ) -> LiveRotorControlSnapshot:
        self._current_directions = new_dirs
        self._current_resistance = new_res
        self._current_drag = new_drag
        self._current_torque = new_torque
        self._current_locked = new_locked
        self._rotor_overlay = new_overlay

        snap = self._make_control_snapshot(self.time, is_control_change=True)
        if self._control_history and self._control_history[-1].time == self.time:
            self._control_history[-1] = snap
        else:
            self._control_history.append(snap)
        if refresh_boundary:
            self._record_boundary_snapshot_at_current_time(rotor_updated=True)
        return snap

    def set_rotor_controls(
        self,
        *,
        directions: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_resistance: Mapping[str, Any] | np.ndarray | Sequence[Sequence[float]] | None = None,
        drag: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        torque: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        locked: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_per: Mapping[str, str] | str | None = None,
    ) -> LiveRotorControlSnapshot:
        """Atomically validate and stage updated physical rotor controls from `self.time` onward.

        Strong exception guarantee: any validation failure (including `GrandResistanceCoupling`
        Schur-complement mismatch against updated `coupling_resistance` or `drag`) raises
        `ConfigError` without mutating staged controls, propulsion couplings, or control history.
        """
        self._require_open()
        self._require_not_incomplete()
        if (
            directions is None
            and coupling_resistance is None
            and drag is None
            and torque is None
            and locked is None
        ):
            raise ConfigError(
                "live_session_empty_control_update: supply at least one of directions, "
                "coupling_resistance, drag, torque, or locked"
            )
        new_dirs, new_res, new_drag, new_torque, new_locked, new_overlay = (
            self._prepare_rotor_update(
                directions=directions,
                coupling_resistance=coupling_resistance,
                drag=drag,
                torque=torque,
                locked=locked,
                coupling_per=coupling_per,
            )
        )
        # Adviser Amendment 2: enforce GrandResistanceCoupling consistency on EVERY load setter.
        if self._propulsion:
            self._validate_propulsion_against_loads(self._propulsion, new_res, new_drag)
        self._verify_control_domain(self._merge_overlays(rotor=new_overlay), self.time)
        return self._commit_rotor_update(
            new_dirs, new_res, new_drag, new_torque, new_locked, new_overlay
        )

    def _parse_port_positions_input(
        self, positions: Any, *, base_positions: Mapping[str, tuple[float, float, float]]
    ) -> dict[str, tuple[float, float, float]]:
        p_cnt = len(self._port_ids)
        out = dict(base_positions)
        if isinstance(positions, Mapping):
            if not positions:
                raise ConfigError(
                    "live_session_invalid_port_position: positions mapping cannot be empty"
                )
            for pid, vec in positions.items():
                if pid not in self._port_index_by_id:
                    raise ConfigError(
                        f"live_session_invalid_port_position: unknown port {pid!r}"
                    )
                out[pid] = _parse_vec3(vec, f"positions[{pid!r}]")
            return out
        if isinstance(positions, np.ndarray):
            arr = _parse_real_matrix_2d(
                positions,
                p_cnt,
                3,
                "positions",
                prefix="live_session_invalid_port_position",
            )
            for idx, pid in enumerate(self._port_ids):
                out[pid] = (float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2]))
            return out
        if isinstance(positions, Sequence) and not isinstance(positions, (str, bytes, bytearray)):
            if len(positions) != p_cnt:
                raise ConfigError(
                    f"live_session_invalid_port_position: positions sequence length "
                    f"{len(positions)} does not match port count {p_cnt}"
                )
            for pid, vec in zip(self._port_ids, positions, strict=True):
                out[pid] = _parse_vec3(vec, f"positions[{pid!r}]")
            return out
        raise ConfigError(
            "live_session_invalid_port_position: positions must be a non-empty mapping "
            "{port_id: (x, y, z)} or a [P, 3] numeric array/sequence"
        )

    def _parse_port_velocities_input(
        self, velocities: Any
    ) -> dict[str, tuple[float, float, float]]:
        p_cnt = len(self._port_ids)
        out = {pid: (0.0, 0.0, 0.0) for pid in self._port_ids}
        if isinstance(velocities, Mapping):
            if not velocities:
                raise ConfigError(
                    "live_session_invalid_port_position: velocities mapping cannot be empty"
                )
            for pid, vec in velocities.items():
                if pid not in self._port_index_by_id:
                    raise ConfigError(
                        f"live_session_invalid_port_position: unknown port {pid!r} in velocities"
                    )
                out[pid] = _parse_vec3(vec, f"velocities[{pid!r}]")
            return out
        if isinstance(velocities, np.ndarray):
            arr = _parse_real_matrix_2d(
                velocities,
                p_cnt,
                3,
                "velocities",
                prefix="live_session_invalid_port_position",
            )
            for idx, pid in enumerate(self._port_ids):
                out[pid] = (float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2]))
            return out
        if isinstance(velocities, Sequence) and not isinstance(velocities, (str, bytes, bytearray)):
            if len(velocities) != p_cnt:
                raise ConfigError(
                    f"live_session_invalid_port_position: velocities sequence length "
                    f"{len(velocities)} does not match port count {p_cnt}"
                )
            for pid, vec in zip(self._port_ids, velocities, strict=True):
                out[pid] = _parse_vec3(vec, f"velocities[{pid!r}]")
            return out
        raise ConfigError(
            "live_session_invalid_port_position: velocities must be a non-empty mapping "
            "{port_id: (vx, vy, vz)} or a [P, 3] numeric array/sequence"
        )

    def _map_port_positions_with_base(
        self,
        positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray,
        *,
        base_positions: Mapping[str, tuple[float, float, float]] | None = None,
        velocities: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray | None = None,
        boundary_mode: str | Sequence[str] = "grid_reflect",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> PortBoundaryMapping:
        self._require_open()
        self._require_continuum_field()
        rules, margins = _resolve_boundary_rules(
            boundary_mode,
            wall_margin_m,
            self._field_low_m,
            self._field_high_m,
            self._field_periodic_xyz,
        )
        if base_positions is None:
            cur_snap = self.current_port_positions
            assert cur_snap is not None
            resolved_base = cur_snap.positions_m
        else:
            resolved_base = base_positions
        raw_pos = self._parse_port_positions_input(positions, base_positions=resolved_base)
        raw_vel = (
            self._parse_port_velocities_input(velocities) if velocities is not None else None
        )

        mapped_pos: dict[str, tuple[float, float, float]] = {}
        wraps: dict[str, tuple[int, int, int]] = {}
        refs: dict[str, tuple[int, int, int]] = {}
        vsigns: dict[str, tuple[int, int, int]] = {}
        clamped_map: dict[str, tuple[bool, bool, bool]] = {}
        mapped_vel: dict[str, tuple[float, float, float]] | None = {} if raw_vel is not None else None

        pos_rows: list[tuple[float, float, float]] = []
        vel_rows: list[tuple[float, float, float]] = []

        for pid in self._port_ids:
            px, py, pz = raw_pos[pid]
            mx_vals: list[float] = []
            w_vals: list[int] = []
            r_vals: list[int] = []
            s_vals: list[int] = []
            c_vals: list[bool] = []
            for d, coord in enumerate((px, py, pz)):
                axis_name = ("x", "y", "z")[d]
                m_x, w_c, r_c, v_s, cl = _map_axis_coord(
                    coord,
                    self._field_low_m[d],
                    self._field_high_m[d],
                    rules[d],
                    margins[d],
                    f"positions[{pid!r}][{axis_name}]",
                )
                mx_vals.append(m_x)
                w_vals.append(w_c)
                r_vals.append(r_c)
                s_vals.append(v_s)
                c_vals.append(cl)
            pos_t = (mx_vals[0], mx_vals[1], mx_vals[2])
            mapped_pos[pid] = pos_t
            wraps[pid] = (w_vals[0], w_vals[1], w_vals[2])
            refs[pid] = (r_vals[0], r_vals[1], r_vals[2])
            vsigns[pid] = (s_vals[0], s_vals[1], s_vals[2])
            clamped_map[pid] = (c_vals[0], c_vals[1], c_vals[2])
            pos_rows.append(pos_t)
            if raw_vel is not None and mapped_vel is not None:
                vx, vy, vz = raw_vel[pid]
                vt = (
                    _norm_zero(s_vals[0] * vx),
                    _norm_zero(s_vals[1] * vy),
                    _norm_zero(s_vals[2] * vz),
                )
                mapped_vel[pid] = vt
                vel_rows.append(vt)

        pos_arr = _readonly_copy(pos_rows, dtype=np.float64)
        vel_arr = _readonly_copy(vel_rows, dtype=np.float64) if mapped_vel is not None else None
        return PortBoundaryMapping(
            positions_m=MappingProxyType(mapped_pos),
            positions_array_m=pos_arr,
            velocities_m_per_s=MappingProxyType(mapped_vel) if mapped_vel is not None else None,
            velocities_array_m_per_s=vel_arr,
            wrap_counts=MappingProxyType(wraps),
            reflection_counts=MappingProxyType(refs),
            velocity_signs=MappingProxyType(vsigns),
            clamped=MappingProxyType(clamped_map),
        )

    def map_port_positions(
        self,
        positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray,
        *,
        velocities: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray | None = None,
        boundary_mode: str | Sequence[str] = "grid_reflect",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> PortBoundaryMapping:
        """Pure, side-effect-free kinematic box-boundary mapper aligned with `grid.boundaries`.

        Validates `boundary_mode` and `wall_margin_m` fail-closed against the grid's PDE boundary
        topology, maps raw coordinates into the canonical grid domain using half-open `[low, high)`
        periodic reduction and cancellation-free wall-distance reflection, and returns exact
        per-axis integer wrap/reflection counts and velocity reflection signs.
        """
        return self._map_port_positions_with_base(
            positions,
            base_positions=None,
            velocities=velocities,
            boundary_mode=boundary_mode,
            wall_margin_m=wall_margin_m,
        )

    def _check_dilute_volume_cap(
        self,
        idx: np.ndarray,
        w: np.ndarray,
        n_vox: int,
        *,
        state: Any | None = None,
        active_port_mask: np.ndarray | None = None,
    ) -> None:
        """Fail-closed canonical compensated dilute-suspension voxel volume cap check.

        Validates both `cell_growth` (`growth_max_dilute_volume_fraction`) and standalone
        `continuum_field_exchange` (`field_max_dilute_volume_fraction`) caps on candidate
        active cell volumes and candidate active port stencils before committing.
        """
        p = self._host_layout
        if self._field_decl is None or not hasattr(p, "field_voxel_volume_pL"):
            return
        has_growth_cap = (
            hasattr(p, "growth_max_dilute_volume_fraction")
            and hasattr(p, "growth_port_cell_weights")
            and p.growth_port_cell_weights.shape[0] > 0
        )
        has_field_cap = cfe._has_dilute_cap(p)
        if not has_growth_cap and not has_field_cap:
            return
        if state is None:
            st = (
                self._preview_state_with_pending_divisions()
                if self._has_moving_slot_division
                else self._checkpoint.state
            )
        else:
            st = state
        has_div = "division_active_cell_mask" in type(st)._fields
        active_c = (
            (np.asarray(st.division_active_cell_mask, dtype=np.int64) > 0)
            if has_div
            else np.asarray(p.active, dtype=bool)
        )
        if "growth_volume_increment_pL" in type(st)._fields:
            volumes_c = np.asarray(p.volume, dtype=np.float64) + np.asarray(
                st.growth_volume_increment_pL, dtype=np.float64
            )
        else:
            volumes_c = np.asarray(p.volume, dtype=np.float64)
        if active_port_mask is not None:
            port_act: np.ndarray | None = np.asarray(active_port_mask, dtype=bool)
        elif has_div and hasattr(p, "field_port_outside_slots"):
            port_act = (
                np.asarray(st.division_active_outside_mask, dtype=np.int64)[
                    np.asarray(p.field_port_outside_slots, dtype=np.int64)
                ]
                > 0
            )
        else:
            port_act = None

        if has_growth_cap:
            ok_g = bool(
                growth_op_mod.dilute_volume_fraction_ok(
                    p.growth_port_cell_weights,
                    volumes_c,
                    active_c,
                    idx,
                    w,
                    n_vox,
                    p.field_voxel_volume_pL,
                    p.growth_max_dilute_volume_fraction,
                    active_port_mask=port_act,
                    xp=np,
                )
            )
            if not ok_g:
                cap_g = float(np.asarray(p.growth_max_dilute_volume_fraction).reshape(-1)[0])
                raise ConfigError(
                    "live_session_dilute_volume_cap_exceeded: candidate port positions / active "
                    f"cell volumes exceed cell_growth max_dilute_volume_fraction={cap_g:.6g}"
                )
        if has_field_cap:
            cap_arr = np.asarray(p.field_max_dilute_volume_fraction, dtype=np.float64)
            cap_f = cap_arr[0] if cap_arr.ndim > 0 else cap_arr
            ok_f = bool(
                growth_op_mod.dilute_volume_fraction_ok(
                    p.field_port_cell_weights,
                    volumes_c,
                    active_c,
                    idx,
                    w,
                    n_vox,
                    p.field_voxel_volume_pL,
                    cap_f,
                    active_port_mask=port_act,
                    xp=np,
                )
            )
            if not ok_f:
                raise ConfigError(
                    "live_session_dilute_volume_cap_exceeded: candidate port positions / active "
                    "cell volumes exceed continuum_field_exchange "
                    f"max_dilute_volume_fraction={float(cap_f):.6g}"
                )

    def _prepare_port_update(
        self,
        positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray,
        *,
        boundary_mode: str | Sequence[str] = "strict",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        active_port_mask: np.ndarray | None = None,
        candidate_state: Any | None = None,
    ) -> tuple[
        dict[str, tuple[float, float, float]],
        LivePortPositionSnapshot,
        dict[str, np.ndarray],
        dict[str, tuple[int, int, int]],
        dict[str, tuple[int, int, int]],
    ]:
        if not self._live_ports or self._field_decl is None or self._exchange_interval_steps is None:
            raise ConfigError(
                "live_session_capability_not_enabled: live_ports is disabled or the session "
                f"declares no {cfe.LAW_ID}"
            )
        f_step = self.field_step_count
        f_elapsed = self.field_substep_elapsed_s
        assert f_step is not None and f_elapsed is not None
        k_exch = self._exchange_interval_steps
        if f_step == 0 and f_elapsed == 0.0:
            raise ConfigError(
                "live_session_initial_port_position_immutable: initial port positions at t=0 "
                "(step_index=0) are bound into initialise(spec); declare initial_position_m in "
                "spec and relocate ports at exchange boundaries field_step_count = m * K_exch (m >= 1)"
            )
        if f_elapsed != 0.0 or (f_step % k_exch) != 0:
            raise ConfigError(
                f"live_session_mid_exchange_port_update: port positions may only be updated at "
                f"exchange-interval boundaries field_step_count % {k_exch} == 0 with "
                f"field_substep_elapsed_s == 0.0 (current field_step_count={f_step}, "
                f"field_substep_elapsed_s={f_elapsed!r} s)"
            )

        mapping = self.map_port_positions(
            positions, boundary_mode=boundary_mode, wall_margin_m=wall_margin_m
        )

        # Validate stencils, overlap mode, and dilute volume cap before committing.
        p = self._host_layout
        shape_xyz = tuple(int(v) for v in self._field_decl.grid.shape)
        n_vox = shape_xyz[0] * shape_xyz[1] * shape_xyz[2]
        k_st = int(self._checkpoint.state.field_anchored_voxels.shape[1])
        box_span = cfe._declaration_box_span_xyz(self._field_decl)
        box_sizes = cfe._port_box_sizes(p)
        rho = cfe._port_volume_ratios(p)
        if cfe._has_port_volumes(p):
            lo_b, hi_b = cfe._port_pos_bounds_m(p, xp=np)
            in_box = (
                np.isfinite(mapping.positions_array_m)
                & (mapping.positions_array_m >= lo_b)
                & (mapping.positions_array_m <= hi_b)
            )
            if not bool(np.all(in_box)):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate live port positions violate "
                    "non-periodic physical box footprint wall margin"
                )
        idx, w = cg.compute_stencils(
            mapping.positions_array_m,
            p.field_low_m,
            p.field_spacing_m,
            shape_xyz,
            p.field_periodic_xyz,
            p.field_port_footprint_kind,
            p.field_port_gaussian_sigma_m,
            k_st,
            box_sizes_m=box_sizes,
            box_span_xyz=box_span,
            xp=np,
        )
        if self._has_moving_slot_division:
            port_act: np.ndarray | None = (
                self._effective_active_port_mask()
                if active_port_mask is None
                else np.asarray(active_port_mask, dtype=bool)
            )
            idx_chk = np.where(port_act[:, None], idx, 0)
            w_chk = np.where(port_act[:, None], w, 0.0)
        else:
            port_act = None
            idx_chk = idx
            w_chk = w
        if self._field_decl.overlap_mode == cfe.OVERLAP_DISJOINT:
            if bool(cg.footprints_overlap(idx_chk, w_chk, xp=np)):
                raise ConfigError(
                    "live_session_overlapping_ports_disjoint_mode: candidate live port positions "
                    "produce overlapping active stencils in overlap_mode='disjoint_only'"
                )
        else:
            sigma, _ = cg.compute_overlap_partitions(idx_chk, w_chk, n_vox, volume_ratios=rho, xp=np)
            if not bool(np.all(np.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate live port positions produced "
                    "non-finite or out-of-range Law A* overlap partition sigma_p"
                )
        self._check_dilute_volume_cap(
            idx_chk,
            w_chk,
            n_vox,
            state=candidate_state,
            active_port_mask=port_act,
        )

        new_pos_dict = dict(mapping.positions_m)
        new_port_overlay = self._assemble_port_overlay(new_pos_dict, float(f_step) * self.dt)

        # Compute updated cumulative wrap/reflection counters (replacing same-step live tail
        # ONLY for ports explicitly supplied in this update; preserving omitted ports' counters).
        updated_pids = (
            frozenset(positions.keys())
            if isinstance(positions, Mapping)
            else frozenset(self._port_ids)
        )
        prev_same_live = (
            self._live_port_updates[-1]
            if self._live_port_updates and self._live_port_updates[-1].step_index == f_step
            else None
        )
        wrap_inc: dict[str, tuple[int, int, int]] = {}
        ref_inc: dict[str, tuple[int, int, int]] = {}
        clamped_ax: dict[str, tuple[bool, bool, bool]] = {}
        new_wraps: dict[str, tuple[int, int, int]] = {}
        new_refs: dict[str, tuple[int, int, int]] = {}
        for pid in self._port_ids:
            if prev_same_live is not None and pid not in updated_pids:
                wrap_inc[pid] = prev_same_live.wrap_increments[pid]
                ref_inc[pid] = prev_same_live.reflection_increments[pid]
                clamped_ax[pid] = prev_same_live.clamped_axes[pid]
                new_wraps[pid] = self._cumulative_wraps[pid]
                new_refs[pid] = self._cumulative_reflections[pid]
            else:
                cw = self._cumulative_wraps[pid]
                cr = self._cumulative_reflections[pid]
                pw = (
                    prev_same_live.wrap_increments[pid]
                    if prev_same_live is not None
                    else (0, 0, 0)
                )
                pr = (
                    prev_same_live.reflection_increments[pid]
                    if prev_same_live is not None
                    else (0, 0, 0)
                )
                dw = mapping.wrap_counts[pid]
                dr = mapping.reflection_counts[pid]
                wrap_inc[pid] = dw
                ref_inc[pid] = dr
                clamped_ax[pid] = mapping.clamped[pid]
                new_wraps[pid] = (
                    cw[0] - pw[0] + dw[0],
                    cw[1] - pw[1] + dw[1],
                    cw[2] - pw[2] + dw[2],
                )
                new_refs[pid] = (
                    cr[0] - pr[0] + dr[0],
                    cr[1] - pr[1] + dr[1],
                    cr[2] - pr[2] + dr[2],
                )
        snap = LivePortPositionSnapshot(
            time=self.time,
            step_index=f_step,
            positions_m=mapping.positions_m,
            wrap_increments=MappingProxyType(wrap_inc),
            reflection_increments=MappingProxyType(ref_inc),
            clamped_axes=MappingProxyType(clamped_ax),
            is_position_change=True,
        )
        return new_pos_dict, snap, new_port_overlay, new_wraps, new_refs

    def _commit_port_update(
        self,
        new_pos_dict: dict[str, tuple[float, float, float]],
        snap: LivePortPositionSnapshot,
        new_port_overlay: dict[str, np.ndarray],
        new_wraps: dict[str, tuple[int, int, int]],
        new_refs: dict[str, tuple[int, int, int]],
        *,
        refresh_boundary: bool = True,
    ) -> LivePortPositionSnapshot:
        self._current_port_pos = new_pos_dict
        self._port_overlay = new_port_overlay
        self._cumulative_wraps = new_wraps
        self._cumulative_reflections = new_refs

        if self._port_history and self._port_history[-1].step_index == snap.step_index:
            self._port_history[-1] = snap
        else:
            self._port_history.append(snap)
        if self._live_port_updates and self._live_port_updates[-1].step_index == snap.step_index:
            self._live_port_updates[-1] = snap
        else:
            self._live_port_updates.append(snap)
        if refresh_boundary:
            self._record_boundary_snapshot_at_current_time(port_updated=True)
        return snap

    def set_port_positions(
        self,
        positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray,
        *,
        boundary_mode: str | Sequence[str] = "strict",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> LivePortPositionSnapshot:
        """Atomically validate and stage updated continuum port positions at an exchange boundary.

        Admitted strictly at `step_index > 0` with `step_index % exchange_interval_steps == 0`.
        Default `boundary_mode="strict"` refuses out-of-box coordinates fail-closed (zero silent
        drift). Strong exception guarantee: any refusal leaves all session state unchanged.
        """
        self._require_open()
        self._require_not_incomplete()
        new_pos_dict, snap, new_port_overlay, new_wraps, new_refs = self._prepare_port_update(
            positions, boundary_mode=boundary_mode, wall_margin_m=wall_margin_m
        )
        self._verify_control_domain(self._merge_overlays(port=new_port_overlay), self.time)
        return self._commit_port_update(
            new_pos_dict, snap, new_port_overlay, new_wraps, new_refs
        )

    def _prepare_growth_update(
        self, growth_rates: Mapping[str, Any]
    ) -> tuple[dict[str, float], dict[str, float], LiveGrowthRateSnapshot, dict[str, np.ndarray]]:
        if not self._has_cell_growth:
            raise ConfigError(
                f"live_session_capability_unavailable: growth_rates requires {growth_op_mod.LAW_ID}"
            )
        if not self._live_growth:
            raise ConfigError(
                "live_session_capability_disabled: live_growth is disabled on this session"
            )
        if not isinstance(growth_rates, Mapping) or not growth_rates:
            raise ConfigError(
                "live_session_invalid_control: growth_rates must be a non-empty mapping keyed by cell_id"
            )
        new_vols = dict(self._current_growth_vol_rates)
        new_areas = dict(self._current_growth_area_rates)
        for cid, entry in growth_rates.items():
            if cid not in self._growth_cells_by_id:
                raise ConfigError(
                    f"live_session_invalid_control: growth_rates names undeclared growing cell {cid!r}"
                )
            cell_decl = self._growth_cells_by_id[cid]
            if isinstance(entry, Mapping):
                unknown = set(entry) - {"volume_rate_pL_per_s", "area_rate_m2_per_s"}
                if unknown or not entry:
                    raise ConfigError(
                        f"live_session_invalid_control: growth_rates[{cid!r}] keys must be a "
                        f"non-empty subset of ('volume_rate_pL_per_s', 'area_rate_m2_per_s'); "
                        f"unknown={sorted(unknown)}"
                    )
                if "volume_rate_pL_per_s" in entry:
                    vr = _finite_real(
                        entry["volume_rate_pL_per_s"], f"growth_rates[{cid!r}].volume_rate_pL_per_s"
                    )
                    if vr < 0.0:
                        raise ConfigError(
                            f"live_session_invalid_control: negative volume_rate_pL_per_s ({vr}) "
                            f"for cell {cid!r} is refused"
                        )
                    new_vols[cid] = _norm_zero(vr)
                if "area_rate_m2_per_s" in entry:
                    ar = _finite_real(
                        entry["area_rate_m2_per_s"], f"growth_rates[{cid!r}].area_rate_m2_per_s"
                    )
                    if ar < 0.0:
                        raise ConfigError(
                            f"live_session_invalid_control: negative area_rate_m2_per_s ({ar}) "
                            f"for cell {cid!r} is refused"
                        )
                    if ar > 0.0 and cell_decl.area_coupling != growth_op_mod.AREA_COUPLING_EXPLICIT:
                        raise ConfigError(
                            f"live_session_invalid_control: cell {cid!r} cannot set positive "
                            f"area_rate_m2_per_s with area_coupling={cell_decl.area_coupling!r}"
                        )
                    if ar > 0.0 and not cell_decl.patches:
                        raise ConfigError(
                            f"live_session_invalid_control: cell {cid!r} has no patches for "
                            "positive area_rate_m2_per_s"
                        )
                    new_areas[cid] = _norm_zero(ar)
            else:
                vr = _finite_real(entry, f"growth_rates[{cid!r}]")
                if vr < 0.0:
                    raise ConfigError(
                        f"live_session_invalid_control: negative volume_rate_pL_per_s ({vr}) "
                        f"for cell {cid!r} is refused"
                    )
                new_vols[cid] = _norm_zero(vr)

        is_change = (
            new_vols != self._current_growth_vol_rates
            or new_areas != self._current_growth_area_rates
        )
        snap = LiveGrowthRateSnapshot(
            time=self.time,
            step_index=self.step_index,
            volume_rates_pL_per_s=MappingProxyType(dict(new_vols)),
            area_rates_m2_per_s=MappingProxyType(dict(new_areas)),
            is_rate_change=is_change,
        )
        new_ov = self._assemble_growth_overlay(new_vols, new_areas)
        return new_vols, new_areas, snap, new_ov

    def _max_grid_step_between(self, t_start: float, t_stop: float) -> float:
        """Exact maximum integration step on the zero-anchored lattice over `[t_start, t_stop]`
        in O(len(base_clock)) time without allocating a horizon array."""
        if t_stop <= t_start:
            return 0.0
        dt = float(self._base_spec.execution.dt)
        nominal = int(self._base_grid.last_nominal) + 1
        b_lo = bisect_right(self._base_clock, t_start)
        b_hi = bisect_left(self._base_clock, t_stop)
        boundaries = [float(t_start)]
        if b_lo < b_hi:
            boundaries.extend(float(self._base_clock[i]) for i in range(b_lo, b_hi))
        boundaries.append(float(t_stop))
        best = 0.0
        for a, b in zip(boundaries, boundaries[1:], strict=False):
            if b <= a:
                continue
            lo_a, hi_a = 0, nominal
            while lo_a < hi_a:
                mid = (lo_a + hi_a) // 2
                if mid * dt <= a:
                    lo_a = mid + 1
                else:
                    hi_a = mid
            lo_b, hi_b = 0, nominal
            while lo_b < hi_b:
                mid = (lo_b + hi_b) // 2
                if mid * dt < b:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            k_first = lo_a
            k_last = lo_b - 1
            if k_first <= k_last:
                lead = float(k_first * dt - a)
                trail = float(b - k_last * dt)
                mid_step = (
                    max(dt, float(k_last * dt - (k_last - 1) * dt)) if k_last > k_first else 0.0
                )
                best = max(best, lead, trail, mid_step)
            else:
                best = max(best, float(b - a))
        return best

    def _candidate_growth_history(
        self, snap: LiveGrowthRateSnapshot
    ) -> list[LiveGrowthRateSnapshot]:
        cand = list(self._growth_history)
        if cand and clock_instants.same_instant(cand[-1].time, snap.time):
            cand[-1] = snap
        else:
            cand.append(snap)
        return cand

    def _growth_schedules_from_history(
        self,
        history: Sequence[LiveGrowthRateSnapshot],
        *,
        stop_time: float | None = None,
    ) -> tuple[growth_op_mod.CellGrowthSchedule, ...]:
        assert self._growth_decl is not None
        schedules: list[growth_op_mod.CellGrowthSchedule] = []
        for cell_decl in self._growth_decl.cells:
            cid = cell_decl.cell_id
            changes: list[growth_op_mod.GrowthRateChange] = []
            for snap in history:
                t_val = float(snap.time)
                if (
                    stop_time is not None
                    and t_val > stop_time
                    and not clock_instants.same_instant(t_val, stop_time)
                ):
                    break
                vr = float(snap.volume_rates_pL_per_s[cid])
                ar = float(snap.area_rates_m2_per_s[cid])
                if (
                    not changes
                    or vr != changes[-1].volume_rate_pL_per_s
                    or ar != changes[-1].area_rate_m2_per_s
                ):
                    changes.append(
                        growth_op_mod.GrowthRateChange(
                            time=t_val,
                            volume_rate_pL_per_s=vr,
                            area_rate_m2_per_s=ar,
                            explicit_area_rate=(
                                cell_decl.area_coupling == growth_op_mod.AREA_COUPLING_EXPLICIT
                                and ar != 0.0
                            ),
                        )
                    )
            if (
                stop_time is not None
                and stop_time < self.end_time
                and not clock_instants.same_instant(stop_time, self.end_time)
                and (
                    changes[-1].volume_rate_pL_per_s != 0.0
                    or changes[-1].area_rate_m2_per_s != 0.0
                )
            ):
                if clock_instants.same_instant(changes[-1].time, stop_time):
                    changes[-1] = growth_op_mod.GrowthRateChange(
                        time=float(stop_time),
                        volume_rate_pL_per_s=0.0,
                        area_rate_m2_per_s=0.0,
                        explicit_area_rate=False,
                    )
                else:
                    changes.append(
                        growth_op_mod.GrowthRateChange(
                            time=float(stop_time),
                            volume_rate_pL_per_s=0.0,
                            area_rate_m2_per_s=0.0,
                            explicit_area_rate=False,
                        )
                    )
            schedules.append(growth_op_mod.CellGrowthSchedule(cid, tuple(changes)))
        return tuple(schedules)

    def _division_schedule_from_events(
        self,
        events: Sequence[LiveDivisionEvent] | Sequence[msd_op.DivisionEvent],
        *,
        before_time: float | None = None,
    ) -> tuple[msd_op.DivisionEvent, ...]:
        raw: list[msd_op.DivisionEvent] = []
        for ev in events:
            t_ev = float(ev.time)
            if before_time is not None and not (
                t_ev < before_time and not clock_instants.same_instant(t_ev, before_time)
            ):
                continue
            if isinstance(ev, msd_op.DivisionEvent):
                raw.append(ev)
            else:
                raw.append(
                    msd_op.DivisionEvent(
                        time=t_ev,
                        mother=ev.mother_cell_id,
                        daughter=ev.daughter_cell_id,
                        volume_fraction=float(ev.volume_fraction),
                        area_fraction=float(ev.area_fraction),
                        rotor_fraction=float(ev.rotor_fraction),
                        explicit_area_fraction=(ev.area_fraction != ev.volume_fraction),
                        explicit_rotor_fraction=(ev.rotor_fraction != ev.area_fraction),
                    )
                )
        return tuple(raw)

    def _validate_growth_step_checks(
        self,
        history: Sequence[LiveGrowthRateSnapshot] | None = None,
        *,
        division_events: Sequence[LiveDivisionEvent] | Sequence[msd_op.DivisionEvent] | None = None,
        steps: np.ndarray | None = None,
        stop_time: float | None = None,
    ) -> Any:
        """Bind and execute the exact model `bind_step_checks` (including area-scaled
        explicit-rate stability bounds from `cell_growth.inner_check_spec` and realized
        `moving_slot_division` events) over the realized schedule before committing a live
        growth/division update or segment."""
        use_growth = history is not None or self._live_growth
        g_hist = self._growth_history if history is None else history
        g_sched = (
            self._growth_schedules_from_history(g_hist, stop_time=stop_time)
            if use_growth and self._growth_decl is not None
            else None
        )
        use_div = division_events is not None or self._live_division
        d_src = self._division_events if division_events is None else division_events
        d_before = self.end_time if stop_time is None else float(stop_time)
        d_sched = (
            self._division_schedule_from_events(d_src, before_time=d_before)
            if use_div and self._division_decl is not None
            else None
        )
        base_exp = self._base_spec.experiment
        new_ops_list = []
        for op_s in base_exp.operators:
            if g_sched is not None and op_s.law == growth_op_mod.LAW_ID:
                new_ops_list.append(composite_spec.OperatorSchedule(op_s.law, g_sched))
            elif d_sched is not None and op_s.law == msd_op.LAW_ID:
                new_ops_list.append(composite_spec.OperatorSchedule(op_s.law, d_sched))
            else:
                new_ops_list.append(op_s)
        check_exp = replace(base_exp, operators=tuple(new_ops_list), observation_times=(0.0,))
        extra_events = (len(g_hist) if g_sched is not None else 0) + (
            len(d_sched) if d_sched is not None else 0
        )
        check_exec = replace(
            self._base_spec.execution,
            max_steps=max(
                int(self._base_spec.execution.max_steps),
                int(self._base_grid.last_nominal) + extra_events + 5,
            ),
        )
        check_spec = replace(self._base_spec, experiment=check_exp, execution=check_exec)
        bound = self._model.bind_step_checks(check_spec)
        if steps is None:
            max_rem = self._max_grid_step_between(self.time, self.end_time)
            max_h = max(self._max_executed_step, max_rem)
            steps_arr = (
                np.asarray([max_h], dtype=np.float64)
                if max_h > 0.0
                else np.empty(0, dtype=np.float64)
            )
        else:
            if self._max_executed_step > 0.0:
                steps_arr = np.concatenate(
                    (
                        np.asarray([self._max_executed_step], dtype=np.float64),
                        np.asarray(steps, dtype=np.float64),
                    )
                )
            else:
                steps_arr = np.asarray(steps, dtype=np.float64)
        try:
            bound(steps_arr)
        except OverflowError as exc:
            raise ConfigError("IMEX step exceeds the explicit-rate stability bound") from exc
        return bound

    def _commit_growth_update(
        self,
        new_vols: dict[str, float],
        new_areas: dict[str, float],
        snap: LiveGrowthRateSnapshot,
        new_overlay: dict[str, np.ndarray],
        step_checks: Any = None,
    ) -> LiveGrowthRateSnapshot:
        self._current_growth_vol_rates = new_vols
        self._current_growth_area_rates = new_areas
        self._growth_overlay = new_overlay
        if self._growth_history and clock_instants.same_instant(
            self._growth_history[-1].time, snap.time
        ):
            self._growth_history[-1] = snap
        else:
            self._growth_history.append(snap)
        if step_checks is not None:
            self._step_checks = step_checks
        return snap

    def set_growth_rates(
        self, growth_rates: Mapping[str, Any]
    ) -> LiveGrowthRateSnapshot:
        """Atomically validate and stage updated cell-growth rates from `self.time` onward."""
        self._require_open()
        self._require_not_incomplete()
        new_vols, new_areas, snap, new_ov = self._prepare_growth_update(growth_rates)
        self._verify_control_domain(self._merge_overlays(growth=new_ov), self.time)
        cand_step_checks = self._validate_growth_step_checks(self._candidate_growth_history(snap))
        return self._commit_growth_update(new_vols, new_areas, snap, new_ov, cand_step_checks)

    def set_propulsion_couplings(
        self, propulsion: Mapping[str, PropulsionCoupling]
    ) -> None:
        """Atomically replace declared hydrodynamic propulsion couplings after full validation."""
        self._require_open()
        self._require_not_incomplete()
        cand = self._validate_propulsion_map(
            propulsion, self._current_resistance, self._current_drag
        )
        self._propulsion = cand
        self._record_boundary_snapshot_at_current_time(propulsion_updated=True)

    def set_controls(
        self,
        *,
        directions: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_resistance: Mapping[str, Any] | np.ndarray | Sequence[Sequence[float]] | None = None,
        drag: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        torque: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        locked: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_per: Mapping[str, str] | str | None = None,
        port_positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray | None = None,
        boundary_mode: str | Sequence[str] = "strict",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        propulsion: Mapping[str, PropulsionCoupling] | None = None,
        growth_rates: Mapping[str, Any] | None = None,
    ) -> LiveControlUpdateResult:
        """Atomically validate and stage combined rotor controls, continuum port positions,
        cell-growth rates, and/or propulsion couplings from `self.time` onward.

        Strong exception guarantee: validates all rotor controls, port positions, growth rates,
        `GrandResistanceCoupling` Schur-complement consistency against candidate
        `(coupling_resistance, drag)`, and combined `control_domain` / `control_valid` checks
        BEFORE mutating any attribute on `self`.
        """
        self._require_open()
        self._require_not_incomplete()
        if coupling_per is not None and coupling_resistance is None:
            raise ConfigError(
                "live_session_invalid_control: coupling_per may only be supplied alongside "
                "coupling_resistance"
            )
        has_rotor = any(
            x is not None for x in (directions, coupling_resistance, drag, torque, locked)
        )
        has_ports = port_positions is not None
        has_propulsion = propulsion is not None
        has_growth = growth_rates is not None
        if not (has_rotor or has_ports or has_propulsion or has_growth):
            raise ConfigError(
                "live_session_empty_control_update: supply at least one of directions, "
                "coupling_resistance, drag, torque, locked, port_positions, propulsion, or "
                "growth_rates"
            )

        if has_rotor:
            new_dirs, new_res, new_drag, new_torque, new_locked, new_rotor_ov = (
                self._prepare_rotor_update(
                    directions=directions,
                    coupling_resistance=coupling_resistance,
                    drag=drag,
                    torque=torque,
                    locked=locked,
                    coupling_per=coupling_per,
                )
            )
        else:
            new_dirs = self._current_directions
            new_res = self._current_resistance
            new_drag = self._current_drag
            new_torque = self._current_torque
            new_locked = self._current_locked
            new_rotor_ov = self._rotor_overlay

        if has_ports:
            assert port_positions is not None
            new_pos_dict, port_snap, new_port_ov, new_wraps, new_refs = self._prepare_port_update(
                port_positions, boundary_mode=boundary_mode, wall_margin_m=wall_margin_m
            )
        else:
            new_pos_dict = self._current_port_pos
            port_snap = None
            new_port_ov = self._port_overlay
            new_wraps = self._cumulative_wraps
            new_refs = self._cumulative_reflections

        if has_growth:
            assert growth_rates is not None
            new_g_vols, new_g_areas, growth_snap, new_growth_ov = self._prepare_growth_update(
                growth_rates
            )
        else:
            new_g_vols = self._current_growth_vol_rates
            new_g_areas = self._current_growth_area_rates
            growth_snap = None
            new_growth_ov = self._growth_overlay

        if has_propulsion:
            cand_propulsion = self._validate_propulsion_map(propulsion, new_res, new_drag)
        else:
            if self._propulsion:
                self._validate_propulsion_against_loads(self._propulsion, new_res, new_drag)
            cand_propulsion = self._propulsion

        self._verify_control_domain(
            self._merge_overlays(rotor=new_rotor_ov, port=new_port_ov, growth=new_growth_ov),
            self.time,
        )
        cand_growth_step_checks = (
            self._validate_growth_step_checks(self._candidate_growth_history(growth_snap))
            if has_growth and growth_snap is not None
            else None
        )

        # Atomic commit.
        rotor_snap = (
            self._commit_rotor_update(
                new_dirs,
                new_res,
                new_drag,
                new_torque,
                new_locked,
                new_rotor_ov,
                refresh_boundary=False,
            )
            if has_rotor
            else None
        )
        committed_port_snap = (
            self._commit_port_update(
                new_pos_dict,
                port_snap,
                new_port_ov,
                new_wraps,
                new_refs,
                refresh_boundary=False,
            )
            if has_ports and port_snap is not None
            else None
        )
        committed_growth_snap = (
            self._commit_growth_update(
                new_g_vols, new_g_areas, growth_snap, new_growth_ov, cand_growth_step_checks
            )
            if has_growth and growth_snap is not None
            else None
        )
        if has_propulsion:
            self._propulsion = cand_propulsion
        if has_rotor or has_propulsion or has_ports:
            self._record_boundary_snapshot_at_current_time(
                propulsion_updated=has_propulsion,
                rotor_updated=has_rotor,
                port_updated=has_ports,
            )
        return LiveControlUpdateResult(
            rotors=rotor_snap, ports=committed_port_snap, growth=committed_growth_snap
        )

    # ------------------------------------------------------------------ FR-65/FR-73 Phase B2 online division

    def _expand_cell_rotor_scalar_or_map(
        self,
        cell_id: str,
        value: Any,
        *,
        param_name: str,
        uncoupled_only: bool = False,
    ) -> dict[str, Any]:
        """Parse a per-cell rotor control value given either as a mapping {rotor_id: val} or as a
        scalar (when `cell_id` owns exactly one qualifying rotor)."""
        cell_rotors = self._cell_to_rotor_ids.get(cell_id, ())
        if uncoupled_only:
            qualifying = tuple(rid for rid in cell_rotors if rid not in self._coupled_ids)
        else:
            qualifying = cell_rotors
        if isinstance(value, Mapping):
            if not value:
                raise ConfigError(
                    f"live_session_invalid_division: {param_name} mapping cannot be empty"
                )
            out: dict[str, Any] = {}
            for rid, v in value.items():
                if rid not in cell_rotors:
                    raise ConfigError(
                        f"live_session_invalid_division: {param_name} references rotor {rid!r} "
                        f"which does not belong to cell {cell_id!r} (owns {cell_rotors!r})"
                    )
                out[rid] = v
            return out
        if len(qualifying) != 1:
            raise ConfigError(
                f"live_session_invalid_division: scalar {param_name} requires cell {cell_id!r} "
                f"to own exactly 1 qualifying rotor (found {qualifying!r}); pass a mapping"
            )
        return {qualifying[0]: value}

    def _expand_cell_resistance_arg(
        self, cell_id: str, value: Any, *, param_name: str
    ) -> dict[str, Any]:
        cid = self._cell_to_coupling_id.get(cell_id)
        if isinstance(value, Mapping):
            if not value:
                raise ConfigError(
                    f"live_session_invalid_division: {param_name} mapping cannot be empty"
                )
            out: dict[str, Any] = {}
            for k, mat in value.items():
                if cid is None or k != cid:
                    raise ConfigError(
                        f"live_session_invalid_division: {param_name} references coupling {k!r} "
                        f"which does not belong to cell {cell_id!r} (owns {cid!r})"
                    )
                out[k] = mat
            return out
        if cid is None:
            raise ConfigError(
                f"live_session_invalid_division: cell {cell_id!r} owns no coupled rotor group "
                f"for {param_name}"
            )
        return {cid: value}

    def _derive_loads_from_grand_resistance(
        self,
        cell_id: str,
        coupling: GrandResistanceCoupling,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Derive matching engine `coupling_resistance` / `drag` control entries from a cell's
        `GrandResistanceCoupling` Schur complement."""
        r_eff = coupling.effective_shaft_resistance_pN_nm_s_per_rad()
        c_id = self._cell_to_coupling_id.get(cell_id)
        if c_id is not None:
            c_decl = self._couplings_by_id[c_id]
            if frozenset(coupling.rotor_ids) == frozenset(c_decl.rotors):
                inv_perm = [coupling.rotor_ids.index(rid) for rid in c_decl.rotors]
                r_ordered = r_eff[np.ix_(inv_perm, inv_perm)]
                if c_decl.resistance_per == "Hz":
                    r_ordered = r_ordered * (2.0 * math.pi)
                return {c_id: r_ordered}, {}
        if len(coupling.rotor_ids) == 1 and coupling.rotor_ids[0] not in self._coupled_ids:
            rid = coupling.rotor_ids[0]
            r_obj = self._rotors_by_id[rid]
            val = float(r_eff[0, 0])
            if r_obj.drag_per == "Hz":
                val = val * (2.0 * math.pi)
            return {}, {rid: val}
        return {}, {}

    def _find_body_id_for_cell(self, cell_id: str) -> str | None:
        cell_rotors = frozenset(self._cell_to_rotor_ids.get(cell_id, ()))
        if not cell_rotors:
            return None
        for bid, cpl in self._propulsion.items():
            if frozenset(cpl.rotor_ids) <= cell_rotors:
                return bid
        return None

    def _find_division_work_row_key(self, t_val: float) -> float | None:
        t_f = float(t_val)
        if t_f in self._division_work_rows:
            return t_f
        for k in self._division_work_rows:
            if clock_instants.same_instant(k, t_f):
                return k
        return None

    def _find_boundary_snapshot_key(self, t_val: float) -> float | None:
        t_f = float(t_val)
        if t_f in self._boundary_snapshots:
            return t_f
        times = self._boundary_times
        if not times:
            return None
        pos = bisect_left(times, t_f)
        for cand_idx in (pos - 1, pos):
            if 0 <= cand_idx < len(times):
                cand = times[cand_idx]
                if clock_instants.same_instant(cand, t_f):
                    return cand
        return None

    def _find_boundary_snapshot(self, t_val: float) -> _BoundarySnapshot | None:
        key = self._find_boundary_snapshot_key(t_val)
        return self._boundary_snapshots[key] if key is not None else None

    def _store_boundary_snapshot(self, t_key: float, snap: _BoundarySnapshot) -> None:
        if t_key not in self._boundary_snapshots:
            times = self._boundary_times
            if not times or t_key > times[-1]:
                times.append(t_key)
            else:
                times.insert(bisect_left(times, t_key), t_key)
        self._boundary_snapshots[t_key] = snap

    def _record_boundary_snapshot_at_current_time(
        self,
        *,
        added_placement: _DivisionPlacement | None = None,
        preview_state: Any | None = None,
        propulsion_updated: bool = False,
        rotor_updated: bool = False,
        port_updated: bool = False,
    ) -> None:
        """Sparsely persist or refresh the immutable boundary snapshot at `self.time` ONLY when
        a division, propulsion coupling change, or port relocation occurs at `step_index > 0`
        (or when rotor controls change at an already-mutated boundary)."""
        if self.step_index == 0 and added_placement is None:
            return
        t_now = float(self.time)
        existing_key = self._find_boundary_snapshot_key(t_now)
        prev = self._boundary_snapshots[existing_key] if existing_key is not None else None

        has_new_mutation = (
            added_placement is not None or propulsion_updated or port_updated
        )
        if not has_new_mutation:
            # Rotor-only update: refresh ONLY when this boundary already carries a division or
            # an explicit post-boundary propulsion override.
            if not rotor_updated or prev is None:
                return
            if not prev.placements and prev.end_propulsion is None:
                return

        t_key = existing_key if existing_key is not None else t_now
        if added_placement is not None:
            placements = (
                (*prev.placements, added_placement)
                if prev is not None
                else (added_placement,)
            )
        else:
            placements = prev.placements if prev is not None else ()

        need_end_prop = (
            added_placement is not None
            or propulsion_updated
            or (
                rotor_updated
                and prev is not None
                and (bool(prev.placements) or prev.end_propulsion is not None)
            )
        )
        if need_end_prop:
            if self._propulsion:
                if preview_state is not None:
                    eval_state = preview_state
                elif self._has_moving_slot_division and self._pending_division_events(t_now):
                    eval_state = self._preview_state_with_pending_divisions()
                else:
                    eval_state = self._checkpoint.state
                omega_now = self._instantaneous_omega(eval_state, t_now)
                end_prop: Mapping[str, BodyPropulsionState] | None = (
                    self._build_propulsion_states(
                        omega_now, orientations=None, state=eval_state
                    )
                )
            else:
                end_prop = MappingProxyType({})
        else:
            end_prop = prev.end_propulsion if prev is not None else None

        self._store_boundary_snapshot(
            t_key,
            _BoundarySnapshot(
                time=t_key,
                step_index=int(self.step_index),
                placements=placements,
                propulsion=self._propulsion,
                end_propulsion=end_prop,
                port_positions=self.current_port_positions,
            ),
        )

    def _check_rod_division_minimum_volume(
        self,
        preview_state: Any,
        mother_cell_id: str,
        daughter_cell_id: str,
        volume_fraction: float,
    ) -> None:
        """Fail closed if a `rod_constant_radius` post-split mother or daughter volume falls
        strictly below its fixed-radius sphere minimum V_min = (4/3) * pi * R^3."""
        if not self._has_cell_growth:
            return
        p = self._host_layout
        m_idx = self._cell_index_by_id[mother_cell_id]
        d_idx = self._cell_index_by_id[daughter_cell_id]
        rod_code = growth_op_mod.AREA_COUPLING_CODES[growth_op_mod.AREA_COUPLING_ROD]
        m_is_rod = bool(p.growth_cell[m_idx]) and int(p.growth_area_coupling[m_idx]) == rod_code
        d_is_rod = bool(p.growth_cell[d_idx]) and int(p.growth_area_coupling[d_idx]) == rod_code
        if not (m_is_rod or d_is_rod):
            return

        v_m_pre_pL = float(p.volume[m_idx]) + (
            float(np.asarray(preview_state.growth_volume_increment_pL)[m_idx])
            if hasattr(preview_state, "growth_volume_increment_pL")
            else 0.0
        )
        v_m_post_pL = float(volume_fraction) * v_m_pre_pL
        v_d_post_pL = v_m_pre_pL - v_m_post_pL
        for role, cid, idx, is_rod, v_post_pL in (
            ("mother", mother_cell_id, m_idx, m_is_rod, v_m_post_pL),
            ("daughter", daughter_cell_id, d_idx, d_is_rod, v_d_post_pL),
        ):
            if not is_rod:
                continue
            r_m = float(p.growth_radius_m[idx])
            v_post_m3 = 1e-15 * float(v_post_pL)
            v_sphere_m3 = (4.0 / 3.0) * math.pi * (r_m**3)
            if v_post_m3 < v_sphere_m3 * (1.0 - _ROD_VOLUME_REL_TOL):
                raise ConfigError(
                    f"live_session_rod_below_sphere_minimum: post-split {role} cell {cid!r} "
                    f"volume {v_post_pL:.12g} pL is strictly below the fixed-radius rod sphere "
                    f"minimum (4/3)*pi*R^3 = {v_sphere_m3 * 1e15:.12g} pL (R={r_m!r} m)"
                )

    def _cell_metrics_from_state(
        self, host_state: Any, cell_id: str
    ) -> tuple[float, float, float]:
        """Return (volume_pL, total_area_m2, length_m) for `cell_id` from a host state."""
        idx = self._cell_index_by_id[cell_id]
        p = self._host_layout
        vol_pL = float(p.volume[idx]) + (
            float(np.asarray(host_state.growth_volume_increment_pL)[idx])
            if hasattr(host_state, "growth_volume_increment_pL")
            else 0.0
        )
        area_m2 = 0.0
        has_a_inc = hasattr(host_state, "membrane_area_increment_m2")
        a_inc = np.asarray(host_state.membrane_area_increment_m2) if has_a_inc else None
        for pi in self._cell_to_patch_indices.get(cell_id, ()):
            area_m2 += float(p.membrane_area[pi]) + (float(a_inc[pi]) if a_inc is not None else 0.0)
        if self._has_cell_growth:
            length_m = float(growth_op_mod.cell_lengths_m(host_state, p, xp=np)[idx])
        else:
            length_m = 0.0
        return vol_pL, area_m2, length_m

    def _capture_mutable_state(self) -> dict[str, Any]:
        """Lightweight snapshot of all mutable session staging & checkpoint state for atomic
        rollback across multi-cell division triggers and auto-triggered advance segments."""
        return {
            "checkpoint": self._checkpoint,
            "max_executed_step": self._max_executed_step,
            "diagnostics": dict(self._diagnostics),
            "row_checks_report": (
                copy.deepcopy(self._row_checks_report)
                if self._row_checks_report is not None
                else None
            ),
            "snapped_events": list(self._snapped_events),
            "control_history": list(self._control_history),
            "current_directions": dict(self._current_directions),
            "current_resistance": dict(self._current_resistance),
            "current_drag": dict(self._current_drag),
            "current_torque": dict(self._current_torque),
            "current_locked": dict(self._current_locked),
            "rotor_overlay": self._rotor_overlay,
            "port_history": list(self._port_history),
            "live_port_updates": list(self._live_port_updates),
            "current_port_pos": dict(self._current_port_pos),
            "port_overlay": self._port_overlay,
            "cumulative_wraps": dict(self._cumulative_wraps),
            "cumulative_reflections": dict(self._cumulative_reflections),
            "growth_history": list(self._growth_history),
            "current_growth_vol_rates": dict(self._current_growth_vol_rates),
            "current_growth_area_rates": dict(self._current_growth_area_rates),
            "growth_overlay": self._growth_overlay,
            "step_checks": self._step_checks,
            "division_events": list(self._division_events),
            "division_placements_by_daughter": dict(self._division_placements_by_daughter),
            "boundary_snapshots": dict(self._boundary_snapshots),
            "boundary_times": list(self._boundary_times),
            "division_overlay": self._division_overlay,
            "division_work_rows": dict(self._division_work_rows),
            "propulsion": self._propulsion,
            "incomplete_reason": self._incomplete_reason,
            "incomplete_detail": (
                dict(self._incomplete_detail) if self._incomplete_detail is not None else None
            ),
        }

    def _restore_mutable_state(self, snap: Mapping[str, Any]) -> None:
        self._checkpoint = snap["checkpoint"]
        self._max_executed_step = snap["max_executed_step"]
        self._diagnostics = snap["diagnostics"]
        self._row_checks_report = snap["row_checks_report"]
        self._snapped_events = snap["snapped_events"]
        self._control_history = snap["control_history"]
        self._current_directions = snap["current_directions"]
        self._current_resistance = snap["current_resistance"]
        self._current_drag = snap["current_drag"]
        self._current_torque = snap["current_torque"]
        self._current_locked = snap["current_locked"]
        self._rotor_overlay = snap["rotor_overlay"]
        self._port_history = snap["port_history"]
        self._live_port_updates = snap["live_port_updates"]
        self._current_port_pos = snap["current_port_pos"]
        self._port_overlay = snap["port_overlay"]
        self._cumulative_wraps = snap["cumulative_wraps"]
        self._cumulative_reflections = snap["cumulative_reflections"]
        self._growth_history = snap["growth_history"]
        self._current_growth_vol_rates = snap["current_growth_vol_rates"]
        self._current_growth_area_rates = snap["current_growth_area_rates"]
        self._growth_overlay = snap["growth_overlay"]
        self._step_checks = snap["step_checks"]
        self._division_events = snap["division_events"]
        self._division_placements_by_daughter = snap["division_placements_by_daughter"]
        self._boundary_snapshots = snap["boundary_snapshots"]
        self._boundary_times = snap["boundary_times"]
        self._division_overlay = snap["division_overlay"]
        self._division_work_rows = snap["division_work_rows"]
        self._propulsion = snap["propulsion"]
        self._incomplete_reason = snap["incomplete_reason"]
        self._incomplete_detail = snap["incomplete_detail"]

    def divide_cell(
        self,
        mother_cell_id: str,
        *,
        volume_fraction: float = 0.5,
        area_fraction: float | None = None,
        rotor_fraction: float | None = None,
        separation_axis: Sequence[float] | np.ndarray | None = None,
        separation_m: float | None = None,
        boundary_mode: str | Sequence[str] = "grid_reflect",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        daughter_propulsion: PropulsionCoupling | None = None,
        daughter_resistance: Any | None = None,
        daughter_drag: float | Mapping[str, float] | None = None,
        daughter_torque: float | Mapping[str, float] | None = None,
        daughter_direction: int | Mapping[str, int] | None = None,
        daughter_locked: int | Mapping[str, int] | None = None,
        mother_propulsion: PropulsionCoupling | None = None,
        mother_resistance: Any | None = None,
        mother_drag: float | Mapping[str, float] | None = None,
        mother_torque: float | Mapping[str, float] | None = None,
        mother_direction: int | Mapping[str, int] | None = None,
        mother_locked: int | Mapping[str, int] | None = None,
        daughter_growth_rates: float | Mapping[str, float] | None = None,
        mother_growth_rates: float | Mapping[str, float] | None = None,
        mother_body_id: str | None = None,
        daughter_body_id: str | None = None,
    ) -> LiveDivisionResult:
        """Atomically validate and schedule an Option-2 division of live `mother_cell_id` into
        `(mother_cell_id, lowest_free_dormant_slot)` at the current exchange boundary.

        Executes via Phase B1's compiled static-shape `moving_slot_division.apply_division_event`
        (`compile_count == 1`, `row_checks_compile_count == 1`), with symmetric daughter port
        displacement preserving center of mass, atomic `GrandResistanceCoupling` + engine load
        updates, host `cells.relations@2` lineage tracking, and fail-closed `slots_exhausted`
        termination when zero dormant slots remain.

        Strong exception guarantee: any validation or physics domain refusal raises `ConfigError`
        without mutating session state, controls, propulsion couplings, or lineage.
        """
        self._require_open()
        self._require_not_incomplete()
        self._require_moving_slot_division()
        assert self._division_decl is not None

        if type(mother_cell_id) is not str or mother_cell_id not in self._cell_index_by_id:
            raise ConfigError(
                f"live_session_invalid_division: unknown mother_cell_id {mother_cell_id!r}"
            )
        m_idx = self._cell_index_by_id[mother_cell_id]
        state_active = self._state_active_cell_mask()
        if not bool(state_active[m_idx]):
            raise ConfigError(
                f"live_session_invalid_division: mother cell {mother_cell_id!r} is not currently "
                "active (dormant or awakened at this same boundary)"
            )
        pending_now = self._pending_division_events()
        if any(ev.mother_cell_id == mother_cell_id for ev in pending_now):
            raise ConfigError(
                f"live_session_invalid_division: mother cell {mother_cell_id!r} already has a "
                f"division staged at t={self.time!r} s"
            )

        step = self.step_index
        if step == 0:
            raise ConfigError(
                "live_session_invalid_division: division is refused at step_index=0 (t=0.0 s); "
                "advance to a positive boundary first"
            )
        if clock_instants.on_grid(self.time, self.dt) is None:
            raise ConfigError(
                f"live_session_off_grid_division: {msd_op.LAW_ID} event times must lie "
                f"{clock_instants.ON_THE_GRID} (current time={self.time!r} s, dt={self.dt!r} s)"
            )
        if self._has_continuum_field and self._exchange_interval_steps is not None:
            k_exch = self._exchange_interval_steps
            f_step = self.field_step_count
            f_elapsed = self.field_substep_elapsed_s
            assert f_step is not None and f_elapsed is not None
            if f_step == 0 or f_elapsed != 0.0 or (f_step % k_exch) != 0:
                raise ConfigError(
                    f"live_session_mid_exchange_division: division is only permitted at continuum "
                    f"exchange boundaries field_step_count % {k_exch} == 0 with "
                    f"field_substep_elapsed_s == 0.0 (current field_step_count={f_step}, "
                    f"field_substep_elapsed_s={f_elapsed!r} s)"
                )

        if self.time >= self.end_time or clock_instants.same_instant(self.time, self.end_time):
            raise ConfigError(
                f"live_session_division_at_end_time: cannot stage a new division at end_time="
                f"{self.end_time!r} s (no remaining integration step)"
            )

        # Check free dormant slot availability before committing anything; zero free slots
        # terminates cleanly with status='incomplete', incomplete_reason='slots_exhausted'
        # while keeping all ledgers strictly closed at the pre-division boundary (§3.3.1).
        eff_active = self._effective_active_cell_mask()
        free_dormant = [
            cid for cid in self._dormant_cell_ids if not bool(eff_active[self._cell_index_by_id[cid]])
        ]
        if not free_dormant:
            if pending_now:
                raise ConfigError(
                    f"live_session_pending_division_slots_exhausted: cannot stage another "
                    f"simultaneous division for {mother_cell_id!r} at t={self.time!r} s when all "
                    "dormant slots are already consumed by pending divisions at this boundary; "
                    "advance first or check session.dormant_cell_ids before staging"
                )
            self._incomplete_reason = "slots_exhausted"
            self._incomplete_detail = {
                "reason": "slots_exhausted",
                "trigger_cell_id": mother_cell_id,
                "step_index": int(step),
                "time": float(self.time),
            }
            return LiveDivisionResult(
                executed=False,
                status="incomplete",
                incomplete_reason="slots_exhausted",
                trigger_cell_id=mother_cell_id,
                time=float(self.time),
                step_index=int(step),
            )

        d_cid = free_dormant[0]
        d_idx = self._cell_index_by_id[d_cid]

        # Validate split fractions.
        f = _finite_real(volume_fraction, "volume_fraction", prefix="live_session_invalid_division")
        if not (0.0 < f < 1.0):
            raise ConfigError(
                f"live_session_invalid_division: volume_fraction={f!r} must lie strictly in (0, 1)"
            )
        a = (
            f
            if area_fraction is None
            else _finite_real(area_fraction, "area_fraction", prefix="live_session_invalid_division")
        )
        if not (0.0 < a < 1.0):
            raise ConfigError(
                f"live_session_invalid_division: area_fraction={a!r} must lie strictly in (0, 1)"
            )
        if a != f and not self._division_decl.mismatch_carriers:
            raise ConfigError(
                f"live_session_invalid_division: asymmetric division (area_fraction={a!r} != "
                f"volume_fraction={f!r}) requires non-empty declaration.mismatch_carriers"
            )
        rf = (
            a
            if rotor_fraction is None
            else _finite_real(
                rotor_fraction, "rotor_fraction", prefix="live_session_invalid_division"
            )
        )
        if not (0.0 <= rf <= 1.0):
            raise ConfigError(
                f"live_session_invalid_division: rotor_fraction={rf!r} must lie in [0, 1]"
            )
        if (
            self._division_decl.rotor_split_mode == msd_op.ROTOR_SPLIT_CONTINUOUS
            or not self._division_decl.allow_nonmotile_daughter
        ) and not (0.0 < rf < 1.0):
            raise ConfigError(
                f"live_session_invalid_division: rotor_fraction={rf!r} must lie strictly in (0, 1) "
                "unless rotor_split_mode='integer' and allow_nonmotile_daughter=True"
            )

        # Pure host pre-flight check through Phase B1's exact apply_division_event kernel.
        preview_before = self._preview_state_with_pending_divisions()
        self._check_rod_division_minimum_volume(preview_before, mother_cell_id, d_cid, f)
        payload = msd_op.DivisionEventPayload(
            mother_idx=int(m_idx),
            daughter_idx=int(d_idx),
            volume_fraction=float(f),
            area_fraction=float(a),
            rotor_fraction=float(rf),
            do_divide=True,
        )
        with np.errstate(all="ignore"):
            preview_after, ok_div = msd_op.apply_division_event(
                preview_before, self._host_layout, payload, xp=np
            )
        if not bool(ok_div):
            raise ConfigError(
                f"live_session_invalid_division: moving_slot_division.apply_division_event refused "
                f"division of {mother_cell_id!r} -> {d_cid!r} (check rotor_split_mode / positive "
                "intracellular & counter-ion domain)"
            )
        ev_work_pJ = float(
            np.asarray(preview_after.division_split_work_pJ)[m_idx]
            - np.asarray(preview_before.division_split_work_pJ)[m_idx]
        )
        preview_rc = self._live_rotor_counts(preview_after)
        cand_active_cells = eff_active.copy()
        cand_active_cells[d_idx] = True

        # Daughter port displacement (§3.3.2): x'_m = x_m - (1 - f) dl e_m, x_d = x_m + f dl e_m.
        has_port_update = False
        new_pos_dict = self._current_port_pos
        port_snap: LivePortPositionSnapshot | None = None
        new_port_ov = self._port_overlay
        new_wraps = self._cumulative_wraps
        new_refs = self._cumulative_reflections
        m_pos_out: tuple[float, float, float] | None = None
        d_pos_out: tuple[float, float, float] | None = None
        placement_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
        placement_sep_m = 0.0

        if self._has_continuum_field and self._live_ports:
            m_pid = self._cell_to_port_id.get(mother_cell_id)
            d_pid = self._cell_to_port_id.get(d_cid)
            if m_pid is not None and d_pid is not None:
                if separation_axis is None:
                    e_m = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    ax_t = _parse_vec3(
                        separation_axis,
                        "separation_axis",
                        prefix="live_session_invalid_division",
                    )
                    ax_arr = np.asarray(ax_t, dtype=np.float64)
                    ax_norm = float(np.linalg.norm(ax_arr))
                    if not math.isfinite(ax_norm) or ax_norm <= 0.0:
                        raise ConfigError(
                            "live_session_invalid_division: separation_axis must be a non-zero 3-vector"
                        )
                    e_m = ax_arr / ax_norm

                if separation_m is not None:
                    dl_m = _finite_real(
                        separation_m, "separation_m", prefix="live_session_invalid_division"
                    )
                    if dl_m < 0.0:
                        raise ConfigError(
                            f"live_session_invalid_division: separation_m={dl_m!r} must be >= 0"
                        )
                elif self._has_cell_growth and mother_cell_id in self._growth_cells_by_id:
                    _, _, len_m = self._cell_metrics_from_state(preview_before, mother_cell_id)
                    dl_m = 0.5 * len_m if len_m > 0.0 else 0.0
                else:
                    dl_m = 0.0

                placement_axis = (float(e_m[0]), float(e_m[1]), float(e_m[2]))
                placement_sep_m = float(dl_m)
                x_m = np.asarray(self._current_port_pos[m_pid], dtype=np.float64)
                x_m_cand = x_m - (1.0 - f) * dl_m * e_m
                x_d_cand = x_m + f * dl_m * e_m
                cand_port_mask = self._active_port_mask_for_cells(cand_active_cells)
                new_pos_dict, port_snap, new_port_ov, new_wraps, new_refs = (
                    self._prepare_port_update(
                        {m_pid: x_m_cand, d_pid: x_d_cand},
                        boundary_mode=boundary_mode,
                        wall_margin_m=wall_margin_m,
                        active_port_mask=cand_port_mask,
                        candidate_state=preview_after,
                    )
                )
                has_port_update = True
                m_pos_out = new_pos_dict[m_pid]
                d_pos_out = new_pos_dict[d_pid]
        else:
            if separation_axis is not None:
                ax_t = _parse_vec3(
                    separation_axis,
                    "separation_axis",
                    prefix="live_session_invalid_division",
                )
                ax_arr = np.asarray(ax_t, dtype=np.float64)
                ax_norm = float(np.linalg.norm(ax_arr))
                if not math.isfinite(ax_norm) or ax_norm <= 0.0:
                    raise ConfigError(
                        "live_session_invalid_division: separation_axis must be a non-zero 3-vector"
                    )
                e_m = ax_arr / ax_norm
                placement_axis = (float(e_m[0]), float(e_m[1]), float(e_m[2]))
            if separation_m is not None:
                dl_m = _finite_real(
                    separation_m, "separation_m", prefix="live_session_invalid_division"
                )
                if dl_m < 0.0:
                    raise ConfigError(
                        f"live_session_invalid_division: separation_m={dl_m!r} must be >= 0"
                    )
                placement_sep_m = float(dl_m)

        if not has_port_update and self._has_continuum_field and self._field_decl is not None:
            cur_snap = self.current_port_positions
            assert cur_snap is not None
            cur_pos_arr = np.asarray(
                [cur_snap.positions_m[pid] for pid in self._port_ids], dtype=np.float64
            )
            p_h = self._host_layout
            shape_xyz = tuple(int(v) for v in self._field_decl.grid.shape)
            n_vox = shape_xyz[0] * shape_xyz[1] * shape_xyz[2]
            k_st = int(self._checkpoint.state.field_anchored_voxels.shape[1])
            box_span = cfe._declaration_box_span_xyz(self._field_decl)
            box_sizes = cfe._port_box_sizes(p_h)
            idx_cur, w_cur = cg.compute_stencils(
                cur_pos_arr,
                p_h.field_low_m,
                p_h.field_spacing_m,
                shape_xyz,
                p_h.field_periodic_xyz,
                p_h.field_port_footprint_kind,
                p_h.field_port_gaussian_sigma_m,
                k_st,
                box_sizes_m=box_sizes,
                box_span_xyz=box_span,
                xp=np,
            )
            cand_port_mask = self._active_port_mask_for_cells(cand_active_cells)
            idx_chk = np.where(cand_port_mask[:, None], idx_cur, 0)
            w_chk = np.where(cand_port_mask[:, None], w_cur, 0.0)
            self._check_dilute_volume_cap(
                idx_chk,
                w_chk,
                n_vox,
                state=preview_after,
                active_port_mask=cand_port_mask,
            )

        # Validate per-cell propulsion arguments and assemble combined rotor controls (§3.3.3).
        m_rotors = frozenset(self._cell_to_rotor_ids.get(mother_cell_id, ()))
        d_rotors = frozenset(self._cell_to_rotor_ids.get(d_cid, ()))

        if mother_propulsion is not None:
            if not isinstance(mother_propulsion, (GrandResistanceCoupling, PropulsionMobilityCoupling)):
                raise ConfigError(
                    "live_session_invalid_propulsion: mother_propulsion must be a "
                    "GrandResistanceCoupling or PropulsionMobilityCoupling"
                )
            if not frozenset(mother_propulsion.rotor_ids) <= m_rotors:
                raise ConfigError(
                    f"live_session_invalid_propulsion: mother_propulsion rotor_ids "
                    f"{mother_propulsion.rotor_ids!r} do not belong to mother cell "
                    f"{mother_cell_id!r} (owns {sorted(m_rotors)!r})"
                )
        if daughter_propulsion is not None:
            if not isinstance(daughter_propulsion, (GrandResistanceCoupling, PropulsionMobilityCoupling)):
                raise ConfigError(
                    "live_session_invalid_propulsion: daughter_propulsion must be a "
                    "GrandResistanceCoupling or PropulsionMobilityCoupling"
                )
            if not frozenset(daughter_propulsion.rotor_ids) <= d_rotors:
                raise ConfigError(
                    f"live_session_invalid_propulsion: daughter_propulsion rotor_ids "
                    f"{daughter_propulsion.rotor_ids!r} do not belong to daughter cell "
                    f"{d_cid!r} (owns {sorted(d_rotors)!r})"
                )

        res_updates: dict[str, Any] = {}
        drag_updates: dict[str, float] = {}
        torque_updates: dict[str, float] = {}
        dir_updates: dict[str, int] = {}
        lock_updates: dict[str, int] = {}

        if mother_resistance is not None:
            res_updates.update(
                self._expand_cell_resistance_arg(
                    mother_cell_id, mother_resistance, param_name="mother_resistance"
                )
            )
        if daughter_resistance is not None:
            res_updates.update(
                self._expand_cell_resistance_arg(
                    d_cid, daughter_resistance, param_name="daughter_resistance"
                )
            )
        if mother_drag is not None:
            drag_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    mother_cell_id, mother_drag, param_name="mother_drag", uncoupled_only=True
                )
            )
        if daughter_drag is not None:
            drag_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    d_cid, daughter_drag, param_name="daughter_drag", uncoupled_only=True
                )
            )

        # Auto-derive engine coupling_resistance / drag from GrandResistanceCoupling when the caller
        # supplies mother_propulsion / daughter_propulsion without explicit resistance/drag overrides.
        if (
            isinstance(mother_propulsion, GrandResistanceCoupling)
            and mother_resistance is None
            and mother_drag is None
        ):
            auto_r, auto_d = self._derive_loads_from_grand_resistance(
                mother_cell_id, mother_propulsion
            )
            if self._live_resistance:
                res_updates.update(auto_r)
            if self._live_drag:
                drag_updates.update(
                    {k: v for k, v in auto_d.items() if k in self._live_drag_ids}
                )
        if (
            isinstance(daughter_propulsion, GrandResistanceCoupling)
            and daughter_resistance is None
            and daughter_drag is None
        ):
            auto_r, auto_d = self._derive_loads_from_grand_resistance(d_cid, daughter_propulsion)
            if self._live_resistance:
                res_updates.update(auto_r)
            if self._live_drag:
                drag_updates.update(
                    {k: v for k, v in auto_d.items() if k in self._live_drag_ids}
                )

        if mother_torque is not None:
            torque_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    mother_cell_id, mother_torque, param_name="mother_torque"
                )
            )
        if daughter_torque is not None:
            torque_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    d_cid, daughter_torque, param_name="daughter_torque"
                )
            )
        if mother_direction is not None:
            dir_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    mother_cell_id, mother_direction, param_name="mother_direction"
                )
            )
        if daughter_direction is not None:
            dir_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    d_cid, daughter_direction, param_name="daughter_direction"
                )
            )
        if mother_locked is not None:
            lock_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    mother_cell_id, mother_locked, param_name="mother_locked"
                )
            )
        if daughter_locked is not None:
            lock_updates.update(
                self._expand_cell_rotor_scalar_or_map(
                    d_cid, daughter_locked, param_name="daughter_locked"
                )
            )

        has_rotor_update = bool(
            res_updates or drag_updates or torque_updates or dir_updates or lock_updates
        )
        if has_rotor_update:
            new_dirs, new_res, new_drag, new_torque, new_locked, new_rotor_ov = (
                self._prepare_rotor_update(
                    directions=dir_updates or None,
                    coupling_resistance=res_updates or None,
                    drag=drag_updates or None,
                    torque=torque_updates or None,
                    locked=lock_updates or None,
                )
            )
        else:
            new_dirs = self._current_directions
            new_res = self._current_resistance
            new_drag = self._current_drag
            new_torque = self._current_torque
            new_locked = self._current_locked
            new_rotor_ov = self._rotor_overlay

        # Build and validate candidate active propulsion map (refusing dormant/nonmotile attachments).
        cand_prop_dict = dict(self._propulsion)
        prop_changed = False
        if mother_propulsion is not None:
            if mother_body_id is not None:
                if type(mother_body_id) is not str or not mother_body_id:
                    raise ConfigError(
                        "live_session_invalid_propulsion: mother_body_id must be a non-empty string"
                    )
                m_bid = mother_body_id
            else:
                m_bid = self._find_body_id_for_cell(mother_cell_id) or mother_cell_id
            cand_prop_dict[m_bid] = mother_propulsion
            prop_changed = True
        if daughter_propulsion is not None:
            if daughter_body_id is not None:
                if type(daughter_body_id) is not str or not daughter_body_id:
                    raise ConfigError(
                        "live_session_invalid_propulsion: daughter_body_id must be a non-empty string"
                    )
                d_bid = daughter_body_id
            else:
                d_bid = d_cid
            if d_bid in cand_prop_dict and not (
                frozenset(cand_prop_dict[d_bid].rotor_ids) <= d_rotors
            ):
                raise ConfigError(
                    f"live_session_invalid_propulsion: daughter_body_id {d_bid!r} collides with "
                    "an existing propulsion body"
                )
            cand_prop_dict[d_bid] = daughter_propulsion
            prop_changed = True

        if cand_prop_dict:
            cand_prop = self._validate_propulsion_map(
                cand_prop_dict,
                new_res,
                new_drag,
                active_cell_mask=cand_active_cells,
                live_rotor_count=preview_rc,
            )
        else:
            cand_prop = self._propulsion

        # Prepare optional growth rate updates for mother and/or daughter.
        growth_updates: dict[str, Any] = {}
        if mother_growth_rates is not None:
            growth_updates[mother_cell_id] = mother_growth_rates
        if daughter_growth_rates is not None:
            growth_updates[d_cid] = daughter_growth_rates
        has_growth_update = bool(growth_updates)
        if has_growth_update:
            new_g_vols, new_g_areas, growth_snap, new_growth_ov = self._prepare_growth_update(
                growth_updates
            )
        else:
            new_g_vols = self._current_growth_vol_rates
            new_g_areas = self._current_growth_area_rates
            growth_snap = None
            new_growth_ov = self._growth_overlay

        # Compute deterministic lineage keys/IDs and candidate division overlay before committing.
        raw_ev = msd_op.DivisionEvent(
            time=float(self.time),
            mother=mother_cell_id,
            daughter=d_cid,
            volume_fraction=float(f),
            area_fraction=float(a),
            rotor_fraction=float(rf),
            explicit_area_fraction=(area_fraction is not None),
            explicit_rotor_fraction=(rotor_fraction is not None),
        )
        cand_raw_events = [
            msd_op.DivisionEvent(
                time=e.time,
                mother=e.mother_cell_id,
                daughter=e.daughter_cell_id,
                volume_fraction=e.volume_fraction,
                area_fraction=e.area_fraction,
                rotor_fraction=e.rotor_fraction,
                explicit_area_fraction=(e.area_fraction != e.volume_fraction),
                explicit_rotor_fraction=(e.rotor_fraction != e.area_fraction),
            )
            for e in self._division_events
        ] + [raw_ev]
        step_indices_map = {
            **{e.daughter_cell_id: int(e.step_index) for e in self._division_events},
            d_cid: int(step),
        }
        rebuilt_events = self._reconstruct_division_events(
            cand_raw_events, step_indices_by_daughter=step_indices_map
        )
        prev_by_daughter = {e.daughter_cell_id: e for e in self._division_events}
        cand_events: list[LiveDivisionEvent] = []
        new_event: LiveDivisionEvent | None = None
        for ev_item in rebuilt_events:
            if ev_item.daughter_cell_id == d_cid:
                filled = replace(
                    ev_item,
                    step_index=int(step),
                    mother_position_m=m_pos_out,
                    daughter_position_m=d_pos_out,
                    split_work_pJ=ev_work_pJ,
                )
                new_event = filled
                cand_events.append(filled)
            else:
                prev_e = prev_by_daughter[ev_item.daughter_cell_id]
                cand_events.append(
                    replace(
                        ev_item,
                        step_index=prev_e.step_index,
                        mother_position_m=prev_e.mother_position_m,
                        daughter_position_m=prev_e.daughter_position_m,
                        split_work_pJ=prev_e.split_work_pJ,
                    )
                )
        assert new_event is not None

        new_div_ov = self._assemble_division_overlay(cand_events)
        self._verify_control_domain(
            self._merge_overlays(
                rotor=new_rotor_ov,
                port=new_port_ov,
                growth=new_growth_ov,
                division=new_div_ov,
            ),
            self.time,
        )
        cand_growth_hist = (
            self._candidate_growth_history(growth_snap)
            if has_growth_update and growth_snap is not None
            else (self._growth_history if self._live_growth else None)
        )
        cand_step_checks = self._validate_growth_step_checks(
            cand_growth_hist,
            division_events=cand_events,
        )

        # Atomic commit: all validations passed.
        t_key = float(self.time)
        existing_work_key = self._find_division_work_row_key(t_key)
        if existing_work_key is not None:
            w_pre = self._division_work_rows[existing_work_key][0]
            t_key = existing_work_key
        else:
            w_pre = np.array(self._checkpoint.state.division_split_work_pJ, dtype=np.float64, copy=True)
        w_post = np.array(preview_after.division_split_work_pJ, dtype=np.float64, copy=True)
        self._division_work_rows[t_key] = (w_pre, w_post)

        self._division_events = cand_events
        self._division_overlay = new_div_ov

        rotor_snap = (
            self._commit_rotor_update(
                new_dirs,
                new_res,
                new_drag,
                new_torque,
                new_locked,
                new_rotor_ov,
                refresh_boundary=False,
            )
            if has_rotor_update
            else None
        )
        committed_port_snap = (
            self._commit_port_update(
                new_pos_dict,
                port_snap,
                new_port_ov,
                new_wraps,
                new_refs,
                refresh_boundary=False,
            )
            if has_port_update and port_snap is not None
            else None
        )
        if has_growth_update and growth_snap is not None:
            committed_growth_snap: LiveGrowthRateSnapshot | None = self._commit_growth_update(
                new_g_vols, new_g_areas, growth_snap, new_growth_ov, cand_step_checks
            )
        else:
            committed_growth_snap = None
            self._step_checks = cand_step_checks
        if prop_changed:
            self._propulsion = cand_prop

        placement = _DivisionPlacement(
            mother_cell_id=mother_cell_id,
            daughter_cell_id=d_cid,
            volume_fraction=float(f),
            separation_axis=placement_axis,
            separation_m=placement_sep_m,
        )
        self._division_placements_by_daughter[d_cid] = placement
        self._record_boundary_snapshot_at_current_time(
            added_placement=placement, preview_state=preview_after
        )
        return LiveDivisionResult(
            executed=True,
            status="active",
            incomplete_reason=None,
            trigger_cell_id=mother_cell_id,
            time=float(self.time),
            step_index=int(step),
            event=new_event,
            rotors=rotor_snap,
            ports=committed_port_snap,
            growth=committed_growth_snap,
            _placement=placement,
        )

    def set_division_thresholds(
        self,
        *,
        volume_pL: float | None = None,
        area_m2: float | None = None,
        length_m: float | None = None,
        volume_fraction: float = 0.5,
        area_fraction: float | None = None,
        rotor_fraction: float | None = None,
        separation_axis: Sequence[float] | np.ndarray | None = None,
        separation_m: float | None = None,
        boundary_mode: str | Sequence[str] = "grid_reflect",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        propulsion_factory: Callable[..., PropulsionCoupling | None] | None = None,
        growth_rate_factory: Callable[..., Any] | None = None,
        auto_trigger: bool = False,
    ) -> DivisionThresholdRule:
        """Configure deterministic size-threshold division triggers evaluated at exchange
        boundaries (calling the same atomic `divide_cell(...)` path)."""
        self._require_open()
        self._require_not_incomplete()
        self._require_moving_slot_division()
        assert self._division_decl is not None

        if volume_pL is None and area_m2 is None and length_m is None:
            raise ConfigError(
                "live_session_invalid_division: supply at least one positive threshold among "
                "volume_pL, area_m2, or length_m"
            )
        v_thr = (
            _positive_real(volume_pL, "volume_pL", prefix="live_session_invalid_division")
            if volume_pL is not None
            else None
        )
        a_thr = (
            _positive_real(area_m2, "area_m2", prefix="live_session_invalid_division")
            if area_m2 is not None
            else None
        )
        l_thr = (
            _positive_real(length_m, "length_m", prefix="live_session_invalid_division")
            if length_m is not None
            else None
        )
        if l_thr is not None and not self._has_cell_growth:
            raise ConfigError(
                f"live_session_invalid_division: length_m threshold requires {growth_op_mod.LAW_ID}"
            )
        f = _finite_real(volume_fraction, "volume_fraction", prefix="live_session_invalid_division")
        if not (0.0 < f < 1.0):
            raise ConfigError(
                f"live_session_invalid_division: volume_fraction={f!r} must lie strictly in (0, 1)"
            )
        a = (
            None
            if area_fraction is None
            else _finite_real(area_fraction, "area_fraction", prefix="live_session_invalid_division")
        )
        if a is not None:
            if not (0.0 < a < 1.0):
                raise ConfigError(
                    f"live_session_invalid_division: area_fraction={a!r} must lie strictly in (0, 1)"
                )
            if a != f and not self._division_decl.mismatch_carriers:
                raise ConfigError(
                    "live_session_invalid_division: asymmetric threshold rule requires "
                    "declaration.mismatch_carriers"
                )
        rf = (
            None
            if rotor_fraction is None
            else _finite_real(
                rotor_fraction, "rotor_fraction", prefix="live_session_invalid_division"
            )
        )
        if rf is not None:
            if not (0.0 <= rf <= 1.0):
                raise ConfigError(
                    f"live_session_invalid_division: rotor_fraction={rf!r} must lie in [0, 1]"
                )
            if (
                self._division_decl.rotor_split_mode == msd_op.ROTOR_SPLIT_CONTINUOUS
                or not self._division_decl.allow_nonmotile_daughter
            ) and not (0.0 < rf < 1.0):
                raise ConfigError(
                    f"live_session_invalid_division: rotor_fraction={rf!r} must lie strictly in (0, 1)"
                )
        if separation_axis is not None:
            ax_t = _parse_vec3(
                separation_axis, "separation_axis", prefix="live_session_invalid_division"
            )
            ax_norm = float(np.linalg.norm(np.asarray(ax_t, dtype=np.float64)))
            if not math.isfinite(ax_norm) or ax_norm <= 0.0:
                raise ConfigError(
                    "live_session_invalid_division: separation_axis must be a non-zero 3-vector"
                )
            sep_ax: tuple[float, float, float] | None = (
                ax_t[0] / ax_norm,
                ax_t[1] / ax_norm,
                ax_t[2] / ax_norm,
            )
        else:
            sep_ax = None
        if separation_m is not None:
            sep_m: float | None = _finite_real(
                separation_m, "separation_m", prefix="live_session_invalid_division"
            )
            if sep_m < 0.0:
                raise ConfigError(
                    f"live_session_invalid_division: separation_m={sep_m!r} must be >= 0"
                )
        else:
            sep_m = None
        if self._has_continuum_field:
            rules_b, margins_b = _resolve_boundary_rules(
                boundary_mode,
                wall_margin_m,
                self._field_low_m,
                self._field_high_m,
                self._field_periodic_xyz,
            )
            b_mode_stored: str | tuple[str, str, str] = (
                boundary_mode if isinstance(boundary_mode, str) else rules_b
            )
        else:
            margins_b = _parse_vec3(
                wall_margin_m, "wall_margin_m", prefix="live_session_invalid_division"
            )
            b_mode_stored = (
                boundary_mode if isinstance(boundary_mode, str) else tuple(boundary_mode)  # type: ignore[arg-type]
            )
        if type(auto_trigger) is not bool:
            raise ConfigError("live_session_invalid_division: auto_trigger must be a bool")

        rule = DivisionThresholdRule(
            volume_pL=v_thr,
            area_m2=a_thr,
            length_m=l_thr,
            volume_fraction=f,
            area_fraction=a,
            rotor_fraction=rf,
            separation_axis=sep_ax,
            separation_m=sep_m,
            boundary_mode=b_mode_stored,
            wall_margin_m=margins_b,
            auto_trigger=auto_trigger,
        )
        self._division_thresholds = rule
        self._division_propulsion_factory = propulsion_factory
        self._division_growth_rate_factory = growth_rate_factory
        return rule

    def clear_division_thresholds(self) -> None:
        """Disable size-threshold division triggers."""
        self._require_open()
        self._division_thresholds = None
        self._division_propulsion_factory = None
        self._division_growth_rate_factory = None

    def triggered_division_cells(self) -> tuple[str, ...]:
        """Return currently active cells meeting the configured `DivisionThresholdRule` in
        deterministic slot order (side-effect-free)."""
        self._require_open()
        rule = self._division_thresholds
        if rule is None or not self._has_moving_slot_division:
            return ()
        host_state = self._model.STATE_TYPE(*(np.asarray(v) for v in self._checkpoint.state))
        state_act = self._state_active_cell_mask(host_state)
        pending_mothers = {ev.mother_cell_id for ev in self._pending_division_events()}
        triggered: list[str] = []
        for idx, cid in enumerate(self._cell_ids):
            if not bool(state_act[idx]) or cid in pending_mothers:
                continue
            v_pL, a_m2, l_m = self._cell_metrics_from_state(host_state, cid)
            hit = False
            if rule.volume_pL is not None and v_pL >= rule.volume_pL:
                hit = True
            if rule.area_m2 is not None and a_m2 >= rule.area_m2:
                hit = True
            if rule.length_m is not None and l_m >= rule.length_m:
                hit = True
            if hit:
                triggered.append(cid)
        return tuple(triggered)

    def evaluate_division_triggers(
        self,
        *,
        propulsion_factory: Callable[..., PropulsionCoupling | None] | None = None,
        growth_rate_factory: Callable[..., Any] | None = None,
        separation_axis_by_cell: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        separation_m_by_cell: Mapping[str, float] | None = None,
    ) -> tuple[LiveDivisionResult, ...]:
        """Evaluate configured `DivisionThresholdRule` at the current exchange boundary and
        divide every triggered live cell atomically through `divide_cell(...)`.

        Stops immediately if slot exhaustion occurs (`status='incomplete'`,
        `incomplete_reason='slots_exhausted'`)."""
        self._require_open()
        self._require_not_incomplete()
        self._require_moving_slot_division()
        rule = self._division_thresholds
        if rule is None:
            return ()
        triggered = self.triggered_division_cells()
        if not triggered:
            return ()

        step = self.step_index
        if step == 0:
            raise ConfigError(
                "live_session_invalid_division: division triggers cannot fire at step_index=0"
            )
        if clock_instants.on_grid(self.time, self.dt) is None:
            raise ConfigError(
                f"live_session_off_grid_division: {msd_op.LAW_ID} division triggers require "
                f"a clock grid boundary {clock_instants.ON_THE_GRID} "
                f"(current time={self.time!r} s, dt={self.dt!r} s)"
            )
        if self._has_continuum_field and self._exchange_interval_steps is not None:
            k_exch = self._exchange_interval_steps
            f_step = self.field_step_count
            f_elapsed = self.field_substep_elapsed_s
            assert f_step is not None and f_elapsed is not None
            if f_step == 0 or f_elapsed != 0.0 or (f_step % k_exch) != 0:
                raise ConfigError(
                    f"live_session_mid_exchange_division: division triggers may only be evaluated "
                    f"at continuum exchange boundaries field_step_count % {k_exch} == 0 with "
                    f"field_substep_elapsed_s == 0.0 (current field_step_count={f_step}, "
                    f"field_substep_elapsed_s={f_elapsed!r} s)"
                )

        if self.time >= self.end_time or clock_instants.same_instant(self.time, self.end_time):
            raise ConfigError(
                f"live_session_division_at_end_time: cannot evaluate division triggers at end_time="
                f"{self.end_time!r} s (no remaining integration step)"
            )

        free_available = self.dormant_cell_ids
        if len(triggered) > len(free_available):
            overflow_cell = triggered[len(free_available)]
            if self._pending_division_events():
                raise ConfigError(
                    f"live_session_pending_division_slots_exhausted: {len(triggered)} cells "
                    f"triggered division at step_index={step} with only {len(free_available)} "
                    "dormant slots remaining while earlier divisions are still pending at this boundary"
                )
            self._incomplete_reason = "slots_exhausted"
            self._incomplete_detail = {
                "reason": "slots_exhausted",
                "trigger_cell_id": overflow_cell,
                "triggered_cell_ids": list(triggered),
                "available_dormant_slots": len(free_available),
                "step_index": int(step),
                "time": float(self.time),
            }
            return (
                LiveDivisionResult(
                    executed=False,
                    status="incomplete",
                    incomplete_reason="slots_exhausted",
                    trigger_cell_id=overflow_cell,
                    time=float(self.time),
                    step_index=int(step),
                ),
            )

        p_factory = (
            self._division_propulsion_factory
            if propulsion_factory is None
            else propulsion_factory
        )
        g_factory = (
            self._division_growth_rate_factory
            if growth_rate_factory is None
            else growth_rate_factory
        )
        state_snap = self._capture_mutable_state()
        results: list[LiveDivisionResult] = []
        try:
            for m_cid in triggered:
                if self._incomplete_reason is not None:
                    break
                free_now = self.dormant_cell_ids
                m_prop = None
                d_prop = None
                m_gr = None
                d_gr = None
                if free_now:
                    d_cid = free_now[0]
                    f_val = rule.volume_fraction
                    pre_st = self._preview_state_with_pending_divisions()
                    self._check_rod_division_minimum_volume(pre_st, m_cid, d_cid, f_val)
                    if p_factory is not None or g_factory is not None:
                        a_val = f_val if rule.area_fraction is None else rule.area_fraction
                        rf_val = a_val if rule.rotor_fraction is None else rule.rotor_fraction
                        m_idx = self._cell_index_by_id[m_cid]
                        d_idx = self._cell_index_by_id[d_cid]
                        pl = msd_op.DivisionEventPayload(
                            mother_idx=int(m_idx),
                            daughter_idx=int(d_idx),
                            volume_fraction=float(f_val),
                            area_fraction=float(a_val),
                            rotor_fraction=float(rf_val),
                            do_divide=True,
                        )
                        post_st, ok_pre = msd_op.apply_division_event(
                            pre_st, self._host_layout, pl, xp=np
                        )
                        if bool(ok_pre):
                            v_m_p, a_m_p, l_m_p = self._cell_metrics_from_state(post_st, m_cid)
                            v_d_p, a_d_p, l_d_p = self._cell_metrics_from_state(post_st, d_cid)
                            if p_factory is not None:
                                m_prop = p_factory(
                                    m_cid,
                                    volume_pL=v_m_p,
                                    area_m2=a_m_p,
                                    length_m=l_m_p,
                                    rotor_ids=self._cell_to_rotor_ids.get(m_cid, ()),
                                    coupling_id=self._cell_to_coupling_id.get(m_cid),
                                    is_daughter=False,
                                )
                                d_prop = p_factory(
                                    d_cid,
                                    volume_pL=v_d_p,
                                    area_m2=a_d_p,
                                    length_m=l_d_p,
                                    rotor_ids=self._cell_to_rotor_ids.get(d_cid, ()),
                                    coupling_id=self._cell_to_coupling_id.get(d_cid),
                                    is_daughter=True,
                                )
                            if g_factory is not None:
                                m_gr = g_factory(
                                    m_cid,
                                    volume_pL=v_m_p,
                                    area_m2=a_m_p,
                                    length_m=l_m_p,
                                    is_daughter=False,
                                )
                                d_gr = g_factory(
                                    d_cid,
                                    volume_pL=v_d_p,
                                    area_m2=a_d_p,
                                    length_m=l_d_p,
                                    is_daughter=True,
                                )

                sep_ax = (
                    separation_axis_by_cell[m_cid]
                    if separation_axis_by_cell is not None and m_cid in separation_axis_by_cell
                    else rule.separation_axis
                )
                sep_m = (
                    separation_m_by_cell[m_cid]
                    if separation_m_by_cell is not None and m_cid in separation_m_by_cell
                    else rule.separation_m
                )
                res = self.divide_cell(
                    m_cid,
                    volume_fraction=rule.volume_fraction,
                    area_fraction=rule.area_fraction,
                    rotor_fraction=rule.rotor_fraction,
                    separation_axis=sep_ax,
                    separation_m=sep_m,
                    boundary_mode=rule.boundary_mode,
                    wall_margin_m=rule.wall_margin_m,
                    mother_propulsion=m_prop,
                    daughter_propulsion=d_prop,
                    mother_growth_rates=m_gr,
                    daughter_growth_rates=d_gr,
                )
                results.append(res)
                if not res.executed:
                    break
        except Exception:
            self._restore_mutable_state(state_snap)
            raise
        return tuple(results)

    # ------------------------------------------------------------------ zero-anchored time grid

    def _segment_times(
        self, t_mark: float
    ) -> tuple[float, np.ndarray, np.ndarray, tuple[tuple[float, float], ...]]:
        """Resolve `t_mark` on the zero-anchored event-split lattice (exact `EventGrid` + D283
        parity). Pure and side-effect-free."""
        t_req = _finite_real(t_mark, "t_mark", prefix="live_session_invalid_time")
        t_cur = self.time
        dt = self.dt
        end = self.end_time
        nominal = self._base_grid.last_nominal + 1  # Indices 0..last_nominal are k*dt; nominal is end.

        if t_req <= t_cur or clock_instants.same_instant(t_req, t_cur):
            raise ConfigError(
                f"live_session_invalid_time: t_mark={t_req!r} s must be strictly greater than "
                f"current session time {t_cur!r} s"
            )
        if t_req > end and not clock_instants.same_instant(t_req, end):
            raise ConfigError(
                f"live_session_invalid_time: t_mark={t_req!r} s exceeds declared horizon "
                f"end_time={end!r} s"
            )

        snaps: list[tuple[float, float]] = []

        def lattice_point(n: int) -> tuple[float, str]:
            if n == nominal:
                return end, "end"
            return n * dt, "coarse"

        if t_req == end or clock_instants.same_instant(t_req, end):
            t_applied = end
            if t_req != end:
                snaps.append((t_req, end))
        else:
            # Exact binary search over integer multiples k * dt matching EventGrid.__init__.
            lo, hi = 0, nominal
            while lo < hi:
                mid = (lo + hi) // 2
                if mid * dt < t_req:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < nominal and lo * dt == t_req:
                t_applied = t_req
            else:
                near = [lattice_point(n) for n in (lo - 1, lo) if 0 <= n <= nominal]
                snapped_point = None
                for point, _ in near:
                    if clock_instants.same_instant(point, t_req):
                        snapped_point = point
                        break
                if snapped_point is not None:
                    t_applied = snapped_point
                    if t_req != snapped_point:
                        snaps.append((t_req, snapped_point))
                else:
                    if len(near) == 2:
                        step_span = near[1][0] - near[0][0]
                        for point, kind in near:
                            if event_grid.near_miss(t_req, point, step_span):
                                raise ConfigError(
                                    f"live_session_near_miss_time: mark {t_req!r} s misses the "
                                    f"{kind} lattice point {point!r} s by {abs(t_req - point)!r} s "
                                    f"(<= {event_grid.NEAR_MISS} of step {step_span!r} s; D283)"
                                )
                    t_applied = t_req

        # Check adjacent non-rotor base breakpoints in self._base_clock.
        base_pos = bisect_left(self._base_clock, t_applied)
        for cand_idx in (base_pos - 1, base_pos):
            if 0 <= cand_idx < len(self._base_clock):
                b = float(self._base_clock[cand_idx])
                if b <= t_cur or b >= end:
                    continue
                if b == t_applied:
                    continue
                if clock_instants.same_instant(b, t_applied):
                    t_applied = b
                    snaps.append((t_req, b))
                    break
                if abs(t_applied - b) <= event_grid.NEAR_MISS * dt:
                    raise ConfigError(
                        f"live_session_near_miss_time: mark {t_req!r} s misses scheduled "
                        f"breakpoint {b!r} s by {abs(t_applied - b)!r} s "
                        f"(<= {event_grid.NEAR_MISS} * dt)"
                    )

        if t_applied <= t_cur or clock_instants.same_instant(t_applied, t_cur):
            raise ConfigError(
                f"live_session_invalid_time: snapped mark {t_applied!r} s is not strictly after "
                f"current time {t_cur!r} s"
            )

        # Guard vanishing sub-step from t_cur (unless [t_cur, end] is the declared tail step).
        is_declared_tail = t_applied == end and t_cur == self._base_grid.last_nominal * dt
        if not is_declared_tail and (t_applied - t_cur) <= event_grid.NEAR_MISS * dt:
            raise ConfigError(
                f"live_session_near_miss_time: mark {t_applied!r} s is only "
                f"{t_applied - t_cur!r} s past current time {t_cur!r} s "
                f"(<= {event_grid.NEAR_MISS} * dt)"
            )

        # Fixed-dt operator guard (before stepping).
        if self._fixed_dt_operators and clock_instants.on_grid(t_applied, dt) is None:
            raise ConfigError(
                f"live_session_off_grid_fixed_dt_operator: off-grid mark {t_applied!r} s is "
                f"refused beside fixed-dt operator(s) {', '.join(self._fixed_dt_operators)} "
                f"(dt={dt!r} s)"
            )

        # Collect nominal points k * dt strictly inside (t_cur, t_applied).
        lo_start, hi_start = 0, nominal
        while lo_start < hi_start:
            mid = (lo_start + hi_start) // 2
            if mid * dt <= t_cur:
                lo_start = mid + 1
            else:
                hi_start = mid

        lo_stop, hi_stop = 0, nominal
        while lo_stop < hi_stop:
            mid = (lo_stop + hi_stop) // 2
            if mid * dt < t_applied:
                lo_stop = mid + 1
            else:
                hi_stop = mid

        # Collect base breakpoints strictly inside (t_cur, t_applied).
        b_lo = bisect_right(self._base_clock, t_cur)
        b_hi = bisect_left(self._base_clock, t_applied)
        if b_lo == b_hi:
            n_nom = max(0, lo_stop - lo_start)
            seg_times = np.empty(n_nom + 2, dtype=np.float64)
            seg_times[0] = float(t_cur)
            if n_nom:
                seg_times[1:-1] = np.arange(lo_start, lo_stop, dtype=np.float64) * dt
            seg_times[-1] = float(t_applied)
        else:
            nominal_pts = [k * dt for k in range(lo_start, lo_stop)]
            base_pts = [float(self._base_clock[i]) for i in range(b_lo, b_hi)]
            pts = sorted({float(t_cur), *nominal_pts, *base_pts, float(t_applied)})
            seg_times = np.asarray(pts, dtype=np.float64)
        seg_steps = np.diff(seg_times)

        if self.step_index + len(seg_steps) > int(self._base_spec.execution.max_steps):
            raise ConfigError(
                f"live_session_max_steps_exceeded: advancing to {t_applied!r} s requires "
                f"{self.step_index + len(seg_steps)} total steps, exceeding "
                f"execution.max_steps={self._base_spec.execution.max_steps}"
            )

        check_steps = (
            np.concatenate(
                (np.asarray([self._max_executed_step], dtype=np.float64), seg_steps)
            )
            if self._max_executed_step > 0.0
            else seg_steps
        )
        if self._live_growth or self._live_division:
            self._validate_growth_step_checks(
                self._growth_history if self._live_growth else None,
                division_events=self._division_events if self._live_division else None,
                steps=seg_steps,
                stop_time=float(t_applied),
            )
        self._step_checks(check_steps)
        return float(t_applied), seg_times, seg_steps, tuple(snaps)

    # ------------------------------------------------------------------ advancement

    def _resolve_requested_observations(
        self, observe: Any, seg_times: np.ndarray, t_cur: float, t_applied: float
    ) -> np.ndarray | None:
        if observe is None:
            return None
        if isinstance(observe, str):
            if observe == "end":
                return np.asarray([t_applied], dtype=np.float64)
            if observe == "all":
                return seg_times.copy()
            if observe == "scheduled":
                obs_all = self._base_spec.experiment.observation_times
                return np.asarray(
                    [float(t) for t in obs_all if t_cur < t <= t_applied], dtype=np.float64
                )
            raise ConfigError(
                f"live_session_invalid_control: observe must be None, 'end', 'scheduled', 'all', "
                f"or a sequence of accepted segment times (got {observe!r})"
            )
        if isinstance(observe, (Sequence, np.ndarray)) and not isinstance(
            observe, (bytes, bytearray)
        ):
            raw_list = observe.tolist() if isinstance(observe, np.ndarray) else list(observe)
            vals = [
                _finite_real(t, "observe time", prefix="live_session_invalid_time") for t in raw_list
            ]
            req = np.asarray(vals, dtype=np.float64)
            if any(not np.any(seg_times == t) for t in req):
                raise ConfigError(
                    "live_session_invalid_time: requested observe times must be exact accepted "
                    "boundaries of the current segment"
                )
            return req
        raise ConfigError(
            f"live_session_invalid_control: observe must be None, 'end', 'scheduled', 'all', "
            f"or a sequence of accepted segment times (got {observe!r})"
        )

    def advance_by(
        self,
        duration: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance the session forward by `duration > 0` seconds under the staged live controls."""
        self._require_open()
        self._require_not_incomplete()
        dur = _positive_real(duration, "duration", prefix="live_session_invalid_time")
        return self.advance_to(self.time + dur, observe=observe)

    def _scheduled_division_split_boundaries(
        self,
        start_time: float,
        t_applied: float,
        full_seg_times: np.ndarray,
    ) -> tuple[float, ...]:
        """Return internal division event boundary times strictly inside `(start_time, t_applied)`
        when two or more distinct division event times fire during `[start_time, t_applied)` so
        each distinct division time executes in its own sub-segment with exact `pre_pJ`/`post_pJ`."""
        if not self._has_moving_slot_division:
            return ()
        if not self._live_division and self._division_schedule:
            src_times = [float(ev.time) for ev in self._division_schedule]
        elif self._live_division and self._division_events:
            src_times = [float(ev.time) for ev in self._division_events]
        else:
            return ()

        firing_times: list[float] = []
        for t_ev in sorted(src_times):
            if (
                (t_ev > start_time or clock_instants.same_instant(t_ev, start_time))
                and t_ev < t_applied
                and not clock_instants.same_instant(t_ev, t_applied)
            ):
                if not any(clock_instants.same_instant(t_ev, prev) for prev in firing_times):
                    firing_times.append(t_ev)
        if len(firing_times) <= 1:
            return ()

        splits: list[float] = []
        for t_ev in firing_times[1:]:
            matched = t_ev
            for grid_t in full_seg_times:
                gf = float(grid_t)
                if clock_instants.same_instant(gf, t_ev):
                    matched = gf
                    break
            splits.append(matched)
        return tuple(splits)

    def _aggregate_propulsion_states(
        self,
        subsegments: Sequence[_PropulsionSubSegment],
        dt_total: float,
    ) -> Mapping[str, BodyPropulsionState] | None:
        """Chronologically aggregate per-sub-interval body-frame propulsion integrals without
        retroactively applying post-division couplings to pre-division shaft travel."""
        body_ids: list[str] = []
        seen: set[str] = set()
        for sub in subsegments:
            for bid in sub.couplings:
                if bid not in seen:
                    seen.add(bid)
                    body_ids.append(bid)
        if not body_ids:
            return None
        if (
            len(subsegments) == 1
            and subsegments[0].end_propulsion is not None
            and subsegments[0].dt == dt_total
        ):
            return subsegments[0].end_propulsion
        out: dict[str, BodyPropulsionState] = {}
        for bid in body_ids:
            disp_acc = np.zeros((3,), dtype=np.float64)
            rot_acc = np.zeros((3,), dtype=np.float64)
            last_state: BodyPropulsionState | None = None
            for sub in subsegments:
                cpl_k = sub.couplings.get(bid)
                if cpl_k is None:
                    continue
                r_indices = [self._rotor_index_by_id[rid] for rid in cpl_k.rotor_ids]
                dtheta_g = np.asarray(sub.delta_rotor_angle_rad[r_indices], dtype=np.float64)
                m_v, m_omega = cpl_k.propulsion_mobility()
                disp_acc = disp_acc + (m_v @ dtheta_g)
                rot_acc = rot_acc + (m_omega @ dtheta_g)
                if sub.end_propulsion is not None and bid in sub.end_propulsion:
                    last_state = sub.end_propulsion[bid]
            assert last_state is not None
            disp_ro = _readonly_copy(disp_acc, dtype=np.float64)
            rot_ro = _readonly_copy(rot_acc, dtype=np.float64)
            if dt_total > 0.0:
                mean_v = _readonly_copy(disp_acc / dt_total, dtype=np.float64)
                mean_w = _readonly_copy(rot_acc / dt_total, dtype=np.float64)
            else:
                mean_v = _readonly_copy(np.zeros((3,), dtype=np.float64), dtype=np.float64)
                mean_w = _readonly_copy(np.zeros((3,), dtype=np.float64), dtype=np.float64)
            out[bid] = replace(
                last_state,
                body_frame_integrated_displacement_m=disp_ro,
                body_frame_integrated_rotation_rad=rot_ro,
                body_frame_mean_linear_velocity_m_per_s=mean_v,
                body_frame_mean_angular_velocity_rad_per_s=mean_w,
            )
        return MappingProxyType(out)

    def _finalize_multi_segment(
        self,
        *,
        start_time: float,
        start_step: int,
        start_ext: LiveExtentsReadout,
        requested_obs: np.ndarray | None,
        obs_is_end: bool,
        all_times: list[np.ndarray],
        collected_obs: list[tuple[list[int], Any]],
        all_divs: list[LiveDivisionResult],
        all_snaps: list[tuple[float, float]],
        merged_diag: dict[str, float],
        merged_timings: dict[str, float],
        merged_rc: dict[str, Any] | None,
        all_prop_subsegments: list[_PropulsionSubSegment],
        last_seg: LiveSegmentResult,
        start_port_positions: LivePortPositionSnapshot | None = None,
        start_active_cell_ids: tuple[str, ...] | None = None,
        record_propulsion_history: bool = True,
    ) -> LiveSegmentResult:
        if requested_obs is None:
            final_obs = None
        elif obs_is_end:
            final_obs = collected_obs[-1][1] if collected_obs else self.observe()
        elif not collected_obs:
            end_state_1 = self._model.STATE_TYPE(
                *(np.asarray(v)[None] for v in self._checkpoint.state)
            )
            final_obs = self._model.observe_history(
                np.asarray([self.time], dtype=np.float64),
                end_state_1,
                self._host_layout,
                np.asarray([], dtype=np.float64),
                self._base_spec,
            )
            for val in vars(final_obs).values():
                val.setflags(write=False)
        elif len(collected_obs) == 1 and collected_obs[0][0] == sorted(collected_obs[0][0]):
            final_obs = collected_obs[0][1]
        else:
            obs_cls = type(collected_obs[0][1])
            field_names = tuple(vars(collected_obs[0][1]).keys())
            cat_indices = [idx for idxs, _ in collected_obs for idx in idxs]
            order = np.argsort(np.asarray(cat_indices, dtype=np.int64), kind="stable")
            is_ordered = bool(np.all(order == np.arange(len(order))))
            cat_fields = []
            for fname in field_names:
                arr = np.concatenate(
                    [getattr(obs_p, fname) for _, obs_p in collected_obs], axis=0
                )
                if not is_ordered:
                    arr = arr[order]
                arr.setflags(write=False)
                cat_fields.append(arr)
            final_obs = obs_cls(*cat_fields)

        cat_times = np.concatenate(all_times) if len(all_times) > 1 else all_times[0]
        cat_times.setflags(write=False)
        end_ext = self._extents_from_state(self._checkpoint.state, self.time)
        delta_cycle = _readonly_copy(end_ext.cycle_extent_fmol - start_ext.cycle_extent_fmol)
        delta_rotor = _readonly_copy(end_ext.rotor_angle_rad - start_ext.rotor_angle_rad)
        delta_rxn = (
            _readonly_copy(end_ext.reaction_extent_fmol - start_ext.reaction_extent_fmol)
            if end_ext.reaction_extent_fmol is not None
            and start_ext.reaction_extent_fmol is not None
            else None
        )
        delta_field = (
            _readonly_copy(
                (end_ext.field_debited_fmol + end_ext.field_interval_uptake_fmol)
                - (start_ext.field_debited_fmol + start_ext.field_interval_uptake_fmol)
            )
            if end_ext.field_debited_fmol is not None
            and end_ext.field_interval_uptake_fmol is not None
            and start_ext.field_debited_fmol is not None
            and start_ext.field_interval_uptake_fmol is not None
            else None
        )
        combined_ext = LiveSegmentExtents(
            start_time=start_time,
            end_time=self.time,
            end=end_ext,
            delta_cycle_extent_fmol=delta_cycle,
            delta_rotor_angle_rad=delta_rotor,
            delta_reaction_extent_fmol=delta_rxn,
            delta_field_uptake_fmol=delta_field,
        )
        sub_tuple: tuple[_PropulsionSubSegment, ...] | None = (
            tuple(all_prop_subsegments)
            if (record_propulsion_history or all_prop_subsegments)
            else None
        )
        combined_prop = (
            self._aggregate_propulsion_states(sub_tuple, self.time - start_time)
            if sub_tuple
            else None
        )
        return replace(
            last_seg,
            start_time=start_time,
            start_step=start_step,
            executed_steps=self.step_index - start_step,
            times=cat_times,
            observations=final_obs,
            diagnostics=merged_diag,
            timings=merged_timings,
            snapped_events=tuple(all_snaps),
            row_checks=merged_rc if merged_rc is not None else last_seg.row_checks,
            extents=combined_ext,
            propulsion=combined_prop,
            divisions=tuple(all_divs),
            _propulsion_subsegments=sub_tuple,
            _start_port_positions=start_port_positions,
            _end_port_positions=self.current_port_positions,
            _start_active_cell_ids=start_active_cell_ids,
        )

    def _advance_to_boundaries(
        self,
        t_mark: float,
        t_applied: float,
        full_seg_times: np.ndarray,
        boundaries: tuple[float, ...],
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance across explicit internal event boundaries (preserving `observe=` semantics,
        per-event division split-work rows, and chronological propulsion integrals)."""
        start_time = self.time
        start_step = self.step_index
        start_port_positions = self.current_port_positions
        start_active_cell_ids = self.active_cell_ids if self._has_moving_slot_division else None
        requested_obs = self._resolve_requested_observations(
            observe, full_seg_times, start_time, t_applied
        )
        obs_is_end = isinstance(observe, str) and observe == "end"
        start_ext = self._extents_from_state(self._checkpoint.state, start_time)
        state_snap = self._capture_mutable_state()

        all_times: list[np.ndarray] = []
        collected_obs: list[tuple[list[int], Any]] = []
        all_snaps: list[tuple[float, float]] = []
        all_prop_subsegments: list[_PropulsionSubSegment] = []
        merged_diag: dict[str, float] = {}
        merged_timings: dict[str, float] = {}
        merged_rc = (
            row_checks.new_report() if self._policy.row_checks == "device" else None
        )
        last_seg: LiveSegmentResult | None = None

        try:
            for t_next in boundaries:
                sub_start = self.time
                if requested_obs is None:
                    seg_obs: Any = None
                    sub_indices: list[int] = []
                elif obs_is_end:
                    seg_obs = "end" if t_next == t_applied else None
                    sub_indices = [0] if seg_obs is not None else []
                else:
                    if not all_times:
                        sub_items = [
                            (i, float(t))
                            for i, t in enumerate(requested_obs)
                            if sub_start <= float(t) <= t_next
                        ]
                    else:
                        sub_items = [
                            (i, float(t))
                            for i, t in enumerate(requested_obs)
                            if sub_start < float(t) <= t_next
                        ]
                    sub_indices = [i for i, _ in sub_items]
                    seg_obs = [t for _, t in sub_items] if sub_items else None
                seg_target = t_mark if t_next == t_applied else t_next
                seg = self._advance_single_segment(seg_target, observe=seg_obs)
                last_seg = seg
                assert seg._propulsion_subsegments is not None
                all_prop_subsegments.extend(seg._propulsion_subsegments)
                if seg.observations is not None:
                    collected_obs.append((sub_indices, seg.observations))
                all_times.append(seg.times if not all_times else seg.times[1:])
                all_snaps.extend(seg.snapped_events)
                windows.merge_diagnostics(merged_diag, seg.diagnostics)
                for tk, tv in seg.timings.items():
                    merged_timings[tk] = merged_timings.get(tk, 0.0) + float(tv)
                if merged_rc is not None and seg.row_checks is not None:
                    merged_rc["windows"] += int(seg.row_checks.get("windows", 0))
                    if seg.row_checks.get("check_temp_bytes") is not None:
                        merged_rc["check_temp_bytes"] = seg.row_checks["check_temp_bytes"]
                    for k_b, v_b in seg.row_checks.get("host_decided", {}).items():
                        merged_rc["host_decided"][k_b] = (
                            merged_rc["host_decided"].get(k_b, 0) + int(v_b)
                        )
                    for k_r, v_r in seg.row_checks.get("max_ratios", {}).items():
                        merged_rc["max_ratios"][k_r] = max(
                            merged_rc["max_ratios"].get(k_r, 0.0), float(v_r)
                        )
        except Exception:
            self._restore_mutable_state(state_snap)
            raise

        assert last_seg is not None
        return self._finalize_multi_segment(
            start_time=start_time,
            start_step=start_step,
            start_ext=start_ext,
            requested_obs=requested_obs,
            obs_is_end=obs_is_end,
            all_times=all_times,
            collected_obs=collected_obs,
            all_divs=[],
            all_snaps=all_snaps,
            merged_diag=merged_diag,
            merged_timings=merged_timings,
            merged_rc=merged_rc,
            all_prop_subsegments=all_prop_subsegments,
            last_seg=last_seg,
            start_port_positions=start_port_positions,
            start_active_cell_ids=start_active_cell_ids,
            record_propulsion_history=True,
        )

    def advance_to(
        self,
        t_mark: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance the session from `self.time` to `t_mark` under the currently staged controls.

        Segment-atomic: if any chunk fails domain or ledger checks, raises `NumericalError`
        without mutating `self.checkpoint`, `self.diagnostics`, or `self.control_history`.
        When size-threshold division triggers are configured with `auto_trigger=True`, advances
        exchange-interval by exchange-interval, triggering divisions cleanly at boundaries and
        stopping immediately if `slots_exhausted` occurs.
        """
        self._require_open()
        self._require_not_incomplete()
        if self._has_moving_slot_division:
            if (
                self._division_thresholds is not None
                and self._division_thresholds.auto_trigger
            ):
                return self._advance_to_auto_division(t_mark, observe=observe)
            has_multi_candidates = (
                (not self._live_division and bool(self._division_schedule) and len(self._division_schedule) > 1)
                or (self._live_division and len(self._division_events) > 1)
            )
            if has_multi_candidates:
                t_applied, full_seg_times, _, _ = self._segment_times(t_mark)
                split_pts = self._scheduled_division_split_boundaries(
                    self.time, t_applied, full_seg_times
                )
                if split_pts:
                    return self._advance_to_boundaries(
                        t_mark,
                        t_applied,
                        full_seg_times,
                        (*split_pts, t_applied),
                        observe=observe,
                    )
        return self._advance_single_segment(t_mark, observe=observe)

    def _advance_to_auto_division(
        self,
        t_mark: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance to `t_mark` in exchange-boundary segments while evaluating `auto_trigger=True`
        size-threshold division triggers at each boundary."""
        t_applied, full_seg_times, _, _ = self._segment_times(t_mark)
        k_exch = self._exchange_interval_steps if self._exchange_interval_steps is not None else 1
        dt = self.dt
        start_time = self.time
        start_step = self.step_index
        start_port_positions = self.current_port_positions
        start_active_cell_ids = self.active_cell_ids if self._has_moving_slot_division else None
        requested_obs = self._resolve_requested_observations(
            observe, full_seg_times, start_time, t_applied
        )
        obs_is_end = isinstance(observe, str) and observe == "end"
        start_ext = self._extents_from_state(self._checkpoint.state, start_time)
        state_snap = self._capture_mutable_state()

        all_times: list[np.ndarray] = []
        collected_obs: list[tuple[list[int], Any]] = []
        all_divs: list[LiveDivisionResult] = []
        all_snaps: list[tuple[float, float]] = []
        all_prop_subsegments: list[_PropulsionSubSegment] = []
        merged_diag: dict[str, float] = {}
        merged_timings: dict[str, float] = {}
        merged_rc = (
            row_checks.new_report() if self._policy.row_checks == "device" else None
        )
        last_seg: LiveSegmentResult | None = None

        try:
            seg_cursor = 1
            while self.time < t_applied and not clock_instants.same_instant(self.time, t_applied):
                if self._incomplete_reason is not None:
                    break
                sub_start = self.time
                if self._exchange_interval_steps is not None:
                    f_step = self.field_step_count
                    assert f_step is not None
                    next_k = ((f_step // k_exch) + 1) * k_exch
                    t_next = min(float(next_k) * dt, t_applied)
                else:
                    while seg_cursor < len(full_seg_times) and (
                        float(full_seg_times[seg_cursor]) <= self.time
                        or clock_instants.same_instant(
                            float(full_seg_times[seg_cursor]), self.time
                        )
                    ):
                        seg_cursor += 1
                    t_next = (
                        float(full_seg_times[seg_cursor])
                        if seg_cursor < len(full_seg_times)
                        else t_applied
                    )
                if clock_instants.same_instant(t_next, t_applied):
                    t_next = t_applied
                if requested_obs is None:
                    seg_obs: Any = None
                    sub_indices: list[int] = []
                elif obs_is_end:
                    seg_obs = "end" if t_next == t_applied else None
                    sub_indices = [0] if seg_obs is not None else []
                else:
                    if not all_times:
                        sub_items = [
                            (i, float(t))
                            for i, t in enumerate(requested_obs)
                            if sub_start <= float(t) <= t_next
                        ]
                    else:
                        sub_items = [
                            (i, float(t))
                            for i, t in enumerate(requested_obs)
                            if sub_start < float(t) <= t_next
                        ]
                    sub_indices = [i for i, _ in sub_items]
                    seg_obs = [t for _, t in sub_items] if sub_items else None
                seg_target = t_mark if t_next == t_applied else t_next
                seg = self._advance_single_segment(seg_target, observe=seg_obs)
                last_seg = seg
                assert seg._propulsion_subsegments is not None
                all_prop_subsegments.extend(seg._propulsion_subsegments)
                if seg.observations is not None:
                    collected_obs.append((sub_indices, seg.observations))
                all_times.append(seg.times if not all_times else seg.times[1:])
                all_snaps.extend(seg.snapped_events)
                windows.merge_diagnostics(merged_diag, seg.diagnostics)
                for tk, tv in seg.timings.items():
                    merged_timings[tk] = merged_timings.get(tk, 0.0) + float(tv)
                if merged_rc is not None and seg.row_checks is not None:
                    merged_rc["windows"] += int(seg.row_checks.get("windows", 0))
                    if seg.row_checks.get("check_temp_bytes") is not None:
                        merged_rc["check_temp_bytes"] = seg.row_checks["check_temp_bytes"]
                    for k_b, v_b in seg.row_checks.get("host_decided", {}).items():
                        merged_rc["host_decided"][k_b] = (
                            merged_rc["host_decided"].get(k_b, 0) + int(v_b)
                        )
                    for k_r, v_r in seg.row_checks.get("max_ratios", {}).items():
                        merged_rc["max_ratios"][k_r] = max(
                            merged_rc["max_ratios"].get(k_r, 0.0), float(v_r)
                        )

                if self._exchange_interval_steps is not None:
                    f_step_now = self.field_step_count
                    at_boundary = self._at_field_exchange_boundary() and (
                        f_step_now is not None and f_step_now > 0
                    )
                else:
                    at_boundary = (
                        clock_instants.on_grid(self.time, dt) is not None and self.step_index > 0
                    )
                if at_boundary:
                    if self.time < self.end_time and not clock_instants.same_instant(
                        self.time, self.end_time
                    ):
                        div_res = self.evaluate_division_triggers()
                        if div_res:
                            all_divs.extend(div_res)
                            step_placements = tuple(
                                r._placement
                                for r in div_res
                                if r.executed and r._placement is not None
                            )
                            if step_placements:
                                all_prop_subsegments[-1] = replace(
                                    all_prop_subsegments[-1],
                                    divisions=(
                                        *all_prop_subsegments[-1].divisions,
                                        *step_placements,
                                    ),
                                )
                            if self._incomplete_reason is not None:
                                break
        except Exception:
            self._restore_mutable_state(state_snap)
            raise

        assert last_seg is not None
        return self._finalize_multi_segment(
            start_time=start_time,
            start_step=start_step,
            start_ext=start_ext,
            requested_obs=requested_obs,
            obs_is_end=obs_is_end,
            all_times=all_times,
            collected_obs=collected_obs,
            all_divs=all_divs,
            all_snaps=all_snaps,
            merged_diag=merged_diag,
            merged_timings=merged_timings,
            merged_rc=merged_rc,
            all_prop_subsegments=all_prop_subsegments,
            last_seg=last_seg,
            start_port_positions=start_port_positions,
            start_active_cell_ids=start_active_cell_ids,
            record_propulsion_history=True,
        )

    def _advance_single_segment(
        self,
        t_mark: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        blas_threads.verify_pinned("LiveMotorSession.advance_to")
        started = perf_counter()

        start_time = self.time
        start_step = self.step_index
        start_active_cells = self.active_cell_ids if self._has_moving_slot_division else None
        pending_at_start = self._pending_division_events(start_time)
        t_applied, seg_times, seg_steps, mark_snaps = self._segment_times(t_mark)
        requested_obs = self._resolve_requested_observations(observe, seg_times, start_time, t_applied)
        requested_set = (
            set(map(float, requested_obs)) if requested_obs is not None and len(requested_obs) else set()
        )
        need_non_end_states = any(t != t_applied for t in requested_set)

        n_steps = len(seg_steps)
        width = self._window_width
        use_jit = bool(self._base_spec.execution.jit)
        use_device_checks = self._policy.row_checks == "device"
        seg_controls_snapshot = self.current_controls
        seg_port_snapshot = self.current_port_positions

        chunk_state = self._checkpoint.state
        start_ext = self._extents_from_state(chunk_state, start_time)
        chunk_step = start_step
        seg_diagnostics: dict[str, float] = {}
        seg_row_checks = row_checks.new_report() if use_device_checks else None
        chunk_outcomes: list[Any] = []
        captured_states: dict[float, Any] = {}
        if start_time in requested_set:
            captured_states[start_time] = self._model.STATE_TYPE(
                *(np.asarray(v).copy() for v in chunk_state)
            )

        prep_seconds = perf_counter() - started
        compile_seconds = 0.0
        execute_seconds = 0.0
        transfer_seconds = 0.0
        device_check_seconds = 0.0
        host_check_seconds = 0.0

        for c_start in range(0, n_steps, width):
            t_p0 = perf_counter()
            c_stop = min(c_start + width, n_steps)
            real_steps = c_stop - c_start
            chunk_times = seg_times[c_start : c_stop + 1]
            chunk_steps = seg_steps[c_start:c_stop]

            if use_jit:
                dev_steps, dev_controls, enabled = self._prepare_chunk_dev_inputs(
                    chunk_times[:-1], chunk_steps, real_steps, width
                )
                prep_seconds += perf_counter() - t_p0

                args = (chunk_state, dev_steps, dev_controls, self._parameters, self._active, enabled)
                if self._compiled_rollout is None:
                    t_c0 = perf_counter()
                    self._compiled_rollout = runner._compiled_window_rollout.lower(
                        *args,
                        getattr(self._model, "rhs", None),
                        getattr(self._model, "domain_valid", None),
                        getattr(self._model, "checked_step", None),
                    ).compile()
                    self._compile_count += 1
                    compile_seconds += perf_counter() - t_c0

                t_e0 = perf_counter()
                final_state, window_history, valid = self._compiled_rollout(*args)
                jax.block_until_ready((final_state, window_history, valid))
                execute_seconds += perf_counter() - t_e0

                valid_host = np.asarray(valid)
                failed = np.flatnonzero(
                    ~(valid_host if real_steps == width else valid_host[:real_steps])
                )
                if len(failed):
                    idx_f = int(failed[0])
                    raise NumericalError(
                        f"{self._base_spec.execution.solver} trial/endpoint domain failure on "
                        f"[{chunk_times[idx_f]}, {chunk_times[idx_f + 1]}]; "
                        "no invalid step accepted or repaired"
                    )

                chunk_accepted = None
                if use_device_checks:
                    assert self._row_checks is not None
                    if self._row_checks.executable is None:
                        t_rc = self._row_checks.compile(chunk_state, window_history, self._parameters)
                        self._row_checks_compile_count += 1
                        compile_seconds += t_rc
                    t_dc0 = perf_counter()
                    pending = self._row_checks.launch(
                        chunk_state, window_history, real_steps, chunk_step, self._parameters
                    )
                    summary, outcome = self._row_checks.outcome(pending)
                    device_check_seconds += perf_counter() - t_dc0
                    chunk_outcomes.append(outcome)
                    assert seg_row_checks is not None
                    row_checks.merge_outcomes(seg_row_checks, outcome)
                    if outcome.decided_by == "host":
                        t_tr0 = perf_counter()
                        arrays = tuple(
                            np.concatenate(
                                (
                                    np.asarray(s)[None, :],
                                    np.asarray(h)
                                    if real_steps == width
                                    else np.asarray(h)[:real_steps],
                                ),
                                axis=0,
                            )
                            for s, h in zip(chunk_state, window_history, strict=True)
                        )
                        chunk_accepted = self._model.STATE_TYPE(*arrays)
                        transfer_seconds += perf_counter() - t_tr0
                        t_hc0 = perf_counter()
                        check_kw = (
                            {"steps": chunk_step + np.arange(real_steps + 1)}
                            if self._takes_steps
                            else {}
                        )
                        if self._takes_layout:
                            check_kw["layout"] = self._host_layout
                        chunk_diag = self._model.check_values(
                            chunk_accepted,
                            self._base_spec,
                            **check_kw,
                        )
                        host_check_seconds += perf_counter() - t_hc0
                    else:
                        chunk_diag = self._row_checks.diagnostics(summary)
                else:
                    t_tr0 = perf_counter()
                    arrays = tuple(
                        np.concatenate(
                            (
                                np.asarray(s)[None, :],
                                np.asarray(h)
                                if real_steps == width
                                else np.asarray(h)[:real_steps],
                            ),
                            axis=0,
                        )
                        for s, h in zip(chunk_state, window_history, strict=True)
                    )
                    chunk_accepted = self._model.STATE_TYPE(*arrays)
                    transfer_seconds += perf_counter() - t_tr0
                    t_hc0 = perf_counter()
                    check_kw = (
                        {"steps": chunk_step + np.arange(real_steps + 1)}
                        if self._takes_steps
                        else {}
                    )
                    if self._takes_layout:
                        check_kw["layout"] = self._host_layout
                    chunk_diag = self._model.check_values(
                        chunk_accepted,
                        self._base_spec,
                        **check_kw,
                    )
                    host_check_seconds += perf_counter() - t_hc0

                if need_non_end_states:
                    wanted_in_chunk = [
                        (j, float(chunk_times[j]))
                        for j in range(1, real_steps + 1)
                        if float(chunk_times[j]) in requested_set
                    ]
                    if wanted_in_chunk:
                        t_tr0 = perf_counter()
                        if chunk_accepted is not None:
                            for j, t_val in wanted_in_chunk:
                                captured_states[t_val] = self._model.STATE_TYPE(
                                    *(v[j].copy() for v in chunk_accepted)
                                )
                        else:
                            host_hist = tuple(
                                np.asarray(h)
                                if real_steps == width
                                else np.asarray(h)[:real_steps]
                                for h in window_history
                            )
                            for j, t_val in wanted_in_chunk:
                                captured_states[t_val] = self._model.STATE_TYPE(
                                    *(v[j - 1].copy() for v in host_hist)
                                )
                        transfer_seconds += perf_counter() - t_tr0
            else:
                # Eager CPU mode (jit=False, host row checks).
                chunk_controls = self._build_controls_batch(chunk_times[:-1])
                dev_steps, dev_controls = jax.device_put((chunk_steps, chunk_controls), self._device)
                prep_seconds += perf_counter() - t_p0
                t_e0 = perf_counter()
                with jax.disable_jit():
                    final_state, history_real, valid = runner._discrete_rollout(
                        chunk_state,
                        dev_steps,
                        dev_controls,
                        self._parameters,
                        self._active,
                        self._model.checked_step,
                    )
                execute_seconds += perf_counter() - t_e0
                failed = np.flatnonzero(~np.asarray(valid))
                if len(failed):
                    idx_f = int(failed[0])
                    raise NumericalError(
                        f"{self._base_spec.execution.solver} domain failure on "
                        f"[{chunk_times[idx_f]}, {chunk_times[idx_f + 1]}]; "
                        "no invalid step accepted"
                    )
                t_tr0 = perf_counter()
                arrays = tuple(
                    np.concatenate((np.asarray(s)[None, :], np.asarray(h)), axis=0)
                    for s, h in zip(chunk_state, history_real, strict=True)
                )
                chunk_accepted = self._model.STATE_TYPE(*arrays)
                transfer_seconds += perf_counter() - t_tr0
                t_hc0 = perf_counter()
                check_kw = (
                    {"steps": chunk_step + np.arange(real_steps + 1)} if self._takes_steps else {}
                )
                if self._takes_layout:
                    check_kw["layout"] = self._host_layout
                chunk_diag = self._model.check_values(
                    chunk_accepted,
                    self._base_spec,
                    **check_kw,
                )
                host_check_seconds += perf_counter() - t_hc0
                if need_non_end_states:
                    for j in range(1, real_steps + 1):
                        t_val = float(chunk_times[j])
                        if t_val in requested_set:
                            captured_states[t_val] = self._model.STATE_TYPE(
                                *(v[j].copy() for v in chunk_accepted)
                            )

            windows.merge_diagnostics(seg_diagnostics, chunk_diag)
            chunk_state = final_state
            chunk_step += real_steps

        # Capture end state if requested for observations.
        analysis_started = perf_counter()
        if requested_obs is not None:
            if len(requested_obs) > 0:
                if t_applied in requested_set and t_applied not in captured_states:
                    captured_states[t_applied] = self._model.STATE_TYPE(
                        *(np.asarray(v).copy() for v in chunk_state)
                    )
                rows_ordered = [captured_states[float(t)] for t in requested_obs]
                obs_history = self._model.STATE_TYPE(
                    *(np.stack(vals, axis=0) for vals in zip(*rows_ordered, strict=True))
                )
                obs_controls = self._build_controls_batch(requested_obs)
                observations = self._model.observe_history(
                    requested_obs,
                    obs_history,
                    self._host_layout,
                    requested_obs,
                    self._base_spec,
                    controls=obs_controls,
                )
            else:
                end_state_1 = self._model.STATE_TYPE(
                    *(np.asarray(v)[None] for v in chunk_state)
                )
                observations = self._model.observe_history(
                    np.asarray([t_applied], dtype=np.float64),
                    end_state_1,
                    self._host_layout,
                    np.asarray([], dtype=np.float64),
                    self._base_spec,
                )
            for val in vars(observations).values():
                val.setflags(write=False)
        else:
            observations = None

        # Assemble lightweight read-only end-of-segment readouts (zero full-window 3D-grid copies).
        end_ext = self._extents_from_state(chunk_state, float(t_applied))
        delta_cycle = _readonly_copy(end_ext.cycle_extent_fmol - start_ext.cycle_extent_fmol)
        delta_rotor = _readonly_copy(end_ext.rotor_angle_rad - start_ext.rotor_angle_rad)
        delta_rxn = (
            _readonly_copy(end_ext.reaction_extent_fmol - start_ext.reaction_extent_fmol)
            if end_ext.reaction_extent_fmol is not None
            and start_ext.reaction_extent_fmol is not None
            else None
        )
        delta_field = (
            _readonly_copy(
                (end_ext.field_debited_fmol + end_ext.field_interval_uptake_fmol)
                - (start_ext.field_debited_fmol + start_ext.field_interval_uptake_fmol)
            )
            if end_ext.field_debited_fmol is not None
            and end_ext.field_interval_uptake_fmol is not None
            and start_ext.field_debited_fmol is not None
            and start_ext.field_interval_uptake_fmol is not None
            else None
        )
        seg_extents = LiveSegmentExtents(
            start_time=start_time,
            end_time=float(t_applied),
            end=end_ext,
            delta_cycle_extent_fmol=delta_cycle,
            delta_rotor_angle_rad=delta_rotor,
            delta_reaction_extent_fmol=delta_rxn,
            delta_field_uptake_fmol=delta_field,
        )
        seg_field_readout = (
            self._build_field_readout(chunk_state, float(t_applied))
            if self._has_continuum_field
            else None
        )
        seg_propulsion = (
            self._build_propulsion_states(
                self._instantaneous_omega(chunk_state, float(t_applied)),
                orientations=None,
                delta_theta_all=delta_rotor,
                dt_seg=float(t_applied) - start_time,
                state=chunk_state,
            )
            if self._propulsion
            else None
        )
        analysis_seconds = perf_counter() - analysis_started

        # Segment-atomic commit.
        prev_division_work_pJ = (
            np.array(self._checkpoint.state.division_split_work_pJ, dtype=np.float64, copy=True)
            if self._has_moving_slot_division
            and hasattr(self._checkpoint.state, "division_split_work_pJ")
            else None
        )
        new_checkpoint = Checkpoint(
            chunk_state,
            self._checkpoint.layout,
            float(t_applied),
            chunk_step,
            schedule.event_index(self._base_spec, float(t_applied)),
        )
        self._checkpoint = new_checkpoint
        end_port_snapshot = (
            seg_port_snapshot if self._live_ports else self.current_port_positions
        )
        if self._has_moving_slot_division and not self._live_division and self._division_schedule:
            passed_raw = [
                ev
                for ev in self._division_schedule
                if ev.time <= float(t_applied)
                or clock_instants.same_instant(ev.time, float(t_applied))
            ]
            prev_by_d = {e.daughter_cell_id: e for e in self._division_events}
            if len(passed_raw) > len(self._division_events):
                step_map: dict[str, int] = {
                    e.daughter_cell_id: int(e.step_index) for e in self._division_events
                }
                for ev in passed_raw:
                    if ev.daughter not in step_map:
                        ev_step: int | None = None
                        for j_t, seg_t in enumerate(seg_times):
                            if clock_instants.same_instant(float(seg_t), ev.time):
                                ev_step = int(start_step + j_t)
                                break
                        if ev_step is None:
                            ev_step = int(self._base_grid.exact_index(ev.time))
                        step_map[ev.daughter] = ev_step
                rebuilt = self._reconstruct_division_events(
                    passed_raw, step_indices_by_daughter=step_map
                )
                self._division_events = [
                    replace(
                        ev_item,
                        split_work_pJ=prev_by_d[ev_item.daughter_cell_id].split_work_pJ,
                        mother_position_m=prev_by_d[ev_item.daughter_cell_id].mother_position_m,
                        daughter_position_m=prev_by_d[ev_item.daughter_cell_id].daughter_position_m,
                    )
                    if ev_item.daughter_cell_id in prev_by_d
                    else ev_item
                    for ev_item in rebuilt
                ]
            if hasattr(chunk_state, "division_split_work_pJ"):
                fired_in_seg = [
                    ev
                    for ev in self._division_events
                    if (ev.time > start_time or clock_instants.same_instant(ev.time, start_time))
                    and ev.time < float(t_applied)
                    and not clock_instants.same_instant(ev.time, float(t_applied))
                ]
                fired_times: list[float] = []
                for ev in fired_in_seg:
                    if not any(clock_instants.same_instant(ev.time, t_f) for t_f in fired_times):
                        fired_times.append(float(ev.time))
                if len(fired_times) == 1:
                    w_post_dev = np.array(
                        chunk_state.division_split_work_pJ, dtype=np.float64, copy=True
                    )
                    t_key = fired_times[0]
                    existing_key = self._find_division_work_row_key(t_key)
                    if existing_key is not None:
                        w_pre = self._division_work_rows[existing_key][0]
                        t_key = existing_key
                    elif prev_division_work_pJ is not None:
                        w_pre = prev_division_work_pJ
                    else:
                        w_pre = np.zeros_like(w_post_dev)
                    self._division_work_rows[t_key] = (w_pre, w_post_dev)
                    self._division_events = [
                        replace(
                            ev,
                            split_work_pJ=float(
                                w_post_dev[ev.mother_slot_index] - w_pre[ev.mother_slot_index]
                            ),
                        )
                        if clock_instants.same_instant(ev.time, t_key)
                        else ev
                        for ev in self._division_events
                    ]
        elif pending_at_start and hasattr(chunk_state, "division_split_work_pJ"):
            w_post_dev = np.array(chunk_state.division_split_work_pJ, dtype=np.float64, copy=True)
            t_key = float(pending_at_start[0].time)
            existing_key = self._find_division_work_row_key(t_key)
            if existing_key is not None:
                w_pre = self._division_work_rows[existing_key][0]
                t_key = existing_key
            elif prev_division_work_pJ is not None:
                w_pre = prev_division_work_pJ
            else:
                w_pre = np.zeros_like(w_post_dev)
            self._division_work_rows[t_key] = (w_pre, w_post_dev)
            self._division_events = [
                replace(
                    ev,
                    split_work_pJ=float(
                        w_post_dev[ev.mother_slot_index] - w_pre[ev.mother_slot_index]
                    ),
                )
                if clock_instants.same_instant(ev.time, t_key)
                else ev
                for ev in self._division_events
            ]
        self._max_executed_step = max(
            self._max_executed_step, float(np.max(seg_steps, initial=0.0))
        )
        windows.merge_diagnostics(self._diagnostics, seg_diagnostics)
        if use_device_checks:
            assert self._row_checks_report is not None
            for outc in chunk_outcomes:
                row_checks.merge_outcomes(self._row_checks_report, outc)
        if mark_snaps:
            self._snapped_events.extend(mark_snaps)

        # Record off-grid inspection mark so exact_grid=True replay / save_snapshot preserves it.
        if (
            t_applied < self.end_time
            and clock_instants.on_grid(t_applied, self.dt) is None
            and (not self._control_history or self._control_history[-1].time != t_applied)
        ):
            self._control_history.append(
                self._make_control_snapshot(t_applied, is_control_change=False)
            )

        seg_times.setflags(write=False)
        timings: dict[str, float] = {
            "preparation_seconds": prep_seconds,
            "compile_or_cache_seconds": compile_seconds,
            "execute_seconds": execute_seconds,
            "host_transfer_and_assembly_seconds": transfer_seconds,
            "analysis_seconds": analysis_seconds,
            "total_run_seconds": perf_counter() - started,
        }
        if use_device_checks:
            timings["device_row_check_seconds"] = device_check_seconds
            timings["host_row_check_seconds"] = host_check_seconds

        if self._propulsion:
            prop_subsegments: tuple[_PropulsionSubSegment, ...] = (
                _PropulsionSubSegment(
                    couplings=self._propulsion,
                    delta_rotor_angle_rad=delta_rotor,
                    dt=float(t_applied) - start_time,
                    end_propulsion=seg_propulsion,
                ),
            )
        else:
            prop_subsegments = (
                _PropulsionSubSegment(
                    couplings=MappingProxyType({}),
                    delta_rotor_angle_rad=delta_rotor,
                    dt=float(t_applied) - start_time,
                    end_propulsion=None,
                ),
            )

        return LiveSegmentResult(
            start_time=start_time,
            end_time=float(t_applied),
            start_step=start_step,
            end_step=chunk_step,
            executed_steps=n_steps,
            times=seg_times,
            checkpoint=new_checkpoint,
            controls=seg_controls_snapshot,
            observations=observations,
            diagnostics=seg_diagnostics,
            timings=timings,
            snapped_events=mark_snaps,
            row_checks=seg_row_checks,
            port_positions=seg_port_snapshot,
            field_readout=seg_field_readout,
            extents=seg_extents,
            propulsion=seg_propulsion,
            _propulsion_subsegments=prop_subsegments,
            _start_port_positions=seg_port_snapshot,
            _end_port_positions=end_port_snapshot,
            _start_active_cell_ids=start_active_cells,
            _session_token=self._session_token,
        )

    # ------------------------------------------------------------------ live observation & readouts

    def observe(self) -> Any:
        """Return 1-row `model.Observations` at `(self.time, self.checkpoint.state)` evaluated
        under the currently staged live controls (right-continuous convention)."""
        self._require_open()
        t_arr = np.asarray([self.time], dtype=np.float64)
        one = self._model.STATE_TYPE(*(np.asarray(v)[None] for v in self._checkpoint.state))
        ctrl_1 = self._build_controls_batch(t_arr)
        obs = self._model.observe_history(
            t_arr, one, self._host_layout, t_arr, self._base_spec, controls=ctrl_1
        )
        for val in vars(obs).values():
            val.setflags(write=False)
        return obs

    def readouts(self) -> Any:
        """Evaluate `model.readouts(state, current_control, layout, xp=np)` directly on host."""
        self._require_open()
        host_state = self._model.STATE_TYPE(*(np.asarray(v) for v in self._checkpoint.state))
        ctrl_row = self._build_control_row(self.time)
        return self._model.readouts(host_state, ctrl_row, self._host_layout, xp=np)

    def _instantaneous_omega(self, state: Any, at_time: float) -> np.ndarray:
        host_state = self._model.STATE_TYPE(*(np.asarray(v) for v in state))
        ctrl_row = self._build_control_row(at_time)
        rd = self._model.readouts(host_state, ctrl_row, self._host_layout, xp=np)
        return np.asarray(rd.derivative.rotor_angle_rad, dtype=np.float64)

    def _extents_from_state(self, state: Any, at_time: float) -> LiveExtentsReadout:
        cycle_ext = _readonly_copy(state.cycle_count, dtype=np.float64)
        rotor_ang = _readonly_copy(state.rotor_angle_rad, dtype=np.float64)
        rotor_geared = (
            _readonly_copy(state.rotor_geared_turn_rad, dtype=np.float64)
            if hasattr(state, "rotor_geared_turn_rad")
            else None
        )
        rxn_ext = (
            _readonly_copy(state.reaction_extent_fmol, dtype=np.float64)
            if hasattr(state, "reaction_extent_fmol")
            else None
        )
        if self._has_continuum_field:
            field_debited = _readonly_copy(state.field_debited_fmol, dtype=np.float64)
            field_int_up = _readonly_copy(state.field_interval_uptake_fmol, dtype=np.float64)
            field_last_up = _readonly_copy(state.field_last_interval_uptake_fmol, dtype=np.float64)
            field_slot_deb = (
                _readonly_copy(state.field_last_interval_slot_debit_fmol, dtype=np.float64)
                if hasattr(state, "field_last_interval_slot_debit_fmol")
                else None
            )
        else:
            field_debited = None
            field_int_up = None
            field_last_up = None
            field_slot_deb = None

        return LiveExtentsReadout(
            time=float(at_time),
            cycle_population_ids=self._cycle_population_ids,
            rotor_ids=self.rotor_ids,
            cycle_extent_fmol=cycle_ext,
            rotor_angle_rad=rotor_ang,
            rotor_geared_turn_rad=rotor_geared,
            reaction_route_ids=self._reaction_route_ids,
            reaction_extent_fmol=rxn_ext,
            field_species_ids=self._field_species_ids,
            port_ids=self._port_ids,
            field_debited_fmol=field_debited,
            field_interval_uptake_fmol=field_int_up,
            field_last_interval_uptake_fmol=field_last_up,
            field_last_interval_slot_debit_fmol=field_slot_deb,
        )

    def extents_readout(self) -> LiveExtentsReadout:
        """Return read-only, alias-free cumulative signed transport, reaction, rotary, and
        field-exchange extents at `self.time`."""
        self._require_open()
        return self._extents_from_state(self._checkpoint.state, self.time)

    def _declared_proton_row(self) -> str | None:
        if self._proton_buffer_decl is None:
            return None
        return self._proton_buffer_decl.proton

    def _build_field_readout(self, state: Any, at_time: float) -> LiveFieldReadout:
        host_state = self._model.STATE_TYPE(*(np.asarray(v) for v in state))
        p_cnt = len(self._port_ids)
        sample_time = _readonly_copy(host_state.field_interval_sample_time_s, dtype=np.float64)
        sampled_conc = _readonly_copy(host_state.field_sampled_concentration_mM, dtype=np.float64)
        post_conc = _readonly_copy(
            host_state.field_post_exchange_concentration_mM, dtype=np.float64
        )
        stage_scale = (
            _readonly_copy(host_state.field_stage_volume_scale, dtype=np.float64)
            if hasattr(host_state, "field_stage_volume_scale")
            else _readonly_copy(np.ones((p_cnt,), dtype=np.float64), dtype=np.float64)
        )
        anchored_voxels = _readonly_copy(host_state.field_anchored_voxels, dtype=np.int64)
        anchored_weights = _readonly_copy(host_state.field_anchored_weights, dtype=np.float64)
        max_lj_V = (
            float(np.max(np.asarray(host_state.field_max_lj_potential_V, dtype=np.float64)))
            if hasattr(host_state, "field_max_lj_potential_V")
            else None
        )

        proton_row = self._declared_proton_row()
        if proton_row is not None and proton_row in self._field_species_ids:
            h_fidx = self._field_species_ids.index(proton_row)
            if self._has_moving_slot_division:
                h_row = sampled_conc[h_fidx]
                pos_h = h_row > 0.0
                safe_h = np.where(pos_h, h_row, 1.0)
                sampled_ph = _readonly_copy(
                    np.where(pos_h, -np.log10(safe_h / proton_closure.PH_REFERENCE_mM), np.nan),
                    dtype=np.float64,
                )
            else:
                sampled_ph = _readonly_copy(
                    -np.log10(sampled_conc[h_fidx] / proton_closure.PH_REFERENCE_mM),
                    dtype=np.float64,
                )
        else:
            sampled_ph = None

        # Evaluate live instantaneous concentrations at current scoped view (including Law A* sigma_p * V_vox).
        if self._is_composite:
            view = self._model.view(self._host_layout, host_state, xp=np)
            inner_state = self._model.inner.inner_state(host_state)
            structure = getattr(self._model.inner, "structure", None)
        else:
            view = self._host_layout
            inner_state = host_state
            structure = getattr(self._model, "structure", None)
        kinds = surface_pump_v3._kinds(structure)
        read_state, _ = (
            surface_pump_v3._stage_read(inner_state, view, kinds, xp=np)
            if kinds
            else (inner_state, True)
        )
        ci_amt, co_amt = surface_pump_v3.physical_amounts(read_state, view)
        n_cells = len(self._cell_ids)
        n_out = len(self._outside_node_ids)
        n_cap = int(view.active.size)
        ci = np.array(ci_amt[:, :n_cells] / np.asarray(view.volume)[None, :n_cells], dtype=np.float64)
        co = np.array(
            co_amt[:, :n_out] / np.asarray(view.extracellular_volume)[None, :n_out],
            dtype=np.float64,
        )

        live_cell_ph: np.ndarray | None = None
        live_out_ph: np.ndarray | None = None
        if isinstance(self._proton_buffer_decl, proton_buffer.Declaration):
            h_all, ph_all = proton_buffer.readouts(inner_state, read_state, None, None, view, xp=np)
            p_sidx = self._species_ids.index(self._proton_buffer_decl.proton)
            ci[p_sidx, :] = np.asarray(h_all[:n_cells], dtype=np.float64)
            co[p_sidx, :] = np.asarray(h_all[n_cap : n_cap + n_out], dtype=np.float64)
            live_cell_ph = _readonly_copy(ph_all[:n_cells], dtype=np.float64)
            live_out_ph = _readonly_copy(ph_all[n_cap : n_cap + n_out], dtype=np.float64)
        elif isinstance(self._proton_buffer_decl, proton_buffer.GeneralDeclaration):
            (x_all,) = proton_buffer.readouts(inner_state, read_state, None, None, view, xp=np)
            for l_i, lig in enumerate(self._proton_buffer_decl.ligands):
                s_i = self._species_ids.index(lig)
                ci[s_i, :] = np.asarray(x_all[l_i, :n_cells], dtype=np.float64)
                co[s_i, :] = np.asarray(x_all[l_i, n_cap : n_cap + n_out], dtype=np.float64)
            if self._proton_buffer_decl.proton is not None:
                p_sidx = self._species_ids.index(self._proton_buffer_decl.proton)
                live_cell_ph = _readonly_copy(
                    -np.log10(ci[p_sidx, :] / proton_closure.PH_REFERENCE_mM), dtype=np.float64
                )
                live_out_ph = _readonly_copy(
                    -np.log10(co[p_sidx, :] / proton_closure.PH_REFERENCE_mM), dtype=np.float64
                )

        live_port = _readonly_copy(co[:, list(self._port_outside_slots)], dtype=np.float64)
        co.setflags(write=False)

        return LiveFieldReadout(
            time=float(at_time),
            species_ids=self._species_ids,
            outside_node_ids=self._outside_node_ids,
            field_species_ids=self._field_species_ids,
            port_ids=self._port_ids,
            port_outside_nodes=self._port_outside_nodes,
            port_cell_ids=self._port_cell_ids,
            sample_time_s=sample_time,
            sampled_concentration_mM=sampled_conc,
            post_exchange_concentration_mM=post_conc,
            stage_volume_scale=stage_scale,
            anchored_voxels=anchored_voxels,
            anchored_weights=anchored_weights,
            sampled_pH=sampled_ph,
            max_liquid_junction_V=max_lj_V,
            live_outside_concentration_mM=co,
            live_port_concentration_mM=live_port,
            live_outside_pH=live_out_ph,
            live_cell_pH=live_cell_ph,
        )

    def field_readout(self) -> LiveFieldReadout:
        """Return a read-only, alias-free snapshot of continuum-port and local extracellular
        concentrations at `self.time`."""
        self._require_open()
        self._require_continuum_field()
        return self._build_field_readout(self._checkpoint.state, self.time)

    def sample_field_at(
        self,
        positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray | None = None,
        *,
        boundary_mode: str | Sequence[str] = "strict",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> LiveFieldSample:
        """Pure raw-voxel (and Phase 2b buffered-equilibrium) field preview at candidate
        positions without mutating session state.

        Reproduces `continuum_field_exchange.py`'s exact staging arithmetic on host NumPy
        (`xp=np`): bit-for-bit (`0 ULP`) vs host `apply_event(..., xp=np)` across Phase 1
        (`sample_ports / V_vox`), Phase 2a (`compute_overlap_partitions` +
        `sample_ports_partitioned / (sigma_p * V_vox)`), and Phase 2b (`BufferedContinuumFieldExchange`
        `solve_buffered_equilibrium` on partitioned conserved totals), and within host-vs-XLA
        FMA/reciprocal rounding (`<= 16 ULP`) vs compiled XLA `apply_event(..., xp=jnp)`.
        """
        self._require_open()
        self._require_continuum_field()
        assert self._field_decl is not None

        if positions is None:
            cur_snap = self.current_port_positions
            assert cur_snap is not None
            mapping = self.map_port_positions(
                dict(cur_snap.positions_m),
                boundary_mode=boundary_mode,
                wall_margin_m=wall_margin_m,
            )
        else:
            mapping = self.map_port_positions(
                positions, boundary_mode=boundary_mode, wall_margin_m=wall_margin_m
            )

        p = self._host_layout
        is_increment = hasattr(self._checkpoint.state, "field_amount_increment_fmol")
        if is_increment:
            d_grid = np.asarray(
                self._checkpoint.state.field_amount_increment_fmol, dtype=np.float64
            )
            n_base = np.asarray(p.field_baseline_amount_fmol, dtype=np.float64)
            _, nz, ny, nx = d_grid.shape
        else:
            grid = np.asarray(self._checkpoint.state.field_amount_fmol, dtype=np.float64)
            _, nz, ny, nx = grid.shape
        shape_xyz = (nx, ny, nz)
        n_vox = nz * ny * nx
        k_st = int(self._checkpoint.state.field_anchored_voxels.shape[1])

        box_span = cfe._declaration_box_span_xyz(self._field_decl)
        box_sizes = cfe._port_box_sizes(p)
        rho = cfe._port_volume_ratios(p)
        v_port = cfe._port_volumes(p)
        has_dormant_mask = self._has_moving_slot_division
        port_act = self._effective_active_port_mask() if has_dormant_mask else None
        if cfe._has_port_volumes(p):
            lo_b, hi_b = cfe._port_pos_bounds_m(p, xp=np)
            in_box = (
                np.isfinite(mapping.positions_array_m)
                & (mapping.positions_array_m >= lo_b)
                & (mapping.positions_array_m <= hi_b)
            )
            bounds_ok = (
                bool(np.all(np.where(port_act[:, None], in_box, np.isfinite(mapping.positions_array_m))))
                if (has_dormant_mask and port_act is not None)
                else bool(np.all(in_box))
            )
            if not bounds_ok:
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions violate "
                    "non-periodic physical box footprint wall margin"
                )

        idx, w = cg.compute_stencils(
            mapping.positions_array_m,
            p.field_low_m,
            p.field_spacing_m,
            shape_xyz,
            p.field_periodic_xyz,
            p.field_port_footprint_kind,
            p.field_port_gaussian_sigma_m,
            k_st,
            box_sizes_m=box_sizes,
            box_span_xyz=box_span,
            xp=np,
        )
        if has_dormant_mask and port_act is not None:
            idx = np.where(port_act[:, None], idx, 0)
            w = np.where(port_act[:, None], w, 0.0)
        act_sp = port_act[None, :] if port_act is not None else None

        if isinstance(self._field_op, cfe.BufferedContinuumFieldExchange):
            # Exact arithmetic of continuum_field_exchange.py:apply_event_buffered / apply_event_increment.
            if bool(p.field_enforce_disjoint) and bool(cg.footprints_overlap(idx, w, xp=np)):
                raise ConfigError(
                    "live_session_overlapping_ports_disjoint_mode: candidate positions overlap "
                    "in overlap_mode='disjoint_only'"
                )
            sigma_raw, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=np)
            if not bool(np.all(np.isfinite(sigma_raw) & (sigma_raw > 0.0) & (sigma_raw <= 1.0))):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions produced non-finite "
                    "or out-of-range Law A* overlap partition sigma_p"
                )
            sigma = np.asarray(sigma_raw, dtype=np.float64)
            if is_increment:
                n_in, delta_samp = cg.sample_ports_partitioned_increment(
                    d_grid, n_base, idx, w, sigma, volume_ratios=rho, xp=np
                )
                c_tot_in = (n_base[:, None] + delta_samp) / p.field_voxel_volume_pL
            else:
                n_in = cg.sample_ports_partitioned(grid, idx, w, sigma, volume_ratios=rho, xp=np)
                c_tot_in = n_in / (sigma[None, :] * v_port)
            if act_sp is not None:
                n_in = np.where(act_sp, n_in, 0.0)
                c_tot_in = np.where(act_sp, c_tot_in, 0.0)
                pos_ok = bool(np.all(np.where(act_sp, np.isfinite(n_in) & (n_in > 0.0), True))) and bool(
                    np.all(np.where(act_sp, np.isfinite(c_tot_in) & (c_tot_in > 0.0), True))
                )
            else:
                pos_ok = bool(np.all(np.isfinite(n_in) & (n_in > 0.0))) and bool(
                    np.all(np.isfinite(c_tot_in) & (c_tot_in > 0.0))
                )
            if not pos_ok:
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions sampled non-positive "
                    "or non-finite continuum inventory"
                )
            bp = cfe._closure_params_from_layout(p)
            if bp.bind_idx.shape[0] > 0:
                if act_sp is not None and port_act is not None:
                    vox0 = (
                        (n_base[:, None] + d_grid.reshape((d_grid.shape[0], n_vox))[:, :1])
                        if is_increment
                        else grid.reshape((grid.shape[0], n_vox))[:, :1]
                    )
                    c_eval = np.where(act_sp, c_tot_in, vox0 / p.field_voxel_volume_pL)
                    _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
                        cg._gather_rows(c_eval, bp.lig_idx, xp=np),
                        cg._gather_rows(c_eval, bp.bind_idx, xp=np),
                        bp,
                        xp=np,
                    )
                    c_sample = cg._place_rows(c_eval, bp.lig_idx, x_in_free, xp=np)
                    c_sample = cg._place_rows(c_sample, bp.bind_idx, forms_in_free[:, 0, :], xp=np)
                    c_sample = np.where(act_sp, c_sample, 0.0)
                    eq_ok = bool(np.all(np.where(port_act, ok_samp_eq, True))) and bool(
                        np.all(np.where(act_sp, np.isfinite(c_sample) & (c_sample > 0.0), True))
                    )
                else:
                    _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
                        cg._gather_rows(c_tot_in, bp.lig_idx, xp=np),
                        cg._gather_rows(c_tot_in, bp.bind_idx, xp=np),
                        bp,
                        xp=np,
                    )
                    c_sample = cg._place_rows(c_tot_in, bp.lig_idx, x_in_free, xp=np)
                    c_sample = cg._place_rows(c_sample, bp.bind_idx, forms_in_free[:, 0, :], xp=np)
                    eq_ok = bool(np.all(ok_samp_eq)) and bool(
                        np.all(np.isfinite(c_sample) & (c_sample > 0.0))
                    )
                if not eq_ok:
                    raise ConfigError(
                        "live_session_invalid_port_position: candidate positions failed Phase 2b "
                        "buffered equilibrium speciation"
                    )
            else:
                c_sample = c_tot_in
        elif self._field_decl.overlap_mode == cfe.OVERLAP_DISJOINT:
            if bool(cg.footprints_overlap(idx, w, xp=np)):
                raise ConfigError(
                    "live_session_overlapping_ports_disjoint_mode: candidate positions overlap "
                    "in overlap_mode='disjoint_only'"
                )
            sigma = np.ones((len(self._port_ids),), dtype=np.float64)
            if is_increment:
                delta_samp = cg.sample_ports_increment(d_grid, idx, w, xp=np)
                n_in_vox = n_base[:, None] + delta_samp
                n_in = n_in_vox if rho is None else (rho[None, :] * n_in_vox)
                c_sample = n_in_vox / p.field_voxel_volume_pL
            else:
                n_in = cg.sample_ports(grid, idx, w, volume_ratios=rho, xp=np)
                c_sample = n_in / v_port
            if act_sp is not None:
                n_in = np.where(act_sp, n_in, 0.0)
                c_sample = np.where(act_sp, c_sample, 0.0)
        else:
            # Exact arithmetic of continuum_field_exchange.py:1756-1765 (Adviser Amendment 2).
            sigma_raw, _ = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=np)
            if not bool(np.all(np.isfinite(sigma_raw) & (sigma_raw > 0.0) & (sigma_raw <= 1.0))):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions produced non-finite "
                    "or out-of-range Law A* overlap partition sigma_p"
                )
            sigma = np.asarray(sigma_raw, dtype=np.float64)
            if is_increment:
                n_in, delta_samp = cg.sample_ports_partitioned_increment(
                    d_grid, n_base, idx, w, sigma, volume_ratios=rho, xp=np
                )
                c_sample = (n_base[:, None] + delta_samp) / p.field_voxel_volume_pL
            else:
                n_in = cg.sample_ports_partitioned(grid, idx, w, sigma, volume_ratios=rho, xp=np)
                c_sample = n_in / (sigma[None, :] * v_port)
            if act_sp is not None:
                n_in = np.where(act_sp, n_in, 0.0)
                c_sample = np.where(act_sp, c_sample, 0.0)

        proton_row = self._declared_proton_row()
        if proton_row is not None and proton_row in self._field_species_ids:
            h_fidx = self._field_species_ids.index(proton_row)
            if has_dormant_mask:
                h_row = c_sample[h_fidx]
                pos_h = h_row > 0.0
                safe_h = np.where(pos_h, h_row, 1.0)
                sampled_ph = _readonly_copy(
                    np.where(pos_h, -np.log10(safe_h / proton_closure.PH_REFERENCE_mM), np.nan),
                    dtype=np.float64,
                )
            else:
                sampled_ph = _readonly_copy(
                    -np.log10(c_sample[h_fidx] / proton_closure.PH_REFERENCE_mM),
                    dtype=np.float64,
                )
        else:
            sampled_ph = None

        return LiveFieldSample(
            time=self.time,
            field_species_ids=self._field_species_ids,
            port_ids=self._port_ids,
            positions_m=mapping.positions_m,
            staged_amount_fmol=_readonly_copy(n_in, dtype=np.float64),
            sampled_concentration_mM=_readonly_copy(c_sample, dtype=np.float64),
            stage_volume_scale=_readonly_copy(sigma, dtype=np.float64),
            anchored_voxels=_readonly_copy(idx, dtype=np.int64),
            anchored_weights=_readonly_copy(w, dtype=np.float64),
            sampled_pH=sampled_ph,
            mapping=mapping,
        )

    def _build_propulsion_states(
        self,
        omega_all: np.ndarray,
        *,
        orientations: Mapping[str, Any] | None = None,
        delta_theta_all: np.ndarray | None = None,
        dt_seg: float | None = None,
        state: Any | None = None,
        propulsion: Mapping[str, PropulsionCoupling] | None = None,
    ) -> Mapping[str, BodyPropulsionState]:
        prop_map = self._propulsion if propulsion is None else propulsion
        validated_q: dict[str, np.ndarray] = {}
        if orientations is not None:
            if not isinstance(orientations, Mapping):
                raise ConfigError(
                    "live_session_invalid_orientation: orientations must be a mapping "
                    "{body_id: 3x3 SO(3) matrix}"
                )
            for bid, q_raw in orientations.items():
                if bid not in prop_map:
                    raise ConfigError(
                        f"live_session_invalid_orientation: unknown propulsion body_id {bid!r}"
                    )
                validated_q[bid] = _validate_orientation_matrix(q_raw, f"orientations[{bid!r}]")

        live_rc = (
            self._live_rotor_counts(state)
            if self._has_moving_slot_division and state is not None
            else None
        )
        out: dict[str, BodyPropulsionState] = {}
        for body_id, coupling in prop_map.items():
            r_indices = [self._rotor_index_by_id[rid] for rid in coupling.rotor_ids]
            omega_g = _readonly_copy(omega_all[r_indices], dtype=np.float64)
            m_v, m_omega = coupling.propulsion_mobility()
            v_body = m_v @ omega_g
            w_body = m_omega @ omega_g
            if body_id in validated_q:
                q_mat = validated_q[body_id]
                lin_vel = _readonly_copy(q_mat @ v_body, dtype=np.float64)
                ang_vel = _readonly_copy(q_mat @ w_body, dtype=np.float64)
                frame: Literal["body", "lab"] = "lab"
            else:
                lin_vel = _readonly_copy(v_body, dtype=np.float64)
                ang_vel = _readonly_copy(w_body, dtype=np.float64)
                frame = "body"

            if delta_theta_all is not None and dt_seg is not None and dt_seg > 0.0:
                dtheta_g = np.asarray(delta_theta_all[r_indices], dtype=np.float64)
                body_disp = _readonly_copy(m_v @ dtheta_g, dtype=np.float64)
                body_rot = _readonly_copy(m_omega @ dtheta_g, dtype=np.float64)
                body_mean_v = _readonly_copy(body_disp / dt_seg, dtype=np.float64)
                body_mean_w = _readonly_copy(body_rot / dt_seg, dtype=np.float64)
            else:
                body_disp = None
                body_rot = None
                body_mean_v = None
                body_mean_w = None

            if isinstance(coupling, GrandResistanceCoupling):
                r_eff = coupling.effective_shaft_resistance_pN_nm_s_per_rad()
                if live_rc is not None:
                    n_r = float(live_rc[r_indices[0]])
                else:
                    n_r = float(self._rotors_by_id[coupling.rotor_ids[0]].count)
                visc_power: float | None = float(
                    rotor_law.PJ_PER_PN_NM * n_r * float(omega_g @ r_eff @ omega_g)
                )
            else:
                visc_power = None

            out[body_id] = BodyPropulsionState(
                body_id=body_id,
                rotor_ids=coupling.rotor_ids,
                frame=frame,
                rotor_speed_rad_s=omega_g,
                linear_velocity_m_per_s=lin_vel,
                angular_velocity_rad_per_s=ang_vel,
                body_frame_integrated_displacement_m=body_disp,
                body_frame_integrated_rotation_rad=body_rot,
                body_frame_mean_linear_velocity_m_per_s=body_mean_v,
                body_frame_mean_angular_velocity_rad_per_s=body_mean_w,
                total_viscous_power_pJ_s=visc_power,
            )
        return MappingProxyType(out)

    def propulsion_readout(
        self,
        *,
        orientations: Mapping[str, Any] | None = None,
    ) -> Mapping[str, BodyPropulsionState]:
        """Evaluate instantaneous rigid-body linear & angular velocities from currently staged
        controls. Returns body-frame velocities (`frame='body'`) by default, or lab-frame
        velocities (`frame='lab'`) for any body whose validated `Q in SO(3)` is supplied in
        `orientations`."""
        self._require_open()
        if not self._propulsion:
            if orientations is not None:
                if not isinstance(orientations, Mapping):
                    raise ConfigError(
                        "live_session_invalid_orientation: orientations must be a mapping "
                        "{body_id: 3x3 SO(3) matrix}"
                    )
                for bid in orientations:
                    raise ConfigError(
                        f"live_session_invalid_orientation: unknown propulsion body_id {bid!r}"
                    )
            return MappingProxyType({})
        eval_state = (
            self._preview_state_with_pending_divisions()
            if self._has_moving_slot_division and self._pending_division_events()
            else self._checkpoint.state
        )
        omega_all = self._instantaneous_omega(eval_state, self.time)
        return self._build_propulsion_states(omega_all, orientations=orientations, state=eval_state)

    def step_propulsion(
        self,
        segment: LiveSegmentResult,
        *,
        positions: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        orientations: Mapping[str, Any] | None = None,
        boundary_mode: str | Sequence[str] = "grid_reflect",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> Mapping[str, BodyPropulsionStep]:
        """Side-effect-free rigid-body pose integration across a completed `LiveSegmentResult`
        for every currently attached active propulsion body (using exact midpoint SO(3) Rodrigues
        integration and optional continuum box-boundary mapping)."""
        self._require_open()
        if type(segment) is not LiveSegmentResult:
            raise ConfigError("live_session_invalid_propulsion: expected a LiveSegmentResult")
        if segment.extents is None:
            raise ConfigError(
                "live_session_invalid_propulsion: LiveSegmentResult carries no extents readout"
            )

        if (
            segment._session_token is not None
            and segment._session_token is not self._session_token
        ):
            raise ConfigError(
                "live_session_historical_propulsion_unavailable: LiveSegmentResult belongs to a "
                "different or pre-reload LiveMotorSession instance"
            )

        t_end = float(segment.end_time)
        dt_seg = t_end - float(segment.start_time)
        delta_theta_all = np.asarray(segment.extents.delta_rotor_angle_rad, dtype=np.float64)
        cur_ports = self.current_port_positions
        start_ports = segment._start_port_positions
        start_active = (
            frozenset(segment._start_active_cell_ids)
            if segment._start_active_cell_ids is not None
            else None
        )
        at_current_time = clock_instants.same_instant(t_end, self.time)
        if segment._session_token is None and not at_current_time:
            raise ConfigError(
                "live_session_historical_propulsion_unavailable: cannot replay step_propulsion "
                f"for unowned historical segment ending at t={t_end!r} s (current session time "
                f"{self.time!r} s)"
            )
        end_boundary = self._find_boundary_snapshot(t_end)
        if at_current_time:
            base_port_snap = cur_ports
        elif end_boundary is not None and end_boundary.port_positions is not None:
            base_port_snap = end_boundary.port_positions
        elif segment._end_port_positions is not None:
            base_port_snap = segment._end_port_positions
        elif start_ports is not None:
            base_port_snap = start_ports
        else:
            base_port_snap = cur_ports
        base_port_map = base_port_snap.positions_m if base_port_snap is not None else None
        divs_at_end_events = (
            tuple(
                ev
                for ev in self._division_events
                if clock_instants.same_instant(ev.time, t_end)
            )
            if self._has_moving_slot_division and self._division_events
            else ()
        )
        has_div_at_end = bool(
            (end_boundary is not None and end_boundary.placements)
            or (self._live_division and divs_at_end_events)
        )

        recorded_sub_daughters = (
            {
                div.daughter_cell_id
                for sub in segment._propulsion_subsegments
                for div in sub.divisions
            }
            if segment._propulsion_subsegments is not None
            else set()
        )
        boundary_daughters = (
            {div.daughter_cell_id for div in end_boundary.placements}
            if end_boundary is not None
            else set()
        )
        if self._live_division and divs_at_end_events:
            missing_div_daughters = [
                ev.daughter_cell_id
                for ev in divs_at_end_events
                if ev.daughter_cell_id not in recorded_sub_daughters
                and ev.daughter_cell_id not in boundary_daughters
            ]
            if missing_div_daughters:
                raise ConfigError(
                    "live_session_historical_propulsion_unavailable: missing recorded division "
                    f"placement(s) at t={t_end!r} s for daughter(s) {missing_div_daughters!r}"
                )

        if at_current_time:
            target_propulsion: Mapping[str, PropulsionCoupling] = self._propulsion
        elif end_boundary is not None:
            target_propulsion = end_boundary.propulsion
        elif segment._propulsion_subsegments is not None and not has_div_at_end:
            target_propulsion = (
                segment._propulsion_subsegments[-1].couplings
                if segment._propulsion_subsegments
                else MappingProxyType({})
            )
        else:
            raise ConfigError(
                "live_session_historical_propulsion_unavailable: cannot replay step_propulsion "
                f"for historical segment ending at t={t_end!r} s (current session time "
                f"{self.time!r} s) without recorded propulsion boundary history"
            )

        if not target_propulsion:
            return MappingProxyType({})

        validated_q: dict[str, np.ndarray] = {}
        if orientations is not None:
            if not isinstance(orientations, Mapping):
                raise ConfigError(
                    "live_session_invalid_orientation: orientations must be a mapping "
                    "{body_id: 3x3 SO(3) matrix}"
                )
            for bid, q_raw in orientations.items():
                if bid not in target_propulsion:
                    raise ConfigError(
                        f"live_session_invalid_orientation: unknown propulsion body_id {bid!r}"
                    )
                validated_q[bid] = _validate_orientation_matrix(q_raw, f"orientations[{bid!r}]")

        validated_pos: dict[str, np.ndarray] = {}
        if positions is not None:
            if not isinstance(positions, Mapping):
                raise ConfigError(
                    "live_session_invalid_port_position: positions must be a mapping "
                    "{body_id: (x, y, z)}"
                )
            for bid, p_raw in positions.items():
                if bid not in target_propulsion:
                    raise ConfigError(
                        f"live_session_invalid_port_position: unknown propulsion body_id {bid!r}"
                    )
                validated_pos[bid] = np.asarray(
                    _parse_vec3(p_raw, f"positions[{bid!r}]"), dtype=np.float64
                )

        if segment._propulsion_subsegments is not None:
            subsegments = segment._propulsion_subsegments
        elif has_div_at_end:
            # Segment had no propulsion attached during execution; propulsion was attached only
            # at/after the division at end_time and must not apply retroactively.
            subsegments = (
                _PropulsionSubSegment(
                    couplings=MappingProxyType({}),
                    delta_rotor_angle_rad=delta_theta_all,
                    dt=dt_seg,
                    end_propulsion=None,
                ),
            )
        else:
            subsegments = (
                _PropulsionSubSegment(
                    couplings=target_propulsion,
                    delta_rotor_angle_rad=delta_theta_all,
                    dt=dt_seg,
                    end_propulsion=segment.propulsion,
                ),
            )

        if end_boundary is not None and end_boundary.placements:
            recorded_daughters = {
                div.daughter_cell_id for sub in subsegments for div in sub.divisions
            }
            extra_end_placements = tuple(
                div
                for div in end_boundary.placements
                if div.daughter_cell_id not in recorded_daughters
            )
            if extra_end_placements:
                if subsegments:
                    subsegments = (
                        *subsegments[:-1],
                        replace(
                            subsegments[-1],
                            divisions=(*subsegments[-1].divisions, *extra_end_placements),
                        ),
                    )
                else:
                    subsegments = (
                        _PropulsionSubSegment(
                            couplings=MappingProxyType({}),
                            delta_rotor_angle_rad=np.zeros_like(delta_theta_all),
                            dt=0.0,
                            end_propulsion=None,
                            divisions=extra_end_placements,
                        ),
                    )

        all_bodies: list[str] = list(target_propulsion.keys())
        body_coupling_ref: dict[str, PropulsionCoupling] = dict(target_propulsion)
        for sub in subsegments:
            for bid, cpl in sub.couplings.items():
                if bid not in body_coupling_ref:
                    all_bodies.append(bid)
                    body_coupling_ref[bid] = cpl

        body_cell: dict[str, str | None] = {}
        body_port: dict[str, str | None] = {}
        cell_to_bodies: dict[str, list[str]] = {}
        for bid, cpl in body_coupling_ref.items():
            cid = self._rotor_to_cell_id.get(cpl.rotor_ids[0])
            body_cell[bid] = cid
            body_port[bid] = self._cell_to_port_id.get(cid) if cid is not None else None
            if cid is not None:
                cell_to_bodies.setdefault(cid, []).append(bid)

        born_cells: set[str] = {
            div.daughter_cell_id for sub in subsegments for div in sub.divisions
        }
        div_cells: set[str] = set()
        for sub in subsegments:
            for div in sub.divisions:
                div_cells.add(div.mother_cell_id)
                div_cells.add(div.daughter_cell_id)

        def _initial_port_pos(cid: str | None) -> np.ndarray:
            pid = self._cell_to_port_id.get(cid) if cid is not None else None
            if pid is not None:
                if start_ports is not None and (start_active is None or cid in start_active):
                    return np.asarray(start_ports.positions_m[pid], dtype=np.float64).copy()
                if base_port_map is not None:
                    return np.asarray(base_port_map[pid], dtype=np.float64).copy()
            return np.zeros((3,), dtype=np.float64)

        pos_body: dict[str, np.ndarray] = {}
        orient_body: dict[str, np.ndarray] = {}
        cell_pos: dict[str, np.ndarray] = {}
        cell_orient: dict[str, np.ndarray] = {}
        lab_disps: dict[str, np.ndarray] = {
            bid: np.zeros((3,), dtype=np.float64) for bid in all_bodies
        }
        body_disps: dict[str, np.ndarray] = {
            bid: np.zeros((3,), dtype=np.float64) for bid in all_bodies
        }
        body_rots: dict[str, np.ndarray] = {
            bid: np.zeros((3,), dtype=np.float64) for bid in all_bodies
        }
        last_sub_states: dict[str, BodyPropulsionState | None] = dict.fromkeys(all_bodies, None)
        last_sub_cpl: dict[str, PropulsionCoupling | None] = dict.fromkeys(all_bodies, None)

        for bid in all_bodies:
            cid = body_cell[bid]
            if bid in validated_pos:
                x0 = validated_pos[bid].copy()
            elif cid is not None and cid in born_cells:
                x0 = np.zeros((3,), dtype=np.float64)
            else:
                x0 = _initial_port_pos(cid)
            q0 = validated_q[bid].copy() if bid in validated_q else np.eye(3, dtype=np.float64)
            pos_body[bid] = x0
            orient_body[bid] = q0
            if cid is not None and (cid not in cell_pos or bid in validated_pos):
                cell_pos[cid] = x0
            if cid is not None and (cid not in cell_orient or bid in validated_q):
                cell_orient[cid] = q0

        for cid in div_cells:
            if cid not in cell_pos:
                cell_pos[cid] = _initial_port_pos(cid)
                cell_orient[cid] = np.eye(3, dtype=np.float64)

        n_subs = len(subsegments)
        for sub_idx, sub in enumerate(subsegments):
            for bid in all_bodies:
                cpl_k = sub.couplings.get(bid)
                if cpl_k is None:
                    last_sub_states[bid] = None
                    last_sub_cpl[bid] = None
                    continue
                r_indices = [self._rotor_index_by_id[rid] for rid in cpl_k.rotor_ids]
                dtheta_g = np.asarray(sub.delta_rotor_angle_rad[r_indices], dtype=np.float64)
                m_v, m_omega = cpl_k.propulsion_mobility()
                dx_k = m_v @ dtheta_g
                dphi_k = m_omega @ dtheta_g
                q_cur = orient_body[bid]
                q_mid = q_cur @ _rodrigues_so3(0.5 * dphi_k)
                q_next = q_cur @ _rodrigues_so3(dphi_k)
                dx_lab_k = q_mid @ dx_k
                pos_body[bid] = pos_body[bid] + dx_lab_k
                orient_body[bid] = q_next
                lab_disps[bid] = lab_disps[bid] + dx_lab_k
                body_disps[bid] = body_disps[bid] + dx_k
                body_rots[bid] = body_rots[bid] + dphi_k
                cid = body_cell[bid]
                if cid is not None:
                    cell_pos[cid] = pos_body[bid]
                    cell_orient[cid] = q_next
                if sub.end_propulsion is not None and bid in sub.end_propulsion:
                    last_sub_states[bid] = sub.end_propulsion[bid]
                    last_sub_cpl[bid] = cpl_k
                else:
                    last_sub_states[bid] = None
                    last_sub_cpl[bid] = None

            if sub.divisions:
                split_port_candidates: dict[str, np.ndarray] = {}
                split_cells_for_port: dict[str, str] = {}
                for div in sub.divisions:
                    m_cid = div.mother_cell_id
                    d_cid = div.daughter_cell_id
                    x_m = cell_pos[m_cid]
                    q_m = cell_orient[m_cid]
                    f = float(div.volume_fraction)
                    dl = float(div.separation_m)
                    e_m = np.asarray(div.separation_axis, dtype=np.float64)
                    x_m_new = x_m - (1.0 - f) * dl * e_m
                    x_d_new = x_m + f * dl * e_m
                    cell_pos[m_cid] = x_m_new
                    cell_pos[d_cid] = x_d_new
                    cell_orient[m_cid] = q_m.copy()
                    cell_orient[d_cid] = q_m.copy()
                    for bid_m in cell_to_bodies.get(m_cid, ()):
                        pos_body[bid_m] = x_m_new
                        orient_body[bid_m] = q_m.copy()
                    for bid_d in cell_to_bodies.get(d_cid, ()):
                        pos_body[bid_d] = x_d_new
                        orient_body[bid_d] = q_m.copy()
                    if self._has_continuum_field and sub_idx < n_subs - 1:
                        m_pid = self._cell_to_port_id.get(m_cid)
                        d_pid = self._cell_to_port_id.get(d_cid)
                        if m_pid is not None:
                            split_port_candidates[m_pid] = x_m_new
                            split_cells_for_port[m_pid] = m_cid
                        if d_pid is not None:
                            split_port_candidates[d_pid] = x_d_new
                            split_cells_for_port[d_pid] = d_cid
                if split_port_candidates:
                    mid_map = self._map_port_positions_with_base(
                        split_port_candidates,
                        base_positions=base_port_map,
                        boundary_mode=boundary_mode,
                        wall_margin_m=wall_margin_m,
                    )
                    for pid_s, cid_s in split_cells_for_port.items():
                        mapped_arr = np.asarray(mid_map.positions_m[pid_s], dtype=np.float64)
                        cell_pos[cid_s] = mapped_arr
                        for bid_s in cell_to_bodies.get(cid_s, ()):
                            pos_body[bid_s] = mapped_arr

        raw_positions: dict[str, np.ndarray] = {}
        new_orientations: dict[str, np.ndarray] = {}
        port_candidates: dict[str, np.ndarray] = {}
        for bid in target_propulsion:
            raw_positions[bid] = pos_body[bid]
            new_orientations[bid] = orient_body[bid]
            if self._has_continuum_field and body_port[bid] is not None:
                port_candidates[body_port[bid]] = pos_body[bid]

        port_mapping = (
            self._map_port_positions_with_base(
                port_candidates,
                base_positions=base_port_map,
                boundary_mode=boundary_mode,
                wall_margin_m=wall_margin_m,
            )
            if port_candidates
            else None
        )

        end_body_states: dict[str, BodyPropulsionState | None] = {}
        end_bnd_prop = end_boundary.end_propulsion if end_boundary is not None else None
        for bid, cpl in target_propulsion.items():
            if end_bnd_prop is not None and bid in end_bnd_prop:
                end_body_states[bid] = end_bnd_prop[bid]
            elif (
                not has_div_at_end
                and last_sub_states[bid] is not None
                and last_sub_cpl[bid] == cpl
            ):
                end_body_states[bid] = last_sub_states[bid]
            else:
                end_body_states[bid] = None

        fallback_states: Mapping[str, BodyPropulsionState] = MappingProxyType({})
        if any(st is None for st in end_body_states.values()):
            has_pending_div = self._has_moving_slot_division and bool(
                self._pending_division_events(t_end)
            )
            eval_state = (
                self._preview_state_with_pending_divisions()
                if has_pending_div and at_current_time
                else segment.checkpoint.state
            )
            omega_fb = self._instantaneous_omega(eval_state, t_end)
            fallback_states = self._build_propulsion_states(
                omega_fb,
                orientations=new_orientations if orientations is not None else None,
                state=eval_state,
                propulsion=target_propulsion,
            )

        out: dict[str, BodyPropulsionStep] = {}
        for bid in target_propulsion:
            pid = body_port[bid]
            if port_mapping is not None and pid is not None:
                mapped_p = _readonly_copy(port_mapping.positions_m[pid], dtype=np.float64)
            else:
                mapped_p = _readonly_copy(raw_positions[bid], dtype=np.float64)

            disp_ro = _readonly_copy(body_disps[bid], dtype=np.float64)
            rot_ro = _readonly_copy(body_rots[bid], dtype=np.float64)
            if dt_seg > 0.0:
                mean_v = _readonly_copy(body_disps[bid] / dt_seg, dtype=np.float64)
                mean_w = _readonly_copy(body_rots[bid] / dt_seg, dtype=np.float64)
            else:
                mean_v = _readonly_copy(np.zeros((3,), dtype=np.float64), dtype=np.float64)
                mean_w = _readonly_copy(np.zeros((3,), dtype=np.float64), dtype=np.float64)

            sub_st = end_body_states[bid]
            if sub_st is not None:
                v_body_end = np.asarray(sub_st.linear_velocity_m_per_s, dtype=np.float64)
                w_body_end = np.asarray(sub_st.angular_velocity_rad_per_s, dtype=np.float64)
                if orientations is not None:
                    q_end = new_orientations[bid]
                    lin_vel = _readonly_copy(q_end @ v_body_end, dtype=np.float64)
                    ang_vel = _readonly_copy(q_end @ w_body_end, dtype=np.float64)
                    frame: Literal["body", "lab"] = "lab"
                else:
                    lin_vel = _readonly_copy(v_body_end, dtype=np.float64)
                    ang_vel = _readonly_copy(w_body_end, dtype=np.float64)
                    frame = "body"
                prop_state = BodyPropulsionState(
                    body_id=bid,
                    rotor_ids=sub_st.rotor_ids,
                    frame=frame,
                    rotor_speed_rad_s=sub_st.rotor_speed_rad_s,
                    linear_velocity_m_per_s=lin_vel,
                    angular_velocity_rad_per_s=ang_vel,
                    body_frame_integrated_displacement_m=disp_ro,
                    body_frame_integrated_rotation_rad=rot_ro,
                    body_frame_mean_linear_velocity_m_per_s=mean_v,
                    body_frame_mean_angular_velocity_rad_per_s=mean_w,
                    total_viscous_power_pJ_s=sub_st.total_viscous_power_pJ_s,
                )
            else:
                fb_st = fallback_states[bid]
                prop_state = replace(
                    fb_st,
                    body_frame_integrated_displacement_m=disp_ro,
                    body_frame_integrated_rotation_rad=rot_ro,
                    body_frame_mean_linear_velocity_m_per_s=mean_v,
                    body_frame_mean_angular_velocity_rad_per_s=mean_w,
                )

            out[bid] = BodyPropulsionStep(
                body_id=bid,
                rotor_ids=prop_state.rotor_ids,
                position_m=mapped_p,
                raw_position_m=_readonly_copy(raw_positions[bid], dtype=np.float64),
                orientation=_readonly_copy(new_orientations[bid], dtype=np.float64),
                displacement_lab_m=_readonly_copy(lab_disps[bid], dtype=np.float64),
                rotation_body_rad=rot_ro,
                propulsion_state=prop_state,
                mapping=port_mapping,
            )
        return MappingProxyType(out)

    # ------------------------------------------------------------------ FR-84 / FR-85 export & snapshots

    def export_continuum_trajectories(self) -> dict[str, list[dict[str, Any]]]:
        """Export the realized continuum-field port trajectories in standard FR-84 JSON-serializable
        schema, preserving any original piecewise-linear prescribed prefix waypoints verbatim and
        appending an exact integer-step hold-waypoint live suffix (Adviser Amendment 1)."""
        self._require_continuum_field()
        assert self._field_decl is not None and self._exchange_interval_steps is not None

        if not self._live_ports:
            return {
                pid: [
                    {"time": float(wp.time), "position_m": [float(c) for c in wp.position_m]}
                    for wp in self._orig_port_waypoints[pid]
                ]
                for pid in self._port_ids
            }

        k_exch = self._exchange_interval_steps
        dt = self.dt
        out: dict[str, list[dict[str, Any]]] = {}

        for pid in self._port_ids:
            wps: list[tuple[int, float, tuple[float, float, float]]] = list(
                self._prefix_waypoints[pid]
            )
            orig_wps = self._orig_port_waypoints[pid]
            for snap in self._live_port_updates:
                step_b = int(snap.step_index)
                pos_b = snap.positions_m[pid]
                step_a, _, pos_a = wps[-1]
                if step_b == step_a:
                    if pos_b == pos_a:
                        continue
                    # Overriding the final prefix waypoint directly at start_step == step_a:
                    # materialize exact historical exchange samples strictly inside (step_prev, step_b)
                    # so earlier piecewise-linear samples remain 0-ULP unchanged, with a zero-velocity
                    # hold at step_b - 1 when K_exch >= 2.
                    wps.pop()
                    if wps:
                        step_prev = wps[-1][0]
                        first_exch = ((step_prev // k_exch) + 1) * k_exch
                        for step_s in range(first_exch, step_b, k_exch):
                            pos_s = _eval_waypoints_at_step(orig_wps, step_s, dt)
                            wps.append((step_s, float(step_s) * dt, pos_s))
                            if k_exch >= 2 and step_s + k_exch - 1 < step_b:
                                hold_s = step_s + k_exch - 1
                                wps.append((hold_s, float(hold_s) * dt, pos_s))
                        if step_b - 1 > wps[-1][0]:
                            wps.append((step_b - 1, float(step_b - 1) * dt, wps[-1][2]))
                    wps.append((step_b, float(step_b) * dt, pos_b))
                else:
                    if pos_b == pos_a:
                        continue
                    # Emit a hold waypoint at step_b - 1 whenever step_b - 1 > step_a (always true
                    # for K_exch >= 2 and for multi-step holds at K_exch == 1) so every live
                    # exchange boundary runs with field_port_velocity_m_per_s == (0, 0, 0)
                    # identically—matching LiveMotorSession to 0 ULP with zero XLA FMA drift.
                    step_hold = step_b - 1
                    if step_hold > step_a:
                        wps.append((step_hold, float(step_hold) * dt, pos_a))
                    elif step_hold == step_a and wps[-1][1] != float(step_a) * dt:
                        # K_exch == 1 consecutive update where prefix ended on a 1-ULP decimal
                        # literal: pin step_a to exact float(step_a)*dt so t_k - t0 == 0.0.
                        wps.pop()
                        if wps:
                            step_prev = wps[-1][0]
                            first_exch = ((step_prev // k_exch) + 1) * k_exch
                            for step_s in range(first_exch, step_a, k_exch):
                                pos_s = _eval_waypoints_at_step(orig_wps, step_s, dt)
                                wps.append((step_s, float(step_s) * dt, pos_s))
                        wps.append((step_a, float(step_a) * dt, pos_a))
                    wps.append((step_b, float(step_b) * dt, pos_b))

            out[pid] = [
                {"time": float(t_val), "position_m": [_norm_zero(c) for c in pos]}
                for _, t_val, pos in wps
            ]
        return out

    def export_fr85_controls(self, *, include_inspection_marks: bool = False) -> dict[str, Any]:
        """Export the realized live control history in standard FR-85 JSON-serializable schema."""
        history = self._control_history
        rotors = self._declaration.rotors
        couplings = self._declaration.couplings

        emit_dir_flag = self._declaration.scheduled_direction
        emit_drag_flag = self._declaration.scheduled_drag
        emit_res_flag = self._declaration.scheduled_resistance

        rc_entries: list[dict[str, Any]] = []
        rc_by_id: dict[str, dict[str, Any]] = {}

        for r in rotors:
            entry: dict[str, Any] = {}
            if r.external_source is not None and any(s.torque[r.id] != 0.0 for s in history):
                pts_t: list[tuple[float, float]] = [(history[0].time, history[0].torque[r.id])]
                for s in history[1:]:
                    val = s.torque[r.id]
                    if val != pts_t[-1][1]:
                        pts_t.append((s.time, val))
                entry["torque"] = [
                    {"time": float(t), transporter.TORQUE_VALUE: float(v)} for t, v in pts_t
                ]
            if any(s.locked[r.id] != 0 for s in history):
                pts_l: list[tuple[float, int]] = [(history[0].time, history[0].locked[r.id])]
                for s in history[1:]:
                    val = s.locked[r.id]
                    if val != pts_l[-1][1]:
                        pts_l.append((s.time, val))
                entry["lock"] = [
                    {"time": float(t), transporter.LOCK_VALUE: int(v)} for t, v in pts_l
                ]
            if emit_dir_flag and r.turned:
                pts_d: list[tuple[float, int]] = [(history[0].time, history[0].directions[r.id])]
                for s in history[1:]:
                    val = s.directions[r.id]
                    if val != pts_d[-1][1]:
                        pts_d.append((s.time, val))
                entry["direction"] = [
                    {"time": float(t), transporter.DIRECTION_VALUE: int(v)} for t, v in pts_d
                ]
            if emit_drag_flag and r.id in self._live_drag_ids:
                pts_g: list[tuple[float, float]] = [(history[0].time, history[0].drag[r.id])]
                for s in history[1:]:
                    val = s.drag[r.id]
                    if val != pts_g[-1][1]:
                        pts_g.append((s.time, val))
                entry["drag"] = [
                    {"time": float(t), transporter.DRAG_VALUE: float(v)} for t, v in pts_g
                ]
            if entry:
                full = {"rotor_id": r.id, **entry}
                rc_entries.append(full)
                rc_by_id[r.id] = full

        rcc_entries: list[dict[str, Any]] = []
        if emit_res_flag and couplings:
            for c in couplings:
                pts_r: list[tuple[float, tuple[tuple[float, ...], ...]]] = [
                    (history[0].time, history[0].coupling_resistance[c.id])
                ]
                for s in history[1:]:
                    mat = s.coupling_resistance[c.id]
                    if mat != pts_r[-1][1]:
                        pts_r.append((s.time, mat))
                rcc_entries.append(
                    {
                        "coupling_id": c.id,
                        "per": c.resistance_per,
                        "resistance": [
                            {"time": float(t), "matrix": [list(row) for row in mat]}
                            for t, mat in pts_r
                        ],
                    }
                )

        if include_inspection_marks and len(history) > 1:
            emitted_times: set[float] = {0.0}
            for entry in rc_entries:
                for key in ("torque", "lock", "direction", "drag"):
                    for pt in entry.get(key, ()):
                        emitted_times.add(float(pt["time"]))
            for entry in rcc_entries:
                for pt in entry.get("resistance", ()):
                    emitted_times.add(float(pt["time"]))

            missing_snaps = [s for s in history[1:] if float(s.time) not in emitted_times]
            if missing_snaps:
                # Inject hold points on one already-emitted channel (falling back to lock on
                # rotors[0], which never changes ScheduledRotorEntry flags).
                injected = False
                for entry in rc_entries:
                    rid = entry["rotor_id"]
                    if "direction" in entry:
                        pts = {float(p["time"]): p[transporter.DIRECTION_VALUE] for p in entry["direction"]}
                        for s in missing_snaps:
                            pts[float(s.time)] = int(s.directions[rid])
                        entry["direction"] = [
                            {"time": t, transporter.DIRECTION_VALUE: int(pts[t])}
                            for t in sorted(pts)
                        ]
                        injected = True
                        break
                    if "drag" in entry:
                        pts_f = {float(p["time"]): p[transporter.DRAG_VALUE] for p in entry["drag"]}
                        for s in missing_snaps:
                            pts_f[float(s.time)] = float(s.drag[rid])
                        entry["drag"] = [
                            {"time": t, transporter.DRAG_VALUE: float(pts_f[t])}
                            for t in sorted(pts_f)
                        ]
                        injected = True
                        break
                if not injected and rcc_entries:
                    entry = rcc_entries[0]
                    cid = entry["coupling_id"]
                    pts_m = {float(p["time"]): p["matrix"] for p in entry["resistance"]}
                    for s in missing_snaps:
                        pts_m[float(s.time)] = [list(row) for row in s.coupling_resistance[cid]]
                    entry["resistance"] = [
                        {"time": t, "matrix": pts_m[t]} for t in sorted(pts_m)
                    ]
                    injected = True
                if not injected:
                    r0 = rotors[0]
                    entry = rc_by_id.get(r0.id)
                    if entry is None:
                        entry = {"rotor_id": r0.id}
                        rc_entries.insert(0, entry)
                    pts_l_map = {
                        float(p["time"]): int(p[transporter.LOCK_VALUE])
                        for p in entry.get("lock", ({"time": 0.0, transporter.LOCK_VALUE: int(history[0].locked[r0.id])},))
                    }
                    for s in missing_snaps:
                        pts_l_map[float(s.time)] = int(s.locked[r0.id])
                    entry["lock"] = [
                        {"time": t, transporter.LOCK_VALUE: int(pts_l_map[t])}
                        for t in sorted(pts_l_map)
                    ]

        out: dict[str, Any] = {}
        if rc_entries:
            out[transporter.ROTOR_SCHEDULE_KEY] = rc_entries
        if rcc_entries:
            out[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = rcc_entries
        return out

    def export_growth_controls(self) -> list[dict[str, Any]]:
        """Export realized live cell-growth rate history in standard `growth_controls` schema."""
        if not self._has_cell_growth or self._growth_decl is None:
            raise ConfigError(
                f"live_session_capability_unavailable: export_growth_controls requires {growth_op_mod.LAW_ID}"
            )
        if not self._live_growth:
            assert self._growth_schedule is not None
            return growth_op_mod.controls_to_dict(self._growth_schedule)[growth_op_mod.CONTROLS_KEY]
        out: list[dict[str, Any]] = []
        history = self._growth_history
        for cell_decl in self._growth_decl.cells:
            cid = cell_decl.cell_id
            pts: list[tuple[float, float, float]] = [
                (
                    float(history[0].time),
                    float(history[0].volume_rates_pL_per_s[cid]),
                    float(history[0].area_rates_m2_per_s[cid]),
                )
            ]
            for snap in history[1:]:
                vr = float(snap.volume_rates_pL_per_s[cid])
                ar = float(snap.area_rates_m2_per_s[cid])
                if vr != pts[-1][1] or ar != pts[-1][2]:
                    pts.append((float(snap.time), vr, ar))
            sched_rows: list[dict[str, Any]] = []
            for t_val, vr, ar in pts:
                row: dict[str, Any] = {"time": t_val, "volume_rate_pL_per_s": vr}
                if cell_decl.area_coupling == growth_op_mod.AREA_COUPLING_EXPLICIT and ar != 0.0:
                    row["area_rate_m2_per_s"] = ar
                sched_rows.append(row)
            out.append({"cell_id": cid, "schedule": sched_rows})
        return out

    def export_division_events(self, *, before_time: float | None = None) -> list[dict[str, Any]]:
        """Export realized live moving-slot division events in standard `moving_slot_division_events`
        JSON-serializable schema."""
        if not self._has_moving_slot_division or self._division_decl is None:
            raise ConfigError(
                f"live_session_capability_unavailable: export_division_events requires {msd_op.LAW_ID}"
            )
        if not self._live_division:
            assert self._division_schedule is not None
            raw_list = [
                ev
                for ev in self._division_schedule
                if before_time is None
                or (ev.time < before_time and not clock_instants.same_instant(ev.time, before_time))
            ]
            return msd_op.events_to_dict(tuple(raw_list))[msd_op.EVENTS_KEY]
        raw_events = tuple(
            msd_op.DivisionEvent(
                time=float(ev.time),
                mother=ev.mother_cell_id,
                daughter=ev.daughter_cell_id,
                volume_fraction=float(ev.volume_fraction),
                area_fraction=float(ev.area_fraction),
                rotor_fraction=float(ev.rotor_fraction),
                explicit_area_fraction=(ev.area_fraction != ev.volume_fraction),
                explicit_rotor_fraction=(ev.rotor_fraction != ev.area_fraction),
            )
            for ev in self._division_events
            if before_time is None
            or (ev.time < before_time and not clock_instants.same_instant(ev.time, before_time))
        )
        return msd_op.events_to_dict(raw_events)[msd_op.EVENTS_KEY]

    def _build_lineage_tables(
        self, *, end_time: float | None = None
    ) -> tuple[
        list[rel.Life],
        list[rel.Event],
        list[rel.Node],
        list[rel.Source],
        list[rel.Edge],
        list[dict[str, str]],
    ]:
        """Deterministically construct `cells.relations@2` tables from founders and realized
        division events using `cells.records.relations.Keys` (aligned with FR-73 `size_division.py`)."""
        keys = rel.Keys()
        dormant_set = set(self._dormant_cell_ids)
        occupant: dict[str, dict[str, Any]] = {}
        for cid in self._cell_ids:
            if cid not in dormant_set:
                k_int, s_lin = keys.open()
                carr = _lineage_carrier_id(k_int)
                occupant[cid] = dict(
                    id=carr,
                    key=k_int,
                    lineage=s_lin,
                    birth_time=0.0,
                    birth_kind="founder",
                    generation=0,
                    root=carr,
                    slot=rel.entity_id("slot", cid),
                    parent="",
                    share=math.nan,
                    birth_event="",
                )

        ordered = sorted(
            self._division_events,
            key=lambda e: (float(e.time), self._dormant_pos_by_id[e.daughter_cell_id]),
        )
        lives: list[rel.Life] = []
        events: list[rel.Event] = []
        edges: list[rel.Edge] = []
        slot_continuations: list[dict[str, str]] = []

        for ev in ordered:
            parent = occupant[ev.mother_cell_id]
            ev_id = _lineage_event_id(parent["key"])
            t_ev = float(ev.time)
            lives.append(
                rel.Life(
                    id=parent["id"],
                    key=parent["key"],
                    lineage=parent["lineage"],
                    birth_time=parent["birth_time"],
                    birth_kind=parent["birth_kind"],
                    end_time=t_ev,
                    end_reason="divided",
                    generation=parent["generation"],
                    root=parent["root"],
                    declared_by=msd_op.LAW_ID,
                    slot=parent["slot"],
                    parent=parent["parent"],
                    share=parent["share"],
                    donor="",
                    predecessor="",
                    birth_event=parent["birth_event"],
                    end_event=ev_id,
                )
            )
            (k1, lin1), (k2, lin2) = keys.split(parent["lineage"], [True, True], continues=0)
            d1_id = _lineage_carrier_id(k1)
            d2_id = _lineage_carrier_id(k2)
            m_slot = rel.entity_id("slot", ev.mother_cell_id)
            d_slot = rel.entity_id("slot", ev.daughter_cell_id)
            occupant[ev.mother_cell_id] = dict(
                id=d1_id,
                key=k1,
                lineage=lin1,
                birth_time=t_ev,
                birth_kind="division",
                generation=parent["generation"] + 1,
                root=parent["root"],
                slot=m_slot,
                parent=parent["id"],
                share=float(ev.volume_fraction),
                birth_event=ev_id,
            )
            occupant[ev.daughter_cell_id] = dict(
                id=d2_id,
                key=k2,
                lineage=lin2,
                birth_time=t_ev,
                birth_kind="division",
                generation=parent["generation"] + 1,
                root=parent["root"],
                slot=d_slot,
                parent=parent["id"],
                share=float(1.0 - ev.volume_fraction),
                birth_event=ev_id,
            )
            events.append(
                rel.Event(
                    id=ev_id,
                    time=t_ev,
                    kind="division",
                    by=msd_op.LAW_ID,
                    scheduled=not self._live_division,
                    step=int(ev.step_index),
                    at=parent["id"],
                    source=_UNMODELLED_AGENT_SOURCE,
                )
            )
            edges.append(
                rel.Edge(
                    relation="supplies",
                    from_=_UNMODELLED_AGENT_SOURCE,
                    to=parent["id"],
                    declared_by=msd_op.LAW_ID,
                    event=ev_id,
                    time_from=t_ev,
                    time_to=t_ev,
                    weight_record="division_split_work_pJ",
                    weight_index=str(int(ev.mother_slot_index)),
                    mode="event",
                )
            )
            slot_continuations.append(
                {
                    "slot": m_slot,
                    "parent": parent["id"],
                    "daughter": d1_id,
                    "event": ev_id,
                }
            )

        t_end = (
            max([float(self.time), *(float(e.time) for e in ordered)])
            if end_time is None
            else float(end_time)
        )
        for live in occupant.values():
            lives.append(
                rel.Life(
                    id=live["id"],
                    key=live["key"],
                    lineage=live["lineage"],
                    birth_time=live["birth_time"],
                    birth_kind=live["birth_kind"],
                    end_time=t_end,
                    end_reason="censored",
                    generation=live["generation"],
                    root=live["root"],
                    declared_by=msd_op.LAW_ID,
                    slot=live["slot"],
                    parent=live["parent"],
                    share=live["share"],
                    donor="",
                    predecessor="",
                    birth_event=live["birth_event"],
                    end_event="",
                )
            )

        nodes = [
            rel.Node(rel.entity_id("slot", cid), "slot", composite_spec.MODEL_ID)
            for cid in self._cell_ids
        ]
        sources = [
            rel.Source(
                _UNMODELLED_AGENT_SOURCE,
                "unmodelled",
                "energy",
                msd_op.LAW_ID,
                payer_of="division_split_work_pJ",
            )
        ]
        return lives, events, nodes, sources, edges, slot_continuations

    def _build_division_record_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Build monotonic `(times, division_split_work_pJ)` rows satisfying `relations.EVENT_ROWS`
        for every realized division event."""
        cur_work = np.asarray(self._checkpoint.state.division_split_work_pJ, dtype=np.float64)
        cap = int(cur_work.shape[0])
        div_times: list[float] = []
        for t_ev in sorted(float(ev.time) for ev in self._division_events):
            if not any(clock_instants.same_instant(t_ev, prev) for prev in div_times):
                div_times.append(t_ev)
        t_end = max([float(self.time), *div_times])

        missing_fired_times = [
            t_d
            for t_d in div_times
            if self._find_division_work_row_key(t_d) is None
            and t_d < float(self.time)
            and not clock_instants.same_instant(t_d, float(self.time))
        ]
        if len(missing_fired_times) > 1:
            t_last_missing = missing_fired_times[-1]
            later_known_keys = [
                k
                for t_d in div_times
                if t_d > t_last_missing
                and not clock_instants.same_instant(t_d, t_last_missing)
                and (k := self._find_division_work_row_key(t_d)) is not None
            ]
            unaccounted_work = (
                np.asarray(self._division_work_rows[later_known_keys[0]][0], dtype=np.float64)
                if later_known_keys
                else cur_work
            )
            if bool(np.any(unaccounted_work != 0.0)):
                raise ConfigError(
                    "live_session_division_work_history_unavailable: cannot reconstruct per-event "
                    f"division_split_work_pJ rows for {len(missing_fired_times)} historical "
                    "division instants without live_division_meta.json while cumulative split "
                    "work is non-zero"
                )

        times_list: list[float] = [0.0]
        work_list: list[np.ndarray] = [np.zeros((cap,), dtype=np.float64)]
        running_w = np.zeros((cap,), dtype=np.float64)

        for idx_t, t_d in enumerate(div_times):
            work_key = self._find_division_work_row_key(t_d)
            if work_key is not None:
                w_pre, w_post = self._division_work_rows[work_key]
                w_pre_arr = np.asarray(w_pre, dtype=np.float64)
                w_post_arr = np.asarray(w_post, dtype=np.float64)
            else:
                w_pre_arr = running_w.copy()
                w_post_arr = (
                    cur_work.copy() if idx_t == len(div_times) - 1 else running_w.copy()
                )
            times_list.append(t_d)
            work_list.append(w_pre_arr)
            times_list.append(t_d)
            work_list.append(w_post_arr)
            running_w = w_post_arr

        if not div_times or t_end > times_list[-1]:
            times_list.append(t_end)
            work_list.append(cur_work.copy())

        return (
            np.asarray(times_list, dtype=np.float64),
            np.stack(work_list, axis=0).astype(np.float64),
        )

    def write_relations(self, directory: str | Path) -> dict[str, Any]:
        """Export deterministic `cells.relations@2` lineage, events, unmodelled-agent split-work
        records (`division_records.npz`), and session termination status (`session_status.json`)
        into `directory`, validated through `cells.records.relations.write(..., version='cells.relations@2')`."""
        self._require_open()
        if not self._has_moving_slot_division or self._division_decl is None:
            raise ConfigError(
                f"live_session_capability_unavailable: write_relations requires {msd_op.LAW_ID}"
            )
        target = Path(directory)
        for existing_name in (rel.ARRAYS, rel.DESCRIPTOR, _DIVISION_RECORDS_FILE, _RELATIONS_STATUS_FILE):
            if (target / existing_name).exists():
                raise rel.RelationsRefused(
                    f"nothing is written: {target / existing_name} exists"
                )

        lives, events, nodes, sources, edges, slot_continuations = self._build_lineage_tables()
        times_arr, work_arr = self._build_division_record_arrays()
        stop_arg = (
            {"step_index": int(self.step_index), "time": float(self.time)}
            if self._incomplete_reason is not None
            else None
        )
        world_q = rel.qualifier(self._origin_fingerprint, start="fresh", stop=stop_arg)
        prelim_records = {
            "division_split_work_pJ": {
                "array": "division_split_work_pJ",
                "times": "times",
                "kind": "cumulative",
                "shape": [int(work_arr.shape[0]), int(work_arr.shape[1])],
                "files": [
                    {"file": _DIVISION_RECORDS_FILE, "rows": [0, int(work_arr.shape[0])]}
                ],
            }
        }
        # Validate in memory first so nothing is written on refusal.
        rel.tables(
            world=world_q,
            lives=lives,
            events=events,
            nodes=nodes,
            sources=sources,
            edges=edges,
            records=prelim_records,
            version=rel.FORMAT_V2,
        )

        target.mkdir(parents=True, exist_ok=True)
        np.savez(
            target / _DIVISION_RECORDS_FILE,
            times=times_arr,
            division_split_work_pJ=work_arr,
        )
        records = rel.records_in(
            target,
            [_DIVISION_RECORDS_FILE],
            {"division_split_work_pJ": "cumulative"},
            times="times",
        )
        descriptor = rel.write(
            target,
            world=world_q,
            lives=lives,
            events=events,
            nodes=nodes,
            sources=sources,
            edges=edges,
            records=records,
            version=rel.FORMAT_V2,
        )
        status_payload = {
            "format": rel.FORMAT_V2,
            "world": world_q,
            "status": self.status,
            "incomplete_reason": self._incomplete_reason,
            "incomplete_detail": self._incomplete_detail,
            "step_index": int(self.step_index),
            "time": float(self.time),
            "active_cell_ids": list(self.active_cell_ids),
            "dormant_cell_ids": list(self.dormant_cell_ids),
            "division_count": len(self._division_events),
            "slot_continuations": slot_continuations,
        }
        (target / _RELATIONS_STATUS_FILE).write_text(
            json.dumps(status_payload, indent=2, sort_keys=True) + "\n"
        )
        return descriptor

    def export_replay_spec(
        self,
        *,
        end_time: float | None = None,
        exact_grid: bool = True,
        observation_times: Sequence[float] | None = None,
    ) -> SimulationSpec:
        """Return a validated offline FR-85 `SimulationSpec` reproducing this session."""
        if end_time is None:
            target_end = self.time if self.time > 0.0 else self.end_time
        else:
            target_end = _positive_real(end_time, "end_time", prefix="live_session_invalid_time")
            if target_end < self.time and not clock_instants.same_instant(target_end, self.time):
                raise ConfigError(
                    f"live_session_invalid_time: replay end_time={target_end!r} s cannot be "
                    f"earlier than current session time {self.time!r} s"
                )
            if target_end > self.end_time and not clock_instants.same_instant(
                target_end, self.end_time
            ):
                raise ConfigError(
                    f"live_session_invalid_time: replay end_time={target_end!r} s exceeds "
                    f"declared horizon {self.end_time!r} s"
                )
            if clock_instants.same_instant(target_end, self.time):
                target_end = self.time
            elif clock_instants.same_instant(target_end, self.end_time):
                target_end = self.end_time

        raw = copy.deepcopy(self._base_spec.to_dict())
        exp = raw["experiment"]
        exp["end_time"] = float(target_end)

        exported = self.export_fr85_controls(include_inspection_marks=exact_grid)
        if transporter.ROTOR_SCHEDULE_KEY in exported:
            exp[transporter.ROTOR_SCHEDULE_KEY] = exported[transporter.ROTOR_SCHEDULE_KEY]
        else:
            exp.pop(transporter.ROTOR_SCHEDULE_KEY, None)
        if transporter.ROTOR_COUPLING_SCHEDULE_KEY in exported:
            exp[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = exported[
                transporter.ROTOR_COUPLING_SCHEDULE_KEY
            ]
        else:
            exp.pop(transporter.ROTOR_COUPLING_SCHEDULE_KEY, None)
        if self._live_ports:
            exp[cfe.TRAJECTORIES_KEY] = self.export_continuum_trajectories()
        if self._live_growth:
            exp[growth_op_mod.CONTROLS_KEY] = self.export_growth_controls()
        if self._live_division:
            exp[msd_op.EVENTS_KEY] = self.export_division_events(before_time=target_end)

        if observation_times is None:
            filtered = [float(t) for t in exp.get("observation_times", ()) if float(t) <= target_end]
            exp["observation_times"] = filtered if filtered else [0.0]
        else:
            exp["observation_times"] = [
                _finite_real(t, "observation_time", prefix="live_session_invalid_time")
                for t in observation_times
            ]

        try:
            return parse_spec(raw)
        except ConfigError as exc:
            if target_end < self.end_time:
                raise ConfigError(
                    f"{exc} (hint: pass end_time=session.end_time when non-rotor operators "
                    "declare events after the current session time)"
                ) from exc
            raise

    def save_snapshot(self, directory: str | Path) -> Path:
        """Write a standard `cells_complete_numerical_checkpoint` (schema v1) preserving full
        horizon, realized off-grid boundaries, active right-continuous live rotor controls,
        prescribed-prefix + live-suffix continuum port trajectories, live growth rates, and
        realized moving-slot division events.

        Persistence contract: standard schema-v1 `save_snapshot` / `load_snapshot` reproduces
        bitwise-identical (0-ULP) numerical continuation under identical subsequent inputs;
        autonomous closed-loop restart additionally requires the caller to persist and restore
        external rigid-body pose/orientation, controller memory/RNG, and runtime propulsion
        bindings / host boundary counters (`load_snapshot(..., propulsion=...)`).
        """
        self._require_open()
        snap_spec = self.export_replay_spec(end_time=self.end_time, exact_grid=True)
        ckpt = replace(
            self._checkpoint,
            event_index=schedule.event_index(snap_spec, self._checkpoint.time),
        )
        out_path = records_io.write_snapshot(directory, snap_spec, ckpt)
        if self._has_moving_slot_division:
            meta = {
                "schema_version": 1,
                "origin_fingerprint": self._origin_fingerprint,
                "status": self.status,
                "incomplete_reason": self._incomplete_reason,
                "incomplete_detail": self._incomplete_detail,
                "step_index": int(self.step_index),
                "time": float(self.time),
                "division_work_rows": [
                    {
                        "time": float(t_k),
                        "pre_pJ": [float(v) for v in pair[0]],
                        "post_pJ": [float(v) for v in pair[1]],
                    }
                    for t_k, pair in sorted(self._division_work_rows.items())
                ],
                "division_events_meta": [
                    {
                        "daughter_cell_id": ev.daughter_cell_id,
                        "step_index": int(ev.step_index),
                        "split_work_pJ": float(ev.split_work_pJ),
                        "mother_position_m": (
                            [float(c) for c in ev.mother_position_m]
                            if ev.mother_position_m is not None
                            else None
                        ),
                        "daughter_position_m": (
                            [float(c) for c in ev.daughter_position_m]
                            if ev.daughter_position_m is not None
                            else None
                        ),
                    }
                    for ev in self._division_events
                ],
            }
            (out_path / _DIVISION_META_FILE).write_text(
                json.dumps(meta, indent=2, sort_keys=True) + "\n"
            )
        return out_path

    @classmethod
    def load_snapshot(
        cls,
        directory: str | Path,
        *,
        policy: WindowPolicy = DEFAULT_POLICY,
        live_ports: bool | Literal["auto"] = "auto",
        live_growth: bool | Literal["auto"] = "auto",
        live_division: bool | Literal["auto"] = "auto",
        propulsion: Mapping[str, PropulsionCoupling] | None = None,
    ) -> LiveMotorSession:
        """Restore a `LiveMotorSession` from a standard schema-v1 snapshot directory (no D239
        `continuity=` bypass).

        Persistence contract: reproduces bitwise-identical (0-ULP) numerical continuation under
        identical subsequent control/position/division inputs, reconstructing active slots directly
        from `saved.checkpoint.state.division_active_cell_mask` and restoring realized division
        events, lineage, and termination status. Re-pass `propulsion=...` when body-velocity
        readouts are needed after restart; caller-owned pose/orientation, controller memory/RNG,
        and host wrap/reflection counters are not persisted in schema-v1 `manifest.json`.
        """
        saved = records_io.load_snapshot(directory)
        declaration = _extract_rotor_declaration(saved.spec)
        meta_path = Path(directory) / _DIVISION_META_FILE
        parsed_meta: tuple[
            str,
            str,
            str | None,
            dict[str, Any] | None,
            dict[float, tuple[np.ndarray, np.ndarray]],
            dict[
                str,
                tuple[
                    int,
                    float,
                    tuple[float, float, float] | None,
                    tuple[float, float, float] | None,
                ],
            ],
        ] | None = None
        if _extract_moving_slot_division(saved.spec) is not None and meta_path.exists():
            meta_prefix = "live_session_invalid_snapshot_meta"
            if not meta_path.is_file():
                raise ConfigError(
                    f"{meta_prefix}: {_DIVISION_META_FILE} exists but is not a regular file"
                )

            def _reject_nonfinite_json_const(token: str) -> Any:
                raise ConfigError(
                    f"{meta_prefix}: non-finite JSON constant {token!r} in {_DIVISION_META_FILE}"
                )

            try:
                raw_text = meta_path.read_text(encoding="utf-8")
                meta = json.loads(raw_text, parse_constant=_reject_nonfinite_json_const)
            except ConfigError:
                raise
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ConfigError(
                    f"{meta_prefix}: malformed {_DIVISION_META_FILE}: {exc}"
                ) from exc

            if not isinstance(meta, dict):
                raise ConfigError(
                    f"{meta_prefix}: {_DIVISION_META_FILE} must decode to a JSON object"
                )
            expected_top_keys = frozenset(
                (
                    "schema_version",
                    "origin_fingerprint",
                    "status",
                    "incomplete_reason",
                    "incomplete_detail",
                    "step_index",
                    "time",
                    "division_work_rows",
                    "division_events_meta",
                )
            )
            meta_keys = frozenset(meta.keys())
            if meta_keys != expected_top_keys:
                missing = sorted(expected_top_keys - meta_keys)
                extra = sorted(meta_keys - expected_top_keys)
                raise ConfigError(
                    f"{meta_prefix}: {_DIVISION_META_FILE} key mismatch "
                    f"(missing={missing!r}, extra={extra!r})"
                )

            schema_ver = _strict_int(meta["schema_version"], "schema_version", prefix=meta_prefix)
            if schema_ver != 1:
                raise ConfigError(
                    f"{meta_prefix}: unsupported {_DIVISION_META_FILE} schema_version={schema_ver!r}"
                )

            origin_fp = meta["origin_fingerprint"]
            if type(origin_fp) is not str or not origin_fp:
                raise ConfigError(
                    f"{meta_prefix}: origin_fingerprint must be a non-empty string"
                )

            ckpt_step = int(saved.checkpoint.step_index)
            ckpt_time = float(saved.checkpoint.time)
            meta_step = _strict_int(meta["step_index"], "step_index", prefix=meta_prefix)
            if meta_step != ckpt_step:
                raise ConfigError(
                    f"{meta_prefix}: top-level step_index={meta_step!r} != "
                    f"checkpoint step_index={ckpt_step}"
                )

            meta_time = _finite_real(meta["time"], "time", prefix=meta_prefix)
            if not clock_instants.same_instant(meta_time, ckpt_time):
                raise ConfigError(
                    f"{meta_prefix}: top-level time={meta_time!r} s != "
                    f"checkpoint time={ckpt_time!r} s"
                )

            meta_status = meta["status"]
            if type(meta_status) is not str or meta_status not in ("active", "complete", "incomplete"):
                raise ConfigError(
                    f"{meta_prefix}: status must be 'active', 'complete', or 'incomplete' "
                    f"(got {meta_status!r})"
                )
            inc_reason = meta["incomplete_reason"]
            inc_detail = meta["incomplete_detail"]
            if meta_status == "incomplete":
                if type(inc_reason) is not str or not inc_reason:
                    raise ConfigError(
                        f"{meta_prefix}: incomplete status requires non-empty string incomplete_reason"
                    )
                if inc_detail is not None:
                    if not isinstance(inc_detail, dict) or not all(
                        type(k) is str for k in inc_detail
                    ):
                        raise ConfigError(
                            f"{meta_prefix}: incomplete_detail must be a JSON object with string keys or null"
                        )
                    restored_inc_detail: dict[str, Any] | None = dict(inc_detail)
                else:
                    restored_inc_detail = None
                restored_inc_reason: str | None = inc_reason
            else:
                if inc_reason is not None or inc_detail is not None:
                    raise ConfigError(
                        f"{meta_prefix}: status={meta_status!r} forbids non-null "
                        "incomplete_reason/incomplete_detail"
                    )
                restored_inc_reason = None
                restored_inc_detail = None

            work_rows = meta["division_work_rows"]
            if not isinstance(work_rows, list):
                raise ConfigError(f"{meta_prefix}: division_work_rows must be a list")
            n_work_slots = int(saved.checkpoint.state.division_split_work_pJ.shape[0])
            expected_work_keys = frozenset(("time", "pre_pJ", "post_pJ"))
            restored_rows: dict[float, tuple[np.ndarray, np.ndarray]] = {}
            for i_row, row in enumerate(work_rows):
                if not isinstance(row, dict) or frozenset(row.keys()) != expected_work_keys:
                    raise ConfigError(
                        f"{meta_prefix}: division_work_rows[{i_row}] must be an object with exact "
                        "keys ('time', 'pre_pJ', 'post_pJ')"
                    )
                t_k = _finite_real(
                    row["time"], f"division_work_rows[{i_row}].time", prefix=meta_prefix
                )
                if t_k in restored_rows or any(
                    clock_instants.same_instant(t_k, prev_t) for prev_t in restored_rows
                ):
                    raise ConfigError(
                        f"{meta_prefix}: duplicate time {t_k!r} in division_work_rows"
                    )
                pre_raw = row["pre_pJ"]
                post_raw = row["post_pJ"]
                if not isinstance(pre_raw, list) or len(pre_raw) != n_work_slots:
                    raise ConfigError(
                        f"{meta_prefix}: division_work_rows[{i_row}].pre_pJ must be a list of "
                        f"length {n_work_slots}"
                    )
                if not isinstance(post_raw, list) or len(post_raw) != n_work_slots:
                    raise ConfigError(
                        f"{meta_prefix}: division_work_rows[{i_row}].post_pJ must be a list of "
                        f"length {n_work_slots}"
                    )
                pre_vals = [
                    _finite_real(
                        v, f"division_work_rows[{i_row}].pre_pJ[{j_v}]", prefix=meta_prefix
                    )
                    for j_v, v in enumerate(pre_raw)
                ]
                post_vals = [
                    _finite_real(
                        v, f"division_work_rows[{i_row}].post_pJ[{j_v}]", prefix=meta_prefix
                    )
                    for j_v, v in enumerate(post_raw)
                ]
                restored_rows[t_k] = (
                    np.asarray(pre_vals, dtype=np.float64),
                    np.asarray(post_vals, dtype=np.float64),
                )

            ev_meta_list = meta["division_events_meta"]
            if not isinstance(ev_meta_list, list):
                raise ConfigError(f"{meta_prefix}: division_events_meta must be a list")
            expected_ev_keys = frozenset(
                (
                    "daughter_cell_id",
                    "step_index",
                    "split_work_pJ",
                    "mother_position_m",
                    "daughter_position_m",
                )
            )
            has_continuum = _extract_continuum_field(saved.spec) is not None
            parsed_ev_meta_by_d: dict[
                str,
                tuple[
                    int,
                    float,
                    tuple[float, float, float] | None,
                    tuple[float, float, float] | None,
                ],
            ] = {}
            for i_ev, e_rec in enumerate(ev_meta_list):
                if not isinstance(e_rec, dict) or frozenset(e_rec.keys()) != expected_ev_keys:
                    raise ConfigError(
                        f"{meta_prefix}: division_events_meta[{i_ev}] must be an object with exact "
                        "keys ('daughter_cell_id', 'step_index', 'split_work_pJ', "
                        "'mother_position_m', 'daughter_position_m')"
                    )
                d_id = e_rec["daughter_cell_id"]
                if type(d_id) is not str or not d_id:
                    raise ConfigError(
                        f"{meta_prefix}: division_events_meta[{i_ev}].daughter_cell_id must be a "
                        "non-empty string"
                    )
                if d_id in parsed_ev_meta_by_d:
                    raise ConfigError(
                        f"{meta_prefix}: duplicate daughter_cell_id {d_id!r} in division_events_meta"
                    )
                ev_step = _strict_int(
                    e_rec["step_index"],
                    f"division_events_meta[{i_ev}].step_index",
                    prefix=meta_prefix,
                )
                ev_work = _finite_real(
                    e_rec["split_work_pJ"],
                    f"division_events_meta[{i_ev}].split_work_pJ",
                    prefix=meta_prefix,
                )
                m_pos_raw = e_rec["mother_position_m"]
                d_pos_raw = e_rec["daughter_position_m"]
                m_pos_parsed = (
                    None
                    if m_pos_raw is None
                    else _parse_vec3(
                        m_pos_raw,
                        f"division_events_meta[{i_ev}].mother_position_m",
                        prefix=meta_prefix,
                    )
                )
                d_pos_parsed = (
                    None
                    if d_pos_raw is None
                    else _parse_vec3(
                        d_pos_raw,
                        f"division_events_meta[{i_ev}].daughter_position_m",
                        prefix=meta_prefix,
                    )
                )
                if not has_continuum and (m_pos_parsed is not None or d_pos_parsed is not None):
                    raise ConfigError(
                        f"{meta_prefix}: division_events_meta[{i_ev}] specifies port positions on "
                        "a non-continuum world"
                    )
                parsed_ev_meta_by_d[d_id] = (ev_step, ev_work, m_pos_parsed, d_pos_parsed)

            parsed_meta = (
                origin_fp,
                meta_status,
                restored_inc_reason,
                restored_inc_detail,
                restored_rows,
                parsed_ev_meta_by_d,
            )

        session = cls(
            saved.spec,
            policy=policy,
            live_direction=bool(declaration.scheduled_direction),
            live_resistance=bool(declaration.scheduled_resistance),
            live_drag=bool(declaration.scheduled_drag),
            live_ports=live_ports,
            live_growth=live_growth,
            live_division=live_division,
            propulsion=propulsion,
            checkpoint=saved.checkpoint,
        )
        if session._has_moving_slot_division and parsed_meta is not None:
            meta_prefix = "live_session_invalid_snapshot_meta"
            (
                origin_fp,
                meta_status,
                restored_inc_reason,
                restored_inc_detail,
                restored_rows,
                parsed_ev_meta_by_d,
            ) = parsed_meta
            if meta_status != "incomplete" and meta_status != session.status:
                raise ConfigError(
                    f"{meta_prefix}: status={meta_status!r} mismatches checkpoint "
                    f"status={session.status!r}"
                )
            expected_daughters = {ev.daughter_cell_id for ev in session._division_events}
            if set(parsed_ev_meta_by_d.keys()) != expected_daughters:
                missing_d = sorted(expected_daughters - set(parsed_ev_meta_by_d.keys()))
                extra_d = sorted(set(parsed_ev_meta_by_d.keys()) - expected_daughters)
                raise ConfigError(
                    f"{meta_prefix}: division_events_meta daughter_cell_id set mismatch "
                    f"(missing={missing_d!r}, unknown={extra_d!r})"
                )

            updated_evs: list[LiveDivisionEvent] = []
            for ev in session._division_events:
                ev_step, ev_work, m_pos_parsed, d_pos_parsed = parsed_ev_meta_by_d[
                    ev.daughter_cell_id
                ]
                if ev_step != ev.step_index:
                    raise ConfigError(
                        f"{meta_prefix}: division event for {ev.daughter_cell_id!r} at "
                        f"t={ev.time!r} s has meta step_index={ev_step!r} != EventGrid "
                        f"exact_index={ev.step_index}"
                    )
                updated_evs.append(
                    replace(
                        ev,
                        split_work_pJ=ev_work,
                        mother_position_m=(
                            m_pos_parsed if m_pos_parsed is not None else ev.mother_position_m
                        ),
                        daughter_position_m=(
                            d_pos_parsed if d_pos_parsed is not None else ev.daughter_position_m
                        ),
                    )
                )

            # All validations succeeded; commit restored metadata atomically.
            session._origin_fingerprint = origin_fp
            session._incomplete_reason = restored_inc_reason
            session._incomplete_detail = restored_inc_detail
            session._division_work_rows = restored_rows
            session._division_events = updated_evs
        return session

    @classmethod
    def advance_batched_gpu(
        cls,
        config: BatchedSwimmerConfig,
        state: BatchedSwimmerState,
        inputs: BatchedSwimmerInputs,
        *,
        window: BatchedSwimmerWindow | None = None,
    ) -> BatchedSwimmerResult:
        """Advance B swimmers over a multi-step device window without per-tick host dispatch.

        Enforces deterministic GPU admission (``--xla_gpu_deterministic_ops=true``) when
        ``config.backend == "gpu"`` and reuses ``window`` when provided so changing runtime
        ``WorldFieldParams`` triggers zero recompilations.
        """
        runner_win = BatchedSwimmerWindow(config) if window is None else window
        return runner_win.advance(state, inputs)


# ------------------------------------------------------------------ Batched GPU swimmer window API


ISSUE_POLICY_LINEAR = 0
ISSUE_POLICY_DIRECT = 1
ISSUE_POLICY_FILTERED = 2
ISSUE_POLICY_LOOKUP = 3
ISSUE_POLICY_MAP: Mapping[str, int] = MappingProxyType(
    {
        "linear": ISSUE_POLICY_LINEAR,
        "direct": ISSUE_POLICY_DIRECT,
        "filtered": ISSUE_POLICY_FILTERED,
        "lookup": ISSUE_POLICY_LOOKUP,
    }
)
CHEBYSHEV_DEGREE5_WEIGHTS = (0.5, -1.0, 1.0, -1.0, 1.0, -0.5)
_INF_TIME_S = 1e308


@dataclass(frozen=True)
class WorldFieldParams:
    """Dynamic runtime environmental field specification passed as JAX arrays (0-recompile).

    Supports analytical sigmoidal slopes (``mode=0``), diffusing/drifting Gaussian bands
    (``mode=1``), and 3D continuum concentration grids (``mode=2``). Switching geometries or
    field parameters updates only dynamic array arguments and never retriggers XLA compilation.
    """

    mode: int
    analytical: cfe.AnalyticalFieldParams
    grid_conc_uM: np.ndarray | None = None
    grid_low_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    grid_spacing_m: tuple[float, float, float] = (1e-5, 1e-5, 1e-5)
    grid_periodic_xyz: tuple[bool, bool, bool] = (False, False, False)

    @classmethod
    def analytical_slope(
        cls,
        *,
        offset_um: float = 0.0,
        scale: float = 1.0,
        floor_uM: float = 5.0,
        span_uM: float = 27.0,
        length_scale_um: float = 64.0,
        baseline_uM: float = 18.5,
    ) -> WorldFieldParams:
        return cls(
            mode=cfe.ANALYTICAL_MODE_SLOPE,
            analytical=cfe.AnalyticalFieldParams.slope(
                offset_um=offset_um,
                scale=scale,
                floor_uM=floor_uM,
                span_uM=span_uM,
                length_scale_um=length_scale_um,
                baseline_uM=baseline_uM,
            ),
        )

    @classmethod
    def analytical_band(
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
    ) -> WorldFieldParams:
        return cls(
            mode=cfe.ANALYTICAL_MODE_BAND,
            analytical=cfe.AnalyticalFieldParams.band(
                offset_um=offset_um,
                velocity_um_per_s=velocity_um_per_s,
                diffusivity_um2_per_s=diffusivity_um2_per_s,
                sigma_um=sigma_um,
                center0_um=center0_um,
                floor_uM=floor_uM,
                amplitude_uM=amplitude_uM,
                baseline_uM=baseline_uM,
            ),
        )

    @classmethod
    def from_grid(
        cls,
        grid_conc_uM: np.ndarray,
        *,
        low_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        spacing_m: tuple[float, float, float] = (1e-5, 1e-5, 1e-5),
        periodic_xyz: tuple[bool, bool, bool] = (False, False, False),
        baseline_uM: float = 18.5,
    ) -> WorldFieldParams:
        arr = np.asarray(grid_conc_uM, dtype=np.float64)
        if arr.ndim != 3 or not bool(np.all(np.isfinite(arr) & (arr > 0.0))):
            raise ConfigError(
                "live_session_invalid_world_field: grid_conc_uM must be a strictly positive "
                "finite 3D array [Nz, Ny, Nx]"
            )
        return cls(
            mode=cfe.FIELD_MODE_GRID,
            analytical=cfe.AnalyticalFieldParams.slope(baseline_uM=baseline_uM),
            grid_conc_uM=arr.copy(),
            grid_low_m=(float(low_m[0]), float(low_m[1]), float(low_m[2])),
            grid_spacing_m=(float(spacing_m[0]), float(spacing_m[1]), float(spacing_m[2])),
            grid_periodic_xyz=(bool(periodic_xyz[0]), bool(periodic_xyz[1]), bool(periodic_xyz[2])),
        )

    def to_array(self) -> np.ndarray:
        """Pack into a dynamic length-12 float64 array (slot 0 encodes analytical/grid mode)."""
        arr = self.analytical.to_array()
        arr[0] = float(self.mode)
        return arr

    def grid_arrays(
        self, fallback_shape_zyx: tuple[int, int, int] = (1, 1, 1)
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(grid_conc_uM, low_m, spacing_m, periodic_xyz)`` with uniform shapes for JIT."""
        if self.grid_conc_uM is not None:
            grid = np.asarray(self.grid_conc_uM, dtype=np.float64)
        else:
            grid = np.full(
                fallback_shape_zyx, float(self.analytical.baseline_uM), dtype=np.float64
            )
        return (
            grid,
            np.asarray(self.grid_low_m, dtype=np.float64),
            np.asarray(self.grid_spacing_m, dtype=np.float64),
            np.asarray(self.grid_periodic_xyz, dtype=bool),
        )


def evaluate_world_field_uM(
    world_params: Any,
    grid_conc_uM: Any,
    grid_low_m: Any,
    grid_spacing_m: Any,
    grid_periodic_xyz: Any,
    position_um: Any,
    heading: Any,
    speed_um_per_s: Any,
    exchange_dt_s: Any,
    edge_time_s: Any,
    direction_sign: Any,
    *,
    xp: Any = jnp,
) -> Any:
    """Evaluate dynamic ``WorldFieldParams`` (slope, diffusing band, or 3D grid) in FP64."""
    p = xp.asarray(world_params, dtype=xp.float64)
    pos = xp.asarray(position_um, dtype=xp.float64)
    hdg = xp.asarray(heading, dtype=xp.float64)
    ana_val = cfe.evaluate_analytical_field_uM(
        p,
        pos[0],
        hdg[0],
        speed_um_per_s,
        exchange_dt_s,
        edge_time_s,
        direction_sign,
        xp=xp,
    )
    mid_pos_m = (pos + 0.5 * exchange_dt_s * speed_um_per_s * hdg) * 1e-6
    grid_val = cfe.batched_grid_sample_uM(
        grid_conc_uM,
        mid_pos_m,
        low_m=grid_low_m,
        spacing_m=grid_spacing_m,
        periodic_xyz=grid_periodic_xyz,
        footprint_kind="trilinear",
        xp=xp,
    )
    is_grid = p[0] > 1.5
    sgn = xp.asarray(direction_sign, dtype=xp.float64)
    return xp.where(is_grid, xp.where(sgn == 0.0, p[9], grid_val), ana_val)


class DiscreteMotorBundleState(NamedTuple):
    """3D swimmer kinematics, discrete multi-shaft CW/CCW tokens, and bundle disruption state."""

    position_um: Any  # [3] float64
    heading: Any  # [3] float64 unit vector
    tangent: Any  # [3] float64 orthogonal reorientation tangent
    shaft_tokens: Any  # [N_shafts] int32 (0 = CCW, >0 = active CW token)
    cw_count: Any  # scalar int32
    entries: Any  # scalar int32
    returns: Any  # scalar int32
    turns: Any  # scalar int32
    arc_remaining_s: Any  # scalar float64
    arc_angular_rate: Any  # scalar float64
    free_run_time_s: Any  # scalar float64
    disruption: Any  # [N_shafts] float64 in [0, 1]
    bundle_time_s: Any  # scalar float64

    @classmethod
    def initialize(
        cls,
        heading: Sequence[float] | np.ndarray,
        *,
        n_shafts: int = 5,
        position_um: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> DiscreteMotorBundleState:
        h_arr = np.asarray(heading, dtype=np.float64)
        h_norm = float(np.linalg.norm(h_arr))
        if h_arr.shape != (3,) or not math.isfinite(h_norm) or h_norm <= 0.0:
            raise ConfigError("live_session_invalid_heading: heading must be a non-zero 3-vector")
        h_unit = h_arr / h_norm
        pos = np.asarray(position_um, dtype=np.float64)
        if pos.shape != (3,) or not bool(np.all(np.isfinite(pos))):
            raise ConfigError(
                "live_session_invalid_position: position_um must be a finite 3-vector"
            )
        return cls(
            position_um=pos,
            heading=h_unit,
            tangent=np.zeros(3, dtype=np.float64),
            shaft_tokens=np.zeros(n_shafts, dtype=np.int32),
            cw_count=np.int32(0),
            entries=np.int32(0),
            returns=np.int32(0),
            turns=np.int32(0),
            arc_remaining_s=np.float64(0.0),
            arc_angular_rate=np.float64(0.0),
            free_run_time_s=np.float64(0.0),
            disruption=np.zeros(n_shafts, dtype=np.float64),
            bundle_time_s=np.float64(0.0),
        )


def _cross3(a: Any, b: Any, *, xp: Any = jnp) -> Any:
    return xp.stack(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        axis=0,
    )


def perpendicular_unit(heading: Any, azimuth_rad: Any, *, xp: Any = jnp) -> Any:
    """Deterministic unit vector orthogonal to ``heading`` rotated by ``azimuth_rad``."""
    h = xp.asarray(heading, dtype=xp.float64)
    az = xp.asarray(azimuth_rad, dtype=xp.float64)
    axis_z = xp.asarray([0.0, 0.0, 1.0], dtype=xp.float64)
    axis_y = xp.asarray([0.0, 1.0, 0.0], dtype=xp.float64)
    axis = xp.where(xp.abs(h[2]) < 0.8, axis_z, axis_y)
    t_raw = _cross3(h, axis, xp=xp)
    t = t_raw / xp.sqrt(xp.sum(t_raw * t_raw))
    b = _cross3(h, t, xp=xp)
    return xp.cos(az) * t + xp.sin(az) * b


def apply_rotational_diffusion_kick(
    body: DiscreteMotorBundleState,
    azimuth_rad: Any,
    rotational_diffusion_per_s: float,
    *,
    xp: Any = jnp,
) -> DiscreteMotorBundleState:
    """Apply exact rotational-diffusion kick and parallel-transport the arc tangent."""
    h = body.heading
    t_vec = body.tangent
    cosine = xp.exp(-2.0 * float(rotational_diffusion_per_s) * body.free_run_time_s)
    perp = perpendicular_unit(h, azimuth_rad, xp=xp)
    sine = xp.sqrt(xp.maximum(0.0, 1.0 - cosine * cosine))
    h_next = h * cosine + perp * sine
    k = _cross3(h, h_next, xp=xp)
    kt = _cross3(k, t_vec, xp=xp)
    kkt = _cross3(k, kt, xp=xp)
    t_next = t_vec + kt + kkt / (1.0 + cosine)
    return body._replace(
        heading=h_next,
        tangent=t_next,
        free_run_time_s=xp.asarray(0.0, dtype=xp.float64),
    )


def advance_swimmer_motion(
    body: DiscreteMotorBundleState,
    dt_s: Any,
    speed_um_per_s: Any,
    *,
    xp: Any = jnp,
) -> DiscreteMotorBundleState:
    """Analytically integrate 3D swimmer position and heading over ``dt_s`` (arc + straight run)."""
    dt = xp.asarray(dt_s, dtype=xp.float64)
    spd = xp.asarray(speed_um_per_s, dtype=xp.float64)
    arc = xp.minimum(dt, body.arc_remaining_s)
    ang = body.arc_angular_rate
    theta = ang * arc
    sn = xp.sin(theta)
    cs = xp.cos(theta)

    straight = (arc == 0.0) | (ang == 0.0)
    half = 0.5 * theta
    safe_half = xp.where(straight, 1.0, half)
    sinc_h = xp.where(straight, 1.0, xp.sin(safe_half) / safe_half)
    ch = xp.cos(half)
    sh = xp.sin(half)
    c2 = xp.cos(theta)
    s2 = xp.sin(theta)

    mean_dir = (body.heading * ch + body.tangent * sh) * sinc_h
    end_dir = body.heading * c2 + body.tangent * s2
    arc_disp = spd * (arc * mean_dir + (dt - arc) * end_dir)
    straight_disp = spd * dt * body.heading
    disp = xp.where(straight, straight_disp, arc_disp)

    new_pos = body.position_um + disp
    new_h = body.heading * cs + body.tangent * sn
    new_t = body.tangent * cs - body.heading * sn
    new_rem = xp.maximum(0.0, body.arc_remaining_s - dt)
    new_free = body.free_run_time_s + (dt - arc)
    return body._replace(
        position_um=new_pos,
        heading=new_h,
        tangent=new_t,
        arc_remaining_s=new_rem,
        free_run_time_s=new_free,
    )


def apply_motor_event_mark(
    body: DiscreteMotorBundleState,
    mark_row: Any,
    command_rates: Any,
    *,
    hazard_bound: float,
    disrupt_tau_s: float,
    recover_tau_s: float,
    angle_gain: float,
    xp: Any = jnp,
) -> DiscreteMotorBundleState:
    """Apply one scheduled discrete motor mark ``[t, shaft, token, draw, duration, angle, az]``.

    Updates per-shaft bundle disruption relaxation, tests discrete shaft CW/CCW transitions,
    applies disruption-modulated reorientation angle gain, and starts a new reorientation arc
    whenever the first shaft enters CW while no previous arc is active.
    """
    m = xp.asarray(mark_row, dtype=xp.float64)
    cmd = xp.asarray(command_rates, dtype=xp.float64)
    n_shafts = int(body.shaft_tokens.shape[0])

    t_mark = m[0]
    shaft = xp.clip(m[1].astype(xp.int32), 0, n_shafts - 1)
    token = m[2].astype(xp.int32)
    draw = m[3]
    duration = m[4]
    angle_raw = m[5]
    azimuth = m[6]

    # Relax per-shaft bundle disruption state exponentially from bundle_time_s to t_mark
    dt_b = xp.maximum(0.0, t_mark - body.bundle_time_s)
    is_cw = body.shaft_tokens != 0
    tau = xp.where(is_cw, float(disrupt_tau_s), float(recover_tau_s))
    target = is_cw.astype(xp.float64)
    new_disrupt = body.disruption + (target - body.disruption) * (-xp.expm1(-dt_b / tau))
    mean_disrupt = xp.mean(new_disrupt)

    shaft_mask = xp.arange(n_shafts, dtype=xp.int32) == shaft
    active_j = body.shaft_tokens[shaft]
    cmd_j = cmd[shaft]

    enter = (token > 0) & (active_j == 0) & (draw < (cmd_j / float(hazard_bound)))
    ret = (token < 0) & (active_j == -token)

    new_tok_j = xp.where(enter, token, xp.where(ret, xp.int32(0), active_j))
    new_tokens = xp.where(shaft_mask, new_tok_j, body.shaft_tokens)
    cw_before = body.cw_count
    cw_after = cw_before + enter.astype(xp.int32) - ret.astype(xp.int32)
    new_entries = body.entries + enter.astype(xp.int32)
    new_returns = body.returns + ret.astype(xp.int32)

    start_arc = (cw_before == 0) & (cw_after > 0) & (body.arc_remaining_s <= 1e-12)
    d_eff = 0.5 * (mean_disrupt + new_disrupt[shaft])
    angle_eff = angle_raw + float(angle_gain) * d_eff * xp.sin(angle_raw)
    safe_dur = xp.where(duration > 0.0, duration, 1.0)
    cand_tangent = perpendicular_unit(body.heading, azimuth, xp=xp)

    new_turns = body.turns + start_arc.astype(xp.int32)
    new_tangent = xp.where(start_arc, cand_tangent, body.tangent)
    new_rem = xp.where(start_arc, duration, body.arc_remaining_s)
    new_ang = xp.where(start_arc, angle_eff / safe_dur, body.arc_angular_rate)

    return body._replace(
        tangent=new_tangent,
        shaft_tokens=new_tokens,
        cw_count=cw_after,
        entries=new_entries,
        returns=new_returns,
        turns=new_turns,
        arc_remaining_s=new_rem,
        arc_angular_rate=new_ang,
        disruption=new_disrupt,
        bundle_time_s=t_mark,
    )


class PiecewiseChebyshevLookup(NamedTuple):
    """On-device 16-knot piecewise degree-5 barycentric Chebyshev lookup table (3 panels).

    Interpolates bounded switching rates in log-odds space over 3 panels of 6 Chebyshev-Lobatto
    knots in ``log(concentration)`` (knots ``0..5``, ``5..10``, ``10..15``) using exact
    barycentric weights ``[0.5, -1, 1, -1, 1, -0.5]``. Supports batched multi-table indexing
    ``[n_tables, ...]`` on GPU and CPU under ``jax.jit`` / ``jax.vmap``.
    """

    grid: Any  # [16] strictly increasing positive concentration knots
    nodes: Any  # [16] log(grid)
    weights: Any  # [6] = [0.5, -1, 1, -1, 1, -0.5]
    data: Any  # [n_tables, 16, n_issues, n_shafts]
    values: Any  # [n_tables, 16, n_issues, n_shafts] log-odds
    same: Any  # [n_tables, n_issues, n_shafts] bool
    upper: Any  # scalar float64 upper bound

    @classmethod
    def default_16_knot_grid(
        cls, lo_uM: float = 1.0, hi_uM: float = 100.0
    ) -> np.ndarray:
        """Build 16 sorted log-Chebyshev-Lobatto knots across 3 panels in ``[lo_uM, hi_uM]``."""
        if lo_uM <= 0.0 or hi_uM <= lo_uM:
            raise ConfigError("live_session_invalid_lookup: requires 0 < lo_uM < hi_uM")
        log_edges = np.linspace(math.log(lo_uM), math.log(hi_uM), 4, dtype=np.float64)
        lobatto = 0.5 * (1.0 - np.cos(np.pi * np.arange(6, dtype=np.float64) / 5.0))
        knots = [float(log_edges[0])]
        for p in range(3):
            a, b = float(log_edges[p]), float(log_edges[p + 1])
            for m in range(1, 6):
                knots.append(a + (b - a) * float(lobatto[m]))
        return np.exp(np.asarray(knots, dtype=np.float64))

    @classmethod
    def from_knot_samples(
        cls,
        grid: Sequence[float] | np.ndarray,
        knot_samples: np.ndarray,
        upper: float,
    ) -> PiecewiseChebyshevLookup:
        """Build a lookup PyTree from knot samples of shape ``[n_tables, 16, n_issues, n_shafts]``
        (or single-table ``[16, n_issues, n_shafts]``)."""
        g = np.asarray(grid, dtype=np.float64)
        if g.ndim != 1 or g.shape[0] != 16 or not bool(np.all(np.isfinite(g) & (g > 0.0))):
            raise ConfigError(
                "live_session_invalid_lookup: grid must have 16 positive finite knots"
            )
        if not bool(np.all(np.diff(g) > 0.0)):
            raise ConfigError("live_session_invalid_lookup: grid knots must be strictly increasing")
        u = float(upper)
        if not math.isfinite(u) or u <= 0.0:
            raise ConfigError(
                "live_session_invalid_lookup: upper bound must be finite and positive"
            )

        arr = np.asarray(knot_samples, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4 or arr.shape[1] != 16:
            raise ConfigError(
                "live_session_invalid_lookup: knot_samples must have shape "
                f"[n_tables, 16, n_issues, n_shafts], got {arr.shape}"
            )
        if not bool(np.all(np.isfinite(arr) & (arr > 0.0) & (arr < u))):
            raise ConfigError(
                "live_session_invalid_lookup: knot_samples must lie strictly in (0, upper)"
            )
        same = np.all(arr == arr[:, :1, :, :], axis=1)
        vals = np.log(arr / (u - arr))
        return cls(
            grid=g,
            nodes=np.log(g),
            weights=np.asarray(CHEBYSHEV_DEGREE5_WEIGHTS, dtype=np.float64),
            data=arr,
            values=vals,
            same=same,
            upper=np.float64(u),
        )

    def evaluate(
        self,
        issue_idx: Any,
        conc_uM: Any,
        *,
        table_id: Any = 0,
        xp: Any = jnp,
    ) -> Any:
        """Evaluate the piecewise degree-5 barycentric Chebyshev interpolant on device.

        Finite out-of-range queries are clamped cleanly to endpoint knot values
        (``grid[0]`` / ``grid[15]``) so polynomial Runge oscillation cannot occur; non-finite
        queries propagate ``NaN``.
        """
        c = xp.asarray(conc_uM, dtype=xp.float64)
        j = xp.asarray(issue_idx, dtype=xp.int32)
        tid = xp.asarray(table_id, dtype=xp.int32)

        grid = xp.asarray(self.grid, dtype=xp.float64)
        nodes = xp.asarray(self.nodes, dtype=xp.float64)
        weights = xp.asarray(self.weights, dtype=xp.float64)
        data_t = xp.asarray(self.data, dtype=xp.float64)[tid]  # [16, n_issues, n_shafts]
        vals_t = xp.asarray(self.values, dtype=xp.float64)[tid]  # [16, n_issues, n_shafts]
        same_t = xp.asarray(self.same, dtype=bool)[tid]  # [n_issues, n_shafts]
        upper = xp.asarray(self.upper, dtype=xp.float64)

        c_finite = xp.isfinite(c)
        below_lo = c <= grid[0]
        above_hi = c >= grid[15]
        c_clamped = xp.where(c_finite, xp.clip(c, grid[0], grid[15]), grid[0])

        i = xp.searchsorted(grid, c_clamped, side="left").astype(xp.int32)
        i_safe = xp.clip(i, 0, 15)
        exact_grid_hit = (i < 16) & (c_clamped == grid[i_safe])

        panel_a = xp.clip(((i - 1) // 5) * 5, 0, 10)
        idx6 = panel_a + xp.arange(6, dtype=xp.int32)
        lg = xp.log(c_clamped)
        diffs = lg - nodes[idx6]  # [6]
        zero_mask = diffs == 0.0
        any_zero = xp.any(zero_mask)
        exact_m = xp.argmax(zero_mask).astype(xp.int32)
        safe_diffs = xp.where(zero_mask, 1.0, diffs)

        wloc = weights / safe_diffs
        w_norm = wloc / xp.sum(wloc)
        panel_vals = vals_t[idx6, j, :]  # [6, n_shafts]
        y = xp.sum(w_norm[:, None] * panel_vals, axis=0)
        interp = upper / (1.0 + xp.exp(-y))

        const_val = data_t[0, j, :]
        res_interp = xp.where(same_t[j, :], const_val, interp)
        res_node = data_t[panel_a + exact_m, j, :]
        res_grid = data_t[i_safe, j, :]
        interior_res = xp.where(
            exact_grid_hit, res_grid, xp.where(any_zero, res_node, res_interp)
        )
        clamped_res = xp.where(
            below_lo,
            data_t[0, j, :],
            xp.where(above_hi, data_t[15, j, :], interior_res),
        )
        return xp.where(c_finite, clamped_res, xp.nan)


def select_issue_command(
    policy_code: Any,
    proposed_rates: Any,
    baseline_rates: Any,
    imposed_row: Any,
    lookup: PiecewiseChebyshevLookup,
    issue_idx: Any,
    conc_uM: Any,
    table_id: Any,
    *,
    xp: Any = jnp,
) -> Any:
    """Branchless selector across all 4 neutral policies (linear, direct, filtered, lookup)."""
    pol = xp.asarray(policy_code, dtype=xp.int32)
    lookup_val = lookup.evaluate(issue_idx, conc_uM, table_id=table_id, xp=xp)
    return xp.where(
        pol == ISSUE_POLICY_LINEAR,
        proposed_rates,
        xp.where(
            pol == ISSUE_POLICY_DIRECT,
            baseline_rates,
            xp.where(pol == ISSUE_POLICY_FILTERED, imposed_row, lookup_val),
        ),
    )


@dataclass(frozen=True)
class BatchedSwimmerConfig:
    """Configuration for a compiled multi-swimmer ``BatchedSwimmerWindow`` rollout."""

    backend: Literal["cpu", "gpu"]
    n_shafts: int
    step_ticks: int
    exchange_ticks: int
    h_phys_s: float
    motor_spec: bpc.MotorGroupSpec
    temperature_K: float
    volume_pL: float
    capacitance_F: float
    v0_V: float
    buffer_total_mM: float
    k_d_mM: float
    outside_h_mM: float
    h_leak_per_s: float
    pool_ref_mM: tuple[float, ...]
    pool_mu_RT: tuple[float, ...]
    pool_valence: tuple[float, ...]
    pool_outside_mu_RT: tuple[float, ...]
    h_index: int
    buffer_index: int
    fuel_index: int
    waste_index: int
    fuel_uptake_rate: float
    metabolic_pump_rate: float
    metabolic_pump_h_stoich: float
    waste_export_rate: float
    reference_conc_uM: float
    species_ref_uM: tuple[float, ...]
    species_mu_RT: tuple[float, ...]
    species_valence: tuple[float, ...]
    kinase_rate: float
    phosphatase_rate: float
    sensor_k_half_uM: float
    rotational_diffusion_per_s: float
    hazard_bound: float
    disrupt_tau_s: float
    recover_tau_s: float
    angle_gain: float
    proposal_rest_logit: float = -1.2
    proposal_hill: float = 3.5
    proposal_ref_fraction: float = 0.5
    max_substeps_per_tick: int = 16

    @classmethod
    def default_buffered_swimmer(
        cls,
        *,
        backend: Literal["cpu", "gpu"] = "cpu",
        n_shafts: int = 5,
        step_ticks: int = 16,
        exchange_ticks: int = 4,
        issue_dt_s: float = 0.0125,
    ) -> BatchedSwimmerConfig:
        """Construct a thermodynamically closed buffered capacitive multi-shaft swimmer config."""
        if step_ticks <= 0 or exchange_ticks <= 0 or step_ticks % exchange_ticks != 0:
            raise ConfigError(
                "live_session_invalid_batched_config: exchange_ticks must divide step_ticks"
            )
        temperature_K = 310.0
        volume_pL = 1.0e-3  # 1 fL cell volume
        # 1 mM in volume_pL holds (N_A * 1e-15 * volume_pL) molecules for exact energy closure
        molecules_per_mM = 6.02214076e8 * volume_pL
        # Calibrated neutral biophysical pools: [H_tot, B_tot, fuel, waste] (mM)
        k_d_mM = 1.0e-4  # pKa = 7.0 (1e-4 mM = 1e-7 M)
        buffer_total_mM = 20.0
        h_tot_ref_mM = 10.0  # free h = K_d = 1e-4 mM -> pH 7.0
        outside_h_mM = 3.1622776601683795e-4  # pH 6.5 outside
        mu_out_h = math.log(outside_h_mM)
        return cls(
            backend=backend,
            n_shafts=int(n_shafts),
            step_ticks=int(step_ticks),
            exchange_ticks=int(exchange_ticks),
            h_phys_s=float(issue_dt_s) / float(step_ticks),
            motor_spec=bpc.MotorGroupSpec.make_symmetric(
                n_shafts=n_shafts,
                temperature_K=temperature_K,
                ions_per_cycle=molecules_per_mM,
            ),
            temperature_K=temperature_K,
            volume_pL=volume_pL,
            capacitance_F=1.0e-13,  # 0.1 pF membrane capacitance
            v0_V=-0.12,  # -120 mV resting membrane potential
            buffer_total_mM=buffer_total_mM,
            k_d_mM=k_d_mM,
            outside_h_mM=outside_h_mM,
            h_leak_per_s=2.0e-2,
            pool_ref_mM=(h_tot_ref_mM, buffer_total_mM, 5.0, 1.0),
            pool_mu_RT=(0.0, 0.0, 10.0, 0.0),
            pool_valence=(1.0, 0.0, 0.0, 0.0),
            pool_outside_mu_RT=(mu_out_h, 0.0, 12.0, -1.0),
            h_index=0,
            buffer_index=1,
            fuel_index=2,
            waste_index=3,
            fuel_uptake_rate=0.05,
            metabolic_pump_rate=0.08,
            metabolic_pump_h_stoich=2.0,
            waste_export_rate=0.05,
            reference_conc_uM=18.5,
            species_ref_uM=(4.0, 4.0),
            species_mu_RT=(0.0, 4.0),
            species_valence=(0.0, -2.0),
            kinase_rate=0.5,
            phosphatase_rate=0.5,
            sensor_k_half_uM=18.5,
            rotational_diffusion_per_s=0.062,
            hazard_bound=4.0,
            disrupt_tau_s=0.18,
            recover_tau_s=0.35,
            angle_gain=0.25,
        )


class BatchedSwimmerState(NamedTuple):
    """Batched state PyTree for ``B`` swimmers with FMA-immune two-word EFT accumulators."""

    body: DiscreteMotorBundleState  # batched [B, ...]
    pool_delta_hi: Any  # [B, NS]
    pool_delta_lo: Any  # [B, NS]
    species_hi: Any  # [B, NM]
    species_lo: Any  # [B, NM]
    local_conc_uM: Any  # [B]
    speed_um_per_s: Any  # [B]
    exposure_hi: Any  # [B]
    exposure_lo: Any  # [B]
    distance_hi: Any  # [B]
    distance_lo: Any  # [B]
    body_heat_hi: Any  # [B]
    body_heat_lo: Any  # [B]
    reaction_heat_hi: Any  # [B]
    reaction_heat_lo: Any  # [B]
    bath_work_hi: Any  # [B]
    bath_work_lo: Any  # [B]
    shaft_work_hi: Any  # [B]
    shaft_work_lo: Any  # [B]
    viscous_heat_hi: Any  # [B]
    viscous_heat_lo: Any  # [B]
    warm_start: bpc.MotorGroupWarmStart  # batched [B]
    mark_cursor: Any  # [B] int32
    substeps: Any  # [B] int32
    arc_ends: Any  # [B] int32
    time_s: Any  # [B] float64
    valid: Any  # [B] bool
    initial_gibbs_pJ: Any  # [B] float64


class BatchedSwimmerInputs(NamedTuple):
    """Dynamic per-window input PyTree (passed as dynamic JAX arguments -> 0 recompiles)."""

    world_params: Any  # [12] float64 from WorldFieldParams.to_array()
    grid_conc_uM: Any  # [Nz, Ny, Nx] float64
    grid_low_m: Any  # [3] float64
    grid_spacing_m: Any  # [3] float64
    grid_periodic_xyz: Any  # [3] bool
    policies: Any  # [B] int32
    direction_signs: Any  # [B] int32
    table_ids: Any  # [B] int32
    baseline_rates: Any  # [B, N_shafts] float64
    imposed_rates: Any  # [B, n_issues, N_shafts] float64
    kicks_rad: Any  # [B, n_issues] float64
    marks: Any  # [B, max_marks, 7] float64
    mark_counts: Any  # [B] int32
    lookup: PiecewiseChebyshevLookup


class BatchedSwimmerResult(NamedTuple):
    """Output of a batched multi-issue swimmer window execution."""

    state: BatchedSwimmerState
    proposed_rates: Any  # [B, n_issues, N_shafts]
    applied_rates: Any  # [B, n_issues, N_shafts]
    world_energy_closure_pJ: Any  # [B]
    max_motor_newton_iters: Any  # [B] int32
    compile_count: int
    backend: str


def _compute_swimmer_gibbs_single(
    config: BatchedSwimmerConfig,
    pool_delta_mM: Any,
    species_uM: Any,
    *,
    xp: Any = jnp,
) -> Any:
    pool_ref = xp.asarray(config.pool_ref_mM, dtype=xp.float64)
    pool_mu = xp.asarray(config.pool_mu_RT, dtype=xp.float64)
    pool_z = xp.asarray(config.pool_valence, dtype=xp.float64)
    sp_ref = xp.asarray(config.species_ref_uM, dtype=xp.float64)
    sp_mu = xp.asarray(config.species_mu_RT, dtype=xp.float64)
    sp_z = xp.asarray(config.species_valence, dtype=xp.float64)

    pool_tot = gpu_eft.barrier_add(pool_ref, pool_delta_mM, xp=xp)
    free_h = bpc.buffered_free_proton_single(
        pool_tot[config.h_index], config.buffer_total_mM, config.k_d_mM, xp=xp
    )
    free_h_ref = bpc.buffered_free_proton_single(
        pool_ref[config.h_index], config.buffer_total_mM, config.k_d_mM, xp=xp
    )
    cap = bpc.membrane_capacitor_voltage(
        pool_delta_mM,
        pool_z,
        v0_V=config.v0_V,
        volume_pL=config.volume_pL,
        capacitance_F=config.capacitance_F,
        signal_conc=species_uM,
        signal_ref=sp_ref,
        signal_valence=sp_z,
        signal_unit_to_mM=1e-3,
        xp=xp,
    )
    return bpc.buffered_cell_gibbs_pJ(
        pool_tot,
        pool_ref,
        pool_mu,
        free_h_mM=free_h,
        free_h_ref_mM=free_h_ref,
        h_index=config.h_index,
        buffer_index=config.buffer_index,
        k_d_mM=config.k_d_mM,
        voltage_V=cap.voltage_V,
        v0_V=config.v0_V,
        volume_pL=config.volume_pL,
        capacitance_F=config.capacitance_F,
        temperature_K=config.temperature_K,
        species_conc=species_uM,
        species_ref=sp_ref,
        species_mu_RT=sp_mu,
        species_unit_to_mM=1e-3,
        xp=xp,
    )


def _propose_shaft_rates(
    config: BatchedSwimmerConfig, species_uM: Any, *, xp: Any = jnp
) -> Any:
    """Propose per-shaft CW switching rates from intracellular active signaling fraction."""
    total_sig = xp.maximum(species_uM[0] + species_uM[1], 1e-30)
    frac = xp.clip(species_uM[1] / total_sig, 1e-12, 1.0 - 1e-12)
    logit = config.proposal_rest_logit + config.proposal_hill * xp.log(
        frac / config.proposal_ref_fraction
    )
    rate_scalar = config.hazard_bound / (1.0 + xp.exp(-logit))
    return xp.full((config.n_shafts,), rate_scalar, dtype=xp.float64)


def _eval_swimmer_rates_single(
    config: BatchedSwimmerConfig,
    pool_delta_mM: Any,
    species_uM: Any,
    local_conc_uM: Any,
    cw_count: Any,
    warm_start: bpc.MotorGroupWarmStart,
    *,
    xp: Any = jnp,
) -> tuple[Any, Any, Any, Any, Any, Any, bpc.MotorGroupSolution, Any]:
    """Evaluate thermodynamically closed body, signaling, and warm-started multi-shaft rates."""
    pool_ref = xp.asarray(config.pool_ref_mM, dtype=xp.float64)
    pool_mu = xp.asarray(config.pool_mu_RT, dtype=xp.float64)
    pool_z = xp.asarray(config.pool_valence, dtype=xp.float64)
    pool_mu_out = xp.asarray(config.pool_outside_mu_RT, dtype=xp.float64)
    sp_ref = xp.asarray(config.species_ref_uM, dtype=xp.float64)
    sp_mu = xp.asarray(config.species_mu_RT, dtype=xp.float64)
    sp_z = xp.asarray(config.species_valence, dtype=xp.float64)

    pool_tot = gpu_eft.barrier_add(pool_ref, pool_delta_mM, xp=xp)
    cap = bpc.membrane_capacitor_voltage(
        pool_delta_mM,
        pool_z,
        v0_V=config.v0_V,
        volume_pL=config.volume_pL,
        capacitance_F=config.capacitance_F,
        signal_conc=species_uM,
        signal_ref=sp_ref,
        signal_valence=sp_z,
        signal_unit_to_mM=1e-3,
        xp=xp,
    )
    prot = bpc.buffered_proton_state(
        pool_tot[config.h_index],
        config.buffer_total_mM,
        config.k_d_mM,
        outside_h_mM=config.outside_h_mM,
        voltage_V=cap.voltage_V,
        temperature_K=config.temperature_K,
        xp=xp,
    )
    inv_thermal = F / (R * config.temperature_K)
    v_rt = cap.voltage_V * inv_thermal
    gibbs_scale = 1e-3 * R * config.temperature_K * config.volume_pL

    # 1. Warm-started Newton multi-shaft motor-group solve
    motor = bpc.solve_motor_group_newton(
        config.motor_spec,
        cw_count,
        prot.pmf_kbt,
        prot.free_h_mM,
        warm_start=warm_start,
        xp=xp,
    )

    # 2. Passive GHK membrane proton leak
    small_v = xp.abs(v_rt) < 1e-8
    safe_v = xp.where(small_v, 1.0, v_rt)
    ghk = xp.where(
        small_v,
        1.0 - 0.5 * v_rt + (v_rt * v_rt) / 12.0,
        safe_v / xp.expm1(safe_v),
    )
    r_leak = config.h_leak_per_s * ghk * (config.outside_h_mM - prot.free_h_mM * xp.exp(v_rt))

    # 3. Reversible fuel uptake, metabolic H+ pump, and waste export (all detailed-balanced)
    c_fuel = xp.maximum(pool_tot[config.fuel_index], 1e-30)
    c_waste = xp.maximum(pool_tot[config.waste_index], 1e-30)
    g_uM = xp.maximum(local_conc_uM, 1e-30)
    lg_ratio = xp.log(g_uM / config.reference_conc_uM)

    mu_in_fuel = pool_mu[config.fuel_index] + xp.log(c_fuel)
    mu_in_waste = pool_mu[config.waste_index] + xp.log(c_waste)
    mu_out_fuel_eff = pool_mu_out[config.fuel_index] + lg_ratio
    mu_out_waste = pool_mu_out[config.waste_index]
    mu_out_h = pool_mu_out[config.h_index]

    a_up = mu_out_fuel_eff - mu_in_fuel
    r_up = config.fuel_uptake_rate * xp.tanh(0.5 * a_up)

    n_pump = config.metabolic_pump_h_stoich
    a_pump = (mu_in_fuel - mu_in_waste) - n_pump * prot.pmf_kbt
    r_pump = config.metabolic_pump_rate * xp.tanh(0.5 * a_pump)

    a_exp = mu_in_waste - mu_out_waste
    r_exp = config.waste_export_rate * xp.tanh(0.5 * a_exp)

    # Assemble body pool rates and boundary bath fluxes
    rate_h = motor.shaft_flux_mM_per_s + r_leak - n_pump * r_pump
    rate_b = xp.asarray(0.0, dtype=xp.float64)
    rate_fuel = r_up - r_pump
    rate_waste = r_pump - r_exp
    body_rate = xp.stack([rate_h, rate_b, rate_fuel, rate_waste], axis=0)

    bnd_h = motor.shaft_flux_mM_per_s + r_leak - n_pump * r_pump
    bnd_fuel = r_up
    bnd_waste = -r_exp
    bath_work_rate_pJ_s = (
        bnd_h * mu_out_h + bnd_fuel * mu_out_fuel_eff + bnd_waste * mu_out_waste
    ) * gibbs_scale

    # 4. Closed charge-balanced intracellular signaling push-pull cycle:
    #    Kinase (modulated neutrally by g_uM): S0 + fuel <=> S1 + waste + 2 H+
    #    Phosphatase:                          S1 + 2 H+ <=> S0
    s0 = xp.maximum(species_uM[0], 1e-30)
    s1 = xp.maximum(species_uM[1], 1e-30)
    mu_s0 = sp_mu[0] + xp.log(s0)
    mu_s1 = sp_mu[1] + xp.log(s1)
    mu_h = pool_mu[config.h_index] + xp.log(xp.maximum(prot.free_h_mM, 1e-300))

    a_kin = (mu_s0 + mu_in_fuel) - (mu_s1 + mu_in_waste + 2.0 * mu_h)
    k_kin_eff = config.kinase_rate / (1.0 + g_uM / config.sensor_k_half_uM)
    r_kin = k_kin_eff * xp.tanh(0.5 * a_kin)

    a_phos = (mu_s1 + 2.0 * mu_h) - mu_s0
    r_phos = config.phosphatase_rate * xp.tanh(0.5 * a_phos)

    species_rate = xp.stack([r_phos - r_kin, r_kin - r_phos], axis=0)  # uM/s
    port_rate = xp.stack(
        [
            2e-3 * (r_kin - r_phos),
            xp.asarray(0.0, dtype=xp.float64),
            -1e-3 * r_kin,
            1e-3 * r_kin,
        ],
        axis=0,
    )  # mM/s

    ok = (
        motor.valid
        & xp.all(pool_tot > 0.0)
        & xp.all(species_uM > 0.0)
        & xp.isfinite(cap.voltage_V)
        & xp.isfinite(bath_work_rate_pJ_s)
    )
    return (
        body_rate,
        port_rate,
        species_rate,
        bath_work_rate_pJ_s,
        cap.voltage_V,
        prot.free_h_mM,
        motor,
        ok,
    )


def _batched_swimmer_substep_single(
    config: BatchedSwimmerConfig,
    st: BatchedSwimmerState,
    dt_s: Any,
    *,
    xp: Any = jnp,
) -> tuple[BatchedSwimmerState, Any]:
    """Execute one midpoint substep of length ``dt_s`` with EFT accumulators and secant heat."""
    dt = xp.asarray(dt_s, dtype=xp.float64)
    pool_delta0 = gpu_eft.two_word_collapse(st.pool_delta_hi, st.pool_delta_lo, xp=xp)
    species0 = gpu_eft.two_word_collapse(st.species_hi, st.species_lo, xp=xp)
    pool_ref = xp.asarray(config.pool_ref_mM, dtype=xp.float64)
    pool_mu = xp.asarray(config.pool_mu_RT, dtype=xp.float64)
    pool_z = xp.asarray(config.pool_valence, dtype=xp.float64)
    sp_mu = xp.asarray(config.species_mu_RT, dtype=xp.float64)
    sp_z = xp.asarray(config.species_valence, dtype=xp.float64)

    (
        body_r0,
        port_r0,
        sp_r0,
        _bw0,
        v_start,
        _h0,
        motor0,
        ok0,
    ) = _eval_swimmer_rates_single(
        config,
        pool_delta0,
        species0,
        st.local_conc_uM,
        st.body.cw_count,
        st.warm_start,
        xp=xp,
    )

    # Midpoint predictor
    half_pool = pool_delta0 + 0.5 * dt * (body_r0 + port_r0)
    half_species = species0 + 0.5 * dt * sp_r0

    (
        body_mid,
        port_mid,
        sp_mid,
        bw_rate_mid,
        _v_mid_pred,
        _h_mid,
        motor_mid,
        ok_mid,
    ) = _eval_swimmer_rates_single(
        config,
        half_pool,
        half_species,
        st.local_conc_uM,
        st.body.cw_count,
        motor0.warm_start,
        xp=xp,
    )

    pool_shift = dt * (body_mid + port_mid)
    port_shift = dt * port_mid
    sp_shift = dt * sp_mid
    bath_work_step = dt * bw_rate_mid
    shaft_work_step = dt * motor_mid.work_pJ_per_s
    viscous_step = dt * motor_mid.viscous_pJ_per_s

    pool_start_tot = gpu_eft.barrier_add(pool_ref, pool_delta0, xp=xp)
    heat_res = bpc.secant_channel_heat_step(
        pool_total_start_mM=pool_start_tot,
        pool_rate_mM_per_s=body_mid,
        pool_mu_RT=pool_mu,
        pool_valence=pool_z,
        dt_s=dt,
        h_index=config.h_index,
        buffer_index=config.buffer_index,
        buffer_total_mM=config.buffer_total_mM,
        k_d_mM=config.k_d_mM,
        voltage_start_V=v_start,
        volume_pL=config.volume_pL,
        capacitance_F=config.capacitance_F,
        temperature_K=config.temperature_K,
        bath_work_pJ=bath_work_step,
        shaft_work_pJ=shaft_work_step,
        port_pool_shift_mM=port_shift,
        species_start=species0,
        species_shift=sp_shift,
        species_mu_RT=sp_mu,
        species_valence=sp_z,
        species_unit_to_mM=1e-3,
        exchange_work_pJ=0.0,
        xp=xp,
    )

    # FMA-immune two-word EFT updates
    pd_hi, pd_lo = gpu_eft.two_word_add(st.pool_delta_hi, st.pool_delta_lo, pool_shift, xp=xp)
    sp_hi, sp_lo = gpu_eft.two_word_add(st.species_hi, st.species_lo, sp_shift, xp=xp)
    ex_hi, ex_lo = gpu_eft.two_word_add(
        st.exposure_hi, st.exposure_lo, dt * st.local_conc_uM, xp=xp
    )
    ds_hi, ds_lo = gpu_eft.two_word_add(
        st.distance_hi, st.distance_lo, dt * motor_mid.speed, xp=xp
    )
    bh_hi, bh_lo = gpu_eft.two_word_add(
        st.body_heat_hi, st.body_heat_lo, heat_res.body_heat_pJ, xp=xp
    )
    rh_hi, rh_lo = gpu_eft.two_word_add(
        st.reaction_heat_hi, st.reaction_heat_lo, heat_res.reaction_heat_pJ, xp=xp
    )
    bw_hi, bw_lo = gpu_eft.two_word_add(
        st.bath_work_hi, st.bath_work_lo, bath_work_step, xp=xp
    )
    sw_hi, sw_lo = gpu_eft.two_word_add(
        st.shaft_work_hi, st.shaft_work_lo, shaft_work_step, xp=xp
    )
    vh_hi, vh_lo = gpu_eft.two_word_add(
        st.viscous_heat_hi, st.viscous_heat_lo, viscous_step, xp=xp
    )

    new_body = advance_swimmer_motion(st.body, dt, motor_mid.speed, xp=xp)
    step_valid = st.valid & ok0 & ok_mid & heat_res.valid
    new_st = st._replace(
        body=new_body,
        pool_delta_hi=pd_hi,
        pool_delta_lo=pd_lo,
        species_hi=sp_hi,
        species_lo=sp_lo,
        speed_um_per_s=motor_mid.speed,
        exposure_hi=ex_hi,
        exposure_lo=ex_lo,
        distance_hi=ds_hi,
        distance_lo=ds_lo,
        body_heat_hi=bh_hi,
        body_heat_lo=bh_lo,
        reaction_heat_hi=rh_hi,
        reaction_heat_lo=rh_lo,
        bath_work_hi=bw_hi,
        bath_work_lo=bw_lo,
        shaft_work_hi=sw_hi,
        shaft_work_lo=sw_lo,
        viscous_heat_hi=vh_hi,
        viscous_heat_lo=vh_lo,
        warm_start=motor_mid.warm_start,
        substeps=st.substeps + xp.int32(1),
        valid=step_valid,
    )
    return new_st, motor_mid.iterations


def _advance_one_swimmer_window(
    config: BatchedSwimmerConfig,
    st0: BatchedSwimmerState,
    world_params: Any,
    grid_conc_uM: Any,
    grid_low_m: Any,
    grid_spacing_m: Any,
    grid_periodic_xyz: Any,
    policy_code: Any,
    direction_sign: Any,
    table_id: Any,
    baseline_rates: Any,
    imposed_rates: Any,
    kicks_rad: Any,
    marks: Any,
    mark_count: Any,
    lookup: PiecewiseChebyshevLookup,
) -> tuple[BatchedSwimmerState, Any, Any, Any, Any]:
    """Single-swimmer multi-issue window rollout (vmapped over batch axis B inside one JIT)."""
    step_ticks = config.step_ticks
    exch_ticks = config.exchange_ticks
    h_phys = config.h_phys_s
    exch_dt = float(exch_ticks) * h_phys
    n_issues = int(kicks_rad.shape[0])
    max_marks = int(marks.shape[0])
    max_sub = int(config.max_substeps_per_tick)
    inf_t = jnp.float64(_INF_TIME_S)
    base_time_s = st0.time_s
    count_valid = (mark_count >= jnp.int32(0)) & (mark_count <= jnp.int32(max_marks))
    st0 = st0._replace(valid=st0.valid & count_valid)

    def _issue_body(
        carry: tuple[BatchedSwimmerState, Any],
        issue_inputs: tuple[Any, Any, Any],
    ) -> tuple[tuple[BatchedSwimmerState, Any], tuple[Any, Any]]:
        st_in, max_it_in = carry
        issue_idx, imposed_row, kick_az = issue_inputs
        species_cur = gpu_eft.two_word_collapse(st_in.species_hi, st_in.species_lo, xp=jnp)
        prop_rates = _propose_shaft_rates(config, species_cur, xp=jnp)
        cmd_rates = select_issue_command(
            policy_code,
            prop_rates,
            baseline_rates,
            imposed_row,
            lookup,
            issue_idx,
            st_in.local_conc_uM,
            table_id,
            xp=jnp,
        )

        def _tick_body(
            t_carry: tuple[BatchedSwimmerState, Any], local_tick: Any
        ) -> tuple[tuple[BatchedSwimmerState, Any], None]:
            st_t, max_it_t = t_carry
            global_tick = issue_idx * jnp.int32(step_ticks) + local_tick + jnp.int32(1)
            edge = base_time_s + global_tick.astype(jnp.float64) * h_phys

            def _sub_cond(sc: tuple[BatchedSwimmerState, Any, Any, Any]) -> Any:
                s_cur, t_cur, it_cur, _ = sc
                return (t_cur < edge) & (it_cur < jnp.int32(max_sub)) & s_cur.valid

            def _sub_body(
                sc: tuple[BatchedSwimmerState, Any, Any, Any],
            ) -> tuple[BatchedSwimmerState, Any, Any, Any]:
                s_cur, t_cur, it_cur, m_it = sc
                if max_marks > 0:
                    has_mark = s_cur.mark_cursor < mark_count
                    m_idx_safe = jnp.clip(s_cur.mark_cursor, 0, max_marks - 1)
                    raw_t_mark = marks[m_idx_safe, 0]
                    bad_mark = has_mark & ((~jnp.isfinite(raw_t_mark)) | (raw_t_mark < t_cur))
                    t_mark = jnp.where(has_mark & (~bad_mark), raw_t_mark, inf_t)
                else:
                    bad_mark = jnp.asarray(False)
                    t_mark = inf_t
                t_exp = jnp.where(
                    s_cur.body.arc_remaining_s > 0.0,
                    t_cur + s_cur.body.arc_remaining_s,
                    inf_t,
                )
                next_t = jnp.maximum(t_cur, jnp.minimum(edge, jnp.minimum(t_mark, t_exp)))
                dt_sub = jnp.maximum(0.0, next_t - t_cur)
                do_step = (dt_sub > 0.0) & (~bad_mark)

                s_stepped, n_it = _batched_swimmer_substep_single(
                    config, s_cur, jnp.where(do_step, dt_sub, 1e-12), xp=jnp
                )
                s_after = jax.tree.map(
                    lambda a, b: jnp.where(do_step, a, b), s_stepped, s_cur
                )
                m_it_next = jnp.maximum(m_it, jnp.where(do_step, n_it, jnp.int32(0)))

                # Exact arc-end hit (aligned with start_arc's <= 1e-12 remaining tolerance so a
                # 1-ULP rounding gap at a coincident mark never drops an arc_ends count).
                hit_exp = (
                    (s_cur.body.arc_remaining_s > 0.0)
                    & (~bad_mark)
                    & ((next_t == t_exp) | (s_after.body.arc_remaining_s <= 1e-12))
                )
                body_after_exp = s_after.body._replace(
                    arc_remaining_s=jnp.where(hit_exp, 0.0, s_after.body.arc_remaining_s)
                )
                s_after = s_after._replace(
                    body=body_after_exp,
                    arc_ends=s_after.arc_ends + hit_exp.astype(jnp.int32),
                    time_s=next_t,
                    valid=s_after.valid & (~bad_mark),
                )

                # Rotational diffusion kick on exact issue boundary
                is_issue_edge = (
                    (next_t == edge)
                    & (~bad_mark)
                    & ((global_tick % jnp.int32(step_ticks)) == jnp.int32(0))
                )
                body_kicked = apply_rotational_diffusion_kick(
                    s_after.body, kick_az, config.rotational_diffusion_per_s, xp=jnp
                )
                body_post_kick = jax.tree.map(
                    lambda a, b: jnp.where(is_issue_edge, a, b), body_kicked, s_after.body
                )
                s_after = s_after._replace(body=body_post_kick)

                # Process all discrete motor marks coincident with next_t (statically skipped
                # when max_marks == 0 so empty mark arrays (B, 0, 7) trace cleanly).
                if max_marks > 0:

                    def _mark_cond(mc: tuple[BatchedSwimmerState, Any]) -> Any:
                        sm, m_loops = mc
                        hm = sm.mark_cursor < mark_count
                        ms = jnp.clip(sm.mark_cursor, 0, max_marks - 1)
                        return (
                            sm.valid
                            & hm
                            & (marks[ms, 0] == next_t)
                            & (m_loops < jnp.int32(max_sub))
                        )

                    def _mark_body(
                        mc: tuple[BatchedSwimmerState, Any],
                    ) -> tuple[BatchedSwimmerState, Any]:
                        sm, m_loops = mc
                        ms = jnp.clip(sm.mark_cursor, 0, max_marks - 1)
                        b_upd = apply_motor_event_mark(
                            sm.body,
                            marks[ms],
                            cmd_rates,
                            hazard_bound=config.hazard_bound,
                            disrupt_tau_s=config.disrupt_tau_s,
                            recover_tau_s=config.recover_tau_s,
                            angle_gain=config.angle_gain,
                            xp=jnp,
                        )
                        return (
                            sm._replace(body=b_upd, mark_cursor=sm.mark_cursor + jnp.int32(1)),
                            m_loops + jnp.int32(1),
                        )

                    s_after, _ = jax.lax.while_loop(
                        _mark_cond, _mark_body, (s_after, jnp.int32(0))
                    )

                # Field exchange sampling on exact exchange-tick boundary
                is_exch_edge = (
                    (next_t == edge)
                    & (~bad_mark)
                    & ((global_tick % jnp.int32(exch_ticks)) == jnp.int32(0))
                )
                g_next = evaluate_world_field_uM(
                    world_params,
                    grid_conc_uM,
                    grid_low_m,
                    grid_spacing_m,
                    grid_periodic_xyz,
                    s_after.body.position_um,
                    s_after.body.heading,
                    s_after.speed_um_per_s,
                    exch_dt,
                    edge,
                    direction_sign,
                    xp=jnp,
                )
                s_after = s_after._replace(
                    local_conc_uM=jnp.where(is_exch_edge, g_next, s_after.local_conc_uM)
                )
                return (s_after, next_t, it_cur + jnp.int32(1), m_it_next)

            st_end, t_end, _, max_it_end = jax.lax.while_loop(
                _sub_cond, _sub_body, (st_t, st_t.time_s, jnp.int32(0), max_it_t)
            )
            st_end = st_end._replace(valid=st_end.valid & (t_end >= edge - 1e-15))
            return (st_end, max_it_end), None

        (st_out, max_it_out), _ = jax.lax.scan(
            _tick_body, (st_in, max_it_in), jnp.arange(step_ticks, dtype=jnp.int32)
        )
        return (st_out, max_it_out), (prop_rates, cmd_rates)

    (final_st, max_iters), (all_prop, all_cmd) = jax.lax.scan(
        _issue_body,
        (st0, jnp.int32(0)),
        (jnp.arange(n_issues, dtype=jnp.int32), imposed_rates, kicks_rad),
    )

    # Exact world energy closure check: (G_end - G_0) + Q_body + Q_rxn - W_bath + W_shaft == 0
    pd_end = gpu_eft.two_word_collapse(final_st.pool_delta_hi, final_st.pool_delta_lo, xp=jnp)
    sp_end = gpu_eft.two_word_collapse(final_st.species_hi, final_st.species_lo, xp=jnp)
    g_end = _compute_swimmer_gibbs_single(config, pd_end, sp_end, xp=jnp)
    dg_hi, dg_lo = gpu_eft.two_diff(g_end, final_st.initial_gibbs_pJ, xp=jnp)
    tot_hi, tot_lo = gpu_eft.two_word_pair_add(
        (dg_hi, dg_lo), (final_st.body_heat_hi, final_st.body_heat_lo), xp=jnp
    )
    tot_hi, tot_lo = gpu_eft.two_word_pair_add(
        (tot_hi, tot_lo), (final_st.reaction_heat_hi, final_st.reaction_heat_lo), xp=jnp
    )
    tot_hi, tot_lo = gpu_eft.two_word_pair_add(
        (tot_hi, tot_lo), (-final_st.bath_work_hi, -final_st.bath_work_lo), xp=jnp
    )
    tot_hi, tot_lo = gpu_eft.two_word_pair_add(
        (tot_hi, tot_lo), (final_st.shaft_work_hi, final_st.shaft_work_lo), xp=jnp
    )
    closure_pJ = gpu_eft.two_word_collapse(tot_hi, tot_lo, xp=jnp)
    return final_st, all_prop, all_cmd, closure_pJ, max_iters


class BatchedSwimmerWindow:
    """Compile-once batched multi-step swimmer window executor on deterministic GPU or CPU.

    Compiles a single ``jax.jit(jax.vmap(...))`` multi-issue window rollout on the requested
    execution device (``cpu`` or deterministic ``gpu``) with zero per-tick host dispatch and
    zero recompilation when runtime ``WorldFieldParams`` geometries change.
    """

    def __init__(self, config: BatchedSwimmerConfig) -> None:
        if config.backend not in ("cpu", "gpu"):
            raise ConfigError(
                f"live_session_invalid_backend: expected 'cpu' or 'gpu', got {config.backend!r}"
            )
        if config.backend == "gpu" and not row_checks.has_gpu_deterministic_ops_flag():
            raise ConfigError(
                "live_session_cpu_only: BatchedSwimmerWindow on GPU requires XLA_FLAGS to "
                f"unambiguously set {row_checks.GPU_DETERMINISTIC_FLAG}"
            )
        self._config = config
        self._device = execution_device(config.backend)
        self._compile_count = 0

        def _batched_fn(state: BatchedSwimmerState, inputs: BatchedSwimmerInputs):
            self._compile_count += 1

            def _one(st, pol, sgn, tid, base_r, imp_r, kck, mrk, mcnt):
                return _advance_one_swimmer_window(
                    config,
                    st,
                    inputs.world_params,
                    inputs.grid_conc_uM,
                    inputs.grid_low_m,
                    inputs.grid_spacing_m,
                    inputs.grid_periodic_xyz,
                    pol,
                    sgn,
                    tid,
                    base_r,
                    imp_r,
                    kck,
                    mrk,
                    mcnt,
                    inputs.lookup,
                )

            return jax.vmap(_one)(
                state,
                inputs.policies,
                inputs.direction_signs,
                inputs.table_ids,
                inputs.baseline_rates,
                inputs.imposed_rates,
                inputs.kicks_rad,
                inputs.marks,
                inputs.mark_counts,
            )

        self._jitted = jax.jit(_batched_fn)

    @property
    def config(self) -> BatchedSwimmerConfig:
        return self._config

    @property
    def device(self) -> Any:
        return self._device

    @property
    def compile_count(self) -> int:
        return self._compile_count

    def initial_state(
        self,
        headings: np.ndarray,
        *,
        initial_conc_uM: np.ndarray | float = 18.5,
        positions_um: np.ndarray | None = None,
    ) -> BatchedSwimmerState:
        """Build an initialized ``BatchedSwimmerState`` for ``B = len(headings)`` swimmers."""
        cfg = self._config
        h_arr = np.asarray(headings, dtype=np.float64)
        if h_arr.ndim != 2 or h_arr.shape[1] != 3:
            raise ConfigError(f"live_session_invalid_heading: expected [B, 3], got {h_arr.shape}")
        b_size = int(h_arr.shape[0])
        pos_arr = (
            np.zeros((b_size, 3), dtype=np.float64)
            if positions_um is None
            else np.asarray(positions_um, dtype=np.float64)
        )
        bodies = [
            DiscreteMotorBundleState.initialize(
                h_arr[i], n_shafts=cfg.n_shafts, position_um=pos_arr[i]
            )
            for i in range(b_size)
        ]
        batched_body = DiscreteMotorBundleState(
            *(
                np.stack([getattr(bd, f) for bd in bodies], axis=0)
                for f in DiscreteMotorBundleState._fields
            )
        )
        ns = len(cfg.pool_ref_mM)
        nm = len(cfg.species_ref_uM)
        pool_delta0 = np.zeros((b_size, ns), dtype=np.float64)
        species0 = np.broadcast_to(
            np.asarray(cfg.species_ref_uM, dtype=np.float64)[None, :], (b_size, nm)
        ).copy()
        conc = (
            np.full(b_size, float(initial_conc_uM), dtype=np.float64)
            if np.ndim(initial_conc_uM) == 0
            else np.asarray(initial_conc_uM, dtype=np.float64)
        )
        g0 = np.array(
            [
                float(_compute_swimmer_gibbs_single(cfg, pool_delta0[i], species0[i], xp=np))
                for i in range(b_size)
            ],
            dtype=np.float64,
        )
        z_b = np.zeros(b_size, dtype=np.float64)
        return BatchedSwimmerState(
            body=batched_body,
            pool_delta_hi=pool_delta0,
            pool_delta_lo=np.zeros_like(pool_delta0),
            species_hi=species0,
            species_lo=np.zeros_like(species0),
            local_conc_uM=conc,
            speed_um_per_s=z_b.copy(),
            exposure_hi=z_b.copy(),
            exposure_lo=z_b.copy(),
            distance_hi=z_b.copy(),
            distance_lo=z_b.copy(),
            body_heat_hi=z_b.copy(),
            body_heat_lo=z_b.copy(),
            reaction_heat_hi=z_b.copy(),
            reaction_heat_lo=z_b.copy(),
            bath_work_hi=z_b.copy(),
            bath_work_lo=z_b.copy(),
            shaft_work_hi=z_b.copy(),
            shaft_work_lo=z_b.copy(),
            viscous_heat_hi=z_b.copy(),
            viscous_heat_lo=z_b.copy(),
            warm_start=bpc.MotorGroupWarmStart(
                j0=z_b.copy(),
                j1=z_b.copy(),
                cw_cache=np.full(b_size, -1, dtype=np.int32),
            ),
            mark_cursor=np.zeros(b_size, dtype=np.int32),
            substeps=np.zeros(b_size, dtype=np.int32),
            arc_ends=np.zeros(b_size, dtype=np.int32),
            time_s=z_b.copy(),
            valid=np.ones(b_size, dtype=bool),
            initial_gibbs_pJ=g0,
        )

    def advance(
        self,
        state: BatchedSwimmerState,
        inputs: BatchedSwimmerInputs,
    ) -> BatchedSwimmerResult:
        """Execute a batched multi-issue window on ``self.device`` without per-tick dispatch."""
        if self._config.backend == "gpu" and not row_checks.has_gpu_deterministic_ops_flag():
            raise ConfigError(
                "live_session_cpu_only: BatchedSwimmerWindow on GPU requires XLA_FLAGS to "
                f"unambiguously set {row_checks.GPU_DETERMINISTIC_FLAG}"
            )
        dev_state = jax.device_put(state, self._device)
        dev_inputs = jax.device_put(inputs, self._device)
        final_st, all_prop, all_cmd, closure_pJ, max_iters = self._jitted(dev_state, dev_inputs)
        jax.block_until_ready((final_st, all_prop, all_cmd, closure_pJ, max_iters))
        return BatchedSwimmerResult(
            state=final_st,
            proposed_rates=all_prop,
            applied_rates=all_cmd,
            world_energy_closure_pJ=closure_pJ,
            max_motor_newton_iters=max_iters,
            compile_count=self._compile_count,
            backend=self._config.backend,
        )


def advance_batched_gpu(
    config: BatchedSwimmerConfig,
    state: BatchedSwimmerState,
    inputs: BatchedSwimmerInputs,
    *,
    window: BatchedSwimmerWindow | None = None,
) -> BatchedSwimmerResult:
    """Module-level convenience entry point matching ``LiveMotorSession.advance_batched_gpu``."""
    return LiveMotorSession.advance_batched_gpu(config, state, inputs, window=window)


__all__ = [
    "BatchedSwimmerConfig",
    "BatchedSwimmerInputs",
    "BatchedSwimmerResult",
    "BatchedSwimmerState",
    "BatchedSwimmerWindow",
    "BodyPropulsionState",
    "BodyPropulsionStep",
    "CHEBYSHEV_DEGREE5_WEIGHTS",
    "DiscreteMotorBundleState",
    "DivisionThresholdRule",
    "GrandResistanceCoupling",
    "ISSUE_POLICY_DIRECT",
    "ISSUE_POLICY_FILTERED",
    "ISSUE_POLICY_LINEAR",
    "ISSUE_POLICY_LOOKUP",
    "ISSUE_POLICY_MAP",
    "LiveControlUpdateResult",
    "LiveDivisionEvent",
    "LiveDivisionResult",
    "LiveExtentsReadout",
    "LiveFieldReadout",
    "LiveFieldSample",
    "LiveGrowthRateSnapshot",
    "LiveMotorSession",
    "LivePortPositionSnapshot",
    "LiveRotorControlSnapshot",
    "LiveSegmentExtents",
    "LiveSegmentResult",
    "PiecewiseChebyshevLookup",
    "PortBoundaryMapping",
    "PropulsionCoupling",
    "PropulsionMobilityCoupling",
    "WorldFieldParams",
    "advance_batched_gpu",
    "advance_swimmer_motion",
    "apply_motor_event_mark",
    "apply_rotational_diffusion_kick",
    "evaluate_world_field_uM",
    "perpendicular_unit",
    "select_issue_command",
    "spherocylinder_body_resistance_si",
    "spherocylinder_grand_resistance",
]
