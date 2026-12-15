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
import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any, Literal

import jax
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
from cells.laws.mechanics import overdamped_rotor as rotor_law
from cells.laws.reactions import rapid_proton_buffer as proton_closure
from cells.models import surface_pump_v3
from cells.numerics import clock_instants, surface_imex
from cells.numerics import continuum_grid as cg
from cells.operators import cell_growth as growth_op_mod
from cells.operators import continuum_field_exchange as cfe
from cells.operators import species_reactions as rxn_op_mod
from cells.records import io as records_io
from cells.registry.models import get_model

SUPPORTED_MODELS = frozenset((pump_v3_spec.MODEL_ID, composite_spec.MODEL_ID))
_FIXED_DT_ALWAYS = frozenset((cfe.LAW_ID,))
_LIQUID_ROUTING_ID = "cells.operator.liquid_routing@1"
_PN_NM_PER_N_M = 1e21
_AXIS_BOUNDARY_RULES = ("strict", "periodic", "reflect", "clamp")
_EQUIL_SYM_RTOL = 1e-12
_EQUIL_MIN_EIG = 1e-12
_ORIENTATION_TOL = 1e-10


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


def _strict_int(value: Any, where: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"live_session_invalid_control: {where} must be a strict integer")
    if type(value) is int:
        return value
    if isinstance(value, np.integer):
        return int(value)
    raise ConfigError(f"live_session_invalid_control: {where} must be a strict integer, got {value!r}")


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

        validated = windows._validate_simulation_spec(spec)
        declaration = _extract_rotor_declaration(validated)

        # Execution preflight checks (fail-closed, §5.2) before touching EventGrid.
        if validated.execution.backend != "cpu":
            raise ConfigError(
                "live_session_cpu_only: LiveMotorSession supports CPU FP64 execution only in v1 "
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

        if req_dir == "auto":
            enable_dir = has_turned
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
            enable_res = has_couplings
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
            enable_drag = has_live_drag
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
                self._port_overlay = self._assemble_port_overlay(
                    self._current_port_pos, ckpt.time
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
        self._closed = True

    def __enter__(self) -> LiveMotorSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise ConfigError("live_session_closed: LiveMotorSession has been closed")

    def _require_continuum_field(self) -> None:
        if not self._has_continuum_field or self._field_decl is None:
            raise ConfigError(
                f"live_session_no_continuum_field: session does not declare {cfe.LAW_ID}"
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
    def current_port_positions(self) -> LivePortPositionSnapshot | None:
        if not self._has_continuum_field:
            return None
        if self._live_ports:
            return self._port_history[-1]
        pos_map = {
            pid: _eval_waypoints_at_step(self._orig_port_waypoints[pid], self.step_index, self.dt)
            for pid in self._port_ids
        }
        zero_i3 = MappingProxyType({pid: (0, 0, 0) for pid in self._port_ids})
        false_b3 = MappingProxyType({pid: (False, False, False) for pid in self._port_ids})
        return LivePortPositionSnapshot(
            time=self.time,
            step_index=self.step_index,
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
        return MappingProxyType(caps)

    # ------------------------------------------------------------------ control assembly helpers

    def _combined_overlay(self) -> dict[str, np.ndarray]:
        if not self._port_overlay and not self._growth_overlay:
            return self._rotor_overlay
        out = dict(self._rotor_overlay)
        if self._port_overlay:
            out.update(self._port_overlay)
        if self._growth_overlay:
            out.update(self._growth_overlay)
        return out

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

    def _validate_propulsion_against_loads(
        self,
        propulsion: Mapping[str, PropulsionCoupling],
        resistance: Mapping[str, tuple[tuple[float, ...], ...]],
        drag: Mapping[str, float],
    ) -> None:
        """Enforce complete-block matching and equilibrated Schur-complement consistency for every
        attached `GrandResistanceCoupling` against candidate `(resistance, drag)` before committing.
        `PropulsionMobilityCoupling` is a kinematic-only map whose validation checks rotor-ID
        membership and optional `coupling_id` rotor-set match without cross-checking loads."""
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
        self._validate_propulsion_against_loads(checked, resistance, drag)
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
        self._verify_control_domain(
            new_overlay | self._port_overlay | self._growth_overlay, self.time
        )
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
        self._require_open()
        self._require_continuum_field()
        rules, margins = _resolve_boundary_rules(
            boundary_mode,
            wall_margin_m,
            self._field_low_m,
            self._field_high_m,
            self._field_periodic_xyz,
        )
        cur_snap = self.current_port_positions
        assert cur_snap is not None
        raw_pos = self._parse_port_positions_input(positions, base_positions=cur_snap.positions_m)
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

    def _prepare_port_update(
        self,
        positions: Mapping[str, Any] | Sequence[Sequence[float]] | np.ndarray,
        *,
        boundary_mode: str | Sequence[str] = "strict",
        wall_margin_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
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
        step = self.step_index
        k_exch = self._exchange_interval_steps
        if step == 0:
            raise ConfigError(
                "live_session_initial_port_position_immutable: initial port positions at t=0 "
                "(step_index=0) are bound into initialise(spec); declare initial_position_m in "
                "spec and relocate ports at exchange boundaries step_index = m * K_exch (m >= 1)"
            )
        if step % k_exch != 0:
            raise ConfigError(
                f"live_session_mid_exchange_port_update: port positions may only be updated at "
                f"exchange-interval boundaries step_index % {k_exch} == 0 (current step_index={step})"
            )

        mapping = self.map_port_positions(
            positions, boundary_mode=boundary_mode, wall_margin_m=wall_margin_m
        )

        # Validate stencils & overlap mode before committing.
        p = self._host_layout
        shape_xyz = tuple(int(v) for v in self._field_decl.grid.shape)
        n_vox = shape_xyz[0] * shape_xyz[1] * shape_xyz[2]
        k_st = int(self._checkpoint.state.field_anchored_voxels.shape[1])
        idx, w = cg.compute_stencils(
            mapping.positions_array_m,
            p.field_low_m,
            p.field_spacing_m,
            shape_xyz,
            p.field_periodic_xyz,
            p.field_port_footprint_kind,
            p.field_port_gaussian_sigma_m,
            k_st,
            xp=np,
        )
        if self._field_decl.overlap_mode == cfe.OVERLAP_DISJOINT:
            if bool(cg.footprints_overlap(idx, w, xp=np)):
                raise ConfigError(
                    "live_session_overlapping_ports_disjoint_mode: candidate live port positions "
                    "produce overlapping active stencils in overlap_mode='disjoint_only'"
                )
        else:
            sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, xp=np)
            if not bool(np.all(np.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate live port positions produced "
                    "non-finite or out-of-range Law A* overlap partition sigma_p"
                )

        new_pos_dict = dict(mapping.positions_m)
        new_port_overlay = self._assemble_port_overlay(new_pos_dict, self.time)

        # Compute updated cumulative wrap/reflection counters (replacing same-step live tail
        # ONLY for ports explicitly supplied in this update; preserving omitted ports' counters).
        updated_pids = (
            frozenset(positions.keys())
            if isinstance(positions, Mapping)
            else frozenset(self._port_ids)
        )
        prev_same_live = (
            self._live_port_updates[-1]
            if self._live_port_updates and self._live_port_updates[-1].step_index == step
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
            step_index=step,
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
        new_pos_dict, snap, new_port_overlay, new_wraps, new_refs = self._prepare_port_update(
            positions, boundary_mode=boundary_mode, wall_margin_m=wall_margin_m
        )
        self._verify_control_domain(
            self._rotor_overlay | new_port_overlay | self._growth_overlay, self.time
        )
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

    def _validate_growth_step_checks(
        self,
        history: Sequence[LiveGrowthRateSnapshot],
        *,
        steps: np.ndarray | None = None,
        stop_time: float | None = None,
    ) -> Any:
        """Bind and execute the exact model `bind_step_checks` (including area-scaled
        explicit-rate stability bounds from `cell_growth.inner_check_spec`) over the realized
        growth schedule before committing a live growth update or segment."""
        sched = self._growth_schedules_from_history(history, stop_time=stop_time)
        base_exp = self._base_spec.experiment
        new_ops = tuple(
            composite_spec.OperatorSchedule(op_s.law, sched)
            if op_s.law == growth_op_mod.LAW_ID
            else op_s
            for op_s in base_exp.operators
        )
        check_exp = replace(base_exp, operators=new_ops, observation_times=(0.0,))
        check_exec = replace(
            self._base_spec.execution,
            max_steps=max(
                int(self._base_spec.execution.max_steps),
                int(self._base_grid.last_nominal) + len(history) + 5,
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
        new_vols, new_areas, snap, new_ov = self._prepare_growth_update(growth_rates)
        self._verify_control_domain(self._rotor_overlay | self._port_overlay | new_ov, self.time)
        cand_step_checks = self._validate_growth_step_checks(self._candidate_growth_history(snap))
        return self._commit_growth_update(new_vols, new_areas, snap, new_ov, cand_step_checks)

    def set_propulsion_couplings(
        self, propulsion: Mapping[str, PropulsionCoupling]
    ) -> None:
        """Atomically replace declared hydrodynamic propulsion couplings after full validation."""
        self._require_open()
        cand = self._validate_propulsion_map(
            propulsion, self._current_resistance, self._current_drag
        )
        self._propulsion = cand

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

        self._verify_control_domain(new_rotor_ov | new_port_ov | new_growth_ov, self.time)
        cand_growth_step_checks = (
            self._validate_growth_step_checks(self._candidate_growth_history(growth_snap))
            if has_growth and growth_snap is not None
            else None
        )

        # Atomic commit.
        rotor_snap = (
            self._commit_rotor_update(
                new_dirs, new_res, new_drag, new_torque, new_locked, new_rotor_ov
            )
            if has_rotor
            else None
        )
        committed_port_snap = (
            self._commit_port_update(new_pos_dict, port_snap, new_port_ov, new_wraps, new_refs)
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
        return LiveControlUpdateResult(
            rotors=rotor_snap, ports=committed_port_snap, growth=committed_growth_snap
        )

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
        if self._live_growth:
            self._validate_growth_step_checks(
                self._growth_history, steps=seg_steps, stop_time=float(t_applied)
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
        dur = _positive_real(duration, "duration", prefix="live_session_invalid_time")
        return self.advance_to(self.time + dur, observe=observe)

    def advance_to(
        self,
        t_mark: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance the session from `self.time` to `t_mark` under the currently staged controls.

        Segment-atomic: if any chunk fails domain or ledger checks, raises `NumericalError`
        without mutating `self.checkpoint`, `self.diagnostics`, or `self.control_history`.
        """
        self._require_open()
        blas_threads.verify_pinned("LiveMotorSession.advance_to")
        started = perf_counter()

        start_time = self.time
        start_step = self.step_index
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
            )
            if self._propulsion
            else None
        )
        analysis_seconds = perf_counter() - analysis_started

        # Segment-atomic commit.
        new_checkpoint = Checkpoint(
            chunk_state,
            self._checkpoint.layout,
            float(t_applied),
            chunk_step,
            schedule.event_index(self._base_spec, float(t_applied)),
        )
        self._checkpoint = new_checkpoint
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

        idx, w = cg.compute_stencils(
            mapping.positions_array_m,
            p.field_low_m,
            p.field_spacing_m,
            shape_xyz,
            p.field_periodic_xyz,
            p.field_port_footprint_kind,
            p.field_port_gaussian_sigma_m,
            k_st,
            xp=np,
        )
        if isinstance(self._field_op, cfe.BufferedContinuumFieldExchange):
            # Exact arithmetic of continuum_field_exchange.py:apply_event_buffered / apply_event_increment.
            if bool(p.field_enforce_disjoint) and bool(cg.footprints_overlap(idx, w, xp=np)):
                raise ConfigError(
                    "live_session_overlapping_ports_disjoint_mode: candidate positions overlap "
                    "in overlap_mode='disjoint_only'"
                )
            sigma_raw, _ = cg.compute_overlap_partitions(idx, w, n_vox, xp=np)
            if not bool(np.all(np.isfinite(sigma_raw) & (sigma_raw > 0.0) & (sigma_raw <= 1.0))):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions produced non-finite "
                    "or out-of-range Law A* overlap partition sigma_p"
                )
            sigma = np.asarray(sigma_raw, dtype=np.float64)
            if is_increment:
                n_in, delta_samp = cg.sample_ports_partitioned_increment(
                    d_grid, n_base, idx, w, sigma, xp=np
                )
                c_tot_in = (n_base[:, None] + delta_samp) / p.field_voxel_volume_pL
            else:
                n_in = cg.sample_ports_partitioned(grid, idx, w, sigma, xp=np)
                c_tot_in = n_in / (sigma[None, :] * p.field_voxel_volume_pL)
            if not (
                bool(np.all(np.isfinite(n_in) & (n_in > 0.0)))
                and bool(np.all(np.isfinite(c_tot_in) & (c_tot_in > 0.0)))
            ):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions sampled non-positive "
                    "or non-finite continuum inventory"
                )
            bp = cfe._closure_params_from_layout(p)
            if bp.bind_idx.shape[0] > 0:
                _, x_in_free, forms_in_free, ok_samp_eq = cg.solve_buffered_equilibrium(
                    cg._gather_rows(c_tot_in, bp.lig_idx, xp=np),
                    cg._gather_rows(c_tot_in, bp.bind_idx, xp=np),
                    bp,
                    xp=np,
                )
                c_sample = cg._place_rows(c_tot_in, bp.lig_idx, x_in_free, xp=np)
                c_sample = cg._place_rows(c_sample, bp.bind_idx, forms_in_free[:, 0, :], xp=np)
                if not (
                    bool(np.all(ok_samp_eq))
                    and bool(np.all(np.isfinite(c_sample) & (c_sample > 0.0)))
                ):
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
                n_in = n_base[:, None] + delta_samp
                c_sample = n_in / p.field_voxel_volume_pL
            else:
                n_in = cg.sample_ports(grid, idx, w, xp=np)
                c_sample = n_in / p.field_voxel_volume_pL
        else:
            # Exact arithmetic of continuum_field_exchange.py:1756-1765 (Adviser Amendment 2).
            sigma_raw, _ = cg.compute_overlap_partitions(idx, w, n_vox, xp=np)
            if not bool(np.all(np.isfinite(sigma_raw) & (sigma_raw > 0.0) & (sigma_raw <= 1.0))):
                raise ConfigError(
                    "live_session_invalid_port_position: candidate positions produced non-finite "
                    "or out-of-range Law A* overlap partition sigma_p"
                )
            sigma = np.asarray(sigma_raw, dtype=np.float64)
            if is_increment:
                n_in, delta_samp = cg.sample_ports_partitioned_increment(
                    d_grid, n_base, idx, w, sigma, xp=np
                )
                c_sample = (n_base[:, None] + delta_samp) / p.field_voxel_volume_pL
            else:
                n_in = cg.sample_ports_partitioned(grid, idx, w, sigma, xp=np)
                c_sample = n_in / (sigma[None, :] * p.field_voxel_volume_pL)

        proton_row = self._declared_proton_row()
        if proton_row is not None and proton_row in self._field_species_ids:
            h_fidx = self._field_species_ids.index(proton_row)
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
    ) -> Mapping[str, BodyPropulsionState]:
        validated_q: dict[str, np.ndarray] = {}
        if orientations is not None:
            if not isinstance(orientations, Mapping):
                raise ConfigError(
                    "live_session_invalid_orientation: orientations must be a mapping "
                    "{body_id: 3x3 SO(3) matrix}"
                )
            for bid, q_raw in orientations.items():
                if bid not in self._propulsion:
                    raise ConfigError(
                        f"live_session_invalid_orientation: unknown propulsion body_id {bid!r}"
                    )
                validated_q[bid] = _validate_orientation_matrix(q_raw, f"orientations[{bid!r}]")

        out: dict[str, BodyPropulsionState] = {}
        for body_id, coupling in self._propulsion.items():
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
        omega_all = self._instantaneous_omega(self._checkpoint.state, self.time)
        return self._build_propulsion_states(omega_all, orientations=orientations)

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
        horizon, realized off-grid boundaries, active right-continuous live rotor controls, and
        prescribed-prefix + live-suffix continuum port trajectories.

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
        return records_io.write_snapshot(directory, snap_spec, ckpt)

    @classmethod
    def load_snapshot(
        cls,
        directory: str | Path,
        *,
        policy: WindowPolicy = DEFAULT_POLICY,
        live_ports: bool | Literal["auto"] = "auto",
        live_growth: bool | Literal["auto"] = "auto",
        propulsion: Mapping[str, PropulsionCoupling] | None = None,
    ) -> LiveMotorSession:
        """Restore a `LiveMotorSession` from a standard schema-v1 snapshot directory (no D239
        `continuity=` bypass).

        Persistence contract: reproduces bitwise-identical (0-ULP) numerical continuation under
        identical subsequent control/position inputs. Re-pass `propulsion=...` when body-velocity
        readouts are needed after restart; caller-owned pose/orientation, controller memory/RNG,
        and host wrap/reflection counters are not persisted in schema-v1 `manifest.json`.
        """
        saved = records_io.load_snapshot(directory)
        declaration = _extract_rotor_declaration(saved.spec)
        return cls(
            saved.spec,
            policy=policy,
            live_direction=bool(declaration.scheduled_direction),
            live_resistance=bool(declaration.scheduled_resistance),
            live_drag=bool(declaration.scheduled_drag),
            live_ports=live_ports,
            live_growth=live_growth,
            propulsion=propulsion,
            checkpoint=saved.checkpoint,
        )


__all__ = [
    "BodyPropulsionState",
    "GrandResistanceCoupling",
    "LiveControlUpdateResult",
    "LiveExtentsReadout",
    "LiveFieldReadout",
    "LiveFieldSample",
    "LiveGrowthRateSnapshot",
    "LiveMotorSession",
    "LivePortPositionSnapshot",
    "LiveRotorControlSnapshot",
    "LiveSegmentExtents",
    "LiveSegmentResult",
    "PortBoundaryMapping",
    "PropulsionCoupling",
    "PropulsionMobilityCoupling",
    "spherocylinder_body_resistance_si",
    "spherocylinder_grand_resistance",
]
