"""Neutral hook specifications, serialization helpers, CPU references, and CUDA ABI contracts.

Defines pure-Python + NumPy foundations (zero JAX, zero CUDA runtime requirement)
for the optional, statically-gated extensions to ``cells.execution.cuda_fused``:

- **Hook A (``kernels/lut_hook.cuh``):** Optional 3D tensor-product polynomial
  coupled-activity lookup table (L2-resident read-only global buffer accessed via
  ``__ldg``) with closed-form pair / exact contact-patch fallbacks, plus opposing /
  split bound-fraction ion readout mode.
- **Hook B (``kernels/hydro_5x5.cuh``):** Optional 5-shaft rigid/viscoelastic
  Stokes-pivot hydrodynamics with register-resident 5x5 Cholesky-damped interior
  Newton solver, ``SO(3)`` Rodrigues kinematics, exact viscoelastic bundle-shear
  storage/dissipation accounting, and Shepperd ``xyzw`` quaternion extraction.
- **Hook C (``kernels/discrete_jump.cuh``):** Optional hybrid continuous-ODE +
  discrete integer-molecule Poisson midpoint stepper with stateless counter-based
  SplitMix64 hazard channels, exact secant-reservoir detailed balance, warp-parallel
  deterministic min-index reduction, and exact FMA-immune EFT ledger closure.
- **Hook D (``kernels/poisson_stream.cuh``):** Optional zero-heap streaming
  Poisson refresh queue (``<= 20`` streams, ``408 B/cell``), Lewis-Shedler thinning
  hook with monotonicity and support-bound auditing, reversible bidirectional
  mark-switch policy, and deterministic imposed direction-tape replay reading
  persistent per-device global lookup tables via ``__ldg``.

===============================================================================
C++ Device Function ABI Contracts (``namespace cells_cuda_fused``)
===============================================================================

All four parallel CUDA headers include ``"common.cuh"`` (which includes the
generated ``"fused_graph.cuh"``) and compile out completely via ``if constexpr``
when their compile-time feature switches are ``0`` (guaranteeing 0-ULP invariance
on disabled graphs).

1. Unified Device Error Codes (``common.cuh``)
----------------------------------------------
Existing codes ``1..23`` remain unchanged. New hook codes:
  - ``ERR_LUT_OUT_OF_DOMAIN        = 24`` (Hook A out-of-cube under FAIL_CLOSED)
  - ``ERR_PIVOT_SOLVE_FAILED       = 25`` (Hook B Cholesky/Newton/balance failure)
  - ``ERR_JUMP_STEP_FAILED         = 26`` (Hook C refinement/copy/hazard failure)
  - ``ERR_THINNED_TIME_NONMONOTONIC = 27`` (Hook D non-monotonic thinned proposal)
  - ``ERR_SUPPORT_BOUND_VIOLATION  = 28`` (Hook D local/reverse support violation)
  - ``ERR_DIRECTION_TAPE_INVALID   = 29`` (Hook D invalid direction-tape token)

New negative host API return codes (existing ``-1..-11`` unchanged):
  - ``HOST_ERR_DIRECTION_TAPE_LENGTH = -12``
  - ``HOST_ERR_SMEM_EXCEEDED         = -13``
  - ``HOST_ERR_DEVICE_TABLE_MISSING  = -14``

2. Hook A Contract — ``kernels/lut_hook.cuh``
---------------------------------------------
Compile-time constants emitted in ``fused_graph.cuh``:
  - ``constexpr int HAS_COUPLED_LUT`` (0 or 1)
  - ``constexpr int ION_READOUT_MODE`` (0 = electrical logistic, 1 = split bound fraction)
  - ``constexpr int LUT_BINS``, ``LUT_DEGREE``, ``LUT_N_TERMS``, ``LUT_FALLBACK_MODE``,
    ``LUT_PATCH_SIZE``, ``LUT_HAS_COEFFS``, ``LUT_HAS_PATCH_COUPLING``
  - ``constexpr double LUT_MIN``, ``LUT_STEP``, ``LUT_MAX``, ``LUT_COORD_OFF``,
    ``LUT_INV_COORD_SCALE``, ``LUT_CORR_RHO``, ``LUT_CORR_G``
  - ``constexpr double ion_readout_elec_ref``, ``ion_readout_bound_ref``,
    ``ion_readout_elec_weight``, ``ion_readout_bound_weight``
  - ``__constant__ double c_lut_class_weights[3]``
  - ``__constant__ double c_lut_patch_coupling[LUT_PATCH_SIZE > 0 ? LUT_PATCH_SIZE : 1]
                                              [LUT_PATCH_SIZE > 0 ? LUT_PATCH_SIZE : 1]``
  - Read-only global buffer layout (indexed flat via ``__ldg``):
    ``cell_base = (((ix * LUT_BINS + iy) * LUT_BINS + iz) * 3 + cls) * LUT_N_TERMS``

Required device functions:
  - ``template <int DEGREE>``
    ``__device__ __forceinline__ double eval_poly3d_horner(``
    ``    const double* __restrict__ coeffs, double u, double v, double w);``
    (Monomial order: outer ``i=0..D``, middle ``j=0..D-i``, inner ``k=0..D-i-j`` for
    ``u^i v^j w^k``; reverse nested Horner scan using ``__ldg(&coeffs[idx])``.)
  - ``__device__ __noinline__ bool eval_coupled_activity_fallback(``
    ``    const double p[3], int cls, double &out);``
  - ``__device__ __forceinline__ bool eval_coupled_activity_one(``
    ``    const double* __restrict__ d_coupled_lut, const double p[3], int cls, double &out);``
  - ``__device__ __forceinline__ bool eval_coupled_activity_all(``
    ``    const double* __restrict__ d_coupled_lut, const double p[3], double out[3]);``
  - ``__device__ __forceinline__ double eval_split_ion_readout(``
    ``    double e_ion, double x_bound, double x_free);``

3. Hook B Contract — ``kernels/hydro_5x5.cuh``
----------------------------------------------
Compile-time constants & ``__constant__`` tables emitted in ``fused_graph.cuh``:
  - ``constexpr int HAS_STOKES_PIVOT`` (0 or 1)
  - ``constexpr int PIVOT_MAX_NEWTON_ITERS``, ``PIVOT_USE_EXACT_HELICAL``
  - ``constexpr double pivot_visco_tau_s``, ``pivot_visco_stiffness``,
    ``pivot_newton_tol``, ``pivot_residual_tol``, ``pivot_force_torque_tol``,
    ``pivot_min_heat_tol``
  - ``__constant__ double c_pivot_R[32][5][5]``, ``c_pivot_body[32][2][5]``,
    ``c_pivot_link[32][5]``, ``c_pivot_ratio[32]``, ``c_pivot_axis[5][2]``,
    ``c_pivot_drag[2]`` (total 10,592 B when enabled; ``[1]`` sentinels when disabled)

Required struct and device functions:
  - ``struct PivotPoint`` with fields:
    ``double j[5], speed, spin, rate_perp[2], abs_omega[5], rel_omega[5],``
    ``shaft_current_mM_s, delivered_work_pJ_s, motor_heat_pJ_s, fluid_viscous_pJ_s,``
    ``hinge_heat_pJ_s, storage_pJ, shape_target[2], max_residual; int newton_iters;``
  - ``__device__ __forceinline__ void assemble_stokes_pivot_system(``
    ``    int mask, const double shape[2], double M[5][5], double bias_work[5]);``
  - ``__device__ __forceinline__ bool cholesky_solve_5x5(``
    ``    const double H[5][5], const double rhs[5], double x[5]);``
  - ``__device__ __noinline__ bool stokes_pivot_solve(``
    ``    const int active[5], double drv, double h_free_mM, const double shape[2],``
    ``    PivotPoint &out);``
  - ``__device__ __forceinline__ void stokes_pivot_travel(``
    ``    Vec3 &x, Vec3 &h, Vec3 &tangent, double shape[2], const PivotPoint &pt,``
    ``    double dt, double &delta_storage_pJ, double &hinge_heat_pJ);``
  - ``__device__ __forceinline__ void stokes_pivot_kick(``
    ``    Vec3 &h, Vec3 &tangent, double dtheta, double azimuth);``

4. Hook C Contract — ``kernels/discrete_jump.cuh``
--------------------------------------------------
Compile-time constants & compact tables emitted in ``fused_graph.cuh``:
  - ``constexpr int HAS_DISCRETE_JUMPS`` (0 or 1), ``N_JUMP_SPECIES``,
    ``N_JUMP_CHANNELS``, ``N_ACTIVITY_GROUPS``, ``JUMP_MAX_MIDPOINT_ITERS``,
    ``JUMP_REPLACES_SITE_PAIRS``
  - ``constexpr uint32_t JUMP_PRNG_CH_OFFSET``, ``constexpr uint64_t JUMP_PRNG_SALT``
  - ``constexpr double QUANTUM_UM``, ``JUMP_MIDPOINT_TOL_S``, ``JUMP_HAZARD_OVERSHOOT_TOL``
  - Compact tables: ``c_jump_sp_idx[N_JUMP_SPECIES]`` (int16_t),
    ``c_jump_init_copies[N_JUMP_SPECIES]`` (int32_t),
    ``c_jump_src/dst/cin/cout/prxn/grp[N_JUMP_CHANNELS]`` (int16_t),
    ``c_jump_cls/dir/rev/psgn[N_JUMP_CHANNELS]`` (int8_t),
    ``c_jump_rate_const[N_JUMP_CHANNELS]`` (double),
    ``c_jump_grp_cls[N_ACTIVITY_GROUPS]`` (int8_t),
    ``c_jump_grp_shift[N_ACTIVITY_GROUPS][N_CLASSES]`` (double)

Required structs and device functions:
  - ``__device__ __forceinline__ uint64_t splitmix64_step(uint64_t z);``
  - ``__device__ __forceinline__ double splitmix64_u01(uint64_t key, uint32_t ch, uint32_t ord);``
  - ``__device__ __forceinline__ double splitmix64_exp_threshold(``
    ``    uint64_t key, uint32_t ch, uint32_t ord);``
  - ``__device__ __forceinline__ double secant_reservoir(double z, double delta);``
  - ``__device__ __forceinline__ void warp_argmin(``
    ``    double h_val, int ch_val, double &min_h, int &min_ch);``
  - ``struct WarpJumpSmem`` containing ``remaining[N_JUMP_CHANNELS]``,
    ``rate[N_JUMP_CHANNELS]``, ``fired[N_JUMP_CHANNELS]``, ``copies[N_JUMP_SPECIES]``,
    ``rem_conc[N_JUMP_SPECIES]``, ``group_act[N_ACTIVITY_GROUPS]`` (sized to ``[1]``
    sentinels when ``HAS_DISCRETE_JUMPS == 0``).
  - ``eval_jump_channel_propensity(...)``, ``jump_fire(...)``, and hybrid midpoint
    steppers booking internal-species secant heat into ``disc_signal``, external-port
    bath work into ``disc_exchange`` + ``view_additional_bath_pJ``, and all port
    molar deltas into ``correction[port]`` (matching ``channel_heat_physical`` with
    zero double-counting).

5. Hook D Contract — ``kernels/poisson_stream.cuh``
---------------------------------------------------
Compile-time constants & tiny ``__constant__`` arrays emitted in ``fused_graph.cuh``
(large lookup tables live in persistent per-device read-only global memory via ``__ldg``):
  - ``constexpr int HAS_SWITCH_RINGS`` (0 or 1), ``MAX_RING_SITES``,
    ``REFRESH_STREAMS_PER_SHAFT``, ``N_THINNED_CHANNELS``
  - ``constexpr uint32_t REFRESH_PRNG_CH_BASE``
  - ``constexpr double RING_LOCAL_SUPPORT_LIMIT``, ``RING_REVERSE_SUPPORT_LIMIT``,
    ``RING_ENTRY_BOUND_RATE``, ``RING_EXIT_BOUND_RATE``
  - ``__constant__ double c_refresh_rate[N_SHAFTS]``, ``c_inv_refresh_rate[N_SHAFTS]``,
    ``__constant__ int8_t c_init_ring_states[N_SHAFTS]``,
    ``__constant__ uint8_t c_thinned_ch_mask[...]`` (``[1]`` sentinels when disabled)
  - Read-only global buffers indexed via ``switch_table_index(shaft, n_sites, state, dir,
    MAX_RING_SITES)``: ``d_ring_weight``, ``d_switch_rate``, ``d_switch_log``.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Shared error codes, constants, and canonical binary array / sidecar helpers
# ---------------------------------------------------------------------------

INLINE_TABLE_MAX_FLOATS = 4096

# Unified device error codes matching common.cuh (existing 1..23 unchanged)
ERR_LUT_OUT_OF_DOMAIN = 24
ERR_PIVOT_SOLVE_FAILED = 25
ERR_JUMP_STEP_FAILED = 26
ERR_THINNED_TIME_NONMONOTONIC = 27
ERR_SUPPORT_BOUND_VIOLATION = 28
ERR_DIRECTION_TAPE_INVALID = 29

# Negative host-API return codes (existing -1..-11 unchanged)
HOST_ERR_DIRECTION_TAPE_LENGTH = -12
HOST_ERR_SMEM_EXCEEDED = -13
HOST_ERR_DEVICE_TABLE_MISSING = -14

HOOK_ERROR_MESSAGES: dict[int, str] = {
    ERR_LUT_OUT_OF_DOMAIN: (
        "Coupled-activity LUT query fell outside table domain under FAIL_CLOSED policy"
    ),
    ERR_PIVOT_SOLVE_FAILED: (
        "5x5 Stokes-pivot Cholesky/Newton solver failed convergence, SPD, force/torque, "
        "or entropy/heat closure checks"
    ),
    ERR_JUMP_STEP_FAILED: (
        "Hybrid discrete-jump midpoint stepper failed refinement convergence, "
        "non-negative molecule copy guard, or hazard-overshoot check"
    ),
    ERR_THINNED_TIME_NONMONOTONIC: (
        "Lewis-Shedler thinned proposal timestamp violated strict monotonicity"
    ),
    ERR_SUPPORT_BOUND_VIOLATION: (
        "Lewis-Shedler thinning local or reverse support-ratio bound exceeded"
    ),
    ERR_DIRECTION_TAPE_INVALID: (
        "Imposed direction-tape token not in {-1, 0, +1} or invalid state transition"
    ),
    HOST_ERR_DIRECTION_TAPE_LENGTH: (
        "Per-cell imposed direction-tape length mismatched generated mark count"
    ),
    HOST_ERR_SMEM_EXCEEDED: (
        "Kernel dynamic shared memory footprint exceeded device sharedMemPerBlockOptin"
    ),
    HOST_ERR_DEVICE_TABLE_MISSING: (
        "Required persistent read-only device lookup table pointer was missing or mismatched"
    ),
}

# Physical reference default matching build_minimal_swimmer_ir() at T = 298.15 K
_DEFAULT_KB_PJ = 1.380649e-23 * 298.15 * 1.0e12
_DEFAULT_IONS_PER_MM = 6.02214076e23 * 1.0e-3 * 1.0e-15

_MASK64 = 0xFFFFFFFFFFFFFFFF
_MASK32 = 0xFFFFFFFF
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_strict_int(val: Any) -> bool:
    return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer))


def _is_real_number(val: Any) -> bool:
    return not isinstance(val, (bool, np.bool_)) and isinstance(
        val, (int, float, np.integer, np.floating)
    )


def _require_strict_int(
    val: Any,
    label: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """Validate a scalar strict integer (rejecting bool and float) and optional inclusive bounds."""
    if not _is_strict_int(val):
        raise ValueError(f"{label} must be a non-bool integer, got {val!r}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{label} value {iv} is below minimum {min_val}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{label} value {iv} exceeds maximum {max_val}")
    return iv


def _require_real_float(val: Any, label: str) -> float:
    """Validate a scalar real number (rejecting bool) and return ``float``."""
    if not _is_real_number(val):
        raise ValueError(f"{label} must be a non-bool real number, got {val!r}")
    return float(val)


def _as_strict_int_array(raw: Any, target_dtype: Any, label: str) -> np.ndarray:
    """Strictly normalize an integer array/sequence to ``target_dtype`` without silent coercion.

    Rejects booleans (including mixed Python lists like ``[True, 1]`` and object arrays),
    floating-point values, non-integers, and any value outside ``np.iinfo(target_dtype)``
    before narrowing casts so silent truncation and modulo wraparound are impossible.
    """
    dt = np.dtype(target_dtype)
    info = np.iinfo(dt)
    lo, hi = int(info.min), int(info.max)

    if isinstance(raw, np.ndarray):
        if raw.dtype == np.dtype(object):
            for elem in raw.flat:
                if not _is_strict_int(elem):
                    raise ValueError(
                        f"{label} must contain strict integers (rejecting bool/float), "
                        f"got {elem!r}"
                    )
                iv = int(elem)
                if iv < lo or iv > hi:
                    raise ValueError(f"{label} value {iv} out of {dt.name} range [{lo}, {hi}]")
            return np.ascontiguousarray(raw, dtype=dt)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(
                f"{label} must have an integer dtype (rejecting bool/float), got {raw.dtype!r}"
            )
        if raw.size > 0:
            if np.issubdtype(raw.dtype, np.unsignedinteger):
                max_u = int(np.max(raw))
                if max_u > hi:
                    raise ValueError(f"{label} value {max_u} out of {dt.name} range [{lo}, {hi}]")
            else:
                min_i = int(np.min(raw))
                max_i = int(np.max(raw))
                if min_i < lo or max_i > hi:
                    bad_v = min_i if min_i < lo else max_i
                    raise ValueError(f"{label} value {bad_v} out of {dt.name} range [{lo}, {hi}]")
        if raw.dtype == dt and raw.flags["C_CONTIGUOUS"]:
            return raw
        return np.ascontiguousarray(raw, dtype=dt)

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(
            f"{label} must be an integer array or sequence (rejecting bool/float), got {raw!r}"
        )

    def _validate_nested(obj: Any) -> None:
        if isinstance(obj, np.ndarray):
            _as_strict_int_array(obj, dt, label)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for item in obj:
                _validate_nested(item)
        else:
            if not _is_strict_int(obj):
                raise ValueError(
                    f"{label} must contain strict integers (rejecting bool/float), got {obj!r}"
                )
            iv = int(obj)
            if iv < lo or iv > hi:
                raise ValueError(f"{label} value {iv} out of {dt.name} range [{lo}, {hi}]")

    _validate_nested(raw)
    return np.ascontiguousarray(raw, dtype=dt)


def _as_strict_float_array(raw: Any, label: str) -> np.ndarray:
    """Strictly normalize a numeric array/sequence to contiguous ``float64`` (rejecting bool)."""
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.dtype(object):
            for elem in raw.flat:
                if not _is_real_number(elem):
                    raise ValueError(
                        f"{label} must contain non-bool real numbers, got {elem!r}"
                    )
            return np.ascontiguousarray(raw, dtype=np.float64)
        if raw.dtype == np.bool_ or not (
            np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
        ):
            raise ValueError(
                f"{label} must have a numeric dtype (rejecting bool), got {raw.dtype!r}"
            )
        if raw.dtype == np.float64 and raw.flags["C_CONTIGUOUS"]:
            return raw
        return np.ascontiguousarray(raw, dtype=np.float64)

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{label} must be a numeric array or sequence, got {raw!r}")

    def _validate_nested_real(obj: Any) -> None:
        if isinstance(obj, np.ndarray):
            _as_strict_float_array(obj, label)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for item in obj:
                _validate_nested_real(item)
        elif not _is_real_number(obj):
            raise ValueError(f"{label} must contain non-bool real numbers, got {obj!r}")

    _validate_nested_real(raw)
    return np.ascontiguousarray(raw, dtype=np.float64)


def _canonical_le_dtype(dtype: Any) -> tuple[np.dtype[Any], str]:
    """Normalize a numeric NumPy dtype to little-endian dtype and canonical tag.

    Returns ``(le_dtype, tag)`` where ``tag`` is e.g. ``'<f8'``, ``'<i4'``,
    ``'<i1'``, ``'<u1'``.
    """
    dt = np.dtype(dtype)
    if dt.kind not in ("f", "i", "u"):
        raise ValueError(
            f"Unsupported array dtype {dt!r}; expected numeric float/int/uint dtype"
        )
    le_dt = dt.newbyteorder("<")
    tag = f"<{le_dt.kind}{le_dt.itemsize}"
    return le_dt, tag


def array_sha256(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 over ``shape + dtype + little-endian contiguous bytes``.

    Supports numeric NumPy arrays (``<f8``, ``<i4``, ``<i1``, ``<u1``, etc.) and
    produces identical digests across host endianness and memory layouts.
    """
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"array_sha256 requires a numpy.ndarray, got {type(arr).__name__}")
    le_dt, tag = _canonical_le_dtype(arr.dtype)
    a = np.ascontiguousarray(arr, dtype=le_dt)
    h = hashlib.sha256()
    shape_tuple = tuple(int(d) for d in a.shape)
    h.update(f"shape={shape_tuple};dtype={tag};".encode("utf-8"))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _validate_sidecar_filename(name: str, *, allow_subdirs: bool = False) -> str:
    """Validate a safe relative sidecar filename, refusing path traversal and absolute paths."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid sidecar filename: {name!r}")
    if name.startswith(("/", "\\")) or Path(name).is_absolute():
        raise ValueError(f"Absolute sidecar path refused: {name!r}")
    if ":" in name:
        raise ValueError(f"Drive/scheme prefix refused in sidecar filename: {name!r}")
    if "\\" in name:
        raise ValueError(f"Backslash refused in sidecar filename: {name!r}")
    parts = Path(name).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Path traversal component refused in sidecar filename: {name!r}")
    if not allow_subdirs and len(parts) != 1:
        raise ValueError(f"Sidecar name must be a plain filename without directories: {name!r}")
    for part in parts:
        if not _SAFE_NAME_RE.match(part):
            raise ValueError(f"Unsafe character in sidecar filename component: {part!r}")
    return name


def serialize_table_ref(
    arr: np.ndarray,
    *,
    name: str,
    sidecar_dir: Path | str | None = None,
    save_external: bool = True,
) -> dict[str, Any]:
    """Serialize a numeric table either inline (``<= 4096`` elements) or to a ``.npy`` sidecar.

    When ``save_external=True`` and ``sidecar_dir`` is provided, writes ``<name>.npy``
    atomically into ``sidecar_dir`` and returns an external reference dictionary carrying
    exact shape, canonical dtype, and SHA-256. Larger tables (``> INLINE_TABLE_MAX_FLOATS``)
    are never serialized as inline JSON float lists.
    """
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"serialize_table_ref requires a numpy.ndarray, got {type(arr).__name__}")
    le_dt, tag = _canonical_le_dtype(arr.dtype)
    a = np.ascontiguousarray(arr, dtype=le_dt)
    digest = array_sha256(a)
    shape_list = [int(d) for d in a.shape]

    safe_stem = _validate_sidecar_filename(name, allow_subdirs=False)
    filename = safe_stem if safe_stem.endswith(".npy") else f"{safe_stem}.npy"

    if save_external and sidecar_dir is not None:
        base_dir = Path(sidecar_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        target = base_dir / filename
        tmp_path = base_dir / f".{filename}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "wb") as fh:
                np.save(fh, a, allow_pickle=False)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return {
            "storage": "npy_sidecar",
            "file": filename,
            "shape": shape_list,
            "dtype": tag,
            "sha256": digest,
        }

    if a.size > INLINE_TABLE_MAX_FLOATS:
        raise ValueError(
            f"Table {name!r} has {a.size} elements (> INLINE_TABLE_MAX_FLOATS="
            f"{INLINE_TABLE_MAX_FLOATS}) and cannot be inlined in JSON; pass "
            "sidecar_dir with save_external=True"
        )
    return {
        "storage": "inline",
        "shape": shape_list,
        "dtype": tag,
        "sha256": digest,
        "values": a.tolist(),
    }


def load_table_ref(
    payload: Mapping[str, Any],
    *,
    sidecar_dir: Path | str | None = None,
    expected_dtype: Any = np.float64,
) -> np.ndarray:
    """Load and cryptographically verify an inline or ``.npy`` sidecar table reference.

    Fails closed with ``ValueError`` on missing sidecars, path traversal or absolute
    filenames, dtype/shape mismatch, corrupt ``.npy`` files, or SHA-256 mismatch.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"Table reference payload must be a mapping, got {type(payload).__name__}")
    for key in ("storage", "shape", "dtype", "sha256"):
        if key not in payload:
            raise ValueError(f"Table reference payload missing required key {key!r}")

    exp_dt, exp_tag = _canonical_le_dtype(expected_dtype)
    rec_dtype = payload["dtype"]
    if rec_dtype != exp_tag:
        raise ValueError(f"Table dtype mismatch: payload has {rec_dtype!r}, expected {exp_tag!r}")

    raw_shape = payload["shape"]
    if not isinstance(raw_shape, (list, tuple)) or any(
        not _is_strict_int(d) or int(d) < 0 for d in raw_shape
    ):
        raise ValueError(f"Invalid table shape in payload: {raw_shape!r}")
    exp_shape = tuple(int(d) for d in raw_shape)

    rec_sha = payload["sha256"]
    if not isinstance(rec_sha, str) or not _HEX64_RE.match(rec_sha):
        raise ValueError(f"Invalid SHA-256 digest in table payload: {rec_sha!r}")
    rec_sha_l = rec_sha.lower()

    storage = payload["storage"]
    if storage == "inline":
        if "values" not in payload:
            raise ValueError("Inline table payload missing 'values'")
        if math.prod(exp_shape) > INLINE_TABLE_MAX_FLOATS:
            raise ValueError(
                f"Inline table shape {exp_shape} exceeds INLINE_TABLE_MAX_FLOATS="
                f"{INLINE_TABLE_MAX_FLOATS}"
            )
        try:
            arr = np.ascontiguousarray(payload["values"], dtype=exp_dt)
        except Exception as exc:
            raise ValueError(f"Failed to decode inline table values: {exc}") from exc
        if arr.shape != exp_shape:
            raise ValueError(
                f"Inline table shape mismatch: decoded {arr.shape} != declared {exp_shape}"
            )
    elif storage == "npy_sidecar":
        if sidecar_dir is None:
            raise ValueError("External .npy sidecar table requires sidecar_dir")
        raw_file = payload.get("file")
        rel_file = _validate_sidecar_filename(raw_file, allow_subdirs=True)  # type: ignore[arg-type]
        base_dir = Path(sidecar_dir).resolve()
        target = (base_dir / rel_file).resolve()
        if not target.is_relative_to(base_dir):
            raise ValueError(
                f"Resolved sidecar path {rel_file!r} escapes sidecar_dir {str(base_dir)!r}"
            )
        if not target.is_file():
            raise ValueError(f"Missing external .npy sidecar file: {rel_file!r}")
        try:
            loaded = np.load(target, allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Failed to load .npy sidecar {rel_file!r}: {exc}") from exc
        if not isinstance(loaded, np.ndarray):
            raise ValueError(f"Sidecar {rel_file!r} did not contain a single ndarray")
        if loaded.dtype.kind != exp_dt.kind or loaded.dtype.itemsize != exp_dt.itemsize:
            raise ValueError(
                f"Sidecar {rel_file!r} dtype {loaded.dtype!r} does not match expected {exp_dt!r}"
            )
        arr = np.ascontiguousarray(loaded, dtype=exp_dt)
        if arr.shape != exp_shape:
            raise ValueError(
                f"Sidecar {rel_file!r} shape {arr.shape} != declared shape {exp_shape}"
            )
    else:
        raise ValueError(f"Unsupported table storage mode: {storage!r}")

    actual_sha = array_sha256(arr)
    if actual_sha != rec_sha_l:
        raise ValueError(
            f"Table SHA-256 verification failed: computed {actual_sha} != recorded {rec_sha_l}"
        )
    return arr


# ---------------------------------------------------------------------------
# Hook A: Coupled Activity 3D Polynomial LUT & Split Ion Readout
# ---------------------------------------------------------------------------


class IonReadoutMode(IntEnum):
    """Neutral membrane-ion sensory readout mode (matches ``ION_READOUT_MODE``)."""

    ELECTRICAL_LOGISTIC = 0
    SPLIT_BOUND_FRACTION = 1


class CoupledActivityFallbackMode(IntEnum):
    """Out-of-domain / zero-table fallback policy for coupled sensor activity."""

    FAIL_CLOSED = 0
    CLAMP_BOUNDARY = 1
    ANALYTIC_PAIR = 2
    EXACT_CONTACT_PATCH = 3


def verify_ion_readout_params(
    *,
    ion_readout_mode: Any,
    elec_ref: Any,
    bound_ref: Any,
    elec_weight: Any,
    bound_weight: Any,
    proton_bound_idx: int,
    proton_free_idx: int,
    pmf_team_class: int,
    n_internal: int,
    n_classes: int,
) -> tuple[str, ...]:
    """Validate Hook A ion-readout mode, references, weights, and species bindings."""
    errors: list[str] = []
    mode_ok = _is_strict_int(ion_readout_mode) and int(ion_readout_mode) in (
        int(IonReadoutMode.ELECTRICAL_LOGISTIC),
        int(IonReadoutMode.SPLIT_BOUND_FRACTION),
    )
    if not mode_ok:
        errors.append(
            f"ion_readout_mode must be 0 or 1 (non-bool int), got {ion_readout_mode!r}"
        )

    for fname, val in (
        ("ion_readout_elec_ref", elec_ref),
        ("ion_readout_bound_ref", bound_ref),
        ("ion_readout_elec_weight", elec_weight),
        ("ion_readout_bound_weight", bound_weight),
    ):
        if not _is_real_number(val) or not math.isfinite(float(val)):
            errors.append(f"{fname} must be a finite real number, got {val!r}")

    if mode_ok and int(ion_readout_mode) == int(IonReadoutMode.SPLIT_BOUND_FRACTION):
        if not (0 <= int(proton_bound_idx) < n_internal):
            errors.append(
                f"SPLIT_BOUND_FRACTION requires 0 <= proton_bound_idx < {n_internal}, "
                f"got {proton_bound_idx}"
            )
        if not (0 <= int(proton_free_idx) < n_internal):
            errors.append(
                f"SPLIT_BOUND_FRACTION requires 0 <= proton_free_idx < {n_internal}, "
                f"got {proton_free_idx}"
            )
        if int(proton_bound_idx) == int(proton_free_idx):
            errors.append(
                "SPLIT_BOUND_FRACTION requires proton_bound_idx != proton_free_idx "
                f"(both {proton_bound_idx})"
            )
        if not (0 <= int(pmf_team_class) < n_classes):
            errors.append(
                f"SPLIT_BOUND_FRACTION requires 0 <= pmf_team_class < {n_classes}, "
                f"got {pmf_team_class}"
            )
        if _is_real_number(elec_ref) and math.isfinite(float(elec_ref)):
            if not (0.0 <= float(elec_ref) <= 1.0):
                errors.append(
                    f"SPLIT_BOUND_FRACTION requires elec_ref in [0, 1], got {elec_ref!r}"
                )
        if _is_real_number(bound_ref) and math.isfinite(float(bound_ref)):
            if not (0.0 <= float(bound_ref) <= 1.0):
                errors.append(
                    f"SPLIT_BOUND_FRACTION requires bound_ref in [0, 1], got {bound_ref!r}"
                )
    return tuple(errors)


def eval_split_ion_readout(
    e_ion: float,
    x_bound: float,
    x_free: float,
    elec_ref: float,
    bound_ref: float,
    elec_weight: float,
    bound_weight: float,
) -> float:
    """Evaluate split electrical-logistic + bound-fraction ion readout (matches CUDA).

    Computes ``elec_weight * (e_ion - elec_ref) + bound_weight * (f_ion - bound_ref)``
    where ``f_ion = x_bound / (x_bound + x_free)``.
    """
    xb = float(x_bound)
    xf = float(x_free)
    denom = xb + xf
    if not (math.isfinite(xb) and math.isfinite(xf) and xb > 0.0 and xf > 0.0 and denom > 0.0):
        raise ValueError(
            f"eval_split_ion_readout requires finite positive x_bound/x_free, "
            f"got x_bound={x_bound!r}, x_free={x_free!r}"
        )
    f_ion = xb / denom
    return float(elec_weight) * (float(e_ion) - float(elec_ref)) + float(bound_weight) * (
        f_ion - float(bound_ref)
    )


@dataclass(frozen=True)
class CoupledActivityLutSpec:
    """Optional 3D tensor-product polynomial coupled-activity lookup table."""

    bins: int
    degree: int
    domain_min: float
    bin_step: float
    coord_offset: float = 0.0
    coord_scale: float = 1.0
    coeffs: np.ndarray | None = None
    coeffs_sha256: str = ""
    fallback_mode: int = int(CoupledActivityFallbackMode.FAIL_CLOSED)
    patch_size: int = 0
    correlation_rho: float = 0.0
    class_weights: np.ndarray | None = None
    patch_coupling: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.coeffs is not None:
            if not isinstance(self.coeffs, np.ndarray):
                arr = np.ascontiguousarray(self.coeffs, dtype=np.float64)
                object.__setattr__(self, "coeffs", arr)
            elif self.coeffs.dtype == np.float64 and not self.coeffs.flags["C_CONTIGUOUS"]:
                object.__setattr__(self, "coeffs", np.ascontiguousarray(self.coeffs))
            if self.coeffs_sha256 == "" and self.coeffs.dtype == np.float64:
                object.__setattr__(self, "coeffs_sha256", array_sha256(self.coeffs))

        if self.class_weights is not None:
            if not isinstance(self.class_weights, np.ndarray):
                object.__setattr__(
                    self,
                    "class_weights",
                    np.ascontiguousarray(self.class_weights, dtype=np.float64),
                )
            elif (
                self.class_weights.dtype == np.float64
                and not self.class_weights.flags["C_CONTIGUOUS"]
            ):
                object.__setattr__(
                    self, "class_weights", np.ascontiguousarray(self.class_weights)
                )

        if self.patch_coupling is not None:
            if not isinstance(self.patch_coupling, np.ndarray):
                object.__setattr__(
                    self,
                    "patch_coupling",
                    np.ascontiguousarray(self.patch_coupling, dtype=np.float64),
                )
            elif (
                self.patch_coupling.dtype == np.float64
                and not self.patch_coupling.flags["C_CONTIGUOUS"]
            ):
                object.__setattr__(
                    self, "patch_coupling", np.ascontiguousarray(self.patch_coupling)
                )

    @classmethod
    def create(
        cls,
        *,
        bins: int = 0,
        degree: int = 0,
        domain_min: float = 0.0,
        bin_step: float = 0.0,
        coord_offset: float = 0.0,
        coord_scale: float = 1.0,
        coeffs: np.ndarray | Sequence[Any] | None = None,
        fallback_mode: int | CoupledActivityFallbackMode = CoupledActivityFallbackMode.FAIL_CLOSED,
        patch_size: int = 0,
        correlation_rho: float = 0.0,
        class_weights: np.ndarray | Sequence[float] | None = None,
        patch_coupling: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> CoupledActivityLutSpec:
        """Factory normalizing arrays to contiguous float64 and computing ``coeffs_sha256``."""
        c_arr = None if coeffs is None else np.ascontiguousarray(coeffs, dtype=np.float64)
        c_sha = "" if c_arr is None else array_sha256(c_arr)
        cw_arr = (
            None
            if class_weights is None
            else np.ascontiguousarray(class_weights, dtype=np.float64)
        )
        pc_arr = (
            None
            if patch_coupling is None
            else np.ascontiguousarray(patch_coupling, dtype=np.float64)
        )
        return cls(
            bins=int(bins),
            degree=int(degree),
            domain_min=float(domain_min),
            bin_step=float(bin_step),
            coord_offset=float(coord_offset),
            coord_scale=float(coord_scale),
            coeffs=c_arr,
            coeffs_sha256=c_sha,
            fallback_mode=int(fallback_mode),
            patch_size=int(patch_size),
            correlation_rho=float(correlation_rho),
            class_weights=cw_arr,
            patch_coupling=pc_arr,
        )

    @property
    def n_terms(self) -> int:
        if self.coeffs is None or not (_is_strict_int(self.degree) and int(self.degree) >= 1):
            return 0
        return math.comb(int(self.degree) + 3, 3)

    @property
    def domain_max(self) -> float:
        return float(self.domain_min) + float(self.bins) * float(self.bin_step)

    @property
    def nbytes(self) -> int:
        return 0 if self.coeffs is None else int(self.coeffs.nbytes)

    def verify(self, n_classes: int) -> tuple[str, ...]:
        """Statically validate Hook A LUT dimensions, domain, finiteness, SHA-256, and fallback."""
        errors: list[str] = []
        if not _is_strict_int(n_classes) or int(n_classes) != 3:
            errors.append(f"CoupledActivityLutSpec requires n_classes == 3, got {n_classes!r}")

        fb_ok = _is_strict_int(self.fallback_mode) and int(self.fallback_mode) in (0, 1, 2, 3)
        if not fb_ok:
            errors.append(
                f"fallback_mode must be an integer in {{0, 1, 2, 3}}, got {self.fallback_mode!r}"
            )
        fb = int(self.fallback_mode) if fb_ok else -1

        if self.coeffs is not None:
            bins_ok = _is_strict_int(self.bins) and int(self.bins) >= 1
            if not bins_ok:
                errors.append(f"LUT bins must be an integer >= 1, got {self.bins!r}")
            deg_ok = _is_strict_int(self.degree) and 1 <= int(self.degree) <= 12
            if not deg_ok:
                errors.append(f"LUT degree must be an integer in [1, 12], got {self.degree!r}")

            dmin_ok = (
                _is_real_number(self.domain_min)
                and math.isfinite(float(self.domain_min))
                and float(self.domain_min) >= 0.0
            )
            if not dmin_ok:
                errors.append(f"LUT domain_min must be finite and >= 0.0, got {self.domain_min!r}")
            step_ok = (
                _is_real_number(self.bin_step)
                and math.isfinite(float(self.bin_step))
                and float(self.bin_step) > 0.0
            )
            if not step_ok:
                errors.append(f"LUT bin_step must be finite and > 0.0, got {self.bin_step!r}")
            if bins_ok and dmin_ok and step_ok:
                dmax = float(self.domain_min) + int(self.bins) * float(self.bin_step)
                if not (math.isfinite(dmax) and dmax <= 1.0):
                    errors.append(
                        f"LUT domain_min + bins * bin_step = {dmax!r} exceeds 1.0"
                    )
            if not (
                _is_real_number(self.coord_scale)
                and math.isfinite(float(self.coord_scale))
                and float(self.coord_scale) > 0.0
            ):
                errors.append(
                    f"LUT coord_scale must be finite and > 0.0, got {self.coord_scale!r}"
                )
            if not (
                _is_real_number(self.coord_offset)
                and math.isfinite(float(self.coord_offset))
                and float(self.coord_offset) >= 0.0
                and (not step_ok or float(self.coord_offset) <= float(self.bin_step))
            ):
                errors.append(
                    f"LUT coord_offset must lie in [0.0, bin_step], got {self.coord_offset!r}"
                )

            if not isinstance(self.coeffs, np.ndarray):
                errors.append(
                    f"LUT coeffs must be a numpy.ndarray, got {type(self.coeffs).__name__}"
                )
            else:
                if self.coeffs.dtype != np.float64:
                    errors.append(f"LUT coeffs dtype must be float64, got {self.coeffs.dtype}")
                if bins_ok and deg_ok:
                    n_terms = math.comb(int(self.degree) + 3, 3)
                    exp_shape = (int(self.bins), int(self.bins), int(self.bins), 3, n_terms)
                    if self.coeffs.shape != exp_shape:
                        errors.append(
                            f"LUT coeffs shape {self.coeffs.shape} != expected {exp_shape}"
                        )
                if self.coeffs.size > 0 and not np.all(np.isfinite(self.coeffs)):
                    errors.append("LUT coeffs contain non-finite (NaN/inf) values")
                if self.coeffs.dtype == np.float64:
                    actual_sha = array_sha256(self.coeffs)
                    if self.coeffs_sha256.lower() != actual_sha:
                        errors.append(
                            f"LUT coeffs_sha256 mismatch: recorded {self.coeffs_sha256!r} != "
                            f"computed {actual_sha!r}"
                        )
        else:
            if fb_ok and fb not in (
                int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
                int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
            ):
                errors.append(
                    "CoupledActivityLutSpec with coeffs=None requires fallback_mode in "
                    "{ANALYTIC_PAIR (2), EXACT_CONTACT_PATCH (3)}"
                )
            if self.coeffs_sha256 != "":
                errors.append("coeffs_sha256 must be empty when coeffs is None")

        if fb in (
            int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
            int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
        ):
            if not (
                _is_real_number(self.correlation_rho)
                and math.isfinite(float(self.correlation_rho))
                and -1.0 < float(self.correlation_rho) < 1.0
            ):
                errors.append(
                    f"Fallback correlation_rho must lie strictly in (-1, 1), "
                    f"got {self.correlation_rho!r}"
                )
            if self.class_weights is None or not isinstance(self.class_weights, np.ndarray):
                errors.append("Fallback requires class_weights as float64 ndarray of shape (3,)")
            else:
                if self.class_weights.dtype != np.float64 or self.class_weights.shape != (3,):
                    errors.append(
                        f"Fallback class_weights must be float64 shape (3,), got "
                        f"dtype={self.class_weights.dtype}, shape={self.class_weights.shape}"
                    )
                elif not np.all(np.isfinite(self.class_weights)) or not np.all(
                    self.class_weights > 0.0
                ):
                    errors.append("Fallback class_weights must be strictly positive and finite")
                elif abs(float(np.sum(self.class_weights)) - 1.0) > 1.0e-12:
                    errors.append(
                        f"Fallback class_weights must sum to 1.0 within 1e-12, "
                        f"got sum={float(np.sum(self.class_weights)):.16g}"
                    )

            if fb == int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH):
                ps_ok = _is_strict_int(self.patch_size) and 2 <= int(self.patch_size) <= 6
                if not ps_ok:
                    errors.append(
                        f"EXACT_CONTACT_PATCH requires integer patch_size in [2, 6], "
                        f"got {self.patch_size!r}"
                    )
                if self.patch_coupling is not None:
                    if not isinstance(self.patch_coupling, np.ndarray):
                        errors.append("patch_coupling must be a float64 ndarray")
                    else:
                        if self.patch_coupling.dtype != np.float64:
                            errors.append(
                                f"patch_coupling dtype must be float64, "
                                f"got {self.patch_coupling.dtype}"
                            )
                        if ps_ok and self.patch_coupling.shape != (
                            int(self.patch_size),
                            int(self.patch_size),
                        ):
                            errors.append(
                                f"patch_coupling shape {self.patch_coupling.shape} != "
                                f"({self.patch_size}, {self.patch_size})"
                            )
                        elif not np.all(np.isfinite(self.patch_coupling)):
                            errors.append("patch_coupling contains non-finite values")
                        elif (
                            self.patch_coupling.ndim == 2
                            and self.patch_coupling.shape[0] == self.patch_coupling.shape[1]
                            and float(
                                np.max(np.abs(self.patch_coupling - self.patch_coupling.T))
                            )
                            > 1.0e-13
                        ):
                            errors.append("patch_coupling matrix must be symmetric within 1e-13")

        return tuple(errors)

    def to_dict(
        self,
        *,
        sidecar_dir: Path | str | None = None,
        save_external: bool = True,
        table_name: str = "coupled_activity_lut_coeffs",
    ) -> dict[str, Any]:
        """Serialize to JSON-compatible dict, writing large ``coeffs`` as a ``.npy`` sidecar."""
        coeffs_ref: dict[str, Any] | None = None
        if self.coeffs is not None:
            coeffs_ref = serialize_table_ref(
                self.coeffs,
                name=table_name,
                sidecar_dir=sidecar_dir,
                save_external=save_external,
            )
        return {
            "bins": int(self.bins),
            "degree": int(self.degree),
            "domain_min": float(self.domain_min),
            "bin_step": float(self.bin_step),
            "coord_offset": float(self.coord_offset),
            "coord_scale": float(self.coord_scale),
            "coeffs": coeffs_ref,
            "coeffs_sha256": str(self.coeffs_sha256),
            "fallback_mode": int(self.fallback_mode),
            "patch_size": int(self.patch_size),
            "correlation_rho": float(self.correlation_rho),
            "class_weights": (
                None if self.class_weights is None else self.class_weights.tolist()
            ),
            "patch_coupling": (
                None if self.patch_coupling is None else self.patch_coupling.tolist()
            ),
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        sidecar_dir: Path | str | None = None,
    ) -> CoupledActivityLutSpec:
        """Deserialize from ``to_dict`` payload and verify ``coeffs`` SHA-256."""
        if not isinstance(payload, Mapping):
            raise ValueError("CoupledActivityLutSpec payload must be a mapping")
        coeffs_payload = payload.get("coeffs")
        rec_sha = str(payload.get("coeffs_sha256", ""))
        coeffs_arr: np.ndarray | None = None
        if coeffs_payload is not None:
            coeffs_arr = load_table_ref(
                coeffs_payload,
                sidecar_dir=sidecar_dir,
                expected_dtype=np.float64,
            )
            loaded_sha = array_sha256(coeffs_arr)
            if rec_sha and rec_sha.lower() != loaded_sha:
                raise ValueError(
                    f"CoupledActivityLutSpec coeffs_sha256 {rec_sha!r} disagrees with "
                    f"verified table SHA-256 {loaded_sha!r}"
                )
            rec_sha = loaded_sha
        elif rec_sha:
            raise ValueError("CoupledActivityLutSpec payload has coeffs=None but non-empty sha256")

        cw_raw = payload.get("class_weights")
        pc_raw = payload.get("patch_coupling")
        return cls(
            bins=int(payload["bins"]),
            degree=int(payload["degree"]),
            domain_min=float(payload["domain_min"]),
            bin_step=float(payload["bin_step"]),
            coord_offset=float(payload.get("coord_offset", 0.0)),
            coord_scale=float(payload.get("coord_scale", 1.0)),
            coeffs=coeffs_arr,
            coeffs_sha256=rec_sha,
            fallback_mode=int(payload.get("fallback_mode", 0)),
            patch_size=int(payload.get("patch_size", 0)),
            correlation_rho=float(payload.get("correlation_rho", 0.0)),
            class_weights=(
                None if cw_raw is None else np.ascontiguousarray(cw_raw, dtype=np.float64)
            ),
            patch_coupling=(
                None if pc_raw is None else np.ascontiguousarray(pc_raw, dtype=np.float64)
            ),
        )


def eval_poly3d_horner(
    coeffs_1d: np.ndarray | Sequence[float],
    degree: int,
    u: float,
    v: float,
    w: float,
) -> float:
    """Exact nested 3D Horner polynomial evaluation matching ``kernels/lut_hook.cuh``.

    Monomial ordering is outer ``i = 0..D``, middle ``j = 0..(D-i)``, inner
    ``k = 0..(D-i-j)`` for ``u^i * v^j * w^k`` (``C(D+3, 3)`` total terms).
    Traverses coefficients backwards in exact nested Horner form (``N_TERMS - 1``
    multiply-adds, identical operation order on CPU and GPU).
    """
    if not _is_strict_int(degree) or int(degree) < 0:
        raise ValueError(f"Polynomial degree must be a non-negative integer, got {degree!r}")
    deg = int(degree)
    n_terms = math.comb(deg + 3, 3)
    c = np.asarray(coeffs_1d, dtype=np.float64)
    if c.ndim != 1 or c.shape[0] != n_terms:
        raise ValueError(
            f"Expected 1D coefficient vector of length C({deg}+3, 3)={n_terms}, "
            f"got shape {c.shape}"
        )
    uf, vf, wf = float(u), float(v), float(w)
    idx = n_terms - 1
    acc_u = 0.0
    for i in range(deg, -1, -1):
        rem_i = deg - i
        acc_v = 0.0
        for j in range(rem_i, -1, -1):
            k_max = rem_i - j
            acc_w = float(c[idx])
            idx -= 1
            for _ in range(k_max):
                acc_w = acc_w * wf + float(c[idx])
                idx -= 1
            acc_v = acc_w if j == rem_i else (acc_v * vf + acc_w)
        acc_u = acc_v if i == deg else (acc_u * uf + acc_v)
    return acc_u


def eval_coupled_activity_fallback(
    p: np.ndarray | Sequence[float],
    cls: int,
    spec: CoupledActivityLutSpec,
) -> float:
    """Evaluate closed-form correlated equilibrium fallback for class ``cls in {0, 1, 2}``.

    Both modes derive from the same finite-patch coupled two-state Boltzmann
    equilibrium with single-site uncoupled weights ``(1 - p_c, p_c)`` and
    pairwise Ising coupling ``g = atanh(correlation_rho)``:

    - ``ANALYTIC_PAIR`` (mode 2): exact 2-site equilibrium averaged over partner
      class weights ``w_b``:
      ``a_c = sum_b w_b * p_c * (1 + rho * (2*p_b - 1)) / (1 + rho * (2*p_c - 1) * (2*p_b - 1))``.
    - ``EXACT_CONTACT_PATCH`` (mode 3): exact ``3^K`` patch-composition, ``2^K``
      activity-state equilibrium for ``2 <= K <= 6`` with symmetric coupling matrix
      ``J`` (defaulting to normalized all-to-all ``J_{ab} = 1/(K-1)`` for ``a != b``).
      Reduces identically to ``ANALYTIC_PAIR`` at ``K = 2`` with default ``J``, is
      smooth ($C^\\infty$), bounded in ``[0, 1]``, permutation-symmetric across
      identical classes, and equals ``p[cls]`` identically when ``correlation_rho == 0``.
    """
    if not _is_strict_int(cls) or not (0 <= int(cls) < 3):
        raise ValueError(f"Class index cls must be in {{0, 1, 2}}, got {cls!r}")
    c_idx = int(cls)
    p_arr = np.asarray(p, dtype=np.float64)
    if p_arr.shape != (3,) or not np.all(np.isfinite(p_arr)):
        raise ValueError(f"Expected finite 3-vector p, got {p!r}")
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError(f"Uncoupled activities p must lie in [0, 1]^3, got {p_arr.tolist()}")

    fb = int(spec.fallback_mode)
    if fb not in (
        int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
        int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
    ):
        raise ValueError(
            f"eval_coupled_activity_fallback requires ANALYTIC_PAIR or EXACT_CONTACT_PATCH, "
            f"got fallback_mode={fb}"
        )
    if spec.class_weights is None or spec.class_weights.shape != (3,):
        raise ValueError("Fallback requires valid class_weights of shape (3,)")
    rho = float(spec.correlation_rho)
    if not (math.isfinite(rho) and -1.0 < rho < 1.0):
        raise ValueError(f"correlation_rho must lie in (-1, 1), got {rho!r}")
    w = spec.class_weights

    if fb == int(CoupledActivityFallbackMode.ANALYTIC_PAIR):
        pc = float(p_arr[c_idx])
        if rho == 0.0:
            return pc
        sc = 2.0 * pc - 1.0
        total = 0.0
        w_sum = 0.0
        for b in range(3):
            wb = float(w[b])
            sb = 2.0 * float(p_arr[b]) - 1.0
            num = pc * (1.0 + rho * sb)
            den = 1.0 + rho * sc * sb
            total += wb * (num / den)
            w_sum += wb
        res_pair = total / w_sum
        if not (math.isfinite(res_pair) and 0.0 <= res_pair <= 1.0):
            raise ValueError(
                f"ERR_LUT_OUT_OF_DOMAIN ({ERR_LUT_OUT_OF_DOMAIN}): ANALYTIC_PAIR fallback "
                f"output {res_pair!r} outside physical [0, 1]"
            )
        return res_pair

    # EXACT_CONTACT_PATCH: exact 3^K compositions x 2^K binary activity states
    k_sites = int(spec.patch_size)
    if not (2 <= k_sites <= 6):
        raise ValueError(f"EXACT_CONTACT_PATCH requires 2 <= patch_size <= 6, got {k_sites}")
    if rho == 0.0:
        return float(p_arr[c_idx])
    if spec.patch_coupling is not None:
        j_mat = spec.patch_coupling
    else:
        inv_km1 = 1.0 / float(k_sites - 1)
        j_mat = np.full((k_sites, k_sites), inv_km1, dtype=np.float64)
        np.fill_diagonal(j_mat, 0.0)

    g_couple = math.atanh(rho)
    n_states = 1 << k_sites

    # Precompute shifted Boltzmann interaction factors exp(E(s) - max_E) for all 2^K states
    energies = np.zeros(n_states, dtype=np.float64)
    for st in range(n_states):
        e_val = 0.0
        for a in range(k_sites):
            sa = 1.0 if ((st >> a) & 1) else -1.0
            for b in range(a + 1, k_sites):
                sb = 1.0 if ((st >> b) & 1) else -1.0
                e_val += float(j_mat[a, b]) * sa * sb
        energies[st] = g_couple * e_val
    max_e = float(np.max(energies))
    boltz = np.exp(energies - max_e)

    # Enumerate all 3^K patch class compositions deterministically in base-3 order
    n_comp = 3**k_sites
    weighted_act_sum = 0.0
    denom_weight = 0.0
    comp_classes = [0] * k_sites
    for code in range(n_comp):
        rem = code
        comp_prob = 1.0
        n_target = 0
        for site in range(k_sites):
            cs = rem % 3
            rem //= 3
            comp_classes[site] = cs
            comp_prob *= float(w[cs])
            if cs == c_idx:
                n_target += 1
        if n_target == 0:
            continue

        z_part = 0.0
        active_target_sum = 0.0
        for st in range(n_states):
            wt = float(boltz[st])
            target_on = 0
            for site in range(k_sites):
                ps = float(p_arr[comp_classes[site]])
                bit = (st >> site) & 1
                wt *= ps if bit else (1.0 - ps)
                if bit and comp_classes[site] == c_idx:
                    target_on += 1
            z_part += wt
            active_target_sum += wt * float(target_on)
        weighted_act_sum += comp_prob * (active_target_sum / z_part)
        denom_weight += comp_prob * float(n_target)

    res_patch = weighted_act_sum / denom_weight
    if not (math.isfinite(res_patch) and 0.0 <= res_patch <= 1.0):
        raise ValueError(
            f"ERR_LUT_OUT_OF_DOMAIN ({ERR_LUT_OUT_OF_DOMAIN}): EXACT_CONTACT_PATCH fallback "
            f"output {res_patch!r} outside physical [0, 1]"
        )
    return res_patch


def eval_coupled_activity_lut(
    p: np.ndarray | Sequence[float],
    spec: CoupledActivityLutSpec,
) -> np.ndarray:
    """Evaluate 3-class coupled sensor activity via Hook A 3D polynomial LUT + fallback.

    Matches ``kernels/lut_hook.cuh::eval_coupled_activity_all`` operation-for-operation.
    Raises ``ValueError`` on out-of-domain queries under ``FAIL_CLOSED`` (corresponding to
    device ``ERR_LUT_OUT_OF_DOMAIN = 24``) or on non-finite inputs.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    if p_arr.shape != (3,) or not np.all(np.isfinite(p_arr)):
        raise ValueError(f"Coupled-activity query p must be a finite 3-vector, got {p!r}")

    fb = int(spec.fallback_mode)
    if spec.coeffs is None:
        if fb in (
            int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
            int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
        ):
            return np.array(
                [eval_coupled_activity_fallback(p_arr, c, spec) for c in range(3)],
                dtype=np.float64,
            )
        raise ValueError(
            f"ERR_LUT_OUT_OF_DOMAIN ({ERR_LUT_OUT_OF_DOMAIN}): LUT has no table and "
            f"fallback_mode={fb} cannot evaluate"
        )

    dmin = float(spec.domain_min)
    step = float(spec.bin_step)
    bins = int(spec.bins)
    dmax = dmin + bins * step
    in_domain = all(dmin <= float(p_arr[d]) <= dmax for d in range(3))

    if not in_domain:
        if fb == int(CoupledActivityFallbackMode.FAIL_CLOSED):
            raise ValueError(
                f"ERR_LUT_OUT_OF_DOMAIN ({ERR_LUT_OUT_OF_DOMAIN}): query {p_arr.tolist()} "
                f"lies outside LUT cube [{dmin}, {dmax}]^3"
            )
        if fb == int(CoupledActivityFallbackMode.CLAMP_BOUNDARY):
            pq = np.clip(p_arr, dmin, dmax)
        elif fb in (
            int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
            int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
        ):
            return np.array(
                [eval_coupled_activity_fallback(p_arr, c, spec) for c in range(3)],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Unsupported coupled-activity fallback_mode: {fb!r}")
    else:
        pq = p_arr

    inv_scale = 1.0 / float(spec.coord_scale)
    coff = float(spec.coord_offset)
    idxs = [0, 0, 0]
    loc = [0.0, 0.0, 0.0]
    for d in range(3):
        val = float(pq[d])
        raw = math.floor((val - dmin) / step)
        idx_d = min(max(int(raw), 0), bins - 1)
        idxs[d] = idx_d
        loc[d] = (val - (dmin + idx_d * step + coff)) * inv_scale

    ix, iy, iz = idxs
    u, v, w = loc
    out = np.empty(3, dtype=np.float64)
    for cls in range(3):
        val = eval_poly3d_horner(spec.coeffs[ix, iy, iz, cls], spec.degree, u, v, w)
        if not math.isfinite(val):
            raise ValueError(
                f"ERR_LUT_OUT_OF_DOMAIN ({ERR_LUT_OUT_OF_DOMAIN}): non-finite LUT output "
                f"{val!r} for class {cls}"
            )
        if val < 0.0 or val > 1.0:
            if fb == int(CoupledActivityFallbackMode.FAIL_CLOSED):
                raise ValueError(
                    f"ERR_LUT_OUT_OF_DOMAIN ({ERR_LUT_OUT_OF_DOMAIN}): LUT output {val!r} "
                    f"for class {cls} lies outside physical activity range [0, 1]"
                )
            if fb == int(CoupledActivityFallbackMode.CLAMP_BOUNDARY):
                val = min(1.0, max(0.0, val))
            elif fb in (
                int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
                int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
            ):
                val = eval_coupled_activity_fallback(p_arr, cls, spec)
            else:
                raise ValueError(f"Unsupported coupled-activity fallback_mode: {fb!r}")
        out[cls] = val
    return out


# ---------------------------------------------------------------------------
# Hook B: 5x5 Stokes-Pivot Hydrodynamics, Cholesky Newton & SO(3) Kinematics
# ---------------------------------------------------------------------------


class PivotCouplingMode(IntEnum):
    """Transverse shaft-to-pivot coupling mode (matches ``PIVOT_COUPLING_MODE``)."""

    DIRECT = 0
    MASK_AVERAGED = 1


@dataclass(frozen=True)
class StokesPivotSpec:
    """5-shaft rigid/viscoelastic Stokes-pivot hydrodynamics and SO(3) kinematics."""

    # Constant tables (10,592 B baseline; +256 B when body_roll_ratio is set)
    resistance_matrix: np.ndarray     # float64 [32, 5, 5] symmetric base Schur matrix
    body_velocity_map: np.ndarray     # float64 [32, 2, 5] row 0: axial speed, row 1: axial spin
    pivot_link: np.ndarray            # float64 [32, 5] shaft-to-pivot transverse coupling
    pivot_ratio: np.ndarray           # float64 [32] mask-specific transverse gain/ratio
    shaft_axes: np.ndarray            # float64 [5, 2] shaft anchor directions in (e1, e2)
    pivot_drag: np.ndarray            # float64 [2] [transverse_drag, hinge_stiffness_scale]
    # Viscoelastic bundle shear parameters (tau == 0.0 => rigid, tau > 0.0 => elastic shape[2])
    viscoelastic_tau_s: float = 0.0
    viscoelastic_stiffness: float = 0.0
    # Newton solver & physical closure tolerances
    max_newton_iters: int = 18
    newton_tol: float = 2.0e-13
    residual_tol: float = 2.0e-15
    force_torque_tol: float = 1.0e-11
    min_heat_tol: float = -1.0e-16
    # Kinematics integration convention
    use_exact_helical_integral: bool = False
    # Coupling mode & optional per-mask axial body-roll scaling (default to D560 behavior)
    coupling_mode: str = "direct"
    body_roll_ratio: np.ndarray | None = None

    def __post_init__(self) -> None:
        for fname in (
            "resistance_matrix",
            "body_velocity_map",
            "pivot_link",
            "pivot_ratio",
            "shaft_axes",
            "pivot_drag",
        ):
            val = getattr(self, fname)
            if not isinstance(val, np.ndarray):
                object.__setattr__(self, fname, np.ascontiguousarray(val, dtype=np.float64))
            elif val.dtype == np.float64 and not val.flags["C_CONTIGUOUS"]:
                object.__setattr__(self, fname, np.ascontiguousarray(val))
        if self.body_roll_ratio is not None:
            if not isinstance(self.body_roll_ratio, np.ndarray):
                object.__setattr__(
                    self,
                    "body_roll_ratio",
                    np.ascontiguousarray(self.body_roll_ratio, dtype=np.float64),
                )
            elif (
                self.body_roll_ratio.dtype == np.float64
                and not self.body_roll_ratio.flags["C_CONTIGUOUS"]
            ):
                object.__setattr__(
                    self,
                    "body_roll_ratio",
                    np.ascontiguousarray(self.body_roll_ratio),
                )

    @classmethod
    def create(
        cls,
        *,
        resistance_matrix: np.ndarray | Sequence[Any],
        body_velocity_map: np.ndarray | Sequence[Any],
        pivot_link: np.ndarray | Sequence[Any],
        pivot_ratio: np.ndarray | Sequence[Any],
        shaft_axes: np.ndarray | Sequence[Any],
        pivot_drag: np.ndarray | Sequence[Any],
        viscoelastic_tau_s: float = 0.0,
        viscoelastic_stiffness: float = 0.0,
        max_newton_iters: int = 18,
        newton_tol: float = 2.0e-13,
        residual_tol: float = 2.0e-15,
        force_torque_tol: float = 1.0e-11,
        min_heat_tol: float = -1.0e-16,
        use_exact_helical_integral: bool = False,
        coupling_mode: str = "direct",
        body_roll_ratio: np.ndarray | Sequence[float] | None = None,
    ) -> StokesPivotSpec:
        """Factory normalizing all tables to contiguous IEEE-754 float64."""
        brr_arr = (
            None
            if body_roll_ratio is None
            else np.ascontiguousarray(body_roll_ratio, dtype=np.float64)
        )
        return cls(
            resistance_matrix=np.ascontiguousarray(resistance_matrix, dtype=np.float64),
            body_velocity_map=np.ascontiguousarray(body_velocity_map, dtype=np.float64),
            pivot_link=np.ascontiguousarray(pivot_link, dtype=np.float64),
            pivot_ratio=np.ascontiguousarray(pivot_ratio, dtype=np.float64),
            shaft_axes=np.ascontiguousarray(shaft_axes, dtype=np.float64),
            pivot_drag=np.ascontiguousarray(pivot_drag, dtype=np.float64),
            viscoelastic_tau_s=float(viscoelastic_tau_s),
            viscoelastic_stiffness=float(viscoelastic_stiffness),
            max_newton_iters=int(max_newton_iters),
            newton_tol=float(newton_tol),
            residual_tol=float(residual_tol),
            force_torque_tol=float(force_torque_tol),
            min_heat_tol=float(min_heat_tol),
            use_exact_helical_integral=bool(use_exact_helical_integral),
            coupling_mode=coupling_mode,
            body_roll_ratio=brr_arr,
        )

    def constant_bytes(self) -> int:
        """Exact device ``__constant__`` byte footprint (10,592 B; +256 B with body_roll_ratio)."""
        total = int(
            self.resistance_matrix.nbytes
            + self.body_velocity_map.nbytes
            + self.pivot_link.nbytes
            + self.pivot_ratio.nbytes
            + self.shaft_axes.nbytes
            + self.pivot_drag.nbytes
        )
        if self.body_roll_ratio is not None:
            total += int(self.body_roll_ratio.nbytes)
        return total

    def verify(self, n_shafts: int = 5) -> tuple[str, ...]:
        """Statically validate Hook B shapes, symmetry, PSD/PD spectra, and tolerances."""
        errors: list[str] = []
        if not _is_strict_int(n_shafts) or int(n_shafts) != 5:
            errors.append(f"StokesPivotSpec requires n_shafts == 5, got {n_shafts!r}")

        mode_ok = isinstance(self.coupling_mode, str) and self.coupling_mode in (
            "direct",
            "mask_averaged",
        )
        if not mode_ok:
            errors.append(
                "StokesPivotSpec.coupling_mode must be 'direct' or 'mask_averaged', "
                f"got {self.coupling_mode!r}"
            )

        if self.body_roll_ratio is not None:
            brr = self.body_roll_ratio
            if not isinstance(brr, np.ndarray):
                errors.append("StokesPivotSpec.body_roll_ratio must be a numpy.ndarray or None")
            else:
                if brr.dtype != np.float64:
                    errors.append(
                        f"StokesPivotSpec.body_roll_ratio must have dtype float64, got {brr.dtype}"
                    )
                if brr.shape != (32,):
                    errors.append(
                        f"StokesPivotSpec.body_roll_ratio shape {brr.shape} != expected (32,)"
                    )
                if brr.size > 0 and not np.all(np.isfinite(brr)):
                    errors.append("StokesPivotSpec.body_roll_ratio contains non-finite values")

        expected_arrays = (
            ("resistance_matrix", (32, 5, 5)),
            ("body_velocity_map", (32, 2, 5)),
            ("pivot_link", (32, 5)),
            ("pivot_ratio", (32,)),
            ("shaft_axes", (5, 2)),
            ("pivot_drag", (2,)),
        )
        arrays_ok: dict[str, bool] = {}
        for fname, exp_shape in expected_arrays:
            arr = getattr(self, fname)
            ok = True
            if not isinstance(arr, np.ndarray):
                errors.append(f"StokesPivotSpec.{fname} must be a numpy.ndarray")
                ok = False
            else:
                if arr.dtype != np.float64:
                    errors.append(
                        f"StokesPivotSpec.{fname} must have dtype float64, got {arr.dtype}"
                    )
                    ok = False
                if arr.shape != exp_shape:
                    errors.append(
                        f"StokesPivotSpec.{fname} shape {arr.shape} != expected {exp_shape}"
                    )
                    ok = False
                if arr.size > 0 and not np.all(np.isfinite(arr)):
                    errors.append(f"StokesPivotSpec.{fname} contains non-finite values")
                    ok = False
            arrays_ok[fname] = ok

        tau_ok = (
            _is_real_number(self.viscoelastic_tau_s)
            and math.isfinite(float(self.viscoelastic_tau_s))
            and float(self.viscoelastic_tau_s) >= 0.0
        )
        if not tau_ok:
            errors.append(
                f"viscoelastic_tau_s must be finite and >= 0.0, got {self.viscoelastic_tau_s!r}"
            )
        stiff_ok = (
            _is_real_number(self.viscoelastic_stiffness)
            and math.isfinite(float(self.viscoelastic_stiffness))
            and float(self.viscoelastic_stiffness) >= 0.0
        )
        if not stiff_ok:
            errors.append(
                "viscoelastic_stiffness must be finite and >= 0.0, "
                f"got {self.viscoelastic_stiffness!r}"
            )
        if (
            tau_ok
            and stiff_ok
            and float(self.viscoelastic_tau_s) > 0.0
            and self.coupling_mode != "mask_averaged"
        ):
            if not (float(self.viscoelastic_stiffness) > 0.0):
                errors.append("viscoelastic_tau_s > 0.0 requires viscoelastic_stiffness > 0.0")

        if arrays_ok["pivot_drag"]:
            if not (float(self.pivot_drag[0]) > 0.0):
                errors.append(
                    f"pivot_drag[0] (transverse_drag) must be > 0.0, got {self.pivot_drag[0]!r}"
                )
            if not (float(self.pivot_drag[1]) >= 0.0):
                errors.append(
                    "pivot_drag[1] (hinge_stiffness_scale) must be >= 0.0, "
                    f"got {self.pivot_drag[1]!r}"
                )

        if arrays_ok["resistance_matrix"]:
            is_elastic_mask_avg = (
                mode_ok
                and self.coupling_mode == "mask_averaged"
                and tau_ok
                and float(self.viscoelastic_tau_s) > 0.0
            )
            require_strict_pd = (
                stiff_ok
                and float(self.viscoelastic_stiffness) == 0.0
                and not is_elastic_mask_avg
            )
            for mask in range(32):
                rmat = self.resistance_matrix[mask]
                sym_err = float(np.max(np.abs(rmat - rmat.T)))
                if sym_err > 1.0e-13:
                    errors.append(
                        f"resistance_matrix[{mask}] is not symmetric (max |R - R^T|={sym_err:.3e})"
                    )
                    continue
                eigs = np.linalg.eigvalsh(0.5 * (rmat + rmat.T))
                min_eig = float(eigs[0])
                if require_strict_pd:
                    if not (min_eig > 0.0):
                        errors.append(
                            f"resistance_matrix[{mask}] must be strictly positive definite "
                            f"when viscoelastic_stiffness == 0.0 (min_eig={min_eig:.3e})"
                        )
                else:
                    psd_tol = -1.0e-14 * max(1.0, float(eigs[-1]))
                    if not (min_eig >= psd_tol):
                        errors.append(
                            f"resistance_matrix[{mask}] must be positive semidefinite "
                            f"(min_eig={min_eig:.3e})"
                        )

        if not _is_strict_int(self.max_newton_iters) or not (1 <= int(self.max_newton_iters) <= 64):
            errors.append(
                f"max_newton_iters must be an integer in [1, 64], got {self.max_newton_iters!r}"
            )
        for tname in ("newton_tol", "residual_tol", "force_torque_tol"):
            tval = getattr(self, tname)
            if not (_is_real_number(tval) and math.isfinite(float(tval)) and float(tval) > 0.0):
                errors.append(f"{tname} must be finite and > 0.0, got {tval!r}")
        if not (
            _is_real_number(self.min_heat_tol)
            and math.isfinite(float(self.min_heat_tol))
            and float(self.min_heat_tol) <= 0.0
        ):
            errors.append(f"min_heat_tol must be finite and <= 0.0, got {self.min_heat_tol!r}")
        if type(self.use_exact_helical_integral) is not bool:
            errors.append(
                "use_exact_helical_integral must be a bool, "
                f"got {type(self.use_exact_helical_integral).__name__}"
            )

        return tuple(errors)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "resistance_matrix": self.resistance_matrix.tolist(),
            "body_velocity_map": self.body_velocity_map.tolist(),
            "pivot_link": self.pivot_link.tolist(),
            "pivot_ratio": self.pivot_ratio.tolist(),
            "shaft_axes": self.shaft_axes.tolist(),
            "pivot_drag": self.pivot_drag.tolist(),
            "viscoelastic_tau_s": float(self.viscoelastic_tau_s),
            "viscoelastic_stiffness": float(self.viscoelastic_stiffness),
            "max_newton_iters": int(self.max_newton_iters),
            "newton_tol": float(self.newton_tol),
            "residual_tol": float(self.residual_tol),
            "force_torque_tol": float(self.force_torque_tol),
            "min_heat_tol": float(self.min_heat_tol),
            "use_exact_helical_integral": bool(self.use_exact_helical_integral),
            "coupling_mode": str(self.coupling_mode),
            "body_roll_ratio": (
                None if self.body_roll_ratio is None else self.body_roll_ratio.tolist()
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StokesPivotSpec:
        """Deserialize a ``StokesPivotSpec`` from a dictionary produced by ``to_dict``."""
        if not isinstance(payload, Mapping):
            raise ValueError("StokesPivotSpec payload must be a mapping")
        return cls.create(
            resistance_matrix=payload["resistance_matrix"],
            body_velocity_map=payload["body_velocity_map"],
            pivot_link=payload["pivot_link"],
            pivot_ratio=payload["pivot_ratio"],
            shaft_axes=payload["shaft_axes"],
            pivot_drag=payload["pivot_drag"],
            viscoelastic_tau_s=float(payload.get("viscoelastic_tau_s", 0.0)),
            viscoelastic_stiffness=float(payload.get("viscoelastic_stiffness", 0.0)),
            max_newton_iters=int(payload.get("max_newton_iters", 18)),
            newton_tol=float(payload.get("newton_tol", 2.0e-13)),
            residual_tol=float(payload.get("residual_tol", 2.0e-15)),
            force_torque_tol=float(payload.get("force_torque_tol", 1.0e-11)),
            min_heat_tol=float(payload.get("min_heat_tol", -1.0e-16)),
            use_exact_helical_integral=bool(payload.get("use_exact_helical_integral", False)),
            coupling_mode=payload.get("coupling_mode", "direct"),
            body_roll_ratio=payload.get("body_roll_ratio"),
        )


@dataclass(frozen=True)
class PivotPoint:
    """Instantaneous solved operating point for 5-shaft Stokes-pivot hydrodynamics."""

    j: np.ndarray                 # float64 [5] per-shaft proton flux (s^-1)
    speed: float                  # axial swim speed (um / s)
    spin: float                   # axial body roll rate (rad / s)
    rate_perp: np.ndarray         # float64 [2] transverse angular rate in (tangent, h x tangent)
    abs_omega: np.ndarray         # float64 [5] absolute shaft angular rate (rad / s)
    rel_omega: np.ndarray         # float64 [5] shaft angular rate relative to body (rad / s)
    shaft_current_mM_s: float     # total shaft proton current (mM / s)
    delivered_work_pJ_s: float    # total mechanical power delivered by all 5 motors (pJ / s)
    motor_heat_pJ_s: float        # total motor internal dissipation (pJ / s)
    fluid_viscous_pJ_s: float     # axial + transverse fluid viscous dissipation (pJ / s)
    hinge_heat_pJ_s: float        # viscoelastic hinge dashpot dissipation rate (pJ / s)
    storage_pJ: float             # instantaneous elastic bundle shear storage (pJ)
    shape_target: np.ndarray      # float64 [2] viscoelastic equilibrium target shear
    newton_iters: int             # number of damped Newton iterations executed
    max_residual: float           # max normalized per-shaft motor equation residual
    shape_rate: np.ndarray        # float64 [2] viscoelastic shear rate d(shape)/dt (s^-1)
    roll_rate: float              # effective axial body roll rate (spin * body_roll_ratio[mask])
    kb_pJ: float = _DEFAULT_KB_PJ


def _effective_hinge_stiffness(spec: StokesPivotSpec) -> float:
    """Effective viscoelastic hinge stiffness ``K_eff`` (in kB*T units).

    Returns ``0.0`` in rigid mode (``viscoelastic_tau_s == 0.0`` or
    ``viscoelastic_stiffness == 0.0`` or ``pivot_drag[1] == 0.0``), and
    ``viscoelastic_stiffness * pivot_drag[1]`` when viscoelastic shear is active.
    """
    tau = float(spec.viscoelastic_tau_s)
    stiff = float(spec.viscoelastic_stiffness)
    scale = float(spec.pivot_drag[1])
    if tau <= 0.0 or stiff <= 0.0 or scale <= 0.0:
        return 0.0
    return stiff * scale


def _mask_averaged_stiffness(spec: StokesPivotSpec) -> float:
    """Effective viscoelastic stiffness rate ``k`` (s^-1) in ``mask_averaged`` mode.

    Returns ``0.0`` when ``viscoelastic_tau_s <= 0.0`` (rigid limit); otherwise
    ``viscoelastic_stiffness`` if ``> 0.0``, else ``0.75 / viscoelastic_tau_s``.
    """
    tau = float(spec.viscoelastic_tau_s)
    if tau <= 0.0:
        return 0.0
    stiff = float(spec.viscoelastic_stiffness)
    if stiff > 0.0:
        return stiff
    return 0.75 / tau


def _transverse_coupling_matrix(spec: StokesPivotSpec, mask: int) -> np.ndarray:
    """Compute the 5x2 shaft-to-transverse-pivot coupling matrix ``C``.

    ``C[i, a] = pivot_ratio[mask] * pivot_link[mask, i] * shaft_axes[i, a]`` for
    ``i in 0..4`` and ``a in {0, 1}``. Under ``coupling_mode == 'mask_averaged'``,
    inactive shafts (``((mask >> i) & 1) == 0``) have zero coupling row.
    """
    ratio = float(spec.pivot_ratio[mask])
    link = spec.pivot_link[mask]
    axes = spec.shaft_axes
    active_only = spec.coupling_mode == "mask_averaged"
    c_mat = np.zeros((5, 2), dtype=np.float64)
    for i in range(5):
        if active_only and not ((mask >> i) & 1):
            continue
        gain = ratio * float(link[i])
        c_mat[i, 0] = gain * float(axes[i, 0])
        c_mat[i, 1] = gain * float(axes[i, 1])
    return c_mat


def assemble_stokes_pivot_system(
    spec: StokesPivotSpec,
    mask: int,
    shape: np.ndarray | Sequence[float],
    dt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble symmetric 5x5 resistance ``M`` and 5-vector ``bias_work`` (matches CUDA).

    Supports both ``coupling_mode == 'direct'`` (D560 default, 0-ULP preserved) and
    ``coupling_mode == 'mask_averaged'`` (active-only mask-averaged shared-pivot
    Schur matrix with optional trapezoidal viscoelastic shear coupling over ``dt``).
    """
    if not _is_strict_int(mask) or not (0 <= int(mask) < 32):
        raise ValueError(f"mask must be an integer in [0, 31], got {mask!r}")
    m_idx = int(mask)
    s_arr = np.asarray(shape, dtype=np.float64)
    if s_arr.shape != (2,) or not np.all(np.isfinite(s_arr)):
        raise ValueError(f"shape must be a finite 2-vector, got {shape!r}")
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f >= 0.0):
        raise ValueError(f"dt must be finite and non-negative, got {dt!r}")
    if spec.coupling_mode not in ("direct", "mask_averaged"):
        raise ValueError(
            f"Unsupported coupling_mode {spec.coupling_mode!r}; "
            "expected 'direct' or 'mask_averaged'"
        )

    c_mat = _transverse_coupling_matrix(spec, m_idx)
    r_base = spec.resistance_matrix[m_idx]

    if spec.coupling_mode == "mask_averaged":
        s_perp = float(spec.pivot_drag[0])
        n_act = bin(m_idx).count("1")
        w = 1.0 / float(max(1, n_act))
        z = 1.0 + w * float(n_act)
        tau = float(spec.viscoelastic_tau_s)
        k_ma = _mask_averaged_stiffness(spec)
        bias_work = np.zeros(5, dtype=np.float64)
        if tau > 0.0:
            d_v = 1.0 / (4.0 * z - 1.0 + 2.0 * z * k_ma * dt_f)
            o0 = -2.0 * k_ma * d_v * float(s_arr[0])
            o1 = -2.0 * k_ma * d_v * float(s_arr[1])
            for i in range(5):
                bias_work[i] = -s_perp * w * (c_mat[i, 0] * o0 + c_mat[i, 1] * o1)
        else:
            d_v = 0.0
        alpha = (1.0 + d_v) / z
        m_mat = np.empty((5, 5), dtype=np.float64)
        for i in range(5):
            ci0, ci1 = c_mat[i, 0], c_mat[i, 1]
            for k in range(5):
                cc = ci0 * c_mat[k, 0] + ci1 * c_mat[k, 1]
                delta_ik = 1.0 if i == k else 0.0
                m_mat[i, k] = (
                    0.5 * (float(r_base[i, k]) + float(r_base[k, i]))
                    + s_perp * w * (delta_ik - alpha * w) * cc
                )
        return m_mat, bias_work

    d_perp = float(spec.pivot_drag[0])
    k_eff = _effective_hinge_stiffness(spec)
    tau = float(spec.viscoelastic_tau_s)

    inv_trans = 1.0 / d_perp
    bias_work = np.zeros(5, dtype=np.float64)
    if k_eff > 0.0 and tau > 0.0:
        gamma_h = k_eff * tau
        inv_trans += 1.0 / gamma_h
        inv_tau = 1.0 / tau
        s0, s1 = float(s_arr[0]), float(s_arr[1])
        for i in range(5):
            bias_work[i] = -inv_tau * (c_mat[i, 0] * s0 + c_mat[i, 1] * s1)

    m_mat = np.empty((5, 5), dtype=np.float64)
    for i in range(5):
        ci0, ci1 = c_mat[i, 0], c_mat[i, 1]
        for k in range(5):
            cc = ci0 * c_mat[k, 0] + ci1 * c_mat[k, 1]
            m_mat[i, k] = 0.5 * (float(r_base[i, k]) + float(r_base[k, i])) + inv_trans * cc
    return m_mat, bias_work


def cholesky_solve_5x5(H: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """Explicit unrolled-equivalent 5x5 SPD Cholesky solver ``(L L^T) x = rhs``.

    Reads only the lower triangle of ``H`` and returns ``None`` immediately if any
    Cholesky pivot is non-positive or non-finite. Matches ``kernels/hydro_5x5.cuh``.
    """
    h_mat = np.asarray(H, dtype=np.float64)
    b_vec = np.asarray(rhs, dtype=np.float64)
    if h_mat.shape != (5, 5) or b_vec.shape != (5,):
        return None

    l_mat = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(i):
            s = float(h_mat[i, j])
            for k in range(j):
                s -= l_mat[i, k] * l_mat[j, k]
            val = s / l_mat[j, j]
            if not math.isfinite(val):
                return None
            l_mat[i, j] = val
        s = float(h_mat[i, i])
        for k in range(i):
            s -= l_mat[i, k] * l_mat[i, k]
        if not (math.isfinite(s) and s > 0.0):
            return None
        l_mat[i, i] = math.sqrt(s)

    # Forward substitution L y = rhs
    y = np.zeros(5, dtype=np.float64)
    for i in range(5):
        s = float(b_vec[i])
        for k in range(i):
            s -= l_mat[i, k] * y[k]
        val = s / l_mat[i, i]
        if not math.isfinite(val):
            return None
        y[i] = val

    # Backward substitution L^T x = y
    x = np.zeros(5, dtype=np.float64)
    for i in range(4, -1, -1):
        s = y[i]
        for k in range(i + 1, 5):
            s -= l_mat[k, i] * x[k]
        val = s / l_mat[i, i]
        if not math.isfinite(val):
            return None
        x[i] = val
    return x


def solve_stokes_pivot(
    spec: StokesPivotSpec,
    active: Sequence[int] | np.ndarray,
    cw: int | None,
    drv: float,
    motor_gears: np.ndarray | Sequence[float] | None = None,
    fluid: np.ndarray | Sequence[float] | None = None,
    shape: np.ndarray | Sequence[float] = (0.0, 0.0),
    kb_pJ: float = _DEFAULT_KB_PJ,
    *,
    h_free_mM: float = 2.5e-5,
    attempt_s: float = 2200.0,
    intermediate: float = 4.0,
    pause_factor: float = 1.0e3,
    angle: float = 2.0 * math.pi / 26.0,
    ions: float = _DEFAULT_IONS_PER_MM,
    dt: float = 0.0,
    j_warm: np.ndarray | Sequence[float] | None = None,
) -> PivotPoint:
    """Solve the 5-shaft Stokes-pivot hydrodynamics via Cholesky-damped interior Newton.

    Performs fraction-to-boundary interior Newton over ``j in (lo, hi)^5`` matching
    ``kernels/hydro_5x5.cuh::stokes_pivot_solve`` operation-for-operation, followed by
    fail-closed per-shaft residual, transverse/hinge torque balance, mechanical power
    closure, and per-shaft entropy/heat production checks (raising ``ValueError``
    corresponding to device ``ERR_PIVOT_SOLVE_FAILED = 25``).

    Supports both ``coupling_mode == 'direct'`` and ``coupling_mode == 'mask_averaged'``,
    optional ``body_roll_ratio[32]`` scaling, step size ``dt >= 0``, and optional
    interior warm-start vector ``j_warm``.
    """
    _ = fluid  # Retained in signature for caller symmetry; Schur R + pivot_drag govern dissipation.
    if spec.coupling_mode not in ("direct", "mask_averaged"):
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): "
            f"invalid coupling_mode {spec.coupling_mode!r}"
        )
    act_arr = np.asarray(active)
    if act_arr.shape != (5,):
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): active must have shape (5,), "
            f"got {act_arr.shape}"
        )
    bits = [1 if int(act_arr[i]) != 0 else 0 for i in range(5)]
    cw_count = sum(bits)
    if cw is not None:
        if not _is_strict_int(cw) or int(cw) != cw_count:
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): cw={cw!r} disagrees "
                f"with active bit count {cw_count}"
            )
    mask = 0
    for i in range(5):
        if bits[i]:
            mask |= 1 << i

    s_arr = np.asarray(shape, dtype=np.float64)
    if s_arr.shape != (2,) or not np.all(np.isfinite(s_arr)):
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): invalid shape {shape!r}"
        )

    drv_f = float(drv)
    h_f = float(h_free_mM)
    att_f = float(attempt_s)
    inter_f = float(intermediate)
    pf_f = float(pause_factor)
    ang_f = float(angle)
    ions_f = float(ions)
    kb_f = float(kb_pJ)
    dt_f = float(dt)
    d_perp = float(spec.pivot_drag[0])
    if not (
        math.isfinite(drv_f)
        and math.isfinite(h_f)
        and h_f >= 0.0
        and math.isfinite(att_f)
        and att_f > 0.0
        and math.isfinite(inter_f)
        and math.isfinite(pf_f)
        and pf_f >= 0.0
        and math.isfinite(ang_f)
        and ang_f > 0.0
        and math.isfinite(ions_f)
        and ions_f > 0.0
        and math.isfinite(kb_f)
        and kb_f > 0.0
        and math.isfinite(dt_f)
        and dt_f >= 0.0
        and math.isfinite(d_perp)
        and d_perp > 0.0
    ):
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): non-finite or invalid motor scalar"
        )

    # Resolve per-shaft gear sign (+1 CCW, -1 CW)
    if motor_gears is None:
        gears = np.array([1.0 - 2.0 * float(bits[i]) for i in range(5)], dtype=np.float64)
    else:
        g_arr = np.asarray(motor_gears, dtype=np.float64)
        if g_arr.shape == (5,):
            gears = g_arr.copy()
        elif g_arr.shape == (6, 5):
            gears = np.array([1.0 - 2.0 * float(bits[i]) for i in range(5)], dtype=np.float64)
        else:
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): motor_gears must have "
                f"shape (5,) or (6, 5), got {g_arr.shape}"
            )

    m_mat, bias_work = assemble_stokes_pivot_system(spec, mask, s_arr, dt=dt_f)

    # Exact serial-motor domain bounds matching common.cuh::eval_shafts_warm_impl
    u = math.exp((drv_f - inter_f) * 0.5)
    inv_u = 1.0 / u
    a = u + inv_u + 1.0
    cap = att_f / (1.0 + h_f * pf_f)
    lo = -cap * inv_u
    hi = cap * u / a
    span = hi - lo
    if not (math.isfinite(lo) and math.isfinite(hi) and span > 0.0):
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): invalid motor flux domain"
        )

    j_init = 0.0 if (lo < 0.0 < hi) else 0.5 * (lo + hi)
    j = np.full(5, j_init, dtype=np.float64)
    if j_warm is not None:
        jw_arr = np.asarray(j_warm, dtype=np.float64)
        if jw_arr.shape != (5,):
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): "
                f"j_warm must have shape (5,), got {jw_arr.shape}"
            )
        if all(
            math.isfinite(float(jw_arr[i])) and lo < float(jw_arr[i]) < hi
            for i in range(5)
        ):
            j = jw_arr.copy()

    inv_095 = 1.0 / 0.95
    max_iters = int(spec.max_newton_iters)
    newton_tol = float(spec.newton_tol)

    converged = False
    iters_done = 0
    res_vec = np.empty(5, dtype=np.float64)
    h_mat = np.empty((5, 5), dtype=np.float64)

    for it in range(max_iters):
        iters_done = it + 1
        max_abs_r = 0.0
        for i in range(5):
            li = j[i] - lo
            hi_i = hi - j[i]
            if not (li > 0.0 and hi_i > 0.0):
                raise ValueError(
                    f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): j[{i}] left (lo, hi)"
                )
            mj = (
                m_mat[i, 0] * j[0]
                + m_mat[i, 1] * j[1]
                + m_mat[i, 2] * j[2]
                + m_mat[i, 3] * j[3]
                + m_mat[i, 4] * j[4]
            )
            ri = mj + bias_work[i] - (inter_f + math.log(a * hi_i / li))
            if not math.isfinite(ri):
                raise ValueError(
                    f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): non-finite residual"
                )
            res_vec[i] = ri
            abs_ri = abs(ri)
            if abs_ri > max_abs_r:
                max_abs_r = abs_ri

        # Assemble symmetric SPD Hessian H = M + diag(span / ((j[i] - lo) * (hi - j[i])))
        for i in range(5):
            for k in range(5):
                h_mat[i, k] = m_mat[i, k]
            h_mat[i, i] += span / ((j[i] - lo) * (hi - j[i]))

        step = cholesky_solve_5x5(h_mat, res_vec)
        if step is None:
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): "
                "5x5 Cholesky factorization encountered non-SPD or non-finite pivot"
            )

        scale = 1.0
        for i in range(5):
            f_lo = step[i] / (j[i] - lo)
            f_hi = -step[i] / (hi - j[i])
            scale = max(scale, max(f_lo, f_hi) * inv_095)
        inv_scale = 1.0 if scale == 1.0 else (1.0 / scale)

        j_next = np.empty(5, dtype=np.float64)
        fixed = True
        for i in range(5):
            nj = j[i] - step[i] * inv_scale
            if not (math.isfinite(nj) and lo < nj < hi):
                raise ValueError(
                    f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): "
                    "damped Newton iterate escaped (lo, hi)"
                )
            if nj != j[i]:
                fixed = False
            j_next[i] = nj
        j = j_next

        # After accepting a polishing step once max_abs_r <= newton_tol, converge cleanly
        if max_abs_r <= newton_tol or fixed:
            # Verify post-update residual is within newton_tol
            post_r = 0.0
            for i in range(5):
                mj = float(m_mat[i] @ j)
                ri = mj + bias_work[i] - (inter_f + math.log(a * (hi - j[i]) / (j[i] - lo)))
                post_r = max(post_r, abs(ri))
            if post_r <= newton_tol:
                converged = True
                break

    if not converged:
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): "
            f"Newton solver failed to converge in {max_iters} iterations"
        )

    # Compute exact mechanical outputs and post-solve physical invariants
    w_vec = m_mat @ j + bias_work
    residual_scale = max(1.0, span)
    max_eq_res = 0.0
    delivered_kt = 0.0
    motor_heat_kt = 0.0
    for i in range(5):
        rr = math.exp(float(w_vec[i]) - inter_f)
        j_calc = cap * (u - rr * inv_u) / (a + rr)
        eq_res = abs(j_calc - float(j[i])) / residual_scale
        if not (math.isfinite(eq_res) and eq_res < float(spec.residual_tol)):
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): shaft {i} equation "
                f"residual {eq_res:.3e} >= residual_tol={spec.residual_tol:.3e}"
            )
        if eq_res > max_eq_res:
            max_eq_res = eq_res

        q_i_pJ_s = float(j[i]) * (drv_f - float(w_vec[i])) * kb_f
        if not (math.isfinite(q_i_pJ_s) and q_i_pJ_s >= float(spec.min_heat_tol)):
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): shaft {i} entropy/heat "
                f"rate {q_i_pJ_s:.3e} pJ/s < min_heat_tol={spec.min_heat_tol:.3e}"
            )
        delivered_kt += float(j[i]) * float(w_vec[i])
        motor_heat_kt += float(j[i]) * (drv_f - float(w_vec[i]))

    rel_omega = gears * ang_f * j
    bmap = spec.body_velocity_map[mask]
    speed = float(bmap[0] @ rel_omega)
    spin = float(bmap[1] @ rel_omega)
    abs_omega = spin + rel_omega

    if spec.body_roll_ratio is not None:
        roll_ratio = float(spec.body_roll_ratio[mask])
        if not math.isfinite(roll_ratio):
            raise ValueError(
                f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): "
                f"non-finite body_roll_ratio[{mask}]={roll_ratio!r}"
            )
        roll_rate = spin * roll_ratio
    else:
        roll_rate = spin

    c_mat = _transverse_coupling_matrix(spec, mask)
    r_base = spec.resistance_matrix[mask]
    axial_visc_kt = float(j @ (r_base @ j))
    tau = float(spec.viscoelastic_tau_s)

    if spec.coupling_mode == "mask_averaged":
        s_perp = d_perp
        n_act = bin(mask).count("1")
        w_act = 1.0 / float(max(1, n_act))
        z = 1.0 + w_act * float(n_act)
        k_ma = _mask_averaged_stiffness(spec)
        if tau > 0.0:
            d_v = 1.0 / (4.0 * z - 1.0 + 2.0 * z * k_ma * dt_f)
            o_vec = np.array(
                [-2.0 * k_ma * d_v * float(s_arr[0]), -2.0 * k_ma * d_v * float(s_arr[1])],
                dtype=np.float64,
            )
        else:
            d_v = 0.0
            o_vec = np.zeros(2, dtype=np.float64)
        alpha = (1.0 + d_v) / z

        b_agg = np.zeros(2, dtype=np.float64)
        for i in range(5):
            b_agg[0] += w_act * float(j[i]) * float(c_mat[i, 0])
            b_agg[1] += w_act * float(j[i]) * float(c_mat[i, 1])

        rate_perp = alpha * b_agg + o_vec
        if tau > 0.0:
            shape_rate = 2.0 * d_v * b_agg + 2.0 * z * o_vec
        else:
            shape_rate = np.zeros(2, dtype=np.float64)
        b_vec = rate_perp - shape_rate

        node_visc = 0.5 * (
            float(rate_perp @ rate_perp)
            + float(b_vec @ b_vec)
            + float(shape_rate @ shape_rate)
        )
        shaft_visc = 0.0
        for i in range(5):
            if (mask >> i) & 1:
                dx0 = float(j[i]) * float(c_mat[i, 0]) - float(rate_perp[0])
                dx1 = float(j[i]) * float(c_mat[i, 1]) - float(rate_perp[1])
                shaft_visc += w_act * (dx0 * dx0 + dx1 * dx1)
        fluid_visc_kt = axial_visc_kt + s_perp * (node_visc + shaft_visc)
        hinge_heat_kt = 0.0

        if tau > 0.0:
            k_eff_ma = s_perp * k_ma
            shape_target = b_agg / (2.0 * z * k_ma)
            storage_kt = 0.5 * k_eff_ma * float(s_arr @ s_arr)
            s_mid = s_arr + 0.5 * dt_f * shape_rate
            dstorage_dt_kt = k_eff_ma * float(s_mid @ shape_rate)
            shear_scale = max(
                1.0,
                abs(float(shape_rate[0])),
                abs(float(shape_rate[1])),
                k_ma * abs(float(s_arr[0])),
                k_ma * abs(float(s_arr[1])),
            )
            hinge_torque_res = (
                float(
                    np.max(
                        np.abs(
                            (1.0 + 0.5 * k_ma * dt_f) * shape_rate
                            - 0.5 * rate_perp
                            + k_ma * s_arr
                        )
                    )
                )
                / shear_scale
            )
        else:
            shape_target = np.zeros(2, dtype=np.float64)
            storage_kt = 0.0
            dstorage_dt_kt = 0.0
            hinge_torque_res = 0.0

        hub_scale = max(
            1.0,
            abs(float(b_agg[0])),
            abs(float(b_agg[1])),
            abs(float(rate_perp[0])),
            abs(float(rate_perp[1])),
        )
        body_torque_res = (
            float(np.max(np.abs(z * rate_perp - 0.5 * shape_rate - b_agg))) / hub_scale
        )
    else:
        q_perp = c_mat.T @ j
        rate_perp = q_perp / d_perp
        trans_visc_kt = d_perp * float(rate_perp @ rate_perp)
        fluid_visc_kt = axial_visc_kt + trans_visc_kt

        k_eff = _effective_hinge_stiffness(spec)
        if k_eff > 0.0 and tau > 0.0:
            gamma_h = k_eff * tau
            shape_target = q_perp / k_eff
            shape_rate = (shape_target - s_arr) / tau
            hinge_heat_kt = gamma_h * float(shape_rate @ shape_rate)
            storage_kt = 0.5 * k_eff * float(s_arr @ s_arr)
            dstorage_dt_kt = k_eff * float(s_arr @ shape_rate)
            hinge_torque_res = float(
                np.max(np.abs(q_perp - (k_eff * s_arr + gamma_h * shape_rate)))
            )
        else:
            shape_target = np.zeros(2, dtype=np.float64)
            shape_rate = np.zeros(2, dtype=np.float64)
            hinge_heat_kt = 0.0
            storage_kt = 0.0
            dstorage_dt_kt = 0.0
            hinge_torque_res = 0.0

        body_torque_res = float(np.max(np.abs(q_perp - d_perp * rate_perp)))

    # Force/torque balance and mechanical power closure verification
    power_res_kt = abs(delivered_kt - (fluid_visc_kt + hinge_heat_kt + dstorage_dt_kt))
    power_scale = max(1.0, abs(delivered_kt))
    ft_tol = float(spec.force_torque_tol)
    if not (
        math.isfinite(body_torque_res)
        and body_torque_res < ft_tol
        and math.isfinite(hinge_torque_res)
        and hinge_torque_res < ft_tol
        and math.isfinite(power_res_kt)
        and (power_res_kt / power_scale) < ft_tol
    ):
        raise ValueError(
            f"ERR_PIVOT_SOLVE_FAILED ({ERR_PIVOT_SOLVE_FAILED}): balance check failed "
            f"(body_torque={body_torque_res:.3e}, hinge_torque={hinge_torque_res:.3e}, "
            f"power_rel={power_res_kt / power_scale:.3e})"
        )

    return PivotPoint(
        j=np.ascontiguousarray(j, dtype=np.float64),
        speed=speed,
        spin=spin,
        rate_perp=np.ascontiguousarray(rate_perp, dtype=np.float64),
        abs_omega=np.ascontiguousarray(abs_omega, dtype=np.float64),
        rel_omega=np.ascontiguousarray(rel_omega, dtype=np.float64),
        shaft_current_mM_s=float(np.sum(j)) / ions_f,
        delivered_work_pJ_s=delivered_kt * kb_f,
        motor_heat_pJ_s=motor_heat_kt * kb_f,
        fluid_viscous_pJ_s=fluid_visc_kt * kb_f,
        hinge_heat_pJ_s=hinge_heat_kt * kb_f,
        storage_pJ=storage_kt * kb_f,
        shape_target=np.ascontiguousarray(shape_target, dtype=np.float64),
        newton_iters=iters_done,
        max_residual=max_eq_res,
        shape_rate=np.ascontiguousarray(shape_rate, dtype=np.float64),
        roll_rate=roll_rate,
        kb_pJ=kb_f,
    )


def _rodrigues_coeffs(theta: float) -> tuple[float, float, float]:
    """Return ``(sinc(theta), cosc(theta), c2(theta))`` with exact small-angle Taylor series.

    - ``sinc(theta) = sin(theta) / theta``
    - ``cosc(theta) = (1 - cos(theta)) / theta^2``
    - ``c2(theta)   = (theta - sin(theta)) / theta^3``
    """
    t = float(theta)
    if t < 1.0e-6:
        t2 = t * t
        t4 = t2 * t2
        sinc = 1.0 - t2 / 6.0 + t4 / 120.0
        cosc = 0.5 - t2 / 24.0 + t4 / 720.0
        c2 = (1.0 / 6.0) - t2 / 120.0 + t4 / 5040.0
        return sinc, cosc, c2
    inv_t = 1.0 / t
    inv_t2 = inv_t * inv_t
    sin_t = math.sin(t)
    cos_t = math.cos(t)
    sinc = sin_t * inv_t
    cosc = (1.0 - cos_t) * inv_t2
    c2 = (t - sin_t) * inv_t2 * inv_t
    return sinc, cosc, c2


def _rodrigues_rotate(phi: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector ``v`` by rotation vector ``phi`` (angle ``theta = ||phi||``)."""
    theta = math.sqrt(float(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]))
    sinc, cosc, _ = _rodrigues_coeffs(theta)
    pxv = np.cross(phi, v)
    pxpxv = np.cross(phi, pxv)
    return v + sinc * pxv + cosc * pxpxv


def _orthonormalize_frame(
    h: np.ndarray,
    tangent: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal triad ``(e0, e1, e2)`` from ``(h, tangent)``."""
    hn = math.sqrt(float(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]))
    if not (math.isfinite(hn) and hn > 0.0):
        raise ValueError(f"Heading vector must have positive finite norm, got {h!r}")
    e0 = h / hn
    t_proj = tangent - float(np.dot(tangent, e0)) * e0
    tn = math.sqrt(float(t_proj[0] * t_proj[0] + t_proj[1] * t_proj[1] + t_proj[2] * t_proj[2]))
    if not (math.isfinite(tn) and tn > 0.0):
        raise ValueError(f"Tangent vector must be non-collinear with heading, got {tangent!r}")
    e1 = t_proj / tn
    e2 = np.cross(e0, e1)
    return e0, e1, e2


def _perpendicular_vec(h: np.ndarray, azimuth: float) -> np.ndarray:
    """Unit vector perpendicular to ``h`` at ``azimuth`` matching ``common.cuh::perpendicular``."""
    axis = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(h[2])) < 0.8
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    t = np.cross(h, axis)
    inv_len = 1.0 / math.sqrt(float(np.dot(t, t)))
    t = t * inv_len
    b = np.cross(h, t)
    cs = math.cos(float(azimuth))
    sn = math.sin(float(azimuth))
    return cs * t + sn * b


def stokes_pivot_travel(
    x: np.ndarray | Sequence[float],
    h: np.ndarray | Sequence[float],
    tangent: np.ndarray | Sequence[float],
    shape: np.ndarray | Sequence[float],
    point: PivotPoint,
    dt: float,
    spec: StokesPivotSpec,
    *,
    kb_pJ: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Advance rigid pose ``(x, h, tangent)`` via SO(3) Rodrigues and viscoelastic ``shape``.

    Returns ``(x_new, h_new, tangent_new, shape_new, delta_storage_pJ, hinge_heat_pJ)``.
    Matches ``kernels/hydro_5x5.cuh::stokes_pivot_travel`` operation-for-operation:
      - Exact Taylor ``sinc``/``cosc``/``c2`` for ``theta < 1e-6``.
      - Midpoint twist translation (``use_exact_helical_integral=False``) or exact
        analytic helical integral (``use_exact_helical_integral=True``).
      - Gram-Schmidt orthonormalization of ``(h_new, tangent_new)`` to ``< 1e-15``.
      - Exact exponential viscoelastic update of ``shape[2]`` with cancellation-free
        ``delta_storage_pJ`` and ``hinge_heat_pJ`` satisfying
        ``hinge_heat_pJ + delta_storage_pJ == K_eff * dot(shape_target, shape_new - shape) * kb``.
    """
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f >= 0.0):
        raise ValueError(f"dt must be finite and non-negative, got {dt!r}")
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    t_arr = np.asarray(tangent, dtype=np.float64)
    s_arr = np.asarray(shape, dtype=np.float64)
    if x_arr.shape != (3,) or h_arr.shape != (3,) or t_arr.shape != (3,) or s_arr.shape != (2,):
        raise ValueError("Expected shapes x:(3,), h:(3,), tangent:(3,), shape:(2,)")

    e0, e1, e2 = _orthonormalize_frame(h_arr, t_arr)
    omega = (
        float(point.roll_rate) * e0
        + float(point.rate_perp[0]) * e1
        + float(point.rate_perp[1]) * e2
    )
    phi = omega * dt_f
    theta = math.sqrt(float(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]))

    if spec.use_exact_helical_integral:
        _, cosc, c2 = _rodrigues_coeffs(theta)
        pxe0 = np.cross(phi, e0)
        pxpxe0 = np.cross(phi, pxe0)
        mean_dir = e0 + cosc * pxe0 + c2 * pxpxe0
    else:
        mean_dir = _rodrigues_rotate(0.5 * phi, e0)

    x_new = x_arr + (float(point.speed) * dt_f) * mean_dir
    h_rot = _rodrigues_rotate(phi, e0)
    t_rot = _rodrigues_rotate(phi, e1)
    h_new, t_new, _ = _orthonormalize_frame(h_rot, t_rot)

    kb_f = float(point.kb_pJ if kb_pJ is None else kb_pJ)
    tau = float(spec.viscoelastic_tau_s)
    if spec.coupling_mode == "mask_averaged":
        k_ma = _mask_averaged_stiffness(spec)
        s_perp = float(spec.pivot_drag[0])
        if tau > 0.0 and k_ma > 0.0 and s_perp > 0.0 and dt_f > 0.0:
            k_eff_ma = s_perp * k_ma
            dshape = dt_f * np.asarray(point.shape_rate, dtype=np.float64)
            shape_new = s_arr + dshape
            delta_storage_pJ = (
                0.5 * k_eff_ma * float(np.dot(2.0 * s_arr + dshape, dshape)) * kb_f
            )
            hinge_heat_pJ = 0.0
        else:
            shape_new = s_arr.copy()
            delta_storage_pJ = 0.0
            hinge_heat_pJ = 0.0
    else:
        k_eff = _effective_hinge_stiffness(spec)
        if k_eff > 0.0 and tau > 0.0 and dt_f > 0.0:
            diff = point.shape_target - s_arr
            phi_exp = -math.expm1(-dt_f / tau)
            dshape = phi_exp * diff
            shape_new = s_arr + dshape
            delta_storage_pJ = 0.5 * k_eff * float(np.dot(2.0 * s_arr + dshape, dshape)) * kb_f
            phi2_exp = -math.expm1(-2.0 * dt_f / tau)
            hinge_heat_pJ = 0.5 * k_eff * float(np.dot(diff, diff)) * phi2_exp * kb_f
        else:
            shape_new = s_arr.copy()
            delta_storage_pJ = 0.0
            hinge_heat_pJ = 0.0

    return (
        np.ascontiguousarray(x_new, dtype=np.float64),
        np.ascontiguousarray(h_new, dtype=np.float64),
        np.ascontiguousarray(t_new, dtype=np.float64),
        np.ascontiguousarray(shape_new, dtype=np.float64),
        float(delta_storage_pJ),
        float(hinge_heat_pJ),
    )


def stokes_pivot_predict_midpoint_shape(
    shape: np.ndarray | Sequence[float],
    start_point: PivotPoint,
    dt: float,
    spec: StokesPivotSpec,
) -> tuple[np.ndarray, float]:
    """Predict midpoint viscoelastic bundle shape ``(shape_mid, mid_dt_pivot)`` at ``t + dt/2``.

    Matches ``kernels/hydro_5x5.cuh::stokes_pivot_predict_midpoint_shape``:
      - Rigid mode (``viscoelastic_tau_s <= 0``): returns ``(shape, 0.0)`` (0-ULP pass-through).
      - Direct viscoelastic mode: explicit 2nd-order midpoint predictor
        ``shape_mid = shape + 0.5 * dt * start_point.shape_rate``, ``mid_dt_pivot = 0.0``.
      - Mask-averaged viscoelastic mode: ``shape_mid = shape``, ``mid_dt_pivot = dt`` (the
        ``dt``-implicit Schur solve evaluates the exact Crank-Nicolson midpoint).
    """
    s_arr = np.ascontiguousarray(shape, dtype=np.float64)
    if s_arr.shape != (2,) or not np.all(np.isfinite(s_arr)):
        raise ValueError(f"shape must be finite length-2 vector, got {shape!r}")
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f >= 0.0):
        raise ValueError(f"dt must be finite and non-negative, got {dt!r}")
    tau = float(spec.viscoelastic_tau_s)
    if tau > 0.0 and dt_f > 0.0:
        if spec.coupling_mode == "mask_averaged":
            return s_arr.copy(), dt_f
        return (
            np.ascontiguousarray(
                s_arr + 0.5 * dt_f * np.asarray(start_point.shape_rate, dtype=np.float64),
                dtype=np.float64,
            ),
            0.0,
        )
    return s_arr.copy(), 0.0


def stokes_pivot_midpoint_step(
    x: np.ndarray | Sequence[float],
    h: np.ndarray | Sequence[float],
    tangent: np.ndarray | Sequence[float],
    shape: np.ndarray | Sequence[float],
    active: Sequence[int] | np.ndarray,
    *,
    drv_start: float,
    h_free_start_mM: float,
    drv_mid: float,
    h_free_mid_mM: float,
    dt: float,
    spec: StokesPivotSpec,
    attempt_s: float,
    intermediate: float,
    pause_factor: float,
    angle: float,
    ions: float,
    kb_pJ: float = _DEFAULT_KB_PJ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, PivotPoint]:
    """Execute one full 2nd-order midpoint Hook B hydrodynamic + viscoelastic step."""
    cw_count = int(sum(1 for a in active if int(a) != 0))
    pt_start = solve_stokes_pivot(
        spec,
        active,
        cw_count,
        drv=drv_start,
        h_free_mM=h_free_start_mM,
        shape=shape,
        attempt_s=attempt_s,
        intermediate=intermediate,
        pause_factor=pause_factor,
        angle=angle,
        ions=ions,
        kb_pJ=kb_pJ,
        dt=0.0,
    )
    shape_mid, mid_dt_pivot = stokes_pivot_predict_midpoint_shape(shape, pt_start, dt, spec)
    pt_mid = solve_stokes_pivot(
        spec,
        active,
        cw_count,
        drv=drv_mid,
        h_free_mM=h_free_mid_mM,
        shape=shape_mid,
        attempt_s=attempt_s,
        intermediate=intermediate,
        pause_factor=pause_factor,
        angle=angle,
        ions=ions,
        kb_pJ=kb_pJ,
        dt=mid_dt_pivot,
    )
    x1, h1, t1, s1, d_st, h_heat = stokes_pivot_travel(
        x, h, tangent, shape, pt_mid, dt, spec, kb_pJ=kb_pJ
    )
    return x1, h1, t1, s1, d_st, h_heat, pt_mid


def stokes_pivot_kick(
    h: np.ndarray | Sequence[float],
    tangent: np.ndarray | Sequence[float],
    dtheta: float,
    azimuth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Deflect heading ``h`` by angle ``dtheta`` at ``azimuth`` and parallel-transport ``tangent``.

    Matches ``kernels/hydro_5x5.cuh::stokes_pivot_kick`` and preserves exact
    orthonormality ``|h_next| = |tangent_next| = 1``, ``h_next . tangent_next = 0``.
    """
    dt_f = float(dtheta)
    az_f = float(azimuth)
    if not (math.isfinite(dt_f) and dt_f >= 0.0 and math.isfinite(az_f)):
        raise ValueError(
            f"dtheta must be finite >= 0 and azimuth finite, got dtheta={dtheta!r}, az={azimuth!r}"
        )
    h_arr = np.asarray(h, dtype=np.float64)
    t_arr = np.asarray(tangent, dtype=np.float64)
    if h_arr.shape != (3,) or t_arr.shape != (3,):
        raise ValueError("h and tangent must be 3-vectors")
    e0, e1, _ = _orthonormalize_frame(h_arr, t_arr)
    if dt_f == 0.0:
        return (
            np.ascontiguousarray(e0, dtype=np.float64),
            np.ascontiguousarray(e1, dtype=np.float64),
        )

    perp = _perpendicular_vec(e0, az_f)
    cs = math.cos(dt_f)
    sn = math.sin(dt_f)
    one_minus_c = 2.0 * math.sin(0.5 * dt_f) ** 2
    h_next = cs * e0 + sn * perp

    # Geodesic rotation axis u = e0 x perp (unit vector since e0 _|_ perp)
    u = np.cross(e0, perp)
    uxt = np.cross(u, e1)
    uxuxt = np.cross(u, uxt)
    t_next = e1 + sn * uxt + one_minus_c * uxuxt

    h_out, t_out, _ = _orthonormalize_frame(h_next, t_next)
    return (
        np.ascontiguousarray(h_out, dtype=np.float64),
        np.ascontiguousarray(t_out, dtype=np.float64),
    )


def _rotmat_to_quat_xyzw(e0: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Shepperd's numerically optimal ``SO(3)`` matrix-to-``xyzw`` quaternion extraction.

    Column basis ``R = [e0, e1, e2]`` maps body ``(1, 0, 0) -> e0``, ``(0, 1, 0) -> e1``,
    ``(0, 0, 1) -> e2``.
    """
    r00, r10, r20 = float(e0[0]), float(e0[1]), float(e0[2])
    r01, r11, r21 = float(e1[0]), float(e1[1]), float(e1[2])
    r02, r12, r22 = float(e2[0]), float(e2[1]), float(e2[2])
    tr = r00 + r11 + r22

    if tr >= r00 and tr >= r11 and tr >= r22:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + tr))
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 >= r11 and r00 >= r22:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + r00 - r11 - r22))
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 >= r22:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + r11 - r00 - r22))
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + r22 - r00 - r11))
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    nrm = math.sqrt(float(np.dot(q, q)))
    return q / nrm


def quaternions_from_heading_tangent(
    headings: np.ndarray,
    tangents: np.ndarray,
) -> np.ndarray:
    """Convert ``(headings, tangents)`` into continuous unit ``xyzw`` quaternions.

    Supports shapes ``(T, 3) -> (T, 4)`` and ``(B, T, 3) -> (B, T, 4)``. Uses
    Shepperd's method on the orthonormal triad ``R = [e0, e1, e2]`` and enforces
    hemisphere continuity ``q[t] . q[t-1] >= 0`` along the time axis.
    """
    h_arr = np.asarray(headings, dtype=np.float64)
    t_arr = np.asarray(tangents, dtype=np.float64)
    if h_arr.shape != t_arr.shape:
        raise ValueError(
            f"headings shape {h_arr.shape} != tangents shape {t_arr.shape}"
        )
    if h_arr.ndim not in (2, 3) or h_arr.shape[-1] != 3:
        raise ValueError(
            f"Expected shape (T, 3) or (B, T, 3), got {h_arr.shape}"
        )
    if not (np.all(np.isfinite(h_arr)) and np.all(np.isfinite(t_arr))):
        raise ValueError("headings and tangents must contain finite values")

    squeeze_batch = h_arr.ndim == 2
    if squeeze_batch:
        h_bat = h_arr[None, :, :]
        t_bat = t_arr[None, :, :]
    else:
        h_bat = h_arr
        t_bat = t_arr

    bsz, n_t, _ = h_bat.shape
    out = np.empty((bsz, n_t, 4), dtype=np.float64)
    for b in range(bsz):
        for t in range(n_t):
            e0, e1, e2 = _orthonormalize_frame(h_bat[b, t], t_bat[b, t])
            q = _rotmat_to_quat_xyzw(e0, e1, e2)
            if t == 0:
                if q[3] < 0.0:
                    q = -q
            else:
                if float(np.dot(q, out[b, t - 1])) < 0.0:
                    q = -q
            out[b, t] = q

    return np.ascontiguousarray(out[0] if squeeze_batch else out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Hook C: Hybrid ODE + Discrete-Jump Midpoint Stepper & SplitMix64 Reference
# ---------------------------------------------------------------------------


def splitmix64_step(z: int) -> int:
    """Stateless SplitMix64 mixing step (unsigned 64-bit, exact match to CUDA)."""
    x = int(z) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def splitmix64_u01(key: int, channel: int, ordinal: int, salt: int = 0) -> float:
    """Counter-addressed SplitMix64 uniform float64 strictly in ``(0, 1)``."""
    tag = ((int(channel) & _MASK32) << 32) | (int(ordinal) & _MASK32)
    mixed = splitmix64_step((tag + (int(salt) & _MASK64)) & _MASK64)
    w = splitmix64_step((int(key) & _MASK64) ^ mixed)
    return (float(w >> 11) + 0.5) * (2.0**-53)


def splitmix64_exp_threshold(key: int, channel: int, ordinal: int, salt: int = 0) -> float:
    """Counter-addressed SplitMix64 strictly positive ``Exp(1)`` firing threshold."""
    return -math.log(splitmix64_u01(key, channel, ordinal, salt))


def mean_log_scalar(z: float, delta: float) -> float:
    """Exact secant logarithmic mean matching ``common.cuh::mean_log``.

    Computes ``(1 / delta) * integral_{z}^{z + delta} ln(u) du`` using the degree-5
    Taylor series for ``|delta / z| < 1e-3`` (covering ``|delta / z| < 1e-4`` with
    truncation error ``< 2.4e-20 << 2^-53``).
    """
    zf = float(z)
    df = float(delta)
    if not (math.isfinite(zf) and math.isfinite(df) and zf > 0.0 and (zf + df) > 0.0):
        raise ValueError(
            f"mean_log_scalar requires finite z > 0 and z + delta > 0, got z={z!r}, delta={delta!r}"
        )
    d = df / zf
    if abs(d) < 1.0e-3:
        return math.log(zf) + d * (
            0.5 + d * ((-1.0 / 6.0) + d * ((1.0 / 12.0) + d * (-0.05 + d * (1.0 / 30.0))))
        )
    return math.log(zf) + ((1.0 + d) * math.log1p(d) - d) / d


def secant_reservoir(z: float, delta: float) -> float:
    """Exact discrete-jump secant reservoir factor ``exp(mean_log_scalar(z, delta))``."""
    return math.exp(mean_log_scalar(z, delta))


class JumpRemainderMode(IntEnum):
    """Hybrid continuous/discrete site remainder semantics (matches ``JUMP_REMAINDER_MODE``)."""

    FROZEN = 0
    EVOLVING = 1


class ChemistryIntegratorMode(IntEnum):
    """Hybrid chemistry ODE integrator mode (matches ``JUMP_CHEMISTRY_INTEGRATOR``)."""

    MIDPOINT = 0
    RK3_SIMPSON = 1


_VALID_JUMP_REMAINDER_MODES = ("frozen", "evolving")
_VALID_CHEMISTRY_INTEGRATORS = ("midpoint", "rk3_simpson")


def _safe_log_ratio(num: float, den: float) -> float:
    """Compute ``ln(num / den)`` for positive ``num, den`` without overflow or subnormal loss."""
    ratio = num / den
    if math.isfinite(ratio) and ratio >= sys.float_info.min:
        return math.log(ratio)
    return math.log(num) - math.log(den)


@dataclass(frozen=True)
class CooperativeRingJumpSpec:
    """Declarative binding for N_SHAFTS x 4 cooperative discrete ring-binding pairs.

    Binds ``8 * n_shafts`` directed discrete jump channels appended immediately after the
    Hook C site channels (indices ``N_JUMP_CHANNELS + 8*j + m`` for shaft ``j`` and
    subchannel ``m in 0..7``). Reuses Hook D's ``ring_weight_table``, ``switch_log_table``,
    support limits, motor parameters, and raw parent reaction rates at
    ``reactions[exchange_first + 4*j + p]`` (``p = 0..3``).
    """

    free_subunit_idx: int
    local_ligand_indices: np.ndarray
    free_ligand_idx: int
    water_port_idx: int
    pi_port_idx: int
    proton_port_idx: int
    prng_channel_offset: int | None = None

    def __post_init__(self) -> None:
        for fname in (
            "free_subunit_idx",
            "free_ligand_idx",
            "water_port_idx",
            "pi_port_idx",
            "proton_port_idx",
        ):
            object.__setattr__(
                self,
                fname,
                _require_strict_int(
                    getattr(self, fname),
                    f"CooperativeRingJumpSpec.{fname}",
                    min_val=0,
                    max_val=2_147_483_647,
                ),
            )
        norm_loc = _as_strict_int_array(
            self.local_ligand_indices,
            np.int32,
            "CooperativeRingJumpSpec.local_ligand_indices",
        )
        if norm_loc.ndim != 1 or norm_loc.size == 0 or bool(np.any(norm_loc < 0)):
            raise ValueError(
                "CooperativeRingJumpSpec.local_ligand_indices must be a non-empty 1D array of "
                f"non-negative int32 indices, got shape={norm_loc.shape}"
            )
        if norm_loc is not self.local_ligand_indices:
            object.__setattr__(self, "local_ligand_indices", norm_loc)
        if self.prng_channel_offset is not None:
            object.__setattr__(
                self,
                "prng_channel_offset",
                _require_strict_int(
                    self.prng_channel_offset,
                    "CooperativeRingJumpSpec.prng_channel_offset",
                    min_val=0,
                    max_val=0xFFFFFFFF,
                ),
            )

    @classmethod
    def create(
        cls,
        *,
        free_subunit_idx: int,
        local_ligand_indices: np.ndarray | Sequence[int],
        free_ligand_idx: int,
        water_port_idx: int,
        pi_port_idx: int,
        proton_port_idx: int,
        prng_channel_offset: int | None = None,
    ) -> CooperativeRingJumpSpec:
        """Factory normalizing fields with strict non-bool/non-float integer validation."""
        return cls(
            free_subunit_idx=_require_strict_int(
                free_subunit_idx,
                "CooperativeRingJumpSpec.free_subunit_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            local_ligand_indices=_as_strict_int_array(
                local_ligand_indices,
                np.int32,
                "CooperativeRingJumpSpec.local_ligand_indices",
            ),
            free_ligand_idx=_require_strict_int(
                free_ligand_idx,
                "CooperativeRingJumpSpec.free_ligand_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            water_port_idx=_require_strict_int(
                water_port_idx,
                "CooperativeRingJumpSpec.water_port_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            pi_port_idx=_require_strict_int(
                pi_port_idx,
                "CooperativeRingJumpSpec.pi_port_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            proton_port_idx=_require_strict_int(
                proton_port_idx,
                "CooperativeRingJumpSpec.proton_port_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            prng_channel_offset=(
                None
                if prng_channel_offset is None
                else _require_strict_int(
                    prng_channel_offset,
                    "CooperativeRingJumpSpec.prng_channel_offset",
                    min_val=0,
                    max_val=0xFFFFFFFF,
                )
            ),
        )

    @property
    def n_shafts(self) -> int:
        return (
            int(self.local_ligand_indices.shape[0])
            if self.local_ligand_indices.ndim == 1
            else 0
        )

    @property
    def n_channels(self) -> int:
        return 8 * self.n_shafts

    def resolved_prng_channel_offset(
        self,
        jump_prng_channel_offset: int,
        n_jump_channels: int,
    ) -> int:
        """Return effective SplitMix64 channel offset for ring-binding jump channels."""
        if self.prng_channel_offset is not None:
            return int(self.prng_channel_offset)
        return int(jump_prng_channel_offset) + int(n_jump_channels)

    def rodata_bytes(self) -> int:
        """Read-only ``.rodata`` (``__ldg``) footprint: 74 B/shaft (370 B for 5 shafts)."""
        ns = self.n_shafts
        # c_ring_local_lig_idx (int16[ns]) + c_ring_kfwd (f64[4*ns])
        # + c_ring_krev (f64[4*ns]) + c_ring_rxn_id (int16[4*ns])
        return (2 + 32 + 32 + 8) * ns

    def verify(
        self,
        *,
        n_shafts: int,
        n_internal: int,
        n_species_total: int,
        n_reactions: int,
        ring_first: int,
        exchange_first: int,
        exchange_stride: int,
        max_ring_sites: int,
        molecule_quantum_uM: float,
        unit_to_uM: float,
        jump_species_indices: np.ndarray,
        jump_prng_channel_offset: int,
        n_jump_channels: int,
        reactions: Sequence[Any] | None = None,
        signal0: np.ndarray | None = None,
        signal_mu: np.ndarray | None = None,
        thinned_channel_mask: np.ndarray | None = None,
    ) -> tuple[str, ...]:
        """Statically validate cooperative ring-binding jump channels and thermodynamics."""
        errors: list[str] = []
        ns_ok = _is_strict_int(n_shafts) and int(n_shafts) >= 1
        ns = int(n_shafts) if ns_ok else 0
        if not ns_ok:
            errors.append(
                f"CooperativeRingJumpSpec requires n_shafts >= 1, got {n_shafts!r}"
            )
        ni_ok = _is_strict_int(n_internal) and int(n_internal) >= 1
        ni = int(n_internal) if ni_ok else 0
        ntot_ok = _is_strict_int(n_species_total) and int(n_species_total) >= ni
        ntot = int(n_species_total) if ntot_ok else 0
        nr_ok = _is_strict_int(n_reactions) and int(n_reactions) >= 0
        nr = int(n_reactions) if nr_ok else 0
        ms_ok = _is_strict_int(max_ring_sites) and int(max_ring_sites) >= 0
        cap = int(max_ring_sites) if ms_ok else 0
        if not ms_ok:
            errors.append(
                f"CooperativeRingJumpSpec requires max_ring_sites >= 0, got {max_ring_sites!r}"
            )

        loc_ok = (
            isinstance(self.local_ligand_indices, np.ndarray)
            and self.local_ligand_indices.ndim == 1
            and self.local_ligand_indices.dtype == np.int32
            and ns_ok
            and self.local_ligand_indices.shape == (ns,)
        )
        if not loc_ok:
            errors.append(
                f"CooperativeRingJumpSpec.local_ligand_indices must be 1D int32 of length "
                f"{ns}, got dtype={getattr(self.local_ligand_indices, 'dtype', None)}, "
                f"shape={getattr(self.local_ligand_indices, 'shape', None)}"
            )

        ring_ok = (
            ns_ok
            and ni_ok
            and _is_strict_int(ring_first)
            and int(ring_first) >= 0
            and int(ring_first) + 3 * ns <= ni
        )
        if not ring_ok:
            errors.append(
                f"CooperativeRingJumpSpec requires ring_first >= 0 and "
                f"ring_first + 3*n_shafts <= n_internal, got ring_first={ring_first!r}, "
                f"n_shafts={n_shafts!r}, n_internal={n_internal!r}"
            )

        exch_ok = (
            ns_ok
            and nr_ok
            and _is_strict_int(exchange_first)
            and _is_strict_int(exchange_stride)
            and int(exchange_first) >= 0
            and int(exchange_stride) == 4
            and int(exchange_first) + 4 * ns <= nr
        )
        if not exch_ok:
            errors.append(
                f"CooperativeRingJumpSpec requires exchange_first >= 0, exchange_stride == 4, "
                f"and exchange_first + 4*n_shafts <= n_reactions, got "
                f"exchange_first={exchange_first!r}, exchange_stride={exchange_stride!r}, "
                f"n_shafts={n_shafts!r}, n_reactions={n_reactions!r}"
            )

        q_ok = (
            _is_real_number(molecule_quantum_uM)
            and _is_real_number(unit_to_uM)
            and math.isfinite(float(molecule_quantum_uM))
            and math.isfinite(float(unit_to_uM))
            and float(molecule_quantum_uM) > 0.0
            and float(unit_to_uM) > 0.0
        )
        if not q_ok:
            errors.append(
                f"CooperativeRingJumpSpec requires finite positive molecule_quantum_uM and "
                f"unit_to_uM, got ({molecule_quantum_uM!r}, {unit_to_uM!r})"
            )
        elif not math.isclose(
            float(molecule_quantum_uM),
            float(unit_to_uM),
            rel_tol=1.0e-12,
            abs_tol=0.0,
        ):
            errors.append(
                "CooperativeRingJumpSpec requires molecule_quantum_uM "
                f"({float(molecule_quantum_uM)!r}) == motor.unit_to_uM "
                f"({float(unit_to_uM)!r}) within rel_tol=1e-12"
            )

        ring_slots = (
            set(range(int(ring_first), int(ring_first) + 3 * ns)) if ring_ok else set()
        )
        jump_sp_set = (
            {int(s) for s in np.asarray(jump_species_indices).ravel().tolist()}
            if jump_species_indices is not None
            else set()
        )
        overlap_ring_jump = sorted(ring_slots & jump_sp_set)
        if overlap_ring_jump:
            errors.append(
                f"CooperativeRingJumpSpec ring species slots {overlap_ring_jump} must be "
                "disjoint from DiscreteJumpSpec.species_indices"
            )

        # Validate internal cofactor indices (< n_internal, <= int16 max)
        cof_ok = True
        for fname in ("free_subunit_idx", "free_ligand_idx"):
            iv = int(getattr(self, fname))
            if not (0 <= iv < ni and iv <= 32767):
                errors.append(
                    f"CooperativeRingJumpSpec.{fname}={iv} out of internal range "
                    f"[0, {min(ni, 32768)})"
                )
                cof_ok = False
            elif iv in ring_slots:
                errors.append(
                    f"CooperativeRingJumpSpec.{fname}={iv} collides with ring species block"
                )
                cof_ok = False
            elif iv in jump_sp_set:
                errors.append(
                    f"CooperativeRingJumpSpec.{fname}={iv} collides with "
                    "DiscreteJumpSpec.species_indices"
                )
                cof_ok = False

        if loc_ok:
            for j in range(ns):
                lv = int(self.local_ligand_indices[j])
                if not (0 <= lv < ni and lv <= 32767):
                    errors.append(
                        f"CooperativeRingJumpSpec.local_ligand_indices[{j}]={lv} out of "
                        f"internal range [0, {min(ni, 32768)})"
                    )
                    cof_ok = False
                elif lv in ring_slots:
                    errors.append(
                        f"CooperativeRingJumpSpec.local_ligand_indices[{j}]={lv} collides "
                        "with ring species block"
                    )
                    cof_ok = False
                elif lv in jump_sp_set:
                    errors.append(
                        f"CooperativeRingJumpSpec.local_ligand_indices[{j}]={lv} collides "
                        "with DiscreteJumpSpec.species_indices"
                    )
                    cof_ok = False

        # Validate general species/port cofactor indices (< n_species_total, <= int16 max)
        for fname in ("water_port_idx", "pi_port_idx", "proton_port_idx"):
            iv = int(getattr(self, fname))
            if not (0 <= iv < ntot and iv <= 32767):
                errors.append(
                    f"CooperativeRingJumpSpec.{fname}={iv} out of species/port range "
                    f"[0, {min(ntot, 32768)})"
                )
                cof_ok = False
            elif iv in ring_slots:
                errors.append(
                    f"CooperativeRingJumpSpec.{fname}={iv} collides with ring species block"
                )
                cof_ok = False
            elif iv in jump_sp_set:
                errors.append(
                    f"CooperativeRingJumpSpec.{fname}={iv} collides with "
                    "DiscreteJumpSpec.species_indices"
                )
                cof_ok = False

        shared_cofs = (
            int(self.free_subunit_idx),
            int(self.free_ligand_idx),
            int(self.water_port_idx),
            int(self.pi_port_idx),
            int(self.proton_port_idx),
        )
        if len(set(shared_cofs)) != len(shared_cofs):
            errors.append(
                "CooperativeRingJumpSpec cofactors (free_subunit_idx, free_ligand_idx, "
                "water_port_idx, pi_port_idx, proton_port_idx) must be pairwise distinct"
            )
            cof_ok = False

        # Validate exact stoichiometry and mass-action detailed balance on parent ring reactions
        if reactions is not None and ring_ok and exch_ok and loc_ok and cof_ok:
            sig_mu_arr: np.ndarray | None = None
            if signal_mu is not None:
                sm = np.asarray(signal_mu, dtype=np.float64)
                if sm.ndim == 1 and sm.shape[0] == ntot and np.all(np.isfinite(sm)):
                    sig_mu_arr = sm
            fs = int(self.free_subunit_idx)
            fl = int(self.free_ligand_idx)
            wat = int(self.water_port_idx)
            pi_i = int(self.pi_port_idx)
            pr_i = int(self.proton_port_idx)
            r0 = int(ring_first)
            ex0 = int(exchange_first)
            for j in range(ns):
                e_sp = r0 + 3 * j + 0
                u_sp = r0 + 3 * j + 1
                b_sp = r0 + 3 * j + 2
                loc_j = int(self.local_ligand_indices[j])
                expected_pairs = (
                    (sorted((e_sp, fs)), [u_sp]),
                    (sorted((u_sp, loc_j)), [b_sp]),
                    (sorted((b_sp, wat)), sorted((u_sp, fl, pi_i, pr_i))),
                    (sorted((b_sp, wat)), sorted((e_sp, fs, fl, pi_i, pr_i))),
                )
                for p_idx, (exp_r, exp_p) in enumerate(expected_pairs):
                    rid = ex0 + 4 * j + p_idx
                    rxn = reactions[rid]
                    got_r = sorted(int(s) for s in rxn.reactants)
                    got_p = sorted(int(s) for s in rxn.products)
                    if got_r != exp_r or got_p != exp_p:
                        errors.append(
                            f"CooperativeRingJumpSpec shaft {j} pair {p_idx} reaction[{rid}] "
                            f"({getattr(rxn, 'name', rid)!r}) stoichiometry mismatch: "
                            f"expected ({exp_r} -> {exp_p}), got ({got_r} -> {got_p})"
                        )
                        continue
                    kf = float(rxn.k_fwd)
                    kr = float(rxn.k_rev)
                    if not (math.isfinite(kf) and kf > 0.0 and math.isfinite(kr) and kr > 0.0):
                        errors.append(
                            f"CooperativeRingJumpSpec shaft {j} pair {p_idx} reaction[{rid}] "
                            f"requires finite positive k_fwd/k_rev, got ({kf!r}, {kr!r})"
                        )
                        continue
                    if sig_mu_arr is not None:
                        mu_lhs = sum(float(sig_mu_arr[s]) for s in got_r)
                        mu_rhs = sum(float(sig_mu_arr[s]) for s in got_p)
                        db_err = abs(math.log(kf / kr) - (mu_lhs - mu_rhs))
                        if not (math.isfinite(db_err) and db_err < 1.0e-10):
                            errors.append(
                                f"CooperativeRingJumpSpec shaft {j} pair {p_idx} reaction[{rid}] "
                                f"violates mass-action detailed balance: "
                                f"|ln(kf/kr)-dmu|={db_err:.3e}"
                            )

        # Validate initial ring quantization signal0[ring_slot] == z * q and a + b + k == CAP
        if signal0 is not None and ring_ok and q_ok and ms_ok:
            s0 = np.asarray(signal0, dtype=np.float64)
            if s0.ndim == 1 and s0.shape[0] == ni:
                q = float(molecule_quantum_uM)
                q_tol = 1.0e-12 * max(1.0, float(cap) * q)
                r0 = int(ring_first)
                for j in range(ns):
                    counts: list[int] = []
                    slot_ok = True
                    for off in range(3):
                        sp = r0 + 3 * j + off
                        xv = float(s0[sp])
                        if not (math.isfinite(xv) and xv >= 0.0):
                            errors.append(
                                f"CooperativeRingJumpSpec signal0[{sp}]={xv!r} must be finite >= 0"
                            )
                            slot_ok = False
                            break
                        zv = int(round(xv / q))
                        if zv < 0 or abs(xv - float(zv) * q) > q_tol:
                            errors.append(
                                f"CooperativeRingJumpSpec signal0[{sp}]={xv!r} uM is not an "
                                f"exact integer multiple of quantum={q!r} uM "
                                f"(|err|={abs(xv - float(zv) * q):.3e} > {q_tol:.3e})"
                            )
                            slot_ok = False
                            break
                        counts.append(zv)
                    if slot_ok and sum(counts) != cap:
                        errors.append(
                            f"CooperativeRingJumpSpec shaft {j} initial ring counts "
                            f"(a,b,k)={tuple(counts)} sum to {sum(counts)} != max_ring_sites={cap}"
                        )

        # Validate optional thinned_channel_mask matches canonical [0,0,1,0,0,1,0,1] * n_shafts
        if thinned_channel_mask is not None and ns_ok:
            tm = np.asarray(thinned_channel_mask)
            exp_mask = np.tile(np.array([0, 0, 1, 0, 0, 1, 0, 1], dtype=np.uint8), ns)
            if tm.ndim != 1 or tm.dtype != np.uint8 or not np.array_equal(tm, exp_mask):
                errors.append(
                    "CooperativeRingJumpSpec requires SwitchRingSpec.thinned_channel_mask to be "
                    "None or equal to [0, 0, 1, 0, 0, 1, 0, 1] * n_shafts"
                )

        # Validate SplitMix64 PRNG channel range separation (2 channels per ring channel)
        if (
            ns_ok
            and _is_strict_int(jump_prng_channel_offset)
            and _is_strict_int(n_jump_channels)
            and int(jump_prng_channel_offset) >= 0
            and int(n_jump_channels) >= 0
        ):
            j_end = int(jump_prng_channel_offset) + int(n_jump_channels)
            r_off = self.resolved_prng_channel_offset(
                int(jump_prng_channel_offset), int(n_jump_channels)
            )
            if r_off < j_end:
                errors.append(
                    f"CooperativeRingJumpSpec.prng_channel_offset={r_off} must be >= "
                    f"Hook C jump channel upper bound {j_end}"
                )
            elif r_off + 2 * (8 * ns) > 0x100000000:
                errors.append(
                    "CooperativeRingJumpSpec prng_channel_offset + 2*N_RING_JUMP_CHANNELS "
                    "exceeds uint32 range"
                )

        return tuple(errors)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "free_subunit_idx": int(self.free_subunit_idx),
            "local_ligand_indices": self.local_ligand_indices.tolist(),
            "free_ligand_idx": int(self.free_ligand_idx),
            "water_port_idx": int(self.water_port_idx),
            "pi_port_idx": int(self.pi_port_idx),
            "proton_port_idx": int(self.proton_port_idx),
        }
        if self.prng_channel_offset is not None:
            out["prng_channel_offset"] = int(self.prng_channel_offset)
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CooperativeRingJumpSpec:
        """Deserialize a ``CooperativeRingJumpSpec`` from a dictionary produced by ``to_dict``."""
        if not isinstance(payload, Mapping):
            raise ValueError("CooperativeRingJumpSpec payload must be a mapping")
        raw_off = payload.get("prng_channel_offset", None)
        return cls.create(
            free_subunit_idx=_require_strict_int(
                payload["free_subunit_idx"],
                "CooperativeRingJumpSpec.free_subunit_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            local_ligand_indices=payload["local_ligand_indices"],
            free_ligand_idx=_require_strict_int(
                payload["free_ligand_idx"],
                "CooperativeRingJumpSpec.free_ligand_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            water_port_idx=_require_strict_int(
                payload["water_port_idx"],
                "CooperativeRingJumpSpec.water_port_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            pi_port_idx=_require_strict_int(
                payload["pi_port_idx"],
                "CooperativeRingJumpSpec.pi_port_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            proton_port_idx=_require_strict_int(
                payload["proton_port_idx"],
                "CooperativeRingJumpSpec.proton_port_idx",
                min_val=0,
                max_val=2_147_483_647,
            ),
            prng_channel_offset=(
                None
                if raw_off is None
                else _require_strict_int(
                    raw_off,
                    "CooperativeRingJumpSpec.prng_channel_offset",
                    min_val=0,
                    max_val=0xFFFFFFFF,
                )
            ),
        )


@dataclass(frozen=True)
class DiscreteJumpSpec:
    """Hybrid continuous-ODE + discrete integer-molecule Poisson jump specification."""

    molecule_quantum_uM: float            # 1 molecule in uM (= 1000.0 / capacitor.ions)
    # Discrete species block
    species_indices: np.ndarray           # int32 [n_jump_species]
    initial_copies: np.ndarray            # int32 [n_jump_species] >= 0
    # Directed elementary jump channels
    src_species: np.ndarray               # int32 [n_jump_channels] index in 0..n_jump_species-1
    dst_species: np.ndarray               # int32 [n_jump_channels] index in 0..n_jump_species-1
    cofactor_in: np.ndarray               # int32 [n_jump_channels] species/port index (< NV) or -1
    cofactor_out: np.ndarray              # int32 [n_jump_channels] species/port index (< NV) or -1
    parent_rxn_id: np.ndarray             # int32 [n_jump_channels] in [0, n_reactions)
    parent_rxn_sign: np.ndarray           # int8  [n_jump_channels] +1 (fwd) or -1 (rev)
    team_class: np.ndarray                # int32 [n_jump_channels] in [0, n_classes)
    direction: np.ndarray                 # int8  [n_jump_channels] 0=write, 1=erase
    is_reverse: np.ndarray                # int8  [n_jump_channels] 0=fwd, 1=rev
    rate_const: np.ndarray                # float64 [n_jump_channels] pre-folded site_access * k
    # Midpoint coupled-activity grouping
    n_activity_groups: int
    channel_group: np.ndarray             # int32 [n_jump_channels] in [0, n_activity_groups)
    group_team_class: np.ndarray          # int32 [n_activity_groups]
    group_shift_delta: np.ndarray         # float64 [n_activity_groups, n_classes]
    # PRNG & numerical refinement controls
    prng_channel_offset: int = 0
    prng_seed_salt: int = 0
    max_midpoint_iters: int = 8
    midpoint_tol_s: float = 1.0e-14
    hazard_overshoot_tol: float = 1.0e-12
    replaces_continuous_site_pairs: bool = True
    remainder_mode: str = "frozen"
    chemistry_integrator: str = "midpoint"
    omitted_site_pair_rxn_ids: tuple[int, ...] = ()
    ring_binding_jumps: CooperativeRingJumpSpec | None = None

    def __post_init__(self) -> None:
        if self.ring_binding_jumps is not None and not isinstance(
            self.ring_binding_jumps, CooperativeRingJumpSpec
        ):
            raise ValueError(
                "DiscreteJumpSpec.ring_binding_jumps must be a CooperativeRingJumpSpec or None, "
                f"got {type(self.ring_binding_jumps).__name__}"
            )
        if not isinstance(self.replaces_continuous_site_pairs, bool):
            raise ValueError(
                "DiscreteJumpSpec.replaces_continuous_site_pairs must be a bool, "
                f"got {self.replaces_continuous_site_pairs!r}"
            )
        if isinstance(self.omitted_site_pair_rxn_ids, (str, bytes)) or not isinstance(
            self.omitted_site_pair_rxn_ids, Sequence
        ):
            raise ValueError(
                "DiscreteJumpSpec.omitted_site_pair_rxn_ids must be a sequence of integers, "
                f"got {self.omitted_site_pair_rxn_ids!r}"
            )
        omitted_vals = tuple(
            _require_strict_int(
                oid,
                f"DiscreteJumpSpec.omitted_site_pair_rxn_ids[{idx_o}]",
                min_val=-2_147_483_648,
                max_val=2_147_483_647,
            )
            for idx_o, oid in enumerate(self.omitted_site_pair_rxn_ids)
        )
        if not isinstance(self.omitted_site_pair_rxn_ids, tuple) or any(
            type(raw_o) is not int for raw_o in self.omitted_site_pair_rxn_ids
        ):
            object.__setattr__(self, "omitted_site_pair_rxn_ids", omitted_vals)

        object.__setattr__(
            self,
            "molecule_quantum_uM",
            _require_real_float(self.molecule_quantum_uM, "DiscreteJumpSpec.molecule_quantum_uM"),
        )
        object.__setattr__(
            self,
            "midpoint_tol_s",
            _require_real_float(self.midpoint_tol_s, "DiscreteJumpSpec.midpoint_tol_s"),
        )
        object.__setattr__(
            self,
            "hazard_overshoot_tol",
            _require_real_float(
                self.hazard_overshoot_tol, "DiscreteJumpSpec.hazard_overshoot_tol"
            ),
        )
        for s_fname in (
            "n_activity_groups",
            "prng_channel_offset",
            "prng_seed_salt",
            "max_midpoint_iters",
        ):
            object.__setattr__(
                self,
                s_fname,
                _require_strict_int(getattr(self, s_fname), f"DiscreteJumpSpec.{s_fname}"),
            )

        i32_fields = (
            "species_indices",
            "initial_copies",
            "src_species",
            "dst_species",
            "cofactor_in",
            "cofactor_out",
            "parent_rxn_id",
            "team_class",
            "channel_group",
            "group_team_class",
        )
        i8_fields = ("parent_rxn_sign", "direction", "is_reverse")
        f64_fields = ("rate_const", "group_shift_delta")
        for fname in i32_fields:
            val = getattr(self, fname)
            norm = _as_strict_int_array(val, np.int32, f"DiscreteJumpSpec.{fname}")
            if norm is not val:
                object.__setattr__(self, fname, norm)
        for fname in i8_fields:
            val = getattr(self, fname)
            norm = _as_strict_int_array(val, np.int8, f"DiscreteJumpSpec.{fname}")
            if norm is not val:
                object.__setattr__(self, fname, norm)
        for fname in f64_fields:
            val = getattr(self, fname)
            norm = _as_strict_float_array(val, f"DiscreteJumpSpec.{fname}")
            if norm is not val:
                object.__setattr__(self, fname, norm)

    @classmethod
    def create(
        cls,
        *,
        molecule_quantum_uM: float,
        species_indices: np.ndarray | Sequence[int],
        initial_copies: np.ndarray | Sequence[int],
        src_species: np.ndarray | Sequence[int],
        dst_species: np.ndarray | Sequence[int],
        cofactor_in: np.ndarray | Sequence[int],
        cofactor_out: np.ndarray | Sequence[int],
        parent_rxn_id: np.ndarray | Sequence[int],
        parent_rxn_sign: np.ndarray | Sequence[int],
        team_class: np.ndarray | Sequence[int],
        direction: np.ndarray | Sequence[int],
        is_reverse: np.ndarray | Sequence[int],
        rate_const: np.ndarray | Sequence[float],
        n_activity_groups: int,
        channel_group: np.ndarray | Sequence[int],
        group_team_class: np.ndarray | Sequence[int],
        group_shift_delta: np.ndarray | Sequence[Sequence[float]],
        prng_channel_offset: int = 0,
        prng_seed_salt: int = 0,
        max_midpoint_iters: int = 8,
        midpoint_tol_s: float = 1.0e-14,
        hazard_overshoot_tol: float = 1.0e-12,
        replaces_continuous_site_pairs: bool | None = None,
        remainder_mode: str | JumpRemainderMode = "frozen",
        chemistry_integrator: str | ChemistryIntegratorMode = "midpoint",
        omitted_site_pair_rxn_ids: Sequence[int] = (),
        ring_binding_jumps: CooperativeRingJumpSpec | None = None,
    ) -> DiscreteJumpSpec:
        """Factory normalizing all arrays to contiguous canonical dtypes without silent coercion."""
        if isinstance(remainder_mode, JumpRemainderMode):
            rem_mode_val: Any = (
                "evolving" if remainder_mode == JumpRemainderMode.EVOLVING else "frozen"
            )
        else:
            rem_mode_val = remainder_mode
        if isinstance(chemistry_integrator, ChemistryIntegratorMode):
            chem_int_val: Any = (
                "rk3_simpson"
                if chemistry_integrator == ChemistryIntegratorMode.RK3_SIMPSON
                else "midpoint"
            )
        else:
            chem_int_val = chemistry_integrator
        if replaces_continuous_site_pairs is None:
            replaces_flag = rem_mode_val != "evolving"
        else:
            if not isinstance(replaces_continuous_site_pairs, (bool, np.bool_)):
                raise ValueError(
                    "DiscreteJumpSpec.replaces_continuous_site_pairs must be a bool or None, "
                    f"got {replaces_continuous_site_pairs!r}"
                )
            replaces_flag = bool(replaces_continuous_site_pairs)
        if isinstance(omitted_site_pair_rxn_ids, (str, bytes)) or not isinstance(
            omitted_site_pair_rxn_ids, Sequence
        ):
            raise ValueError(
                "omitted_site_pair_rxn_ids must be a sequence of integers, "
                f"got {omitted_site_pair_rxn_ids!r}"
            )
        omitted_norm: list[int] = []
        for idx_o, oid in enumerate(omitted_site_pair_rxn_ids):
            omitted_norm.append(
                _require_strict_int(
                    oid,
                    f"omitted_site_pair_rxn_ids[{idx_o}]",
                    min_val=-2_147_483_648,
                    max_val=2_147_483_647,
                )
            )
        return cls(
            molecule_quantum_uM=_require_real_float(
                molecule_quantum_uM, "DiscreteJumpSpec.molecule_quantum_uM"
            ),
            species_indices=_as_strict_int_array(
                species_indices, np.int32, "DiscreteJumpSpec.species_indices"
            ),
            initial_copies=_as_strict_int_array(
                initial_copies, np.int32, "DiscreteJumpSpec.initial_copies"
            ),
            src_species=_as_strict_int_array(
                src_species, np.int32, "DiscreteJumpSpec.src_species"
            ),
            dst_species=_as_strict_int_array(
                dst_species, np.int32, "DiscreteJumpSpec.dst_species"
            ),
            cofactor_in=_as_strict_int_array(
                cofactor_in, np.int32, "DiscreteJumpSpec.cofactor_in"
            ),
            cofactor_out=_as_strict_int_array(
                cofactor_out, np.int32, "DiscreteJumpSpec.cofactor_out"
            ),
            parent_rxn_id=_as_strict_int_array(
                parent_rxn_id, np.int32, "DiscreteJumpSpec.parent_rxn_id"
            ),
            parent_rxn_sign=_as_strict_int_array(
                parent_rxn_sign, np.int8, "DiscreteJumpSpec.parent_rxn_sign"
            ),
            team_class=_as_strict_int_array(
                team_class, np.int32, "DiscreteJumpSpec.team_class"
            ),
            direction=_as_strict_int_array(direction, np.int8, "DiscreteJumpSpec.direction"),
            is_reverse=_as_strict_int_array(is_reverse, np.int8, "DiscreteJumpSpec.is_reverse"),
            rate_const=_as_strict_float_array(rate_const, "DiscreteJumpSpec.rate_const"),
            n_activity_groups=_require_strict_int(
                n_activity_groups, "DiscreteJumpSpec.n_activity_groups"
            ),
            channel_group=_as_strict_int_array(
                channel_group, np.int32, "DiscreteJumpSpec.channel_group"
            ),
            group_team_class=_as_strict_int_array(
                group_team_class, np.int32, "DiscreteJumpSpec.group_team_class"
            ),
            group_shift_delta=_as_strict_float_array(
                group_shift_delta, "DiscreteJumpSpec.group_shift_delta"
            ),
            prng_channel_offset=_require_strict_int(
                prng_channel_offset, "DiscreteJumpSpec.prng_channel_offset"
            ),
            prng_seed_salt=_require_strict_int(
                prng_seed_salt, "DiscreteJumpSpec.prng_seed_salt"
            ),
            max_midpoint_iters=_require_strict_int(
                max_midpoint_iters, "DiscreteJumpSpec.max_midpoint_iters"
            ),
            midpoint_tol_s=_require_real_float(
                midpoint_tol_s, "DiscreteJumpSpec.midpoint_tol_s"
            ),
            hazard_overshoot_tol=_require_real_float(
                hazard_overshoot_tol, "DiscreteJumpSpec.hazard_overshoot_tol"
            ),
            replaces_continuous_site_pairs=replaces_flag,
            remainder_mode=rem_mode_val,
            chemistry_integrator=chem_int_val,
            omitted_site_pair_rxn_ids=tuple(sorted(set(omitted_norm))),
            ring_binding_jumps=ring_binding_jumps,
        )

    @property
    def n_jump_species(self) -> int:
        return int(self.species_indices.shape[0]) if self.species_indices.ndim == 1 else 0

    @property
    def n_jump_channels(self) -> int:
        return int(self.src_species.shape[0]) if self.src_species.ndim == 1 else 0

    @property
    def n_ring_jump_channels(self) -> int:
        return 0 if self.ring_binding_jumps is None else int(self.ring_binding_jumps.n_channels)

    @property
    def total_jump_channels(self) -> int:
        return self.n_jump_channels + self.n_ring_jump_channels

    def connected_components(self) -> tuple[tuple[int, ...], ...]:
        """Undirected connected components of discrete species ``0..n_jump_species-1``."""
        n_sp = int(self.n_jump_species)
        if n_sp <= 0:
            return ()
        adj: list[list[int]] = [[] for _ in range(n_sp)]
        n_ch = int(self.n_jump_channels)
        for e in range(n_ch):
            u = int(self.src_species[e])
            v = int(self.dst_species[e])
            if not (0 <= u < n_sp and 0 <= v < n_sp):
                raise ValueError(
                    f"DiscreteJumpSpec channel {e} endpoint ({u}, {v}) out of [0, {n_sp})"
                )
            if u != v:
                adj[u].append(v)
                adj[v].append(u)
        visited = [False] * n_sp
        comps: list[tuple[int, ...]] = []
        for start in range(n_sp):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp: list[int] = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            comp.sort()
            comps.append(tuple(comp))
        return tuple(comps)

    @property
    def remainder_mode_enum(self) -> JumpRemainderMode:
        return (
            JumpRemainderMode.EVOLVING
            if self.remainder_mode == "evolving"
            else JumpRemainderMode.FROZEN
        )

    @property
    def chemistry_integrator_enum(self) -> ChemistryIntegratorMode:
        return (
            ChemistryIntegratorMode.RK3_SIMPSON
            if self.chemistry_integrator == "rk3_simpson"
            else ChemistryIntegratorMode.MIDPOINT
        )

    def rodata_bytes(self) -> int:
        """Read-only ``__device__ const`` (``.rodata`` / L2 ``__ldg``) bytes for per-channel tables.

        Covers 6 ``int16_t`` index arrays (12 B/ch), 4 ``int8_t`` tag arrays (4 B/ch),
        and ``double rate_const`` (8 B/ch) = 24 B/site-channel, plus optional cooperative
        ring-binding tables (74 B/shaft when enabled).
        """
        base = 24 * self.n_jump_channels
        if self.ring_binding_jumps is not None:
            base += self.ring_binding_jumps.rodata_bytes()
        return base

    def constant_bytes(self, *, n_internal: int = 0) -> int:
        """Compact device ``__constant__`` byte footprint for Hook C species/group tables.

        Per-channel arrays live in ``__device__ const`` (see ``rodata_bytes()``) so
        ``__constant__`` only carries ``c_jump_sp_idx`` (``int16_t``),
        ``c_jump_init_copies`` (``int32_t``), ``c_jump_grp_cls`` (``int8_t``),
        ``c_jump_grp_shift`` (``double``), and optionally ``c_sp_to_jump_slot[n_internal]``
        (``int16_t``).
        """
        n_sp = self.n_jump_species
        n_grp = max(0, int(self.n_activity_groups)) if _is_strict_int(self.n_activity_groups) else 0
        n_cls = int(self.group_shift_delta.shape[1]) if self.group_shift_delta.ndim == 2 else 0
        # Species: int16 sp_idx (2 B) + int32 initial_copies (4 B)
        sp_bytes = 6 * n_sp
        # Groups: int8 group_team_class (1 B) + n_classes x double (8 * n_cls B)
        grp_bytes = n_grp * (1 + 8 * n_cls)
        slot_bytes = 2 * max(0, int(n_internal)) if _is_strict_int(n_internal) else 0
        return sp_bytes + grp_bytes + slot_bytes

    def verify(
        self,
        n_internal: int,
        n_species_total: int,
        n_classes: int,
        n_reactions: int,
        reactions: Sequence[Any],
        signal0: np.ndarray,
        capacitor_ions: float,
        *,
        signal_mu: np.ndarray | None = None,
    ) -> tuple[str, ...]:
        """Statically validate Hook C quantum, positive remainders, stoichiometry, and bounds."""
        errors: list[str] = []

        q_ok = (
            _is_real_number(self.molecule_quantum_uM)
            and math.isfinite(float(self.molecule_quantum_uM))
            and float(self.molecule_quantum_uM) > 0.0
        )
        ions_ok = (
            _is_real_number(capacitor_ions)
            and math.isfinite(float(capacitor_ions))
            and float(capacitor_ions) > 0.0
        )
        if not q_ok:
            errors.append(
                f"molecule_quantum_uM must be finite and > 0.0, got {self.molecule_quantum_uM!r}"
            )
        if not ions_ok:
            errors.append(
                f"capacitor_ions must be finite and > 0.0, got {capacitor_ions!r}"
            )
        if q_ok and ions_ok:
            q_val = float(self.molecule_quantum_uM)
            q_exp = 1000.0 / float(capacitor_ions)
            if abs(q_val - q_exp) > 1.0e-12 * q_val:
                errors.append(
                    f"molecule_quantum_uM={q_val:.16g} disagrees with 1000.0 / capacitor.ions="
                    f"{q_exp:.16g}"
                )

        sig0 = np.asarray(signal0, dtype=np.float64)
        sig0_ok = sig0.shape == (n_internal,) and bool(np.all(np.isfinite(sig0)))
        if not sig0_ok:
            errors.append(f"signal0 must be finite with shape ({n_internal},), got {sig0.shape}")

        # Validate discrete species block
        sp_ok = True
        for fname in ("species_indices", "initial_copies"):
            arr = getattr(self, fname)
            if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.dtype != np.int32:
                errors.append(f"DiscreteJumpSpec.{fname} must be a 1D int32 ndarray")
                sp_ok = False
        n_sp = 0
        sp_set: set[int] = set()
        if sp_ok:
            n_sp = int(self.species_indices.shape[0])
            if n_sp < 1:
                errors.append("DiscreteJumpSpec requires at least 1 discrete species")
                sp_ok = False
            if self.initial_copies.shape != (n_sp,):
                errors.append(
                    f"initial_copies shape {self.initial_copies.shape} != ({n_sp},)"
                )
                sp_ok = False
        if sp_ok:
            for s in range(n_sp):
                gidx = int(self.species_indices[s])
                if not (0 <= gidx < n_internal):
                    errors.append(
                        f"species_indices[{s}]={gidx} out of range [0, {n_internal})"
                    )
                elif gidx in sp_set:
                    errors.append(f"Duplicate entry in species_indices: {gidx}")
                else:
                    sp_set.add(gidx)
                cp = int(self.initial_copies[s])
                if cp < 0:
                    errors.append(f"initial_copies[{s}]={cp} must be >= 0")
                elif q_ok and sig0_ok and 0 <= gidx < n_internal:
                    rem = float(sig0[gidx]) - cp * float(self.molecule_quantum_uM)
                    if not (math.isfinite(rem) and rem > 0.0):
                        errors.append(
                            f"Discrete species {s} (global {gidx}) has non-positive remainder "
                            f"rem={rem:.6e} (signal0={sig0[gidx]!r}, copies={cp}, "
                            f"quantum={self.molecule_quantum_uM!r})"
                        )

        # Validate activity groups
        grp_ok = _is_strict_int(self.n_activity_groups) and int(self.n_activity_groups) >= 1
        if not grp_ok:
            errors.append(
                f"n_activity_groups must be an integer >= 1, got {self.n_activity_groups!r}"
            )
        n_grp = int(self.n_activity_groups) if grp_ok else 0
        if not (
            isinstance(self.group_team_class, np.ndarray)
            and self.group_team_class.dtype == np.int32
            and self.group_team_class.shape == (n_grp,)
        ):
            errors.append(
                f"group_team_class must be int32 shape ({n_grp},), got "
                f"{getattr(self.group_team_class, 'dtype', None)}/"
                f"{getattr(self.group_team_class, 'shape', None)}"
            )
            grp_ok = False
        else:
            for g in range(n_grp):
                gc = int(self.group_team_class[g])
                if not (0 <= gc < n_classes):
                    errors.append(
                        f"group_team_class[{g}]={gc} out of range [0, {n_classes})"
                    )
        if not (
            isinstance(self.group_shift_delta, np.ndarray)
            and self.group_shift_delta.dtype == np.float64
            and self.group_shift_delta.shape == (n_grp, n_classes)
        ):
            errors.append(
                f"group_shift_delta must be float64 shape ({n_grp}, {n_classes}), got "
                f"{getattr(self.group_shift_delta, 'dtype', None)}/"
                f"{getattr(self.group_shift_delta, 'shape', None)}"
            )
        elif self.group_shift_delta.size > 0 and not np.all(np.isfinite(self.group_shift_delta)):
            errors.append("group_shift_delta contains non-finite values")

        # Validate directed channel tables
        ch_specs = (
            ("src_species", np.int32),
            ("dst_species", np.int32),
            ("cofactor_in", np.int32),
            ("cofactor_out", np.int32),
            ("parent_rxn_id", np.int32),
            ("parent_rxn_sign", np.int8),
            ("team_class", np.int32),
            ("direction", np.int8),
            ("is_reverse", np.int8),
            ("rate_const", np.float64),
            ("channel_group", np.int32),
        )
        ch_ok = True
        n_ch = (
            int(self.src_species.shape[0])
            if isinstance(self.src_species, np.ndarray) and self.src_species.ndim == 1
            else 0
        )
        if n_ch < 1:
            errors.append("DiscreteJumpSpec requires at least 1 directed jump channel")
            ch_ok = False
        for fname, exp_dt in ch_specs:
            arr = getattr(self, fname)
            if (
                not isinstance(arr, np.ndarray)
                or arr.dtype != exp_dt
                or arr.shape != (n_ch,)
            ):
                errors.append(
                    f"DiscreteJumpSpec.{fname} must have dtype {exp_dt} and shape ({n_ch},), "
                    f"got {getattr(arr, 'dtype', None)}/{getattr(arr, 'shape', None)}"
                )
                ch_ok = False

        if ch_ok and sp_ok:
            rxn_len = len(reactions)
            if rxn_len != n_reactions:
                errors.append(f"reactions length {rxn_len} != n_reactions ({n_reactions})")
            sig_mu_arr: np.ndarray | None = None
            if signal_mu is not None:
                sm = np.asarray(signal_mu, dtype=np.float64)
                if sm.shape == (n_species_total,) and bool(np.all(np.isfinite(sm))):
                    sig_mu_arr = sm
                else:
                    errors.append(
                        f"signal_mu must be finite with shape ({n_species_total},), got {sm.shape}"
                    )
            by_parent: dict[int, list[int]] = {}
            for e in range(n_ch):
                src = int(self.src_species[e])
                dst = int(self.dst_species[e])
                cin = int(self.cofactor_in[e])
                cout = int(self.cofactor_out[e])
                prid = int(self.parent_rxn_id[e])
                psgn = int(self.parent_rxn_sign[e])
                tcls = int(self.team_class[e])
                direc = int(self.direction[e])
                is_rev = int(self.is_reverse[e])
                rc = float(self.rate_const[e])
                cgrp = int(self.channel_group[e])

                src_valid = 0 <= src < n_sp
                dst_valid = 0 <= dst < n_sp
                if not src_valid:
                    errors.append(f"Channel {e}: src_species={src} out of [0, {n_sp})")
                if not dst_valid:
                    errors.append(f"Channel {e}: dst_species={dst} out of [0, {n_sp})")
                if src_valid and dst_valid and src == dst:
                    errors.append(f"Channel {e}: src_species == dst_species == {src}")

                cin_valid = -1 <= cin < n_species_total
                cout_valid = -1 <= cout < n_species_total
                if not cin_valid:
                    errors.append(
                        f"Channel {e}: cofactor_in={cin} out of [-1, {n_species_total})"
                    )
                elif cin in sp_set:
                    errors.append(
                        f"Channel {e}: cofactor_in={cin} lies inside discrete species_indices"
                    )
                if not cout_valid:
                    errors.append(
                        f"Channel {e}: cofactor_out={cout} out of [-1, {n_species_total})"
                    )
                elif cout in sp_set:
                    errors.append(
                        f"Channel {e}: cofactor_out={cout} lies inside discrete species_indices"
                    )
                if cin_valid and cout_valid and cin >= 0 and cin == cout:
                    errors.append(
                        f"Channel {e}: catalyst cofactor cofactor_in == cofactor_out == {cin} "
                        "is forbidden (omit net-zero cofactors as -1)"
                    )

                pr_valid = 0 <= prid < rxn_len and 0 <= prid < n_reactions
                if not pr_valid:
                    errors.append(
                        f"Channel {e}: parent_rxn_id={prid} out of [0, {n_reactions})"
                    )
                if psgn not in (-1, 1):
                    errors.append(f"Channel {e}: parent_rxn_sign={psgn} must be -1 or +1")
                elif pr_valid and src_valid and dst_valid and cin_valid and cout_valid:
                    by_parent.setdefault(prid, []).append(e)
                    rxn = reactions[prid]
                    src_g = int(self.species_indices[src])
                    dst_g = int(self.species_indices[dst])
                    ch_lhs = [src_g] + ([cin] if cin >= 0 else [])
                    ch_rhs = [dst_g] + ([cout] if cout >= 0 else [])
                    if psgn == 1:
                        exp_lhs = sorted(int(x) for x in rxn.reactants)
                        exp_rhs = sorted(int(x) for x in rxn.products)
                    else:
                        exp_lhs = sorted(int(x) for x in rxn.products)
                        exp_rhs = sorted(int(x) for x in rxn.reactants)
                    if sorted(ch_lhs) != exp_lhs or sorted(ch_rhs) != exp_rhs:
                        errors.append(
                            f"Channel {e}: stoichiometry {tuple(ch_lhs)} -> {tuple(ch_rhs)} "
                            f"does not match parent reaction {prid} (sign={psgn:+d}) "
                            f"{tuple(exp_lhs)} -> {tuple(exp_rhs)}"
                        )
                    if is_rev in (0, 1):
                        exp_rev = 0 if psgn == 1 else 1
                        if is_rev != exp_rev:
                            errors.append(
                                f"Channel {e}: is_reverse={is_rev} disagrees with "
                                f"parent_rxn_sign={psgn:+d} (expected {exp_rev})"
                            )
                    mod_obj = getattr(rxn, "modifier", None)
                    if mod_obj is not None:
                        mod_kind = getattr(mod_obj, "kind", None)
                        parent_dir = getattr(mod_obj, "direction", -1)
                        parent_cls = getattr(mod_obj, "team_class", -1)
                        if mod_kind == "site_write_erase":
                            if not (_is_strict_int(parent_dir) and int(parent_dir) in (0, 1)):
                                errors.append(
                                    f"Channel {e}: parent site_write_erase reaction {prid} "
                                    f"has invalid modifier.direction={parent_dir!r}"
                                )
                            elif direc in (0, 1) and direc != int(parent_dir):
                                errors.append(
                                    f"Channel {e}: direction={direc} disagrees with parent "
                                    f"reaction {prid} modifier.direction={int(parent_dir)}"
                                )
                            if not (
                                _is_strict_int(parent_cls) and 0 <= int(parent_cls) < n_classes
                            ):
                                errors.append(
                                    f"Channel {e}: parent site_write_erase reaction {prid} "
                                    f"has invalid modifier.team_class={parent_cls!r}"
                                )
                            elif 0 <= tcls < n_classes and tcls != int(parent_cls):
                                errors.append(
                                    f"Channel {e}: team_class={tcls} disagrees with parent "
                                    f"reaction {prid} modifier.team_class={int(parent_cls)}"
                                )
                        else:
                            if (
                                _is_strict_int(parent_dir)
                                and int(parent_dir) >= 0
                                and direc in (0, 1)
                                and direc != int(parent_dir)
                            ):
                                errors.append(
                                    f"Channel {e}: direction={direc} disagrees with parent "
                                    f"reaction {prid} modifier.direction={int(parent_dir)}"
                                )
                            if (
                                _is_strict_int(parent_cls)
                                and int(parent_cls) >= 0
                                and 0 <= tcls < n_classes
                                and tcls != int(parent_cls)
                            ):
                                errors.append(
                                    f"Channel {e}: team_class={tcls} disagrees with parent "
                                    f"reaction {prid} modifier.team_class={int(parent_cls)}"
                                )
                    if q_ok and math.isfinite(rc) and rc >= 0.0:
                        acc_val = float(getattr(mod_obj, "site_access", 1.0))
                        parent_k = float(rxn.k_fwd) if psgn == 1 else float(rxn.k_rev)
                        if (
                            math.isfinite(acc_val)
                            and acc_val >= 0.0
                            and math.isfinite(parent_k)
                            and parent_k >= 0.0
                        ):
                            exp_rc = acc_val * parent_k / float(self.molecule_quantum_uM)
                            if not math.isclose(rc, exp_rc, rel_tol=1.0e-10, abs_tol=1.0e-12):
                                errors.append(
                                    f"Channel {e}: rate_const={rc:.16g} disagrees with parent "
                                    f"reaction {prid} (sign={psgn:+d}) expected "
                                    f"site_access*k/quantum={exp_rc:.16g}"
                                )

                if not (0 <= tcls < n_classes):
                    errors.append(f"Channel {e}: team_class={tcls} out of [0, {n_classes})")
                if direc not in (0, 1):
                    errors.append(f"Channel {e}: direction={direc} must be 0 or 1")
                if is_rev not in (0, 1):
                    errors.append(f"Channel {e}: is_reverse={is_rev} must be 0 or 1")
                if not (math.isfinite(rc) and rc >= 0.0):
                    errors.append(f"Channel {e}: rate_const={rc!r} must be finite and >= 0.0")
                if grp_ok:
                    if not (0 <= cgrp < n_grp):
                        errors.append(
                            f"Channel {e}: channel_group={cgrp} out of [0, {n_grp})"
                        )
                    elif int(self.group_team_class[cgrp]) != tcls:
                        errors.append(
                            f"Channel {e}: channel_group[{cgrp}] team_class="
                            f"{int(self.group_team_class[cgrp])} != channel team_class={tcls}"
                        )

            # Cross-check reversible jump pairs and thermodynamic detailed-balance ratios
            for prid, ch_list in sorted(by_parent.items()):
                rxn = reactions[prid]
                kf = float(rxn.k_fwd)
                kr = float(rxn.k_rev)
                fwd_chs = [e for e in ch_list if int(self.parent_rxn_sign[e]) == 1]
                rev_chs = [e for e in ch_list if int(self.parent_rxn_sign[e]) == -1]
                if kf > 0.0 and kr > 0.0:
                    if len(fwd_chs) == 0 or len(rev_chs) == 0:
                        errors.append(
                            f"Parent reaction {prid} is reversible (k_fwd={kf:g}, k_rev={kr:g}) "
                            f"but discrete_jumps has {len(fwd_chs)} forward and {len(rev_chs)} "
                            "reverse channels"
                        )
                        continue
                    if len(fwd_chs) != len(rev_chs):
                        errors.append(
                            f"Parent reaction {prid} has unbalanced forward/reverse jump "
                            f"channel counts ({len(fwd_chs)} vs {len(rev_chs)})"
                        )
                    used_rev: set[int] = set()
                    parent_log_ratio = _safe_log_ratio(kf, kr)
                    for ef in fwd_chs:
                        sf = int(self.src_species[ef])
                        df = int(self.dst_species[ef])
                        cif = int(self.cofactor_in[ef])
                        cof = int(self.cofactor_out[ef])
                        tf = int(self.team_class[ef])
                        dirf = int(self.direction[ef])
                        partner = -1
                        for er in rev_chs:
                            if er in used_rev:
                                continue
                            if (
                                int(self.src_species[er]) == df
                                and int(self.dst_species[er]) == sf
                                and int(self.cofactor_in[er]) == cof
                                and int(self.cofactor_out[er]) == cif
                                and int(self.team_class[er]) == tf
                                and int(self.direction[er]) == dirf
                            ):
                                partner = er
                                break
                        if partner < 0:
                            errors.append(
                                f"Channel {ef} (parent rxn {prid}) lacks a matching reverse "
                                "jump partner with reversed stoichiometry and identical class/dir"
                            )
                            continue
                        used_rev.add(partner)
                        rc_f = float(self.rate_const[ef])
                        rc_r = float(self.rate_const[partner])
                        if not (rc_f > 0.0 and rc_r > 0.0):
                            errors.append(
                                f"Reversible jump pair ({ef}, {partner}) for parent reaction "
                                f"{prid} requires positive forward/reverse rates, got "
                                f"({rc_f!r}, {rc_r!r})"
                            )
                            continue
                        log_pair = _safe_log_ratio(rc_f, rc_r)
                        if abs(log_pair - parent_log_ratio) > 1.0e-10:
                            errors.append(
                                f"Reversible jump pair ({ef}, {partner}) detailed-balance ratio "
                                f"ln(rc_f/rc_r)={log_pair:.12f} disagrees with parent reaction "
                                f"{prid} ln(k_fwd/k_rev)={parent_log_ratio:.12f}"
                            )
                        if sig_mu_arr is not None:
                            src_g = int(self.species_indices[sf])
                            dst_g = int(self.species_indices[df])
                            mu_lhs = float(sig_mu_arr[src_g]) + (
                                float(sig_mu_arr[cif]) if cif >= 0 else 0.0
                            )
                            mu_rhs = float(sig_mu_arr[dst_g]) + (
                                float(sig_mu_arr[cof]) if cof >= 0 else 0.0
                            )
                            dmu_fwd = mu_lhs - mu_rhs
                            if abs(log_pair - dmu_fwd) > 1.0e-9:
                                db_err = abs(log_pair - dmu_fwd)
                                errors.append(
                                    f"Reversible jump pair ({ef}, {partner}) detailed-balance "
                                    f"ln(rc_f/rc_r)={log_pair:.12f} violates species chemical "
                                    f"potentials dmu={dmu_fwd:.12f} (|err|={db_err:.3e})"
                                )

        # PRNG & refinement controls
        if not _is_strict_int(self.prng_channel_offset) or int(self.prng_channel_offset) < 0:
            errors.append(
                "prng_channel_offset must be a non-negative integer, "
                f"got {self.prng_channel_offset!r}"
            )
        elif ch_ok and int(self.prng_channel_offset) + n_ch > 0xFFFFFFFF:
            errors.append("prng_channel_offset + n_jump_channels exceeds uint32 range")

        if not _is_strict_int(self.prng_seed_salt) or not (
            0 <= int(self.prng_seed_salt) <= _MASK64
        ):
            errors.append(
                f"prng_seed_salt must be a uint64 integer, got {self.prng_seed_salt!r}"
            )

        if not _is_strict_int(self.max_midpoint_iters) or not (
            1 <= int(self.max_midpoint_iters) <= 32
        ):
            errors.append(
                f"max_midpoint_iters must be an integer in [1, 32], got {self.max_midpoint_iters!r}"
            )
        if not (
            _is_real_number(self.midpoint_tol_s)
            and math.isfinite(float(self.midpoint_tol_s))
            and float(self.midpoint_tol_s) > 0.0
        ):
            errors.append(
                f"midpoint_tol_s must be finite and > 0.0, got {self.midpoint_tol_s!r}"
            )
        if not (
            _is_real_number(self.hazard_overshoot_tol)
            and math.isfinite(float(self.hazard_overshoot_tol))
            and float(self.hazard_overshoot_tol) >= 0.0
        ):
            errors.append(
                f"hazard_overshoot_tol must be finite and >= 0.0, got {self.hazard_overshoot_tol!r}"
            )
        if type(self.replaces_continuous_site_pairs) is not bool:
            errors.append(
                "replaces_continuous_site_pairs must be a bool, "
                f"got {type(self.replaces_continuous_site_pairs).__name__}"
            )
        if (
            type(self.remainder_mode) is not str
            or self.remainder_mode not in _VALID_JUMP_REMAINDER_MODES
        ):
            errors.append(
                f"remainder_mode must be one of {_VALID_JUMP_REMAINDER_MODES}, "
                f"got {self.remainder_mode!r}"
            )
        if (
            type(self.chemistry_integrator) is not str
            or self.chemistry_integrator not in _VALID_CHEMISTRY_INTEGRATORS
        ):
            errors.append(
                f"chemistry_integrator must be one of {_VALID_CHEMISTRY_INTEGRATORS}, "
                f"got {self.chemistry_integrator!r}"
            )
        if (
            self.remainder_mode == "evolving"
            and type(self.replaces_continuous_site_pairs) is bool
            and self.replaces_continuous_site_pairs
        ):
            errors.append(
                "remainder_mode='evolving' is incompatible with "
                "replaces_continuous_site_pairs=True; set replaces_continuous_site_pairs=False "
                "so continuous write/erase pairs integrate the evolving remainder y = x - copies*q"
            )
        if not isinstance(self.omitted_site_pair_rxn_ids, tuple):
            errors.append(
                "omitted_site_pair_rxn_ids must be a tuple of reaction IDs, "
                f"got {type(self.omitted_site_pair_rxn_ids).__name__}"
            )
        else:
            seen_om: set[int] = set()
            for idx_o, oid in enumerate(self.omitted_site_pair_rxn_ids):
                if not _is_strict_int(oid) or not (0 <= int(oid) < n_reactions):
                    errors.append(
                        f"omitted_site_pair_rxn_ids[{idx_o}]={oid!r} out of [0, {n_reactions})"
                    )
                elif int(oid) in seen_om:
                    errors.append(f"Duplicate entry in omitted_site_pair_rxn_ids: {int(oid)}")
                else:
                    seen_om.add(int(oid))

        return tuple(errors)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "molecule_quantum_uM": float(self.molecule_quantum_uM),
            "species_indices": self.species_indices.tolist(),
            "initial_copies": self.initial_copies.tolist(),
            "src_species": self.src_species.tolist(),
            "dst_species": self.dst_species.tolist(),
            "cofactor_in": self.cofactor_in.tolist(),
            "cofactor_out": self.cofactor_out.tolist(),
            "parent_rxn_id": self.parent_rxn_id.tolist(),
            "parent_rxn_sign": self.parent_rxn_sign.tolist(),
            "team_class": self.team_class.tolist(),
            "direction": self.direction.tolist(),
            "is_reverse": self.is_reverse.tolist(),
            "rate_const": self.rate_const.tolist(),
            "n_activity_groups": int(self.n_activity_groups),
            "channel_group": self.channel_group.tolist(),
            "group_team_class": self.group_team_class.tolist(),
            "group_shift_delta": self.group_shift_delta.tolist(),
            "prng_channel_offset": int(self.prng_channel_offset),
            "prng_seed_salt": int(self.prng_seed_salt),
            "max_midpoint_iters": int(self.max_midpoint_iters),
            "midpoint_tol_s": float(self.midpoint_tol_s),
            "hazard_overshoot_tol": float(self.hazard_overshoot_tol),
            "replaces_continuous_site_pairs": bool(self.replaces_continuous_site_pairs),
            "remainder_mode": str(self.remainder_mode),
            "chemistry_integrator": str(self.chemistry_integrator),
        }
        if self.omitted_site_pair_rxn_ids:
            out["omitted_site_pair_rxn_ids"] = [int(i) for i in self.omitted_site_pair_rxn_ids]
        if self.ring_binding_jumps is not None:
            out["ring_binding_jumps"] = self.ring_binding_jumps.to_dict()
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DiscreteJumpSpec:
        """Deserialize a ``DiscreteJumpSpec`` from a dictionary produced by ``to_dict``."""
        if not isinstance(payload, Mapping):
            raise ValueError("DiscreteJumpSpec payload must be a mapping")
        raw_rem_mode = payload.get("remainder_mode", "frozen")
        raw_chem_int = payload.get("chemistry_integrator", "midpoint")
        raw_replaces: bool | None
        if "replaces_continuous_site_pairs" in payload:
            raw_rep_val = payload["replaces_continuous_site_pairs"]
            if not isinstance(raw_rep_val, bool):
                raise ValueError(
                    "DiscreteJumpSpec.replaces_continuous_site_pairs must be a bool, "
                    f"got {raw_rep_val!r}"
                )
            raw_replaces = raw_rep_val
        else:
            raw_replaces = None
        raw_omitted = payload.get("omitted_site_pair_rxn_ids", ())
        raw_rbj = payload.get("ring_binding_jumps", None)
        rbj_spec = (
            None
            if raw_rbj is None
            else CooperativeRingJumpSpec.from_dict(raw_rbj)
        )
        return cls.create(
            molecule_quantum_uM=_require_real_float(
                payload["molecule_quantum_uM"], "DiscreteJumpSpec.molecule_quantum_uM"
            ),
            species_indices=payload["species_indices"],
            initial_copies=payload["initial_copies"],
            src_species=payload["src_species"],
            dst_species=payload["dst_species"],
            cofactor_in=payload["cofactor_in"],
            cofactor_out=payload["cofactor_out"],
            parent_rxn_id=payload["parent_rxn_id"],
            parent_rxn_sign=payload["parent_rxn_sign"],
            team_class=payload["team_class"],
            direction=payload["direction"],
            is_reverse=payload["is_reverse"],
            rate_const=payload["rate_const"],
            n_activity_groups=_require_strict_int(
                payload["n_activity_groups"], "DiscreteJumpSpec.n_activity_groups"
            ),
            channel_group=payload["channel_group"],
            group_team_class=payload["group_team_class"],
            group_shift_delta=payload["group_shift_delta"],
            prng_channel_offset=_require_strict_int(
                payload.get("prng_channel_offset", 0), "DiscreteJumpSpec.prng_channel_offset"
            ),
            prng_seed_salt=_require_strict_int(
                payload.get("prng_seed_salt", 0), "DiscreteJumpSpec.prng_seed_salt"
            ),
            max_midpoint_iters=_require_strict_int(
                payload.get("max_midpoint_iters", 8), "DiscreteJumpSpec.max_midpoint_iters"
            ),
            midpoint_tol_s=_require_real_float(
                payload.get("midpoint_tol_s", 1.0e-14), "DiscreteJumpSpec.midpoint_tol_s"
            ),
            hazard_overshoot_tol=_require_real_float(
                payload.get("hazard_overshoot_tol", 1.0e-12),
                "DiscreteJumpSpec.hazard_overshoot_tol",
            ),
            replaces_continuous_site_pairs=raw_replaces,
            remainder_mode=raw_rem_mode,
            chemistry_integrator=raw_chem_int,
            omitted_site_pair_rxn_ids=raw_omitted,
            ring_binding_jumps=rbj_spec,
        )


def continuous_remainder_concentrations(
    spec: DiscreteJumpSpec,
    x: np.ndarray,
    copies: np.ndarray,
    *,
    allow_zero_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return continuous remainder ``y_rem = x - copies * q`` on jump species (``x`` elsewhere).

    In ``remainder_mode == 'frozen'``, returns a contiguous copy of ``x`` unchanged.
    Fails closed with ``ValueError`` (``ERR_JUMP_STEP_FAILED``) if any entry is non-positive
    (or negative on ``allow_zero_mask`` ring slots) or non-finite.
    """
    y = np.ascontiguousarray(x, dtype=np.float64).copy()
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            "x must be a finite 1D array"
        )
    if allow_zero_mask is None:
        if not np.all(y > 0.0):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                "x must be a finite strictly positive 1D array"
            )
    else:
        mask = np.asarray(allow_zero_mask, dtype=bool)
        if mask.shape != y.shape or not np.all(np.where(mask, y >= 0.0, y > 0.0)):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                "x must be finite and positive (or >= 0 on allowed zero-ring slots)"
            )
    if spec.remainder_mode != "evolving":
        return y
    q = float(spec.molecule_quantum_uM)
    cp = np.asarray(copies, dtype=np.int64)
    if cp.shape != (spec.n_jump_species,) or np.any(cp < 0):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid copies array {cp!r}"
        )
    for s in range(spec.n_jump_species):
        sp = int(spec.species_indices[s])
        rem = float(y[sp]) - float(int(cp[s])) * q
        if not (math.isfinite(rem) and rem > 0.0):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): non-positive continuous "
                f"remainder y_rem[{sp}]={rem!r} (x={y[sp]!r}, copies={int(cp[s])}, q={q!r})"
            )
        y[sp] = rem
    return y


def separable_free_energy_pJ(
    spec: DiscreteJumpSpec,
    x: np.ndarray,
    copies: np.ndarray,
    signal_mu: np.ndarray,
    gibbs_scale: float,
) -> tuple[float, float]:
    """Compute exact separable free energy ``(G_disc_pJ, G_cont_pJ)`` in pJ.

    - In ``remainder_mode == 'evolving'``:
      ``G_disc(z) = chem_scale * q * sum_s (z_s * mu0[sp_s] + z_s * ln(q) + ln(z_s!))``
      ``G_cont(y) = chem_scale * sum_i y_i * (mu0[i] + ln(y_i) - 1)``
      where ``y_i = x_i - z_s * q`` on discrete jump species and ``x_i`` elsewhere.
    - In ``remainder_mode == 'frozen'``:
      ``G_disc = 0.0`` and ``G_cont(x) = chem_scale * sum_i x_i * (mu0[i] + ln(x_i) - 1)``.
    """
    chem_scale = 0.001 * float(gibbs_scale)
    mu_arr = np.asarray(signal_mu, dtype=np.float64)
    y = continuous_remainder_concentrations(spec, x, copies)
    n_int = int(y.shape[0])
    g_cont = 0.0
    for i in range(n_int):
        yi = float(y[i])
        g_cont += chem_scale * yi * (float(mu_arr[i]) + math.log(yi) - 1.0)
    if spec.remainder_mode != "evolving":
        return 0.0, g_cont
    q = float(spec.molecule_quantum_uM)
    ln_q = math.log(q)
    cp = np.asarray(copies, dtype=np.int64)
    g_disc = 0.0
    for s in range(spec.n_jump_species):
        sp = int(spec.species_indices[s])
        z = int(cp[s])
        g_disc += chem_scale * q * (z * float(mu_arr[sp]) + z * ln_q + math.lgamma(z + 1))
    return g_disc, g_cont


def _resolve_jump_activity_factor_params(
    *,
    apply_activity_factor: bool | None = None,
    write_k_act: float | None = None,
    erase_k_act: float | None = None,
    basal_act: float | None = None,
    signaling: Any | None = None,
) -> tuple[bool, float, float, float]:
    """Resolve Hook C activity-factor modifier settings matching ``discrete_jump.cuh``."""
    sig = getattr(signaling, "signaling", signaling) if signaling is not None else None
    if sig is not None:
        sig_apply = bool(sig.activity_factor_enabled)
        sig_wk = float(sig.write_k_act)
        sig_ek = float(sig.erase_k_act)
        sig_ba = float(sig.basal_act)
    else:
        sig_apply = False
        sig_wk = 0.0
        sig_ek = 0.0
        sig_ba = 0.0

    eff_apply = sig_apply if apply_activity_factor is None else bool(apply_activity_factor)
    if apply_activity_factor is not None and not isinstance(
        apply_activity_factor, (bool, np.bool_)
    ):
        raise ValueError(
            f"apply_activity_factor must be a bool or None, got {apply_activity_factor!r}"
        )
    eff_wk = sig_wk if write_k_act is None else float(write_k_act)
    eff_ek = sig_ek if erase_k_act is None else float(erase_k_act)
    eff_ba = sig_ba if basal_act is None else float(basal_act)
    if eff_apply:
        if not (
            math.isfinite(eff_wk)
            and math.isfinite(eff_ek)
            and math.isfinite(eff_ba)
            and eff_wk >= 0.0
            and eff_ek >= 0.0
            and 0.0 <= eff_ba <= 1.0
        ):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid activity-factor "
                f"parameters write_k_act={eff_wk!r}, erase_k_act={eff_ek!r}, basal_act={eff_ba!r}"
            )
    return eff_apply, eff_wk, eff_ek, eff_ba


def eval_jump_channel_propensity(
    spec: DiscreteJumpSpec,
    channel: int,
    x_mid: np.ndarray,
    p_mid: np.ndarray,
    copies: np.ndarray,
    group_activity: np.ndarray,
    *,
    workload_factor: np.ndarray | None = None,
    erase_enzyme_conc: float = 1.0,
    apply_activity_factor: bool | None = None,
    write_k_act: float | None = None,
    erase_k_act: float | None = None,
    basal_act: float | None = None,
    signaling: Any | None = None,
) -> float:
    """Evaluate exact half-transfer midpoint propensity for directed jump channel ``channel``.

    Matches ``kernels/discrete_jump.cuh::eval_jump_channel_propensity`` operation-for-operation:
      - Returns ``0.0`` when ``copies[src] == 0`` or when an internal continuous
        cofactor has ``0 < x_mid[cin] <= q`` (less than one discrete molecule
        available to consume), while still failing closed on non-positive or
        non-finite concentrations (``x_mid[cin] <= 0`` or ``NaN``) or negative copies.
      - Multiplies ``rate_const[e]`` by the thermodynamically neutral modifier
        (``(1 - a_g) * wf[cls, 0]`` for write ``direction == 0``;
        ``(a_g * erase_enzyme_conc) * wf[cls, 1]`` for erase ``direction == 1``),
        optionally multiplied by the normalized Michaelis activity factor
        (``(write_k_act + 1 - basal_act) / (write_k_act + 1 - a_g)`` for write;
        ``(erase_k_act + basal_act) / (erase_k_act + a_g)`` for erase) when
        ``apply_activity_factor=True`` (or ``signaling.activity_factor_enabled=True``),
        the discrete-site factor (``secant_reservoir(x_mid[src_sp], -q)`` in
        ``'frozen'`` mode; exact discrete mass-action ``copies[src] * q`` in
        ``'evolving'`` mode for exact Stirling detailed balance with ``G_disc(z)``),
        and the cofactor factor (``secant_reservoir(x_mid[cin], -q)`` for internal
        species with ``x_mid[cin] > q``, ``p_mid[cin - n_internal]`` for boundary
        port, ``1.0`` for ``-1``).
    """
    e = int(channel)
    src = int(spec.src_species[e])
    cp = int(copies[src])
    if cp < 0:
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): negative copies[{src}]={cp}"
        )
    if cp == 0:
        return 0.0

    n_internal = int(x_mid.shape[0])
    q = float(spec.molecule_quantum_uM)
    src_sp = int(spec.species_indices[src])
    x_src_val = float(x_mid[src_sp])
    if spec.remainder_mode == "evolving":
        rem_src = x_src_val - float(cp) * q
        if not (
            math.isfinite(x_src_val)
            and x_src_val > 0.0
            and math.isfinite(rem_src)
            and rem_src > 0.0
        ):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid evolving site "
                f"concentration x_mid[{src_sp}]={x_src_val!r} for copies={cp}, q={q!r}"
            )
        r_site = float(cp) * q
    else:
        r_site = secant_reservoir(x_src_val, -q)

    cin = int(spec.cofactor_in[e])
    if cin < 0:
        r_cof = 1.0
    elif cin < n_internal:
        xc_val = float(x_mid[cin])
        if not (math.isfinite(xc_val) and xc_val > 0.0):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): non-positive internal cofactor "
                f"concentration x_mid[{cin}]={xc_val!r}"
            )
        if xc_val <= q:
            return 0.0
        r_cof = secant_reservoir(xc_val, -q)
    else:
        r_cof = float(p_mid[cin - n_internal])
        if not (math.isfinite(r_cof) and r_cof > 0.0):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): non-positive boundary port "
                f"concentration p_mid[{cin - n_internal}]={r_cof!r}"
            )

    eff_apply, eff_wk, eff_ek, eff_ba = _resolve_jump_activity_factor_params(
        apply_activity_factor=apply_activity_factor,
        write_k_act=write_k_act,
        erase_k_act=erase_k_act,
        basal_act=basal_act,
        signaling=signaling,
    )

    grp = int(spec.channel_group[e])
    a_c = float(group_activity[grp])
    cls_id = int(spec.team_class[e])
    direc = int(spec.direction[e])
    wf = 1.0 if workload_factor is None else float(workload_factor[cls_id, direc])
    if direc == 0:
        mod = (1.0 - a_c) * wf
        if eff_apply:
            num_w = eff_wk + 1.0 - eff_ba
            den_w = eff_wk + 1.0 - a_c
            if not (math.isfinite(num_w) and math.isfinite(den_w) and den_w > 0.0):
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid write activity "
                    f"factor denominator {den_w!r}"
                )
            mod *= num_w / den_w
    else:
        mod = (a_c * float(erase_enzyme_conc)) * wf
        if eff_apply:
            num_e = eff_ek + eff_ba
            den_e = eff_ek + a_c
            if not (math.isfinite(num_e) and math.isfinite(den_e) and den_e > 0.0):
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid erase activity "
                    f"factor denominator {den_e!r}"
                )
            mod *= num_e / den_e

    rate = float(spec.rate_const[e]) * mod * r_site * r_cof
    if not (math.isfinite(rate) and rate >= 0.0):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid propensity {rate!r} "
            f"on channel {e}"
        )
    return rate


eval_jump_propensity_cpu = eval_jump_channel_propensity


@dataclass(frozen=True)
class DiscreteJumpStepResult:
    """Outputs and exact EFT/secant ledger increments from one hybrid chemistry stride."""

    x: np.ndarray                         # float64 [n_internal]
    copies: np.ndarray                    # int32   [n_jump_species]
    remaining: np.ndarray                 # float64 [n_jump_channels]
    fired: np.ndarray                     # uint32  [n_jump_channels]
    port_correction: np.ndarray           # float64 [n_ports] molar mM deltas (0.001 * uM)
    disc_signal_pJ: float                 # internal-species secant heat (for channel_heat_physical)
    disc_exchange_pJ: float               # external-port bath work (for channel_heat_physical)
    jump_heat_total_pJ: float             # total thermodynamic heat of all fired jumps
    min_jump_heat_pJ: float               # minimum single-jump heat (inf if 0 jumps)
    total_jumps: int
    max_sub_iters: int
    extents: np.ndarray | None
    jump_log: tuple[tuple[float, int], ...]
    jump_log_overflow: bool
    signal_mid_pJ: float = 0.0
    rem_conc: np.ndarray | None = None
    switch_heat_pJ: float = 0.0
    switch_dG_pJ: float = 0.0


@dataclass
class CooperativeRingJumpCpuContext:
    """Runtime Hook D + motor context for CPU reference cooperative ring-binding jumps."""

    switch_rings: SwitchRingSpec
    ring_states: np.ndarray          # int32 [n_shafts] (values in {0, 1})
    cw: np.ndarray                   # float64 [n_shafts] (0.0 or 1.0)
    policy: int                      # 4=REVERSIBLE_MARK_SWITCH, 5=IMPOSED_DIRECTION_TAPE, etc.
    ring_first: int
    ring_kfwd: np.ndarray            # float64 [n_shafts, 4]
    ring_krev: np.ndarray            # float64 [n_shafts, 4]
    ring_rxn_id: np.ndarray          # int32 [n_shafts, 4]
    cw_exchange_gate_enabled: bool = True
    cw_access: float = 1.0
    release_fraction: float = 0.0
    kb_t_pJ: float = _DEFAULT_KB_PJ
    thinning_tracker: ThinningTrackerCpu | None = None
    thinned_log_out: list[tuple[float, int, float]] | None = None
    max_thinned_log: int = 0
    thinned_log_overflow: bool = False


def _eval_cofactor_reservoir_cpu(
    idx: int,
    x: np.ndarray,
    p_mid: np.ndarray,
    q: float,
) -> float:
    """Unified internal-species secant reservoir / boundary-port concentration helper."""
    n_int = int(x.shape[0])
    if idx < n_int:
        xv = float(x[idx])
        if not (math.isfinite(xv) and xv > 0.0):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                f"invalid internal cofactor {idx} concentration {xv!r}"
            )
        if xv <= q:
            return 0.0
        res = secant_reservoir(xv, -q)
        if not (math.isfinite(res) and res > 0.0):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                f"invalid internal cofactor {idx} secant reservoir {res!r}"
            )
        return res
    pk = idx - n_int
    if pk < 0 or pk >= int(p_mid.shape[0]):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"port cofactor index {idx} out of bounds"
        )
    pv = float(p_mid[pk])
    if not (math.isfinite(pv) and pv > 0.0):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"invalid port cofactor {idx} concentration {pv!r}"
        )
    return pv


def ring_delta_ell_cpu(
    switch_rings: SwitchRingSpec,
    shaft: int,
    n_before: int,
    k_before: int,
    n_after: int,
    k_after: int,
    ring_state: int,
    dir_bit: int,
    *,
    use_dir_log: bool = True,
) -> float:
    """Exact offset-cancelling cooperative potential difference ``ell(after) - ell(before)``."""
    rw = switch_rings.ring_weight_table
    sl = switch_rings.switch_log_table
    sh = int(shaft)
    nb, kb = int(n_before), int(k_before)
    na, ka = int(n_after), int(k_after)
    s = int(ring_state)
    d = int(dir_bit)
    if na == nb:
        dk = float(ka - kb)
        if dk == 0.0:
            return 0.0
        return dk * float(rw[sh, nb, s, 1])
    dw0 = float(rw[sh, na, s, 0]) - float(rw[sh, nb, s, 0])
    dw1 = float(rw[sh, na, s, 1]) - float(rw[sh, nb, s, 1])
    d_ell = dw0 + (dw1 * float(kb))
    if use_dir_log:
        d_ell = d_ell + (float(sl[sh, na, s, d]) - float(sl[sh, nb, s, d]))
    if ka != kb:
        d_ell = d_ell + float(ka - kb) * float(rw[sh, na, s, 1])
    return d_ell


def _decode_ring_triplet_cpu(
    x: np.ndarray,
    ring_first: int,
    shaft: int,
    q: float,
    max_ring_sites: int,
) -> tuple[int, int, int, int]:
    """Decode exact integer ring triplet ``(a, b, k, n)`` with zero-remainder guard."""
    inv_q = 1.0 / q
    r_base = int(ring_first) + 3 * int(shaft)
    xe = float(x[r_base + 0])
    xu = float(x[r_base + 1])
    xb = float(x[r_base + 2])
    if not (math.isfinite(xe) and math.isfinite(xu) and math.isfinite(xb)):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"non-finite ring species on shaft {shaft}"
        )
    a = int(round(xe * inv_q))
    b = int(round(xu * inv_q))
    k = int(round(xb * inv_q))
    tol = 1.0e-9 * q
    if (
        a < 0
        or b < 0
        or k < 0
        or (a + b + k) != int(max_ring_sites)
        or abs(xe - float(a) * q) > tol
        or abs(xu - float(b) * q) > tol
        or abs(xb - float(k) * q) > tol
    ):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"invalid ring quantization on shaft {shaft}: x=({xe!r},{xu!r},{xb!r}), "
            f"decoded=({a},{b},{k}), max_ring_sites={max_ring_sites}, q={q!r}"
        )
    return a, b, k, int(max_ring_sites) - a


def init_ring_jump_hazards_cpu(
    spec: DiscreteJumpSpec,
    x_init: np.ndarray,
    prng_key: int,
    *,
    ring_first: int,
    max_ring_sites: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate ring integer quantization and draw initial ``Exp(1)`` ring-jump hazards."""
    rbj = spec.ring_binding_jumps
    if rbj is None:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.uint32)
    q = float(spec.molecule_quantum_uM)
    ns = rbj.n_shafts
    for j in range(ns):
        _decode_ring_triplet_cpu(x_init, ring_first, j, q, max_ring_sites)
    n_rch = rbj.n_channels
    ring_off = rbj.resolved_prng_channel_offset(spec.prng_channel_offset, spec.n_jump_channels)
    salt = int(spec.prng_seed_salt)
    key64 = int(prng_key) & _MASK64
    rem = np.empty(n_rch, dtype=np.float64)
    fir = np.zeros(n_rch, dtype=np.uint32)
    for r in range(n_rch):
        rem[r] = splitmix64_exp_threshold(key64, ring_off + 2 * r, 0, salt)
    return rem, fir


def eval_ring_jump_propensity_cpu(
    spec: DiscreteJumpSpec,
    ring_ch_idx: int,
    x: np.ndarray,
    p_mid: np.ndarray,
    ring_ctx: CooperativeRingJumpCpuContext,
) -> float:
    """Reference CPU proposal rate (``s^-1``) matching ``ring_binding_jump.cuh`` bit-for-bit."""
    rbj = spec.ring_binding_jumps
    if rbj is None:
        return 0.0
    r = int(ring_ch_idx)
    j = r >> 3
    m = r & 7
    sw = ring_ctx.switch_rings
    cap = int(sw.max_ring_sites)
    q = float(spec.molecule_quantum_uM)
    a, b, k, n = _decode_ring_triplet_cpu(x, ring_ctx.ring_first, j, q, cap)
    s = int(ring_ctx.ring_states[j])
    if s not in (0, 1):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid ring_state={s!r} on shaft {j}"
        )
    cw_j = float(ring_ctx.cw[j])
    is_cw = cw_j != 0.0
    dir_bit = 1 if is_cw else 0
    reversible = bool(sw.refresh_couple_direction_log) and int(ring_ctx.policy) in (4, 5)

    # Zero-rate lock across all 8 ring-binding channels when reversible && is_cw && n == 0
    if reversible and is_cw and n == 0:
        return 0.0

    xgate = float(ring_ctx.cw_access) if (ring_ctx.cw_exchange_gate_enabled and is_cw) else 1.0
    keep = 1.0 - cw_j * float(ring_ctx.release_fraction)
    rel_part = 1.0 - keep
    local_lim = float(sw.local_support_limit)
    rev_lim = float(sw.reverse_support_limit)

    rate = 0.0
    if m == 0:
        if a > 0:
            res_fs = _eval_cofactor_reservoir_cpu(int(rbj.free_subunit_idx), x, p_mid, q)
            if res_fs > 0.0:
                d_ell = ring_delta_ell_cpu(
                    sw, j, n, k, n + 1, k, s, dir_bit, use_dir_log=reversible
                )
                rate = (((xgate * float(ring_ctx.ring_kfwd[j, 0])) * res_fs) * float(a)) * math.exp(
                    0.5 * d_ell
                )
    elif m == 1:
        if b > 0 and (not reversible or not is_cw or n > 1):
            d_ell = ring_delta_ell_cpu(sw, j, n, k, n - 1, k, s, dir_bit, use_dir_log=reversible)
            rate = ((xgate * float(ring_ctx.ring_krev[j, 0])) * float(b)) * math.exp(0.5 * d_ell)
    elif m == 2:
        if b > 0:
            w1 = float(sw.ring_weight_table[j, n, s, 1])
            rate = ((float(ring_ctx.ring_kfwd[j, 1]) * local_lim) * float(b)) * math.exp(w1)
    elif m == 3:
        if k > 0:
            rate = float(ring_ctx.ring_krev[j, 1]) * float(k)
    elif m == 4:
        if k > 0 and keep > 0.0:
            res_w = _eval_cofactor_reservoir_cpu(int(rbj.water_port_idx), x, p_mid, q)
            rate = ((keep * float(ring_ctx.ring_kfwd[j, 2])) * float(k)) * res_w
    elif m == 5:
        if b > 0 and keep > 0.0:
            w1 = float(sw.ring_weight_table[j, n, s, 1])
            rate = (((keep * float(ring_ctx.ring_krev[j, 2])) * float(b)) * rev_lim) * math.exp(w1)
    elif m == 6:
        if k > 0 and rel_part > 0.0 and (not reversible or not is_cw or n > 1):
            res_w = _eval_cofactor_reservoir_cpu(int(rbj.water_port_idx), x, p_mid, q)
            rate = ((rel_part * float(ring_ctx.ring_kfwd[j, 3])) * float(k)) * res_w
    else:  # m == 7
        if a > 0 and rel_part > 0.0:
            res_fs = _eval_cofactor_reservoir_cpu(int(rbj.free_subunit_idx), x, p_mid, q)
            if res_fs > 0.0:
                d_ell = ring_delta_ell_cpu(
                    sw, j, n, k, n + 1, k + 1, s, dir_bit, use_dir_log=reversible
                )
                rate = (
                    (((rel_part * float(ring_ctx.ring_krev[j, 3])) * res_fs) * float(a)) * rev_lim
                ) * math.exp(d_ell)

    if not (math.isfinite(rate) and rate >= 0.0):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"invalid ring jump propensity {rate!r} on shaft {j} subchannel {m}"
        )
    return rate


def fire_ring_jump_cpu(
    spec: DiscreteJumpSpec,
    e_win: int,
    t_prop: float,
    x_cur: np.ndarray,
    p_arr: np.ndarray,
    haz: np.ndarray,
    ord_cur: np.ndarray,
    port_corr: np.ndarray,
    mu_arr: np.ndarray,
    p_ext: np.ndarray,
    chem_scale: float,
    key64: int,
    ring_ctx: CooperativeRingJumpCpuContext,
    ext_cur: np.ndarray | None,
) -> tuple[bool, float, float, float, float, float, float]:
    """Execute one cooperative ring-binding jump (with Lewis-Shedler thinning for m in {2,5,7}).

    Returns ``(accepted, j_heat_int, j_heat_ports, j_exch, q_coop, dG_coop, j_tot)``.
    Always advances ``ord_cur[e_win]`` and redraws ``haz[e_win]`` on both accepted and
    rejected thinned offers. Mutates ``x_cur``, ``port_corr``, ``ext_cur``, and
    ``ring_ctx.thinning_tracker`` only according to the thinning/firing contract.
    """
    rbj = spec.ring_binding_jumps
    assert rbj is not None
    n_site_ch = spec.n_jump_channels
    r = int(e_win) - n_site_ch
    if r < 0 or r >= rbj.n_channels:
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid ring winner {e_win}"
        )
    j = r >> 3
    m = r & 7
    sw = ring_ctx.switch_rings
    cap = int(sw.max_ring_sites)
    q = float(spec.molecule_quantum_uM)
    n_internal = int(x_cur.shape[0])
    ring_off = rbj.resolved_prng_channel_offset(spec.prng_channel_offset, n_site_ch)
    prng_salt = int(spec.prng_seed_salt)

    a, b, k, n = _decode_ring_triplet_cpu(x_cur, ring_ctx.ring_first, j, q, cap)
    s = int(ring_ctx.ring_states[j])
    if s not in (0, 1):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid ring_state={s!r} on shaft {j}"
        )
    dir_bit = 1 if float(ring_ctx.cw[j]) != 0.0 else 0
    reversible = bool(sw.refresh_couple_direction_log) and int(ring_ctx.policy) in (4, 5)

    r_base = int(ring_ctx.ring_first) + 3 * j
    e_sp = r_base + 0
    u_sp = r_base + 1
    b_sp = r_base + 2
    fs_idx = int(rbj.free_subunit_idx)
    loc_idx = int(rbj.local_ligand_indices[j])
    fl_idx = int(rbj.free_ligand_idx)
    wat_idx = int(rbj.water_port_idx)
    pi_idx = int(rbj.pi_port_idx)
    pr_idx = int(rbj.proton_port_idx)

    if m == 0:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            e_sp, u_sp, a, b, n + 1, k, 0, 1
        )
        cin_list: tuple[int, ...] = (fs_idx,)
        cout_list: tuple[int, ...] = ()
        is_thinned, is_local = False, False
    elif m == 1:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            u_sp, e_sp, b, a, n - 1, k, 0, -1
        )
        cin_list = ()
        cout_list = (fs_idx,)
        is_thinned, is_local = False, False
    elif m == 2:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            u_sp, b_sp, b, k, n, k + 1, 1, 1
        )
        cin_list = (loc_idx,)
        cout_list = ()
        is_thinned, is_local = True, True
    elif m == 3:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            b_sp, u_sp, k, b, n, k - 1, 1, -1
        )
        cin_list = ()
        cout_list = (loc_idx,)
        is_thinned, is_local = False, False
    elif m == 4:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            b_sp, u_sp, k, b, n, k - 1, 2, 1
        )
        cin_list = (wat_idx,)
        cout_list = (fl_idx, pi_idx, pr_idx)
        is_thinned, is_local = False, False
    elif m == 5:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            u_sp, b_sp, b, k, n, k + 1, 2, -1
        )
        cin_list = (fl_idx, pi_idx, pr_idx)
        cout_list = (wat_idx,)
        is_thinned, is_local = True, False
    elif m == 6:
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            b_sp, e_sp, k, a, n - 1, k - 1, 3, 1
        )
        cin_list = (wat_idx,)
        cout_list = (fs_idx, fl_idx, pi_idx, pr_idx)
        is_thinned, is_local = False, False
    else:  # m == 7
        src_sp, dst_sp, z_src, z_dst, n_aft, k_aft, pair_i, psgn = (
            e_sp, b_sp, a, k, n + 1, k + 1, 3, -1
        )
        cin_list = (fs_idx, fl_idx, pi_idx, pr_idx)
        cout_list = (wat_idx,)
        is_thinned, is_local = True, False

    if z_src <= 0:
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"attempt to fire ring channel {e_win} (shaft {j}, m={m}) with z_src={z_src}"
        )

    cur_ord = int(ord_cur[e_win])
    accepted = True
    if is_thinned:
        trk = ring_ctx.thinning_tracker
        if trk is None:
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                "ring_ctx.thinning_tracker is required for thinned ring-binding channels"
            )
        if is_local:
            actual = _eval_cofactor_reservoir_cpu(loc_idx, x_cur, p_arr, q)
            limit = float(sw.local_support_limit)
        else:
            r_fl = _eval_cofactor_reservoir_cpu(fl_idx, x_cur, p_arr, q)
            r_pi = _eval_cofactor_reservoir_cpu(pi_idx, x_cur, p_arr, q)
            r_h = _eval_cofactor_reservoir_cpu(pr_idx, x_cur, p_arr, q)
            actual = (r_fl * r_pi) * r_h
            limit = float(sw.reverse_support_limit)

        tp = float(t_prop)
        if not (
            math.isfinite(tp)
            and math.isfinite(trk.last_thinned_time)
            and tp >= trk.last_thinned_time
        ):
            raise ValueError(
                f"ERR_THINNED_TIME_NONMONOTONIC ({ERR_THINNED_TIME_NONMONOTONIC}): "
                f"t_prop={tp!r} < last_thinned_time={trk.last_thinned_time!r}"
            )
        if not (
            math.isfinite(limit)
            and limit > 0.0
            and math.isfinite(actual)
            and 0.0 <= actual <= limit
        ):
            raise ValueError(
                f"ERR_SUPPORT_BOUND_VIOLATION ({ERR_SUPPORT_BOUND_VIOLATION}): "
                f"actual={actual!r} violates limit={limit!r} on ring channel {e_win}"
            )
        ratio = actual / limit
        if not math.isfinite(ratio):
            raise ValueError(
                f"ERR_SUPPORT_BOUND_VIOLATION ({ERR_SUPPORT_BOUND_VIOLATION}): "
                f"non-finite thinning ratio on ring channel {e_win}"
            )
        if is_local:
            if ratio > trk.max_local_ratio:
                trk.max_local_ratio = ratio
        else:
            if ratio > trk.max_reverse_ratio:
                trk.max_reverse_ratio = ratio
        trk.last_thinned_time = tp
        trk.thinned_count += 1
        if ring_ctx.thinned_log_out is not None and ring_ctx.max_thinned_log > 0:
            if len(ring_ctx.thinned_log_out) < ring_ctx.max_thinned_log:
                ring_ctx.thinned_log_out.append((tp, int(e_win), ratio))
            else:
                ring_ctx.thinned_log_overflow = True

        u_acc = splitmix64_u01(key64, ring_off + 2 * r + 1, cur_ord, prng_salt)
        accepted = (u_acc * limit) < actual

    # Always advance ordinal & redraw next Exp(1) threshold (both accepted and rejected)
    next_ord = cur_ord + 1
    next_haz = splitmix64_exp_threshold(key64, ring_off + 2 * r, next_ord, prng_salt)
    ord_cur[e_win] = np.uint32(next_ord)
    haz[e_win] = next_haz

    if not accepted:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # 1. Exact discrete Stirling chemical-potential delta for ring species (zero remainder)
    j_heat_int = 0.0
    j_heat_ports = 0.0
    j_exch = 0.0
    j_heat_int += -chem_scale * (-q) * (float(mu_arr[src_sp]) + math.log(q * float(z_src)))
    j_heat_int += -chem_scale * (+q) * (float(mu_arr[dst_sp]) + math.log(q * float(z_dst + 1)))

    # 2. Multi-cofactor trial-then-commit validation (before any state mutation!)
    int_updates: list[tuple[int, float]] = []
    port_updates: list[tuple[int, float]] = []
    for c_idx in cin_list:
        if c_idx < n_internal:
            xc_old = float(x_cur[c_idx])
            xc_new = xc_old - q
            if not (math.isfinite(xc_new) and xc_new > 0.0):
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                    f"cofactor_in={c_idx} depleted below quantum on ring channel {e_win}"
                )
            j_heat_int += -chem_scale * (-q) * (
                float(mu_arr[c_idx]) + mean_log_scalar(xc_old, -q)
            )
            int_updates.append((c_idx, xc_new))
        else:
            pk = c_idx - n_internal
            ep = -chem_scale * (-q) * (float(mu_arr[c_idx]) + math.log(float(p_arr[pk])))
            j_heat_ports += ep
            if int(p_ext[pk]) != 0:
                j_exch += ep
            port_updates.append((pk, 0.001 * (-q)))
    for c_idx in cout_list:
        if c_idx < n_internal:
            xc_old = float(x_cur[c_idx])
            xc_new = xc_old + q
            if not (math.isfinite(xc_new) and xc_new > 0.0):
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                    f"cofactor_out={c_idx} invalid post-state on ring channel {e_win}"
                )
            j_heat_int += -chem_scale * (+q) * (
                float(mu_arr[c_idx]) + mean_log_scalar(xc_old, +q)
            )
            int_updates.append((c_idx, xc_new))
        else:
            pk = c_idx - n_internal
            ep = -chem_scale * (+q) * (float(mu_arr[c_idx]) + math.log(float(p_arr[pk])))
            j_heat_ports += ep
            if int(p_ext[pk]) != 0:
                j_exch += ep
            port_updates.append((pk, 0.001 * (+q)))

    # 3. Cooperative ring coupling energetics (matches boltzmann_ring_flip & conformational table)
    d_ell = ring_delta_ell_cpu(sw, j, n, k, n_aft, k_aft, s, dir_bit, use_dir_log=reversible)
    q_coop = float(ring_ctx.kb_t_pJ) * d_ell
    dG_coop = -q_coop
    j_tot = j_heat_int + j_heat_ports + q_coop
    if not (
        math.isfinite(j_heat_int)
        and math.isfinite(j_heat_ports)
        and math.isfinite(j_exch)
        and math.isfinite(q_coop)
        and math.isfinite(j_tot)
    ):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"non-finite jump heat on ring channel {e_win}"
        )

    # 4. Commit exact zero-drift integer ring concentrations + cofactors + extents
    x_cur[src_sp] = float(z_src - 1) * q
    x_cur[dst_sp] = float(z_dst + 1) * q
    for c_idx, xc_new in int_updates:
        x_cur[c_idx] = xc_new
    for pk, dp in port_updates:
        port_corr[pk] += dp
    if ext_cur is not None:
        rxn_id = int(ring_ctx.ring_rxn_id[j, pair_i])
        ext_cur[rxn_id] += float(psgn) * q

    return True, j_heat_int, j_heat_ports, j_exch, q_coop, dG_coop, j_tot


def _callable_takes_three_positional(fn: Callable[..., Any]) -> bool:
    """Return True if ``fn`` accepts 3 positional arguments ``(x, p_mid, copies)``."""
    import inspect

    sig = inspect.signature(fn)
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return pos_count >= 3


def _instant_cont_heat_work(
    x_st: np.ndarray,
    cp_st: np.ndarray,
    d_st: np.ndarray,
    p_arr: np.ndarray,
    mu_arr: np.ndarray,
    p_ext: np.ndarray,
    chem_scale: float,
    sp_to_slot: dict[int, int],
    q: float,
    evolving: bool,
    allow_zero_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute instantaneous continuous heat and external-port bath work (pJ/s)."""
    n_int = int(x_st.shape[0])
    n_p = int(p_arr.shape[0])
    heat = 0.0
    work = 0.0
    for i in range(n_int):
        di = float(d_st[i])
        if di != 0.0:
            slot = sp_to_slot.get(i, -1) if evolving else -1
            ci = float(x_st[i]) - float(int(cp_st[slot])) * q if slot >= 0 else float(x_st[i])
            if not (math.isfinite(ci) and ci > 0.0):
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                    f"non-positive continuous concentration {ci!r} for species {i}"
                )
            heat += -di * (float(mu_arr[i]) + math.log(ci)) * chem_scale
        elif allow_zero_mask is not None and bool(allow_zero_mask[i]):
            ci = float(x_st[i])
            if not (math.isfinite(ci) and ci >= 0.0):
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                    f"invalid ring concentration {ci!r} for species {i}"
                )
    for k in range(n_p):
        dk = float(d_st[n_int + k])
        if dk != 0.0:
            e_val = -dk * (float(mu_arr[n_int + k]) + math.log(float(p_arr[k]))) * chem_scale
            heat += e_val
            if int(p_ext[k]) != 0:
                work += e_val
    return heat, work


def _step_hybrid_discrete_jump_cpu_impl(
    spec: DiscreteJumpSpec,
    *,
    integrator: str,
    h_chem: float,
    x: np.ndarray,
    p_mid: np.ndarray,
    copies: np.ndarray,
    rem_conc: np.ndarray | None,
    remaining: np.ndarray,
    fired: np.ndarray,
    prng_key: int,
    signal_mu: np.ndarray,
    port_external: np.ndarray,
    gibbs_scale: float,
    eval_cont_rhs: Callable[..., np.ndarray],
    eval_group_modifiers: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray | None, float]
    ],
    extents: np.ndarray | None = None,
    eval_cont_extents: Callable[..., np.ndarray] | None = None,
    t_start: float = 0.0,
    max_jump_log: int = 0,
    apply_activity_factor: bool | None = None,
    write_k_act: float | None = None,
    erase_k_act: float | None = None,
    basal_act: float | None = None,
    signaling: Any | None = None,
    ring_ctx: CooperativeRingJumpCpuContext | None = None,
    t_sub_end: float | None = None,
) -> DiscreteJumpStepResult:
    eff_apply_af, eff_wk, eff_ek, eff_ba = _resolve_jump_activity_factor_params(
        apply_activity_factor=apply_activity_factor,
        write_k_act=write_k_act,
        erase_k_act=erase_k_act,
        basal_act=basal_act,
        signaling=signaling,
    )
    h_total = float(h_chem)
    if not (math.isfinite(h_total) and h_total > 0.0):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): h_chem must be > 0, got {h_chem!r}"
        )
    if spec.remainder_mode not in _VALID_JUMP_REMAINDER_MODES:
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"unsupported remainder_mode={spec.remainder_mode!r}"
        )
    if integrator not in _VALID_CHEMISTRY_INTEGRATORS:
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"unsupported chemistry_integrator={integrator!r}"
        )

    evolving = spec.remainder_mode == "evolving"
    use_rk3 = integrator == "rk3_simpson"

    x_cur = np.ascontiguousarray(x, dtype=np.float64).copy()
    p_arr = np.ascontiguousarray(p_mid, dtype=np.float64)
    cp_cur = np.ascontiguousarray(copies, dtype=np.int32).copy()
    haz = np.ascontiguousarray(remaining, dtype=np.float64).copy()
    ord_cur = np.ascontiguousarray(fired, dtype=np.uint32).copy()
    mu_arr = np.ascontiguousarray(signal_mu, dtype=np.float64)
    p_ext = np.ascontiguousarray(port_external, dtype=np.int32)
    ext_cur = None if extents is None else np.ascontiguousarray(extents, dtype=np.float64).copy()

    n_internal = int(x_cur.shape[0])
    n_ports = int(p_arr.shape[0])
    n_ch = spec.n_jump_channels
    has_ring_jumps = (ring_ctx is not None) and (spec.ring_binding_jumps is not None)
    if (ring_ctx is not None) != (spec.ring_binding_jumps is not None):
        if ring_ctx is not None:
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                "ring_ctx provided but spec.ring_binding_jumps is None"
            )
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            "spec.ring_binding_jumps is enabled but ring_ctx was not provided"
        )
    n_ring_ch = spec.n_ring_jump_channels if has_ring_jumps else 0
    n_tot_ch = n_ch + n_ring_ch
    if haz.shape != (n_tot_ch,) or ord_cur.shape != (n_tot_ch,):
        raise ValueError(
            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
            f"remaining/fired shapes ({haz.shape}, {ord_cur.shape}) != ({n_tot_ch},)"
        )
    allow_zero_mask: np.ndarray | None = None
    if has_ring_jumps:
        assert ring_ctx is not None and spec.ring_binding_jumps is not None
        allow_zero_mask = np.zeros(n_internal, dtype=bool)
        r0 = int(ring_ctx.ring_first)
        allow_zero_mask[r0 : r0 + 3 * spec.ring_binding_jumps.n_shafts] = True
    q = float(spec.molecule_quantum_uM)
    chem_scale = 0.001 * float(gibbs_scale)
    max_iters = int(spec.max_midpoint_iters)
    tol_s = float(spec.midpoint_tol_s)
    ov_tol = float(spec.hazard_overshoot_tol)
    prng_off = int(spec.prng_channel_offset)
    prng_salt = int(spec.prng_seed_salt)
    key64 = int(prng_key) & _MASK64

    sp_to_slot: dict[int, int] = {
        int(spec.species_indices[s]): s for s in range(spec.n_jump_species)
    }

    if evolving:
        continuous_remainder_concentrations(
            spec, x_cur, cp_cur, allow_zero_mask=allow_zero_mask
        )
        rem_c = x_cur[spec.species_indices] - cp_cur.astype(np.float64) * q
    else:
        if rem_conc is None:
            rem_c = x_cur[spec.species_indices] - cp_cur.astype(np.float64) * q
        else:
            rem_c = np.ascontiguousarray(rem_conc, dtype=np.float64)

    rhs_takes_copies = _callable_takes_three_positional(eval_cont_rhs)
    ext_takes_copies = (
        _callable_takes_three_positional(eval_cont_extents)
        if eval_cont_extents is not None
        else False
    )

    def _eval_rhs(x_st: np.ndarray) -> np.ndarray:
        raw = eval_cont_rhs(x_st, p_arr, cp_cur) if rhs_takes_copies else eval_cont_rhs(x_st, p_arr)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != (n_internal + n_ports,) or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid continuous RHS"
            )
        return arr

    def _eval_ext_rates(x_st: np.ndarray) -> np.ndarray | None:
        if ext_cur is None or eval_cont_extents is None:
            return None
        raw = (
            eval_cont_extents(x_st, p_arr, cp_cur)
            if ext_takes_copies
            else eval_cont_extents(x_st, p_arr)
        )
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != ext_cur.shape or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid continuous extent rates"
            )
        return arr

    def _check_positive_state(x_st: np.ndarray, label: str) -> None:
        if allow_zero_mask is None:
            ok_pos = bool(np.all(np.isfinite(x_st)) and np.all(x_st > 0.0))
        else:
            ok_pos = bool(
                np.all(np.isfinite(x_st))
                and np.all(np.where(allow_zero_mask, x_st >= 0.0, x_st > 0.0))
            )
        if not ok_pos:
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                f"{label} concentration became non-positive or non-finite"
            )
        if evolving:
            for s in range(spec.n_jump_species):
                sp = int(spec.species_indices[s])
                rem_v = float(x_st[sp]) - float(int(cp_cur[s])) * q
                if not (math.isfinite(rem_v) and rem_v > 0.0):
                    raise ValueError(
                        f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                        f"{label} continuous remainder became non-positive for species {sp}"
                    )

    port_corr = np.zeros(n_ports, dtype=np.float64)
    disc_signal = 0.0
    disc_exchange = 0.0
    signal_mid = 0.0
    jump_heat_tot = 0.0
    min_jump_heat = math.inf
    switch_heat_tot = 0.0
    switch_dG_tot = 0.0
    total_jumps = 0
    max_sub_iters = 0
    jump_log_list: list[tuple[float, int]] = []
    jump_log_overflow = False

    elapsed = 0.0
    rates = np.zeros(n_tot_ch, dtype=np.float64)

    while elapsed < h_total:
        rem_t = h_total - elapsed
        d_a = _eval_rhs(x_cur)
        d0_int = d_a[:n_internal]
        net_a = _eval_ext_rates(x_cur) if use_rk3 else None
        q_a, w_a = (
            _instant_cont_heat_work(
                x_cur,
                cp_cur,
                d_a,
                p_arr,
                mu_arr,
                p_ext,
                chem_scale,
                sp_to_slot,
                q,
                evolving,
                allow_zero_mask,
            )
            if use_rk3
            else (0.0, 0.0)
        )

        # Fixed-point midpoint refinement of sub-step horizon h
        h = rem_t
        e_win = -1
        hit = False
        converged = False
        for it in range(max_iters):
            max_sub_iters = max(max_sub_iters, it + 1)
            x_mid = x_cur + 0.5 * h * d0_int
            _check_positive_state(x_mid, "midpoint")
            grp_act, wf, erase_enz = eval_group_modifiers(x_mid, p_arr)
            h_best = math.inf
            e_best = -1
            for e in range(n_tot_ch):
                if e < n_ch:
                    re_val = eval_jump_channel_propensity(
                        spec,
                        e,
                        x_mid,
                        p_arr,
                        cp_cur,
                        grp_act,
                        workload_factor=wf,
                        erase_enzyme_conc=erase_enz,
                        apply_activity_factor=eff_apply_af,
                        write_k_act=eff_wk,
                        erase_k_act=eff_ek,
                        basal_act=eff_ba,
                    )
                else:
                    assert ring_ctx is not None
                    re_val = eval_ring_jump_propensity_cpu(
                        spec, e - n_ch, x_mid, p_arr, ring_ctx
                    )
                rates[e] = re_val
                if re_val > 0.0:
                    he = float(haz[e]) / re_val
                    # Strict '<' enforces smallest channel index on exact ties (matches warp_argmin)
                    if he < h_best:
                        h_best = he
                        e_best = e

            if e_best >= 0 and h_best <= rem_t:
                h_new = h_best
                e_win = e_best
                hit = True
            else:
                h_new = rem_t
                e_win = -1
                hit = False

            if abs(h_new - h) <= tol_s:
                h = h_new
                converged = True
                break
            h = h_new

        if not converged:
            raise ValueError(
                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                f"midpoint horizon refinement failed to converge in {max_iters} iterations"
            )

        # Re-evaluate converged midpoint state & jump propensities at converged h
        x_mid = x_cur + 0.5 * h * d0_int
        _check_positive_state(x_mid, "converged midpoint")
        grp_act, wf, erase_enz = eval_group_modifiers(x_mid, p_arr)
        for e in range(n_tot_ch):
            if e < n_ch:
                rates[e] = eval_jump_channel_propensity(
                    spec,
                    e,
                    x_mid,
                    p_arr,
                    cp_cur,
                    grp_act,
                    workload_factor=wf,
                    erase_enzyme_conc=erase_enz,
                    apply_activity_factor=eff_apply_af,
                    write_k_act=eff_wk,
                    erase_k_act=eff_ek,
                    basal_act=eff_ba,
                )
            else:
                assert ring_ctx is not None
                rates[e] = eval_ring_jump_propensity_cpu(
                    spec, e - n_ch, x_mid, p_arr, ring_ctx
                )

        # Advance continuous ODE over h with exact secant heat (internal species + ports)
        if h > 0.0:
            d_b = _eval_rhs(x_mid)
            net_b = _eval_ext_rates(x_mid)
            q_b, w_b = _instant_cont_heat_work(
                x_mid,
                cp_cur,
                d_b,
                p_arr,
                mu_arr,
                p_ext,
                chem_scale,
                sp_to_slot,
                q,
                evolving,
                allow_zero_mask,
            )
            if use_rk3:
                x_c = x_cur + h * (2.0 * d_b[:n_internal] - d0_int)
                _check_positive_state(x_c, "rk3 stage-C")
                d_c = _eval_rhs(x_c)
                net_c = _eval_ext_rates(x_c)
                q_c, w_c = _instant_cont_heat_work(
                    x_c,
                    cp_cur,
                    d_c,
                    p_arr,
                    mu_arr,
                    p_ext,
                    chem_scale,
                    sp_to_slot,
                    q,
                    evolving,
                    allow_zero_mask,
                )
                d_bar = (d_a + 4.0 * d_b + d_c) * (1.0 / 6.0)
                q_bar = (q_a + 4.0 * q_b + q_c) * (1.0 / 6.0)
                w_bar = (w_a + 4.0 * w_b + w_c) * (1.0 / 6.0)
                if (
                    ext_cur is not None
                    and net_a is not None
                    and net_b is not None
                    and net_c is not None
                ):
                    ext_cur += h * ((net_a + 4.0 * net_b + net_c) * (1.0 / 6.0))
            else:
                d_bar = d_b
                q_bar = q_b
                w_bar = w_b
                if ext_cur is not None and net_b is not None:
                    ext_cur += h * net_b

            for i in range(n_internal):
                di = float(d_bar[i])
                if di != 0.0:
                    dx_i = h * di
                    slot = sp_to_slot.get(i, -1) if evolving else -1
                    r0 = (
                        float(x_cur[i]) - float(int(cp_cur[slot])) * q
                        if slot >= 0
                        else float(x_cur[i])
                    )
                    disc_signal += -chem_scale * dx_i * (
                        float(mu_arr[i]) + mean_log_scalar(r0, dx_i)
                    )
                    x_cur[i] += dx_i
                    if not (math.isfinite(float(x_cur[i])) and float(x_cur[i]) > 0.0):
                        raise ValueError(
                            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                            f"continuous advance drove species {i} non-positive"
                        )
                    if slot >= 0:
                        rem_after = float(x_cur[i]) - float(int(cp_cur[slot])) * q
                        if not (math.isfinite(rem_after) and rem_after > 0.0):
                            raise ValueError(
                                f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                                f"continuous advance drove remainder of species {i} non-positive"
                            )
            for k in range(n_ports):
                dk = float(d_bar[n_internal + k])
                if dk != 0.0:
                    port_corr[k] += 0.001 * h * dk
            signal_mid += h * q_bar
            disc_exchange += h * w_bar
        elif not use_rk3:
            # Preserve exact D560 contract when h == 0: validate midpoint RHS call cleanly
            _ = _eval_rhs(x_mid)

        # Elapse hazards across all channels with overshoot guard
        for e in range(n_tot_ch):
            haz[e] -= h * float(rates[e])
            if not hit or e != e_win:
                if haz[e] < -ov_tol:
                    raise ValueError(
                        f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                        f"channel {e} hazard overshoot {haz[e]:.3e} < -{ov_tol:.3e}"
                    )
                if haz[e] < 0.0:
                    haz[e] = 0.0

        elapsed = (elapsed + h) if hit else h_total

        # Fire winning discrete jump channel
        if hit:
            if e_win < 0 or e_win >= n_tot_ch:
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): invalid winner {e_win}"
                )
            if e_win >= n_ch:
                assert ring_ctx is not None
                t_prop = float(t_start) + elapsed
                if t_sub_end is not None and math.isfinite(float(t_sub_end)):
                    t_prop = min(t_prop, float(t_sub_end))
                (
                    acc_ring,
                    j_heat_int,
                    j_heat_ports,
                    j_exch,
                    q_coop,
                    dG_coop,
                    j_tot,
                ) = fire_ring_jump_cpu(
                    spec,
                    e_win,
                    t_prop,
                    x_cur,
                    p_arr,
                    haz,
                    ord_cur,
                    port_corr,
                    mu_arr,
                    p_ext,
                    chem_scale,
                    key64,
                    ring_ctx,
                    ext_cur,
                )
                if acc_ring:
                    disc_signal += j_heat_int
                    disc_exchange += j_exch
                    signal_mid += j_heat_int + j_heat_ports
                    jump_heat_tot += j_tot
                    if j_tot < min_jump_heat:
                        min_jump_heat = j_tot
                    switch_heat_tot += q_coop
                    switch_dG_tot += dG_coop
                    total_jumps += 1
                    if max_jump_log > 0:
                        if len(jump_log_list) < max_jump_log:
                            jump_log_list.append((t_prop, int(e_win)))
                        else:
                            jump_log_overflow = True
                continue
            src = int(spec.src_species[e_win])
            dst = int(spec.dst_species[e_win])
            old_src_cp = int(cp_cur[src])
            old_dst_cp = int(cp_cur[dst])
            if old_src_cp <= 0:
                raise ValueError(
                    f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                    f"attempt to fire channel {e_win} with copies[{src}]={old_src_cp}"
                )
            src_sp = int(spec.species_indices[src])
            dst_sp = int(spec.species_indices[dst])
            cin = int(spec.cofactor_in[e_win])
            cout = int(spec.cofactor_out[e_win])

            # Book exact jump heat before updating concentrations
            j_heat_int = 0.0
            j_heat_ports = 0.0
            j_exch = 0.0

            if evolving:
                ml_src = math.log(q * float(old_src_cp))
                ml_dst = math.log(q * float(old_dst_cp + 1))
            else:
                ml_src = mean_log_scalar(float(x_cur[src_sp]), -q)
                ml_dst = mean_log_scalar(float(x_cur[dst_sp]), +q)

            j_heat_int += -chem_scale * (-q) * (float(mu_arr[src_sp]) + ml_src)
            j_heat_int += -chem_scale * (+q) * (float(mu_arr[dst_sp]) + ml_dst)

            if cin >= 0:
                if cin < n_internal:
                    if not (float(x_cur[cin]) - q > 0.0):
                        raise ValueError(
                            f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                            f"cofactor_in={cin} depleted below quantum"
                        )
                    j_heat_int += -chem_scale * (-q) * (
                        float(mu_arr[cin]) + mean_log_scalar(float(x_cur[cin]), -q)
                    )
                else:
                    pk = cin - n_internal
                    ep = -chem_scale * (-q) * (
                        float(mu_arr[cin]) + math.log(float(p_arr[pk]))
                    )
                    j_heat_ports += ep
                    port_corr[pk] += 0.001 * (-q)
                    if int(p_ext[pk]) != 0:
                        j_exch += ep

            if cout >= 0:
                if cout < n_internal:
                    j_heat_int += -chem_scale * (+q) * (
                        float(mu_arr[cout]) + mean_log_scalar(float(x_cur[cout]), +q)
                    )
                else:
                    pk = cout - n_internal
                    ep = -chem_scale * (+q) * (
                        float(mu_arr[cout]) + math.log(float(p_arr[pk]))
                    )
                    j_heat_ports += ep
                    port_corr[pk] += 0.001 * (+q)
                    if int(p_ext[pk]) != 0:
                        j_exch += ep

            disc_signal += j_heat_int
            disc_exchange += j_exch
            j_heat_total = j_heat_int + j_heat_ports
            signal_mid += j_heat_total
            jump_heat_tot += j_heat_total
            if j_heat_total < min_jump_heat:
                min_jump_heat = j_heat_total

            cp_cur[src] = np.int32(old_src_cp - 1)
            cp_cur[dst] = np.int32(old_dst_cp + 1)
            if evolving:
                x_cur[src_sp] -= q
                x_cur[dst_sp] += q
                rem_src_post = float(x_cur[src_sp]) - float(old_src_cp - 1) * q
                rem_dst_post = float(x_cur[dst_sp]) - float(old_dst_cp + 1) * q
                if not (
                    math.isfinite(float(x_cur[src_sp]))
                    and float(x_cur[src_sp]) > 0.0
                    and math.isfinite(rem_src_post)
                    and rem_src_post > 0.0
                    and math.isfinite(float(x_cur[dst_sp]))
                    and float(x_cur[dst_sp]) > 0.0
                    and math.isfinite(rem_dst_post)
                    and rem_dst_post > 0.0
                ):
                    raise ValueError(
                        f"ERR_JUMP_STEP_FAILED ({ERR_JUMP_STEP_FAILED}): "
                        "evolving jump left non-positive concentration or remainder"
                    )
            else:
                # Exact integer copy + fixed-remainder update (eliminates long-horizon drift)
                x_cur[src_sp] = float(cp_cur[src]) * q + float(rem_c[src])
                x_cur[dst_sp] = float(cp_cur[dst]) * q + float(rem_c[dst])
            if 0 <= cin < n_internal:
                x_cur[cin] -= q
            if 0 <= cout < n_internal:
                x_cur[cout] += q

            if ext_cur is not None:
                prid = int(spec.parent_rxn_id[e_win])
                psgn = int(spec.parent_rxn_sign[e_win])
                ext_cur[prid] += float(psgn) * q

            ord_cur[e_win] = np.uint32(int(ord_cur[e_win]) + 1)
            haz[e_win] = splitmix64_exp_threshold(
                key64, prng_off + e_win, int(ord_cur[e_win]), prng_salt
            )
            total_jumps += 1

            if max_jump_log > 0:
                if len(jump_log_list) < max_jump_log:
                    jump_log_list.append((float(t_start) + elapsed, int(e_win)))
                else:
                    jump_log_overflow = True

    final_rem = (
        np.ascontiguousarray(
            x_cur[spec.species_indices] - cp_cur.astype(np.float64) * q, dtype=np.float64
        )
        if evolving
        else rem_c.copy()
    )

    return DiscreteJumpStepResult(
        x=x_cur,
        copies=cp_cur,
        remaining=haz,
        fired=ord_cur,
        port_correction=port_corr,
        disc_signal_pJ=disc_signal,
        disc_exchange_pJ=disc_exchange,
        jump_heat_total_pJ=jump_heat_tot,
        min_jump_heat_pJ=min_jump_heat,
        total_jumps=total_jumps,
        max_sub_iters=max_sub_iters,
        extents=ext_cur,
        jump_log=tuple(jump_log_list),
        jump_log_overflow=jump_log_overflow,
        signal_mid_pJ=signal_mid,
        rem_conc=final_rem,
        switch_heat_pJ=switch_heat_tot,
        switch_dG_pJ=switch_dG_tot,
    )


def step_hybrid_discrete_jump_cpu(
    spec: DiscreteJumpSpec,
    *,
    h_chem: float,
    x: np.ndarray,
    p_mid: np.ndarray,
    copies: np.ndarray,
    rem_conc: np.ndarray | None = None,
    remaining: np.ndarray,
    fired: np.ndarray,
    prng_key: int,
    signal_mu: np.ndarray,
    port_external: np.ndarray,
    gibbs_scale: float,
    eval_cont_rhs: Callable[..., np.ndarray],
    eval_group_modifiers: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray | None, float]
    ],
    extents: np.ndarray | None = None,
    eval_cont_extents: Callable[..., np.ndarray] | None = None,
    t_start: float = 0.0,
    max_jump_log: int = 0,
    apply_activity_factor: bool | None = None,
    write_k_act: float | None = None,
    erase_k_act: float | None = None,
    basal_act: float | None = None,
    signaling: Any | None = None,
    ring_ctx: CooperativeRingJumpCpuContext | None = None,
    t_sub_end: float | None = None,
) -> DiscreteJumpStepResult:
    """Reference CPU hybrid continuous-ODE + discrete-jump stepper (midpoint or RK3/Simpson).

    Dispatches on ``spec.remainder_mode`` (``'frozen'`` vs ``'evolving'``) and
    ``spec.chemistry_integrator`` (``'midpoint'`` vs ``'rk3_simpson'``):
      - Fixed-point midpoint refinement of next jump horizon ``h <= h_chem - elapsed``
        with deterministic ascending channel tie-breaking (matching GPU ``warp_argmin``).
      - Continuous ODE advance over ``h`` using either 2nd-order explicit midpoint or
        3rd-order Kutta RK3 with Simpson ``(1/6, 4/6, 1/6)`` extent/work/heat quadrature
        and exact secant free-energy closure.
      - In ``'evolving'`` mode, continuous secant heat uses ``y_rem = x - copies * q``
        while discrete jump firing uses exact Stirling ``ln(q * (z + I[sgn > 0]))`` so
        ``G_disc(z) + G_cont(y_rem)`` telescopes independently to ``< 1e-14 pJ``.
      - Hazard elapse with overshoot guard and stateless SplitMix64 ``Exp(1)`` renewal.

    Raises ``ValueError`` on refinement non-convergence, negative copy attempt,
    non-positive concentration/remainder, or hazard overshoot (device
    ``ERR_JUMP_STEP_FAILED = 26``).
    """
    return _step_hybrid_discrete_jump_cpu_impl(
        spec,
        integrator=spec.chemistry_integrator,
        h_chem=h_chem,
        x=x,
        p_mid=p_mid,
        copies=copies,
        rem_conc=rem_conc,
        remaining=remaining,
        fired=fired,
        prng_key=prng_key,
        signal_mu=signal_mu,
        port_external=port_external,
        gibbs_scale=gibbs_scale,
        eval_cont_rhs=eval_cont_rhs,
        eval_group_modifiers=eval_group_modifiers,
        extents=extents,
        eval_cont_extents=eval_cont_extents,
        t_start=t_start,
        max_jump_log=max_jump_log,
        apply_activity_factor=apply_activity_factor,
        write_k_act=write_k_act,
        erase_k_act=erase_k_act,
        basal_act=basal_act,
        signaling=signaling,
        ring_ctx=ring_ctx,
        t_sub_end=t_sub_end,
    )


def step_hybrid_discrete_jump_rk3_cpu(
    spec: DiscreteJumpSpec,
    *,
    h_chem: float,
    x: np.ndarray,
    p_mid: np.ndarray,
    copies: np.ndarray,
    rem_conc: np.ndarray | None = None,
    remaining: np.ndarray,
    fired: np.ndarray,
    prng_key: int,
    signal_mu: np.ndarray,
    port_external: np.ndarray,
    gibbs_scale: float,
    eval_cont_rhs: Callable[..., np.ndarray],
    eval_group_modifiers: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray | None, float]
    ],
    extents: np.ndarray | None = None,
    eval_cont_extents: Callable[..., np.ndarray] | None = None,
    t_start: float = 0.0,
    max_jump_log: int = 0,
    apply_activity_factor: bool | None = None,
    write_k_act: float | None = None,
    erase_k_act: float | None = None,
    basal_act: float | None = None,
    signaling: Any | None = None,
    ring_ctx: CooperativeRingJumpCpuContext | None = None,
    t_sub_end: float | None = None,
) -> DiscreteJumpStepResult:
    """Reference CPU hybrid stepper explicitly using 3rd-order Kutta RK3 + Simpson quadrature."""
    return _step_hybrid_discrete_jump_cpu_impl(
        spec,
        integrator="rk3_simpson",
        h_chem=h_chem,
        x=x,
        p_mid=p_mid,
        copies=copies,
        rem_conc=rem_conc,
        remaining=remaining,
        fired=fired,
        prng_key=prng_key,
        signal_mu=signal_mu,
        port_external=port_external,
        gibbs_scale=gibbs_scale,
        eval_cont_rhs=eval_cont_rhs,
        eval_group_modifiers=eval_group_modifiers,
        extents=extents,
        eval_cont_extents=eval_cont_extents,
        t_start=t_start,
        max_jump_log=max_jump_log,
        apply_activity_factor=apply_activity_factor,
        write_k_act=write_k_act,
        erase_k_act=erase_k_act,
        basal_act=basal_act,
        signaling=signaling,
        ring_ctx=ring_ctx,
        t_sub_end=t_sub_end,
    )


# ---------------------------------------------------------------------------
# Hook D: Switch Rings, Streaming Poisson Refresh Queue, Thinning & Direction Tapes
# ---------------------------------------------------------------------------

MAX_REFRESH_STREAMS = 20
_VALID_REFRESH_STREAMS_PER_SHAFT = (0, 1, 2, 4)


class RingOccupancyMode(IntEnum):
    """Declarative discrete ring-occupancy readout mode (matches ``RING_OCCUPANCY_MODE``)."""

    BOUND_SPECIES = 0
    COMPLEMENT_EMPTY = 1


class RefreshTransitionMode(IntEnum):
    """Declarative Poisson refresh-event transition mode (matches ``REFRESH_TRANSITION_MODE``)."""

    AUDIT_ONLY = 0
    BOLTZMANN_RING_FLIP = 1
    OCCUPANCY_STEP = 2


class SwitchTableMode(IntEnum):
    """Hook D switch-table 3rd-axis indexing mode (matches ``RING_SWITCH_TABLE_MODE``)."""

    DIRECTION = 0
    CONFORMATIONAL = 1


_RING_OCCUPANCY_MODE_MAP: dict[str, RingOccupancyMode] = {
    "bound_species": RingOccupancyMode.BOUND_SPECIES,
    "complement_empty": RingOccupancyMode.COMPLEMENT_EMPTY,
}
_REFRESH_TRANSITION_MODE_MAP: dict[str, RefreshTransitionMode] = {
    "audit_only": RefreshTransitionMode.AUDIT_ONLY,
    "boltzmann_ring_flip": RefreshTransitionMode.BOLTZMANN_RING_FLIP,
    "occupancy_step": RefreshTransitionMode.OCCUPANCY_STEP,
}
_SWITCH_TABLE_MODE_MAP: dict[str, SwitchTableMode] = {
    "direction": SwitchTableMode.DIRECTION,
    "conformational": SwitchTableMode.CONFORMATIONAL,
}


def _llround_half_away(val: float) -> int:
    """Round finite float to nearest integer with ties away from zero (matches C/CUDA llround)."""
    frac, whole = math.modf(float(val))
    if val >= 0.0:
        return int(whole) + (1 if frac >= 0.5 else 0)
    return int(whole) - (1 if frac <= -0.5 else 0)


def _logistic_f64(z: float) -> float:
    """Overflow-safe IEEE-754 logistic ``1 / (1 + exp(-z))`` matching ``common.cuh::logistic``."""
    zf = float(z)
    if zf >= 0.0:
        return 1.0 / (1.0 + math.exp(-zf))
    ez = math.exp(zf)
    return ez / (1.0 + ez)


def _secant_chem_potential_delta_cpu(x0: float, dx: float, mu0: float) -> float:
    """Exact dimensionless ``f(x0 + dx) - f(x0)`` for ``f(x) = x * (mu0 + ln(x) - 1)``.

    Matches ``poisson_stream.cuh::poisson_detail::secant_chem_potential_delta`` bit-for-bit,
    including exact continuous limits at the zero boundary ``x0 == 0`` or ``x0 + dx == 0``.
    """
    x0_f = float(x0)
    dx_f = float(dx)
    mu_f = float(mu0)
    x1_f = x0_f + dx_f
    if not (
        math.isfinite(x0_f)
        and math.isfinite(dx_f)
        and math.isfinite(mu_f)
        and math.isfinite(x1_f)
    ):
        raise ValueError(
            "Non-finite input to _secant_chem_potential_delta_cpu: "
            f"x0={x0!r}, dx={dx!r}, mu0={mu0!r}"
        )
    if x0_f < 0.0 or x1_f < 0.0:
        raise ValueError(
            f"Negative species concentration in _secant_chem_potential_delta_cpu: "
            f"x0={x0_f!r}, x1={x1_f!r}"
        )
    if dx_f == 0.0:
        return 0.0
    if x0_f > 0.0 and x1_f > 0.0:
        return dx_f * (mu_f + mean_log_scalar(x0_f, dx_f))
    if x0_f == 0.0 and x1_f > 0.0:
        return x1_f * ((mu_f + math.log(x1_f)) - 1.0)
    if x0_f > 0.0 and x1_f == 0.0:
        return -(x0_f * ((mu_f + math.log(x0_f)) - 1.0))
    raise ValueError(
        f"Invalid transition state in _secant_chem_potential_delta_cpu: x0={x0_f!r}, dx={dx_f!r}"
    )


def switch_table_index(
    shaft: int,
    n_sites: int,
    state: int,
    direction: int,
    max_ring_sites: int,
) -> int:
    """Flat C-contiguous index into ``[n_shafts, max_ring_sites+1, 2, 2]`` tables."""
    return (
        ((int(shaft) * (int(max_ring_sites) + 1) + int(n_sites)) * 2 + int(state)) * 2
        + int(direction)
    )


def _switch_ring_tables_sha256(
    ring_weight_table: np.ndarray,
    switch_rate_table: np.ndarray,
    switch_log_table: np.ndarray,
) -> str:
    """Compute canonical combined SHA-256 over all three Hook D lookup tables."""
    h = hashlib.sha256()
    h.update(f"ring_weight={array_sha256(ring_weight_table)};".encode("utf-8"))
    h.update(f"switch_rate={array_sha256(switch_rate_table)};".encode("utf-8"))
    h.update(f"switch_log={array_sha256(switch_log_table)};".encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class SwitchRingSpec:
    """Cooperative multi-state motor switch rings, streaming Poisson refresh & thinning."""

    n_shafts: int
    max_ring_sites: int
    refresh_streams_per_shaft: int
    refresh_rates_s: np.ndarray                # float64 [n_shafts]
    ring_weight_table: np.ndarray              # float64 [n_shafts, max_ring_sites+1, 2, 2]
    switch_rate_table: np.ndarray              # float64 [n_shafts, max_ring_sites+1, 2, 2]
    switch_log_table: np.ndarray               # float64 [n_shafts, max_ring_sites+1, 2, 2]
    tables_sha256: str = ""
    entry_bound_rate_s: float = 0.0
    exit_bound_rate_s: float = 0.0
    thinned_channel_mask: np.ndarray | None = None  # uint8 [n_ring_channels]
    local_support_limit: float = 0.400
    reverse_support_limit: float = 1.0e5
    refresh_prng_channel_base: int = 0
    initial_ring_states: tuple[int, ...] = (0, 0, 0, 0, 0)
    ring_occupancy_mode: str = "bound_species"
    refresh_transition_mode: str = "audit_only"
    refresh_couple_direction_log: bool = True
    refresh_step_deltas: tuple[int, ...] | None = None
    allow_zero_ring_species: bool = False
    continuous_ring_exchange_disabled: bool = False
    switch_table_mode: str = "direction"

    def __post_init__(self) -> None:
        for fname in (
            "refresh_rates_s",
            "ring_weight_table",
            "switch_rate_table",
            "switch_log_table",
        ):
            val = getattr(self, fname)
            if not isinstance(val, np.ndarray):
                object.__setattr__(self, fname, np.ascontiguousarray(val, dtype=np.float64))
            elif val.dtype == np.float64 and not val.flags["C_CONTIGUOUS"]:
                object.__setattr__(self, fname, np.ascontiguousarray(val))

        if self.thinned_channel_mask is not None:
            tm = self.thinned_channel_mask
            if not isinstance(tm, np.ndarray):
                object.__setattr__(
                    self, "thinned_channel_mask", np.ascontiguousarray(tm, dtype=np.uint8)
                )
            elif tm.dtype == np.uint8 and not tm.flags["C_CONTIGUOUS"]:
                object.__setattr__(self, "thinned_channel_mask", np.ascontiguousarray(tm))

        if isinstance(self.refresh_step_deltas, list):
            object.__setattr__(self, "refresh_step_deltas", tuple(self.refresh_step_deltas))

        if (
            self.tables_sha256 == ""
            and isinstance(self.ring_weight_table, np.ndarray)
            and isinstance(self.switch_rate_table, np.ndarray)
            and isinstance(self.switch_log_table, np.ndarray)
            and self.ring_weight_table.dtype == np.float64
            and self.switch_rate_table.dtype == np.float64
            and self.switch_log_table.dtype == np.float64
        ):
            object.__setattr__(
                self,
                "tables_sha256",
                _switch_ring_tables_sha256(
                    self.ring_weight_table,
                    self.switch_rate_table,
                    self.switch_log_table,
                ),
            )

    @classmethod
    def create(
        cls,
        *,
        n_shafts: int,
        max_ring_sites: int,
        refresh_streams_per_shaft: int,
        refresh_rates_s: np.ndarray | Sequence[float],
        ring_weight_table: np.ndarray | Sequence[Any],
        switch_rate_table: np.ndarray | Sequence[Any],
        switch_log_table: np.ndarray | Sequence[Any],
        entry_bound_rate_s: float,
        exit_bound_rate_s: float,
        thinned_channel_mask: np.ndarray | Sequence[int] | None = None,
        local_support_limit: float = 0.400,
        reverse_support_limit: float = 1.0e5,
        refresh_prng_channel_base: int = 0,
        initial_ring_states: Sequence[int] | None = None,
        ring_occupancy_mode: str = "bound_species",
        refresh_transition_mode: str = "audit_only",
        refresh_couple_direction_log: bool = True,
        refresh_step_deltas: Sequence[int] | None = None,
        allow_zero_ring_species: bool = False,
        continuous_ring_exchange_disabled: bool = False,
        switch_table_mode: str | SwitchTableMode = "direction",
    ) -> SwitchRingSpec:
        """Factory normalizing tables to contiguous float64 and computing ``tables_sha256``."""
        rr = np.ascontiguousarray(refresh_rates_s, dtype=np.float64)
        rw = np.ascontiguousarray(ring_weight_table, dtype=np.float64)
        sr = np.ascontiguousarray(switch_rate_table, dtype=np.float64)
        sl = np.ascontiguousarray(switch_log_table, dtype=np.float64)
        tm = (
            None
            if thinned_channel_mask is None
            else np.ascontiguousarray(thinned_channel_mask, dtype=np.uint8)
        )
        ns = int(n_shafts)
        init_st = (
            tuple(0 for _ in range(ns))
            if initial_ring_states is None
            else tuple(int(s) for s in initial_ring_states)
        )
        deltas_t: tuple[int, ...] | None
        if refresh_step_deltas is None:
            deltas_t = None
        else:
            if isinstance(refresh_step_deltas, (str, bytes)) or not isinstance(
                refresh_step_deltas, Sequence
            ):
                raise ValueError(
                    "SwitchRingSpec.refresh_step_deltas must be a sequence of ints or None, "
                    f"got {refresh_step_deltas!r}"
                )
            d_vals: list[int] = []
            for idx_d, dv in enumerate(refresh_step_deltas):
                if not _is_strict_int(dv):
                    raise ValueError(
                        f"SwitchRingSpec.refresh_step_deltas[{idx_d}] must be a non-bool int "
                        f"in {{-1, 0, +1}}, got {dv!r}"
                    )
                d_vals.append(int(dv))
            deltas_t = tuple(d_vals)
        for bname, bval in (
            ("refresh_couple_direction_log", refresh_couple_direction_log),
            ("allow_zero_ring_species", allow_zero_ring_species),
            ("continuous_ring_exchange_disabled", continuous_ring_exchange_disabled),
        ):
            if not isinstance(bval, bool):
                raise ValueError(f"SwitchRingSpec.{bname} must be a bool, got {bval!r}")
        if isinstance(switch_table_mode, SwitchTableMode):
            sw_tbl_mode_val: Any = (
                "conformational"
                if switch_table_mode == SwitchTableMode.CONFORMATIONAL
                else "direction"
            )
        else:
            sw_tbl_mode_val = switch_table_mode
        return cls(
            n_shafts=ns,
            max_ring_sites=int(max_ring_sites),
            refresh_streams_per_shaft=int(refresh_streams_per_shaft),
            refresh_rates_s=rr,
            ring_weight_table=rw,
            switch_rate_table=sr,
            switch_log_table=sl,
            tables_sha256=_switch_ring_tables_sha256(rw, sr, sl),
            entry_bound_rate_s=float(entry_bound_rate_s),
            exit_bound_rate_s=float(exit_bound_rate_s),
            thinned_channel_mask=tm,
            local_support_limit=float(local_support_limit),
            reverse_support_limit=float(reverse_support_limit),
            refresh_prng_channel_base=int(refresh_prng_channel_base),
            initial_ring_states=init_st,
            ring_occupancy_mode=ring_occupancy_mode,
            refresh_transition_mode=refresh_transition_mode,
            refresh_couple_direction_log=refresh_couple_direction_log,
            refresh_step_deltas=deltas_t,
            allow_zero_ring_species=allow_zero_ring_species,
            continuous_ring_exchange_disabled=continuous_ring_exchange_disabled,
            switch_table_mode=sw_tbl_mode_val,
        )

    @property
    def nbytes(self) -> int:
        """Total device read-only global memory bytes for all three lookup tables."""
        return int(
            self.ring_weight_table.nbytes
            + self.switch_rate_table.nbytes
            + self.switch_log_table.nbytes
        )

    @property
    def total_refresh_streams(self) -> int:
        return int(self.n_shafts) * int(self.refresh_streams_per_shaft)

    @property
    def ring_occupancy_mode_enum(self) -> RingOccupancyMode:
        """Enum code for ``ring_occupancy_mode`` (raises ``ValueError`` if invalid)."""
        if (
            not isinstance(self.ring_occupancy_mode, str)
            or self.ring_occupancy_mode not in _RING_OCCUPANCY_MODE_MAP
        ):
            raise ValueError(
                f"Invalid SwitchRingSpec.ring_occupancy_mode: {self.ring_occupancy_mode!r}"
            )
        return _RING_OCCUPANCY_MODE_MAP[self.ring_occupancy_mode]

    @property
    def refresh_transition_mode_enum(self) -> RefreshTransitionMode:
        """Enum code for ``refresh_transition_mode`` (raises ``ValueError`` if invalid)."""
        if (
            not isinstance(self.refresh_transition_mode, str)
            or self.refresh_transition_mode not in _REFRESH_TRANSITION_MODE_MAP
        ):
            raise ValueError(
                f"Invalid SwitchRingSpec.refresh_transition_mode: {self.refresh_transition_mode!r}"
            )
        return _REFRESH_TRANSITION_MODE_MAP[self.refresh_transition_mode]

    @property
    def resolved_refresh_step_deltas(self) -> tuple[int, ...]:
        """Effective per-stream occupancy deltas in ``{-1, 0, +1}``."""
        if self.refresh_step_deltas is not None:
            return tuple(int(d) for d in self.refresh_step_deltas)
        mref = int(self.refresh_streams_per_shaft)
        return tuple(1 if (i % 2 == 0) else -1 for i in range(mref))

    @property
    def switch_table_mode_enum(self) -> SwitchTableMode:
        """Enum code for ``switch_table_mode`` (raises ``ValueError`` if invalid)."""
        if (
            not isinstance(self.switch_table_mode, str)
            or self.switch_table_mode not in _SWITCH_TABLE_MODE_MAP
        ):
            raise ValueError(
                f"Invalid SwitchRingSpec.switch_table_mode: {self.switch_table_mode!r}"
            )
        return _SWITCH_TABLE_MODE_MAP[self.switch_table_mode]

    @property
    def has_stage3_extensions(self) -> bool:
        """True iff any Stage 3/4 Hook D option differs from its D560 default."""
        return (
            self.ring_occupancy_mode != "bound_species"
            or self.refresh_transition_mode != "audit_only"
            or not self.refresh_couple_direction_log
            or self.refresh_step_deltas is not None
            or self.allow_zero_ring_species
            or self.continuous_ring_exchange_disabled
            or self.switch_table_mode != "direction"
        )

    def verify(
        self,
        n_shafts: int,
        n_jump_channels: int = 0,
        *,
        jump_prng_channel_offset: int = 0,
        n_ring_jump_channels: int = 0,
        ring_jump_prng_channel_offset: int | None = None,
        ring_first: int | None = None,
        n_internal: int | None = None,
    ) -> tuple[str, ...]:
        """Statically validate Hook D switch-ring tables, ceilings, refresh queue, and modes."""
        errors: list[str] = []

        occ_mode_ok = (
            isinstance(self.ring_occupancy_mode, str)
            and self.ring_occupancy_mode in _RING_OCCUPANCY_MODE_MAP
        )
        if not occ_mode_ok:
            errors.append(
                f"SwitchRingSpec.ring_occupancy_mode must be one of "
                f"{tuple(_RING_OCCUPANCY_MODE_MAP)}, got {self.ring_occupancy_mode!r}"
            )

        ref_mode_ok = (
            isinstance(self.refresh_transition_mode, str)
            and self.refresh_transition_mode in _REFRESH_TRANSITION_MODE_MAP
        )
        if not ref_mode_ok:
            errors.append(
                f"SwitchRingSpec.refresh_transition_mode must be one of "
                f"{tuple(_REFRESH_TRANSITION_MODE_MAP)}, got {self.refresh_transition_mode!r}"
            )

        sw_tbl_mode_ok = (
            isinstance(self.switch_table_mode, str)
            and self.switch_table_mode in _SWITCH_TABLE_MODE_MAP
        )
        if not sw_tbl_mode_ok:
            errors.append(
                f"SwitchRingSpec.switch_table_mode must be one of "
                f"{tuple(_SWITCH_TABLE_MODE_MAP)}, got {self.switch_table_mode!r}"
            )
        elif (
            self.switch_table_mode == "conformational"
            and self.refresh_transition_mode != "boltzmann_ring_flip"
        ):
            errors.append(
                "SwitchRingSpec.switch_table_mode='conformational' requires "
                "refresh_transition_mode='boltzmann_ring_flip', got "
                f"refresh_transition_mode={self.refresh_transition_mode!r}"
            )

        for bname in (
            "refresh_couple_direction_log",
            "allow_zero_ring_species",
            "continuous_ring_exchange_disabled",
        ):
            bval = getattr(self, bname)
            if not isinstance(bval, bool):
                errors.append(f"SwitchRingSpec.{bname} must be a bool, got {bval!r}")

        ns_arg_ok = _is_strict_int(n_shafts) and int(n_shafts) >= 1
        ns_ok = _is_strict_int(self.n_shafts) and int(self.n_shafts) >= 1
        if not ns_ok:
            errors.append(f"SwitchRingSpec.n_shafts must be an integer >= 1, got {self.n_shafts!r}")
        elif ns_arg_ok and int(self.n_shafts) != int(n_shafts):
            errors.append(
                f"SwitchRingSpec.n_shafts={int(self.n_shafts)} != IR n_shafts={int(n_shafts)}"
            )
        ns = int(self.n_shafts) if ns_ok else 0

        ms_ok = _is_strict_int(self.max_ring_sites) and int(self.max_ring_sites) >= 0
        if not ms_ok:
            errors.append(
                f"SwitchRingSpec.max_ring_sites must be a non-negative integer, "
                f"got {self.max_ring_sites!r}"
            )
        ms = int(self.max_ring_sites) if ms_ok else 0

        mref_ok = _is_strict_int(self.refresh_streams_per_shaft) and int(
            self.refresh_streams_per_shaft
        ) in _VALID_REFRESH_STREAMS_PER_SHAFT
        if not mref_ok:
            errors.append(
                f"SwitchRingSpec.refresh_streams_per_shaft must be in "
                f"{_VALID_REFRESH_STREAMS_PER_SHAFT}, got {self.refresh_streams_per_shaft!r}"
            )
        mref = int(self.refresh_streams_per_shaft) if mref_ok else 0

        total_streams = ns * mref
        if ns_ok and mref_ok and total_streams > MAX_REFRESH_STREAMS:
            errors.append(
                f"Total refresh streams n_shafts * refresh_streams_per_shaft = {total_streams} "
                f"exceeds MAX_REFRESH_STREAMS={MAX_REFRESH_STREAMS}"
            )

        # Validate refresh_rates_s
        if not isinstance(self.refresh_rates_s, np.ndarray):
            errors.append("SwitchRingSpec.refresh_rates_s must be a float64 ndarray")
        else:
            if self.refresh_rates_s.dtype != np.float64:
                errors.append(
                    f"SwitchRingSpec.refresh_rates_s dtype must be float64, "
                    f"got {self.refresh_rates_s.dtype}"
                )
            elif ns_ok and self.refresh_rates_s.shape != (ns,):
                errors.append(
                    f"SwitchRingSpec.refresh_rates_s shape {self.refresh_rates_s.shape} != ({ns},)"
                )
            elif not np.all(np.isfinite(self.refresh_rates_s)):
                errors.append("SwitchRingSpec.refresh_rates_s contains non-finite values")
            elif mref_ok and mref > 0 and not np.all(self.refresh_rates_s > 0.0):
                errors.append(
                    "SwitchRingSpec.refresh_rates_s must be strictly positive when "
                    "refresh_streams_per_shaft > 0"
                )
            elif not np.all(self.refresh_rates_s >= 0.0):
                errors.append("SwitchRingSpec.refresh_rates_s must be non-negative")

        # Validate the three [n_shafts, max_ring_sites+1, 2, 2] float64 tables
        exp_tbl_shape = (ns, ms + 1, 2, 2)
        tables_f64_ok = True
        rate_tbl_ok = False
        for tname in ("ring_weight_table", "switch_rate_table", "switch_log_table"):
            tarr = getattr(self, tname)
            if not isinstance(tarr, np.ndarray):
                errors.append(f"SwitchRingSpec.{tname} must be a float64 ndarray")
                tables_f64_ok = False
                continue
            if tarr.dtype != np.float64:
                errors.append(f"SwitchRingSpec.{tname} dtype must be float64, got {tarr.dtype}")
                tables_f64_ok = False
                continue
            if ns_ok and ms_ok and tarr.shape != exp_tbl_shape:
                errors.append(
                    f"SwitchRingSpec.{tname} shape {tarr.shape} != expected {exp_tbl_shape}"
                )
                continue
            if tarr.size > 0 and not np.all(np.isfinite(tarr)):
                errors.append(f"SwitchRingSpec.{tname} contains non-finite (NaN/inf) values")
                continue
            if tname == "switch_rate_table":
                if tarr.size > 0 and not np.all(tarr >= 0.0):
                    errors.append("SwitchRingSpec.switch_rate_table must be non-negative")
                else:
                    rate_tbl_ok = True
            elif tname == "ring_weight_table":
                # In boltzmann_ring_flip mode, ring_weight_table stores signed log-potential
                # weights; in audit_only / occupancy_step modes it stores non-negative rates.
                if (
                    self.refresh_transition_mode != "boltzmann_ring_flip"
                    and tarr.size > 0
                    and not np.all(tarr >= 0.0)
                ):
                    errors.append("SwitchRingSpec.ring_weight_table must be non-negative")

        if tables_f64_ok:
            actual_sha = _switch_ring_tables_sha256(
                self.ring_weight_table,
                self.switch_rate_table,
                self.switch_log_table,
            )
            if self.tables_sha256.lower() != actual_sha:
                errors.append(
                    f"SwitchRingSpec.tables_sha256 mismatch: recorded {self.tables_sha256!r} != "
                    f"computed {actual_sha!r}"
                )

        # Validate entry & exit ceilings against switch_rate_table
        entry_ok = (
            _is_real_number(self.entry_bound_rate_s)
            and math.isfinite(float(self.entry_bound_rate_s))
            and float(self.entry_bound_rate_s) > 0.0
        )
        if not entry_ok:
            errors.append(
                f"SwitchRingSpec.entry_bound_rate_s must be finite and > 0.0, "
                f"got {self.entry_bound_rate_s!r}"
            )
        exit_ok = (
            _is_real_number(self.exit_bound_rate_s)
            and math.isfinite(float(self.exit_bound_rate_s))
            and float(self.exit_bound_rate_s) > 0.0
        )
        if not exit_ok:
            errors.append(
                f"SwitchRingSpec.exit_bound_rate_s must be finite and > 0.0, "
                f"got {self.exit_bound_rate_s!r}"
            )
        if (
            rate_tbl_ok
            and self.switch_rate_table.ndim == 4
            and self.switch_rate_table.shape[-1] == 2
        ):
            max_entry = float(np.max(self.switch_rate_table[..., 0]))
            max_exit = float(np.max(self.switch_rate_table[..., 1]))
            if entry_ok and float(self.entry_bound_rate_s) < max_entry:
                errors.append(
                    f"SwitchRingSpec.entry_bound_rate_s={float(self.entry_bound_rate_s)!r} "
                    f"is below max(switch_rate_table[..., 0])={max_entry!r}"
                )
            if exit_ok and float(self.exit_bound_rate_s) < max_exit:
                errors.append(
                    f"SwitchRingSpec.exit_bound_rate_s={float(self.exit_bound_rate_s)!r} "
                    f"is below max(switch_rate_table[..., 1])={max_exit!r}"
                )

        # Reciprocal switch_log_table detailed-balance & closed-cycle zero-sum heat verification
        if (
            rate_tbl_ok
            and tables_f64_ok
            and sw_tbl_mode_ok
            and ns_ok
            and ms_ok
            and self.switch_rate_table.shape == exp_tbl_shape
            and self.switch_log_table.shape == exp_tbl_shape
            and bool(np.all(np.isfinite(self.switch_log_table)))
        ):
            rec_errs = 0

            def _safe_fsum(vals: tuple[float, ...]) -> float:
                for v in vals:
                    if not math.isfinite(v):
                        return math.nan
                try:
                    return math.fsum(vals)
                except (ValueError, OverflowError):
                    return math.nan

            def _gap_exact_f64(
                w00_v: float,
                w01_v: float,
                w10_v: float,
                w11_v: float,
                l0_v: float,
                l1_v: float,
                k_v: int,
                *,
                couple: bool,
                use_frac: bool,
                fw0_v: Fraction | None = None,
                fw1_v: Fraction | None = None,
                fl_v: Fraction | None = None,
            ) -> float:
                if use_frac:
                    assert fw0_v is not None and fw1_v is not None
                    g_f = fw0_v + fw1_v * k_v
                    if couple:
                        assert fl_v is not None
                        g_f = g_f + fl_v
                    try:
                        return float(g_f)
                    except OverflowError:
                        return math.nan
                kf_v = float(k_v)
                if couple:
                    return _safe_fsum((w10_v, -w00_v, w11_v * kf_v, -w01_v * kf_v, l1_v, -l0_v))
                return _safe_fsum((w10_v, -w00_v, w11_v * kf_v, -w01_v * kf_v))

            _RING_EPS = 2.0**-52
            _RING_EXHAUSTIVE_MAX_MS = 4096

            def _plan_ring_k_audit(
                max_sites: int,
                w00_v: float,
                w01_v: float,
                w10_v: float,
                w11_v: float,
                l0_0_v: float,
                l1_0_v: float,
                l0_1_v: float,
                l1_1_v: float,
                dw0_v: float,
                dw1_v: float,
                dl0_v: float,
                dl1_v: float,
                *,
                couple: bool,
                alg_res: float,
                max_q_abs: float,
                fw0_v: Fraction | None,
                fw1_v: Fraction | None,
                fl0_v: Fraction | None,
                fl1_v: Fraction | None,
            ) -> tuple[tuple[int, ...], bool]:
                ms_f = float(max_sites)
                # Conservative O(1) upper bound on worst-case rounding error across all k in [0, ms]
                e_w0 = (
                    float(abs(Fraction(dw0_v) - fw0_v))
                    if (fw0_v is not None and math.isfinite(dw0_v))
                    else 0.5 * _RING_EPS * (abs(w10_v) + abs(w00_v))
                )
                e_w1 = (
                    float(abs(Fraction(dw1_v) - fw1_v))
                    if (fw1_v is not None and math.isfinite(dw1_v))
                    else 0.5 * _RING_EPS * (abs(w11_v) + abs(w01_v))
                )
                if couple:
                    e_l0 = (
                        float(abs(Fraction(dl0_v) - fl0_v))
                        if (fl0_v is not None and math.isfinite(dl0_v))
                        else 0.5 * _RING_EPS * (abs(l1_0_v) + abs(l0_0_v))
                    )
                    e_l1 = (
                        float(abs(Fraction(dl1_v) - fl1_v))
                        if (fl1_v is not None and math.isfinite(dl1_v))
                        else 0.5 * _RING_EPS * (abs(l1_1_v) + abs(l0_1_v))
                    )
                else:
                    e_l0 = 0.0
                    e_l1 = 0.0
                max_base_mag = abs(dw0_v) + abs(dw1_v) * ms_f
                max_gap_mag = max_base_mag + (max(abs(dl0_v), abs(dl1_v)) if couple else 0.0)
                base_err_max = e_w0 + e_w1 * ms_f + _RING_EPS * abs(dw0_v) + 1.5 * _RING_EPS * abs(
                    dw1_v
                ) * ms_f
                gap0_err_max = base_err_max + (
                    (e_l0 + 0.5 * _RING_EPS * abs(dl0_v)) if couple else 0.0
                )
                gap1_err_max = base_err_max + (
                    (e_l1 + 0.5 * _RING_EPS * abs(dl1_v)) if couple else 0.0
                )
                eta0_max = (
                    0.5 * _RING_EPS * (max_base_mag + abs(dl0_v))
                    if (couple and dl0_v != 0.0)
                    else 0.0
                )
                eta1_max = (
                    0.5 * _RING_EPS * (max_base_mag + abs(dl1_v))
                    if (couple and dl1_v != 0.0)
                    else 0.0
                )
                sum_err_max = (
                    2.0 * _RING_EPS * (max_gap_mag + max_q_abs)
                    if (dl0_v != dl1_v or max_q_abs > 0.0)
                    else 0.0
                )
                cyc_err_max = eta0_max + eta1_max + sum_err_max
                abs_safe = (
                    math.isfinite(gap0_err_max)
                    and math.isfinite(gap1_err_max)
                    and math.isfinite(cyc_err_max)
                    and math.isfinite(alg_res)
                    and max(gap0_err_max, gap1_err_max) <= 0.5e-10
                    and (cyc_err_max + abs(alg_res)) <= 0.5e-10
                )
                pure_slope_safe = (
                    not abs_safe
                    and dw0_v == 0.0
                    and e_w0 == 0.0
                    and dl0_v == 0.0
                    and dl1_v == 0.0
                    and e_l0 == 0.0
                    and e_l1 == 0.0
                    and math.isfinite(dw1_v)
                    and math.isfinite(e_w1)
                    and e_w1 <= 1.0e-13 * abs(dw1_v)
                    and math.isfinite(cyc_err_max)
                    and math.isfinite(alg_res)
                    and (cyc_err_max + abs(alg_res)) <= 0.5e-10
                )
                if abs_safe or pure_slope_safe:
                    if max_sites >= 2:
                        return (0, 1, max_sites), False
                    return ((0, max_sites) if max_sites > 0 else (0,)), False
                if dw1_v == 0.0 and (fw1_v == 0 if fw1_v is not None else w11_v == w01_v):
                    return (0,), False
                if max_sites <= _RING_EXHAUSTIVE_MAX_MS:
                    return tuple(range(max_sites + 1)), False

                pts: set[int] = {0, 1, 2, max_sites - 1, max_sites}
                if math.isfinite(dw0_v) and math.isfinite(dw1_v) and dw1_v != 0.0:
                    for off_v in (0.0, dl0_v, dl1_v):
                        if not math.isfinite(off_v):
                            continue
                        num = -(dw0_v + off_v)
                        if not math.isfinite(num):
                            continue
                        k_star = num / dw1_v
                        if math.isfinite(k_star) and -2.0 <= k_star <= ms_f + 2.0:
                            kf_i = math.floor(k_star)
                            kc_i = math.ceil(k_star)
                            for cand in (kf_i - 1, kf_i, kc_i, kc_i + 1):
                                if 0 <= cand <= max_sites:
                                    pts.add(cand)
                    if fw0_v is not None and fw1_v is not None and fw1_v != 0:
                        fl_cands = (fl0_v, fl1_v) if couple else (Fraction(0),)
                        for fl_x in fl_cands:
                            if fl_x is None:
                                continue
                            k_q = -(fw0_v + fl_x) / fw1_v
                            if -2 <= k_q <= max_sites + 2:
                                kf_i = math.floor(k_q)
                                kc_i = math.ceil(k_q)
                                for cand in (kf_i - 1, kf_i, kc_i, kc_i + 1):
                                    if 0 <= cand <= max_sites:
                                        pts.add(cand)
                    max_base = max(abs(dw0_v), abs(dl0_v), abs(dl1_v))
                    if math.isfinite(max_base) and max_base > 0.0:
                        k_half = 0.5 * math.ulp(max_base) / abs(dw1_v)
                        if math.isfinite(k_half) and 0.0 <= k_half <= ms_f + 2.0:
                            kf_i = math.floor(k_half)
                            kc_i = math.ceil(k_half)
                            for cand in (kf_i - 1, kf_i, kc_i, kc_i + 1):
                                if 0 <= cand <= max_sites:
                                    pts.add(cand)
                return tuple(sorted(pts)), True

            if self.switch_table_mode == "conformational":
                rw_ok = (
                    self.ring_weight_table.shape == exp_tbl_shape
                    and bool(np.all(np.isfinite(self.ring_weight_table)))
                )
                for sh in range(ns):
                    for n_occ in range(ms + 1):
                        kf_s = [0.0, 0.0]
                        kr_s = [0.0, 0.0]
                        l0_s = [0.0, 0.0]
                        l1_s = [0.0, 0.0]
                        for conf_s in (0, 1):
                            kf = float(self.switch_rate_table[sh, n_occ, conf_s, 0])
                            kr = float(self.switch_rate_table[sh, n_occ, conf_s, 1])
                            l0 = float(self.switch_log_table[sh, n_occ, conf_s, 0])
                            l1 = float(self.switch_log_table[sh, n_occ, conf_s, 1])
                            kf_s[conf_s] = kf
                            kr_s[conf_s] = kr
                            l0_s[conf_s] = l0
                            l1_s[conf_s] = l1
                            dL = l1 - l0
                            if kf > 0.0 and kr > 0.0:
                                exp_dL = _safe_log_ratio(kf, kr)
                                if not math.isfinite(dL) or abs(dL - exp_dL) > 1.0e-10:
                                    errors.append(
                                        f"SwitchRingSpec conformational switch_log_table"
                                        f"[{sh},{n_occ},{conf_s},1]-[...,0]={dL:.12f} "
                                        f"disagrees with ln(k_entry/k_exit)={exp_dL:.12f}"
                                    )
                                    rec_errs += 1
                                cyc2 = (l1 - l0) + (l0 - l1)
                                if not math.isfinite(cyc2) or abs(cyc2) > 1.0e-10:
                                    errors.append(
                                        f"SwitchRingSpec fixed-conformation 0->1->0 cycle heat "
                                        f"at ({sh},{n_occ},{conf_s}) is non-zero: {cyc2:.3e} k_B T"
                                    )
                                    rec_errs += 1
                            elif (kf > 0.0) != (kr > 0.0):
                                errors.append(
                                    f"SwitchRingSpec.switch_rate_table[{sh},{n_occ},{conf_s}] "
                                    f"has one-sided zero rate (k_entry={kf!r}, k_exit={kr!r}), "
                                    "violating microscopic reversibility"
                                )
                                rec_errs += 1
                            else:
                                if not math.isfinite(dL) or abs(dL) > 1.0e-10:
                                    errors.append(
                                        f"SwitchRingSpec conformational switch_log_table "
                                        f"difference at ({sh},{n_occ},{conf_s}) must be 0.0 when "
                                        f"both transition rates are 0.0, got {dL!r}"
                                    )
                                    rec_errs += 1
                        # Mixed 4-state cycle (0,0)->(1,0)->(1,1)->(0,1)->(0,0)
                        if rw_ok and rec_errs < 8:
                            w00 = float(self.ring_weight_table[sh, n_occ, 0, 0])
                            w01 = float(self.ring_weight_table[sh, n_occ, 0, 1])
                            w10 = float(self.ring_weight_table[sh, n_occ, 1, 0])
                            w11 = float(self.ring_weight_table[sh, n_occ, 1, 1])
                            couple_dir = bool(self.refresh_couple_direction_log)
                            q2_kT = l1_s[1] - l0_s[1]
                            q4_kT = l0_s[0] - l1_s[0]
                            all_pos = (
                                kf_s[0] > 0.0
                                and kr_s[0] > 0.0
                                and kf_s[1] > 0.0
                                and kr_s[1] > 0.0
                            )
                            kin2_kT = _safe_log_ratio(kf_s[1], kr_s[1]) if all_pos else 0.0
                            kin4_kT = _safe_log_ratio(kr_s[0], kf_s[0]) if all_pos else 0.0
                            dw0 = w10 - w00
                            dw1 = w11 - w01
                            dl0 = (l0_s[1] - l0_s[0]) if couple_dir else 0.0
                            dl1 = (l1_s[1] - l1_s[0]) if couple_dir else 0.0
                            # 1. Exact weight-free algebraic 4-state closure (immune to large W)
                            alg_cyc4 = _safe_fsum((dl0, q2_kT, -dl1, q4_kT))
                            alg_kin4 = (
                                _safe_fsum((dl0, kin2_kT, -dl1, kin4_kT)) if all_pos else 0.0
                            )
                            alg_failed = False
                            if not math.isfinite(alg_cyc4) or abs(alg_cyc4) > 1.0e-10:
                                errors.append(
                                    f"SwitchRingSpec mixed 4-state cycle heat at "
                                    f"({sh},{n_occ}) fails closure: {alg_cyc4:.3e} k_B T"
                                )
                                rec_errs += 1
                                alg_failed = True
                            elif all_pos and (
                                not math.isfinite(alg_kin4) or abs(alg_kin4) > 1.0e-10
                            ):
                                errors.append(
                                    f"SwitchRingSpec mixed 4-state kinetic cycle at "
                                    f"({sh},{n_occ}) fails closure: {alg_kin4:.3e} k_B T"
                                )
                                rec_errs += 1
                                alg_failed = True
                            # 2. Runtime-rounded redraw gaps across all reachable integer k
                            if not alg_failed:
                                max_mag = max(
                                    abs(w00),
                                    abs(w10),
                                    abs(w01) * float(ms),
                                    abs(w11) * float(ms),
                                    abs(l0_s[0]),
                                    abs(l0_s[1]),
                                    abs(l1_s[0]),
                                    abs(l1_s[1]),
                                )
                                use_frac = (not math.isfinite(max_mag)) or max_mag > 1.0e2
                                fw0 = (Fraction(w10) - Fraction(w00)) if use_frac else None
                                fw1 = (Fraction(w11) - Fraction(w01)) if use_frac else None
                                fl0 = (
                                    (Fraction(l0_s[1]) - Fraction(l0_s[0]))
                                    if (use_frac and couple_dir)
                                    else None
                                )
                                fl1 = (
                                    (Fraction(l1_s[1]) - Fraction(l1_s[0]))
                                    if (use_frac and couple_dir)
                                    else None
                                )
                                alg_worst = max(abs(alg_cyc4), abs(alg_kin4))
                                max_q_c = max(
                                    abs(q2_kT), abs(q4_kT), abs(kin2_kT), abs(kin4_kT)
                                )
                                k_samples_row, need_cons_refuse = _plan_ring_k_audit(
                                    ms, w00, w01, w10, w11,
                                    l0_s[0], l0_s[1], l1_s[0], l1_s[1],
                                    dw0, dw1, dl0, dl1,
                                    couple=couple_dir, alg_res=alg_worst,
                                    max_q_abs=max_q_c,
                                    fw0_v=fw0, fw1_v=fw1, fl0_v=fl0, fl1_v=fl1,
                                )
                                row_failed = False
                                for k_val in k_samples_row:
                                    kf_b = float(k_val)
                                    base_d = dw0 + (dw1 * kf_b)
                                    gap0_rt = base_d + dl0
                                    gap1_rt = base_d + dl1
                                    q1_kT = gap0_rt
                                    q3_kT = -gap1_rt
                                    gap0_ex = _gap_exact_f64(
                                        w00, w01, w10, w11, l0_s[0], l0_s[1], k_val,
                                        couple=couple_dir, use_frac=use_frac,
                                        fw0_v=fw0, fw1_v=fw1, fl_v=fl0,
                                    )
                                    gap1_ex = _gap_exact_f64(
                                        w00, w01, w10, w11, l1_s[0], l1_s[1], k_val,
                                        couple=couple_dir, use_frac=use_frac,
                                        fw0_v=fw0, fw1_v=fw1, fl_v=fl1,
                                    )
                                    g0_tol = (
                                        max(1.0e-10, 1.0e-12 * abs(gap0_ex))
                                        if math.isfinite(gap0_ex)
                                        else 1.0e-10
                                    )
                                    g1_tol = (
                                        max(1.0e-10, 1.0e-12 * abs(gap1_ex))
                                        if math.isfinite(gap1_ex)
                                        else 1.0e-10
                                    )
                                    if (
                                        not math.isfinite(gap0_rt)
                                        or not math.isfinite(gap0_ex)
                                        or abs(gap0_rt - gap0_ex) > g0_tol
                                        or not math.isfinite(gap1_rt)
                                        or not math.isfinite(gap1_ex)
                                        or abs(gap1_rt - gap1_ex) > g1_tol
                                    ):
                                        g_err0 = (
                                            abs(gap0_rt - gap0_ex)
                                            if math.isfinite(gap0_rt) and math.isfinite(gap0_ex)
                                            else math.nan
                                        )
                                        g_err1 = (
                                            abs(gap1_rt - gap1_ex)
                                            if math.isfinite(gap1_rt) and math.isfinite(gap1_ex)
                                            else math.nan
                                        )
                                        errors.append(
                                            f"SwitchRingSpec redraw gap precision loss at "
                                            f"({sh},{n_occ},k={k_val}): |err_d0|={g_err0:.3e}, "
                                            f"|err_d1|={g_err1:.3e} k_B T"
                                        )
                                        rec_errs += 1
                                        row_failed = True
                                        break
                                    cyc4 = q1_kT + q2_kT + q3_kT + q4_kT
                                    check_exact = (
                                        math.isfinite(q1_kT)
                                        and math.isfinite(q3_kT)
                                        and (abs(q1_kT) <= 1000.0 or abs(q3_kT) <= 1000.0)
                                    )
                                    cyc4_ex = (
                                        _safe_fsum((q1_kT, q2_kT, q3_kT, q4_kT))
                                        if check_exact
                                        else cyc4
                                    )
                                    if (
                                        not math.isfinite(base_d)
                                        or not math.isfinite(q1_kT)
                                        or not math.isfinite(q3_kT)
                                        or not math.isfinite(cyc4)
                                        or abs(cyc4) > 1.0e-10
                                        or not math.isfinite(cyc4_ex)
                                        or abs(cyc4_ex) > 1.0e-10
                                    ):
                                        rep_err = (
                                            cyc4_ex
                                            if (
                                                not math.isfinite(cyc4_ex)
                                                or abs(cyc4_ex) > abs(cyc4)
                                            )
                                            else cyc4
                                        )
                                        errors.append(
                                            f"SwitchRingSpec mixed 4-state cycle heat at "
                                            f"({sh},{n_occ},k={k_val}) fails closure: "
                                            f"{rep_err:.3e} k_B T"
                                        )
                                        rec_errs += 1
                                        row_failed = True
                                        break
                                    if all_pos:
                                        kin_cyc4 = q1_kT + kin2_kT + q3_kT + kin4_kT
                                        kin_ex = (
                                            _safe_fsum((q1_kT, kin2_kT, q3_kT, kin4_kT))
                                            if check_exact
                                            else kin_cyc4
                                        )
                                        if (
                                            not math.isfinite(kin_cyc4)
                                            or abs(kin_cyc4) > 1.0e-10
                                            or not math.isfinite(kin_ex)
                                            or abs(kin_ex) > 1.0e-10
                                        ):
                                            rep_k = (
                                                kin_ex
                                                if (
                                                    not math.isfinite(kin_ex)
                                                    or abs(kin_ex) > abs(kin_cyc4)
                                                )
                                                else kin_cyc4
                                            )
                                            errors.append(
                                                f"SwitchRingSpec mixed 4-state kinetic cycle at "
                                                f"({sh},{n_occ},k={k_val}) fails closure: "
                                                f"{rep_k:.3e} k_B T"
                                            )
                                            rec_errs += 1
                                            row_failed = True
                                            break
                                if not row_failed and need_cons_refuse:
                                    errors.append(
                                        f"SwitchRingSpec redraw gap rounding cannot be certified "
                                        f"across all k in [0, {ms}] at ({sh},{n_occ}): extreme "
                                        "scale with non-zero slope"
                                    )
                                    rec_errs += 1
                        if rec_errs >= 8:
                            break
                    if rec_errs >= 8:
                        break
            else:
                is_boltz = self.refresh_transition_mode == "boltzmann_ring_flip"
                rw_ok = (
                    is_boltz
                    and self.ring_weight_table.shape == exp_tbl_shape
                    and bool(np.all(np.isfinite(self.ring_weight_table)))
                )
                couple_dir = bool(self.refresh_couple_direction_log)
                for sh in range(ns):
                    for n_occ in range(ms + 1):
                        kf = float(self.switch_rate_table[sh, n_occ, 0, 0])
                        kr = float(self.switch_rate_table[sh, n_occ, 1, 1])
                        log_en = float(self.switch_log_table[sh, n_occ, 0, 0])
                        log_ex = float(self.switch_log_table[sh, n_occ, 1, 1])
                        if kf > 0.0 and kr > 0.0:
                            exp_en = _safe_log_ratio(kr, kf)
                            exp_ex = _safe_log_ratio(kf, kr)
                            cyc_sum = (-log_en) + (-log_ex)
                            if abs(log_en - exp_en) > 1.0e-10:
                                errors.append(
                                    f"SwitchRingSpec.switch_log_table[{sh},{n_occ},0,0]="
                                    f"{log_en:.12f} disagrees with ln(k_exit/k_entry)="
                                    f"{exp_en:.12f}"
                                )
                                rec_errs += 1
                            if abs(log_ex - exp_ex) > 1.0e-10:
                                errors.append(
                                    f"SwitchRingSpec.switch_log_table[{sh},{n_occ},1,1]="
                                    f"{log_ex:.12f} disagrees with ln(k_entry/k_exit)="
                                    f"{exp_ex:.12f}"
                                )
                                rec_errs += 1
                            if abs(cyc_sum) > 1.0e-10:
                                errors.append(
                                    f"SwitchRingSpec closed 0->1->0 cycle heat at ({sh},{n_occ}) "
                                    f"is non-zero: (-log_entry - log_exit)={cyc_sum:.3e} k_B T"
                                )
                                rec_errs += 1
                        elif (kf > 0.0) != (kr > 0.0):
                            errors.append(
                                f"SwitchRingSpec.switch_rate_table[{sh},{n_occ}] has one-sided "
                                f"zero rate (k_entry={kf!r}, k_exit={kr!r}), violating microscopic "
                                "reversibility"
                            )
                            rec_errs += 1
                        else:
                            if log_en != 0.0 or log_ex != 0.0:
                                errors.append(
                                    f"SwitchRingSpec.switch_log_table[{sh},{n_occ}] must be 0.0 "
                                    "when both transition rates are 0.0, "
                                    f"got ({log_en!r}, {log_ex!r})"
                                )
                                rec_errs += 1
                        # Legacy DIRECTION + boltzmann_ring_flip mixed 4-state cycle closure:
                        # Coupled redraw reads off-diagonal L[1,0] (at d=0) and L[0,1] (at d=1),
                        # so closed cycle (0,0)->(1,0)->(1,1)->(0,1)->(0,0) has exact algebraic
                        # forward heat s - 2t = L[1,0] + L[0,1] - 2*(L[0,0] + L[1,1]) and kinetic
                        # residual s - t = L[1,0] + L[0,1] - (L[0,0] + L[1,1]) (immune to large W).
                        if is_boltz and rec_errs < 8:
                            l01 = float(self.switch_log_table[sh, n_occ, 0, 1])
                            l10 = float(self.switch_log_table[sh, n_occ, 1, 0])
                            dl0 = (l10 - log_en) if couple_dir else 0.0
                            dl1 = (log_ex - l01) if couple_dir else 0.0
                            q2_kT = -log_en
                            q4_kT = -log_ex
                            both_pos = kf > 0.0 and kr > 0.0
                            kin2_kT = _safe_log_ratio(kf, kr) if both_pos else 0.0
                            kin4_kT = _safe_log_ratio(kr, kf) if both_pos else 0.0
                            dir_alg_failed = False
                            dir_alg_worst = abs(_safe_fsum((q2_kT, q4_kT)))
                            if couple_dir:
                                off_sum = _safe_fsum((l10, l01))
                                alg_fwd_heat = _safe_fsum(
                                    (l10, l01, -2.0 * log_en, -2.0 * log_ex)
                                )
                                dl_fwd_heat = _safe_fsum((dl0, q2_kT, -dl1, q4_kT))
                                alg_kin = (
                                    _safe_fsum(
                                        (l10, l01, -log_en, -log_ex, kin2_kT, kin4_kT)
                                    )
                                    if both_pos
                                    else 0.0
                                )
                                dl_kin = (
                                    _safe_fsum((dl0, kin2_kT, -dl1, kin4_kT))
                                    if both_pos
                                    else 0.0
                                )
                                dir_alg_worst = max(
                                    abs(off_sum),
                                    abs(alg_fwd_heat),
                                    abs(dl_fwd_heat),
                                    abs(alg_kin),
                                    abs(dl_kin),
                                )
                                if not math.isfinite(off_sum) or abs(off_sum) > 1.0e-10:
                                    errors.append(
                                        f"SwitchRingSpec direction-mode coupled redraw "
                                        f"off-diagonal switch_log_table[{sh},{n_occ}] fails "
                                        f"4-state cycle closure: L[1,0]+L[0,1]={off_sum:.3e} k_B T "
                                        f"(L[1,0]={l10!r}, L[0,1]={l01!r})"
                                    )
                                    rec_errs += 1
                                    dir_alg_failed = True
                                elif (
                                    not math.isfinite(alg_fwd_heat)
                                    or abs(alg_fwd_heat) > 1.0e-10
                                    or not math.isfinite(dl_fwd_heat)
                                    or abs(dl_fwd_heat) > 1.0e-10
                                ):
                                    rep_h = (
                                        alg_fwd_heat
                                        if (
                                            not math.isfinite(alg_fwd_heat)
                                            or abs(alg_fwd_heat) >= abs(dl_fwd_heat)
                                        )
                                        else dl_fwd_heat
                                    )
                                    errors.append(
                                        f"SwitchRingSpec direction-mode mixed 4-state cycle "
                                        f"heat at ({sh},{n_occ}) fails closure: "
                                        f"{rep_h:.3e} k_B T"
                                    )
                                    rec_errs += 1
                                    dir_alg_failed = True
                                elif both_pos and (
                                    not math.isfinite(alg_kin)
                                    or abs(alg_kin) > 1.0e-10
                                    or not math.isfinite(dl_kin)
                                    or abs(dl_kin) > 1.0e-10
                                ):
                                    rep_dk = (
                                        alg_kin
                                        if (
                                            not math.isfinite(alg_kin)
                                            or abs(alg_kin) >= abs(dl_kin)
                                        )
                                        else dl_kin
                                    )
                                    errors.append(
                                        f"SwitchRingSpec direction-mode mixed 4-state "
                                        f"kinetic cycle at ({sh},{n_occ}) fails closure: "
                                        f"{rep_dk:.3e} k_B T"
                                    )
                                    rec_errs += 1
                                    dir_alg_failed = True
                            if not dir_alg_failed and rw_ok:
                                w00 = float(self.ring_weight_table[sh, n_occ, 0, 0])
                                w01 = float(self.ring_weight_table[sh, n_occ, 0, 1])
                                w10 = float(self.ring_weight_table[sh, n_occ, 1, 0])
                                w11 = float(self.ring_weight_table[sh, n_occ, 1, 1])
                                dw0 = w10 - w00
                                dw1 = w11 - w01
                                max_mag = max(
                                    abs(w00),
                                    abs(w10),
                                    abs(w01) * float(ms),
                                    abs(w11) * float(ms),
                                    abs(log_en),
                                    abs(l10),
                                    abs(l01),
                                    abs(log_ex),
                                )
                                use_frac = (not math.isfinite(max_mag)) or max_mag > 1.0e2
                                fw0 = (Fraction(w10) - Fraction(w00)) if use_frac else None
                                fw1 = (Fraction(w11) - Fraction(w01)) if use_frac else None
                                fl0 = (
                                    (Fraction(l10) - Fraction(log_en))
                                    if (use_frac and couple_dir)
                                    else None
                                )
                                fl1 = (
                                    (Fraction(log_ex) - Fraction(l01))
                                    if (use_frac and couple_dir)
                                    else None
                                )
                                max_q_d = max(
                                    abs(q2_kT), abs(q4_kT), abs(kin2_kT), abs(kin4_kT)
                                )
                                k_samples_row, need_cons_refuse = _plan_ring_k_audit(
                                    ms, w00, w01, w10, w11,
                                    log_en, l10, l01, log_ex,
                                    dw0, dw1, dl0, dl1,
                                    couple=couple_dir, alg_res=dir_alg_worst,
                                    max_q_abs=max_q_d,
                                    fw0_v=fw0, fw1_v=fw1, fl0_v=fl0, fl1_v=fl1,
                                )
                                row_failed = False
                                for k_val in k_samples_row:
                                    base_d = dw0 + (dw1 * float(k_val))
                                    gap0_rt = base_d + dl0
                                    gap1_rt = base_d + dl1
                                    q1_kT = gap0_rt
                                    q3_kT = -gap1_rt
                                    gap0_ex = _gap_exact_f64(
                                        w00, w01, w10, w11, log_en, l10, k_val,
                                        couple=couple_dir, use_frac=use_frac,
                                        fw0_v=fw0, fw1_v=fw1, fl_v=fl0,
                                    )
                                    gap1_ex = _gap_exact_f64(
                                        w00, w01, w10, w11, l01, log_ex, k_val,
                                        couple=couple_dir, use_frac=use_frac,
                                        fw0_v=fw0, fw1_v=fw1, fl_v=fl1,
                                    )
                                    g0_tol = (
                                        max(1.0e-10, 1.0e-12 * abs(gap0_ex))
                                        if math.isfinite(gap0_ex)
                                        else 1.0e-10
                                    )
                                    g1_tol = (
                                        max(1.0e-10, 1.0e-12 * abs(gap1_ex))
                                        if math.isfinite(gap1_ex)
                                        else 1.0e-10
                                    )
                                    if (
                                        not math.isfinite(gap0_rt)
                                        or not math.isfinite(gap0_ex)
                                        or abs(gap0_rt - gap0_ex) > g0_tol
                                        or not math.isfinite(gap1_rt)
                                        or not math.isfinite(gap1_ex)
                                        or abs(gap1_rt - gap1_ex) > g1_tol
                                    ):
                                        g_err0 = (
                                            abs(gap0_rt - gap0_ex)
                                            if math.isfinite(gap0_rt) and math.isfinite(gap0_ex)
                                            else math.nan
                                        )
                                        g_err1 = (
                                            abs(gap1_rt - gap1_ex)
                                            if math.isfinite(gap1_rt) and math.isfinite(gap1_ex)
                                            else math.nan
                                        )
                                        errors.append(
                                            f"SwitchRingSpec direction-mode redraw gap precision "
                                            f"loss at ({sh},{n_occ},k={k_val}): "
                                            f"|err_d0|={g_err0:.3e}, |err_d1|={g_err1:.3e} k_B T"
                                        )
                                        rec_errs += 1
                                        row_failed = True
                                        break
                                    cyc4 = q1_kT + q2_kT + q3_kT + q4_kT
                                    check_exact = (
                                        math.isfinite(q1_kT)
                                        and math.isfinite(q3_kT)
                                        and (abs(q1_kT) <= 1000.0 or abs(q3_kT) <= 1000.0)
                                    )
                                    cyc4_ex = (
                                        _safe_fsum((q1_kT, q2_kT, q3_kT, q4_kT))
                                        if check_exact
                                        else cyc4
                                    )
                                    if (
                                        not math.isfinite(base_d)
                                        or not math.isfinite(q1_kT)
                                        or not math.isfinite(q3_kT)
                                        or not math.isfinite(cyc4)
                                        or abs(cyc4) > 1.0e-10
                                        or not math.isfinite(cyc4_ex)
                                        or abs(cyc4_ex) > 1.0e-10
                                    ):
                                        rep_err = (
                                            cyc4_ex
                                            if (
                                                not math.isfinite(cyc4_ex)
                                                or abs(cyc4_ex) > abs(cyc4)
                                            )
                                            else cyc4
                                        )
                                        errors.append(
                                            f"SwitchRingSpec direction-mode mixed 4-state cycle "
                                            f"heat at ({sh},{n_occ},k={k_val}) fails closure: "
                                            f"{rep_err:.3e} k_B T"
                                        )
                                        rec_errs += 1
                                        row_failed = True
                                        break
                                    if both_pos:
                                        kin_cyc4 = q1_kT + kin2_kT + q3_kT + kin4_kT
                                        kin_ex = (
                                            _safe_fsum((q1_kT, kin2_kT, q3_kT, kin4_kT))
                                            if check_exact
                                            else kin_cyc4
                                        )
                                        if (
                                            not math.isfinite(kin_cyc4)
                                            or abs(kin_cyc4) > 1.0e-10
                                            or not math.isfinite(kin_ex)
                                            or abs(kin_ex) > 1.0e-10
                                        ):
                                            rep_k = (
                                                kin_ex
                                                if (
                                                    not math.isfinite(kin_ex)
                                                    or abs(kin_ex) > abs(kin_cyc4)
                                                )
                                                else kin_cyc4
                                            )
                                            errors.append(
                                                f"SwitchRingSpec direction-mode mixed 4-state "
                                                f"kinetic cycle at ({sh},{n_occ},k={k_val}) "
                                                f"fails closure: {rep_k:.3e} k_B T"
                                            )
                                            rec_errs += 1
                                            row_failed = True
                                            break
                                if not row_failed and need_cons_refuse:
                                    errors.append(
                                        f"SwitchRingSpec direction-mode redraw gap rounding "
                                        f"cannot be certified across all k in [0, {ms}] at "
                                        f"({sh},{n_occ}): extreme scale with non-zero slope"
                                    )
                                    rec_errs += 1
                        if rec_errs >= 8:
                            break
                    if rec_errs >= 8:
                        break

        # Validate optional thinned_channel_mask
        if self.thinned_channel_mask is not None:
            tm = self.thinned_channel_mask
            if not isinstance(tm, np.ndarray) or tm.ndim != 1 or tm.dtype != np.uint8:
                errors.append(
                    "SwitchRingSpec.thinned_channel_mask must be a 1D uint8 ndarray or None"
                )
            elif tm.size == 0:
                errors.append("SwitchRingSpec.thinned_channel_mask must be non-empty when set")
            elif not np.all((tm == 0) | (tm == 1)):
                errors.append("SwitchRingSpec.thinned_channel_mask entries must be in {0, 1}")

        # Validate support limits
        if not (
            _is_real_number(self.local_support_limit)
            and math.isfinite(float(self.local_support_limit))
            and float(self.local_support_limit) > 0.0
        ):
            errors.append(
                f"SwitchRingSpec.local_support_limit must be finite and > 0.0, "
                f"got {self.local_support_limit!r}"
            )
        if not (
            _is_real_number(self.reverse_support_limit)
            and math.isfinite(float(self.reverse_support_limit))
            and float(self.reverse_support_limit) > 0.0
        ):
            errors.append(
                f"SwitchRingSpec.reverse_support_limit must be finite and > 0.0, "
                f"got {self.reverse_support_limit!r}"
            )

        # Validate PRNG counter channel separation against Hook C jump channels
        if not _is_strict_int(self.refresh_prng_channel_base) or int(
            self.refresh_prng_channel_base
        ) < 0:
            errors.append(
                f"SwitchRingSpec.refresh_prng_channel_base must be a non-negative integer, "
                f"got {self.refresh_prng_channel_base!r}"
            )
        else:
            ch_base = int(self.refresh_prng_channel_base)
            if _is_strict_int(n_jump_channels) and int(n_jump_channels) > 0:
                if (
                    not _is_strict_int(jump_prng_channel_offset)
                    or int(jump_prng_channel_offset) < 0
                ):
                    errors.append(
                        f"Hook C jump_prng_channel_offset must be a non-negative integer, "
                        f"got {jump_prng_channel_offset!r}"
                    )
                else:
                    j_off = int(jump_prng_channel_offset)
                    j_end = j_off + int(n_jump_channels)
                    if ch_base < j_end:
                        errors.append(
                            f"SwitchRingSpec.refresh_prng_channel_base={ch_base} must be >= "
                            f"Hook C jump channel upper bound {j_end} "
                            f"(prng_channel_offset={j_off} + "
                            f"n_jump_channels={int(n_jump_channels)}) to avoid PRNG collision"
                        )
            if _is_strict_int(n_ring_jump_channels) and int(n_ring_jump_channels) > 0:
                if ring_jump_prng_channel_offset is None:
                    j_off_eff = (
                        int(jump_prng_channel_offset)
                        if _is_strict_int(jump_prng_channel_offset)
                        else 0
                    )
                    n_j_eff = int(n_jump_channels) if _is_strict_int(n_jump_channels) else 0
                    r_off = j_off_eff + n_j_eff
                elif (
                    not _is_strict_int(ring_jump_prng_channel_offset)
                    or int(ring_jump_prng_channel_offset) < 0
                ):
                    errors.append(
                        f"Cooperative ring jump prng_channel_offset must be a non-negative "
                        f"integer, got {ring_jump_prng_channel_offset!r}"
                    )
                    r_off = -1
                else:
                    r_off = int(ring_jump_prng_channel_offset)
                if r_off >= 0:
                    r_end = r_off + 2 * int(n_ring_jump_channels)
                    if ch_base < r_end:
                        errors.append(
                            f"SwitchRingSpec.refresh_prng_channel_base={ch_base} must be >= "
                            f"cooperative ring-jump PRNG upper bound {r_end} "
                            f"(ring_off={r_off} + 2*{int(n_ring_jump_channels)}) to avoid "
                            "PRNG collision"
                        )
            if ns_ok and mref_ok and ch_base + 2 * total_streams > 0x100000000:
                errors.append(
                    "SwitchRingSpec.refresh_prng_channel_base + 2 * total_refresh_streams "
                    "exceeds uint32 channel space"
                )

        # Validate initial_ring_states
        if not isinstance(self.initial_ring_states, (tuple, list)):
            errors.append("SwitchRingSpec.initial_ring_states must be a tuple of ints in {0, 1}")
        else:
            if ns_ok and len(self.initial_ring_states) != ns:
                errors.append(
                    f"SwitchRingSpec.initial_ring_states length {len(self.initial_ring_states)} "
                    f"!= n_shafts ({ns})"
                )
            for idx_s, st_v in enumerate(self.initial_ring_states):
                if not _is_strict_int(st_v) or int(st_v) not in (0, 1):
                    errors.append(
                        f"SwitchRingSpec.initial_ring_states[{idx_s}]={st_v!r} must be 0 or 1"
                    )

        # Validate optional refresh_step_deltas
        if self.refresh_step_deltas is not None:
            if not isinstance(self.refresh_step_deltas, (tuple, list)):
                errors.append(
                    "SwitchRingSpec.refresh_step_deltas must be a tuple of ints in {-1, 0, +1} "
                    "or None"
                )
            else:
                if mref_ok and len(self.refresh_step_deltas) != mref:
                    errors.append(
                        f"SwitchRingSpec.refresh_step_deltas length "
                        f"{len(self.refresh_step_deltas)} != refresh_streams_per_shaft ({mref})"
                    )
                for idx_d, dv in enumerate(self.refresh_step_deltas):
                    if not _is_strict_int(dv) or int(dv) not in (-1, 0, 1):
                        errors.append(
                            f"SwitchRingSpec.refresh_step_deltas[{idx_d}]={dv!r} "
                            "must be an int in {-1, 0, +1}"
                        )

        # Optional ring-species block bounds validation when graph coordinates are supplied
        if ring_first is not None and n_internal is not None:
            needs_ring_block = (
                self.ring_occupancy_mode == "complement_empty"
                or self.refresh_transition_mode == "occupancy_step"
            )
            if needs_ring_block:
                if (
                    not _is_strict_int(ring_first)
                    or not _is_strict_int(n_internal)
                    or int(ring_first) < 0
                    or (ns_ok and int(ring_first) + 3 * ns > int(n_internal))
                ):
                    errors.append(
                        f"SwitchRingSpec mode ({self.ring_occupancy_mode!r}, "
                        f"{self.refresh_transition_mode!r}) requires ring_first >= 0 and "
                        f"ring_first + 3 * n_shafts <= n_internal, got ring_first={ring_first!r}, "
                        f"n_shafts={ns}, n_internal={n_internal!r}"
                    )

        return tuple(errors)

    def to_dict(
        self,
        *,
        sidecar_dir: Path | str | None = None,
        save_external: bool = True,
        table_prefix: str = "switch_rings",
    ) -> dict[str, Any]:
        """Serialize to JSON-compatible dict, writing lookup tables as ``.npy`` sidecars."""
        rw_ref = serialize_table_ref(
            self.ring_weight_table,
            name=f"{table_prefix}_ring_weight",
            sidecar_dir=sidecar_dir,
            save_external=save_external,
        )
        sr_ref = serialize_table_ref(
            self.switch_rate_table,
            name=f"{table_prefix}_switch_rate",
            sidecar_dir=sidecar_dir,
            save_external=save_external,
        )
        sl_ref = serialize_table_ref(
            self.switch_log_table,
            name=f"{table_prefix}_switch_log",
            sidecar_dir=sidecar_dir,
            save_external=save_external,
        )
        return {
            "n_shafts": int(self.n_shafts),
            "max_ring_sites": int(self.max_ring_sites),
            "refresh_streams_per_shaft": int(self.refresh_streams_per_shaft),
            "refresh_rates_s": self.refresh_rates_s.tolist(),
            "ring_weight_table": rw_ref,
            "switch_rate_table": sr_ref,
            "switch_log_table": sl_ref,
            "tables_sha256": str(self.tables_sha256),
            "entry_bound_rate_s": float(self.entry_bound_rate_s),
            "exit_bound_rate_s": float(self.exit_bound_rate_s),
            "thinned_channel_mask": (
                None if self.thinned_channel_mask is None else self.thinned_channel_mask.tolist()
            ),
            "local_support_limit": float(self.local_support_limit),
            "reverse_support_limit": float(self.reverse_support_limit),
            "refresh_prng_channel_base": int(self.refresh_prng_channel_base),
            "initial_ring_states": [int(s) for s in self.initial_ring_states],
            "ring_occupancy_mode": str(self.ring_occupancy_mode),
            "refresh_transition_mode": str(self.refresh_transition_mode),
            "refresh_couple_direction_log": bool(self.refresh_couple_direction_log),
            "refresh_step_deltas": (
                None
                if self.refresh_step_deltas is None
                else [int(d) for d in self.refresh_step_deltas]
            ),
            "allow_zero_ring_species": bool(self.allow_zero_ring_species),
            "continuous_ring_exchange_disabled": bool(self.continuous_ring_exchange_disabled),
            "switch_table_mode": str(self.switch_table_mode),
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        sidecar_dir: Path | str | None = None,
    ) -> SwitchRingSpec:
        """Deserialize from ``to_dict`` payload and verify combined ``tables_sha256``."""
        if not isinstance(payload, Mapping):
            raise ValueError("SwitchRingSpec payload must be a mapping")
        rw = load_table_ref(
            payload["ring_weight_table"],
            sidecar_dir=sidecar_dir,
            expected_dtype=np.float64,
        )
        sr = load_table_ref(
            payload["switch_rate_table"],
            sidecar_dir=sidecar_dir,
            expected_dtype=np.float64,
        )
        sl = load_table_ref(
            payload["switch_log_table"],
            sidecar_dir=sidecar_dir,
            expected_dtype=np.float64,
        )
        computed_sha = _switch_ring_tables_sha256(rw, sr, sl)
        rec_sha = str(payload.get("tables_sha256", ""))
        if rec_sha and rec_sha.lower() != computed_sha:
            raise ValueError(
                f"SwitchRingSpec tables_sha256 {rec_sha!r} disagrees with "
                f"verified table SHA-256 {computed_sha!r}"
            )
        tm_raw = payload.get("thinned_channel_mask")
        tm_arr = None if tm_raw is None else np.ascontiguousarray(tm_raw, dtype=np.uint8)
        ns = int(payload["n_shafts"])
        init_raw = payload.get("initial_ring_states")
        init_st = (
            tuple(0 for _ in range(ns))
            if init_raw is None
            else tuple(int(s) for s in init_raw)
        )
        ring_occ_raw = payload.get("ring_occupancy_mode", "bound_species")
        if not isinstance(ring_occ_raw, str):
            raise ValueError(
                f"SwitchRingSpec.ring_occupancy_mode must be a str, got {ring_occ_raw!r}"
            )
        ref_mode_raw = payload.get("refresh_transition_mode", "audit_only")
        if not isinstance(ref_mode_raw, str):
            raise ValueError(
                f"SwitchRingSpec.refresh_transition_mode must be a str, got {ref_mode_raw!r}"
            )
        couple_dir_raw = payload.get("refresh_couple_direction_log", True)
        if not isinstance(couple_dir_raw, bool):
            raise ValueError(
                f"SwitchRingSpec.refresh_couple_direction_log must be a bool, "
                f"got {couple_dir_raw!r}"
            )
        deltas_raw = payload.get("refresh_step_deltas")
        deltas_t: tuple[int, ...] | None
        if deltas_raw is None:
            deltas_t = None
        else:
            if isinstance(deltas_raw, (str, bytes)) or not isinstance(deltas_raw, Sequence):
                raise ValueError(
                    "SwitchRingSpec.refresh_step_deltas must be a sequence of ints or None, "
                    f"got {deltas_raw!r}"
                )
            d_list: list[int] = []
            for idx_d, dv in enumerate(deltas_raw):
                if not _is_strict_int(dv):
                    raise ValueError(
                        f"SwitchRingSpec.refresh_step_deltas[{idx_d}] must be a non-bool int, "
                        f"got {dv!r}"
                    )
                d_list.append(int(dv))
            deltas_t = tuple(d_list)
        allow_zero_raw = payload.get("allow_zero_ring_species", False)
        if not isinstance(allow_zero_raw, bool):
            raise ValueError(
                f"SwitchRingSpec.allow_zero_ring_species must be a bool, got {allow_zero_raw!r}"
            )
        disable_exch_raw = payload.get("continuous_ring_exchange_disabled", False)
        if not isinstance(disable_exch_raw, bool):
            raise ValueError(
                f"SwitchRingSpec.continuous_ring_exchange_disabled must be a bool, "
                f"got {disable_exch_raw!r}"
            )
        sw_tbl_raw = payload.get("switch_table_mode", "direction")
        if not isinstance(sw_tbl_raw, str):
            raise ValueError(
                f"SwitchRingSpec.switch_table_mode must be a str, got {sw_tbl_raw!r}"
            )
        return cls(
            n_shafts=ns,
            max_ring_sites=int(payload["max_ring_sites"]),
            refresh_streams_per_shaft=int(payload["refresh_streams_per_shaft"]),
            refresh_rates_s=np.ascontiguousarray(payload["refresh_rates_s"], dtype=np.float64),
            ring_weight_table=rw,
            switch_rate_table=sr,
            switch_log_table=sl,
            tables_sha256=computed_sha,
            entry_bound_rate_s=float(payload["entry_bound_rate_s"]),
            exit_bound_rate_s=float(payload["exit_bound_rate_s"]),
            thinned_channel_mask=tm_arr,
            local_support_limit=float(payload.get("local_support_limit", 0.400)),
            reverse_support_limit=float(payload.get("reverse_support_limit", 1.0e5)),
            refresh_prng_channel_base=int(payload.get("refresh_prng_channel_base", 0)),
            initial_ring_states=init_st,
            ring_occupancy_mode=ring_occ_raw,
            refresh_transition_mode=ref_mode_raw,
            refresh_couple_direction_log=couple_dir_raw,
            refresh_step_deltas=deltas_t,
            allow_zero_ring_species=allow_zero_raw,
            continuous_ring_exchange_disabled=disable_exch_raw,
            switch_table_mode=sw_tbl_raw,
        )


def _validate_direction_tape_1d(tape: Any, label: str = "direction_tape") -> np.ndarray:
    """Strictly validate one per-cell direction tape as 1D int32 with tokens in ``{-1, 0, +1}``."""
    if isinstance(tape, np.ndarray):
        if tape.dtype.kind not in ("i", "u"):
            raise ValueError(
                f"{label} must have integer dtype (rejecting bool/float), got {tape.dtype!r}"
            )
        if tape.ndim != 1:
            raise ValueError(f"{label} must be 1D, got shape {tape.shape}")
        if tape.size > 0:
            bad = (tape != -1) & (tape != 0) & (tape != 1)
            if np.any(bad):
                bad_val = tape[np.flatnonzero(bad)[0]].item()
                raise ValueError(
                    f"{label} tokens must lie strictly in {{-1, 0, +1}}, got {bad_val!r}"
                )
        return np.ascontiguousarray(tape, dtype=np.int32)
    if isinstance(tape, (str, bytes)) or not isinstance(tape, Sequence):
        raise ValueError(
            f"{label} must be a 1D integer array or sequence, got {type(tape).__name__}"
        )
    vals: list[int] = []
    for idx, v in enumerate(tape):
        if not _is_strict_int(v):
            raise ValueError(
                f"{label}[{idx}] must be a non-bool integer in {{-1, 0, +1}}, got {v!r}"
            )
        iv = int(v)
        if iv not in (-1, 0, 1):
            raise ValueError(
                f"{label}[{idx}] must lie strictly in {{-1, 0, +1}}, got {iv!r}"
            )
        vals.append(iv)
    return np.ascontiguousarray(vals, dtype=np.int32)


_VALID_TAPE_EVENT_MODES = ("baseline", "reversible")


def extract_mark_schedule(marks_or_schedule: Any, label: str = "mark_schedule") -> np.ndarray:
    """Extract canonical ``float64 (N, 3)`` schedule ``[time_s, shaft, sign]`` from marks.

    Accepts either a ``(N, 7)`` motor-mark table (columns ``time_s, shaft, token, ...``)
    or an already-extracted ``(N, 3)`` schedule table (columns ``time_s, shaft, sign``).
    Empty arrays normalize to shape ``(0, 3)``.
    """
    arr = np.asarray(marks_or_schedule, dtype=np.float64)
    if arr.size == 0:
        if arr.ndim == 2 and arr.shape[1] in (3, 7):
            return np.zeros((0, 3), dtype=np.float64)
        if arr.ndim == 1:
            return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (3, 7) or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{label} must be a finite 2D array of shape (N, 3) or (N, 7), got {arr.shape}"
        )
    out = np.empty((arr.shape[0], 3), dtype=np.float64)
    out[:, 0] = arr[:, 0]
    sh_col = arr[:, 1]
    shafts = np.trunc(sh_col)
    if (
        not np.all(sh_col == shafts)
        or np.any(shafts < 0.0)
        or np.any(shafts > float(2_147_483_647))
    ):
        raise ValueError(
            f"{label} contains non-exact-integer, negative, or out-of-range shaft indices"
        )
    out[:, 1] = shafts
    toks = arr[:, 2]
    tok_int = np.trunc(toks)
    if (
        not np.all(toks == tok_int)
        or np.any(tok_int == 0.0)
        or np.any(np.abs(tok_int) > float(2_147_483_647))
    ):
        raise ValueError(
            f"{label} contains non-exact-integer, zero, or out-of-range mark token/sign"
        )
    out[:, 2] = np.where(tok_int > 0.0, 1.0, -1.0)
    return np.ascontiguousarray(out, dtype=np.float64)


def mark_schedule_fingerprint(marks_or_schedule: Any) -> str:
    """Return canonical SHA-256 hex digest of an ordered ``(time_s, shaft, sign)`` schedule."""
    sched = extract_mark_schedule(marks_or_schedule)
    h = hashlib.sha256()
    h.update(f"n={sched.shape[0]}".encode("ascii"))
    if sched.shape[0] > 0:
        times_le = np.ascontiguousarray(sched[:, 0], dtype=np.dtype("<f8"))
        shafts_le = np.ascontiguousarray(np.rint(sched[:, 1]), dtype=np.dtype("<i4"))
        signs_le = np.ascontiguousarray(np.rint(sched[:, 2]), dtype=np.dtype("<i1"))
        h.update(times_le.tobytes())
        h.update(shafts_le.tobytes())
        h.update(signs_le.tobytes())
    return h.hexdigest()


def validate_direction_tape_schedules(
    expected_schedules: Sequence[np.ndarray],
    receiving_marks: Sequence[np.ndarray],
    *,
    allow_cross_schedule_intervention: bool = False,
    time_tol_s: float = 1.0e-12,
) -> None:
    """Verify per-cell ordered ``(time_s, shaft, sign)`` schedules match receiving marks.

    Fails closed (``ValueError``) whenever event count, shaft index, event sign, or
    timestamp (beyond ``time_tol_s``) differs on any cell unless
    ``allow_cross_schedule_intervention=True`` is explicitly requested.
    """
    if allow_cross_schedule_intervention:
        return
    if len(expected_schedules) != len(receiving_marks):
        raise ValueError(
            f"Direction tape schedule batch size {len(expected_schedules)} != "
            f"receiving marks batch size {len(receiving_marks)}"
        )
    tol = float(time_tol_s)
    for b_idx, (exp_raw, rec_raw) in enumerate(
        zip(expected_schedules, receiving_marks, strict=True)
    ):
        exp = extract_mark_schedule(exp_raw, label=f"expected_schedules[{b_idx}]")
        rec = extract_mark_schedule(rec_raw, label=f"receiving_marks[{b_idx}]")
        if exp.shape[0] != rec.shape[0]:
            raise ValueError(
                f"Direction tape schedule length mismatch on cell {b_idx}: "
                f"recorded {exp.shape[0]} events vs receiving schedule {rec.shape[0]} events"
            )
        if exp.shape[0] == 0:
            continue
        bad_sh = np.flatnonzero(exp[:, 1] != rec[:, 1])
        if bad_sh.size > 0:
            i0 = int(bad_sh[0])
            raise ValueError(
                f"Direction tape schedule shaft mismatch on cell {b_idx}, event {i0}: "
                f"recorded shaft={int(exp[i0, 1])} != receiving shaft={int(rec[i0, 1])} "
                "(pass allow_cross_schedule_intervention=True for explicit cross-schedule replay)"
            )
        bad_sg = np.flatnonzero(exp[:, 2] != rec[:, 2])
        if bad_sg.size > 0:
            i0 = int(bad_sg[0])
            raise ValueError(
                f"Direction tape schedule sign mismatch on cell {b_idx}, event {i0}: "
                f"recorded sign={int(exp[i0, 2]):+d} != receiving sign={int(rec[i0, 2]):+d} "
                "(pass allow_cross_schedule_intervention=True for explicit cross-schedule replay)"
            )
        dt_err = np.abs(exp[:, 0] - rec[:, 0])
        bad_t = np.flatnonzero(dt_err > tol)
        if bad_t.size > 0:
            i0 = int(bad_t[0])
            raise ValueError(
                f"Direction tape schedule timestamp mismatch on cell {b_idx}, event {i0}: "
                f"recorded t={exp[i0, 0]:.12g}s != receiving t={rec[i0, 0]:.12g}s "
                f"(|dt|={dt_err[i0]:.3e}s > tol={tol:.1e}s; pass "
                "allow_cross_schedule_intervention=True for explicit cross-schedule replay)"
            )


def _validate_direction_initial_motor_states(
    raw: Any,
    *,
    batch_size: int,
    n_shafts: int | None,
    label: str = "DirectionTapeBundle.initial_motor_states",
) -> np.ndarray:
    """Validate and normalize direction-tape starting motor states to ``(B, n_shafts)`` int32."""
    if isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(
            f"{label} must be an integer array of shape (n_shafts,) or "
            f"({batch_size}, n_shafts), got {type(raw).__name__}"
        )
    if not isinstance(raw, np.ndarray):
        def _chk_strict_int(obj: Any) -> None:
            if isinstance(obj, np.ndarray):
                if obj.dtype == np.dtype(object):
                    for elem in obj.flat:
                        _chk_strict_int(elem)
                elif obj.dtype == np.bool_ or not np.issubdtype(obj.dtype, np.integer):
                    raise ValueError(f"{label} must have an integer dtype, got {obj.dtype}")
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _chk_strict_int(item)
            elif not _is_strict_int(obj):
                raise ValueError(
                    f"{label} must contain strict integers in {{0, 1}}, got {obj!r}"
                )

        _chk_strict_int(raw)
    arr = np.asarray(raw)
    if arr.dtype == np.dtype(object):
        vals: list[int] = []
        for elem in arr.flat:
            if not _is_strict_int(elem):
                raise ValueError(
                    f"{label} must contain strict integers in {{0, 1}}, got {elem!r}"
                )
            iv = int(elem)
            if iv not in (0, 1):
                raise ValueError(f"{label} entries must be strictly in {{0, 1}}, got {iv!r}")
            vals.append(iv)
        arr = np.array(vals, dtype=np.int32).reshape(arr.shape)
    elif arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label} must have an integer dtype, got {arr.dtype}")

    bs = int(batch_size)
    if n_shafts is None:
        if arr.ndim not in (1, 2) or arr.shape[-1] < 1:
            raise ValueError(
                f"{label} must have shape (n_shafts,) or ({bs}, n_shafts) with n_shafts >= 1, "
                f"got {arr.shape}"
            )
        ns = int(arr.shape[-1])
    else:
        ns = int(n_shafts)
    if arr.shape == (ns,):
        arr_2d = np.broadcast_to(arr[None, :], (bs, ns))
    elif arr.shape == (bs, ns):
        arr_2d = arr
    else:
        raise ValueError(f"{label} must have shape ({ns},) or ({bs}, {ns}), got {arr.shape}")
    if bool(np.any((arr_2d != 0) & (arr_2d != 1))):
        raise ValueError(f"{label} entries must be strictly in {{0, 1}}")
    return np.array(arr_2d, dtype=np.int32, order="C", copy=True)


@dataclass(frozen=True)
class DirectionTapeBundle:
    """Tagged per-cell signed mark-direction replay tape with values strictly in ``{-1, 0, +1}``."""

    tapes: tuple[np.ndarray, ...]
    bound_rate_s: float
    exit_bound_rate_s: float | None = None
    n_shafts: int = 5
    event_mode: str | None = None
    issue_dt_s: float | None = None
    n_issues: int | None = None
    duration_s: float | None = None
    event_schedules: tuple[np.ndarray, ...] | None = None
    complete: bool = True
    initial_motor_states: np.ndarray | None = None

    def __post_init__(self) -> None:
        if isinstance(self.tapes, (str, bytes)) or not isinstance(self.tapes, Sequence):
            raise ValueError("DirectionTapeBundle.tapes must be a non-empty sequence of 1D arrays")
        if len(self.tapes) == 0:
            raise ValueError("DirectionTapeBundle.tapes must be non-empty")
        clean = tuple(
            _validate_direction_tape_1d(t, label=f"DirectionTapeBundle.tapes[{i}]")
            for i, t in enumerate(self.tapes)
        )
        object.__setattr__(self, "tapes", clean)

        if not _is_real_number(self.bound_rate_s) or not (
            math.isfinite(float(self.bound_rate_s)) and float(self.bound_rate_s) > 0.0
        ):
            raise ValueError(
                f"DirectionTapeBundle.bound_rate_s must be finite and > 0.0, "
                f"got {self.bound_rate_s!r}"
            )
        object.__setattr__(self, "bound_rate_s", float(self.bound_rate_s))

        if self.exit_bound_rate_s is not None:
            if not _is_real_number(self.exit_bound_rate_s) or not (
                math.isfinite(float(self.exit_bound_rate_s)) and float(self.exit_bound_rate_s) > 0.0
            ):
                raise ValueError(
                    f"DirectionTapeBundle.exit_bound_rate_s must be finite and > 0.0 or None, "
                    f"got {self.exit_bound_rate_s!r}"
                )
            object.__setattr__(self, "exit_bound_rate_s", float(self.exit_bound_rate_s))

        inferred_mode = "reversible" if self.exit_bound_rate_s is not None else "baseline"
        if self.event_mode is None:
            object.__setattr__(self, "event_mode", inferred_mode)
        else:
            if (
                not isinstance(self.event_mode, str)
                or self.event_mode not in _VALID_TAPE_EVENT_MODES
            ):
                raise ValueError(
                    f"DirectionTapeBundle.event_mode must be in {_VALID_TAPE_EVENT_MODES}, "
                    f"got {self.event_mode!r}"
                )
            if self.event_mode != inferred_mode:
                raise ValueError(
                    f"DirectionTapeBundle.event_mode={self.event_mode!r} contradicts "
                    f"exit_bound_rate_s={self.exit_bound_rate_s!r} (expected {inferred_mode!r})"
                )

        if not _is_strict_int(self.n_shafts) or int(self.n_shafts) < 1:
            raise ValueError(
                f"DirectionTapeBundle.n_shafts must be an integer >= 1, got {self.n_shafts!r}"
            )
        object.__setattr__(self, "n_shafts", int(self.n_shafts))

        if self.issue_dt_s is not None:
            if not _is_real_number(self.issue_dt_s) or not (
                math.isfinite(float(self.issue_dt_s)) and float(self.issue_dt_s) > 0.0
            ):
                raise ValueError(
                    f"DirectionTapeBundle.issue_dt_s must be finite and > 0.0, "
                    f"got {self.issue_dt_s!r}"
                )
            object.__setattr__(self, "issue_dt_s", float(self.issue_dt_s))

        if self.n_issues is not None:
            if not _is_strict_int(self.n_issues) or int(self.n_issues) < 1:
                raise ValueError(
                    f"DirectionTapeBundle.n_issues must be an integer >= 1, got {self.n_issues!r}"
                )
            object.__setattr__(self, "n_issues", int(self.n_issues))

        if self.duration_s is not None:
            if not _is_real_number(self.duration_s) or not (
                math.isfinite(float(self.duration_s)) and float(self.duration_s) > 0.0
            ):
                raise ValueError(
                    f"DirectionTapeBundle.duration_s must be finite and > 0.0, "
                    f"got {self.duration_s!r}"
                )
            dur_f = float(self.duration_s)
            if self.n_issues is not None and self.issue_dt_s is not None:
                exp_dur = float(self.n_issues) * float(self.issue_dt_s)
                if not math.isclose(dur_f, exp_dur, rel_tol=1.0e-15, abs_tol=1.0e-15):
                    raise ValueError(
                        f"DirectionTapeBundle.duration_s={dur_f!r} disagrees with "
                        f"n_issues * issue_dt_s = {exp_dur!r}"
                    )
            object.__setattr__(self, "duration_s", dur_f)
        elif self.n_issues is not None and self.issue_dt_s is not None:
            object.__setattr__(self, "duration_s", float(self.n_issues) * float(self.issue_dt_s))

        if self.event_schedules is not None:
            if isinstance(self.event_schedules, (str, bytes)) or not isinstance(
                self.event_schedules, Sequence
            ):
                raise ValueError(
                    "DirectionTapeBundle.event_schedules must be a sequence of (N, 3) arrays"
                )
            if len(self.event_schedules) != len(clean):
                raise ValueError(
                    f"DirectionTapeBundle.event_schedules length {len(self.event_schedules)} != "
                    f"tapes length {len(clean)}"
                )
            sched_clean: list[np.ndarray] = []
            for idx_s, (sc_raw, tp_b) in enumerate(
                zip(self.event_schedules, clean, strict=True)
            ):
                sc = extract_mark_schedule(
                    sc_raw, label=f"DirectionTapeBundle.event_schedules[{idx_s}]"
                )
                if sc.shape[0] != tp_b.shape[0]:
                    raise ValueError(
                        f"DirectionTapeBundle.event_schedules[{idx_s}] length {sc.shape[0]} != "
                        f"tapes[{idx_s}] length {tp_b.shape[0]}"
                    )
                if sc.shape[0] > 0 and int(np.max(sc[:, 1])) >= int(self.n_shafts):
                    raise ValueError(
                        f"DirectionTapeBundle.event_schedules[{idx_s}] has shaft "
                        f"{int(np.max(sc[:, 1]))} >= n_shafts={int(self.n_shafts)}"
                    )
                sched_clean.append(sc)
            object.__setattr__(self, "event_schedules", tuple(sched_clean))

        if not isinstance(self.complete, bool):
            raise ValueError(
                f"DirectionTapeBundle.complete must be a bool, got {self.complete!r}"
            )

        if self.initial_motor_states is not None:
            clean_ims = _validate_direction_initial_motor_states(
                self.initial_motor_states,
                batch_size=len(clean),
                n_shafts=int(self.n_shafts),
                label="DirectionTapeBundle.initial_motor_states",
            )
            object.__setattr__(self, "initial_motor_states", clean_ims)

    @property
    def issue_hz(self) -> float | None:
        return None if self.issue_dt_s is None else (1.0 / float(self.issue_dt_s))

    @property
    def clock_hz(self) -> float | None:
        return self.issue_hz

    @property
    def schedule_fingerprints(self) -> tuple[str, ...] | None:
        if self.event_schedules is None:
            return None
        return tuple(mark_schedule_fingerprint(sc) for sc in self.event_schedules)

    def validate_against_marks(
        self,
        receiving_marks: Sequence[np.ndarray],
        *,
        allow_cross_schedule_intervention: bool = False,
        time_tol_s: float = 1.0e-12,
    ) -> None:
        """Verify recorded event schedules (when present) match ``receiving_marks``."""
        if self.event_schedules is not None:
            validate_direction_tape_schedules(
                self.event_schedules,
                receiving_marks,
                allow_cross_schedule_intervention=allow_cross_schedule_intervention,
                time_tol_s=time_tol_s,
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a tagged dictionary preserving ``exit_bound_rate_s`` (including ``None``)."""
        out: dict[str, Any] = {
            "tapes": list(self.tapes),
            "bound_rate_s": float(self.bound_rate_s),
            "exit_bound_rate_s": self.exit_bound_rate_s,
            "event_mode": str(self.event_mode),
            "n_shafts": int(self.n_shafts),
            "complete": bool(self.complete),
        }
        if self.issue_dt_s is not None:
            out["issue_dt_s"] = float(self.issue_dt_s)
        if self.n_issues is not None:
            out["n_issues"] = int(self.n_issues)
        if self.duration_s is not None:
            out["duration_s"] = float(self.duration_s)
        if self.event_schedules is not None:
            out["event_schedules"] = list(self.event_schedules)
        if self.initial_motor_states is not None:
            out["initial_motor_states"] = self.initial_motor_states.copy()
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DirectionTapeBundle:
        """Reconstruct a tagged ``DirectionTapeBundle`` from a ``to_dict()`` mapping."""
        if not isinstance(payload, Mapping) or "tapes" not in payload:
            raise ValueError("DirectionTapeBundle.from_dict requires a mapping with key 'tapes'")
        if "bound_rate_s" not in payload or payload["bound_rate_s"] is None:
            raise ValueError("DirectionTapeBundle.from_dict requires 'bound_rate_s'")
        sched_raw = payload.get("event_schedules")
        complete_raw = payload.get("complete", True)
        if not isinstance(complete_raw, bool):
            raise ValueError(
                f"DirectionTapeBundle.from_dict 'complete' must be a bool, got {complete_raw!r}"
            )
        return cls(
            tapes=tuple(payload["tapes"]),
            bound_rate_s=float(payload["bound_rate_s"]),
            exit_bound_rate_s=payload.get("exit_bound_rate_s"),
            n_shafts=int(payload.get("n_shafts", 5)),
            event_mode=payload.get("event_mode"),
            issue_dt_s=payload.get("issue_dt_s"),
            n_issues=payload.get("n_issues"),
            duration_s=payload.get("duration_s"),
            event_schedules=None if sched_raw is None else tuple(sched_raw),
            complete=complete_raw,
            initial_motor_states=payload.get("initial_motor_states"),
        )

    def __len__(self) -> int:
        return len(self.tapes)

    def select(self, indices: Sequence[int] | np.ndarray) -> DirectionTapeBundle:
        """Return a new tagged ``DirectionTapeBundle`` sliced along batch ``indices``."""
        idx = np.asarray(indices, dtype=np.int64)
        sched_sub = (
            None
            if self.event_schedules is None
            else tuple(self.event_schedules[int(i)] for i in idx)
        )
        init_ms_sub = (
            None
            if self.initial_motor_states is None
            else np.array(self.initial_motor_states[idx], dtype=np.int32, order="C", copy=True)
        )
        return DirectionTapeBundle(
            tapes=tuple(self.tapes[int(i)] for i in idx),
            bound_rate_s=self.bound_rate_s,
            exit_bound_rate_s=self.exit_bound_rate_s,
            n_shafts=self.n_shafts,
            event_mode=self.event_mode,
            issue_dt_s=self.issue_dt_s,
            n_issues=self.n_issues,
            duration_s=self.duration_s,
            event_schedules=sched_sub,
            complete=self.complete,
            initial_motor_states=init_ms_sub,
        )

    @classmethod
    def concat(cls, bundles: Sequence[DirectionTapeBundle]) -> DirectionTapeBundle:
        """Concatenate tagged ``DirectionTapeBundle`` objects requiring matching metadata."""
        if not bundles:
            raise ValueError("DirectionTapeBundle.concat requires at least one bundle")
        b0 = bundles[0]
        for idx, b in enumerate(bundles[1:], start=1):
            if float(b.bound_rate_s) != float(b0.bound_rate_s):
                raise ValueError(
                    f"Contradictory bound_rate_s across concatenated direction tapes: "
                    f"bundles[0]={b0.bound_rate_s!r} vs bundles[{idx}]={b.bound_rate_s!r}"
                )
            if b.exit_bound_rate_s != b0.exit_bound_rate_s:
                raise ValueError(
                    f"Contradictory exit_bound_rate_s across concatenated direction tapes: "
                    f"bundles[0]={b0.exit_bound_rate_s!r} vs bundles[{idx}]={b.exit_bound_rate_s!r}"
                )
            if b.event_mode != b0.event_mode:
                raise ValueError(
                    f"Contradictory event_mode across concatenated direction tapes: "
                    f"bundles[0]={b0.event_mode!r} vs bundles[{idx}]={b.event_mode!r}"
                )
            if int(b.n_shafts) != int(b0.n_shafts):
                raise ValueError(
                    f"Contradictory n_shafts across concatenated direction tapes: "
                    f"bundles[0]={b0.n_shafts} vs bundles[{idx}]={b.n_shafts}"
                )
            if b.issue_dt_s != b0.issue_dt_s:
                raise ValueError(
                    f"Contradictory issue_dt_s across concatenated direction tapes: "
                    f"bundles[0]={b0.issue_dt_s!r} vs bundles[{idx}]={b.issue_dt_s!r}"
                )
            if b.n_issues != b0.n_issues:
                raise ValueError(
                    f"Contradictory n_issues across concatenated direction tapes: "
                    f"bundles[0]={b0.n_issues!r} vs bundles[{idx}]={b.n_issues!r}"
                )
            if b.duration_s != b0.duration_s:
                raise ValueError(
                    f"Contradictory duration_s across concatenated direction tapes: "
                    f"bundles[0]={b0.duration_s!r} vs bundles[{idx}]={b.duration_s!r}"
                )
            if (b.event_schedules is None) != (b0.event_schedules is None):
                raise ValueError(
                    "Contradictory presence of event_schedules across concatenated direction tapes"
                )
            if b.complete != b0.complete:
                raise ValueError(
                    f"Contradictory complete flags across concatenated direction tapes: "
                    f"bundles[0]={b0.complete!r} vs bundles[{idx}]={b.complete!r}"
                )
            if (b.initial_motor_states is None) != (b0.initial_motor_states is None):
                raise ValueError(
                    "Contradictory presence of initial_motor_states across concatenated "
                    "direction tapes"
                )
        concat_sched = (
            None
            if b0.event_schedules is None
            else tuple(sc for b in bundles for sc in (b.event_schedules or ()))
        )
        concat_init_ms = (
            None
            if b0.initial_motor_states is None
            else np.concatenate(
                [b.initial_motor_states for b in bundles if b.initial_motor_states is not None],
                axis=0,
            )
        )
        return cls(
            tapes=tuple(t for b in bundles for t in b.tapes),
            bound_rate_s=b0.bound_rate_s,
            exit_bound_rate_s=b0.exit_bound_rate_s,
            n_shafts=b0.n_shafts,
            event_mode=b0.event_mode,
            issue_dt_s=b0.issue_dt_s,
            n_issues=b0.n_issues,
            duration_s=b0.duration_s,
            event_schedules=concat_sched,
            complete=b0.complete,
            initial_motor_states=concat_init_ms,
        )


class StreamingRefreshQueueCpu:
    """CPU reference matching ``poisson_stream.cuh::StreamingRefreshQueue`` bit-for-bit."""

    def __init__(
        self,
        key64: int,
        n_shafts: int,
        streams_per_shaft: int,
        refresh_rates_s: np.ndarray | Sequence[float],
        channel_base: int = 0,
        salt: int = 0,
    ) -> None:
        ns = int(n_shafts)
        mref = int(streams_per_shaft)
        if ns < 0 or mref < 0:
            raise ValueError(f"n_shafts={ns} and streams_per_shaft={mref} must be non-negative")
        total = ns * mref
        if total > MAX_REFRESH_STREAMS:
            raise ValueError(
                f"Total refresh streams {total} exceeds MAX_REFRESH_STREAMS={MAX_REFRESH_STREAMS}"
            )
        ch_base = int(channel_base)
        if ch_base < 0 or ch_base + 2 * total > 0x100000000:
            raise ValueError(f"Invalid refresh channel_base={ch_base} for {total} streams")

        self.key64 = int(key64) & _MASK64
        self.n_shafts = ns
        self.streams_per_shaft = mref
        self.channel_base = ch_base
        self.salt = int(salt) & _MASK64
        self.n_active = total

        rates = np.asarray(refresh_rates_s, dtype=np.float64)
        if total > 0:
            if rates.shape != (ns,) or not np.all(np.isfinite(rates)) or not np.all(rates > 0.0):
                raise ValueError(
                    f"refresh_rates_s must be finite positive float64 shape ({ns},), got {rates!r}"
                )
            self.inv_refresh_rate = np.ascontiguousarray(1.0 / rates, dtype=np.float64)
        else:
            self.inv_refresh_rate = np.zeros(max(ns, 1), dtype=np.float64)

        self.next_time = [math.inf] * MAX_REFRESH_STREAMS
        self.next_draw = [0.0] * MAX_REFRESH_STREAMS
        self.next_ord = [0] * MAX_REFRESH_STREAMS

        for s in range(total):
            j = s // mref
            inv_r = float(self.inv_refresh_rate[j])
            ch_time = ch_base + 2 * s
            ch_draw = ch_time + 1
            thresh = splitmix64_exp_threshold(self.key64, ch_time, 0, self.salt)
            t0 = thresh * inv_r
            u0 = splitmix64_u01(self.key64, ch_draw, 0, self.salt)
            if not (math.isfinite(t0) and t0 >= 0.0 and math.isfinite(u0) and 0.0 < u0 < 1.0):
                raise ValueError(f"Invalid initial refresh draw on stream {s}: t0={t0}, u0={u0}")
            self.next_ord[s] = 0
            self.next_time[s] = t0
            self.next_draw[s] = u0

    def peek_next(self) -> tuple[float, int]:
        """Return ``(t_min, s_min)`` minimizing ``(next_time[s], s)`` strictly."""
        if self.n_active <= 0:
            return math.inf, -1
        best_t = self.next_time[0]
        best_s = 0
        for s in range(1, self.n_active):
            ts = self.next_time[s]
            if ts < best_t:
                best_t = ts
                best_s = s
        return best_t, best_s

    def consume_and_advance(self, s: int) -> None:
        """Advance stream ``s`` to ordinal ``next_ord[s] + 1``."""
        if s < 0 or s >= self.n_active:
            raise ValueError(f"Stream index {s} out of active range [0, {self.n_active})")
        if self.next_ord[s] == 0xFFFFFFFF:
            raise ValueError(f"Stream {s} ordinal overflow")
        j = s // self.streams_per_shaft
        inv_r = float(self.inv_refresh_rate[j])
        ord_next = self.next_ord[s] + 1
        ch_time = self.channel_base + 2 * s
        ch_draw = ch_time + 1
        thresh = splitmix64_exp_threshold(self.key64, ch_time, ord_next, self.salt)
        dt = thresh * inv_r
        t_next = self.next_time[s] + dt
        u_next = splitmix64_u01(self.key64, ch_draw, ord_next, self.salt)
        if not (
            math.isfinite(t_next)
            and t_next >= self.next_time[s]
            and math.isfinite(u_next)
            and 0.0 < u_next < 1.0
        ):
            raise ValueError(f"Invalid refresh advance on stream {s}: t_next={t_next}, u={u_next}")
        self.next_ord[s] = ord_next
        self.next_time[s] = t_next
        self.next_draw[s] = u_next

    def pop_next(self) -> tuple[float, int, float, int]:
        """Pop the earliest ``(time, stream, uniform_draw, ordinal)`` and advance that stream."""
        t_min, s_min = self.peek_next()
        if s_min < 0:
            return math.inf, -1, 0.0, 0
        u_cur = self.next_draw[s_min]
        o_cur = self.next_ord[s_min]
        self.consume_and_advance(s_min)
        return t_min, s_min, u_cur, o_cur


@dataclass
class ThinningTrackerCpu:
    """CPU reference matching ``poisson_stream.cuh::ThinningTracker``."""

    last_thinned_time: float = 0.0
    thinned_count: int = 0
    max_local_ratio: float = 0.0
    max_reverse_ratio: float = 0.0


def thinning_offer_cpu(
    trk: ThinningTrackerCpu,
    t_prop: float,
    ch_id: int,
    local_rate: float,
    upper_bound: float,
    reverse_rate: float,
    draw_u01: float,
    local_limit: float,
    reverse_limit: float,
    *,
    log_out: list[tuple[float, int, float]] | None = None,
    max_log: int = 0,
) -> tuple[bool, bool, int, bool]:
    """CPU reference matching ``poisson_stream.cuh::thinning_offer``.

    Returns ``(ok, accepted, err_code, overflowed)``.
    """
    _ = ch_id
    tp = float(t_prop)
    if not (
        math.isfinite(tp)
        and math.isfinite(trk.last_thinned_time)
        and tp >= trk.last_thinned_time
    ):
        return False, False, ERR_THINNED_TIME_NONMONOTONIC, False
    ub = float(upper_bound)
    lr = float(local_rate)
    rr = float(reverse_rate)
    ll = float(local_limit)
    rl = float(reverse_limit)
    u = float(draw_u01)
    if not (
        math.isfinite(ub)
        and ub > 0.0
        and math.isfinite(lr)
        and 0.0 <= lr <= ub
        and math.isfinite(rr)
        and rr >= 0.0
        and math.isfinite(ll)
        and ll >= 0.0
        and math.isfinite(rl)
        and rl >= 0.0
        and math.isfinite(u)
        and 0.0 <= u <= 1.0
    ):
        return False, False, ERR_SUPPORT_BOUND_VIOLATION, False
    local_ratio = lr / ub
    reverse_ratio = rr / ub
    if not (
        math.isfinite(local_ratio)
        and math.isfinite(reverse_ratio)
        and local_ratio <= ll
        and reverse_ratio <= rl
    ):
        return False, False, ERR_SUPPORT_BOUND_VIOLATION, False

    trk.last_thinned_time = tp
    if local_ratio > trk.max_local_ratio:
        trk.max_local_ratio = local_ratio
    if reverse_ratio > trk.max_reverse_ratio:
        trk.max_reverse_ratio = reverse_ratio
    accepted = (u * ub) < lr
    trk.thinned_count += 1
    overflowed = False
    if log_out is not None and max_log > 0:
        if len(log_out) < max_log:
            log_out.append((tp, int(ch_id), local_ratio))
        else:
            overflowed = True
    return True, accepted, 0, overflowed


def eval_reversible_mark_switch_cpu(
    spec: SwitchRingSpec,
    shaft: int,
    n_sites: int,
    ring_state: int,
    mark_token: int,
    mark_draw: float,
    *,
    entry_bound_rate_s: float | None = None,
    exit_bound_rate_s: float | None = None,
    kb_t_pJ: float = _DEFAULT_KB_PJ,
    ring_conf_state: int | None = None,
) -> tuple[bool, bool, int, int, float, int]:
    """CPU reference matching ``poisson_stream.cuh::eval_reversible_mark_switch`` bit-for-bit.

    Returns ``(ok, did_switch, new_state, recorded_dir_token, transition_heat_pJ, err_code)``.
    """
    sh = int(shaft)
    tok = int(mark_token)
    ns = int(n_sites)
    st = int(ring_state)
    eb = float(spec.entry_bound_rate_s if entry_bound_rate_s is None else entry_bound_rate_s)
    xb = float(spec.exit_bound_rate_s if exit_bound_rate_s is None else exit_bound_rate_s)
    dr = float(mark_draw)
    kbt = float(kb_t_pJ)

    if sh < 0 or sh >= spec.n_shafts or tok == 0:
        return False, False, st, 0, 0.0, 12
    if (
        spec.max_ring_sites < 0
        or ns < 0
        or ns > spec.max_ring_sites
        or st not in (0, 1)
        or not (math.isfinite(dr) and 0.0 <= dr <= 1.0)
        or not (math.isfinite(kbt) and kbt > 0.0)
    ):
        return False, False, st, 0, 0.0, 22

    use_conf = spec.switch_table_mode == "conformational"
    if use_conf:
        if (
            ring_conf_state is None
            or not _is_strict_int(ring_conf_state)
            or int(ring_conf_state) not in (0, 1)
        ):
            return False, False, st, 0, 0.0, 22
        tbl_s = int(ring_conf_state)
    else:
        tbl_s = st

    dir_idx = 0 if tok > 0 else 1
    bound = eb if dir_idx == 0 else xb
    if not (math.isfinite(bound) and bound > 0.0):
        return False, False, st, 0, 0.0, 22

    rate = float(spec.switch_rate_table[sh, ns, tbl_s, dir_idx])
    if not (math.isfinite(rate) and 0.0 <= rate <= bound):
        return False, False, st, 0, 0.0, 22

    eligible = (dir_idx == 0 and st == 0) or (dir_idx == 1 and st == 1)
    if eligible and ((dr * bound) < rate):
        new_st = 1 if dir_idx == 0 else 0
        if use_conf:
            log_cur = float(spec.switch_log_table[sh, ns, tbl_s, st])
            log_new = float(spec.switch_log_table[sh, ns, tbl_s, new_st])
            if not (math.isfinite(log_cur) and math.isfinite(log_new)):
                return False, False, st, 0, 0.0, 22
            d_log = log_new - log_cur
            if not math.isfinite(d_log):
                return False, False, st, 0, 0.0, 22
            heat = kbt * d_log
        else:
            log_q = float(spec.switch_log_table[sh, ns, st, dir_idx])
            if not math.isfinite(log_q):
                return False, False, st, 0, 0.0, 22
            heat = (-kbt) * log_q
        if not math.isfinite(heat):
            return False, False, st, 0, 0.0, 22
        rec_tok = 1 if dir_idx == 0 else -1
        return True, True, new_st, rec_tok, heat, 0
    return True, False, st, 0, 0.0, 0


def eval_imposed_direction_tape_cpu(
    direction_tape: np.ndarray | Sequence[int],
    mark_idx: int,
    spec: SwitchRingSpec,
    shaft: int,
    n_sites: int,
    ring_state: int,
    *,
    kb_t_pJ: float = _DEFAULT_KB_PJ,
    event_time_s: float | None = None,
    mark_token: int | None = None,
    expected_schedule: np.ndarray | None = None,
    allow_cross_schedule_intervention: bool = False,
    schedule_time_tol_s: float = 1.0e-12,
    ring_conf_state: int | None = None,
) -> tuple[bool, bool, int, float, int]:
    """CPU reference matching ``poisson_stream.cuh::eval_imposed_direction_tape`` bit-for-bit.

    When ``expected_schedule`` (shape ``(N, 3)`` of ``[time_s, shaft, sign]``) is supplied
    and ``allow_cross_schedule_intervention=False``, also enforces exact per-event
    ``(time_s, shaft, sign)`` identity and fails closed with ``ERR_DIRECTION_TAPE_INVALID``
    on any mismatch.

    Returns ``(ok, did_switch, new_state, transition_heat_pJ, err_code)``.
    """
    sh = int(shaft)
    mi = int(mark_idx)
    ns = int(n_sites)
    st = int(ring_state)
    kbt = float(kb_t_pJ)

    if direction_tape is None or mi < 0 or mi >= len(direction_tape) or st not in (0, 1):
        return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID
    if sh < 0 or sh >= spec.n_shafts:
        return False, False, st, 0.0, 12
    if (
        spec.max_ring_sites < 0
        or ns < 0
        or ns > spec.max_ring_sites
        or not (math.isfinite(kbt) and kbt > 0.0)
    ):
        return False, False, st, 0.0, 22
    use_conf = spec.switch_table_mode == "conformational"
    if use_conf:
        if (
            ring_conf_state is None
            or not _is_strict_int(ring_conf_state)
            or int(ring_conf_state) not in (0, 1)
        ):
            return False, False, st, 0.0, 22
        tbl_s = int(ring_conf_state)
    else:
        tbl_s = st
    if expected_schedule is not None and not allow_cross_schedule_intervention:
        sc = np.asarray(expected_schedule, dtype=np.float64)
        if sc.ndim != 2 or sc.shape[1] != 3 or mi >= sc.shape[0]:
            return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID
        if int(round(float(sc[mi, 1]))) != sh:
            return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID
        if event_time_s is not None and abs(float(sc[mi, 0]) - float(event_time_s)) > float(
            schedule_time_tol_s
        ):
            return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID
        if mark_token is not None:
            exp_sgn = 1 if int(mark_token) > 0 else (-1 if int(mark_token) < 0 else 0)
            if exp_sgn == 0 or int(round(float(sc[mi, 2]))) != exp_sgn:
                return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID

    raw_tok = direction_tape[mi]
    if not _is_strict_int(raw_tok):
        return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID
    dir_tok = int(raw_tok)
    if dir_tok == 0:
        return True, False, st, 0.0, 0
    if dir_tok not in (1, -1):
        return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID
    if (dir_tok == 1 and st != 0) or (dir_tok == -1 and st != 1):
        return False, False, st, 0.0, ERR_DIRECTION_TAPE_INVALID

    new_st = 1 if dir_tok == 1 else 0
    if use_conf:
        log_cur = float(spec.switch_log_table[sh, ns, tbl_s, st])
        log_new = float(spec.switch_log_table[sh, ns, tbl_s, new_st])
        if not (math.isfinite(log_cur) and math.isfinite(log_new)):
            return False, False, st, 0.0, 22
        d_log = log_new - log_cur
        if not math.isfinite(d_log):
            return False, False, st, 0.0, 22
        heat = kbt * d_log
    else:
        dir_idx = 0 if dir_tok == 1 else 1
        log_q = float(spec.switch_log_table[sh, ns, st, dir_idx])
        if not math.isfinite(log_q):
            return False, False, st, 0.0, 22
        heat = (-kbt) * log_q
    if not math.isfinite(heat):
        return False, False, st, 0.0, 22
    return True, True, new_st, heat, 0


def compute_ring_occupancy_cpu(
    x: np.ndarray | Sequence[float],
    shaft: int,
    *,
    ring_first: int,
    max_ring_sites: int,
    unit_to_uM: float,
    ring_occupancy_mode: str | RingOccupancyMode = "bound_species",
    n_shafts: int | None = None,
) -> int:
    """CPU reference matching ``poisson_stream.cuh::ring_occupancy_from_state`` bit-for-bit.

    - ``"bound_species"`` (0, D560 default): rounds ``x[ring_first + 3*shaft + 2] / unit_to_uM``
      (via reciprocal multiply ``* (1.0 / unit_to_uM)``) and clamps to ``[0, max_ring_sites]``.
    - ``"complement_empty"`` (1): rounds
      ``empty = llround(x[ring_first + 3*shaft + 0] / unit_to_uM)``
      and fails closed with ``ValueError`` if ``empty < 0`` or ``empty > max_ring_sites``,
      returning ``max_ring_sites - empty``.
    """
    if isinstance(ring_occupancy_mode, RingOccupancyMode):
        mode = ring_occupancy_mode
    elif isinstance(ring_occupancy_mode, str) and ring_occupancy_mode in _RING_OCCUPANCY_MODE_MAP:
        mode = _RING_OCCUPANCY_MODE_MAP[ring_occupancy_mode]
    else:
        raise ValueError(f"Invalid ring_occupancy_mode: {ring_occupancy_mode!r}")

    if not _is_strict_int(shaft) or int(shaft) < 0:
        raise ValueError(f"Invalid shaft index: {shaft!r}")
    sh = int(shaft)
    if n_shafts is not None and (not _is_strict_int(n_shafts) or sh >= int(n_shafts)):
        raise ValueError(f"Shaft index {sh} out of range [0, {n_shafts!r})")
    if not _is_strict_int(ring_first) or int(ring_first) < 0:
        raise ValueError(f"Invalid ring_first: {ring_first!r}")
    rf = int(ring_first)
    if not _is_strict_int(max_ring_sites) or int(max_ring_sites) < 0:
        raise ValueError(f"Invalid max_ring_sites: {max_ring_sites!r}")
    ms = int(max_ring_sites)
    if not _is_real_number(unit_to_uM) or not (
        math.isfinite(float(unit_to_uM)) and float(unit_to_uM) > 0.0
    ):
        raise ValueError(f"unit_to_uM must be finite and > 0.0, got {unit_to_uM!r}")
    inv_u = 1.0 / float(unit_to_uM)
    if not (math.isfinite(inv_u) and inv_u > 0.0):
        raise ValueError(f"1.0 / unit_to_uM is not finite positive for unit_to_uM={unit_to_uM!r}")

    base = rf + 3 * sh
    if base + 2 >= len(x):
        raise ValueError(
            f"Ring species slice [{base}, {base + 2}] exceeds state length {len(x)}"
        )

    if mode == RingOccupancyMode.BOUND_SPECIES:
        occ = float(x[base + 2])
        if not math.isfinite(occ):
            raise ValueError(f"Non-finite bound ring concentration x[{base + 2}]={occ!r}")
        scaled = occ * inv_u
        if not math.isfinite(scaled):
            raise ValueError(f"Non-finite scaled bound ring count: {scaled!r}")
        if scaled <= 0.0:
            return 0
        if scaled >= float(ms):
            return ms
        raw = _llround_half_away(scaled)
        if raw <= 0:
            return 0
        if raw >= ms:
            return ms
        return raw

    empty_conc = float(x[base + 0])
    if not math.isfinite(empty_conc):
        raise ValueError(f"Non-finite empty ring concentration x[{base + 0}]={empty_conc!r}")
    scaled = empty_conc * inv_u
    if not math.isfinite(scaled) or scaled < -1.0 or scaled > float(ms) + 1.0:
        raise ValueError(
            f"Empty ring site count out of bounds [0, {ms}]: scaled={scaled!r}"
        )
    empty_count = _llround_half_away(scaled)
    if empty_count < 0 or empty_count > ms:
        raise ValueError(
            f"Empty ring site count {empty_count} out of valid range [0, {ms}]"
        )
    return ms - empty_count


def compute_ring_bound_sites_cpu(
    x: np.ndarray | Sequence[float],
    shaft: int,
    *,
    ring_first: int,
    max_ring_sites: int,
    unit_to_uM: float,
    n_shafts: int | None = None,
) -> int:
    """CPU reference matching ``poisson_stream.cuh::ring_bound_sites_from_state`` bit-for-bit."""
    if not _is_strict_int(shaft) or int(shaft) < 0:
        raise ValueError(f"Invalid shaft index: {shaft!r}")
    sh = int(shaft)
    if n_shafts is not None and (not _is_strict_int(n_shafts) or sh >= int(n_shafts)):
        raise ValueError(f"Shaft index {sh} out of range [0, {n_shafts!r})")
    if not _is_strict_int(ring_first) or int(ring_first) < 0:
        raise ValueError(f"Invalid ring_first: {ring_first!r}")
    rf = int(ring_first)
    if not _is_strict_int(max_ring_sites) or int(max_ring_sites) < 0:
        raise ValueError(f"Invalid max_ring_sites: {max_ring_sites!r}")
    ms = int(max_ring_sites)
    if not _is_real_number(unit_to_uM) or not (
        math.isfinite(float(unit_to_uM)) and float(unit_to_uM) > 0.0
    ):
        raise ValueError(f"unit_to_uM must be finite and > 0.0, got {unit_to_uM!r}")
    inv_u = 1.0 / float(unit_to_uM)
    if not (math.isfinite(inv_u) and inv_u > 0.0):
        raise ValueError(f"1.0 / unit_to_uM is not finite positive for unit_to_uM={unit_to_uM!r}")

    base = rf + 3 * sh
    if base + 2 >= len(x):
        raise ValueError(
            f"Ring species slice [{base}, {base + 2}] exceeds state length {len(x)}"
        )
    bound_conc = float(x[base + 2])
    if not math.isfinite(bound_conc):
        raise ValueError(f"Non-finite bound ring concentration x[{base + 2}]={bound_conc!r}")
    scaled = bound_conc * inv_u
    if not math.isfinite(scaled) or scaled < -1.0 or scaled > float(ms) + 1.0:
        raise ValueError(
            f"Bound ring site count out of bounds [0, {ms}]: scaled={scaled!r}"
        )
    k_val = _llround_half_away(scaled)
    if k_val < 0 or k_val > ms:
        raise ValueError(f"Bound ring site count {k_val} out of valid range [0, {ms}]")
    return k_val


@dataclass(frozen=True)
class RefreshTransitionResult:
    """Outcome of one Poisson refresh transition event (matches CUDA Hook D)."""

    ok: bool
    accepted: bool
    did_transition: bool
    new_ring_state: int
    applied_delta_n: int
    transition_heat_pJ: float
    delta_G_pJ: float
    err_code: int
    overflowed: bool = False


def extract_uncoupled_coop_direction_dL(
    spec: SwitchRingSpec,
    *,
    tol: float = 1.0e-12,
) -> tuple[np.ndarray | None, list[str]]:
    """Validate and return per-shaft constant direction-switch log-ratios ``dL_j``.

    When ``CooperativeRingJumpSpec`` is enabled with ``refresh_couple_direction_log=False``,
    binding jumps and conformational refreshes omit ``switch_log_table`` while reversible
    direction switches book ``dL(j, n, s)``.  Thermodynamic conservation across mixed
    ``(n, s, d)`` cycles therefore requires ``dL(j, n, s)`` to be constant across all
    ``(n, s)`` for each shaft ``j``:
      - ``conformational`` mode: ``dL(j, n, s) = L[j, n, s, 1] - L[j, n, s, 0]``
      - ``direction`` mode: ``dL(j, n) = -L[j, n, 0, 0]`` (and consistent ``+L[j, n, 1, 1]``)
    """
    errors: list[str] = []
    ns = int(spec.n_shafts)
    ms = int(spec.max_ring_sites)
    exp_shape = (ns, ms + 1, 2, 2)
    sl = np.asarray(spec.switch_log_table, dtype=np.float64)
    if sl.shape != exp_shape or not bool(np.all(np.isfinite(sl))):
        errors.append(
            f"SwitchRingSpec.switch_log_table must have finite shape {exp_shape}, "
            f"got {sl.shape}"
        )
        return None, errors

    dL_out = np.empty(ns, dtype=np.float64)
    if spec.switch_table_mode == "conformational":
        dL_mat = sl[:, :, :, 1] - sl[:, :, :, 0]
        for sh in range(ns):
            row = dL_mat[sh]
            ref = float(row[0, 0])
            if not (math.isfinite(ref) and bool(np.all(np.isfinite(row)))):
                errors.append(
                    f"CooperativeRingJumpSpec with refresh_couple_direction_log=False has "
                    f"non-finite direction-switch log-ratio dL on shaft {sh}"
                )
                continue
            max_dev = float(np.max(np.abs(row - ref)))
            if max_dev > tol:
                errors.append(
                    f"CooperativeRingJumpSpec with refresh_couple_direction_log=False requires "
                    f"constant per-shaft direction-switch log-ratio dL(j, n, s) across (n, s) "
                    f"within {tol:g} (shaft {sh} deviates by {max_dev:.3e} k_B T; enable "
                    "refresh_couple_direction_log=True for (n, s)-dependent direction switching)"
                )
                continue
            dL_out[sh] = ref
    elif spec.switch_table_mode == "direction":
        dL_en = -sl[:, :, 0, 0]
        dL_ex = sl[:, :, 1, 1]
        for sh in range(ns):
            row_en = dL_en[sh]
            row_ex = dL_ex[sh]
            ref = float(row_en[0])
            if not (
                math.isfinite(ref)
                and bool(np.all(np.isfinite(row_en)))
                and bool(np.all(np.isfinite(row_ex)))
            ):
                errors.append(
                    f"CooperativeRingJumpSpec with refresh_couple_direction_log=False has "
                    f"non-finite direction-switch log-ratio dL on shaft {sh}"
                )
                continue
            max_dev = max(
                float(np.max(np.abs(row_en - ref))),
                float(np.max(np.abs(row_ex - ref))),
            )
            if max_dev > tol:
                errors.append(
                    f"CooperativeRingJumpSpec with refresh_couple_direction_log=False requires "
                    f"constant per-shaft direction-switch log-ratio dL(j, n) across n within "
                    f"{tol:g} in direction mode (shaft {sh} deviates by {max_dev:.3e} k_B T)"
                )
                continue
            dL_out[sh] = ref
    else:
        errors.append(
            f"Unsupported SwitchRingSpec.switch_table_mode={spec.switch_table_mode!r}"
        )
        return None, errors

    if errors:
        return None, errors
    return dL_out, errors


def apply_refresh_transition_cpu(
    spec: SwitchRingSpec,
    trk: ThinningTrackerCpu,
    t_prop: float,
    stream_id: int,
    draw_u01: float,
    x: np.ndarray,
    ring_state: int,
    *,
    ring_first: int,
    unit_to_uM: float,
    native_dir_bit: int = 0,
    signal_mu: np.ndarray | Sequence[float] | None = None,
    kb_t_pJ: float = _DEFAULT_KB_PJ,
    gibbs_scale: float | None = None,
    log_out: list[tuple[float, int, float]] | None = None,
    max_log: int = 0,
    zero_cw_empty_lock: bool = False,
    couple_dir_log: bool | None = None,
    policy: int | None = None,
) -> RefreshTransitionResult:
    """CPU reference matching ``poisson_stream.cuh::process_refresh_transition_device``.

    Supports all three ``RefreshTransitionMode`` modes:
      - ``"audit_only"`` (0): unchanged D560 Lewis-Shedler thinning audit; zero state mutation.
      - ``"boltzmann_ring_flip"`` (1): Gibbs conformational ring flip with exact detailed-balance
        transition heat ``Q_flip = kb_t_pJ * (ell(s_new) - ell(s_cur))`` and ``delta_G = -Q_flip``.
      - ``"occupancy_step"`` (2): thinned occupancy step shifting ``±unit_to_uM`` between empty
        (``ring_first + 3*j + 0``) and occupied-unbound (``ring_first + 3*j + 1``) sites with
        fail-closed integer/zero-floor guards and exact secant chemical-potential heat closure.
    """
    st = int(ring_state) if _is_strict_int(ring_state) else -1
    if (
        not isinstance(spec.refresh_transition_mode, str)
        or spec.refresh_transition_mode not in _REFRESH_TRANSITION_MODE_MAP
        or not isinstance(spec.ring_occupancy_mode, str)
        or spec.ring_occupancy_mode not in _RING_OCCUPANCY_MODE_MAP
    ):
        return RefreshTransitionResult(
            ok=False,
            accepted=False,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
        )
    mode = _REFRESH_TRANSITION_MODE_MAP[spec.refresh_transition_mode]

    mref = int(spec.refresh_streams_per_shaft)
    if (
        not _is_strict_int(stream_id)
        or mref <= 0
        or int(stream_id) < 0
        or int(stream_id) >= spec.total_refresh_streams
        or st not in (0, 1)
    ):
        return RefreshTransitionResult(
            ok=False,
            accepted=False,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
        )
    sid = int(stream_id)
    shaft = sid // mref

    try:
        n_sites = compute_ring_occupancy_cpu(
            x,
            shaft,
            ring_first=ring_first,
            max_ring_sites=spec.max_ring_sites,
            unit_to_uM=unit_to_uM,
            ring_occupancy_mode=spec.ring_occupancy_mode,
            n_shafts=spec.n_shafts,
        )
    except ValueError:
        return RefreshTransitionResult(
            ok=False,
            accepted=False,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
        )

    if mode == RefreshTransitionMode.AUDIT_ONLY:
        w_fwd = float(spec.ring_weight_table[shaft, n_sites, st, 0])
        w_rev = float(spec.ring_weight_table[shaft, n_sites, st, 1])
        upper_b = float(spec.refresh_rates_s[shaft])
        ok_t, acc_t, err_t, ov_t = thinning_offer_cpu(
            trk,
            t_prop,
            sid,
            w_fwd,
            upper_b,
            w_rev,
            draw_u01,
            spec.local_support_limit,
            spec.reverse_support_limit,
            log_out=log_out,
            max_log=max_log,
        )
        return RefreshTransitionResult(
            ok=ok_t,
            accepted=acc_t,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=err_t,
            overflowed=ov_t,
        )

    if mode == RefreshTransitionMode.BOLTZMANN_RING_FLIP:
        tp = float(t_prop)
        if not (
            math.isfinite(tp)
            and math.isfinite(trk.last_thinned_time)
            and tp >= trk.last_thinned_time
        ):
            return RefreshTransitionResult(
                ok=False,
                accepted=False,
                did_transition=False,
                new_ring_state=st,
                applied_delta_n=0,
                transition_heat_pJ=0.0,
                delta_G_pJ=0.0,
                err_code=ERR_THINNED_TIME_NONMONOTONIC,
            )
        try:
            k_bound = compute_ring_bound_sites_cpu(
                x,
                shaft,
                ring_first=ring_first,
                max_ring_sites=spec.max_ring_sites,
                unit_to_uM=unit_to_uM,
                n_shafts=spec.n_shafts,
            )
        except ValueError:
            return RefreshTransitionResult(
                ok=False,
                accepted=False,
                did_transition=False,
                new_ring_state=st,
                applied_delta_n=0,
                transition_heat_pJ=0.0,
                delta_G_pJ=0.0,
                err_code=ERR_SUPPORT_BOUND_VIOLATION,
            )

        u = float(draw_u01)
        kbt = float(kb_t_pJ)
        if (
            not _is_strict_int(native_dir_bit)
            or int(native_dir_bit) not in (0, 1)
            or not (math.isfinite(u) and 0.0 <= u <= 1.0)
            or not (math.isfinite(kbt) and kbt > 0.0)
            or (couple_dir_log is not None and not isinstance(couple_dir_log, (bool, np.bool_)))
            or (policy is not None and not _is_strict_int(policy))
        ):
            return RefreshTransitionResult(
                ok=False,
                accepted=False,
                did_transition=False,
                new_ring_state=st,
                applied_delta_n=0,
                transition_heat_pJ=0.0,
                delta_G_pJ=0.0,
                err_code=ERR_SUPPORT_BOUND_VIOLATION,
            )
        if couple_dir_log is not None:
            eff_couple_dir = bool(spec.refresh_couple_direction_log) and bool(couple_dir_log)
        elif policy is not None:
            eff_couple_dir = bool(spec.refresh_couple_direction_log) and (int(policy) in (4, 5))
        else:
            eff_couple_dir = bool(spec.refresh_couple_direction_log)
        d_bit = int(native_dir_bit)
        if zero_cw_empty_lock and d_bit != 0 and n_sites == 0:
            trk.last_thinned_time = tp
            trk.thinned_count += 1
            return RefreshTransitionResult(
                ok=True,
                accepted=False,
                did_transition=False,
                new_ring_state=st,
                applied_delta_n=0,
                transition_heat_pJ=0.0,
                delta_G_pJ=0.0,
                err_code=0,
                overflowed=False,
            )

        w00 = float(spec.ring_weight_table[shaft, n_sites, 0, 0])
        w01 = float(spec.ring_weight_table[shaft, n_sites, 0, 1])
        w10 = float(spec.ring_weight_table[shaft, n_sites, 1, 0])
        w11 = float(spec.ring_weight_table[shaft, n_sites, 1, 1])
        if not (
            math.isfinite(w00)
            and math.isfinite(w01)
            and math.isfinite(w10)
            and math.isfinite(w11)
        ):
            return RefreshTransitionResult(
                ok=False,
                accepted=False,
                did_transition=False,
                new_ring_state=st,
                applied_delta_n=0,
                transition_heat_pJ=0.0,
                delta_G_pJ=0.0,
                err_code=ERR_SUPPORT_BOUND_VIOLATION,
            )
        kf = float(k_bound)
        dw0 = w10 - w00
        dw1 = w11 - w01
        delta_ell = dw0 + (dw1 * kf)
        if eff_couple_dir:
            l0 = float(spec.switch_log_table[shaft, n_sites, 0, d_bit])
            l1 = float(spec.switch_log_table[shaft, n_sites, 1, d_bit])
            if not (math.isfinite(l0) and math.isfinite(l1)):
                return RefreshTransitionResult(
                    ok=False,
                    accepted=False,
                    did_transition=False,
                    new_ring_state=st,
                    applied_delta_n=0,
                    transition_heat_pJ=0.0,
                    delta_G_pJ=0.0,
                    err_code=ERR_SUPPORT_BOUND_VIOLATION,
                )
            delta_ell = delta_ell + (l1 - l0)

        if not math.isfinite(delta_ell):
            return RefreshTransitionResult(
                ok=False,
                accepted=False,
                did_transition=False,
                new_ring_state=st,
                applied_delta_n=0,
                transition_heat_pJ=0.0,
                delta_G_pJ=0.0,
                err_code=ERR_SUPPORT_BOUND_VIOLATION,
            )
        p1 = _logistic_f64(delta_ell)
        s_new = 1 if (u < p1) else 0
        trk.last_thinned_time = tp
        trk.thinned_count += 1

        if s_new != st:
            d_ell = delta_ell if s_new == 1 else (-delta_ell)
            q_flip = kbt * d_ell
            if not math.isfinite(q_flip):
                return RefreshTransitionResult(
                    ok=False,
                    accepted=False,
                    did_transition=False,
                    new_ring_state=st,
                    applied_delta_n=0,
                    transition_heat_pJ=0.0,
                    delta_G_pJ=0.0,
                    err_code=ERR_SUPPORT_BOUND_VIOLATION,
                )
            ov_f = False
            if log_out is not None and max_log > 0:
                if len(log_out) < max_log:
                    log_out.append((tp, sid, 1.0))
                else:
                    ov_f = True
            return RefreshTransitionResult(
                ok=True,
                accepted=True,
                did_transition=True,
                new_ring_state=s_new,
                applied_delta_n=0,
                transition_heat_pJ=q_flip,
                delta_G_pJ=-q_flip,
                err_code=0,
                overflowed=ov_f,
            )
        return RefreshTransitionResult(
            ok=True,
            accepted=False,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=0,
            overflowed=False,
        )

    # RefreshTransitionMode.OCCUPANCY_STEP
    w_fwd = float(spec.ring_weight_table[shaft, n_sites, st, 0])
    w_rev = float(spec.ring_weight_table[shaft, n_sites, st, 1])
    upper_b = float(spec.refresh_rates_s[shaft])
    ok_o, acc_o, err_o, ov_o = thinning_offer_cpu(
        trk,
        t_prop,
        sid,
        w_fwd,
        upper_b,
        w_rev,
        draw_u01,
        spec.local_support_limit,
        spec.reverse_support_limit,
        log_out=log_out,
        max_log=max_log,
    )
    if not ok_o:
        return RefreshTransitionResult(
            ok=False,
            accepted=False,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=err_o,
            overflowed=ov_o,
        )
    if not acc_o:
        return RefreshTransitionResult(
            ok=True,
            accepted=False,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=0,
            overflowed=ov_o,
        )

    deltas = spec.resolved_refresh_step_deltas
    slot = sid % mref
    if slot >= len(deltas):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )
    delta_n = int(deltas[slot])
    if delta_n not in (-1, 0, 1):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )
    if delta_n == 0:
        return RefreshTransitionResult(
            ok=True,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=0,
            overflowed=ov_o,
        )

    q_u = float(unit_to_uM)
    inv_u = 1.0 / q_u
    gscale = (
        float(kb_t_pJ) * _DEFAULT_IONS_PER_MM if gibbs_scale is None else float(gibbs_scale)
    )
    if not (math.isfinite(gscale) and gscale > 0.0):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )

    idx_empty = int(ring_first) + 3 * shaft + 0
    idx_occ = int(ring_first) + 3 * shaft + 1
    x_empty = float(x[idx_empty])
    x_occ = float(x[idx_occ])
    ms = int(spec.max_ring_sites)
    if not (math.isfinite(x_empty) and math.isfinite(x_occ)):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )
    sc_empty = x_empty * inv_u
    sc_occ = x_occ * inv_u
    if (
        not (math.isfinite(sc_empty) and math.isfinite(sc_occ))
        or sc_empty < -1.0
        or sc_empty > float(ms) + 1.0
        or sc_occ < -1.0
        or sc_occ > float(ms) + 1.0
    ):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )
    n_empty = _llround_half_away(sc_empty)
    n_occ = _llround_half_away(sc_occ)
    n_empty_new = n_empty - delta_n
    n_occ_new = n_occ + delta_n
    n_sites_new = n_sites + delta_n
    if (
        n_empty < 0
        or n_empty > ms
        or n_occ < 0
        or n_occ > ms
        or n_empty_new < 0
        or n_empty_new > ms
        or n_occ_new < 0
        or n_occ_new > ms
        or n_sites_new < 0
        or n_sites_new > ms
    ):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )

    dx_empty = -q_u if delta_n > 0 else q_u
    dx_occ = q_u if delta_n > 0 else -q_u
    x_empty_new = x_empty + dx_empty
    x_occ_new = x_occ + dx_occ
    floor_ok = (
        (x_empty_new >= 0.0 and x_occ_new >= 0.0)
        if spec.allow_zero_ring_species
        else (x_empty_new > 0.0 and x_occ_new > 0.0)
    )
    if not (math.isfinite(x_empty_new) and math.isfinite(x_occ_new) and floor_ok):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )

    mu_empty = 0.0 if signal_mu is None else float(signal_mu[idx_empty])
    mu_occ = 0.0 if signal_mu is None else float(signal_mu[idx_occ])
    try:
        dg_empty = _secant_chem_potential_delta_cpu(x_empty, dx_empty, mu_empty)
        dg_occ = _secant_chem_potential_delta_cpu(x_occ, dx_occ, mu_occ)
    except ValueError:
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )

    chem_scale = 0.001 * gscale
    q_step = (-chem_scale) * (dg_empty + dg_occ)
    if not math.isfinite(q_step):
        return RefreshTransitionResult(
            ok=False,
            accepted=True,
            did_transition=False,
            new_ring_state=st,
            applied_delta_n=0,
            transition_heat_pJ=0.0,
            delta_G_pJ=0.0,
            err_code=ERR_SUPPORT_BOUND_VIOLATION,
            overflowed=ov_o,
        )

    x[idx_empty] = x_empty_new
    x[idx_occ] = x_occ_new
    return RefreshTransitionResult(
        ok=True,
        accepted=True,
        did_transition=True,
        new_ring_state=st,
        applied_delta_n=delta_n,
        transition_heat_pJ=q_step,
        delta_G_pJ=-q_step,
        err_code=0,
        overflowed=ov_o,
    )


@dataclass(frozen=True)
class DecoupledDirectionStepResult:
    """Outcome of one decoupled native-ring + imposed mechanical direction-tape mark."""

    ok: bool
    native_did_switch: bool
    new_native_state: int
    native_recorded_dir_token: int
    native_heat_pJ: float
    native_dG_pJ: float
    mech_did_switch: bool
    new_mech_state: int
    mech_heat_pJ: float
    err_code: int


def eval_decoupled_direction_tape_cpu(
    direction_tape: np.ndarray | Sequence[int],
    mark_idx: int,
    spec: SwitchRingSpec,
    shaft: int,
    n_sites: int,
    native_state: int,
    mech_state: int,
    mark_token: int,
    mark_draw: float,
    *,
    entry_bound_rate_s: float | None = None,
    exit_bound_rate_s: float | None = None,
    kb_t_pJ: float = _DEFAULT_KB_PJ,
    ring_conf_state: int | None = None,
) -> DecoupledDirectionStepResult:
    """CPU reference matching ``poisson_stream.cuh::eval_decoupled_direction_tape_device``.

    Advances the cell's native internal chemical switch ring via
    ``eval_reversible_mark_switch_cpu`` independently of the externally imposed mechanical
    shaft replay tape ``direction_tape[mark_idx]``. The mechanical replay strictly updates
    mechanical shaft direction with ``mech_heat_pJ == 0.0`` (zero chemical-heat double-counting).
    """
    sh = int(shaft) if _is_strict_int(shaft) else -1
    tok = int(mark_token) if _is_strict_int(mark_token) else 0
    mi = int(mark_idx) if _is_strict_int(mark_idx) else -1
    nat_st = int(native_state) if _is_strict_int(native_state) else -1
    m_st = int(mech_state) if _is_strict_int(mech_state) else -1

    def _fail(code: int) -> DecoupledDirectionStepResult:
        return DecoupledDirectionStepResult(
            ok=False,
            native_did_switch=False,
            new_native_state=nat_st,
            native_recorded_dir_token=0,
            native_heat_pJ=0.0,
            native_dG_pJ=0.0,
            mech_did_switch=False,
            new_mech_state=m_st,
            mech_heat_pJ=0.0,
            err_code=code,
        )

    if sh < 0 or sh >= spec.n_shafts or tok == 0:
        return _fail(12)
    if direction_tape is None or mi < 0 or mi >= len(direction_tape) or m_st not in (0, 1):
        return _fail(ERR_DIRECTION_TAPE_INVALID)

    raw_tok = direction_tape[mi]
    if not _is_strict_int(raw_tok):
        return _fail(ERR_DIRECTION_TAPE_INVALID)
    dir_tok = int(raw_tok)
    if dir_tok not in (-1, 0, 1):
        return _fail(ERR_DIRECTION_TAPE_INVALID)
    if (dir_tok == 1 and m_st != 0) or (dir_tok == -1 and m_st != 1):
        return _fail(ERR_DIRECTION_TAPE_INVALID)

    ok_nat, did_nat, new_nat, rec_nat, heat_nat, err_nat = eval_reversible_mark_switch_cpu(
        spec,
        sh,
        n_sites,
        nat_st,
        tok,
        mark_draw,
        entry_bound_rate_s=entry_bound_rate_s,
        exit_bound_rate_s=exit_bound_rate_s,
        kb_t_pJ=kb_t_pJ,
        ring_conf_state=ring_conf_state,
    )
    if not ok_nat:
        return _fail(err_nat)

    mech_did = dir_tok != 0
    new_mech = 1 if dir_tok == 1 else (0 if dir_tok == -1 else m_st)
    return DecoupledDirectionStepResult(
        ok=True,
        native_did_switch=did_nat,
        new_native_state=new_nat,
        native_recorded_dir_token=rec_nat,
        native_heat_pJ=heat_nat,
        native_dG_pJ=-heat_nat,
        mech_did_switch=mech_did,
        new_mech_state=new_mech,
        mech_heat_pJ=0.0,
        err_code=0,
    )


__all__ = [
    "ChemistryIntegratorMode",
    "CooperativeRingJumpCpuContext",
    "CooperativeRingJumpSpec",
    "CoupledActivityFallbackMode",
    "CoupledActivityLutSpec",
    "DecoupledDirectionStepResult",
    "DirectionTapeBundle",
    "DiscreteJumpSpec",
    "DiscreteJumpStepResult",
    "ERR_DIRECTION_TAPE_INVALID",
    "ERR_JUMP_STEP_FAILED",
    "ERR_LUT_OUT_OF_DOMAIN",
    "ERR_PIVOT_SOLVE_FAILED",
    "ERR_SUPPORT_BOUND_VIOLATION",
    "ERR_THINNED_TIME_NONMONOTONIC",
    "HOOK_ERROR_MESSAGES",
    "HOST_ERR_DEVICE_TABLE_MISSING",
    "HOST_ERR_DIRECTION_TAPE_LENGTH",
    "HOST_ERR_SMEM_EXCEEDED",
    "INLINE_TABLE_MAX_FLOATS",
    "IonReadoutMode",
    "JumpRemainderMode",
    "MAX_REFRESH_STREAMS",
    "PivotCouplingMode",
    "PivotPoint",
    "RefreshTransitionMode",
    "RefreshTransitionResult",
    "RingOccupancyMode",
    "StokesPivotSpec",
    "StreamingRefreshQueueCpu",
    "SwitchRingSpec",
    "SwitchTableMode",
    "ThinningTrackerCpu",
    "apply_refresh_transition_cpu",
    "array_sha256",
    "assemble_stokes_pivot_system",
    "cholesky_solve_5x5",
    "compute_ring_bound_sites_cpu",
    "compute_ring_occupancy_cpu",
    "continuous_remainder_concentrations",
    "eval_coupled_activity_fallback",
    "eval_coupled_activity_lut",
    "eval_decoupled_direction_tape_cpu",
    "eval_imposed_direction_tape_cpu",
    "eval_jump_channel_propensity",
    "eval_jump_propensity_cpu",
    "eval_poly3d_horner",
    "eval_reversible_mark_switch_cpu",
    "eval_ring_jump_propensity_cpu",
    "eval_split_ion_readout",
    "extract_mark_schedule",
    "fire_ring_jump_cpu",
    "init_ring_jump_hazards_cpu",
    "load_table_ref",
    "mark_schedule_fingerprint",
    "mean_log_scalar",
    "quaternions_from_heading_tangent",
    "ring_delta_ell_cpu",
    "secant_reservoir",
    "separable_free_energy_pJ",
    "serialize_table_ref",
    "solve_stokes_pivot",
    "splitmix64_exp_threshold",
    "splitmix64_step",
    "splitmix64_u01",
    "step_hybrid_discrete_jump_cpu",
    "step_hybrid_discrete_jump_rk3_cpu",
    "stokes_pivot_kick",
    "stokes_pivot_midpoint_step",
    "stokes_pivot_predict_midpoint_shape",
    "stokes_pivot_travel",
    "switch_table_index",
    "thinning_offer_cpu",
    "validate_direction_tape_schedules",
    "verify_ion_readout_params",
]
