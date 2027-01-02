"""Neutral FP64 + certified mixed-precision CUDA & CPU dense RPY Stokes hydrodynamics.

Implements dense generalized Rotne-Prager-Yamakawa (RPY) mobility and resistance
operators for collections of spherical hydrodynamic sites in a quiescent Newtonian
Stokes fluid of dynamic viscosity ``eta``:

1. **Translational RPY mobility & resistance** (Zuk, Wajnryb, Mizerski & Szymczak,
   *J. Fluid Mech.* 741, R5, 2014, Eq. 3.1): arbitrary per-site radii (non-overlapping,
   partially overlapping, and complete inclusion), optional group-partition coupling
   modes (``coupling in {0, 1, 2}``), and optional ``C``-fold cyclic sector copies
   about the ``x``-axis.
2. **Equal-shell & split-shell tangent-spin coupling** (Zuk et al. 2014, Eqs. 3.2-3.5):
   force-torque (``G``) and torque-torque (``D``) blocks for trailing ``m <= n``
   sites carrying unit tangent axes, supporting equal force/torque shells
   (``torque_radius=None``) and split shells (force radius ``b`` distinct from torque
   radius ``u = torque_radius``), plus augmented ``(3n + m) x (3n + m)`` joint
   mobility and certified resistance solves.
3. **Pure-FP64 whitened Cholesky factor solve** (``coupled_spin_factors``): extracts
   lower Cholesky whitened fields ``Y``, ``Z``, bare translational tractions ``bare``,
   coupled tractions ``forces`` & ``torque``, resistance ``R``, and minimum diagonal
   pivots ``min_diag_L`` and ``min_diag_LS``.
4. **Ordered block mobility decomposition** (``ordered_block_resolve``): evaluates
   block-diagonal, leading-subset, and full coupled responses together with exact
   bilinear contrast forms and a Hager-Higham 1-norm reciprocal condition-number
   estimate (``rcond``).

On low-FP64 GPU architectures (e.g., ``sm_89``, ``sm_86``, ``sm_75``),
``precision="auto"`` uses mixed-precision iterative refinement (FP32 ``Spotrf``
preconditioner with exact FP64 ``cublasDgemm`` residuals against untouched ``d_M``)
with automatic fail-closed fallback to exact pure-FP64 ``cusolverDnDpotrf`` whenever
``Spotrf`` fails or the exact FP64 relative residual exceeds ``fallback_tol``. On
full-FP64 datacenter architectures (``sm_80``, ``sm_90``, ``sm_90a``, ``sm_100``),
``precision="auto"`` selects direct pure-FP64 ``cusolverDnDpotrf``.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import linalg as sla

from .engine import CudaExecutionError
from .toolchain import (
    CudaToolchain,
    CudaToolchainError,
    PtxasDiagnostics,
    default_cache_dir,
    find_toolchain,
    parse_ptxas_log,
)

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_RPY_KERNEL_SOURCE = KERNELS_DIR / "rpy_mobility.cu"

VALID_RPY_PRECISIONS: tuple[str, ...] = ("auto", "mixed_ir", "fp64")
COINCIDENT_SITE_TOL = 1.0e-12
TANGENT_UNIT_TOL = 1.0e-12
_CERTIFIED_RESIDUAL_MAX = 1.0e-7
_CERTIFIED_R_RCOND_MIN = 1.0e-12

# Full-rate native FP64 datacenter architectures (direct pure-FP64 Dpotrf under precision="auto").
_FULL_FP64_ARCHS: frozenset[str] = frozenset(
    {"sm_60", "sm_70", "sm_80", "sm_90", "sm_90a", "sm_100", "sm_100a"}
)


class RpyMobilityError(CudaExecutionError):
    """Raised when dense RPY validation, factorization, certification, or CUDA fails."""


RPY_ERROR_MESSAGES: dict[int, str] = {
    0: "Success",
    -1: "Invalid handle, null pointer, or out-of-range positive dimension/parameter",
    -2: "Invalid right-hand side column norm (zero or non-finite Jacobian)",
    -3: "Invalid coupling mode (expected 0, 1, or 2) or cyclic copies (< 1)",
    -4: "Invalid block_cuts partition (expected strictly increasing cuts from 0 to 3*n)",
    -5: "Non-finite value detected in host input array",
    1: "Non-positive or non-finite site radius detected on device",
    2: "Coincident or nearly coincident sites detected (separation < 1e-12)",
    3: "Mismatched translational force radii among trailing tangent sites",
}


def decode_rpy_error(code: int) -> str:
    """Return a human-readable diagnostic string for an RPY C ABI status code."""
    ic = int(code)
    if ic in RPY_ERROR_MESSAGES:
        return RPY_ERROR_MESSAGES[ic]
    if 100 < ic < 200:
        return f"Cholesky factorization (Dpotrf) failed: non-SPD at leading minor {ic - 100}"
    if 200 < ic < 300:
        return f"Triangular solve (Dpotrs) failed at argument {ic - 200}"
    if -2000 < ic <= -1000:
        return f"CUDA runtime error (cudaError_t={-(ic + 1000)})"
    if -3000 < ic <= -2000:
        return f"cuBLAS error (cublasStatus_t={-(ic + 2000)})"
    if ic <= -3000:
        return f"cuSOLVER error (cusolverStatus_t={-(ic + 3000)})"
    return f"Unknown dense RPY mobility error code ({ic})"


def resolve_rpy_precision(precision: str, arch: str) -> Literal["mixed_ir", "fp64"]:
    """Resolve ``precision`` (``'auto'``, ``'mixed_ir'``, or ``'fp64'``) for a GPU SM arch."""
    if not isinstance(precision, str) or precision not in VALID_RPY_PRECISIONS:
        raise ValueError(
            f"precision must be one of {VALID_RPY_PRECISIONS}, got {precision!r}"
        )
    if precision == "auto":
        return "fp64" if arch.strip().lower() in _FULL_FP64_ARCHS else "mixed_ir"
    return "mixed_ir" if precision == "mixed_ir" else "fp64"


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_real_finite(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fv)


def _f64_ptr(arr: np.ndarray | None):
    if arr is None:
        return ct.POINTER(ct.c_double)()
    return arr.ctypes.data_as(ct.POINTER(ct.c_double))


def _i32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ct.POINTER(ct.c_int))


@dataclass(frozen=True)
class RpyConfig:
    """Configuration for dense generalized RPY Stokes hydrodynamics operators."""

    eta: float
    precision: Literal["auto", "mixed_ir", "fp64"] = "auto"
    ir_tol: float = 1.0e-13
    fallback_tol: float = 1.0e-11
    max_ir_iters: int = 8
    device_id: int = 0
    pinned_staging_mb: int = 16
    fmad: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> RpyConfig:
        """Strictly validate all physical, numerical, and device parameters."""
        if not _is_real_finite(self.eta) or float(self.eta) <= 0.0:
            raise ValueError(f"eta must be a finite positive real number, got {self.eta!r}")
        if not isinstance(self.precision, str) or self.precision not in VALID_RPY_PRECISIONS:
            raise ValueError(
                f"precision must be one of {VALID_RPY_PRECISIONS}, got {self.precision!r}"
            )
        if not _is_real_finite(self.ir_tol) or float(self.ir_tol) <= 0.0:
            raise ValueError(f"ir_tol must be finite and > 0, got {self.ir_tol!r}")
        if not _is_real_finite(self.fallback_tol) or float(self.fallback_tol) <= 0.0:
            raise ValueError(f"fallback_tol must be finite and > 0, got {self.fallback_tol!r}")
        if not (float(self.ir_tol) <= float(self.fallback_tol) < _CERTIFIED_RESIDUAL_MAX):
            raise ValueError(
                "Require 0 < ir_tol <= fallback_tol < 1e-7, "
                f"got ir_tol={self.ir_tol!r}, fallback_tol={self.fallback_tol!r}"
            )
        if not _is_strict_int(self.max_ir_iters) or int(self.max_ir_iters) < 0:
            raise ValueError(
                f"max_ir_iters must be a strict int >= 0, got {self.max_ir_iters!r}"
            )
        if not _is_strict_int(self.device_id) or int(self.device_id) < 0:
            raise ValueError(f"device_id must be a strict int >= 0, got {self.device_id!r}")
        if not _is_strict_int(self.pinned_staging_mb) or int(self.pinned_staging_mb) < 1:
            raise ValueError(
                f"pinned_staging_mb must be a strict int >= 1, got {self.pinned_staging_mb!r}"
            )
        if not isinstance(self.fmad, bool):
            raise ValueError(f"fmad must be a bool, got {self.fmad!r}")
        return self


@dataclass(frozen=True)
class RpySolveResult:
    """Certified result of a dense RPY resistance solve ``M F = J``, ``R = c J^T F``."""

    R: np.ndarray
    forces: np.ndarray
    rel_residual: float
    reciprocity_err: float
    ir_iters: int
    used_fp64_fallback: bool


# ---------------------------------------------------------------------------
# Strict Shared Pre-Launch Input Guards
# ---------------------------------------------------------------------------


def _validate_xyz_radii(xyz: Any, radii: Any) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(xyz, dtype=np.float64)
    rad = np.asarray(radii, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError(f"xyz must have shape (n, 3) with n >= 1, got {pts.shape}")
    n = int(pts.shape[0])
    if rad.shape != (n,):
        raise ValueError(f"radii must have shape ({n},), got {rad.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("xyz contains non-finite values")
    if not np.all(np.isfinite(rad)):
        raise ValueError("radii contains non-finite values")
    if float(np.min(rad)) <= 0.0:
        raise ValueError(f"radii must be strictly positive, got min={float(np.min(rad))!r}")
    return np.ascontiguousarray(pts, dtype=np.float64), np.ascontiguousarray(rad, dtype=np.float64)


def _validate_group_coupling_copies(
    n: int,
    group_ids: Any,
    coupling: Any,
    copies: Any,
) -> tuple[np.ndarray, int, int]:
    if not _is_strict_int(coupling) or int(coupling) not in (0, 1, 2):
        raise ValueError(f"coupling must be a strict int in (0, 1, 2), got {coupling!r}")
    if not _is_strict_int(copies) or int(copies) < 1:
        raise ValueError(f"copies must be a strict int >= 1, got {copies!r}")
    if group_ids is None:
        grp = np.zeros(n, dtype=np.int32)
    else:
        raw = np.asarray(group_ids)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"group_ids must have an integer dtype, got {raw.dtype}")
        if raw.shape != (n,):
            raise ValueError(f"group_ids must have shape ({n},), got {raw.shape}")
        if int(np.min(raw)) < -(1 << 31) or int(np.max(raw)) >= (1 << 31):
            raise ValueError("group_ids values exceed signed 32-bit integer range")
        grp = np.ascontiguousarray(raw, dtype=np.int32)
    return grp, int(coupling), int(copies)


def _validate_jac(jac: Any, expected_rows: int, *, name: str = "jac") -> np.ndarray:
    arr = np.asarray(jac, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] < 1:
        raise ValueError(
            f"{name} must have shape ({expected_rows}, k) with k >= 1, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    col_max = np.max(np.abs(arr), axis=0)
    if float(np.max(col_max)) <= 0.0:
        raise ValueError(f"{name} must have strictly positive Frobenius norm")
    zero_cols = np.flatnonzero(col_max <= 0.0)
    if zero_cols.size > 0:
        raise ValueError(
            f"{name} contains zero-norm motion column(s): {zero_cols.tolist()}"
        )
    return np.asfortranarray(arr, dtype=np.float64)


def _validate_spin_for_coupled_factors(spin: Any, m: int, n_tr: int) -> np.ndarray:
    spin_arr = np.asarray(spin, dtype=np.float64)
    if spin_arr.ndim != 2 or spin_arr.shape[0] != m or spin_arr.shape[1] < n_tr:
        raise ValueError(
            f"spin must have shape ({m}, n_tot) with n_tot >= {n_tr}, got {spin_arr.shape}"
        )
    if not np.all(np.isfinite(spin_arr)):
        raise ValueError("spin contains non-finite values")
    n_tot = int(spin_arr.shape[1])
    if n_tot > n_tr:
        tail_col_max = np.max(np.abs(spin_arr[:, n_tr:]), axis=0)
        zero_cols = np.flatnonzero(tail_col_max <= 0.0)
        if zero_cols.size > 0:
            bad_cols = (zero_cols + n_tr).tolist()
            raise ValueError(
                f"spin contains zero-norm trailing motion column(s): {bad_cols}"
            )
    return np.asfortranarray(spin_arr, dtype=np.float64)


def _validate_tangents_and_shells(
    xyz: Any,
    radii: Any,
    tangents: Any,
    *,
    torque_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    pts, rad = _validate_xyz_radii(xyz, radii)
    n = int(pts.shape[0])
    tan = np.asarray(tangents, dtype=np.float64)
    if tan.ndim != 2 or tan.shape[1] != 3 or not (1 <= tan.shape[0] <= n):
        raise ValueError(
            f"tangents must have shape (m, 3) with 1 <= m <= {n}, got {tan.shape}"
        )
    if not np.all(np.isfinite(tan)):
        raise ValueError("tangents contains non-finite values")
    norms = np.linalg.norm(tan, axis=1)
    max_unit_err = float(np.max(np.abs(norms - 1.0)))
    if not math.isfinite(max_unit_err) or max_unit_err >= TANGENT_UNIT_TOL:
        raise ValueError(
            f"tangents must be unit vectors (max |norm - 1| = {max_unit_err:.3e} >= 1e-12)"
        )
    m = int(tan.shape[0])
    tail_rad = rad[n - m :]
    if not bool(np.all(tail_rad == tail_rad[-1])):
        raise ValueError(
            "Trailing m tangent sites must share a uniform translational force radius"
        )
    u_val: float | None = None
    if torque_radius is not None:
        if not _is_real_finite(torque_radius) or float(torque_radius) <= 0.0:
            raise ValueError(
                f"torque_radius must be None or a finite positive real, got {torque_radius!r}"
            )
        u_val = float(torque_radius)
    return pts, rad, np.ascontiguousarray(tan, dtype=np.float64), u_val


def _validate_angular_scale(angular_scale: Any) -> float:
    if not _is_real_finite(angular_scale) or float(angular_scale) <= 0.0:
        raise ValueError(
            f"angular_scale must be a finite positive real, got {angular_scale!r}"
        )
    return float(angular_scale)


def _validate_block_cuts(block_cuts: Any, dim: int) -> np.ndarray:
    raw = np.asarray(block_cuts)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"block_cuts must have an integer dtype, got {raw.dtype}")
    if raw.ndim != 1 or raw.shape[0] < 3:
        raise ValueError(
            f"block_cuts must be 1D with length >= 3 (n_blocks >= 2), got shape {raw.shape}"
        )
    vals = [int(v) for v in raw.tolist()]
    if vals[0] != 0 or vals[-1] != dim:
        raise ValueError(
            f"block_cuts must start at 0 and end at {dim}, got [{vals[0]}, ..., {vals[-1]}]"
        )
    if not all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
        raise ValueError("block_cuts must be strictly increasing")
    if vals[-1] >= (1 << 31):
        raise ValueError("block_cuts values exceed signed 32-bit integer range")
    return np.ascontiguousarray(vals, dtype=np.int32)


def _validate_precision_override(
    default_prec: Literal["auto", "mixed_ir", "fp64"],
    override: Literal["auto", "mixed_ir", "fp64"] | None,
) -> Literal["auto", "mixed_ir", "fp64"]:
    if override is None:
        return default_prec
    if not isinstance(override, str) or override not in VALID_RPY_PRECISIONS:
        raise ValueError(
            f"precision must be one of {VALID_RPY_PRECISIONS}, got {override!r}"
        )
    return override  # type: ignore[return-value]


def _max_col_rel_residual(residual: np.ndarray, rhs: np.ndarray) -> float:
    """Exact ``max_c ||residual[:, c]||_2 / ||rhs[:, c]||_2`` with sticky NaN & fail-closed inf.

    Uses per-column max-abs scaling so tiny or huge finite columns never spuriously
    underflow or overflow, propagates any ``NaN`` stickily, and returns ``+inf`` if any
    column of ``rhs`` has zero 2-norm or any column of ``residual`` has infinite norm.
    """
    if residual.ndim != 2 or rhs.ndim != 2 or residual.shape[1] != rhs.shape[1]:
        raise ValueError(
            f"Incompatible shapes for per-column residual: {residual.shape} vs {rhs.shape}"
        )
    if residual.shape[1] == 0:
        return math.inf
    if bool(np.any(np.isnan(residual))) or bool(np.any(np.isnan(rhs))):
        return math.nan
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        s_r = np.max(np.abs(residual), axis=0)
        s_b = np.max(np.abs(rhs), axis=0)
        if bool(np.any(np.isnan(s_r))) or bool(np.any(np.isnan(s_b))):
            return math.nan
        max_rel = 0.0
        for c in range(int(residual.shape[1])):
            sr = float(s_r[c])
            sb = float(s_b[c])
            if math.isnan(sr) or math.isnan(sb) or math.isinf(sb):
                return math.nan
            if math.isinf(sr) or not (sb > 0.0):
                max_rel = math.inf
                continue
            if sr == 0.0:
                continue
            r_scaled = residual[:, c] / sr
            b_scaled = rhs[:, c] / sb
            sum_r = float(np.dot(r_scaled, r_scaled))
            sum_b = float(np.dot(b_scaled, b_scaled))
            ratio = (sr / sb) * math.sqrt(sum_r / sum_b)
            if math.isnan(ratio):
                return math.nan
            if ratio > max_rel:
                max_rel = ratio
        return float(max_rel)


def _certify_spd_invertible(
    R_in: np.ndarray,
    label: str,
    *,
    rcond_min: float = _CERTIFIED_R_RCOND_MIN,
) -> np.ndarray:
    """Certify a resistance matrix is finite, symmetric, SPD, and cleanly invertible.

    Symmetrically equilibrates ``R`` to unit diagonal (``R_hat = D^{-1/2} R D^{-1/2}``)
    so certification is invariant to arbitrary per-column units/scales, then requires
    ``lam_min(R_hat) > 0``, ``lam_min(R_hat) / lam_max(R_hat) >= rcond_min``, and a
    successful Cholesky factorization of ``R_hat``.
    """
    if R_in.ndim != 2 or R_in.shape[0] != R_in.shape[1] or R_in.shape[0] < 1:
        raise RpyMobilityError(f"{label} must be a non-empty square matrix, got {R_in.shape}")
    if not np.all(np.isfinite(R_in)):
        raise RpyMobilityError(f"{label} contains non-finite values")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        R = np.ascontiguousarray(0.5 * (R_in + R_in.T), dtype=np.float64)
        if not np.all(np.isfinite(R)):
            raise RpyMobilityError(
                f"{label} overflowed to non-finite values on symmetrization"
            )
        diag = np.diag(R)
        if not np.all(np.isfinite(diag)) or float(np.min(diag)) <= 0.0:
            min_diag = float(np.min(diag)) if diag.size else math.nan
            raise RpyMobilityError(
                f"{label} diagonal certification failed: min_diag={min_diag:.3e} <= 0"
            )
        scale = np.sqrt(diag)
        if not np.all(np.isfinite(scale)) or float(np.min(scale)) <= 0.0:
            raise RpyMobilityError(
                f"{label} diagonal equilibration scale is non-positive or non-finite"
            )
        R_hat = (R / scale[:, None]) / scale[None, :]
        R_hat = np.ascontiguousarray(0.5 * (R_hat + R_hat.T), dtype=np.float64)
        np.fill_diagonal(R_hat, 1.0)
    if not np.all(np.isfinite(R_hat)):
        raise RpyMobilityError(f"{label} equilibrated matrix contains non-finite values")
    try:
        eigs = np.linalg.eigvalsh(R_hat)
    except np.linalg.LinAlgError as exc:
        raise RpyMobilityError(f"{label} eigenvalue certification failed: {exc}") from exc
    if not np.all(np.isfinite(eigs)):
        raise RpyMobilityError(f"{label} equilibrated eigenvalues are non-finite")
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    rcond_hat = (lam_min / lam_max) if (lam_min > 0.0 and lam_max > 0.0) else 0.0
    if not (
        lam_min > 0.0
        and lam_max > 0.0
        and math.isfinite(rcond_hat)
        and rcond_hat >= rcond_min
    ):
        raise RpyMobilityError(
            f"{label} invertibility certification failed: "
            f"lam_min_hat={lam_min:.3e}, lam_max_hat={lam_max:.3e}, "
            f"rcond_hat={rcond_hat:.3e} < {rcond_min:.3e}"
        )
    try:
        L_hat, _ = sla.cho_factor(R_hat, lower=True, overwrite_a=False, check_finite=False)
    except sla.LinAlgError as exc:
        raise RpyMobilityError(
            f"{label} equilibrated Cholesky certification failed "
            f"(rcond_hat={rcond_hat:.3e}): {exc}"
        ) from exc
    if not np.all(np.isfinite(L_hat)) or float(np.min(np.diag(L_hat))) <= 0.0:
        raise RpyMobilityError(
            f"{label} equilibrated Cholesky factor has non-positive or non-finite pivot"
        )
    return R


def _equilibrated_reciprocity_err(R_raw: np.ndarray, R_sym: np.ndarray) -> float:
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        scale = np.sqrt(np.diag(R_sym))
        asym = (np.abs(R_raw - R_raw.T) / scale[:, None]) / scale[None, :]
        return float(np.max(asym))


def _certify_resistance_solve(
    R_raw: np.ndarray,
    forces: np.ndarray,
    rel_residual: float,
    ir_iters: int,
    used_fp64_fallback: bool,
) -> RpySolveResult:
    if (
        not math.isfinite(rel_residual)
        or not np.all(np.isfinite(R_raw))
        or not np.all(np.isfinite(forces))
    ):
        raise RpyMobilityError(
            f"Non-finite resistance solution or residual (rel_residual={rel_residual!r})"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        raw_max = float(np.max(np.abs(R_raw)))
        reciprocity_err = (
            float(np.max(np.abs(R_raw - R_raw.T)) / raw_max) if raw_max > 0.0 else math.inf
        )
    if not (
        math.isfinite(reciprocity_err)
        and rel_residual < _CERTIFIED_RESIDUAL_MAX
        and reciprocity_err < _CERTIFIED_RESIDUAL_MAX
    ):
        raise RpyMobilityError(
            "Resistance certification failed: "
            f"rel_residual={rel_residual:.3e}, reciprocity_err={reciprocity_err:.3e}"
        )
    R = _certify_spd_invertible(R_raw, "Resistance matrix")
    eq_reciprocity_err = _equilibrated_reciprocity_err(R_raw, R)
    if not (math.isfinite(eq_reciprocity_err) and eq_reciprocity_err < _CERTIFIED_RESIDUAL_MAX):
        raise RpyMobilityError(
            "Resistance equilibrated reciprocity certification failed: "
            f"eq_reciprocity_err={eq_reciprocity_err:.3e}"
        )
    return RpySolveResult(
        R=R,
        forces=forces,
        rel_residual=float(rel_residual),
        reciprocity_err=float(reciprocity_err),
        ir_iters=int(ir_iters),
        used_fp64_fallback=bool(used_fp64_fallback),
    )


# ---------------------------------------------------------------------------
# Independent 32-Point Gauss-Legendre Split-Shell Stokeslet Oracle
# ---------------------------------------------------------------------------


def _gl_integrate_interval(
    fn,
    lo: float,
    hi: float,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> float:
    half = 0.5 * (hi - lo)
    if half == 0.0:
        return 0.0
    mid = 0.5 * (hi + lo)
    mu = mid + half * nodes
    return float(half * np.dot(weights, fn(mu)))


def gauss_legendre_split_shell_rpy_reference(
    xyz: np.ndarray,
    radii: np.ndarray,
    tangents: np.ndarray,
    *,
    eta: float,
    torque_radius: float | None = None,
    n_quad: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Gauss-Legendre sphere-averaged Stokeslet/rotlet oracle for Eqs. 3.2-3.5.

    Integrates the exact interior/exterior rotational velocity field of a spherical
    torque shell of radius ``a`` (equal-shell ``a = radii[-1]`` or split-shell
    ``a = torque_radius``) over each translational force shell of radius ``b_j`` and
    each partner torque shell of radius ``a`` using ``n_quad``-point Gauss-Legendre
    quadrature split at the exact shell-intersection cosine ``mu_*``. Does not use the
    closed-form Zuk et al. (2014) overlap polynomials, providing an independent
    numerical reference accurate to ``< 1e-14``.
    """
    if not _is_real_finite(eta) or float(eta) <= 0.0:
        raise ValueError(f"eta must be a finite positive real, got {eta!r}")
    if not _is_strict_int(n_quad) or int(n_quad) < 4:
        raise ValueError(f"n_quad must be a strict int >= 4, got {n_quad!r}")

    pts, rad, tan, u_val = _validate_tangents_and_shells(
        xyz, radii, tangents, torque_radius=torque_radius
    )
    n = int(pts.shape[0])
    m = int(tan.shape[0])
    a = float(rad[-1]) if u_val is None else u_val
    mu_r = 1.0 / (8.0 * math.pi * float(eta))
    rr = mu_r / (a**3)

    gl_x, gl_w = np.polynomial.legendre.leggauss(int(n_quad))

    n_lead = n - m
    if n_lead > 1:
        lead_diff = pts[:n_lead, None, :] - pts[None, :n_lead, :]
        lead_dist = np.sqrt(np.sum(lead_diff * lead_diff, axis=2))
        np.fill_diagonal(lead_dist, math.inf)
        if not bool(np.all(lead_dist >= COINCIDENT_SITE_TOL)):
            raise RpyMobilityError(decode_rpy_error(2))

    G = np.zeros((3 * n, m), dtype=np.float64, order="F")
    D = np.zeros((m, m), dtype=np.float64, order="F")

    for k in range(m):
        i = n - m + k
        vk = tan[k]
        D[k, k] = rr
        for j in range(n):
            if i == j:
                continue
            dvec = pts[i] - pts[j]
            r = float(np.linalg.norm(dvec))
            if not (r >= COINCIDENT_SITE_TOL):
                raise RpyMobilityError(
                    f"Coincident sites detected between indices {i} and {j} (r={r:.3e})"
                )
            b = float(rad[j])

            # Cancellation-free sphere average over force shell S_b of the exact
            # interior/exterior rotational field from torque shell S_a.
            if r <= a - b:
                # Force shell S_b lies entirely inside torque shell S_a (constant field rr):
                # odd -b*mu term integrates to 0 on symmetric [-1, 1], leaving exact 0.5*rr.
                coeff = _gl_integrate_interval(
                    lambda mu: 0.5 * rr * np.ones_like(mu),
                    -1.0,
                    1.0,
                    gl_x,
                    gl_w,
                )
            elif r <= b - a and r <= 0.5 * b:
                # Torque shell S_a lies well inside force shell S_b (rho >= 0.5*b everywhere):
                # subtract constant mu_r/b^3 so the factor of r cancels analytically as r -> 0.
                def _tr_incl_mu(mu: np.ndarray, r_v: float = r, b_v: float = b) -> np.ndarray:
                    rho = np.sqrt((b_v - r_v * mu) ** 2 + (r_v * r_v) * (1.0 - mu * mu))
                    df_over_r = (
                        -mu_r
                        * (r_v - 2.0 * b_v * mu)
                        * (rho * rho + rho * b_v + b_v * b_v)
                        / ((b_v**3) * (rho**3) * (rho + b_v))
                    )
                    return 0.5 * df_over_r * (r_v - b_v * mu)

                coeff = (mu_r / (b**3)) + _gl_integrate_interval(
                    _tr_incl_mu, -1.0, 1.0, gl_x, gl_w
                )
            elif r < a + b and a >= abs(r - b) and r < 0.5 * a:
                # Deeply overlapping shells (r < 0.5*a, rho in [a, r + b]): subtract constant
                # rr over [-1, 1] (whose exact integral of 0.5*rr*(r - b*mu) is rr*r) so the
                # interior vanishes identically and the exterior difference has O(rho - a)
                # amplitude, eliminating interior/exterior cancellation as r / a -> 0.
                u_hi = math.log1p((r + (b - a)) / a)

                def _tr_diff_u(u: np.ndarray, r_v: float = r, b_v: float = b) -> np.ndarray:
                    s = a * np.expm1(u)
                    rho = a + s
                    delta_b = (a - b_v) + s
                    r_minus_bmu = (r_v * r_v + delta_b * (rho + b_v)) / (2.0 * r_v)
                    df = -rr * s * (rho * rho + rho * a + a * a) / (rho**3)
                    jac = (rho * rho) / (r_v * b_v)
                    return 0.5 * df * r_minus_bmu * jac

                coeff = rr + _gl_integrate_interval(_tr_diff_u, 0.0, u_hi, gl_x, gl_w) / r
            else:
                # Moderate overlap (r >= 0.5*a) or purely exterior shells:
                # split at mu_* and integrate exterior in u = ln(rho / rho_lo).
                i_tr = 0.0
                if r < a + b and a >= abs(r - b):
                    mu_int_lo = max(
                        -1.0, min(1.0, (r * r + (b - a) * (b + a)) / (2.0 * r * b))
                    )
                    i_tr += _gl_integrate_interval(
                        lambda mu, r_v=r, b_v=b: 0.5 * rr * (r_v - b_v * mu),
                        mu_int_lo,
                        1.0,
                        gl_x,
                        gl_w,
                    )
                if r < a + b and a >= abs(r - b):
                    rho_lo = a
                    u_hi = math.log1p((r + (b - a)) / a)
                elif r >= b:
                    rho_lo = r - b
                    u_hi = math.log1p((2.0 * b) / rho_lo)
                else:
                    rho_lo = b - r
                    u_hi = math.log1p((2.0 * r) / rho_lo)

                def _tr_ext_u(
                    u: np.ndarray, r_v: float = r, b_v: float = b, rlo: float = rho_lo
                ) -> np.ndarray:
                    s = rlo * np.expm1(u)
                    rho = rlo + s
                    delta_b = (rlo - b_v) + s
                    r_minus_bmu = (r_v * r_v + delta_b * (rho + b_v)) / (2.0 * r_v)
                    jac = (rho * rho) / (r_v * b_v)
                    return 0.5 * (mu_r / (rho**3)) * r_minus_bmu * jac

                i_tr += _gl_integrate_interval(_tr_ext_u, 0.0, u_hi, gl_x, gl_w)
                coeff = i_tr / r

            G[3 * j : 3 * j + 3, k] = coeff * np.cross(dvec, vk)

            if j >= n - m and j < i:
                l_idx = j - (n - m)
                wl = tan[l_idx]

                if r < 2.0 * a:
                    # Overlapping torque shells (rho in [a, a + r]): subtract constant rr
                    # over [-1, 1] (exact integral rr for both parallel and perpendicular).
                    u_r_hi = math.log1p(r / a)

                    def _rr_par_diff_u(u: np.ndarray, r_v: float = r) -> np.ndarray:
                        s = a * np.expm1(u)
                        rho = a + s
                        mu = (r_v / (2.0 * a)) - (s / r_v) * (1.0 + 0.5 * (s / a))
                        df = -rr * s * (rho * rho + rho * a + a * a) / (rho**3)
                        jac = (rho * rho) / (r_v * a)
                        return 0.75 * df * (1.0 - mu * mu) * jac

                    def _rr_perp_diff_u(u: np.ndarray, r_v: float = r) -> np.ndarray:
                        s = a * np.expm1(u)
                        rho = a + s
                        mu = (r_v / (2.0 * a)) - (s / r_v) * (1.0 + 0.5 * (s / a))
                        df = -rr * s * (rho * rho + rho * a + a * a) / (rho**3)
                        jac = (rho * rho) / (r_v * a)
                        return 0.75 * df * (0.5 * (1.0 + mu * mu) - (r_v / a) * mu) * jac

                    d_par = rr + _gl_integrate_interval(_rr_par_diff_u, 0.0, u_r_hi, gl_x, gl_w)
                    d_perp = rr + _gl_integrate_interval(_rr_perp_diff_u, 0.0, u_r_hi, gl_x, gl_w)
                else:
                    rho_r_lo = r - a
                    u_r_hi = math.log1p((2.0 * a) / rho_r_lo)

                    def _rr_par_ext_u(
                        u: np.ndarray, r_v: float = r, rlo: float = rho_r_lo
                    ) -> np.ndarray:
                        s = rlo * np.expm1(u)
                        rho = rlo + s
                        delta_a = (rlo - a) + s
                        mu = (r_v * r_v - delta_a * (rho + a)) / (2.0 * r_v * a)
                        jac = (rho * rho) / (r_v * a)
                        return 0.75 * (mu_r / (rho**3)) * (1.0 - mu * mu) * jac

                    def _rr_perp_ext_u(
                        u: np.ndarray, r_v: float = r, rlo: float = rho_r_lo
                    ) -> np.ndarray:
                        s = rlo * np.expm1(u)
                        rho = rlo + s
                        delta_a = (rlo - a) + s
                        mu = (r_v * r_v - delta_a * (rho + a)) / (2.0 * r_v * a)
                        jac = (rho * rho) / (r_v * a)
                        return (
                            0.75
                            * (mu_r / (rho**3))
                            * (0.5 * (1.0 + mu * mu) - (r_v / a) * mu)
                            * jac
                        )

                    d_par = _gl_integrate_interval(_rr_par_ext_u, 0.0, u_r_hi, gl_x, gl_w)
                    d_perp = _gl_integrate_interval(_rr_perp_ext_u, 0.0, u_r_hi, gl_x, gl_w)

                dhat = dvec / r
                dot_vw = float(np.dot(vk, wl))
                rad_vw = float(np.dot(vk, dhat) * np.dot(wl, dhat))
                val_d = d_perp * dot_vw + (d_par - d_perp) * rad_vw
                D[k, l_idx] = val_d
                D[l_idx, k] = val_d

    return G, D


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy FP64 CPU Reference Implementation
# ---------------------------------------------------------------------------


def _assemble_translational_cpu(
    pts: np.ndarray,
    rad: np.ndarray,
    grp: np.ndarray,
    eta: float,
    coupling: int,
    copies: int,
) -> np.ndarray:
    """Assemble exact FP64 translational RPY mobility M[3n, 3n] (Zuk et al. 2014 Eq. 3.1)."""
    n = int(pts.shape[0])
    scale = 1.0 / (6.0 * math.pi * eta)

    # Unconditional coincident-site guard for k = 0 distinct pairs
    diff0 = pts[:, None, :] - pts[None, :, :]
    dist0 = np.sqrt(np.sum(diff0 * diff0, axis=2))
    np.fill_diagonal(dist0, math.inf)
    if n > 1 and not bool(np.all(dist0 >= COINCIDENT_SITE_TOL)):
        raise RpyMobilityError(decode_rpy_error(2))

    ai = rad[:, None]
    bj = rad[None, :]
    sum_ab = ai + bj
    abs_ab = np.abs(ai - bj)
    max_ab = np.maximum(ai, bj)
    prod_ab = ai * bj
    sq_sum_ab = ai * ai + bj * bj
    dm = (ai - bj) ** 2

    neg_i = grp[:, None] < 0
    neg_j = grp[None, :] < 0
    cross_part = neg_i != neg_j
    same_grp = grp[:, None] == grp[None, :]
    pos_i = ~neg_i

    blocks = np.zeros((n, 3, n, 3), dtype=np.float64)
    idx = np.arange(n)

    for k in range(copies):
        ang = float(k) * (2.0 * math.pi / float(copies))
        c = 1.0 if k == 0 else math.cos(ang)
        s = 0.0 if k == 0 else math.sin(ang)

        # Rotate source sites by Q_k around x-axis
        rot = np.empty_like(pts)
        rot[:, 0] = pts[:, 0]
        rot[:, 1] = c * pts[:, 1] - s * pts[:, 2]
        rot[:, 2] = s * pts[:, 1] + c * pts[:, 2]

        dvec = pts[:, None, :] - rot[None, :, :]
        d2 = np.sum(dvec * dvec, axis=2)
        d = np.sqrt(d2)

        active = np.ones((n, n), dtype=bool)
        if coupling < 2:
            active &= ~cross_part
        if coupling == 0:
            if k == 0:
                active &= (~pos_i) | same_grp
            else:
                active &= ~pos_i

        # Check coincident images for active pairs (i != j or k != 0)
        off_self = active.copy()
        if k == 0:
            off_self[idx, idx] = False
        if bool(np.any(off_self & (d < COINCIDENT_SITE_TOL))):
            raise RpyMobilityError(decode_rpy_error(2))

        A = np.zeros((n, n), dtype=np.float64)
        B = np.zeros((n, n), dtype=np.float64)

        if k == 0:
            self_mask = np.zeros((n, n), dtype=bool)
            self_mask[idx, idx] = True
            self_active = active & self_mask
            A[self_active] = scale / rad[idx][self_active[idx, idx]]
        else:
            self_mask = np.zeros((n, n), dtype=bool)

        pair_active = active & (~self_mask)
        far = pair_active & (d >= sum_ab)
        if np.any(far):
            d_f = d[far]
            d2_f = d2[far]
            q = sq_sum_ab[far] / d2_f
            f = 0.75 * scale / d_f
            A[far] = f * (1.0 + q / 3.0)
            B[far] = f * (1.0 - q) / d2_f

        incl = pair_active & (~far) & (d <= abs_ab)
        if np.any(incl):
            A[incl] = scale / max_ab[incl]

        ov = pair_active & (~far) & (~incl)
        if np.any(ov):
            d_o = d[ov]
            d2_o = d2[ov]
            dm_o = dm[ov]
            y1 = dm_o + 3.0 * d2_o
            z = dm_o - d2_o
            f = scale / (32.0 * prod_ab[ov] * d_o * d2_o)
            A[ov] = f * (16.0 * d_o * d2_o * sum_ab[ov] - y1 * y1)
            B[ov] = 3.0 * f * (z * z) / d2_o

        h = dvec[:, :, 0]
        l_c = dvec[:, :, 1]
        t_c = dvec[:, :, 2]
        hh = A + B * h * h
        ll = A + B * l_c * l_c
        tt = A + B * t_c * t_c
        hl = B * h * l_c
        ht = B * h * t_c
        lt = B * l_c * t_c

        blocks[:, 0, :, 0] += hh
        blocks[:, 1, :, 0] += hl
        blocks[:, 2, :, 0] += ht
        blocks[:, 0, :, 1] += c * hl + s * ht
        blocks[:, 1, :, 1] += c * ll + s * lt
        blocks[:, 2, :, 1] += c * lt + s * tt
        blocks[:, 0, :, 2] += -s * hl + c * ht
        blocks[:, 1, :, 2] += -s * ll + c * lt
        blocks[:, 2, :, 2] += -s * lt + c * tt

    M = blocks.reshape(3 * n, 3 * n)
    M = 0.5 * (M + M.T)
    return np.asfortranarray(M, dtype=np.float64)


def _assemble_axial_blocks_cpu(
    pts: np.ndarray,
    rad: np.ndarray,
    tan: np.ndarray,
    eta: float,
    torque_radius: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact FP64 tangent-spin coupling blocks (G[3n, m], D[m, m]) (Eqs. 3.2-3.5)."""
    n = int(pts.shape[0])
    m = int(tan.shape[0])
    n_lead = n - m
    scale = 1.0 / (8.0 * math.pi * eta)
    a = float(rad[-1]) if torque_radius is None else float(torque_radius)
    rr = scale / (a**3)

    if n_lead > 1:
        lead_diff = pts[:n_lead, None, :] - pts[None, :n_lead, :]
        lead_dist = np.sqrt(np.sum(lead_diff * lead_diff, axis=2))
        np.fill_diagonal(lead_dist, math.inf)
        if not bool(np.all(lead_dist >= COINCIDENT_SITE_TOL)):
            raise RpyMobilityError(decode_rpy_error(2))

    # Pair displacements dx[k, j] = x[n_lead + k] - x[j]
    dvec = pts[n_lead:, None, :] - pts[None, :, :]  # (m, n, 3)
    r2 = np.sum(dvec * dvec, axis=2)  # (m, n)
    r = np.sqrt(r2)

    k_idx = np.arange(m)
    self_mask = np.zeros((m, n), dtype=bool)
    self_mask[k_idx, n_lead + k_idx] = True

    if bool(np.any((~self_mask) & (r < COINCIDENT_SITE_TOL))):
        raise RpyMobilityError(decode_rpy_error(2))

    b = rad[None, :]  # (1, n)
    coeff = np.zeros((m, n), dtype=np.float64)
    off = ~self_mask
    far = off & (r >= a + b)
    if np.any(far):
        coeff[far] = scale / (r[far] * r2[far])

    incl = off & (~far) & (r <= np.abs(a - b))
    if np.any(incl):
        b_full = np.broadcast_to(b, (m, n))
        coeff[incl] = np.where(a > b_full[incl], rr, 0.0)

    ov = off & (~far) & (~incl)
    if np.any(ov):
        r_o = r[ov]
        r2_o = r2[ov]
        b_o = np.broadcast_to(b, (m, n))[ov]
        h = (a - b_o) + r_o
        q = (b_o - a) + r_o
        p = (a + b_o) - r_o
        coeff[ov] = (
            rr
            * (h * h)
            * (3.0 * p * q + 2.0 * b_o * h)
            / (16.0 * b_o * r_o * r2_o)
        )

    cross = np.cross(dvec, tan[:, None, :])  # (m, n, 3)
    G_mn3 = coeff[:, :, None] * cross  # (m, n, 3)
    # G has shape (3*n, m): row 3*j + c, col k
    G = np.transpose(G_mn3, (1, 2, 0)).reshape(3 * n, m)

    # D[m, m] on trailing sites
    d_tail = dvec[:, n_lead:, :]  # (m, m, 3)
    r2_t = r2[:, n_lead:]
    r_t = r[:, n_lead:]
    off_t = ~np.eye(m, dtype=bool)
    D = np.zeros((m, m), dtype=np.float64)
    D[k_idx, k_idx] = rr

    if np.any(off_t):
        dot = tan @ tan.T  # (m, m)
        v_dot_d = np.einsum("kc,klc->kl", tan, d_tail)
        w_dot_d = np.einsum("lc,klc->kl", tan, d_tail)
        radial = np.zeros((m, m), dtype=np.float64)
        radial[off_t] = (v_dot_d[off_t] * w_dot_d[off_t]) / r2_t[off_t]

        far_t = off_t & (r_t >= 2.0 * a)
        if np.any(far_t):
            D[far_t] = scale * (3.0 * radial[far_t] - dot[far_t]) / (2.0 * r_t[far_t] * r2_t[far_t])

        ov_t = off_t & (~far_t)
        if np.any(ov_t):
            u = r_t[ov_t] / a
            D[ov_t] = rr * (
                (1.0 - u * (54.0 - 5.0 * u * u) / 64.0) * dot[ov_t]
                + u * (18.0 - 3.0 * u * u) * radial[ov_t] / 64.0
            )
    D = 0.5 * (D + D.T)
    return np.asfortranarray(G, dtype=np.float64), np.asfortranarray(D, dtype=np.float64)


def _hager_higham_rcond_cpu(M: np.ndarray, cho: tuple[np.ndarray, bool]) -> tuple[float, float]:
    """Hager (1984) / Higham (1988) 1-norm reciprocal condition-number estimator."""
    dim = int(M.shape[0])
    norm1_M = float(np.max(np.sum(np.abs(M), axis=0)))
    x = np.full(dim, 1.0 / float(dim), dtype=np.float64)
    est = 0.0
    for it in range(5):
        v = sla.cho_solve(cho, x, check_finite=False)
        cur = float(np.sum(np.abs(v)))
        if it > 0 and cur <= est:
            break
        est = cur
        sgn = np.where(v >= 0.0, 1.0, -1.0)
        z = sla.cho_solve(cho, sgn, check_finite=False)
        j_hot = int(np.argmax(np.abs(z)))
        if abs(float(z[j_hot])) <= float(np.dot(z, x)):
            break
        x = np.zeros(dim, dtype=np.float64)
        x[j_hot] = 1.0
    if dim > 1:
        idx = np.arange(dim, dtype=np.float64)
        alt = np.where((np.arange(dim) & 1) == 0, 1.0, -1.0) * (1.0 + idx / float(dim - 1))
        alt /= 1.5 * float(dim)
        v_alt = sla.cho_solve(cho, alt, check_finite=False)
        est = max(est, float(np.sum(np.abs(v_alt))))
    rcond = (1.0 / (norm1_M * est)) if (norm1_M > 0.0 and est > 0.0) else 0.0
    return float(rcond), norm1_M


class DenseRpyMobilityCpu:
    """Exact NumPy/SciPy FP64 reference implementation of the dense RPY operator."""

    def __init__(self, cfg: RpyConfig) -> None:
        self._cfg = cfg.validate()
        self._closed = False

    @property
    def config(self) -> RpyConfig:
        return self._cfg

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RpyMobilityError("DenseRpyMobilityCpu has been closed")

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> DenseRpyMobilityCpu:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def mobility(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        *,
        group_ids: np.ndarray | None = None,
        coupling: int = 2,
        copies: int = 1,
    ) -> np.ndarray:
        self._ensure_open()
        pts, rad = _validate_xyz_radii(xyz, radii)
        grp, cpl, cps = _validate_group_coupling_copies(len(pts), group_ids, coupling, copies)
        return _assemble_translational_cpu(pts, rad, grp, float(self._cfg.eta), cpl, cps)

    def resistance(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        jac: np.ndarray,
        *,
        group_ids: np.ndarray | None = None,
        coupling: int = 2,
        copies: int = 1,
        precision: Literal["auto", "mixed_ir", "fp64"] | None = None,
    ) -> RpySolveResult:
        self._ensure_open()
        _validate_precision_override(self._cfg.precision, precision)
        pts, rad = _validate_xyz_radii(xyz, radii)
        grp, cpl, cps = _validate_group_coupling_copies(len(pts), group_ids, coupling, copies)
        J = _validate_jac(jac, 3 * len(pts), name="jac")
        M = _assemble_translational_cpu(pts, rad, grp, float(self._cfg.eta), cpl, cps)
        try:
            cho = sla.cho_factor(M, lower=True, overwrite_a=False, check_finite=False)
            F = np.asfortranarray(sla.cho_solve(cho, J, check_finite=False), dtype=np.float64)
        except sla.LinAlgError as exc:
            raise RpyMobilityError(f"CPU Cholesky factorization failed: {exc}") from exc
        with np.errstate(over="ignore", invalid="ignore"):
            rel_res = _max_col_rel_residual(M @ F - J, J)
            R_raw = float(cps) * (J.T @ F)
        return _certify_resistance_solve(R_raw, F, rel_res, 0, False)

    def axial_blocks(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        *,
        torque_radius: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_open()
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        return _assemble_axial_blocks_cpu(pts, rad, tan, float(self._cfg.eta), u_val)

    def joint_mobility(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        *,
        angular_scale: float,
        torque_radius: float | None = None,
    ) -> np.ndarray:
        self._ensure_open()
        s_a = _validate_angular_scale(angular_scale)
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        n = len(pts)
        m = len(tan)
        d = 3 * n
        M_tt = _assemble_translational_cpu(
            pts, rad, np.zeros(n, dtype=np.int32), float(self._cfg.eta), 2, 1
        )
        G, D = _assemble_axial_blocks_cpu(pts, rad, tan, float(self._cfg.eta), u_val)
        M_aug = np.empty((d + m, d + m), dtype=np.float64, order="F")
        M_aug[:d, :d] = M_tt
        M_aug[:d, d:] = s_a * G
        M_aug[d:, :d] = s_a * G.T
        M_aug[d:, d:] = (s_a * s_a) * D
        return M_aug

    def joint_resistance(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        jac_aug: np.ndarray,
        *,
        angular_scale: float,
        torque_radius: float | None = None,
        precision: Literal["auto", "mixed_ir", "fp64"] | None = None,
    ) -> RpySolveResult:
        self._ensure_open()
        _validate_precision_override(self._cfg.precision, precision)
        s_a = _validate_angular_scale(angular_scale)
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        tot = 3 * len(pts) + len(tan)
        J_aug = _validate_jac(jac_aug, tot, name="jac_aug")
        M_aug = self.joint_mobility(
            pts, rad, tan, angular_scale=s_a, torque_radius=u_val
        )
        try:
            cho = sla.cho_factor(M_aug, lower=True, overwrite_a=False, check_finite=False)
            F = np.asfortranarray(sla.cho_solve(cho, J_aug, check_finite=False), dtype=np.float64)
        except sla.LinAlgError as exc:
            raise RpyMobilityError(f"CPU joint Cholesky factorization failed: {exc}") from exc
        with np.errstate(over="ignore", invalid="ignore"):
            rel_res = _max_col_rel_residual(M_aug @ F - J_aug, J_aug)
            R_raw = J_aug.T @ F
        return _certify_resistance_solve(R_raw, F, rel_res, 0, False)

    def coupled_spin_factors(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        jac_tr: np.ndarray,
        spin: np.ndarray,
        *,
        angular_scale: float,
        torque_radius: float | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        s_a = _validate_angular_scale(angular_scale)
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        n = len(pts)
        m = len(tan)
        d = 3 * n
        J_tr = _validate_jac(jac_tr, d, name="jac_tr")
        n_tr = int(J_tr.shape[1])

        spin_arr = _validate_spin_for_coupled_factors(spin, m, n_tr)
        n_tot = int(spin_arr.shape[1])

        A = self.joint_mobility(pts, rad, tan, angular_scale=s_a, torque_radius=u_val)
        rhs = np.zeros((d + m, n_tot), dtype=np.float64, order="F")
        rhs[:d, :n_tr] = J_tr
        rhs[d:, :] = s_a * spin_arr

        try:
            L = np.linalg.cholesky(A)
        except np.linalg.LinAlgError as exc:
            raise RpyMobilityError(f"CPU augmented Cholesky failed: {exc}") from exc

        min_diag_L = float(np.min(np.diag(L[:d, :d])))
        min_diag_LS = float(np.min(np.diag(L[d:, d:]))) / s_a

        with np.errstate(over="ignore", invalid="ignore"):
            fields = sla.solve_triangular(L, rhs, lower=True, check_finite=False)
            zero_pad_err = float(np.max(np.abs(fields[:d, n_tr:]))) if n_tot > n_tr else 0.0
            applied = sla.solve_triangular(L.T, fields, lower=False, check_finite=False)

            Y = np.asfortranarray(fields[:d, :n_tr], dtype=np.float64)
            Z = np.asfortranarray(fields[d:, :], dtype=np.float64)
            bare = np.asfortranarray(
                sla.solve_triangular(L[:d, :d].T, Y, lower=False, check_finite=False),
                dtype=np.float64,
            )
            forces = np.asfortranarray(applied[:d, :], dtype=np.float64)
            torque = np.asfortranarray(s_a * applied[d:, :], dtype=np.float64)

            R_raw = fields.T @ fields
            R_bare_raw = Y.T @ Y
            R_extra_raw = Z.T @ Z
            R_extra = np.ascontiguousarray(0.5 * (R_extra_raw + R_extra_raw.T), dtype=np.float64)

            err_lt = _max_col_rel_residual(L.T @ applied - fields, fields)
            diff_full = A @ applied - rhs
            err_full = _max_col_rel_residual(diff_full, rhs)
            err_top = _max_col_rel_residual(diff_full[:d, :], rhs)
            err_bot = _max_col_rel_residual(diff_full[d:, :], rhs)
            err_bare = _max_col_rel_residual(A[:d, :d] @ bare - J_tr, J_tr)

        arrays_finite = all(
            bool(np.all(np.isfinite(arr)))
            for arr in (Y, Z, bare, forces, torque, R_raw, R_bare_raw, R_extra)
        )
        scalars_finite = all(
            math.isfinite(val)
            for val in (
                min_diag_L,
                min_diag_LS,
                err_lt,
                err_full,
                err_bare,
                err_top,
                err_bot,
                zero_pad_err,
            )
        )
        if not (
            arrays_finite
            and scalars_finite
            and min_diag_L > 0.0
            and min_diag_LS > 0.0
            and err_full < _CERTIFIED_RESIDUAL_MAX
            and err_lt < _CERTIFIED_RESIDUAL_MAX
            and err_bare < _CERTIFIED_RESIDUAL_MAX
            and zero_pad_err < 1.0e-12
        ):
            raise RpyMobilityError(
                "Coupled spin factor certification failed: "
                f"err_full={err_full:.3e}, err_lt={err_lt:.3e}, err_bare={err_bare:.3e}, "
                f"min_diag_L={min_diag_L:.3e}, min_diag_LS={min_diag_LS:.3e}"
            )
        R = _certify_spd_invertible(R_raw, "Coupled spin resistance matrix R")
        R_bare = _certify_spd_invertible(R_bare_raw, "Bare translational resistance matrix R_bare")

        return {
            "Y": Y,
            "Z": Z,
            "bare": bare,
            "forces": forces,
            "torque": torque,
            "R": R,
            "R_bare": R_bare,
            "R_extra": R_extra,
            "min_diag_L": min_diag_L,
            "min_diag_LS": min_diag_LS,
            "err_lt": err_lt,
            "err_full": err_full,
            "err_bare": err_bare,
            "err_top": err_top,
            "err_bot": err_bot,
            "zero_pad_err": zero_pad_err,
        }

    def ordered_block_resolve(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        group_ids: np.ndarray | None,
        block_cuts: np.ndarray,
        jac_probe: np.ndarray,
        jac_all: np.ndarray,
    ) -> dict[str, Any]:
        self._ensure_open()
        pts, rad = _validate_xyz_radii(xyz, radii)
        n = len(pts)
        dim = 3 * n
        grp, _, _ = _validate_group_coupling_copies(n, group_ids, 2, 1)
        cuts = _validate_block_cuts(block_cuts, dim)
        J_probe = _validate_jac(jac_probe, dim, name="jac_probe")
        J_all = _validate_jac(jac_all, dim, name="jac_all")
        n_blocks = len(cuts) - 1
        lead_dim = int(cuts[-2])

        M = _assemble_translational_cpu(pts, rad, grp, float(self._cfg.eta), 2, 1)

        # Stage 1: block-diagonal solve
        F_block = np.empty_like(J_probe, order="F")
        app0 = np.empty_like(J_probe, order="F")
        with np.errstate(over="ignore", invalid="ignore"):
            for b in range(n_blocks):
                a0, a1 = int(cuts[b]), int(cuts[b + 1])
                Mb = M[a0:a1, a0:a1]
                try:
                    cb = sla.cho_factor(Mb, lower=True, overwrite_a=False, check_finite=False)
                except sla.LinAlgError as exc:
                    raise RpyMobilityError(f"Block {b} Cholesky failed: {exc}") from exc
                F_block[a0:a1, :] = sla.cho_solve(cb, J_probe[a0:a1, :], check_finite=False)
                app0[a0:a1, :] = Mb @ F_block[a0:a1, :]
            res_block = _max_col_rel_residual(app0 - J_probe, J_probe)

            # Full Cholesky factor L of untouched M
            try:
                cho_full = sla.cho_factor(M, lower=True, overwrite_a=False, check_finite=False)
            except sla.LinAlgError as exc:
                raise RpyMobilityError(f"Full Cholesky failed: {exc}") from exc

            # Stage 2: leading-subset coupled + final block isolated
            F_lead = F_block.copy(order="F")
            L_lead = cho_full[0][:lead_dim, :lead_dim]
            F_lead[:lead_dim, :] = sla.cho_solve(
                (L_lead, True), J_probe[:lead_dim, :], check_finite=False
            )

            # Bilinear form 0 -> 1
            app1_f0 = np.empty_like(J_probe, order="F")
            app1_f0[:lead_dim, :] = M[:lead_dim, :lead_dim] @ F_block[:lead_dim, :]
            app1_f0[lead_dim:, :] = M[lead_dim:, lead_dim:] @ F_block[lead_dim:, :]
            form_01 = np.ascontiguousarray(F_lead.T @ (app0 - app1_f0), dtype=np.float64)

            app1 = np.empty_like(J_probe, order="F")
            app1[:lead_dim, :] = M[:lead_dim, :lead_dim] @ F_lead[:lead_dim, :]
            app1[lead_dim:, :] = M[lead_dim:, lead_dim:] @ F_lead[lead_dim:, :]
            res_lead = _max_col_rel_residual(app1 - J_probe, J_probe)

            # Stage 3: full coupled solves
            F_full = np.asfortranarray(
                sla.cho_solve(cho_full, J_probe, check_finite=False), dtype=np.float64
            )
            F_all = np.asfortranarray(
                sla.cho_solve(cho_full, J_all, check_finite=False), dtype=np.float64
            )

            form_12 = np.ascontiguousarray(F_full.T @ (app1 - M @ F_lead), dtype=np.float64)
            res_full = _max_col_rel_residual(M @ F_full - J_probe, J_probe)
            res_all = _max_col_rel_residual(M @ F_all - J_all, J_all)

            R_block_raw = J_probe.T @ F_block
            R_lead_raw = J_probe.T @ F_lead
            R_full_raw = J_probe.T @ F_full
            R_all_raw = J_all.T @ F_all

        rcond, norm1_M = _hager_higham_rcond_cpu(M, cho_full)
        arrays_finite = all(
            bool(np.all(np.isfinite(arr)))
            for arr in (
                F_block,
                F_lead,
                F_full,
                F_all,
                R_block_raw,
                R_lead_raw,
                R_full_raw,
                R_all_raw,
                form_01,
                form_12,
            )
        )
        if not (
            arrays_finite
            and math.isfinite(rcond)
            and rcond > 0.0
            and math.isfinite(norm1_M)
            and norm1_M > 0.0
            and all(math.isfinite(r) for r in (res_block, res_lead, res_full, res_all))
            and max(res_block, res_lead, res_full, res_all) < _CERTIFIED_RESIDUAL_MAX
        ):
            raise RpyMobilityError(
                f"CPU ordered_block_resolve certification failed (rcond={rcond!r}, "
                f"res_block={res_block:.3e}, res_lead={res_lead:.3e}, "
                f"res_full={res_full:.3e}, res_all={res_all:.3e}, "
                f"arrays_finite={arrays_finite})"
            )
        R_block = _certify_spd_invertible(R_block_raw, "Ordered block resistance R_block")
        R_lead = _certify_spd_invertible(R_lead_raw, "Ordered block resistance R_lead")
        R_full = _certify_spd_invertible(R_full_raw, "Ordered block resistance R_full")
        R_all = _certify_spd_invertible(R_all_raw, "Ordered block resistance R_all")
        for lbl, R_r, R_s in (
            ("R_block", R_block_raw, R_block),
            ("R_lead", R_lead_raw, R_lead),
            ("R_full", R_full_raw, R_full),
            ("R_all", R_all_raw, R_all),
        ):
            eq_rec = _equilibrated_reciprocity_err(R_r, R_s)
            if not (math.isfinite(eq_rec) and eq_rec < _CERTIFIED_RESIDUAL_MAX):
                raise RpyMobilityError(
                    f"CPU ordered_block_resolve {lbl} reciprocity failed: {eq_rec:.3e}"
                )

        return {
            "F_block": F_block,
            "F_lead": F_lead,
            "F_full": F_full,
            "F_all": F_all,
            "R_block": R_block,
            "R_lead": R_lead,
            "R_full": R_full,
            "R_all": R_all,
            "form_block_to_lead": form_01,
            "form_lead_to_full": form_12,
            "rcond": rcond,
            "norm1_M": norm1_M,
            "res_block": res_block,
            "res_lead": res_lead,
            "res_full": res_full,
            "res_all": res_all,
        }


# ---------------------------------------------------------------------------
# Content-Addressed NVCC Compilation Cache & Persistent CUDA Operator
# ---------------------------------------------------------------------------

_DLL_CACHE_LOCK = threading.Lock()
_DLL_CACHE: dict[tuple[str, bool, str], tuple[ct.CDLL, Path, PtxasDiagnostics | None]] = {}


def _bind_rpy_cdll(so_path: Path) -> ct.CDLL:
    dll = ct.CDLL(str(so_path))
    p_f64 = ct.POINTER(ct.c_double)
    p_i32 = ct.POINTER(ct.c_int)
    p_u64 = ct.POINTER(ct.c_ulonglong)
    vp = ct.c_void_p

    dll.cells_rpy_create.argtypes = [ct.c_int, ct.c_int]
    dll.cells_rpy_create.restype = vp

    dll.cells_rpy_destroy.argtypes = [vp]
    dll.cells_rpy_destroy.restype = None

    dll.cells_rpy_get_workspace_stats.argtypes = [vp, p_u64]
    dll.cells_rpy_get_workspace_stats.restype = ct.c_int

    dll.cells_rpy_mobility.argtypes = [
        vp,
        ct.c_int,
        ct.c_double,
        p_f64,
        p_f64,
        p_i32,
        ct.c_int,
        ct.c_int,
        p_f64,
    ]
    dll.cells_rpy_mobility.restype = ct.c_int

    dll.cells_rpy_resistance.argtypes = [
        vp,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        p_f64,
        p_f64,
        p_i32,
        ct.c_int,
        ct.c_int,
        p_f64,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        p_f64,
        p_f64,
        p_f64,
    ]
    dll.cells_rpy_resistance.restype = ct.c_int

    dll.cells_rpy_axial_blocks.argtypes = [
        vp,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    dll.cells_rpy_axial_blocks.restype = ct.c_int

    dll.cells_rpy_joint_mobility.argtypes = [
        vp,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    dll.cells_rpy_joint_mobility.restype = ct.c_int

    dll.cells_rpy_joint_resistance.argtypes = [
        vp,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        p_f64,
        p_f64,
        p_f64,
    ]
    dll.cells_rpy_joint_resistance.restype = ct.c_int

    dll.cells_rpy_coupled_spin_factors.argtypes = [
        vp,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    dll.cells_rpy_coupled_spin_factors.restype = ct.c_int

    dll.cells_rpy_ordered_block_resolve.argtypes = [
        vp,
        ct.c_int,
        ct.c_double,
        p_f64,
        p_f64,
        p_i32,
        ct.c_int,
        p_i32,
        ct.c_int,
        ct.c_int,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    dll.cells_rpy_ordered_block_resolve.restype = ct.c_int
    return dll


def compile_rpy_mobility_library(
    *,
    arch: str | None = None,
    fmad: bool = False,
    cache_dir: Path | None = None,
    toolchain: CudaToolchain | None = None,
) -> tuple[Path, PtxasDiagnostics | None]:
    """Compile (or reuse content-hashed cached) CUDA shared library for ``rpy_mobility.cu``."""
    tc = find_toolchain(arch=arch) if toolchain is None else toolchain
    if tc.cublas_so is None or not tc.cublas_so.is_file():
        raise CudaToolchainError("libcublas shared library not found in discovered CUDA toolkit")
    if tc.cusolver_so is None or not tc.cusolver_so.is_file():
        raise CudaToolchainError("libcusolver shared library not found in discovered CUDA toolkit")

    src_bytes = _RPY_KERNEL_SOURCE.read_bytes()
    extra_lib_str = ",".join(str(p.resolve()) for p in tc.extra_lib_dirs)
    h = hashlib.sha256()
    h.update(src_bytes)
    h.update(
        (
            f"|arch={tc.arch}|fmad={int(bool(fmad))}|nvcc={tc.nvcc_version}"
            f"|lib_dir={tc.lib_dir.resolve()}|extra_lib_dirs={extra_lib_str}"
            f"|cudart={tc.cudart_so.name}|cublas={tc.cublas_so.name}"
            f"|cusolver={tc.cusolver_so.name}"
        ).encode()
    )
    build_id = h.hexdigest()[:24]

    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    build_dir = root / "rpy_mobility" / f"rpy_{build_id}"
    out_so = build_dir / "libcells_rpy_mobility.so"
    ptxas_log = build_dir / "ptxas.log"

    if out_so.is_file():
        diag = (
            parse_ptxas_log(ptxas_log.read_text(encoding="utf-8"))
            if ptxas_log.is_file()
            else None
        )
        return out_so, diag

    build_dir.mkdir(parents=True, exist_ok=True)
    tmp_so = build_dir / f".tmp.{os.getpid()}.{threading.get_ident()}.so"
    try:
        _, diag = tc.compile_shared(
            _RPY_KERNEL_SOURCE,
            tmp_so,
            include_dirs=(KERNELS_DIR,),
            fmad=bool(fmad),
            extra_flags=("-Xcompiler", "-Werror"),
            extra_link_flags=(f"-l:{tc.cublas_so.name}", f"-l:{tc.cusolver_so.name}"),
        )
        os.replace(tmp_so, out_so)
        return out_so, diag
    finally:
        if tmp_so.exists():
            try:
                tmp_so.unlink()
            except OSError:
                pass


def _load_rpy_dll(
    *,
    arch: str | None = None,
    fmad: bool = False,
    cache_dir: Path | None = None,
    toolchain: CudaToolchain | None = None,
) -> tuple[ct.CDLL, Path, PtxasDiagnostics | None, CudaToolchain]:
    tc = find_toolchain(arch=arch) if toolchain is None else toolchain
    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    extra_lib_str = ",".join(str(p.resolve()) for p in tc.extra_lib_dirs)
    cache_key = (
        tc.arch,
        bool(fmad),
        (
            f"{tc.nvcc_version}|{root.resolve()}|{tc.lib_dir.resolve()}"
            f"|{extra_lib_str}|{tc.cublas_so}|{tc.cusolver_so}"
        ),
    )
    with _DLL_CACHE_LOCK:
        cached = _DLL_CACHE.get(cache_key)
        if cached is not None and cached[1].is_file():
            return cached[0], cached[1], cached[2], tc
        so_path, diag = compile_rpy_mobility_library(
            arch=tc.arch,
            fmad=fmad,
            cache_dir=root,
            toolchain=tc,
        )
        dll = _bind_rpy_cdll(so_path)
        entry = (dll, so_path, diag)
        _DLL_CACHE[cache_key] = entry
        return dll, so_path, diag, tc


class DenseRpyMobilityGpu:
    """Persistent-workspace CUDA/cuSOLVER/cuBLAS dense generalized RPY operator."""

    def __init__(
        self,
        cfg: RpyConfig,
        *,
        arch: str | None = None,
        cache_dir: Path | None = None,
        toolchain: CudaToolchain | None = None,
    ) -> None:
        self._cfg = cfg.validate()
        self._closed = False
        self._handle: int | None = None

        self._dll, self._lib_path, self._ptxas, self._tc = _load_rpy_dll(
            arch=arch,
            fmad=self._cfg.fmad,
            cache_dir=cache_dir,
            toolchain=toolchain,
        )
        self._resolved_precision = resolve_rpy_precision(self._cfg.precision, self._tc.arch)
        handle = self._dll.cells_rpy_create(
            int(self._cfg.device_id), int(self._cfg.pinned_staging_mb)
        )
        if not handle:
            raise RpyMobilityError(
                f"cells_rpy_create(device_id={self._cfg.device_id}, "
                f"pinned_staging_mb={self._cfg.pinned_staging_mb}) failed"
            )
        self._handle = int(handle)

    @property
    def config(self) -> RpyConfig:
        return self._cfg

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def resolved_precision(self) -> Literal["mixed_ir", "fp64"]:
        return self._resolved_precision

    @property
    def library_path(self) -> Path:
        return self._lib_path

    @property
    def ptxas_diagnostics(self) -> PtxasDiagnostics | None:
        return self._ptxas

    @property
    def toolchain(self) -> CudaToolchain:
        return self._tc

    def _ensure_open(self) -> ct.c_void_p:
        if self._closed or self._handle is None:
            raise RpyMobilityError("DenseRpyMobilityGpu has been closed")
        return ct.c_void_p(self._handle)

    def close(self) -> None:
        """Idempotently release device workspaces, pinned host staging, and handles."""
        if not self._closed and self._handle is not None:
            self._dll.cells_rpy_destroy(ct.c_void_p(self._handle))
            self._handle = None
        self._closed = True

    def __enter__(self) -> DenseRpyMobilityGpu:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def workspace_stats(self) -> dict[str, int]:
        """Return workspace allocation and pinned D2H staging telemetry counters."""
        handle = self._ensure_open()
        buf = np.zeros(4, dtype=np.uint64)
        rc = self._dll.cells_rpy_get_workspace_stats(
            handle, buf.ctypes.data_as(ct.POINTER(ct.c_ulonglong))
        )
        if rc != 0:
            raise RpyMobilityError(
                f"cells_rpy_get_workspace_stats failed ({rc}): {decode_rpy_error(rc)}"
            )
        return {
            "alloc_events": int(buf[0]),
            "pinned_d2h_transfers": int(buf[1]),
            "pinned_d2h_chunks": int(buf[2]),
            "cap_dim": int(buf[3]),
        }

    # ------------------------------------------------------------------
    # 1. Translational Eq. (3.1) Mobility & Resistance
    # ------------------------------------------------------------------

    def mobility(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        *,
        group_ids: np.ndarray | None = None,
        coupling: int = 2,
        copies: int = 1,
    ) -> np.ndarray:
        """Assemble exact dense FP64 translational RPY mobility ``M[3n, 3n]`` on GPU."""
        handle = self._ensure_open()
        pts, rad = _validate_xyz_radii(xyz, radii)
        n = len(pts)
        grp, cpl, cps = _validate_group_coupling_copies(n, group_ids, coupling, copies)
        M = np.empty((3 * n, 3 * n), dtype=np.float64, order="F")
        rc = self._dll.cells_rpy_mobility(
            handle,
            n,
            float(self._cfg.eta),
            _f64_ptr(pts),
            _f64_ptr(rad),
            _i32_ptr(grp),
            cpl,
            cps,
            _f64_ptr(M),
        )
        if rc != 0:
            raise RpyMobilityError(f"cells_rpy_mobility failed ({rc}): {decode_rpy_error(rc)}")
        return M

    def resistance(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        jac: np.ndarray,
        *,
        group_ids: np.ndarray | None = None,
        coupling: int = 2,
        copies: int = 1,
        precision: Literal["auto", "mixed_ir", "fp64"] | None = None,
    ) -> RpySolveResult:
        """Solve certified dense translational RPY resistance ``M F = J``, ``R = c J^T F``."""
        handle = self._ensure_open()
        pts, rad = _validate_xyz_radii(xyz, radii)
        n = len(pts)
        grp, cpl, cps = _validate_group_coupling_copies(n, group_ids, coupling, copies)
        J_f = _validate_jac(jac, 3 * n, name="jac")
        eff_prec = resolve_rpy_precision(
            _validate_precision_override(self._cfg.precision, precision),
            self._tc.arch,
        )

        nrhs = int(J_f.shape[1])
        R_raw = np.empty((nrhs, nrhs), dtype=np.float64, order="F")
        forces = np.empty((3 * n, nrhs), dtype=np.float64, order="F")
        out_stats = np.zeros(3, dtype=np.float64)

        rc = self._dll.cells_rpy_resistance(
            handle,
            n,
            nrhs,
            float(self._cfg.eta),
            _f64_ptr(pts),
            _f64_ptr(rad),
            _i32_ptr(grp),
            cpl,
            cps,
            _f64_ptr(J_f),
            1 if eff_prec == "mixed_ir" else 0,
            int(self._cfg.max_ir_iters),
            float(self._cfg.ir_tol),
            float(self._cfg.fallback_tol),
            _f64_ptr(R_raw),
            _f64_ptr(forces),
            _f64_ptr(out_stats),
        )
        if rc != 0:
            raise RpyMobilityError(f"cells_rpy_resistance failed ({rc}): {decode_rpy_error(rc)}")
        return _certify_resistance_solve(
            R_raw,
            forces,
            float(out_stats[0]),
            int(round(out_stats[1])),
            bool(int(round(out_stats[2])) != 0),
        )

    # ------------------------------------------------------------------
    # 2. Equal-Shell & Split-Shell Tangent-Spin Coupling Eqs. (3.2)-(3.5)
    # ------------------------------------------------------------------

    def axial_blocks(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        *,
        torque_radius: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assemble exact FP64 tangent-spin coupling blocks ``(G[3n, m], D[m, m])`` on GPU."""
        handle = self._ensure_open()
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        n = len(pts)
        m = len(tan)
        G = np.empty((3 * n, m), dtype=np.float64, order="F")
        D = np.empty((m, m), dtype=np.float64, order="F")
        rc = self._dll.cells_rpy_axial_blocks(
            handle,
            n,
            m,
            float(self._cfg.eta),
            -1.0 if u_val is None else u_val,
            _f64_ptr(pts),
            _f64_ptr(rad),
            _f64_ptr(tan),
            _f64_ptr(G),
            _f64_ptr(D),
        )
        if rc != 0:
            raise RpyMobilityError(
                f"cells_rpy_axial_blocks failed ({rc}): {decode_rpy_error(rc)}"
            )
        return G, D

    def joint_mobility(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        *,
        angular_scale: float,
        torque_radius: float | None = None,
    ) -> np.ndarray:
        """Assemble exact FP64 augmented ``(3n + m) x (3n + m)`` joint mobility on GPU."""
        handle = self._ensure_open()
        s_a = _validate_angular_scale(angular_scale)
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        n = len(pts)
        m = len(tan)
        tot = 3 * n + m
        M_aug = np.empty((tot, tot), dtype=np.float64, order="F")
        rc = self._dll.cells_rpy_joint_mobility(
            handle,
            n,
            m,
            float(self._cfg.eta),
            s_a,
            -1.0 if u_val is None else u_val,
            _f64_ptr(pts),
            _f64_ptr(rad),
            _f64_ptr(tan),
            _f64_ptr(M_aug),
        )
        if rc != 0:
            raise RpyMobilityError(
                f"cells_rpy_joint_mobility failed ({rc}): {decode_rpy_error(rc)}"
            )
        return M_aug

    def joint_resistance(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        jac_aug: np.ndarray,
        *,
        angular_scale: float,
        torque_radius: float | None = None,
        precision: Literal["auto", "mixed_ir", "fp64"] | None = None,
    ) -> RpySolveResult:
        """Solve certified augmented force + tangent-couple RPY resistance on GPU."""
        handle = self._ensure_open()
        s_a = _validate_angular_scale(angular_scale)
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        n = len(pts)
        m = len(tan)
        tot = 3 * n + m
        J_f = _validate_jac(jac_aug, tot, name="jac_aug")
        eff_prec = resolve_rpy_precision(
            _validate_precision_override(self._cfg.precision, precision),
            self._tc.arch,
        )

        nrhs = int(J_f.shape[1])
        R_raw = np.empty((nrhs, nrhs), dtype=np.float64, order="F")
        forces = np.empty((tot, nrhs), dtype=np.float64, order="F")
        out_stats = np.zeros(3, dtype=np.float64)

        rc = self._dll.cells_rpy_joint_resistance(
            handle,
            n,
            m,
            nrhs,
            float(self._cfg.eta),
            s_a,
            -1.0 if u_val is None else u_val,
            _f64_ptr(pts),
            _f64_ptr(rad),
            _f64_ptr(tan),
            _f64_ptr(J_f),
            1 if eff_prec == "mixed_ir" else 0,
            int(self._cfg.max_ir_iters),
            float(self._cfg.ir_tol),
            float(self._cfg.fallback_tol),
            _f64_ptr(R_raw),
            _f64_ptr(forces),
            _f64_ptr(out_stats),
        )
        if rc != 0:
            raise RpyMobilityError(
                f"cells_rpy_joint_resistance failed ({rc}): {decode_rpy_error(rc)}"
            )
        return _certify_resistance_solve(
            R_raw,
            forces,
            float(out_stats[0]),
            int(round(out_stats[1])),
            bool(int(round(out_stats[2])) != 0),
        )

    # ------------------------------------------------------------------
    # 3. Full-Cholesky Whitened Factor Solve
    # ------------------------------------------------------------------

    def coupled_spin_factors(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        tangents: np.ndarray,
        jac_tr: np.ndarray,
        spin: np.ndarray,
        *,
        angular_scale: float,
        torque_radius: float | None = None,
    ) -> dict[str, Any]:
        """Pure-FP64 augmented Cholesky whitened factor solve on GPU."""
        handle = self._ensure_open()
        s_a = _validate_angular_scale(angular_scale)
        pts, rad, tan, u_val = _validate_tangents_and_shells(
            xyz, radii, tangents, torque_radius=torque_radius
        )
        n = len(pts)
        m = len(tan)
        d = 3 * n
        J_tr = _validate_jac(jac_tr, d, name="jac_tr")
        n_tr = int(J_tr.shape[1])

        spin_f = _validate_spin_for_coupled_factors(spin, m, n_tr)
        n_tot = int(spin_f.shape[1])

        Y = np.empty((d, n_tr), dtype=np.float64, order="F")
        Z = np.empty((m, n_tot), dtype=np.float64, order="F")
        bare = np.empty((d, n_tr), dtype=np.float64, order="F")
        forces = np.empty((d, n_tot), dtype=np.float64, order="F")
        torque = np.empty((m, n_tot), dtype=np.float64, order="F")
        R_raw = np.empty((n_tot, n_tot), dtype=np.float64, order="F")
        R_bare_raw = np.empty((n_tr, n_tr), dtype=np.float64, order="F")
        R_extra_raw = np.empty((n_tot, n_tot), dtype=np.float64, order="F")
        stats = np.zeros(8, dtype=np.float64)

        rc = self._dll.cells_rpy_coupled_spin_factors(
            handle,
            n,
            m,
            n_tr,
            n_tot,
            float(self._cfg.eta),
            s_a,
            -1.0 if u_val is None else u_val,
            _f64_ptr(pts),
            _f64_ptr(rad),
            _f64_ptr(tan),
            _f64_ptr(J_tr),
            _f64_ptr(spin_f),
            _f64_ptr(Y),
            _f64_ptr(Z),
            _f64_ptr(bare),
            _f64_ptr(forces),
            _f64_ptr(torque),
            _f64_ptr(R_raw),
            _f64_ptr(R_bare_raw),
            _f64_ptr(R_extra_raw),
            _f64_ptr(stats),
        )
        if rc != 0:
            raise RpyMobilityError(
                f"cells_rpy_coupled_spin_factors failed ({rc}): {decode_rpy_error(rc)}"
            )

        err_lt, err_full, err_bare, err_top, err_bot, zero_pad_err, min_diag_L, min_diag_LS = (
            float(v) for v in stats
        )
        with np.errstate(over="ignore", invalid="ignore"):
            R_extra = np.ascontiguousarray(0.5 * (R_extra_raw + R_extra_raw.T), dtype=np.float64)

        arrays_finite = all(
            bool(np.all(np.isfinite(arr)))
            for arr in (Y, Z, bare, forces, torque, R_raw, R_bare_raw, R_extra)
        )
        scalars_finite = all(
            math.isfinite(val)
            for val in (
                min_diag_L,
                min_diag_LS,
                err_lt,
                err_full,
                err_bare,
                err_top,
                err_bot,
                zero_pad_err,
            )
        )
        if not (
            arrays_finite
            and scalars_finite
            and min_diag_L > 0.0
            and min_diag_LS > 0.0
            and err_full < _CERTIFIED_RESIDUAL_MAX
            and err_lt < _CERTIFIED_RESIDUAL_MAX
            and err_bare < _CERTIFIED_RESIDUAL_MAX
            and zero_pad_err < 1.0e-12
        ):
            raise RpyMobilityError(
                "GPU coupled spin factor certification failed: "
                f"err_full={err_full:.3e}, err_lt={err_lt:.3e}, err_bare={err_bare:.3e}, "
                f"min_diag_L={min_diag_L:.3e}, min_diag_LS={min_diag_LS:.3e}"
            )
        R = _certify_spd_invertible(R_raw, "GPU coupled spin resistance matrix R")
        R_bare = _certify_spd_invertible(
            R_bare_raw, "GPU bare translational resistance matrix R_bare"
        )

        return {
            "Y": Y,
            "Z": Z,
            "bare": bare,
            "forces": forces,
            "torque": torque,
            "R": R,
            "R_bare": R_bare,
            "R_extra": R_extra,
            "min_diag_L": min_diag_L,
            "min_diag_LS": min_diag_LS,
            "err_lt": err_lt,
            "err_full": err_full,
            "err_bare": err_bare,
            "err_top": err_top,
            "err_bot": err_bot,
            "zero_pad_err": zero_pad_err,
        }

    # ------------------------------------------------------------------
    # 4. Ordered Block Mobility Decomposition + GPU Hager-Higham rcond
    # ------------------------------------------------------------------

    def ordered_block_resolve(
        self,
        xyz: np.ndarray,
        radii: np.ndarray,
        group_ids: np.ndarray | None,
        block_cuts: np.ndarray,
        jac_probe: np.ndarray,
        jac_all: np.ndarray,
    ) -> dict[str, Any]:
        """Ordered block-diagonal -> leading-subset -> full resolve with GPU 1-norm rcond."""
        handle = self._ensure_open()
        pts, rad = _validate_xyz_radii(xyz, radii)
        n = len(pts)
        dim = 3 * n
        grp, _, _ = _validate_group_coupling_copies(n, group_ids, 2, 1)
        cuts = _validate_block_cuts(block_cuts, dim)
        J_probe = _validate_jac(jac_probe, dim, name="jac_probe")
        J_all = _validate_jac(jac_all, dim, name="jac_all")
        n_blocks = len(cuts) - 1
        n_probe = int(J_probe.shape[1])
        n_all = int(J_all.shape[1])

        F_block = np.empty((dim, n_probe), dtype=np.float64, order="F")
        F_lead = np.empty((dim, n_probe), dtype=np.float64, order="F")
        F_full = np.empty((dim, n_probe), dtype=np.float64, order="F")
        F_all = np.empty((dim, n_all), dtype=np.float64, order="F")
        form01 = np.empty((n_probe, n_probe), dtype=np.float64, order="F")
        form12 = np.empty((n_probe, n_probe), dtype=np.float64, order="F")
        stats = np.zeros(6, dtype=np.float64)

        rc = self._dll.cells_rpy_ordered_block_resolve(
            handle,
            n,
            float(self._cfg.eta),
            _f64_ptr(pts),
            _f64_ptr(rad),
            _i32_ptr(grp),
            n_blocks,
            _i32_ptr(cuts),
            n_probe,
            n_all,
            _f64_ptr(J_probe),
            _f64_ptr(J_all),
            _f64_ptr(F_block),
            _f64_ptr(F_lead),
            _f64_ptr(F_full),
            _f64_ptr(F_all),
            _f64_ptr(form01),
            _f64_ptr(form12),
            _f64_ptr(stats),
        )
        if rc != 0:
            raise RpyMobilityError(
                f"cells_rpy_ordered_block_resolve failed ({rc}): {decode_rpy_error(rc)}"
            )

        with np.errstate(over="ignore", invalid="ignore"):
            R_block_raw = J_probe.T @ F_block
            R_lead_raw = J_probe.T @ F_lead
            R_full_raw = J_probe.T @ F_full
            R_all_raw = J_all.T @ F_all
        form01_c = np.ascontiguousarray(form01, dtype=np.float64)
        form12_c = np.ascontiguousarray(form12, dtype=np.float64)

        res_all, res_block, res_lead, res_full, rcond, norm1_M = (float(v) for v in stats)
        arrays_finite = all(
            bool(np.all(np.isfinite(arr)))
            for arr in (
                F_block,
                F_lead,
                F_full,
                F_all,
                R_block_raw,
                R_lead_raw,
                R_full_raw,
                R_all_raw,
                form01_c,
                form12_c,
            )
        )
        if not (
            arrays_finite
            and math.isfinite(rcond)
            and rcond > 0.0
            and math.isfinite(norm1_M)
            and norm1_M > 0.0
            and all(math.isfinite(r) for r in (res_all, res_block, res_lead, res_full))
            and max(res_block, res_lead, res_full, res_all) < _CERTIFIED_RESIDUAL_MAX
        ):
            raise RpyMobilityError(
                f"GPU ordered_block_resolve certification failed (rcond={rcond!r}, "
                f"res_block={res_block:.3e}, res_lead={res_lead:.3e}, "
                f"res_full={res_full:.3e}, res_all={res_all:.3e}, "
                f"arrays_finite={arrays_finite})"
            )
        R_block = _certify_spd_invertible(R_block_raw, "GPU ordered block resistance R_block")
        R_lead = _certify_spd_invertible(R_lead_raw, "GPU ordered block resistance R_lead")
        R_full = _certify_spd_invertible(R_full_raw, "GPU ordered block resistance R_full")
        R_all = _certify_spd_invertible(R_all_raw, "GPU ordered block resistance R_all")
        for lbl, R_r, R_s in (
            ("R_block", R_block_raw, R_block),
            ("R_lead", R_lead_raw, R_lead),
            ("R_full", R_full_raw, R_full),
            ("R_all", R_all_raw, R_all),
        ):
            eq_rec = _equilibrated_reciprocity_err(R_r, R_s)
            if not (math.isfinite(eq_rec) and eq_rec < _CERTIFIED_RESIDUAL_MAX):
                raise RpyMobilityError(
                    f"GPU ordered_block_resolve {lbl} reciprocity failed: {eq_rec:.3e}"
                )

        return {
            "F_block": F_block,
            "F_lead": F_lead,
            "F_full": F_full,
            "F_all": F_all,
            "R_block": R_block,
            "R_lead": R_lead,
            "R_full": R_full,
            "R_all": R_all,
            "form_block_to_lead": form01_c,
            "form_lead_to_full": form12_c,
            "rcond": rcond,
            "norm1_M": norm1_M,
            "res_block": res_block,
            "res_lead": res_lead,
            "res_full": res_full,
            "res_all": res_all,
        }


__all__ = [
    "COINCIDENT_SITE_TOL",
    "RPY_ERROR_MESSAGES",
    "TANGENT_UNIT_TOL",
    "VALID_RPY_PRECISIONS",
    "DenseRpyMobilityCpu",
    "DenseRpyMobilityGpu",
    "RpyConfig",
    "RpyMobilityError",
    "RpySolveResult",
    "compile_rpy_mobility_library",
    "decode_rpy_error",
    "gauss_legendre_split_shell_rpy_reference",
    "resolve_rpy_precision",
]
