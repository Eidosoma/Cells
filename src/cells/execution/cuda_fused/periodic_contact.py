"""General-purpose FP64 CUDA & CPU continuous periodic cube-contact continuum operator.

Implements an exact, grid-free (zero voxel interpolation) periodic diffusion
continuum operator on a 3D rectangular periodic domain
``[0, Lx) x [0, Ly) x [0, Lz)`` coupled to ``N`` moving cubic bodies of side
``W`` across ``M >= 1`` simultaneous chambers:

- **Short-lag (lag 0 & lag 1):** Exact real-space 1D periodic cube-to-cube heat
  integrals integrated over time via Gauss-Legendre quadrature with
  ``s = u^4`` singularity removal near ``t = 0`` (using IEEE-754 ``remainder``,
  ``exp``, and ``erfc``).
- **Long-lag (lag >= 2):** Exact orthonormal real trigonometric Fourier modes
  with 1D cubic form factors ``sinc(W * f)`` and analytic exponential damping
  ``exp(-4 * pi^2 * D * |f|^2 * dt)``.
- **Coupling modes (`PeriodicCubeContactMode`):**
  - ``SHARED`` (``"shared"``): All ``N`` bodies in chamber ``m`` share a single
    periodic deficit field and interact spatially.
  - ``FOCAL_SELF`` (``"focal_self"``): Each body interacts solely with its own
    periodic wake (zero peer interaction).
  - ``FOCAL_MATCHED`` (``"focal_matched"``): Each body sees its own spatially
    resolved periodic wake plus a spatially homogeneous matched-control peer
    deficit shift (either peer sum within chamber ``m`` or an explicit external
    matched total per chamber), matching total chamber depletion without local
    spatial cross-body competition.

Units:
  - Lengths in ``um``, diffusivity in ``um^2/s``, exchange interval in ``s``,
    concentrations in ``uM``, and body withdrawals in ``zmol``
    (``1 zmol = 10^-21 mol = 1 uM * um^3`` so ``q / V`` is directly in ``uM``).
"""

from __future__ import annotations

import ctypes as ct
import decimal
import hashlib
import json
import math
import os
import struct
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .engine import CudaExecutionError
from .toolchain import (
    CudaToolchain,
    PtxasDiagnostics,
    default_cache_dir,
    find_toolchain,
    parse_ptxas_log,
)

try:
    from scipy.special import erfc as _scipy_erfc
except ImportError:  # pragma: no cover - scipy is a core dependency
    _scipy_erfc = None

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_PCC_KERNEL_SOURCE = KERNELS_DIR / "periodic_cube_contact.cu"

_INV_SQRT_PI = 0.564189583547756286948079451560772585844
_TWO_PI = 2.0 * math.pi
_TAIL_SIGMA_CUTOFF = 9.0
_MAX_TOTAL_MODES = 5_000_000

VALID_PERIODIC_CONTACT_MODES: tuple[str, ...] = (
    "shared",
    "focal_self",
    "focal_matched",
)


class PeriodicCubeContactMode(IntEnum):
    """Coupling mode for the periodic cube-contact continuum operator."""

    SHARED = 0
    FOCAL_SELF = 1
    FOCAL_MATCHED = 2


_MODE_STR_TO_ENUM: dict[str, PeriodicCubeContactMode] = {
    "shared": PeriodicCubeContactMode.SHARED,
    "focal_self": PeriodicCubeContactMode.FOCAL_SELF,
    "focal_matched": PeriodicCubeContactMode.FOCAL_MATCHED,
}

_MODE_ENUM_TO_STR: dict[PeriodicCubeContactMode, str] = {
    v: k for k, v in _MODE_STR_TO_ENUM.items()
}


class PeriodicContactError(CudaExecutionError):
    """Raised when periodic cube-contact validation, positivity, or CUDA execution fails."""


PCC_ERROR_MESSAGES: dict[int, str] = {
    0: "Success",
    -1: "Invalid null pointer or out-of-range positive dimension/parameter",
    -2: "Invalid periodic contact mode (expected 0=shared, 1=focal_self, 2=focal_matched)",
    -3: "take() called before a corresponding offer() on the current step",
    -4: "matched_totals argument is only valid in focal_matched mode",
    -5: "Non-finite value detected in host input array",
    -20: "Offered concentration became non-positive or non-finite",
}


def decode_pcc_error(code: int) -> str:
    """Return a human-readable diagnostic string for a C ABI status code."""
    ic = int(code)
    if ic in PCC_ERROR_MESSAGES:
        return PCC_ERROR_MESSAGES[ic]
    if ic <= -1000:
        return f"CUDA runtime error (cudaError_t={-(ic + 1000)})"
    return f"Unknown periodic cube-contact error code ({ic})"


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


def _erfc_vec(u: np.ndarray) -> np.ndarray:
    if _scipy_erfc is not None:
        return np.asarray(_scipy_erfc(u), dtype=np.float64)
    return np.vectorize(math.erfc, otypes=[np.float64])(u)


_DD_SPLIT = 134217729.0  # 2**27 + 1 (Veltkamp / Dekker exact FP64 split)
_TWO_995 = math.ldexp(1.0, 995)
_TWO_1020 = math.ldexp(1.0, 1020)
_TWO_M960 = math.ldexp(1.0, -960)
_TWO_M1020 = math.ldexp(1.0, -1020)
_TWO_54 = math.ldexp(1.0, 54)
_TWO_M54 = math.ldexp(1.0, -54)
_TWO_108 = math.ldexp(1.0, 108)
_TWO_M108 = math.ldexp(1.0, -108)


def _two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _two_prod_scalar(a: float, b: float) -> tuple[float, float]:
    """Exact Dekker product matching IEEE-754 ``fma(a, b, -p)`` across all normal FP64 exponents."""
    p = a * b
    if p == 0.0 or not math.isfinite(p):
        return p, 0.0
    aa = abs(a)
    ab = abs(b)
    ap = abs(p)
    if _TWO_M960 <= aa < _TWO_995 and _TWO_M960 <= ab < _TWO_995 and ap < _TWO_1020:
        ca = _DD_SPLIT * a
        a_hi = ca - (ca - a)
        a_lo = a - a_hi
        cb = _DD_SPLIT * b
        b_hi = cb - (cb - b)
        b_lo = b - b_hi
        e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
        return p, e
    sa = _TWO_M54 if aa >= _TWO_995 else (_TWO_108 if aa < _TWO_M960 else 1.0)
    sb = _TWO_M54 if ab >= _TWO_995 else (_TWO_108 if ab < _TWO_M960 else 1.0)
    if sa == 1.0 and sb == 1.0 and ap >= _TWO_1020:
        if aa >= ab:
            sa = _TWO_M54
        else:
            sb = _TWO_M54
    a_s = a * sa
    b_s = b * sb
    p_s = (p * sa) * sb
    ca = _DD_SPLIT * a_s
    a_hi = ca - (ca - a_s)
    a_lo = a_s - a_hi
    cb = _DD_SPLIT * b_s
    b_hi = cb - (cb - b_s)
    b_lo = b_s - b_hi
    e_s = ((a_hi * b_hi - p_s) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    inv_sa = _TWO_54 if sa == _TWO_M54 else (_TWO_M108 if sa == _TWO_108 else 1.0)
    inv_sb = _TWO_54 if sb == _TWO_M54 else (_TWO_M108 if sb == _TWO_108 else 1.0)
    return p, (e_s * inv_sa) * inv_sb


def _two_prod(a: Any, b: Any) -> tuple[Any, Any]:
    if isinstance(a, (float, int, np.floating)) and isinstance(b, (float, int, np.floating)):
        return _two_prod_scalar(float(a), float(b))
    a_arr, b_arr = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )
    p_arr = a_arr * b_arr
    aa = np.abs(a_arr)
    ab = np.abs(b_arr)
    ap = np.abs(p_arr)
    finite_nz = (p_arr != 0.0) & np.isfinite(p_arr)
    need_scale = finite_nz & (
        (aa >= _TWO_995)
        | (aa < _TWO_M960)
        | (ab >= _TWO_995)
        | (ab < _TWO_M960)
        | (ap >= _TWO_1020)
    )
    if not np.any(need_scale) and np.all(finite_nz | (p_arr == 0.0)):
        ca = _DD_SPLIT * a_arr
        a_hi = ca - (ca - a_arr)
        a_lo = a_arr - a_hi
        cb = _DD_SPLIT * b_arr
        b_hi = cb - (cb - b_arr)
        b_lo = b_arr - b_hi
        e_arr = ((a_hi * b_hi - p_arr) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
        return p_arr, np.where(p_arr == 0.0, 0.0, e_arr)
    sa = np.where(
        aa >= _TWO_995, _TWO_M54, np.where((aa > 0.0) & (aa < _TWO_M960), _TWO_108, 1.0)
    )
    sb = np.where(
        ab >= _TWO_995, _TWO_M54, np.where((ab > 0.0) & (ab < _TWO_M960), _TWO_108, 1.0)
    )
    hi_p = finite_nz & (sa == 1.0) & (sb == 1.0) & (ap >= _TWO_1020)
    sa = np.where(hi_p & (aa >= ab), _TWO_M54, sa)
    sb = np.where(hi_p & (aa < ab), _TWO_M54, sb)
    a_s = np.where(finite_nz, a_arr * sa, 0.0)
    b_s = np.where(finite_nz, b_arr * sb, 0.0)
    p_s = np.where(finite_nz, (p_arr * sa) * sb, 0.0)
    ca = _DD_SPLIT * a_s
    a_hi = ca - (ca - a_s)
    a_lo = a_s - a_hi
    cb = _DD_SPLIT * b_s
    b_hi = cb - (cb - b_s)
    b_lo = b_s - b_hi
    e_s = ((a_hi * b_hi - p_s) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    inv_sa = np.where(sa == _TWO_M54, _TWO_54, np.where(sa == _TWO_108, _TWO_M108, 1.0))
    inv_sb = np.where(sb == _TWO_M54, _TWO_54, np.where(sb == _TWO_108, _TWO_M108, 1.0))
    e_arr = np.where(finite_nz, (e_s * inv_sa) * inv_sb, 0.0)
    return p_arr, e_arr


def _dd_add_d(a_hi: Any, a_lo: Any, b: Any) -> tuple[Any, Any]:
    s, e = _two_sum(a_hi, b)
    return _two_sum(s, a_lo + e)


def _dd_add_dd(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> tuple[Any, Any]:
    s, e = _two_sum(a_hi, b_hi)
    t, f = _two_sum(a_lo, b_lo)
    s2, e2 = _two_sum(s, e + t)
    return _two_sum(s2, e2 + f)


def _dd_mul_dd(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> tuple[Any, Any]:
    p, e = _two_prod(a_hi, b_hi)
    c = e + (a_hi * b_lo + a_lo * b_hi)
    return _two_sum(p, c)


def _dd_inv_scalar(a_hi: float, a_lo: float) -> tuple[float, float]:
    q0 = 1.0 / a_hi
    p_hi, p_lo = _dd_mul_dd(a_hi, a_lo, q0, 0.0)
    r_hi, _ = _dd_add_dd(1.0, 0.0, -p_hi, -p_lo)
    q1 = r_hi / a_hi
    return _two_sum(q0, q1)


def _dd_sqrt_scalar(a_hi: float, a_lo: float) -> tuple[float, float]:
    s0 = math.sqrt(a_hi)
    sq_hi, sq_lo = _two_prod(s0, s0)
    r_hi, _ = _dd_add_dd(a_hi, a_lo, -sq_hi, -sq_lo)
    s1 = r_hi / (2.0 * s0)
    return _two_sum(s0, s1)


def _td_renorm4(a0: Any, a1: Any, a2: Any, a3: Any) -> tuple[Any, Any, Any]:
    """Branchless 4-to-3 canonical non-overlapping expansion renormalization (~159 bits)."""
    t2, t3 = _two_sum(a2, a3)
    t1, t2 = _two_sum(a1, t2)
    t0, t1 = _two_sum(a0, t1)

    t0, t1 = _two_sum(t0, t1)
    t1, t2 = _two_sum(t1, t2)
    t2, t3 = _two_sum(t2, t3)

    t2, t3 = _two_sum(t2, t3)
    t1, t2 = _two_sum(t1, t2)
    t0, t1 = _two_sum(t0, t1)

    t0, t1 = _two_sum(t0, t1)
    t1, t2 = _two_sum(t1, t2)
    t0, t1 = _two_sum(t0, t1)
    t1, t2 = _two_sum(t1, t2)
    return t0, t1, t2


def _td_add_d(a0: Any, a1: Any, a2: Any, x: Any) -> tuple[Any, Any, Any]:
    return _td_renorm4(a0, a1, a2, x)


def _td_add_td(
    a0: Any, a1: Any, a2: Any, b0: Any, b1: Any, b2: Any
) -> tuple[Any, Any, Any]:
    r0, r1, r2 = _td_add_d(a0, a1, a2, b0)
    r0, r1, r2 = _td_add_d(r0, r1, r2, b1)
    return _td_add_d(r0, r1, r2, b2)


def _td_sub_mul_d(
    r0: Any, r1: Any, r2: Any, q: Any, v0: float, v1: float, v2: float
) -> tuple[Any, Any, Any]:
    p0, e0 = _two_prod(q, v0)
    r0, r1, r2 = _td_add_d(r0, r1, r2, -p0)
    r0, r1, r2 = _td_add_d(r0, r1, r2, -e0)
    if v1 != 0.0:
        p1, e1 = _two_prod(q, v1)
        r0, r1, r2 = _td_add_d(r0, r1, r2, -p1)
        r0, r1, r2 = _td_add_d(r0, r1, r2, -e1)
    if v2 != 0.0:
        p2, e2 = _two_prod(q, v2)
        r0, r1, r2 = _td_add_d(r0, r1, r2, -p2)
        r0, r1, r2 = _td_add_d(r0, r1, r2, -e2)
    return r0, r1, r2


def _td_mul_d(m: Any, b0: float, b1: float, b2: float) -> tuple[Any, Any, Any]:
    p0, e0 = _two_prod(m, b0)
    p1, e1 = _two_prod(m, b1)
    r0, r1, r2 = _td_renorm4(p0, e0, p1, e1)
    if b2 != 0.0:
        r0, r1, r2 = _td_add_d(r0, r1, r2, m * b2)
    return r0, r1, r2


def _td_mul_td_scalar(
    a0: float, a1: float, a2: float, b0: float, b1: float, b2: float
) -> tuple[float, float, float]:
    """Exact ~159-bit 3-limb x 3-limb scalar product matching ``cells_pcc_math::td_mul_td``."""
    r0, r1 = _two_prod_scalar(a0, b0)
    r2 = 0.0
    if b1 != 0.0:
        p, e = _two_prod_scalar(a0, b1)
        r0, r1, r2 = _td_add_d(r0, r1, r2, p)
        r0, r1, r2 = _td_add_d(r0, r1, r2, e)
    if a1 != 0.0:
        p, e = _two_prod_scalar(a1, b0)
        r0, r1, r2 = _td_add_d(r0, r1, r2, p)
        r0, r1, r2 = _td_add_d(r0, r1, r2, e)
    if b2 != 0.0:
        p, e = _two_prod_scalar(a0, b2)
        r0, r1, r2 = _td_add_d(r0, r1, r2, p)
        r0, r1, r2 = _td_add_d(r0, r1, r2, e)
    if a1 != 0.0 and b1 != 0.0:
        p, e = _two_prod_scalar(a1, b1)
        r0, r1, r2 = _td_add_d(r0, r1, r2, p)
        r0, r1, r2 = _td_add_d(r0, r1, r2, e)
    if a2 != 0.0:
        p, e = _two_prod_scalar(a2, b0)
        r0, r1, r2 = _td_add_d(r0, r1, r2, p)
        r0, r1, r2 = _td_add_d(r0, r1, r2, e)
    if a1 != 0.0 and b2 != 0.0:
        r0, r1, r2 = _td_add_d(r0, r1, r2, a1 * b2)
    if a2 != 0.0 and b1 != 0.0:
        r0, r1, r2 = _td_add_d(r0, r1, r2, a2 * b1)
    return r0, r1, r2


def _td_mul_td_const(
    a0: Any, a1: Any, a2: Any, b0: float, b1: float, b2: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elementwise 3-limb array multiplied by 3-limb scalar constant (bitwise == CUDA)."""
    a0_a, a1_a, a2_a = np.broadcast_arrays(
        np.asarray(a0, dtype=np.float64),
        np.asarray(a1, dtype=np.float64),
        np.asarray(a2, dtype=np.float64),
    )
    b0_f, b1_f, b2_f = float(b0), float(b1), float(b2)
    if a0_a.ndim == 0:
        r0, r1, r2 = _td_mul_td_scalar(float(a0_a), float(a1_a), float(a2_a), b0_f, b1_f, b2_f)
        return (
            np.array(r0, dtype=np.float64),
            np.array(r1, dtype=np.float64),
            np.array(r2, dtype=np.float64),
        )
    o0 = np.empty(a0_a.shape, dtype=np.float64)
    o1 = np.empty(a0_a.shape, dtype=np.float64)
    o2 = np.empty(a0_a.shape, dtype=np.float64)
    o0_f, o1_f, o2_f = o0.ravel(), o1.ravel(), o2.ravel()
    for idx, (x0, x1, x2) in enumerate(zip(a0_a.ravel(), a1_a.ravel(), a2_a.ravel(), strict=True)):
        o0_f[idx], o1_f[idx], o2_f[idx] = _td_mul_td_scalar(
            float(x0), float(x1), float(x2), b0_f, b1_f, b2_f
        )
    return o0, o1, o2


def _ldexp_safe(x: float, e: int) -> float:
    """IEEE-754 ``ldexp`` matching C/CUDA saturation without raising ``OverflowError``."""
    if x == 0.0 or e == 0 or not math.isfinite(x):
        return x
    _, ex = math.frexp(x)
    if ex + e < -1075:
        return math.copysign(0.0, x)
    if ex + e > 1024:
        return math.copysign(math.inf, x)
    return math.ldexp(x, e)


def _td_sqrt_scalar(v0: float, v1: float, v2: float) -> tuple[float, float, float]:
    s0 = math.sqrt(v0)
    r0, r1, r2 = _td_sub_mul_d(v0, v1, v2, s0, s0, 0.0, 0.0)
    s1 = r0 / (2.0 * s0)
    r0, r1, r2 = _td_sub_mul_d(r0, r1, r2, 2.0 * s1, s0, 0.0, 0.0)
    r0, r1, r2 = _td_sub_mul_d(r0, r1, r2, s1, s1, 0.0, 0.0)
    s2 = r0 / (2.0 * s0)
    return _td_renorm4(s0, s1, s2, 0.0)


def _td_inv_scalar(a0: float, a1: float, a2: float) -> tuple[float, float, float]:
    """Exact ~159-bit 3-limb reciprocal ``1 / (a0 + a1 + a2)`` matching ``cells_pcc_math``."""
    _, exp_a = math.frexp(a0)
    ea = -exp_a
    a0_s = _ldexp_safe(a0, ea)
    a1_s = _ldexp_safe(a1, ea)
    a2_s = _ldexp_safe(a2, ea)
    q0 = 1.0 / a0_s
    r0, r1, r2 = _td_sub_mul_d(1.0, 0.0, 0.0, q0, a0_s, a1_s, a2_s)
    q1 = r0 / a0_s
    r0, r1, r2 = _td_sub_mul_d(r0, r1, r2, q1, a0_s, a1_s, a2_s)
    q2 = r0 / a0_s
    r0, r1, r2 = _td_sub_mul_d(r0, r1, r2, q2, a0_s, a1_s, a2_s)
    q3 = r0 / a0_s
    s0, s1, s2 = _td_renorm4(q0, q1, q2, q3)
    return _ldexp_safe(s0, ea), _ldexp_safe(s1, ea), _ldexp_safe(s2, ea)


def _td_to_f64_rn_scalar(s0: float, s1: float, s2: float) -> float:
    """Exact IEEE-754 round-to-nearest-even of a 3-limb scalar (Boldo-Melquiond RTO)."""
    if not math.isfinite(s0):
        return s0
    scaled = abs(s0) >= _TWO_1020
    if scaled:
        s0 = s0 * 0.25
        s1 = (
            math.copysign(_TWO_M1020, s1)
            if (s1 != 0.0 and abs(s1) < _TWO_M1020)
            else (s1 * 0.25)
        )
        s2 = (
            math.copysign(_TWO_M1020, s2)
            if (s2 != 0.0 and abs(s2) < _TWO_M1020)
            else (s2 * 0.25)
        )
    s0, s1 = _two_sum(s0, s1)
    s1, s2 = _two_sum(s1, s2)
    s0, s1 = _two_sum(s0, s1)
    if s1 == 0.0:
        res = s0 + s2
    else:
        if s2 != 0.0:
            u = _f64_to_u64(s1)
            if (u & 1) == 0:
                u = (u + 1) if ((s1 > 0.0) == (s2 > 0.0)) else (u - 1)
                s1 = _u64_to_f64(u)
        res = s0 + s1
    return (res * 4.0) if scaled else res


def _td_to_f64_rn(s0: Any, s1: Any, s2: Any) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even of a 3-limb expansion (preserving 0-D shape)."""
    s0_a, s1_a, s2_a = np.broadcast_arrays(
        np.asarray(s0, dtype=np.float64),
        np.asarray(s1, dtype=np.float64),
        np.asarray(s2, dtype=np.float64),
    )
    if s0_a.ndim == 0:
        return np.array(
            _td_to_f64_rn_scalar(float(s0_a), float(s1_a), float(s2_a)),
            dtype=np.float64,
        )
    out = np.empty(s0_a.shape, dtype=np.float64)
    out_flat = out.ravel()
    for idx, (a, b, c) in enumerate(zip(s0_a.ravel(), s1_a.ravel(), s2_a.ravel(), strict=True)):
        out_flat[idx] = _td_to_f64_rn_scalar(float(a), float(b), float(c))
    return out


def _td_div_td_scaled_rn_scalar(
    t0: float,
    t1: float,
    t2: float,
    v0: float,
    v1: float,
    v2: float,
    extra_shift: int = 0,
) -> float:
    """Exact prescaled 3-limb long division ``(T / V) * 2^extra_shift``, rounded once to binary64.

    Normalizes numerator and denominator to ``[0.5, 1.0)`` via exact powers of 2
    (preventing subnormal ``two_prod`` underflow and near-``DBL_MAX`` overflow),
    evaluates 4 quotient limbs plus an exact midpoint residual when ``s2 == 0``,
    and applies exact subnormal-grid shifting for ``|Q| < 2^-1022`` (zero double rounding).
    """
    if t0 == 0.0:
        return 0.0
    if not (math.isfinite(t0) and math.isfinite(v0)):
        return t0 / v0
    _, exp_t = math.frexp(t0)
    _, exp_v = math.frexp(v0)
    shift = (exp_t - exp_v) + extra_shift
    if shift > 1030:
        return math.copysign(math.inf, t0)
    if shift < -1080:
        return 0.0
    et = -exp_t
    ev = -exp_v
    t0_s = math.ldexp(t0, et)
    t1_s = math.ldexp(t1, et)
    if t1 != 0.0 and t1_s == 0.0:
        t1_s = math.copysign(_TWO_M1020, t1)
    t2_s = math.ldexp(t2, et)
    if t2 != 0.0 and t2_s == 0.0:
        t2_s = math.copysign(_TWO_M1020, t2)
    v0_s = math.ldexp(v0, ev)
    v1_s = math.ldexp(v1, ev)
    v2_s = math.ldexp(v2, ev)

    q0 = t0_s / v0_s
    r0, r1, r2 = _td_sub_mul_d(t0_s, t1_s, t2_s, q0, v0_s, v1_s, v2_s)
    q1 = r0 / v0_s
    r0, r1, r2 = _td_sub_mul_d(r0, r1, r2, q1, v0_s, v1_s, v2_s)
    q2 = r0 / v0_s
    r0, r1, r2 = _td_sub_mul_d(r0, r1, r2, q2, v0_s, v1_s, v2_s)
    q3 = r0 / v0_s

    s0, s1, s2 = _td_renorm4(q0, q1, q2, q3)
    s0, s1 = _two_sum(s0, s1)
    s1, s2 = _two_sum(s1, s2)
    s0, s1 = _two_sum(s0, s1)
    if s1 != 0.0 and s2 == 0.0:
        m0, m1, m2 = _td_sub_mul_d(t0_s, t1_s, t2_s, s0, v0_s, v1_s, v2_s)
        m0, m1, m2 = _td_sub_mul_d(m0, m1, m2, s1, v0_s, v1_s, v2_s)
        s2 = m0 / v0_s

    _, e_s0 = math.frexp(s0)
    e_q = e_s0 + shift
    if e_q < -1075:
        return 0.0
    if e_q <= -1021:
        sub_thresh = math.ldexp(1.0, -1022 - shift)
        is_sub = (e_q <= -1022) or (
            abs(s0) == sub_thresh and s1 != 0.0 and ((s0 > 0.0) != (s1 > 0.0))
        )
        if is_sub:
            c_shift = math.copysign(sub_thresh, s0)
            y0, y1, y2 = _td_renorm4(c_shift, s0, s1, s2)
            y_rn = _td_to_f64_rn_scalar(y0, y1, y2)
            return math.ldexp(y_rn - c_shift, shift)
    q_rn = _td_to_f64_rn_scalar(s0, s1, s2)
    if q_rn == 0.0:
        return 0.0
    if math.frexp(q_rn)[1] + shift > 1024:
        return math.copysign(math.inf, q_rn)
    return math.ldexp(q_rn, shift)


def _td_div_td_rn_scalar(
    t0: float, t1: float, t2: float, v0: float, v1: float, v2: float
) -> float:
    return _td_div_td_scaled_rn_scalar(t0, t1, t2, v0, v1, v2, 0)


def _sort3_abs_desc(x0: float, x1: float, x2: float) -> tuple[float, float, float]:
    if abs(x0) < abs(x1):
        x0, x1 = x1, x0
    if abs(x1) < abs(x2):
        x1, x2 = x2, x1
    if abs(x0) < abs(x1):
        x0, x1 = x1, x0
    return x0, x1, x2


def _split_scale_td(
    x0: float, x1: float, x2: float, shift: int
) -> tuple[float, float, float, float, float, float]:
    """Partition a 3-limb expansion into exact normal scaled limbs (``ex + shift >= -959``)
    and untouched deferred remainder limbs (``ex + shift < -959``), both compacted left."""
    s0 = s1 = s2 = 0.0
    r0 = r1 = r2 = 0.0
    if x0 != 0.0:
        if math.frexp(x0)[1] + shift < -959:
            r0 = x0
        else:
            s0 = _ldexp_safe(x0, shift)
    if x1 != 0.0:
        if math.frexp(x1)[1] + shift < -959:
            r1 = x1
        else:
            s1 = _ldexp_safe(x1, shift)
    if x2 != 0.0:
        if math.frexp(x2)[1] + shift < -959:
            r2 = x2
        else:
            s2 = _ldexp_safe(x2, shift)
    if s0 == 0.0:
        s0, s1, s2 = s1, s2, 0.0
    if s0 == 0.0:
        s0, s1 = s1, 0.0
    if s1 == 0.0:
        s1, s2 = s2, 0.0
    if r0 == 0.0:
        r0, r1, r2 = r1, r2, 0.0
    if r0 == 0.0:
        r0, r1 = r1, 0.0
    if r1 == 0.0:
        r1, r2 = r2, 0.0
    return s0, s1, s2, r0, r1, r2


def _td_peer_offer_rn_scalar(
    c_bg: float,
    old_val: float,
    short_val: float,
    i0: float,
    i1: float,
    i2: float,
    p0: float,
    p1: float,
    p2: float,
    v0: float,
    v1: float,
    v2: float,
) -> float:
    """Exact 3-limb matched peer offer ``(2*(c_bg - old - short)*V - (2*I + p)) / (2*V)``.

    Implements Lean's ``PeriodicContact.peer_offer_pos`` sign-preserving numerator
    without premature single-word rounding or reciprocal-volume approximation.
    Uses bounded iterative deferred-limb scaling so extreme exponent spans never
    drop or subnormal-truncate lower limbs before cancellation. The 3-limb product
    ``2*(c_bg - old - short)*V`` is exact on 1-limb and 2-limb volumes with
    ``old = short = 0`` and accurate to the full ~159-bit 3-limb product envelope
    on general 3-limb volumes.
    """
    if i0 == 0.0 and i1 == 0.0 and i2 == 0.0 and p0 == 0.0 and p1 == 0.0 and p2 == 0.0:
        return c_bg - (old_val + short_val)
    if not (
        math.isfinite(c_bg)
        and math.isfinite(old_val)
        and math.isfinite(short_val)
        and math.isfinite(i0)
        and math.isfinite(i1)
        and math.isfinite(i2)
        and math.isfinite(p0)
        and math.isfinite(p1)
        and math.isfinite(p2)
        and math.isfinite(v0)
    ):
        return math.nan

    c_pre_shift = 0
    if max(abs(c_bg), abs(old_val), abs(short_val)) >= _TWO_1020:
        b0 = c_bg * 0.25 if abs(c_bg) >= _TWO_M960 else 0.0
        b1 = -old_val * 0.25 if abs(old_val) >= _TWO_M960 else 0.0
        b2 = -short_val * 0.25 if abs(short_val) >= _TWO_M960 else 0.0
        c0, c1, c2 = _td_renorm4(b0, b1, b2, 0.0)
        if c0 == 0.0:
            t0 = c_bg if abs(c_bg) < _TWO_M960 else 0.0
            t1 = -old_val if abs(old_val) < _TWO_M960 else 0.0
            t2 = -short_val if abs(short_val) < _TWO_M960 else 0.0
            c0, c1, c2 = _td_renorm4(t0, t1, t2, 0.0)
        else:
            c_pre_shift = 2
    else:
        c0, c1, c2 = _td_renorm4(c_bg, -old_val, -short_val, 0.0)
    if not math.isfinite(c0):
        return c0

    i0, i1, i2 = _sort3_abs_desc(i0, i1, i2)
    p0, p1, p2 = _sort3_abs_desc(p0, p1, p2)

    _, exp_v = math.frexp(v0)
    ev = -exp_v
    v0_s, v1_s, v2_s = _ldexp_safe(v0, ev), _ldexp_safe(v1, ev), _ldexp_safe(v2, ev)

    res0 = res1 = res2 = 0.0
    res_shift = 0
    sentinel = -100000

    for pass_idx in range(6):
        exp_cv = (1 + math.frexp(c0)[1] + c_pre_shift + exp_v) if c0 != 0.0 else sentinel
        exp_i2 = (1 + math.frexp(i0)[1]) if i0 != 0.0 else sentinel
        exp_p = math.frexp(p0)[1] if p0 != 0.0 else sentinel
        exp_r = (math.frexp(res0)[1] + res_shift) if res0 != 0.0 else sentinel

        exps = [exp_cv, exp_i2, exp_p, exp_r]
        tags = [0, 1, 2, 3]
        for a_i, b_i in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
            if exps[a_i] < exps[b_i]:
                exps[a_i], exps[b_i] = exps[b_i], exps[a_i]
                tags[a_i], tags[b_i] = tags[b_i], tags[a_i]

        exp_max = exps[0]
        if exp_max == sentinel:
            return 0.0

        e_scale = -exp_max
        ec = e_scale - ev + 1 + c_pre_shift
        ei = e_scale + 1
        ep = e_scale
        er = e_scale + res_shift

        n0 = n1 = n2 = 0.0
        for idx_t in range(4):
            if exps[idx_t] == sentinel:
                break
            tag = tags[idx_t]
            if tag == 0:
                s0, s1, s2, c0, c1, c2 = _split_scale_td(c0, c1, c2, ec)
                if s0 != 0.0:
                    a0, a1, a2 = _td_mul_td_scalar(s0, s1, s2, v0_s, v1_s, v2_s)
                    n0, n1, n2 = _td_add_td(n0, n1, n2, a0, a1, a2)
            elif tag == 1:
                s0, s1, s2, i0, i1, i2 = _split_scale_td(i0, i1, i2, ei)
                if s0 != 0.0:
                    n0, n1, n2 = _td_add_td(n0, n1, n2, -s0, -s1, -s2)
            elif tag == 2:
                s0, s1, s2, p0, p1, p2 = _split_scale_td(p0, p1, p2, ep)
                if s0 != 0.0:
                    n0, n1, n2 = _td_add_td(n0, n1, n2, -s0, -s1, -s2)
            else:
                r0_s = _ldexp_safe(res0, er)
                r1_s = _ldexp_safe(res1, er)
                r2_s = _ldexp_safe(res2, er)
                n0, n1, n2 = _td_add_td(n0, n1, n2, r0_s, r1_s, r2_s)

        has_rem = (c0 != 0.0) or (i0 != 0.0) or (p0 != 0.0)
        if not has_rem or pass_idx == 5:
            return _td_div_td_scaled_rn_scalar(n0, n1, n2, v0_s, v1_s, v2_s, ev - e_scale - 1)
        if n0 == 0.0:
            res0 = res1 = res2 = 0.0
            res_shift = 0
            continue
        if math.frexp(n0)[1] < -700:
            res0, res1, res2 = n0, n1, n2
            res_shift = -e_scale
            continue
        return _td_div_td_scaled_rn_scalar(n0, n1, n2, v0_s, v1_s, v2_s, ev - e_scale - 1)
    return 0.0


def _td_peer_offer_rn(
    c_bg: float,
    old_val: np.ndarray,
    short_val: np.ndarray,
    inc0: np.ndarray,
    inc1: np.ndarray,
    inc2: np.ndarray,
    pu0: np.ndarray,
    pu1: np.ndarray,
    pu2: np.ndarray,
    v0: float,
    v1: float,
    v2: float,
) -> np.ndarray:
    """Elementwise matched peer offer matching CUDA ``cells_pcc_math::td_peer_offer_rn``."""
    out = np.empty(old_val.shape, dtype=np.float64)
    out_f = out.ravel()
    c_bg_f = float(c_bg)
    v0_f, v1_f, v2_f = float(v0), float(v1), float(v2)
    for idx, (ov, sv, i0, i1, i2, p0, p1, p2) in enumerate(
        zip(
            old_val.ravel(),
            short_val.ravel(),
            inc0.ravel(),
            inc1.ravel(),
            inc2.ravel(),
            pu0.ravel(),
            pu1.ravel(),
            pu2.ravel(),
            strict=True,
        )
    ):
        out_f[idx] = _td_peer_offer_rn_scalar(
            c_bg_f,
            float(ov),
            float(sv),
            float(i0),
            float(i1),
            float(i2),
            float(p0),
            float(p1),
            float(p2),
            v0_f,
            v1_f,
            v2_f,
        )
    return out


def _td_div_td_rn(
    t0: Any, t1: Any, t2: Any, v0: float, v1: float, v2: float
) -> np.ndarray:
    """Exact 3-limb long division by positive 3-limb volume, rounded once to IEEE-754 binary64."""
    t0_a, t1_a, t2_a = np.broadcast_arrays(
        np.asarray(t0, dtype=np.float64),
        np.asarray(t1, dtype=np.float64),
        np.asarray(t2, dtype=np.float64),
    )
    v0_f, v1_f, v2_f = float(v0), float(v1), float(v2)
    if t0_a.ndim == 0:
        return np.array(
            _td_div_td_rn_scalar(float(t0_a), float(t1_a), float(t2_a), v0_f, v1_f, v2_f),
            dtype=np.float64,
        )
    out = np.empty(t0_a.shape, dtype=np.float64)
    out_flat = out.ravel()
    for idx, (a, b, c) in enumerate(zip(t0_a.ravel(), t1_a.ravel(), t2_a.ravel(), strict=True)):
        out_flat[idx] = _td_div_td_rn_scalar(float(a), float(b), float(c), v0_f, v1_f, v2_f)
    return out


def _dd_volume_constants(
    box_lengths_um: tuple[float, float, float],
) -> tuple[float, ...]:
    """Return exact 3-limb volume, sqrt(volume), 1/sqrt(volume), and 106-bit reciprocal
    constants matching ``cells_pcc_open`` bitwise."""
    lx, ly, lz = (float(v) for v in box_lengths_um)
    xy_hi, xy_lo = _two_prod(lx, ly)
    p0, e0 = _two_prod(xy_hi, lz)
    p1, e1 = _two_prod(xy_lo, lz)
    vol_0, vol_1, vol_2 = _td_renorm4(p0, e0, p1, e1)
    sv_0, sv_1, sv_2 = _td_sqrt_scalar(vol_0, vol_1, vol_2)
    isv_0, isv_1, isv_2 = _td_inv_scalar(sv_0, sv_1, sv_2)
    vol_hi, vol_lo = _dd_mul_dd(xy_hi, xy_lo, lz, 0.0)
    sv_hi, sv_lo = _dd_sqrt_scalar(vol_hi, vol_lo)
    iv_hi, iv_lo = _dd_inv_scalar(vol_hi, vol_lo)
    isv_hi, isv_lo = _dd_inv_scalar(sv_hi, sv_lo)
    return (
        vol_0,
        vol_1,
        vol_2,
        sv_0,
        sv_1,
        sv_2,
        isv_0,
        isv_1,
        isv_2,
        sv_hi,
        sv_lo,
        iv_hi,
        iv_lo,
        isv_hi,
        isv_lo,
    )


def _as_double_ptr(arr: np.ndarray | None) -> ct.POINTER(ct.c_double):
    if arr is None:
        return ct.POINTER(ct.c_double)()
    return arr.ctypes.data_as(ct.POINTER(ct.c_double))


@dataclass(frozen=True)
class PeriodicCubeContactSpec:
    """Declarative configuration for the continuous periodic cube-contact operator.

    Harmonic cutoff selection for long-lag (``lag >= 2``) orthonormal real
    trigonometric modes supports three mutually exclusive explicit overrides or
    automatic tolerance-based selection:
      - ``harmonic_cutoff=(kx_max, ky_max, kz_max)``: explicit non-negative
        harmonic integers per axis.
      - ``k_max``: isotropic non-negative harmonic integer applied to all axes.
      - ``spatial_freq_cutoff_inv_um``: isotropic spatial frequency cutoff
        ``f_max`` (in ``um^-1``), yielding ``k_d = floor(L_d * f_max)``.
      - Default (all three ``None``): derived analytically from
        ``mode_cutoff_tol`` via ``exp(-4 * pi^2 * D * dt * f_max^2) = tol``.
    """

    box_lengths_um: tuple[float, float, float]
    cube_side_um: float
    diffusivity_um2_s: float
    dt_s: float
    background_conc_uM: float
    n_bodies: int
    mode: str = "shared"
    gl_inner_nodes: int = 40
    gl_outer_nodes: int = 12
    mode_cutoff_tol: float = 1e-12
    harmonic_cutoff: tuple[int, int, int] | None = None
    k_max: int | None = None
    spatial_freq_cutoff_inv_um: float | None = None
    n_chambers: int = 1

    @classmethod
    def create(
        cls,
        *,
        box_lengths_um: Sequence[float],
        cube_side_um: float,
        diffusivity_um2_s: float,
        dt_s: float,
        background_conc_uM: float,
        n_bodies: int,
        mode: str | PeriodicCubeContactMode = "shared",
        gl_inner_nodes: int = 40,
        gl_outer_nodes: int = 12,
        mode_cutoff_tol: float = 1e-12,
        harmonic_cutoff: Sequence[int] | None = None,
        k_max: int | None = None,
        spatial_freq_cutoff_inv_um: float | None = None,
        n_chambers: int = 1,
    ) -> PeriodicCubeContactSpec:
        """Factory normalizing mode/tuple types and validating immediately."""
        if isinstance(mode, PeriodicCubeContactMode):
            mode_str = _MODE_ENUM_TO_STR[mode]
        else:
            mode_str = str(mode)
        box_seq = tuple(float(v) for v in box_lengths_um)
        if len(box_seq) != 3:
            raise ValueError(
                f"box_lengths_um must have exactly 3 elements, got {len(box_seq)}"
            )
        hc_tuple: tuple[int, int, int] | None = None
        if harmonic_cutoff is not None:
            hc_list = list(harmonic_cutoff)
            if len(hc_list) != 3:
                raise ValueError(
                    f"harmonic_cutoff must have exactly 3 elements, got {len(hc_list)}"
                )
            if not all(_is_strict_int(v) for v in hc_list):
                raise ValueError("harmonic_cutoff entries must be strict integers")
            hc_tuple = (int(hc_list[0]), int(hc_list[1]), int(hc_list[2]))
        spec = cls(
            box_lengths_um=(box_seq[0], box_seq[1], box_seq[2]),
            cube_side_um=float(cube_side_um),
            diffusivity_um2_s=float(diffusivity_um2_s),
            dt_s=float(dt_s),
            background_conc_uM=float(background_conc_uM),
            n_bodies=int(n_bodies) if _is_strict_int(n_bodies) else n_bodies,
            mode=mode_str,
            gl_inner_nodes=(
                int(gl_inner_nodes) if _is_strict_int(gl_inner_nodes) else gl_inner_nodes
            ),
            gl_outer_nodes=(
                int(gl_outer_nodes) if _is_strict_int(gl_outer_nodes) else gl_outer_nodes
            ),
            mode_cutoff_tol=float(mode_cutoff_tol),
            harmonic_cutoff=hc_tuple,
            k_max=int(k_max) if (k_max is not None and _is_strict_int(k_max)) else k_max,
            spatial_freq_cutoff_inv_um=(
                None
                if spatial_freq_cutoff_inv_um is None
                else float(spatial_freq_cutoff_inv_um)
            ),
            n_chambers=(
                int(n_chambers) if _is_strict_int(n_chambers) else n_chambers
            ),
        )
        return spec.validate()

    def verify(self) -> tuple[str, ...]:
        """Statically validate all domain, quadrature, harmonic, and batch constraints."""
        errors: list[str] = []

        if (
            not isinstance(self.box_lengths_um, tuple)
            or len(self.box_lengths_um) != 3
            or not all(_is_real_finite(v) and float(v) > 0.0 for v in self.box_lengths_um)
        ):
            errors.append(
                f"box_lengths_um must be a 3-tuple of finite floats > 0, "
                f"got {self.box_lengths_um!r}"
            )
            min_box = math.nan
        else:
            min_box = min(float(v) for v in self.box_lengths_um)

        if not (_is_real_finite(self.cube_side_um) and float(self.cube_side_um) > 0.0):
            errors.append(
                f"cube_side_um must be finite and > 0, got {self.cube_side_um!r}"
            )
        elif math.isfinite(min_box) and float(self.cube_side_um) >= min_box:
            errors.append(
                f"cube_side_um ({self.cube_side_um}) must be strictly < "
                f"min(box_lengths_um) ({min_box})"
            )

        if not (
            _is_real_finite(self.diffusivity_um2_s) and float(self.diffusivity_um2_s) > 0.0
        ):
            errors.append(
                f"diffusivity_um2_s must be finite and > 0, got {self.diffusivity_um2_s!r}"
            )
        if not (_is_real_finite(self.dt_s) and float(self.dt_s) > 0.0):
            errors.append(f"dt_s must be finite and > 0, got {self.dt_s!r}")
        if not (
            _is_real_finite(self.background_conc_uM) and float(self.background_conc_uM) > 0.0
        ):
            errors.append(
                f"background_conc_uM must be finite and > 0, got {self.background_conc_uM!r}"
            )

        if not (_is_strict_int(self.n_bodies) and int(self.n_bodies) >= 1):
            errors.append(f"n_bodies must be a strict int >= 1, got {self.n_bodies!r}")
        if not (_is_strict_int(self.n_chambers) and int(self.n_chambers) >= 1):
            errors.append(f"n_chambers must be a strict int >= 1, got {self.n_chambers!r}")
        if not isinstance(self.mode, str) or self.mode not in _MODE_STR_TO_ENUM:
            errors.append(
                f"mode must be one of {VALID_PERIODIC_CONTACT_MODES}, got {self.mode!r}"
            )

        if not (_is_strict_int(self.gl_inner_nodes) and 8 <= int(self.gl_inner_nodes) <= 256):
            errors.append(
                f"gl_inner_nodes must be a strict int in [8, 256], got {self.gl_inner_nodes!r}"
            )
        if not (_is_strict_int(self.gl_outer_nodes) and 8 <= int(self.gl_outer_nodes) <= 128):
            errors.append(
                f"gl_outer_nodes must be a strict int in [8, 128], got {self.gl_outer_nodes!r}"
            )

        if not (
            _is_real_finite(self.mode_cutoff_tol)
            and 0.0 < float(self.mode_cutoff_tol) < 1.0
        ):
            errors.append(
                f"mode_cutoff_tol must be finite in (0, 1), got {self.mode_cutoff_tol!r}"
            )

        explicit_cutoffs = sum(
            x is not None
            for x in (self.harmonic_cutoff, self.k_max, self.spatial_freq_cutoff_inv_um)
        )
        if explicit_cutoffs > 1:
            errors.append(
                "Specify at most one of harmonic_cutoff, k_max, or spatial_freq_cutoff_inv_um"
            )
        if self.harmonic_cutoff is not None:
            if (
                not isinstance(self.harmonic_cutoff, tuple)
                or len(self.harmonic_cutoff) != 3
                or not all(_is_strict_int(v) and int(v) >= 0 for v in self.harmonic_cutoff)
            ):
                errors.append(
                    "harmonic_cutoff must be a 3-tuple of strict ints >= 0, "
                    f"got {self.harmonic_cutoff!r}"
                )
        if self.k_max is not None:
            if not (_is_strict_int(self.k_max) and int(self.k_max) >= 0):
                errors.append(f"k_max must be a strict int >= 0, got {self.k_max!r}")
        if self.spatial_freq_cutoff_inv_um is not None:
            if not (
                _is_real_finite(self.spatial_freq_cutoff_inv_um)
                and float(self.spatial_freq_cutoff_inv_um) >= 0.0
            ):
                errors.append(
                    "spatial_freq_cutoff_inv_um must be finite and >= 0, "
                    f"got {self.spatial_freq_cutoff_inv_um!r}"
                )

        if not errors:
            n_modes = self.n_modes
            if n_modes <= 0 or n_modes > _MAX_TOTAL_MODES:
                errors.append(
                    f"Resolved spectral mode count {n_modes} exceeds safe limit "
                    f"(1..{_MAX_TOTAL_MODES})"
                )

        return tuple(errors)

    def validate(self) -> PeriodicCubeContactSpec:
        """Raise ``ValueError`` if ``verify()`` reports any issues; otherwise return self."""
        errs = self.verify()
        if errs:
            raise ValueError(
                "Invalid PeriodicCubeContactSpec: " + "; ".join(errs)
            )
        return self

    @property
    def mode_enum(self) -> PeriodicCubeContactMode:
        return _MODE_STR_TO_ENUM[self.mode]

    @property
    def is_focal(self) -> bool:
        return self.mode_enum != PeriodicCubeContactMode.SHARED

    @property
    def box_volume_um3(self) -> float:
        lx, ly, lz = self.box_lengths_um
        return float(lx) * float(ly) * float(lz)

    def resolved_harmonic_cutoffs(self) -> tuple[int, int, int]:
        """Return resolved non-negative max harmonic indices ``(kx_max, ky_max, kz_max)``."""
        if self.harmonic_cutoff is not None:
            return (
                int(self.harmonic_cutoff[0]),
                int(self.harmonic_cutoff[1]),
                int(self.harmonic_cutoff[2]),
            )
        if self.k_max is not None:
            km = int(self.k_max)
            return (km, km, km)
        if self.spatial_freq_cutoff_inv_um is not None:
            f_max = float(self.spatial_freq_cutoff_inv_um)
        else:
            # Analytic lag-2 exponential damping bound: exp(-4*pi^2 * D * dt * f_max^2) = tol
            coeff = 4.0 * math.pi * math.pi * float(self.diffusivity_um2_s) * float(self.dt_s)
            f_max = math.sqrt(-math.log(float(self.mode_cutoff_tol)) / coeff)
        lx, ly, lz = self.box_lengths_um
        return (
            int(math.floor(float(lx) * f_max)),
            int(math.floor(float(ly) * f_max)),
            int(math.floor(float(lz) * f_max)),
        )

    def mode_dims(self) -> tuple[int, int, int]:
        """Return 1D real trigonometric mode counts ``(nx, ny, nz) = (2*k + 1)``."""
        kx, ky, kz = self.resolved_harmonic_cutoffs()
        return (2 * kx + 1, 2 * ky + 1, 2 * kz + 1)

    @property
    def n_modes(self) -> int:
        nx, ny, nz = self.mode_dims()
        return nx * ny * nz

    @property
    def n_spectra(self) -> int:
        if self.mode_enum == PeriodicCubeContactMode.SHARED:
            return int(self.n_chambers)
        return int(self.n_chambers) * int(self.n_bodies)

    @property
    def spectrum_shape(self) -> tuple[int, ...]:
        nx, ny, nz = self.mode_dims()
        if self.mode_enum == PeriodicCubeContactMode.SHARED:
            return (int(self.n_chambers), nx, ny, nz)
        return (int(self.n_chambers), int(self.n_bodies), nx, ny, nz)

    @property
    def deficit_shape(self) -> tuple[int, ...]:
        if self.mode_enum == PeriodicCubeContactMode.SHARED:
            return (int(self.n_chambers),)
        return (int(self.n_chambers), int(self.n_bodies))

    def to_dict(self) -> dict[str, Any]:
        """Serialize specification to a canonical JSON-safe dictionary."""
        return {
            "box_lengths_um": [float(v) for v in self.box_lengths_um],
            "cube_side_um": float(self.cube_side_um),
            "diffusivity_um2_s": float(self.diffusivity_um2_s),
            "dt_s": float(self.dt_s),
            "background_conc_uM": float(self.background_conc_uM),
            "n_bodies": int(self.n_bodies),
            "mode": str(self.mode),
            "gl_inner_nodes": int(self.gl_inner_nodes),
            "gl_outer_nodes": int(self.gl_outer_nodes),
            "mode_cutoff_tol": float(self.mode_cutoff_tol),
            "harmonic_cutoff": (
                None
                if self.harmonic_cutoff is None
                else [int(v) for v in self.harmonic_cutoff]
            ),
            "k_max": None if self.k_max is None else int(self.k_max),
            "spatial_freq_cutoff_inv_um": (
                None
                if self.spatial_freq_cutoff_inv_um is None
                else float(self.spatial_freq_cutoff_inv_um)
            ),
            "n_chambers": int(self.n_chambers),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PeriodicCubeContactSpec:
        """Deserialize a ``PeriodicCubeContactSpec`` from ``to_dict()`` output."""
        hc = data.get("harmonic_cutoff")
        return cls.create(
            box_lengths_um=data["box_lengths_um"],
            cube_side_um=data["cube_side_um"],
            diffusivity_um2_s=data["diffusivity_um2_s"],
            dt_s=data["dt_s"],
            background_conc_uM=data["background_conc_uM"],
            n_bodies=data["n_bodies"],
            mode=data.get("mode", "shared"),
            gl_inner_nodes=data.get("gl_inner_nodes", 40),
            gl_outer_nodes=data.get("gl_outer_nodes", 12),
            mode_cutoff_tol=data.get("mode_cutoff_tol", 1e-12),
            harmonic_cutoff=None if hc is None else tuple(hc),
            k_max=data.get("k_max"),
            spatial_freq_cutoff_inv_um=data.get("spatial_freq_cutoff_inv_um"),
            n_chambers=data.get("n_chambers", 1),
        )

    @property
    def sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of the canonical specification."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class PeriodicContactModeTables:
    """Precomputed 1D orthonormal trigonometric frequencies, scales, and lag factors."""

    freqs: tuple[np.ndarray, np.ndarray, np.ndarray]
    scales: tuple[np.ndarray, np.ndarray, np.ndarray]
    decay: np.ndarray  # float64 [nx, ny, nz]
    carry: np.ndarray  # float64 [nx, ny, nz]
    dims: tuple[int, int, int]


def build_gauss_legendre_nodes(
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int = 40,
    gl_outer_nodes: int = 12,
) -> np.ndarray:
    """Build Gauss-Legendre quadrature table ``[n_nodes, 3]`` = ``(b, w_lag0, w_lag1)``.

    Maps ``s in [0, 1]`` via ``s = u^4`` (removing the ``t = 0`` diffusive
    singularity) with weights ``(1 - s) ds`` for lag-0 and ``s ds`` for the
    first half of lag-1, plus ``s in [1, 2]`` with weight ``(2 - s) ds`` for
    the second half of lag-1. Diffusion length is ``b = sqrt(4 * D * dt * s)``.
    """
    if not (_is_real_finite(diffusivity_um2_s) and float(diffusivity_um2_s) > 0.0):
        raise ValueError(f"diffusivity_um2_s must be > 0, got {diffusivity_um2_s!r}")
    if not (_is_real_finite(dt_s) and float(dt_s) > 0.0):
        raise ValueError(f"dt_s must be > 0, got {dt_s!r}")
    if not (_is_strict_int(gl_inner_nodes) and int(gl_inner_nodes) >= 8):
        raise ValueError(f"gl_inner_nodes must be >= 8, got {gl_inner_nodes!r}")
    if not (_is_strict_int(gl_outer_nodes) and int(gl_outer_nodes) >= 8):
        raise ValueError(f"gl_outer_nodes must be >= 8, got {gl_outer_nodes!r}")

    t_in, w_in = np.polynomial.legendre.leggauss(int(gl_inner_nodes))
    u = 0.5 * (1.0 + t_in)
    s_in = u**4
    ds_in = 2.0 * w_in * (u**3)

    v_out, w_out = np.polynomial.legendre.leggauss(int(gl_outer_nodes))
    s_out = 1.5 + 0.5 * v_out
    w_lag1_out = 0.25 * w_out * (1.0 - v_out)

    s_all = np.concatenate((s_in, s_out))
    b_all = np.sqrt(4.0 * float(diffusivity_um2_s) * float(dt_s) * s_all)
    w_lag0 = np.concatenate((ds_in * (1.0 - s_in), np.zeros(len(v_out), dtype=np.float64)))
    w_lag1 = np.concatenate((ds_in * s_in, w_lag1_out))

    table = np.column_stack((b_all, w_lag0, w_lag1))
    return np.ascontiguousarray(table, dtype=np.float64)


def build_mode_tables(spec: PeriodicCubeContactSpec) -> PeriodicContactModeTables:
    """Build 1D orthonormal real trigonometric frequencies, cube form factors, and lag weights."""
    spec.validate()
    cutoffs = spec.resolved_harmonic_cutoffs()
    w = float(spec.cube_side_um)
    freqs: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for length, k_max in zip(spec.box_lengths_um, cutoffs, strict=True):
        l_val = float(length)
        if k_max > 0:
            m = np.arange(1, k_max + 1, dtype=np.float64) / l_val
            f = np.concatenate((np.array([0.0], dtype=np.float64), m, -m))
        else:
            f = np.array([0.0], dtype=np.float64)
        # np.sinc(z) = sin(pi * z) / (pi * z), matching boxcar FT on [-W/2, W/2]
        sc = np.sinc(w * f) * np.sqrt(np.where(f == 0.0, 1.0, 2.0) / l_val)
        freqs.append(np.ascontiguousarray(f, dtype=np.float64))
        scales.append(np.ascontiguousarray(sc, dtype=np.float64))

    coeff = 4.0 * math.pi * math.pi * float(spec.diffusivity_um2_s) * float(spec.dt_s)
    ax, ay, az = (coeff * (f * f) for f in freqs)
    x_grid = ax[:, None, None] + ay[None, :, None] + az[None, None, :]
    decay = np.ascontiguousarray(np.exp(-x_grid), dtype=np.float64)
    carry = np.ones_like(x_grid, dtype=np.float64)
    np.divide(-np.expm1(-x_grid), x_grid, out=carry, where=x_grid != 0.0)
    carry = np.ascontiguousarray(carry, dtype=np.float64)
    dims = (len(freqs[0]), len(freqs[1]), len(freqs[2]))
    return PeriodicContactModeTables(
        freqs=(freqs[0], freqs[1], freqs[2]),
        scales=(scales[0], scales[1], scales[2]),
        decay=decay,
        carry=carry,
        dims=dims,
    )


def antiderivative_1d(x: float, b: float) -> float:
    """Scalar tail-regularized second antiderivative of the 1D Gaussian heat kernel."""
    if b <= 0.0:
        return 0.0
    u = abs(float(x)) / float(b)
    if u > _TAIL_SIGMA_CUTOFF:
        return 0.0
    return 0.5 * float(b) * (math.exp(-(u * u)) * _INV_SQRT_PI - u * math.erfc(u))


def cube_heat_kernel_1d(d: float, b: float, width: float, period: float) -> float:
    """Exact 1D periodic cube-to-cube heat kernel at separation ``d`` (wrapped mod ``period``)."""
    if not (
        _is_real_finite(d)
        and _is_real_finite(b)
        and float(b) >= 0.0
        and _is_real_finite(width)
        and float(width) > 0.0
        and _is_real_finite(period)
        and float(period) > float(width)
    ):
        raise ValueError(
            "cube_heat_kernel_1d requires finite d, b >= 0, width > 0, and period > width"
        )
    b_val = float(b)
    w = float(width)
    p = float(period)
    d_val = abs(math.remainder(float(d), p))
    lim = w + _TAIL_SIGMA_CUTOFF * b_val
    if d_val > lim:
        return 0.0

    def _img(x: float) -> float:
        return (
            max(0.0, w - x)
            + antiderivative_1d(x + w, b_val)
            - 2.0 * antiderivative_1d(x, b_val)
            + antiderivative_1d(x - w, b_val)
        )

    v = _img(d_val)
    j = 1
    while True:
        x = d_val + j * p
        if x > lim:
            break
        v += _img(x)
        j += 1
    j = 1
    while True:
        x = j * p - d_val
        if x > lim:
            break
        v += _img(x)
        j += 1
    return v / (w * w)


def _antiderivative_1d_vec(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    u = np.abs(x) / b
    mask = u <= _TAIL_SIGMA_CUTOFF
    out = np.zeros_like(u, dtype=np.float64)
    if np.any(mask):
        um = u[mask]
        bm = np.broadcast_to(b, u.shape)[mask]
        out[mask] = 0.5 * bm * (np.exp(-(um * um)) * _INV_SQRT_PI - um * _erfc_vec(um))
    return out


def _kernel_1d_vec(d: np.ndarray, b: np.ndarray, width: float, period: float) -> np.ndarray:
    """Vectorized 1D periodic cube heat kernel matching ``cells_pcc_math::kernel_1d``."""
    lim = width + _TAIL_SIGMA_CUTOFF * b
    d_bc, b_bc = np.broadcast_arrays(d, b)
    active = d_bc <= lim
    out = np.zeros_like(d_bc, dtype=np.float64)
    if not np.any(active):
        return out

    da = d_bc[active]
    ba = b_bc[active]
    la = np.broadcast_to(lim, d_bc.shape)[active]

    def _img(x: np.ndarray) -> np.ndarray:
        return (
            np.maximum(0.0, width - x)
            + _antiderivative_1d_vec(x + width, ba)
            - 2.0 * _antiderivative_1d_vec(x, ba)
            + _antiderivative_1d_vec(x - width, ba)
        )

    v = _img(da)
    b_max = float(np.max(ba))
    max_j = int(math.floor((width + _TAIL_SIGMA_CUTOFF * b_max + 0.5 * period) / period))
    for j in range(1, max_j + 1):
        jp = float(j) * period
        xp = da + jp
        mp = xp <= la
        if np.any(mp):
            v[mp] += (
                np.maximum(0.0, width - xp[mp])
                + _antiderivative_1d_vec(xp[mp] + width, ba[mp])
                - 2.0 * _antiderivative_1d_vec(xp[mp], ba[mp])
                + _antiderivative_1d_vec(xp[mp] - width, ba[mp])
            )
        xn = jp - da
        mn = xn <= la
        if np.any(mn):
            v[mn] += (
                np.maximum(0.0, width - xn[mn])
                + _antiderivative_1d_vec(xn[mn] + width, ba[mn])
                - 2.0 * _antiderivative_1d_vec(xn[mn], ba[mn])
                + _antiderivative_1d_vec(xn[mn] - width, ba[mn])
            )
    out[active] = v / (width * width)
    return out


def _periodic_shortest_dist_vec(delta: np.ndarray, period: float) -> np.ndarray:
    """Exact shortest periodic separation in ``[0, period / 2]`` (matches ``fabs(remainder)``)."""
    r = np.abs(delta) % period
    return np.minimum(r, period - r)


def eval_short_lag_kernels(
    pos_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    spec: PeriodicCubeContactSpec,
    *,
    nodes: np.ndarray | None = None,
) -> tuple[float, float]:
    """Evaluate exact real-space lag-0 and lag-1 3D cube heat integrals between two points."""
    spec.validate()
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    if pa.shape != (3,) or pb.shape != (3,):
        raise ValueError("pos_a and pos_b must have shape (3,)")
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
        raise ValueError("pos_a and pos_b must contain finite coordinates")
    tbl = (
        build_gauss_legendre_nodes(
            spec.diffusivity_um2_s, spec.dt_s, spec.gl_inner_nodes, spec.gl_outer_nodes
        )
        if nodes is None
        else np.asarray(nodes, dtype=np.float64)
    )
    lx, ly, lz = spec.box_lengths_um
    dx = abs(math.remainder(float(pa[0] - pb[0]), float(lx)))
    dy = abs(math.remainder(float(pa[1] - pb[1]), float(ly)))
    dz = abs(math.remainder(float(pa[2] - pb[2]), float(lz)))
    reach = max(dx, dy, dz)
    w = float(spec.cube_side_um)

    k0 = 0.0
    k1 = 0.0
    for n in range(tbl.shape[0]):
        b = float(tbl[n, 0])
        if reach > w + _TAIL_SIGMA_CUTOFF * b:
            continue
        w0 = float(tbl[n, 1])
        w1 = float(tbl[n, 2])
        if w0 == 0.0 and w1 == 0.0:
            continue
        val = (
            cube_heat_kernel_1d(dx, b, w, lx)
            * cube_heat_kernel_1d(dy, b, w, ly)
            * cube_heat_kernel_1d(dz, b, w, lz)
        )
        if w0 != 0.0:
            k0 += w0 * val
        if w1 != 0.0:
            k1 += w1 * val
    return k0, k1


def eval_self_lag0_kernel(
    spec: PeriodicCubeContactSpec,
    *,
    nodes: np.ndarray | None = None,
) -> float:
    """Evaluate exact lag-0 self-contact kernel ``K_lag0(x, x)`` (translation-invariant)."""
    k0, _ = eval_short_lag_kernels((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), spec, nodes=nodes)
    return k0


def _normalize_positions(
    positions_um: np.ndarray, spec: PeriodicCubeContactSpec
) -> tuple[np.ndarray, bool]:
    arr = np.asarray(positions_um, dtype=np.float64)
    m, n = int(spec.n_chambers), int(spec.n_bodies)
    squeezed = False
    if arr.shape == (n, 3) and m == 1:
        arr = arr.reshape(1, n, 3)
        squeezed = True
    elif arr.shape != (m, n, 3):
        expected = f"({n}, 3) or (1, {n}, 3)" if m == 1 else f"({m}, {n}, 3)"
        raise ValueError(f"positions_um must have shape {expected}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("positions_um contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float64), squeezed


def _normalize_withdrawals(
    withdrawals: np.ndarray, spec: PeriodicCubeContactSpec
) -> np.ndarray:
    arr = np.asarray(withdrawals, dtype=np.float64)
    m, n = int(spec.n_chambers), int(spec.n_bodies)
    if arr.shape == (n,) and m == 1:
        arr = arr.reshape(1, n)
    elif arr.shape != (m, n):
        expected = f"({n},) or (1, {n})" if m == 1 else f"({m}, {n})"
        raise ValueError(f"withdrawals must have shape {expected}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("withdrawals contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _normalize_matched_totals(
    matched_totals: np.ndarray | float | None, spec: PeriodicCubeContactSpec
) -> np.ndarray | None:
    if matched_totals is None:
        return None
    if spec.mode_enum != PeriodicCubeContactMode.FOCAL_MATCHED:
        raise ValueError(
            f"matched_totals is only valid in mode='focal_matched', got mode={spec.mode!r}"
        )
    m = int(spec.n_chambers)
    if np.ndim(matched_totals) == 0:
        if m != 1:
            raise ValueError(
                f"Scalar matched_totals only valid when n_chambers == 1, got n_chambers={m}"
            )
        arr = np.array([float(matched_totals)], dtype=np.float64)
    else:
        arr = np.asarray(matched_totals, dtype=np.float64)
        if arr.shape != (m,):
            raise ValueError(f"matched_totals must have shape ({m},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("matched_totals contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _eval_form_factors_1d(
    pos_1d: np.ndarray, period: float, freq: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Evaluate orthonormal real trig cube form factors ``[..., n_k]`` matching GPU."""
    r = np.fmod(pos_1d, period)
    r = np.where(r < 0.0, r + period, r)
    r = np.where(r >= period, 0.0, r)
    t = (r[..., None] * _TWO_PI) * freq[None, :]
    mid = (len(freq) + 1) // 2
    out = np.empty(t.shape, dtype=np.float64)
    out[..., :mid] = np.cos(t[..., :mid])
    if mid < len(freq):
        out[..., mid:] = -np.sin(t[..., mid:])
    out *= scale[None, :]
    return out


class PeriodicCubeContactCpu:
    """Exact FP64 CPU reference solver for the continuous periodic cube-contact operator."""

    def __init__(self, spec: PeriodicCubeContactSpec) -> None:
        self._spec = spec.validate()
        self._tables = build_mode_tables(self._spec)
        self._nodes = build_gauss_legendre_nodes(
            self._spec.diffusivity_um2_s,
            self._spec.dt_s,
            self._spec.gl_inner_nodes,
            self._spec.gl_outer_nodes,
        )
        self._self_k0 = (
            eval_self_lag0_kernel(self._spec, nodes=self._nodes)
            if self._spec.is_focal
            else 0.0
        )
        (
            self._vol_0,
            self._vol_1,
            self._vol_2,
            self._sqrt_vol_0,
            self._sqrt_vol_1,
            self._sqrt_vol_2,
            self._inv_sqrt_vol_0,
            self._inv_sqrt_vol_1,
            self._inv_sqrt_vol_2,
            self._sqrt_vol_hi,
            self._sqrt_vol_lo,
            self._inv_vol_hi,
            self._inv_vol_lo,
            self._inv_sqrt_vol_hi,
            self._inv_sqrt_vol_lo,
        ) = _dd_volume_constants(self._spec.box_lengths_um)
        self._vol = self._spec.box_volume_um3
        self._inv_vol = self._inv_vol_hi

        m, n = self._spec.n_chambers, self._spec.n_bodies
        self._delayed = np.zeros(self._spec.spectrum_shape, dtype=np.float64)
        self._delayed_err = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._delayed_err2 = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._recent = np.zeros(self._spec.spectrum_shape, dtype=np.float64)
        self._recent_err = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._recent_err2 = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._prev_pos = np.zeros((m, n, 3), dtype=np.float64)
        self._cur_pos = np.zeros((m, n, 3), dtype=np.float64)
        self._last_q = np.zeros((m, n), dtype=np.float64)
        self._cur_factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        self._cum_uptake = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._cum_err = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._cum_err2 = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._incoming = np.zeros((m, n), dtype=np.float64)
        self._incoming_err = np.zeros((m, n), dtype=np.float64)
        self._incoming_err2 = np.zeros((m, n), dtype=np.float64)
        self._prior_u = np.zeros((m, n), dtype=np.float64)
        self._prior_u_err = np.zeros((m, n), dtype=np.float64)
        self._prior_u_err2 = np.zeros((m, n), dtype=np.float64)

        self._step_idx = 0
        self._offer_ready = False
        self._closed = False

    @property
    def spec(self) -> PeriodicCubeContactSpec:
        return self._spec

    @property
    def step_index(self) -> int:
        return self._step_idx

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def mode_tables(self) -> PeriodicContactModeTables:
        return self._tables

    @property
    def gl_nodes(self) -> np.ndarray:
        return self._nodes.copy()

    def _ensure_open(self) -> None:
        if self._closed:
            raise PeriodicContactError("PeriodicCubeContactCpu is closed")

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> PeriodicCubeContactCpu:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _eval_short_range(self, pos: np.ndarray) -> np.ndarray:
        m, n = self._spec.n_chambers, self._spec.n_bodies
        if self._step_idx == 0:
            return np.zeros((m, n), dtype=np.float64)
        lx, ly, lz = self._spec.box_lengths_um
        w = float(self._spec.cube_side_um)
        b_col = self._nodes[:, 0]
        w0_col = self._nodes[:, 1]
        w1_col = self._nodes[:, 2]

        if self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            out = np.zeros((m, n), dtype=np.float64)
            nz0 = w0_col != 0.0
            b0 = b_col[nz0]
            wt0 = w0_col[nz0]
            nz1 = w1_col != 0.0
            b1 = b_col[nz1]
            wt1 = w1_col[nz1]
            for ch in range(m):
                q_last = self._last_q[ch]
                if not np.any(q_last != 0.0):
                    continue
                p_cur = pos[ch]  # [N, 3]
                p_prv = self._prev_pos[ch]  # [N, 3]
                # Lag-0 pairwise matrix [N, N]
                dx0 = _periodic_shortest_dist_vec(p_cur[:, None, 0] - p_cur[None, :, 0], lx)
                dy0 = _periodic_shortest_dist_vec(p_cur[:, None, 1] - p_cur[None, :, 1], ly)
                dz0 = _periodic_shortest_dist_vec(p_cur[:, None, 2] - p_cur[None, :, 2], lz)
                k0 = np.einsum(
                    "n,ijn,ijn,ijn->ij",
                    wt0,
                    _kernel_1d_vec(dx0[:, :, None], b0[None, None, :], w, lx),
                    _kernel_1d_vec(dy0[:, :, None], b0[None, None, :], w, ly),
                    _kernel_1d_vec(dz0[:, :, None], b0[None, None, :], w, lz),
                )
                # Lag-1 pairwise matrix [N, N]
                dx1 = _periodic_shortest_dist_vec(p_cur[:, None, 0] - p_prv[None, :, 0], lx)
                dy1 = _periodic_shortest_dist_vec(p_cur[:, None, 1] - p_prv[None, :, 1], ly)
                dz1 = _periodic_shortest_dist_vec(p_cur[:, None, 2] - p_prv[None, :, 2], lz)
                k1 = np.einsum(
                    "n,ijn,ijn,ijn->ij",
                    wt1,
                    _kernel_1d_vec(dx1[:, :, None], b1[None, None, :], w, lx),
                    _kernel_1d_vec(dy1[:, :, None], b1[None, None, :], w, ly),
                    _kernel_1d_vec(dz1[:, :, None], b1[None, None, :], w, lz),
                )
                out[ch] = (k0 + k1) @ q_last
            return out

        # Focal modes: diagonal self lag-0 + self lag-1
        nz1 = w1_col != 0.0
        b1 = b_col[nz1]
        wt1 = w1_col[nz1]
        dx1 = _periodic_shortest_dist_vec(pos[:, :, 0] - self._prev_pos[:, :, 0], lx)
        dy1 = _periodic_shortest_dist_vec(pos[:, :, 1] - self._prev_pos[:, :, 1], ly)
        dz1 = _periodic_shortest_dist_vec(pos[:, :, 2] - self._prev_pos[:, :, 2], lz)
        k1_diag = np.einsum(
            "n,min,min,min->mi",
            wt1,
            _kernel_1d_vec(dx1[:, :, None], b1[None, None, :], w, lx),
            _kernel_1d_vec(dy1[:, :, None], b1[None, None, :], w, ly),
            _kernel_1d_vec(dz1[:, :, None], b1[None, None, :], w, lz),
        )
        return (self._self_k0 + k1_diag) * self._last_q

    def offer(self, positions_um: np.ndarray) -> np.ndarray:
        """Evaluate exact offered solute concentrations ``c_offer`` (uM) at ``positions_um``."""
        self._ensure_open()
        self._offer_ready = False
        self._cur_factors = None
        pos, squeezed = _normalize_positions(positions_um, self._spec)
        lx, ly, lz = self._spec.box_lengths_um
        fx, fy, fz = self._tables.freqs
        sx, sy, sz = self._tables.scales

        ax = _eval_form_factors_1d(pos[:, :, 0], lx, fx, sx)  # [M, N, nx]
        ay = _eval_form_factors_1d(pos[:, :, 1], ly, fy, sy)  # [M, N, ny]
        az = _eval_form_factors_1d(pos[:, :, 2], lz, fz, sz)  # [M, N, nz]

        short_val = self._eval_short_range(pos)
        carry = self._tables.carry
        if self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            weighted = self._delayed * carry[None, :, :, :]  # [M, nx, ny, nz]
            tmp_z = np.einsum("mxyz,miz->mixy", weighted, az)
            tmp_y = np.einsum("mixy,miy->mix", tmp_z, ay)
            old_val = np.einsum("mix,mix->mi", tmp_y, ax)
        else:
            weighted = self._delayed * carry[None, None, :, :, :]  # [M, N, nx, ny, nz]
            tmp_z = np.einsum("mixyz,miz->mixy", weighted, az)
            tmp_y = np.einsum("mixy,miy->mix", tmp_z, ay)
            old_val = np.einsum("mix,mix->mi", tmp_y, ax)

        if self._spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            conc = _td_peer_offer_rn(
                float(self._spec.background_conc_uM),
                old_val,
                short_val,
                self._incoming,
                self._incoming_err,
                self._incoming_err2,
                self._prior_u,
                self._prior_u_err,
                self._prior_u_err2,
                self._vol_0,
                self._vol_1,
                self._vol_2,
            )
        else:
            conc = float(self._spec.background_conc_uM) - (old_val + short_val)
        if not np.all(np.isfinite(conc)) or float(np.min(conc)) <= 0.0:
            self._offer_ready = False
            self._cur_factors = None
            raise PeriodicContactError(
                f"{decode_pcc_error(-20)}: min_conc={float(np.min(conc)):.6e} uM"
            )
        self._cur_pos[...] = pos
        self._cur_factors = (ax, ay, az)
        self._offer_ready = True
        return conc[0].copy() if squeezed else conc.copy()

    def take(
        self,
        withdrawals: np.ndarray,
        *,
        matched_totals: np.ndarray | float | None = None,
    ) -> None:
        """Apply body withdrawals ``q`` (zmol = uM * um^3) and advance spectral & lag state."""
        self._ensure_open()
        if not self._offer_ready or self._cur_factors is None:
            raise PeriodicContactError(decode_pcc_error(-3))
        q = _normalize_withdrawals(withdrawals, self._spec)
        mt = _normalize_matched_totals(matched_totals, self._spec)

        ax, ay, az = self._cur_factors
        decay = self._tables.decay
        carry = self._tables.carry
        has_prev = self._step_idx > 0

        if self._spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            if mt is None:
                # Sequential 3-limb chamber sum matches GPU `warp_td_sum` 32-lane tree
                # reduction to 0 ULP across the 159-bit expansion width (adversarial
                # multi-body cancellation spanning >159 bits across >=4 scales may differ
                # in truncation order).
                tot_0 = np.zeros(self._spec.n_chambers, dtype=np.float64)
                tot_1 = np.zeros(self._spec.n_chambers, dtype=np.float64)
                tot_2 = np.zeros(self._spec.n_chambers, dtype=np.float64)
                for j in range(self._spec.n_bodies):
                    tot_0, tot_1, tot_2 = _td_add_d(tot_0, tot_1, tot_2, q[:, j])
            else:
                tot_0 = mt
                tot_1 = np.zeros(self._spec.n_chambers, dtype=np.float64)
                tot_2 = np.zeros(self._spec.n_chambers, dtype=np.float64)
            u_0, u_1, u_2 = _td_add_d(tot_0[:, None], tot_1[:, None], tot_2[:, None], -q)
            self._prior_u[...] = u_0
            self._prior_u_err[...] = u_1
            self._prior_u_err2[...] = u_2
            inc_0, inc_1, inc_2 = _td_add_td(
                self._incoming, self._incoming_err, self._incoming_err2, u_0, u_1, u_2
            )
            self._incoming[...] = inc_0
            self._incoming_err[...] = inc_1
            self._incoming_err2[...] = inc_2

        if self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            d0_0 = self._delayed[:, 0, 0, 0].copy()
            d0_1 = self._delayed_err.copy()
            d0_2 = self._delayed_err2.copy()
            if has_prev:
                d0_0, d0_1, d0_2 = _td_add_td(
                    d0_0,
                    d0_1,
                    d0_2,
                    self._recent[:, 0, 0, 0],
                    self._recent_err,
                    self._recent_err2,
                )
                self._delayed += self._recent
            self._delayed *= decay[None, :, :, :]
            # Project current withdrawals into orthonormal real trig modes
            qz = az * q[:, :, None]  # [M, N, nz]
            ch = np.einsum("mix,miy,miz->mxyz", ax, ay, qz)
            self._recent = ch * carry[None, :, :, :]

            # Exact 3-limb (~159-bit) cumulative mass & k = 0 spectral mode
            q_0 = np.zeros(self._spec.n_chambers, dtype=np.float64)
            q_1 = np.zeros(self._spec.n_chambers, dtype=np.float64)
            q_2 = np.zeros(self._spec.n_chambers, dtype=np.float64)
            for i in range(self._spec.n_bodies):
                q_0, q_1, q_2 = _td_add_d(q_0, q_1, q_2, q[:, i])
            r0_0, r0_1, r0_2 = _td_mul_td_const(
                q_0,
                q_1,
                q_2,
                self._inv_sqrt_vol_0,
                self._inv_sqrt_vol_1,
                self._inv_sqrt_vol_2,
            )
            self._delayed[:, 0, 0, 0] = d0_0
            self._delayed_err[...] = d0_1
            self._delayed_err2[...] = d0_2
            self._recent[:, 0, 0, 0] = r0_0
            self._recent_err[...] = r0_1
            self._recent_err2[...] = r0_2
            cu_0, cu_1, cu_2 = _td_add_td(
                self._cum_uptake, self._cum_err, self._cum_err2, q_0, q_1, q_2
            )
            self._cum_uptake[...] = cu_0
            self._cum_err[...] = cu_1
            self._cum_err2[...] = cu_2
        else:
            d0_0 = self._delayed[:, :, 0, 0, 0].copy()
            d0_1 = self._delayed_err.copy()
            d0_2 = self._delayed_err2.copy()
            if has_prev:
                d0_0, d0_1, d0_2 = _td_add_td(
                    d0_0,
                    d0_1,
                    d0_2,
                    self._recent[:, :, 0, 0, 0],
                    self._recent_err,
                    self._recent_err2,
                )
                self._delayed += self._recent
            self._delayed *= decay[None, None, :, :, :]
            ch = (
                ax[:, :, :, None, None]
                * ay[:, :, None, :, None]
                * (az[:, :, None, None, :] * q[:, :, None, None, None])
            )
            self._recent = ch * carry[None, None, :, :, :]

            # Exact 3-limb (~159-bit) cumulative mass & k = 0 spectral mode
            r0_0, r0_1, r0_2 = _td_mul_d(
                q, self._inv_sqrt_vol_0, self._inv_sqrt_vol_1, self._inv_sqrt_vol_2
            )
            self._delayed[:, :, 0, 0, 0] = d0_0
            self._delayed_err[...] = d0_1
            self._delayed_err2[...] = d0_2
            self._recent[:, :, 0, 0, 0] = r0_0
            self._recent_err[...] = r0_1
            self._recent_err2[...] = r0_2
            cu_0, cu_1, cu_2 = _td_add_d(self._cum_uptake, self._cum_err, self._cum_err2, q)
            self._cum_uptake[...] = cu_0
            self._cum_err[...] = cu_1
            self._cum_err2[...] = cu_2

        self._prev_pos[...] = self._cur_pos
        self._last_q[...] = q
        self._step_idx += 1
        self._offer_ready = False

    def step(
        self,
        positions_um: np.ndarray,
        withdrawals: np.ndarray,
        *,
        matched_totals: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Convenience combined ``offer(positions_um)`` followed by ``take(withdrawals)``."""
        conc = self.offer(positions_um)
        self.take(withdrawals, matched_totals=matched_totals)
        return conc

    def export_spectrum(self) -> np.ndarray:
        """Export end-of-step deficit spectrum ``delayed + recent`` (+ peer ``k=0`` if matched).

        The ``k = 0`` mode is assembled in 3-limb (~159-bit) compensated precision
        before rounding once to IEEE-754 FP64. Note that the exported FP64 mode array
        omits sub-ULP compensation words and lag-1 ring buffers; use ``export_state()``
        / ``import_state()`` for exact bitwise mid-trajectory checkpointing.
        """
        self._ensure_open()
        spec_arr = (self._delayed + self._recent).copy()
        v0, v1, v2 = _td_add_td(
            self._delayed[..., 0, 0, 0],
            self._delayed_err,
            self._delayed_err2,
            self._recent[..., 0, 0, 0],
            self._recent_err,
            self._recent_err2,
        )
        if self._spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            inc0, inc1, inc2 = _td_mul_td_const(
                self._incoming,
                self._incoming_err,
                self._incoming_err2,
                self._inv_sqrt_vol_0,
                self._inv_sqrt_vol_1,
                self._inv_sqrt_vol_2,
            )
            v0, v1, v2 = _td_add_td(v0, v1, v2, inc0, inc1, inc2)
        spec_arr[..., 0, 0, 0] = _td_to_f64_rn(v0, v1, v2)
        return spec_arr

    def import_spectrum(self, modes: np.ndarray) -> None:
        """Import a mode spectrum snapshot (resets short-lag history and sub-ULP tails)."""
        self._ensure_open()
        arr = np.asarray(modes, dtype=np.float64)
        if arr.shape != self._spec.spectrum_shape:
            raise ValueError(
                f"modes must have shape {self._spec.spectrum_shape}, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("modes contains non-finite values")
        self._delayed[...] = arr
        self._delayed_err.fill(0.0)
        self._delayed_err2.fill(0.0)
        self._recent.fill(0.0)
        self._recent_err.fill(0.0)
        self._recent_err2.fill(0.0)
        self._prev_pos.fill(0.0)
        self._last_q.fill(0.0)
        self._incoming.fill(0.0)
        self._incoming_err.fill(0.0)
        self._incoming_err2.fill(0.0)
        self._prior_u.fill(0.0)
        self._prior_u_err.fill(0.0)
        self._prior_u_err2.fill(0.0)
        m0 = self._delayed[..., 0, 0, 0]
        cu_0, cu_1, cu_2 = _td_mul_d(
            m0, self._sqrt_vol_0, self._sqrt_vol_1, self._sqrt_vol_2
        )
        self._cum_uptake[...] = cu_0
        self._cum_err[...] = cu_1
        self._cum_err2[...] = cu_2
        self._step_idx = 0
        self._offer_ready = False

    def export_state(self) -> dict[str, Any]:
        """Export full solver state (including sub-ULP compensation & lag-1 buffers) for
        exact 0-ULP mid-trajectory resumption."""
        self._ensure_open()
        return {
            "spec_sha256": self._spec.sha256,
            "step_idx": int(self._step_idx),
            "delayed": self._delayed.copy(),
            "delayed_err": self._delayed_err.copy(),
            "delayed_err2": self._delayed_err2.copy(),
            "recent": self._recent.copy(),
            "recent_err": self._recent_err.copy(),
            "recent_err2": self._recent_err2.copy(),
            "prev_pos": self._prev_pos.copy(),
            "last_q": self._last_q.copy(),
            "cum_uptake": self._cum_uptake.copy(),
            "cum_err": self._cum_err.copy(),
            "cum_err2": self._cum_err2.copy(),
            "incoming": self._incoming.copy(),
            "incoming_err": self._incoming_err.copy(),
            "incoming_err2": self._incoming_err2.copy(),
            "prior_u": self._prior_u.copy(),
            "prior_u_err": self._prior_u_err.copy(),
            "prior_u_err2": self._prior_u_err2.copy(),
        }

    def import_state(self, state: Mapping[str, Any]) -> None:
        """Atomically validate and restore exact mid-trajectory state from ``export_state()``."""
        self._ensure_open()
        if state.get("spec_sha256") != self._spec.sha256:
            raise ValueError("State spec_sha256 does not match solver specification")
        step_raw = state.get("step_idx")
        if not (_is_strict_int(step_raw) and int(step_raw) >= 0):
            raise ValueError(f"State step_idx must be a strict int >= 0, got {step_raw!r}")

        m, n = self._spec.n_chambers, self._spec.n_bodies
        expected_shapes: dict[str, tuple[int, ...]] = {
            "delayed": self._spec.spectrum_shape,
            "delayed_err": self._spec.deficit_shape,
            "recent": self._spec.spectrum_shape,
            "recent_err": self._spec.deficit_shape,
            "prev_pos": (m, n, 3),
            "last_q": (m, n),
            "cum_uptake": self._spec.deficit_shape,
            "cum_err": self._spec.deficit_shape,
            "incoming": (m, n),
            "incoming_err": (m, n),
            "prior_u": (m, n),
        }
        optional_shapes: dict[str, tuple[int, ...]] = {
            "delayed_err2": self._spec.deficit_shape,
            "recent_err2": self._spec.deficit_shape,
            "cum_err2": self._spec.deficit_shape,
            "incoming_err2": (m, n),
            "prior_u_err": (m, n),
            "prior_u_err2": (m, n),
        }
        def _parse_state_array(raw_val: Any, key: str, exp_shape: tuple[int, ...]) -> np.ndarray:
            raw_arr = np.asarray(raw_val)
            if raw_arr.dtype.kind not in ("f", "i", "u"):
                raise ValueError(
                    f"State[{key!r}] must have real numeric dtype (got {raw_arr.dtype})"
                )
            arr = np.asarray(raw_arr, dtype=np.float64)
            if arr.shape != exp_shape:
                raise ValueError(
                    f"State[{key!r}] must have shape {exp_shape}, got {arr.shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"State[{key!r}] contains non-finite values")
            return arr

        parsed: dict[str, np.ndarray] = {}
        for key, exp_shape in expected_shapes.items():
            if key not in state:
                raise ValueError(f"State missing required key {key!r}")
            parsed[key] = _parse_state_array(state[key], key, exp_shape)
        for key, exp_shape in optional_shapes.items():
            if key in state:
                parsed[key] = _parse_state_array(state[key], key, exp_shape)
            else:
                parsed[key] = np.zeros(exp_shape, dtype=np.float64)

        self._delayed[...] = parsed["delayed"]
        self._delayed_err[...] = parsed["delayed_err"]
        self._delayed_err2[...] = parsed["delayed_err2"]
        self._recent[...] = parsed["recent"]
        self._recent_err[...] = parsed["recent_err"]
        self._recent_err2[...] = parsed["recent_err2"]
        self._prev_pos[...] = parsed["prev_pos"]
        self._last_q[...] = parsed["last_q"]
        self._cum_uptake[...] = parsed["cum_uptake"]
        self._cum_err[...] = parsed["cum_err"]
        self._cum_err2[...] = parsed["cum_err2"]
        self._incoming[...] = parsed["incoming"]
        self._incoming_err[...] = parsed["incoming_err"]
        self._incoming_err2[...] = parsed["incoming_err2"]
        self._prior_u[...] = parsed["prior_u"]
        self._prior_u_err[...] = parsed["prior_u_err"]
        self._prior_u_err2[...] = parsed["prior_u_err2"]
        self._step_idx = int(step_raw)
        self._offer_ready = False
        self._cur_factors = None

    def mean_deficit_uM(self) -> np.ndarray:
        """Return compensated chamber-mean deficit (uM): shape ``(M,)`` or ``(M, N)``."""
        self._ensure_open()
        if self._spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            tot_0, tot_1, tot_2 = _td_add_td(
                self._cum_uptake,
                self._cum_err,
                self._cum_err2,
                self._incoming,
                self._incoming_err,
                self._incoming_err2,
            )
        else:
            tot_0, tot_1, tot_2 = self._cum_uptake, self._cum_err, self._cum_err2
        def_f64 = _td_div_td_rn(
            tot_0, tot_1, tot_2, self._vol_0, self._vol_1, self._vol_2
        )
        return np.asarray(def_f64, dtype=np.float64).copy()


_DEFAULT_EXPORT_REL_TOL = 2.0 * float(np.finfo(np.float64).eps)
_U64_F64_MAX = 0x7FEFFFFFFFFFFFFF
_F64_MAX = sys.float_info.max
_F64_MIN_SUBNORMAL = math.nextafter(0.0, math.inf)
_F64_MAX_FRAC = Fraction(_F64_MAX)
_F64_MAX_HALF_FRAC = _F64_MAX_FRAC + Fraction(math.ulp(_F64_MAX)) / 2


def _f64_to_u64(x: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", x))[0])


def _u64_to_f64(u: int) -> float:
    return float(struct.unpack("<d", struct.pack("<Q", u))[0])


def _frac_to_decimal_pos(f: Fraction) -> Decimal:
    """Convert strictly positive ``Fraction`` to ``Decimal`` without string-digit limits."""
    num = f.numerator
    den = f.denominator
    if num.bit_length() <= 1000 and den.bit_length() <= 1000:
        return Decimal(num) / Decimal(den)
    shift = num.bit_length() - den.bit_length()
    k = 272 - shift
    mant = (num << k) // den if k >= 0 else num // (den << (-k))
    return Decimal(mant) * (Decimal(2) ** (-k))


def _dec_to_nonneg_float(val: Decimal) -> float:
    """Convert non-negative ``Decimal`` to ``float``, preserving non-zero positivity."""
    if val == 0:
        return 0.0
    try:
        res = float(val)
    except OverflowError:
        return math.inf
    return _F64_MIN_SUBNORMAL if res == 0.0 else res


def _abs_affine_sqrt_div_v_dec(
    c: Fraction, d: Fraction, v: Fraction, sqrt_v_d: Decimal, v_d: Decimal
) -> Decimal:
    """Evaluate ``|c * sqrt(v) + d| / v`` in high-precision ``Decimal`` without cancellation."""
    if c == 0:
        if d == 0:
            return Decimal(0)
        return _frac_to_decimal_pos(abs(d / v))
    if d == 0:
        return _frac_to_decimal_pos(abs(c)) / sqrt_v_d

    abs_c_d = _frac_to_decimal_pos(abs(c))
    abs_d_d = _frac_to_decimal_pos(abs(d))
    sum_pos = abs_c_d * sqrt_v_d + abs_d_d
    if (c > 0) == (d > 0):
        return sum_pos / v_d
    num = abs(c * c * v - d * d)
    if num == 0:
        return Decimal(0)
    return _frac_to_decimal_pos(num) / (v_d * sum_pos)


def _abs_affine_sqrt_div_v(
    c: Fraction, d: Fraction, v: Fraction, sqrt_v_d: Decimal, v_d: Decimal
) -> float:
    """Evaluate ``|c * sqrt(v) + d| / v`` accurately without catastrophic cancellation."""
    return _dec_to_nonneg_float(_abs_affine_sqrt_div_v_dec(c, d, v, sqrt_v_d, v_d))


def _exact_round_meter_f64(
    a: Fraction, q: Fraction, v: Fraction, sqrt_v_d: Decimal, v_d: Decimal
) -> float:
    """Exact IEEE-754 binary64 round-to-nearest-even of ``(a * sqrt(v) + q) / v``.

    Uses exact rational ``Fraction`` arithmetic via ``PeriodicContact.meter_cut``
    (signed-square order comparison eliminating ``sqrt(v)`` without approximation).
    """
    if a == 0:
        if q == 0:
            return 0.0
        try:
            return float(q / v)
        except OverflowError:
            return math.inf if q > 0 else -math.inf

    a_sq_v = a * abs(a) * v
    c0 = a_sq_v + q * abs(q)  # compare(0): >0 iff x > 0, <0 iff x < 0, ==0 iff x == 0
    if c0 == 0:
        return 0.0
    neg = c0 < 0
    if neg:
        a = -a
        q = -q
        a_sq_v = -a_sq_v

    def _compare(boundary: Fraction) -> Fraction:
        d = boundary * v - q
        return a_sq_v - d * abs(d)

    if _compare(_F64_MAX_HALF_FRAC) >= 0:
        return -math.inf if neg else math.inf
    if _compare(_F64_MAX_FRAC) >= 0:
        return -_F64_MAX if neg else _F64_MAX

    # Now 0 < x < _F64_MAX strictly: compare(0) > 0 and compare(_F64_MAX) < 0.
    lo_u = 0
    hi_u = _U64_F64_MAX

    est = _abs_affine_sqrt_div_v(a, q, v, sqrt_v_d, v_d)
    if math.isfinite(est) and 0.0 <= est <= _F64_MAX:
        u_est = _f64_to_u64(est)
        c_est = _compare(Fraction(est))
        if c_est == 0:
            return 0.0 if est == 0.0 else (-est if neg else est)
        if c_est > 0:
            lo_u = u_est
            if u_est < _U64_F64_MAX:
                f_hi = _u64_to_f64(u_est + 1)
                c_hi = _compare(Fraction(f_hi))
                if c_hi == 0:
                    return -f_hi if neg else f_hi
                if c_hi < 0:
                    hi_u = u_est + 1
                else:
                    lo_u = u_est + 1
        else:
            hi_u = u_est
            if u_est > 0:
                f_lo = _u64_to_f64(u_est - 1)
                c_lo = _compare(Fraction(f_lo))
                if c_lo == 0:
                    return 0.0 if f_lo == 0.0 else (-f_lo if neg else f_lo)
                if c_lo > 0:
                    lo_u = u_est - 1
                else:
                    hi_u = u_est - 1

    while lo_u + 1 < hi_u:
        mid_u = (lo_u + hi_u) >> 1
        f_mid = _u64_to_f64(mid_u)
        c_mid = _compare(Fraction(f_mid))
        if c_mid == 0:
            return 0.0 if f_mid == 0.0 else (-f_mid if neg else f_mid)
        if c_mid > 0:
            lo_u = mid_u
        else:
            hi_u = mid_u

    lo_f = _u64_to_f64(lo_u)
    hi_f = _u64_to_f64(hi_u)
    side = _compare((Fraction(lo_f) + Fraction(hi_f)) / 2)
    if side > 0:
        res = hi_f
    elif side < 0:
        res = lo_f
    else:
        res = lo_f if (lo_u & 1) == 0 else hi_f
    return 0.0 if res == 0.0 else (-res if neg else res)


@dataclass(frozen=True)
class PeriodicContactConservationReport:
    """Independent mass conservation, positivity, and kernel-symmetry audit report."""

    ok: bool
    max_mass_residual_uM: float
    max_mean_deficit_residual_uM: float
    min_offered_conc_uM: float
    max_kernel_asymmetry: float
    errors: tuple[str, ...]
    max_zero_mode_residual_uM: float = 0.0
    max_meter_residual_uM: float = 0.0


def audit_periodic_contact_conservation(
    spec: PeriodicCubeContactSpec,
    *,
    spectrum: np.ndarray,
    mean_deficit_uM: np.ndarray,
    withdrawals_history: Sequence[np.ndarray] | np.ndarray,
    offered_history: Sequence[np.ndarray] | np.ndarray | None = None,
    matched_totals_history: Sequence[np.ndarray | float] | np.ndarray | None = None,
    initial_spectrum: np.ndarray | None = None,
    sample_positions_um: np.ndarray | None = None,
    mass_tol_uM: float = 1e-14,
    export_rel_tol: float = _DEFAULT_EXPORT_REL_TOL,
    symmetry_tol: float = 1e-15,
) -> PeriodicContactConservationReport:
    """Independently audit total dissolved mass conservation, positivity, and kernel symmetry.

    Checks:
      1. Internal mass meter: ``|mean_deficit_uM - expected_meter_f64| <= mass_tol_uM``
         where ``expected_meter_f64`` is the exact IEEE-754 binary64 round-to-nearest-even
         value of ``(init_k0 * sqrt(V) + sum(q)) / V`` computed via exact rational
         ``Fraction`` signed-square comparisons (``PeriodicContact.meter_cut``; strict
         absolute tolerance with zero export-rounding relaxation),
      2. Exported single-binary64 spectral zero mode:
         ``|k=0 mode / sqrt(V) - expected_mean| <= mass_tol_uM + export_rel_tol * scale``
         where ``scale = max(|expected_mean|, |k=0 mode / sqrt(V)|)`` budgets single-binary64
         coefficient rounding and ``sqrt(V)`` decoding separately from the internal meter,
      3. Strict positivity and finiteness of all recorded offered concentrations,
         strictly positive final mean chamber concentration / remaining background
         stock (``c_bg - mean_deficit_uM > 0`` and exact ``c_bg * V > init_k0 * sqrt(V) + sum(q)``),
         and finiteness of the exported spectrum,
      4. Green's kernel symmetry ``G(x_i, x_j) == G(x_j, x_i)`` on sampled body
         positions (when ``sample_positions_um`` is supplied).
    """
    spec.validate()
    if not (_is_real_finite(mass_tol_uM) and float(mass_tol_uM) >= 0.0):
        raise ValueError(f"mass_tol_uM must be finite and >= 0, got {mass_tol_uM!r}")
    if not (_is_real_finite(export_rel_tol) and float(export_rel_tol) >= 0.0):
        raise ValueError(f"export_rel_tol must be finite and >= 0, got {export_rel_tol!r}")
    if not (_is_real_finite(symmetry_tol) and float(symmetry_tol) >= 0.0):
        raise ValueError(f"symmetry_tol must be finite and >= 0, got {symmetry_tol!r}")
    if (
        matched_totals_history is not None
        and spec.mode_enum != PeriodicCubeContactMode.FOCAL_MATCHED
    ):
        raise ValueError(
            "matched_totals_history is only valid in mode='focal_matched', "
            f"got mode={spec.mode!r}"
        )
    mass_tol = float(mass_tol_uM)
    exp_rel_tol = float(export_rel_tol)
    sym_tol = float(symmetry_tol)
    errors: list[str] = []

    spec_arr = np.asarray(spectrum, dtype=np.float64)
    def_arr = np.asarray(mean_deficit_uM, dtype=np.float64)
    if spec_arr.shape != spec.spectrum_shape:
        errors.append(f"spectrum shape {spec_arr.shape} != expected {spec.spectrum_shape}")
    if def_arr.shape != spec.deficit_shape:
        errors.append(f"mean_deficit_uM shape {def_arr.shape} != expected {spec.deficit_shape}")
    if not np.all(np.isfinite(spec_arr)):
        errors.append("spectrum contains non-finite values")
    if not np.all(np.isfinite(def_arr)):
        errors.append("mean_deficit_uM contains non-finite values")

    m, n = spec.n_chambers, spec.n_bodies
    q_hist = np.asarray(withdrawals_history, dtype=np.float64)
    if q_hist.ndim == 2 and m == 1 and q_hist.shape[1] == n:
        q_hist = q_hist[:, None, :]
    q_hist_valid = q_hist.ndim == 3 and q_hist.shape[1:] == (m, n)
    if not q_hist_valid:
        errors.append(
            f"withdrawals_history must have shape (T, {m}, {n}), got {q_hist.shape}"
        )
    elif not np.all(np.isfinite(q_hist)):
        errors.append("withdrawals_history contains non-finite values")

    max_mass_res = math.inf
    max_zero_res = math.inf
    max_def_res = math.inf

    if not errors:
        init_m0_arr = np.zeros(spec.deficit_shape, dtype=np.float64)
        if initial_spectrum is not None:
            init_arr = np.asarray(initial_spectrum, dtype=np.float64)
            if init_arr.shape != spec.spectrum_shape or not np.all(np.isfinite(init_arr)):
                errors.append("initial_spectrum has invalid shape or non-finite values")
            else:
                init_m0_arr = np.asarray(init_arr[..., 0, 0, 0], dtype=np.float64)

        hist_per_ch: list[list[float]] | None = None
        if not errors and spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            if matched_totals_history is None:
                hist_per_ch = [q_hist[:, ch, :].ravel().tolist() for ch in range(m)]
            else:
                mt_arr = np.asarray(matched_totals_history, dtype=np.float64)
                if mt_arr.ndim == 1 and m == 1:
                    mt_arr = mt_arr[:, None]
                if mt_arr.shape != (q_hist.shape[0], m) or not np.all(np.isfinite(mt_arr)):
                    errors.append("matched_totals_history has invalid shape or NaNs")
                else:
                    hist_per_ch = [mt_arr[:, ch].tolist() for ch in range(m)]

        if not errors:
            k0_arr = np.asarray(spec_arr[..., 0, 0, 0], dtype=np.float64)
            z_diffs = np.empty(spec.deficit_shape, dtype=np.float64)
            m_diffs = np.empty(spec.deficit_shape, dtype=np.float64)

            lx_f, ly_f, lz_f = (Fraction(float(v)) for v in spec.box_lengths_um)
            vol_f = lx_f * ly_f * lz_f
            c_bg_f = Fraction(float(spec.background_conc_uM))
            zero_f = Fraction(0)

            worst_z_fail: tuple[Decimal, Decimal, Decimal] | None = None
            z_nonfinite_fail = False
            reported_stock_nonpos = False
            min_nonpos_final_conc = math.inf
            exact_stock_nonpos = False

            with decimal.localcontext() as ctx:
                ctx.prec = 80
                vol_d = _frac_to_decimal_pos(vol_f)
                sqrt_v_d = vol_d.sqrt()
                mass_tol_d = Decimal(mass_tol)
                exp_rel_tol_d = Decimal(exp_rel_tol)

                def _audit_entry(
                    init_a0: float,
                    hist_vals: list[float],
                    exported_a0: float,
                    meter_uM: float,
                ) -> tuple[float, float]:
                    nonlocal worst_z_fail, z_nonfinite_fail
                    nonlocal reported_stock_nonpos, min_nonpos_final_conc, exact_stock_nonpos
                    a_f = Fraction(init_a0)
                    q_f = sum((Fraction(w) for w in hist_vals), zero_f)
                    exp_a_f = Fraction(exported_a0)
                    final_diff_f = c_bg_f - Fraction(meter_uM)
                    if final_diff_f <= 0:
                        reported_stock_nonpos = True
                        try:
                            fc_val = float(final_diff_f)
                        except OverflowError:
                            fc_val = -math.inf
                        if fc_val < min_nonpos_final_conc:
                            min_nonpos_final_conc = fc_val
                    d_stock = c_bg_f * vol_f - q_f
                    if d_stock * abs(d_stock) - a_f * abs(a_f) * vol_f <= 0:
                        exact_stock_nonpos = True
                    z_res_d = _abs_affine_sqrt_div_v_dec(
                        exp_a_f - a_f, -q_f, vol_f, sqrt_v_d, vol_d
                    )
                    exp_scale_d = _abs_affine_sqrt_div_v_dec(a_f, q_f, vol_f, sqrt_v_d, vol_d)
                    dec_scale_d = _abs_affine_sqrt_div_v_dec(
                        exp_a_f, zero_f, vol_f, sqrt_v_d, vol_d
                    )
                    scale_d = exp_scale_d if exp_scale_d >= dec_scale_d else dec_scale_d
                    k0_tol_d = mass_tol_d + exp_rel_tol_d * scale_d
                    z_res_f = _dec_to_nonneg_float(z_res_d)
                    k0_tol_f = _dec_to_nonneg_float(k0_tol_d)
                    if z_res_d > k0_tol_d:
                        excess_d = z_res_d - k0_tol_d
                        if worst_z_fail is None or excess_d > worst_z_fail[0]:
                            worst_z_fail = (excess_d, z_res_d, k0_tol_d)
                    elif not (math.isfinite(z_res_f) and math.isfinite(k0_tol_f)):
                        z_nonfinite_fail = True

                    expected_meter_f64 = _exact_round_meter_f64(a_f, q_f, vol_f, sqrt_v_d, vol_d)
                    if math.isfinite(expected_meter_f64):
                        try:
                            m_res = float(abs(Fraction(meter_uM) - Fraction(expected_meter_f64)))
                        except OverflowError:
                            m_res = math.inf
                    else:
                        m_res = math.inf
                    return z_res_f, m_res

                if spec.mode_enum == PeriodicCubeContactMode.SHARED:
                    for ch in range(m):
                        zr, mr = _audit_entry(
                            float(init_m0_arr[ch]),
                            q_hist[:, ch, :].ravel().tolist(),
                            float(k0_arr[ch]),
                            float(def_arr[ch]),
                        )
                        z_diffs[ch] = zr
                        m_diffs[ch] = mr
                elif spec.mode_enum == PeriodicCubeContactMode.FOCAL_SELF:
                    for ch in range(m):
                        for i in range(n):
                            zr, mr = _audit_entry(
                                float(init_m0_arr[ch, i]),
                                q_hist[:, ch, i].tolist(),
                                float(k0_arr[ch, i]),
                                float(def_arr[ch, i]),
                            )
                            z_diffs[ch, i] = zr
                            m_diffs[ch, i] = mr
                else:
                    assert hist_per_ch is not None
                    for ch in range(m):
                        ch_hist = hist_per_ch[ch]
                        for i in range(n):
                            zr, mr = _audit_entry(
                                float(init_m0_arr[ch, i]),
                                ch_hist,
                                float(k0_arr[ch, i]),
                                float(def_arr[ch, i]),
                            )
                            z_diffs[ch, i] = zr
                            m_diffs[ch, i] = mr

            max_zero_res = float(np.max(z_diffs))
            max_def_res = float(np.max(m_diffs))
            max_mass_res = max(max_zero_res, max_def_res)
            if worst_z_fail is not None:
                _, worst_res_d, worst_tol_d = worst_z_fail
                errors.append(
                    f"Spectral k=0 mass conservation residual {worst_res_d:.3e} uM > "
                    f"tol {worst_tol_d:.3e} uM"
                )
            elif z_nonfinite_fail or not math.isfinite(max_zero_res):
                errors.append(
                    f"Spectral k=0 mass conservation residual {max_zero_res:.3e} uM is non-finite"
                )
            if (not math.isfinite(max_def_res)) or max_def_res > mass_tol:
                errors.append(
                    f"mean_deficit_uM residual {max_def_res:.3e} uM > tol {mass_tol:.3e} uM"
                )
            if reported_stock_nonpos:
                errors.append(
                    f"Final mean chamber concentration {min_nonpos_final_conc:.6e} uM <= 0 "
                    "(chamber inventory exhausted)"
                )
            elif exact_stock_nonpos:
                errors.append(
                    "Exact final chamber inventory <= 0 (background stock exhausted)"
                )

    min_offer = math.inf
    if offered_history is not None:
        raw_off = np.asarray(offered_history, dtype=np.float64)
        off_arr = raw_off
        if off_arr.ndim == 2 and m == 1 and off_arr.shape[1] == n:
            off_arr = off_arr[:, None, :]
        exp_t = q_hist.shape[0] if q_hist_valid else None
        shape_ok = (
            off_arr.ndim == 3
            and off_arr.shape[1:] == (m, n)
            and off_arr.size > 0
            and (exp_t is None or off_arr.shape[0] == exp_t)
        )
        if not shape_ok:
            exp_desc = f"({exp_t}, {m}, {n})" if exp_t is not None else f"(T>0, {m}, {n})"
            errors.append(
                f"offered_history must be non-empty with shape {exp_desc}, got {raw_off.shape}"
            )
            min_offer = math.nan
        elif not np.all(np.isfinite(off_arr)):
            errors.append("offered_history contains non-finite concentrations")
            min_offer = math.nan
        else:
            min_offer = float(np.min(off_arr))
            if min_offer <= 0.0:
                errors.append(f"Non-positive offered concentration {min_offer:.6e} uM detected")

    max_asym = 0.0
    if sample_positions_um is not None:
        pos = np.asarray(sample_positions_um, dtype=np.float64)
        if pos.ndim == 3:
            pos = pos.reshape(-1, 3)
        if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
            errors.append("sample_positions_um must have shape (K, 3) with finite values")
        else:
            nodes = build_gauss_legendre_nodes(
                spec.diffusivity_um2_s, spec.dt_s, spec.gl_inner_nodes, spec.gl_outer_nodes
            )
            k_pts = min(pos.shape[0], 16)
            for i in range(k_pts):
                for j in range(i + 1, k_pts):
                    k0_ij, k1_ij = eval_short_lag_kernels(pos[i], pos[j], spec, nodes=nodes)
                    k0_ji, k1_ji = eval_short_lag_kernels(pos[j], pos[i], spec, nodes=nodes)
                    max_asym = max(max_asym, abs(k0_ij - k0_ji), abs(k1_ij - k1_ji))
            if max_asym > sym_tol:
                errors.append(
                    f"Short-lag Green's kernel asymmetry {max_asym:.3e} > tol {sym_tol:.3e}"
                )

    return PeriodicContactConservationReport(
        ok=(len(errors) == 0),
        max_mass_residual_uM=max_mass_res,
        max_mean_deficit_residual_uM=max_def_res,
        min_offered_conc_uM=min_offer,
        max_kernel_asymmetry=max_asym,
        errors=tuple(errors),
        max_zero_mode_residual_uM=max_zero_res,
        max_meter_residual_uM=max_def_res,
    )


# ---------------------------------------------------------------------------
# Content-addressed NVCC compilation cache & GPU ctypes driver
# ---------------------------------------------------------------------------

_DLL_CACHE_LOCK = threading.Lock()
_DLL_CACHE: dict[tuple[str, bool, str], tuple[ct.CDLL, Path, PtxasDiagnostics | None]] = {}


def _bind_pcc_cdll(so_path: Path) -> ct.CDLL:
    dll = ct.CDLL(str(so_path))
    dp = ct.POINTER(ct.c_double)
    ip = ct.POINTER(ct.c_int)
    vp = ct.c_void_p
    vpp = ct.POINTER(ct.c_void_p)

    dll.cells_pcc_open.argtypes = [
        ct.c_int,  # device_id
        ct.c_int, ct.c_int, ct.c_int,  # M, N, mode
        ct.c_int, ct.c_int, ct.c_int,  # nx, ny, nz
        ct.c_int,  # n_nodes
        ct.c_double, ct.c_double, ct.c_double,  # lx, ly, lz
        ct.c_double, ct.c_double, ct.c_double,  # width, c_bg_uM, self_k0
        dp, dp, dp, dp, dp, dp, dp, dp, dp,  # freq/scale xyz, decay, carry, nodes
        vpp,  # handle_out
    ]
    dll.cells_pcc_open.restype = ct.c_int

    dll.cells_pcc_offer.argtypes = [vp, dp, dp]
    dll.cells_pcc_offer.restype = ct.c_int

    dll.cells_pcc_take.argtypes = [vp, dp, dp]
    dll.cells_pcc_take.restype = ct.c_int

    dll.cells_pcc_step.argtypes = [vp, dp, dp, dp, dp]
    dll.cells_pcc_step.restype = ct.c_int

    dll.cells_pcc_offer_device.argtypes = [vp, vp, vp, vp, ct.c_int]
    dll.cells_pcc_offer_device.restype = ct.c_int

    dll.cells_pcc_take_device.argtypes = [vp, vp, vp, vp, ct.c_int]
    dll.cells_pcc_take_device.restype = ct.c_int

    dll.cells_pcc_get_spectrum.argtypes = [vp, dp]
    dll.cells_pcc_get_spectrum.restype = ct.c_int

    dll.cells_pcc_set_spectrum.argtypes = [vp, dp]
    dll.cells_pcc_set_spectrum.restype = ct.c_int

    dll.cells_pcc_get_deficit.argtypes = [vp, dp]
    dll.cells_pcc_get_deficit.restype = ct.c_int

    dll.cells_pcc_get_last_error.argtypes = [vp, ip]
    dll.cells_pcc_get_last_error.restype = ct.c_int

    dll.cells_pcc_close.argtypes = [vp]
    dll.cells_pcc_close.restype = ct.c_int
    return dll


def compile_periodic_contact_library(
    *,
    arch: str | None = None,
    fmad: bool = True,
    cache_dir: Path | None = None,
    spec_sha256: str | None = None,
    toolchain: CudaToolchain | None = None,
) -> tuple[Path, PtxasDiagnostics | None]:
    """Compile (or reuse cached) FP64 shared library for ``periodic_cube_contact.cu``."""
    tc = find_toolchain(arch=arch) if toolchain is None else toolchain
    src_bytes = _PCC_KERNEL_SOURCE.read_bytes()
    h = hashlib.sha256()
    h.update(src_bytes)
    h.update(f"|arch={tc.arch}|fmad={int(bool(fmad))}|nvcc={tc.nvcc_version}".encode())
    if spec_sha256 is not None:
        h.update(f"|spec={spec_sha256}".encode())
    build_id = h.hexdigest()[:24]

    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    build_dir = root / "periodic_contact" / f"pcc_{build_id}"
    out_so = build_dir / "libcells_periodic_cube_contact.so"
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
            _PCC_KERNEL_SOURCE,
            tmp_so,
            include_dirs=(KERNELS_DIR,),
            fmad=bool(fmad),
            extra_flags=("-Xcompiler", "-Werror"),
        )
        os.replace(tmp_so, out_so)
        return out_so, diag
    finally:
        if tmp_so.exists():
            try:
                tmp_so.unlink()
            except OSError:
                pass


def _load_pcc_dll(
    *,
    arch: str | None = None,
    fmad: bool = True,
    cache_dir: Path | None = None,
    spec_sha256: str | None = None,
) -> tuple[ct.CDLL, Path, PtxasDiagnostics | None]:
    tc = find_toolchain(arch=arch)
    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    cache_key = (
        tc.arch,
        bool(fmad),
        f"{tc.nvcc_version}|{root.resolve()}|{spec_sha256 or ''}",
    )
    with _DLL_CACHE_LOCK:
        cached = _DLL_CACHE.get(cache_key)
        if cached is not None and cached[1].is_file():
            return cached
        so_path, diag = compile_periodic_contact_library(
            arch=tc.arch,
            fmad=fmad,
            cache_dir=root,
            spec_sha256=spec_sha256,
            toolchain=tc,
        )
        dll = _bind_pcc_cdll(so_path)
        entry = (dll, so_path, diag)
        _DLL_CACHE[cache_key] = entry
        return entry


class PeriodicCubeContactGpu:
    """CUDA FP64 continuous periodic cube-contact solver with host & device-pointer APIs."""

    def __init__(
        self,
        spec: PeriodicCubeContactSpec,
        *,
        device_id: int = 0,
        fmad: bool = True,
        arch: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self._spec = spec.validate()
        if not (_is_strict_int(device_id) and int(device_id) >= 0):
            raise ValueError(f"device_id must be a strict int >= 0, got {device_id!r}")
        self._device_id = int(device_id)
        self._fmad = bool(fmad)
        self._handle: ct.c_void_p | None = None
        self._closed = False
        self._step_idx = 0
        self._offer_ready = False

        self._tables = build_mode_tables(self._spec)
        self._nodes = build_gauss_legendre_nodes(
            self._spec.diffusivity_um2_s,
            self._spec.dt_s,
            self._spec.gl_inner_nodes,
            self._spec.gl_outer_nodes,
        )
        self._self_k0 = (
            eval_self_lag0_kernel(self._spec, nodes=self._nodes)
            if self._spec.is_focal
            else 0.0
        )

        self._dll, self._lib_path, self._ptxas = _load_pcc_dll(
            arch=arch,
            fmad=self._fmad,
            cache_dir=cache_dir,
        )

        fx, fy, fz = self._tables.freqs
        sx, sy, sz = self._tables.scales
        nx, ny, nz = self._tables.dims
        decay_flat = np.ascontiguousarray(self._tables.decay.ravel(), dtype=np.float64)
        carry_flat = np.ascontiguousarray(self._tables.carry.ravel(), dtype=np.float64)
        lx, ly, lz = self._spec.box_lengths_um

        handle = ct.c_void_p()
        rc = self._dll.cells_pcc_open(
            self._device_id,
            int(self._spec.n_chambers),
            int(self._spec.n_bodies),
            int(self._spec.mode_enum),
            int(nx),
            int(ny),
            int(nz),
            int(self._nodes.shape[0]),
            float(lx),
            float(ly),
            float(lz),
            float(self._spec.cube_side_um),
            float(self._spec.background_conc_uM),
            float(self._self_k0),
            _as_double_ptr(fx),
            _as_double_ptr(sx),
            _as_double_ptr(fy),
            _as_double_ptr(sy),
            _as_double_ptr(fz),
            _as_double_ptr(sz),
            _as_double_ptr(decay_flat),
            _as_double_ptr(carry_flat),
            _as_double_ptr(self._nodes),
            ct.byref(handle),
        )
        if rc != 0 or not handle.value:
            raise PeriodicContactError(f"cells_pcc_open failed ({rc}): {decode_pcc_error(rc)}")
        self._handle = handle
        self._offer_buf = np.empty(
            (int(self._spec.n_chambers), int(self._spec.n_bodies)), dtype=np.float64
        )
        self._spec_buf = np.empty(self._spec.spectrum_shape, dtype=np.float64)
        self._def_buf = np.empty(self._spec.deficit_shape, dtype=np.float64)

    @property
    def spec(self) -> PeriodicCubeContactSpec:
        return self._spec

    @property
    def step_index(self) -> int:
        return self._step_idx

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def library_path(self) -> Path:
        return self._lib_path

    @property
    def ptxas_diagnostics(self) -> PtxasDiagnostics | None:
        return self._ptxas

    def _ensure_open(self) -> ct.c_void_p:
        if self._closed or self._handle is None:
            raise PeriodicContactError("PeriodicCubeContactGpu is closed")
        return self._handle

    def __enter__(self) -> PeriodicCubeContactGpu:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def offer(self, positions_um: np.ndarray) -> np.ndarray:
        """Evaluate offered solute concentrations ``c_offer`` (uM) on GPU."""
        handle = self._ensure_open()
        self._offer_ready = False
        pos, squeezed = _normalize_positions(positions_um, self._spec)
        rc = self._dll.cells_pcc_offer(
            handle,
            _as_double_ptr(pos),
            _as_double_ptr(self._offer_buf),
        )
        if rc != 0:
            self._offer_ready = False
            raise PeriodicContactError(f"cells_pcc_offer failed ({rc}): {decode_pcc_error(rc)}")
        if not np.all(np.isfinite(self._offer_buf)) or float(np.min(self._offer_buf)) <= 0.0:
            self._offer_ready = False
            raise PeriodicContactError(
                f"{decode_pcc_error(-20)}: min_conc={float(np.min(self._offer_buf)):.6e} uM"
            )
        self._offer_ready = True
        return self._offer_buf[0].copy() if squeezed else self._offer_buf.copy()

    def take(
        self,
        withdrawals: np.ndarray,
        *,
        matched_totals: np.ndarray | float | None = None,
    ) -> None:
        """Apply body withdrawals ``q`` (zmol = uM * um^3) on GPU and advance state."""
        handle = self._ensure_open()
        if not self._offer_ready:
            raise PeriodicContactError(decode_pcc_error(-3))
        q = _normalize_withdrawals(withdrawals, self._spec)
        mt = _normalize_matched_totals(matched_totals, self._spec)
        rc = self._dll.cells_pcc_take(
            handle,
            _as_double_ptr(q),
            _as_double_ptr(mt),
        )
        if rc != 0:
            raise PeriodicContactError(f"cells_pcc_take failed ({rc}): {decode_pcc_error(rc)}")
        self._step_idx += 1
        self._offer_ready = False

    def step(
        self,
        positions_um: np.ndarray,
        withdrawals: np.ndarray,
        *,
        matched_totals: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Combined ``offer(positions_um)`` followed by ``take(withdrawals)`` on GPU."""
        conc = self.offer(positions_um)
        self.take(withdrawals, matched_totals=matched_totals)
        return conc

    def offer_device(
        self,
        d_pos_ptr: int,
        d_out_conc_ptr: int,
        *,
        stream: int | None = None,
        sync: bool = True,
    ) -> None:
        """Zero-host-copy device-to-device offer accepting raw GPU device pointers.

        ``d_pos_ptr`` points to contiguous device FP64 ``[M, N, 3]`` coordinates;
        ``d_out_conc_ptr`` points to contiguous device FP64 ``[M, N]`` output buffer.
        Pass ``sync=False`` and a shared CUDA stream to couple directly with
        ``FusedCudaSession.step_device`` without host synchronization.
        """
        handle = self._ensure_open()
        self._offer_ready = False
        if not (_is_strict_int(d_pos_ptr) and int(d_pos_ptr) > 0):
            raise ValueError(
                f"d_pos_ptr must be a positive integer device pointer, got {d_pos_ptr!r}"
            )
        if not (_is_strict_int(d_out_conc_ptr) and int(d_out_conc_ptr) > 0):
            raise ValueError(
                f"d_out_conc_ptr must be a positive integer device pointer, got {d_out_conc_ptr!r}"
            )
        if stream is not None and not (_is_strict_int(stream) and int(stream) >= 0):
            raise ValueError(f"stream must be None or non-negative integer handle, got {stream!r}")
        rc = self._dll.cells_pcc_offer_device(
            handle,
            ct.c_void_p(int(d_pos_ptr)),
            ct.c_void_p(int(d_out_conc_ptr)),
            ct.c_void_p(0 if stream is None else int(stream)),
            1 if sync else 0,
        )
        if rc != 0:
            self._offer_ready = False
            raise PeriodicContactError(
                f"cells_pcc_offer_device failed ({rc}): {decode_pcc_error(rc)}"
            )
        self._offer_ready = True

    def take_device(
        self,
        d_withdrawals_ptr: int,
        *,
        d_matched_totals_ptr: int | None = None,
        stream: int | None = None,
        sync: bool = True,
    ) -> None:
        """Zero-host-copy device-to-device take accepting raw GPU device pointers."""
        handle = self._ensure_open()
        if not self._offer_ready:
            raise PeriodicContactError(decode_pcc_error(-3))
        if not (_is_strict_int(d_withdrawals_ptr) and int(d_withdrawals_ptr) > 0):
            raise ValueError(
                "d_withdrawals_ptr must be a positive integer device pointer, "
                f"got {d_withdrawals_ptr!r}"
            )
        if d_matched_totals_ptr is not None:
            if self._spec.mode_enum != PeriodicCubeContactMode.FOCAL_MATCHED:
                raise ValueError(
                    "d_matched_totals_ptr is only valid in mode='focal_matched'"
                )
            if not (_is_strict_int(d_matched_totals_ptr) and int(d_matched_totals_ptr) > 0):
                raise ValueError(
                    "d_matched_totals_ptr must be a positive integer device pointer, "
                    f"got {d_matched_totals_ptr!r}"
                )
        if stream is not None and not (_is_strict_int(stream) and int(stream) >= 0):
            raise ValueError(f"stream must be None or non-negative integer handle, got {stream!r}")
        rc = self._dll.cells_pcc_take_device(
            handle,
            ct.c_void_p(int(d_withdrawals_ptr)),
            ct.c_void_p(0 if d_matched_totals_ptr is None else int(d_matched_totals_ptr)),
            ct.c_void_p(0 if stream is None else int(stream)),
            1 if sync else 0,
        )
        if rc != 0:
            raise PeriodicContactError(
                f"cells_pcc_take_device failed ({rc}): {decode_pcc_error(rc)}"
            )
        self._step_idx += 1
        self._offer_ready = False

    def export_spectrum(self) -> np.ndarray:
        """Copy the end-of-step deficit spectrum from device memory."""
        handle = self._ensure_open()
        rc = self._dll.cells_pcc_get_spectrum(handle, _as_double_ptr(self._spec_buf))
        if rc != 0:
            raise PeriodicContactError(
                f"cells_pcc_get_spectrum failed ({rc}): {decode_pcc_error(rc)}"
            )
        return self._spec_buf.copy()

    def import_spectrum(self, modes: np.ndarray) -> None:
        """Upload a mode spectrum snapshot (resets short-lag history and sub-ULP tails)."""
        handle = self._ensure_open()
        arr = np.asarray(modes, dtype=np.float64)
        if arr.shape != self._spec.spectrum_shape:
            raise ValueError(
                f"modes must have shape {self._spec.spectrum_shape}, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("modes contains non-finite values")
        contig = np.ascontiguousarray(arr, dtype=np.float64)
        rc = self._dll.cells_pcc_set_spectrum(handle, _as_double_ptr(contig))
        if rc != 0:
            raise PeriodicContactError(
                f"cells_pcc_set_spectrum failed ({rc}): {decode_pcc_error(rc)}"
            )
        self._step_idx = 0
        self._offer_ready = False

    def mean_deficit_uM(self) -> np.ndarray:
        """Copy compensated chamber-mean deficits (uM) from device memory."""
        handle = self._ensure_open()
        rc = self._dll.cells_pcc_get_deficit(handle, _as_double_ptr(self._def_buf))
        if rc != 0:
            raise PeriodicContactError(
                f"cells_pcc_get_deficit failed ({rc}): {decode_pcc_error(rc)}"
            )
        return self._def_buf.copy()

    def last_error_flag(self) -> int:
        """Query the device error flag after asynchronous ``offer_device`` calls."""
        handle = self._ensure_open()
        flag = ct.c_int(0)
        rc = self._dll.cells_pcc_get_last_error(handle, ct.byref(flag))
        if rc != 0:
            raise PeriodicContactError(
                f"cells_pcc_get_last_error failed ({rc}): {decode_pcc_error(rc)}"
            )
        return int(flag.value)

    def close(self) -> None:
        """Idempotently release all device memory and CUDA stream resources."""
        if not self._closed and self._handle is not None:
            self._dll.cells_pcc_close(self._handle)
            self._handle = None
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


PeriodicCubeContactSolver = PeriodicCubeContactGpu

__all__ = [
    "PCC_ERROR_MESSAGES",
    "VALID_PERIODIC_CONTACT_MODES",
    "PeriodicContactConservationReport",
    "PeriodicContactError",
    "PeriodicContactModeTables",
    "PeriodicCubeContactCpu",
    "PeriodicCubeContactGpu",
    "PeriodicCubeContactMode",
    "PeriodicCubeContactSolver",
    "PeriodicCubeContactSpec",
    "antiderivative_1d",
    "audit_periodic_contact_conservation",
    "build_gauss_legendre_nodes",
    "build_mode_tables",
    "compile_periodic_contact_library",
    "cube_heat_kernel_1d",
    "decode_pcc_error",
    "eval_self_lag0_kernel",
    "eval_short_lag_kernels",
]
