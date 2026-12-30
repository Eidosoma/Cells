"""General-purpose FP64 CUDA & CPU continuous periodic cube-contact continuum operator.

Implements an exact, grid-free (zero voxel interpolation) periodic diffusion
continuum operator on a 3D rectangular periodic domain
``[0, Lx) x [0, Ly) x [0, Lz)`` coupled to ``N`` moving cubic bodies of side
``W`` across ``M >= 1`` simultaneous chambers:

- **Short-lag (lag 0 & lag 1):** Exact real-space 1D periodic cube-to-cube heat
  integrals integrated over time via composite multi-panel Gauss-Legendre
  quadrature evaluated in pure-arithmetic double-double precision (using
  IEEE-754 ``remainder`` and FMA-immune double-double ``exp``/``erfc`` kernels
  yielding bitwise 0-ULP CPU/GPU parity and two-word ``(short_hi, short_lo)``
  short-lag debits).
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
import functools
import hashlib
import json
import math
import os
import struct
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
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

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_PCC_KERNEL_SOURCE = KERNELS_DIR / "periodic_cube_contact.cu"

_INV_SQRT_PI_HI = 0.5641895835477563  # 0x1.20dd750429b6dp-1
_INV_SQRT_PI_LO = 7.66772980658294e-18  # 0x1.1ae3a914fed80p-57
_INV_SQRT_PI = _INV_SQRT_PI_HI
_LN2_HI = 0.6931471805599453  # 0x1.62e42fefa39efp-1
_LN2_LO = 2.3190468138462996e-17  # 0x1.abc9e3b39803fp-56
_INV_LN2 = 1.4426950408889634  # 0x1.71547652b82fep+0
_TWO_PI = 2.0 * math.pi
_TAIL_SIGMA_CUTOFF = 9.0
_MAX_TOTAL_MODES = 5_000_000

VALID_PERIODIC_CONTACT_MODES: tuple[str, ...] = (
    "shared",
    "focal_self",
    "focal_matched",
)

VALID_SHORT_LAG_PRECISIONS: tuple[str, ...] = (
    "double_double",
    "auto",
    "fp64",
)


class PeriodicCubeContactMode(IntEnum):
    """Coupling mode for the periodic cube-contact continuum operator."""

    SHARED = 0
    FOCAL_SELF = 1
    FOCAL_MATCHED = 2


class ShortLagPrecision(IntEnum):
    """Short-lag real-space quadrature evaluation precision policy."""

    DOUBLE_DOUBLE = 0
    AUTO = 1
    FP64 = 2


_MODE_STR_TO_ENUM: dict[str, PeriodicCubeContactMode] = {
    "shared": PeriodicCubeContactMode.SHARED,
    "focal_self": PeriodicCubeContactMode.FOCAL_SELF,
    "focal_matched": PeriodicCubeContactMode.FOCAL_MATCHED,
}

_MODE_ENUM_TO_STR: dict[PeriodicCubeContactMode, str] = {
    v: k for k, v in _MODE_STR_TO_ENUM.items()
}

_PRECISION_STR_TO_ENUM: dict[str, ShortLagPrecision] = {
    "double_double": ShortLagPrecision.DOUBLE_DOUBLE,
    "auto": ShortLagPrecision.AUTO,
    "fp64": ShortLagPrecision.FP64,
}

_PRECISION_ENUM_TO_STR: dict[ShortLagPrecision, str] = {
    v: k for k, v in _PRECISION_STR_TO_ENUM.items()
}


def _resolve_short_lag_precision(
    spec_prec: ShortLagPrecision,
    override: str | ShortLagPrecision | None,
) -> ShortLagPrecision:
    if override is None:
        return spec_prec
    if isinstance(override, ShortLagPrecision):
        return override
    if isinstance(override, str) and override in _PRECISION_STR_TO_ENUM:
        return _PRECISION_STR_TO_ENUM[override]
    raise ValueError(
        f"short_lag_precision must be one of {VALID_SHORT_LAG_PRECISIONS}, got {override!r}"
    )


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


_DD_SPLIT = 134217729.0  # 2**27 + 1 (Veltkamp / Dekker exact FP64 split)
_MATH_FMA = getattr(math, "fma", None)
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
    """Exact Dekker/FMA product matching IEEE-754 ``fma(a, b, -p)`` across all FP64 exponents."""
    p = a * b
    if p == 0.0 or not math.isfinite(p):
        return p, 0.0
    if _MATH_FMA is not None:
        return p, _MATH_FMA(a, b, -p)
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
    if isinstance(a, np.ndarray) and a.size == 1:
        if isinstance(b, (float, int, np.floating)):
            p_s, e_s = _two_prod_scalar(float(a.item()), float(b))
            return np.full(a.shape, p_s, dtype=np.float64), np.full(a.shape, e_s, dtype=np.float64)
        if isinstance(b, np.ndarray) and b.size == 1 and b.shape == a.shape:
            p_s, e_s = _two_prod_scalar(float(a.item()), float(b.item()))
            return np.full(a.shape, p_s, dtype=np.float64), np.full(a.shape, e_s, dtype=np.float64)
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
    s = a_hi + b_hi
    bb = s - a_hi
    e = (a_hi - (s - bb)) + (b_hi - bb)
    t = a_lo + b_lo
    bb = t - a_lo
    f = (a_lo - (t - bb)) + (b_lo - bb)
    et = e + t
    s2 = s + et
    bb = s2 - s
    e2 = (s - (s2 - bb)) + (et - bb)
    ef = e2 + f
    r0 = s2 + ef
    bb = r0 - s2
    r1 = (s2 - (r0 - bb)) + (ef - bb)
    return r0, r1


def _dd_mul_dd(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> tuple[Any, Any]:
    p, e = _two_prod(a_hi, b_hi)
    c = e + (a_hi * b_lo + a_lo * b_hi)
    return _two_sum(p, c)


def _dd_div_dd(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> tuple[Any, Any]:
    q0 = a_hi / b_hi
    p0, p1 = _dd_mul_dd(q0, 0.0, b_hi, b_lo)
    r0, r1 = _dd_add_dd(a_hi, a_lo, -p0, -p1)
    q1 = (r0 + r1) / b_hi
    return _two_sum(q0, q1)


def _dd_inv_scalar(a_hi: float, a_lo: float) -> tuple[float, float]:
    return _dd_div_dd(1.0, 0.0, a_hi, a_lo)


def _dd_sqrt_scalar(a_hi: float, a_lo: float) -> tuple[float, float]:
    s0 = math.sqrt(a_hi)
    sq_hi, sq_lo = _two_prod(s0, s0)
    r_hi, _ = _dd_add_dd(a_hi, a_lo, -sq_hi, -sq_lo)
    s1 = r_hi / (2.0 * s0)
    return _two_sum(s0, s1)


def _td_renorm4_scalar(a0: float, a1: float, a2: float, a3: float) -> tuple[float, float, float]:
    s = a2 + a3
    bb = s - a2
    t3 = (a2 - (s - bb)) + (a3 - bb)
    t2 = s
    s = a1 + t2
    bb = s - a1
    t2 = (a1 - (s - bb)) + (t2 - bb)
    t1 = s
    s = a0 + t1
    bb = s - a0
    t1 = (a0 - (s - bb)) + (t1 - bb)
    t0 = s

    s = t0 + t1
    bb = s - t0
    t1 = (t0 - (s - bb)) + (t1 - bb)
    t0 = s
    s = t1 + t2
    bb = s - t1
    t2 = (t1 - (s - bb)) + (t2 - bb)
    t1 = s
    s = t2 + t3
    bb = s - t2
    t3 = (t2 - (s - bb)) + (t3 - bb)
    t2 = s

    s = t2 + t3
    bb = s - t2
    t3 = (t2 - (s - bb)) + (t3 - bb)
    t2 = s
    s = t1 + t2
    bb = s - t1
    t2 = (t1 - (s - bb)) + (t2 - bb)
    t1 = s
    s = t0 + t1
    bb = s - t0
    t1 = (t0 - (s - bb)) + (t1 - bb)
    t0 = s

    s = t0 + t1
    bb = s - t0
    t1 = (t0 - (s - bb)) + (t1 - bb)
    t0 = s
    s = t1 + t2
    bb = s - t1
    t2 = (t1 - (s - bb)) + (t2 - bb)
    t1 = s
    s = t0 + t1
    bb = s - t0
    t1 = (t0 - (s - bb)) + (t1 - bb)
    t0 = s
    s = t1 + t2
    bb = s - t1
    t2 = (t1 - (s - bb)) + (t2 - bb)
    t1 = s
    return t0, t1, t2


def _td_renorm4(a0: Any, a1: Any, a2: Any, a3: Any) -> tuple[Any, Any, Any]:
    """Branchless 4-to-3 canonical non-overlapping expansion renormalization (~159 bits)."""
    if (
        isinstance(a0, float)
        and isinstance(a1, float)
        and isinstance(a2, float)
        and isinstance(a3, float)
    ):
        return _td_renorm4_scalar(a0, a1, a2, a3)
    if (
        isinstance(a0, np.ndarray)
        and a0.size == 1
        and isinstance(a1, np.ndarray)
        and a1.size == 1
        and isinstance(a2, np.ndarray)
        and a2.size == 1
        and a0.shape == a1.shape == a2.shape
    ):
        if isinstance(a3, (float, int, np.floating)) or (
            isinstance(a3, np.ndarray) and a3.size == 1 and a3.shape == a0.shape
        ):
            v3 = float(a3.item()) if isinstance(a3, np.ndarray) else float(a3)
            r0, r1, r2 = _td_renorm4_scalar(
                float(a0.item()), float(a1.item()), float(a2.item()), v3
            )
            sh = a0.shape
            return (
                np.full(sh, r0, dtype=np.float64),
                np.full(sh, r1, dtype=np.float64),
                np.full(sh, r2, dtype=np.float64),
            )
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


def _sort4_abs_desc(
    x0: float, x1: float, x2: float, x3: float
) -> tuple[float, float, float, float]:
    if abs(x0) < abs(x1):
        x0, x1 = x1, x0
    if abs(x2) < abs(x3):
        x2, x3 = x3, x2
    if abs(x0) < abs(x2):
        x0, x2 = x2, x0
    if abs(x1) < abs(x3):
        x1, x3 = x3, x1
    if abs(x1) < abs(x2):
        x1, x2 = x2, x1
    return x0, x1, x2, x3


def _split_scale_td(
    x0: float, x1: float, x2: float, shift: int
) -> tuple[float, float, float, float, float, float]:
    """Partition a 3-limb expansion into exact normal scaled limbs (``ex + shift >= -800``)
    and untouched deferred remainder limbs (``ex + shift < -800``), both compacted left."""
    s0 = s1 = s2 = 0.0
    r0 = r1 = r2 = 0.0
    if x0 != 0.0:
        if math.frexp(x0)[1] + shift < -800:
            r0 = x0
        else:
            s0 = _ldexp_safe(x0, shift)
    if x1 != 0.0:
        if math.frexp(x1)[1] + shift < -800:
            r1 = x1
        else:
            s1 = _ldexp_safe(x1, shift)
    if x2 != 0.0:
        if math.frexp(x2)[1] + shift < -800:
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


def _split_scale_qd(
    x0: float, x1: float, x2: float, x3: float, shift: int
) -> tuple[float, float, float, float, float, float, float, float]:
    """Partition 4 descending-magnitude terms into exact scaled limbs (``ex + shift >= -800``)
    and deferred remainder limbs (``ex + shift < -800``), both compacted left."""
    s0 = s1 = s2 = s3 = 0.0
    r0 = r1 = r2 = r3 = 0.0
    if x0 != 0.0:
        if math.frexp(x0)[1] + shift < -800:
            r0 = x0
        else:
            s0 = _ldexp_safe(x0, shift)
    if x1 != 0.0:
        if math.frexp(x1)[1] + shift < -800:
            r1 = x1
        else:
            s1 = _ldexp_safe(x1, shift)
    if x2 != 0.0:
        if math.frexp(x2)[1] + shift < -800:
            r2 = x2
        else:
            s2 = _ldexp_safe(x2, shift)
    if x3 != 0.0:
        if math.frexp(x3)[1] + shift < -800:
            r3 = x3
        else:
            s3 = _ldexp_safe(x3, shift)
    s0, s1, s2, s3 = _sort4_abs_desc(s0, s1, s2, s3)
    r0, r1, r2, r3 = _sort4_abs_desc(r0, r1, r2, r3)
    return s0, s1, s2, s3, r0, r1, r2, r3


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
    short_lo: float = 0.0,
    d0: float = 0.0,
    d1: float = 0.0,
    d2: float = 0.0,
) -> float:
    """Exact 3-limb offer ``(2*(c_bg - old - short_hi - short_lo)*V - (2*D + 2*I + p)) / (2*V)``.

    Implements Lean's ``PeriodicContact.peer_offer_pos`` and
    ``PeriodicOffer.split_decision`` sign-preserving numerator without collapsing
    ``short_hi + short_lo`` or the 3-limb ``k = 0`` delayed mass ``D`` before
    subtracting from ``c_bg - old_non_dc`` and peer terms. Uses bounded iterative
    deferred-limb scaling uniformly for zero and nonzero ``D``, ``I``, ``p``
    (preserving monotonicity across ``I = p = 0`` vs ``I > 0`` and ``D = 0`` vs
    ``D > 0``) so extreme exponent spans never drop or subnormal-truncate lower
    limbs before cancellation.
    """
    if not (
        math.isfinite(c_bg)
        and math.isfinite(old_val)
        and math.isfinite(short_val)
        and math.isfinite(short_lo)
        and math.isfinite(d0)
        and math.isfinite(d1)
        and math.isfinite(d2)
        and math.isfinite(i0)
        and math.isfinite(i1)
        and math.isfinite(i2)
        and math.isfinite(p0)
        and math.isfinite(p1)
        and math.isfinite(p2)
        and math.isfinite(v0)
    ):
        return math.nan

    c0, c1, c2, c3 = _sort4_abs_desc(c_bg, -old_val, -short_val, -short_lo)
    i0, i1, i2 = _sort3_abs_desc(i0, i1, i2)
    p0, p1, p2 = _sort3_abs_desc(p0, p1, p2)
    d0, d1, d2 = _sort3_abs_desc(d0, d1, d2)

    _, exp_v = math.frexp(v0)
    ev = -exp_v
    v0_s, v1_s, v2_s = _ldexp_safe(v0, ev), _ldexp_safe(v1, ev), _ldexp_safe(v2, ev)

    res0 = res1 = res2 = 0.0
    res_shift = 0
    sentinel = -100000

    for pass_idx in range(10):
        exp_cv = (1 + math.frexp(c0)[1] + exp_v) if c0 != 0.0 else sentinel
        exp_i2 = (1 + math.frexp(i0)[1]) if i0 != 0.0 else sentinel
        exp_p = math.frexp(p0)[1] if p0 != 0.0 else sentinel
        exp_r = (math.frexp(res0)[1] + res_shift) if res0 != 0.0 else sentinel
        exp_d2 = (1 + math.frexp(d0)[1]) if d0 != 0.0 else sentinel

        exps = [exp_cv, exp_i2, exp_p, exp_r, exp_d2]
        tags = [0, 1, 2, 3, 4]
        for a_i, b_i in (
            (0, 1),
            (2, 3),
            (0, 2),
            (1, 3),
            (1, 2),
            (3, 4),
            (2, 3),
            (1, 2),
            (0, 1),
        ):
            if exps[a_i] < exps[b_i]:
                exps[a_i], exps[b_i] = exps[b_i], exps[a_i]
                tags[a_i], tags[b_i] = tags[b_i], tags[a_i]

        exp_max = exps[0]
        if exp_max == sentinel:
            return 0.0

        e_scale = -exp_max
        ec = e_scale - ev + 1
        ei = e_scale + 1
        ep = e_scale
        er = e_scale + res_shift
        ed = e_scale + 1

        n0 = n1 = n2 = 0.0
        for idx_t in range(5):
            if exps[idx_t] == sentinel:
                break
            tag = tags[idx_t]
            if tag == 0:
                s0, s1, s2, s3, c0, c1, c2, c3 = _split_scale_qd(c0, c1, c2, c3, ec)
                s0, s1, s2 = _td_renorm4(s0, s1, s2, s3)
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
            elif tag == 3:
                r0_s = _ldexp_safe(res0, er)
                r1_s = _ldexp_safe(res1, er)
                r2_s = _ldexp_safe(res2, er)
                n0, n1, n2 = _td_add_td(n0, n1, n2, r0_s, r1_s, r2_s)
            else:
                s0, s1, s2, d0, d1, d2 = _split_scale_td(d0, d1, d2, ed)
                if s0 != 0.0:
                    n0, n1, n2 = _td_add_td(n0, n1, n2, -s0, -s1, -s2)

        has_rem = (c0 != 0.0) or (i0 != 0.0) or (p0 != 0.0) or (d0 != 0.0)
        if not has_rem or pass_idx == 9:
            return _td_div_td_scaled_rn_scalar(n0, n1, n2, v0_s, v1_s, v2_s, ev - e_scale - 1)
        if n0 == 0.0:
            res0 = res1 = res2 = 0.0
            res_shift = 0
            continue
        if math.frexp(n0)[1] < -600:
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
    short_lo: np.ndarray | None = None,
    dm0: np.ndarray | None = None,
    dm1: np.ndarray | None = None,
    dm2: np.ndarray | None = None,
) -> np.ndarray:
    """Elementwise compensated offer matching CUDA ``cells_pcc_math::td_peer_offer_rn``."""
    out = np.empty(old_val.shape, dtype=np.float64)
    out_f = out.ravel()
    c_bg_f = float(c_bg)
    v0_f, v1_f, v2_f = float(v0), float(v1), float(v2)
    slo_arr = (
        np.zeros(old_val.shape, dtype=np.float64)
        if short_lo is None
        else np.asarray(short_lo, dtype=np.float64)
    )
    dm0_arr = (
        np.zeros(old_val.shape, dtype=np.float64)
        if dm0 is None
        else np.broadcast_to(np.asarray(dm0, dtype=np.float64), old_val.shape)
    )
    dm1_arr = (
        np.zeros(old_val.shape, dtype=np.float64)
        if dm1 is None
        else np.broadcast_to(np.asarray(dm1, dtype=np.float64), old_val.shape)
    )
    dm2_arr = (
        np.zeros(old_val.shape, dtype=np.float64)
        if dm2 is None
        else np.broadcast_to(np.asarray(dm2, dtype=np.float64), old_val.shape)
    )
    for idx, (ov, sv, sl, i0, i1, i2, p0, p1, p2, d0, d1, d2) in enumerate(
        zip(
            old_val.ravel(),
            short_val.ravel(),
            slo_arr.ravel(),
            inc0.ravel(),
            inc1.ravel(),
            inc2.ravel(),
            pu0.ravel(),
            pu1.ravel(),
            pu2.ravel(),
            dm0_arr.ravel(),
            dm1_arr.ravel(),
            dm2_arr.ravel(),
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
            float(sl),
            float(d0),
            float(d1),
            float(d2),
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
    short_lag_precision: str = "double_double"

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
        short_lag_precision: str | ShortLagPrecision = "double_double",
    ) -> PeriodicCubeContactSpec:
        """Factory normalizing mode/tuple types and validating immediately."""
        if isinstance(mode, PeriodicCubeContactMode):
            mode_str = _MODE_ENUM_TO_STR[mode]
        else:
            mode_str = str(mode)
        if isinstance(short_lag_precision, ShortLagPrecision):
            prec_val: Any = _PRECISION_ENUM_TO_STR[short_lag_precision]
        else:
            prec_val = short_lag_precision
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
            short_lag_precision=prec_val,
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
        if (
            not isinstance(self.short_lag_precision, str)
            or self.short_lag_precision not in _PRECISION_STR_TO_ENUM
        ):
            errors.append(
                f"short_lag_precision must be one of {VALID_SHORT_LAG_PRECISIONS}, "
                f"got {self.short_lag_precision!r}"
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
    def short_lag_precision_enum(self) -> ShortLagPrecision:
        return _PRECISION_STR_TO_ENUM[self.short_lag_precision]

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
        out: dict[str, Any] = {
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
        if self.short_lag_precision != "double_double":
            out["short_lag_precision"] = str(self.short_lag_precision)
        return out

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
            short_lag_precision=data.get("short_lag_precision", "double_double"),
        )

    @property
    def sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of the canonical specification."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(payload).hexdigest()

    @property
    def estimated_short_lag_quadrature_tol(self) -> float:
        """O(1) Bernstein-strip estimate of worst-case short-lag relative quadrature error.

        Diagnostic-only (excluded from ``to_dict()`` and ``sha256``). Reflects the
        actual panel schedule across ``SHARED`` (including wide-cube/anisotropic
        ``W > min(L)/2`` and arbitrary peer separations ``d >= 0``) and moving
        ``FOCAL_*`` regimes, and drives near-depletion adaptive quadrature refinement.
        """
        return _estimate_short_lag_quadrature_tol(
            self.box_lengths_um,
            self.cube_side_um,
            self.diffusivity_um2_s,
            self.dt_s,
            self.gl_inner_nodes,
            self.gl_outer_nodes,
            self.mode_enum == PeriodicCubeContactMode.SHARED,
        )


_QUAD_REFINE_TRIGGER_TOL = 1.0e-12
_QUAD_REFINE_SAFETY_FACTOR = 64.0
_QUAD_REFINE_ORDERS: tuple[tuple[int, int], ...] = ((80, 24), (160, 48), (256, 64))


def _estimate_short_lag_quadrature_tol(
    box_lengths_um: Sequence[float],
    cube_side_um: float,
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int,
    gl_outer_nodes: int,
    off_diagonal: bool,
) -> float:
    """Bernstein-strip relative quadrature error bound matching the active panel schedule."""
    b_max = math.sqrt(4.0 * float(diffusivity_um2_s) * float(dt_s))
    w_val = float(cube_side_um)
    gap = min(float(v) for v in box_lengths_um) - w_val
    ell = min(w_val, gap) if gap > 0.0 else w_val
    n_in = int(gl_inner_nodes)
    n_out = int(gl_outer_nodes)
    if ell <= 0.0 or b_max <= 0.0:
        return 1.0

    outer_tol = 1.0e-15 if n_out >= 12 else min(1.0, math.exp(-1.5 * n_out))

    if off_diagonal or w_val <= gap:
        if (not off_diagonal) and w_val <= gap and b_max > 60.0 * w_val and 20 <= n_in < 60:
            # Focal log-knee panel has n0 = max(4, n_in // 10) on Panel 0, so moving
            # focal displacements (0 < d < W/6) do not gain the stationary 2x rate.
            u_s = min(0.10 * ell / b_max, 0.10)
            if u_s <= 0.0:
                return 1.0
            t_max = math.asinh(1.0 / u_s)
            est = math.exp(-math.pi * n_in / t_max)
            return min(1.0, max(1.0e-15, outer_tol, est))
        if n_in >= 60:
            u_s = min(0.12 * ell / b_max, 0.12)
            if u_s <= 0.0:
                return 1.0
            t_max = math.acosh(1.0 + 1.0 / u_s)
            if 2.0 * t_max > n_in:
                return 1.0
            est = math.exp(-math.pi * n_in / t_max)
            return min(1.0, max(1.0e-15, outer_tol, est))
        if n_in >= 20:
            u_s = min(0.10 * ell / b_max, 0.10)
            if u_s <= 0.0:
                return 1.0
            t_max = math.asinh(1.0 / u_s)
            if 2.0 * t_max > n_in:
                return 1.0
            est = math.exp(-math.pi * n_in / t_max)
            if off_diagonal:
                # Arbitrary peer separations d != 0 can place a kink |d - W| << u_s * b_max
                # in the linear origin region of sinh(t), yielding an O(exp(-0.55*n_in))
                # floor (~2.8e-10 at n_in=40) that cosh-1 at n_in>=80 eliminates.
                est = max(est, math.exp(-0.55 * n_in))
            return min(1.0, max(1.0e-15, outer_tol, est))
        # n_in < 20 quartic v-panel fallback
        u_s = min(0.10 * ell / b_max, 0.10)
        if u_s <= 0.0:
            return 1.0
        t_max = math.asinh(1.0 / u_s)
        est = max(math.exp(-math.pi * n_in / t_max), math.exp(-0.55 * n_in))
        return min(1.0, max(1.0e-15, outer_tol, est))

    # Focal wide-cube regime (not off_diagonal and W > min(L)/2):
    # Match Panel 0's actual linear-in-u node count n0 in _build_gauss_legendre_nodes_dd_cached
    # so moving focal steps whose erfc kink lands inside [0, u0] trigger near-zero refinement.
    u_s = min(0.10 * ell / b_max, 0.10)
    if u_s <= 0.0:
        return 1.0
    t_max = math.asinh(1.0 / u_s)
    est = math.exp(-math.pi * n_in / t_max)
    u0 = ell / (6.0 * b_max) if b_max > 0.0 else 1.0
    if ell < 0.25 * b_max and n_in >= 20:
        n0 = max(4, n_in // 10)
    elif 1e-6 < u0 < 0.7 and n_in >= 16:
        n0 = max(4, min(n_in // 3, int(round(n_in * min(0.35, 1.7 * u0)))))
    else:
        n0 = n_in
    est = max(est, math.exp(-3.5 * n0), math.exp(-0.55 * n_in))
    return min(1.0, max(1.0e-15, outer_tol, est))


def _quad_refine_stages(spec: PeriodicCubeContactSpec) -> tuple[tuple[int, int, float], ...]:
    """Return adaptive near-zero ``cosh - 1`` refinement stages ``(n_in, n_out, band_tol)``.

    Empty whenever the base spec already clears ``<= 1e-12``. Base tables remain unchanged
    for fixed-order quadrature evaluation; refinement triggers only on flagged near-zero cells.
    """
    tol = spec.estimated_short_lag_quadrature_tol
    if tol <= _QUAD_REFINE_TRIGGER_TOL:
        return ()
    cur_in = int(spec.gl_inner_nodes)
    cur_out = int(spec.gl_outer_nodes)
    stages: list[tuple[int, int, float]] = []
    prev_tol = tol
    for cand_in, cand_out in _QUAD_REFINE_ORDERS:
        nxt_in = max(cand_in, cur_in)
        nxt_out = max(cand_out, cur_out)
        if nxt_in == cur_in and nxt_out == cur_out:
            continue
        stages.append((nxt_in, nxt_out, _QUAD_REFINE_SAFETY_FACTOR * prev_tol))
        cur_in, cur_out = nxt_in, nxt_out
        prev_tol = _estimate_short_lag_quadrature_tol(
            spec.box_lengths_um,
            spec.cube_side_um,
            spec.diffusivity_um2_s,
            spec.dt_s,
            cur_in,
            cur_out,
            True,
        )
        if prev_tol <= _QUAD_REFINE_TRIGGER_TOL:
            break
    return tuple(stages)


@dataclass(frozen=True)
class PeriodicContactModeTables:
    """Precomputed 1D orthonormal trigonometric frequencies, scales, and lag factors."""

    freqs: tuple[np.ndarray, np.ndarray, np.ndarray]
    scales: tuple[np.ndarray, np.ndarray, np.ndarray]
    decay: np.ndarray  # float64 [nx, ny, nz]
    carry: np.ndarray  # float64 [nx, ny, nz]
    dims: tuple[int, int, int]


_GL_DD_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_GL_DD_LOCK = threading.Lock()


def _leggauss_dd(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Double-double Newton-refined Gauss-Legendre nodes/weights on ``[-1, 1]``."""
    cached = _GL_DD_CACHE.get(n)
    if cached is not None:
        return cached
    with _GL_DD_LOCK:
        cached = _GL_DD_CACHE.get(n)
        if cached is not None:
            return cached
        x0, _ = np.polynomial.legendre.leggauss(n)
        xh = np.empty(n, dtype=np.float64)
        xl = np.empty(n, dtype=np.float64)
        wh = np.empty(n, dtype=np.float64)
        wl = np.empty(n, dtype=np.float64)
        half = (n + 1) // 2
        fn = float(n)
        for idx in range(half):
            a, b = float(x0[idx]), 0.0
            for _ in range(4):
                p0h, p0l = 1.0, 0.0
                p1h, p1l = a, b
                for k in range(2, n + 1):
                    t0, t1 = _dd_mul_dd(a, b, p1h, p1l)
                    t0, t1 = _dd_mul_dd(float(2 * k - 1), 0.0, t0, t1)
                    u0, u1 = _dd_mul_dd(float(k - 1), 0.0, p0h, p0l)
                    s0, s1 = _dd_add_dd(t0, t1, -u0, -u1)
                    p2h, p2l = _dd_div_dd(s0, s1, float(k), 0.0)
                    p0h, p0l = p1h, p1l
                    p1h, p1l = p2h, p2l
                t0, t1 = _dd_mul_dd(a, b, p1h, p1l)
                t0, t1 = _dd_add_dd(t0, t1, -p0h, -p0l)
                t0, t1 = _dd_mul_dd(fn, 0.0, t0, t1)
                x2h, x2l = _dd_mul_dd(a, b, a, b)
                dmh, dml = _dd_add_dd(x2h, x2l, -1.0, 0.0)
                dph, dpl = _dd_div_dd(t0, t1, dmh, dml)
                dxh, dxl = _dd_div_dd(p1h, p1l, dph, dpl)
                a, b = _dd_add_dd(a, b, -dxh, -dxl)
            p0h, p0l = 1.0, 0.0
            p1h, p1l = a, b
            for k in range(2, n + 1):
                t0, t1 = _dd_mul_dd(a, b, p1h, p1l)
                t0, t1 = _dd_mul_dd(float(2 * k - 1), 0.0, t0, t1)
                u0, u1 = _dd_mul_dd(float(k - 1), 0.0, p0h, p0l)
                s0, s1 = _dd_add_dd(t0, t1, -u0, -u1)
                p2h, p2l = _dd_div_dd(s0, s1, float(k), 0.0)
                p0h, p0l = p1h, p1l
                p1h, p1l = p2h, p2l
            t0, t1 = _dd_mul_dd(a, b, p1h, p1l)
            t0, t1 = _dd_add_dd(t0, t1, -p0h, -p0l)
            t0, t1 = _dd_mul_dd(fn, 0.0, t0, t1)
            x2h, x2l = _dd_mul_dd(a, b, a, b)
            omx2h, omx2l = _dd_add_dd(1.0, 0.0, -x2h, -x2l)
            dph, dpl = _dd_div_dd(t0, t1, -omx2h, -omx2l)
            dp2h, dp2l = _dd_mul_dd(dph, dpl, dph, dpl)
            denh, denl = _dd_mul_dd(omx2h, omx2l, dp2h, dp2l)
            whv, wlv = _dd_div_dd(2.0, 0.0, denh, denl)
            xh[idx], xl[idx] = a, b
            wh[idx], wl[idx] = whv, wlv
            xh[n - 1 - idx], xl[n - 1 - idx] = -a, -b
            wh[n - 1 - idx], wl[n - 1 - idx] = whv, wlv
        if n % 2 == 1:
            xh[n // 2] = 0.0
            xl[n // 2] = 0.0
        res = (xh, xl, wh, wl)
        _GL_DD_CACHE[n] = res
        return res


def _split_panel_budget(total: int, weights: Sequence[float], min_pts: int = 4) -> list[int]:
    w_sum = sum(weights)
    raw = [total * w / w_sum for w in weights]
    counts = [max(min_pts, int(round(r))) for r in raw]
    while sum(counts) > total:
        idx = max(
            range(len(counts)),
            key=lambda i: counts[i] - raw[i] if counts[i] > min_pts else -1e9,
        )
        counts[idx] -= 1
    while sum(counts) < total:
        idx = max(range(len(counts)), key=lambda i: raw[i] - counts[i])
        counts[idx] += 1
    return counts


def _append_lin_u_panel(
    rows_hi: list[tuple[float, float, float]],
    rows_lo: list[tuple[float, float, float]],
    ua: float,
    ub: float,
    n_pts: int,
    bmax_h: float,
    bmax_l: float,
) -> None:
    if n_pts > 40:
        n_sub = int(math.ceil(n_pts / 40.0))
        base = n_pts // n_sub
        rem = n_pts % n_sub
        for k in range(n_sub):
            c = base + (1 if k < rem else 0)
            a = ua + (ub - ua) * (k / n_sub)
            b = ua + (ub - ua) * ((k + 1) / n_sub) if k + 1 < n_sub else ub
            _append_lin_u_panel(rows_hi, rows_lo, a, b, c, bmax_h, bmax_l)
        return
    xh, xl, wh, wl = _leggauss_dd(n_pts)
    mid_h, mid_l = _two_sum(0.5 * ua, 0.5 * ub)
    half_h, half_l = _two_sum(0.5 * ub, -0.5 * ua)
    for i in range(n_pts):
        th, tl = _dd_mul_dd(half_h, half_l, float(xh[i]), float(xl[i]))
        uh, ul = _dd_add_dd(mid_h, mid_l, th, tl)
        duh, dul = _dd_mul_dd(half_h, half_l, float(wh[i]), float(wl[i]))
        sh, sl = _dd_mul_dd(uh, ul, uh, ul)
        dsh, dsl = _dd_mul_dd(2.0 * uh, 2.0 * ul, duh, dul)
        bh, bl = _dd_mul_dd(bmax_h, bmax_l, uh, ul)
        omsh, omsl = _dd_add_dd(1.0, 0.0, -sh, -sl)
        w0h, w0l = _dd_mul_dd(omsh, omsl, dsh, dsl)
        w1h, w1l = _dd_mul_dd(sh, sl, dsh, dsl)
        rows_hi.append((float(bh), float(w0h), float(w1h)))
        rows_lo.append((float(bl), float(w0l), float(w1l)))


def _append_log_u_panel(
    rows_hi: list[tuple[float, float, float]],
    rows_lo: list[tuple[float, float, float]],
    ua: float,
    ub: float,
    n_pts: int,
    bmax_h: float,
    bmax_l: float,
) -> None:
    if n_pts > 40:
        n_sub = int(math.ceil(n_pts / 40.0))
        base = n_pts // n_sub
        rem = n_pts % n_sub
        for k in range(n_sub):
            c = base + (1 if k < rem else 0)
            a = ua * ((ub / ua) ** (k / n_sub))
            b = ua * ((ub / ua) ** ((k + 1) / n_sub)) if k + 1 < n_sub else ub
            _append_log_u_panel(rows_hi, rows_lo, a, b, c, bmax_h, bmax_l)
        return
    xh, xl, wh, wl = _leggauss_dd(n_pts)
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        d_ua = Decimal.from_float(ua)
        d_ub = Decimal.from_float(ub)
        d_lr = (d_ub / d_ua).ln()
        d_bmax = Decimal.from_float(bmax_h) + Decimal.from_float(bmax_l)
        one = Decimal(1)
        two = Decimal(2)
        half = Decimal("0.5")
        for i in range(n_pts):
            t = half * (
                one + Decimal.from_float(float(xh[i])) + Decimal.from_float(float(xl[i]))
            )
            dt_g = half * (
                Decimal.from_float(float(wh[i])) + Decimal.from_float(float(wl[i]))
            )
            u = d_ua * (d_lr * t).exp()
            s = u * u
            ds = two * d_lr * s * dt_g
            d_b = d_bmax * u
            d_w0 = (one - s) * ds
            d_w1 = s * ds
            bh = float(d_b)
            bh, bl = _two_sum(bh, float(d_b - Decimal.from_float(bh)))
            w0h = float(d_w0)
            w0h, w0l = _two_sum(w0h, float(d_w0 - Decimal.from_float(w0h)))
            w1h = float(d_w1)
            w1h, w1l = _two_sum(w1h, float(d_w1 - Decimal.from_float(w1h)))
            rows_hi.append((float(bh), float(w0h), float(w1h)))
            rows_lo.append((float(bl), float(w0l), float(w1l)))


def _append_quartic_v_panel(
    rows_hi: list[tuple[float, float, float]],
    rows_lo: list[tuple[float, float, float]],
    va: float,
    vb: float,
    n_pts: int,
    bmax_h: float,
    bmax_l: float,
) -> None:
    """Integrate ``s in [va^4, vb^4]`` via ``b = b_max * v^2`` (``s = v^4, ds = 4 v^3 dv``).

    Clusters quadrature points quadratically toward ``b = 0``, resolving both
    self-contact and overlapping cube pairs (``0 < d < W``) in double-double precision.
    """
    if n_pts > 40:
        n_sub = int(math.ceil(n_pts / 40.0))
        base = n_pts // n_sub
        rem = n_pts % n_sub
        for k in range(n_sub):
            c = base + (1 if k < rem else 0)
            a = va + (vb - va) * (k / n_sub)
            b = va + (vb - va) * ((k + 1) / n_sub) if k + 1 < n_sub else vb
            _append_quartic_v_panel(rows_hi, rows_lo, a, b, c, bmax_h, bmax_l)
        return
    xh, xl, wh, wl = _leggauss_dd(n_pts)
    mid_h, mid_l = _two_sum(0.5 * va, 0.5 * vb)
    half_h, half_l = _two_sum(0.5 * vb, -0.5 * va)
    for i in range(n_pts):
        th, tl = _dd_mul_dd(half_h, half_l, float(xh[i]), float(xl[i]))
        vh, vl = _dd_add_dd(mid_h, mid_l, th, tl)
        dvh, dvl = _dd_mul_dd(half_h, half_l, float(wh[i]), float(wl[i]))
        uh, ul = _dd_mul_dd(vh, vl, vh, vl)
        v3h, v3l = _dd_mul_dd(uh, ul, vh, vl)
        sh, sl = _dd_mul_dd(uh, ul, uh, ul)
        dsh, dsl = _dd_mul_dd(4.0 * v3h, 4.0 * v3l, dvh, dvl)
        bh, bl = _dd_mul_dd(bmax_h, bmax_l, uh, ul)
        omsh, omsl = _dd_add_dd(1.0, 0.0, -sh, -sl)
        w0h, w0l = _dd_mul_dd(omsh, omsl, dsh, dsl)
        w1h, w1l = _dd_mul_dd(sh, sl, dsh, dsl)
        rows_hi.append((float(bh), float(w0h), float(w1h)))
        rows_lo.append((float(bl), float(w0l), float(w1l)))


def _append_analytic_u_panel(
    rows_hi: list[tuple[float, float, float]],
    rows_lo: list[tuple[float, float, float]],
    u_s: float,
    n_pts: int,
    bmax_h: float,
    bmax_l: float,
    *,
    use_cosh: bool,
) -> None:
    """Unsplit analytic map on ``u in [0, 1]`` evaluated in 44-digit Decimal to 106-bit DD.

    - ``use_cosh=False``: ``u(t) = u_s * sinh(t)`` on ``t in [0, asinh(1 / u_s)]``.
    - ``use_cosh=True``:  ``u(t) = u_s * (cosh(t) - 1)`` on ``t in [0, acosh(1 + 1 / u_s)]``.

    Uses full unsplit ``_leggauss_dd(n_pts)`` (no sub-panel chop or ``n0 <= 12`` cap),
    giving uniform geometric convergence across self-contact, overlapping pairs, and
    narrow nonoverlapping gaps ``|d - W| << W``.
    """
    xh, xl, wh, wl = _leggauss_dd(n_pts)
    with decimal.localcontext() as ctx:
        ctx.prec = 44
        d_bmax = Decimal.from_float(bmax_h) + Decimal.from_float(bmax_l)
        d_us = Decimal.from_float(u_s)
        one = Decimal(1)
        two = Decimal(2)
        half = Decimal("0.5")
        if use_cosh:
            y = one + one / d_us
            d_t_max = (y + (y * y - one).sqrt()).ln()
        else:
            inv_us = one / d_us
            d_t_max = (inv_us + (one + inv_us * inv_us).sqrt()).ln()
        half_t = half * d_t_max
        for i in range(n_pts):
            xi = Decimal.from_float(float(xh[i])) + Decimal.from_float(float(xl[i]))
            wi = Decimal.from_float(float(wh[i])) + Decimal.from_float(float(wl[i]))
            t = half_t * (one + xi)
            dt_g = half_t * wi
            et = t.exp()
            emt = one / et
            sh = half * (et - emt)
            ch = half * (et + emt)
            if use_cosh:
                u = d_us * (ch - one)
                du = d_us * sh * dt_g
            else:
                u = d_us * sh
                du = d_us * ch * dt_g
            s = u * u
            ds = two * u * du
            d_b = d_bmax * u
            d_w0 = (one - s) * ds
            d_w1 = s * ds
            bh = float(d_b)
            bh, bl = _two_sum(bh, float(d_b - Decimal.from_float(bh)))
            w0h = float(d_w0)
            w0h, w0l = _two_sum(w0h, float(d_w0 - Decimal.from_float(w0h)))
            w1h = float(d_w1)
            w1h, w1l = _two_sum(w1h, float(d_w1 - Decimal.from_float(w1h)))
            rows_hi.append((float(bh), float(w0h), float(w1h)))
            rows_lo.append((float(bl), float(w0l), float(w1l)))


def _append_outer_s_panel(
    rows_hi: list[tuple[float, float, float]],
    rows_lo: list[tuple[float, float, float]],
    sa: float,
    sb: float,
    n_pts: int,
    bmax_h: float,
    bmax_l: float,
) -> None:
    if n_pts > 40:
        n_sub = int(math.ceil(n_pts / 40.0))
        base = n_pts // n_sub
        rem = n_pts % n_sub
        for k in range(n_sub):
            c = base + (1 if k < rem else 0)
            a = sa + (sb - sa) * (k / n_sub)
            b = sa + (sb - sa) * ((k + 1) / n_sub) if k + 1 < n_sub else sb
            _append_outer_s_panel(rows_hi, rows_lo, a, b, c, bmax_h, bmax_l)
        return
    xh, xl, wh, wl = _leggauss_dd(n_pts)
    mid_h, mid_l = _two_sum(0.5 * sa, 0.5 * sb)
    half_h, half_l = _two_sum(0.5 * sb, -0.5 * sa)
    for i in range(n_pts):
        th, tl = _dd_mul_dd(half_h, half_l, float(xh[i]), float(xl[i]))
        sh, sl = _dd_add_dd(mid_h, mid_l, th, tl)
        dsh, dsl = _dd_mul_dd(half_h, half_l, float(wh[i]), float(wl[i]))
        sqh, sql = _dd_sqrt_scalar(sh, sl)
        bh, bl = _dd_mul_dd(bmax_h, bmax_l, sqh, sql)
        twomsh, twomsl = _dd_add_dd(2.0, 0.0, -sh, -sl)
        w1h, w1l = _dd_mul_dd(twomsh, twomsl, dsh, dsl)
        rows_hi.append((float(bh), 0.0, float(w1h)))
        rows_lo.append((float(bl), 0.0, float(w1l)))


@functools.lru_cache(maxsize=64)
def _build_gauss_legendre_nodes_dd_cached(
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int,
    gl_outer_nodes: int,
    cube_side_um: float | None,
    box_lengths_um: tuple[float, float, float] | None,
    off_diagonal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    w_val = cube_side_um
    l_min = min(box_lengths_um) if box_lengths_um is not None else None
    n_in = int(gl_inner_nodes)
    n_out = int(gl_outer_nodes)
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        d_bmax = (
            Decimal(4)
            * Decimal.from_float(float(diffusivity_um2_s))
            * Decimal.from_float(float(dt_s))
        ).sqrt()
        bmax_h = float(d_bmax)
        bmax_h, bmax_l = _two_sum(bmax_h, float(d_bmax - Decimal.from_float(bmax_h)))
    b_max = bmax_h

    rows_hi: list[tuple[float, float, float]] = []
    rows_lo: list[tuple[float, float, float]] = []
    gap = (l_min - w_val) if (w_val is not None and l_min is not None) else None
    ell: float | None = None
    if w_val is not None:
        ell = min(w_val, gap) if (gap is not None and gap > 0.0) else w_val

    if w_val is not None and (off_diagonal or gap is None or w_val <= gap):
        # Analytic map regime (all SHARED geometries including wide-cube/anisotropic
        # W > min(L)/2, plus cube-in-box focal modes W <= min(L)/2):
        # - Focal self-contact (off_diagonal=False, W <= min(L)/2) at b_max / W > 60 and
        #   20 <= n_in < 60 preserves < 1e-12 stationary self-contact accuracy down to
        #   W = 0.005 um.
        # - Otherwise: unsplit smooth analytic map scaled by ell = min(W, gap) evaluated
        #   in 44-digit Decimal:
        #     * n_in >= 60: u(t) = u_s * (cosh(t) - 1), u_s = min(0.12 * ell / b_max, 0.12)
        #     * 20 <= n_in < 60: u(t) = u_s * sinh(t), u_s = min(0.10 * ell / b_max, 0.10)
        #   resolving self-contact, overlapping pairs, wide-cube/anisotropic boxes, and
        #   narrow nonoverlapping gaps uniformly for any separation d >= 0.
        assert ell is not None
        if (
            (not off_diagonal)
            and (gap is None or w_val <= gap)
            and b_max > 60.0 * w_val
            and 20 <= n_in < 60
            and (w_val / 6.0) / b_max > 0.0
        ):
            u0 = (w_val / 6.0) / b_max
            u1 = min((1.8 * w_val) / b_max, 0.45)
            u_img = min(0.5, gap / (6.0 * b_max)) if gap is not None else 0.5
            n0 = max(4, n_in // 10)
            rem = n_in - n0
            _append_lin_u_panel(rows_hi, rows_lo, 0.0, u0, n0, bmax_h, bmax_l)
            if u_img > u1 * 1.3 and u_img < 0.85 and rem >= 16:
                if u_img < 0.45:
                    c = _split_panel_budget(rem, (13.0, 9.0, 14.0), min_pts=4)
                    _append_log_u_panel(rows_hi, rows_lo, u0, u1, c[0], bmax_h, bmax_l)
                    _append_log_u_panel(rows_hi, rows_lo, u1, u_img, c[1], bmax_h, bmax_l)
                    _append_log_u_panel(rows_hi, rows_lo, u_img, 1.0, c[2], bmax_h, bmax_l)
                else:
                    c = _split_panel_budget(rem, (14.0, 14.0, 8.0), min_pts=4)
                    _append_log_u_panel(rows_hi, rows_lo, u0, u1, c[0], bmax_h, bmax_l)
                    _append_log_u_panel(rows_hi, rows_lo, u1, u_img, c[1], bmax_h, bmax_l)
                    _append_lin_u_panel(rows_hi, rows_lo, u_img, 1.0, c[2], bmax_h, bmax_l)
            elif u0 * 1.3 < u_img < u1 / 1.3 and rem >= 16:
                c = _split_panel_budget(rem, (12.0, 12.0, 12.0), min_pts=4)
                _append_log_u_panel(rows_hi, rows_lo, u0, u_img, c[0], bmax_h, bmax_l)
                _append_log_u_panel(rows_hi, rows_lo, u_img, u1, c[1], bmax_h, bmax_l)
                if u1 < 0.35:
                    _append_log_u_panel(rows_hi, rows_lo, u1, 1.0, c[2], bmax_h, bmax_l)
                else:
                    _append_lin_u_panel(rows_hi, rows_lo, u1, 1.0, c[2], bmax_h, bmax_l)
            else:
                c = _split_panel_budget(rem, (16.0, 20.0), min_pts=4)
                _append_log_u_panel(rows_hi, rows_lo, u0, u1, c[0], bmax_h, bmax_l)
                _append_log_u_panel(rows_hi, rows_lo, u1, 1.0, c[1], bmax_h, bmax_l)
        elif n_in >= 60:
            u_s = min(0.12 * ell / b_max, 0.12)
            t_max = math.acosh(1.0 + 1.0 / u_s) if u_s > 0.0 else math.inf
            if 2.0 * t_max <= n_in:
                _append_analytic_u_panel(
                    rows_hi, rows_lo, u_s, n_in, bmax_h, bmax_l, use_cosh=True
                )
            else:
                _append_quartic_v_panel(rows_hi, rows_lo, 0.0, 1.0, n_in, bmax_h, bmax_l)
        elif n_in >= 20:
            u_s = min(0.10 * ell / b_max, 0.10)
            t_max = math.asinh(1.0 / u_s) if u_s > 0.0 else math.inf
            if 2.0 * t_max <= n_in:
                _append_analytic_u_panel(
                    rows_hi, rows_lo, u_s, n_in, bmax_h, bmax_l, use_cosh=False
                )
            else:
                _append_quartic_v_panel(rows_hi, rows_lo, 0.0, 1.0, n_in, bmax_h, bmax_l)
        else:
            _append_quartic_v_panel(rows_hi, rows_lo, 0.0, 1.0, n_in, bmax_h, bmax_l)
    elif ell is not None and ell < 0.25 * b_max and n_in >= 20:
        # Ultra-wide-cube focal regime (off_diagonal=False, gap = min(L) - W < 0.25 * b_max < W):
        # exact polynomial on [0, gap/6], log across periodic-image erfc knee
        # [gap/6, 1.8*gap], transition log panel, and linear tail to 1.0.
        assert gap is not None
        u0 = (gap / 6.0) / b_max
        u1 = min((1.8 * gap) / b_max, 0.45)
        n0 = max(4, n_in // 10)
        rem = n_in - n0
        _append_lin_u_panel(rows_hi, rows_lo, 0.0, u0, n0, bmax_h, bmax_l)
        if u1 < 0.35 and rem >= 16:
            u2 = min(0.5, max(u1 * 3.0, 0.35))
            c = _split_panel_budget(rem, (14.0, 12.0, 10.0), min_pts=4)
            _append_log_u_panel(rows_hi, rows_lo, u0, u1, c[0], bmax_h, bmax_l)
            _append_log_u_panel(rows_hi, rows_lo, u1, u2, c[1], bmax_h, bmax_l)
            _append_lin_u_panel(rows_hi, rows_lo, u2, 1.0, c[2], bmax_h, bmax_l)
        else:
            c = _split_panel_budget(rem, (18.0, 18.0), min_pts=4)
            _append_log_u_panel(rows_hi, rows_lo, u0, u1, c[0], bmax_h, bmax_l)
            _append_lin_u_panel(rows_hi, rows_lo, u1, 1.0, c[1], bmax_h, bmax_l)
    else:
        # Wide-cube (W > min(L) / 2) and geometry-free regime: linear-in-u (s = u^2)
        # composite panels aligned with the nearest error-function turn-on scale ell / 6.
        # On [0, u0], the integrand is degree-6 polynomial up to O(erfc(6)), so a
        # four-node minimum suffices, freeing resolution for the transition panel [u0, u_mid].
        u0 = (ell / (6.0 * b_max)) if (ell is not None and ell / (6.0 * b_max) < 0.7) else None
        if u0 is not None and u0 > 1e-6 and n_in >= 16:
            n0 = max(4, min(n_in // 3, int(round(n_in * min(0.35, 1.7 * u0)))))
            rem = n_in - n0
            _append_lin_u_panel(rows_hi, rows_lo, 0.0, u0, n0, bmax_h, bmax_l)
            u_mid = min(0.5, max(u0 * 3.0, 0.3))
            if rem >= 24 and u_mid > u0 + 0.08 and 1.0 - u_mid > 0.2:
                n1 = (rem + 1) // 2
                _append_lin_u_panel(rows_hi, rows_lo, u0, u_mid, n1, bmax_h, bmax_l)
                _append_lin_u_panel(rows_hi, rows_lo, u_mid, 1.0, rem - n1, bmax_h, bmax_l)
            else:
                _append_lin_u_panel(rows_hi, rows_lo, u0, 1.0, rem, bmax_h, bmax_l)
        elif n_in >= 24:
            n1 = n_in // 2
            _append_lin_u_panel(rows_hi, rows_lo, 0.0, 0.25, n1, bmax_h, bmax_l)
            _append_lin_u_panel(rows_hi, rows_lo, 0.25, 1.0, n_in - n1, bmax_h, bmax_l)
        else:
            _append_lin_u_panel(rows_hi, rows_lo, 0.0, 1.0, n_in, bmax_h, bmax_l)

    _append_outer_s_panel(rows_hi, rows_lo, 1.0, 2.0, n_out, bmax_h, bmax_l)
    table_hi = np.ascontiguousarray(np.asarray(rows_hi, dtype=np.float64), dtype=np.float64)
    table_lo = np.ascontiguousarray(np.asarray(rows_lo, dtype=np.float64), dtype=np.float64)
    table_hi.flags.writeable = False
    table_lo.flags.writeable = False
    return table_hi, table_lo


def build_gauss_legendre_nodes_dd(
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int = 40,
    gl_outer_nodes: int = 12,
    *,
    cube_side_um: float | None = None,
    box_lengths_um: Sequence[float] | None = None,
    off_diagonal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build double-double composite/analytic Gauss-Legendre tables ``(nodes_hi, nodes_lo)``.

    Each returned array has contiguous FP64 shape ``[gl_inner_nodes + gl_outer_nodes, 3]``
    storing high and low words for all three columns ``(b, w_lag0, w_lag1)``.
    Uses an unsplit smooth analytic map (``sinh`` for ``20 <= n_in < 60``,
    ``cosh - 1`` for ``n_in >= 60``, scaled by ``ell = min(W, min(L) - W)``) across
    all ``off_diagonal=True`` (``SHARED``) geometries (including wide-cube and
    anisotropic boxes ``W > min(L) / 2``) as well as cube-in-box focal modes;
    preserves focal self-contact log-knee precision for ``off_diagonal=False`` at
    extreme ``b_max / W > 60`` when ``n_in < 60``; and keeps ``off_diagonal=False``
    wide-cube (``W > min(L) / 2``) and geometry-free linear-in-``u`` composite
    panels unchanged.
    """
    if not (_is_real_finite(diffusivity_um2_s) and float(diffusivity_um2_s) > 0.0):
        raise ValueError(f"diffusivity_um2_s must be > 0, got {diffusivity_um2_s!r}")
    if not (_is_real_finite(dt_s) and float(dt_s) > 0.0):
        raise ValueError(f"dt_s must be > 0, got {dt_s!r}")
    if not (_is_strict_int(gl_inner_nodes) and int(gl_inner_nodes) >= 8):
        raise ValueError(f"gl_inner_nodes must be >= 8, got {gl_inner_nodes!r}")
    if not (_is_strict_int(gl_outer_nodes) and int(gl_outer_nodes) >= 8):
        raise ValueError(f"gl_outer_nodes must be >= 8, got {gl_outer_nodes!r}")
    if not isinstance(off_diagonal, bool):
        raise ValueError(f"off_diagonal must be a bool, got {off_diagonal!r}")

    w_val: float | None = None
    if cube_side_um is not None:
        if not (_is_real_finite(cube_side_um) and float(cube_side_um) > 0.0):
            raise ValueError(f"cube_side_um must be finite > 0, got {cube_side_um!r}")
        w_val = float(cube_side_um)

    box_key: tuple[float, float, float] | None = None
    if box_lengths_um is not None:
        if len(box_lengths_um) != 3 or not all(
            _is_real_finite(v) and float(v) > 0.0 for v in box_lengths_um
        ):
            raise ValueError(
                f"box_lengths_um must contain 3 finite positive lengths, got {box_lengths_um!r}"
            )
        box_key = (float(box_lengths_um[0]), float(box_lengths_um[1]), float(box_lengths_um[2]))
        l_min = min(box_key)
        if w_val is not None and l_min <= w_val:
            raise ValueError(
                f"box_lengths_um minimum ({l_min}) must exceed cube_side_um ({w_val})"
            )

    table_hi, table_lo = _build_gauss_legendre_nodes_dd_cached(
        float(diffusivity_um2_s),
        float(dt_s),
        int(gl_inner_nodes),
        int(gl_outer_nodes),
        w_val,
        box_key,
        off_diagonal,
    )
    return table_hi.copy(), table_lo.copy()


def build_gauss_legendre_nodes(
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int = 40,
    gl_outer_nodes: int = 12,
    *,
    cube_side_um: float | None = None,
    box_lengths_um: Sequence[float] | None = None,
    off_diagonal: bool = True,
) -> np.ndarray:
    """Build composite/analytic Gauss-Legendre table ``[n_nodes, 3] = (b, w_lag0, w_lag1)``.

    Returns the high-word FP64 table (see ``build_gauss_legendre_nodes_dd`` for
    both high and low words). Preserves the exact ``[gl_inner_nodes + gl_outer_nodes, 3]``
    GPU buffer ABI.
    """
    table_hi, _ = build_gauss_legendre_nodes_dd(
        diffusivity_um2_s,
        dt_s,
        gl_inner_nodes,
        gl_outer_nodes,
        cube_side_um=cube_side_um,
        box_lengths_um=box_lengths_um,
        off_diagonal=off_diagonal,
    )
    return table_hi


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


def _dd_exp_neg_scalar(z0: float, z1: float) -> tuple[float, float]:
    """Pure-arithmetic ~100-bit ``exp(-(z0 + z1))`` matching CUDA ``dd_exp_neg`` to 0 ULP."""
    if z0 == 0.0 and z1 == 0.0:
        return 1.0, 0.0
    if z0 > 700.0:
        return 0.0, 0.0
    k = int(math.floor(z0 * _INV_LN2 + 0.5))
    fma = _MATH_FMA
    if fma is None:
        kl0, kl1 = _dd_mul_dd(float(k), 0.0, _LN2_HI, _LN2_LO)
        r0, r1 = _dd_add_dd(kl0, kl1, -z0, -z1)
        r0 *= 0.25
        r1 *= 0.25
        s0, s1 = 1.0, 0.0
        for m in range(15, 0, -1):
            t0, t1 = _dd_div_dd(r0, r1, float(m), 0.0)
            p0, p1 = _dd_mul_dd(s0, s1, t0, t1)
            s0, s1 = _dd_add_dd(1.0, 0.0, p0, p1)
        s0, s1 = _dd_mul_dd(s0, s1, s0, s1)
        s0, s1 = _dd_mul_dd(s0, s1, s0, s1)
        return _ldexp_safe(s0, -k), _ldexp_safe(s1, -k)
    kf = float(k)
    pm = kf * _LN2_HI
    cm = fma(kf, _LN2_HI, -pm) + kf * _LN2_LO
    kl0 = pm + cm
    bb = kl0 - pm
    kl1 = (pm - (kl0 - bb)) + (cm - bb)
    nz0, nz1 = -z0, -z1
    s = kl0 + nz0
    bb = s - kl0
    e = (kl0 - (s - bb)) + (nz0 - bb)
    t = kl1 + nz1
    bb = t - kl1
    f = (kl1 - (t - bb)) + (nz1 - bb)
    et = e + t
    s2 = s + et
    bb = s2 - s
    e2 = (s - (s2 - bb)) + (et - bb)
    ef = e2 + f
    r0 = s2 + ef
    bb = r0 - s2
    r1 = (s2 - (r0 - bb)) + (ef - bb)
    r0 *= 0.25
    r1 *= 0.25
    s0, s1 = 1.0, 0.0
    for m in range(15, 0, -1):
        dm = float(m)
        q0 = r0 / dm
        p0 = q0 * dm
        p1 = fma(q0, dm, -p0)
        np0, np1 = -p0, -p1
        sa = r0 + np0
        bb = sa - r0
        ea = (r0 - (sa - bb)) + (np0 - bb)
        ta = r1 + np1
        bb = ta - r1
        fa = (r1 - (ta - bb)) + (np1 - bb)
        et = ea + ta
        s2 = sa + et
        bb = s2 - sa
        e2 = (sa - (s2 - bb)) + (et - bb)
        ef = e2 + fa
        rr0 = s2 + ef
        bb = rr0 - s2
        rr1 = (s2 - (rr0 - bb)) + (ef - bb)
        q1 = (rr0 + rr1) / dm
        t0 = q0 + q1
        bb = t0 - q0
        t1 = (q0 - (t0 - bb)) + (q1 - bb)
        pm = s0 * t0
        cm = fma(s0, t0, -pm) + (s0 * t1 + s1 * t0)
        p0 = pm + cm
        bb = p0 - pm
        p1 = (pm - (p0 - bb)) + (cm - bb)
        sa = 1.0 + p0
        bb = sa - 1.0
        ea = (1.0 - (sa - bb)) + (p0 - bb)
        et = ea + p1
        s0 = sa + et
        bb = s0 - sa
        s1 = (sa - (s0 - bb)) + (et - bb)
    for _ in range(2):
        pm = s0 * s0
        cm = fma(s0, s0, -pm) + (s0 * s1 + s1 * s0)
        s0 = pm + cm
        bb = s0 - pm
        s1 = (pm - (s0 - bb)) + (cm - bb)
    return _ldexp_safe(s0, -k), _ldexp_safe(s1, -k)


def _two_prod_normal_vec(a: np.ndarray, b: Any) -> tuple[np.ndarray, np.ndarray]:
    """Fast unscaled Dekker two-product for normal arrays strictly in ``[2^-900, 2^900]``.

    Bitwise 0-ULP identical to ``_two_prod`` and CUDA ``two_prod`` on bounded
    arguments (used inside ``_dd_exp_neg_vec`` and ``_antiderivative_1d_dd_vec``
    where ``u in [0, 9]`` and all intermediates are bounded far from overflow/underflow).
    """
    p = a * b
    ca = _DD_SPLIT * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    if isinstance(b, float):
        cb = _DD_SPLIT * b
        b_hi = cb - (cb - b)
        b_lo = b - b_hi
    else:
        cb = _DD_SPLIT * b
        b_hi = cb - (cb - b)
        b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def _dd_mul_dd_normal_vec(
    a_hi: np.ndarray, a_lo: np.ndarray, b_hi: Any, b_lo: Any
) -> tuple[np.ndarray, np.ndarray]:
    p, e = _two_prod_normal_vec(a_hi, b_hi)
    c = e + (a_hi * b_lo + a_lo * b_hi)
    s = p + c
    bb = s - p
    return s, (p - (s - bb)) + (c - bb)


def _dd_div_d_normal_vec(
    a_hi: np.ndarray, a_lo: np.ndarray, b_hi: float
) -> tuple[np.ndarray, np.ndarray]:
    q0 = a_hi / b_hi
    p0 = q0 * b_hi
    ca = _DD_SPLIT * q0
    q_hi = ca - (ca - q0)
    q_lo = q0 - q_hi
    cb = _DD_SPLIT * b_hi
    b_s_hi = cb - (cb - b_hi)
    b_s_lo = b_hi - b_s_hi
    if b_s_lo == 0.0:
        p1 = (q_hi * b_s_hi - p0) + q_lo * b_s_hi
    else:
        p1 = ((q_hi * b_s_hi - p0) + q_hi * b_s_lo + q_lo * b_s_hi) + q_lo * b_s_lo
    np0 = -p0
    np1 = -p1
    s = a_hi + np0
    bb = s - a_hi
    e = (a_hi - (s - bb)) + (np0 - bb)
    t = a_lo + np1
    bb = t - a_lo
    f = (a_lo - (t - bb)) + (np1 - bb)
    et = e + t
    s2 = s + et
    bb = s2 - s
    e2 = (s - (s2 - bb)) + (et - bb)
    r0 = s2 + (e2 + f)
    q1 = r0 / b_hi
    r_hi = q0 + q1
    bb = r_hi - q0
    return r_hi, (q0 - (r_hi - bb)) + (q1 - bb)


def _dd_add_d_dd_vec(
    a_hi: float, b_hi: np.ndarray, b_lo: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``_dd_add_dd(a_hi, 0.0, b_hi, b_lo)`` saving two ``_two_sum`` dispatches."""
    s = a_hi + b_hi
    bb = s - a_hi
    e = (a_hi - (s - bb)) + (b_hi - bb)
    eb = e + b_lo
    r0 = s + eb
    bb = r0 - s
    return r0, (s - (r0 - bb)) + (eb - bb)


def _dd_div_dd_normal_vec(
    a_hi: Any, a_lo: Any, b_hi: np.ndarray, b_lo: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    q0 = a_hi / b_hi
    p0, e0 = _two_prod_normal_vec(q0, b_hi)
    c0 = e0 + q0 * b_lo
    ps = p0 + c0
    bb = ps - p0
    p1 = (p0 - (ps - bb)) + (c0 - bb)
    np0 = -ps
    np1 = -p1
    if isinstance(a_lo, float) and a_lo == 0.0 and isinstance(a_hi, float):
        s = a_hi + np0
        bb = s - a_hi
        e = (a_hi - (s - bb)) + (np0 - bb)
        r0 = s + (e + np1)
    else:
        s = a_hi + np0
        bb = s - a_hi
        e = (a_hi - (s - bb)) + (np0 - bb)
        t = a_lo + np1
        bb = t - a_lo
        f = (a_lo - (t - bb)) + (np1 - bb)
        et = e + t
        s2 = s + et
        bb = s2 - s
        e2 = (s - (s2 - bb)) + (et - bb)
        r0 = s2 + (e2 + f)
    q1 = r0 / b_hi
    r_hi = q0 + q1
    bb = r_hi - q0
    return r_hi, (q0 - (r_hi - bb)) + (q1 - bb)


def _dd_exp_neg_vec(z0: np.ndarray, z1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-arithmetic ``exp(-(z0 + z1))`` bit-identical to ``_dd_exp_neg_scalar``."""
    k = np.floor(z0 * _INV_LN2 + 0.5).astype(np.int64)
    kf = k.astype(np.float64)
    p0, e0 = _two_prod_normal_vec(kf, _LN2_HI)
    kl0, kl1 = _two_sum(p0, e0 + kf * _LN2_LO)
    r0, r1 = _dd_add_dd(kl0, kl1, -z0, -z1)
    r0 = r0 * 0.25
    r1 = r1 * 0.25
    s0 = np.ones_like(z0, dtype=np.float64)
    s1 = np.zeros_like(z0, dtype=np.float64)
    for m in range(15, 0, -1):
        t0, t1 = _dd_div_d_normal_vec(r0, r1, float(m))
        p0, p1 = _dd_mul_dd_normal_vec(s0, s1, t0, t1)
        s0, s1 = _dd_add_d_dd_vec(1.0, p0, p1)
    s0, s1 = _dd_mul_dd_normal_vec(s0, s1, s0, s1)
    s0, s1 = _dd_mul_dd_normal_vec(s0, s1, s0, s1)
    out0 = np.ldexp(s0, -k)
    out1 = np.ldexp(s1, -k)
    zero_z = (z0 == 0.0) & (z1 == 0.0)
    big_z = z0 > 700.0
    if np.any(zero_z):
        out0 = np.where(zero_z, 1.0, out0)
        out1 = np.where(zero_z, 0.0, out1)
    if np.any(big_z):
        out0 = np.where(big_z, 0.0, out0)
        out1 = np.where(big_z, 0.0, out1)
    return out0, out1


def _antiderivative_1d_dd_scalar(x: float, b: float, b_lo: float = 0.0) -> tuple[float, float]:
    """Pure-arithmetic double-double ``A(x, b) = (b/2)*(exp(-u^2)/sqrt(pi) - u*erfc(u))``.

    Uses zero host/device transcendental calls (pure IEEE-754 arithmetic + ``ldexp``)
    for guaranteed 0-ULP CPU/GPU parity and ~85-100 bit accuracy across ``u in [0, 9]``.
    """
    if not (math.isfinite(x) and math.isfinite(b) and math.isfinite(b_lo)):
        return math.nan, 0.0
    if b <= 0.0:
        return 0.0, 0.0
    ax = abs(x)
    if ax > _TAIL_SIGMA_CUTOFF * b:
        return 0.0, 0.0
    hb0 = 0.5 * b
    hb1 = 0.5 * b_lo
    if ax == 0.0:
        return _dd_mul_dd(hb0, hb1, _INV_SQRT_PI_HI, _INV_SQRT_PI_LO)
    u0, u1 = _dd_div_dd(ax, 0.0, b, b_lo)
    u2_0, u2_1 = _dd_mul_dd(u0, u1, u0, u1)
    e0, e1 = _dd_exp_neg_scalar(u2_0, u2_1)
    ep0, ep1 = _dd_mul_dd(e0, e1, _INV_SQRT_PI_HI, _INV_SQRT_PI_LO)
    fma = _MATH_FMA
    if u0 <= 2.4:
        t_depth = 22 if u0 <= 0.5 else (30 if u0 <= 1.0 else (40 if u0 <= 1.6 else 52))
        two_u2_0 = 2.0 * u2_0
        two_u2_1 = 2.0 * u2_1
        s0, s1 = 1.0, 0.0
        if fma is not None:
            for k in range(t_depth, 0, -1):
                dk = float(2 * k - 1)
                q0 = two_u2_0 / dk
                p0 = q0 * dk
                p1 = fma(q0, dk, -p0)
                np0, np1 = -p0, -p1
                sa = two_u2_0 + np0
                bb = sa - two_u2_0
                ea = (two_u2_0 - (sa - bb)) + (np0 - bb)
                ta = two_u2_1 + np1
                bb = ta - two_u2_1
                fa = (two_u2_1 - (ta - bb)) + (np1 - bb)
                et = ea + ta
                s2 = sa + et
                bb = s2 - sa
                e2 = (sa - (s2 - bb)) + (et - bb)
                ef = e2 + fa
                rr0 = s2 + ef
                bb = rr0 - s2
                rr1 = (s2 - (rr0 - bb)) + (ef - bb)
                q1 = (rr0 + rr1) / dk
                t0 = q0 + q1
                bb = t0 - q0
                t1 = (q0 - (t0 - bb)) + (q1 - bb)
                pm = s0 * t0
                cm = fma(s0, t0, -pm) + (s0 * t1 + s1 * t0)
                p0 = pm + cm
                bb = p0 - pm
                p1 = (pm - (p0 - bb)) + (cm - bb)
                sa = 1.0 + p0
                bb = sa - 1.0
                ea = (1.0 - (sa - bb)) + (p0 - bb)
                et = ea + p1
                s0 = sa + et
                bb = s0 - sa
                s1 = (sa - (s0 - bb)) + (et - bb)
        else:
            for k in range(t_depth, 0, -1):
                t0, t1 = _dd_div_dd(two_u2_0, two_u2_1, float(2 * k - 1), 0.0)
                p0, p1 = _dd_mul_dd(s0, s1, t0, t1)
                s0, s1 = _dd_add_dd(1.0, 0.0, p0, p1)
        m0, m1 = _dd_mul_dd(ep0, ep1, s0, s1)
        g0, g1 = _dd_add_dd(m0, m1, -u0, -u1)
    else:
        cf_depth = (
            26
            if u0 > 6.5
            else (34 if u0 > 5.0 else (44 if u0 > 4.0 else (56 if u0 > 3.2 else 76)))
        )
        c0, c1 = 0.0, 0.0
        if fma is not None:
            for m in range(cf_depth, 0, -1):
                sa = u0 + c0
                bb = sa - u0
                ea = (u0 - (sa - bb)) + (c0 - bb)
                ta = u1 + c1
                bb = ta - u1
                fa = (u1 - (ta - bb)) + (c1 - bb)
                et = ea + ta
                s2 = sa + et
                bb = s2 - sa
                e2 = (sa - (s2 - bb)) + (et - bb)
                ef = e2 + fa
                d0 = s2 + ef
                bb = d0 - s2
                d1 = (s2 - (d0 - bb)) + (ef - bb)
                num = 0.5 * float(m)
                q0 = num / d0
                pm = q0 * d0
                cm = fma(q0, d0, -pm) + q0 * d1
                p0 = pm + cm
                bb = p0 - pm
                p1 = (pm - (p0 - bb)) + (cm - bb)
                np0, np1 = -p0, -p1
                sa = num + np0
                bb = sa - num
                ea = (num - (sa - bb)) + (np0 - bb)
                et = ea + np1
                rr0 = sa + et
                bb = rr0 - sa
                rr1 = (sa - (rr0 - bb)) + (et - bb)
                q1 = (rr0 + rr1) / d0
                c0 = q0 + q1
                bb = c0 - q0
                c1 = (q0 - (c0 - bb)) + (q1 - bb)
        else:
            for m in range(cf_depth, 0, -1):
                d0, d1 = _dd_add_dd(u0, u1, c0, c1)
                c0, c1 = _dd_div_dd(0.5 * float(m), 0.0, d0, d1)
        den0, den1 = _dd_add_dd(u0, u1, c0, c1)
        f0, f1 = _dd_div_dd(c0, c1, den0, den1)
        g0, g1 = _dd_mul_dd(ep0, ep1, f0, f1)
    return _dd_mul_dd(hb0, hb1, g0, g1)


def _antiderivative_1d_dd_vec(
    x: np.ndarray, b: np.ndarray, b_lo: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-arithmetic double-double ``A(x, b)`` bit-identical to scalar."""
    b_arr = np.asarray(b, dtype=np.float64)
    b_lo_arr = (
        np.zeros_like(b_arr, dtype=np.float64)
        if b_lo is None
        else np.asarray(b_lo, dtype=np.float64)
    )
    x_bc, b_bc, b_lo_bc = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), b_arr, b_lo_arr
    )
    finite_in = np.isfinite(x_bc) & np.isfinite(b_bc) & np.isfinite(b_lo_bc)
    ax = np.abs(x_bc)
    out0 = np.where(finite_in, 0.0, np.nan)
    out1 = np.zeros_like(ax, dtype=np.float64)
    active = finite_in & (b_bc > 0.0) & (ax <= _TAIL_SIGMA_CUTOFF * b_bc)
    if not np.any(active):
        return out0, out1

    z_mask = active & (ax == 0.0)
    if np.any(z_mask):
        z0, z1 = _dd_mul_dd(
            0.5 * b_bc[z_mask], 0.5 * b_lo_bc[z_mask], _INV_SQRT_PI_HI, _INV_SQRT_PI_LO
        )
        out0[z_mask] = z0
        out1[z_mask] = z1

    nz_mask = active & (ax > 0.0)
    n_nz = int(np.count_nonzero(nz_mask))
    if n_nz == 0:
        return out0, out1

    ax_m = ax[nz_mask]
    b_m = b_bc[nz_mask]
    b_lo_m = b_lo_bc[nz_mask]
    if _MATH_FMA is not None and n_nz <= 160:
        # Below ~160 active elements, the inlined math.fma scalar kernel avoids
        # ~6,300 NumPy small-array ufunc dispatches (2-20x faster, 0-ULP identical).
        r0_l = [0.0] * n_nz
        r1_l = [0.0] * n_nz
        ax_list = ax_m.tolist()
        b_list = b_m.tolist()
        b_lo_list = b_lo_m.tolist()
        for i in range(n_nz):
            h_i, l_i = _antiderivative_1d_dd_scalar(ax_list[i], b_list[i], b_lo_list[i])
            r0_l[i] = h_i
            r1_l[i] = l_i
        out0[nz_mask] = r0_l
        out1[nz_mask] = r1_l
        return out0, out1
    u0, u1 = _dd_div_dd(ax_m, 0.0, b_m, b_lo_m)
    u2_0, u2_1 = _dd_mul_dd(u0, u1, u0, u1)
    e0, e1 = _dd_exp_neg_vec(u2_0, u2_1)
    ep0, ep1 = _dd_mul_dd(e0, e1, _INV_SQRT_PI_HI, _INV_SQRT_PI_LO)

    g0 = np.empty_like(u0, dtype=np.float64)
    g1 = np.empty_like(u0, dtype=np.float64)
    low = u0 <= 2.4
    if np.any(low):
        ul0 = u0[low]
        ul1 = u1[low]
        tu2_0 = 2.0 * u2_0[low]
        tu2_1 = 2.0 * u2_1[low]
        s0 = np.ones_like(tu2_0, dtype=np.float64)
        s1 = np.zeros_like(tu2_0, dtype=np.float64)
        max_u = float(np.max(ul0))
        # Nested-stage countdown executes the exact same per-lane Horner sequence
        # (t_depth down to 1) in <= 52 iterations instead of 22+30+40+52 = 144.
        for threshold, k_hi, k_lo in (
            (1.6, 52, 41),
            (1.0, 40, 31),
            (0.5, 30, 23),
        ):
            if max_u > threshold:
                act = ul0 > threshold
                if bool(np.all(act)):
                    for k in range(k_hi, k_lo - 1, -1):
                        t0, t1 = _dd_div_d_normal_vec(tu2_0, tu2_1, float(2 * k - 1))
                        p0, p1 = _dd_mul_dd_normal_vec(s0, s1, t0, t1)
                        s0, s1 = _dd_add_d_dd_vec(1.0, p0, p1)
                else:
                    a_tu0 = tu2_0[act]
                    a_tu1 = tu2_1[act]
                    a_s0 = s0[act]
                    a_s1 = s1[act]
                    for k in range(k_hi, k_lo - 1, -1):
                        t0, t1 = _dd_div_d_normal_vec(a_tu0, a_tu1, float(2 * k - 1))
                        p0, p1 = _dd_mul_dd_normal_vec(a_s0, a_s1, t0, t1)
                        a_s0, a_s1 = _dd_add_d_dd_vec(1.0, p0, p1)
                    s0[act] = a_s0
                    s1[act] = a_s1
        for k in range(22, 0, -1):
            t0, t1 = _dd_div_d_normal_vec(tu2_0, tu2_1, float(2 * k - 1))
            p0, p1 = _dd_mul_dd_normal_vec(s0, s1, t0, t1)
            s0, s1 = _dd_add_d_dd_vec(1.0, p0, p1)
        m0, m1 = _dd_mul_dd_normal_vec(ep0[low], ep1[low], s0, s1)
        gl0, gl1 = _dd_add_dd(m0, m1, -ul0, -ul1)
        g0[low] = gl0
        g1[low] = gl1

    high = ~low
    if np.any(high):
        uh0 = u0[high]
        uh1 = u1[high]
        c0 = np.zeros_like(uh0, dtype=np.float64)
        c1 = np.zeros_like(uh0, dtype=np.float64)
        min_u = float(np.min(uh0))
        # Nested-stage countdown executes the exact same per-lane CF sequence
        # (cf_depth down to 1) in <= 76 iterations instead of 26+34+44+56+76 = 236.
        for threshold, m_hi, m_lo in (
            (3.2, 76, 57),
            (4.0, 56, 45),
            (5.0, 44, 35),
            (6.5, 34, 27),
        ):
            if min_u <= threshold:
                act = uh0 <= threshold
                if bool(np.all(act)):
                    for m in range(m_hi, m_lo - 1, -1):
                        d0, d1 = _dd_add_dd(uh0, uh1, c0, c1)
                        c0, c1 = _dd_div_dd_normal_vec(0.5 * float(m), 0.0, d0, d1)
                else:
                    a_u0 = uh0[act]
                    a_u1 = uh1[act]
                    a_c0 = c0[act]
                    a_c1 = c1[act]
                    for m in range(m_hi, m_lo - 1, -1):
                        d0, d1 = _dd_add_dd(a_u0, a_u1, a_c0, a_c1)
                        a_c0, a_c1 = _dd_div_dd_normal_vec(0.5 * float(m), 0.0, d0, d1)
                    c0[act] = a_c0
                    c1[act] = a_c1
        for m in range(26, 0, -1):
            d0, d1 = _dd_add_dd(uh0, uh1, c0, c1)
            c0, c1 = _dd_div_dd_normal_vec(0.5 * float(m), 0.0, d0, d1)
        den0, den1 = _dd_add_dd(uh0, uh1, c0, c1)
        f0, f1 = _dd_div_dd_normal_vec(c0, c1, den0, den1)
        gh0, gh1 = _dd_mul_dd_normal_vec(ep0[high], ep1[high], f0, f1)
        g0[high] = gh0
        g1[high] = gh1

    r0, r1 = _dd_mul_dd(0.5 * b_m, 0.5 * b_lo_m, g0, g1)
    out0[nz_mask] = r0
    out1[nz_mask] = r1
    return out0, out1


def _antiderivative_1d_fp64_vec(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast hardware-FP64 vectorized ``A(x, b)`` using ``exp``/``erfc``/``erfcx``."""
    from scipy import special as _sp

    x_bc, b_bc = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )
    finite_in = np.isfinite(x_bc) & np.isfinite(b_bc)
    ax = np.abs(x_bc)
    out = np.where(finite_in, 0.0, np.nan)
    active = finite_in & (b_bc > 0.0) & (ax <= _TAIL_SIGMA_CUTOFF * b_bc)
    if not np.any(active):
        return out
    z_mask = active & (ax == 0.0)
    if np.any(z_mask):
        out[z_mask] = 0.5 * b_bc[z_mask] * _INV_SQRT_PI_HI
    nz_mask = active & (ax > 0.0)
    if not np.any(nz_mask):
        return out
    b_m = b_bc[nz_mask]
    u = ax[nz_mask] / b_m
    exp_u2 = np.exp(-(u * u))
    g = np.empty_like(u, dtype=np.float64)
    low = u <= 4.0
    if np.any(low):
        ul = u[low]
        g[low] = exp_u2[low] * _INV_SQRT_PI_HI - ul * _sp.erfc(ul)
    high = ~low
    if np.any(high):
        uh = u[high]
        g[high] = exp_u2[high] * (_INV_SQRT_PI_HI - uh * _sp.erfcx(uh))
    out[nz_mask] = np.where(~np.isfinite(g), np.nan, np.where(g > 0.0, 0.5 * b_m * g, 0.0))
    return out


def _kernel_1d_fp64_vec(
    d: np.ndarray, b: np.ndarray, width: float, period: float
) -> np.ndarray:
    """Fast hardware-FP64 vectorized 1D periodic cube heat kernel."""
    w = float(width)
    p = float(period)
    b_arr = np.asarray(b, dtype=np.float64)
    lim = w + _TAIL_SIGMA_CUTOFF * b_arr
    d_bc, b_bc = np.broadcast_arrays(np.asarray(d, dtype=np.float64), b_arr)
    finite_in = np.isfinite(d_bc) & np.isfinite(b_bc) & np.isfinite(lim)
    active = finite_in & (d_bc <= lim)
    out = np.where(finite_in, 0.0, np.nan)
    if not np.any(active):
        return out
    da = d_bc[active]
    ba = b_bc[active]
    la = np.broadcast_to(lim, d_bc.shape)[active]
    b_max = float(np.max(ba))
    max_j = int(math.floor((w + _TAIL_SIGMA_CUTOFF * b_max + 0.5 * p) / p))
    shifts: list[tuple[np.ndarray | None, np.ndarray, np.ndarray]] = [(None, da, ba)]
    for j in range(1, max_j + 1):
        xp = da + float(j) * p
        mp = xp <= la
        if np.any(mp):
            shifts.append((mp, xp[mp], ba[mp]))
    for j in range(1, max_j + 1):
        xn = float(j) * p - da
        mn = xn <= la
        if np.any(mn):
            shifts.append((mn, xn[mn], ba[mn]))
    x_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    sizes: list[int] = []
    for _, xv, bv in shifts:
        sizes.append(int(xv.size))
        x_chunks.extend((xv + w, xv, xv - w))
        b_chunks.extend((bv, bv, bv))
    all_a = _antiderivative_1d_fp64_vec(np.concatenate(x_chunks), np.concatenate(b_chunks))
    val = np.zeros_like(da, dtype=np.float64)
    off = 0
    for (mask, xv, _), sz in zip(shifts, sizes, strict=True):
        ap = all_a[off : off + sz]
        off += sz
        a0 = all_a[off : off + sz]
        off += sz
        am = all_a[off : off + sz]
        off += sz
        lin = np.where(xv < w, w - xv, 0.0)
        term = lin + ap - 2.0 * a0 + am
        if mask is None:
            val = term
        else:
            val[mask] += term
    out[active] = val / (w * w)
    return out


def antiderivative_1d(x: float, b: float) -> float:
    """Scalar tail-regularized second antiderivative of the 1D Gaussian heat kernel."""
    hi, _ = _antiderivative_1d_dd_scalar(float(x), float(b))
    return hi


def _kernel_1d_dd_scalar(
    d_val: float, b_val: float, w: float, p: float, b_lo: float = 0.0
) -> tuple[float, float]:
    """Double-double 1D periodic cube heat kernel matching ``cells_pcc_math::kernel_1d_dd``."""
    if not (
        math.isfinite(d_val)
        and math.isfinite(b_val)
        and math.isfinite(b_lo)
        and math.isfinite(w)
        and math.isfinite(p)
        and w > 0.0
        and p > 0.0
    ):
        return math.nan, 0.0
    lim = w + _TAIL_SIGMA_CUTOFF * b_val
    if not math.isfinite(lim):
        return math.nan, 0.0
    if d_val > lim:
        return 0.0, 0.0

    def _img_dd(x: float) -> tuple[float, float]:
        if x == 0.0:
            ap0, ap1 = _antiderivative_1d_dd_scalar(w, b_val, b_lo)
            a00, a01 = _antiderivative_1d_dd_scalar(0.0, b_val, b_lo)
            s0, s1 = _dd_add_dd(w, 0.0, ap0, ap1)
            s0, s1 = _dd_add_dd(s0, s1, -2.0 * a00, -2.0 * a01)
            return _dd_add_dd(s0, s1, ap0, ap1)
        lin0, lin1 = _two_sum(w, -x) if x < w else (0.0, 0.0)
        ap0, ap1 = _antiderivative_1d_dd_scalar(x + w, b_val, b_lo)
        a00, a01 = _antiderivative_1d_dd_scalar(x, b_val, b_lo)
        am0, am1 = _antiderivative_1d_dd_scalar(x - w, b_val, b_lo)
        s0, s1 = _dd_add_dd(lin0, lin1, ap0, ap1)
        s0, s1 = _dd_add_dd(s0, s1, -2.0 * a00, -2.0 * a01)
        return _dd_add_dd(s0, s1, am0, am1)

    v0, v1 = _img_dd(d_val)
    if d_val == 0.0:
        img_terms: list[tuple[float, float]] = []
        j = 1
        while True:
            x = float(j) * p
            if not (x <= lim):
                break
            t0, t1 = _img_dd(x)
            img_terms.append((t0, t1))
            v0, v1 = _dd_add_dd(v0, v1, t0, t1)
            j += 1
        for t0, t1 in img_terms:
            v0, v1 = _dd_add_dd(v0, v1, t0, t1)
    else:
        j = 1
        while True:
            x = d_val + float(j) * p
            if not (x <= lim):
                break
            t0, t1 = _img_dd(x)
            v0, v1 = _dd_add_dd(v0, v1, t0, t1)
            j += 1
        j = 1
        while True:
            x = float(j) * p - d_val
            if not (x <= lim):
                break
            t0, t1 = _img_dd(x)
            v0, v1 = _dd_add_dd(v0, v1, t0, t1)
            j += 1
    w2_0, w2_1 = _two_prod_scalar(w, w)
    return _dd_div_dd(v0, v1, w2_0, w2_1)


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
    d_val = abs(math.remainder(float(d), float(period)))
    hi, _ = _kernel_1d_dd_scalar(d_val, float(b), float(width), float(period))
    return hi


def _kernel_1d_dd_vec(
    d: np.ndarray,
    b: np.ndarray,
    width: float,
    period: float,
    b_lo: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized double-double 1D periodic cube heat kernel bit-identical to CUDA."""
    w = float(width)
    p = float(period)
    b_arr = np.asarray(b, dtype=np.float64)
    b_lo_arr = (
        np.zeros_like(b_arr, dtype=np.float64)
        if b_lo is None
        else np.asarray(b_lo, dtype=np.float64)
    )
    lim = w + _TAIL_SIGMA_CUTOFF * b_arr
    d_bc, b_bc, b_lo_bc = np.broadcast_arrays(
        np.asarray(d, dtype=np.float64), b_arr, b_lo_arr
    )
    finite_in = np.isfinite(d_bc) & np.isfinite(b_bc) & np.isfinite(b_lo_bc) & np.isfinite(lim)
    active = finite_in & (d_bc <= lim)
    out0 = np.where(finite_in, 0.0, np.nan)
    out1 = np.zeros_like(d_bc, dtype=np.float64)
    if not np.any(active):
        return out0, out1

    da = d_bc[active]
    ba = b_bc[active]
    bla = b_lo_bc[active]
    la = np.broadcast_to(lim, d_bc.shape)[active]

    # Collect all image evaluations (j=0, j>=1 positive, j>=1 negative) in exact
    # CUDA summation order and dispatch a SINGLE batched _antiderivative_1d_dd_vec
    # call per axis for 10-20x Python speedup with 0-ULP bitwise identity.
    b_max = float(np.max(ba))
    max_j = int(math.floor((w + _TAIL_SIGMA_CUTOFF * b_max + 0.5 * p) / p))
    shifts: list[tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]] = [
        (None, da, ba, bla)
    ]
    for j in range(1, max_j + 1):
        xp = da + float(j) * p
        mp = xp <= la
        if np.any(mp):
            shifts.append((mp, xp[mp], ba[mp], bla[mp]))
    for j in range(1, max_j + 1):
        xn = float(j) * p - da
        mn = xn <= la
        if np.any(mn):
            shifts.append((mn, xn[mn], ba[mn], bla[mn]))

    x_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    b_lo_chunks: list[np.ndarray] = []
    sizes: list[int] = []
    for _, xv, bv, blv in shifts:
        sz = int(xv.size)
        sizes.append(sz)
        x_chunks.append(xv + w)
        x_chunks.append(xv)
        x_chunks.append(xv - w)
        b_chunks.append(bv)
        b_chunks.append(bv)
        b_chunks.append(bv)
        b_lo_chunks.append(blv)
        b_lo_chunks.append(blv)
        b_lo_chunks.append(blv)

    all_a0, all_a1 = _antiderivative_1d_dd_vec(
        np.concatenate(x_chunks), np.concatenate(b_chunks), np.concatenate(b_lo_chunks)
    )

    v0 = np.zeros_like(da, dtype=np.float64)
    v1 = np.zeros_like(da, dtype=np.float64)
    off = 0
    for (mask, xv, _, _), sz in zip(shifts, sizes, strict=True):
        ap0, ap1 = all_a0[off : off + sz], all_a1[off : off + sz]
        off += sz
        a00, a01 = all_a0[off : off + sz], all_a1[off : off + sz]
        off += sz
        am0, am1 = all_a0[off : off + sz], all_a1[off : off + sz]
        off += sz
        l0, l1 = _two_sum(w, -xv)
        lin0 = np.where(xv < w, l0, 0.0)
        lin1 = np.where(xv < w, l1, 0.0)
        s0, s1 = _dd_add_dd(lin0, lin1, ap0, ap1)
        s0, s1 = _dd_add_dd(s0, s1, -2.0 * a00, -2.0 * a01)
        t0, t1 = _dd_add_dd(s0, s1, am0, am1)
        if mask is None:
            v0, v1 = t0, t1
        else:
            nv0, nv1 = _dd_add_dd(v0[mask], v1[mask], t0, t1)
            v0[mask] = nv0
            v1[mask] = nv1

    w2_0, w2_1 = _two_prod_scalar(w, w)
    r0, r1 = _dd_div_dd(v0, v1, w2_0, w2_1)
    out0[active] = r0
    out1[active] = r1
    return out0, out1


def _periodic_shortest_dist_vec(delta: np.ndarray, period: float) -> np.ndarray:
    """Exact shortest periodic separation in ``[0, period / 2]`` matching ``fabs(remainder)``."""
    arr = np.asarray(delta, dtype=np.float64)
    p = float(period)
    out = np.empty(arr.shape, dtype=np.float64)
    out_f = out.ravel()
    for idx, v in enumerate(arr.ravel()):
        out_f[idx] = abs(math.remainder(float(v), p))
    return out


@functools.lru_cache(maxsize=64)
def _cached_short_lag_geometry(
    box_lengths_um: tuple[float, float, float],
    cube_side_um: float,
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int,
    gl_outer_nodes: int,
    off_diagonal: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Bounded immutable cache of GL tables and zero-displacement (d=0) DD short-lag kernels.

    All returned arrays are read-only and ``(self_k0_hi/lo, self_k1_hi/lo)`` are
    accumulated in the exact node-summation order of ``_eval_short_range_dd``.
    """
    tbl, tbl_lo = _build_gauss_legendre_nodes_dd_cached(
        diffusivity_um2_s,
        dt_s,
        gl_inner_nodes,
        gl_outer_nodes,
        cube_side_um,
        box_lengths_um,
        off_diagonal,
    )
    lx, ly, lz = box_lengths_um
    w = cube_side_um
    b_col = tbl[:, 0]
    w0_col = tbl[:, 1]
    w1_col = tbl[:, 2]
    b_lo_col = tbl_lo[:, 0]
    w0_lo_col = tbl_lo[:, 1]
    w1_lo_col = tbl_lo[:, 2]

    zero_d = np.array([0.0], dtype=np.float64)
    kx0, kx1 = _kernel_1d_dd_vec(zero_d, b_col, w, lx, b_lo_col)
    if ly == lx:
        ky0, ky1 = kx0, kx1
    else:
        ky0, ky1 = _kernel_1d_dd_vec(zero_d, b_col, w, ly, b_lo_col)
    if lz == lx:
        kz0, kz1 = kx0, kx1
    elif lz == ly:
        kz0, kz1 = ky0, ky1
    else:
        kz0, kz1 = _kernel_1d_dd_vec(zero_d, b_col, w, lz, b_lo_col)

    for arr in (kx0, kx1, ky0, ky1, kz0, kz1):
        arr.flags.writeable = False

    kxy0, kxy1 = _dd_mul_dd(kx0, kx1, ky0, ky1)
    k3_0, k3_1 = _dd_mul_dd(kxy0, kxy1, kz0, kz1)

    k0_hi = k0_lo = 0.0
    k1_hi = k1_lo = 0.0
    for n in range(tbl.shape[0]):
        b = float(b_col[n])
        if 0.0 > w + _TAIL_SIGMA_CUTOFF * b:
            continue
        w0 = float(w0_col[n])
        w1 = float(w1_col[n])
        a0 = float(k3_0[n])
        a1 = float(k3_1[n])
        if w0 != 0.0:
            t0, t1 = _dd_mul_dd(w0, float(w0_lo_col[n]), a0, a1)
            k0_hi, k0_lo = _dd_add_dd(k0_hi, k0_lo, t0, t1)
        if w1 != 0.0:
            t0, t1 = _dd_mul_dd(w1, float(w1_lo_col[n]), a0, a1)
            k1_hi, k1_lo = _dd_add_dd(k1_hi, k1_lo, t0, t1)

    return tbl, tbl_lo, k0_hi, k0_lo, k1_hi, k1_lo, kx0, kx1, ky0, ky1, kz0, kz1


def _eval_1d_axis_dd_vec(
    d_1d: np.ndarray,
    b_nodes: np.ndarray,
    b_lo_nodes: np.ndarray,
    width: float,
    period: float,
    k_zero_h: np.ndarray,
    k_zero_l: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D DD kernel for 1D pair distances ``d_1d`` with 0-ULP zero/unique reuse."""
    if bool(np.all(d_1d == 0.0)):
        return (
            np.broadcast_to(k_zero_h[None, :], (d_1d.shape[0], b_nodes.shape[0])),
            np.broadcast_to(k_zero_l[None, :], (d_1d.shape[0], b_nodes.shape[0])),
        )
    if d_1d.shape[0] > 1 and bool(np.all(np.isfinite(d_1d))):
        u_d, inv = np.unique(d_1d, return_inverse=True)
        if u_d.shape[0] < d_1d.shape[0]:
            uh, ul = _kernel_1d_dd_vec(
                u_d[:, None], b_nodes[None, :], width, period, b_lo_nodes[None, :]
            )
            return uh[inv], ul[inv]
    return _kernel_1d_dd_vec(
        d_1d[:, None], b_nodes[None, :], width, period, b_lo_nodes[None, :]
    )


def _eval_short_lag_kernels_dd(
    pos_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    spec: PeriodicCubeContactSpec,
    *,
    nodes: np.ndarray | None = None,
    nodes_lo: np.ndarray | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Double-double short-lag integrals ``((k0_hi, k0_lo), (k1_hi, k1_lo))`` matching CUDA."""
    spec.validate()
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    if pa.shape != (3,) or pb.shape != (3,):
        raise ValueError("pos_a and pos_b must have shape (3,)")
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
        raise ValueError("pos_a and pos_b must contain finite coordinates")
    lx, ly, lz = (float(v) for v in spec.box_lengths_um)
    dx = abs(math.remainder(float(pa[0] - pb[0]), lx))
    dy = abs(math.remainder(float(pa[1] - pb[1]), ly))
    dz = abs(math.remainder(float(pa[2] - pb[2]), lz))
    kx0_z = kx1_z = ky0_z = ky1_z = kz0_z = kz1_z = None
    if nodes is None:
        if nodes_lo is not None:
            raise ValueError("nodes_lo requires nodes to also be provided")
        off_diag = spec.mode_enum == PeriodicCubeContactMode.SHARED
        (
            tbl,
            tbl_lo,
            k0_hi,
            k0_lo,
            k1_hi,
            k1_lo,
            kx0_z,
            kx1_z,
            ky0_z,
            ky1_z,
            kz0_z,
            kz1_z,
        ) = _cached_short_lag_geometry(
            (lx, ly, lz),
            float(spec.cube_side_um),
            float(spec.diffusivity_um2_s),
            float(spec.dt_s),
            int(spec.gl_inner_nodes),
            int(spec.gl_outer_nodes),
            off_diag,
        )
        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            return (k0_hi, k0_lo), (k1_hi, k1_lo)
    else:
        tbl = np.asarray(nodes, dtype=np.float64)
        if nodes_lo is None:
            tbl_lo = np.zeros_like(tbl, dtype=np.float64)
        else:
            tbl_lo = np.asarray(nodes_lo, dtype=np.float64)
            if tbl_lo.shape != tbl.shape:
                raise ValueError(
                    f"nodes_lo shape {tbl_lo.shape} does not match nodes shape {tbl.shape}"
                )
    reach = max(dx, dy, dz)
    w = float(spec.cube_side_um)

    b_col = tbl[:, 0]
    w0_col = tbl[:, 1]
    w1_col = tbl[:, 2]
    b_lo_col = tbl_lo[:, 0]
    w0_lo_col = tbl_lo[:, 1]
    w1_lo_col = tbl_lo[:, 2]
    if dx == 0.0 and kx0_z is not None and kx1_z is not None:
        kx0, kx1 = kx0_z, kx1_z
    else:
        kx0, kx1 = _kernel_1d_dd_vec(np.array([dx]), b_col, w, lx, b_lo_col)
    if dy == 0.0 and ky0_z is not None and ky1_z is not None:
        ky0, ky1 = ky0_z, ky1_z
    elif dy == dx and ly == lx:
        ky0, ky1 = kx0, kx1
    else:
        ky0, ky1 = _kernel_1d_dd_vec(np.array([dy]), b_col, w, ly, b_lo_col)
    if dz == 0.0 and kz0_z is not None and kz1_z is not None:
        kz0, kz1 = kz0_z, kz1_z
    elif dz == dx and lz == lx:
        kz0, kz1 = kx0, kx1
    elif dz == dy and lz == ly:
        kz0, kz1 = ky0, ky1
    else:
        kz0, kz1 = _kernel_1d_dd_vec(np.array([dz]), b_col, w, lz, b_lo_col)
    kxy0, kxy1 = _dd_mul_dd(kx0, kx1, ky0, ky1)
    k3_0, k3_1 = _dd_mul_dd(kxy0, kxy1, kz0, kz1)

    k0_hi = k0_lo = 0.0
    k1_hi = k1_lo = 0.0
    for n in range(tbl.shape[0]):
        b = float(b_col[n])
        if reach > w + _TAIL_SIGMA_CUTOFF * b:
            continue
        w0 = float(w0_col[n])
        w1 = float(w1_col[n])
        a0 = float(k3_0[n])
        a1 = float(k3_1[n])
        if w0 != 0.0:
            t0, t1 = _dd_mul_dd(w0, float(w0_lo_col[n]), a0, a1)
            k0_hi, k0_lo = _dd_add_dd(k0_hi, k0_lo, t0, t1)
        if w1 != 0.0:
            t0, t1 = _dd_mul_dd(w1, float(w1_lo_col[n]), a0, a1)
            k1_hi, k1_lo = _dd_add_dd(k1_hi, k1_lo, t0, t1)
    return (k0_hi, k0_lo), (k1_hi, k1_lo)


def eval_short_lag_kernels(
    pos_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    spec: PeriodicCubeContactSpec,
    *,
    nodes: np.ndarray | None = None,
    nodes_lo: np.ndarray | None = None,
) -> tuple[float, float]:
    """Evaluate exact real-space lag-0 and lag-1 3D cube heat integrals between two points."""
    (k0_hi, _), (k1_hi, _) = _eval_short_lag_kernels_dd(
        pos_a, pos_b, spec, nodes=nodes, nodes_lo=nodes_lo
    )
    return k0_hi, k1_hi


def _eval_self_lag0_kernel_dd(
    spec: PeriodicCubeContactSpec,
    *,
    nodes: np.ndarray | None = None,
    nodes_lo: np.ndarray | None = None,
) -> tuple[float, float]:
    """Evaluate double-double lag-0 self-contact kernel ``(k0_hi, k0_lo)``."""
    k0_dd, _ = _eval_short_lag_kernels_dd(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), spec, nodes=nodes, nodes_lo=nodes_lo
    )
    return k0_dd


def eval_self_lag0_kernel(
    spec: PeriodicCubeContactSpec,
    *,
    nodes: np.ndarray | None = None,
    nodes_lo: np.ndarray | None = None,
) -> float:
    """Evaluate exact lag-0 self-contact kernel ``K_lag0(x, x)`` (translation-invariant)."""
    k0_hi, _ = _eval_self_lag0_kernel_dd(spec, nodes=nodes, nodes_lo=nodes_lo)
    return k0_hi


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


@dataclass(frozen=True)
class _ShortLagGeomPack:
    """Cached immutable GL node tables and pre-sliced lag-0/lag-1 geometry arrays."""

    nodes: np.ndarray
    nodes_lo: np.ndarray
    self_k0_hi: float
    self_k0_lo: float
    self_k1_hi: float
    self_k1_lo: float
    b0: np.ndarray
    b0_lo: np.ndarray
    wt0: np.ndarray
    wt0_lo: np.ndarray
    b1: np.ndarray
    b1_lo: np.ndarray
    wt1: np.ndarray
    wt1_lo: np.ndarray
    k1d_x0_h_lag0: np.ndarray
    k1d_x0_l_lag0: np.ndarray
    k1d_y0_h_lag0: np.ndarray
    k1d_y0_l_lag0: np.ndarray
    k1d_z0_h_lag0: np.ndarray
    k1d_z0_l_lag0: np.ndarray
    k1d_x0_h_lag1: np.ndarray
    k1d_x0_l_lag1: np.ndarray
    k1d_y0_h_lag1: np.ndarray
    k1d_y0_l_lag1: np.ndarray
    k1d_z0_h_lag1: np.ndarray
    k1d_z0_l_lag1: np.ndarray


@functools.lru_cache(maxsize=64)
def _cached_short_lag_geom_pack(
    box_lengths_um: tuple[float, float, float],
    cube_side_um: float,
    diffusivity_um2_s: float,
    dt_s: float,
    gl_inner_nodes: int,
    gl_outer_nodes: int,
    off_diagonal: bool = True,
) -> _ShortLagGeomPack:
    (
        nodes,
        nodes_lo,
        self_k0_hi,
        self_k0_lo,
        self_k1_hi,
        self_k1_lo,
        kx0_h,
        kx0_l,
        ky0_h,
        ky0_l,
        kz0_h,
        kz0_l,
    ) = _cached_short_lag_geometry(
        box_lengths_um,
        cube_side_um,
        diffusivity_um2_s,
        dt_s,
        gl_inner_nodes,
        gl_outer_nodes,
        off_diagonal,
    )
    nz0 = nodes[:, 1] != 0.0
    nz1 = nodes[:, 2] != 0.0
    return _ShortLagGeomPack(
        nodes=nodes,
        nodes_lo=nodes_lo,
        self_k0_hi=self_k0_hi,
        self_k0_lo=self_k0_lo,
        self_k1_hi=self_k1_hi,
        self_k1_lo=self_k1_lo,
        b0=nodes[nz0, 0],
        b0_lo=nodes_lo[nz0, 0],
        wt0=nodes[nz0, 1],
        wt0_lo=nodes_lo[nz0, 1],
        b1=nodes[nz1, 0],
        b1_lo=nodes_lo[nz1, 0],
        wt1=nodes[nz1, 2],
        wt1_lo=nodes_lo[nz1, 2],
        k1d_x0_h_lag0=kx0_h[nz0],
        k1d_x0_l_lag0=kx0_l[nz0],
        k1d_y0_h_lag0=ky0_h[nz0],
        k1d_y0_l_lag0=ky0_l[nz0],
        k1d_z0_h_lag0=kz0_h[nz0],
        k1d_z0_l_lag0=kz0_l[nz0],
        k1d_x0_h_lag1=kx0_h[nz1],
        k1d_x0_l_lag1=kx0_l[nz1],
        k1d_y0_h_lag1=ky0_h[nz1],
        k1d_y0_l_lag1=ky0_l[nz1],
        k1d_z0_h_lag1=kz0_h[nz1],
        k1d_z0_l_lag1=kz0_l[nz1],
    )


class PeriodicCubeContactCpu:
    """Exact FP64 CPU reference solver for the continuous periodic cube-contact operator."""

    def __init__(
        self,
        spec: PeriodicCubeContactSpec,
        *,
        short_lag_precision: str | ShortLagPrecision | None = None,
    ) -> None:
        validated = spec.validate()
        self._short_lag_precision = _resolve_short_lag_precision(
            validated.short_lag_precision_enum, short_lag_precision
        )
        eff_prec = _PRECISION_ENUM_TO_STR[self._short_lag_precision]
        self._spec = (
            validated
            if validated.short_lag_precision == eff_prec
            else replace(validated, short_lag_precision=eff_prec)
        )
        self._tables = build_mode_tables(self._spec)
        box_key = (
            float(self._spec.box_lengths_um[0]),
            float(self._spec.box_lengths_um[1]),
            float(self._spec.box_lengths_um[2]),
        )
        self._base_geom = _cached_short_lag_geom_pack(
            box_key,
            float(self._spec.cube_side_um),
            float(self._spec.diffusivity_um2_s),
            float(self._spec.dt_s),
            int(self._spec.gl_inner_nodes),
            int(self._spec.gl_outer_nodes),
            self._spec.mode_enum == PeriodicCubeContactMode.SHARED,
        )
        self._nodes = self._base_geom.nodes
        self._nodes_lo = self._base_geom.nodes_lo
        self._self_k0_hi = self._base_geom.self_k0_hi
        self._self_k0_lo = self._base_geom.self_k0_lo
        self._self_k1_hi = self._base_geom.self_k1_hi
        self._self_k1_lo = self._base_geom.self_k1_lo
        self._self_k0 = self._self_k0_hi if self._spec.is_focal else 0.0
        self._quad_stages = (
            ()
            if self._short_lag_precision == ShortLagPrecision.FP64
            else _quad_refine_stages(self._spec)
        )
        b_max_nodes = float(np.max(np.abs(self._nodes[:, 0])))
        bw_ratio = b_max_nodes / float(self._spec.cube_side_um)
        self._short_guard_eps = max(1.0e-10, 1.0e-12 * bw_ratio * bw_ratio)
        self._auto_force_dd = (not math.isfinite(self._short_guard_eps)) or (
            self._short_guard_eps >= 0.1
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
        self._delayed_mass = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._delayed_mass_err = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._delayed_mass_err2 = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._recent_mass = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._recent_mass_err = np.zeros(self._spec.deficit_shape, dtype=np.float64)
        self._recent_mass_err2 = np.zeros(self._spec.deficit_shape, dtype=np.float64)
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
    def short_lag_precision(self) -> str:
        return _PRECISION_ENUM_TO_STR[self._short_lag_precision]

    @property
    def estimated_short_lag_quadrature_tol(self) -> float:
        return self._spec.estimated_short_lag_quadrature_tol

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

    def _eval_short_pairs_dd_1d(
        self,
        geom: _ShortLagGeomPack,
        dx_s: np.ndarray,
        dy_s: np.ndarray,
        dz_s: np.ndarray,
        *,
        is_lag1: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate DD lag-0 or lag-1 kernel on a 1D slice of non-zero pair displacements."""
        lx, ly, lz = (float(v) for v in self._spec.box_lengths_um)
        w = float(self._spec.cube_side_um)
        if is_lag1:
            b_n, b_lo_n = geom.b1, geom.b1_lo
            wt_n, wt_lo_n = geom.wt1, geom.wt1_lo
            zx_h, zx_l = geom.k1d_x0_h_lag1, geom.k1d_x0_l_lag1
            zy_h, zy_l = geom.k1d_y0_h_lag1, geom.k1d_y0_l_lag1
            zz_h, zz_l = geom.k1d_z0_h_lag1, geom.k1d_z0_l_lag1
        else:
            b_n, b_lo_n = geom.b0, geom.b0_lo
            wt_n, wt_lo_n = geom.wt0, geom.wt0_lo
            zx_h, zx_l = geom.k1d_x0_h_lag0, geom.k1d_x0_l_lag0
            zy_h, zy_l = geom.k1d_y0_h_lag0, geom.k1d_y0_l_lag0
            zz_h, zz_l = geom.k1d_z0_h_lag0, geom.k1d_z0_l_lag0

        reach = np.maximum(dx_s, np.maximum(dy_s, dz_s))
        kx_h, kx_l = _eval_1d_axis_dd_vec(dx_s, b_n, b_lo_n, w, lx, zx_h, zx_l)
        if ly == lx and np.array_equal(dy_s, dx_s):
            ky_h, ky_l = kx_h, kx_l
        else:
            ky_h, ky_l = _eval_1d_axis_dd_vec(dy_s, b_n, b_lo_n, w, ly, zy_h, zy_l)
        if lz == lx and np.array_equal(dz_s, dx_s):
            kz_h, kz_l = kx_h, kx_l
        elif lz == ly and np.array_equal(dz_s, dy_s):
            kz_h, kz_l = ky_h, ky_l
        else:
            kz_h, kz_l = _eval_1d_axis_dd_vec(dz_s, b_n, b_lo_n, w, lz, zz_h, zz_l)
        kxy_h, kxy_l = _dd_mul_dd(kx_h, kx_l, ky_h, ky_l)
        k3_h, k3_l = _dd_mul_dd(kxy_h, kxy_l, kz_h, kz_l)
        fin = np.isfinite(dx_s) & np.isfinite(dy_s) & np.isfinite(dz_s)
        acc_hi = np.where(fin, 0.0, np.nan)
        acc_lo = np.zeros(dx_s.shape[0], dtype=np.float64)
        for kn in range(len(b_n)):
            active = fin & (reach <= w + _TAIL_SIGMA_CUTOFF * float(b_n[kn]))
            if np.any(active):
                t0, t1 = _dd_mul_dd(
                    float(wt_n[kn]),
                    float(wt_lo_n[kn]),
                    k3_h[:, kn],
                    k3_l[:, kn],
                )
                s0, s1 = _dd_add_dd(acc_hi, acc_lo, t0, t1)
                acc_hi = np.where(active, s0, acc_hi)
                acc_lo = np.where(active, s1, acc_lo)
        return acc_hi, acc_lo

    def _eval_short_range_dd_with_geom(
        self,
        pos: np.ndarray,
        geom: _ShortLagGeomPack,
        *,
        cell_mask: np.ndarray | None = None,
        need_abs: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        m, n = self._spec.n_chambers, self._spec.n_bodies
        if self._step_idx == 0:
            z = np.zeros((m, n), dtype=np.float64)
            return z, z.copy(), (z.copy() if need_abs else None)
        lx, ly, lz = (float(v) for v in self._spec.box_lengths_um)

        if self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            out_hi = np.zeros((m, n), dtype=np.float64)
            out_lo = np.zeros((m, n), dtype=np.float64)
            out_abs = np.zeros((m, n), dtype=np.float64) if need_abs else None
            for ch in range(m):
                q_last = self._last_q[ch]
                nz_j = np.flatnonzero(q_last != 0.0)
                if nz_j.size == 0:
                    continue
                if cell_mask is not None:
                    row_idx = np.flatnonzero(cell_mask[ch])
                    if row_idx.size == 0:
                        continue
                else:
                    row_idx = None
                p_cur = pos[ch]  # [N, 3]
                p_rows = p_cur if row_idx is None else p_cur[row_idx]  # [R, 3]
                p_src0 = p_cur[nz_j]  # [K, 3]
                p_src1 = self._prev_pos[ch, nz_j]  # [K, 3]
                nr = p_rows.shape[0]
                nk = nz_j.shape[0]

                # Lag-0 pairwise matrix [R, K] in DD (exact d=(0,0,0) cached fast-path)
                dx0 = _periodic_shortest_dist_vec(p_rows[:, None, 0] - p_src0[None, :, 0], lx)
                dy0 = _periodic_shortest_dist_vec(p_rows[:, None, 1] - p_src0[None, :, 1], ly)
                dz0 = _periodic_shortest_dist_vec(p_rows[:, None, 2] - p_src0[None, :, 2], lz)
                is_zero0 = (dx0 == 0.0) & (dy0 == 0.0) & (dz0 == 0.0)
                k0_hi = np.full((nr, nk), geom.self_k0_hi, dtype=np.float64)
                k0_lo = np.full((nr, nk), geom.self_k0_lo, dtype=np.float64)
                if not bool(np.all(is_zero0)):
                    nz0_m = ~is_zero0
                    p0_hi, p0_lo = self._eval_short_pairs_dd_1d(
                        geom, dx0[nz0_m], dy0[nz0_m], dz0[nz0_m], is_lag1=False
                    )
                    k0_hi[nz0_m] = p0_hi
                    k0_lo[nz0_m] = p0_lo

                # Lag-1 pairwise matrix [R, K] in DD (exact d=(0,0,0) cached fast-path)
                dx1 = _periodic_shortest_dist_vec(p_rows[:, None, 0] - p_src1[None, :, 0], lx)
                dy1 = _periodic_shortest_dist_vec(p_rows[:, None, 1] - p_src1[None, :, 1], ly)
                dz1 = _periodic_shortest_dist_vec(p_rows[:, None, 2] - p_src1[None, :, 2], lz)
                is_zero1 = (dx1 == 0.0) & (dy1 == 0.0) & (dz1 == 0.0)
                k1_hi = np.full((nr, nk), geom.self_k1_hi, dtype=np.float64)
                k1_lo = np.full((nr, nk), geom.self_k1_lo, dtype=np.float64)
                if not bool(np.all(is_zero1)):
                    nz1_m = ~is_zero1
                    p1_hi, p1_lo = self._eval_short_pairs_dd_1d(
                        geom, dx1[nz1_m], dy1[nz1_m], dz1[nz1_m], is_lag1=True
                    )
                    k1_hi[nz1_m] = p1_hi
                    k1_lo[nz1_m] = p1_lo

                kt_hi, kt_lo = _dd_add_dd(k0_hi, k0_lo, k1_hi, k1_lo)
                acc_hi = np.zeros(nr, dtype=np.float64)
                acc_lo = np.zeros(nr, dtype=np.float64)
                acc_abs = np.zeros(nr, dtype=np.float64) if need_abs else None
                for j_pos in range(nk):
                    qj = float(q_last[nz_j[j_pos]])
                    t0, t1 = _dd_mul_dd(kt_hi[:, j_pos], kt_lo[:, j_pos], qj, 0.0)
                    acc_hi, acc_lo = _dd_add_dd(acc_hi, acc_lo, t0, t1)
                    if acc_abs is not None:
                        acc_abs += abs(qj) * (
                            np.abs(k0_hi[:, j_pos]) + np.abs(k1_hi[:, j_pos])
                        )
                if row_idx is None:
                    out_hi[ch] = acc_hi
                    out_lo[ch] = acc_lo
                    if out_abs is not None and acc_abs is not None:
                        out_abs[ch] = acc_abs
                else:
                    out_hi[ch, row_idx] = acc_hi
                    out_lo[ch, row_idx] = acc_lo
                    if out_abs is not None and acc_abs is not None:
                        out_abs[ch, row_idx] = acc_abs
            return out_hi, out_lo, out_abs

        # Focal modes: diagonal self lag-0 + self lag-1 in DD (exact d=(0,0,0) cached fast-path)
        active_q = self._last_q != 0.0
        if cell_mask is not None:
            active_q = active_q & cell_mask
        out_hi = np.zeros((m, n), dtype=np.float64)
        out_lo = np.zeros((m, n), dtype=np.float64)
        out_abs = np.zeros((m, n), dtype=np.float64) if need_abs else None
        if not np.any(active_q):
            return out_hi, out_lo, out_abs
        p_sel = pos[active_q]
        prv_sel = self._prev_pos[active_q]
        q_sel = self._last_q[active_q]
        dx1 = _periodic_shortest_dist_vec(p_sel[:, 0] - prv_sel[:, 0], lx)
        dy1 = _periodic_shortest_dist_vec(p_sel[:, 1] - prv_sel[:, 1], ly)
        dz1 = _periodic_shortest_dist_vec(p_sel[:, 2] - prv_sel[:, 2], lz)
        is_zero1 = (dx1 == 0.0) & (dy1 == 0.0) & (dz1 == 0.0)
        k1_hi = np.full(p_sel.shape[0], geom.self_k1_hi, dtype=np.float64)
        k1_lo = np.full(p_sel.shape[0], geom.self_k1_lo, dtype=np.float64)
        if not bool(np.all(is_zero1)):
            nz1_m = ~is_zero1
            p1_hi, p1_lo = self._eval_short_pairs_dd_1d(
                geom, dx1[nz1_m], dy1[nz1_m], dz1[nz1_m], is_lag1=True
            )
            k1_hi[nz1_m] = p1_hi
            k1_lo[nz1_m] = p1_lo
        tot_hi, tot_lo = _dd_add_dd(geom.self_k0_hi, geom.self_k0_lo, k1_hi, k1_lo)
        sh_hi, sh_lo = _dd_mul_dd(tot_hi, tot_lo, q_sel, 0.0)
        out_hi[active_q] = sh_hi
        out_lo[active_q] = sh_lo
        if out_abs is not None:
            out_abs[active_q] = np.abs(q_sel) * (abs(geom.self_k0_hi) + np.abs(k1_hi))
        return out_hi, out_lo, out_abs

    def _eval_short_range_dd(
        self, pos: np.ndarray, cell_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        out_hi, out_lo, _ = self._eval_short_range_dd_with_geom(
            pos, self._base_geom, cell_mask=cell_mask, need_abs=False
        )
        return out_hi, out_lo

    def _eval_short_range_fp64(
        self, pos: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast hardware-FP64 short-lag evaluation with compensated sum & cancellation bound."""
        m, n = self._spec.n_chambers, self._spec.n_bodies
        if self._step_idx == 0:
            z = np.zeros((m, n), dtype=np.float64)
            return z, z.copy(), z.copy()
        lx, ly, lz = (float(v) for v in self._spec.box_lengths_um)
        w = float(self._spec.cube_side_um)
        b_col = self._nodes[:, 0]
        w0_col = self._nodes[:, 1]
        w1_col = self._nodes[:, 2]

        if self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            out_hi = np.zeros((m, n), dtype=np.float64)
            out_lo = np.zeros((m, n), dtype=np.float64)
            out_abs = np.zeros((m, n), dtype=np.float64)
            nz0 = w0_col != 0.0
            b0, wt0 = b_col[nz0], w0_col[nz0]
            nz1 = w1_col != 0.0
            b1, wt1 = b_col[nz1], w1_col[nz1]
            for ch in range(m):
                q_last = self._last_q[ch]
                if not np.any(q_last != 0.0):
                    continue
                p_cur = pos[ch]
                p_prv = self._prev_pos[ch]
                dx0 = _periodic_shortest_dist_vec(p_cur[:, None, 0] - p_cur[None, :, 0], lx)
                dy0 = _periodic_shortest_dist_vec(p_cur[:, None, 1] - p_cur[None, :, 1], ly)
                dz0 = _periodic_shortest_dist_vec(p_cur[:, None, 2] - p_cur[None, :, 2], lz)
                reach0 = np.maximum(dx0, np.maximum(dy0, dz0))
                k30 = (
                    _kernel_1d_fp64_vec(dx0[:, :, None], b0[None, None, :], w, lx)
                    * _kernel_1d_fp64_vec(dy0[:, :, None], b0[None, None, :], w, ly)
                    * _kernel_1d_fp64_vec(dz0[:, :, None], b0[None, None, :], w, lz)
                )
                k0_hi = np.zeros((n, n), dtype=np.float64)
                k0_lo = np.zeros((n, n), dtype=np.float64)
                for kn in range(len(b0)):
                    active = reach0 <= w + _TAIL_SIGMA_CUTOFF * float(b0[kn])
                    if np.any(active):
                        s0, s1 = _dd_add_d(k0_hi, k0_lo, float(wt0[kn]) * k30[:, :, kn])
                        k0_hi = np.where(active, s0, k0_hi)
                        k0_lo = np.where(active, s1, k0_lo)

                dx1 = _periodic_shortest_dist_vec(p_cur[:, None, 0] - p_prv[None, :, 0], lx)
                dy1 = _periodic_shortest_dist_vec(p_cur[:, None, 1] - p_prv[None, :, 1], ly)
                dz1 = _periodic_shortest_dist_vec(p_cur[:, None, 2] - p_prv[None, :, 2], lz)
                reach1 = np.maximum(dx1, np.maximum(dy1, dz1))
                k31 = (
                    _kernel_1d_fp64_vec(dx1[:, :, None], b1[None, None, :], w, lx)
                    * _kernel_1d_fp64_vec(dy1[:, :, None], b1[None, None, :], w, ly)
                    * _kernel_1d_fp64_vec(dz1[:, :, None], b1[None, None, :], w, lz)
                )
                k1_hi = np.zeros((n, n), dtype=np.float64)
                k1_lo = np.zeros((n, n), dtype=np.float64)
                for kn in range(len(b1)):
                    active = reach1 <= w + _TAIL_SIGMA_CUTOFF * float(b1[kn])
                    if np.any(active):
                        s0, s1 = _dd_add_d(k1_hi, k1_lo, float(wt1[kn]) * k31[:, :, kn])
                        k1_hi = np.where(active, s0, k1_hi)
                        k1_lo = np.where(active, s1, k1_lo)

                kt_hi, kt_lo = _dd_add_dd(k0_hi, k0_lo, k1_hi, k1_lo)
                acc_hi = np.zeros(n, dtype=np.float64)
                acc_lo = np.zeros(n, dtype=np.float64)
                acc_abs = np.zeros(n, dtype=np.float64)
                for j in range(n):
                    qj = float(q_last[j])
                    if qj == 0.0:
                        continue
                    t0, t1 = _dd_mul_dd(kt_hi[:, j], kt_lo[:, j], qj, 0.0)
                    acc_hi, acc_lo = _dd_add_dd(acc_hi, acc_lo, t0, t1)
                    acc_abs += abs(qj) * (np.abs(k0_hi[:, j]) + np.abs(k1_hi[:, j]))
                out_hi[ch] = acc_hi
                out_lo[ch] = acc_lo
                out_abs[ch] = acc_abs
            return out_hi, out_lo, out_abs

        if not np.any(self._last_q != 0.0):
            z = np.zeros((m, n), dtype=np.float64)
            return z, z.copy(), z.copy()
        nz1 = w1_col != 0.0
        b1, wt1 = b_col[nz1], w1_col[nz1]
        dx1 = _periodic_shortest_dist_vec(pos[:, :, 0] - self._prev_pos[:, :, 0], lx)
        dy1 = _periodic_shortest_dist_vec(pos[:, :, 1] - self._prev_pos[:, :, 1], ly)
        dz1 = _periodic_shortest_dist_vec(pos[:, :, 2] - self._prev_pos[:, :, 2], lz)
        reach1 = np.maximum(dx1, np.maximum(dy1, dz1))
        kx1 = _kernel_1d_fp64_vec(dx1[:, :, None], b1[None, None, :], w, lx)
        ky1 = (
            kx1
            if (ly == lx and np.array_equal(dy1, dx1))
            else _kernel_1d_fp64_vec(dy1[:, :, None], b1[None, None, :], w, ly)
        )
        kz1 = (
            kx1
            if (lz == lx and np.array_equal(dz1, dx1))
            else (
                ky1
                if (lz == ly and np.array_equal(dz1, dy1))
                else _kernel_1d_fp64_vec(dz1[:, :, None], b1[None, None, :], w, lz)
            )
        )
        k31 = kx1 * ky1 * kz1
        k1_hi = np.zeros((m, n), dtype=np.float64)
        k1_lo = np.zeros((m, n), dtype=np.float64)
        for kn in range(len(b1)):
            active = reach1 <= w + _TAIL_SIGMA_CUTOFF * float(b1[kn])
            if np.any(active):
                s0, s1 = _dd_add_d(k1_hi, k1_lo, float(wt1[kn]) * k31[:, :, kn])
                k1_hi = np.where(active, s0, k1_hi)
                k1_lo = np.where(active, s1, k1_lo)
        tot_hi, tot_lo = _dd_add_dd(self._self_k0_hi, self._self_k0_lo, k1_hi, k1_lo)
        sh_hi, sh_lo = _dd_mul_dd(tot_hi, tot_lo, self._last_q, 0.0)
        nz_q = self._last_q != 0.0
        sh_abs = np.where(nz_q, np.abs(self._last_q) * (abs(self._self_k0_hi) + np.abs(k1_hi)), 0.0)
        return np.where(nz_q, sh_hi, 0.0), np.where(nz_q, sh_lo, 0.0), sh_abs

    def _eval_short_range(self, pos: np.ndarray) -> np.ndarray:
        short_hi, _ = self._eval_short_range_dd(pos)
        return short_hi

    def _delayed_mass_view(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, n = self._spec.n_chambers, self._spec.n_bodies
        if self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            return (
                np.broadcast_to(self._delayed_mass[:, None], (m, n)),
                np.broadcast_to(self._delayed_mass_err[:, None], (m, n)),
                np.broadcast_to(self._delayed_mass_err2[:, None], (m, n)),
            )
        return self._delayed_mass, self._delayed_mass_err, self._delayed_mass_err2

    def _eval_offer_from_short(
        self, old_val: np.ndarray, short_hi: np.ndarray, short_lo: np.ndarray
    ) -> np.ndarray:
        dm0, dm1, dm2 = self._delayed_mass_view()
        if self._spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            return _td_peer_offer_rn(
                float(self._spec.background_conc_uM),
                old_val,
                short_hi,
                self._incoming,
                self._incoming_err,
                self._incoming_err2,
                self._prior_u,
                self._prior_u_err,
                self._prior_u_err2,
                self._vol_0,
                self._vol_1,
                self._vol_2,
                short_lo=short_lo,
                dm0=dm0,
                dm1=dm1,
                dm2=dm2,
            )
        zeros = np.zeros_like(old_val)
        return _td_peer_offer_rn(
            float(self._spec.background_conc_uM),
            old_val,
            short_hi,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            self._vol_0,
            self._vol_1,
            self._vol_2,
            short_lo=short_lo,
            dm0=dm0,
            dm1=dm1,
            dm2=dm2,
        )

    def _apply_quad_refinement(
        self,
        pos: np.ndarray,
        old_val: np.ndarray,
        conc: np.ndarray,
        short_abs: np.ndarray,
        *,
        cell_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Refine only cells inside the near-zero quadrature safety band using cosh-1 DD."""
        if not self._quad_stages or self._step_idx == 0:
            return conc
        box_key = (
            float(self._spec.box_lengths_um[0]),
            float(self._spec.box_lengths_um[1]),
            float(self._spec.box_lengths_um[2]),
        )
        cur_conc = conc
        cur_abs = short_abs
        cur_mask = np.ones_like(conc, dtype=bool) if cell_mask is None else cell_mask
        n_stages = len(self._quad_stages)
        for stage_idx, (n_in_r, n_out_r, band_tol) in enumerate(self._quad_stages):
            qband = band_tol * cur_abs
            need_q = (
                cur_mask
                & (cur_abs > 0.0)
                & ~(np.isfinite(cur_conc) & np.isfinite(qband) & (np.abs(cur_conc) > qband))
            )
            if not np.any(need_q):
                break
            geom_r = _cached_short_lag_geom_pack(
                box_key,
                float(self._spec.cube_side_um),
                float(self._spec.diffusivity_um2_s),
                float(self._spec.dt_s),
                int(n_in_r),
                int(n_out_r),
                True,
            )
            need_next_abs = (stage_idx + 1) < n_stages
            r_hi, r_lo, r_abs = self._eval_short_range_dd_with_geom(
                pos, geom_r, cell_mask=need_q, need_abs=need_next_abs
            )
            conc_r = self._eval_offer_from_short(old_val, r_hi, r_lo)
            cur_conc = np.where(need_q, conc_r, cur_conc)
            if need_next_abs:
                assert r_abs is not None
                cur_abs = np.where(need_q, r_abs, cur_abs)
            cur_mask = need_q
        return cur_conc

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

        carry = self._tables.carry
        # Separate k = 0 (handled in exact 3-limb delayed_mass) from k != 0 spectral modes.
        if self._tables.dims == (1, 1, 1):
            old_val = np.zeros(
                (self._spec.n_chambers, self._spec.n_bodies), dtype=np.float64
            )
        elif self._spec.mode_enum == PeriodicCubeContactMode.SHARED:
            weighted = self._delayed * carry[None, :, :, :]  # [M, nx, ny, nz]
            weighted[:, 0, 0, 0] = 0.0
            tmp_z = np.einsum("mxyz,miz->mixy", weighted, az)
            tmp_y = np.einsum("mixy,miy->mix", tmp_z, ay)
            old_val = np.einsum("mix,mix->mi", tmp_y, ax)
        else:
            weighted = self._delayed * carry[None, None, :, :, :]  # [M, N, nx, ny, nz]
            weighted[:, :, 0, 0, 0] = 0.0
            tmp_z = np.einsum("mixyz,miz->mixy", weighted, az)
            tmp_y = np.einsum("mixy,miy->mix", tmp_z, ay)
            old_val = np.einsum("mix,mix->mi", tmp_y, ax)

        if self._short_lag_precision == ShortLagPrecision.DOUBLE_DOUBLE or (
            self._short_lag_precision == ShortLagPrecision.AUTO and self._auto_force_dd
        ):
            want_abs = bool(self._quad_stages) and self._step_idx > 0
            short_hi, short_lo, short_abs = self._eval_short_range_dd_with_geom(
                pos, self._base_geom, need_abs=want_abs
            )
            conc = self._eval_offer_from_short(old_val, short_hi, short_lo)
            if want_abs:
                assert short_abs is not None
                conc = self._apply_quad_refinement(pos, old_val, conc, short_abs)
        elif self._short_lag_precision == ShortLagPrecision.FP64:
            short_hi, short_lo, _ = self._eval_short_range_fp64(pos)
            conc = self._eval_offer_from_short(old_val, short_hi, short_lo)
        else:
            short_hi, short_lo, short_abs = self._eval_short_range_fp64(pos)
            conc = self._eval_offer_from_short(old_val, short_hi, short_lo)
            if self._spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
                peer_mag = (
                    np.abs(self._incoming) + 0.5 * np.abs(self._prior_u)
                ) / self._vol_0
            else:
                peer_mag = 0.0
            dm0, _, _ = self._delayed_mass_view()
            dm_mag = np.abs(dm0) / self._vol_0
            scale = np.maximum(
                1.0,
                (abs(float(self._spec.background_conc_uM)) + (np.abs(old_val) + dm_mag))
                + (short_abs + peer_mag),
            )
            guard = self._short_guard_eps * scale
            need_dd = ~(np.isfinite(conc) & np.isfinite(guard) & (conc > guard))
            if self._quad_stages and self._step_idx > 0:
                qband0 = self._quad_stages[0][2] * short_abs + guard
                need_q0 = (short_abs > 0.0) & ~(
                    np.isfinite(conc) & np.isfinite(qband0) & (np.abs(conc) > qband0)
                )
                need_dd = need_dd | need_q0
            if np.any(need_dd):
                want_abs = bool(self._quad_stages) and self._step_idx > 0
                dd_hi, dd_lo, dd_abs = self._eval_short_range_dd_with_geom(
                    pos, self._base_geom, cell_mask=need_dd, need_abs=want_abs
                )
                conc_dd = self._eval_offer_from_short(old_val, dd_hi, dd_lo)
                conc = np.where(need_dd, conc_dd, conc)
                if want_abs:
                    assert dd_abs is not None
                    conc = self._apply_quad_refinement(
                        pos, old_val, conc, dd_abs, cell_mask=need_dd
                    )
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
            dm_0 = self._delayed_mass.copy()
            dm_1 = self._delayed_mass_err.copy()
            dm_2 = self._delayed_mass_err2.copy()
            if has_prev:
                dm_0, dm_1, dm_2 = _td_add_td(
                    dm_0,
                    dm_1,
                    dm_2,
                    self._recent_mass,
                    self._recent_mass_err,
                    self._recent_mass_err2,
                )
            self._delayed_mass[...] = dm_0
            self._delayed_mass_err[...] = dm_1
            self._delayed_mass_err2[...] = dm_2
            self._recent_mass[...] = q_0
            self._recent_mass_err[...] = q_1
            self._recent_mass_err2[...] = q_2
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
            dm_0 = self._delayed_mass.copy()
            dm_1 = self._delayed_mass_err.copy()
            dm_2 = self._delayed_mass_err2.copy()
            if has_prev:
                dm_0, dm_1, dm_2 = _td_add_td(
                    dm_0,
                    dm_1,
                    dm_2,
                    self._recent_mass,
                    self._recent_mass_err,
                    self._recent_mass_err2,
                )
            self._delayed_mass[...] = dm_0
            self._delayed_mass_err[...] = dm_1
            self._delayed_mass_err2[...] = dm_2
            self._recent_mass[...] = q
            self._recent_mass_err.fill(0.0)
            self._recent_mass_err2.fill(0.0)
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
        self._delayed_mass[...] = cu_0
        self._delayed_mass_err[...] = cu_1
        self._delayed_mass_err2[...] = cu_2
        self._recent_mass.fill(0.0)
        self._recent_mass_err.fill(0.0)
        self._recent_mass_err2.fill(0.0)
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
            "short_lag_precision": self.short_lag_precision,
            "step_idx": int(self._step_idx),
            "delayed": self._delayed.copy(),
            "delayed_err": self._delayed_err.copy(),
            "delayed_err2": self._delayed_err2.copy(),
            "recent": self._recent.copy(),
            "recent_err": self._recent_err.copy(),
            "recent_err2": self._recent_err2.copy(),
            "delayed_mass": self._delayed_mass.copy(),
            "delayed_mass_err": self._delayed_mass_err.copy(),
            "delayed_mass_err2": self._delayed_mass_err2.copy(),
            "recent_mass": self._recent_mass.copy(),
            "recent_mass_err": self._recent_mass_err.copy(),
            "recent_mass_err2": self._recent_mass_err2.copy(),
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

    def import_state(
        self,
        state: Mapping[str, Any],
        *,
        allow_precision_change: bool = False,
    ) -> None:
        """Atomically validate and restore exact mid-trajectory state from ``export_state()``."""
        self._ensure_open()
        if not isinstance(allow_precision_change, bool):
            raise ValueError(
                f"allow_precision_change must be a bool, got {allow_precision_change!r}"
            )
        has_prec = "short_lag_precision" in state
        state_prec: str | None = None
        if has_prec:
            raw_prec = state["short_lag_precision"]
            if not (isinstance(raw_prec, str) and raw_prec in _PRECISION_STR_TO_ENUM):
                raise ValueError(
                    f"State short_lag_precision must be one of "
                    f"{sorted(_PRECISION_STR_TO_ENUM)}, got {raw_prec!r}"
                )
            state_prec = raw_prec
        state_sha = state.get("spec_sha256")
        if not isinstance(state_sha, str):
            raise ValueError("State spec_sha256 does not match solver specification")
        if not allow_precision_change:
            if state_prec is None:
                raise ValueError(
                    "Legacy state is missing 'short_lag_precision', so its runtime "
                    "short-lag precision cannot be verified; pass "
                    "allow_precision_change=True to resume"
                )
            if state_prec != self.short_lag_precision:
                raise ValueError(
                    f"State short_lag_precision ({state_prec!r}) does not match solver "
                    f"({self.short_lag_precision!r}); pass allow_precision_change=True to "
                    f"permit cross-precision restoration"
                )
            if state_sha != self._spec.sha256:
                raise ValueError("State spec_sha256 does not match solver specification")
        else:
            if state_prec is not None:
                expected_sha = replace(self._spec, short_lag_precision=state_prec).sha256
                if state_sha != expected_sha:
                    raise ValueError(
                        "State spec_sha256 does not match solver specification for "
                        f"short_lag_precision={state_prec!r}"
                    )
            else:
                valid_shas = {
                    replace(self._spec, short_lag_precision=p).sha256
                    for p in VALID_SHORT_LAG_PRECISIONS
                }
                if state_sha not in valid_shas:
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

        def_shape = self._spec.deficit_shape
        if "delayed_mass" in state:
            parsed["delayed_mass"] = _parse_state_array(
                state["delayed_mass"], "delayed_mass", def_shape
            )
            parsed["delayed_mass_err"] = (
                _parse_state_array(state["delayed_mass_err"], "delayed_mass_err", def_shape)
                if "delayed_mass_err" in state
                else np.zeros(def_shape, dtype=np.float64)
            )
            parsed["delayed_mass_err2"] = (
                _parse_state_array(state["delayed_mass_err2"], "delayed_mass_err2", def_shape)
                if "delayed_mass_err2" in state
                else np.zeros(def_shape, dtype=np.float64)
            )
        else:
            if "delayed_mass_err" in state or "delayed_mass_err2" in state:
                raise ValueError(
                    "State contains delayed_mass_err/delayed_mass_err2 without delayed_mass"
                )
            dm0, dm1, dm2 = _td_mul_td_const(
                parsed["delayed"][..., 0, 0, 0],
                parsed["delayed_err"],
                parsed["delayed_err2"],
                self._sqrt_vol_0,
                self._sqrt_vol_1,
                self._sqrt_vol_2,
            )
            parsed["delayed_mass"] = dm0
            parsed["delayed_mass_err"] = dm1
            parsed["delayed_mass_err2"] = dm2

        if "recent_mass" in state:
            parsed["recent_mass"] = _parse_state_array(
                state["recent_mass"], "recent_mass", def_shape
            )
            parsed["recent_mass_err"] = (
                _parse_state_array(state["recent_mass_err"], "recent_mass_err", def_shape)
                if "recent_mass_err" in state
                else np.zeros(def_shape, dtype=np.float64)
            )
            parsed["recent_mass_err2"] = (
                _parse_state_array(state["recent_mass_err2"], "recent_mass_err2", def_shape)
                if "recent_mass_err2" in state
                else np.zeros(def_shape, dtype=np.float64)
            )
        else:
            if "recent_mass_err" in state or "recent_mass_err2" in state:
                raise ValueError(
                    "State contains recent_mass_err/recent_mass_err2 without recent_mass"
                )
            rm0, rm1, rm2 = _td_mul_td_const(
                parsed["recent"][..., 0, 0, 0],
                parsed["recent_err"],
                parsed["recent_err2"],
                self._sqrt_vol_0,
                self._sqrt_vol_1,
                self._sqrt_vol_2,
            )
            parsed["recent_mass"] = rm0
            parsed["recent_mass_err"] = rm1
            parsed["recent_mass_err2"] = rm2

        self._delayed[...] = parsed["delayed"]
        self._delayed_err[...] = parsed["delayed_err"]
        self._delayed_err2[...] = parsed["delayed_err2"]
        self._recent[...] = parsed["recent"]
        self._recent_err[...] = parsed["recent_err"]
        self._recent_err2[...] = parsed["recent_err2"]
        self._delayed_mass[...] = parsed["delayed_mass"]
        self._delayed_mass_err[...] = parsed["delayed_mass_err"]
        self._delayed_mass_err2[...] = parsed["delayed_mass_err2"]
        self._recent_mass[...] = parsed["recent_mass"]
        self._recent_mass_err[...] = parsed["recent_mass_err"]
        self._recent_mass_err2[...] = parsed["recent_mass_err2"]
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

        hist_per_ch: list[list[list[float]]] | None = None
        if not errors and spec.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED:
            if matched_totals_history is None:
                hist_per_ch = [
                    [q_hist[t, ch, :].tolist() for t in range(q_hist.shape[0])]
                    for ch in range(m)
                ]
            else:
                mt_arr = np.asarray(matched_totals_history, dtype=np.float64)
                if mt_arr.ndim == 1 and m == 1:
                    mt_arr = mt_arr[:, None]
                if mt_arr.shape != (q_hist.shape[0], m) or not np.all(np.isfinite(mt_arr)):
                    errors.append("matched_totals_history has invalid shape or NaNs")
                else:
                    hist_per_ch = [
                        [[float(mt_arr[t, ch])] for t in range(q_hist.shape[0])]
                        for ch in range(m)
                    ]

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
            init_stock_nonpos = False
            interm_stock_nonpos_step: int | None = None

            with decimal.localcontext() as ctx:
                ctx.prec = 80
                vol_d = _frac_to_decimal_pos(vol_f)
                sqrt_v_d = vol_d.sqrt()
                mass_tol_d = Decimal(mass_tol)
                exp_rel_tol_d = Decimal(exp_rel_tol)

                def _audit_entry(
                    init_a0: float,
                    step_hist_vals: list[list[float]],
                    exported_a0: float,
                    meter_uM: float,
                ) -> tuple[float, float]:
                    nonlocal worst_z_fail, z_nonfinite_fail
                    nonlocal reported_stock_nonpos, min_nonpos_final_conc, exact_stock_nonpos
                    nonlocal init_stock_nonpos, interm_stock_nonpos_step
                    a_f = Fraction(init_a0)
                    a_sq_v = a_f * abs(a_f) * vol_f
                    base_stock_f = c_bg_f * vol_f
                    if initial_spectrum is not None and (
                        base_stock_f * abs(base_stock_f) - a_sq_v <= 0
                    ):
                        init_stock_nonpos = True

                    running_q_f = zero_f
                    n_steps = len(step_hist_vals)
                    for step_t, step_vals in enumerate(step_hist_vals):
                        for w in step_vals:
                            running_q_f += Fraction(w)
                        d_step = base_stock_f - running_q_f
                        if d_step * abs(d_step) - a_sq_v <= 0:
                            if step_t < n_steps - 1:
                                if (
                                    interm_stock_nonpos_step is None
                                    or step_t < interm_stock_nonpos_step
                                ):
                                    interm_stock_nonpos_step = step_t
                            else:
                                exact_stock_nonpos = True

                    q_f = running_q_f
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
                            [q_hist[t, ch, :].tolist() for t in range(q_hist.shape[0])],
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
                                [[float(q_hist[t, ch, i])] for t in range(q_hist.shape[0])],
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
            if init_stock_nonpos:
                errors.append(
                    "Initial chamber inventory <= 0 (initial_spectrum exhausts background stock)"
                )
            if interm_stock_nonpos_step is not None:
                errors.append(
                    f"Intermediate chamber inventory <= 0 at step {interm_stock_nonpos_step} "
                    "(background stock exhausted before a subsequent return)"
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
            nodes, nodes_lo = build_gauss_legendre_nodes_dd(
                spec.diffusivity_um2_s,
                spec.dt_s,
                spec.gl_inner_nodes,
                spec.gl_outer_nodes,
                cube_side_um=spec.cube_side_um,
                box_lengths_um=spec.box_lengths_um,
                off_diagonal=(spec.mode_enum == PeriodicCubeContactMode.SHARED),
            )
            k_pts = min(pos.shape[0], 16)
            for i in range(k_pts):
                for j in range(i + 1, k_pts):
                    k0_ij, k1_ij = eval_short_lag_kernels(
                        pos[i], pos[j], spec, nodes=nodes, nodes_lo=nodes_lo
                    )
                    k0_ji, k1_ji = eval_short_lag_kernels(
                        pos[j], pos[i], spec, nodes=nodes, nodes_lo=nodes_lo
                    )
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
        ct.c_int,  # short_lag_precision (0=double_double, 1=auto, 2=fp64)
        ct.c_int, ct.c_int, ct.c_int,  # nx, ny, nz
        ct.c_int,  # n_nodes
        ct.c_double, ct.c_double, ct.c_double,  # lx, ly, lz
        ct.c_double, ct.c_double, ct.c_double,  # width, c_bg_uM, self_k0
        dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,  # freq/scale xyz, decay, carry, nodes, nodes_lo
        vpp,  # handle_out
    ]
    dll.cells_pcc_open.restype = ct.c_int

    dll.cells_pcc_add_quad_refine_stage.argtypes = [
        vp,
        ct.c_int,
        dp,
        dp,
        ct.c_double,
    ]
    dll.cells_pcc_add_quad_refine_stage.restype = ct.c_int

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
        short_lag_precision: str | ShortLagPrecision | None = None,
    ) -> None:
        validated = spec.validate()
        self._short_lag_precision = _resolve_short_lag_precision(
            validated.short_lag_precision_enum, short_lag_precision
        )
        eff_prec = _PRECISION_ENUM_TO_STR[self._short_lag_precision]
        self._spec = (
            validated
            if validated.short_lag_precision == eff_prec
            else replace(validated, short_lag_precision=eff_prec)
        )
        if not (_is_strict_int(device_id) and int(device_id) >= 0):
            raise ValueError(f"device_id must be a strict int >= 0, got {device_id!r}")
        self._device_id = int(device_id)
        self._fmad = bool(fmad)
        self._handle: ct.c_void_p | None = None
        self._closed = False
        self._step_idx = 0
        self._offer_ready = False

        self._tables = build_mode_tables(self._spec)
        box_key = (
            float(self._spec.box_lengths_um[0]),
            float(self._spec.box_lengths_um[1]),
            float(self._spec.box_lengths_um[2]),
        )
        if self._spec.is_focal:
            (
                self._nodes,
                self._nodes_lo,
                self._self_k0_hi,
                self._self_k0_lo,
                *_,
            ) = _cached_short_lag_geometry(
                box_key,
                float(self._spec.cube_side_um),
                float(self._spec.diffusivity_um2_s),
                float(self._spec.dt_s),
                int(self._spec.gl_inner_nodes),
                int(self._spec.gl_outer_nodes),
                False,
            )
        else:
            self._nodes, self._nodes_lo = _build_gauss_legendre_nodes_dd_cached(
                float(self._spec.diffusivity_um2_s),
                float(self._spec.dt_s),
                int(self._spec.gl_inner_nodes),
                int(self._spec.gl_outer_nodes),
                float(self._spec.cube_side_um),
                box_key,
                True,
            )
            self._self_k0_hi, self._self_k0_lo = 0.0, 0.0
        self._self_k0 = self._self_k0_hi
        b_max_nodes = float(np.max(np.abs(self._nodes[:, 0])))
        bw_ratio = b_max_nodes / float(self._spec.cube_side_um)
        self._short_guard_eps = max(1.0e-10, 1.0e-12 * bw_ratio * bw_ratio)
        self._auto_force_dd = (not math.isfinite(self._short_guard_eps)) or (
            self._short_guard_eps >= 0.1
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
            int(self._short_lag_precision),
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
            _as_double_ptr(self._nodes_lo),
            ct.byref(handle),
        )
        if rc != 0 or not handle.value:
            raise PeriodicContactError(f"cells_pcc_open failed ({rc}): {decode_pcc_error(rc)}")
        self._handle = handle
        self._quad_stages = (
            ()
            if self._short_lag_precision == ShortLagPrecision.FP64
            else _quad_refine_stages(self._spec)
        )
        if self._quad_stages:
            try:
                for n_in_r, n_out_r, band_tol in self._quad_stages:
                    tbl_r, tbl_lo_r = _build_gauss_legendre_nodes_dd_cached(
                        float(self._spec.diffusivity_um2_s),
                        float(self._spec.dt_s),
                        int(n_in_r),
                        int(n_out_r),
                        float(self._spec.cube_side_um),
                        box_key,
                        True,
                    )
                    rc_q = self._dll.cells_pcc_add_quad_refine_stage(
                        handle,
                        int(tbl_r.shape[0]),
                        _as_double_ptr(tbl_r),
                        _as_double_ptr(tbl_lo_r),
                        float(band_tol),
                    )
                    if rc_q != 0:
                        raise PeriodicContactError(
                            f"cells_pcc_add_quad_refine_stage failed ({rc_q}): "
                            f"{decode_pcc_error(rc_q)}"
                        )
            except Exception:
                self.close()
                raise
        self._offer_buf = np.empty(
            (int(self._spec.n_chambers), int(self._spec.n_bodies)), dtype=np.float64
        )
        self._spec_buf = np.empty(self._spec.spectrum_shape, dtype=np.float64)
        self._def_buf = np.empty(self._spec.deficit_shape, dtype=np.float64)

    @property
    def spec(self) -> PeriodicCubeContactSpec:
        return self._spec

    @property
    def short_lag_precision(self) -> str:
        return _PRECISION_ENUM_TO_STR[self._short_lag_precision]

    @property
    def estimated_short_lag_quadrature_tol(self) -> float:
        return self._spec.estimated_short_lag_quadrature_tol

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
    "ShortLagPrecision",
    "VALID_PERIODIC_CONTACT_MODES",
    "VALID_SHORT_LAG_PRECISIONS",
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
    "build_gauss_legendre_nodes_dd",
    "build_mode_tables",
    "compile_periodic_contact_library",
    "cube_heat_kernel_1d",
    "decode_pcc_error",
    "eval_self_lag0_kernel",
    "eval_short_lag_kernels",
]
