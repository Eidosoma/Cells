"""Pure array kernels for uniform 3D/nD finite-volume reaction-diffusion grids and
conservative moving-cell finite-node stencil exchange (FR-84).

Design specification: docs/MOVING_FIELD_EXCHANGE_DESIGN.md §2–§3.

All runtime kernels run identically in NumPy (`xp=np`) and JAX (`xp=jnp`) in FP64 with
static shapes and zero dynamic graph mutation:
- Host-precomputed 1D Thomas / Sherman-Morrison tridiagonal factors per axis and species;
- Strang-split 1D ADI Crank-Nicolson diffusion (X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2)),
  each 1D sweep factored as BE(sigma) o EE(sigma) with D266 single-expression flux
  reconstruction and manifestly non-negative ideal-mixing phi + Bregman dissipation;
- Compact normalized physical overlap stencils (`nearest`, `trilinear`, `gaussian_3x3x3`)
  with exact duplicate-index merging and pivot-remainder partition of unity;
- Exact finite-amplitude multi-voxel unstaging (Theorem 3) for both uptake (concentration-
  weighted debit, unconditionally positive) and secretion (volume-weighted credit with
  cancellation-free finite-amplitude Jensen dissipation), plus exact zero-uptake gating.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from cells.laws.electrochemistry import F as FARADAY
from cells.laws.electrochemistry import R
from cells.laws.reactions import rapid_binding as rb
from cells.laws.reactions import rapid_proton_buffer as rpb
from cells.numerics import ideal_mixing
from cells.numerics.compensated_sum import (
    _barrier,
    compensated_axis_sum,
    pair_add,
    two_sum,
)
from cells.numerics.species_sums import species_sum

PL_PER_M3 = 1e15
MAX_VOXELS = 1 << 24  # Strictly < 2^32 (FIELDS.md uint32 linear voxel index).
MAX_DIFFUSION_SUBSTEPS = 32
HEAT_FLOOR_PJ = 1e-12
THOMAS_RECON_ULPS = 64.0

BC_NEUMANN = 0
BC_PERIODIC = 1
BC_DIRICHLET = 2
BC_FINITE_RESERVOIR = 3
BC_NAMES = {
    "neumann": BC_NEUMANN,
    "periodic": BC_PERIODIC,
    "dirichlet": BC_DIRICHLET,
    "finite_reservoir": BC_FINITE_RESERVOIR,
}
BC_CODE_TO_NAME = {v: k for k, v in BC_NAMES.items()}

FACE_FLUX_NONE = "none"
FACE_FLUX_AXIS_TOTALS = "axis_totals"
FACE_FLUX_FULL_FACES = "full_faces"
FACE_FLUX_READOUTS = (FACE_FLUX_NONE, FACE_FLUX_AXIS_TOTALS, FACE_FLUX_FULL_FACES)

FOOTPRINT_NEAREST = 0
FOOTPRINT_TRILINEAR = 1
FOOTPRINT_GAUSSIAN = 2
FOOTPRINT_BOX = 3
MAX_BOX_STENCIL_SIZE = 512
FOOTPRINT_NAMES = {
    "nearest": FOOTPRINT_NEAREST,
    "trilinear": FOOTPRINT_TRILINEAR,
    "gaussian_3x3x3": FOOTPRINT_GAUSSIAN,
    "box": FOOTPRINT_BOX,
}
FOOTPRINT_CODE_TO_NAME = {v: k for k, v in FOOTPRINT_NAMES.items()}
FOOTPRINT_SIZES = {
    FOOTPRINT_NEAREST: 1,
    FOOTPRINT_TRILINEAR: 8,
    FOOTPRINT_GAUSSIAN: 27,
}

# 3-point Gauss-Legendre nodes and weights on [0, 1] for small-eta secretion_jensen_f.
_S35 = math.sqrt(3.0 / 5.0)
_GL3_PTS = (0.5 * (1.0 - _S35), 0.5, 0.5 * (1.0 + _S35))
_GL3_WTS = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)


class AxisFactors(NamedTuple):
    """Host-precomputed 1D Backward-Euler tridiagonal / Sherman-Morrison factors."""

    substeps: int
    r_int: np.ndarray  # [S_g] float64
    cp: np.ndarray  # [S_g, max(n - 1, 1)] float64
    inv_d: np.ndarray  # [S_g, n] float64
    sm_z: np.ndarray  # [S_g, n] float64
    sm_v0: np.ndarray  # [S_g] float64
    sm_vn: np.ndarray  # [S_g] float64
    sm_inv_denom: np.ndarray  # [S_g] float64
    sub_neg: np.ndarray  # [S_g] float64 (2*r for periodic n == 2, else r)


class ReservoirAxisFactors(NamedTuple):
    """Host-precomputed 1D Backward-Euler tridiagonal + exact Rank-2 Schur / Sherman-Morrison
    factors for finite_reservoir box boundary faces (FR-84 Phase 2c)."""

    axis: AxisFactors
    res_z_low: np.ndarray  # [S_g, n] float64, A_d^{-1} (2*r*e_0) if res_low else 0
    res_z_high: np.ndarray  # [S_g, n] float64, A_d^{-1} (2*r*e_{n-1}) if res_high else 0
    inv_s00: np.ndarray  # [S_g] float64
    inv_s01: np.ndarray  # [S_g] float64
    inv_s10: np.ndarray  # [S_g] float64
    inv_s11: np.ndarray  # [S_g] float64


# ------------------------------------------------------------------ exact thermodynamic primitives


def ideal_dF_pJ(anchor, change, volume, temperature_K, *, xp):
    """Exact cancellation-free ideal chemical free-energy change F(anchor+change)-F(anchor) (pJ)."""
    return (
        1e-3
        * R
        * temperature_K
        * (change * (xp.log(anchor / volume) - 1.0) + (anchor + change) * xp.log1p(change / anchor))
    )


def ideal_dF_magnitude_pJ(anchor, change, volume, temperature_K, *, xp):
    """Absolute term scale of ideal_dF_pJ for ledger rounding bounds."""
    return (
        1e-3
        * R
        * temperature_K
        * (
            xp.abs(change * (xp.log(anchor / volume) - 1.0))
            + xp.abs((anchor + change) * xp.log1p(change / anchor))
        )
    )


def _safe_log_ratio(num, den, *, xp):
    """Exact ln(num / den) for finite positive num, den without overflow or underflow."""
    extreme = (
        (num < den * 1e-150)
        | (den < num * 1e-150)
        | (num < 1e-290)
        | (den < 1e-290)
    )
    safe_num = xp.where(extreme, 1.0, num)
    safe_den = xp.where(extreme, 1.0, den)
    return xp.where(extreme, xp.log(num) - xp.log(den), xp.log(safe_num / safe_den))


def _ideal_dF_endpoints_terms(n_start, n_end, volume, temperature_K, *, xp):
    pos = (
        xp.isfinite(n_start)
        & xp.isfinite(n_end)
        & xp.isfinite(volume)
        & (n_start > 0.0)
        & (n_end > 0.0)
        & (volume > 0.0)
    )
    s0 = xp.where(pos, n_start, 1.0)
    s1 = xp.where(pos, n_end, 1.0)
    vol = xp.where(pos, volume, 1.0)
    change = s1 - s0

    # Guard both ratio tails (< 2^-40 and > 2^40) before dividing to prevent overflow/underflow.
    s0_tiny = xp.where(s0 < 1e-290, s0, 0.0)
    s1_tiny = xp.where(s1 < 1e-290, s1, 0.0)
    inv_ratio_below = 1.0 / ideal_mixing.RATIO_BELOW  # exact 2^40
    tiny = (s1 < s0 * ideal_mixing.RATIO_BELOW) | (
        (s0 < 1e-290) & (s1 < 1e-290) & (s1_tiny * inv_ratio_below < s0)
    )
    huge = (s0 < s1 * ideal_mixing.RATIO_BELOW) | (
        (s0 < 1e-290) & (s1 < 1e-290) & (s0_tiny * inv_ratio_below < s1)
    )
    extreme = tiny | huge

    safe_s0 = xp.where(extreme, 1.0, s0)
    safe_change = xp.where(extreme, 0.0, change)
    log_c0 = _safe_log_ratio(s0, vol, xp=xp)
    log_c1 = _safe_log_ratio(s1, vol, xp=xp)

    t1 = xp.where(extreme, s1 * (log_c1 - 1.0), change * (log_c0 - 1.0))
    t2 = xp.where(extreme, -s0 * (log_c0 - 1.0), s1 * xp.log1p(safe_change / safe_s0))
    scale = 1e-3 * R * temperature_K
    return pos, scale, t1, t2


def ideal_dF_endpoints_pJ(n_start, n_end, volume, temperature_K, *, xp):
    """Exact cancellation-free ideal chemical free-energy change F(n_end) - F(n_start) (pJ),
    staying finite and accurate across the full FP64 dynamic range for both tiny and huge
    positive n_end / n_start ratios.

    Returns NaN (without evaluating log(0), log1p(-1), or overflowing ratios) whenever any
    endpoint or volume is non-positive or non-finite.
    """
    pos, scale, t1, t2 = _ideal_dF_endpoints_terms(n_start, n_end, volume, temperature_K, xp=xp)
    return xp.where(pos, scale * (t1 + t2), xp.nan)


def ideal_dF_endpoints_magnitude_pJ(n_start, n_end, volume, temperature_K, *, xp):
    """Absolute term scale of ideal_dF_endpoints_pJ for ledger rounding bounds."""
    pos, scale, t1, t2 = _ideal_dF_endpoints_terms(n_start, n_end, volume, temperature_K, xp=xp)
    return xp.where(pos, scale * (xp.abs(t1) + xp.abs(t2)), xp.nan)


def _ideal_dF_anchor_change_terms(n_start, change, volume, temperature_K, *, xp):
    """Exact cancellation-free decomposition of F(n_start + change) - F(n_start) where `change`
    is known directly without bulk `n_end - n_start` cancellation:
        F(n0 + dn) - F(n0) = RT * [dn * ln(n0 / V) + n0 * phi((n0 + dn) / n0)],
    with exact overflow-free log-difference endpoint fallback in extreme ratio tails (< 2^-40
    or > 2^40)."""
    s1_raw = n_start + change
    pos = (
        xp.isfinite(n_start)
        & xp.isfinite(change)
        & xp.isfinite(s1_raw)
        & xp.isfinite(volume)
        & (n_start > 0.0)
        & (s1_raw > 0.0)
        & (volume > 0.0)
    )
    s0 = xp.where(pos, n_start, 1.0)
    dn = xp.where(pos, change, 0.0)
    s1 = xp.where(pos, s1_raw, 1.0)
    vol = xp.where(pos, volume, 1.0)

    s0_tiny = xp.where(s0 < 1e-290, s0, 0.0)
    s1_tiny = xp.where(s1 < 1e-290, s1, 0.0)
    inv_ratio_below = 1.0 / ideal_mixing.RATIO_BELOW  # exact 2^40
    tiny = (s1 < s0 * ideal_mixing.RATIO_BELOW) | (
        (s0 < 1e-290) & (s1 < 1e-290) & (s1_tiny * inv_ratio_below < s0)
    )
    huge = (s0 < s1 * ideal_mixing.RATIO_BELOW) | (
        (s0 < 1e-290) & (s1 < 1e-290) & (s0_tiny * inv_ratio_below < s1)
    )
    extreme = tiny | huge

    safe_s0 = xp.where(extreme, 1.0, s0)
    safe_s1 = xp.where(extreme, 1.0, s1)
    safe_dn = xp.where(extreme, 0.0, dn)
    log_c0 = _safe_log_ratio(s0, vol, xp=xp)
    log_c1 = _safe_log_ratio(s1, vol, xp=xp)

    t1 = xp.where(extreme, s1 * (log_c1 - 1.0), dn * log_c0)
    t2 = xp.where(
        extreme,
        -s0 * (log_c0 - 1.0),
        safe_s0 * ideal_mixing.phi(safe_dn / safe_s0, safe_s1 / safe_s0, xp=xp),
    )
    scale = 1e-3 * R * temperature_K
    return pos, scale, t1, t2


def ideal_dF_anchor_change_pJ(n_start, change, volume, temperature_K, *, xp):
    """Exact cancellation-free ideal chemical free-energy change F(n_start + change) - F(n_start)
    (pJ), eliminating O(V_b * eps) bulk cancellation for macroscopic finite reservoirs while staying
    finite and warning-free across the full FP64 dynamic range."""
    pos, scale, t1, t2 = _ideal_dF_anchor_change_terms(
        n_start, change, volume, temperature_K, xp=xp
    )
    return xp.where(pos, scale * (t1 + t2), xp.nan)


def ideal_dF_anchor_change_magnitude_pJ(n_start, change, volume, temperature_K, *, xp):
    """Absolute term scale of ideal_dF_anchor_change_pJ for ledger rounding bounds."""
    pos, scale, t1, t2 = _ideal_dF_anchor_change_terms(
        n_start, change, volume, temperature_K, xp=xp
    )
    return xp.where(pos, scale * (xp.abs(t1) + xp.abs(t2)), xp.nan)


def phi_ratio(c_src, c_dst, *, xp):
    """Cancellation-free ideal-mixing phi(c_src / c_dst) >= 0 with guarded positive arguments."""
    valid = xp.isfinite(c_src) & xp.isfinite(c_dst) & (c_src > 0.0) & (c_dst > 0.0)
    safe_src = xp.where(valid, c_src, 1.0)
    safe_dst = xp.where(valid, c_dst, 1.0)
    # Guard huge ratios (> 1e50) so ideal_mixing.phi's e**5 series term never overflows.
    huge = safe_dst < safe_src * 1e-50
    mid_src = xp.where(huge, 1.0, safe_src)
    mid_dst = xp.where(huge, 1.0, safe_dst)
    e = (mid_src - mid_dst) / mid_dst
    ratio = mid_src / mid_dst
    phi_mid = ideal_mixing.phi(e, ratio, xp=xp)
    # Only divide safe_src / safe_dst when huge (caller's product with safe_dst stays finite)
    huge_ratio = xp.where(huge, safe_src / safe_dst, 1.0)
    phi_huge = huge_ratio * (xp.log(safe_src) - xp.log(safe_dst) - 1.0) + 1.0
    return xp.where(valid, xp.where(huge, phi_huge, phi_mid), 0.0)


def rate_heat_pair(c_a, c_b, *, xp):
    """Cancellation-free, manifestly non-negative (c_a - c_b) * ln(c_a / c_b) >= 0."""
    hi = xp.maximum(c_a, c_b)
    lo = xp.minimum(c_a, c_b)
    pos = lo > 0.0
    safe_lo = xp.where(pos, lo, 1.0)
    diff = xp.where(pos, hi - lo, 0.0)
    return diff * xp.log1p(diff / safe_lo)


def secretion_jensen_f(u, eta, *, xp):
    """Exact non-negative finite-amplitude secretion Jensen function:
        f_sec(u, eta) = phi(u) - (1 + eta) * phi((u + eta) / (1 + eta)) >= 0.

    Cancellation-free across the entire (u > 0, eta >= 0) domain:
    - |u - 1| < 1e-4: exact analytical integral series in e = u - 1;
    - eta < 1e-3 * min(1, u): 3-point Gauss-Legendre quadrature of psi((u+t)/(1+t));
    - otherwise: direct difference of cancellation-free ideal_mixing.phi evaluations.
    """
    pos_eta = eta > 0.0
    safe_eta = xp.where(pos_eta, eta, 0.0)
    safe_u = xp.where(u > 0.0, u, 1.0)

    e = safe_u - 1.0
    small_e = xp.abs(e) < ideal_mixing.SERIES_BELOW
    inv = 1.0 / (1.0 + safe_eta)
    inv2 = inv * inv
    t = safe_eta * inv  # exact 1 - inv, cancellation-free for tiny eta
    i2 = t
    i3 = 0.5 * t * (1.0 + inv)
    i4 = t * (1.0 + inv + inv2) / 3.0
    i5 = 0.25 * t * (1.0 + inv) * (1.0 + inv2)
    series_e = e * e * (0.5 * i2 - e * (i3 / 3.0 - e * (0.25 * i4 - 0.2 * e * i5)))

    small_eta = (~small_e) & (safe_eta < 1e-3 * xp.minimum(1.0, safe_u))
    quad = xp.zeros_like(safe_u)
    for pt, wt in zip(_GL3_PTS, _GL3_WTS, strict=True):
        t = pt * safe_eta
        r = (safe_u + t) / (1.0 + t)
        dr = e / (1.0 + t)
        tiny_r = r < ideal_mixing.RATIO_BELOW
        safe_dr = xp.where(tiny_r, 0.0, dr)
        safe_r = xp.where(tiny_r, xp.where(r > 0.0, r, 1.0), 1.0)
        psi = xp.where(tiny_r, r - 1.0 - xp.log(safe_r), dr - xp.log1p(safe_dr))
        quad = quad + wt * psi
    quad = quad * safe_eta

    e_shifted = e / (1.0 + safe_eta)
    r_shifted = (safe_u + safe_eta) / (1.0 + safe_eta)
    direct = ideal_mixing.phi(e, safe_u, xp=xp) - (1.0 + safe_eta) * ideal_mixing.phi(
        e_shifted, r_shifted, xp=xp
    )
    val = xp.where(small_e, series_e, xp.where(small_eta, quad, direct))
    return xp.where(pos_eta & (u > 0.0), val, 0.0)


# ------------------------------------------------------------------ host Thomas / SM precomputation


def _thomas_factor_host(diag: np.ndarray, sub_val: float, sup_val: float) -> tuple[np.ndarray, np.ndarray]:
    """Factor a strictly diagonally dominant 1D tridiagonal matrix (host FP64)."""
    n = diag.shape[0]
    if n == 1:
        return np.zeros(1, dtype=np.float64), np.array([1.0 / diag[0]], dtype=np.float64)
    cp = np.zeros(n - 1, dtype=np.float64)
    inv_d = np.zeros(n, dtype=np.float64)
    inv_d[0] = 1.0 / diag[0]
    cp[0] = sup_val * inv_d[0]
    for j in range(1, n - 1):
        inv_d[j] = 1.0 / (diag[j] - sub_val * cp[j - 1])
        cp[j] = sup_val * inv_d[j]
    inv_d[n - 1] = 1.0 / (diag[n - 1] - sub_val * cp[n - 2])
    return cp, inv_d


def _thomas_solve_vec_host(rhs: np.ndarray, cp: np.ndarray, inv_d: np.ndarray, sub_neg: float) -> np.ndarray:
    """Solve one 1D tridiagonal vector on host (subdiagonal = -sub_neg)."""
    n = rhs.shape[0]
    if n == 1:
        return rhs * inv_d
    y = np.empty(n, dtype=np.float64)
    y[0] = rhs[0] * inv_d[0]
    for j in range(1, n):
        y[j] = (rhs[j] + sub_neg * y[j - 1]) * inv_d[j]
    x = np.empty(n, dtype=np.float64)
    x[n - 1] = y[n - 1]
    for j in range(n - 2, -1, -1):
        x[j] = y[j] - cp[j] * x[j + 1]
    return x


def precompute_adi_axis(
    n: int,
    bc_low: int,
    bc_high: int,
    diffusivities_m2_s: np.ndarray,
    dx_m: float,
    tau_s: float,
) -> AxisFactors:
    """Precompute 1D ADI-CN substep count and Thomas / Sherman-Morrison factors on host.

    Raises ValueError if required substep count exceeds MAX_DIFFUSION_SUBSTEPS.
    """
    diff = np.asarray(diffusivities_m2_s, dtype=np.float64)
    s_g = diff.shape[0]
    alpha = diff / (dx_m * dx_m)
    cp_width = max(n - 1, 1)

    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    is_periodic = bc_low == BC_PERIODIC

    inactive = (n == 1 and not (has_dir_low or has_dir_high)) or bool(np.all(alpha == 0.0)) or tau_s == 0.0
    if inactive:
        return AxisFactors(
            substeps=0,
            r_int=np.zeros(s_g, dtype=np.float64),
            cp=np.zeros((s_g, cp_width), dtype=np.float64),
            inv_d=np.ones((s_g, n), dtype=np.float64),
            sm_z=np.zeros((s_g, n), dtype=np.float64),
            sm_v0=np.zeros(s_g, dtype=np.float64),
            sm_vn=np.zeros(s_g, dtype=np.float64),
            sm_inv_denom=np.zeros(s_g, dtype=np.float64),
            sub_neg=np.zeros(s_g, dtype=np.float64),
        )

    if n == 1:
        gamma_bc = 4.0 if (has_dir_low and has_dir_high) else 2.0
    elif has_dir_low or has_dir_high:
        gamma_bc = 3.0
    else:
        gamma_bc = 2.0

    max_raw = float(np.max(gamma_bc * alpha * (0.5 * tau_s)))
    substeps = max(1, int(math.ceil(max_raw / (1.0 - 1e-12))))
    if substeps > MAX_DIFFUSION_SUBSTEPS:
        raise ValueError(
            f"required 1D ADI substeps {substeps} exceeds MAX_DIFFUSION_SUBSTEPS={MAX_DIFFUSION_SUBSTEPS}"
        )

    sigma = 0.5 * tau_s / substeps
    r_int = alpha * sigma

    cp = np.zeros((s_g, cp_width), dtype=np.float64)
    inv_d = np.ones((s_g, n), dtype=np.float64)
    sm_z = np.zeros((s_g, n), dtype=np.float64)
    sm_v0 = np.zeros(s_g, dtype=np.float64)
    sm_vn = np.zeros(s_g, dtype=np.float64)
    sm_inv_denom = np.zeros(s_g, dtype=np.float64)
    sub_neg = np.zeros(s_g, dtype=np.float64)

    for s in range(s_g):
        r = float(r_int[s])
        if n == 1:
            r_l = 2.0 * r if has_dir_low else 0.0
            r_h = 2.0 * r if has_dir_high else 0.0
            inv_d[s, 0] = 1.0 / (1.0 + r_l + r_h)
            continue

        if is_periodic and n == 2:
            diag = np.array([1.0 + 2.0 * r, 1.0 + 2.0 * r], dtype=np.float64)
            cp[s], inv_d[s] = _thomas_factor_host(diag, -2.0 * r, -2.0 * r)
            sub_neg[s] = 2.0 * r
            continue

        if is_periodic:
            diag = np.full(n, 1.0 + 2.0 * r, dtype=np.float64)
            gamma = -diag[0]
            b_diag = diag.copy()
            b_diag[0] -= gamma
            b_diag[-1] -= (r * r) / gamma
            cp[s], inv_d[s] = _thomas_factor_host(b_diag, -r, -r)
            sub_neg[s] = r
            u = np.zeros(n, dtype=np.float64)
            u[0] = gamma
            u[-1] = -r
            v = np.zeros(n, dtype=np.float64)
            v[0] = 1.0
            v[-1] = -r / gamma
            z = _thomas_solve_vec_host(u, cp[s], inv_d[s], r)
            denom = 1.0 + float(np.dot(v, z))
            sm_z[s] = z
            sm_v0[s] = v[0]
            sm_vn[s] = v[-1]
            sm_inv_denom[s] = 1.0 / denom
            continue

        diag = np.full(n, 1.0 + 2.0 * r, dtype=np.float64)
        diag[0] = 1.0 + (3.0 if has_dir_low else 1.0) * r
        diag[-1] = 1.0 + (3.0 if has_dir_high else 1.0) * r
        cp[s], inv_d[s] = _thomas_factor_host(diag, -r, -r)
        sub_neg[s] = r

    return AxisFactors(
        substeps=substeps,
        r_int=r_int,
        cp=cp,
        inv_d=inv_d,
        sm_z=sm_z,
        sm_v0=sm_v0,
        sm_vn=sm_vn,
        sm_inv_denom=sm_inv_denom,
        sub_neg=sub_neg,
    )


def precompute_adi_axis_reservoir(
    n: int,
    bc_low: int,
    bc_high: int,
    diffusivities_m2_s: np.ndarray,
    dx_m: float,
    tau_s: float,
    m_face: int,
    voxel_volume_pL: float,
    vol_res_low_pL: float,
    vol_res_high_pL: float,
) -> ReservoirAxisFactors:
    """Precompute 1D ADI-CN Thomas + exact Rank-2 Schur / Sherman-Morrison factors on host
    for an axis that may carry `finite_reservoir` boundary faces (FR-84 Phase 2c).

    Enforces combined voxel + reservoir convexity CFL:
        r_res,b = (M_b * V_vox / V_b) * (2 * r_d) <= 1 - 1e-12
    and precomputes dimensionless z_l = A_d^{-1}(2*r*e_0), z_h = A_d^{-1}(2*r*e_{n-1}), and the
    exact overflow-free 2x2 Schur complement inverse S^{-1} for closed-form O(1) BE solves.
    """
    diff = np.asarray(diffusivities_m2_s, dtype=np.float64)
    s_g = diff.shape[0]
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    has_res_low = bc_low == BC_FINITE_RESERVOIR
    has_res_high = bc_high == BC_FINITE_RESERVOIR

    if not (has_res_low or has_res_high):
        axis_fac = precompute_adi_axis(n, bc_low, bc_high, diff, dx_m, tau_s)
        return ReservoirAxisFactors(
            axis=axis_fac,
            res_z_low=np.zeros((s_g, n), dtype=np.float64),
            res_z_high=np.zeros((s_g, n), dtype=np.float64),
            inv_s00=np.zeros(s_g, dtype=np.float64),
            inv_s01=np.zeros(s_g, dtype=np.float64),
            inv_s10=np.zeros(s_g, dtype=np.float64),
            inv_s11=np.zeros(s_g, dtype=np.float64),
        )

    if bc_low == BC_PERIODIC or bc_high == BC_PERIODIC:
        raise ValueError("finite_reservoir boundary cannot be paired with periodic on the same axis")

    alpha = diff / (dx_m * dx_m)
    cp_width = max(n - 1, 1)
    has_ext_low = has_dir_low or has_res_low
    has_ext_high = has_dir_high or has_res_high

    inactive = bool(np.all(alpha == 0.0)) or tau_s == 0.0
    if inactive:
        axis_fac = AxisFactors(
            substeps=0,
            r_int=np.zeros(s_g, dtype=np.float64),
            cp=np.zeros((s_g, cp_width), dtype=np.float64),
            inv_d=np.ones((s_g, n), dtype=np.float64),
            sm_z=np.zeros((s_g, n), dtype=np.float64),
            sm_v0=np.zeros(s_g, dtype=np.float64),
            sm_vn=np.zeros(s_g, dtype=np.float64),
            sm_inv_denom=np.zeros(s_g, dtype=np.float64),
            sub_neg=np.zeros(s_g, dtype=np.float64),
        )
        return ReservoirAxisFactors(
            axis=axis_fac,
            res_z_low=np.zeros((s_g, n), dtype=np.float64),
            res_z_high=np.zeros((s_g, n), dtype=np.float64),
            inv_s00=np.zeros(s_g, dtype=np.float64),
            inv_s01=np.zeros(s_g, dtype=np.float64),
            inv_s10=np.zeros(s_g, dtype=np.float64),
            inv_s11=np.zeros(s_g, dtype=np.float64),
        )

    if n == 1:
        gamma_bc = 4.0 if (has_ext_low and has_ext_high) else 2.0
    else:
        gamma_bc = 3.0
    if has_res_low:
        gamma_bc = max(gamma_bc, 2.0 * float(m_face) * voxel_volume_pL / vol_res_low_pL)
    if has_res_high:
        gamma_bc = max(gamma_bc, 2.0 * float(m_face) * voxel_volume_pL / vol_res_high_pL)

    max_raw = float(np.max(gamma_bc * alpha * (0.5 * tau_s)))
    if not math.isfinite(max_raw):
        raise ValueError("non-finite CFL ratio for finite_reservoir axis")
    substeps = max(1, int(math.ceil(max_raw / (1.0 - 1e-12))))
    if substeps > MAX_DIFFUSION_SUBSTEPS:
        raise ValueError(
            f"required 1D ADI substeps {substeps} (including finite_reservoir convexity CFL) "
            f"exceeds MAX_DIFFUSION_SUBSTEPS={MAX_DIFFUSION_SUBSTEPS}"
        )

    sigma = 0.5 * tau_s / substeps
    r_int = alpha * sigma

    cp = np.zeros((s_g, cp_width), dtype=np.float64)
    inv_d = np.ones((s_g, n), dtype=np.float64)
    sm_z = np.zeros((s_g, n), dtype=np.float64)
    sm_v0 = np.zeros(s_g, dtype=np.float64)
    sm_vn = np.zeros(s_g, dtype=np.float64)
    sm_inv_denom = np.zeros(s_g, dtype=np.float64)
    sub_neg = np.zeros(s_g, dtype=np.float64)

    res_z_low = np.zeros((s_g, n), dtype=np.float64)
    res_z_high = np.zeros((s_g, n), dtype=np.float64)
    inv_s00 = np.zeros(s_g, dtype=np.float64)
    inv_s01 = np.zeros(s_g, dtype=np.float64)
    inv_s10 = np.zeros(s_g, dtype=np.float64)
    inv_s11 = np.zeros(s_g, dtype=np.float64)

    beta_l = vol_res_low_pL / voxel_volume_pL if has_res_low else 1.0
    beta_h = vol_res_high_pL / voxel_volume_pL if has_res_high else 1.0
    mf = float(m_face)

    for s in range(s_g):
        r = float(r_int[s])
        if n == 1:
            r_l = 2.0 * r if has_ext_low else 0.0
            r_h = 2.0 * r if has_ext_high else 0.0
            inv_d[s, 0] = 1.0 / (1.0 + r_l + r_h)
        else:
            diag = np.full(n, 1.0 + 2.0 * r, dtype=np.float64)
            diag[0] = 1.0 + (3.0 if has_ext_low else 1.0) * r
            diag[-1] = 1.0 + (3.0 if has_ext_high else 1.0) * r
            cp[s], inv_d[s] = _thomas_factor_host(diag, -r, -r)
            sub_neg[s] = r

        if has_res_low:
            rhs_0 = np.zeros(n, dtype=np.float64)
            rhs_0[0] = 2.0 * r
            res_z_low[s] = _thomas_solve_vec_host(rhs_0, cp[s], inv_d[s], float(sub_neg[s]))
        if has_res_high:
            rhs_n = np.zeros(n, dtype=np.float64)
            rhs_n[-1] = 2.0 * r
            res_z_high[s] = _thomas_solve_vec_host(rhs_n, cp[s], inv_d[s], float(sub_neg[s]))

        s00 = beta_l + 2.0 * r * mf * (1.0 - float(res_z_low[s, 0])) if has_res_low else 1.0
        s11 = beta_h + 2.0 * r * mf * (1.0 - float(res_z_high[s, -1])) if has_res_high else 1.0
        s01 = -2.0 * r * mf * float(res_z_high[s, 0]) if (has_res_low and has_res_high) else 0.0
        s10 = -2.0 * r * mf * float(res_z_low[s, -1]) if (has_res_low and has_res_high) else 0.0
        if not (math.isfinite(s00) and s00 > 0.0 and math.isfinite(s11) and s11 > 0.0):
            raise ValueError(f"ill-conditioned finite_reservoir Schur diagonal ({s00!r}, {s11!r})")
        ratio = (s01 / s00) * (s10 / s11)
        one_minus = 1.0 - ratio
        if not (math.isfinite(one_minus) and one_minus > 0.0):
            raise ValueError(
                f"ill-conditioned finite_reservoir Schur matrix (1 - ratio = {one_minus!r})"
            )
        inv_s00[s] = (1.0 / (s00 * one_minus)) if has_res_low else 0.0
        inv_s11[s] = (1.0 / (s11 * one_minus)) if has_res_high else 0.0
        inv_s01[s] = (-(s01 / s00) / (s11 * one_minus)) if (has_res_low and has_res_high) else 0.0
        inv_s10[s] = (-(s10 / s11) / (s00 * one_minus)) if (has_res_low and has_res_high) else 0.0

    axis_fac = AxisFactors(
        substeps=substeps,
        r_int=r_int,
        cp=cp,
        inv_d=inv_d,
        sm_z=sm_z,
        sm_v0=sm_v0,
        sm_vn=sm_vn,
        sm_inv_denom=sm_inv_denom,
        sub_neg=sub_neg,
    )
    return ReservoirAxisFactors(
        axis=axis_fac,
        res_z_low=res_z_low,
        res_z_high=res_z_high,
        inv_s00=inv_s00,
        inv_s01=inv_s01,
        inv_s10=inv_s10,
        inv_s11=inv_s11,
    )


# ------------------------------------------------------------------ 1D & 3D ADI Crank-Nicolson


def thomas_solve_last_axis(rhs, cp, inv_d, sub_neg, *, xp):
    """Solve tridiagonal systems along axis -1 of rhs [S_g, B1, B2, n].

    Uses identical forward/backward sweeps in NumPy and JAX (`lax.scan`) so host and
    device agree bit-for-bit without unrolling compilation overhead on large grids.
    """
    n = rhs.shape[-1]
    if n == 1:
        return rhs * inv_d[:, None, None, :]

    if xp is np:
        y = np.empty_like(rhs)
        y[..., 0] = rhs[..., 0] * inv_d[:, None, None, 0]
        sn = sub_neg[:, None, None]
        for j in range(1, n):
            y[..., j] = (rhs[..., j] + sn * y[..., j - 1]) * inv_d[:, None, None, j]
        x = np.empty_like(rhs)
        x[..., n - 1] = y[..., n - 1]
        for j in range(n - 2, -1, -1):
            x[..., j] = y[..., j] - cp[:, None, None, j] * x[..., j + 1]
        return x

    import jax

    # Move active axis to 0: [n, S_g, B1, B2]
    rhs_t = xp.moveaxis(rhs, -1, 0)
    inv_d_t = xp.moveaxis(inv_d, -1, 0)[:, :, None, None]
    cp_t = xp.moveaxis(cp, -1, 0)[:, :, None, None]
    sn = sub_neg[:, None, None]

    y0 = rhs_t[0] * inv_d_t[0]

    def fwd_step(y_prev, xs):
        rj, inv_dj = xs
        yj = (rj + sn * y_prev) * inv_dj
        return yj, yj

    _, y_rest = jax.lax.scan(fwd_step, y0, (rhs_t[1:], inv_d_t[1:]))
    y_t = xp.concatenate((y0[None, ...], y_rest), axis=0)

    xn = y_t[-1]

    def bwd_step(x_next, xs):
        yj, cpj = xs
        xj = yj - cpj * x_next
        return xj, xj

    _, x_rev = jax.lax.scan(bwd_step, xn, (y_t[:-1][::-1], cp_t[::-1]))
    x_t = xp.concatenate((x_rev[::-1], xn[None, ...]), axis=0)
    return xp.moveaxis(x_t, 0, -1)


def _diffusion_1d_cn_substep(
    arr,
    r_int,
    bc_low,
    bc_high,
    c_low,
    c_high,
    cp,
    inv_d,
    sm_z,
    sm_v0,
    sm_vn,
    sm_inv_denom,
    sub_neg,
    voxel_volume_pL,
    temperature_K,
    *,
    xp,
):
    """One exact 1D Crank-Nicolson substep BE(sigma) o EE(sigma) along axis -1 of
    arr [S_g, B1, B2, n].

    Returns (arr_new, q_diff_s [S_g], bc_src_s [S_g], bc_sink_s [S_g], bc_work_s [S_g],
    mag_diff_s [S_g], ok_scalar_bool).
    """
    n = arr.shape[-1]
    rt = 1e-3 * R * temperature_K
    v_vox = voxel_volume_pL
    r = r_int[:, None, None, None]  # [S_g, 1, 1, 1]
    c_l = c_low[:, None, None, None]  # [S_g, 1, 1, 1]
    c_h = c_high[:, None, None, None]  # [S_g, 1, 1, 1]

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    r_bc_l = xp.where(has_dir_low, 2.0 * r, 0.0)
    r_bc_h = xp.where(has_dir_high, 2.0 * r, 0.0)

    c0 = arr / v_vox

    # -------------------- 1. Explicit half-sweep EE(sigma) --------------------
    m_low_ee = xp.where(has_dir_low, r_bc_l * (v_vox * c_l - arr[..., :1]), 0.0)
    m_high_ee = xp.where(has_dir_high, r_bc_h * (v_vox * c_h - arr[..., -1:]), 0.0)

    if n == 1:
        arr_star = arr + m_low_ee + m_high_ee
        c_star = arr_star / v_vox
        w_self = 1.0 - r_bc_l - r_bc_h
        q_ee_vox = c_star * (
            w_self * phi_ratio(c0, c_star, xp=xp)
            + r_bc_l * phi_ratio(c_l, c_star, xp=xp)
            + r_bc_h * phi_ratio(c_h, c_star, xp=xp)
        )
    else:
        m_int_ee = r * (arr[..., :-1] - arr[..., 1:])
        m_wrap_ee = xp.where(is_periodic, r * (arr[..., -1:] - arr[..., :1]), 0.0)
        d0 = -m_int_ee[..., :1] + m_wrap_ee + m_low_ee
        dn = m_int_ee[..., -1:] - m_wrap_ee + m_high_ee
        if n == 2:
            delta_ee = xp.concatenate((d0, dn), axis=-1)
        else:
            d_mid = m_int_ee[..., :-1] - m_int_ee[..., 1:]
            delta_ee = xp.concatenate((d0, d_mid, dn), axis=-1)
        arr_star = arr + delta_ee
        c_star = arr_star / v_vox

        c_left_0 = xp.where(is_periodic, c0[..., -1:], xp.where(has_dir_low, c_l, c0[..., :1]))
        c_left = xp.concatenate((c_left_0, c0[..., :-1]), axis=-1)
        c_right_n = xp.where(is_periodic, c0[..., :1], xp.where(has_dir_high, c_h, c0[..., -1:]))
        c_right = xp.concatenate((c0[..., 1:], c_right_n), axis=-1)

        idx_line = xp.arange(n)[None, None, None, :]
        w_left = xp.where(idx_line == 0, xp.where(is_periodic, r, r_bc_l), r)
        w_right = xp.where(idx_line == (n - 1), xp.where(is_periodic, r, r_bc_h), r)
        w_self = 1.0 - w_left - w_right
        q_ee_vox = c_star * (
            w_self * phi_ratio(c0, c_star, xp=xp)
            + w_left * phi_ratio(c_left, c_star, xp=xp)
            + w_right * phi_ratio(c_right, c_star, xp=xp)
        )

    q_ee_bc = xp.where(has_dir_low, r_bc_l * c_l * phi_ratio(c0[..., :1], c_l, xp=xp), 0.0) + xp.where(
        has_dir_high, r_bc_h * c_h * phi_ratio(c0[..., -1:], c_h, xp=xp), 0.0
    )
    q_ee_s = rt * v_vox * (xp.sum(q_ee_vox, axis=(1, 2, 3)) + xp.sum(q_ee_bc, axis=(1, 2, 3)))

    # -------------------- 2. Implicit half-sweep BE(sigma) --------------------
    rhs_low = xp.where(has_dir_low, r_bc_l * v_vox * c_l, 0.0)
    rhs_high = xp.where(has_dir_high, r_bc_h * v_vox * c_h, 0.0)
    if n == 1:
        rhs = arr_star + rhs_low + rhs_high
    else:
        idx_line = xp.arange(n)[None, None, None, :]
        rhs = arr_star + xp.where(idx_line == 0, rhs_low, 0.0) + xp.where(idx_line == (n - 1), rhs_high, 0.0)

    y = thomas_solve_last_axis(rhs, cp, inv_d, sub_neg, xp=xp)
    if n >= 3:
        v_dot_y = sm_v0[:, None, None] * y[..., 0] + sm_vn[:, None, None] * y[..., -1]
        corr = (v_dot_y * sm_inv_denom[:, None, None])[..., None] * sm_z[:, None, None, :]
        arr1 = xp.where(is_periodic, y - corr, y)
    else:
        arr1 = y

    # D266 single-expression flux reconstruction from arr1
    c1 = arr1 / v_vox
    m_low_be = xp.where(has_dir_low, r_bc_l * (v_vox * c_l - arr1[..., :1]), 0.0)
    m_high_be = xp.where(has_dir_high, r_bc_h * (v_vox * c_h - arr1[..., -1:]), 0.0)
    if n == 1:
        arr_new = arr_star + m_low_be + m_high_be
        q_rate_int = xp.zeros((arr.shape[0],), dtype=xp.float64)
    else:
        m_int_be = r * (arr1[..., :-1] - arr1[..., 1:])
        m_wrap_be = xp.where(is_periodic, r * (arr1[..., -1:] - arr1[..., :1]), 0.0)
        d0_be = -m_int_be[..., :1] + m_wrap_be + m_low_be
        dn_be = m_int_be[..., -1:] - m_wrap_be + m_high_be
        if n == 2:
            delta_be = xp.concatenate((d0_be, dn_be), axis=-1)
        else:
            d_mid_be = m_int_be[..., :-1] - m_int_be[..., 1:]
            delta_be = xp.concatenate((d0_be, d_mid_be, dn_be), axis=-1)
        arr_new = arr_star + delta_be
        q_rate_int = rt * v_vox * (
            r_int * xp.sum(rate_heat_pair(c1[..., :-1], c1[..., 1:], xp=xp), axis=(1, 2, 3))
            + xp.where(
                is_periodic,
                r_int * xp.sum(rate_heat_pair(c1[..., -1:], c1[..., :1], xp=xp), axis=(1, 2, 3)),
                0.0,
            )
        )

    q_rate_bc = rt * v_vox * (
        xp.where(
            has_dir_low,
            2.0 * r_int * xp.sum(rate_heat_pair(c_l, c1[..., :1], xp=xp), axis=(1, 2, 3)),
            0.0,
        )
        + xp.where(
            has_dir_high,
            2.0 * r_int * xp.sum(rate_heat_pair(c_h, c1[..., -1:], xp=xp), axis=(1, 2, 3)),
            0.0,
        )
    )
    q_breg = rt * v_vox * xp.sum(c1 * phi_ratio(c_star, c1, xp=xp), axis=(1, 2, 3))
    q_tot_s = q_ee_s + q_rate_int + q_rate_bc + q_breg

    # Boundary source, sink, and work (EE + BE)
    m_low_tot = m_low_ee + m_low_be
    m_high_tot = m_high_ee + m_high_be
    bc_src_s = xp.sum(xp.maximum(m_low_tot, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(m_high_tot, 0.0), axis=(1, 2, 3)
    )
    bc_sink_s = xp.sum(xp.maximum(-m_low_tot, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(-m_high_tot, 0.0), axis=(1, 2, 3)
    )
    safe_cl = xp.where(has_dir_low & (c_low > 0.0), c_low, 1.0)
    safe_ch = xp.where(has_dir_high & (c_high > 0.0), c_high, 1.0)
    w_low_s = xp.where(has_dir_low, rt * xp.log(safe_cl) * xp.sum(m_low_tot, axis=(1, 2, 3)), 0.0)
    w_high_s = xp.where(has_dir_high, rt * xp.log(safe_ch) * xp.sum(m_high_tot, axis=(1, 2, 3)), 0.0)
    bc_work_s = w_low_s + w_high_s

    mag_diff_s = xp.abs(q_ee_s) + xp.abs(q_rate_int) + xp.abs(q_rate_bc) + xp.abs(q_breg) + xp.abs(
        w_low_s
    ) + xp.abs(w_high_s)

    # Validity: positivity, finiteness, Thomas reconstruction bound, non-negative heat floor
    recon_err = xp.max(xp.abs(arr_new - arr1))
    arr1_scale = xp.maximum(xp.max(xp.abs(arr1)), 1e-300)
    recon_ok = recon_err <= THOMAS_RECON_ULPS * np.finfo(float).eps * arr1_scale
    pos_ok = (
        xp.all(xp.isfinite(arr_star) & (arr_star > 0.0))
        & xp.all(xp.isfinite(arr1) & (arr1 > 0.0))
        & xp.all(xp.isfinite(arr_new) & (arr_new > 0.0))
    )
    heat_ok = xp.all(xp.isfinite(q_tot_s) & (q_tot_s >= -HEAT_FLOOR_PJ)) & xp.all(
        xp.isfinite(bc_work_s) & xp.isfinite(bc_src_s) & xp.isfinite(bc_sink_s)
    )
    ok = pos_ok & recon_ok & heat_ok
    return arr_new, q_tot_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s, ok


def _run_axis_sweep(
    grid,
    axis: int,
    substeps,
    r_int,
    bc_low,
    bc_high,
    c_low,
    c_high,
    cp,
    inv_d,
    sm_z,
    sm_v0,
    sm_vn,
    sm_inv_denom,
    sub_neg,
    voxel_volume_pL,
    temperature_K,
    *,
    xp,
):
    """Run `substeps` consecutive 1D ADI-CN sweeps along `axis` (1=z, 2=y, 3=x)."""
    s_g = grid.shape[0]
    arr = grid if axis == 3 else xp.moveaxis(grid, axis, -1)
    z_s = xp.zeros((s_g,), dtype=xp.float64)

    def one(carry):
        cur, q, src, sink, work, mag, ok = carry
        nxt, dq, dsrc, dsink, dwork, dmag, step_ok = _diffusion_1d_cn_substep(
            cur,
            r_int,
            bc_low,
            bc_high,
            c_low,
            c_high,
            cp,
            inv_d,
            sm_z,
            sm_v0,
            sm_vn,
            sm_inv_denom,
            sub_neg,
            voxel_volume_pL,
            temperature_K,
            xp=xp,
        )
        return (nxt, q + dq, src + dsrc, sink + dsink, work + dwork, mag + dmag, ok & step_ok)

    init = (arr, z_s, z_s, z_s, z_s, z_s, xp.asarray(True))
    if xp is np:
        carry = init
        for _ in range(int(substeps)):
            carry = one(carry)
    else:
        import jax

        carry = jax.lax.fori_loop(0, substeps, lambda _, c: one(c), init)

    arr_out, q_s, src_s, sink_s, work_s, mag_s, ok = carry
    grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
    return grid_out, q_s, src_s, sink_s, work_s, mag_s, ok


def adi_cn_3d_step(grid, p, temperature_K, *, xp):
    """Strang-split 3D ADI Crank-Nicolson diffusion step over dt_exch:
        X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2).

    `grid` has shape [S_g, Nz, Ny, Nx].
    Returns (grid_new, q_diff_s [S_g], bc_src_s [S_g], bc_sink_s [S_g], bc_work_s [S_g],
    mag_diff_s [S_g], ok_scalar_bool).
    """
    s_g = grid.shape[0]
    v_vox = p.field_voxel_volume_pL
    q_tot = xp.zeros((s_g,), dtype=xp.float64)
    src_tot = xp.zeros((s_g,), dtype=xp.float64)
    sink_tot = xp.zeros((s_g,), dtype=xp.float64)
    work_tot = xp.zeros((s_g,), dtype=xp.float64)
    mag_tot = xp.zeros((s_g,), dtype=xp.float64)
    ok_tot = xp.asarray(True)
    cur = grid

    # Palindrome: (axis_index_in_grid, dim_index_in_xyz, factor_prefix)
    # grid axes: 1=z (dim 2), 2=y (dim 1), 3=x (dim 0)
    sweeps = (
        (3, 0, "x"),
        (2, 1, "y"),
        (1, 2, "z"),
        (2, 1, "y"),
        (3, 0, "x"),
    )
    for grid_ax, dim_idx, tag in sweeps:
        cur, dq, dsrc, dsink, dwork, dmag, ok = _run_axis_sweep(
            cur,
            grid_ax,
            p.field_substeps_xyz[dim_idx],
            p.field_r_xyz[:, dim_idx],
            p.field_bc_kind[dim_idx, 0],
            p.field_bc_kind[dim_idx, 1],
            p.field_bc_dirichlet_mM[:, dim_idx, 0],
            p.field_bc_dirichlet_mM[:, dim_idx, 1],
            getattr(p, f"field_thomas_{tag}_cp"),
            getattr(p, f"field_thomas_{tag}_inv_d"),
            getattr(p, f"field_thomas_{tag}_sm_z"),
            getattr(p, f"field_thomas_{tag}_sm_v0"),
            getattr(p, f"field_thomas_{tag}_sm_vn"),
            getattr(p, f"field_thomas_{tag}_sm_inv_denom"),
            getattr(p, f"field_thomas_{tag}_sub_neg"),
            v_vox,
            temperature_K,
            xp=xp,
        )
        q_tot = q_tot + dq
        src_tot = src_tot + dsrc
        sink_tot = sink_tot + dsink
        work_tot = work_tot + dwork
        mag_tot = mag_tot + dmag
        ok_tot = ok_tot & ok

    return cur, q_tot, src_tot, sink_tot, work_tot, mag_tot, ok_tot


# ------------------------------------------------------------------ Phase 2c face-flux readouts & finite reservoirs


def _assemble_face_flux_1d(m_int, m_wrap, m_low, m_high, n: int, *, xp):
    """Assemble exact signed 1D face transfers `[S, B1, B2, n + 1]` (fmol), positive in the
    +d axis direction, satisfying `f[..., :-1] - f[..., 1:] == _divergence_1d(...)` identically."""
    f_low = m_wrap + m_low
    f_high = m_wrap - m_high
    if n == 1:
        return xp.concatenate((f_low, f_high), axis=-1)
    return xp.concatenate((f_low, m_int, f_high), axis=-1)


def _diffusion_1d_cn_substep_phase2c(
    arr,
    n_res_ref_low,
    dn_res_low,
    n_res_ref_high,
    dn_res_high,
    v_res_low,
    v_res_high,
    r_int,
    bc_low,
    bc_high,
    c_low,
    c_high,
    cp,
    inv_d,
    sm_z,
    sm_v0,
    sm_vn,
    sm_inv_denom,
    sub_neg,
    res_z_low,
    res_z_high,
    inv_s00,
    inv_s01,
    inv_s10,
    inv_s11,
    voxel_volume_pL,
    temperature_K,
    *,
    has_reservoirs: bool,
    face_flux_readout: str,
    xp,
):
    """One exact 1D Crank-Nicolson substep BE(sigma) o EE(sigma) along axis -1 of
    `arr [S_g, B1, B2, n]`, supporting opt-in `finite_reservoir` boundary faces (increment-form
    conserved inventory `dn_res = N_res - N_res_ref`, exact EE convex mixing + host-precomputed
    Rank-2 Schur BE solve) and opt-in signed face-transfer readouts (`"none"`, `"axis_totals"`,
    or `"full_faces"`).

    Returns `(arr_new, dn_res_low_new, dn_res_high_new, q_tot_s, bc_src_s, bc_sink_s, bc_work_s,
    mag_diff_s, face_flux_or_none, ok_scalar_bool)`.
    """
    n = arr.shape[-1]
    rt = 1e-3 * R * temperature_K
    v_vox = voxel_volume_pL
    r = r_int[:, None, None, None]  # [S_g, 1, 1, 1]
    c_l = c_low[:, None, None, None]  # [S_g, 1, 1, 1]
    c_h = c_high[:, None, None, None]  # [S_g, 1, 1, 1]

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    if has_reservoirs:
        has_res_low = bc_low == BC_FINITE_RESERVOIR
        has_res_high = bc_high == BC_FINITE_RESERVOIR
        has_ext_low = has_dir_low | has_res_low
        has_ext_high = has_dir_high | has_res_high
        n_res_l0 = n_res_ref_low + dn_res_low
        n_res_h0 = n_res_ref_high + dn_res_high
        res_in_ok = xp.where(
            has_res_low,
            xp.all(
                xp.isfinite(n_res_ref_low)
                & (n_res_ref_low > 0.0)
                & xp.isfinite(dn_res_low)
                & xp.isfinite(n_res_l0)
                & (n_res_l0 > 0.0)
            )
            & xp.isfinite(v_res_low)
            & (v_res_low > 0.0),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(
                xp.isfinite(n_res_ref_high)
                & (n_res_ref_high > 0.0)
                & xp.isfinite(dn_res_high)
                & xp.isfinite(n_res_h0)
                & (n_res_h0 > 0.0)
            )
            & xp.isfinite(v_res_high)
            & (v_res_high > 0.0),
            True,
        )
        safe_v_res_l = xp.where(has_res_low & xp.isfinite(v_res_low) & (v_res_low > 0.0), v_res_low, 1.0)
        safe_v_res_h = xp.where(has_res_high & xp.isfinite(v_res_high) & (v_res_high > 0.0), v_res_high, 1.0)
        safe_n_res_l0 = xp.where(
            has_res_low & xp.isfinite(n_res_l0) & (n_res_l0 > 0.0), n_res_l0, 1.0
        )
        safe_n_res_h0 = xp.where(
            has_res_high & xp.isfinite(n_res_h0) & (n_res_h0 > 0.0), n_res_h0, 1.0
        )
        c_res_l0 = safe_n_res_l0 / safe_v_res_l
        c_res_h0 = safe_n_res_h0 / safe_v_res_h
        c_ext_l0 = xp.where(has_res_low, c_res_l0[:, None, None, None], c_l)
        c_ext_h0 = xp.where(has_res_high, c_res_h0[:, None, None, None], c_h)
    else:
        has_res_low = False
        has_res_high = False
        has_ext_low = has_dir_low
        has_ext_high = has_dir_high
        res_in_ok = xp.asarray(True)
        c_ext_l0 = c_l
        c_ext_h0 = c_h

    r_bc_l = xp.where(has_ext_low, 2.0 * r, 0.0)
    r_bc_h = xp.where(has_ext_high, 2.0 * r, 0.0)

    c0 = arr / v_vox

    # -------------------- 1. Explicit half-sweep EE(sigma) --------------------
    m_low_ee = xp.where(has_ext_low, r_bc_l * (v_vox * c_ext_l0 - arr[..., :1]), 0.0)
    m_high_ee = xp.where(has_ext_high, r_bc_h * (v_vox * c_ext_h0 - arr[..., -1:]), 0.0)

    if n == 1:
        arr_star = arr + m_low_ee + m_high_ee
        c_star = arr_star / v_vox
        w_self = 1.0 - r_bc_l - r_bc_h
        if has_reservoirs:
            huge_q = (c_star < c0 * 1e-50) | (c_star < c_ext_l0 * 1e-50) | (c_star < c_ext_h0 * 1e-50)
            cs_std = xp.where(huge_q, 1.0, c_star)
            q_ee_vox_std = cs_std * (
                xp.maximum(0.0, w_self) * phi_ratio(xp.where(huge_q, 1.0, c0), cs_std, xp=xp)
                + r_bc_l * phi_ratio(xp.where(huge_q, 1.0, c_ext_l0), cs_std, xp=xp)
                + r_bc_h * phi_ratio(xp.where(huge_q, 1.0, c_ext_h0), cs_std, xp=xp)
            )
            q_ee_vox_huge = (
                xp.maximum(0.0, w_self) * _n_dst_phi_ratio(c0, c_star, xp=xp)
                + r_bc_l * _n_dst_phi_ratio(c_ext_l0, c_star, xp=xp)
                + r_bc_h * _n_dst_phi_ratio(c_ext_h0, c_star, xp=xp)
            )
            q_ee_vox = xp.where(huge_q, q_ee_vox_huge, q_ee_vox_std)
        else:
            q_ee_vox = c_star * (
                w_self * phi_ratio(c0, c_star, xp=xp)
                + r_bc_l * phi_ratio(c_l, c_star, xp=xp)
                + r_bc_h * phi_ratio(c_h, c_star, xp=xp)
            )
        m_int_ee = None
        m_wrap_ee = xp.zeros_like(m_low_ee)
    else:
        m_int_ee = r * (arr[..., :-1] - arr[..., 1:])
        m_wrap_ee = xp.where(is_periodic, r * (arr[..., -1:] - arr[..., :1]), 0.0)
        d0 = -m_int_ee[..., :1] + m_wrap_ee + m_low_ee
        dn = m_int_ee[..., -1:] - m_wrap_ee + m_high_ee
        if n == 2:
            delta_ee = xp.concatenate((d0, dn), axis=-1)
        else:
            d_mid = m_int_ee[..., :-1] - m_int_ee[..., 1:]
            delta_ee = xp.concatenate((d0, d_mid, dn), axis=-1)
        arr_star = arr + delta_ee
        c_star = arr_star / v_vox

        c_left_0 = xp.where(is_periodic, c0[..., -1:], xp.where(has_ext_low, c_ext_l0, c0[..., :1]))
        c_left = xp.concatenate((c_left_0, c0[..., :-1]), axis=-1)
        c_right_n = xp.where(is_periodic, c0[..., :1], xp.where(has_ext_high, c_ext_h0, c0[..., -1:]))
        c_right = xp.concatenate((c0[..., 1:], c_right_n), axis=-1)

        idx_line = xp.arange(n)[None, None, None, :]
        w_left = xp.where(idx_line == 0, xp.where(is_periodic, r, r_bc_l), r)
        w_right = xp.where(idx_line == (n - 1), xp.where(is_periodic, r, r_bc_h), r)
        w_self = 1.0 - w_left - w_right
        if has_reservoirs:
            huge_q = (c_star < c0 * 1e-50) | (c_star < c_left * 1e-50) | (c_star < c_right * 1e-50)
            cs_std = xp.where(huge_q, 1.0, c_star)
            q_ee_vox_std = cs_std * (
                xp.maximum(0.0, w_self) * phi_ratio(xp.where(huge_q, 1.0, c0), cs_std, xp=xp)
                + w_left * phi_ratio(xp.where(huge_q, 1.0, c_left), cs_std, xp=xp)
                + w_right * phi_ratio(xp.where(huge_q, 1.0, c_right), cs_std, xp=xp)
            )
            q_ee_vox_huge = (
                xp.maximum(0.0, w_self) * _n_dst_phi_ratio(c0, c_star, xp=xp)
                + w_left * _n_dst_phi_ratio(c_left, c_star, xp=xp)
                + w_right * _n_dst_phi_ratio(c_right, c_star, xp=xp)
            )
            q_ee_vox = xp.where(huge_q, q_ee_vox_huge, q_ee_vox_std)
        else:
            q_ee_vox = c_star * (
                w_self * phi_ratio(c0, c_star, xp=xp)
                + w_left * phi_ratio(c_left, c_star, xp=xp)
                + w_right * phi_ratio(c_right, c_star, xp=xp)
            )

    w_self_ok = xp.all(xp.isfinite(w_self) & (w_self >= 0.0))
    if has_reservoirs:
        q_ee_bc = xp.where(has_dir_low, r_bc_l * _n_dst_phi_ratio(c0[..., :1], c_l, xp=xp), 0.0) + xp.where(
            has_dir_high, r_bc_h * _n_dst_phi_ratio(c0[..., -1:], c_h, xp=xp), 0.0
        )
    else:
        q_ee_bc = xp.where(has_dir_low, r_bc_l * c_l * phi_ratio(c0[..., :1], c_l, xp=xp), 0.0) + xp.where(
            has_dir_high, r_bc_h * c_h * phi_ratio(c0[..., -1:], c_h, xp=xp), 0.0
        )
    q_ee_s = rt * v_vox * (xp.sum(q_ee_vox, axis=(1, 2, 3)) + xp.sum(q_ee_bc, axis=(1, 2, 3)))

    if has_reservoirs:
        m_face = float(arr.shape[1] * arr.shape[2])
        r_res_l = xp.where(has_res_low, (m_face * v_vox / safe_v_res_l) * (2.0 * r_int), 0.0)
        r_res_h = xp.where(has_res_high, (m_face * v_vox / safe_v_res_h) * (2.0 * r_int), 0.0)
        cfl_res_ok = xp.all(
            xp.where(has_res_low, xp.isfinite(r_res_l) & (r_res_l >= 0.0) & (r_res_l <= 1.0), True)
        ) & xp.all(
            xp.where(has_res_high, xp.isfinite(r_res_h) & (r_res_h >= 0.0) & (r_res_h <= 1.0), True)
        )
        dm_l_ee = xp.sum(m_low_ee, axis=(1, 2, 3))
        dm_h_ee = xp.sum(m_high_ee, axis=(1, 2, 3))
        dn_res_l_star = xp.where(has_res_low, dn_res_low - dm_l_ee, dn_res_low)
        dn_res_h_star = xp.where(has_res_high, dn_res_high - dm_h_ee, dn_res_high)
        n_res_l_star = n_res_ref_low + dn_res_l_star
        n_res_h_star = n_res_ref_high + dn_res_h_star
        res_star_ok = xp.where(
            has_res_low,
            xp.all(xp.isfinite(dn_res_l_star) & xp.isfinite(n_res_l_star) & (n_res_l_star > 0.0)),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(xp.isfinite(dn_res_h_star) & xp.isfinite(n_res_h_star) & (n_res_h_star > 0.0)),
            True,
        )
        safe_n_res_l_star = xp.where(
            has_res_low & xp.isfinite(n_res_l_star) & (n_res_l_star > 0.0), n_res_l_star, 1.0
        )
        safe_n_res_h_star = xp.where(
            has_res_high & xp.isfinite(n_res_h_star) & (n_res_h_star > 0.0), n_res_h_star, 1.0
        )
        c_res_l_star = safe_n_res_l_star / safe_v_res_l
        c_res_h_star = safe_n_res_h_star / safe_v_res_h
        w_res_self_l = xp.maximum(0.0, 1.0 - r_res_l)
        w_res_self_h = xp.maximum(0.0, 1.0 - r_res_h)
        q_ee_res_l = xp.where(
            has_res_low,
            rt
            * (
                w_res_self_l * _n_dst_phi_delta(safe_n_res_l0, safe_n_res_l_star, dm_l_ee, xp=xp)
                + 2.0
                * r_int
                * v_vox
                * xp.sum(_n_dst_phi_ratio(c0[..., :1], c_res_l_star[:, None, None, None], xp=xp), axis=(1, 2, 3))
            ),
            0.0,
        )
        q_ee_res_h = xp.where(
            has_res_high,
            rt
            * (
                w_res_self_h * _n_dst_phi_delta(safe_n_res_h0, safe_n_res_h_star, dm_h_ee, xp=xp)
                + 2.0
                * r_int
                * v_vox
                * xp.sum(_n_dst_phi_ratio(c0[..., -1:], c_res_h_star[:, None, None, None], xp=xp), axis=(1, 2, 3))
            ),
            0.0,
        )
        q_ee_s = q_ee_s + q_ee_res_l + q_ee_res_h
    else:
        cfl_res_ok = xp.asarray(True)
        res_star_ok = xp.asarray(True)

    # -------------------- 2. Implicit half-sweep BE(sigma) --------------------
    rhs_low = xp.where(has_dir_low, r_bc_l * v_vox * c_l, 0.0)
    rhs_high = xp.where(has_dir_high, r_bc_h * v_vox * c_h, 0.0)
    if n == 1:
        rhs = arr_star + rhs_low + rhs_high
    else:
        idx_line = xp.arange(n)[None, None, None, :]
        rhs = arr_star + xp.where(idx_line == 0, rhs_low, 0.0) + xp.where(idx_line == (n - 1), rhs_high, 0.0)

    y = thomas_solve_last_axis(rhs, cp, inv_d, sub_neg, xp=xp)
    if n >= 3:
        v_dot_y = sm_v0[:, None, None] * y[..., 0] + sm_vn[:, None, None] * y[..., -1]
        corr = (v_dot_y * sm_inv_denom[:, None, None])[..., None] * sm_z[:, None, None, :]
        y_base = xp.where(is_periodic, y - corr, y)
    else:
        y_base = y

    if has_reservoirs:
        b_l = xp.where(
            has_res_low, safe_n_res_l_star + 2.0 * r_int * xp.sum(y_base[..., 0], axis=(1, 2)), 0.0
        )
        b_h = xp.where(
            has_res_high, safe_n_res_h_star + 2.0 * r_int * xp.sum(y_base[..., -1], axis=(1, 2)), 0.0
        )
        u_l = inv_s00 * b_l + inv_s01 * b_h  # [S_g], == v_vox * c_res_l1
        u_h = inv_s10 * b_l + inv_s11 * b_h  # [S_g], == v_vox * c_res_h1
        arr1 = (
            y_base
            + xp.where(has_res_low, u_l[:, None, None, None] * res_z_low[:, None, None, :], 0.0)
            + xp.where(has_res_high, u_h[:, None, None, None] * res_z_high[:, None, None, :], 0.0)
        )
        c_res_l1 = xp.where(has_res_low, u_l / v_vox, 1.0)
        c_res_h1 = xp.where(has_res_high, u_h / v_vox, 1.0)
        c_ext_l1 = xp.where(has_res_low, c_res_l1[:, None, None, None], c_l)
        c_ext_h1 = xp.where(has_res_high, c_res_h1[:, None, None, None], c_h)
    else:
        arr1 = y_base
        c_ext_l1 = c_l
        c_ext_h1 = c_h

    # D266 single-expression flux reconstruction from arr1 (and c_res_*1)
    c1 = arr1 / v_vox
    m_low_be = xp.where(has_ext_low, r_bc_l * (v_vox * c_ext_l1 - arr1[..., :1]), 0.0)
    m_high_be = xp.where(has_ext_high, r_bc_h * (v_vox * c_ext_h1 - arr1[..., -1:]), 0.0)
    if n == 1:
        arr_new = arr_star + m_low_be + m_high_be
        q_rate_int = xp.zeros((arr.shape[0],), dtype=xp.float64)
        m_int_be = None
        m_wrap_be = xp.zeros_like(m_low_be)
    else:
        m_int_be = r * (arr1[..., :-1] - arr1[..., 1:])
        m_wrap_be = xp.where(is_periodic, r * (arr1[..., -1:] - arr1[..., :1]), 0.0)
        d0_be = -m_int_be[..., :1] + m_wrap_be + m_low_be
        dn_be = m_int_be[..., -1:] - m_wrap_be + m_high_be
        if n == 2:
            delta_be = xp.concatenate((d0_be, dn_be), axis=-1)
        else:
            d_mid_be = m_int_be[..., :-1] - m_int_be[..., 1:]
            delta_be = xp.concatenate((d0_be, d_mid_be, dn_be), axis=-1)
        arr_new = arr_star + delta_be
        _pair = _rate_heat_pair_guarded if has_reservoirs else rate_heat_pair
        q_rate_int = rt * v_vox * (
            r_int * xp.sum(_pair(c1[..., :-1], c1[..., 1:], xp=xp), axis=(1, 2, 3))
            + xp.where(
                is_periodic,
                r_int * xp.sum(_pair(c1[..., -1:], c1[..., :1], xp=xp), axis=(1, 2, 3)),
                0.0,
            )
        )

    _pair_bc = _rate_heat_pair_guarded if has_reservoirs else rate_heat_pair
    q_rate_bc = rt * v_vox * (
        xp.where(
            has_ext_low,
            2.0 * r_int * xp.sum(_pair_bc(c_ext_l1, c1[..., :1], xp=xp), axis=(1, 2, 3)),
            0.0,
        )
        + xp.where(
            has_ext_high,
            2.0 * r_int * xp.sum(_pair_bc(c_ext_h1, c1[..., -1:], xp=xp), axis=(1, 2, 3)),
            0.0,
        )
    )
    if has_reservoirs:
        q_breg = rt * v_vox * xp.sum(_n_dst_phi_ratio(c_star, c1, xp=xp), axis=(1, 2, 3))
    else:
        q_breg = rt * v_vox * xp.sum(c1 * phi_ratio(c_star, c1, xp=xp), axis=(1, 2, 3))

    if has_reservoirs:
        dm_l_be = xp.sum(m_low_be, axis=(1, 2, 3))
        dm_h_be = xp.sum(m_high_be, axis=(1, 2, 3))
        dn_res_l_new = xp.where(has_res_low, dn_res_l_star - dm_l_be, dn_res_low)
        dn_res_h_new = xp.where(has_res_high, dn_res_h_star - dm_h_be, dn_res_high)
        n_res_l_new = n_res_ref_low + dn_res_l_new
        n_res_h_new = n_res_ref_high + dn_res_h_new
        n_res_l1 = safe_v_res_l * c_res_l1
        n_res_h1 = safe_v_res_h * c_res_h1
        safe_n_res_l_new = xp.where(
            has_res_low & xp.isfinite(n_res_l_new) & (n_res_l_new > 0.0), n_res_l_new, 1.0
        )
        safe_n_res_h_new = xp.where(
            has_res_high & xp.isfinite(n_res_h_new) & (n_res_h_new > 0.0), n_res_h_new, 1.0
        )
        q_breg_res = rt * (
            xp.where(
                has_res_low,
                _n_dst_phi_delta(safe_n_res_l_star, safe_n_res_l_new, dm_l_be, xp=xp),
                0.0,
            )
            + xp.where(
                has_res_high,
                _n_dst_phi_delta(safe_n_res_h_star, safe_n_res_h_new, dm_h_be, xp=xp),
                0.0,
            )
        )
        q_breg = q_breg + q_breg_res
        recon_res_ok = xp.where(
            has_res_low,
            xp.all(
                xp.abs((safe_n_res_l_star - dm_l_be) - n_res_l1)
                <= THOMAS_RECON_ULPS
                * np.finfo(float).eps
                * xp.maximum(xp.maximum(xp.abs(n_res_l1), xp.abs(safe_n_res_l_star)), 1e-300)
            ),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(
                xp.abs((safe_n_res_h_star - dm_h_be) - n_res_h1)
                <= THOMAS_RECON_ULPS
                * np.finfo(float).eps
                * xp.maximum(xp.maximum(xp.abs(n_res_h1), xp.abs(safe_n_res_h_star)), 1e-300)
            ),
            True,
        )
        res_pos_ok = xp.where(
            has_res_low,
            xp.all(
                xp.isfinite(dn_res_l_new)
                & xp.isfinite(n_res_l1)
                & (n_res_l1 > 0.0)
                & xp.isfinite(n_res_l_new)
                & (n_res_l_new > 0.0)
            ),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(
                xp.isfinite(dn_res_h_new)
                & xp.isfinite(n_res_h1)
                & (n_res_h1 > 0.0)
                & xp.isfinite(n_res_h_new)
                & (n_res_h_new > 0.0)
            ),
            True,
        )
    else:
        dn_res_l_new = dn_res_low
        dn_res_h_new = dn_res_high
        recon_res_ok = xp.asarray(True)
        res_pos_ok = xp.asarray(True)

    q_tot_s = q_ee_s + q_rate_int + q_rate_bc + q_breg

    # Boundary source, sink, and work strictly on Dirichlet faces (W_bc == 0 on finite_reservoir faces)
    m_low_dir = xp.where(has_dir_low, m_low_ee + m_low_be, 0.0)
    m_high_dir = xp.where(has_dir_high, m_high_ee + m_high_be, 0.0)
    bc_src_s = xp.sum(xp.maximum(m_low_dir, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(m_high_dir, 0.0), axis=(1, 2, 3)
    )
    bc_sink_s = xp.sum(xp.maximum(-m_low_dir, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(-m_high_dir, 0.0), axis=(1, 2, 3)
    )
    safe_cl = xp.where(has_dir_low & (c_low > 0.0), c_low, 1.0)
    safe_ch = xp.where(has_dir_high & (c_high > 0.0), c_high, 1.0)
    w_low_s = xp.where(has_dir_low, rt * xp.log(safe_cl) * xp.sum(m_low_dir, axis=(1, 2, 3)), 0.0)
    w_high_s = xp.where(has_dir_high, rt * xp.log(safe_ch) * xp.sum(m_high_dir, axis=(1, 2, 3)), 0.0)
    bc_work_s = w_low_s + w_high_s

    mag_diff_s = (
        xp.abs(q_ee_s)
        + xp.abs(q_rate_int)
        + xp.abs(q_rate_bc)
        + xp.abs(q_breg)
        + xp.abs(w_low_s)
        + xp.abs(w_high_s)
    )

    if face_flux_readout == FACE_FLUX_NONE:
        face_flux = None
    else:
        f_ee = _assemble_face_flux_1d(m_int_ee, m_wrap_ee, m_low_ee, m_high_ee, n, xp=xp)
        f_be = _assemble_face_flux_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        f_sub = f_ee + f_be
        if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
            face_flux = xp.sum(f_sub, axis=(1, 2))
        else:
            face_flux = f_sub

    recon_err = xp.max(xp.abs(arr_new - arr1))
    arr1_scale = xp.maximum(xp.max(xp.abs(arr1)), 1e-300)
    recon_ok = recon_err <= THOMAS_RECON_ULPS * np.finfo(float).eps * arr1_scale
    pos_ok = (
        xp.all(xp.isfinite(arr_star) & (arr_star > 0.0))
        & xp.all(xp.isfinite(arr1) & (arr1 > 0.0))
        & xp.all(xp.isfinite(arr_new) & (arr_new > 0.0))
    )
    heat_ok = xp.all(xp.isfinite(q_tot_s) & (q_tot_s >= -HEAT_FLOOR_PJ)) & xp.all(
        xp.isfinite(bc_work_s) & xp.isfinite(bc_src_s) & xp.isfinite(bc_sink_s)
    )
    ok = (
        res_in_ok
        & w_self_ok
        & cfl_res_ok
        & res_star_ok
        & pos_ok
        & res_pos_ok
        & recon_ok
        & recon_res_ok
        & heat_ok
    )
    return (
        arr_new,
        dn_res_l_new,
        dn_res_h_new,
        q_tot_s,
        bc_src_s,
        bc_sink_s,
        bc_work_s,
        mag_diff_s,
        face_flux,
        ok,
    )


def _run_axis_sweep_phase2c(
    grid,
    n_res_ref_low,
    dn_res_low,
    n_res_ref_high,
    dn_res_high,
    v_res_low,
    v_res_high,
    axis: int,
    substeps,
    r_int,
    bc_low,
    bc_high,
    c_low,
    c_high,
    cp,
    inv_d,
    sm_z,
    sm_v0,
    sm_vn,
    sm_inv_denom,
    sub_neg,
    res_z_low,
    res_z_high,
    inv_s00,
    inv_s01,
    inv_s10,
    inv_s11,
    voxel_volume_pL,
    temperature_K,
    *,
    has_reservoirs: bool,
    face_flux_readout: str,
    xp,
):
    """Run `substeps` consecutive Phase 2c 1D ADI-CN sweeps along `axis` (1=z, 2=y, 3=x)."""
    s_g = grid.shape[0]
    arr = grid if axis == 3 else xp.moveaxis(grid, axis, -1)
    n = arr.shape[-1]
    z_s = xp.zeros((s_g,), dtype=xp.float64)
    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        flux_init = xp.zeros((s_g, n + 1), dtype=xp.float64)
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        flux_init = xp.zeros((s_g, arr.shape[1], arr.shape[2], n + 1), dtype=xp.float64)
    else:
        flux_init = xp.zeros((0,), dtype=xp.float64)

    def one(carry):
        cur, drl, drh, q, src, sink, work, mag, flx, ok = carry
        nxt, drl_n, drh_n, dq, dsrc, dsink, dwork, dmag, dflx, step_ok = _diffusion_1d_cn_substep_phase2c(
            cur,
            n_res_ref_low,
            drl,
            n_res_ref_high,
            drh,
            v_res_low,
            v_res_high,
            r_int,
            bc_low,
            bc_high,
            c_low,
            c_high,
            cp,
            inv_d,
            sm_z,
            sm_v0,
            sm_vn,
            sm_inv_denom,
            sub_neg,
            res_z_low,
            res_z_high,
            inv_s00,
            inv_s01,
            inv_s10,
            inv_s11,
            voxel_volume_pL,
            temperature_K,
            has_reservoirs=has_reservoirs,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        flx_n = flx if face_flux_readout == FACE_FLUX_NONE else (flx + dflx)
        return (nxt, drl_n, drh_n, q + dq, src + dsrc, sink + dsink, work + dwork, mag + dmag, flx_n, ok & step_ok)

    init = (arr, dn_res_low, dn_res_high, z_s, z_s, z_s, z_s, z_s, flux_init, xp.asarray(True))
    if xp is np:
        carry = init
        for _ in range(int(substeps)):
            carry = one(carry)
    else:
        import jax

        carry = jax.lax.fori_loop(0, substeps, lambda _, c: one(c), init)

    arr_out, drl_out, drh_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok = carry
    grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
    if face_flux_readout == FACE_FLUX_FULL_FACES and axis != 3:
        flx_out = xp.moveaxis(flx_out, -1, axis)
    return grid_out, drl_out, drh_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok


def adi_cn_3d_step_phase2c(
    grid,
    res_increments,
    p,
    temperature_K,
    *,
    has_reservoirs: bool,
    face_flux_readout: str,
    res_ref=None,
    xp,
):
    """Phase 2c Strang-split 3D ADI Crank-Nicolson diffusion step over dt_exch:
        X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2),
    supporting opt-in `finite_reservoir` boundary faces (stepped in increment form
    `res_increments = N_res - res_ref` to eliminate O(V_b * eps) bulk cancellation) and opt-in
    directional signed face-transfer readouts (`"none"`, `"axis_totals"`, `"full_faces"` in
    canonical (x, y, z) order).

    Returns `(grid_new, res_increments_new, q_diff_s, bc_src_s, bc_sink_s, bc_work_s, mag_diff_s,
    (flux_x, flux_y, flux_z), ok_scalar_bool)`.
    """
    s_g, nz, ny, nx = grid.shape
    v_vox = p.field_voxel_volume_pL
    q_tot = xp.zeros((s_g,), dtype=xp.float64)
    src_tot = xp.zeros((s_g,), dtype=xp.float64)
    sink_tot = xp.zeros((s_g,), dtype=xp.float64)
    work_tot = xp.zeros((s_g,), dtype=xp.float64)
    mag_tot = xp.zeros((s_g,), dtype=xp.float64)
    ok_tot = xp.asarray(True)
    cur = grid

    if has_reservoirs:
        res_ref_use = p.field_reservoir_initial_amount_fmol if res_ref is None else res_ref
        ref_6 = xp.ones((s_g, 6), dtype=xp.float64)
        inc_6 = xp.zeros((s_g, 6), dtype=xp.float64)
        if xp is np:
            ref_6[:, p.field_reservoir_face_indices] = res_ref_use
            inc_6[:, p.field_reservoir_face_indices] = res_increments
        else:
            ref_6 = ref_6.at[:, p.field_reservoir_face_indices].set(res_ref_use)
            inc_6 = inc_6.at[:, p.field_reservoir_face_indices].set(res_increments)
        res_ref_pairs = (
            (ref_6[:, 0], ref_6[:, 1]),
            (ref_6[:, 2], ref_6[:, 3]),
            (ref_6[:, 4], ref_6[:, 5]),
        )
        res_inc_pairs = [
            (inc_6[:, 0], inc_6[:, 1]),
            (inc_6[:, 2], inc_6[:, 3]),
            (inc_6[:, 4], inc_6[:, 5]),
        ]
    else:
        dummy_ref = xp.ones((s_g,), dtype=xp.float64)
        dummy_inc = xp.zeros((s_g,), dtype=xp.float64)
        res_ref_pairs = ((dummy_ref, dummy_ref),) * 3
        res_inc_pairs = [(dummy_inc, dummy_inc)] * 3

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        fluxes = [
            xp.zeros((s_g, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, ny + 1), dtype=xp.float64),
            xp.zeros((s_g, nz + 1), dtype=xp.float64),
        ]
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        fluxes = [
            xp.zeros((s_g, nz, ny, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, nz, ny + 1, nx), dtype=xp.float64),
            xp.zeros((s_g, nz + 1, ny, nx), dtype=xp.float64),
        ]
    else:
        fluxes = [None, None, None]

    sweeps = (
        (3, 0, "x"),
        (2, 1, "y"),
        (1, 2, "z"),
        (2, 1, "y"),
        (3, 0, "x"),
    )
    for grid_ax, dim_idx, tag in sweeps:
        rl_ref, rh_ref = res_ref_pairs[dim_idx]
        drl_in, drh_in = res_inc_pairs[dim_idx]
        if has_reservoirs:
            v_rl = p.field_bc_reservoir_volume_pL[dim_idx, 0]
            v_rh = p.field_bc_reservoir_volume_pL[dim_idx, 1]
            rz_l = getattr(p, f"field_res_{tag}_z_low")
            rz_h = getattr(p, f"field_res_{tag}_z_high")
            is00 = getattr(p, f"field_res_{tag}_inv_s00")
            is01 = getattr(p, f"field_res_{tag}_inv_s01")
            is10 = getattr(p, f"field_res_{tag}_inv_s10")
            is11 = getattr(p, f"field_res_{tag}_inv_s11")
        else:
            v_rl = 1.0
            v_rh = 1.0
            rz_l = rz_h = is00 = is01 = is10 = is11 = None
        cur, drl_out, drh_out, dq, dsrc, dsink, dwork, dmag, dflx, ok = _run_axis_sweep_phase2c(
            cur,
            rl_ref,
            drl_in,
            rh_ref,
            drh_in,
            v_rl,
            v_rh,
            grid_ax,
            p.field_substeps_xyz[dim_idx],
            p.field_r_xyz[:, dim_idx],
            p.field_bc_kind[dim_idx, 0],
            p.field_bc_kind[dim_idx, 1],
            p.field_bc_dirichlet_mM[:, dim_idx, 0],
            p.field_bc_dirichlet_mM[:, dim_idx, 1],
            getattr(p, f"field_thomas_{tag}_cp"),
            getattr(p, f"field_thomas_{tag}_inv_d"),
            getattr(p, f"field_thomas_{tag}_sm_z"),
            getattr(p, f"field_thomas_{tag}_sm_v0"),
            getattr(p, f"field_thomas_{tag}_sm_vn"),
            getattr(p, f"field_thomas_{tag}_sm_inv_denom"),
            getattr(p, f"field_thomas_{tag}_sub_neg"),
            rz_l,
            rz_h,
            is00,
            is01,
            is10,
            is11,
            v_vox,
            temperature_K,
            has_reservoirs=has_reservoirs,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        if has_reservoirs:
            res_inc_pairs[dim_idx] = (drl_out, drh_out)
        if face_flux_readout != FACE_FLUX_NONE:
            fluxes[dim_idx] = fluxes[dim_idx] + dflx
        q_tot = q_tot + dq
        src_tot = src_tot + dsrc
        sink_tot = sink_tot + dsink
        work_tot = work_tot + dwork
        mag_tot = mag_tot + dmag
        ok_tot = ok_tot & ok

    if has_reservoirs:
        inc_all = xp.stack(
            (
                res_inc_pairs[0][0],
                res_inc_pairs[0][1],
                res_inc_pairs[1][0],
                res_inc_pairs[1][1],
                res_inc_pairs[2][0],
                res_inc_pairs[2][1],
            ),
            axis=1,
        )
        res_inc_out = inc_all[:, p.field_reservoir_face_indices]
    else:
        res_inc_out = res_increments

    return cur, res_inc_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, tuple(fluxes), ok_tot


# ------------------------------------------------------------------ compact physical footprints


def _merge_and_normalize_stencils(indices, weights, *, xp):
    """Merge duplicate voxel indices per port (static shape [P, K]) and apply exact
    pivot-remainder partition of unity so sum_k weights[p, k] == 1.0 and every active
    slot (weights[p, k] > 0) names a unique voxel index.
    """
    k_st = indices.shape[1]
    if k_st == 1:
        return indices, xp.ones_like(weights)
    # eq[p, m, n]: True iff indices[p, m] == indices[p, n]
    eq = indices[:, :, None] == indices[:, None, :]
    lower_mask = xp.tril(xp.ones((k_st, k_st), dtype=bool), k=-1)[None, :, :]
    is_first = ~xp.any(eq & lower_mask, axis=2)  # [P, K]
    summed = xp.sum(xp.where(eq, weights[:, None, :], 0.0), axis=2)
    w_merged = xp.where(is_first, summed, 0.0)
    # Exact pivot-remainder partition of unity on the largest merged weight.
    pivot = xp.argmax(w_merged, axis=1)  # [P]
    is_piv = xp.arange(k_st)[None, :] == pivot[:, None]
    other_sum = xp.sum(xp.where(is_piv, 0.0, w_merged), axis=1, keepdims=True)
    w_norm = xp.where(is_piv, 1.0 - other_sum, w_merged)
    return indices, w_norm


def _nearest_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, *, xp):
    """Nearest-voxel stencil [P, 1] (indices, weights)."""
    nx, ny, nz = shape_xyz
    xi = xp.floor((pos_m - low_m[None, :]) / dx_m[None, :]).astype(xp.int64)
    ix = xp.where(periodic_xyz[0], xp.mod(xi[:, 0], nx), xp.clip(xi[:, 0], 0, nx - 1))
    iy = xp.where(periodic_xyz[1], xp.mod(xi[:, 1], ny), xp.clip(xi[:, 1], 0, ny - 1))
    iz = xp.where(periodic_xyz[2], xp.mod(xi[:, 2], nz), xp.clip(xi[:, 2], 0, nz - 1))
    idx = (ix + nx * (iy + ny * iz))[:, None]
    w = xp.ones((pos_m.shape[0], 1), dtype=xp.float64)
    return idx, w


def _trilinear_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, *, xp):
    """Trilinear physical-overlap stencil [P, 8] (indices, weights), merged & normalized."""
    nx, ny, nz = shape_xyz
    xi = (pos_m - low_m[None, :]) / dx_m[None, :] - 0.5
    base = xp.floor(xi).astype(xp.int64)
    theta = xi - base.astype(xp.float64)
    idx_list = []
    w_list = []
    for dk in (0, 1):
        wk = (1.0 - theta[:, 2]) if dk == 0 else theta[:, 2]
        kz = base[:, 2] + dk
        k = xp.where(periodic_xyz[2], xp.mod(kz, nz), xp.clip(kz, 0, nz - 1))
        for dj in (0, 1):
            wj = (1.0 - theta[:, 1]) if dj == 0 else theta[:, 1]
            jy = base[:, 1] + dj
            j = xp.where(periodic_xyz[1], xp.mod(jy, ny), xp.clip(jy, 0, ny - 1))
            for di in (0, 1):
                wi = (1.0 - theta[:, 0]) if di == 0 else theta[:, 0]
                ix_raw = base[:, 0] + di
                i = xp.where(periodic_xyz[0], xp.mod(ix_raw, nx), xp.clip(ix_raw, 0, nx - 1))
                idx_list.append(i + nx * (j + ny * k))
                w_list.append(wi * wj * wk)
    indices = xp.stack(idx_list, axis=1)
    weights = xp.stack(w_list, axis=1)
    return _merge_and_normalize_stencils(indices, weights, xp=xp)


def _gaussian_3x3x3_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, sigmas_m, *, xp):
    """Truncated 3x3x3 Gaussian stencil [P, 27] (indices, weights), merged & normalized.

    Uses a per-axis minimum squared-distance shift (log-sum-exp stabilization over the
    Cartesian product of in-box offsets) before exponentiating so narrow Gaussians on
    anisotropic grids never underflow to all-zero weights and collapse onto voxel 0.
    Rows with no in-box voxel, non-positive/non-finite sigma, or non-positive/non-finite
    total weight receive NaN weights so downstream validity checks fail closed.
    """
    nx, ny, nz = shape_xyz
    safe_pos = xp.where(xp.isfinite(pos_m), pos_m, low_m[None, :])
    xi_raw = xp.floor((safe_pos - low_m[None, :]) / dx_m[None, :]).astype(xp.int64)
    # Raw nearest-cell coordinate index (clamped for non-periodic, unwrapped for minimum-image periodic)
    cx = xp.where(periodic_xyz[0], xi_raw[:, 0], xp.clip(xi_raw[:, 0], 0, nx - 1))
    cy = xp.where(periodic_xyz[1], xi_raw[:, 1], xp.clip(xi_raw[:, 1], 0, ny - 1))
    cz = xp.where(periodic_xyz[2], xi_raw[:, 2], xp.clip(xi_raw[:, 2], 0, nz - 1))
    sigma_ok = xp.isfinite(sigmas_m) & (sigmas_m > 0.0)
    safe_sigma = xp.where(sigma_ok, sigmas_m, 1.0)
    inv_2s2 = 0.5 / (safe_sigma * safe_sigma)

    def _axis_offsets(c_idx, n_dim, is_per, pos_d, low_d, dx_d):
        k_list, in_list, d2_list = [], [], []
        for off in (-1, 0, 1):
            raw_k = c_idx + off
            in_d = is_per | ((raw_k >= 0) & (raw_k < n_dim))
            wrapped = xp.where(is_per, xp.mod(raw_k, n_dim), xp.clip(raw_k, 0, n_dim - 1))
            delta = pos_d - (low_d + (raw_k.astype(xp.float64) + 0.5) * dx_d)
            d2 = delta * delta
            k_list.append(wrapped)
            in_list.append(in_d & xp.isfinite(d2))
            d2_list.append(d2)
        in_arr = xp.stack(in_list, axis=1)
        d2_arr = xp.stack(d2_list, axis=1)
        min_d2 = xp.min(xp.where(in_arr, d2_arr, xp.inf), axis=1, keepdims=True)
        has_d = xp.isfinite(min_d2)
        safe_min = xp.where(has_d, min_d2, 0.0)
        safe_d2 = xp.where(in_arr & has_d, d2_arr, safe_min)
        shifted_d2 = safe_d2 - safe_min  # >= 0.0, 0.0 at argmin, never inf - inf
        return k_list, in_list, shifted_d2, min_d2

    ix_list, inx_list, sdx2, min_dx2 = _axis_offsets(
        cx, nx, periodic_xyz[0], pos_m[:, 0], low_m[0], dx_m[0]
    )
    iy_list, iny_list, sdy2, min_dy2 = _axis_offsets(
        cy, ny, periodic_xyz[1], pos_m[:, 1], low_m[1], dx_m[1]
    )
    iz_list, inz_list, sdz2, min_dz2 = _axis_offsets(
        cz, nz, periodic_xyz[2], pos_m[:, 2], low_m[2], dx_m[2]
    )
    min_dist2 = min_dx2 + min_dy2 + min_dz2
    has_in_box = xp.isfinite(min_dist2)

    idx_list = []
    w_list = []
    for lk in range(3):
        k = iz_list[lk]
        in_z = inz_list[lk]
        dz2_s = sdz2[:, lk]
        for lj in range(3):
            j = iy_list[lj]
            in_y = iny_list[lj]
            dy2_s = sdy2[:, lj]
            for li in range(3):
                i = ix_list[li]
                in_x = inx_list[li]
                dx2_s = sdx2[:, li]
                in_box = in_x & in_y & in_z & has_in_box[:, 0]
                shifted = xp.where(in_box, -(dx2_s + dy2_s + dz2_s) * inv_2s2, 0.0)
                w_raw = xp.where(in_box, xp.exp(shifted), 0.0)
                idx_list.append(i + nx * (j + ny * k))
                w_list.append(w_raw)
    indices = xp.stack(idx_list, axis=1)
    weights = xp.stack(w_list, axis=1)
    total = xp.sum(weights, axis=1, keepdims=True)
    row_ok = sigma_ok[:, None] & has_in_box & xp.isfinite(total) & (total > 0.0)
    safe_total = xp.where(row_ok, total, 1.0)
    weights = xp.where(row_ok, weights / safe_total, 0.0)
    indices, w_norm = _merge_and_normalize_stencils(indices, weights, xp=xp)
    w_norm = xp.where(row_ok, w_norm, xp.nan)
    return indices, w_norm


_VELTKAMP_SPLIT = float((1 << 27) + 1)  # 2^27 + 1 exact binary64 Dekker/Veltkamp split constant.


def _veltkamp_split(x, *, xp):
    """Exact binary64 Veltkamp split x = x_hi + x_lo (<= 26 mantissa bits each)."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            c = _VELTKAMP_SPLIT * x
            x_hi = c - (c - x)
            x_lo = x - x_hi
            return x_hi, x_lo
    c = _barrier(_VELTKAMP_SPLIT * x, xp)
    x_hi = _barrier(c - _barrier(c - x, xp), xp)
    x_lo = _barrier(x - x_hi, xp)
    return x_hi, x_lo


def _two_prod(x, y, *, xp, y_split=None):
    """Exact binary64 Dekker error-free product (p, err) with p + err == x * y in Q."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            p = x * y
            x_hi, x_lo = _veltkamp_split(x, xp=np)
            y_hi, y_lo = _veltkamp_split(y, xp=np) if y_split is None else y_split
            err = (((x_hi * y_hi - p) + x_hi * y_lo) + x_lo * y_hi) + x_lo * y_lo
            return p, err
    p = _barrier(x * y, xp)
    x_hi, x_lo = _veltkamp_split(x, xp=xp)
    y_hi, y_lo = _veltkamp_split(y, xp=xp) if y_split is None else y_split
    t1 = _barrier(_barrier(x_hi * y_hi, xp) - p, xp)
    t2 = _barrier(t1 + _barrier(x_hi * y_lo, xp), xp)
    t3 = _barrier(t2 + _barrier(x_lo * y_hi, xp), xp)
    err = _barrier(t3 + _barrier(x_lo * y_lo, xp), xp)
    return p, err


def _dd_div(a_hi, a_lo, d, *, xp, d_split=None):
    """Correctly-rounded double-double / float64 quotient (accurate to <= 0.500...1 ULP)."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            q1 = a_hi / d
            p_hi, p_lo = _two_prod(q1, d, xp=np, y_split=d_split)
            r_hi, r_lo = pair_add((a_hi, a_lo), (-p_hi, -p_lo), xp=np)
            q2 = (r_hi + r_lo) / d
            return q1 + q2
    q1 = _barrier(a_hi / d, xp)
    p_hi, p_lo = _two_prod(q1, d, xp=xp, y_split=d_split)
    r_hi, r_lo = pair_add((a_hi, a_lo), (-p_hi, -p_lo), xp=xp)
    q2 = _barrier(_barrier(r_hi + r_lo, xp) / d, xp)
    return _barrier(q1 + q2, xp)


def _merge_1d_axis_stencils(idx_d, ov_d, *, xp):
    """Merge duplicate 1D voxel indices along one axis (static shape [P, M_d]) in O(P * M_d^2)
    and normalize positive overlaps to sum to 1 (returning 0 weights for zero-overlap rows such
    as non-box ports in mixed-footprint worlds).
    """
    m_d = idx_d.shape[1]
    if m_d == 1:
        ok = xp.isfinite(ov_d) & (ov_d > 0.0)
        return idx_d, xp.where(ok, 1.0, 0.0)
    eq = idx_d[:, :, None] == idx_d[:, None, :]
    lower_mask = xp.tril(xp.ones((m_d, m_d), dtype=bool), k=-1)[None, :, :]
    is_first = ~xp.any(eq & lower_mask, axis=2)  # [P, M_d]
    summed = xp.sum(xp.where(eq, ov_d[:, None, :], 0.0), axis=2)
    ov_merged = xp.where(is_first, summed, 0.0)
    if xp is not np:
        ov_merged = _barrier(ov_merged, xp)
    tot = compensated_axis_sum(ov_merged, axis=1, xp=xp)[:, None]
    row_ok = xp.isfinite(tot) & (tot > 0.0)
    safe_tot = xp.where(row_ok, tot, 1.0)
    if xp is not np:
        safe_tot = _barrier(xp.broadcast_to(safe_tot, ov_merged.shape), xp)
    w_d = xp.where(row_ok, ov_merged / safe_tot, 0.0)
    return idx_d, w_d


def _box_overlap_stencils(
    pos_m,
    low_m,
    dx_m,
    shape_xyz: tuple[int, int, int],
    periodic_xyz,
    box_sizes_m,
    box_span_xyz: tuple[int, int, int],
    *,
    xp,
):
    """Exact Cartesian voxel-overlap stencils [P, Mx*My*Mz] for axis-aligned box footprints.

    Evaluates box edges and local-voxel intersections in barriered double-double arithmetic
    (`two_sum`, `pair_add`, Dekker `_two_prod`) relative to the exact starting voxel `i0 * dx`,
    guaranteeing exact rational face classification (zero spurious overlap at exact touching
    faces while preserving genuine ±1 ULP overlaps), translation-invariant width preservation
    (`f_occ = rho * w <= 1 + 2 ULPs` even thousands of grid cells from the origin), and
    bit-for-bit NumPy == compiled JAX CPU == partial `jax.vmap` parity. Pre-merges duplicate
    wrapped indices along each 1D axis in O(P * M_d^2) before forming the 3D Cartesian product.
    """
    nx, ny, nz = shape_xyz
    mx, my, mz = box_span_xyz
    p_cnt = pos_m.shape[0]

    pos_ok = xp.all(xp.isfinite(pos_m), axis=1)
    size_ok = xp.all(xp.isfinite(box_sizes_m) & (box_sizes_m > 0.0), axis=1)
    safe_pos = xp.where(xp.isfinite(pos_m), pos_m, low_m[None, :])
    safe_size = xp.where(xp.isfinite(box_sizes_m) & (box_sizes_m > 0.0), box_sizes_m, 0.0)

    axis_indices = []
    axis_weights = []
    axis_ok = pos_ok & size_ok
    for d, (n_dim, m_d) in enumerate(zip(shape_xyz, box_span_xyz, strict=True)):
        # Carry pos/size shape (including partial jax.vmap batch dims) into barriers on
        # dx_m[d] and low_m[d] so XLA preserves IEEE 754 division and EFT semantics.
        if xp is not np:
            dx_b = _barrier(xp.where(pos_ok & size_ok, dx_m[d], dx_m[d]), xp)
            low_b = _barrier(xp.where(pos_ok & size_ok, low_m[d], low_m[d]), xp)
        else:
            dx_b = np.full((p_cnt,), dx_m[d], dtype=np.float64)
            low_b = np.full((p_cnt,), low_m[d], dtype=np.float64)
        dx_split = _veltkamp_split(dx_b, xp=xp)

        half_d = 0.5 * safe_size[:, d]
        z_p = xp.zeros_like(half_d)
        c_hi, c_lo = two_sum(safe_pos[:, d], -low_b, xp=xp)
        a_hi, a_lo = pair_add((c_hi, c_lo), (-half_d, z_p), xp=xp)
        b_hi, b_lo = pair_add((c_hi, c_lo), (half_d, z_p), xp=xp)

        if xp is np:
            with np.errstate(invalid="ignore", over="ignore"):
                q0 = a_hi / dx_b
                i0 = np.floor(q0).astype(np.int64)
        else:
            q0 = _barrier(a_hi / dx_b, xp)
            i0 = xp.floor(q0).astype(xp.int64)
        p0_hi, p0_lo = _two_prod(i0.astype(xp.float64), dx_b, xp=xp, y_split=dx_split)
        ra_hi, ra_lo = pair_add((a_hi, a_lo), (-p0_hi, -p0_lo), xp=xp)
        ra_minus_dx_hi, _ = pair_add((ra_hi, ra_lo), (-dx_b, z_p), xp=xp)
        step = xp.where(ra_hi < 0.0, -1, xp.where(ra_minus_dx_hi >= 0.0, 1, 0)).astype(xp.int64)
        i0 = i0 + step

        is_per = periodic_xyz[d]
        i0 = xp.where(is_per, i0, xp.maximum(i0, 0))
        if xp is not np:
            i0 = _barrier(i0, xp)

        p0_hi, p0_lo = _two_prod(i0.astype(xp.float64), dx_b, xp=xp, y_split=dx_split)
        ra_hi, ra_lo = pair_add((a_hi, a_lo), (-p0_hi, -p0_lo), xp=xp)
        rb_hi, rb_lo = pair_add((b_hi, b_lo), (-p0_hi, -p0_lo), xp=xp)

        local_a = _dd_div(ra_hi, ra_lo, dx_b, xp=xp, d_split=dx_split)
        local_b = _dd_div(rb_hi, rb_lo, dx_b, xp=xp, d_split=dx_split)
        if xp is np:
            with np.errstate(invalid="ignore", over="ignore"):
                width_d = safe_size[:, d] / dx_b
        else:
            width_d = safe_size[:, d] / dx_b
            local_a, local_b, width_d = _barrier((local_a, local_b, width_d), xp)
        # Preserve exact width symmetry when ra/dx is so tiny (< 0.5 ULP of width_d)
        # that local_b = fl(ra/dx + width_d) already rounded back to width_d.
        local_a = xp.where((local_a > 0.0) & (local_b == width_d), 0.0, local_a)

        k_idx = xp.arange(m_d, dtype=xp.int64)[None, :]
        k_f = k_idx.astype(xp.float64)
        ov = xp.maximum(
            0.0,
            xp.minimum(local_b[:, None], k_f + 1.0) - xp.maximum(local_a[:, None], k_f),
        )

        raw_i = i0[:, None] + k_idx
        in_b = (raw_i >= 0) & (raw_i < n_dim)
        ov = xp.where(is_per, ov, xp.where(in_b, ov, 0.0))
        idx_d = xp.where(is_per, xp.mod(raw_i, n_dim), xp.clip(raw_i, 0, n_dim - 1))
        idx_m, w_d = _merge_1d_axis_stencils(idx_d, ov, xp=xp)
        axis_ok = axis_ok & (xp.sum(ov, axis=1) > 0.0) & xp.all(xp.isfinite(w_d), axis=1)
        axis_indices.append(idx_m)
        axis_weights.append(w_d)

    ix, iy, iz = axis_indices
    wx, wy, wz = axis_weights
    k_box = mz * my * mx
    flat_idx = (
        ix[:, None, None, :] + nx * (iy[:, None, :, None] + ny * iz[:, :, None, None])
    ).reshape((p_cnt, k_box))
    w_3d = (wz[:, :, None, None] * wy[:, None, :, None] * wx[:, None, None, :]).reshape(
        (p_cnt, k_box)
    )

    if k_box == 1:
        w_norm = xp.where(axis_ok[:, None], xp.ones((p_cnt, 1), dtype=xp.float64), xp.nan)
    else:
        if xp is not np:
            w_3d = _barrier(w_3d, xp)
        s_3d = compensated_axis_sum(w_3d, axis=1, xp=xp)[:, None]
        s3_ok = xp.isfinite(s_3d) & (s_3d > 0.0)
        safe_s3 = xp.where(s3_ok, s_3d, 1.0)
        if xp is not np:
            safe_s3 = _barrier(xp.broadcast_to(safe_s3, w_3d.shape), xp)
        w_norm = xp.where(axis_ok[:, None] & s3_ok, w_3d / safe_s3, xp.nan)
    return flat_idx, w_norm


def _pad_stencil(indices, weights, target_k: int, *, xp):
    k = indices.shape[1]
    if k == target_k:
        return indices, weights
    pad = target_k - k
    p_cnt = indices.shape[0]
    pad_idx = xp.zeros((p_cnt, pad), dtype=xp.int64)
    pad_w = xp.zeros((p_cnt, pad), dtype=xp.float64)
    return xp.concatenate((indices, pad_idx), axis=1), xp.concatenate((weights, pad_w), axis=1)


def compute_stencils(
    pos_m,
    low_m,
    dx_m,
    shape_xyz: tuple[int, int, int],
    periodic_xyz,
    footprint_kinds,
    gaussian_sigmas_m,
    k_st: int,
    *,
    box_sizes_m=None,
    box_span_xyz: tuple[int, int, int] | None = None,
    xp,
):
    """Compute merged, pivot-normalized footprint stencils [P, k_st] for all ports."""
    idx_n, w_n = _nearest_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, xp=xp)
    if box_span_xyz is None:
        if k_st == 1:
            return idx_n, w_n

        idx_n_p, w_n_p = _pad_stencil(idx_n, w_n, k_st, xp=xp)
        idx_t, w_t = _trilinear_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, xp=xp)
        idx_t_p, w_t_p = _pad_stencil(idx_t, w_t, k_st, xp=xp)
        is_nearest = (footprint_kinds == FOOTPRINT_NEAREST)[:, None]
        if k_st == 8:
            return xp.where(is_nearest, idx_n_p, idx_t_p), xp.where(is_nearest, w_n_p, w_t_p)

        idx_g, w_g = _gaussian_3x3x3_stencils(
            pos_m, low_m, dx_m, shape_xyz, periodic_xyz, gaussian_sigmas_m, xp=xp
        )
        is_trilin = (footprint_kinds == FOOTPRINT_TRILINEAR)[:, None]
        idx = xp.where(is_nearest, idx_n_p, xp.where(is_trilin, idx_t_p, idx_g))
        w = xp.where(is_nearest, w_n_p, xp.where(is_trilin, w_t_p, w_g))
        return idx, w

    idx_b, w_b = _box_overlap_stencils(
        pos_m, low_m, dx_m, shape_xyz, periodic_xyz, box_sizes_m, box_span_xyz, xp=xp
    )
    idx_b_p, w_b_p = _pad_stencil(idx_b, w_b, k_st, xp=xp)
    idx_n_p, w_n_p = _pad_stencil(idx_n, w_n, k_st, xp=xp)
    is_box = (footprint_kinds == FOOTPRINT_BOX)[:, None]
    if k_st < 8:
        return xp.where(is_box, idx_b_p, idx_n_p), xp.where(is_box, w_b_p, w_n_p)

    idx_t, w_t = _trilinear_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, xp=xp)
    idx_t_p, w_t_p = _pad_stencil(idx_t, w_t, k_st, xp=xp)
    is_nearest = (footprint_kinds == FOOTPRINT_NEAREST)[:, None]
    if k_st < 27:
        idx = xp.where(is_box, idx_b_p, xp.where(is_nearest, idx_n_p, idx_t_p))
        w = xp.where(is_box, w_b_p, xp.where(is_nearest, w_n_p, w_t_p))
        return idx, w

    idx_g, w_g = _gaussian_3x3x3_stencils(
        pos_m, low_m, dx_m, shape_xyz, periodic_xyz, gaussian_sigmas_m, xp=xp
    )
    idx_g_p, w_g_p = _pad_stencil(idx_g, w_g, k_st, xp=xp)
    is_trilin = (footprint_kinds == FOOTPRINT_TRILINEAR)[:, None]
    idx = xp.where(
        is_box,
        idx_b_p,
        xp.where(is_nearest, idx_n_p, xp.where(is_trilin, idx_t_p, idx_g_p)),
    )
    w = xp.where(
        is_box,
        w_b_p,
        xp.where(is_nearest, w_n_p, xp.where(is_trilin, w_t_p, w_g_p)),
    )
    return idx, w


def footprints_overlap(indices, weights, *, xp):
    """True iff two distinct ports share an active stencil voxel (weights > 0).

    Runs in O(P * K log(P * K)) time and O(P * K) memory via lexicographic sorting by
    (active, voxel_index, port_id), handling arbitrary int64 voxel indices and within-port
    duplicate slots identically to a pairwise check without allocating (P * K)^2 tensors.
    """
    p_cnt, k_st = indices.shape
    if p_cnt <= 1 or k_st == 0:
        return xp.asarray(False, dtype=bool)
    active = (weights > 0.0).reshape(-1)
    if xp is np:
        if not bool(np.any(active)):
            return np.asarray(False, dtype=bool)
        vox_a = np.asarray(indices, dtype=np.int64).reshape(-1)[active]
        if vox_a.shape[0] <= 1:
            return np.asarray(False, dtype=bool)
        port_a = np.repeat(np.arange(p_cnt, dtype=np.int64), k_st)[active]
        order = np.lexsort((port_a, vox_a))
        vs = vox_a[order]
        ps = port_a[order]
        return np.asarray(bool(np.any((vs[1:] == vs[:-1]) & (ps[1:] != ps[:-1]))), dtype=bool)
    import jax

    vox = xp.asarray(indices, dtype=xp.int64).reshape(-1)
    port = xp.repeat(xp.arange(p_cnt, dtype=xp.int64), k_st)
    act_s, vox_s, port_s = jax.lax.sort(
        (active.astype(xp.int8), vox, port), dimension=0, num_keys=3
    )
    return xp.any(
        (act_s[:-1] > 0)
        & (act_s[1:] > 0)
        & (vox_s[:-1] == vox_s[1:])
        & (port_s[:-1] != port_s[1:])
    )


def sample_ports(grid, indices, weights, *, volume_ratios=None, xp):
    """Sample footprint stocks n_stage_in [S_g, P] directly from raw grid [S_g, Nz, Ny, Nx]."""
    s_g = grid.shape[0]
    flat = grid.reshape((s_g, -1))  # [S_g, V]
    gathered = flat[:, indices]  # [S_g, P, K]
    raw = xp.sum(weights[None, :, :] * gathered, axis=2)
    if volume_ratios is None:
        return raw
    return volume_ratios[None, :] * raw


# ------------------------------------------------------------------ Theorem 3 finite-debit unstaging


def unstage_ports(
    grid,
    indices,
    weights,
    n_stage_in,
    n_stage_out,
    voxel_volume_pL,
    temperature_K,
    *,
    active_port_mask=None,
    volume_ratios=None,
    xp,
):
    """Unstage signed net transfers dS = n_stage_in - n_stage_out onto anchored footprint voxels
    with exact finite-amplitude Theorem 3 uptake & secretion thermodynamics.

    `grid`: [S_g, Nz, Ny, Nx]; `indices`, `weights`: [P, K]; `n_stage_in`, `n_stage_out`: [S_g, P].
    Returns (grid_new, q_stencil_p [P], dF_stage_p [P], mag_stage_s [S_g], ok_scalar_bool).
    """
    s_g, nz, ny, nx = grid.shape
    n_vox = nz * ny * nx
    p_cnt, k_st = indices.shape
    rt = 1e-3 * R * temperature_K
    idx_ok = xp.all((indices >= 0) & (indices < n_vox))
    safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
    grid_in_ok = xp.all(xp.isfinite(grid) & (grid > 0.0))
    flat = grid.reshape((s_g, n_vox))
    safe_flat = xp.where(xp.isfinite(flat) & (flat > 0.0), flat, 1.0)
    n0 = flat[:, safe_idx]  # [S_g, P, K]
    if active_port_mask is None:
        w = weights[None, :, :]  # [1, P, K]
        active_w = w > 0.0

        in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
        out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))
        n0_ok = xp.all(xp.isfinite(n0) & (n0 > 0.0))
        safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)
        safe_n0 = safe_flat[:, safe_idx]
    else:
        port_act = xp.asarray(active_port_mask, dtype=bool)
        act_sp = port_act[None, :]
        w = xp.where(port_act[None, :, None], weights[None, :, :], 0.0)
        active_w = w > 0.0

        in_ok = xp.all(
            xp.where(act_sp, xp.isfinite(n_stage_in) & (n_stage_in > 0.0), xp.isfinite(n_stage_in))
        )
        out_ok = xp.all(
            xp.where(
                act_sp, xp.isfinite(n_stage_out) & (n_stage_out > 0.0), xp.isfinite(n_stage_out)
            )
        )
        n0_ok = xp.all(xp.isfinite(n0) & (n0 > 0.0))
        safe_in = xp.where(act_sp & xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_out = xp.where(
            act_sp & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0
        )
        safe_n0 = safe_flat[:, safe_idx]

    ds = safe_in - safe_out  # [S_g, P], > 0 uptake, < 0 secretion
    nonzero = safe_in != safe_out
    is_up = safe_in > safe_out
    is_sec = safe_in < safe_out
    d_port_hi_raw, d_port_lo_raw = _two_sum_safe(safe_out, -safe_in, xp=xp)
    d_port_hi = xp.where(nonzero, d_port_hi_raw, 0.0)
    d_port_lo = xp.where(nonzero, d_port_lo_raw, 0.0)

    if volume_ratios is None:
        rho_ok = xp.asarray(True)
        f_occ = w
        f_ok = xp.asarray(True)
        v_stage = voxel_volume_pL
    else:
        rho = xp.asarray(volume_ratios, dtype=xp.float64)
        rho_ok = xp.all(xp.isfinite(rho) & (rho > 0.0))
        safe_rho = xp.where(xp.isfinite(rho) & (rho > 0.0), rho, 1.0)
        f_occ = safe_rho[None, :, None] * w
        f_ok = xp.all(
            xp.isfinite(f_occ) & (f_occ <= 1.0 + PARTITION_SLACK_ULPS * np.finfo(float).eps)
        )
        v_stage = safe_rho[None, :] * voxel_volume_pL

    # Exact staging-node inner free-energy change F_o(n_out) - F_o(n_in)
    df_stage_sp = xp.where(
        nonzero,
        ideal_dF_endpoints_pJ(safe_in, safe_out, v_stage, temperature_K, xp=xp),
        0.0,
    )
    mag_stage_chem_sp = xp.where(
        nonzero,
        ideal_dF_endpoints_magnitude_pJ(safe_in, safe_out, v_stage, temperature_K, xp=xp),
        0.0,
    )

    # -------------------- Uptake & secretion two-word slot updates --------------------
    ds_up = xp.where(is_up, ds, 0.0)  # [S_g, P]
    safe_in_up = xp.where(is_up, safe_in, 1.0)
    safe_out_up = xp.where(is_up, safe_out, 1.0)
    gamma = safe_out_up / safe_in_up  # [S_g, P]
    m_sec = xp.where(is_sec, -ds, 0.0)  # [S_g, P]
    safe_in_sec = xp.where(is_sec, safe_in, 1.0)
    eta = m_sec / safe_in_sec  # [S_g, P]

    if k_st == 1:
        delta_hi = xp.where(nonzero[:, :, None] & active_w, d_port_hi[:, :, None], 0.0)
        delta_lo = xp.where(nonzero[:, :, None] & active_w, d_port_lo[:, :, None], 0.0)
    else:
        alpha_num = xp.where(is_up[:, :, None] & active_w, f_occ * safe_n0, 0.0)
        alpha_den = _barrier(xp.broadcast_to(safe_in_up[:, :, None], alpha_num.shape), xp)
        alpha = alpha_num / alpha_den
        piv_up = xp.argmax(alpha, axis=2)  # [S_g, P]
        is_piv_up = xp.arange(k_st)[None, None, :] == piv_up[:, :, None]
        # Preserve 0-ULP parity with continuum_replay._reconstruct_phase1_slot_debit on ordinary
        # multi-voxel transfers while activating two-word split recovery on deep depletion.
        deep_up = safe_out_up[:, :, None] < 1e-12 * safe_in_up[:, :, None]
        debit_raw = alpha * ds_up[:, :, None]
        other_debit = xp.sum(xp.where(is_piv_up, 0.0, debit_raw), axis=2, keepdims=True)
        debit_sh = xp.where(is_piv_up, ds_up[:, :, None] - other_debit, debit_raw)
        up_deep_hi, up_deep_lo = _two_sum_safe(
            alpha * safe_out_up[:, :, None], -(f_occ * safe_n0), xp=xp
        )
        up_np_mask = is_up[:, :, None] & active_w & (~is_piv_up)
        up_np_hi = xp.where(up_np_mask & deep_up, up_deep_hi, 0.0)
        up_np_lo = xp.where(up_np_mask & deep_up, up_deep_lo, 0.0)
        other_up_hi, other_up_lo = _pair_sum_last_axis(up_np_hi, up_np_lo, xp=xp)
        piv_up_hi, piv_up_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_up_hi, -other_up_lo),
            xp=xp,
        )
        delta_up_hi_deep = xp.where(is_piv_up, piv_up_hi, up_np_hi)
        delta_up_lo_deep = xp.where(is_piv_up, piv_up_lo, up_np_lo)
        delta_up_hi = xp.where(
            is_up[:, :, None] & active_w, xp.where(deep_up, delta_up_hi_deep, -debit_sh), 0.0
        )
        delta_up_lo = xp.where(
            is_up[:, :, None] & active_w, xp.where(deep_up, delta_up_lo_deep, 0.0), 0.0
        )

        piv_sec = xp.argmax(xp.broadcast_to(w, (s_g, p_cnt, k_st)), axis=2)  # [S_g, P]
        is_piv_sec = xp.arange(k_st)[None, None, :] == piv_sec[:, :, None]
        credit_raw = w * m_sec[:, :, None]
        other_credit = xp.sum(xp.where(is_piv_sec, 0.0, credit_raw), axis=2, keepdims=True)
        credit = xp.where(is_piv_sec, m_sec[:, :, None] - other_credit, credit_raw)
        delta_sec_hi = xp.where(is_sec[:, :, None] & active_w, credit, 0.0)
        delta_sec_lo = xp.zeros_like(delta_sec_hi)

        delta_hi = xp.where(
            is_up[:, :, None], delta_up_hi, xp.where(is_sec[:, :, None], delta_sec_hi, 0.0)
        )
        delta_lo = xp.where(
            is_up[:, :, None], delta_up_lo, xp.where(is_sec[:, :, None], delta_sec_lo, 0.0)
        )

    delta_ok = xp.all(xp.isfinite(delta_hi) & xp.isfinite(delta_lo))
    any_nonzero = xp.any(nonzero)
    idx_flat = safe_idx.reshape(-1)
    delta_hi_flat = delta_hi.reshape((s_g, p_cnt * k_st))
    delta_lo_flat = delta_lo.reshape((s_g, p_cnt * k_st))
    if xp is np:
        if bool(any_nonzero):
            out_hi, out_lo = _canonical_split_scatter_add_batched(
                safe_flat, idx_flat, delta_hi_flat, delta_lo_flat, xp=np
            )
            flat_new = out_hi + out_lo
        else:
            flat_new = safe_flat.copy()
    else:
        out_hi, out_lo = _canonical_split_scatter_add_batched(
            safe_flat, idx_flat, delta_hi_flat, delta_lo_flat, xp=xp
        )
        flat_new = xp.where(any_nonzero, _barrier(out_hi + out_lo, xp), safe_flat)

    n1_vox = flat_new[:, safe_idx]  # [S_g, P, K]
    up_pos_ok = xp.all(
        xp.where(is_up[:, :, None] & active_w, (n1_vox > 0.0) & xp.isfinite(n1_vox), True)
    )
    sec_pos_ok = xp.all(
        xp.where(is_sec[:, :, None] & active_w, (n1_vox > 0.0) & xp.isfinite(n1_vox), True)
    )
    safe_n0_up = xp.where(is_up[:, :, None] & active_w, safe_n0, 1.0)
    safe_n1_up = xp.where(
        is_up[:, :, None] & active_w & xp.isfinite(n1_vox) & (n1_vox > 0.0), n1_vox, 1.0
    )
    safe_n0_sec = xp.where(is_sec[:, :, None] & active_w, safe_n0, 1.0)
    safe_n1_sec = xp.where(
        is_sec[:, :, None] & active_w & xp.isfinite(n1_vox) & (n1_vox > 0.0), n1_vox, 1.0
    )

    # -------------------- Uptake branch heat --------------------
    rho_n0_up = safe_n0_up if volume_ratios is None else (safe_rho[None, :, None] * safe_n0_up)
    q_pre_up = (
        rt
        * ds_up
        * xp.sum(
            xp.where(active_w, w * phi_ratio(rho_n0_up, safe_in_up[:, :, None], xp=xp), 0.0),
            axis=2,
        )
    )
    single_active = (k_st == 1) | (xp.sum(active_w, axis=2, keepdims=True) == 1)
    if volume_ratios is None:
        up_div_ok = xp.asarray(True)
        single_tilde_up = safe_out_up[:, :, None]
        one_minus_f = xp.maximum(0.0, 1.0 - w)
    else:
        up_div_ok = xp.all(
            xp.where(
                is_up & (xp.sum(active_w, axis=2) == 1),
                safe_out_up < safe_rho[None, :] * 1e300,
                True,
            )
        )
        safe_out_up_div = xp.where(
            is_up & (safe_out_up < safe_rho[None, :] * 1e300), safe_out_up, 1.0
        )
        single_tilde_up = (safe_out_up_div / safe_rho[None, :])[:, :, None]
        one_minus_f = xp.maximum(0.0, 1.0 - f_occ)
    tilde_n_up = xp.where(single_active, single_tilde_up, gamma[:, :, None] * safe_n0_up)
    tilde_up_pos = xp.isfinite(tilde_n_up) & (tilde_n_up > 0.0)
    safe_tilde_up = xp.where(is_up[:, :, None] & active_w & tilde_up_pos, tilde_n_up, 1.0)
    n1_phi_rem_up = xp.where(
        one_minus_f > 0.0,
        one_minus_f * _n_dst_phi_ratio(safe_n0_up, safe_n1_up, xp=xp),
        0.0,
    )
    n1_phi_gamma = xp.where(
        tilde_up_pos,
        _n_dst_phi_ratio(safe_tilde_up, safe_n1_up, xp=xp),
        safe_n1_up,
    )
    q_ret_up = rt * xp.sum(
        xp.where(active_w, n1_phi_rem_up + f_occ * n1_phi_gamma, 0.0),
        axis=2,
    )

    # -------------------- Secretion branch heat --------------------
    rho_n0_sec = safe_n0_sec if volume_ratios is None else (safe_rho[None, :, None] * safe_n0_sec)
    q_pre_sec = (
        rt
        * safe_in_sec
        * xp.sum(
            xp.where(
                active_w,
                w * secretion_jensen_f(rho_n0_sec / safe_in_sec[:, :, None], eta[:, :, None], xp=xp),
                0.0,
            ),
            axis=2,
        )
    )
    if volume_ratios is None:
        sec_div_ok = xp.asarray(True)
        tilde_n_sec = safe_n0_sec + m_sec[:, :, None]
    else:
        sec_div_ok = xp.all(xp.where(is_sec, m_sec < safe_rho[None, :] * 1e300, True))
        safe_m_sec_div = xp.where(is_sec & (m_sec < safe_rho[None, :] * 1e300), m_sec, 0.0)
        tilde_n_sec = safe_n0_sec + (safe_m_sec_div / safe_rho[None, :])[:, :, None]
    n1_phi_rem_sec = xp.where(
        one_minus_f > 0.0,
        one_minus_f * _n_dst_phi_ratio(safe_n0_sec, safe_n1_sec, xp=xp),
        0.0,
    )
    q_ret_sec = rt * xp.sum(
        xp.where(
            active_w,
            n1_phi_rem_sec + f_occ * _n_dst_phi_ratio(tilde_n_sec, safe_n1_sec, xp=xp),
            0.0,
        ),
        axis=2,
    )

    # -------------------- Combine branches with exact zero-uptake gate --------------------
    q_stencil_sp = xp.where(is_up, q_pre_up + q_ret_up, xp.where(is_sec, q_pre_sec + q_ret_sec, 0.0))

    grid_new = flat_new.reshape((s_g, nz, ny, nx))
    q_stencil_p = species_sum(q_stencil_sp, xp=xp)  # [P]
    df_stage_p = species_sum(df_stage_sp, xp=xp)  # [P]
    mag_stage_s = xp.sum(mag_stage_chem_sp + xp.abs(q_stencil_sp), axis=1)  # [S_g]

    grid_ok = xp.all(xp.isfinite(grid_new) & (grid_new > 0.0))
    heat_ok = xp.all(xp.isfinite(q_stencil_sp) & (q_stencil_sp >= -HEAT_FLOOR_PJ))
    df_ok = xp.all(xp.isfinite(df_stage_sp) & xp.isfinite(mag_stage_chem_sp))
    ok = (
        idx_ok
        & grid_in_ok
        & in_ok
        & out_ok
        & n0_ok
        & delta_ok
        & up_pos_ok
        & sec_pos_ok
        & grid_ok
        & heat_ok
        & df_ok
    )
    if volume_ratios is not None:
        ok = ok & rho_ok & f_ok & up_div_ok & sec_div_ok
    grid_out = xp.where(ok, grid_new, grid)
    return grid_out, q_stencil_p, df_stage_p, mag_stage_s, ok


# ------------------------------------------------------------------ Law A* overlapping staging (FR-84 Phase 2a)

PARTITION_SLACK_ULPS = 16.0


def _canonical_scatter_add_1d(n_voxels: int, indices_flat, values_flat, *, xp):
    """Order-invariant scatter-add of 1D flattened (indices_flat [M], values_flat [M]) into a
    zero-initialized [n_voxels] float64 buffer.

    Sorts lexicographically by (voxel_index, abs(value), value) before accumulating into zero,
    guaranteeing 0-ULP bitwise permutation invariance across all P! port declaration orders in
    both NumPy and compiled JAX (eliminating both sequential-origin rounding flips and
    port-enumeration addition-order drift).

    Wraps the completed zero-buffer scatter in ``jax.lax.optimization_barrier`` under JAX so
    XLA cannot fuse a downstream ``stock + delta`` (or ``1.0 - w``) into a stock-first scatter.
    """
    idx_c = xp.asarray(indices_flat, dtype=xp.int64)
    val_c = xp.where(values_flat == 0.0, 0.0, values_flat)
    if xp is np:
        order = np.lexsort((val_c, np.abs(val_c), idx_c))
        out = np.zeros((n_voxels,), dtype=np.float64)
        np.add.at(out, idx_c[order], val_c[order])
        return out
    import jax

    idx_s, _, val_s = jax.lax.sort((idx_c, xp.abs(val_c), val_c), dimension=0, num_keys=3)
    out = xp.zeros((n_voxels,), dtype=xp.float64).at[idx_s].add(val_s)
    return jax.lax.optimization_barrier(out)


def _canonical_scatter_add_batched(n_voxels: int, indices_flat, values_batched, *, xp):
    """Order-invariant batched scatter-add of (indices_flat [M], values_batched [S_g, M]) into
    a zero-initialized [S_g, n_voxels] float64 buffer.

    Sorts each species row independently by (voxel_index, abs(value), value) before accumulating
    into zero, guaranteeing 0-ULP bitwise permutation invariance across all P! port orders.

    Wraps the completed zero-buffer scatter in ``jax.lax.optimization_barrier`` under JAX so
    XLA cannot fuse a downstream ``stock + delta`` into a stock-first scatter.
    """
    s_g = values_batched.shape[0]
    idx_c = xp.asarray(indices_flat, dtype=xp.int64)
    val_c = xp.where(values_batched == 0.0, 0.0, values_batched)
    if xp is np:
        out = np.zeros((s_g, n_voxels), dtype=np.float64)
        for s in range(s_g):
            v_s = val_c[s]
            order = np.lexsort((v_s, np.abs(v_s), idx_c))
            np.add.at(out[s], idx_c[order], v_s[order])
        return out
    import jax

    idx_2d = xp.broadcast_to(idx_c[None, :], val_c.shape)
    idx_s, _, val_s = jax.lax.sort((idx_2d, xp.abs(val_c), val_c), dimension=-1, num_keys=3)
    s_idx = xp.arange(s_g, dtype=xp.int64)[:, None]
    out = xp.zeros((s_g, n_voxels), dtype=xp.float64).at[s_idx, idx_s].add(val_s)
    return jax.lax.optimization_barrier(out)


def _two_sum_safe(a, b, *, xp):
    """Knuth TwoSum with barriered inputs so XLA LLVM cannot FMA-contract ``a + b``."""
    return two_sum(_barrier(a, xp), _barrier(b, xp), xp=xp)


def _pair_add_safe(a, b, *, xp):
    """Pair addition with barriered inputs so XLA LLVM cannot FMA-contract inner ops."""
    return pair_add(
        (_barrier(a[0], xp), _barrier(a[1], xp)),
        (_barrier(b[0], xp), _barrier(b[1], xp)),
        xp=xp,
    )


def _pair_add_scalar(sa: float, ca: float, sb: float, cb: float) -> tuple[float, float]:
    """Scalar Knuth TwoSum pair addition matching ``pair_add`` bit-for-bit on host."""
    s = sa + sb
    v = s - sa
    e = (sa - (s - v)) + (sb - v)
    c = (ca + cb) + e
    s2 = s + c
    v2 = s2 - s
    e2 = (s - (s2 - v2)) + (c - v2)
    return s2, e2


def _pair_sum_last_axis(hi, lo, *, xp):
    """Fixed-depth O(log2 K) binary ``pair_add`` tree along axis -1 with ``keepdims=True``."""
    s = xp.asarray(hi, dtype=xp.float64)
    c = xp.asarray(lo, dtype=xp.float64)
    k = s.shape[-1]
    if k == 0:
        z = xp.zeros(s.shape[:-1] + (1,), dtype=xp.float64)
        return z, z
    if k == 1:
        return s, c
    while s.shape[-1] > 1:
        w = s.shape[-1]
        half = w // 2
        sn, cn = _pair_add_safe(
            (s[..., : 2 * half : 2], c[..., : 2 * half : 2]),
            (s[..., 1 : 2 * half : 2], c[..., 1 : 2 * half : 2]),
            xp=xp,
        )
        if w % 2 == 1:
            sn = xp.concatenate((sn, s[..., -1:]), axis=-1)
            cn = xp.concatenate((cn, c[..., -1:]), axis=-1)
        s, c = sn, cn
    return s, c


def _canonical_pair_scatter_add_batched(base, indices_flat, values_batched, *, xp):
    """Two-word canonical withdrawal-first batched scatter-add onto ``base`` ``[S_g, n_vox]``.

    Sanitizes nonfinite entries and ``-0.0`` to ``+0.0`` (callers MUST check finiteness of raw
    words before calling), sorts ascending by ``(voxel_index, value)`` so all negative words
    (withdrawals) post before zeros and positive words (credits), and folds each voxel segment
    from ``(base[s, v], 0.0)`` via Knuth ``pair_add``. Returns ``(out_hi, out_lo)`` bit-identical
    across all P! port permutations and between NumPy and compiled JAX.
    """
    s_g, n_vox = base.shape
    m = values_batched.shape[1]
    base_c = xp.where(xp.isfinite(base) & (base != 0.0), base, 0.0)
    if m == 0 or s_g == 0:
        return _barrier(base_c, xp), _barrier(xp.zeros_like(base_c), xp)
    idx_c = xp.asarray(indices_flat, dtype=xp.int64)
    val_c = xp.where(xp.isfinite(values_batched) & (values_batched != 0.0), values_batched, 0.0)
    if xp is np:
        out_hi = base_c.copy()
        out_lo = np.zeros_like(base_c)
        with np.errstate(invalid="ignore", over="ignore"):
            for s in range(s_g):
                v_s = val_c[s]
                order = np.lexsort((v_s, idx_c))
                s_idx = idx_c[order]
                s_val = v_s[order]
                hi_row = out_hi[s]
                lo_row = out_lo[s]
                for j in range(m):
                    v = int(s_idx[j])
                    hi_row[v], lo_row[v] = _pair_add_scalar(
                        float(hi_row[v]), float(lo_row[v]), float(s_val[j]), 0.0
                    )
        return out_hi, out_lo
    import jax

    idx_2d = xp.broadcast_to(idx_c[None, :], (s_g, m))
    idx_s, val_s = jax.lax.sort((idx_2d, val_c), dimension=-1, num_keys=2)
    idx_1d = idx_s[0]
    zero_s = xp.zeros((s_g,), dtype=xp.float64)

    def _seg_step(carry, elem):
        prev_idx, acc_hi, acc_lo = carry
        cur_idx, x_val = elem
        same = cur_idx == prev_idx
        start_hi = xp.where(same, acc_hi, base_c[:, cur_idx])
        start_lo = xp.where(same, acc_lo, zero_s)
        new_hi, new_lo = _pair_add_safe((start_hi, start_lo), (x_val, zero_s), xp=xp)
        return (cur_idx, new_hi, new_lo), (new_hi, new_lo)

    init = (xp.asarray(-1, dtype=xp.int64), zero_s, zero_s)
    _, (scan_hi_t, scan_lo_t) = jax.lax.scan(_seg_step, init, (idx_1d, val_s.T))
    scan_hi = scan_hi_t.T  # [S_g, M]
    scan_lo = scan_lo_t.T  # [S_g, M]
    is_seg_end = xp.concatenate(
        (idx_1d[:-1] != idx_1d[1:], xp.ones((1,), dtype=bool)), axis=0
    )
    touched = (
        xp.zeros((n_vox,), dtype=xp.float64)
        .at[idx_1d]
        .add(xp.where(is_seg_end, 1.0, 0.0))
        > 0.0
    )
    seg_hi_vox = xp.zeros((s_g, n_vox), dtype=xp.float64).at[:, idx_1d].add(
        xp.where(is_seg_end[None, :], scan_hi, 0.0)
    )
    seg_lo_vox = xp.zeros((s_g, n_vox), dtype=xp.float64).at[:, idx_1d].add(
        xp.where(is_seg_end[None, :], scan_lo, 0.0)
    )
    out_hi = _barrier(xp.where(touched[None, :], seg_hi_vox, base_c), xp)
    out_lo = _barrier(seg_lo_vox, xp)
    return out_hi, out_lo


def _canonical_split_scatter_add_batched(
    base, indices_flat, delta_hi_flat, delta_lo_flat, *, xp
):
    """Two-word canonical withdrawal-first scatter-add of split updates
    ``(delta_hi_flat, delta_lo_flat)`` onto ``base`` ``[S_g, n_vox]``."""
    idx_both = xp.concatenate((indices_flat, indices_flat), axis=0)
    val_both = xp.concatenate((delta_hi_flat, delta_lo_flat), axis=1)
    return _canonical_pair_scatter_add_batched(base, idx_both, val_both, xp=xp)


def _n_dst_phi_ratio(n_src, n_dst, *, xp):
    """Overflow-free n_dst * phi(n_src / n_dst) >= 0 across the full FP64 dynamic range.

    Avoids evaluating n_src / n_dst when n_src / n_dst > 1e50 (using the exact identity
    n_dst * phi(n_src / n_dst) = n_src * (ln(n_src) - ln(n_dst) - 1) + n_dst).
    """
    valid = xp.isfinite(n_src) & xp.isfinite(n_dst) & (n_src > 0.0) & (n_dst > 0.0)
    s = xp.where(valid, n_src, 1.0)
    d = xp.where(valid, n_dst, 1.0)
    huge = d < s * 1e-50
    mid_s = xp.where(huge, 1.0, s)
    mid_d = xp.where(huge, 1.0, d)
    val_mid = mid_d * phi_ratio(mid_s, mid_d, xp=xp)
    val_huge = s * (xp.log(s) - xp.log(d) - 1.0) + d
    return xp.where(valid, xp.where(huge, val_huge, val_mid), 0.0)


def _n_dst_phi_delta(n_src, n_dst, dm, *, xp):
    """Cancellation-free, overflow-free n_dst * phi(n_src / n_dst) >= 0 where `dm = n_src - n_dst`
    is known directly without bulk cancellation.

    Eliminates O(V_b * eps) rounding in macroscopic finite_reservoir mixing and Bregman heat while
    falling back to the exact log-difference form in extreme ratio tails (> 1e50) with zero
    warnings in both NumPy and JAX.
    """
    valid = (
        xp.isfinite(n_src)
        & xp.isfinite(n_dst)
        & xp.isfinite(dm)
        & (n_src > 0.0)
        & (n_dst > 0.0)
    )
    s = xp.where(valid, n_src, 1.0)
    d = xp.where(valid, n_dst, 1.0)
    delta = xp.where(valid, dm, 0.0)
    huge = (d < s * 1e-50) | (xp.abs(delta) > d * 1e50)
    mid_s = xp.where(huge, 1.0, s)
    mid_d = xp.where(huge, 1.0, d)
    mid_delta = xp.where(huge, 0.0, delta)
    e = mid_delta / mid_d
    ratio = mid_s / mid_d
    val_mid = mid_d * ideal_mixing.phi(e, ratio, xp=xp)
    val_huge = s * (xp.log(s) - xp.log(d) - 1.0) + d
    return xp.where(valid, xp.where(huge, val_huge, val_mid), 0.0)


def compute_overlap_partitions(indices, weights, n_voxels: int, *, volume_ratios=None, xp):
    """Compute O(V + PK log(PK)) order-invariant voxel overlap sums W_v (or voxel occupancy
    demands D_v = sum_{p,k: v} rho_p w_{p,k} when `volume_ratios` is given) and per-port scalar
    volume-partition factors sigma_p = (max_{k: f_{p,k} > 0} max(1.0, D_{v_{p,k}}))^{-1} in (0, 1].

    Guarantees sum_{p,k: v} sigma_p * (rho_p * w_{p,k}) <= 1 unconditionally
    (docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §2.3 Lemma 1) without O(P^2 K^2) tensors, and
    accumulates D_v in canonical sorted order for 0-ULP bitwise permutation invariance across all
    P! port declaration orders.

    `indices`, `weights`: [P, K]; `n_voxels`: total flat voxel count V = Nx * Ny * Nz.
    Returns (sigma [P], d_vox [V]).
    """
    idx_ok = xp.all((indices >= 0) & (indices < n_voxels))
    w_ok = xp.all(xp.isfinite(weights) & (weights >= 0.0))
    safe_idx = xp.where((indices >= 0) & (indices < n_voxels), indices, 0)
    safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)

    if volume_ratios is None:
        w_vox = _canonical_scatter_add_1d(n_voxels, safe_idx.reshape(-1), safe_w.reshape(-1), xp=xp)
        active = safe_w > 0.0
        w_gathered = w_vox[safe_idx]  # [P, K]
        denom = xp.max(xp.where(active, xp.maximum(1.0, w_gathered), 1.0), axis=1)  # [P]
        valid = idx_ok & w_ok & xp.all(xp.isfinite(denom) & (denom >= 1.0))
        sigma = xp.where(valid, 1.0 / denom, xp.nan)
        return sigma, w_vox

    rho = xp.asarray(volume_ratios, dtype=xp.float64)
    rho_ok = xp.all(xp.isfinite(rho) & (rho > 0.0))
    safe_rho = xp.where(xp.isfinite(rho) & (rho > 0.0), rho, 1.0)
    occ = safe_rho[:, None] * safe_w  # [P, K]
    d_vox = _canonical_scatter_add_1d(n_voxels, safe_idx.reshape(-1), occ.reshape(-1), xp=xp)
    active = occ > 0.0
    d_gathered = d_vox[safe_idx]  # [P, K]
    denom = xp.max(xp.where(active, xp.maximum(1.0, d_gathered), 1.0), axis=1)  # [P]
    valid = idx_ok & w_ok & rho_ok & xp.all(xp.isfinite(denom) & (denom >= 1.0))
    sigma = xp.where(valid, 1.0 / denom, xp.nan)
    return sigma, d_vox


def sample_ports_partitioned(grid, indices, weights, sigma, *, volume_ratios=None, xp):
    """Sample Law A* volume-partitioned footprint stocks n_stage_in [S_g, P] directly from
    raw grid [S_g, Nz, Ny, Nx]:

        n_{s,o_p}^{in} = (sigma_p * rho_p) * sum_k w_{p,k} * N_{s,v_{p,k}} = (sigma_p * V_{0,p}) * C_{s,p}^{sample}.
    """
    if volume_ratios is None:
        return sigma[None, :] * sample_ports(grid, indices, weights, xp=xp)
    return (sigma * volume_ratios)[None, :] * sample_ports(grid, indices, weights, xp=xp)


def unstage_ports_overlapping(
    grid,
    indices,
    weights,
    sigma,
    n_stage_in,
    n_stage_out,
    voxel_volume_pL,
    temperature_K,
    *,
    active_port_mask=None,
    volume_ratios=None,
    xp,
):
    """Simultaneous 0-ULP permutation-invariant multi-port unstaging under Law A*
    (Volume-Partitioned Simultaneous Finite Staging, Theorem 3-Multi,
    docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §2.3) using canonical sorted zero-buffer
    scatter-add.

    `grid`: [S_g, Nz, Ny, Nx]; `indices`, `weights`: [P, K]; `sigma`: [P] in (0, 1];
    `n_stage_in`, `n_stage_out`: [S_g, P].
    Returns (grid_out [S_g, Nz, Ny, Nx], q_stencil_p [P], df_stage_p [P],
    mag_stage_s [S_g], slot_debit_fmol [S_g, P, K], ok_scalar_bool).
    """
    s_g, nz, ny, nx = grid.shape
    n_vox = nz * ny * nx
    p_cnt, k_st = indices.shape
    rt = 1e-3 * R * temperature_K

    idx_ok = xp.all((indices >= 0) & (indices < n_vox))
    w_ok = xp.all(xp.isfinite(weights) & (weights >= 0.0))
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    grid_in_ok = xp.all(xp.isfinite(grid) & (grid > 0.0))
    if active_port_mask is None:
        in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
        out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)
    else:
        port_act = xp.asarray(active_port_mask, dtype=bool)
        act_sp = port_act[None, :]
        in_ok = xp.all(
            xp.where(act_sp, xp.isfinite(n_stage_in) & (n_stage_in > 0.0), xp.isfinite(n_stage_in))
        )
        out_ok = xp.all(
            xp.where(
                act_sp, xp.isfinite(n_stage_out) & (n_stage_out > 0.0), xp.isfinite(n_stage_out)
            )
        )

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(port_act[:, None] & xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(act_sp & xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_out = xp.where(
            act_sp & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0
        )

    if volume_ratios is None:
        rho_ok = xp.asarray(True)
        s_scale = safe_sigma
    else:
        rho = xp.asarray(volume_ratios, dtype=xp.float64)
        rho_ok = xp.all(xp.isfinite(rho) & (rho > 0.0))
        safe_rho = xp.where(xp.isfinite(rho) & (rho > 0.0), rho, 1.0)
        s_scale = safe_sigma * safe_rho

    flat = grid.reshape((s_g, n_vox))
    safe_flat = xp.where(xp.isfinite(flat) & (flat > 0.0), flat, 1.0)
    n0 = flat[:, safe_idx]  # [S_g, P, K]
    n0_ok = xp.all(xp.isfinite(n0) & (n0 > 0.0))
    safe_n0 = safe_flat[:, safe_idx]  # [S_g, P, K]

    w = safe_w[None, :, :]  # [1, P, K]
    active_w = w > 0.0
    w_tilde = s_scale[None, :, None] * w  # [1, P, K]
    v_eff = s_scale[None, :] * voxel_volume_pL  # [1, P]

    ds = safe_in - safe_out  # [S_g, P], > 0 uptake, < 0 secretion
    nonzero = safe_in != safe_out
    is_up = safe_in > safe_out
    is_sec = safe_in < safe_out
    d_port_hi_raw, d_port_lo_raw = _two_sum_safe(safe_out, -safe_in, xp=xp)
    d_port_hi = xp.where(nonzero, d_port_hi_raw, 0.0)
    d_port_lo = xp.where(nonzero, d_port_lo_raw, 0.0)

    # Exact staging-node inner free-energy change at effective volume V_{o_p}^{eff} = sigma_p V_{0,p}
    df_stage_sp = xp.where(
        nonzero,
        ideal_dF_endpoints_pJ(safe_in, safe_out, v_eff, temperature_K, xp=xp),
        0.0,
    )
    mag_stage_chem_sp = xp.where(
        nonzero,
        ideal_dF_endpoints_magnitude_pJ(safe_in, safe_out, v_eff, temperature_K, xp=xp),
        0.0,
    )

    # -------------------- Uptake branch (dS > 0) --------------------
    ds_up = xp.where(is_up, ds, 0.0)  # [S_g, P]
    safe_in_up = xp.where(is_up, safe_in, 1.0)
    safe_out_up = xp.where(is_up, safe_out, 1.0)
    gamma = safe_out_up / safe_in_up  # [S_g, P], strictly in (0, 1] without secretion overflow
    # alpha_{s,p,k} = (s_p * w_{p,k} * N_{s,v_{p,k}}) / n_{s,o_p}^{in}
    alpha_num = xp.where(is_up[:, :, None] & active_w, w_tilde * safe_n0, 0.0)
    alpha_den = _barrier(xp.broadcast_to(safe_in_up[:, :, None], alpha_num.shape), xp)
    alpha = alpha_num / alpha_den

    # C_k / C_p^{sample} = (s_p * N_k) / n_in (avoids dividing n_in by s_p)
    sig_n0_up = xp.where(is_up[:, :, None] & active_w, s_scale[None, :, None] * safe_n0, 1.0)
    q_pre_up = (
        rt
        * ds_up
        * xp.sum(
            xp.where(active_w, w * phi_ratio(sig_n0_up, safe_in_up[:, :, None], xp=xp), 0.0),
            axis=2,
        )
    )
    single_active = (k_st == 1) | (xp.sum(active_w, axis=2, keepdims=True) == 1)
    up_div_ok = xp.all(
        xp.where(
            is_up & (xp.sum(active_w, axis=2) == 1),
            safe_out_up < s_scale[None, :] * 1e300,
            True,
        )
    )
    safe_out_up_div = xp.where(
        is_up & (safe_out_up < s_scale[None, :] * 1e300), safe_out_up, 1.0
    )
    tilde_n_up = xp.where(
        single_active,
        (safe_out_up_div / s_scale[None, :])[:, :, None],
        gamma[:, :, None] * safe_n0,
    )  # [S_g, P, K]

    # -------------------- Secretion branch (dS < 0, M = -dS > 0) --------------------
    m_sec = xp.where(is_sec, -ds, 0.0)  # [S_g, P]
    safe_in_sec = xp.where(is_sec, safe_in, 1.0)
    # Guard huge eta (> 1e100) BEFORE dividing: for eta >= 1e100, (1 + eta)*phi((u+eta)/(1+eta))
    # = O(1/eta) < 1e-100, so f_sec(u, eta) == phi(u) to well beyond FP64 precision with 0 warnings.
    huge_eta = is_sec & (safe_in_sec <= m_sec * 1e-100)
    safe_eta_num = xp.where(is_sec & ~huge_eta, m_sec, 0.0)
    safe_eta_den = xp.where(is_sec & ~huge_eta, safe_in_sec, 1.0)
    eta = safe_eta_num / safe_eta_den  # [S_g, P], strictly finite in [0, 1e100]

    sig_n0_sec = xp.where(is_sec[:, :, None] & active_w, s_scale[None, :, None] * safe_n0, 1.0)
    # Mask BOTH numerator and denominator before dividing so padded/inactive slots and huge_eta
    # entries never trigger overflow warnings even at subnormal n_in (~1e-308).
    mask_sec_norm = is_sec[:, :, None] & (~huge_eta[:, :, None]) & active_w
    u_sec_num = xp.where(mask_sec_norm, sig_n0_sec, 1.0)
    u_sec_den = xp.where(mask_sec_norm, safe_in_sec[:, :, None], 1.0)
    huge_u_sec = mask_sec_norm & (u_sec_den <= u_sec_num * 1e-150)
    u_sec_normal = xp.where(huge_u_sec, 1.0, u_sec_num) / xp.where(huge_u_sec, 1.0, u_sec_den)
    # Guard tiny u_sec -> 0+ (including XLA CPU subnormal flush to 0.0) using the exact continuous
    # limit lim_{u->0+} f_sec(u, eta) = eta * ln(1 + 1 / eta) > 0, so neither JAX subnormal flush
    # nor FP64 underflow can silently drop voxel heat through secretion_jensen_f's (u > 0) gate.
    tiny_u_sec = mask_sec_norm & (
        (u_sec_normal <= 0.0)
        | (
            (u_sec_num <= u_sec_den * 1e-30)
            & (u_sec_num <= m_sec[:, :, None] * 1e-30)
        )
    )
    safe_eta_b = xp.where(mask_sec_norm & (eta[:, :, None] > 0.0), eta[:, :, None], 1.0)
    f_sec_tiny = xp.where(
        safe_eta_b > 1.0,
        safe_eta_b * xp.log1p(1.0 / xp.where(safe_eta_b > 1.0, safe_eta_b, 1.0)),
        safe_eta_b * (xp.log1p(safe_eta_b) - xp.log(safe_eta_b)),
    )
    u_for_jensen = xp.where(tiny_u_sec | huge_u_sec, 1.0, u_sec_normal)
    f_sec_normal = xp.where(
        tiny_u_sec,
        f_sec_tiny,
        secretion_jensen_f(u_for_jensen, eta[:, :, None], xp=xp),
    )
    term_sec_normal = safe_in_sec[:, :, None] * f_sec_normal
    term_sec_huge_u = xp.maximum(
        0.0,
        _n_dst_phi_ratio(sig_n0_sec, safe_in_sec[:, :, None], xp=xp)
        - _n_dst_phi_ratio(
            sig_n0_sec + m_sec[:, :, None],
            xp.where(is_sec, safe_out, 1.0)[:, :, None],
            xp=xp,
        ),
    )
    term_sec_huge = _n_dst_phi_ratio(sig_n0_sec, safe_in_sec[:, :, None], xp=xp)
    term_sec = xp.where(
        huge_eta[:, :, None],
        term_sec_huge,
        xp.where(huge_u_sec, term_sec_huge_u, term_sec_normal),
    )
    q_pre_sec = rt * xp.sum(
        xp.where(is_sec[:, :, None] & active_w, w * term_sec, 0.0),
        axis=2,
    )
    sec_div_ok = xp.all(xp.where(is_sec, m_sec < s_scale[None, :] * 1e300, True))
    safe_m_sec_div = xp.where(is_sec & (m_sec < s_scale[None, :] * 1e300), m_sec, 0.0)
    tilde_n_sec = safe_n0 + (safe_m_sec_div / s_scale[None, :])[:, :, None]  # [S_g, P, K]

    # -------------------- Two-word slot updates & 1-word debit export --------------------
    if k_st == 1:
        delta_hi = xp.where(nonzero[:, :, None] & active_w, d_port_hi[:, :, None], 0.0)
        delta_lo = xp.where(nonzero[:, :, None] & active_w, d_port_lo[:, :, None], 0.0)
    else:
        piv_up = xp.argmax(alpha, axis=2)  # [S_g, P]
        is_piv_up = xp.arange(k_st)[None, None, :] == piv_up[:, :, None]
        deep_up = safe_out_up[:, :, None] < 0.5 * safe_in_up[:, :, None]
        up_deep_hi, up_deep_lo = _two_sum_safe(
            alpha * safe_out_up[:, :, None], -(w_tilde * safe_n0), xp=xp
        )
        up_sh_hi = -(alpha * ds_up[:, :, None])
        up_np_mask = is_up[:, :, None] & active_w & (~is_piv_up)
        up_np_hi = xp.where(up_np_mask, xp.where(deep_up, up_deep_hi, up_sh_hi), 0.0)
        up_np_lo = xp.where(up_np_mask, xp.where(deep_up, up_deep_lo, 0.0), 0.0)
        other_up_hi, other_up_lo = _pair_sum_last_axis(up_np_hi, up_np_lo, xp=xp)
        piv_up_hi, piv_up_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_up_hi, -other_up_lo),
            xp=xp,
        )
        delta_up_hi = xp.where(
            is_up[:, :, None] & active_w, xp.where(is_piv_up, piv_up_hi, up_np_hi), 0.0
        )
        delta_up_lo = xp.where(
            is_up[:, :, None] & active_w, xp.where(is_piv_up, piv_up_lo, up_np_lo), 0.0
        )

        piv_sec = xp.argmax(xp.broadcast_to(w, (s_g, p_cnt, k_st)), axis=2)  # [S_g, P]
        is_piv_sec = xp.arange(k_st)[None, None, :] == piv_sec[:, :, None]
        sec_np_mask = is_sec[:, :, None] & active_w & (~is_piv_sec)
        sec_np_hi = xp.where(sec_np_mask, w * m_sec[:, :, None], 0.0)
        sec_np_lo = xp.zeros_like(sec_np_hi)
        other_sec_hi, other_sec_lo = _pair_sum_last_axis(sec_np_hi, sec_np_lo, xp=xp)
        piv_sec_hi, piv_sec_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_sec_hi, -other_sec_lo),
            xp=xp,
        )
        delta_sec_hi = xp.where(
            is_sec[:, :, None] & active_w, xp.where(is_piv_sec, piv_sec_hi, sec_np_hi), 0.0
        )
        delta_sec_lo = xp.where(
            is_sec[:, :, None] & active_w, xp.where(is_piv_sec, piv_sec_lo, 0.0), 0.0
        )

        delta_hi = xp.where(
            is_up[:, :, None], delta_up_hi, xp.where(is_sec[:, :, None], delta_sec_hi, 0.0)
        )
        delta_lo = xp.where(
            is_up[:, :, None], delta_up_lo, xp.where(is_sec[:, :, None], delta_sec_lo, 0.0)
        )

    slot_debit = xp.where(
        nonzero[:, :, None] & active_w & (delta_hi != 0.0), -delta_hi, 0.0
    )  # [S_g, P, K]
    w_tilde_act = xp.where(nonzero[:, :, None] & active_w, w_tilde, 0.0)  # [S_g, P, K]

    # ------------------- Canonical two-word withdrawal-first voxel scatter-add -------------------
    any_nonzero = xp.any(nonzero)
    idx_flat = safe_idx.reshape(-1)  # [P * K]
    delta_hi_flat = delta_hi.reshape((s_g, p_cnt * k_st))
    delta_lo_flat = delta_lo.reshape((s_g, p_cnt * k_st))
    w_act_flat = w_tilde_act.reshape((s_g, p_cnt * k_st))
    ones_vox = xp.ones((s_g, n_vox), dtype=xp.float64)
    if xp is np:
        if bool(any_nonzero):
            out_hi, out_lo = _canonical_split_scatter_add_batched(
                safe_flat, idx_flat, delta_hi_flat, delta_lo_flat, xp=np
            )
            flat_new = out_hi + out_lo
            w_tilde_act_vox = _canonical_scatter_add_batched(n_vox, idx_flat, w_act_flat, xp=np)
            w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
                ones_vox, idx_flat, -w_act_flat, xp=np
            )
            w_rem_exact = w_rem_hi + w_rem_lo
        else:
            w_tilde_act_vox = np.zeros((s_g, n_vox), dtype=np.float64)
            w_rem_exact = np.ones((s_g, n_vox), dtype=np.float64)
            flat_new = safe_flat.copy()
    else:
        out_hi, out_lo = _canonical_split_scatter_add_batched(
            safe_flat, idx_flat, delta_hi_flat, delta_lo_flat, xp=xp
        )
        w_tilde_act_vox_raw = _canonical_scatter_add_batched(n_vox, idx_flat, w_act_flat, xp=xp)
        w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
            ones_vox, idx_flat, -w_act_flat, xp=xp
        )
        flat_new = xp.where(any_nonzero, _barrier(out_hi + out_lo, xp), safe_flat)
        w_tilde_act_vox = xp.where(
            any_nonzero,
            w_tilde_act_vox_raw,
            xp.zeros((s_g, n_vox), dtype=xp.float64),
        )
        w_rem_exact = xp.where(any_nonzero, _barrier(w_rem_hi + w_rem_lo, xp), ones_vox)

    part_ok = xp.all(
        xp.isfinite(w_tilde_act_vox)
        & xp.isfinite(w_rem_exact)
        & (w_rem_exact >= -PARTITION_SLACK_ULPS * np.finfo(float).eps)
    )

    # -------------------- Exact O(S_g (V + P K)) per-port attributed return heat --------------------
    n1_vox = flat_new[:, safe_idx]  # [S_g, P, K]
    up_pos_ok = xp.all(
        xp.where(is_up[:, :, None] & active_w, xp.isfinite(n1_vox) & (n1_vox > 0.0), True)
    )
    sec_pos_ok = xp.all(
        xp.where(is_sec[:, :, None] & active_w, xp.isfinite(n1_vox) & (n1_vox > 0.0), True)
    )
    safe_n1_vox = xp.where(
        nonzero[:, :, None] & active_w & xp.isfinite(n1_vox) & (n1_vox > 0.0),
        n1_vox,
        1.0,
    )

    tilde_n = xp.where(
        is_up[:, :, None],
        tilde_n_up,
        xp.where(is_sec[:, :, None], tilde_n_sec, safe_n0),
    )
    tilde_pos = xp.isfinite(tilde_n) & (tilde_n > 0.0)
    tilde_ok = (
        up_div_ok
        & xp.all(
            xp.where(is_up[:, :, None] & active_w, xp.isfinite(tilde_n) & (tilde_n >= 0.0), True)
        )
        & xp.all(xp.where(is_sec[:, :, None] & active_w, tilde_pos, True))
    )
    safe_tilde = xp.where(nonzero[:, :, None] & active_w & tilde_pos, tilde_n, 1.0)
    # Under extreme uptake, gamma * n0 can underflow to 0.0 while gamma > 0; lim_{r->0+} n1 * phi(r) = n1.
    n1_phi_port = xp.where(
        tilde_pos,
        _n_dst_phi_ratio(safe_tilde, safe_n1_vox, xp=xp),
        safe_n1_vox,
    )
    q_ret_port_sp = rt * xp.sum(
        xp.where(nonzero[:, :, None] & active_w, w_tilde * n1_phi_port, 0.0),
        axis=2,
    )

    act_vox = w_tilde_act_vox > 0.0
    w_rem_vox = xp.maximum(0.0, w_rem_exact)
    safe_w_act_vox = xp.where(act_vox, w_tilde_act_vox, 1.0)
    safe_flat_new = xp.where(
        act_vox & xp.isfinite(flat_new) & (flat_new > 0.0),
        flat_new,
        1.0,
    )
    q_rem_vox = xp.where(
        act_vox & (w_rem_vox > 0.0),
        rt * w_rem_vox * _n_dst_phi_ratio(safe_flat, safe_flat_new, xp=xp),
        0.0,
    )
    # Share w_tilde_{s,p,k} / W_tilde_act_{s,v} is bounded in [0, 1], avoiding q_rem / tiny_W overflow.
    share_sp = xp.where(
        nonzero[:, :, None] & active_w,
        w_tilde_act / safe_w_act_vox[:, safe_idx],
        0.0,
    )
    q_ret_rem_sp = xp.sum(share_sp * q_rem_vox[:, safe_idx], axis=2)  # [S_g, P]

    q_pre_sp = xp.where(is_up, q_pre_up, xp.where(is_sec, q_pre_sec, 0.0))
    q_stencil_sp = xp.where(nonzero, q_pre_sp + q_ret_port_sp + q_ret_rem_sp, 0.0)

    grid_new = flat_new.reshape((s_g, nz, ny, nx))
    q_stencil_p = species_sum(q_stencil_sp, xp=xp)  # [P]
    df_stage_p = species_sum(df_stage_sp, xp=xp)  # [P]
    # Canonical sorted sum over ports so mag_stage_s is also bitwise permutation-invariant
    mag_terms = mag_stage_chem_sp + xp.abs(q_stencil_sp)
    mag_stage_s = xp.sum(xp.sort(mag_terms, axis=1), axis=1)  # [S_g]

    grid_ok = xp.all(xp.isfinite(grid_new) & (grid_new > 0.0))
    heat_ok = xp.all(xp.isfinite(q_stencil_sp) & (q_stencil_sp >= -HEAT_FLOOR_PJ))
    df_ok = xp.all(xp.isfinite(df_stage_sp) & xp.isfinite(mag_stage_chem_sp))
    debit_ok = xp.all(xp.isfinite(delta_hi) & xp.isfinite(delta_lo) & xp.isfinite(slot_debit))
    ok = (
        idx_ok
        & w_ok
        & sigma_ok
        & grid_in_ok
        & in_ok
        & out_ok
        & n0_ok
        & part_ok
        & up_pos_ok
        & sec_pos_ok
        & sec_div_ok
        & tilde_ok
        & grid_ok
        & heat_ok
        & df_ok
        & debit_ok
    )
    if volume_ratios is not None:
        ok = ok & rho_ok
    grid_out = xp.where(ok, grid_new, grid)
    slot_debit_out = xp.where(ok, slot_debit, 0.0)
    return grid_out, q_stencil_p, df_stage_p, mag_stage_s, slot_debit_out, ok


# ------------------------------------------------------------------ Phase 2b buffered & facilitated continuum kernels

FACILITATED_NEWTON_STEPS = 24
FACILITATED_STEP_CAP = 4.0
FACILITATED_FULL_STEP = 0.25
FACILITATED_LINE_LADDER = (1.0, 0.5, 0.25, 0.125, 0.0625)
FACILITATED_RESIDUAL_RTOL = rpb.RESIDUAL_RTOL
_LOG_EXP_CLIP = 700.0


class BufferedClosureParams(NamedTuple):
    """Static + bound closure parameters for Phase 2b buffered exterior voxels.

    `is_general`: static Python bool (False for v1 cells.kind.rapid_proton_buffer@1, True for
    cells.binding.rapid_binding@1).
    `is_b4`: bool or scalar bool array (True when monoprotic: v1 or rapid_binding path='b4').
    `lig_idx`, `bind_idx`, `unheld_idx`: static-shape 1D int64 indices into grid species [0..S_g-1].
    """

    is_general: bool
    is_b4: object
    lig_idx: object  # [L_g] int64
    bind_idx: object  # [B_g] int64
    unheld_idx: object  # [U_g] int64
    k_mM: object  # [B_g] float64 (v1 / b4)
    k_on: object  # [B_g] float64 (v1)
    mu_base_prime: object  # [B_g] float64 (v1 mu_B/RT - ln c0)
    counts: object  # [B_g, F_g, L_g] float64 (general)
    present: object  # [B_g, F_g] bool (general)
    log_beta: object  # [B_g, F_g] float64 (general)
    comp_l: object  # [L_g, L_g] float64 (general)
    comp_b: object  # [L_g, B_g] float64 (general)
    margin_vertices: object  # [V_m, L_g] float64 (general)
    step_matrix: object  # [N_sp, N_st] float64 (general)
    step_from: object  # [N_st] int64 (general)
    step_ligand: object  # [N_st] int64 (general)
    step_kon: object  # [N_st] float64 (general)
    conservation: object  # [L_g + B_g, N_sp] float64 (general)


def _c_dst_phi_ratio(c_src, c_dst, *, xp):
    """Overflow- and warning-free c_dst * phi(c_src / c_dst) >= 0 with exact 0 -> c_dst limit."""
    pos_dst = xp.isfinite(c_dst) & (c_dst > 0.0)
    pos_src = xp.isfinite(c_src) & (c_src > 0.0)
    zero_src = xp.isfinite(c_src) & (c_src == 0.0)
    return xp.where(
        pos_dst & pos_src,
        _n_dst_phi_ratio(c_src, c_dst, xp=xp),
        xp.where(pos_dst & zero_src, c_dst, 0.0),
    )


def _rate_heat_pair_guarded(c_a, c_b, *, xp):
    """Overflow- and warning-free (c_a - c_b) * ln(c_a / c_b) >= 0 across full FP64 range."""
    valid = xp.isfinite(c_a) & xp.isfinite(c_b) & (c_a > 0.0) & (c_b > 0.0)
    sa = xp.where(valid, c_a, 1.0)
    sb = xp.where(valid, c_b, 1.0)
    hi = xp.maximum(sa, sb)
    lo = xp.minimum(sa, sb)
    diff = hi - lo
    huge = lo < hi * 1e-150
    safe_lo = xp.where(huge, 1.0, lo)
    safe_diff = xp.where(huge, 0.0, diff)
    log_ratio = xp.where(huge, xp.log(hi) - xp.log(lo), xp.log1p(safe_diff / safe_lo))
    return xp.where(valid, diff * log_ratio, 0.0)


def _place_rows(arr_s_rest, idx_1d, values, *, xp):
    """Place values [M, ...] at species indices idx_1d [M] into arr_s_rest [S_g, ...]."""
    if values.shape[0] == 0:
        return arr_s_rest
    if xp is np:
        out = arr_s_rest.copy()
        out[idx_1d] = values
        return out
    return arr_s_rest.at[idx_1d].set(values)


def _gather_rows(arr_s_rest, idx_1d, *, xp):
    """Gather [M, ...] slice at species indices idx_1d [M] from arr_s_rest [S_g, ...]."""
    if idx_1d.shape[0] == 0:
        return xp.zeros((0,) + arr_s_rest.shape[1:], dtype=arr_s_rest.dtype)
    return arr_s_rest[idx_1d]


def solve_buffered_equilibrium(tot_l_mM, tot_b_mM, bp: BufferedClosureParams, *, xp):
    """Vectorized per-voxel rapid-binding equilibrium solve reusing rapid_proton_buffer /
    rapid_binding verbatim.

    Inputs: `tot_l_mM [L_g, ...]`, `tot_b_mM [B_g, ...]` (mM).
    Returns: `(u [L_g, ...], x [L_g, ...], forms [B_g, F_g, ...], ok [...])`.
    For v1 monoprotic: `L_g = 1`, `F_g = 2`, `forms[:, 0]` is base `b_k` and `forms[:, 1]` is acid `a_k`.
    """
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    tail = tot_l_mM.shape[1:]
    if not bp.is_general:
        k = bp.k_mM.reshape((b_g,) + (1,) * len(tail))
        h, ok = rpb.free_proton(tot_l_mM[0], tot_b_mM, k, xp=xp)
        pos_h = ok & xp.isfinite(h) & (h > 0.0)
        safe_h = xp.where(pos_h, h, 1.0)
        safe_b = xp.where(xp.isfinite(tot_b_mM) & (tot_b_mM >= 0.0), tot_b_mM, 0.0)
        denom = safe_h[None, ...] + k
        acid = safe_b * safe_h[None, ...] / denom
        base = safe_b * k / denom
        forms = xp.stack((base, acid), axis=1)
        u = xp.log(safe_h)[None, ...]
        x = safe_h[None, ...]
        ok_all = (
            pos_h
            & xp.all(xp.isfinite(forms) & (forms >= 0.0), axis=(0, 1))
            & xp.all(xp.isfinite(u), axis=0)
        )
        return u, x, forms, ok_all

    m_cnt = int(np.prod(tail)) if tail else 1
    tl_flat = tot_l_mM.reshape((l_g, m_cnt))
    tb_flat = tot_b_mM.reshape((b_g, m_cnt))
    held = xp.ones((l_g, m_cnt), dtype=bool)
    comp_l = xp.broadcast_to(bp.comp_l[:, :, None], (l_g, l_g, m_cnt))
    comp_b = xp.broadcast_to(bp.comp_b[:, :, None], (l_g, b_g, m_cnt))
    u_flat, ok_flat = rb.free_ligands(
        tl_flat,
        tb_flat,
        bp.log_beta,
        bp.counts,
        bp.present,
        held,
        comp_l,
        comp_b,
        vertices=bp.margin_vertices,
        xp=xp,
    )
    ok_flat = ok_flat & xp.all(xp.isfinite(tl_flat) & (tl_flat > 0.0), axis=0)
    safe_u = xp.where(ok_flat[None, :] & xp.isfinite(u_flat), u_flat, 0.0)
    safe_tb = xp.where(xp.isfinite(tb_flat) & (tb_flat >= 0.0), tb_flat, 0.0)
    x_flat, forms_flat = rb.speciation(
        safe_u, safe_tb, bp.log_beta, bp.counts, bp.present, xp=xp
    )
    ok_flat = (
        ok_flat
        & xp.all(xp.isfinite(u_flat), axis=0)
        & xp.all(xp.isfinite(x_flat) & (x_flat > 0.0), axis=0)
        & xp.all(xp.isfinite(forms_flat) & (forms_flat >= 0.0), axis=(0, 1))
    )
    f_g = bp.present.shape[1]
    return (
        safe_u.reshape((l_g,) + tail),
        x_flat.reshape((l_g,) + tail),
        forms_flat.reshape((b_g, f_g) + tail),
        ok_flat.reshape(tail),
    )


def speciation_divergence_split(x_src, forms_src, x_dst, forms_dst, bp: BufferedClosureParams, *, xp):
    """Per-ligand `[L_g, ...]` and per-binder `[B_g, ...]` manifestly non-negative terms of
    Phi_spec(c_src || c_dst) >= 0 (docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §3.2)."""
    phi_l = _c_dst_phi_ratio(x_src, x_dst, xp=xp)
    if bp.is_general:
        pres = bp.present.reshape(bp.present.shape + (1,) * (forms_src.ndim - 2))
        phi_bf = xp.where(pres, _c_dst_phi_ratio(forms_src, forms_dst, xp=xp), 0.0)
    else:
        phi_bf = _c_dst_phi_ratio(forms_src, forms_dst, xp=xp)
    phi_b = xp.sum(phi_bf, axis=1)
    return phi_l, phi_b


def speciation_divergence_total(x_src, forms_src, x_dst, forms_dst, bp: BufferedClosureParams, *, xp):
    """Total Phi_spec(c_src || c_dst) >= 0 (`[...]`) summed over all ligands and binder forms."""
    phi_l, phi_b = speciation_divergence_split(x_src, forms_src, x_dst, forms_dst, bp, xp=xp)
    return xp.sum(phi_l, axis=0) + xp.sum(phi_b, axis=0)


def _safe_expm1_shift(d, *, xp):
    """Guarded expm1(d) avoiding overflow warnings on invalid/extreme out-of-domain inputs."""
    ok = xp.isfinite(d) & (xp.abs(d) < _LOG_EXP_CLIP)
    return xp.where(ok, xp.expm1(xp.where(ok, d, 0.0)), xp.nan), ok


def _sc_lig_term_rt(u, nl, bound_l, vol, *, xp):
    """Overflow- and cancellation-free ligand speciation term [M] in units of RT:
        -sum_l [N_l * (ln(N_l / V) - u_l - 1) + V * x_l].
    """
    log_c = _safe_log_ratio(nl, vol[None, :], xp=xp)
    log_v = xp.log(vol)
    u_fin = xp.clip(u, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
    vx_in_range = (u > -_LOG_EXP_CLIP) & (u + log_v[None, :] < _LOG_EXP_CLIP)
    vx = xp.where(vx_in_range, vol[None, :] * xp.exp(xp.where(vx_in_range, u_fin, 0.0)), 0.0)
    # Near unbuffered limit (bound_l << V * x_l), use cancellation-free -V*x_l * phi(1 + bound_l/(V*x_l)).
    small_b = vx_in_range & (vx > 0.0) & (bound_l >= 0.0) & (bound_l < 0.25 * vx)
    safe_vx = xp.where(small_b, vx, 1.0)
    safe_e = xp.where(small_b, bound_l / safe_vx, 0.0)
    lig_small = -safe_vx * ideal_mixing.phi(safe_e, 1.0 + safe_e, xp=xp)
    lig_gen = -(nl * (log_c - u - 1.0) + vx)
    return xp.sum(xp.where(small_b, lig_small, lig_gen), axis=0)


def _sigmoid_overflow_free(z, *, xp):
    """Overflow- and warning-free 1 / (1 + exp(-z)) across the full FP64 range."""
    z_neg = xp.clip(-z, -_LOG_EXP_CLIP, 0.0)
    z_pos = xp.clip(z, -_LOG_EXP_CLIP, 0.0)
    ez_pos = xp.exp(z_pos)
    return xp.where(
        z >= 0.0,
        1.0 / (1.0 + xp.exp(z_neg)),
        xp.where(z > -_LOG_EXP_CLIP, ez_pos / (1.0 + ez_pos), 0.0),
    )


def buffered_speciation_change_pJ(
    u0,
    u1,
    n_l0,
    n_l1,
    n_b0,
    n_b1,
    volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    xp,
):
    """Exact change-scale ΔS_c(state 0 -> state 1; V) (pJ) per entity `[M]`, reusing
    rapid_proton_buffer.speciation_change_pJ (v1) and rapid_binding.booked_change_pJ (general),
    with guarded overflow- and log1p(-1)-free fallback for extreme ratios or shifts.

    Returns `(d_sc [M], ok [M])`.
    """
    m_cnt = n_l0.shape[1]
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    vol = xp.broadcast_to(xp.asarray(volume_pL, dtype=xp.float64), (m_cnt,))
    pos = (
        xp.isfinite(vol)
        & (vol > 0.0)
        & xp.all(xp.isfinite(u0) & xp.isfinite(u1), axis=0)
        & xp.all(xp.isfinite(n_l0) & (n_l0 > 0.0) & xp.isfinite(n_l1) & (n_l1 > 0.0), axis=0)
        & xp.all(xp.isfinite(n_b0) & (n_b0 >= 0.0) & xp.isfinite(n_b1) & (n_b1 >= 0.0), axis=0)
    )
    unchanged = xp.all(n_l1 == n_l0, axis=0) & xp.all(n_b1 == n_b0, axis=0)
    active = pos & (~unchanged)
    safe_v = xp.where(active, vol, 1.0)
    safe_u0 = xp.where(active[None, :], u0, 0.0)
    safe_u1 = xp.where(active[None, :], u1, 0.0)
    safe_nl0 = xp.where(active[None, :], n_l0, 1.0)
    safe_nl1 = xp.where(active[None, :], n_l1, 1.0)
    safe_nb0 = xp.where(active[None, :], n_b0, 0.0)
    safe_nb1 = xp.where(active[None, :], n_b1, 0.0)

    rt = 1e-3 * R * temperature_K
    log_v = xp.log(safe_v)
    ratio_ok = xp.all((safe_nl1 > safe_nl0 * 1e-12) & (safe_nl0 > safe_nl1 * 1e-12), axis=0)
    d_u = safe_u1 - safe_u0
    d_max = xp.max(xp.abs(d_u), axis=0)
    u_abs_max = xp.maximum(xp.max(xp.abs(safe_u0), axis=0), xp.max(xp.abs(safe_u1), axis=0))
    v_x_ok = xp.all((safe_u0 + log_v[None, :] < 300.0) & (safe_u1 + log_v[None, :] < 300.0), axis=0)

    if not bp.is_general:
        k_in = xp.where(bp.k_mM >= 1e-300, bp.k_mM, 1.0)
        k_ok = xp.all(bp.k_mM >= 1e-300)
        log_k = xp.log(bp.k_mM)[:, None]
        z0 = safe_u0[0:1, :] - log_k
        z1 = safe_u1[0:1, :] - log_k
        k_ratio_ok = xp.all((z0 < 300.0) & (z1 < 300.0), axis=0)
        safe_for_booked = active & k_ok & ratio_ok & (d_max < 300.0) & (u_abs_max < 300.0) & v_x_ok & k_ratio_ok

        h0_in = xp.where(safe_for_booked, xp.exp(xp.where(safe_for_booked, safe_u0[0], 0.0)), 1.0)
        h1_in = xp.where(safe_for_booked, xp.exp(xp.where(safe_for_booked, safe_u1[0], 0.0)), 1.0)
        nl0_in = xp.where(safe_for_booked, safe_nl0[0], 1.0)
        nl1_in = xp.where(safe_for_booked, safe_nl1[0], 1.0)
        nb0_in = xp.where(safe_for_booked[None, :], safe_nb0, 0.0)
        nb1_in = xp.where(safe_for_booked[None, :], safe_nb1, 0.0)
        v_in = xp.where(safe_for_booked, safe_v, 1.0)
        member_in = xp.broadcast_to(safe_for_booked[None, :], (b_g, m_cnt))
        d_sc = rpb.speciation_change_pJ(
            h0_in,
            h1_in,
            nl0_in,
            nl1_in,
            nb0_in,
            nb1_in,
            k_in,
            v_in,
            temperature_K,
            member_in,
            safe_for_booked,
            xp=xp,
        )

        # Overflow- and log1p(-1)-free fallback for extreme ratios/shifts/K values
        need_fb = active & (~safe_for_booked)
        log_p0 = xp.logaddexp(0.0, z0)
        log_p1 = xp.logaddexp(0.0, z1)
        both_large_pos = (z0 > 40.0) & (z1 > 40.0)
        d_log_p_fb = xp.where(both_large_pos, safe_u1[0:1, :] - safe_u0[0:1, :], log_p1 - log_p0)
        p0_fb = _sigmoid_overflow_free(z0, xp=xp)
        p1_fb = _sigmoid_overflow_free(z1, xp=xp)
        bound0 = xp.sum(xp.where(safe_nb0 > 0.0, safe_nb0 * p0_fb, 0.0), axis=0, keepdims=True)
        bound1 = xp.sum(xp.where(safe_nb1 > 0.0, safe_nb1 * p1_fb, 0.0), axis=0, keepdims=True)
        lig0 = _sc_lig_term_rt(safe_u0, safe_nl0, bound0, safe_v, xp=xp)
        lig1 = _sc_lig_term_rt(safe_u1, safe_nl1, bound1, safe_v, xp=xp)
        bind_diff = -xp.sum(
            xp.where(safe_nb1 > 0.0, safe_nb1 * d_log_p_fb, 0.0)
            + xp.where(safe_nb1 != safe_nb0, (safe_nb1 - safe_nb0) * log_p0, 0.0),
            axis=0,
        )
        d_sc_fb = rt * ((lig1 - lig0) + bind_diff)
        d_sc_out = xp.where(need_fb, d_sc_fb, xp.where(active, d_sc, 0.0))
        ok = pos & xp.isfinite(d_sc_out)
        return d_sc_out, ok

    # Guard extreme shifts and ligand depletion ratios before calling rb.booked_change_pJ so
    # expm1 never overflows and log1p((n1 - n0)/n0) never hits log1p(-1.0) = -inf.
    shift_max = xp.max(xp.abs(xp.einsum("bfl,lm->bfm", bp.counts, d_u)), axis=(0, 1))
    safe_for_booked = active & ratio_ok & (shift_max < 300.0) & (d_max < 300.0) & (u_abs_max < 300.0) & v_x_ok
    held_in = xp.broadcast_to(safe_for_booked[None, :], (l_g, m_cnt))
    member_in = xp.broadcast_to(safe_for_booked[None, :], (b_g, m_cnt))
    u0_in = xp.where(safe_for_booked[None, :], safe_u0, 0.0)
    u1_in = xp.where(safe_for_booked[None, :], safe_u1, 0.0)
    nl0_in = xp.where(safe_for_booked[None, :], safe_nl0, 1.0)
    dnl_in = xp.where(safe_for_booked[None, :], safe_nl1 - safe_nl0, 0.0)
    nb0_in = xp.where(safe_for_booked[None, :], safe_nb0, 0.0)
    dnb_in = xp.where(safe_for_booked[None, :], safe_nb1 - safe_nb0, 0.0)
    v_in = xp.where(safe_for_booked, safe_v, 1.0)
    d_sc, defined = rb.booked_change_pJ(
        u1_in,
        u0_in,
        nl0_in,
        dnl_in,
        nb0_in,
        dnb_in,
        bp.log_beta,
        bp.counts,
        bp.present,
        held_in,
        member_in,
        v_in,
        temperature_K,
        xp=xp,
    )
    # Exact overflow- and log1p(-1)-free fallback when active & ~safe_for_booked
    need_fb = active & (~safe_for_booked)
    _, log_p0, p0 = rb._forms(safe_u0, bp.log_beta, bp.counts, bp.present, xp=xp)
    _, log_p1, p1 = rb._forms(safe_u1, bp.log_beta, bp.counts, bp.present, xp=xp)
    bound0 = xp.einsum("bm,bfm,bfl->lm", safe_nb0, p0, bp.counts)
    bound1 = xp.einsum("bm,bfm,bfl->lm", safe_nb1, p1, bp.counts)
    lig0 = _sc_lig_term_rt(safe_u0, safe_nl0, bound0, safe_v, xp=xp)
    lig1 = _sc_lig_term_rt(safe_u1, safe_nl1, bound1, safe_v, xp=xp)
    bind_diff = -xp.sum(
        xp.where(safe_nb1 > 0.0, safe_nb1 * (log_p1 - log_p0), 0.0)
        + xp.where(safe_nb1 != safe_nb0, (safe_nb1 - safe_nb0) * log_p0, 0.0),
        axis=0,
    )
    d_sc_fb = rt * ((lig1 - lig0) + bind_diff)
    d_sc_out = xp.where(need_fb, d_sc_fb, xp.where(active, d_sc, 0.0))
    ok = pos & xp.where(active, xp.where(need_fb, True, defined), True) & xp.isfinite(d_sc_out)
    return d_sc_out, ok


def buffered_equilibrium_dF_pJ(
    n_start_sg,
    n_end_sg,
    volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    u_start=None,
    u_end=None,
    xp,
):
    """Exact change-scale equilibrium free-energy change F_eq(n_end; V) - F_eq(n_start; V) (pJ)
    and its term magnitude for arrays `[S_g, M]` (and volume broadcastable to `[M]`).

    Returns `(df_m [M], mag_m [M], ok [M])`.
    """
    m_cnt = n_start_sg.shape[1]
    b_g = bp.bind_idx.shape[0]
    vol = xp.broadcast_to(xp.asarray(volume_pL, dtype=xp.float64), (m_cnt,))
    changed = xp.any(n_end_sg != n_start_sg, axis=0)
    df_ideal_sm = xp.where(
        n_end_sg != n_start_sg,
        ideal_dF_endpoints_pJ(n_start_sg, n_end_sg, vol[None, :], temperature_K, xp=xp),
        0.0,
    )
    mag_ideal_sm = xp.where(
        n_end_sg != n_start_sg,
        ideal_dF_endpoints_magnitude_pJ(n_start_sg, n_end_sg, vol[None, :], temperature_K, xp=xp),
        0.0,
    )
    df_ideal = species_sum(df_ideal_sm, xp=xp)
    mag_ideal = species_sum(mag_ideal_sm, xp=xp)
    ok = xp.all(xp.isfinite(df_ideal_sm) & xp.isfinite(mag_ideal_sm), axis=0)
    if b_g == 0:
        return xp.where(changed, df_ideal, 0.0), xp.where(changed, mag_ideal, 0.0), ok

    n_l0 = _gather_rows(n_start_sg, bp.lig_idx, xp=xp)
    n_l1 = _gather_rows(n_end_sg, bp.lig_idx, xp=xp)
    n_b0 = _gather_rows(n_start_sg, bp.bind_idx, xp=xp)
    n_b1 = _gather_rows(n_end_sg, bp.bind_idx, xp=xp)
    safe_v = xp.where(xp.isfinite(vol) & (vol > 0.0), vol, 1.0)
    if u_start is None:
        u0, _, _, ok0 = solve_buffered_equilibrium(n_l0 / safe_v[None, :], n_b0 / safe_v[None, :], bp, xp=xp)
    else:
        u0, ok0 = u_start, xp.all(xp.isfinite(u_start), axis=0)
    if u_end is None:
        u1, _, _, ok1 = solve_buffered_equilibrium(n_l1 / safe_v[None, :], n_b1 / safe_v[None, :], bp, xp=xp)
    else:
        u1, ok1 = u_end, xp.all(xp.isfinite(u_end), axis=0)
    d_sc, ok_sc = buffered_speciation_change_pJ(
        u0, u1, n_l0, n_l1, n_b0, n_b1, safe_v, temperature_K, bp, xp=xp
    )
    ok_all = ok & ok0 & ok1 & ok_sc & xp.isfinite(d_sc)
    df_tot = xp.where(changed, df_ideal + d_sc, 0.0)
    mag_tot = xp.where(changed, mag_ideal + xp.abs(d_sc), 0.0)
    return df_tot, mag_tot, ok_all


def buffered_grid_free_energy_change_pJ(
    grid0,
    grid,
    u0_flat,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    xp,
):
    """Exact change-scale buffered grid free-energy change ΔF_grid^buf (pJ) and its absolute
    term magnitude across all V voxels, immune to O(V B) cancellation.

    Returns `(df_grid_scalar, mag_grid_scalar, ok_scalar_bool)`.
    """
    s_g = grid.shape[0]
    n_vox = grid.size // s_g
    b_g = bp.bind_idx.shape[0]

    df_ideal_vox = ideal_dF_endpoints_pJ(grid0, grid, voxel_volume_pL, temperature_K, xp=xp)
    mag_ideal_vox = ideal_dF_endpoints_magnitude_pJ(
        grid0, grid, voxel_volume_pL, temperature_K, xp=xp
    )
    df_ideal_s = compensated_axis_sum(df_ideal_vox.reshape((s_g, n_vox)), axis=1, xp=xp)
    df_ideal = species_sum(df_ideal_s, xp=xp)
    mag_ideal = species_sum(xp.sum(mag_ideal_vox, axis=(1, 2, 3)), xp=xp)
    ok = xp.all(xp.isfinite(df_ideal_vox) & xp.isfinite(mag_ideal_vox))
    if b_g == 0:
        return df_ideal, mag_ideal, ok

    flat0 = grid0.reshape((s_g, n_vox))
    flat1 = grid.reshape((s_g, n_vox))
    n_l0 = _gather_rows(flat0, bp.lig_idx, xp=xp)
    n_l1 = _gather_rows(flat1, bp.lig_idx, xp=xp)
    n_b0 = _gather_rows(flat0, bp.bind_idx, xp=xp)
    n_b1 = _gather_rows(flat1, bp.bind_idx, xp=xp)
    u1_flat, _, _, ok1 = solve_buffered_equilibrium(
        n_l1 / voxel_volume_pL, n_b1 / voxel_volume_pL, bp, xp=xp
    )
    d_sc_v, ok_sc = buffered_speciation_change_pJ(
        u0_flat, u1_flat, n_l0, n_l1, n_b0, n_b1, voxel_volume_pL, temperature_K, bp, xp=xp
    )
    df_sc = compensated_axis_sum(d_sc_v, axis=0, xp=xp)
    mag_sc = xp.sum(xp.abs(d_sc_v))
    ok_all = ok & xp.all(ok1) & xp.all(ok_sc) & xp.isfinite(df_sc) & xp.isfinite(mag_sc)
    return df_ideal + df_sc, mag_ideal + mag_sc, ok_all


def volume_gauge_bridge_pJ(
    n_sg_p,
    sigma_p,
    v_vox,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    xp,
):
    """Exact cancellation-free buffered volume-gauge bridge per port `[P]`:
        Psi_vol,p(n, sigma_p) = F_{sigma_p V_0}^{eq}(n) - F_{V_0}^{eq}(n)  (pJ).

    Vanishes identically (0.0) whenever sigma_p == 1.0 and reduces to -1e-3 RT sum_s n_s ln(sigma_p)
    for unheld species (docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §3.2 item 4).
    Returns `(psi_p [P], mag_p [P], ok [P])`.
    """
    p_cnt = n_sg_p.shape[1]
    rt = 1e-3 * R * temperature_K
    b_g = bp.bind_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]

    sig_ok = xp.isfinite(sigma_p) & (sigma_p > 0.0) & (sigma_p <= 1.0)
    active = sig_ok & (sigma_p != 1.0)
    safe_sig = xp.where(sig_ok, sigma_p, 1.0)
    log_sig = xp.where(active, xp.log(safe_sig), 0.0)

    psi = xp.zeros((p_cnt,), dtype=xp.float64)
    mag = xp.zeros((p_cnt,), dtype=xp.float64)
    ok = sig_ok

    if u_g > 0:
        n_u = _gather_rows(n_sg_p, bp.unheld_idx, xp=xp)
        u_ok = xp.all(xp.isfinite(n_u) & (n_u > 0.0), axis=0)
        safe_nu = xp.where(u_ok[None, :], n_u, 0.0)
        psi_u = -rt * species_sum(safe_nu, xp=xp) * log_sig
        mag_u = rt * species_sum(xp.abs(safe_nu), xp=xp) * xp.abs(log_sig)
        psi = psi + xp.where(active, psi_u, 0.0)
        mag = mag + xp.where(active, mag_u, 0.0)
        ok = ok & u_ok

    if b_g > 0:
        n_l = _gather_rows(n_sg_p, bp.lig_idx, xp=xp)
        n_b = _gather_rows(n_sg_p, bp.bind_idx, xp=xp)
        v0 = xp.broadcast_to(xp.asarray(v_vox, dtype=xp.float64), (p_cnt,))
        v1 = safe_sig * v0
        nl_pos = xp.all(xp.isfinite(n_l) & (n_l > 0.0), axis=0)
        nb_pos = xp.all(xp.isfinite(n_b) & (n_b >= 0.0), axis=0)
        v0_pos = xp.isfinite(v0) & (v0 > 0.0)
        v1_pos = xp.isfinite(v1) & (v1 > 0.0)
        safe_v0 = xp.where(v0_pos, v0, 1.0)
        safe_v1 = xp.where(v1_pos, v1, 1.0)
        safe_nl_r = xp.where(nl_pos[None, :], n_l, 1.0)
        safe_nb_r = xp.where(nb_pos[None, :], n_b, 0.0)
        log_v0 = xp.log(safe_v0)
        log_v1 = xp.log(safe_v1)
        c0_in_range = (
            v0_pos
            & nl_pos
            & nb_pos
            & xp.all(xp.log(safe_nl_r) - log_v0[None, :] < _LOG_EXP_CLIP, axis=0)
            & xp.all(
                xp.where(safe_nb_r > 0.0, xp.log(xp.where(safe_nb_r > 0.0, safe_nb_r, 1.0)) - log_v0[None, :], 0.0)
                < _LOG_EXP_CLIP,
                axis=0,
            )
        )
        c1_in_range = (
            v1_pos
            & nl_pos
            & nb_pos
            & xp.all(xp.log(safe_nl_r) - log_v1[None, :] < _LOG_EXP_CLIP, axis=0)
            & xp.all(
                xp.where(safe_nb_r > 0.0, xp.log(xp.where(safe_nb_r > 0.0, safe_nb_r, 1.0)) - log_v1[None, :], 0.0)
                < _LOG_EXP_CLIP,
                axis=0,
            )
        )
        both_in_range = active & c0_in_range & c1_in_range
        nl_in = xp.where(both_in_range[None, :], safe_nl_r, 1.0)
        nb_in = xp.where(both_in_range[None, :], safe_nb_r, 0.0)
        v0_in = xp.where(both_in_range, safe_v0, 1.0)
        v1_in = xp.where(both_in_range, safe_v1, 1.0)

        u0, x0, _, ok0 = solve_buffered_equilibrium(nl_in / v0_in[None, :], nb_in / v0_in[None, :], bp, xp=xp)
        u1, x1, _, ok1 = solve_buffered_equilibrium(nl_in / v1_in[None, :], nb_in / v1_in[None, :], bp, xp=xp)
        d = xp.where(both_in_range[None, :], u1 - u0, 0.0)
        arg_expm1 = xp.where(both_in_range[None, :], d + log_sig[None, :], 0.0)
        em1, ok_em1 = _safe_expm1_shift(arg_expm1, xp=xp)
        t_lig = xp.sum(nl_in * d - (v0_in[None, :] * x0) * xp.where(ok_em1, em1, 0.0), axis=0)
        t_lig_mag = xp.sum(
            xp.abs(nl_in * d) + xp.abs((v0_in[None, :] * x0) * xp.where(ok_em1, em1, 0.0)), axis=0
        )

        if not bp.is_general:
            k = bp.k_mM[:, None]
            log_k = xp.log(k)
            h0 = x0[0:1, :]
            p0 = h0 / (h0 + k)
            small_d = xp.abs(d) < 0.5
            d_log_p = xp.where(
                small_d,
                xp.log1p(p0 * xp.expm1(xp.where(small_d, d, 0.0))),
                xp.logaddexp(log_k, u1[0:1, :]) - xp.logaddexp(log_k, u0[0:1, :]),
            )
        else:
            _, log_p0, p0 = rb._forms(u0, bp.log_beta, bp.counts, bp.present, xp=xp)
            _, log_p1, _ = rb._forms(u1, bp.log_beta, bp.counts, bp.present, xp=xp)
            shift = xp.einsum("bfl,lp->bfp", bp.counts, d)
            small_s = xp.max(xp.abs(shift), axis=1) < 0.5
            safe_s = xp.where(small_s[:, None, :], shift, 0.0)
            d_log_p = xp.where(
                small_s,
                xp.log1p(xp.sum(xp.where(p0 > 0.0, p0 * xp.expm1(safe_s), 0.0), axis=1)),
                log_p1 - log_p0,
            )

        t_bind = -xp.sum(nb_in * (log_sig[None, :] + d_log_p), axis=0)
        t_bind_mag = xp.sum(xp.abs(nb_in) * (xp.abs(log_sig[None, :]) + xp.abs(d_log_p)), axis=0)
        psi_b = rt * (t_lig + t_bind)
        mag_b = rt * (t_lig_mag + t_bind_mag)
        ok_b = both_in_range & ok0 & ok1 & xp.all(ok_em1, axis=0) & xp.isfinite(psi_b) & xp.isfinite(mag_b)
        psi = psi + xp.where(active, psi_b, 0.0)
        mag = mag + xp.where(active, mag_b, 0.0)
        ok = ok & xp.where(active, ok_b, True)

    return psi, mag, ok


def volume_gauge_bridge_diff_pJ(
    n_in_sg_p,
    n_out_sg_p,
    sigma_p,
    v_vox,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    active_port_mask=None,
    xp,
):
    """Exact change-scale volume-gauge bridge change per port `[P]` over an interval or live
    mid-interval:
        Delta Psi_vol,p = [F_{sigma_p V_0}^{eq}(n_out) - F_{sigma_p V_0}^{eq}(n_in)]
                          - [F_{V_0}^{eq}(n_out) - F_{V_0}^{eq}(n_in)]
                        = 1e-3 RT sum_s (n_{s,in} - n_{s,out}) ln(sigma_p)
                          + [Delta S_c(n_in -> n_out; sigma_p V_0) - Delta S_c(n_in -> n_out; V_0)].

    Every term is strictly O(|n_out - n_in|), eliminating O(V_vox * B * eps) bulk subtraction.
    Vanishes bit-for-bit whenever sigma_p == 1.0 or n_out[:, p] == n_in[:, p].
    Returns `(d_psi_p [P], mag_p [P], ok [P])`.
    """
    p_cnt = n_in_sg_p.shape[1]
    rt = 1e-3 * R * temperature_K
    b_g = bp.bind_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]

    sig_ok = xp.isfinite(sigma_p) & (sigma_p > 0.0) & (sigma_p <= 1.0)
    safe_sig = xp.where(sig_ok, sigma_p, 1.0)
    log_sig = xp.where(sig_ok & (sigma_p != 1.0), xp.log(safe_sig), 0.0)

    d_psi = xp.zeros((p_cnt,), dtype=xp.float64)
    mag = xp.zeros((p_cnt,), dtype=xp.float64)
    ok = sig_ok
    port_act = None if active_port_mask is None else xp.asarray(active_port_mask, dtype=bool)

    if u_g > 0:
        ds_u = _gather_rows(n_in_sg_p, bp.unheld_idx, xp=xp) - _gather_rows(
            n_out_sg_p, bp.unheld_idx, xp=xp
        )
        if port_act is not None:
            ds_u = xp.where(port_act[None, :], ds_u, 0.0)
        d_psi = d_psi + rt * species_sum(ds_u, xp=xp) * log_sig
        mag = mag + rt * species_sum(xp.abs(ds_u), xp=xp) * xp.abs(log_sig)

    if b_g > 0:
        n_l_in = _gather_rows(n_in_sg_p, bp.lig_idx, xp=xp)
        n_l_out = _gather_rows(n_out_sg_p, bp.lig_idx, xp=xp)
        n_b_in = _gather_rows(n_in_sg_p, bp.bind_idx, xp=xp)
        n_b_out = _gather_rows(n_out_sg_p, bp.bind_idx, xp=xp)
        ds_l = n_l_in - n_l_out
        ds_b = n_b_in - n_b_out
        buf_changed = (
            (xp.any(ds_l != 0.0, axis=0) | xp.any(ds_b != 0.0, axis=0))
            & (sigma_p != 1.0)
            & sig_ok
        )
        if port_act is not None:
            buf_changed = buf_changed & port_act
        pos_in = xp.all(xp.isfinite(n_l_in) & (n_l_in > 0.0), axis=0) & xp.all(
            xp.isfinite(n_b_in) & (n_b_in >= 0.0), axis=0
        )
        pos_out = xp.all(xp.isfinite(n_l_out) & (n_l_out > 0.0), axis=0) & xp.all(
            xp.isfinite(n_b_out) & (n_b_out >= 0.0), axis=0
        )
        v0 = xp.broadcast_to(xp.asarray(v_vox, dtype=xp.float64), (p_cnt,))
        v_eff = safe_sig * v0
        vol_ok = xp.isfinite(v0) & (v0 > 0.0) & xp.isfinite(v_eff) & (v_eff > 0.0)
        safe_v0 = xp.where(vol_ok, v0, 1.0)
        safe_veff = xp.where(vol_ok, v_eff, 1.0)
        buf_valid = buf_changed & pos_in & pos_out & vol_ok
        safe_l_in = xp.where(buf_valid[None, :], n_l_in, 1.0)
        safe_l_out = xp.where(buf_valid[None, :], n_l_out, 1.0)
        safe_b_in = xp.where(buf_valid[None, :], n_b_in, 0.0)
        safe_b_out = xp.where(buf_valid[None, :], n_b_out, 0.0)

        # Guard concentration divisions against subnormal v_eff overflow before equilibrium solves
        log_veff = xp.log(safe_veff)
        c_eff_ok = (
            xp.all(xp.log(safe_l_in) - log_veff[None, :] < _LOG_EXP_CLIP, axis=0)
            & xp.all(xp.log(safe_l_out) - log_veff[None, :] < _LOG_EXP_CLIP, axis=0)
            & xp.all(
                xp.where(safe_b_in > 0.0, xp.log(xp.where(safe_b_in > 0.0, safe_b_in, 1.0)) - log_veff[None, :], 0.0)
                < _LOG_EXP_CLIP,
                axis=0,
            )
            & xp.all(
                xp.where(safe_b_out > 0.0, xp.log(xp.where(safe_b_out > 0.0, safe_b_out, 1.0)) - log_veff[None, :], 0.0)
                < _LOG_EXP_CLIP,
                axis=0,
            )
        )
        eval_ok = buf_valid & c_eff_ok
        v0_in = xp.where(eval_ok, safe_v0, 1.0)
        veff_in = xp.where(eval_ok, safe_veff, 1.0)
        l_in_e = xp.where(eval_ok[None, :], safe_l_in, 1.0)
        l_out_e = xp.where(eval_ok[None, :], safe_l_out, 1.0)
        b_in_e = xp.where(eval_ok[None, :], safe_b_in, 0.0)
        b_out_e = xp.where(eval_ok[None, :], safe_b_out, 0.0)

        u_in_0, _, _, ok_in0 = solve_buffered_equilibrium(
            l_in_e / v0_in[None, :], b_in_e / v0_in[None, :], bp, xp=xp
        )
        u_out_0, _, _, ok_out0 = solve_buffered_equilibrium(
            l_out_e / v0_in[None, :], b_out_e / v0_in[None, :], bp, xp=xp
        )
        u_in_e, _, _, ok_ine = solve_buffered_equilibrium(
            l_in_e / veff_in[None, :], b_in_e / veff_in[None, :], bp, xp=xp
        )
        u_out_e, _, _, ok_oute = solve_buffered_equilibrium(
            l_out_e / veff_in[None, :], b_out_e / veff_in[None, :], bp, xp=xp
        )
        dsc_0, ok_sc0 = buffered_speciation_change_pJ(
            u_in_0, u_out_0, l_in_e, l_out_e, b_in_e, b_out_e, v0_in, temperature_K, bp, xp=xp
        )
        dsc_e, ok_sce = buffered_speciation_change_pJ(
            u_in_e, u_out_e, l_in_e, l_out_e, b_in_e, b_out_e, veff_in, temperature_K, bp, xp=xp
        )
        ds_buf_sum = species_sum(xp.where(eval_ok[None, :], ds_l, 0.0), xp=xp) + species_sum(
            xp.where(eval_ok[None, :], ds_b, 0.0), xp=xp
        )
        ds_buf_abs = species_sum(xp.abs(xp.where(eval_ok[None, :], ds_l, 0.0)), xp=xp) + species_sum(
            xp.abs(xp.where(eval_ok[None, :], ds_b, 0.0)), xp=xp
        )
        d_psi_b = rt * ds_buf_sum * log_sig + (dsc_e - dsc_0)
        mag_b = rt * ds_buf_abs * xp.abs(log_sig) + xp.abs(dsc_e) + xp.abs(dsc_0)
        ok_b = eval_ok & ok_in0 & ok_out0 & ok_ine & ok_oute & ok_sc0 & ok_sce
        d_psi = d_psi + xp.where(buf_changed, d_psi_b, 0.0)
        mag = mag + xp.where(buf_changed, mag_b, 0.0)
        ok = ok & xp.where(buf_changed, ok_b, True)

    if port_act is not None:
        d_psi = xp.where(port_act, d_psi, 0.0)
        mag = xp.where(port_act, mag, 0.0)
        ok = xp.where(port_act, ok & xp.isfinite(d_psi) & xp.isfinite(mag), True)
        return d_psi, mag, ok
    return d_psi, mag, ok & xp.isfinite(d_psi) & xp.isfinite(mag)


def buffered_voxel_lag_check(
    grid_amounts,
    rate_amounts_per_s,
    voxel_volume_pL,
    bp: BufferedClosureParams,
    *,
    extra_rate_amounts_per_s=None,
    xp,
):
    """Per-voxel first-order kinetic lag check (<= 1e-3 pH / pX) reusing rapid_proton_buffer /
    rapid_binding verbatim.

    `grid_amounts`, `rate_amounts_per_s`: `[S_g, Nz, Ny, Nx]` (fmol, fmol/s).
    Optional `extra_rate_amounts_per_s`: second rate tensor evaluated at the same `grid_amounts`
    equilibrium without repeating the voxel equilibrium solve.
    Returns `(max_lag_pX_scalar, ok_scalar_bool)`.
    """
    b_g = bp.bind_idx.shape[0]
    if b_g == 0:
        return xp.asarray(0.0, dtype=xp.float64), xp.asarray(True)
    s_g = grid_amounts.shape[0]
    n_vox = grid_amounts.size // s_g
    flat_n = grid_amounts.reshape((s_g, n_vox))
    tot_l = _gather_rows(flat_n, bp.lig_idx, xp=xp) / voxel_volume_pL
    tot_b = _gather_rows(flat_n, bp.bind_idx, xp=xp) / voxel_volume_pL

    u, x, forms, ok_eq = solve_buffered_equilibrium(tot_l, tot_b, bp, xp=xp)

    def _eval_rate(rate_arr):
        flat_r = rate_arr.reshape((s_g, n_vox))
        rate_l = _gather_rows(flat_r, bp.lig_idx, xp=xp) / voxel_volume_pL
        rate_b = _gather_rows(flat_r, bp.bind_idx, xp=xp) / voxel_volume_pL
        if not bp.is_general:
            h = x[0]
            k = bp.k_mM[:, None]
            frac_acid = h[None, :] / (h[None, :] + k)
            declared = xp.ones((b_g, n_vox), dtype=bool)
            # First-order reaction-flux lag matching rapid_binding.lag_first_order's free-ligand
            # / base-binder entry convention, reducing identically to rpb.lag_estimate_ph when
            # rate_b == 0: J_rxn = rate_H - h * (rate_H - sum_k p_k rate_B,k) / (h (1 + bound_slope)).
            lam = rpb.relaxation_rate(h, tot_b, k, bp.k_on[:, None], declared, xp=xp)
            bound_slope = xp.sum(tot_b * (k / (h[None, :] + k)) / (h[None, :] + k), axis=0)
            denom_h = h * (1.0 + bound_slope)
            j_rxn = (
                rate_l[0] * (h * bound_slope) + h * xp.sum(frac_acid * rate_b, axis=0)
            ) / xp.where(denom_h > 0.0, denom_h, 1.0)
            valid_lag = xp.isfinite(lam) & (lam > 0.0) & xp.isfinite(h) & (h > 0.0) & (denom_h > 0.0)
            safe_den = xp.where(valid_lag, h * lam * rpb.LN10, 1.0)
            lag = xp.where(valid_lag, xp.abs(j_rxn) / safe_den, xp.inf)
            ok = xp.all(xp.isfinite(lag) & (lag >= 0.0) & (lag <= rpb.LAG_BUDGET_PH))
            return xp.max(xp.where(xp.isfinite(lag), lag, xp.inf)), ok

        l_g = bp.lig_idx.shape[0]
        held = xp.ones((l_g, n_vox), dtype=bool)
        lag_ln = rb.lag_first_order(
            u,
            forms,
            tot_b,
            rate_l,
            rate_b,
            bp.log_beta,
            bp.counts,
            bp.present,
            held,
            bp.step_matrix,
            bp.step_from,
            bp.step_ligand,
            bp.step_kon,
            bp.conservation,
            xp=xp,
        )
        lag_px = xp.max(xp.abs(lag_ln), axis=0) / rb.LN10
        ok = xp.all(xp.isfinite(lag_px) & (lag_px >= 0.0) & (lag_px <= rb.LAG_BUDGET_PX))
        return xp.max(xp.where(xp.isfinite(lag_px), lag_px, xp.inf)), ok

    max_lag, ok1 = _eval_rate(rate_amounts_per_s)
    ok_all = xp.all(ok_eq) & ok1
    if extra_rate_amounts_per_s is not None:
        max_lag2, ok2 = _eval_rate(extra_rate_amounts_per_s)
        max_lag = xp.maximum(max_lag, max_lag2)
        ok_all = ok_all & ok2
    return max_lag, ok_all


def liquid_junction_potential_V(
    grid,
    grid0,
    species_valence,
    voxel_volume_pL,
    temperature_K,
    background_ionic_strength_mM,
    *,
    xp,
):
    """Swamping-salt liquid-junction potential envelope diagnostic (V):
        |Delta phi_LJ| = (R T / F) * max_v |sum_{s in grid} z_s (C_{s,v} - C_{s,v}^{(0)})| / I_bg.
    """
    dc = (grid - grid0) / voxel_volume_pL
    z_dc = species_sum(species_valence[:, None, None, None] * dc, xp=xp)
    max_abs = xp.max(xp.abs(z_dc))
    return (R * temperature_K / FARADAY) * max_abs / background_ionic_strength_mM


# ------------------------------------------------------------------ Exact Fractional-Volume Well-Mixed Return (Phase 2b)


def unstage_ports_buffered(
    grid,
    indices,
    weights,
    sigma,
    n_stage_in,
    n_stage_out,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    active_port_mask=None,
    volume_ratios=None,
    xp,
):
    """Exact Fractional-Volume Well-Mixed Return for Phase 2b buffered/mixed continuum grids
    (docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §3.2):
    - Buffered closure species use fractional-volume well-mixed return with exact pivot-reconciled
      slot debits, manifestly non-negative speciation divergence Phi_spec >= 0, canonical sorted
      scatter-add for 0-ULP bitwise port permutation invariance, exact zero-transfer 0.0 gate,
      and unconditional positivity & t* > 0.
    - Unheld species on the same grid (if any) seamlessly use Law A* Theorem 3-Multi
      (`unstage_ports_overlapping`).

    Returns `(grid_out [S_g, Nz, Ny, Nx], q_stencil_p [P], df_stage_p [P],
    mag_stage_s [S_g], slot_debit_fmol [S_g, P, K], ok_scalar_bool)`.
    """
    b_g = bp.bind_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]
    if b_g == 0:
        return unstage_ports_overlapping(
            grid,
            indices,
            weights,
            sigma,
            n_stage_in,
            n_stage_out,
            voxel_volume_pL,
            temperature_K,
            active_port_mask=active_port_mask,
            volume_ratios=volume_ratios,
            xp=xp,
        )

    s_g, nz, ny, nx = grid.shape
    n_vox = nz * ny * nx
    p_cnt, k_st = indices.shape
    l_g = bp.lig_idx.shape[0]
    s_buf = l_g + b_g
    buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
    rt = 1e-3 * R * temperature_K

    idx_ok = xp.all((indices >= 0) & (indices < n_vox))
    w_ok = xp.all(xp.isfinite(weights) & (weights >= 0.0))
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    grid_in_ok = xp.all(xp.isfinite(grid) & (grid > 0.0))
    port_act = None if active_port_mask is None else xp.asarray(active_port_mask, dtype=bool)
    if port_act is None:
        in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
        out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)
    else:
        act_sp = port_act[None, :]
        in_ok = xp.all(
            xp.where(act_sp, xp.isfinite(n_stage_in) & (n_stage_in > 0.0), xp.isfinite(n_stage_in))
        )
        out_ok = xp.all(
            xp.where(
                act_sp, xp.isfinite(n_stage_out) & (n_stage_out > 0.0), xp.isfinite(n_stage_out)
            )
        )

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(port_act[:, None] & xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(act_sp & xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_out = xp.where(
            act_sp & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0
        )

    if volume_ratios is None:
        rho_ok = xp.asarray(True)
        s_scale = safe_sigma
    else:
        rho = xp.asarray(volume_ratios, dtype=xp.float64)
        rho_ok = xp.all(xp.isfinite(rho) & (rho > 0.0))
        safe_rho = xp.where(xp.isfinite(rho) & (rho > 0.0), rho, 1.0)
        s_scale = safe_sigma * safe_rho

    active_w_pk = safe_w > 0.0  # [P, K]
    w_tilde_pk = s_scale[:, None] * safe_w  # [P, K]
    v_eff = s_scale * voxel_volume_pL  # [P]

    # -------------------- 1. Buffered closure species --------------------
    flat_all = grid.reshape((s_g, n_vox))
    safe_flat_all = xp.where(xp.isfinite(flat_all) & (flat_all > 0.0), flat_all, 1.0)
    flat_buf = _gather_rows(safe_flat_all, buf_idx, xp=xp)  # [S_buf, V]
    n_in_buf = _gather_rows(safe_in, buf_idx, xp=xp)  # [S_buf, P]
    n_out_buf = _gather_rows(safe_out, buf_idx, xp=xp)  # [S_buf, P]
    if port_act is not None:
        fallback_buf = (v_eff[None, :] / voxel_volume_pL) * flat_buf[:, :1]
        n_in_buf = xp.where(port_act[None, :], n_in_buf, fallback_buf)
        n_out_buf = xp.where(port_act[None, :], n_out_buf, fallback_buf)
    ds_buf = n_in_buf - n_out_buf  # [S_buf, P]
    port_buf_active = xp.any(n_in_buf != n_out_buf, axis=0)  # [P]
    if port_act is not None:
        port_buf_active = port_buf_active & port_act
    any_buf_active = xp.any(port_buf_active)
    d_port_hi_raw, d_port_lo_raw = _two_sum_safe(n_out_buf, -n_in_buf, xp=xp)
    d_port_hi = xp.where(port_buf_active[None, :], d_port_hi_raw, 0.0)
    d_port_lo = xp.where(port_buf_active[None, :], d_port_lo_raw, 0.0)

    # Equilibrium on pre-exchange voxels, staged_in ports, and staged_out ports
    _, x_vox0, forms_vox0, ok_vox0 = solve_buffered_equilibrium(
        flat_buf[:l_g] / voxel_volume_pL,
        flat_buf[l_g:] / voxel_volume_pL,
        bp,
        xp=xp,
    )
    u_in, x_in, forms_in, ok_in_eq = solve_buffered_equilibrium(
        n_in_buf[:l_g] / v_eff[None, :],
        n_in_buf[l_g:] / v_eff[None, :],
        bp,
        xp=xp,
    )
    u_out, x_out, forms_out, ok_out_eq = solve_buffered_equilibrium(
        n_out_buf[:l_g] / v_eff[None, :],
        n_out_buf[l_g:] / v_eff[None, :],
        bp,
        xp=xp,
    )

    # Exact staging-node inner buffered free-energy change Delta F_stage,buf at V_eff = sigma_p V_vox
    df_ideal_buf_sp = xp.where(
        ds_buf != 0.0,
        ideal_dF_endpoints_pJ(n_in_buf, n_out_buf, v_eff[None, :], temperature_K, xp=xp),
        0.0,
    )
    mag_ideal_buf_sp = xp.where(
        ds_buf != 0.0,
        ideal_dF_endpoints_magnitude_pJ(n_in_buf, n_out_buf, v_eff[None, :], temperature_K, xp=xp),
        0.0,
    )
    d_sc_stage_p, ok_sc_stage = buffered_speciation_change_pJ(
        u_in,
        u_out,
        n_in_buf[:l_g],
        n_out_buf[:l_g],
        n_in_buf[l_g:],
        n_out_buf[l_g:],
        v_eff,
        temperature_K,
        bp,
        xp=xp,
    )
    if port_act is not None:
        d_sc_stage_p = xp.where(port_buf_active, d_sc_stage_p, 0.0)
        ok_in_eq = xp.where(port_act, ok_in_eq, True)
        ok_out_eq = xp.where(port_act, ok_out_eq, True)
        ok_sc_stage = xp.where(port_buf_active, ok_sc_stage, True)
    df_stage_buf_p = xp.where(port_buf_active, species_sum(df_ideal_buf_sp, xp=xp) + d_sc_stage_p, 0.0)

    # Pre-mixing heat Q_pre,p^buf = rt * V_eff * sum_k w_{p,k} * Phi_spec(c_{v_{p,k}} || c_{o_p}^{in})
    x_v0_pk = x_vox0[:, safe_idx]  # [L_g, P, K]
    f_v0_pk = forms_vox0[:, :, safe_idx]  # [B_g, F_g, P, K]
    phi_pre_pk = speciation_divergence_total(
        x_v0_pk, f_v0_pk, x_in[:, :, None], forms_in[:, :, :, None], bp, xp=xp
    )  # [P, K]
    q_pre_buf_p = xp.where(
        port_buf_active,
        rt * v_eff * xp.sum(xp.where(active_w_pk, safe_w * phi_pre_pk, 0.0), axis=1),
        0.0,
    )

    # Exact pivot-reconciled fractional-volume two-word slot updates & 1-word debit export
    n0_buf_pk = flat_buf[:, safe_idx]  # [S_buf, P, K]
    slot_act_mask = port_buf_active[None, :, None] & active_w_pk[None, :, :]
    if k_st == 1:
        delta_buf_hi = xp.where(slot_act_mask, d_port_hi[:, :, None], 0.0)
        delta_buf_lo = xp.where(slot_act_mask, d_port_lo[:, :, None], 0.0)
    else:
        piv = xp.argmax(safe_w, axis=1)  # [P]
        is_piv = xp.arange(k_st)[None, :] == piv[:, None]  # [P, K]
        np_mask = slot_act_mask & (~is_piv[None, :, :])
        np_hi_raw, np_lo_raw = _two_sum_safe(
            safe_w[None, :, :] * n_out_buf[:, :, None],
            -(w_tilde_pk[None, :, :] * n0_buf_pk),
            xp=xp,
        )
        np_hi = xp.where(np_mask, np_hi_raw, 0.0)
        np_lo = xp.where(np_mask, np_lo_raw, 0.0)
        other_hi, other_lo = _pair_sum_last_axis(np_hi, np_lo, xp=xp)
        piv_hi, piv_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_hi, -other_lo),
            xp=xp,
        )
        delta_buf_hi = xp.where(
            slot_act_mask, xp.where(is_piv[None, :, :], piv_hi, np_hi), 0.0
        )
        delta_buf_lo = xp.where(
            slot_act_mask, xp.where(is_piv[None, :, :], piv_lo, np_lo), 0.0
        )
    slot_debit_buf = xp.where(
        slot_act_mask & (delta_buf_hi != 0.0), -delta_buf_hi, 0.0
    )  # [S_buf, P, K]

    # Canonical two-word withdrawal-first scatter-add onto grid
    delta_buf_hi_flat = delta_buf_hi.reshape((s_buf, p_cnt * k_st))
    delta_buf_lo_flat = delta_buf_lo.reshape((s_buf, p_cnt * k_st))
    w_act_pk = xp.where(port_buf_active[:, None] & active_w_pk, w_tilde_pk, 0.0)  # [P, K]
    w_act_flat = w_act_pk.reshape((1, p_cnt * k_st))
    idx_flat = safe_idx.reshape(-1)
    ones_vox_1 = xp.ones((1, n_vox), dtype=xp.float64)
    if xp is np:
        if bool(any_buf_active):
            out_buf_hi, out_buf_lo = _canonical_split_scatter_add_batched(
                flat_buf, idx_flat, delta_buf_hi_flat, delta_buf_lo_flat, xp=np
            )
            flat_buf_new = out_buf_hi + out_buf_lo
            w_act_vox = _canonical_scatter_add_1d(n_vox, idx_flat, w_act_pk.reshape(-1), xp=np)
            w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
                ones_vox_1, idx_flat, -w_act_flat, xp=np
            )
            w_rem_exact = (w_rem_hi + w_rem_lo)[0]
        else:
            w_act_vox = np.zeros((n_vox,), dtype=np.float64)
            w_rem_exact = np.ones((n_vox,), dtype=np.float64)
            flat_buf_new = flat_buf.copy()
    else:
        out_buf_hi, out_buf_lo = _canonical_split_scatter_add_batched(
            flat_buf, idx_flat, delta_buf_hi_flat, delta_buf_lo_flat, xp=xp
        )
        w_act_vox_raw = _canonical_scatter_add_1d(n_vox, idx_flat, w_act_pk.reshape(-1), xp=xp)
        w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
            ones_vox_1, idx_flat, -w_act_flat, xp=xp
        )
        flat_buf_new = xp.where(any_buf_active, _barrier(out_buf_hi + out_buf_lo, xp), flat_buf)
        w_act_vox = xp.where(any_buf_active, w_act_vox_raw, xp.zeros((n_vox,), dtype=xp.float64))
        w_rem_exact = xp.where(
            any_buf_active,
            _barrier(w_rem_hi + w_rem_lo, xp)[0],
            xp.ones((n_vox,), dtype=xp.float64),
        )

    part_ok = xp.all(
        xp.isfinite(w_act_vox)
        & xp.isfinite(w_rem_exact)
        & (w_rem_exact >= -PARTITION_SLACK_ULPS * np.finfo(float).eps)
    )
    buf_pos_ok = xp.all(xp.isfinite(flat_buf_new[:l_g]) & (flat_buf_new[:l_g] > 0.0)) & xp.all(
        xp.isfinite(flat_buf_new[l_g:]) & (flat_buf_new[l_g:] >= 0.0)
    )
    safe_flat_buf_new = xp.where(xp.isfinite(flat_buf_new) & (flat_buf_new > 0.0), flat_buf_new, 1.0)
    _, x_vox1, forms_vox1, ok_vox1 = solve_buffered_equilibrium(
        safe_flat_buf_new[:l_g] / voxel_volume_pL,
        xp.where(xp.isfinite(flat_buf_new[l_g:]) & (flat_buf_new[l_g:] >= 0.0), flat_buf_new[l_g:], 0.0)
        / voxel_volume_pL,
        bp,
        xp=xp,
    )

    # Exact O(V + PK) per-port attributed return heat Q_ret^buf >= 0
    x_v1_pk = x_vox1[:, safe_idx]  # [L_g, P, K]
    f_v1_pk = forms_vox1[:, :, safe_idx]  # [B_g, F_g, P, K]
    phi_ret_port_pk = speciation_divergence_total(
        x_out[:, :, None], forms_out[:, :, :, None], x_v1_pk, f_v1_pk, bp, xp=xp
    )  # [P, K]
    q_ret_port_buf_p = xp.where(
        port_buf_active,
        rt * voxel_volume_pL * xp.sum(xp.where(active_w_pk, w_tilde_pk * phi_ret_port_pk, 0.0), axis=1),
        0.0,
    )

    act_vox = w_act_vox > 0.0
    w_rem_vox = xp.maximum(0.0, w_rem_exact)
    safe_w_act_vox = xp.where(act_vox, w_act_vox, 1.0)
    phi_rem_vox = speciation_divergence_total(x_vox0, forms_vox0, x_vox1, forms_vox1, bp, xp=xp)
    q_rem_vox = xp.where(
        act_vox & (w_rem_vox > 0.0),
        rt * voxel_volume_pL * w_rem_vox * phi_rem_vox,
        0.0,
    )
    share_pk = xp.where(
        port_buf_active[:, None] & active_w_pk,
        w_act_pk / safe_w_act_vox[safe_idx],
        0.0,
    )
    q_ret_rem_buf_p = xp.sum(share_pk * q_rem_vox[safe_idx], axis=1)
    q_stencil_buf_p = xp.where(
        port_buf_active, q_pre_buf_p + q_ret_port_buf_p + q_ret_rem_buf_p, 0.0
    )

    # Assemble full [S_g] outputs
    flat_new_all = _place_rows(safe_flat_all, buf_idx, flat_buf_new, xp=xp)
    slot_debit_all = _place_rows(
        xp.zeros((s_g, p_cnt, k_st), dtype=xp.float64), buf_idx, slot_debit_buf, xp=xp
    )
    q_stencil_p = q_stencil_buf_p
    df_stage_p = df_stage_buf_p

    # Canonical sorted port sum for permutation-invariant magnitude booking
    mag_buf_sp = mag_ideal_buf_sp.copy() if xp is np else mag_ideal_buf_sp
    mag_buf_s = xp.sum(xp.sort(mag_buf_sp, axis=1), axis=1)
    extra_buf_mag = xp.sum(xp.sort(xp.abs(d_sc_stage_p) + xp.abs(q_stencil_buf_p)))
    mag_stage_s = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, mag_buf_s, xp=xp)
    if xp is np:
        mag_stage_s[int(bp.lig_idx[0])] += float(extra_buf_mag)
    else:
        mag_stage_s = mag_stage_s.at[bp.lig_idx[0]].add(extra_buf_mag)

    # -------------------- 2. Unheld species (if any) via Law A* --------------------
    ok_unheld = xp.asarray(True)
    if u_g > 0:
        grid_u = _gather_rows(grid, bp.unheld_idx, xp=xp)
        nin_u = _gather_rows(n_stage_in, bp.unheld_idx, xp=xp)
        nout_u = _gather_rows(n_stage_out, bp.unheld_idx, xp=xp)
        gu_new, qu_p, dfu_p, magu_u, sdu, ok_unheld = unstage_ports_overlapping(
            grid_u,
            indices,
            weights,
            sigma,
            nin_u,
            nout_u,
            voxel_volume_pL,
            temperature_K,
            active_port_mask=active_port_mask,
            volume_ratios=volume_ratios,
            xp=xp,
        )
        flat_new_all = _place_rows(
            flat_new_all, bp.unheld_idx, gu_new.reshape((u_g, n_vox)), xp=xp
        )
        slot_debit_all = _place_rows(slot_debit_all, bp.unheld_idx, sdu, xp=xp)
        q_stencil_p = q_stencil_p + qu_p
        df_stage_p = df_stage_p + dfu_p
        mag_stage_s = _place_rows(mag_stage_s, bp.unheld_idx, magu_u, xp=xp)

    grid_new = flat_new_all.reshape((s_g, nz, ny, nx))
    ok = (
        idx_ok
        & w_ok
        & sigma_ok
        & grid_in_ok
        & in_ok
        & out_ok
        & part_ok
        & buf_pos_ok
        & xp.all(ok_vox0)
        & xp.all(ok_in_eq)
        & xp.all(ok_out_eq)
        & xp.all(ok_sc_stage)
        & xp.all(ok_vox1)
        & xp.all(xp.isfinite(q_stencil_buf_p) & (q_stencil_buf_p >= -HEAT_FLOOR_PJ))
        & xp.all(xp.isfinite(df_stage_buf_p))
        & xp.all(
            xp.isfinite(delta_buf_hi)
            & xp.isfinite(delta_buf_lo)
            & xp.isfinite(slot_debit_buf)
        )
        & xp.all(xp.isfinite(grid_new) & (grid_new > 0.0))
        & ok_unheld
    )
    if volume_ratios is not None:
        ok = ok & rho_ok
    grid_out = xp.where(ok, grid_new, grid)
    slot_debit_out = xp.where(ok, slot_debit_all, 0.0)
    return grid_out, q_stencil_p, df_stage_p, mag_stage_s, slot_debit_out, ok


# ------------------------------------------------------------------ Buffered & facilitated 1D ADI-CN diffusion (Phase 2b)


def _ee_1d_species_step(c0, r_m, bc_low, bc_high, c_low_m, c_high_m, voxel_volume_pL, *, xp):
    """Explicit-Euler convex mixing half-step for M independent species `[M, B1, B2, n]` (mM).

    Returns `(c_mix [M, B1, B2, n], q_ee_m [M] in units of (1e-3 R T)^-1 = fmol,
    m_int_ee [M, B1, B2, max(n-1,1)], m_wrap_ee [M, B1, B2, 1],
    m_low_ee [M, B1, B2, 1], m_high_ee [M, B1, B2, 1])` where transfers `m_*` are in fmol.
    """
    n = c0.shape[-1]
    v_vox = voxel_volume_pL
    r = r_m[:, None, None, None]
    c_l = c_low_m[:, None, None, None]
    c_h = c_high_m[:, None, None, None]

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    r_bc_l = xp.where(has_dir_low, 2.0 * r, 0.0)
    r_bc_h = xp.where(has_dir_high, 2.0 * r, 0.0)

    m_low = xp.where(has_dir_low, r_bc_l * v_vox * (c_l - c0[..., :1]), 0.0)
    m_high = xp.where(has_dir_high, r_bc_h * v_vox * (c_h - c0[..., -1:]), 0.0)

    if n == 1:
        c_mix = c0 + (m_low + m_high) / v_vox
        w_self = 1.0 - r_bc_l - r_bc_h
        q_vox = (
            w_self * _c_dst_phi_ratio(c0, c_mix, xp=xp)
            + r_bc_l * _c_dst_phi_ratio(c_l, c_mix, xp=xp)
            + r_bc_h * _c_dst_phi_ratio(c_h, c_mix, xp=xp)
        )
        m_int = xp.zeros((c0.shape[0], c0.shape[1], c0.shape[2], 1), dtype=xp.float64)
        m_wrap = xp.zeros_like(m_low)
    else:
        m_int = r * v_vox * (c0[..., :-1] - c0[..., 1:])
        m_wrap = xp.where(is_periodic, r * v_vox * (c0[..., -1:] - c0[..., :1]), 0.0)
        d0 = -m_int[..., :1] + m_wrap + m_low
        dn = m_int[..., -1:] - m_wrap + m_high
        if n == 2:
            delta_m = xp.concatenate((d0, dn), axis=-1)
        else:
            d_mid = m_int[..., :-1] - m_int[..., 1:]
            delta_m = xp.concatenate((d0, d_mid, dn), axis=-1)
        c_mix = c0 + delta_m / v_vox

        c_left_0 = xp.where(is_periodic, c0[..., -1:], xp.where(has_dir_low, c_l, c0[..., :1]))
        c_left = xp.concatenate((c_left_0, c0[..., :-1]), axis=-1)
        c_right_n = xp.where(is_periodic, c0[..., :1], xp.where(has_dir_high, c_h, c0[..., -1:]))
        c_right = xp.concatenate((c0[..., 1:], c_right_n), axis=-1)

        idx_line = xp.arange(n)[None, None, None, :]
        w_left = xp.where(idx_line == 0, xp.where(is_periodic, r, r_bc_l), r)
        w_right = xp.where(idx_line == (n - 1), xp.where(is_periodic, r, r_bc_h), r)
        w_self = 1.0 - w_left - w_right
        q_vox = (
            w_self * _c_dst_phi_ratio(c0, c_mix, xp=xp)
            + w_left * _c_dst_phi_ratio(c_left, c_mix, xp=xp)
            + w_right * _c_dst_phi_ratio(c_right, c_mix, xp=xp)
        )

    q_bc = xp.where(has_dir_low, r_bc_l * _c_dst_phi_ratio(c0[..., :1], c_l, xp=xp), 0.0) + xp.where(
        has_dir_high, r_bc_h * _c_dst_phi_ratio(c0[..., -1:], c_h, xp=xp), 0.0
    )
    q_m = v_vox * (xp.sum(q_vox, axis=(1, 2, 3)) + xp.sum(q_bc, axis=(1, 2, 3)))
    return c_mix, q_m, m_int, m_wrap, m_low, m_high


def _divergence_1d(m_int, m_wrap, m_low, m_high, n: int, *, xp):
    """Exact conservative 1D flux divergence (fmol) along axis -1."""
    if n == 1:
        return m_low + m_high
    d0 = -m_int[..., :1] + m_wrap + m_low
    dn = m_int[..., -1:] - m_wrap + m_high
    if n == 2:
        return xp.concatenate((d0, dn), axis=-1)
    d_mid = m_int[..., :-1] - m_int[..., 1:]
    return xp.concatenate((d0, d_mid, dn), axis=-1)


def _species_be_rate_heat_m(c1, r_m, bc_low, bc_high, c_low_m, c_high_m, voxel_volume_pL, *, xp):
    """Exact Backward-Euler diffusive + Dirichlet rate heat per species `[M]` (in fmol, before * rt)."""
    n = c1.shape[-1]
    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    c_l = c_low_m[:, None, None, None]
    c_h = c_high_m[:, None, None, None]

    if n == 1:
        q_int = xp.zeros((c1.shape[0],), dtype=xp.float64)
    else:
        q_int = r_m * xp.sum(_rate_heat_pair_guarded(c1[..., :-1], c1[..., 1:], xp=xp), axis=(1, 2, 3))
        q_int = q_int + xp.where(
            is_periodic,
            r_m * xp.sum(_rate_heat_pair_guarded(c1[..., -1:], c1[..., :1], xp=xp), axis=(1, 2, 3)),
            0.0,
        )
    q_bc = xp.where(
        has_dir_low,
        2.0 * r_m * xp.sum(_rate_heat_pair_guarded(c_l, c1[..., :1], xp=xp), axis=(1, 2, 3)),
        0.0,
    ) + xp.where(
        has_dir_high,
        2.0 * r_m * xp.sum(_rate_heat_pair_guarded(c_h, c1[..., -1:], xp=xp), axis=(1, 2, 3)),
        0.0,
    )
    return voxel_volume_pL * (q_int + q_bc)


def _thomas_solve_varying_last_axis(sub, diag, sup, rhs, *, xp):
    """Solve varying-coefficient tridiagonal systems along axis -1 of `rhs [..., n]`.

    `sub`: `[..., n-1]` (entry J[j, j-1] for j=1..n-1),
    `diag`: `[..., n]` (main diagonal J[j, j] > 0),
    `sup`: `[..., n-1]` (entry J[j, j+1] for j=0..n-2).
    """
    n = rhs.shape[-1]
    if n == 1:
        return rhs / diag
    if xp is np:
        cp = np.empty_like(sup)
        y = np.empty_like(rhs)
        inv0 = 1.0 / diag[..., 0]
        cp[..., 0] = sup[..., 0] * inv0
        y[..., 0] = rhs[..., 0] * inv0
        for j in range(1, n - 1):
            inv_p = 1.0 / (diag[..., j] - sub[..., j - 1] * cp[..., j - 1])
            cp[..., j] = sup[..., j] * inv_p
            y[..., j] = (rhs[..., j] - sub[..., j - 1] * y[..., j - 1]) * inv_p
        inv_last = 1.0 / (diag[..., n - 1] - sub[..., n - 2] * cp[..., n - 2])
        y[..., n - 1] = (rhs[..., n - 1] - sub[..., n - 2] * y[..., n - 2]) * inv_last
        x = np.empty_like(rhs)
        x[..., n - 1] = y[..., n - 1]
        for j in range(n - 2, -1, -1):
            x[..., j] = y[..., j] - cp[..., j] * x[..., j + 1]
        return x

    import jax

    diag_t = xp.moveaxis(diag, -1, 0)  # [n, ...]
    rhs_t = xp.moveaxis(rhs, -1, 0)  # [n, ...]
    sub_t = xp.moveaxis(sub, -1, 0)  # [n-1, ...]
    sup_t = xp.moveaxis(sup, -1, 0)  # [n-1, ...]

    inv0 = 1.0 / diag_t[0]
    cp0 = sup_t[0] * inv0
    y0 = rhs_t[0] * inv0

    if n == 2:
        inv1 = 1.0 / (diag_t[1] - sub_t[0] * cp0)
        x1 = (rhs_t[1] - sub_t[0] * y0) * inv1
        x0 = y0 - cp0 * x1
        return xp.moveaxis(xp.stack((x0, x1), axis=0), 0, -1)

    def fwd_step(carry, xs):
        cp_prev, y_prev = carry
        dj, rj, sub_j, sup_j = xs
        inv_p = 1.0 / (dj - sub_j * cp_prev)
        cp_j = sup_j * inv_p
        y_j = (rj - sub_j * y_prev) * inv_p
        return (cp_j, y_j), (cp_j, y_j)

    (cp_pen, y_pen), (cp_mid, y_mid) = jax.lax.scan(
        fwd_step,
        (cp0, y0),
        (diag_t[1:-1], rhs_t[1:-1], sub_t[:-1], sup_t[1:]),
    )
    inv_last = 1.0 / (diag_t[-1] - sub_t[-1] * cp_pen)
    y_last = (rhs_t[-1] - sub_t[-1] * y_pen) * inv_last
    cp_all = xp.concatenate((cp0[None, ...], cp_mid), axis=0)  # [n-1, ...]
    y_all = xp.concatenate((y0[None, ...], y_mid), axis=0)  # [n-1, ...]

    def bwd_step(x_next, xs):
        yj, cpj = xs
        xj = yj - cpj * x_next
        return xj, xj

    _, x_rev = jax.lax.scan(bwd_step, y_last, (y_all[::-1], cp_all[::-1]))
    x_t = xp.concatenate((x_rev[::-1], y_last[None, ...]), axis=0)
    return xp.moveaxis(x_t, 0, -1)


def _cyclic_tridiag_solve_last_axis(sub, diag, sup, corner_0n, corner_n0, rhs, is_periodic, *, xp):
    """Solve general (optionally periodic cyclic) varying-coefficient tridiagonal M-matrix system
    along axis -1 of `rhs [B1, B2, n]`.

    Uses a strictly positive-definite Sherman-Morrison diagonal shift gamma > 0 for periodic n >= 3
    so pivots remain unconditionally strictly positive even when corner entries are 0 or unequal.
    """
    n = rhs.shape[-1]
    if n <= 2:
        return _thomas_solve_varying_last_axis(sub, diag, sup, rhs, xp=xp)

    gamma = xp.maximum(xp.maximum(xp.abs(corner_0n), diag[..., 0]), 1e-300)
    # Build modified diagonal d_tilde with positive shifts (+gamma on 0, +c_0n*c_n0/gamma on n-1)
    idx_line = xp.arange(n)[None, None, :]
    d_shift_0 = xp.where(is_periodic, gamma, 0.0)[..., None]
    d_shift_n = xp.where(is_periodic, (corner_0n * corner_n0) / gamma, 0.0)[..., None]
    diag_mod = diag + xp.where(idx_line == 0, d_shift_0, 0.0) + xp.where(idx_line == (n - 1), d_shift_n, 0.0)

    u_sm = xp.where(idx_line == 0, -gamma[..., None], xp.where(idx_line == (n - 1), corner_n0[..., None], 0.0))
    # Solve [rhs, u_sm] in one batched sweep
    rhs_pair = xp.stack((rhs, u_sm), axis=0)  # [2, B1, B2, n]
    sub_b = xp.broadcast_to(sub[None, ...], (2,) + sub.shape)
    diag_b = xp.broadcast_to(diag_mod[None, ...], (2,) + diag_mod.shape)
    sup_b = xp.broadcast_to(sup[None, ...], (2,) + sup.shape)
    sol_pair = _thomas_solve_varying_last_axis(sub_b, diag_b, sup_b, rhs_pair, xp=xp)
    y = sol_pair[0]
    z = sol_pair[1]

    v_n = -corner_0n / gamma
    v_dot_y = y[..., 0] + v_n * y[..., -1]
    v_dot_z = z[..., 0] + v_n * z[..., -1]
    denom = xp.where(is_periodic, 1.0 + v_dot_z, 1.0)
    x_per = y - (v_dot_y / denom)[..., None] * z
    return xp.where(is_periodic, x_per, y)


def _block_tridiag_solve_last_axis(sub_d, diag_ll, sup_d, rhs_l, *, xp):
    """Solve L x L block-tridiagonal systems along axis -2 of `rhs_l [B, n, L, M]` where
    subdiagonal `sub_d [B, n-1, L]` and superdiagonal `sup_d [B, n-1, L]` are diagonal L x L blocks,
    and `diag_ll [B, n, L, L]` are SPD diagonal blocks.
    """
    b_cnt, n, l_g, m_rhs = rhs_l.shape
    if n == 1:
        return xp.linalg.solve(diag_ll[:, 0], rhs_l[:, 0])[:, None, :, :]

    def _diag_mat(v):
        # v: [..., L] -> [..., L, L]
        eye = xp.eye(l_g, dtype=xp.float64)
        return v[..., :, None] * eye

    if xp is np:
        w_list = [None] * (n - 1)
        y_list = [None] * n
        p0 = diag_ll[:, 0]
        w_list[0] = np.linalg.solve(p0, _diag_mat(sup_d[:, 0]))
        y_list[0] = np.linalg.solve(p0, rhs_l[:, 0])
        for j in range(1, n - 1):
            pj = diag_ll[:, j] - sub_d[:, j - 1, :, None] * w_list[j - 1]
            w_list[j] = np.linalg.solve(pj, _diag_mat(sup_d[:, j]))
            y_list[j] = np.linalg.solve(pj, rhs_l[:, j] - sub_d[:, j - 1, :, None] * y_list[j - 1])
        p_last = diag_ll[:, n - 1] - sub_d[:, n - 2, :, None] * w_list[n - 2]
        y_list[n - 1] = np.linalg.solve(
            p_last, rhs_l[:, n - 1] - sub_d[:, n - 2, :, None] * y_list[n - 2]
        )
        x_list = [None] * n
        x_list[n - 1] = y_list[n - 1]
        for j in range(n - 2, -1, -1):
            x_list[j] = y_list[j] - np.einsum("bij,bjm->bim", w_list[j], x_list[j + 1])
        return np.stack(x_list, axis=1)

    import jax

    d_t = xp.moveaxis(diag_ll, 1, 0)  # [n, B, L, L]
    r_t = xp.moveaxis(rhs_l, 1, 0)  # [n, B, L, M]
    a_t = xp.moveaxis(sub_d, 1, 0)  # [n-1, B, L]
    b_t = xp.moveaxis(sup_d, 1, 0)  # [n-1, B, L]

    w0 = xp.linalg.solve(d_t[0], _diag_mat(b_t[0]))
    y0 = xp.linalg.solve(d_t[0], r_t[0])
    if n == 2:
        p1 = d_t[1] - a_t[0, :, :, None] * w0
        x1 = xp.linalg.solve(p1, r_t[1] - a_t[0, :, :, None] * y0)
        x0 = y0 - xp.einsum("bij,bjm->bim", w0, x1)
        return xp.moveaxis(xp.stack((x0, x1), axis=0), 0, 1)

    def fwd(carry, xs):
        w_prev, y_prev = carry
        dj, rj, aj, bj = xs
        pj = dj - aj[:, :, None] * w_prev
        wj = xp.linalg.solve(pj, _diag_mat(bj))
        yj = xp.linalg.solve(pj, rj - aj[:, :, None] * y_prev)
        return (wj, yj), (wj, yj)

    (w_pen, y_pen), (w_mid, y_mid) = jax.lax.scan(
        fwd, (w0, y0), (d_t[1:-1], r_t[1:-1], a_t[:-1], b_t[1:])
    )
    p_last = d_t[-1] - a_t[-1, :, :, None] * w_pen
    y_last = xp.linalg.solve(p_last, r_t[-1] - a_t[-1, :, :, None] * y_pen)
    w_all = xp.concatenate((w0[None, ...], w_mid), axis=0)
    y_all = xp.concatenate((y0[None, ...], y_mid), axis=0)

    def bwd(x_next, xs):
        yj, wj = xs
        xj = yj - xp.einsum("bij,bjm->bim", wj, x_next)
        return xj, xj

    _, x_rev = jax.lax.scan(bwd, y_last, (y_all[::-1], w_all[::-1]))
    x_t = xp.concatenate((x_rev[::-1], y_last[None, ...]), axis=0)
    return xp.moveaxis(x_t, 0, 1)


def _block_cyclic_tridiag_solve(sub_d, diag_ll, sup_d, c0n_d, cn0_d, rhs_l, is_periodic, *, xp):
    """Solve optionally periodic L x L block-tridiagonal system (`rhs_l [B, n, L]`)."""
    b_cnt, n, l_g = rhs_l.shape
    if n <= 2:
        return _block_tridiag_solve_last_axis(sub_d, diag_ll, sup_d, rhs_l[..., None], xp=xp)[..., 0]

    eye = xp.eye(l_g, dtype=xp.float64)
    d0_diag = xp.einsum("bii->bi", diag_ll[:, 0])
    gamma = xp.maximum(xp.maximum(xp.abs(c0n_d), d0_diag), 1e-300)  # [B, L]
    idx_n = xp.arange(n)[None, :, None, None]
    s0 = xp.where(is_periodic, gamma[:, None, :, None] * eye[None, None, :, :], 0.0)
    sn = xp.where(
        is_periodic,
        ((c0n_d * cn0_d) / gamma)[:, None, :, None] * eye[None, None, :, :],
        0.0,
    )
    diag_mod = diag_ll + xp.where(idx_n == 0, s0, 0.0) + xp.where(idx_n == (n - 1), sn, 0.0)

    # U_sm: [B, n, L, L] with -diag(gamma) at j=0 and diag(cn0_d) at j=n-1
    u_sm = xp.where(
        idx_n == 0,
        -gamma[:, None, :, None] * eye[None, None, :, :],
        xp.where(idx_n == (n - 1), cn0_d[:, None, :, None] * eye[None, None, :, :], 0.0),
    )
    rhs_aug = xp.concatenate((rhs_l[..., None], u_sm), axis=-1)  # [B, n, L, 1 + L]
    sol_aug = _block_tridiag_solve_last_axis(sub_d, diag_mod, sup_d, rhs_aug, xp=xp)
    y = sol_aug[..., 0]  # [B, n, L]
    z = sol_aug[..., 1:]  # [B, n, L, L]

    vn = -c0n_d / gamma  # [B, L]
    v_dot_y = y[:, 0, :] + vn * y[:, -1, :]  # [B, L]
    v_dot_z = z[:, 0, :, :] + vn[:, :, None] * z[:, -1, :, :]  # [B, L, L]
    mat = xp.where(is_periodic, eye[None, :, :] + v_dot_z, eye[None, :, :])
    w = xp.linalg.solve(mat, v_dot_y[..., None])[..., 0]  # [B, L]
    x_per = y - xp.einsum("bnij,bj->bni", z, w)
    return xp.where(is_periodic, x_per, y)


def _be_1d_facilitated_monoprotic(
    arr_star_buf,
    x_star,
    forms_star,
    r_h,
    r_b,
    bc_low,
    bc_high,
    x_bc_l,
    x_bc_h,
    forms_bc_l,
    forms_bc_h,
    cp_b,
    inv_d_b,
    sm_z_b,
    sm_v0_b,
    sm_vn_b,
    sm_inv_denom_b,
    sub_neg_b,
    c_tot_b_bc_l,
    c_tot_b_bc_h,
    k_mM,
    voxel_volume_pL,
    *,
    return_face_flux: bool = False,
    xp,
):
    """Exact Backward-Euler facilitated monoprotic 1D solve (D_h != D_B_k, including D_B_k = 0
    and mobile D_H = 16 D_B): linear Thomas for B_k^(1) + damped log-space M-matrix Newton for h^(1)
    + D266 single-expression face-flux reconstruction.

    `arr_star_buf`: `[1 + B_g, B1, B2, n]` (fmol).
    Returns `(arr_new_buf, x1, forms1, q_be_l [1], q_be_b [B_g], m_low_be [1+B_g, B1, B2, 1],
    m_high_be [1+B_g, B1, B2, 1], ok_scalar_bool)`.
    """
    b_g = k_mM.shape[0]
    b1, b2, n = arr_star_buf.shape[1], arr_star_buf.shape[2], arr_star_buf.shape[3]
    v_vox = voxel_volume_pL

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    r_b_4 = r_b[:, None, None, None]
    r_bc_bl = xp.where(has_dir_low, 2.0 * r_b_4, 0.0)
    r_bc_bh = xp.where(has_dir_high, 2.0 * r_b_4, 0.0)
    c_bl = c_tot_b_bc_l[:, None, None, None]
    c_bh = c_tot_b_bc_h[:, None, None, None]

    # 1. Exact linear 1D Thomas/SM solve for each buffer total B_k^(1)
    arr_star_b = arr_star_buf[1:]
    rhs_bl = xp.where(has_dir_low, r_bc_bl * v_vox * c_bl, 0.0)
    rhs_bh = xp.where(has_dir_high, r_bc_bh * v_vox * c_bh, 0.0)
    if n == 1:
        rhs_b = arr_star_b + rhs_bl + rhs_bh
    else:
        idx_line = xp.arange(n)[None, None, None, :]
        rhs_b = (
            arr_star_b
            + xp.where(idx_line == 0, rhs_bl, 0.0)
            + xp.where(idx_line == (n - 1), rhs_bh, 0.0)
        )
    yb = thomas_solve_last_axis(rhs_b, cp_b, inv_d_b, sub_neg_b, xp=xp)
    if n >= 3:
        v_dot_yb = sm_v0_b[:, None, None] * yb[..., 0] + sm_vn_b[:, None, None] * yb[..., -1]
        corr_b = (v_dot_yb * sm_inv_denom_b[:, None, None])[..., None] * sm_z_b[:, None, None, :]
        arr1_b = xp.where(is_periodic, yb - corr_b, yb)
    else:
        arr1_b = yb
    b1_mM = arr1_b / v_vox  # [B_g, B1, B2, n]
    b1_ok = xp.all(xp.isfinite(b1_mM) & (b1_mM >= 0.0))
    safe_b1 = xp.where(xp.isfinite(b1_mM) & (b1_mM >= 0.0), b1_mM, 0.0)

    # 2. Strictly monotone 1D tridiagonal M-matrix damped log-space Newton for free proton h^(1)
    h_star_tot = arr_star_buf[0] / v_vox  # [B1, B2, n]
    h_bc_l = x_bc_l[0]
    h_bc_h = x_bc_h[0]
    a_bc_l = forms_bc_l[:, 1]  # [B_g]
    a_bc_h = forms_bc_h[:, 1]  # [B_g]

    # Guard unphysical huge diffusivity ratios / state magnitudes before Jacobian assembly so
    # extreme inputs fail closed with ok=False and zero intermediate FP64 RuntimeWarnings.
    in_ok = (
        b1_ok
        & xp.isfinite(r_h)
        & (r_h >= 0.0)
        & (r_h <= 1e150)
        & xp.all(xp.isfinite(r_b) & (r_b >= 0.0) & (r_b <= 1e150))
        & xp.all(xp.isfinite(h_star_tot) & (xp.abs(h_star_tot) <= 1e150))
        & xp.all(safe_b1 <= 1e150)
        & xp.isfinite(h_bc_l)
        & xp.isfinite(h_bc_h)
        & (xp.abs(h_bc_l) <= 1e150)
        & (xp.abs(h_bc_h) <= 1e150)
    )
    safe_r_h = xp.where(in_ok, r_h, 0.0)
    safe_r_b = xp.where(in_ok, r_b, 0.0)
    safe_r_b_4 = safe_r_b[:, None, None, None]
    safe_b1_n = xp.where(in_ok, safe_b1, 0.0)
    safe_h_star = xp.where(in_ok, h_star_tot, 1.0)
    safe_r_bc_hl = xp.where(has_dir_low, 2.0 * safe_r_h, 0.0)
    safe_r_bc_hh = xp.where(has_dir_high, 2.0 * safe_r_h, 0.0)
    safe_r_bc_bl = xp.where(has_dir_low, 2.0 * safe_r_b, 0.0)
    safe_r_bc_bh = xp.where(has_dir_high, 2.0 * safe_r_b, 0.0)

    b_bc_0 = safe_r_bc_hl * xp.where(in_ok, h_bc_l, 0.0) + xp.sum(
        xp.where(has_dir_low & in_ok, 2.0 * safe_r_b * a_bc_l, 0.0)
    )
    b_bc_n = safe_r_bc_hh * xp.where(in_ok, h_bc_h, 0.0) + xp.sum(
        xp.where(has_dir_high & in_ok, 2.0 * safe_r_b * a_bc_h, 0.0)
    )
    if n == 1:
        rhs_h = safe_h_star + b_bc_0 + b_bc_n
        deg = xp.broadcast_to(
            (xp.where(has_dir_low, 2.0, 0.0) + xp.where(has_dir_high, 2.0, 0.0))[None, None, None],
            (b1, b2, 1),
        )
    else:
        idx_3 = xp.arange(n)[None, None, :]
        rhs_h = safe_h_star + xp.where(idx_3 == 0, b_bc_0, 0.0) + xp.where(idx_3 == (n - 1), b_bc_n, 0.0)
        deg_0 = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_low, 2.0, 0.0))
        deg_n = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_high, 2.0, 0.0))
        deg = xp.where(idx_3 == 0, deg_0, xp.where(idx_3 == (n - 1), deg_n, 2.0))
        deg = xp.broadcast_to(deg, (b1, b2, n))

    k_4 = k_mM[:, None, None, None]  # [B_g, 1, 1, 1]
    u_hi_cap = 300.0  # exp(300) ~ 1.94e130 mM so safe_r_h * h <= 2e280 never overflows FP64

    def _lap_apply(val, r_val):
        # Computes ((I - r_val * L_d) val) with Dirichlet diagonal 2*r included
        if n == 1:
            return (1.0 + deg * r_val) * val
        flux_int = r_val * (val[..., :-1] - val[..., 1:])
        flux_wrap = xp.where(is_periodic, r_val * (val[..., -1:] - val[..., :1]), 0.0)
        d0 = flux_int[..., :1] - flux_wrap + xp.where(has_dir_low, 2.0 * r_val * val[..., :1], 0.0)
        dn = -flux_int[..., -1:] + flux_wrap + xp.where(has_dir_high, 2.0 * r_val * val[..., -1:], 0.0)
        if n == 2:
            diff_term = xp.concatenate((d0, dn), axis=-1)
        else:
            d_mid = flux_int[..., 1:] - flux_int[..., :-1]
            diff_term = xp.concatenate((d0, d_mid, dn), axis=-1)
        return val + diff_term

    def _residual_and_scale(u_val):
        u_c = xp.clip(u_val, -_LOG_EXP_CLIP, u_hi_cap)
        h = xp.exp(u_c)
        a_k = safe_b1_n * (h[None, ...] / (h[None, ...] + k_4))
        lhs = _lap_apply(h, safe_r_h) + xp.sum(_lap_apply(a_k, safe_r_b_4), axis=0)
        res = lhs - rhs_h
        scale = xp.maximum(h + xp.sum(a_k, axis=0) + xp.abs(rhs_h), 1e-300)
        return res, scale, h

    def _newton_iter(_, u_cur):
        res, scale, h = _residual_and_scale(u_cur)
        rel_norm = xp.max(xp.abs(res) / scale, axis=-1)  # [B1, B2]
        done = rel_norm <= 1e-15

        denom_k = h[None, ...] + k_4
        s_k = safe_b1_n * (k_4 / denom_k) * (h[None, ...] / denom_k)  # [B_g, B1, B2, n]
        c_j = h + xp.sum(s_k, axis=0)  # [B1, B2, n]
        lam_j = safe_r_h * h + xp.sum(safe_r_b_4 * s_k, axis=0)  # [B1, B2, n]
        diag = c_j + deg * lam_j
        if n == 1:
            du_raw = -res / xp.where(diag > 0.0, diag, 1.0)
        elif n == 2:
            c_off = xp.where(is_periodic, 2.0, 1.0)
            sub = -c_off * lam_j[..., :1]
            sup = -c_off * lam_j[..., 1:]
            du_raw = _thomas_solve_varying_last_axis(sub, diag, sup, -res, xp=xp)
        else:
            sub = -lam_j[..., :-1]
            sup = -lam_j[..., 1:]
            c0n = xp.where(is_periodic, -lam_j[..., -1], 0.0)
            cn0 = xp.where(is_periodic, -lam_j[..., 0], 0.0)
            du_raw = _cyclic_tridiag_solve_last_axis(sub, diag, sup, c0n, cn0, -res, is_periodic, xp=xp)

        du_raw = xp.where(done[..., None] | (~xp.isfinite(du_raw)), 0.0, du_raw)
        du_max = xp.max(xp.abs(du_raw), axis=-1, keepdims=True)
        cap = FACILITATED_STEP_CAP / xp.maximum(du_max, FACILITATED_STEP_CAP)
        du = cap * du_raw

        chosen = xp.zeros((b1, b2), dtype=xp.float64)
        found = done
        if xp is np:
            for step_t in FACILITATED_LINE_LADDER:
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, u_hi_cap)
                r_try, sc_try, _ = _residual_and_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=-1)
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm) | ((step_t == 1.0) & (du_max[..., 0] <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~found)
                chosen = xp.where(accept, step_t, chosen)
                found = found | accept
        else:
            import jax

            ladder = xp.asarray(FACILITATED_LINE_LADDER, dtype=xp.float64)

            def _ls_body(j, carry):
                ch, fd = carry
                step_t = ladder[j]
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, u_hi_cap)
                r_try, sc_try, _ = _residual_and_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=-1)
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm) | ((j == 0) & (du_max[..., 0] <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~fd)
                return (xp.where(accept, step_t, ch), fd | accept)

            chosen, found = jax.lax.fori_loop(0, len(FACILITATED_LINE_LADDER), _ls_body, (chosen, found))
        chosen = xp.where(found, chosen, FACILITATED_LINE_LADDER[-1])
        return xp.where(done[..., None], u_cur, xp.clip(u_cur + chosen[..., None] * du, -_LOG_EXP_CLIP, u_hi_cap))

    u0 = xp.clip(xp.log(xp.where(xp.isfinite(x_star[0]) & (x_star[0] > 0.0), x_star[0], 1.0)), -_LOG_EXP_CLIP, u_hi_cap)
    if xp is np:
        u1 = u0
        for i in range(FACILITATED_NEWTON_STEPS):
            u1 = _newton_iter(i, u1)
    else:
        import jax

        u1 = jax.lax.fori_loop(0, FACILITATED_NEWTON_STEPS, _newton_iter, u0)

    res_fin, scale_fin, h1 = _residual_and_scale(u1)
    newton_ok = (
        in_ok
        & xp.all(xp.isfinite(u1) & (u1 < (u_hi_cap - 1.0)) & xp.isfinite(h1) & (h1 > 0.0))
        & xp.all(xp.isfinite(res_fin) & (xp.abs(res_fin) <= FACILITATED_RESIDUAL_RTOL * scale_fin))
    )

    # 3. Speciation at (h1, B1) and D266 single-expression face-flux reconstruction
    denom1 = h1[None, ...] + k_4
    a1 = safe_b1_n * (h1[None, ...] / denom1)  # [B_g, B1, B2, n]
    b1_base = safe_b1_n * (k_4 / denom1)  # [B_g, B1, B2, n]
    forms1 = xp.stack((b1_base, a1), axis=1)  # [B_g, 2, B1, B2, n]
    x1 = h1[None, ...]  # [1, B1, B2, n]

    m_low_h = xp.where(has_dir_low, safe_r_bc_hl * v_vox * (h_bc_l - h1[..., :1]), 0.0)
    m_high_h = xp.where(has_dir_high, safe_r_bc_hh * v_vox * (h_bc_h - h1[..., -1:]), 0.0)
    m_low_a = xp.where(has_dir_low, safe_r_bc_bl[:, None, None, None] * v_vox * (a_bc_l[:, None, None, None] - a1[..., :1]), 0.0)
    m_high_a = xp.where(has_dir_high, safe_r_bc_bh[:, None, None, None] * v_vox * (a_bc_h[:, None, None, None] - a1[..., -1:]), 0.0)
    b_bc_l = forms_bc_l[:, 0]
    b_bc_h = forms_bc_h[:, 0]
    m_low_b = xp.where(has_dir_low, safe_r_bc_bl[:, None, None, None] * v_vox * (b_bc_l[:, None, None, None] - b1_base[..., :1]), 0.0)
    m_high_b = xp.where(has_dir_high, safe_r_bc_bh[:, None, None, None] * v_vox * (b_bc_h[:, None, None, None] - b1_base[..., -1:]), 0.0)

    if n == 1:
        m_int_h = xp.zeros((b1, b2, 1), dtype=xp.float64)
        m_wrap_h = xp.zeros_like(m_low_h)
        m_int_a = xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_a = xp.zeros_like(m_low_a)
        m_int_b = xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_b = xp.zeros_like(m_low_b)
    else:
        m_int_h = safe_r_h * v_vox * (h1[..., :-1] - h1[..., 1:])
        m_wrap_h = xp.where(is_periodic, safe_r_h * v_vox * (h1[..., -1:] - h1[..., :1]), 0.0)
        m_int_a = safe_r_b_4 * v_vox * (a1[..., :-1] - a1[..., 1:])
        m_wrap_a = xp.where(is_periodic, safe_r_b_4 * v_vox * (a1[..., -1:] - a1[..., :1]), 0.0)
        m_int_b = safe_r_b_4 * v_vox * (b1_base[..., :-1] - b1_base[..., 1:])
        m_wrap_b = xp.where(is_periodic, safe_r_b_4 * v_vox * (b1_base[..., -1:] - b1_base[..., :1]), 0.0)

    m_int_H = m_int_h + xp.sum(m_int_a, axis=0)
    m_wrap_H = m_wrap_h + xp.sum(m_wrap_a, axis=0)
    m_low_H = m_low_h + xp.sum(m_low_a, axis=0)
    m_high_H = m_high_h + xp.sum(m_high_a, axis=0)

    m_int_B = m_int_a + m_int_b
    m_wrap_B = m_wrap_a + m_wrap_b
    m_low_B = m_low_a + m_low_b
    m_high_B = m_high_a + m_high_b

    arr_new_H = arr_star_buf[0] + _divergence_1d(m_int_H, m_wrap_H, m_low_H, m_high_H, n, xp=xp)
    arr_new_B = arr_star_buf[1:] + _divergence_1d(m_int_B, m_wrap_B, m_low_B, m_high_B, n, xp=xp)
    arr_new_buf = xp.concatenate((arr_new_H[None, ...], arr_new_B), axis=0)
    m_low_be = xp.concatenate((m_low_H[None, ...], m_low_B), axis=0)
    m_high_be = xp.concatenate((m_high_H[None, ...], m_high_B), axis=0)

    # Exact D266 reconstruction check against (h1 + sum a1, B1)
    h1_tot_check = (h1 + xp.sum(a1, axis=0)) * v_vox
    recon_h_ok = xp.all(
        xp.abs(arr_new_H - h1_tot_check)
        <= xp.maximum(FACILITATED_RESIDUAL_RTOL * xp.maximum(xp.abs(h1_tot_check), 1e-300), 1e-300)
    )
    recon_b_err = xp.max(xp.abs(arr_new_B - arr1_b))
    recon_b_scale = xp.maximum(xp.max(xp.abs(arr1_b)), 1e-300)
    recon_b_ok = recon_b_err <= THOMAS_RECON_ULPS * np.finfo(float).eps * recon_b_scale

    # Exact non-negative BE rate heat + Bregman speciation heat (in fmol, before * rt)
    q_rate_l = _species_be_rate_heat_m(
        x1, xp.asarray([safe_r_h], dtype=xp.float64), bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp
    )
    q_rate_a = _species_be_rate_heat_m(a1, safe_r_b, bc_low, bc_high, a_bc_l, a_bc_h, v_vox, xp=xp)
    q_rate_b = _species_be_rate_heat_m(b1_base, safe_r_b, bc_low, bc_high, b_bc_l, b_bc_h, v_vox, xp=xp)
    q_breg_l = v_vox * xp.sum(_c_dst_phi_ratio(x_star, x1, xp=xp), axis=(1, 2, 3))
    q_breg_b = v_vox * xp.sum(_c_dst_phi_ratio(forms_star, forms1, xp=xp), axis=(1, 2, 3, 4))
    q_be_l = q_rate_l + q_breg_l
    q_be_b = q_rate_a + q_rate_b + q_breg_b

    pos_ok = xp.all(xp.isfinite(arr_new_H) & (arr_new_H > 0.0)) & xp.all(
        xp.isfinite(arr_new_B) & (arr_new_B >= 0.0)
    )
    ok = in_ok & b1_ok & newton_ok & recon_h_ok & recon_b_ok & pos_ok
    if return_face_flux:
        m_int_be = xp.concatenate((m_int_H[None, ...], m_int_B), axis=0)
        m_wrap_be = xp.concatenate((m_wrap_H[None, ...], m_wrap_B), axis=0)
        f_be = _assemble_face_flux_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        return arr_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, ok, f_be
    return arr_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, ok


def _be_1d_immobile_general(
    arr_star_buf,
    u_star,
    x_star,
    forms_star,
    r_l,
    bc_low,
    bc_high,
    x_bc_l,
    x_bc_h,
    bp: BufferedClosureParams,
    voxel_volume_pL,
    *,
    return_face_flux: bool = False,
    xp,
):
    """Exact Backward-Euler 1D solve for general cells.binding.rapid_binding@1 with immobile binders (D_B = 0)
    and arbitrary ligand diffusivities D_{L_i} >= 0, via L x L block-tridiagonal damped Newton."""
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    b1, b2, n = arr_star_buf.shape[1], arr_star_buf.shape[2], arr_star_buf.shape[3]
    b_lines = b1 * b2
    v_vox = voxel_volume_pL

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET

    t_l_star = arr_star_buf[:l_g].reshape((l_g, b_lines, n)) / v_vox
    t_b_fixed = arr_star_buf[l_g:].reshape((b_g, b_lines, n)) / v_vox
    safe_tb = xp.where(xp.isfinite(t_b_fixed) & (t_b_fixed >= 0.0), t_b_fixed, 0.0)

    r_l_3 = r_l[:, None, None]  # [L, 1, 1]
    r_bc_ll = xp.where(has_dir_low, 2.0 * r_l, 0.0)
    r_bc_lh = xp.where(has_dir_high, 2.0 * r_l, 0.0)
    b_bc_0 = (r_bc_ll * x_bc_l)[:, None, None]  # [L, 1, 1]
    b_bc_n = (r_bc_lh * x_bc_h)[:, None, None]

    if n == 1:
        rhs_l = t_l_star + b_bc_0 + b_bc_n
        deg = xp.broadcast_to(
            (xp.where(has_dir_low, 2.0, 0.0) + xp.where(has_dir_high, 2.0, 0.0))[None, None],
            (b_lines, 1),
        )
    else:
        idx_n = xp.arange(n)[None, :]
        rhs_l = (
            t_l_star
            + xp.where(idx_n[None, :, :] == 0, b_bc_0, 0.0)
            + xp.where(idx_n[None, :, :] == (n - 1), b_bc_n, 0.0)
        )
        deg_0 = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_low, 2.0, 0.0))
        deg_n = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_high, 2.0, 0.0))
        deg = xp.broadcast_to(
            xp.where(idx_n == 0, deg_0, xp.where(idx_n == (n - 1), deg_n, 2.0)),
            (b_lines, n),
        )

    held_all = xp.ones((l_g, b_lines, n), dtype=bool)
    eye_l = xp.eye(l_g, dtype=xp.float64)

    def _lap_l(x_val):
        if n == 1:
            return (1.0 + deg[None, :, :] * r_l_3) * x_val
        f_int = r_l_3 * (x_val[..., :-1] - x_val[..., 1:])
        f_wrap = xp.where(is_periodic, r_l_3 * (x_val[..., -1:] - x_val[..., :1]), 0.0)
        d0 = f_int[..., :1] - f_wrap + xp.where(has_dir_low, 2.0 * r_l_3 * x_val[..., :1], 0.0)
        dn = -f_int[..., -1:] + f_wrap + xp.where(has_dir_high, 2.0 * r_l_3 * x_val[..., -1:], 0.0)
        if n == 2:
            dt = xp.concatenate((d0, dn), axis=-1)
        else:
            dt = xp.concatenate((d0, f_int[..., 1:] - f_int[..., :-1], dn), axis=-1)
        return x_val + dt

    def _res_scale(u_val):
        u_c = xp.clip(u_val, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
        x = xp.exp(u_c)
        _, _, p = rb._forms(u_c, bp.log_beta, bp.counts, bp.present, xp=xp)
        mean, absolute, _ = rb._moments(p, bp.counts, xp=xp)
        bound = xp.einsum("bmn,blmn->lmn", safe_tb, mean)
        lhs = _lap_l(x) + bound
        res = lhs - rhs_l
        scale = xp.maximum(x + xp.einsum("bmn,blmn->lmn", safe_tb, absolute) + xp.abs(rhs_l), 1e-300)
        return res, scale, x

    def _newton_iter(_, u_cur):
        res, scale, x = _res_scale(u_cur)  # [L, B_lines, n]
        rel_norm = xp.max(xp.abs(res) / scale, axis=(0, 2))  # [B_lines]
        done = rel_norm <= 1e-15

        hess = rb._hessian(u_cur, safe_tb, bp.log_beta, bp.counts, bp.present, held_all, xp=xp)  # [L, L, B, n]
        h_bnll = xp.moveaxis(hess, (0, 1), (2, 3))  # [B, n, L, L]
        lam_bnl = xp.moveaxis(r_l_3 * x, 0, -1)  # [B, n, L]
        diag_ll = h_bnll + (deg[:, :, None] * lam_bnl)[:, :, :, None] * eye_l[None, None, :, :]
        rhs_bnl = -xp.moveaxis(res, 0, -1)  # [B, n, L]

        if n == 1:
            du_bnl = xp.linalg.solve(diag_ll[:, 0], rhs_bnl[:, 0, :, None])[:, None, :, 0]
        elif n == 2:
            c_off = xp.where(is_periodic, 2.0, 1.0)
            sub_d = -c_off * lam_bnl[:, :1, :]
            sup_d = -c_off * lam_bnl[:, 1:, :]
            du_bnl = _block_tridiag_solve_last_axis(
                sub_d, diag_ll, sup_d, rhs_bnl[..., None], xp=xp
            )[..., 0]
        else:
            sub_d = -lam_bnl[:, :-1, :]
            sup_d = -lam_bnl[:, 1:, :]
            c0n_d = xp.where(is_periodic, -lam_bnl[:, -1, :], 0.0)
            cn0_d = xp.where(is_periodic, -lam_bnl[:, 0, :], 0.0)
            du_bnl = _block_cyclic_tridiag_solve(
                sub_d, diag_ll, sup_d, c0n_d, cn0_d, rhs_bnl, is_periodic, xp=xp
            )

        du_raw = xp.moveaxis(du_bnl, -1, 0)  # [L, B, n]
        du_raw = xp.where(done[None, :, None] | (~xp.isfinite(du_raw)), 0.0, du_raw)
        du_max = xp.max(xp.abs(du_raw), axis=(0, 2))  # [B]
        cap = FACILITATED_STEP_CAP / xp.maximum(du_max, FACILITATED_STEP_CAP)
        du = cap[None, :, None] * du_raw

        chosen = xp.zeros((b_lines,), dtype=xp.float64)
        found = done
        if xp is np:
            for step_t in FACILITATED_LINE_LADDER:
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
                r_try, sc_try, _ = _res_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=(0, 2))
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm) | ((step_t == 1.0) & (du_max <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~found)
                chosen = xp.where(accept, step_t, chosen)
                found = found | accept
        else:
            import jax

            ladder = xp.asarray(FACILITATED_LINE_LADDER, dtype=xp.float64)

            def _ls_body_gen(j, carry):
                ch, fd = carry
                step_t = ladder[j]
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
                r_try, sc_try, _ = _res_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=(0, 2))
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm) | ((j == 0) & (du_max <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~fd)
                return (xp.where(accept, step_t, ch), fd | accept)

            chosen, found = jax.lax.fori_loop(
                0, len(FACILITATED_LINE_LADDER), _ls_body_gen, (chosen, found)
            )
        chosen = xp.where(found, chosen, FACILITATED_LINE_LADDER[-1])
        return xp.where(
            done[None, :, None],
            u_cur,
            xp.clip(u_cur + chosen[None, :, None] * du, -_LOG_EXP_CLIP, _LOG_EXP_CLIP),
        )

    u0 = u_star.reshape((l_g, b_lines, n))
    if xp is np:
        u1 = u0
        for i in range(FACILITATED_NEWTON_STEPS):
            u1 = _newton_iter(i, u1)
    else:
        import jax

        u1 = jax.lax.fori_loop(0, FACILITATED_NEWTON_STEPS, _newton_iter, u0)

    res_fin, sc_fin, x1_flat = _res_scale(u1)
    newton_ok = (
        xp.all(xp.isfinite(u1) & xp.isfinite(x1_flat) & (x1_flat > 0.0))
        & xp.all(xp.isfinite(res_fin) & (xp.abs(res_fin) <= FACILITATED_RESIDUAL_RTOL * sc_fin))
    )
    x1_s, forms1_s = rb.speciation(u1, safe_tb, bp.log_beta, bp.counts, bp.present, xp=xp)
    x1 = x1_s.reshape((l_g, b1, b2, n))
    f_g = bp.present.shape[1]
    forms1 = forms1_s.reshape((b_g, f_g, b1, b2, n))

    # D266 single-expression face-flux reconstruction (free ligands only; D_B == 0)
    r_l_4 = r_l[:, None, None, None]
    m_low_l = xp.where(has_dir_low, 2.0 * r_l_4 * v_vox * (x_bc_l[:, None, None, None] - x1[..., :1]), 0.0)
    m_high_l = xp.where(has_dir_high, 2.0 * r_l_4 * v_vox * (x_bc_h[:, None, None, None] - x1[..., -1:]), 0.0)
    if n == 1:
        m_int_l = xp.zeros((l_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_l = xp.zeros_like(m_low_l)
    else:
        m_int_l = r_l_4 * v_vox * (x1[..., :-1] - x1[..., 1:])
        m_wrap_l = xp.where(is_periodic, r_l_4 * v_vox * (x1[..., -1:] - x1[..., :1]), 0.0)

    arr_new_l = arr_star_buf[:l_g] + _divergence_1d(m_int_l, m_wrap_l, m_low_l, m_high_l, n, xp=xp)
    arr_new_b = arr_star_buf[l_g:]
    arr_new_buf = xp.concatenate((arr_new_l, arr_new_b), axis=0)
    m_low_be = xp.concatenate((m_low_l, xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)), axis=0)
    m_high_be = xp.concatenate((m_high_l, xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)), axis=0)

    # Check joint margin t* > 0 and positive ligand totals
    t_l_new = arr_new_l.reshape((l_g, b_lines * n)) / v_vox
    t_b_new = arr_new_b.reshape((b_g, b_lines * n)) / v_vox
    margin = rb.joint_margin(
        t_l_new,
        t_b_new,
        bp.counts,
        bp.present,
        bp.margin_vertices,
        xp.ones((l_g, b_lines * n), dtype=bool),
        xp=xp,
    )
    pos_ok = (
        xp.all(xp.isfinite(arr_new_l) & (arr_new_l > 0.0))
        & xp.all(xp.isfinite(arr_new_b) & (arr_new_b >= 0.0))
        & xp.all(margin > 0.0)
    )

    q_rate_l = _species_be_rate_heat_m(x1, r_l, bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp)
    phi_l, phi_b = speciation_divergence_split(x_star, forms_star, x1, forms1, bp, xp=xp)
    q_be_l = q_rate_l + v_vox * xp.sum(phi_l, axis=(1, 2, 3))
    q_be_b = v_vox * xp.sum(phi_b, axis=(1, 2, 3))
    if return_face_flux:
        z_int_b = xp.zeros((b_g, b1, b2, max(n - 1, 1)), dtype=xp.float64)
        z_end_b = xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)
        m_int_be = xp.concatenate((m_int_l, z_int_b), axis=0)
        m_wrap_be = xp.concatenate((m_wrap_l, z_end_b), axis=0)
        f_be = _assemble_face_flux_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        return arr_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, newton_ok & pos_ok, f_be
    return arr_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, newton_ok & pos_ok


def _diffusion_1d_cn_substep_buffered(
    arr_buf,
    r_l,
    r_b,
    equal_d,
    immobile_b,
    bc_low,
    bc_high,
    c_tot_bc_l,
    c_tot_bc_h,
    u_bc_l,
    u_bc_h,
    forms_bc_l,
    forms_bc_h,
    cp_buf,
    inv_d_buf,
    sm_z_buf,
    sm_v0_buf,
    sm_vn_buf,
    sm_inv_denom_buf,
    sub_neg_buf,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    face_flux_readout: str = FACE_FLUX_NONE,
    xp,
):
    """One exact buffered & facilitated 1D Crank-Nicolson substep BE(sigma) o EE(sigma) along
    axis -1 of `arr_buf [L_g + B_g, B1, B2, n]` (fmol).

    Returns `(arr_new_buf, q_diff_buf [L_g+B_g], bc_src_buf [L_g+B_g], bc_sink_buf [L_g+B_g],
    bc_work_buf [L_g+B_g], mag_diff_buf [L_g+B_g], ok_scalar_bool)` when
    `face_flux_readout == 'none'`, or appends `face_flux` when readout is enabled.
    """
    want_flux = face_flux_readout != FACE_FLUX_NONE
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    f_g = forms_bc_l.shape[1]
    b1, b2, n = arr_buf.shape[1], arr_buf.shape[2], arr_buf.shape[3]
    v_vox = voxel_volume_pL
    rt = 1e-3 * R * temperature_K

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET

    x_bc_l = xp.exp(xp.clip(u_bc_l, -_LOG_EXP_CLIP, _LOG_EXP_CLIP))  # [L_g]
    x_bc_h = xp.exp(xp.clip(u_bc_h, -_LOG_EXP_CLIP, _LOG_EXP_CLIP))  # [L_g]

    # -------------------- 1. Explicit half-sweep EE(sigma) (unified for all D >= 0) --------------------
    _, x0, forms0, ok_eq0 = solve_buffered_equilibrium(
        arr_buf[:l_g] / v_vox, arr_buf[l_g:] / v_vox, bp, xp=xp
    )

    x_mix, q_mix_l, m_int_x, m_wrap_x, m_low_x, m_high_x = _ee_1d_species_step(
        x0, r_l, bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp
    )
    forms0_flat = forms0.reshape((b_g * f_g, b1, b2, n))
    r_bf = xp.repeat(r_b, f_g)
    f_bc_l_flat = forms_bc_l.reshape((b_g * f_g,))
    f_bc_h_flat = forms_bc_h.reshape((b_g * f_g,))
    forms_mix_flat, q_mix_bf, m_int_bf, m_wrap_bf, m_low_bf, m_high_bf = _ee_1d_species_step(
        forms0_flat, r_bf, bc_low, bc_high, f_bc_l_flat, f_bc_h_flat, v_vox, xp=xp
    )
    forms_mix = forms_mix_flat.reshape((b_g, f_g, b1, b2, n))
    q_mix_b = xp.sum(q_mix_bf.reshape((b_g, f_g)), axis=1)

    # Reconstruct conserved-total EE transfers directly from species transfers (exact 0-ULP mass conservation)
    m_int_f = m_int_bf.reshape((b_g, f_g, b1, b2, -1))
    m_wrap_f = m_wrap_bf.reshape((b_g, f_g, b1, b2, 1))
    m_low_f = m_low_bf.reshape((b_g, f_g, b1, b2, 1))
    m_high_f = m_high_bf.reshape((b_g, f_g, b1, b2, 1))

    if not bp.is_general:
        m_int_L_ee = m_int_x + xp.sum(m_int_f[:, 1, ...], axis=0)[None, ...]
        m_wrap_L_ee = m_wrap_x + xp.sum(m_wrap_f[:, 1, ...], axis=0)[None, ...]
        m_low_L_ee = m_low_x + xp.sum(m_low_f[:, 1, ...], axis=0)[None, ...]
        m_high_L_ee = m_high_x + xp.sum(m_high_f[:, 1, ...], axis=0)[None, ...]
        m_int_B_ee = xp.sum(m_int_f, axis=1)
        m_wrap_B_ee = xp.sum(m_wrap_f, axis=1)
        m_low_B_ee = xp.sum(m_low_f, axis=1)
        m_high_B_ee = xp.sum(m_high_f, axis=1)
    else:
        pres = bp.present[:, :, None]  # [B, F, 1]
        cnt = xp.where(pres, bp.counts, 0.0)  # [B, F, L]
        m_int_L_ee = m_int_x + xp.einsum("bfl,bfijk->lijk", cnt, m_int_f)
        m_wrap_L_ee = m_wrap_x + xp.einsum("bfl,bfijk->lijk", cnt, m_wrap_f)
        m_low_L_ee = m_low_x + xp.einsum("bfl,bfijk->lijk", cnt, m_low_f)
        m_high_L_ee = m_high_x + xp.einsum("bfl,bfijk->lijk", cnt, m_high_f)
        p_mask = bp.present[:, :, None, None, None]
        m_int_B_ee = xp.sum(xp.where(p_mask, m_int_f, 0.0), axis=1)
        m_wrap_B_ee = xp.sum(xp.where(p_mask, m_wrap_f, 0.0), axis=1)
        m_low_B_ee = xp.sum(xp.where(p_mask, m_low_f, 0.0), axis=1)
        m_high_B_ee = xp.sum(xp.where(p_mask, m_high_f, 0.0), axis=1)

    m_int_tot_ee = xp.concatenate((m_int_L_ee, m_int_B_ee), axis=0)
    m_wrap_tot_ee = xp.concatenate((m_wrap_L_ee, m_wrap_B_ee), axis=0)
    m_low_ee = xp.concatenate((m_low_L_ee, m_low_B_ee), axis=0)
    m_high_ee = xp.concatenate((m_high_L_ee, m_high_B_ee), axis=0)
    arr_star = arr_buf + _divergence_1d(m_int_tot_ee, m_wrap_tot_ee, m_low_ee, m_high_ee, n, xp=xp)
    ee_pos_ok = xp.all(xp.isfinite(arr_star[:l_g]) & (arr_star[:l_g] > 0.0)) & xp.all(
        xp.isfinite(arr_star[l_g:]) & (arr_star[l_g:] >= 0.0)
    )

    # Local rapid re-equilibration after species-level convex mixing
    u_star, x_star, forms_star, ok_eq_star = solve_buffered_equilibrium(
        arr_star[:l_g] / v_vox, arr_star[l_g:] / v_vox, bp, xp=xp
    )
    phi_reeq_l, phi_reeq_b = speciation_divergence_split(
        x_mix, forms_mix, x_star, forms_star, bp, xp=xp
    )
    q_reeq_l = v_vox * xp.sum(phi_reeq_l, axis=(1, 2, 3))
    q_reeq_b = v_vox * xp.sum(phi_reeq_b, axis=(1, 2, 3))
    q_ee_buf = rt * xp.concatenate((q_mix_l + q_reeq_l, q_mix_b + q_reeq_b), axis=0)

    # -------------------- 2. Implicit half-sweep BE(sigma) --------------------
    def _be_equal_d(_):
        r_all = xp.concatenate((r_l, r_b), axis=0)
        r_4 = r_all[:, None, None, None]
        r_bc_l = xp.where(has_dir_low, 2.0 * r_4, 0.0)
        r_bc_h = xp.where(has_dir_high, 2.0 * r_4, 0.0)
        c_l = c_tot_bc_l[:, None, None, None]
        c_h = c_tot_bc_h[:, None, None, None]
        rhs_l = xp.where(has_dir_low, r_bc_l * v_vox * c_l, 0.0)
        rhs_h = xp.where(has_dir_high, r_bc_h * v_vox * c_h, 0.0)
        if n == 1:
            rhs = arr_star + rhs_l + rhs_h
        else:
            idx_line = xp.arange(n)[None, None, None, :]
            rhs = (
                arr_star
                + xp.where(idx_line == 0, rhs_l, 0.0)
                + xp.where(idx_line == (n - 1), rhs_h, 0.0)
            )
        y = thomas_solve_last_axis(rhs, cp_buf, inv_d_buf, sub_neg_buf, xp=xp)
        if n >= 3:
            v_dot_y = sm_v0_buf[:, None, None] * y[..., 0] + sm_vn_buf[:, None, None] * y[..., -1]
            corr = (v_dot_y * sm_inv_denom_buf[:, None, None])[..., None] * sm_z_buf[:, None, None, :]
            arr1 = xp.where(is_periodic, y - corr, y)
        else:
            arr1 = y

        # D266 single-expression flux reconstruction from conserved totals arr1
        m_low_b = xp.where(has_dir_low, r_bc_l * (v_vox * c_l - arr1[..., :1]), 0.0)
        m_high_b = xp.where(has_dir_high, r_bc_h * (v_vox * c_h - arr1[..., -1:]), 0.0)
        if n == 1:
            arr_new = arr_star + m_low_b + m_high_b
            m_int_b = None
            m_wrap_b = None
        else:
            m_int_b = r_4 * (arr1[..., :-1] - arr1[..., 1:])
            m_wrap_b = xp.where(is_periodic, r_4 * (arr1[..., -1:] - arr1[..., :1]), 0.0)
            arr_new = arr_star + _divergence_1d(m_int_b, m_wrap_b, m_low_b, m_high_b, n, xp=xp)

        recon_err = xp.max(xp.abs(arr_new - arr1))
        arr1_scale = xp.maximum(xp.max(xp.abs(arr1)), 1e-300)
        recon_ok = recon_err <= THOMAS_RECON_ULPS * np.finfo(float).eps * arr1_scale
        _, x1, forms1, ok_eq1 = solve_buffered_equilibrium(
            arr1[:l_g] / v_vox, arr1[l_g:] / v_vox, bp, xp=xp
        )
        q_rate_l = _species_be_rate_heat_m(x1, r_l, bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp)
        forms1_flat = forms1.reshape((b_g * f_g, b1, b2, n))
        q_rate_bf = _species_be_rate_heat_m(
            forms1_flat, r_bf, bc_low, bc_high, f_bc_l_flat, f_bc_h_flat, v_vox, xp=xp
        )
        if bp.is_general:
            q_rate_b = xp.sum(xp.where(bp.present, q_rate_bf.reshape((b_g, f_g)), 0.0), axis=1)
        else:
            q_rate_b = xp.sum(q_rate_bf.reshape((b_g, f_g)), axis=1)
        phi_breg_l, phi_breg_b = speciation_divergence_split(
            x_star, forms_star, x1, forms1, bp, xp=xp
        )
        q_be_l = q_rate_l + v_vox * xp.sum(phi_breg_l, axis=(1, 2, 3))
        q_be_b = q_rate_b + v_vox * xp.sum(phi_breg_b, axis=(1, 2, 3))
        pos1_ok = xp.all(xp.isfinite(arr_new[:l_g]) & (arr_new[:l_g] > 0.0)) & xp.all(
            xp.isfinite(arr_new[l_g:]) & (arr_new[l_g:] >= 0.0)
        )
        if want_flux:
            m_wrap_f = xp.zeros_like(m_low_b) if m_wrap_b is None else m_wrap_b
            f_be = _assemble_face_flux_1d(m_int_b, m_wrap_f, m_low_b, m_high_b, n, xp=xp)
            return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, recon_ok & xp.all(ok_eq1) & pos1_ok, f_be
        return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, recon_ok & xp.all(ok_eq1) & pos1_ok

    def _be_unequal_d(_):
        if not bp.is_general:
            out_m = _be_1d_facilitated_monoprotic(
                arr_star,
                x_star,
                forms_star,
                r_l[0],
                r_b,
                bc_low,
                bc_high,
                x_bc_l,
                x_bc_h,
                forms_bc_l,
                forms_bc_h,
                cp_buf[1:],
                inv_d_buf[1:],
                sm_z_buf[1:],
                sm_v0_buf[1:],
                sm_vn_buf[1:],
                sm_inv_denom_buf[1:],
                sub_neg_buf[1:],
                c_tot_bc_l[1:],
                c_tot_bc_h[1:],
                bp.k_mM,
                v_vox,
                return_face_flux=want_flux,
                xp=xp,
            )
            if want_flux:
                arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_m
                return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be
            arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_m
            return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be
        if l_g == 1 and f_g == 2:
            def _do_monoprotic(_):
                out_m = _be_1d_facilitated_monoprotic(
                    arr_star,
                    x_star,
                    forms_star,
                    r_l[0],
                    r_b,
                    bc_low,
                    bc_high,
                    x_bc_l,
                    x_bc_h,
                    forms_bc_l,
                    forms_bc_h,
                    cp_buf[1:],
                    inv_d_buf[1:],
                    sm_z_buf[1:],
                    sm_v0_buf[1:],
                    sm_vn_buf[1:],
                    sm_inv_denom_buf[1:],
                    sub_neg_buf[1:],
                    c_tot_bc_l[1:],
                    c_tot_bc_h[1:],
                    bp.k_mM,
                    v_vox,
                    return_face_flux=want_flux,
                    xp=xp,
                )
                if want_flux:
                    arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_m
                    return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be
                arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_m
                return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be

            def _do_immob(_):
                out_i = _be_1d_immobile_general(
                    arr_star,
                    u_star,
                    x_star,
                    forms_star,
                    r_l,
                    bc_low,
                    bc_high,
                    x_bc_l,
                    x_bc_h,
                    bp,
                    v_vox,
                    return_face_flux=want_flux,
                    xp=xp,
                )
                if want_flux:
                    arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_i
                    return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b, f_be
                arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_i
                return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b

            if xp is np:
                return _do_monoprotic(None) if bool(bp.is_b4) else _do_immob(None)
            import jax

            return jax.lax.cond(bp.is_b4, _do_monoprotic, _do_immob, None)

        out_g = _be_1d_immobile_general(
            arr_star,
            u_star,
            x_star,
            forms_star,
            r_l,
            bc_low,
            bc_high,
            x_bc_l,
            x_bc_h,
            bp,
            v_vox,
            return_face_flux=want_flux,
            xp=xp,
        )
        if want_flux:
            arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_g
            return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b, f_be
        arr_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_g
        return arr_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b

    if xp is np:
        be_out = _be_equal_d(None) if bool(equal_d) else _be_unequal_d(None)
    else:
        import jax

        be_out = jax.lax.cond(equal_d, _be_equal_d, _be_unequal_d, None)

    if want_flux:
        arr_new, q_be_l, q_be_b, m_low_be, m_high_be, ok_be, f_be = be_out
    else:
        arr_new, q_be_l, q_be_b, m_low_be, m_high_be, ok_be = be_out

    q_be_buf = rt * xp.concatenate((q_be_l, q_be_b), axis=0)
    q_tot_buf = q_ee_buf + q_be_buf

    # Boundary source, sink, and exact envelope-theorem Dirichlet boundary work (EE + BE)
    m_low_tot = m_low_ee + m_low_be
    m_high_tot = m_high_ee + m_high_be
    bc_src_buf = xp.sum(xp.maximum(m_low_tot, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(m_high_tot, 0.0), axis=(1, 2, 3)
    )
    bc_sink_buf = xp.sum(xp.maximum(-m_low_tot, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(-m_high_tot, 0.0), axis=(1, 2, 3)
    )
    base_bc_l = forms_bc_l[:, 0]
    base_bc_h = forms_bc_h[:, 0]
    log_mu_l = xp.concatenate(
        (u_bc_l, xp.log(xp.where(has_dir_low & (base_bc_l > 0.0), base_bc_l, 1.0))), axis=0
    )
    log_mu_h = xp.concatenate(
        (u_bc_h, xp.log(xp.where(has_dir_high & (base_bc_h > 0.0), base_bc_h, 1.0))), axis=0
    )
    w_low_buf = xp.where(has_dir_low, rt * log_mu_l * xp.sum(m_low_tot, axis=(1, 2, 3)), 0.0)
    w_high_buf = xp.where(has_dir_high, rt * log_mu_h * xp.sum(m_high_tot, axis=(1, 2, 3)), 0.0)
    bc_work_buf = w_low_buf + w_high_buf
    mag_diff_buf = xp.abs(q_ee_buf) + xp.abs(q_be_buf) + xp.abs(w_low_buf) + xp.abs(w_high_buf)

    heat_ok = xp.all(xp.isfinite(q_tot_buf) & (q_tot_buf >= -HEAT_FLOOR_PJ)) & xp.all(
        xp.isfinite(bc_work_buf) & xp.isfinite(bc_src_buf) & xp.isfinite(bc_sink_buf)
    )
    ok = xp.all(ok_eq0) & ee_pos_ok & xp.all(ok_eq_star) & ok_be & heat_ok
    if want_flux:
        f_ee = _assemble_face_flux_1d(m_int_tot_ee, m_wrap_tot_ee, m_low_ee, m_high_ee, n, xp=xp)
        f_sub = f_ee + f_be
        face_flux = xp.sum(f_sub, axis=(1, 2)) if face_flux_readout == FACE_FLUX_AXIS_TOTALS else f_sub
        return arr_new, q_tot_buf, bc_src_buf, bc_sink_buf, bc_work_buf, mag_diff_buf, ok, face_flux
    return arr_new, q_tot_buf, bc_src_buf, bc_sink_buf, bc_work_buf, mag_diff_buf, ok


def _run_axis_sweep_buffered(
    grid_buf,
    axis: int,
    substeps,
    r_l,
    r_b,
    equal_d,
    immobile_b,
    bc_low,
    bc_high,
    c_tot_bc_l,
    c_tot_bc_h,
    u_bc_l,
    u_bc_h,
    forms_bc_l,
    forms_bc_h,
    cp_buf,
    inv_d_buf,
    sm_z_buf,
    sm_v0_buf,
    sm_vn_buf,
    sm_inv_denom_buf,
    sub_neg_buf,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    face_flux_readout: str = FACE_FLUX_NONE,
    xp,
):
    s_buf = grid_buf.shape[0]
    arr = grid_buf if axis == 3 else xp.moveaxis(grid_buf, axis, -1)
    z_s = xp.zeros((s_buf,), dtype=xp.float64)
    want_flux = face_flux_readout != FACE_FLUX_NONE

    if not want_flux:
        def one(carry):
            cur, q, src, sink, work, mag, ok = carry
            nxt, dq, dsrc, dsink, dwork, dmag, step_ok = _diffusion_1d_cn_substep_buffered(
                cur,
                r_l,
                r_b,
                equal_d,
                immobile_b,
                bc_low,
                bc_high,
                c_tot_bc_l,
                c_tot_bc_h,
                u_bc_l,
                u_bc_h,
                forms_bc_l,
                forms_bc_h,
                cp_buf,
                inv_d_buf,
                sm_z_buf,
                sm_v0_buf,
                sm_vn_buf,
                sm_inv_denom_buf,
                sub_neg_buf,
                voxel_volume_pL,
                temperature_K,
                bp,
                xp=xp,
            )
            return (nxt, q + dq, src + dsrc, sink + dsink, work + dwork, mag + dmag, ok & step_ok)

        init = (arr, z_s, z_s, z_s, z_s, z_s, xp.asarray(True))
        if xp is np:
            carry = init
            for _ in range(int(substeps)):
                carry = one(carry)
        else:
            import jax

            carry = jax.lax.fori_loop(0, substeps, lambda _, c: one(c), init)

        arr_out, q_s, src_s, sink_s, work_s, mag_s, ok = carry
        grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
        return grid_out, q_s, src_s, sink_s, work_s, mag_s, ok

    n = arr.shape[-1]
    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        flux_init = xp.zeros((s_buf, n + 1), dtype=xp.float64)
    else:
        flux_init = xp.zeros((s_buf, arr.shape[1], arr.shape[2], n + 1), dtype=xp.float64)

    def one_flux(carry):
        cur, q, src, sink, work, mag, flx, ok = carry
        nxt, dq, dsrc, dsink, dwork, dmag, step_ok, dflx = _diffusion_1d_cn_substep_buffered(
            cur,
            r_l,
            r_b,
            equal_d,
            immobile_b,
            bc_low,
            bc_high,
            c_tot_bc_l,
            c_tot_bc_h,
            u_bc_l,
            u_bc_h,
            forms_bc_l,
            forms_bc_h,
            cp_buf,
            inv_d_buf,
            sm_z_buf,
            sm_v0_buf,
            sm_vn_buf,
            sm_inv_denom_buf,
            sub_neg_buf,
            voxel_volume_pL,
            temperature_K,
            bp,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        return (nxt, q + dq, src + dsrc, sink + dsink, work + dwork, mag + dmag, flx + dflx, ok & step_ok)

    init_f = (arr, z_s, z_s, z_s, z_s, z_s, flux_init, xp.asarray(True))
    if xp is np:
        carry_f = init_f
        for _ in range(int(substeps)):
            carry_f = one_flux(carry_f)
    else:
        import jax

        carry_f = jax.lax.fori_loop(0, substeps, lambda _, c: one_flux(c), init_f)

    arr_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok = carry_f
    grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
    if face_flux_readout == FACE_FLUX_FULL_FACES and axis != 3:
        flx_out = xp.moveaxis(flx_out, -1, axis)
    return grid_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok


def adi_cn_3d_step_buffered(grid, p, temperature_K, bp: BufferedClosureParams, *, xp):
    """Strang-split 3D ADI Crank-Nicolson diffusion step for Phase 2b buffered & mixed grids:
        X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2).

    Buffered closure species advance with buffered/facilitated EE + BE (equal-D linear Thomas or
    unequal-D M-matrix/block-tridiagonal Newton); any unheld species on the same grid advance
    through the exact unbuffered 1D ADI-CN sweeps.
    """
    b_g = bp.bind_idx.shape[0]
    if b_g == 0:
        return adi_cn_3d_step(grid, p, temperature_K, xp=xp)

    s_g = grid.shape[0]
    l_g = bp.lig_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]
    buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
    v_vox = p.field_voxel_volume_pL

    cur_buf = _gather_rows(grid, buf_idx, xp=xp)
    q_buf = xp.zeros((l_g + b_g,), dtype=xp.float64)
    src_buf = xp.zeros((l_g + b_g,), dtype=xp.float64)
    sink_buf = xp.zeros((l_g + b_g,), dtype=xp.float64)
    work_buf = xp.zeros((l_g + b_g,), dtype=xp.float64)
    mag_buf = xp.zeros((l_g + b_g,), dtype=xp.float64)
    ok_tot = xp.asarray(True)

    sweeps = (
        (3, 0, "x"),
        (2, 1, "y"),
        (1, 2, "z"),
        (2, 1, "y"),
        (3, 0, "x"),
    )
    for grid_ax, dim_idx, tag in sweeps:
        r_l = _gather_rows(p.field_r_xyz[:, dim_idx], bp.lig_idx, xp=xp)
        r_b = _gather_rows(p.field_r_xyz[:, dim_idx], bp.bind_idx, xp=xp)
        cur_buf, dq, dsrc, dsink, dwork, dmag, ok = _run_axis_sweep_buffered(
            cur_buf,
            grid_ax,
            p.field_substeps_xyz[dim_idx],
            r_l,
            r_b,
            p.field_buf_equal_d_xyz[dim_idx],
            p.field_buf_immobile_binders_xyz[dim_idx],
            p.field_bc_kind[dim_idx, 0],
            p.field_bc_kind[dim_idx, 1],
            _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 0], buf_idx, xp=xp),
            _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 1], buf_idx, xp=xp),
            p.field_bc_free_u[:, dim_idx, 0],
            p.field_bc_free_u[:, dim_idx, 1],
            p.field_bc_forms_mM[:, :, dim_idx, 0],
            p.field_bc_forms_mM[:, :, dim_idx, 1],
            _gather_rows(getattr(p, f"field_thomas_{tag}_cp"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_inv_d"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_z"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_v0"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_vn"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_inv_denom"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sub_neg"), buf_idx, xp=xp),
            v_vox,
            temperature_K,
            bp,
            xp=xp,
        )
        q_buf = q_buf + dq
        src_buf = src_buf + dsrc
        sink_buf = sink_buf + dsink
        work_buf = work_buf + dwork
        mag_buf = mag_buf + dmag
        ok_tot = ok_tot & ok

    grid_out = _place_rows(xp.zeros_like(grid), buf_idx, cur_buf, xp=xp)
    q_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, q_buf, xp=xp)
    src_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, src_buf, xp=xp)
    sink_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, sink_buf, xp=xp)
    work_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, work_buf, xp=xp)
    mag_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, mag_buf, xp=xp)

    if u_g > 0:
        cur_u = _gather_rows(grid, bp.unheld_idx, xp=xp)
        qu = xp.zeros((u_g,), dtype=xp.float64)
        srcu = xp.zeros((u_g,), dtype=xp.float64)
        sinku = xp.zeros((u_g,), dtype=xp.float64)
        worku = xp.zeros((u_g,), dtype=xp.float64)
        magu = xp.zeros((u_g,), dtype=xp.float64)
        for grid_ax, dim_idx, tag in sweeps:
            cur_u, dq, dsrc, dsink, dwork, dmag, ok_u = _run_axis_sweep(
                cur_u,
                grid_ax,
                p.field_substeps_xyz[dim_idx],
                _gather_rows(p.field_r_xyz[:, dim_idx], bp.unheld_idx, xp=xp),
                p.field_bc_kind[dim_idx, 0],
                p.field_bc_kind[dim_idx, 1],
                _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 0], bp.unheld_idx, xp=xp),
                _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 1], bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_cp"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_inv_d"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_z"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_v0"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_vn"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_inv_denom"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sub_neg"), bp.unheld_idx, xp=xp),
                v_vox,
                temperature_K,
                xp=xp,
            )
            qu = qu + dq
            srcu = srcu + dsrc
            sinku = sinku + dsink
            worku = worku + dwork
            magu = magu + dmag
            ok_tot = ok_tot & ok_u
        grid_out = _place_rows(grid_out, bp.unheld_idx, cur_u, xp=xp)
        q_tot = _place_rows(q_tot, bp.unheld_idx, qu, xp=xp)
        src_tot = _place_rows(src_tot, bp.unheld_idx, srcu, xp=xp)
        sink_tot = _place_rows(sink_tot, bp.unheld_idx, sinku, xp=xp)
        work_tot = _place_rows(work_tot, bp.unheld_idx, worku, xp=xp)
        mag_tot = _place_rows(mag_tot, bp.unheld_idx, magu, xp=xp)

    return grid_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, ok_tot


def adi_cn_3d_step_buffered_readout(
    grid, p, temperature_K, bp: BufferedClosureParams, *, face_flux_readout: str, xp
):
    """Phase 2c buffered/mixed 3D ADI Crank-Nicolson diffusion step with opt-in signed
    face-transfer readout (`"axis_totals"` or `"full_faces"` in canonical (x, y, z) order).

    Returns `(grid_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, (flux_x, flux_y, flux_z),
    ok_tot)`.
    """
    b_g = bp.bind_idx.shape[0]
    if b_g == 0:
        g_out, _, q_t, src_t, sink_t, work_t, mag_t, flx_t, ok_t = adi_cn_3d_step_phase2c(
            grid,
            None,
            p,
            temperature_K,
            has_reservoirs=False,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        return g_out, q_t, src_t, sink_t, work_t, mag_t, flx_t, ok_t

    s_g, nz, ny, nx = grid.shape
    l_g = bp.lig_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]
    s_buf = l_g + b_g
    buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
    v_vox = p.field_voxel_volume_pL

    cur_buf = _gather_rows(grid, buf_idx, xp=xp)
    q_buf = xp.zeros((s_buf,), dtype=xp.float64)
    src_buf = xp.zeros((s_buf,), dtype=xp.float64)
    sink_buf = xp.zeros((s_buf,), dtype=xp.float64)
    work_buf = xp.zeros((s_buf,), dtype=xp.float64)
    mag_buf = xp.zeros((s_buf,), dtype=xp.float64)
    ok_tot = xp.asarray(True)

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        fluxes_buf = [
            xp.zeros((s_buf, nx + 1), dtype=xp.float64),
            xp.zeros((s_buf, ny + 1), dtype=xp.float64),
            xp.zeros((s_buf, nz + 1), dtype=xp.float64),
        ]
        fluxes_all = [
            xp.zeros((s_g, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, ny + 1), dtype=xp.float64),
            xp.zeros((s_g, nz + 1), dtype=xp.float64),
        ]
    else:
        fluxes_buf = [
            xp.zeros((s_buf, nz, ny, nx + 1), dtype=xp.float64),
            xp.zeros((s_buf, nz, ny + 1, nx), dtype=xp.float64),
            xp.zeros((s_buf, nz + 1, ny, nx), dtype=xp.float64),
        ]
        fluxes_all = [
            xp.zeros((s_g, nz, ny, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, nz, ny + 1, nx), dtype=xp.float64),
            xp.zeros((s_g, nz + 1, ny, nx), dtype=xp.float64),
        ]

    sweeps = (
        (3, 0, "x"),
        (2, 1, "y"),
        (1, 2, "z"),
        (2, 1, "y"),
        (3, 0, "x"),
    )
    for grid_ax, dim_idx, tag in sweeps:
        r_l = _gather_rows(p.field_r_xyz[:, dim_idx], bp.lig_idx, xp=xp)
        r_b = _gather_rows(p.field_r_xyz[:, dim_idx], bp.bind_idx, xp=xp)
        cur_buf, dq, dsrc, dsink, dwork, dmag, dflx, ok = _run_axis_sweep_buffered(
            cur_buf,
            grid_ax,
            p.field_substeps_xyz[dim_idx],
            r_l,
            r_b,
            p.field_buf_equal_d_xyz[dim_idx],
            p.field_buf_immobile_binders_xyz[dim_idx],
            p.field_bc_kind[dim_idx, 0],
            p.field_bc_kind[dim_idx, 1],
            _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 0], buf_idx, xp=xp),
            _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 1], buf_idx, xp=xp),
            p.field_bc_free_u[:, dim_idx, 0],
            p.field_bc_free_u[:, dim_idx, 1],
            p.field_bc_forms_mM[:, :, dim_idx, 0],
            p.field_bc_forms_mM[:, :, dim_idx, 1],
            _gather_rows(getattr(p, f"field_thomas_{tag}_cp"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_inv_d"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_z"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_v0"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_vn"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_inv_denom"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sub_neg"), buf_idx, xp=xp),
            v_vox,
            temperature_K,
            bp,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        fluxes_buf[dim_idx] = fluxes_buf[dim_idx] + dflx
        q_buf = q_buf + dq
        src_buf = src_buf + dsrc
        sink_buf = sink_buf + dsink
        work_buf = work_buf + dwork
        mag_buf = mag_buf + dmag
        ok_tot = ok_tot & ok

    grid_out = _place_rows(xp.zeros_like(grid), buf_idx, cur_buf, xp=xp)
    q_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, q_buf, xp=xp)
    src_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, src_buf, xp=xp)
    sink_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, sink_buf, xp=xp)
    work_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, work_buf, xp=xp)
    mag_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, mag_buf, xp=xp)
    for d in range(3):
        fluxes_all[d] = _place_rows(fluxes_all[d], buf_idx, fluxes_buf[d], xp=xp)

    if u_g > 0:
        cur_u = _gather_rows(grid, bp.unheld_idx, xp=xp)
        qu = xp.zeros((u_g,), dtype=xp.float64)
        srcu = xp.zeros((u_g,), dtype=xp.float64)
        sinku = xp.zeros((u_g,), dtype=xp.float64)
        worku = xp.zeros((u_g,), dtype=xp.float64)
        magu = xp.zeros((u_g,), dtype=xp.float64)
        dummy_ref = xp.ones((u_g,), dtype=xp.float64)
        dummy_inc = xp.zeros((u_g,), dtype=xp.float64)
        if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
            fluxes_u = [
                xp.zeros((u_g, nx + 1), dtype=xp.float64),
                xp.zeros((u_g, ny + 1), dtype=xp.float64),
                xp.zeros((u_g, nz + 1), dtype=xp.float64),
            ]
        else:
            fluxes_u = [
                xp.zeros((u_g, nz, ny, nx + 1), dtype=xp.float64),
                xp.zeros((u_g, nz, ny + 1, nx), dtype=xp.float64),
                xp.zeros((u_g, nz + 1, ny, nx), dtype=xp.float64),
            ]
        for grid_ax, dim_idx, tag in sweeps:
            cur_u, _, _, dq, dsrc, dsink, dwork, dmag, dflx, ok_u = _run_axis_sweep_phase2c(
                cur_u,
                dummy_ref,
                dummy_inc,
                dummy_ref,
                dummy_inc,
                1.0,
                1.0,
                grid_ax,
                p.field_substeps_xyz[dim_idx],
                _gather_rows(p.field_r_xyz[:, dim_idx], bp.unheld_idx, xp=xp),
                p.field_bc_kind[dim_idx, 0],
                p.field_bc_kind[dim_idx, 1],
                _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 0], bp.unheld_idx, xp=xp),
                _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 1], bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_cp"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_inv_d"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_z"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_v0"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_vn"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_inv_denom"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sub_neg"), bp.unheld_idx, xp=xp),
                None,
                None,
                None,
                None,
                None,
                None,
                v_vox,
                temperature_K,
                has_reservoirs=False,
                face_flux_readout=face_flux_readout,
                xp=xp,
            )
            fluxes_u[dim_idx] = fluxes_u[dim_idx] + dflx
            qu = qu + dq
            srcu = srcu + dsrc
            sinku = sinku + dsink
            worku = worku + dwork
            magu = magu + dmag
            ok_tot = ok_tot & ok_u
        grid_out = _place_rows(grid_out, bp.unheld_idx, cur_u, xp=xp)
        q_tot = _place_rows(q_tot, bp.unheld_idx, qu, xp=xp)
        src_tot = _place_rows(src_tot, bp.unheld_idx, srcu, xp=xp)
        sink_tot = _place_rows(sink_tot, bp.unheld_idx, sinku, xp=xp)
        work_tot = _place_rows(work_tot, bp.unheld_idx, worku, xp=xp)
        mag_tot = _place_rows(mag_tot, bp.unheld_idx, magu, xp=xp)
        for d in range(3):
            fluxes_all[d] = _place_rows(fluxes_all[d], bp.unheld_idx, fluxes_u[d], xp=xp)

    return grid_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, tuple(fluxes_all), ok_tot


# ------------------------------------------------------------------ FR-84 Phase 2d increment-form kernels


def _increment_pos_ok(n_base, d, *, xp):
    """Exact positivity and finiteness predicate for increment-form inventory N = n_base + d > 0."""
    n_tot = n_base + d
    return (
        xp.isfinite(n_base)
        & (n_base >= 0.0)
        & xp.isfinite(d)
        & (d > -n_base)
        & xp.isfinite(n_tot)
        & (n_tot > 0.0)
    )


def _log_conc_increment(n_base, d, volume, *, xp):
    """Cancellation- and warning-free ln((n_base + d) / volume) for valid n_base >= 0,
    n_base + d > 0, and volume > 0.

    Masks numerator and denominator of every inactive branch before subtraction, division, and
    logarithm evaluation so neither NumPy nor compiled JAX emits warnings, NaNs, or non-finite
    gradients. On the valid split branch (``n_base > 0`` and ``|d| <= 0.5 * n_base``), uses the
    centered form ``log1p(((n_base - volume) + d) / volume)`` whenever
    ``0.5 * volume <= n_base <= 2.0 * volume`` (Sterbenz-exact ``n_base - volume``) and
    ``|(n_base - volume) + d| <= 0.5 * volume``, so ultra-tiny perturbations around unit
    concentration retain exact sign and 53-bit precision across the full split domain.
    """
    valid_split = (n_base > 0.0) & (xp.abs(d) <= 0.5 * n_base)
    in_sterbenz = (
        valid_split
        & (volume > 0.0)
        & (0.5 * volume <= n_base)
        & (0.5 * n_base <= volume)
    )
    safe_nb_c = xp.where(in_sterbenz, n_base, 1.0)
    safe_v_c = xp.where(in_sterbenz, volume, 1.0)
    safe_d_c = xp.where(in_sterbenz, d, 0.0)
    diff_c = (safe_nb_c - safe_v_c) + safe_d_c
    near_one = in_sterbenz & (xp.abs(diff_c) <= 0.5 * safe_v_c)
    num_one = xp.where(near_one, diff_c, 0.0)
    den_one = xp.where(near_one, safe_v_c, 1.0)
    log_one = xp.log1p(num_one / den_one)

    use_split = valid_split & (~near_one)
    safe_nb_s = xp.where(use_split, n_base, 1.0)
    safe_v_s = xp.where(use_split, volume, 1.0)
    safe_d_s = xp.where(use_split, d, 0.0)
    log_split = _safe_log_ratio(safe_nb_s, safe_v_s, xp=xp) + xp.log1p(safe_d_s / safe_nb_s)

    n_tot = n_base + d
    use_gen = ~valid_split
    safe_n_g = xp.where(use_gen & (n_tot > 0.0), n_tot, 1.0)
    safe_v_g = xp.where(use_gen & (volume > 0.0), volume, 1.0)
    log_gen = _safe_log_ratio(safe_n_g, safe_v_g, xp=xp)
    return xp.where(near_one, log_one, xp.where(use_split, log_split, log_gen))


def _ideal_dF_increment_change_terms(n_base, d0, d1, volume, temperature_K, *, xp):
    """Exact cancellation-free decomposition of F(n_base + d1; V) - F(n_base + d0; V) using
    dd = d1 - d0 directly without bulk n_base subtraction:
        F(n1; V) - F(n0; V) = RT * [dd * ln(n0 / V) + n0 * phi(1 + dd / n0)],
    with exact unchanged 0.0 short-circuit and overflow-free extreme ratio tail fallback
    (< 2^-40 or > 2^40)."""
    pos = (
        _increment_pos_ok(n_base, d0, xp=xp)
        & _increment_pos_ok(n_base, d1, xp=xp)
        & xp.isfinite(volume)
        & (volume > 0.0)
        & xp.isfinite(temperature_K)
    )
    unchanged = pos & (d1 == d0)

    nb = xp.where(pos, n_base, 1.0)
    sd0 = xp.where(pos, d0, 0.0)
    sd1 = xp.where(pos, d1, 0.0)
    vol = xp.where(pos, volume, 1.0)
    dd = sd1 - sd0
    s0 = nb + sd0
    s1 = nb + sd1

    s0_tiny = xp.where(s0 < 1e-290, s0, 0.0)
    s1_tiny = xp.where(s1 < 1e-290, s1, 0.0)
    inv_ratio_below = 1.0 / ideal_mixing.RATIO_BELOW  # exact 2^40
    tiny = (s1 < s0 * ideal_mixing.RATIO_BELOW) | (
        (s0 < 1e-290) & (s1 < 1e-290) & (s1_tiny * inv_ratio_below < s0)
    )
    huge = (s0 < s1 * ideal_mixing.RATIO_BELOW) | (
        (s0 < 1e-290) & (s1 < 1e-290) & (s0_tiny * inv_ratio_below < s1)
    )
    extreme = tiny | huge

    log_c0 = _log_conc_increment(nb, sd0, vol, xp=xp)
    log_c1 = _log_conc_increment(nb, sd1, vol, xp=xp)

    safe_s0 = xp.where(extreme, 1.0, s0)
    safe_s1 = xp.where(extreme, 1.0, s1)
    safe_dd = xp.where(extreme, 0.0, dd)

    t1 = xp.where(extreme, s1 * (log_c1 - 1.0), dd * log_c0)
    t2 = xp.where(
        extreme,
        -s0 * (log_c0 - 1.0),
        safe_s0 * ideal_mixing.phi(safe_dd / safe_s0, safe_s1 / safe_s0, xp=xp),
    )
    scale = 1e-3 * R * temperature_K
    return pos, unchanged, scale, t1, t2


def ideal_dF_increment_change_pJ(n_base, d0, d1, volume, temperature_K, *, xp):
    """Exact change-scale ideal free-energy change F(n_base + d1; V) - F(n_base + d0; V) (pJ)
    eliminating O(n_base * eps) bulk cancellation across the full FP64 dynamic range."""
    pos, unchanged, scale, t1, t2 = _ideal_dF_increment_change_terms(
        n_base, d0, d1, volume, temperature_K, xp=xp
    )
    return xp.where(pos, xp.where(unchanged, 0.0, scale * (t1 + t2)), xp.nan)


def ideal_dF_increment_change_magnitude_pJ(n_base, d0, d1, volume, temperature_K, *, xp):
    """Absolute change-scale term magnitude of ideal_dF_increment_change_pJ for ledger bounds."""
    pos, unchanged, scale, t1, t2 = _ideal_dF_increment_change_terms(
        n_base, d0, d1, volume, temperature_K, xp=xp
    )
    return xp.where(pos, xp.where(unchanged, 0.0, scale * (xp.abs(t1) + xp.abs(t2))), xp.nan)


def _rate_heat_pair_delta(n_a, n_b, dn_ab, *, xp):
    """Cancellation-free, overflow-free, manifestly non-negative (n_a - n_b) * ln(n_a / n_b) >= 0
    where `dn_ab = n_a - n_b` is supplied directly from increments without bulk cancellation."""
    valid = (
        xp.isfinite(n_a)
        & xp.isfinite(n_b)
        & xp.isfinite(dn_ab)
        & (n_a > 0.0)
        & (n_b > 0.0)
    )
    sa = xp.where(valid, n_a, 1.0)
    sb = xp.where(valid, n_b, 1.0)
    abs_dn = xp.where(valid, xp.abs(dn_ab), 0.0)
    hi = xp.maximum(sa, sb)
    lo = xp.minimum(sa, sb)
    huge = (lo < hi * 1e-150) | (abs_dn > lo * 1e150)
    safe_lo = xp.where(huge, 1.0, lo)
    safe_abs = xp.where(huge, 0.0, abs_dn)
    log_ratio = xp.where(huge, xp.log(hi) - xp.log(lo), xp.log1p(safe_abs / safe_lo))
    return xp.where(valid, abs_dn * log_ratio, 0.0)


def secretion_jensen_f_e(e, u, eta, *, xp):
    """Exact non-negative finite-amplitude secretion Jensen function:
        f_sec(u, eta) = phi(u) - (1 + eta) * phi((u + eta) / (1 + eta)) >= 0
    accepting cancellation-free `e = u - 1` directly alongside `u > 0` and `eta >= 0`."""
    valid = xp.isfinite(e) & xp.isfinite(u) & xp.isfinite(eta) & (u > 0.0) & (eta > 0.0)
    safe_eta = xp.where(valid, eta, 0.0)
    safe_u = xp.where(valid, u, 1.0)
    safe_e = xp.where(valid, e, 0.0)

    small_e = xp.abs(safe_e) < ideal_mixing.SERIES_BELOW
    inv = 1.0 / (1.0 + safe_eta)
    inv2 = inv * inv
    t_inv = safe_eta * inv  # exact 1 - inv, cancellation-free for tiny eta
    i2 = t_inv
    i3 = 0.5 * t_inv * (1.0 + inv)
    i4 = t_inv * (1.0 + inv + inv2) / 3.0
    i5 = 0.25 * t_inv * (1.0 + inv) * (1.0 + inv2)
    series_e = safe_e * safe_e * (
        0.5 * i2 - safe_e * (i3 / 3.0 - safe_e * (0.25 * i4 - 0.2 * safe_e * i5))
    )

    small_eta = (~small_e) & (safe_eta < 1e-3 * xp.minimum(1.0, safe_u))
    quad = xp.zeros_like(safe_u)
    for pt, wt in zip(_GL3_PTS, _GL3_WTS, strict=True):
        t = pt * safe_eta
        r = (safe_u + t) / (1.0 + t)
        dr = safe_e / (1.0 + t)
        tiny_r = r < ideal_mixing.RATIO_BELOW
        safe_dr = xp.where(tiny_r | (~small_eta), 0.0, dr)
        safe_r = xp.where(tiny_r & small_eta, xp.where(r > 0.0, r, 1.0), 1.0)
        psi = xp.where(tiny_r, r - 1.0 - xp.log(safe_r), dr - xp.log1p(safe_dr))
        quad = quad + wt * psi
    quad = quad * safe_eta

    e_shifted = safe_e / (1.0 + safe_eta)
    r_shifted = (safe_u + safe_eta) / (1.0 + safe_eta)
    direct = ideal_mixing.phi(safe_e, safe_u, xp=xp) - (1.0 + safe_eta) * ideal_mixing.phi(
        e_shifted, r_shifted, xp=xp
    )
    val = xp.where(small_e, series_e, xp.where(small_eta, quad, direct))
    return xp.where(valid, val, 0.0)


def _diffusion_1d_cn_substep_increment(
    d_arr,
    n_base,
    n_res_ref_low,
    dn_res_low,
    dn_res_base_low,
    n_res_ref_high,
    dn_res_high,
    dn_res_base_high,
    v_res_low,
    v_res_high,
    r_int,
    bc_low,
    bc_high,
    c_low,
    c_high,
    dn_bc_low,
    dn_bc_high,
    cp,
    inv_d,
    sm_z,
    sm_v0,
    sm_vn,
    sm_inv_denom,
    sub_neg,
    res_z_low,
    res_z_high,
    inv_s00,
    inv_s01,
    inv_s10,
    inv_s11,
    voxel_volume_pL,
    temperature_K,
    *,
    has_reservoirs: bool,
    face_flux_readout: str,
    xp,
):
    """One exact increment-form 1D Crank-Nicolson substep BE(sigma) o EE(sigma) along axis -1
    of `d_arr [S_g, B1, B2, n]` (voxel increments delta = N - n_base).

    Because n_base [S_g] is spatially uniform per species, its discrete Laplacian vanishes
    identically: constant bulk backgrounds (e.g. 55,000 mM Water) experience exact 0.0 drift
    and 0.0 pJ dissipation at any diffusivity or voxel volume.
    """
    n = d_arr.shape[-1]
    rt = 1e-3 * R * temperature_K
    v_vox = voxel_volume_pL
    nb = n_base[:, None, None, None]  # [S_g, 1, 1, 1]
    r = r_int[:, None, None, None]
    d_bc_l = dn_bc_low[:, None, None, None]
    d_bc_h = dn_bc_high[:, None, None, None]
    n_bc_l = (c_low * v_vox)[:, None, None, None]
    n_bc_h = (c_high * v_vox)[:, None, None, None]

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET

    n0_pos_mask = _increment_pos_ok(nb, d_arr, xp=xp)
    in_vox_ok = xp.all(n0_pos_mask)
    n0_raw = nb + d_arr
    safe_n0 = xp.where(n0_pos_mask, n0_raw, 1.0)
    dir_l_ok = has_dir_low & xp.isfinite(n_bc_l) & (n_bc_l > 0.0)
    dir_h_ok = has_dir_high & xp.isfinite(n_bc_h) & (n_bc_h > 0.0)
    safe_n_bc_l = xp.where(dir_l_ok, n_bc_l, 1.0)
    safe_n_bc_h = xp.where(dir_h_ok, n_bc_h, 1.0)

    if has_reservoirs:
        has_res_low = bc_low == BC_FINITE_RESERVOIR
        has_res_high = bc_high == BC_FINITE_RESERVOIR
        has_ext_low = has_dir_low | has_res_low
        has_ext_high = has_dir_high | has_res_high
        n_res_l0 = n_res_ref_low + dn_res_low
        n_res_h0 = n_res_ref_high + dn_res_high
        res_in_ok = xp.where(
            has_res_low,
            xp.all(
                xp.isfinite(n_res_ref_low)
                & (n_res_ref_low > 0.0)
                & xp.isfinite(dn_res_low)
                & xp.isfinite(dn_res_base_low)
                & xp.isfinite(n_res_l0)
                & (n_res_l0 > 0.0)
            )
            & xp.isfinite(v_res_low)
            & (v_res_low > 0.0),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(
                xp.isfinite(n_res_ref_high)
                & (n_res_ref_high > 0.0)
                & xp.isfinite(dn_res_high)
                & xp.isfinite(dn_res_base_high)
                & xp.isfinite(n_res_h0)
                & (n_res_h0 > 0.0)
            )
            & xp.isfinite(v_res_high)
            & (v_res_high > 0.0),
            True,
        )
        safe_v_res_l = xp.where(
            has_res_low & xp.isfinite(v_res_low) & (v_res_low > 0.0), v_res_low, 1.0
        )
        safe_v_res_h = xp.where(
            has_res_high & xp.isfinite(v_res_high) & (v_res_high > 0.0), v_res_high, 1.0
        )
        safe_n_res_l0 = xp.where(
            has_res_low & xp.isfinite(n_res_l0) & (n_res_l0 > 0.0), n_res_l0, 1.0
        )
        safe_n_res_h0 = xp.where(
            has_res_high & xp.isfinite(n_res_h0) & (n_res_h0 > 0.0), n_res_h0, 1.0
        )
        u_res_l0_d = dn_res_base_low + (v_vox / safe_v_res_l) * dn_res_low
        u_res_h0_d = dn_res_base_high + (v_vox / safe_v_res_h) * dn_res_high
        n_res_eq_l0 = v_vox * (safe_n_res_l0 / safe_v_res_l)
        n_res_eq_h0 = v_vox * (safe_n_res_h0 / safe_v_res_h)
        u_ext_l0_d = xp.where(has_res_low, u_res_l0_d[:, None, None, None], d_bc_l)
        u_ext_h0_d = xp.where(has_res_high, u_res_h0_d[:, None, None, None], d_bc_h)
        n_ext_l0 = xp.where(has_res_low, n_res_eq_l0[:, None, None, None], safe_n_bc_l)
        n_ext_h0 = xp.where(has_res_high, n_res_eq_h0[:, None, None, None], safe_n_bc_h)
        res_l0_ok = (
            has_res_low
            & xp.isfinite(n_res_l0)
            & (n_res_l0 > 0.0)
            & xp.isfinite(v_res_low)
            & (v_res_low > 0.0)
        )
        res_h0_ok = (
            has_res_high
            & xp.isfinite(n_res_h0)
            & (n_res_h0 > 0.0)
            & xp.isfinite(v_res_high)
            & (v_res_high > 0.0)
        )
        ext_l0_ok = xp.where(has_res_low, res_l0_ok[:, None, None, None], dir_l_ok)
        ext_h0_ok = xp.where(has_res_high, res_h0_ok[:, None, None, None], dir_h_ok)
    else:
        has_res_low = False
        has_res_high = False
        has_ext_low = has_dir_low
        has_ext_high = has_dir_high
        res_in_ok = xp.asarray(True)
        u_ext_l0_d = d_bc_l
        u_ext_h0_d = d_bc_h
        n_ext_l0 = safe_n_bc_l
        n_ext_h0 = safe_n_bc_h
        ext_l0_ok = dir_l_ok
        ext_h0_ok = dir_h_ok

    r_bc_l = xp.where(has_ext_low, 2.0 * r, 0.0)
    r_bc_h = xp.where(has_ext_high, 2.0 * r, 0.0)

    # -------------------- 1. Explicit half-sweep EE(sigma) on delta --------------------
    m_low_ee = xp.where(has_ext_low, r_bc_l * (u_ext_l0_d - d_arr[..., :1]), 0.0)
    m_high_ee = xp.where(has_ext_high, r_bc_h * (u_ext_h0_d - d_arr[..., -1:]), 0.0)

    if n == 1:
        delta_ee = m_low_ee + m_high_ee
        d_star = d_arr + delta_ee
        star_pos_mask = _increment_pos_ok(nb, d_star, xp=xp)
        safe_n_star = xp.where(star_pos_mask, nb + d_star, 1.0)
        w_self = 1.0 - r_bc_l - r_bc_h
        ee_self_ok = n0_pos_mask & star_pos_mask
        ee_low_ok = ext_l0_ok & star_pos_mask
        ee_high_ok = ext_h0_ok & star_pos_mask
        q_ee_vox = (
            xp.maximum(0.0, w_self)
            * _n_dst_phi_delta(
                xp.where(ee_self_ok, safe_n0, 1.0),
                xp.where(ee_self_ok, safe_n_star, 1.0),
                xp.where(ee_self_ok, -delta_ee, 0.0),
                xp=xp,
            )
            + xp.where(
                has_ext_low,
                r_bc_l
                * _n_dst_phi_delta(
                    xp.where(ee_low_ok, n_ext_l0, 1.0),
                    xp.where(ee_low_ok, safe_n_star, 1.0),
                    xp.where(ee_low_ok, u_ext_l0_d - d_star, 0.0),
                    xp=xp,
                ),
                0.0,
            )
            + xp.where(
                has_ext_high,
                r_bc_h
                * _n_dst_phi_delta(
                    xp.where(ee_high_ok, n_ext_h0, 1.0),
                    xp.where(ee_high_ok, safe_n_star, 1.0),
                    xp.where(ee_high_ok, u_ext_h0_d - d_star, 0.0),
                    xp=xp,
                ),
                0.0,
            )
        )
        m_int_ee = None
        m_wrap_ee = xp.zeros_like(m_low_ee)
    else:
        m_int_ee = r * (d_arr[..., :-1] - d_arr[..., 1:])
        m_wrap_ee = xp.where(is_periodic, r * (d_arr[..., -1:] - d_arr[..., :1]), 0.0)
        delta_ee = _divergence_1d(m_int_ee, m_wrap_ee, m_low_ee, m_high_ee, n, xp=xp)
        d_star = d_arr + delta_ee
        star_pos_mask = _increment_pos_ok(nb, d_star, xp=xp)
        safe_n_star = xp.where(star_pos_mask, nb + d_star, 1.0)

        d_left_0 = xp.where(
            is_periodic, d_arr[..., -1:], xp.where(has_ext_low, u_ext_l0_d, d_arr[..., :1])
        )
        d_left = xp.concatenate((d_left_0, d_arr[..., :-1]), axis=-1)
        d_right_n = xp.where(
            is_periodic, d_arr[..., :1], xp.where(has_ext_high, u_ext_h0_d, d_arr[..., -1:])
        )
        d_right = xp.concatenate((d_arr[..., 1:], d_right_n), axis=-1)

        n_left_0 = xp.where(
            is_periodic, safe_n0[..., -1:], xp.where(has_ext_low, n_ext_l0, safe_n0[..., :1])
        )
        n_left = xp.concatenate((n_left_0, safe_n0[..., :-1]), axis=-1)
        n_right_n = xp.where(
            is_periodic, safe_n0[..., :1], xp.where(has_ext_high, n_ext_h0, safe_n0[..., -1:])
        )
        n_right = xp.concatenate((safe_n0[..., 1:], n_right_n), axis=-1)

        n_left_0_ok = xp.where(
            is_periodic, n0_pos_mask[..., -1:], xp.where(has_ext_low, ext_l0_ok, n0_pos_mask[..., :1])
        )
        n_left_ok = xp.concatenate((n_left_0_ok, n0_pos_mask[..., :-1]), axis=-1)
        n_right_n_ok = xp.where(
            is_periodic, n0_pos_mask[..., :1], xp.where(has_ext_high, ext_h0_ok, n0_pos_mask[..., -1:])
        )
        n_right_ok = xp.concatenate((n0_pos_mask[..., 1:], n_right_n_ok), axis=-1)

        idx_line = xp.arange(n)[None, None, None, :]
        w_left = xp.where(idx_line == 0, xp.where(is_periodic, r, r_bc_l), r)
        w_right = xp.where(idx_line == (n - 1), xp.where(is_periodic, r, r_bc_h), r)
        w_self = 1.0 - w_left - w_right
        ee_self_ok = n0_pos_mask & star_pos_mask
        ee_left_ok = n_left_ok & star_pos_mask
        ee_right_ok = n_right_ok & star_pos_mask
        q_ee_vox = (
            xp.maximum(0.0, w_self)
            * _n_dst_phi_delta(
                xp.where(ee_self_ok, safe_n0, 1.0),
                xp.where(ee_self_ok, safe_n_star, 1.0),
                xp.where(ee_self_ok, -delta_ee, 0.0),
                xp=xp,
            )
            + w_left
            * _n_dst_phi_delta(
                xp.where(ee_left_ok, n_left, 1.0),
                xp.where(ee_left_ok, safe_n_star, 1.0),
                xp.where(ee_left_ok, d_left - d_star, 0.0),
                xp=xp,
            )
            + w_right
            * _n_dst_phi_delta(
                xp.where(ee_right_ok, n_right, 1.0),
                xp.where(ee_right_ok, safe_n_star, 1.0),
                xp.where(ee_right_ok, d_right - d_star, 0.0),
                xp=xp,
            )
        )

    w_self_ok = xp.all(xp.isfinite(w_self) & (w_self >= 0.0))
    ee_bc_l_ok = dir_l_ok & n0_pos_mask[..., :1]
    ee_bc_h_ok = dir_h_ok & n0_pos_mask[..., -1:]
    q_ee_bc = xp.where(
        has_dir_low,
        r_bc_l
        * _n_dst_phi_delta(
            xp.where(ee_bc_l_ok, safe_n0[..., :1], 1.0),
            xp.where(ee_bc_l_ok, safe_n_bc_l, 1.0),
            xp.where(ee_bc_l_ok, d_arr[..., :1] - d_bc_l, 0.0),
            xp=xp,
        ),
        0.0,
    ) + xp.where(
        has_dir_high,
        r_bc_h
        * _n_dst_phi_delta(
            xp.where(ee_bc_h_ok, safe_n0[..., -1:], 1.0),
            xp.where(ee_bc_h_ok, safe_n_bc_h, 1.0),
            xp.where(ee_bc_h_ok, d_arr[..., -1:] - d_bc_h, 0.0),
            xp=xp,
        ),
        0.0,
    )
    q_ee_s = rt * (xp.sum(q_ee_vox, axis=(1, 2, 3)) + xp.sum(q_ee_bc, axis=(1, 2, 3)))

    if has_reservoirs:
        m_face = float(d_arr.shape[1] * d_arr.shape[2])
        r_res_l = xp.where(has_res_low, (m_face * v_vox / safe_v_res_l) * (2.0 * r_int), 0.0)
        r_res_h = xp.where(has_res_high, (m_face * v_vox / safe_v_res_h) * (2.0 * r_int), 0.0)
        cfl_res_ok = xp.all(
            xp.where(has_res_low, xp.isfinite(r_res_l) & (r_res_l >= 0.0) & (r_res_l <= 1.0), True)
        ) & xp.all(
            xp.where(has_res_high, xp.isfinite(r_res_h) & (r_res_h >= 0.0) & (r_res_h <= 1.0), True)
        )
        dm_l_ee = xp.sum(m_low_ee, axis=(1, 2, 3))
        dm_h_ee = xp.sum(m_high_ee, axis=(1, 2, 3))
        dn_res_l_star = xp.where(has_res_low, dn_res_low - dm_l_ee, dn_res_low)
        dn_res_h_star = xp.where(has_res_high, dn_res_high - dm_h_ee, dn_res_high)
        n_res_l_star = n_res_ref_low + dn_res_l_star
        n_res_h_star = n_res_ref_high + dn_res_h_star
        res_star_ok = xp.where(
            has_res_low,
            xp.all(xp.isfinite(dn_res_l_star) & xp.isfinite(n_res_l_star) & (n_res_l_star > 0.0)),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(xp.isfinite(dn_res_h_star) & xp.isfinite(n_res_h_star) & (n_res_h_star > 0.0)),
            True,
        )
        safe_n_res_l_star = xp.where(
            has_res_low & xp.isfinite(n_res_l_star) & (n_res_l_star > 0.0), n_res_l_star, 1.0
        )
        safe_n_res_h_star = xp.where(
            has_res_high & xp.isfinite(n_res_h_star) & (n_res_h_star > 0.0), n_res_h_star, 1.0
        )
        u_res_l_star_d = dn_res_base_low + (v_vox / safe_v_res_l) * dn_res_l_star
        u_res_h_star_d = dn_res_base_high + (v_vox / safe_v_res_h) * dn_res_h_star
        n_res_eq_l_star = (v_vox * (safe_n_res_l_star / safe_v_res_l))[:, None, None, None]
        n_res_eq_h_star = (v_vox * (safe_n_res_h_star / safe_v_res_h))[:, None, None, None]
        w_res_self_l = xp.maximum(0.0, 1.0 - r_res_l)
        w_res_self_h = xp.maximum(0.0, 1.0 - r_res_h)
        q_ee_res_l = xp.where(
            has_res_low,
            rt
            * (
                w_res_self_l
                * _n_dst_phi_delta(
                    safe_n_res_l0, safe_n_res_l_star, xp.where(has_res_low, dm_l_ee, 0.0), xp=xp
                )
                + 2.0
                * r_int
                * xp.sum(
                    _n_dst_phi_delta(
                        safe_n0[..., :1],
                        n_res_eq_l_star,
                        xp.where(has_res_low, d_arr[..., :1] - u_res_l_star_d[:, None, None, None], 0.0),
                        xp=xp,
                    ),
                    axis=(1, 2, 3),
                )
            ),
            0.0,
        )
        q_ee_res_h = xp.where(
            has_res_high,
            rt
            * (
                w_res_self_h
                * _n_dst_phi_delta(
                    safe_n_res_h0, safe_n_res_h_star, xp.where(has_res_high, dm_h_ee, 0.0), xp=xp
                )
                + 2.0
                * r_int
                * xp.sum(
                    _n_dst_phi_delta(
                        safe_n0[..., -1:],
                        n_res_eq_h_star,
                        xp.where(has_res_high, d_arr[..., -1:] - u_res_h_star_d[:, None, None, None], 0.0),
                        xp=xp,
                    ),
                    axis=(1, 2, 3),
                )
            ),
            0.0,
        )
        q_ee_s = q_ee_s + q_ee_res_l + q_ee_res_h
    else:
        cfl_res_ok = xp.asarray(True)
        res_star_ok = xp.asarray(True)

    # -------------------- 2. Implicit half-sweep BE(sigma) on delta --------------------
    rhs_low = xp.where(has_dir_low, r_bc_l * d_bc_l, 0.0)
    rhs_high = xp.where(has_dir_high, r_bc_h * d_bc_h, 0.0)
    if n == 1:
        rhs = d_star + rhs_low + rhs_high
    else:
        idx_line = xp.arange(n)[None, None, None, :]
        rhs = (
            d_star
            + xp.where(idx_line == 0, rhs_low, 0.0)
            + xp.where(idx_line == (n - 1), rhs_high, 0.0)
        )

    y = thomas_solve_last_axis(rhs, cp, inv_d, sub_neg, xp=xp)
    if n >= 3:
        v_dot_y = sm_v0[:, None, None] * y[..., 0] + sm_vn[:, None, None] * y[..., -1]
        corr = (v_dot_y * sm_inv_denom[:, None, None])[..., None] * sm_z[:, None, None, :]
        y_base = xp.where(is_periodic, y - corr, y)
    else:
        y_base = y

    if has_reservoirs:
        beta_l = safe_v_res_l / v_vox
        beta_h = safe_v_res_h / v_vox
        b_l = xp.where(
            has_res_low,
            beta_l * dn_res_base_low + dn_res_l_star + 2.0 * r_int * xp.sum(y_base[..., 0], axis=(1, 2)),
            0.0,
        )
        b_h = xp.where(
            has_res_high,
            beta_h * dn_res_base_high
            + dn_res_h_star
            + 2.0 * r_int * xp.sum(y_base[..., -1], axis=(1, 2)),
            0.0,
        )
        u_l_d = inv_s00 * b_l + inv_s01 * b_h  # [S_g], == v_vox * c_res_l1 - n_base
        u_h_d = inv_s10 * b_l + inv_s11 * b_h  # [S_g], == v_vox * c_res_h1 - n_base
        d1 = (
            y_base
            + xp.where(has_res_low, u_l_d[:, None, None, None] * res_z_low[:, None, None, :], 0.0)
            + xp.where(has_res_high, u_h_d[:, None, None, None] * res_z_high[:, None, None, :], 0.0)
        )
        u_ext_l1_d = xp.where(has_res_low, u_l_d[:, None, None, None], d_bc_l)
        u_ext_h1_d = xp.where(has_res_high, u_h_d[:, None, None, None], d_bc_h)
    else:
        d1 = y_base
        u_ext_l1_d = d_bc_l
        u_ext_h1_d = d_bc_h

    # D266 single-expression flux reconstruction from d1 (and u_ext_*1_d)
    d1_pos_mask = _increment_pos_ok(nb, d1, xp=xp)
    safe_n1 = xp.where(d1_pos_mask, nb + d1, 1.0)
    m_low_be = xp.where(has_ext_low, r_bc_l * (u_ext_l1_d - d1[..., :1]), 0.0)
    m_high_be = xp.where(has_ext_high, r_bc_h * (u_ext_h1_d - d1[..., -1:]), 0.0)
    if n == 1:
        d_new = d_star + m_low_be + m_high_be
        q_rate_int = xp.zeros((d_arr.shape[0],), dtype=xp.float64)
        m_int_be = None
        m_wrap_be = xp.zeros_like(m_low_be)
    else:
        m_int_be = r * (d1[..., :-1] - d1[..., 1:])
        m_wrap_be = xp.where(is_periodic, r * (d1[..., -1:] - d1[..., :1]), 0.0)
        d_new = d_star + _divergence_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        rate_int_ok = d1_pos_mask[..., :-1] & d1_pos_mask[..., 1:]
        rate_wrap_ok = is_periodic & d1_pos_mask[..., -1:] & d1_pos_mask[..., :1]
        q_rate_int = rt * (
            r_int
            * xp.sum(
                _rate_heat_pair_delta(
                    xp.where(rate_int_ok, safe_n1[..., :-1], 1.0),
                    xp.where(rate_int_ok, safe_n1[..., 1:], 1.0),
                    xp.where(rate_int_ok, d1[..., :-1] - d1[..., 1:], 0.0),
                    xp=xp,
                ),
                axis=(1, 2, 3),
            )
            + xp.where(
                is_periodic,
                r_int
                * xp.sum(
                    _rate_heat_pair_delta(
                        xp.where(rate_wrap_ok, safe_n1[..., -1:], 1.0),
                        xp.where(rate_wrap_ok, safe_n1[..., :1], 1.0),
                        xp.where(rate_wrap_ok, d1[..., -1:] - d1[..., :1], 0.0),
                        xp=xp,
                    ),
                    axis=(1, 2, 3),
                ),
                0.0,
            )
        )

    if has_reservoirs:
        dm_l_be = xp.sum(m_low_be, axis=(1, 2, 3))
        dm_h_be = xp.sum(m_high_be, axis=(1, 2, 3))
        dn_res_l_new = xp.where(has_res_low, dn_res_l_star - dm_l_be, dn_res_low)
        dn_res_h_new = xp.where(has_res_high, dn_res_h_star - dm_h_be, dn_res_high)
        n_res_l_new = n_res_ref_low + dn_res_l_new
        n_res_h_new = n_res_ref_high + dn_res_h_new
        n_res_l1 = beta_l * (n_base + u_l_d)
        n_res_h1 = beta_h * (n_base + u_h_d)
        safe_n_res_l_new = xp.where(
            has_res_low & xp.isfinite(n_res_l_new) & (n_res_l_new > 0.0), n_res_l_new, 1.0
        )
        safe_n_res_h_new = xp.where(
            has_res_high & xp.isfinite(n_res_h_new) & (n_res_h_new > 0.0), n_res_h_new, 1.0
        )
        n_ext_l1 = xp.where(
            has_res_low, (v_vox * (safe_n_res_l_new / safe_v_res_l))[:, None, None, None], safe_n_bc_l
        )
        n_ext_h1 = xp.where(
            has_res_high, (v_vox * (safe_n_res_h_new / safe_v_res_h))[:, None, None, None], safe_n_bc_h
        )
        q_breg_res = rt * (
            xp.where(
                has_res_low,
                _n_dst_phi_delta(
                    safe_n_res_l_star, safe_n_res_l_new, xp.where(has_res_low, dm_l_be, 0.0), xp=xp
                ),
                0.0,
            )
            + xp.where(
                has_res_high,
                _n_dst_phi_delta(
                    safe_n_res_h_star, safe_n_res_h_new, xp.where(has_res_high, dm_h_be, 0.0), xp=xp
                ),
                0.0,
            )
        )
        schur_dn_l = beta_l * (u_l_d - dn_res_base_low)
        schur_dn_h = beta_h * (u_h_d - dn_res_base_high)
        scale_res_l = xp.maximum(
            xp.maximum(
                xp.maximum(xp.abs(beta_l * u_l_d), xp.abs(beta_l * dn_res_base_low)),
                xp.maximum(xp.abs(dn_res_l_star), xp.abs(dm_l_be)),
            ),
            1e-300,
        )
        scale_res_h = xp.maximum(
            xp.maximum(
                xp.maximum(xp.abs(beta_h * u_h_d), xp.abs(beta_h * dn_res_base_high)),
                xp.maximum(xp.abs(dn_res_h_star), xp.abs(dm_h_be)),
            ),
            1e-300,
        )
        recon_res_ok = xp.where(
            has_res_low,
            xp.all(
                xp.abs((dn_res_l_star - dm_l_be) - schur_dn_l)
                <= THOMAS_RECON_ULPS * np.finfo(float).eps * scale_res_l
            ),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(
                xp.abs((dn_res_h_star - dm_h_be) - schur_dn_h)
                <= THOMAS_RECON_ULPS * np.finfo(float).eps * scale_res_h
            ),
            True,
        )
        res_pos_ok = xp.where(
            has_res_low,
            xp.all(
                xp.isfinite(dn_res_l_new)
                & xp.isfinite(u_l_d)
                & xp.isfinite(n_res_l1)
                & (n_res_l1 > 0.0)
                & xp.isfinite(n_res_l_new)
                & (n_res_l_new > 0.0)
            ),
            True,
        ) & xp.where(
            has_res_high,
            xp.all(
                xp.isfinite(dn_res_h_new)
                & xp.isfinite(u_h_d)
                & xp.isfinite(n_res_h1)
                & (n_res_h1 > 0.0)
                & xp.isfinite(n_res_h_new)
                & (n_res_h_new > 0.0)
            ),
            True,
        )
        res_l1_ok = (
            has_res_low
            & xp.isfinite(n_res_l_new)
            & (n_res_l_new > 0.0)
            & xp.isfinite(v_res_low)
            & (v_res_low > 0.0)
        )
        res_h1_ok = (
            has_res_high
            & xp.isfinite(n_res_h_new)
            & (n_res_h_new > 0.0)
            & xp.isfinite(v_res_high)
            & (v_res_high > 0.0)
        )
        ext_l1_ok = xp.where(has_res_low, res_l1_ok[:, None, None, None], dir_l_ok)
        ext_h1_ok = xp.where(has_res_high, res_h1_ok[:, None, None, None], dir_h_ok)
    else:
        dn_res_l_new = dn_res_low
        dn_res_h_new = dn_res_high
        n_ext_l1 = safe_n_bc_l
        n_ext_h1 = safe_n_bc_h
        ext_l1_ok = dir_l_ok
        ext_h1_ok = dir_h_ok
        q_breg_res = 0.0
        recon_res_ok = xp.asarray(True)
        res_pos_ok = xp.asarray(True)

    rate_bc_l_ok = ext_l1_ok & d1_pos_mask[..., :1]
    rate_bc_h_ok = ext_h1_ok & d1_pos_mask[..., -1:]
    breg_ok = star_pos_mask & d1_pos_mask
    q_rate_bc = rt * (
        xp.where(
            has_ext_low,
            2.0
            * r_int
            * xp.sum(
                _rate_heat_pair_delta(
                    xp.where(rate_bc_l_ok, n_ext_l1, 1.0),
                    xp.where(rate_bc_l_ok, safe_n1[..., :1], 1.0),
                    xp.where(rate_bc_l_ok, u_ext_l1_d - d1[..., :1], 0.0),
                    xp=xp,
                ),
                axis=(1, 2, 3),
            ),
            0.0,
        )
        + xp.where(
            has_ext_high,
            2.0
            * r_int
            * xp.sum(
                _rate_heat_pair_delta(
                    xp.where(rate_bc_h_ok, n_ext_h1, 1.0),
                    xp.where(rate_bc_h_ok, safe_n1[..., -1:], 1.0),
                    xp.where(rate_bc_h_ok, u_ext_h1_d - d1[..., -1:], 0.0),
                    xp=xp,
                ),
                axis=(1, 2, 3),
            ),
            0.0,
        )
    )
    q_breg = (
        rt
        * xp.sum(
            _n_dst_phi_delta(
                xp.where(breg_ok, safe_n_star, 1.0),
                xp.where(breg_ok, safe_n1, 1.0),
                xp.where(breg_ok, d_star - d1, 0.0),
                xp=xp,
            ),
            axis=(1, 2, 3),
        )
        + q_breg_res
    )
    q_tot_s = q_ee_s + q_rate_int + q_rate_bc + q_breg

    # Boundary source, sink, and work strictly on Dirichlet faces (W_bc == 0 on finite_reservoir faces)
    m_low_dir = xp.where(has_dir_low, m_low_ee + m_low_be, 0.0)
    m_high_dir = xp.where(has_dir_high, m_high_ee + m_high_be, 0.0)
    bc_src_s = xp.sum(xp.maximum(m_low_dir, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(m_high_dir, 0.0), axis=(1, 2, 3)
    )
    bc_sink_s = xp.sum(xp.maximum(-m_low_dir, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(-m_high_dir, 0.0), axis=(1, 2, 3)
    )
    safe_cl = xp.where(has_dir_low & (c_low > 0.0), c_low, 1.0)
    safe_ch = xp.where(has_dir_high & (c_high > 0.0), c_high, 1.0)
    w_low_s = xp.where(has_dir_low, rt * xp.log(safe_cl) * xp.sum(m_low_dir, axis=(1, 2, 3)), 0.0)
    w_high_s = xp.where(has_dir_high, rt * xp.log(safe_ch) * xp.sum(m_high_dir, axis=(1, 2, 3)), 0.0)
    bc_work_s = w_low_s + w_high_s

    mag_diff_s = (
        xp.abs(q_ee_s)
        + xp.abs(q_rate_int)
        + xp.abs(q_rate_bc)
        + xp.abs(q_breg)
        + xp.abs(w_low_s)
        + xp.abs(w_high_s)
    )

    if face_flux_readout == FACE_FLUX_NONE:
        face_flux = None
    else:
        f_ee = _assemble_face_flux_1d(m_int_ee, m_wrap_ee, m_low_ee, m_high_ee, n, xp=xp)
        f_be = _assemble_face_flux_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        f_sub = f_ee + f_be
        if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
            face_flux = xp.sum(f_sub, axis=(1, 2))
        else:
            face_flux = f_sub

    # Tightened per-species Thomas reconstruction check at the increment scale
    recon_err_s = xp.max(xp.abs(d_new - d1), axis=(1, 2, 3))
    scale_s = xp.maximum(
        xp.maximum(
            xp.max(xp.abs(d1), axis=(1, 2, 3)),
            xp.maximum(xp.max(xp.abs(d_star), axis=(1, 2, 3)), xp.max(xp.abs(rhs), axis=(1, 2, 3))),
        ),
        1e-300,
    )
    recon_ok = xp.all(recon_err_s <= THOMAS_RECON_ULPS * np.finfo(float).eps * scale_s)
    pos_ok = (
        in_vox_ok
        & xp.all(star_pos_mask)
        & xp.all(d1_pos_mask)
        & xp.all(_increment_pos_ok(nb, d_new, xp=xp))
    )
    heat_ok = xp.all(xp.isfinite(q_tot_s) & (q_tot_s >= -HEAT_FLOOR_PJ)) & xp.all(
        xp.isfinite(bc_work_s) & xp.isfinite(bc_src_s) & xp.isfinite(bc_sink_s)
    )
    ok = (
        res_in_ok
        & w_self_ok
        & cfl_res_ok
        & res_star_ok
        & pos_ok
        & res_pos_ok
        & recon_ok
        & recon_res_ok
        & heat_ok
    )
    return (
        d_new,
        dn_res_l_new,
        dn_res_h_new,
        q_tot_s,
        bc_src_s,
        bc_sink_s,
        bc_work_s,
        mag_diff_s,
        face_flux,
        ok,
    )


def _run_axis_sweep_increment(
    d_grid,
    n_base,
    n_res_ref_low,
    dn_res_low,
    dn_res_base_low,
    n_res_ref_high,
    dn_res_high,
    dn_res_base_high,
    v_res_low,
    v_res_high,
    axis: int,
    substeps,
    r_int,
    bc_low,
    bc_high,
    c_low,
    c_high,
    dn_bc_low,
    dn_bc_high,
    cp,
    inv_d,
    sm_z,
    sm_v0,
    sm_vn,
    sm_inv_denom,
    sub_neg,
    res_z_low,
    res_z_high,
    inv_s00,
    inv_s01,
    inv_s10,
    inv_s11,
    voxel_volume_pL,
    temperature_K,
    *,
    has_reservoirs: bool,
    face_flux_readout: str,
    xp,
):
    """Run `substeps` consecutive increment-form 1D ADI-CN sweeps along `axis` (1=z, 2=y, 3=x)."""
    s_g = d_grid.shape[0]
    arr = d_grid if axis == 3 else xp.moveaxis(d_grid, axis, -1)
    n = arr.shape[-1]
    z_s = xp.zeros((s_g,), dtype=xp.float64)
    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        flux_init = xp.zeros((s_g, n + 1), dtype=xp.float64)
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        flux_init = xp.zeros((s_g, arr.shape[1], arr.shape[2], n + 1), dtype=xp.float64)
    else:
        flux_init = xp.zeros((0,), dtype=xp.float64)

    def one(carry):
        cur, drl, drh, q, src, sink, work, mag, flx, ok = carry
        nxt, drl_n, drh_n, dq, dsrc, dsink, dwork, dmag, dflx, step_ok = (
            _diffusion_1d_cn_substep_increment(
                cur,
                n_base,
                n_res_ref_low,
                drl,
                dn_res_base_low,
                n_res_ref_high,
                drh,
                dn_res_base_high,
                v_res_low,
                v_res_high,
                r_int,
                bc_low,
                bc_high,
                c_low,
                c_high,
                dn_bc_low,
                dn_bc_high,
                cp,
                inv_d,
                sm_z,
                sm_v0,
                sm_vn,
                sm_inv_denom,
                sub_neg,
                res_z_low,
                res_z_high,
                inv_s00,
                inv_s01,
                inv_s10,
                inv_s11,
                voxel_volume_pL,
                temperature_K,
                has_reservoirs=has_reservoirs,
                face_flux_readout=face_flux_readout,
                xp=xp,
            )
        )
        flx_n = flx if face_flux_readout == FACE_FLUX_NONE else (flx + dflx)
        return (
            nxt,
            drl_n,
            drh_n,
            q + dq,
            src + dsrc,
            sink + dsink,
            work + dwork,
            mag + dmag,
            flx_n,
            ok & step_ok,
        )

    init = (arr, dn_res_low, dn_res_high, z_s, z_s, z_s, z_s, z_s, flux_init, xp.asarray(True))
    if xp is np:
        carry = init
        for _ in range(int(substeps)):
            carry = one(carry)
    else:
        import jax

        carry = jax.lax.fori_loop(0, substeps, lambda _, c: one(c), init)

    arr_out, drl_out, drh_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok = carry
    grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
    if face_flux_readout == FACE_FLUX_FULL_FACES and axis != 3:
        flx_out = xp.moveaxis(flx_out, -1, axis)
    return grid_out, drl_out, drh_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok


def adi_cn_3d_step_phase2c_increment(
    d_grid,
    res_increments,
    p,
    temperature_K,
    *,
    has_reservoirs: bool,
    face_flux_readout: str,
    res_ref=None,
    xp,
):
    """Increment-form Strang-split 3D ADI Crank-Nicolson diffusion step over dt_exch:
        X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2),
    supporting optional `finite_reservoir` boundary faces and directional signed face-transfer
    readouts (`"none"`, `"axis_totals"`, `"full_faces"`).

    Returns `(d_grid_new, res_increments_new, q_diff_s, bc_src_s, bc_sink_s, bc_work_s,
    mag_diff_s, (flux_x, flux_y, flux_z), ok_scalar_bool)`.
    """
    s_g, nz, ny, nx = d_grid.shape
    v_vox = p.field_voxel_volume_pL
    n_base = p.field_baseline_amount_fmol
    q_tot = xp.zeros((s_g,), dtype=xp.float64)
    src_tot = xp.zeros((s_g,), dtype=xp.float64)
    sink_tot = xp.zeros((s_g,), dtype=xp.float64)
    work_tot = xp.zeros((s_g,), dtype=xp.float64)
    mag_tot = xp.zeros((s_g,), dtype=xp.float64)
    ok_tot = xp.asarray(True)
    cur = d_grid

    if has_reservoirs:
        res_ref_use = p.field_reservoir_initial_amount_fmol if res_ref is None else res_ref
        ref_6 = xp.ones((s_g, 6), dtype=xp.float64)
        inc_6 = xp.zeros((s_g, 6), dtype=xp.float64)
        if xp is np:
            ref_6[:, p.field_reservoir_face_indices] = res_ref_use
            inc_6[:, p.field_reservoir_face_indices] = res_increments
        else:
            ref_6 = ref_6.at[:, p.field_reservoir_face_indices].set(res_ref_use)
            inc_6 = inc_6.at[:, p.field_reservoir_face_indices].set(res_increments)
        res_ref_pairs = (
            (ref_6[:, 0], ref_6[:, 1]),
            (ref_6[:, 2], ref_6[:, 3]),
            (ref_6[:, 4], ref_6[:, 5]),
        )
        res_inc_pairs = [
            (inc_6[:, 0], inc_6[:, 1]),
            (inc_6[:, 2], inc_6[:, 3]),
            (inc_6[:, 4], inc_6[:, 5]),
        ]
    else:
        dummy_ref = xp.ones((s_g,), dtype=xp.float64)
        dummy_inc = xp.zeros((s_g,), dtype=xp.float64)
        res_ref_pairs = ((dummy_ref, dummy_ref),) * 3
        res_inc_pairs = [(dummy_inc, dummy_inc)] * 3

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        fluxes = [
            xp.zeros((s_g, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, ny + 1), dtype=xp.float64),
            xp.zeros((s_g, nz + 1), dtype=xp.float64),
        ]
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        fluxes = [
            xp.zeros((s_g, nz, ny, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, nz, ny + 1, nx), dtype=xp.float64),
            xp.zeros((s_g, nz + 1, ny, nx), dtype=xp.float64),
        ]
    else:
        fluxes = [None, None, None]

    sweeps = (
        (3, 0, "x"),
        (2, 1, "y"),
        (1, 2, "z"),
        (2, 1, "y"),
        (3, 0, "x"),
    )
    zero_s = xp.zeros((s_g,), dtype=xp.float64)
    for grid_ax, dim_idx, tag in sweeps:
        rl_ref, rh_ref = res_ref_pairs[dim_idx]
        drl_in, drh_in = res_inc_pairs[dim_idx]
        if has_reservoirs:
            v_rl = p.field_bc_reservoir_volume_pL[dim_idx, 0]
            v_rh = p.field_bc_reservoir_volume_pL[dim_idx, 1]
            dn_rbl = p.field_bc_reservoir_base_increment_fmol[:, dim_idx, 0]
            dn_rbh = p.field_bc_reservoir_base_increment_fmol[:, dim_idx, 1]
            rz_l = getattr(p, f"field_res_{tag}_z_low")
            rz_h = getattr(p, f"field_res_{tag}_z_high")
            is00 = getattr(p, f"field_res_{tag}_inv_s00")
            is01 = getattr(p, f"field_res_{tag}_inv_s01")
            is10 = getattr(p, f"field_res_{tag}_inv_s10")
            is11 = getattr(p, f"field_res_{tag}_inv_s11")
        else:
            v_rl = 1.0
            v_rh = 1.0
            dn_rbl = zero_s
            dn_rbh = zero_s
            rz_l = rz_h = is00 = is01 = is10 = is11 = None
        cur, drl_out, drh_out, dq, dsrc, dsink, dwork, dmag, dflx, ok = _run_axis_sweep_increment(
            cur,
            n_base,
            rl_ref,
            drl_in,
            dn_rbl,
            rh_ref,
            drh_in,
            dn_rbh,
            v_rl,
            v_rh,
            grid_ax,
            p.field_substeps_xyz[dim_idx],
            p.field_r_xyz[:, dim_idx],
            p.field_bc_kind[dim_idx, 0],
            p.field_bc_kind[dim_idx, 1],
            p.field_bc_dirichlet_mM[:, dim_idx, 0],
            p.field_bc_dirichlet_mM[:, dim_idx, 1],
            p.field_bc_dirichlet_increment_fmol[:, dim_idx, 0],
            p.field_bc_dirichlet_increment_fmol[:, dim_idx, 1],
            getattr(p, f"field_thomas_{tag}_cp"),
            getattr(p, f"field_thomas_{tag}_inv_d"),
            getattr(p, f"field_thomas_{tag}_sm_z"),
            getattr(p, f"field_thomas_{tag}_sm_v0"),
            getattr(p, f"field_thomas_{tag}_sm_vn"),
            getattr(p, f"field_thomas_{tag}_sm_inv_denom"),
            getattr(p, f"field_thomas_{tag}_sub_neg"),
            rz_l,
            rz_h,
            is00,
            is01,
            is10,
            is11,
            v_vox,
            temperature_K,
            has_reservoirs=has_reservoirs,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        if has_reservoirs:
            res_inc_pairs[dim_idx] = (drl_out, drh_out)
        if face_flux_readout != FACE_FLUX_NONE:
            fluxes[dim_idx] = fluxes[dim_idx] + dflx
        q_tot = q_tot + dq
        src_tot = src_tot + dsrc
        sink_tot = sink_tot + dsink
        work_tot = work_tot + dwork
        mag_tot = mag_tot + dmag
        ok_tot = ok_tot & ok

    if has_reservoirs:
        inc_all = xp.stack(
            (
                res_inc_pairs[0][0],
                res_inc_pairs[0][1],
                res_inc_pairs[1][0],
                res_inc_pairs[1][1],
                res_inc_pairs[2][0],
                res_inc_pairs[2][1],
            ),
            axis=1,
        )
        res_inc_out = inc_all[:, p.field_reservoir_face_indices]
    else:
        res_inc_out = res_increments

    return cur, res_inc_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, tuple(fluxes), ok_tot


def adi_cn_3d_step_increment(d_grid, p, temperature_K, *, xp):
    """Increment-form Strang-split 3D ADI Crank-Nicolson diffusion step without reservoirs or
    face-flux readouts. Returns `(d_grid_new, q_diff_s, bc_src_s, bc_sink_s, bc_work_s,
    mag_diff_s, ok_scalar_bool)`."""
    d_new, _, q_t, src_t, sink_t, work_t, mag_t, _, ok_t = adi_cn_3d_step_phase2c_increment(
        d_grid,
        None,
        p,
        temperature_K,
        has_reservoirs=False,
        face_flux_readout=FACE_FLUX_NONE,
        xp=xp,
    )
    return d_new, q_t, src_t, sink_t, work_t, mag_t, ok_t


def sample_ports_increment(d_grid, indices, weights, *, xp):
    """Sample footprint increments delta_samp [S_g, P] directly from increment grid
    d_grid [S_g, Nz, Ny, Nx] with zero bulk baseline cancellation."""
    s_g = d_grid.shape[0]
    flat = d_grid.reshape((s_g, -1))
    gathered = flat[:, indices]  # [S_g, P, K]
    return xp.sum(weights[None, :, :] * gathered, axis=2)


def sample_ports_partitioned_increment(
    d_grid, n_base, indices, weights, sigma, *, volume_ratios=None, xp
):
    """Sample Law A* volume-partitioned footprint stocks directly from increment grid `d_grid`:
        delta_samp = sum_k w_{p,k} * d_{s,v_{p,k}},
        n_in = (sigma_p * rho_p) * n_base + (sigma_p * rho_p) * delta_samp.

    Inserts `jax.lax.optimization_barrier` on `scale * n_base` in JAX mode to prevent XLA LLVM
    FMA contraction from breaking host-vs-device bitwise parity.
    Returns `(n_in [S_g, P], delta_samp [S_g, P])`.
    """
    delta_samp = sample_ports_increment(d_grid, indices, weights, xp=xp)
    scale = sigma if volume_ratios is None else (sigma * volume_ratios)
    sig_nb = scale[None, :] * n_base[:, None]
    if xp is not np:
        import jax

        sig_nb = jax.lax.optimization_barrier(sig_nb)
    n_in = sig_nb + scale[None, :] * delta_samp
    return n_in, delta_samp


def unstage_ports_overlapping_increment(
    d_grid,
    n_base,
    indices,
    weights,
    sigma,
    n_stage_in,
    ds,
    voxel_volume_pL,
    temperature_K,
    *,
    active_port_mask=None,
    volume_ratios=None,
    xp,
):
    """Simultaneous 0-ULP permutation-invariant multi-port unstaging under Law A* in exact
    increment form, eliminating bulk n_base cancellation across staging inner energy, uptake &
    secretion pre-mixing heat, returned parcel targets, and remainder return heat.

    `d_grid`: [S_g, Nz, Ny, Nx]; `n_base`: [S_g]; `indices`, `weights`: [P, K]; `sigma`: [P];
    `n_stage_in`, `ds`: [S_g, P] (`ds > 0` uptake, `ds < 0` secretion).
    Returns `(d_grid_out [S_g, Nz, Ny, Nx], q_stencil_p [P], df_stage_p [P], mag_stage_s [S_g],
    slot_debit_fmol [S_g, P, K], ok_scalar_bool)`.
    """
    s_g, nz, ny, nx = d_grid.shape
    n_vox = nz * ny * nx
    p_cnt, k_st = indices.shape
    rt = 1e-3 * R * temperature_K
    nb_2d = n_base[:, None]  # [S_g, 1]
    nb_3d = n_base[:, None, None]  # [S_g, 1, 1]
    nb_4d = n_base[:, None, None, None]  # [S_g, 1, 1, 1]

    idx_ok = xp.all((indices >= 0) & (indices < n_vox))
    w_ok = xp.all(xp.isfinite(weights) & (weights >= 0.0))
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    grid_in_ok = xp.all(_increment_pos_ok(nb_4d, d_grid, xp=xp))
    if active_port_mask is None:
        in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
        ds_fin_ok = xp.all(xp.isfinite(ds))
        n_stage_out = n_stage_in - ds
        out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_ds = xp.where(
            xp.isfinite(ds) & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), ds, 0.0
        )
        safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)
    else:
        port_act = xp.asarray(active_port_mask, dtype=bool)
        act_sp = port_act[None, :]
        in_ok = xp.all(
            xp.where(act_sp, xp.isfinite(n_stage_in) & (n_stage_in > 0.0), xp.isfinite(n_stage_in))
        )
        ds_fin_ok = xp.all(xp.isfinite(ds))
        n_stage_out = xp.where(act_sp, n_stage_in - ds, 0.0)
        out_ok = xp.all(
            xp.where(
                act_sp, xp.isfinite(n_stage_out) & (n_stage_out > 0.0), xp.isfinite(n_stage_out)
            )
        )

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(port_act[:, None] & xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(act_sp & xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_ds = xp.where(
            act_sp & xp.isfinite(ds) & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), ds, 0.0
        )
        safe_out = xp.where(
            act_sp & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0
        )

    if volume_ratios is None:
        rho_ok = xp.asarray(True)
        s_scale = safe_sigma
    else:
        rho = xp.asarray(volume_ratios, dtype=xp.float64)
        rho_ok = xp.all(xp.isfinite(rho) & (rho > 0.0))
        safe_rho = xp.where(xp.isfinite(rho) & (rho > 0.0), rho, 1.0)
        s_scale = safe_sigma * safe_rho

    flat_d = d_grid.reshape((s_g, n_vox))
    flat_pos = _increment_pos_ok(nb_2d, flat_d, xp=xp)
    safe_flat_d = xp.where(flat_pos, flat_d, 0.0)
    safe_flat_nb = xp.where(flat_pos, nb_2d, 1.0)
    safe_flat_n = safe_flat_nb + safe_flat_d

    d0 = safe_flat_d[:, safe_idx]  # [S_g, P, K]
    n0 = nb_3d + d0
    n0_ok = xp.all(_increment_pos_ok(nb_3d, flat_d[:, safe_idx], xp=xp))
    safe_n0 = xp.where(_increment_pos_ok(nb_3d, d0, xp=xp), n0, 1.0)

    w = safe_w[None, :, :]  # [1, P, K]
    active_w = w > 0.0
    w_tilde = s_scale[None, :, None] * w  # [1, P, K]
    v_eff = s_scale[None, :] * voxel_volume_pL  # [1, P]

    d_samp = xp.sum(w * d0, axis=2)  # [S_g, P]
    samp_pos = _increment_pos_ok(nb_2d, d_samp, xp=xp)
    samp_ok = xp.all(samp_pos)
    safe_nb_samp = xp.where(samp_pos, nb_2d, 1.0)
    safe_d_samp = xp.where(samp_pos, d_samp, 0.0)
    safe_n_samp = safe_nb_samp + safe_d_samp

    nonzero = safe_ds != 0.0
    is_up = safe_ds > 0.0
    is_sec = safe_ds < 0.0
    d_port_hi = xp.where(nonzero, -safe_ds, 0.0)
    d_port_lo = xp.zeros_like(d_port_hi)

    # Exact staging-node inner free-energy change at effective volume V_{o_p}^{eff} = sigma_p V_vox
    log_c_in = _log_conc_increment(safe_nb_samp, safe_d_samp, voxel_volume_pL, xp=xp)
    s0_tiny = xp.where(safe_in < 1e-290, safe_in, 0.0)
    s1_tiny = xp.where(safe_out < 1e-290, safe_out, 0.0)
    inv_ratio_below = 1.0 / ideal_mixing.RATIO_BELOW
    tiny_st = (safe_out < safe_in * ideal_mixing.RATIO_BELOW) | (
        (safe_in < 1e-290) & (safe_out < 1e-290) & (s1_tiny * inv_ratio_below < safe_in)
    )
    huge_st = (safe_in < safe_out * ideal_mixing.RATIO_BELOW) | (
        (safe_in < 1e-290) & (safe_out < 1e-290) & (s0_tiny * inv_ratio_below < safe_out)
    )
    extreme_st = tiny_st | huge_st
    log_c_out = _safe_log_ratio(safe_out, v_eff, xp=xp)
    safe_in_st = xp.where(extreme_st, 1.0, safe_in)
    safe_out_st = xp.where(extreme_st, 1.0, safe_out)
    safe_dds = xp.where(extreme_st, 0.0, -safe_ds)
    t1_st = xp.where(extreme_st, safe_out * (log_c_out - 1.0), (-safe_ds) * log_c_in)
    t2_st = xp.where(
        extreme_st,
        -safe_in * (log_c_in - 1.0),
        safe_in_st * ideal_mixing.phi(safe_dds / safe_in_st, safe_out_st / safe_in_st, xp=xp),
    )
    df_stage_sp = xp.where(nonzero, rt * (t1_st + t2_st), 0.0)
    mag_stage_chem_sp = xp.where(nonzero, rt * (xp.abs(t1_st) + xp.abs(t2_st)), 0.0)

    # -------------------- Uptake branch (dS > 0) --------------------
    ds_up = xp.where(is_up, safe_ds, 0.0)  # [S_g, P]
    safe_in_up = xp.where(is_up, safe_in, 1.0)
    safe_out_up = xp.where(is_up, safe_out, 1.0)
    alpha_num = xp.where(is_up[:, :, None] & active_w, w_tilde * safe_n0, 0.0)
    alpha_den = _barrier(xp.broadcast_to(safe_in_up[:, :, None], alpha_num.shape), xp)
    alpha = alpha_num / alpha_den

    # Cancellation-free pre-mixing heat: ds_up * phi(n0 / n_samp) = (ds_up / n_samp) * [n_samp * phi(n0 / n_samp)]
    safe_n_samp_up = xp.where(is_up, safe_n_samp, 1.0)
    mask_up_w = is_up[:, :, None] & active_w
    q_pre_up = (
        rt
        * (ds_up / safe_n_samp_up)
        * xp.sum(
            xp.where(
                mask_up_w,
                w
                * _n_dst_phi_delta(
                    xp.where(mask_up_w, safe_n0, 1.0),
                    xp.where(mask_up_w, safe_n_samp_up[:, :, None], 1.0),
                    xp.where(mask_up_w, d0 - safe_d_samp[:, :, None], 0.0),
                    xp=xp,
                ),
                0.0,
            ),
            axis=2,
        )
    )
    # Increment-form returned parcel target eliminating gamma -> 1 rounding
    tilde_d_up = d0 - (ds_up / safe_in_up)[:, :, None] * safe_n0
    deep_up = ds_up[:, :, None] >= 0.5 * safe_in_up[:, :, None]
    single_active = (k_st == 1) | (xp.sum(active_w, axis=2, keepdims=True) == 1)
    up_div_ok = xp.all(
        xp.where(
            is_up & (xp.sum(active_w, axis=2) == 1),
            safe_out_up < s_scale[None, :] * 1e300,
            True,
        )
    )
    safe_out_up_div = xp.where(
        is_up & (safe_out_up < s_scale[None, :] * 1e300), safe_out_up, 1.0
    )
    tilde_n_up_deep = xp.where(
        single_active,
        (safe_out_up_div / s_scale[None, :])[:, :, None],
        (safe_out_up / safe_in_up)[:, :, None] * safe_n0,
    )
    tilde_n_up = xp.where(
        is_up[:, :, None],
        xp.where(deep_up, tilde_n_up_deep, nb_3d + tilde_d_up),
        safe_n0,
    )

    # -------------------- Secretion branch (dS < 0, M = -dS > 0) --------------------
    m_sec = xp.where(is_sec, -safe_ds, 0.0)  # [S_g, P]
    safe_in_sec = xp.where(is_sec, safe_in, 1.0)
    huge_eta = is_sec & (safe_in_sec <= m_sec * 1e-100)
    safe_eta_num = xp.where(is_sec & ~huge_eta, m_sec, 0.0)
    safe_eta_den = xp.where(is_sec & ~huge_eta, safe_in_sec, 1.0)
    eta = safe_eta_num / safe_eta_den

    mask_sec_norm = is_sec[:, :, None] & (~huge_eta[:, :, None]) & active_w
    safe_n_samp_sec = xp.where(is_sec, safe_n_samp, 1.0)
    u_sec_num = xp.where(mask_sec_norm, safe_n0, 1.0)
    u_sec_den = xp.where(mask_sec_norm, safe_n_samp_sec[:, :, None], 1.0)
    huge_u_sec = mask_sec_norm & (u_sec_den <= u_sec_num * 1e-150)
    u_sec_normal = xp.where(huge_u_sec, 1.0, u_sec_num) / xp.where(huge_u_sec, 1.0, u_sec_den)
    e_sec_num = xp.where(mask_sec_norm & (~huge_u_sec), d0 - safe_d_samp[:, :, None], 0.0)
    e_sec_den = xp.where(mask_sec_norm & (~huge_u_sec), safe_n_samp_sec[:, :, None], 1.0)
    e_sec_normal = e_sec_num / e_sec_den
    sig_n0_sec = xp.where(is_sec[:, :, None] & active_w, s_scale[None, :, None] * safe_n0, 1.0)
    tiny_u_sec = mask_sec_norm & (
        (u_sec_normal <= 0.0)
        | (
            (u_sec_num <= u_sec_den * 1e-30)
            & (sig_n0_sec <= m_sec[:, :, None] * 1e-30)
        )
    )
    safe_eta_b = xp.where(mask_sec_norm & (eta[:, :, None] > 0.0), eta[:, :, None], 1.0)
    f_sec_tiny = xp.where(
        safe_eta_b > 1.0,
        safe_eta_b * xp.log1p(1.0 / xp.where(safe_eta_b > 1.0, safe_eta_b, 1.0)),
        safe_eta_b * (xp.log1p(safe_eta_b) - xp.log(safe_eta_b)),
    )
    u_for_jensen = xp.where(tiny_u_sec | huge_u_sec, 1.0, u_sec_normal)
    e_for_jensen = xp.where(tiny_u_sec | huge_u_sec, 0.0, e_sec_normal)
    f_sec_normal = xp.where(
        tiny_u_sec,
        f_sec_tiny,
        secretion_jensen_f_e(e_for_jensen, u_for_jensen, eta[:, :, None], xp=xp),
    )
    term_sec_normal = safe_in_sec[:, :, None] * f_sec_normal
    mask_sec_w = is_sec[:, :, None] & active_w
    mask_sec_huge_u = mask_sec_w & (~huge_eta[:, :, None]) & huge_u_sec
    mask_sec_huge = mask_sec_w & huge_eta[:, :, None]
    dm_sec_sig_raw = s_scale[None, :, None] * (d0 - safe_d_samp[:, :, None])
    dm_sec_huge_u = xp.where(mask_sec_huge_u, dm_sec_sig_raw, 0.0)
    dm_sec_huge = xp.where(mask_sec_huge, dm_sec_sig_raw, 0.0)
    safe_out_sec = xp.where(is_sec, safe_out, 1.0)[:, :, None]
    term_sec_huge_u = xp.maximum(
        0.0,
        _n_dst_phi_delta(
            xp.where(mask_sec_huge_u, sig_n0_sec, 1.0),
            xp.where(mask_sec_huge_u, safe_in_sec[:, :, None], 1.0),
            dm_sec_huge_u,
            xp=xp,
        )
        - _n_dst_phi_delta(
            xp.where(mask_sec_huge_u, sig_n0_sec + m_sec[:, :, None], 1.0),
            xp.where(mask_sec_huge_u, safe_out_sec, 1.0),
            dm_sec_huge_u,
            xp=xp,
        ),
    )
    term_sec_huge = _n_dst_phi_delta(
        xp.where(mask_sec_huge, sig_n0_sec, 1.0),
        xp.where(mask_sec_huge, safe_in_sec[:, :, None], 1.0),
        dm_sec_huge,
        xp=xp,
    )
    term_sec = xp.where(
        huge_eta[:, :, None],
        term_sec_huge,
        xp.where(huge_u_sec, term_sec_huge_u, term_sec_normal),
    )
    q_pre_sec = rt * xp.sum(
        xp.where(is_sec[:, :, None] & active_w, w * term_sec, 0.0),
        axis=2,
    )
    sec_div_ok = xp.all(xp.where(is_sec, m_sec < s_scale[None, :] * 1e300, True))
    safe_m_sec_div = xp.where(is_sec & (m_sec < s_scale[None, :] * 1e300), m_sec, 0.0)
    tilde_d_sec = d0 + (safe_m_sec_div / s_scale[None, :])[:, :, None]
    tilde_n_sec = nb_3d + tilde_d_sec

    # -------------------- Two-word slot updates & 1-word debit export --------------------
    if k_st == 1:
        delta_hi = xp.where(nonzero[:, :, None] & active_w, d_port_hi[:, :, None], 0.0)
        delta_lo = xp.zeros_like(delta_hi)
    else:
        piv_up = xp.argmax(alpha, axis=2)  # [S_g, P]
        is_piv_up = xp.arange(k_st)[None, None, :] == piv_up[:, :, None]
        up_deep_hi, up_deep_lo = _two_sum_safe(
            alpha * safe_out_up[:, :, None], -(w_tilde * safe_n0), xp=xp
        )
        up_sh_hi = -(alpha * ds_up[:, :, None])
        up_np_mask = is_up[:, :, None] & active_w & (~is_piv_up)
        up_np_hi = xp.where(up_np_mask, xp.where(deep_up, up_deep_hi, up_sh_hi), 0.0)
        up_np_lo = xp.where(up_np_mask, xp.where(deep_up, up_deep_lo, 0.0), 0.0)
        other_up_hi, other_up_lo = _pair_sum_last_axis(up_np_hi, up_np_lo, xp=xp)
        piv_up_hi, piv_up_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_up_hi, -other_up_lo),
            xp=xp,
        )
        delta_up_hi = xp.where(
            is_up[:, :, None] & active_w, xp.where(is_piv_up, piv_up_hi, up_np_hi), 0.0
        )
        delta_up_lo = xp.where(
            is_up[:, :, None] & active_w, xp.where(is_piv_up, piv_up_lo, up_np_lo), 0.0
        )

        piv_sec = xp.argmax(xp.broadcast_to(w, (s_g, p_cnt, k_st)), axis=2)
        is_piv_sec = xp.arange(k_st)[None, None, :] == piv_sec[:, :, None]
        sec_np_mask = is_sec[:, :, None] & active_w & (~is_piv_sec)
        sec_np_hi = xp.where(sec_np_mask, w * m_sec[:, :, None], 0.0)
        sec_np_lo = xp.zeros_like(sec_np_hi)
        other_sec_hi, other_sec_lo = _pair_sum_last_axis(sec_np_hi, sec_np_lo, xp=xp)
        piv_sec_hi, piv_sec_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_sec_hi, -other_sec_lo),
            xp=xp,
        )
        delta_sec_hi = xp.where(
            is_sec[:, :, None] & active_w, xp.where(is_piv_sec, piv_sec_hi, sec_np_hi), 0.0
        )
        delta_sec_lo = xp.where(
            is_sec[:, :, None] & active_w, xp.where(is_piv_sec, piv_sec_lo, 0.0), 0.0
        )

        delta_hi = xp.where(
            is_up[:, :, None], delta_up_hi, xp.where(is_sec[:, :, None], delta_sec_hi, 0.0)
        )
        delta_lo = xp.where(
            is_up[:, :, None], delta_up_lo, xp.where(is_sec[:, :, None], delta_sec_lo, 0.0)
        )

    slot_debit = xp.where(nonzero[:, :, None] & active_w & (delta_hi != 0.0), -delta_hi, 0.0)
    w_tilde_act = xp.where(nonzero[:, :, None] & active_w, w_tilde, 0.0)

    # ---------------- Canonical two-word withdrawal-first scatter-add onto d_grid ----------------
    any_nonzero = xp.any(nonzero)
    idx_flat = safe_idx.reshape(-1)
    delta_hi_flat = delta_hi.reshape((s_g, p_cnt * k_st))
    delta_lo_flat = delta_lo.reshape((s_g, p_cnt * k_st))
    w_act_flat = w_tilde_act.reshape((s_g, p_cnt * k_st))
    ones_vox = xp.ones((s_g, n_vox), dtype=xp.float64)
    if xp is np:
        if bool(any_nonzero):
            d_new_hi, d_new_lo = _canonical_split_scatter_add_batched(
                safe_flat_d, idx_flat, delta_hi_flat, delta_lo_flat, xp=np
            )
            flat_d_new = d_new_hi + d_new_lo
            dv_hi, dv_lo = _pair_add_safe(
                (d_new_hi, d_new_lo), (-safe_flat_d, np.zeros_like(safe_flat_d)), xp=np
            )
            dm_rem = -(dv_hi + dv_lo)
            w_tilde_act_vox = _canonical_scatter_add_batched(n_vox, idx_flat, w_act_flat, xp=np)
            w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
                ones_vox, idx_flat, -w_act_flat, xp=np
            )
            w_rem_exact = w_rem_hi + w_rem_lo
        else:
            dm_rem = np.zeros((s_g, n_vox), dtype=np.float64)
            w_tilde_act_vox = np.zeros((s_g, n_vox), dtype=np.float64)
            w_rem_exact = np.ones((s_g, n_vox), dtype=np.float64)
            flat_d_new = safe_flat_d.copy()
    else:
        d_new_hi, d_new_lo = _canonical_split_scatter_add_batched(
            safe_flat_d, idx_flat, delta_hi_flat, delta_lo_flat, xp=xp
        )
        dv_hi, dv_lo = _pair_add_safe(
            (d_new_hi, d_new_lo), (-safe_flat_d, xp.zeros_like(safe_flat_d)), xp=xp
        )
        dm_rem_raw = -_barrier(dv_hi + dv_lo, xp)
        w_tilde_act_vox_raw = _canonical_scatter_add_batched(n_vox, idx_flat, w_act_flat, xp=xp)
        w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
            ones_vox, idx_flat, -w_act_flat, xp=xp
        )
        flat_d_new = xp.where(any_nonzero, _barrier(d_new_hi + d_new_lo, xp), safe_flat_d)
        dm_rem = xp.where(any_nonzero, dm_rem_raw, xp.zeros((s_g, n_vox), dtype=xp.float64))
        w_tilde_act_vox = xp.where(
            any_nonzero,
            w_tilde_act_vox_raw,
            xp.zeros((s_g, n_vox), dtype=xp.float64),
        )
        w_rem_exact = xp.where(any_nonzero, _barrier(w_rem_hi + w_rem_lo, xp), ones_vox)

    part_ok = xp.all(
        xp.isfinite(w_tilde_act_vox)
        & xp.isfinite(w_rem_exact)
        & (w_rem_exact >= -PARTITION_SLACK_ULPS * np.finfo(float).eps)
    )

    # -------------------- Exact O(S_g (V + P K)) per-port attributed return heat --------------------
    d1_vox = flat_d_new[:, safe_idx]  # [S_g, P, K]
    vox1_pos = _increment_pos_ok(nb_3d, d1_vox, xp=xp)
    up_pos_ok = xp.all(xp.where(is_up[:, :, None] & active_w, vox1_pos, True))
    sec_pos_ok = xp.all(xp.where(is_sec[:, :, None] & active_w, vox1_pos, True))
    safe_n1_vox = xp.where(nonzero[:, :, None] & active_w & vox1_pos, nb_3d + d1_vox, 1.0)

    tilde_d = xp.where(
        is_up[:, :, None],
        tilde_d_up,
        xp.where(is_sec[:, :, None], tilde_d_sec, d0),
    )
    tilde_n = xp.where(
        is_up[:, :, None],
        tilde_n_up,
        xp.where(is_sec[:, :, None], tilde_n_sec, safe_n0),
    )
    tilde_pos = xp.isfinite(tilde_n) & (tilde_n > 0.0) & xp.isfinite(tilde_d)
    tilde_ok = (
        up_div_ok
        & xp.all(
            xp.where(is_up[:, :, None] & active_w, xp.isfinite(tilde_n) & (tilde_n >= 0.0), True)
        )
        & xp.all(xp.where(is_sec[:, :, None] & active_w, tilde_pos, True))
    )
    ret_active = nonzero[:, :, None] & active_w & vox1_pos & tilde_pos
    safe_tilde_n = xp.where(ret_active, tilde_n, 1.0)
    dm_ret = xp.where(
        ret_active,
        xp.where(is_up[:, :, None] & deep_up, safe_tilde_n - safe_n1_vox, tilde_d - d1_vox),
        0.0,
    )
    n1_phi_port = xp.where(
        tilde_pos,
        _n_dst_phi_delta(
            safe_tilde_n,
            xp.where(ret_active, safe_n1_vox, 1.0),
            dm_ret,
            xp=xp,
        ),
        safe_n1_vox,
    )
    q_ret_port_sp = rt * xp.sum(
        xp.where(nonzero[:, :, None] & active_w, w_tilde * n1_phi_port, 0.0),
        axis=2,
    )

    act_vox = w_tilde_act_vox > 0.0
    w_rem_vox = xp.maximum(0.0, w_rem_exact)
    safe_w_act_vox = xp.where(act_vox, w_tilde_act_vox, 1.0)
    flat_new_pos = _increment_pos_ok(nb_2d, flat_d_new, xp=xp)
    safe_flat_n_new = xp.where(act_vox & flat_new_pos, nb_2d + flat_d_new, 1.0)
    rem_active = act_vox & flat_new_pos & (w_rem_vox > 0.0)
    q_rem_vox = xp.where(
        act_vox & (w_rem_vox > 0.0),
        rt
        * w_rem_vox
        * _n_dst_phi_delta(
            xp.where(rem_active, safe_flat_n, 1.0),
            xp.where(rem_active, safe_flat_n_new, 1.0),
            xp.where(rem_active, dm_rem, 0.0),
            xp=xp,
        ),
        0.0,
    )
    share_sp = xp.where(
        nonzero[:, :, None] & active_w,
        w_tilde_act / safe_w_act_vox[:, safe_idx],
        0.0,
    )
    q_ret_rem_sp = xp.sum(share_sp * q_rem_vox[:, safe_idx], axis=2)

    q_pre_sp = xp.where(is_up, q_pre_up, xp.where(is_sec, q_pre_sec, 0.0))
    q_stencil_sp = xp.where(nonzero, q_pre_sp + q_ret_port_sp + q_ret_rem_sp, 0.0)

    d_grid_new = flat_d_new.reshape((s_g, nz, ny, nx))
    q_stencil_p = species_sum(q_stencil_sp, xp=xp)
    df_stage_p = species_sum(df_stage_sp, xp=xp)
    mag_terms = mag_stage_chem_sp + xp.abs(q_stencil_sp)
    mag_stage_s = xp.sum(xp.sort(mag_terms, axis=1), axis=1)

    grid_ok = xp.all(_increment_pos_ok(nb_4d, d_grid_new, xp=xp))
    heat_ok = xp.all(xp.isfinite(q_stencil_sp) & (q_stencil_sp >= -HEAT_FLOOR_PJ))
    df_ok = xp.all(xp.isfinite(df_stage_sp) & xp.isfinite(mag_stage_chem_sp))
    debit_ok = xp.all(xp.isfinite(delta_hi) & xp.isfinite(delta_lo) & xp.isfinite(slot_debit))
    ok = (
        idx_ok
        & w_ok
        & sigma_ok
        & grid_in_ok
        & in_ok
        & ds_fin_ok
        & out_ok
        & n0_ok
        & samp_ok
        & part_ok
        & up_pos_ok
        & sec_pos_ok
        & sec_div_ok
        & tilde_ok
        & grid_ok
        & heat_ok
        & df_ok
        & debit_ok
    )
    if volume_ratios is not None:
        ok = ok & rho_ok
    d_grid_out = xp.where(ok, d_grid_new, d_grid)
    slot_debit_out = xp.where(ok, slot_debit, 0.0)
    return d_grid_out, q_stencil_p, df_stage_p, mag_stage_s, slot_debit_out, ok


def unstage_ports_increment(
    d_grid,
    n_base,
    indices,
    weights,
    n_stage_in,
    ds,
    voxel_volume_pL,
    temperature_K,
    *,
    active_port_mask=None,
    volume_ratios=None,
    xp,
):
    """Increment-form disjoint multi-voxel unstaging (Phase 1 / disjoint_only).
    Returns `(d_grid_out, q_stencil_p [P], df_stage_p [P], mag_stage_s [S_g], ok_scalar_bool)`."""
    p_cnt = indices.shape[0]
    sigma_ones = xp.ones((p_cnt,), dtype=xp.float64)
    d_out, q_p, df_p, mag_s, _, ok = unstage_ports_overlapping_increment(
        d_grid,
        n_base,
        indices,
        weights,
        sigma_ones,
        n_stage_in,
        ds,
        voxel_volume_pL,
        temperature_K,
        active_port_mask=active_port_mask,
        volume_ratios=volume_ratios,
        xp=xp,
    )
    return d_out, q_p, df_p, mag_s, ok


def buffered_speciation_change_increment_pJ(
    u0,
    u1,
    n_l0,
    dn_l,
    n_b0,
    dn_b,
    volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    xp,
):
    """Exact change-scale ΔS_c(state 0 -> state 1; V) (pJ) per entity `[M]` accepting direct
    increments `dn_l` and `dn_b` without bulk subtraction.

    - General `cells.binding.rapid_binding@1`: passes `dn_l, dn_b` directly to `rb.booked_change_pJ`.
    - Monoprotic v1 `cells.kind.rapid_proton_buffer@1`: evaluates the exact change-scale formula
      with cancellation-free `dn * log_c_h0 + n_h0 * phi(dn / n_h0, (n_h0 + dn) / n_h0)`.
    Returns `(d_sc [M], ok [M])`.
    """
    m_cnt = n_l0.shape[1]
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    vol = xp.broadcast_to(xp.asarray(volume_pL, dtype=xp.float64), (m_cnt,))
    n_l1 = n_l0 + dn_l
    n_b1 = n_b0 + dn_b
    pos = (
        xp.isfinite(vol)
        & (vol > 0.0)
        & xp.all(xp.isfinite(u0) & xp.isfinite(u1), axis=0)
        & xp.all(
            xp.isfinite(n_l0)
            & (n_l0 > 0.0)
            & xp.isfinite(dn_l)
            & (dn_l > -n_l0)
            & xp.isfinite(n_l1)
            & (n_l1 > 0.0),
            axis=0,
        )
        & xp.all(
            xp.isfinite(n_b0)
            & (n_b0 >= 0.0)
            & xp.isfinite(dn_b)
            & xp.isfinite(n_b1)
            & (n_b1 >= 0.0),
            axis=0,
        )
    )
    unchanged = xp.all(dn_l == 0.0, axis=0) & xp.all(dn_b == 0.0, axis=0)
    active = pos & (~unchanged)
    safe_v = xp.where(active, vol, 1.0)
    safe_u0 = xp.where(active[None, :], u0, 0.0)
    safe_u1 = xp.where(active[None, :], u1, 0.0)
    safe_nl0 = xp.where(active[None, :], n_l0, 1.0)
    safe_dnl = xp.where(active[None, :], dn_l, 0.0)
    safe_nl1 = xp.where(active[None, :], n_l1, 1.0)
    safe_nb0 = xp.where(active[None, :], n_b0, 0.0)
    safe_dnb = xp.where(active[None, :], dn_b, 0.0)
    safe_nb1 = xp.where(active[None, :], n_b1, 0.0)

    rt = 1e-3 * R * temperature_K
    log_v = xp.log(safe_v)
    ratio_ok = xp.all((safe_nl1 > safe_nl0 * 1e-12) & (safe_nl0 > safe_nl1 * 1e-12), axis=0)
    d_u = safe_u1 - safe_u0
    d_max = xp.max(xp.abs(d_u), axis=0)
    u_abs_max = xp.maximum(xp.max(xp.abs(safe_u0), axis=0), xp.max(xp.abs(safe_u1), axis=0))
    v_x_ok = xp.all((safe_u0 + log_v[None, :] < 300.0) & (safe_u1 + log_v[None, :] < 300.0), axis=0)

    if not bp.is_general:
        k_in = xp.where(bp.k_mM >= 1e-300, bp.k_mM, 1.0)
        k_ok = xp.all(bp.k_mM >= 1e-300)
        log_k = xp.log(k_in)[:, None]
        z0 = safe_u0[0:1, :] - log_k
        z1 = safe_u1[0:1, :] - log_k
        k_ratio_ok = xp.all((z0 < 300.0) & (z1 < 300.0), axis=0)
        safe_for_booked = (
            active & k_ok & ratio_ok & (d_max < 300.0) & (u_abs_max < 300.0) & v_x_ok & k_ratio_ok
        )

        u0_h = xp.where(safe_for_booked, safe_u0[0], 0.0)
        u1_h = xp.where(safe_for_booked, safe_u1[0], 0.0)
        d_h = u1_h - u0_h
        h0_in = xp.exp(u0_h)
        h1_in = xp.exp(u1_h)
        n_h0 = xp.where(safe_for_booked, safe_nl0[0], 1.0)
        dn_h = xp.where(safe_for_booked, safe_dnl[0], 0.0)
        n_h1 = n_h0 + dn_h
        b0_in = xp.where(safe_for_booked[None, :], safe_nb0, 0.0)
        db_in = xp.where(safe_for_booked[None, :], safe_dnb, 0.0)
        b1_in = b0_in + db_in
        v_in = xp.where(safe_for_booked, safe_v, 1.0)
        k = k_in[:, None]
        p0 = h0_in[None, :] / (h0_in[None, :] + k)
        small_dh = xp.abs(d_h[None, :]) < 0.5
        d_log_p = xp.where(
            small_dh,
            xp.log1p(p0 * xp.expm1(xp.where(small_dh, d_h[None, :], 0.0))),
            xp.log((k + h1_in[None, :]) / (k + h0_in[None, :])),
        )
        log_p0 = xp.log1p(h0_in[None, :] / k)
        dual = (
            h0_in * v_in * xp.expm1(d_h)
            - n_h1 * d_h
            + xp.sum(b1_in * d_log_p, axis=0)
        )
        totals = -dn_h * u0_h + xp.sum(db_in * log_p0, axis=0)
        log_c_h0 = _safe_log_ratio(n_h0, v_in, xp=xp)
        ideal_h = dn_h * log_c_h0 + n_h0 * ideal_mixing.phi(dn_h / n_h0, n_h1 / n_h0, xp=xp)
        d_sc = xp.where(safe_for_booked, -rt * (dual + totals + ideal_h), 0.0)

        need_fb = active & (~safe_for_booked)
        log_p0_fb = xp.logaddexp(0.0, z0)
        log_p1_fb = xp.logaddexp(0.0, z1)
        both_large_pos = (z0 > 40.0) & (z1 > 40.0)
        d_log_p_fb = xp.where(
            both_large_pos, safe_u1[0:1, :] - safe_u0[0:1, :], log_p1_fb - log_p0_fb
        )
        p0_fb = _sigmoid_overflow_free(z0, xp=xp)
        p1_fb = _sigmoid_overflow_free(z1, xp=xp)
        bound0 = xp.sum(xp.where(safe_nb0 > 0.0, safe_nb0 * p0_fb, 0.0), axis=0, keepdims=True)
        bound1 = xp.sum(xp.where(safe_nb1 > 0.0, safe_nb1 * p1_fb, 0.0), axis=0, keepdims=True)
        lig0 = _sc_lig_term_rt(safe_u0, safe_nl0, bound0, safe_v, xp=xp)
        lig1 = _sc_lig_term_rt(safe_u1, safe_nl1, bound1, safe_v, xp=xp)
        bind_diff = -xp.sum(
            xp.where(safe_nb1 > 0.0, safe_nb1 * d_log_p_fb, 0.0)
            + xp.where(safe_dnb != 0.0, safe_dnb * log_p0_fb, 0.0),
            axis=0,
        )
        d_sc_fb = rt * ((lig1 - lig0) + bind_diff)
        d_sc_out = xp.where(need_fb, d_sc_fb, xp.where(active, d_sc, 0.0))
        ok = pos & xp.isfinite(d_sc_out)
        return d_sc_out, ok

    shift_max = xp.max(xp.abs(xp.einsum("bfl,lm->bfm", bp.counts, d_u)), axis=(0, 1))
    safe_for_booked = (
        active & ratio_ok & (shift_max < 300.0) & (d_max < 300.0) & (u_abs_max < 300.0) & v_x_ok
    )
    held_in = xp.broadcast_to(safe_for_booked[None, :], (l_g, m_cnt))
    member_in = xp.broadcast_to(safe_for_booked[None, :], (b_g, m_cnt))
    u0_in = xp.where(safe_for_booked[None, :], safe_u0, 0.0)
    u1_in = xp.where(safe_for_booked[None, :], safe_u1, 0.0)
    nl0_in = xp.where(safe_for_booked[None, :], safe_nl0, 1.0)
    dnl_in = xp.where(safe_for_booked[None, :], safe_dnl, 0.0)
    nb0_in = xp.where(safe_for_booked[None, :], safe_nb0, 0.0)
    dnb_in = xp.where(safe_for_booked[None, :], safe_dnb, 0.0)
    v_in = xp.where(safe_for_booked, safe_v, 1.0)
    d_sc, defined = rb.booked_change_pJ(
        u1_in,
        u0_in,
        nl0_in,
        dnl_in,
        nb0_in,
        dnb_in,
        bp.log_beta,
        bp.counts,
        bp.present,
        held_in,
        member_in,
        v_in,
        temperature_K,
        xp=xp,
    )
    need_fb = active & (~safe_for_booked)
    _, log_p0, p0 = rb._forms(safe_u0, bp.log_beta, bp.counts, bp.present, xp=xp)
    _, log_p1, p1 = rb._forms(safe_u1, bp.log_beta, bp.counts, bp.present, xp=xp)
    bound0 = xp.einsum("bm,bfm,bfl->lm", safe_nb0, p0, bp.counts)
    bound1 = xp.einsum("bm,bfm,bfl->lm", safe_nb1, p1, bp.counts)
    lig0 = _sc_lig_term_rt(safe_u0, safe_nl0, bound0, safe_v, xp=xp)
    lig1 = _sc_lig_term_rt(safe_u1, safe_nl1, bound1, safe_v, xp=xp)
    bind_diff = -xp.sum(
        xp.where(safe_nb1 > 0.0, safe_nb1 * (log_p1 - log_p0), 0.0)
        + xp.where(safe_dnb != 0.0, safe_dnb * log_p0, 0.0),
        axis=0,
    )
    d_sc_fb = rt * ((lig1 - lig0) + bind_diff)
    d_sc_out = xp.where(need_fb, d_sc_fb, xp.where(active, d_sc, 0.0))
    ok = pos & xp.where(active, xp.where(need_fb, True, defined), True) & xp.isfinite(d_sc_out)
    return d_sc_out, ok


def buffered_grid_free_energy_change_increment_pJ(
    n_base,
    d_grid0,
    d_grid,
    u0_flat,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    xp,
):
    """Exact change-scale buffered grid free-energy change ΔF_grid^buf (pJ) in increment form,
    immune to O(V * N_base * eps) bulk cancellation.

    Returns `(df_grid_scalar, mag_grid_scalar, ok_scalar_bool)`.
    """
    s_g = d_grid.shape[0]
    n_vox = d_grid.size // s_g
    b_g = bp.bind_idx.shape[0]
    nb4 = n_base[:, None, None, None]

    df_ideal_vox = ideal_dF_increment_change_pJ(
        nb4, d_grid0, d_grid, voxel_volume_pL, temperature_K, xp=xp
    )
    mag_ideal_vox = ideal_dF_increment_change_magnitude_pJ(
        nb4, d_grid0, d_grid, voxel_volume_pL, temperature_K, xp=xp
    )
    df_ideal_s = compensated_axis_sum(df_ideal_vox.reshape((s_g, n_vox)), axis=1, xp=xp)
    df_ideal = species_sum(df_ideal_s, xp=xp)
    mag_ideal = species_sum(xp.sum(mag_ideal_vox, axis=(1, 2, 3)), xp=xp)
    ok = xp.all(xp.isfinite(df_ideal_vox) & xp.isfinite(mag_ideal_vox))
    if b_g == 0:
        return df_ideal, mag_ideal, ok

    flat0 = d_grid0.reshape((s_g, n_vox))
    flat1 = d_grid.reshape((s_g, n_vox))
    nb_l = _gather_rows(n_base, bp.lig_idx, xp=xp)[:, None]
    nb_b = _gather_rows(n_base, bp.bind_idx, xp=xp)[:, None]
    d_l0 = _gather_rows(flat0, bp.lig_idx, xp=xp)
    d_l1 = _gather_rows(flat1, bp.lig_idx, xp=xp)
    d_b0 = _gather_rows(flat0, bp.bind_idx, xp=xp)
    d_b1 = _gather_rows(flat1, bp.bind_idx, xp=xp)
    dn_l = d_l1 - d_l0
    dn_b = d_b1 - d_b0
    n_l0 = nb_l + d_l0
    n_b0 = nb_b + d_b0
    n_l1 = nb_l + d_l1
    n_b1 = nb_b + d_b1
    u1_flat, _, _, ok1 = solve_buffered_equilibrium(
        n_l1 / voxel_volume_pL, n_b1 / voxel_volume_pL, bp, xp=xp
    )
    d_sc_v, ok_sc = buffered_speciation_change_increment_pJ(
        u0_flat, u1_flat, n_l0, dn_l, n_b0, dn_b, voxel_volume_pL, temperature_K, bp, xp=xp
    )
    df_sc = compensated_axis_sum(d_sc_v, axis=0, xp=xp)
    mag_sc = xp.sum(xp.abs(d_sc_v))
    ok_all = ok & xp.all(ok1) & xp.all(ok_sc) & xp.isfinite(df_sc) & xp.isfinite(mag_sc)
    return df_ideal + df_sc, mag_ideal + mag_sc, ok_all


def volume_gauge_bridge_diff_increment_pJ(
    n_in_sg_p,
    ds_sg_p,
    sigma_p,
    v_vox,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    active_port_mask=None,
    xp,
):
    """Exact change-scale volume-gauge bridge change per port `[P]` accepting `ds = n_in - n_out`
    directly without bulk `n_in - n_out` subtraction.

    Vanishes bit-for-bit whenever `sigma_p == 1.0` or `ds[:, p] == 0.0`.
    Returns `(d_psi_p [P], mag_p [P], ok [P])`.
    """
    p_cnt = n_in_sg_p.shape[1]
    rt = 1e-3 * R * temperature_K
    b_g = bp.bind_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]

    sig_ok = xp.isfinite(sigma_p) & (sigma_p > 0.0) & (sigma_p <= 1.0)
    ds_ok = xp.all(xp.isfinite(ds_sg_p), axis=0)
    safe_sig = xp.where(sig_ok, sigma_p, 1.0)
    log_sig = xp.where(sig_ok & (sigma_p != 1.0), xp.log(safe_sig), 0.0)

    d_psi = xp.zeros((p_cnt,), dtype=xp.float64)
    mag = xp.zeros((p_cnt,), dtype=xp.float64)
    ok = sig_ok & ds_ok
    port_act = None if active_port_mask is None else xp.asarray(active_port_mask, dtype=bool)

    if u_g > 0:
        ds_u = _gather_rows(ds_sg_p, bp.unheld_idx, xp=xp)
        if port_act is not None:
            ds_u = xp.where(port_act[None, :], ds_u, 0.0)
        d_psi = d_psi + rt * species_sum(ds_u, xp=xp) * log_sig
        mag = mag + rt * species_sum(xp.abs(ds_u), xp=xp) * xp.abs(log_sig)

    if b_g > 0:
        n_l_in = _gather_rows(n_in_sg_p, bp.lig_idx, xp=xp)
        n_b_in = _gather_rows(n_in_sg_p, bp.bind_idx, xp=xp)
        ds_l = _gather_rows(ds_sg_p, bp.lig_idx, xp=xp)
        ds_b = _gather_rows(ds_sg_p, bp.bind_idx, xp=xp)
        n_l_out = n_l_in - ds_l
        n_b_out = n_b_in - ds_b
        buf_changed = (
            (xp.any(ds_l != 0.0, axis=0) | xp.any(ds_b != 0.0, axis=0))
            & (sigma_p != 1.0)
            & sig_ok
            & ds_ok
        )
        if port_act is not None:
            buf_changed = buf_changed & port_act
        pos_in = xp.all(xp.isfinite(n_l_in) & (n_l_in > 0.0), axis=0) & xp.all(
            xp.isfinite(n_b_in) & (n_b_in >= 0.0), axis=0
        )
        pos_out = xp.all(xp.isfinite(n_l_out) & (n_l_out > 0.0), axis=0) & xp.all(
            xp.isfinite(n_b_out) & (n_b_out >= 0.0), axis=0
        )
        v0 = xp.broadcast_to(xp.asarray(v_vox, dtype=xp.float64), (p_cnt,))
        v_eff = safe_sig * v0
        vol_ok = xp.isfinite(v0) & (v0 > 0.0) & xp.isfinite(v_eff) & (v_eff > 0.0)
        safe_v0 = xp.where(vol_ok, v0, 1.0)
        safe_veff = xp.where(vol_ok, v_eff, 1.0)
        buf_valid = buf_changed & pos_in & pos_out & vol_ok
        safe_l_in = xp.where(buf_valid[None, :], n_l_in, 1.0)
        safe_l_out = xp.where(buf_valid[None, :], n_l_out, 1.0)
        safe_b_in = xp.where(buf_valid[None, :], n_b_in, 0.0)
        safe_b_out = xp.where(buf_valid[None, :], n_b_out, 0.0)

        log_veff = xp.log(safe_veff)
        c_eff_ok = (
            xp.all(xp.log(safe_l_in) - log_veff[None, :] < _LOG_EXP_CLIP, axis=0)
            & xp.all(xp.log(safe_l_out) - log_veff[None, :] < _LOG_EXP_CLIP, axis=0)
            & xp.all(
                xp.where(
                    safe_b_in > 0.0,
                    xp.log(xp.where(safe_b_in > 0.0, safe_b_in, 1.0)) - log_veff[None, :],
                    0.0,
                )
                < _LOG_EXP_CLIP,
                axis=0,
            )
            & xp.all(
                xp.where(
                    safe_b_out > 0.0,
                    xp.log(xp.where(safe_b_out > 0.0, safe_b_out, 1.0)) - log_veff[None, :],
                    0.0,
                )
                < _LOG_EXP_CLIP,
                axis=0,
            )
        )
        eval_ok = buf_valid & c_eff_ok
        v0_in = xp.where(eval_ok, safe_v0, 1.0)
        veff_in = xp.where(eval_ok, safe_veff, 1.0)
        l_in_e = xp.where(eval_ok[None, :], safe_l_in, 1.0)
        l_out_e = xp.where(eval_ok[None, :], safe_l_out, 1.0)
        b_in_e = xp.where(eval_ok[None, :], safe_b_in, 0.0)
        b_out_e = xp.where(eval_ok[None, :], safe_b_out, 0.0)
        dnl_e = xp.where(eval_ok[None, :], -ds_l, 0.0)
        dnb_e = xp.where(eval_ok[None, :], -ds_b, 0.0)

        u_in_0, _, _, ok_in0 = solve_buffered_equilibrium(
            l_in_e / v0_in[None, :], b_in_e / v0_in[None, :], bp, xp=xp
        )
        u_out_0, _, _, ok_out0 = solve_buffered_equilibrium(
            l_out_e / v0_in[None, :], b_out_e / v0_in[None, :], bp, xp=xp
        )
        u_in_e, _, _, ok_ine = solve_buffered_equilibrium(
            l_in_e / veff_in[None, :], b_in_e / veff_in[None, :], bp, xp=xp
        )
        u_out_e, _, _, ok_oute = solve_buffered_equilibrium(
            l_out_e / veff_in[None, :], b_out_e / veff_in[None, :], bp, xp=xp
        )
        dsc_0, ok_sc0 = buffered_speciation_change_increment_pJ(
            u_in_0, u_out_0, l_in_e, dnl_e, b_in_e, dnb_e, v0_in, temperature_K, bp, xp=xp
        )
        dsc_e, ok_sce = buffered_speciation_change_increment_pJ(
            u_in_e, u_out_e, l_in_e, dnl_e, b_in_e, dnb_e, veff_in, temperature_K, bp, xp=xp
        )
        ds_buf_sum = species_sum(xp.where(eval_ok[None, :], ds_l, 0.0), xp=xp) + species_sum(
            xp.where(eval_ok[None, :], ds_b, 0.0), xp=xp
        )
        ds_buf_abs = species_sum(xp.abs(xp.where(eval_ok[None, :], ds_l, 0.0)), xp=xp) + species_sum(
            xp.abs(xp.where(eval_ok[None, :], ds_b, 0.0)), xp=xp
        )
        d_psi_b = rt * ds_buf_sum * log_sig + (dsc_e - dsc_0)
        mag_b = rt * ds_buf_abs * xp.abs(log_sig) + xp.abs(dsc_e) + xp.abs(dsc_0)
        ok_b = eval_ok & ok_in0 & ok_out0 & ok_ine & ok_oute & ok_sc0 & ok_sce
        d_psi = d_psi + xp.where(buf_changed, d_psi_b, 0.0)
        mag = mag + xp.where(buf_changed, mag_b, 0.0)
        ok = ok & xp.where(buf_changed, ok_b, True)

    if port_act is not None:
        d_psi = xp.where(port_act, d_psi, 0.0)
        mag = xp.where(port_act, mag, 0.0)
        ok = xp.where(port_act, ok & xp.isfinite(d_psi) & xp.isfinite(mag), True)
        return d_psi, mag, ok
    return d_psi, mag, ok & xp.isfinite(d_psi) & xp.isfinite(mag)


def unstage_ports_buffered_increment(
    d_grid,
    n_base,
    indices,
    weights,
    sigma,
    n_stage_in,
    ds,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    active_port_mask=None,
    volume_ratios=None,
    xp,
):
    """Exact Fractional-Volume Well-Mixed Return for Phase 2b buffered/mixed continuum grids in
    increment form (eliminating bulk n_base subtraction from both buffered and unheld rows).

    Returns `(d_grid_out [S_g, Nz, Ny, Nx], q_stencil_p [P], df_stage_p [P],
    mag_stage_s [S_g], slot_debit_fmol [S_g, P, K], ok_scalar_bool)`.
    """
    b_g = bp.bind_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]
    if b_g == 0:
        return unstage_ports_overlapping_increment(
            d_grid,
            n_base,
            indices,
            weights,
            sigma,
            n_stage_in,
            ds,
            voxel_volume_pL,
            temperature_K,
            active_port_mask=active_port_mask,
            volume_ratios=volume_ratios,
            xp=xp,
        )

    s_g, nz, ny, nx = d_grid.shape
    n_vox = nz * ny * nx
    p_cnt, k_st = indices.shape
    l_g = bp.lig_idx.shape[0]
    s_buf = l_g + b_g
    buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
    rt = 1e-3 * R * temperature_K
    nb_4d = n_base[:, None, None, None]

    idx_ok = xp.all((indices >= 0) & (indices < n_vox))
    w_ok = xp.all(xp.isfinite(weights) & (weights >= 0.0))
    sigma_ok = xp.all(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0))
    grid_in_ok = xp.all(_increment_pos_ok(nb_4d, d_grid, xp=xp))
    port_act = None if active_port_mask is None else xp.asarray(active_port_mask, dtype=bool)
    if port_act is None:
        in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
        ds_fin_ok = xp.all(xp.isfinite(ds))
        n_stage_out = n_stage_in - ds
        out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_ds = xp.where(
            xp.isfinite(ds) & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), ds, 0.0
        )
        safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)
    else:
        act_sp = port_act[None, :]
        in_ok = xp.all(
            xp.where(act_sp, xp.isfinite(n_stage_in) & (n_stage_in > 0.0), xp.isfinite(n_stage_in))
        )
        ds_fin_ok = xp.all(xp.isfinite(ds))
        n_stage_out = xp.where(act_sp, n_stage_in - ds, 0.0)
        out_ok = xp.all(
            xp.where(
                act_sp, xp.isfinite(n_stage_out) & (n_stage_out > 0.0), xp.isfinite(n_stage_out)
            )
        )

        safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
        safe_w = xp.where(port_act[:, None] & xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
        safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
        safe_in = xp.where(act_sp & xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
        safe_ds = xp.where(
            act_sp & xp.isfinite(ds) & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), ds, 0.0
        )
        safe_out = xp.where(
            act_sp & xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0
        )

    if volume_ratios is None:
        rho_ok = xp.asarray(True)
        s_scale = safe_sigma
    else:
        rho = xp.asarray(volume_ratios, dtype=xp.float64)
        rho_ok = xp.all(xp.isfinite(rho) & (rho > 0.0))
        safe_rho = xp.where(xp.isfinite(rho) & (rho > 0.0), rho, 1.0)
        s_scale = safe_sigma * safe_rho

    active_w_pk = safe_w > 0.0
    w_tilde_pk = s_scale[:, None] * safe_w
    v_eff = s_scale * voxel_volume_pL

    # -------------------- 1. Buffered closure species --------------------
    flat_d_all = d_grid.reshape((s_g, n_vox))
    flat_d_buf = _gather_rows(flat_d_all, buf_idx, xp=xp)
    nb_buf = _gather_rows(n_base, buf_idx, xp=xp)
    flat_n_buf = nb_buf[:, None] + flat_d_buf
    safe_flat_n_buf = xp.where(xp.isfinite(flat_n_buf) & (flat_n_buf > 0.0), flat_n_buf, 1.0)
    n_in_buf = _gather_rows(safe_in, buf_idx, xp=xp)
    ds_buf = _gather_rows(safe_ds, buf_idx, xp=xp)
    n_out_buf = _gather_rows(safe_out, buf_idx, xp=xp)
    if port_act is not None:
        fallback_buf = (v_eff[None, :] / voxel_volume_pL) * safe_flat_n_buf[:, :1]
        n_in_buf = xp.where(port_act[None, :], n_in_buf, fallback_buf)
        n_out_buf = xp.where(port_act[None, :], n_out_buf, fallback_buf)
        ds_buf = xp.where(port_act[None, :], ds_buf, 0.0)
    port_buf_active = xp.any(ds_buf != 0.0, axis=0)
    if port_act is not None:
        port_buf_active = port_buf_active & port_act
    any_buf_active = xp.any(port_buf_active)

    _, x_vox0, forms_vox0, ok_vox0 = solve_buffered_equilibrium(
        safe_flat_n_buf[:l_g] / voxel_volume_pL,
        safe_flat_n_buf[l_g:] / voxel_volume_pL,
        bp,
        xp=xp,
    )
    u_in, x_in, forms_in, ok_in_eq = solve_buffered_equilibrium(
        n_in_buf[:l_g] / v_eff[None, :],
        n_in_buf[l_g:] / v_eff[None, :],
        bp,
        xp=xp,
    )
    u_out, x_out, forms_out, ok_out_eq = solve_buffered_equilibrium(
        n_out_buf[:l_g] / v_eff[None, :],
        n_out_buf[l_g:] / v_eff[None, :],
        bp,
        xp=xp,
    )

    df_ideal_buf_sp = xp.where(
        ds_buf != 0.0,
        ideal_dF_anchor_change_pJ(n_in_buf, -ds_buf, v_eff[None, :], temperature_K, xp=xp),
        0.0,
    )
    mag_ideal_buf_sp = xp.where(
        ds_buf != 0.0,
        ideal_dF_anchor_change_magnitude_pJ(n_in_buf, -ds_buf, v_eff[None, :], temperature_K, xp=xp),
        0.0,
    )
    d_sc_stage_p, ok_sc_stage = buffered_speciation_change_increment_pJ(
        u_in,
        u_out,
        n_in_buf[:l_g],
        -ds_buf[:l_g],
        n_in_buf[l_g:],
        -ds_buf[l_g:],
        v_eff,
        temperature_K,
        bp,
        xp=xp,
    )
    if port_act is not None:
        d_sc_stage_p = xp.where(port_buf_active, d_sc_stage_p, 0.0)
        ok_in_eq = xp.where(port_act, ok_in_eq, True)
        ok_out_eq = xp.where(port_act, ok_out_eq, True)
        ok_sc_stage = xp.where(port_buf_active, ok_sc_stage, True)
    df_stage_buf_p = xp.where(port_buf_active, species_sum(df_ideal_buf_sp, xp=xp) + d_sc_stage_p, 0.0)

    x_v0_pk = x_vox0[:, safe_idx]
    f_v0_pk = forms_vox0[:, :, safe_idx]
    phi_pre_pk = speciation_divergence_total(
        x_v0_pk, f_v0_pk, x_in[:, :, None], forms_in[:, :, :, None], bp, xp=xp
    )
    q_pre_buf_p = xp.where(
        port_buf_active,
        rt * v_eff * xp.sum(xp.where(active_w_pk, safe_w * phi_pre_pk, 0.0), axis=1),
        0.0,
    )

    # Exact cancellation-free fractional-volume two-word slot updates:
    # shallow: -(w_tilde * (d_0 - d_samp) + w * ds); deep: two_sum(w * n_out, -(w_tilde * N_0))
    safe_flat_d_buf = xp.where(xp.isfinite(flat_d_buf), flat_d_buf, 0.0)
    d0_buf_pk = safe_flat_d_buf[:, safe_idx]  # [S_buf, P, K]
    safe_n0_buf_pk = safe_flat_n_buf[:, safe_idx]  # [S_buf, P, K]
    d_port_hi = xp.where(port_buf_active[None, :], -ds_buf, 0.0)
    d_port_lo = xp.zeros_like(d_port_hi)
    slot_act_mask = port_buf_active[None, :, None] & active_w_pk[None, :, :]
    if k_st == 1:
        delta_buf_hi = xp.where(slot_act_mask, d_port_hi[:, :, None], 0.0)
        delta_buf_lo = xp.zeros_like(delta_buf_hi)
    else:
        d_samp_buf = xp.sum(safe_w[None, :, :] * d0_buf_pk, axis=2)  # [S_buf, P]
        piv = xp.argmax(safe_w, axis=1)
        is_piv = xp.arange(k_st)[None, :] == piv[:, None]
        np_mask = slot_act_mask & (~is_piv[None, :, :])
        deep_buf = n_out_buf[:, :, None] < 0.5 * n_in_buf[:, :, None]
        sh_hi = -(
            _barrier(w_tilde_pk[None, :, :] * (d0_buf_pk - d_samp_buf[:, :, None]), xp)
            + _barrier(safe_w[None, :, :] * ds_buf[:, :, None], xp)
        )
        deep_hi, deep_lo = _two_sum_safe(
            safe_w[None, :, :] * n_out_buf[:, :, None],
            -(w_tilde_pk[None, :, :] * safe_n0_buf_pk),
            xp=xp,
        )
        np_hi = xp.where(np_mask, xp.where(deep_buf, deep_hi, sh_hi), 0.0)
        np_lo = xp.where(np_mask, xp.where(deep_buf, deep_lo, 0.0), 0.0)
        other_hi, other_lo = _pair_sum_last_axis(np_hi, np_lo, xp=xp)
        piv_hi, piv_lo = _pair_add_safe(
            (d_port_hi[:, :, None], d_port_lo[:, :, None]),
            (-other_hi, -other_lo),
            xp=xp,
        )
        delta_buf_hi = xp.where(
            slot_act_mask, xp.where(is_piv[None, :, :], piv_hi, np_hi), 0.0
        )
        delta_buf_lo = xp.where(
            slot_act_mask, xp.where(is_piv[None, :, :], piv_lo, np_lo), 0.0
        )
    slot_debit_buf = xp.where(slot_act_mask & (delta_buf_hi != 0.0), -delta_buf_hi, 0.0)

    delta_buf_hi_flat = delta_buf_hi.reshape((s_buf, p_cnt * k_st))
    delta_buf_lo_flat = delta_buf_lo.reshape((s_buf, p_cnt * k_st))
    w_act_pk = xp.where(port_buf_active[:, None] & active_w_pk, w_tilde_pk, 0.0)
    w_act_flat = w_act_pk.reshape((1, p_cnt * k_st))
    idx_flat = safe_idx.reshape(-1)
    ones_vox_1 = xp.ones((1, n_vox), dtype=xp.float64)
    if xp is np:
        if bool(any_buf_active):
            d_buf_hi, d_buf_lo = _canonical_split_scatter_add_batched(
                safe_flat_d_buf, idx_flat, delta_buf_hi_flat, delta_buf_lo_flat, xp=np
            )
            flat_d_buf_new = d_buf_hi + d_buf_lo
            w_act_vox = _canonical_scatter_add_1d(n_vox, idx_flat, w_act_pk.reshape(-1), xp=np)
            w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
                ones_vox_1, idx_flat, -w_act_flat, xp=np
            )
            w_rem_exact = (w_rem_hi + w_rem_lo)[0]
        else:
            w_act_vox = np.zeros((n_vox,), dtype=np.float64)
            w_rem_exact = np.ones((n_vox,), dtype=np.float64)
            flat_d_buf_new = safe_flat_d_buf.copy()
    else:
        d_buf_hi, d_buf_lo = _canonical_split_scatter_add_batched(
            safe_flat_d_buf, idx_flat, delta_buf_hi_flat, delta_buf_lo_flat, xp=xp
        )
        w_act_vox_raw = _canonical_scatter_add_1d(n_vox, idx_flat, w_act_pk.reshape(-1), xp=xp)
        w_rem_hi, w_rem_lo = _canonical_pair_scatter_add_batched(
            ones_vox_1, idx_flat, -w_act_flat, xp=xp
        )
        flat_d_buf_new = xp.where(
            any_buf_active, _barrier(d_buf_hi + d_buf_lo, xp), safe_flat_d_buf
        )
        w_act_vox = xp.where(any_buf_active, w_act_vox_raw, xp.zeros((n_vox,), dtype=xp.float64))
        w_rem_exact = xp.where(
            any_buf_active,
            _barrier(w_rem_hi + w_rem_lo, xp)[0],
            xp.ones((n_vox,), dtype=xp.float64),
        )

    part_ok = xp.all(
        xp.isfinite(w_act_vox)
        & xp.isfinite(w_rem_exact)
        & (w_rem_exact >= -PARTITION_SLACK_ULPS * np.finfo(float).eps)
    )
    flat_n_buf_new = nb_buf[:, None] + flat_d_buf_new
    buf_pos_ok = xp.all(_increment_pos_ok(nb_buf[:l_g, None], flat_d_buf_new[:l_g], xp=xp)) & xp.all(
        xp.isfinite(flat_d_buf_new[l_g:])
        & xp.isfinite(flat_n_buf_new[l_g:])
        & (flat_n_buf_new[l_g:] >= 0.0)
    )
    safe_flat_n_buf_new = xp.where(
        xp.isfinite(flat_n_buf_new) & (flat_n_buf_new > 0.0), flat_n_buf_new, 1.0
    )
    _, x_vox1, forms_vox1, ok_vox1 = solve_buffered_equilibrium(
        safe_flat_n_buf_new[:l_g] / voxel_volume_pL,
        xp.where(
            xp.isfinite(flat_n_buf_new[l_g:]) & (flat_n_buf_new[l_g:] >= 0.0),
            flat_n_buf_new[l_g:],
            0.0,
        )
        / voxel_volume_pL,
        bp,
        xp=xp,
    )

    x_v1_pk = x_vox1[:, safe_idx]
    f_v1_pk = forms_vox1[:, :, safe_idx]
    phi_ret_port_pk = speciation_divergence_total(
        x_out[:, :, None], forms_out[:, :, :, None], x_v1_pk, f_v1_pk, bp, xp=xp
    )
    q_ret_port_buf_p = xp.where(
        port_buf_active,
        rt * voxel_volume_pL * xp.sum(xp.where(active_w_pk, w_tilde_pk * phi_ret_port_pk, 0.0), axis=1),
        0.0,
    )

    act_vox = w_act_vox > 0.0
    w_rem_vox = xp.maximum(0.0, w_rem_exact)
    safe_w_act_vox = xp.where(act_vox, w_act_vox, 1.0)
    phi_rem_vox = speciation_divergence_total(x_vox0, forms_vox0, x_vox1, forms_vox1, bp, xp=xp)
    q_rem_vox = xp.where(
        act_vox & (w_rem_vox > 0.0),
        rt * voxel_volume_pL * w_rem_vox * phi_rem_vox,
        0.0,
    )
    share_pk = xp.where(
        port_buf_active[:, None] & active_w_pk,
        w_act_pk / safe_w_act_vox[safe_idx],
        0.0,
    )
    q_ret_rem_buf_p = xp.sum(share_pk * q_rem_vox[safe_idx], axis=1)
    q_stencil_buf_p = xp.where(
        port_buf_active, q_pre_buf_p + q_ret_port_buf_p + q_ret_rem_buf_p, 0.0
    )

    flat_d_new_all = _place_rows(flat_d_all, buf_idx, flat_d_buf_new, xp=xp)
    slot_debit_all = _place_rows(
        xp.zeros((s_g, p_cnt, k_st), dtype=xp.float64), buf_idx, slot_debit_buf, xp=xp
    )
    q_stencil_p = q_stencil_buf_p
    df_stage_p = df_stage_buf_p

    mag_buf_sp = mag_ideal_buf_sp.copy() if xp is np else mag_ideal_buf_sp
    mag_buf_s = xp.sum(xp.sort(mag_buf_sp, axis=1), axis=1)
    extra_buf_mag = xp.sum(xp.sort(xp.abs(d_sc_stage_p) + xp.abs(q_stencil_buf_p)))
    mag_stage_s = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, mag_buf_s, xp=xp)
    if xp is np:
        mag_stage_s[int(bp.lig_idx[0])] += float(extra_buf_mag)
    else:
        mag_stage_s = mag_stage_s.at[bp.lig_idx[0]].add(extra_buf_mag)

    # -------------------- 2. Unheld species via increment-form Law A* --------------------
    ok_unheld = xp.asarray(True)
    if u_g > 0:
        d_u = _gather_rows(d_grid, bp.unheld_idx, xp=xp)
        nb_u = _gather_rows(n_base, bp.unheld_idx, xp=xp)
        nin_u = _gather_rows(n_stage_in, bp.unheld_idx, xp=xp)
        ds_u = _gather_rows(ds, bp.unheld_idx, xp=xp)
        du_new, qu_p, dfu_p, magu_u, sdu, ok_unheld = unstage_ports_overlapping_increment(
            d_u,
            nb_u,
            indices,
            weights,
            sigma,
            nin_u,
            ds_u,
            voxel_volume_pL,
            temperature_K,
            active_port_mask=active_port_mask,
            volume_ratios=volume_ratios,
            xp=xp,
        )
        flat_d_new_all = _place_rows(
            flat_d_new_all, bp.unheld_idx, du_new.reshape((u_g, n_vox)), xp=xp
        )
        slot_debit_all = _place_rows(slot_debit_all, bp.unheld_idx, sdu, xp=xp)
        q_stencil_p = q_stencil_p + qu_p
        df_stage_p = df_stage_p + dfu_p
        mag_stage_s = _place_rows(mag_stage_s, bp.unheld_idx, magu_u, xp=xp)

    d_grid_new = flat_d_new_all.reshape((s_g, nz, ny, nx))
    ok = (
        idx_ok
        & w_ok
        & sigma_ok
        & grid_in_ok
        & in_ok
        & ds_fin_ok
        & out_ok
        & part_ok
        & buf_pos_ok
        & xp.all(ok_vox0)
        & xp.all(ok_in_eq)
        & xp.all(ok_out_eq)
        & xp.all(ok_sc_stage)
        & xp.all(ok_vox1)
        & xp.all(xp.isfinite(q_stencil_buf_p) & (q_stencil_buf_p >= -HEAT_FLOOR_PJ))
        & xp.all(xp.isfinite(df_stage_buf_p))
        & xp.all(
            xp.isfinite(delta_buf_hi)
            & xp.isfinite(delta_buf_lo)
            & xp.isfinite(slot_debit_buf)
        )
        & xp.all(_increment_pos_ok(nb_4d, d_grid_new, xp=xp))
        & ok_unheld
    )
    if volume_ratios is not None:
        ok = ok & rho_ok
    d_grid_out = xp.where(ok, d_grid_new, d_grid)
    slot_debit_out = xp.where(ok, slot_debit_all, 0.0)
    return d_grid_out, q_stencil_p, df_stage_p, mag_stage_s, slot_debit_out, ok


def _be_1d_facilitated_monoprotic_increment(
    d_star_buf,
    nb_buf,
    x_star,
    forms_star,
    r_h,
    r_b,
    bc_low,
    bc_high,
    x_bc_l,
    x_bc_h,
    forms_bc_l,
    forms_bc_h,
    cp_b,
    inv_d_b,
    sm_z_b,
    sm_v0_b,
    sm_vn_b,
    sm_inv_denom_b,
    sub_neg_b,
    dn_bc_b_l,
    dn_bc_b_h,
    k_mM,
    voxel_volume_pL,
    *,
    return_face_flux: bool = False,
    xp,
):
    """Exact Backward-Euler facilitated monoprotic 1D solve in increment form: linear Thomas/SM
    for buffer total increments `d1_b` directly from `d_star_buf[1:]`, damped log-space M-matrix
    Newton for free proton `h^(1)`, and D266 single-expression face-flux reconstruction directly
    onto increments."""
    b_g = k_mM.shape[0]
    b1, b2, n = d_star_buf.shape[1], d_star_buf.shape[2], d_star_buf.shape[3]
    v_vox = voxel_volume_pL

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET
    r_b_4 = r_b[:, None, None, None]
    r_bc_bl = xp.where(has_dir_low, 2.0 * r_b_4, 0.0)
    r_bc_bh = xp.where(has_dir_high, 2.0 * r_b_4, 0.0)
    d_bc_bl = dn_bc_b_l[:, None, None, None]
    d_bc_bh = dn_bc_b_h[:, None, None, None]

    # 1. Exact linear 1D Thomas/SM solve for buffer total increments d1_b
    d_star_b = d_star_buf[1:]
    rhs_bl = xp.where(has_dir_low, r_bc_bl * d_bc_bl, 0.0)
    rhs_bh = xp.where(has_dir_high, r_bc_bh * d_bc_bh, 0.0)
    if n == 1:
        rhs_b = d_star_b + rhs_bl + rhs_bh
    else:
        idx_line = xp.arange(n)[None, None, None, :]
        rhs_b = (
            d_star_b
            + xp.where(idx_line == 0, rhs_bl, 0.0)
            + xp.where(idx_line == (n - 1), rhs_bh, 0.0)
        )
    yb = thomas_solve_last_axis(rhs_b, cp_b, inv_d_b, sub_neg_b, xp=xp)
    if n >= 3:
        v_dot_yb = sm_v0_b[:, None, None] * yb[..., 0] + sm_vn_b[:, None, None] * yb[..., -1]
        corr_b = (v_dot_yb * sm_inv_denom_b[:, None, None])[..., None] * sm_z_b[:, None, None, :]
        d1_b = xp.where(is_periodic, yb - corr_b, yb)
    else:
        d1_b = yb
    nb_b_4 = nb_buf[1:, None, None, None]
    arr1_b = nb_b_4 + d1_b
    b1_mM = arr1_b / v_vox
    b1_ok = xp.all(xp.isfinite(d1_b) & xp.isfinite(b1_mM) & (b1_mM >= 0.0))
    safe_b1 = xp.where(xp.isfinite(b1_mM) & (b1_mM >= 0.0), b1_mM, 0.0)

    # 2. Strictly monotone 1D tridiagonal M-matrix damped log-space Newton for free proton h^(1)
    h_star_tot = (nb_buf[0] + d_star_buf[0]) / v_vox
    h_bc_l = x_bc_l[0]
    h_bc_h = x_bc_h[0]
    a_bc_l = forms_bc_l[:, 1]
    a_bc_h = forms_bc_h[:, 1]

    in_ok = (
        b1_ok
        & xp.isfinite(r_h)
        & (r_h >= 0.0)
        & (r_h <= 1e150)
        & xp.all(xp.isfinite(r_b) & (r_b >= 0.0) & (r_b <= 1e150))
        & xp.all(xp.isfinite(h_star_tot) & (xp.abs(h_star_tot) <= 1e150))
        & xp.all(safe_b1 <= 1e150)
        & xp.isfinite(h_bc_l)
        & xp.isfinite(h_bc_h)
        & (xp.abs(h_bc_l) <= 1e150)
        & (xp.abs(h_bc_h) <= 1e150)
    )
    safe_r_h = xp.where(in_ok, r_h, 0.0)
    safe_r_b = xp.where(in_ok, r_b, 0.0)
    safe_r_b_4 = safe_r_b[:, None, None, None]
    safe_b1_n = xp.where(in_ok, safe_b1, 0.0)
    safe_h_star = xp.where(in_ok, h_star_tot, 1.0)
    safe_r_bc_hl = xp.where(has_dir_low, 2.0 * safe_r_h, 0.0)
    safe_r_bc_hh = xp.where(has_dir_high, 2.0 * safe_r_h, 0.0)
    safe_r_bc_bl = xp.where(has_dir_low, 2.0 * safe_r_b, 0.0)
    safe_r_bc_bh = xp.where(has_dir_high, 2.0 * safe_r_b, 0.0)

    b_bc_0 = safe_r_bc_hl * xp.where(in_ok, h_bc_l, 0.0) + xp.sum(
        xp.where(has_dir_low & in_ok, 2.0 * safe_r_b * a_bc_l, 0.0)
    )
    b_bc_n = safe_r_bc_hh * xp.where(in_ok, h_bc_h, 0.0) + xp.sum(
        xp.where(has_dir_high & in_ok, 2.0 * safe_r_b * a_bc_h, 0.0)
    )
    if n == 1:
        rhs_h = safe_h_star + b_bc_0 + b_bc_n
        deg = xp.broadcast_to(
            (xp.where(has_dir_low, 2.0, 0.0) + xp.where(has_dir_high, 2.0, 0.0))[None, None, None],
            (b1, b2, 1),
        )
    else:
        idx_3 = xp.arange(n)[None, None, :]
        rhs_h = safe_h_star + xp.where(idx_3 == 0, b_bc_0, 0.0) + xp.where(idx_3 == (n - 1), b_bc_n, 0.0)
        deg_0 = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_low, 2.0, 0.0))
        deg_n = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_high, 2.0, 0.0))
        deg = xp.where(idx_3 == 0, deg_0, xp.where(idx_3 == (n - 1), deg_n, 2.0))
        deg = xp.broadcast_to(deg, (b1, b2, n))

    k_4 = k_mM[:, None, None, None]
    u_hi_cap = 300.0

    def _lap_apply(val, r_val):
        if n == 1:
            return (1.0 + deg * r_val) * val
        flux_int = r_val * (val[..., :-1] - val[..., 1:])
        flux_wrap = xp.where(is_periodic, r_val * (val[..., -1:] - val[..., :1]), 0.0)
        d0 = flux_int[..., :1] - flux_wrap + xp.where(has_dir_low, 2.0 * r_val * val[..., :1], 0.0)
        dn = -flux_int[..., -1:] + flux_wrap + xp.where(has_dir_high, 2.0 * r_val * val[..., -1:], 0.0)
        if n == 2:
            diff_term = xp.concatenate((d0, dn), axis=-1)
        else:
            d_mid = flux_int[..., 1:] - flux_int[..., :-1]
            diff_term = xp.concatenate((d0, d_mid, dn), axis=-1)
        return val + diff_term

    def _residual_and_scale(u_val):
        u_c = xp.clip(u_val, -_LOG_EXP_CLIP, u_hi_cap)
        h = xp.exp(u_c)
        a_k = safe_b1_n * (h[None, ...] / (h[None, ...] + k_4))
        lhs = _lap_apply(h, safe_r_h) + xp.sum(_lap_apply(a_k, safe_r_b_4), axis=0)
        res = lhs - rhs_h
        scale = xp.maximum(h + xp.sum(a_k, axis=0) + xp.abs(rhs_h), 1e-300)
        return res, scale, h

    def _newton_iter(_, u_cur):
        res, scale, h = _residual_and_scale(u_cur)
        rel_norm = xp.max(xp.abs(res) / scale, axis=-1)
        done = rel_norm <= 1e-15

        denom_k = h[None, ...] + k_4
        s_k = safe_b1_n * (k_4 / denom_k) * (h[None, ...] / denom_k)
        c_j = h + xp.sum(s_k, axis=0)
        lam_j = safe_r_h * h + xp.sum(safe_r_b_4 * s_k, axis=0)
        diag = c_j + deg * lam_j
        if n == 1:
            du_raw = -res / xp.where(diag > 0.0, diag, 1.0)
        elif n == 2:
            c_off = xp.where(is_periodic, 2.0, 1.0)
            sub = -c_off * lam_j[..., :1]
            sup = -c_off * lam_j[..., 1:]
            du_raw = _thomas_solve_varying_last_axis(sub, diag, sup, -res, xp=xp)
        else:
            sub = -lam_j[..., :-1]
            sup = -lam_j[..., 1:]
            c0n = xp.where(is_periodic, -lam_j[..., -1], 0.0)
            cn0 = xp.where(is_periodic, -lam_j[..., 0], 0.0)
            du_raw = _cyclic_tridiag_solve_last_axis(sub, diag, sup, c0n, cn0, -res, is_periodic, xp=xp)

        du_raw = xp.where(done[..., None] | (~xp.isfinite(du_raw)), 0.0, du_raw)
        du_max = xp.max(xp.abs(du_raw), axis=-1, keepdims=True)
        cap = FACILITATED_STEP_CAP / xp.maximum(du_max, FACILITATED_STEP_CAP)
        du = cap * du_raw

        chosen = xp.zeros((b1, b2), dtype=xp.float64)
        found = done
        if xp is np:
            for step_t in FACILITATED_LINE_LADDER:
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, u_hi_cap)
                r_try, sc_try, _ = _residual_and_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=-1)
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm)
                    | ((step_t == 1.0) & (du_max[..., 0] <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~found)
                chosen = xp.where(accept, step_t, chosen)
                found = found | accept
        else:
            import jax

            ladder = xp.asarray(FACILITATED_LINE_LADDER, dtype=xp.float64)

            def _ls_body(j, carry):
                ch, fd = carry
                step_t = ladder[j]
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, u_hi_cap)
                r_try, sc_try, _ = _residual_and_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=-1)
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm)
                    | ((j == 0) & (du_max[..., 0] <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~fd)
                return (xp.where(accept, step_t, ch), fd | accept)

            chosen, found = jax.lax.fori_loop(
                0, len(FACILITATED_LINE_LADDER), _ls_body, (chosen, found)
            )
        chosen = xp.where(found, chosen, FACILITATED_LINE_LADDER[-1])
        return xp.where(
            done[..., None], u_cur, xp.clip(u_cur + chosen[..., None] * du, -_LOG_EXP_CLIP, u_hi_cap)
        )

    u0 = xp.clip(
        xp.log(xp.where(xp.isfinite(x_star[0]) & (x_star[0] > 0.0), x_star[0], 1.0)),
        -_LOG_EXP_CLIP,
        u_hi_cap,
    )
    if xp is np:
        u1 = u0
        for i in range(FACILITATED_NEWTON_STEPS):
            u1 = _newton_iter(i, u1)
    else:
        import jax

        u1 = jax.lax.fori_loop(0, FACILITATED_NEWTON_STEPS, _newton_iter, u0)

    res_fin, scale_fin, h1 = _residual_and_scale(u1)
    newton_ok = (
        in_ok
        & xp.all(xp.isfinite(u1) & (u1 < (u_hi_cap - 1.0)) & xp.isfinite(h1) & (h1 > 0.0))
        & xp.all(xp.isfinite(res_fin) & (xp.abs(res_fin) <= FACILITATED_RESIDUAL_RTOL * scale_fin))
    )

    # 3. Speciation at (h1, B1) and D266 single-expression face-flux reconstruction onto increments
    denom1 = h1[None, ...] + k_4
    a1 = safe_b1_n * (h1[None, ...] / denom1)
    b1_base = safe_b1_n * (k_4 / denom1)
    forms1 = xp.stack((b1_base, a1), axis=1)
    x1 = h1[None, ...]

    m_low_h = xp.where(has_dir_low, safe_r_bc_hl * v_vox * (h_bc_l - h1[..., :1]), 0.0)
    m_high_h = xp.where(has_dir_high, safe_r_bc_hh * v_vox * (h_bc_h - h1[..., -1:]), 0.0)
    m_low_a = xp.where(
        has_dir_low,
        safe_r_bc_bl[:, None, None, None] * v_vox * (a_bc_l[:, None, None, None] - a1[..., :1]),
        0.0,
    )
    m_high_a = xp.where(
        has_dir_high,
        safe_r_bc_bh[:, None, None, None] * v_vox * (a_bc_h[:, None, None, None] - a1[..., -1:]),
        0.0,
    )
    b_bc_l = forms_bc_l[:, 0]
    b_bc_h = forms_bc_h[:, 0]
    m_low_b = xp.where(
        has_dir_low,
        safe_r_bc_bl[:, None, None, None] * v_vox * (b_bc_l[:, None, None, None] - b1_base[..., :1]),
        0.0,
    )
    m_high_b = xp.where(
        has_dir_high,
        safe_r_bc_bh[:, None, None, None] * v_vox * (b_bc_h[:, None, None, None] - b1_base[..., -1:]),
        0.0,
    )

    if n == 1:
        m_int_h = xp.zeros((b1, b2, 1), dtype=xp.float64)
        m_wrap_h = xp.zeros_like(m_low_h)
        m_int_a = xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_a = xp.zeros_like(m_low_a)
        m_int_b = xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_b = xp.zeros_like(m_low_b)
    else:
        m_int_h = safe_r_h * v_vox * (h1[..., :-1] - h1[..., 1:])
        m_wrap_h = xp.where(is_periodic, safe_r_h * v_vox * (h1[..., -1:] - h1[..., :1]), 0.0)
        m_int_a = safe_r_b_4 * v_vox * (a1[..., :-1] - a1[..., 1:])
        m_wrap_a = xp.where(is_periodic, safe_r_b_4 * v_vox * (a1[..., -1:] - a1[..., :1]), 0.0)
        m_int_b = safe_r_b_4 * v_vox * (b1_base[..., :-1] - b1_base[..., 1:])
        m_wrap_b = xp.where(
            is_periodic, safe_r_b_4 * v_vox * (b1_base[..., -1:] - b1_base[..., :1]), 0.0
        )

    m_int_H = m_int_h + xp.sum(m_int_a, axis=0)
    m_wrap_H = m_wrap_h + xp.sum(m_wrap_a, axis=0)
    m_low_H = m_low_h + xp.sum(m_low_a, axis=0)
    m_high_H = m_high_h + xp.sum(m_high_a, axis=0)

    # Preserve exact mu_b rate-heat coupling against q_rate_a + q_rate_b
    m_int_B = m_int_a + m_int_b
    m_wrap_B = m_wrap_a + m_wrap_b
    m_low_B = m_low_a + m_low_b
    m_high_B = m_high_a + m_high_b

    d_new_H = d_star_buf[0] + _divergence_1d(m_int_H, m_wrap_H, m_low_H, m_high_H, n, xp=xp)
    d_new_B = d_star_buf[1:] + _divergence_1d(m_int_B, m_wrap_B, m_low_B, m_high_B, n, xp=xp)
    d_new_buf = xp.concatenate((d_new_H[None, ...], d_new_B), axis=0)
    m_low_be = xp.concatenate((m_low_H[None, ...], m_low_B), axis=0)
    m_high_be = xp.concatenate((m_high_H[None, ...], m_high_B), axis=0)

    arr_new_H = nb_buf[0] + d_new_H
    h1_tot_check = (h1 + xp.sum(a1, axis=0)) * v_vox
    recon_h_ok = xp.all(
        xp.abs(arr_new_H - h1_tot_check)
        <= xp.maximum(FACILITATED_RESIDUAL_RTOL * xp.maximum(xp.abs(h1_tot_check), 1e-300), 1e-300)
    )
    recon_b_err = xp.max(xp.abs(d_new_B - d1_b))
    recon_b_scale = xp.maximum(xp.max(xp.abs(arr1_b)), 1e-300)
    recon_b_ok = recon_b_err <= THOMAS_RECON_ULPS * np.finfo(float).eps * recon_b_scale

    q_rate_l = _species_be_rate_heat_m(
        x1, xp.asarray([safe_r_h], dtype=xp.float64), bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp
    )
    q_rate_a = _species_be_rate_heat_m(a1, safe_r_b, bc_low, bc_high, a_bc_l, a_bc_h, v_vox, xp=xp)
    q_rate_b = _species_be_rate_heat_m(b1_base, safe_r_b, bc_low, bc_high, b_bc_l, b_bc_h, v_vox, xp=xp)
    q_breg_l = v_vox * xp.sum(_c_dst_phi_ratio(x_star, x1, xp=xp), axis=(1, 2, 3))
    q_breg_b = v_vox * xp.sum(_c_dst_phi_ratio(forms_star, forms1, xp=xp), axis=(1, 2, 3, 4))
    q_be_l = q_rate_l + q_breg_l
    q_be_b = q_rate_a + q_rate_b + q_breg_b

    arr_new_B = nb_b_4 + d_new_B
    pos_ok = xp.all(_increment_pos_ok(nb_buf[0], d_new_H, xp=xp)) & xp.all(
        xp.isfinite(d_new_B) & xp.isfinite(arr_new_B) & (arr_new_B >= 0.0)
    )
    ok = in_ok & b1_ok & newton_ok & recon_h_ok & recon_b_ok & pos_ok
    if return_face_flux:
        m_int_be = xp.concatenate((m_int_H[None, ...], m_int_B), axis=0)
        m_wrap_be = xp.concatenate((m_wrap_H[None, ...], m_wrap_B), axis=0)
        f_be = _assemble_face_flux_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        return d_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, ok, f_be
    return d_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, ok


def _be_1d_immobile_general_increment(
    d_star_buf,
    nb_buf,
    u_star,
    x_star,
    forms_star,
    r_l,
    bc_low,
    bc_high,
    x_bc_l,
    x_bc_h,
    bp: BufferedClosureParams,
    voxel_volume_pL,
    *,
    return_face_flux: bool = False,
    xp,
):
    """Exact Backward-Euler 1D solve in increment form for general `cells.binding.rapid_binding@1`
    with immobile binders (D_B = 0)."""
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    b1, b2, n = d_star_buf.shape[1], d_star_buf.shape[2], d_star_buf.shape[3]
    b_lines = b1 * b2
    v_vox = voxel_volume_pL

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET

    nb_l = nb_buf[:l_g, None, None, None]
    nb_b = nb_buf[l_g:, None, None, None]
    t_l_star = (nb_l + d_star_buf[:l_g]).reshape((l_g, b_lines, n)) / v_vox
    t_b_fixed = (nb_b + d_star_buf[l_g:]).reshape((b_g, b_lines, n)) / v_vox
    safe_tb = xp.where(xp.isfinite(t_b_fixed) & (t_b_fixed >= 0.0), t_b_fixed, 0.0)

    r_l_3 = r_l[:, None, None]
    r_bc_ll = xp.where(has_dir_low, 2.0 * r_l, 0.0)
    r_bc_lh = xp.where(has_dir_high, 2.0 * r_l, 0.0)
    b_bc_0 = (r_bc_ll * x_bc_l)[:, None, None]
    b_bc_n = (r_bc_lh * x_bc_h)[:, None, None]

    if n == 1:
        rhs_l = t_l_star + b_bc_0 + b_bc_n
        deg = xp.broadcast_to(
            (xp.where(has_dir_low, 2.0, 0.0) + xp.where(has_dir_high, 2.0, 0.0))[None, None],
            (b_lines, 1),
        )
    else:
        idx_n = xp.arange(n)[None, :]
        rhs_l = (
            t_l_star
            + xp.where(idx_n[None, :, :] == 0, b_bc_0, 0.0)
            + xp.where(idx_n[None, :, :] == (n - 1), b_bc_n, 0.0)
        )
        deg_0 = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_low, 2.0, 0.0))
        deg_n = xp.where(is_periodic, 2.0, 1.0 + xp.where(has_dir_high, 2.0, 0.0))
        deg = xp.broadcast_to(
            xp.where(idx_n == 0, deg_0, xp.where(idx_n == (n - 1), deg_n, 2.0)),
            (b_lines, n),
        )

    held_all = xp.ones((l_g, b_lines, n), dtype=bool)
    eye_l = xp.eye(l_g, dtype=xp.float64)

    def _lap_l(x_val):
        if n == 1:
            return (1.0 + deg[None, :, :] * r_l_3) * x_val
        f_int = r_l_3 * (x_val[..., :-1] - x_val[..., 1:])
        f_wrap = xp.where(is_periodic, r_l_3 * (x_val[..., -1:] - x_val[..., :1]), 0.0)
        d0 = f_int[..., :1] - f_wrap + xp.where(has_dir_low, 2.0 * r_l_3 * x_val[..., :1], 0.0)
        dn = -f_int[..., -1:] + f_wrap + xp.where(has_dir_high, 2.0 * r_l_3 * x_val[..., -1:], 0.0)
        if n == 2:
            dt = xp.concatenate((d0, dn), axis=-1)
        else:
            dt = xp.concatenate((d0, f_int[..., 1:] - f_int[..., :-1], dn), axis=-1)
        return x_val + dt

    def _res_scale(u_val):
        u_c = xp.clip(u_val, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
        x = xp.exp(u_c)
        _, _, p = rb._forms(u_c, bp.log_beta, bp.counts, bp.present, xp=xp)
        mean, absolute, _ = rb._moments(p, bp.counts, xp=xp)
        bound = xp.einsum("bmn,blmn->lmn", safe_tb, mean)
        lhs = _lap_l(x) + bound
        res = lhs - rhs_l
        scale = xp.maximum(x + xp.einsum("bmn,blmn->lmn", safe_tb, absolute) + xp.abs(rhs_l), 1e-300)
        return res, scale, x

    def _newton_iter(_, u_cur):
        res, scale, x = _res_scale(u_cur)
        rel_norm = xp.max(xp.abs(res) / scale, axis=(0, 2))
        done = rel_norm <= 1e-15

        hess = rb._hessian(u_cur, safe_tb, bp.log_beta, bp.counts, bp.present, held_all, xp=xp)
        h_bnll = xp.moveaxis(hess, (0, 1), (2, 3))
        lam_bnl = xp.moveaxis(r_l_3 * x, 0, -1)
        diag_ll = h_bnll + (deg[:, :, None] * lam_bnl)[:, :, :, None] * eye_l[None, None, :, :]
        rhs_bnl = -xp.moveaxis(res, 0, -1)

        if n == 1:
            du_bnl = xp.linalg.solve(diag_ll[:, 0], rhs_bnl[:, 0, :, None])[:, None, :, 0]
        elif n == 2:
            c_off = xp.where(is_periodic, 2.0, 1.0)
            sub_d = -c_off * lam_bnl[:, :1, :]
            sup_d = -c_off * lam_bnl[:, 1:, :]
            du_bnl = _block_tridiag_solve_last_axis(
                sub_d, diag_ll, sup_d, rhs_bnl[..., None], xp=xp
            )[..., 0]
        else:
            sub_d = -lam_bnl[:, :-1, :]
            sup_d = -lam_bnl[:, 1:, :]
            c0n_d = xp.where(is_periodic, -lam_bnl[:, -1, :], 0.0)
            cn0_d = xp.where(is_periodic, -lam_bnl[:, 0, :], 0.0)
            du_bnl = _block_cyclic_tridiag_solve(
                sub_d, diag_ll, sup_d, c0n_d, cn0_d, rhs_bnl, is_periodic, xp=xp
            )

        du_raw = xp.moveaxis(du_bnl, -1, 0)
        du_raw = xp.where(done[None, :, None] | (~xp.isfinite(du_raw)), 0.0, du_raw)
        du_max = xp.max(xp.abs(du_raw), axis=(0, 2))
        cap = FACILITATED_STEP_CAP / xp.maximum(du_max, FACILITATED_STEP_CAP)
        du = cap[None, :, None] * du_raw

        chosen = xp.zeros((b_lines,), dtype=xp.float64)
        found = done
        if xp is np:
            for step_t in FACILITATED_LINE_LADDER:
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
                r_try, sc_try, _ = _res_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=(0, 2))
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm)
                    | ((step_t == 1.0) & (du_max <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~found)
                chosen = xp.where(accept, step_t, chosen)
                found = found | accept
        else:
            import jax

            ladder = xp.asarray(FACILITATED_LINE_LADDER, dtype=xp.float64)

            def _ls_body_gen(j, carry):
                ch, fd = carry
                step_t = ladder[j]
                u_try = xp.clip(u_cur + step_t * du, -_LOG_EXP_CLIP, _LOG_EXP_CLIP)
                r_try, sc_try, _ = _res_scale(u_try)
                norm_try = xp.max(xp.abs(r_try) / sc_try, axis=(0, 2))
                accept = xp.isfinite(norm_try) & (
                    (norm_try <= rel_norm)
                    | ((j == 0) & (du_max <= FACILITATED_FULL_STEP) & (norm_try <= 1e-13))
                ) & (~fd)
                return (xp.where(accept, step_t, ch), fd | accept)

            chosen, found = jax.lax.fori_loop(
                0, len(FACILITATED_LINE_LADDER), _ls_body_gen, (chosen, found)
            )
        chosen = xp.where(found, chosen, FACILITATED_LINE_LADDER[-1])
        return xp.where(
            done[None, :, None],
            u_cur,
            xp.clip(u_cur + chosen[None, :, None] * du, -_LOG_EXP_CLIP, _LOG_EXP_CLIP),
        )

    u0 = u_star.reshape((l_g, b_lines, n))
    if xp is np:
        u1 = u0
        for i in range(FACILITATED_NEWTON_STEPS):
            u1 = _newton_iter(i, u1)
    else:
        import jax

        u1 = jax.lax.fori_loop(0, FACILITATED_NEWTON_STEPS, _newton_iter, u0)

    res_fin, sc_fin, x1_flat = _res_scale(u1)
    newton_ok = (
        xp.all(xp.isfinite(u1) & xp.isfinite(x1_flat) & (x1_flat > 0.0))
        & xp.all(xp.isfinite(res_fin) & (xp.abs(res_fin) <= FACILITATED_RESIDUAL_RTOL * sc_fin))
    )
    x1_s, forms1_s = rb.speciation(u1, safe_tb, bp.log_beta, bp.counts, bp.present, xp=xp)
    x1 = x1_s.reshape((l_g, b1, b2, n))
    f_g = bp.present.shape[1]
    forms1 = forms1_s.reshape((b_g, f_g, b1, b2, n))

    r_l_4 = r_l[:, None, None, None]
    m_low_l = xp.where(
        has_dir_low, 2.0 * r_l_4 * v_vox * (x_bc_l[:, None, None, None] - x1[..., :1]), 0.0
    )
    m_high_l = xp.where(
        has_dir_high, 2.0 * r_l_4 * v_vox * (x_bc_h[:, None, None, None] - x1[..., -1:]), 0.0
    )
    if n == 1:
        m_int_l = xp.zeros((l_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_l = xp.zeros_like(m_low_l)
    else:
        m_int_l = r_l_4 * v_vox * (x1[..., :-1] - x1[..., 1:])
        m_wrap_l = xp.where(is_periodic, r_l_4 * v_vox * (x1[..., -1:] - x1[..., :1]), 0.0)

    d_new_l = d_star_buf[:l_g] + _divergence_1d(m_int_l, m_wrap_l, m_low_l, m_high_l, n, xp=xp)
    d_new_b = d_star_buf[l_g:]
    d_new_buf = xp.concatenate((d_new_l, d_new_b), axis=0)
    m_low_be = xp.concatenate((m_low_l, xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)), axis=0)
    m_high_be = xp.concatenate((m_high_l, xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)), axis=0)

    arr_new_l = nb_l + d_new_l
    arr_new_b = nb_b + d_new_b
    t_l_new = arr_new_l.reshape((l_g, b_lines * n)) / v_vox
    t_b_new = arr_new_b.reshape((b_g, b_lines * n)) / v_vox
    margin = rb.joint_margin(
        t_l_new,
        t_b_new,
        bp.counts,
        bp.present,
        bp.margin_vertices,
        xp.ones((l_g, b_lines * n), dtype=bool),
        xp=xp,
    )
    pos_ok = (
        xp.all(_increment_pos_ok(nb_l, d_new_l, xp=xp))
        & xp.all(xp.isfinite(d_new_b) & xp.isfinite(arr_new_b) & (arr_new_b >= 0.0))
        & xp.all(margin > 0.0)
    )

    q_rate_l = _species_be_rate_heat_m(x1, r_l, bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp)
    phi_l, phi_b = speciation_divergence_split(x_star, forms_star, x1, forms1, bp, xp=xp)
    q_be_l = q_rate_l + v_vox * xp.sum(phi_l, axis=(1, 2, 3))
    q_be_b = v_vox * xp.sum(phi_b, axis=(1, 2, 3))
    if return_face_flux:
        z_int_b = xp.zeros((b_g, b1, b2, max(n - 1, 1)), dtype=xp.float64)
        z_end_b = xp.zeros((b_g, b1, b2, 1), dtype=xp.float64)
        m_int_be = xp.concatenate((m_int_l, z_int_b), axis=0)
        m_wrap_be = xp.concatenate((m_wrap_l, z_end_b), axis=0)
        f_be = _assemble_face_flux_1d(m_int_be, m_wrap_be, m_low_be, m_high_be, n, xp=xp)
        return d_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, newton_ok & pos_ok, f_be
    return d_new_buf, x1, forms1, q_be_l, q_be_b, m_low_be, m_high_be, newton_ok & pos_ok


def _diffusion_1d_cn_substep_buffered_increment(
    d_buf,
    nb_buf,
    r_l,
    r_b,
    equal_d,
    immobile_b,
    bc_low,
    bc_high,
    dn_bc_l,
    dn_bc_h,
    u_bc_l,
    u_bc_h,
    forms_bc_l,
    forms_bc_h,
    cp_buf,
    inv_d_buf,
    sm_z_buf,
    sm_v0_buf,
    sm_vn_buf,
    sm_inv_denom_buf,
    sub_neg_buf,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    face_flux_readout: str = FACE_FLUX_NONE,
    xp,
):
    """One exact buffered & facilitated 1D Crank-Nicolson substep in increment form."""
    want_flux = face_flux_readout != FACE_FLUX_NONE
    l_g = bp.lig_idx.shape[0]
    b_g = bp.bind_idx.shape[0]
    f_g = forms_bc_l.shape[1]
    b1, b2, n = d_buf.shape[1], d_buf.shape[2], d_buf.shape[3]
    v_vox = voxel_volume_pL
    rt = 1e-3 * R * temperature_K
    nb_4 = nb_buf[:, None, None, None]

    is_periodic = bc_low == BC_PERIODIC
    has_dir_low = bc_low == BC_DIRICHLET
    has_dir_high = bc_high == BC_DIRICHLET

    x_bc_l = xp.exp(xp.clip(u_bc_l, -_LOG_EXP_CLIP, _LOG_EXP_CLIP))
    x_bc_h = xp.exp(xp.clip(u_bc_h, -_LOG_EXP_CLIP, _LOG_EXP_CLIP))

    # -------------------- 1. Explicit half-sweep EE(sigma) onto increments --------------------
    n_buf0 = nb_4 + d_buf
    _, x0, forms0, ok_eq0 = solve_buffered_equilibrium(
        n_buf0[:l_g] / v_vox, n_buf0[l_g:] / v_vox, bp, xp=xp
    )

    x_mix, q_mix_l, m_int_x, m_wrap_x, m_low_x, m_high_x = _ee_1d_species_step(
        x0, r_l, bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp
    )
    forms0_flat = forms0.reshape((b_g * f_g, b1, b2, n))
    r_bf = xp.repeat(r_b, f_g)
    f_bc_l_flat = forms_bc_l.reshape((b_g * f_g,))
    f_bc_h_flat = forms_bc_h.reshape((b_g * f_g,))
    forms_mix_flat, q_mix_bf, m_int_bf, m_wrap_bf, m_low_bf, m_high_bf = _ee_1d_species_step(
        forms0_flat, r_bf, bc_low, bc_high, f_bc_l_flat, f_bc_h_flat, v_vox, xp=xp
    )
    forms_mix = forms_mix_flat.reshape((b_g, f_g, b1, b2, n))
    q_mix_b = xp.sum(q_mix_bf.reshape((b_g, f_g)), axis=1)

    m_int_f = m_int_bf.reshape((b_g, f_g, b1, b2, -1))
    m_wrap_f = m_wrap_bf.reshape((b_g, f_g, b1, b2, 1))
    m_low_f = m_low_bf.reshape((b_g, f_g, b1, b2, 1))
    m_high_f = m_high_bf.reshape((b_g, f_g, b1, b2, 1))

    if not bp.is_general:
        m_int_L_ee = m_int_x + xp.sum(m_int_f[:, 1, ...], axis=0)[None, ...]
        m_wrap_L_ee = m_wrap_x + xp.sum(m_wrap_f[:, 1, ...], axis=0)[None, ...]
        m_low_L_ee = m_low_x + xp.sum(m_low_f[:, 1, ...], axis=0)[None, ...]
        m_high_L_ee = m_high_x + xp.sum(m_high_f[:, 1, ...], axis=0)[None, ...]
        m_int_B_ee = xp.sum(m_int_f, axis=1)
        m_wrap_B_ee = xp.sum(m_wrap_f, axis=1)
        m_low_B_ee = xp.sum(m_low_f, axis=1)
        m_high_B_ee = xp.sum(m_high_f, axis=1)
    else:
        pres = bp.present[:, :, None]
        cnt = xp.where(pres, bp.counts, 0.0)
        m_int_L_ee = m_int_x + xp.einsum("bfl,bfijk->lijk", cnt, m_int_f)
        m_wrap_L_ee = m_wrap_x + xp.einsum("bfl,bfijk->lijk", cnt, m_wrap_f)
        m_low_L_ee = m_low_x + xp.einsum("bfl,bfijk->lijk", cnt, m_low_f)
        m_high_L_ee = m_high_x + xp.einsum("bfl,bfijk->lijk", cnt, m_high_f)
        p_mask = bp.present[:, :, None, None, None]
        m_int_B_ee = xp.sum(xp.where(p_mask, m_int_f, 0.0), axis=1)
        m_wrap_B_ee = xp.sum(xp.where(p_mask, m_wrap_f, 0.0), axis=1)
        m_low_B_ee = xp.sum(xp.where(p_mask, m_low_f, 0.0), axis=1)
        m_high_B_ee = xp.sum(xp.where(p_mask, m_high_f, 0.0), axis=1)

    m_int_tot_ee_sp = xp.concatenate((m_int_L_ee, m_int_B_ee), axis=0)
    m_wrap_tot_ee_sp = xp.concatenate((m_wrap_L_ee, m_wrap_B_ee), axis=0)
    m_low_ee_sp = xp.concatenate((m_low_L_ee, m_low_B_ee), axis=0)
    m_high_ee_sp = xp.concatenate((m_high_L_ee, m_high_B_ee), axis=0)

    # When all buffered ligands and binders share one diffusivity (equal_d), every form
    # diffuses with the same Courant number r so the total explicit-Euler transfers are linear
    # in total inventories and depend strictly on increments d_buf (zero bulk nb_4 cancellation).
    r_all_ee = xp.concatenate((r_l, r_b), axis=0)
    r_4_ee = r_all_ee[:, None, None, None]
    r_bc_l_ee = xp.where(has_dir_low, 2.0 * r_4_ee, 0.0)
    r_bc_h_ee = xp.where(has_dir_high, 2.0 * r_4_ee, 0.0)
    d_bc_l_ee = dn_bc_l[:, None, None, None]
    d_bc_h_ee = dn_bc_h[:, None, None, None]
    m_low_eq = xp.where(has_dir_low, r_bc_l_ee * (d_bc_l_ee - d_buf[..., :1]), 0.0)
    m_high_eq = xp.where(has_dir_high, r_bc_h_ee * (d_bc_h_ee - d_buf[..., -1:]), 0.0)
    if n == 1:
        m_int_eq = xp.zeros((l_g + b_g, b1, b2, 1), dtype=xp.float64)
        m_wrap_eq = xp.zeros_like(m_low_eq)
    else:
        m_int_eq = r_4_ee * (d_buf[..., :-1] - d_buf[..., 1:])
        m_wrap_eq = xp.where(is_periodic, r_4_ee * (d_buf[..., -1:] - d_buf[..., :1]), 0.0)

    m_int_tot_ee = xp.where(equal_d, m_int_eq, m_int_tot_ee_sp)
    m_wrap_tot_ee = xp.where(equal_d, m_wrap_eq, m_wrap_tot_ee_sp)
    m_low_ee = xp.where(equal_d, m_low_eq, m_low_ee_sp)
    m_high_ee = xp.where(equal_d, m_high_eq, m_high_ee_sp)
    d_star = d_buf + _divergence_1d(m_int_tot_ee, m_wrap_tot_ee, m_low_ee, m_high_ee, n, xp=xp)
    n_star = nb_4 + d_star
    ee_pos_ok = xp.all(_increment_pos_ok(nb_4[:l_g], d_star[:l_g], xp=xp)) & xp.all(
        xp.isfinite(d_star[l_g:]) & xp.isfinite(n_star[l_g:]) & (n_star[l_g:] >= 0.0)
    )

    u_star, x_star, forms_star, ok_eq_star = solve_buffered_equilibrium(
        n_star[:l_g] / v_vox, n_star[l_g:] / v_vox, bp, xp=xp
    )
    phi_reeq_l, phi_reeq_b = speciation_divergence_split(
        x_mix, forms_mix, x_star, forms_star, bp, xp=xp
    )
    q_reeq_l = v_vox * xp.sum(phi_reeq_l, axis=(1, 2, 3))
    q_reeq_b = v_vox * xp.sum(phi_reeq_b, axis=(1, 2, 3))
    q_ee_buf = rt * xp.concatenate((q_mix_l + q_reeq_l, q_mix_b + q_reeq_b), axis=0)

    # -------------------- 2. Implicit half-sweep BE(sigma) on increments --------------------
    def _be_equal_d(_):
        r_all = xp.concatenate((r_l, r_b), axis=0)
        r_4 = r_all[:, None, None, None]
        r_bc_l = xp.where(has_dir_low, 2.0 * r_4, 0.0)
        r_bc_h = xp.where(has_dir_high, 2.0 * r_4, 0.0)
        d_bc_l = dn_bc_l[:, None, None, None]
        d_bc_h = dn_bc_h[:, None, None, None]
        rhs_l = xp.where(has_dir_low, r_bc_l * d_bc_l, 0.0)
        rhs_h = xp.where(has_dir_high, r_bc_h * d_bc_h, 0.0)
        if n == 1:
            rhs = d_star + rhs_l + rhs_h
        else:
            idx_line = xp.arange(n)[None, None, None, :]
            rhs = (
                d_star
                + xp.where(idx_line == 0, rhs_l, 0.0)
                + xp.where(idx_line == (n - 1), rhs_h, 0.0)
            )
        y = thomas_solve_last_axis(rhs, cp_buf, inv_d_buf, sub_neg_buf, xp=xp)
        if n >= 3:
            v_dot_y = sm_v0_buf[:, None, None] * y[..., 0] + sm_vn_buf[:, None, None] * y[..., -1]
            corr = (v_dot_y * sm_inv_denom_buf[:, None, None])[..., None] * sm_z_buf[:, None, None, :]
            d1 = xp.where(is_periodic, y - corr, y)
        else:
            d1 = y

        m_low_b = xp.where(has_dir_low, r_bc_l * (d_bc_l - d1[..., :1]), 0.0)
        m_high_b = xp.where(has_dir_high, r_bc_h * (d_bc_h - d1[..., -1:]), 0.0)
        if n == 1:
            d_new = d_star + m_low_b + m_high_b
            m_int_b = None
            m_wrap_b = None
        else:
            m_int_b = r_4 * (d1[..., :-1] - d1[..., 1:])
            m_wrap_b = xp.where(is_periodic, r_4 * (d1[..., -1:] - d1[..., :1]), 0.0)
            d_new = d_star + _divergence_1d(m_int_b, m_wrap_b, m_low_b, m_high_b, n, xp=xp)

        recon_err_s = xp.max(xp.abs(d_new - d1), axis=(1, 2, 3))
        scale_s = xp.maximum(
            xp.maximum(
                xp.max(xp.abs(d1), axis=(1, 2, 3)),
                xp.maximum(xp.max(xp.abs(d_star), axis=(1, 2, 3)), xp.max(xp.abs(rhs), axis=(1, 2, 3))),
            ),
            1e-300,
        )
        recon_ok = xp.all(recon_err_s <= THOMAS_RECON_ULPS * np.finfo(float).eps * scale_s)
        n1 = nb_4 + d1
        _, x1, forms1, ok_eq1 = solve_buffered_equilibrium(
            n1[:l_g] / v_vox, n1[l_g:] / v_vox, bp, xp=xp
        )
        q_rate_l = _species_be_rate_heat_m(x1, r_l, bc_low, bc_high, x_bc_l, x_bc_h, v_vox, xp=xp)
        forms1_flat = forms1.reshape((b_g * f_g, b1, b2, n))
        q_rate_bf = _species_be_rate_heat_m(
            forms1_flat, r_bf, bc_low, bc_high, f_bc_l_flat, f_bc_h_flat, v_vox, xp=xp
        )
        if bp.is_general:
            q_rate_b = xp.sum(xp.where(bp.present, q_rate_bf.reshape((b_g, f_g)), 0.0), axis=1)
        else:
            q_rate_b = xp.sum(q_rate_bf.reshape((b_g, f_g)), axis=1)
        phi_breg_l, phi_breg_b = speciation_divergence_split(
            x_star, forms_star, x1, forms1, bp, xp=xp
        )
        q_be_l = q_rate_l + v_vox * xp.sum(phi_breg_l, axis=(1, 2, 3))
        q_be_b = q_rate_b + v_vox * xp.sum(phi_breg_b, axis=(1, 2, 3))
        n_new = nb_4 + d_new
        pos1_ok = xp.all(_increment_pos_ok(nb_4[:l_g], d_new[:l_g], xp=xp)) & xp.all(
            xp.isfinite(d_new[l_g:]) & xp.isfinite(n_new[l_g:]) & (n_new[l_g:] >= 0.0)
        )
        if want_flux:
            m_wrap_f = xp.zeros_like(m_low_b) if m_wrap_b is None else m_wrap_b
            f_be = _assemble_face_flux_1d(m_int_b, m_wrap_f, m_low_b, m_high_b, n, xp=xp)
            return d_new, q_be_l, q_be_b, m_low_b, m_high_b, recon_ok & xp.all(ok_eq1) & pos1_ok, f_be
        return d_new, q_be_l, q_be_b, m_low_b, m_high_b, recon_ok & xp.all(ok_eq1) & pos1_ok

    def _be_unequal_d(_):
        if not bp.is_general:
            out_m = _be_1d_facilitated_monoprotic_increment(
                d_star,
                nb_buf,
                x_star,
                forms_star,
                r_l[0],
                r_b,
                bc_low,
                bc_high,
                x_bc_l,
                x_bc_h,
                forms_bc_l,
                forms_bc_h,
                cp_buf[1:],
                inv_d_buf[1:],
                sm_z_buf[1:],
                sm_v0_buf[1:],
                sm_vn_buf[1:],
                sm_inv_denom_buf[1:],
                sub_neg_buf[1:],
                dn_bc_l[1:],
                dn_bc_h[1:],
                bp.k_mM,
                v_vox,
                return_face_flux=want_flux,
                xp=xp,
            )
            if want_flux:
                d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_m
                return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be
            d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_m
            return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be
        if l_g == 1 and f_g == 2:
            def _do_monoprotic(_):
                out_m = _be_1d_facilitated_monoprotic_increment(
                    d_star,
                    nb_buf,
                    x_star,
                    forms_star,
                    r_l[0],
                    r_b,
                    bc_low,
                    bc_high,
                    x_bc_l,
                    x_bc_h,
                    forms_bc_l,
                    forms_bc_h,
                    cp_buf[1:],
                    inv_d_buf[1:],
                    sm_z_buf[1:],
                    sm_v0_buf[1:],
                    sm_vn_buf[1:],
                    sm_inv_denom_buf[1:],
                    sub_neg_buf[1:],
                    dn_bc_l[1:],
                    dn_bc_h[1:],
                    bp.k_mM,
                    v_vox,
                    return_face_flux=want_flux,
                    xp=xp,
                )
                if want_flux:
                    d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_m
                    return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be
                d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_m
                return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be

            def _do_immob(_):
                out_i = _be_1d_immobile_general_increment(
                    d_star,
                    nb_buf,
                    u_star,
                    x_star,
                    forms_star,
                    r_l,
                    bc_low,
                    bc_high,
                    x_bc_l,
                    x_bc_h,
                    bp,
                    v_vox,
                    return_face_flux=want_flux,
                    xp=xp,
                )
                if want_flux:
                    d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_i
                    return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b, f_be
                d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_i
                return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b

            if xp is np:
                return _do_monoprotic(None) if bool(bp.is_b4) else _do_immob(None)
            import jax

            return jax.lax.cond(bp.is_b4, _do_monoprotic, _do_immob, None)

        out_g = _be_1d_immobile_general_increment(
            d_star,
            nb_buf,
            u_star,
            x_star,
            forms_star,
            r_l,
            bc_low,
            bc_high,
            x_bc_l,
            x_bc_h,
            bp,
            v_vox,
            return_face_flux=want_flux,
            xp=xp,
        )
        if want_flux:
            d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be, f_be = out_g
            return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b, f_be
        d_new, _, _, q_be_l, q_be_b, m_low_b, m_high_b, ok_be = out_g
        return d_new, q_be_l, q_be_b, m_low_b, m_high_b, ok_be & immobile_b

    if xp is np:
        be_out = _be_equal_d(None) if bool(equal_d) else _be_unequal_d(None)
    else:
        import jax

        be_out = jax.lax.cond(equal_d, _be_equal_d, _be_unequal_d, None)

    if want_flux:
        d_new, q_be_l, q_be_b, m_low_be, m_high_be, ok_be, f_be = be_out
    else:
        d_new, q_be_l, q_be_b, m_low_be, m_high_be, ok_be = be_out

    q_be_buf = rt * xp.concatenate((q_be_l, q_be_b), axis=0)
    q_tot_buf = q_ee_buf + q_be_buf

    m_low_tot = m_low_ee + m_low_be
    m_high_tot = m_high_ee + m_high_be
    bc_src_buf = xp.sum(xp.maximum(m_low_tot, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(m_high_tot, 0.0), axis=(1, 2, 3)
    )
    bc_sink_buf = xp.sum(xp.maximum(-m_low_tot, 0.0), axis=(1, 2, 3)) + xp.sum(
        xp.maximum(-m_high_tot, 0.0), axis=(1, 2, 3)
    )
    base_bc_l = forms_bc_l[:, 0]
    base_bc_h = forms_bc_h[:, 0]
    log_mu_l = xp.concatenate(
        (u_bc_l, xp.log(xp.where(has_dir_low & (base_bc_l > 0.0), base_bc_l, 1.0))), axis=0
    )
    log_mu_h = xp.concatenate(
        (u_bc_h, xp.log(xp.where(has_dir_high & (base_bc_h > 0.0), base_bc_h, 1.0))), axis=0
    )
    w_low_buf = xp.where(has_dir_low, rt * log_mu_l * xp.sum(m_low_tot, axis=(1, 2, 3)), 0.0)
    w_high_buf = xp.where(has_dir_high, rt * log_mu_h * xp.sum(m_high_tot, axis=(1, 2, 3)), 0.0)
    bc_work_buf = w_low_buf + w_high_buf
    mag_diff_buf = xp.abs(q_ee_buf) + xp.abs(q_be_buf) + xp.abs(w_low_buf) + xp.abs(w_high_buf)

    heat_ok = xp.all(xp.isfinite(q_tot_buf) & (q_tot_buf >= -HEAT_FLOOR_PJ)) & xp.all(
        xp.isfinite(bc_work_buf) & xp.isfinite(bc_src_buf) & xp.isfinite(bc_sink_buf)
    )
    ok = xp.all(ok_eq0) & ee_pos_ok & xp.all(ok_eq_star) & ok_be & heat_ok
    if want_flux:
        f_ee = _assemble_face_flux_1d(m_int_tot_ee, m_wrap_tot_ee, m_low_ee, m_high_ee, n, xp=xp)
        f_sub = f_ee + f_be
        face_flux = (
            xp.sum(f_sub, axis=(1, 2)) if face_flux_readout == FACE_FLUX_AXIS_TOTALS else f_sub
        )
        return d_new, q_tot_buf, bc_src_buf, bc_sink_buf, bc_work_buf, mag_diff_buf, ok, face_flux
    return d_new, q_tot_buf, bc_src_buf, bc_sink_buf, bc_work_buf, mag_diff_buf, ok


def _run_axis_sweep_buffered_increment(
    d_buf,
    nb_buf,
    axis: int,
    substeps,
    r_l,
    r_b,
    equal_d,
    immobile_b,
    bc_low,
    bc_high,
    dn_bc_l,
    dn_bc_h,
    u_bc_l,
    u_bc_h,
    forms_bc_l,
    forms_bc_h,
    cp_buf,
    inv_d_buf,
    sm_z_buf,
    sm_v0_buf,
    sm_vn_buf,
    sm_inv_denom_buf,
    sub_neg_buf,
    voxel_volume_pL,
    temperature_K,
    bp: BufferedClosureParams,
    *,
    face_flux_readout: str = FACE_FLUX_NONE,
    xp,
):
    s_buf = d_buf.shape[0]
    arr = d_buf if axis == 3 else xp.moveaxis(d_buf, axis, -1)
    z_s = xp.zeros((s_buf,), dtype=xp.float64)
    want_flux = face_flux_readout != FACE_FLUX_NONE

    if not want_flux:
        def one(carry):
            cur, q, src, sink, work, mag, ok = carry
            nxt, dq, dsrc, dsink, dwork, dmag, step_ok = (
                _diffusion_1d_cn_substep_buffered_increment(
                    cur,
                    nb_buf,
                    r_l,
                    r_b,
                    equal_d,
                    immobile_b,
                    bc_low,
                    bc_high,
                    dn_bc_l,
                    dn_bc_h,
                    u_bc_l,
                    u_bc_h,
                    forms_bc_l,
                    forms_bc_h,
                    cp_buf,
                    inv_d_buf,
                    sm_z_buf,
                    sm_v0_buf,
                    sm_vn_buf,
                    sm_inv_denom_buf,
                    sub_neg_buf,
                    voxel_volume_pL,
                    temperature_K,
                    bp,
                    xp=xp,
                )
            )
            return (nxt, q + dq, src + dsrc, sink + dsink, work + dwork, mag + dmag, ok & step_ok)

        init = (arr, z_s, z_s, z_s, z_s, z_s, xp.asarray(True))
        if xp is np:
            carry = init
            for _ in range(int(substeps)):
                carry = one(carry)
        else:
            import jax

            carry = jax.lax.fori_loop(0, substeps, lambda _, c: one(c), init)

        arr_out, q_s, src_s, sink_s, work_s, mag_s, ok = carry
        grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
        return grid_out, q_s, src_s, sink_s, work_s, mag_s, ok

    n = arr.shape[-1]
    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        flux_init = xp.zeros((s_buf, n + 1), dtype=xp.float64)
    else:
        flux_init = xp.zeros((s_buf, arr.shape[1], arr.shape[2], n + 1), dtype=xp.float64)

    def one_flux(carry):
        cur, q, src, sink, work, mag, flx, ok = carry
        nxt, dq, dsrc, dsink, dwork, dmag, step_ok, dflx = (
            _diffusion_1d_cn_substep_buffered_increment(
                cur,
                nb_buf,
                r_l,
                r_b,
                equal_d,
                immobile_b,
                bc_low,
                bc_high,
                dn_bc_l,
                dn_bc_h,
                u_bc_l,
                u_bc_h,
                forms_bc_l,
                forms_bc_h,
                cp_buf,
                inv_d_buf,
                sm_z_buf,
                sm_v0_buf,
                sm_vn_buf,
                sm_inv_denom_buf,
                sub_neg_buf,
                voxel_volume_pL,
                temperature_K,
                bp,
                face_flux_readout=face_flux_readout,
                xp=xp,
            )
        )
        return (nxt, q + dq, src + dsrc, sink + dsink, work + dwork, mag + dmag, flx + dflx, ok & step_ok)

    init_f = (arr, z_s, z_s, z_s, z_s, z_s, flux_init, xp.asarray(True))
    if xp is np:
        carry_f = init_f
        for _ in range(int(substeps)):
            carry_f = one_flux(carry_f)
    else:
        import jax

        carry_f = jax.lax.fori_loop(0, substeps, lambda _, c: one_flux(c), init_f)

    arr_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok = carry_f
    grid_out = arr_out if axis == 3 else xp.moveaxis(arr_out, -1, axis)
    if face_flux_readout == FACE_FLUX_FULL_FACES and axis != 3:
        flx_out = xp.moveaxis(flx_out, -1, axis)
    return grid_out, q_s, src_s, sink_s, work_s, mag_s, flx_out, ok


def adi_cn_3d_step_buffered_readout_increment(
    d_grid, p, temperature_K, bp: BufferedClosureParams, *, face_flux_readout: str, xp
):
    """Increment-form Strang-split 3D ADI Crank-Nicolson diffusion step for buffered & mixed
    grids with optional signed face-transfer readouts (`"none"`, `"axis_totals"`, `"full_faces"`).

    Unheld species (including high-molarity solvent such as 55,000 mM Water) advance purely via
    `_run_axis_sweep_increment` with exact 0.0 drift on uniform backgrounds.
    Returns `(d_grid_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, (fx, fy, fz), ok_tot)`.
    """
    b_g = bp.bind_idx.shape[0]
    if b_g == 0:
        d_out, _, q_t, src_t, sink_t, work_t, mag_t, flx_t, ok_t = adi_cn_3d_step_phase2c_increment(
            d_grid,
            None,
            p,
            temperature_K,
            has_reservoirs=False,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        return d_out, q_t, src_t, sink_t, work_t, mag_t, flx_t, ok_t

    want_flux = face_flux_readout != FACE_FLUX_NONE
    s_g, nz, ny, nx = d_grid.shape
    l_g = bp.lig_idx.shape[0]
    u_g = bp.unheld_idx.shape[0]
    s_buf = l_g + b_g
    buf_idx = xp.concatenate((bp.lig_idx, bp.bind_idx), axis=0)
    v_vox = p.field_voxel_volume_pL
    n_base = p.field_baseline_amount_fmol

    cur_buf = _gather_rows(d_grid, buf_idx, xp=xp)
    nb_buf = _gather_rows(n_base, buf_idx, xp=xp)
    q_buf = xp.zeros((s_buf,), dtype=xp.float64)
    src_buf = xp.zeros((s_buf,), dtype=xp.float64)
    sink_buf = xp.zeros((s_buf,), dtype=xp.float64)
    work_buf = xp.zeros((s_buf,), dtype=xp.float64)
    mag_buf = xp.zeros((s_buf,), dtype=xp.float64)
    ok_tot = xp.asarray(True)

    if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
        fluxes_buf = [
            xp.zeros((s_buf, nx + 1), dtype=xp.float64),
            xp.zeros((s_buf, ny + 1), dtype=xp.float64),
            xp.zeros((s_buf, nz + 1), dtype=xp.float64),
        ]
        fluxes_all = [
            xp.zeros((s_g, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, ny + 1), dtype=xp.float64),
            xp.zeros((s_g, nz + 1), dtype=xp.float64),
        ]
    elif face_flux_readout == FACE_FLUX_FULL_FACES:
        fluxes_buf = [
            xp.zeros((s_buf, nz, ny, nx + 1), dtype=xp.float64),
            xp.zeros((s_buf, nz, ny + 1, nx), dtype=xp.float64),
            xp.zeros((s_buf, nz + 1, ny, nx), dtype=xp.float64),
        ]
        fluxes_all = [
            xp.zeros((s_g, nz, ny, nx + 1), dtype=xp.float64),
            xp.zeros((s_g, nz, ny + 1, nx), dtype=xp.float64),
            xp.zeros((s_g, nz + 1, ny, nx), dtype=xp.float64),
        ]
    else:
        fluxes_buf = [None, None, None]
        fluxes_all = [None, None, None]

    sweeps = (
        (3, 0, "x"),
        (2, 1, "y"),
        (1, 2, "z"),
        (2, 1, "y"),
        (3, 0, "x"),
    )
    for grid_ax, dim_idx, tag in sweeps:
        r_l = _gather_rows(p.field_r_xyz[:, dim_idx], bp.lig_idx, xp=xp)
        r_b = _gather_rows(p.field_r_xyz[:, dim_idx], bp.bind_idx, xp=xp)
        out_sw = _run_axis_sweep_buffered_increment(
            cur_buf,
            nb_buf,
            grid_ax,
            p.field_substeps_xyz[dim_idx],
            r_l,
            r_b,
            p.field_buf_equal_d_xyz[dim_idx],
            p.field_buf_immobile_binders_xyz[dim_idx],
            p.field_bc_kind[dim_idx, 0],
            p.field_bc_kind[dim_idx, 1],
            _gather_rows(p.field_bc_dirichlet_increment_fmol[:, dim_idx, 0], buf_idx, xp=xp),
            _gather_rows(p.field_bc_dirichlet_increment_fmol[:, dim_idx, 1], buf_idx, xp=xp),
            p.field_bc_free_u[:, dim_idx, 0],
            p.field_bc_free_u[:, dim_idx, 1],
            p.field_bc_forms_mM[:, :, dim_idx, 0],
            p.field_bc_forms_mM[:, :, dim_idx, 1],
            _gather_rows(getattr(p, f"field_thomas_{tag}_cp"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_inv_d"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_z"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_v0"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_vn"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sm_inv_denom"), buf_idx, xp=xp),
            _gather_rows(getattr(p, f"field_thomas_{tag}_sub_neg"), buf_idx, xp=xp),
            v_vox,
            temperature_K,
            bp,
            face_flux_readout=face_flux_readout,
            xp=xp,
        )
        if want_flux:
            cur_buf, dq, dsrc, dsink, dwork, dmag, dflx, ok = out_sw
            fluxes_buf[dim_idx] = fluxes_buf[dim_idx] + dflx
        else:
            cur_buf, dq, dsrc, dsink, dwork, dmag, ok = out_sw
        q_buf = q_buf + dq
        src_buf = src_buf + dsrc
        sink_buf = sink_buf + dsink
        work_buf = work_buf + dwork
        mag_buf = mag_buf + dmag
        ok_tot = ok_tot & ok

    d_grid_out = _place_rows(xp.zeros_like(d_grid), buf_idx, cur_buf, xp=xp)
    q_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, q_buf, xp=xp)
    src_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, src_buf, xp=xp)
    sink_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, sink_buf, xp=xp)
    work_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, work_buf, xp=xp)
    mag_tot = _place_rows(xp.zeros((s_g,), dtype=xp.float64), buf_idx, mag_buf, xp=xp)
    if want_flux:
        for d in range(3):
            fluxes_all[d] = _place_rows(fluxes_all[d], buf_idx, fluxes_buf[d], xp=xp)

    if u_g > 0:
        cur_u = _gather_rows(d_grid, bp.unheld_idx, xp=xp)
        nb_u = _gather_rows(n_base, bp.unheld_idx, xp=xp)
        qu = xp.zeros((u_g,), dtype=xp.float64)
        srcu = xp.zeros((u_g,), dtype=xp.float64)
        sinku = xp.zeros((u_g,), dtype=xp.float64)
        worku = xp.zeros((u_g,), dtype=xp.float64)
        magu = xp.zeros((u_g,), dtype=xp.float64)
        dummy_ref = xp.ones((u_g,), dtype=xp.float64)
        dummy_inc = xp.zeros((u_g,), dtype=xp.float64)
        if face_flux_readout == FACE_FLUX_AXIS_TOTALS:
            fluxes_u = [
                xp.zeros((u_g, nx + 1), dtype=xp.float64),
                xp.zeros((u_g, ny + 1), dtype=xp.float64),
                xp.zeros((u_g, nz + 1), dtype=xp.float64),
            ]
        elif face_flux_readout == FACE_FLUX_FULL_FACES:
            fluxes_u = [
                xp.zeros((u_g, nz, ny, nx + 1), dtype=xp.float64),
                xp.zeros((u_g, nz, ny + 1, nx), dtype=xp.float64),
                xp.zeros((u_g, nz + 1, ny, nx), dtype=xp.float64),
            ]
        else:
            fluxes_u = [None, None, None]
        for grid_ax, dim_idx, tag in sweeps:
            cur_u, _, _, dq, dsrc, dsink, dwork, dmag, dflx, ok_u = _run_axis_sweep_increment(
                cur_u,
                nb_u,
                dummy_ref,
                dummy_inc,
                dummy_inc,
                dummy_ref,
                dummy_inc,
                dummy_inc,
                1.0,
                1.0,
                grid_ax,
                p.field_substeps_xyz[dim_idx],
                _gather_rows(p.field_r_xyz[:, dim_idx], bp.unheld_idx, xp=xp),
                p.field_bc_kind[dim_idx, 0],
                p.field_bc_kind[dim_idx, 1],
                _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 0], bp.unheld_idx, xp=xp),
                _gather_rows(p.field_bc_dirichlet_mM[:, dim_idx, 1], bp.unheld_idx, xp=xp),
                _gather_rows(p.field_bc_dirichlet_increment_fmol[:, dim_idx, 0], bp.unheld_idx, xp=xp),
                _gather_rows(p.field_bc_dirichlet_increment_fmol[:, dim_idx, 1], bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_cp"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_inv_d"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_z"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_v0"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_vn"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sm_inv_denom"), bp.unheld_idx, xp=xp),
                _gather_rows(getattr(p, f"field_thomas_{tag}_sub_neg"), bp.unheld_idx, xp=xp),
                None,
                None,
                None,
                None,
                None,
                None,
                v_vox,
                temperature_K,
                has_reservoirs=False,
                face_flux_readout=face_flux_readout,
                xp=xp,
            )
            if want_flux:
                fluxes_u[dim_idx] = fluxes_u[dim_idx] + dflx
            qu = qu + dq
            srcu = srcu + dsrc
            sinku = sinku + dsink
            worku = worku + dwork
            magu = magu + dmag
            ok_tot = ok_tot & ok_u
        d_grid_out = _place_rows(d_grid_out, bp.unheld_idx, cur_u, xp=xp)
        q_tot = _place_rows(q_tot, bp.unheld_idx, qu, xp=xp)
        src_tot = _place_rows(src_tot, bp.unheld_idx, srcu, xp=xp)
        sink_tot = _place_rows(sink_tot, bp.unheld_idx, sinku, xp=xp)
        work_tot = _place_rows(work_tot, bp.unheld_idx, worku, xp=xp)
        mag_tot = _place_rows(mag_tot, bp.unheld_idx, magu, xp=xp)
        if want_flux:
            for d in range(3):
                fluxes_all[d] = _place_rows(fluxes_all[d], bp.unheld_idx, fluxes_u[d], xp=xp)

    return d_grid_out, q_tot, src_tot, sink_tot, work_tot, mag_tot, tuple(fluxes_all), ok_tot


def adi_cn_3d_step_buffered_increment(d_grid, p, temperature_K, bp: BufferedClosureParams, *, xp):
    """Increment-form Strang-split 3D ADI Crank-Nicolson diffusion step for buffered & mixed
    grids without face-flux readouts. Returns `(d_grid_out, q_tot, src_tot, sink_tot, work_tot,
    mag_tot, ok_tot)`."""
    d_out, q_t, src_t, sink_t, work_t, mag_t, _, ok_t = adi_cn_3d_step_buffered_readout_increment(
        d_grid, p, temperature_K, bp, face_flux_readout=FACE_FLUX_NONE, xp=xp
    )
    return d_out, q_t, src_t, sink_t, work_t, mag_t, ok_t
