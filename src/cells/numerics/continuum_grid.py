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

from cells.laws.electrochemistry import R
from cells.numerics import ideal_mixing
from cells.numerics.species_sums import species_sum

PL_PER_M3 = 1e15
MAX_VOXELS = 1 << 24  # Strictly < 2^32 (FIELDS.md uint32 linear voxel index).
MAX_DIFFUSION_SUBSTEPS = 32
HEAT_FLOOR_PJ = 1e-12
THOMAS_RECON_ULPS = 64.0

BC_NEUMANN = 0
BC_PERIODIC = 1
BC_DIRICHLET = 2
BC_NAMES = {
    "neumann": BC_NEUMANN,
    "periodic": BC_PERIODIC,
    "dirichlet": BC_DIRICHLET,
}
BC_CODE_TO_NAME = {v: k for k, v in BC_NAMES.items()}

FOOTPRINT_NEAREST = 0
FOOTPRINT_TRILINEAR = 1
FOOTPRINT_GAUSSIAN = 2
FOOTPRINT_NAMES = {
    "nearest": FOOTPRINT_NEAREST,
    "trilinear": FOOTPRINT_TRILINEAR,
    "gaussian_3x3x3": FOOTPRINT_GAUSSIAN,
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
    """Truncated 3x3x3 Gaussian stencil [P, 27] (indices, weights), merged & normalized."""
    nx, ny, nz = shape_xyz
    xi_raw = xp.floor((pos_m - low_m[None, :]) / dx_m[None, :]).astype(xp.int64)
    # Raw nearest-cell coordinate index (clamped for non-periodic, unwrapped for minimum-image periodic)
    cx = xp.where(periodic_xyz[0], xi_raw[:, 0], xp.clip(xi_raw[:, 0], 0, nx - 1))
    cy = xp.where(periodic_xyz[1], xi_raw[:, 1], xp.clip(xi_raw[:, 1], 0, ny - 1))
    cz = xp.where(periodic_xyz[2], xi_raw[:, 2], xp.clip(xi_raw[:, 2], 0, nz - 1))
    inv_2s2 = 0.5 / (sigmas_m * sigmas_m)

    idx_list = []
    w_list = []
    for dk in (-1, 0, 1):
        kz = cz + dk
        in_z = periodic_xyz[2] | ((kz >= 0) & (kz < nz))
        k = xp.where(periodic_xyz[2], xp.mod(kz, nz), xp.clip(kz, 0, nz - 1))
        dz = pos_m[:, 2] - (low_m[2] + (kz.astype(xp.float64) + 0.5) * dx_m[2])
        for dj in (-1, 0, 1):
            jy = cy + dj
            in_y = periodic_xyz[1] | ((jy >= 0) & (jy < ny))
            j = xp.where(periodic_xyz[1], xp.mod(jy, ny), xp.clip(jy, 0, ny - 1))
            dy = pos_m[:, 1] - (low_m[1] + (jy.astype(xp.float64) + 0.5) * dx_m[1])
            for di in (-1, 0, 1):
                ix_raw = cx + di
                in_x = periodic_xyz[0] | ((ix_raw >= 0) & (ix_raw < nx))
                i = xp.where(periodic_xyz[0], xp.mod(ix_raw, nx), xp.clip(ix_raw, 0, nx - 1))
                dx = pos_m[:, 0] - (low_m[0] + (ix_raw.astype(xp.float64) + 0.5) * dx_m[0])
                in_box = in_x & in_y & in_z
                dist2 = dx * dx + dy * dy + dz * dz
                w_raw = xp.where(in_box, xp.exp(-dist2 * inv_2s2), 0.0)
                idx_list.append(i + nx * (j + ny * k))
                w_list.append(w_raw)
    indices = xp.stack(idx_list, axis=1)
    weights = xp.stack(w_list, axis=1)
    total = xp.sum(weights, axis=1, keepdims=True)
    safe_total = xp.where(total > 0.0, total, 1.0)
    weights = weights / safe_total
    return _merge_and_normalize_stencils(indices, weights, xp=xp)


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
    xp,
):
    """Compute merged, pivot-normalized footprint stencils [P, k_st] for all ports."""
    idx_n, w_n = _nearest_stencils(pos_m, low_m, dx_m, shape_xyz, periodic_xyz, xp=xp)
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


def footprints_overlap(indices, weights, *, xp):
    """True iff two distinct ports share an active stencil voxel (weights > 0)."""
    p_cnt = indices.shape[0]
    if p_cnt <= 1:
        return xp.asarray(False)
    active = weights > 0.0  # [P, K]
    same_vox = indices[:, :, None, None] == indices[None, None, :, :]
    both_active = active[:, :, None, None] & active[None, None, :, :]
    diff_port = (~xp.eye(p_cnt, dtype=bool))[:, None, :, None]
    return xp.any(diff_port & both_active & same_vox)


def sample_ports(grid, indices, weights, *, xp):
    """Sample footprint stocks n_stage_in [S_g, P] directly from raw grid [S_g, Nz, Ny, Nx]."""
    s_g = grid.shape[0]
    flat = grid.reshape((s_g, -1))  # [S_g, V]
    gathered = flat[:, indices]  # [S_g, P, K]
    return xp.sum(weights[None, :, :] * gathered, axis=2)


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
    xp,
):
    """Unstage signed net transfers dS = n_stage_in - n_stage_out onto anchored footprint voxels
    with exact finite-amplitude Theorem 3 uptake & secretion thermodynamics.

    `grid`: [S_g, Nz, Ny, Nx]; `indices`, `weights`: [P, K]; `n_stage_in`, `n_stage_out`: [S_g, P].
    Returns (grid_new, q_stencil_p [P], dF_stage_p [P], mag_stage_s [S_g], ok_scalar_bool).
    """
    s_g, nz, ny, nx = grid.shape
    p_cnt, k_st = indices.shape
    rt = 1e-3 * R * temperature_K
    flat = grid.reshape((s_g, -1))
    n0 = flat[:, indices]  # [S_g, P, K]
    w = weights[None, :, :]  # [1, P, K]
    active_w = w > 0.0

    ds = n_stage_in - n_stage_out  # [S_g, P], > 0 uptake, < 0 secretion
    nonzero = ds != 0.0
    is_up = ds > 0.0
    is_sec = ds < 0.0

    in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
    out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))
    n0_ok = xp.all(xp.isfinite(n0) & (n0 > 0.0))
    safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
    safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)
    safe_n0 = xp.where(xp.isfinite(n0) & (n0 > 0.0), n0, 1.0)

    # Exact staging-node inner free-energy change F_o(n_out) - F_o(n_in)
    df_stage_sp = xp.where(
        nonzero,
        ideal_dF_endpoints_pJ(safe_in, safe_out, voxel_volume_pL, temperature_K, xp=xp),
        0.0,
    )
    mag_stage_chem_sp = xp.where(
        nonzero,
        ideal_dF_endpoints_magnitude_pJ(safe_in, safe_out, voxel_volume_pL, temperature_K, xp=xp),
        0.0,
    )

    # -------------------- Uptake branch (dS > 0) --------------------
    ds_up = xp.where(is_up & xp.isfinite(ds), ds, 0.0)  # [S_g, P]
    gamma = xp.where(is_up, safe_out / safe_in, 1.0)  # [S_g, P]
    alpha = xp.where(active_w, w * safe_n0 / safe_in[:, :, None], 0.0)  # [S_g, P, K]
    piv_up = xp.argmax(alpha, axis=2)  # [S_g, P]
    is_piv_up = xp.arange(k_st)[None, None, :] == piv_up[:, :, None]
    debit_raw = alpha * ds_up[:, :, None]
    other_debit = xp.sum(xp.where(is_piv_up, 0.0, debit_raw), axis=2, keepdims=True)
    debit = xp.where(is_piv_up, ds_up[:, :, None] - other_debit, debit_raw)
    debit = xp.where(active_w, debit, 0.0)
    n1_up = n0 - debit
    up_pos_ok = xp.all(xp.where(is_up[:, :, None] & active_w, (n1_up > 0.0) & xp.isfinite(n1_up), True))
    safe_n0_up = xp.where(is_up[:, :, None] & active_w, safe_n0, 1.0)
    safe_n1_up = xp.where(is_up[:, :, None] & active_w & xp.isfinite(n1_up) & (n1_up > 0.0), n1_up, 1.0)

    q_pre_up = (
        rt
        * ds_up
        * xp.sum(
            xp.where(active_w, w * phi_ratio(safe_n0_up, xp.where(is_up, safe_in, 1.0)[:, :, None], xp=xp), 0.0),
            axis=2,
        )
    )
    gamma_n0 = gamma[:, :, None] * safe_n0_up
    phi_gamma = xp.where(gamma_n0 > 0.0, phi_ratio(gamma_n0, safe_n1_up, xp=xp), 1.0)
    q_ret_up = rt * xp.sum(
        xp.where(
            active_w,
            safe_n1_up
            * (
                (1.0 - w) * phi_ratio(safe_n0_up, safe_n1_up, xp=xp)
                + w * phi_gamma
            ),
            0.0,
        ),
        axis=2,
    )

    # -------------------- Secretion branch (dS < 0, M = -dS > 0) --------------------
    m_sec = xp.where(is_sec & xp.isfinite(ds), -ds, 0.0)  # [S_g, P]
    safe_in_sec = xp.where(is_sec, safe_in, 1.0)
    eta = m_sec / safe_in_sec  # [S_g, P]
    piv_sec = xp.argmax(xp.broadcast_to(w, (s_g, p_cnt, k_st)), axis=2)  # [S_g, P]
    is_piv_sec = xp.arange(k_st)[None, None, :] == piv_sec[:, :, None]
    credit_raw = w * m_sec[:, :, None]
    other_credit = xp.sum(xp.where(is_piv_sec, 0.0, credit_raw), axis=2, keepdims=True)
    credit = xp.where(is_piv_sec, m_sec[:, :, None] - other_credit, credit_raw)
    credit = xp.where(active_w, credit, 0.0)
    n1_sec = n0 + credit
    sec_pos_ok = xp.all(
        xp.where(is_sec[:, :, None] & active_w, (n1_sec > 0.0) & xp.isfinite(n1_sec), True)
    )
    safe_n0_sec = xp.where(is_sec[:, :, None] & active_w, safe_n0, 1.0)
    safe_n1_sec = xp.where(is_sec[:, :, None] & active_w & xp.isfinite(n1_sec) & (n1_sec > 0.0), n1_sec, 1.0)

    q_pre_sec = (
        rt
        * safe_in_sec
        * xp.sum(
            xp.where(
                active_w,
                w * secretion_jensen_f(safe_n0_sec / safe_in_sec[:, :, None], eta[:, :, None], xp=xp),
                0.0,
            ),
            axis=2,
        )
    )
    q_ret_sec = rt * xp.sum(
        xp.where(
            active_w,
            safe_n1_sec
            * (
                (1.0 - w) * phi_ratio(safe_n0_sec, safe_n1_sec, xp=xp)
                + w * phi_ratio(safe_n0_sec + m_sec[:, :, None], safe_n1_sec, xp=xp)
            ),
            0.0,
        ),
        axis=2,
    )

    # -------------------- Combine branches with exact zero-uptake gate --------------------
    delta_n = xp.where(is_up[:, :, None], -debit, xp.where(is_sec[:, :, None], credit, 0.0))
    q_stencil_sp = xp.where(is_up, q_pre_up + q_ret_up, xp.where(is_sec, q_pre_sec + q_ret_sec, 0.0))

    any_nonzero = xp.any(nonzero)
    if xp is np:
        if bool(any_nonzero):
            flat_new = flat.copy()
            s_idx = np.arange(s_g, dtype=np.int64)[:, None, None]
            np.add.at(flat_new, (s_idx, indices[None, :, :]), delta_n)
        else:
            flat_new = flat.copy()
    else:
        s_idx = xp.arange(s_g, dtype=xp.int64)[:, None, None]
        updated = flat.at[s_idx, indices[None, :, :]].add(delta_n)
        flat_new = xp.where(any_nonzero, updated, flat)

    grid_new = flat_new.reshape((s_g, nz, ny, nx))
    q_stencil_p = species_sum(q_stencil_sp, xp=xp)  # [P]
    df_stage_p = species_sum(df_stage_sp, xp=xp)  # [P]
    mag_stage_s = xp.sum(mag_stage_chem_sp + xp.abs(q_stencil_sp), axis=1)  # [S_g]

    grid_ok = xp.all(xp.isfinite(grid_new) & (grid_new > 0.0))
    heat_ok = xp.all(xp.isfinite(q_stencil_sp) & (q_stencil_sp >= -HEAT_FLOOR_PJ))
    df_ok = xp.all(xp.isfinite(df_stage_sp) & xp.isfinite(mag_stage_chem_sp))
    ok = in_ok & out_ok & n0_ok & up_pos_ok & sec_pos_ok & grid_ok & heat_ok & df_ok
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
    return xp.zeros((n_voxels,), dtype=xp.float64).at[idx_s].add(val_s)


def _canonical_scatter_add_batched(n_voxels: int, indices_flat, values_batched, *, xp):
    """Order-invariant batched scatter-add of (indices_flat [M], values_batched [S_g, M]) into
    a zero-initialized [S_g, n_voxels] float64 buffer.

    Sorts each species row independently by (voxel_index, abs(value), value) before accumulating
    into zero, guaranteeing 0-ULP bitwise permutation invariance across all P! port orders.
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
    return xp.zeros((s_g, n_voxels), dtype=xp.float64).at[s_idx, idx_s].add(val_s)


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


def compute_overlap_partitions(indices, weights, n_voxels: int, *, xp):
    """Compute O(V + PK log(PK)) order-invariant voxel overlap sums W_v and per-port scalar
    volume-partition factors sigma_p = (max_{k: w_{p,k} > 0} max(1.0, W_{v_{p,k}}))^{-1} in [1/P, 1].

    Guarantees W_tilde_v = sum_p sigma_p w_{p,v} <= min(1, W_v) <= 1 unconditionally
    (docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §2.3 Lemma 1) without O(P^2 K^2) tensors, and
    accumulates W_v in canonical sorted order for 0-ULP bitwise permutation invariance across all
    P! port declaration orders.

    `indices`, `weights`: [P, K]; `n_voxels`: total flat voxel count V = Nx * Ny * Nz.
    Returns (sigma [P], w_vox [V]).
    """
    idx_ok = xp.all((indices >= 0) & (indices < n_voxels))
    w_ok = xp.all(xp.isfinite(weights) & (weights >= 0.0))
    safe_idx = xp.where((indices >= 0) & (indices < n_voxels), indices, 0)
    safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)

    w_vox = _canonical_scatter_add_1d(n_voxels, safe_idx.reshape(-1), safe_w.reshape(-1), xp=xp)

    active = safe_w > 0.0
    w_gathered = w_vox[safe_idx]  # [P, K]
    denom = xp.max(xp.where(active, xp.maximum(1.0, w_gathered), 1.0), axis=1)  # [P]
    valid = idx_ok & w_ok & xp.all(xp.isfinite(denom) & (denom >= 1.0))
    sigma = xp.where(valid, 1.0 / denom, xp.nan)
    return sigma, w_vox


def sample_ports_partitioned(grid, indices, weights, sigma, *, xp):
    """Sample Law A* volume-partitioned footprint stocks n_stage_in [S_g, P] directly from
    raw grid [S_g, Nz, Ny, Nx]:

        n_{s,o_p}^{in} = sigma_p * sum_k w_{p,k} * N_{s,v_{p,k}} = (sigma_p * V_vox) * C_{s,p}^{sample}.
    """
    return sigma[None, :] * sample_ports(grid, indices, weights, xp=xp)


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
    in_ok = xp.all(xp.isfinite(n_stage_in) & (n_stage_in > 0.0))
    out_ok = xp.all(xp.isfinite(n_stage_out) & (n_stage_out > 0.0))

    safe_idx = xp.where((indices >= 0) & (indices < n_vox), indices, 0)
    safe_w = xp.where(xp.isfinite(weights) & (weights >= 0.0), weights, 0.0)
    safe_sigma = xp.where(xp.isfinite(sigma) & (sigma > 0.0) & (sigma <= 1.0), sigma, 1.0)
    safe_in = xp.where(xp.isfinite(n_stage_in) & (n_stage_in > 0.0), n_stage_in, 1.0)
    safe_out = xp.where(xp.isfinite(n_stage_out) & (n_stage_out > 0.0), n_stage_out, 1.0)

    flat = grid.reshape((s_g, n_vox))
    safe_flat = xp.where(xp.isfinite(flat) & (flat > 0.0), flat, 1.0)
    n0 = flat[:, safe_idx]  # [S_g, P, K]
    n0_ok = xp.all(xp.isfinite(n0) & (n0 > 0.0))
    safe_n0 = safe_flat[:, safe_idx]  # [S_g, P, K]

    w = safe_w[None, :, :]  # [1, P, K]
    active_w = w > 0.0
    w_tilde = safe_sigma[None, :, None] * w  # [1, P, K]
    v_eff = safe_sigma[None, :] * voxel_volume_pL  # [1, P]

    ds = safe_in - safe_out  # [S_g, P], > 0 uptake, < 0 secretion
    nonzero = ds != 0.0
    is_up = ds > 0.0
    is_sec = ds < 0.0

    # Exact staging-node inner free-energy change at effective volume V_{o_p}^{eff} = sigma_p V_vox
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
    # alpha_{s,p,k} = (sigma_p * w_{p,k} * N_{s,v_{p,k}}) / n_{s,o_p}^{in}
    alpha = xp.where(is_up[:, :, None] & active_w, w_tilde * safe_n0, 0.0) / safe_in_up[:, :, None]
    piv_up = xp.argmax(alpha, axis=2)  # [S_g, P]
    is_piv_up = xp.arange(k_st)[None, None, :] == piv_up[:, :, None]
    debit_raw = alpha * ds_up[:, :, None]
    other_debit = xp.sum(xp.where(is_piv_up, 0.0, debit_raw), axis=2, keepdims=True)
    debit = xp.where(is_piv_up, ds_up[:, :, None] - other_debit, debit_raw)
    debit = xp.where(active_w, debit, 0.0)

    # C_k / C_p^{sample} = (sigma_p * N_k) / n_in (avoids dividing n_in by sigma_p)
    sig_n0_up = xp.where(is_up[:, :, None] & active_w, safe_sigma[None, :, None] * safe_n0, 1.0)
    q_pre_up = (
        rt
        * ds_up
        * xp.sum(
            xp.where(active_w, w * phi_ratio(sig_n0_up, safe_in_up[:, :, None], xp=xp), 0.0),
            axis=2,
        )
    )
    tilde_n_up = gamma[:, :, None] * safe_n0  # [S_g, P, K]

    # -------------------- Secretion branch (dS < 0, M = -dS > 0) --------------------
    m_sec = xp.where(is_sec, -ds, 0.0)  # [S_g, P]
    safe_in_sec = xp.where(is_sec, safe_in, 1.0)
    # Guard huge eta (> 1e100) BEFORE dividing: for eta >= 1e100, (1 + eta)*phi((u+eta)/(1+eta))
    # = O(1/eta) < 1e-100, so f_sec(u, eta) == phi(u) to well beyond FP64 precision with 0 warnings.
    huge_eta = is_sec & (safe_in_sec <= m_sec * 1e-100)
    safe_eta_num = xp.where(is_sec & ~huge_eta, m_sec, 0.0)
    safe_eta_den = xp.where(is_sec & ~huge_eta, safe_in_sec, 1.0)
    eta = safe_eta_num / safe_eta_den  # [S_g, P], strictly finite in [0, 1e100]
    piv_sec = xp.argmax(xp.broadcast_to(w, (s_g, p_cnt, k_st)), axis=2)  # [S_g, P]
    is_piv_sec = xp.arange(k_st)[None, None, :] == piv_sec[:, :, None]
    credit_raw = w * m_sec[:, :, None]
    other_credit = xp.sum(xp.where(is_piv_sec, 0.0, credit_raw), axis=2, keepdims=True)
    credit = xp.where(is_piv_sec, m_sec[:, :, None] - other_credit, credit_raw)
    credit = xp.where(active_w, credit, 0.0)

    sig_n0_sec = xp.where(is_sec[:, :, None] & active_w, safe_sigma[None, :, None] * safe_n0, 1.0)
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
    sec_div_ok = xp.all(xp.where(is_sec, m_sec < safe_sigma[None, :] * 1e300, True))
    safe_m_sec_div = xp.where(is_sec & (m_sec < safe_sigma[None, :] * 1e300), m_sec, 0.0)
    tilde_n_sec = safe_n0 + (safe_m_sec_div / safe_sigma[None, :])[:, :, None]  # [S_g, P, K]

    # -------------------- Combine per-port slot debits (positive = from_field) --------------------
    slot_debit = xp.where(
        is_up[:, :, None],
        debit,
        xp.where(is_sec[:, :, None], -credit, 0.0),
    )  # [S_g, P, K]
    delta_n = -slot_debit  # [S_g, P, K]
    w_tilde_act = xp.where(nonzero[:, :, None] & active_w, w_tilde, 0.0)  # [S_g, P, K]

    # -------------------- Canonical order-invariant zero-buffer voxel scatter-add --------------------
    any_nonzero = xp.any(nonzero)
    idx_flat = safe_idx.reshape(-1)  # [P * K]
    delta_flat = delta_n.reshape((s_g, p_cnt * k_st))
    w_act_flat = w_tilde_act.reshape((s_g, p_cnt * k_st))
    if xp is np:
        if bool(any_nonzero):
            delta_total = _canonical_scatter_add_batched(n_vox, idx_flat, delta_flat, xp=np)
            w_tilde_act_vox = _canonical_scatter_add_batched(n_vox, idx_flat, w_act_flat, xp=np)
            flat_new = safe_flat + delta_total
        else:
            w_tilde_act_vox = np.zeros((s_g, n_vox), dtype=np.float64)
            flat_new = safe_flat.copy()
    else:
        delta_total = _canonical_scatter_add_batched(n_vox, idx_flat, delta_flat, xp=xp)
        w_tilde_act_vox_raw = _canonical_scatter_add_batched(n_vox, idx_flat, w_act_flat, xp=xp)
        flat_new = xp.where(any_nonzero, safe_flat + delta_total, safe_flat)
        w_tilde_act_vox = xp.where(
            any_nonzero,
            w_tilde_act_vox_raw,
            xp.zeros((s_g, n_vox), dtype=xp.float64),
        )

    part_ok = xp.all(
        xp.isfinite(w_tilde_act_vox)
        & (w_tilde_act_vox <= 1.0 + PARTITION_SLACK_ULPS * np.finfo(float).eps)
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
    tilde_ok = xp.all(
        xp.where(is_up[:, :, None] & active_w, xp.isfinite(tilde_n) & (tilde_n >= 0.0), True)
    ) & xp.all(xp.where(is_sec[:, :, None] & active_w, tilde_pos, True))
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
    w_rem_vox = xp.maximum(0.0, 1.0 - w_tilde_act_vox)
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
    debit_ok = xp.all(xp.isfinite(slot_debit))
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
    grid_out = xp.where(ok, grid_new, grid)
    slot_debit_out = xp.where(ok, slot_debit, 0.0)
    return grid_out, q_stencil_p, df_stage_p, mag_stage_s, slot_debit_out, ok
