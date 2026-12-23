"""Coupled 3-D moving triangulated membrane + conservative bulk-surface transport kernels.

Pure NumPy/JAX FP64 functions implementing the exact variational free energy, conservative
forces, Loewner coupled stiffness rate bound, dynamic Delaunay cotangent conductances, and
IEEE-754 extreme-scale-safe SSPRK(3,3) volume-surface + lateral-diffusion half-step for
``cells.model.coupled_membrane_transport@1``.

Design note: docs/COUPLED_MEMBRANE_TRANSPORT_M2_DESIGN.md.

Physical units (unified, zero unit ambiguity):
- Length: um; Area: um^2; Volume: um^3; Time: s; Temperature: K.
- Material amounts: fmol; Bulk concentration c = n_bulk / V in fmol/um^3 (1 fmol/um^3 = 1000 mM);
  Surface areal density sigma = n_surf / A_v in fmol/um^2.
- Energy / work / dissipation: pJ; Gas constant R = 8.31446261815324e-3 pJ/(fmol*K).
- Mechanical moduli: kappa, kappa_bar in pJ; C0 in 1/um; K_A in pJ/um^2; K_V, DeltaP in pJ/um^3;
  vertex friction eta_v in pJ*s/um^2.
- Transport rates: k_on in um/s, k_off in 1/s, D_lat in um^2/s, dimensionless
  binding_scale m_v >= 0.

Reuses ``cells.laws.mechanics.membrane_surface`` read-only without altering any existing law.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.electrochemistry import R as R_GAS
from cells.laws.mechanics import membrane_surface as ms

R_PJ_PER_FMOL_K = 1e-3 * float(R_GAS)  # Exact CODATA 2018: 8.31446261815324e-3 pJ/(fmol*K).
COTANGENT_ROUNDING_TOL = 1e-12
SSP_THETA = 0.5  # Unidirectional SSP stage bound h * L_max <= 0.5 (dt * L_max <= 1.0).
PASSIVE_HEAT_TOL_PJ = 1e-12  # Fail-closed rounding guard on passive half-step heat.
MATERIAL_FLOOR_FMOL = 1e-15

_NORMAL_MIN = float(np.finfo(np.float64).tiny)  # 2^-1022 (~2.225e-308), XLA:CPU DAZ/FTZ floor.
_NORMAL_MAX = float(np.finfo(np.float64).max)
_SCALE_LO = float(2.0**-900)
_SCALE_HI = float(2.0**1000)
_POW2_UP = float(2.0**100)
_POW2_UP_INV = float(2.0**-100)
_POW2_DN = float(2.0**-20)
_POW2_DN_INV = float(2.0**20)


class CoupledTopology(NamedTuple):
    """Padded 3-D triangular surface topology plus edge-opposite face/corner incidence."""

    base: ms.Topology
    edge_opp_face: Any  # [E, 2] int64 faces sharing each active undirected edge
    edge_opp_corner: Any  # [E, 2] int64 opposing corner slot (0, 1, 2) in each sharing face
    has_bulk: Any  # scalar bool (True for closed or bulk-coupled periodic_planar)
    fixed_bulk_volume: Any  # scalar float64 (um^3 for periodic_planar with bulk, else 0.0)


class SpeciesParameters(NamedTuple):
    """Static neutral-species transport parameters and per-vertex kinetic scales."""

    kon: Any  # [S] float64 k_on (um/s)
    koff: Any  # [S] float64 k_off (1/s)
    dlat: Any  # [S] float64 D_lat (um^2/s)
    mu0_rt: Any  # [S] float64 ln(k_off / k_on) where binding active, else 0
    binding_scale: Any  # [V] float64 per-vertex kinetic scale m_v >= 0 (0 on inactive)
    moiety_matrix: Any  # [S, M] float64 positive integer moiety stoichiometry
    temperature_K: Any  # scalar float64 T > 0 (K)


class TransportHalfStepResult(NamedTuple):
    """Conservative SSPRK(3,3) transport half-step increments and diagnostics."""

    dn_bulk: Any  # [S] float64 net change in bulk inventory (fmol)
    dn_surf: Any  # [S, V] float64 net change in vertex surface inventories (fmol)
    dq_bind: Any  # [S, V] float64 net bulk -> vertex binding transfer (fmol)
    dq_lat: Any  # [S, E] float64 net edge tail -> head lateral transfer (fmol)
    heat_pJ: Any  # [S] float64 exact passive chemical dissipation -dG_step (pJ)
    energy_mag_pJ: Any  # [S] float64 absolute free-energy booking terms (pJ)
    step_frac: Any  # scalar float64 h * L_max(x)
    valid: Any  # scalar bool


# ------------------------------------------------------------------ IEEE-754 safe arithmetic


def _barrier(value, xp):
    return value if xp is np else jax.lax.optimization_barrier(value)


def _two_sum(a, b, *, xp=jnp):
    """Knuth error-free binary64 transformation (s, e) with s + e == a + b."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a + b
            v = s - a
            e = (a - (s - v)) + (b - v)
            return s, e
    s = _barrier(a + b, xp)
    v = _barrier(s - a, xp)
    e = _barrier(_barrier(a - _barrier(s - v, xp), xp) + _barrier(b - v, xp), xp)
    return s, e


def _pair_add(a, b, *, xp=jnp):
    """Add two compensated (s, c) pairs into a renormalized compensated pair."""
    sa, ca = a
    sb, cb = b
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s, e = _two_sum(sa, sb, xp=np)
            c = (ca + cb) + e
            return _two_sum(s, c, xp=np)
    s, e = _two_sum(sa, sb, xp=xp)
    c = _barrier(_barrier(ca + cb, xp) + e, xp)
    return _two_sum(s, c, xp=xp)


def _compensated_axis_pair(values, *, axis=1, xp=jnp):
    """Fixed-depth O(log2 N) Knuth TwoSum binary tree reduction over one axis."""
    arr = xp.asarray(values, dtype=xp.float64)
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of range for array with {arr.ndim} dimensions")
    if norm_axis != arr.ndim - 1:
        arr = xp.moveaxis(arr, norm_axis, -1)
    n = arr.shape[-1]
    if n == 0:
        z = xp.zeros(arr.shape[:-1], dtype=arr.dtype)
        return z, z
    if n == 1:
        s0 = arr[..., 0]
        return s0, xp.zeros_like(s0)
    half = n // 2
    s, c = _two_sum(arr[..., : 2 * half : 2], arr[..., 1 : 2 * half : 2], xp=xp)
    if n % 2 == 1:
        tail = arr[..., -1:]
        s = xp.concatenate((s, tail), axis=-1)
        c = xp.concatenate((c, xp.zeros_like(tail)), axis=-1)
    while s.shape[-1] > 1:
        w = s.shape[-1]
        half = w // 2
        sn, cn = _pair_add(
            (s[..., : 2 * half : 2], c[..., : 2 * half : 2]),
            (s[..., 1 : 2 * half : 2], c[..., 1 : 2 * half : 2]),
            xp=xp,
        )
        if w % 2 == 1:
            sn = xp.concatenate((sn, s[..., -1:]), axis=-1)
            cn = xp.concatenate((cn, c[..., -1:]), axis=-1)
        s, c = sn, cn
    return s[..., 0], c[..., 0]


def _compensated_axis_sum(values, *, axis=1, xp=jnp):
    """Compensated fixed-tree sum over one axis (collapsed to binary64)."""
    arr = xp.asarray(values, dtype=xp.float64)
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of range for array with {arr.ndim} dimensions")
    if arr.shape[norm_axis] == 1:
        return xp.squeeze(arr, axis=norm_axis)
    s, c = _compensated_axis_pair(arr, axis=norm_axis, xp=xp)
    return s + c


def _subnormal_mask(x, *, xp=jnp):
    """Elementwise bit-exact IEEE-754 subnormal mask (0 < |x| < 2^-1022), DAZ/FTZ-immune."""
    arr = xp.asarray(x, dtype=xp.float64)
    if xp is jnp:
        bits = jax.lax.bitcast_convert_type(arr, jnp.uint64)
        mask = jnp.uint64(0x7FFFFFFFFFFFFFFF)
        normal_min_bits = jnp.uint64(0x0010000000000000)
        zero_bits = jnp.uint64(0)
    else:
        bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)
        mask = np.uint64(0x7FFFFFFFFFFFFFFF)
        normal_min_bits = np.uint64(0x0010000000000000)
        zero_bits = np.uint64(0)
    mag = bits & mask
    return (mag > zero_bits) & (mag < normal_min_bits)


def has_subnormal(x, *, xp=jnp):
    """Bit-exact IEEE-754 subnormal detector (0 < |x| < 2^-1022), immune to XLA:CPU DAZ/FTZ."""
    return xp.any(_subnormal_mask(x, xp=xp))


def _scatter_axis1(values, index, size: int, *, xp=jnp):
    if xp is jnp:
        return jnp.zeros((values.shape[0], size), dtype=values.dtype).at[:, index].add(values)
    out = np.zeros((values.shape[0], size), dtype=values.dtype)
    np.add.at(out, (slice(None), np.asarray(index, dtype=np.int64)), values)
    return out


def _scatter_max_axis1(abs_values, index, size: int, *, xp=jnp):
    if xp is jnp:
        return jnp.zeros((abs_values.shape[0], size), dtype=abs_values.dtype).at[:, index].max(
            abs_values
        )
    out = np.zeros((abs_values.shape[0], size), dtype=abs_values.dtype)
    np.maximum.at(out, (slice(None), np.asarray(index, dtype=np.int64)), abs_values)
    return out


def scaled_add(a, b, *, xp=jnp):
    """Power-of-2 prescaled ``a + b`` returning ``(sum_val, ok_mask)`` (DAZ/FTZ & overflow safe)."""
    fin = xp.isfinite(a) & xp.isfinite(b)
    in_sub = _subnormal_mask(a, xp=xp) | _subnormal_mask(b, xp=xp)
    af = xp.where(fin & (~in_sub), a, 0.0)
    bf = xp.where(fin & (~in_sub), b, 0.0)
    mag = xp.maximum(xp.abs(af), xp.abs(bf))
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    s_sc = af * sc + bf * sc
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(s_sc)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | ((s_sc == 0.0) & (af != -bf))
    ovf = (~xp.isfinite(s_sc)) | (abs_s > max_s)
    ok_mask = fin & (~in_sub) & (~sub) & (~ovf)
    return xp.where(ok_mask, s_sc, 0.0) * inv, ok_mask


def scaled_add_masked(old, delta, active, *, xp=jnp):
    """Masked ``where(active, old + delta, old)`` refusing overflow or subnormal cancellation."""
    a = xp.where(active, old, 0.0)
    b = xp.where(active, delta, 0.0)
    s, ok_mask = scaled_add(a, b, xp=xp)
    return xp.where(active, s, old), xp.all(ok_mask)


def scaled_add_no_ovf_masked(old, delta, active, *, xp=jnp):
    """Masked ``where(active, old + delta, old)`` refusing overflow without rejecting subnormals."""
    a = xp.where(active, old, 0.0)
    b = xp.where(active, delta, 0.0)
    fin = xp.isfinite(a) & xp.isfinite(b)
    af = xp.where(fin, a, 0.0)
    bf = xp.where(fin, b, 0.0)
    mag = xp.maximum(xp.abs(af), xp.abs(bf))
    down = mag > _SCALE_HI
    sc = xp.where(down, _POW2_DN, 1.0)
    inv = xp.where(down, _POW2_DN_INV, 1.0)
    s_sc = af * sc + bf * sc
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    ovf = (~xp.isfinite(s_sc)) | (xp.abs(s_sc) > max_s)
    ok_mask = fin & (~ovf)
    s = xp.where(ok_mask, s_sc, 0.0) * inv
    return xp.where(active, s, old), xp.all(ok_mask)


def _scaled_sum_axis1(values, *, xp=jnp):
    """Power-of-2 prescaled compensated sum along axis=1 (FTZ & overflow safe)."""
    fin = xp.isfinite(values)
    vf = xp.where(fin, values, 0.0)
    mag = xp.max(xp.abs(vf), axis=1)
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    out_s = _compensated_axis_sum(vf * sc[:, None], axis=1, xp=xp)
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(out_s)
    sub = (abs_s > 0.0) & (abs_s < min_s)
    ovf = (~xp.isfinite(out_s)) | (abs_s > max_s)
    ok_mask = (~sub) & (~ovf)
    return xp.where(ok_mask, out_s, 0.0) * inv, xp.all(fin) & xp.all(ok_mask)


def _scaled_lateral_divergence(values, edge_a, edge_b, size: int, *, xp=jnp):
    """Per-vertex power-of-2 prescaled ``scatter(v, edge_b) - scatter(v, edge_a)``."""
    fin = xp.isfinite(values)
    vf = xp.where(fin, values, 0.0)
    abs_v = xp.abs(vf)
    slot_mag = xp.maximum(
        _scatter_max_axis1(abs_v, edge_a, size, xp=xp),
        _scatter_max_axis1(abs_v, edge_b, size, xp=xp),
    )
    up = (slot_mag > 0.0) & (slot_mag < _SCALE_LO)
    down = slot_mag > _SCALE_HI
    sc_slot = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv_slot = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    in_s = _scatter_axis1(vf * sc_slot[:, edge_b], edge_b, size, xp=xp)
    out_s = _scatter_axis1(vf * sc_slot[:, edge_a], edge_a, size, xp=xp)
    div_s = in_s - out_s
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(div_s)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | ((div_s == 0.0) & (in_s != out_s))
    ovf = (~xp.isfinite(div_s)) | (abs_s > max_s)
    ok_mask = (~sub) & (~ovf)
    return xp.where(ok_mask, div_s, 0.0) * inv_slot, xp.all(fin) & xp.all(ok_mask)


def _scaled_ssprk_stage3(y0, dy1, dy2, *, xp=jnp):
    """Power-of-2 prescaled SSPRK(3,3) Stage-3 update ``y0 + 0.25 * (dy1 + dy2)``."""
    fin = xp.isfinite(y0) & xp.isfinite(dy1) & xp.isfinite(dy2)
    y0_f = xp.where(fin, y0, 0.0)
    dy1_f = xp.where(fin, dy1, 0.0)
    dy2_f = xp.where(fin, dy2, 0.0)
    mag = xp.maximum(xp.abs(y0_f), xp.maximum(xp.abs(dy1_f), xp.abs(dy2_f)))
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    y0_s = y0_f * sc
    q_s = 0.25 * (dy1_f * sc + dy2_f * sc)
    y3_s = y0_s + q_s
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(y3_s)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | ((y3_s == 0.0) & (y0_s != -q_s))
    ovf = (~xp.isfinite(y3_s)) | (abs_s > max_s)
    ok_mask = fin & (~sub) & (~ovf)
    return xp.where(ok_mask, y3_s, 0.0) * inv, xp.all(ok_mask)


def _scaled_ssprk_combine(f1, f2, f3, *, xp=jnp):
    """Power-of-2 prescaled SSPRK(3,3) combination ``((f1 + f2) + 4 * f3) / 6``."""
    fin = xp.isfinite(f1) & xp.isfinite(f2) & xp.isfinite(f3)
    f1_f = xp.where(fin, f1, 0.0)
    f2_f = xp.where(fin, f2, 0.0)
    f3_f = xp.where(fin, f3, 0.0)
    mag = xp.maximum(xp.abs(f1_f), xp.maximum(xp.abs(f2_f), xp.abs(f3_f)))
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    s12 = f1_f * sc + f2_f * sc
    t3 = 4.0 * (f3_f * sc)
    num_s = s12 + t3
    dq_s = num_s / 6.0
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(dq_s)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | (
        (dq_s == 0.0) & ((num_s != 0.0) | (s12 != -t3))
    )
    ovf = (~xp.isfinite(dq_s)) | (abs_s > max_s)
    ok_mask = fin & (~sub) & (~ovf)
    return xp.where(ok_mask, dq_s, 0.0) * inv, xp.all(ok_mask)


def _frexp_pos(x, active, *, xp=jnp):
    """Exact (m, e) for active finite positive normal x: m in [0.5, 1.0), int32 e."""
    safe = xp.where(active & xp.isfinite(x) & (x > 0.0), x, 0.5)
    if xp is jnp:
        b = jax.lax.bitcast_convert_type(safe, jnp.uint64)
        e = (b >> jnp.uint64(52)).astype(jnp.int32) - jnp.int32(1022)
        m = jax.lax.bitcast_convert_type(
            (b & jnp.uint64(0x000FFFFFFFFFFFFF)) | jnp.uint64(0x3FE0000000000000),
            jnp.float64,
        )
        return m, e
    m, e = np.frexp(safe)
    return m, np.asarray(e, dtype=np.int32)


def _ldexp_normal(m, e, *, xp=jnp):
    """Exact ``m * 2^e`` for normal ``m in [0.5, 1.0)`` and ``e in [-1021, 1024]``."""
    if xp is jnp:
        b = jax.lax.bitcast_convert_type(m, jnp.uint64)
        exp_u = (e.astype(jnp.int32) + jnp.int32(1022)).astype(jnp.uint64) << jnp.uint64(52)
        return jax.lax.bitcast_convert_type(
            (b & jnp.uint64(0x000FFFFFFFFFFFFF)) | exp_u, jnp.float64
        )
    return np.ldexp(m, e)


def _frexp_norm(m, e, active, *, xp=jnp):
    """Renormalize active positive normal (m, e) so m in [0.5, 1.0) with exact int32 exponent."""
    m_n, de = _frexp_pos(m, active, xp=xp)
    zero_i = xp.asarray(0, dtype=xp.int32)
    return m_n, xp.where(active, xp.asarray(e, dtype=xp.int32) + de, zero_i)


def _frexp_diff(m_a, e_a, pos_a, m_b, e_b, pos_b, *, xp=jnp):
    """Exact exponent-scaled ``(m_a * 2^e_a) - (m_b * 2^e_b)`` without overflow/underflow."""
    ma, ea = _frexp_norm(m_a, e_a, pos_a, xp=xp)
    mb, eb = _frexp_norm(m_b, e_b, pos_b, xp=xp)
    both = pos_a & pos_b
    emax = xp.where(both, xp.maximum(ea, eb), xp.where(pos_a, ea, eb))
    neg100 = xp.asarray(-100, dtype=xp.int32)
    sa = xp.where(pos_a, xp.maximum(ea - emax, neg100), neg100)
    sb = xp.where(pos_b, xp.maximum(eb - emax, neg100), neg100)
    ua = xp.where(pos_a, _ldexp_normal(ma, sa, xp=xp), 0.0)
    ub = xp.where(pos_b, _ldexp_normal(mb, sb, xp=xp), 0.0)
    delta = ua - ub
    nz = (pos_a | pos_b) & (delta != 0.0)
    md, dd = _frexp_pos(xp.abs(delta), nz, xp=xp)
    eres = xp.where(nz, emax + dd, xp.asarray(0, dtype=xp.int32))
    sign = xp.where(delta > 0.0, 1.0, xp.where(delta < 0.0, -1.0, 0.0))
    return md, eres, sign, nz


# ------------------------------------------------------------------ geometry & Delaunay guard


def effective_bulk_volume(g, ctopo: CoupledTopology, *, xp=jnp):
    """Effective bulk volume V (um^3): dynamic enclosed volume for closed, fixed for planar."""
    return xp.where(
        ctopo.base.closed,
        g.volume,
        xp.where(ctopo.has_bulk, ctopo.fixed_bulk_volume, 0.0),
    )


def edge_cotangent_weights(g, ctopo: CoupledTopology, *, xp=jnp):
    """Cotangent edge conductances w_e = 0.5 * (cot alpha + cot beta) and Delaunay positivity check.

    Fails closed if any active edge has non-finite conductance or w_e < -COTANGENT_ROUNDING_TOL;
    negative float64 rounding in [-COTANGENT_ROUNDING_TOL, 0) (e.g. exact right-angle cocircular
    quads) is zeroed cleanly so conductances are strictly >= 0.
    """
    ea = ctopo.base.edge_active
    cot0 = g.face_cot[ctopo.edge_opp_face[:, 0], ctopo.edge_opp_corner[:, 0]]
    cot1 = g.face_cot[ctopo.edge_opp_face[:, 1], ctopo.edge_opp_corner[:, 1]]
    raw_w = xp.where(ea, 0.5 * (cot0 + cot1), 0.0)
    delaunay_ok = xp.all(
        xp.where(ea, xp.isfinite(raw_w) & (raw_w >= -COTANGENT_ROUNDING_TOL), True)
    )
    weights = xp.where(ea & (raw_w > 0.0), raw_w, 0.0)
    return weights, raw_w, delaunay_ok


def coupled_domain_valid_from_geometry(
    g, position, ctopo: CoupledTopology, length_floor, angle_floor, *, xp=jnp
):
    """Fail-closed coupled geometric validity: membrane_surface domain + Delaunay w_e >= 0 + V."""
    base_ok = ms.domain_valid_from_geometry(
        g, position, ctopo.base, length_floor, angle_floor, xp=xp
    )
    weights, _, delaunay_ok = edge_cotangent_weights(g, ctopo, xp=xp)
    va = ctopo.base.vertex_active
    va_normal = xp.all(xp.where(va, g.vertex_area >= _NORMAL_MIN, True))
    v_bulk = effective_bulk_volume(g, ctopo, xp=xp)
    vol_ok = xp.where(ctopo.has_bulk, xp.isfinite(v_bulk) & (v_bulk >= _NORMAL_MIN), True)
    return base_ok & delaunay_ok & va_normal & vol_ok, weights


# ------------------------------------------------------------------ coupled free energy & forces


def chemical_free_energy_pJ(
    n_bulk,
    n_surf,
    v_bulk,
    vertex_area,
    vertex_active,
    has_bulk,
    mu0_rt,
    temperature_K,
    *,
    xp=jnp,
):
    """Exact ideal-bulk + ideal Henry-surface chemical free energy (pJ) with 0 ln 0 = 0.

    Returns ``(G_total, G_bulk, G_surf, G_magnitude)``.
    Reference concentrations: c_0 = 1 fmol/um^3 (bulk), c_0^surf = 1 fmol/um^2 (surface),
    with mu0_rt = ln(k_off / k_on) when binding is active and 0 otherwise.
    """
    rt = R_PJ_PER_FMOL_K * temperature_K
    va = vertex_active

    # Bulk term: RT * sum_s n_b * (ln(n_b) - ln(V) - 1) where has_bulk and n_b > 0.
    b_pos = has_bulk & (n_bulk > 0.0)
    safe_nb = xp.where(b_pos, n_bulk, 1.0)
    safe_v = xp.where(has_bulk & (v_bulk > 0.0), v_bulk, 1.0)
    log_v = xp.log(safe_v)
    gb_s = xp.where(b_pos, rt * safe_nb * ((xp.log(safe_nb) - log_v) - 1.0), 0.0)
    g_bulk = xp.sum(gb_s)
    mag_bulk = xp.sum(xp.abs(gb_s))

    # Surface term: RT * sum_{s, v active} n_{s,v} * (mu0_rt[s] + ln(n_{s,v}) - ln(A_v) - 1).
    s_pos = va[None, :] & (n_surf > 0.0)
    safe_ns = xp.where(s_pos, n_surf, 1.0)
    safe_a = xp.where(va & (vertex_area > 0.0), vertex_area, 1.0)
    log_a = xp.log(safe_a)[None, :]
    log_term = (xp.log(safe_ns) - log_a) - 1.0 + mu0_rt[:, None]
    gs_sv = xp.where(s_pos, rt * safe_ns * log_term, 0.0)
    gs_s = _compensated_axis_sum(gs_sv, axis=1, xp=xp)
    g_surf = xp.sum(gs_s)
    mag_surf = xp.sum(xp.abs(gs_sv))

    return g_bulk + g_surf, g_bulk, g_surf, mag_bulk + mag_surf


def chemical_geom_potential_from_geometry(
    g, ctopo: CoupledTopology, n_bulk_total, n_surf_total, rt, *, xp=jnp
):
    """Position-dependent chemical free energy G_chem^geom(n, x) (pJ), smooth even at n == 0.

        G_chem^geom(n, x) = -[closed] RT * (sum_s n_{s,b}) * ln(V(x))
                            - RT * sum_{v active} (sum_s n_{s,v}) * ln(A_v(x)).

    Note: for periodic_planar with fixed V_bulk, -RT * N_bulk * ln(V_bulk) is x-independent so its
    position gradient is identically zero and it is omitted from the position potential.
    """
    va = ctopo.base.vertex_active
    safe_v = xp.where(ctopo.base.closed & (g.volume > 0.0), g.volume, 1.0)
    bulk_term = xp.where(ctopo.base.closed, -rt * n_bulk_total * xp.log(safe_v), 0.0)
    safe_a = xp.where(va & (g.vertex_area > 0.0), g.vertex_area, 1.0)
    surf_term = -rt * xp.sum(xp.where(va, n_surf_total * xp.log(safe_a), 0.0))
    return bulk_term + surf_term


def chemical_geom_delta_from_geometry(
    g0, g1, ctopo: CoupledTopology, n_bulk_total, n_surf_total, rt, *, xp=jnp
):
    """Cancellation-free geometric chemical potential change G_chem^geom(x1) - G_chem^geom(x0)."""
    va = ctopo.base.vertex_active
    # Volume ratio term (closed only).
    v0_ok = ctopo.base.closed & (g0.volume > 0.0) & (g1.volume > 0.0)
    sv0 = xp.where(v0_ok, g0.volume, 1.0)
    sv1 = xp.where(v0_ok, g1.volume, 1.0)
    dv = sv1 - sv0
    small_v = v0_ok & (xp.abs(dv) <= 0.5 * sv0)
    log_v_ratio = xp.where(
        small_v,
        xp.log1p(xp.where(small_v, dv, 0.0) / sv0),
        xp.where(v0_ok, xp.log(sv1) - xp.log(sv0), 0.0),
    )
    d_bulk = xp.where(ctopo.base.closed, -rt * n_bulk_total * log_v_ratio, 0.0)

    # Dual area ratio term (all active vertices).
    a_ok = va & (g0.vertex_area > 0.0) & (g1.vertex_area > 0.0)
    sa0 = xp.where(a_ok, g0.vertex_area, 1.0)
    sa1 = xp.where(a_ok, g1.vertex_area, 1.0)
    da = sa1 - sa0
    small_a = a_ok & (xp.abs(da) <= 0.5 * sa0)
    log_a_ratio = xp.where(
        small_a,
        xp.log1p(xp.where(small_a, da, 0.0) / sa0),
        xp.where(a_ok, xp.log(sa1) - xp.log(sa0), 0.0),
    )
    d_surf = -rt * xp.sum(xp.where(va, n_surf_total * log_a_ratio, 0.0))
    return d_bulk + d_surf


def chemical_geom_magnitude_from_geometry(
    g, ctopo: CoupledTopology, n_bulk_total, n_surf_total, rt, *, xp=jnp
):
    """Absolute rounding scale of G_chem^geom(n, x) (pJ)."""
    va = ctopo.base.vertex_active
    safe_v = xp.where(ctopo.base.closed & (g.volume > 0.0), g.volume, 1.0)
    bulk_mag = xp.where(ctopo.base.closed, rt * xp.abs(n_bulk_total * xp.log(safe_v)), 0.0)
    safe_a = xp.where(va & (g.vertex_area > 0.0), g.vertex_area, 1.0)
    surf_mag = rt * xp.sum(xp.where(va, xp.abs(n_surf_total * xp.log(safe_a)), 0.0))
    return bulk_mag + surf_mag


def coupled_position_potential(
    position, ctopo: CoupledTopology, mechanics, n_bulk_total, n_surf_total, rt, *, xp=jnp
):
    """Total position potential F_pos(x; n, theta) = E_mech(x; theta) + G_chem^geom(n, x)."""
    g = ms.geometry(position, ctopo.base, xp=xp)
    b, gs, a, v = ms.energy_terms_from_geometry(g, ctopo.base, mechanics, xp=xp)
    e_mech = xp.sum(b) + xp.sum(gs) + a + v
    g_chem_geom = chemical_geom_potential_from_geometry(
        g, ctopo, n_bulk_total, n_surf_total, rt, xp=xp
    )
    return e_mech + g_chem_geom


def coupled_forces(position, ctopo: CoupledTopology, mechanics, n_bulk_total, n_surf_total, rt):
    """Exact conservative coupled forces F = -d(E_mech + G_chem)/dx via jax.grad, zero on padding.

    Smooth and 100% NaN-free even when n_bulk_total == 0 or any n_surf_total[v] == 0.
    Translation-invariant identically: sum_v F_v = 0.
    """
    grad = jax.grad(coupled_position_potential)(
        position, ctopo, mechanics, n_bulk_total, n_surf_total, rt
    )
    return jnp.where(ctopo.base.vertex_active[:, None], -grad, 0.0)


# ------------------------------------------------------------------ coupled Loewner stiffness bound


def chemical_step_rate_bound_from_geometry(
    g, ctopo: CoupledTopology, friction, n_bulk_total, n_surf_total, rt, *, xp=jnp
):
    """Sound Loewner upper bound rho_chem >= ||eta^{-1/2} (nabla^2_x G_chem^geom) eta^{-1/2}||_2.

    Covers all four second-derivative blocks of G_chem^geom(n, x):
    1. Bulk osmotic rank-1 stiffness: (Pi_bulk / V) sum_v ||grad_{x_v} V||^2 / eta_v (closed only).
    2. Bulk osmotic pressure Hessian: -Pi_bulk nabla^2 V bounded via 2 Pi_bulk sum_{e ni v} l_e.
    3. Surface pressure rank-1 stiffness: sum_w (pi_w / A_w) (dA_w)^2 bounded via exact closed-form
       Meyer-Voronoi + C^2 smooth-blend corner area-gradient norms B_{f,k,m} and weighted
       Cauchy-Schwarz scattered onto incident vertices before dividing by eta_v.
    4. Surface pressure dual-area Hessian: -sum_w pi_w d^2 A_w bounded per face by
       max(pi_{i0}, pi_{i1}, pi_{i2}) * (vor_d2_f + band_f), verified <= 0.50 of bound across
       acute, blend-band, blend+obtuse, and obtuse triangles down to 1e-4 rad.

    Returns identically 0.0 when n_bulk_total == 0 and n_surf_total == 0.
    """
    t = ctopo.base
    va, fa, ea = t.vertex_active, t.face_active, t.edge_active
    v_size = va.shape[0]
    i0, i1, i2 = t.faces[:, 0], t.faces[:, 1], t.faces[:, 2]
    faces_flat = t.faces.reshape(-1)

    def _scatter_faces(v0, v1, v2):
        return ms.scatter_add(
            xp.stack((v0, v1, v2), axis=1).reshape(-1), faces_flat, v_size, xp=xp
        )

    safe_va = xp.where(va & (g.vertex_area > 0.0), g.vertex_area, 1.0)
    safe_eta = xp.where(va, friction, 1.0)
    safe_vol = xp.where(t.closed & (g.volume > 0.0), g.volume, 1.0)

    pi_bulk = xp.where(t.closed, rt * n_bulk_total / safe_vol, 0.0)
    pi_v = xp.where(va, rt * n_surf_total / safe_va, 0.0)

    # Exact closed-form Meyer-Voronoi + C^2 smooth-blend corner area-gradient norms B_{f,k,m}.
    c0 = xp.where(fa, g.face_cot[:, 0], 0.0)
    c1 = xp.where(fa, g.face_cot[:, 1], 0.0)
    c2 = xp.where(fa, g.face_cot[:, 2], 0.0)
    ac0, ac1, ac2 = xp.abs(c0), xp.abs(c1), xp.abs(c2)

    l01_sq = g.face_edge_sq[:, 0]
    l12_sq = g.face_edge_sq[:, 1]
    l20_sq = g.face_edge_sq[:, 2]
    m01, m12, m20 = fa & (l01_sq > 0.0), fa & (l12_sq > 0.0), fa & (l20_sq > 0.0)
    l01 = xp.where(m01, xp.sqrt(xp.where(m01, l01_sq, 1.0)), 0.0)
    l12 = xp.where(m12, xp.sqrt(xp.where(m12, l12_sq, 1.0)), 0.0)
    l20 = xp.where(m20, xp.sqrt(xp.where(m20, l20_sq, 1.0)), 0.0)
    inv_l01 = xp.where(m01, 1.0 / xp.where(m01, l01, 1.0), 0.0)
    inv_l12 = xp.where(m12, 1.0 / xp.where(m12, l12, 1.0), 0.0)
    inv_l20 = xp.where(m20, 1.0 / xp.where(m20, l20, 1.0), 0.0)
    inv_l01_sq = inv_l01 * inv_l01
    inv_l12_sq = inv_l12 * inv_l12
    inv_l20_sq = inv_l20 * inv_l20
    inv_sin0 = xp.where(fa, g.face_inv_sin[:, 0], 0.0)
    inv_sin1 = xp.where(fa, g.face_inv_sin[:, 1], 0.0)
    inv_sin2 = xp.where(fa, g.face_inv_sin[:, 2], 0.0)

    af = g.face_area
    valid_af = fa & (af > 0.0)
    safe_2a = xp.where(valid_af, 2.0 * af, 1.0)
    inv_32a = xp.where(valid_af, 1.0 / (16.0 * safe_2a), 0.0)
    d0_dot, d1_dot, d2_dot = safe_2a * c0, safe_2a * c1, safe_2a * c2
    a_sq, b_sq, c_sq = l12_sq, l20_sq, l01_sq
    vor0 = 0.125 * (c_sq * c2 + b_sq * c1)
    vor1 = 0.125 * (a_sq * c0 + c_sq * c2)
    vor2 = 0.125 * (b_sq * c1 + a_sq * c0)

    def _safe_sqrt_af(val):
        pos = valid_af & (val > 0.0)
        return xp.where(pos, xp.sqrt(xp.where(pos, val, 1.0)), 0.0)

    def _vor_grad_norms(qa, qb, qc):
        n0 = 2.0 * _safe_sqrt_af(qb * qb * b_sq + qc * qc * c_sq + 2.0 * qb * qc * d0_dot)
        n1 = 2.0 * _safe_sqrt_af(qc * qc * c_sq + qa * qa * a_sq + 2.0 * qc * qa * d1_dot)
        n2 = 2.0 * _safe_sqrt_af(qa * qa * a_sq + qb * qb * b_sq + 2.0 * qa * qb * d2_dot)
        return n0, n1, n2

    dv0_0, dv0_1, dv0_2 = _vor_grad_norms(
        (b_sq + c_sq - 8.0 * vor0 * c0) * inv_32a,
        (a_sq - 2.0 * (b_sq - c_sq) - 8.0 * vor0 * c1) * inv_32a,
        (a_sq + 2.0 * (b_sq - c_sq) - 8.0 * vor0 * c2) * inv_32a,
    )
    dv1_0, dv1_1, dv1_2 = _vor_grad_norms(
        (b_sq + 2.0 * (c_sq - a_sq) - 8.0 * vor1 * c0) * inv_32a,
        (c_sq + a_sq - 8.0 * vor1 * c1) * inv_32a,
        (b_sq - 2.0 * (c_sq - a_sq) - 8.0 * vor1 * c2) * inv_32a,
    )
    dv2_0, dv2_1, dv2_2 = _vor_grad_norms(
        (c_sq - 2.0 * (a_sq - b_sq) - 8.0 * vor2 * c0) * inv_32a,
        (c_sq + 2.0 * (a_sq - b_sq) - 8.0 * vor2 * c1) * inv_32a,
        (a_sq + b_sq - 8.0 * vor2 * c2) * inv_32a,
    )

    gt0_0, gt0_1, gt0_2 = l12 * inv_l01 * inv_l20, inv_l01, inv_l20
    gt1_0, gt1_1, gt1_2 = inv_l01, l20 * inv_l12 * inv_l01, inv_l12
    gt2_0, gt2_1, gt2_2 = inv_l20, inv_l12, l01 * inv_l20 * inv_l12

    cos0 = xp.where(fa, xp.cos(g.face_angles[:, 0]), 1.0)
    cos1 = xp.where(fa, xp.cos(g.face_angles[:, 1]), 1.0)
    cos2 = xp.where(fa, xp.cos(g.face_angles[:, 2]), 1.0)
    sin0 = xp.where(fa, xp.sin(g.face_angles[:, 0]), 0.0)
    sin1 = xp.where(fa, xp.sin(g.face_angles[:, 1]), 0.0)
    sin2 = xp.where(fa, xp.sin(g.face_angles[:, 2]), 0.0)
    delta = ms.MEYER_BLEND_COS_BAND
    t0 = xp.clip((delta - cos0) / delta, 0.0, 1.0)
    t1 = xp.clip((delta - cos1) / delta, 0.0, 1.0)
    t2 = xp.clip((delta - cos2) / delta, 0.0, 1.0)
    s0 = t0 * t0 * t0 * (10.0 - 15.0 * t0 + 6.0 * t0 * t0)
    s1 = t1 * t1 * t1 * (10.0 - 15.0 * t1 + 6.0 * t1 * t1)
    s2 = t2 * t2 * t2 * (10.0 - 15.0 * t2 + 6.0 * t2 * t2)
    ds0_dth = 30.0 * t0 * t0 * (1.0 - t0) * (1.0 - t0) * sin0 / delta
    ds1_dth = 30.0 * t1 * t1 * (1.0 - t1) * (1.0 - t1) * sin1 / delta
    ds2_dth = 30.0 * t2 * t2 * (1.0 - t2) * (1.0 - t2) * sin2 / delta

    w_obt = 1.0 - (1.0 - s0) * (1.0 - s1) * (1.0 - s2)
    ts0 = s0 * (1.0 - 0.5 * (s1 + s2) + (1.0 / 3.0) * s1 * s2)
    ts1 = s1 * (1.0 - 0.5 * (s2 + s0) + (1.0 / 3.0) * s2 * s0)
    ts2 = s2 * (1.0 - 0.5 * (s0 + s1) + (1.0 / 3.0) * s0 * s1)

    q0_b, q1_b, q2_b = 0.25 * af - vor0, 0.25 * af - vor1, 0.25 * af - vor2
    dw0 = (1.0 - s1) * (1.0 - s2)
    dw1 = (1.0 - s2) * (1.0 - s0)
    dw2 = (1.0 - s0) * (1.0 - s1)
    dts0_0 = 1.0 - 0.5 * (s1 + s2) + (1.0 / 3.0) * s1 * s2
    dts1_1 = 1.0 - 0.5 * (s2 + s0) + (1.0 / 3.0) * s2 * s0
    dts2_2 = 1.0 - 0.5 * (s0 + s1) + (1.0 / 3.0) * s0 * s1

    b0_t0 = xp.abs(q0_b * dw0 + 0.25 * af * dts0_0) * ds0_dth
    b0_t1 = xp.abs(q0_b * dw1 + 0.25 * af * s0 * (-0.5 + (1.0 / 3.0) * s2)) * ds1_dth
    b0_t2 = xp.abs(q0_b * dw2 + 0.25 * af * s0 * (-0.5 + (1.0 / 3.0) * s1)) * ds2_dth

    b1_t0 = xp.abs(q1_b * dw0 + 0.25 * af * s1 * (-0.5 + (1.0 / 3.0) * s2)) * ds0_dth
    b1_t1 = xp.abs(q1_b * dw1 + 0.25 * af * dts1_1) * ds1_dth
    b1_t2 = xp.abs(q1_b * dw2 + 0.25 * af * s1 * (-0.5 + (1.0 / 3.0) * s0)) * ds2_dth

    b2_t0 = xp.abs(q2_b * dw0 + 0.25 * af * s2 * (-0.5 + (1.0 / 3.0) * s1)) * ds0_dth
    b2_t1 = xp.abs(q2_b * dw1 + 0.25 * af * s2 * (-0.5 + (1.0 / 3.0) * s0)) * ds1_dth
    b2_t2 = xp.abs(q2_b * dw2 + 0.25 * af * dts2_2) * ds2_dth

    one_m_w = 1.0 - w_obt
    fw0, fw1, fw2 = 0.125 * (w_obt + ts0), 0.125 * (w_obt + ts1), 0.125 * (w_obt + ts2)

    ba0_0 = xp.where(
        fa, one_m_w * dv0_0 + fw0 * l12 + b0_t0 * gt0_0 + b0_t1 * gt1_0 + b0_t2 * gt2_0, 0.0
    )
    ba0_1 = xp.where(
        fa, one_m_w * dv0_1 + fw0 * l20 + b0_t0 * gt0_1 + b0_t1 * gt1_1 + b0_t2 * gt2_1, 0.0
    )
    ba0_2 = xp.where(
        fa, one_m_w * dv0_2 + fw0 * l01 + b0_t0 * gt0_2 + b0_t1 * gt1_2 + b0_t2 * gt2_2, 0.0
    )
    ba1_0 = xp.where(
        fa, one_m_w * dv1_0 + fw1 * l12 + b1_t0 * gt0_0 + b1_t1 * gt1_0 + b1_t2 * gt2_0, 0.0
    )
    ba1_1 = xp.where(
        fa, one_m_w * dv1_1 + fw1 * l20 + b1_t0 * gt0_1 + b1_t1 * gt1_1 + b1_t2 * gt2_1, 0.0
    )
    ba1_2 = xp.where(
        fa, one_m_w * dv1_2 + fw1 * l01 + b1_t0 * gt0_2 + b1_t1 * gt1_2 + b1_t2 * gt2_2, 0.0
    )
    ba2_0 = xp.where(
        fa, one_m_w * dv2_0 + fw2 * l12 + b2_t0 * gt0_0 + b2_t1 * gt1_0 + b2_t2 * gt2_0, 0.0
    )
    ba2_1 = xp.where(
        fa, one_m_w * dv2_1 + fw2 * l20 + b2_t0 * gt0_1 + b2_t1 * gt1_1 + b2_t2 * gt2_1, 0.0
    )
    ba2_2 = xp.where(
        fa, one_m_w * dv2_2 + fw2 * l01 + b2_t0 * gt0_2 + b2_t1 * gt1_2 + b2_t2 * gt2_2, 0.0
    )
    m_da_v = _scatter_faces(ba0_0 + ba0_1 + ba0_2, ba1_0 + ba1_1 + ba1_2, ba2_0 + ba2_1 + ba2_2)

    # Piece B1: sum_w (pi_w / A_w) (dA_w)^2 via weighted Cauchy-Schwarz scattered before / eta_v.
    c_surf1 = xp.where(va, pi_v * m_da_v / safe_va, 0.0)
    s1_f0 = xp.where(fa, c_surf1[i0] * ba0_0 + c_surf1[i1] * ba1_0 + c_surf1[i2] * ba2_0, 0.0)
    s1_f1 = xp.where(fa, c_surf1[i0] * ba0_1 + c_surf1[i1] * ba1_1 + c_surf1[i2] * ba2_1, 0.0)
    s1_f2 = xp.where(fa, c_surf1[i0] * ba0_2 + c_surf1[i1] * ba1_2 + c_surf1[i2] * ba2_2, 0.0)

    # Piece B2: -sum_w pi_w d^2 A_w bounded per face by max_k(pi_{i_k}) * (vor_d2_f + band_f).
    pi_f = xp.maximum(pi_v[i0], xp.maximum(pi_v[i1], pi_v[i2]))
    w_f = 1.0 + ac0 + ac1 + ac2
    s_f = xp.maximum(inv_sin0, xp.maximum(inv_sin1, inv_sin2))
    max_l_sq_f = xp.maximum(l01_sq, xp.maximum(l12_sq, l20_sq))
    inv_min_l_sq_f = xp.maximum(inv_l01_sq, xp.maximum(inv_l12_sq, inv_l20_sq))
    aspect_sq_f = max_l_sq_f * inv_min_l_sq_f
    vor_d2_f = one_m_w * (0.5 * aspect_sq_f * s_f + 2.0 * w_f) + w_obt * (2.0 * w_f)
    band_f = xp.where(g.face_in_blend, (12.0 / ms.MEYER_BLEND_COS_BAND) * aspect_sq_f, 0.0)
    s2_f = xp.where(fa, pi_f * (vor_d2_f + band_f), 0.0)

    surf_diag = _scatter_faces(s1_f0 + s2_f, s1_f1 + s2_f, s1_f2 + s2_f)

    # Pieces A1 & A2: closed-manifold osmotic rank-1 + volume Hessian.
    el_active = xp.where(ea, g.edge_length, 0.0)
    edge_len_sum = ms.scatter_add(
        xp.stack((el_active, el_active), axis=1).reshape(-1),
        t.edges.reshape(-1),
        v_size,
        xp=xp,
    )
    grad_v = (1.0 / 3.0) * g.vertex_normal_norm[:, None] * g.vertex_normal
    grad_v_eta = xp.sum(xp.where(va[:, None], (grad_v * grad_v) / safe_eta[:, None], 0.0))
    osm_rank1 = xp.where(t.closed, (pi_bulk / safe_vol) * grad_v_eta, 0.0)
    osm_hess = xp.where(t.closed, 2.0 * pi_bulk * edge_len_sum, 0.0)

    local_rate = xp.where(va, (surf_diag + osm_hess) / safe_eta, 0.0)
    return xp.max(local_rate) + osm_rank1


def coupled_step_rate_bound_from_geometry(
    g, ctopo: CoupledTopology, mechanics, friction, n_bulk_total, n_surf_total, rt, *, xp=jnp
):
    """Conservative explicit coupled stiffness rate bound rho_coupled >= ||eta^-1 H_coupled||."""
    rho_mech = ms.step_rate_bound_from_geometry(g, ctopo.base, mechanics, friction, xp=xp)
    rho_chem = chemical_step_rate_bound_from_geometry(
        g, ctopo, friction, n_bulk_total, n_surf_total, rt, xp=xp
    )
    return rho_mech + rho_chem


# ------------------------------------------------------------------ transport half-step (SSPRK 3,3)


class _TransportStepFactors(NamedTuple):
    route_b: Any
    m_kon: Any
    e_kon: Any
    m_v: Any
    e_v: Any
    m_koff: Any
    e_koff: Any
    m_a_b: Any
    e_a_b: Any
    m_hma: Any
    e_hma: Any
    route_l: Any
    m_aa: Any
    e_aa: Any
    m_ab: Any
    e_ab: Any
    m_hdw: Any
    e_hdw: Any
    step_frac: Any
    overflow: Any


def _prepare_transport_factors(
    h,
    v_bulk,
    vertex_area,
    edge_weights,
    ctopo: CoupledTopology,
    sp: SpeciesParameters,
    *,
    xp=jnp,
    cap_exp: int = 1,
):
    """Hoist frexp decompositions and evaluate unidirectional SSP bound h * L_max(x) <= 0.5."""
    t = ctopo.base
    va, ea = t.vertex_active, t.edge_active
    v_size = va.shape[0]
    edge_a = t.edges[:, 0]
    edge_b = t.edges[:, 1]
    zero_i = xp.asarray(0, dtype=xp.int32)
    cap_i = xp.asarray(cap_exp, dtype=xp.int32)
    min_i = xp.asarray(-1021, dtype=xp.int32)

    h_f = xp.asarray(h, dtype=xp.float64)
    h_pos = xp.isfinite(h_f) & (h_f > 0.0)
    mh, eh = _frexp_pos(h_f, h_pos, xp=xp)
    a_ok = va & xp.isfinite(vertex_area) & (vertex_area >= _NORMAL_MIN)

    # Binding / unbinding factors (active only when has_bulk & va & binding_scale > 0).
    m_bind = xp.where(ctopo.has_bulk & va, sp.binding_scale, 0.0)
    v_ok = ctopo.has_bulk & xp.isfinite(v_bulk) & (v_bulk >= _NORMAL_MIN)
    kon = sp.kon[:, None]
    koff = sp.koff[:, None]
    active_b = h_pos & v_ok & a_ok[None, :] & (m_bind[None, :] > 0.0) & (kon > 0.0)
    active_off = h_pos & ctopo.has_bulk & va[None, :] & (m_bind[None, :] > 0.0) & (koff > 0.0)
    route_b = active_b & active_off

    m_kon, e_kon = _frexp_pos(kon, active_b, xp=xp)
    m_v, e_v = _frexp_pos(xp.broadcast_to(v_bulk, active_b.shape), active_b, xp=xp)
    m_koff, e_koff = _frexp_pos(koff, active_off, xp=xp)
    m_a_b, e_a_b = _frexp_pos(vertex_area[None, :], active_b, xp=xp)
    m_m, e_m = _frexp_pos(m_bind[None, :], active_b | active_off, xp=xp)
    m_hma, e_hma = _frexp_norm(mh * (m_a_b * m_m), eh + e_a_b + e_m, active_b, xp=xp)

    mn_b, en_b = _frexp_norm((m_hma * m_kon) / m_v, e_hma + e_kon - e_v, active_b, xp=xp)
    ovf_b = active_b & (en_b > cap_i)
    in_b = active_b & (en_b >= min_i) & (en_b <= cap_i)
    alpha = xp.where(in_b, _ldexp_normal(mn_b, xp.where(in_b, en_b, zero_i), xp=xp), 0.0)
    bulk_l = _compensated_axis_sum(alpha, axis=1, xp=xp)
    ovf_bulk = xp.any(ovf_b) | xp.any(~xp.isfinite(bulk_l))
    max_bulk = xp.where(ovf_bulk, 0.0, xp.max(bulk_l))

    mn_o, en_o = _frexp_norm(mh * (m_koff * m_m), eh + e_koff + e_m, active_off, xp=xp)
    ovf_o = active_off & (en_o > cap_i)
    in_o = active_off & (en_o >= min_i) & (en_o <= cap_i)
    gamma = xp.where(in_o, _ldexp_normal(mn_o, xp.where(in_o, en_o, zero_i), xp=xp), 0.0)

    # Lateral diffusion factors over active undirected mesh edges.
    dlat = sp.dlat[:, None]
    w_act = xp.where(ea, edge_weights, 0.0)[None, :]
    ea_valid = ea & va[edge_a] & va[edge_b]
    active_e = h_pos & ea_valid[None, :] & (dlat > 0.0) & (w_act > 0.0)
    act_ea = active_e & a_ok[edge_a][None, :]
    act_eb = active_e & a_ok[edge_b][None, :]
    route_l = act_ea & act_eb

    aa = vertex_area[edge_a][None, :]
    ab = vertex_area[edge_b][None, :]
    m_aa, e_aa = _frexp_pos(aa, act_ea, xp=xp)
    m_ab, e_ab = _frexp_pos(ab, act_eb, xp=xp)
    m_d, e_d = _frexp_pos(dlat, active_e, xp=xp)
    m_w, e_w = _frexp_pos(w_act, active_e, xp=xp)
    m_hdw, e_hdw = _frexp_norm(mh * (m_d * m_w), eh + e_d + e_w, active_e, xp=xp)

    mn_qa, en_qa = _frexp_norm(m_hdw / m_aa, e_hdw - e_aa, act_ea, xp=xp)
    mn_qb, en_qb = _frexp_norm(m_hdw / m_ab, e_hdw - e_ab, act_eb, xp=xp)
    ovf_l = (act_ea & (en_qa > cap_i)) | (act_eb & (en_qb > cap_i))
    in_qa = act_ea & (en_qa >= min_i) & (en_qa <= cap_i)
    in_qb = act_eb & (en_qb >= min_i) & (en_qb <= cap_i)
    q_a = xp.where(in_qa, _ldexp_normal(mn_qa, xp.where(in_qa, en_qa, zero_i), xp=xp), 0.0)
    q_b = xp.where(in_qb, _ldexp_normal(mn_qb, xp.where(in_qb, en_qb, zero_i), xp=xp), 0.0)
    lat_l = _scatter_axis1(q_a, edge_a, v_size, xp=xp) + _scatter_axis1(q_b, edge_b, v_size, xp=xp)

    surf_l = xp.where(va[None, :], gamma + lat_l, 0.0)
    ovf_surf = xp.any(ovf_o) | xp.any(ovf_l) | xp.any(~xp.isfinite(surf_l))
    max_surf = xp.where(ovf_surf, 0.0, xp.max(surf_l))
    overflow = ovf_bulk | ovf_surf
    step_frac = xp.where(overflow, 0.0, xp.maximum(max_bulk, max_surf))
    step_ok = (~overflow) & xp.isfinite(step_frac) & (step_frac <= SSP_THETA)

    factors = _TransportStepFactors(
        route_b=route_b,
        m_kon=m_kon,
        e_kon=e_kon,
        m_v=m_v,
        e_v=e_v,
        m_koff=m_koff,
        e_koff=e_koff,
        m_a_b=m_a_b,
        e_a_b=e_a_b,
        m_hma=m_hma,
        e_hma=e_hma,
        route_l=route_l,
        m_aa=m_aa,
        e_aa=e_aa,
        m_ab=m_ab,
        e_ab=e_ab,
        m_hdw=m_hdw,
        e_hdw=e_hdw,
        step_frac=step_frac,
        overflow=overflow,
    )
    return factors, step_ok


def max_transport_exit_rate(
    v_bulk, vertex_area, edge_weights, ctopo: CoupledTopology, sp: SpeciesParameters, *, xp=jnp
):
    """Exact maximum unidirectional diagonal exit rate L_max(x) (1/s)."""
    factors, _ = _prepare_transport_factors(
        xp.asarray(1.0, dtype=xp.float64),
        v_bulk,
        vertex_area,
        edge_weights,
        ctopo,
        sp,
        xp=xp,
        cap_exp=1024,
    )
    return xp.where(factors.overflow, xp.asarray(np.inf, dtype=xp.float64), factors.step_frac)


def _stage_transport_fluxes(
    n_bulk,
    n_surf,
    factors: _TransportStepFactors,
    ctopo: CoupledTopology,
    *,
    xp=jnp,
):
    """Evaluate step-scaled binding ``h * R_bind`` and lateral ``h * F_lat`` in frexp space."""
    t = ctopo.base
    va, ea = t.vertex_active, t.edge_active
    v_size = va.shape[0]
    edge_a = t.edges[:, 0]
    edge_b = t.edges[:, 1]
    zero_i = xp.asarray(0, dtype=xp.int32)
    max_i = xp.asarray(1024, dtype=xp.int32)
    min_i = xp.asarray(-1021, dtype=xp.int32)
    sig_gap = xp.asarray(53, dtype=xp.int32)
    stage_ok = xp.asarray(True)

    m_ns_all, e_ns_all = _frexp_pos(n_surf, va[None, :] & (n_surf > 0.0), xp=xp)

    # Bulk-surface binding flux per active vertex.
    n_b_col = n_bulk[:, None]
    pos_on = factors.route_b & (n_b_col > 0.0)
    pos_off = factors.route_b & (n_surf > 0.0)
    m_nb_s, e_nb_s = _frexp_pos(n_bulk, ctopo.has_bulk & (n_bulk > 0.0), xp=xp)
    m_nb = m_nb_s[:, None]
    e_nb = e_nb_s[:, None]

    md_b, ed_b, sign_b, nz_b = _frexp_diff(
        factors.m_kon * (m_nb / factors.m_v),
        factors.e_kon + e_nb - factors.e_v,
        pos_on,
        factors.m_koff * (m_ns_all / factors.m_a_b),
        factors.e_koff + e_ns_all - factors.e_a_b,
        pos_off,
        xp=xp,
    )
    m_hr, e_hr = _frexp_norm(factors.m_hma * md_b, factors.e_hma + ed_b, nz_b, xp=xp)
    ovf_b = nz_b & (e_hr > max_i)
    unf_b = nz_b & (e_hr < min_i)
    empty_b = (n_b_col == 0.0) | (n_surf == 0.0)
    e_min_b = xp.where(
        pos_on & pos_off, xp.minimum(e_nb, e_ns_all), xp.where(pos_on, e_nb, e_ns_all)
    )
    sig_unf_b = unf_b & (empty_b | (e_hr >= e_min_b - sig_gap))
    stage_ok = stage_ok & (~xp.any(ovf_b | sig_unf_b))
    ok_b = nz_b & (~ovf_b) & (~unf_b)
    hr_bind = xp.where(
        ok_b, sign_b * _ldexp_normal(m_hr, xp.where(ok_b, e_hr, zero_i), xp=xp), 0.0
    )
    hr_bind = xp.where(va[None, :], hr_bind, 0.0)
    h_dbulk_pos, db_ok = _scaled_sum_axis1(hr_bind, xp=xp)
    h_dbulk = xp.where(ctopo.has_bulk, -h_dbulk_pos, 0.0)
    stage_ok = stage_ok & db_ok

    # Lateral cotangent diffusion flux per active edge.
    na = n_surf[:, edge_a]
    nb = n_surf[:, edge_b]
    pos_a = factors.route_l & (na > 0.0)
    pos_b = factors.route_l & (nb > 0.0)
    m_na = m_ns_all[:, edge_a]
    e_na = e_ns_all[:, edge_a]
    m_nb_l = m_ns_all[:, edge_b]
    e_nb_l = e_ns_all[:, edge_b]

    md_l, ed_l, sign_l, nz_l = _frexp_diff(
        m_na / factors.m_aa,
        e_na - factors.e_aa,
        pos_a,
        m_nb_l / factors.m_ab,
        e_nb_l - factors.e_ab,
        pos_b,
        xp=xp,
    )
    m_hf, e_hf = _frexp_norm(factors.m_hdw * md_l, factors.e_hdw + ed_l, nz_l, xp=xp)
    ovf_l = nz_l & (e_hf > max_i)
    unf_l = nz_l & (e_hf < min_i)
    empty_l = (na == 0.0) | (nb == 0.0)
    e_min_l = xp.where(pos_a & pos_b, xp.minimum(e_na, e_nb_l), xp.where(pos_a, e_na, e_nb_l))
    sig_unf_l = unf_l & (empty_l | (e_hf >= e_min_l - sig_gap))
    stage_ok = stage_ok & (~xp.any(ovf_l | sig_unf_l))
    ok_l = nz_l & (~ovf_l) & (~unf_l)
    hf_lat = xp.where(
        ok_l, sign_l * _ldexp_normal(m_hf, xp.where(ok_l, e_hf, zero_i), xp=xp), 0.0
    )
    hf_lat = xp.where(ea[None, :], hf_lat, 0.0)
    h_dlat, dl_ok = _scaled_lateral_divergence(hf_lat, edge_a, edge_b, v_size, xp=xp)
    h_dlat = xp.where(va[None, :], h_dlat, 0.0)
    stage_ok = stage_ok & dl_ok

    h_dsurf, ds_mask = scaled_add(hr_bind, h_dlat, xp=xp)
    h_dsurf = xp.where(va[None, :], h_dsurf, 0.0)
    stage_ok = (
        stage_ok & xp.all(ds_mask) & xp.all(xp.isfinite(h_dbulk)) & xp.all(xp.isfinite(h_dsurf))
    )
    return hr_bind, hf_lat, h_dbulk, h_dsurf, stage_ok


def free_energy_change_pJ(n0, dn, volume_or_area, mu0_rt, temperature_K, *, xp=jnp):
    """Cancellation-free ideal-bulk / Henry-surface free-energy change dG (pJ) and magnitude (pJ).

    Matches G(n) = RT * n * (ln(n / V_or_A) + mu0_rt - 1) for n > 0 and G(0) = 0 by continuity.
    Uses ``log1p(dn / n0)`` when ``|dn| <= 0.5 * n0``, split ``log(n) - log(V_or_A)`` on large
    changes, and exact closed-domain branches for ``n0 == 0`` (born) or ``n0 + dn == 0`` (emptied).
    """
    rt = R_PJ_PER_FMOL_K * temperature_K
    n1 = n0 + dn
    both_pos = (n0 > 0.0) & (n1 > 0.0)
    born = (n0 == 0.0) & (n1 > 0.0)
    emptied = (n0 > 0.0) & (n1 == 0.0)

    safe_n0 = xp.where(both_pos | emptied, n0, 1.0)
    safe_dn = xp.where(both_pos, dn, 0.0)
    safe_n1 = xp.where(both_pos | born, n1, 1.0)
    safe_geom = xp.where(volume_or_area > 0.0, volume_or_area, 1.0)

    log_geom = xp.log(safe_geom)
    log_s0 = (xp.log(safe_n0) - log_geom) - 1.0
    log_s1 = (xp.log(safe_n1) - log_geom) - 1.0

    small_rel = both_pos & (xp.abs(safe_dn) <= 0.5 * safe_n0)
    rel_num = xp.where(small_rel, safe_dn, 0.0)
    rel_den = xp.where(small_rel, safe_n0, 1.0)
    log_step_small = xp.log1p(rel_num / rel_den)
    t1_small = xp.where(small_rel, safe_dn, 0.0) * xp.where(small_rel, log_s0, 0.0)
    t2_small = xp.where(small_rel, safe_n1, 0.0) * log_step_small
    dg_small = rt * (t1_small + t2_small)
    mag_small = rt * (xp.abs(t1_small) + xp.abs(t2_small))

    large_or_born = (both_pos & ~small_rel) | born
    large_or_empty = (both_pos & ~small_rel) | emptied
    g1_large = xp.where(large_or_born, safe_n1, 0.0) * xp.where(large_or_born, log_s1, 0.0)
    g0_large = xp.where(large_or_empty, safe_n0, 0.0) * xp.where(large_or_empty, log_s0, 0.0)
    dg_large = rt * (g1_large - g0_large)
    mag_large = rt * (xp.abs(g1_large) + xp.abs(g0_large))

    dg_pos = xp.where(small_rel, dg_small, dg_large)
    mag_pos = xp.where(small_rel, mag_small, mag_large)
    dg_born = rt * g1_large
    mag_born = xp.abs(dg_born)
    dg_empty = -rt * g0_large
    mag_empty = xp.abs(dg_empty)

    dg_mix = xp.where(both_pos, dg_pos, xp.where(born, dg_born, xp.where(emptied, dg_empty, 0.0)))
    mag_mix = xp.where(
        both_pos, mag_pos, xp.where(born, mag_born, xp.where(emptied, mag_empty, 0.0))
    )
    dg_std = (rt * mu0_rt) * dn
    return dg_mix + dg_std, mag_mix + xp.abs(dg_std)


def transport_half_step(
    bulk_increment,
    surface_increment,
    init_bulk,
    init_surf,
    v_bulk,
    vertex_area,
    edge_weights,
    h,
    ctopo: CoupledTopology,
    sp: SpeciesParameters,
    *,
    xp=jnp,
) -> TransportHalfStepResult:
    """Conservative SSPRK(3,3) transport half-step at fixed surface geometry (V, A_v, w_e)."""
    t = ctopo.base
    va, ea = t.vertex_active, t.edge_active
    v_size = va.shape[0]
    edge_a = t.edges[:, 0]
    edge_b = t.edges[:, 1]

    n_bulk, nb_sum_mask = scaled_add(init_bulk, bulk_increment, xp=xp)
    n_surf, ns_sum_mask = scaled_add(init_surf, surface_increment, xp=xp)
    n_bulk = xp.where(ctopo.has_bulk, n_bulk, 0.0)
    n_surf = xp.where(va[None, :], n_surf, 0.0)

    valid = xp.isfinite(h) & (h >= 0.0) & (~has_subnormal(h, xp=xp))
    valid = valid & xp.all(
        xp.where(va, xp.isfinite(vertex_area) & (vertex_area >= _NORMAL_MIN), True)
    )
    valid = (
        valid
        & xp.all(ns_sum_mask)
        & xp.all(xp.where(va[None, :], xp.isfinite(n_surf) & (n_surf >= 0.0), n_surf == 0.0))
        & (~has_subnormal(init_surf, xp=xp))
        & (~has_subnormal(surface_increment, xp=xp))
        & (~has_subnormal(n_surf, xp=xp))
    )
    valid = valid & (~has_subnormal(sp.kon, xp=xp)) & (~has_subnormal(sp.koff, xp=xp))
    valid = valid & (~has_subnormal(sp.dlat, xp=xp)) & (~has_subnormal(sp.binding_scale, xp=xp))
    valid = valid & (~has_subnormal(xp.where(ea, edge_weights, 0.0), xp=xp))
    valid = valid & xp.all(xp.where(ea, xp.isfinite(edge_weights) & (edge_weights >= 0.0), True))
    valid = valid & xp.all(xp.isfinite(sp.kon) & (sp.kon >= 0.0))
    valid = valid & xp.all(xp.isfinite(sp.koff) & (sp.koff >= 0.0))
    valid = valid & xp.all((sp.kon == 0.0) == (sp.koff == 0.0))
    valid = valid & xp.where(ctopo.has_bulk, True, xp.all((sp.kon == 0.0) & (sp.koff == 0.0)))
    valid = valid & xp.all(xp.isfinite(sp.dlat) & (sp.dlat >= 0.0))
    valid = valid & xp.all(
        xp.where(va, xp.isfinite(sp.binding_scale) & (sp.binding_scale >= 0.0), True)
    )
    valid = (
        valid
        & xp.isfinite(sp.temperature_K)
        & (sp.temperature_K > 0.0)
        & (~has_subnormal(sp.temperature_K, xp=xp))
        & xp.all(xp.isfinite(sp.mu0_rt))
    )
    valid = valid & xp.where(
        ctopo.has_bulk,
        xp.isfinite(v_bulk)
        & (v_bulk >= _NORMAL_MIN)
        & xp.all(nb_sum_mask)
        & (~has_subnormal(init_bulk, xp=xp))
        & (~has_subnormal(bulk_increment, xp=xp))
        & (~has_subnormal(n_bulk, xp=xp))
        & xp.all(xp.isfinite(n_bulk) & (n_bulk >= 0.0)),
        xp.all(init_bulk == 0.0) & xp.all(bulk_increment == 0.0),
    )

    safe_h = xp.where(xp.isfinite(h) & (h >= 0.0) & (~has_subnormal(h, xp=xp)), h, 0.0)
    safe_v = xp.where(ctopo.has_bulk & xp.isfinite(v_bulk) & (v_bulk >= _NORMAL_MIN), v_bulk, 1.0)
    safe_a = xp.where(
        va & xp.isfinite(vertex_area) & (vertex_area >= _NORMAL_MIN), vertex_area, 1.0
    )
    safe_w = xp.where(ea & xp.isfinite(edge_weights) & (edge_weights >= 0.0), edge_weights, 0.0)
    safe_nb = xp.where(
        ctopo.has_bulk & nb_sum_mask & xp.isfinite(n_bulk) & (n_bulk >= 0.0), n_bulk, 0.0
    )
    safe_ns = xp.where(
        va[None, :] & ns_sum_mask & xp.isfinite(n_surf) & (n_surf >= 0.0), n_surf, 0.0
    )
    pair_ok = (
        ctopo.has_bulk
        & xp.isfinite(sp.kon)
        & (sp.kon > 0.0)
        & xp.isfinite(sp.koff)
        & (sp.koff > 0.0)
    )
    safe_sp = SpeciesParameters(
        kon=xp.where(pair_ok, sp.kon, 0.0),
        koff=xp.where(pair_ok, sp.koff, 0.0),
        dlat=xp.where(xp.isfinite(sp.dlat) & (sp.dlat >= 0.0), sp.dlat, 0.0),
        mu0_rt=xp.where(xp.isfinite(sp.mu0_rt), sp.mu0_rt, 0.0),
        binding_scale=xp.where(
            va & xp.isfinite(sp.binding_scale) & (sp.binding_scale >= 0.0),
            sp.binding_scale,
            0.0,
        ),
        moiety_matrix=sp.moiety_matrix,
        temperature_K=xp.where(
            xp.isfinite(sp.temperature_K) & (sp.temperature_K > 0.0), sp.temperature_K, 300.0
        ),
    )

    factors, step_rate_ok = _prepare_transport_factors(
        safe_h, safe_v, safe_a, safe_w, ctopo, safe_sp, xp=xp
    )
    valid = valid & step_rate_ok

    # 3-stage SSPRK(3,3): identical arithmetic on NumPy & JAX (lax.fori_loop avoids 3x HLO unroll).
    if xp is jnp:
        z_hr = jnp.zeros_like(safe_ns)
        z_hf = jnp.zeros((safe_ns.shape[0], edge_a.shape[0]), dtype=jnp.float64)
        z_db = jnp.zeros_like(safe_nb)

        def _ssprk_body(stage_idx, carry):
            b_cur, s_cur, hr1_c, hf1_c, hr2_c, hf2_c, hr3_c, hf3_c, hdb1_c, hds1_c, ok_c = carry
            hr_s, hf_s, hdb_s, hds_s, ok_s = _stage_transport_fluxes(
                b_cur, s_cur, factors, ctopo, xp=jnp
            )
            b2_cand, b2_m = scaled_add(safe_nb, hdb_s, xp=jnp)
            s2_cand, s2_m = scaled_add(safe_ns, hds_s, xp=jnp)
            b3_cand, b3_ok = _scaled_ssprk_stage3(safe_nb, hdb1_c, hdb_s, xp=jnp)
            s3_cand, s3_ok = _scaled_ssprk_stage3(safe_ns, hds1_c, hds_s, xp=jnp)

            is0 = stage_idx == 0
            is1 = stage_idx == 1
            is2 = stage_idx == 2

            b_next = jnp.where(is0, b2_cand, jnp.where(is1, b3_cand, b_cur))
            s_next = jnp.where(is0, s2_cand, jnp.where(is1, s3_cand, s_cur))
            stage_valid = ok_s & jnp.where(
                is0,
                jnp.all(b2_m) & jnp.all(s2_m),
                jnp.where(is1, b3_ok & s3_ok, True),
            )
            stage_pos_s = jnp.all(
                jnp.where(va[None, :], jnp.isfinite(s_next) & (s_next >= 0.0), True)
            ) & (~has_subnormal(jnp.where(va[None, :], s_next, 0.0), xp=jnp))
            stage_pos_b = jnp.where(
                ctopo.has_bulk,
                jnp.all(jnp.isfinite(b_next) & (b_next >= 0.0)) & (~has_subnormal(b_next, xp=jnp)),
                True,
            )
            stage_valid = stage_valid & jnp.where(is2, True, stage_pos_s & stage_pos_b)

            return (
                b_next,
                s_next,
                jnp.where(is0, hr_s, hr1_c),
                jnp.where(is0, hf_s, hf1_c),
                jnp.where(is1, hr_s, hr2_c),
                jnp.where(is1, hf_s, hf2_c),
                jnp.where(is2, hr_s, hr3_c),
                jnp.where(is2, hf_s, hf3_c),
                jnp.where(is0, hdb_s, hdb1_c),
                jnp.where(is0, hds_s, hds1_c),
                ok_c & stage_valid,
            )

        init_c = (safe_nb, safe_ns, z_hr, z_hf, z_hr, z_hf, z_hr, z_hf, z_db, z_hr, valid)
        _, _, hr1, hf1, hr2, hf2, hr3, hf3, _, _, valid = jax.lax.fori_loop(
            0, 3, _ssprk_body, init_c
        )
    else:
        hr1, hf1, hdb1, hds1, ok1 = _stage_transport_fluxes(safe_nb, safe_ns, factors, ctopo, xp=xp)
        b2, b2_mask = scaled_add(safe_nb, hdb1, xp=xp)
        s2, s2_mask = scaled_add(safe_ns, hds1, xp=xp)
        hr2, hf2, hdb2, hds2, ok2 = _stage_transport_fluxes(b2, s2, factors, ctopo, xp=xp)
        b3, b3_ok = _scaled_ssprk_stage3(safe_nb, hdb1, hdb2, xp=xp)
        s3, s3_ok = _scaled_ssprk_stage3(safe_ns, hds1, hds2, xp=xp)
        hr3, hf3, _, _, ok3 = _stage_transport_fluxes(b3, s3, factors, ctopo, xp=xp)
        valid = valid & ok1 & ok2 & ok3 & xp.all(b2_mask) & xp.all(s2_mask) & b3_ok & s3_ok
        for stage_s in (s2, s3):
            valid = (
                valid
                & xp.all(xp.where(va[None, :], xp.isfinite(stage_s) & (stage_s >= 0.0), True))
                & (~has_subnormal(xp.where(va[None, :], stage_s, 0.0), xp=xp))
            )
        for stage_b in (b2, b3):
            valid = valid & xp.where(
                ctopo.has_bulk,
                xp.all(xp.isfinite(stage_b) & (stage_b >= 0.0)) & (~has_subnormal(stage_b, xp=xp)),
                True,
            )

    dq_bind, dqb_ok = _scaled_ssprk_combine(hr1, hr2, hr3, xp=xp)
    dq_lat, dql_ok = _scaled_ssprk_combine(hf1, hf2, hf3, xp=xp)
    dq_bind = xp.where(va[None, :], dq_bind, 0.0)
    dq_lat = xp.where(ea[None, :], dq_lat, 0.0)
    valid = valid & dqb_ok & dql_ok

    dn_bulk_pos, dnb_ok = _scaled_sum_axis1(dq_bind, xp=xp)
    dn_bulk = xp.where(ctopo.has_bulk, -dn_bulk_pos, 0.0)
    dn_lat, dnl_ok = _scaled_lateral_divergence(dq_lat, edge_a, edge_b, v_size, xp=xp)
    dn_lat = xp.where(va[None, :], dn_lat, 0.0)
    dn_surf, dns_mask = scaled_add(dq_bind, dn_lat, xp=xp)
    dn_surf = xp.where(va[None, :], dn_surf, 0.0)
    valid = valid & dnb_ok & dnl_ok & xp.all(dns_mask)

    end_bulk, eb_mask = scaled_add(safe_nb, dn_bulk, xp=xp)
    end_surf, es_mask = scaled_add(safe_ns, dn_surf, xp=xp)
    end_bulk = xp.where(ctopo.has_bulk, end_bulk, 0.0)
    end_surf = xp.where(va[None, :], end_surf, 0.0)
    valid = valid & xp.all(eb_mask) & xp.all(es_mask)

    valid = (
        valid
        & xp.all(xp.where(va[None, :], xp.isfinite(end_surf) & (end_surf >= 0.0), True))
        & (~has_subnormal(xp.where(va[None, :], end_surf, 0.0), xp=xp))
    )
    valid = valid & xp.where(
        ctopo.has_bulk,
        xp.all(xp.isfinite(end_bulk) & (end_bulk >= 0.0)) & (~has_subnormal(end_bulk, xp=xp)),
        True,
    )

    # Exact discrete chemical free-energy change dG_step = dG_bulk + dG_surf (zero silent clamping).
    safe_dn_surf = xp.where(
        va[None, :] & es_mask & xp.isfinite(dn_surf) & (end_surf >= 0.0), dn_surf, 0.0
    )
    dg_surf_sv, mag_surf_sv = free_energy_change_pJ(
        safe_ns,
        safe_dn_surf,
        safe_a[None, :],
        safe_sp.mu0_rt[:, None],
        safe_sp.temperature_K,
        xp=xp,
    )
    dg_surf_sv = xp.where(va[None, :], dg_surf_sv, 0.0)
    mag_surf_sv = xp.where(va[None, :], mag_surf_sv, 0.0)
    dg_surf = _compensated_axis_sum(dg_surf_sv, axis=1, xp=xp)
    mag_surf = xp.sum(mag_surf_sv, axis=1)

    safe_dn_bulk = xp.where(
        ctopo.has_bulk & eb_mask & xp.isfinite(dn_bulk) & (end_bulk >= 0.0), dn_bulk, 0.0
    )
    dg_bulk_s, mag_bulk_s = free_energy_change_pJ(
        safe_nb, safe_dn_bulk, safe_v, 0.0, safe_sp.temperature_K, xp=xp
    )
    dg_bulk = xp.where(ctopo.has_bulk, dg_bulk_s, 0.0)
    mag_bulk = xp.where(ctopo.has_bulk, mag_bulk_s, 0.0)

    dg_total = dg_bulk + dg_surf
    heat_pJ = -dg_total
    energy_mag_pJ = mag_bulk + mag_surf + xp.abs(heat_pJ)

    valid = valid & xp.all(xp.isfinite(heat_pJ) & (heat_pJ >= -PASSIVE_HEAT_TOL_PJ))
    valid = valid & xp.all(xp.isfinite(energy_mag_pJ) & (energy_mag_pJ >= 0.0))

    return TransportHalfStepResult(
        dn_bulk=dn_bulk,
        dn_surf=dn_surf,
        dq_bind=dq_bind,
        dq_lat=dq_lat,
        heat_pJ=heat_pJ,
        energy_mag_pJ=energy_mag_pJ,
        step_frac=factors.step_frac,
        valid=valid,
    )


def material_residuals_and_magnitudes(
    bulk_increment,
    surface_increment,
    init_bulk,
    init_surf,
    vertex_active,
    has_bulk,
    moiety_matrix,
    *,
    xp=jnp,
):
    """Per-species and per-moiety Knuth TwoSum conservation residuals and magnitudes (fmol)."""
    surf_inc = xp.where(vertex_active[None, :], surface_increment, 0.0)
    surf_init = xp.where(vertex_active[None, :], init_surf, 0.0)
    bulk_inc = xp.where(has_bulk, bulk_increment, 0.0)
    bulk_init = xp.where(has_bulk, init_bulk, 0.0)

    surf_pair = _compensated_axis_pair(surf_inc, axis=1, xp=xp)
    bulk_pair = (bulk_inc, xp.zeros_like(bulk_inc))
    tot_pair = _pair_add(surf_pair, bulk_pair, xp=xp)
    mat_res = tot_pair[0] + tot_pair[1]

    mat_mag = (
        xp.sum(xp.abs(surf_inc) + xp.abs(surf_init), axis=1)
        + xp.abs(bulk_inc)
        + xp.abs(bulk_init)
    )
    moi_res = xp.sum(moiety_matrix * mat_res[:, None], axis=0)
    moi_mag = xp.sum(moiety_matrix * mat_mag[:, None], axis=0)
    return mat_res, moi_res, mat_mag, moi_mag
