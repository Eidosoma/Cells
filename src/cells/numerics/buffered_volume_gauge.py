"""Cancellation-free arbitrary-sigma buffered volume-gauge free energy and osmotic pressure.

Design specification: docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md §2.4.

Units follow the Cells engine convention (matching ``cells.numerics.osmotic_water`` and
``cells.numerics.continuum_grid``):
- conserved solute amounts ``n`` in fmol (10^-15 mol),
- compartment volumes ``V`` in pL (10^-15 m^3),
- concentrations ``c = n / V`` in mM = fmol/pL = mol/m^3,
- osmotic pressure ``Pi`` in Pa = J/m^3 = R * T * c_mM,
- free energy ``Psi`` in pJ (10^-12 J), satisfying the exact envelope-theorem identity
      d Psi_cell(n; V_0 -> V) / dV = -1e-3 * Pi_buf(n, V)   [pJ / pL].

All runtime kernels are pure dual-backend (``xp=np`` / ``xp=jnp``, FP64, static shapes,
masked inactive branches with zero warnings or NaNs) and support both monoprotic v1
(``cells.kind.rapid_proton_buffer@1``) and general multi-ligand/multi-binder
(``cells.binding.rapid_binding@1``) closures, as well as unbuffered compartments.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from cells.laws.electrochemistry import R
from cells.laws.reactions import rapid_binding as rb
from cells.laws.reactions import rapid_proton_buffer as rpb
from cells.numerics.species_sums import species_sum

_LOG_EXP_CLIP = 650.0


class BufferedVolumeParams(NamedTuple):
    """Static + bound rapid-binding closure parameters for volume-gauge & osmotic helpers.

    Duck-type compatible with ``cells.numerics.continuum_grid.BufferedClosureParams``:
    - ``is_general``: static Python bool (False for ``cells.kind.rapid_proton_buffer@1`` or
      unbuffered; True for ``cells.binding.rapid_binding@1``).
    - ``lig_idx``, ``bind_idx``, ``unheld_idx``: 1D int64 species row indices into ``n_s_m``.
    - ``k_mM``: ``[B]`` float64 dissociation constants (monoprotic v1).
    - ``log_beta``, ``counts``, ``present``, ``comp_l``, ``comp_b``, ``margin_vertices``:
      general ``cells.binding.rapid_binding@1`` network arrays.
    """

    is_general: bool
    lig_idx: object
    bind_idx: object
    unheld_idx: object
    k_mM: object
    log_beta: object
    counts: object
    present: object
    comp_l: object
    comp_b: object
    margin_vertices: object


def unbuffered_params(n_species: int) -> BufferedVolumeParams:
    """Host constructor for an unbuffered compartment with ``n_species`` unheld solutes."""
    empty_i = np.zeros((0,), dtype=np.int64)
    empty_f = np.zeros((0,), dtype=np.float64)
    return BufferedVolumeParams(
        is_general=False,
        lig_idx=empty_i,
        bind_idx=empty_i,
        unheld_idx=np.arange(int(n_species), dtype=np.int64),
        k_mM=empty_f,
        log_beta=np.zeros((0, 0), dtype=np.float64),
        counts=np.zeros((0, 0, 0), dtype=np.float64),
        present=np.zeros((0, 0), dtype=bool),
        comp_l=np.zeros((0, 0), dtype=np.float64),
        comp_b=np.zeros((0, 0), dtype=np.float64),
        margin_vertices=None,
    )


def monoprotic_params(
    lig_idx,
    bind_idx,
    unheld_idx,
    k_mM,
) -> BufferedVolumeParams:
    """Host constructor for ``cells.kind.rapid_proton_buffer@1`` monoprotic v1 buffering."""
    lig = np.asarray(lig_idx, dtype=np.int64).reshape(-1)
    bind = np.asarray(bind_idx, dtype=np.int64).reshape(-1)
    unheld = np.asarray(unheld_idx, dtype=np.int64).reshape(-1)
    k = np.asarray(k_mM, dtype=np.float64).reshape(-1)
    if bind.size > 0 and lig.size != 1:
        raise ValueError("Monoprotic buffer params require exactly one proton ligand index")
    if k.shape != (bind.size,) or not np.all(np.isfinite(k) & (k > 0.0)):
        raise ValueError("Monoprotic buffer k_mM must be finite positive and match bind_idx")
    return BufferedVolumeParams(
        is_general=False,
        lig_idx=lig,
        bind_idx=bind,
        unheld_idx=unheld,
        k_mM=k,
        log_beta=np.zeros((0, 0), dtype=np.float64),
        counts=np.zeros((0, 0, 0), dtype=np.float64),
        present=np.zeros((0, 0), dtype=bool),
        comp_l=np.zeros((0, 0), dtype=np.float64),
        comp_b=np.zeros((0, 0), dtype=np.float64),
        margin_vertices=None,
    )


def general_params(
    lig_idx,
    bind_idx,
    unheld_idx,
    log_beta,
    counts,
    present,
    *,
    comp_l=None,
    comp_b=None,
    margin_vertices=None,
) -> BufferedVolumeParams:
    """Host constructor for general ``cells.binding.rapid_binding@1`` multi-ligand buffering."""
    lig = np.asarray(lig_idx, dtype=np.int64).reshape(-1)
    bind = np.asarray(bind_idx, dtype=np.int64).reshape(-1)
    unheld = np.asarray(unheld_idx, dtype=np.int64).reshape(-1)
    lb = np.asarray(log_beta, dtype=np.float64)
    cnt = np.asarray(counts, dtype=np.float64)
    pres = np.asarray(present, dtype=bool)
    if lb.ndim != 2 or cnt.ndim != 3 or pres.shape != lb.shape:
        raise ValueError("Invalid general binding shapes for log_beta, counts, present")
    if cnt.shape != (bind.size, lb.shape[1], lig.size):
        raise ValueError("counts shape must match (len(bind_idx), n_forms, len(lig_idx))")
    if comp_l is None or comp_b is None:
        _, cl, cb = rb.connected_sets(np.ones((bind.size, 1), dtype=bool), cnt)
        comp_l = cl[:, :, 0]
        comp_b = cb[:, :, 0]
    if margin_vertices is None:
        _, margin_vertices = rb.margin_vertices(cnt, pres)
    return BufferedVolumeParams(
        is_general=True,
        lig_idx=lig,
        bind_idx=bind,
        unheld_idx=unheld,
        k_mM=np.zeros((0,), dtype=np.float64),
        log_beta=lb,
        counts=cnt,
        present=pres,
        comp_l=np.asarray(comp_l, dtype=np.float64),
        comp_b=np.asarray(comp_b, dtype=np.float64),
        margin_vertices=np.asarray(margin_vertices, dtype=np.float64),
    )


def _gather_rows(arr, idx_1d, *, xp):
    """Gather ``[K, ...]`` slice at species indices ``idx_1d`` from ``arr [S, ...]``."""
    if idx_1d.shape[0] == 0:
        return xp.zeros((0,) + arr.shape[1:], dtype=arr.dtype)
    return arr[idx_1d]


def _conc_in_range(n_l, n_b, vol, *, xp):
    """Overflow guard: verify ``|n_l| / V`` and ``n_b / V`` stay below ``exp(_LOG_EXP_CLIP)``."""
    log_v = xp.log(vol)
    abs_l = xp.abs(n_l)
    l_ok = xp.all(
        xp.where(abs_l > 0.0, xp.log(xp.where(abs_l > 0.0, abs_l, 1.0)) - log_v[None, :], 0.0)
        < _LOG_EXP_CLIP,
        axis=0,
    )
    b_ok = xp.all(
        xp.where(n_b > 0.0, xp.log(xp.where(n_b > 0.0, n_b, 1.0)) - log_v[None, :], 0.0)
        < _LOG_EXP_CLIP,
        axis=0,
    )
    return l_ok & b_ok


def solve_buffered_equilibrium(tot_l_mM, tot_b_mM, bp, *, xp=np):
    """Vectorized rapid-binding equilibrium solve reusing ``rapid_proton_buffer`` /
    ``rapid_binding`` verbatim.

    Inputs: ``tot_l_mM [L, ...]``, ``tot_b_mM [B, ...]`` (mM).
    Returns: ``(u [L, ...], x [L, ...], forms [B, F, ...], ok [...])``.
    """
    l_cnt = bp.lig_idx.shape[0]
    b_cnt = bp.bind_idx.shape[0]
    tail = tot_l_mM.shape[1:]
    if not bp.is_general:
        k = xp.asarray(bp.k_mM, dtype=xp.float64).reshape((b_cnt,) + (1,) * len(tail))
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
            & xp.all(xp.isfinite(tot_b_mM) & (tot_b_mM >= 0.0), axis=0)
            & xp.all(xp.isfinite(forms) & (forms >= 0.0), axis=(0, 1))
            & xp.all(xp.isfinite(u), axis=0)
        )
        return u, x, forms, ok_all

    m_cnt = int(np.prod(tail)) if tail else 1
    tl_flat = tot_l_mM.reshape((l_cnt, m_cnt))
    tb_flat = tot_b_mM.reshape((b_cnt, m_cnt))
    held = xp.ones((l_cnt, m_cnt), dtype=bool)
    comp_l = xp.broadcast_to(
        xp.asarray(bp.comp_l, dtype=xp.float64)[:, :, None], (l_cnt, l_cnt, m_cnt)
    )
    comp_b = xp.broadcast_to(
        xp.asarray(bp.comp_b, dtype=xp.float64)[:, :, None], (l_cnt, b_cnt, m_cnt)
    )
    log_beta = xp.asarray(bp.log_beta, dtype=xp.float64)
    counts = xp.asarray(bp.counts, dtype=xp.float64)
    present = xp.asarray(bp.present, dtype=bool)
    vertices = (
        None if bp.margin_vertices is None else xp.asarray(bp.margin_vertices, dtype=xp.float64)
    )
    u_flat, ok_flat = rb.free_ligands(
        tl_flat,
        tb_flat,
        log_beta,
        counts,
        present,
        held,
        comp_l,
        comp_b,
        vertices=vertices,
        xp=xp,
    )
    ok_flat = ok_flat & xp.all(xp.isfinite(tl_flat), axis=0) & xp.all(
        xp.isfinite(tb_flat) & (tb_flat >= 0.0), axis=0
    )
    safe_u = xp.where(ok_flat[None, :] & xp.isfinite(u_flat), u_flat, 0.0)
    safe_tb = xp.where(xp.isfinite(tb_flat) & (tb_flat >= 0.0), tb_flat, 0.0)
    x_flat, forms_flat = rb.speciation(safe_u, safe_tb, log_beta, counts, present, xp=xp)
    ok_flat = (
        ok_flat
        & xp.all(xp.isfinite(u_flat), axis=0)
        & xp.all(xp.isfinite(x_flat) & (x_flat > 0.0), axis=0)
        & xp.all(xp.isfinite(forms_flat) & (forms_flat >= 0.0), axis=(0, 1))
    )
    f_cnt = present.shape[1]
    return (
        safe_u.reshape((l_cnt,) + tail),
        x_flat.reshape((l_cnt,) + tail),
        forms_flat.reshape((b_cnt, f_cnt) + tail),
        ok_flat.reshape(tail),
    )


def buffered_volume_change_pJ(
    n_s_m,
    v0_m,
    v1_m,
    temperature_K,
    bp,
    *,
    n_imp_m=None,
    active_mask=None,
    xp=np,
):
    """Exact cancellation-free buffered free-energy change for arbitrary ``sigma = V1 / V0 > 0``:
        Psi_cell(n; V0 -> V1) = F_eq(n, V1) - F_eq(n, V0)   (pJ)

    Works identically for shrinking (``V1 < V0``), unchanged (``V1 == V0``, returning exact
    bitwise ``0.0``), and growing (``V1 > V0``) compartments, with zero bulk free-energy
    subtraction and zero warnings/NaNs on masked inactive slots.

    Inputs:
    - ``n_s_m``: ``[S, M]`` conserved species amounts (fmol).
    - ``v0_m``, ``v1_m``: scalar or ``[M]`` initial and target volumes (pL, ``> 0``).
    - ``temperature_K``: scalar temperature (K, ``> 0``).
    - ``bp``: ``BufferedVolumeParams`` (or ``continuum_grid.BufferedClosureParams``).
    - ``n_imp_m``: optional scalar or ``[M]`` impermeant osmolyte amounts (fmol, ``>= 0``).
    - ``active_mask``: optional ``[M]`` bool mask; inactive slots return ``(0.0, 0.0, True)``.

    Returns ``(psi_pJ [M], mag_pJ [M], ok [M])``.
    """
    n_arr = xp.asarray(n_s_m, dtype=xp.float64)
    m_cnt = n_arr.shape[1]
    v0 = xp.broadcast_to(xp.asarray(v0_m, dtype=xp.float64), (m_cnt,))
    v1 = xp.broadcast_to(xp.asarray(v1_m, dtype=xp.float64), (m_cnt,))
    temp = xp.asarray(temperature_K, dtype=xp.float64)
    active = (
        xp.ones((m_cnt,), dtype=bool)
        if active_mask is None
        else xp.broadcast_to(xp.asarray(active_mask, dtype=bool), (m_cnt,))
    )

    temp_ok = xp.isfinite(temp) & (temp > 0.0)
    safe_temp = xp.where(temp_ok, temp, 1.0)
    rt = 1e-3 * R * safe_temp

    vol_ok = temp_ok & xp.isfinite(v0) & (v0 > 0.0) & xp.isfinite(v1) & (v1 > 0.0)
    active_vol_ok = active & vol_ok
    safe_v0 = xp.where(active_vol_ok, v0, 1.0)
    safe_v1 = xp.where(active_vol_ok, v1, 1.0)
    changing = active_vol_ok & (v1 != v0)

    dv = safe_v1 - safe_v0
    near_one = xp.abs(dv) < 0.5 * safe_v0
    log_sig = xp.where(
        changing,
        xp.where(
            near_one,
            xp.log1p(xp.where(near_one, dv / safe_v0, 0.0)),
            xp.log(safe_v1) - xp.log(safe_v0),
        ),
        0.0,
    )

    psi = xp.zeros((m_cnt,), dtype=xp.float64)
    mag = xp.zeros((m_cnt,), dtype=xp.float64)
    ok = xp.where(active, vol_ok, True)

    u_cnt = bp.unheld_idx.shape[0]
    if u_cnt > 0:
        n_u = _gather_rows(n_arr, bp.unheld_idx, xp=xp)
        u_ok = xp.all(xp.isfinite(n_u) & (n_u >= 0.0), axis=0)
        safe_nu = xp.where((changing & u_ok)[None, :], n_u, 0.0)
        psi_u = -rt * species_sum(safe_nu, xp=xp) * log_sig
        mag_u = rt * species_sum(xp.abs(safe_nu), xp=xp) * xp.abs(log_sig)
        psi = psi + xp.where(changing & u_ok, psi_u, 0.0)
        mag = mag + xp.where(changing & u_ok, mag_u, 0.0)
        ok = ok & xp.where(active, u_ok, True)

    if n_imp_m is not None:
        n_imp = xp.broadcast_to(xp.asarray(n_imp_m, dtype=xp.float64), (m_cnt,))
        imp_ok = xp.isfinite(n_imp) & (n_imp >= 0.0)
        safe_imp = xp.where(changing & imp_ok, n_imp, 0.0)
        psi = psi + xp.where(changing & imp_ok, -rt * safe_imp * log_sig, 0.0)
        mag = mag + xp.where(changing & imp_ok, rt * xp.abs(safe_imp) * xp.abs(log_sig), 0.0)
        ok = ok & xp.where(active, imp_ok, True)

    b_cnt = bp.bind_idx.shape[0]
    if b_cnt > 0:
        n_l = _gather_rows(n_arr, bp.lig_idx, xp=xp)
        n_b = _gather_rows(n_arr, bp.bind_idx, xp=xp)
        if not bp.is_general:
            nl_ok = xp.all(xp.isfinite(n_l) & (n_l > 0.0), axis=0)
        else:
            nl_ok = xp.all(xp.isfinite(n_l), axis=0)
        nb_ok = xp.all(xp.isfinite(n_b) & (n_b >= 0.0), axis=0)
        safe_nl = xp.where((active_vol_ok & nl_ok)[None, :], n_l, 1.0)
        safe_nb = xp.where((active_vol_ok & nb_ok)[None, :], n_b, 0.0)
        in_range = (
            active_vol_ok
            & nl_ok
            & nb_ok
            & _conc_in_range(safe_nl, safe_nb, safe_v0, xp=xp)
            & _conc_in_range(safe_nl, safe_nb, safe_v1, xp=xp)
        )
        eval_mask = changing & in_range
        nl_in = xp.where(eval_mask[None, :], safe_nl, 1.0)
        nb_in = xp.where(eval_mask[None, :], safe_nb, 0.0)
        v0_in = xp.where(eval_mask, safe_v0, 1.0)
        v1_in = xp.where(eval_mask, safe_v1, 1.0)

        # Batch (V0, V1) into one equilibrium solve so JAX traces the solver once.
        nl_both = xp.concatenate((nl_in / v0_in[None, :], nl_in / v1_in[None, :]), axis=1)
        nb_both = xp.concatenate((nb_in / v0_in[None, :], nb_in / v1_in[None, :]), axis=1)
        u_both, x_both, _, ok_both = solve_buffered_equilibrium(nl_both, nb_both, bp, xp=xp)
        u0, u1 = u_both[:, :m_cnt], u_both[:, m_cnt:]
        x0, x1 = x_both[:, :m_cnt], x_both[:, m_cnt:]
        ok0, ok1 = ok_both[:m_cnt], ok_both[m_cnt:]
        d = xp.where(eval_mask[None, :], u1 - u0, 0.0)
        arg = xp.where(eval_mask[None, :], d + log_sig[None, :], 0.0)
        small_arg = xp.abs(arg) < 0.5
        dvx = xp.where(
            small_arg,
            (v0_in[None, :] * x0) * xp.expm1(xp.where(small_arg, arg, 0.0)),
            v1_in[None, :] * x1 - v0_in[None, :] * x0,
        )
        t_lig = xp.sum(nl_in * d - dvx, axis=0)
        t_lig_mag = xp.sum(xp.abs(nl_in * d) + xp.abs(dvx), axis=0)

        if not bp.is_general:
            k = xp.asarray(bp.k_mM, dtype=xp.float64)[:, None]
            log_k = xp.log(k)
            h0 = x0[0:1, :]
            p0 = h0 / (h0 + k)
            small_d = xp.abs(d) < 0.5
            d_log_p = xp.where(
                small_d,
                xp.log1p(p0 * xp.expm1(xp.where(small_d, d, 0.0))),
                xp.logaddexp(0.0, u1[0:1, :] - log_k) - xp.logaddexp(0.0, u0[0:1, :] - log_k),
            )
        else:
            log_beta = xp.asarray(bp.log_beta, dtype=xp.float64)
            counts = xp.asarray(bp.counts, dtype=xp.float64)
            present = xp.asarray(bp.present, dtype=bool)
            _, log_p0, p0 = rb._forms(u0, log_beta, counts, present, xp=xp)
            _, log_p1, _ = rb._forms(u1, log_beta, counts, present, xp=xp)
            shift = xp.where(present[:, :, None], xp.einsum("bfl,lm->bfm", counts, d), 0.0)
            small_s = xp.max(xp.abs(shift), axis=1) < 0.5
            safe_s = xp.where(small_s[:, None, :], shift, 0.0)
            term = xp.where(present[:, :, None] & (p0 > 0.0), p0 * xp.expm1(safe_s), 0.0)
            d_log_p = xp.where(
                small_s,
                xp.log1p(xp.sum(term, axis=1)),
                log_p1 - log_p0,
            )

        t_bind = -xp.sum(nb_in * (log_sig[None, :] + d_log_p), axis=0)
        t_bind_mag = xp.sum(xp.abs(nb_in) * (xp.abs(log_sig[None, :]) + xp.abs(d_log_p)), axis=0)
        psi_b = rt * (t_lig + t_bind)
        mag_b = rt * (t_lig_mag + t_bind_mag)
        ok_b = eval_mask & ok0 & ok1 & xp.isfinite(psi_b) & xp.isfinite(mag_b)
        psi = psi + xp.where(eval_mask & ok_b, psi_b, 0.0)
        mag = mag + xp.where(eval_mask & ok_b, mag_b, 0.0)
        ok = ok & xp.where(
            active,
            xp.where(changing, ok_b, nl_ok & nb_ok),
            True,
        )

    ok = ok & xp.where(active, xp.isfinite(psi) & xp.isfinite(mag), True)
    return xp.where(active & ok, psi, 0.0), xp.where(active & ok, mag, 0.0), ok


def buffered_osmotic_pressure_Pa(
    n_s_m,
    v_m,
    temperature_K,
    bp,
    *,
    n_imp_m=None,
    active_mask=None,
    xp=np,
):
    """Exact envelope-theorem buffered osmotic pressure ``Pi_buf`` in Pa (J/m^3):
        Pi_buf = R * T * (sum_l x_l + sum_b B_b + sum_u C_u + C_imp)

    with all concentrations ``x_l, B_b, C_u, C_imp`` in mM (= fmol/pL = mol/m^3).
    Uses free ligand concentrations ``x_l`` plus total binder concentrations ``B_b = n_{B,b} / V``
    (never double-counting bound complexes, which are already counted once inside ``B_b``).
    Satisfies ``d Psi_cell(n; V_0 -> V) / dV = -1e-3 * Pi_buf(n, V)`` identically.

    Returns ``(pi_Pa [M], ok [M])``.
    """
    n_arr = xp.asarray(n_s_m, dtype=xp.float64)
    m_cnt = n_arr.shape[1]
    v = xp.broadcast_to(xp.asarray(v_m, dtype=xp.float64), (m_cnt,))
    temp = xp.asarray(temperature_K, dtype=xp.float64)
    active = (
        xp.ones((m_cnt,), dtype=bool)
        if active_mask is None
        else xp.broadcast_to(xp.asarray(active_mask, dtype=bool), (m_cnt,))
    )

    temp_ok = xp.isfinite(temp) & (temp > 0.0)
    safe_temp = xp.where(temp_ok, temp, 1.0)
    vol_ok = temp_ok & xp.isfinite(v) & (v > 0.0)
    active_vol_ok = active & vol_ok
    safe_v = xp.where(active_vol_ok, v, 1.0)

    c_osm = xp.zeros((m_cnt,), dtype=xp.float64)
    ok = xp.where(active, vol_ok, True)

    u_cnt = bp.unheld_idx.shape[0]
    if u_cnt > 0:
        n_u = _gather_rows(n_arr, bp.unheld_idx, xp=xp)
        u_ok = xp.all(xp.isfinite(n_u) & (n_u >= 0.0), axis=0)
        safe_nu = xp.where((active_vol_ok & u_ok)[None, :], n_u, 0.0)
        c_osm = c_osm + species_sum(safe_nu / safe_v[None, :], xp=xp)
        ok = ok & xp.where(active, u_ok, True)

    if n_imp_m is not None:
        n_imp = xp.broadcast_to(xp.asarray(n_imp_m, dtype=xp.float64), (m_cnt,))
        imp_ok = xp.isfinite(n_imp) & (n_imp >= 0.0)
        safe_imp = xp.where(active_vol_ok & imp_ok, n_imp, 0.0)
        c_osm = c_osm + safe_imp / safe_v
        ok = ok & xp.where(active, imp_ok, True)

    b_cnt = bp.bind_idx.shape[0]
    if b_cnt > 0:
        n_l = _gather_rows(n_arr, bp.lig_idx, xp=xp)
        n_b = _gather_rows(n_arr, bp.bind_idx, xp=xp)
        if not bp.is_general:
            nl_ok = xp.all(xp.isfinite(n_l) & (n_l > 0.0), axis=0)
        else:
            nl_ok = xp.all(xp.isfinite(n_l), axis=0)
        nb_ok = xp.all(xp.isfinite(n_b) & (n_b >= 0.0), axis=0)
        safe_nl = xp.where((active_vol_ok & nl_ok)[None, :], n_l, 1.0)
        safe_nb = xp.where((active_vol_ok & nb_ok)[None, :], n_b, 0.0)
        eval_mask = active_vol_ok & nl_ok & nb_ok & _conc_in_range(safe_nl, safe_nb, safe_v, xp=xp)
        nl_in = xp.where(eval_mask[None, :], safe_nl, 1.0)
        nb_in = xp.where(eval_mask[None, :], safe_nb, 0.0)
        v_in = xp.where(eval_mask, safe_v, 1.0)
        c_b = nb_in / v_in[None, :]
        _, x, _, ok_eq = solve_buffered_equilibrium(nl_in / v_in[None, :], c_b, bp, xp=xp)
        ok_b = eval_mask & ok_eq
        c_buf = species_sum(x, xp=xp) + species_sum(c_b, xp=xp)
        c_osm = c_osm + xp.where(ok_b, c_buf, 0.0)
        ok = ok & xp.where(active, ok_b, True)

    pi_pa = R * safe_temp * c_osm
    ok = ok & xp.where(active, xp.isfinite(pi_pa) & (pi_pa >= 0.0), True)
    return xp.where(active & ok, pi_pa, 0.0), ok
