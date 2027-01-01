"""Tier-2 compiled CPU JAX regressions for Law A* box competition & unstaging closure,
compensated restage / repeated contact / checkpoints, and substep splits across all variants.

Split out of tests/unit/test_species_exchange.py (Tests 23, 25, 26).
"""

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_phase2b_raw, _fr84_raw, definition


def test_physical_contact_box_competition_and_unstaging_closure():
    """Change 3 Group 3: Law A* generalized competition & unstaging closure across neutral and
    buffered, total and increment (including 55,000 mM Water) kernels at rho=8 (2 um cubes on
    1 um mesh), checking isolated cubes, boundary-sharing physically disjoint cubes (sigma=1),
    coincident/overlapping cubes (sigma=1/D_max, 0-ULP permutation invariance), and NumPy ==
    jax.jit."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    shape = (8, 6, 6)
    nx, ny, nz = shape
    n_vox = nx * ny * nz
    dx = np.full(3, 1e-6, dtype=np.float64)
    low = np.zeros(3, dtype=np.float64)
    per = np.zeros(3, dtype=bool)
    v_vox = 1e-3  # 1 um^3 in pL
    v_contact = 8e-3  # 2 um^3 in pL
    temp = 310.0

    # Steep 100x spatial gradient across the 8 um x-axis (0.1 mM -> 10.0 mM) + 55,000 mM Water row
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    zs = np.linspace(0.0, 1.0, nz)
    grad_c = (
        0.1
        * (100.0 ** xs[None, None, :])
        * (1.0 + 0.5 * ys[None, :, None])
        * (1.0 + 0.3 * zs[:, None, None])
    )
    water_c = (
        55000.0 + 1e-3 * xs[None, None, :] - 5e-4 * ys[None, :, None] + 0.0 * zs[:, None, None]
    )
    grid_2sp = np.stack([grad_c * v_vox, water_c * v_vox], axis=0)
    n_base_2sp = np.array([1.0 * v_vox, 55000.0 * v_vox], dtype=np.float64)
    d_grid_2sp = grid_2sp - n_base_2sp[:, None, None, None]

    def _box_stencils(positions):
        p_arr = np.asarray(positions, dtype=np.float64)
        p_cnt = p_arr.shape[0]
        return cg.compute_stencils(
            p_arr,
            low,
            dx,
            shape,
            per,
            np.full(p_cnt, cg.FOOTPRINT_BOX, dtype=np.int64),
            np.ones(p_cnt),
            27,
            box_sizes_m=np.full((p_cnt, 3), 2e-6),
            box_span_xyz=(3, 3, 3),
            xp=np,
        )

    # 1. Isolated 2 um cube on 1 um mesh (aligned & half-shifted): sigma == 1, Phase 1 + 2a
    # total/inc closure
    for pos_iso in ([[2.0e-6, 2.0e-6, 2.0e-6]], [[2.5e-6, 2.5e-6, 2.5e-6]]):
        idx, w = _box_stencils(pos_iso)
        rho = np.array([8.0], dtype=np.float64)
        sig, d_vox = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=np)
        assert np.allclose(sig, [1.0], rtol=0.0, atol=1e-15)
        assert float(np.max(d_vox)) <= 1.0 + 4.0 * np.finfo(float).eps

        n_in = cg.sample_ports(grid_2sp, idx, w, volume_ratios=rho, xp=np)
        # Deep uptake on species 0 (90% depleted) & strong secretion on species 0 (+400%), tiny
        # Water change
        for frac0 in (0.10, 5.0):
            n_out = n_in.copy()
            n_out[0, 0] = n_in[0, 0] * frac0
            n_out[1, 0] = n_in[1, 0] - 1e-6  # tiny 1e-6 fmol Water uptake on 440 fmol stock!
            ds = n_in - n_out

            # Phase 1 disjoint unstage_ports
            g1, q1, df1, _, ok1 = cg.unstage_ports(
                grid_2sp, idx, w, n_in, n_out, v_vox, temp, volume_ratios=rho, xp=np
            )
            assert bool(ok1) and float(q1[0]) >= -cg.HEAT_FLOOR_PJ
            assert np.allclose(
                np.sum(g1 - grid_2sp, axis=(1, 2, 3)) + np.sum(ds, axis=1), 0.0, atol=1e-13
            )
            df_grid1 = float(np.sum(cg.ideal_dF_endpoints_pJ(grid_2sp, g1, v_vox, temp, xp=np)))
            assert abs(df_grid1 - float(df1[0]) + float(q1[0])) < 1e-12

            # Phase 2a overlapping total & increment (including Water precision!)
            g2, q2, df2, _, sd2, ok2 = cg.unstage_ports_overlapping(
                grid_2sp, idx, w, sig, n_in, n_out, v_vox, temp, volume_ratios=rho, xp=np
            )
            d2, q2i, df2i, _, sd2i, ok2i = cg.unstage_ports_overlapping_increment(
                d_grid_2sp, n_base_2sp, idx, w, sig, n_in, ds, v_vox, temp, volume_ratios=rho, xp=np
            )
            assert bool(ok2) and bool(ok2i)
            assert np.allclose(g2, g1, rtol=1e-14, atol=1e-15)
            assert np.allclose(q2, q1, rtol=1e-13, atol=1e-15)
            assert np.allclose(df2, df1, rtol=1e-13, atol=1e-15)
            assert np.allclose(n_base_2sp[:, None, None, None] + d2, g2, rtol=1e-14, atol=1e-14)
            assert np.allclose(np.sum(sd2, axis=2), ds, rtol=1e-14, atol=1e-15)
            assert np.allclose(sd2i, sd2, rtol=1e-13, atol=1e-14)
            df_grid2i = float(
                np.sum(
                    cg.ideal_dF_increment_change_pJ(
                        n_base_2sp[:, None, None, None], d_grid_2sp, d2, v_vox, temp, xp=np
                    )
                )
            )
            assert abs(df_grid2i - float(df2i[0]) + float(q2i[0])) < 1e-12

            # Phase 1 increment unstage_ports_increment
            d1i, q1i, df1i, _, ok1i = cg.unstage_ports_increment(
                d_grid_2sp, n_base_2sp, idx, w, n_in, ds, v_vox, temp, volume_ratios=rho, xp=np
            )
            assert bool(ok1i) and np.allclose(d1i, d2, rtol=1e-14, atol=1e-15)
            assert np.allclose(q1i, q2i, rtol=1e-14, atol=1e-15)

    # 2. Two physically disjoint 2 um cubes sharing boundary 1 um voxels (x in [0.5,2.5] &
    # [2.5,4.5]):
    #    share voxel plane i_x=2 (each 0.5 um overlap -> D_v <= 1.0 -> sigma_0 == sigma_1 == 1.0!)
    idx_sh, w_sh = _box_stencils([[1.5e-6, 2.5e-6, 2.5e-6], [3.5e-6, 2.5e-6, 2.5e-6]])
    rho2 = np.array([8.0, 8.0], dtype=np.float64)
    assert bool(cg.footprints_overlap(idx_sh, w_sh, xp=np))  # share voxel index i_x=2
    sig_sh, d_sh = cg.compute_overlap_partitions(idx_sh, w_sh, n_vox, volume_ratios=rho2, xp=np)
    assert np.allclose(sig_sh, [1.0, 1.0], rtol=0.0, atol=1e-15)
    assert float(np.max(d_sh)) <= 1.0 + 4.0 * np.finfo(float).eps

    # 3. Two & four overlapping 2 um cubes: coincident (sigma=1/2, 1/4) + partial overlap + 0-ULP
    # permutation + jax.jit
    idx_c2, w_c2 = _box_stencils([[2.5e-6, 2.5e-6, 2.5e-6], [2.5e-6, 2.5e-6, 2.5e-6]])
    sig_c2, _ = cg.compute_overlap_partitions(idx_c2, w_c2, n_vox, volume_ratios=rho2, xp=np)
    assert np.allclose(sig_c2, [0.5, 0.5], rtol=0.0, atol=1e-15)

    idx_c4, w_c4 = _box_stencils([[2.5e-6, 2.5e-6, 2.5e-6]] * 4)
    sig_c4, _ = cg.compute_overlap_partitions(
        idx_c4, w_c4, n_vox, volume_ratios=np.full(4, 8.0), xp=np
    )
    assert np.allclose(sig_c4, np.full(4, 0.25), rtol=0.0, atol=1e-15)

    # Partial overlap of 3 cubes with uptake, secretion, and mixed fluxes + 0-ULP permutation
    # invariance
    pos_ov = [[2.2e-6, 2.5e-6, 2.5e-6], [3.0e-6, 2.8e-6, 2.5e-6], [2.6e-6, 2.5e-6, 3.1e-6]]
    idx_ov, w_ov = _box_stencils(pos_ov)
    rho3 = np.full(3, 8.0, dtype=np.float64)
    sig_ov, d_ov = cg.compute_overlap_partitions(idx_ov, w_ov, n_vox, volume_ratios=rho3, xp=np)
    assert np.all((sig_ov > 0.0) & (sig_ov < 1.0))
    # Verify total active occupancy fraction F_tilde_v <= 1 everywhere!
    f_tilde = np.zeros(n_vox, dtype=np.float64)
    for p_i in range(3):
        np.add.at(f_tilde, idx_ov[p_i], sig_ov[p_i] * rho3[p_i] * w_ov[p_i])
    assert float(np.max(f_tilde)) <= 1.0 + 16.0 * np.finfo(float).eps

    n_in_ov = cg.sample_ports_partitioned(grid_2sp, idx_ov, w_ov, sig_ov, volume_ratios=rho3, xp=np)
    n_out_ov = n_in_ov * np.array([[0.3, 2.4, 0.7], [1.0 - 1e-9, 1.0 + 2e-9, 1.0 - 5e-10]])
    ds_ov = n_in_ov - n_out_ov
    g_ov, q_ov, df_ov, _, sd_ov, ok_ov = cg.unstage_ports_overlapping(
        grid_2sp, idx_ov, w_ov, sig_ov, n_in_ov, n_out_ov, v_vox, temp, volume_ratios=rho3, xp=np
    )
    assert bool(ok_ov) and np.all(q_ov >= -cg.HEAT_FLOOR_PJ)
    assert np.allclose(
        np.sum(g_ov - grid_2sp, axis=(1, 2, 3)) + np.sum(ds_ov, axis=1), 0.0, atol=1e-13
    )
    df_grid_ov = float(np.sum(cg.ideal_dF_endpoints_pJ(grid_2sp, g_ov, v_vox, temp, xp=np)))
    assert abs(df_grid_ov - float(np.sum(df_ov)) + float(np.sum(q_ov))) < 1e-12

    # Increment + jax.jit parity
    j_unstage_inc = jax.jit(
        lambda dg, nb, i_a, w_a, s_a, ni, ds_a, r_a: cg.unstage_ports_overlapping_increment(
            dg, nb, i_a, w_a, s_a, ni, ds_a, v_vox, temp, volume_ratios=r_a, xp=jnp
        )
    )
    d_ov_np, q_ov_i, df_ov_i, _, sd_ov_i, ok_ov_i = cg.unstage_ports_overlapping_increment(
        d_grid_2sp,
        n_base_2sp,
        idx_ov,
        w_ov,
        sig_ov,
        n_in_ov,
        ds_ov,
        v_vox,
        temp,
        volume_ratios=rho3,
        xp=np,
    )
    d_ov_j, q_ov_j, df_ov_j, _, sd_ov_j, ok_ov_j = j_unstage_inc(
        jnp.asarray(d_grid_2sp),
        jnp.asarray(n_base_2sp),
        jnp.asarray(idx_ov),
        jnp.asarray(w_ov),
        jnp.asarray(sig_ov),
        jnp.asarray(n_in_ov),
        jnp.asarray(ds_ov),
        jnp.asarray(rho3),
    )
    assert bool(ok_ov_i) and bool(ok_ov_j)
    assert np.allclose(n_base_2sp[:, None, None, None] + d_ov_np, g_ov, rtol=1e-14, atol=1e-14)
    assert np.allclose(d_ov_np, np.asarray(d_ov_j), rtol=1e-14, atol=1e-15)
    assert np.allclose(q_ov_i, np.asarray(q_ov_j), rtol=1e-13, atol=1e-15)
    assert np.allclose(df_ov_i, np.asarray(df_ov_j), rtol=1e-13, atol=1e-15)
    df_grid_ovi = float(
        np.sum(
            cg.ideal_dF_increment_change_pJ(
                n_base_2sp[:, None, None, None], d_grid_2sp, d_ov_np, v_vox, temp, xp=np
            )
        )
    )
    assert abs(df_grid_ovi - float(np.sum(df_ov_i)) + float(np.sum(q_ov_i))) < 1e-12

    # 0-ULP port permutation invariance on overlapping cubes!
    perm = [2, 0, 1]
    idx_p, w_p = idx_ov[perm], w_ov[perm]
    sig_p, _ = cg.compute_overlap_partitions(idx_p, w_p, n_vox, volume_ratios=rho3[perm], xp=np)
    assert np.array_equal(sig_p, sig_ov[perm])
    g_p, q_p, df_p, _, _, ok_p = cg.unstage_ports_overlapping(
        grid_2sp,
        idx_p,
        w_p,
        sig_p,
        n_in_ov[:, perm],
        n_out_ov[:, perm],
        v_vox,
        temp,
        volume_ratios=rho3[perm],
        xp=np,
    )
    assert bool(ok_p)
    assert np.array_equal(g_p, g_ov)
    assert np.array_equal(q_p, q_ov[perm])
    assert np.array_equal(df_p, df_ov[perm])

    # 4. Buffered Phase 2b total & increment unstaging closure at rho=8 (isolated + overlapping,
    # NumPy == jax.jit)
    raw_b = _fr84_phase2b_raw(
        buffered_outside=True, n_cells=1, grid_shape=shape, spacing_m=(1e-6, 1e-6, 1e-6)
    )
    sp_b = parse_spec(raw_b)
    _, p_b = get_model(sp_b.model).initial_values(sp_b)
    bp = cfe._closure_params_from_layout(p_b)
    # Build 2-species [H_tot, B_tot] grid with strong spatial gradients
    h_free_g = 1e-4 * (
        1.0 + 3.0 * xs[None, None, :] + 0.5 * ys[None, :, None] + 0.0 * zs[:, None, None]
    )
    b_tot_g = 1.0 * (
        1.0 + 0.8 * xs[None, None, :] + 0.0 * ys[None, :, None] + 0.4 * zs[:, None, None]
    )
    k_b = float(bp.k_mM[0])
    h_tot_g = h_free_g + b_tot_g * h_free_g / (h_free_g + k_b)
    g_buf = np.stack([h_tot_g * v_vox, b_tot_g * v_vox], axis=0)
    nb_buf = np.array([float(np.mean(g_buf[0])), float(np.mean(g_buf[1]))], dtype=np.float64)
    dg_buf = g_buf - nb_buf[:, None, None, None]
    u0_buf, _, _, ok_u0 = cg.solve_buffered_equilibrium(
        g_buf[0:1].reshape((1, -1)) / v_vox, g_buf[1:2].reshape((1, -1)) / v_vox, bp, xp=np
    )
    assert bool(np.all(ok_u0))

    n_in_b = cg.sample_ports_partitioned(g_buf, idx_ov, w_ov, sig_ov, volume_ratios=rho3, xp=np)
    # Perturb H_tot (uptake on p0, secretion on p1, mild uptake on p2) keeping B_tot positive
    n_out_b = n_in_b.copy()
    n_out_b[0, :] *= np.array([0.85, 1.15, 0.92])
    n_out_b[1, :] *= np.array([0.95, 1.05, 1.0])
    ds_b = n_in_b - n_out_b

    gb1, qb1, dfb1, _, sdb1, okb1 = cg.unstage_ports_buffered(
        g_buf, idx_ov, w_ov, sig_ov, n_in_b, n_out_b, v_vox, temp, bp, volume_ratios=rho3, xp=np
    )
    dgb1, qbi1, dfbi1, _, sdbi1, okbi1 = cg.unstage_ports_buffered_increment(
        dg_buf,
        nb_buf,
        idx_ov,
        w_ov,
        sig_ov,
        n_in_b,
        ds_b,
        v_vox,
        temp,
        bp,
        volume_ratios=rho3,
        xp=np,
    )
    j_buf_inc = jax.jit(
        lambda dg, nb, i_a, w_a, s_a, ni, ds_a, r_a: cg.unstage_ports_buffered_increment(
            dg, nb, i_a, w_a, s_a, ni, ds_a, v_vox, temp, bp, volume_ratios=r_a, xp=jnp
        )
    )
    dgb_j, qbi_j, dfbi_j, _, sdbi_j, okbi_j = j_buf_inc(
        jnp.asarray(dg_buf),
        jnp.asarray(nb_buf),
        jnp.asarray(idx_ov),
        jnp.asarray(w_ov),
        jnp.asarray(sig_ov),
        jnp.asarray(n_in_b),
        jnp.asarray(ds_b),
        jnp.asarray(rho3),
    )
    assert bool(okb1) and bool(okbi1) and bool(okbi_j)
    assert np.all(qb1 >= -cg.HEAT_FLOOR_PJ)
    assert np.allclose(np.sum(gb1 - g_buf, axis=(1, 2, 3)) + np.sum(ds_b, axis=1), 0.0, atol=1e-14)
    assert np.allclose(nb_buf[:, None, None, None] + dgb1, gb1, rtol=1e-14, atol=1e-15)
    assert np.allclose(dgb1, np.asarray(dgb_j), rtol=1e-14, atol=1e-15)
    assert np.allclose(qbi1, np.asarray(qbi_j), rtol=1e-13, atol=1e-15)
    assert np.allclose(dfbi1, np.asarray(dfbi_j), rtol=1e-13, atol=1e-15)
    assert np.allclose(sdb1, sdbi1, rtol=1e-13, atol=1e-15)
    df_grid_b, _, ok_dfb = cg.buffered_grid_free_energy_change_pJ(
        g_buf, gb1, u0_buf, v_vox, temp, bp, xp=np
    )
    assert bool(ok_dfb)
    assert abs(float(df_grid_b) - float(np.sum(dfb1)) + float(np.sum(qb1))) < 1e-12
    # Volume-gauge bridge evaluates cleanly on V_contact (v_port = 8e-3 pL)
    dpsi_t, _, ok_vt = cg.volume_gauge_bridge_diff_pJ(
        n_in_b, n_out_b, sig_ov, np.full(3, v_contact), temp, bp, xp=np
    )
    dpsi_i, _, ok_vi = cg.volume_gauge_bridge_diff_increment_pJ(
        n_in_b, ds_b, sig_ov, np.full(3, v_contact), temp, bp, xp=np
    )
    assert bool(np.all(ok_vt)) and bool(np.all(ok_vi))
    assert np.allclose(dpsi_t, dpsi_i, rtol=1e-13, atol=1e-15)

    # 5. Blocker-1 regression: non-dyadic (2 um on 0.75 um, rho=18.96, K=64) and large-rho
    #    (6 um on 1.0 um, rho=216, K=343) compensated proportional normalization keeps
    # f_max - 1 <= 2 ULPs, isolated sigma == 1.0, and unstage_ports / unstage_ports_increment ok ==
    # True
    eps64 = float(np.finfo(float).eps)
    for box_l, dx_s, sh_hr, pos_hr, span_hr in (
        (2.0e-6, 0.75e-6, (6, 6, 6), [[2.25e-6, 2.25e-6, 2.25e-6]], (4, 4, 4)),
        (6.0e-6, 1.0e-6, (8, 8, 8), [[4.0e-6, 4.0e-6, 4.0e-6]], (7, 7, 7)),
    ):
        k_hr = span_hr[0] * span_hr[1] * span_hr[2]
        n_v_hr = sh_hr[0] * sh_hr[1] * sh_hr[2]
        v_vox_hr = cg.PL_PER_M3 * (dx_s**3)
        rho_val = (box_l / dx_s) ** 3
        rho_hr = np.array([rho_val], dtype=np.float64)
        idx_hr, w_hr = cg.compute_stencils(
            np.asarray(pos_hr, dtype=np.float64),
            low,
            np.full(3, dx_s, dtype=np.float64),
            sh_hr,
            per,
            np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
            np.ones(1),
            k_hr,
            box_sizes_m=np.full((1, 3), box_l, dtype=np.float64),
            box_span_xyz=span_hr,
            xp=np,
        )
        assert abs(float(np.sum(w_hr[0])) - 1.0) <= 2.0 * eps64
        assert float(np.max(rho_val * w_hr[0])) - 1.0 <= 2.0 * eps64
        sig_hr, _ = cg.compute_overlap_partitions(idx_hr, w_hr, n_v_hr, volume_ratios=rho_hr, xp=np)
        assert abs(float(sig_hr[0]) - 1.0) <= 2.0 * eps64
        if box_l == 6.0e-6:
            assert float(sig_hr[0]) == 1.0
        xs_h = np.linspace(0.5, 2.5, sh_hr[0])
        g_hr = (xs_h[None, None, :] * np.ones((sh_hr[2], sh_hr[1], 1)) * v_vox_hr)[None]
        nb_hr = np.array([1.5 * v_vox_hr], dtype=np.float64)
        dg_hr = g_hr - nb_hr[:, None, None, None]
        n_in_hr = cg.sample_ports(g_hr, idx_hr, w_hr, volume_ratios=rho_hr, xp=np)
        for fac_hr in (0.4, 2.2):
            n_out_hr = n_in_hr * fac_hr
            ds_hr = n_in_hr - n_out_hr
            g_hr1, q_hr1, df_hr1, _, ok_hr1 = cg.unstage_ports(
                g_hr, idx_hr, w_hr, n_in_hr, n_out_hr, v_vox_hr, temp, volume_ratios=rho_hr, xp=np
            )
            dg_hr1, q_hri, df_hri, _, ok_hri = cg.unstage_ports_increment(
                dg_hr,
                nb_hr,
                idx_hr,
                w_hr,
                n_in_hr,
                ds_hr,
                v_vox_hr,
                temp,
                volume_ratios=rho_hr,
                xp=np,
            )
            assert bool(ok_hr1) and bool(ok_hri)
            assert np.allclose(nb_hr[:, None, None, None] + dg_hr1, g_hr1, rtol=1e-13, atol=1e-15)
            df_g_hr = float(np.sum(cg.ideal_dF_endpoints_pJ(g_hr, g_hr1, v_vox_hr, temp, xp=np)))
            assert abs(df_g_hr - float(df_hr1[0]) + float(q_hr1[0])) < 1e-12
            assert np.isclose(float(q_hri[0]), float(q_hr1[0]), rtol=1e-12, atol=1e-15)

    # 6. SplitReturns 3d(vii): K = 2 non-power-of-two 100%-covered deep depletion across all 5
    #    unstage_ports* kernels (XLA FMA-safe TwoSum/pair_add & alpha barrier: 0-ULP NumPy ==
    #    compiled CPU JAX) plus -0.0 untouched-voxel signbit parity.
    v_sr = 1.0
    t_sr = 310.0
    bp_sr = cg.BufferedClosureParams(
        is_general=False,
        is_b4=np.asarray(True),
        lig_idx=np.array([0], dtype=np.int64),
        bind_idx=np.array([1], dtype=np.int64),
        unheld_idx=np.zeros((0,), dtype=np.int64),
        k_mM=np.array([1e-4], dtype=np.float64),
        k_on=np.array([1e8], dtype=np.float64),
        mu_base_prime=np.zeros((1,), dtype=np.float64),
        counts=np.zeros((1, 2, 1), dtype=np.float64),
        present=np.ones((1, 2), dtype=bool),
        log_beta=np.zeros((1, 2), dtype=np.float64),
        comp_l=np.ones((1, 1), dtype=np.float64),
        comp_b=np.ones((1, 1), dtype=np.float64),
        margin_vertices=np.zeros((0, 1), dtype=np.float64),
        step_matrix=np.zeros((0, 0), dtype=np.float64),
        step_from=np.zeros((0,), dtype=np.int64),
        step_ligand=np.zeros((0,), dtype=np.int64),
        step_kon=np.zeros((0,), dtype=np.float64),
        conservation=np.zeros((2, 0), dtype=np.float64),
    )
    jbp_sr = bp_sr._replace(
        **{f: jnp.asarray(getattr(bp_sr, f)) for f in bp_sr._fields if f != "is_general"}
    )
    jit_p1_k2 = jax.jit(
        lambda g, i, wt, ni, no, r: cg.unstage_ports(
            g, i, wt, ni, no, v_sr, t_sr, volume_ratios=r, xp=jnp
        )
    )
    jit_ov_k2 = jax.jit(
        lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
            g, i, wt, s, ni, no, v_sr, t_sr, xp=jnp
        )
    )
    jit_buf_k2 = jax.jit(
        lambda g, i, wt, s, ni, no: cg.unstage_ports_buffered(
            g, i, wt, s, ni, no, v_sr, t_sr, jbp_sr, xp=jnp
        )
    )
    jit_ovi_k2 = jax.jit(
        lambda d, nb, i, wt, s, ni, ds: cg.unstage_ports_overlapping_increment(
            d, nb, i, wt, s, ni, ds, v_sr, t_sr, xp=jnp
        )
    )
    jit_bufi_k2 = jax.jit(
        lambda d, nb, i, wt, s, ni, ds: cg.unstage_ports_buffered_increment(
            d, nb, i, wt, s, ni, ds, v_sr, t_sr, jbp_sr, xp=jnp
        )
    )
    idx_k2_1p = np.array([[0, 1]], dtype=np.int64)
    idx_np2_2p = np.array([[0, 1], [0, 1]], dtype=np.int64)
    sig_np2_2p = np.array([1.0, 1.0], dtype=np.float64)
    nb1_z = np.zeros(1, dtype=np.float64)
    nb2_z = np.zeros(2, dtype=np.float64)
    for a_np2, n0_pair in ((0.3, (1.1, 1.7)), (0.37, (0.7, 2.3)), (0.73, (1.9, 0.9))):
        g_np2 = np.array([[[[n0_pair[0], n0_pair[1]]]]], dtype=np.float64)
        a_p1 = max(a_np2, 1.0 - a_np2)
        w_p1_np2 = np.array([[a_p1, 1.0 - a_p1]], dtype=np.float64)
        rho_p1_np2 = np.array([1.0 / a_p1], dtype=np.float64)
        nin_p1_np2 = cg.sample_ports(g_np2, idx_k2_1p, w_p1_np2, volume_ratios=rho_p1_np2, xp=np)
        nout_p1_np2 = nin_p1_np2 * 2.0**-54
        gp1_np, *_, okp1_np = cg.unstage_ports(
            g_np2,
            idx_k2_1p,
            w_p1_np2,
            nin_p1_np2,
            nout_p1_np2,
            v_sr,
            t_sr,
            volume_ratios=rho_p1_np2,
            xp=np,
        )
        gp1_jx, *_, okp1_jx = map(
            np.asarray,
            jit_p1_k2(
                jnp.asarray(g_np2),
                jnp.asarray(idx_k2_1p),
                jnp.asarray(w_p1_np2),
                jnp.asarray(nin_p1_np2),
                jnp.asarray(nout_p1_np2),
                jnp.asarray(rho_p1_np2),
            ),
        )
        assert bool(okp1_np) == bool(okp1_jx) and np.array_equal(gp1_np, gp1_jx)

        w_np2 = np.array([[a_np2, 1.0 - a_np2], [1.0 - a_np2, a_np2]], dtype=np.float64)
        nin_np2 = cg.sample_ports_partitioned(g_np2, idx_np2_2p, w_np2, sig_np2_2p, xp=np)
        nout_np2 = nin_np2 * 2.0**-54
        go_np, *_, oko_np = cg.unstage_ports_overlapping(
            g_np2, idx_np2_2p, w_np2, sig_np2_2p, nin_np2, nout_np2, v_sr, t_sr, xp=np
        )
        go_jx, *_, oko_jx = map(
            np.asarray,
            jit_ov_k2(
                jnp.asarray(g_np2),
                jnp.asarray(idx_np2_2p),
                jnp.asarray(w_np2),
                jnp.asarray(sig_np2_2p),
                jnp.asarray(nin_np2),
                jnp.asarray(nout_np2),
            ),
        )
        assert bool(oko_np) == bool(oko_jx) and np.array_equal(go_np, go_jx)

        g_np2_b = np.concatenate((g_np2, np.ones_like(g_np2)), axis=0)
        nin_np2_b = cg.sample_ports_partitioned(g_np2_b, idx_np2_2p, w_np2, sig_np2_2p, xp=np)
        nout_np2_b = nin_np2_b.copy()
        nout_np2_b[0] = nin_np2_b[0] * 2.0**-54
        gb_np, *_, okb_np = cg.unstage_ports_buffered(
            g_np2_b,
            idx_np2_2p,
            w_np2,
            sig_np2_2p,
            nin_np2_b,
            nout_np2_b,
            v_sr,
            t_sr,
            bp_sr,
            xp=np,
        )
        gb_jx, *_, okb_jx = map(
            np.asarray,
            jit_buf_k2(
                jnp.asarray(g_np2_b),
                jnp.asarray(idx_np2_2p),
                jnp.asarray(w_np2),
                jnp.asarray(sig_np2_2p),
                jnp.asarray(nin_np2_b),
                jnp.asarray(nout_np2_b),
            ),
        )
        assert bool(okb_np) == bool(okb_jx) and np.array_equal(gb_np, gb_jx)

        ds_np2 = nin_np2 - nin_np2 * 2.0**-50
        gi_np, *_, oki_np = cg.unstage_ports_overlapping_increment(
            g_np2, nb1_z, idx_np2_2p, w_np2, sig_np2_2p, nin_np2, ds_np2, v_sr, t_sr, xp=np
        )
        gi_jx, *_, oki_jx = map(
            np.asarray,
            jit_ovi_k2(
                jnp.asarray(g_np2),
                jnp.asarray(nb1_z),
                jnp.asarray(idx_np2_2p),
                jnp.asarray(w_np2),
                jnp.asarray(sig_np2_2p),
                jnp.asarray(nin_np2),
                jnp.asarray(ds_np2),
            ),
        )
        assert bool(oki_np) == bool(oki_jx) and np.array_equal(gi_np, gi_jx)

        ds_np2_b = np.zeros_like(nin_np2_b)
        ds_np2_b[0] = nin_np2_b[0] - nin_np2_b[0] * 2.0**-50
        gbi_np, *_, okbi_np = cg.unstage_ports_buffered_increment(
            g_np2_b,
            nb2_z,
            idx_np2_2p,
            w_np2,
            sig_np2_2p,
            nin_np2_b,
            ds_np2_b,
            v_sr,
            t_sr,
            bp_sr,
            xp=np,
        )
        gbi_jx, *_, okbi_jx = map(
            np.asarray,
            jit_bufi_k2(
                jnp.asarray(g_np2_b),
                jnp.asarray(nb2_z),
                jnp.asarray(idx_np2_2p),
                jnp.asarray(w_np2),
                jnp.asarray(sig_np2_2p),
                jnp.asarray(nin_np2_b),
                jnp.asarray(ds_np2_b),
            ),
        )
        assert bool(okbi_np) == bool(okbi_jx) and np.array_equal(gbi_np, gbi_jx)

    base_neg0 = np.array([[-0.0, 1.0, -0.0]], dtype=np.float64)
    idx_neg0 = np.array([1], dtype=np.int64)
    val_neg0 = np.array([[-0.0]], dtype=np.float64)
    jscatter_neg0 = jax.jit(
        lambda b, i, v: cg._canonical_pair_scatter_add_batched(b, i, v, xp=jnp)
    )
    h_n0_np, l_n0_np = cg._canonical_pair_scatter_add_batched(
        base_neg0, idx_neg0, val_neg0, xp=np
    )
    h_n0_jx, l_n0_jx = map(
        np.asarray,
        jscatter_neg0(
            jnp.asarray(base_neg0), jnp.asarray(idx_neg0), jnp.asarray(val_neg0)
        ),
    )
    assert h_n0_np.tobytes() == h_n0_jx.tobytes()
    assert l_n0_np.tobytes() == l_n0_jx.tobytes()
    assert not np.any(np.signbit(h_n0_np)) and not np.any(np.signbit(l_n0_np))


def test_continuum_compensated_restage_repeated_contact_stationary_ports_and_checkpoints(tmp_path):
    """Fast Tier-1 checks for Change 2 compensated restage low-part accounting (~9 s cold on
    1 CPU core, zero full-world XLA compiles; compiled row_checks='device' + LiveMotorSession
    mid-step reversal lives in Tier-3 test_rotary_load_restart_part6.py):
    - Neutral 3-port 55,000 mM Water repeated contact -> separation -> re-contact -> separation
      (moving p_0, stationary collided p_1, stationary disjoint p_2): host + jitted
      device_balances < 4.75e-20 fmol on field_debit_sync, outside (each port separately), total;
      m.check_values passes; active field_restage_delta_comp_fmol > 1e-13 on both colliding ports.
    - Mid-contact write_snapshot/load_snapshot + jit=False LiveMotorSession save/load 0-ULP
      parity, planted-fault comp-zeroing resume (> 1e-13 permanent error after separation),
      NaN domain_valid refusal, and Change 1+2 mid-step sub-tick split during repeated contact.
    - Continuous nonzero Water flux during overlap (field_debit_sync < 4.75e-20 fmol, zero false
      refusal in check_values), standalone stationary disjoint_only port, buffered 3-port Water
      + H/B/Cl (host + device_balances + counter-ion NaN/summary), D148 static-absence jaxpr
      identity, and fail-closed composite outside-pair mutation guard."""
    import copy

    import jax

    from cells.execution.live_session import LiveMotorSession
    from cells.execution.runner import Checkpoint
    from cells.execution.schedule import event_index
    from cells.execution.windows import WindowPolicy
    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.models import surface_pump_v3
    from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY
    from cells.records.io import load_snapshot, write_snapshot
    from cells.registry.models import get_model

    WATER_TOL = 4.75e-20
    dx = 1e-5
    dt = 0.0009765625  # exact binary64 1/1024 s so 0.25*dt sub-steps are exact
    n_steps = 8

    def _neutral_3port_water_raw(*, perm_during_overlap: bool = False, with_motor: bool = False):
        pos0 = (0.5 * dx, 0.5 * dx, 0.5 * dx)
        pos1 = (1.5 * dx, 0.5 * dx, 0.5 * dx)
        pos2 = (4.5 * dx, 0.5 * dx, 0.5 * dx)
        c_vals = [55000.0 + 1e-4 * (i + 0.5) for i in range(6)] * 2
        # 3 contacts (k=1, 3, 5) and 3 separations (k=2, 4, 6..8):
        waypoints = [
            {"time": 0.0, "position_m": list(pos0)},
            {"time": 1 * dt, "position_m": list(pos1)},
            {"time": 2 * dt, "position_m": list(pos0)},
            {"time": 3 * dt, "position_m": list(pos1)},
            {"time": 4 * dt, "position_m": list(pos1)},
            {"time": 5 * dt, "position_m": list(pos0)},
            {"time": 6 * dt, "position_m": list(pos1)},
            {"time": 7 * dt, "position_m": list(pos0)},
            {"time": 8 * dt, "position_m": list(pos0)},
        ]
        raw = _fr84_raw(
            c_cell=55000.0,
            c_grid_init={"form": "explicit_array", "concentration_mM": c_vals},
            grid_shape=(6, 2, 1),
            spacing_m=(dx, dx, dx),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=2e-9,
            footprint="nearest",
            k_exch=1,
            dt=dt,
            end=n_steps * dt,
            init_pos=pos0,
            waypoints=waypoints,
            permeability=0.0,
            extra_ports=[
                {
                    "id": "p_1",
                    "outside_node": "port_1",
                    "initial_position_m": pos1,
                    "c0_mM": c_vals[1],
                },
                {
                    "id": "p_2",
                    "outside_node": "port_2",
                    "initial_position_m": pos2,
                    "c0_mM": c_vals[4],
                },
            ],
        )
        proto_c = raw["model"]["cells"][0]
        raw["model"]["membranes"][0]["permeability_m_per_s"]["S"] = 1e-8
        for i in (1, 2):
            c_i = copy.deepcopy(proto_c)
            c_i["id"] = f"cell_{i}"
            raw["model"]["cells"].append(c_i)
            raw["model"]["membranes"][i]["inside"] = f"cell_{i}"
            raw["model"]["membranes"][i]["permeability_m_per_s"]["S"] = 1e-8
        gauges = ["port_0", "port_1", "port_2"]
        if with_motor:
            c_mot = copy.deepcopy(proto_c)
            c_mot["id"] = "cell_motor"
            raw["model"]["cells"].append(c_mot)
            o_bath = copy.deepcopy(raw["model"]["extracellular"][0])
            o_bath["id"] = "o_bath"
            o_bath["reservoir"] = False
            o_bath["volume_pL"] = 100.0
            o_bath["initial_amount_fmol"] = {
                "Na": 145.0 * 100.0,
                "K": 5.0 * 100.0,
                "Cl": 150.0 * 100.0,
                "S": 55000.0 * 100.0,
            }
            o_bath["fixed_charge_equivalent_fmol"] = 0.0
            raw["model"]["extracellular"].append(o_bath)
            m_bath = copy.deepcopy(raw["model"]["membranes"][0])
            m_bath["id"] = "mem_bath"
            m_bath["inside"] = "cell_motor"
            m_bath["outside"] = "o_bath"
            m_bath["permeability_m_per_s"] = dict.fromkeys(m_bath["permeability_m_per_s"], 0.0)
            raw["model"]["membranes"].append(m_bath)
            raw["experiment"]["membrane_controls"].append(
                {"membrane_id": "mem_bath", "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
            raw["model"]["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
            raw["model"][transporter.MODEL_KEY] = {
                "populations": [
                    {
                        "id": "rot_pop_0",
                        "host": "mem_bath",
                        "law": ion_rotary_serial.DECLARED_ID,
                        "orientation": {"N": "a"},
                        "capacity_fmol_s": 1e-6,
                        "roles": {"ion": "Na"},
                        "parameters": {
                            "steps_per_turn": 10,
                            "intermediate_energy_kT": 1.5,
                            "inhibition_k_mM": 1e-3,
                        },
                        "held_rows": [],
                        "one_way": True,
                    }
                ],
                "rotors": [
                    {
                        "id": "rotor_0",
                        "host": "mem_bath",
                        "count": 10,
                        "drag": {"value": 0.05, "per": "rad_per_s"},
                        "turned_by": "rot_pop_0",
                        "external_source": "load_0",
                    }
                ],
            }
            raw["experiment"]["transporter_controls"] = [
                {"transporter_id": "rot_pop_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ]
            raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
                {"rotor_id": "rotor_0", "torque": [{"time": 0.0, "torque_pN_nm": -0.05}]}
            ]
            gauges.append("o_bath")
        if not perm_during_overlap:
            sched = [
                {"time": 0.0, "availability": 1.0},
                {"time": 1 * dt, "availability": 0.0},
                {"time": 2 * dt, "availability": 1.0},
                {"time": 3 * dt, "availability": 0.0},
                {"time": 5 * dt, "availability": 1.0},
                {"time": 6 * dt, "availability": 0.0},
                {"time": 7 * dt, "availability": 1.0},
            ]
            for mc in raw["experiment"]["membrane_controls"][:2]:
                mc["schedule"] = sched
        raw["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": gauges,
        }
        n_nodes = len(gauges)
        raw["execution"]["capacity"] = n_nodes
        raw["execution"]["extracellular_capacity"] = n_nodes
        raw["execution"]["membrane_capacity"] = n_nodes
        raw["execution"]["jit"] = False
        op = raw["model"]["operators"][0]
        op["overlap_mode"] = "volume_partitioned"
        op["grid"]["storage_mode"] = "increment"
        op["species"][0]["baseline_concentration_mM"] = 55000.0
        return raw

    def _rollout_neutral(
        spec, st_start, p_loc, k_start, k_end, *, overlap_flux=False, split_k=None
    ):
        m_loc = get_model(spec.model)
        op_loc = m_loc.operators[0]
        times_all = [k * dt for k in range(n_steps + 1)]
        ctrls_all = control_values(spec, times_all)
        sp_idx = list(spec.model.species_ids).index("S")
        slots = np.asarray(p_loc.field_port_outside_slots, dtype=np.int64)
        st = st_start
        rows = [st]
        for k in range(k_start, k_end):
            ctrl = m_loc.CONTROL_TYPE(*(v[k] for v in ctrls_all))
            sub_dts = (0.25 * dt, 0.25 * dt, 0.5 * dt) if (split_k == k) else (dt,)
            for sub_i, h_sub in enumerate(sub_dts):
                st, ok = op_loc.event(st, ctrl, p_loc, xp=np)
                assert bool(ok)
                st, ok = op_loc.half_step(st, 0.5 * h_sub, ctrl, p_loc, xp=np)
                assert bool(ok)
                sig = np.asarray(st.field_stage_volume_scale)
                di = np.array(st.amount_increment, copy=True)
                do = np.array(st.extracellular_amount_increment, copy=True)
                hm = np.array(st.membrane_transferred, copy=True)
                for pi, sl in enumerate(slots):
                    if overlap_flux or sig[pi] == 1.0:
                        # Exercise mid-tick sign reversal on sub-step 1 when split_k == k:
                        sign_s = -1.0 if (split_k == k and sub_i == 1) else 1.0
                        dw = sign_s * (-1.23456789e-6) * (pi + 1) * (h_sub / dt)
                        di[sp_idx, pi] += dw
                        do[sp_idx, sl] -= dw
                        hm[sp_idx, pi] -= dw
                st = st._replace(
                    amount_increment=di, extracellular_amount_increment=do, membrane_transferred=hm
                )
                st, ok = op_loc.half_step(st, 0.5 * h_sub, ctrl, p_loc, xp=np)
                assert bool(ok) and bool(op_loc.domain_valid(st, p_loc, True, xp=np))
                if split_k == k and sub_i + 1 < len(sub_dts):
                    assert float(st.field_substep_elapsed_s[0]) > 0.0
                    bal_sub = m_loc.balances(st, p_loc)
                    assert float(np.max(np.abs(bal_sub["field_debit_sync"]))) < WATER_TOL
                    assert float(np.max(np.abs(bal_sub["outside"][sp_idx]))) < WATER_TOL
                    assert abs(float(bal_sub["total"][sp_idx])) < WATER_TOL
            rows.append(st)
        return rows

    def _as_np(tree):
        return jax.tree.map(np.asarray, tree)

    # (A) Neutral 3-port 55,000 mM Water: moving p_0, stationary collided p_1, disjoint p_2
    # Also splits tick k=2 (separation) into 3 sub-steps (Change 1+2 combined check).
    spec_n = parse_spec(_neutral_3port_water_raw(perm_during_overlap=False))
    m_n = get_model(spec_n.model)
    assert m_n.compensated_outside is True
    st0_n, p_n = _as_np(m_n.initial_values(spec_n))
    sp_w = list(spec_n.model.species_ids).index("S")
    all_rows_n = _rollout_neutral(spec_n, st0_n, p_n, 0, n_steps, split_k=2)
    hist_n = m_n.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in all_rows_n], axis=0) for i in range(len(st0_n)))
    )
    m_n.check_values(hist_n, spec_n)

    p_n_dev = jax.tree.map(jax.numpy.asarray, p_n)
    dev_bal_n = jax.jit(lambda r: m_n.device_balances(r, p_n_dev))
    max_sync_n = 0.0
    max_tot_n = 0.0
    max_out_n = np.zeros(3, dtype=np.float64)
    max_comp_n = np.zeros(3, dtype=np.float64)
    for row in all_rows_n:
        bh = m_n.balances(row, p_n)
        bd = dev_bal_n(row)
        assert OUTSIDE_PAIR_KEY not in bh and OUTSIDE_PAIR_KEY not in bd
        max_sync_n = max(
            max_sync_n,
            float(np.max(np.abs(bh["field_debit_sync"]))),
            float(np.max(np.abs(bd["field_debit_sync"]))),
        )
        out_h = np.abs(np.asarray(bh["outside"])[sp_w])
        out_d = np.abs(np.asarray(bd["outside"])[sp_w])
        max_out_n = np.maximum(max_out_n, np.maximum(out_h, out_d))
        max_tot_n = max(max_tot_n, abs(float(bh["total"][sp_w])), abs(float(bd["total"][sp_w])))
        max_comp_n = np.maximum(
            max_comp_n, np.abs(np.asarray(row.field_restage_delta_comp_fmol)[0])
        )

    assert max_sync_n < WATER_TOL, f"neutral field_debit_sync={max_sync_n}"
    assert float(max_out_n[0]) < WATER_TOL, f"moving p_0 outside={max_out_n[0]}"
    assert float(max_out_n[1]) < WATER_TOL, f"stationary collided p_1 outside={max_out_n[1]}"
    assert float(max_out_n[2]) < WATER_TOL, f"stationary disjoint p_2 outside={max_out_n[2]}"
    assert max_tot_n < WATER_TOL, f"neutral total={max_tot_n}"
    assert float(max_comp_n[0]) > 1e-13 and float(max_comp_n[1]) > 1e-13

    # (B) Mid-contact (k=4, 2nd contact) checkpoint persistence: disk + jit=False LiveMotorSession
    st_mid = all_rows_n[4]
    comp4 = np.asarray(st_mid.field_restage_delta_comp_fmol)[0]
    assert abs(float(comp4[0])) > 1e-13 and abs(float(comp4[1])) > 1e-13
    ckpt4 = Checkpoint(st_mid, p_n, 4 * dt, 4, event_index(spec_n, 4 * dt))
    snap_dir = write_snapshot(tmp_path / "water_mid_contact", spec_n, ckpt4)
    reloaded = load_snapshot(snap_dir).checkpoint
    assert (
        np.asarray(reloaded.state.field_restage_delta_comp_fmol).tobytes()
        == np.asarray(st_mid.field_restage_delta_comp_fmol).tobytes()
    )
    resumed_rows = _rollout_neutral(spec_n, reloaded.state, p_n, 4, n_steps)
    for a, b in zip(all_rows_n[-1], resumed_rows[-1], strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # LiveMotorSession mid-contact save_snapshot/load_snapshot 0-ULP persistence on comp low-part
    # (compiled multi-step LiveMotorSession advance + mid-step reversal is in Tier-3 part6):
    spec_live = parse_spec(_neutral_3port_water_raw(perm_during_overlap=False, with_motor=True))
    m_live = get_model(spec_live.model)
    st0_l, p_l = _as_np(m_live.initial_values(spec_live))
    rows_l = _rollout_neutral(spec_live, st0_l, p_l, 0, 4)
    st_l4 = rows_l[-1]
    assert abs(float(st_l4.field_restage_delta_comp_fmol[0, 0])) > 1e-13
    ckpt_l4 = Checkpoint(st_l4, p_l, 4 * dt, 4, event_index(spec_live, 4 * dt))
    pol_host = WindowPolicy(window_steps=4, row_checks="host")
    live_dir = tmp_path / "water_live_host_mid"
    with LiveMotorSession(
        spec_live,
        policy=pol_host,
        checkpoint=ckpt_l4,
        live_direction=False,
        live_resistance=False,
        live_drag=False,
        live_ports=False,
    ) as sess:
        sess.save_snapshot(live_dir)
    with LiveMotorSession.load_snapshot(live_dir, policy=pol_host) as sess_r:
        for a, b in zip(st_l4, sess_r.checkpoint.state, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        bal_live = m_live.balances(
            _as_np(sess_r.checkpoint.state), _as_np(sess_r.checkpoint.layout)
        )
        sp_wl = list(spec_live.model.species_ids).index("S")
        assert float(np.max(np.abs(bal_live["field_debit_sync"]))) < WATER_TOL
        assert float(np.max(np.abs(bal_live["outside"][sp_wl]))) < WATER_TOL
        assert abs(float(bal_live["total"][sp_wl])) < WATER_TOL

    # Planted fault 1: zeroing field_restage_delta_comp_fmol on the mid-contact checkpoint leaves
    # a permanent O(1e-13-1e-12 fmol) discrepancy on moving p_0 and stationary p_1 after separation.
    st_zero_comp = st_mid._replace(
        field_restage_delta_comp_fmol=np.zeros_like(st_mid.field_restage_delta_comp_fmol)
    )
    fault_rows = _rollout_neutral(spec_n, st_zero_comp, p_n, 4, n_steps)
    bal_fault = m_n.balances(fault_rows[-1], p_n)
    assert float(abs(bal_fault["field_debit_sync"][0, 0])) > 1e-13
    assert float(abs(bal_fault["field_debit_sync"][0, 1])) > 1e-13
    assert float(abs(bal_fault["outside"][sp_w, 0])) > 1e-13
    assert float(abs(bal_fault["outside"][sp_w, 1])) > 1e-13
    assert abs(float(bal_fault["total"][sp_w])) > 1e-13

    # Planted fault 2: NaN in field_restage_delta_comp_fmol fails domain_valid fail-closed.
    nan_comp = np.array(st_mid.field_restage_delta_comp_fmol, copy=True)
    nan_comp[0, 0] = np.nan
    st_nan = st_mid._replace(field_restage_delta_comp_fmol=nan_comp)
    assert not bool(m_n.operators[0].domain_valid(st_nan, p_n, True, xp=np))
    assert not bool(m_n.domain_valid(st_nan, p_n, True, xp=np))

    # (C) Nonzero Water flux DURING overlap: field_debit_sync < 4.75e-20 and check_values passes.
    spec_ov = parse_spec(_neutral_3port_water_raw(perm_during_overlap=True))
    st0_ov, p_ov = _as_np(m_n.initial_values(spec_ov))
    rows_ov = _rollout_neutral(spec_ov, st0_ov, p_ov, 0, n_steps, overlap_flux=True)
    hist_ov = m_n.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in rows_ov], axis=0) for i in range(len(st0_ov)))
    )
    m_n.check_values(hist_ov, spec_ov)
    max_sync_ov = max(
        float(np.max(np.abs(m_n.operators[0].own_ledgers(row, p_ov, xp=np)["field_debit_sync"])))
        for row in rows_ov
    )
    assert max_sync_ov < WATER_TOL, f"overlap-flux field_debit_sync={max_sync_ov}"

    # Standalone stationary disjoint_only 55,000 mM Water port: exact outside closure.
    raw_disj = _fr84_raw(
        c_cell=54999.0,
        c_grid_init={"form": "uniform", "concentration_mM": 55000.0},
        grid_shape=(4, 2, 1),
        spacing_m=(dx, dx, dx),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=2e-9,
        footprint="nearest",
        k_exch=1,
        dt=dt,
        end=6 * dt,
        init_pos=(1.5 * dx, 0.5 * dx, 0.5 * dx),
        permeability=1e-8,
    )
    raw_disj["execution"]["jit"] = False
    raw_disj["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    raw_disj["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 55000.0
    sp_disj = parse_spec(raw_disj)
    m_disj = get_model(sp_disj.model)
    op_disj = m_disj.operators[0]
    st_d, p_d = _as_np(m_disj.initial_values(sp_disj))
    ctrls_d = control_values(sp_disj, [k * dt for k in range(7)])
    sp_wd = list(sp_disj.model.species_ids).index("S")
    for k in range(6):
        ctrl = m_disj.CONTROL_TYPE(*(v[k] for v in ctrls_d))
        st_d, ok = op_disj.event(st_d, ctrl, p_d, xp=np)
        assert bool(ok)
        st_d, ok = op_disj.half_step(st_d, 0.5 * dt, ctrl, p_d, xp=np)
        assert bool(ok)
        di = np.array(st_d.amount_increment, copy=True)
        do = np.array(st_d.extracellular_amount_increment, copy=True)
        hm = np.array(st_d.membrane_transferred, copy=True)
        dw = -1.234567e-6
        di[sp_wd, 0] += dw
        do[sp_wd, 0] -= dw
        hm[sp_wd, 0] -= dw
        st_d = st_d._replace(
            amount_increment=di, extracellular_amount_increment=do, membrane_transferred=hm
        )
        st_d, ok = op_disj.half_step(st_d, 0.5 * dt, ctrl, p_d, xp=np)
        assert bool(ok) and bool(op_disj.domain_valid(st_d, p_d, True, xp=np))
        bal = m_disj.balances(st_d, p_d)
        assert float(np.max(np.abs(bal["field_debit_sync"]))) < WATER_TOL
        assert float(np.max(np.abs(bal["outside"][sp_wd]))) < WATER_TOL
        assert abs(float(bal["total"][sp_wd])) < WATER_TOL

    # (D) Buffered 3-port 55,000 mM Water + H/B/Cl repeated contact (host + device_balances)
    pos0_b = [0.5 * dx, 0.5 * dx, 0.5 * dx]
    pos1_b = [1.5 * dx, 0.5 * dx, 0.5 * dx]
    pos2_b = [4.5 * dx, 0.5 * dx, 0.5 * dx]
    raw_buf = _fr84_phase2b_raw(
        n_cells=3,
        overlap_mode="volume_partitioned",
        grid_shape=(6, 2, 1),
        spacing_m=(dx, dx, dx),
        footprint_law="nearest",
        k_exch=1,
        dt=dt,
        n_steps=n_steps,
        initial_positions=[pos0_b, pos1_b, pos2_b],
        trajectories={
            "p_0": [
                {"time": 0.0, "position_m": pos0_b},
                {"time": 1 * dt, "position_m": pos1_b},
                {"time": 2 * dt, "position_m": pos0_b},
                {"time": 3 * dt, "position_m": pos1_b},
                {"time": 4 * dt, "position_m": pos1_b},
                {"time": 5 * dt, "position_m": pos0_b},
                {"time": 6 * dt, "position_m": pos1_b},
                {"time": 7 * dt, "position_m": pos0_b},
                {"time": 8 * dt, "position_m": pos0_b},
            ]
        },
        leak_perm=1e-7,
    )
    raw_buf["model"]["species"].append({"id": "Water", "valence": 0, "standard_mu_RT": 0.0})
    for node in raw_buf["model"]["cells"]:
        node["initial_amount_fmol"]["Water"] = 54999.0 * node["volume_pL"]
    for node in raw_buf["model"]["extracellular"]:
        node["initial_amount_fmol"]["Water"] = 55000.0 * node["volume_pL"]
    for mem in raw_buf["model"]["membranes"]:
        mem["permeability_m_per_s"]["Water"] = 1e-8
    raw_buf["execution"]["material_balance_atol_fmol"]["Water"] = 1e-10
    op_b_raw = raw_buf["model"]["operators"][0]
    op_b_raw["grid"]["storage_mode"] = "increment"
    op_b_raw["species"].append(
        {
            "id": "Water",
            "diffusivity_m2_per_s": 2e-9,
            "baseline_concentration_mM": 55000.0,
            "initial": {"form": "uniform", "concentration_mM": 55000.0},
            "catalogue": None,
            "evidence": None,
        }
    )
    spec_b = parse_spec(raw_buf)
    m_b = get_model(spec_b.model)
    op_b = m_b.operators[0]
    st_b, p_b = _as_np(m_b.initial_values(spec_b))
    ctrls_b = control_values(spec_b, [k * dt for k in range(n_steps + 1)])
    sp_wb = list(spec_b.model.species_ids).index("Water")
    sp_hb = list(spec_b.model.species_ids).index("H")
    g_wb = [s.identity.id for s in spec_b.model.operators[0].species].index("Water")
    slots_b = np.asarray(p_b.field_port_outside_slots, dtype=np.int64)
    rows_b = [st_b]
    for k in range(n_steps):
        ctrl = m_b.CONTROL_TYPE(*(v[k] for v in ctrls_b))
        st_b, ok = op_b.event(st_b, ctrl, p_b, xp=np)
        assert bool(ok)
        st_b, ok = op_b.half_step(st_b, 0.5 * dt, ctrl, p_b, xp=np)
        assert bool(ok)
        sig = np.asarray(st_b.field_stage_volume_scale)
        di = np.array(st_b.amount_increment, copy=True)
        do = np.array(st_b.extracellular_amount_increment, copy=True)
        hm = np.array(st_b.membrane_transferred, copy=True)
        for pi, sl in enumerate(slots_b):
            if sig[pi] == 1.0:
                dw = -1.23456789e-6 * (pi + 1)
                dh = -1.11111e-7 * (pi + 1)
                di[sp_wb, pi] += dw
                do[sp_wb, sl] -= dw
                hm[sp_wb, pi] -= dw
                di[sp_hb, pi] += dh
                do[sp_hb, sl] -= dh
                hm[sp_hb, pi] -= dh
        st_b = st_b._replace(
            amount_increment=di, extracellular_amount_increment=do, membrane_transferred=hm
        )
        st_b, ok = op_b.half_step(st_b, 0.5 * dt, ctrl, p_b, xp=np)
        assert bool(ok) and bool(op_b.domain_valid(st_b, p_b, True, xp=np))
        rows_b.append(st_b)

    max_sync_b, max_tot_b = 0.0, 0.0
    max_out_b = np.zeros(3, dtype=np.float64)
    max_comp_b = np.zeros(3, dtype=np.float64)
    for row in rows_b:
        bh = m_b.balances(row, p_b)
        max_sync_b = max(max_sync_b, float(np.max(np.abs(bh["field_debit_sync"][g_wb]))))
        max_out_b = np.maximum(max_out_b, np.abs(np.asarray(bh["outside"])[sp_wb]))
        max_tot_b = max(max_tot_b, abs(float(bh["total"][sp_wb])))
        max_comp_b = np.maximum(
            max_comp_b, np.abs(np.asarray(row.field_restage_delta_comp_fmol)[g_wb])
        )
    row_zf = rows_b[4]._replace(
        field_restage_delta_comp_fmol=np.zeros_like(rows_b[4].field_restage_delta_comp_fmol)
    )
    max_fault_b = float(np.max(np.abs(m_b.balances(row_zf, p_b)["outside"][sp_wb])))

    assert max_sync_b < WATER_TOL
    assert all(float(max_out_b[i]) < WATER_TOL for i in range(3))
    assert max_tot_b < WATER_TOL
    assert float(max_comp_b[0]) > 1e-13 and float(max_comp_b[1]) > 1e-13
    assert max_fault_b > 1e-13

    # Buffered counter-ion low-part domain_valid refusal & summary folding check
    nan_bg = np.array(st_b.field_counter_ion_restage_delta_comp_fmol, copy=True)
    nan_bg[0] = np.nan
    st_b_nan = st_b._replace(field_counter_ion_restage_delta_comp_fmol=nan_bg)
    assert not bool(op_b.domain_valid(st_b_nan, p_b, True, xp=np))
    assert not bool(m_b.domain_valid(st_b_nan, p_b, True, xp=np))
    st_b_sum = st_b._replace(
        field_counter_ion_restage_delta_fmol=np.array([1.0, 2.0, 3.0]),
        field_counter_ion_restage_delta_comp_fmol=np.array([0.25, -0.5, 0.125]),
    )
    hist_b_sum = m_b.STATE_TYPE(*(np.asarray(v)[None] for v in st_b_sum))
    sum_b = op_b.summary(spec_b, spec_b.model.operators[0], None, hist_b_sum)
    assert sum_b["continuum_field_counter_ion_restage_delta_fmol"] == {
        "p_0": 1.25,
        "p_1": 1.5,
        "p_2": 3.125,
    }

    # (E) D148 static-absence on non-CFE composite world + fail-closed outside-pair guard
    spec_noncfe = parse_spec(definition())
    m_noncfe = get_model(spec_noncfe.model)
    assert m_noncfe.compensated_outside is False
    st_nc, p_nc = _as_np(m_noncfe.initial_values(spec_noncfe))
    bal_nc = m_noncfe.balances(st_nc, p_nc)
    assert OUTSIDE_PAIR_KEY not in bal_nc
    inner_st_nc = m_noncfe.inner.inner_state(st_nc)
    inner_p_nc = m_noncfe.inner.inner_layout(p_nc)
    j_default = str(
        jax.make_jaxpr(
            lambda s: surface_pump_v3.device_balances(
                s, inner_p_nc, structure=m_noncfe.inner.structure, keep_total_pair=True
            )
        )(inner_st_nc)
    )
    j_explicit_false = str(
        jax.make_jaxpr(
            lambda s: surface_pump_v3.device_balances(
                s,
                inner_p_nc,
                structure=m_noncfe.inner.structure,
                keep_total_pair=True,
                keep_outside_pair=False,
            )
        )(inner_st_nc)
    )
    assert j_default == j_explicit_false
    jaxpr_noncfe = str(jax.make_jaxpr(lambda s: m_noncfe.device_balances(s, p_nc))(st_nc))
    assert "_outside_pair" not in jaxpr_noncfe

    # Fail-closed guard: mutating result['outside'] without updating result['_outside_pair'] raises
    class _BrokenOutsideOp:
        LAW_ID = "test.broken_outside@1"

        def adjust_inner(self, row, p, *, xp):
            return row

        def ledger_terms(self, result, row, p, *, xp):
            result["outside"] = result["outside"] + 0.0
            return result, {}

    orig_ops = m_n.operators
    try:
        m_n.operators = (*orig_ops, _BrokenOutsideOp())
        guard_msg = r"updated result\['outside'\] without updating result\['_outside_pair'\]"
        with pytest.raises(RuntimeError, match=guard_msg):
            m_n.balances(all_rows_n[-1], p_n)
        with pytest.raises(RuntimeError, match=guard_msg):
            m_n._host_ledgers_split(all_rows_n[-1], p_n)
    finally:
        m_n.operators = orig_ops


def test_continuum_field_exchange_substep_splits_all_variants():
    """Change 1 (exact motor timing with fixed field clock): verify split field steps across
    all non-dormant continuum_field_exchange@1 variants (total/increment x disjoint/overlapping/
    buffered + phase2c finite_reservoir/axis_totals/full_faces, K_exch=1 and K_exch=2):
    - pending signed transfers carry through mid-step sign reversals with zero ledger residuals;
    - exchange, ADI diffusion, and port moves fire strictly on original field dates k*dt;
    - overshoot refused on host & JAX JIT; own_valid rejects out-of-range elapsed;
    - bind_check_steps accepts (0, (1+STEP_RTOL)*dt] and refuses <=0 / >dt;
    - host == JAX JIT bitwise identity on _field_tick_span_s and unsplit field steps (D148)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.execution.schedule import control_values
    from cells.operators import continuum_field_exchange as cfe

    dt = 195.3125e-6  # exact binary64 1/5120 s (195.3125 us)
    sub_tick0 = (48.828125e-6, 48.828125e-6, 97.65625e-6)  # 48.83 us split + reversal + remainder
    sub_tick1 = (dt / 3.0, dt - dt / 3.0)

    # 1. Exact tick-span helper host == JAX JIT parity on dyadic and large non-dyadic step counts.
    jit_tick_span = jax.jit(lambda k_arr, dt_val: cfe._field_tick_span_s(k_arr, dt_val, xp=jnp))
    for k_val, dt_val in ((0, dt), (1, dt), (17, dt), (10_000_000, 0.001), (10_000_001, 0.001)):
        k_np = np.asarray(k_val, dtype=np.int64)
        span_np = float(cfe._field_tick_span_s(k_np, dt_val, xp=np))
        span_j = float(np.asarray(jit_tick_span(jnp.asarray(k_val, dtype=jnp.int64), dt_val)))
        assert span_np == span_j
        # Exact Sterbenz sub-step sum matches span identically even at k = 10_000_000.
        t0 = float(np.float64(k_val) * dt_val)
        t1 = float(np.float64(k_val + 1) * dt_val)
        tm = t0 + 0.37 * (t1 - t0)
        assert (tm - t0) + (t1 - tm) == pytest.approx(span_np, rel=1e-15, abs=0.0)

    # 2. bind_check_steps accepts sub-steps in (0, (1 + STEP_RTOL)*dt] and refuses <=0, NaN, >dt.
    raw_chk = _fr84_raw(dt=dt, end=2 * dt, k_exch=2, diffusivity=1e-10)
    sp_chk = parse_spec(raw_chk)
    m_chk = get_model(sp_chk.model)
    op_chk = m_chk.operators[0]
    check_steps = op_chk.bind_check_steps(sp_chk, None, None, m_chk)
    check_steps(np.array([*sub_tick0, dt, dt * (1.0 + 0.5 * cfe.STEP_RTOL)]))
    for bad_steps in (
        np.array([0.0]),
        np.array([-1e-6]),
        np.array([float("nan")]),
        np.array([float("inf")]),
        np.array([dt * (1.0 + 2.0 * cfe.STEP_RTOL)]),
    ):
        with pytest.raises(ConfigError, match="step_size_mismatch"):
            check_steps(bad_steps)

    # Helper to build all non-dormant variants cleanly.
    def _build_variant(
        storage_mode: str,
        base_mode: str,
        k_exch: int,
        *,
        finite_res: bool = False,
        face_flux: str = cfe.FACE_FLUX_NONE,
    ):
        if base_mode == "buffered":
            raw = _fr84_phase2b_raw(
                buffered_outside=True,
                buffered_cell=False,
                n_cells=1,
                grid_shape=(4, 1, 1),
                spacing_m=(1e-5, 1e-5, 1e-5),
                d_h=1e-9,
                d_b=1e-9,
                leak_perm=0.0,
                k_exch=k_exch,
                dt=dt,
                n_steps=4,
                gradient_h=(2e-6, 0.0, 0.0),
                initial_positions=[[0.5e-5, 0.5e-5, 0.5e-5]],
                trajectories={
                    "p_0": [
                        {"time": 0.0, "position_m": [0.5e-5, 0.5e-5, 0.5e-5]},
                        {"time": float(k_exch) * dt, "position_m": [1.5e-5, 0.5e-5, 0.5e-5]},
                    ]
                },
            )
            cfe_op = next(o for o in raw["model"]["operators"] if o["law"] == cfe.LAW_ID)
        else:
            extra_ports = None
            if base_mode == "overlapping":
                extra_ports = [
                    {
                        "id": "p1",
                        "outside_node": "port_1",
                        "initial_position_m": [1.5e-6, 1.5e-6, 0.5e-6],
                        "waypoints": [
                            {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 0.5e-6]},
                            {"time": float(k_exch) * dt, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]},
                        ],
                    }
                ]
            raw = _fr84_raw(
                grid_shape=(4, 2, 1),
                spacing_m=(1e-6, 1e-6, 1e-6),
                c_grid_init={
                    "form": "linear_gradient",
                    "base_mM": 1.0,
                    "gradient_mM_per_m": [5e5, 0.0, 0.0],
                },
                footprint="trilinear",
                init_pos=(1.5e-6, 1.5e-6, 0.5e-6),
                waypoints=[
                    {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 0.5e-6]},
                    {"time": float(k_exch) * dt, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]},
                ],
                diffusivity=1e-10,
                permeability=0.0,
                dt=dt,
                end=4 * dt,
                k_exch=k_exch,
                bc_x="neumann",
                bc_y="neumann",
                bc_z="neumann",
                extra_ports=extra_ports,
            )
            cfe_op = next(o for o in raw["model"]["operators"] if o["law"] == cfe.LAW_ID)
            if base_mode == "overlapping":
                cfe_op["overlap_mode"] = cfe.OVERLAP_PARTITIONED
            if finite_res:
                cfe_op["grid"]["boundaries"]["x_low"] = {
                    "kind": "finite_reservoir",
                    "volume_pL": 10.0,
                    "initial_concentration_mM": {"S": 3.0},
                }
        cfe_op["grid"]["storage_mode"] = storage_mode
        if face_flux != cfe.FACE_FLUX_NONE:
            cfe_op["grid"]["face_flux_readout"] = face_flux
        spec = parse_spec(raw)
        model = get_model(spec.model)
        return spec, model

    def _slice_ctrl(ctrls, idx: int):
        return type(ctrls)(*(np.asarray(v)[idx] for v in ctrls))

    variants = [
        ("total", "disjoint", 1, False, cfe.FACE_FLUX_NONE),
        ("total", "disjoint", 2, False, cfe.FACE_FLUX_NONE),
        ("total", "overlapping", 1, False, cfe.FACE_FLUX_NONE),
        ("total", "overlapping", 2, False, cfe.FACE_FLUX_NONE),
        ("total", "buffered", 1, False, cfe.FACE_FLUX_NONE),
        ("total", "buffered", 2, False, cfe.FACE_FLUX_NONE),
        ("increment", "disjoint", 1, False, cfe.FACE_FLUX_NONE),
        ("increment", "disjoint", 2, False, cfe.FACE_FLUX_NONE),
        ("increment", "overlapping", 2, False, cfe.FACE_FLUX_NONE),
        ("increment", "buffered", 2, False, cfe.FACE_FLUX_NONE),
        ("total", "disjoint", 2, True, cfe.FACE_FLUX_AXIS_TOTALS),
        ("total", "overlapping", 2, True, cfe.FACE_FLUX_FULL_FACES),
        ("total", "buffered", 2, False, cfe.FACE_FLUX_AXIS_TOTALS),
    ]

    for storage_mode, base_mode, k_exch, finite_res, face_flux in variants:
        spec, model = _build_variant(
            storage_mode, base_mode, k_exch, finite_res=finite_res, face_flux=face_flux
        )
        op = model.operators[0]
        st, p = model.initial_values(spec)
        assert float(st.field_substep_elapsed_s[0]) == 0.0

        # Build exact split times covering K_exch ticks plus the start of the next exchange
        # interval.
        times = [0.0, sub_tick0[0], sub_tick0[0] + sub_tick0[1]]
        sub_dts = list(sub_tick0)
        if k_exch == 2:
            times.extend([dt, dt + sub_tick1[0]])
            sub_dts.extend(sub_tick1)
        times.append(float(k_exch) * dt)
        t_arr = np.asarray(times, dtype=np.float64)
        ctrls = control_values(spec, t_arr)

        grid_field = (
            "field_amount_increment_fmol" if storage_mode == "increment" else "field_amount_fmol"
        )
        grid0 = np.asarray(getattr(st, grid_field)).copy()
        diff0 = np.asarray(st.field_diff_dissipated_energy_pJ).copy()

        # Signed transfer profile per sub-step: +dq, -1.5*dq (sign reversal!), +0.7*dq (+ extra for
        # k_exch=2)
        scale_vec = [1.0, -1.5, 0.7] if k_exch == 1 else [1.0, -1.5, 0.7, -0.4, 0.6]
        s_rows = np.asarray(p.field_species_rows, dtype=np.int64)
        p_slots = np.asarray(p.field_port_outside_slots, dtype=np.int64)
        ref_sp = np.asarray(p.extracellular_amount_reference)[np.ix_(s_rows, p_slots)]
        # Small relative signed transfer keeps buffered/neutral amounts strictly positive & low LJ
        # V.
        dq_unit = 1e-6 * ref_sp
        cum_uptake = np.zeros_like(dq_unit)

        for idx, (dt_sub, sc) in enumerate(zip(sub_dts, scale_vec, strict=True)):
            c_i = _slice_ctrl(ctrls, idx)
            st_ev, ok_ev = op.event(st, c_i, p, xp=np)
            assert bool(ok_ev)
            if idx == 0:
                restage_after_ev0 = np.asarray(st_ev.field_restage_delta_fmol).copy()
                pos_after_ev0 = np.asarray(st_ev.field_anchored_voxels).copy()
            else:
                # Mid-step / mid-interval event MUST NOT move port or re-stage!
                assert np.array_equal(np.asarray(st_ev.field_restage_delta_fmol), restage_after_ev0)
                assert np.array_equal(np.asarray(st_ev.field_anchored_voxels), pos_after_ev0)

            h = 0.5 * dt_sub
            st_h1, ok_h1 = op.half_step(st_ev, h, c_i, p, xp=np)
            assert bool(ok_h1)
            assert int(st_h1.field_half_phase[0]) == 1

            # Inject signed transfer on extracellular staging slot: inc_ext -= sc*dq_unit => uptake
            # += sc*dq_unit.
            dq = sc * dq_unit
            inc_ext = np.asarray(st_h1.extracellular_amount_increment).copy()
            inc_ext[np.ix_(s_rows, p_slots)] -= dq
            st_mid = st_h1._replace(extracellular_amount_increment=inc_ext)
            cum_uptake = cum_uptake + dq

            st, ok_h2 = op.half_step(st_mid, h, c_i, p, xp=np)
            assert bool(ok_h2)
            assert int(st.field_half_phase[0]) == 0
            assert bool(op.domain_valid(st, p, True, xp=np))

            # Zero ledger residuals at EVERY split row.
            led = op.own_ledgers(st, p, xp=np)
            for k_led, val in led.items():
                tol_led = 1e-13 if "energy" in k_led else 1e-15
                assert float(np.max(np.abs(val))) <= tol_led, (
                    f"{storage_mode}/{base_mode}/K={k_exch} step {idx} {k_led}={val}"
                )

            is_final_exchange = idx == len(sub_dts) - 1
            if not is_final_exchange:
                # Grid & ADI diffusion untouched until original exchange date!
                assert np.array_equal(np.asarray(getattr(st, grid_field)), grid0)
                assert np.array_equal(np.asarray(st.field_diff_dissipated_energy_pJ), diff0)
                # Pending signed transfer carried cleanly across splits & sign reversals!
                np.testing.assert_allclose(
                    np.asarray(st.field_interval_uptake_fmol),
                    cum_uptake,
                    rtol=1e-10,
                    atol=1e-14 * float(np.max(ref_sp)),
                )
            else:
                # Original exchange date: elapsed reset to 0, step_count == K_exch, uptake
                # committed!
                assert int(st.field_step_count[0]) == k_exch
                assert float(st.field_substep_elapsed_s[0]) == 0.0
                assert float(np.max(np.abs(st.field_interval_uptake_fmol))) == 0.0
                np.testing.assert_allclose(
                    np.asarray(st.field_last_interval_uptake_fmol),
                    cum_uptake,
                    rtol=1e-10,
                    atol=1e-14 * float(np.max(ref_sp)),
                )
                assert float(st.field_diff_dissipated_energy_pJ[0]) > 0.0
                assert not np.array_equal(np.asarray(getattr(st, grid_field)), grid0)

            # Check overshoot refusal from mid-step state (first sub-step leaves elapsed = 48.828125
            # us).
            if idx == 0:
                h_over = 0.5 * (
                    dt - float(st.field_substep_elapsed_s[0]) + 10.0 * cfe.SUBSTEP_END_RTOL * dt
                )
                st_ov1, ok_ov1 = op.half_step(st, h_over, c_i, p, xp=np)
                assert not bool(ok_ov1)
                assert np.array_equal(
                    np.asarray(st_ov1.field_substep_elapsed_s),
                    np.asarray(st.field_substep_elapsed_s),
                )
                # Also verify phase-1 overshoot refusal in _second_half*.
                st_p1 = st._replace(field_half_phase=np.array([1], dtype=np.int64))
                _, ok_ov2 = op.half_step(st_p1, h_over, c_i, p, xp=np)
                assert not bool(ok_ov2)

        # Port move fires cleanly at exact exchange date t = K_exch * dt!
        c_end = _slice_ctrl(ctrls, len(sub_dts))
        st_moved, ok_moved = op.event(st, c_end, p, xp=np)
        assert bool(ok_moved)
        assert float(st_moved.field_interval_sample_time_s[0]) == pytest.approx(
            float(k_exch) * dt, rel=0.0, abs=1e-15
        )
        assert not np.array_equal(np.asarray(st_moved.field_restage_delta_fmol), restage_after_ev0)

    # 3. JAX JIT overshoot refusal + D148 bitwise host == JAX parity on unsplit step.
    spec_j, model_j = _build_variant("total", "disjoint", 2)
    op_j = model_j.operators[0]
    st_j0, p_j = model_j.initial_values(spec_j)
    ctrls_j = control_values(spec_j, np.array([0.0, dt], dtype=np.float64))
    c0_np = _slice_ctrl(ctrls_j, 0)
    c0_j = jax.tree.map(jnp.asarray, c0_np)
    st_j_dev = jax.tree.map(jnp.asarray, st_j0)
    p_j_dev = jax.tree.map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, p_j)

    @jax.jit
    def _jit_full_step(s_in, h_in, ctrl_in):
        s1, ok1 = op_j.event(s_in, ctrl_in, p_j_dev, xp=jnp)
        s2, ok2 = op_j.half_step(s1, h_in, ctrl_in, p_j_dev, xp=jnp)
        s3, ok3 = op_j.half_step(s2, h_in, ctrl_in, p_j_dev, xp=jnp)
        return s3, ok1 & ok2 & ok3

    # Unsplit host vs JAX JIT bitwise identity (D148):
    s_np1, ok_np1 = op_j.event(st_j0, c0_np, p_j, xp=np)
    s_np2, ok_np2 = op_j.half_step(s_np1, 0.5 * dt, c0_np, p_j, xp=np)
    s_np3, ok_np3 = op_j.half_step(s_np2, 0.5 * dt, c0_np, p_j, xp=np)
    assert bool(ok_np1 and ok_np2 and ok_np3)
    s_jx3, ok_jx3 = _jit_full_step(st_j_dev, jnp.asarray(0.5 * dt, dtype=jnp.float64), c0_j)
    assert bool(ok_jx3)
    assert float(s_np3.field_substep_elapsed_s[0]) == 0.0
    for f_np, f_jx in zip(s_np3, s_jx3, strict=True):
        assert np.array_equal(np.asarray(f_np), np.asarray(f_jx))

    # Overshoot refused identically on JAX JIT!
    st_mid_j = jax.tree.map(
        jnp.asarray,
        st_j0._replace(field_substep_elapsed_s=np.array([sub_tick0[0]], dtype=np.float64)),
    )
    h_over_j = jnp.asarray(
        0.5 * (dt - sub_tick0[0] + 10.0 * cfe.SUBSTEP_END_RTOL * dt), dtype=jnp.float64
    )
    s_ov_j, ok_ov_j = _jit_full_step(st_mid_j, h_over_j, c0_j)
    assert not bool(ok_ov_j)
    assert np.array_equal(
        np.asarray(s_ov_j.field_substep_elapsed_s), np.array([sub_tick0[0]], dtype=np.float64)
    )

    # 4. own_valid* rejects negative, >= tick_span, NaN, and inf field_substep_elapsed_s.
    for storage_mode in ("total", "increment"):
        sp_v, m_v = _build_variant(storage_mode, "disjoint", 2)
        op_v = m_v.operators[0]
        st_v, p_v = m_v.initial_values(sp_v)
        assert bool(op_v.domain_valid(st_v, p_v, True, xp=np))
        for bad_el in (-1e-12, dt, dt * 1.1, float("nan"), float("inf")):
            st_bad = st_v._replace(field_substep_elapsed_s=np.array([bad_el], dtype=np.float64))
            assert not bool(op_v.domain_valid(st_bad, p_v, True, xp=np))
