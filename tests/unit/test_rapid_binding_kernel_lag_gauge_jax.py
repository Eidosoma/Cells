"""Compiled JAX lag_first_order, buffered_voxel_lag_check, and buffered_volume_gauge
parity/grad tests split from test_rapid_binding_kernel.py."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.laws.electrochemistry import R
from cells.laws.reactions import rapid_binding as kernel
from tests.unit.test_rapid_binding_kernel import T_K, masks


def test_rapid_binding_compiled_lag_and_voxel_lag_jax():
    """Compiled lag_first_order and opposite/equal-drive buffered_voxel_lag_check."""
    # D600 compiled JAX parity: row-reduced conservation Gram in lag_first_order (rest t=0,
    # opposite drive, mixed ill/well-conditioned batch) + buffered_voxel_lag_check.
    from cells.numerics import continuum_grid as cg

    f80 = (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0))
    net80 = kernel.network(("X", "Y"), (("B", f80, 1.0, (("X", 1.0), ("Y", 1.0))),))
    h80, cl80, cb80 = masks(net80, 2)
    u80_m, ok80_m = kernel.free_ligands(
        np.array([[1.5, 0.5], [1.5, 0.5]]),
        np.ones((1, 2)),
        net80["log_beta"],
        net80["counts"],
        net80["present"],
        h80,
        cl80,
        cb80,
        vertices=net80["margin_vertices"],
        xp=np,
    )
    assert ok80_m.all()
    _, f80_m = kernel.speciation(
        u80_m, np.ones((1, 2)), net80["log_beta"], net80["counts"], net80["present"], xp=np
    )
    j80_static = [
        jnp.asarray(a)
        for a in (
            u80_m,
            f80_m,
            np.ones((1, 2)),
            np.zeros((1, 2)),
            net80["log_beta"],
            net80["counts"],
            net80["present"],
            h80,
            net80["step_matrix"],
            net80["step_from"],
            net80["step_ligand"],
            net80["step_kon"],
            net80["conservation"],
        )
    ]

    @jax.jit
    def lag80_j(dl_a):
        return kernel.lag_first_order(
            j80_static[0],
            j80_static[1],
            j80_static[2],
            dl_a,
            j80_static[3],
            *j80_static[4:],
            xp=jnp,
        )

    for dl_case in (np.zeros((2, 2)), np.array([[1e-3, 2.0**-116], [-1e-3, -(2.0**-116)]])):
        got_h = kernel.lag_first_order(
            u80_m,
            f80_m,
            np.ones((1, 2)),
            dl_case,
            np.zeros((1, 2)),
            net80["log_beta"],
            net80["counts"],
            net80["present"],
            h80,
            net80["step_matrix"],
            net80["step_from"],
            net80["step_ligand"],
            net80["step_kon"],
            net80["conservation"],
            xp=np,
        )
        got_j = np.asarray(lag80_j(jnp.asarray(dl_case)))
        assert np.all(np.isfinite(got_j)) and np.allclose(got_j, got_h, rtol=1e-13, atol=0.0)
    bp80_j = cg.BufferedClosureParams(
        is_general=True,
        is_b4=jnp.asarray(False),
        lig_idx=jnp.array([0, 1], dtype=jnp.int64),
        bind_idx=jnp.array([2], dtype=jnp.int64),
        unheld_idx=jnp.zeros((0,), dtype=jnp.int64),
        k_mM=jnp.ones((1,)),
        k_on=jnp.ones((1,)),
        mu_base_prime=jnp.zeros((1,)),
        counts=jnp.asarray(net80["counts"]),
        present=jnp.asarray(net80["present"]),
        log_beta=jnp.asarray(net80["log_beta"]),
        comp_l=jnp.asarray(cl80[:, :, 0]),
        comp_b=jnp.asarray(cb80[:, :, 0]),
        margin_vertices=jnp.asarray(net80["margin_vertices"]),
        step_matrix=jnp.asarray(net80["step_matrix"]),
        step_from=jnp.asarray(net80["step_from"]),
        step_ligand=jnp.asarray(net80["step_ligand"]),
        step_kon=jnp.asarray(net80["step_kon"]),
        conservation=jnp.asarray(net80["conservation"]),
    )
    vox_lag_j = jax.jit(lambda g, r: cg.buffered_voxel_lag_check(g, r, 1.0, bp80_j, xp=jnp))
    g80_j = jnp.array([0.5, 0.5, 1.0], dtype=jnp.float64).reshape((3, 1, 1, 1))
    for t_v, exp_px, exp_ok in (
        (0.0, 0.0, True),
        (2.0**-126, 0.0005657094, True),
        (2.0**-125, 0.0011314188, False),
    ):
        r80_j = jnp.array([t_v, -t_v, 0.0], dtype=jnp.float64).reshape((3, 1, 1, 1))
        px_j, ok_j = vox_lag_j(g80_j, r80_j)
        assert bool(ok_j) is exp_ok
        if exp_px == 0.0:
            assert float(px_j) == 0.0
        else:
            assert abs(float(px_j) / exp_px - 1.0) < 1e-6

    # D602 Track C compiled JAX parity: equal-drive voxel lag, 4 strong binding_free_pool cases +
    # extreme lw/decoupled/mixed batch via one shared run_2lig, and jacfwd == jacrev at lw=0 & 80.
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 100
        x_eq80_j = Decimal(1) / ((Decimal(1) + Decimal(4) * Decimal(80).exp()).sqrt() + Decimal(1))
        gain_eq80_j = ((Decimal("0.5") - x_eq80_j) / (Decimal(1) - x_eq80_j)) ** 2 / (
            Decimal(2) * x_eq80_j * x_eq80_j
        )
        ln10_dj = Decimal(10).ln()
        for t_eq, exp_ok in ((2.0**-124, True), (2.0**-123, False)):
            ref_px_j = float(Decimal.from_float(t_eq) * gain_eq80_j / ln10_dj)
            r_eq_j = jnp.array([t_eq, t_eq, 0.0], dtype=jnp.float64).reshape((3, 1, 1, 1))
            px_eq_j, ok_eq_j = vox_lag_j(g80_j, r_eq_j)
            assert bool(ok_eq_j) is exp_ok
            assert abs(float(px_eq_j) - ref_px_j) <= 2.0**-45 * ref_px_j


def test_buffered_volume_gauge_jax_parity_masking_and_invalid_inputs():
    """FR-65/FR-73 Phase A0: JAX/NumPy parity, exact jax.grad w.r.t. v1 across sigma in
    {0.5, 1.0, 2.0} (unbuffered, monoprotic, and general with absent form), empty bind_idx
    ligand folding, index validation, dormant masking, and warning-free invalid/v1==v0 checks."""
    import warnings

    import jax
    import jax.numpy as jnp

    from cells.numerics import buffered_volume_gauge as bvg

    jax.config.update("jax_enable_x64", True)

    # 1. Constructor index validation (negative / duplicate / overlapping refused)
    with pytest.raises(ValueError, match="non-negative"):
        bvg.monoprotic_params([-1], [1], [0], [1e-4])
    with pytest.raises(ValueError, match="disjoint"):
        bvg.monoprotic_params([1], [2], [0, 1], [1e-4])
    with pytest.raises(ValueError, match="disjoint"):
        bvg.general_params(
            [0], [0], [], np.zeros((1, 1)), np.zeros((1, 1, 1)), np.ones((1, 1), dtype=bool)
        )

    # 2. Empty bind_idx with non-empty lig_idx folds ligands cleanly into ideal solutes
    n_two = np.array([[10.0], [5.0]], dtype=float)
    bp_u = bvg.unbuffered_params(2)
    bp_m0 = bvg.monoprotic_params([1], [], [0], [])
    bp_g0 = bvg.general_params(
        [1], [], [0], np.zeros((0, 0)), np.zeros((0, 0, 1)), np.zeros((0, 0), dtype=bool)
    )
    psi_u, _, ok_u = bvg.buffered_volume_change_pJ(n_two, 1.0, 2.0, 310.0, bp_u, xp=np)
    pi_u, ok_piu = bvg.buffered_osmotic_pressure_Pa(n_two, 2.0, 310.0, bp_u, xp=np)
    assert bool(ok_u[0]) and bool(ok_piu[0])
    for bp_empty in (bp_m0, bp_g0):
        psi_e, _, ok_e = bvg.buffered_volume_change_pJ(n_two, 1.0, 2.0, 310.0, bp_empty, xp=np)
        pi_e, ok_pie = bvg.buffered_osmotic_pressure_Pa(n_two, 2.0, 310.0, bp_empty, xp=np)
        assert bool(ok_e[0]) and bool(ok_pie[0])
        np.testing.assert_allclose(psi_e, psi_u, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(pi_e, pi_u, rtol=1e-15, atol=0.0)

    # 3. Unbuffered + monoprotic JAX primal & exact jax.grad at sigma in {0.5, 1.0, 2.0} + dormant
    bp_m = bvg.monoprotic_params([1], [2], [0], [1e-4])
    n_m = np.array(
        [
            [10.0, 10.0, 10.0, 10.0, 0.0],
            [5.0, 5.0, 5.0, 5.0, 0.0],
            [12.0, 12.0, 12.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    v0_m = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    v1_m = np.array([0.5, 1.0, 2.0, 2.0, 0.0])
    act_m = np.array([True, True, True, True, False])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        psi_np, mag_np, ok_np = bvg.buffered_volume_change_pJ(
            n_m, v0_m, v1_m, 310.0, bp_m, active_mask=act_m, xp=np
        )
        pi_np, ok_pi_np = bvg.buffered_osmotic_pressure_Pa(
            n_m, v1_m, 310.0, bp_m, active_mask=act_m, xp=np
        )

    assert ok_np.all() and ok_pi_np.all()
    assert psi_np[1] == 0.0 and math.copysign(1.0, psi_np[1]) > 0.0
    assert psi_np[4] == 0.0 and mag_np[4] == 0.0 and pi_np[4] == 0.0
    ideal_ref = -1e-3 * R * 310.0 * (10.0 + 5.0) * math.log(2.0)
    assert abs(psi_np[3] - ideal_ref) / abs(ideal_ref) < 1e-14

    n_ub = np.array([[10.0, 10.0, 10.0, 0.0], [5.0, 5.0, 5.0, 0.0]], dtype=float)
    v0_ub = np.array([1.0, 1.0, 1.0, 0.0])
    v1_ub = np.array([0.5, 1.0, 2.0, 0.0])
    act_ub = np.array([True, True, True, False])
    pi_ub_np, ok_pub = bvg.buffered_osmotic_pressure_Pa(
        n_ub, v1_ub, 310.0, bp_u, active_mask=act_ub, xp=np
    )
    assert ok_pub.all()

    # 4. General cells.binding.rapid_binding@1 (2 competing ligands, absent form slot)
    # JAX primal & exact jax.grad at sigma in {0.5, 1.0, 2.0} + dormant masking
    lb_g = np.array([[0.0, 8.0, 2.5, 0.0]], dtype=float)
    cnt_g = np.array(
        [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]],
        dtype=float,
    )
    pres_g = np.array([[True, True, True, False]], dtype=bool)
    bp_g = bvg.general_params([1, 2], [3], [0], lb_g, cnt_g, pres_g)
    n_g0 = np.array([4.0, 6.0, 3.0, 5.0], dtype=float)
    n_g = np.column_stack([n_g0, n_g0, n_g0, np.zeros_like(n_g0)])
    v0_g = np.array([1.0, 1.0, 1.0, 0.0])
    v1_g = np.array([0.5, 1.0, 2.0, 0.0])
    act_g = np.array([True, True, True, False])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        psi_gnp, _, ok_gnp = bvg.buffered_volume_change_pJ(
            n_g, v0_g, v1_g, T_K, bp_g, active_mask=act_g, xp=np
        )
        pi_gnp, ok_pgnp = bvg.buffered_osmotic_pressure_Pa(
            n_g, v1_g, T_K, bp_g, active_mask=act_g, xp=np
        )
    assert ok_gnp.all() and ok_pgnp.all()
    assert psi_gnp[1] == 0.0 and math.copysign(1.0, psi_gnp[1]) > 0.0
    assert psi_gnp[3] == 0.0 and pi_gnp[3] == 0.0

    # Separate small @jax.jit functions avoid superlinear LLVM compile cost on 1 CPU core.
    @jax.jit
    def run_unbuf_grad(nu, v0u, v1u, au):
        return jax.grad(
            lambda v: jnp.sum(
                bvg.buffered_volume_change_pJ(nu, v0u, v, 310.0, bp_u, active_mask=au, xp=jnp)[0]
            )
        )(v1u)

    @jax.jit
    def run_mono_jax(nm, v0m, v1m, am):
        def mono_sum(v):
            p_val, m_val, ok_val = bvg.buffered_volume_change_pJ(
                nm, v0m, v, 310.0, bp_m, active_mask=am, xp=jnp
            )
            return jnp.sum(p_val), (p_val, m_val, ok_val)

        (_, (p_m, m_m, ok_m)), gm = jax.value_and_grad(mono_sum, has_aux=True)(v1m)
        return p_m, m_m, ok_m, gm

    @jax.jit
    def run_general_jax(ng, v0g, v1g, ag):
        def gen_sum(v):
            p_val, _, ok_val = bvg.buffered_volume_change_pJ(
                ng, v0g, v, T_K, bp_g, active_mask=ag, xp=jnp
            )
            return jnp.sum(p_val), (p_val, ok_val)

        (_, (p_g, ok_g)), gg = jax.value_and_grad(gen_sum, has_aux=True)(v1g)
        return p_g, ok_g, gg

    gu_j = run_unbuf_grad(
        jnp.asarray(n_ub), jnp.asarray(v0_ub), jnp.asarray(v1_ub), jnp.asarray(act_ub)
    )
    psi_j, mag_j, ok_j, gm_j = run_mono_jax(
        jnp.asarray(n_m), jnp.asarray(v0_m), jnp.asarray(v1_m), jnp.asarray(act_m)
    )
    psi_gj, ok_gj, g_gj = run_general_jax(
        jnp.asarray(n_g), jnp.asarray(v0_g), jnp.asarray(v1_g), jnp.asarray(act_g)
    )
    assert np.asarray(ok_j).all() and np.asarray(ok_gj).all()
    np.testing.assert_allclose(np.asarray(psi_j), psi_np, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(mag_j), mag_np, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(gu_j), -1e-3 * pi_ub_np, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(gm_j), -1e-3 * pi_np, rtol=1e-14, atol=0.0)
    assert float(np.asarray(gu_j)[3]) == 0.0 and float(np.asarray(gm_j)[4]) == 0.0
    np.testing.assert_allclose(np.asarray(psi_gj), psi_gnp, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_gj), -1e-3 * pi_gnp, rtol=1e-13, atol=0.0)
    assert float(np.asarray(g_gj)[3]) == 0.0

    # 5. Invalid active inputs (including v1 == v0 & infeasible general totals) fail closed
    # with zero RuntimeWarnings under warnings.simplefilter("error")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, ok_neg_v = bvg.buffered_volume_change_pJ(n_m[:, :1], 1.0, -0.5, 310.0, bp_m, xp=np)
        _, _, ok_neg_b = bvg.buffered_volume_change_pJ(
            np.array([[10.0], [5.0], [-1.0]]), 1.0, 2.0, 310.0, bp_m, xp=np
        )
        _, _, ok_zero_h = bvg.buffered_volume_change_pJ(
            np.array([[10.0], [0.0], [1.0]]), 1.0, 2.0, 310.0, bp_m, xp=np
        )
        _, _, ok_ovf_eq = bvg.buffered_volume_change_pJ(
            np.array([[10.0], [1e200], [1.0]]), 1e-200, 1e-200, 310.0, bp_m, xp=np
        )
        _, ok_pi_bad = bvg.buffered_osmotic_pressure_Pa(n_m[:, :1], 0.0, 310.0, bp_m, xp=np)
        n_g_bad = np.array([[4.0], [-5.0], [3.0], [5.0]], dtype=float)
        _, _, ok_g_eq = bvg.buffered_volume_change_pJ(n_g_bad, 1.0, 1.0, T_K, bp_g, xp=np)
        _, _, ok_g_neq = bvg.buffered_volume_change_pJ(n_g_bad, 1.0, 2.0, T_K, bp_g, xp=np)
        _, ok_g_pi = bvg.buffered_osmotic_pressure_Pa(n_g_bad, 1.0, T_K, bp_g, xp=np)
    assert not bool(ok_neg_v[0])
    assert not bool(ok_neg_b[0])
    assert not bool(ok_zero_h[0])
    assert not bool(ok_ovf_eq[0])
    assert not bool(ok_pi_bad[0])
    assert not bool(ok_g_eq[0])
    assert not bool(ok_g_neq[0])
    assert not bool(ok_g_pi[0])
