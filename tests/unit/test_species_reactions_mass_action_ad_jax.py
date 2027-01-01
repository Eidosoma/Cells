"""D582 #4a/#4c and D595 Finding #5 mass_action 2nd-order AD and subnormal-safe
chemical-energy tests split from test_species_reactions_against_references.py."""

import math
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions.mass_action import reversible_flux, reversible_flux_entries
from cells.operators import species_reactions as sr


def test_mass_action_second_order_equilibrium_curvature_and_low_dn_ad():
    """Mass-action 2nd-order equilibrium/shift/curvature AD and low-dn chemical energy."""
    r_si_dec = Decimal("6.02214076e23") * Decimal("1.380649e-23")
    rt_dec = Decimal("1e-3") * r_si_dec * Decimal("310")
    dp_rt = float(rt_dec)

    # D582 #4a/#4c: mass_action 2nd-order AD of composed J^2 at equilibrium (dense & sparse),
    # k=20 common log-activity shifts, huge asymmetric gap (100, -100, 1), and masked Hessian.
    alpha2 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    beta2 = jnp.array([0.0, 1.0], dtype=jnp.float64)
    mask2 = jnp.array([True, False])

    def _ma_dense_scalar(x4):
        return reversible_flux(
            jnp.array([[x4[0]], [x4[1]]]),
            alpha2[:, None],
            beta2[:, None],
            jnp.array([x4[2]]),
            jnp.array([x4[3]]),
        )[0][0]

    def _ma_entries_scalar(x4):
        return reversible_flux_entries(x4[:2], alpha2, beta2, x4[2], x4[3])[0]

    def _ma_dense_sq_1d(x_s):
        return (
            reversible_flux(
                jnp.array([[x_s], [1.0]]),
                alpha2[:, None],
                beta2[:, None],
                jnp.array([0.0]),
                jnp.array([1.0]),
            )[0][0]
            ** 2
        )

    def _ma_entries_sq_1d(x_s):
        return (
            reversible_flux_entries(
                jnp.array([jnp.log(x_s), 0.0]), alpha2, beta2, jnp.float64(0.0), jnp.float64(1.0)
            )[0]
            ** 2
        )

    def _ma_shift_flux(t_s, eps_a, sc_v):
        return reversible_flux_entries(
            jnp.stack((eps_a + t_s, jnp.broadcast_to(t_s, eps_a.shape)), axis=-1),
            alpha2,
            beta2,
            jnp.zeros_like(eps_a),
            sc_v,
        )[0]

    def _ma_gap_scalar(x_g):
        return reversible_flux_entries(x_g[:2], alpha2, beta2, jnp.float64(0.0), x_g[2])[0]

    def _ma_masked_sq_loss(x_m):
        n_v, a_v = reversible_flux_entries(
            x_m[:, :2], alpha2, beta2, jnp.zeros_like(x_m[:, 0]), x_m[:, 2]
        )
        return jnp.sum(jnp.where(mask2, n_v, 0.0) ** 2 + jnp.where(mask2, a_v, 0.0))

    (
        hess_d_sq,
        hess_e_sq,
        sq1d_d_ff,
        sq1d_d_rr,
        sq1d_e_ff,
        sq1d_e_rr,
        mh_bad,
        sh_d1,
        sh_d2,
        gap_f,
        gap_r,
        gap_h,
    ) = jax.jit(
        lambda p_d, p_e, x_m, sh_e, sh_s, x_g: (
            jax.hessian(lambda q: _ma_dense_scalar(q) ** 2)(p_d),
            jax.hessian(lambda q: _ma_entries_scalar(q) ** 2)(p_e),
            jax.jacfwd(jax.jacfwd(_ma_dense_sq_1d))(jnp.float64(1.0)),
            jax.jacrev(jax.jacrev(_ma_dense_sq_1d))(jnp.float64(1.0)),
            jax.jacfwd(jax.jacfwd(_ma_entries_sq_1d))(jnp.float64(1.0)),
            jax.jacrev(jax.jacrev(_ma_entries_sq_1d))(jnp.float64(1.0)),
            jax.hessian(_ma_masked_sq_loss)(x_m),
            jax.jacfwd(_ma_shift_flux)(jnp.float64(0.0), sh_e, sh_s),
            jax.jacfwd(jax.jacfwd(_ma_shift_flux))(jnp.float64(0.0), sh_e, sh_s),
            jax.jacfwd(_ma_gap_scalar)(x_g),
            jax.jacrev(_ma_gap_scalar)(x_g),
            jax.hessian(_ma_gap_scalar)(x_g),
        )
    )(
        jnp.array([2.0, 1.0, math.log(2.0), 3.0]),
        jnp.array([math.log(2.0), 0.0, math.log(2.0), 3.0]),
        jnp.array([[math.log(2.0), math.log(2.0), 3.0], [1000.0, math.nan, math.inf]]),
        jnp.array([1e-20, 1e-20, -1e-20, -1e-20]),
        jnp.array([1e20, -1e20, 1e20, -1e20]),
        jnp.array([100.0, -100.0, 1.0]),
    )
    for sq_val in (sq1d_d_ff, sq1d_d_rr, sq1d_e_ff, sq1d_e_rr):
        assert math.isclose(float(sq_val), 2.0, abs_tol=1e-14, rel_tol=0.0)
    gd_eq = np.array([3.0, -6.0, -6.0, 0.0])
    ge_eq = np.array([6.0, -6.0, -6.0, 0.0])
    np.testing.assert_allclose(
        np.asarray(hess_d_sq), 2.0 * np.outer(gd_eq, gd_eq), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(hess_e_sq), 2.0 * np.outer(ge_eq, ge_eq), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(sh_d1), np.array([1.0, -1.0, -1.0, 1.0]), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        np.asarray(sh_d2), np.array([1.0, -1.0, -1.0, 1.0]), rtol=1e-14, atol=0
    )
    gap_f, gap_r, gap_h = np.asarray(gap_f), np.asarray(gap_r), np.asarray(gap_h)
    exp_neg100 = math.exp(-100.0)
    assert math.isclose(float(gap_f[1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_r[1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_h[1, 1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_h[1, 2]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    mh_bad = np.asarray(mh_bad)
    assert np.all(np.isfinite(mh_bad))
    assert np.all(mh_bad[1, :, :, :] == 0.0) and np.all(mh_bad[:, :, 1, :] == 0.0)
    np.testing.assert_allclose(
        mh_bad[0, :, 0, :],
        2.0 * np.outer([6.0, -6.0, 0.0], [6.0, -6.0, 0.0]),
        atol=1e-12,
        rtol=0.0,
    )
    # D595 Finding #5: exact separable curvature away from equilibrium & NaN-free overflow eq.
    ma_curv_rows = jnp.array(
        [
            [709.0, 0.0, 1.0],
            [0.0, 709.0, 1.0],
            [700.0, -50.0, 1.0],
            [2.0, 1.0, 3.0],
            [500.0, 0.0, 1e200],
            [800.0, 0.0, 1.0],
            [800.0, 0.0, 0.0],
            [500.0, 500.0, 1e200],
            [500.5, 500.0, 1e91],
        ],
        dtype=jnp.float64,
    )
    ma_dense_700 = jnp.array([math.exp(700.0), 1.0, -50.0, 1.0], dtype=jnp.float64)
    sh_eq_d1, sh_eq_d2 = jax.jit(
        lambda t0: (
            jax.jacfwd(lambda t: _ma_gap_scalar(jnp.array([500.0 + t, 500.0 + t, 1e200])))(t0),
            jax.jacfwd(
                jax.jacfwd(lambda t: _ma_gap_scalar(jnp.array([500.0 + t, 500.0 + t, 1e200])))
            )(t0),
        )
    )(jnp.float64(0.0))
    assert float(sh_eq_d1) == 0.0 and float(sh_eq_d2) == 0.0
    e709, e700, em50 = math.exp(709.0), math.exp(700.0), math.exp(-50.0)
    e500, e500p5 = math.exp(500.0), math.exp(500.5)
    e2, e1 = math.exp(2.0), math.exp(1.0)
    mc_expected = [
        [[e709, 0.0, e709], [0.0, -1.0, -1.0], [e709, -1.0, 0.0]],
        [[1.0, 0.0, 1.0], [0.0, -e709, -e709], [1.0, -e709, 0.0]],
        [[e700, 0.0, e700], [0.0, -em50, -em50], [e700, -em50, 0.0]],
        [[3.0 * e2, 0.0, e2], [0.0, -3.0 * e1, -e1], [e2, -e1, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, -1e200, -1.0], [e500, -1.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, -1.0, -1.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [e500, -e500, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, -1e91 * e500, -e500], [e500p5, -e500, 0.0]],
    ]
    for m_tag, mc_fn in (
        ("ff", jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(_ma_gap_scalar))))),
        ("fr", jax.jit(jax.vmap(jax.jacfwd(jax.jacrev(_ma_gap_scalar))))),
        ("rf", jax.jit(jax.vmap(jax.jacrev(jax.jacfwd(_ma_gap_scalar))))),
        ("rr", jax.jit(jax.vmap(jax.jacrev(jax.jacrev(_ma_gap_scalar))))),
    ):
        mc_np = np.asarray(mc_fn(ma_curv_rows))
        assert np.all(np.isfinite(mc_np)), m_tag
        for r_i, exp_mat in enumerate(mc_expected):
            for i_r in range(3):
                for j_c in range(3):
                    got_v, exp_v = float(mc_np[r_i, i_r, j_c]), float(exp_mat[i_r][j_c])
                    if exp_v == 0.0:
                        assert got_v == 0.0, (m_tag, r_i, i_r, j_c, got_v)
                    else:
                        assert math.isclose(got_v, exp_v, rel_tol=1e-13, abs_tol=0.0), (
                            m_tag,
                            r_i,
                            i_r,
                            j_c,
                            got_v,
                            exp_v,
                        )
    md700_exp = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -em50, -em50],
            [0.0, -em50, -em50, -em50],
            [1.0, -em50, -em50, 0.0],
        ]
    )
    for m_tag, md_fn in (
        ("ff", jax.jit(jax.jacfwd(jax.jacfwd(_ma_dense_scalar)))),
        ("fr", jax.jit(jax.jacfwd(jax.jacrev(_ma_dense_scalar)))),
        ("rf", jax.jit(jax.jacrev(jax.jacfwd(_ma_dense_scalar)))),
        ("rr", jax.jit(jax.jacrev(jax.jacrev(_ma_dense_scalar)))),
    ):
        md_np = np.asarray(md_fn(ma_dense_700))
        assert np.all(np.isfinite(md_np)), m_tag
        for i_r in range(4):
            for j_c in range(4):
                got_v, exp_v = float(md_np[i_r, j_c]), float(md700_exp[i_r, j_c])
                if exp_v == 0.0:
                    assert abs(got_v) <= 1e-13, (m_tag, i_r, j_c, got_v)
                else:
                    assert math.isclose(got_v, exp_v, rel_tol=1e-13, abs_tol=0.0), (
                        m_tag,
                        i_r,
                        j_c,
                        got_v,
                        exp_v,
                    )
        assert float(md_np[0, 1]) == 0.0 and float(md_np[1, 0]) == 0.0

    # D595 Finding #5 secondary: _chemical_energy_subnormal_safe low_dn_only d^2/d(dn)^2 == RT/n
    # across all 4 AD modes (chem on dn=1e-300, subnormal 2^-1050, T=5e307, plus mag on 1e-300),
    # kept as separate single-output 1D scalar JITs so XLA dead-code-eliminates unused branches.
    std_j1 = jnp.array([10.0], dtype=jnp.float64)

    def _ce_low_dn(dn_v, temp_v):
        return sr._chemical_energy_subnormal_safe(
            jnp.array([[1.0]]),
            jnp.array([[dn_v]]),
            jnp.array([2.0]),
            temp_v,
            std_j1,
            xp=jnp,
        )[0][0, 0]

    def _mag_low_dn(dn_v):
        return sr._chemical_energy_subnormal_safe(
            jnp.array([[1.0]]),
            jnp.array([[dn_v]]),
            jnp.array([2.0]),
            jnp.float64(310.0),
            std_j1,
            xp=jnp,
        )[1][0, 0]

    lo_dns = jnp.array([1e-300, math.ldexp(1.0, -1050), 1e-300], dtype=jnp.float64)
    lo_ts = jnp.array([310.0, 310.0, 5e307], dtype=jnp.float64)
    rt_5e307 = 1e-3 * float(r_si_dec) * 5e307
    lo_exp = (dp_rt, dp_rt, rt_5e307)
    for m_tag, ce_fn in (
        ("ff", jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(_ce_low_dn, 0), 0)))),
        ("fr", jax.jit(jax.vmap(jax.jacfwd(jax.grad(_ce_low_dn, 0), 0)))),
        ("rf", jax.jit(jax.vmap(jax.grad(jax.jacfwd(_ce_low_dn, 0), 0)))),
        ("rr", jax.jit(jax.vmap(jax.grad(jax.grad(_ce_low_dn, 0), 0)))),
    ):
        ce_np = np.asarray(ce_fn(lo_dns, lo_ts))
        assert np.all(np.isfinite(ce_np)), m_tag
        for r_i, exp_rt in enumerate(lo_exp):
            assert math.isclose(float(ce_np[r_i]), exp_rt, rel_tol=1e-12, abs_tol=0.0), (
                m_tag,
                r_i,
                float(ce_np[r_i]),
                exp_rt,
            )
    mag_lo_ff = float(jax.jit(jax.jacfwd(jax.jacfwd(_mag_low_dn)))(jnp.float64(1e-300)))
    assert math.isclose(mag_lo_ff, dp_rt, rel_tol=1e-12, abs_tol=0.0)
