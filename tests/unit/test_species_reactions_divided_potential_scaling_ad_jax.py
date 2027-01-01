"""R1 5-step scaling, 3rd-order divided_potential AD, and R2 masked subnormal volume
tests split from test_species_reactions_against_references.py."""

import math
from collections import namedtuple
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np

from cells.operators import species_reactions as sr


def test_divided_potential_5step_scaling_third_order_and_masked_subnormal_vol_ad():
    """R1 5-step scaling, extreme u*2^+-1000 slopes, 3rd-order d^3/(d(rt)^2 dn)==0,
    and R2 masked subnormal volume Hessian."""
    t_min = math.ldexp(1.0, -1022)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    r_si_dec = Decimal("6.02214076e23") * Decimal("1.380649e-23")
    rt_dec = Decimal("1e-3") * r_si_dec * Decimal("310")
    dp_rt = float(rt_dec)

    def _dp_scalar(n_v, dn_v, vol_v, rt_v, std_v):
        return sr.divided_potential(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            DpNet(jnp.array([vol_v]), rt_v, jnp.array([std_v])),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    # R1 5-step scaling + u*2^+-1000 + 3rd-order d^3/(d(rt)^2 dn)==0 + R2 masked subnormal vol:
    def _dp_masked_subvol(xm):
        out = sr.divided_potential(
            jnp.array([[xm[0], xm[1]]]),
            jnp.array([[xm[2], xm[3]]]),
            DpNet(jnp.array([xm[4], xm[5]]), xm[6], jnp.array([0.0])),
            xp=jnp,
            subnormal_safe=True,
        )
        return jnp.where(jnp.array([[True, False]]), out, 0.0).sum()

    b1_sc = jnp.array(
        [math.ldexp(1.0, -899), math.ldexp(1.0, -1000), math.ldexp(1.0, 1000)], dtype=jnp.float64
    )
    b1_rt = jnp.array([5e305, 5e305, math.ldexp(1.0, -1000)], dtype=jnp.float64)
    (
        s5_vals,
        b1_g1,
        b1_g2,
        dp5_ff2,
        dp5_rr2,
        d3_vals,
        mv_ff,
        mv_fr,
        mv_rf,
        mv_rr,
    ) = jax.jit(
        lambda sc_a, rt_a, d3_rts, xm: (
            jnp.array(
                [
                    sr._scale_mul_pow2_5step_jax(
                        jnp.float64(math.ldexp(1.0, -900)), jnp.float64(1.5), jnp.int64(1537)
                    ),
                    sr._scale_mul_pow2_5step_jax(
                        jnp.float64(math.ldexp(1.0, -1000)), jnp.float64(1.5), jnp.int64(2000)
                    ),
                    sr._scale_mul_pow2_5step_jax(
                        jnp.float64(math.ldexp(1.0, 1000)), jnp.float64(1.5), jnp.int64(-2000)
                    ),
                    sr._scale_mul_pow2_5step_jax(
                        jnp.float64(0.0), jnp.float64(1.5), jnp.int64(4096)
                    ),
                    sr._scale_mul_pow2_5step_jax(
                        jnp.float64(t_min), jnp.float64(1.0), jnp.int64(4096)
                    ),
                ]
            ),
            jax.vmap(
                lambda sc, rtv: jax.jacfwd(
                    lambda u: _dp_scalar(u * sc, sc, jnp.float64(1.0), rtv, 10.0)
                )(jnp.float64(1.0))
            )(sc_a, rt_a),
            jax.vmap(
                lambda sc, rtv: jax.jacfwd(
                    jax.jacfwd(lambda u: _dp_scalar(u * sc, sc, jnp.float64(1.0), rtv, 10.0))
                )(jnp.float64(1.0))
            )(sc_a, rt_a),
            jax.jacfwd(jax.jacfwd(lambda t: _dp_scalar(1.0, t * 5e307, 1.0, dp_rt, 10.0)))(
                jnp.float64(1.0)
            ),
            jax.jacrev(jax.jacrev(lambda t: _dp_scalar(1.0, t * 5e307, 1.0, dp_rt, 10.0)))(
                jnp.float64(1.0)
            ),
            jax.vmap(
                lambda rtv: jax.jacfwd(
                    jax.jacfwd(jax.jacfwd(lambda n, r: _dp_scalar(n, 0.5, 1.0, r, 10.0), 0), 1),
                    1,
                )(jnp.float64(1.0), rtv)
            )(d3_rts),
            jax.jacfwd(jax.jacfwd(_dp_masked_subvol))(xm),
            jax.jacfwd(jax.jacrev(_dp_masked_subvol))(xm),
            jax.jacrev(jax.jacfwd(_dp_masked_subvol))(xm),
            jax.jacrev(jax.jacrev(_dp_masked_subvol))(xm),
        )
    )(
        b1_sc,
        b1_rt,
        jnp.array([dp_rt, 0.0, 5e305, math.ldexp(1.0, -1050)], dtype=jnp.float64),
        jnp.array([1.5, 0.0, 0.3, math.nan, 2.0, math.ldexp(1.0, -1050), dp_rt]),
    )
    s5_arr = np.asarray(s5_vals)
    assert float(s5_arr[0]) == math.ldexp(1.5, 637)
    assert float(s5_arr[1]) == math.ldexp(1.5, 1000)
    assert float(s5_arr[2]) == math.ldexp(1.5, -1000)
    assert float(s5_arr[3]) == 0.0 and float(s5_arr[4]) == math.inf
    np.testing.assert_allclose(np.asarray(b1_g1), np.asarray(b1_rt) * math.log(2.0), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(b1_g2), -0.5 * np.asarray(b1_rt), rtol=1e-13)
    assert math.isclose(float(dp5_ff2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(dp5_rr2), -dp_rt, rel_tol=1e-12)
    assert np.all(np.asarray(d3_vals) == 0.0)
    for mh in (mv_ff, mv_fr, mv_rf, mv_rr):
        mh_np = np.asarray(mh)
        assert np.all(np.isfinite(mh_np))
        for bad_idx in (1, 3, 5):
            assert np.all(mh_np[bad_idx, :] == 0.0) and np.all(mh_np[:, bad_idx] == 0.0)
