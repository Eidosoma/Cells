"""D582 #4b 2nd-order JAX AD tests across @jax.custom_jvp subnormal helpers
split from test_species_reactions_refusals.py."""

import math
from collections import namedtuple
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np

from cells.operators import species_reactions as sr


def test_subnormal_custom_jvp_helpers_second_order_ad():
    """Batched 2nd-order forward and reverse AD across @jax.custom_jvp subnormal helpers
    and huge-tangent low-exponent _div_subnormal_safe checks."""
    t_min = math.ldexp(1.0, -1022)
    c_lo2 = math.ldexp(1.0, -980)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    r_si_dec = Decimal("6.02214076e23") * Decimal("1.380649e-23")
    rt_dec = Decimal("1e-3") * r_si_dec * Decimal("310")
    dp_rt = float(rt_dec)
    std_j2 = jnp.array([10.0, 10.0], dtype=jnp.float64)

    def _helpers_2nd(t_v):
        x_v = 2.0 * t_v
        y_v = -3.0 * t_v
        a_lo = t_v * c_lo2
        b_lo = (1.0 + t_v) * c_lo2
        (sc_x,) = sr._scale_f64_256_vals((x_v,), xp=jnp)
        unsc_b = sr._unscale_f64_pow2(sc_x, jnp.uint64(256), xp=jnp, _barrier_in=True)
        unsc_nb = sr._unscale_f64_pow2(sc_x, jnp.uint64(256), xp=jnp, _barrier_in=False)
        a_sub = sr._add_subnormal_zero_safe(0.5 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        b_sub = sr._add_subnormal_zero_safe(0.75 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        div_pair = sr._div_subnormal_safe(
            jnp.array([a_lo, a_sub]), jnp.array([b_lo, b_sub]), xp=jnp
        )
        log_pair = sr._log_pos_subnormal_safe(jnp.array([b_lo, b_sub]), xp=jnp)
        dp_pair = sr.divided_potential(
            jnp.array([[b_lo], [b_sub]]),
            jnp.array([[a_lo], [a_sub]]),
            DpNet(jnp.array([2.0]), dp_rt, std_j2),
            xp=jnp,
            subnormal_safe=True,
        )[:, 0]
        ce_pair = sr._chemical_energy_subnormal_safe(
            jnp.array([[t_v], [b_sub]]),
            jnp.array([[0.25 * t_v], [a_sub]]),
            jnp.array([2.0]),
            310.0,
            std_j2,
            xp=jnp,
        )
        return jnp.array(
            [
                sr._add_subnormal_zero_safe(x_v, 1.0, xp=jnp) ** 2,
                sc_x**2 * math.ldexp(1.0, -512),
                unsc_b**2,
                unsc_nb**2,
                sr._abs_subnormal_safe(y_v, xp=jnp) ** 2,
                sr._pos_part_subnormal_safe(x_v, xp=jnp) ** 2,
                sr._neg_part_subnormal_safe(y_v, xp=jnp) ** 2,
                sr._mul_subnormal_safe(x_v, y_v, xp=jnp) ** 2,
                div_pair[0],
                div_pair[0] ** 2,
                log_pair[0],
                dp_pair[0],
                ce_pair[0][0, 0] ** 2,
                ce_pair[1][0, 0] ** 2,
                div_pair[1],
                div_pair[1] ** 2,
                log_pair[1],
                ce_pair[0][1, 0] * math.ldexp(1.0, 1000),
                ce_pair[1][1, 0] * math.ldexp(1.0, 1000),
                dp_pair[1],
            ]
        )

    def _helpers_2nd_ref(t_v):
        b_r, a_r = 1.0 + t_v, t_v
        dp_r = (
            dp_rt
            * (jnp.log(b_r) + ((b_r + a_r) / a_r) * jnp.log((b_r + a_r) / b_r) - jnp.log(2.0) - 1.0)
            + 10.0
        )
        n_r, dn_r = t_v, 0.25 * t_v
        t1_r = dn_r * (jnp.log(n_r / 2.0) - 1.0)
        t2_r = (n_r + dn_r) * jnp.log1p(dn_r / n_r)
        a_s = (0.5 + (t_v - 1.0)) * math.ldexp(1.0, -22)
        b_s = (0.75 + (t_v - 1.0)) * math.ldexp(1.0, -22)
        ln_cs = jnp.log(0.75 + (t_v - 1.0)) - 1023.0 * math.log(2.0)
        t1_s = a_s * (ln_cs - 1.0)
        t2_s = (b_s + a_s) * jnp.log1p(a_s / b_s)
        return jnp.array(
            [
                dp_r,
                (dp_rt * (t1_r + t2_r)) ** 2,
                (dp_rt * (jnp.abs(t1_r) + jnp.abs(t2_r))) ** 2,
                dp_rt * (t1_s + t2_s),
                dp_rt * (jnp.abs(t1_s) + jnp.abs(t2_s)),
            ]
        )

    h2_ff, h2_ref, div_huge_j = jax.jit(
        lambda t1: (
            jax.jacfwd(jax.jacfwd(_helpers_2nd))(t1),
            jax.jacfwd(jax.jacfwd(_helpers_2nd_ref))(t1),
            jax.jvp(
                lambda x, y: sr._div_subnormal_safe(x, y, xp=jnp),
                (
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                ),
                (jnp.array([1e250, 1e250]), jnp.array([1e250, 1e250])),
            )[1],
        )
    )(jnp.float64(1.0))
    _h2_rr_fn = jax.jit(lambda t1, w: jax.grad(jax.grad(lambda t: jnp.dot(w, _helpers_2nd(t))))(t1))
    eyes_20 = jnp.eye(20, dtype=jnp.float64)
    h2_rr = np.array([float(_h2_rr_fn(jnp.float64(1.0), eyes_20[k])) for k in range(20)])
    assert np.all(np.asarray(div_huge_j) == 0.0)
    h2_ff, h2_ref = np.asarray(h2_ff), np.asarray(h2_ref)
    assert np.all(np.isfinite(h2_ff)) and np.all(np.isfinite(h2_rr))
    assert np.allclose(h2_ff, h2_rr, rtol=1e-12, atol=1e-12)
    h2_exp = np.array(
        [
            8.0,
            8.0,
            8.0,
            8.0,
            18.0,
            8.0,
            18.0,
            432.0,
            -0.25,
            -0.125,
            -0.25,
            h2_ref[0],
            h2_ref[1],
            h2_ref[2],
            -32.0 / 27.0,
            -32.0 / 27.0,
            -16.0 / 9.0,
            h2_ref[3],
            h2_ref[4],
        ]
    )
    assert np.allclose(h2_ff[:19], h2_exp, rtol=1e-12, atol=1e-12)
    assert math.isfinite(float(h2_ff[19])) and float(h2_ff[19]) < -5.0
