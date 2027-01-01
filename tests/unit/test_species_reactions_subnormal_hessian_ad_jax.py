"""D582 #4b subnormal _mul Hessian, masked chemical-energy/divided-potential Hessian,
and extreme-scale FTZ-safe AD tests split from test_species_reactions_refusals.py."""

import math
from collections import namedtuple
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np

from cells.operators import species_reactions as sr


def test_subnormal_mul_masked_and_extreme_chemical_energy_hessian_ad():
    """Subnormal _mul Hessian, masked CE/DP 2nd-order Hessian, and 5e307 CE derivatives."""
    t_min = math.ldexp(1.0, -1022)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    r_si_dec = Decimal("6.02214076e23") * Decimal("1.380649e-23")
    rt_dec = Decimal("1e-3") * r_si_dec * Decimal("310")
    dp_rt = float(rt_dec)
    std_j = jnp.array([10.0], dtype=jnp.float64)

    mask_ce2 = jnp.array([[True, False]])

    def _masked_ce_dp_sq(x_m):
        n_m, dn_m = x_m[:, 0:1].T, x_m[:, 1:2].T
        v_m = jnp.array([2.0, 0.0])
        c_m, m_m, s_m = sr._chemical_energy_subnormal_safe(n_m, dn_m, v_m, 310.0, std_j, xp=jnp)
        dp_m = sr.divided_potential(
            n_m, dn_m, DpNet(v_m, dp_rt, std_j), xp=jnp, subnormal_safe=True
        )
        return jnp.sum(
            jnp.where(mask_ce2, c_m, 0.0) ** 2
            + jnp.where(mask_ce2, m_m, 0.0) ** 2
            + jnp.where(mask_ce2, s_m, 0.0) ** 2
            + jnp.where(mask_ce2, dp_m, 0.0) ** 2
        )

    def _ce_5e307(n_v, dn_v, vol_v, temp_v):
        return sr._chemical_energy_subnormal_safe(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            jnp.array([vol_v]),
            temp_v,
            std_j,
            xp=jnp,
        )[0][0, 0]

    hmul_sub, h_ce_mask, cev5_f, cev5_r, cet5_f, cet5_r, cet5_ff2 = jax.jit(
        lambda xm: (
            jax.hessian(lambda p_m: sr._mul_subnormal_safe(p_m[0], p_m[1], xp=jnp))(
                jnp.array([0.5 * t_min, 0.25 * t_min])
            ),
            jax.hessian(_masked_ce_dp_sq)(xm),
            jax.jacfwd(_ce_5e307, argnums=2)(
                jnp.float64(5e307), jnp.float64(5e307), jnp.float64(5e307), jnp.float64(310.0)
            ),
            jax.jacrev(_ce_5e307, argnums=2)(
                jnp.float64(5e307), jnp.float64(5e307), jnp.float64(5e307), jnp.float64(310.0)
            ),
            jax.jacfwd(_ce_5e307, argnums=3)(
                jnp.float64(1.0), jnp.float64(1e-300), jnp.float64(2.0), jnp.float64(5e307)
            ),
            jax.jacrev(_ce_5e307, argnums=3)(
                jnp.float64(1.0), jnp.float64(1e-300), jnp.float64(2.0), jnp.float64(5e307)
            ),
            jax.jacfwd(jax.jacfwd(lambda t: _ce_5e307(1.0, 1e-300, 2.0, t)))(jnp.float64(5e307)),
        )
    )(jnp.array([[1.5, 0.3], [0.0, math.nan]]))
    assert math.isclose(float(cev5_f), -dp_rt, rel_tol=1e-13)
    assert math.isclose(float(cev5_r), -dp_rt, rel_tol=1e-13)
    exp_cet5 = (
        1e-3
        * float(r_si_dec)
        * 1e-300
        * (math.log(0.5) - 1.0 + (1.0 + 1e-300) * math.log1p(1e-300) / 1e-300)
    )
    assert math.isclose(float(cet5_f), exp_cet5, rel_tol=1e-12)
    assert math.isclose(float(cet5_r), exp_cet5, rel_tol=1e-12)
    assert float(cet5_ff2) == 0.0
    assert np.allclose(np.asarray(hmul_sub), [[0.0, 1.0], [1.0, 0.0]], atol=1e-14, rtol=0.0)
    h_ce_mask = np.asarray(h_ce_mask)
    assert np.all(np.isfinite(h_ce_mask))
    assert np.all(h_ce_mask[1] == 0.0) and np.all(h_ce_mask[:, :, 1, :] == 0.0)
