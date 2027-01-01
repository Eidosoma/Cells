"""Tier-2 compiled CPU JAX value_and_grad regression for all six constitutive kinetic
modifiers (analytical BND^3 slope, cw_access == 0 at z = -1000, and c(BND) == 0.0).

Split out of tests/unit/test_species_reactions_halfstep.py (Test 24 grad_rates block).
"""

import numpy as np
import pytest

from cells.operators import species_reactions as sr
from tests.unit.test_species_reactions_halfstep import row
from tests.unit.test_species_reactions_halfstep_jax import _build_six_modifiers_world


def test_fr89_all_six_constitutive_modifiers_jax_value_and_grad():
    """Single compiled JAX value_and_grad covering analytical BND^3 slope on composed
    6-modifier reaction, zero-gated cw_access == 0 at z = -1000, and exact c(BND) == 0."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    spec, _model, _op, state, p, n_routes, *_ = _build_six_modifiers_world()
    st_j = type(state)(*(jnp.asarray(v) for v in state))
    p_j = type(p)(*(jnp.asarray(v) for v in p))
    m_j = jnp.ones(n_routes, dtype=jnp.float64)
    # Single compiled JAX value_and_grad covering:
    # (a) analytical slope wrt BND on composed 6-modifier reaction (BND^3),
    # (b) cw_access == 0.0 coexisting with collective_team_activity/rational_activity_factor at
    #     z = -1000 (finite grad wrt BOTH amounts and reaction_mod_float0, zero log(0) NaN), and
    # (c) power_binding at exact c(BND) == 0.0 (rate == 0.0 and finite grad wrt amounts).
    bnd_row = row(spec, "BND")
    f0_cw0 = np.array(p.reaction_mod_float0, dtype=np.float64, copy=True)
    f0_cw0[p.reaction_mod_kind == 5] = 0.0
    f1_cw0 = np.array(p.reaction_mod_float1, dtype=np.float64, copy=True)
    f1_cw0[p.reaction_mod_kind == 5] = 0.0

    @jax.jit
    def grad_rates(amt_ref, f0_vec, f1_vec, ext_vec):
        def fn(ar, f0v):
            pj = p_j._replace(
                amount_reference=ar,
                reaction_mod_float0=f0v,
                reaction_mod_float1=f1_vec,
            )
            net_j = sr._extended_network(pj, m_j, xp=jnp)
            amt_j = sr.node_amounts(st_j, pj, xp=jnp)
            r_j, _, ok_j = sr._extended_route_rates(
                amt_j, net_j, pj, xp=jnp, external_signals=ext_vec, return_mod_valid=True
            )
            return jnp.sum(r_j.rate), (r_j.rate, ok_j)

        (_, (rates_out, ok_out)), (g_ar, g_f0) = jax.value_and_grad(
            fn, argnums=(0, 1), has_aux=True
        )(amt_ref, f0_vec)
        return rates_out, ok_out, g_ar, g_f0

    ext_def_j = jnp.array([-155.0, 0.15], dtype=jnp.float64)
    ext_lo_j = jnp.array([-155.0, -1000.0], dtype=jnp.float64)
    r_g0, ok_g0, g_ar0, g_f0_0 = grad_rates(
        p_j.amount_reference, p_j.reaction_mod_float0, p_j.reaction_mod_float1, ext_def_j
    )
    assert bool(ok_g0)
    assert np.all(np.isfinite(np.asarray(g_ar0))) and np.all(np.isfinite(np.asarray(g_f0_0)))
    # Routes depending on BND: r_pb1 (idx 8, power 1), r_pb3 (idx 9, power 3), r_all6 (idx 14, 3).
    exp_d_bnd = (
        1.0 * float(r_g0[8]) + 3.0 * float(r_g0[9]) + 3.0 * float(r_g0[14])
    ) / 0.7
    assert float(g_ar0[bnd_row, 0]) == pytest.approx(exp_d_bnd, rel=1e-12)

    # (b) cw_access == 0.0 & release_fraction == 0.0 at z = -1000: zero NaN in forward & grad!
    r_cw0_j, ok_cw0_j, g_ar_cw0, g_f0_cw0 = grad_rates(
        p_j.amount_reference,
        jnp.asarray(f0_cw0),
        jnp.asarray(f1_cw0),
        ext_lo_j,
    )
    assert bool(ok_cw0_j)
    assert float(r_cw0_j[10]) == 0.0 and float(r_cw0_j[14]) == 0.0  # r_mg_acc & r_all6 zero-gated.
    assert np.all(np.isfinite(np.asarray(r_cw0_j)))
    assert np.all(np.isfinite(np.asarray(g_ar_cw0)))
    assert np.all(np.isfinite(np.asarray(g_f0_cw0)))

    # (c) exact c(BND) == 0.0 in JAX: power_binding zero-gated, finite grad wrt amounts.
    ar_bnd0 = p_j.amount_reference.at[bnd_row, 0].set(0.0)
    r_b0_j, ok_b0_j, g_ar_b0, g_f0_b0 = grad_rates(
        ar_bnd0, p_j.reaction_mod_float0, p_j.reaction_mod_float1, ext_def_j
    )
    assert bool(ok_b0_j)
    assert float(r_b0_j[8]) == 0.0 and float(r_b0_j[9]) == 0.0 and float(r_b0_j[14]) == 0.0
    assert np.all(np.isfinite(np.asarray(g_ar_b0))) and np.all(np.isfinite(np.asarray(g_f0_b0)))
