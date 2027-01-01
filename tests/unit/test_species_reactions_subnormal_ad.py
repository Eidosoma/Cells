"""Tier-2 compiled CPU JAX regressions for FR-89 D148 static-absence jaxpr parity and
D576 #2a exact JAX AD (jacfwd == jacrev) across bit-cast subnormal helpers, exact
_exact_prod_cmp_bounds on JAX, equilibrium AD at dn == 0, huge-ratio / deep-subnormal AD,
and masked invalid lanes.

Split out of tests/unit/test_species_reactions.py (Test 20 and Test 27 unit/equilibrium AD).
"""

import math
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.schedule import control_values
from cells.operators import OPERATORS, species_reactions
from cells.registry.models import get_model
from tests.unit.test_species_reactions import LAW, R_SI, _fr89_extended_world
from validation.tissue import species_reactions_fixtures as rfx


def test_fr89_d148_static_absence_keeps_legacy_operator_and_jaxpr():
    """Legacy cells.operator.local_species_reactions@1 worlds never trigger
    ExtendedLocalSpeciesReactions and keep exact legacy LAYOUT_FIELDS, STATE_AXES,
    READOUT_COLUMNS, and traced jaxpr; non-modifier ExtendedLocalSpeciesReactions worlds bind
    0-byte modifier arrays and trace zero modifier ops."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    spec = parse_spec(rfx.enzyme_network(c0=0.5))
    assert not species_reactions.uses_extended_passive_kinetics(spec.model)
    model = get_model(spec.model)
    op = model.operators[0]
    assert op is OPERATORS[LAW]
    assert type(op) is species_reactions.LocalSpeciesReactions
    assert ("extended_species_reactions", True) not in model.structure_key
    state, p = model.initial_values(spec)
    assert not hasattr(state, "reaction_route_heat_pJ")
    assert not hasattr(p, "reaction_entry_km_mM")
    mult_j = jnp.ones(len(spec.model.operators[0].routes), dtype=jnp.float64)
    st_j = type(state)(*(jnp.asarray(v) for v in state))
    p_j = type(p)(*(jnp.asarray(v) for v in p))
    jaxpr = jax.make_jaxpr(
        lambda s, m: op.half_step(s, 0.005, SimpleNamespace(reaction_multiplier=m), p_j, xp=jnp)
    )(st_j, mult_j)
    assert len(jaxpr.jaxpr.outvars) == len(state) + 1

    # Non-modifier ExtendedLocalSpeciesReactions world: 0-byte modifier arrays & 0-diff jaxpr
    # against a synthetic non-modifier layout without modifier fields.
    spec_ext = parse_spec(_fr89_extended_world())
    model_ext = get_model(spec_ext.model)
    op_ext = model_ext.operators[0]
    st_ext, p_ext = model_ext.initial_values(spec_ext)
    assert not species_reactions._has_constitutive_modifiers(p_ext)
    mod_fields = [
        f for f in species_reactions.EXTENDED_LAYOUT_FIELDS if f.startswith("reaction_mod_")
    ]
    assert mod_fields and sum(np.asarray(getattr(p_ext, f)).nbytes for f in mod_fields) == 0
    st_ej = type(st_ext)(*(jnp.asarray(v) for v in st_ext))
    p_ej = type(p_ext)(*(jnp.asarray(v) for v in p_ext))
    from collections import namedtuple

    kept_fields = [f for f in p_ext._fields if not f.startswith("reaction_mod_")]
    stripped_type = namedtuple("StrippedLayout", kept_fields)
    p_stripped = stripped_type(*(getattr(p_ej, f) for f in kept_fields))
    m_ej = jnp.ones(len(spec_ext.model.operators[0].routes), dtype=jnp.float64)
    jx_full = jax.make_jaxpr(
        lambda s, m: op_ext.half_step(
            s, 0.005, SimpleNamespace(reaction_multiplier=m), p_ej, xp=jnp
        )
    )(st_ej, m_ej)
    jx_stripped = jax.make_jaxpr(
        lambda s, m: op_ext.half_step(
            s, 0.005, SimpleNamespace(reaction_multiplier=m), p_stripped, xp=jnp
        )
    )(st_ej, m_ej)
    assert str(jx_full) == str(jx_stripped)
    assert not species_reactions._has_collective_teams(p_ext)
    jx_na = jax.make_jaxpr(lambda s: species_reactions.node_amounts(s, p_ej, xp=jnp))(st_ej)
    assert "bitcast_convert_type" not in str(jx_na)
    assert "custom_jvp_call" not in str(jx_na)
    ctrl_ext = jax.tree.map(lambda v: jnp.asarray(v[0]), control_values(spec_ext, np.array([0.0])))
    jx_split_ext = jax.make_jaxpr(
        lambda s, c: model_ext.split_step(s, 0.005, c, p_ej, xp=jnp)
    )(st_ej, ctrl_ext)
    jx_split_stripped = jax.make_jaxpr(
        lambda s, c: model_ext.split_step(s, 0.005, c, p_stripped, xp=jnp)
    )(st_ej, ctrl_ext)
    assert str(jx_split_ext) == str(jx_split_stripped)
    assert "_add_subnormal_zero_safe_jax" not in str(jx_split_ext)

def test_fr89_subnormal_unit_and_equilibrium_ad():
    """Exact JAX AD (jacfwd & jacrev) across all bit-cast subnormal helpers,
    _exact_prod_cmp_bounds on JAX, equilibrium AD at dn == 0 (B1), nonzero-dn huge-ratio and
    subnormal AD (B1-R2), overflow boundary (B1-R3), masked invalid lanes (B2), and
    warning-free NumPy subnormal n + dn <= 0 (B3-R2)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    t_min = 2.0**-1022
    ulp0 = math.ldexp(1.0, -1074)
    dbl_max = float(np.finfo(np.float64).max)
    eps52 = math.ldexp(1.0, -52)
    neg_log_arr = np.array([-0.5 * t_min, -ulp0], dtype=np.float64)
    le_cases = (
        (-0.0, 0.0, True),
        (0.0, -0.0, True),
        (-ulp0, 0.0, True),
        (0.0, -ulp0, False),
        (0.5 * t_min, 0.6 * t_min, True),
        (0.75 * t_min, 0.6 * t_min, False),
        (float("nan"), 0.5 * t_min, False),
    )
    le_a = np.array([c[0] for c in le_cases], dtype=np.float64)
    le_b = np.array([c[1] for c in le_cases], dtype=np.float64)
    le_exp = np.array([c[2] for c in le_cases], dtype=bool)
    exact_cases = (
        (0.0, ulp0, 3.0, 4.0 * ulp0, False),
        (0.0, 0.5 * t_min, 3.0, 1.5 * t_min + ulp0, False),
        (ulp0, t_min, 3.0, 2.0 * ulp0, False),
        (1.0 + eps52, 2.0, 1.0 + eps52, 1.0 + 2.0 * eps52, False),
        (0.0, 1.0 + eps52, 1.0 + eps52, 1.0 + 2.0 * eps52, True),
        (0.0, 1.5, math.nextafter(4.0 / 3.0, 0.0), 2.0, False),
        (0.0, dbl_max / 4.0, 3.0, dbl_max, False),
        (math.inf, math.inf, 1e-308, 1e308, False),
        (-2.0, -1.0, 1.0, -1.5, True),
        (0.0, 1.0, -2.0, -1.0, True),
        (0.0, math.inf, 0.0, 1.0, True),
        (0.0, 1.0, 1.0, float("nan"), False),
    )
    ec_lo = np.array([c[0] for c in exact_cases], dtype=np.float64)
    ec_hi = np.array([c[1] for c in exact_cases], dtype=np.float64)
    ec_v = np.array([c[2] for c in exact_cases], dtype=np.float64)
    ec_a = np.array([c[3] for c in exact_cases], dtype=np.float64)
    ec_exp = np.array([c[4] for c in exact_cases], dtype=bool)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    dp_rt = 1e-3 * float(R_SI) * 310.0
    dp_net_j = DpNet(jnp.array([2.0]), dp_rt, jnp.array([10.0]))
    # (D576 #2a) Exact JAX AD (jacfwd & jacrev) across all bit-cast subnormal helpers, exact
    # _exact_prod_cmp_bounds on JAX, equilibrium AD at dn==0, and a full 5 ms A -> B collective-team
    # half-step (cell + outside consumed & energy magnitude vs NumPy centered FD).
    def _unit_ad_vec(x):
        (xs,) = species_reactions._scale_f64_256_vals((x[0],), xp=jnp)
        rt_v = species_reactions._unscale_f64_pow2(xs * 3.5, jnp.uint64(256), xp=jnp)
        log_v = jnp.where(
            jnp.array([True, False]),
            species_reactions._log_pos_subnormal_safe(jnp.array([x[1], 0.0]), xp=jnp),
            0.0,
        )[0]
        div_v = jnp.where(
            jnp.array([True, False]),
            species_reactions._div_subnormal_safe(
                jnp.array([x[2], 1.0]), jnp.array([x[3], 0.0]), xp=jnp
            ),
            0.0,
        )[0]
        return jnp.array(
            [
                species_reactions._abs_subnormal_safe(x[0], xp=jnp),
                species_reactions._pos_part_subnormal_safe(x[0], xp=jnp),
                species_reactions._neg_part_subnormal_safe(x[0], xp=jnp),
                rt_v,
                log_v,
                species_reactions._mul_subnormal_safe(x[2], x[3], xp=jnp),
                div_v,
            ]
        )

    # Equilibrium AD (dn == 0) at 0.5*t & deep subnormal 2^-1070 (B1), nonzero-dn huge-ratio and
    # subnormal AD (B1-R2), c_mag_n overflow boundary (B1-R3), masked invalid lanes (B2, B2-R2,
    # NB1-R2, B1-R3, NB1-R3), and warning-free NumPy subnormal n+dn <= 0 (B3-R2) in one JIT.
    eq_n = jnp.array(
        [
            [
                0.5 * t_min,
                math.ldexp(1.0, -1070),
                1.0,
                math.ldexp(1.0, -600),
                t_min,
                math.ldexp(1.0, -1070),
                math.ldexp(1.0, -423),
                0.5 * t_min,
                t_min,
                0.0,
                1.0,
                0.5 * t_min,
                1.0,
                0.5 * t_min,
                1.0,
                t_min,
                1.0,
            ]
        ],
        dtype=jnp.float64,
    )
    eq_dn = jnp.array(
        [
            [
                0.0,
                0.0,
                0.0,
                math.ldexp(1.0, -100),
                0.5 * t_min,
                math.ldexp(1.0, -960),
                math.ldexp(1.0, -1074),
                1.0,
                1.0,
                0.0,
                -1.0,
                math.inf,
                -math.inf,
                math.nan,
                0.1,
                1.0,
                1e308,
            ]
        ],
        dtype=jnp.float64,
    )
    eq_vol = jnp.array([2.0] * 14 + [0.0, 2.0, 2.0], dtype=jnp.float64)
    eq_mask = jnp.array([[True] * 9 + [False] * 8])

    def _eq_ad_all(n_a, dn_a, vol_a):
        c_e, m_e, s_e = species_reactions._chemical_energy_subnormal_safe(
            n_a, dn_a, vol_a, 310.0, dp_net_j.standard_pJ, xp=jnp
        )
        dp_e = species_reactions.divided_potential(
            n_a, dn_a, DpNet(vol_a, dp_rt, dp_net_j.standard_pJ), xp=jnp, subnormal_safe=True
        )
        cs_m = jnp.where(eq_mask, c_e + s_e, 0.0)[0]
        mg_m = jnp.where(eq_mask, m_e, 0.0)[0]
        dp_m = jnp.where(eq_mask, dp_e, 0.0)[0]
        return jnp.array(
            [
                cs_m[0],
                cs_m[1],
                mg_m[1],
                dp_m[0],
                dp_m[1],
                cs_m[2],
                dp_m[2],
                cs_m[3],
                dp_m[3],
                dp_m[4],
                dp_m[5],
                cs_m[5],
                cs_m[6],
                mg_m[7],
                mg_m[8],
            ]
        )

    u_pt = jnp.array([-0.5 * t_min, 0.5 * t_min, 0.25 * t_min, 0.5 * t_min], dtype=jnp.float64)
    unsc1_j, neg_log_j, le_j, div0_j, ec_j, jf_u, jr_u, eq_f, eq_r = jax.jit(
        lambda lo, hi, v, a, u, na, dna, va, nl, la, lb: (
            species_reactions._unscale_f64_pow2(jnp.float64(0.5 * t_min), jnp.uint64(1), xp=jnp),
            species_reactions._log_pos_subnormal_safe(nl, xp=jnp),
            species_reactions._f64_le_subnormal_safe(la, lb, xp=jnp),
            species_reactions._div_subnormal_safe(
                jnp.float64(0.0), jnp.float64(0.5 * t_min), xp=jnp
            ),
            species_reactions._exact_prod_cmp_bounds(lo, hi, v, a, xp=jnp),
            jax.jacfwd(_unit_ad_vec)(u),
            jax.jacrev(_unit_ad_vec)(u),
            jax.jacfwd(_eq_ad_all, argnums=(0, 1, 2))(na, dna, va),
            jax.jacrev(_eq_ad_all, argnums=(0, 1, 2))(na, dna, va),
        )
    )(
        jnp.asarray(ec_lo),
        jnp.asarray(ec_hi),
        jnp.asarray(ec_v),
        jnp.asarray(ec_a),
        u_pt,
        eq_n,
        eq_dn,
        eq_vol,
        jnp.asarray(neg_log_arr),
        jnp.asarray(le_a),
        jnp.asarray(le_b),
    )
    assert float(unsc1_j) == 0.25 * t_min
    assert np.all(np.isnan(np.asarray(neg_log_j)))
    assert np.array_equal(np.asarray(le_j), le_exp)
    assert float(div0_j) == 0.0
    assert np.array_equal(np.asarray(ec_j), ec_exp)
    jf_u, jr_u = np.asarray(jf_u), np.asarray(jr_u)
    assert np.all(np.isfinite(jf_u)) and np.all(np.isfinite(jr_u))
    assert np.allclose(jf_u, jr_u, rtol=1e-13, atol=0.0)
    assert jf_u[0, 0] == -1.0 and jf_u[1, 0] == 0.0 and jf_u[2, 0] == -1.0 and jf_u[3, 0] == 3.5
    assert math.isclose(jf_u[4, 1], 1.0 / (0.5 * t_min), rel_tol=1e-14)
    assert math.isclose(jf_u[6, 2], 1.0 / (0.5 * t_min), rel_tol=1e-14)
    assert math.isclose(jf_u[6, 3], -0.5 / (0.5 * t_min), rel_tol=1e-14)
    eq_fn, eq_fdn, eq_fv = np.asarray(eq_f[0]), np.asarray(eq_f[1]), np.asarray(eq_f[2])
    eq_rn, eq_rdn, eq_rv = np.asarray(eq_r[0]), np.asarray(eq_r[1]), np.asarray(eq_r[2])
    # B1: equilibrium at 0.5*t and deep subnormal 2^-1070 (jacfwd == jacrev, finite c+s & mag,
    # exact 0.0 wrt n, and +inf == +inf with zero NaN for divided_potential).
    exp_eq0 = dp_rt * (math.log(0.5 * t_min) - math.log(2.0)) + 10.0
    exp_eq_1070_cs = dp_rt * (math.log(math.ldexp(1.0, -1070)) - math.log(2.0)) + 10.0
    exp_eq_1070_mg = dp_rt * (math.log(math.ldexp(1.0, -1070)) - math.log(2.0))
    assert math.isclose(float(eq_fdn[0, 0, 0]), exp_eq0, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[0, 0, 0]), exp_eq0, rel_tol=1e-13)
    assert math.isclose(float(eq_fdn[1, 0, 1]), exp_eq_1070_cs, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[1, 0, 1]), exp_eq_1070_cs, rel_tol=1e-13)
    assert math.isclose(float(eq_fdn[2, 0, 1]), exp_eq_1070_mg, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[2, 0, 1]), exp_eq_1070_mg, rel_tol=1e-13)
    assert float(eq_fn[1, 0, 1]) == 0.0 and float(eq_rn[1, 0, 1]) == 0.0
    assert float(eq_fn[2, 0, 1]) == 0.0 and float(eq_rn[2, 0, 1]) == 0.0
    assert math.isclose(float(eq_fdn[3, 0, 0]), dp_rt / t_min, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[3, 0, 0]), dp_rt / t_min, rel_tol=1e-13)
    assert math.isinf(float(eq_fdn[4, 0, 1])) and float(eq_fdn[4, 0, 1]) > 0.0
    assert math.isinf(float(eq_rdn[4, 0, 1])) and float(eq_rdn[4, 0, 1]) > 0.0
    # B1-R2: nonzero dn AD across huge normal ratio (col 3: 2^-600, 2^-100), t_min + 0.5*t_min
    # (col 4), deep subnormal (col 5: 2^-1070, 2^-960), and low_dn_only edge (col 6).
    exp_huge_cn = dp_rt * math.log1p(math.ldexp(1.0, 500))
    assert math.isclose(float(eq_fn[7, 0, 3]), exp_huge_cn, rel_tol=1e-12)
    assert math.isclose(float(eq_rn[7, 0, 3]), float(eq_fn[7, 0, 3]), rel_tol=1e-12)
    for out_i, col_i, n_c, dn_c in (
        (8, 3, math.ldexp(1.0, -600), math.ldexp(1.0, -100)),
        (9, 4, t_min, 0.5 * t_min),
        (10, 5, math.ldexp(1.0, -1070), math.ldexp(1.0, -960)),
    ):
        x_c = dn_c / n_c
        lx_c = math.log1p(x_c)
        exp_dn_c = dp_rt * lx_c / dn_c
        exp_ddn_c = dp_rt * (1.0 - lx_c / x_c) / dn_c
        assert math.isclose(float(eq_fn[out_i, 0, col_i]), exp_dn_c, rel_tol=1e-12)
        assert math.isclose(float(eq_rn[out_i, 0, col_i]), exp_dn_c, rel_tol=1e-12)
        assert math.isclose(float(eq_fdn[out_i, 0, col_i]), exp_ddn_c, rel_tol=1e-12)
        assert math.isclose(float(eq_rdn[out_i, 0, col_i]), exp_ddn_c, rel_tol=1e-12)
    exp_deep_cn = dp_rt * math.log1p(math.ldexp(1.0, 110))
    assert math.isclose(float(eq_fn[11, 0, 5]), exp_deep_cn, rel_tol=1e-12)
    assert math.isclose(float(eq_rn[11, 0, 5]), float(eq_fn[11, 0, 5]), rel_tol=1e-12)
    assert math.isclose(float(eq_fn[12, 0, 6]), dp_rt * math.ldexp(1.0, -651), rel_tol=1e-12)
    assert math.isclose(float(eq_rn[12, 0, 6]), float(eq_fn[12, 0, 6]), rel_tol=1e-12)
    # B1-R3: DBL_MAX / (2*RT) < dn/n <= DBL_MAX ((0.5*t_min, 1.0) col 7 & (t_min, 1.0) col 8):
    # finite d(mag)/d(dn) and d(mag)/d(vol) with jacfwd == jacrev and exact -inf d(mag)/dn.
    for out_i, col_i, n_c in ((13, 7, 0.5 * t_min), (14, 8, t_min)):
        exp_mg_dn = dp_rt * (math.log(2.0) + 2.0 - 2.0 * math.log(n_c))
        assert math.isinf(float(eq_fn[out_i, 0, col_i])) and float(eq_fn[out_i, 0, col_i]) < 0.0
        assert math.isinf(float(eq_rn[out_i, 0, col_i])) and float(eq_rn[out_i, 0, col_i]) < 0.0
        assert math.isclose(float(eq_fdn[out_i, 0, col_i]), exp_mg_dn, rel_tol=1e-12)
        assert math.isclose(float(eq_rdn[out_i, 0, col_i]), exp_mg_dn, rel_tol=1e-12)
        assert math.isclose(float(eq_fv[out_i, col_i]), dp_rt / 2.0, rel_tol=1e-12)
        assert math.isclose(float(eq_rv[out_i, col_i]), dp_rt / 2.0, rel_tol=1e-12)
    # B2 & B2-R2 & NB1-R2 & B1-R3 & NB1-R3: masked lanes (cols 9..16) yield exact 0.0 cotangents.
    assert np.all(eq_fn[:, 0, 9:] == 0.0) and np.all(eq_fdn[:, 0, 9:] == 0.0)
    assert np.all(eq_rn[:, 0, 9:] == 0.0) and np.all(eq_rdn[:, 0, 9:] == 0.0)
    assert np.all(eq_fv[:, 9:] == 0.0) and np.all(eq_rv[:, 9:] == 0.0)
    assert math.isclose(
        float(eq_rdn[5, 0, 2]), dp_rt * (math.log(1.0) - math.log(2.0)) + 10.0, rel_tol=1e-13
    )
    assert math.isclose(float(eq_rdn[6, 0, 2]), dp_rt / 2.0, rel_tol=1e-13)
    # B3-R2: NumPy subnormal n + dn <= 0 returns (nan, nan, nan) with zero RuntimeWarning.
    c_b3, m_b3, s_b3 = species_reactions._chemical_energy_subnormal_safe(
        np.array([[0.5 * t_min, math.ldexp(1.0, -1070), 0.5 * t_min]], dtype=np.float64),
        np.array([[-0.5 * t_min, -math.ldexp(1.0, -1070), -t_min]], dtype=np.float64),
        np.array([2.0, 2.0, 2.0], dtype=np.float64),
        310.0,
        np.array([10.0], dtype=np.float64),
        xp=np,
    )
    assert np.all(np.isnan(c_b3)) and np.all(np.isnan(m_b3)) and np.all(np.isnan(s_b3))
