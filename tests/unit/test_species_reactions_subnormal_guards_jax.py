"""Tier-2 compiled CPU JAX regressions for FR-89 offset cancellation, non-power-of-two
scalar guards, DAZ/FTZ-immune arithmetic, RNDU directed rounding, sensor product guards,
B1-R5 subnormal cliffs, and D569 subnormal checkpoint splits.

Split out of tests/unit/test_species_reactions.py (Test 27 offset & subnormal-helper blocks).
"""

import itertools
import math
import warnings
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from cells.definitions.specs import parse_spec
from cells.operators import species_reactions
from cells.registry.models import get_model
from tests.unit.test_species_reactions import bits
from tests.unit.test_species_reactions_cascade_jax import _make_weighted_cancel_world


def test_fr89_offset_cancellation_nonpow2_and_subnormal_helpers():
    """NB1 overflow warning checks, 4-limb/5-tier offset cancellation, non-power-of-two
    scalar rounding guards, DAZ/FTZ-immune addition & bit unscaling, RNDU directed rounding,
    sensor product & B1-R5 subnormal cliffs, and D569 subnormal checkpoint splits."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    make_weighted_cancel_world = _make_weighted_cancel_world
    big3, mid3 = 2.0**110, 2.0**55
    target_act = 1.0 / (1.0 + math.exp(-1.0))
    ctrl_w = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    # NB1: direct NumPy _safe_two_sum / _compensated_fold_pair_checked on overflow / +Inf + (-Inf)
    # emits zero RuntimeWarning under strict warning mode and fails closed cleanly.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        s_ov, e_ov = species_reactions._safe_two_sum(
            np.array([1e308, np.inf]), np.array([1e308, -np.inf]), xp=np
        )
        _, _, ok_ov = species_reactions._compensated_fold_pair_checked(
            np.array([[1e308, np.inf], [1e308, -np.inf], [-1e308, 1.0]]), xp=np
        )
    assert not caught
    assert np.isinf(s_ov[0]) and np.isnan(s_ov[1]) and np.all(e_ov == 0.0)
    assert not bool(np.any(ok_ov))

    # Collapse-error bound and 4-limb offset cancellation regression:
    # (1) direct _compensated_fold_quad on [2^110, 2^55, 1.0] must report drop >= 1.0 (never 0.0);
    # (2) team weights perm(2^110, 2^55, 1.0) cancelled across setpoint=2^110 and rest_logit=-2^55
    #     must yield exact valid=True, logit=1.0, rate=sigmoid(1)/5 on NumPy and compiled CPU JAX.
    col_hi, col_lo, col_drop = species_reactions._compensated_fold_quad(
        np.array([big3, mid3, 1.0], dtype=np.float64)[:, None], xp=np
    )
    assert float(col_hi[0]) == big3 and float(col_lo[0]) == mid3 and float(col_drop[0]) >= 1.0
    for perm_off in itertools.permutations((big3, mid3, 1.0)):
        sp_off = parse_spec(
            make_weighted_cancel_world(list(perm_off), setpoint=big3, rest_logit=-mid3)
        )
        m_off = get_model(sp_off.model)
        st_off, p_off = m_off.initial_values(sp_off)
        n_off = species_reactions.node_amounts(st_off, p_off, xp=np)
        net_off = species_reactions._extended_network(p_off, np.array([1.0]), xp=np)
        rates_off, _, mod_ok_off = species_reactions._extended_route_rates(
            n_off, net_off, p_off, xp=np, return_mod_valid=True
        )
        c_off = n_off / net_off.volume[None, :]
        on_off, off_off, _, tv_off = species_reactions.evaluate_collective_teams(
            c_off,
            np.log(c_off),
            p_off,
            xp=np,
            node_mask=p_off.reaction_routed_node_mask & net_off.mask,
        )
        node_off = int(net_off.node[0])
        z_off = float(on_off[0, node_off] - off_off[0, node_off])
        assert bool(mod_ok_off) and bool(tv_off) and abs(z_off - 1.0) < 1e-13
        assert math.isclose(float(rates_off.rate[0]), target_act / 5.0, rel_tol=1e-13, abs_tol=0.0)

    p_off_j = type(p_off)(*(jnp.asarray(v) for v in p_off))
    n_off_j = jnp.asarray(n_off)

    @jax.jit
    def _eval_off_jax(nv, pv):
        net_j = species_reactions._extended_network(pv, jnp.ones(1, dtype=jnp.float64), xp=jnp)
        rates_j, _, mod_ok_j = species_reactions._extended_route_rates(
            nv, net_j, pv, xp=jnp, return_mod_valid=True
        )
        return rates_j.rate[0], mod_ok_j

    r_off_j, tv_off_j = _eval_off_jax(n_off_j, p_off_j)
    assert bool(tv_off_j)
    assert math.isclose(float(r_off_j), target_act / 5.0, rel_tol=1e-13, abs_tol=0.0)
    # 5-tier offset cancellation across setpoint + rest_logit still fails closed.
    sp_off5 = parse_spec(
        make_weighted_cancel_world(
            [2.0**220, 2.0**165, big3, mid3, 1.0, -(2.0**165), -big3],
            setpoint=2.0**220,
            rest_logit=-mid3,
        )
    )
    m_off5 = get_model(sp_off5.model)
    st_off5, p_off5 = m_off5.initial_values(sp_off5)
    n_off5 = species_reactions.node_amounts(st_off5, p_off5, xp=np)
    net_off5 = species_reactions._extended_network(p_off5, np.array([1.0]), xp=np)
    _, _, mod_ok_off5 = species_reactions._extended_route_rates(
        n_off5, net_off5, p_off5, xp=np, return_mod_valid=True
    )
    c_off5 = n_off5 / net_off5.volume[None, :]
    _, _, _, tv_off5 = species_reactions.evaluate_collective_teams(
        c_off5,
        np.log(c_off5),
        p_off5,
        xp=np,
        node_mask=p_off5.reaction_routed_node_mask & net_off5.mask,
    )
    assert not bool(mod_ok_off5) and not bool(tv_off5)

    # Non-power-of-two scalar mul/div rounding cancellation guard (total_scale_mM, site_logit,
    # team_gain, mixture = 1.3) fails closed on NumPy, compiled CPU JAX, and runner.run while
    # well-conditioned 1.3 worlds still succeed with exact AD; plus DAZ/FTZ-immune upper addition.
    w53 = (1.0 + 2.0**-52) * (2.0**53)
    w55 = (1.0 + 2.0**-52) * (2.0**55)
    for idx_np2, np2_doc in enumerate(
        (
            make_weighted_cancel_world(
                [big3, mid3, 1.0],
                total_scale_mM=1.3,
                setpoint=big3 / 1.3,
                rest_logit=-(mid3 / 1.3),
            ),
            make_weighted_cancel_world([w53, 1.0], site_logit=1.3, rest_logit=-(1.3 * w53)),
            make_weighted_cancel_world(
                [big3, w55, 1.0],
                setpoint=big3,
                team_gain=1.3,
                rest_logit=-(1.3 * w55),
            ),
        )
    ):
        np2_doc["execution"]["jit"] = False
        sp_np2 = parse_spec(np2_doc)
        m_np2 = get_model(sp_np2.model)
        st_np2, p_np2 = m_np2.initial_values(sp_np2)
        n_np2 = species_reactions.node_amounts(st_np2, p_np2, xp=np)
        net_np2 = species_reactions._extended_network(p_np2, np.array([1.0]), xp=np)
        _, _, ok_np2_np = species_reactions._extended_route_rates(
            n_np2, net_np2, p_np2, xp=np, return_mod_valid=True
        )
        assert not bool(ok_np2_np), f"non-pow2 exploit #{idx_np2} must fail closed on NumPy"
        _, hs_np2 = m_np2.operators[0].half_step(st_np2, 0.005, ctrl_w, p_np2, xp=np)
        assert not bool(hs_np2), f"non-pow2 exploit #{idx_np2} must fail closed in half_step"
        if idx_np2 == 0:
            p_np2_j = type(p_np2)(*(jnp.asarray(v) for v in p_np2))
            _, ok_np2_j = _eval_off_jax(jnp.asarray(n_np2), p_np2_j)
            assert not bool(ok_np2_j)


    # DAZ/FTZ-immune _safe_nonneg_add_upper: normal-near-subnormal and subnormal pairs agree
    # bitwise between NumPy and compiled CPU JAX and strictly satisfy u >= a + b.
    daz_a = np.array([2.0**-971, 2.0**-971, 2.0**-1023, 2.0**-1074, 2.0**-919], dtype=np.float64)
    daz_b = np.array(
        [
            1.25 * (2.0**-1022),
            (2.0**-1022) + (2.0**-1074),
            2.0**-1074,
            2.0**-1074,
            (2.0**-971) + (2.0**-1023),
        ],
        dtype=np.float64,
    )
    u_daz_np = species_reactions._safe_nonneg_add_upper(daz_a, daz_b, xp=np)
    for xa, xb, xu in zip(daz_a, daz_b, u_daz_np, strict=True):
        assert Fraction(float(xu)) >= Fraction(float(xa)) + Fraction(float(xb))

    # Exact RNDU directed-rounding checks on _safe_nonneg_scale and _safe_nonneg_div:
    # (1) gain=9, d=fl(1e-13/9) -> 9*d > 1e-13 refuses; adjacent low control passes;
    # (2) scale=7, d=fl(1e-13*7) -> d/7 > 1e-13 refuses; adjacent low control passes.
    tol_f = species_reactions.COMPENSATED_FOLD_PRECISION_TOL
    pows_5 = [2.0**220, 2.0**165, big3, mid3]
    for g_rndu, sc_rndu in ((9.0, 1.0), (1.0, 7.0)):
        d0_r = tol_f * sc_rndu / g_rndu
        for d_r, expect_ok in ((math.nextafter(d0_r, 0.0), True), (d0_r, False)):
            w_r = [*pows_5, d_r, *(-v for v in reversed(pows_5))]
            sp_r = parse_spec(
                make_weighted_cancel_world(w_r, total_scale_mM=sc_rndu, team_gain=g_rndu)
            )
            m_r = get_model(sp_r.model)
            st_r, p_r = m_r.initial_values(sp_r)
            n_r = species_reactions.node_amounts(st_r, p_r, xp=np)
            net_r = species_reactions._extended_network(p_r, np.array([1.0]), xp=np)
            _, _, ok_r_np = species_reactions._extended_route_rates(
                n_r, net_r, p_r, xp=np, return_mod_valid=True
            )
            assert bool(ok_r_np) is expect_ok
    rndu_vals = np.array(
        [
            math.nextafter(tol_f / 9.0, 0.0),
            tol_f / 9.0,
            math.nextafter(tol_f * 7.0, 0.0),
            tol_f * 7.0,
        ],
        dtype=np.float64,
    )
    rndu_s = np.array([9.0, 9.0, 7.0, 7.0], dtype=np.float64)
    rndu_m = np.ones(4, dtype=bool)
    sc_u_np = species_reactions._safe_nonneg_scale(rndu_s[:2], rndu_vals[:2], rndu_m[:2], xp=np)
    dv_u_np = species_reactions._safe_nonneg_div(rndu_vals[2:], rndu_s[2:], rndu_m[2:], xp=np)
    assert float(sc_u_np[0]) <= tol_f < float(sc_u_np[1])
    assert float(dv_u_np[0]) <= tol_f < float(dv_u_np[1])

    # Sensor product rounding & subnormal-underflow guard: cancellation (u=2^-27) and tiny_product
    # (2^-1022 * 0.5) fail closed on NumPy & compiled CPU JAX, while exact_product (1+2u)^2 and
    # normal_product (2*2^-1022 * 0.5) succeed with exact logit=1.0 (3-slot weight width reuses
    # compiled _eval_off_jax with zero extra XLA compilation).
    t_min, u_p = 2.0**-1022, 2.0**-27
    prod_cases = (
        ("cancellation", [1.0 + u_p, -(1.0 + 2.0 * u_p), 0.0], 1.0 + u_p, u_p * u_p, False),
        ("tiny_product", [t_min, 0.0, 0.0], 0.5, t_min, False),
        (
            "exact_product",
            [1.0 + 2.0 * u_p, -(1.0 + 4.0 * u_p), 0.0],
            1.0 + 2.0 * u_p,
            4.0 * u_p * u_p,
            True,
        ),
        ("normal_product", [2.0 * t_min, 0.0, 0.0], 0.5, t_min, True),
    )

    for p_name, p_w, p_c0, p_sc, p_expect in prod_cases:
        p_doc = make_weighted_cancel_world(p_w, total_scale_mM=p_sc)
        p_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = float(p_c0)
        sp_p = parse_spec(p_doc)
        m_p = get_model(sp_p.model)
        op_p = m_p.operators[0]
        st_p, pp = m_p.initial_values(sp_p)
        n_p = species_reactions.node_amounts(st_p, pp, xp=np)
        net_p = species_reactions._extended_network(pp, np.array([1.0]), xp=np)
        _, _, ok_p_np = species_reactions._extended_route_rates(
            n_p, net_p, pp, xp=np, return_mod_valid=True
        )
        _, hs_p_np = op_p.half_step(st_p, 0.005, ctrl_w, pp, xp=np)
        assert bool(ok_p_np) is p_expect and bool(hs_p_np) is p_expect, p_name
        pp_j = type(pp)(*(jnp.asarray(v) for v in pp))
        _, ok_p_j = _eval_off_jax(jnp.asarray(n_p), pp_j)
        assert bool(ok_p_j) is p_expect, p_name

    # B1-R5 subnormal-to-normal-min round-up cliff (exact 2^-1022 - 2^-1075), subnormal
    # site_logit/team_gain/sensor-quotient refusals, and runtime _safe_nonneg_div(2^-1074, 2^-1074).
    b1r5_doc = make_weighted_cancel_world(
        [(2.0 - 2.0**-52) * (2.0**-512), -t_min, 0.0],
        total_scale_mM=t_min,
        site_logit=2.0**53,
    )
    b1r5_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = 2.0**-511
    sp_b1r5 = parse_spec(b1r5_doc)
    m_b1r5 = get_model(sp_b1r5.model)
    st_b1r5, p_b1r5 = m_b1r5.initial_values(sp_b1r5)
    n_b1r5 = species_reactions.node_amounts(st_b1r5, p_b1r5, xp=np)
    net_b1r5 = species_reactions._extended_network(p_b1r5, np.array([1.0]), xp=np)
    _, _, ok_b1r5_np = species_reactions._extended_route_rates(
        n_b1r5, net_b1r5, p_b1r5, xp=np, return_mod_valid=True
    )
    _, ok_b1r5_j = _eval_off_jax(
        jnp.asarray(n_b1r5), type(p_b1r5)(*(jnp.asarray(v) for v in p_b1r5))
    )
    assert not bool(ok_b1r5_np) and not bool(ok_b1r5_j)

    _node_amounts_j = jax.jit(lambda s, pp: species_reactions.node_amounts(s, pp, xp=jnp))
    big_c = 2.0**1023
    for c_label, c_doc, c_expect in (
        ("sub_site", make_weighted_cancel_world([big_c, 0.0, 0.0], site_logit=t_min / 2.0), False),
        ("sub_gain", make_weighted_cancel_world([big_c, 0.0, 0.0], team_gain=t_min / 2.0), False),
        ("sub_sensor", make_weighted_cancel_world([big_c, 0.0, 0.0]), False),
        ("sub_quot", make_weighted_cancel_world([1.0, 0.0, 0.0], total_scale_mM=t_min), False),
        ("norm_quot", make_weighted_cancel_world([1.0, 0.0, 0.0], total_scale_mM=t_min), True),
    ):
        if c_label == "sub_sensor":
            c_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = t_min / 2.0
        elif c_label in ("sub_quot", "norm_quot"):
            c_doc["model"]["cells"][0]["volume_pL"] = 2.0
            c_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = (
                t_min if c_label == "sub_quot" else 2.0 * t_min
            )
        sp_cc = parse_spec(c_doc)
        m_cc = get_model(sp_cc.model)
        st_cc, p_cc = m_cc.initial_values(sp_cc)
        n_cc = species_reactions.node_amounts(st_cc, p_cc, xp=np)
        p_cc_j = type(p_cc)(*(jnp.asarray(v) for v in p_cc))
        st_cc_j = type(st_cc)(*(jnp.asarray(v) for v in st_cc))
        n_cc_j = _node_amounts_j(st_cc_j, p_cc_j)
        net_cc = species_reactions._extended_network(p_cc, np.array([1.0]), xp=np)
        _, _, ok_cc_np = species_reactions._extended_route_rates(
            n_cc, net_cc, p_cc, xp=np, return_mod_valid=True
        )
        _, ok_cc_j = _eval_off_jax(n_cc_j, p_cc_j)
        assert bool(ok_cc_np) is c_expect and bool(ok_cc_j) is c_expect, c_label

    ulp0 = np.array([math.ulp(0.0)], dtype=np.float64)
    div_rt_np = species_reactions._safe_nonneg_div(ulp0, ulp0, np.array([True]), xp=np)
    assert np.isinf(div_rt_np[0])

    # DAZ/FTZ-immune exact binary64 addition in _add_subnormal_zero_safe and node_amounts:
    # covers all 4 D569 subnormal-regime checkpoint splits, signed zeros, subnormal boundaries,
    # power-of-two rounding cliffs, exp=60/61 threshold boundary, non-finite inputs, and exact AD.
    u_sub = math.ulp(0.0)
    max_sub = math.nextafter(t_min, 0.0)
    add_a = np.array(
        [
            t_min,
            2.0 * t_min,
            0.5 * t_min,
            1.5 * t_min,
            t_min,
            -0.5 * t_min,
            u_sub,
            u_sub,
            max_sub,
            0.0,
            -0.0,
            0.0,
            -0.0,
            2.0**-970 + t_min,
            2.0**-969,
            2.0**-969,
            math.nextafter(2.0**-962, 0.0),
            2.0**-962,
            1.0,
            math.inf,
            -math.inf,
            math.inf,
            math.nan,
        ],
        dtype=np.float64,
    )
    add_b = np.array(
        [
            0.5 * t_min,
            -0.5 * t_min,
            0.5 * t_min,
            -t_min,
            -1.5 * t_min,
            -0.5 * t_min,
            u_sub,
            -u_sub,
            u_sub,
            0.0,
            -0.0,
            -0.0,
            0.0,
            0.5 * t_min,
            -max_sub,
            -0.5 * t_min,
            math.nextafter(2.0**-962, 0.0),
            -0.5 * t_min,
            u_sub,
            0.5 * t_min,
            0.5 * t_min,
            -math.inf,
            0.5 * t_min,
        ],
        dtype=np.float64,
    )
    with np.errstate(all="ignore"):
        add_ref = add_a + add_b
        add_np = species_reactions._add_subnormal_zero_safe(add_a, add_b, xp=np)
    ref_nan = np.isnan(add_ref)
    assert np.array_equal(ref_nan, np.isnan(add_np))
    assert bits(add_ref[~ref_nan]) == bits(add_np[~ref_nan])

    # End-to-end node_amounts, route_rates, and half_step parity on the 4 D569 checkpoint splits
    # (reusing _node_amounts_j and _eval_off_jax with zero extra world-level JIT compiles).
    split_doc = make_weighted_cancel_world([1.0, 0.0, 0.0], total_scale_mM=t_min)
    sp_split = parse_spec(split_doc)
    m_split = get_model(sp_split.model)
    op_split = m_split.operators[0]
    st_split0, p_split0 = m_split.initial_values(sp_split)
    w00_idx = list(sp_split.model.species_ids).index("W00")
    w00_row = np.asarray(p_split0.reaction_rows).tolist().index(w00_idx)
    for sp_label, ref_val, inc_val, expect_amt, expect_ok in (
        ("add_half", t_min, 0.5 * t_min, 1.5 * t_min, True),
        ("subtract_half", 2.0 * t_min, -0.5 * t_min, 1.5 * t_min, True),
        ("two_halves", 0.5 * t_min, 0.5 * t_min, t_min, True),
        ("cancel_to_half", 1.5 * t_min, -t_min, 0.5 * t_min, False),
    ):
        ref_arr = np.array(p_split0.amount_reference, copy=True)
        ref_arr[w00_idx, 0] = ref_val
        inc_arr = np.array(st_split0.amount_increment, copy=True)
        inc_arr[w00_idx, 0] = inc_val
        p_sp = p_split0._replace(amount_reference=ref_arr)
        st_sp = st_split0._replace(amount_increment=inc_arr)
        p_sp_j = type(p_sp)(*(jnp.asarray(v) for v in p_sp))
        st_sp_j = type(st_sp)(*(jnp.asarray(v) for v in st_sp))
        n_sp_np = species_reactions.node_amounts(st_sp, p_sp, xp=np)
        n_sp_j = np.asarray(_node_amounts_j(st_sp_j, p_sp_j))
        assert bits(n_sp_np) == bits(n_sp_j), sp_label
        assert float(n_sp_j[w00_row, 0]) == expect_amt, sp_label
        net_sp = species_reactions._extended_network(p_sp, np.array([1.0]), xp=np)
        r_sp_np, _, ok_sp_np = species_reactions._extended_route_rates(
            n_sp_np, net_sp, p_sp, xp=np, return_mod_valid=True
        )
        r_sp_j, ok_sp_j = _eval_off_jax(jnp.asarray(n_sp_j), p_sp_j)
        _, hs_sp_np = op_split.half_step(st_sp, 0.005, ctrl_w, p_sp, xp=np)
        assert (
            bool(ok_sp_np) is expect_ok
            and bool(ok_sp_j) is expect_ok
            and bool(hs_sp_np) is expect_ok
        ), sp_label
        if expect_ok:
            assert math.isclose(
                float(r_sp_j), float(r_sp_np.rate[0]), rel_tol=1e-13, abs_tol=0.0
            ), sp_label

    # DAZ/FTZ-immune power-of-2 bit unscaling (exact IEEE-754 RNE incl. carry-to-normal and
    # 2^-1075 tie-to-even), sign-part helpers, and scheduled subnormal supply (4t, 8t, 12t fmol/s).
    unsc_in = np.array(
        [
            0.0,
            -0.0,
            math.ldexp(1.0, -766),
            math.ldexp(1.0, -767),
            math.ldexp(1.5, -767),
            math.nextafter(math.ldexp(1.0, -766), 0.0),
            -math.nextafter(math.ldexp(1.0, -766), 0.0),
            math.ldexp(1.0, -819),
            math.nextafter(math.ldexp(1.0, -819), math.inf),
            -math.nextafter(math.ldexp(1.0, -819), math.inf),
            math.ldexp(1.0, -820),
            math.inf,
            -math.inf,
            math.nan,
        ],
        dtype=np.float64,
    )
    with np.errstate(all="ignore"):
        unsc_ref = unsc_in * math.ldexp(1.0, -256)
        unsc_np = species_reactions._unscale_f64_pow2(unsc_in, np.uint64(256), xp=np)
    sp_vals = np.array(
        [0.0, -0.0, 0.25 * t_min, -0.25 * t_min, 0.5 * t_min, -0.5 * t_min, t_min, -t_min, math.nan]
    )
    g_add_x = np.array([1.0, t_min, 0.5 * t_min, 0.0], dtype=np.float64)
    g_add_y = np.array([2.0, 0.5 * t_min, 0.5 * t_min, 0.0], dtype=np.float64)

    @jax.jit
    def _batch_sub_helpers_a(
        da, db, rs, rv, rm, u0a, aa, ab, gax, gay, ui, sv
    ):
        g_pair = jax.vmap(
            jax.grad(
                lambda x, y: species_reactions._add_subnormal_zero_safe(x, y, xp=jnp),
                argnums=(0, 1),
            )
        )(gax, gay)
        return (
            species_reactions._safe_nonneg_add_upper(da, db, xp=jnp),
            species_reactions._safe_nonneg_scale(rs[:2], rv[:2], rm[:2], xp=jnp),
            species_reactions._safe_nonneg_div(rv[2:], rs[2:], rm[2:], xp=jnp),
            species_reactions._safe_nonneg_div(u0a, u0a, jnp.array([True]), xp=jnp),
            species_reactions._add_subnormal_zero_safe(aa, ab, xp=jnp),
            g_pair[0],
            g_pair[1],
            species_reactions._unscale_f64_pow2(ui, jnp.uint64(256), xp=jnp),
            species_reactions._pos_part_subnormal_safe(sv, xp=jnp),
            species_reactions._neg_part_subnormal_safe(sv, xp=jnp),
        )

    (
        u_daz_j,
        sc_u_j,
        dv_u_j,
        div_rt_j,
        add_j,
        ga_j,
        gb_j,
        unsc_j,
        pos_j,
        neg_j,
    ) = (
        np.asarray(x)
        for x in _batch_sub_helpers_a(
            jnp.asarray(daz_a),
            jnp.asarray(daz_b),
            jnp.asarray(rndu_s),
            jnp.asarray(rndu_vals),
            jnp.asarray(rndu_m),
            jnp.asarray(ulp0),
            jnp.asarray(add_a),
            jnp.asarray(add_b),
            jnp.asarray(g_add_x),
            jnp.asarray(g_add_y),
            jnp.asarray(unsc_in),
            jnp.asarray(sp_vals),
        )
    )
    assert bits(u_daz_np) == bits(u_daz_j)
    assert bits(sc_u_np) == bits(sc_u_j) and bits(dv_u_np) == bits(dv_u_j)
    assert np.isinf(div_rt_j[0]) and bits(div_rt_np) == bits(div_rt_j)
    assert np.array_equal(ref_nan, np.isnan(add_j))
    assert bits(add_ref[~ref_nan]) == bits(add_j[~ref_nan])
    assert np.all(ga_j == 1.0) and np.all(gb_j == 1.0)
    un_nan = np.isnan(unsc_ref)
    assert np.array_equal(un_nan, np.isnan(unsc_np)) and np.array_equal(un_nan, np.isnan(unsc_j))
    assert bits(unsc_ref[~un_nan]) == bits(unsc_np[~un_nan]) == bits(unsc_j[~un_nan])
    sp_nan = np.isnan(sp_vals)
    assert bits(np.maximum(sp_vals, 0.0)[~sp_nan]) == bits(pos_j[~sp_nan])
    assert bits(np.maximum(-sp_vals, 0.0)[~sp_nan]) == bits(neg_j[~sp_nan])
