"""Tier-2 compiled CPU JAX regressions for FR-89 subnormal Audit R1/R2 checks,
sra.route_factors / range_valid 106-bit TwoProd bounds, consolidated 1-cell subnormal
_extended_half_step_terms & divided_potential, and one-way moves / conversion stages.

Split out of tests/unit/test_species_reactions.py (Test 27 subnormal terms & moves blocks).
"""

import math
import warnings
from collections import namedtuple

import numpy as np

from cells.definitions.specs import parse_spec
from cells.operators import species_reactions
from cells.operators import species_regulated_availability as sra
from cells.registry.models import get_model
from tests.unit.test_species_reactions import R_SI
from tests.unit.test_species_reactions_subnormal_supply_jax import _make_subnormal_supply_world
from validation.tissue import species_reactions_fixtures as rfx


def test_fr89_subnormal_audit_r1_r2_terms_and_moves():
    """Subnormal Audit R1/R2 helpers, sra.route_factors / range_valid 106-bit TwoProd bounds,
    consolidated 1-cell subnormal _extended_half_step_terms & divided_potential, and
    _extended_one_way_moves / conversion_stages subnormal preservation."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    (
        t_min,
        dt_sup,
        _sup_mults,
        _sup_doc,
        sp_sup,
        _m_sup,
        op_sup,
        st_sup0,
        p_sup,
        s00_i,
        _k_idx,
        b_idx,
        ctrl_fill,
        ctrl_read,
        p_sup_j,
        _st_sup0_j,
        _ctrl_fill_j,
        _ctrl_read_j,
    ) = _make_subnormal_supply_world()
    mid_ch, _ok_ch_m = op_sup.half_step(st_sup0, 0.5 * dt_sup, ctrl_fill, p_sup, xp=np)
    # Audit R1 & R2 regressions (B1-B5, NB1, NB3, B1-R2..B3-R2, NB1-R2):
    # (B5 & NB1) Scalar uint64 subtraction must emit zero RuntimeWarning; subnormal unscale exact.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert float(species_reactions._add_subnormal_zero_safe(t_min, t_min, xp=np)) == 2.0 * t_min
        assert float(species_reactions._add_subnormal_zero_safe(0.0, 0.0, xp=np)) == 0.0
        assert (
            float(species_reactions._unscale_f64_pow2(1.0, np.uint64(256), xp=np))
            == math.ldexp(1.0, -256)
        )
        assert (
            float(species_reactions._unscale_f64_pow2(0.5 * t_min, np.uint64(1), xp=np))
            == 0.25 * t_min
        )

    # (B4) _chemical_energy_subnormal_safe keeps normal energy when n >= 2^-423 & dn subnormal.
    b4_n = np.array([[1.0]], dtype=np.float64)
    b4_dn = np.array([[0.5 * t_min]], dtype=np.float64)
    b4_v = np.array([[2.0]], dtype=np.float64)
    b4_std = np.array([10.0], dtype=np.float64)
    c4_np, m4_np, s4_np = species_reactions._chemical_energy_subnormal_safe(
        b4_n, b4_dn, b4_v, 310.0, b4_std, xp=np
    )
    j_ce_unit = jax.jit(
        lambda a, b: species_reactions._chemical_energy_subnormal_safe(
            a, b, jnp.asarray(b4_v), 310.0, jnp.asarray(b4_std), xp=jnp
        )
    )
    c4_j, m4_j, s4_j = j_ce_unit(jnp.asarray(b4_n), jnp.asarray(b4_dn))
    assert math.isclose(float(c4_j[0, 0]), float(c4_np[0, 0]), rel_tol=1e-14)
    assert math.isclose(float(m4_j[0, 0]), float(m4_np[0, 0]), rel_tol=1e-14)
    assert float(s4_j[0, 0]) == 5.0 * t_min and float(c4_j[0, 0]) < 0.0


    b_idx = list(sp_sup.model.species_ids).index("B")
    ref_nb3 = np.array(p_sup.amount_reference, copy=True)
    ref_nb3[b_idx, 0] = t_min
    inc_nb3 = np.array(st_sup0.amount_increment, copy=True)
    inc_nb3[b_idx, 0] = -0.5 * t_min
    p_nb3 = p_sup._replace(amount_reference=ref_nb3)
    st_nb3 = st_sup0._replace(amount_increment=inc_nb3)
    dv_nb3_np = species_reactions._extended_reactions_domain_valid(st_nb3, p_nb3, xp=np)
    dv_nb3_j = jax.jit(
        lambda s, pp: species_reactions._extended_reactions_domain_valid(s, pp, xp=jnp)
    )(
        type(st_nb3)(*(jnp.asarray(v) for v in st_nb3)),
        type(p_nb3)(*(jnp.asarray(v) for v in p_nb3)),
    )
    assert bool(dv_nb3_np) is True and bool(dv_nb3_j) is True

    # (B2 & B3-R2) sra.route_factors and sra.range_valid on subnormal-fed and subnormal conc.
    rf_np = sra.route_factors(mid_ch, p_sup, xp=np)
    rf_j = np.asarray(
        jax.jit(lambda s, pp: sra.route_factors(s, pp, xp=jnp))(
            type(mid_ch)(*(jnp.asarray(v) for v in mid_ch)), p_sup_j
        )
    )
    assert math.isclose(float(rf_np[1]), 0.6, rel_tol=1e-12)
    assert math.isclose(float(rf_j[1]), float(rf_np[1]), rel_tol=1e-14)
    assert math.isclose(float(rf_j[3]), 0.6, rel_tol=1e-12)

    rng_extra = (
        "coupling_route_low",
        "coupling_route_high",
        "coupling_population_channel",
        "coupling_site_population",
    )
    RngLayout = namedtuple("RngLayout", (*p_sup._fields, *rng_extra))
    p_rng = RngLayout(
        *p_sup,
        np.full(4, 1.25 * t_min),
        np.full(4, 2.0 * t_min),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
    )
    used_rng = np.ones(4, dtype=bool)
    j_rv = jax.jit(lambda s, pp, u: sra.range_valid(s, pp, u, xp=jnp))
    rv_np = sra.range_valid(mid_ch, p_rng, used_rng, xp=np)
    rv_j = j_rv(
        type(mid_ch)(*(jnp.asarray(v) for v in mid_ch)),
        RngLayout(*(jnp.asarray(v) for v in p_rng)),
        jnp.asarray(used_rng),
    )
    assert bool(rv_np) is True and bool(rv_j) is True

    # (NB1-R2) _log_pos_subnormal_safe returns NaN on negative subnormals (not -inf) without warns.
    ulp0 = math.ldexp(1.0, -1074)
    neg_log_arr = np.array([-0.5 * t_min, -ulp0], dtype=np.float64)
    assert np.all(np.isnan(species_reactions._log_pos_subnormal_safe(neg_log_arr, xp=np)))

    # (B3-R2) sra.range_valid rejects out-of-range subnormal concentrations on both NumPy & JAX.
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
    assert np.array_equal(
        np.asarray(species_reactions._f64_le_subnormal_safe(le_a, le_b, xp=np)), le_exp
    )
    amt_sub_ref = np.array(p_rng.amount_reference, copy=True)
    amt_sub_ref[s00_i, :] = [1.0 * t_min, 1.5 * t_min, 1.0 * t_min, 1.5 * t_min]
    st_rng_sub = st_sup0._replace(amount_increment=np.zeros_like(st_sup0.amount_increment))
    st_rng_sub_j = type(st_rng_sub)(*(jnp.asarray(v) for v in st_rng_sub))
    for lo_v, hi_v, exp_ok in (
        ([0.6 * t_min] * 4, [2.0 * t_min] * 4, False),
        ([0.1 * t_min] * 4, [0.6 * t_min] * 4, False),
        ([0.5 * t_min, 0.75 * t_min, 0.5 * t_min, 0.75 * t_min],
         [0.5 * t_min, 0.75 * t_min, 0.5 * t_min, 0.75 * t_min], True),
    ):
        p_r_case = p_rng._replace(
            amount_reference=amt_sub_ref,
            volume=np.full(4, 2.0, dtype=np.float64),
            coupling_route_low=np.array(lo_v, dtype=np.float64),
            coupling_route_high=np.array(hi_v, dtype=np.float64),
        )
        ok_r_np = bool(sra.range_valid(st_rng_sub, p_r_case, used_rng, xp=np))
        p_r_case_j = RngLayout(*(jnp.asarray(v) for v in p_r_case))
        ok_r_j = bool(j_rv(st_rng_sub_j, p_r_case_j, jnp.asarray(used_rng)))
        assert ok_r_np is exp_ok and ok_r_j is exp_ok, (lo_v, hi_v, ok_r_np, ok_r_j)

    # (D576 #2b-ii) Exact 106-bit TwoProd cross-multiplication in sra.range_valid (reusing j_rv):
    # rejects the 3 quotient-rounding false-accept cases and handles exact boundaries, DBL_MAX,
    # 106-bit precision, vol<=0, ±inf, and NaN identically on NumPy & JAX with zero warnings.
    dbl_max = float(np.finfo(np.float64).max)
    eps52 = math.ldexp(1.0, -52)
    for amt_r, vol_r, lo_r, hi_r, exp_r in (
        (4.0 * ulp0, 3.0, 0.0, ulp0, False),
        (1.5 * t_min + ulp0, 3.0, 0.0, 0.5 * t_min, False),
        (2.0 * ulp0, 3.0, ulp0, t_min, False),
        (3.0 * ulp0, 3.0, ulp0, ulp0, True),
        (1.5 * t_min, 3.0, 0.5 * t_min, 0.5 * t_min, True),
        (dbl_max, 3.0, 0.0, dbl_max, True),
        (0.0, 0.0, 0.0, 1.0, False),
    ):
        amt_q = np.array(p_rng.amount_reference, copy=True)
        amt_q[s00_i, :] = amt_r
        p_q = p_rng._replace(
            amount_reference=amt_q,
            volume=np.full(4, vol_r, dtype=np.float64),
            coupling_route_low=np.full(4, lo_r, dtype=np.float64),
            coupling_route_high=np.full(4, hi_r, dtype=np.float64),
        )
        ok_q_np = bool(sra.range_valid(st_rng_sub, p_q, used_rng, xp=np))
        ok_q_j = bool(
            j_rv(st_rng_sub_j, RngLayout(*(jnp.asarray(v) for v in p_q)), jnp.asarray(used_rng))
        )
        assert ok_q_np is exp_r and ok_q_j is exp_r, (amt_r, vol_r, lo_r, hi_r, ok_q_np, ok_q_j)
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
    ec_np = np.asarray(species_reactions._exact_prod_cmp_bounds(ec_lo, ec_hi, ec_v, ec_a, xp=np))
    assert np.array_equal(ec_np, ec_exp)

    # Consolidated 1-cell world for ONE compiled _extended_half_step_terms covering:
    # (B3) passive-only & mixed subnormal route_heat/heat/work,
    # (B1-R2) two passive routes forcing subnormal quadrature fallback at h=2^-6 & 2^-12,
    # (B2-R2) subnormal S00=0.5*t + normal fill 2^-955 alongside untouched subnormal S01/S02=0.5*t.
    b3_raw = rfx.species_world(
        ("A", "B", "S00", "S01", "S02"), faces=False, dt=dt_sup, end=2 * dt_sup
    )
    b3_raw["model"]["cells"][0]["volume_pL"] = 1.0
    b3_raw["model"]["cells"][0]["initial_amount_fmol"].update(
        {"A": 1.0, "B": 0.5, "S00": 4.0 * t_min, "S01": t_min, "S02": t_min}
    )
    b3_listed = [
        rfx.species(s, moieties={"unit": 1}, mu=0.0) for s in ("A", "B", "S00", "S01", "S02")
    ]
    b3_pas1 = {
        "id": "pas1",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S00": 1},
        "products": {"S01": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 10.0 * t_min,
        "saturation_mM": {"S00": t_min, "S01": t_min},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t", "mode": "active"}],
    }
    b3_pas2 = {
        "id": "pas2",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S01": 1},
        "products": {"S02": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 10.0 * t_min,
        "saturation_mM": {"S01": t_min, "S02": t_min},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [],
    }
    b3_fill = rfx.mass_action("fill", {"cells": ["cell_0"]}, {}, {"S00": 1}, 4.0 * t_min)
    b3_doc = rfx.with_reactions(
        b3_raw,
        b3_listed,
        [b3_pas1, b3_pas2, b3_fill],
        [
            ("pas1", None, [(0.0, 1.0)]),
            ("pas2", None, [(0.0, 1.0)]),
            ("fill", None, [(0.0, 1.0)]),
        ],
        c0=1.0,
    )
    b3_doc["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_b3",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t",
                    "abundance": 1.0,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.0,
                    "total_scale_mM": 1.0,
                    "species_weights": {"A": 1.0},
                }
            ],
        }
    ]
    sp_b3 = parse_spec(b3_doc)
    st_b3, p_b3 = get_model(sp_b3.model).initial_values(sp_b3)
    st_b3_j = type(st_b3)(*(jnp.asarray(v) for v in st_b3))
    p_b3_j = type(p_b3)(*(jnp.asarray(v) for v in p_b3))
    j_terms_b3 = jax.jit(
        lambda s, mv, hv, ar, rk: species_reactions._extended_half_step_terms(
            s,
            mv,
            hv,
            p_b3_j._replace(amount_reference=ar, reaction_rate_constant=rk),
            xp=jnp,
        )
    )

    for b3_mode, mv_b3 in (("passive_only", [1.0, 0.0, 0.0]), ("mixed", [1.0, 0.0, 1.0])):
        mv_arr = np.array(mv_b3, dtype=np.float64)
        s_b3_np = species_reactions._extended_half_step_terms(
            st_b3, mv_arr, 0.5 * dt_sup, p_b3, xp=np
        )
        s_b3_j = j_terms_b3(
            st_b3_j,
            jnp.asarray(mv_arr),
            jnp.float64(0.5 * dt_sup),
            p_b3_j.amount_reference,
            p_b3_j.reaction_rate_constant,
        )
        assert bool(s_b3_np.valid) and bool(s_b3_j.valid), b3_mode
        assert 0.0 < float(s_b3_np.extent[0]) < t_min, b3_mode
        assert math.isclose(
            float(s_b3_j.route_heat[0]), float(s_b3_np.route_heat[0]), rel_tol=1e-13
        ) and float(s_b3_j.route_heat[0]) > 0.0, b3_mode
        assert math.isclose(
            float(s_b3_j.heat[0]), float(s_b3_np.heat[0]), rel_tol=1e-13
        ) and float(s_b3_j.heat[0]) > 0.0, b3_mode
        assert math.isclose(float(s_b3_j.work[0]), float(s_b3_np.work[0]), rel_tol=1e-13), b3_mode

    mv_b1r2 = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    for h_b1 in (2.0**-6, 2.0**-12):
        o_b1_np = species_reactions._extended_half_step_terms(st_b3, mv_b1r2, h_b1, p_b3, xp=np)
        o_b1_j = j_terms_b3(
            st_b3_j,
            jnp.asarray(mv_b1r2),
            jnp.float64(h_b1),
            p_b3_j.amount_reference,
            p_b3_j.reaction_rate_constant,
        )
        assert bool(o_b1_np.valid) and bool(o_b1_j.valid)
        rh_b1_np = np.asarray(o_b1_np.route_heat, dtype=np.float64)
        rh_b1_j = np.asarray(o_b1_j.route_heat, dtype=np.float64)
        assert np.all(np.isfinite(rh_b1_np)) and np.all(np.isfinite(rh_b1_j))
        assert math.isclose(float(np.sum(rh_b1_j)), -float(o_b1_j.free_energy[0]), rel_tol=1e-12)
        assert math.isclose(float(rh_b1_j[0]), float(rh_b1_np[0]), rel_tol=2e-3)

    # (B2-R2) divided_potential & _chemical_energy_subnormal_safe unit + end-to-end on j_terms_b3.
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    dp_rt = 1e-3 * float(R_SI) * 310.0
    dp_net_np = DpNet(np.array([2.0]), dp_rt, np.array([10.0]))
    dp_net_j = DpNet(jnp.array([2.0]), dp_rt, jnp.array([10.0]))
    j_dp = jax.jit(
        lambda n, dn: species_reactions.divided_potential(
            n, dn, dp_net_j, xp=jnp, subnormal_safe=True
        )
    )
    for n_v, dn_v in (
        (0.5 * t_min, 0.0),
        (0.5 * t_min, math.ldexp(1.0, -960)),
        (0.5 * t_min, 1.0),
        (0.5 * t_min, -0.25 * t_min),
    ):
        n_a, dn_a = np.array([[n_v]]), np.array([[dn_v]])
        dp_np = float(
            species_reactions.divided_potential(n_a, dn_a, dp_net_np, xp=np, subnormal_safe=True)[
                0, 0
            ]
        )
        dp_j = float(j_dp(jnp.array(n_a), jnp.array(dn_a))[0, 0])
        assert math.isfinite(dp_np) and math.isclose(dp_np, dp_j, rel_tol=1e-14)
        ce_np = tuple(
            float(x[0, 0])
            for x in species_reactions._chemical_energy_subnormal_safe(
                n_a, dn_a, dp_net_np.volume, 310.0, dp_net_np.standard_pJ, xp=np
            )
        )
        ce_j = tuple(float(x[0, 0]) for x in j_ce_unit(jnp.array(n_a), jnp.array(dn_a)))
        for c_np, c_j in zip(ce_np, ce_j, strict=True):
            assert math.isfinite(c_np) and math.isclose(c_np, c_j, rel_tol=1e-14)
        if dn_v != 0.0:
            assert math.isclose(ce_np[0] + ce_np[2], dp_np * dn_v, rel_tol=1e-12, abs_tol=1e-320)

    b2_names = list(sp_b3.model.species_ids)
    b2_ref = np.array(p_b3.amount_reference, copy=True)
    b2_inc = np.array(st_b3.amount_increment, copy=True)
    for sp_sub in ("S00", "S01", "S02"):
        row_s = b2_names.index(sp_sub)
        b2_ref[row_s, 0] = t_min
        b2_inc[row_s, 0] = -0.5 * t_min
    p_b2 = p_b3._replace(
        amount_reference=b2_ref,
        reaction_rate_constant=np.array(
            [10.0 * t_min, 10.0 * t_min, math.ldexp(1.0, -955)], dtype=np.float64
        ),
    )
    st_b2 = st_b3._replace(amount_increment=b2_inc)
    mv_b2 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    o_b2_np = species_reactions._extended_half_step_terms(st_b2, mv_b2, 0.5, p_b2, xp=np)
    o_b2_j = j_terms_b3(
        type(st_b2)(*(jnp.asarray(v) for v in st_b2)),
        jnp.asarray(mv_b2),
        jnp.float64(0.5),
        jnp.asarray(p_b2.amount_reference),
        jnp.asarray(p_b2.reaction_rate_constant),
    )
    assert bool(o_b2_np.valid) and bool(o_b2_j.valid)
    assert math.isfinite(float(o_b2_j.free_energy[0]))
    assert math.isclose(
        float(o_b2_j.free_energy[0]), float(o_b2_np.free_energy[0]), rel_tol=1e-12
    )

    # (D576 #2b-i) _extended_one_way_moves (into & out) and conversion_stages (forward & reverse)
    # preserve booked positive subnormal increments under compiled CPU JAX on has_teams=True worlds.
    h_lb = 1.0 / 16.0
    lb_rows = np.array([s00_i, b_idx], dtype=np.int32)
    lb_arr = np.eye(2, dtype=np.float64)
    lb_sup_np = (lb_rows, lb_arr)
    lb_sup_j = (jnp.asarray(lb_rows), jnp.asarray(lb_arr))
    _, gross_sup_np, amts_sup_np = species_reactions._extended_half_step_terms(
        st_sup0, ctrl_fill.reaction_multiplier, h_lb, p_sup, xp=np, stages=True
    )
    moves_sup_np = species_reactions._extended_one_way_moves(
        gross_sup_np, ctrl_fill.reaction_multiplier, h_lb, p_sup, lb_sup_np, xp=np
    )
    stg_sup_np = species_reactions.conversion_stages(
        gross_sup_np, amts_sup_np, h_lb, p_sup, lb_sup_np, xp=np
    )
    j_moves_stg = jax.jit(
        lambda gr, am, mv, pp, lb: (
            species_reactions._extended_one_way_moves(gr, mv, jnp.float64(h_lb), pp, lb, xp=jnp),
            species_reactions.conversion_stages(gr, am, jnp.float64(h_lb), pp, lb, xp=jnp),
        )
    )
    gross_sup_j = tuple((jnp.asarray(f), jnp.asarray(r)) for f, r in gross_sup_np)
    amts_sup_j = tuple(jnp.asarray(a) for a in amts_sup_np)
    mv_sup_j = jnp.asarray(ctrl_fill.reaction_multiplier)
    moves_sup_j, stg_sup_j = j_moves_stg(gross_sup_j, amts_sup_j, mv_sup_j, p_sup_j, lb_sup_j)
    into_sup_j = np.asarray(moves_sup_j[1])[0, 0, 0:3]
    fwd_sup_j = np.asarray(stg_sup_j.forward)[:, 0:3]
    assert np.all(into_sup_j > 0.0) and np.all(into_sup_j < t_min)
    assert np.allclose(into_sup_j, moves_sup_np[1][0, 0, 0:3], rtol=1e-14, atol=0.0)
    assert np.all(fwd_sup_j > 0.0) and np.all(fwd_sup_j < t_min)
    assert np.allclose(fwd_sup_j, stg_sup_np.forward[:, 0:3], rtol=1e-14, atol=0.0)
    # Reuse the same compiled j_moves_stg with a subnormal reverse rate on passive route `read`
    # (index 4: A <-> B at cell_0) to verify out/into and conversion_stages.reverse stay subnormal.
    rev_rate = np.zeros_like(gross_sup_np[0][1])
    rev_rate[4] = 8.0 * t_min
    gross_rev_np = tuple((f, rev_rate) for f, _ in gross_sup_np)
    mv_rev_np = species_reactions._extended_one_way_moves(
        gross_rev_np, ctrl_read.reaction_multiplier, h_lb, p_sup, lb_sup_np, xp=np
    )
    stg_rev_np = species_reactions.conversion_stages(
        gross_rev_np, amts_sup_np, h_lb, p_sup, lb_sup_np, xp=np
    )
    mv_rev_j, stg_rev_j = j_moves_stg(
        tuple((jnp.asarray(f), jnp.asarray(r)) for f, r in gross_rev_np),
        amts_sup_j,
        jnp.asarray(ctrl_read.reaction_multiplier),
        p_sup_j,
        lb_sup_j,
    )
    assert 0.0 < float(np.asarray(mv_rev_j[0])[1, 0]) < t_min
    assert 0.0 < float(np.asarray(stg_rev_j.reverse)[0, 4]) < t_min
    assert np.allclose(np.asarray(mv_rev_j[0]), mv_rev_np[0], rtol=1e-14, atol=0.0)
    assert np.allclose(np.asarray(stg_rev_j.reverse), stg_rev_np.reverse, rtol=1e-14, atol=0.0)
