"""Tier-2 compiled CPU JAX regressions for FR-89 4-limb (~212-bit) compensated cascade,
5-tier catastrophic cancellation fail-closed guards, B1 scale-bypass, trace AD, and
well-conditioned non-power-of-two 1.3 AD.

Split out of tests/unit/test_species_reactions.py (Test 27 cascade & trace-AD blocks).
"""

import itertools
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.operators import species_reactions
from cells.registry.models import get_model
from tests.unit.test_species_reactions import bits
from validation.tissue import species_reactions_fixtures as rfx


def _make_weighted_cancel_world(
    weights,
    *,
    as_shifts: bool = False,
    total_scale_mM: float = 1.0,
    site_logit: float = 1.0,
    team_gain: float = 1.0,
    mixture_val: float = 1.0,
    setpoint: float = 0.0,
    rest_logit: float = 0.0,
):
    site_ids = [f"W{i:02d}" for i in range(len(weights))]
    names = ["A", "B", *site_ids]
    raw_w = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    raw_w["model"]["cells"][0]["volume_pL"] = 1.0
    raw_w["model"]["cells"][0]["initial_amount_fmol"].update(
        {k: 0.5 if k == "B" else 1.0 for k in names}
    )
    listed_w = [rfx.species(s, moieties={"u": 1}, mu=0.0) for s in names]
    rxn_w = {
        "id": "r_w",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"A": 1},
        "products": {"B": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 1.0,
        "saturation_mM": {"A": 1.0, "B": 1.0},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t0", "mode": "active"}],
    }
    doc = rfx.with_reactions(raw_w, listed_w, [rxn_w], [("r_w", None, [(0.0, 1.0)])])
    if as_shifts:
        team_cfg = {
            "id": "t0",
            "abundance": 1.0,
            "rest_logit": 0.0,
            "site_logit": 0.0,
            "setpoint": 0.0,
            "total_scale_mM": float(total_scale_mM),
            "species_weights": {},
            "shifts": [
                {
                    "kind": "linear_fraction",
                    "species": sid,
                    "scale_mM": 1.0,
                    "reference": 0.0,
                    "gain": float(val),
                }
                for sid, val in zip(site_ids, weights, strict=True)
            ],
        }
    else:
        team_cfg = {
            "id": "t0",
            "abundance": 1.0,
            "rest_logit": float(rest_logit),
            "site_logit": float(site_logit),
            "setpoint": float(setpoint),
            "total_scale_mM": float(total_scale_mM),
            "species_weights": dict(zip(site_ids, weights, strict=True)),
        }
    doc["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens",
            "team_gain": float(team_gain),
            "mixture": [[float(mixture_val)]],
            "teams": [team_cfg],
        }
    ]
    return doc

def test_fr89_cascade_5tier_fail_closed_and_trace_ad():
    """4-limb (~212-bit) cascade exactness across unrolled & scan widths, 4-tier exactness,
    5-tier fail-closed guards, B1 scale-bypass regressions, and well-conditioned trace /
    non-power-of-two 1.3 AD."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    make_weighted_cancel_world = _make_weighted_cancel_world
    # 4-limb (~212-bit) cascade exactness across (110, 55) all 120 permutations + nonzero controls
    # on both unrolled (width 5, UNROLLED_TERMS) and scan (UNROLLED_TERMS + 1) widths, plus 4-tier
    # exactness, non-cancelling tiny tail, and 5-tier catastrophic cancellation fail-closed guard.

    big3, mid3 = 2.0**110, 2.0**55
    seed3 = [big3, mid3, 1.0, -mid3, -big3]
    perms3 = list(itertools.permutations(seed3))
    ctrls3 = [[big3, 1.0, 2.0, -4.0, 0.0], [-big3, -1.0, -2.0, 4.0, 0.0]]
    vals3 = np.array(perms3 + ctrls3, dtype=np.float64).T
    exp3 = [sum(map(Fraction, row)) for row in vals3.T]
    fold_checked_j = jax.jit(lambda x: species_reactions._compensated_fold_pair_checked(x, xp=jnp))
    for width in (5, species_reactions.UNROLLED_TERMS, species_reactions.UNROLLED_TERMS + 1):
        padded = np.pad(vals3, ((0, width - len(seed3)), (0, 0)))
        h_np, l_np, ok_np = species_reactions._compensated_fold_pair_checked(padded, xp=np)
        h_j, l_j, ok_j = fold_checked_j(jnp.asarray(padded))
        h_j_np, l_j_np, ok_j_np = np.asarray(h_j), np.asarray(l_j), np.asarray(ok_j)
        assert bits(h_np) == bits(h_j_np) and bits(l_np) == bits(l_j_np)
        assert bool(np.all(ok_np)) and bool(np.all(ok_j_np))
        assert all(
            Fraction(float(a)) + Fraction(float(b)) == target
            for a, b, target in zip(h_np, l_np, exp3, strict=True)
        )

    # 4-tier exactness (165, 110, 55, 0) and non-cancelling tiny tail (no false trigger).
    t4_arr = np.array(
        [
            [2.0**165, 2.0**110, 2.0**55, 1.0, -(2.0**55), -(2.0**110), -(2.0**165)],
            [1.0, 1e-70, 1e-70, 1e-70, 1e-70, 0.0, 0.0],
        ],
        dtype=np.float64,
    ).T
    h4_np, l4_np, ok4_np = species_reactions._compensated_fold_pair_checked(t4_arr, xp=np)
    h4_j, l4_j, ok4_j = fold_checked_j(jnp.asarray(t4_arr))
    assert float(h4_np[0]) == 1.0 and float(l4_np[0]) == 0.0
    assert bits(h4_np) == bits(np.asarray(h4_j)) and bits(l4_np) == bits(np.asarray(l4_j))
    assert bool(np.all(ok4_np)) and bool(np.all(np.asarray(ok4_j)))

    # 5-tier catastrophic cancellation beyond 4 limbs (~212 bits) fails closed in direct fold,
    # evaluate_collective_teams, half_step (NumPy & JAX), and observe (never silent wrong flux).
    t5 = [
        2.0**220,
        2.0**165,
        2.0**110,
        2.0**55,
        1.0,
        -(2.0**55),
        -(2.0**110),
        -(2.0**165),
        -(2.0**220),
    ]
    t5_col = np.array(t5, dtype=np.float64)[:, None]
    h5_np, l5_np, drop5_np = species_reactions._compensated_fold_quad(t5_col, xp=np)
    _, _, ok5_np = species_reactions._compensated_fold_pair_checked(t5_col, xp=np)
    _, _, ok5_j = fold_checked_j(jnp.asarray(t5_col))
    assert float(drop5_np[0]) >= 1.0 and float(h5_np[0]) == 0.0 and float(l5_np[0]) == 0.0
    assert not bool(ok5_np[0]) and not bool(np.asarray(ok5_j)[0])


    # 3-tier (110, 55) nested & adjacent weights deliver exact flux = sigmoid(1) / 5 on NumPy & JAX.
    target_act = 1.0 / (1.0 + math.exp(-1.0))
    for w_terms in ([big3, mid3, 1.0, -mid3, -big3], [big3, -big3, mid3, -mid3, 1.0]):
        sp_ok = parse_spec(make_weighted_cancel_world(w_terms))
        m_ok = get_model(sp_ok.model)
        st_ok, p_ok = m_ok.initial_values(sp_ok)
        n_ok = species_reactions.node_amounts(st_ok, p_ok, xp=np)
        net_ok = species_reactions._extended_network(p_ok, np.array([1.0]), xp=np)
        rates_ok, _ = species_reactions._extended_route_rates(n_ok, net_ok, p_ok, xp=np)
        la_ok, _, _, tv_ok = species_reactions.evaluate_collective_teams(
            n_ok, np.log(n_ok), p_ok, xp=np, node_mask=p_ok.reaction_routed_node_mask
        )
        assert bool(tv_ok)
        assert math.isclose(math.exp(float(la_ok[0, 0])), target_act, rel_tol=1e-13, abs_tol=0.0)
        assert math.isclose(float(rates_ok.rate[0]), target_act / 5.0, rel_tol=1e-13, abs_tol=0.0)

    # 5-tier cancelling weights and local shifts fail closed across evaluate, half_step, observe.
    ctrl_w = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    for as_shifts in (False, True):
        sp_5 = parse_spec(make_weighted_cancel_world(t5, as_shifts=as_shifts))
        m_5 = get_model(sp_5.model)
        op_5 = m_5.operators[0]
        st_5, p_5 = m_5.initial_values(sp_5)
        n_5 = species_reactions.node_amounts(st_5, p_5, xp=np)
        _, _, _, tv5_np = species_reactions.evaluate_collective_teams(n_5, np.log(n_5), p_5, xp=np)
        assert not bool(tv5_np)
        _, hs5_np = op_5.half_step(st_5, 0.005, ctrl_w, p_5, xp=np)
        assert not bool(hs5_np)
        p5_j = type(p_5)(*(jnp.asarray(v) for v in p_5))
        n5_j = jnp.asarray(n_5)
        m5_j = jnp.array([1.0], dtype=jnp.float64)

        @jax.jit
        def _eval_5_jax(nv, pv, mv):
            net_j = species_reactions._extended_network(pv, mv, xp=jnp)
            _, _, mod_ok = species_reactions.evaluate_constitutive_modifiers(
                nv, net_j, pv, xp=jnp
            )
            return mod_ok

        mod5_j = _eval_5_jax(n5_j, p5_j, m5_j)
        assert not bool(mod5_j)
        with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
            op_5.observe({}, st_5, ctrl_w, p_5, None, m_5, sp_5)
        if not as_shifts:
            hist_5 = type(st_5)(*(np.asarray(v)[None] for v in st_5))
            with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
                m_5.observe_history(np.array([0.0]), hist_5, p_5, np.array([0.0]), sp_5)

    # B1 scale-bypass regression: 1e-14-scaled 5-tier cancellation amplified by
    # total_scale_mM=1e-14, site_logit=1e14, mixture=1e14, or team_gain=1e14 MUST fail closed
    # (never silent 31.6% flux error), while trace total_scale_mM=1e-14 succeeds with exact AD.
    t5_trace = [1e-14 * v for v in t5]
    _, _, ok_tr_direct = species_reactions._compensated_fold_pair_checked(
        np.array(t5_trace, dtype=np.float64)[:, None], xp=np
    )
    assert not bool(ok_tr_direct[0])
    for scale_kw in (
        {"as_shifts": False, "total_scale_mM": 1e-14, "site_logit": 1.0, "team_gain": 1.0},
        {"as_shifts": False, "total_scale_mM": 1.0, "site_logit": 1e14, "team_gain": 1.0},
        {"as_shifts": False, "total_scale_mM": 1.0, "site_logit": 1.0, "mixture_val": 1e14},
        {"as_shifts": True, "total_scale_mM": 1.0, "team_gain": 1e14},
    ):
        doc_sc = make_weighted_cancel_world(t5_trace, **scale_kw)
        sp_sc = parse_spec(doc_sc)
        m_sc = get_model(sp_sc.model)
        op_sc = m_sc.operators[0]
        st_sc, p_sc = m_sc.initial_values(sp_sc)
        n_sc = species_reactions.node_amounts(st_sc, p_sc, xp=np)
        _, _, _, tv_sc = species_reactions.evaluate_collective_teams(
            n_sc, np.log(n_sc), p_sc, xp=np
        )
        assert not bool(tv_sc), f"Scale-bypass not caught for {scale_kw}"
        _, hs_sc = op_sc.half_step(st_sc, 0.005, ctrl_w, p_sc, xp=np)
        assert not bool(hs_sc), f"Scale-bypass half_step not refused for {scale_kw}"

    # Well-conditioned trace ligand (total_scale_mM=1e-14, no 5-tier cancellation) succeeds cleanly
    # with exact activity and finite jax.grad / jax.jacfwd.
    sp_trace_ok = parse_spec(
        make_weighted_cancel_world(
            [1e-14 * big3, 1e-14 * mid3, 1e-14, -1e-14 * mid3, -1e-14 * big3],
            total_scale_mM=1e-14,
        )
    )
    m_tok = get_model(sp_trace_ok.model)
    st_tok, p_tok = m_tok.initial_values(sp_trace_ok)
    n_tok = species_reactions.node_amounts(st_tok, p_tok, xp=np)
    la_tok, _, _, tv_tok = species_reactions.evaluate_collective_teams(
        n_tok, np.log(n_tok), p_tok, xp=np, node_mask=p_tok.reaction_routed_node_mask
    )
    assert bool(tv_tok)
    assert math.isclose(math.exp(float(la_tok[0, 0])), target_act, rel_tol=1e-13, abs_tol=0.0)
    p_tok_j = type(p_tok)(*(jnp.asarray(v) for v in p_tok))
    n_tok_j = jnp.asarray(n_tok)

    def _trace_log_a0(nv, pp_j):
        la, _, _, _ = species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), pp_j, xp=jnp
        )
        return la[0, 0]

    j_grad_tok = jax.jit(
        lambda x, pp_j: (
            jax.grad(_trace_log_a0, argnums=0)(x, pp_j),
            jax.jacfwd(_trace_log_a0, argnums=0)(x, pp_j),
        )
    )
    g_rev_tok, g_fwd_tok = j_grad_tok(n_tok_j, p_tok_j)
    assert np.all(np.isfinite(np.asarray(g_rev_tok))) and np.all(np.isfinite(np.asarray(g_fwd_tok)))


    # Well-conditioned non-power-of-two 1.3 world passes cleanly on NumPy & JAX with finite grad
    # (padded with 4 zero weights to reuse j_grad_tok without an extra XLA compilation).
    sp_np2_ok = parse_spec(
        make_weighted_cancel_world(
            [1.3, 0.0, 0.0, 0.0, 0.0],
            total_scale_mM=1.3,
            site_logit=1.3,
            team_gain=1.3,
            rest_logit=-0.69,
        )
    )
    m_np2_ok = get_model(sp_np2_ok.model)
    st_np2_ok, p_np2_ok = m_np2_ok.initial_values(sp_np2_ok)
    n_np2_ok = species_reactions.node_amounts(st_np2_ok, p_np2_ok, xp=np)
    la_13, _, _, tv_13 = species_reactions.evaluate_collective_teams(
        n_np2_ok, np.log(n_np2_ok), p_np2_ok, xp=np
    )
    assert bool(tv_13) and math.isclose(
        math.exp(float(la_13[0, 0])), 1.0 / (1.0 + math.exp(-1.0)), rel_tol=1e-13, abs_tol=0.0
    )
    p_13_j = type(p_np2_ok)(*(jnp.asarray(v) for v in p_np2_ok))
    g_13, _ = j_grad_tok(jnp.asarray(n_np2_ok), p_13_j)
    assert np.all(np.isfinite(np.asarray(g_13)))
