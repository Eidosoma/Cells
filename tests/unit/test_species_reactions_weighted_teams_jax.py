"""Tier-2 compiled CPU JAX regressions for FR-89 cancelling-weights value_and_grad,
weighted-mode collective team combinations, cancelling mixture rows, and >16-term
jax.lax.scan compensated fold.

Split out of tests/unit/test_species_reactions.py (Test 27 AD / part (d)).
"""

import math

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.operators import species_reactions
from cells.registry.models import get_model
from tests.unit.test_species_reactions import bits
from tests.unit.test_species_reactions_cancellation_jax import _make_canonical_world


def test_fr89_cancelling_weights_value_and_grad():
    """Exact JAX value_and_grad on cancelling team weights {"A0": 1e17, "A1": 2.4, "A2": -1e17}."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    expected_act = 1.0 / (1.0 + math.exp(-1.0))
    sp_cancel = parse_spec(
        _make_canonical_world(
            {"A0": 1e17, "A1": 2.4, "A2": -1e17}, rest_logit=-1.4, setpoint=0.0
        )
    )
    m_c = get_model(sp_cancel.model)
    st_c, p_c = m_c.initial_values(sp_cancel)
    n_c = species_reactions.node_amounts(st_c, p_c, xp=np)
    p_grad_j = type(p_c)(*(jnp.asarray(v) for v in p_c))
    n_grad_j = jnp.asarray(n_c)

    def _act_fn(nv):
        la, _, _, ok = species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), p_grad_j, xp=jnp, node_mask=p_grad_j.reaction_routed_node_mask
        )
        return jnp.exp(la[0, 0]), ok

    (g_act, g_ok), g_n = jax.jit(jax.value_and_grad(_act_fn, has_aux=True))(n_grad_j)
    assert bool(g_ok) and float(g_act) == pytest.approx(expected_act, rel=1e-14)
    slope = expected_act * (1.0 - expected_act)
    sp_names = [s.identity.id for s in sp_cancel.model.operators[0].species]
    for sp_id, w_exp in (("A0", 1e17), ("A1", 2.4), ("A2", -1e17)):
        assert float(g_n[sp_names.index(sp_id), 0]) == pytest.approx(slope * w_exp, rel=1e-13)


def test_fr89_weighted_teams_mixture_and_scan_compensated_fold():
    """Weighted-mode team combinations (mode="weighted" via _weighted_log_activity),
    cancelling mixture rows (including 2-team non-power-of-two 1.3 refusal), and the
    >16-term jax.lax.scan compensated fold path on NumPy and compiled CPU JAX."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    make_world = _make_canonical_world
    expected_act = 1.0 / (1.0 + math.exp(-1.0))
    w53 = (1.0 + 2.0**-52) * (2.0**53)
    # (d) Weighted-mode team combination (mode="weighted" via _weighted_log_activity) across all
    #     assignments of (1.0, 1e-16, 1e-16) to 3 equally active teams on NumPy AND compiled CPU
    #     JAX, plus cancelling mixture & TeamShift rows and the >16-term lax.scan compensated path.
    def make_3team_world(weighted_map, *, rest_logit=100.0, team_weights_list=None, mix=None):
        raw3 = make_world({"A0": 1.0}, weighted_map={"team_0": 0.5, "team_1": 0.5})
        raw3["model"]["operators"][0]["reactions"][0]["modifiers"] = [
            {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"},
            {"kind": "collective_team_activity", "mode": "weighted", "weights": weighted_map},
        ]
        tw_list = (
            [{"A0": 1e17, "A1": 2.4, "A2": -1e17}] * 3
            if team_weights_list is None
            else team_weights_list
        )
        raw3["model"]["operators"][0]["collective_teams"] = [
            {
                "id": "ens_3",
                "team_gain": 1.0,
                "mixture": (
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] if mix is None else mix
                ),
                "teams": [
                    {
                        "id": f"team_{i}",
                        "abundance": 1.0 / 3.0 if i < 2 else 1.0 - 2.0 / 3.0,
                        "rest_logit": rest_logit,
                        "site_logit": 1.0,
                        "setpoint": 0.0,
                        "total_scale_mM": 1.0,
                        "species_weights": tw_list[i],
                    }
                    for i in range(3)
                ],
            }
        ]
        return raw3

    eval_3team_j = jax.jit(
        lambda nv, pv: species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), pv, xp=jnp, node_mask=pv.reaction_routed_node_mask
        )
    )
    wt_assignments = (
        {"team_0": 1.0, "team_1": 1e-16, "team_2": 1e-16},
        {"team_0": 1e-16, "team_1": 1.0, "team_2": 1e-16},
        {"team_0": 1e-16, "team_1": 1e-16, "team_2": 1.0},
    )
    # At rest_logit = 100.0 (a == 1.0, log_a == 0.0), naive serial summation yielded 0.0 for
    # (1.0, 1e-16, 1e-16) and (1e-16, 1.0, 1e-16) vs 2.22e-16 for (1e-16, 1e-16, 1.0).
    ref_wt0_bits = None
    for wmap in wt_assignments:
        sp3 = parse_spec(make_3team_world(wmap, rest_logit=100.0))
        m3 = get_model(sp3.model)
        st3, p3 = m3.initial_values(sp3)
        n3 = species_reactions.node_amounts(st3, p3, xp=np)
        _, _, log_wt_np, ok3_np = species_reactions.evaluate_collective_teams(
            n3, np.log(n3), p3, xp=np, node_mask=p3.reaction_routed_node_mask
        )
        _, _, log_wt_j, ok3_j = eval_3team_j(
            jnp.asarray(n3), type(p3)(*(jnp.asarray(v) for v in p3))
        )
        assert bool(ok3_np) and bool(ok3_j)
        assert float(log_wt_np[0, 0]) == pytest.approx(math.log1p(2e-16), rel=1e-13)
        assert float(np.asarray(log_wt_j)[0, 0]) == pytest.approx(math.log1p(2e-16), rel=1e-13)
        b_np = bits(log_wt_np)
        b_j = bits(np.asarray(log_wt_j))
        assert b_np == b_j
        if ref_wt0_bits is None:
            ref_wt0_bits = b_np
        else:
            assert b_np == ref_wt0_bits

    # Weighted mode combining 3 teams whose own species_weights are distinct cancelling
    # permutations + a cancelling mixture row [1e17, 2.4, -1e17] -> all 3 teams equal 0.7310585...
    cancelling_3 = [
        {"A0": 1e17, "A1": 2.4, "A2": -1e17},
        {"A0": 2.4, "A1": -1e17, "A2": 1e17},
        {"A0": -1e17, "A1": 1e17, "A2": 2.4},
    ]
    ref_wt1_bits = None
    exp_wt1_log = math.log(expected_act) + math.log1p(2e-16)
    for wmap in wt_assignments:
        sp3c = parse_spec(
            make_3team_world(wmap, rest_logit=-1.4, team_weights_list=cancelling_3)
        )
        m3c = get_model(sp3c.model)
        st3c, p3c = m3c.initial_values(sp3c)
        n3c = species_reactions.node_amounts(st3c, p3c, xp=np)
        log_a3_np, _, log_wt3_np, ok3c_np = species_reactions.evaluate_collective_teams(
            n3c, np.log(n3c), p3c, xp=np, node_mask=p3c.reaction_routed_node_mask
        )
        log_a3_j, _, log_wt3_j, ok3c_j = eval_3team_j(
            jnp.asarray(n3c), type(p3c)(*(jnp.asarray(v) for v in p3c))
        )
        assert bool(ok3c_np) and bool(ok3c_j)
        for t_idx in range(3):
            assert float(np.exp(log_a3_np[t_idx, 0])) == pytest.approx(expected_act, rel=1e-14)
            assert float(np.exp(np.asarray(log_a3_j)[t_idx, 0])) == pytest.approx(
                expected_act, rel=1e-14
            )
        assert float(log_wt3_np[0, 0]) == pytest.approx(exp_wt1_log, rel=1e-14)
        assert float(np.asarray(log_wt3_j)[0, 0]) == pytest.approx(exp_wt1_log, rel=1e-14)
        if ref_wt1_bits is None:
            ref_wt1_bits = (bits(log_wt3_np), bits(np.asarray(log_wt3_j)))
        else:
            assert bits(log_wt3_np) == ref_wt1_bits[0]
            assert bits(np.asarray(log_wt3_j)) == ref_wt1_bits[1]

    # Cancelling mixture row [1e17, 2.4, -1e17] with unit team shifts -> exact activity 0.7310585...
    sp3m = parse_spec(
        make_3team_world(
            {"team_0": 1.0},
            rest_logit=-1.4,
            team_weights_list=[{"A0": 1.0, "A1": 0.0, "A2": 0.0}] * 3,
            mix=[[1e17, 2.4, -1e17], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
    )
    m3m = get_model(sp3m.model)
    st3m, p3m = m3m.initial_values(sp3m)
    n3m = species_reactions.node_amounts(st3m, p3m, xp=np)
    log_am_np, _, _, okm_np = species_reactions.evaluate_collective_teams(
        n3m, np.log(n3m), p3m, xp=np, node_mask=p3m.reaction_routed_node_mask
    )
    log_am_j, _, _, okm_j = eval_3team_j(
        jnp.asarray(n3m), type(p3m)(*(jnp.asarray(v) for v in p3m))
    )
    assert bool(okm_np) and bool(okm_j)
    assert float(np.exp(log_am_np[0, 0])) == pytest.approx(expected_act, rel=1e-14)
    assert float(np.exp(np.asarray(log_am_j)[0, 0])) == pytest.approx(expected_act, rel=1e-14)

    # >16-term jax.lax.scan compensated fold path matches NumPy bitwise with exact unit grad.
    scan_terms = np.array([1e17] + [0.1] * 24 + [-1e17], dtype=np.float64)[:, None]
    sh_np, sl_np = species_reactions._compensated_fold_pair(scan_terms, xp=np)
    sh_j, sl_j = jax.jit(lambda x: species_reactions._compensated_fold_pair(x, xp=jnp))(
        jnp.asarray(scan_terms)
    )
    assert float(sh_np[0] + sl_np[0]) == pytest.approx(2.4, rel=1e-14)
    assert bits(sh_np) == bits(np.asarray(sh_j)) and bits(sl_np) == bits(np.asarray(sl_j))
    g_scan = jax.jit(jax.grad(lambda x: species_reactions._compensated_fold(x, xp=jnp)[0]))(
        jnp.asarray(scan_terms)
    )
    assert np.all(np.asarray(g_scan) == 1.0)


    # 2-team non-power-of-two mixture=[[1.3, -1.0], [0.0, 1.0]] cancellation fails closed.
    sp_mix_np2 = parse_spec(
        make_3team_world(
            {"team_0": 1.0},
            rest_logit=0.0,
            team_weights_list=[
                {"A0": w53, "A1": 1.0, "A2": 0.0},
                {"A0": 1.3 * w53, "A1": 0.0, "A2": 0.0},
                {"A0": 0.0, "A1": 0.0, "A2": 0.0},
            ],
            mix=[[1.3, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
    )
    m_mnp2 = get_model(sp_mix_np2.model)
    st_mnp2, p_mnp2 = m_mnp2.initial_values(sp_mix_np2)
    n_mnp2 = species_reactions.node_amounts(st_mnp2, p_mnp2, xp=np)
    _, _, _, tv_mnp2_np = species_reactions.evaluate_collective_teams(
        n_mnp2, np.log(n_mnp2), p_mnp2, xp=np, node_mask=p_mnp2.reaction_routed_node_mask
    )
    _, _, _, tv_mnp2_j = eval_3team_j(
        jnp.asarray(n_mnp2), type(p_mnp2)(*(jnp.asarray(v) for v in p_mnp2))
    )
    assert not bool(tv_mnp2_np) and not bool(tv_mnp2_j)
