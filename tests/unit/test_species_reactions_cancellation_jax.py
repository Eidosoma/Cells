"""Tier-2 compiled CPU JAX regressions for FR-89 canonical dict ordering, snapshot reload,
and cancelling collective-team sensor weights / shifts / value_and_grad.

Split out of tests/unit/test_species_reactions.py (Test 27 parts (a)-(c)).
"""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.operators import species_reactions
from cells.registry.models import get_model
from tests.unit.test_species_reactions import bits
from validation.tissue import species_reactions_fixtures as rfx


def _make_canonical_world(
    team0_weights,
    *,
    weighted_map=None,
    sat_map=None,
    rxn_reactants=None,
    rxn_products=None,
    witness_step1_reactants=None,
    rest_logit=0.0,
    setpoint=0.0,
    site_logit=1.0,
    total_scale_mM=1.0,
):
    extra = ("S1", "P0", "P1", "A0", "A1", "A2")
    raw = rfx.species_world(extra, faces=False, dt=0.01, end=0.02)
    raw["model"]["cells"][0]["volume_pL"] = 1.0
    for sp_id, amt in (
        ("S", 1.4),
        ("S1", 1.2),
        ("P0", 0.5),
        ("P1", 0.6),
        ("A0", 1.0),
        ("A1", 1.0),
        ("A2", 1.0),
    ):
        raw["model"]["cells"][0]["initial_amount_fmol"][sp_id] = amt
    listed = [
        rfx.species("S", moieties={"m0": 1}, mu=0.4),
        rfx.species("S1", moieties={"m1": 1}, mu=0.2),
        rfx.species("P0", moieties={"m0": 1}, mu=-0.3),
        rfx.species("P1", moieties={"m1": 1}, mu=-0.1),
        rfx.species("A0", moieties={"a0": 1}, mu=0.0),
        rfx.species("A1", moieties={"a1": 1}, mu=0.0),
        rfx.species("A2", moieties={"a2": 1}, mu=0.0),
    ]
    rxn = {
        "id": "r_team",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S1": 1, "S": 1} if rxn_reactants is None else rxn_reactants,
        "products": {"P1": 1, "P0": 1} if rxn_products is None else rxn_products,
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.5,
        "saturation_mM": (
            {"S1": 0.6, "S": 0.5, "P1": 0.8, "P0": 0.7} if sat_map is None else sat_map
        ),
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [
            {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"},
            {
                "kind": "collective_team_activity",
                "mode": "weighted",
                "weights": {"team_1": 0.4, "team_0": 0.6}
                if weighted_map is None
                else weighted_map,
            },
        ],
        "lumped_elementary_witness": {
            "intermediates": ["I0"],
            "steps": [
                {
                    "id": "w1",
                    "reactants": (
                        {"S1": 1, "S": 1}
                        if witness_step1_reactants is None
                        else witness_step1_reactants
                    ),
                    "products": {"I0": 1},
                    "standard_delta_g_RT": -0.5,
                },
                {
                    "id": "w2",
                    "reactants": {"I0": 1},
                    "products": {"P1": 1, "P0": 1},
                    "standard_delta_g_RT": -0.5,
                },
            ],
        },
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("r_team", None, [(0.0, 1.0)])], c0=1.0)
    raw["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_0",
            "team_gain": 1.0,
            "mixture": [[1.0, 0.0], [0.0, 1.0]],
            "teams": [
                {
                    "id": "team_0",
                    "abundance": 0.5,
                    "rest_logit": rest_logit,
                    "site_logit": site_logit,
                    "setpoint": setpoint,
                    "total_scale_mM": total_scale_mM,
                    "species_weights": team0_weights,
                },
                {
                    "id": "team_1",
                    "abundance": 0.5,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.5,
                    "total_scale_mM": 1.0,
                    "species_weights": {"A1": 0.25, "A0": 0.75},
                },
            ],
        }
    ]
    return raw

def test_fr89_canonical_dict_order_snapshot_reload_and_cancelling_weights(tmp_path):
    """Finding 6b + Numerical Limit #2 regression: FR-89 dict-keyed fields (team species_weights,
    weighted-mode team weights, saturation_mM, passive_saturable reactants/products, and
    lumped_elementary_witness reactants/products) canonicalize keys in sorted order before slot
    assignment, signature construction, graph export, and compensated summation so:
    (a) unsorted team weights {"A1": 0.3, "A0": 0.7} round-trip through public
        write_snapshot -> load_snapshot -> continue bitwise equal to an uninterrupted run;
    (b) all 6 key-insertion permutations of extreme cancelling weights produce identical
        fingerprint, batch_signature, layout arrays, exported graph, and bitwise-equal activity;
    (c) all 6 assignments of (+1e17, -1e17, 2.4) across equally concentrated sensors ("A0", "A1",
        "A2")—plus setpoint/rest_logit/mixture/TeamShift cancellation—recover exact w_sum == 2.4
        and activity == 1 / (1 + exp(-1.0)) == 0.7310585786300049 (never 0.1978...) on BOTH NumPy
        and compiled CPU JAX (jax.jit + exact value_and_grad);
    (d) weighted-mode team combinations (mode="weighted" via _weighted_log_activity) across all
        assignments of (1.0, 1e-16, 1e-16) to equally active teams—and the >16-term lax.scan
        compensated fold path—stay bitwise-invariant and exact on BOTH NumPy and compiled CPU
        JAX."""
    from cells.execution.state import Checkpoint, initialise
    from cells.records.io import load_snapshot, write_snapshot

    make_world = _make_canonical_world

    # (a) Unsorted weights {"A1": 0.3, "A0": 0.7} + unsorted dicts across all FR-89 surfaces:
    #     public write_snapshot -> load_snapshot -> continue matches uninterrupted run bitwise.
    spec_unsorted = parse_spec(make_world({"A1": 0.3, "A0": 0.7}, setpoint=0.5))
    spec_sorted = parse_spec(
        make_world(
            {"A0": 0.7, "A1": 0.3},
            weighted_map={"team_0": 0.6, "team_1": 0.4},
            sat_map={"P0": 0.7, "P1": 0.8, "S": 0.5, "S1": 0.6},
            rxn_reactants={"S": 1, "S1": 1},
            rxn_products={"P0": 1, "P1": 1},
            witness_step1_reactants={"S": 1, "S1": 1},
            setpoint=0.5,
        )
    )
    assert spec_unsorted == spec_sorted
    assert spec_unsorted.fingerprint == spec_sorted.fingerprint
    model = get_model(spec_unsorted.model)
    op = model.operators[0]
    assert model.batch_signature(spec_unsorted.model) == model.batch_signature(spec_sorted.model)
    assert species_reactions.export_extended_reaction_graph(
        spec_unsorted
    ) == species_reactions.export_extended_reaction_graph(spec_sorted)

    ckpt0 = initialise(spec_unsorted)
    s0 = model.STATE_TYPE(*(np.asarray(v) for v in ckpt0.state))
    p0 = type(ckpt0.layout)(*(np.asarray(v) for v in ckpt0.layout))
    ctrl = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    # Uninterrupted 2-step (four Strang halves, dt = 0.01 s) evolution on the face-free world.
    s1a, ok1a = op.half_step(s0, 0.005, ctrl, p0, xp=np)
    s1, ok1b = op.half_step(s1a, 0.005, ctrl, p0, xp=np)
    s2a, ok2a = op.half_step(s1, 0.005, ctrl, p0, xp=np)
    s2_unint, ok2b = op.half_step(s2a, 0.005, ctrl, p0, xp=np)
    assert bool(ok1a and ok1b and ok2a and ok2b)
    assert float(s2_unint.reaction_extent_fmol[0]) > float(s1.reaction_extent_fmol[0]) > 0.0
    obs_unint = op.observe({}, s2_unint, ctrl, p0, None, model, spec_unsorted)

    ckpt1 = Checkpoint(s1, p0, time=0.01, step_index=1, event_index=ckpt0.event_index)
    snap_dir = tmp_path / "fr89_unsorted_weights_snap"
    write_snapshot(snap_dir, spec_unsorted, ckpt1)
    loaded = load_snapshot(snap_dir)
    assert loaded.spec == spec_unsorted
    assert loaded.spec.fingerprint == spec_unsorted.fingerprint
    assert model.batch_signature(loaded.spec.model) == model.batch_signature(spec_unsorted.model)
    for a, b in zip(loaded.checkpoint.layout, p0, strict=True):
        assert bits(a) == bits(b)

    s_ld = model.STATE_TYPE(*(np.asarray(v) for v in loaded.checkpoint.state))
    p_ld = type(loaded.checkpoint.layout)(*(np.asarray(v) for v in loaded.checkpoint.layout))
    s2ca, ok2ca = op.half_step(s_ld, 0.005, ctrl, p_ld, xp=np)
    s2_cont, ok2cb = op.half_step(s2ca, 0.005, ctrl, p_ld, xp=np)
    assert bool(ok2ca and ok2cb)
    for a, b in zip(s2_cont, s2_unint, strict=True):
        assert bits(a) == bits(b)
    obs_cont = op.observe({}, s2_cont, ctrl, p_ld, None, model, loaded.spec)
    for col in obs_unint:
        assert bits(obs_cont[col]) == bits(obs_unint[col]), col

    # (b) Extreme cancelling weights across all 3! = 6 dict key permutations: identical
    #     fingerprint, batch_signature, layout, exported graph, and bitwise-identical activity
    #     (uncanonicalized order previously shifted activity from ~0.731 to ~0.198 under one
    #     fingerprint!).
    cancelling_items = [("A0", 1e17), ("A1", -1e17), ("A2", 2.4)]
    ref_fp = ref_sig = ref_graph = ref_tw_sp = ref_tw_val = ref_act_bits = ref_rate_bits = None
    for perm in itertools.permutations(cancelling_items):
        sp = parse_spec(make_world(dict(perm), rest_logit=-1.4, setpoint=0.0))
        m = get_model(sp.model)
        st, p = m.initial_values(sp)
        n = species_reactions.node_amounts(st, p, xp=np)
        log_a, _, _, team_ok = species_reactions.evaluate_collective_teams(
            n, np.log(n), p, xp=np, node_mask=p.reaction_routed_node_mask
        )
        assert bool(team_ok)
        act = float(np.exp(log_a[0, 0]))
        assert act == pytest.approx(1.0 / (1.0 + math.exp(-1.0)), rel=1e-14)
        obs = m.operators[0].observe({}, st, ctrl, p, None, m, sp)
        sig = m.batch_signature(sp.model)
        graph = species_reactions.export_extended_reaction_graph(sp)
        if ref_fp is None:
            ref_fp = sp.fingerprint
            ref_sig = sig
            ref_graph = graph
            ref_tw_sp = bits(p.reaction_mod_team_weight_species)
            ref_tw_val = bits(p.reaction_mod_team_weight_val)
            ref_act_bits = bits(np.float64(act))
            ref_rate_bits = bits(obs["reaction_rate_fmol_per_s"])
        else:
            assert sp.fingerprint == ref_fp
            assert sig == ref_sig
            assert graph == ref_graph
            assert bits(p.reaction_mod_team_weight_species) == ref_tw_sp
            assert bits(p.reaction_mod_team_weight_val) == ref_tw_val
            assert bits(np.float64(act)) == ref_act_bits
            assert bits(obs["reaction_rate_fmol_per_s"]) == ref_rate_bits

    # (c) Numerical Limit #2: ALL 6 assignments of (+1e17, -1e17, 2.4) across equally
    #     concentrated sensors ("A0", "A1", "A2") on BOTH NumPy AND compiled CPU JAX (jax.jit).
    #     Previously, assignments with +1e17 and 2.4 adjacent in sorted order (e.g. {"A0": 1e17,
    #     "A1": 2.4, "A2": -1e17}) suffered catastrophic cancellation to w_sum == 0.0 and
    #     activity == 0.19781611... instead of 1 / (1 + exp(-1.0)) == 0.7310585786300049.
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    expected_act = 1.0 / (1.0 + math.exp(-1.0))
    eval_teams_j = jax.jit(
        lambda nv, pv: species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), pv, xp=jnp, node_mask=pv.reaction_routed_node_mask
        )
    )
    jax_act_bits = None
    jax_log_a_bits = None
    for weights_tuple in itertools.permutations((1e17, -1e17, 2.4)):
        assigned = {"A0": weights_tuple[0], "A1": weights_tuple[1], "A2": weights_tuple[2]}
        sp_a = parse_spec(make_world(assigned, rest_logit=-1.4, setpoint=0.0))
        m_a = get_model(sp_a.model)
        st_a, p_a = m_a.initial_values(sp_a)
        n_a = species_reactions.node_amounts(st_a, p_a, xp=np)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            log_a_np, _, _, ok_np = species_reactions.evaluate_collective_teams(
                n_a, np.log(n_a), p_a, xp=np, node_mask=p_a.reaction_routed_node_mask
            )
        assert bool(ok_np)
        act_np = float(np.exp(log_a_np[0, 0]))
        assert act_np == pytest.approx(expected_act, rel=1e-14)
        assert bits(np.float64(act_np)) == ref_act_bits
        obs_a = m_a.operators[0].observe({}, st_a, ctrl, p_a, None, m_a, sp_a)
        assert bits(obs_a["reaction_rate_fmol_per_s"]) == ref_rate_bits

        p_aj = type(p_a)(*(jnp.asarray(v) for v in p_a))
        n_aj = jnp.asarray(n_a)
        log_a_j, _, _, ok_j = eval_teams_j(n_aj, p_aj)
        assert bool(ok_j)
        act_j = float(np.exp(np.asarray(log_a_j)[0, 0]))
        assert act_j == pytest.approx(expected_act, rel=1e-14)
        assert bits(np.float64(act_j)) == ref_act_bits
        if jax_act_bits is None:
            jax_act_bits = bits(np.float64(act_j))
            jax_log_a_bits = bits(np.asarray(log_a_j))
        else:
            assert bits(np.float64(act_j)) == jax_act_bits
            assert bits(np.asarray(log_a_j)) == jax_log_a_bits

    # Verify setpoint/rest_logit/1e35/non-power-of-2 total_scale cancellation (guarding against
    # XLA broadcast-divide reciprocal hoisting on total_scale in {7, 9, 11, 13, 49} with
    # A0 = 381/16, where A0 / sc != A0 * (1 / sc) for all 5 scales while the division rounding
    # error stays well within 1e-13) and exact JAX AD gradient on {"A0": 1e17, "A1": 2.4,
    # "A2": -1e17} (reusing compiled eval_teams_j).
    for sp_cancel, exp_c_act in (
        (
            parse_spec(
                make_world(
                    {"A0": 1e17, "A1": 2.4, "A2": 0.0},
                    rest_logit=-1.4,
                    setpoint=1e17,
                    site_logit=1.0,
                    total_scale_mM=1.0,
                )
            ),
            expected_act,
        ),
        *(
            (
                parse_spec(
                    make_world(
                        {"A0": 381.0 / 16.0, "A1": 2.4, "A2": 0.0},
                        rest_logit=-1.4,
                        setpoint=(381.0 / 16.0) / sc,
                        site_logit=sc,
                        total_scale_mM=sc,
                    )
                ),
                expected_act,
            )
            for sc in (7.0, 9.0, 11.0, 13.0, 49.0)
        ),
        (
            parse_spec(
                make_world({"A0": 1e17, "A1": 2.4, "A2": 0.0}, rest_logit=-1e17, setpoint=0.0)
            ),
            1.0 / (1.0 + math.exp(-2.4)),
        ),
        (
            parse_spec(
                make_world({"A0": 1e35, "A1": 2.4, "A2": -1e35}, rest_logit=-1.4, setpoint=0.0)
            ),
            expected_act,
        ),
        (
            parse_spec(
                make_world({"A0": 1e17, "A1": 2.4, "A2": -1e17}, rest_logit=-1.4, setpoint=0.0)
            ),
            expected_act,
        ),
    ):
        m_c = get_model(sp_cancel.model)
        st_c, p_c = m_c.initial_values(sp_cancel)
        n_c = species_reactions.node_amounts(st_c, p_c, xp=np)
        log_c_np, _, _, ok_c_np = species_reactions.evaluate_collective_teams(
            n_c, np.log(n_c), p_c, xp=np, node_mask=p_c.reaction_routed_node_mask
        )
        log_c_j, _, _, ok_c_j = eval_teams_j(
            jnp.asarray(n_c), type(p_c)(*(jnp.asarray(v) for v in p_c))
        )
        assert bool(ok_c_np) and bool(ok_c_j)
        act_c_np = float(np.exp(log_c_np[0, 0]))
        act_c_j = float(np.exp(np.asarray(log_c_j)[0, 0]))
        assert act_c_np == pytest.approx(exp_c_act, rel=1e-14)
        assert act_c_j == pytest.approx(exp_c_act, rel=1e-14)
        assert bits(np.float64(act_c_np)) == bits(np.float64(act_c_j))
    # Cancelling TeamShift sequence (+1e17, 2.4, -1e17) on local shifts (NumPy & compiled JAX).
    raw_sh = make_world({"A0": 0.0, "A1": 0.0, "A2": 0.0}, rest_logit=-1.4, setpoint=0.0)
    raw_sh["model"]["operators"][0]["collective_teams"][0]["teams"][0]["shifts"] = [
        {
            "kind": "linear_fraction",
            "species": sp_k,
            "gain": g_k,
            "scale_mM": 1.0,
            "reference": 0.0,
        }
        for sp_k, g_k in (("A0", 1e17), ("A1", 2.4), ("A2", -1e17))
    ]
    sp_sh = parse_spec(raw_sh)
    m_sh = get_model(sp_sh.model)
    st_sh, p_sh = m_sh.initial_values(sp_sh)
    n_sh = species_reactions.node_amounts(st_sh, p_sh, xp=np)
    log_sh_np, _, _, ok_sh_np = species_reactions.evaluate_collective_teams(
        n_sh, np.log(n_sh), p_sh, xp=np, node_mask=p_sh.reaction_routed_node_mask
    )
    log_sh_j, _, _, ok_sh_j = eval_teams_j(
        jnp.asarray(n_sh), type(p_sh)(*(jnp.asarray(v) for v in p_sh))
    )
    assert bool(ok_sh_np) and bool(ok_sh_j)
    assert float(np.exp(log_sh_np[0, 0])) == pytest.approx(expected_act, rel=1e-14)
    assert float(np.exp(np.asarray(log_sh_j)[0, 0])) == pytest.approx(expected_act, rel=1e-14)
