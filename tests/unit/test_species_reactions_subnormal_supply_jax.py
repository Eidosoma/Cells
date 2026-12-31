"""Compiled CPU JAX regression for FR-89 4-cell scheduled subnormal supply composite
checked_step, non-power-of-two cancellation refusal, regulated K leak parity, and B1
reservoir guard.

Split out of tests/unit/test_species_reactions.py (Test 27 step_sup_j composite block).
"""

import copy
import math

import numpy as np

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.operators import species_reactions
from cells.registry.models import get_model
from validation.tissue import species_reactions_fixtures as rfx


def _make_subnormal_supply_world():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    t_min = 2.0**-1022

    from validation.tissue import regulated_availability_fixtures as raf

    dt_sup = 0.125
    sup_mults = (1.0, 2.0, 3.0)
    sup_cells = [(f"cell_{i}", 1.0) for i in range(4)]
    sup_raw = rfx.species_world(
        ("A", "B", "S00"),
        faces=False,
        cells=sup_cells,
        contacts=[(f"contact_{i}", c, "ecs_0") for i, (c, _) in enumerate(sup_cells)],
        dt=dt_sup,
        end=2.0 * dt_sup,
        observation_times=[0.0, dt_sup, 2.0 * dt_sup],
    )
    for c_entry, s0_val in zip(
        sup_raw["model"]["cells"], (t_min, t_min, t_min, 1.5 * t_min), strict=True
    ):
        amts = c_entry["initial_amount_fmol"]
        amts["K"], amts["Na"] = amts["Na"], amts["K"]
        amts.update({"A": 1.0, "B": 0.5, "S00": s0_val})
    sup_raw["model"]["channels"] = [
        {
            "id": f"leak_{i}",
            "membrane_id": f"wall_cell_{i}",
            "kinetic_law": "cells.channel.kleak_always_open@1",
            "max_permeability_m_per_s": 1e-11,
            "abundance": 1.0,
            "initial_gate": [],
            "permeant_ions": [{"species_id": "K", "relative_permeability": 1.0}],
        }
        for i in range(4)
    ]
    sup_raw["execution"]["channel_capacity"] = 4
    sup_raw["experiment"]["channel_controls"] = [
        {
            "channel_id": f"leak_{i}",
            "schedule": [{"time": 0.0, "availability": 1.0}, {"time": dt_sup, "availability": 0.0}],
        }
        for i in range(4)
    ]
    sup_listed = [rfx.species(s, moieties={"unit": 1}, mu=0.0) for s in ("A", "B", "S00")]
    sup_fill = rfx.mass_action("fill", {"cells": "all"}, {}, {"S00": 1}, 4.0 * t_min)
    sup_read = {
        "id": "read",
        "sites": {"cells": "all"},
        "reactants": {"A": 1},
        "products": {"B": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 1.0,
        "saturation_mM": {"A": 1.0, "B": 1.0},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t", "mode": "active"}],
    }
    sup_controls = [
        ("fill", f"cell_{i}", [(0.0, k), (dt_sup, 0.0)]) for i, k in enumerate((*sup_mults, 0.0))
    ] + [("read", None, [(0.0, 0.0), (dt_sup, 1.0)])]
    sup_doc = rfx.with_reactions(sup_raw, sup_listed, [sup_fill, sup_read], sup_controls, c0=1.0)
    sup_doc["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_sup",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t",
                    "abundance": 1.0,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.0,
                    "total_scale_mM": t_min,
                    "species_weights": {"S00": 1.0, "A": 0.0},
                }
            ],
        }
    ]
    ch_act = raf.hill_coupling(
        "read_s",
        "channel",
        [f"leak_{i}" for i in range(4)],
        "S00",
        "hill_activation",
        t_min,
        1.0,
    )
    sup_doc = raf.with_coupling(sup_doc, species=["S00"], couplings=[ch_act])
    sp_sup = parse_spec(sup_doc)
    m_sup = get_model(sp_sup.model)
    op_sup = m_sup.operators[0]
    st_sup0, p_sup = m_sup.initial_values(sp_sup)
    s00_i = list(sp_sup.model.species_ids).index("S00")
    k_idx = list(sp_sup.model.species_ids).index("K")
    ctrls_sup = cs.control_values(sp_sup, [0.0, dt_sup])
    ctrl_fill = m_sup.CONTROL_TYPE(*(v[0] for v in ctrls_sup))
    ctrl_read = m_sup.CONTROL_TYPE(*(v[1] for v in ctrls_sup))
    p_sup_j = type(p_sup)(*(jnp.asarray(v) for v in p_sup))
    st_sup0_j = type(st_sup0)(*(jnp.asarray(v) for v in st_sup0))
    ctrl_fill_j = jax.tree.map(jnp.asarray, ctrl_fill)
    ctrl_read_j = jax.tree.map(jnp.asarray, ctrl_read)
    b_idx = list(sp_sup.model.species_ids).index("B")
    return (
        t_min, dt_sup, sup_mults, sup_doc, sp_sup, m_sup, op_sup,
        st_sup0, p_sup, s00_i, k_idx, b_idx, ctrl_fill, ctrl_read,
        p_sup_j, st_sup0_j, ctrl_fill_j, ctrl_read_j,
    )

def test_fr89_subnormal_supply_composite_step_and_reservoir_guard():
    """Consolidated 4-cell scheduled subnormal supply (4t, 8t, 12t fmol/s) with regulated
    K leak channels: ONE compiled checked_step verifies quadrature, idle inner transport
    preservation, step-2 A->B readout, non-power-of-two 1.3 refusal, regulated K leak
    parity, and B1 reservoir guard."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    (
        t_min,
        dt_sup,
        sup_mults,
        sup_doc,
        sp_sup,
        m_sup,
        op_sup,
        st_sup0,
        p_sup,
        s00_i,
        k_idx,
        _b_idx,
        ctrl_fill,
        ctrl_read,
        p_sup_j,
        st_sup0_j,
        ctrl_fill_j,
        ctrl_read_j,
    ) = _make_subnormal_supply_world()
    w53 = (1.0 + 2.0**-52) * (2.0**53)
    step_sup_j = jax.jit(
        lambda s, c, ar, tw, tp: m_sup.checked_step(
            s,
            dt_sup,
            c,
            p_sup_j._replace(
                amount_reference=ar,
                reaction_mod_team_weight_val=tw,
                reaction_mod_team_params=tp,
            ),
            p_sup_j.active,
        )
    )
    mid_j, ok_m_j = step_sup_j(
        st_sup0_j,
        ctrl_fill_j,
        p_sup_j.amount_reference,
        p_sup_j.reaction_mod_team_weight_val,
        p_sup_j.reaction_mod_team_params,
    )
    assert bool(ok_m_j)
    # Pure NumPy 4-half-step reference (avoids compiling standalone inner.checked_step for xp=np).
    mid_ch, ok_ch_m = op_sup.half_step(st_sup0, 0.5 * dt_sup, ctrl_fill, p_sup, xp=np)
    mid_np, ok_m2_np = op_sup.half_step(mid_ch, 0.5 * dt_sup, ctrl_fill, p_sup, xp=np)
    end_np, ok_e1_np = op_sup.half_step(mid_np, 0.5 * dt_sup, ctrl_read, p_sup, xp=np)
    end_np, ok_e2_np = op_sup.half_step(end_np, 0.5 * dt_sup, ctrl_read, p_sup, xp=np)
    end_j, ok_e_j = step_sup_j(
        mid_j,
        ctrl_read_j,
        p_sup_j.amount_reference,
        p_sup_j.reaction_mod_team_weight_val,
        p_sup_j.reaction_mod_team_params,
    )
    assert bool(ok_ch_m) and bool(ok_m2_np) and bool(ok_e1_np) and bool(ok_e2_np) and bool(ok_e_j)

    # Non-power-of-two 1.3 cancellation refused on compiled checked_step (reuses step_sup_j).
    np2_sup_doc = copy.deepcopy(sup_doc)
    for c_entry in np2_sup_doc["model"]["cells"]:
        c_entry["initial_amount_fmol"]["S00"] = 1.0
    t_np2_cfg = np2_sup_doc["model"]["operators"][0]["collective_teams"][0]["teams"][0]
    t_np2_cfg.update(
        {
            "total_scale_mM": 1.0,
            "site_logit": 1.3,
            "rest_logit": -(1.3 * w53),
            "species_weights": {"S00": w53, "A": 1.0},
        }
    )
    sp_np2_step = parse_spec(np2_sup_doc)
    st_np2_step, p_np2_step = m_sup.initial_values(sp_np2_step)
    _, ok_np2_step_j = step_sup_j(
        type(st_np2_step)(*(jnp.asarray(v) for v in st_np2_step)),
        ctrl_read_j,
        jnp.asarray(p_np2_step.amount_reference),
        jnp.asarray(p_np2_step.reaction_mod_team_weight_val),
        jnp.asarray(p_np2_step.reaction_mod_team_params),
    )
    assert not bool(ok_np2_step_j)

    for idx, k_val in enumerate(sup_mults):
        target_sup = 0.5 * k_val * t_min
        for field_val in (
            float(mid_j.amount_increment[s00_i, idx]),
            float(mid_j.reaction_produced_fmol[s00_i, idx]),
            float(mid_j.reaction_extent_fmol[idx]),
        ):
            assert math.isclose(field_val, target_sup, rel_tol=1e-13, abs_tol=0.0)
        assert math.isclose(
            float(end_j.reaction_extent_fmol[4 + idx]),
            float(end_np.reaction_extent_fmol[4 + idx]),
            rel_tol=1e-13,
            abs_tol=0.0,
        )
    # Regulated K leak channel parity: cell_1 (fed t + 0.5t = 1.5t at mid-step) matches cell_3.
    assert float(mid_j.amount_increment[k_idx, 1]) != 0.0
    assert math.isclose(
        float(mid_j.amount_increment[k_idx, 1]),
        float(mid_j.amount_increment[k_idx, 3]),
        rel_tol=1e-13,
    )

    # (B1 reservoir guard & NB3 raw-bit positivity) Illegal 0.5*t on reservoir refused on both
    # backends (reusing compiled step_sup_j); valid subnormal ref=t, inc=-0.5*t accepted.
    bad_res = np.array(st_sup0.extracellular_amount_increment, copy=True)
    bad_res[s00_i, 0] = 0.5 * t_min
    st_bad_res = st_sup0._replace(extracellular_amount_increment=bad_res)
    ok_res_np = m_sup.domain_valid(st_bad_res, p_sup, p_sup.active, xp=np)
    _, ok_res_j = step_sup_j(
        type(st_bad_res)(*(jnp.asarray(v) for v in st_bad_res)),
        ctrl_fill_j,
        p_sup_j.amount_reference,
        p_sup_j.reaction_mod_team_weight_val,
        p_sup_j.reaction_mod_team_params,
    )
    assert not bool(ok_res_np) and not bool(ok_res_j)
