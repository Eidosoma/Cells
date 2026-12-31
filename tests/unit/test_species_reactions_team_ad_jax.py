"""Tier-2 compiled CPU JAX regression for FR-89 full 5 ms A -> B collective-team
half-step forward-mode (jvp) and reverse-mode (jacrev) AD vs NumPy centered finite differences.

Split out of tests/unit/test_species_reactions.py (Test 27 collective-team half-step AD block).
"""

from types import SimpleNamespace

import numpy as np

from cells.definitions.specs import parse_spec
from cells.operators import species_reactions
from cells.registry.models import get_model
from validation.tissue import species_reactions_fixtures as rfx


def test_fr89_collective_team_halfstep_ad_vs_centered_fd():
    """Full 5 ms A -> B collective-team half-step AD (cell + outside consumed & energy
    magnitude) matches NumPy centered finite differences in both jvp and jacrev."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    # Full 5 ms A -> B collective-team AD (cell + outside) vs centered FD.
    raw_ad = rfx.species_world(
        ("A", "B"),
        nodes=(("ecs_0", 1.0),),
        faces=False,
        dt=0.005,
        end=0.01,
        profile={"A": {"cell_0": 2.0, "ecs_0": 1.8}, "B": {"cell_0": 0.5, "ecs_0": 0.4}},
    )
    raw_ad["model"]["cells"][0]["volume_pL"] = 1.0
    raw_ad["model"]["cells"][0]["initial_amount_fmol"].update({"A": 2.0, "B": 0.5})
    ext_ad = raw_ad["model"]["extracellular"]
    out_ad = next(nd for nd in ext_ad if not nd.get("reservoir", False))
    out_ad_idx = ext_ad.index(out_ad)
    out_ad["volume_pL"] = 1.0
    out_ad["initial_amount_fmol"].update({"A": 1.8, "B": 0.4})
    listed_ad = [
        rfx.species("A", moieties={"m": 1}, mu=1.2),
        rfx.species("B", moieties={"m": 1}, mu=-0.8),
    ]
    rxn_ad_cell = {
        "id": "r_ad_c",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"A": 1},
        "products": {"B": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.5,
        "saturation_mM": {"A": 1.0, "B": 1.0},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t0", "mode": "active"}],
    }
    rxn_ad_out = {
        **rxn_ad_cell,
        "id": "r_ad_o",
        "sites": {"outside": [out_ad["id"]]},
        "max_rate_mM_per_s": 0.4,
    }
    doc_ad = rfx.with_reactions(
        raw_ad,
        listed_ad,
        [rxn_ad_cell, rxn_ad_out],
        [("r_ad_c", None, [(0.0, 1.0)]), ("r_ad_o", None, [(0.0, 1.0)])],
        c0=1.0,
    )
    doc_ad["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_ad",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t0",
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
    sp_ad = parse_spec(doc_ad)
    m_ad = get_model(sp_ad.model)
    op_ad = m_ad.operators[0]
    st_ad, p_ad = m_ad.initial_values(sp_ad)
    st_ad_j = type(st_ad)(*(jnp.asarray(v) for v in st_ad))
    p_ad_j = type(p_ad)(*(jnp.asarray(v) for v in p_ad))
    ad_ids = list(sp_ad.model.species_ids)
    ad_a, ad_b = ad_ids.index("A"), ad_ids.index("B")

    def _ad_step_vec(mult_s):
        ctrl_ad = SimpleNamespace(reaction_multiplier=jnp.array([mult_s, mult_s]))
        ns, _ = op_ad.half_step(st_ad_j, jnp.float64(0.005), ctrl_ad, p_ad_j, xp=jnp)
        return jnp.array(
            [
                ns.reaction_extent_fmol[0],
                -ns.amount_increment[ad_a, 0],
                ns.reaction_produced_fmol[ad_b, 0],
                ns.reaction_consumed_fmol[ad_a, 0],
                ns.reaction_outside_consumed_fmol[ad_a, out_ad_idx],
                ns.reaction_energy_magnitude_pJ[0],
                ns.reaction_outside_energy_magnitude_pJ[out_ad_idx],
            ]
        )

    def _ad_step_np(mult_s):
        ctrl_ad = SimpleNamespace(reaction_multiplier=np.array([mult_s, mult_s], dtype=np.float64))
        ns, _ = op_ad.half_step(st_ad, 0.005, ctrl_ad, p_ad, xp=np)
        return np.array(
            [
                ns.reaction_extent_fmol[0],
                -ns.amount_increment[ad_a, 0],
                ns.reaction_produced_fmol[ad_b, 0],
                ns.reaction_consumed_fmol[ad_a, 0],
                ns.reaction_outside_consumed_fmol[ad_a, out_ad_idx],
                ns.reaction_energy_magnitude_pJ[0],
                ns.reaction_outside_energy_magnitude_pJ[out_ad_idx],
            ],
            dtype=np.float64,
        )

    eps_fd = 1e-6
    ad_fd = (_ad_step_np(1.0 + eps_fd) - _ad_step_np(1.0 - eps_fd)) / (2.0 * eps_fd)
    ad_jf_j, ad_jr_j = jax.jit(
        lambda m: (
            jax.jvp(_ad_step_vec, (m,), (jnp.float64(1.0),))[1],
            jax.jacrev(_ad_step_vec)(m),
        )
    )(jnp.float64(1.0))
    ad_jf, ad_jr = np.asarray(ad_jf_j), np.asarray(ad_jr_j)
    assert np.all(np.abs(ad_fd) > 1e-6)
    assert np.allclose(ad_jf, ad_fd, rtol=1e-8, atol=0.0)
    assert np.allclose(ad_jr, ad_fd, rtol=1e-8, atol=0.0)
    assert np.allclose(ad_jf, ad_jr, rtol=1e-13, atol=0.0)
