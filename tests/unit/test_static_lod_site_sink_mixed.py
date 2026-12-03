"""Compiled mixed-detail test for B3 item 2: executable static level-of-detail pair
``cells.operator_representation.site_uptake_saturable_sink@1``
(``cells.operator.site_occupancy@1`` <-> ``cells.operator.scheduled_species_exchange@1``).

Seconds and reason (D224): 55.44 s cold on 1 CPU core under ``scripts/test_tiers.py measure``
(1 XLA compilation under ``imex_ars222``, JAX compilation cache disabled: static mixed-detail
two-pair fine-vs-coarse world verifying free-ligand agreement within ``2.0 * epsilon_cap``,
conservation, summary metrics, D148 static absence, and always-on ``REPRESENTATION_CONFLICT``
refusal); tier 2. Split from ``test_static_lod_site_sink_runs.py`` so each file stays well under
the 90 s cold tier-2 cap (docs/STATIC_LOD_CONTRACT_DESIGN.md, D175, D301).
"""

import copy

import jax
import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.runner import run
from cells.laws.representations import site_uptake_saturable_sink as site_sink
from cells.operators import site_occupancy as so
from cells.operators import species_exchange as se
from cells.registry.models import get_model
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import site_occupancy_fixtures as sfx

jax.config.update("jax_enable_x64", True)


def _add_representation(raw, populations, *, max_epsilon=0.05, min_relax=10.0):
    out = copy.deepcopy(raw)
    out["model"]["representations"] = [
        {
            "law": site_sink.LAW_ID,
            "populations": list(populations),
            "envelope": {
                "max_epsilon": max_epsilon,
                "min_horizon_relaxations": min_relax,
                "provenance": "Segel-Slemrod QSS envelope (SITE_OCCUPANCY_DESIGN A.5)",
            },
        }
    ]
    return out


def _node_and_cell_amounts(result, *, cell_id="cell_0", ecs_id="ecs_0"):
    model = get_model(result.spec.model)
    _, params = model.initial_values(result.spec)
    row = list(result.spec.model.species_ids).index(sfx.LIGAND)
    m = result.spec.model
    cell_idx = [c.id for c in m.cells].index(cell_id)
    ecs_idx = [o.id for o in m.extracellular].index(ecs_id)
    n_c = np.asarray(params.amount_reference)[row, cell_idx] + np.asarray(
        result.history.amount_increment
    )[:, row, cell_idx]
    n_o = np.asarray(params.extracellular_amount_reference)[row, ecs_idx] + np.asarray(
        result.history.extracellular_amount_increment
    )[:, row, ecs_idx]
    return n_o, n_c


def _summary(result):
    return get_model(result.spec.model).summarize(
        result.history, result.diagnostics, result.spec
    )


def test_fine_vs_coarse_agreement_mixed_detail_and_dual_writer_refusal():
    """Compiled static mixed-detail world with two disjoint cell-node pairs:
    pair 0 (cell_0/contact_0/ecs_0) runs detailed cells.operator.site_occupancy@1 while
    pair 1 (cell_1/contact_1/ecs_1) is statically lowered via model.representations to
    cells.operator.scheduled_species_exchange@1. Verifies fine-vs-coarse free-ligand agreement
    within 2.0 * epsilon_cap, conservation, summary metrics, and always-on REPRESENTATION_CONFLICT."""
    # S = 0.5 * 2.4e5 / 602214076 ~= 1.993e-4 fmol, K_M = 120 / 2e4 = 6e-3 mM -> eps_cap ~= 0.0332.
    # Lambda_min = 120 s^-1, end = 0.1 s -> Lambda_min * T = 12 >= 10; h * L_B ~= 0.35 <= 0.5.
    base = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0), ("ecs_1", 1.0)),
        contacts=(("contact_0", "cell_0", "ecs_0"), ("contact_1", "cell_1", "ecs_1")),
        faces=(),
        dt=5e-3,
        end=0.1,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM=dict(cell_0=1e-3, cell_1=1e-3, ecs_0=1e-3, ecs_1=1e-3),
        observation_times=[0.0, 0.05, 0.1],
    )
    k_m = (60.0 + 60.0) / 2e4
    theta_qss = 1e-3 / (k_m + 1e-3)
    mixed_raw = sfx.with_site_occupancy(
        base,
        [
            sfx.population(
                "r_fine",
                patch="contact_0",
                copies=2.4e5,
                k_on=2e4,
                k_off=60.0,
                k_int=60.0,
                theta0=theta_qss,
            ),
            sfx.population(
                "r_coarse",
                patch="contact_1",
                copies=2.4e5,
                k_on=2e4,
                k_off=60.0,
                k_int=60.0,
                theta0=theta_qss,
            ),
        ],
    )
    # D148 static absence on non-opt-in world.
    plain_spec = parse_spec(mixed_raw)
    assert plain_spec.model.representations == ()
    assert "representations" not in plain_spec.to_dict()["model"]

    mixed_spec = parse_spec(_add_representation(mixed_raw, ["r_coarse"]))
    assert cs.operator_laws(mixed_spec.model) == (so.LAW_ID, se.LAW_ID)
    res = run(mixed_spec)

    # Site axis has only the 1 unreduced population; exchange axis has the 1 lowered route.
    assert np.asarray(res.history.site_internalised_fmol).shape[-1] == 1
    assert np.asarray(res.history.exchange_moved_fmol).shape[-1] == 1
    rep_summary = _summary(res)["representations"][0]
    assert rep_summary["law"] == site_sink.LAW_ID
    assert rep_summary["mode"] == "mixed"
    eps_cap = rep_summary["epsilon_cap"]
    eps_0 = rep_summary["epsilon_0"]
    assert 0.0 < eps_0 < eps_cap <= site_sink.QUALIFIED_MAX_EPSILON

    # Pair 0 (fine) vs Pair 1 (coarse) free-ligand agreement within 2.0 * epsilon_cap.
    n_o_fine, n_c_fine = _node_and_cell_amounts(res, cell_id="cell_0", ecs_id="ecs_0")
    n_o_coarse, n_c_coarse = _node_and_cell_amounts(res, cell_id="cell_1", ecs_id="ecs_1")
    n_o_0 = n_o_fine[0]
    assert float(np.max(np.abs(n_o_coarse - n_o_fine)) / n_o_0) <= 2.0 * eps_cap
    assert float(np.max(np.abs(n_c_coarse - n_c_fine)) / n_o_0) <= 2.0 * eps_cap
    # Non-trivial uptake occurred (> 5% of initial outside pool).
    assert (n_o_0 - n_o_coarse[-1]) / n_o_0 > 0.05
    # Exact closed-pair free-ligand conservation on the reduced pair.
    coarse_total = n_o_coarse + n_c_coarse
    assert np.allclose(coarse_total, coarse_total[0], rtol=1e-12, atol=1e-18)

    # Always-on REPRESENTATION_CONFLICT: adding an explicit saturable import on contact_0 refuses.
    dual = copy.deepcopy(mixed_raw)
    dual["model"]["operators"].append(
        dict(
            law=se.LAW_ID,
            species=fx.identity(),
            routes=[
                dict(
                    id="dup0",
                    species=fx.SPECIES,
                    patch="contact_0",
                    direction="import",
                    law="saturable",
                )
            ],
            templates=[],
        )
    )
    dual["experiment"]["exchange_controls"] = [
        dict(
            route_id="dup0",
            carrier_id="cell_0",
            schedule=[dict(time=0.0, rate=1.0, saturation_mM=1e-3)],
        )
    ]
    with pytest.raises(ConfigError, match="REPRESENTATION_CONFLICT"):
        parse_spec(dual)
