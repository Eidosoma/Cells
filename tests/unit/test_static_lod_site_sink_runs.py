"""Compiled full-reduction test for B3 item 2: executable static level-of-detail pair
``cells.operator_representation.site_uptake_saturable_sink@1``
(``cells.operator.site_occupancy@1`` <-> ``cells.operator.scheduled_species_exchange@1``).

Seconds and reason (D224): 56.21 s cold on 1 CPU core under ``scripts/test_tiers.py measure``
(1 XLA compilation under ``imex_ars222``, JAX compilation cache disabled: full static reduction
with zero ``site_*`` leaves, stiff coarse-dt relief, and compiled ``write_snapshot`` /
``load_snapshot`` restart reusing the compiled window executable); tier 2. Split from
``test_static_lod_site_sink_mixed.py`` so each file stays well under the 90 s cold tier-2 cap
while exercising end-to-end compiled execution on ``cells.model.resolved_pump_composite@1``
(docs/STATIC_LOD_CONTRACT_DESIGN.md, D175, D301).
"""

import copy

import jax
import numpy as np

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.runner import (
    _run_segment,
    _WindowExecution,
    timeline,
    validate_checkpoint,
)
from cells.execution.schedule import control_values
from cells.execution.state import initialise
from cells.laws.representations import site_uptake_saturable_sink as site_sink
from cells.operators import site_occupancy as so
from cells.operators import species_exchange as se
from cells.records.io import load_snapshot, write_snapshot
from cells.registry.models import get_model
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


def _single_cell_world(
    *,
    copies=1.2e4,
    sites_per_copy=1,
    alpha=0.5,
    k_on=1e6,
    k_off=1000.0,
    k_int=100.0,
    node_mM=1e-3,
    cell_mM=1e-3,
    dt=0.025,
    end=0.1,
    controls=None,
    observation_times=None,
):
    k_m = (k_off + k_int) / k_on
    theta_qss = node_mM / (k_m + node_mM)
    pop = sfx.population(
        "r0",
        patch="contact_0",
        face="outside",
        copies=copies,
        sites_per_copy=sites_per_copy,
        alpha=alpha,
        k_on=k_on,
        k_off=k_off,
        k_int=k_int,
        theta0=theta_qss,
    )
    obs = observation_times if observation_times is not None else [0.0, end / 2, end]
    return sfx.face_free_sites(
        [pop],
        node_mM=node_mM,
        cell_mM=cell_mM,
        dt=dt,
        end=end,
        controls=controls,
        observation_times=obs,
    )


def _species_row(spec):
    return list(spec.model.species_ids).index(sfx.LIGAND)


def _node_and_cell_amounts(result, *, cell_id="cell_0", ecs_id="ecs_0"):
    model = get_model(result.spec.model)
    _, params = model.initial_values(result.spec)
    row = _species_row(result.spec)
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


def test_full_reduction_zero_site_leaves_stiff_relief_and_snapshot_restart(tmp_path):
    """Full static reduction drops cells.operator.site_occupancy@1 completely (zero site_*
    leaves, D175), compiles and runs cleanly at a coarse dt that the fine SSPRK(3,3) binding
    stage condition refuses (h * L > 0.5), records full-mode epsilon_0 / epsilon_cap in the run
    summary, and restarts bit-for-bit via write_snapshot / load_snapshot across a scheduled
    multiplier change."""
    # Fast binding: k_on=1e6, k_off=1000, k_int=100 -> Lambda_min = 1100 s^-1.
    # At dt = 0.025 s (h = 0.0125 s): h * L_B > 13.75 >> THETA = 0.5 -> fine stage bound refuses.
    # S = 0.5 * 1 * 1.2e4 / 602214076 ~= 9.963e-6 fmol, K_M = 1.1e-3 mM -> eps_cap ~= 0.00906 <= 0.05.
    # Horizon 0.1 s with breakpoint at 0.05 s -> dt_e = 0.05 s -> Lambda_min * dt_e >= 35 >= 10.
    t_change = 0.05
    dt = 0.025
    controls = {
        ("r0", "binding"): [(0.0, 1.0), (t_change, 0.5)],
        ("r0", "internalisation"): [(0.0, 1.0), (t_change, 2.0)],
    }
    stiff_raw = _single_cell_world(
        copies=1.2e4,
        k_on=1e6,
        k_off=1000.0,
        k_int=100.0,
        dt=dt,
        end=0.1,
        controls=controls,
        observation_times=[0.0, t_change, 0.1],
    )
    fine_spec = parse_spec(stiff_raw)
    coarse_spec = parse_spec(_add_representation(stiff_raw, ["r0"]))

    # Real static reduction (D175): zero site_* leaves in state, layout, controls, observations.
    coarse_model = get_model(coarse_spec.model)
    assert cs.operator_laws(coarse_spec.model) == (se.LAW_ID,)
    for fields in (
        coarse_model.STATE_TYPE._fields,
        coarse_model.LAYOUT_TYPE._fields,
        coarse_model.CONTROL_TYPE._fields,
        coarse_model.OBSERVATION_FIELDS,
    ):
        assert not any(name.startswith("site_") for name in fields), fields

    # Fine binding stiffness bound refuses dt = 0.025 s (h * L >> 0.5).
    fine_model = get_model(fine_spec.model)
    f_state, f_params = fine_model.initial_values(fine_spec)
    f_controls = cs.control_values(fine_spec, [0.0])
    f_ctrl0 = type(f_controls)(*(np.asarray(v[0]) for v in f_controls))
    report = so.stage_report(
        type(f_state)(*(np.asarray(v) for v in f_state)),
        f_ctrl0,
        type(f_params)(*(np.asarray(v) for v in f_params)),
        dt,
    )
    assert report["max_hL"] > so.THETA and not report["admitted"]

    # Compiled full-reduced coarse world runs cleanly across the scheduled breakpoint at dt = 0.025 s.
    # Reuse the single compiled window executable across full run and load_snapshot resume so the
    # file stays cleanly in tier 2 (< 90 s cold cap) while verifying bit-for-bit restart.
    grid = timeline(coarse_spec, energy_check=True)
    start_cp = initialise(coarse_spec)
    validate_checkpoint(coarse_spec, start_cp, grid, energy_check=True)
    win_exec = _WindowExecution(coarse_spec, len(grid) - 1)
    result = _run_segment(
        coarse_spec,
        start_cp,
        grid,
        list(coarse_spec.experiment.observation_times),
        window_execution=win_exec,
    )
    n_o, n_c = _node_and_cell_amounts(result)
    assert n_o[-1] < n_o[0] and n_c[-1] > n_c[0]
    assert np.allclose(n_o + n_c, n_o[0] + n_c[0], rtol=1e-12, atol=1e-18)

    rep_summary = _summary(result)["representations"][0]
    assert rep_summary["law"] == site_sink.LAW_ID
    assert rep_summary["mode"] == "full"
    assert 0.0 < rep_summary["epsilon_0"] < rep_summary["epsilon_cap"] <= site_sink.QUALIFIED_MAX_EPSILON

    # Compiled write_snapshot / load_snapshot restart across the scheduled multiplier change
    # is bit-for-bit identical to the uninterrupted compiled run.
    checkpoint = result.checkpoint_at(t_change)
    snap_dir = tmp_path / "lod_checkpoint"
    write_snapshot(snap_dir, result.spec, checkpoint)
    loaded = load_snapshot(snap_dir)
    assert loaded.spec == coarse_spec
    loaded_grid = timeline(loaded.spec, energy_check=True)
    validate_checkpoint(loaded.spec, loaded.checkpoint, loaded_grid, energy_check=True)
    tail_times = loaded_grid[loaded.checkpoint.step_index :]
    # Verify loaded.spec builds identical lowered controls and parameters before stepping.
    for a, b in zip(
        control_values(loaded.spec, tail_times[:-1]),
        control_values(coarse_spec, tail_times[:-1]),
        strict=True,
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(
        coarse_model.parameters(loaded.spec, loaded.checkpoint.layout),
        coarse_model.parameters(coarse_spec, checkpoint.layout),
        strict=True,
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    tail_obs = [t for t in loaded.spec.experiment.observation_times if t >= loaded.checkpoint.time]
    again = _run_segment(
        coarse_spec,
        loaded.checkpoint,
        tail_times,
        tail_obs,
        window_execution=win_exec,
    )
    for a, b in zip(again.history, result.history, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b)[checkpoint.step_index :])
