"""Tier-2 test: exchange's current-area read (D191) compiled, beside membrane state (FR-7 item 3).

The only compiled coverage of D191's first production current-value read at stage split
(cells.operator.scheduled_species_exchange@1 reading membrane_area through the composite's reader view; the lead's
rulings of 20 November 2026). The host-only checks are in test_cell_owned_compartments.py (the
viewed half-step bitwise the declared-area one, and a doubled area doubling the rate constant); this
file runs the traced program: FR-7's U2 world in miniature (validation/fr7/unit_turnover_fixtures:
the unit producer on kir_0, cells.operator.species_regulated_availability@2 routing a template onto its assembly
rate, a compartment of the cell holding template, and an exchange import releasing it), 300 steps
of 1 ms through the windowed runner. Every step is checked by the runner; exchange is the
composition's one view reader; and the compartment's template follows n0 exp(-kappa t), which the
import's rate constant sets from the area it reads (the declared one, bit for bit, since nothing
writes the areas).

Its cost and reason (D224): about 30 s on one CPU, almost all of it the compile (28.8 s on the timed
lane, 42 s as a workspace probe on a loaded light CPU); the reason is above.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.windows import WindowPolicy, iter_windows
from cells.registry.models import get_model
from validation.fr7 import unit_turnover_fixtures as ufx

KAPPA = 0.5  # 1/s: the release's rate constant out of the compartment, synthetic.
END, EVERY = 0.3, 0.01  # s: 300 steps, observed every 10 steps.


def world():
    obs = [round(EVERY * k, 9) for k in range(int(round(END / EVERY)) + 1)]
    raw = ufx.with_producer(
        ufx.cell(end=END, observation_times=obs),
        [ufx.route("kir_units", "kir_0")],
        {"kir_units": [(0.0, 0.02, 0.01)]},
    )
    raw = ufx.with_compartment(ufx.with_template_route(raw), amounts_fmol={ufx.TEMPLATE: 1e-5})
    return ufx.with_release(raw, [(0.0, ufx.release_velocity(KAPPA))])


def test_the_compiled_import_reads_the_area_through_the_view():
    spec = parse_spec(world())
    model = get_model(spec.model)
    assert [op.LAW_ID for op in model.view_readers] == [
        "cells.operator.scheduled_species_exchange@1"
    ]
    _, p = model.initial_values(spec)
    species = list(spec.model.species_ids).index(ufx.TEMPLATE)
    node = [o.id for o in spec.model.extracellular].index(ufx.NODE)
    n0 = float(np.asarray(p.extracellular_amount_reference)[species, node])
    dt = spec.execution.dt
    wanted = {int(round(float(t) / dt)) for t in spec.experiment.observation_times}
    seen = set()  # Adjacent windows share one endpoint (EventGrid.windows): count steps, not rows.
    for window in iter_windows(spec, WindowPolicy(window_steps=100, recording="observations")):
        for i, _ in enumerate(np.asarray(window.times)):
            k = window.start_step + i
            if k not in wanted:
                continue
            increment = np.asarray(window.history.extracellular_amount_increment)[i]
            n = n0 + float(increment[species, node])
            exact = n0 * np.exp(-KAPPA * k * dt)
            assert abs(n - exact) <= 1e-12 * exact, (k, n, exact)
            seen.add(k)
    assert seen == wanted


# ------------------------------------------------------------------ FR-84 compiled end-to-end continuum field runs


def _fr84_single_port_world(
    *,
    c_cell,
    v_cell,
    c_grid_init,
    perm_a,
    perm_b=0.0,
    dt=0.01,
    end=0.10,
    k_exch=5,
    diffusivity=5e-12,
    init_pos=(0.8e-6, 1.0e-6, 0.5e-6),
    waypoints=None,
    obs_times=None,
):
    """Single-port 2-route template with fixed compiled shape (grid (2,2,1), trilinear, 2 passive routes)
    so zero-uptake, deep depletion stationary/moving, secretion, and shared-stock 2-route reuse ONE compile."""
    from cells.kinds import passive_routes
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from validation.tissue import secreted_species_fixtures as fx

    grid_shape = (2, 2, 1)
    spacing_m = (1e-6, 1e-6, 1e-6)
    nx, ny, nz = grid_shape
    dx, dy, dz = spacing_m
    v_vox = 1e15 * dx * dy * dz  # 1e-3 pL
    low = (0.0, 0.0, 0.0)
    boundaries = {
        "x_low": {"kind": "periodic"},
        "x_high": {"kind": "periodic"},
        "y_low": {"kind": "periodic"},
        "y_high": {"kind": "periodic"},
        "z_low": {"kind": "neumann"},
        "z_high": {"kind": "neumann"},
    }
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dy
    zs = (np.arange(nz) + 0.5) * dz
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    c_arr = (
        c_grid_init["base_mM"]
        + c_grid_init["gradient_mM_per_m"][0] * X
        + c_grid_init["gradient_mM_per_m"][1] * Y
        + c_grid_init["gradient_mM_per_m"][2] * Z
    )
    fp_kind = cg.FOOTPRINT_NAMES["trilinear"]
    idx, w = cg.compute_stencils(
        np.asarray([init_pos], dtype=np.float64),
        np.asarray(low, dtype=np.float64),
        np.asarray(spacing_m, dtype=np.float64),
        grid_shape,
        np.asarray([True, True, False]),
        np.asarray([fp_kind], dtype=np.int64),
        np.asarray([0.0], dtype=np.float64),
        cg.FOOTPRINT_SIZES[fp_kind],
        xp=np,
    )
    c0_sample = float(cg.sample_ports(c_arr[None, ...] * v_vox, idx, w, xp=np)[0, 0] / v_vox)
    n_steps = int(round(end / dt))
    if obs_times is None:
        obs_times = [round(i * dt, 10) for i in range(n_steps + 1)]
    return {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                {"id": "Na", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "K", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "Cl", "valence": -1, "standard_mu_RT": 0.0},
                {"id": "S", "valence": 0, "standard_mu_RT": 0.0},
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": v_cell,
                    "initial_amount_fmol": {
                        "Na": 10.0 * v_cell,
                        "K": 140.0 * v_cell,
                        "Cl": 150.0 * v_cell,
                        "S": c_cell * v_cell,
                    },
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_0",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {
                        "Na": 145.0 * v_vox,
                        "K": 5.0 * v_vox,
                        "Cl": 150.0 * v_vox,
                        "S": c0_sample * v_vox,
                    },
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                }
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_0",
            },
            "membranes": [
                {
                    "id": "mem_0",
                    "inside": "cell_0",
                    "outside": "port_0",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "s_route_a",
                    "patch": "mem_0",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": perm_a,
                },
                {
                    "id": "s_route_b",
                    "patch": "mem_0",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": perm_b,
                },
            ],
            "operators": [
                {
                    "law": cfe.LAW_ID,
                    "grid": {
                        "shape": list(grid_shape),
                        "low_m": list(low),
                        "spacing_m": list(spacing_m),
                        "boundaries": boundaries,
                    },
                    "species": [
                        {
                            "id": "S",
                            "diffusivity_m2_per_s": diffusivity,
                            "initial": c_grid_init,
                            "catalogue": None,
                            "evidence": None,
                        }
                    ],
                    "ports": [
                        {
                            "id": "p0",
                            "outside_node": "port_0",
                            "footprint": {"law": "trilinear"},
                            "exchange_interval_steps": k_exch,
                            "initial_position_m": list(init_pos),
                        }
                    ],
                }
            ],
        },
        "experiment": {
            "end_time": end,
            "observation_times": obs_times,
            "membrane_controls": [
                {"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            cfe.TRAJECTORIES_KEY: {} if waypoints is None else {"p0": waypoints},
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": n_steps + 4,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
        },
    }


def _verify_continuum_ledgers_and_audit(result, *, check_audit=True):
    spec = result.spec
    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    rows = [
        model.STATE_TYPE(*(np.asarray(v)[i] for v in result.history))
        for i in range(len(result.times))
    ]
    for row in rows:
        b = model.balances(row, p)
        assert abs(float(b["energy"])) < 1e-12
        assert abs(float(b["field_grid_energy"])) < 1e-12
        assert float(np.max(np.abs(b["field_material"]))) < 1e-13
        assert float(np.max(np.abs(b["field_debit_sync"]))) < 1e-13
    if check_audit:
        k_exch = int(p.field_exchange_interval_steps)
        v_vox = float(p.field_voxel_volume_pL)
        for m_idx in range(0, len(rows) - k_exch, k_exch):
            row_start = rows[m_idx]
            row_end = rows[m_idx + k_exch]
            assert abs(float(row_end.field_interval_sample_time_s[0]) - float(result.times[m_idx])) <= 1e-15
            voxels = np.asarray(row_end.field_anchored_voxels)
            weights = np.asarray(row_end.field_anchored_weights)
            raw_grid = np.asarray(row_start.field_amount_fmol)
            for s_i in range(raw_grid.shape[0]):
                flat = raw_grid[s_i].ravel()
                for p_i in range(voxels.shape[0]):
                    c_hat = float(np.sum(weights[p_i] * flat[voxels[p_i]]) / v_vox)
                    c_rec = float(row_end.field_sampled_concentration_mM[s_i, p_i])
                    assert abs(c_hat - c_rec) / c_hat < 1e-14
    return rows


def test_continuum_field_exchange_single_port_conservation_depletion_secretion_shared_and_audit(
    tmp_path, monkeypatch
):
    """FR-84 compiled end-to-end single-port suite (one shared XLA compile, ~25 s cold on 1 core):
    (1) zero-uptake translation across periodic seams with exact 0.0 voxel drift, (2) deep depletion
    to c/c_0 <= 1e-4 stationary & moving with < 1e-12 pJ energy closure on both mid-interval and
    boundary steps, (3) secretion with Q_stencil > 0, (4) shared-stock two-route debit-once sync,
    (5) raw-voxel audit reconstruction (< 1e-14 rel) & planted maintained-bath rejection, and
    (6) run_view metadata write & validation."""
    from cells.execution.runner import run
    from cells.operators import continuum_field_exchange as cfe
    from cells.records import run_view
    from cells.records.io import write_run

    grad = {"form": "linear_gradient", "base_mM": 0.2, "gradient_mM_per_m": [2e5, 1e5, 0.0]}

    # 1. Zero-uptake moving across periodic seams -> exact IEEE-754 0.0 voxel drift
    res_zero = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=1.0,
                v_cell=1.0,
                c_grid_init=grad,
                perm_a=0.0,
                dt=0.01,
                end=0.10,
                k_exch=5,
                diffusivity=0.0,
                init_pos=(0.0, 0.0, 0.5e-6),
                waypoints=[
                    {"time": 0.0, "position_m": [0.0, 0.0, 0.5e-6]},
                    {"time": 0.10, "position_m": [2.0e-6, 2.0e-6, 0.5e-6]},
                ],
            )
        )
    )
    rows_zero = _verify_continuum_ledgers_and_audit(res_zero)
    assert np.array_equal(rows_zero[0].field_amount_fmol, rows_zero[-1].field_amount_fmol)
    assert float(rows_zero[-1].field_stencil_dissipated_energy_pJ[0]) == 0.0
    assert float(rows_zero[-1].field_diff_dissipated_energy_pJ[0]) == 0.0

    # 2a. Deep depletion stationary (c/c_0 <= 1e-4, K_exch = 5 -> checks mid-interval & boundary rows)
    res_stat = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=1e-7,
                v_cell=500.0,
                c_grid_init=grad,
                perm_a=1e-7,
                dt=0.01,
                end=5.00,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.8e-6, 1.0e-6, 0.5e-6),
            )
        )
    )
    rows_stat = _verify_continuum_ledgers_and_audit(res_stat)
    c0_stat = float(rows_stat[0].field_sampled_concentration_mM[0, 0])
    c_end_stat = float(rows_stat[-1].field_post_exchange_concentration_mM[0, 0])
    assert c_end_stat / c0_stat <= 1e-4
    assert float(rows_stat[-1].field_stencil_dissipated_energy_pJ[0]) > 0.0
    assert float(rows_stat[-1].field_diff_dissipated_energy_pJ[0]) > 0.0

    # 2b. Deep depletion moving (c/c_0 <= 1e-4) + independent audit + planted maintained-bath rejection
    res_mov = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=1e-7,
                v_cell=500.0,
                c_grid_init=grad,
                perm_a=1e-7,
                dt=0.01,
                end=5.00,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.2e-6, 0.4e-6, 0.5e-6),
                waypoints=[
                    {"time": 0.0, "position_m": [0.2e-6, 0.4e-6, 0.5e-6]},
                    {"time": 2.50, "position_m": [1.3e-6, 1.4e-6, 0.5e-6]},
                    {"time": 5.00, "position_m": [1.9e-6, 1.8e-6, 0.5e-6]},
                ],
            )
        )
    )
    rows_mov = _verify_continuum_ledgers_and_audit(res_mov)
    c0_mov = float(rows_mov[0].field_sampled_concentration_mM[0, 0])
    c_end_mov = float(rows_mov[-1].field_post_exchange_concentration_mM[0, 0])
    assert c_end_mov / c0_mov <= 1e-4
    assert float(rows_mov[-1].field_stencil_dissipated_energy_pJ[0]) > 0.0
    assert float(rows_mov[-1].field_diff_dissipated_energy_pJ[0]) > 0.0
    # Planted maintained-bath substitution at final interval: holding constant c0_mov triggers > 99% mismatch
    v_vox = 1e-3
    row_pre = rows_mov[-6]
    row_fin = rows_mov[-1]
    c_hat_fin = float(
        np.sum(
            np.asarray(row_fin.field_anchored_weights)[0]
            * np.asarray(row_pre.field_amount_fmol)[0].ravel()[np.asarray(row_fin.field_anchored_voxels)[0]]
        )
        / v_vox
    )
    assert abs(c_hat_fin - c0_mov) / c_hat_fin > 0.50

    # 3. Secretion (efflux from cell into gradient grid -> Q_stencil > 0 & < 1e-12 pJ closure)
    res_sec = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=20.0,
                v_cell=1.0,
                c_grid_init=grad,
                perm_a=2e-8,
                dt=0.01,
                end=0.10,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.9e-6, 0.8e-6, 0.5e-6),
            )
        )
    )
    rows_sec = _verify_continuum_ledgers_and_audit(res_sec)
    assert float(rows_sec[-1].field_debited_fmol[0, 0]) < -1e-4
    assert float(rows_sec[-1].field_stencil_dissipated_energy_pJ[0]) > 0.0
    assert float(rows_sec[-1].field_diff_dissipated_energy_pJ[0]) > 0.0

    # 4. Shared-stock multi-route port: two passive routes sharing port_0 debit the grid once
    res_shared = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=0.05,
                v_cell=1.0,
                c_grid_init=grad,
                perm_a=3e-8,
                perm_b=2e-8,
                dt=0.01,
                end=0.10,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.8e-6, 0.9e-6, 0.5e-6),
            )
        )
    )
    rows_sh = _verify_continuum_ledgers_and_audit(res_shared)
    # Sum of both routes' passive_transferred equals grid debited amount (plus staging residual)
    s_idx = list(res_shared.spec.model.species_ids).index("S")
    transferred = float(np.sum(np.asarray(rows_sh[-1].passive_transferred)[s_idx]))
    debited = float(rows_sh[-1].field_debited_fmol[0, 0])
    assert transferred > 0.0 and abs(transferred - debited) <= 1e-13

    # 5. run_view write + validate for continuum_field_exchange@1
    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
    write_run(tmp_path / "fr84_view", res_zero, view=run_view.Request({"label": "fr84"}))
    view = (tmp_path / "fr84_view" / "view.json").read_text()
    assert cfe.LAW_ID in view and "continuum_field" in view


def test_continuum_field_exchange_distinct_ports_preserve_opposing_dissipation_heat():
    """FR-84 Invariant 2 Case B (one compiled 2-port shape, ~20 s cold on 1 core): a polarized cell
    at c_c = 5.5 mM facing two distinct physical ports (10 mM vs 1 mM) has net flux J_net ~ 0 while
    retaining macroscopic opposing-port dissipation heat Q_true > 0 matching the analytical rate."""
    import math

    from cells.execution.runner import run
    from cells.kinds import passive_routes
    from cells.laws.electrochemistry import R
    from cells.operators import continuum_field_exchange as cfe
    from validation.tissue import secreted_species_fixtures as fx

    nx, dx = 8, 10e-6
    v_vox = 1e15 * dx**3  # 1.0 pL
    c_grid = [10.0, 10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0]
    raw = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                {"id": "Na", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "K", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "Cl", "valence": -1, "standard_mu_RT": 0.0},
                {"id": "S", "valence": 0, "standard_mu_RT": 0.0},
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 5.5},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_hi",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {"Na": 145.0, "K": 5.0, "Cl": 150.0, "S": 10.0 * v_vox},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
                {
                    "id": "port_lo",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {"Na": 145.0, "K": 5.0, "Cl": 150.0, "S": 1.0 * v_vox},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_hi",
            },
            "membranes": [
                {
                    "id": "mem_hi",
                    "inside": "cell_0",
                    "outside": "port_hi",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
                {
                    "id": "mem_lo",
                    "inside": "cell_0",
                    "outside": "port_lo",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "r_hi",
                    "patch": "mem_hi",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 1e-8,  # kappa = 1e-3 pL/s
                },
                {
                    "id": "r_lo",
                    "patch": "mem_lo",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 1e-8,
                },
            ],
            "operators": [
                {
                    "law": cfe.LAW_ID,
                    "grid": {
                        "shape": [nx, 1, 1],
                        "low_m": [0.0, 0.0, 0.0],
                        "spacing_m": [dx, dx, dx],
                        "boundaries": {
                            "x_low": {"kind": "neumann"},
                            "x_high": {"kind": "neumann"},
                            "y_low": {"kind": "neumann"},
                            "y_high": {"kind": "neumann"},
                            "z_low": {"kind": "neumann"},
                            "z_high": {"kind": "neumann"},
                        },
                    },
                    "species": [
                        {
                            "id": "S",
                            "diffusivity_m2_per_s": 0.0,
                            "initial": {"form": "explicit_array", "concentration_mM": c_grid},
                            "catalogue": None,
                            "evidence": None,
                        }
                    ],
                    "ports": [
                        {
                            "id": "p_hi",
                            "outside_node": "port_hi",
                            "footprint": {"law": "nearest"},
                            "exchange_interval_steps": 1,
                            "initial_position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx],
                        },
                        {
                            "id": "p_lo",
                            "outside_node": "port_lo",
                            "footprint": {"law": "nearest"},
                            "exchange_interval_steps": 1,
                            "initial_position_m": [6.5 * dx, 0.5 * dx, 0.5 * dx],
                        },
                    ],
                }
            ],
        },
        "experiment": {
            "end_time": 0.10,
            "observation_times": [round(i * 0.01, 6) for i in range(11)],
            "membrane_controls": [
                {"membrane_id": "mem_hi", "schedule": [{"time": 0.0, "availability": 1.0}]},
                {"membrane_id": "mem_lo", "schedule": [{"time": 0.0, "availability": 1.0}]},
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            cfe.TRAJECTORIES_KEY: {},
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 0.01,
            "max_steps": 14,
            "capacity": 1,
            "extracellular_capacity": 2,
            "membrane_capacity": 2,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
        },
    }
    res = run(parse_spec(raw))
    rows = _verify_continuum_ledgers_and_audit(res)
    fin = rows[-1]
    deb_hi, deb_lo = float(fin.field_debited_fmol[0, 0]), float(fin.field_debited_fmol[0, 1])
    assert deb_hi > 0.0 and deb_lo < 0.0
    assert abs(deb_hi + deb_lo) <= 1e-14
    q_dot_true = 1e-3 * 0.5 * 1e-3 * R * 310.0 * (10.0 - 1.0) * math.log(10.0 / 1.0)
    q_got = float(np.sum(fin.passive_dissipated_energy_pJ))
    assert abs(q_got - q_dot_true * 0.10) <= 2e-3 * (q_dot_true * 0.10)

