"""Part 3 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-84 Phase 2c gradient chamber full-faces / finite-reservoir device restart and live motor.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

from cells.definitions.specs import parse_spec
from tests.unit.test_rotary_load_runs import same_state


def test_continuum_field_exchange_phase2c_gradient_chamber_full_faces_device_restart_and_live_motor(
    tmp_path, monkeypatch
):
    """FR-84 Phase 2c compiled end-to-end verification (Tier 3):
    (A) 2-face finite-reservoir gradient chamber (`x_low` high 4.0 mM, `x_high` low 0.2 mM) +
        moving cell (neutral overlapping continuum + hybrid held bath + ion-driven rotary motor,
        K_exch=2):
        - verifies both `face_flux_readout="full_faces"` and `"axis_totals"` (exact bit-for-bit
          field & reservoir parity, exact coupled 3D voxel divergence
          `grid[m+1] - (grid[m] - scatter(slot_debit)) == -div(face_transfer)` < 1e-13, exact
          plane sum & reservoir boundary transfer conservation < 1e-13);
        - verifies n_ledgers <= 31, `row_checks="device"` bitwise parity against `"host"`,
          `W_bc == 0.0`, `Q_diff > 0`, < 1e-12 pJ closure on every mid-interval and boundary row;
        - verifies bitwise checkpoint save/restart from mid-interval (0.003 s) and boundary (0.006 s);
        - verifies `LiveMotorSession` compatibility (`compile_count == 1`, on-grid motor switch
          matches offline FR-85 replay bit-for-bit);
        - verifies `run_view` metadata export with zero problems, and `max_working_bytes`
          (`MemoryRefusal`) refusing `full_faces` when over budget while `axis_totals` passes;
    (B) Phase 2b buffered facilitated continuum (`D_H = 16 D_B` + Dirichlet boundary) with
        `face_flux_readout="full_faces"` & `"axis_totals"`, verifying `row_checks="device"` parity,
        exact coupled 3D buffered voxel divergence < 1e-13, and `run_view` export."""
    import copy
    import math

    import numpy as np
    import pytest

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.batch import BatchSpec, MemoryRefusal, WorldSpec
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.vector_windows import plan_vector_windows
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.records import run_view
    from cells.records.io import write_run
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _fr84_phase2b_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx

    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)

    def _build_gradient_chamber(readout: str, grid_shape=(6, 2, 2), *, include_rotor: bool = True):
        ln10 = math.log(10.0)
        c0_mM = 1000.0
        dx = 1e-5
        v_cell, v_bath, v_vox = 1.0, 1e6, 1.0
        area, cap, v_m0 = 5e-10, 5e-12, -0.060
        pk_b = 7.2
        h_cell0 = c0_mM * 10.0 ** (-7.4)
        h_bath0 = c0_mM * 10.0 ** (-6.4)
        b_cell0 = 25.0
        kb = c0_mM * 10.0 ** (-pk_b)
        h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
        cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=0.5)
        bath_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=5.0)
        port_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=2.0)
        valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0)
        q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
        fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
        fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
        fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)
        perm_bath = dict.fromkeys(valences, 0.0)
        perm_port = dict.fromkeys(valences, 0.0)

        raw = {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": 310.0,
                "standard_concentration_mM": c0_mM,
                "species": [
                    dict(id="Na", valence=1, standard_mu_RT=0.0),
                    dict(id="K", valence=1, standard_mu_RT=0.0),
                    dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                    dict(id="H", valence=1, standard_mu_RT=0.0),
                    dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
                    dict(id="S", valence=0, standard_mu_RT=0.0),
                ],
                "cells": [
                    {
                        "id": "cell_0",
                        "volume_pL": v_cell,
                        "initial_amount_fmol": {s: cell_conc[s] * v_cell for s in valences},
                        "fixed_charge_equivalent_fmol": fixed_cell,
                        "initial_charge_C": cap * v_m0,
                    }
                ],
                "extracellular": [
                    {
                        "id": "bath",
                        "volume_pL": v_bath,
                        "initial_amount_fmol": {s: bath_conc[s] * v_bath for s in valences},
                        "fixed_charge_equivalent_fmol": fixed_bath,
                        "initial_charge_C": 0.0,
                        "reservoir": True,
                        "boundary_potential_V": 0.0,
                    },
                    {
                        "id": "port_0",
                        "volume_pL": v_vox,
                        "initial_amount_fmol": {s: port_conc[s] * v_vox for s in valences},
                        "fixed_charge_equivalent_fmol": fixed_port,
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    },
                ],
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                },
                "membranes": [
                    {
                        "id": "membrane_0",
                        "inside": "cell_0",
                        "outside": "bath",
                        "area_m2": area,
                        "capacitance_F": cap,
                        "permeability_m_per_s": perm_bath,
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                    {
                        "id": "membrane_port",
                        "inside": "cell_0",
                        "outside": "port_0",
                        "area_m2": area,
                        "capacitance_F": cap,
                        "permeability_m_per_s": perm_port,
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                ],
                "channels": [],
                "junctions": [],
                "faces": [],
                "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
                passive_routes.MODEL_KEY: [
                    {
                        "id": "s_field_perm",
                        "patch": "membrane_port",
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "S",
                        "permeability_m_per_s": 5e-7,
                    }
                ],
                proton_buffer.MODEL_KEY: [
                    {
                        "read_id": "cells.kind.rapid_proton_buffer@1",
                        "proton_row": "H",
                        "buffers": {"cell_0": ["B"]},
                        "k_on_per_mM_s": {"B": 1e7},
                    }
                ],
                transporter.MODEL_KEY: {
                    "populations": [
                        {
                            "id": "m0",
                            "host": "membrane_0",
                            "law": ion_rotary_serial.DECLARED_ID,
                            "orientation": {"N": "a"},
                            "capacity_fmol_s": 1e-5,
                            "roles": {"ion": "H"},
                            "parameters": {
                                "steps_per_turn": 10,
                                "intermediate_energy_kT": 1.5,
                                "inhibition_k_mM": 1e-3,
                            },
                            "held_rows": [],
                            "one_way": True,
                        }
                    ],
                    "rotors": [
                        {
                            "id": "r0",
                            "host": "membrane_0",
                            "count": 100,
                            "drag": {"value": 0.05, "per": "rad_per_s"},
                            "turned_by": "m0",
                            "external_source": "load_0",
                        }
                    ],
                },
            },
            "experiment": {
                "end_time": 0.008,
                "observation_times": [0.0, 0.004, 0.008],
                "membrane_controls": [
                    {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]},
                    {"membrane_id": "membrane_port", "schedule": [{"time": 0.0, "availability": 1.0}]},
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
                "transporter_controls": [
                    {"transporter_id": "m0", "schedule": [{"time": 0.0, "availability": 1.0}]}
                ],
                transporter.ROTOR_SCHEDULE_KEY: [
                    {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": -0.3}]}
                ],
            },
            "execution": {
                "backend": "cpu",
                "solver": fx.IMEX,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "dt": 1e-3,
                "max_steps": 16,
                "capacity": 1,
                "extracellular_capacity": 2,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
            },
        }
        if not include_rotor:
            raw["model"].pop(transporter.MODEL_KEY, None)
            raw["model"].pop("heat_bookings", None)
            raw["experiment"].pop("transporter_controls", None)
            raw["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
        raw = cs.frozen_definition(raw)
        raw["model"]["operators"] = [
            {
                "law": cfe.LAW_ID,
                "overlap_mode": "volume_partitioned",
                "grid": {
                    "shape": list(grid_shape),
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [dx, dx, dx],
                    "boundaries": {
                        "x_low": {
                            "kind": "finite_reservoir",
                            "volume_pL": 30.0,
                            "initial_concentration_mM": {"S": 4.0},
                        },
                        "x_high": {
                            "kind": "finite_reservoir",
                            "volume_pL": 1e9,
                            "initial_concentration_mM": {"S": 0.2},
                        },
                        "y_low": {"kind": "neumann"},
                        "y_high": {"kind": "neumann"},
                        "z_low": {"kind": "periodic"},
                        "z_high": {"kind": "periodic"},
                    },
                    "face_flux_readout": readout,
                },
                "species": [
                    {
                        "id": "S",
                        "diffusivity_m2_per_s": 2e-10,
                        "initial": {"form": "uniform", "concentration_mM": 2.0},
                        "catalogue": None,
                        "evidence": None,
                    }
                ],
                "ports": [
                    {
                        "id": "p_0",
                        "outside_node": "port_0",
                        "footprint": {"law": "trilinear"},
                        "exchange_interval_steps": 2,
                        "initial_position_m": [2.5 * dx, 1.0 * dx, 1.0 * dx],
                    }
                ],
            }
        ]
        raw["experiment"][cfe.TRAJECTORIES_KEY] = {
            "p_0": [
                {"time": 0.0, "position_m": [2.5 * dx, 1.0 * dx, 1.0 * dx]},
                {"time": 0.008, "position_m": [3.5 * dx, 1.0 * dx, 1.0 * dx]},
            ]
        }
        return raw

    # (A1) Compiled full_faces + 2-face finite-reservoir gradient chamber: device vs host parity,
    # exact coupled 3D divergence, exact reservoir conservation, W_bc == 0, < 1e-12 pJ closure
    raw_ff = _build_gradient_chamber("full_faces")
    spec_ff = parse_spec(raw_ff)
    model_ff = get_model(spec_ff.model)
    n_checks = len(model_ff.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model_ff.operators)
    assert n_checks <= 31

    dev_ff = windows(spec_ff, 3, "device")
    host_ff = windows(spec_ff, 3, "host")
    assert any(w.row_checks.decided_by == "device" for w in dev_ff)
    assert_same_windows(host_ff, dev_ff)

    _, p_ff = model_ff.initial_values(spec_ff)
    prev_grid = None
    prev_res_inc = None
    prev_boundary_step = -1
    boundaries_checked = 0
    for w in dev_ff:
        for k in range(len(w.times)):
            row = model_ff.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
            bal = model_ff.balances(row, p_ff)
            assert abs(float(bal["energy"])) < 1e-12
            assert abs(float(bal["field_grid_energy"])) < 1e-12
            assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
            assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
            assert float(np.max(np.abs(row.field_bc_work_pJ))) == 0.0
            step_c = int(row.field_step_count[0])
            if step_c > 0 and step_c % 2 == 0 and step_c > prev_boundary_step and prev_grid is not None:
                # Reconstruct grid_exch = prev_grid - scatter(slot_debit) and verify 3D divergence
                grid_exch = prev_grid.copy()
                flat_ex = grid_exch.reshape((1, -1))
                vox_idx = np.asarray(row.field_anchored_voxels)
                slot_d = np.asarray(row.field_last_interval_slot_debit_fmol)
                np.add.at(flat_ex, (np.zeros((1, 1, 1), dtype=np.int64), vox_idx[None, :, :]), -slot_d)
                fx_3d = np.asarray(row.field_last_interval_face_transfer_x_fmol)
                fy_3d = np.asarray(row.field_last_interval_face_transfer_y_fmol)
                fz_3d = np.asarray(row.field_last_interval_face_transfer_z_fmol)
                div_3d = (
                    (fx_3d[..., :-1] - fx_3d[..., 1:])
                    + (fy_3d[:, :, :-1, :] - fy_3d[:, :, 1:, :])
                    + (fz_3d[:, :-1, :, :] - fz_3d[:, 1:, :, :])
                )
                assert float(np.max(np.abs((np.asarray(row.field_amount_fmol) - grid_exch) - div_3d))) < 1e-13
                dr = np.asarray(row.field_reservoir_amount_increment_fmol) - prev_res_inc
                assert float(np.max(np.abs(dr[:, 0] + np.sum(fx_3d[..., 0], axis=(1, 2))))) < 1e-13
                assert float(np.max(np.abs(dr[:, 1] - np.sum(fx_3d[..., -1], axis=(1, 2))))) < 1e-13
                boundaries_checked += 1
            if step_c % 2 == 0 and step_c > prev_boundary_step:
                prev_grid = np.asarray(row.field_amount_fmol).copy()
                prev_res_inc = np.asarray(row.field_reservoir_amount_increment_fmol).copy()
                prev_boundary_step = step_c
    assert boundaries_checked == 4

    f_ff = dev_ff[-1].final.state
    assert float(f_ff.field_diff_dissipated_energy_pJ[0]) > 0.0
    assert float(f_ff.field_reservoir_amount_increment_fmol[0, 0]) < 0.0  # high reservoir drained
    assert float(f_ff.field_reservoir_amount_increment_fmol[0, 1]) > 0.0  # macroscopic 1e9 pL low reservoir filled
    assert float(f_ff.field_reservoir_amount_fmol[0, 0]) < 30.0 * 4.0
    assert float(f_ff.field_reservoir_amount_fmol[0, 1]) > 1e9 * 0.2

    # Bitwise checkpoint restart from mid-interval (0.003 s) and boundary (0.006 s)
    for w in dev_ff:
        if round(float(w.final.time), 6) in (0.003, 0.006):
            rest = windows(spec_ff, 3, "device", w.final)
            assert same_state(f_ff, rest[-1].final.state)

    # (A2) axis_totals agrees bit-for-bit on grid & reservoirs and equals plane sums of full_faces
    spec_ax = parse_spec(_build_gradient_chamber("axis_totals"))
    dev_ax = windows(spec_ax, 3, "device")
    f_ax = dev_ax[-1].final.state
    assert np.array_equal(np.asarray(f_ax.field_amount_fmol), np.asarray(f_ff.field_amount_fmol))
    assert np.array_equal(
        np.asarray(f_ax.field_reservoir_amount_fmol), np.asarray(f_ff.field_reservoir_amount_fmol)
    )
    assert np.array_equal(
        np.asarray(f_ax.field_reservoir_amount_increment_fmol),
        np.asarray(f_ff.field_reservoir_amount_increment_fmol),
    )
    assert float(np.max(np.abs(np.asarray(f_ax.field_last_interval_plane_transfer_x_fmol) - np.sum(np.asarray(f_ff.field_last_interval_face_transfer_x_fmol), axis=(1, 2))))) < 1e-13
    assert float(np.max(np.abs(np.asarray(f_ax.field_last_interval_plane_transfer_y_fmol) - np.sum(np.asarray(f_ff.field_last_interval_face_transfer_y_fmol), axis=(1, 3))))) < 1e-13
    assert float(np.max(np.abs(np.asarray(f_ax.field_last_interval_plane_transfer_z_fmol) - np.sum(np.asarray(f_ff.field_last_interval_face_transfer_z_fmol), axis=(2, 3))))) < 1e-13

    # (A3) run_view metadata write + zero problems for both full_faces and axis_totals
    write_run(tmp_path / "fr84_phase2c_ff", dev_ff[0], view=run_view.Request({"label": "fr84-2c-ff"}))
    view_ff = (tmp_path / "fr84_phase2c_ff" / "view.json").read_text()
    assert "field_reservoir_amount_fmol" in view_ff
    assert "field_reservoir_amount_increment_fmol" in view_ff
    assert "field_last_interval_face_transfer_x_fmol" in view_ff
    write_run(tmp_path / "fr84_phase2c_ax", dev_ax[0], view=run_view.Request({"label": "fr84-2c-ax"}))
    view_ax = (tmp_path / "fr84_phase2c_ax" / "view.json").read_text()
    assert "field_last_interval_plane_transfer_x_fmol" in view_ax

    # (A4) LiveMotorSession compatibility with finite_reservoir + full_faces (off-grid reversal,
    #      compile_count == 1, row_checks_compile_count == 1, 0-ULP replay)
    raw_live = copy.deepcopy(raw_ff)
    raw_live["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    policy = WindowPolicy(window_steps=16, row_checks="device")
    with LiveMotorSession(parse_spec(raw_live), policy=policy) as sess:
        assert sess.fixed_dt_operators == ()
        sess.advance_to(0.00225, observe="end")
        assert sess.field_step_count == 2
        sess.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.12})
        sess.advance_to(0.0025, observe="end")
        assert sess.field_step_count == 2
        sess.set_rotor_controls(directions={"r0": 1}, drag={"r0": 0.12})
        sess.advance_to(0.004, observe="end")
        assert sess.field_step_count == 4 and sess.field_substep_elapsed_s == 0.0
        sess.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.12})
        sess.advance_to(0.008, observe="end")
        assert sess.compile_count == 1
        assert sess.row_checks_compile_count == 1
        replay_spec = sess.export_replay_spec(exact_grid=True)
        end_live = sess.checkpoint.state
    off_live = run_windowed(replay_spec, policy=policy)
    assert same_state(end_live, off_live.final.state)

    # (A5) max_working_bytes refusal on full_faces while axis_totals fits comfortably
    spec_big_ff = parse_spec(_build_gradient_chamber("full_faces", grid_shape=(16, 16, 8), include_rotor=False))
    spec_big_ax = parse_spec(_build_gradient_chamber("axis_totals", grid_shape=(16, 16, 8), include_rotor=False))
    plan_ax = plan_vector_windows(
        BatchSpec((WorldSpec(1, spec_big_ax),), max_worlds=1, max_padded_steps=64, max_working_bytes=1 << 30),
        WindowPolicy(window_steps=8),
    )
    budget = plan_ax.estimated_working_bytes + 4096
    plan_ax_tight = plan_vector_windows(
        BatchSpec((WorldSpec(1, spec_big_ax),), max_worlds=1, max_padded_steps=64, max_working_bytes=budget),
        WindowPolicy(window_steps=8),
    )
    assert plan_ax_tight.estimated_working_bytes <= budget
    with pytest.raises(MemoryRefusal, match="max_working_bytes"):
        plan_vector_windows(
            BatchSpec((WorldSpec(1, spec_big_ff),), max_worlds=1, max_padded_steps=64, max_working_bytes=budget),
            WindowPolicy(window_steps=8),
        )

    # (B) Compiled Phase 2b buffered facilitated continuum (D_H = 16 D_B + Dirichlet) with full_faces
    dx = 1e-5
    raw_buf_ff = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        n_cells=1,
        overlap_mode="volume_partitioned",
        grid_shape=(4, 2, 1),
        spacing_m=(dx, dx, dx),
        gradient_h=(1e3, 0.0, 0.0),
        gradient_b=(5e2, 0.0, 0.0),
        d_h=1.6e-9,
        d_b=1e-10,
        footprint_law="trilinear",
        k_exch=2,
        dt=1e-3,
        n_steps=4,
        max_lj_V=1e-3,
    )
    raw_buf_ff["execution"]["jit"] = True
    raw_buf_ff["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
        "kind": "dirichlet",
        "concentration_mM": {"H": 0.52, "B": 1.0},
    }
    raw_buf_ff["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
    spec_buf_ff = parse_spec(raw_buf_ff)
    dev_buf_ff = windows(spec_buf_ff, 2, "device")
    host_buf_ff = windows(spec_buf_ff, 2, "host")
    assert any(w.row_checks.decided_by == "device" for w in dev_buf_ff)
    assert_same_windows(host_buf_ff, dev_buf_ff)

    # Verify exact coupled 3D buffered divergence at step 2
    g0_b = np.asarray(dev_buf_ff[0].history.field_amount_fmol[0])
    row2_b = get_model(spec_buf_ff.model).STATE_TYPE(*(np.asarray(v)[-1] for v in dev_buf_ff[0].history))
    g_exch_b = g0_b.copy()
    flat_ex_b = g_exch_b.reshape((2, -1))
    s_idx_b = np.arange(2, dtype=np.int64)[:, None, None]
    np.add.at(flat_ex_b, (s_idx_b, np.asarray(row2_b.field_anchored_voxels)[None, :, :]), -np.asarray(row2_b.field_last_interval_slot_debit_fmol))
    fx_b = np.asarray(row2_b.field_last_interval_face_transfer_x_fmol)
    fy_b = np.asarray(row2_b.field_last_interval_face_transfer_y_fmol)
    fz_b = np.asarray(row2_b.field_last_interval_face_transfer_z_fmol)
    div_b = (
        (fx_b[..., :-1] - fx_b[..., 1:])
        + (fy_b[:, :, :-1, :] - fy_b[:, :, 1:, :])
        + (fz_b[:, :-1, :, :] - fz_b[:, 1:, :, :])
    )
    assert float(np.max(np.abs((np.asarray(row2_b.field_amount_fmol) - g_exch_b) - div_b))) < 1e-13
    write_run(tmp_path / "fr84_phase2c_buf", dev_buf_ff[0], view=run_view.Request({"label": "fr84-2c-buf"}))
    assert "field_last_interval_face_transfer_x_fmol" in (tmp_path / "fr84_phase2c_buf" / "view.json").read_text()
