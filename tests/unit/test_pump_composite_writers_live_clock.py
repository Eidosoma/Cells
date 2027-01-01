"""Tier-2 regression for LiveMotorSession exact motor timing with a fixed field clock across
compiled swimmers, dormant-port variants, moving-slot division, and prescribed trajectories.

Split out of tests/unit/test_pump_composite_writers.py.
"""

import jax
import pytest

from tests.unit.test_pump_composite_writers import _msd_phase2b_world


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def test_live_motor_session_exact_motor_timing_fixed_field_clock(tmp_path, monkeypatch):
    """Change 1 (exact motor timing with a fixed field clock, Tier 1 host-fast < 3s):
    Part A (moving-swimmer regression, dt=195.3125 us, K_exch=2, 2 coupled rotors +
    GrandResistanceCoupling):
      - complete 48.828125 us reversal (+1 -> -1 -> +1) strictly inside one 195.3125 us field step;
      - simultaneous multi-motor switches & multiple reversals inside a single field step;
      - exact-boundary switch + live port move on original exchange date 2*dt;
      - single-counting of motion (propulsion + shaft angle), drag heat, work, and pending signed
        field transfers; zero conservation residuals;
      - mid-step port-move atomic refusal + rollback;
      - mid-step (48.83 us) & on-grid (390.625 us) save_snapshot/load_snapshot 0-ULP parity;
      - export_replay_spec(exact_grid=False & True) -> run_windowed 0-ULP parity.
      (Compiled jit=True + DeviceRowChecks compile_count/row_checks_compile_count == 1 and
      host == DeviceRowChecks 0-ULP parity are verified in test_rotary_load_restart_part2.py
      and part3.py.)
    Part B (fast eager jit=False):
      - all 6 dormant-port continuum_field_exchange@1 variants under split field steps +
        moving_slot_division.apply_division_event mid-step guard;
      - growth + moving_slot_division@1 manual & auto_trigger beside off-grid motor splits;
      - K_exch=1 consecutive live port moves & prescribed trajectory mode after off-grid splits."""
    import numpy as np

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError, parse_spec
    from cells.execution import runner
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.schedule import control_values
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.kinds import passive_routes, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import clock_instants
    from cells.numerics import surface_imex as imex
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import moving_slot_division as msd_op
    from cells.registry.models import get_model

    # Pure-NumPy (xp=np) step driver for jit=False Tier-1 execution (zero jax.disable_jit overhead;
    # compiled XLA jit=True + DeviceRowChecks parity is verified in
    # test_rotary_load_restart_part2/3).
    def _np_discrete_rollout(state0, steps, controls, parameters, _active, checked_step):
        model = checked_step.__self__
        p = type(parameters)(*(np.asarray(v) for v in parameters))
        st = type(state0)(*(np.asarray(v) for v in state0))
        steps_np = np.asarray(steps, dtype=np.float64)
        ctrl_np = type(controls)(*(np.asarray(v) for v in controls))
        idle = tuple(op for op in model.operators if op.statically_idle(p))
        active_ops = tuple(op for op in model.operators if op not in idle)
        splits = tuple(op for op in model.splits if op in active_ops)
        rows = []
        valids = []
        for k in range(len(steps_np)):
            dt_k = float(steps_np[k])
            ctrl_k = type(ctrl_np)(*(v[k] for v in ctrl_np))
            cur = st
            ok = True
            for op in model.events:
                if op in active_ops:
                    kw = model._inner_keyword(op)
                    if model._passes_view(op):
                        kw["view"] = model._view_for(op, p, xp=np)
                    cur, ok_e = op.event(cur, ctrl_k, p, xp=np, **kw)
                    ok = ok and bool(ok_e)
            h = 0.5 * dt_k
            for op in splits:
                cur, ok_h = model._half_step(op, cur, h, ctrl_k, p, xp=np)
                ok = ok and bool(ok_h) and bool(op.control_valid(ctrl_k, p, xp=np))
            moved, ok_in = model.inner.imex_step(
                model.inner.inner_state(cur),
                dt_k,
                model.control_view(ctrl_k, cur, p, xp=np),
                model.view(p, cur, xp=np),
                xp=np,
            )
            ok = ok and bool(ok_in)
            cur = cur._replace(**moved._asdict())
            for op in reversed(splits):
                cur, ok_h2 = model._half_step(op, cur, h, ctrl_k, p, xp=np)
                ok = ok and bool(ok_h2)
            ok = ok and bool(model._end_domain(cur, p, active_ops, xp=np))
            st = cur
            rows.append(st)
            valids.append(ok)
        history = type(state0)(
            *(np.stack([getattr(r, f) for r in rows], axis=0) for f in type(state0)._fields)
        )
        return st, history, np.asarray(valids, dtype=bool)

    monkeypatch.setattr(runner, "_discrete_rollout", _np_discrete_rollout)

    def _same_state(a, b) -> bool:
        return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b, strict=True))

    dt = 195.3125e-6  # 1/5120 s (195.3125 us)
    dt_q = 48.828125e-6  # 1/20480 s (48.828125 us = dt / 4)

    # ------------------------------------------------------------------ Part A: Compiled swimmer
    # Construct a 2-rotor coupled helical swimmer with SPD GrandResistanceCoupling.
    r_grand = np.zeros((8, 8), dtype=np.float64)
    r_grand[:6, :6] = np.diag([2.0e-8, 2.4e-8, 2.4e-8, 2.5e-20, 3.2e-20, 3.2e-20])
    r_grand[0, 6:8] = [-4.0e-16, -4.0e-16]
    r_grand[6:8, 0] = [-4.0e-16, -4.0e-16]
    r_grand[3, 6:8] = [1.5e-22, 1.5e-22]
    r_grand[6:8, 3] = [1.5e-22, 1.5e-22]
    r_grand[5, 6:8] = [1.0e-23, -1.0e-23]
    r_grand[6:8, 5] = [1.0e-23, -1.0e-23]
    r_grand[6:8, 6:8] = np.array([[2.0e-22, 1.0e-24], [1.0e-24, 2.0e-22]], dtype=np.float64)
    gr2 = GrandResistanceCoupling(rotor_ids=("r0", "r1"), matrix_si=r_grand, coupling_id="g2")
    r_eff2 = gr2.effective_shaft_resistance_pN_nm_s_per_rad()

    v_cell, v_bath, v_vox = 1.0, 1e6, 1e-3
    area, cap, v_m0 = 5e-10, 5e-12, -0.060
    valences = dict(Na=1, K=1, Cl=-1, H=1, S=0)
    cell_conc = dict(Na=10.0, K=140.0, Cl=150.0, H=1e-4, S=0.5)
    bath_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=1e-3, S=2.0)
    port_conc = dict(
        Na=145.0, K=5.0, Cl=150.0, H=1e-4, S=1.25
    )  # matches linear gradient at x=0.5e-6
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)
    zero_perm = {s: 0.0 for s in valences}
    bath_perm = {**zero_perm, "K": 1e-10}

    def _swimmer_raw(*, k_exch: int = 2, end_steps: int = 4, jit: bool = True, waypoints=None):
        raw = {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": 310.15,
                "standard_concentration_mM": 1000.0,
                "species": [
                    dict(id="Na", valence=1, standard_mu_RT=0.0),
                    dict(id="K", valence=1, standard_mu_RT=0.0),
                    dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                    dict(id="H", valence=1, standard_mu_RT=0.0),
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
                        "permeability_m_per_s": bath_perm,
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
                        "permeability_m_per_s": zero_perm,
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
                transporter.MODEL_KEY: {
                    "populations": [
                        {
                            "id": f"m{i}",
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
                        for i in range(2)
                    ],
                    "rotors": [
                        {
                            "id": f"r{i}",
                            "host": "membrane_0",
                            "count": 1,
                            "drag": {"value": float(r_eff2[i, i]), "per": "rad_per_s"},
                            "turned_by": f"m{i}",
                            "external_source": f"load_{i}",
                        }
                        for i in range(2)
                    ],
                    transporter.ROTOR_COUPLINGS_KEY: [
                        {
                            "id": "g2",
                            "rotors": ["r0", "r1"],
                            "resistance": {"per": "rad_per_s", "matrix": r_eff2.tolist()},
                        }
                    ],
                },
            },
            "experiment": {
                "end_time": float(end_steps) * dt,
                "observation_times": [0.0, float(end_steps) * dt],
                "membrane_controls": [
                    {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]},
                    {
                        "membrane_id": "membrane_port",
                        "schedule": [{"time": 0.0, "availability": 1.0}],
                    },
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
                "transporter_controls": [
                    {"transporter_id": f"m{i}", "schedule": [{"time": 0.0, "availability": 1.0}]}
                    for i in range(2)
                ],
            },
            "execution": {
                "dt": dt,
                "max_steps": 32,
                "solver": imex.ARS222_ID,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "backend": "cpu",
                "capacity": 1,
                "extracellular_capacity": 2,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": jit,
                "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
            },
        }
        raw = cs.frozen_definition(raw)
        raw["model"]["operators"].append(
            {
                "law": cfe.LAW_ID,
                "grid": {
                    "shape": [3, 2, 1],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [1e-6, 1e-6, 1e-6],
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
                        "diffusivity_m2_per_s": 1e-10,
                        "initial": {
                            "form": "linear_gradient",
                            "base_mM": 1.0,
                            "gradient_mM_per_m": [5e5, 0.0, 0.0],
                        },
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
                        "initial_position_m": [0.5e-6, 0.5e-6, 0.5e-6],
                    }
                ],
            }
        )
        raw["experiment"][cfe.TRAJECTORIES_KEY] = {
            "p0": (
                waypoints
                if waypoints is not None
                else [{"time": 0.0, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]}]
            )
        }
        return raw

    spec_swim = parse_spec(_swimmer_raw(k_exch=2, end_steps=4, jit=False))
    policy_host = WindowPolicy(window_steps=16, row_checks="host")
    snap_mid_dir = tmp_path / "snap_swimmer_mid"
    snap_grid_dir = tmp_path / "snap_swimmer_grid"

    pos_cur = np.array([0.5e-6, 0.5e-6, 0.5e-6], dtype=np.float64)
    q_cur = np.eye(3, dtype=np.float64)

    with LiveMotorSession(
        spec_swim,
        policy=policy_host,
        live_ports=True,
        propulsion={"swimmer": gr2},
    ) as sess:
        assert sess.fixed_dt_operators == ()
        assert sess.field_step_count == 0 and sess.field_substep_elapsed_s == 0.0
        st0 = sess.checkpoint.state
        grid0 = np.asarray(st0.field_amount_fmol).copy()
        segs = []

        # Step 0 [0, 195.3125 us]: complete 48.828125 us reversal (+1 -> -1 -> +1) strictly inside
        # step 0!
        seg1 = sess.advance_to(dt_q, observe="end")
        segs.append(seg1)
        assert sess.field_step_count == 0 and sess.field_substep_elapsed_s == dt_q
        assert np.array_equal(np.asarray(sess.checkpoint.state.field_amount_fmol), grid0)
        assert float(sess.checkpoint.state.field_diff_dissipated_energy_pJ[0]) == 0.0
        assert float(sess.checkpoint.state.field_interval_uptake_fmol[0, 0]) > 0.0

        # Mid-step port update & combined set_controls MUST refuse atomically with full rollback!
        ctrl_before_fail = sess.current_controls
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess.set_port_positions({"p0": (1.0e-6, 0.5e-6, 0.5e-6)})
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess.set_controls(
                directions={"r1": -1},
                port_positions={"p0": (1.0e-6, 0.5e-6, 0.5e-6)},
            )
        assert sess.current_controls == ctrl_before_fail

        # Save mid-step snapshot at 48.828125 us (before flipping r0)!
        sess.save_snapshot(snap_mid_dir)

        sess.set_rotor_controls(directions={"r0": -1})
        seg2 = sess.advance_to(2.0 * dt_q, observe="end")  # 97.65625 us: end of 48.83 us reversal
        segs.append(seg2)
        assert sess.field_step_count == 0 and sess.field_substep_elapsed_s == 2.0 * dt_q
        # Complete reversal inside step 0 changed sign of r0 shaft displacement!
        dth1 = np.asarray(seg1.extents.delta_rotor_angle_rad)
        dth2 = np.asarray(seg2.extents.delta_rotor_angle_rad)
        assert float(dth1[0]) != 0.0 and float(dth1[0] * dth2[0]) < 0.0
        assert float(dth1[1] * dth2[1]) > 0.0  # r1 kept spinning in +1 direction

        sess.set_rotor_controls(directions={"r0": +1})
        seg3 = sess.advance_to(
            dt, observe="end"
        )  # 195.3125 us: field_step_count == 1 (non-exchange)
        segs.append(seg3)
        assert sess.field_step_count == 1 and sess.field_substep_elapsed_s == 0.0
        assert np.array_equal(np.asarray(sess.checkpoint.state.field_amount_fmol), grid0)
        assert float(sess.checkpoint.state.field_diff_dissipated_energy_pJ[0]) == 0.0
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess.set_port_positions({"p0": (1.0e-6, 0.5e-6, 0.5e-6)})

        # Step 1 [195.3125 us, 390.625 us]: simultaneous r0+r1 switch & multiple reversals in one
        # step!
        seg4 = sess.advance_to(dt + dt_q, observe="end")
        segs.append(seg4)
        sess.set_rotor_controls(directions={"r0": -1, "r1": -1})  # simultaneous switch
        seg5 = sess.advance_to(dt + 2.0 * dt_q, observe="end")
        segs.append(seg5)
        sess.set_rotor_controls(directions={"r1": +1})
        seg6 = sess.advance_to(dt + 3.0 * dt_q, observe="end")
        segs.append(seg6)
        sess.set_rotor_controls(directions={"r0": +1})
        seg7 = sess.advance_to(
            2.0 * dt, observe="end"
        )  # 390.625 us: exchange boundary K_exch == 2!
        segs.append(seg7)
        assert sess.field_step_count == 2 and sess.field_substep_elapsed_s == 0.0
        assert float(sess.checkpoint.state.field_diff_dissipated_energy_pJ[0]) > 0.0
        assert float(sess.checkpoint.state.field_last_interval_uptake_fmol[0, 0]) > 0.0
        assert float(sess.checkpoint.state.field_interval_uptake_fmol[0, 0]) == 0.0
        assert not np.array_equal(np.asarray(sess.checkpoint.state.field_amount_fmol), grid0)

        # Integrate rigid-body pose across the 7 sub-segments before moving port on exchange date!
        for sg in segs:
            ps = sess.step_propulsion(
                sg, positions={"swimmer": pos_cur}, orientations={"swimmer": q_cur}
            )
            pos_cur = np.asarray(ps["swimmer"].position_m, dtype=np.float64)
            q_cur = np.asarray(ps["swimmer"].orientation, dtype=np.float64)

        # Save on-grid snapshot at 390.625 us (before exact-boundary control & port update)!
        sess.save_snapshot(snap_grid_dir)

        # Exact-boundary motor switch + port move at t = 2*dt (390.625 us):
        moved_pos = (1.5e-6, 0.75e-6, 0.5e-6)
        upd = sess.set_controls(
            directions={"r0": -1},
            port_positions={"p0": moved_pos},
        )
        assert upd.ports is not None and upd.ports.step_index == 2

        # Step 2..3 [390.625 us, 781.25 us] with one more off-grid split at 2.75 * dt:
        seg8 = sess.advance_to(2.0 * dt + 3.0 * dt_q, observe="end")
        segs.append(seg8)
        sess.set_rotor_controls(directions={"r0": +1})
        seg9 = sess.advance_to(4.0 * dt, observe="end")
        segs.append(seg9)

        assert sess.field_step_count == 4 and sess.field_substep_elapsed_s == 0.0

        end_live = sess.checkpoint.state
        # Exact telescoping single-counting of shaft angle across all 9 split sub-segments!
        sum_dtheta = sum(np.asarray(sg.extents.delta_rotor_angle_rad) for sg in segs)
        np.testing.assert_allclose(
            sum_dtheta,
            np.asarray(end_live.rotor_angle_rad) - np.asarray(st0.rotor_angle_rad),
            rtol=1e-14,
            atol=1e-15,
        )
        # Single-counting of propulsion, drag heat, work & conservation ledgers:
        m_swim = get_model(spec_swim.model)
        _, p_swim = m_swim.initial_values(spec_swim)
        led_end = m_swim._ledgers(end_live, p_swim, xp=np, own=True)
        assert float(np.max(np.abs(led_end["total"]))) <= 1e-13
        assert abs(float(led_end["energy"])) <= 1e-12
        assert float(np.max(np.abs(led_end["field_material"]))) <= 1e-14
        assert float(np.max(np.abs(led_end["field_debit_sync"]))) <= 1e-14
        assert np.all(np.asarray(end_live.rotor_dissipated_energy_pJ) > 0.0)
        # Single-counting of coupled-block rotor energy: sum(population_energy) ==
        # sum(dissipated_energy)
        # to machine precision (individual shafts exchange ±power via hydrodynamic coupling g2).
        np.testing.assert_allclose(
            float(np.sum(end_live.rotor_population_energy_pJ)),
            float(np.sum(end_live.rotor_dissipated_energy_pJ)),
            rtol=1e-13,
            atol=1e-18,
        )

        # Export replays (both exact_grid=False and exact_grid=True) & verify preserved events!
        replay_exact = sess.export_replay_spec(exact_grid=True)
        replay_loose = sess.export_replay_spec(exact_grid=False)
        ctrls_exported = sess.export_fr85_controls()[transporter.ROTOR_SCHEDULE_KEY]
        r0_times = [
            e["time"] for e in next(c for c in ctrls_exported if c["rotor_id"] == "r0")["direction"]
        ]
        r1_times = [
            e["time"] for e in next(c for c in ctrls_exported if c["rotor_id"] == "r1")["direction"]
        ]
        assert r0_times == [
            0.0,
            dt_q,
            2.0 * dt_q,
            dt + dt_q,
            dt + 3.0 * dt_q,
            2.0 * dt,
            2.0 * dt + 3.0 * dt_q,
        ]
        assert r1_times == [0.0, dt + dt_q, dt + 2.0 * dt_q]
        trajs_exported = sess.export_continuum_trajectories()
        for wp in trajs_exported["p0"]:
            assert clock_instants.on_grid(float(wp["time"]), dt) is not None

    # Offline 0-ULP replay parity (exact_grid=True AND exact_grid=False)!
    off_exact = run_windowed(replay_exact, policy=policy_host)
    off_loose = run_windowed(replay_loose, policy=policy_host)
    assert _same_state(end_live, off_exact.final.state)
    assert _same_state(end_live, off_loose.final.state)

    # Mid-step (48.83 us) snapshot continuation 0-ULP bitwise parity!
    with LiveMotorSession.load_snapshot(snap_mid_dir, policy=policy_host) as s_mid:
        assert s_mid.time == dt_q
        assert s_mid.field_step_count == 0 and s_mid.field_substep_elapsed_s == dt_q
        s_mid.set_rotor_controls(directions={"r0": -1})
        s_mid.advance_to(2.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": +1})
        s_mid.advance_to(dt + dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": -1, "r1": -1})
        s_mid.advance_to(dt + 2.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r1": +1})
        s_mid.advance_to(dt + 3.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": +1})
        s_mid.advance_to(2.0 * dt, observe=None)
        s_mid.set_controls(directions={"r0": -1}, port_positions={"p0": moved_pos})
        s_mid.advance_to(2.0 * dt + 3.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": +1})
        s_mid.advance_to(4.0 * dt, observe=None)
        assert _same_state(end_live, s_mid.checkpoint.state)

    # On-grid (390.625 us) snapshot continuation 0-ULP bitwise parity!
    with LiveMotorSession.load_snapshot(snap_grid_dir, policy=policy_host) as s_grid:
        assert s_grid.time == 2.0 * dt
        assert s_grid.field_step_count == 2 and s_grid.field_substep_elapsed_s == 0.0
        s_grid.set_controls(directions={"r0": -1}, port_positions={"p0": moved_pos})
        s_grid.advance_to(2.0 * dt + 3.0 * dt_q, observe=None)
        s_grid.set_rotor_controls(directions={"r0": +1})
        s_grid.advance_to(4.0 * dt, observe=None)
        assert _same_state(end_live, s_grid.checkpoint.state)

    # Single-counting check: constant-control split vs unsplit field step agrees cleanly on
    # propulsion displacement, shaft angle, drag heat, population energy, and field uptake!
    spec_sc = parse_spec(_swimmer_raw(k_exch=2, end_steps=2, jit=False))
    with LiveMotorSession(spec_sc, propulsion={"swimmer": gr2}) as s_unsplit:
        sg_u = s_unsplit.advance_to(2.0 * dt, observe="end")
        ps_u = s_unsplit.step_propulsion(
            sg_u, positions={"swimmer": np.array([0.5e-6, 0.5e-6, 0.5e-6])}
        )
        st_u = s_unsplit.checkpoint.state
    with LiveMotorSession(spec_sc, propulsion={"swimmer": gr2}) as s_split:
        p_s = np.array([0.5e-6, 0.5e-6, 0.5e-6])
        q_s = np.eye(3)
        for t_m in (dt_q, 2.0 * dt_q, dt, dt + 3.0 * dt_q, 2.0 * dt):
            sg_s = s_split.advance_to(t_m, observe="end")
            ps_s = s_split.step_propulsion(
                sg_s, positions={"swimmer": p_s}, orientations={"swimmer": q_s}
            )
            p_s = np.asarray(ps_s["swimmer"].position_m)
            q_s = np.asarray(ps_s["swimmer"].orientation)
        st_s = s_split.checkpoint.state
    np.testing.assert_allclose(st_s.rotor_angle_rad, st_u.rotor_angle_rad, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(
        st_s.rotor_dissipated_energy_pJ, st_u.rotor_dissipated_energy_pJ, rtol=1e-4, atol=1e-12
    )
    np.testing.assert_allclose(
        st_s.rotor_population_energy_pJ, st_u.rotor_population_energy_pJ, rtol=1e-4, atol=1e-12
    )
    np.testing.assert_allclose(
        st_s.field_last_interval_uptake_fmol,
        st_u.field_last_interval_uptake_fmol,
        rtol=1e-3,
        atol=1e-14,
    )
    np.testing.assert_allclose(p_s, np.asarray(ps_u["swimmer"].position_m), rtol=1e-4, atol=1e-14)

    # ------------------------------------------------------------------ Part B: Dormant, division,
    # K_exch=1, prescribed
    # B1. All 6 dormant-port continuum_field_exchange@1 variants under split steps +
    # own_valid_dormant
    #     + moving_slot_division.apply_division_event mid-step guard.
    for storage_mode in ("total", "increment"):
        for base_mode in ("overlapping", "buffered"):
            is_buf = base_mode == "buffered"
            raw_d = _msd_phase2b_world(
                n_slots=2,
                n_init=1,
                buffered_v1=is_buf,
                with_electrolyte=is_buf,
                with_continuum=True,
                k_exch=2,
                dt=dt,
                end_time=4.0 * dt,
            )
            cfe_d = next(o for o in raw_d["model"]["operators"] if o["law"] == cfe.LAW_ID)
            cfe_d["grid"]["storage_mode"] = storage_mode
            cfe_d["overlap_mode"] = cfe.OVERLAP_PARTITIONED
            sp_d = parse_spec(raw_d)
            m_d = get_model(sp_d.model)
            op_cfe_d = next(o for o in m_d.operators if o.LAW_ID == cfe.LAW_ID)
            op_msd_d = next(o for o in m_d.operators if o.LAW_ID == msd_op.LAW_ID)
            st_d, p_d = m_d.initial_values(sp_d)
            t_d = np.array([0.0, dt_q, 2.0 * dt_q, dt, dt + dt_q, 2.0 * dt], dtype=np.float64)
            ctrls_d = control_values(sp_d, t_d)
            sub_dts_d = [dt_q, dt_q, 2.0 * dt_q, dt_q, 3.0 * dt_q]

            # Also directly exercise the disjoint dormant kernels on the single-active-port state!
            st_disj = st_d if base_mode == "overlapping" else None
            port_act = np.array([True, False], dtype=bool)

            for idx_d, dt_sub in enumerate(sub_dts_d):
                c_d = type(ctrls_d)(*(np.asarray(v)[idx_d] for v in ctrls_d))
                st_d, ok1 = op_cfe_d.event(st_d, c_d, p_d, xp=np)
                assert bool(ok1)
                st_d, ok2 = op_cfe_d.half_step(st_d, 0.5 * dt_sub, c_d, p_d, xp=np)
                assert bool(ok2)
                st_d, ok3 = op_cfe_d.half_step(st_d, 0.5 * dt_sub, c_d, p_d, xp=np)
                assert bool(ok3)
                assert bool(op_cfe_d.domain_valid(st_d, p_d, True, xp=np))
                if st_disj is not None:
                    if storage_mode == "total":
                        st_disj, okd1 = cfe.apply_event_dormant(st_disj, c_d, p_d, port_act, xp=np)
                        st_disj, okd2 = cfe.apply_half_step_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, xp=np
                        )
                        st_disj, okd3 = cfe.apply_half_step_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, xp=np
                        )
                        okd_v = cfe.own_valid_dormant(st_disj, p_d, xp=np)
                    else:
                        st_disj, okd1 = cfe.apply_event_increment_dormant(
                            st_disj, c_d, p_d, port_act, base_mode="disjoint", xp=np
                        )
                        st_disj, okd2 = cfe.apply_half_step_increment_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, base_mode="disjoint", xp=np
                        )
                        st_disj, okd3 = cfe.apply_half_step_increment_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, base_mode="disjoint", xp=np
                        )
                        okd_v = cfe.own_valid_increment_dormant(
                            st_disj, p_d, base_mode="disjoint", check_voxels=False, xp=np
                        )
                    assert bool(okd1 and okd2 and okd3 and okd_v)
                if idx_d == 0:
                    # Verify own_valid_dormant rejects negative & >= tick_span elapsed.
                    for bad_el in (-1e-12, dt, float("nan")):
                        assert not bool(
                            op_cfe_d.domain_valid(
                                st_d._replace(
                                    field_substep_elapsed_s=np.array([bad_el], dtype=np.float64)
                                ),
                                p_d,
                                True,
                                xp=np,
                            )
                        )
                    # Verify moving_slot_division.apply_division_event refuses mid-step even at
                    # step_count=0!
                    ev_ctrl = type(ctrls_d)(*(np.asarray(v)[0] for v in ctrls_d))
                    ev_ctrl = ev_ctrl._replace(
                        division_due=np.array([1.0], dtype=np.float64),
                        division_mother_slot=np.array([0], dtype=np.int64),
                        division_volume_fraction=np.array([0.5], dtype=np.float64),
                        division_area_fraction=np.array([0.5], dtype=np.float64),
                        division_rotor_fraction=np.array([0.5], dtype=np.float64),
                    )
                    _, ok_div_mid = op_msd_d.event(st_d, ev_ctrl, p_d, xp=np)
                    assert not bool(ok_div_mid)
            assert int(st_d.field_step_count[0]) == 2
            assert float(st_d.field_substep_elapsed_s[0]) == 0.0
            if st_disj is not None:
                assert int(st_disj.field_step_count[0]) == 2
                assert float(st_disj.field_substep_elapsed_s[0]) == 0.0

    # B2. Growth + moving_slot_division@1 manual & auto_trigger beside off-grid motor splits:
    raw_div = _msd_phase2b_world(
        n_slots=3,
        n_init=1,
        buffered_v1=True,
        with_electrolyte=True,
        with_continuum=True,
        with_rotor=True,
        rotor_count=2,
        volume_rate=2.0,
        k_exch=2,
        dt=dt,
        end_time=6.0 * dt,
    )
    # Fast unbuffered K/Cl/H electrolyte keeps Tier-1 parse_spec < 0.2 s while admitting rotors on
    # ports.
    raw_div["model"].pop("stage_reads", None)
    raw_div["model"]["species"] = [
        sp for sp in raw_div["model"]["species"] if sp["id"] in ("K", "Cl", "H")
    ]
    val_div = {"K": 1, "Cl": -1, "H": 1}
    for c_d in raw_div["model"]["cells"]:
        for bk in ("B1", "B2"):
            c_d["initial_amount_fmol"].pop(bk, None)
        c_d["initial_amount_fmol"]["H"] = 1.0 * c_d["volume_pL"]
        c_d["fixed_charge_equivalent_fmol"] = (c_d["initial_charge_C"] / CHARGE_PER_FMOL) - sum(
            val_div[s] * c_d["initial_amount_fmol"][s] for s in val_div
        )
    for e_d in raw_div["model"]["extracellular"]:
        for bk in ("B1", "B2"):
            e_d["initial_amount_fmol"].pop(bk, None)
        e_d["initial_amount_fmol"]["H"] = 3.0 * e_d["volume_pL"]
        e_d["fixed_charge_equivalent_fmol"] = (e_d["initial_charge_C"] / CHARGE_PER_FMOL) - sum(
            val_div[s] * e_d["initial_amount_fmol"][s] for s in val_div
        )
    for m_d in raw_div["model"]["membranes"]:
        for bk in ("B1", "B2"):
            m_d["permeability_m_per_s"].pop(bk, None)
    for bk in ("B1", "B2"):
        raw_div["execution"]["material_balance_atol_fmol"].pop(bk, None)
    for op_d in raw_div["model"]["operators"]:
        if op_d["law"] == cfe.LAW_ID:
            op_d["species"] = [
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=3.0),
                    catalogue=None,
                    evidence=None,
                )
            ]
    sp_div = parse_spec(raw_div)
    with LiveMotorSession(sp_div, live_ports=True) as s_div:
        # Split step 0 at 48.83 us and flip rotor:
        s_div.advance_to(dt_q, observe=None)
        s_div.set_rotor_controls(directions={"r_0": -1})
        with pytest.raises(ConfigError, match="live_session_off_grid_division"):
            s_div.divide_cell("cell_0", volume_fraction=0.5, area_fraction=0.5)
        # Advance to 1*dt: EventGrid step_index == 2 (even!), but field_step_count == 1 (NOT
        # exchange boundary)!
        s_div.advance_to(dt, observe=None)
        assert s_div.step_index == 2 and s_div.field_step_count == 1
        with pytest.raises(ConfigError, match="live_session_mid_exchange_division"):
            s_div.divide_cell("cell_0", volume_fraction=0.5, area_fraction=0.5)
        # Advance to 2*dt: field_step_count == 2 (exchange boundary!) even though step_index == 3
        # (odd)!
        s_div.advance_to(2.0 * dt, observe=None)
        assert s_div.step_index == 3 and s_div.field_step_count == 2
        res_m = s_div.divide_cell("cell_0", volume_fraction=0.6, area_fraction=0.6)
        assert res_m.executed is True
        # Now configure auto_trigger so only cell_0 (~3.65e-3 pL > 3.0e-3 pL > cell_1 ~2.69e-3 pL)
        # fires at next exchange boundary (field_step_count == 4) after another off-grid split!
        s_div.advance_to(2.0 * dt + dt_q, observe=None)
        s_div.set_rotor_controls(directions={"r_0": +1})
        s_div.set_division_thresholds(
            volume_pL=3.0e-3, volume_fraction=0.5, area_fraction=0.5, auto_trigger=True
        )
        s_div.advance_to(5.0 * dt, observe=None)
        assert len(s_div.division_history) == 2
        assert s_div.division_history[0].time == pytest.approx(2.0 * dt, rel=0.0, abs=1e-15)
        assert s_div.division_history[1].time == pytest.approx(4.0 * dt, rel=0.0, abs=1e-15)
        end_div = s_div.checkpoint.state
        rep_div = s_div.export_replay_spec(exact_grid=True)
    off_div = run_windowed(rep_div, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert _same_state(end_div, off_div.final.state)

    # B3. K_exch == 1 consecutive live port moves + prescribed trajectory mode after off-grid
    # splits!
    sp_k1 = parse_spec(_swimmer_raw(k_exch=1, end_steps=3, jit=False))
    with LiveMotorSession(sp_k1, live_ports=True) as s_k1:
        s_k1.advance_to(dt_q, observe=None)
        s_k1.set_rotor_controls(directions={"r0": -1})
        s_k1.advance_to(dt, observe=None)
        u1 = s_k1.set_port_positions({"p0": (1.2e-6, 0.5e-6, 0.5e-6)})
        assert u1.step_index == 1
        s_k1.advance_to(dt + dt_q, observe=None)
        s_k1.set_rotor_controls(directions={"r0": +1})
        s_k1.advance_to(2.0 * dt, observe=None)
        u2 = s_k1.set_port_positions({"p0": (1.8e-6, 0.8e-6, 0.5e-6)})
        assert u2.step_index == 2
        s_k1.advance_to(3.0 * dt, observe=None)
        tr_k1 = s_k1.export_continuum_trajectories()
        assert [wp["time"] for wp in tr_k1["p0"]] == [0.0, dt, 2.0 * dt]
        end_k1 = s_k1.checkpoint.state
        rep_k1 = s_k1.export_replay_spec(exact_grid=True)
    off_k1 = run_windowed(rep_k1, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert _same_state(end_k1, off_k1.final.state)

    # Prescribed trajectory mode (live_ports=False): current_port_positions uses field_step_count!
    wps_presc = [
        {"time": 0.0, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
        {"time": 2.0 * dt, "position_m": [1.5e-6, 0.5e-6, 0.5e-6]},
    ]
    sp_presc = parse_spec(_swimmer_raw(k_exch=2, end_steps=3, jit=False, waypoints=wps_presc))
    with LiveMotorSession(sp_presc, live_ports=False) as s_pr:
        s_pr.advance_to(dt_q, observe=None)
        s_pr.set_rotor_controls(directions={"r0": -1})
        s_pr.advance_to(2.0 * dt_q, observe=None)
        s_pr.set_rotor_controls(directions={"r0": +1})
        s_pr.advance_to(dt, observe=None)
        assert s_pr.step_index == 3 and s_pr.field_step_count == 1
        cp = s_pr.current_port_positions
        assert cp is not None and cp.step_index == 1
        assert cp.positions_m["p0"][0] == pytest.approx(1.0e-6, rel=0.0, abs=1e-15)
        s_pr.advance_to(2.0 * dt, observe=None)
        assert s_pr.field_step_count == 2
        cp2 = s_pr.current_port_positions
        assert cp2 is not None and cp2.step_index == 2
        assert cp2.positions_m["p0"][0] == pytest.approx(1.5e-6, rel=0.0, abs=1e-15)
        end_pr = s_pr.checkpoint.state
        rep_pr = s_pr.export_replay_spec(exact_grid=True)
    off_pr = run_windowed(rep_pr, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert _same_state(end_pr, off_pr.final.state)
