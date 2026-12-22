"""Part 2 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-85 uncoupled drag/direction/N2/FR-81 composition and FR-87 composite interleaving &
fixed-dt guard.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import copy

from cells.definitions.specs import parse_spec
from cells.execution.ledger_pairs import end_pairs
from cells.execution.runner import run
from tests.unit.test_rotary_load_restart import with_x2
from tests.unit.test_rotary_load_runs import same_state


def test_scheduled_uncoupled_drag_direction_n2_and_fr81_exchange_composition():
    """FR-85 compiled end-to-end verification (Tier 3):
    1) Uncoupled scheduled scalar `drag` + scheduled `direction` (+1 -> -1) + nonzero applied
       external torque on BOTH `cells.cycle.ion_rotary_step@1` and `cells.cycle.ion_rotary_serial@1` under FR-72 trapezoid
       + FR-81 `cells.operator.scheduled_bath_composition@1` + FR-71 proton buffer + passive closed reactions,
       verifying W_pop + W_ext == Q_drag (< 1e-12 rel), signed external work flip across gear
       reversal, closed ledgers, and bitwise restart;
    2) N2 implicit-conductance compiled verification with scheduled `direction`, `drag`, and
       nonzero external torque under FR-72 trapezoid heat;
    3) FR-81 `cells.operator.liquid_routing@1` + active rotor with scheduled `direction` reversal and scheduled
       scalar `drag` across the wash event, closing all mass/charge/energy/rotor ledgers and
       restarting bitwise."""
    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_step
    from tests.unit import test_rotary_load_runs as rlr

    # 1. FR-81 cells.operator.scheduled_bath_composition@1 + BOTH monomial & serial uncoupled rotors with
    #    scheduled drag, direction reversal, and nonzero external torque.
    raw1 = rlr._world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012)
    raw1["model"][transporter.MODEL_KEY]["populations"].append(
        dict(
            id="m1",
            host="membrane_0",
            law=ion_rotary_step.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=5e-6,
            roles={"ion": "H"},
            parameters=dict(steps_per_turn=10, load_share=0.5, voltage_share=0.5),
            held_rows=[],
            one_way=True,
        )
    )
    raw1["model"][transporter.MODEL_KEY]["rotors"].append(
        dict(
            id="r1",
            host="membrane_0",
            count=100,
            drag=dict(value=0.05, per="rad_per_s"),
            turned_by="m1",
            external_source="load",
        )
    )
    raw1["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(
            rotor_id="r0",
            torque=[{"time": 0.0, "torque_pN_nm": 10.0}],
            direction=[{"time": 0.0, "direction": 1}, {"time": 0.004, "direction": -1}],
            drag=[{"time": 0.0, "drag": 0.05}, {"time": 0.008, "drag": 0.12}],
        ),
        dict(
            rotor_id="r1",
            torque=[{"time": 0.0, "torque_pN_nm": 8.0}],
            direction=[{"time": 0.0, "direction": 1}, {"time": 0.004, "direction": -1}],
            drag=[{"time": 0.0, "drag": 0.05}, {"time": 0.008, "drag": 0.10}],
        ),
    ]
    raw1["experiment"]["transporter_controls"] = [
        dict(transporter_id="m0", schedule=[{"time": 0.0, "availability": 1.0}]),
        dict(transporter_id="m1", schedule=[{"time": 0.0, "availability": 1.0}]),
    ]
    spec1 = parse_spec(raw1)
    whole1, rows1, res1 = rlr.device_run(spec1)
    diag1 = rlr.host_checks(spec1, rows1)
    assert diag1["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag1["max_rotor_turns_error_rad"] <= 1e-10
    # Both rotors reverse physical angle after t = 4 ms while external work switches sign (+ -> -).
    for idx in (0, 1):
        assert float(rows1[0.004].rotor_angle_rad[idx]) > 0.0
        assert float(rows1[0.008].rotor_angle_rad[idx]) < float(rows1[0.004].rotor_angle_rad[idx])
        wx_pre = float(rows1[0.004].rotor_external_work_pJ[idx] - rows1[0.0].rotor_external_work_pJ[idx])
        wx_post = float(rows1[0.008].rotor_external_work_pJ[idx] - rows1[0.004].rotor_external_work_pJ[idx])
        assert wx_pre > 0.0 and wx_post < 0.0
        f1 = res1.final.state
        wp, wx, qd = (
            float(f1.rotor_population_energy_pJ[idx]),
            float(f1.rotor_external_work_pJ[idx]),
            float(f1.rotor_dissipated_energy_pJ[idx]),
        )
        scale = max(qd, abs(wp) + abs(wx))
        assert abs(wp + wx - qd) / scale <= 1e-12
    ck1 = next(w.final for w in whole1 if abs(float(w.final.time) - 0.004) < 1e-12)
    _, _, res1_ck = rlr.device_run(spec1, ck1)
    assert same_state(res1.final.state, res1_ck.final.state)

    # 2. Compiled N2 implicit-conductance + step-doubled X2 world (standalone @3) with scheduled
    #    direction + drag + nonzero external torque + FR-72 trapezoid heat.
    raw_n2 = copy.deepcopy(raw1)
    raw_n2["model"]["id"] = raw_n2["model"].pop("inner_model")
    raw_n2["model"].pop("operators")
    raw_n2["model"][transporter.MODEL_KEY]["populations"] = raw_n2["model"][transporter.MODEL_KEY]["populations"][:1]
    raw_n2["model"][transporter.MODEL_KEY]["rotors"] = raw_n2["model"][transporter.MODEL_KEY]["rotors"][:1]
    raw_n2["experiment"][transporter.ROTOR_SCHEDULE_KEY] = raw_n2["experiment"][transporter.ROTOR_SCHEDULE_KEY][:1]
    raw_n2["experiment"]["transporter_controls"] = raw_n2["experiment"]["transporter_controls"][:1]
    raw_n2["experiment"].pop("bath_composition_events", None)
    raw_n2["experiment"].pop("reaction_controls", None)
    raw_n2["execution"]["solver"] = "cells.solver.imex_ars222_implicit_conductances@1"
    spec_n2 = parse_spec(with_x2(raw_n2))
    res_n2 = run(spec_n2)
    assert res_n2.final.energy_check.counted_q.size > 0
    assert all(abs(r) <= t for r, t in end_pairs(res_n2).values())
    fn2 = res_n2.final.state
    wp, wx, qd = (
        float(fn2.rotor_population_energy_pJ[0]),
        float(fn2.rotor_external_work_pJ[0]),
        float(fn2.rotor_dissipated_energy_pJ[0]),
    )
    assert abs(wp + wx - qd) / max(qd, abs(wp) + abs(wx)) <= 1e-12
    ck_n2 = res_n2.checkpoint_at(0.004)
    res_n2_ck = run(spec_n2, ck_n2)
    assert same_state(res_n2.final.state, res_n2_ck.final.state)
    assert res_n2.final.energy_check.same(res_n2_ck.final.energy_check)

    # 3. FR-81 cells.operator.liquid_routing@1 + active rotor with scheduled direction reversal and drag schedule.
    raw2 = rlr._world2_liquid_routing_and_rotor(dt=1e-3, end=0.012)
    raw2["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(
            rotor_id="r0",
            torque=[{"time": 0.0, "torque_pN_nm": 0.0}],
            direction=[
                {"time": 0.0, "direction": 1},
                {"time": 0.004, "direction": -1},
                {"time": 0.008, "direction": 1},
            ],
            drag=[{"time": 0.0, "drag": 0.05}, {"time": 0.004, "drag": 0.10}],
        )
    ]
    spec2 = parse_spec(raw2)
    whole2, rows2, res2 = rlr.device_run(spec2)
    diag2 = rlr.host_checks(spec2, rows2)
    assert diag2["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag2["max_rotor_turns_error_rad"] <= 1e-10
    f2 = res2.final.state
    dtheta0 = float(rows2[0.004].rotor_angle_rad[0])
    dtheta1 = float(rows2[0.008].rotor_angle_rad[0] - rows2[0.004].rotor_angle_rad[0])
    dtheta2 = float(f2.rotor_angle_rad[0] - rows2[0.008].rotor_angle_rad[0])
    assert dtheta0 != 0.0 and dtheta0 * dtheta1 < 0.0 and dtheta1 * dtheta2 < 0.0
    assert (
        abs(float(f2.rotor_population_energy_pJ[0]) - float(f2.rotor_dissipated_energy_pJ[0]))
        / float(f2.rotor_dissipated_energy_pJ[0])
        <= 1e-12
    )
    ck2 = next(w.final for w in whole2 if abs(float(w.final.time) - 0.004) < 1e-12)
    _, _, res2_ck = rlr.device_run(spec2, ck2)
    assert same_state(f2, res2_ck.final.state)


def test_live_motor_session_composite_interleaving_and_fixed_dt_guard(tmp_path):
    """FR-87 compiled composite operator interleaving & fixed-dt guard (Tier 3):
    1) `cells.operator.scheduled_bath_composition@1` + `cells.operator.local_species_reactions@1`
       interleaved with an off-grid live motor switch matching offline FR-85 replay bit-for-bit;
    2) `cells.operator.continuum_field_exchange@1` admits off-grid and on-grid live motor switches
       with a fixed field clock and 0-ULP FR-85 replay parity;
    3) `cells.operator.liquid_routing@1` admits on-grid live motor switches with 0-ULP FR-85
       replay parity while refusing off-grid marks fail-closed."""
    import math

    import pytest

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from tests.unit import test_rotary_load_runs as rlr
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    policy = WindowPolicy(window_steps=16, row_checks="device")

    # 1. cells.operator.scheduled_bath_composition@1 + passive closed reaction + off-grid live motor switch.
    raw_bath = rlr._world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012)
    raw_bath["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    with LiveMotorSession(parse_spec(raw_bath), policy=policy) as sess_b:
        assert sess_b.fixed_dt_operators == ()
        sess_b.advance_to(0.00237, observe="end")
        sess_b.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.12})
        # Spans scheduled bath composition switches inside [0.00237, 0.012].
        sess_b.advance_to(0.012, observe="end")
        assert sess_b.compile_count == 1
        replay_b = sess_b.export_replay_spec(exact_grid=True)
        end_b = sess_b.checkpoint.state
    off_b = run_windowed(replay_b, policy=policy)
    assert same_state(end_b, off_b.final.state)

    # 2. cells.operator.continuum_field_exchange@1: Change 1 exact motor timing with fixed field clock
    #    (compiled jit=True + DeviceRowChecks: complete mid-step reversal inside step 2, mid-step snapshot
    #    0-ULP continuation, exact_grid=True & False 0-ULP replay, host == DeviceRowChecks 0-ULP parity,
    #    compile_count == 1, row_checks_compile_count == 1).
    ln10 = math.log(10.0)
    c0_mM = 1000.0
    v_cell, v_bath, v_vox = 1.0, 1e6, 1.0
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b, pk_ha = 7.2, 7.0
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_bath0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=0.5, P_prod=0.8, HA=2.0, A=2.0)
    bath_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=5.0, P_prod=0.5, HA=0.1, A=0.1)
    port_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=2.0, P_prod=0.5, HA=0.1, A=0.1)
    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0, HA=0, A=-1)
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)
    perm_bath = {s: 0.0 for s in valences}
    perm_bath["K"] = 5e-10
    perm_port = {s: 0.0 for s in valences}

    raw_cfe = {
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
                dict(id="P_prod", valence=0, standard_mu_RT=-0.5),
                dict(id="HA", valence=0, standard_mu_RT=-pk_ha * ln10),
                dict(id="A", valence=-1, standard_mu_RT=0.0),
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
    raw_cfe = cs.frozen_definition(raw_cfe)
    listed = [
        dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="HA", moieties={"H": 1, "A": 1}, standard_mu_RT=-pk_ha * ln10, catalogue=None, evidence=None),
        dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(
            id="sub_iso", sites={"cells": ["cell_0"]}, reactants={"S": 1}, products={"P_prod": 1},
            law=sr.PASSIVE_LAW, forward_rate_per_s=5.0, factors=[],
        ),
        dict(
            id="acid_eq", sites={"cells": ["cell_0"]}, reactants={"HA": 1}, products={"H": 1, "A": 1},
            law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[],
        ),
    ]
    raw_cfe = rfx.with_reactions(
        raw_cfe, listed, rxs, [("sub_iso", None, [(0.0, 1.0)]), ("acid_eq", None, [(0.0, 1.0)])], c0=c0_mM
    )
    raw_cfe["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [6, 4, 1],
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [10e-6, 10e-6, 10e-6],
                "boundaries": {
                    "x_low": {"kind": "periodic"},
                    "x_high": {"kind": "periodic"},
                    "y_low": {"kind": "periodic"},
                    "y_high": {"kind": "periodic"},
                    "z_low": {"kind": "neumann"},
                    "z_high": {"kind": "neumann"},
                },
            },
            "species": [
                {
                    "id": "S",
                    "diffusivity_m2_per_s": 1e-10,
                    "initial": {"form": "uniform", "concentration_mM": 2.0},
                    "catalogue": None,
                    "evidence": None,
                }
            ],
            "ports": [
                {
                    "id": "p0",
                    "outside_node": "port_0",
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": 2,
                    "initial_position_m": [10e-6, 15e-6, 5e-6],
                }
            ],
        }
    )
    raw_cfe["experiment"][cfe.TRAJECTORIES_KEY] = {
        "p0": [
            {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
            {"time": 0.008, "position_m": [30e-6, 20e-6, 5e-6]},
        ]
    }
    snap_cfe_mid = tmp_path / "snap_cfe_mid"
    with LiveMotorSession(parse_spec(raw_cfe), policy=policy) as sess_c:
        assert sess_c.fixed_dt_operators == ()
        sess_c.advance_to(0.00237, observe="end")
        assert sess_c.field_step_count == 2
        assert abs(float(sess_c.field_substep_elapsed_s) - 0.00037) <= 1e-15
        sess_c.save_snapshot(snap_cfe_mid)
        sess_c.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.10})
        # Complete short reversal strictly inside field step 2 [0.002, 0.003]:
        sess_c.advance_to(0.00262, observe="end")
        assert sess_c.field_step_count == 2
        assert abs(float(sess_c.field_substep_elapsed_s) - 0.00062) <= 1e-15
        sess_c.set_rotor_controls(directions={"r0": 1}, drag={"r0": 0.10})
        sess_c.advance_to(0.004, observe="end")
        assert sess_c.field_step_count == 4 and sess_c.field_substep_elapsed_s == 0.0
        sess_c.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.10})
        sess_c.advance_to(0.008, observe="end")
        assert sess_c.field_step_count == 8 and sess_c.field_substep_elapsed_s == 0.0
        assert sess_c.compile_count == 1
        assert sess_c.row_checks_compile_count == 1
        replay_c = sess_c.export_replay_spec(exact_grid=True)
        replay_c_loose = sess_c.export_replay_spec(exact_grid=False)
        end_c = sess_c.checkpoint.state
    off_c = run_windowed(replay_c, policy=policy)
    off_c_loose = run_windowed(replay_c_loose, policy=policy)
    off_c_host = run_windowed(replay_c, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert same_state(end_c, off_c.final.state)
    assert same_state(end_c, off_c_loose.final.state)
    assert same_state(end_c, off_c_host.final.state)
    with LiveMotorSession.load_snapshot(snap_cfe_mid, policy=policy) as sess_c_res:
        assert sess_c_res.field_step_count == 2
        assert abs(float(sess_c_res.field_substep_elapsed_s) - 0.00037) <= 1e-15
        sess_c_res.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.10})
        sess_c_res.advance_to(0.00262, observe="end")
        sess_c_res.set_rotor_controls(directions={"r0": 1}, drag={"r0": 0.10})
        sess_c_res.advance_to(0.004, observe="end")
        sess_c_res.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.10})
        sess_c_res.advance_to(0.008, observe="end")
        assert sess_c_res.compile_count == 1
        assert sess_c_res.row_checks_compile_count == 1
        assert same_state(end_c, sess_c_res.checkpoint.state)

    # 3. cells.operator.liquid_routing@1: off-grid refused fail-closed, on-grid matches 0-ULP.
    raw_lr = rlr._world2_liquid_routing_and_rotor(dt=1e-3, end=0.012)
    raw_lr["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    with LiveMotorSession(parse_spec(raw_lr), policy=policy) as sess_l:
        assert sess_l.fixed_dt_operators == ("cells.operator.liquid_routing@1",)
        with pytest.raises(ConfigError, match="live_session_off_grid_fixed_dt_operator"):
            sess_l.advance_to(0.00237)
        assert sess_l.time == 0.0 and sess_l.step_index == 0 and sess_l.compile_count == 0
        sess_l.advance_to(0.004, observe="end")
        sess_l.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.10})
        sess_l.advance_to(0.012, observe="end")
        assert sess_l.compile_count == 1
        replay_l = sess_l.export_replay_spec(exact_grid=True)
        end_l = sess_l.checkpoint.state
    off_l = run_windowed(replay_l, policy=policy)
    assert same_state(end_l, off_l.final.state)
