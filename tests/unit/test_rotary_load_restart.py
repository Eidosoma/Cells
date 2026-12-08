"""FR-61 and FR-62's restart across two processes under X2 (docs/ROTARY_LOAD_DESIGN.md §15), tier 3.

The rotary-load protocol's B3 and its TABLE.md §3's registered path: world C, world B's turned
rotor and pool on @3 alone (tests/unit/test_rotary_load_runs.py's world B without the compartments'
declaration, the form a registered run takes), runs under X2; its checkpoint at the breakpoint,
X2's record with it, is written to a snapshot and loaded in a second process, which compiles its
programs again, runs to the end and writes its final checkpoint. Its state and X2's record are the
whole run's, bit for bit. That rests on programs compiled again giving the same bits (one machine,
one thread, one build), which this row shows before the registration tag, as the protocol owes.
(In one process a restart is world B's row in test_rotary_load_runs.py, and X2's record across
one is its own tests'.) The end-of-run pairs give X2's pair for the energy ledger.

Its reason: the registered restart's path, owed by the protocol (B3). Its seconds: about 370 to
430, measured on one CPU beside other jobs, nearly all of it X2's compile in each process; so it is
in tier 3 (the lead's ruling of 29 November 2026), run weekly and deliberately before the
registration tag.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from cells.definitions.energy_check_spec import CHECK_ID
from cells.definitions.specs import parse_spec
from cells.execution.ledger_pairs import end_pairs
from cells.execution.runner import run
from cells.records.io import load_snapshot, write_snapshot
from tests.unit.test_rotary_load_runs import BREAK, same_state, world_b

ROOT = Path(__file__).resolve().parents[2]


def world_c():
    """World B's cell and pool on @3 alone, without the compartments' declaration: the form a
    registered run takes, and the smaller program for X2's two compiles."""
    raw = world_b()
    m = raw["model"]
    m["id"] = m.pop("inner_model")
    m.pop("operators")
    return raw


def with_x2(raw):
    out = copy.deepcopy(raw)
    out["execution"]["energy_check"] = {"check": CHECK_ID, "integration_error_cap": 2e-3}
    return out


SECOND_PROCESS = """
import sys
from pathlib import Path

from cells.execution.runner import run
from cells.records.io import load_snapshot, write_snapshot

root = Path(sys.argv[1])
saved = load_snapshot(root / "breakpoint")
result = run(saved.spec, saved.checkpoint)
write_snapshot(root / "final", result.spec, result.final)
print("done")
"""


def test_the_restart_across_two_processes_continues_bit_for_bit_with_its_x2_record(tmp_path):
    """World C (world B's turned rotor and pool on @3 alone) under X2, the protocol's B3: the
    registered path, the checkpoint at the breakpoint, X2's record with it, written to a snapshot
    and loaded in a second process that compiles its programs again, ends bit for bit where the
    whole run ends, X2's record included. (In one process a restart is world B's row above, and X2's
    record across one is its own tests'.) The end-of-run pairs give X2's pair for the energy
    ledger. One X2 compile in each process, both in the built-in registries, as the registered
    path's: about 370 to 430 s, nearly all of it the two compiles."""
    spec = parse_spec(with_x2(world_c()))
    whole = run(spec)
    checkpoint = whole.checkpoint_at(BREAK)
    pairs = end_pairs(whole)
    assert abs(pairs["energy"][0]) <= pairs["energy"][1]
    write_snapshot(tmp_path / "breakpoint", spec, checkpoint)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
    )
    done = subprocess.run(
        [sys.executable, "-B", "-c", SECOND_PROCESS, str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=1200, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-4000:]
    saved = load_snapshot(tmp_path / "final")
    assert saved.checkpoint.step_index == whole.final.step_index
    assert same_state(whole.final.state, saved.checkpoint.state)
    assert whole.final.energy_check.same(saved.checkpoint.energy_check)
    json.dumps(saved.checkpoint.energy_check.to_dict())  # A finite record, as stored.


def test_scheduled_bath_switch_beside_rotor_passes_step_doubled_x2():
    """FR-81 Arm 1a under step-doubled X2 across both scheduled bath switches, agreeing bit for bit
    with the non-X2 device-checked trajectory."""
    from tests.unit import test_rotary_load_runs as rlr

    spec_1a = parse_spec(rlr._world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012))
    _, _, res_1a = rlr.device_run(spec_1a)
    raw_1a_x2 = rlr._with_x2(rlr._world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012))
    res_1a_x2 = run(parse_spec(raw_1a_x2))
    assert res_1a_x2.final.energy_check.counted_q.size > 0
    assert same_state(res_1a.final.state, res_1a_x2.final.state)


def _fr85_coupled_buffered_world(
    *,
    dt=1e-3,
    end=0.024,
    direction_schedule=None,
    resistance_schedule=None,
):
    """5-shaft coupled SPD ion_rotary_serial@1 on a finite buffered membrane (FR-71) with passive
    proton leak, passive closed reaction, and trapezoid heat (FR-72), zero external torque."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.operators import species_reactions as sr
    from validation.tissue import pump_water_fixtures as wfx
    from validation.tissue import species_reactions_fixtures as rfx

    ln10 = math.log(10.0)
    c0 = 1000.0

    def h_of(ph):
        return c0 * 10.0 ** (-ph)

    raw = copy.deepcopy(wfx.heredity_cell("D", dt=dt, end_time=end))
    raw["experiment"]["observation_times"] = [0.0, 0.008, 0.012, 0.016, end]
    m = raw["model"]
    m["temperature_K"] = 310.15
    cell = m["cells"][0]["id"]
    patch = m["membranes"][0]["id"]
    m["standard_concentration_mM"] = c0
    for s in m["species"]:
        s["standard_mu_RT"] = 0.0
    m["species"] += [
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B1", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.2 * ln10),
        dict(id="HA", valence=0, standard_mu_RT=-7.0 * ln10),
        dict(id="A", valence=-1, standard_mu_RT=0.0),
    ]
    h0, k1 = h_of(7.4), h_of(7.2)
    heq = h0 + 25.0 * h0 / (h0 + k1)
    for node, h_c, b_c in (
        (m["cells"][0], heq, 25.0),
        (m["extracellular"][0], h_of(7.0), 1e-9),
    ):
        v = node["volume_pL"]
        node["initial_amount_fmol"] |= dict(H=h_c * v, B1=b_c * v, HA=2.0 * v, A=1.0 * v)
        node["fixed_charge_equivalent_fmol"] -= (h_c - b_c - 1.0) * v
    m["channels"] = []
    for p in m["membranes"]:
        p["pump"] = None
        p["permeability_m_per_s"] |= dict.fromkeys(("H", "B1", "HA", "A"), 0.0)
    raw["execution"]["material_balance_atol_fmol"] |= dict.fromkeys(
        ("H", "B1", "HA", "A"), 1e-10
    )
    for grp in ("channel_controls", "pump_controls", "calcium_pump_controls"):
        raw["experiment"][grp] = []
    m[proton_buffer.MODEL_KEY] = [
        dict(
            read_id="cells.kind.rapid_proton_buffer@1",
            proton_row="H",
            buffers={cell: ["B1"]},
            k_on_per_mM_s={"B1": 1e8},
        )
    ]
    m[passive_routes.MODEL_KEY] = [
        dict(
            id="h_leak",
            patch=patch,
            law=passive_routes.LEAK_LAW_ID,
            species="H",
            permeability_m_per_s=1e-9,
        )
    ]
    r_diag, r_off = 0.151965111605, -0.005838638395
    r_nom = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    m[transporter.MODEL_KEY] = dict(
        populations=[
            dict(
                id=f"m{i}",
                host=patch,
                law=ion_rotary_serial.DECLARED_ID,
                orientation={"N": "a"},
                capacity_fmol_s=3.612854493341793e-5,
                roles={"ion": "H"},
                parameters=dict(
                    steps_per_turn=60,
                    intermediate_energy_kT=3.200827785449053,
                    inhibition_k_mM=6.705810166865249e-4,
                ),
                held_rows=[],
                one_way=True,
            )
            for i in range(5)
        ],
        rotors=[
            dict(
                id=f"r{i}",
                host=patch,
                count=1,
                drag=dict(value=r_diag, per="rad_per_s"),
                turned_by=f"m{i}",
            )
            for i in range(5)
        ],
        rotor_couplings=[
            dict(
                id="coupled_5",
                rotors=[f"r{i}" for i in range(5)],
                resistance=dict(per="rad_per_s", matrix=r_nom),
            )
        ],
    )
    m["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
    if direction_schedule is not None:
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = direction_schedule
    if resistance_schedule is not None:
        raw["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = resistance_schedule
    raw["experiment"]["transporter_controls"] = [
        dict(transporter_id=f"m{i}", schedule=[dict(time=0.0, availability=1.0)]) for i in range(5)
    ]
    listed = [
        dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(
            id="HA",
            moieties={"H": 1, "A": 1},
            standard_mu_RT=-7.0 * ln10,
            catalogue=None,
            evidence=None,
        ),
        dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(
            id="ha",
            sites={"cells": [cell]},
            reactants={"HA": 1},
            products={"H": 1, "A": 1},
            law=sr.PASSIVE_LAW,
            forward_rate_per_s=2.0,
            factors=[],
        ),
    ]
    return rfx.with_reactions(
        cs.frozen_definition(raw), listed, rxs, [("ha", None, [(0.0, 1.0)])], c0=c0
    )


def test_scheduled_coupled_direction_and_resistance_compiled_convergence_and_restart():
    """FR-85 compiled end-to-end verification (Tier 3):
    1) 5-shaft coupled SPD `cells.cycle.ion_rotary_serial@1` on a buffered membrane (FR-71) + passive leak +
       passive closed reaction + `cells.heat.trapezoid_nonnegative@1` (FR-72), across 3 intervals
       (0-8-16-24 ms): [+1]*5 (R_nom) -> [-1,+1,+1,+1,+1] (R_rev) -> [+1]*5 (R_nom), zero external
       torque. Verifies signed speed reversal with inward proton transport in all 3 intervals,
       neighbor reciprocal coupling, zero edge impulse, motor_work == viscous_dissipation (< 1e-12
       rel), closed rotor_turns/rotor_energy/energy ledgers (device + host + end_pairs), dt/2
       convergence, bitwise checkpoint restart at switch edge (8 ms) and mid-interval (12 ms), and
       branch_checkpoint at 8 ms;
    2) Independent scheduled coupled SPD resistance (R_nom -> 2x R_nom -> R_nom, fixed +1 dir, zero
       external torque) on the same buffered membrane world, verifying slowing under 2x resistance,
       zero edge impulse, < 1e-12 work/dissipation closure, and bitwise restart."""
    import numpy as np

    from cells.execution.runner import branch_checkpoint
    from tests.unit import test_rotary_load_runs as rlr

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_nom = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    r_rev = [
        [
            (1.12 * r_diag if i == 0 else 1.04 * r_diag)
            if i == j
            else (0.85 * r_off if (i == 0 or j == 0) else 1.05 * r_off)
            for j in range(5)
        ]
        for i in range(5)
    ]
    r_2x = [[2.0 * v for v in row] for row in r_nom]

    dir_sched = [
        dict(
            rotor_id="r0",
            direction=[
                {"time": 0.0, "direction": 1},
                {"time": 0.008, "direction": -1},
                {"time": 0.016, "direction": 1},
            ],
        )
    ]
    res_sched_rev = [
        dict(
            coupling_id="coupled_5",
            resistance=[
                {"time": 0.0, "matrix": r_nom},
                {"time": 0.008, "matrix": r_rev},
                {"time": 0.016, "matrix": r_nom},
            ],
        )
    ]

    # Arm 1: Regulated direction reversal + state-dependent SPD resistance, zero external torque.
    spec = parse_spec(
        _fr85_coupled_buffered_world(
            dt=1e-3, end=0.024, direction_schedule=dir_sched, resistance_schedule=res_sched_rev
        )
    )
    whole, rows, result = rlr.device_run(spec)
    diag = rlr.host_checks(spec, rows)
    assert diag["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag["max_rotor_turns_error_rad"] <= 1e-10
    pairs = end_pairs(result)
    assert {"rotor_energy", "rotor_turns", "energy"} <= set(pairs)
    assert all(abs(r) <= t for r, t in pairs.values())

    # Check readouts at t = 0.0, 0.008 (reversed), 0.016 (restored) from window observations.
    obs_speed, obs_torque = {}, {}
    for w in whole:
        for k, t in enumerate(np.asarray(w.observations.times)):
            obs_speed[round(float(t), 6)] = np.asarray(w.observations.rotor_speed_rad_s[k])
            obs_torque[round(float(t), 6)] = np.asarray(w.observations.rotor_population_torque_pN_nm[k])
    # Shaft 0 physical speed reverses (+ -> - -> +), while neighbors stay positive and shift.
    assert float(obs_speed[0.0][0]) > 0.0
    assert float(obs_speed[0.008][0]) < 0.0
    assert float(obs_speed[0.016][0]) > 0.0
    assert np.all(obs_speed[0.008][1:] > 0.0)
    assert float(obs_speed[0.008][1]) < float(obs_speed[0.0][1])
    assert float(obs_torque[0.0][0]) > 0.0
    assert float(obs_torque[0.008][0]) < 0.0
    assert float(obs_torque[0.016][0]) > 0.0

    # All 5 motors keep strictly positive inward proton transport across every step in all 3
    # intervals, zero external work, strictly non-negative per-shaft drag heat, and zero edge
    # impulse across t = 8 ms and t = 16 ms.
    times = sorted(rows)
    for t_a, t_b in zip(times[:-1], times[1:], strict=True):
        a, b = rows[t_a], rows[t_b]
        assert np.all(np.asarray(b.cycle_count[0] - a.cycle_count[0]) > 0.0)
        assert np.all(np.asarray(b.rotor_dissipated_energy_pJ - a.rotor_dissipated_energy_pJ) >= 0.0)
        np.testing.assert_array_equal(np.asarray(b.rotor_external_work_pJ), np.zeros(5))
    # Continuity across switch edges: step increment immediately before/after 8 ms and 16 ms
    # matches O(dt) rates with no step jump (ratio bounded tightly).
    for edge in (0.008, 0.016):
        idx = min(range(len(times)), key=lambda i: abs(times[i] - edge))
        assert abs(times[idx] - edge) < 1e-12
        r_prev, r_edge, r_next = rows[times[idx - 1]], rows[times[idx]], rows[times[idx + 1]]
        for field in ("cycle_count", "rotor_population_energy_pJ", "rotor_dissipated_energy_pJ"):
            inc_before = np.abs(np.asarray(getattr(r_edge, field) - getattr(r_prev, field)))
            inc_after = np.abs(np.asarray(getattr(r_next, field) - getattr(r_edge, field)))
            assert np.all(inc_after <= 2.5 * inc_before + 1e-18), (edge, field)
        dtheta_before = np.abs(np.asarray(r_edge.rotor_angle_rad - r_prev.rotor_angle_rad))
        dtheta_after = np.abs(np.asarray(r_next.rotor_angle_rad - r_edge.rotor_angle_rad))
        assert np.all(dtheta_after <= 2.5 * dtheta_before + 1e-12)

    f = result.final.state
    assert float(rows[0.008].rotor_angle_rad[0]) > 0.0
    assert float(rows[0.016].rotor_angle_rad[0]) < float(rows[0.008].rotor_angle_rad[0])
    assert float(f.rotor_angle_rad[0]) > float(rows[0.016].rotor_angle_rad[0])
    w_motor = float(np.sum(f.rotor_population_energy_pJ))
    q_drag = float(np.sum(f.rotor_dissipated_energy_pJ))
    assert abs(w_motor - q_drag) / q_drag <= 1e-12

    # Bitwise checkpoint restart RIGHT AT switch edge t = 8 ms AND mid-interval t = 12 ms.
    for restart_t in (0.008, 0.012):
        ck = next(w.final for w in whole if abs(float(w.final.time) - restart_t) < 1e-12)
        _, _, resumed = rlr.device_run(spec, ck)
        assert same_state(f, resumed.final.state), restart_t

    # branch_checkpoint at t = 8 ms: keep shaft 0 at +1 with R_nom after t = 8 ms.
    dir_branch = [dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 1}])]
    res_branch = [dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": r_nom}])]
    spec_br = parse_spec(
        _fr85_coupled_buffered_world(
            dt=1e-3, end=0.024, direction_schedule=dir_branch, resistance_schedule=res_branch
        )
    )
    ck8 = next(w.final for w in whole if abs(float(w.final.time) - 0.008) < 1e-12)
    branched_ck = branch_checkpoint(spec, ck8, spec_br)
    _, _, br_res = rlr.device_run(spec_br, branched_ck)
    assert float(br_res.final.state.rotor_angle_rad[0]) > float(f.rotor_angle_rad[0])
    assert all(abs(r) <= t for r, t in end_pairs(br_res).values())

    # dt/2 convergence (dt = 0.5 ms vs dt = 1.0 ms; reuses the compiled ScheduledRotorEntry!).
    spec_half = parse_spec(
        _fr85_coupled_buffered_world(
            dt=5e-4, end=0.024, direction_schedule=dir_sched, resistance_schedule=res_sched_rev
        )
    )
    _, _, res_half = rlr.device_run(spec_half)
    np.testing.assert_allclose(
        np.asarray(f.rotor_angle_rad),
        np.asarray(res_half.final.state.rotor_angle_rad),
        rtol=1e-4,
        atol=1e-9,
    )

    # Arm 2: Independent scheduled coupled SPD resistance (R_nom -> 2x R_nom -> R_nom, fixed +1 dir).
    res_sched_2x = [
        dict(
            coupling_id="coupled_5",
            resistance=[
                {"time": 0.0, "matrix": r_nom},
                {"time": 0.008, "matrix": r_2x},
                {"time": 0.016, "matrix": r_nom},
            ],
        )
    ]
    spec_2x = parse_spec(
        _fr85_coupled_buffered_world(dt=1e-3, end=0.024, resistance_schedule=res_sched_2x)
    )
    whole_2x, rows_2x, res_2x = rlr.device_run(spec_2x)
    diag_2x = rlr.host_checks(spec_2x, rows_2x)
    assert diag_2x["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_2x["max_rotor_turns_error_rad"] <= 1e-10
    assert all(abs(r) <= t for r, t in end_pairs(res_2x).values())
    d0 = np.asarray(rows_2x[0.008].rotor_angle_rad - rows_2x[0.0].rotor_angle_rad)
    d1 = np.asarray(rows_2x[0.016].rotor_angle_rad - rows_2x[0.008].rotor_angle_rad)
    d2 = np.asarray(rows_2x[0.024].rotor_angle_rad - rows_2x[0.016].rotor_angle_rad)
    assert np.all(d1 < 0.8 * d0) and np.all(d2 > 1.2 * d1)
    f2x = res_2x.final.state
    np.testing.assert_array_equal(np.asarray(f2x.rotor_external_work_pJ), np.zeros(5))
    assert (
        abs(float(np.sum(f2x.rotor_population_energy_pJ)) - float(np.sum(f2x.rotor_dissipated_energy_pJ)))
        / float(np.sum(f2x.rotor_dissipated_energy_pJ))
        <= 1e-12
    )
    ck8_2x = next(w.final for w in whole_2x if abs(float(w.final.time) - 0.008) < 1e-12)
    _, _, res_2x_ck = rlr.device_run(spec_2x, ck8_2x)
    assert same_state(f2x, res_2x_ck.final.state)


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
