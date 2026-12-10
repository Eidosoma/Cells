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


def test_live_motor_session_fr85_parity_split_checkpoint_and_planted_faults(tmp_path):
    """FR-87 compiled end-to-end verification (Tier 3):
    1) 5-shaft coupled SPD `cells.cycle.ion_rotary_serial@1` on a buffered membrane (FR-71) +
       passive proton leak + passive closed reaction + `cells.heat.trapezoid_nonnegative@1` (FR-72),
       zero external torque, driven online through `LiveMotorSession` (`WindowPolicy(window_steps=32,
       row_checks='device')`) across mixed off-grid and on-grid marks (0.00437, 0.008, 0.01163, 0.016)
       with CCW -> 1-CW + R_rev -> CCW + R_nom:
       - 0-ULP bitwise parity against offline FR-85 `windows.run_windowed(export_replay_spec())`
         and `< 1e-14` parity against `runner.run(export_replay_spec())`;
       - live `observe()` after each switch matches offline observations to `< 1e-14`;
       - inward proton transport across all intervals, zero external work, continuous unwrapped
         angles with zero edge impulse, nonnegative Cholesky drag heat, group-total viscous heat
         == total motor work (`<= 1e-12` rel), and closed `end_pairs`;
       - `compile_count == 1` and `row_checks_compile_count == 1`;
    2) Split-checkpoint save/load (`save_snapshot` / `LiveMotorSession.load_snapshot`) both BEFORE
       and AFTER `set_rotor_controls` at off-grid mark `t = 0.00437 s`, resuming to `0.016 s` with
       0-ULP bitwise identity and identical `export_fr85_controls()`;
    3) Planted faults: 1-step-late stale control decisively caught by FR-85 parity witness, and
       mid-session invalid updates fail closed with zero state corruption."""
    import numpy as np
    import pytest

    from cells.definitions.specs import ConfigError
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed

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

    raw = _fr85_coupled_buffered_world(dt=1e-3, end=0.016)
    raw["experiment"]["observation_times"] = [0.0, 0.008, 0.016]
    spec = parse_spec(raw)
    policy = WindowPolicy(window_steps=32, row_checks="device")

    # 1. Online session across mixed off-grid & on-grid marks with pre- & post-switch snapshots.
    with LiveMotorSession(spec, policy=policy) as session:
        obs_t0 = session.observe()
        seg1 = session.advance_to(0.00437, observe="end")
        assert seg1.end_time == 0.00437 and seg1.executed_steps == 5
        st_t1 = seg1.checkpoint.state

        # Save PRE-switch off-grid snapshot.
        pre_dir = session.save_snapshot(tmp_path / "ckpt_pre_offgrid")

        # Mid-session planted invalid controls: fail closed with zero state/control corruption.
        bad_non_spd = [[-0.1 if i == j else 0.0 for j in range(5)] for i in range(5)]
        ctrl_before = session.current_controls
        for bad_call in (
            lambda: session.set_rotor_controls(directions={"r0": 0}),
            lambda: session.set_rotor_controls(coupling_resistance=bad_non_spd),
            lambda: session.set_rotor_controls(drag={"r0": 0.2}),
            lambda: session.advance_to(0.002),
        ):
            with pytest.raises(ConfigError):
                bad_call()
        assert session.current_controls == ctrl_before
        assert same_state(session.checkpoint.state, st_t1)

        # Apply live reversal + modified SPD resistance at off-grid t1 = 0.00437.
        session.set_rotor_controls(directions={"r0": -1}, coupling_resistance=r_rev)
        obs_t1 = session.observe()

        # Save POST-switch off-grid snapshot.
        post_dir = session.save_snapshot(tmp_path / "ckpt_post_offgrid")

        # On-grid inspection mark without control change.
        seg2 = session.advance_to(0.008, observe="end")
        assert seg2.end_time == 0.008 and seg2.executed_steps == 4
        st_t2 = seg2.checkpoint.state

        # Off-grid mark t3 = 0.01163 -> restore (+1, R_nom).
        seg3 = session.advance_to(0.01163, observe="end")
        assert seg3.end_time == 0.01163 and seg3.executed_steps == 4
        st_t3 = seg3.checkpoint.state
        session.set_rotor_controls(directions={"r0": 1}, coupling_resistance=r_nom)
        obs_t3 = session.observe()

        # Advance to on-grid end t4 = 0.016 via advance_by.
        seg4 = session.advance_by(0.016 - 0.01163, observe="end")
        assert seg4.end_time == 0.016 and seg4.executed_steps == 5
        st_end = seg4.checkpoint.state

        assert session.compile_count == 1
        assert session.row_checks_compile_count == 1
        assert session.row_checks_report is not None
        assert session.row_checks_report["host_decided"]["failed"] == 0

        pairs = end_pairs(session)
        assert {
            "local",
            "outside",
            "total",
            "charge",
            "electrode",
            "reservoir_work",
            "energy",
            "rotor_energy",
            "rotor_turns",
        } <= set(pairs)
        assert all(abs(res) <= tol for res, tol in pairs.values())

        exported_ctrl = session.export_fr85_controls()
        replay_spec = session.export_replay_spec(
            exact_grid=True, observation_times=[0.0, 0.00437, 0.008, 0.01163, 0.016]
        )
        live_step_index = session.step_index
        live_time = session.time

    # Offline FR-85 replay: 0-ULP bitwise parity against run_windowed AND < 1e-14 vs runner.run.
    off_win = run_windowed(replay_spec, policy=policy)
    assert off_win.final.step_index == live_step_index and off_win.final.time == live_time
    assert same_state(st_end, off_win.final.state)

    off_run = run(replay_spec)
    assert off_run.final.step_index == live_step_index and off_run.final.time == live_time
    for field_name in st_end._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(st_end, field_name)),
            np.asarray(getattr(off_run.final.state, field_name)),
            rtol=1e-14,
            atol=1e-15,
            err_msg=field_name,
        )

    # Live observe() right after each switch matches offline runner observations to < 1e-14.
    obs_idx = {round(float(t), 6): k for k, t in enumerate(np.asarray(off_run.observations.times))}
    for obs_live, t_key in ((obs_t0, 0.0), (obs_t1, 0.00437), (obs_t3, 0.01163)):
        k = obs_idx[t_key]
        for col in ("rotor_speed_rad_s", "rotor_population_torque_pN_nm", "cycle_rate_fmol_s"):
            np.testing.assert_allclose(
                np.asarray(getattr(obs_live, col)[0]),
                np.asarray(getattr(off_run.observations, col)[k]),
                rtol=1e-14,
                atol=1e-15,
                err_msg=(t_key, col),
            )
    # Physical sign reversal on shaft 0 (+ -> - -> +) while neighbors stay positive.
    assert float(obs_t0.rotor_speed_rad_s[0, 0]) > 0.0
    assert float(obs_t1.rotor_speed_rad_s[0, 0]) < 0.0
    assert float(obs_t3.rotor_speed_rad_s[0, 0]) > 0.0
    assert np.all(np.asarray(obs_t1.rotor_speed_rad_s[0, 1:]) > 0.0)

    # Conservation & continuity across segments.
    seg_states = (st_t1, st_t2, st_t3, st_end)
    prev_cyc = np.zeros(5)
    prev_q = np.zeros(5)
    for s_cur in seg_states:
        cyc = np.asarray(s_cur.cycle_count[0])
        q_d = np.asarray(s_cur.rotor_dissipated_energy_pJ)
        assert np.all(cyc > prev_cyc)
        assert np.all(q_d >= prev_q)
        np.testing.assert_array_equal(np.asarray(s_cur.rotor_external_work_pJ), np.zeros(5))
        prev_cyc, prev_q = cyc, q_d
    assert float(st_t1.rotor_angle_rad[0]) > 0.0
    assert float(st_t3.rotor_angle_rad[0]) < float(st_t1.rotor_angle_rad[0])
    assert float(st_end.rotor_angle_rad[0]) > float(st_t3.rotor_angle_rad[0])
    w_motor = float(np.sum(st_end.rotor_population_energy_pJ))
    q_drag = float(np.sum(st_end.rotor_dissipated_energy_pJ))
    assert abs(w_motor - q_drag) / q_drag <= 1e-12

    # 2a. Split-checkpoint reload POST-switch at off-grid t1 = 0.00437 -> 0-ULP bitwise identity.
    with LiveMotorSession.load_snapshot(post_dir, policy=policy) as res_post:
        assert res_post.time == 0.00437 and res_post.current_controls.directions["r0"] == -1
        res_post.advance_to(0.008, observe=None)
        res_post.advance_to(0.01163, observe=None)
        res_post.set_rotor_controls(directions={"r0": 1}, coupling_resistance=r_nom)
        res_post.advance_to(0.016, observe=None)
        assert res_post.step_index == live_step_index and res_post.time == live_time
        assert same_state(st_end, res_post.checkpoint.state)
        assert res_post.export_fr85_controls() == exported_ctrl

    # 2b. Split-checkpoint reload PRE-switch at off-grid t1 = 0.00437 -> switch after reload -> 0-ULP!
    with LiveMotorSession.load_snapshot(pre_dir, policy=policy) as res_pre:
        assert res_pre.time == 0.00437 and res_pre.current_controls.directions["r0"] == 1
        res_pre.set_rotor_controls(directions={"r0": -1}, coupling_resistance=r_rev)
        res_pre.advance_to(0.008, observe=None)
        res_pre.advance_to(0.01163, observe=None)
        res_pre.set_rotor_controls(directions={"r0": 1}, coupling_resistance=r_nom)
        res_pre.advance_to(0.016, observe=None)
        assert res_pre.step_index == live_step_index and res_pre.time == live_time
        assert same_state(st_end, res_pre.checkpoint.state)
        assert res_pre.export_fr85_controls() == exported_ctrl

    # 3. Planted fault: applying the reversal 1 step late (0.00537 instead of 0.00437) diverges
    #    decisively against the FR-85 parity witness.
    with LiveMotorSession(spec, policy=policy) as planted:
        planted.advance_to(0.00537, observe=None)
        planted.set_rotor_controls(directions={"r0": -1}, coupling_resistance=r_rev)
        planted.advance_to(0.01163, observe=None)
        planted.set_rotor_controls(directions={"r0": 1}, coupling_resistance=r_nom)
        planted.advance_to(0.016, observe=None)
        angle_gap = float(
            np.max(
                np.abs(
                    np.asarray(planted.checkpoint.state.rotor_angle_rad)
                    - np.asarray(off_win.final.state.rotor_angle_rad)
                )
            )
        )
        assert angle_gap > 1e-4


def test_live_motor_session_fifty_five_switches_compile_once(monkeypatch):
    """FR-87 zero-recompilation proof (Tier 3): 55 consecutive live direction + SPD resistance
    switches (mixed on-grid/off-grid + multi-chunk segment > window_steps=16) with independent
    lowering call counters on both `runner._compiled_window_rollout` and
    `row_checks._compiled_window_checks` asserting compile_count == 1 and row_checks_compile_count == 1."""
    from cells.execution import row_checks, runner
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy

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
    mats = (r_nom, r_rev, r_2x)

    raw = _fr85_coupled_buffered_world(dt=1e-3, end=0.080)
    raw["execution"]["max_steps"] = 200
    raw["experiment"]["observation_times"] = [0.0, 0.080]
    spec = parse_spec(raw)

    counts = {"rollout_lower": 0, "checks_lower": 0}
    orig_rollout = runner._compiled_window_rollout
    orig_checks = row_checks._compiled_window_checks

    class _CountingJit:
        def __init__(self, target, key):
            self._target = target
            self._key = key

        def lower(self, *args, **kwargs):
            counts[self._key] += 1
            return self._target.lower(*args, **kwargs)

    monkeypatch.setattr(runner, "_compiled_window_rollout", _CountingJit(orig_rollout, "rollout_lower"))
    monkeypatch.setattr(
        row_checks, "_compiled_window_checks", _CountingJit(orig_checks, "checks_lower")
    )

    policy = WindowPolicy(window_steps=16, row_checks="device")
    with LiveMotorSession(spec, policy=policy) as session:
        t_cur = 0.0
        for k in range(55):
            # Alternate off-grid (~0.73 ms) and on-grid (1.0 ms) intervals across 55 switches.
            t_next = round(t_cur + (0.00073 if k % 2 == 0 else 0.001), 6)
            session.advance_to(t_next, observe=None)
            dirs = {f"r{j}": (-1 if (k + j) % 3 == 0 else 1) for j in range(5)}
            session.set_rotor_controls(directions=dirs, coupling_resistance=mats[k % len(mats)])
            t_cur = session.time
        # Final multi-chunk segment (> window_steps=16) to end_time = 0.080.
        seg_tail = session.advance_to(0.080, observe="end")
        assert seg_tail.executed_steps > 16

        assert counts["rollout_lower"] == 1
        assert session.compile_count == 1
        assert counts["checks_lower"] == 1
        assert session.row_checks_compile_count == 1
        assert session.row_checks_report is not None
        assert session.row_checks_report["host_decided"]["failed"] == 0
        pairs = end_pairs(session)
        assert all(abs(res) <= tol for res, tol in pairs.values())
        replay = session.export_replay_spec(exact_grid=True)
        assert parse_spec(replay.to_dict()).fingerprint == replay.fingerprint


def test_live_motor_session_composite_interleaving_and_fixed_dt_guard():
    """FR-87 compiled composite operator interleaving & fixed-dt guard (Tier 3):
    1) `cells.operator.scheduled_bath_composition@1` + `cells.operator.local_species_reactions@1`
       interleaved with an off-grid live motor switch matching offline FR-85 replay bit-for-bit;
    2) `cells.operator.continuum_field_exchange@1` admits on-grid live motor switches with 0-ULP
       FR-85 replay parity while refusing off-grid marks fail-closed (`live_session_off_grid_fixed_dt_operator`);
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

    # 2. cells.operator.continuum_field_exchange@1: off-grid refused fail-closed, on-grid matches 0-ULP.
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
    with LiveMotorSession(parse_spec(raw_cfe), policy=policy) as sess_c:
        assert sess_c.fixed_dt_operators == (cfe.LAW_ID,)
        with pytest.raises(ConfigError, match="live_session_off_grid_fixed_dt_operator"):
            sess_c.advance_to(0.00237)
        assert sess_c.time == 0.0 and sess_c.step_index == 0 and sess_c.compile_count == 0
        sess_c.advance_to(0.004, observe="end")
        sess_c.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.10})
        sess_c.advance_to(0.008, observe="end")
        assert sess_c.compile_count == 1
        replay_c = sess_c.export_replay_spec(exact_grid=True)
        end_c = sess_c.checkpoint.state
    off_c = run_windowed(replay_c, policy=policy)
    assert same_state(end_c, off_c.final.state)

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


def test_continuum_field_exchange_phase2b_overlapping_multiroute_device_restart_perm_and_view(
    tmp_path, monkeypatch
):
    """FR-84 Phase 2b compiled 2-cell overlapping buffered multi-route world (Tier 3):
    two moving cells under closure.gauge_references=['port_0', 'port_1'] sharing buffered
    continuum voxels (cells.binding.rapid_binding@1, facilitated D_H = 16 D_B, nearest and
    trilinear footprints) with 4 routes on each shared exterior port
    (cells.route.proton_constant_field_leak@2 + cells.cycle.proton_coupled_atp_synthase_stoichiometric@1
    + cells.cycle.ion_rotary_serial@1 with cells.heat.trapezoid_nonnegative@1 + neutral S permeation).
    Verifies n_ledgers <= 31, row_checks='device' bitwise parity, two-plate capacitance
    (Q_c + Q_o <= 1e-26 C, |Q_o + C V_m| <= 1e-25 C, 0.0 C moving restage shift, zero electrode
    charge/work), < 1e-12 pJ closure on mid-interval and boundary rows, bitwise checkpoint restart
    from mid-interval (0.003 s) and boundary (0.006 s), 0-ULP reversed-enumeration invariance, and
    run_view metadata export."""
    import copy
    import math

    import numpy as np

    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import (
        proton_coupled_atp_synthase_stoichiometric as atp_synthase,
    )
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.records import run_view
    from cells.records.io import write_run
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _fr84_phase2b_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows

    dx = 1e-5
    ln10 = math.log(10.0)
    init_pos = [[1.5 * dx, 0.5 * dx, 0.5 * dx], [1.5 * dx, 0.5 * dx, 0.5 * dx]]
    traj = {
        "p_0": [
            {"time": 0.0, "position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx]},
            {"time": 0.008, "position_m": [2.2 * dx, 0.5 * dx, 0.5 * dx]},
        ],
        "p_1": [
            {"time": 0.0, "position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx]},
            {"time": 0.008, "position_m": [0.8 * dx, 0.5 * dx, 0.5 * dx]},
        ],
    }

    def _build_world(fp_law: str):
        raw = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=True,
            n_cells=2,
            overlap_mode="volume_partitioned",
            grid_shape=(4, 1, 1),
            spacing_m=(dx, dx, dx),
            h_free_ext_mM=1e-4,
            b_ext_mM=1.0,
            pk_b=7.0,
            k_on_ext=1e9,
            gradient_h=(1e3, 0.0, 0.0),
            gradient_b=(5e2, 0.0, 0.0),
            d_h=1.6e-9,
            d_b=1e-10,
            with_rotor=True,
            footprint_law=fp_law,
            k_exch=2,
            dt=1e-3,
            n_steps=8,
            initial_positions=init_pos,
            trajectories=traj,
            max_lj_V=1e-3,
        )
        raw["execution"]["jit"] = True
        m = raw["model"]
        # Upgrade B to cells.binding.rapid_binding@1 monoprotic forms and add ATP/ADP/Pi + neutral S
        for sp in m["species"]:
            if sp["id"] == "B":
                sp.pop("protonated_standard_mu_RT")
                sp["forms"] = [dict(id="HB", counts={"H": 1}, valence=0, standard_mu_RT=-7.0 * ln10)]
        m["species"].extend([
            dict(id="ATP", valence=-4, standard_mu_RT=-22.0),
            dict(id="ADP", valence=-3, standard_mu_RT=-10.0),
            dict(id="Pi", valence=-2, standard_mu_RT=-5.0),
            dict(id="S", valence=0, standard_mu_RT=0.0),
        ])
        add_z = dict(ATP=-4, ADP=-3, Pi=-2, S=0)
        for node in (*m["cells"], *m["extracellular"]):
            is_cell = node["id"].startswith("cell_")
            concs = dict(ATP=5.0, ADP=0.5, Pi=5.0, S=0.5) if is_cell else dict(ATP=1e-6, ADP=1e-6, Pi=1e-6, S=2.0)
            for sid, c_val in concs.items():
                amt = c_val * node["volume_pL"]
                node["initial_amount_fmol"][sid] = amt
                node["fixed_charge_equivalent_fmol"] -= add_z[sid] * amt
        for mem in m["membranes"]:
            mem["permeability_m_per_s"].update(dict.fromkeys(add_z, 0.0))
        raw["execution"]["material_balance_atol_fmol"].update(dict.fromkeys(add_z, 1e-10))
        m[proton_buffer.MODEL_KEY] = [
            {
                "read_id": proton_buffer.GENERAL_READ_ID,
                "ligand_rows": ["H"],
                "binders": {"cell_0": ["B"], "cell_1": ["B"], "port_0": ["B"], "port_1": ["B"]},
                "k_on_per_mM_s": {"B": {"H": 1e9}},
                "proton_row": "H",
            }
        ]
        for r in m[passive_routes.MODEL_KEY]:
            r["law"] = "cells.route.proton_constant_field_leak@2"
        for i in range(2):
            m[passive_routes.MODEL_KEY].append(
                {"id": f"s_perm_{i}", "patch": f"mem_{i}", "law": "cells.route.passive_neutral_permeation@1", "species": "S", "permeability_m_per_s": 5e-7}
            )
            m[transporter.MODEL_KEY]["populations"].append(
                {
                    "id": f"hpump_{i}",
                    "host": f"mem_{i}",
                    "law": atp_synthase.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-7,
                    "roles": {"H": "H", "ATP": "ATP", "ADP": "ADP", "Pi": "Pi"},
                    "parameters": {"n_H": 3, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 1.0},
                    "held_rows": [],
                    "one_way": True,
                }
            )
            raw["experiment"]["transporter_controls"].append(
                {"transporter_id": f"hpump_{i}", "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
        m["operators"][0]["species"].append(
            {"id": "S", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": 2.0}, "catalogue": None, "evidence": None}
        )
        return raw

    for fp_law in ("nearest", "trilinear"):
        raw = _build_world(fp_law)
        spec = parse_spec(raw)
        model = get_model(spec.model)
        n_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
        assert n_checks <= 31

        dev_win = windows(spec, 3, "device")
        assert any(w.row_checks.decided_by == "device" for w in dev_win)
        if fp_law == "trilinear":
            host_win = windows(spec, 3, "host")
            assert_same_windows(host_win, dev_win)

        _, p = model.initial_values(spec)
        z = np.asarray(p.valence).reshape(-1, 1)
        cap = np.asarray(p.membrane_capacitance)
        assert np.allclose(np.asarray(dev_win[0].history.field_stage_volume_scale[1]), 0.5)
        for w in dev_win:
            vm_by_t = {
                round(float(t), 10): v
                for t, v in zip(w.observations.times, np.asarray(w.observations.membrane_voltage_V), strict=True)
            }
            assert vm_by_t
            for k in range(len(w.times)):
                row = model.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
                bal = model.balances(row, p)
                assert abs(float(bal["energy"])) < 1e-12
                assert abs(float(bal["field_grid_energy"])) < 1e-12
                assert float(np.max(np.abs(bal["field_debit_sync"]))) <= 1e-14
                qc = np.asarray(p.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                    z * np.asarray(row.amount_increment), axis=0
                )
                qo = np.asarray(p.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                    z * np.asarray(row.extracellular_amount_increment), axis=0
                )
                assert float(np.max(np.abs(qc + qo))) <= 1e-26
                tk = round(float(w.times[k]), 10)
                if tk in vm_by_t:
                    assert float(np.max(np.abs(qo + cap * vm_by_t[tk]))) <= 1e-25
                assert float(np.max(np.abs(row.electrode_charge_transferred_C))) == 0.0
                assert float(np.max(np.abs(row.electrode_work_pJ))) == 0.0

        f_dev = dev_win[-1].final.state
        dn_g = np.asarray(f_dev.field_restage_delta_fmol)
        dn_bg = np.asarray(f_dev.field_counter_ion_restage_delta_fmol)
        assert np.all(np.abs(dn_bg) > 0.0)
        assert float(np.max(np.abs(CHARGE_PER_FMOL * (np.sum(np.asarray(p.field_species_valence)[:, None] * dn_g, axis=0) + float(p.field_counter_ion_valence) * dn_bg)))) <= 1e-28

        if fp_law == "trilinear":
            # Bitwise checkpoint restart from mid-interval (0.003 s) and boundary (0.006 s)
            for w in dev_win:
                if round(float(w.final.time), 6) in (0.003, 0.006):
                    rest = windows(spec, 3, "device", w.final)
                    f_rest = rest[-1].final.state
                    for a, b in zip(f_dev, f_rest, strict=True):
                        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

            # Exact 0-ULP bitwise reversed-enumeration permutation invariance (reuses compiled device graph!)
            raw_rev = copy.deepcopy(raw)
            m_rev = raw_rev["model"]
            m_rev["cells"] = list(reversed(m_rev["cells"]))
            m_rev["extracellular"] = list(reversed(m_rev["extracellular"]))
            m_rev["membranes"] = list(reversed(m_rev["membranes"]))
            m_rev["closure"]["gauge_references"] = list(reversed(m_rev["closure"]["gauge_references"]))
            m_rev["operators"][0]["ports"] = list(reversed(m_rev["operators"][0]["ports"]))
            rev_win = windows(parse_spec(raw_rev), 3, "device")
            assert np.array_equal(
                np.asarray(f_dev.field_amount_fmol),
                np.asarray(rev_win[-1].final.state.field_amount_fmol),
            )

            # run_view metadata write + validation
            monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
            write_run(
                tmp_path / "fr84_phase2b_view",
                dev_win[0],
                view=run_view.Request({"label": "fr84-2b"}),
            )
            view_txt = (tmp_path / "fr84_phase2b_view" / "view.json").read_text()
            assert "field_counter_ion_restage_delta_fmol" in view_txt
            assert "field_max_lj_potential_V" in view_txt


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

    # (A4) LiveMotorSession compatibility with finite_reservoir + full_faces (compile_count == 1, 0-ULP replay)
    raw_live = copy.deepcopy(raw_ff)
    raw_live["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    policy = WindowPolicy(window_steps=16, row_checks="device")
    with LiveMotorSession(parse_spec(raw_live), policy=policy) as sess:
        assert sess.fixed_dt_operators == (cfe.LAW_ID,)
        sess.advance_to(0.004, observe="end")
        sess.set_rotor_controls(directions={"r0": -1}, drag={"r0": 0.12})
        sess.advance_to(0.008, observe="end")
        assert sess.compile_count == 1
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



