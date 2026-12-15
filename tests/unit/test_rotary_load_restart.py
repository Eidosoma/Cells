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

import numpy as np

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

def _fr88_make_grand_resistance_si(g: int, scale: float = 1.0):
    """Well-conditioned mixed-unit SI (6+G)x(6+G) SPD grand resistance matrix (1e14 scale ratio)."""
    r_bb = np.diag(
        np.array([2.0e-8, 2.4e-8, 2.4e-8, 2.5e-20, 3.2e-20, 3.2e-20], dtype=np.float64) * scale
    )
    r_vo = (
        np.array(
            [[0.0, 1.0e-15, -0.5e-15], [1.0e-15, 0.0, 0.8e-15], [-0.5e-15, 0.8e-15, 0.0]],
            dtype=np.float64,
        )
        * scale
    )
    r_bb[:3, 3:] = r_vo
    r_bb[3:, :3] = r_vo.T
    r_bs = np.zeros((6, g), dtype=np.float64)
    r_bs[0, :] = -4.0e-16 * scale
    r_bs[3, :] = 1.5e-22 * scale
    for j in range(g):
        r_bs[1, j] = (2.0e-17 if j % 2 == 0 else -2.0e-17) * scale
        r_bs[5, j] = (1.0e-23 if j % 2 == 0 else -1.0e-23) * scale
    r_ss = np.full((g, g), 1.0e-24 * scale, dtype=np.float64)
    np.fill_diagonal(r_ss, 2.0e-22 * scale)
    r_grand = np.zeros((6 + g, 6 + g), dtype=np.float64)
    r_grand[:6, :6] = r_bb
    r_grand[:6, 6:] = r_bs
    r_grand[6:, :6] = r_bs.T
    r_grand[6:, 6:] = r_ss
    return r_grand


def _fr88_multicell_world(
    *,
    n_cells: int = 2,
    overlap_mode: str = "volume_partitioned",
    k_exch: int = 2,
    dt: float = 1e-3,
    end: float = 0.044,
    grid_shape: tuple[int, int, int] = (8, 4, 1),
    init_positions: list[list[float]] | None = None,
    trajectories: dict | None = None,
    coupled_rotors_per_cell: int = 2,
    grand_scale: float = 1.0,
):
    """Build an N-cell Phase 2a overlapping (or Phase 1 disjoint) moving-field + coupled SPD
    serial ion-rotary + cells.kind.rapid_proton_buffer@1 + cells.operator.local_species_reactions@1
    + trapezoid-heat composite world with multi-gauge `closure.gauge_references`."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.live_session import GrandResistanceCoupling
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    v_cell, v_ionic, v_vox = 1.0, 1e4, 1.0
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b = 7.2
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_out0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)

    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0)
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL

    nx, ny, nz = grid_shape
    spacing_m = [10e-6, 10e-6, 10e-6]
    low_m = [0.0, 0.0, 0.0]
    xs = (np.arange(nx) + 0.5) * spacing_m[0]
    ys = (np.arange(ny) + 0.5) * spacing_m[1]
    c_grid = np.empty((nz, ny, nx), dtype=np.float64)
    for k_z in range(nz):
        for j_y in range(ny):
            for i_x in range(nx):
                # Linear axial gradient (1 -> 5 mM) + gentle periodic transverse modulation.
                c_grid[k_z, j_y, i_x] = (
                    1.0
                    + 4.0 * (xs[i_x] / (nx * spacing_m[0]))
                    + 0.4 * math.sin(2.0 * math.pi * ys[j_y] / (ny * spacing_m[1]))
                )

    if init_positions is None:
        init_positions = [
            [10e-6 + 35e-6 * i, 15e-6 + 10e-6 * i, 5e-6] for i in range(n_cells)
        ]

    # Compute exact initial staged concentrations matching continuum_field_exchange bind.
    pos0_arr = np.asarray(init_positions, dtype=np.float64)
    idx0, w0 = cg.compute_stencils(
        pos0_arr,
        np.asarray(low_m, dtype=np.float64),
        np.asarray(spacing_m, dtype=np.float64),
        (nx, ny, nz),
        np.asarray([False, True, False]),
        np.full(n_cells, cg.FOOTPRINT_TRILINEAR, dtype=np.int64),
        np.zeros(n_cells, dtype=np.float64),
        8,
        xp=np,
    )
    if overlap_mode == cfe.OVERLAP_PARTITIONED:
        sig0, _ = cg.compute_overlap_partitions(idx0, w0, nx * ny * nz, xp=np)
        n_in0 = cg.sample_ports_partitioned(c_grid[None, ...] * v_vox, idx0, w0, sig0, xp=np)[0]
    else:
        n_in0 = cg.sample_ports(c_grid[None, ...] * v_vox, idx0, w0, xp=np)[0]

    cells_list = []
    ext_list = []
    mem_list = []
    mem_ctrls = []
    passive_list = []
    buf_map = {}
    pops = []
    rotors = []
    couplings = []
    trans_ctrls = []
    ports_list = []
    propulsion_map: dict[str, GrandResistanceCoupling] = {}

    perm_motor = {s: 0.0 for s in valences}
    perm_motor["K"] = 5e-10
    perm_port = {s: 0.0 for s in valences}

    for i in range(n_cells):
        cid = f"cell_{i}"
        iid = f"ionic_{i}"
        oid = f"port_{i}"
        pid = f"p{i}"
        mm = f"membrane_motor_{i}"
        mp = f"membrane_port_{i}"

        cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=0.5, P_prod=0.8)
        ionic_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_out0, B=1e-9, S=1.0, P_prod=0.5)
        port_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_out0, B=1e-9, S=float(n_in0[i]) / v_vox, P_prod=0.5)

        fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
        fixed_ionic = -q_cell_fmol - sum(valences[s] * ionic_conc[s] * v_ionic for s in valences)
        fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)

        cells_list.append(
            {
                "id": cid,
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_conc[s] * v_cell for s in valences},
                "fixed_charge_equivalent_fmol": fixed_cell,
                "initial_charge_C": cap * v_m0,
            }
        )
        ext_list.append(
            {
                "id": iid,
                "volume_pL": v_ionic,
                "initial_amount_fmol": {s: ionic_conc[s] * v_ionic for s in valences},
                "fixed_charge_equivalent_fmol": fixed_ionic,
                "initial_charge_C": -cap * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        ext_list.append(
            {
                "id": oid,
                "volume_pL": v_vox,
                "initial_amount_fmol": {
                    s: (float(n_in0[i]) if s == "S" else port_conc[s] * v_vox) for s in valences
                },
                "fixed_charge_equivalent_fmol": fixed_port,
                "initial_charge_C": 0.0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        mem_list.append(
            {
                "id": mm,
                "inside": cid,
                "outside": iid,
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": perm_motor,
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        mem_list.append(
            {
                "id": mp,
                "inside": cid,
                "outside": oid,
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": perm_port,
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        mem_ctrls.append({"membrane_id": mm, "schedule": [{"time": 0.0, "availability": 1.0}]})
        mem_ctrls.append({"membrane_id": mp, "schedule": [{"time": 0.0, "availability": 1.0}]})
        passive_list.append(
            {
                "id": f"s_perm_{i}",
                "patch": mp,
                "law": "cells.route.passive_neutral_permeation@1",
                "species": "S",
                "permeability_m_per_s": 5e-7,
            }
        )
        buf_map[cid] = ["B"]

        r_grand_i = _fr88_make_grand_resistance_si(coupled_rotors_per_cell, scale=grand_scale)
        rids_i = tuple(f"r{i}_{j}" for j in range(coupled_rotors_per_cell))
        cid_g = f"g{i}" if coupled_rotors_per_cell >= 2 else None
        gr_i = GrandResistanceCoupling(rotor_ids=rids_i, matrix_si=r_grand_i, coupling_id=cid_g)
        r_eff_i = gr_i.effective_shaft_resistance_pN_nm_s_per_rad()
        propulsion_map[cid] = gr_i

        for j, rid in enumerate(rids_i):
            pop_id = f"m{i}_{j}"
            pops.append(
                {
                    "id": pop_id,
                    "host": mm,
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
            )
            rotors.append(
                {
                    "id": rid,
                    "host": mm,
                    "count": 100,
                    "drag": {"value": float(r_eff_i[j, j]), "per": "rad_per_s"},
                    "turned_by": pop_id,
                }
            )
            trans_ctrls.append(
                {"transporter_id": pop_id, "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
        if coupled_rotors_per_cell >= 2:
            couplings.append(
                {
                    "id": f"g{i}",
                    "rotors": list(rids_i),
                    "resistance": {"per": "rad_per_s", "matrix": r_eff_i.tolist()},
                }
            )
        ports_list.append(
            {
                "id": pid,
                "outside_node": oid,
                "footprint": {"law": "trilinear"},
                "exchange_interval_steps": k_exch,
                "initial_position_m": list(init_positions[i]),
            }
        )

    trans_block: dict = {"populations": pops, "rotors": rotors}
    if couplings:
        trans_block[transporter.ROTOR_COUPLINGS_KEY] = couplings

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
                dict(id="P_prod", valence=0, standard_mu_RT=-0.5),
            ],
            "cells": cells_list,
            "extracellular": ext_list,
            "closure": (
                {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                    "gauge_references": [f"ionic_{i}" for i in range(n_cells)],
                }
                if n_cells >= 2
                else {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": "ionic_0",
                }
            ),
            "membranes": mem_list,
            "channels": [],
            "junctions": [],
            "faces": [],
            "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            passive_routes.MODEL_KEY: passive_list,
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": "cells.kind.rapid_proton_buffer@1",
                    "proton_row": "H",
                    "buffers": buf_map,
                    "k_on_per_mM_s": {"B": 1e7},
                }
            ],
            transporter.MODEL_KEY: trans_block,
        },
        "experiment": {
            "end_time": end,
            "observation_times": [0.0, end],
            "membrane_controls": mem_ctrls,
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            "transporter_controls": trans_ctrls,
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": max(64, int(round(end / dt)) + 16),
            "capacity": n_cells,
            "extracellular_capacity": 2 * n_cells,
            "membrane_capacity": 2 * n_cells,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
        },
    }
    raw = cs.frozen_definition(raw)
    listed = [
        dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(
            id="sub_iso",
            sites={"cells": [f"cell_{i}" for i in range(n_cells)]},
            reactants={"S": 1},
            products={"P_prod": 1},
            law=sr.PASSIVE_LAW,
            forward_rate_per_s=5.0,
            factors=[],
        )
    ]
    raw = rfx.with_reactions(raw, listed, rxs, [("sub_iso", None, [(0.0, 1.0)])], c0=c0_mM)
    raw["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "overlap_mode": overlap_mode,
            "grid": {
                "shape": list(grid_shape),
                "low_m": low_m,
                "spacing_m": spacing_m,
                "boundaries": {
                    "x_low": {"kind": "neumann"},
                    "x_high": {"kind": "neumann"},
                    "y_low": {"kind": "periodic"},
                    "y_high": {"kind": "periodic"},
                    "z_low": {"kind": "neumann"},
                    "z_high": {"kind": "neumann"},
                },
            },
            "species": [
                {
                    "id": "S",
                    "diffusivity_m2_per_s": 5e-11,
                    "initial": {"form": "explicit_array", "concentration_mM": c_grid.tolist()},
                    "catalogue": None,
                    "evidence": None,
                }
            ],
            "ports": ports_list,
        }
    )
    raw["experiment"][cfe.TRAJECTORIES_KEY] = {} if trajectories is None else trajectories
    return raw, propulsion_map


def test_fr88_live_port_multicell_closed_loop_compile_once_and_restart(tmp_path, monkeypatch):
    """FR-88 compiled multi-cell closed-loop moving-port + coupled-rotor parity (Tier 3):
    N=2 Phase 2a overlapping moving cells with multi-gauge `closure.gauge_references`, coupled SPD
    serial ion-rotary motors (`GrandResistanceCoupling`), `cells.kind.rapid_proton_buffer@1`,
    passive `cells.operator.local_species_reactions@1`, and `cells.heat.trapezoid_nonnegative@1`
    (`K_exch=2`, `22` intervals = `44` steps, `row_checks='device'`). Verifies:
    1) Independent lowering counters + `compile_count == 1` and `row_checks_compile_count == 1`
       across 20+ mixed rotor + port updates (including periodic wraps, axial wall reflections,
       overlapping collisions `sigma_p < 1`, multi-interval holds, mid-interval rotor switches,
       and atomic `set_controls` load + `GrandResistanceCoupling` updates);
    2) Exact neutral `sample_field_at()` preview parity (0 ULP vs host `apply_event(xp=np)`,
       <= 16 ULP vs compiled XLA), exact `slot_debit` sum, 0-ULP extent diffs, exact body-frame
       displacement `M_v @ delta_theta`, all 15 ledgers closed, and `host_decided['failed'] == 0`;
    3) Exact 0-ULP offline FR-84 + FR-85 replay (`same_state`);
    4) 4-arm split-checkpoint parity (`pre-update boundary`, `post-update boundary`,
       `mid-exchange on-grid step`, and uninterrupted live run) matching to 0 ULP;
    5) Compiled FR-84 Phase 2b buffered & charged overlapping 3D continuum (`BufferedContinuumFieldExchange`,
       `cells.kind.rapid_proton_buffer@1`, `electrolyte`, multi-gauge two-plate capacitance `phi_o == 0`,
       coupled electrogenic `cells.cycle.ion_rotary_serial@1` motors with `GrandResistanceCoupling`
       and `cells.heat.trapezoid_nonnegative@1`): verifies `compile_count == 1`,
       `row_checks_compile_count == 1`, `field_readout()` (`sampled_pH`, `live_outside_pH`,
       `live_cell_pH`, `max_liquid_junction_V`, equilibrium free `H+`), `sample_field_at()` totals
       and free buffered `H+`/`pH` accuracy (0 ULP vs host `apply_event_buffered`, <= 16 ULP vs XLA),
       `extents_readout()`, `propulsion_readout()`, split-checkpoint 0-ULP parity, and 0-ULP offline
       FR-84 Phase 2b + FR-85 replay."""
    from cells.execution import row_checks, runner
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed

    raw, prop_nom = _fr88_multicell_world(
        n_cells=2,
        overlap_mode="volume_partitioned",
        k_exch=2,
        dt=1e-3,
        end=0.044,
        coupled_rotors_per_cell=2,
        grand_scale=1.0,
    )
    spec = parse_spec(raw)

    # Alternate coupled SPD load + matching GrandResistanceCoupling for atomic set_controls updates.
    r_grand_alt = _fr88_make_grand_resistance_si(2, scale=1.2)
    gr0_alt = GrandResistanceCoupling(
        rotor_ids=("r0_0", "r0_1"), matrix_si=r_grand_alt, coupling_id="g0"
    )
    r_eff0_alt = gr0_alt.effective_shaft_resistance_pN_nm_s_per_rad()
    r_eff0_nom = prop_nom["cell_0"].effective_shaft_resistance_pN_nm_s_per_rad()
    prop_alt = {"cell_0": gr0_alt, "cell_1": prop_nom["cell_1"]}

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
    pre_dir = tmp_path / "fr88_pre_boundary"
    post_dir = tmp_path / "fr88_post_boundary"
    mid_dir = tmp_path / "fr88_mid_exchange"

    # Build a deterministic closed-loop action trace (recorded so split-checkpoint reloads replay
    # identical inputs and verify bitwise numerical continuation!).
    eps = np.finfo(float).eps
    saw_overlap = False
    actions_log: list[dict] = []

    with LiveMotorSession(spec, policy=policy, propulsion=prop_nom) as sess:
        assert sess.capabilities["ports"] is True
        assert sess.port_ids == ("p0", "p1") and sess.exchange_interval_steps == 2

        pos = {
            "p0": np.array([10e-6, 15e-6, 5e-6], dtype=np.float64),
            "p1": np.array([45e-6, 25e-6, 5e-6], dtype=np.float64),
        }
        vel_dir = {
            "p0": np.array([-1.0, 1.0, 0.0], dtype=np.float64),
            "p1": np.array([1.0, -1.0, 0.0], dtype=np.float64),
        }
        cur_prop = prop_nom
        prev_state = sess.checkpoint.state
        prev_preview: tuple[np.ndarray, np.ndarray] | None = None

        for m in range(22):
            t_m = (m + 1) * 0.002
            if m == 2:
                # Mid-exchange on-grid motor switch at step 5 (t=0.005).
                sess.advance_to(0.005, observe=None)
                sess.set_rotor_controls(directions={"r0_0": -1})
                actions_log.append({"kind": "mid_motor", "t": 0.005, "dirs": {"r0_0": -1}})
                seg = sess.advance_to(t_m, observe="end")
            elif m == 10:
                # Save mid-exchange snapshot at step 21 (t=0.021, 21 % 2 == 1).
                sess.advance_to(0.021, observe=None)
                sess.save_snapshot(mid_dir)
                actions_log.append({"kind": "mid_snap", "t": 0.021, "prop": cur_prop})
                seg = sess.advance_to(t_m, observe="end")
            else:
                seg = sess.advance_to(t_m, observe="end")

            assert seg.field_readout is not None
            assert seg.extents is not None
            assert seg.propulsion is not None
            if prev_preview is not None:
                exp_c, exp_sig = prev_preview
                # Host-NumPy sample_field_at() uses exact continuum_field_exchange.py:1756-1765
                # arithmetic (0 ULP vs host apply_event xp=np; <= 16 ULP vs compiled XLA FMA/recip).
                np.testing.assert_allclose(
                    seg.field_readout.sampled_concentration_mM, exp_c, rtol=16 * eps, atol=0.0
                )
                np.testing.assert_allclose(
                    seg.field_readout.stage_volume_scale, exp_sig, rtol=16 * eps, atol=0.0
                )
            # Exact slot-debit conservation & extent diffs.
            slot_deb = seg.extents.end.field_last_interval_slot_debit_fmol
            last_up = seg.extents.end.field_last_interval_uptake_fmol
            assert slot_deb is not None and last_up is not None
            np.testing.assert_allclose(
                np.sum(slot_deb, axis=2),
                last_up,
                rtol=0.0,
                atol=8 * eps * max(1.0, float(np.max(np.abs(last_up)))),
            )
            assert seg.field_readout.live_cell_pH is not None
            assert seg.field_readout.live_outside_pH is not None
            assert np.all((seg.field_readout.live_cell_pH > 5.0) & (seg.field_readout.live_cell_pH < 9.0))
            if float(np.min(seg.field_readout.stage_volume_scale)) < 1.0:
                saw_overlap = True

            # Verify body-frame integrated displacement == M_v @ delta_theta_phys on cell_0.
            bp0 = seg.propulsion["cell_0"]
            assert bp0.frame == "body" and bp0.body_frame_integrated_displacement_m is not None
            mv0, _ = cur_prop["cell_0"].propulsion_mobility()
            dth_cell0 = seg.extents.delta_rotor_angle_rad[:2]
            np.testing.assert_allclose(
                bp0.body_frame_integrated_displacement_m, mv0 @ dth_cell0, rtol=1e-14, atol=1e-24
            )
            assert bp0.total_viscous_power_pJ_s is not None and bp0.total_viscous_power_pJ_s > 0.0

            # Verify 0-ULP extent diffs vs raw state diffs when m != 2 and m != 10 (single advance).
            if m not in (2, 10):
                cur_st = sess.checkpoint.state
                assert (
                    seg.extents.delta_cycle_extent_fmol.tobytes()
                    == np.asarray(cur_st.cycle_count - prev_state.cycle_count, dtype=np.float64).tobytes()
                )
                assert (
                    seg.extents.delta_reaction_extent_fmol.tobytes()
                    == np.asarray(
                        cur_st.reaction_extent_fmol - prev_state.reaction_extent_fmol,
                        dtype=np.float64,
                    ).tobytes()
                )
            prev_state = sess.checkpoint.state

            if m == 21:
                break

            # Save PRE-update exchange-boundary snapshot at t=0.016 (m=7, step 16).
            if m == 7:
                sess.save_snapshot(pre_dir)

            # Closed-loop feedback update using propulsion + concentration readouts:
            # Force axial wall bounces, periodic transverse wraps, intentional overlap (m=5..7),
            # stationary hold on p1 (m=11..13), and atomic resistance + propulsion switches!
            c_samp = seg.field_readout.sampled_concentration_mM[0]
            if m in (5, 6):
                # Deliberate overlapping collision on identical/adjacent voxels (sigma_p < 1)!
                raw_p0 = np.array([35e-6, 15e-6, 5e-6])
                raw_p1 = np.array([36e-6, 15e-6, 5e-6])
            elif m in (11, 12):
                # Stationary hold on p1 across >= 2 exchange intervals while p0 moves & wraps y!
                raw_p0 = pos["p0"] + np.array([12e-6 * vel_dir["p0"][0], 18e-6, 0.0])
                raw_p1 = pos["p1"].copy()
            else:
                step_scale0 = 14e-6 if float(c_samp[0]) < 3.0 else 10e-6
                step_scale1 = 12e-6 if float(c_samp[1]) > 2.5 else 15e-6
                raw_p0 = pos["p0"] + np.array([step_scale0 * vel_dir["p0"][0], 17e-6 * vel_dir["p0"][1], 0.0])
                raw_p1 = pos["p1"] + np.array([step_scale1 * vel_dir["p1"][0], 16e-6 * vel_dir["p1"][1], 0.0])

            mapped = sess.map_port_positions(
                {"p0": raw_p0, "p1": raw_p1},
                velocities={"p0": vel_dir["p0"], "p1": vel_dir["p1"]},
                boundary_mode="grid_reflect",
            )
            pos["p0"] = np.asarray(mapped.positions_m["p0"], dtype=np.float64)
            pos["p1"] = np.asarray(mapped.positions_m["p1"], dtype=np.float64)
            assert mapped.velocities_m_per_s is not None
            vel_dir["p0"] = np.asarray(mapped.velocities_m_per_s["p0"], dtype=np.float64)
            vel_dir["p1"] = np.asarray(mapped.velocities_m_per_s["p1"], dtype=np.float64)

            use_alt = (m % 4) in (1, 2)
            cand_prop = prop_alt if use_alt else prop_nom
            cand_r0 = r_eff0_alt if use_alt else r_eff0_nom
            cand_dirs = {
                "r0_0": -1 if (m % 3 == 0) else 1,
                "r1_0": -1 if (m % 5 == 0) else 1,
            }

            # Apply atomic combined rotor + port + propulsion update!
            sess.set_controls(
                directions=cand_dirs,
                coupling_resistance={"g0": cand_r0},
                port_positions={"p0": raw_p0, "p1": raw_p1},
                boundary_mode="grid_reflect",
                propulsion=cand_prop,
            )
            cur_prop = cand_prop
            actions_log.append(
                {
                    "kind": "boundary",
                    "m": m,
                    "t": t_m,
                    "dirs": cand_dirs,
                    "r0": cand_r0,
                    "pos": {"p0": raw_p0.copy(), "p1": raw_p1.copy()},
                    "prop": cand_prop,
                }
            )

            # Save POST-update exchange-boundary snapshot at t=0.016 (m=7, step 16).
            if m == 7:
                sess.save_snapshot(post_dir)

            # Adviser Amendment 2: verify exact neutral sample_field_at() preview BEFORE
            # next interval (0 ULP vs host apply_event_overlapping xp=np; <= 4 ULP vs compiled XLA).
            preview = sess.sample_field_at()
            assert preview.anchored_voxels.shape == (2, 8)
            if m == 6:
                # Overlapping collision (sigma_p < 1): prove 0-ULP parity vs host apply_event(xp=np)!
                host_st_m = sess._model.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
                ctrl_m = sess._build_control_row(sess.time)
                ev_st_m, ev_ok_m = sess._field_op.event(host_st_m, ctrl_m, sess._host_layout, xp=np)
                assert bool(ev_ok_m)
                assert (
                    preview.sampled_concentration_mM.tobytes()
                    == np.asarray(ev_st_m.field_sampled_concentration_mM, dtype=np.float64).tobytes()
                )
                assert (
                    preview.stage_volume_scale.tobytes()
                    == np.asarray(ev_st_m.field_stage_volume_scale, dtype=np.float64).tobytes()
                )
            prev_preview = (preview.sampled_concentration_mM, preview.stage_volume_scale)

        # Verify compile-once, wraps, reflections, overlaps, device checks, and all 15 ledgers!
        assert counts["rollout_lower"] == 1 and sess.compile_count == 1
        assert counts["checks_lower"] == 1 and sess.row_checks_compile_count == 1
        assert sess.row_checks_report is not None
        assert sess.row_checks_report["host_decided"]["failed"] == 0
        assert saw_overlap, "Expected overlapping collision with sigma_p < 1"
        assert any(abs(w) > 0 for w in sess.cumulative_port_wraps["p0"])
        assert any(r > 0 for r in sess.cumulative_port_reflections["p0"])
        assert {
            "local",
            "outside",
            "total",
            "charge",
            "electrode",
            "global_charge",
            "energy",
            "reservoir_work",
            "electrode_work",
            "metabolic_work",
            "rotor_energy",
            "rotor_turns",
            "field_material",
            "field_debit_sync",
            "field_grid_energy",
        } <= set(sess._model.LEDGERS)
        assert {
            "max_field_material_error_fmol",
            "max_field_debit_sync_error_fmol",
            "max_field_grid_energy_error_pJ",
        } <= set(sess.diagnostics)
        host_final = sess._model.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
        final_diag = sess._model.check_values(host_final, sess.spec, steps=[sess.step_index])
        assert all(bool(np.isfinite(v)) for v in final_diag.values())

        replay_spec = sess.export_replay_spec(exact_grid=True)
        end_live = sess.checkpoint.state
        live_step_index = sess.step_index
        live_time = sess.time

    # 2. Exact 0-ULP neutral preview parity check on a short 2-step check right around overlap:
    #    Verify EVERY preview_c / preview_sig recorded above matches the offline trajectory!
    off_win = run_windowed(replay_spec, policy=policy)
    assert off_win.final.step_index == live_step_index and off_win.final.time == live_time
    assert same_state(end_live, off_win.final.state)

    # Also verify exact 0-ULP preview parity directly on the overlapping reload arm (post_dir at t=0.016)!
    def _replay_from_snapshot(snap_dir, *, start_prop, already_applied_m7: bool):
        with LiveMotorSession.load_snapshot(snap_dir, policy=policy, propulsion=start_prop) as r_s:
            t_start = r_s.time
            if not already_applied_m7 and abs(t_start - 0.016) < 1e-12:
                act7 = next(a for a in actions_log if a["kind"] == "boundary" and a["m"] == 7)
                r_s.set_controls(
                    directions=act7["dirs"],
                    coupling_resistance={"g0": act7["r0"]},
                    port_positions=act7["pos"],
                    boundary_mode="grid_reflect",
                    propulsion=act7["prop"],
                )
            for act in actions_log:
                if act["kind"] != "boundary":
                    continue
                if act["t"] < t_start - 1e-12:
                    continue
                if abs(act["t"] - t_start) < 1e-12:
                    continue
                # Verify sample_field_at() preview at start of exchange boundary!
                prev_samp = r_s.sample_field_at() if r_s.step_index % 2 == 0 else None
                seg_r = r_s.advance_to(act["t"], observe=None)
                if prev_samp is not None and seg_r.executed_steps == 2:
                    np.testing.assert_allclose(
                        prev_samp.sampled_concentration_mM,
                        seg_r.field_readout.sampled_concentration_mM,
                        rtol=16 * eps,
                        atol=0.0,
                    )
                    np.testing.assert_allclose(
                        prev_samp.stage_volume_scale,
                        seg_r.field_readout.stage_volume_scale,
                        rtol=16 * eps,
                        atol=0.0,
                    )
                r_s.set_controls(
                    directions=act["dirs"],
                    coupling_resistance={"g0": act["r0"]},
                    port_positions=act["pos"],
                    boundary_mode="grid_reflect",
                    propulsion=act["prop"],
                )
            r_s.advance_to(0.044, observe=None)
            return r_s.checkpoint.state

    # Arm 1: PRE-update boundary snapshot at t=0.016 (active prop before m=7 update was prop_alt).
    end_pre = _replay_from_snapshot(pre_dir, start_prop=prop_alt, already_applied_m7=False)
    assert same_state(end_live, end_pre)

    # Arm 2: POST-update boundary snapshot at t=0.016 (active prop after m=7 update is prop_nom).
    end_post = _replay_from_snapshot(post_dir, start_prop=prop_nom, already_applied_m7=True)
    assert same_state(end_live, end_post)

    # Arm 3: Mid-exchange snapshot at t=0.021 (step 21, 21 % 2 == 1).
    mid_prop = next(a["prop"] for a in actions_log if a["kind"] == "mid_snap")
    end_mid = _replay_from_snapshot(mid_dir, start_prop=mid_prop, already_applied_m7=True)
    assert same_state(end_live, end_mid)

    # ------------------------------------------------------------------
    # 5. Compiled FR-84 Phase 2b buffered & charged overlapping 3D continuum + LiveMotorSession
    #    witness (BufferedContinuumFieldExchange + cells.kind.rapid_proton_buffer@1 + electrolyte
    #    + coupled electrogenic cells.cycle.ion_rotary_serial@1 + GrandResistanceCoupling).
    # ------------------------------------------------------------------
    import math

    from cells.kinds import transporter as tr_kind
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.laws.reactions import rapid_proton_buffer as pb_law
    from cells.operators import continuum_field_exchange as cfe_op
    from tests.unit.test_species_exchange import _fr84_phase2b_raw

    dx2b = 1e-5
    raw_2b = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        n_cells=2,
        overlap_mode="volume_partitioned",
        grid_shape=(4, 3, 2),
        spacing_m=(dx2b, dx2b, dx2b),
        h_free_ext_mM=1e-4,
        b_ext_mM=1.0,
        pk_b=7.0,
        k_on_ext=1e9,
        gradient_h=(2e3, 0.0, 0.0),
        gradient_b=(5e2, 0.0, 0.0),
        d_h=1.6e-9,
        d_b=1e-10,
        with_rotor=True,
        footprint_law="trilinear",
        k_exch=2,
        dt=1e-3,
        n_steps=12,
        initial_positions=[
            [1.2 * dx2b, 1.5 * dx2b, 1.0 * dx2b],
            [2.6 * dx2b, 1.5 * dx2b, 1.0 * dx2b],
        ],
        trajectories={},
        max_lj_V=1e-3,
    )
    raw_2b["execution"]["jit"] = True
    raw_2b["model"]["operators"][0]["grid"]["boundaries"]["y_low"] = {"kind": "periodic"}
    raw_2b["model"]["operators"][0]["grid"]["boundaries"]["y_high"] = {"kind": "periodic"}

    # Upgrade to 2 coupled electrogenic proton motors per cell matching GrandResistanceCoupling.
    r_2b_nom = _fr88_make_grand_resistance_si(2, scale=1.0)
    r_2b_alt = _fr88_make_grand_resistance_si(2, scale=1.25)
    gr2b_0_nom = GrandResistanceCoupling(rotor_ids=("r0_0", "r0_1"), matrix_si=r_2b_nom, coupling_id="g0")
    gr2b_1_nom = GrandResistanceCoupling(rotor_ids=("r1_0", "r1_1"), matrix_si=r_2b_nom, coupling_id="g1")
    gr2b_0_alt = GrandResistanceCoupling(rotor_ids=("r0_0", "r0_1"), matrix_si=r_2b_alt, coupling_id="g0")
    r_eff2b_0_nom = gr2b_0_nom.effective_shaft_resistance_pN_nm_s_per_rad()
    r_eff2b_1_nom = gr2b_1_nom.effective_shaft_resistance_pN_nm_s_per_rad()
    r_eff2b_0_alt = gr2b_0_alt.effective_shaft_resistance_pN_nm_s_per_rad()
    prop_2b_nom = {"cell_0": gr2b_0_nom, "cell_1": gr2b_1_nom}
    prop_2b_alt = {"cell_0": gr2b_0_alt, "cell_1": gr2b_1_nom}

    pops_2b, rotors_2b, couplings_2b, tctrls_2b = [], [], [], []
    for ci in range(2):
        r_eff_ci = r_eff2b_0_nom if ci == 0 else r_eff2b_1_nom
        for j in range(2):
            pid_m = f"rot_pop_{ci}_{j}"
            rid_m = f"r{ci}_{j}"
            pops_2b.append(
                {
                    "id": pid_m,
                    "host": f"mem_{ci}",
                    "law": ion_rotary_serial.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-6,
                    "roles": {"ion": "H"},
                    "parameters": {
                        "steps_per_turn": 10,
                        "intermediate_energy_kT": 1.5,
                        "inhibition_k_mM": 1e-3,
                    },
                    "held_rows": [],
                    "one_way": True,
                }
            )
            rotors_2b.append(
                {
                    "id": rid_m,
                    "host": f"mem_{ci}",
                    "count": 10,
                    "drag": {"value": float(r_eff_ci[j, j]), "per": "rad_per_s"},
                    "turned_by": pid_m,
                }
            )
            tctrls_2b.append({"transporter_id": pid_m, "schedule": [{"time": 0.0, "availability": 1.0}]})
        couplings_2b.append(
            {
                "id": f"g{ci}",
                "rotors": [f"r{ci}_0", f"r{ci}_1"],
                "resistance": {"per": "rad_per_s", "matrix": r_eff_ci.tolist()},
            }
        )
    raw_2b["model"][tr_kind.MODEL_KEY] = {
        "populations": pops_2b,
        "rotors": rotors_2b,
        tr_kind.ROTOR_COUPLINGS_KEY: couplings_2b,
    }
    raw_2b["experiment"]["transporter_controls"] = tctrls_2b
    raw_2b["experiment"].pop(tr_kind.ROTOR_SCHEDULE_KEY, None)

    spec_2b = parse_spec(raw_2b)
    policy_2b = WindowPolicy(window_steps=8, row_checks="device")
    snap_2b_dir = tmp_path / "fr88_phase2b_post_boundary"
    counts["rollout_lower"] = 0
    counts["checks_lower"] = 0

    kb_2b = 1000.0 * 10.0 ** (-7.0)  # pK_B = 7.0 at c0 = 1000 mM
    v_vox_2b = 1.0  # (10 um)^3 = 1 pL

    # Deterministic 6-interval closed-loop trace across overlapping collision, periodic y-wrap,
    # axial x-wall reflection, mid-interval motor switch, and stationary hold on p_1.
    moves_2b = {
        0: {
            "pos": {"p_0": (1.5 * dx2b, 1.5 * dx2b, 0.5 * dx2b), "p_1": (1.6 * dx2b, 1.5 * dx2b, 0.6 * dx2b)},
            "dirs": {"r0_0": 1, "r1_0": 1},
            "r0": r_eff2b_0_nom,
            "prop": prop_2b_nom,
            "use_set_port_only": True,
        },
        1: {
            "pos": {"p_0": (1.8 * dx2b, 3.4 * dx2b, 1.2 * dx2b), "p_1": (-0.3 * dx2b, 1.2 * dx2b, 0.8 * dx2b)},
            "dirs": {"r0_0": -1, "r1_0": 1},
            "r0": r_eff2b_0_alt,
            "prop": prop_2b_alt,
            "use_set_port_only": False,
        },
        2: {
            "pos": {"p_0": (2.2 * dx2b, 0.8 * dx2b, 1.1 * dx2b), "p_1": (0.8 * dx2b, 1.2 * dx2b, 0.9 * dx2b)},
            "dirs": {"r0_0": 1, "r1_0": -1},
            "r0": r_eff2b_0_alt,
            "prop": prop_2b_alt,
            "use_set_port_only": False,
        },
        3: {
            "pos": {"p_0": (2.8 * dx2b, 1.4 * dx2b, 1.0 * dx2b), "p_1": (0.8 * dx2b, 1.2 * dx2b, 0.9 * dx2b)},
            "dirs": {"r0_0": -1, "r1_0": 1},
            "r0": r_eff2b_0_nom,
            "prop": prop_2b_nom,
            "use_set_port_only": False,
        },
        4: {
            "pos": {"p_0": (1.5 * dx2b, 1.5 * dx2b, 1.5 * dx2b), "p_1": (1.6 * dx2b, 1.5 * dx2b, 1.4 * dx2b)},
            "dirs": {"r0_0": 1, "r1_0": 1},
            "r0": r_eff2b_0_nom,
            "prop": prop_2b_nom,
            "use_set_port_only": False,
        },
    }

    with LiveMotorSession(spec_2b, policy=policy_2b, propulsion=prop_2b_nom) as s2b:
        assert isinstance(s2b._field_op, cfe_op.BufferedContinuumFieldExchange)
        assert s2b.capabilities["ports"] is True
        assert s2b.port_ids == ("p_0", "p_1") and s2b.exchange_interval_steps == 2

        # Initial t=0 readout parity on buffered grid.
        fr0 = s2b.field_readout()
        assert fr0.sampled_pH is not None and fr0.live_outside_pH is not None and fr0.live_cell_pH is not None
        assert fr0.max_liquid_junction_V == 0.0
        np.testing.assert_allclose(fr0.sampled_pH, fr0.live_outside_pH, rtol=1e-13, atol=1e-13)

        saw_overlap_2b = False
        prev_samp_2b = None
        cur_prop_2b = prop_2b_nom

        for m in range(6):
            t_m = (m + 1) * 0.002
            if m == 2:
                # Mid-interval motor direction switch at step 5 (t = 0.005).
                s2b.advance_to(0.005, observe=None)
                s2b.set_rotor_controls(directions={"r1_0": -1})
                seg2 = s2b.advance_to(t_m, observe="end")
            else:
                seg2 = s2b.advance_to(t_m, observe="end")

            fr = seg2.field_readout
            ex = seg2.extents
            pr = seg2.propulsion
            assert fr is not None and ex is not None and pr is not None
            assert fr.sampled_pH is not None and fr.live_outside_pH is not None and fr.live_cell_pH is not None
            assert fr.max_liquid_junction_V is not None
            assert 0.0 <= fr.max_liquid_junction_V <= 1e-3
            assert fr.max_liquid_junction_V == float(
                np.asarray(s2b.checkpoint.state.field_max_lj_potential_V)[0]
            )
            assert np.all((fr.sampled_pH > 5.0) & (fr.sampled_pH < 9.0))
            assert np.all((fr.live_outside_pH > 5.0) & (fr.live_outside_pH < 9.0))
            assert np.all((fr.live_cell_pH > 5.0) & (fr.live_cell_pH < 9.0))

            # Independent equilibrium free H+ & pH verification on BOTH grid sampled_concentration_mM
            # and live staging port extracellular state!
            h_fidx = fr.field_species_ids.index("H")
            b_fidx = fr.field_species_ids.index("B")
            h_sidx = fr.species_ids.index("H")
            np.testing.assert_allclose(
                fr.sampled_pH,
                -np.log10(fr.sampled_concentration_mM[h_fidx] / pb_law.PH_REFERENCE_mM),
                rtol=0.0,
                atol=1e-15,
            )
            np.testing.assert_allclose(
                fr.live_port_concentration_mM[h_sidx],
                fr.post_exchange_concentration_mM[h_fidx],
                rtol=1e-13,
                atol=1e-18,
            )
            # Check conserved totals -> rapid_proton_buffer.free_proton matches sampled_concentration_mM!
            st_in_2b = np.asarray(s2b.checkpoint.state.field_stage_in_amount_fmol, dtype=np.float64)
            sig_2b = fr.stage_volume_scale
            c_tot_h = st_in_2b[h_fidx] / (sig_2b * v_vox_2b)
            c_tot_b = st_in_2b[b_fidx] / (sig_2b * v_vox_2b)
            h_eq_ind, ok_eq_ind = pb_law.free_proton(
                c_tot_h, c_tot_b[None, :], np.asarray([[kb_2b]], dtype=np.float64), xp=np
            )
            assert bool(np.all(ok_eq_ind))
            b_base_ind = c_tot_b * kb_2b / (h_eq_ind + kb_2b)
            np.testing.assert_allclose(fr.sampled_concentration_mM[h_fidx], h_eq_ind, rtol=1e-13, atol=1e-18)
            np.testing.assert_allclose(fr.sampled_concentration_mM[b_fidx], b_base_ind, rtol=1e-13, atol=1e-18)

            if float(np.min(sig_2b)) < 1.0:
                saw_overlap_2b = True

            # Verify prior sample_field_at() preview (both totals & free buffered H+/B_base/pH)!
            if prev_samp_2b is not None:
                np.testing.assert_allclose(prev_samp_2b.staged_amount_fmol, st_in_2b, rtol=16 * eps, atol=0.0)
                np.testing.assert_allclose(
                    prev_samp_2b.sampled_concentration_mM,
                    fr.sampled_concentration_mM,
                    rtol=16 * eps,
                    atol=0.0,
                )
                assert prev_samp_2b.sampled_pH is not None
                np.testing.assert_allclose(prev_samp_2b.sampled_pH, fr.sampled_pH, rtol=0.0, atol=16 * eps)
                np.testing.assert_allclose(prev_samp_2b.stage_volume_scale, sig_2b, rtol=16 * eps, atol=0.0)

            # Verify slot-debit sum, extents_readout(), and propulsion_readout() (GrandResistanceCoupling).
            assert ex.end.field_last_interval_slot_debit_fmol is not None
            assert ex.end.field_last_interval_uptake_fmol is not None
            np.testing.assert_allclose(
                np.sum(ex.end.field_last_interval_slot_debit_fmol, axis=2),
                ex.end.field_last_interval_uptake_fmol,
                rtol=0.0,
                atol=8 * eps * max(1.0, float(np.max(np.abs(ex.end.field_last_interval_uptake_fmol)))),
            )
            ext_now = s2b.extents_readout()
            assert ext_now.rotor_angle_rad.tobytes() == ex.end.rotor_angle_rad.tobytes()
            bp0_2b = pr["cell_0"]
            mv0_2b, _ = cur_prop_2b["cell_0"].propulsion_mobility()
            assert bp0_2b.frame == "body" and bp0_2b.body_frame_integrated_displacement_m is not None
            np.testing.assert_allclose(
                bp0_2b.body_frame_integrated_displacement_m,
                mv0_2b @ ex.delta_rotor_angle_rad[:2],
                rtol=1e-14,
                atol=1e-24,
            )
            assert bp0_2b.total_viscous_power_pJ_s is not None and bp0_2b.total_viscous_power_pJ_s > 0.0
            pr_inst = s2b.propulsion_readout()
            assert pr_inst["cell_0"].frame == "body" and np.all(np.isfinite(pr_inst["cell_0"].linear_velocity_m_per_s))

            # Verify two-plate capacitance & electroneutral restage on buffered exterior ports!
            p2b = s2b._host_layout
            st2b = s2b.checkpoint.state
            z_all = np.asarray(p2b.valence, dtype=np.float64).reshape(-1, 1)
            qc = np.asarray(p2b.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st2b.amount_increment), axis=0
            )
            qo = np.asarray(p2b.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st2b.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-26
            assert float(np.max(np.abs(seg2.observations.extracellular_potential_V))) == 0.0
            vm_now = np.asarray(seg2.observations.membrane_voltage_V)[-1]
            assert float(np.max(np.abs(qo + np.asarray(p2b.membrane_capacitance) * vm_now))) <= 1e-25

            if m == 5:
                break

            mv = moves_2b[m]
            if mv["use_set_port_only"]:
                s2b.set_port_positions(mv["pos"], boundary_mode="grid_reflect")
            else:
                s2b.set_controls(
                    directions=mv["dirs"],
                    coupling_resistance={"g0": mv["r0"]},
                    port_positions=mv["pos"],
                    boundary_mode="grid_reflect",
                    propulsion=mv["prop"],
                )
                cur_prop_2b = mv["prop"]

            if m == 1:
                s2b.save_snapshot(snap_2b_dir)

            prev_samp_2b = s2b.sample_field_at()
            if m == 0:
                # Overlapping collision on buffered 3D grid (sigma_p < 1): prove 0-ULP parity vs
                # host apply_event_buffered(..., xp=np) for totals, free H+/B_base, sigma_p, and pH!
                assert float(np.min(prev_samp_2b.stage_volume_scale)) < 1.0
                hst_2b = s2b._model.STATE_TYPE(*(np.asarray(v) for v in s2b.checkpoint.state))
                ctl_2b = s2b._build_control_row(s2b.time)
                ev_2b, ok_ev2b = s2b._field_op.event(hst_2b, ctl_2b, s2b._host_layout, xp=np)
                assert bool(ok_ev2b)
                assert (
                    prev_samp_2b.staged_amount_fmol.tobytes()
                    == np.asarray(ev_2b.field_stage_in_amount_fmol, dtype=np.float64).tobytes()
                )
                assert (
                    prev_samp_2b.sampled_concentration_mM.tobytes()
                    == np.asarray(ev_2b.field_sampled_concentration_mM, dtype=np.float64).tobytes()
                )
                assert (
                    prev_samp_2b.stage_volume_scale.tobytes()
                    == np.asarray(ev_2b.field_stage_volume_scale, dtype=np.float64).tobytes()
                )
                assert prev_samp_2b.sampled_pH is not None
                exp_ph_ev = -np.log10(
                    np.asarray(ev_2b.field_sampled_concentration_mM, dtype=np.float64)[h_fidx]
                    / pb_law.PH_REFERENCE_mM
                )
                assert prev_samp_2b.sampled_pH.tobytes() == exp_ph_ev.tobytes()

        assert counts["rollout_lower"] == 1 and s2b.compile_count == 1
        assert counts["checks_lower"] == 1 and s2b.row_checks_compile_count == 1
        assert s2b.row_checks_report is not None and s2b.row_checks_report["host_decided"]["failed"] == 0
        assert saw_overlap_2b
        assert any(abs(w) > 0 for w in s2b.cumulative_port_wraps["p_0"])
        assert any(r > 0 for r in s2b.cumulative_port_reflections["p_1"])
        dn_g2b = np.asarray(s2b.checkpoint.state.field_restage_delta_fmol)
        dn_bg2b = np.asarray(s2b.checkpoint.state.field_counter_ion_restage_delta_fmol)
        assert np.all(np.abs(dn_bg2b) > 0.0)
        assert (
            float(
                np.max(
                    np.abs(
                        CHARGE_PER_FMOL
                        * (
                            np.sum(np.asarray(s2b._host_layout.field_species_valence)[:, None] * dn_g2b, axis=0)
                            + float(s2b._host_layout.field_counter_ion_valence) * dn_bg2b
                        )
                    )
                )
            )
            <= 1e-28
        )
        assert math.isfinite(float(s2b.field_readout().max_liquid_junction_V))

        end_live_2b = s2b.checkpoint.state
        replay_2b = s2b.export_replay_spec(exact_grid=True)

    # Phase 2b 0-ULP offline FR-84 Phase 2b + FR-85 replay parity!
    off_2b = run_windowed(replay_2b, policy=policy_2b)
    assert same_state(end_live_2b, off_2b.final.state)

    # Phase 2b 0-ULP split-checkpoint save/load continuation parity (reloaded at t = 0.004)!
    with LiveMotorSession.load_snapshot(
        snap_2b_dir, policy=policy_2b, propulsion=prop_2b_alt
    ) as r2b:
        assert r2b.step_index == 4 and r2b.capabilities["ports"] is True
        for m in range(2, 6):
            t_m = (m + 1) * 0.002
            if m == 2:
                r2b.advance_to(0.005, observe=None)
                r2b.set_rotor_controls(directions={"r1_0": -1})
                r2b.advance_to(t_m, observe=None)
            else:
                r2b.advance_to(t_m, observe=None)
            if m == 5:
                break
            mv = moves_2b[m]
            r2b.set_controls(
                directions=mv["dirs"],
                coupling_resistance={"g0": mv["r0"]},
                port_positions=mv["pos"],
                boundary_mode="grid_reflect",
                propulsion=mv["prop"],
            )
        end_reload_2b = r2b.checkpoint.state
    assert same_state(end_live_2b, end_reload_2b)


def test_fr88_live_port_prescribed_prefix_regression_and_planted_faults(tmp_path):
    """FR-88 mandatory Adviser Amendment 1 compiled regression + all 6 planted faults (Tier 3):
    1) Prescribed-prefix-to-live continuation regression (`K_exch=4`, prescribed waypoints
       `step 0 -> x=10e-6` and `step 8 -> x=50e-6`, snapshot saved at `step 9`, loaded into
       `LiveMotorSession.load_snapshot`, live updates appended at `step 12` and `step 20`):
       asserts `step 4` retains exact interpolated sample `x=30e-6` (`x_norm=0.5`, never rewritten
       to a step-4 hold at `10e-6`) and `export_replay_spec()` reproduces BOTH prescribed prefix
       AND live suffix to 0 ULP (`same_state`);
    2) Planted faults P1–P6: stale hold-waypoint omission diverges decisively, mid-exchange port
       update refused, mismatched `GrandResistanceCoupling` refused on both `set_controls` and
       `set_rotor_controls`, boundary-rule mismatch refused, Phase 1 disjoint overlap refused,
       and default `strict` out-of-box coordinate refused;
    3) Compiled XLA CPU FMA-barrier regressions: `K_exch=1` consecutive non-dyadic updates on
       steps `16..20` (0-ULP compiled replay) and `K_exch=2` exact wall (`x=0.0`) + periodic seam
       (`y=0.0`) landing at step `16` followed by move at step `18` (0-ULP compiled replay)."""
    import pytest

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.operators import continuum_field_exchange as cfe

    policy = WindowPolicy(window_steps=16, row_checks="device")

    # 1. Mandatory Adviser Amendment 1 compiled regression (K_exch=4, step 0->0, step 8->1, ckpt@9).
    raw_pref, prop_pref = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="volume_partitioned",
        k_exch=4,
        dt=1e-3,
        end=0.024,
        grid_shape=(8, 4, 1),
        init_positions=[[10e-6, 15e-6, 5e-6]],
        trajectories={
            "p0": [
                {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
                {"time": 0.008, "position_m": [50e-6, 15e-6, 5e-6]},
            ]
        },
        coupled_rotors_per_cell=2,
    )
    spec_pref = parse_spec(raw_pref)
    snap9_dir = tmp_path / "prescribed_step9"

    with LiveMotorSession(spec_pref, policy=policy, propulsion=prop_pref) as sess_pref:
        assert sess_pref.capabilities["ports"] is False  # future waypoint at 0.008 > 0.0
        seg_0_8 = sess_pref.advance_to(0.008, observe="end")
        # Step 4 sampled x = 30e-6 (midpoint of 10e-6 and 50e-6) -> strictly > step 0 (10e-6)!
        c_step4 = float(seg_0_8.field_readout.sampled_concentration_mM[0, 0])
        sess_pref.advance_to(0.009, observe=None)  # step 9 (past final waypoint 0.008)
        sess_pref.save_snapshot(snap9_dir)

    with LiveMotorSession.load_snapshot(snap9_dir, policy=policy, propulsion=prop_pref) as sess_live:
        assert sess_live.step_index == 9 and sess_live.time == 9 * 1e-3
        assert sess_live.capabilities["ports"] is True  # final waypoint 0.008 <= 0.009

        # P2 (Planted Fault): mid-exchange port update at step 9 (9 % 4 != 0) refused fail-closed!
        ckpt_before_p2 = sess_live.checkpoint
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess_live.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})
        assert sess_live.checkpoint is ckpt_before_p2

        # Advance to step 12 (t=0.012), update to 15e-6; hold across [12, 20), then jump to 65e-6!
        sess_live.advance_to(0.012, observe=None)
        sess_live.set_port_positions({"p0": (15e-6, 15e-6, 5e-6)})
        preview_12 = sess_live.sample_field_at()
        seg_12_16 = sess_live.advance_to(0.016, observe="end")
        assert (
            preview_12.sampled_concentration_mM.tobytes()
            == seg_12_16.field_readout.sampled_concentration_mM.tobytes()
        )
        sess_live.advance_to(0.020, observe=None)

        # P3 (Planted Fault): perturbed GrandResistanceCoupling & set_rotor_controls load mismatch!
        r_g_bad = _fr88_make_grand_resistance_si(2, scale=1.0)
        r_g_bad[6, 7] *= 1.01
        r_g_bad[7, 6] = r_g_bad[6, 7]
        gr_bad = GrandResistanceCoupling(
            rotor_ids=("r0_0", "r0_1"), matrix_si=r_g_bad, coupling_id="g0"
        )
        with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
            sess_live.set_controls(propulsion={"cell_0": gr_bad})
        r_alt_eff = GrandResistanceCoupling(
            rotor_ids=("r0_0", "r0_1"),
            matrix_si=_fr88_make_grand_resistance_si(2, scale=1.3),
            coupling_id="g0",
        ).effective_shaft_resistance_pN_nm_s_per_rad()
        with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
            sess_live.set_rotor_controls(coupling_resistance={"g0": r_alt_eff})

        # P4 (Planted Fault): topological boundary mismatch.
        with pytest.raises(ConfigError, match="live_session_boundary_rule_mismatch"):
            sess_live.set_port_positions(
                {"p0": (65e-6, 15e-6, 5e-6)}, boundary_mode=("periodic", "periodic", "reflect")
            )
        with pytest.raises(ConfigError, match="live_session_boundary_rule_mismatch"):
            sess_live.set_port_positions(
                {"p0": (65e-6, 15e-6, 5e-6)}, boundary_mode=("reflect", "reflect", "reflect")
            )

        # P6 (Planted Fault): default strict refuses out-of-box coordinate (zero silent drift!).
        with pytest.raises(ConfigError, match="live_session_port_out_of_bounds"):
            sess_live.set_port_positions({"p0": (-2e-6, 15e-6, 5e-6)})

        # Valid update at step 20 -> 65e-6, advance to end_time = 0.024.
        sess_live.set_port_positions({"p0": (65e-6, 15e-6, 5e-6)})
        sess_live.advance_to(0.024, observe="end")
        end_live = sess_live.checkpoint.state
        replay_spec = sess_live.export_replay_spec(exact_grid=True)

    # Verify prescribed prefix step 4 stayed EXACT x = 30e-6 (NEVER rewritten to step-4 hold at 10e-6)!
    _, _, replay_sched = next(
        (op, d, sc) for op, d, sc in cs.entries(replay_spec) if op.LAW_ID == cfe.LAW_ID
    )
    t0_4, p0_4, v_4 = cfe._segment_at(replay_sched.resolved[0], 0.004)
    x_step4 = p0_4[0] + (0.004 - t0_4) * v_4[0]
    assert x_step4 == pytest.approx(30e-6, rel=0.0, abs=1e-20)
    assert c_step4 > 2.0  # linear gradient at x=30e-6 (vs ~1.5 mM at x=10e-6)

    # Full offline replay reproduces BOTH prescribed prefix AND live suffix to 0 ULP!
    off_win = run_windowed(replay_spec, policy=policy)
    assert same_state(end_live, off_win.final.state)

    # P1 (Planted Fault): drop intermediate hold waypoint at t=0.019 (step 19 = step_b - 1) from
    # exported trajectory spanning [12, 20) stationary hold -> offline replay diverges decisively!
    bad_raw = copy.deepcopy(replay_spec.to_dict())
    wps_p0 = bad_raw["experiment"][cfe.TRAJECTORIES_KEY]["p0"]
    assert any(abs(pt["time"] - 0.019) < 1e-12 for pt in wps_p0)
    bad_raw["experiment"][cfe.TRAJECTORIES_KEY]["p0"] = [
        pt for pt in wps_p0 if abs(pt["time"] - 0.019) > 1e-12
    ]
    off_planted = run_windowed(parse_spec(bad_raw), policy=policy)
    c_gap = float(
        np.max(
            np.abs(
                np.asarray(off_planted.final.state.field_debited_fmol)
                - np.asarray(end_live.field_debited_fmol)
            )
        )
    )
    assert c_gap > 1e-4, f"Planted hold-waypoint omission should diverge decisively, got {c_gap}"

    # P5 (Planted Fault): Phase 1 disjoint_only (1 cell, 2 disjoint ports) refuses overlapping
    # ports at set_port_positions!
    raw_disj, _ = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="disjoint_only",
        k_exch=2,
        dt=1e-3,
        end=0.006,
        init_positions=[[10e-6, 15e-6, 5e-6]],
        coupled_rotors_per_cell=2,
    )
    # Add second disjoint port p1/port_1 attached to cell_0 at x=55e-6 (initial_amount matches grid).
    from cells.numerics import continuum_grid as cg

    cfe_op_d = next(op for op in raw_disj["model"]["operators"] if op["law"] == cfe.LAW_ID)
    c_arr_d = np.asarray(cfe_op_d["species"][0]["initial"]["concentration_mM"], dtype=np.float64)
    idx_p1, w_p1 = cg.compute_stencils(
        np.asarray([[55e-6, 15e-6, 5e-6]], dtype=np.float64),
        np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        np.asarray([10e-6, 10e-6, 10e-6], dtype=np.float64),
        (8, 4, 1),
        np.asarray([False, True, False]),
        np.asarray([cg.FOOTPRINT_TRILINEAR], dtype=np.int64),
        np.zeros(1, dtype=np.float64),
        8,
        xp=np,
    )
    n_s_p1 = float(cg.sample_ports(c_arr_d[None, ...], idx_p1, w_p1, xp=np)[0, 0])
    port1_node = copy.deepcopy(raw_disj["model"]["extracellular"][1])
    port1_node["id"] = "port_1"
    port1_node["initial_amount_fmol"]["S"] = n_s_p1
    raw_disj["model"]["extracellular"].append(port1_node)
    mem_p1 = copy.deepcopy(raw_disj["model"]["membranes"][1])
    mem_p1["id"] = "membrane_port_1"
    mem_p1["outside"] = "port_1"
    raw_disj["model"]["membranes"].append(mem_p1)
    raw_disj["experiment"]["membrane_controls"].append(
        {"membrane_id": "membrane_port_1", "schedule": [{"time": 0.0, "availability": 1.0}]}
    )
    raw_disj["model"]["passive_routes"].append(
        {
            "id": "s_perm_1",
            "patch": "membrane_port_1",
            "law": "cells.route.passive_neutral_permeation@1",
            "species": "S",
            "permeability_m_per_s": 5e-7,
        }
    )
    cfe_op_d["ports"].append(
        {
            "id": "p1",
            "outside_node": "port_1",
            "footprint": {"law": "trilinear"},
            "exchange_interval_steps": 2,
            "initial_position_m": [55e-6, 15e-6, 5e-6],
        }
    )
    raw_disj["execution"]["extracellular_capacity"] = 3
    raw_disj["execution"]["membrane_capacity"] = 3

    with LiveMotorSession(parse_spec(raw_disj), policy=policy) as sess_d:
        sess_d.advance_to(0.002, observe=None)
        before_d = sess_d.current_port_positions
        with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
            sess_d.set_port_positions({"p0": (35e-6, 15e-6, 5e-6), "p1": (36e-6, 15e-6, 5e-6)})
        assert sess_d.current_port_positions == before_d

    # 3a. Compiled XLA FMA-barrier regression (Finding 2A): K_exch == 1 consecutive updates at
    #     non-dyadic steps 16..20 (where fma(k, 1e-3, -(k*1e-3)) != 0) must match offline replay to 0 ULP!
    raw_k1, _ = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="volume_partitioned",
        k_exch=1,
        dt=1e-3,
        end=0.022,
        grid_shape=(8, 4, 1),
        init_positions=[[10e-6, 15e-6, 5e-6]],
        coupled_rotors_per_cell=2,
    )
    k1_moves = {
        16: (13.7e-6, 11.3e-6, 5e-6),
        17: (0.0, 32.9e-6, 5e-6),
        18: (53.0e-6, 18.3e-6, 5e-6),
        19: (21.7e-6, 29.7e-6, 5e-6),
        20: (67.3e-6, 4.3e-6, 5e-6),
    }
    with LiveMotorSession(parse_spec(raw_k1), policy=policy, live_ports=True) as sess_k1:
        sess_k1.advance_to(16 * 1e-3, observe=None)
        for st_k in (16, 17, 18, 19, 20):
            sess_k1.set_port_positions({"p0": k1_moves[st_k]}, boundary_mode="strict")
            sess_k1.advance_to((st_k + 1) * 1e-3, observe=None)
        sess_k1.advance_to(22 * 1e-3, observe=None)
        end_k1 = sess_k1.checkpoint.state
        rep_k1 = sess_k1.export_replay_spec(exact_grid=True)
    off_k1 = run_windowed(rep_k1, policy=policy)
    assert same_state(end_k1, off_k1.final.state)

    # 3b. Compiled XLA FMA-barrier regression (Finding 2B): K_exch == 2 exact wall (x=0.0) &
    #     periodic-seam (y=0.0 via grid_reflect) landing at step 16 -> move inward at step 18
    #     (step_hold = 17 where fma(17, 1e-3, -0.017) < 0) must replay without NumericalError to 0 ULP!
    raw_wall, _ = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="volume_partitioned",
        k_exch=2,
        dt=1e-3,
        end=0.020,
        grid_shape=(8, 4, 1),
        init_positions=[[10e-6, 15e-6, 5e-6]],
        coupled_rotors_per_cell=2,
    )
    with LiveMotorSession(parse_spec(raw_wall), policy=policy, live_ports=True) as sess_wall:
        sess_wall.advance_to(16 * 1e-3, observe=None)
        sess_wall.set_port_positions({"p0": (0.0, 40e-6, 5e-6)}, boundary_mode="grid_reflect")
        assert sess_wall.current_port_positions.positions_m["p0"][0] == 0.0
        assert sess_wall.current_port_positions.positions_m["p0"][1] == 0.0
        sess_wall.advance_to(18 * 1e-3, observe=None)
        sess_wall.set_port_positions({"p0": (53e-6, 33e-6, 5e-6)}, boundary_mode="strict")
        sess_wall.advance_to(20 * 1e-3, observe=None)
        end_wall = sess_wall.checkpoint.state
        rep_wall = sess_wall.export_replay_spec(exact_grid=True)
    off_wall = run_windowed(rep_wall, policy=policy)
    assert same_state(end_wall, off_wall.final.state)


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


def test_demo_a_increment_grid_1pL_diffusing_water_closes_energy_and_replays_bit_for_bit(
    tmp_path,
):
    """FR-84 Phase 2d Tier-3 flagship Demo A certification at V_vox = 1 pL AND D_Water = 2e-9 m^2/s:
    - Full Wave 2 Demo A stack (2 autonomous bioenergetic swimmers, 6x4x4 buffered charged 3D grid,
      dx = 10 um / V_vox = 1 pL, Water = 55,000 mM with D_Water = 2e-9 m^2/s, storage_mode='increment',
      overlap_mode='volume_partitioned', trilinear, facilitated D_H = 16 D_B,
      cells.cycle.proton_coupled_multi_atp_synthase@1, FR-89 ExtendedLocalSpeciesReactions,
      4 coupled rotors + GrandResistanceCoupling, LiveMotorSession with row_checks='device',
      face_flux_readout='full_faces', mid-interval motor flip, Law A* overlap, y-wrap, x-reflection);
    - Verifies field_grid_energy <= 1e-14 pJ, compile_count == 1, row_checks_compile_count == 1,
      n_device_checks == 15 <= 31, 3D buffered discrete divergence <= 1e-12 fmol, sample_field_at()
      preview <= 32 eps, 0-ULP split-checkpoint restart (boundary & mid-interval), and 0-ULP
      offline replay (device & host);
    - Contrasts exact same spec with storage_mode='total' reproducing the ~9e-9 pJ field_grid_energy
      breach and check_values NumericalError refusal."""
    import math

    import pytest

    from cells.definitions import pump_composite_spec as cs
    from cells.execution import row_checks, runner
    from cells.execution.errors import NumericalError
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import (
        ion_rotary_serial,
        nadh_quinone_oxidoreductase_nonpumping,
        pep_sugar_phosphotransferase,
        proton_coupled_multi_atp_synthase,
        quinol_oxygen_proton_cycle,
    )
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from cells.registry.models import get_model
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    def _rodrigues(omega_vec, dt_s):
        theta_vec = np.asarray(omega_vec, dtype=np.float64) * float(dt_s)
        theta = float(np.linalg.norm(theta_vec))
        if theta < 1e-15:
            return np.eye(3, dtype=np.float64)
        u = theta_vec / theta
        ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
        k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)

    def _make_grand_resistance(scale=1.0):
        g = 2
        r_bb = np.diag(
            np.array([2.0e-8, 2.4e-8, 2.4e-8, 2.5e-20, 3.2e-20, 3.2e-20], dtype=np.float64) * scale
        )
        r_vo = (
            np.array(
                [[0.0, 1.0e-15, -0.5e-15], [1.0e-15, 0.0, 0.8e-15], [-0.5e-15, 0.8e-15, 0.0]],
                dtype=np.float64,
            )
            * scale
        )
        r_bb[:3, 3:] = r_vo
        r_bb[3:, :3] = r_vo.T
        r_bs = np.zeros((6, g), dtype=np.float64)
        r_bs[0, :] = -4.0e-16 * scale
        r_bs[3, :] = 1.5e-22 * scale
        for j in range(g):
            r_bs[1, j] = (2.0e-17 if j % 2 == 0 else -2.0e-17) * scale
            r_bs[5, j] = (1.0e-23 if j % 2 == 0 else -1.0e-23) * scale
        r_ss = np.full((g, g), 1.0e-24 * scale, dtype=np.float64)
        np.fill_diagonal(r_ss, 2.0e-22 * scale)
        r_grand = np.zeros((6 + g, 6 + g), dtype=np.float64)
        r_grand[:6, :6] = r_bb
        r_grand[:6, 6:] = r_bs
        r_grand[6:, :6] = r_bs.T
        r_grand[6:, 6:] = r_ss
        return r_grand

    class _CountingJit:
        def __init__(self, target, counts, key):
            self._target = target
            self._counts = counts
            self._key = key

        def lower(self, *args, **kwargs):
            self._counts[self._key] += 1
            return self._target.lower(*args, **kwargs)

    dt = 5e-5
    n_steps = 40
    k_exch = 2
    n_intervals = n_steps // k_exch
    t_seg = dt * k_exch
    c0 = 1.0
    t_k = 310.15
    dx = 1e-5  # 10 um voxels -> V_vox = 1.0 pL!
    grid_shape = (6, 4, 4)
    nx, ny, nz = grid_shape
    v_vox = cg.PL_PER_M3 * (dx ** 3)  # 1.0 pL
    v_cell = 1e-3  # 1 fL bacterial cell volume
    area, cap, v_m0 = 1e-12, 1e-14, -0.100
    end = dt * n_steps

    val = {
        "Na": 1, "K": 1, "Cl": -1, "H": 1, "B": 0,
        "ATP": -4, "ADP": -3, "Pi": -2, "Water": 0,
        "NAD": -1, "NADH": -2, "Q": 0, "QH2": 0, "O2": 0,
        "Sugar": 0, "SugarP": -2, "PEP": -3, "Pyruvate": -1, "E_cat": 0,
    }
    mu = {
        "Na": 0.0, "K": 0.0, "Cl": 0.0, "H": 0.0, "B": 0.0,
        "ATP": 12.0, "ADP": 0.0, "Pi": 0.0, "Water": -math.log(55000.0),
        "NAD": 0.0, "NADH": 8.0, "Q": 0.0, "QH2": 4.0, "O2": 10.0,
        "Sugar": 5.0, "SugarP": 2.0, "PEP": 10.0, "Pyruvate": 0.0, "E_cat": 0.0,
    }
    k_b = 1e-4
    mu_bh = math.log(k_b / c0)
    h_in, b_in = 10.0 ** (-4.4), 25.0
    h_eq_in = h_in + b_in * h_in / (h_in + k_b)
    h_ext0, b_ext0 = 10.0 ** (-3.6), 20.0
    h_eq_ext0 = h_ext0 + b_ext0 * h_ext0 / (h_ext0 + k_b)

    cell_c = {
        "Na": 15.0, "K": 140.0, "Cl": 30.0, "H": h_eq_in, "B": b_in,
        "ATP": 4.0, "ADP": 1.0, "Pi": 5.0, "Water": 55000.0,
        "NAD": 2.0, "NADH": 0.5, "Q": 1.0, "QH2": 1.0, "O2": 0.2,
        "Sugar": 1.0, "SugarP": 1.0, "PEP": 1.0, "Pyruvate": 1.0, "E_cat": 0.1,
    }
    ext_base_c = {
        "Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_eq_ext0, "B": b_ext0,
        "ATP": 1e-3, "ADP": 1e-3, "Pi": 1.0, "Water": 55000.0,
        "NAD": 1e-3, "NADH": 1e-3, "Q": 1e-3, "QH2": 1e-3, "O2": 0.25,
        "Sugar": 4.0, "SugarP": 1e-3, "PEP": 1e-3, "Pyruvate": 1e-3, "E_cat": 1e-3,
    }
    # Scaled by 1/10 for dx = 10 um so concentration spans match the 60 um chamber within LJ envelope
    grad_h = [1.5e3, 0.0, 0.0]
    grad_b = [1.0e3, 0.0, 0.0]
    grad_sugar = [4.0e4, 0.0, 0.0]
    init_positions = [
        [1.5 * dx, 1.5 * dx, 1.5 * dx],
        [4.5 * dx, 2.5 * dx, 1.5 * dx],
    ]
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    grid_init_arrays = {
        "H": (h_eq_ext0 + grad_h[0] * xs[None, None, :]) * np.ones((nz, ny, 1)),
        "B": (b_ext0 + grad_b[0] * xs[None, None, :]) * np.ones((nz, ny, 1)),
        "Sugar": (ext_base_c["Sugar"] + grad_sugar[0] * xs[None, None, :]) * np.ones((nz, ny, 1)),
        "O2": np.full((nz, ny, nx), ext_base_c["O2"], dtype=np.float64),
        "Water": np.full((nz, ny, nx), ext_base_c["Water"], dtype=np.float64),
    }
    fp_code = cg.FOOTPRINT_NAMES["trilinear"]
    k_st = cg.FOOTPRINT_SIZES[fp_code]
    idx0, w0 = cg.compute_stencils(
        np.asarray(init_positions, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.array([dx, dx, dx], dtype=np.float64),
        grid_shape,
        np.array([False, True, True], dtype=bool),
        np.full(2, fp_code, dtype=np.int64),
        np.ones(2, dtype=np.float64),
        k_st,
        xp=np,
    )
    grid_sp_names = ("H", "B", "Sugar", "O2", "Water")
    n_grid_stack = np.stack([grid_init_arrays[s] * v_vox for s in grid_sp_names], axis=0)
    sigma0, _ = cg.compute_overlap_partitions(idx0, w0, nx * ny * nz, xp=np)
    assert np.allclose(sigma0, 1.0)
    n_in0 = np.sum(w0[None, :, :] * n_grid_stack.reshape(5, -1)[:, idx0], axis=2)

    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(val[s] * cell_c[s] * v_cell for s in val)
    sp_list = []
    for s, z in val.items():
        e = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B":
            e["forms"] = [{"id": "BH", "counts": {"H": 1}, "standard_mu_RT": mu_bh, "valence": 1}]
        sp_list.append(e)

    r_nom_si = _make_grand_resistance(scale=1.0)
    r_tumble_si = _make_grand_resistance(scale=1.25)
    gr_nom = {
        f"cell_{i}": GrandResistanceCoupling(
            rotor_ids=(f"rot_a_{i}", f"rot_b_{i}"), matrix_si=r_nom_si, coupling_id=f"coup_{i}"
        )
        for i in range(2)
    }
    gr_tumble = {
        f"cell_{i}": GrandResistanceCoupling(
            rotor_ids=(f"rot_a_{i}", f"rot_b_{i}"), matrix_si=r_tumble_si, coupling_id=f"coup_{i}"
        )
        for i in range(2)
    }

    cells_list, extracellular, membranes, p_routes = [], [], [], []
    pops, rots, coups, t_ctrls, r_ctrls = [], [], [], [], []
    perm_zero = dict.fromkeys(val, 0.0)
    for i in range(2):
        cells_list.append(
            {
                "id": f"cell_{i}",
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
                "fixed_charge_equivalent_fmol": fixed_cell,
                "initial_charge_C": cap * v_m0,
            }
        )
        port_init_fmol = {s: ext_base_c[s] * v_vox for s in val}
        for si, sname in enumerate(grid_sp_names):
            port_init_fmol[sname] = float(n_in0[si, i])
        fixed_port = -q_cell_fmol - sum(val[s] * port_init_fmol[s] for s in val)
        extracellular.append(
            {
                "id": f"port_{i}",
                "volume_pL": v_vox,
                "initial_amount_fmol": port_init_fmol,
                "fixed_charge_equivalent_fmol": fixed_port,
                "initial_charge_C": -cap * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        host_m = f"mem_{i}"
        membranes.append(
            {
                "id": host_m,
                "inside": f"cell_{i}",
                "outside": f"port_{i}",
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": dict(perm_zero),
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        p_routes.extend(
            [
                {
                    "id": f"h_leak_{i}",
                    "patch": host_m,
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-8,
                },
                {
                    "id": f"sugar_port_{i}",
                    "patch": host_m,
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "Sugar",
                    "permeability_m_per_s": 1e-7,
                },
                {
                    "id": f"o2_port_{i}",
                    "patch": host_m,
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "O2",
                    "permeability_m_per_s": 1e-7,
                },
            ]
        )
        r_eff = gr_nom[f"cell_{i}"].effective_shaft_resistance_pN_nm_s_per_rad()
        pops_i = [
            {
                "id": f"pts_{i}",
                "host": host_m,
                "law": pep_sugar_phosphotransferase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"Sugar": "Sugar", "PEP": "PEP", "SugarP": "SugarP", "Pyruvate": "Pyruvate"},
                "parameters": {"K_Sugar_mM": 0.5, "K_PEP_mM": 0.5},
                "held_rows": [],
            },
            {
                "id": f"ndh2_{i}",
                "host": host_m,
                "law": nadh_quinone_oxidoreductase_nonpumping.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"NADH": "NADH", "Q": "Q", "NAD": "NAD", "QH2": "QH2", "H": "H"},
                "parameters": {"K_NADH_mM": 0.1, "K_Q_mM": 0.2},
                "held_rows": [],
            },
            {
                "id": f"ox_{i}",
                "host": host_m,
                "law": quinol_oxygen_proton_cycle.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"QH2": "QH2", "O2": "O2", "Q": "Q", "H": "H"},
                "parameters": {"n_H": 4, "k_O2": 1e-4},
                "held_rows": [],
            },
            {
                "id": f"atpsyn_{i}",
                "host": host_m,
                "law": proton_coupled_multi_atp_synthase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"ADP": "ADP", "Pi": "Pi", "ATP": "ATP", "H": "H", "Water": "Water"},
                "parameters": {
                    "n_H": 10, "n_ATP": 3, "affinity_share": 3, "K_ADP_mM": 0.2, "K_Pi_mM": 1.0
                },
                "held_rows": [],
            },
            {
                "id": f"mot_a_{i}",
                "host": host_m,
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-7,
                "roles": {"ion": "H"},
                "parameters": {"steps_per_turn": 26, "intermediate_energy_kT": 1.5, "inhibition_k_mM": 1e-3},
                "held_rows": [],
                "one_way": True,
            },
            {
                "id": f"mot_b_{i}",
                "host": host_m,
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-7,
                "roles": {"ion": "H"},
                "parameters": {"steps_per_turn": 26, "intermediate_energy_kT": 1.5, "inhibition_k_mM": 1e-3},
                "held_rows": [],
                "one_way": True,
            },
        ]
        pops.extend(pops_i)
        for p_item in pops_i:
            t_ctrls.append({"transporter_id": p_item["id"], "schedule": [{"time": 0.0, "availability": 1.0}]})
        rots.extend(
            [
                {
                    "id": f"rot_a_{i}",
                    "host": host_m,
                    "count": 10,
                    "drag": {"value": float(r_eff[0, 0]), "per": "rad_per_s"},
                    "turned_by": f"mot_a_{i}",
                    "external_source": "load",
                },
                {
                    "id": f"rot_b_{i}",
                    "host": host_m,
                    "count": 10,
                    "drag": {"value": float(r_eff[1, 1]), "per": "rad_per_s"},
                    "turned_by": f"mot_b_{i}",
                    "external_source": "load",
                },
            ]
        )
        coups.append(
            {
                "id": f"coup_{i}",
                "rotors": [f"rot_a_{i}", f"rot_b_{i}"],
                "resistance": {"per": "rad_per_s", "matrix": r_eff.tolist()},
            }
        )
        r_ctrls.extend(
            [
                {"rotor_id": f"rot_a_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
                {"rotor_id": f"rot_b_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
            ]
        )

    buffered_nodes = ["cell_0", "cell_1", "port_0", "port_1"]
    pb_block = [
        {
            "read_id": "cells.binding.rapid_binding@1",
            "ligand_rows": ["H"],
            "binders": {n: ["B"] for n in buffered_nodes},
            "k_on_per_mM_s": {"B": {"H": 1e9}},
            "proton_row": "H",
        }
    ]
    raw = cs.frozen_definition(
        {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": t_k,
                "standard_concentration_mM": c0,
                "species": sp_list,
                "cells": cells_list,
                "extracellular": extracellular,
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_references": ["port_0", "port_1"],
                },
                "membranes": membranes,
                "channels": [],
                "junctions": [],
                "faces": [],
                "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
                proton_buffer.MODEL_KEY: pb_block,
                passive_routes.MODEL_KEY: p_routes,
                transporter.MODEL_KEY: {
                    "populations": pops,
                    "rotors": rots,
                    "rotor_couplings": coups,
                },
                "moieties": [
                    {"id": "Adenine", "weights": {"ATP": 1, "ADP": 1}},
                    {"id": "Nicotinamide", "weights": {"NAD": 1, "NADH": 1}},
                    {"id": "Quinone", "weights": {"Q": 1, "QH2": 1}},
                    {"id": "Phosphate", "weights": {"ATP": 3, "ADP": 2, "Pi": 1, "SugarP": 1, "PEP": 1}},
                    {"id": "Hexose", "weights": {"Sugar": 1, "SugarP": 1}},
                    {"id": "C3", "weights": {"PEP": 1, "Pyruvate": 1}},
                ],
            },
            "experiment": {
                "end_time": end,
                "observation_times": [0.0, end / 2, end],
                "membrane_controls": [
                    {"membrane_id": m["id"], "schedule": [{"time": 0.0, "availability": 1.0}]}
                    for m in membranes
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
                "transporter_controls": t_ctrls,
                transporter.ROTOR_SCHEDULE_KEY: r_ctrls,
            },
            "execution": {
                "backend": "cpu",
                "solver": fx.IMEX,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "dt": dt,
                "max_steps": n_steps + 16,
                "capacity": 2,
                "extracellular_capacity": 2,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-12),
            },
        }
    )
    listed = [
        rfx.species("H", moieties={"H_el": 1}, mu=mu["H"]),
        rfx.species("ATP", moieties={"Ad": 1, "P": 3, "O": 13, "H_el": 12}, mu=mu["ATP"]),
        rfx.species("ADP", moieties={"Ad": 1, "P": 2, "O": 10, "H_el": 12}, mu=mu["ADP"]),
        rfx.species("Pi", moieties={"P": 1, "O": 4, "H_el": 1}, mu=mu["Pi"]),
        rfx.species("Water", moieties={"O": 1, "H_el": 2}, mu=mu["Water"]),
        rfx.species("PEP", moieties={"C3": 1, "P": 1, "O": 6, "H_el": 2}, mu=mu["PEP"]),
        rfx.species("Pyruvate", moieties={"C3": 1, "O": 3, "H_el": 3}, mu=mu["Pyruvate"]),
        rfx.species("SugarP", moieties={"Hex": 1, "P": 1, "O": 9, "H_el": 11}, mu=mu["SugarP"]),
        rfx.species("E_cat", moieties={"E": 1}, mu=mu["E_cat"]),
    ]
    rxs = [
        {
            "id": "atp_hydrolysis",
            "sites": {"cells": "all"},
            "reactants": {"ATP": 1, "Water": 1},
            "products": {"ADP": 1, "Pi": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": "E_cat",
            "catalytic_rate_per_s": 0.1 / 55000.0,
            "saturation_mM": {"ATP": 1.0, "ADP": 0.5, "Pi": 2.0},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [
                {
                    "law": "hill_inhibition",
                    "species": "ADP",
                    "half_saturation_mM": 2.0,
                    "hill_coefficient": 2.0,
                    "basal_fraction": 0.15,
                }
            ],
        },
        {
            "id": "pyruvate_kinase",
            "sites": {"cells": "all"},
            "reactants": {"PEP": 1, "ADP": 1, "H": 1},
            "products": {"Pyruvate": 1, "ATP": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.05,
            "saturation_mM": {"PEP": 0.4, "ADP": 0.5, "H": 1e-4, "Pyruvate": 1.0, "ATP": 2.0},
            "denominator": "independent",
            "affinity_share": 2,
            "factors": [
                {
                    "law": "hill_activation",
                    "species": "SugarP",
                    "half_saturation_mM": 0.5,
                    "hill_coefficient": 2.0,
                }
            ],
        },
    ]
    raw = rfx.with_reactions(raw, listed, rxs, [(r["id"], None, [(0.0, 1.0)]) for r in rxs], c0=c0)
    raw["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "overlap_mode": "volume_partitioned",
            "grid": {
                "shape": list(grid_shape),
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [dx, dx, dx],
                "boundaries": {
                    "x_low": {"kind": "neumann"},
                    "x_high": {"kind": "neumann"},
                    "y_low": {"kind": "periodic"},
                    "y_high": {"kind": "periodic"},
                    "z_low": {"kind": "periodic"},
                    "z_high": {"kind": "periodic"},
                },
                "face_flux_readout": "full_faces",
                "storage_mode": "increment",
            },
            "electrolyte": {
                "counter_ion": "Cl",
                "background_ionic_strength_mM": 150.0,
                "max_liquid_junction_V": 1e-3,
            },
            "species": [
                {
                    "id": "H",
                    "diffusivity_m2_per_s": 1.6e-9,
                    "initial": {"form": "linear_gradient", "base_mM": h_eq_ext0, "gradient_mM_per_m": grad_h},
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "B",
                    "diffusivity_m2_per_s": 1.0e-10,
                    "initial": {"form": "linear_gradient", "base_mM": b_ext0, "gradient_mM_per_m": grad_b},
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "Sugar",
                    "diffusivity_m2_per_s": 5.0e-10,
                    "initial": {
                        "form": "linear_gradient",
                        "base_mM": ext_base_c["Sugar"],
                        "gradient_mM_per_m": grad_sugar,
                    },
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "O2",
                    "diffusivity_m2_per_s": 1.0e-9,
                    "initial": {"form": "uniform", "concentration_mM": ext_base_c["O2"]},
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "Water",
                    "diffusivity_m2_per_s": 2.0e-9,
                    "initial": {"form": "uniform", "concentration_mM": ext_base_c["Water"]},
                    "catalogue": None,
                    "evidence": None,
                },
            ],
            "ports": [
                {
                    "id": f"p_{i}",
                    "outside_node": f"port_{i}",
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": k_exch,
                    "initial_position_m": init_positions[i],
                }
                for i in range(2)
            ],
        }
    )
    raw["experiment"]["continuum_field_trajectories"] = {}

    spec = parse_spec(raw)
    assert cfe.increment_variant_key(spec.model) == ("buffered", "full_faces", False)
    model = get_model(spec.model)
    n_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
    assert n_checks == 15 and n_checks <= 31

    policy = WindowPolicy(window_steps=2, row_checks="device")
    counts = {"rollout_lower": 0, "checks_lower": 0}
    orig_r = runner._compiled_window_rollout
    orig_c = row_checks._compiled_window_checks
    runner._compiled_window_rollout = _CountingJit(orig_r, counts, "rollout_lower")
    row_checks._compiled_window_checks = _CountingJit(orig_c, counts, "checks_lower")

    eps = np.finfo(np.float64).eps
    boundary_modes = ("reflect", "periodic", "periodic")
    split_interval = n_intervals // 2  # boundary checkpoint at interval 10
    mid_ckpt_interval = split_interval + 1  # mid-interval checkpoint at interval 11 + dt
    snap_bnd_dir = tmp_path / "demo_a_inc_bnd_ckpt"
    snap_mid_dir = tmp_path / "demo_a_inc_mid_ckpt"

    recorded_actions = []
    max_div_err = 0.0
    max_field_grid_energy_abs = 0.0
    max_field_grid_energy_rel = 0.0
    max_water_mat_err = 0.0
    min_sigma_seen = 1.0
    total_wraps = 0
    total_reflections = 0

    try:
        with LiveMotorSession(spec, policy=policy, propulsion=gr_nom) as sess:
            assert isinstance(sess._field_op, cfe.BufferedContinuumFieldExchange)
            pos_lab = {f"p_{i}": np.asarray(init_positions[i], dtype=np.float64) for i in range(2)}
            rot_q = {f"cell_{i}": np.eye(3, dtype=np.float64) for i in range(2)}
            prev_sugar = None
            prev_preview = None
            prev_inc = np.asarray(
                sess.checkpoint.state.field_amount_increment_fmol, dtype=np.float64
            ).copy()
            p_host = sess._host_layout
            cur_prop_map = dict(gr_nom)
            snap_bnd_prop = dict(gr_nom)
            snap_mid_prop = dict(gr_nom)
            s_idx = np.arange(5, dtype=np.int64)[:, None, None]

            for m in range(n_intervals):
                t_target = (m + 1) * t_seg
                mid_switch = None
                if m == 5:
                    t_mid = m * t_seg + dt
                    sess.advance_to(t_mid, observe=None)
                    sess.set_rotor_controls(directions={"rot_a_1": -1})
                    mid_switch = {"t_mid": t_mid, "directions": {"rot_a_1": -1}}
                    seg = sess.advance_to(t_target, observe="end")
                elif m == mid_ckpt_interval:
                    t_mid = m * t_seg + dt
                    sess.advance_to(t_mid, observe=None)
                    snap_mid_prop = dict(cur_prop_map)
                    sess.save_snapshot(snap_mid_dir)
                    seg = sess.advance_to(t_target, observe="end")
                else:
                    seg = sess.advance_to(t_target, observe="end")

                fr, pr = seg.field_readout, seg.propulsion
                assert fr is not None and pr is not None
                if prev_preview is not None:
                    c_rel = float(
                        np.max(
                            np.abs(prev_preview.sampled_concentration_mM - fr.sampled_concentration_mM)
                            / np.maximum(np.abs(fr.sampled_concentration_mM), 1e-30)
                        )
                    )
                    ph_abs = float(np.max(np.abs(prev_preview.sampled_pH - fr.sampled_pH)))
                    assert c_rel <= 32 * eps and ph_abs <= 32 * eps

                st = sess.checkpoint.state
                g_after = np.asarray(st.field_amount_increment_fmol, dtype=np.float64)
                g_exch = prev_inc.copy()
                flat_ex = g_exch.reshape((5, -1))
                np.add.at(
                    flat_ex,
                    (s_idx, np.asarray(st.field_anchored_voxels)[None, :, :]),
                    -np.asarray(st.field_last_interval_slot_debit_fmol, dtype=np.float64),
                )
                fx_a = np.asarray(st.field_last_interval_face_transfer_x_fmol, dtype=np.float64)
                fy_a = np.asarray(st.field_last_interval_face_transfer_y_fmol, dtype=np.float64)
                fz_a = np.asarray(st.field_last_interval_face_transfer_z_fmol, dtype=np.float64)
                div_a = (
                    (fx_a[..., :-1] - fx_a[..., 1:])
                    + (fy_a[:, :, :-1, :] - fy_a[:, :, 1:, :])
                    + (fz_a[:, :-1, :, :] - fz_a[:, 1:, :, :])
                )
                div_err = float(np.max(np.abs((g_after - g_exch) - div_a)))
                max_div_err = max(max_div_err, div_err)
                assert div_err <= 1e-12
                prev_inc = g_after.copy()

                row = sess._model.STATE_TYPE(*(np.asarray(v) for v in st))
                bal = sess._model.balances(row, p_host)
                _, _, e_mag = sess._field_op.own_magnitudes(row, p_host, xp=np)
                fg_e = abs(float(bal["field_grid_energy"]))
                fg_rel = fg_e / max(float(e_mag), 1.0)
                max_field_grid_energy_abs = max(max_field_grid_energy_abs, fg_e)
                max_field_grid_energy_rel = max(max_field_grid_energy_rel, fg_rel)
                max_water_mat_err = max(max_water_mat_err, abs(float(bal["field_material"][4])))
                assert fg_e <= 1e-13, f"interval {m} field_grid_energy={fg_e}"
                assert fg_rel <= 1e-13, f"interval {m} field_grid_energy_rel={fg_rel}"
                min_sigma_seen = min(min_sigma_seen, float(np.min(fr.stage_volume_scale)))

                sugar_idx = fr.field_species_ids.index("Sugar")
                cur_sugar = [
                    float(fr.sampled_concentration_mM[sugar_idx, 0]),
                    float(fr.sampled_concentration_mM[sugar_idx, 1]),
                ]
                for ci in range(2):
                    cid, pid = f"cell_{ci}", f"p_{ci}"
                    bp = pr[cid]
                    w_body = np.asarray(bp.angular_velocity_rad_per_s, dtype=np.float64)
                    dr_body = np.asarray(bp.body_frame_integrated_displacement_m, dtype=np.float64)
                    q_mid = rot_q[cid] @ _rodrigues(w_body, 0.5 * t_seg)
                    rot_q[cid] = rot_q[cid] @ _rodrigues(w_body, t_seg)
                    pos_lab[pid] = pos_lab[pid] + q_mid @ dr_body

                if m == split_interval - 1:
                    snap_bnd_prop = dict(cur_prop_map)
                    sess.save_snapshot(snap_bnd_dir)

                ctrl_action = None
                if m < n_intervals - 1:
                    if m == 3:
                        cand_pos = {
                            "p_0": (2.5 * dx, 1.8 * dx, 1.5 * dx),
                            "p_1": (2.6 * dx, 1.9 * dx, 1.5 * dx),
                        }
                    elif m == 6:
                        cand_pos = {
                            "p_0": (2.9 * dx, 4.35 * dx, 1.7 * dx),
                            "p_1": (0.4 * dx, 1.8 * dx, 1.5 * dx),
                        }
                    elif m == 7:
                        cand_pos = {
                            "p_0": (3.2 * dx, 0.6 * dx, 1.8 * dx),
                            "p_1": (-0.25 * dx, 1.7 * dx, 1.6 * dx),
                        }
                    else:
                        cand_pos = {
                            "p_0": tuple(float(v) for v in (pos_lab["p_0"] + np.array([0.08 * dx, 0.04 * dx, 0.02 * dx]))),
                            "p_1": tuple(float(v) for v in (pos_lab["p_1"] + np.array([0.10 * dx, -0.03 * dx, 0.01 * dx]))),
                        }
                    tumble_0 = (m in (4, 12)) or (prev_sugar is not None and cur_sugar[0] < prev_sugar[0] - 1e-4)
                    tumble_1 = m in (8, 15)
                    dirs = {
                        "rot_a_0": -1 if tumble_0 else 1,
                        "rot_b_0": 1,
                        "rot_a_1": -1 if tumble_1 else 1,
                        "rot_b_1": 1,
                    }
                    c_res = {
                        "coup_0": (gr_tumble["cell_0"] if tumble_0 else gr_nom["cell_0"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                        "coup_1": (gr_tumble["cell_1"] if tumble_1 else gr_nom["cell_1"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                    }
                    prop_map = {
                        "cell_0": gr_tumble["cell_0"] if tumble_0 else gr_nom["cell_0"],
                        "cell_1": gr_tumble["cell_1"] if tumble_1 else gr_nom["cell_1"],
                    }
                    cur_prop_map = dict(prop_map)
                    upd = sess.set_controls(
                        directions=dirs,
                        coupling_resistance=c_res,
                        propulsion=prop_map,
                        port_positions=cand_pos,
                        boundary_mode=boundary_modes,
                    )
                    total_wraps += sum(
                        abs(int(c)) for tup in upd.ports.wrap_increments.values() for c in tup
                    )
                    total_reflections += sum(
                        abs(int(c)) for tup in upd.ports.reflection_increments.values() for c in tup
                    )
                    pos_lab["p_0"] = np.asarray(upd.ports.positions_m["p_0"], dtype=np.float64)
                    pos_lab["p_1"] = np.asarray(upd.ports.positions_m["p_1"], dtype=np.float64)
                    prev_preview = sess.sample_field_at()
                    ctrl_action = {
                        "directions": dirs,
                        "tumble": [tumble_0, tumble_1],
                        "port_positions": cand_pos,
                        "boundary_mode": boundary_modes,
                    }
                prev_sugar = cur_sugar
                recorded_actions.append({"m": m, "t_target": t_target, "mid_switch": mid_switch, "ctrl": ctrl_action})

            final_live_state = sess.checkpoint.state
            replay_spec = sess.export_replay_spec()
            assert counts["rollout_lower"] == 1
            assert counts["checks_lower"] == 1

        def _apply_recorded_ctrl(session, ctrl):
            t0_f, t1_f = ctrl["tumble"]
            session.set_controls(
                directions=ctrl["directions"],
                coupling_resistance={
                    "coup_0": (gr_tumble["cell_0"] if t0_f else gr_nom["cell_0"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                    "coup_1": (gr_tumble["cell_1"] if t1_f else gr_nom["cell_1"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                },
                propulsion={
                    "cell_0": gr_tumble["cell_0"] if t0_f else gr_nom["cell_0"],
                    "cell_1": gr_tumble["cell_1"] if t1_f else gr_nom["cell_1"],
                },
                port_positions=ctrl["port_positions"],
                boundary_mode=ctrl["boundary_mode"],
            )

        # Boundary split-checkpoint restart (0-ULP)
        with LiveMotorSession.load_snapshot(
            snap_bnd_dir, policy=policy, propulsion=snap_bnd_prop
        ) as sess_bnd:
            _apply_recorded_ctrl(sess_bnd, recorded_actions[split_interval - 1]["ctrl"])
            for m in range(split_interval, n_intervals):
                act = recorded_actions[m]
                sess_bnd.advance_to(act["t_target"], observe="end")
                if act["ctrl"] is not None:
                    _apply_recorded_ctrl(sess_bnd, act["ctrl"])
            assert same_state(final_live_state, sess_bnd.checkpoint.state)

        # Mid-interval split-checkpoint restart (0-ULP)
        with LiveMotorSession.load_snapshot(
            snap_mid_dir, policy=policy, propulsion=snap_mid_prop
        ) as sess_mid:
            for m in range(mid_ckpt_interval, n_intervals):
                act = recorded_actions[m]
                sess_mid.advance_to(act["t_target"], observe="end")
                if act["ctrl"] is not None:
                    _apply_recorded_ctrl(sess_mid, act["ctrl"])
            assert same_state(final_live_state, sess_mid.checkpoint.state)

        # Offline replay parity (device & host, 0-ULP)
        dev_replay = list(iter_windows(replay_spec, WindowPolicy(window_steps=8, row_checks="device")))
        host_replay = list(iter_windows(replay_spec, WindowPolicy(window_steps=8, row_checks="host")))
        assert any(w.row_checks.decided_by == "device" for w in dev_replay)
        assert same_state(final_live_state, dev_replay[-1].final.state)
        assert same_state(host_replay[-1].final.state, dev_replay[-1].final.state)
    finally:
        runner._compiled_window_rollout = orig_r
        row_checks._compiled_window_checks = orig_c

    assert min_sigma_seen < 1.0 and total_wraps > 0 and total_reflections > 0
    assert max_field_grid_energy_abs <= 1e-13 and max_div_err <= 1e-12
    assert max_water_mat_err <= 1e-15

    # Planted contrast: exact same spec switched to storage_mode="total" breaches field_grid_energy
    # (> 3e-12 pJ ENERGY_FLOOR_PJ) on 55,000 mM diffusing Water at V_vox = 1 pL and refuses check_values.
    raw_tot = copy.deepcopy(raw)
    raw_tot["model"]["operators"][-1]["grid"]["storage_mode"] = "total"
    raw_tot["experiment"]["end_time"] = 4 * dt
    raw_tot["experiment"]["observation_times"] = [0.0, 4 * dt]
    raw_tot["execution"]["jit"] = False
    spec_tot = parse_spec(raw_tot)
    m_tot = get_model(spec_tot.model)
    op_tot = next(op for op in m_tot.operators if op.LAW_ID == cfe.LAW_ID)
    st_t, p_t = m_tot.initial_values(spec_tot)
    times_t = [round(k * dt, 10) for k in range(5)]
    ctrls_t = cs.control_values(spec_tot, times_t)
    rows_t = [st_t]
    for k in range(4):
        c_t = m_tot.CONTROL_TYPE(*(v[k] for v in ctrls_t))
        st_t, ok_e = op_tot.event(st_t, c_t, p_t, xp=np)
        assert bool(ok_e)
        st_t, ok_h1 = op_tot.half_step(st_t, 0.5 * dt, c_t, p_t, xp=np)
        assert bool(ok_h1)
        st_t, ok_h2 = op_tot.half_step(st_t, 0.5 * dt, c_t, p_t, xp=np)
        assert bool(ok_h2)
        rows_t.append(st_t)
    bal_t = m_tot.balances(rows_t[-1], p_t)
    tot_fg_e = float(bal_t["field_grid_energy"])
    assert abs(tot_fg_e) > 3e-12
    hist_t = m_tot.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in rows_t], axis=0) for i in range(len(st_t)))
    )
    with pytest.raises(NumericalError, match="field_grid_energy"):
        m_tot.check_values(hist_t, spec_tot)
    print(
        f"[Demo A 1pL D_Water=2e-9] inc_max_field_grid_energy={max_field_grid_energy_abs:.3e} pJ "
        f"(rel={max_field_grid_energy_rel:.3e}), water_mat={max_water_mat_err:.3e} fmol, "
        f"tot_step4_field_grid_energy={tot_fg_e:.3e} pJ, max_div={max_div_err:.3e} fmol, "
        f"min_sigma={min_sigma_seen:.6f}, wraps={total_wraps}, reflections={total_reflections}, "
        f"n_checks={n_checks}, compile_count={counts['rollout_lower']}/{counts['checks_lower']}"
    )


def _cg_tier3_moving_motile_rod_world(
    *,
    dt: float = 1e-3,
    end_time: float = 0.010,
    with_continuum: bool = True,
    initial_drag_pN_nm_s_per_rad: float = 0.85,
    volume_rate_pL_per_s: float = 0.25,
    jit: bool = True,
):
    """Rod-shaped motile growing cell (R=0.5 um, L_0=2.0 um, area_coupling='rod_constant_radius')
    with cells.kind.rapid_proton_buffer@1, FR-89
    cells.species_reaction.reversible_saturable_detailed_balance@1 reaction,
    cells.cycle.ion_rotary_serial@1 proton motor + trapezoid heat,
    cells.operator.membrane_entity_state@1 + cells.operator.cell_growth@1, and optional Phase 2b
    moving buffered 3D continuum (4x4x4, 5 um spacing)."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op
    from cells.operators import species_reactions as sr

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    r_rod = 0.5e-6
    l0_m = 2.0e-6
    v_cell = float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15)  # exact L_0 = 2.0 um spherocylinder
    a0_m2 = float(2.0 * math.pi * r_rod * l0_m)
    c0_F = 0.01 * a0_m2
    v_m0 = -0.100
    dx = 5.0e-6
    v_vox = float(1e15 * dx**3)  # 0.125 pL -> phi_vol(0) ~ 0.0105 << 0.10

    pk_b = 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_free_cell = c0_mM * 10.0 ** (-7.4)
    b_cell = 25.0
    h_tot_cell = h_free_cell + b_cell * h_free_cell / (h_free_cell + kb)

    h_free_ext = c0_mM * 10.0 ** (-6.4)
    b_ext = 2.0
    h_tot_ext = h_free_ext + b_ext * h_free_ext / (h_free_ext + kb)

    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
        dict(id="S", valence=0, standard_mu_RT=0.0),
        dict(id="P", valence=0, standard_mu_RT=-0.6),
    ]
    valences = {"Na": 1, "K": 1, "Cl": -1, "H": 1, "B": -1, "S": 0, "P": 0}
    cell_conc = {"Na": 10.0, "K": 140.0, "Cl": 20.0, "H": h_tot_cell, "B": b_cell, "S": 4.0, "P": 1.0}
    ext_conc = {"Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_tot_ext, "B": b_ext, "S": 0.5, "P": 0.5}

    q0_C = c0_F * v_m0
    q0_fmol = q0_C / CHARGE_PER_FMOL
    cell_amts = {s: cell_conc[s] * v_cell for s in valences}
    ext_vol = v_vox if with_continuum else 1.0
    ext_amts = {s: ext_conc[s] * ext_vol for s in valences}
    fixed_cell = q0_fmol - sum(valences[s] * cell_amts[s] for s in valences)
    fixed_ext = (-q0_fmol if with_continuum else 0.0) - sum(valences[s] * ext_amts[s] for s in valences)

    ops = [
        dict(law=ms_op.LAW_ID, populations=[]),
        dict(
            law=cg_op.LAW_ID,
            cells=[
                dict(
                    cell_id="cell_0",
                    area_coupling="rod_constant_radius",
                    radius_m=r_rod,
                    patches=[dict(membrane_id="mem_0", specific_capacitance_F_per_m2=c0_F / a0_m2)],
                )
            ],
            capacitance_accounting="dissipated_heat",
            max_dilute_volume_fraction=0.10,
        ),
        dict(
            law=sr.LAW_ID,
            standard_concentration_mM=c0_mM,
            species=[
                dict(id="S", moieties={"M": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
                dict(id="P", moieties={"M": 1}, standard_mu_RT=-0.6, catalogue=None, evidence=None),
            ],
            reactions=[
                dict(
                    id="fr89_metab",
                    sites={"cells": ["cell_0"]},
                    reactants={"S": 1},
                    products={"P": 1},
                    law=sr.PASSIVE_SATURABLE_LAW,
                    catalyst=None,
                    max_rate_mM_per_s=2.0,
                    denominator="common_modular",
                    affinity_share=1,
                    saturation_mM={"S": 2.0, "P": 2.0},
                    factors=[],
                )
            ],
        ),
    ]

    init_pos = [1.5 * dx, 0.5 * dx, 0.5 * dx]
    exp_extra = {
        cg_op.CONTROLS_KEY: [
            dict(
                cell_id="cell_0",
                schedule=[dict(time=0.0, volume_rate_pL_per_s=volume_rate_pL_per_s)],
            )
        ],
        sr.CONTROLS_KEY: [
            dict(reaction_id="fr89_metab", site=None, schedule=[dict(time=0.0, multiplier=1.0)])
        ],
    }

    if with_continuum:
        ops.append(
            dict(
                law=cfe.LAW_ID,
                overlap_mode="volume_partitioned",
                electrolyte=dict(
                    counter_ion="Cl",
                    background_ionic_strength_mM=150.0,
                    max_liquid_junction_V=1e-3,
                ),
                grid=dict(
                    shape=[4, 2, 2],
                    low_m=[0.0, 0.0, 0.0],
                    spacing_m=[dx, dx, dx],
                    boundaries={
                        "x_low": {"kind": "neumann"},
                        "x_high": {"kind": "neumann"},
                        "y_low": {"kind": "neumann"},
                        "y_high": {"kind": "neumann"},
                        "z_low": {"kind": "neumann"},
                        "z_high": {"kind": "neumann"},
                    },
                ),
                species=[
                    dict(
                        id="H",
                        diffusivity_m2_per_s=1.6e-9,
                        initial=dict(form="uniform", concentration_mM=h_tot_ext),
                        catalogue=None,
                        evidence=None,
                    ),
                    dict(
                        id="B",
                        diffusivity_m2_per_s=1.0e-10,
                        initial=dict(form="uniform", concentration_mM=b_ext),
                        catalogue=None,
                        evidence=None,
                    ),
                ],
                ports=[
                    dict(
                        id="p_0",
                        outside_node="port_0",
                        footprint=dict(law="trilinear"),
                        exchange_interval_steps=2,
                        initial_position_m=init_pos,
                    )
                ],
            )
        )
        exp_extra[cfe.TRAJECTORIES_KEY] = {
            "p_0": [dict(time=0.0, position_m=init_pos)]
        }

    buf_map = {"cell_0": ["B"], "port_0": ["B"]} if with_continuum else {"cell_0": ["B"]}
    model = dict(
        id=cs.MODEL_ID,
        inner_model="cells.model.resolved_pump_tissue@3",
        operators=ops,
        temperature_K=310.15,
        standard_concentration_mM=c0_mM,
        species=species,
        cells=[
            dict(
                id="cell_0",
                volume_pL=v_cell,
                initial_amount_fmol=cell_amts,
                fixed_charge_equivalent_fmol=fixed_cell,
                initial_charge_C=q0_C,
            )
        ],
        extracellular=[
            dict(
                id="port_0",
                volume_pL=ext_vol,
                initial_amount_fmol=ext_amts,
                fixed_charge_equivalent_fmol=fixed_ext,
                initial_charge_C=(-q0_C if with_continuum else 0.0),
                reservoir=(not with_continuum),
                boundary_potential_V=0.0,
            )
        ],
        closure=dict(
            law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
            gauge_reference=("port_0" if with_continuum else None),
        ),
        membranes=[
            dict(
                id="mem_0",
                inside="cell_0",
                outside="port_0",
                area_m2=a0_m2,
                capacitance_F=c0_F,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        ],
        channels=[],
        junctions=[],
        faces=[],
        heat_bookings={transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
        **{
            proton_buffer.MODEL_KEY: [
                dict(
                    read_id=proton_buffer.KIND_ID,
                    proton_row="H",
                    buffers=buf_map,
                    k_on_per_mM_s={"B": 1e9},
                )
            ],
            passive_routes.MODEL_KEY: [
                dict(
                    id="h_leak",
                    patch="mem_0",
                    law="cells.route.proton_constant_field_leak@1",
                    species="H",
                    permeability_m_per_s=1e-9,
                )
            ],
            transporter.MODEL_KEY: dict(
                populations=[
                    dict(
                        id="m0",
                        host="mem_0",
                        law=ion_rotary_serial.DECLARED_ID,
                        orientation={"N": "a"},
                        capacity_fmol_s=3.612854493341793e-5,
                        roles={"ion": "H"},
                        parameters=dict(
                            steps_per_turn=60,
                            intermediate_energy_kT=3.2,
                            inhibition_k_mM=6.7e-4,
                        ),
                        held_rows=[],
                        one_way=True,
                    )
                ],
                rotors=[
                    dict(
                        id="r0",
                        host="mem_0",
                        count=1,
                        drag=dict(value=initial_drag_pN_nm_s_per_rad, per="rad_per_s"),
                        turned_by="m0",
                    )
                ],
            ),
        },
    )

    n_steps = int(round(end_time / dt))
    return dict(
        schema_version=1,
        model=model,
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, end_time],
            membrane_controls=[dict(membrane_id="mem_0", schedule=[dict(time=0.0, availability=1.0)])],
            channel_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            transporter_controls=[dict(transporter_id="m0", schedule=[dict(time=0.0, availability=1.0)])],
            **exp_extra,
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, n_steps + 4),
            capacity=1,
            extracellular_capacity=1,
            membrane_capacity=1,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=0,
            max_trace_bytes=1 << 28,
            jit=jit,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-10),
        ),
    )


def test_cell_growth_moving_field_live_session_reference3_and_restart(tmp_path, monkeypatch):
    """FR-65 Phase A1 compiled Tier-3 verification (Design §4.3 Reference 3 + moving Phase 2b
    buffered continuum + FR-89 passive saturable reaction + flagellar rotor + LiveMotorSession):
    - Verifies n_device_checks <= 31 and row_checks='device' passing with 0 failures;
    - Verifies compile_count == 1 and row_checks_compile_count == 1 across online updates to
      growth_rates, drag (from spherocylinder_grand_resistance(L(t), R, eta)), propulsion, and
      port_positions via atomic LiveMotorSession.set_controls(...);
    - Verifies analytical Stokes drag scaling: R_eff(L(t)) increases strictly, |U/omega| decreases
      strictly, and engine omega(t) & BodyPropulsionState.linear_velocity_m_per_s match closed-form
      spherocylinder Stokes mobility & motor torque balance;
    - Verifies exact energy, two-plate charge (Q_c + Q_o == 0, 0 C electrode charge), growth,
      membrane entity, FR-89 reaction, rotor, and Phase 2b continuum closure (< 1e-12);
    - Verifies 0-ULP mid-run save_snapshot/load_snapshot continuation AND 0-ULP export_replay_spec
      offline run_windowed parity."""
    import math

    from cells.execution import live_session as ls
    from cells.execution import row_checks, runner
    from cells.execution.live_session import (
        LiveMotorSession,
        spherocylinder_grand_resistance,
    )
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.laws.electrochemistry import CHARGE_PER_FMOL, F as FARADAY, R as R_GAS
    from cells.laws.reactions import rapid_proton_buffer as rpb
    from cells.models import pump_composite_adapter as adapter
    from cells.operators import cell_growth as cg_op
    from cells.registry.models import get_model
    from scipy.optimize import brentq

    r_rod = 0.5e-6
    l0_m = 2.0e-6
    eta = 1.0e-3
    flagellar_blocks = {
        "rotor_ids": ("r0",),
        "R_BW": np.array([[0.0], [0.0], [-2.0e-15], [0.0], [0.0], [2.0e-21]], dtype=np.float64),
        "R_WW": np.array([[1.5e-21]], dtype=np.float64),
    }
    gr0 = spherocylinder_grand_resistance(l0_m, r_rod, eta, flagellar_blocks)
    r_eff0 = float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])

    # Growth volume rate chosen so rod elongates noticeably over [0, 0.010] while phi_vol << 0.10.
    v_add_per_um_pL = float(math.pi * (r_rod**2) * 1.0e-6 * 1e15)  # ~7.854e-4 pL per um
    v_rate_init = 200.0 * v_add_per_um_pL  # +0.4 um per 2 ms interval

    raw = _cg_tier3_moving_motile_rod_world(
        dt=1e-3,
        end_time=0.010,
        with_continuum=True,
        initial_drag_pN_nm_s_per_rad=r_eff0,
        volume_rate_pL_per_s=v_rate_init,
        jit=True,
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    n_device_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
    assert n_device_checks <= 31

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
    snap_dir = tmp_path / "cg_live_snap_004"
    dx = 5.0e-6
    pos_cur = np.array([1.5 * dx, 0.5 * dx, 0.5 * dx], dtype=np.float64)

    r_eff_trace = [r_eff0]
    mv_z_trace = [float(gr0.propulsion_mobility()[0][2, 0])]
    lengths_trace = [l0_m]
    actions_after_snap = []
    prop_at_snap = None
    cur_gr = gr0
    cur_r_eff = r_eff0

    with LiveMotorSession(spec, policy=policy, propulsion={"cell_0": gr0}) as sess:
        assert sess.capabilities["growth"] is True
        assert sess.capabilities["ports"] is True
        assert sess.has_cell_growth is True

        rate_schedule = {0: 150.0 * v_add_per_um_pL, 1: 100.0 * v_add_per_um_pL, 2: 220.0 * v_add_per_um_pL, 3: 180.0 * v_add_per_um_pL}
        for k in range(5):
            t_target = (k + 1) * 0.002
            seg = sess.advance_to(t_target, observe="end")
            st = sess.checkpoint.state
            p_host = sess._host_layout
            sess_model = sess._model
            hst = sess_model.STATE_TYPE(*(np.asarray(v) for v in st))
            bal = sess_model.balances(hst, p_host)

            assert abs(float(bal["energy"])) < 1e-12
            assert abs(float(bal["field_grid_energy"])) < 1e-12
            assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
            assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
            assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
            assert float(np.max(np.abs(bal["membrane_area_entity"]))) < 1e-24
            assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) < 1e-26
            assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
            assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12

            # Two-plate charge conservation Q_c + Q_o == 0 and zero electrode charge.
            z_all = np.asarray(p_host.valence, dtype=np.float64).reshape(-1, 1)
            qc = np.asarray(p_host.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st.amount_increment), axis=0
            )
            qo = np.asarray(p_host.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-25
            assert float(np.max(np.abs(st.electrode_charge_transferred_C))) == 0.0

            # Analytical Reference 3 check: omega(t) and U_z(t) match closed-form Stokes tensor!
            bp = seg.propulsion["cell_0"]
            mv_now, mo_now = cur_gr.propulsion_mobility()
            omega_now = float(bp.rotor_speed_rad_s[0])
            assert omega_now > 0.0
            np.testing.assert_allclose(
                bp.linear_velocity_m_per_s, mv_now @ bp.rotor_speed_rad_s, rtol=1e-14, atol=1e-24
            )
            np.testing.assert_allclose(
                bp.angular_velocity_rad_per_s, mo_now @ bp.rotor_speed_rad_s, rtol=1e-14, atol=1e-24
            )
            np.testing.assert_allclose(
                bp.body_frame_integrated_displacement_m,
                mv_now @ seg.extents.delta_rotor_angle_rad,
                rtol=1e-14,
                atol=1e-24,
            )
            # Independent closed-form analytical Reference 3 check: solve exact 1D steady-state
            # motor-torque / spherocylinder Stokes resistance balance using scipy.optimize.brentq!
            view_now = sess_model.view(p_host, hst, xp=np)
            phi_now = adapter.node_potentials(hst, view_now, xp=np)
            vm_now = float(adapter.patch_voltages(phi_now, view_now, xp=np)[0])
            c0_mM = 1000.0
            kb = c0_mM * 10.0 ** (-7.0)
            v_c_now = float(view_now.volume[0])
            v_o_now = float(view_now.extracellular_volume[0])
            n_c_now = np.asarray(p_host.amount_reference[:, 0]) + np.asarray(hst.amount_increment[:, 0])
            n_o_now = np.asarray(p_host.extracellular_amount_reference[:, 0]) + np.asarray(
                hst.extracellular_amount_increment[:, 0]
            )
            c_h_cell, ok_hc = rpb.free_proton(
                np.asarray([n_c_now[3] / v_c_now]),
                np.asarray([[n_c_now[4] / v_c_now]]),
                np.asarray([[kb]]),
                xp=np,
            )
            c_h_port, ok_ho = rpb.free_proton(
                np.asarray([n_o_now[3] / v_o_now]),
                np.asarray([[n_o_now[4] / v_o_now]]),
                np.asarray([[kb]]),
                xp=np,
            )
            assert bool(ok_hc[0]) and bool(ok_ho[0])
            cn_h, cp_h = float(c_h_cell[0]), float(c_h_port[0])
            temp_K = 310.15
            theta_step = 2.0 * math.pi / 60.0
            n_per_fmol = 6.02214076e8
            kbt_pN_nm = (R_GAS * temp_K / 6.02214076e23) * 1e21
            d_kT = math.log(cp_h / cn_h) - FARADAY * vm_now / (R_GAS * temp_K)
            e_int = 3.2
            u_mot = math.exp(0.5 * (d_kT - e_int))
            k_eff = 3.612854493341793e-5 / (1.0 + cn_h / 6.7e-4)

            def _motor_res(
                om,
                _th=theta_step,
                _r=cur_r_eff,
                _kbt=kbt_pN_nm,
                _u=u_mot,
                _e=e_int,
                _ke=k_eff,
                _d=d_kT,
                _nf=n_per_fmol,
            ):
                w_kT = _th * _r * om / _kbt
                denom = _u + 1.0 / _u + 1.0 + math.exp(w_kT - _e)
                j_net = _ke * _u * (1.0 - math.exp(-_d + w_kT)) / denom
                return om - _th * _nf * j_net

            om_hi = d_kT * kbt_pN_nm / (theta_step * cur_r_eff)
            omega_ref = float(brentq(_motor_res, 0.0, om_hi, xtol=1e-14, rtol=1e-13))
            u_z_ref = float(mv_now[2, 0] * omega_ref)
            assert abs(omega_now - omega_ref) <= 1e-11 * max(1.0, abs(omega_ref))
            assert abs(float(bp.linear_velocity_m_per_s[2]) - u_z_ref) <= 1e-11 * max(
                1e-18, abs(u_z_ref)
            )
            assert abs(
                float(bp.total_viscous_power_pJ_s) - 1e-9 * cur_r_eff * omega_now**2
            ) <= 1e-12 * max(1e-12, float(bp.total_viscous_power_pJ_s))

            # Active growth + FR-89 metabolism + dilute fraction guard.
            l_now = float(cg_op.cell_lengths_m(hst, p_host, xp=np)[0])
            assert l_now > lengths_trace[-1]
            lengths_trace.append(l_now)
            assert float(np.max(np.asarray(seg.observations.max_voxel_volume_fraction))) < 0.10
            assert abs(float(hst.reaction_extent_fmol[0])) > 0.0
            assert float(hst.reaction_dissipated_energy_pJ[0]) > 0.0

            if k == 4:
                break

            # Online spherocylinder hydrodynamic drag rescaling + swimming step + growth modulation!
            next_gr = spherocylinder_grand_resistance(l_now, r_rod, eta, flagellar_blocks)
            next_r_eff = float(next_gr.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
            next_mv_z = float(next_gr.propulsion_mobility()[0][2, 0])
            assert next_r_eff > r_eff_trace[-1]  # longer rod -> stiffer effective shaft drag
            assert abs(next_mv_z) < abs(mv_z_trace[-1])  # longer rod -> lower U / omega mobility
            r_eff_trace.append(next_r_eff)
            mv_z_trace.append(next_mv_z)

            # Advance 3D port position using body-frame swimming displacement (reflected in box).
            disp = np.asarray(bp.body_frame_integrated_displacement_m, dtype=np.float64)
            pos_raw = pos_cur + np.array([1.2e-6, 0.5e-6, 0.0]) + disp
            mapped = sess.map_port_positions({"p_0": pos_raw}, boundary_mode="grid_reflect")
            pos_cur = np.asarray(mapped.positions_m["p_0"], dtype=np.float64)

            next_rate = rate_schedule[k]
            sess.set_controls(
                drag={"r0": next_r_eff},
                propulsion={"cell_0": next_gr},
                port_positions={"p_0": pos_raw},
                boundary_mode="grid_reflect",
                growth_rates={"cell_0": {"volume_rate_pL_per_s": next_rate}},
            )
            cur_gr = next_gr
            cur_r_eff = next_r_eff

            if k == 1:
                sess.save_snapshot(snap_dir)
                prop_at_snap = {"cell_0": next_gr}
            elif k > 1:
                actions_after_snap.append(
                    dict(
                        t_target=(k + 1) * 0.002,
                        r_eff=next_r_eff,
                        gr=next_gr,
                        pos_raw=pos_raw.copy(),
                        rate=next_rate,
                    )
                )

        assert counts["rollout_lower"] == 1 and sess.compile_count == 1
        assert counts["checks_lower"] == 1 and sess.row_checks_compile_count == 1
        assert sess.row_checks_report is not None and sess.row_checks_report["host_decided"]["failed"] == 0
        assert ls.spherocylinder_body_resistance_si(lengths_trace[-1], r_rod, eta)[2, 2] > (
            ls.spherocylinder_body_resistance_si(l0_m, r_rod, eta)[2, 2]
        )
        end_live = sess.checkpoint.state
        replay_spec = sess.export_replay_spec(exact_grid=True)

    # 0-ULP offline replay parity!
    off_res = run_windowed(replay_spec, policy=policy)
    assert same_state(end_live, off_res.final.state)

    # 0-ULP mid-run save_snapshot / load_snapshot continuation parity!
    with LiveMotorSession.load_snapshot(snap_dir, policy=policy, propulsion=prop_at_snap) as reloaded:
        assert reloaded.step_index == 4
        assert reloaded.capabilities["growth"] is True
        for act in actions_after_snap:
            reloaded.advance_to(act["t_target"], observe=None)
            reloaded.set_controls(
                drag={"r0": act["r_eff"]},
                propulsion={"cell_0": act["gr"]},
                port_positions={"p_0": act["pos_raw"]},
                boundary_mode="grid_reflect",
                growth_rates={"cell_0": {"volume_rate_pL_per_s": act["rate"]}},
            )
        reloaded.advance_to(0.010, observe=None)
        end_reloaded = reloaded.checkpoint.state
    assert same_state(end_live, end_reloaded)


def test_cell_growth_buffered_fr89_rotor_x2_convergence():
    """FR-65 Phase A1 compiled Tier-3 step-doubled X2 + 2nd-order step-halving convergence
    (Design §4.3 Reference 2): growing buffered rod + FR-89
    cells.species_reaction.reversible_saturable_detailed_balance@1 +
    cells.cycle.ion_rotary_serial@1 rotor + trapezoid heat on a reservoir bath:
    1) Passes step-doubled X2 (energy_check) with 0-ULP match vs non-X2 compiled run;
    2) Shows 2nd-order ARS(2,2,2) convergence (dt = 2 ms, 1 ms, 0.5 ms) on pH(T), V_m(T), and
       rotor angle theta(T), with < 1e-12 closure on energy/material/charge/growth ledgers."""
    import math

    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.registry.models import get_model

    # 1. Step-halving convergence across dt = 2e-3, 1e-3, 5e-4 sharing ONE compiled window program.
    policy_conv = WindowPolicy(window_steps=16, row_checks="device")
    results = {}
    for dt in (2e-3, 1e-3, 5e-4):
        raw_dt = _cg_tier3_moving_motile_rod_world(
            dt=dt,
            end_time=0.008,
            with_continuum=False,
            initial_drag_pN_nm_s_per_rad=0.85,
            volume_rate_pL_per_s=0.12,
            jit=True,
        )
        spec_dt = parse_spec(raw_dt)
        res_dt = run_windowed(spec_dt, policy=policy_conv)
        model_dt = get_model(spec_dt.model)
        st_f = model_dt.STATE_TYPE(*(np.asarray(v) for v in res_dt.final.state))
        p_f = type(res_dt.final.layout)(*(np.asarray(v) for v in res_dt.final.layout))
        bal = model_dt.balances(st_f, p_f)
        assert abs(float(bal["energy"])) < 1e-12
        assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
        assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
        assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12
        hist_f = model_dt.STATE_TYPE(*(np.asarray(v)[None] for v in st_f))
        obs = model_dt.observe_history(
            np.array([0.008], dtype=np.float64), hist_f, p_f, np.array([0.008], dtype=np.float64), spec_dt
        )
        results[dt] = dict(
            state=res_dt.final.state,
            pH=float(obs.pH[-1, 0]),
            Vm=float(obs.membrane_voltage_V[-1, 0]),
            theta=float(st_f.rotor_angle_rad[0]),
        )

    for key in ("pH", "Vm", "theta"):
        e_coarse = abs(results[2e-3][key] - results[1e-3][key])
        e_fine = abs(results[1e-3][key] - results[5e-4][key])
        if e_fine > 1e-12:
            order = math.log2(e_coarse / e_fine)
            assert 1.7 <= order <= 2.3, (
                f"{key} order={order:.3f} (e_coarse={e_coarse:.3e}, e_fine={e_fine:.3e})"
            )

    # 2. Step-doubled X2 check at dt = 1e-3, end_time = 0.008 (0-ULP parity vs non-X2 compiled run).
    raw_base = _cg_tier3_moving_motile_rod_world(
        dt=1e-3,
        end_time=0.008,
        with_continuum=False,
        initial_drag_pN_nm_s_per_rad=0.85,
        volume_rate_pL_per_s=0.12,
        jit=True,
    )
    spec_x2 = parse_spec(with_x2(raw_base))
    res_x2 = run(spec_x2)
    ec = res_x2.final.energy_check
    assert ec.held_out_of_band == 0
    assert abs(float(ec.residual)) < 1e-12
    assert ec.max_integration_error <= 2e-3
    assert ec.max_ratio <= 1.0
    assert float(res_x2.diagnostics["max_energy_balance_error_pJ"]) < 1e-12
    assert same_state(results[1e-3]["state"], res_x2.final.state)


def test_cell_growth_general_rapid_binding_sphere_vs_decimal():
    """FR-65 Phase A1 Design §4.3 Reference 2b (Tier 3): general multi-ligand
    cells.binding.rapid_binding@1 (H, Mg, ATP) + isotropic_sphere growing V_0 -> 2 V_0, verified
    against an independent 80-digit Decimal 2D Newton equilibrium solver (< 1e-12 rel) and
    composite energy closure (< 1e-12 pJ)."""
    import decimal
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.laws.electrochemistry import R as R_GAS
    from cells.registry.models import get_model
    from tests.unit.test_pump_composite_writers import _cg_grounded_phase2b_world

    temp_K = 310.15
    T = 0.008
    v0_sph = 2e-3
    a0_sph = float((36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * (v0_sph ** (2.0 / 3.0)))
    raw_gen = _cg_grounded_phase2b_world(
        v_cell=v0_sph,
        area_m2=a0_sph,
        cap_F=0.01 * a0_sph,
        v_m0=-0.050,
        area_coupling="isotropic_sphere",
        volume_rate=v0_sph / T,
        buffered_general=True,
        with_continuum=False,
        dt=T,
        end_time=T,
    )
    spec_gen = parse_spec(raw_gen)
    model_gen = get_model(spec_gen.model)
    st_gen0, p_gen = model_gen.initial_values(spec_gen)
    ctrl_gen = cs.control_values(spec_gen, [0.0])
    ctrl_gen0 = type(ctrl_gen)(*(np.asarray(v)[0] for v in ctrl_gen))
    st_gen, ok_gen = model_gen._half_step(model_gen.operators[1], st_gen0, T, ctrl_gen0, p_gen, xp=np)
    assert bool(ok_gen)
    model_gen.check_values(st_gen, spec_gen, steps=[1], layout=p_gen)
    bal_gen = model_gen.balances(st_gen, p_gen)
    assert abs(float(bal_gen["energy"])) < 1e-12

    da_sph_ref = float(
        (36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * ((2.0 * v0_sph) ** (2.0 / 3.0) - v0_sph ** (2.0 / 3.0))
    )
    assert abs(float(st_gen.growth_inserted_area_m2[0]) - da_sph_ref) <= 1e-14 * da_sph_ref

    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal
        dRT = D("1e-3") * D(repr(R_GAS)) * D(repr(temp_K))
        d_kh = D(1000) * (D(10) ** D("-6.5"))
        d_kmg = D(1000) * (D(10) ** D("-4.0"))
        n_ref = [D(repr(float(p_gen.amount_reference[i, 0]))) for i in range(5)]
        d_nu = n_ref[0] + n_ref[1]
        d_nh, d_nmg, d_natp = n_ref[2], n_ref[3], n_ref[4]

        def dec_gen_feq(dv_str):
            dv = D(dv_str)
            ht, mgt, bt = d_nh / dv, d_nmg / dv, d_natp / dv
            h, m = D("1e-4"), D("1.0")
            for _ in range(80):
                P = D(1) + h / d_kh + m / d_kmg
                f1 = h + bt * (h / d_kh) / P - ht
                f2 = m + bt * (m / d_kmg) / P - mgt
                j11 = D(1) + bt * (D(1) / d_kh) * (D(1) + m / d_kmg) / (P * P)
                j12 = -bt * (h / d_kh) * (D(1) / d_kmg) / (P * P)
                j21 = -bt * (m / d_kmg) * (D(1) / d_kh) / (P * P)
                j22 = D(1) + bt * (D(1) / d_kmg) * (D(1) + h / d_kh) / (P * P)
                det = j11 * j22 - j12 * j21
                dh = (j22 * f1 - j12 * f2) / det
                dm = (-j21 * f1 + j11 * f2) / det
                h -= dh
                m -= dm
                if abs(dh) <= D("1e-70") * abs(h) and abs(dm) <= D("1e-70") * abs(m):
                    break
            P = D(1) + h / d_kh + m / d_kmg
            ln = decimal.Decimal.ln
            return dRT * (
                d_nu * (ln(D(1) / dv) - D(1))
                + d_nh * ln(h)
                - dv * h
                + d_nmg * ln(m)
                - dv * m
                + d_natp * (ln(d_natp / dv) - D(1) - ln(P))
            )

        w_gen_dec = float(dec_gen_feq(repr(2.0 * v0_sph)) - dec_gen_feq(repr(v0_sph)))

    assert abs(float(st_gen.growth_volume_work_pJ[0]) - w_gen_dec) <= 1e-12 * abs(w_gen_dec)


# ------------------------------------------------------------------ FR-65/FR-73 Phase B1: moving_slot_division@1


def _msd_tier3_compiled_world(
    *,
    events: list[dict],
    rotor_split_mode: str = "integer",
    mismatch_carriers: list[dict] | None = None,
    port_positions: list[list[float]] | None = None,
    port_trajectories: dict | None = None,
    volume_rate_pL_per_s: float = 0.08,
    dt: float = 1e-3,
    end_time: float = 0.010,
    k_exch: int = 2,
    jit: bool = True,
):
    """Build a compiled 2-slot (1 founder + 1 dormant) Tier-3 dividing motile-rod world combining:
    - cells.operator.membrane_entity_state@1 (with @3 Kv1.5 voltage-gated channels),
    - cells.operator.cell_growth@1 (elongating_rod),
    - cells.operator.moving_slot_division@1 (RotaryMovingSlotDivision),
    - cells.operator.local_species_reactions@1 (FR-89 reversible_saturable_detailed_balance@1),
    - cells.operator.continuum_field_exchange@1 (Phase 2b buffered trilinear volume_partitioned),
    - cells.kind.rapid_proton_buffer@1 (v1),
    - cells.kind.transporter@1 (ion_rotary_serial@1, N_r = 2 on founder, trapezoid heat)."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op
    from cells.operators import moving_slot_division as msd_op
    from cells.operators import species_reactions as sr

    c0_mM = 1000.0
    ln10 = math.log(10.0)
    r_rod = 0.5e-6
    l0_m = 3.0e-6
    v_cell_m3 = math.pi * (r_rod**2) * (l0_m - 2.0 * r_rod) + (4.0 / 3.0) * math.pi * (r_rod**3)
    v_cell = float(v_cell_m3 * 1e15)  # ~2.094e-3 pL (0.4 * v_cell > hemisphere caps)
    a0_m2 = float(2.0 * math.pi * r_rod * l0_m)
    cm = 0.01
    c0_F = cm * a0_m2
    v_m0 = -0.060
    q0_C = c0_F * v_m0

    dx = 5.0e-6
    v_vox = float(1e15 * (dx**3))  # 0.125 pL (phi_vol ~ 0.01 << 0.10)

    pk_b = 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_out0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    b_out0 = 1.0
    h_tot_cell = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    h_tot_out = h_out0 + b_out0 * h_out0 / (h_out0 + kb)

    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
        dict(id="S", valence=0, standard_mu_RT=0.0),
        dict(id="P_prod", valence=0, standard_mu_RT=-1.5),
    ]
    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0)
    cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_tot_cell, B=b_cell0, S=2.5, P_prod=0.5)
    ext_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_tot_out, B=b_out0, S=2.0, P_prod=0.5)

    cells_list = []
    ext_list = []
    mem_list = []
    ch_list = []
    ch_pops = []
    ch_ctrls = []
    mem_ctrls = []
    growth_cells = []
    growth_ctrls = []
    t_pops = []
    t_rotors = []
    t_ctrls = []
    buf_map = {}

    cap_single = 3.612854493341793e-5
    for i in range(2):
        is_dormant = i == 1
        cid, oid, mid, chid = f"cell_{i}", f"port_{i}", f"mem_{i}", f"ch_k_{i}"
        qi = 0.0 if is_dormant else q0_C
        v_i = 0.5 * v_cell if is_dormant else v_cell
        a_i = 0.5 * a0_m2 if is_dormant else a0_m2
        c_i = 0.5 * c0_F if is_dormant else c0_F
        c_amts = {s: cell_conc[s] * v_i for s in valences}
        o_amts = {s: ext_conc[s] * v_vox for s in valences}
        fix_c = (qi / CHARGE_PER_FMOL) - sum(valences[s] * c_amts[s] for s in valences)
        fix_o = (-qi / CHARGE_PER_FMOL) - sum(valences[s] * o_amts[s] for s in valences)

        cells_list.append(
            dict(
                id=cid,
                volume_pL=v_i,
                initial_amount_fmol=c_amts,
                fixed_charge_equivalent_fmol=fix_c,
                initial_charge_C=qi,
            )
        )
        ext_list.append(
            dict(
                id=oid,
                volume_pL=v_vox,
                initial_amount_fmol=o_amts,
                fixed_charge_equivalent_fmol=fix_o,
                initial_charge_C=-qi,
                reservoir=False,
                boundary_potential_V=0.0,
            )
        )
        mem_list.append(
            dict(
                id=mid,
                inside=cid,
                outside=oid,
                area_m2=a_i,
                capacitance_F=c_i,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        )
        mem_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))
        ch_list.append(
            dict(
                id=chid,
                membrane_id=mid,
                kinetic_law="cells.channel.kv1p5_mh@1",
                permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
                max_permeability_m_per_s=1e-11,
                abundance=1.0,
                initial_gate=[0.25, 0.8] if not is_dormant else [0.0, 0.0],
            )
        )
        ch_pops.append(
            dict(
                channel_id=chid,
                functional_unit="Kv",
                catalogue=None,
                reference_density_per_m2=1e13,
            )
        )
        ch_ctrls.append(dict(channel_id=chid, schedule=[dict(time=0.0, availability=1.0)]))
        l_i = float(
            2.0 * r_rod + (v_i * 1e-15 - (4.0 / 3.0) * math.pi * (r_rod**3)) / (math.pi * (r_rod**2))
        )
        growth_cells.append(
            dict(
                cell_id=cid,
                area_coupling="rod_constant_radius",
                radius_m=r_rod,
                initial_length_m=l_i,
                patches=[dict(membrane_id=mid, specific_capacitance_F_per_m2=cm)],
            )
        )
        growth_ctrls.append(
            dict(
                cell_id=cid,
                schedule=[dict(time=0.0, volume_rate_pL_per_s=volume_rate_pL_per_s)],
            )
        )

        n_r_i = 1 if is_dormant else 2
        t_pops.append(
            dict(
                id=f"m_{i}",
                host=mid,
                law=ion_rotary_serial.DECLARED_ID,
                orientation={"N": "a"},
                capacity_fmol_s=float(n_r_i) * cap_single,
                roles={"ion": "H"},
                parameters=dict(
                    steps_per_turn=60,
                    intermediate_energy_kT=3.2,
                    inhibition_k_mM=6.7e-4,
                ),
                held_rows=[],
                one_way=True,
            )
        )
        t_rotors.append(
            dict(
                id=f"r_{i}",
                host=mid,
                count=n_r_i,
                drag=dict(value=1.0, per="rad_per_s"),
                turned_by=f"m_{i}",
            )
        )
        t_ctrls.append(dict(transporter_id=f"m_{i}", schedule=[dict(time=0.0, availability=1.0)]))
        buf_map[cid] = ["B"]
        buf_map[oid] = ["B"]

    if port_positions is None:
        port_positions = [[1.5 * dx, 0.5 * dx, 0.5 * dx], [2.5 * dx, 0.5 * dx, 0.5 * dx]]
    if port_trajectories is None:
        port_trajectories = {
            f"p_{i}": [dict(time=0.0, position_m=port_positions[i])] for i in range(2)
        }

    div_decl = dict(
        law=msd_op.LAW_ID,
        dormant_cells=["cell_1"],
        rotor_split_mode=rotor_split_mode,
        allow_nonmotile_daughter=False,
    )
    if mismatch_carriers is not None:
        div_decl["mismatch_carriers"] = mismatch_carriers

    ops = [
        dict(law=ms_op.LAW_ID, populations=ch_pops),
        dict(
            law=cg_op.LAW_ID,
            capacitance_accounting="electromechanical_work",
            max_dilute_volume_fraction=0.10,
            cells=growth_cells,
        ),
        div_decl,
        dict(
            law=sr.LAW_ID,
            standard_concentration_mM=c0_mM,
            species=[
                dict(id="S", moieties={"M": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
                dict(
                    id="P_prod",
                    moieties={"M": 1},
                    standard_mu_RT=-1.5,
                    catalogue=None,
                    evidence=None,
                ),
            ],
            reactions=[
                dict(
                    id="fr89_metab",
                    sites={"cells": ["cell_0", "cell_1"]},
                    reactants={"S": 1},
                    products={"P_prod": 1},
                    law=sr.PASSIVE_SATURABLE_LAW,
                    catalyst=None,
                    max_rate_mM_per_s=2.0,
                    denominator="common_modular",
                    affinity_share=1,
                    saturation_mM={"S": 1.5, "P_prod": 1.0},
                    factors=[],
                )
            ],
        ),
        dict(
            law=cfe.LAW_ID,
            overlap_mode="volume_partitioned",
            grid=dict(
                shape=[4, 1, 1],
                low_m=[0.0, 0.0, 0.0],
                spacing_m=[dx, dx, dx],
                boundaries=dict.fromkeys(
                    ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                    dict(kind="neumann"),
                ),
            ),
            electrolyte=dict(
                counter_ion="Cl",
                background_ionic_strength_mM=150.0,
                max_liquid_junction_V=1e-3,
            ),
            species=[
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=h_tot_out),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="B",
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=b_out0),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="K",
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=ext_conc["K"]),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="S",
                    diffusivity_m2_per_s=5e-10,
                    initial=dict(form="uniform", concentration_mM=ext_conc["S"]),
                    catalogue=None,
                    evidence=None,
                ),
            ],
            ports=[
                dict(
                    id=f"p_{i}",
                    outside_node=f"port_{i}",
                    footprint=dict(law="trilinear"),
                    exchange_interval_steps=k_exch,
                    initial_position_m=port_positions[i],
                )
                for i in range(2)
            ],
        ),
    ]

    n_steps = int(round(end_time / dt))
    return dict(
        schema_version=1,
        model=dict(
            id=cs.MODEL_ID,
            inner_model="cells.model.resolved_pump_tissue@3",
            operators=ops,
            temperature_K=310.15,
            standard_concentration_mM=c0_mM,
            species=species,
            cells=cells_list,
            extracellular=ext_list,
            closure=dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_references=["port_0", "port_1"],
            ),
            membranes=mem_list,
            channels=ch_list,
            junctions=[],
            faces=[],
            heat_bookings={transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            **{
                proton_buffer.MODEL_KEY: [
                    dict(
                        read_id=proton_buffer.KIND_ID,
                        proton_row="H",
                        buffers=buf_map,
                        k_on_per_mM_s={"B": 1e9},
                    )
                ],
                transporter.MODEL_KEY: dict(populations=t_pops, rotors=t_rotors),
            },
        ),
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, 0.002, 0.004, end_time],
            membrane_controls=mem_ctrls,
            channel_controls=ch_ctrls,
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            transporter_controls=t_ctrls,
            **{
                cg_op.CONTROLS_KEY: growth_ctrls,
                msd_op.EVENTS_KEY: events,
                sr.CONTROLS_KEY: [
                    dict(reaction_id="fr89_metab", site=None, schedule=[dict(time=0.0, multiplier=1.0)])
                ],
                cfe.TRAJECTORIES_KEY: port_trajectories,
            },
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, n_steps + 4),
            capacity=2,
            extracellular_capacity=2,
            membrane_capacity=2,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=2,
            max_trace_bytes=1 << 28,
            jit=jit,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-10),
        ),
    )


def test_moving_slot_division_compiled_growth_buffer_fr89_rotor_symmetric_and_asymmetric(
    monkeypatch,
    tmp_path,
):
    """FR-65/FR-73 Phase B1 compiled Tier-3 verification:
    Full 5-operator + proton_buffer + coupled ion_rotary_serial@1 rotor stack under
    jit=True and WindowPolicy(window_steps=8, row_checks='device'):
    1) Verifies n_device_checks <= 31 and compile_count == 1 (rollout_lower == 1, checks_lower == 1);
    2) Symmetric division (f = a = 0.5, integer 2 -> (1, 1) and continuous 2 -> (1.0, 1.0) splits):
       exact energy/material/charge/growth/membrane/division/field/rotor closure (< 1e-12) AND
       post-division daughter trajectory equality (|V_m1 - V_m2| < 1e-13 V, |pH_1 - pH_2| < 1e-13,
       |omega_1 - omega_2| < 1e-12 rad/s, |L_1 - L_2| < 1e-18 m) with dormant FR-89 reaction
       strictly zero before awakening and active afterwards;
    3) Asymmetric division (f = 0.4, a = 0.6, mismatch_carriers=[K, Cl], continuous rotor_fraction=0.6):
       row_checks='device' passes with 0 failures and all ledgers close (< 1e-12)."""
    from cells.execution import row_checks, runner
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.registry.models import get_model

    dx = 5.0e-6
    # Place founder port_0 and dormant port_1 at the exact mirror plane x=2.0*dx of the 4x1x1
    # Neumann grid before division (t in [0, 0.004]), so dormant port_1 has zero stencil leak while
    # dormant and the 3D grid stays exact mirror-symmetric; at t=0.004 both daughters awaken at
    # x=2.0*dx (sigma=0.5) and swim apart symmetrically (2.0 -> 1.2*dx vs 2.0 -> 2.8*dx)!
    sym_pos = [[2.0 * dx, 0.5 * dx, 0.5 * dx], [2.0 * dx, 0.5 * dx, 0.5 * dx]]
    sym_traj = {
        "p_0": [
            dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.010, position_m=[1.2 * dx, 0.5 * dx, 0.5 * dx]),
        ],
        "p_1": [
            dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.010, position_m=[2.8 * dx, 0.5 * dx, 0.5 * dx]),
        ],
    }
    policy = WindowPolicy(window_steps=2, row_checks="device")

    # 1. Symmetric integer rotor split 2 -> (1, 1) with compile_count == 1 verification.
    raw_sym_int = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="integer",
        port_positions=sym_pos,
        port_trajectories=sym_traj,
        volume_rate_pL_per_s=0.08,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    spec_sym_int = parse_spec(raw_sym_int)
    model = get_model(spec_sym_int.model)
    assert len(model.DEVICE_CHECKS) <= 31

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

    wins_sym_int = list(iter_windows(spec_sym_int, policy))
    assert counts["rollout_lower"] == 1
    assert counts["checks_lower"] == 1
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_sym_int)

    st_f = model.STATE_TYPE(*(np.asarray(v) for v in wins_sym_int[-1].final.state))
    p_f = type(wins_sym_int[-1].final.layout)(*(np.asarray(v) for v in wins_sym_int[-1].final.layout))
    bal = model.balances(st_f, p_f)
    assert abs(float(bal["energy"])) < 1e-12
    assert float(np.max(np.abs(bal["total"]))) < 1e-14
    assert float(np.max(np.abs(bal["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
    assert float(np.max(np.abs(bal["membrane_area_entity"]))) < 1e-24
    assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) < 1e-26
    assert float(np.max(np.abs(bal["population_abundance_entity"]))) < 1e-12
    assert float(np.max(np.abs(bal["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal["division_geometry_split"]))) < 1e-14
    assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
    assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
    assert abs(float(bal["field_grid_energy"])) < 1e-12
    assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
    assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12

    # Dormant slot awakened at t=0.004; FR-89 reaction was 0 while dormant and non-zero afterwards.
    assert [int(v) for v in st_f.division_active_cell_mask] == [1, 1]
    assert [int(v) for v in st_f.division_event_count] == [1, 1]
    assert float(st_f.rotor_angle_rad[1]) > 0.0
    assert float(st_f.reaction_extent_fmol[1]) != 0.0
    # Check t=0.002 pre-division state & observation: dormant cell_1 has 0 reaction_extent & 0 rotor_angle/speed.
    idx_pre_hist = int(np.argmin(np.abs(np.asarray(wins_sym_int[0].times) - 0.002)))
    assert float(np.asarray(wins_sym_int[0].history.reaction_extent_fmol)[idx_pre_hist, 1]) == 0.0
    assert float(np.asarray(wins_sym_int[0].history.rotor_angle_rad)[idx_pre_hist, 1]) == 0.0
    obs_by_t = {}
    for w in wins_sym_int:
        for k, t_val in enumerate(np.asarray(w.observations.times)):
            obs_by_t[round(float(t_val), 6)] = {
                name: np.asarray(val)[k] for name, val in vars(w.observations).items()
            }
    assert float(obs_by_t[0.002]["reaction_extent_fmol"][1]) == 0.0
    assert float(obs_by_t[0.002]["rotor_speed_rad_s"][1]) == 0.0
    # Post-division symmetric daughter trajectory equality at t=0.010!
    obs_end = obs_by_t[0.010]
    assert abs(float(obs_end["membrane_voltage_V"][0]) - float(obs_end["membrane_voltage_V"][1])) < 1e-13
    assert abs(float(obs_end["pH"][0]) - float(obs_end["pH"][1])) < 1e-13
    omega_0 = float(obs_end["rotor_speed_rad_s"][0])
    omega_1 = float(obs_end["rotor_speed_rad_s"][1])
    assert abs(omega_0 - omega_1) <= 1e-12 * max(1.0, abs(omega_0))
    assert abs(float(obs_end["growth_cell_length_m"][0]) - float(obs_end["growth_cell_length_m"][1])) < 1e-18
    # Two-plate electroneutrality Q_c + Q_o == 0 on both live daughters.
    view_f = model.view(p_f, st_f, xp=np)
    z_col = np.asarray(p_f.valence, dtype=np.float64)
    qc_f = np.asarray(view_f.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_f.amount_increment), axis=0
    )
    qo_f = np.asarray(view_f.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_f.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_f + qo_f))) < 1e-25

    # 2. Symmetric continuous split (2.0 -> 1.0, 1.0) matches integer split bitwise on final state!
    raw_sym_cont = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="continuous",
        port_positions=sym_pos,
        port_trajectories=sym_traj,
        volume_rate_pL_per_s=0.08,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    wins_sym_cont = list(iter_windows(parse_spec(raw_sym_cont), policy))
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_sym_cont)
    assert same_state(wins_sym_int[-1].final.state, wins_sym_cont[-1].final.state)

    # 3. Asymmetric division (f = 0.4, a = 0.6, mismatch_carriers=[K, Cl], rotor_fraction=0.6)
    #    with moving daughter ports after division!
    raw_asym = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.4,
                area_fraction=0.6,
                rotor_fraction=0.6,
            )
        ],
        rotor_split_mode="continuous",
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        port_positions=sym_pos,
        port_trajectories={
            "p_0": [
                dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.010, position_m=[1.1 * dx, 0.5 * dx, 0.5 * dx]),
            ],
            "p_1": [
                dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.010, position_m=[2.9 * dx, 0.5 * dx, 0.5 * dx]),
            ],
        },
        volume_rate_pL_per_s=0.06,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    spec_asym = parse_spec(raw_asym)
    wins_asym = list(iter_windows(spec_asym, policy))
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_asym)
    st_a = model.STATE_TYPE(*(np.asarray(v) for v in wins_asym[-1].final.state))
    p_a = type(wins_asym[-1].final.layout)(*(np.asarray(v) for v in wins_asym[-1].final.layout))
    bal_a = model.balances(st_a, p_a)
    assert abs(float(bal_a["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_a["total"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_a["growth_volume"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["division_geometry_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["field_material"]))) < 1e-13
    assert float(np.max(np.abs(bal_a["field_debit_sync"]))) < 1e-14
    assert abs(float(bal_a["field_grid_energy"])) < 1e-12
    assert float(np.max(np.abs(bal_a["rotor_turns"]))) < 1e-12
    assert float(np.max(np.abs(bal_a["rotor_energy"]))) < 1e-12
    assert float(st_a.division_split_work_pJ[0]) != 0.0
    view_a = model.view(p_a, st_a, xp=np)
    qc_a = np.asarray(view_a.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_a.amount_increment), axis=0
    )
    qo_a = np.asarray(view_a.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_a.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_a + qo_a))) < 1e-25

    # 4. Checkpoint/restart 0-ULP bitwise parity before (0.002), at (0.004), and after (0.006)
    #    the division boundary on the full 5-operator asymmetric world (0 extra XLA compiles).
    from cells.records.io import load_snapshot, write_snapshot

    whole_final = wins_asym[-1].final
    for label_ck, win_idx in (("pre_div", 0), ("at_div", 1), ("post_div", 2)):
        ck = wins_asym[win_idx].final
        snap_dir = tmp_path / label_ck
        write_snapshot(snap_dir, spec_asym, ck)
        saved_ck = load_snapshot(snap_dir)
        counts["rollout_lower"] = 0
        counts["checks_lower"] = 0
        resumed_wins = list(iter_windows(saved_ck.spec, policy, checkpoint=saved_ck.checkpoint))
        assert counts["rollout_lower"] == 1
        assert counts["checks_lower"] == 1
        assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in resumed_wins)
        resumed_final = resumed_wins[-1].final
        assert resumed_final.step_index == whole_final.step_index
        assert same_state(whole_final.state, resumed_final.state)
        for fname in type(whole_final.state)._fields:
            assert (
                np.asarray(getattr(whole_final.state, fname)).tobytes()
                == np.asarray(getattr(resumed_final.state, fname)).tobytes()
            ), f"{label_ck}: byte mismatch in {fname}"

    # 5. Blocker 3 compiled 4x2x2 (16-voxel) 140 mM K+ buffered trilinear grid + moving_slot_division@1
    #    under storage_mode="increment": compile_count == 1, len(DEVICE_CHECKS) <= 31,
    #    field_grid_energy < 1e-12 pJ, exact material/charge conservation.
    from cells.operators import continuum_field_exchange as cfe_op

    raw_inc = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="integer",
        port_positions=sym_pos,
        port_trajectories=sym_traj,
        volume_rate_pL_per_s=0.08,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    for op in raw_inc["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["shape"] = [4, 2, 2]
            op["grid"]["storage_mode"] = "increment"
    spec_inc = parse_spec(raw_inc)
    model_inc = get_model(spec_inc.model)
    assert any(
        type(o).__name__ == "DormantIncrementBufferedContinuumFieldExchange"
        for o in model_inc.operators
    )
    assert len(model_inc.DEVICE_CHECKS) <= 31
    counts["rollout_lower"] = 0
    counts["checks_lower"] = 0
    wins_inc = list(iter_windows(spec_inc, WindowPolicy(window_steps=5, row_checks="device")))
    assert counts["rollout_lower"] == 1
    assert counts["checks_lower"] == 1
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_inc)
    st_inc = model_inc.STATE_TYPE(*(np.asarray(v) for v in wins_inc[-1].final.state))
    p_inc = type(wins_inc[-1].final.layout)(*(np.asarray(v) for v in wins_inc[-1].final.layout))
    bal_inc = model_inc.balances(st_inc, p_inc)
    assert abs(float(bal_inc["field_grid_energy"])) < 1e-12
    assert abs(float(bal_inc["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_inc["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_inc["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_inc["rotor_turns"]))) < 1e-12
    view_inc = model_inc.view(p_inc, st_inc, xp=np)
    qc_inc = np.asarray(view_inc.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_inc.amount_increment), axis=0
    )
    qo_inc = np.asarray(view_inc.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_inc.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_inc + qo_inc))) < 1e-25


def _msd_reference5_world(
    *,
    l0_m: float = 3.2e-6,
    l_dorm_m: float = 2.2e-6,
    r_rod: float = 0.5e-6,
    initial_drag_pN_nm_s_per_rad: float = 1.0,
    volume_rate_pL_per_s: float = 0.19634954084936207,
    dt: float = 1e-3,
    end_time: float = 0.024,
    k_exch: int = 2,
    jit: bool = True,
):
    """Build Design §4.3 Reference 5 N_max=4 compiled dividing motile-rod world:
    1 founder (cell_0, N_r=4) + 3 dormant slots (cell_1..cell_3) on a 4x2x1 buffered trilinear
    increment-storage continuum grid with cell_growth@1 (rod_constant_radius), moving_slot_division@1,
    cells.operator.membrane_entity_state@1, cells.kind.rapid_proton_buffer@1, and ion_rotary_serial@1 rotors
    (N_r splits 4 -> (2,2) -> (1,1,1,1) cleanly)."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op
    from cells.operators import moving_slot_division as msd_op

    c0_mM = 1000.0
    ln10 = math.log(10.0)
    cm = 0.01
    v_m0 = -0.060
    dx = 6.0e-6
    v_vox = float(1e15 * (dx**3))  # 0.216 pL (even 4 cells in 1 voxel stay < 0.06 < 0.10)

    def _rod_v_a(length_m: float) -> tuple[float, float]:
        v_m3 = math.pi * (r_rod**2) * (length_m - 2.0 * r_rod) + (4.0 / 3.0) * math.pi * (r_rod**3)
        return float(v_m3 * 1e15), float(2.0 * math.pi * r_rod * length_m)

    v_founder, a_founder = _rod_v_a(l0_m)
    v_dorm, a_dorm = _rod_v_a(l_dorm_m)

    pk_b = 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_out0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    b_out0 = 1.0
    h_tot_cell = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    h_tot_out = h_out0 + b_out0 * h_out0 / (h_out0 + kb)

    species = [
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
    ]
    valences = dict(K=1, Cl=-1, H=1, B=-1)
    cell_conc = dict(K=140.0, Cl=20.0, H=h_tot_cell, B=b_cell0)
    ext_conc = dict(K=140.0, Cl=140.0, H=h_tot_out, B=b_out0)

    n_slots = 4
    center_pos = [2.0 * dx, 1.0 * dx, 0.5 * dx]
    cells_list, ext_list, mem_list, mem_ctrls = [], [], [], []
    growth_cells, growth_ctrls = [], []
    t_pops, t_rotors, t_ctrls, r_ctrls = [], [], [], []
    buf_map = {}
    cap_single = 3.612854493341793e-5

    for i in range(n_slots):
        is_dormant = i >= 1
        cid, oid, mid = f"cell_{i}", f"port_{i}", f"mem_{i}"
        v_i, a_i = (v_dorm, a_dorm) if is_dormant else (v_founder, a_founder)
        l_i = l_dorm_m if is_dormant else l0_m
        c_i = cm * a_i
        qi = 0.0 if is_dormant else c_i * v_m0
        c_amts = {s: cell_conc[s] * v_i for s in valences}
        o_amts = {s: ext_conc[s] * v_vox for s in valences}
        fix_c = (qi / CHARGE_PER_FMOL) - sum(valences[s] * c_amts[s] for s in valences)
        fix_o = (-qi / CHARGE_PER_FMOL) - sum(valences[s] * o_amts[s] for s in valences)

        cells_list.append(
            dict(
                id=cid,
                volume_pL=v_i,
                initial_amount_fmol=c_amts,
                fixed_charge_equivalent_fmol=fix_c,
                initial_charge_C=qi,
            )
        )
        ext_list.append(
            dict(
                id=oid,
                volume_pL=v_vox,
                initial_amount_fmol=o_amts,
                fixed_charge_equivalent_fmol=fix_o,
                initial_charge_C=-qi,
                reservoir=False,
                boundary_potential_V=0.0,
            )
        )
        mem_list.append(
            dict(
                id=mid,
                inside=cid,
                outside=oid,
                area_m2=a_i,
                capacitance_F=c_i,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        )
        mem_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))
        growth_cells.append(
            dict(
                cell_id=cid,
                area_coupling=cg_op.AREA_COUPLING_ROD,
                radius_m=r_rod,
                initial_length_m=l_i,
                patches=[dict(membrane_id=mid, specific_capacitance_F_per_m2=cm)],
            )
        )
        growth_ctrls.append(
            dict(
                cell_id=cid,
                schedule=[dict(time=0.0, volume_rate_pL_per_s=volume_rate_pL_per_s)],
            )
        )
        n_r_i = 1 if is_dormant else 4
        t_pops.append(
            dict(
                id=f"m_{i}",
                host=mid,
                law=ion_rotary_serial.DECLARED_ID,
                orientation={"N": "a"},
                capacity_fmol_s=float(n_r_i) * cap_single,
                roles={"ion": "H"},
                parameters=dict(
                    steps_per_turn=60,
                    intermediate_energy_kT=3.2,
                    inhibition_k_mM=6.7e-4,
                ),
                held_rows=[],
                one_way=True,
            )
        )
        t_rotors.append(
            dict(
                id=f"r_{i}",
                host=mid,
                count=n_r_i,
                drag=dict(value=initial_drag_pN_nm_s_per_rad, per="rad_per_s"),
                turned_by=f"m_{i}",
            )
        )
        t_ctrls.append(dict(transporter_id=f"m_{i}", schedule=[dict(time=0.0, availability=1.0)]))
        r_ctrls.append(
            dict(
                rotor_id=f"r_{i}",
                direction=[dict(time=0.0, direction=1)],
                drag=[dict(time=0.0, drag=initial_drag_pN_nm_s_per_rad)],
            )
        )
        buf_map[cid] = ["B"]
        buf_map[oid] = ["B"]

    ops = [
        dict(law=ms_op.LAW_ID, populations=[]),
        dict(
            law=cg_op.LAW_ID,
            capacitance_accounting=cg_op.CAP_MODE_WORK,
            max_dilute_volume_fraction=0.10,
            cells=growth_cells,
        ),
        dict(
            law=msd_op.LAW_ID,
            dormant_cells=[f"cell_{i}" for i in range(1, n_slots)],
            rotor_split_mode="integer",
            allow_nonmotile_daughter=False,
        ),
        dict(
            law=cfe.LAW_ID,
            overlap_mode="volume_partitioned",
            grid=dict(
                shape=[4, 2, 1],
                storage_mode="increment",
                low_m=[0.0, 0.0, 0.0],
                spacing_m=[dx, dx, dx],
                boundaries=dict.fromkeys(
                    ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                    dict(kind="neumann"),
                ),
            ),
            electrolyte=dict(
                counter_ion="Cl",
                background_ionic_strength_mM=140.0,
                max_liquid_junction_V=1e-3,
            ),
            species=[
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=h_tot_out),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="B",
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=b_out0),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="K",
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=ext_conc["K"]),
                    catalogue=None,
                    evidence=None,
                ),
            ],
            ports=[
                dict(
                    id=f"p_{i}",
                    outside_node=f"port_{i}",
                    footprint=dict(law="trilinear"),
                    exchange_interval_steps=k_exch,
                    initial_position_m=center_pos,
                )
                for i in range(n_slots)
            ],
        ),
    ]

    n_steps = int(round(end_time / dt))
    return dict(
        schema_version=1,
        model=dict(
            id=cs.MODEL_ID,
            inner_model="cells.model.resolved_pump_tissue@3",
            operators=ops,
            temperature_K=310.15,
            standard_concentration_mM=c0_mM,
            species=species,
            cells=cells_list,
            extracellular=ext_list,
            closure=dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_references=[f"port_{i}" for i in range(n_slots)],
            ),
            membranes=mem_list,
            channels=[],
            junctions=[],
            faces=[],
            heat_bookings={transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            **{
                proton_buffer.MODEL_KEY: [
                    dict(
                        read_id=proton_buffer.KIND_ID,
                        proton_row="H",
                        buffers=buf_map,
                        k_on_per_mM_s={"B": 1e9},
                    )
                ],
                transporter.MODEL_KEY: dict(populations=t_pops, rotors=t_rotors),
            },
        ),
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, 0.006, 0.014, 0.020, end_time],
            membrane_controls=mem_ctrls,
            channel_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            transporter_controls=t_ctrls,
            **{
                transporter.ROTOR_SCHEDULE_KEY: r_ctrls,
                cg_op.CONTROLS_KEY: growth_ctrls,
                msd_op.EVENTS_KEY: [],
                cfe.TRAJECTORIES_KEY: {
                    f"p_{i}": [dict(time=0.0, position_m=center_pos)] for i in range(n_slots)
                },
            },
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, n_steps + 4),
            capacity=n_slots,
            extracellular_capacity=n_slots,
            membrane_capacity=n_slots,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=0,
            max_trace_bytes=1 << 28,
            jit=jit,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-10),
        ),
    )


def test_live_motor_session_moving_slot_division_reference5_compiled(monkeypatch, tmp_path):
    """FR-65/FR-73 Phase B2 compiled Tier-3 Reference 5 verification:
    N_max=4 (1 founder + 3 dormant) motile rods growing & dividing across 3 generations
    (1 -> 2 at t=0.004 -> 4 simultaneous at t=0.012 -> 5th trigger slots_exhausted at t=0.020)
    with dynamic GrandResistanceCoupling expansion, buffered increment-storage trilinear
    continuum, cells.kind.rapid_proton_buffer@1, WindowPolicy(window_steps=8, row_checks='device'), jit=True:
    1) compile_count == 1, row_checks_compile_count == 1, len(DEVICE_CHECKS) <= 31, 0 host failures;
    2) All ledgers closed (< 1e-12 energy/field/rotor, < 1e-14 material/growth/division, < 1e-25 charge);
    3) session.write_relations(tmp_path) passes cells.relations@2 validation with exact 7 lives
       (0:0 -> 0:1, 0:2 -> 0:3, 0:4 & 1:1, 1:2), parent_of, occupies, division_split_work_pJ
       record pointer, and status='incomplete' / incomplete_reason='slots_exhausted';
    4) export_replay_spec offline iter_windows reproduces 0-ULP bitwise-identical final state;
    5) Mid-run save_snapshot (at t=0.006 after gen-1, before gen-2) + LiveMotorSession.load_snapshot
       reproduces 0-ULP bitwise-identical continuation through simultaneous gen-2 division and
       slots_exhausted (zero D239 continuity bypass) plus byte-identical relations@2 tables."""
    import json
    import math

    from cells.execution import row_checks, runner
    from cells.execution.live_session import (
        LiveMotorSession,
        spherocylinder_grand_resistance,
    )
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.records import relations as rel
    from cells.registry.models import get_model

    r_rod = 0.5e-6
    eta = 1.0e-3
    l0_m = 3.2e-6
    l_div_m = 4.0e-6

    def _make_propulsion(rid: str, length_m: float):
        # Aspect ratio p = L / (2*R) stays strictly >= 2.0 across all generations.
        assert length_m >= 2.0 * (2.0 * r_rod)
        return spherocylinder_grand_resistance(
            length_m,
            r_rod,
            eta,
            {
                "rotor_ids": (rid,),
                "R_BW": np.array([[0.0], [0.0], [-2.0e-15], [0.0], [0.0], [2.0e-21]], dtype=np.float64),
                "R_WW": np.array([[1.5e-21]], dtype=np.float64),
            },
        )

    def _prop_factory(_cid, *, volume_pL, area_m2, length_m, rotor_ids, coupling_id, is_daughter):
        return _make_propulsion(rotor_ids[0], float(length_m))

    gr0 = _make_propulsion("r_0", l0_m)
    r_eff0 = float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    v_add_per_um_pL = float(math.pi * (r_rod**2) * 1.0e-6 * 1e15)
    v_rate = 250.0 * v_add_per_um_pL  # +0.5 um per 2 ms exchange interval

    raw = _msd_reference5_world(
        l0_m=l0_m,
        l_dorm_m=2.2e-6,
        r_rod=r_rod,
        initial_drag_pN_nm_s_per_rad=r_eff0,
        volume_rate_pL_per_s=v_rate,
        dt=1e-3,
        end_time=0.024,
        k_exch=2,
        jit=True,
    )
    spec = parse_spec(raw)
    model_base = get_model(spec.model)
    assert any(
        type(o).__name__ == "DormantIncrementBufferedContinuumFieldExchange"
        for o in model_base.operators
    )
    assert len(model_base.DEVICE_CHECKS) <= 31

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

    policy = WindowPolicy(window_steps=8, row_checks="device")
    snap_dir = tmp_path / "ref5_snap_006"
    rel_dir = tmp_path / "ref5_rel_full"
    rel_dir_res = tmp_path / "ref5_rel_resumed"

    with LiveMotorSession(spec, policy=policy, propulsion={"cell_0": gr0}) as sess:
        assert len(sess._model.DEVICE_CHECKS) <= 31
        assert sess.capabilities["division"] is True
        assert sess.active_cell_ids == ("cell_0",)
        assert sess.dormant_cell_ids == ("cell_1", "cell_2", "cell_3")

        sess.set_division_thresholds(
            length_m=l_div_m,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            propulsion_factory=_prop_factory,
            auto_trigger=True,
        )

        # Stage 1: advance to t=0.006 -> Gen-1 divides at t=0.004 (1 -> 2) and executes on [0.004, 0.006].
        seg1 = sess.advance_to(0.006, observe="end")
        assert sess.status == "active"
        assert sess.active_cell_ids == ("cell_0", "cell_1")
        assert sess.dormant_cell_ids == ("cell_2", "cell_3")
        assert len(sess.division_history) == 1
        assert abs(sess.division_history[0].time - 0.004) < 1e-15
        assert set(sess.propulsion_couplings.keys()) == {"cell_0", "cell_1"}
        pr2 = sess.propulsion_readout()
        assert set(pr2.keys()) == {"cell_0", "cell_1"}
        assert all(float(pr2[b].total_viscous_power_pJ_s) > 0.0 for b in ("cell_0", "cell_1"))
        steps2 = sess.step_propulsion(seg1)
        assert set(steps2.keys()) == {"cell_0", "cell_1"}

        # Save mid-run snapshot AFTER Gen-1 executed, BEFORE Gen-2 simultaneous division!
        sess.save_snapshot(snap_dir)
        prop_at_006 = dict(sess.propulsion_couplings)

        # Stage 2: advance to t=0.014 -> Gen-2 simultaneous division at t=0.012 (2 -> 4) & execute!
        seg2 = sess.advance_to(0.014, observe="end")
        assert sess.status == "active"
        assert sess.active_cell_ids == ("cell_0", "cell_1", "cell_2", "cell_3")
        assert sess.dormant_cell_ids == ()
        assert len(sess.division_history) == 3
        assert abs(sess.division_history[1].time - 0.012) < 1e-15
        assert abs(sess.division_history[2].time - 0.012) < 1e-15
        assert set(sess.propulsion_couplings.keys()) == {"cell_0", "cell_1", "cell_2", "cell_3"}
        pr4 = sess.propulsion_readout()
        assert set(pr4.keys()) == {"cell_0", "cell_1", "cell_2", "cell_3"}
        assert all(float(pr4[b].total_viscous_power_pJ_s) > 0.0 for b in pr4)
        steps4 = sess.step_propulsion(seg2)
        assert set(steps4.keys()) == {"cell_0", "cell_1", "cell_2", "cell_3"}
        for bstep in steps4.values():
            assert np.allclose(bstep.orientation.T @ bstep.orientation, np.eye(3), atol=1e-12)

        # Stage 3: advance toward t=0.024 -> 5th division trigger at t=0.020 hits slots_exhausted!
        seg3 = sess.advance_to(0.024, observe="end")
        assert sess.status == "incomplete"
        assert sess.incomplete_reason == "slots_exhausted"
        assert abs(sess.time - 0.020) < 1e-15
        assert sess.step_index == 20
        assert len(seg3.divisions) == 1 and seg3.divisions[0].incomplete_reason == "slots_exhausted"
        assert sess.compile_count == 1
        assert sess.row_checks_compile_count == 1
        assert counts["rollout_lower"] == 1
        assert counts["checks_lower"] == 1
        rc_rep = sess.row_checks_report
        assert rc_rep is not None and rc_rep["windows"] == 10
        assert sum(rc_rep["host_decided"].values()) == 0

        # Verify all ledgers closed at pre-division slots_exhausted boundary.
        m_full = sess._model
        p_full = sess._host_layout
        st_full = m_full.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
        bal = m_full.balances(st_full, p_full)
        assert abs(float(bal["energy"])) < 1e-12
        assert abs(float(bal["field_grid_energy"])) < 1e-12
        assert float(np.max(np.abs(bal["total"]))) < 1e-14
        assert float(np.max(np.abs(bal["charge"]))) < 1e-25
        assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
        assert float(np.max(np.abs(bal["membrane_area_entity"]))) < 1e-24
        assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) < 1e-26
        assert float(np.max(np.abs(bal["division_material_split"]))) < 1e-14
        assert float(np.max(np.abs(bal["division_geometry_split"]))) < 1e-14
        assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
        assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
        assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
        assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12

        view_f = m_full.view(p_full, st_full, xp=np)
        assert [int(v) for v in st_full.division_active_cell_mask] == [1, 1, 1, 1]
        assert [float(v) for v in view_f.rotor_count] == [1.0, 1.0, 1.0, 1.0]
        assert all(float(v) > 0.0 for v in st_full.rotor_angle_rad)
        z_col = np.asarray(p_full.valence, dtype=np.float64).reshape(-1, 1)
        qc_f = np.asarray(view_f.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
            z_col * np.asarray(st_full.amount_increment), axis=0
        )
        qo_f = np.asarray(view_f.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
            z_col * np.asarray(st_full.extracellular_amount_increment), axis=0
        )
        assert float(np.max(np.abs(qc_f + qo_f))) < 1e-25

        # Export cells.relations@2 and validate with relations.read(..., files=True).
        desc_full = sess.write_relations(rel_dir)
        assert desc_full["format"] == rel.FORMAT_V2
        loaded_desc, loaded_tables = rel.read(rel_dir, files=True)
        assert loaded_desc["format"] == "cells.relations@2"
        lives_by_id = {lf.id: lf for lf in loaded_tables["lives"]}
        assert set(lives_by_id.keys()) == {
            "carrier:0_0",
            "carrier:0_1",
            "carrier:0_2",
            "carrier:0_3",
            "carrier:0_4",
            "carrier:1_1",
            "carrier:1_2",
        }
        assert sum(1 for lf in loaded_tables["lives"] if lf.end_reason == "divided") == 3
        assert sum(1 for lf in loaded_tables["lives"] if lf.end_reason == "censored") == 4
        assert lives_by_id["carrier:0_0"].birth_kind == "founder"
        assert lives_by_id["carrier:0_1"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_2"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_3"].parent == "carrier:0_1"
        assert lives_by_id["carrier:0_4"].parent == "carrier:0_1"
        assert lives_by_id["carrier:1_1"].parent == "carrier:0_2"
        assert lives_by_id["carrier:1_2"].parent == "carrier:0_2"
        assert len([e for e in loaded_tables["edges"] if e.relation == "parent_of"]) == 6
        assert len([e for e in loaded_tables["edges"] if e.relation == "occupies"]) == 7
        sup_edges = [e for e in loaded_tables["edges"] if e.relation == "supplies"]
        assert len(sup_edges) == 3
        assert all(e.weight_record == "division_split_work_pJ" for e in sup_edges)
        status_doc = json.loads((rel_dir / "session_status.json").read_text())
        assert status_doc["status"] == "incomplete"
        assert status_doc["incomplete_reason"] == "slots_exhausted"
        assert len(status_doc["slot_continuations"]) == 3

        replay_spec = sess.export_replay_spec()

    # Verify offline export_replay_spec 0-ULP bitwise parity via iter_windows (compiled CPU JAX).
    replay_wins = list(iter_windows(replay_spec, policy))
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in replay_wins)
    st_rep = replay_wins[-1].final.state
    assert replay_wins[-1].final.step_index == 20
    assert same_state(st_full, st_rep)
    for fname in type(st_full)._fields:
        assert (
            np.asarray(getattr(st_full, fname)).tobytes()
            == np.asarray(getattr(st_rep, fname)).tobytes()
        ), f"Reference 5 offline replay byte mismatch in {fname}"

    # Verify mid-run save_snapshot (t=0.006) + load_snapshot 0-ULP continuation through Gen-2 &
    # slots_exhausted (zero D239 continuity bypass) + compile_count == 1 + byte-identical relations!
    counts["rollout_lower"] = 0
    counts["checks_lower"] = 0
    with LiveMotorSession.load_snapshot(snap_dir, policy=policy, propulsion=prop_at_006) as resumed:
        assert resumed.status == "active"
        assert resumed.active_cell_ids == ("cell_0", "cell_1")
        assert resumed.dormant_cell_ids == ("cell_2", "cell_3")
        assert len(resumed.division_history) == 1
        resumed.set_division_thresholds(
            length_m=l_div_m,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            propulsion_factory=_prop_factory,
            auto_trigger=True,
        )
        resumed.advance_to(0.014, observe="end")
        assert resumed.active_cell_ids == ("cell_0", "cell_1", "cell_2", "cell_3")
        resumed.advance_to(0.024, observe="end")
        assert resumed.status == "incomplete"
        assert resumed.incomplete_reason == "slots_exhausted"
        assert resumed.step_index == 20
        assert resumed.compile_count == 1
        assert resumed.row_checks_compile_count == 1
        assert counts["rollout_lower"] == 1
        assert counts["checks_lower"] == 1
        st_res = resumed.checkpoint.state
        assert same_state(st_full, st_res)
        for fname in type(st_full)._fields:
            assert (
                np.asarray(getattr(st_full, fname)).tobytes()
                == np.asarray(getattr(st_res, fname)).tobytes()
            ), f"Reference 5 restart byte mismatch in {fname}"
        resumed.write_relations(rel_dir_res)
        assert (rel_dir / "relations.json").read_bytes() == (
            rel_dir_res / "relations.json"
        ).read_bytes()
        with (
            np.load(rel_dir / "relations.npz") as z_full,
            np.load(rel_dir_res / "relations.npz") as z_res,
        ):
            assert set(z_full.files) == set(z_res.files)
            for k_arr in z_full.files:
                assert z_full[k_arr].tobytes() == z_res[k_arr].tobytes()


