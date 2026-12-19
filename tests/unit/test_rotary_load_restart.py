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


_MOVED_HELPERS = {
    "_fr88_make_grand_resistance_si": "tests.unit.test_rotary_load_restart_part5",
    "_fr88_multicell_world": "tests.unit.test_rotary_load_restart_part5",
    "_cg_tier3_moving_motile_rod_world": "tests.unit.test_rotary_load_restart_part7",
    "_msd_tier3_compiled_world": "tests.unit.test_rotary_load_restart_part9",
    "_msd_reference5_world": "tests.unit.test_rotary_load_restart_part10",
}


def __getattr__(name: str):
    mod_name = _MOVED_HELPERS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(mod_name), name)

