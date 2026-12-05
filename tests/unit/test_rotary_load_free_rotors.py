"""FR-61's free rotors compiled (docs/ROTARY_LOAD_DESIGN.md §14.7, §15), tier 2.

**World A:** two free rotors on a population axis of length zero, one torque switching and one rotor
locked at breakpoints, in one compile (tests/unit/test_rotary_load_runs.py's world_a). The run is the
closed form (ω = τ/γ on each step), every row passes the device's checks and the host's, a restart
from the checkpoint at a breakpoint ends bit for bit where the whole run ends, and the end-of-run
pairs hold both rotor ledgers.

Its reason: the first rotor axis run compiled, a free rotor's on its own. Its seconds: 23 to 37 on a
quieter CPU, up to 68 beside other jobs (one window program and the device's row checks' compile).
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.ledger_pairs import end_pairs
from tests.unit.test_rotary_load_runs import BREAK, DT, END, device_run, host_checks, same_state, world_a


def test_free_rotors_run_their_closed_form_compiled_check_on_the_device_and_restart_bitwise():
    """World A: the compiled windows' angles and drag heats are the closed form's sums (ω = τ/γ on
    each step); every row passes the device's checks and the host's; the restart at the breakpoint
    ends bit for bit; the end-of-run pairs hold both rotor ledgers. One window program and the row
    checks': about 30 s."""
    spec = parse_spec(world_a())  # The built-in registries, as a registered run's.
    whole, rows, result = device_run(spec)
    gamma = np.array([1.5, 0.5 / (2 * np.pi)])
    tau = np.array([[3.0, 2.0]] * 8 + [[-1.5, 2.0]] * 8)
    held = np.array([[1.0, 1.0]] * 12 + [[1.0, 0.0]] * 4)
    omega = tau / gamma * held
    assert omega.shape[0] == int(round(END / DT)) and sorted(rows)[0] == 0.0
    assert len(rows) == omega.shape[0] + 1  # Every accepted row, t = 0 first.
    f = result.final.state
    turned = np.sum(np.abs(omega) * DT, axis=0)
    assert np.all(np.abs(f.rotor_angle_rad - np.sum(omega * DT, axis=0)) <= 8e-16 * turned)
    drag = np.sum(np.array([2, 1]) * gamma * omega**2 * DT * 1e-9, axis=0)
    assert np.allclose(f.rotor_dissipated_energy_pJ, drag, rtol=4e-15, atol=0)
    diagnostics = host_checks(spec, rows)
    assert diagnostics["max_rotor_turns_error_rad"] == 0.0
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-23
    for w in whole:
        assert w.diagnostics["max_rotor_energy_error_pJ"] <= 1e-23
    pairs = end_pairs(result)
    assert {"rotor_energy", "rotor_turns"} <= set(pairs)
    assert all(abs(r) <= t for r, t in pairs.values())
    at_break = next(w.final for w in whole if w.final.time == BREAK)
    restarted, _, end = device_run(spec, at_break)
    assert same_state(f, end.final.state)


def test_buffered_multi_rotor_proton_leak_and_passive_reactions_close_ledgers():
    """FR-71 compiled end-to-end world: two ion_rotary_step@1 rotors (both orientations N=a and N=b,
    with torque reversal at 4 ms), two inert monoprotic buffers on cells.kind.rapid_proton_buffer@1,
    passive proton leak (cells.route.proton_constant_field_leak@1), and two passive closed
    charge-balanced reactions sharing the buffered proton row. Verifies device + host ledgers,
    free_log_sensitivity, partition residual <= 1e-13, and bitwise checkpoint restart.
    D224 landing note: compiled composite window program + device checks + restart (~50 s cold)."""
    import copy
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_step
    from cells.operators import species_reactions as sr
    from validation.tissue import pump_water_fixtures as wfx
    from validation.tissue import species_reactions_fixtures as rfx

    ln10 = math.log(10.0)
    c0 = 1000.0
    def h_of(ph):
        return c0 * 10.0 ** (-ph)
    raw = copy.deepcopy(wfx.heredity_cell("D", dt=DT, end_time=0.008))
    raw["experiment"]["observation_times"] = [0.0, 0.004, 0.008]
    m = raw["model"]
    cell = m["cells"][0]["id"]
    patch = m["membranes"][0]["id"]
    m["standard_concentration_mM"] = c0
    for s in m["species"]:
        s["standard_mu_RT"] = 0.0
    m["species"] += [
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B1", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-6.8 * ln10),
        dict(id="B2", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.6 * ln10),
        dict(id="HA", valence=0, standard_mu_RT=-7.0 * ln10),
        dict(id="A", valence=-1, standard_mu_RT=0.0),
        dict(id="H2C", valence=0, standard_mu_RT=-14.2 * ln10),
        dict(id="C2", valence=-2, standard_mu_RT=0.0),
    ]
    h0, k1, k2 = h_of(7.4), h_of(6.8), h_of(7.6)
    heq = h0 + 25.0 * h0 / (h0 + k1) + 25.0 * h0 / (h0 + k2)
    for node, h_c, b_c in (
        (m["cells"][0], heq, 25.0),
        (m["extracellular"][0], h_of(6.0), 1e-9),
    ):
        v = node["volume_pL"]
        node["initial_amount_fmol"] |= dict(
            H=h_c * v, B1=b_c * v, B2=b_c * v, HA=2.0 * v, A=1.0 * v, H2C=1.0 * v, C2=1.0 * v
        )
        node["fixed_charge_equivalent_fmol"] -= (h_c - 2 * b_c - 1.0 - 2.0) * v
    m["channels"] = []
    for p in m["membranes"]:
        p["pump"] = None
        p["permeability_m_per_s"] |= dict.fromkeys(("H", "B1", "B2", "HA", "A", "H2C", "C2"), 0.0)
    raw["execution"]["material_balance_atol_fmol"] |= dict.fromkeys(
        ("H", "B1", "B2", "HA", "A", "H2C", "C2"), 1e-10
    )
    for grp in ("channel_controls", "pump_controls", "calcium_pump_controls"):
        raw["experiment"][grp] = []
    m[proton_buffer.MODEL_KEY] = [
        dict(
            read_id="cells.kind.rapid_proton_buffer@1",
            proton_row="H",
            buffers={cell: ["B1", "B2"]},
            k_on_per_mM_s={"B1": 1e8, "B2": 1e8},
        )
    ]
    m[passive_routes.MODEL_KEY] = [
        dict(
            id="h_leak",
            patch=patch,
            law=passive_routes.LEAK_LAW_ID,
            species="H",
            permeability_m_per_s=1e-8,
        )
    ]
    m[transporter.MODEL_KEY] = dict(
        populations=[
            dict(
                id="m_in", host=patch, law=ion_rotary_step.DECLARED_ID,
                orientation={"N": "a"}, capacity_fmol_s=5e-9, roles={"ion": "H"},
                parameters=dict(steps_per_turn=4, load_share=0.5, voltage_share=0.5),
                held_rows=[], one_way=True,
            ),
            dict(
                id="m_out", host=patch, law=ion_rotary_step.DECLARED_ID,
                orientation={"N": "b"}, capacity_fmol_s=3e-9, roles={"ion": "H"},
                parameters=dict(steps_per_turn=6, load_share=0.5, voltage_share=0.5),
                held_rows=[], one_way=True,
            ),
        ],
        rotors=[
            dict(id="r_in", host=patch, count=1, drag=dict(value=0.05, per="rad_per_s"),
                 turned_by="m_in", external_source="load"),
            dict(id="r_out", host=patch, count=1, drag=dict(value=0.04, per="rad_per_s"),
                 turned_by="m_out", external_source="load"),
        ],
    )
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(
            rotor_id="r_in",
            torque=[dict(time=0.0, torque_pN_nm=4.0), dict(time=0.004, torque_pN_nm=-20.0)],
        ),
        dict(
            rotor_id="r_out",
            torque=[dict(time=0.0, torque_pN_nm=-5.0), dict(time=0.004, torque_pN_nm=20.0)],
        ),
    ]
    raw["experiment"]["transporter_controls"] = [
        dict(transporter_id="m_in", schedule=[dict(time=0.0, availability=1.0)]),
        dict(transporter_id="m_out", schedule=[dict(time=0.0, availability=1.0)]),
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
        dict(
            id="H2C",
            moieties={"H": 2, "C": 1},
            standard_mu_RT=-14.2 * ln10,
            catalogue=None,
            evidence=None,
        ),
        dict(id="C2", moieties={"C": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(id="ha", sites={"cells": [cell]}, reactants={"HA": 1}, products={"H": 1, "A": 1},
             law=sr.PASSIVE_LAW, forward_rate_per_s=4.0, factors=[]),
        dict(id="h2c", sites={"cells": [cell]}, reactants={"H2C": 1}, products={"H": 2, "C2": 1},
             law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[]),
    ]
    raw = rfx.with_reactions(
        cs.frozen_definition(raw),
        listed,
        rxs,
        [("ha", None, [(0.0, 1.0)]), ("h2c", None, [(0.0, 1.0)])],
        c0=c0,
    )
    spec = parse_spec(raw)
    whole, rows, result = device_run(spec)
    diagnostics = host_checks(spec, rows)
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-18
    assert diagnostics["max_rotor_turns_error_rad"] <= 1e-10
    pairs = end_pairs(result)
    assert all(abs(r) <= t for r, t in pairs.values())
    # Verify torque reversal moved rotor_in forward then backward and reactions progressed
    f = result.final.state
    assert float(rows[0.004].rotor_angle_rad[0]) > 0.0
    assert float(f.rotor_angle_rad[0]) < float(rows[0.004].rotor_angle_rad[0])
    assert np.all(np.asarray(f.reaction_dissipated_energy_pJ) >= 0.0)
    assert np.all(np.asarray(f.reaction_work_pJ) == 0.0)
    # Verify v1 free_log_sensitivity is active and finite on the buffered proton row
    p_layout = result.final.layout
    read, ok = proton_buffer.stage_read(f, p_layout, xp=np)
    assert bool(ok)
    sens, held = proton_buffer.free_log_sensitivity(read, p_layout, xp=np)
    h_idx = list(spec.model.species_ids).index("H")
    assert bool(held[h_idx, 0]) and float(sens[h_idx, h_idx, 0]) > 0.0
    # Verify bitwise checkpoint restart at t = 4 ms
    at_mid = next(w.final for w in whole if abs(float(w.final.time) - 0.004) < 1e-12)
    _, _, end = device_run(spec, at_mid)
    assert same_state(f, end.final.state)
