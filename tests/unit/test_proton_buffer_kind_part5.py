"""Part 5 of B4 / rapid-buffer Tier-3 suite (sharded from test_proton_buffer_kind_part2.py):
FR-80 buffered held bath with buffered cell, rotors, trapezoid reactions, device dt, and restart.
"""


import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.registry.models import get_model
from tests.unit.test_proton_buffer_kind import (
    C0_MM,
    LN10,
    _held_bath_leak_world,
    _total_h_v1,
    _window_run,
)


def test_buffered_held_bath_with_buffered_cell_rotors_trapezoid_reactions_device_dt_and_restart():
    """FR-80 full coupled world: buffered held bath (0.0001 mM free H+, 0.5001 mM total H) +
    buffered cell + passive proton leak + cells.cycle.ion_rotary_step@1 +
    cells.cycle.ion_rotary_serial@1 + cells.heat.trapezoid_nonnegative@1 +
    cells.operator.local_species_reactions@1. Matches unbuffered held-bath reference
    to < 1e-12 across PMF, flux, leak heat, rotor velocities/angles, external work, and reservoir
    work; verifies host/device parity, dt vs dt/2 convergence, and bitwise checkpoint restart.
    D224 landing note: 2 compiled composite window programs reusing width=2 across host/device,
    dt/2, and restart (~52 s cold)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_serial, ion_rotary_step
    from cells.operators import species_reactions as sr
    from validation.tissue import species_reactions_fixtures as rfx

    def build(bath_buffered, *, dt=1e-3):
        raw = _held_bath_leak_world(
            bath_buffered=bath_buffered,
            cell_buffered=True,
            dt=dt,
            end_time=0.004,
        )
        raw["experiment"]["observation_times"] = [0.0, 0.002, 0.004]
        m = raw["model"]
        cell = m["cells"][0]["id"]
        patch = m["membranes"][0]["id"]
        m["species"] += [
            dict(id="HA", valence=0, standard_mu_RT=-7.0 * LN10),
            dict(id="A", valence=-1, standard_mu_RT=0.0),
        ]
        for node in (*m["cells"], *m["extracellular"]):
            v = node["volume_pL"]
            node["initial_amount_fmol"] |= dict(HA=2.0 * v, A=1.0 * v)
            node["fixed_charge_equivalent_fmol"] += 1.0 * v
        for p in m["membranes"]:
            p["permeability_m_per_s"] |= dict(HA=0.0, A=0.0)
        raw["execution"]["material_balance_atol_fmol"] |= dict(HA=1e-10, A=1e-10)
        m["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        m[transporter.MODEL_KEY] = dict(
            populations=[
                dict(
                    id="m_step",
                    host=patch,
                    law=ion_rotary_step.DECLARED_ID,
                    orientation={"N": "a"},
                    capacity_fmol_s=5e-9,
                    roles={"ion": "H"},
                    parameters=dict(steps_per_turn=4, load_share=0.5, voltage_share=0.5),
                    held_rows=[],
                    one_way=True,
                ),
                dict(
                    id="m_serial",
                    host=patch,
                    law=ion_rotary_serial.DECLARED_ID,
                    orientation={"N": "a"},
                    capacity_fmol_s=1e-5,
                    roles={"ion": "H"},
                    parameters=dict(
                        steps_per_turn=30,
                        intermediate_energy_kT=3.0,
                        inhibition_k_mM=5e-4,
                    ),
                    held_rows=[],
                    one_way=True,
                ),
            ],
            rotors=[
                dict(
                    id="r_step",
                    host=patch,
                    count=1,
                    drag=dict(value=0.05, per="rad_per_s"),
                    turned_by="m_step",
                    external_source="load",
                ),
                dict(
                    id="r_serial",
                    host=patch,
                    count=1,
                    drag=dict(value=0.15, per="rad_per_s"),
                    turned_by="m_serial",
                    external_source="load",
                ),
            ],
        )
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
            dict(rotor_id="r_step", torque=[dict(time=0.0, torque_pN_nm=3.0)]),
            dict(rotor_id="r_serial", torque=[dict(time=0.0, torque_pN_nm=-2.5)]),
        ]
        raw["experiment"]["transporter_controls"] = [
            dict(transporter_id="m_step", schedule=[dict(time=0.0, availability=1.0)]),
            dict(transporter_id="m_serial", schedule=[dict(time=0.0, availability=1.0)]),
        ]
        listed = [
            dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="HA",
                moieties={"H": 1, "A": 1},
                standard_mu_RT=-7.0 * LN10,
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
                forward_rate_per_s=4.0,
                factors=[],
            )
        ]
        return rfx.with_reactions(
            cs.frozen_definition(raw), listed, rxs, [("ha", None, [(0.0, 1.0)])], c0=C0_MM
        )

    spec_buf = parse_spec(build(True, dt=1e-3))
    spec_ref = parse_spec(build(False, dt=1e-3))
    spec_half = parse_spec(build(True, dt=5e-4))

    dev_buf, obs_buf, fin_buf = _window_run(spec_buf, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_buf, width=2, row_checks="host")
    _, obs_ref, fin_ref = _window_run(spec_ref, width=2, row_checks="device")
    _, _, fin_half = _window_run(spec_half, width=2, row_checks="device")

    f_buf, f_ref, f_host, f_half = fin_buf.state, fin_ref.state, fin_host.state, fin_half.state
    # Bitwise parity between device and host row checks.
    for a, b in zip(f_buf, f_host, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    # Match unbuffered held-bath reference to < 1e-12 on all observables and works.
    assert np.allclose(
        np.asarray(f_buf.rotor_angle_rad), np.asarray(f_ref.rotor_angle_rad), rtol=1e-12, atol=0.0
    )
    assert np.allclose(
        np.asarray(obs_buf.rotor_speed_rad_s[-1]),
        np.asarray(obs_ref.rotor_speed_rad_s[-1]),
        rtol=1e-12,
        atol=0.0,
    )
    assert np.allclose(
        np.asarray(f_buf.rotor_external_work_pJ),
        np.asarray(f_ref.rotor_external_work_pJ),
        rtol=1e-12,
        atol=0.0,
    )
    assert float(f_buf.passive_dissipated_energy_pJ[0]) == pytest.approx(
        float(f_ref.passive_dissipated_energy_pJ[0]), rel=1e-12
    )
    assert float(f_buf.reservoir_work_pJ[0]) == pytest.approx(
        float(f_ref.reservoir_work_pJ[0]), rel=1e-12
    )
    assert float(obs_buf.membrane_voltage_V[-1, 0]) == pytest.approx(
        float(obs_ref.membrane_voltage_V[-1, 0]), rel=1e-12
    )
    # Machine-precision ledger closure and dt vs dt/2 convergence.
    model = get_model(spec_buf.model)
    bal_buf = model.balances(type(f_buf)(*map(np.asarray, f_buf)), fin_buf.layout)
    bal_half = model.balances(type(f_half)(*map(np.asarray, f_half)), fin_half.layout)
    assert abs(float(bal_buf["energy"])) < 1e-12
    assert abs(float(bal_buf["reservoir_work"][0])) <= 1e-14 * abs(float(f_buf.reservoir_work_pJ[0]))
    assert abs(float(bal_half["energy"])) <= abs(float(bal_buf["energy"])) + 1e-15
    assert np.allclose(
        np.asarray(f_half.rotor_angle_rad),
        np.asarray(f_buf.rotor_angle_rad),
        rtol=1e-5,
    )
    # Bitwise checkpoint restart at midpoint t = 2 ms (reusing same window program).
    mid = next(w.final for w in dev_buf if abs(float(w.final.time) - 0.002) < 1e-12)
    _, _, restarted = _window_run(spec_buf, width=2, row_checks="device", checkpoint=mid)
    for a, b in zip(f_buf, restarted.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    # FR-83 + FR-81 composition: scheduled buffered held-bath pH switch (7.0 -> 6.5 at t = 2 ms)
    # driving active cells.cycle.ion_rotary_step@1 + cells.cycle.ion_rotary_serial@1 rotors +
    # cells.heat.trapezoid_nonnegative@1 + buffered cell + passive closed
    # cells.operator.local_species_reactions@1: closes every ledger and maintains bitwise
    # host/device parity and checkpoint restart across the switch boundary.
    from validation.tissue import bath_schedule_fixtures as bfx

    raw_rot_sched = build(True)
    bath_id = raw_rot_sched["model"]["extracellular"][0]["id"]
    h70, h65 = _total_h_v1(7.0), _total_h_v1(6.5)
    spec_rot_sched = parse_spec(
        bfx.with_bath_schedule(
            raw_rot_sched,
            [bath_id],
            {"HM": {"H": 1, "M": 1}},
            [(0.002, [bath_id], {"HM": h65 - h70})],
        )
    )
    dev_rs, _, fin_rs = _window_run(spec_rot_sched, width=2, row_checks="device")
    _, _, fin_rs_host = _window_run(spec_rot_sched, width=2, row_checks="host")
    for a, b in zip(fin_rs.state, fin_rs_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    model_rs = get_model(spec_rot_sched.model)
    bal_rs = model_rs.balances(type(fin_rs.state)(*map(np.asarray, fin_rs.state)), fin_rs.layout)
    assert abs(float(bal_rs["energy"])) < 1e-12
    assert abs(float(bal_rs["reservoir_work"][0])) <= 1e-14 * abs(float(fin_rs.state.reservoir_work_pJ[0]))
    assert abs(float(bal_rs["bath_dose_free_energy"][0])) < 1e-12 * abs(
        float(fin_rs.state.bath_dose_free_energy_pJ[0])
    )
    assert np.max(np.abs(np.asarray(bal_rs["rotor_energy"]))) < 1e-12
    # Rotors respond to the pH 7.0 -> 6.5 switch (angle diverges from the static pH 7.0 run).
    assert not np.allclose(
        np.asarray(fin_rs.state.rotor_angle_rad), np.asarray(f_buf.rotor_angle_rad), rtol=1e-2
    )
    mid_rs = next(w.final for w in dev_rs if abs(float(w.final.time) - 0.002) < 1e-12)
    _, _, rs_restarted = _window_run(spec_rot_sched, width=2, row_checks="device", checkpoint=mid_rs)
    for a, b in zip(fin_rs.state, rs_restarted.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
