"""Part 2 of B4 / rapid-buffer Tier-3 suite (sharded from test_proton_buffer_kind.py, D515):
FR-80 buffered held-bath tests and FR-84 Phase 2b buffered 3D continuum field exchange.
Kept in its own Tier-3 file so both halves are balanced (~50/50 runtime) and stay comfortably
under the 1,800 s weekly Tier-3 per-file cap.
"""

import copy
import math

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.kinds import proton_buffer
from cells.registry import kind_registry
from cells.registry.models import get_model
from tests import kind_fixtures
from tests.unit.test_proton_buffer_kind import (
    C0_MM,
    LN10,
    _held_bath_leak_world,
    _total_h_v1,
    _window_run,
    h_mM,
    host,
)
from validation.tissue import pump_water_fixtures as water_fixtures


def test_buffered_held_bath_matches_unbuffered_reference_and_plants_total_pricing():
    """FR-80 analytical reference (v1): a buffered held bath at 0.0001 mM free H+ (0.5001 mM total
    H, 1.0 mM buffer at pK_a 7.0) beside an unbuffered cell and passive proton leak matches an
    unbuffered held bath at 0.0001 mM H+ to < 1e-12 across PMF, proton flux, leak heat, and
    reservoir work; ledgers close to machine precision; large nominal bath volume (1e9 pL) gives
    exact 0.0 held-bath stored_pJ on host and device; and pricing reservoir work at stored total
    (0.5001 mM) shifts bath potential by ~227 mV and fails energy closure by orders of magnitude.
    D224 landing note: 2 compiled @3 window programs (~15 s cold)."""
    import jax.numpy as jnp

    from cells.laws.electrochemistry import F, R

    spec_buf = parse_spec(_held_bath_leak_world(bath_buffered=True, cell_buffered=False))
    spec_ref = parse_spec(_held_bath_leak_world(bath_buffered=False, cell_buffered=False))
    impl_buf, s0_buf, p_buf, c0_buf = host(spec_buf)
    impl_ref, s0_ref, p_ref, c0_ref = host(spec_ref)
    assert impl_buf.structure.buffered_held_baths is True
    assert impl_ref.structure.buffered_held_baths is False
    assert hasattr(p_buf, "reservoir_free_mask") and not hasattr(p_ref, "reservoir_free_mask")
    h_row = list(spec_buf.model.species_ids).index("H")
    assert bool(p_buf.reservoir_free_mask[h_row, 0])
    assert float(p_buf.reservoir_free_concentration_mM[h_row, 0]) == pytest.approx(1e-4, rel=1e-14)
    # Instantaneous readouts match unbuffered reference to < 1e-12 and close power balance.
    v_buf = impl_buf.readouts(s0_buf, c0_buf, p_buf, xp=np)
    v_ref = impl_ref.readouts(s0_ref, c0_ref, p_ref, xp=np)
    assert v_buf.valid and v_ref.valid
    vm_buf = float(v_buf.field.rates.membrane_voltage_V[0])
    vm_ref = float(v_ref.field.rates.membrane_voltage_V[0])
    assert vm_buf == pytest.approx(vm_ref, rel=1e-13, abs=1e-15)
    pmf_buf = vm_buf + (R * 310.0 / F) * math.log(
        float((p_buf.amount_reference[h_row, 0] / p_buf.volume[0]) / 1e-4)
    )
    pmf_ref = vm_ref + (R * 310.0 / F) * math.log(
        float((p_ref.amount_reference[h_row, 0] / p_ref.volume[0]) / 1e-4)
    )
    assert pmf_buf == pytest.approx(pmf_ref, rel=1e-13, abs=1e-15)
    flux_buf = float(v_buf.field.rates.membrane_flux_fmol_s[h_row, 0])
    flux_ref = float(v_ref.field.rates.membrane_flux_fmol_s[h_row, 0])
    assert abs(flux_buf) > 0.0
    assert flux_buf == pytest.approx(flux_ref, rel=1e-12)
    assert abs(float(v_buf.field.energy_balance_pJ_s)) <= 1e-14 * abs(
        float(v_buf.field.reservoir_power_pJ_s)
    )
    # Compiled runs on host and device share one window program and match unbuffered reference.
    _, obs_buf, fin_buf = _window_run(spec_buf, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_buf, width=2, row_checks="host")
    _, obs_ref, fin_ref = _window_run(spec_ref, width=2, row_checks="device")
    f_buf, f_ref, f_host = fin_buf.state, fin_ref.state, fin_host.state
    for a, b in zip(f_buf, f_host, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert float(f_buf.passive_dissipated_energy_pJ[0]) == pytest.approx(
        float(f_ref.passive_dissipated_energy_pJ[0]), rel=1e-12
    )
    assert float(f_buf.reservoir_work_pJ[0]) == pytest.approx(
        float(f_ref.reservoir_work_pJ[0]), rel=1e-12
    )
    assert float(f_buf.reservoir_supplied[h_row, 0]) == pytest.approx(
        float(f_ref.reservoir_supplied[h_row, 0]), rel=1e-12
    )
    assert float(obs_buf.membrane_voltage_V[-1, 0]) == pytest.approx(
        float(obs_ref.membrane_voltage_V[-1, 0]), rel=1e-12
    )
    bal_buf = impl_buf.balances(type(f_buf)(*map(np.asarray, f_buf)), p_buf)
    assert abs(float(bal_buf["energy"])) <= 1e-14
    assert abs(float(bal_buf["reservoir_work"][0])) <= 1e-15 * abs(float(f_buf.reservoir_work_pJ[0]))
    # Planted failure: pricing reservoir supply at stored total (0.5001 mM) shifts bath chemical
    # potential by RT/F * ln(5001) ~ 227.3 mV and breaks energy closure by orders of magnitude.
    shift_mV = 1e3 * (R * 310.0 / F) * math.log(0.5001 / 0.0001)
    assert shift_mV == pytest.approx(227.3, abs=0.5)
    p_planted = p_buf._replace(
        reservoir_free_mask=np.zeros_like(p_buf.reservoir_free_mask, dtype=bool)
    )
    planted_bal = impl_buf.balances(type(f_buf)(*map(np.asarray, f_buf)), p_planted)
    expected_work_err = (
        1e-3 * R * 310.0 * math.log(0.5001 / 0.0001) * float(f_buf.reservoir_supplied[h_row, 0])
    )
    assert abs(float(planted_bal["reservoir_work"][0])) == pytest.approx(
        abs(expected_work_err), rel=1e-11
    )
    assert abs(float(planted_bal["reservoir_work"][0])) > 1e6 * max(
        abs(float(bal_buf["reservoir_work"][0])), 1e-20
    )
    # Large nominal bath volume (1e9 pL): held-bath stored_pJ is identically 0.0 on host & device.
    spec_big = parse_spec(_held_bath_leak_world(bath_buffered=True, bath_volume_pL=1e9))
    _, s_big, p_big, _ = host(spec_big)
    stored_np = np.asarray(proton_buffer.ledger_terms(s_big, p_big, xp=np)["stored_pJ"])
    stored_jnp = np.asarray(proton_buffer.ledger_terms(s_big, p_big, xp=jnp)["stored_pJ"])
    assert float(stored_np[1]) == 0.0 and float(stored_jnp[1]) == 0.0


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


def test_buffered_held_bath_under_general_rapid_binding_monoprotic_and_multi_ligand():
    """FR-80 under cells.binding.rapid_binding@1:
    (1) monoprotic buffered held bath with cells.route.proton_constant_field_leak@2 matches the
        unbuffered held-bath reference to < 1e-12 and closes host + device ledgers;
    (2) multi-ligand / multi-binder buffered held bath (H and Mg on binder nuc4) prices held
        ligands at free x and held binder at free base form c_base, closing ledgers to machine
        precision on host and device for both ligand and binder transport, with exact 0.0
        held-bath stored_pJ at large bath volume.
    D224 landing note: 3 compiled @3 window programs (~45 s cold)."""
    import jax.numpy as jnp

    from cells.registry import laws
    from tests.unit.test_rapid_binding_world import reading_carrier, reads_law, reference_cell

    # (1) Monoprotic cells.binding.rapid_binding@1 + cells.route.proton_constant_field_leak@2 on host & device.
    spec_g = parse_spec(_held_bath_leak_world(bath_buffered=True, general=True))
    spec_ref = parse_spec(_held_bath_leak_world(bath_buffered=False, general=True))
    _, _, fin_g = _window_run(spec_g, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_g, width=2, row_checks="host")
    _, _, fin_ref = _window_run(spec_ref, width=2, row_checks="device")
    for a, b in zip(fin_g.state, fin_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert float(fin_g.state.passive_dissipated_energy_pJ[0]) == pytest.approx(
        float(fin_ref.state.passive_dissipated_energy_pJ[0]), rel=1e-12
    )
    assert float(fin_g.state.reservoir_work_pJ[0]) == pytest.approx(
        float(fin_ref.state.reservoir_work_pJ[0]), rel=1e-12
    )
    # (2) Multi-ligand (H, Mg) on binder nuc4 in the held bath (S3 speciation).
    raw, _ = reference_cell("S3", 0)
    m = raw["model"]
    cell, bath = m["cells"][0]["id"], m["extracellular"][0]["id"]
    val = {s["id"]: s["valence"] for s in m["species"]}
    old_v_bath = m["extracellular"][0]["volume_pL"]
    v_bath = 1e9
    m["extracellular"][0]["volume_pL"] = v_bath
    scale_bath = v_bath / old_v_bath
    for s in list(m["extracellular"][0]["initial_amount_fmol"]):
        m["extracellular"][0]["initial_amount_fmol"][s] *= scale_bath
    cell_init = m["cells"][0]["initial_amount_fmol"]
    v_cell = m["cells"][0]["volume_pL"]
    for s in ("H", "Mg", "nuc4"):
        m["extracellular"][0]["initial_amount_fmol"][s] = cell_init[s] * (v_bath / v_cell)
    m["extracellular"][0]["fixed_charge_equivalent_fmol"] = -sum(
        val[s] * a for s, a in m["extracellular"][0]["initial_amount_fmol"].items()
    )
    m["extracellular"][0]["initial_charge_C"] = 0.0
    m[proton_buffer.MODEL_KEY][0]["binders"] = {cell: ["nuc4"], bath: ["nuc4"]}
    registry = laws.active().extended(reads_law())
    kinds = kind_fixtures.registry(reading_carrier(), proton_buffer.PROTON_BUFFER)
    with kind_registry.scope(kinds), laws.scope(registry):
        for carried_species, rate in (("H", 1e-10), ("nuc4", 1e-6)):
            world = copy.deepcopy(raw)
            spec = parse_spec(
                kind_fixtures.declare_carrier(world, species=carried_species, rate=rate)
            )
            impl, s0, p, _ = host(spec)
            ids = list(spec.model.species_ids)
            for s in ("H", "Mg", "nuc4"):
                assert bool(p.reservoir_free_mask[ids.index(s), 0])
            # Free base form of nuc4 is strictly below its stored total concentration.
            b_idx = ids.index("nuc4")
            b_tot = float(p.extracellular_amount_reference[b_idx, 0] / p.extracellular_volume[0])
            assert 0.0 < float(p.reservoir_free_concentration_mM[b_idx, 0]) < b_tot
            # Exact 0.0 held-bath stored_pJ at V_bath = 1e9 pL on host and device.
            assert float(np.asarray(proton_buffer.ledger_terms(s0, p, xp=np)["stored_pJ"])[1]) == 0.0
            assert float(np.asarray(proton_buffer.ledger_terms(s0, p, xp=jnp)["stored_pJ"])[1]) == 0.0
            _, _, fin = _window_run(spec, width=2, row_checks="device")
            final = fin.state
            bal = impl.balances(type(final)(*map(np.asarray, final)), p)
            assert abs(float(bal["energy"])) < 1e-13
            assert abs(float(bal["reservoir_work"][0])) <= 1e-14 * abs(
                float(final.reservoir_work_pJ[0])
            )


def test_buffered_held_bath_fail_closed_boundaries():
    """FR-80 / FR-83 fail-closed checks:
    - unsupported cells.operator.scheduled_bath_composition@1 targets on a buffered held bath
      (unmeasured NaM step, oversized 2-pH-unit step, GPU backend) are refused fail-closed;
    - cells.operator.scheduled_bath_composition@1 targeting a separate unbuffered held bath in a
      two-bath world where the other bath is buffered is admitted and closes every ledger;
    - structure=None on @3 initial_values / check_definition refuses a buffered held bath;
    - execution.projective refuses a buffered held bath;
    - an unknown custom stage-read kind targeting a held bath fails closed.
    D224 landing note: 1 compiled two-bath composite window program (~20 s cold)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.models import surface_pump_v3
    from validation.tissue import bath_schedule_fixtures as bfx

    base = _held_bath_leak_world(bath_buffered=True, cell_buffered=False, dt=1e-3, end_time=0.004)
    bath_id = base["model"]["extracellular"][0]["id"]
    # (1) Unsupported cells.operator.scheduled_bath_composition@1 steps on a buffered held bath fail closed:
    # unmeasured NaM step, oversized pH 7.0 -> 5.0 jump (ratio 100x > 10x), and non-CPU backend.
    h70 = h_mM(7.0) + 1.0 * h_mM(7.0) / (h_mM(7.0) + h_mM(7.0))
    h50 = h_mM(5.0) + 1.0 * h_mM(5.0) / (h_mM(5.0) + h_mM(7.0))
    for units, offset, pattern in (
        ({"NaM": {"Na": 1, "M": 1}}, {"NaM": 1.0}, "measured region"),
        ({"HM": {"H": 1, "M": 1}}, {"HM": h50 - h70}, "buffered_proton"),
    ):
        scheduled = bfx.with_bath_schedule(
            cs.frozen_definition(copy.deepcopy(base)),
            [bath_id],
            units,
            [(0.002, [bath_id], offset)],
        )
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(scheduled)
    gpu_base = copy.deepcopy(base)
    gpu_base["execution"]["backend"] = "gpu"
    with pytest.raises(ConfigError, match="requires the cpu backend"):
        parse_spec(
            bfx.with_bath_schedule(
                cs.frozen_definition(gpu_base),
                [bath_id],
                {"HM": {"H": 1, "M": 1}},
                [(0.002, [bath_id], {"HM": 1e-4})],
            )
        )
    # (2) Two held baths: bath_0 buffered, bath_1 unbuffered and scheduled -> admitted & closes!
    two_bath = copy.deepcopy(base)
    m = two_bath["model"]
    bath_1 = copy.deepcopy(m["extracellular"][0])
    bath_1["id"] = "bath_1"
    v1 = bath_1["volume_pL"]
    bath_1["initial_amount_fmol"] |= dict(H=h_mM(7.0) * v1, B=1e-9 * v1)
    # Neutralize bath_1 cleanly (match charge of initial amounts).
    val = {s["id"]: s["valence"] for s in m["species"]}
    bath_1["fixed_charge_equivalent_fmol"] = -sum(
        val[s] * a for s, a in bath_1["initial_amount_fmol"].items()
    )
    bath_1["initial_charge_C"] = 0.0
    m["extracellular"].append(bath_1)
    mem_1 = copy.deepcopy(m["membranes"][0])
    mem_1["id"] = "membrane_1"
    mem_1["outside"] = "bath_1"
    mem_1["permeability_m_per_s"] |= dict(Na=1e-9, K=1e-9)
    m["membranes"].append(mem_1)
    two_bath["experiment"]["membrane_controls"].append(
        dict(membrane_id="membrane_1", schedule=[dict(time=0.0, availability=1.0)])
    )
    two_bath["execution"]["extracellular_capacity"] = 2
    two_bath["execution"]["membrane_capacity"] = 2
    two_bath_sched = bfx.with_bath_schedule(
        cs.frozen_definition(two_bath),
        ["bath_1"],
        {"NaM": {"Na": 1, "M": 1}, "KM": {"K": 1, "M": 1}},
        [(0.002, ["bath_1"], {"NaM": -10.0, "KM": 10.0})],
    )
    spec_two = parse_spec(two_bath_sched)
    _, _, fin_dev = _window_run(spec_two, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_two, width=2, row_checks="host")
    f_two = fin_dev.state
    for a, b in zip(f_two, fin_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    h_row = list(spec_two.model.species_ids).index("H")
    assert bool(fin_dev.layout.reservoir_free_mask[h_row, 0])
    assert not bool(np.any(fin_dev.layout.reservoir_free_mask[:, 1]))
    assert float(f_two.bath_dose_fmol[list(spec_two.model.species_ids).index("K"), 1]) > 0.0
    # (3) structure=None refuses buffered held baths on initial_values and check_definition.
    spec_plain = parse_spec(base)
    with pytest.raises(ConfigError, match="buffered held baths run in @3 through its structure"):
        surface_pump_v3.initial_values(spec_plain, structure=None)
    with pytest.raises(ConfigError, match="buffered held baths run in @3 through its structure"):
        surface_pump_v3.check_definition(spec_plain, structure=None)
    # (4) execution.projective refuses buffered held baths.
    proj = copy.deepcopy(base)
    proj["execution"]["projective"] = dict(
        method="cells.execution.projective_forward_euler@1",
        windows=[dict(start_time=0.0, end_time=0.004)],
        burst_steps=4,
        slope_steps=2,
        jump=dict(rule="fixed", steps=2, min_steps=1),
        tolerance=dict(concentration_mM=1e-2, membrane_voltage_V=1e-3, gate=1e-2),
        safety=dict(
            max_membrane_voltage_rate_V_per_s=1.0,
            max_gate_distance=0.1,
            max_correction=1.0,
            energy_defect_rtol=1e-3,
            energy_defect_atol_pJ=1e-9,
            rejection_shrink=0.5,
            cooldown_bursts=1,
        ),
        row_checks="host",
    )
    with pytest.raises(ConfigError, match="execution.projective refuses buffered held baths"):
        parse_spec(proj)
    # (5) Unknown custom stage-read kind holding a held bath fails closed.
    from dataclasses import replace as dc_replace

    custom = dc_replace(
        kind_fixtures.EXCHANGE,
        stage_rows=lambda decl: (("Na", bath_id),),
        check_definition=None,
    )
    custom_raw = copy.deepcopy(water_fixtures.heredity_cell("D", dt=1e-3, end_time=0.004))
    custom_raw["model"]["test_exchange"] = dict(
        species="Na",
        cell=custom_raw["model"]["cells"][0]["id"],
        node=bath_id,
        rate_fmol_s=0.0,
    )
    reg = kind_registry.KindRegistry()
    reg.register(custom)
    with kind_registry.scope(reg):
        with pytest.raises(ConfigError, match="qualified for buffered held-bath"):
            parse_spec(custom_raw)


def test_continuum_field_exchange_phase2b_buffered_equivalence_deep_depletion_general_and_hybrid():
    """FR-84 Phase 2b compiled end-to-end buffered continuum suite (Tier 3, ~150 s cold on 1 core):
    (1) buffered exterior continuum (h = 1e-4 mM, 1 mM buffer, pKa = 7.0) with
        cells.route.proton_constant_field_leak@1 + cells.cycle.ion_rotary_serial@1 +
        cells.heat.trapezoid_nonnegative@1, exact free-H readout, two-plate capacitance, and
        < 1e-12 pJ closure;
    (2) deep depletion through the buffer equivalence point (h/h_0 < 1e-5) with exact
        field_grid_energy < 1e-12 pJ;
    (3) general multi-ligand cells.binding.rapid_binding@1 (H + Mg + immobile ATP) with
        cells.route.proton_constant_field_leak@2, row_checks='device' bitwise parity, and
        < 1e-12 pJ closure;
    (4) hybrid world combining a facilitated (D_H = 16 D_B) buffered continuum port with passive
        cytosolic cells.operator.local_species_reactions@1 and cells.cycle.ion_rotary_serial@1."""
    from cells.definitions import pump_composite_spec as cs
    from cells.execution.runner import run as run_sim
    from cells.kinds import passive_routes, transporter
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from tests.unit.test_species_exchange import _fr84_phase2b_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    def _max_err(res, spec):
        m = get_model(spec.model)
        _, p = m.initial_values(spec)
        e_max, ge_max = 0.0, 0.0
        for k in range(len(res.times)):
            row = m.STATE_TYPE(*(np.asarray(v)[k] for v in res.history))
            bal = m.balances(row, p)
            e_max = max(e_max, abs(float(bal["energy"])))
            ge_max = max(ge_max, abs(float(bal["field_grid_energy"])))
        return e_max, ge_max, m, p

    # (1) Buffered exterior equivalence + single-cell gauge_reference two-plate capacitance
    raw_eq = _fr84_phase2b_raw(buffered_outside=True, with_rotor=True, k_exch=1, dt=1e-4, n_steps=4)
    raw_eq["execution"]["jit"] = True
    spec_eq = parse_spec(raw_eq)
    res_eq = run_sim(spec_eq)
    e_eq, ge_eq, _, p_eq = _max_err(res_eq, spec_eq)
    assert abs(float(res_eq.history.field_sampled_concentration_mM[0, 0, 0]) - 1e-4) <= 1e-15
    assert e_eq < 1e-12 and ge_eq < 1e-12
    z_eq = np.asarray(p_eq.valence)
    qc = np.asarray(p_eq.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_eq * np.asarray(res_eq.history.amount_increment[-1]), axis=0
    )
    qo = np.asarray(p_eq.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_eq * np.asarray(res_eq.history.extracellular_amount_increment[-1]), axis=0
    )
    assert float(np.max(np.abs(qc + qo))) <= 1e-26
    assert float(np.max(np.abs(qo + np.asarray(p_eq.membrane_capacitance) * np.asarray(res_eq.observations.membrane_voltage_V[-1])))) <= 1e-25

    # (2) Deep depletion h/h_0 < 1e-5 through buffer equivalence point
    raw_dep = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        grid_shape=(2, 1, 1),
        spacing_m=(1e-6, 1e-6, 1e-6),
        h_free_ext_mM=1e-4,
        b_ext_mM=0.002,
        pk_b=7.0,
        k_on_ext=1e12,
        h_free_cell_mM=1e-10,
        b_cell_mM=5.0,
        v_m0=-0.060,
        leak_perm=2e-4,
        with_rotor=True,
        d_h=0.0,
        d_b=0.0,
        k_exch=1,
        dt=2.5e-4,
        n_steps=200,
        max_lj_V=1e-2,
    )
    raw_dep["execution"]["jit"] = True
    raw_dep["model"]["membranes"][0]["area_m2"] = 1e-11
    raw_dep["model"]["membranes"][0]["capacitance_F"] = 5e-11
    q_dep_c = 5e-11 * (-0.060)
    raw_dep["model"]["cells"][0]["initial_charge_C"] = q_dep_c
    raw_dep["model"]["extracellular"][0]["initial_charge_C"] = -q_dep_c
    val_dep = {s["id"]: s["valence"] for s in raw_dep["model"]["species"]}
    raw_dep["model"]["cells"][0]["fixed_charge_equivalent_fmol"] = q_dep_c / CHARGE_PER_FMOL - sum(
        val_dep[s] * a for s, a in raw_dep["model"]["cells"][0]["initial_amount_fmol"].items()
    )
    raw_dep["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"] = -q_dep_c / CHARGE_PER_FMOL - sum(
        val_dep[s] * a for s, a in raw_dep["model"]["extracellular"][0]["initial_amount_fmol"].items()
    )
    raw_dep["model"][transporter.MODEL_KEY]["populations"][0]["capacity_fmol_s"] = 1e-9
    raw_dep["model"][transporter.MODEL_KEY]["populations"][0]["parameters"]["steps_per_turn"] = 3
    raw_dep["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["torque"][0]["torque_pN_nm"] = 0.0
    spec_dep = parse_spec(raw_dep)
    res_dep = run_sim(spec_dep)
    _, ge_dep, _, _ = _max_err(res_dep, spec_dep)
    h_post = np.asarray(res_dep.history.field_post_exchange_concentration_mM)[:, 0, 0]
    assert float(h_post[-1] / h_post[0]) < 1e-5
    assert ge_dep < 1e-12

    # (3) General multi-ligand cells.binding.rapid_binding@1 (H + Mg + immobile ATP) with device checks
    ln10 = math.log(10.0)
    cap_F, v_m0 = 1e-12, -0.050
    q_c = cap_F * v_m0 / CHARGE_PER_FMOL
    val_g = dict(Na=1, Cl=-1, H=1, Mg=2, ATP=-4)
    cc_g = dict(Na=10.0, Cl=20.0, H=0.5, Mg=1.0, ATP=2.0)
    oc_g = dict(Na=145.0, Cl=150.0, H=0.8, Mg=1.2, ATP=2.0)
    base_g = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                dict(id="H", valence=1, standard_mu_RT=0.0),
                dict(id="Mg", valence=2, standard_mu_RT=0.0),
                dict(
                    id="ATP",
                    valence=-4,
                    standard_mu_RT=0.0,
                    forms=[
                        dict(id="HATP", counts={"H": 1}, valence=-3, standard_mu_RT=-6.5 * ln10),
                        dict(id="MgATP", counts={"Mg": 1}, valence=-2, standard_mu_RT=-4.0 * ln10),
                    ],
                ),
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": dict(cc_g),
                    "fixed_charge_equivalent_fmol": q_c - sum(val_g[s] * cc_g[s] for s in val_g),
                    "initial_charge_C": cap_F * v_m0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": dict(oc_g),
                    "fixed_charge_equivalent_fmol": -q_c - sum(val_g[s] * oc_g[s] for s in val_g),
                    "initial_charge_C": -cap_F * v_m0,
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
                    "capacitance_F": cap_F,
                    "permeability_m_per_s": dict.fromkeys(val_g, 0.0),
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
                    "id": "h_leak_v2",
                    "patch": "mem_0",
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-6,
                }
            ],
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": proton_buffer.GENERAL_READ_ID,
                    "ligand_rows": ["H", "Mg"],
                    "binders": {"cell_0": ["ATP"], "port_0": ["ATP"]},
                    "k_on_per_mM_s": {"ATP": {"H": 1e9, "Mg": 1e8}},
                    "proton_row": "H",
                }
            ],
        },
        "experiment": {
            "end_time": 0.004,
            "observation_times": [0.0, 0.001, 0.002, 0.003, 0.004],
            "membrane_controls": [{"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 1.0}]}],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 1e-3,
            "max_steps": 8,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(val_g, 1e-10),
        },
    }
    raw_g = cs.frozen_definition(base_g)
    raw_g["model"]["operators"] = [
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [4, 1, 1],
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [1e-5, 1e-5, 1e-5],
                "boundaries": {k: {"kind": "neumann"} for k in cfe.FACE_KEYS},
            },
            "electrolyte": {
                "counter_ion": "Cl",
                "background_ionic_strength_mM": 150.0,
                "max_liquid_junction_V": 1e-3,
            },
            "species": [
                {"id": "H", "diffusivity_m2_per_s": 1e-9, "initial": {"form": "uniform", "concentration_mM": oc_g["H"]}, "catalogue": None, "evidence": None},
                {"id": "Mg", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": oc_g["Mg"]}, "catalogue": None, "evidence": None},
                {"id": "ATP", "diffusivity_m2_per_s": 0.0, "initial": {"form": "uniform", "concentration_mM": oc_g["ATP"]}, "catalogue": None, "evidence": None},
            ],
            "ports": [
                {"id": "p_0", "outside_node": "port_0", "footprint": {"law": "nearest"}, "exchange_interval_steps": 2, "initial_position_m": [5e-6, 5e-6, 5e-6]}
            ],
        }
    ]
    raw_g["experiment"][cfe.TRAJECTORIES_KEY] = {}
    spec_g = parse_spec(raw_g)
    assert_same_windows(windows(spec_g, 2, "host"), windows(spec_g, 2, "device"))
    e_g, ge_g, _, _ = _max_err(run_sim(spec_g), spec_g)
    assert e_g < 1e-12 and ge_g < 1e-12

    # (4) Hybrid world: facilitated buffered continuum + cytosolic passive reactions + rotor
    raw_hyb = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        d_h=1.6e-9,
        d_b=1e-10,
        with_rotor=True,
        k_exch=2,
        dt=1e-3,
        n_steps=4,
    )
    raw_hyb["execution"]["jit"] = True
    for sid, mu in (("S", 0.0), ("P_prod", -0.5)):
        raw_hyb["model"]["species"].append(dict(id=sid, valence=0, standard_mu_RT=mu))
        for n in (*raw_hyb["model"]["cells"], *raw_hyb["model"]["extracellular"]):
            n["initial_amount_fmol"][sid] = (2.0 if sid == "S" and n["id"] == "port_0" else 0.5) * n["volume_pL"]
        for m in raw_hyb["model"]["membranes"]:
            m["permeability_m_per_s"][sid] = 0.0
        raw_hyb["execution"]["material_balance_atol_fmol"][sid] = 1e-10
    raw_hyb["model"][passive_routes.MODEL_KEY].append(
        {"id": "s_perm", "patch": "mem_0", "law": "cells.route.passive_neutral_permeation@1", "species": "S", "permeability_m_per_s": 5e-7}
    )
    op_hyb = raw_hyb["model"]["operators"][0]
    op_hyb["species"].append(
        {"id": "S", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": 2.0}, "catalogue": None, "evidence": None}
    )
    traj_hyb = raw_hyb["experiment"].pop(cfe.TRAJECTORIES_KEY)
    raw_hyb["model"]["operators"] = []
    raw_hyb = rfx.with_reactions(
        raw_hyb,
        [
            dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        ],
        [dict(id="iso", sites={"cells": ["cell_0"]}, reactants={"S": 1}, products={"P_prod": 1}, law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[])],
        [("iso", None, [(0.0, 1.0)])],
        c0=1000.0,
    )
    raw_hyb["model"]["operators"].append(op_hyb)
    raw_hyb["experiment"][cfe.TRAJECTORIES_KEY] = traj_hyb
    spec_hyb = parse_spec(raw_hyb)
    e_h, ge_h, _, _ = _max_err(run_sim(spec_hyb), spec_hyb)
    assert e_h < 1e-12 and ge_h < 1e-12
