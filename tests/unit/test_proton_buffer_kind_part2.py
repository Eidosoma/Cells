"""Part 2 of B4 / rapid-buffer Tier-3 suite (sharded from test_proton_buffer_kind.py):
FR-80 buffered held-bath reference, general rapid binding, and fail-closed boundary tests.
"""

import copy
import math

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.kinds import proton_buffer
from cells.registry import kind_registry
from tests import kind_fixtures
from tests.unit.test_proton_buffer_kind import (
    _held_bath_leak_world,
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
