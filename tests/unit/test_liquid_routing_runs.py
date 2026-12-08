"""cells.operator.liquid_routing@1 compiled, by the runner and under its host checks on every row
(FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md §8.4). Invented worlds only (the protocol's first-run
rule): tests/unit/test_liquid_routing.py's builders.

- **A flow** (a chain of 3 and 1.5 pL wells at 0.6 pL/s into a collector): its rows against the
  chain's closed form within the derived bound, the collector's volume Q t, and every node's and the
  collector's heat never falling. The only compiled path through the router's split part.
- **The takeover** (Q1) was a wash of two nodes at one instant and the same as the router's
  portions, compiled, bit for bit. With the wash retired (D437) it has no wash side: the
  retirement's harness ran it bit for bit at its commits A and A2 (validation/liquid_routing/
  retirement.py), and the router's wash-form runs are tests/unit/test_liquid_routing_wash_runs.py.

One compile, about 25 s on one core. Its reason (D224): no other file runs the router's split part
through the runner (its twins, tests/unit/test_liquid_routing_twins.py, run no flow).
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit import test_liquid_routing as t

S = t.S


series, bits = t.series, t.bits


def test_a_flow_runs_compiled_against_the_chains_closed_form():
    q, x = 0.6, 2e-3
    raw = t.routed(
        t.base(), flows={("I", "A"): q, ("A", "B"): q, ("B", "K"): q}, inlet_mM={("I", S): x}
    )
    raw["experiment"]["observation_times"] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    spec = parse_spec(raw)
    result = run(spec)  # Every row's host checks run; a failure raises.
    times = np.asarray(result.times)
    a, b = series(result, spec, "A"), series(result, spec, "B")
    start = (float(a[0]), float(b[0]))
    row = list(spec.model.species_ids).index(S)
    for k, time in enumerate(times):
        steps = round(time / spec.execution.dt)
        want = t.two_rate(float(time), (3.0, 1.5), q, start, x) if time else np.array([*start, 0.0])
        got = np.array([a[k], b[k], np.asarray(result.history.routing_collector_fmol)[k, row, 0]])
        total = sum(start) + q * x * time
        assert np.max(np.abs(got - want)) <= t.bound(max(steps, 1), 2, total) + 8 * t.EPS * total
    volume = np.asarray(result.history.routing_collector_volume_pL)[:, 0]
    assert np.max(np.abs(volume - q * times)) <= 64 * t.EPS * q * times[-1]
    heats = np.concatenate(
        [
            np.asarray(result.history.routing_mixing_heat_pJ),
            np.asarray(result.history.routing_collector_mixing_heat_pJ),
        ],
        axis=1,
    )
    assert np.all(np.diff(heats, axis=0) >= 0) and heats[-1].max() > 0


def test_liquid_routing_composes_with_active_rotor_and_conserves_mass_and_energy():
    """FR-81 World 2: cells.operator.liquid_routing@1 (advective flow + partial wash + neutral
    diffusive face under cells.heat.exact_free_energy_heat@1) composes with an active K-driven
    cells.cycle.ion_rotary_serial@1 rotor with cells.heat.trapezoid_nonnegative@1, preserving exact
    mass/ion conservation, host and device energy closure, independent ODE reference agreement,
    dt/2 convergence, and bitwise restart."""
    import pytest

    from tests.unit import test_rotary_load_runs as rlr

    spec = parse_spec(rlr._world2_liquid_routing_and_rotor(dt=1e-3, end=0.012))
    whole, rows, res = rlr.device_run(spec)
    diag = rlr._host_checks_dt(spec, rows, 1e-3)
    assert diag["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag["max_rotor_turns_error_rad"] <= 1e-10
    assert diag["max_routing_material_error_fmol"] <= 1e-12
    assert diag["max_routing_volume_error_pL"] <= 1e-12
    assert diag["max_routing_ions_error_fmol"] <= 1e-12

    _, p = rlr.get_model(spec.model).initial_values(spec)
    ids = list(spec.model.species_ids)
    is_, ik = ids.index("S"), ids.index("K")
    outside_ids = [o.id for o in spec.model.extracellular]
    i0, i1 = outside_ids.index("ecs_0"), outside_ids.index("ecs_1")
    init_s = float(np.sum(p.amount_reference[is_]) + np.sum(p.extracellular_amount_reference[is_]))
    init_ions = np.sum(p.amount_reference, axis=1) + np.sum(p.extracellular_amount_reference, axis=1)
    for row in rows.values():
        cells = np.asarray(p.amount_reference) + np.asarray(row.amount_increment)
        out = np.asarray(p.extracellular_amount_reference) + np.asarray(
            row.extracellular_amount_increment
        )
        col_s = float(np.sum(row.routing_collector_fmol[is_]))
        sink_s = float(np.sum(row.routing_sink_fmol[is_]))
        sup_s = float(np.sum(row.routing_inlet_supplied_fmol[is_]))
        total_s = float(np.sum(cells[is_]) + np.sum(out[is_]) + col_s + sink_s)
        assert abs(total_s - (init_s + sup_s)) <= 1e-13
        for idx, z in enumerate(spec.model.valence):
            if z != 0:
                tot_z = float(np.sum(cells[idx]) + np.sum(out[idx]))
                assert abs(tot_z - float(init_ions[idx])) <= 1e-13
                assert float(np.sum(row.routing_collector_fmol[idx])) == 0.0

    spec_half = parse_spec(rlr._world2_liquid_routing_and_rotor(dt=5e-4, end=0.012))
    _, _, res_half = rlr.device_run(spec_half)
    ref = rlr._world2_reference(end=0.012)
    f1, f2 = res.final.state, res_half.final.state
    s0_1 = float(p.extracellular_amount_reference[is_, i0] + f1.extracellular_amount_increment[is_, i0])
    s0_2 = float(p.extracellular_amount_reference[is_, i0] + f2.extracellular_amount_increment[is_, i0])
    s1_1 = float(p.extracellular_amount_reference[is_, i1] + f1.extracellular_amount_increment[is_, i1])
    s1_2 = float(p.extracellular_amount_reference[is_, i1] + f2.extracellular_amount_increment[is_, i1])
    for label, got1, got2, want in (
        ("S0", s0_1, s0_2, ref["S0"]),
        ("S1", s1_1, s1_2, ref["S1"]),
        ("SC", float(f1.routing_collector_fmol[is_, 0]), float(f2.routing_collector_fmol[is_, 0]), ref["SC"]),
        ("Q_mix", float(f1.routing_mixing_heat_pJ[i0]), float(f2.routing_mixing_heat_pJ[i0]), ref["Q_mix"]),
        ("Q_face", float(f1.face_dissipated_energy_pJ[0]), float(f2.face_dissipated_energy_pJ[0]), ref["Q_face"]),
        ("theta", float(f1.rotor_angle_rad[0]), float(f2.rotor_angle_rad[0]), ref["theta"]),
        ("W_ext", float(f1.rotor_external_work_pJ[0]), float(f2.rotor_external_work_pJ[0]), ref["W_ext"]),
        ("Q_drag", float(f1.rotor_dissipated_energy_pJ[0]), float(f2.rotor_dissipated_energy_pJ[0]), ref["Q_drag"]),
        ("Q_cyc", float(f1.cycle_dissipated_energy_pJ[0]), float(f2.cycle_dissipated_energy_pJ[0]), ref["Q_cyc"]),
    ):
        assert want != 0.0, label
        err1, err2 = abs(got1 - want), abs(got2 - want)
        assert err1 <= 3e-3 * abs(want), (label, got1, want)
        assert err2 < err1, (label, err1, err2)
    assert float(f1.routing_collector_volume_pL[0]) == pytest.approx(ref["VC"], rel=1e-12)
    k_moved = float(f1.amount_increment[ik, 0])
    assert abs(k_moved) > 0.0 and abs(float(f1.rotor_angle_rad[0])) > 0.0

    at_4ms = next(w.final for w in whole if w.final.time == 0.004)
    _, _, restarted = rlr.device_run(spec, at_4ms)
    assert rlr.same_state(f1, restarted.final.state)
