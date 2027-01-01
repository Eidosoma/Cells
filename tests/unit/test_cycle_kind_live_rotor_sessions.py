"""Rotor stepping, scheduled rotor controls, and live motor/field session tests split from
test_cycle_kind.py."""

import copy
import dataclasses
import math
from decimal import Decimal
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.kinds import transporter
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.models import surface_pump_v3
from cells.registry.models import get_model
from tests.unit.test_cycle_kind import (
    CORE_T_K,
    EPS,
    JUDGED_TOL,
    ROTOR_OPTIONS,
    ROTOR_REFUSALS,
    SI_KB,
    SI_R,
    _leak,
    exchange_world,
    exchanger,
    held_drive,
    held_reference,
    put,
    rotary,
    rotor_steps,
    rotor_world,
    scoped,
    shaft,
    start,
    torque,
    trapezoid_booked,
)


def test_a_free_rotor_turns_exactly_under_its_schedules_and_a_lock_holds_it():
    """FR-61 (§14.4: a free rotor, with no population; the torque and lock schedules): two free
    rotors
    on a population axis of length zero, one torque switching at a breakpoint and one locked at
    another. On each step ω = τ/γ, so the angle, the drag heat N γ ω² and the work N τ ω are exact
    sums; a locked rotor's records hold bit for bit and it reads ω = 0; both ledgers close (the
    host's checks of every row). A drag per Hz is γ = value / 2π. Host only: about 1.5 s."""
    rotors = [
        shaft("r0", None, (1.5, "rad_per_s"), 2),
        shaft("r1", None, (0.5, "Hz"), 1),
    ]
    controls = [
        torque("r0", (0.0, 3.0), (0.002, -1.5)),
        dict(
            torque("r1", (0.0, 2.0)),
            lock=[{"time": 0.0, "locked": 0}, {"time": 0.003, "locked": 1}],
        ),
    ]
    raw = rotor_world([], rotors, controls, end=0.005)
    spec, impl, p, states, used, diagnostics = rotor_steps(raw, 5)
    dt = spec.execution.dt
    gamma = np.array([1.5, 0.5 / (2 * math.pi)])
    assert np.array_equal(p.rotor_gamma, gamma) and list(p.rotor_count) == [2, 1]
    tau = [np.array([3.0, 2.0])] * 2 + [np.array([-1.5, 2.0])] * 3
    held = [np.array([1.0, 1.0])] * 3 + [np.array([1.0, 0.0])] * 2  # r1 locked from 3 ms.
    omega = [t / gamma * h for t, h in zip(tau, held, strict=True)]
    final = states[-1]
    turned = sum(np.abs(w) * dt for w in omega)  # r0 reverses: its angle's rounding is of this.
    assert np.all(np.abs(final.rotor_angle_rad - sum(w * dt for w in omega)) <= 4 * EPS * turned)
    drag = sum(np.array([2, 1]) * gamma * w * w * dt * 1e-9 for w in omega)
    work = sum(np.array([2, 1]) * t * w * dt * 1e-9 for t, w in zip(tau, omega, strict=True))
    assert np.allclose(final.rotor_dissipated_energy_pJ, drag, rtol=1e-15, atol=0)
    assert np.allclose(final.rotor_external_work_pJ, work, rtol=1e-15, atol=0)
    for name in ("rotor_angle_rad", "rotor_dissipated_energy_pJ", "rotor_external_work_pJ"):
        assert np.asarray(getattr(states[3], name))[1] == np.asarray(getattr(final, name))[1], name
    with scoped():
        columns = transporter._population_readouts(final, None, used[-1], p, xp=np)
    assert list(columns[-2]) == [-1.5 / 1.5, 0.0] and list(columns[-1]) == [0.0, 0.0]
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-24
    assert diagnostics["max_rotor_turns_error_rad"] == 0.0  # A free rotor's: θ - 0.
    assert spec.model.kinds[0][1].rotors[1].drag_per == "Hz"  # Kept as declared, converted once.


def test_a_turned_rotor_at_a_held_drive_books_its_root_and_closes_both_ledgers():
    """FR-62 (§14.4: one-way records on a turning population; the availability schedule): at a
    held drive and a constant torque the root is constant, so over five steps the angle, the
    cycles, the one-way records, the heat -RT J X, the population's work RT J w, the drag heat and
    the external work are the 50-digit root's rates times the time, and both ledgers close. At
    the stall torque J+ = J- != 0: no cycles and no turn, while both records grow. A drive of 10^6
    (W at 8e-7 mM in the bath) under the same load: the backward record, 3.5e5 times smaller than
    the net, keeps its own scale. The step rule before D453 booked the net count's rounding on it
    and missed by about 120 times the tolerance in these five steps (one row, about 1 s). An
    availability of 0 holds the rotor (ω 0, its records still), and a lock holds the population's
    records and the rotor's bit for bit. Host only: about 4 s."""
    rotor = shaft("r0", "m0", (0.01, "Hz"), 2)
    rt = float(SI_R * Decimal(CORE_T_K))
    # A load against the motor, its stall, and a strong drive under the load (D453).
    for bath, tau in ((0.2, -1.0), (0.2, None), (8e-7, -1.0)):
        entry = held_drive()
        raw = rotor_world([entry], [rotor], end=0.005, w=(0.8, bath))
        with scoped():
            spec = parse_spec(copy.deepcopy(raw))
        if tau is None:  # Stall: X = 0, tau = -k_B T x / Θ.
            kbt = SI_KB * Decimal(spec.model.temperature_K) * Decimal("1e21")
            x = (Decimal(bath) / Decimal(0.8)).ln()
            tau = float(kbt * x / (2 * Decimal(math.pi) / 3))
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [torque("r0", (0.0, tau))]
        spec, impl, p, states, _, diagnostics = rotor_steps(raw, 5)
        ref = held_reference(spec, entry, rotor, tau, bath)
        t, f = Decimal(5 * spec.execution.dt), states[-1]
        scale = (ref.plus + ref.minus) * t
        checks = dict(
            cycle_count=(f.cycle_count[0, 0], ref.net * t, scale),
            cycle_forward_fmol=(f.cycle_forward_fmol[0, 0], ref.plus * t, ref.plus * t),
            cycle_backward_fmol=(f.cycle_backward_fmol[0, 0], ref.minus * t, ref.minus * t),
            rotor_angle_rad=(
                f.rotor_angle_rad[0],
                ref.theta * ref.j * t,
                ref.theta * ref.s * scale,
            ),
            cycle_dissipated_energy_pJ=(
                f.cycle_dissipated_energy_pJ[0],
                -Decimal(rt) * ref.net * ref.X * t / 1000,
                Decimal(rt) * scale * (abs(ref.x) + abs(ref.w) + 1) / 1000,
            ),
            rotor_population_energy_pJ=(
                f.rotor_population_energy_pJ[0],
                Decimal(rt) * ref.net * ref.w * t / 1000,
                Decimal(rt) * scale * (abs(ref.w) + 1) / 1000,
            ),
        )
        for name, (value, exact, size) in checks.items():
            error = abs(Decimal(float(value)) - exact)
            assert error <= Decimal(JUDGED_TOL) * size, (bath, tau, name)
        assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-22, tau
        assert diagnostics["max_rotor_turns_error_rad"] <= 1e-12, tau
        if abs(ref.X) < Decimal("1e-12"):  # The stall: both records grow, no turn.
            assert float(f.cycle_forward_fmol[0, 0]) > 0 and float(f.cycle_backward_fmol[0, 0]) > 0
            assert abs(float(f.rotor_angle_rad[0])) <= 1e-10 * float(ref.theta * ref.s * scale)
    # An availability of 0 from 2 ms, and a lock from 3 ms: each holds what it holds, bit for bit.
    raw = rotor_world([held_drive()], [rotor], [torque("r0", (0.0, -1.0))], end=0.005)
    raw["experiment"][transporter.SCHEDULE_KEY] = [
        dict(
            transporter_id="m0",
            schedule=[{"time": 0.0, "availability": 1.0}, {"time": 0.002, "availability": 0.0}],
        )
    ]
    _, _, p, states, used, _ = rotor_steps(raw, 5)
    for name in ("rotor_angle_rad", "cycle_count", "cycle_forward_fmol", "rotor_external_work_pJ"):
        assert np.array_equal(
            np.asarray(getattr(states[2], name)), np.asarray(getattr(states[5], name))
        )
    with scoped():
        assert transporter._population_readouts(states[5], None, used[-1], p, xp=np)[-2][0] == 0.0
    raw["experiment"].pop(transporter.SCHEDULE_KEY)
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(
            torque("r0", (0.0, -1.0)),
            lock=[{"time": 0.0, "locked": 0}, {"time": 0.003, "locked": 1}],
        )
    ]
    _, _, p, states, _, _ = rotor_steps(raw, 5)
    names = ("rotor_angle_rad", "rotor_dissipated_energy_pJ", "rotor_population_energy_pJ",
             "rotor_external_work_pJ", "cycle_count", "cycle_forward_fmol", "cycle_backward_fmol",
             "cycle_dissipated_energy_pJ")  # fmt: skip
    for name in names:
        assert np.array_equal(
            np.asarray(getattr(states[3], name)), np.asarray(getattr(states[5], name))
        ), name
    assert float(states[3].rotor_angle_rad[0]) != 0.0


def test_a_turning_populations_current_is_its_loaded_rates_and_vanishes_at_its_stall_voltage():
    """FR-34 beside FR-62 (§14.4: the current readout and clamped rates; the proton readout): an
    asking turning population of a cation reads out e q J at its loaded rate, which clamped_rates
    gives at the row's own voltage, and 0 at the voltage where its loaded X is 0. A turning
    population that names its proton row reads out Δψ and Δp that no load changes. Host only, no
    step: about 1 s."""
    entry = rotary("m0", c=3, lam=0.4, zeta=0.25, **{transporter.CURRENT_READOUT_KEY: True})
    rotor = shaft("r0", "m0", (0.02, "Hz"))
    raw = rotor_world([entry], [rotor], [torque("r0", (0.0, -2.0))])
    with scoped():
        spec = parse_spec(raw)
        _, state, p, control = start(spec)
        volts = np.array([-0.05, 0.0])
        columns = transporter._population_readouts(state, volts, control, p, xp=np)
        e = transporter._evaluate(state, volts, control, p, xp=np)
        current = columns[len(transporter.GENERAL_READOUT_COLUMNS)][0]
        # N is the bath (end b): a cation's forward cycle moves charge from the cell outward.
        assert current == pytest.approx(CHARGE_PER_FMOL * float(e.j[0, 0]), rel=1e-15, abs=0)
        cycles, clamped = transporter.clamped_rates(state, control, p, volts[0] - volts[1], xp=np)
        assert cycles[0, 0] == pytest.approx(float(e.j[0, 0]), rel=1e-14, abs=0)
        assert clamped[0] == pytest.approx(current, rel=1e-14, abs=0)
        # The stall voltage: X = x + w = 0, by bisection on the cell's potential.
        low, high = -0.3, 0.3
        for _ in range(80):
            middle = (low + high) / 2
            t = transporter._evaluate(state, np.array([middle, 0.0]), control, p, xp=np).turning
            low, high = (middle, high) if float(t.loaded[0]) > 0 else (low, middle)
        at_stall = transporter._population_readouts(state, np.array([low, 0.0]), control, p, xp=np)
        assert abs(at_stall[len(transporter.GENERAL_READOUT_COLUMNS)][0]) <= 1e-12 * abs(current)
    raw = rotor_world([rotary("m0", ion="X", proton_readout="X")], [rotor])
    with scoped():
        spec = parse_spec(raw)
        _, state, p, control = start(spec)
        volts = np.array([-0.05, 0.0])
        free = transporter._population_readouts(state, volts, control, p, xp=np)
        loaded = transporter._population_readouts(
            state, volts, control._replace(rotor_torque_pN_nm=np.array([-5.0])), p, xp=np
        )
    first = len(transporter.GENERAL_READOUT_COLUMNS)
    for k in range(first, first + len(transporter.PROTON_READOUT_COLUMNS)):
        assert np.array_equal(free[k], loaded[k]), k
    assert free[0][0, 0] != loaded[0][0, 0]  # The load moves the rate.


@pytest.mark.parametrize("name", ROTOR_REFUSALS)
def test_a_rotor_declaration_is_refused_with_its_reason(name):
    """FR-61, FR-62 (§14.4): each refusal of the rotor axis's parse and schedules, by name. Parses
    only: about 0.1 s each."""
    populations, rotors, controls, reason = ROTOR_REFUSALS[name]
    raw = rotor_world(populations, rotors, controls)
    with scoped(), pytest.raises(ConfigError, match=reason):
        parse_spec(raw)


def test_labels_the_trapezoid_and_every_operator_but_one_are_refused_beside_a_rotor_by_name():
    """FR-61, FR-62, FR-72, FR-81 (§14.3, §14.4; docs/ROTOR_EXCHANGE_COMPOSITION_DESIGN.md):
    refuses FR-42's labels on a row a turning population moves (its label_refusals; the labels'
    operator is refused beside a rotor before them), cells.heat.trapezoid_nonnegative@1 beside a
    rotor under IMEX Euler (admitted under ARS(2,2,2) and implicit-conductance solvers), and a
    rotor schedule on a world without rotors, by name; the composite's allow-list admits
    ROTOR_ADMITTED (compartments, scheduled bath composition, liquid routing) beside a rotor, and
    refuses every other registered operator by name (outside FR-71's passive closed reactions).
    Parses only: about 0.5 s."""
    from cells.models import pump_composite
    from cells.registry import operators

    raw = rotor_world([rotary("m0", ion="W")], [shaft("r0", "m0")])
    picked = copy.deepcopy(raw)
    picked["model"]["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
    picked["execution"]["solver"] = "cells.solver.imex_euler_face_electromigration@1"
    stray = exchange_world(exchanger(capacity=1e-6))
    stray["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [torque("r0", (0.0, 1.0))]
    for world, reason in (
        (picked, "requires ARS\\(2,2,2\\) or an implicit-conductance solver"),
        (stray, "schedules a declaration's rotors; it declares none"),
    ):
        with scoped(), pytest.raises(ConfigError, match=reason):
            parse_spec(world)
    with scoped():
        spec = parse_spec(raw)
    declaration = dict(spec.model.kinds)[transporter.KIND_ID]
    (reason,) = transporter.label_refusals(declaration, ("W",))
    assert reason.startswith("m0 turns a rotor and moves the labelled W")
    assert transporter.label_refusals(declaration, ("X",)) == []
    laws = sorted(op.LAW_ID for op in operators.active().operators())
    assert set(pump_composite.ROTOR_ADMITTED) <= set(laws) and len(laws) > 10
    for law in laws:
        errors = pump_composite.rotor_errors([(SimpleNamespace(LAW_ID=law), None)], spec)
        assert (errors == []) == (law in pump_composite.ROTOR_ADMITTED), law
        assert all(law in e and "['r0']" in e for e in errors), law
    rotorless = SimpleNamespace(model=SimpleNamespace(kinds=()))
    assert pump_composite.rotor_errors([(SimpleNamespace(LAW_ID=laws[0]), None)], rotorless) == []


@pytest.mark.parametrize("option", ROTOR_OPTIONS)
def test_a_turned_rotor_steps_and_closes_both_ledgers_under_each_admitted_option(option):
    """D327 (§14.4, §15): each option the probe admits beside a rotor, on a turned rotor at a held
    drive beside a switching torque: three of @3's host steps, each valid, and every ledger closes
    on every row, the rotor's two among them. Host only: about 0.7 s each."""
    raw = rotor_world([held_drive()], [shaft("r0", "m0", (0.01, "Hz"), 2)],
                      [torque("r0", (0.0, -1.0), (0.002, -2.0))], end=0.005)  # fmt: skip
    ROTOR_OPTIONS[option](raw)
    _, _, _, states, _, diagnostics = rotor_steps(raw, 3)
    assert float(states[-1].rotor_angle_rad[0]) > 0.0
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-22
    assert diagnostics["max_rotor_turns_error_rad"] <= 1e-12


def test_trapezoid_booking_beside_rotors_closes_ledgers_and_keeps_heat_nonnegative(monkeypatch):
    """FR-72: cells.heat.trapezoid_nonnegative@1 on cells.kind.transporter@1 beside public rotors
    books cycle heat, rotor drag heat, and both rotor work fields jointly by trapezoid under
    ARS(2,2,2) and implicit-conductance solvers, keeping heat increments non-negative across sharp
    transients where ARS(2,2,2)'s negative weight (-0.7071) trips dissipation checks, preserving
    every physical state field bitwise, closing rotor_energy/rotor_turns/global energy, catching
    a planted omission of companion work fields, and enforcing kind_registry seam validation.
    Host only: about 2 s."""
    from cells.execution.errors import NumericalError
    from cells.models import surface_pump_v3 as v3
    from cells.registry import kind_registry

    # 1. Stall-crossing voltage relaxation via a gentle K leak at dt = 2.5e-4:
    #    default ARS(2,2,2) books negative rotor drag heat and cycle heat via delta = -0.707 and
    #    fails check_values on dissipation monotonicity, while FR-72 trapezoid keeps both heats
    #    >= 0, preserves every physical state field bitwise, and closes all ledgers (rotor_energy,
    #    rotor_turns, global energy) with nonzero external torque work W_x and population work W_p.
    raw = rotor_world(
        [rotary("m0", ion="X", capacity_fmol_s=1e-2)],
        [shaft("r0", "m0", (0.01, "Hz"), 20)],
        [torque("r0", (0.0, -0.15))],
        end=0.005,
        x=(26.0, 10.0),
    )
    raw["execution"]["dt"] = 2.5e-4
    raw["execution"]["max_steps"] = 40
    raw = _leak(raw)
    raw["model"]["channels"][-1]["max_permeability_m_per_s"] = 5e-8
    with scoped():
        spec_tab = parse_spec(copy.deepcopy(raw))
        impl_tab = get_model(spec_tab.model)
        st_tab, p_tab = impl_tab.initial_values(spec_tab)
        ctrl_tab = impl_tab.Control(*(v[0] for v in control_values(spec_tab, [0.0])))
        next_tab, ok_tab = impl_tab.imex_step(st_tab, spec_tab.execution.dt, ctrl_tab, p_tab, xp=np)
        assert bool(ok_tab)
        assert float(next_tab.rotor_dissipated_energy_pJ[0]) < -1e-13
        assert float(next_tab.cycle_dissipated_energy_pJ[0]) < -1e-17
    with pytest.raises(NumericalError, match="dissipated_energy_pJ|dissipation"):
        rotor_steps(raw, 2)
    trap = trapezoid_booked(raw)
    spec_tr, impl_tr, p_tr, states_tr, _, diag_tr = rotor_steps(trap, 4)
    assert float(states_tr[1].rotor_dissipated_energy_pJ[0]) > 0.0
    assert float(states_tr[1].cycle_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(states_tr[-1].rotor_external_work_pJ[0])) > 1e-12
    assert abs(float(states_tr[-1].rotor_population_energy_pJ[0])) > 1e-12
    assert all(
        float(b.rotor_dissipated_energy_pJ[0] - a.rotor_dissipated_energy_pJ[0]) >= 0.0
        and float(b.cycle_dissipated_energy_pJ[0] - a.cycle_dissipated_energy_pJ[0]) >= 0.0
        for a, b in zip(states_tr[:-1], states_tr[1:], strict=True)
    )
    # Physical state fields match tableau step bit-for-bit; only the 4 trapezoid fields differ.
    booked_set = set(v3.trapezoid_fields(impl_tr.structure))
    assert booked_set == {
        "cycle_dissipated_energy_pJ",
        "rotor_dissipated_energy_pJ",
        "rotor_external_work_pJ",
        "rotor_population_energy_pJ",
    }
    scale_set = {"rotor_energy_scale_pJ"}
    for field in next_tab._fields:
        if field in booked_set or field in scale_set:
            continue
        np.testing.assert_array_equal(getattr(states_tr[1], field), getattr(next_tab, field))
    assert diag_tr["max_rotor_energy_error_pJ"] <= 1e-21
    assert diag_tr["max_rotor_turns_error_rad"] <= 1e-12

    # 2. Planted fault: booking drag heat alone on trapezoid (dropping companion work fields)
    #    breaks rotor_energy well above its rounding + SOLVE_SHARE bound and fails check_values.
    orig_trapezoid_fields = v3.trapezoid_fields
    monkeypatch.setattr(
        v3,
        "trapezoid_fields",
        lambda structure: tuple(
            f
            for f in orig_trapezoid_fields(structure)
            if f not in transporter.ROTOR_TRAPEZOID_WORK_FIELDS
        ),
    )
    with pytest.raises(NumericalError, match="rotor_energy"):
        rotor_steps(trap, 2)
    monkeypatch.undo()

    # 3. Free rotor (0 populations) + locked rotor + N2 implicit-conductance solver all close.
    free_raw = trapezoid_booked(
        rotor_world(
            [],
            [shaft("r0", None, (1.5, "rad_per_s"), 2), shaft("r1", None, (0.5, "Hz"), 1)],
            [
                torque("r0", (0.0, 3.0), (0.002, -1.5)),
                dict(
                    torque("r1", (0.0, 2.0)),
                    lock=[{"time": 0.0, "locked": 0}, {"time": 0.003, "locked": 1}],
                ),
            ],
            end=0.005,
        )
    )
    _, _, _, free_states, _, free_diag = rotor_steps(free_raw, 5)
    assert free_diag["max_rotor_energy_error_pJ"] == 0.0
    assert float(free_states[4].rotor_dissipated_energy_pJ[1]) == float(
        free_states[3].rotor_dissipated_energy_pJ[1]
    )
    n2_raw = copy.deepcopy(trap)
    n2_raw["execution"]["solver"] = "cells.solver.imex_ars222_implicit_conductances@1"
    _, _, _, n2_states, _, n2_diag = rotor_steps(n2_raw, 3)
    assert float(n2_states[1].rotor_dissipated_energy_pJ[0]) > 0.0
    assert n2_diag["max_rotor_energy_error_pJ"] <= 1e-21

    # 4. kind_registry seam validation on trapezoid_companion_fields (static and bound).
    bad_field = kind_registry.Kind(
        kind_id="tests.kind.bad_companion@1",
        model_key="bad_companion",
        state_axes=(("bad_dissipated_energy_pJ", ("cell",)),),
        heat_bookings=(transporter.TRAPEZOID_BOOKING,),
        trapezoid_companion_fields=("nonexistent_field_pJ",),
    )
    assert any("does not hold" in e for e in kind_registry.declaration_errors(bad_field))
    no_trap = kind_registry.Kind(
        kind_id="tests.kind.no_trap@1",
        model_key="no_trap",
        state_axes=(("bad_work_pJ", ("cell",)),),
        trapezoid_companion_fields=("bad_work_pJ",),
    )
    assert any(
        "require cells.heat.trapezoid_nonnegative@1" in e
        for e in kind_registry.declaration_errors(no_trap)
    )
    dyn_bad = kind_registry.Kind(
        kind_id="tests.kind.dyn_bad_companion@1",
        model_key="dyn_bad_companion",
        heat_bookings=(transporter.TRAPEZOID_BOOKING,),
        declared_fields=lambda _e: kind_registry.KindFields(
            (("bad_dissipated_energy_pJ", ("cell",)),),
            (),
            (),
            (),
            trapezoid_companion_fields=("nonexistent_field_pJ",),
        ),
    )
    with pytest.raises(ValueError, match="trapezoid_companion_fields name distinct own state"):
        kind_registry.bound(dyn_bad, ())
    dyn_no_trap = kind_registry.Kind(
        kind_id="tests.kind.dyn_no_trap@1",
        model_key="dyn_no_trap",
        declared_fields=lambda _e: kind_registry.KindFields(
            (("bad_work_pJ", ("cell",)),),
            (),
            (),
            (),
            trapezoid_companion_fields=("bad_work_pJ",),
        ),
    )
    with pytest.raises(ValueError, match="require cells.heat.trapezoid_nonnegative@1"):
        kind_registry.bound(dyn_no_trap, ())


def test_scheduled_rotor_direction_drag_and_coupled_resistance():
    """FR-85: piecewise-constant scheduled shaft gear/sense (`direction`), uncoupled scalar viscous
    drag (`drag`), and coupled SPD viscous resistance (`rotor_coupling_controls`). Verifies:
    1) 5-shaft coupled SPD `ion_rotary_serial@1` under 3-interval regulated direction reversal
       ([+1]*5 -> [-1,+1,+1,+1,+1] with modified SPD resistance -> [+1]*5, zero external torque):
       inward motor flux stays positive in all 3 intervals, shaft 0 reverses physical speed,
       neighbor speeds respond reciprocally, signed physical torque/speed match motor work, exact
       finite-difference parity of coupled dJ/dV & dJ/d ln c under reversed gear & new R, zero
       edge impulse, motor_work == viscous_dissipation (< 1e-12 rel), and closed ledgers under
       ARS(2,2,2)+trapezoid, N2 implicit conductances, and IMEX Euler;
    2) independent scheduled coupled SPD resistance (nominal -> 2x SPD -> nominal, direction +1,
       zero external torque) and mixed coupled + uncoupled sibling scheduled scalar drag;
    3) uncoupled scheduled scalar `drag` (rad_per_s and Hz, plus free rotor) and uncoupled
       scheduled `direction` on both `ion_rotary_step@1` and `ion_rotary_serial@1`, including
       nonzero applied physical external torque under direction=-1 closing W_pop + W_ext == Q_drag;
    4) all fail-closed parse/definition/control_domain refusals, to_dict() round-trip parity,
       batch_signature/structure_key separation, B1 lifecycle axis checks, and D148 static absence.
    Host only: ~5 s."""
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.mechanics import overdamped_rotor as rotor_law
    from cells.models import pump_composite_adapter as adapter
    from cells.operators import partition
    from cells.registry import kind_registry

    SERIAL = ion_rotary_serial.DECLARED_ID

    def serial_pop(
        name="m0",
        ion="X",
        c=60,
        e_kt=3.200827785449053,
        ki=6.705810166865249e-4,
        k=3.612854493341793e-5,
        n_end="a",
    ):
        return dict(
            id=name,
            host="membrane_0",
            law=SERIAL,
            orientation={"N": n_end},
            capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[],
            one_way=True,
        )

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_nom = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    # Slightly modified physical SPD resistance during the reversal interval.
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

    pops5 = [serial_pop(f"m{i}") for i in range(5)]
    rotors5 = [
        shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1, external_source=None) for i in range(5)
    ]
    coupling5 = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_nom),
        )
    ]

    # 1. Coupled 5-shaft 3-interval regulated direction reversal + state-dependent SPD resistance,
    #    strictly zero external torque (no external_source even needed).
    raw_rev = trapezoid_booked(
        rotor_world(
            pops5,
            rotors5,
            [
                dict(
                    rotor_id="r0",
                    direction=[
                        {"time": 0.0, "direction": 1},
                        {"time": 0.001, "direction": -1},
                        {"time": 0.002, "direction": 1},
                    ],
                )
            ],
            end=0.003,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw_rev["model"]["temperature_K"] = 310.15
    raw_rev["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = coupling5
    raw_rev["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="coupled_5",
            resistance=[
                {"time": 0.0, "matrix": r_nom},
                {"time": 0.001, "matrix": r_rev},
                {"time": 0.002, "matrix": r_nom},
            ],
        )
    ]
    spec_rev = parse_spec(raw_rev)
    # Round-trip to_dict / parse_spec preserves schedules and fingerprint identically; no new model
    # keys.
    rt_rev = spec_rev.to_dict()
    assert parse_spec(rt_rev) == spec_rev
    assert parse_spec(rt_rev).fingerprint == spec_rev.fingerprint
    assert set(rt_rev["model"][transporter.MODEL_KEY]) == {
        "populations",
        "rotors",
        "rotor_couplings",
    }
    assert transporter.ROTOR_COUPLING_SCHEDULE_KEY in rt_rev["experiment"]

    # Instantaneous stage physics at t=0 (+1, R_nom), t=0.001 (-1, R_rev), t=0.002 (+1, R_nom).
    struct_rev = surface_pump_v3.structure(spec_rev.model)
    st_rev, p_rev = surface_pump_v3.initial_values(spec_rev, structure=struct_rev)
    ctrls_rev = control_values(spec_rev, [0.0, 0.001, 0.002])
    c_i0 = jax.tree.map(lambda a: a[0], ctrls_rev)
    c_i1 = jax.tree.map(lambda a: a[1], ctrls_rev)
    c_i2 = jax.tree.map(lambda a: a[2], ctrls_rev)
    volts5 = np.array([-0.109916930, 0.0])
    e0 = transporter._evaluate(st_rev, volts5, c_i0, p_rev, xp=np)
    e1 = transporter._evaluate(st_rev, volts5, c_i1, p_rev, xp=np)
    e2 = transporter._evaluate(st_rev, volts5, c_i2, p_rev, xp=np)
    rv0 = transporter._rotor_values(e0, c_i0, p_rev, xp=np)
    rv1 = transporter._rotor_values(e1, c_i1, p_rev, xp=np)
    rv2 = transporter._rotor_values(e2, c_i2, p_rev, xp=np)
    assert bool(np.all(e0.valid)) and bool(np.all(e1.valid)) and bool(np.all(e2.valid))
    # Shaft 0 reverses physical speed (+w -> -w' -> +w) while ALL 5 motors keep positive inward
    # flux!
    assert float(rv0.omega[0]) > 0.0 and float(rv1.omega[0]) < 0.0 and float(rv2.omega[0]) > 0.0
    np.testing.assert_allclose(rv0.omega, rv2.omega, rtol=1e-14, atol=0.0)
    assert np.all(np.asarray(e0.j[0]) > 0.0)
    assert np.all(np.asarray(e1.j[0]) > 0.0)
    assert np.all(np.asarray(e2.j[0]) > 0.0)
    # Neighbors 1..4 shift reciprocally when shaft 0 reverses gear & R changes.
    assert np.all(np.asarray(rv1.omega[1:]) > 0.0)
    assert float(rv1.omega[1]) != pytest.approx(float(rv0.omega[1]), rel=1e-4)
    # Readouts: physical shaft torque * physical speed == motor work / 1e-9; external work == 0.
    for rv in (rv0, rv1, rv2):
        np.testing.assert_array_equal(np.asarray(rv.external_work), np.zeros(5))
        assert np.all(np.asarray(rv.drag_heat) >= 0.0)
        np.testing.assert_allclose(
            rotor_law.PJ_PER_PN_NM * np.asarray(rv.torque) * np.asarray(rv.omega),
            np.asarray(rv.population_work),
            rtol=1e-12,
            atol=1e-24,
        )
        w_m = float(np.sum(rv.population_work))
        q_d = float(np.sum(rv.drag_heat))
        assert abs(w_m - q_d) / q_d <= 1e-12
    # Shaft 0 physical motor torque flips sign along with physical speed during reversal.
    assert float(rv0.torque[0]) > 0.0 and float(rv1.torque[0]) < 0.0 and float(rv2.torque[0]) > 0.0
    # Verify exact finite-difference parity of coupled dJ/dV and dJ/d ln c under reversed gear &
    # R_rev.
    pr1 = transporter.probe(st_rev, volts5, c_i1, p_rev, xp=np)
    eps_v = 1e-7
    j_vp = transporter._evaluate(st_rev, volts5 + np.array([eps_v, 0.0]), c_i1, p_rev, xp=np).j[0]
    j_vm = transporter._evaluate(st_rev, volts5 - np.array([eps_v, 0.0]), c_i1, p_rev, xp=np).j[0]
    np.testing.assert_allclose(
        pr1.modes.d_j_d_v[0], (j_vp - j_vm) / (2 * eps_v), rtol=1e-7, atol=1e-18
    )
    eps_c = 1e-7
    c_in0, c_out0 = 3.981069147e-5, 1.0e-4
    s_np, _ = put(spec_rev, st_rev, p_rev, {"X": (c_in0 * math.exp(eps_c), c_out0)})
    s_nm, _ = put(spec_rev, st_rev, p_rev, {"X": (c_in0 * math.exp(-eps_c), c_out0)})
    j_np = transporter._evaluate(s_np, volts5, c_i1, p_rev, xp=np).j[0]
    j_nm = transporter._evaluate(s_nm, volts5, c_i1, p_rev, xp=np).j[0]
    np.testing.assert_allclose(
        e1.d_j_d_ln_c[0, 1], (j_np - j_nm) / (2 * eps_c), rtol=1e-7, atol=1e-18
    )

    # Multi-step host integration across all 3 intervals (3 steps, 1 ms each) under:
    # (a) ARS(2,2,2) + trapezoid, (b) N2 implicit conductances + trapezoid, (c) IMEX Euler
    # (tableau).
    for solver_id, use_trap in (
        ("cells.solver.imex_ars222_face_electromigration@1", True),
        ("cells.solver.imex_ars222_implicit_conductances@1", True),
        ("cells.solver.imex_euler_face_electromigration@1", False),
    ):
        case_raw = copy.deepcopy(raw_rev)
        case_raw["execution"]["solver"] = solver_id
        if not use_trap:
            case_raw["model"].pop("heat_bookings", None)
        _, _, _, states, _, diag = rotor_steps(case_raw, 3)
        assert diag["max_rotor_energy_error_pJ"] <= 1e-18, solver_id
        assert diag["max_rotor_turns_error_rad"] <= 1e-10, solver_id
        # Interval 0 (0..1): theta0 rises; Interval 1 (1..2): theta0 falls; Interval 2 (2..3):
        # rises.
        assert float(states[1].rotor_angle_rad[0]) > 0.0
        assert float(states[2].rotor_angle_rad[0]) < float(states[1].rotor_angle_rad[0])
        assert float(states[3].rotor_angle_rad[0]) > float(states[2].rotor_angle_rad[0])
        # All 5 motors keep positive inward cycle_count increments on every single step!
        for a, b in zip(states[:-1], states[1:], strict=True):
            assert np.all(np.asarray(b.cycle_count[0] - a.cycle_count[0]) > 0.0)
            assert np.all(
                np.asarray(b.rotor_dissipated_energy_pJ - a.rotor_dissipated_energy_pJ) >= 0.0
            )
            np.testing.assert_array_equal(np.asarray(b.rotor_external_work_pJ), np.zeros(5))
        # Exact work == viscous dissipation across the whole 3-interval trajectory.
        w_tot = float(np.sum(states[-1].rotor_population_energy_pJ))
        q_tot = float(np.sum(states[-1].rotor_dissipated_energy_pJ))
        assert abs(w_tot - q_tot) / q_tot <= 1e-12

    # 2. Independent scheduled coupled SPD resistance (nominal -> 2x SPD -> nominal, fixed +1 dir),
    #    plus mixed coupled group + uncoupled sibling scheduled scalar drag.
    raw_2x = copy.deepcopy(raw_rev)
    raw_2x["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY)
    raw_2x["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="coupled_5",
            per="rad_per_s",
            resistance=[
                {"time": 0.0, "matrix": r_nom},
                {"time": 0.001, "matrix": r_2x},
                {"time": 0.002, "matrix": r_nom},
            ],
        )
    ]
    spec_2x = parse_spec(raw_2x)
    assert parse_spec(spec_2x.to_dict()).fingerprint == spec_2x.fingerprint
    _, _, _, states_2x, _, diag_2x = rotor_steps(raw_2x, 3)
    assert diag_2x["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_2x["max_rotor_turns_error_rad"] <= 1e-10
    assert (
        "rotor_geared_turn_rad" not in type(states_2x[0])._fields
    )  # D148: no direction scheduled!
    d_int0 = np.asarray(states_2x[1].rotor_angle_rad - states_2x[0].rotor_angle_rad)
    d_int1 = np.asarray(states_2x[2].rotor_angle_rad - states_2x[1].rotor_angle_rad)
    d_int2 = np.asarray(states_2x[3].rotor_angle_rad - states_2x[2].rotor_angle_rad)
    assert np.all(d_int1 < 0.8 * d_int0) and np.all(d_int2 > 1.2 * d_int1)
    assert (
        abs(
            float(np.sum(states_2x[-1].rotor_population_energy_pJ))
            - float(np.sum(states_2x[-1].rotor_dissipated_energy_pJ))
        )
        / float(np.sum(states_2x[-1].rotor_dissipated_energy_pJ))
        <= 1e-12
    )

    # Mixed coupled group (r0, r1) + uncoupled sibling (r2) with scheduled scalar drag.
    raw_mix = rotor_world(
        [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
        [
            shaft("r0", "m0", (r_diag, "rad_per_s"), 1, external_source=None),
            shaft("r1", "m1", (r_diag, "rad_per_s"), 1, external_source=None),
            shaft("r2", "m2", (r_diag, "rad_per_s"), 1, external_source=None),
        ],
        [
            dict(
                rotor_id="r2",
                drag=[{"time": 0.0, "drag": r_diag}, {"time": 0.001, "drag": 3.0 * r_diag}],
            )
        ],
        end=0.002,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_mix["model"]["temperature_K"] = 310.15
    raw_mix["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="pair",
            rotors=["r0", "r1"],
            resistance=dict(per="rad_per_s", matrix=[[r_diag, r_off], [r_off, r_diag]]),
        )
    ]
    _, _, _, st_mix, _, diag_mix = rotor_steps(raw_mix, 2)
    assert diag_mix["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_mix["max_rotor_turns_error_rad"] <= 1e-10
    d_r2_a = float(st_mix[1].rotor_angle_rad[2] - st_mix[0].rotor_angle_rad[2])
    d_r2_b = float(st_mix[2].rotor_angle_rad[2] - st_mix[1].rotor_angle_rad[2])
    assert d_r2_b < 0.7 * d_r2_a

    # 3. Uncoupled scheduled scalar `drag` (rad_per_s and Hz) and scheduled `direction` on both
    #    `ion_rotary_step@1` and `ion_rotary_serial@1`, with nonzero physical external torque under
    #    direction=-1 verifying tau_motor_ext = -tau_phys_ext and W_pop + W_ext == Q_drag.
    for law_label, pop_entry in (
        ("monomial", rotary("m0", ion="X", c=12, lam=0.5, zeta=0.5, k=2e-6, n_end="a")),
        ("serial", serial_pop("m0")),
    ):
        raw_unc = trapezoid_booked(
            rotor_world(
                [pop_entry],
                [shaft("r0", "m0", (0.5, "Hz"), 1)],
                [
                    dict(
                        rotor_id="r0",
                        torque=[{"time": 0.0, "torque_pN_nm": 12.0}],
                        direction=[{"time": 0.0, "direction": 1}, {"time": 0.001, "direction": -1}],
                        drag=[{"time": 0.0, "drag": 0.5}, {"time": 0.001, "drag": 1.0}],
                    )
                ],
                end=0.002,
                x=(3.981069147e-5, 1.0e-4),
            )
        )
        raw_unc["model"]["temperature_K"] = 310.15
        spec_unc = parse_spec(raw_unc)
        assert parse_spec(spec_unc.to_dict()).fingerprint == spec_unc.fingerprint
        _, _, p_unc, st_unc, used_unc, diag_unc = rotor_steps(raw_unc, 2)
        assert diag_unc["max_rotor_energy_error_pJ"] <= 1e-18, law_label
        assert diag_unc["max_rotor_turns_error_rad"] <= 1e-10, law_label
        # In interval 0 (dir=+1), positive tau_ext=12 assists (+W_ext); in interval 1 (dir=-1),
        # shaft turns negative while tau_ext=+12 opposes (-W_ext)!
        w_ext_0 = float(st_unc[1].rotor_external_work_pJ[0] - st_unc[0].rotor_external_work_pJ[0])
        w_ext_1 = float(st_unc[2].rotor_external_work_pJ[0] - st_unc[1].rotor_external_work_pJ[0])
        assert w_ext_0 > 0.0 and w_ext_1 < 0.0, (law_label, w_ext_0, w_ext_1)
        w_p = float(st_unc[-1].rotor_population_energy_pJ[0])
        w_x = float(st_unc[-1].rotor_external_work_pJ[0])
        q_d = float(st_unc[-1].rotor_dissipated_energy_pJ[0])
        assert abs(w_p + w_x - q_d) / q_d <= 1e-12, law_label
        # Verify Hz drag conversion on control_values: 0.5 Hz -> 0.5/(2pi), 1.0 Hz -> 1.0/(2pi).
        assert float(used_unc[0].rotor_drag_gamma[0]) == pytest.approx(
            0.5 / (2.0 * math.pi), rel=1e-15
        )
        assert float(used_unc[1].rotor_drag_gamma[0]) == pytest.approx(
            1.0 / (2.0 * math.pi), rel=1e-15
        )
        # Verify exact tau_motor_ext = -tau_phys_ext under direction = -1: physical torque * omega
        # matches motor work rate and negative external work equals tau_phys_ext * omega_phys.
        e_unc1 = transporter._evaluate(
            st_unc[1], np.array([-0.109916930, 0.0]), used_unc[1], p_unc, xp=np
        )
        rv_unc1 = transporter._rotor_values(e_unc1, used_unc[1], p_unc, xp=np)
        assert float(rv_unc1.omega[0]) < 0.0
        assert float(rv_unc1.external_work[0]) == pytest.approx(
            rotor_law.PJ_PER_PN_NM * 12.0 * float(rv_unc1.omega[0]), rel=1e-14
        )
        assert float(rv_unc1.population_work[0]) == pytest.approx(
            rotor_law.PJ_PER_PN_NM * float(rv_unc1.torque[0]) * float(rv_unc1.omega[0]), rel=1e-12
        )

    # Coupled group mixing turned + free + locked rotors under direction=-1 and per="Hz" resistance
    # schedule: free rotor responds accurately via Schur elimination and closes group rotor_energy.
    r3_hz_a = [[2.0 * math.pi * (0.15 if i == j else -0.01) for j in range(3)] for i in range(3)]
    r3_hz_b = [[2.0 * math.pi * (0.22 if i == j else -0.015) for j in range(3)] for i in range(3)]
    raw_hz = trapezoid_booked(
        rotor_world(
            [serial_pop("m0"), serial_pop("m1")],
            [
                shaft("r0", "m0", (2.0 * math.pi * 0.15, "Hz"), 1),
                shaft("r1", "m1", (2.0 * math.pi * 0.15, "Hz"), 1),
                shaft("r2", None, (2.0 * math.pi * 0.15, "Hz"), 1),
            ],
            [
                dict(
                    rotor_id="r0",
                    direction=[{"time": 0.0, "direction": 1}, {"time": 0.001, "direction": -1}],
                ),
                dict(rotor_id="r1", lock=[{"time": 0.0, "locked": 1}]),
                dict(rotor_id="r2", torque=[{"time": 0.0, "torque_pN_nm": 5.0}]),
            ],
            end=0.002,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw_hz["model"]["temperature_K"] = 310.15
    raw_hz["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="hz_3", rotors=["r0", "r1", "r2"], resistance=dict(per="Hz", matrix=r3_hz_a))
    ]
    raw_hz["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="hz_3",
            per="Hz",
            resistance=[{"time": 0.0, "matrix": r3_hz_a}, {"time": 0.001, "matrix": r3_hz_b}],
        )
    ]
    spec_hz = parse_spec(raw_hz)
    assert parse_spec(spec_hz.to_dict()).fingerprint == spec_hz.fingerprint
    _, _, _, st_hz, _, diag_hz = rotor_steps(raw_hz, 2)
    assert diag_hz["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_hz["max_rotor_turns_error_rad"] <= 1e-10
    assert float(st_hz[-1].rotor_angle_rad[1]) == 0.0  # locked r1 stays at 0
    assert float(st_hz[1].rotor_angle_rad[0]) > 0.0
    assert float(st_hz[2].rotor_angle_rad[0]) < float(st_hz[1].rotor_angle_rad[0])

    # Free uncoupled rotor with scheduled scalar drag follows exact closed form omega = tau /
    # gamma(t).
    raw_free = rotor_world(
        [],
        [shaft("r0", None, (1.0, "rad_per_s"), 2)],
        [
            dict(
                rotor_id="r0",
                torque=[{"time": 0.0, "torque_pN_nm": 4.0}],
                drag=[{"time": 0.0, "drag": 1.0}, {"time": 0.001, "drag": 2.0}],
            )
        ],
        end=0.002,
    )
    _, _, _, st_free, _, diag_free = rotor_steps(raw_free, 2)
    assert diag_free["max_rotor_energy_error_pJ"] <= 1e-22
    assert float(st_free[-1].rotor_angle_rad[0]) == pytest.approx(
        4.0 * 0.001 + 2.0 * 0.001, rel=1e-14
    )

    # 4. Fail-closed parse, definition, and control_domain refusals.
    def plant_unc(rc=None, *, backend=None, projective=False):
        r = copy.deepcopy(raw_unc)
        if rc is not None:
            r["experiment"][transporter.ROTOR_SCHEDULE_KEY] = rc
        if backend is not None:
            r["execution"]["backend"] = backend
        if projective:
            r["execution"]["projective"] = {
                "method": "cells.execution.projective_forward_euler@1",
                "burst_steps": 2,
                "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
            }
        return r

    def plant_coup(rcc=None, rc=None, *, drop_couplings=False, backend=None, projective=False):
        r = copy.deepcopy(raw_rev)
        if drop_couplings:
            r["model"][transporter.MODEL_KEY].pop(transporter.ROTOR_COUPLINGS_KEY, None)
        if rcc is not None:
            r["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = rcc
        if rc is not None:
            r["experiment"][transporter.ROTOR_SCHEDULE_KEY] = rc
        if backend is not None:
            r["execution"]["backend"] = backend
        if projective:
            r["execution"]["projective"] = {
                "method": "cells.execution.projective_forward_euler@1",
                "burst_steps": 2,
                "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
            }
        return r

    asym_rev = [row[:] for row in r_nom]
    asym_rev[0][1] += 1e-3
    non_spd_rev = [[r_diag if i == j else -0.1 for j in range(5)] for i in range(5)]
    bad_bool_mat = [row[:] for row in r_nom]
    bad_bool_mat[0][0] = True
    raw_free_dir = rotor_world(
        [],
        [shaft("r0", None, (1.0, "rad_per_s"), 1)],
        [dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 1}])],
        end=0.004,
    )
    refusals = (
        (
            plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 0}])]),
            "integer 1 or -1",
        ),
        (
            plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 2}])]),
            "integer 1 or -1",
        ),
        (
            plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 1.0}])]),
            "integer 1 or -1",
        ),
        (
            plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": True}])]),
            "integer 1 or -1",
        ),
        (
            plant_unc([dict(rotor_id="r0", direction=[{"time": 0.001, "direction": 1}])]),
            "starts at time 0",
        ),
        (raw_free_dir, "free rotor"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": 0.0}])]), "positive"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": -0.5}])]), "positive"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": math.nan}])]), "finite"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": math.inf}])]), "finite"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": True}])]), "finite number"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": "0.5"}])]), "finite number"),
        (
            plant_unc(
                [dict(rotor_id="r0", drag=[{"time": 0.0, "drag": 0.5}, {"time": 0.0, "drag": 1.0}])]
            ),
            "strictly increase",
        ),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.001, "drag": 0.5}])]), "starts at time 0"),
        (plant_unc(backend="gpu"), "cpu backend only"),
        (plant_unc(projective=True), "execution.projective"),
        (
            plant_coup(rc=[dict(rotor_id="r0", drag=[{"time": 0.0, "drag": r_diag}])]),
            "rotor_coupling_controls",
        ),
        (plant_coup(drop_couplings=True), "requires declared transporters.rotor_couplings"),
        (plant_coup(rcc=[]), "non-empty list of rotor coupling schedules"),
        (
            plant_coup(
                rcc=[dict(coupling_id="missing", resistance=[{"time": 0.0, "matrix": r_nom}])]
            ),
            "unknown rotor coupling",
        ),
        (
            plant_coup(
                rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": r_nom}])] * 2
            ),
            "scheduled twice",
        ),
        (
            plant_coup(
                rcc=[
                    dict(
                        coupling_id="coupled_5",
                        per="Hz",
                        resistance=[{"time": 0.0, "matrix": r_nom}],
                    )
                ]
            ),
            "does not match",
        ),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[])]), "non-empty list"),
        (
            plant_coup(
                rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": asym_rev}])]
            ),
            "not symmetric",
        ),
        (
            plant_coup(
                rcc=[
                    dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": non_spd_rev}])
                ]
            ),
            "not symmetric positive definite",
        ),
        (
            plant_coup(
                rcc=[
                    dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": [[r_diag]]}])
                ]
            ),
            "5x5",
        ),
        (
            plant_coup(
                rcc=[
                    dict(
                        coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": bad_bool_mat}]
                    )
                ]
            ),
            "finite number",
        ),
        (
            plant_coup(
                rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.001, "matrix": r_nom}])]
            ),
            "starts at time 0",
        ),
        (
            plant_coup(
                rcc=[
                    dict(
                        coupling_id="coupled_5",
                        resistance=[{"time": 0.0, "matrix": r_nom}, {"time": 0.0, "matrix": r_rev}],
                    )
                ]
            ),
            "strictly increase",
        ),
        (plant_coup(backend="gpu"), "cpu backend only"),
        (plant_coup(projective=True), "execution.projective"),
    )
    for bad_raw, pattern in refusals:
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(bad_raw)

    # control_domain refuses tampered direction, negative drag, and tampered resistance/Cholesky.
    assert bool(transporter.control_domain(c_i1, p_rev, xp=np))
    assert not bool(
        transporter.control_domain(c_i1._replace(rotor_direction=np.zeros(5)), p_rev, xp=np)
    )
    bad_r = np.array(c_i1.rotor_resistance_matrix_ctrl, copy=True)
    bad_r[0, 1] += 1e-2
    assert not bool(
        transporter.control_domain(c_i1._replace(rotor_resistance_matrix_ctrl=bad_r), p_rev, xp=np)
    )
    bad_c = np.array(c_i1.rotor_resistance_chol_ctrl, copy=True)
    bad_c[1, 0] = 1e-3  # breaks upper-triangularity
    assert not bool(
        transporter.control_domain(c_i1._replace(rotor_resistance_chol_ctrl=bad_c), p_rev, xp=np)
    )

    # batch_signature & structure_key separate static vs direction vs resistance vs drag worlds.
    raw_static = copy.deepcopy(raw_rev)
    raw_static["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY)
    raw_static["experiment"].pop(transporter.ROTOR_COUPLING_SCHEDULE_KEY)
    spec_static = parse_spec(raw_static)
    sig_static = surface_pump_v3.structured_batch_signature(spec_static.model)
    sig_rev = surface_pump_v3.structured_batch_signature(spec_rev.model)
    sig_2x = surface_pump_v3.structured_batch_signature(spec_2x.model)
    assert len({sig_static, sig_rev, sig_2x}) == 3
    # Static coupled world keeps exact CoupledRotorEntry (no ScheduledRotorEntry, D148).
    static_entry = transporter.structure_entry(dict(spec_static.model.kinds)[transporter.KIND_ID])
    assert isinstance(static_entry.entry, transporter.CoupledRotorEntry)

    # B1 lifecycle axis check on ScheduledRotorEntry bound kind.
    rev_entry = transporter.structure_entry(dict(spec_rev.model.kinds)[transporter.KIND_ID])
    bound_rev = kind_registry.bound(transporter.TRANSPORTER, rev_entry)
    assert kind_registry.missing_partition_roles(bound_rev) == ()
    for fname in transporter.ROTOR_COUPLED_CONTROL_FIELDS:
        assert transporter.FIELD_AXES[fname] == ("cycle_rotor_partner", transporter.ROTOR_AXIS)
        assert (
            adapter.lifecycle_axis(fname, bound_rev.field_axes[fname], bound_rev.internal_axes)
            == transporter.ROTOR_AXIS
        )
    assert isinstance(
        partition.kind_role_fields(
            SimpleNamespace(inner=SimpleNamespace(BOUND_KINDS=(bound_rev,)))
        ),
        tuple,
    )

    # 5. Regression checks for non-ascending coupling rotor order (F1), non-model schedule entry
    #    order round-trip (F2), rank-1 singular PSD refusal (F3), cross-group Cholesky refusal
    #    on zero-drag uncoupled sibling (F4), and 0-ulp per="Hz" parity (F5).
    # F1a + F1b: reversed coupling rotor list ["r1", "r0"] with scheduled resistance & sibling drag.
    r_asym_diag_a = [[0.20, -0.02], [-0.02, 0.12]]  # r1=0.20, r0=0.12
    r_asym_diag_b = [[0.28, -0.03], [-0.03, 0.16]]
    raw_f1 = rotor_world(
        [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
        [
            shaft("r0", "m0", (0.12, "rad_per_s"), 1, external_source=None),
            shaft("r1", "m1", (0.20, "rad_per_s"), 1, external_source=None),
            shaft("r2", "m2", (0.15, "rad_per_s"), 1, external_source=None),
        ],
        [dict(rotor_id="r2", drag=[{"time": 0.0, "drag": 0.15}, {"time": 0.002, "drag": 0.30}])],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f1["model"]["temperature_K"] = 310.15
    raw_f1["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="rev_pair",
            rotors=["r1", "r0"],
            resistance=dict(per="rad_per_s", matrix=r_asym_diag_a),
        )
    ]
    # F1b: sibling uncoupled drag beside static reversed ["r1", "r0"] coupling.
    spec_f1b = parse_spec(raw_f1)
    c_f1b = control_values(spec_f1b, [0.0, 0.002])
    assert float(c_f1b.rotor_resistance_matrix_ctrl[0, 0, 0]) == pytest.approx(0.12, rel=1e-15)
    assert float(c_f1b.rotor_resistance_matrix_ctrl[0, 1, 1]) == pytest.approx(0.20, rel=1e-15)
    assert np.all(np.tril(c_f1b.rotor_resistance_chol_ctrl[0], k=-1) == 0.0)
    # F1a: scheduled resistance on reversed ["r1", "r0"] coupling.
    raw_f1a = copy.deepcopy(raw_f1)
    raw_f1a["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="rev_pair",
            resistance=[
                {"time": 0.0, "matrix": r_asym_diag_a},
                {"time": 0.002, "matrix": r_asym_diag_b},
            ],
        )
    ]
    spec_f1a = parse_spec(raw_f1a)
    c_f1a = control_values(spec_f1a, [0.0, 0.002])
    assert float(c_f1a.rotor_resistance_matrix_ctrl[1, 0, 0]) == pytest.approx(0.16, rel=1e-15)
    assert float(c_f1a.rotor_resistance_matrix_ctrl[1, 1, 1]) == pytest.approx(0.28, rel=1e-15)
    assert np.all(np.tril(c_f1a.rotor_resistance_chol_ctrl[1], k=-1) == 0.0)
    _, _, _, _, _, diag_f1a = rotor_steps(raw_f1a, 2)
    assert diag_f1a["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_f1a["max_rotor_turns_error_rad"] <= 1e-10

    # F2: reversed input entry order in both rotor_controls and rotor_coupling_controls round-trips
    # to exact equality with canonical model declaration order.
    raw_f2 = rotor_world(
        [serial_pop(f"m{i}") for i in range(4)],
        [shaft(f"r{i}", f"m{i}", (0.15, "rad_per_s"), 1, external_source=None) for i in range(4)],
        [
            dict(
                rotor_id="r3",
                direction=[{"time": 0.0, "direction": 1}, {"time": 0.002, "direction": -1}],
            ),
            dict(
                rotor_id="r0",
                direction=[{"time": 0.0, "direction": -1}, {"time": 0.002, "direction": 1}],
            ),
        ],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f2["model"]["temperature_K"] = 310.15
    r_g = [[0.15, -0.01], [-0.01, 0.15]]
    r_g2 = [[0.22, -0.02], [-0.02, 0.22]]
    raw_f2["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="g0", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=r_g)),
        dict(id="g1", rotors=["r2", "r3"], resistance=dict(per="rad_per_s", matrix=r_g)),
    ]
    raw_f2["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="g1",
            resistance=[{"time": 0.0, "matrix": r_g}, {"time": 0.002, "matrix": r_g2}],
        ),
        dict(
            coupling_id="g0",
            resistance=[{"time": 0.0, "matrix": r_g}, {"time": 0.002, "matrix": r_g2}],
        ),
    ]
    spec_f2 = parse_spec(raw_f2)
    spec_f2_rt = parse_spec(spec_f2.to_dict())
    assert spec_f2_rt == spec_f2
    assert spec_f2_rt.fingerprint == spec_f2.fingerprint

    # F3: rank-1 singular PSD matrices refused on both turned and free coupled rotors.
    for singular in ([[0.15, 0.15], [0.15, 0.15]], [[0.3, 0.3], [0.3, 0.3]]):
        raw_s_turned = copy.deepcopy(raw_f1a)
        raw_s_turned["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY][0]["resistance"][1][
            "matrix"
        ] = singular
        with pytest.raises(ConfigError, match="not symmetric positive definite"):
            parse_spec(raw_s_turned)
        raw_s_free = rotor_world(
            [],
            [shaft("r0", None, (0.15, "rad_per_s"), 1), shaft("r1", None, (0.15, "rad_per_s"), 1)],
            [dict(rotor_id="r0", torque=[{"time": 0.0, "torque_pN_nm": 1.0}])],
            end=0.004,
        )
        raw_s_free["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
            dict(
                id="sing_free",
                rotors=["r0", "r1"],
                resistance=dict(per="rad_per_s", matrix=singular),
            )
        ]
        with pytest.raises(ConfigError, match="not symmetric positive definite"):
            parse_spec(raw_s_free)

    # F4: cross-group nonzero chol_t entry on a zero-drag uncoupled turned sibling is refused.
    raw_f4 = rotor_world(
        [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
        [
            shaft("r0", "m0", (0.0, "rad_per_s"), 1, external_source=None),
            shaft("r1", "m1", (0.15, "rad_per_s"), 1, external_source=None),
            shaft("r2", "m2", (0.15, "rad_per_s"), 1, external_source=None),
        ],
        [],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f4["model"]["temperature_K"] = 310.15
    raw_f4["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="g12", rotors=["r1", "r2"], resistance=dict(per="rad_per_s", matrix=r_g))
    ]
    raw_f4["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    raw_f4["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="g12",
            resistance=[{"time": 0.0, "matrix": r_g}, {"time": 0.002, "matrix": r_g2}],
        )
    ]
    spec_f4 = parse_spec(raw_f4)
    _, p_f4 = surface_pump_v3.initial_values(
        spec_f4, structure=surface_pump_v3.structure(spec_f4.model)
    )
    c_f4 = jax.tree.map(lambda a: a[0], control_values(spec_f4, [0.0]))
    assert bool(transporter.control_domain(c_f4, p_f4, xp=np))
    bad_f4_c = np.array(c_f4.rotor_resistance_chol_ctrl, copy=True)
    bad_f4_c[0, 1] = 1e-6  # cross-group entry on zero-drag uncoupled r0
    assert not bool(
        transporter.control_domain(c_f4._replace(rotor_resistance_chol_ctrl=bad_f4_c), p_f4, xp=np)
    )

    # F5: exact 0-ulp bitwise parity between static per="Hz" resistance and constant scheduled
    # per="Hz".
    r_hz_const = [[0.15, -0.01], [-0.01, 0.15]]
    raw_f5 = rotor_world(
        [serial_pop("m0"), serial_pop("m1")],
        [
            shaft("r0", "m0", (0.15, "Hz"), 1, external_source=None),
            shaft("r1", "m1", (0.15, "Hz"), 1, external_source=None),
        ],
        [],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f5["model"]["temperature_K"] = 310.15
    raw_f5["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="hz_pair", rotors=["r0", "r1"], resistance=dict(per="Hz", matrix=r_hz_const))
    ]
    raw_f5["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    raw_f5["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(coupling_id="hz_pair", per="Hz", resistance=[{"time": 0.0, "matrix": r_hz_const}])
    ]
    spec_f5 = parse_spec(raw_f5)
    _, p_f5 = surface_pump_v3.initial_values(
        spec_f5, structure=surface_pump_v3.structure(spec_f5.model)
    )
    c_f5 = jax.tree.map(lambda a: a[0], control_values(spec_f5, [0.0]))
    np.testing.assert_array_equal(c_f5.rotor_resistance_matrix_ctrl, p_f5.rotor_resistance_matrix)
    np.testing.assert_array_equal(c_f5.rotor_resistance_chol_ctrl, p_f5.rotor_resistance_chol)


def test_live_motor_session_host_contract_refusals_export_and_d148(monkeypatch):
    """FR-87 host-only contract, single-source SPD/Cholesky parity, zero-anchored grid & D283
    parity, strong exception guarantee, all named fail-closed refusals, fixed-dt operator guard,
    FR-85 export round-trip, host observe/readouts parity, and D148 static-absence check.
    Host only (zero XLA compilation): ~2 s."""
    import json
    from types import SimpleNamespace

    from cells.definitions import energy_check_spec
    from cells.definitions import pump_composite_spec as cs
    from cells.definitions import surface_pump_v3_spec as v3_spec
    from cells.execution import live_session as ls_mod
    from cells.execution import windows as exec_windows
    from cells.execution.grid import EventGrid
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.laws.cycles import ion_rotary_serial
    from cells.operators import continuum_field_exchange as cfe

    SERIAL = ion_rotary_serial.DECLARED_ID

    def serial_pop(
        name="m0",
        ion="X",
        c=60,
        e_kt=3.200827785449053,
        ki=6.705810166865249e-4,
        k=3.612854493341793e-5,
        n_end="a",
    ):
        return dict(
            id=name,
            host="membrane_0",
            law=SERIAL,
            orientation={"N": n_end},
            capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[],
            one_way=True,
        )

    # 1. Single-source SPD / Cholesky bitwise parity across rad_per_s and Hz,
    #    non-monotonic coupling rotor indices ["r2", "r0"] with uncoupled "r1" in between.
    spec_mix_last = None
    for per in ("rad_per_s", "Hz"):
        d0, d1, off = 0.16, 0.22, -0.015
        r_blk0 = [[d0, off], [off, d0]]
        r_blk1 = [[1.25 * d0, 0.8 * off], [0.8 * off, 1.15 * d0]]
        raw_mix = trapezoid_booked(
            rotor_world(
                [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
                [
                    shaft("r0", "m0", (d0, per), 1, external_source=None),
                    shaft("r1", "m1", (d1, per), 1, external_source="load_1"),
                    shaft("r2", "m2", (d0, per), 1, external_source=None),
                ],
                [
                    dict(
                        rotor_id="r1",
                        drag=[{"time": 0.0, "drag": d1}, {"time": 0.002, "drag": 1.5 * d1}],
                    ),
                ],
                end=0.004,
                x=(3.981069147e-5, 1.0e-4),
            )
        )
        raw_mix["model"]["temperature_K"] = 310.15
        raw_mix["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
            dict(id="c_nonmono", rotors=["r2", "r0"], resistance=dict(per=per, matrix=r_blk0))
        ]
        raw_mix["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
            dict(
                coupling_id="c_nonmono",
                per=per,
                resistance=[{"time": 0.0, "matrix": r_blk0}, {"time": 0.002, "matrix": r_blk1}],
            )
        ]
        spec_mix_last = parse_spec(raw_mix)
        decl_mix = dict(spec_mix_last.model.kinds)[transporter.KIND_ID]
        cv_mix = transporter.control_values(spec_mix_last, decl_mix, [0.0, 0.002])
        for row_idx, (d_val, blk) in enumerate(((d1, r_blk0), (1.5 * d1, r_blk1))):
            _, sym_decl, _ = transporter.validate_live_spd_matrix(blk, 2, per, "parity")
            r_step, c_step = transporter.assemble_coupled_resistance_step(
                decl_mix, drag_by_id={"r1": d_val}, resistance_by_id={"c_nonmono": sym_decl}
            )
            assert r_step.tobytes() == cv_mix["rotor_resistance_matrix_ctrl"][row_idx].tobytes()
            assert c_step.tobytes() == cv_mix["rotor_resistance_chol_ctrl"][row_idx].tobytes()

    # Shared compact specs: coupled-only (2 shafts), coupled+uncoupled (2+1 shafts),
    # uncoupled 1-shaft (ion_rotary_step@1), and free-rotor-only.
    r_diag, r_off = 0.151965111605, -0.005838638395
    r_nom2 = [[r_diag, r_off], [r_off, r_diag]]
    r_alt2 = [[1.15 * r_diag, 0.9 * r_off], [0.9 * r_off, 1.05 * r_diag]]

    def coupled_raw(*, end=0.010, with_uncoupled=False):
        pops = [serial_pop(f"m{i}") for i in range(2 + int(with_uncoupled))]
        rots = [
            shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1, external_source=None)
            for i in range(2)
        ]
        if with_uncoupled:
            rots.append(shaft("r2", "m2", (0.20, "Hz"), 1, external_source="load_2"))
        raw = trapezoid_booked(rotor_world(pops, rots, [], end=end, x=(3.981069147e-5, 1.0e-4)))
        raw["model"]["temperature_K"] = 310.15
        raw["execution"]["dt"] = 1e-3
        raw["execution"]["max_steps"] = 64
        raw["execution"]["jit"] = False
        raw["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
        raw["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
            dict(id="g0", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=r_nom2))
        ]
        return raw

    # 2. Capability normalization & unavailable capability refusals.
    spec_coup_only = parse_spec(coupled_raw(end=0.004))
    assert not dict(spec_coup_only.model.kinds)[transporter.KIND_ID].scheduled_direction
    sess_auto = LiveMotorSession(spec_coup_only)
    assert dict(sess_auto.capabilities) == {
        "direction": True,
        "resistance": True,
        "drag": False,
        "torque": False,
        "locked": True,
        "ports": False,
    }
    assert not dict(spec_coup_only.model.kinds)[transporter.KIND_ID].scheduled_direction
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_coup_only, live_drag=True)

    raw_step1 = rotor_world(
        [rotary("m0", ion="X", k=1e-6)],
        [shaft("r0", "m0", (0.05, "Hz"), 1, external_source="ext")],
        [],
        end=0.004,
    )
    raw_step1["execution"]["jit"] = False
    raw_step1["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    spec_step1 = parse_spec(raw_step1)
    sess_u = LiveMotorSession(spec_step1)
    assert (
        sess_u.capabilities["direction"]
        and sess_u.capabilities["drag"]
        and not sess_u.capabilities["resistance"]
    )
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_step1, live_resistance=True)

    raw_free = rotor_world(
        [], [shaft("f0", None, (0.05, "rad_per_s"), 1, external_source="ext")], [], end=0.004
    )
    raw_free["execution"]["jit"] = False
    raw_free["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    spec_free = parse_spec(raw_free)
    sess_f = LiveMotorSession(spec_free)
    assert not sess_f.capabilities["direction"] and sess_f.capabilities["drag"]
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_free, live_direction=True)
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_f.set_rotor_controls(directions={"f0": -1})

    # 3. Coupled + uncoupled session: zero-anchored segment grid & D283 parity, atomic control
    #    refusals, host observe/readouts, FR-85 export & round-trip, and close().
    raw_m = coupled_raw(end=0.010, with_uncoupled=True)
    raw_m["experiment"]["transporter_controls"] = [
        dict(
            transporter_id="m0",
            schedule=[{"time": 0.0, "availability": 1.0}, {"time": 0.003, "availability": 0.9}],
        ),
        dict(transporter_id="m1", schedule=[{"time": 0.0, "availability": 1.0}]),
        dict(transporter_id="m2", schedule=[{"time": 0.0, "availability": 1.0}]),
    ]
    spec_m = parse_spec(raw_m)
    sess_m = LiveMotorSession(spec_m)
    saved_ckpt0 = sess_m._checkpoint

    # Strong exception guarantee + exhaustive set_rotor_controls refusals at t = 0.
    before_ctrl = sess_m.current_controls
    before_hist = sess_m.control_history
    before_ov = {k: v.tobytes() for k, v in sess_m._rotor_overlay.items()}

    non_spd_neg = [[-0.1, 0.0], [0.0, -0.1]]
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions={"r0": -1}, coupling_resistance=non_spd_neg)
    assert sess_m.current_controls == before_ctrl
    assert sess_m.control_history == before_hist
    assert {k: v.tobytes() for k, v in sess_m._rotor_overlay.items()} == before_ov

    with pytest.raises(ConfigError, match="live_session_empty_control_update"):
        sess_m.set_rotor_controls()
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions={"r0": -1}, coupling_per="rad_per_s")

    bad_mats = (
        non_spd_neg,
        [[r_diag, r_diag], [r_diag, r_diag]],
        [[r_diag, 0.01], [-0.01, r_diag]],
        np.eye(3),
        np.ones(2),
        np.ones((1, 2, 2)),
        [[float("nan"), 0.0], [0.0, r_diag]],
        [[float("inf"), 0.0], [0.0, r_diag]],
        np.eye(2, dtype=bool),
        np.eye(2, dtype=np.complex128),
        "not_a_matrix",
    )
    for bad_m in bad_mats:
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(coupling_resistance=bad_m)
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(coupling_resistance={"unknown_g": r_alt2})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(coupling_resistance=r_alt2, coupling_per="Hz")

    for bad_d in (0, 2, 1.0, -1.0, True, False, None, "1"):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(directions={"r0": bad_d})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions={"no_such": -1})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions=np.array([1.0, 1.0, 1.0]))
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions=[1, 1])

    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(drag={"r0": 0.2})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(drag=[0.2, 0.2, 0.2])
    for bad_drag in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(drag={"r2": bad_drag})

    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(torque={"r0": 1.0})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(torque=[0.0, 0.0, 1.0])
    for bad_t in (float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(torque={"r2": bad_t})
    for bad_l in (True, False, 2, -1, 0.5, "1"):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(locked={"r0": bad_l})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(locked=np.array([0.0, 0.0, 0.0]))

    sess_dis = LiveMotorSession(
        sess_m.spec, live_direction=False, live_resistance=False, live_drag=False
    )
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_dis.set_rotor_controls(directions={"r0": -1})
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_dis.set_rotor_controls(coupling_resistance=r_alt2)
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_dis.set_rotor_controls(drag={"r2": 0.3})

    for bad_time in (0.0, -1e-3, 2 * math.ulp(0.0), 0.020, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="live_session_invalid_time"):
            sess_m._segment_times(bad_time)
    with pytest.raises(ConfigError, match="live_session_invalid_time"):
        sess_m.advance_by(0.0)
    with pytest.raises(ConfigError, match="live_session_invalid_time"):
        sess_m.advance_by(-1e-3)
    with pytest.raises(ConfigError, match="live_session_near_miss_time"):
        sess_m._segment_times(0.004 + 5e-10)
    with pytest.raises(ConfigError, match="live_session_near_miss_time"):
        sess_m._segment_times(5e-10)
    sess_m._checkpoint = dataclasses.replace(sess_m._checkpoint, step_index=62)
    with pytest.raises(ConfigError, match="live_session_max_steps_exceeded"):
        sess_m._segment_times(0.005)
    sess_m._checkpoint = saved_ckpt0

    # Zero-anchored segment grid, D283 snap, host observe/readouts, and FR-85 export parity.
    obs_before = sess_m.observe()
    rd_before = sess_m.readouts()
    assert bool(rd_before.valid) and sess_m.compile_count == 0

    snap_mark = 0.008 + 2 * math.ulp(0.008)
    marks = [0.00437, 0.00472, 0.006, snap_mark, 0.010]
    concat = [0.0]
    all_snaps = []
    obs_after = None
    for m_t in marks:
        t_app, seg_t, seg_s, snaps = sess_m._segment_times(m_t)
        assert seg_t[0] == sess_m.time and seg_t[-1] == t_app and len(seg_s) == len(seg_t) - 1
        concat.extend(float(v) for v in seg_t[1:])
        all_snaps.extend(snaps)
        sess_m._checkpoint = dataclasses.replace(
            sess_m._checkpoint, time=t_app, step_index=sess_m.step_index + len(seg_s)
        )
        if m_t == 0.00437:
            snap_new = sess_m.set_rotor_controls(
                directions={"r0": -1},
                coupling_resistance={"g0": r_alt2},
                drag={"r2": 0.35},
                torque={"r2": 2.5},
                locked={"r1": 1},
            )
            assert (
                snap_new.directions["r0"] == -1
                and snap_new.drag["r2"] == 0.35
                and snap_new.locked["r1"] == 1
            )
            obs_after = sess_m.observe()
            assert bool(sess_m.readouts().valid)
        elif m_t == 0.00472:
            sess_m.set_rotor_controls(directions={"r0": 1}, locked={"r1": 0})
    assert all_snaps == [(snap_mark, 8 * 1e-3)]
    assert obs_after is not None
    assert (
        float(obs_before.rotor_speed_rad_s[0, 0]) > 0.0
        and float(obs_after.rotor_speed_rad_s[0, 0]) < 0.0
    )
    assert float(obs_before.rotor_population_torque_pN_nm[0, 0]) > 0.0
    assert float(obs_after.rotor_population_torque_pN_nm[0, 0]) < 0.0
    assert float(obs_after.rotor_speed_rad_s[0, 1]) == 0.0  # locked r1

    exported = sess_m.export_fr85_controls()
    json.dumps(exported)
    r2_exp = next(e for e in exported[transporter.ROTOR_SCHEDULE_KEY] if e["rotor_id"] == "r2")
    assert r2_exp["drag"][-1] == {"time": 0.00437, "drag": 0.35}
    replay = sess_m.export_replay_spec(end_time=0.010, exact_grid=True)
    grid_ref = EventGrid(replay)
    expected_times = np.fromiter(grid_ref, dtype=np.float64, count=len(grid_ref))
    assert np.asarray(concat, dtype=np.float64).tobytes() == expected_times.tobytes()

    sess_m.close()
    assert sess_m.closed
    for closed_call in (
        lambda: sess_m.set_rotor_controls(directions={"r0": 1}),
        lambda: sess_m.advance_to(0.002),
        lambda: sess_m.advance_by(0.001),
        lambda: sess_m.observe(),
        lambda: sess_m.readouts(),
        lambda: sess_m.save_snapshot("/tmp/should_never_be_created_fr87"),
    ):
        with pytest.raises(ConfigError, match="live_session_closed"):
            closed_call()

    # 4. Constructor preflight refusals (GPU, RK4, projective, X2, N2, fine_windows, non-@3,
    #    rotorless @3, future offline rotor schedule, bad policy, device+jit=False,
    #    max_trace_bytes).
    with monkeypatch.context() as mp:
        mp.setattr(exec_windows, "_validate_simulation_spec", lambda s: s)
        for bad_spec, pat in (
            (
                dataclasses.replace(
                    spec_step1, execution=dataclasses.replace(spec_step1.execution, backend="gpu")
                ),
                "live_session_cpu_only",
            ),
            (
                dataclasses.replace(
                    spec_step1, execution=dataclasses.replace(spec_step1.execution, solver="rk4")
                ),
                "live_session_rk4_refused",
            ),
            (
                dataclasses.replace(spec_step1, projective=object()),
                "live_session_projective_refused",
            ),
            (
                dataclasses.replace(
                    spec_step1,
                    energy_check=energy_check_spec.EnergyCheck(energy_check_spec.CHECK_ID, 2e-3),
                ),
                "live_session_energy_check_refused",
            ),
            (
                dataclasses.replace(
                    spec_step1,
                    execution=dataclasses.replace(
                        spec_step1.execution,
                        solver="cells.solver.imex_ars222_implicit_conductances@1",
                    ),
                ),
                "live_session_energy_check_refused",
            ),
            (
                dataclasses.replace(spec_step1, fine_windows=object()),
                "live_session_fine_windows_refused",
            ),
            (
                dataclasses.replace(
                    spec_step1,
                    execution=dataclasses.replace(spec_step1.execution, max_trace_bytes=64),
                ),
                "max_trace_bytes",
            ),
        ):
            with pytest.raises(ConfigError, match=pat):
                LiveMotorSession(bad_spec)

    raw_norot = copy.deepcopy(raw_step1)
    raw_norot["model"].pop(transporter.MODEL_KEY, None)
    raw_norot["experiment"].pop("transporter_controls", None)
    spec_norot = parse_spec(raw_norot)
    with pytest.raises(ConfigError, match="live_session_no_rotors"):
        LiveMotorSession(spec_norot)
    with pytest.raises(ConfigError, match="live_session_unsupported_model"):
        LiveMotorSession(v3_spec.projection(spec_norot))
    with pytest.raises(ConfigError, match="live_session_future_rotor_schedule"):
        LiveMotorSession(spec_mix_last)
    with pytest.raises(ConfigError, match="WindowPolicy"):
        LiveMotorSession(spec_step1, policy="bad")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="jit"):
        LiveMotorSession(spec_step1, policy=WindowPolicy(window_steps=8, row_checks="device"))

    # 5. Fixed-dt operator guard (host-only, zero compile): continuum_field_exchange@1 &
    # liquid_routing@1.
    raw_cfe = copy.deepcopy(raw_step1)
    raw_cfe["model"]["species"].append(dict(id="S", valence=0, standard_mu_RT=0.0))
    for nd in (*raw_cfe["model"]["cells"], *raw_cfe["model"]["extracellular"]):
        nd["initial_amount_fmol"]["S"] = 2.0 * nd["volume_pL"]
    raw_cfe["model"]["membranes"][0]["permeability_m_per_s"]["S"] = 0.0
    raw_cfe["execution"]["material_balance_atol_fmol"]["S"] = 1e-10
    raw_cfe["model"]["extracellular"].append(
        dict(
            id="port_0",
            volume_pL=1.0,
            initial_amount_fmol={s["id"]: 1.0 for s in raw_cfe["model"]["species"]},
            fixed_charge_equivalent_fmol=-sum(
                s["valence"] * 1.0 for s in raw_cfe["model"]["species"]
            ),
            initial_charge_C=0.0,
            reservoir=False,
            boundary_potential_V=0.0,
        )
    )
    raw_cfe["execution"]["extracellular_capacity"] = 2
    raw_cfe["model"]["membranes"].append(
        dict(
            id="membrane_port",
            inside="cell_0",
            outside="port_0",
            area_m2=raw_cfe["model"]["membranes"][0]["area_m2"],
            capacitance_F=raw_cfe["model"]["membranes"][0]["capacitance_F"],
            permeability_m_per_s={s["id"]: 0.0 for s in raw_cfe["model"]["species"]},
            law="cells.route.constant_field@1",
            pump=None,
            calcium_pump=None,
        )
    )
    raw_cfe["execution"]["membrane_capacity"] = 2
    raw_cfe["experiment"]["membrane_controls"].append(
        dict(membrane_id="membrane_port", schedule=[{"time": 0.0, "availability": 1.0}])
    )
    raw_cfe = cs.frozen_definition(raw_cfe)
    raw_cfe["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [2, 2, 1],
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
                    "initial": {"form": "uniform", "concentration_mM": 1.0},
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
                    "initial_position_m": [5e-6, 5e-6, 5e-6],
                }
            ],
        }
    )
    raw_cfe["experiment"][cfe.TRAJECTORIES_KEY] = {
        "p0": [
            {"time": 0.0, "position_m": [5e-6, 5e-6, 5e-6]},
            {"time": 0.004, "position_m": [15e-6, 5e-6, 5e-6]},
        ]
    }
    spec_cfe = parse_spec(raw_cfe)
    sess_cfe = LiveMotorSession(spec_cfe)
    assert sess_cfe.fixed_dt_operators == ()
    assert sess_cfe._segment_times(0.002)[0] == 0.002
    assert sess_cfe._segment_times(0.00237)[0] == 0.00237
    # Active vs idle liquid_routing@1 detection.
    with monkeypatch.context() as mp:
        mp.setattr(
            cs,
            "entries",
            lambda _s: (
                (
                    SimpleNamespace(LAW_ID="cells.operator.liquid_routing@1"),
                    None,
                    SimpleNamespace(events=(object(),), flows=()),
                ),
            ),
        )
        assert ls_mod._fixed_dt_operators(spec_cfe) == ("cells.operator.liquid_routing@1",)
        mp.setattr(
            cs,
            "entries",
            lambda _s: (
                (
                    SimpleNamespace(LAW_ID="cells.operator.liquid_routing@1"),
                    None,
                    SimpleNamespace(events=(), flows=()),
                ),
            ),
        )
        assert ls_mod._fixed_dt_operators(spec_cfe) == ()

    # 6. D148 static-absence: observe_history(..., controls=None) == explicit controls bitwise.
    impl_off = get_model(spec_mix_last.model)
    st_off, p_off = impl_off.initial_values(spec_mix_last)
    t_obs = np.array([0.0], dtype=np.float64)
    hist_off = impl_off.STATE_TYPE(*(np.asarray(v)[None] for v in st_off))
    obs_default = impl_off.observe_history(t_obs, hist_off, p_off, t_obs, spec_mix_last)
    obs_explicit = impl_off.observe_history(
        t_obs, hist_off, p_off, t_obs, spec_mix_last, controls=control_values(spec_mix_last, t_obs)
    )
    for k in vars(obs_default):
        assert getattr(obs_default, k).tobytes() == getattr(obs_explicit, k).tobytes(), k


def test_live_moving_field_session_host_math_propulsion_boundaries_and_refusals():
    """FR-88 host-only contract (Tier 2, zero JAX compiles, < 3 s cold):
    1) Boundary mapper exactness (periodic half-open [low, high) + wrap recovery, cancellation-free
       wall-distance reflection including +-1e-20 & multi-bounce & wall_margin_m, clamp, strict,
       grid_reflect across neumann/dirichlet/periodic faces, velocity sign flips, fail-closed
       checks);
    2) GrandResistanceCoupling symmetric Jacobi equilibration across 1e14 SI diagonal scale ratio,
       complete-block enforcement (refusing partial coupled subsets & multi-rotor uncoupled sets),
       Schur-complement consistency enforced across BOTH set_controls AND inherited
       set_rotor_controls
       (coupling_resistance & drag), PropulsionMobilityCoupling kinematic-only scope, SO(3)
       orientation
       validation, and constant-turning circular-arc body-frame vs lab-frame pose refinement;
    3) Adviser Amendment 1 prescribed-prefix preservation & hold-waypoint export (K_exch=4,
       step 0->0 & step 8->1 loaded at step 9 + live suffix + boundary-override & 1-ULP decimal
       cases), synthetic hold distinction (`is_position_change=False`), and 0-ULP apply_event
       parity;
    4) Adviser Amendment 2 exact neutral `sample_field_at()` bit-for-bit parity with
       `continuum_field_exchange.py:1756-1765` on overlapping Phase 2a footprints (`sigma_p < 1`);
    5) All 11 new FR-88 named fail-closed refusals + strong exception guarantee on atomic
       `set_controls(...)`."""
    import dataclasses
    import json

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.live_session import (
        GrandResistanceCoupling,
        LiveMotorSession,
        PropulsionMobilityCoupling,
    )
    from cells.laws.cycles import ion_rotary_serial
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    SERIAL = ion_rotary_serial.DECLARED_ID

    def serial_pop(
        name="m0",
        ion="X",
        c=60,
        e_kt=3.200827785449053,
        ki=6.705810166865249e-4,
        k=3.612854493341793e-5,
        n_end="a",
    ):
        return dict(
            id=name,
            host="membrane_0",
            law=SERIAL,
            orientation={"N": n_end},
            capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[],
            one_way=True,
        )

    def _make_grand_resistance_si(g: int, scale: float = 1.0):
        """Construct a well-conditioned mixed-unit SI (6+G)x(6+G) SPD grand resistance matrix
        spanning a ~1.2e14 diagonal scale ratio."""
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

    # 1. Mixed-unit SI GrandResistanceCoupling equilibration (1.2e14 diagonal scale ratio).
    r_grand5 = _make_grand_resistance_si(5)
    diag5 = np.diag(r_grand5)
    assert float(np.max(diag5) / np.min(diag5)) > 1e14
    gr5 = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2", "r3", "r4"),
        matrix_si=r_grand5,
        coupling_id="g5",
    )
    m_v5, m_w5 = gr5.propulsion_mobility()
    r_eff5_pn = gr5.effective_shaft_resistance_pN_nm_s_per_rad()
    assert not m_v5.flags.writeable and not m_w5.flags.writeable and not r_eff5_pn.flags.writeable
    omega5 = np.array([620.0, -580.0, 610.0, 605.0, 615.0], dtype=np.float64)
    u5 = np.concatenate((m_v5 @ omega5, m_w5 @ omega5))
    v_full5 = np.concatenate((u5, omega5))
    p_grand = float(v_full5 @ r_grand5 @ v_full5)
    p_eff = float(omega5 @ (r_eff5_pn * 1e-21) @ omega5)
    assert abs(p_grand - p_eff) / p_eff <= 1e-14
    inv_sqrt_db = 1.0 / np.sqrt(np.diag(r_grand5[:6, :6]))
    w_res = inv_sqrt_db * (r_grand5[:6, :6] @ u5 + r_grand5[:6, 6:] @ omega5)
    w_scale = np.max(np.abs(inv_sqrt_db * (r_grand5[:6, 6:] @ omega5)))
    assert float(np.max(np.abs(w_res)) / w_scale) <= 1e-14

    # Malformed GrandResistanceCoupling & PropulsionMobilityCoupling refusals.
    asym5 = r_grand5.copy()
    asym5[0, 6] += 1e-12
    non_spd5 = r_grand5.copy()
    non_spd5[6, 6] = -1e-22
    for bad_fn in (
        lambda: GrandResistanceCoupling(rotor_ids=(), matrix_si=np.eye(6)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0", "r0"), matrix_si=np.eye(8)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0",), matrix_si=np.eye(6)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0", "r1", "r2", "r3", "r4"), matrix_si=asym5),
        lambda: GrandResistanceCoupling(
            rotor_ids=("r0", "r1", "r2", "r3", "r4"), matrix_si=non_spd5
        ),
        lambda: GrandResistanceCoupling(rotor_ids=("r0",), matrix_si=np.eye(7, dtype=bool)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0",), matrix_si=np.eye(7), tolerance_rtol=0.0),
        lambda: PropulsionMobilityCoupling(
            rotor_ids=("r0",), linear_m_per_rad=[[1.0, 2.0]] * 3, angular_per_rad=[[0.0]] * 3
        ),
        lambda: PropulsionMobilityCoupling(
            rotor_ids=("r0",), linear_m_per_rad=[[float("nan")]] * 3, angular_per_rad=[[0.0]] * 3
        ),
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_propulsion"):
            bad_fn()

    # 2. Complete-block GrandResistanceCoupling enforcement & mechanical consistency across ALL
    #    load setters (set_controls AND inherited set_rotor_controls), plus
    #    PropulsionMobilityCoupling
    #    kinematic-only scope and SO(3) orientation validation.
    r_grand3 = _make_grand_resistance_si(3, scale=1.0)
    gr3 = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3, coupling_id="g3"
    )
    r_eff3 = gr3.effective_shaft_resistance_pN_nm_s_per_rad()

    r_grand3_alt = _make_grand_resistance_si(3, scale=1.25)
    gr3_alt = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3_alt, coupling_id="g3"
    )
    r_eff3_alt = gr3_alt.effective_shaft_resistance_pN_nm_s_per_rad()

    r_grand1 = _make_grand_resistance_si(1, scale=1.0)
    gr1 = GrandResistanceCoupling(rotor_ids=("r3",), matrix_si=r_grand1)
    gamma3_rad = float(gr1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    gamma3_hz = gamma3_rad * (2.0 * math.pi)

    r_grand1_alt = _make_grand_resistance_si(1, scale=1.5)
    gr1_alt = GrandResistanceCoupling(rotor_ids=("r3",), matrix_si=r_grand1_alt)
    gamma3_hz_alt = float(gr1_alt.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) * (
        2.0 * math.pi
    )

    raw_prop = trapezoid_booked(
        rotor_world(
            [serial_pop(f"m{i}") for i in range(5)],
            [
                shaft("r0", "m0", (float(r_eff3[0, 0]), "rad_per_s"), 1, external_source=None),
                shaft("r1", "m1", (float(r_eff3[1, 1]), "rad_per_s"), 1, external_source=None),
                shaft("r2", "m2", (float(r_eff3[2, 2]), "rad_per_s"), 1, external_source=None),
                shaft("r3", "m3", (gamma3_hz, "Hz"), 1, external_source=None),
                shaft("r4", "m4", (gamma3_rad, "rad_per_s"), 1, external_source=None),
            ],
            [],
            end=0.008,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw_prop["model"]["temperature_K"] = 310.15
    raw_prop["execution"]["dt"] = 1e-3
    raw_prop["execution"]["jit"] = False
    raw_prop["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    raw_prop["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="g3",
            rotors=["r0", "r1", "r2"],
            resistance=dict(per="rad_per_s", matrix=r_eff3.tolist()),
        )
    ]
    spec_prop = parse_spec(raw_prop)

    # Partial coupled subset ("r0", "r1"), mixed coupled+uncoupled ("r0", "r3"), and multi-rotor
    # uncoupled ("r3", "r4") MUST be refused fail-closed in v1 (`live_session_invalid_propulsion`).
    gr_partial = GrandResistanceCoupling(
        rotor_ids=("r0", "r1"), matrix_si=_make_grand_resistance_si(2)
    )
    gr_mixed = GrandResistanceCoupling(
        rotor_ids=("r0", "r3"), matrix_si=_make_grand_resistance_si(2)
    )
    gr_unc2 = GrandResistanceCoupling(
        rotor_ids=("r3", "r4"), matrix_si=_make_grand_resistance_si(2)
    )
    for bad_prop in (
        "not_a_mapping",
        {"": gr3},
        {"b": "not_a_coupling"},
        {"b": gr_partial},
        {"b": gr_mixed},
        {"b": gr_unc2},
        {"b": GrandResistanceCoupling(rotor_ids=("r3",), matrix_si=r_grand1, coupling_id="g3")},
        {
            "b": GrandResistanceCoupling(
                rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3, coupling_id="no_such"
            )
        },
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_propulsion"):
            LiveMotorSession(spec_prop, propulsion=bad_prop)  # type: ignore[arg-type]

    # Perturbed GrandResistanceCoupling (1% off-diagonal) refused fail-closed.
    r_grand3_pert = r_grand3.copy()
    r_grand3_pert[6, 7] *= 1.01
    r_grand3_pert[7, 6] = r_grand3_pert[6, 7]
    gr3_pert = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3_pert, coupling_id="g3"
    )
    with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
        LiveMotorSession(spec_prop, propulsion={"body_coupled": gr3_pert})

    # Permuted rotor_ids order on GrandResistanceCoupling matches permuted physical block!
    perm_idx = [0, 1, 2, 3, 4, 5, 8, 6, 7]
    r_grand3_perm = r_grand3[np.ix_(perm_idx, perm_idx)]
    gr3_perm = GrandResistanceCoupling(
        rotor_ids=("r2", "r0", "r1"), matrix_si=r_grand3_perm, coupling_id="g3"
    )

    sess_p = LiveMotorSession(
        spec_prop,
        propulsion={"body_c": gr3_perm, "body_u": gr1},
    )
    # Non-field session refuses field-specific methods with `live_session_no_continuum_field` and
    # `live_ports=True` with `live_session_capability_unavailable`.
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_prop, live_ports=True)
    for field_call in (
        lambda: sess_p.field_readout(),
        lambda: sess_p.sample_field_at(),
        lambda: sess_p.map_port_positions({"p0": (0.0, 0.0, 0.0)}),
        lambda: sess_p.export_continuum_trajectories(),
    ):
        with pytest.raises(ConfigError, match="live_session_no_continuum_field"):
            field_call()

    # Adviser Amendment 2: inherited `set_rotor_controls` MUST refuse changing coupling_resistance
    # or drag without matching GrandResistanceCoupling, leaving state unchanged!
    before_p_ctrl = sess_p.current_controls
    with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
        sess_p.set_rotor_controls(coupling_resistance={"g3": r_eff3_alt})
    assert sess_p.current_controls == before_p_ctrl
    with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
        sess_p.set_rotor_controls(drag={"r3": gamma3_hz_alt})
    assert sess_p.current_controls == before_p_ctrl

    # Changing direction alone keeps R_phys identical -> admitted on set_rotor_controls!
    sess_p.set_rotor_controls(directions={"r0": -1})
    # Atomic set_controls updating BOTH coupling_resistance/drag AND matching
    # GrandResistanceCoupling succeeds!
    res_atomic = sess_p.set_controls(
        coupling_resistance={"g3": r_eff3_alt},
        drag={"r3": gamma3_hz_alt},
        propulsion={"body_c": gr3_alt, "body_u": gr1_alt},
    )
    assert res_atomic.rotors is not None and res_atomic.ports is None
    assert sess_p.propulsion_couplings["body_c"] == gr3_alt

    # Check propulsion_readout in body frame vs SO(3) lab frame + orientation refusals.
    pr_body = sess_p.propulsion_readout()
    assert pr_body["body_c"].frame == "body"
    assert pr_body["body_c"].total_viscous_power_pJ_s is not None
    assert pr_body["body_c"].total_viscous_power_pJ_s > 0.0
    ang = 0.7
    q_z = np.array(
        [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]]
    )
    pr_lab = sess_p.propulsion_readout(orientations={"body_c": q_z})
    assert pr_lab["body_c"].frame == "lab" and pr_lab["body_u"].frame == "body"
    np.testing.assert_allclose(
        pr_lab["body_c"].linear_velocity_m_per_s,
        q_z @ pr_body["body_c"].linear_velocity_m_per_s,
        rtol=1e-14,
        atol=0.0,
    )
    for bad_q in (
        "bad_map",
        {"unknown_body": q_z},
        {"body_c": np.diag([-1.0, 1.0, 1.0])},  # reflection det = -1
        {"body_c": np.eye(3) * 1.1},
        {"body_c": np.eye(2)},
        {"body_c": np.full((3, 3), float("nan"))},
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_orientation"):
            sess_p.propulsion_readout(orientations=bad_q)  # type: ignore[arg-type]

    # Explicit scope distinction: PropulsionMobilityCoupling is kinematic-only (no R_phys check).
    kin_map = PropulsionMobilityCoupling(
        rotor_ids=("r0", "r1", "r2"),
        linear_m_per_rad=((1e-8, 1e-8, 1e-8), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        angular_per_rad=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1e-3, 0.0, 0.0)),
        coupling_id="g3",
    )
    sess_p.set_propulsion_couplings({"kin_body": kin_map})
    # Mutating coupling_resistance on set_rotor_controls succeeds with PropulsionMobilityCoupling.
    sess_p.set_rotor_controls(coupling_resistance={"g3": r_eff3})
    assert sess_p.propulsion_readout()["kin_body"].total_viscous_power_pJ_s is None

    # 3. Adviser Amendment 2: Constant-turning circular-arc reference & pose-refinement test!
    # Free rotor under constant torque tau=4.0, drag=1.0 -> exact constant omega = 4.0 rad/s.
    # M_v = [v0/omega, 0, 0]^T, M_Omega = [0, 0, Omega0/omega]^T -> quarter circle Omega0*T = pi/2.
    T_arc = 0.016
    omega_const = 4.0
    v0_arc = 2.0e-5  # 20 um/s
    w0_arc = (0.5 * math.pi) / T_arc  # quarter-turn in T_arc seconds
    R_arc = v0_arc / w0_arc
    x_exact = np.array(
        [R_arc * math.sin(w0_arc * T_arc), R_arc * (1.0 - math.cos(w0_arc * T_arc)), 0.0]
    )

    raw_arc = rotor_world(
        [],
        [shaft("f0", None, (1.0, "rad_per_s"), 1, external_source="ext")],
        [dict(rotor_id="f0", torque=[{"time": 0.0, "torque_pN_nm": omega_const}])],
        end=T_arc,
    )
    raw_arc["execution"]["dt"] = 1e-3
    raw_arc["execution"]["jit"] = False
    spec_arc = parse_spec(raw_arc)
    arc_coupling = PropulsionMobilityCoupling(
        rotor_ids=("f0",),
        linear_m_per_rad=((v0_arc / omega_const,), (0.0,), (0.0,)),
        angular_per_rad=((0.0,), (0.0,), (w0_arc / omega_const,)),
    )

    from cells.execution import schedule as exec_schedule
    from cells.execution.state import Checkpoint

    def _rot_z(theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _host_advance_session(sess: LiveMotorSession, n_steps_adv: int):
        """Pure-NumPy host stepping (zero JAX compile/dispatch) keeping Checkpoint exact."""
        impl_h = sess._model
        st_h = impl_h.STATE_TYPE(*(np.asarray(v) for v in sess._checkpoint.state))
        p_h = sess._host_layout
        dt_h = sess.dt
        t0_h = sess.time
        st_start = st_h
        for s_i in range(n_steps_adv):
            t_cur = (sess.step_index + s_i) * dt_h
            ctrl_h = sess._build_control_row(t_cur)
            st_h, ok_h = impl_h.imex_step(st_h, dt_h, ctrl_h, p_h, xp=np)
            assert bool(ok_h)
        new_step = sess.step_index + n_steps_adv
        new_t = float(new_step) * dt_h
        sess._checkpoint = Checkpoint(
            st_h,
            sess._checkpoint.layout,
            new_t,
            new_step,
            exec_schedule.event_index(sess.spec, new_t),
        )
        dth = np.asarray(st_h.rotor_angle_rad, dtype=np.float64) - np.asarray(
            st_start.rotor_angle_rad, dtype=np.float64
        )
        omega_end = sess._instantaneous_omega(st_h, new_t)
        return sess._build_propulsion_states(
            omega_end, orientations=None, delta_theta_all=dth, dt_seg=new_t - t0_h
        )

    euler_errs: list[float] = []
    mid_errs: list[float] = []
    for n_seg in (4, 8, 16):
        steps_per_seg = 16 // n_seg
        dt_seg = T_arc / n_seg
        x_euler = np.zeros(3)
        x_mid = np.zeros(3)
        q_cur = np.eye(3)
        body_sum = np.zeros(3)
        with LiveMotorSession(spec_arc, propulsion={"swimmer": arc_coupling}) as s_arc:
            for _ in range(n_seg):
                # Instantaneous lab velocity at start of segment using
                # propulsion_readout(orientations=...)
                pr_k = s_arc.propulsion_readout(orientations={"swimmer": q_cur})["swimmer"]
                seg_prop = _host_advance_session(s_arc, steps_per_seg)
                bp = seg_prop["swimmer"]
                assert bp.frame == "body"
                assert bp.body_frame_integrated_displacement_m is not None
                assert bp.body_frame_integrated_rotation_rad is not None
                ds_b = bp.body_frame_integrated_displacement_m
                dth_b = bp.body_frame_integrated_rotation_rad
                body_sum += ds_b
                # 1st-order Euler using lab velocity at segment start
                x_euler = x_euler + pr_k.linear_velocity_m_per_s * dt_seg
                # 2nd-order midpoint Lie-group update using exact body-frame integrals
                q_mid = q_cur @ _rot_z(0.5 * float(dth_b[2]))
                x_mid = x_mid + q_mid @ ds_b
                q_cur = q_cur @ _rot_z(float(dth_b[2]))
        # Body-frame velocity integral (v0*T, 0, 0) MUST differ decisively from lab chord (R, R, 0)!
        np.testing.assert_allclose(body_sum, [v0_arc * T_arc, 0.0, 0.0], rtol=1e-13, atol=1e-20)
        assert float(np.linalg.norm(body_sum - x_exact)) > 0.5 * R_arc
        euler_errs.append(float(np.linalg.norm(x_euler - x_exact)))
        mid_errs.append(float(np.linalg.norm(x_mid - x_exact)))
    # Verify 1st-order Euler (~2x per halving) and 2nd-order midpoint (~4x per halving) refinement!
    assert euler_errs[0] / euler_errs[1] > 1.8 and euler_errs[1] / euler_errs[2] > 1.8
    assert mid_errs[0] / mid_errs[1] > 3.9 and mid_errs[1] / mid_errs[2] > 3.9
    assert mid_errs[-1] < 1e-3 * R_arc

    # 4. Continuum moving-port host tests: boundaries, prescribed-prefix preservation (Adviser
    #    Amendment 1), exact neutral sample_field_at (Adviser Amendment 2), and all refusals.
    def _field_host_raw(
        *,
        overlap_mode: str = cfe.OVERLAP_PARTITIONED,
        k_exch: int = 4,
        end: float = 0.024,
        n_ports: int = 2,
        x_bc: str = "neumann",
        trajectories: dict | None = None,
    ):
        raw = copy.deepcopy(raw_arc)
        raw["experiment"]["end_time"] = end
        raw["experiment"]["observation_times"] = [0.0, end]
        raw["execution"]["max_steps"] = 64
        raw["model"]["species"].append(dict(id="S", valence=0, standard_mu_RT=0.0))
        for nd in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
            nd["initial_amount_fmol"]["S"] = 2.0 * nd["volume_pL"]
        raw["model"]["membranes"][0]["permeability_m_per_s"]["S"] = 0.0
        raw["execution"]["material_balance_atol_fmol"]["S"] = 1e-10

        v_vox = 1.0  # 10 um cube = 1 pL
        init_pos = [
            [10e-6, 15e-6, 5e-6],
            [50e-6, 15e-6, 5e-6],
        ][:n_ports]
        ports = []
        for p_i in range(n_ports):
            oid = f"port_{p_i}"
            mid = f"membrane_port_{p_i}"
            # Linear gradient 1.0 + 2.0 * x / 100e-6 -> evaluate initial concentration at pos0
            c_init = 1.0 + 2.0 * (init_pos[p_i][0] / 100e-6)
            # Note: with trilinear on uniform/linear gradient, use exact sample below after grid
            # build.
            raw["model"]["extracellular"].append(
                dict(
                    id=oid,
                    volume_pL=v_vox,
                    initial_amount_fmol={
                        s["id"]: (c_init if s["id"] == "S" else 1.0)
                        for s in raw["model"]["species"]
                    },
                    fixed_charge_equivalent_fmol=-sum(
                        s["valence"] * 1.0 for s in raw["model"]["species"]
                    ),
                    initial_charge_C=0.0,
                    reservoir=False,
                    boundary_potential_V=0.0,
                )
            )
            raw["model"]["membranes"].append(
                dict(
                    id=mid,
                    inside="cell_0",
                    outside=oid,
                    area_m2=raw["model"]["membranes"][0]["area_m2"],
                    capacitance_F=raw["model"]["membranes"][0]["capacitance_F"],
                    permeability_m_per_s={s["id"]: 0.0 for s in raw["model"]["species"]},
                    law="cells.route.constant_field@1",
                    pump=None,
                    calcium_pump=None,
                )
            )
            raw["experiment"]["membrane_controls"].append(
                dict(membrane_id=mid, schedule=[{"time": 0.0, "availability": 1.0}])
            )
            ports.append(
                {
                    "id": f"p{p_i}",
                    "outside_node": oid,
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": k_exch,
                    "initial_position_m": init_pos[p_i],
                }
            )
        raw["execution"]["extracellular_capacity"] = 1 + n_ports
        raw["execution"]["membrane_capacity"] = 1 + n_ports
        raw = cs.frozen_definition(raw)
        x_low_bc = (
            {"kind": "dirichlet", "concentration_mM": {"S": 1.0}}
            if x_bc == "dirichlet"
            else {"kind": "neumann"}
        )
        x_high_bc = (
            {"kind": "dirichlet", "concentration_mM": {"S": 3.0}}
            if x_bc == "dirichlet"
            else {"kind": "neumann"}
        )
        grid_shape = [10, 4, 1]
        low_m = [0.0, 0.0, 0.0]
        spacing_m = [10e-6, 10e-6, 10e-6]
        # Build explicit 3D linear-in-x grid so initial sample matches exactly.
        nx, ny, nz = grid_shape
        xs = (np.arange(nx) + 0.5) * spacing_m[0]
        c_arr = np.broadcast_to(
            (1.0 + 2.0 * xs / (nx * spacing_m[0]))[None, None, :], (nz, ny, nx)
        ).copy()
        idx0, w0 = cg.compute_stencils(
            np.asarray(init_pos, dtype=np.float64),
            np.asarray(low_m, dtype=np.float64),
            np.asarray(spacing_m, dtype=np.float64),
            (nx, ny, nz),
            np.asarray([False, True, False]),
            np.full(n_ports, cg.FOOTPRINT_TRILINEAR, dtype=np.int64),
            np.zeros(n_ports, dtype=np.float64),
            8,
            xp=np,
        )
        c0_samp = cg.sample_ports(c_arr[None, ...] * v_vox, idx0, w0, xp=np)[0] / v_vox
        for p_i in range(n_ports):
            raw["model"]["extracellular"][1 + p_i]["initial_amount_fmol"]["S"] = (
                float(c0_samp[p_i]) * v_vox
            )
        raw["model"]["operators"].append(
            {
                "law": cfe.LAW_ID,
                "overlap_mode": overlap_mode,
                "grid": {
                    "shape": grid_shape,
                    "low_m": low_m,
                    "spacing_m": spacing_m,
                    "boundaries": {
                        "x_low": x_low_bc,
                        "x_high": x_high_bc,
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
                        "initial": {"form": "explicit_array", "concentration_mM": c_arr.tolist()},
                        "catalogue": None,
                        "evidence": None,
                    }
                ],
                "ports": ports,
            }
        )
        raw["experiment"][cfe.TRAJECTORIES_KEY] = {} if trajectories is None else trajectories
        return raw

    spec_f2 = parse_spec(_field_host_raw(overlap_mode=cfe.OVERLAP_PARTITIONED, k_exch=4, n_ports=2))
    sess_f2 = LiveMotorSession(spec_f2)
    assert sess_f2.has_continuum_field and sess_f2.capabilities["ports"] is True
    assert sess_f2.port_ids == ("p0", "p1") and sess_f2.exchange_interval_steps == 4

    # 4a. Boundary mapping exactness (periodic half-open + cancellation-free wall-distance reflect
    #     + clamp + strict + dirichlet grid_reflect + velocity sign flips).
    L_x, L_y = 100e-6, 40e-6
    for y_raw in (0.0, 0.5 * L_y, L_y, -1e-20, -1e-6, 2.25 * L_y, -2.25 * L_y):
        mp = sess_f2.map_port_positions({"p0": (50e-6, y_raw, 5e-6)}, boundary_mode="grid_reflect")
        ym = mp.positions_m["p0"][1]
        wy = mp.wrap_counts["p0"][1]
        assert 0.0 <= ym < L_y
        assert abs((ym + wy * L_y) - y_raw) <= 2e-15 * max(L_y, abs(y_raw))

    for x_raw, exp_x, exp_rc, exp_sgn in (
        (0.0, 0.0, 0, 1),
        (L_x, L_x, 0, 1),
        (-1e-20, 1e-20, 1, -1),
        (L_x + 1e-20, L_x, 1, -1),
        (1.2 * L_x, 0.8 * L_x, 1, -1),
        (-0.2 * L_x, 0.2 * L_x, 1, -1),
        (2.3 * L_x, 0.3 * L_x, 2, 1),
        (-1.3 * L_x, 0.7 * L_x, 2, 1),
    ):
        mp = sess_f2.map_port_positions(
            {"p0": (x_raw, 15e-6, 5e-6)},
            velocities={"p0": (2.0e-5, -1.0e-5, 0.5e-5)},
            boundary_mode="grid_reflect",
        )
        assert abs(mp.positions_m["p0"][0] - exp_x) <= 1e-18
        assert mp.reflection_counts["p0"][0] == exp_rc
        assert mp.velocity_signs["p0"][0] == exp_sgn
        assert mp.velocities_m_per_s is not None
        assert mp.velocities_m_per_s["p0"][0] == pytest.approx(exp_sgn * 2.0e-5, rel=1e-15)
        assert not mp.positions_array_m.flags.writeable
        assert (
            mp.velocities_array_m_per_s is not None
            and not mp.velocities_array_m_per_s.flags.writeable
        )

    # Wall margin reflection & clamp mode.
    mp_m = sess_f2.map_port_positions(
        {"p0": (1e-6, 15e-6, 5e-6)},
        boundary_mode=("reflect", "periodic", "clamp"),
        wall_margin_m=(5e-6, 0.0, 2e-6),
    )
    assert mp_m.positions_m["p0"][0] == pytest.approx(9e-6, rel=1e-15)
    assert mp_m.reflection_counts["p0"] == (1, 0, 0)
    mp_cl = sess_f2.map_port_positions(
        {"p0": (-5e-6, 15e-6, 20e-6)},
        velocities={"p0": (-1e-5, 1e-5, 1e-5)},
        boundary_mode=("clamp", "periodic", "clamp"),
    )
    assert mp_cl.positions_m["p0"][0] == 0.0 and mp_cl.positions_m["p0"][2] == 10e-6
    assert mp_cl.clamped["p0"] == (True, False, True)
    assert mp_cl.velocity_signs["p0"] == (0, 1, 0)
    assert mp_cl.velocities_m_per_s["p0"] == (0.0, 1e-5, 0.0)

    # Dirichlet axial face also uses grid_reflect cleanly.
    spec_dir = parse_spec(_field_host_raw(x_bc="dirichlet", n_ports=1))
    sess_dir = LiveMotorSession(spec_dir)
    mp_dir = sess_dir.map_port_positions({"p0": (-5e-6, 45e-6, 5e-6)}, boundary_mode="grid_reflect")
    assert mp_dir.positions_m["p0"][0] == pytest.approx(5e-6, rel=1e-15)
    assert mp_dir.positions_m["p0"][1] == pytest.approx(5e-6, rel=1e-15)
    assert mp_dir.wrap_counts["p0"][1] == 1 and mp_dir.reflection_counts["p0"][0] == 1

    # Boundary mismatch & strict out-of-bounds refusals.
    for bad_mode, bad_margin in (
        ("unknown_mode", (0.0, 0.0, 0.0)),
        (("periodic", "periodic", "reflect"), (0.0, 0.0, 0.0)),  # periodic on neumann x
        (("reflect", "reflect", "reflect"), (0.0, 0.0, 0.0)),  # reflect on periodic y
        (("reflect", "clamp", "reflect"), (0.0, 0.0, 0.0)),  # clamp on periodic y
        ("grid_reflect", (-1e-6, 0.0, 0.0)),
        ("grid_reflect", (0.0, 1e-6, 0.0)),  # nonzero margin on periodic y
        ("grid_reflect", (50e-6, 0.0, 0.0)),  # 2*margin >= span
        (("strict", "strict"), (0.0, 0.0, 0.0)),
    ):
        with pytest.raises(ConfigError, match="live_session_boundary_rule_mismatch"):
            sess_f2.map_port_positions(
                {"p0": (10e-6, 15e-6, 5e-6)}, boundary_mode=bad_mode, wall_margin_m=bad_margin
            )
    with pytest.raises(ConfigError, match="live_session_port_out_of_bounds"):
        sess_f2.map_port_positions({"p0": (-1e-6, 15e-6, 5e-6)}, boundary_mode="strict")
    # Extreme finite inputs overflow reduction ratio -> fail-closed ConfigError (not OverflowError).
    for ext_pos in ((1e305, 15e-6, 5e-6), (-1e305, 15e-6, 5e-6), (10e-6, 1e305, 5e-6)):
        with pytest.raises(ConfigError, match="live_session_invalid_port_position"):
            sess_f2.map_port_positions({"p0": ext_pos}, boundary_mode="grid_reflect")

    # 4b. Adviser Amendment 2: Exact neutral sample_field_at() bit-for-bit parity with
    #     continuum_field_exchange.py:1756-1765 on overlapping Phase 2a footprints (sigma_p < 1)!
    overlap_pos = {"p0": (25e-6, 15e-6, 5e-6), "p1": (27e-6, 15e-6, 5e-6)}
    samp_ov = sess_f2.sample_field_at(overlap_pos)
    assert np.all(samp_ov.stage_volume_scale < 1.0)
    p_f2 = sess_f2._host_layout
    grid_f2 = np.asarray(sess_f2.checkpoint.state.field_amount_fmol, dtype=np.float64)
    idx_ref, w_ref = cg.compute_stencils(
        np.asarray([[25e-6, 15e-6, 5e-6], [27e-6, 15e-6, 5e-6]], dtype=np.float64),
        p_f2.field_low_m,
        p_f2.field_spacing_m,
        (10, 4, 1),
        p_f2.field_periodic_xyz,
        p_f2.field_port_footprint_kind,
        p_f2.field_port_gaussian_sigma_m,
        8,
        xp=np,
    )
    sig_ref, _ = cg.compute_overlap_partitions(idx_ref, w_ref, 40, xp=np)
    n_in_ref = cg.sample_ports_partitioned(grid_f2, idx_ref, w_ref, sig_ref, xp=np)
    c_ref = n_in_ref / (sig_ref[None, :] * p_f2.field_voxel_volume_pL)
    assert samp_ov.staged_amount_fmol.tobytes() == n_in_ref.tobytes()
    assert samp_ov.sampled_concentration_mM.tobytes() == c_ref.tobytes()
    assert samp_ov.stage_volume_scale.tobytes() == sig_ref.tobytes()
    assert not samp_ov.sampled_concentration_mM.flags.writeable

    # 4c. Timing refusals, disjoint overlap refusal, strong exception guarantee on set_controls.
    def _sim_ckpt(ckpt, step_k: int, *, with_event_spec=None):
        st_k = ckpt.state._replace(field_step_count=np.array([step_k], dtype=np.int64))
        t_k = step_k * 1e-3
        kw = {"time": t_k, "step_index": step_k, "state": st_k}
        if with_event_spec is not None:
            kw["event_index"] = exec_schedule.event_index(with_event_spec, t_k)
        return dataclasses.replace(ckpt, **kw)

    with pytest.raises(ConfigError, match="live_session_initial_port_position_immutable"):
        sess_f2.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})
    # Simulate advancing to step 1 (mid-interval for K_exch=4) -> mid-exchange refusal.
    sess_f2._checkpoint = _sim_ckpt(sess_f2._checkpoint, 1)
    with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
        sess_f2.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})

    # Simulate step 4 (valid exchange boundary) -> test invalid positions & atomic rollback!
    sess_f2._checkpoint = _sim_ckpt(sess_f2._checkpoint, 4)
    for bad_pos in (
        {},
        {"unknown_p": (10e-6, 15e-6, 5e-6)},
        {"p0": (10e-6, 15e-6)},
        {"p0": (True, 15e-6, 5e-6)},
        {"p0": (float("nan"), 15e-6, 5e-6)},
        np.zeros((3, 3)),
        "not_positions",
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_port_position"):
            sess_f2.set_port_positions(bad_pos)  # type: ignore[arg-type]

    # Strong exception guarantee on atomic set_controls: valid rotor + OOB port -> BOTH unchanged!
    before_rot = sess_f2.current_controls
    before_port = sess_f2.current_port_positions
    with pytest.raises(ConfigError, match="live_session_port_out_of_bounds"):
        sess_f2.set_controls(
            drag={"f0": 2.0},
            port_positions={"p0": (-5e-6, 15e-6, 5e-6)},
            boundary_mode="strict",
        )
    assert sess_f2.current_controls == before_rot and sess_f2.current_port_positions == before_port
    # Invalid rotor + valid port -> BOTH unchanged!
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_f2.set_controls(
            drag={"f0": -1.0},
            port_positions={"p0": (20e-6, 15e-6, 5e-6)},
        )
    assert sess_f2.current_controls == before_rot and sess_f2.current_port_positions == before_port
    with pytest.raises(ConfigError, match="live_session_empty_control_update"):
        sess_f2.set_controls()

    # Same-step partial-dict set_port_positions preserves omitted port's wrap/reflection/clamped
    # counters (and replaces ONLY explicitly re-supplied ports at that step).
    snap_p0 = sess_f2.set_port_positions(
        {"p0": (-5e-6, 45e-6, 20e-6)},
        boundary_mode=("reflect", "periodic", "clamp"),
    )
    assert snap_p0.wrap_increments["p0"] == (0, 1, 0)
    assert snap_p0.reflection_increments["p0"] == (1, 0, 0)
    assert snap_p0.clamped_axes["p0"] == (False, False, True)
    assert sess_f2.cumulative_port_wraps["p0"] == (0, 1, 0)
    assert sess_f2.cumulative_port_reflections["p0"] == (1, 0, 0)
    snap_p1 = sess_f2.set_port_positions(
        {"p1": (105e-6, 85e-6, 5e-6)},
        boundary_mode="grid_reflect",
    )
    assert snap_p1.wrap_increments["p0"] == (0, 1, 0)
    assert snap_p1.reflection_increments["p0"] == (1, 0, 0)
    assert snap_p1.clamped_axes["p0"] == (False, False, True)
    assert snap_p1.wrap_increments["p1"] == (0, 2, 0)
    assert snap_p1.reflection_increments["p1"] == (1, 0, 0)
    assert sess_f2.cumulative_port_wraps == {"p0": (0, 1, 0), "p1": (0, 2, 0)}
    assert sess_f2.cumulative_port_reflections == {"p0": (1, 0, 0), "p1": (1, 0, 0)}
    # Explicitly re-updating p0 at the same step replaces p0's increment while preserving p1's!
    snap_p0_replace = sess_f2.set_port_positions(
        {"p0": (12e-6, 15e-6, 5e-6)},
        boundary_mode="strict",
    )
    assert snap_p0_replace.wrap_increments["p0"] == (0, 0, 0)
    assert snap_p0_replace.reflection_increments["p0"] == (0, 0, 0)
    assert snap_p0_replace.clamped_axes["p0"] == (False, False, False)
    assert snap_p0_replace.wrap_increments["p1"] == (0, 2, 0)
    assert snap_p0_replace.reflection_increments["p1"] == (1, 0, 0)
    assert sess_f2.cumulative_port_wraps == {"p0": (0, 0, 0), "p1": (0, 2, 0)}
    assert sess_f2.cumulative_port_reflections == {"p0": (0, 0, 0), "p1": (1, 0, 0)}

    # Phase 1 disjoint_only refuses overlapping ports fail-closed
    # (`live_session_overlapping_ports_disjoint_mode`).
    spec_disj = parse_spec(_field_host_raw(overlap_mode=cfe.OVERLAP_DISJOINT, k_exch=4, n_ports=2))
    sess_disj = LiveMotorSession(spec_disj)
    sess_disj._checkpoint = _sim_ckpt(sess_disj._checkpoint, 4)
    with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
        sess_disj.set_port_positions(overlap_pos)
    with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
        sess_disj.sample_field_at(overlap_pos)

    # Future prescribed trajectory: live_ports="auto" -> False; live_ports=True -> refused.
    raw_presc = _field_host_raw(
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        k_exch=4,
        end=0.024,
        n_ports=1,
        trajectories={
            "p0": [
                {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
                {"time": 0.008, "position_m": [50e-6, 15e-6, 5e-6]},
            ]
        },
    )
    spec_presc = parse_spec(raw_presc)
    with pytest.raises(ConfigError, match="live_session_future_port_trajectory"):
        LiveMotorSession(spec_presc, live_ports=True)
    sess_presc = LiveMotorSession(spec_presc)
    assert sess_presc.capabilities["ports"] is False
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_presc.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})

    # 4d. Adviser Amendment 1 (Host): Prescribed prefix (K_exch=4, step 0->10e-6, step 8->50e-6)
    #     loaded at step 9 -> live updates at step 12 & step 20; step 4 MUST stay 30e-6 (0.5)!
    #     Also test boundary-override at step 8 and synthetic hold is_position_change=False!
    #     (Full compiled stepping + save/load snapshot + 0-ULP replay runs in Tier 3.)
    ckpt_9 = _sim_ckpt(sess_presc.checkpoint, 9, with_event_spec=sess_presc.spec)
    sess_res9 = LiveMotorSession(spec_presc, checkpoint=ckpt_9)
    assert sess_res9.capabilities["ports"] is True  # max wp time 0.008 <= 9*dt
    sess_res9._checkpoint = _sim_ckpt(sess_res9._checkpoint, 12)
    sess_res9.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})
    sess_res9._checkpoint = _sim_ckpt(sess_res9._checkpoint, 20)
    sess_res9.set_port_positions({"p0": (80e-6, 15e-6, 5e-6)})
    traj_exp = sess_res9.export_continuum_trajectories()
    json.dumps(traj_exp)
    # Step 0->10e-6, step 8->50e-6 preserved verbatim, hold step 11->50e-6, step 12->20e-6,
    # hold step 19->20e-6, step 20->80e-6 (zero-velocity hold at every live exchange start!).
    assert [pt["time"] for pt in traj_exp["p0"]] == [
        0.0,
        0.008,
        11 * 1e-3,
        12 * 1e-3,
        19 * 1e-3,
        20 * 1e-3,
    ]
    replay_p = sess_res9.export_replay_spec(end_time=0.024, exact_grid=True)
    _, _, sched_p = next(
        (op, d, sc) for op, d, sc in cs.entries(replay_p) if op.LAW_ID == cfe.LAW_ID
    )
    # Exact apply_event evaluation at every exchange start 0, 4, 8, 12, 16, 20:
    expected_x = {0: 10e-6, 4: 30e-6, 8: 50e-6, 12: 20e-6, 16: 20e-6, 20: 80e-6}
    for st_k, x_exp in expected_x.items():
        t_k = float(st_k) * 1e-3
        t0, p0, vel = cfe._segment_at(sched_p.resolved[0], t_k)
        pos_eval = p0[0] + (t_k - t0) * vel[0]
        assert pos_eval == pytest.approx(x_exp, rel=0.0, abs=1e-20), (st_k, pos_eval, x_exp)
        if st_k >= 8:
            assert vel == (0.0, 0.0, 0.0)

    # Synthetic hold waypoints on reload are distinguished via is_position_change=False!
    from cells.execution import live_session as ls_mod

    _, _, hist_re = ls_mod._reconstruct_prefix_and_port_history(
        sess_res9._field_decl, sched_p, 1e-3
    )
    by_step = {h.step_index: h for h in hist_re}
    assert by_step[0].is_position_change is True
    assert by_step[8].is_position_change is True
    assert by_step[11].is_position_change is False  # synthetic hold cleanly distinguished!
    assert by_step[12].is_position_change is True
    assert by_step[19].is_position_change is False  # synthetic hold cleanly distinguished!
    assert by_step[20].is_position_change is True

    # Boundary-override at step 8 on prescribed prefix [(0, 10e-6), (8, 50e-6)] preserves step 4 =
    # 30e-6!
    ckpt_8 = _sim_ckpt(sess_presc.checkpoint, 8, with_event_spec=sess_presc.spec)
    sess_ov8 = LiveMotorSession(spec_presc, checkpoint=ckpt_8)
    sess_ov8.set_port_positions({"p0": (25e-6, 15e-6, 5e-6)})
    traj_ov8 = sess_ov8.export_continuum_trajectories()
    assert [pt["time"] for pt in traj_ov8["p0"]] == [0.0, 4 * 1e-3, 7 * 1e-3, 8 * 1e-3]
    assert traj_ov8["p0"][1]["position_m"][0] == pytest.approx(30e-6, rel=0.0, abs=1e-20)
    assert traj_ov8["p0"][2]["position_m"][0] == pytest.approx(30e-6, rel=0.0, abs=1e-20)
    assert traj_ov8["p0"][3]["position_m"][0] == pytest.approx(25e-6, rel=0.0, abs=1e-20)

    # Multi-interval boundary-override at step 16 on [(0, 10e-6), (16, 90e-6)] emits hold waypoints
    # at step_s + k_exch - 1 (7, 11, 15) after every materialized historical anchor (4, 8, 12).
    raw_presc16 = _field_host_raw(
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        k_exch=4,
        end=0.024,
        n_ports=1,
        trajectories={
            "p0": [
                {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
                {"time": 0.016, "position_m": [90e-6, 15e-6, 5e-6]},
            ]
        },
    )
    spec_presc16 = parse_spec(raw_presc16)
    sess_p16_base = LiveMotorSession(spec_presc16)
    ckpt_16 = _sim_ckpt(sess_p16_base.checkpoint, 16, with_event_spec=sess_p16_base.spec)
    sess_ov16 = LiveMotorSession(spec_presc16, checkpoint=ckpt_16)
    sess_ov16.set_port_positions({"p0": (25e-6, 15e-6, 5e-6)})
    traj_ov16 = sess_ov16.export_continuum_trajectories()
    assert [pt["time"] for pt in traj_ov16["p0"]] == [
        0.0,
        4 * 1e-3,
        7 * 1e-3,
        8 * 1e-3,
        11 * 1e-3,
        12 * 1e-3,
        15 * 1e-3,
        16 * 1e-3,
    ]
    assert traj_ov16["p0"][1]["position_m"][0] == pytest.approx(30e-6, rel=1e-15, abs=0.0)
    assert traj_ov16["p0"][2]["position_m"] == traj_ov16["p0"][1]["position_m"]
    assert traj_ov16["p0"][3]["position_m"][0] == pytest.approx(50e-6, rel=1e-15, abs=0.0)
    assert traj_ov16["p0"][4]["position_m"] == traj_ov16["p0"][3]["position_m"]
    assert traj_ov16["p0"][5]["position_m"][0] == pytest.approx(70e-6, rel=1e-15, abs=0.0)
    assert traj_ov16["p0"][6]["position_m"] == traj_ov16["p0"][5]["position_m"]
    assert traj_ov16["p0"][7]["position_m"][0] == pytest.approx(25e-6, rel=0.0, abs=0.0)

    # Closed-session guards on all new FR-88 methods.
    sess_f2.close()
    for closed_fn in (
        lambda: sess_f2.set_port_positions({"p0": (10e-6, 15e-6, 5e-6)}),
        lambda: sess_f2.set_controls(drag={"f0": 1.0}),
        lambda: sess_f2.set_propulsion_couplings({}),
        lambda: sess_f2.map_port_positions({"p0": (10e-6, 15e-6, 5e-6)}),
        lambda: sess_f2.field_readout(),
        lambda: sess_f2.sample_field_at(),
        lambda: sess_f2.extents_readout(),
        lambda: sess_f2.propulsion_readout(),
    ):
        with pytest.raises(ConfigError, match="live_session_closed"):
            closed_fn()


def test_host_observe_single_evaluate_empty_fastpath_and_coupled_fixed_point(monkeypatch):
    """Item 5 #1 and #2 (host-only, ~0.2 s):
    - overdamped_rotor.solve_coupled breaks early only at exact IEEE-754 bitwise fixed point,
      matching an unbroken 24-iteration loop to 0 ULP on every CoupledRoot field;
    - surface_pump_v3.observe_history invokes transporter._evaluate once (not twice) per row,
      reusing it bitwise and never returning stale values if an input array is mutated in place;
    - empty-window observe_history returns exact (0, *shape)/dtype Observations from the cached
      schema without invoking transporter._evaluate."""
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.mechanics import overdamped_rotor as rotor_law

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_mat = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    pops5 = [
        dict(
            id=f"m{i}",
            host="membrane_0",
            law=ion_rotary_serial.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=3.612854493341793e-5,
            roles={"ion": "X"},
            parameters={
                "steps_per_turn": 60,
                "intermediate_energy_kT": 3.200827785449053,
                "inhibition_k_mM": 6.705810166865249e-4,
            },
            held_rows=[],
            one_way=True,
        )
        for i in range(5)
    ]
    rotors5 = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1) for i in range(5)]
    raw5 = rotor_world(
        pops5,
        rotors5,
        [torque("r0", (0.0, -308.734553))],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw5["model"]["temperature_K"] = 310.15
    raw5["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_mat),
        )
    ]
    spec5 = parse_spec(raw5)
    _, state5, p5, ctrl5 = start(spec5)
    impl5 = get_model(spec5.model)

    # 1. Host solve_coupled bitwise parity against forced 24-iteration _loop (both early-break and
    #    general asymmetric drives).
    r_tilde = np.asarray(r_mat, dtype=np.float64)
    active = np.ones(5, dtype=bool)
    eval_calls = 0

    def motor(w):
        nonlocal eval_calls
        eval_calls += 1
        plus = np.exp(-0.5 * w)
        minus = np.exp(0.5 * w - 1.2)
        return plus, minus, plus - minus, 0.5 * (plus + minus)

    def ref_24(w0_vec):
        w_ref = np.zeros(5, dtype=np.float64)
        eye = np.eye(5, dtype=np.float64)
        for _ in range(rotor_law.COUPLED_NEWTON_STEPS):
            _, _, j_net, d_neg = motor(w_ref)
            f = w_ref - w0_vec - r_tilde @ j_net
            jac = eye + r_tilde * d_neg[None, :]
            dw = -np.linalg.solve(jac, f)
            max_dw = np.max(np.abs(dw))
            if max_dw > rotor_law.COUPLED_MAX_STEP:
                dw = dw * (rotor_law.COUPLED_MAX_STEP / max_dw)
            f_norm = np.sum(f * f)
            best_w, best_norm = w_ref, f_norm
            for alpha in (0.0625, 0.125, 0.25, 0.5, 1.0):
                cand = w_ref + alpha * dw
                _, _, jc, _ = motor(cand)
                fc = cand - w0_vec - r_tilde @ jc
                cn = np.sum(fc * fc)
                if np.all(np.isfinite(cand)) and np.isfinite(cn) and cn <= f_norm:
                    best_w, best_norm = cand, cn
            w_ref = best_w if best_norm <= f_norm else w_ref
        p_ref, m_ref, j_ref, d_ref = motor(w_ref)
        return rotor_law.CoupledRoot(
            j_ref, w_ref, p_ref, m_ref, d_ref, w_ref - w0_vec - r_tilde @ j_ref, r_tilde
        )

    saw_early_break = False
    for w0_vec in (
        np.zeros(5, dtype=np.float64),
        np.array([0.5, -0.2, 0.1, -0.3, 0.4], dtype=np.float64),
    ):
        eval_calls = 0
        got_root = rotor_law.solve_coupled(motor, w0_vec, r_tilde, np.zeros(5), active, xp=np)
        if eval_calls < rotor_law.COUPLED_NEWTON_STEPS * 6 + 1:
            saw_early_break = True
        for a, b in zip(got_root, ref_24(w0_vec), strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert saw_early_break

    # 2. Single transporter._evaluate per observed row + empty-window fast-path.
    t1 = np.array([0.0], dtype=np.float64)
    hist1 = impl5.STATE_TYPE(*(np.asarray(v)[None] for v in state5))
    orig_eval = transporter._evaluate
    calls = 0

    def counted_eval(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_eval(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(transporter, "_evaluate", counted_eval)
        obs1 = impl5.observe_history(t1, hist1, p5, t1, spec5)
        assert calls == 1
        calls = 0
        obs0 = impl5.observe_history(t1, hist1, p5, np.array([], dtype=np.float64), spec5)
        assert calls == 0
    for k, v1 in vars(obs1).items():
        v0 = getattr(obs0, k)
        assert v0.shape == (0, *v1.shape[1:]) and v0.dtype == v1.dtype

    # Round 2 regression: explicit non-float64 controls must NOT pollute the empty-window schema
    # cache.
    from cells.models import surface_pump_v3 as v3_mod

    v3_mod._EMPTY_OBS_SCHEMA_CACHE.clear()
    int_ctrl = type(ctrl5)(*(np.asarray(v, dtype=np.int64)[None] for v in ctrl5))
    obs_int = impl5.observe_history(t1, hist1, p5, t1, spec5, controls=int_ctrl)
    assert obs_int.membrane_availability.dtype == np.int64
    obs0_after = impl5.observe_history(t1, hist1, p5, np.array([], dtype=np.float64), spec5)
    assert obs0_after.membrane_availability.dtype == np.float64
    for k, v1 in vars(obs1).items():
        assert getattr(obs0_after, k).dtype == v1.dtype

    # 3. Direct uncached transporter.readouts matches observe_history bitwise & detects edits.
    volts = np.array(
        [float(obs1.cell_potential_V[0, 0]), float(obs1.extracellular_potential_V[0, 0])]
    )
    transporter._HOST_EVAL_LOCAL.last = None
    direct_cols = transporter.readouts(state5, state5, volts, ctrl5, p5, xp=np)
    assert direct_cols[-2].tobytes() == obs1.rotor_speed_rad_s[0].tobytes()
    assert direct_cols[-1].tobytes() == obs1.rotor_population_torque_pN_nm[0].tobytes()
    # Mutating potentials in-place after rates() must miss the host eval cache.
    volts_mut = volts.copy()
    transporter.rates(state5, volts_mut, ctrl5, p5, xp=np)
    volts_mut[0] -= 0.05
    after_mut = transporter.readouts(state5, state5, volts_mut, ctrl5, p5, xp=np)
    transporter._HOST_EVAL_LOCAL.last = None
    fresh_mut = transporter.readouts(state5, state5, volts_mut, ctrl5, p5, xp=np)
    for a, b in zip(after_mut, fresh_mut, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert after_mut[-2].tobytes() != direct_cols[-2].tobytes()
    # Finding 14 regression: mutating returned cycle_count derivative in place must NOT alias
    # _HOST_EVAL_LOCAL or corrupt the next independent host readout.
    transporter._HOST_EVAL_LOCAL.last = None
    kr5 = transporter.rates(state5, volts, ctrl5, p5, xp=np)
    assert not transporter._HOST_EVAL_LOCAL.last[1].j.flags.writeable
    kr5.derivatives["cycle_count"] *= 2.0
    after_deriv_mut = transporter.readouts(state5, state5, volts, ctrl5, p5, xp=np)
    for a, b in zip(after_deriv_mut, direct_cols, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_live_session_padded_dev_input_cache_and_vectorized_segment_times():
    """LiveMotorSession Phase 2 prep caches match uncached _build_controls_batch + np.pad bit
    for bit across padded/full chunks, single/multi-regime intervals, unchanged/updated overlays,
    and vectorized _segment_times (no XLA rollout compile)."""
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.laws.cycles import ion_rotary_serial

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_mat = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    r_mat2 = [[1.5 * r_diag if i == j else 0.5 * r_off for j in range(5)] for i in range(5)]
    pops5 = [
        dict(
            id=f"m{i}",
            host="membrane_0",
            law=ion_rotary_serial.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=3.612854493341793e-5,
            roles={"ion": "X"},
            parameters={
                "steps_per_turn": 60,
                "intermediate_energy_kT": 3.200827785449053,
                "inhibition_k_mM": 6.705810166865249e-4,
            },
            held_rows=[],
            one_way=True,
        )
        for i in range(5)
    ]
    rotors5 = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1) for i in range(5)]
    raw = rotor_world(
        pops5,
        rotors5,
        [torque("r0", (0.0, 0.0))],
        end=0.01,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw["model"]["temperature_K"] = 310.15
    raw["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_mat),
        )
    ]
    raw["experiment"]["membrane_controls"][0]["schedule"].append(
        {"time": 0.005, "availability": 0.5}
    )
    spec = parse_spec(raw)
    dt = spec.execution.dt

    with LiveMotorSession(spec, policy=WindowPolicy(8, "checkpoints", "host")) as sess:
        # Vectorized _segment_times (no base breakpoint inside) & multi-breakpoint path.
        for t_mark in (3 * dt, 3.37 * dt, 0.007):
            t_app, seg_t, seg_s, _ = sess._segment_times(t_mark)
            nominal = sess._base_grid.last_nominal + 1
            nom_pts = [k * dt for k in range(nominal) if 0.0 < k * dt < t_app]
            base_pts = [float(b) for b in sess._base_clock if 0.0 < float(b) < t_app]
            ref_t = np.asarray(sorted({0.0, *nom_pts, *base_pts, t_app}), dtype=np.float64)
            assert seg_t.tobytes() == ref_t.tobytes()
            assert seg_s.tobytes() == np.diff(ref_t).tobytes()

        def assert_matches_uncached(t_starts, steps, width):
            real = len(steps)
            pad = width - real
            ref_en = np.arange(width) < real
            ref_st = np.pad(steps, (0, pad))
            ref_batch = sess._build_controls_batch(t_starts)
            ref_ctrl = type(ref_batch)(
                *(np.pad(v, ((0, pad), *((0, 0) for _ in v.shape[1:]))) for v in ref_batch)
            )
            got_st, got_ctrl, got_en = sess._prepare_chunk_dev_inputs(t_starts, steps, real, width)
            assert np.asarray(got_en).tobytes() == ref_en.tobytes()
            assert np.asarray(got_st).tobytes() == ref_st.tobytes()
            for a, b in zip(got_ctrl, ref_ctrl, strict=True):
                aa, bb = np.asarray(a), np.asarray(b)
                assert aa.shape == bb.shape and aa.dtype == bb.dtype
                assert aa.tobytes() == bb.tobytes()
            return got_ctrl

        # Padded single-regime chunk, repeated call (cache hit), full chunk, and overlay switch.
        t_pad = np.arange(5, dtype=np.float64) * dt
        s_pad = np.full(5, dt, dtype=np.float64)
        c1 = assert_matches_uncached(t_pad, s_pad, 8)
        c2 = assert_matches_uncached(t_pad, s_pad, 8)
        assert all(a is b for a, b in zip(c1, c2, strict=True))

        # Full chunk (padding == 0) + multi-regime chunk straddling t=0.005.
        t_full = np.arange(8, dtype=np.float64) * dt
        assert_matches_uncached(t_full, np.full(8, dt, dtype=np.float64), 8)
        t_cross = np.array([0.004, 0.0045, 0.005, 0.0055, 0.006], dtype=np.float64)
        assert_matches_uncached(t_cross, np.full(5, 0.0005, dtype=np.float64), 8)

        # Updating rotor controls refreshes changed overlay leaves while preserving unchanged ones.
        sess.set_rotor_controls(
            directions={f"r{i}": (-1 if i % 2 else 1) for i in range(5)},
            coupling_resistance={"coupled_5": r_mat2},
        )
        c3 = assert_matches_uncached(t_pad, s_pad, 8)
        assert c3.membrane is c1.membrane  # Unchanged base leaf reused from device cache.
        assert c3.rotor_direction is not c1.rotor_direction
        with pytest.raises(ValueError, match="window_width"):
            sess._prepare_chunk_dev_inputs(t_pad, s_pad, 5, 12)
    assert not sess._enabled_cache
    assert not sess._base_dev_leaves_cache
    assert not sess._overlay_dev_cache
