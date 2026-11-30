"""Seam D's booked heat (docs/CORE_SEAMS_DESIGN.md §6.2): the trapezoid, written once.

On the booking probe's crossing arm (test_heat_bookings_probe.py), the channel heat each step books
is 1/2 dt (q_start + q_end) from the powers at the step's start and end states, every increment is
non-negative, and the state is the tableau run's bit for bit. A declared kind's heat field (the
planted conversion kind, declared heat and monotone and admitting the trapezoid) is booked by the
same code; a kind that admits nothing is refused.

The faces' exact booking (cells.heat.exact_free_energy_heat@1, D280; CORE_SEAMS_DESIGN §6.5), on the trace
start that the tableau's face heat refuses (SECRETED_SPECIES_TRANSPORT_DESIGN §11.4): the default
refuses its energy ledger at row 1, its stop naming the ledger's residual and tolerance in the
registered form (FR-54, item 2), the exact booking closes it to rounding at every row, and the
state is the default's bit for bit, at the trace and at 0.1 mM; a share planted below its floor
refuses the step. Host NumPy steps of @3 (no compile), under a second for these rows on one core:
the booking's claims at the step the engine runs, which the compiled runner shares.

FR-54, item 1 (docs/LIQUID_ROUTING_DESIGN.md §4.1), one host step of two invented wells (1.5 and 3
pL, a volume ratio none of the registration's), at a level ratio of 5 and at a near-uniform pair:
T1, the transfer is the tableau's polynomial to rounding; T2, it lies within that polynomial's
remainder of the closed form, the remainder falling by 8 per halving under ARS(2,2,2) and 4 under
IMEX Euler; T3, the exact heat is the drop D of the step's own transfer to rounding; T4, the default
face heat is LAWS §2's declared law to rounding and within its Taylor bound of D, its error falling
by 8 per halving. About 2 s more.

FR-59's landing 1, the exact charged booking on @3's patches, channels and Na/K pumps (D430;
docs/EMPTY_POOL_TRANSPORT_DESIGN.md §5.2, as corrected, and §15). Host NumPy steps of invented
worlds (validation/empty_pool_transport/worlds.py) at a potassium trace of 1e-15 mM:
- the default refuses its energy ledger; the exact booking closes it to rounding at every row, with
  and without a held bath (at +20 and -30 mV, the bath's potential RT ln c_b); the state is the
  default's bit for bit; a bath term z F phi_b added, the plant, misses by orders of magnitude;
- at the booking itself: a share below its floor refuses the step, unless its mover reverses within
  the step, where the mover books its trapezoid and the excess records the difference; a transfer
  its amounts do not carry fails the raw sum;
- a pump reversing within its steps books its trapezoid, the ledger equals the recorded excess to
  rounding, and a later step whose applied cycles oppose all of the pump's rates is refused.
About 6 s more.
"""

import copy
import dataclasses
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions import surface_pump_v3_spec as spec3
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError, message_head
from cells.execution.schedule import control_values
from cells.models import surface_pump, surface_pump_v3
from cells.registry import kind_registry
from cells.registry.models import get_model
from tests import kind_fixtures as kf
from tests.unit.test_heat_bookings import (
    CROSSED_STEPS,
    CROSSING,
    EXACT,
    TRAPEZOID,
    _clear_compiled,
    face_world,
    probe_world,
)
from validation.empty_pool_transport import worlds as pool_worlds
from validation.tissue import secreted_species_fixtures as sfx


def _steps(raw, count):
    """count checked steps of the world's model from its initial state: [(state, valid)]."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    c = control_values(spec, [0.0])
    control = type(c)(*(jnp.asarray(np.asarray(v)[0]) for v in c))
    state, p = jax.tree.map(jnp.asarray, (state, p))
    dt = jnp.asarray(spec.execution.dt)
    step = jax.jit(lambda s: model.checked_step(s, dt, control, p, p.active))
    rhs = jax.jit(lambda s: model.rhs(s, control, p, p.active))
    rows = [state]
    for _ in range(count):
        state, valid = step(state)
        assert bool(valid)
        rows.append(state)
    return spec, rows, rhs


def test_the_booked_heat_is_the_trapezoid_and_the_state_is_the_tableaus():
    count = CROSSED_STEPS  # Through the crossing at this rung (STEP0's step 22).
    booked = probe_world(CROSSING, bookings={"channels": TRAPEZOID}, steps=count)
    spec, rows, rhs = _steps(booked, count)
    _, plain, _ = _steps(probe_world(CROSSING, steps=count), count)
    dt = spec.execution.dt
    for start, end in zip(rows, rows[1:], strict=False):
        booked = np.asarray(end.channel_dissipated_energy_pJ - start.channel_dissipated_energy_pJ)
        q0 = np.asarray(rhs(start).channel_dissipated_energy_pJ)
        q1 = np.asarray(rhs(end).channel_dissipated_energy_pJ)
        np.testing.assert_allclose(booked, 0.5 * dt * (q0 + q1), rtol=1e-9, atol=1e-24)
        assert np.all(booked >= 0)
    for a, b in zip(rows, plain, strict=True):  # Only the heat fields' quadrature changes.
        for name in a._fields:
            if name != "channel_dissipated_energy_pJ":
                np.testing.assert_array_equal(
                    np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
                )


# ------------------------------------------------------------------ a kind's routes, by its ID


def _booked_conversion():
    """tests.kind.conversion@1 with its heat declared heat and monotone, admitting the trapezoid."""
    base = kf.conversion()
    return dataclasses.replace(
        base,
        energy_roles={"conversion_heat_pJ": kind_registry.EnergyRole("heat", True)},
        heat_bookings=(TRAPEZOID,),
    )


def _conversion_world(bookings=None):
    from tests.unit.test_kind_stored_rate import world

    raw = copy.deepcopy(world())
    if bookings is not None:
        raw["model"][spec3.HEAT_BOOKINGS_KEY] = dict(bookings)
    return raw


def test_a_kinds_declared_heat_is_booked_by_the_same_trapezoid():
    _clear_compiled()
    try:
        with kind_registry.scope(kf.registry(_booked_conversion())):
            spec, rows, rhs = _steps(_conversion_world({kf.CONVERSION_ID: TRAPEZOID}), 3)
            structure = surface_pump_v3.structure(spec.model)
            assert structure.heat_bookings == ((kf.CONVERSION_ID, TRAPEZOID),)
            assert surface_pump_v3.trapezoid_fields(structure) == ("conversion_heat_pJ",)
            assert "conversion_heat_pJ" in surface_pump_v3.dissipation_fields(structure)
            dt = spec.execution.dt
            for start, end in zip(rows, rows[1:], strict=False):
                booked = np.asarray(end.conversion_heat_pJ - start.conversion_heat_pJ)
                q0 = np.asarray(rhs(start).conversion_heat_pJ)
                q1 = np.asarray(rhs(end).conversion_heat_pJ)
                np.testing.assert_allclose(booked, 0.5 * dt * (q0 + q1), rtol=1e-9, atol=1e-24)
        with kind_registry.scope(kf.registry(kf.conversion())):  # It admits nothing by default.
            with pytest.raises(ConfigError, match="admits no heat booking"):
                parse_spec(_conversion_world({kf.CONVERSION_ID: TRAPEZOID}))
    finally:
        _clear_compiled()


# ------------------------------------------------------------------ the faces' exact booking (D280)


def _host_steps(raw, count):
    """count steps of @3 on the host (NumPy), from the world's initial state: (spec, model, rows,
    p), each step valid."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    c = control_values(spec, [0.0])
    control = type(c)(*(np.asarray(v)[0] for v in c))
    rows = [state]
    for _ in range(count):
        state, valid = model.imex_step(state, spec.execution.dt, control, p, xp=np)
        assert bool(valid)
        rows.append(state)
    return spec, model, rows, p


def _stacked(rows):
    return type(rows[0])(
        *(np.stack([np.asarray(getattr(r, k)) for r in rows]) for k in rows[0]._fields)
    )


@pytest.mark.parametrize("low_mM,tableau_passes", [(sfx.TRACE_mM, False), (0.1, True)])
def test_the_exact_face_booking_closes_the_energy_ledger_and_keeps_the_state(
    low_mM, tableau_passes
):
    count = 5
    spec, model, plain, _ = _host_steps(face_world(low_mM, steps=count), count)
    spec_x, model_x, exact, p = _host_steps(
        face_world(low_mM, {"faces": EXACT}, steps=count), count
    )
    assert surface_pump_v3.exact_faces(model_x.structure)
    assert not surface_pump_v3.exact_faces(model.structure)
    steps = np.arange(count + 1)
    if tableau_passes:
        model.check_values(_stacked(plain), spec, steps=steps)
    else:  # The tableau's face heat at the trace start (SECRETED_SPECIES §11.4).
        with pytest.raises(NumericalError, match="accounting failed: energy") as stopped:
            model.check_values(_stacked(plain), spec, steps=steps)
        # FR-54, item 2: the stop names its ledger's residual and tolerance in the registered form
        # (the liquid-routing protocol's M1), the head kept as today's.
        message = str(stopped.value)
        assert message_head(message) == surface_pump.LEDGER_MESSAGE + "energy"
        number = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"
        found = re.search(
            rf"(?<![A-Za-z0-9_])energy ledger: residual ({number}) pJ, tolerance ({number}) pJ",
            message,
        )
        residual, tolerance = float(found.group(1)), float(found.group(2))
        assert np.isfinite(residual) and abs(residual) > tolerance > 0
    model_x.check_values(_stacked(exact), spec_x, steps=steps)
    eps = np.finfo(float).eps
    for row in exact[1:]:  # The energy ledger to rounding: the release is the ledger's own term.
        flows = float(np.abs(np.asarray(row.face_dissipated_energy_pJ)).sum())
        assert flows > 0 and abs(float(model_x.balances(row, p)["energy"])) <= 64 * eps * flows
    heat = np.asarray(_stacked(exact).face_dissipated_energy_pJ)
    assert np.all(np.diff(heat, axis=0) > 0)
    for a, b in zip(plain, exact, strict=True):  # Only the face heat's booking changes.
        for name in a._fields:
            if name != "face_dissipated_energy_pJ":
                np.testing.assert_array_equal(
                    np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
                )


def test_a_share_below_its_floor_refuses_the_step():
    """No clamp and no other form: an end state planted past the two nodes' swap books a negative
    share and is refused; one short of equilibrium books a positive heat."""
    spec, _, (start,), p = _host_steps(face_world(0.5, {"faces": EXACT}, steps=1), 0)
    s = list(spec.model.species_ids).index(sfx.SPECIES)
    n1, n2 = (
        [o.id for o in spec.model.extracellular].index("n1"),
        [o.id for o in spec.model.extracellular].index("n2"),
    )
    for moved, booked in ((0.2, True), (0.6, False)):  # fmol: 0.25 reaches 0.75 mM each, 0.5 swaps.
        increment = np.array(start.extracellular_amount_increment)
        increment[s, n1] -= moved
        increment[s, n2] += moved
        transferred = np.array(start.face_transferred)
        transferred[s, 0] += moved
        end = start._replace(extracellular_amount_increment=increment, face_transferred=transferred)
        heat, ok = surface_pump_v3.exact_face_heat(start, end, p, xp=np)
        assert bool(ok) is booked and (float(np.asarray(heat).sum()) > 0) is booked


# ------------------------------------------------------------------ FR-54, item 1: one step

ARS, EULER = sfx.IMEX, "cells.solver.imex_euler_face_electromigration@1"
WELLS = (1.5, 3.0)  # pL: a volume ratio of 2, none of the registration's (FR-54 is checked there).
PA = 0.05  # pL/s, so k = PA (1/V1 + 1/V2) = 0.05 s^-1.


def two_wells(c, z, solver=ARS, bookings=None):
    """Two invented finite wells joined by one face carrying S at PA, S at c (mM) in each, one step
    of z / k."""
    k = PA * (1 / WELLS[0] + 1 / WELLS[1])
    h = z / k
    area, length = 1e-10, 1e-5
    raw = sfx.world(
        nodes=(("n1", WELLS[0]), ("n2", WELLS[1])),
        contacts=(("contact_1", "cell_0", "n1"), ("contact_2", "cell_0", "n2")),
        faces=(("face_12", "n1", "n2", area, length),),
        dt=h,
        end=h,
        observation_times=[0.0, h],
        solver=solver,
        diffusivity=PA * length * 1e-15 / area,
        concentrations_mM={"n1": c[0], "n2": c[1]},
    )
    m = raw["model"]
    assert m.pop("operators") == []
    m["id"] = m.pop("inner_model")
    if bookings is not None:
        m["heat_bookings"] = dict(bookings)
    return raw


def one_step(c, z, solver=ARS, bookings=None):
    """(transfer m, the face's heat, the start amounts, RT in pJ/fmol) of one host step of @3."""
    spec, _, (start, end), p = _host_steps(two_wells(c, z, solver, bookings), 1)
    s = list(spec.model.species_ids).index(sfx.SPECIES)
    nodes = [o.id for o in spec.model.extracellular]
    a, b = nodes.index("n1"), nodes.index("n2")
    amounts = lambda row: (  # noqa: E731
        np.asarray(p.extracellular_amount_reference)[s]
        + np.asarray(row.extracellular_amount_increment)[s]
    )
    n0, n1 = amounts(start), amounts(end)
    rt = 1e-3 * 8.314462618153241 * 310.0
    heat = float(np.asarray(end.face_dissipated_energy_pJ).sum())
    return float(n0[a] - n1[a]), heat, (float(n0[a]), float(n0[b])), rt, float(n1[b] - n0[b])


def drop(n, m, rt):
    """D(m): the wells' free-energy drop for a moved amount m (§4.1), F = RT n (ln(n/V) - 1)."""
    f = lambda x, v: rt * x * (math.log(x / v) - 1.0)  # noqa: E731
    return f(n[0], WELLS[0]) + f(n[1], WELLS[1]) - f(n[0] - m, WELLS[0]) - f(n[1] + m, WELLS[1])


STARTS = ((2.5, 0.5), (10.5, 10.0))  # mM: a level ratio of 5, and a near-uniform pair.


@pytest.mark.parametrize("c", STARTS)
@pytest.mark.parametrize("solver", [ARS, EULER], ids=["ARS(2,2,2)", "IMEX Euler"])
def test_t1_t2_the_first_steps_transfer_is_the_schemes_and_within_its_remainder_of_the_exact(
    c, solver
):
    """T1: the transfer is the tableau's polynomial, M∞ (z - z²/2) under ARS(2,2,2) and M∞ z under
    IMEX Euler, to rounding (A eps: the log difference's amplification, §4.1). T2: it lies within
    that polynomial's own remainder of M∞ (1 - e^-z), and the remainder's order holds at halved
    steps: ratios near 8 under ARS(2,2,2), near 4 under IMEX Euler."""
    inv = 1 / WELLS[0] + 1 / WELLS[1]
    m_inf = (c[0] - c[1]) / inv
    a = 1 + abs(math.log(max(c))) / abs(math.log(c[0] / c[1]))
    eps = np.finfo(float).eps
    errors = []
    for z in (0.08, 0.04, 0.02, 0.01):
        m, _, n, _, gained = one_step(c, z, solver)
        assert abs(m - gained) <= 8 * eps * sum(n)  # What leaves one well enters the other.
        scheme = m_inf * (z - z * z / 2) if solver == ARS else m_inf * z
        assert abs(m - scheme) <= 64 * a * eps * sum(n), (z, m, scheme)
        exact = -m_inf * math.expm1(-z)
        # ARS(2,2,2) moves less than the exact (0 <= R(z) - e^-z <= z³/6), IMEX Euler more.
        gap, remainder = (
            (exact - m, m_inf * z**3 / 6) if solver == ARS else (m - exact, m_inf * z * z / 2)
        )
        assert 0 <= gap <= remainder + 64 * a * eps * sum(n)
        errors.append(gap)
    ratios = [errors[j] / errors[j + 1] for j in range(3)]
    low, high = (7.2, 8.8) if solver == ARS else (3.6, 4.4)
    assert all(low <= r <= high for r in ratios), ratios


def default_law(c, z, m, rt):
    """LAWS §2's declared law for the default face heat on two wells, and its Taylor bound: H_def =
    RT m ln(c1*/c2*), c* the start advanced by h/2 of J1, and B_def >= |H_def - D(m)|."""
    inv = 1 / WELLS[0] + 1 / WELLS[1]
    m_inf = (c[0] - c[1]) / inv
    n = (c[0] * WELLS[0], c[1] * WELLS[1])
    half = m_inf * z / 2  # s*: the amount moved at c*.
    c1, c2 = (n[0] - half) / WELLS[0], (n[1] + half) / WELLS[1]
    law = rt * m * math.log(c1 / c2)
    d = m_inf * z * z / 4
    slope = lambda s: rt * (1 / (n[0] - s) + 1 / (n[1] + s))  # noqa: E731
    curve = lambda s: rt * (1 / (n[1] + s) ** 2 - 1 / (n[0] - s) ** 2)  # noqa: E731
    bound = m * d * max(slope(m / 2), slope(half)) + m**3 / 24 * max(abs(curve(0)), abs(curve(m)))
    return law, bound


@pytest.mark.parametrize("c", STARTS)
def test_t3_t4_the_exact_heat_is_the_drop_and_the_default_heat_its_law_within_its_bound(c):
    """T3 (the control): cells.heat.exact_free_energy_heat@1 books D of the step's own transfer to
    rounding. T4 (the subject): the default face heat is LAWS §2's declared law to rounding (class
    R), within its Taylor bound of D (class B), and its error falls by about 8 per halving."""
    eps = np.finfo(float).eps
    errors = []
    for z in (0.04, 0.02, 0.01, 0.005):
        m, heat, n, rt, _ = one_step(c, z, ARS, {"faces": EXACT})
        a = 1 + abs(math.log(max(c))) / abs(math.log(c[0] / c[1]))
        scale = rt * sum(n) * (abs(math.log(max(c))) + 1)
        assert abs(heat - drop(n, m, rt)) <= 64 * a * eps * scale, (z, heat, drop(n, m, rt))
        m, heat, n, rt, _ = one_step(c, z, ARS)
        law, bound = default_law(c, z, m, rt)
        assert abs(heat - law) <= 64 * a * eps * scale, (z, heat, law)
        assert abs(heat - drop(n, m, rt)) <= bound + 64 * a * eps * scale
        errors.append(abs(heat - drop(n, m, rt)))
    ratios = [errors[j] / errors[j + 1] for j in range(3)]
    assert all(7.0 <= r <= 9.0 for r in ratios), ratios


# ------------------------------------------------------------------ FR-59: exact charged booking

CHARGED = {  # Each invented world's options (validation/empty_pool_transport/worlds.py).
    "pump alone": dict(),
    "bath +20 mV": dict(bath=True, phi_b=0.02),
    "bath -30 mV, leaks": dict(bath=True, phi_b=-0.03, leak=dict(Na=2e-13, K=5e-12, Cl=5e-12)),
}
CHARGED_STEPS, CHARGED_DT = 4, 2e-2


def _charged_rows(world, solver, bookings=None):
    raw = pool_worlds.cell_pool(
        1e-15, dt=CHARGED_DT, steps=CHARGED_STEPS, solver=solver, bookings=bookings,
        **CHARGED[world],
    )  # fmt: skip
    return _host_steps(raw, CHARGED_STEPS)


def _identity(model, spec, p, row, k):
    """(|the energy ledger less the recorded excess|, its bound) at a row of k accepted steps, from
    the model's own identity ledger (surface_pump_v3.EXACT_LEDGER) and ledger protocol: B_K =
    2.5 eps (K M_K + S_K) in an exact-alone world (surface_pump_v3.exact_identity_bound), today's
    energy bound in a mixed one."""
    tol = np.asarray(spec.execution.material_balance_atol_fmol)
    rtol = model.ENERGY_RTOL[spec.execution.solver]
    magnitudes = model.channel_magnitudes(row, p, xp=np)
    _, bounds = model.ledger_limits(row, p, tol, rtol, steps=k, magnitudes=magnitudes)
    return abs(float(model.balances(row, p)[surface_pump_v3.EXACT_LEDGER])), float(bounds[-1])


@pytest.mark.parametrize(
    "world,solver",
    [
        ("pump alone", ARS),
        ("bath +20 mV", ARS),
        ("bath -30 mV, leaks", ARS),
        ("bath +20 mV", EULER),
    ],
)
def test_the_exact_charged_booking_closes_the_ledger_on_a_trace_start_and_keeps_the_state(
    world, solver
):
    spec, model, plain, _ = _charged_rows(world, solver)
    spec_x, model_x, exact, p = _charged_rows(world, solver, pool_worlds.EXACT_PICKS)
    assert surface_pump_v3.exact_patches(model_x.structure)
    steps = np.arange(CHARGED_STEPS + 1)
    with pytest.raises(NumericalError, match="accounting failed: energy"):  # The tableau's (§1.2).
        model.check_values(_stacked(plain), spec, steps=steps)
    diagnostics = model_x.check_values(_stacked(exact), spec_x, steps=steps)
    assert model_x.structure.exact_alone and "max_exact_energy_balance_error_pJ" in diagnostics
    for k, row in enumerate(exact[1:], 1):  # The ledger to rounding (B_K): the shares' own change.
        residual, bound = _identity(model_x, spec_x, p, row, k)
        assert residual <= bound
    assert not np.any(np.asarray(_stacked(exact).exact_heat_excess_pJ))  # No reversal here.
    for a, b in zip(plain, exact, strict=True):  # Only the booked heat changes.
        for name in a._fields:
            if not name.endswith("_dissipated_energy_pJ"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
                )
    if CHARGED[world].get("bath"):  # The plant: the bath's z F phi_b added to its potential.
        from cells.laws.electrochemistry import F

        wall = [m.id for m in spec_x.model.membranes].index("wall")
        z = np.asarray(p.valence)[:, 0]
        on_wall = np.asarray(p.channel_membranes) == wall
        end = exact[-1]
        moved = np.asarray(end.membrane_transferred)[:, wall] + np.sum(
            np.where(on_wall, np.asarray(end.channel_transferred), 0.0), axis=1
        )
        added = 1e-3 * F * CHARGED[world]["phi_b"] * z @ moved
        planted = float(model_x.balances(end, p)["energy"]) + added
        assert abs(planted) > 1e6 * _identity(model_x, spec_x, p, end, CHARGED_STEPS)[1]


def test_a_charged_share_below_its_floor_refuses_unless_its_mover_reverses_and_then_trapezoid():
    """The booking itself, on an end state planted one step ahead: 1e-4 fmol of forward cycles
    against the pump's drive at K_o = 0.01 mM, below its stall, with the amounts that carry them, so
    the pump's share is negative and every raw sum holds. With the pump's rate of one sign at the
    step's points, the step is refused; with its rate turned at the end, the pump books the
    trapezoid of its two end powers and the excess records that less its share; a transfer the
    amounts do not carry fails the raw sum."""
    raw = pool_worlds.cell_pool(0.01, dt=CHARGED_DT, steps=1, bookings=pool_worlds.EXACT_PICKS)
    spec, model, (start,), p = _host_steps(raw, 0)
    c = control_values(spec, [0.0])
    control = type(c)(*(np.asarray(v)[0] for v in c))
    na, k = (list(spec.model.species_ids).index(s) for s in ("Na", "K"))
    xi = 1e-4
    cell, pool = np.array(start.amount_increment), np.array(start.extracellular_amount_increment)
    cell[na, 0], cell[k, 0], pool[na, 0], pool[k, 0] = -3 * xi, 2 * xi, 3 * xi, -2 * xi
    end = start._replace(
        amount_increment=cell,
        extracellular_amount_increment=pool,
        pump_cycles=np.asarray(start.pump_cycles) + xi,
    )

    def rates(state):
        potential = model.readouts(state, control, p, xp=np).field.potential_V
        return model.explicit_rates(state, potential, control, p, xp=np)[0]

    begin, finish = rates(start), rates(end)
    assert float(begin.pump_cycles[0]) < 0 and float(finish.pump_cycles[0]) < 0  # Backwards.

    def booked(after, last):  # (heat, excess, validity): the floor terms are not read here.
        heat, excess, _, ok = surface_pump_v3.exact_patch_heat(
            start, after, [begin, begin], last, CHARGED_DT, p, model.structure, xp=np
        )
        return heat, excess, ok

    heat, excess, ok = booked(end, finish)  # One sign at every point.
    share = float(heat["pump_dissipated_energy_pJ"][0])
    assert not bool(ok) and share < 0 and not np.any(excess)
    turned = finish._replace(pump_cycles=-np.asarray(finish.pump_cycles))
    heat, excess, ok = booked(end, turned)
    powers = begin.pump_dissipated_energy_pJ[0] + turned.pump_dissipated_energy_pJ[0]
    trap = 0.5 * CHARGED_DT * float(powers)
    assert bool(ok) and float(heat["pump_dissipated_energy_pJ"][0]) == trap >= 0
    assert float(excess[0]) == trap - share > 0
    missed = end._replace(pump_cycles=np.asarray(end.pump_cycles) + xi)  # Cycles with no amounts.
    assert not bool(booked(missed, turned)[2])


ADMITTED = {  # D327: the probe's admissions (validation/empty_pool_transport/d327_probe.py).
    **pool_worlds.OPTIONS,
    **{
        f"the field solver {solver.split('.')[-1]}": pool_worlds.with_field_solver(solver)
        for solver in (
            "cells.solver.capacitive_reduction_gauged_damped_newton@3",
            "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1",
        )
    },
}


@pytest.mark.parametrize("option", sorted(ADMITTED))
def test_each_option_the_exact_charged_booking_admits_passes_its_checks(option):
    """D327's check for each admission (the build's probe): two host steps of the bath world with
    the option pass the host's checks, and where exact-booked movers alone move every charged row
    (no calcium pump, no face), the energy ledger closes to rounding."""
    raw = ADMITTED[option](
        pool_worlds.cell_pool(
            1e-15, dt=CHARGED_DT, steps=2, bath=True, phi_b=0.02, bookings=pool_worlds.EXACT_PICKS
        )
    )
    spec, model, rows, p = _host_steps(raw, 2)
    model.check_values(_stacked(rows), spec, steps=np.arange(3))  # With the identity's ledger.
    alone = option in pool_worlds.EXACT_ALONE or option.startswith("the field solver")
    assert model.structure.exact_alone is alone
    for k, row in enumerate(rows[1:], 1):  # B_K where alone, today's bound where mixed.
        residual, bound = _identity(model, spec, p, row, k)
        assert residual <= bound


def test_a_share_planted_just_inside_its_floor_is_refused_by_the_identity_ledger(monkeypatch):
    """The reviewer's plant at 0.99 (the lead's ruling of 29 November 2026): the pump's share
    replaced by 0.99 times its floor, a value its floor admits, so every step is accepted. Today's
    energy bound is no verdict on the raw ledger where the booking is picked, so only the identity
    ledger, the energy ledger less the recorded excess within B_K, catches it, at the first row;
    the honest twin passes."""
    raw = pool_worlds.cell_pool(1e-15, dt=CHARGED_DT, steps=2, bookings=pool_worlds.EXACT_PICKS)
    spec, model, rows, _ = _host_steps(raw, 2)  # The pump alone: its terms are the patch's.
    model.check_values(_stacked(rows), spec, steps=np.arange(3))
    honest = surface_pump_v3.exact_patch_heat
    eps = np.finfo(float).eps

    def planted(*args, **kwargs):
        heat, excess, scale, ok = honest(*args, **kwargs)
        floor = -surface_pump_v3.EXACT_PATCH_RAW_SUM_FACTOR * eps * scale
        return {**heat, "pump_dissipated_energy_pJ": 0.99 * floor}, excess, scale, ok

    monkeypatch.setattr(surface_pump_v3, "exact_patch_heat", planted)
    spec, model, rows, _ = _host_steps(raw, 2)  # Each step accepted: the floor admits the share.
    with pytest.raises(NumericalError, match="accounting failed: exact_energy") as stopped:
        model.check_values(_stacked(rows), spec, steps=np.arange(3))
    assert str(stopped.value).endswith("accepted step 1")


REVERSAL = dict(dt=0.05, leak=dict(K=1e-10, Cl=1e-10), capacity=10.0)  # The pump's stall crossed.


def test_a_pump_reversing_within_its_steps_books_its_trapezoid_and_the_ledger_is_its_excess():
    """An invented world (validation/empty_pool_transport/worlds.py): a pump 100 times the design
    probes', and K and Cl leaks of 1e-10 m/s that fill the pool past the pump's stall at 1.4 s,
    with steps of 50 ms. Steps 28 to 30 hold the crossing: the pump books its trapezoid there, the
    excess records each step's difference, and on every row the energy ledger equals the recorded
    excess to rounding; the host checks pass. At step 31, ARS(2,2,2)'s negative weight turns the
    applied cycles against the pump's rates at all three points, so a mover that does not reverse
    has a share below its floor, and the step is refused, with no clamp. Today's booking of these
    steps fails its own energy ledger and dissipation check by step 30 (the build's development run
    6)."""
    raw = pool_worlds.cell_pool(1e-15, steps=40, bookings=pool_worlds.EXACT_PICKS, **REVERSAL)
    spec, model, rows, p = _host_steps(raw, 31)
    c = control_values(spec, [0.0])
    control = type(c)(*(np.asarray(v)[0] for v in c))
    assert not bool(model.imex_step(rows[-1], REVERSAL["dt"], control, p, xp=np)[1])  # Step 31.
    excess = np.array([float(np.sum(np.asarray(row.exact_heat_excess_pJ))) for row in rows])
    assert np.all(excess[:29] == 0) and np.all(np.diff(excess[28:]) > 0)
    for k, row in enumerate(rows[1:], 1):  # The ledger less the excess within B_K, every row.
        residual, bound = _identity(model, spec, p, row, k)
        assert residual <= bound
    model.check_values(_stacked(rows), spec, steps=np.arange(len(rows)))
    # The identity's check at run time: a row whose recorded level is dropped (a restart's cut at
    # step 29) is refused by name, which today's checks and its checkpoint's validation admitted.
    dropped = rows[29]._replace(exact_heat_excess_pJ=np.zeros_like(rows[29].exact_heat_excess_pJ))
    with pytest.raises(NumericalError, match="accounting failed: exact_energy"):
        model.check_values(_stacked([dropped]), spec, steps=np.array([29]))

