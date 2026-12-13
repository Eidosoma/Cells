"""Guards (b)-(d) of design §3.7 for the water and symport operators (D143).

(c) Re-expressed through the composite, cells.model.resolved_pump_water@1 and
cells.model.resolved_pump_water@2 equal the frozen models on their own test worlds: the
water-on heredity cell, the ion-closed osmometer, the gated sheet with the trapezoid
junction-heat booking, the coupled RK4 path, the KCC route cell and the route-and-booking
sheet. On every world the two formats are one computation at the definition
(validation/tissue/one_computation.py: an equal composite spec, one implementation object,
bit-identical initial state, layout, controls on the world's event grid and integration
steps, with the runner's parameters and execution block); one world per family (water@1's
water-on cell, water@2's route cell) is also run compiled with default XLA flags in both
formats, every state field, observation column and max_ diagnostic equal (np.array_equal, as
the frozen equivalence tests compare). D390's slimming: the other worlds' two compiled runs
were one computation run twice.
Refusals (a volume bound, a bad water control, an over-fast water law, an over-fast route)
give the frozen verdicts. Device checks give the frozen failure bits and diagnostics, faults
included.
(b) An idle operator equals the composition without it: closed water (every
availability 0) equals the empty composition, and a symport without routes or
with every route blocked equals water alone (IMEX).
(d) Restart is bitwise; a vmap batch reproduces the frozen model's batch bitwise.

These tests passed against the frozen implementation (execution snapshot
snapshot-8416a72; evidence and the snapshots' revisions in
/mnt/workspaces/Cells/composite-s1-20261111-01/README.md). Since the conversion
(snapshot-0161127) the water@1 and water@2 modules are thin compositions, so here
"frozen" is the frozen definition format run through its own model module, and the
tests guard that it and its composite rewrite
(core/pump_composite_spec.frozen_definition) run identically.
The comparison with the earlier implementation is the cross-revision guard
(validation/tissue/composite_crossrev.py for compiled programs and bindings,
validation/tissue/composite_dump.py for runs; both from the frozen snapshot).
"""

import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, root

from cells.definitions import pump_composite_spec as cs
from cells.definitions import surface_pump_water_spec as water_spec
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.batch import BatchSpec, WorldSpec
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.execution.schedule import control_values
from cells.execution.vector_windows import run_vector_windowed
from cells.execution.windows import WindowPolicy
from cells.kinds import proton_buffer
from cells.laws.electrochemistry import R
from cells.models import surface_pump_water, surface_pump_water_v2
from cells.numerics import surface_imex as imex
from cells.operators import osmotic_water as ow
from cells.registry.models import get_model
from validation.tissue import composite_guard as guard
from validation.tissue import one_computation
from validation.tissue import pump_water_fixtures as fixtures
from validation.tissue import surface_pump_v3_fixtures as v3_fixtures

AQUAPORIN_PF = 5e-4


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def cell(state="H", *, end=0.2, dt=1e-3, solver=imex.ARS222_ID, times=None, **water_kw):
    raw = fixtures.heredity_cell(state, dt=dt, end_time=end, solver=solver)
    raw["experiment"]["observation_times"] = (
        [0.0, round(end / 2, 6), end] if times is None else list(times)
    )
    return fixtures.with_water(raw, **water_kw)


def closed_ions(raw):
    for key in ("membrane_controls", "pump_controls", "channel_controls"):
        for group in raw["experiment"][key]:
            group["schedule"] = [dict(time=0.0, availability=0.0)]
    return raw


def kicked(dt, end, solver=imex.ARS222_ID):
    state = v3_fixtures.kicked(v3_fixtures.HEREDITY_STATES["D"], 4.0)
    raw = v3_fixtures.heredity_cells(
        [state], dt=dt, end_time=end, solver=solver, observation_times=[0.0, end / 2, end]
    )
    return fixtures.with_water(raw, pf_m_s=AQUAPORIN_PF)


def regulated(raw, **kw):
    return fixtures.with_symport(raw, **({"flux_mmol_L_h": 15.0, "steepness": 0.12} | kw))


def sheet(end=0.03):
    raw = fixtures.gated_sheet(end_time=end)
    raw["experiment"]["observation_times"] = [0.0, end / 2, end]
    raw["model"]["junction_heat_booking"] = "cells.heat.trapezoid_nonnegative@1"
    return fixtures.with_water(raw, pf_m_s=AQUAPORIN_PF)


WORLDS = {
    "water_on": lambda: cell("H", end=0.3, pf_m_s=AQUAPORIN_PF),
    "osmometer": lambda: closed_ions(
        cell(end=0.5, dt=2e-3, pf_m_s=AQUAPORIN_PF, bulk_modulus_Pa=0.0, pressure_offset_Pa=0.0)
    ),
    "euler_kicked": lambda: kicked(1e-3, 0.064, imex.EULER_ID),
    "rk4_coupled": lambda: kicked(2.5e-6, 2.5e-4, "rk4"),
    "sheet_trapezoid": sheet,
    "route_on": lambda: regulated(cell("D", end=0.2, pf_m_s=AQUAPORIN_PF)),
    "route_sheet": lambda: regulated(sheet(0.02)),
    "route_rk4": lambda: regulated(kicked(2.5e-6, 2.5e-4, "rk4")),
}


RUN = ("water_on", "route_on")  # One compiled run of both formats per family.


@pytest.mark.parametrize("world", WORLDS)
def test_re_expressed_water_models_are_the_frozen_models(world):
    raw = WORLDS[world]()
    frozen, composite = one_computation.assert_one_computation(raw)
    expected = surface_pump_water_v2 if "route" in world else surface_pump_water
    assert get_model(frozen.model).module is expected  # I2: per structure.
    if world in RUN:
        report = guard.assert_same(run(frozen), run(composite))
        assert report["compared"]["history"] == len(expected.STATE_TYPE._fields)


def outcome(spec):
    try:
        run(spec)
    except (NumericalError, ConfigError) as error:
        return type(error).__name__, str(error)
    return None


REFUSALS = {
    "fast_water": lambda: cell(pf_m_s=1.0),
    "fast_route": lambda: regulated(cell("D", pf_m_s=AQUAPORIN_PF), flux_mmol_L_h=1e9),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_refusals_are_the_frozen_verdicts(case):
    raw = REFUSALS[case]()
    frozen, composite = outcome(parse_spec(raw)), outcome(parse_spec(cs.frozen_definition(raw)))
    assert frozen is not None
    assert composite[0] == frozen[0]
    if frozen[0] == "ConfigError":
        assert composite[1] == frozen[1]


def test_a_bad_water_control_refuses_the_step_as_frozen():
    raw = cell()
    frozen, composite = parse_spec(raw), parse_spec(cs.frozen_definition(raw))
    for spec in (frozen, composite):
        model = get_model(spec.model)
        state, p = model.initial_values(spec)
        controls = control_values(spec, [0.0])
        control = type(controls)(*(np.asarray(v[0]) for v in controls))
        bad = control._replace(water=np.full_like(control.water, 1.01))
        kept, valid = jax.jit(model.checked_step)(state, 1e-3, bad, p, p.active)
        assert not valid
        for a, b in zip(kept, state, strict=True):
            assert np.array_equal(np.asarray(a), b)


def device(model, spec, history, row):
    _, p = model.initial_values(spec)
    p = jax.tree.map(jnp.asarray, p)
    constants = model.device_check_constants(spec)
    rows = [type(history)(*(jnp.asarray(v[i]) for v in history)) for i in (row - 1, row)]
    bits, values = model.device_checks(rows[0], rows[1], p, constants, row)
    return np.asarray(bits), np.asarray(values)


FAULTS = {
    "water_transfer": lambda s, i: s._replace(
        water_transferred_pL=s.water_transferred_pL.at[i, 0].add(1e-9)
    ),
    "bath_work": lambda s, i: s._replace(
        bath_water_work_pJ=s.bath_water_work_pJ.at[i, 0].add(1e-6)
    ),
    "symport_heat": lambda s, i: s._replace(
        symport_dissipated_energy_pJ=s.symport_dissipated_energy_pJ.at[i, 0].set(
            s.symport_dissipated_energy_pJ[i - 1, 0] - 2e-12
        )
    ),
}


def test_device_and_host_checks_give_the_frozen_bits_and_messages():
    raw = WORLDS["route_on"]()
    frozen, composite = parse_spec(raw), parse_spec(cs.frozen_definition(raw))
    a, b = run(frozen), run(composite)
    fm, cm = get_model(frozen.model), get_model(composite.model)
    assert cm.DEVICE_CHECKS == fm.DEVICE_CHECKS
    assert cm.DEVICE_DIAGNOSTICS == fm.DEVICE_DIAGNOSTICS
    for row in (1, 100, len(a.times) - 1):
        x, y = device(fm, frozen, a.history, row), device(cm, composite, b.history, row)
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]), row
    steps = np.arange(len(a.times))
    for name, change in FAULTS.items():
        row = 100
        bad = [
            type(h)(*(np.asarray(v) for v in change(type(h)(*(jnp.asarray(v) for v in h)), row)))
            for h in (a.history, b.history)
        ]
        messages = []
        for model, spec, history in ((fm, frozen, bad[0]), (cm, composite, bad[1])):
            try:
                model.check_values(history, spec, steps=steps)
                messages.append(None)
            except NumericalError as error:
                messages.append(str(error))
        assert messages[0] is not None and messages[0] == messages[1], name
        x, y = device(fm, frozen, bad[0], row), device(cm, composite, bad[1], row)
        assert np.array_equal(x[0], y[0]), name


def test_idle_operators_equal_the_composition_without_them():
    raw = fixtures.heredity_cell("H", end_time=0.2)
    raw["experiment"]["observation_times"] = [0.0, 0.1, 0.2]
    empty = run(parse_spec(cs.frozen_definition(raw)))
    closed = run(parse_spec(cs.frozen_definition(fixtures.with_water(raw, availability=0.0))))
    guard.assert_same(empty, closed, history_fields=type(empty.history)._fields)
    for name in surface_pump_water.WATER_STATE_AXES:
        assert not np.any(np.asarray(getattr(closed.history, name))), name
    water = cell("D", end=0.2, pf_m_s=AQUAPORIN_PF)
    alone = run(parse_spec(cs.frozen_definition(water)))
    for idle in (
        fixtures.with_symport(water, membranes=[]),
        fixtures.with_symport(water, availability=0.0),
    ):
        result = run(parse_spec(cs.frozen_definition(idle)))
        guard.assert_same(alone, result, history_fields=type(alone.history)._fields)
        for name in surface_pump_water_v2.SYMPORT_STATE_AXES:
            assert not np.any(np.asarray(getattr(result.history, name))), name


def test_restart_and_vmap_identity(tmp_path):
    raw = WORLDS["route_on"]()
    spec = parse_spec(cs.frozen_definition(raw))
    value = run(spec)
    checkpoint = value.checkpoint_at(0.1)
    resumed = run(spec, checkpoint)
    for a, b in zip(resumed.history, value.history, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b)[checkpoint.step_index :])
    frozen, composite = [], []
    for i, state in enumerate(("D", "H", "D")):
        raw = cell(state, end=0.1, pf_m_s=AQUAPORIN_PF * (1 + 0.1 * i))
        for c in raw["model"]["channels"]:
            c["max_permeability_m_per_s"] *= 1 + 0.1 * i
        frozen.append(parse_spec(raw))
        composite.append(parse_spec(cs.frozen_definition(raw)))
    policy = WindowPolicy(40, "checkpoints")

    def cohort(specs):
        return BatchSpec(tuple(WorldSpec(i + 1, s) for i, s in enumerate(specs)), 3, 10**6, 2**31)

    a = run_vector_windowed(cohort(frozen), policy)
    b = run_vector_windowed(cohort(composite), policy)
    for world in a.worlds:
        x, y = a.worlds[world].final.state, b.worlds[world].final.state
        for key in type(x)._fields:
            assert guard.compare_arrays(key, getattr(x, key), getattr(y, key)) is None, key
        for key, value in a.worlds[world].diagnostics.items():
            if key.startswith("max_"):
                assert b.worlds[world].diagnostics[key] == value, (world, key)


# ------------------------------------------------------------------ FR-65/FR-73 Phase A2 tests

_LN10 = math.log(10.0)
_C0_MM = 1000.0


def _h_mM(ph):
    return _C0_MM * 10.0 ** (-ph)


def _minimal_osmometer_cell(*, dt=1e-3, end=0.008, solver=imex.ARS222_ID):
    """One channel-free, pump-free cell facing a held bath for fast Phase A2 osmotic checks."""
    raw = copy.deepcopy(fixtures.heredity_cell("D", dt=dt, end_time=end, solver=solver))
    m = raw["model"]
    m["channels"] = []
    for p in m["membranes"]:
        p["pump"] = None
        p["calcium_pump"] = None
    raw["experiment"]["channel_controls"] = []
    raw["experiment"]["pump_controls"] = []
    raw["execution"]["channel_capacity"] = 0
    for g in raw["experiment"]["membrane_controls"]:
        g["schedule"] = [dict(time=0.0, availability=0.0)]
    return raw


def _host_strang_run(spec, *, n_steps=None):
    """Run the exact composite Strang split step in host NumPy (zero XLA recompile), returning
    ``(model, p, times, history, final_state, diagnostics)`` with full ``check_values``."""
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    dt = spec.execution.dt
    steps = int(round(spec.experiment.end_time / dt)) if n_steps is None else n_steps
    times = np.arange(steps + 1, dtype=float) * dt
    ctrls = cs.control_values(spec, times[:-1])
    rows = [state]
    s = state
    h = 0.5 * dt
    for i in range(steps):
        ctrl = model.CONTROL_TYPE(*(np.asarray(v[i]) for v in ctrls))
        for op in model.events:
            if not op.statically_idle(p):
                kw = {"view": model._view_for(op, p, xp=np)} if model._passes_view(op) else {}
                s, ok = op.event(s, ctrl, p, xp=np, **kw)
                assert bool(ok)
        for op in model.splits:
            if not op.statically_idle(p):
                kw = {"view": model._view_for(op, p, xp=np)(s)} if model._passes_view(op) else {}
                s, ok = op.half_step(s, h, ctrl, p, xp=np, **kw)
                assert bool(ok)
                assert bool(op.control_valid(ctrl, p, xp=np))
        in_s = model.inner.inner_state(s)
        in_c = model.control_view(ctrl, s, p, xp=np)
        view = model.view(p, s, xp=np)
        moved, ok = model.inner.imex_step(in_s, dt, in_c, view, xp=np)
        assert bool(ok)
        s = s._replace(**moved._asdict())
        for op in reversed(model.splits):
            if not op.statically_idle(p):
                kw = {"view": model._view_for(op, p, xp=np)(s)} if model._passes_view(op) else {}
                s, ok = op.half_step(s, h, ctrl, p, xp=np, **kw)
                assert bool(ok)
        assert bool(model.domain_valid(s, p, p.active, xp=np))
        rows.append(s)
    history = model.STATE_TYPE(*(np.stack([getattr(r, k) for r in rows]) for k in model.STATE_AXES))
    diagnostics = model.check_values(history, spec, steps=np.arange(steps + 1), layout=p)
    return model, p, times, history, s, diagnostics


def _dynamic_area_spec(insertion_schedule, water_schedule, *, dt=5e-4, end=0.004, pf_m_s=3e-5):
    raw = _minimal_osmometer_cell(dt=dt, end=end)
    raw = cs.frozen_definition(
        fixtures.with_water(raw, pf_m_s=pf_m_s, bulk_modulus_Pa=60.0, pressure_offset_Pa=40.0)
    )
    water_op = raw["model"]["operators"][0]
    raw["model"]["operators"] = [
        dict(law="cells.operator.membrane_entity_state@1", populations=[]),
        dict(
            law="cells.operator.scheduled_membrane_insertion@2",
            patches=[
                dict(
                    membrane_id="membrane_0",
                    specific_capacitance_F_per_m2=0.05,
                    population_densities_per_m2={},
                )
            ],
        ),
        water_op,
    ]
    raw["experiment"]["insertion_controls"] = [
        dict(
            membrane_id="membrane_0",
            onset_time=None,
            schedule=[dict(time=t, rate_m2_per_s=r) for t, r in insertion_schedule],
        )
    ]
    raw["experiment"]["water_controls"] = [
        dict(
            membrane_id="membrane_0",
            schedule=[dict(time=t, availability=a) for t, a in water_schedule],
        )
    ]
    raw["experiment"]["observation_times"] = [0.0, round(end / 2, 6), end]
    return raw


def test_dynamic_membrane_area_conductance_scaling_and_energy_closure():
    """FR-65/FR-73 Phase A2 (lifting R14): cells.operator.ideal_osmosis_linear_compliance_water@1
    composes with cells.operator.membrane_entity_state@1 +
    cells.operator.scheduled_membrane_insertion@2, scaling osmotic conductance dynamically as
    1e15 * view.membrane_area * Lp (2x area -> 2x flux & 2x dissipation) with exact energy and
    water conservation, and enforces the C2 split-stage order rule."""
    probe = _minimal_osmometer_cell()
    a0 = probe["model"]["membranes"][0]["area_m2"]
    t_open, end, dt = 0.0005, 0.001, 2.5e-4

    # Run A: double area [0, 0.002] while water closed, then open water [0.002, 0.004].
    spec_a = parse_spec(
        _dynamic_area_spec(
            [(0.0, a0 / t_open), (t_open, 0.0)],
            [(0.0, 0.0), (t_open, 1.0)],
            dt=dt,
            end=end,
        )
    )
    # Run B: fixed A0 control with identical water opening schedule.
    spec_b = parse_spec(
        _dynamic_area_spec([(0.0, 0.0)], [(0.0, 0.0), (t_open, 1.0)], dt=dt, end=end)
    )
    # Run C: simultaneous membrane insertion and osmotic water flow.
    spec_c = parse_spec(
        _dynamic_area_spec([(0.0, 0.5 * a0 / end)], [(0.0, 1.0)], dt=dt, end=end)
    )

    ma, pa, ta, ha, sa, da = _host_strang_run(spec_a)
    mb, pb, tb, hb, _, _ = _host_strang_run(spec_b)
    mc, pc, tc, hc, sc, dc = _host_strang_run(spec_c)

    obs_a = ma.observe_history(ta, ha, pa, [0.0, t_open, end], spec_a)
    obs_b = mb.observe_history(tb, hb, pb, [0.0, t_open, end], spec_b)
    obs_c = mc.observe_history(tc, hc, pc, [0.0, t_open, end], spec_c)

    # At t_open (index 1): area is 2x A0, volumes & amounts match -> flux and heat are exactly 2x.
    assert float(obs_a.membrane_area_m2[1, 0]) == pytest.approx(2.0 * a0, rel=1e-14)
    assert float(obs_b.membrane_area_m2[1, 0]) == pytest.approx(a0, rel=1e-15)
    assert abs(float(obs_b.water_flow_pL_s[1, 0])) > 0.0
    assert float(obs_a.water_flow_pL_s[1, 0]) == pytest.approx(
        2.0 * float(obs_b.water_flow_pL_s[1, 0]), rel=1e-14
    )
    assert float(obs_a.water_dissipation_pJ_s[1, 0]) == pytest.approx(
        2.0 * float(obs_b.water_dissipation_pJ_s[1, 0]), rel=1e-14
    )

    # Simultaneous growth + water: Q(t) = 1e15 * A(t) * Lp * (psi_cell - psi_bath) at every sample.
    lp = spec_c.model.operators[2].membranes[0].hydraulic_permeability_m_per_Pa_s
    for idx in range(len(obs_c.water_flow_pL_s)):
        expected_q = (
            1e15
            * float(obs_c.membrane_area_m2[idx, 0])
            * lp
            * (float(obs_c.water_potential_Pa[idx, 0]) - float(obs_c.water_potential_Pa[idx, 1]))
        )
        assert float(obs_c.water_flow_pL_s[idx, 0]) == pytest.approx(expected_q, rel=1e-13)

    # Exact energy (< 1e-12 pJ) and water conservation across both runs.
    assert abs(float(ma.balances(sa, pa)["energy"])) < 1e-12
    assert abs(float(mc.balances(sc, pc)["energy"])) < 1e-12
    assert da["max_cell_water_balance_error_pL"] < 1e-14
    assert dc["max_global_water_balance_error_pL"] < 1e-14

    # JAX/NumPy parity on dynamic-area water_step (single lightweight jit of water_step).
    mid_state = ma.STATE_TYPE(*(ha[k][2] for k in range(len(ha))))
    mid_view = ma._view_for(ma.operators[2], pa, xp=np)(mid_state)
    np_step, np_ok = ow.water_step(mid_state, 0.5 * dt, np.array([1.0]), pa, view=mid_view, xp=np)
    jax_step, jax_ok = jax.jit(ow.water_step)(
        mid_state, 0.5 * dt, jnp.array([1.0]), pa, view=mid_view
    )
    assert bool(np_ok) and bool(jax_ok)
    assert abs(float(jax_step.volume_increment_pL[0]) - float(np_step.volume_increment_pL[0])) < 1e-15

    # C2 order refusal: water declared before insertion@2 is refused.
    bad_order = _dynamic_area_spec([(0.0, 0.0)], [(0.0, 1.0)], dt=dt, end=end)
    bad_order["model"]["operators"] = [
        bad_order["model"]["operators"][0],
        bad_order["model"]["operators"][2],
        bad_order["model"]["operators"][1],
    ]
    with pytest.raises(ConfigError, match="reads the view membrane_area at stage split before"):
        parse_spec(bad_order)


def _buffered_water_world(
    mode,
    *,
    direction="swell",
    buffered_bath=False,
    buffered_osmolarity=True,
    dt=2e-4,
    end=8e-4,
    pf_m_s=3e-5,
    solver=None,
):
    """Construct a buffered cell + held bath world for either ``v1_two_buffers``
    (cells.kind.rapid_proton_buffer@1 with B1/B2) or ``general_two_ligands``
    (cells.binding.rapid_binding@1 with H/Mg on ATP)."""
    chosen_solver = (
        solver
        if solver is not None
        else (imex.ARS222_ID if mode == "v1_two_buffers" else imex.EULER_ID)
    )
    raw = _minimal_osmometer_cell(dt=dt, end=end, solver=chosen_solver)
    m = raw["model"]
    m["standard_concentration_mM"] = _C0_MM
    for s in m["species"]:
        s["standard_mu_RT"] = 0.0
    cell = m["cells"][0]
    bath = m["extracellular"][0]
    v0, vb = cell["volume_pL"], bath["volume_pL"]

    # Shift bath osmolarity electroneutrally to produce clean swelling (cell hypertonic) or
    # shrinking (cell hypotonic) well inside (0.5 V0, 2.0 V0).
    if direction == "shrink":
        bath["initial_amount_fmol"]["Na"] += 110.0 * vb
        bath["initial_amount_fmol"]["M"] += 110.0 * vb

    if mode == "v1_two_buffers":
        pks = (6.8, 7.6)
        b_concs = (30.0, 25.0)
        h0 = _h_mM(7.0)
        ks = tuple(_h_mM(pk) for pk in pks)
        heq = h0 + sum(b * h0 / (h0 + k) for b, k in zip(b_concs, ks, strict=True))
        m["species"] += [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(
                id="B1", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pks[0] * _LN10
            ),
            dict(
                id="B2", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pks[1] * _LN10
            ),
        ]
        cell["initial_amount_fmol"] |= dict(H=heq * v0, B1=b_concs[0] * v0, B2=b_concs[1] * v0)
        cell["fixed_charge_equivalent_fmol"] -= (heq - sum(b_concs)) * v0
        if buffered_bath:
            hb0 = _h_mM(7.4)
            bb = (15.0, 10.0)
            hb_eq = hb0 + sum(b * hb0 / (hb0 + k) for b, k in zip(bb, ks, strict=True))
            bath["initial_amount_fmol"] |= dict(H=hb_eq * vb, B1=bb[0] * vb, B2=bb[1] * vb)
            bath["fixed_charge_equivalent_fmol"] -= (hb_eq - sum(bb)) * vb
            buf_map = {cell["id"]: ["B1", "B2"], bath["id"]: ["B1", "B2"]}
        else:
            bath["initial_amount_fmol"] |= dict(H=_h_mM(7.4) * vb, B1=1e-9 * vb, B2=1e-9 * vb)
            bath["fixed_charge_equivalent_fmol"] -= (_h_mM(7.4) - 2e-9) * vb
            buf_map = {cell["id"]: ["B1", "B2"]}
        for patch in m["membranes"]:
            patch["permeability_m_per_s"] |= dict(H=0.0, B1=0.0, B2=0.0)
        raw["execution"]["material_balance_atol_fmol"] |= dict(H=1e-10, B1=1e-10, B2=1e-10)
        m[proton_buffer.MODEL_KEY] = [
            dict(
                read_id="cells.kind.rapid_proton_buffer@1",
                proton_row="H",
                buffers=buf_map,
                k_on_per_mM_s={"B1": 1e7, "B2": 1e7},
            )
        ]
    else:
        assert mode == "general_two_ligands"
        h0, mg0, b_atp = _h_mM(7.0), 1.0, 25.0
        bh = 10.0**6.95 / _C0_MM
        bmg = 10.0**4.0 / _C0_MM
        bh2 = 10.0**11.0 / (_C0_MM**2)
        part = 1.0 + bh * h0 + bmg * mg0 + bh2 * h0 * h0
        h_tot = h0 + b_atp * (bh * h0 + 2.0 * bh2 * h0 * h0) / part
        mg_tot = mg0 + b_atp * (bmg * mg0) / part
        m["species"] += [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="Mg", valence=2, standard_mu_RT=0.0),
            dict(
                id="ATP",
                valence=-4,
                standard_mu_RT=0.0,
                forms=[
                    dict(id="HATP", counts={"H": 1}, standard_mu_RT=-6.95 * _LN10, valence=-3),
                    dict(id="MgATP", counts={"Mg": 1}, standard_mu_RT=-4.0 * _LN10, valence=-2),
                    dict(id="H2ATP", counts={"H": 2}, standard_mu_RT=-11.0 * _LN10, valence=-2),
                ],
            ),
        ]
        cell["initial_amount_fmol"] |= dict(H=h_tot * v0, Mg=mg_tot * v0, ATP=b_atp * v0)
        cell["fixed_charge_equivalent_fmol"] -= (h_tot + 2.0 * mg_tot - 4.0 * b_atp) * v0
        bath["initial_amount_fmol"] |= dict(H=_h_mM(7.4) * vb, Mg=1.0 * vb, ATP=1e-9 * vb)
        bath["fixed_charge_equivalent_fmol"] -= (_h_mM(7.4) + 2.0 - 4e-9) * vb
        for patch in m["membranes"]:
            patch["permeability_m_per_s"] |= dict(H=0.0, Mg=0.0, ATP=0.0)
        raw["execution"]["material_balance_atol_fmol"] |= dict(H=1e-10, Mg=1e-10, ATP=1e-10)
        m[proton_buffer.MODEL_KEY] = [
            dict(
                read_id="cells.binding.rapid_binding@1",
                ligand_rows=["H", "Mg"],
                proton_row="H",
                binders={cell["id"]: ["ATP"]},
                k_on_per_mM_s={"ATP": {"H": 1e7, "Mg": 1e5}},
            )
        ]

    raw = cs.frozen_definition(
        fixtures.with_water(raw, pf_m_s=pf_m_s, bulk_modulus_Pa=60.0, pressure_offset_Pa=40.0)
    )
    if buffered_osmolarity is not None:
        raw["model"]["operators"][0]["buffered_osmolarity"] = buffered_osmolarity
    raw["experiment"]["observation_times"] = [0.0, end]
    return raw


def _independent_buffered_ref(mode, spec):
    """Independent SciPy reference (zero engine buffer/gauge code) for free ligands, Pi_buf(V),
    equilibrium volume V_eq, and quadrature work Psi_ref(V0 -> V)."""
    m = spec.model
    temp = m.temperature_K
    ids = list(m.species_ids)
    cell = m.cells[0]
    bath = m.extracellular[0]
    n_cell = {s: float(a) for s, a in zip(ids, cell.initial_amount_fmol, strict=True)}
    n_bath = {s: float(a) for s, a in zip(ids, bath.initial_amount_fmol, strict=True)}
    v0, vb = float(cell.volume_pL), float(bath.volume_pL)
    comp = m.operators[0].compartments[0]
    k_mod, v_ref, p_off = comp.bulk_modulus_Pa, comp.reference_volume_pL, comp.pressure_offset_Pa
    p_bath = m.operators[0].baths[0].hydrostatic_pressure_Pa
    g0 = 1e15 * m.membranes[0].area_m2 * m.operators[0].membranes[0].hydraulic_permeability_m_per_Pa_s

    if mode == "v1_two_buffers":
        k1, k2 = _h_mM(6.8), _h_mM(7.6)
        n_other = sum(v for k, v in n_cell.items() if k != "H") + comp.impermeant_amount_fmol

        def free_cell(vol):
            t_h, b1, b2 = n_cell["H"] / vol, n_cell["B1"] / vol, n_cell["B2"] / vol
            h = brentq(
                lambda x: x + b1 * x / (x + k1) + b2 * x / (x + k2) - t_h,
                1e-30,
                t_h,
                xtol=1e-15,
                rtol=1e-15,
            )
            return (h,)

        def pi_cell(vol):
            (h,) = free_cell(vol)
            return R * temp * (n_other / vol + h)

        def pi_bath():
            # Handles both unbuffered and buffered held baths independently.
            kind_decl = dict(m.kinds)[proton_buffer.KIND_ID]
            bath_bufs = dict(kind_decl.buffers).get(bath.id, ())
            if not bath_bufs:
                return R * temp * sum(n_bath.values()) / vb
            t_h, b1, b2 = n_bath["H"] / vb, n_bath["B1"] / vb, n_bath["B2"] / vb
            h = brentq(
                lambda x: x + b1 * x / (x + k1) + b2 * x / (x + k2) - t_h,
                1e-30,
                t_h,
                xtol=1e-15,
                rtol=1e-15,
            )
            return R * temp * (sum(v for k, v in n_bath.items() if k != "H") / vb + h)

    else:
        bh = 10.0**6.95 / _C0_MM
        bmg = 10.0**4.0 / _C0_MM
        bh2 = 10.0**11.0 / (_C0_MM**2)
        n_other = sum(v for k, v in n_cell.items() if k not in ("H", "Mg")) + comp.impermeant_amount_fmol

        def free_cell(vol):
            t_h, t_mg, b = n_cell["H"] / vol, n_cell["Mg"] / vol, n_cell["ATP"] / vol

            def res(u):
                xh, xmg = math.exp(u[0]), math.exp(u[1])
                part = 1.0 + bh * xh + bmg * xmg + bh2 * xh * xh
                return [
                    xh + b * (bh * xh + 2.0 * bh2 * xh * xh) / part - t_h,
                    xmg + b * (bmg * xmg) / part - t_mg,
                ]

            sol = root(res, [math.log(_h_mM(7.0)), math.log(1.0)], method="hybr", tol=1e-14)
            assert max(abs(r) for r in res(sol.x)) < 1e-13
            return (math.exp(sol.x[0]), math.exp(sol.x[1]))

        def pi_cell(vol):
            xh, xmg = free_cell(vol)
            return R * temp * (n_other / vol + xh + xmg)

        def pi_bath():
            return R * temp * sum(n_bath.values()) / vb

    psi_bath = p_bath - pi_bath()

    def psi_cell(vol):
        return k_mod * (vol / v_ref - 1.0) + p_off - pi_cell(vol)

    v_eq = brentq(
        lambda vol: psi_cell(vol) - psi_bath,
        comp.minimum_volume_pL,
        comp.maximum_volume_pL,
        xtol=1e-15,
        rtol=1e-15,
    )

    def psi_work_quad(v_target):
        val, err = quad(lambda vol: -1e-3 * pi_cell(vol), v0, v_target, epsabs=1e-15, epsrel=1e-13)
        assert err < 1e-12 * max(1.0, abs(val))
        return val

    def ode_v(end_time):
        sol = solve_ivp(
            lambda _t, y: [-g0 * (psi_cell(y[0]) - psi_bath)],
            (0.0, end_time),
            [v0],
            method="DOP853",
            rtol=1e-13,
            atol=1e-15,
        )
        assert sol.success
        return float(sol.y[0, -1])

    return dict(
        free_cell=free_cell,
        pi_cell=pi_cell,
        psi_bath=psi_bath,
        v_eq=v_eq,
        psi_work_quad=psi_work_quad,
        ode_v=ode_v,
    )


@pytest.mark.parametrize("mode", ["v1_two_buffers", "general_two_ligands"])
def test_buffered_osmotic_water_equilibrium_quadrature_energy_and_refinement(mode):
    """FR-65/FR-73 Phase A2 (lifting R5 & R7): buffered swelling and shrinking beside
    cells.kind.rapid_proton_buffer@1 (2 buffers) and cells.binding.rapid_binding@1 (2 ligands
    H/Mg on ATP) close composite energy to < 1e-12 pJ, match independent SciPy equilibrium
    volume, pH(V), and quadrature work to < 1e-12, show clean 2nd-order step refinement, and
    enforce opt-in declaration and refusal guards."""
    # Opt-in declaration round-trip and refusal guards.
    step_end = 4e-4 if mode == "v1_two_buffers" else 2e-4
    raw_swell = _buffered_water_world(mode, direction="swell", dt=2e-4, end=step_end)
    spec_swell = parse_spec(raw_swell)
    assert type(spec_swell.model.operators[0]) is ow.BufferedWater
    assert spec_swell.to_dict()["model"]["operators"][0]["buffered_osmolarity"] is True

    raw_default = _buffered_water_world(mode, buffered_osmolarity=None)
    with pytest.raises(ConfigError, match="sums every stored row as free particles"):
        parse_spec(raw_default)
    if mode == "v1_two_buffers":
        assert parse_spec(spec_swell.to_dict()) == spec_swell
        raw_bad_flag = _buffered_water_world(mode, buffered_osmolarity="yes")
        with pytest.raises(ConfigError, match="buffered_osmolarity must be a boolean"):
            parse_spec(raw_bad_flag)
        raw_gpu = _buffered_water_world(mode)
        raw_gpu["execution"]["backend"] = "gpu"
        with pytest.raises(ConfigError, match="cpu backend|has no derivative"):
            parse_spec(raw_gpu)

    # Swelling and shrinking directions both close composite energy to < 1e-12 pJ.
    spec_shrink = parse_spec(_buffered_water_world(mode, direction="shrink", dt=2e-4, end=step_end))
    swell_ctx = None
    for spec, expected_sign in ((spec_swell, 1.0), (spec_shrink, -1.0)):
        ref = _independent_buffered_ref(mode, spec)
        model, p, _, _, final_state, _ = _host_strang_run(spec)
        dv = float(final_state.volume_increment_pL[0])
        assert dv * expected_sign > 0.0
        assert abs(float(model.balances(final_state, p)["energy"])) < 1e-12

        # Exact engine equilibrium volume V_eq, pH(V_eq) / pMg(V_eq), and quadrature Psi_cell vs SciPy.
        v0 = float(p.volume[0])
        comp = spec.model.operators[0].compartments[0]
        state0, _ = model.initial_values(spec)
        if swell_ctx is None:
            swell_ctx = (model, p, state0, ref)

        def engine_flow(vol, _st=state0, _v0=v0, _p=p):
            st = _st._replace(volume_increment_pL=np.array([vol - _v0]))
            return float(ow.water_rates(st, np.array([1.0]), _p, xp=np).flow[0])

        lo = max(comp.minimum_volume_pL, ref["v_eq"] * (1.0 - 1e-9))
        hi = min(comp.maximum_volume_pL, ref["v_eq"] * (1.0 + 1e-9))
        v_eq_engine = brentq(engine_flow, lo, hi, xtol=1e-14, rtol=1e-13)
        assert v_eq_engine == pytest.approx(ref["v_eq"], rel=1e-12, abs=1e-14)
        assert abs(engine_flow(ref["v_eq"])) < 1e-13

        st_eq = state0._replace(volume_increment_pL=np.array([v_eq_engine - v0]))
        view_eq = model.view(p, st_eq, xp=np)
        inner_eq = model.inner.inner_state(st_eq)
        if mode == "v1_two_buffers":
            _, ph_eng = proton_buffer.readouts(inner_eq, inner_eq, None, None, view_eq, xp=np)
            ph_ref = -math.log10(ref["free_cell"](ref["v_eq"])[0] / _C0_MM)
            assert abs(float(ph_eng[0]) - ph_ref) < 1e-12
        else:
            (free_eng,) = proton_buffer.readouts(inner_eq, inner_eq, None, None, view_eq, xp=np)
            xh_ref, xmg_ref = ref["free_cell"](ref["v_eq"])
            assert (
                abs(-math.log10(float(free_eng[0, 0]) / _C0_MM) - (-math.log10(xh_ref / _C0_MM)))
                < 1e-12
            )
            assert (
                abs(-math.log10(float(free_eng[1, 0]) / _C0_MM) - (-math.log10(xmg_ref / _C0_MM)))
                < 1e-12
            )

        # Exact volume-gauge free energy Psi_cell(n; V0 -> V_eq) vs scipy.integrate.quad.
        psi_engine, _, ok_psi = ow._buffered_volume_change_pJ(
            ow.amounts(st_eq, p, xp=np),
            np.r_[p.volume, p.extracellular_volume],
            ow.volumes(st_eq, p, xp=np),
            p.water_temperature_K,
            p.water_impermeant_amount_fmol,
            ow.finite_nodes(p, xp=np),
            p,
            xp=np,
        )
        assert bool(ok_psi[0])
        psi_ref = ref["psi_work_quad"](v_eq_engine)
        assert float(psi_engine[0]) == pytest.approx(psi_ref, rel=1e-12, abs=1e-14)

    # 2nd-order refinement (dt, dt/2, dt/4) on buffered swelling (reuses spec_swell; 2*h*rate <= 0.05).
    mod_s, p_s, st_s, ref_s = swell_ctx
    avail_on = np.array([1.0])
    horizon = 0.2
    v_exact = ref_s["ode_v"](horizon)
    ph_exact = -math.log10(ref_s["free_cell"](v_exact)[0] / _C0_MM)
    v_errs, ph_nums, ph_errs, e_errs = [], [], [], []
    for n_steps in (1, 2, 4):
        dt_step = horizon / n_steps
        fin = st_s
        for _ in range(n_steps):
            fin, ok = ow.water_step(fin, dt_step, avail_on, p_s, xp=np)
            assert bool(ok)
        if n_steps == 4:
            mod_s.check_values(fin, spec_swell, steps=[n_steps], layout=p_s)
        v_num = float(p_s.volume[0] + fin.volume_increment_pL[0])
        view_fin = mod_s.view(p_s, fin, xp=np)
        inner_fin = mod_s.inner.inner_state(fin)
        if mode == "v1_two_buffers":
            _, ph_num_arr = proton_buffer.readouts(inner_fin, inner_fin, None, None, view_fin, xp=np)
            ph_num = float(ph_num_arr[0])
        else:
            (free_num,) = proton_buffer.readouts(inner_fin, inner_fin, None, None, view_fin, xp=np)
            ph_num = -math.log10(float(free_num[0, 0]) / _C0_MM)
        v_errs.append(abs(v_num - v_exact))
        ph_nums.append(ph_num)
        ph_errs.append(abs(ph_num - ph_exact))
        e_errs.append(abs(float(mod_s.balances(fin, p_s)["energy"])))
    assert 3.5 < v_errs[0] / v_errs[1] < 4.5 and 3.5 < v_errs[1] / v_errs[2] < 4.5
    assert 3.5 < abs(ph_nums[0] - ph_nums[1]) / abs(ph_nums[1] - ph_nums[2]) < 4.5
    assert ph_errs[0] > ph_errs[1] > ph_errs[2] and ph_errs[2] < 1e-8
    assert 3.5 < e_errs[0] / e_errs[1] < 4.5 and 3.5 < e_errs[1] / e_errs[2] < 4.5

    # Buffered held bath (v1): water_bath_potential_Pa matches independent Pi_buf, not H_tot.
    if mode == "v1_two_buffers":
        spec_bb = parse_spec(_buffered_water_world(mode, buffered_bath=True, dt=2e-4, end=4e-4))
        ref_bb = _independent_buffered_ref(mode, spec_bb)
        mod_bb, p_bb, _, _, fin_bb, _ = _host_strang_run(spec_bb)
        assert float(p_bb.water_bath_potential_Pa[0]) == pytest.approx(ref_bb["psi_bath"], rel=1e-13)
        assert abs(float(mod_bb.balances(fin_bb, p_bb)["energy"])) < 1e-12

    # JAX static-shape traceability of water_step & water_ledgers and host/device energy parity.
    ctrl_arr = cs.control_values(spec_swell, [0.0])
    ctrl_s = mod_s.CONTROL_TYPE(*(np.asarray(v[0]) for v in ctrl_arr))
    w_jaxpr = jax.make_jaxpr(ow.water_step)(st_s, 1e-4, ctrl_s.water, p_s)
    l_jaxpr = jax.make_jaxpr(lambda r, lay: ow.water_ledgers(r, lay, xp=jnp))(st_s, p_s)
    assert len(w_jaxpr.jaxpr.eqns) > 0 and len(l_jaxpr.jaxpr.eqns) > 0
    if mode == "v1_two_buffers":
        moved_s, ok_s = ow.water_step(st_s, 1e-4, ctrl_s.water, p_s, xp=np)
        assert bool(ok_s)
        host_e = float(ow.water_ledgers(moved_s, p_s, xp=np)[0])
        dev_e = float(jax.jit(lambda r: ow.water_ledgers(r, p_s, xp=jnp))(moved_s)[0])
        assert abs(host_e - dev_e) < 1e-13


def test_planted_failure_1_double_counted_htot_osmolarity_and_missing_bridge(monkeypatch):
    """FR-65/FR-73 Phase A2 Planted Failure 1 (and bridge plant): double-counting bound protons
    (using stored H_tot instead of free x_H in Pi_buf) fails decisively against both independent
    equilibrium volume (> 5% error) and the composite energy ledger (NumericalError)."""
    spec = parse_spec(_buffered_water_world("v1_two_buffers", direction="swell", dt=2e-4, end=8e-4))
    ref = _independent_buffered_ref("v1_two_buffers", spec)
    model = get_model(spec.model)
    state0, p = model.initial_values(spec)
    v0 = float(p.volume[0])
    comp = spec.model.operators[0].compartments[0]

    def wrong_pi_pa(amount_fmol, volume_pL, temperature_K, imperm_fmol, active_mask, _p, *, xp):
        active = xp.asarray(active_mask, dtype=bool)
        vol = xp.where(active, volume_pL, 1.0)
        tot = xp.sum(xp.asarray(amount_fmol, dtype=xp.float64), axis=0) + xp.asarray(
            imperm_fmol, dtype=xp.float64
        )
        return xp.where(active, R * temperature_K * tot / vol, 0.0), xp.ones_like(active, dtype=bool)

    # 1. Equilibrium failure under double-counted H_tot (> 5% wrong volume).
    monkeypatch.setattr(ow, "_buffered_osmotic_pressure_Pa", wrong_pi_pa)
    v_eq_wrong = brentq(
        lambda vol: float(
            ow.water_rates(
                state0._replace(volume_increment_pL=np.array([vol - v0])),
                np.array([1.0]),
                p,
                xp=np,
            ).flow[0]
        ),
        comp.minimum_volume_pL,
        comp.maximum_volume_pL,
        xtol=1e-14,
    )
    assert abs(v_eq_wrong - ref["v_eq"]) / ref["v_eq"] > 0.05

    # 2. Composite energy ledger refusal under double-counted H_tot driving pressure.
    with pytest.raises(NumericalError, match="accounting failed: energy"):
        _host_strang_run(spec)
    monkeypatch.undo()

    # 3. Missing cell volume-gauge bridge Psi_cell also triggers energy ledger refusal.
    def zero_bridge(amount_fmol, v0_pL, v1_pL, temperature_K, imperm_fmol, finite_mask, _p, *, xp):
        zeros = xp.zeros_like(xp.asarray(v0_pL, dtype=xp.float64))
        return zeros, zeros, xp.ones_like(xp.asarray(finite_mask, dtype=bool))

    monkeypatch.setattr(ow, "_buffered_volume_change_pJ", zero_bridge)
    with pytest.raises(NumericalError, match="accounting failed: energy"):
        _host_strang_run(spec)


@pytest.mark.parametrize("world", ("water_on", "osmometer", "rk4_coupled", "route_on"))
def test_d148_static_absence_on_unbuffered_fixed_area_water_worlds(world):
    """D148 static-absence guard: existing unbuffered fixed-area water worlds take the exact
    untouched @1 path (plain Water declaration, no buffered_osmolarity serialized, OsmoticWater
    absent from view_readers, _has_buffer False, and clean jaxpr tracing)."""
    spec = parse_spec(cs.frozen_definition(WORLDS[world]()))
    model = get_model(spec.model)
    water_op = next(op for op in model.operators if op.LAW_ID == ow.LAW_ID)
    water_decl = next(d for d in spec.model.operators if d.law == ow.LAW_ID)
    assert type(water_decl) is water_spec.Water
    assert "buffered_osmolarity" not in spec.to_dict()["model"]["operators"][0]
    assert water_op not in model.view_readers
    state, p = model.initial_values(spec)
    assert not ow._has_buffer(p)
    if world == "water_on":
        ctrls = cs.control_values(spec, [0.0])
        ctrl = model.CONTROL_TYPE(*(np.asarray(v[0]) for v in ctrls))
        jaxpr = jax.make_jaxpr(model.checked_step)(state, spec.execution.dt, ctrl, p, p.active)
        assert len(jaxpr.jaxpr.eqns) > 0
