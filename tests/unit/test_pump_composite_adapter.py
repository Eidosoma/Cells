"""The @3 entity adapter's derived field arrays (design §3.3, §3.7, §3.8).

refresh_field selects the bound arrays bitwise when no capacitance or mask
changed; otherwise it recomputes the capacitor reduction and its Cholesky factor
(on the device or the host) and agrees with surface_field.bind on the changed
definition to rounding (the host accumulates patch capacitances sequentially).
A definition with floating capacitor components is refused for a field-input
provider. No S1 operator provides a field input, so this path is not exercised
in a run yet (division's insertion operator, S2, is its first user).
"""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.models import pump_composite_adapter as pump3
from cells.models import surface_pump_v3
from cells.numerics import surface_imex as imex
from tests import membrane_insertion_fixtures as ifx
from tests import partition_fixtures as pfx
from tests.unit import test_restricted_lumen as lumen_tests
from tests.unit import test_restricted_lumen_v2 as lumen2_tests
from validation.tissue import cell_replacement_fixtures as fx
from validation.tissue import surface_pump_v3_fixtures as v3fx


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def layout(raw):
    return pump3.inner_layout(surface_pump_v3.initial_values(parse_spec(raw))[1])


def sheet():
    raw = fx.heredity_sheet(1, 0, end_time=0.01)
    raw["experiment"]["observation_times"] = [0.0, 0.01]
    return raw


def test_unchanged_inputs_select_the_bound_arrays_bitwise():
    q = layout(sheet())
    for xp in (np, jnp):
        refreshed = pump3.refresh_field(jax.tree.map(xp.asarray, q), q, xp=xp)
        for name in pump3.DERIVED_FIELD_ARRAYS:
            a, b = np.asarray(getattr(refreshed, name)), np.asarray(getattr(q, name))
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name


def test_recomputed_arrays_are_the_host_binding():
    q = layout(sheet())
    for xp in (np, jnp):
        arrays, finite = pump3.field_arrays(jax.tree.map(xp.asarray, q), xp=xp)
        assert bool(finite)
        for name, value in arrays.items():
            np.testing.assert_allclose(
                np.asarray(value, dtype=float),
                np.asarray(getattr(q, name), dtype=float),
                rtol=1e-14,
                atol=0,
                err_msg=name,
            )


def test_a_changed_capacitance_refreshes_to_the_changed_binding():
    raw = sheet()
    changed = copy.deepcopy(raw)
    changed["model"]["membranes"][2]["capacitance_F"] *= 1.25
    bound, target = layout(raw), layout(changed)
    q = bound._replace(membrane_capacitance=target.membrane_capacitance)
    for xp, refresh in ((np, pump3.refresh_field), (jnp, jax.jit(pump3.refresh_field))):
        if xp is np:
            refreshed = refresh(q, bound, xp=np)
        else:
            refreshed = refresh(jax.tree.map(jnp.asarray, q), jax.tree.map(jnp.asarray, bound))
        for name in pump3.DERIVED_FIELD_ARRAYS:
            np.testing.assert_allclose(
                np.asarray(getattr(refreshed, name), dtype=float),
                np.asarray(getattr(target, name), dtype=float),
                rtol=1e-14,
                atol=1e-300,
                err_msg=name,
            )


def nodes(p):
    return p.active.size + p.outside_active.size


def test_floating_components_are_refused_for_a_field_input_provider():
    p = surface_pump_v3.initial_values(parse_spec(sheet()))[1]
    pump3.check_field_inputs(p, nodes(p))
    raw = v3fx.definition("release", solver=imex.ARS222_ID)
    p = surface_pump_v3.initial_values(parse_spec(raw))[1]
    with pytest.raises(ConfigError, match="reservoir"):
        pump3.check_field_inputs(p, nodes(p))


def test_a_field_input_provider_is_refused_above_the_node_cap():
    """Option (a) of v2 design §3: the per-step refactorisation is accepted up to 64 field
    nodes; the refusal names the two alternatives."""
    p = surface_pump_v3.initial_values(parse_spec(sheet()))[1]
    pump3.check_field_inputs(p, pump3.FIELD_INPUT_NODE_CAP)
    with pytest.raises(ConfigError, match=r"limited to 64 field nodes.*\(b\).*\(c\)"):
        pump3.check_field_inputs(p, pump3.FIELD_INPUT_NODE_CAP + 1)
    raw = sheet()  # The sparse field (FR-17 stage 1) binds no dense array to refresh.
    raw["execution"]["field_solver"] = (
        "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"
    )
    p = surface_pump_v3.initial_values(parse_spec(raw))[1]
    with pytest.raises(ConfigError, match=r"refused under \S*sparse_capacitive"):
        pump3.check_field_inputs(p, nodes(p))


def _bridge():
    return pfx.divided(bridge=("linear", 0.004))


def _insertion_2():
    return lumen2_tests.as_v2(ifx.with_operators(ifx.cleft_cell(), ifx.furrow_insertion()))


def _lumen_2():
    return lumen2_tests.as_v2(lumen_tests.world())


@pytest.mark.parametrize("solver", [imex.EULER_ID, imex.ARS222_ID])
@pytest.mark.parametrize("build", [pfx.divided, _bridge, _insertion_2, _lumen_2])
def test_a_live_field_input_provider_is_refused_at_the_parse_under_the_sparse_field(build, solver):
    """The refusal reads the declared field solver, so it comes before the binding that would
    refresh the view (D349's probe: an AttributeError from that binding, not this refusal)."""
    raw = copy.deepcopy(build())
    raw["execution"]["solver"] = solver
    raw["execution"]["field_solver"] = (
        "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"
    )
    words = r"refused under \S*sparse_capacitive.*which the sparse field does not bind"
    with pytest.raises(ConfigError, match=words):
        parse_spec(raw)


def _grounded_world_raw(
    n_cells,
    *,
    capacitances_F=None,
    v_m0=0.0,
    extra_free_outside_per_cell=0,
    cells_per_gauge=1,
    end_time=0.01,
    dt=0.001,
):
    """Minimal neutral grounded-finite @3 definition (single-gauge K=1, multi-gauge K>=2)."""
    from cells.laws.electrochemistry import CHARGE_PER_FMOL

    n_gauges = n_cells // cells_per_gauge
    assert n_gauges * cells_per_gauge == n_cells
    n_out = n_gauges * (1 + extra_free_outside_per_cell)
    caps = (
        [1e-11] * n_cells
        if capacitances_F is None
        else list(capacitances_F)
    )
    cells_list, ext_list, mem_list, mem_ctrls = [], [], [], []
    # Build gauge outside nodes first (indices 0..n_gauges-1), then any extra free outside nodes.
    gauge_ids = [f"o{g}" for g in range(n_gauges)]
    gauge_q = [0.0] * n_gauges
    for i in range(n_cells):
        g = i // cells_per_gauge
        q_c = caps[i] * v_m0
        gauge_q[g] -= q_c
        q_fmol = q_c / CHARGE_PER_FMOL
        cells_list.append(
            dict(
                id=f"c{i}",
                volume_pL=1.0,
                initial_amount_fmol=dict(Na=10.0, Cl=10.0),
                fixed_charge_equivalent_fmol=q_fmol,
                initial_charge_C=q_c,
            )
        )
        mem_list.append(
            dict(
                id=f"m{i}",
                inside=f"c{i}",
                outside=gauge_ids[g],
                area_m2=1e-9,
                capacitance_F=caps[i],
                permeability_m_per_s=dict(Na=0.0, Cl=0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        )
        mem_ctrls.append(dict(membrane_id=f"m{i}", schedule=[dict(time=0.0, availability=1.0)]))

    for g in range(n_gauges):
        ext_list.append(
            dict(
                id=gauge_ids[g],
                volume_pL=1.0,
                initial_amount_fmol=dict(Na=10.0, Cl=10.0),
                fixed_charge_equivalent_fmol=gauge_q[g] / CHARGE_PER_FMOL,
                initial_charge_C=gauge_q[g],
                reservoir=False,
                boundary_potential_V=0.0,
            )
        )
    for g in range(n_gauges):
        for e in range(extra_free_outside_per_cell):
            oid = f"of_{g}_{e}"
            ext_list.append(
                dict(
                    id=oid,
                    volume_pL=1.0,
                    initial_amount_fmol=dict(Na=10.0, Cl=10.0),
                    fixed_charge_equivalent_fmol=0.0,
                    initial_charge_C=0.0,
                    reservoir=False,
                    boundary_potential_V=0.0,
                )
            )
            mid = f"mf_{g}_{e}"
            mem_list.append(
                dict(
                    id=mid,
                    inside=f"c{g * cells_per_gauge}",
                    outside=oid,
                    area_m2=1e-9,
                    capacitance_F=1e-11,
                    permeability_m_per_s=dict(Na=0.0, Cl=0.0),
                    law="cells.route.constant_field@1",
                    pump=None,
                    calcium_pump=None,
                )
            )
            mem_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))

    closure = (
        dict(
            law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
            gauge_reference=gauge_ids[0],
        )
        if n_gauges == 1
        else dict(
            law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
            gauge_reference=None,
            gauge_references=gauge_ids,
        )
    )
    return dict(
        schema_version=1,
        model=dict(
            id="cells.model.resolved_pump_tissue@3",
            temperature_K=310.0,
            standard_concentration_mM=1000.0,
            species=[
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            ],
            cells=cells_list,
            extracellular=ext_list,
            closure=closure,
            membranes=mem_list,
            channels=[],
            junctions=[],
            faces=[],
        ),
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, end_time],
            membrane_controls=mem_ctrls,
            channel_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, int(round(end_time / dt)) + 8),
            capacity=n_cells,
            extracellular_capacity=n_out,
            membrane_capacity=len(mem_list),
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=0,
            max_trace_bytes=1 << 24,
            jit=False,
            material_balance_atol_fmol=dict(Na=1e-10, Cl=1e-10),
        ),
    )


def test_grounded_finite_field_refresh_and_check_field_inputs():
    """FR-65/FR-73 Phase A0: grounded finite components (offset_free == False) are admitted by
    check_field_inputs and keep gauge nodes pinned at 0 V under field_arrays/refresh_field, while
    genuinely floating components remain refused."""
    # 1. Single-cell grounded finite {c0, o0}
    raw = _grounded_world_raw(1, capacitances_F=[1e-11], v_m0=-0.07)
    changed = copy.deepcopy(raw)
    changed["model"]["membranes"][0]["capacitance_F"] = 1.5e-11
    changed["model"]["cells"][0]["initial_charge_C"] *= 1.5
    changed["model"]["cells"][0]["fixed_charge_equivalent_fmol"] *= 1.5
    changed["model"]["extracellular"][0]["initial_charge_C"] *= 1.5
    changed["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"] *= 1.5

    bound = layout(raw)
    target = layout(changed)
    assert np.array_equal(bound.field_gauge_mask, [True])
    assert np.array_equal(bound.reservoir, [False])
    assert np.array_equal(bound.field_offset_free, [False])
    pump3.check_field_inputs(bound, nodes(bound))

    q = bound._replace(membrane_capacitance=target.membrane_capacitance)
    for xp, refresh in ((np, pump3.refresh_field), (jnp, jax.jit(pump3.refresh_field))):
        refreshed = (
            refresh(q, bound, xp=np)
            if xp is np
            else refresh(jax.tree.map(jnp.asarray, q), jax.tree.map(jnp.asarray, bound))
        )
        assert np.array_equal(np.asarray(refreshed.field_fixed), [False, True])
        for name in pump3.DERIVED_FIELD_ARRAYS:
            np.testing.assert_allclose(
                np.asarray(getattr(refreshed, name), dtype=float),
                np.asarray(getattr(target, name), dtype=float),
                rtol=1e-14,
                atol=0.0,
                err_msg=name,
            )

    # 2. Coupled grounded single-gauge with free outside node {c0, o0_gauge, of_0_0} (<= 64 nodes)
    raw_coupled = _grounded_world_raw(1, extra_free_outside_per_cell=1)
    changed_coupled = copy.deepcopy(raw_coupled)
    changed_coupled["model"]["membranes"][1]["capacitance_F"] = 2.5e-11
    b_c, t_c = layout(raw_coupled), layout(changed_coupled)
    assert np.array_equal(b_c.field_gauge_mask, [True, False])
    assert np.array_equal(b_c.field_offset_free, [False])
    pump3.check_field_inputs(b_c, nodes(b_c))
    with pytest.raises(ConfigError, match=r"limited to 64 field nodes"):
        pump3.check_field_inputs(b_c, pump3.FIELD_INPUT_NODE_CAP + 1)

    q_c = b_c._replace(membrane_capacitance=t_c.membrane_capacitance)
    for xp, refresh in ((np, pump3.refresh_field), (jnp, jax.jit(pump3.refresh_field))):
        refreshed = (
            refresh(q_c, b_c, xp=np)
            if xp is np
            else refresh(jax.tree.map(jnp.asarray, q_c), jax.tree.map(jnp.asarray, b_c))
        )
        for name in pump3.DERIVED_FIELD_ARRAYS:
            np.testing.assert_allclose(
                np.asarray(getattr(refreshed, name), dtype=float),
                np.asarray(getattr(t_c, name), dtype=float),
                rtol=1e-14,
                atol=1e-300,
                err_msg=name,
            )


def test_decoupled_multi_gauge_n128_diagonal_refresh_and_cap_lift():
    """FR-65/FR-73 Phase A0: N=128 decoupled single-cell grounded multi-gauge (256 field nodes)
    lifts FIELD_INPUT_NODE_CAP=64 via O(N) diagonal refresh (zero cholesky primitive in jaxpr)
    with exact parity against dense Cholesky and surface_field.bind, while coupled multi-cell
    multi-gauge worlds > 64 nodes stay refused."""
    n = 128
    caps0 = [1e-11 * (1.0 + 0.01 * (i % 13)) for i in range(n)]
    caps1 = [c * (1.25 if i % 3 == 0 else 1.0) for i, c in enumerate(caps0)]
    raw0 = _grounded_world_raw(n, capacitances_F=caps0)
    raw1 = _grounded_world_raw(n, capacitances_F=caps1)
    bound, target = layout(raw0), layout(raw1)

    assert nodes(bound) == 256 > pump3.FIELD_INPUT_NODE_CAP
    assert surface_pump_v3.field_is_decoupled_single_cell_multi_gauge(bound)
    pump3.check_field_inputs(bound, nodes(bound))

    # Negative control: multi-gauge with 2 cells per grounded component (> 64 nodes) stays refused
    raw_coupled_mg = _grounded_world_raw(68, cells_per_gauge=2)
    p_coupled_mg = layout(raw_coupled_mg)
    assert nodes(p_coupled_mg) == 102 > pump3.FIELD_INPUT_NODE_CAP
    assert not surface_pump_v3.field_is_decoupled_single_cell_multi_gauge(p_coupled_mg)
    with pytest.raises(ConfigError, match=r"limited to 64 field nodes"):
        pump3.check_field_inputs(p_coupled_mg, nodes(p_coupled_mg))

    # Diagonal refresh parity vs host surface_field.bind AND direct dense Cholesky
    q = bound._replace(membrane_capacitance=target.membrane_capacitance)
    dense_scale, dense_solve, dense_factor, dense_finite = pump3._dense_solve_factor(
        target.field_capacitor_matrix, target.field_fixed, xp=np
    )
    assert bool(dense_finite)
    for xp, refresh in ((np, pump3.refresh_field), (jnp, jax.jit(pump3.refresh_field))):
        refreshed = (
            refresh(q, bound, xp=np)
            if xp is np
            else refresh(jax.tree.map(jnp.asarray, q), jax.tree.map(jnp.asarray, bound))
        )
        for name in pump3.DERIVED_FIELD_ARRAYS:
            np.testing.assert_allclose(
                np.asarray(getattr(refreshed, name), dtype=float),
                np.asarray(getattr(target, name), dtype=float),
                rtol=1e-14,
                atol=0.0,
                err_msg=name,
            )
        np.testing.assert_allclose(
            np.asarray(refreshed.field_capacitor_scale), dense_scale, rtol=1e-14, atol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(refreshed.field_capacitor_solve_matrix), dense_solve, rtol=1e-14, atol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(refreshed.field_capacitor_factor), dense_factor, rtol=1e-14, atol=0.0
        )

    # Verify compiled jaxpr traces ZERO dense cholesky primitive at N=128
    jp = jax.make_jaxpr(lambda a, b: pump3.refresh_field(a, b, xp=jnp))(
        jax.tree.map(jnp.asarray, q), jax.tree.map(jnp.asarray, bound)
    )
    assert "cholesky" not in str(jp).lower()

    # Dormant subset closure on 16 slots preserves diagonal SPD factor & exact parity
    dormant = np.arange(n) >= (n - 16)
    q_closed = bound._replace(
        active=bound.active & ~dormant,
        outside_active=bound.outside_active & ~dormant,
        membrane_active=bound.membrane_active & ~dormant,
    )
    arr_c, fin_c = pump3.field_arrays(q_closed, xp=np)
    assert bool(fin_c)
    d_scale, d_solve, d_factor, d_fin = pump3._dense_solve_factor(
        arr_c["field_capacitor_matrix"], arr_c["field_fixed"], xp=np
    )
    assert bool(d_fin)
    np.testing.assert_allclose(arr_c["field_capacitor_scale"], d_scale, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(arr_c["field_capacitor_solve_matrix"], d_solve, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(arr_c["field_capacitor_factor"], d_factor, rtol=1e-14, atol=0.0)

    # Singular active cell (capacitance zeroed while cell stays active) fails closed cleanly
    bad_cap = np.asarray(bound.membrane_capacitance, dtype=float).copy()
    bad_cap[0] = 0.0
    _, fin_bad = pump3.field_arrays(bound._replace(membrane_capacitance=bad_cap), xp=np)
    assert not bool(fin_bad)


def test_reference1_expanding_capacitor_grounded_finite_port():
    """Reference 1 (docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md §4.3): single cell + grounded
    finite port (reservoir=False, gauge=True), Q_{c,0} = C_0 V_0, linear C_0 -> 2 C_0 via
    cells.operator.membrane_entity_state@1 + cells.operator.scheduled_membrane_insertion@2.

    Verifies exact analytical V_m(T) = V_0/2, Q_c + Q_o = 0, H_cap = (1/4) C_0 V_0^2,
    zero electrode charge booked, composite energy residual <= 1e-12 pJ, and JAX parity
    of fixed_charge_change + view_capacitor_terms (host stepping keeps Tier-1 cost < 1 s)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.execution.schedule import control_values
    from cells.registry.models import get_model

    c0 = 1e-11
    a0 = 1e-9
    v0 = -0.070
    n_steps = 10
    dt = 0.001
    t_end = n_steps * dt
    rate = a0 / t_end  # Linear A0 -> 2 A0, C0 -> 2 C0 over [0, t_end]

    base = _grounded_world_raw(1, capacitances_F=[c0], v_m0=v0, end_time=t_end, dt=dt)
    raw = cs.frozen_definition(base)
    raw["model"]["operators"] = [
        dict(law="cells.operator.membrane_entity_state@1", populations=[]),
        dict(
            law="cells.operator.scheduled_membrane_insertion@2",
            patches=[
                dict(
                    membrane_id="m0",
                    specific_capacitance_F_per_m2=c0 / a0,
                    population_densities_per_m2={},
                )
            ],
        ),
    ]
    raw["experiment"]["observation_times"] = [round(k * dt, 10) for k in range(n_steps + 1)]
    raw["experiment"]["insertion_controls"] = [
        dict(
            membrane_id="m0",
            onset_time=None,
            schedule=[dict(time=0.0, rate_m2_per_s=rate)],
        )
    ]

    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    ctrl = jax.tree.map(lambda a: np.asarray(a[0]), control_values(spec, [0.0]))
    op_ins = model.operators[1]
    for step in range(1, n_steps + 1):
        # Exact Strang-split composite step on host NumPy (half-step -> @3 IMEX -> half-step)
        state, ok1 = model._half_step(op_ins, state, 0.5 * dt, ctrl, p, xp=np)
        inner_st = model.inner.inner_state(state)
        inner_ctrl = model.control_view(ctrl, state, p, xp=np)
        view_mid = model.view(p, state, xp=np)
        moved, ok_mid = model.inner.imex_step(inner_st, dt, inner_ctrl, view_mid, xp=np)
        state = state._replace(**moved._asdict())
        state, ok2 = model._half_step(op_ins, state, 0.5 * dt, ctrl, p, xp=np)
        assert bool(ok1 and ok_mid and ok2), step
        ro = model.readouts(state, ctrl, p, xp=np)
        c_now = c0 * (1.0 + step / n_steps)
        vm_now = float(ro.field.rates.membrane_voltage_V[0])
        assert abs(vm_now - v0 * c0 / c_now) <= 1e-14 * abs(v0)

    final_state = state
    ro_final = model.readouts(final_state, ctrl, p, xp=np)

    # Exact analytical voltage V_m(T) = V_0 / 2
    vm_final = float(ro_final.field.rates.membrane_voltage_V[0])
    assert abs(vm_final - 0.5 * v0) <= 1e-14 * abs(v0), (vm_final, 0.5 * v0)

    # Exact two-plate charge neutrality Q_c + Q_o == 0 (no ionic transport, invariant charges)
    q_inc = np.asarray(
        pump3.tissue.charge_increment(
            model.inner.inner_state(final_state), model.inner.inner_layout(p), xp=np
        )
    )
    q_c = float(p.initial_cell_charge_C[0] + q_inc[0])
    q_o = float(p.initial_outside_charge_C[0] + q_inc[1])
    assert abs(q_c - c0 * v0) <= 1e-25
    assert abs(q_c + q_o) <= 1e-25

    # Exact analytical capacitor dissipation H_cap = (1/4) C_0 V_0^2 (in pJ)
    h_ref_pJ = 0.25e12 * c0 * v0**2
    h_actual_pJ = float(final_state.insertion_dissipated_energy_pJ[0])
    assert abs(h_actual_pJ - h_ref_pJ) <= 1e-13 * h_ref_pJ, (h_actual_pJ, h_ref_pJ)

    # Zero electrode charge & zero electrode work on grounded finite port
    assert float(final_state.electrode_charge_transferred_C[0]) == 0.0
    assert float(final_state.insertion_image_charge_C[0]) == 0.0
    assert float(final_state.electrode_work_pJ[0]) == 0.0

    # Composite energy residual <= 1e-12 pJ (and all ledgers pass check_values)
    ledgers = model.balances(final_state, p)
    assert abs(float(ledgers["energy"])) <= 1e-12, ledgers["energy"]
    assert abs(float(ledgers["electrode"][0])) <= 1e-25
    model.check_values(final_state, spec, steps=[n_steps], layout=p)

    # Compiled JAX parity of fixed_charge_change and view_capacitor_terms on grounded finite port
    bound = model.inner.inner_layout(p)
    st_in = model.inner.inner_state(final_state)
    view_f = model.view(p, final_state, xp=np)
    e_np, q_el_np, _, _ = pump3.view_capacitor_terms(st_in, view_f, bound, xp=np)
    assert float(q_el_np[0]) == 0.0
    assert abs(float(e_np) + h_ref_pJ) <= 1e-13 * h_ref_pJ
    e_j, q_el_j, _, _ = jax.jit(lambda s, v, b: pump3.view_capacitor_terms(s, v, b, xp=jnp))(
        jax.tree.map(jnp.asarray, st_in),
        jax.tree.map(jnp.asarray, view_f),
        jax.tree.map(jnp.asarray, bound),
    )
    assert float(q_el_j[0]) == 0.0
    assert abs(float(e_j) - float(e_np)) <= 1e-14 * abs(float(e_np))
