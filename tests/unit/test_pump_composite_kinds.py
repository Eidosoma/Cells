"""Schema A through the composite (docs/INNER_MODEL_V4_DESIGN.md §7.4 (j), (k); the lead's rulings).

The integration owner's part of schema A, with the planted kinds of tests/kind_fixtures.py:
- the adapter takes the structure's types, and the names derived from them, from the
  implementation object (its own names first), and builds the structure's own state, layout and
  control: today's structures keep this module's own objects, a declared kind's fields reach
  the composite, and the composite spec's controls follow the object's control type;
- an empty composition of a kind's world is that world's cells.model.resolved_pump_tissue@3 run, bitwise,
  and an operator runs beside a kind with every check passing;
- REQUIRES_KINDS: an operator that needs a kind is refused where the definition does not declare
  it, naming the operator and the kind, and a declared write of a kind's field names the kind;
- the families (water@1, water@2, replacement@1) refuse a declared kind at their definition check
  and at binding, and an operator with fixed inner fields (FIXED_INNER_FIELDS: replacement@1's
  and @2's) is refused beside one, as is every operator that opens, closes or retires slots
  (division's partition, insertion@1 and @2), whose closures would leave a kind's per-slot fields
  (the carrier's, on membrane_slot) stale;
- kind order: two definitions that declare the same kinds in different orders share one
  composition, structure key, classes and snapshot layout; a registered but undeclared kind
  changes no composition, and a kind world's composition follows its kind registry.
"""

import re

import jax
import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.runner import run
from cells.execution.state import initialise
from cells.models import cell_replacement, pump_composite, surface_pump_water, surface_pump_water_v2
from cells.models import pump_composite_adapter as pump3
from cells.models import surface_pump_v3 as ionic
from cells.operators import OPERATORS, contract
from cells.records.io import write_snapshot
from cells.registry import kind_registry
from cells.registry.inventory_species import add_inventory_species
from cells.registry.models import get_model
from tests import kind_fixtures as kf
from tests import partition_fixtures as pfx
from tests import replacement_water_fixtures as wrfx
from validation.tissue import cell_replacement_fixtures as rfx
from validation.tissue import composite_guard as guard
from validation.tissue import pump_water_fixtures as wfx

END_S = 0.004
RATE = 1e-3  # fmol/s, as the core's seam test.
METHODS = ("inner_state", "layout_kind", "inner_layout", "inner_control", "view", "control_view")
FIXED_REFUSAL = (
    r"builds the inner model's state, layout or control with today's fixed fields, so it does not "
    rf"run beside declared kinds \({re.escape(kf.KIND_ID)}\)"
)


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def with_b(raw):
    """raw with the neutral inventory species B, which the exchange kind moves."""
    return add_inventory_species(
        raw, "B", trace_mM=1.0, diffusivity_m2_per_s=1e-10, floor_fmol=1e-12
    )


def world(end_time=END_S):
    """The core's seam world: heredity cell D with B, before any kind is declared."""
    return with_b(wfx.heredity_cell("D", end_time=end_time))


def composite(raw):
    return parse_spec(cs.frozen_definition(raw))


def test_todays_adapter_keeps_the_modules_own_names():
    model = get_model(composite(world()).model)
    adapter = model.inner
    assert isinstance(adapter, pump3.InnerAdapter) and adapter.KINDS == ()
    for name in (*pump3.TYPE_NAMES, "KIND_FIELDS"):
        assert getattr(adapter, name) is getattr(pump3, name), name
    assert adapter.Control is pump3.Control is ionic.Control
    assert adapter.Observations is ionic.Observations
    # Every other name of this module resolves as before the object-first lookup: the module's.
    own = set(vars(adapter)) | set(pump3.FORWARDED) | set(METHODS)
    for name in (n for n in vars(pump3) if not n.startswith("_") and n not in own):
        assert getattr(adapter, name) is getattr(pump3, name), name
    spec = composite(world())
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.0])))
    assert type(adapter.inner_state(state)) is pump3.STATE_TYPE
    assert type(adapter.inner_layout(p)) is type(pump3.inner_layout(p))
    assert adapter.inner_control(control) == pump3.inner_control(control)
    assert model.CONTROL_FIELDS == cs.control_fields(spec.model)


def test_a_declared_kinds_fields_reach_the_composite():
    with kind_registry.scope(kf.registry()):
        spec = composite(kf.declare(world(), rate=RATE))
        model = get_model(spec.model)
        adapter, impl = model.inner, model.inner.implementation
        assert adapter.KINDS == (kf.KIND_ID,) == tuple(k for k, _ in spec.model.kinds)
        for name in ("STATE_AXES", "STATE_TYPE", "LAYOUT_TYPE", "FLOOR_LAYOUT_TYPE"):
            assert getattr(adapter, name) is getattr(impl, name), name
        assert adapter.CONTROL_TYPE is impl.Control is adapter.Control
        assert adapter.OBSERVATION_FIELDS is impl.OBSERVATION_FIELDS
        assert adapter.STATE_FIELDS == (
            *pump3.STATE_FIELDS,
            "exchange_moved_fmol",
            "exchange_work_pJ",
        )
        assert adapter.CONTROL_FIELDS == (*pump3.CONTROL_FIELDS, "exchange_availability")
        assert adapter.WORK_FIELDS == (*pump3.WORK_FIELDS, "exchange_work_pJ")
        assert adapter.HEAT_FIELDS is pump3.HEAT_FIELDS
        assert set(adapter.KIND_FIELDS) == {
            "exchange_moved_fmol",
            "exchange_work_pJ",
            "exchange_rate_fmol_s",
            "exchange_node",
            "exchange_availability",
        }
        assert model.STATE_TYPE._fields == impl.STATE_TYPE._fields  # The empty composition.
        assert model.CONTROL_FIELDS == impl.Control._fields == cs.control_fields(spec.model)
        assert model.OBSERVATION_FIELDS == impl.OBSERVATION_FIELDS
        assert "exchange_work_pJ" in model.ENERGY_FLOW_FIELDS
        state, p = model.initial_values(spec)
        assert type(adapter.inner_layout(p)) in (impl.LAYOUT_TYPE, impl.FLOOR_LAYOUT_TYPE)
        assert type(adapter.inner_state(state)) is impl.STATE_TYPE
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.0])))
        assert type(adapter.inner_control(control)) is impl.Control
        values = model.readouts(state, control, p, xp=np)
        assert values.valid and values.derivative.exchange_moved_fmol[0] == RATE
        model.check_values(state, spec)  # The host checks of the initial row.
        assert get_model(spec.model) is model


def test_an_empty_composition_of_a_kinds_world_is_its_inner_run_bitwise():
    with kind_registry.scope(kf.registry()):
        raw = kf.declare(world(), rate=RATE)
        reference, result = run(parse_spec(raw)), run(composite(raw))
        report = guard.assert_same(reference, result)
        assert report["bitwise"]
        assert {"exchange_moved_fmol", "exchange_work_pJ"} <= set(result.history._fields)
        assert "exchange_rate_column" in vars(result.observations)
        moved = float(result.final.state.exchange_moved_fmol[0])
        assert moved == pytest.approx(RATE * END_S, rel=1e-9)


def test_an_operator_runs_beside_a_kind():
    """Water beside the planted kind: its fields follow the kind's, the views keep the kind's
    layout fields, the run's every check passes, and the kind moves B as it does alone."""
    with kind_registry.scope(kf.registry()):
        spec = composite(wfx.with_water(kf.declare(world(), rate=RATE)))
        model = get_model(spec.model)
        water = OPERATORS[cs.operator_laws(spec.model)[0]]
        inner = model.inner.STATE_TYPE._fields
        assert model.STATE_TYPE._fields == (*inner, *water.STATE_AXES)
        assert inner[-2:] == ("exchange_moved_fmol", "exchange_work_pJ")
        state, p = model.initial_values(spec)
        view = model.view(p, state, xp=np)
        assert view.exchange_rate_fmol_s is not None and type(view) is type(
            model.inner.inner_layout(p)
        )
        result = run(spec)
        moved = float(result.final.state.exchange_moved_fmol[0])
        assert moved == pytest.approx(RATE * END_S, rel=1e-9)
        row = list(spec.model.species_ids).index("B")
        assert float(result.final.state.amount_increment[row, 0]) == pytest.approx(-moved, rel=1e-9)


class KindReader(contract.Operator):
    LAW_ID = "tests.operator.kind_reader@1"
    EVENT = True
    REQUIRES_KINDS = (kf.KIND_ID,)


class KindWriter(contract.Operator):
    LAW_ID = "tests.operator.kind_writer@1"
    EVENT = True
    STATE_AXES = {"kind_writer_booked_fmol": ("cell_slot",)}
    ENTITY_WRITES = {"exchange_moved_fmol": ("kind_writer_booked_fmol",)}


class RequiringKindWriter(KindWriter):
    LAW_ID = "tests.operator.requiring_kind_writer@1"
    REQUIRES_KINDS = ("tests.kind.exchange@1",)


class KindFactor(contract.Operator):
    LAW_ID = "tests.operator.kind_factor@1"
    EVENT = True
    CONTROL_FACTORS = ("exchange_availability",)
    REQUIRES_KINDS = (kf.KIND_ID,)


def adapters():
    """(today's adapter, the exchange world's adapter); call inside the planted registry."""
    today = get_model(composite(world()).model).inner
    declared = get_model(composite(kf.declare(world())).model).inner
    return today, declared


def test_requires_kinds_is_refused_without_its_kind():
    for operator in (KindReader, KindWriter, RequiringKindWriter, KindFactor):
        contract.check_declarations(operator)
    with kind_registry.scope(kf.registry()):
        today, declared = adapters()
        errors = pump_composite.structure_errors(today, (KindReader(),))
        assert errors == [
            f"tests.operator.kind_reader@1 requires the kind {kf.KIND_ID}, which the definition "
            f"does not "
            "declare"
        ]
        with pytest.raises(ConfigError, match="requires the kind tests.kind.exchange@1"):
            pump_composite.Composition(today, (KindReader(),))
        assert pump_composite.structure_errors(declared, (KindReader(),)) == []
        # A declared write of a kind's field names the kind; without the kind it is no inner state.
        errors = pump_composite.structure_errors(declared, (KindWriter(),))
        assert errors == [
            "tests.operator.kind_writer@1 writes exchange_moved_fmol, a field of the kind "
            f"{kf.KIND_ID}, which it does not require (REQUIRES_KINDS)"
        ]
        assert pump_composite.structure_errors(declared, (RequiringKindWriter(),)) == []
        errors = pump_composite.structure_errors(today, (RequiringKindWriter(),))
        assert any("neither inner state" in e for e in errors)
        assert any("requires the kind" in e for e in errors)
        errors = pump_composite.structure_errors(declared, (KindFactor(),))
        assert errors == [
            "tests.operator.kind_factor@1 multiplies exchange_availability, a control of the kind "
            f"{kf.KIND_ID}; a kind's control is not factored (observation holds only today's "
            "schedules)"
        ]


@pytest.mark.parametrize(
    "kinds, message",
    [
        (["tests.kind.exchange@1"], "a tuple of kind IDs"),
        (("",), "non-empty string"),
        (("tests.kind.exchange@1",) * 2, "names a kind twice"),
    ],
)
def test_requires_kinds_declarations_are_checked(kinds, message):
    operator = type("Bad", (KindReader,), {"REQUIRES_KINDS": kinds})
    with pytest.raises(ValueError, match=message):
        contract.check_declarations(operator)


def test_fixed_inner_fields_declarations_are_checked():
    fixed = type("Fixed", (KindReader,), {"FIXED_INNER_FIELDS": True})
    with pytest.raises(ValueError, match="cannot require kinds"):
        contract.check_declarations(fixed)
    loose = type("Loose", (contract.Operator,), {"LAW_ID": "tests.operator.loose@1", "EVENT": True})
    with pytest.raises(ValueError, match="FIXED_INNER_FIELDS is a bool"):
        contract.check_declarations(type("Odd", (loose,), {"FIXED_INNER_FIELDS": 1}))
    assert OPERATORS["cells.operator.scheduled_cell_replacement@1"].FIXED_INNER_FIELDS
    assert OPERATORS["cells.operator.scheduled_cell_replacement@2"].FIXED_INNER_FIELDS
    assert not OPERATORS[
        "cells.operator.ideal_osmosis_linear_compliance_water@1"
    ].FIXED_INNER_FIELDS


@pytest.mark.parametrize(
    "family, build",
    [
        ("cells.model.resolved_pump_water@1", lambda raw: wfx.with_water(raw)),
        # water@2's parser runs water@1's first, whose refusal names its water@1 base.
        ("cells.model.resolved_pump_water@1", lambda raw: wfx.with_symport(wfx.with_water(raw))),
        ("cells.model.resolved_pump_replacement@1", lambda raw: rfx.with_replacement(raw)),
    ],
)
def test_the_families_refuse_a_declared_kind_at_their_definition(family, build):
    with kind_registry.scope(kf.registry()):
        with pytest.raises(ConfigError, match=rf"{family} does not run declared kinds \(tests"):
            parse_spec(build(kf.declare(world())))


def test_the_families_refuse_a_declared_kind_at_binding():
    with kind_registry.scope(kf.registry()):
        structure = ionic.structure(parse_spec(kf.declare(world())).model)
        assert structure.kinds
        for module in (surface_pump_water, surface_pump_water_v2, cell_replacement):
            with pytest.raises(
                ConfigError, match=rf"{module.MODEL_ID} does not run declared kinds"
            ):
                pump_composite.family_model(module, module.LAWS, structure)
        # A full-catalogue composition cannot drop a definition's kinds either.
        spec = composite(kf.declare(world()))
        with pytest.raises(ConfigError, match="declares the kinds"):
            pump_composite.implementation(ionic.MODEL_ID, ()).check_definition(spec)


def test_replacement_at_1_is_refused_beside_a_kind_in_a_composition():
    with kind_registry.scope(kf.registry()):
        raw = cs.frozen_definition(rfx.with_replacement(kf.declare(world())))
        with pytest.raises(
            ConfigError,
            match=r"cells.operator.scheduled_cell_replacement@1 " + FIXED_REFUSAL,
        ):
            parse_spec(raw)


def test_replacement_at_2_is_refused_beside_a_kind_in_a_composition():
    with kind_registry.scope(kf.registry()):
        raw = wrfx.over_water(kf.declare(with_b(wrfx.sheet(end=0.02))))
        with pytest.raises(
            ConfigError,
            match=r"cells.operator.scheduled_cell_replacement@2 " + FIXED_REFUSAL,
        ):
            parse_spec(raw)


SLOT_CHANGERS = (
    "cells.operator.isopotential_partition@1",  # CLOSES cells, RETIRES their history.
    "cells.operator.moving_slot_division@1",  # CLOSES cells and outside nodes until division.
    "cells.operator.scheduled_membrane_insertion@1",  # Provides activity masks.
    "cells.operator.scheduled_membrane_insertion@2",  # CLOSES patches and outside nodes until their onsets.
)


def _external_source_rotor_division_spec():
    """2-cell Option-2 moving_slot_division@1 world with external_source-only rotors
    (populations=()) for NumPy + compiled CPU JAX RotaryMovingSlotDivision.ledger_terms checks."""
    from cells.kinds import transporter
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth, membrane_state
    from cells.operators import moving_slot_division as msd

    v, a, c = 4e-3, 2e-11, 2e-13
    cells, mems, m_ctrls, g_cells, g_ctrls, rots, r_ctrls = [], [], [], [], [], [], []
    for i in range(2):
        cid, mid, rid = f"cell_{i}", f"m_{i}", f"r_{i}"
        s = 0.5 if i else 1.0
        amts = {"K": 140.0 * s * v, "Cl": 140.0 * s * v}
        cells.append(
            dict(
                id=cid,
                volume_pL=s * v,
                initial_amount_fmol=amts,
                fixed_charge_equivalent_fmol=0.0,
                initial_charge_C=0.0,
            )
        )
        mems.append(
            dict(
                id=mid,
                inside=cid,
                outside="bath",
                area_m2=s * a,
                capacitance_F=s * c,
                permeability_m_per_s={"K": 0.0, "Cl": 0.0},
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        )
        m_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))
        g_cells.append(
            dict(
                cell_id=cid,
                area_coupling="explicit",
                patches=[dict(membrane_id=mid, specific_capacitance_F_per_m2=c / a)],
            )
        )
        g_ctrls.append(
            dict(
                cell_id=cid,
                schedule=[dict(time=0.0, volume_rate_pL_per_s=0.0, area_rate_m2_per_s=0.0)],
            )
        )
        rots.append(
            dict(
                id=rid,
                host=mid,
                count=4,
                drag=dict(value=0.85, per="rad_per_s"),
                external_source="load",
            )
        )
        r_ctrls.append(dict(rotor_id=rid, torque=[dict(time=0.0, torque_pN_nm=1.5)]))

    return parse_spec(
        dict(
            schema_version=1,
            model=dict(
                id=cs.MODEL_ID,
                inner_model="cells.model.resolved_pump_tissue@3",
                operators=[
                    dict(law=membrane_state.LAW_ID, populations=[]),
                    dict(
                        law=cell_growth.LAW_ID,
                        cells=g_cells,
                        capacitance_accounting="dissipated_heat",
                        max_dilute_volume_fraction=0.25,
                    ),
                    dict(law=msd.LAW_ID, dormant_cells=["cell_1"]),
                ],
                temperature_K=310.15,
                standard_concentration_mM=1000.0,
                species=[
                    dict(id="K", valence=1, standard_mu_RT=0.0),
                    dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                ],
                cells=cells,
                extracellular=[
                    dict(
                        id="bath",
                        volume_pL=1.0,
                        initial_amount_fmol={"K": 140.0, "Cl": 140.0},
                        fixed_charge_equivalent_fmol=0.0,
                        initial_charge_C=0.0,
                        reservoir=True,
                        boundary_potential_V=0.0,
                    )
                ],
                closure=dict(
                    law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    gauge_reference=None,
                ),
                membranes=mems,
                channels=[],
                junctions=[],
                faces=[],
                **{transporter.MODEL_KEY: dict(populations=[], rotors=rots)},
                heat_bookings={transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            ),
            experiment=dict(
                end_time=0.002,
                observation_times=[0.0, 0.001, 0.002],
                membrane_controls=m_ctrls,
                channel_controls=[],
                pump_controls=[],
                calcium_pump_controls=[],
                junction_controls=[],
                rotor_controls=r_ctrls,
                **{
                    cell_growth.CONTROLS_KEY: g_ctrls,
                    msd.EVENTS_KEY: [
                        dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=0.5)
                    ],
                },
            ),
            execution=dict(
                backend="cpu",
                solver=imex.ARS222_ID,
                field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
                precision="float64",
                dt=1e-3,
                max_steps=8,
                capacity=2,
                extracellular_capacity=1,
                membrane_capacity=2,
                edge_capacity=0,
                face_capacity=0,
                channel_capacity=0,
                max_trace_bytes=1 << 26,
                jit=True,
                material_balance_atol_fmol={"K": 1e-12, "Cl": 1e-12},
            ),
        )
    )


@pytest.mark.parametrize("law", SLOT_CHANGERS)
def test_every_operator_that_opens_closes_or_retires_slots_is_refused_beside_a_kind(law):
    """The carrier keeps per-patch state (membrane_slot), which no closer resets."""
    assert dict(kf.carrier().state_axes)["carrier_work_pJ"] == ("membrane_slot",)
    with kind_registry.scope(kf.registry(kf.carrier())):
        today = get_model(composite(world()).model).inner
        declared = get_model(composite(kf.declare_carrier(world(), species="K")).model).inner
        refusal = (
            f"{law} opens, closes or retires slots, and no closer resets a kind's per-slot "
            f"fields, so it does not run beside declared kinds ({kf.CARRIER_ID})"
        )
        assert refusal in pump_composite.structure_errors(declared, (OPERATORS[law],))
        assert not any(
            "retires slots" in e for e in pump_composite.structure_errors(today, (OPERATORS[law],))
        )
    for other in set(OPERATORS) - set(SLOT_CHANGERS):  # Every other operator, by declaration.
        op = OPERATORS[other]
        assert not (op.CLOSES or op.RETIRES or set(op.VIEW_FIELDS) & set(pump3.MASK_FIELDS)), other
    if law == "cells.operator.moving_slot_division@1":
        # Regression (~10 s compiled CPU JAX): moving_slot_division@1 beside external_source-only
        # rotors (populations=()) must not index empty cycle_step_angle/cycle_rotor_scale arrays
        # in RotaryMovingSlotDivision.ledger_terms (NumPy or JAX) and conserves rotor_turns == 0.
        spec = _external_source_rotor_division_spec()
        result = run(spec)
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
        assert p.cycle_turns.shape == (0,)
        st = result.final.state
        assert np.array_equal(np.asarray(st.division_active_cell_mask), [1, 1])
        rc = np.asarray(p.rotor_count + st.division_rotor_count_increment)
        assert np.allclose(rc, [2.0, 2.0])
        assert np.all(np.asarray(st.rotor_angle_rad) > 0.0)
        st_np = model.STATE_TYPE(*(np.asarray(v) for v in st))
        bal_np = model.balances(st_np, p)
        bal_jx = jax.jit(model.device_balances)(st, p)
        assert np.array_equal(np.asarray(bal_np["rotor_turns"]), np.zeros(2))
        assert np.array_equal(np.asarray(bal_jx["rotor_turns"]), np.zeros(2))
        assert np.allclose(np.asarray(bal_np["rotor_energy"]), 0.0, atol=1e-12)
        assert np.allclose(np.asarray(bal_jx["rotor_energy"]), 0.0, atol=1e-12)


def test_a_division_is_refused_beside_a_kind_with_per_patch_state():
    with kind_registry.scope(kf.registry(kf.carrier())):
        raw = kf.declare_carrier(pfx.divided(), species="K")
        with pytest.raises(
            ConfigError,
            match=r"cells.operator.isopotential_partition@1 opens, closes or retires slots",
        ):
            parse_spec(raw)


def snapshot_keys(path, spec):
    with np.load(write_snapshot(path, spec, initialise(spec)) / "state.npz") as archive:
        return list(archive.files)


def test_kinds_in_any_declaration_order_share_one_composition(tmp_path):
    """The canonical kind order (sorted ID): the carrier (tests.kind.carrier@1) before the exchange."""
    with kind_registry.scope(kf.registry(kf.carrier())):
        base = world()
        one = composite(kf.declare_carrier(kf.declare(base), species="K"))
        two = composite(kf.declare(kf.declare_carrier(base, species="K")))
        assert list(one.model.kinds) == list(two.model.kinds)
        assert [k for k, _ in one.model.kinds] == [kf.CARRIER_ID, kf.KIND_ID]
        a, b = get_model(one.model), get_model(two.model)
        assert a is b and a.structure_key == b.structure_key
        assert a.structure_key[1][1].kinds == ((kf.CARRIER_ID, ()), (kf.KIND_ID, ()))
        assert a.STATE_TYPE._fields[-4:] == (
            "carrier_transferred",
            "carrier_work_pJ",
            "exchange_moved_fmol",
            "exchange_work_pJ",
        )
        assert a.CONTROL_FIELDS[-2:] == ("carrier_availability", "exchange_availability")
        layout = snapshot_keys(tmp_path / "one", one)
        assert layout == snapshot_keys(tmp_path / "two", two)
        assert layout == [*a.STATE_TYPE._fields, *a.LAYOUT_TYPE._fields]


def test_a_registered_but_undeclared_kind_changes_no_composition():
    spec = composite(world())
    model = get_model(spec.model)
    with kind_registry.scope(kf.registry()):
        again = composite(world())
        assert again == spec
        assert get_model(again.model) is model
        assert cs.control_fields(again.model) == cs.control_fields(spec.model)


def test_a_kind_worlds_composition_follows_its_kind_registry():
    compositions = []
    for _ in range(2):
        with kind_registry.scope(kf.registry()):
            spec = composite(kf.declare(world()))
            model = get_model(spec.model)
            assert get_model(spec.model) is model
            assert model.inner.implementation is ionic.implementation(
                model.inner.implementation.structure
            )
            assert model.inner.STATE_TYPE is model.inner.implementation.STATE_TYPE
            compositions.append(model)
    first, second = compositions
    assert first is not second and first.inner.STATE_TYPE is not second.inner.STATE_TYPE
    assert first.structure_key == second.structure_key
