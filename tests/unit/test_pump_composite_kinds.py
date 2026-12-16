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


def _division_template_world_raw(
    *,
    n_patches: int = 2,
    n_cells: int = 2,
    dormant_cells: list[str] | None = None,
    distinct_patches: bool = True,
    with_channels: bool = True,
    with_rotors: bool = True,
    with_couplings: bool = False,
    external_source: str | None = None,
    area_coupling: str = "explicit",
    radius_m: float | None = None,
    v_cell: float = 4e-3,
    v_dorm: float | None = None,
    init_len_cell: float | None = None,
    init_len_dorm: float | None = None,
    events: list | None = None,
    jit: bool = False,
    swap_daughter_membranes: bool = False,
    swap_daughter_channels: bool = False,
    swap_daughter_transporters: bool = False,
    swap_daughter_rotors: bool = False,
):
    """Minimal self-contained N-cell moving_slot_division@1 world for Findings 2, 3, and 4
    regression checks."""
    import math

    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth, membrane_state
    from cells.operators import moving_slot_division as msd

    dormant_list = [f"cell_{i}" for i in range(1, n_cells)] if dormant_cells is None else list(dormant_cells)
    dormant_set = set(dormant_list)
    v_d = 0.5 * v_cell if v_dorm is None else v_dorm
    a_tot = 2e-11 if radius_m is None else float(2.0 * math.pi * radius_m * (
        max(2.0 * radius_m, 1e-15 * v_cell / (math.pi * radius_m**2) + (2.0 / 3.0) * radius_m)
    ))
    a_tot_d = (
        (v_d / v_cell) * a_tot
        if radius_m is None
        else float(
            2.0
            * math.pi
            * radius_m
            * max(2.0 * radius_m, 1e-15 * v_d / (math.pi * radius_m**2) + (2.0 / 3.0) * radius_m)
        )
    )
    cm = 0.01
    cells, mems, m_ctrls, g_cells, g_ctrls = [], [], [], [], []
    ch_list, ch_pops, ch_ctrls = [], [], []
    t_pops, t_rots, t_coups, t_ctrls = [], [], [], []

    for i in range(n_cells):
        cid = f"cell_{i}"
        is_dorm = cid in dormant_set
        vi = v_d if is_dorm else v_cell
        ai_tot = a_tot_d if is_dorm else a_tot
        cells.append(
            dict(
                id=cid,
                volume_pL=vi,
                initial_amount_fmol={"K": 140.0 * vi, "Cl": 140.0 * vi, "H": 1e-4 * vi},
                fixed_charge_equivalent_fmol=-1e-4 * vi,
                initial_charge_C=0.0,
            )
        )
        g_patches = []
        patch_suffixes = ("a", "b")[:n_patches]
        for k, suf in enumerate(patch_suffixes):
            mid = f"m_{i}{suf}"
            is_distinct_2 = distinct_patches and n_patches == 2
            frac = (0.4 if k == 0 else 0.6) if is_distinct_2 else (1.0 / n_patches)
            ak = ai_tot * frac
            perm_k = (1e-12 if k == 0 else 2.5e-12) if is_distinct_2 else 0.0
            mems.append(
                dict(
                    id=mid,
                    inside=cid,
                    outside="bath",
                    area_m2=ak,
                    capacitance_F=cm * ak,
                    permeability_m_per_s={"K": perm_k, "Cl": 0.0, "H": 0.0},
                    law="cells.route.constant_field@1",
                    pump=None,
                    calcium_pump=None,
                )
            )
            m_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))
            gp = dict(membrane_id=mid, specific_capacitance_F_per_m2=cm)
            if n_patches > 1:
                gp["area_fraction"] = frac
            g_patches.append(gp)
            if with_channels:
                chid = f"ch_{i}{suf}"
                abund = 1.0 if is_dorm else (1.0 if k == 0 else 3.0)
                gate = [0.0, 0.0] if is_dorm else ([0.2, 0.7] if k == 0 else [0.6, 0.4])
                ch_pmax = (1e-11 if k == 0 else 2e-11) if is_distinct_2 else 1e-11
                ch_list.append(
                    dict(
                        id=chid,
                        membrane_id=mid,
                        kinetic_law="cells.channel.kv1p5_mh@1",
                        permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
                        max_permeability_m_per_s=ch_pmax,
                        abundance=abund,
                        initial_gate=gate,
                    )
                )
                ch_pops.append(
                    dict(
                        channel_id=chid,
                        functional_unit="Kv",
                        catalogue=None,
                        reference_density_per_m2=1e13,
                    )
                )
                ch_ctrls.append(dict(channel_id=chid, schedule=[dict(time=0.0, availability=1.0)]))
            if with_rotors:
                n_r_here = 2 if with_couplings else 1
                rot_ids_here = []
                for j_r in range(n_r_here):
                    tag = "" if not with_couplings else f"_{j_r}"
                    pid = f"pop_{i}{suf}{tag}"
                    rid = f"r_{i}{suf}{tag}"
                    rot_ids_here.append(rid)
                    cap = 1e-5 if is_dorm else (1e-5 if k == 0 else 3e-5)
                    cnt = 1 if is_dorm else (2 if k == 0 else 6)
                    spt = (60 if j_r == 0 else 40) if with_couplings else ((60 if k == 0 else 40) if is_distinct_2 else 60)
                    drag_val = (0.85 if j_r == 0 else 1.25) if with_couplings else ((0.85 if k == 0 else 1.25) if is_distinct_2 else 0.85)
                    t_pops.append(
                        dict(
                            id=pid,
                            host=mid,
                            law=ion_rotary_serial.DECLARED_ID,
                            orientation={"N": "a"},
                            capacity_fmol_s=cap,
                            roles={"ion": "H"},
                            parameters=dict(
                                steps_per_turn=spt,
                                intermediate_energy_kT=3.0,
                                inhibition_k_mM=1e-3,
                            ),
                            held_rows=[],
                            one_way=True,
                        )
                    )
                    r_entry = dict(
                        id=rid,
                        host=mid,
                        count=cnt,
                        drag=dict(value=drag_val, per="rad_per_s"),
                        turned_by=pid,
                    )
                    if external_source is not None:
                        r_entry["external_source"] = external_source
                    t_rots.append(r_entry)
                    t_ctrls.append(dict(transporter_id=pid, schedule=[dict(time=0.0, availability=1.0)]))
                if with_couplings:
                    t_coups.append(
                        dict(
                            id=f"coup_{i}{suf}",
                            rotors=rot_ids_here,
                            resistance=dict(per="rad_per_s", matrix=[[0.85, 0.2], [0.2, 1.25]]),
                        )
                    )

        gc = dict(cell_id=cid, area_coupling=area_coupling, patches=g_patches)
        if area_coupling == cell_growth.AREA_COUPLING_ROD:
            gc["radius_m"] = radius_m
            if not is_dorm and init_len_cell is not None:
                gc["initial_length_m"] = init_len_cell
            if is_dorm and init_len_dorm is not None:
                gc["initial_length_m"] = init_len_dorm
        g_cells.append(gc)
        g_row = dict(time=0.0, volume_rate_pL_per_s=0.0)
        if area_coupling == cell_growth.AREA_COUPLING_EXPLICIT:
            g_row["area_rate_m2_per_s"] = 0.0
        g_ctrls.append(dict(cell_id=cid, schedule=[g_row]))

    if swap_daughter_membranes and n_patches == 2:
        mems[2], mems[3] = mems[3], mems[2]
        m_ctrls[2], m_ctrls[3] = m_ctrls[3], m_ctrls[2]
        g_cells[1]["patches"][0], g_cells[1]["patches"][1] = (
            g_cells[1]["patches"][1],
            g_cells[1]["patches"][0],
        )
    if swap_daughter_channels and n_patches == 2 and with_channels:
        ch_list[2], ch_list[3] = ch_list[3], ch_list[2]
        ch_pops[2], ch_pops[3] = ch_pops[3], ch_pops[2]
        ch_ctrls[2], ch_ctrls[3] = ch_ctrls[3], ch_ctrls[2]
    if swap_daughter_transporters and n_patches == 2 and with_rotors and not with_couplings:
        t_pops[2], t_pops[3] = t_pops[3], t_pops[2]
        t_ctrls[2], t_ctrls[3] = t_ctrls[3], t_ctrls[2]
    if swap_daughter_rotors and n_patches == 2 and with_rotors and not with_couplings:
        t_rots[2], t_rots[3] = t_rots[3], t_rots[2]

    model = dict(
        id=cs.MODEL_ID,
        inner_model="cells.model.resolved_pump_tissue@3",
        operators=[
            dict(law=membrane_state.LAW_ID, populations=ch_pops),
            dict(
                law=cell_growth.LAW_ID,
                cells=g_cells,
                capacitance_accounting="dissipated_heat",
                max_dilute_volume_fraction=0.25,
            ),
            dict(law=msd.LAW_ID, dormant_cells=dormant_list),
        ],
        temperature_K=310.15,
        standard_concentration_mM=1000.0,
        species=[
            dict(id="K", valence=1, standard_mu_RT=0.0),
            dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            dict(id="H", valence=1, standard_mu_RT=0.0),
        ],
        cells=cells,
        extracellular=[
            dict(
                id="bath",
                volume_pL=1.0,
                initial_amount_fmol={"K": 140.0, "Cl": 140.0, "H": 1e-3},
                fixed_charge_equivalent_fmol=-1e-3,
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
        channels=ch_list,
        junctions=[],
        faces=[],
    )
    exp = dict(
        end_time=0.002,
        observation_times=[0.0, 0.001, 0.002],
        membrane_controls=m_ctrls,
        channel_controls=ch_ctrls,
        pump_controls=[],
        calcium_pump_controls=[],
        junction_controls=[],
        **{
            cell_growth.CONTROLS_KEY: g_ctrls,
            msd.EVENTS_KEY: [] if events is None else events,
        },
    )
    if with_rotors:
        t_block = dict(populations=t_pops, rotors=t_rots)
        if with_couplings:
            t_block["rotor_couplings"] = t_coups
        model[transporter.MODEL_KEY] = t_block
        model["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        exp["transporter_controls"] = t_ctrls

    return dict(
        schema_version=1,
        model=model,
        experiment=exp,
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=1e-3,
            max_steps=8,
            capacity=n_cells,
            extracellular_capacity=1,
            membrane_capacity=len(mems),
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=len(ch_list),
            max_trace_bytes=1 << 26,
            jit=jit,
            material_balance_atol_fmol={"K": 1e-12, "Cl": 1e-12, "H": 1e-12},
        ),
    )


def _assert_moving_slot_division_review2_regressions():
    """Review-2 regressions (Findings 2, 3, 4) for cells.operator.moving_slot_division@1."""
    import copy
    import dataclasses
    import math
    import tempfile
    from pathlib import Path

    import jax.numpy as jnp

    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.kinds import transporter
    from cells.operators import cell_growth
    from cells.operators import moving_slot_division as msd

    def _split_named(raw):
        spec = parse_spec(raw)
        model = get_model(spec.model)
        st0, p = model.initial_values(spec)
        payload = msd.DivisionEventPayload(0, 1, 0.5, 0.5, 0.5, True)
        st1, ok = msd.apply_division_event(st0, p, payload, xp=np)
        assert bool(ok)
        v1 = model.view(p, st1, xp=np)
        mem_idx = {pm.id: idx for idx, pm in enumerate(spec.model.membranes)}
        ch_idx = {ch.id: idx for idx, ch in enumerate(spec.model.channels)}
        t_decl = dict(spec.model.kinds).get(transporter.KIND_ID)
        pop_idx = {pop.id: idx for idx, pop in enumerate(t_decl)} if t_decl is not None else {}
        rot_idx = (
            {rot.id: idx for idx, rot in enumerate(t_decl.rotors)}
            if isinstance(t_decl, transporter.RotorDeclaration)
            else {}
        )
        return (
            {mid: float(v1.membrane_area[idx]) for mid, idx in mem_idx.items()},
            {mid: float(v1.membrane_capacitance[idx]) for mid, idx in mem_idx.items()},
            {cid: float(v1.channel_abundance[idx]) for cid, idx in ch_idx.items()},
            {cid: np.asarray(st1.channel_gate[:, idx]).copy() for cid, idx in ch_idx.items()},
            {pid: float(v1.cycle_capacity_fmol_s[idx]) for pid, idx in pop_idx.items()},
            {rid: float(v1.rotor_count[idx]) for rid, idx in rot_idx.items()},
        )

    # --- Finding 2: declaration-order invariance across membranes, channels, transporters, and
    # rotors on distinct 2-patch cells, plus fail-closed refusal on indistinguishable patches.
    base_ar, base_cf, base_ab, base_gt, base_cap, base_rc = _split_named(
        _division_template_world_raw(n_patches=2, distinct_patches=True)
    )
    for perm_kwargs in (
        dict(swap_daughter_membranes=True),
        dict(
            swap_daughter_channels=True,
            swap_daughter_transporters=True,
            swap_daughter_rotors=True,
        ),
        dict(
            swap_daughter_membranes=True,
            swap_daughter_channels=True,
            swap_daughter_transporters=True,
            swap_daughter_rotors=True,
        ),
    ):
        p_ar, p_cf, p_ab, p_gt, p_cap, p_rc = _split_named(
            _division_template_world_raw(n_patches=2, distinct_patches=True, **perm_kwargs)
        )
        assert p_ar == base_ar
        assert p_cf == base_cf
        assert p_ab == base_ab
        for cid in ("ch_1a", "ch_1b"):
            assert np.array_equal(p_gt[cid], base_gt[cid])
        assert p_cap == base_cap
        assert p_rc == base_rc
    assert base_ab["ch_1a"] == pytest.approx(1.0, rel=0.0, abs=1e-15)
    assert base_ab["ch_1b"] == pytest.approx(3.0, rel=0.0, abs=1e-15)
    assert base_cap["pop_1a"] == pytest.approx(0.5e-5, rel=0.0, abs=1e-18)
    assert base_cap["pop_1b"] == pytest.approx(1.5e-5, rel=0.0, abs=1e-18)
    assert base_rc["r_1a"] == 1.0 and base_rc["r_1b"] == 3.0

    # Indistinguishable multi-patch templates (differing only in initial runtime state) fail closed.
    with pytest.raises(ConfigError, match="ambiguous patch"):
        parse_spec(_division_template_world_raw(n_patches=2, distinct_patches=False))

    # Same-patch multi-channel: distinct static templates match independent of daughter order;
    # indistinguishable duplicates on the same patch fail closed with ConfigError.
    raw_multi = _division_template_world_raw(n_patches=1, with_rotors=False)
    for i, mid in ((0, "m_0a"), (1, "m_1a")):
        raw_multi["model"]["channels"].append(
            dict(
                id=f"ch_{i}x",
                membrane_id=mid,
                kinetic_law="cells.channel.kv1p5_mh@1",
                permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
                max_permeability_m_per_s=2e-11,
                abundance=3.0 if i == 0 else 1.0,
                initial_gate=[0.6, 0.4] if i == 0 else [0.0, 0.0],
            )
        )
        raw_multi["model"]["operators"][0]["populations"].append(
            dict(channel_id=f"ch_{i}x", functional_unit="Kv", catalogue=None, reference_density_per_m2=1e13)
        )
        raw_multi["experiment"]["channel_controls"].append(
            dict(channel_id=f"ch_{i}x", schedule=[dict(time=0.0, availability=1.0)])
        )
    raw_multi["execution"]["channel_capacity"] = 4
    raw_multi_swapped = copy.deepcopy(raw_multi)
    # Swap daughter channels ch_1a (idx 1) and ch_1x (idx 3) in global declaration lists.
    for lst in (
        raw_multi_swapped["model"]["channels"],
        raw_multi_swapped["model"]["operators"][0]["populations"],
        raw_multi_swapped["experiment"]["channel_controls"],
    ):
        lst[1], lst[3] = lst[3], lst[1]
    _, _, ab_m1, gt_m1, _, _ = _split_named(raw_multi)
    _, _, ab_m2, gt_m2, _, _ = _split_named(raw_multi_swapped)
    assert ab_m1 == ab_m2 and ab_m1["ch_1a"] == pytest.approx(1.0) and ab_m1["ch_1x"] == pytest.approx(3.0)
    assert np.array_equal(gt_m1["ch_1a"], gt_m2["ch_1a"]) and np.array_equal(gt_m1["ch_1x"], gt_m2["ch_1x"])

    raw_ambig_ch = copy.deepcopy(raw_multi)
    raw_ambig_ch["model"]["channels"][2]["max_permeability_m_per_s"] = 1e-11
    raw_ambig_ch["model"]["channels"][3]["max_permeability_m_per_s"] = 1e-11
    with pytest.raises(ConfigError, match="ambiguous channel"):
        parse_spec(raw_ambig_ch)

    raw_ambig_rot = _division_template_world_raw(n_patches=1, with_channels=False, with_rotors=True)
    for i, mid in ((0, "m_0a"), (1, "m_1a")):
        raw_ambig_rot["model"][transporter.MODEL_KEY]["rotors"].append(
            dict(id=f"r_{i}x", host=mid, count=1, drag=dict(value=0.85, per="rad_per_s"), external_source="load")
        )
        raw_ambig_rot["model"][transporter.MODEL_KEY]["rotors"].append(
            dict(id=f"r_{i}y", host=mid, count=1, drag=dict(value=0.85, per="rad_per_s"), external_source="load")
        )
    with pytest.raises(ConfigError, match="ambiguous rotor"):
        parse_spec(raw_ambig_rot)

    # --- Finding 3: mismatched dormant slot templates fail closed at parse and at binding.
    base_f3 = _division_template_world_raw(n_patches=1, with_channels=True, with_rotors=True)
    template_mutations = [
        (
            "reference_density_per_m2",
            lambda r: r["model"]["operators"][0]["populations"][1].__setitem__(
                "reference_density_per_m2", 2e13
            ),
        ),
        (
            "max_permeability_m_per_s",
            lambda r: r["model"]["channels"][1].__setitem__("max_permeability_m_per_s", 2e-11),
        ),
        (
            "drag_value|gamma",
            lambda r: r["model"][transporter.MODEL_KEY]["rotors"][1]["drag"].__setitem__("value", 8.5),
        ),
        (
            "drag_per",
            lambda r: r["model"][transporter.MODEL_KEY]["rotors"][1]["drag"].__setitem__("per", "Hz"),
        ),
        (
            "external_source",
            lambda r: r["model"][transporter.MODEL_KEY]["rotors"][1].__setitem__(
                "external_source", "load"
            ),
        ),
        (
            "steps_per_turn",
            lambda r: r["model"][transporter.MODEL_KEY]["populations"][1]["parameters"].__setitem__(
                "steps_per_turn", 120
            ),
        ),
        (
            "orientation_N",
            lambda r: r["model"][transporter.MODEL_KEY]["populations"][1]["orientation"].__setitem__(
                "N", "b"
            ),
        ),
        (
            "permeability_m_per_s",
            lambda r: r["model"]["membranes"][1]["permeability_m_per_s"].__setitem__("K", 1e-9),
        ),
        (
            "specific_capacitance",
            lambda r: r["model"]["membranes"][1].__setitem__(
                "capacitance_F", 2.0 * r["model"]["membranes"][1]["capacitance_F"]
            ),
        ),
        (
            "availability",
            lambda r: r["experiment"]["membrane_controls"][1]["schedule"][0].__setitem__(
                "availability", 0.5
            ),
        ),
        (
            "specific_capacitance_F_per_m2",
            lambda r: r["model"]["operators"][1]["cells"][1]["patches"][0].__setitem__(
                "specific_capacitance_F_per_m2", 0.02
            ),
        ),
    ]
    for pattern, mutate in template_mutations:
        bad = copy.deepcopy(base_f3)
        mutate(bad)
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(bad)

    # Dynamic t=0 founder control overrides (LiveMotorSession.set_rotor_controls / set_controls)
    # must succeed through save_snapshot / export_replay_spec both pre- and post-division, while
    # conflicting dormant t=0 overrides (direction, drag, lock, torque, coupling resistance) fail closed.
    raw_live_t0 = _division_template_world_raw(
        n_patches=1,
        with_channels=False,
        with_rotors=True,
        external_source="load",
        area_coupling=cell_growth.AREA_COUPLING_ROD,
        radius_m=0.5e-6,
        v_cell=0.0025,
        v_dorm=0.0015,
        events=[],
    )
    raw_live_t0["experiment"]["rotor_controls"] = [
        dict(rotor_id="r_0a", direction=[dict(time=0.0, direction=1)], drag=[dict(time=0.0, drag=0.85)]),
        dict(rotor_id="r_1a", direction=[dict(time=0.0, direction=1)], drag=[dict(time=0.0, drag=0.85)]),
    ]
    spec_live_t0 = parse_spec(raw_live_t0)
    from unittest.mock import patch as _mock_patch

    from cells.execution import runner as _runner_mod

    def _np_discrete_rollout(state0, steps, controls, parameters, _active, checked_step):
        model = checked_step.__self__
        p = type(parameters)(*(np.asarray(v) for v in parameters))
        st = type(state0)(*(np.asarray(v) for v in state0))
        steps_np = np.asarray(steps, dtype=np.float64)
        ctrl_np = type(controls)(*(np.asarray(v) for v in controls))
        idle = tuple(op for op in model.operators if op.statically_idle(p))
        active_ops = tuple(op for op in model.operators if op not in idle)
        splits = tuple(op for op in model.splits if op in active_ops)
        rows, valids = [], []
        for k in range(len(steps_np)):
            dt_k = float(steps_np[k])
            ctrl_k = type(ctrl_np)(*(v[k] for v in ctrl_np))
            cur, ok = st, True
            for op in model.events:
                if op in active_ops:
                    kw = model._inner_keyword(op)
                    if model._passes_view(op):
                        kw["view"] = model._view_for(op, p, xp=np)
                    cur, ok_e = op.event(cur, ctrl_k, p, xp=np, **kw)
                    ok = ok and bool(ok_e)
            h = 0.5 * dt_k
            for op in splits:
                cur, ok_h = model._half_step(op, cur, h, ctrl_k, p, xp=np)
                ok = ok and bool(ok_h) and bool(op.control_valid(ctrl_k, p, xp=np))
            moved, ok_in = model.inner.imex_step(
                model.inner.inner_state(cur),
                dt_k,
                model.control_view(ctrl_k, cur, p, xp=np),
                model.view(p, cur, xp=np),
                xp=np,
            )
            ok = ok and bool(ok_in)
            cur = cur._replace(**moved._asdict())
            for op in reversed(splits):
                cur, ok_h2 = model._half_step(op, cur, h, ctrl_k, p, xp=np)
                ok = ok and bool(ok_h2)
            ok = ok and bool(model._end_domain(cur, p, active_ops, xp=np))
            st = cur
            rows.append(st)
            valids.append(ok)
        history = type(state0)(
            *(np.stack([getattr(r, f) for r in rows], axis=0) for f in type(state0)._fields)
        )
        return st, history, np.asarray(valids, dtype=bool)

    with (
        _mock_patch.object(_runner_mod, "_discrete_rollout", _np_discrete_rollout),
        LiveMotorSession(spec_live_t0, policy=WindowPolicy(window_steps=4, row_checks="host")) as sess,
    ):
        sess.set_controls(
            directions={"r_0a": -1},
            drag={"r_0a": 1.5},
            torque={"r_0a": 2.0},
            growth_rates={"cell_0": {"volume_rate_pL_per_s": 0.25}},
        )
        with tempfile.TemporaryDirectory() as td:
            sess.save_snapshot(Path(td) / "snap_pre")
        sess.advance_to(0.001, observe="end")
        sess.divide_cell("cell_0", volume_fraction=0.5, area_fraction=0.5, rotor_fraction=0.5)
        sess.advance_to(0.002, observe="end")
        rep_spec = sess.export_replay_spec()
        assert rep_spec is not None
        with tempfile.TemporaryDirectory() as td:
            sess.save_snapshot(Path(td) / "snap_post")

    # Conflicting dormant t=0 rotor_controls fail closed across direction, drag, lock, and torque.
    for pattern_rc, r_ctrl_entries in (
        (
            "initial direction",
            [
                dict(rotor_id="r_0a", direction=[dict(time=0.0, direction=1)]),
                dict(rotor_id="r_1a", direction=[dict(time=0.0, direction=-1)]),
            ],
        ),
        (
            "initial drag",
            [
                dict(rotor_id="r_0a", drag=[dict(time=0.0, drag=0.85)]),
                dict(rotor_id="r_1a", drag=[dict(time=0.0, drag=8.5)]),
            ],
        ),
        (
            "initial lock",
            [
                dict(rotor_id="r_0a", lock=[dict(time=0.0, locked=0)]),
                dict(rotor_id="r_1a", lock=[dict(time=0.0, locked=1)]),
            ],
        ),
        (
            "initial torque",
            [
                dict(rotor_id="r_0a", torque=[dict(time=0.0, torque_pN_nm=0.0)]),
                dict(rotor_id="r_1a", torque=[dict(time=0.0, torque_pN_nm=5.0)]),
            ],
        ),
    ):
        bad_rc = copy.deepcopy(raw_live_t0)
        bad_rc["experiment"]["rotor_controls"] = r_ctrl_entries
        with pytest.raises(ConfigError, match=pattern_rc):
            parse_spec(bad_rc)

    # Coupled rotor t=0 founder override accepted; conflicting dormant coupling override refused.
    raw_coup_t0 = _division_template_world_raw(
        n_patches=1, with_channels=False, with_rotors=True, with_couplings=True
    )
    ok_coup_founder = copy.deepcopy(raw_coup_t0)
    ok_coup_founder["experiment"]["rotor_coupling_controls"] = [
        dict(coupling_id="coup_0a", per="rad_per_s", resistance=[dict(time=0.0, matrix=[[0.95, 0.2], [0.2, 1.35]])]),
        dict(coupling_id="coup_1a", per="rad_per_s", resistance=[dict(time=0.0, matrix=[[0.85, 0.2], [0.2, 1.25]])]),
    ]
    parse_spec(ok_coup_founder)
    bad_coup_dorm = copy.deepcopy(raw_coup_t0)
    bad_coup_dorm["experiment"]["rotor_coupling_controls"] = [
        dict(coupling_id="coup_0a", per="rad_per_s", resistance=[dict(time=0.0, matrix=[[0.85, 0.2], [0.2, 1.25]])]),
        dict(coupling_id="coup_1a", per="rad_per_s", resistance=[dict(time=0.0, matrix=[[0.85, 0.3], [0.3, 1.25]])]),
    ]
    with pytest.raises(ConfigError, match="initial scheduled rotor coupling resistance"):
        parse_spec(bad_coup_dorm)

    # Multi-founder (>=2 founders) partial schedule still validates ALL unscheduled dormant slots.
    raw_2f = _division_template_world_raw(
        n_patches=2,
        n_cells=4,
        dormant_cells=["cell_2", "cell_3"],
        distinct_patches=True,
        with_channels=True,
        with_rotors=True,
        events=[dict(time=0.001, mother="cell_0", daughter="cell_2", volume_fraction=0.5)],
    )
    parse_spec(raw_2f)
    bad_2f = copy.deepcopy(raw_2f)
    for rot_entry in bad_2f["model"][transporter.MODEL_KEY]["rotors"]:
        if rot_entry["id"] == "r_3a":
            rot_entry["drag"]["value"] = 99.0
    with pytest.raises(ConfigError, match="drag_value|gamma"):
        parse_spec(bad_2f)

    # Rod growth template mismatches (area_coupling, radius_m, inconsistent initial_length_m,
    # and sub-sphere declared rod volumes with explicit initial_length_m = 2*R).
    r_rod = 0.75e-6
    v_min_pL = (4.0 / 3.0) * math.pi * (r_rod**3) * 1e15
    raw_rod_f3 = _division_template_world_raw(
        n_patches=1,
        with_channels=False,
        with_rotors=False,
        area_coupling=cell_growth.AREA_COUPLING_ROD,
        radius_m=r_rod,
        v_cell=0.004,
        v_dorm=0.002,
    )
    bad_radius = copy.deepcopy(raw_rod_f3)
    bad_radius["model"]["operators"][1]["cells"][1]["radius_m"] = 0.60e-6
    with pytest.raises(ConfigError, match="radius_m"):
        parse_spec(bad_radius)

    bad_len = copy.deepcopy(raw_rod_f3)
    bad_len["model"]["operators"][1]["cells"][1]["initial_length_m"] = 5.0e-6
    with pytest.raises(ConfigError, match="initial_length_m"):
        parse_spec(bad_len)

    # Blocker 3 regression: sub-sphere dormant or founder rod (V < (4/3) pi R^3) with explicit
    # initial_length_m = 2*R must fail closed at parse_spec (never clamp exp_len to 2*R).
    raw_sub_dorm_rod = _division_template_world_raw(
        n_patches=1,
        with_channels=False,
        with_rotors=False,
        area_coupling=cell_growth.AREA_COUPLING_ROD,
        radius_m=r_rod,
        v_cell=0.004,
        v_dorm=0.0005,
        init_len_dorm=2.0 * r_rod,
        events=[dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
    )
    with pytest.raises(ConfigError, match="sphere minimum"):
        parse_spec(raw_sub_dorm_rod)

    raw_sub_founder_rod = _division_template_world_raw(
        n_patches=1,
        with_channels=False,
        with_rotors=False,
        area_coupling=cell_growth.AREA_COUPLING_ROD,
        radius_m=r_rod,
        v_cell=0.0005,
        v_dorm=0.002,
        init_len_cell=2.0 * r_rod,
        events=[],
    )
    with pytest.raises(ConfigError, match="sphere minimum"):
        parse_spec(raw_sub_founder_rod)

    # Binding-time enforcement even if a parsed SimulationSpec is mutated to bypass parse_spec.
    spec_ok = parse_spec(base_f3)
    t_decl_ok = dict(spec_ok.model.kinds)[transporter.KIND_ID]
    bad_rotors = (t_decl_ok.rotors[0], t_decl_ok.rotors[1]._replace(drag_value=8.5, gamma=8.5))
    bad_t_decl = transporter.RotorDeclaration(tuple(t_decl_ok), bad_rotors, t_decl_ok.couplings)
    bad_kinds = tuple(
        (k, bad_t_decl if k == transporter.KIND_ID else d) for k, d in spec_ok.model.kinds
    )
    mutated_spec = dataclasses.replace(
        spec_ok, model=dataclasses.replace(spec_ok.model, kinds=bad_kinds)
    )
    with pytest.raises(ConfigError, match="drag_value|gamma"):
        get_model(mutated_spec.model).initial_values(mutated_spec)

    # --- Finding 4: rod fixed-radius sphere minimum V >= (4/3)*pi*R^3 (L >= 2*R).
    # 0.004 pL rod with R = 0.75 um (L = 2.764 um) refused for 25/75 and 75/25 splits statically
    # and at runtime in both NumPy and compiled CPU JAX; 50/50 valid split passes.
    for bad_f in (0.25, 0.75):
        raw_bad_sched = _division_template_world_raw(
            n_patches=1,
            with_channels=False,
            with_rotors=False,
            area_coupling=cell_growth.AREA_COUPLING_ROD,
            radius_m=r_rod,
            v_cell=0.004,
            v_dorm=0.002,
            events=[dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=bad_f)],
        )
        with pytest.raises(ConfigError, match="sphere minimum"):
            parse_spec(raw_bad_sched)

    spec_rod = parse_spec(raw_rod_f3)
    m_rod = get_model(spec_rod.model)
    st_r0, p_r0 = m_rod.initial_values(spec_rod)
    st_r0_jx = jax.tree.map(jnp.asarray, st_r0)
    p_r0_jx = jax.tree.map(jnp.asarray, p_r0)
    jit_div = jax.jit(msd.apply_division_event, static_argnames=("xp",))

    for bad_f in (0.25, 0.75):
        pl_np = msd.DivisionEventPayload(0, 1, bad_f, bad_f, bad_f, True)
        st_bad_np, ok_np = msd.apply_division_event(st_r0, p_r0, pl_np, xp=np)
        assert not bool(ok_np)
        assert all(
            np.asarray(a).tobytes() == np.asarray(b).tobytes()
            for a, b in zip(st_bad_np, st_r0, strict=True)
        )
        pl_jx = msd.DivisionEventPayload(
            jnp.asarray(0, dtype=jnp.int64),
            jnp.asarray(1, dtype=jnp.int64),
            jnp.asarray(bad_f, dtype=jnp.float64),
            jnp.asarray(bad_f, dtype=jnp.float64),
            jnp.asarray(bad_f, dtype=jnp.float64),
            jnp.asarray(True),
        )
        st_bad_jx, ok_jx = jit_div(st_r0_jx, p_r0_jx, pl_jx, xp=jnp)
        assert not bool(ok_jx)
        assert all(
            np.asarray(a).tobytes() == np.asarray(b).tobytes()
            for a, b in zip(st_bad_jx, st_r0, strict=True)
        )

    # Valid 50/50 split of 0.004 pL rod (0.002 pL > 0.001767 pL) passes in NumPy and compiled JAX.
    pl_ok_np = msd.DivisionEventPayload(0, 1, 0.5, 0.5, 0.5, True)
    _, ok_50_np = msd.apply_division_event(st_r0, p_r0, pl_ok_np, xp=np)
    _, ok_50_jx = jit_div(
        st_r0_jx,
        p_r0_jx,
        msd.DivisionEventPayload(
            jnp.asarray(0, dtype=jnp.int64),
            jnp.asarray(1, dtype=jnp.int64),
            jnp.asarray(0.5, dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
            jnp.asarray(True),
        ),
        xp=jnp,
    )
    assert bool(ok_50_np) and bool(ok_50_jx)

    # Exact sphere boundary V == (4/3)*pi*R^3 (L == 2*R = 1.5 um) accepted (static schedule,
    # NumPy + compiled CPU JAX apply_division_event, apply_events, and own_valid);
    # just below (1 - 1e-6 and 1 - 1e-12) refused statically and in NumPy + compiled JAX.
    spec_exact = parse_spec(
        _division_template_world_raw(
            n_patches=1,
            with_channels=False,
            with_rotors=False,
            area_coupling=cell_growth.AREA_COUPLING_ROD,
            radius_m=r_rod,
            v_cell=2.0 * v_min_pL,
            v_dorm=v_min_pL,
            events=[dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
            jit=False,
        )
    )
    m_ex = get_model(spec_exact.model)
    st_ex0, p_ex = m_ex.initial_values(spec_exact)
    ctrl_ex = cs.control_values(spec_exact, [0.001])
    ctrl_ex1 = type(ctrl_ex)(*(np.asarray(v)[0] for v in ctrl_ex))
    jit_events = jax.jit(msd.apply_events, static_argnames=("xp",))
    jit_own_valid = jax.jit(msd.own_valid, static_argnames=("xp",))
    st_ex_np, ok_ex_np = msd.apply_events(st_ex0, ctrl_ex1, p_ex, xp=np)
    st_ex_jx, ok_ex_jx = jit_events(
        jax.tree.map(jnp.asarray, st_ex0),
        jax.tree.map(jnp.asarray, ctrl_ex1),
        jax.tree.map(jnp.asarray, p_ex),
        xp=jnp,
    )
    assert bool(ok_ex_np) and bool(ok_ex_jx)
    assert bool(msd.own_valid(st_ex_np, p_ex, xp=np))
    assert bool(jit_own_valid(st_ex_jx, jax.tree.map(jnp.asarray, p_ex), xp=jnp))
    lens_ex_np = np.asarray(cell_growth.cell_lengths_m(st_ex_np, p_ex, xp=np))
    lens_ex_jx = np.asarray(cell_growth.cell_lengths_m(st_ex_jx, p_ex, xp=np))
    assert np.allclose(lens_ex_np, [2.0 * r_rod, 2.0 * r_rod], rtol=1e-14, atol=0.0)
    assert np.allclose(lens_ex_jx, [2.0 * r_rod, 2.0 * r_rod], rtol=1e-14, atol=0.0)
    bal_ex = m_ex.balances(st_ex_np, p_ex)
    assert abs(float(bal_ex["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_ex["division_geometry_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_ex["division_material_split"]))) < 1e-14

    # Runtime compiled apply_events refusal when a 25/75 control arrives for the 0.004 pL rod.
    ctrl_bad = ctrl_ex1._replace(
        division_due=np.array([1.0], dtype=np.float64),
        division_mother_slot=np.array([0], dtype=np.int64),
        division_volume_fraction=np.array([0.25], dtype=np.float64),
        division_area_fraction=np.array([0.25], dtype=np.float64),
        division_rotor_fraction=np.array([0.25], dtype=np.float64),
    )
    st_ev_bad_np, ok_ev_bad_np = msd.apply_events(st_r0, ctrl_bad, p_r0, xp=np)
    st_ev_bad_jx, ok_ev_bad_jx = jit_events(
        st_r0_jx, jax.tree.map(jnp.asarray, ctrl_bad), p_r0_jx, xp=jnp
    )
    assert not bool(ok_ev_bad_np) and not bool(ok_ev_bad_jx)
    assert np.array_equal(np.asarray(st_ev_bad_np.division_active_cell_mask), [1, 0])
    assert np.array_equal(np.asarray(st_ev_bad_jx.division_active_cell_mask), [1, 0])

    for eps_below in (1e-6, 1e-12):
        v_below = 2.0 * v_min_pL * (1.0 - eps_below)
        with pytest.raises(ConfigError, match="sphere minimum"):
            parse_spec(
                _division_template_world_raw(
                    n_patches=1,
                    with_channels=False,
                    with_rotors=False,
                    area_coupling=cell_growth.AREA_COUPLING_ROD,
                    radius_m=r_rod,
                    v_cell=v_below,
                    v_dorm=v_min_pL,
                    events=[dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
                )
            )
        spec_bl = parse_spec(
            _division_template_world_raw(
                n_patches=1,
                with_channels=False,
                with_rotors=False,
                area_coupling=cell_growth.AREA_COUPLING_ROD,
                radius_m=r_rod,
                v_cell=v_below,
                v_dorm=v_min_pL,
                events=[],
            )
        )
        st_bl, p_bl = get_model(spec_bl.model).initial_values(spec_bl)
        _, ok_bl_np = msd.apply_division_event(st_bl, p_bl, pl_ok_np, xp=np)
        _, ok_bl_jx = jit_div(
            jax.tree.map(jnp.asarray, st_bl),
            jax.tree.map(jnp.asarray, p_bl),
            msd.DivisionEventPayload(
                jnp.asarray(0, dtype=jnp.int64),
                jnp.asarray(1, dtype=jnp.int64),
                jnp.asarray(0.5, dtype=jnp.float64),
                jnp.asarray(0.5, dtype=jnp.float64),
                jnp.asarray(0.5, dtype=jnp.float64),
                jnp.asarray(True),
            ),
            xp=jnp,
        )
        assert not bool(ok_bl_np) and not bool(ok_bl_jx)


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
        _assert_moving_slot_division_review2_regressions()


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
