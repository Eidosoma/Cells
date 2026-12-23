"""The composite's admission of operators' in-step writers beside declared kinds.

docs/INNER_MODEL_V4_DESIGN.md §7.4 (k) gap 8 and §7.5 version 1; the lead's rulings (15 November):
the core's binding refuses inner movers by node and leaves the operators' writers to the
composite. An operator's in-step process declares its writers by node kind (the contract's
moves_in_step), so it is taken to move its species at every node of that kind.
- Gap 8, one writer: an operator that writes a row a kind holds is refused, naming the kind, the
  row and the operator; on the other node kind or another species it is admitted.
- §7.5 version 1: an operator that writes a row an exact-booked passive route moves (the bound
  passive_exact, the kind's own fixpoint) is refused, naming the operator, the route and the row;
  on a tableau-booked route's row or an unrelated row it is admitted. (Marking such a route
  tableau-booked instead needs a core seam, queued after the landing.)
- Without a declared kind, or without an in-step process, neither check is made.

The planted operator `tests.operator.writer@1` is an in-step process that moves nothing and declares the
rows it writes; it is registered for each test only.
"""

import dataclasses
import re
from typing import NamedTuple

import jax
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.kinds import passive_routes
from cells.models import pump_composite
from cells.models.surface_pump_v3 import MembraneProcess
from cells.operators import OPERATORS, contract
from cells.registry import kind_registry
from cells.registry.inventory_species import add_inventory_species
from cells.registry.models import get_model
from tests import kind_fixtures as kf
from validation.tissue import pump_water_fixtures as wfx
from validation.tissue import secreted_species_fixtures as fx

WRITER = "tests.operator.writer@1"
HELD = "F"  # The planted kind's held species: moved by nothing in the inner step at a cell.
P = 100.0 / (1e15 * fx.CONTACT_AREA_M2 * 2.0)  # The closed pair's route, k = 100/s.


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


class Declared(NamedTuple):
    law: str
    rows: tuple  # ((species, "cell" | "outside"), ...): the rows it declares it writes.


class Writer(contract.Operator):
    """An in-step process that moves nothing and declares the rows it writes."""

    LAW_ID = WRITER
    PROCESS = True

    def parse(self, raw, base, inner_model):
        return Declared(self.LAW_ID, tuple((row["species"], row["kind"]) for row in raw["rows"]))

    def to_dict(self, declaration, base):
        rows = [dict(species=s, kind=k) for s, k in declaration.rows]
        return dict(law=self.LAW_ID, rows=rows)

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return {}, {}

    def moves_in_step(self, spec, declaration):
        return declaration.rows

    def process(self, control, p):
        def none(ci, co, volume, voltage, *, xp):
            return MembraneProcess(xp.zeros_like(ci), xp.zeros_like(voltage), True)

        return none


class Event(contract.Operator):
    """Not an in-step process: its moves_in_step is never read."""

    LAW_ID = "tests.operator.event_writer@1"
    EVENT = True

    def moves_in_step(self, spec, declaration):
        return declaration.rows


def declared(*rows):
    return Declared(WRITER, tuple(rows))


@pytest.fixture
def writer(monkeypatch):
    monkeypatch.setitem(OPERATORS, WRITER, Writer())


def with_writer(raw, *rows):
    """A composite definition of raw (@3 or composite) with the planted writer declared last."""
    out = cs.frozen_definition(raw) if raw["model"]["id"] != cs.MODEL_ID else dict(raw)
    out["model"] = dict(out["model"])
    out["model"]["operators"] = [
        *out["model"]["operators"],
        dict(law=WRITER, rows=[dict(species=s, kind=k) for s, k in rows]),
    ]
    return out


# ------------------------------------------------------------------ gap 8: held rows

HOLDING = dataclasses.replace(kf.EXCHANGE, held_rows=lambda declaration: ((HELD, declaration[1]),))


def holding_registry():
    out = kind_registry.KindRegistry()
    out.register(HOLDING)
    return out


def holding_world():
    """The core's seam world (heredity cell D with B, which the exchange kind moves) with F, which
    the planted kind holds at its cell (cell_0)."""
    raw = wfx.heredity_cell("D", end_time=0.004)
    for species in ("B", HELD):
        raw = add_inventory_species(
            raw, species, trace_mM=1.0, diffusivity_m2_per_s=1e-10, floor_fmol=1e-12
        )
    return kf.declare(raw, rate=1e-3)


def test_an_operator_writing_a_held_row_is_refused(writer):
    with kind_registry.scope(holding_registry()):
        parse_spec(cs.frozen_definition(holding_world()))  # The kind alone holds F at cell_0.
        message = (
            f"Kind {kf.KIND_ID} holds F at cell_0, which {WRITER} moves in the step (its in-step "
            "process moves F at every cell node); a held row is moved by nothing in the step "
            "(one writer)"
        )
        with pytest.raises(ConfigError, match=re.escape(message)):
            parse_spec(with_writer(holding_world(), (HELD, "cell")))


@pytest.mark.parametrize("row", [(HELD, "outside"), ("B", "cell")], ids=("outside", "species"))
def test_the_writer_on_another_node_kind_or_species_is_admitted(writer, row):
    with kind_registry.scope(holding_registry()):
        spec = parse_spec(with_writer(holding_world(), row))
        pairs = [(op, d) for op, d, _ in cs.entries(spec)]
        assert pump_composite.held_row_errors(pairs, spec) == []
        assert pump_composite.operator_writers(pairs, spec)  # The writer is read, and admitted.


def test_only_an_in_step_process_is_a_writer():
    with kind_registry.scope(holding_registry()):
        spec = parse_spec(cs.frozen_definition(holding_world()))
        pairs = [(Writer(), declared((HELD, "cell"))), (Event(), declared((HELD, "cell")))]
        errors = pump_composite.held_row_errors(pairs, spec)
        assert len(errors) == 1 and errors[0].startswith(f"Kind {kf.KIND_ID} holds F at cell_0")
        assert WRITER in errors[0]  # Only the in-step process: an event part is not a writer.
        assert pump_composite.operator_writers(pairs, spec) == {(HELD, "cell_0"): (WRITER,)}


# ------------------------------------------------------------------ §7.5: exact-booked rows


def route(rid, permeability, *, species=fx.SPECIES):
    """A neutral route on the contact patch (cell_0 to ecs_0), in FR-4's form."""
    return {
        "id": rid,
        "patch": "contact_0",
        "law": passive_routes.LAW_ID,
        "species": species,
        "permeability_m_per_s": permeability,
    }


def pair(*rows, wall_s=0.0, routes=None):
    """The closed pair (FR-1's face-free world W) as a composition with passive routes on its
    contact patch, and the planted writer when rows are given. wall_s: S's permeability on the
    wall patch to the held bath, which then also moves S at cell_0 (the route is tableau-booked)."""
    raw = fx.face_free(end=0.004)
    m = raw["model"]
    if wall_s:
        m["membranes"][0]["permeability_m_per_s"][fx.SPECIES] = wall_s
    m[passive_routes.MODEL_KEY] = routes or [route("leak_S", P)]
    return with_writer(raw, *rows) if rows else raw


def exact_mask(raw):
    spec = parse_spec(raw)
    _, p = get_model(spec.model).initial_values(spec)
    return p.passive_exact.tolist()


def test_the_rule_names_the_passive_kind():
    assert pump_composite.PASSIVE_ROUTES_ID == passive_routes.KIND_ID


@pytest.mark.parametrize("kind, node", [("cell", "cell_0"), ("outside", "ecs_0")])
def test_an_operator_writing_an_exact_routes_row_is_refused(writer, kind, node):
    assert exact_mask(pair()) == [True]
    message = (
        f"{WRITER} moves S at every {kind} node in the step (its in-step process), and the "
        f"passive route leak_S books S at {node} exactly (§7.5); version 1 refuses this "
        "because it cannot yet downgrade the route to tableau booking where an operator writes "
        "its row"
    )
    with pytest.raises(ConfigError, match=re.escape(message)):
        parse_spec(pair((fx.SPECIES, kind)))


@pytest.mark.parametrize("kind", ["cell", "outside"])
def test_the_writer_on_a_tableau_booked_routes_row_is_admitted(writer, kind):
    assert exact_mask(pair(wall_s=1e-9)) == [False]  # The wall patch also moves S at cell_0.
    spec = parse_spec(pair((fx.SPECIES, kind), wall_s=1e-9))
    _, p = get_model(spec.model).initial_values(spec)
    pairs = [(op, d) for op, d, _ in cs.entries(spec)]
    assert pump_composite.exact_row_errors(pairs, spec, p) == []


def test_the_writer_on_an_unrelated_row_is_admitted(writer):
    spec = parse_spec(pair(("K", "cell"), ("K", "outside")))
    _, p = get_model(spec.model).initial_values(spec)
    assert p.passive_exact.tolist() == [True]  # The exact route stays exact.
    pairs = [(op, d) for op, d, _ in cs.entries(spec)]
    assert pump_composite.exact_row_errors(pairs, spec, p) == []


def test_a_route_without_permeability_moves_no_row():
    spec = parse_spec(pair(routes=[route("leak_S", P), route("idle_T", 0.0)]))
    _, p = get_model(spec.model).initial_values(spec)
    errors = pump_composite.exact_row_errors([(Writer(), declared((fx.SPECIES, "cell")))], spec, p)
    assert len(errors) == 1 and "passive route leak_S books S at cell_0" in errors[0]


# ------------------------------------------------------------------ the guard


def test_no_check_is_made_without_a_kind_or_an_in_step_process(monkeypatch):
    def refuse(*args):
        raise AssertionError("an operator-writer check ran")

    monkeypatch.setattr(pump_composite, "held_row_errors", refuse)
    monkeypatch.setattr(pump_composite, "exact_row_errors", refuse)
    # Today's symport composition: an in-step process, no kind.
    parse_spec(cs.frozen_definition(wfx.with_symport(wfx.with_water(wfx.heredity_cell("D")))))
    # A kind without an in-step process.
    parse_spec(pair())
    with kind_registry.scope(holding_registry()):
        parse_spec(cs.frozen_definition(holding_world()))
    spec = parse_spec(pair())
    assert pump_composite.operator_writers([(Event(), declared((fx.SPECIES, "cell")))], spec) == {}


# ------------------------------------------------------------------ FR-65 Phase A1: cell_growth@1


def _cg_grounded_phase2b_world(
    *,
    v_cell: float = 2e-3,
    area_m2: float = 1e-11,
    cap_F: float = 1e-13,
    v_m0: float = -0.060,
    spacing_m: float = 5e-6,
    area_coupling: str = "explicit",
    radius_m: float | None = None,
    initial_length_m: float | None = None,
    volume_rate: float = 0.0,
    area_rate: float = 0.0,
    capacitance_accounting: str = "dissipated_heat",
    max_dilute: float = 0.10,
    with_continuum: bool = True,
    with_gauge: bool = True,
    buffered_v1: bool = False,
    buffered_general: bool = False,
    dt: float = 1e-3,
    end_time: float = 0.008,
):
    """Minimal self-contained Phase A1 world for fast host/NumPy Reference 1, Reference 2,
    and planted-failure tests (jit=False for < 1 s Tier-1 runtime)."""
    import math

    from cells.kinds import proton_buffer
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    v_vox = 1e15 * spacing_m**3
    q0 = cap_F * v_m0  # C on cell_0; -q0 on port_0

    if buffered_general:
        # Two-ligand (H, Mg) cells.binding.rapid_binding@1 with ATP binder (forms: HATP, MgATP).
        k_h = c0_mM * 10.0 ** (-6.5)  # mM
        k_mg = c0_mM * 10.0 ** (-4.0)  # mM
        species = [
            dict(id="K", valence=1, standard_mu_RT=0.0),
            dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="Mg", valence=2, standard_mu_RT=0.0),
            dict(
                id="ATP",
                valence=-4,
                standard_mu_RT=0.0,
                forms=[
                    dict(id="HATP", counts=dict(H=1), standard_mu_RT=math.log(k_h / c0_mM)),
                    dict(id="MgATP", counts=dict(Mg=1), standard_mu_RT=math.log(k_mg / c0_mM)),
                ],
            ),
        ]
        valences = {"K": 1, "Cl": -1, "H": 1, "Mg": 2, "ATP": -4}
        h0, mg0, atp0 = 1e-4, 1.0, 5.0  # free H (pH 7.0), free Mg (1 mM), total ATP (5 mM)
        denom = 1.0 + h0 / k_h + mg0 / k_mg
        h_tot = h0 + atp0 * (h0 / k_h) / denom
        mg_tot = mg0 + atp0 * (mg0 / k_mg) / denom
        cell_conc = {"K": 140.0, "Cl": 120.0, "H": h_tot, "Mg": mg_tot, "ATP": atp0}
        port_conc = {"K": 140.0, "Cl": 140.0, "H": 1e-4, "Mg": 1.0, "ATP": 1e-3}
        stage_reads = [
            dict(
                read_id=proton_buffer.GENERAL_READ_ID,
                ligand_rows=["H", "Mg"],
                proton_row="H",
                binders={"cell_0": ["ATP"]},
                k_on_per_mM_s={"ATP": {"H": 1e7, "Mg": 1e5}},
            )
        ]
    elif buffered_v1:
        # Two monoprotic buffers B1 (pKa 6.8), B2 (pKa 7.4) on cell_0.
        k1 = c0_mM * 10.0 ** (-6.8)
        k2 = c0_mM * 10.0 ** (-7.4)
        species = [
            dict(id="K", valence=1, standard_mu_RT=0.0),
            dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="B1", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-6.8 * ln10),
            dict(id="B2", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.4 * ln10),
        ]
        valences = {"K": 1, "Cl": -1, "H": 1, "B1": -1, "B2": -1}
        h0, b1, b2 = c0_mM * 10.0 ** (-7.1), 25.0, 15.0
        h_tot = h0 + b1 * h0 / (h0 + k1) + b2 * h0 / (h0 + k2)
        cell_conc = {"K": 140.0, "Cl": 100.0, "H": h_tot, "B1": b1, "B2": b2}
        port_conc = {"K": 140.0, "Cl": 140.0, "H": 1e-4, "B1": 1e-3, "B2": 1e-3}
        stage_reads = [
            dict(
                read_id=proton_buffer.KIND_ID,
                proton_row="H",
                buffers={"cell_0": ["B1", "B2"]},
                k_on_per_mM_s={"B1": 1e8, "B2": 1e8},
            )
        ]
    else:
        species = [
            dict(id="K", valence=1, standard_mu_RT=0.0),
            dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            dict(id="S", valence=0, standard_mu_RT=0.0),
        ]
        valences = {"K": 1, "Cl": -1, "S": 0}
        cell_conc = {"K": 140.0, "Cl": 140.0, "S": 2.0}
        port_conc = {"K": 140.0, "Cl": 140.0, "S": 2.0}
        stage_reads = []

    cell_amts = {s: cell_conc[s] * v_cell for s in valences}
    port_amts = {s: port_conc[s] * v_vox for s in valences}
    # Charge-balance anchors so Q_c = q0, Q_o = -q0 (Q_c + Q_o == 0).
    fixed_cell = (q0 / CHARGE_PER_FMOL) - sum(valences[s] * cell_amts[s] for s in valences)
    fixed_port = (-q0 / CHARGE_PER_FMOL) - sum(valences[s] * port_amts[s] for s in valences)
    cm = cap_F / area_m2

    cell_entry = dict(
        cell_id="cell_0",
        area_coupling=area_coupling,
        patches=[dict(membrane_id="m_0", specific_capacitance_F_per_m2=cm)],
    )
    if radius_m is not None:
        cell_entry["radius_m"] = radius_m
    if initial_length_m is not None:
        cell_entry["initial_length_m"] = initial_length_m

    ops = [
        dict(law=ms_op.LAW_ID, populations=[]),
        dict(
            law=cg_op.LAW_ID,
            cells=[cell_entry],
            capacitance_accounting=capacitance_accounting,
            max_dilute_volume_fraction=max_dilute,
        ),
    ]
    exp_extra = {
        cg_op.CONTROLS_KEY: [
            dict(
                cell_id="cell_0",
                schedule=[
                    dict(
                        time=0.0,
                        volume_rate_pL_per_s=volume_rate,
                        **({"area_rate_m2_per_s": area_rate} if area_coupling == "explicit" else {}),
                    )
                ],
            )
        ]
    }
    if with_continuum:
        grid_species_id = "S" if "S" in valences else "K"
        electrolyte = (
            None
            if grid_species_id == "S"
            else dict(counter_ion="Cl", background_ionic_strength_mM=140.0, max_liquid_junction_V=1e-3)
        )
        grid_op = dict(
            law=cfe.LAW_ID,
            overlap_mode="volume_partitioned",
            grid=dict(
                shape=[2, 2, 2],
                low_m=[0.0, 0.0, 0.0],
                spacing_m=[spacing_m, spacing_m, spacing_m],
                boundaries={
                    "x_low": {"kind": "neumann"},
                    "x_high": {"kind": "neumann"},
                    "y_low": {"kind": "neumann"},
                    "y_high": {"kind": "neumann"},
                    "z_low": {"kind": "neumann"},
                    "z_high": {"kind": "neumann"},
                },
            ),
            species=[
                dict(
                    id=grid_species_id,
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=port_conc[grid_species_id]),
                    catalogue=None,
                    evidence=None,
                )
            ],
            ports=[
                dict(
                    id="p_0",
                    outside_node="port_0",
                    footprint=dict(law="nearest"),
                    exchange_interval_steps=2,
                    initial_position_m=[0.5 * spacing_m, 0.5 * spacing_m, 0.5 * spacing_m],
                )
            ],
        )
        if electrolyte is not None:
            grid_op["electrolyte"] = electrolyte
        ops.append(grid_op)
        exp_extra[cfe.TRAJECTORIES_KEY] = {
            "p_0": [dict(time=0.0, position_m=[0.5 * spacing_m, 0.5 * spacing_m, 0.5 * spacing_m])]
        }

    model = dict(
        id=cs.MODEL_ID,
        inner_model="cells.model.resolved_pump_tissue@3",
        operators=ops,
        temperature_K=310.15,
        standard_concentration_mM=c0_mM,
        species=species,
        cells=[
            dict(
                id="cell_0",
                volume_pL=v_cell,
                initial_amount_fmol=cell_amts,
                fixed_charge_equivalent_fmol=fixed_cell,
                initial_charge_C=q0,
            )
        ],
        extracellular=[
            dict(
                id="port_0",
                volume_pL=v_vox,
                initial_amount_fmol=port_amts,
                fixed_charge_equivalent_fmol=fixed_port,
                initial_charge_C=-q0,
                reservoir=False,
                boundary_potential_V=0.0,
            )
        ],
        closure=dict(
            law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
            gauge_reference=("port_0" if with_gauge else None),
        ),
        membranes=[
            dict(
                id="m_0",
                inside="cell_0",
                outside="port_0",
                area_m2=area_m2,
                capacitance_F=cap_F,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        ],
        channels=[],
        junctions=[],
        faces=[],
    )
    if stage_reads:
        model[proton_buffer.MODEL_KEY] = stage_reads

    return dict(
        schema_version=1,
        model=model,
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, end_time],
            membrane_controls=[dict(membrane_id="m_0", schedule=[dict(time=0.0, availability=1.0)])],
            channel_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            **exp_extra,
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(16, int(round(end_time / dt)) + 4),
            capacity=1,
            extracellular_capacity=1,
            membrane_capacity=1,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=0,
            max_trace_bytes=1 << 26,
            jit=False,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-12),
        ),
    )


def test_cell_growth_declarations_inactive_mask_and_spherocylinder_drag():
    """FR-65 Phase A1 unit guards: round-trip parse/to_dict, negative/invalid refusals,
    inactive-cell masking (~view.active), and closed-form spherocylinder Stokes resistance."""
    import math
    import numpy as np

    from cells.execution.live_session import (
        spherocylinder_body_resistance_si,
        spherocylinder_grand_resistance,
    )
    from cells.operators import cell_growth as cg_op

    # 1. Round-trip for rod, sphere, explicit (Mode 1 & Mode 2).
    r_rod = 0.5e-6
    v0_rod = float(((5.0 / 12.0) * math.pi * (r_rod**3) * 1e15) * 4.0)  # L > 2R
    for coupling, kwargs in (
        ("rod_constant_radius", dict(v_cell=v0_rod, radius_m=r_rod, volume_rate=1e-4)),
        ("isotropic_sphere", dict(v_cell=2e-3, volume_rate=1e-4, capacitance_accounting="electromechanical_work")),
        ("explicit", dict(v_cell=2e-3, volume_rate=1e-4, area_rate=1e-12)),
    ):
        raw = _cg_grounded_phase2b_world(area_coupling=coupling, with_continuum=False, **kwargs)
        spec = parse_spec(raw)
        spec2 = parse_spec(spec.to_dict())
        assert spec2.to_dict() == spec.to_dict()

    # 2. Refusals: negative rates, explicit area rate on rod, L_0 < 2R.
    with pytest.raises(ConfigError, match="negative growth volume_rate_pL_per_s"):
        parse_spec(_cg_grounded_phase2b_world(with_continuum=False, volume_rate=-1e-4))
    with pytest.raises(ConfigError, match="negative growth area_rate_m2_per_s"):
        parse_spec(_cg_grounded_phase2b_world(with_continuum=False, area_rate=-1e-12))
    raw_bad_ar = _cg_grounded_phase2b_world(
        area_coupling="rod_constant_radius",
        v_cell=v0_rod,
        radius_m=r_rod,
        volume_rate=1e-4,
        with_continuum=False,
    )
    raw_bad_ar["experiment"][cg_op.CONTROLS_KEY][0]["schedule"][0]["area_rate_m2_per_s"] = 1e-12
    with pytest.raises(ConfigError, match="area_rate_m2_per_s > 0"):
        parse_spec(raw_bad_ar)
    with pytest.raises(ConfigError, match="initial_length_m"):
        parse_spec(
            _cg_grounded_phase2b_world(
                area_coupling="rod_constant_radius",
                v_cell=v0_rod,
                radius_m=r_rod,
                initial_length_m=1.5 * r_rod,
                with_continuum=False,
            )
        )

    # 3. Inactive cell masking (~view.active) zeros every growth increment.
    spec = parse_spec(
        _cg_grounded_phase2b_world(
            area_coupling="rod_constant_radius",
            v_cell=v0_rod,
            radius_m=r_rod,
            volume_rate=0.5,
            with_continuum=False,
        )
    )
    model = get_model(spec.model)
    state0, p0 = model.initial_values(spec)
    ctrl = cs.control_values(spec, [0.0])
    ctrl0 = type(ctrl)(*(np.asarray(v)[0] for v in ctrl))
    view_inactive = model.view(p0, state0, xp=np)._replace(active=np.zeros_like(p0.active))
    growth_op = model.operators[1]
    state1, ok1 = growth_op.half_step(state0, 0.001, ctrl0, p0, xp=np, view=view_inactive)
    assert bool(ok1)
    assert float(state1.growth_volume_increment_pL[0]) == 0.0
    assert float(state1.membrane_area_increment_m2[0]) == 0.0
    assert float(state1.membrane_capacitance_increment_F[0]) == 0.0
    assert float(state1.growth_volume_work_pJ[0]) == 0.0
    assert float(state1.growth_cap_dissipated_energy_pJ[0]) == 0.0

    # 4. Spherocylinder closed-form Stokes resistance & GrandResistanceCoupling helper (§2.5, Tirado p=L/(2R)).
    eta = 1.0e-3
    R = 0.5e-6
    L1, L_mid, L2 = 2.0e-6, 3.0e-6, 4.0e-6
    rbb1 = spherocylinder_body_resistance_si(L1, R, eta)
    rbb_mid = spherocylinder_body_resistance_si(L_mid, R, eta)
    rbb2 = spherocylinder_body_resistance_si(L2, R, eta)
    # Independent 50-digit Decimal precomputed Tirado & Garcia de la Torre (1979/1980) references
    # (no tautological formula repetition):
    # p = 3.0 (L = 3 um, R = 0.5 um, eta = 1e-3 Pa*s):
    ref_p3 = np.array(
        [
            1.8615302405973775e-08,
            1.8615302405973775e-08,
            1.5662266288597820e-08,
            3.8378493055577319e-20,
            3.8378493055577319e-20,
            9.4247779607693804e-21,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.diag(rbb_mid), ref_p3, rtol=1e-12, atol=0.0)
    # p = 2.0 (L1 = 2 um) and p = 4.0 (L2 = 4 um) + strict monotonicity with length:
    ref_p2 = np.array(
        [
            1.4934210787824842e-08,
            1.4934210787824842e-08,
            1.3327402895506122e-08,
            1.7557644162837683e-20,
            1.7557644162837683e-20,
            6.2831853071795867e-21,
        ],
        dtype=np.float64,
    )
    ref_p4 = np.array(
        [
            2.1987372205695248e-08,
            2.1987372205695248e-08,
            1.7749338405254024e-08,
            7.0516917077121639e-20,
            7.0516917077121639e-20,
            1.2566370614359173e-20,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.diag(rbb1), ref_p2, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.diag(rbb2), ref_p4, rtol=1e-12, atol=0.0)
    assert np.all(np.diag(rbb2) > np.diag(rbb1))  # strictly monotonic with length
    assert np.all(np.diag(spherocylinder_body_resistance_si(30.0 * 2.0 * R, R, eta)) > np.diag(rbb2))

    # Exact Stokes sphere isotropy at L = 2*R (p = 1) invariant under rotated body_axis.
    g_sph_trans = 6.0 * math.pi * eta * R
    g_sph_rot = 8.0 * math.pi * eta * (R**3)
    ref_sph = np.diag([g_sph_trans, g_sph_trans, g_sph_trans, g_sph_rot, g_sph_rot, g_sph_rot])
    for ax in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 2.0, -3.0)):
        rbb_sph = spherocylinder_body_resistance_si(2.0 * R, R, eta, body_axis=ax)
        np.testing.assert_allclose(np.diag(rbb_sph), np.diag(ref_sph), rtol=1e-14, atol=0.0)
        assert float(np.max(np.abs(rbb_sph - np.diag(np.diag(rbb_sph))))) == 0.0

    # Refusal of L < 2R and unsupported aspect ratios p = 1.5 and p = 35.0.
    with pytest.raises(ConfigError, match="length_m"):
        spherocylinder_body_resistance_si(1.5 * R, R, eta)
    for bad_p in (1.5, 35.0):
        with pytest.raises(ConfigError, match=r"\[2, 30\]"):
            spherocylinder_body_resistance_si(bad_p * 2.0 * R, R, eta)

    # GrandResistanceCoupling Schur complement & mobility check (single mapping & sequence forms).
    r_bw = np.array([[0.0], [0.0], [-1.5e-15], [0.0], [0.0], [2.5e-21]])
    r_ww = np.array([[4.0e-21]])
    c1 = spherocylinder_grand_resistance(L1, R, eta, {"rotor_ids": ("r0",), "R_BW": r_bw, "R_WW": r_ww})
    c1_seq = spherocylinder_grand_resistance(L1, R, eta, [{"rotor_id": "r0", "R_BW": r_bw[:, 0], "R_WW": 4.0e-21}])
    assert np.array_equal(c1.effective_shaft_resistance_pN_nm_s_per_rad(), c1_seq.effective_shaft_resistance_pN_nm_s_per_rad())
    c2 = spherocylinder_grand_resistance(L2, R, eta, {"rotor_ids": ("r0",), "R_BW": r_bw, "R_WW": r_ww})
    r_eff1_ref = 2.8364565151729368
    mv_z1_ref = 1.1255006033514499e-07
    mo_z1_ref = -3.9788735772973832e-01
    np.testing.assert_allclose(float(c1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]), r_eff1_ref, rtol=1e-12, atol=0.0)
    # Longer rod -> larger R_eff (stiffer shaft load) and smaller forward mobility M_v[2, 0].
    assert float(c2.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) > float(c1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    mv1, mo1 = c1.propulsion_mobility()
    mv2, _ = c2.propulsion_mobility()
    np.testing.assert_allclose(float(mv1[2, 0]), mv_z1_ref, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(float(mo1[2, 0]), mo_z1_ref, rtol=1e-12, atol=0.0)
    assert float(mv2[2, 0]) < float(mv1[2, 0])
    # Sequence-form R_BW rejects non-numeric entries and 2D arrays with ConfigError (not ValueError).
    for bad_bw in (["a", "b", "c", "d", "e", "f"], np.zeros((3, 2))):
        with pytest.raises(ConfigError, match="R_BW"):
            spherocylinder_grand_resistance(
                L1, R, eta, [{"rotor_id": "r0", "R_BW": bad_bw, "R_WW": 4.0e-21}]
            )

    # 5. Blocker 1 + Polish #1 runtime sanitization under warnings.simplefilter('error'):
    # negative/NaN/±Inf rates, step size, state volume, and C+dC < 0 on dense Cholesky return ok=False
    # with 0 RuntimeWarnings and 0 LinAlgErrors; 0-patch explicit cell refuses runtime area_rate > 0.
    import warnings

    raw_res_chk = _cg_grounded_phase2b_world(
        area_coupling="explicit", v_cell=2e-3, volume_rate=1e-4, area_rate=0.0, with_continuum=False
    )
    raw_res_chk["model"]["extracellular"][0]["reservoir"] = True
    raw_res_chk["model"]["extracellular"][0]["initial_charge_C"] = 0.0
    raw_res_chk["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"] = 0.0
    raw_res_chk["model"]["closure"]["gauge_reference"] = None
    spec_res_chk = parse_spec(raw_res_chk)
    m_res = get_model(spec_res_chk.model)
    st_r0, p_r0 = m_res.initial_values(spec_res_chk)
    c_r = cs.control_values(spec_res_chk, [0.0])
    c_r0 = type(c_r)(*(np.asarray(v)[0] for v in c_r))
    gop_r = m_res.operators[1]
    v_r0 = m_res.view(p_r0, st_r0, xp=np)
    bad_rt_cases = [
        (1e-3, c_r0._replace(growth_volume_rate_pL_s=np.array([-1e6])), st_r0),
        (1e-3, c_r0._replace(growth_volume_rate_pL_s=np.array([-np.inf])), st_r0),
        (0.0, c_r0._replace(growth_volume_rate_pL_s=np.array([np.inf])), st_r0),
        (1e-3, c_r0._replace(growth_area_rate_m2_s=np.array([-1e-5])), st_r0),  # C + dC < 0!
        (float("inf"), c_r0, st_r0),
        (1e-3, c_r0, st_r0._replace(growth_volume_increment_pL=np.array([np.inf]))),
        (1e-3, c_r0, st_r0._replace(membrane_area_increment_m2=np.array([np.nan]))),
        (1e-3, c_r0, st_r0._replace(membrane_capacitance_increment_F=np.array([-1.0]))),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for h_bad, c_bad, s_bad in bad_rt_cases:
            _, ok_bad = gop_r.half_step(s_bad, h_bad, c_bad, p_r0, xp=np, view=v_r0)
            assert not bool(ok_bad)

    # 0-patch explicit cell refuses synthetic runtime growth_area_rate_m2_s > 0.
    raw_0p = _cg_grounded_phase2b_world(
        area_coupling="explicit", v_cell=2e-3, volume_rate=1e-4, area_rate=0.0, with_continuum=False
    )
    raw_0p["model"]["operators"][1]["cells"][0]["patches"] = []
    spec_0p = parse_spec(raw_0p)
    m_0p = get_model(spec_0p.model)
    st_0p, p_0p = m_0p.initial_values(spec_0p)
    c_0p = cs.control_values(spec_0p, [0.0])
    c_0p_bad = type(c_0p)(*(np.asarray(v)[0] for v in c_0p))._replace(
        growth_area_rate_m2_s=np.array([1e-12])
    )
    gop_0p = m_0p.operators[1]
    assert not bool(gop_0p.control_valid(c_0p_bad, p_0p, xp=np))
    _, ok_0p = gop_0p.half_step(
        st_0p, 1e-3, c_0p_bad, p_0p, xp=np, view=m_0p.view(p_0p, st_0p, xp=np)
    )
    assert not bool(ok_0p)

    # Blocker 2 unit regression: growth_area_rate_m2_s resolves to "m2/s" (not "s").
    from cells.records import run_view

    assert dict(run_view.SUFFIX_UNITS)["_m2_s"] == "m2/s"
    assert run_view._suffix_unit("growth_area_rate_m2_s") == "m2/s"

    # 6. Increment-grid compatibility for max_voxel_volume_fraction (total, increment, or absent).
    import jax.numpy as jnp

    class _MockFieldLayout(NamedTuple):
        field_voxel_volume_pL: object
        growth_port_cell_weights: object

    class _MockTotalFieldState(NamedTuple):
        field_amount_fmol: object
        field_anchored_voxels: object
        field_anchored_weights: object

    class _MockIncrementFieldState(NamedTuple):
        field_amount_increment_fmol: object
        field_anchored_voxels: object
        field_anchored_weights: object

    class _MockNoGridFieldState(NamedTuple):
        field_anchored_voxels: object
        field_anchored_weights: object

    p_f = _MockFieldLayout(np.asarray(0.125), np.array([[1.0]], dtype=np.float64))
    idx_f = np.array([[0, 1]], dtype=np.int64)
    w_f = np.array([[0.75, 0.25]], dtype=np.float64)
    vols_f = np.array([0.01], dtype=np.float64)
    act_f = np.array([True])
    st_tot = _MockTotalFieldState(np.zeros((1, 1, 1, 2), dtype=np.float64), idx_f, w_f)
    st_inc = _MockIncrementFieldState(np.zeros((1, 1, 1, 2), dtype=np.float64), idx_f, w_f)
    st_none = _MockNoGridFieldState(idx_f, w_f)
    phi_ref = 0.01 * 0.75 / 0.125
    for xp_mod in (np, jnp):
        fn_phi = (
            cg_op.max_voxel_volume_fraction
            if xp_mod is np
            else jax.jit(cg_op.max_voxel_volume_fraction, static_argnames=("xp",))
        )
        pm, vm, am = jax.tree.map(xp_mod.asarray, (p_f, vols_f, act_f))
        phi_tot = float(fn_phi(jax.tree.map(xp_mod.asarray, st_tot), vm, am, pm, xp=xp_mod))
        phi_inc = float(fn_phi(jax.tree.map(xp_mod.asarray, st_inc), vm, am, pm, xp=xp_mod))
        phi_none = float(fn_phi(jax.tree.map(xp_mod.asarray, st_none), vm, am, pm, xp=xp_mod))
        assert abs(phi_tot - phi_ref) < 1e-15
        assert abs(phi_inc - phi_ref) < 1e-15
        assert phi_none == 0.0

    # 7. LiveMotorSession Finding 3 (live growth IMEX explicit-rate stability bound + atomic rollback)
    # and Finding 13 (off-grid growth event step_index reconstruction on save_snapshot/load_snapshot).
    import os
    import tempfile
    from dataclasses import replace as dc_replace

    from cells.execution import grid as event_grid
    from cells.execution import schedule as exec_schedule
    from cells.execution.live_session import LiveMotorSession, _reconstruct_growth_history
    from cells.execution.state import initialise
    from cells.execution.windows import WindowPolicy
    from cells.kinds import transporter as tr_kind

    a0_rod = float(2.0 * math.pi * r_rod * 2.0e-6)
    c0_rod = 0.01 * a0_rod
    raw_f3 = _cg_grounded_phase2b_world(
        area_coupling="rod_constant_radius",
        v_cell=float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15),
        area_m2=a0_rod,
        cap_F=c0_rod,
        radius_m=r_rod,
        volume_rate=0.0,
        with_continuum=False,
        dt=1e-3,
        end_time=1e-3,
    )
    raw_f3["model"]["membranes"][0]["permeability_m_per_s"]["K"] = 1.2e-8
    raw_f3["model"][tr_kind.MODEL_KEY] = dict(
        populations=[],
        rotors=[
            dict(
                id="r0",
                host="m_0",
                count=1,
                drag=dict(value=1.0, per="rad_per_s"),
                external_source="agent_0",
            )
        ],
    )
    spec_f3 = parse_spec(raw_f3)
    host_policy = WindowPolicy(window_steps=16, row_checks="host")
    with LiveMotorSession(spec_f3, policy=host_policy) as sess_f3:
        with pytest.raises(ConfigError, match="IMEX step exceeds the explicit-rate stability bound"):
            sess_f3.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 2.0}})
        assert sess_f3.current_growth_rates.volume_rates_pL_per_s["cell_0"] == 0.0
        assert len(sess_f3.growth_rate_history) == 1
        assert sess_f3.time == 0.0 and sess_f3.step_index == 0
        # Combined set_controls rolls back rotor drag AND growth atomically on stability refusal.
        with pytest.raises(ConfigError, match="IMEX step exceeds the explicit-rate stability bound"):
            sess_f3.set_controls(
                drag={"r0": 2.5},
                growth_rates={"cell_0": {"volume_rate_pL_per_s": 2.0}},
            )
        assert sess_f3.current_controls.drag["r0"] == 1.0
        assert sess_f3.current_growth_rates.volume_rates_pL_per_s["cell_0"] == 0.0
        # Safe live growth rate passes both live session preflight and offline checked_grid.
        sess_f3.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 0.5}})
        sess_f3._segment_times(1e-3)
        event_grid.checked_grid(sess_f3.export_replay_spec(exact_grid=True))

    # Finding 13: off-grid growth rate change at t=0.3 ms (dt=1 ms) preserves step_index=1 on reload.
    raw_f13 = _cg_grounded_phase2b_world(
        area_coupling="rod_constant_radius",
        v_cell=float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15),
        area_m2=a0_rod,
        cap_F=c0_rod,
        radius_m=r_rod,
        volume_rate=0.0,
        with_continuum=False,
        dt=1e-3,
        end_time=2e-3,
    )
    raw_f13["model"][tr_kind.MODEL_KEY] = dict(
        populations=[],
        rotors=[
            dict(
                id="r0",
                host="m_0",
                count=1,
                drag=dict(value=1.0, per="rad_per_s"),
                external_source="agent_0",
            )
        ],
    )
    raw_f13["experiment"][tr_kind.ROTOR_SCHEDULE_KEY] = [
        dict(rotor_id="r0", lock=[dict(time=0.0, locked=0), dict(time=0.3e-3, locked=0)])
    ]
    spec_f13 = parse_spec(raw_f13)
    ckpt_off = dc_replace(
        initialise(spec_f13),
        time=0.3e-3,
        step_index=1,
        event_index=exec_schedule.event_index(spec_f13, 0.3e-3),
    )
    with tempfile.TemporaryDirectory() as td:
        snap_dir = os.path.join(td, "offgrid_growth_snap")
        with LiveMotorSession(
            spec_f13, policy=host_policy, live_drag=False, checkpoint=ckpt_off
        ) as sess_f13:
            assert sess_f13.step_index == 1 and sess_f13.time == 0.3e-3
            sess_f13.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 1e-4}})
            assert sess_f13.growth_rate_history[-1].step_index == 1
            sess_f13.save_snapshot(snap_dir)
        with LiveMotorSession.load_snapshot(snap_dir, policy=host_policy) as rel_f13:
            assert rel_f13.step_index == 1
            assert rel_f13.time == 0.3e-3
            assert len(rel_f13.growth_rate_history) == 2
            assert rel_f13.growth_rate_history[0].step_index == 0
            assert rel_f13.growth_rate_history[1].step_index == 1
            assert rel_f13.growth_rate_history[1].time == 0.3e-3
            assert rel_f13.growth_rate_history[1].volume_rates_pL_per_s["cell_0"] == 1e-4
    # Multi-off-grid history reconstruction assigns exact EventGrid indices (0, 1, 2, 3).
    raw_f13["experiment"][cg_op.CONTROLS_KEY] = [
        dict(
            cell_id="cell_0",
            schedule=[
                dict(time=0.0, volume_rate_pL_per_s=0.0),
                dict(time=0.3e-3, volume_rate_pL_per_s=1e-4),
                dict(time=0.7e-3, volume_rate_pL_per_s=2e-4),
                dict(time=1.0e-3, volume_rate_pL_per_s=3e-4),
            ],
        )
    ]
    spec_multi = parse_spec(raw_f13)
    g_decl = next(d for d in spec_multi.model.operators if d.law == cg_op.LAW_ID)
    g_sched = next(s.data for s in spec_multi.experiment.operators if s.law == cg_op.LAW_ID)
    h_multi = _reconstruct_growth_history(g_decl, g_sched, 1.0e-3, event_grid.EventGrid(spec_multi))
    assert [(h.step_index, h.time) for h in h_multi] == [
        (0, 0.0),
        (1, 0.3e-3),
        (2, 0.7e-3),
        (3, 1.0e-3),
    ]


def _cg_host_rollout(spec, *, observe=True):
    """Pure NumPy host rollout of a composite spec (mirrors split_step + check_values + observe
    with zero XLA compile overhead so Tier-1/2 unit & analytical reference checks run in <1 s)."""
    import numpy as np

    from cells.execution.errors import NumericalError

    model = get_model(spec.model)
    st0, p = model.initial_values(spec)
    n_steps = int(round(spec.experiment.end_time / spec.execution.dt))
    dt = float(spec.execution.dt)
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    ctrls = cs.control_values(spec, times[:-1])
    idle = tuple(op for op in model.operators if op.statically_idle(p))
    active = tuple(op for op in model.operators if op not in idle)
    splits = tuple(op for op in model.splits if op in active)
    rows = [st0]
    st = st0
    for k in range(n_steps):
        ctrl_k = type(ctrls)(*(np.asarray(v)[k] for v in ctrls))
        cur = st
        ok = True
        for op in model.events:
            if op in active:
                kw = model._inner_keyword(op)
                if model._passes_view(op):
                    kw["view"] = model._view_for(op, p, xp=np)
                cur, ok_e = op.event(cur, ctrl_k, p, xp=np, **kw)
                ok = ok and bool(ok_e)
        h = 0.5 * dt
        for op in splits:
            cur, ok_h = model._half_step(op, cur, h, ctrl_k, p, xp=np)
            ok = ok and bool(ok_h) and bool(op.control_valid(ctrl_k, p, xp=np))
        moved, ok_in = model.inner.imex_step(
            model.inner.inner_state(cur),
            dt,
            model.control_view(ctrl_k, cur, p, xp=np),
            model.view(p, cur, xp=np),
            xp=np,
        )
        ok = ok and bool(ok_in)
        cur = cur._replace(**moved._asdict())
        for op in reversed(splits):
            cur, ok_h2 = model._half_step(op, cur, h, ctrl_k, p, xp=np)
            ok = ok and bool(ok_h2)
        ok = ok and bool(model._end_domain(cur, p, active, xp=np))
        if not ok:
            raise NumericalError(f"Host composite step {k} refused")
        st = cur
        rows.append(st)
    history = model.STATE_TYPE(*(np.stack([np.asarray(getattr(r, f)) for r in rows], axis=0) for f in model.STATE_TYPE._fields))
    model.check_values(history, spec, steps=range(n_steps + 1), layout=p)
    obs = (
        model.observe_history(times, history, p, spec.experiment.observation_times, spec)
        if observe
        else None
    )
    return st, p, obs


@pytest.mark.parametrize("mode", ["dissipated_heat", "electromechanical_work"])
def test_cell_growth_reference1_expanding_capacitor_grounded_finite_port(mode):
    """Design §4.3 Reference 1: expanding capacitor C_0 -> 2 C_0 on a grounded finite Phase 2b
    continuum port (reservoir=False, gauge_reference='port_0'), verifying exact V_m(T)=V_0/2,
    Q_c + Q_o == 0, H_cap or -W_cap == (1/4) C_0 V_0^2, 0 C electrode charge, and <1e-12 pJ closure."""
    import numpy as np

    from cells.models import pump_composite_adapter as adapter

    c0 = 1e-13
    a0 = 1e-11
    v0 = -0.060
    T = 0.008
    raw = _cg_grounded_phase2b_world(
        v_cell=2e-3,
        area_m2=a0,
        cap_F=c0,
        v_m0=v0,
        area_coupling="explicit",
        volume_rate=0.0,
        area_rate=a0 / T,  # doubles area & capacitance over [0, T]
        capacitance_accounting=mode,
        with_continuum=True,
        dt=2e-3,
        end_time=T,
    )
    spec = parse_spec(raw)
    st, p, _ = _cg_host_rollout(spec, observe=False)
    model = get_model(spec.model)
    view = model.view(p, st, xp=np)
    phi = adapter.node_potentials(st, view, xp=np)
    vm = float(adapter.patch_voltages(phi, view, xp=np)[0])
    assert abs(vm - 0.5 * v0) <= 1e-14 * abs(v0)

    # Exact two-plate charge conservation Q_c + Q_o == 0 and zero electrode charge booked.
    qc = float(p.initial_cell_charge_C[0])
    qo = float(p.initial_outside_charge_C[0])
    assert abs(qc + qo) <= 1e-25
    assert float(np.max(np.abs(st.electrode_charge_transferred_C))) == 0.0
    assert float(np.max(np.abs(st.growth_image_charge_C))) == 0.0

    # Exact capacitance energy change dU = -1/4 C_0 V_0^2 (in pJ = 1e12 J).
    du_ref_pJ = -0.25 * 1e12 * c0 * (v0**2)
    if mode == "dissipated_heat":
        h_cap = float(st.growth_cap_dissipated_energy_pJ[0])
        assert abs(h_cap - (-du_ref_pJ)) <= 1e-13 * abs(du_ref_pJ)
        assert float(st.growth_cap_work_pJ[0]) == 0.0
    else:
        w_cap = float(st.growth_cap_work_pJ[0])
        assert abs(w_cap - du_ref_pJ) <= 1e-13 * abs(du_ref_pJ)
        assert float(st.growth_cap_dissipated_energy_pJ[0]) == 0.0

    bal = model.balances(st, p)
    assert abs(float(bal["energy"])) <= 1e-12
    assert float(np.max(np.abs(bal["growth_volume"]))) <= 1e-15
    assert float(np.max(np.abs(bal["membrane_area_entity"]))) <= 1e-24
    assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) <= 1e-26


def test_cell_growth_reference2_buffered_dilution_vs_quad_decimal_and_plants(monkeypatch):
    """Design §4.3 Reference 2 (v1 2-buffer rod + general multi-ligand cells.binding.rapid_binding@1
    sphere vs independent scipy.integrate.quad and 80-digit Decimal) + Planted Failures 3, 5, 6 + D148."""
    import decimal
    import math
    import numpy as np
    from scipy.integrate import quad
    from scipy.optimize import brentq

    from cells.execution.errors import NumericalError
    from cells.laws.electrochemistry import R as R_GAS
    from cells.operators import cell_growth as cg_op

    # --- Reference 2a: Monoprotic v1 (2 buffers K1, K2) + rod_constant_radius growing V_0 -> 2 V_0
    r_rod = 0.5e-6
    v0_rod = float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15)  # exact L_0 = 2.0 um spherocylinder
    T = 0.008
    raw_v1 = _cg_grounded_phase2b_world(
        v_cell=v0_rod,
        area_m2=2.0 * math.pi * r_rod * (2.0e-6),
        cap_F=0.01 * 2.0 * math.pi * r_rod * (2.0e-6),
        v_m0=-0.060,
        area_coupling="rod_constant_radius",
        radius_m=r_rod,
        volume_rate=v0_rod / T,
        buffered_v1=True,
        with_continuum=False,
        dt=4e-3,
        end_time=T,
    )
    spec_v1 = parse_spec(raw_v1)
    st_v1, p_v1, obs_end = _cg_host_rollout(spec_v1)
    model_v1 = get_model(spec_v1.model)

    # Independent scipy.optimize.brentq + scipy.integrate.quad envelope-theorem reference.
    temp_K = 310.15
    c0_mM = 1000.0
    k1, k2 = c0_mM * 10.0 ** (-6.8), c0_mM * 10.0 ** (-7.4)
    n_k = float(p_v1.amount_reference[0, 0])
    n_cl = float(p_v1.amount_reference[1, 0])
    n_h = float(p_v1.amount_reference[2, 0])
    n_b1 = float(p_v1.amount_reference[3, 0])
    n_b2 = float(p_v1.amount_reference[4, 0])

    def free_h(vol):
        ht, b1c, b2c = n_h / vol, n_b1 / vol, n_b2 / vol
        return brentq(
            lambda h: h + b1c * h / (h + k1) + b2c * h / (h + k2) - ht,
            1e-18,
            ht,
            xtol=1e-20,
            rtol=1e-14,
        )

    def integrand(vol):
        h = free_h(vol)
        return -1e-3 * R_GAS * temp_K * ((n_k + n_cl + n_b1 + n_b2) / vol + h)

    w_quad, _ = quad(integrand, v0_rod, 2.0 * v0_rod, epsabs=1e-18, epsrel=1e-13)

    # Independent 80-digit Decimal exact dual free-energy difference & pH root.
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal
        dR, dT = D(repr(R_GAS)), D(repr(temp_K))
        dRT = D("1e-3") * dR * dT
        d_k1 = D(1000) * (D(10) ** D("-6.8"))
        d_k2 = D(1000) * (D(10) ** D("-7.4"))
        d_nh, d_nb1, d_nb2 = D(repr(n_h)), D(repr(n_b1)), D(repr(n_b2))
        d_nu = D(repr(n_k)) + D(repr(n_cl))

        def dec_free_h(dv_str):
            dv = D(dv_str)
            ht, b1c, b2c = d_nh / dv, d_nb1 / dv, d_nb2 / dv
            h = D("1e-4")
            for _ in range(80):
                f = h + b1c * h / (h + d_k1) + b2c * h / (h + d_k2) - ht
                df = D(1) + b1c * d_k1 / ((h + d_k1) ** 2) + b2c * d_k2 / ((h + d_k2) ** 2)
                step = f / df
                h -= step
                if abs(step) <= D("1e-72") * abs(h):
                    break
            return h

        def dec_feq(dv_str):
            dv = D(dv_str)
            h = dec_free_h(dv_str)
            ln = decimal.Decimal.ln
            return dRT * (
                d_nu * (ln(D(1) / dv) - D(1))
                + d_nh * ln(h)
                - dv * h
                + d_nb1 * (ln(d_nb1 / dv) - D(1) - ln(D(1) + h / d_k1))
                + d_nb2 * (ln(d_nb2 / dv) - D(1) - ln(D(1) + h / d_k2))
            )

        w_dec = float(dec_feq(repr(2.0 * v0_rod)) - dec_feq(repr(v0_rod)))
        h_end_dec = dec_free_h(repr(2.0 * v0_rod))
        ph_end_dec = float(-(h_end_dec / D(1000)).log10())

    w_engine = float(st_v1.growth_volume_work_pJ[0])
    psi_bridge, _, ok_psi = cg_op.cell_volume_change_pJ(
        p_v1.amount_reference + st_v1.amount_increment,
        p_v1.volume,
        p_v1.volume + st_v1.growth_volume_increment_pL,
        p_v1,
        p_v1.active,
        xp=np,
    )
    assert bool(ok_psi[0])
    assert abs(w_engine - w_quad) <= 1e-12 * abs(w_quad)
    assert abs(w_engine - w_dec) <= 1e-12 * abs(w_dec)
    assert abs(float(psi_bridge[0]) - w_dec) <= 1e-12 * abs(w_dec)

    # Check final intracellular pH vs 80-digit Decimal root (< 1e-12 pH units).
    ph_engine = float(obs_end.pH[-1, 0])
    assert abs(ph_engine - ph_end_dec) < 1e-12

    # Check exact rod geometry coupling: dA = (2/R) dV_m3 and dL = dV_m3 / (pi R^2).
    dv_m3 = 1e-15 * v0_rod
    assert abs(float(st_v1.growth_inserted_area_m2[0]) - (2.0 / r_rod) * dv_m3) <= 1e-26
    assert abs(float(obs_end.growth_cell_length_m[-1, 0]) - (2.0e-6 + dv_m3 / (math.pi * r_rod**2))) <= 1e-19

    bal_v1 = model_v1.balances(st_v1, p_v1)
    assert abs(float(bal_v1["energy"])) < 1e-12

    # --- Planted Failure 3: zeroing Psi_cell volume-gauge bridge breaks composite energy ledger.
    def _zero_bridge(n_sc, v0_c, v1_c, p, active_c, *, xp):
        z = xp.zeros_like(v0_c)
        return z, z, xp.ones_like(active_c, dtype=bool)

    with monkeypatch.context() as mp:
        mp.setattr(cg_op, "cell_volume_change_pJ", _zero_bridge)
        bal_planted = model_v1.balances(st_v1, p_v1)
        assert abs(float(bal_planted["energy"])) > 0.5 * abs(w_dec)

    # --- Exact isotropic_sphere geometry coupling check (fast unbuffered sphere V_0 -> 2 V_0;
    # heavy general cells.binding.rapid_binding@1 ATP-H-Mg check runs in Tier-3 test_rotary_load_restart.py).
    v0_sph = 2e-3
    a0_sph = float((36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * (v0_sph ** (2.0 / 3.0)))
    raw_sph = _cg_grounded_phase2b_world(
        v_cell=v0_sph,
        area_m2=a0_sph,
        cap_F=0.01 * a0_sph,
        v_m0=-0.050,
        area_coupling="isotropic_sphere",
        volume_rate=v0_sph / T,
        with_continuum=False,
        dt=4e-3,
        end_time=T,
    )
    spec_sph = parse_spec(raw_sph)
    st_sph, p_sph, _ = _cg_host_rollout(spec_sph, observe=False)
    model_sph = get_model(spec_sph.model)
    bal_sph = model_sph.balances(st_sph, p_sph)
    assert abs(float(bal_sph["energy"])) < 1e-12
    da_sph_ref = float(
        (36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * ((2.0 * v0_sph) ** (2.0 / 3.0) - v0_sph ** (2.0 / 3.0))
    )
    assert abs(float(st_sph.growth_inserted_area_m2[0]) - da_sph_ref) <= 1e-14 * da_sph_ref

    # --- Planted Failure 5: truly floating capacitor component (offset_free == True) refused.
    raw_float = _cg_grounded_phase2b_world(with_continuum=False, with_gauge=False)
    with pytest.raises(ConfigError, match="floating|gauge|return path"):
        parse_spec(raw_float)

    # --- Planted Failure 6: dilute volume-fraction cap refusal (definition-time AND runtime).
    # (a) Definition-time: V_0 = 0.02 pL in V_vox = 0.125 pL -> phi_0 = 0.16 > 0.10 -> refused.
    raw_dense_init = _cg_grounded_phase2b_world(
        v_cell=0.02, spacing_m=5e-6, max_dilute=0.10, with_continuum=True
    )
    with pytest.raises(ConfigError, match="max_dilute_volume_fraction"):
        parse_spec(raw_dense_init)

    # (b) Runtime: V_0 = 0.01 pL (phi_0 = 0.08 < 0.10) growing to 0.02 pL (phi = 0.16 > 0.10)
    #     must fail closed cleanly with NumericalError.
    raw_dense_grow = _cg_grounded_phase2b_world(
        v_cell=0.01,
        spacing_m=5e-6,
        volume_rate=2.0,  # reaches 0.014 pL (phi = 0.112 > 0.10) within 2 ms
        max_dilute=0.10,
        with_continuum=True,
        dt=2e-3,
        end_time=0.002,
    )
    spec_dense_grow = parse_spec(raw_dense_grow)
    with pytest.raises(NumericalError):
        _cg_host_rollout(spec_dense_grow, observe=False)

    # --- D148 static absence check: non-growth composite carries zero growth_* fields.
    spec_nongrowth = parse_spec(cs.frozen_definition(wfx.with_water(wfx.heredity_cell("D"))))
    m_ng = get_model(spec_nongrowth.model)
    assert not any(f.startswith("growth_") for f in m_ng.STATE_TYPE._fields)
    assert not any(f.startswith("growth_") for f in m_ng.LAYOUT_TYPE._fields)
    assert not any(f.startswith("growth_") for f in m_ng.CONTROL_TYPE._fields)

    # --- Sub-ULP dilution-work telescoping & ledger closure (2^-54 pL/s over 32 s:
    #     2 x 16 s vs 32 x 1 s half-step grids, NumPy composite + compiled CPU JAX).
    import jax.numpy as jnp

    rate_sub = 2.0**-54
    raw_sub_coarse = _cg_grounded_phase2b_world(
        v_cell=1.0,
        area_m2=1e-11,
        cap_F=1e-13,
        v_m0=0.0,
        area_coupling="explicit",
        volume_rate=rate_sub,
        area_rate=0.0,
        with_continuum=False,
        capacitance_accounting="dissipated_heat",
        dt=32.0,
        end_time=32.0,
    )
    raw_sub_fine = _cg_grounded_phase2b_world(
        v_cell=1.0,
        area_m2=1e-11,
        cap_F=1e-13,
        v_m0=0.0,
        area_coupling="explicit",
        volume_rate=rate_sub,
        area_rate=0.0,
        with_continuum=False,
        capacitance_accounting="dissipated_heat",
        dt=2.0,
        end_time=32.0,
    )
    spec_sub_coarse = parse_spec(raw_sub_coarse)
    spec_sub_fine = parse_spec(raw_sub_fine)
    osm_sub = sum(raw_sub_coarse["model"]["cells"][0]["initial_amount_fmol"].values())
    temp_sub = raw_sub_coarse["model"]["temperature_K"]
    w_sub_ref = -1e-3 * R_GAS * temp_sub * osm_sub * math.log1p(2.0**-49)

    model_sub = get_model(spec_sub_coarse.model)
    st_np_c, p_np_c, _ = _cg_host_rollout(spec_sub_coarse, observe=False)
    st_np_f, p_np_f, _ = _cg_host_rollout(spec_sub_fine, observe=False)
    for st_np, p_np in ((st_np_c, p_np_c), (st_np_f, p_np_f)):
        assert float(st_np.growth_volume_increment_pL[0]) == 2.0**-49
        w_np = float(st_np.growth_volume_work_pJ[0])
        assert math.isclose(w_np, w_sub_ref, rel_tol=2e-12, abs_tol=0.0)
        assert abs(float(model_sub.balances(st_np, p_np)["energy"])) <= 1e-18
    assert float(st_np_c.growth_volume_work_pJ[0]) == float(st_np_f.growth_volume_work_pJ[0])

    # Compiled CPU JAX half-steps (one JIT compilation shared across 2 x 16 s and 32 x 1 s).
    st0_sub, p0_sub = model_sub.initial_values(spec_sub_coarse)
    op_sub = next(o for o in model_sub.splits if o.LAW_ID == cg_op.LAW_ID)
    ctrl_batch = cs.control_values(spec_sub_coarse, np.array([0.0]))
    ctrl0_sub = type(ctrl_batch)(*(np.asarray(v)[0] for v in ctrl_batch))
    st_j0, p_j0, ctrl_j0 = jax.tree.map(jnp.asarray, (st0_sub, p0_sub, ctrl0_sub))
    step_sub_j = jax.jit(lambda s, h: model_sub._half_step(op_sub, s, h, ctrl_j0, p_j0, xp=jnp))
    bal_sub_j = jax.jit(lambda s: model_sub.device_balances(s, p_j0)["energy"])
    jax_works = []
    for n_half, h_val in ((2, 16.0), (32, 1.0)):
        st_j = st_j0
        h_j = jnp.asarray(h_val, dtype=jnp.float64)
        for _ in range(n_half):
            st_j, ok_j = step_sub_j(st_j, h_j)
            assert bool(ok_j)
        assert float(st_j.growth_volume_increment_pL[0]) == 2.0**-49
        w_j = float(st_j.growth_volume_work_pJ[0])
        assert math.isclose(w_j, w_sub_ref, rel_tol=2e-12, abs_tol=0.0)
        assert abs(float(bal_sub_j(st_j))) <= 1e-18
        jax_works.append(w_j)
    assert jax_works[0] == jax_works[1] == float(st_np_f.growth_volume_work_pJ[0])

    # --- 1-ULP dilute voxel-cap parity across NumPy, runtime-p JAX, and constant-p JAX
    #     (both "total" and "increment" continuum storage; exact equality at 3/32 admitted,
    #     1-ULP overshoot nextafter(0.0032768, inf) / 0.032768 > 0.10 refused).
    h_cap = 2.0**-11
    dv_cap = 2.0**-21
    for mode_cap in ("total", "increment"):
        for spacing_cap, target_cap, lim_cap, exp_ok_cap in (
            (2.0**-18, 3e15 * 2.0**-59, 3 / 32, True),
            (3.2e-6, math.nextafter(0.0032768, math.inf), 0.1, False),
        ):
            v0_cap = target_cap - dv_cap
            raw_cap = _cg_grounded_phase2b_world(
                spacing_m=spacing_cap,
                v_cell=v0_cap,
                v_m0=0.0,
                volume_rate=dv_cap / h_cap,
                dt=2 * h_cap,
                end_time=8 * h_cap,
                max_dilute=lim_cap,
            )
            next(o["grid"] for o in raw_cap["model"]["operators"] if "grid" in o)[
                "storage_mode"
            ] = mode_cap
            spec_cap = parse_spec(raw_cap)
            model_cap = get_model(spec_cap.model)
            st_cap, p_cap = model_cap.initial_values(spec_cap)
            op_cap = next(o for o in model_cap.splits if o.LAW_ID == cg_op.LAW_ID)
            cb_cap = cs.control_values(spec_cap, np.array([0.0]))
            u_cap = type(cb_cap)(*(np.asarray(v)[0] for v in cb_cap))
            res_np_c, ok_np_c = model_cap._half_step(op_cap, st_cap, h_cap, u_cap, p_cap, xp=np)
            assert bool(ok_np_c) is exp_ok_cap
            assert bool(cg_op.own_valid(res_np_c, p_cap, xp=np))
            st_jc, p_jc, u_jc = jax.tree.map(jnp.asarray, (st_cap, p_cap, u_cap))
            step_rt = jax.jit(
                lambda s, p, u, h, _m=model_cap, _o=op_cap: _m._half_step(_o, s, h, u, p, xp=jnp)
            )
            step_ct = jax.jit(
                lambda s, _m=model_cap, _o=op_cap, _u=u_jc, _p=p_jc: _m._half_step(
                    _o, s, jnp.asarray(h_cap), _u, _p, xp=jnp
                )
            )
            for res_jc, ok_jc in (step_rt(st_jc, p_jc, u_jc, jnp.asarray(h_cap)), step_ct(st_jc)):
                assert bool(ok_jc) is exp_ok_cap, (mode_cap, lim_cap)
                assert bool(cg_op.own_valid(jax.tree.map(np.asarray, res_jc), p_cap, xp=np))


# ------------------------------------------------------------------ FR-65/FR-73 Phase B1: moving_slot_division@1


def _msd_phase2b_world(
    *,
    n_slots: int = 2,
    n_init: int = 1,
    v_cell: float = 4e-3,
    area_m2: float = 2e-11,
    cap_F: float = 2e-13,
    v_m0: float = -0.060,
    spacing_m: float = 1e-5,
    grid_shape: tuple[int, int, int] = (2, 2, 2),
    buffered_v1: bool = True,
    with_channels: bool = False,
    with_rotor: bool = False,
    rotor_count: int = 2,
    rotor_split_mode: str = "continuous",
    allow_nonmotile_daughter: bool = False,
    mismatch_carriers: list | None = None,
    events: list | None = None,
    volume_rate: float = 0.0,
    port_positions: list | None = None,
    port_trajectories: dict | None = None,
    with_continuum: bool = True,
    with_electrolyte: bool = True,
    with_gauge: bool = True,
    k_exch: int = 2,
    dt: float = 1e-3,
    end_time: float = 0.008,
    neutral_conc_mM: float = 2.0,
):
    """Build an Option-2 multi-slot world (N_init live founders + N_slots - N_init dormant slots)
    for FR-65/FR-73 Phase B1 moving_slot_division@1 unit & analytical reference checks."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op
    from cells.operators import moving_slot_division as msd_op

    c0_mM = 1000.0
    ln10 = math.log(10.0)
    v_vox = float(1e15 * (spacing_m**3))
    q0 = cap_F * v_m0

    if buffered_v1:
        k1 = c0_mM * 10.0 ** (-6.8)
        k2 = c0_mM * 10.0 ** (-7.4)
        species = [
            dict(id="K", valence=1, standard_mu_RT=0.0),
            dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="B1", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-6.8 * ln10),
            dict(id="B2", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.4 * ln10),
        ]
        valences = {"K": 1, "Cl": -1, "H": 1, "B1": -1, "B2": -1}
        h_c = c0_mM * 10.0 ** (-7.1)
        b1_c, b2_c = 25.0, 15.0
        h_tot_c = h_c + b1_c * h_c / (h_c + k1) + b2_c * h_c / (h_c + k2)
        h_o = c0_mM * 10.0 ** (-6.5)
        b1_o, b2_o = 2.0, 1.0
        h_tot_o = h_o + b1_o * h_o / (h_o + k1) + b2_o * h_o / (h_o + k2)
        cell_conc = {"K": 140.0, "Cl": 100.0, "H": h_tot_c, "B1": b1_c, "B2": b2_c}
        port_conc = {"K": 140.0, "Cl": 140.0, "H": h_tot_o, "B1": b1_o, "B2": b2_o}
    else:
        species = [
            dict(id="K", valence=1, standard_mu_RT=0.0),
            dict(id="Cl", valence=-1, standard_mu_RT=0.0),
            dict(id="S", valence=0, standard_mu_RT=0.0),
        ]
        valences = {"K": 1, "Cl": -1, "S": 0}
        cell_conc = {"K": 140.0, "Cl": 140.0, "S": neutral_conc_mM}
        port_conc = {"K": 140.0, "Cl": 140.0, "S": neutral_conc_mM}

    dormant_cells = [f"cell_{i}" for i in range(n_init, n_slots)]
    cells_list = []
    ext_list = []
    mem_list = []
    ch_list = []
    ch_pops = []
    ch_ctrls = []
    mem_ctrls = []
    growth_cells = []
    growth_ctrls = []
    cm = cap_F / area_m2

    for i in range(n_slots):
        is_dormant = i >= n_init
        qi = 0.0 if is_dormant else q0
        v_i = 0.5 * v_cell if is_dormant else v_cell
        a_i = 0.5 * area_m2 if is_dormant else area_m2
        c_i = 0.5 * cap_F if is_dormant else cap_F
        c_amts = {s: cell_conc[s] * v_i for s in valences}
        o_amts = {s: port_conc[s] * v_vox for s in valences}
        fix_c = (qi / CHARGE_PER_FMOL) - sum(valences[s] * c_amts[s] for s in valences)
        fix_o = (-qi / CHARGE_PER_FMOL) - sum(valences[s] * o_amts[s] for s in valences)
        cid, oid, mid = f"cell_{i}", f"port_{i}", f"m_{i}"
        cells_list.append(
            dict(
                id=cid,
                volume_pL=v_i,
                initial_amount_fmol=c_amts,
                fixed_charge_equivalent_fmol=fix_c,
                initial_charge_C=qi,
            )
        )
        ext_list.append(
            dict(
                id=oid,
                volume_pL=v_vox,
                initial_amount_fmol=o_amts,
                fixed_charge_equivalent_fmol=fix_o,
                initial_charge_C=-qi,
                reservoir=False,
                boundary_potential_V=0.0,
            )
        )
        mem_list.append(
            dict(
                id=mid,
                inside=cid,
                outside=oid,
                area_m2=a_i,
                capacitance_F=c_i,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        )
        mem_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))
        growth_cells.append(
            dict(
                cell_id=cid,
                area_coupling="explicit",
                patches=[dict(membrane_id=mid, specific_capacitance_F_per_m2=cm)],
            )
        )
        growth_ctrls.append(
            dict(
                cell_id=cid,
                schedule=[dict(time=0.0, volume_rate_pL_per_s=volume_rate, area_rate_m2_per_s=0.0)],
            )
        )
        if with_channels:
            chid = f"ch_k_{i}"
            ch_list.append(
                dict(
                    id=chid,
                    membrane_id=mid,
                    kinetic_law="cells.channel.kv1p5_mh@1",
                    permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
                    max_permeability_m_per_s=1e-11,
                    abundance=1.0,
                    initial_gate=[0.25, 0.8] if not is_dormant else [0.0, 0.0],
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

    div_decl = dict(
        law=msd_op.LAW_ID,
        dormant_cells=dormant_cells,
        rotor_split_mode=rotor_split_mode,
        allow_nonmotile_daughter=allow_nonmotile_daughter,
    )
    if mismatch_carriers is not None:
        div_decl["mismatch_carriers"] = mismatch_carriers

    ops = [
        dict(law=ms_op.LAW_ID, populations=ch_pops),
        dict(
            law=cg_op.LAW_ID,
            cells=growth_cells,
            capacitance_accounting="dissipated_heat",
            max_dilute_volume_fraction=0.25,
        ),
        div_decl,
    ]
    exp_extra = {
        cg_op.CONTROLS_KEY: growth_ctrls,
        msd_op.EVENTS_KEY: [] if events is None else events,
    }

    if with_continuum:
        if port_positions is None:
            port_positions = [
                [min((0.5 + i) * spacing_m, (grid_shape[0] - 0.5) * spacing_m), 0.5 * spacing_m, 0.5 * spacing_m]
                for i in range(n_slots)
            ]
        if with_electrolyte:
            grid_species = (
                [
                    dict(
                        id="H",
                        diffusivity_m2_per_s=1.6e-9,
                        initial=dict(form="uniform", concentration_mM=port_conc["H"]),
                        catalogue=None,
                        evidence=None,
                    ),
                    dict(
                        id="B1",
                        diffusivity_m2_per_s=1e-10,
                        initial=dict(form="uniform", concentration_mM=port_conc["B1"]),
                        catalogue=None,
                        evidence=None,
                    ),
                    dict(
                        id="B2",
                        diffusivity_m2_per_s=1e-10,
                        initial=dict(form="uniform", concentration_mM=port_conc["B2"]),
                        catalogue=None,
                        evidence=None,
                    ),
                ]
                if buffered_v1
                else [
                    dict(
                        id="K",
                        diffusivity_m2_per_s=1e-10,
                        initial=dict(form="uniform", concentration_mM=port_conc["K"]),
                        catalogue=None,
                        evidence=None,
                    )
                ]
            )
            if with_channels and buffered_v1:
                grid_species.append(
                    dict(
                        id="K",
                        diffusivity_m2_per_s=1e-10,
                        initial=dict(form="uniform", concentration_mM=port_conc["K"]),
                        catalogue=None,
                        evidence=None,
                    )
                )
            electrolyte = dict(
                counter_ion="Cl",
                background_ionic_strength_mM=140.0,
                max_liquid_junction_V=1e-3,
            )
        else:
            grid_species = [
                dict(
                    id="S",
                    diffusivity_m2_per_s=0.0,
                    initial=dict(form="uniform", concentration_mM=port_conc["S"]),
                    catalogue=None,
                    evidence=None,
                )
            ]
            electrolyte = None
        ports_list = [
            dict(
                id=f"p_{i}",
                outside_node=f"port_{i}",
                footprint=dict(law="nearest"),
                exchange_interval_steps=k_exch,
                initial_position_m=port_positions[i],
            )
            for i in range(n_slots)
        ]
        grid_op = dict(
            law=cfe.LAW_ID,
            overlap_mode="volume_partitioned",
            grid=dict(
                shape=list(grid_shape),
                low_m=[0.0, 0.0, 0.0],
                spacing_m=[spacing_m, spacing_m, spacing_m],
                boundaries={
                    "x_low": {"kind": "neumann"},
                    "x_high": {"kind": "neumann"},
                    "y_low": {"kind": "neumann"},
                    "y_high": {"kind": "neumann"},
                    "z_low": {"kind": "neumann"},
                    "z_high": {"kind": "neumann"},
                },
            ),
            species=grid_species,
            ports=ports_list,
        )
        if electrolyte is not None:
            grid_op["electrolyte"] = electrolyte
        ops.append(grid_op)
        exp_extra[cfe.TRAJECTORIES_KEY] = (
            port_trajectories
            if port_trajectories is not None
            else {f"p_{i}": [dict(time=0.0, position_m=port_positions[i])] for i in range(n_slots)}
        )

    model = dict(
        id=cs.MODEL_ID,
        inner_model="cells.model.resolved_pump_tissue@3",
        operators=ops,
        temperature_K=310.15,
        standard_concentration_mM=c0_mM,
        species=species,
        cells=cells_list,
        extracellular=ext_list,
        closure=(
            dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_references=[f"port_{i}" for i in range(n_slots)],
            )
            if (with_gauge and n_slots > 1)
            else dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_reference=("port_0" if with_gauge else None),
            )
        ),
        membranes=mem_list,
        channels=ch_list,
        junctions=[],
        faces=[],
    )
    if buffered_v1:
        buf_map = {f"cell_{i}": ["B1", "B2"] for i in range(n_slots)}
        if with_continuum and with_electrolyte:
            for i in range(n_slots):
                buf_map[f"port_{i}"] = ["B1", "B2"]
        model[proton_buffer.MODEL_KEY] = [
            dict(
                read_id=proton_buffer.KIND_ID,
                proton_row="H",
                buffers=buf_map,
                k_on_per_mM_s={"B1": 1e9, "B2": 1e9},
            )
        ]

    t_ctrls = []
    if with_rotor:
        pops, rots = [], []
        for i in range(n_slots):
            pops.append(
                dict(
                    id=f"rot_pop_{i}",
                    host=f"m_{i}",
                    law=ion_rotary_serial.DECLARED_ID,
                    orientation={"N": "a"},
                    capacity_fmol_s=2e-5,
                    roles={"ion": "H"},
                    parameters=dict(
                        steps_per_turn=60,
                        intermediate_energy_kT=3.0,
                        inhibition_k_mM=1e-3,
                    ),
                    held_rows=[],
                    one_way=True,
                )
            )
            rots.append(
                dict(
                    id=f"r_{i}",
                    host=f"m_{i}",
                    count=rotor_count,
                    drag=dict(value=0.85, per="rad_per_s"),
                    turned_by=f"rot_pop_{i}",
                )
            )
            t_ctrls.append(dict(transporter_id=f"rot_pop_{i}", schedule=[dict(time=0.0, availability=1.0)]))
        model[transporter.MODEL_KEY] = dict(populations=pops, rotors=rots)
        model["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}

    exp = dict(
        end_time=end_time,
        observation_times=[0.0, end_time],
        membrane_controls=mem_ctrls,
        channel_controls=ch_ctrls,
        pump_controls=[],
        calcium_pump_controls=[],
        junction_controls=[],
        **exp_extra,
    )
    if t_ctrls:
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
            dt=dt,
            max_steps=max(16, int(round(end_time / dt)) + 4),
            capacity=n_slots,
            extracellular_capacity=n_slots,
            membrane_capacity=n_slots,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=len(ch_list),
            max_trace_bytes=1 << 26,
            jit=False,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-12),
        ),
    )


def test_moving_slot_division_definition_refusals():
    """FR-65/FR-73 Phase B1 fail-closed refusals, round-trip serialization, integer/nonmotile
    rotor split guard, and D148 static-absence check."""
    import numpy as np

    from cells.execution.errors import NumericalError
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import moving_slot_division as msd_op

    # 1. Exact round-trip serialization (symmetric, asymmetric, integer rotor split).
    raw_ok = _msd_phase2b_world(
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.4,
                area_fraction=0.6,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="integer",
        allow_nonmotile_daughter=True,
    )
    spec_ok = parse_spec(raw_ok)
    assert parse_spec(spec_ok.to_dict()).to_dict() == spec_ok.to_dict()

    # 2. Buffered mismatch carrier refused at definition time.
    with pytest.raises(ConfigError, match="stage_read buffer|mismatch carrier"):
        parse_spec(
            _msd_phase2b_world(
                mismatch_carriers=[{"species": "H", "weight": 1.0}],
                events=[dict(time=0.004, mother="cell_0", daughter="cell_1", volume_fraction=0.4, area_fraction=0.6)],
            )
        )

    # 3. Asymmetric split without mismatch_carriers refused at parse time.
    with pytest.raises(ConfigError, match="mismatch_carriers"):
        parse_spec(
            _msd_phase2b_world(
                mismatch_carriers=[],
                events=[dict(time=0.004, mother="cell_0", daughter="cell_1", volume_fraction=0.4, area_fraction=0.6)],
            )
        )

    # 4. Non-exchange-boundary division time (k_exch=2, t=0.003 -> step 3) refused.
    with pytest.raises(ConfigError, match="exchange boundary"):
        parse_spec(
            _msd_phase2b_world(
                k_exch=2,
                dt=1e-3,
                events=[dict(time=0.003, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
            )
        )

    # 5. Non-neutral dormant cell anchor refused (keep component cell_1 + port_1 neutral so
    #    @3's component neutrality passes and moving_slot_division's own dormant check triggers).
    raw_bad_q = _msd_phase2b_world(events=[])
    raw_bad_q["model"]["cells"][1]["initial_charge_C"] = 1e-18
    raw_bad_q["model"]["cells"][1]["fixed_charge_equivalent_fmol"] += 1e-18 / CHARGE_PER_FMOL
    raw_bad_q["model"]["extracellular"][1]["initial_charge_C"] = -1e-18
    raw_bad_q["model"]["extracellular"][1]["fixed_charge_equivalent_fmol"] -= 1e-18 / CHARGE_PER_FMOL
    with pytest.raises(ConfigError, match="electroneutral"):
        parse_spec(raw_bad_q)

    # 6. Floating capacitor component refused.
    with pytest.raises(ConfigError, match="floating|gauge|return path"):
        parse_spec(_msd_phase2b_world(with_continuum=False, with_gauge=False, events=[]))

    # 7. RK4 solver refused.
    raw_rk4 = _msd_phase2b_world(with_continuum=False, events=[])
    raw_rk4["execution"]["solver"] = "rk4"
    with pytest.raises(ConfigError, match="rk4|RK4|IMEX"):
        parse_spec(raw_rk4)

    # 8. Ordering: moving_slot_division@1 after continuum_field_exchange@1 refused.
    raw_order = _msd_phase2b_world(events=[])
    raw_order["model"]["operators"][2], raw_order["model"]["operators"][3] = (
        raw_order["model"]["operators"][3],
        raw_order["model"]["operators"][2],
    )
    with pytest.raises(ConfigError, match="before|precede|reads the view"):
        parse_spec(raw_order)

    # 9. Non-positive daughter amount at runtime (extreme mismatch carrier depletion) fails closed.
    raw_dep = _msd_phase2b_world(
        v_cell=1e-4,
        area_m2=1e-9,
        cap_F=1e-11,
        v_m0=-0.200,
        buffered_v1=False,
        mismatch_carriers=[{"species": "K", "weight": 1.0}],
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.99, area_fraction=0.01)],
        end_time=0.004,
    )
    # Force low intracellular K so mismatch carrier shift exceeds daughter K inventory.
    raw_dep["model"]["cells"][0]["initial_amount_fmol"]["K"] = 1e-10
    raw_dep["model"]["cells"][0]["fixed_charge_equivalent_fmol"] = (
        raw_dep["model"]["cells"][0]["initial_charge_C"] / CHARGE_PER_FMOL
        - (raw_dep["model"]["cells"][0]["initial_amount_fmol"]["K"] - raw_dep["model"]["cells"][0]["initial_amount_fmol"]["Cl"])
    )
    spec_dep = parse_spec(raw_dep)
    with pytest.raises(NumericalError):
        _cg_host_rollout(spec_dep, observe=False)

    # 10. Integer rotor split of N_r = 1: refused when allow_nonmotile_daughter=False,
    #     admitted & locks nonmotile daughter when allow_nonmotile_daughter=True.
    raw_int_refuse = _msd_phase2b_world(
        with_rotor=True,
        rotor_count=1,
        rotor_split_mode="integer",
        allow_nonmotile_daughter=False,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        end_time=0.004,
    )
    with pytest.raises(NumericalError):
        _cg_host_rollout(parse_spec(raw_int_refuse), observe=False)

    raw_int_allow = _msd_phase2b_world(
        with_rotor=True,
        rotor_count=1,
        rotor_split_mode="integer",
        allow_nonmotile_daughter=True,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5, rotor_fraction=1.0)],
        end_time=0.004,
    )
    spec_nm = parse_spec(raw_int_allow)
    st_nm, p_nm, _ = _cg_host_rollout(spec_nm, observe=False)
    m_nm = get_model(spec_nm.model)
    v_nm = m_nm.view(p_nm, st_nm, xp=np)
    assert float(v_nm.rotor_count[0]) == 1.0 and float(v_nm.rotor_count[1]) == 0.0
    assert bool(v_nm.rotor_present[0]) is True and bool(v_nm.rotor_present[1]) is False
    assert float(st_nm.rotor_angle_rad[1]) == 0.0

    # 11. Clean UNSUPPORTED_COMP refusals for unsupported Phase 2c options (never structure_errors).
    from cells.operators import continuum_field_exchange as cfe_op

    for storage_mode, tweak, with_elec, with_rot in (
        ("total", lambda g: g.update({"face_flux_readout": "axis_totals"}), True, False),
        ("increment", lambda g: g.update({"face_flux_readout": "axis_totals"}), True, False),
        ("increment", lambda g: g.update({"face_flux_readout": "axis_totals"}), True, True),
        (
            "total",
            lambda g: g["boundaries"].update(
                {
                    "x_high": {
                        "kind": "finite_reservoir",
                        "volume_pL": 10.0,
                        "initial_concentration_mM": {"S": 2.0},
                    }
                }
            ),
            False,
            False,
        ),
        (
            "increment",
            lambda g: g["boundaries"].update(
                {
                    "x_high": {
                        "kind": "finite_reservoir",
                        "volume_pL": 10.0,
                        "initial_concentration_mM": {"S": 2.0},
                    }
                }
            ),
            False,
            False,
        ),
    ):
        raw_p2c_bad = _msd_phase2b_world(
            buffered_v1=with_elec,
            with_electrolyte=with_elec,
            with_rotor=with_rot,
            events=[],
        )
        cfe_decl = next(o for o in raw_p2c_bad["model"]["operators"] if o["law"] == cfe_op.LAW_ID)
        if storage_mode != "total":
            cfe_decl["grid"]["storage_mode"] = storage_mode
        tweak(cfe_decl["grid"])
        with pytest.raises(ConfigError, match="face_flux_readout='none'") as exc_info:
            parse_spec(raw_p2c_bad)
        assert "reads outside_active" not in str(exc_info.value)

    # 12. D148 static absence: non-dividing worlds carry zero division_* fields and untouched operators.
    spec_ng = parse_spec(_cg_grounded_phase2b_world(with_continuum=True))
    m_ng = get_model(spec_ng.model)
    assert not any(f.startswith("division_") for f in m_ng.STATE_TYPE._fields)
    assert not any(f.startswith("division_") for f in m_ng.LAYOUT_TYPE._fields)
    assert any(op is cfe_op.OVERLAP_OPERATOR for op in m_ng.operators)
    assert not any(op.LAW_ID == msd_op.LAW_ID for op in m_ng.operators)


def test_moving_slot_division_reference4a_4b_and_zero_transfer_conservation():
    """Design §4.3 Reference 4a (symmetric f=a=0.5), Reference 4b (asymmetric f=0.4, a=0.6 vs
    closed-form unmixing work), and zero-transfer two-2-fmol-voxels exterior conservation control."""
    import math
    import numpy as np

    from cells.laws.electrochemistry import CHARGE_PER_FMOL, R as R_GAS
    from cells.models import pump_composite_adapter as adapter
    from cells.numerics import continuum_grid as cg
    from cells.operators import moving_slot_division as msd_op

    # --- Reference 4a: Symmetric split (f = a = 0.5) on buffered charged cell + channels + Phase 2b grid.
    raw_4a = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        with_channels=True,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5, area_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    spec_4a = parse_spec(raw_4a)
    model_4a = get_model(spec_4a.model)
    st0_4a, p_4a = model_4a.initial_values(spec_4a)
    # Apply exact division event directly on t=0 state to measure exact pre->post split invariance!
    st_pre_4a = st0_4a
    v_pre_4a = model_4a.view(p_4a, st_pre_4a, xp=np)
    phi_pre_4a = adapter.node_potentials(st_pre_4a, v_pre_4a, xp=np)
    vm_pre_4a = float(adapter.patch_voltages(phi_pre_4a, v_pre_4a, xp=np)[0])
    payload_4a = msd_op.DivisionEventPayload(
        mother_idx=0, daughter_idx=1, volume_fraction=0.5, area_fraction=0.5, rotor_fraction=0.5, do_divide=True
    )
    st_post_4a, ok_4a = msd_op.apply_division_event(st_pre_4a, p_4a, payload_4a, xp=np)
    assert bool(ok_4a)
    # Exact bitwise 0.0 intracellular unmixing work and zero division heat (H_div = 0.0).
    assert msd_op.OPERATOR.HEAT_FIELDS == ()
    # Check exact V_m1 == V_m2 == V_m_mother (< 1e-13 V) and Q_c + Q_o == 0 (< 1e-25 C).
    v_post_4a = model_4a.view(p_4a, st_post_4a, xp=np)
    phi_post_4a = adapter.node_potentials(st_post_4a, v_post_4a, xp=np)
    vm_post_4a = np.asarray(adapter.patch_voltages(phi_post_4a, v_post_4a, xp=np), dtype=np.float64)
    assert abs(float(vm_post_4a[0]) - vm_pre_4a) < 1e-13
    assert abs(float(vm_post_4a[1]) - vm_pre_4a) < 1e-13
    z_col = np.asarray(p_4a.valence, dtype=np.float64)
    qc_4a = np.asarray(v_post_4a.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_post_4a.amount_increment), axis=0
    )
    qo_4a = np.asarray(v_post_4a.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_post_4a.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_4a + qo_4a))) < 1e-25
    # Exact intracellular material conservation n'_m + n'_d == n_m and channel gate inheritance.
    n_pre_m = np.asarray(p_4a.amount_reference[:, 0] + st_pre_4a.amount_increment[:, 0])
    n_post_m = np.asarray(p_4a.amount_reference[:, 0] + st_post_4a.amount_increment[:, 0])
    n_post_d = np.asarray(p_4a.amount_reference[:, 1] + st_post_4a.amount_increment[:, 1])
    np.testing.assert_allclose(n_post_m + n_post_d, n_pre_m, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(
        np.asarray(st_post_4a.channel_gate[:, 1]), np.asarray(st_post_4a.channel_gate[:, 0])
    )
    # Exact pH invariance across buffer speciation (< 1e-14 pH units).
    h_obs_pre = model_4a.observe_history(
        np.array([0.0]),
        model_4a.STATE_TYPE(*(np.asarray(v)[None] for v in st_pre_4a)),
        p_4a,
        np.array([0.0]),
        spec_4a,
    )
    h_obs_post = model_4a.observe_history(
        np.array([0.0]),
        model_4a.STATE_TYPE(*(np.asarray(v)[None] for v in st_post_4a)),
        p_4a,
        np.array([0.0]),
        spec_4a,
    )
    assert abs(float(h_obs_post.pH[0, 0]) - float(h_obs_pre.pH[0, 0])) < 1e-14
    assert abs(float(h_obs_post.pH[0, 1]) - float(h_obs_pre.pH[0, 0])) < 1e-14
    # Full rollout across exchange boundary division passes every ledger (< 1e-12 pJ).
    st_end_4a, p_end_4a, _ = _cg_host_rollout(spec_4a, observe=False)
    bal_4a = model_4a.balances(st_end_4a, p_end_4a)
    assert abs(float(bal_4a["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_4a["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_4a["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_4a["division_geometry_split"]))) < 1e-14

    # --- Reference 4b: Asymmetric split (f = 0.4, a = 0.6) vs independent closed-form unmixing work.
    raw_4b = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.4, area_fraction=0.6)],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    spec_4b = parse_spec(raw_4b)
    model_4b = get_model(spec_4b.model)
    st0_4b, p_4b = model_4b.initial_values(spec_4b)
    payload_4b = msd_op.DivisionEventPayload(
        mother_idx=0, daughter_idx=1, volume_fraction=0.4, area_fraction=0.6, rotor_fraction=0.6, do_divide=True
    )
    st_post_4b, ok_4b = msd_op.apply_division_event(st0_4b, p_4b, payload_4b, xp=np)
    assert bool(ok_4b)

    # Independent closed-form calculation of Delta F_cell,unmix + Delta F_ext,ci:
    temp_K = float(p_4b.temperature)
    rt = 1e-3 * R_GAS * temp_K
    q_m = float(p_4b.initial_cell_charge_C[0])
    f_val, a_val = 0.4, 0.6
    dq_mis = (a_val - f_val) * q_m
    df_cell_ref = 0.0
    for s_idx, z_s, w_s in ((0, 1.0, 0.5), (1, -1.0, 0.5)):
        n_s = float(p_4b.amount_reference[s_idx, 0])
        dn_s = w_s * dq_mis / (z_s * CHARGE_PER_FMOL)
        nm_new = f_val * n_s + dn_s
        nd_new = (1.0 - f_val) * n_s - dn_s
        df_cell_ref += rt * (
            nm_new * math.log1p(dn_s / (f_val * n_s))
            + nd_new * math.log1p(-dn_s / ((1.0 - f_val) * n_s))
        )
    assert df_cell_ref > 0.0
    ci_row = int(p_4b.division_counter_ion_row)
    ci_z = float(p_4b.division_counter_ion_valence)
    delta_ci = -(1.0 - a_val) * q_m / (ci_z * CHARGE_PER_FMOL)
    v_o = float(p_4b.extracellular_volume[0])
    n_ci_m = float(p_4b.extracellular_amount_reference[ci_row, 0])
    n_ci_d = float(p_4b.extracellular_amount_reference[ci_row, 1])
    df_ext_ref = float(
        cg.ideal_dF_endpoints_pJ(n_ci_m, n_ci_m - delta_ci, v_o, temp_K, xp=np)
        + cg.ideal_dF_endpoints_pJ(n_ci_d, n_ci_d + delta_ci, v_o, temp_K, xp=np)
    )
    w_ref_4b = df_cell_ref + df_ext_ref
    w_eng_4b = float(st_post_4b.division_split_work_pJ[0])
    assert abs(w_eng_4b - w_ref_4b) < 1e-13

    # Verify V_m1 == V_m2 == V_m_mother and Q_c + Q_o == 0 for asymmetric split too!
    v_post_4b = model_4b.view(p_4b, st_post_4b, xp=np)
    phi_post_4b = adapter.node_potentials(st_post_4b, v_post_4b, xp=np)
    vm_post_4b = np.asarray(adapter.patch_voltages(phi_post_4b, v_post_4b, xp=np), dtype=np.float64)
    assert abs(float(vm_post_4b[0]) - (-0.060)) < 1e-13
    assert abs(float(vm_post_4b[1]) - (-0.060)) < 1e-13
    st_end_4b, p_end_4b, _ = _cg_host_rollout(spec_4b, observe=False)
    bal_4b = model_4b.balances(st_end_4b, p_end_4b)
    assert abs(float(bal_4b["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_4b["charge"]))) < 1e-25

    # --- Zero-transfer two-2-fmol-voxels boundary conservation control (physical exterior == 4.0 fmol).
    # V_vox = (10 um)^3 = 1.0 pL, 2 voxels -> 2.0 mM => 2.0 fmol per voxel => 4.0 fmol total grid!
    dx_zt = 1e-5
    raw_zt = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        v_m0=0.0,
        spacing_m=dx_zt,
        grid_shape=(2, 1, 1),
        buffered_v1=False,
        with_continuum=True,
        with_electrolyte=False,
        neutral_conc_mM=2.0,
        port_positions=[[0.5 * dx_zt, 0.5 * dx_zt, 0.5 * dx_zt], [1.5 * dx_zt, 0.5 * dx_zt, 0.5 * dx_zt]],
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    spec_zt = parse_spec(raw_zt)
    st_zt, p_zt, _ = _cg_host_rollout(spec_zt, observe=False)
    # Physical exterior inventory at boundary = sum(3D grid) == 4.0 fmol (exact 0-ULP match to
    # initial grid total, never double-counting staged copies!).
    grid_total_s = float(np.sum(st_zt.field_amount_fmol[0]))
    grid_init_s = float(np.sum(p_zt.field_initial_amount_fmol[0]))
    assert grid_total_s == grid_init_s
    assert abs(grid_total_s - 4.0) <= 1e-14
    assert float(np.sum(st_zt.field_interval_uptake_fmol)) == 0.0
    # Active cells + physical exterior == initial active cell + 4.0 fmol exact.
    s_row = list(spec_zt.model.species_ids).index("S")
    act_cells_s = float(np.sum(p_zt.amount_reference[s_row] + st_zt.amount_increment[s_row]))
    assert abs(act_cells_s - float(p_zt.amount_reference[s_row, 0])) < 1e-15

    # --- Blocker 1 regression: q_fix_m == 0.0 with electroneutral dormant slot q_fix_d0 != 0.0.
    raw_qf = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=0.0,
        buffered_v1=False,
        with_electrolyte=True,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    c1_qf = raw_qf["model"]["cells"][1]
    c1_qf["initial_amount_fmol"]["Cl"] = 100.0 * c1_qf["volume_pL"]
    c1_qf["fixed_charge_equivalent_fmol"] = -40.0 * c1_qf["volume_pL"]
    c1_qf["initial_charge_C"] = 0.0
    spec_qf = parse_spec(raw_qf)
    m_qf = get_model(spec_qf.model)
    st0_qf, p_qf = m_qf.initial_values(spec_qf)
    st1_qf, ok_qf = msd_op.apply_division_event(
        st0_qf,
        p_qf,
        msd_op.DivisionEventPayload(0, 1, 0.5, 0.5, 0.5, True),
        xp=np,
    )
    assert bool(ok_qf)
    v1_qf = m_qf.view(p_qf, st1_qf, xp=np)
    qc_qf = np.asarray(v1_qf.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        np.asarray(p_qf.valence, dtype=np.float64) * np.asarray(st1_qf.amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_qf))) < 1e-25
    st_qf_end, p_qf_end, _ = _cg_host_rollout(spec_qf, observe=False)
    bal_qf = m_qf.balances(st_qf_end, p_qf_end)
    assert float(np.max(np.abs(bal_qf["charge"]))) < 1e-25
    assert abs(float(bal_qf["energy"])) < 1e-12

    # --- Blocker 3 regression: 4x2x2 (16-voxel) 140 mM K+ buffered trilinear grid + growth +
    #     moving_slot_division@1 under storage_mode="increment" (overlapping daughters).
    from cells.operators import continuum_field_exchange as cfe_op

    dx_inc = 1e-5
    pos_inc = [1.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc]
    raw_inc = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        v_m0=-0.060,
        buffered_v1=True,
        with_channels=True,
        volume_rate=0.05,
        grid_shape=(4, 2, 2),
        port_positions=[pos_inc, pos_inc],
        port_trajectories={
            "p_0": [
                dict(time=0.0, position_m=pos_inc),
                dict(time=0.002, position_m=pos_inc),
                dict(time=0.006, position_m=[1.2 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc]),
            ],
            "p_1": [
                dict(time=0.0, position_m=pos_inc),
                dict(time=0.002, position_m=pos_inc),
                dict(time=0.006, position_m=[1.8 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc]),
            ],
        },
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    for op in raw_inc["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["storage_mode"] = "increment"
            for pt in op["ports"]:
                pt["footprint"] = dict(law="trilinear")
    spec_inc = parse_spec(raw_inc)
    m_inc = get_model(spec_inc.model)
    assert any(
        type(o).__name__ == "DormantIncrementBufferedContinuumFieldExchange" for o in m_inc.operators
    )
    st_inc, p_inc, _ = _cg_host_rollout(spec_inc, observe=False)
    bal_inc = m_inc.balances(st_inc, p_inc)
    assert abs(float(bal_inc["field_grid_energy"])) < 1e-12
    assert abs(float(bal_inc["energy"])) < 1e-12
    # sigma: 1.0 -> 0.5 restages ~70 fmol of 140 mM K+ (~6.75e-9 C; 1 ULP ~ 1.5e-24 C).
    assert float(np.max(np.abs(bal_inc["charge"]))) < 1e-23
    assert float(np.max(np.abs(bal_inc["division_material_split"]))) < 1e-14
    v_inc = m_inc.view(p_inc, st_inc, xp=np)
    z_inc = np.asarray(p_inc.valence, dtype=np.float64)
    qc_inc = np.asarray(v_inc.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_inc * np.asarray(st_inc.amount_increment), axis=0
    )
    qo_inc = np.asarray(v_inc.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_inc * np.asarray(st_inc.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_inc + qo_inc))) < 1e-23

    # --- General cells.binding.rapid_binding@1 multi-ligand (H, Mg, ATP) + increment continuum.
    from cells.kinds import proton_buffer as pb_kind

    c0_rb = 1000.0
    k_h_rb = c0_rb * 10.0 ** (-6.5)
    k_mg_rb = c0_rb * 10.0 ** (-4.0)
    h0_c, mg0_c, atp0_c = 1e-4, 1.0, 5.0
    den_c = 1.0 + h0_c / k_h_rb + mg0_c / k_mg_rb
    h_tot_c = h0_c + atp0_c * (h0_c / k_h_rb) / den_c
    mg_tot_c = mg0_c + atp0_c * (mg0_c / k_mg_rb) / den_c
    h0_o, mg0_o, atp0_o = 3e-4, 1.5, 2.0
    den_o = 1.0 + h0_o / k_h_rb + mg0_o / k_mg_rb
    h_tot_o = h0_o + atp0_o * (h0_o / k_h_rb) / den_o
    mg_tot_o = mg0_o + atp0_o * (mg0_o / k_mg_rb) / den_o
    v_vox_rb = float(1e15 * (dx_inc**3))
    rb_val = {"K": 1, "Cl": -1, "H": 1, "Mg": 2, "ATP": -4}
    rb_c = {"K": 140.0, "Cl": 120.0, "H": h_tot_c, "Mg": mg_tot_c, "ATP": atp0_c}
    rb_o = {"K": 140.0, "Cl": 140.0, "H": h_tot_o, "Mg": mg_tot_o, "ATP": atp0_o}
    raw_rb = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=False,
        with_electrolyte=True,
        volume_rate=0.04,
        grid_shape=(2, 1, 1),
        port_positions=[
            [0.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
            [1.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
        ],
        events=[dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=1,
        dt=1e-3,
        end_time=0.002,
    )
    raw_rb["model"]["species"] = [
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="Mg", valence=2, standard_mu_RT=0.0),
        dict(
            id="ATP",
            valence=-4,
            standard_mu_RT=0.0,
            forms=[
                dict(id="HATP", counts=dict(H=1), standard_mu_RT=math.log(k_h_rb / c0_rb)),
                dict(id="MgATP", counts=dict(Mg=1), standard_mu_RT=math.log(k_mg_rb / c0_rb)),
            ],
        ),
    ]
    for ci, cell_d in enumerate(raw_rb["model"]["cells"]):
        vi = cell_d["volume_pL"]
        qi = cell_d["initial_charge_C"]
        cell_d["initial_amount_fmol"] = {s: rb_c[s] * vi for s in rb_val}
        cell_d["fixed_charge_equivalent_fmol"] = (qi / CHARGE_PER_FMOL) - sum(
            rb_val[s] * cell_d["initial_amount_fmol"][s] for s in rb_val
        )
        ex_d = raw_rb["model"]["extracellular"][ci]
        ex_d["initial_amount_fmol"] = {s: rb_o[s] * v_vox_rb for s in rb_val}
        ex_d["fixed_charge_equivalent_fmol"] = (ex_d["initial_charge_C"] / CHARGE_PER_FMOL) - sum(
            rb_val[s] * ex_d["initial_amount_fmol"][s] for s in rb_val
        )
        raw_rb["model"]["membranes"][ci]["permeability_m_per_s"] = dict.fromkeys(rb_val, 0.0)
    raw_rb["model"][pb_kind.MODEL_KEY] = [
        dict(
            read_id=pb_kind.GENERAL_READ_ID,
            ligand_rows=["H", "Mg"],
            proton_row="H",
            binders={"cell_0": ["ATP"], "cell_1": ["ATP"], "port_0": ["ATP"], "port_1": ["ATP"]},
            k_on_per_mM_s={"ATP": {"H": 1e7, "Mg": 1e5}},
        )
    ]
    for op in raw_rb["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["storage_mode"] = "increment"
            op["species"] = [
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=h_tot_o),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="Mg",
                    diffusivity_m2_per_s=5e-10,
                    initial=dict(form="uniform", concentration_mM=mg_tot_o),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="ATP",
                    diffusivity_m2_per_s=0.0,
                    initial=dict(form="uniform", concentration_mM=atp0_o),
                    catalogue=None,
                    evidence=None,
                ),
            ]
    raw_rb["execution"]["material_balance_atol_fmol"] = dict.fromkeys(rb_val, 1e-12)
    spec_rb = parse_spec(raw_rb)
    st_rb, p_rb, obs_rb = _cg_host_rollout(spec_rb, observe=True)
    m_rb = get_model(spec_rb.model)
    bal_rb = m_rb.balances(st_rb, p_rb)
    assert abs(float(bal_rb["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_rb["charge"]))) < 1e-25
    assert abs(float(bal_rb["field_grid_energy"])) < 1e-12
    free_end = np.asarray(obs_rb.free_ligand_mM)[-1]
    assert abs(float(free_end[0, 0] - free_end[0, 1])) < 1e-15
    assert abs(float(free_end[1, 0] - free_end[1, 1])) < 1e-14

    # --- N_max = 4 simultaneous divisions (0->1 at t=0.002; 0->2 and 1->3 simultaneously at t=0.004).
    pos4 = [
        [0.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
        [1.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
        [0.5 * dx_inc, 1.5 * dx_inc, 0.5 * dx_inc],
        [1.5 * dx_inc, 1.5 * dx_inc, 0.5 * dx_inc],
    ]
    raw_n4 = _msd_phase2b_world(
        n_slots=4,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        with_rotor=True,
        rotor_count=4,
        rotor_split_mode="integer",
        volume_rate=0.05,
        port_positions=pos4,
        events=[
            dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5),
            dict(time=0.004, mother="cell_0", daughter="cell_2", volume_fraction=0.5),
            dict(time=0.004, mother="cell_1", daughter="cell_3", volume_fraction=0.5),
        ],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    for op in raw_n4["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["storage_mode"] = "increment"
    spec_n4 = parse_spec(raw_n4)
    st_n4, p_n4, _ = _cg_host_rollout(spec_n4, observe=False)
    m_n4 = get_model(spec_n4.model)
    bal_n4 = m_n4.balances(st_n4, p_n4)
    assert [int(x) for x in st_n4.division_active_cell_mask] == [1, 1, 1, 1]
    assert [int(x) for x in st_n4.division_event_count] == [2, 2, 1, 1]
    assert [float(x) for x in m_n4.view(p_n4, st_n4, xp=np).rotor_count] == [1.0, 1.0, 1.0, 1.0]
    assert abs(float(bal_n4["energy"])) < 1e-12
    assert abs(float(bal_n4["field_grid_energy"])) < 1e-12
    assert float(np.max(np.abs(bal_n4["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_n4["rotor_turns"]))) < 1e-12

    # Exact float64 integer motor-allocation floor across NumPy & compiled CPU JAX (no +1e-12 hack):
    # N=4, share=nextafter(0.5, 0.0) -> (1, 3); N=2, allow_nonmotile=False -> refused (0, 2);
    # N=2, allow_nonmotile=True -> (0, 2); N=4, share=nextafter(1.0, 0.0) -> (3, 1);
    # N=3, share=1/3 -> refused (exact Fraction(1/3)*3 < 1); N=2**53 exact floor.
    import jax
    import jax.numpy as jnp

    st_r0, p_r0 = m_n4.initial_values(spec_n4)
    jit_div = jax.jit(
        lambda s, p_arg, pl: msd_op.apply_division_event(s, p_arg, pl, xp=jnp)
    )
    below_half = math.nextafter(0.5, 0.0)
    below_one = math.nextafter(1.0, 0.0)
    for n_rot, share, allow_nm, expected in (
        (4.0, below_half, False, (1.0, 3.0)),
        (2.0, below_half, False, None),
        (2.0, below_half, True, (0.0, 2.0)),
        (4.0, below_one, False, (3.0, 1.0)),
        (3.0, 1.0 / 3.0, False, None),
    ):
        rc_arr = np.asarray(p_r0.rotor_count, dtype=np.float64).copy()
        rc_arr[0] = n_rot
        p_case = p_r0._replace(
            rotor_count=rc_arr,
            division_allow_nonmotile_daughter=np.asarray(allow_nm, dtype=bool),
        )
        pl_case = msd_op.DivisionEventPayload(
            mother_idx=0,
            daughter_idx=1,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=share,
            do_divide=True,
        )
        st_np_r, ok_np_r = msd_op.apply_division_event(st_r0, p_case, pl_case, xp=np)
        st_jx_r, ok_jx_r = jit_div(
            jax.tree.map(jnp.asarray, st_r0),
            jax.tree.map(jnp.asarray, p_case),
            jax.tree.map(jnp.asarray, pl_case),
        )
        for st_out, ok_out in ((st_np_r, bool(ok_np_r)), (st_jx_r, bool(ok_jx_r))):
            if expected is None:
                assert not ok_out
                assert [int(x) for x in st_out.division_active_cell_mask] == [1, 0, 0, 0]
            else:
                assert ok_out
                rc_post = np.asarray(p_case.rotor_count) + np.asarray(
                    st_out.division_rotor_count_increment
                )
                assert (float(rc_post[0]), float(rc_post[1])) == expected
    big_n = float(2**53)
    big_np = msd_op._exact_product_floor(np.float64(big_n), np.float64(below_half), xp=np)
    assert float(big_np) == float(2**52 - 1)
    assert float(
        jax.jit(lambda a, b: msd_op._exact_product_floor(a, b, xp=jnp))(
            jnp.asarray(big_n, dtype=jnp.float64), jnp.asarray(below_half, dtype=jnp.float64)
        )
    ) == float(2**52 - 1)


def test_moving_slot_division_dormant_isolation_and_planted_failures():
    """Design §4.3 dormant-slot 0-ULP 1-of-4 vs 1-of-1 isolation + Planted Failures 2 and 4."""
    import numpy as np

    from cells.execution.errors import NumericalError
    from cells.numerics import continuum_grid as cg
    from cells.operators import moving_slot_division as msd_op

    # --- 1. 0-ULP 1-active-of-4 vs 1-active-of-1 isolation (dormant ports sit on the EXACT same
    #        voxel as active port p_0; masking must keep sigma_0 == 1.0 and 0-ULP bitwise parity!).
    dx = 1e-5
    pos_same = [0.5 * dx, 0.5 * dx, 0.5 * dx]
    raw_1 = _msd_phase2b_world(
        n_slots=1,
        n_init=1,
        v_cell=4e-3,
        v_m0=-0.060,
        spacing_m=dx,
        buffered_v1=True,
        with_channels=True,
        volume_rate=0.05,
        port_positions=[pos_same],
        events=[],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    raw_4 = _msd_phase2b_world(
        n_slots=4,
        n_init=1,
        v_cell=4e-3,
        v_m0=-0.060,
        spacing_m=dx,
        buffered_v1=True,
        with_channels=True,
        volume_rate=0.05,
        port_positions=[pos_same, pos_same, pos_same, pos_same],
        events=[],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    spec_1, spec_4 = parse_spec(raw_1), parse_spec(raw_4)
    st_1, p_1, _ = _cg_host_rollout(spec_1, observe=False)
    st_4, p_4, _ = _cg_host_rollout(spec_4, observe=False)

    # Bitwise 0-ULP identity on active slot 0 & 3D grid across 3 full exchange intervals!
    assert np.asarray(st_4.field_amount_fmol).tobytes() == np.asarray(st_1.field_amount_fmol).tobytes()
    assert float(st_4.field_stage_volume_scale[0]) == float(st_1.field_stage_volume_scale[0]) == 1.0
    assert np.asarray(st_4.amount_increment[:, 0]).tobytes() == np.asarray(st_1.amount_increment[:, 0]).tobytes()
    assert np.asarray(st_4.extracellular_amount_increment[:, 0]).tobytes() == np.asarray(
        st_1.extracellular_amount_increment[:, 0]
    ).tobytes()
    assert float(st_4.growth_volume_increment_pL[0]) == float(st_1.growth_volume_increment_pL[0])
    assert np.asarray(st_4.field_debited_fmol[:, 0]).tobytes() == np.asarray(st_1.field_debited_fmol[:, 0]).tobytes()
    assert np.asarray(st_4.field_diff_dissipated_energy_pJ).tobytes() == np.asarray(
        st_1.field_diff_dissipated_energy_pJ
    ).tobytes()
    assert float(st_4.field_stencil_dissipated_energy_pJ[0]) == float(st_1.field_stencil_dissipated_energy_pJ[0])
    # Dormant slots 1, 2, 3 remain bitwise 0.0 everywhere.
    assert np.all(np.asarray(st_4.amount_increment[:, 1:]) == 0.0)
    assert np.all(np.asarray(st_4.extracellular_amount_increment[:, 1:]) == 0.0)
    assert np.all(np.asarray(st_4.field_stage_in_amount_fmol[:, 1:]) == 0.0)
    assert np.all(np.asarray(st_4.field_anchored_weights[1:, :]) == 0.0)
    assert np.all(np.asarray(st_4.field_stage_volume_scale[1:]) == 1.0)

    # --- 2. Planted Failure 2: missing exterior counter-ion plate split trips charge ledger!
    raw_pf2 = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
    )
    spec_pf2 = parse_spec(raw_pf2)
    model_pf2 = get_model(spec_pf2.model)
    st0_pf2, p_pf2 = model_pf2.initial_values(spec_pf2)
    payload_pf2 = msd_op.DivisionEventPayload(
        mother_idx=0, daughter_idx=1, volume_fraction=0.5, area_fraction=0.5, rotor_fraction=0.5, do_divide=True
    )
    st_bad_pf2, ok_pf2 = msd_op.apply_division_event(
        st0_pf2, p_pf2, payload_pf2, xp=np, include_ext_plate_split=False
    )
    assert bool(ok_pf2)
    bal_pf2 = model_pf2.balances(st_bad_pf2, p_pf2)
    q_expected_err = abs(0.5 * float(p_pf2.initial_cell_charge_C[0]))  # 6e-15 C
    assert abs(float(bal_pf2["charge"][2])) > 0.99 * q_expected_err
    assert abs(float(bal_pf2["charge"][3])) > 0.99 * q_expected_err
    with pytest.raises((NumericalError, AssertionError)):
        model_pf2.check_values(st_bad_pf2, spec_pf2, steps=[1], layout=p_pf2)

    # --- 3. Planted Failure 4: unmasked dormant-port stencil leak breaks 1-of-4 vs 1-of-1 invariance!
    idx_raw = np.zeros((4, 1), dtype=np.int64)
    w_raw = np.ones((4, 1), dtype=np.float64)
    sig_unmasked, wvox_unmasked = cg.compute_overlap_partitions(idx_raw, w_raw, 8, xp=np)
    assert float(wvox_unmasked[0]) == 4.0
    assert float(sig_unmasked[0]) == 0.25  # 75% distortion vs true sigma_0 == 1.0!
    w_masked = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    sig_masked, wvox_masked = cg.compute_overlap_partitions(idx_raw, w_masked, 8, xp=np)
    assert float(wvox_masked[0]) == 1.0 and float(sig_masked[0]) == 1.0


def test_live_motor_session_moving_slot_division_online_lineage_and_exhaustion(
    monkeypatch, tmp_path
):
    """FR-65/FR-73 Phase B2 fast pure-host verification:
    1) LiveMotorSession detection, active/dormant tracking, and fail-closed refusals (strong
       exception guarantee): dormant GrandResistanceCoupling attachment, step 0 / mid-exchange
       division, dormant/duplicate mother, disjoint_only active-vs-dormant overlap, Schur drag
       mismatch, and asymmetric split without mismatch_carriers;
    2) Asymmetric daughter port displacement with default 0.5 * L_m rod length (simultaneous
       x-wall Neumann reflection + exact y-axis CoM preservation), live propulsion_readout /
       step_propulsion with updated rotor_count and dynamic GrandResistanceCoupling;
    3) Size-threshold auto_trigger -> clean slots_exhausted termination with closed ledgers
       and post-exhaustion refusals, validated cells.relations@2 lineage + division_split_work_pJ
       export, 0-ULP export_replay_spec parity, and save_snapshot/load_snapshot restoration."""
    from dataclasses import replace as dc_replace
    import json
    import math
    import numpy as np

    from cells.execution import grid as event_grid
    from cells.execution import runner
    from cells.execution.live_session import (
        LiveMotorSession,
        PropulsionMobilityCoupling,
        spherocylinder_grand_resistance,
    )
    from cells.kinds import transporter
    from cells.laws.electrochemistry import CHARGE_PER_FMOL, F as FARADAY_C, R as GAS_R
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe_op
    from cells.records import relations as rel

    # Pure-NumPy (xp=np) step driver for jit=False Tier-1 execution (mirrors _cg_host_rollout
    # with zero jax.disable_jit overhead; compiled XLA JAX rollout is verified in Reference 5).
    def _np_discrete_rollout(state0, steps, controls, parameters, _active, checked_step):
        model = checked_step.__self__
        p = type(parameters)(*(np.asarray(v) for v in parameters))
        st = type(state0)(*(np.asarray(v) for v in state0))
        steps_np = np.asarray(steps, dtype=np.float64)
        ctrl_np = type(controls)(*(np.asarray(v) for v in controls))
        idle = tuple(op for op in model.operators if op.statically_idle(p))
        active_ops = tuple(op for op in model.operators if op not in idle)
        splits = tuple(op for op in model.splits if op in active_ops)
        rows = []
        valids = []
        for k in range(len(steps_np)):
            dt_k = float(steps_np[k])
            ctrl_k = type(ctrl_np)(*(v[k] for v in ctrl_np))
            cur = st
            ok = True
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

    monkeypatch.setattr(runner, "_discrete_rollout", _np_discrete_rollout)

    r_rod = 0.5e-6
    eta = 1.0e-3
    l0_m = 3.5e-6
    v0_pL = float(math.pi * (r_rod**2) * (l0_m - (2.0 / 3.0) * r_rod) * 1e15)
    a0_m2 = float(2.0 * math.pi * r_rod * l0_m)
    cap0_F = 0.01 * a0_m2
    dx = 6.0e-6

    def _rod_prop(rid: str, length_m: float):
        return spherocylinder_grand_resistance(
            length_m,
            r_rod,
            eta,
            {
                "rotor_ids": (rid,),
                "R_BW": np.array([[0.0], [0.0], [-2.0e-15], [0.0], [0.0], [2.0e-21]], dtype=np.float64),
                "R_WW": np.array([[1.5e-21]], dtype=np.float64),
            },
        )

    # Single compact N_max=2 rod-geometry world covering every Phase B2 refusal, displacement,
    # propulsion, threshold, slots_exhausted, cells.relations@2, 0-ULP replay & snapshot path.
    # Place p_0 near x=0 wall and on the exact y=dx voxel boundary (with dormant p_1 on same spot)
    # so default 0.5*L_m diagonal displacement (1,1,0)/sqrt(2) tests:
    # - x-axis Neumann wall reflection across x=0,
    # - y-axis exact CoM preservation (0.45*y'_m + 0.55*y_d == y_m) & active-port disjointness!
    p0_init = [0.05 * dx, 1.0 * dx, 0.5 * dx]
    raw = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=v0_pL,
        area_m2=a0_m2,
        cap_F=cap0_F,
        v_m0=-0.060,
        spacing_m=dx,
        grid_shape=(2, 2, 1),
        buffered_v1=True,
        with_rotor=True,
        rotor_count=2,
        rotor_split_mode="integer",
        allow_nonmotile_daughter=False,
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        volume_rate=0.45,
        port_positions=[p0_init, p0_init],
        events=[],
        k_exch=2,
        dt=1e-3,
        end_time=0.010,
    )
    v_dorm, a_dorm, c_dorm = 0.6 * v0_pL, 0.6 * a0_m2, 0.6 * cap0_F
    gr0 = _rod_prop("r_0", l0_m)
    r_eff0 = float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    scale_d = v_dorm / raw["model"]["cells"][1]["volume_pL"]
    raw["model"]["cells"][1]["volume_pL"] = v_dorm
    for s_k in raw["model"]["cells"][1]["initial_amount_fmol"]:
        raw["model"]["cells"][1]["initial_amount_fmol"][s_k] *= scale_d
    raw["model"]["cells"][1]["fixed_charge_equivalent_fmol"] *= scale_d
    raw["model"]["membranes"][1]["area_m2"] = a_dorm
    raw["model"]["membranes"][1]["capacitance_F"] = c_dorm
    for i in range(2):
        raw["model"][transporter.MODEL_KEY]["rotors"][i]["drag"]["value"] = r_eff0
    raw["model"][transporter.MODEL_KEY]["rotors"][1]["count"] = 1
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(
            rotor_id=f"r_{i}",
            direction=[dict(time=0.0, direction=1)],
            drag=[dict(time=0.0, drag=r_eff0)],
        )
        for i in range(2)
    ]
    # Unbuffered K/Cl/H keeps Tier-1 parse_spec ~15x faster (buffered cells.kind.rapid_proton_buffer@1 is
    # verified compiled in Tier-3 Reference 5).
    raw["model"].pop("stage_reads", None)
    raw["model"]["species"] = [sp for sp in raw["model"]["species"] if sp["id"] in ("K", "Cl", "H")]
    val_u = {"K": 1, "Cl": -1, "H": 1}
    for c_d in raw["model"]["cells"]:
        for bk in ("B1", "B2"):
            c_d["initial_amount_fmol"].pop(bk, None)
        c_d["initial_amount_fmol"]["H"] = 1.0 * c_d["volume_pL"]
        c_d["fixed_charge_equivalent_fmol"] = (
            c_d["initial_charge_C"] / CHARGE_PER_FMOL
        ) - sum(val_u[s] * c_d["initial_amount_fmol"][s] for s in val_u)
    for e_d in raw["model"]["extracellular"]:
        for bk in ("B1", "B2"):
            e_d["initial_amount_fmol"].pop(bk, None)
        e_d["initial_amount_fmol"]["H"] = 3.0 * e_d["volume_pL"]
        e_d["fixed_charge_equivalent_fmol"] = (
            e_d["initial_charge_C"] / CHARGE_PER_FMOL
        ) - sum(val_u[s] * e_d["initial_amount_fmol"][s] for s in val_u)
    for m_d in raw["model"]["membranes"]:
        for bk in ("B1", "B2"):
            m_d["permeability_m_per_s"].pop(bk, None)
    for bk in ("B1", "B2"):
        raw["execution"]["material_balance_atol_fmol"].pop(bk, None)
    for op in raw["model"]["operators"]:
        if op["law"] == cg_op.LAW_ID:
            for c_decl in op["cells"]:
                c_decl["area_coupling"] = cg_op.AREA_COUPLING_ROD
                c_decl["radius_m"] = r_rod
        if op["law"] == cfe_op.LAW_ID:
            op["species"] = [
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=3.0),
                    catalogue=None,
                    evidence=None,
                )
            ]
    for gc in raw["experiment"][cg_op.CONTROLS_KEY]:
        for row in gc["schedule"]:
            row.pop("area_rate_m2_per_s", None)

    raw["experiment"]["observation_times"] = [0.0, 0.002, 0.004, 0.006, 0.008, 0.010]
    spec = parse_spec(raw)
    gr_dorm = _rod_prop("r_1", 2.2e-6)
    pm_dorm = PropulsionMobilityCoupling(
        rotor_ids=("r_1",),
        linear_m_per_rad=((0.0,), (0.0,), (1.0e-8,)),
        angular_per_rad=((0.0,), (0.0,), (0.0,)),
    )

    # Finding 1 x Phase B2: invalid aspect ratio p=1.5 is refused, exact Stokes sphere p=1.0 works.
    with pytest.raises(ConfigError, match=r"\[2, 30\]"):
        _rod_prop("r_1", 1.5 * 2.0 * r_rod)
    gr_sphere = spherocylinder_grand_resistance(
        2.0 * r_rod,
        r_rod,
        eta,
        {
            "rotor_ids": ("r_1",),
            "R_BW": np.array([[0.0], [0.0], [-1.0e-15], [0.0], [0.0], [1.0e-21]], dtype=np.float64),
            "R_WW": np.array([[1.5e-21]], dtype=np.float64),
        },
    )
    np.testing.assert_allclose(
        np.diag(np.asarray(gr_sphere.matrix_si)[:6, :6]),
        [
            6.0 * math.pi * eta * r_rod,
            6.0 * math.pi * eta * r_rod,
            6.0 * math.pi * eta * r_rod,
            8.0 * math.pi * eta * (r_rod**3),
            8.0 * math.pi * eta * (r_rod**3),
            8.0 * math.pi * eta * (r_rod**3),
        ],
        rtol=1e-14,
        atol=0.0,
    )
    assert float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) > float(
        gr_dorm.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]
    )

    # Refusal: attaching GrandResistanceCoupling to dormant slot at __init__ (both coupling types
    # are also verified via set_propulsion_couplings below).
    with pytest.raises(ConfigError, match="live_session_dormant_propulsion_refused"):
        LiveMotorSession(spec, propulsion={"cell_0": gr0, "cell_1": gr_dorm})

    with LiveMotorSession(spec, propulsion={"cell_0": gr0}) as sess:
        assert sess.has_moving_slot_division is True
        assert sess.capabilities["division"] is True
        assert sess.status == "active"
        assert sess.active_cell_ids == ("cell_0",)
        assert sess.dormant_cell_ids == ("cell_1",)

        # Refusal: dormant slot via set_propulsion_couplings (both coupling types).
        with pytest.raises(ConfigError, match="live_session_dormant_propulsion_refused"):
            sess.set_propulsion_couplings({"cell_0": gr0, "cell_1": gr_dorm})
        with pytest.raises(ConfigError, match="live_session_dormant_propulsion_refused"):
            sess.set_propulsion_couplings({"cell_0": gr0, "cell_1": pm_dorm})
        assert list(sess.propulsion_couplings.keys()) == ["cell_0"]

        # Refusals: step_index == 0 and mid-exchange step 1 (k_exch == 2).
        with pytest.raises(ConfigError, match="step_index=0"):
            sess.divide_cell("cell_0")
        sess.advance_to(0.001, observe=None)
        with pytest.raises(ConfigError, match="live_session_mid_exchange_division"):
            sess.divide_cell("cell_0")

        # Advance to exchange boundary t = 0.002 (step 2).
        sess.advance_to(0.002, observe=None)
        snap_ctrl_before = sess.current_controls
        snap_pos_before = sess.current_port_positions

        # Refusals: dormant mother, asymmetric without mismatch_carriers, active-port disjoint_only
        # collision, and Schur-complement mismatch (strong exception guarantee).
        with pytest.raises(ConfigError, match="not currently active"):
            sess.divide_cell("cell_1")

        orig_div_decl = sess._division_decl
        try:
            sess._division_decl = dc_replace(orig_div_decl, mismatch_carriers=())
            with pytest.raises(ConfigError, match="mismatch_carriers"):
                sess.divide_cell("cell_0", volume_fraction=0.45, area_fraction=0.55)
        finally:
            sess._division_decl = orig_div_decl

        orig_host_layout = sess._host_layout
        orig_field_decl = sess._field_decl
        try:
            sess._host_layout = orig_host_layout._replace(field_enforce_disjoint=True)
            sess._field_decl = dc_replace(orig_field_decl, overlap_mode=cfe_op.OVERLAP_DISJOINT)
            with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
                sess.divide_cell("cell_0", separation_m=0.0)
            # Active sample_field_at ignores dormant p_1 on same voxel (sigma_0 == 1.0).
            assert float(sess.sample_field_at().stage_volume_scale[0]) == 1.0
        finally:
            sess._host_layout = orig_host_layout
            sess._field_decl = orig_field_decl

        # Blocker 1: dilute volume cap pre-commit refusal + atomic rollback across
        # set_port_positions, set_controls, and divide_cell for both cell_growth and
        # standalone continuum_field_exchange caps.
        vox_center = (0.5 * dx, 0.5 * dx, 0.5 * dx)
        try:
            sess._host_layout = orig_host_layout._replace(
                growth_max_dilute_volume_fraction=np.asarray(0.005, dtype=np.float64),
            )
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.set_port_positions({"p_0": vox_center})
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.set_controls(directions={"r_0": -1}, port_positions={"p_0": vox_center})
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.divide_cell(
                    "cell_0",
                    volume_fraction=0.5,
                    separation_axis=(0.0, 1.0, 0.0),
                    separation_m=dx,
                    boundary_mode="strict",
                )
            sess._host_layout = orig_host_layout._replace(
                growth_max_dilute_volume_fraction=np.asarray(1.0, dtype=np.float64),
                field_max_dilute_volume_fraction=np.asarray([0.005], dtype=np.float64),
                field_port_cell_weights=orig_host_layout.growth_port_cell_weights,
            )
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.set_port_positions({"p_0": vox_center})
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.divide_cell(
                    "cell_0",
                    volume_fraction=0.5,
                    separation_axis=(0.0, 1.0, 0.0),
                    separation_m=dx,
                    boundary_mode="strict",
                )
        finally:
            sess._host_layout = orig_host_layout
        assert sess.current_controls == snap_ctrl_before
        assert sess.current_port_positions == snap_pos_before
        assert sess.division_history == ()
        assert sess.active_cell_ids == ("cell_0",)

        gr_m1 = _rod_prop("r_0", 2.1e-6)
        gr_d1 = _rod_prop("r_1", 2.3e-6)
        with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
            sess.divide_cell(
                "cell_0",
                volume_fraction=0.45,
                area_fraction=0.55,
                rotor_fraction=0.5,
                mother_propulsion=gr_m1,
                daughter_propulsion=gr_d1,
                daughter_drag=99.0,
            )
        assert sess.current_controls == snap_ctrl_before
        assert sess.current_port_positions == snap_pos_before
        assert sess.division_history == ()
        assert list(sess.propulsion_couplings.keys()) == ["cell_0"]

        # Asymmetric division with default separation_m=None (0.5*L_m) along (1,1,0)/sqrt(2)
        # under active-port disjoint_only check -> reflects across x=0 AND preserves y-CoM exact!
        l_before = float(sess.observe().growth_cell_length_m[0, 0])
        inv_s2 = 1.0 / math.sqrt(2.0)
        try:
            sess._host_layout = orig_host_layout._replace(field_enforce_disjoint=True)
            sess._field_decl = dc_replace(orig_field_decl, overlap_mode=cfe_op.OVERLAP_DISJOINT)
            div_a = sess.divide_cell(
                "cell_0",
                volume_fraction=0.45,
                area_fraction=0.55,
                rotor_fraction=0.5,
                separation_axis=(1.0, 1.0, 0.0),
                separation_m=None,
                boundary_mode="grid_reflect",
                mother_propulsion=gr_m1,
                daughter_propulsion=gr_d1,
            )
        finally:
            sess._host_layout = orig_host_layout
            sess._field_decl = orig_field_decl

        assert div_a.executed is True and div_a.event is not None
        assert div_a.event.daughter_cell_id == "cell_1"
        assert div_a.event.split_work_pJ > 0.0
        xm = np.asarray(div_a.event.mother_position_m, dtype=np.float64)
        xd = np.asarray(div_a.event.daughter_position_m, dtype=np.float64)
        dl_exp = 0.5 * l_before
        # x reflects across x=0: raw x'_m = p0_init[0] - 0.55*dl*inv_s2 < 0 -> reflected to abs(...)!
        raw_xm_x = p0_init[0] - 0.55 * dl_exp * inv_s2
        assert raw_xm_x < 0.0
        assert abs(xm[0] - (-raw_xm_x)) < 1e-15
        assert abs(xd[0] - (p0_init[0] + 0.45 * dl_exp * inv_s2)) < 1e-15
        # y stays interior: exact CoM preservation & exact 0.5*L_m*inv_s2 separation!
        assert abs((0.45 * xm[1] + 0.55 * xd[1]) - p0_init[1]) < 1e-15
        assert abs((xd[1] - xm[1]) - dl_exp * inv_s2) < 1e-15

        # Duplicate division of same mother at same boundary refused.
        with pytest.raises(ConfigError, match="already has a division staged"):
            sess.divide_cell("cell_0")

        # Advance to t=0.004 -> verify live propulsion_readout & step_propulsion on both live cells.
        seg_post = sess.advance_to(0.004, observe=None)
        assert sess.active_cell_ids == ("cell_0", "cell_1")
        assert sess.dormant_cell_ids == ()
        pr_now = sess.propulsion_readout()
        assert set(pr_now.keys()) == {"cell_0", "cell_1"}
        assert float(pr_now["cell_0"].total_viscous_power_pJ_s) > 0.0
        assert float(pr_now["cell_1"].total_viscous_power_pJ_s) > 0.0
        steps_p = sess.step_propulsion(seg_post)
        assert set(steps_p.keys()) == {"cell_0", "cell_1"}
        for bstep in steps_p.values():
            assert np.allclose(bstep.orientation.T @ bstep.orientation, np.eye(3), atol=1e-12)

        # Size-threshold auto_trigger with 0 dormant slots left -> clean slots_exhausted stop!
        # Blocker 2: invalid observe= fails up front BEFORE early slots_exhausted executes.
        v_cur_0 = float(sess.observe().growth_cell_volume_pL[0, 0])
        sess.set_division_thresholds(
            volume_pL=v_cur_0 + 0.5e-3,
            volume_fraction=0.5,
            auto_trigger=True,
        )
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess.advance_to(0.010, observe="bogus")  # type: ignore[arg-type]
        assert sess.time == 0.004 and sess.status == "active"
        seg_ex = sess.advance_to(0.010, observe="end")
        assert sess.status == "incomplete"
        assert sess.incomplete_reason == "slots_exhausted"
        assert seg_ex.observations is not None
        assert seg_ex.observations.times.tolist() == [sess.time]
        assert sess.incomplete_detail is not None
        assert sess.incomplete_detail["trigger_cell_id"] == "cell_0"
        assert sess.incomplete_detail["step_index"] == sess.step_index
        assert sess.time < sess.end_time
        assert len(seg_ex.divisions) == 1 and seg_ex.divisions[0].incomplete_reason == "slots_exhausted"

        # Ledgers strictly closed at pre-division boundary!
        m_ex = sess._model
        st_ex = m_ex.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
        bal_ex = m_ex.balances(st_ex, sess._host_layout)
        assert abs(float(bal_ex["energy"])) < 1e-12
        assert float(np.max(np.abs(bal_ex["charge"]))) < 1e-25
        assert float(np.max(np.abs(bal_ex["division_material_split"]))) < 1e-14
        assert float(np.max(np.abs(bal_ex["rotor_turns"]))) < 1e-12
        assert float(st_ex.division_split_work_pJ[0]) > 0.0

        # Post-exhaustion refusals citing slots_exhausted.
        for bad_call in (
            lambda: sess.advance_to(0.010),
            lambda: sess.advance_by(0.002),
            lambda: sess.divide_cell("cell_0"),
            lambda: sess.set_growth_rates({"cell_0": 0.1}),
            lambda: sess.set_port_positions({"p_0": p0_init}),
        ):
            with pytest.raises(ConfigError, match="slots_exhausted"):
                bad_call()

        # Export cells.relations@2 and verify via relations.read(..., files=True).
        rel_dir = tmp_path / "relations_v2"
        desc = sess.write_relations(rel_dir)
        assert desc["format"] == rel.FORMAT_V2
        loaded_desc, loaded_tables = rel.read(rel_dir, files=True)
        assert loaded_desc["format"] == "cells.relations@2"
        lives_by_id = {lf.id: lf for lf in loaded_tables["lives"]}
        assert set(lives_by_id.keys()) == {"carrier:0_0", "carrier:0_1", "carrier:0_2"}
        assert lives_by_id["carrier:0_0"].birth_kind == "founder"
        assert lives_by_id["carrier:0_0"].end_reason == "divided"
        assert lives_by_id["carrier:0_0"].end_event == "event:division/0_0"
        assert lives_by_id["carrier:0_1"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_1"].share == pytest.approx(0.45, rel=0.0, abs=1e-15)
        assert lives_by_id["carrier:0_1"].slot == "slot:cell_0"
        assert lives_by_id["carrier:0_2"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_2"].share == pytest.approx(0.55, rel=0.0, abs=1e-15)
        assert lives_by_id["carrier:0_2"].slot == "slot:cell_1"
        assert len(loaded_tables["events"]) == 1
        assert loaded_tables["events"][0].id == "event:division/0_0"
        assert loaded_tables["events"][0].source == "source:unmodelled_agent"
        sup_edges = [e for e in loaded_tables["edges"] if e.relation == "supplies"]
        assert len(sup_edges) == 1
        assert sup_edges[0].weight_record == "division_split_work_pJ"
        assert sup_edges[0].weight_index == "0"
        rec_npz = np.load(rel_dir / "division_records.npz")
        ev_pos = int(np.searchsorted(rec_npz["times"], 0.002, side="left"))
        assert float(
            rec_npz["division_split_work_pJ"][ev_pos + 1, 0]
            - rec_npz["division_split_work_pJ"][ev_pos, 0]
        ) == pytest.approx(float(st_ex.division_split_work_pJ[0]), rel=0.0, abs=1e-15)
        status_doc = json.loads((rel_dir / "session_status.json").read_text())
        assert status_doc["status"] == "incomplete"
        assert status_doc["incomplete_reason"] == "slots_exhausted"
        assert status_doc["slot_continuations"] == [
            {
                "slot": "slot:cell_0",
                "parent": "carrier:0_0",
                "daughter": "carrier:0_1",
                "event": "event:division/0_0",
            }
        ]

        # 0-ULP offline export_replay_spec parity + checked_grid acceptance!
        replay_spec = sess.export_replay_spec()
        event_grid.checked_grid(replay_spec)
        st_rep, _, _ = _cg_host_rollout(replay_spec, observe=False)
        for fname in type(st_ex)._fields:
            assert (
                np.asarray(getattr(st_ex, fname)).tobytes()
                == np.asarray(getattr(st_rep, fname)).tobytes()
            ), f"offline replay byte mismatch in {fname}"

        # Snapshot/load restores incomplete slots_exhausted status & byte-identical relations@2.
        snap_dir = tmp_path / "snap_ex"
        sess.save_snapshot(snap_dir)
        prop_active = dict(sess.propulsion_couplings)

    with LiveMotorSession.load_snapshot(snap_dir, propulsion=prop_active) as restored:
        assert restored.status == "incomplete"
        assert restored.incomplete_reason == "slots_exhausted"
        assert restored.active_cell_ids == ("cell_0", "cell_1")
        assert restored.dormant_cell_ids == ()
        assert len(restored.lineage_lives) == 3
        with pytest.raises(ConfigError, match="slots_exhausted"):
            restored.advance_to(0.010)
        rel_dir2 = tmp_path / "relations_v2_restored"
        restored.write_relations(rel_dir2)
        assert (rel_dir / "relations.json").read_bytes() == (rel_dir2 / "relations.json").read_bytes()
        with np.load(rel_dir / "relations.npz") as z1, np.load(rel_dir2 / "relations.npz") as z2:
            assert set(z1.files) == set(z2.files)
            for key_arr in z1.files:
                assert z1[key_arr].tobytes() == z2[key_arr].tobytes()

    # Blocker 2 + end-time uniformity (1 dormant slot left): _advance_to_auto_division preserves
    # observations across all sub-segments for 'all', explicit sequences, and 'scheduled', and
    # completes cleanly at end_time where explicit divide_cell raises live_session_division_at_end_time.
    with LiveMotorSession(spec) as s_obs:
        s_obs.set_division_thresholds(volume_pL=1e9, auto_trigger=True)
        seg_all = s_obs.advance_to(0.004, observe="all")
        assert seg_all.observations is not None
        assert seg_all.observations.times.tolist() == seg_all.times.tolist()
        assert seg_all.observations.times.tolist() == [0.0, 0.001, 0.002, 0.003, 0.004]
        seg_seq = s_obs.advance_to(0.008, observe=[0.005, 0.008])
        assert seg_seq.observations is not None
        assert seg_seq.observations.times.tolist() == [0.005, 0.008]
        s_obs.set_division_thresholds(volume_pL=1e-9, auto_trigger=True)
        seg_end = s_obs.advance_to(0.010, observe="scheduled")
        assert seg_end.observations is not None
        assert seg_end.observations.times.tolist() == [0.010]
        assert s_obs.status == "complete"
        with pytest.raises(ConfigError, match="live_session_division_at_end_time"):
            s_obs.divide_cell("cell_0")

    # Finding 3 & Finding 13 x Phase B2 (non-continuum N_max=3 world):
    # - off-grid division at t=0.3 ms fails closed (live_session_off_grid_division) matching
    #   pump_composite's on-grid event contract;
    # - divide_cell and auto_trigger size-threshold division validate realized bind_step_checks
    #   with full atomic rollback on IMEX explicit-rate stability refusal;
    # - divisions at t=1.0 ms (step_index=2 after off-grid 0.3 ms) and t=2.0 ms (step_index=4
    #   after off-grid 1.7 ms) pass offline checked_grid + 0-ULP replay and reconstruct exact
    #   EventGrid.exact_index step indices on load_snapshot (with and without meta, refusing tamper).
    l_off = 5.0e-6
    v_off = float(math.pi * (r_rod**2) * (l_off - (2.0 / 3.0) * r_rod) * 1e15)
    a_off = float(2.0 * math.pi * r_rod * l_off)
    c_off = 0.01 * a_off
    raw_off = _msd_phase2b_world(
        n_slots=3,
        n_init=1,
        v_cell=v_off,
        area_m2=a_off,
        cap_F=c_off,
        v_m0=-0.060,
        buffered_v1=False,
        with_continuum=False,
        with_rotor=True,
        rotor_count=4,
        rotor_split_mode="integer",
        allow_nonmotile_daughter=False,
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        volume_rate=0.0,
        events=[],
        dt=1e-3,
        end_time=4e-3,
    )
    for m_d in raw_off["model"]["membranes"]:
        m_d["permeability_m_per_s"]["K"] = 1.2e-8
        m_d["outside"] = "port_0"
    ext0 = dict(raw_off["model"]["extracellular"][0], reservoir=True)
    # Match K+ Nernst potential to v_m0 = -60 mV so high P_K stays at equilibrium while
    # asymmetric divisions have strictly positive split_work_pJ across Gen-1 and Gen-2.
    c_k_eq = 140.0 * math.exp(FARADAY_C * (-0.060) / (GAS_R * 310.15))
    ext0_amt = dict(ext0["initial_amount_fmol"])
    ext0_amt["K"] = c_k_eq * ext0["volume_pL"]
    ext0["initial_amount_fmol"] = ext0_amt
    ext0["fixed_charge_equivalent_fmol"] = (
        ext0["initial_charge_C"] / CHARGE_PER_FMOL
    ) - (ext0_amt["K"] - ext0_amt["Cl"])
    raw_off["model"]["extracellular"] = [ext0]
    raw_off["model"]["closure"].pop("gauge_references", None)
    raw_off["model"]["closure"]["gauge_reference"] = None
    raw_off["execution"]["extracellular_capacity"] = 1
    for tp in raw_off["model"][transporter.MODEL_KEY]["populations"]:
        tp["roles"] = {"ion": "K"}
    for tc in raw_off["experiment"]["transporter_controls"]:
        for row in tc["schedule"]:
            row["availability"] = 0.0
    for op in raw_off["model"]["operators"]:
        if op["law"] == cg_op.LAW_ID:
            for c_decl in op["cells"]:
                c_decl["area_coupling"] = cg_op.AREA_COUPLING_ROD
                c_decl["radius_m"] = r_rod
    for gc in raw_off["experiment"][cg_op.CONTROLS_KEY]:
        for row in gc["schedule"]:
            row.pop("area_rate_m2_per_s", None)
    raw_off["experiment"]["observation_times"] = [0.0, 1e-3, 2e-3, 3e-3, 4e-3]
    spec_off = parse_spec(raw_off)
    snap_off = tmp_path / "snap_offgrid_div"

    with LiveMotorSession(spec_off) as sess_off:
        sess_off.advance_to(0.3e-3, observe=None)
        assert sess_off.step_index == 1 and sess_off.time == 0.3e-3

        # Off-grid division refused fail-closed for live-vs-offline composite parity.
        with pytest.raises(ConfigError, match="live_session_off_grid_division"):
            sess_off.divide_cell("cell_0")
        assert sess_off.division_history == ()

        # Finding 3: unstable growth_rate_factory under auto_trigger rolls back whole segment.
        sess_off.set_division_thresholds(
            volume_pL=0.5 * v0_pL,
            volume_fraction=0.5,
            growth_rate_factory=lambda *a, **kw: {"volume_rate_pL_per_s": 2.0},
            auto_trigger=True,
        )
        with pytest.raises(ConfigError, match="IMEX step exceeds the explicit-rate stability bound"):
            sess_off.advance_to(1.0e-3, observe=None)
        assert sess_off.time == 0.3e-3 and sess_off.step_index == 1
        assert sess_off.division_history == ()
        assert sess_off.active_cell_ids == ("cell_0",)
        assert sess_off.current_growth_rates.volume_rates_pL_per_s["cell_1"] == 0.0
        sess_off.clear_division_thresholds()

        # Advance to on-grid t=1.0 ms (step_index=2, shifted by off-grid stop at 0.3 ms).
        sess_off.advance_to(1.0e-3, observe=None)
        assert sess_off.step_index == 2 and sess_off.time == 1.0e-3

        # Finding 3: unstable growth rate passed to divide_cell refuses atomically.
        with pytest.raises(ConfigError, match="IMEX step exceeds the explicit-rate stability bound"):
            sess_off.divide_cell(
                "cell_0",
                daughter_growth_rates={"volume_rate_pL_per_s": 2.0},
            )
        assert sess_off.division_history == ()
        assert sess_off.active_cell_ids == ("cell_0",)
        assert sess_off.dormant_cell_ids == ("cell_1", "cell_2")
        assert sess_off.current_growth_rates.volume_rates_pL_per_s["cell_1"] == 0.0
        assert len(sess_off.growth_rate_history) == 1

        # Finding 13 + Blocker 4: asymmetric Gen-1 at t=1.0 ms (step 2), off-grid growth at
        # t=1.7 ms (step 3), and asymmetric Gen-2 at t=2.0 ms (step 4, shifted by 2 off-grid stops).
        div_off1 = sess_off.divide_cell(
            "cell_0",
            volume_fraction=0.45,
            area_fraction=0.55,
            daughter_growth_rates={"volume_rate_pL_per_s": 0.05},
        )
        assert div_off1.executed is True and div_off1.event is not None
        assert div_off1.event.step_index == 2 and div_off1.event.time == 1.0e-3
        sess_off.advance_to(1.7e-3, observe=None)
        assert sess_off.step_index == 3 and sess_off.time == 1.7e-3
        sess_off.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 0.04}})
        sess_off.advance_to(2.0e-3, observe=None)
        assert sess_off.step_index == 4 and sess_off.time == 2.0e-3
        div_off2 = sess_off.divide_cell(
            "cell_0",
            volume_fraction=0.45,
            area_fraction=0.55,
            daughter_growth_rates={"volume_rate_pL_per_s": 0.05},
        )
        assert div_off2.executed is True and div_off2.event is not None
        assert div_off2.event.step_index == 4 and div_off2.event.time == 2.0e-3
        snap_off_pend = tmp_path / "snap_offgrid_pending_nometa"
        sess_off.save_snapshot(snap_off_pend)
        sess_off.advance_to(3.0e-3, observe=None)
        assert sess_off.step_index == 5 and sess_off.time == 3.0e-3
        w1_off = sess_off.division_history[0].split_work_pJ
        w2_off = sess_off.division_history[1].split_work_pJ
        assert w1_off > 0.0 and w2_off > 0.0

        rep_off = sess_off.export_replay_spec(exact_grid=True)
        event_grid.checked_grid(rep_off)
        st_off_live = sess_off._model.STATE_TYPE(*(np.asarray(v) for v in sess_off.checkpoint.state))
        from cells.execution.windows import WindowPolicy, iter_windows

        off_wins = list(iter_windows(rep_off, WindowPolicy(window_steps=16, row_checks="host")))
        st_off_rep = off_wins[-1].final.state
        assert off_wins[-1].final.step_index == 5
        for fname in type(st_off_live)._fields:
            assert (
                np.asarray(getattr(st_off_live, fname)).tobytes()
                == np.asarray(getattr(st_off_rep, fname)).tobytes()
            ), f"shifted-grid division offline replay byte mismatch in {fname}"
        sess_off.save_snapshot(snap_off)
        # Uniform end_time handling (0 dormant slots left): completes cleanly, explicit divide refused.
        assert sess_off.dormant_cell_ids == ()
        sess_off.set_division_thresholds(volume_pL=1e-9, auto_trigger=True)
        sess_off.advance_to(4e-3, observe="end")
        assert sess_off.status == "complete"
        with pytest.raises(ConfigError, match="live_session_division_at_end_time"):
            sess_off.divide_cell("cell_0")

    with LiveMotorSession.load_snapshot(snap_off) as rel_off:
        assert rel_off.step_index == 5 and rel_off.time == 3.0e-3
        assert [(e.step_index, e.time) for e in rel_off.division_history] == [
            (2, 1.0e-3),
            (4, 2.0e-3),
        ]
        assert [(h.step_index, h.time) for h in rel_off.growth_rate_history] == [
            (0, 0.0),
            (2, 1.0e-3),
            (3, 1.7e-3),
            (4, 2.0e-3),
        ]

    # Blocker 4 + Blocker 2 ('scheduled' across multiple sub-segments): pending-division snapshot
    # reloaded WITHOUT live_division_meta.json preserves exact Gen-2 split_work_pJ (w_pre taken
    # from pre-step checkpoint, not zeros) while auto_trigger collects all scheduled observations.
    (snap_off_pend / "live_division_meta.json").unlink()
    with LiveMotorSession.load_snapshot(snap_off_pend) as rel_pend:
        rel_pend.set_division_thresholds(volume_pL=1e9, auto_trigger=True)
        seg_pend_sched = rel_pend.advance_to(4.0e-3, observe="scheduled")
        assert seg_pend_sched.observations is not None
        assert seg_pend_sched.observations.times.tolist() == [3.0e-3, 4.0e-3]
        assert rel_pend.division_history[1].split_work_pJ == pytest.approx(
            w2_off, rel=0.0, abs=1e-15
        )
        w_pre_row, w_post_row = rel_pend._division_work_rows[2.0e-3]
        assert float(w_pre_row[0]) == pytest.approx(w1_off, rel=0.0, abs=1e-15)
        assert float(w_post_row[0]) == pytest.approx(w1_off + w2_off, rel=0.0, abs=1e-15)

    # Blocker 3: fail-closed live_division_meta.json validation rejects malformed JSON, non-dict,
    # bad schema/keys, bool-as-int, mismatched top-level step_index/time, bad work rows/positions,
    # and mismatched daughter IDs with ConfigError("live_session_invalid_snapshot_meta").
    from cells.records import io as records_io

    meta_file = snap_off / "live_division_meta.json"
    orig_meta_text = meta_file.read_text()

    def _mut(fn):
        doc = json.loads(orig_meta_text)
        fn(doc)
        return json.dumps(doc)

    saved_off_bundle = records_io.load_snapshot(snap_off)
    extra_bad_payloads = [
        "{not valid json",
        "[]",
        _mut(lambda d: d.__setitem__("schema_version", True)),
        _mut(lambda d: d.__setitem__("unknown_extra_key", 1)),
        _mut(lambda d: d.__setitem__("step_index", 999)),
        _mut(lambda d: d.__setitem__("step_index", True)),
        _mut(lambda d: d.__setitem__("time", 999.0)),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("step_index", 1)),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("step_index", True)),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("step_index", "two")),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("daughter_cell_id", "cell_99")),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("mother_position_m", [0.0, 0.0])),
        _mut(lambda d: d.__setitem__("division_work_rows", [{"time": 1e-3}])),
        _mut(
            lambda d: d.__setitem__(
                "division_work_rows",
                [{"time": 1e-3, "pre_pJ": [0.0], "post_pJ": [0.0]}],
            )
        ),
        orig_meta_text.replace('"time": 0.003', '"time": NaN'),
    ]
    with monkeypatch.context() as mp_meta:
        mp_meta.setattr(records_io, "load_snapshot", lambda _d: saved_off_bundle)
        for bad_payload in extra_bad_payloads:
            meta_file.write_text(bad_payload)
            with pytest.raises(ConfigError, match="live_session_invalid_snapshot_meta"):
                LiveMotorSession.load_snapshot(snap_off)

    meta_file.unlink()
    with LiveMotorSession.load_snapshot(snap_off) as rel_no_meta:
        assert [(e.step_index, e.time) for e in rel_no_meta.division_history] == [
            (2, 1.0e-3),
            (4, 2.0e-3),
        ]

    # Non-blocker (a): live_division=False tracks passed offline divisions in division_history
    # and write_relations consistently before and after save_snapshot/load_snapshot.
    import copy as _copy
    from cells.operators import moving_slot_division as msd_op_local

    raw_presc = _copy.deepcopy(raw_off)
    raw_presc["experiment"]["end_time"] = 2e-3
    raw_presc["experiment"]["observation_times"] = [0.0, 2e-3]
    raw_presc["experiment"][msd_op_local.EVENTS_KEY] = [
        dict(
            time=1e-3,
            mother="cell_0",
            daughter="cell_1",
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
        )
    ]
    spec_presc = parse_spec(raw_presc)
    snap_presc = tmp_path / "snap_prescribed"
    rel_presc = tmp_path / "rel_prescribed"
    with LiveMotorSession(spec_presc) as sess_presc:
        assert sess_presc.capabilities["division"] is False
        sess_presc.advance_to(2e-3, observe=None)
        assert sess_presc.active_cell_ids == ("cell_0", "cell_1")
        assert len(sess_presc.division_history) == 1
        assert sess_presc.division_history[0].step_index == 1
        sess_presc.write_relations(rel_presc)
        _, presc_tbls = rel.read(rel_presc, files=True)
        assert len(presc_tbls["events"]) == 1
        sess_presc.save_snapshot(snap_presc)
    with LiveMotorSession.load_snapshot(snap_presc) as restored_presc:
        assert len(restored_presc.division_history) == 1
        assert restored_presc.division_history[0].step_index == 1

    # Review Track 2 Finding 1: multi-interval auto_trigger propulsion aggregation & chronological
    # pose integration (GrandResistanceCoupling + 3D turning PropulsionMobilityCoupling) matches
    # interval-by-interval stepping identically with/without endpoint birth and intermediate birth,
    # with newborn pre-birth displacement == 0.0.
    def _f1_gr_factory(_cid, *, volume_pL, area_m2, length_m, rotor_ids, coupling_id, is_daughter):
        return _rod_prop(rotor_ids[0], float(length_m))

    with LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_f1_nodiv:
        s_f1_nodiv.set_division_thresholds(
            length_m=1e-3,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            propulsion_factory=_f1_gr_factory,
            auto_trigger=True,
        )
        seg_nodiv = s_f1_nodiv.advance_to(0.004, observe=None)
        st_nodiv = s_f1_nodiv.step_propulsion(seg_nodiv)
        mv0, _ = gr0.propulsion_mobility()
        exp_disp_4 = mv0 @ np.asarray([seg_nodiv.extents.delta_rotor_angle_rad[0]], dtype=np.float64)
        assert float(np.linalg.norm(exp_disp_4)) > 0.0
        np.testing.assert_allclose(
            seg_nodiv.propulsion["cell_0"].body_frame_integrated_displacement_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_nodiv["cell_0"].displacement_lab_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )

    with (
        LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_f1_one,
        LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_f1_two,
    ):
        for s_f1 in (s_f1_one, s_f1_two):
            s_f1.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                propulsion_factory=_f1_gr_factory,
                auto_trigger=True,
            )
        p0_start = np.asarray(s_f1_one.current_port_positions.positions_m["p_0"], dtype=np.float64)
        seg_div4 = s_f1_one.advance_to(0.004, observe=None)
        assert len(seg_div4.divisions) == 1 and seg_div4.divisions[0].executed is True
        st_div4 = s_f1_one.step_propulsion(seg_div4, positions={"cell_0": p0_start})
        pr_div4 = s_f1_one.propulsion_readout()
        for bid_eq in ("cell_0", "cell_1"):
            assert (
                st_div4[bid_eq].rotor_ids
                == st_div4[bid_eq].propulsion_state.rotor_ids
                == pr_div4[bid_eq].rotor_ids
            )
            np.testing.assert_allclose(
                st_div4[bid_eq].propulsion_state.linear_velocity_m_per_s,
                pr_div4[bid_eq].linear_velocity_m_per_s,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_div4[bid_eq].propulsion_state.angular_velocity_rad_per_s,
                pr_div4[bid_eq].angular_velocity_rad_per_s,
                rtol=1e-14,
                atol=1e-15,
            )
            assert st_div4[bid_eq].propulsion_state.total_viscous_power_pJ_s == pytest.approx(
                pr_div4[bid_eq].total_viscous_power_pJ_s, rel=1e-14, abs=1e-22
            )
        np.testing.assert_allclose(
            st_div4["cell_0"].propulsion_state.linear_velocity_m_per_s,
            st_div4["cell_1"].propulsion_state.linear_velocity_m_per_s,
            rtol=1e-10,
            atol=1e-18,
        )
        np.testing.assert_allclose(
            seg_div4.propulsion["cell_0"].body_frame_integrated_displacement_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].displacement_lab_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )
        assert np.array_equal(st_div4["cell_1"].displacement_lab_m, np.zeros(3))
        assert np.array_equal(
            st_div4["cell_1"].propulsion_state.body_frame_integrated_displacement_m, np.zeros(3)
        )

        seg_2a = s_f1_two.advance_to(0.002, observe=None)
        st_2a = s_f1_two.step_propulsion(seg_2a, positions={"cell_0": p0_start})
        seg_2b = s_f1_two.advance_to(0.004, observe=None)
        st_2b = s_f1_two.step_propulsion(
            seg_2b,
            positions={"cell_0": st_2a["cell_0"].position_m},
            orientations={"cell_0": st_2a["cell_0"].orientation},
        )
        np.testing.assert_allclose(
            seg_div4.propulsion["cell_0"].body_frame_integrated_displacement_m,
            seg_2a.propulsion["cell_0"].body_frame_integrated_displacement_m
            + seg_2b.propulsion["cell_0"].body_frame_integrated_displacement_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].displacement_lab_m,
            st_2a["cell_0"].displacement_lab_m + st_2b["cell_0"].displacement_lab_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].position_m, st_2b["cell_0"].position_m, rtol=1e-14, atol=1e-22
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].orientation, st_2b["cell_0"].orientation, rtol=1e-14, atol=1e-15
        )
        assert np.array_equal(st_2b["cell_1"].displacement_lab_m, np.zeros(3))
        np.testing.assert_allclose(
            st_div4["cell_1"].position_m, st_2b["cell_1"].position_m, rtol=1e-14, atol=1e-22
        )

    # Intermediate birth at t=0.004 inside advance_to(0.006) with 3D turning PropulsionMobilityCoupling.
    pm_init = PropulsionMobilityCoupling(
        rotor_ids=("r_0",),
        linear_m_per_rad=((1.0e-7,), (2.0e-8,), (5.0e-8,)),
        angular_per_rad=((0.2,), (0.3,), (0.1,)),
    )

    def _f1_pm_factory(_cid, *, volume_pL, area_m2, length_m, rotor_ids, coupling_id, is_daughter):
        sc = 1.4 if not is_daughter else 0.7
        return PropulsionMobilityCoupling(
            rotor_ids=(rotor_ids[0],),
            linear_m_per_rad=((sc * 1.0e-7,), (sc * 2.0e-8,), (sc * 5.0e-8,)),
            angular_per_rad=((sc * 0.2,), (sc * 0.3,), (sc * 0.1,)),
        )

    with (
        LiveMotorSession(spec, propulsion={"cell_0": pm_init}) as s_pm1,
        LiveMotorSession(spec, propulsion={"cell_0": pm_init}) as s_pm2,
    ):
        for s_pm in (s_pm1, s_pm2):
            s_pm.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                propulsion_factory=_f1_pm_factory,
                auto_trigger=True,
            )
        seg_pm6 = s_pm1.advance_to(0.006, observe=None)
        st_pm6 = s_pm1.step_propulsion(seg_pm6)
        sg_p1 = s_pm2.advance_to(0.002, observe=None)
        tp_p1 = s_pm2.step_propulsion(sg_p1)
        sg_p2 = s_pm2.advance_to(0.004, observe=None)
        tp_p2 = s_pm2.step_propulsion(
            sg_p2,
            positions={"cell_0": tp_p1["cell_0"].position_m},
            orientations={"cell_0": tp_p1["cell_0"].orientation},
        )
        # Newborn inherits mother's rotated orientation at birth while having 0.0 pre-birth travel.
        np.testing.assert_allclose(
            tp_p2["cell_1"].orientation, tp_p2["cell_0"].orientation, rtol=1e-14, atol=1e-15
        )
        sg_p3 = s_pm2.advance_to(0.006, observe=None)
        tp_p3 = s_pm2.step_propulsion(
            sg_p3,
            positions={
                "cell_0": tp_p2["cell_0"].position_m,
                "cell_1": tp_p2["cell_1"].position_m,
            },
            orientations={
                "cell_0": tp_p2["cell_0"].orientation,
                "cell_1": tp_p2["cell_1"].orientation,
            },
        )
        np.testing.assert_allclose(
            st_pm6["cell_0"].displacement_lab_m,
            tp_p1["cell_0"].displacement_lab_m
            + tp_p2["cell_0"].displacement_lab_m
            + tp_p3["cell_0"].displacement_lab_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_pm6["cell_0"].position_m, tp_p3["cell_0"].position_m, rtol=1e-14, atol=1e-22
        )
        np.testing.assert_allclose(
            st_pm6["cell_0"].orientation, tp_p3["cell_0"].orientation, rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            st_pm6["cell_1"].displacement_lab_m,
            tp_p3["cell_1"].displacement_lab_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_pm6["cell_1"].position_m, tp_p3["cell_1"].position_m, rtol=1e-14, atol=1e-22
        )
        np.testing.assert_allclose(
            st_pm6["cell_1"].orientation, tp_p3["cell_1"].orientation, rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            seg_pm6.propulsion["cell_1"].body_frame_integrated_displacement_m,
            sg_p3.propulsion["cell_1"].body_frame_integrated_displacement_m,
            rtol=1e-14,
            atol=1e-22,
        )
        assert np.array_equal(tp_p2["cell_1"].displacement_lab_m, np.zeros(3))

    # Review 3 Finding 1 regressions: equal (f=0.5) and unequal (f=0.35) interior splits with
    # pre-split z travel, both with and without explicit starting positions, preserve exact
    # volume-weighted midpoint, separation vector, orientation inheritance, and 0.0 newborn travel.
    p_mid_interior = np.array([1.0 * dx, 1.0 * dx, 0.5 * dx], dtype=np.float64)
    sep_req = 2.0e-6
    for f_split, sep_ax in ((0.5, (1.0, 0.0, 0.0)), (0.35, (0.0, 1.0, 0.0))):
        with LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_split:
            s_split.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=f_split,
                area_fraction=f_split,
                rotor_fraction=0.5,
                separation_axis=sep_ax,
                separation_m=sep_req,
                propulsion_factory=_f1_gr_factory,
                auto_trigger=True,
            )
            if sep_ax == (1.0, 0.0, 0.0):
                # Relocate to interior x=6 um at boundary t=2 ms, then swim & split at 4 ms.
                s_split.advance_to(0.002, observe=None)
                s_split.set_port_positions({"p_0": p_mid_interior})
                p_start_sp = p_mid_interior
            else:
                # y=6 um is already centered in [0, 12 um]; test full 0->4 ms pre-split travel.
                p_start_sp = np.asarray(
                    s_split.current_port_positions.positions_m["p_0"], dtype=np.float64
                )
            seg_sp = s_split.advance_to(0.004, observe=None)
            assert len(seg_sp.divisions) == 1 and seg_sp.divisions[0].executed
            st_no_p = s_split.step_propulsion(seg_sp)
            st_ex_p = s_split.step_propulsion(seg_sp, positions={"cell_0": p_start_sp})
            dz_pre = float(st_no_p["cell_0"].displacement_lab_m[2])
            assert abs(dz_pre) > 0.0
            sep_vec_exp = sep_req * np.asarray(sep_ax, dtype=np.float64)
            for st_res in (st_no_p, st_ex_p):
                xm_p = st_res["cell_0"].position_m
                xd_p = st_res["cell_1"].position_m
                com_p = f_split * xm_p + (1.0 - f_split) * xd_p
                np.testing.assert_allclose(
                    com_p,
                    p_start_sp + st_res["cell_0"].displacement_lab_m,
                    rtol=0.0,
                    atol=1e-18,
                )
                np.testing.assert_allclose(xd_p - xm_p, sep_vec_exp, rtol=0.0, atol=1e-18)
                assert xm_p[2] == pytest.approx(p_start_sp[2] + dz_pre, rel=0.0, abs=1e-18)
                assert xd_p[2] == pytest.approx(p_start_sp[2] + dz_pre, rel=0.0, abs=1e-18)
                assert np.array_equal(st_res["cell_1"].displacement_lab_m, np.zeros(3))
            np.testing.assert_allclose(
                st_no_p["cell_0"].position_m, st_ex_p["cell_0"].position_m, rtol=0.0, atol=1e-18
            )
            np.testing.assert_allclose(
                st_no_p["cell_1"].position_m, st_ex_p["cell_1"].position_m, rtol=0.0, atol=1e-18
            )

    # Review Track 2 Round 2 Blocker 1 + Review 3 Finding 2 + Review 4 Audit Blocker 2 regressions:
    # (a) real advance_to segments executed while propulsion=None record explicit empty propulsion
    #     intervals and yield 0.0 displacement & 0.0 rotation even after set_propulsion_couplings;
    #     direct legacy LiveSegmentResult without _propulsion_subsegments retains the fallback;
    # (b) mixed auto_trigger starting with propulsion=None where propulsion_factory attaches
    #     couplings at t=4 ms gives 0.0 pre-attachment displacement on 0->4 ms and identical
    #     1-call (0->6 ms) vs 2-call (0->4 ms + 4->6 ms) travel, position, and orientation.
    with LiveMotorSession(spec, propulsion=None) as s_late_prop:
        seg_late = s_late_prop.advance_to(0.002, observe=None)
        assert seg_late.propulsion is None
        s_late_prop.set_propulsion_couplings({"cell_0": pm_init})
        st_late = s_late_prop.step_propulsion(seg_late)
        pr_late = s_late_prop.propulsion_readout()
        assert np.array_equal(st_late["cell_0"].displacement_lab_m, np.zeros(3))
        assert np.array_equal(st_late["cell_0"].rotation_body_rad, np.zeros(3))
        assert np.array_equal(
            st_late["cell_0"].propulsion_state.body_frame_integrated_displacement_m, np.zeros(3)
        )
        np.testing.assert_allclose(
            st_late["cell_0"].propulsion_state.linear_velocity_m_per_s,
            pr_late["cell_0"].linear_velocity_m_per_s,
            rtol=1e-14,
            atol=1e-22,
        )
        # Direct legacy LiveSegmentResult without _propulsion_subsegments reproduces fallback.
        seg_legacy = dc_replace(seg_late, _propulsion_subsegments=None)
        seg_legacy_unowned = dc_replace(
            seg_late, _propulsion_subsegments=None, _session_token=None
        )
        st_legacy = s_late_prop.step_propulsion(seg_legacy)
        st_legacy_unowned = s_late_prop.step_propulsion(seg_legacy_unowned)
        mv_pm, mw_pm = pm_init.propulsion_mobility()
        dth_late = np.asarray([seg_late.extents.delta_rotor_angle_rad[0]], dtype=np.float64)
        exp_late_body = mv_pm @ dth_late
        exp_late_rot = mw_pm @ dth_late
        assert float(np.linalg.norm(exp_late_body)) > 0.0
        for st_chk in (st_legacy, st_legacy_unowned):
            np.testing.assert_allclose(
                st_chk["cell_0"].propulsion_state.body_frame_integrated_displacement_m,
                exp_late_body,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_chk["cell_0"].rotation_body_rad,
                exp_late_rot,
                rtol=1e-14,
                atol=1e-15,
            )
            assert float(np.linalg.norm(st_chk["cell_0"].displacement_lab_m)) > 0.0
        s_late_prop.advance_to(0.004, observe=None)
        st_late_replay = s_late_prop.step_propulsion(seg_late)
        assert np.array_equal(st_late_replay["cell_0"].displacement_lab_m, np.zeros(3))
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_late_prop.step_propulsion(seg_legacy_unowned)

    with (
        LiveMotorSession(spec, propulsion=None) as s_mix_one,
        LiveMotorSession(spec, propulsion=None) as s_mix_step,
    ):
        for s_mx in (s_mix_one, s_mix_step):
            s_mx.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                propulsion_factory=_f1_pm_factory,
                auto_trigger=True,
            )
        seg_mx6 = s_mix_one.advance_to(0.006, observe=None)
        st_mx6 = s_mix_one.step_propulsion(seg_mx6)
        # Step-by-step: stop at 4 ms, call step_propulsion (0.0 displacement), then 4->6 ms.
        seg_mx4 = s_mix_step.advance_to(0.004, observe=None)
        assert seg_mx4.propulsion is None and len(seg_mx4.divisions) == 1
        st_mx4 = s_mix_step.step_propulsion(seg_mx4)
        seg_mx_post = s_mix_step.advance_to(0.006, observe=None)
        st_mx_post = s_mix_step.step_propulsion(
            seg_mx_post,
            positions={k: v.position_m for k, v in st_mx4.items()},
            orientations={k: v.orientation for k, v in st_mx4.items()},
        )
        for bid_mx in ("cell_0", "cell_1"):
            assert np.array_equal(st_mx4[bid_mx].displacement_lab_m, np.zeros(3))
            assert np.array_equal(
                st_mx4[bid_mx].propulsion_state.body_frame_integrated_displacement_m, np.zeros(3)
            )
            np.testing.assert_allclose(
                st_mx6[bid_mx].displacement_lab_m,
                st_mx4[bid_mx].displacement_lab_m + st_mx_post[bid_mx].displacement_lab_m,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_mx6[bid_mx].position_m,
                st_mx_post[bid_mx].position_m,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_mx6[bid_mx].orientation,
                st_mx_post[bid_mx].orientation,
                rtol=1e-14,
                atol=1e-15,
            )
            np.testing.assert_allclose(
                seg_mx6.propulsion[bid_mx].body_frame_integrated_displacement_m,
                seg_mx_post.propulsion[bid_mx].body_frame_integrated_displacement_m,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                seg_mx6.propulsion[bid_mx].body_frame_mean_linear_velocity_m_per_s,
                st_mx6[bid_mx].propulsion_state.body_frame_mean_linear_velocity_m_per_s,
                rtol=1e-14,
                atol=1e-22,
            )

    # Review 4 Finding 4 (NumPy): repeated historical reads of the identical saved 0->4 ms
    # segment (before and after advancing to 6 ms) remain 0-ULP invariant across manual and
    # automatic division paths, both with propulsion attached only at division and with
    # pre-division propulsion, plus manual divide_cell -> set_propulsion_couplings and
    # fail-closed missing historical division/propulsion history.
    def _assert_identical_propulsion_steps(st_before, st_after):
        assert set(st_before.keys()) == set(st_after.keys())
        for bid_c in st_before:
            a, b = st_before[bid_c], st_after[bid_c]
            for fld in (
                "position_m",
                "raw_position_m",
                "orientation",
                "displacement_lab_m",
                "rotation_body_rad",
            ):
                assert np.array_equal(getattr(a, fld), getattr(b, fld))
            pa, pb = a.propulsion_state, b.propulsion_state
            assert pa.frame == pb.frame and pa.rotor_ids == pb.rotor_ids
            for fld in (
                "rotor_speed_rad_s",
                "linear_velocity_m_per_s",
                "angular_velocity_rad_per_s",
                "body_frame_integrated_displacement_m",
                "body_frame_integrated_rotation_rad",
                "body_frame_mean_linear_velocity_m_per_s",
                "body_frame_mean_angular_velocity_rad_per_s",
                "total_viscous_power_pJ_s",
            ):
                va, vb = getattr(pa, fld), getattr(pb, fld)
                if isinstance(va, np.ndarray):
                    assert np.array_equal(va, vb)
                else:
                    assert va == vb
            if a.mapping is None:
                assert b.mapping is None
            else:
                assert b.mapping is not None
                assert dict(a.mapping.positions_m) == dict(b.mapping.positions_m)
                assert np.array_equal(a.mapping.positions_array_m, b.mapping.positions_array_m)

    raw_r4 = _copy.deepcopy(raw)
    center_r4 = [float(dx), float(dx), float(0.5 * dx)]
    for op_r4 in raw_r4["model"]["operators"]:
        if op_r4["law"] == cfe_op.LAW_ID:
            for pt_r4 in op_r4["ports"]:
                pt_r4["initial_position_m"] = list(center_r4)
    for pid_r4 in raw_r4["experiment"][cfe_op.TRAJECTORIES_KEY]:
        raw_r4["experiment"][cfe_op.TRAJECTORIES_KEY][pid_r4] = [
            dict(time=0.0, position_m=list(center_r4))
        ]
    spec_r4 = parse_spec(raw_r4)

    with LiveMotorSession(spec_r4, propulsion=None) as s_r4_one:
        s_r4_one.set_division_thresholds(
            length_m=5.0e-6,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            separation_m=2.0e-6,
            propulsion_factory=_f1_gr_factory,
            auto_trigger=True,
        )
        seg_r4_6 = s_r4_one.advance_to(0.006, observe=None)
        st_r4_6 = s_r4_one.step_propulsion(seg_r4_6)

    for init_p_r4 in (None, {"cell_0": gr0}):
        for mode_r4 in ("manual", "auto"):
            with LiveMotorSession(spec_r4, propulsion=init_p_r4) as s_r4:
                s_r4.set_division_thresholds(
                    length_m=5.0e-6,
                    volume_fraction=0.5,
                    area_fraction=0.5,
                    rotor_fraction=0.5,
                    separation_axis=(1.0, 0.0, 0.0),
                    separation_m=2.0e-6,
                    propulsion_factory=_f1_gr_factory,
                    auto_trigger=(mode_r4 == "auto"),
                )
                seg_r4_4 = s_r4.advance_to(0.004, observe=None)
                if mode_r4 == "manual":
                    divs_r4 = s_r4.evaluate_division_triggers()
                    assert len(divs_r4) == 1 and divs_r4[0].executed is True
                st_r4_before = s_r4.step_propulsion(seg_r4_4)
                seg_r4_46 = s_r4.advance_to(0.006, observe=None)
                assert len(s_r4._boundary_snapshots) == 1
                st_r4_after = s_r4.step_propulsion(seg_r4_4)
                _assert_identical_propulsion_steps(st_r4_before, st_r4_after)
                x_sep_r4 = float(
                    st_r4_after["cell_1"].position_m[0] - st_r4_after["cell_0"].position_m[0]
                )
                assert x_sep_r4 == pytest.approx(2.0e-6, rel=0.0, abs=1e-18)
                if init_p_r4 is None:
                    st_r4_46 = s_r4.step_propulsion(
                        seg_r4_46,
                        positions={k: v.position_m for k, v in st_r4_after.items()},
                        orientations={k: v.orientation for k, v in st_r4_after.items()},
                    )
                    for bid_r4 in ("cell_0", "cell_1"):
                        ps_r4 = st_r4_after[bid_r4].propulsion_state
                        assert np.array_equal(st_r4_after[bid_r4].displacement_lab_m, np.zeros(3))
                        assert np.array_equal(
                            ps_r4.body_frame_integrated_displacement_m, np.zeros(3)
                        )
                        np.testing.assert_allclose(
                            st_r4_6[bid_r4].displacement_lab_m,
                            st_r4_after[bid_r4].displacement_lab_m
                            + st_r4_46[bid_r4].displacement_lab_m,
                            rtol=1e-14,
                            atol=1e-22,
                        )
                        np.testing.assert_allclose(
                            st_r4_6[bid_r4].position_m,
                            st_r4_46[bid_r4].position_m,
                            rtol=1e-14,
                            atol=1e-22,
                        )
                        np.testing.assert_allclose(
                            st_r4_6[bid_r4].orientation,
                            st_r4_46[bid_r4].orientation,
                            rtol=1e-14,
                            atol=1e-15,
                        )
                else:
                    assert float(np.linalg.norm(st_r4_after["cell_0"].displacement_lab_m)) > 0.0
                    assert np.array_equal(st_r4_after["cell_1"].displacement_lab_m, np.zeros(3))
                    np.testing.assert_allclose(
                        st_r4_after["cell_0"].orientation,
                        st_r4_after["cell_1"].orientation,
                        rtol=0.0,
                        atol=1e-15,
                    )

    # Manual divide_cell followed by separate set_propulsion_couplings at 4 ms + earlier
    # non-dividing 0->2 ms historical read returning {} + reload refusal.
    snap_r4_pend = tmp_path / "snap_r4_manual_4ms"
    with LiveMotorSession(spec_r4, propulsion=None) as s_r4_sep:
        seg_sep_2 = s_r4_sep.advance_to(0.002, observe=None)
        seg_sep_4 = s_r4_sep.advance_to(0.004, observe=None)
        div_sep = s_r4_sep.divide_cell(
            "cell_0",
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            separation_m=2.0e-6,
        )
        assert div_sep.executed is True
        s_r4_sep.set_propulsion_couplings(
            {
                "cell_0": _f1_pm_factory(
                    "cell_0",
                    volume_pL=0.0,
                    area_m2=0.0,
                    length_m=0.0,
                    rotor_ids=("r_0",),
                    coupling_id=None,
                    is_daughter=False,
                ),
                "cell_1": _f1_pm_factory(
                    "cell_1",
                    volume_pL=0.0,
                    area_m2=0.0,
                    length_m=0.0,
                    rotor_ids=("r_1",),
                    coupling_id=None,
                    is_daughter=True,
                ),
            }
        )
        prop_r4_sep = dict(s_r4_sep.propulsion_couplings)
        assert s_r4_sep.step_propulsion(seg_sep_2) == {}
        st_sep_before = s_r4_sep.step_propulsion(seg_sep_4)
        s_r4_sep.save_snapshot(snap_r4_pend)
        s_r4_sep.advance_to(0.006, observe=None)
        st_sep_after = s_r4_sep.step_propulsion(seg_sep_4)
        assert s_r4_sep.step_propulsion(seg_sep_2) == {}
        _assert_identical_propulsion_steps(st_sep_before, st_sep_after)
        assert np.array_equal(st_sep_after["cell_0"].displacement_lab_m, np.zeros(3))
        assert float(
            st_sep_after["cell_1"].position_m[0] - st_sep_after["cell_0"].position_m[0]
        ) == pytest.approx(2.0e-6, rel=0.0, abs=1e-18)

    with LiveMotorSession.load_snapshot(snap_r4_pend, propulsion=prop_r4_sep) as s_r4_rel:
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_r4_rel.step_propulsion(seg_sep_4)
        seg_rel_6 = s_r4_rel.advance_to(0.006, observe=None)
        st_rel_6 = s_r4_rel.step_propulsion(seg_rel_6)
        assert set(st_rel_6.keys()) == {"cell_0", "cell_1"}
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_r4_rel.step_propulsion(seg_sep_4)

    # Review 4 Audit Blockers 1-3 + Finding 4 regressions:
    # (1) Non-dividing late propulsion attachment at 4 ms: auto_trigger=False (1-step 0->4->6),
    #     auto_trigger=True (0 divisions), and 2-step 0->2->4->6 all give 0.0 nm on 0->4 ms and
    #     identical 0->6 ms travel, with sparse O(1) _boundary_snapshots.
    nd_totals: list[np.ndarray] = []
    for nd_mode in ("manual_1step", "auto_nodiv", "manual_2step"):
        with LiveMotorSession(spec_r4, propulsion=None) as s_nd:
            if nd_mode == "auto_nodiv":
                s_nd.set_division_thresholds(length_m=1.0, auto_trigger=True)
            if nd_mode == "manual_2step":
                seg_nd2 = s_nd.advance_to(0.002, observe=None)
            else:
                seg_nd2 = None
            seg_nd4 = s_nd.advance_to(0.004, observe=None)
            assert len(s_nd._boundary_snapshots) == 0
            s_nd.set_propulsion_couplings({"cell_0": gr0})
            assert len(s_nd._boundary_snapshots) == 1
            st_nd4_b = s_nd.step_propulsion(seg_nd4)
            assert np.array_equal(st_nd4_b["cell_0"].displacement_lab_m, np.zeros(3))
            assert np.array_equal(st_nd4_b["cell_0"].rotation_body_rad, np.zeros(3))
            if seg_nd2 is not None:
                assert s_nd.step_propulsion(seg_nd2) == {}
            seg_nd6 = s_nd.advance_to(0.006, observe=None)
            assert len(s_nd._boundary_snapshots) == 1
            st_nd4_a = s_nd.step_propulsion(seg_nd4)
            _assert_identical_propulsion_steps(st_nd4_b, st_nd4_a)
            st_nd6 = s_nd.step_propulsion(
                seg_nd6,
                positions={"cell_0": st_nd4_a["cell_0"].position_m},
                orientations={"cell_0": st_nd4_a["cell_0"].orientation},
            )
            assert float(np.linalg.norm(st_nd6["cell_0"].displacement_lab_m)) > 0.0
            nd_totals.append(
                st_nd4_a["cell_0"].displacement_lab_m + st_nd6["cell_0"].displacement_lab_m
            )
    np.testing.assert_allclose(nd_totals[0], nd_totals[1], rtol=0.0, atol=1e-22)
    np.testing.assert_allclose(nd_totals[0], nd_totals[2], rtol=0.0, atol=1e-22)

    # (2) Post-load_snapshot & cross-session non-dividing detach fail-closed (Blocker 3)
    #     + historical BodyPropulsionStep.mapping invariance after later port moves (Finding 4).
    snap_nd_det = tmp_path / "snap_r4_nondiv_detach"
    with (
        LiveMotorSession(spec_r4, propulsion={"cell_0": pm_init}) as s_det_a,
        LiveMotorSession(spec_r4, propulsion={"cell_0": pm_init}) as s_det_b,
    ):
        seg_det2 = s_det_a.advance_to(0.002, observe=None)
        st_det2_active = s_det_a.step_propulsion(seg_det2)
        s_det_a.set_propulsion_couplings({})
        assert s_det_a.step_propulsion(seg_det2) == {}
        s_det_a.advance_to(0.004, observe=None)
        assert s_det_a.step_propulsion(seg_det2) == {}
        s_det_a.save_snapshot(snap_nd_det)

        seg_b2 = s_det_b.advance_to(0.002, observe=None)
        st_b2_before = s_det_b.step_propulsion(seg_b2)
        s_det_b.advance_to(0.004, observe=None)
        s_det_b.set_port_positions({"p_1": (9.5e-6, 7.5e-6, 3.0e-6)})
        st_b2_after = s_det_b.step_propulsion(seg_b2)
        # Future port move of p_1 at 4 ms must not leak into seg_b2's mapping at 2 ms.
        _assert_identical_propulsion_steps(st_b2_before, st_b2_after)
        assert st_b2_after["cell_0"].mapping is not None
        assert st_b2_after["cell_0"].mapping.positions_m["p_1"] == tuple(center_r4)
        # Cross-session read of non-dividing seg_det2 fails closed.
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_det_b.step_propulsion(seg_det2)
        assert float(np.linalg.norm(st_det2_active["cell_0"].displacement_lab_m)) > 0.0

    with LiveMotorSession.load_snapshot(snap_nd_det, propulsion=None) as s_det_rel:
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_det_rel.step_propulsion(seg_det2)

    # (3) Sparse O(1) _boundary_snapshots across 200 steady non-dividing steps (Blocker 1).
    raw_sparse = _copy.deepcopy(raw_off)
    raw_sparse["execution"]["dt"] = 1e-4
    raw_sparse["execution"]["max_steps"] = 250
    raw_sparse["experiment"]["end_time"] = 0.022
    raw_sparse["experiment"]["observation_times"] = [0.0, 0.022]
    spec_sparse = parse_spec(raw_sparse)
    with LiveMotorSession(spec_sparse, propulsion={"cell_0": pm_init}) as s_sparse:
        s_sparse.set_division_thresholds(volume_pL=1e9, auto_trigger=True)
        for k_sp in range(1, 201):
            s_sparse.advance_to(k_sp * 1e-4, observe=None)
        assert len(s_sparse._boundary_snapshots) == 0
        assert len(s_sparse._boundary_times) == 0

    # Review Track 2 Finding 5: prescribed 2-event asymmetric divisions (2 ms, 4 ms) produce
    # identical division_history[*].split_work_pJ and division_records.npz regardless of caller
    # advance_to boundaries (6 ms vs 4 ms+6 ms vs 2 ms+4 ms+6 ms) and across snapshot/restart.
    raw_f5 = _copy.deepcopy(raw_off)
    raw_f5["experiment"]["end_time"] = 6e-3
    raw_f5["experiment"]["observation_times"] = [0.0, 2e-3, 4e-3, 6e-3]
    raw_f5["experiment"][msd_op_local.EVENTS_KEY] = [
        dict(
            time=2e-3,
            mother="cell_0",
            daughter="cell_1",
            volume_fraction=0.45,
            area_fraction=0.55,
            rotor_fraction=0.5,
        ),
        dict(
            time=4e-3,
            mother="cell_0",
            daughter="cell_2",
            volume_fraction=0.45,
            area_fraction=0.55,
            rotor_fraction=0.5,
        ),
    ]
    spec_f5 = parse_spec(raw_f5)
    with LiveMotorSession(spec_f5) as s5_one:
        seg5_one = s5_one.advance_to(6e-3, observe="all")
        assert seg5_one.observations is not None
        assert seg5_one.observations.times.tolist() == [0.0, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3]
        w5_one = [ev.split_work_pJ for ev in s5_one.division_history]
        s5_one.write_relations(tmp_path / "rel_f5_one")
    with LiveMotorSession(spec_f5) as s5_split:
        s5_split.advance_to(4e-3, observe=None)
        s5_split.save_snapshot(tmp_path / "snap_f5_4ms")
        s5_split.advance_to(6e-3, observe=None)
        w5_split = [ev.split_work_pJ for ev in s5_split.division_history]
        s5_split.write_relations(tmp_path / "rel_f5_split")
    with LiveMotorSession.load_snapshot(tmp_path / "snap_f5_4ms") as s5_res_meta:
        s5_res_meta.advance_to(6e-3, observe=None)
        w5_res_meta = [ev.split_work_pJ for ev in s5_res_meta.division_history]
        s5_res_meta.write_relations(tmp_path / "rel_f5_res_meta")
    (tmp_path / "snap_f5_4ms" / "live_division_meta.json").unlink()
    with LiveMotorSession.load_snapshot(tmp_path / "snap_f5_4ms") as s5_res_nometa:
        s5_res_nometa.advance_to(6e-3, observe=None)
        w5_res_nometa = [ev.split_work_pJ for ev in s5_res_nometa.division_history]
        s5_res_nometa.write_relations(tmp_path / "rel_f5_res_nometa")
    assert len(w5_one) == 2 and w5_one[0] > 0.0 and w5_one[1] > 0.0
    assert w5_one == w5_split == w5_res_meta == w5_res_nometa
    with np.load(tmp_path / "rel_f5_one" / "division_records.npz") as z5_one:
        t5_ref = z5_one["times"].copy()
        w5_ref = z5_one["division_split_work_pJ"].copy()
    for rel_sub in ("rel_f5_split", "rel_f5_res_meta", "rel_f5_res_nometa"):
        with np.load(tmp_path / rel_sub / "division_records.npz") as z5_cmp:
            assert np.array_equal(z5_cmp["times"], t5_ref)
            assert np.array_equal(z5_cmp["division_split_work_pJ"], w5_ref)
    i2 = int(np.searchsorted(t5_ref, 2e-3, side="left"))
    i4 = int(np.searchsorted(t5_ref, 4e-3, side="left"))
    assert float(w5_ref[i2 + 1, 0] - w5_ref[i2, 0]) == pytest.approx(w5_one[0], rel=0.0, abs=1e-15)
    assert float(w5_ref[i4 + 1, 0] - w5_ref[i4, 0]) == pytest.approx(w5_one[1], rel=0.0, abs=1e-15)

    # Review Track 2 Finding 4 live pre-commit guard: 0.004 pL rod (R = 0.75 um) with 25/75 split
    # raises ConfigError("live_session_rod_below_sphere_minimum") with atomic rollback across
    # divide_cell, evaluate_division_triggers, and auto_trigger, while exact sphere passes.
    r_f4 = 0.75e-6
    v_f4_pL = 0.004
    v_sph_f4_pL = (4.0 / 3.0) * math.pi * (r_f4**3) * 1e15
    raw_f4 = _copy.deepcopy(raw_off)
    for c_d in raw_f4["model"]["cells"]:
        sc_v = v_f4_pL / c_d["volume_pL"]
        c_d["volume_pL"] = v_f4_pL
        for s_k in c_d["initial_amount_fmol"]:
            c_d["initial_amount_fmol"][s_k] *= sc_v
        c_d["fixed_charge_equivalent_fmol"] = (c_d["initial_charge_C"] / CHARGE_PER_FMOL) - (
            c_d["initial_amount_fmol"]["K"] - c_d["initial_amount_fmol"]["Cl"]
        )
    for op in raw_f4["model"]["operators"]:
        if op["law"] == cg_op.LAW_ID:
            for c_decl in op["cells"]:
                c_decl["area_coupling"] = cg_op.AREA_COUPLING_ROD
                c_decl["radius_m"] = r_f4
    spec_f4 = parse_spec(raw_f4)
    with LiveMotorSession(spec_f4) as s_f4:
        s_f4.advance_to(1e-3, observe=None)
        for bad_f in (0.25, 0.75):
            with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
                s_f4.divide_cell("cell_0", volume_fraction=bad_f)
            assert s_f4.division_history == () and s_f4.active_cell_ids == ("cell_0",)
        s_f4.set_division_thresholds(volume_pL=0.003, volume_fraction=0.25, auto_trigger=True)
        with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
            s_f4.evaluate_division_triggers()
        assert s_f4.division_history == () and s_f4.active_cell_ids == ("cell_0",)
        with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
            s_f4.advance_to(2e-3, observe=None)
        assert s_f4.time == 1e-3 and s_f4.step_index == 1 and s_f4.division_history == ()
        s_f4.clear_division_thresholds()
        for sub_tol in (1e-12, 5e-13, 1e-14):
            f_sub_sph = (v_sph_f4_pL * (1.0 - sub_tol)) / v_f4_pL
            with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
                s_f4.divide_cell("cell_0", volume_fraction=f_sub_sph)
            assert s_f4.division_history == () and s_f4.active_cell_ids == ("cell_0",)
        f_sph_exact = v_sph_f4_pL / v_f4_pL
        res_sph = s_f4.divide_cell("cell_0", volume_fraction=f_sph_exact)
        assert res_sph.executed is True
        s_f4.advance_to(2e-3, observe=None)
        assert s_f4.active_cell_ids == ("cell_0", "cell_1")


def test_live_motor_session_exact_motor_timing_fixed_field_clock(tmp_path, monkeypatch):
    """Change 1 (exact motor timing with a fixed field clock, Tier 1 host-fast < 3s):
    Part A (moving-swimmer regression, dt=195.3125 us, K_exch=2, 2 coupled rotors + GrandResistanceCoupling):
      - complete 48.828125 us reversal (+1 -> -1 -> +1) strictly inside one 195.3125 us field step;
      - simultaneous multi-motor switches & multiple reversals inside a single field step;
      - exact-boundary switch + live port move on original exchange date 2*dt;
      - single-counting of motion (propulsion + shaft angle), drag heat, work, and pending signed
        field transfers; zero conservation residuals;
      - mid-step port-move atomic refusal + rollback;
      - mid-step (48.83 us) & on-grid (390.625 us) save_snapshot/load_snapshot 0-ULP parity;
      - export_replay_spec(exact_grid=False & True) -> run_windowed 0-ULP parity.
      (Compiled jit=True + DeviceRowChecks compile_count/row_checks_compile_count == 1 and
      host == DeviceRowChecks 0-ULP parity are verified in test_rotary_load_restart_part2.py
      and part3.py.)
    Part B (fast eager jit=False):
      - all 6 dormant-port continuum_field_exchange@1 variants under split field steps +
        moving_slot_division.apply_division_event mid-step guard;
      - growth + moving_slot_division@1 manual & auto_trigger beside off-grid motor splits;
      - K_exch=1 consecutive live port moves & prescribed trajectory mode after off-grid splits."""
    import numpy as np

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError, parse_spec
    from cells.execution import runner
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.schedule import control_values
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.kinds import passive_routes, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import clock_instants
    from cells.numerics import surface_imex as imex
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import moving_slot_division as msd_op
    from cells.registry.models import get_model

    # Pure-NumPy (xp=np) step driver for jit=False Tier-1 execution (zero jax.disable_jit overhead;
    # compiled XLA jit=True + DeviceRowChecks parity is verified in test_rotary_load_restart_part2/3).
    def _np_discrete_rollout(state0, steps, controls, parameters, _active, checked_step):
        model = checked_step.__self__
        p = type(parameters)(*(np.asarray(v) for v in parameters))
        st = type(state0)(*(np.asarray(v) for v in state0))
        steps_np = np.asarray(steps, dtype=np.float64)
        ctrl_np = type(controls)(*(np.asarray(v) for v in controls))
        idle = tuple(op for op in model.operators if op.statically_idle(p))
        active_ops = tuple(op for op in model.operators if op not in idle)
        splits = tuple(op for op in model.splits if op in active_ops)
        rows = []
        valids = []
        for k in range(len(steps_np)):
            dt_k = float(steps_np[k])
            ctrl_k = type(ctrl_np)(*(v[k] for v in ctrl_np))
            cur = st
            ok = True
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

    monkeypatch.setattr(runner, "_discrete_rollout", _np_discrete_rollout)

    def _same_state(a, b) -> bool:
        return all(
            np.array_equal(np.asarray(x), np.asarray(y))
            for x, y in zip(a, b, strict=True)
        )

    dt = 195.3125e-6  # 1/5120 s (195.3125 us)
    dt_q = 48.828125e-6  # 1/20480 s (48.828125 us = dt / 4)

    # ------------------------------------------------------------------ Part A: Compiled swimmer
    # Construct a 2-rotor coupled helical swimmer with SPD GrandResistanceCoupling.
    r_grand = np.zeros((8, 8), dtype=np.float64)
    r_grand[:6, :6] = np.diag([2.0e-8, 2.4e-8, 2.4e-8, 2.5e-20, 3.2e-20, 3.2e-20])
    r_grand[0, 6:8] = [-4.0e-16, -4.0e-16]
    r_grand[6:8, 0] = [-4.0e-16, -4.0e-16]
    r_grand[3, 6:8] = [1.5e-22, 1.5e-22]
    r_grand[6:8, 3] = [1.5e-22, 1.5e-22]
    r_grand[5, 6:8] = [1.0e-23, -1.0e-23]
    r_grand[6:8, 5] = [1.0e-23, -1.0e-23]
    r_grand[6:8, 6:8] = np.array([[2.0e-22, 1.0e-24], [1.0e-24, 2.0e-22]], dtype=np.float64)
    gr2 = GrandResistanceCoupling(rotor_ids=("r0", "r1"), matrix_si=r_grand, coupling_id="g2")
    r_eff2 = gr2.effective_shaft_resistance_pN_nm_s_per_rad()

    v_cell, v_bath, v_vox = 1.0, 1e6, 1e-3
    area, cap, v_m0 = 5e-10, 5e-12, -0.060
    valences = dict(Na=1, K=1, Cl=-1, H=1, S=0)
    cell_conc = dict(Na=10.0, K=140.0, Cl=150.0, H=1e-4, S=0.5)
    bath_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=1e-3, S=2.0)
    port_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=1e-4, S=1.25)  # matches linear gradient at x=0.5e-6
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)
    zero_perm = {s: 0.0 for s in valences}
    bath_perm = {**zero_perm, "K": 1e-10}

    def _swimmer_raw(*, k_exch: int = 2, end_steps: int = 4, jit: bool = True, waypoints=None):
        raw = {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": 310.15,
                "standard_concentration_mM": 1000.0,
                "species": [
                    dict(id="Na", valence=1, standard_mu_RT=0.0),
                    dict(id="K", valence=1, standard_mu_RT=0.0),
                    dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                    dict(id="H", valence=1, standard_mu_RT=0.0),
                    dict(id="S", valence=0, standard_mu_RT=0.0),
                ],
                "cells": [
                    {
                        "id": "cell_0",
                        "volume_pL": v_cell,
                        "initial_amount_fmol": {s: cell_conc[s] * v_cell for s in valences},
                        "fixed_charge_equivalent_fmol": fixed_cell,
                        "initial_charge_C": cap * v_m0,
                    }
                ],
                "extracellular": [
                    {
                        "id": "bath",
                        "volume_pL": v_bath,
                        "initial_amount_fmol": {s: bath_conc[s] * v_bath for s in valences},
                        "fixed_charge_equivalent_fmol": fixed_bath,
                        "initial_charge_C": 0.0,
                        "reservoir": True,
                        "boundary_potential_V": 0.0,
                    },
                    {
                        "id": "port_0",
                        "volume_pL": v_vox,
                        "initial_amount_fmol": {s: port_conc[s] * v_vox for s in valences},
                        "fixed_charge_equivalent_fmol": fixed_port,
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    },
                ],
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                },
                "membranes": [
                    {
                        "id": "membrane_0",
                        "inside": "cell_0",
                        "outside": "bath",
                        "area_m2": area,
                        "capacitance_F": cap,
                        "permeability_m_per_s": bath_perm,
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                    {
                        "id": "membrane_port",
                        "inside": "cell_0",
                        "outside": "port_0",
                        "area_m2": area,
                        "capacitance_F": cap,
                        "permeability_m_per_s": zero_perm,
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                ],
                "channels": [],
                "junctions": [],
                "faces": [],
                "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
                passive_routes.MODEL_KEY: [
                    {
                        "id": "s_field_perm",
                        "patch": "membrane_port",
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "S",
                        "permeability_m_per_s": 5e-7,
                    }
                ],
                transporter.MODEL_KEY: {
                    "populations": [
                        {
                            "id": f"m{i}",
                            "host": "membrane_0",
                            "law": ion_rotary_serial.DECLARED_ID,
                            "orientation": {"N": "a"},
                            "capacity_fmol_s": 1e-5,
                            "roles": {"ion": "H"},
                            "parameters": {
                                "steps_per_turn": 10,
                                "intermediate_energy_kT": 1.5,
                                "inhibition_k_mM": 1e-3,
                            },
                            "held_rows": [],
                            "one_way": True,
                        }
                        for i in range(2)
                    ],
                    "rotors": [
                        {
                            "id": f"r{i}",
                            "host": "membrane_0",
                            "count": 1,
                            "drag": {"value": float(r_eff2[i, i]), "per": "rad_per_s"},
                            "turned_by": f"m{i}",
                            "external_source": f"load_{i}",
                        }
                        for i in range(2)
                    ],
                    transporter.ROTOR_COUPLINGS_KEY: [
                        {
                            "id": "g2",
                            "rotors": ["r0", "r1"],
                            "resistance": {"per": "rad_per_s", "matrix": r_eff2.tolist()},
                        }
                    ],
                },
            },
            "experiment": {
                "end_time": float(end_steps) * dt,
                "observation_times": [0.0, float(end_steps) * dt],
                "membrane_controls": [
                    {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]},
                    {"membrane_id": "membrane_port", "schedule": [{"time": 0.0, "availability": 1.0}]},
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
                "transporter_controls": [
                    {"transporter_id": f"m{i}", "schedule": [{"time": 0.0, "availability": 1.0}]}
                    for i in range(2)
                ],
            },
            "execution": {
                "dt": dt,
                "max_steps": 32,
                "solver": imex.ARS222_ID,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "backend": "cpu",
                "capacity": 1,
                "extracellular_capacity": 2,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": jit,
                "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
            },
        }
        raw = cs.frozen_definition(raw)
        raw["model"]["operators"].append(
            {
                "law": cfe.LAW_ID,
                "grid": {
                    "shape": [3, 2, 1],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [1e-6, 1e-6, 1e-6],
                    "boundaries": {
                        "x_low": {"kind": "neumann"},
                        "x_high": {"kind": "neumann"},
                        "y_low": {"kind": "neumann"},
                        "y_high": {"kind": "neumann"},
                        "z_low": {"kind": "neumann"},
                        "z_high": {"kind": "neumann"},
                    },
                },
                "species": [
                    {
                        "id": "S",
                        "diffusivity_m2_per_s": 1e-10,
                        "initial": {
                            "form": "linear_gradient",
                            "base_mM": 1.0,
                            "gradient_mM_per_m": [5e5, 0.0, 0.0],
                        },
                        "catalogue": None,
                        "evidence": None,
                    }
                ],
                "ports": [
                    {
                        "id": "p0",
                        "outside_node": "port_0",
                        "footprint": {"law": "trilinear"},
                        "exchange_interval_steps": k_exch,
                        "initial_position_m": [0.5e-6, 0.5e-6, 0.5e-6],
                    }
                ],
            }
        )
        raw["experiment"][cfe.TRAJECTORIES_KEY] = {
            "p0": (
                waypoints
                if waypoints is not None
                else [{"time": 0.0, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]}]
            )
        }
        return raw

    spec_swim = parse_spec(_swimmer_raw(k_exch=2, end_steps=4, jit=False))
    policy_host = WindowPolicy(window_steps=16, row_checks="host")
    snap_mid_dir = tmp_path / "snap_swimmer_mid"
    snap_grid_dir = tmp_path / "snap_swimmer_grid"

    pos_cur = np.array([0.5e-6, 0.5e-6, 0.5e-6], dtype=np.float64)
    q_cur = np.eye(3, dtype=np.float64)

    with LiveMotorSession(
        spec_swim,
        policy=policy_host,
        live_ports=True,
        propulsion={"swimmer": gr2},
    ) as sess:
        assert sess.fixed_dt_operators == ()
        assert sess.field_step_count == 0 and sess.field_substep_elapsed_s == 0.0
        st0 = sess.checkpoint.state
        grid0 = np.asarray(st0.field_amount_fmol).copy()
        segs = []

        # Step 0 [0, 195.3125 us]: complete 48.828125 us reversal (+1 -> -1 -> +1) strictly inside step 0!
        seg1 = sess.advance_to(dt_q, observe="end")
        segs.append(seg1)
        assert sess.field_step_count == 0 and sess.field_substep_elapsed_s == dt_q
        assert np.array_equal(np.asarray(sess.checkpoint.state.field_amount_fmol), grid0)
        assert float(sess.checkpoint.state.field_diff_dissipated_energy_pJ[0]) == 0.0
        assert float(sess.checkpoint.state.field_interval_uptake_fmol[0, 0]) > 0.0

        # Mid-step port update & combined set_controls MUST refuse atomically with full rollback!
        ctrl_before_fail = sess.current_controls
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess.set_port_positions({"p0": (1.0e-6, 0.5e-6, 0.5e-6)})
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess.set_controls(
                directions={"r1": -1},
                port_positions={"p0": (1.0e-6, 0.5e-6, 0.5e-6)},
            )
        assert sess.current_controls == ctrl_before_fail

        # Save mid-step snapshot at 48.828125 us (before flipping r0)!
        sess.save_snapshot(snap_mid_dir)

        sess.set_rotor_controls(directions={"r0": -1})
        seg2 = sess.advance_to(2.0 * dt_q, observe="end")  # 97.65625 us: end of 48.83 us reversal
        segs.append(seg2)
        assert sess.field_step_count == 0 and sess.field_substep_elapsed_s == 2.0 * dt_q
        # Complete reversal inside step 0 changed sign of r0 shaft displacement!
        dth1 = np.asarray(seg1.extents.delta_rotor_angle_rad)
        dth2 = np.asarray(seg2.extents.delta_rotor_angle_rad)
        assert float(dth1[0]) != 0.0 and float(dth1[0] * dth2[0]) < 0.0
        assert float(dth1[1] * dth2[1]) > 0.0  # r1 kept spinning in +1 direction

        sess.set_rotor_controls(directions={"r0": +1})
        seg3 = sess.advance_to(dt, observe="end")  # 195.3125 us: field_step_count == 1 (non-exchange)
        segs.append(seg3)
        assert sess.field_step_count == 1 and sess.field_substep_elapsed_s == 0.0
        assert np.array_equal(np.asarray(sess.checkpoint.state.field_amount_fmol), grid0)
        assert float(sess.checkpoint.state.field_diff_dissipated_energy_pJ[0]) == 0.0
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess.set_port_positions({"p0": (1.0e-6, 0.5e-6, 0.5e-6)})

        # Step 1 [195.3125 us, 390.625 us]: simultaneous r0+r1 switch & multiple reversals in one step!
        seg4 = sess.advance_to(dt + dt_q, observe="end")
        segs.append(seg4)
        sess.set_rotor_controls(directions={"r0": -1, "r1": -1})  # simultaneous switch
        seg5 = sess.advance_to(dt + 2.0 * dt_q, observe="end")
        segs.append(seg5)
        sess.set_rotor_controls(directions={"r1": +1})
        seg6 = sess.advance_to(dt + 3.0 * dt_q, observe="end")
        segs.append(seg6)
        sess.set_rotor_controls(directions={"r0": +1})
        seg7 = sess.advance_to(2.0 * dt, observe="end")  # 390.625 us: exchange boundary K_exch == 2!
        segs.append(seg7)
        assert sess.field_step_count == 2 and sess.field_substep_elapsed_s == 0.0
        assert float(sess.checkpoint.state.field_diff_dissipated_energy_pJ[0]) > 0.0
        assert float(sess.checkpoint.state.field_last_interval_uptake_fmol[0, 0]) > 0.0
        assert float(sess.checkpoint.state.field_interval_uptake_fmol[0, 0]) == 0.0
        assert not np.array_equal(np.asarray(sess.checkpoint.state.field_amount_fmol), grid0)

        # Integrate rigid-body pose across the 7 sub-segments before moving port on exchange date!
        for sg in segs:
            ps = sess.step_propulsion(sg, positions={"swimmer": pos_cur}, orientations={"swimmer": q_cur})
            pos_cur = np.asarray(ps["swimmer"].position_m, dtype=np.float64)
            q_cur = np.asarray(ps["swimmer"].orientation, dtype=np.float64)

        # Save on-grid snapshot at 390.625 us (before exact-boundary control & port update)!
        sess.save_snapshot(snap_grid_dir)

        # Exact-boundary motor switch + port move at t = 2*dt (390.625 us):
        moved_pos = (1.5e-6, 0.75e-6, 0.5e-6)
        upd = sess.set_controls(
            directions={"r0": -1},
            port_positions={"p0": moved_pos},
        )
        assert upd.ports is not None and upd.ports.step_index == 2

        # Step 2..3 [390.625 us, 781.25 us] with one more off-grid split at 2.75 * dt:
        seg8 = sess.advance_to(2.0 * dt + 3.0 * dt_q, observe="end")
        segs.append(seg8)
        sess.set_rotor_controls(directions={"r0": +1})
        seg9 = sess.advance_to(4.0 * dt, observe="end")
        segs.append(seg9)

        assert sess.field_step_count == 4 and sess.field_substep_elapsed_s == 0.0

        end_live = sess.checkpoint.state
        # Exact telescoping single-counting of shaft angle across all 9 split sub-segments!
        sum_dtheta = sum(np.asarray(sg.extents.delta_rotor_angle_rad) for sg in segs)
        np.testing.assert_allclose(
            sum_dtheta,
            np.asarray(end_live.rotor_angle_rad) - np.asarray(st0.rotor_angle_rad),
            rtol=1e-14,
            atol=1e-15,
        )
        # Single-counting of propulsion, drag heat, work & conservation ledgers:
        m_swim = get_model(spec_swim.model)
        _, p_swim = m_swim.initial_values(spec_swim)
        led_end = m_swim._ledgers(end_live, p_swim, xp=np, own=True)
        assert float(np.max(np.abs(led_end["total"]))) <= 1e-13
        assert abs(float(led_end["energy"])) <= 1e-12
        assert float(np.max(np.abs(led_end["field_material"]))) <= 1e-14
        assert float(np.max(np.abs(led_end["field_debit_sync"]))) <= 1e-14
        assert np.all(np.asarray(end_live.rotor_dissipated_energy_pJ) > 0.0)
        # Single-counting of coupled-block rotor energy: sum(population_energy) == sum(dissipated_energy)
        # to machine precision (individual shafts exchange ±power via hydrodynamic coupling g2).
        np.testing.assert_allclose(
            float(np.sum(end_live.rotor_population_energy_pJ)),
            float(np.sum(end_live.rotor_dissipated_energy_pJ)),
            rtol=1e-13,
            atol=1e-18,
        )

        # Export replays (both exact_grid=False and exact_grid=True) & verify preserved events!
        replay_exact = sess.export_replay_spec(exact_grid=True)
        replay_loose = sess.export_replay_spec(exact_grid=False)
        ctrls_exported = sess.export_fr85_controls()[transporter.ROTOR_SCHEDULE_KEY]
        r0_times = [e["time"] for e in next(c for c in ctrls_exported if c["rotor_id"] == "r0")["direction"]]
        r1_times = [e["time"] for e in next(c for c in ctrls_exported if c["rotor_id"] == "r1")["direction"]]
        assert r0_times == [
            0.0,
            dt_q,
            2.0 * dt_q,
            dt + dt_q,
            dt + 3.0 * dt_q,
            2.0 * dt,
            2.0 * dt + 3.0 * dt_q,
        ]
        assert r1_times == [0.0, dt + dt_q, dt + 2.0 * dt_q]
        trajs_exported = sess.export_continuum_trajectories()
        for wp in trajs_exported["p0"]:
            assert clock_instants.on_grid(float(wp["time"]), dt) is not None

    # Offline 0-ULP replay parity (exact_grid=True AND exact_grid=False)!
    off_exact = run_windowed(replay_exact, policy=policy_host)
    off_loose = run_windowed(replay_loose, policy=policy_host)
    assert _same_state(end_live, off_exact.final.state)
    assert _same_state(end_live, off_loose.final.state)

    # Mid-step (48.83 us) snapshot continuation 0-ULP bitwise parity!
    with LiveMotorSession.load_snapshot(snap_mid_dir, policy=policy_host) as s_mid:
        assert s_mid.time == dt_q
        assert s_mid.field_step_count == 0 and s_mid.field_substep_elapsed_s == dt_q
        s_mid.set_rotor_controls(directions={"r0": -1})
        s_mid.advance_to(2.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": +1})
        s_mid.advance_to(dt + dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": -1, "r1": -1})
        s_mid.advance_to(dt + 2.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r1": +1})
        s_mid.advance_to(dt + 3.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": +1})
        s_mid.advance_to(2.0 * dt, observe=None)
        s_mid.set_controls(directions={"r0": -1}, port_positions={"p0": moved_pos})
        s_mid.advance_to(2.0 * dt + 3.0 * dt_q, observe=None)
        s_mid.set_rotor_controls(directions={"r0": +1})
        s_mid.advance_to(4.0 * dt, observe=None)
        assert _same_state(end_live, s_mid.checkpoint.state)

    # On-grid (390.625 us) snapshot continuation 0-ULP bitwise parity!
    with LiveMotorSession.load_snapshot(snap_grid_dir, policy=policy_host) as s_grid:
        assert s_grid.time == 2.0 * dt
        assert s_grid.field_step_count == 2 and s_grid.field_substep_elapsed_s == 0.0
        s_grid.set_controls(directions={"r0": -1}, port_positions={"p0": moved_pos})
        s_grid.advance_to(2.0 * dt + 3.0 * dt_q, observe=None)
        s_grid.set_rotor_controls(directions={"r0": +1})
        s_grid.advance_to(4.0 * dt, observe=None)
        assert _same_state(end_live, s_grid.checkpoint.state)

    # Single-counting check: constant-control split vs unsplit field step agrees cleanly on
    # propulsion displacement, shaft angle, drag heat, population energy, and field uptake!
    spec_sc = parse_spec(_swimmer_raw(k_exch=2, end_steps=2, jit=False))
    with LiveMotorSession(spec_sc, propulsion={"swimmer": gr2}) as s_unsplit:
        sg_u = s_unsplit.advance_to(2.0 * dt, observe="end")
        ps_u = s_unsplit.step_propulsion(sg_u, positions={"swimmer": np.array([0.5e-6, 0.5e-6, 0.5e-6])})
        st_u = s_unsplit.checkpoint.state
    with LiveMotorSession(spec_sc, propulsion={"swimmer": gr2}) as s_split:
        p_s = np.array([0.5e-6, 0.5e-6, 0.5e-6])
        q_s = np.eye(3)
        for t_m in (dt_q, 2.0 * dt_q, dt, dt + 3.0 * dt_q, 2.0 * dt):
            sg_s = s_split.advance_to(t_m, observe="end")
            ps_s = s_split.step_propulsion(sg_s, positions={"swimmer": p_s}, orientations={"swimmer": q_s})
            p_s = np.asarray(ps_s["swimmer"].position_m)
            q_s = np.asarray(ps_s["swimmer"].orientation)
        st_s = s_split.checkpoint.state
    np.testing.assert_allclose(st_s.rotor_angle_rad, st_u.rotor_angle_rad, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(st_s.rotor_dissipated_energy_pJ, st_u.rotor_dissipated_energy_pJ, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(st_s.rotor_population_energy_pJ, st_u.rotor_population_energy_pJ, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(st_s.field_last_interval_uptake_fmol, st_u.field_last_interval_uptake_fmol, rtol=1e-3, atol=1e-14)
    np.testing.assert_allclose(p_s, np.asarray(ps_u["swimmer"].position_m), rtol=1e-4, atol=1e-14)

    # ------------------------------------------------------------------ Part B: Dormant, division, K_exch=1, prescribed
    # B1. All 6 dormant-port continuum_field_exchange@1 variants under split steps + own_valid_dormant
    #     + moving_slot_division.apply_division_event mid-step guard.
    for storage_mode in ("total", "increment"):
        for base_mode in ("overlapping", "buffered"):
            is_buf = base_mode == "buffered"
            raw_d = _msd_phase2b_world(
                n_slots=2,
                n_init=1,
                buffered_v1=is_buf,
                with_electrolyte=is_buf,
                with_continuum=True,
                k_exch=2,
                dt=dt,
                end_time=4.0 * dt,
            )
            cfe_d = next(o for o in raw_d["model"]["operators"] if o["law"] == cfe.LAW_ID)
            cfe_d["grid"]["storage_mode"] = storage_mode
            cfe_d["overlap_mode"] = cfe.OVERLAP_PARTITIONED
            sp_d = parse_spec(raw_d)
            m_d = get_model(sp_d.model)
            op_cfe_d = next(o for o in m_d.operators if o.LAW_ID == cfe.LAW_ID)
            op_msd_d = next(o for o in m_d.operators if o.LAW_ID == msd_op.LAW_ID)
            st_d, p_d = m_d.initial_values(sp_d)
            t_d = np.array([0.0, dt_q, 2.0 * dt_q, dt, dt + dt_q, 2.0 * dt], dtype=np.float64)
            ctrls_d = control_values(sp_d, t_d)
            sub_dts_d = [dt_q, dt_q, 2.0 * dt_q, dt_q, 3.0 * dt_q]

            # Also directly exercise the disjoint dormant kernels on the single-active-port state!
            st_disj = st_d if base_mode == "overlapping" else None
            port_act = np.array([True, False], dtype=bool)

            for idx_d, dt_sub in enumerate(sub_dts_d):
                c_d = type(ctrls_d)(*(np.asarray(v)[idx_d] for v in ctrls_d))
                st_d, ok1 = op_cfe_d.event(st_d, c_d, p_d, xp=np)
                assert bool(ok1)
                st_d, ok2 = op_cfe_d.half_step(st_d, 0.5 * dt_sub, c_d, p_d, xp=np)
                assert bool(ok2)
                st_d, ok3 = op_cfe_d.half_step(st_d, 0.5 * dt_sub, c_d, p_d, xp=np)
                assert bool(ok3)
                assert bool(op_cfe_d.domain_valid(st_d, p_d, True, xp=np))
                if st_disj is not None:
                    if storage_mode == "total":
                        st_disj, okd1 = cfe.apply_event_dormant(st_disj, c_d, p_d, port_act, xp=np)
                        st_disj, okd2 = cfe.apply_half_step_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, xp=np
                        )
                        st_disj, okd3 = cfe.apply_half_step_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, xp=np
                        )
                        okd_v = cfe.own_valid_dormant(st_disj, p_d, xp=np)
                    else:
                        st_disj, okd1 = cfe.apply_event_increment_dormant(
                            st_disj, c_d, p_d, port_act, base_mode="disjoint", xp=np
                        )
                        st_disj, okd2 = cfe.apply_half_step_increment_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, base_mode="disjoint", xp=np
                        )
                        st_disj, okd3 = cfe.apply_half_step_increment_dormant(
                            st_disj, 0.5 * dt_sub, c_d, p_d, port_act, base_mode="disjoint", xp=np
                        )
                        okd_v = cfe.own_valid_increment_dormant(
                            st_disj, p_d, base_mode="disjoint", check_voxels=False, xp=np
                        )
                    assert bool(okd1 and okd2 and okd3 and okd_v)
                if idx_d == 0:
                    # Verify own_valid_dormant rejects negative & >= tick_span elapsed.
                    for bad_el in (-1e-12, dt, float("nan")):
                        assert not bool(
                            op_cfe_d.domain_valid(
                                st_d._replace(
                                    field_substep_elapsed_s=np.array([bad_el], dtype=np.float64)
                                ),
                                p_d,
                                True,
                                xp=np,
                            )
                        )
                    # Verify moving_slot_division.apply_division_event refuses mid-step even at step_count=0!
                    ev_ctrl = type(ctrls_d)(*(np.asarray(v)[0] for v in ctrls_d))
                    ev_ctrl = ev_ctrl._replace(
                        division_due=np.array([1.0], dtype=np.float64),
                        division_mother_slot=np.array([0], dtype=np.int64),
                        division_volume_fraction=np.array([0.5], dtype=np.float64),
                        division_area_fraction=np.array([0.5], dtype=np.float64),
                        division_rotor_fraction=np.array([0.5], dtype=np.float64),
                    )
                    _, ok_div_mid = op_msd_d.event(st_d, ev_ctrl, p_d, xp=np)
                    assert not bool(ok_div_mid)
            assert int(st_d.field_step_count[0]) == 2
            assert float(st_d.field_substep_elapsed_s[0]) == 0.0
            if st_disj is not None:
                assert int(st_disj.field_step_count[0]) == 2
                assert float(st_disj.field_substep_elapsed_s[0]) == 0.0

    # B2. Growth + moving_slot_division@1 manual & auto_trigger beside off-grid motor splits:
    raw_div = _msd_phase2b_world(
        n_slots=3,
        n_init=1,
        buffered_v1=True,
        with_electrolyte=True,
        with_continuum=True,
        with_rotor=True,
        rotor_count=2,
        volume_rate=2.0,
        k_exch=2,
        dt=dt,
        end_time=6.0 * dt,
    )
    # Fast unbuffered K/Cl/H electrolyte keeps Tier-1 parse_spec < 0.2 s while admitting rotors on ports.
    raw_div["model"].pop("stage_reads", None)
    raw_div["model"]["species"] = [sp for sp in raw_div["model"]["species"] if sp["id"] in ("K", "Cl", "H")]
    val_div = {"K": 1, "Cl": -1, "H": 1}
    for c_d in raw_div["model"]["cells"]:
        for bk in ("B1", "B2"):
            c_d["initial_amount_fmol"].pop(bk, None)
        c_d["initial_amount_fmol"]["H"] = 1.0 * c_d["volume_pL"]
        c_d["fixed_charge_equivalent_fmol"] = (
            c_d["initial_charge_C"] / CHARGE_PER_FMOL
        ) - sum(val_div[s] * c_d["initial_amount_fmol"][s] for s in val_div)
    for e_d in raw_div["model"]["extracellular"]:
        for bk in ("B1", "B2"):
            e_d["initial_amount_fmol"].pop(bk, None)
        e_d["initial_amount_fmol"]["H"] = 3.0 * e_d["volume_pL"]
        e_d["fixed_charge_equivalent_fmol"] = (
            e_d["initial_charge_C"] / CHARGE_PER_FMOL
        ) - sum(val_div[s] * e_d["initial_amount_fmol"][s] for s in val_div)
    for m_d in raw_div["model"]["membranes"]:
        for bk in ("B1", "B2"):
            m_d["permeability_m_per_s"].pop(bk, None)
    for bk in ("B1", "B2"):
        raw_div["execution"]["material_balance_atol_fmol"].pop(bk, None)
    for op_d in raw_div["model"]["operators"]:
        if op_d["law"] == cfe.LAW_ID:
            op_d["species"] = [
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=3.0),
                    catalogue=None,
                    evidence=None,
                )
            ]
    sp_div = parse_spec(raw_div)
    with LiveMotorSession(sp_div, live_ports=True) as s_div:
        # Split step 0 at 48.83 us and flip rotor:
        s_div.advance_to(dt_q, observe=None)
        s_div.set_rotor_controls(directions={"r_0": -1})
        with pytest.raises(ConfigError, match="live_session_off_grid_division"):
            s_div.divide_cell("cell_0", volume_fraction=0.5, area_fraction=0.5)
        # Advance to 1*dt: EventGrid step_index == 2 (even!), but field_step_count == 1 (NOT exchange boundary)!
        s_div.advance_to(dt, observe=None)
        assert s_div.step_index == 2 and s_div.field_step_count == 1
        with pytest.raises(ConfigError, match="live_session_mid_exchange_division"):
            s_div.divide_cell("cell_0", volume_fraction=0.5, area_fraction=0.5)
        # Advance to 2*dt: field_step_count == 2 (exchange boundary!) even though step_index == 3 (odd)!
        s_div.advance_to(2.0 * dt, observe=None)
        assert s_div.step_index == 3 and s_div.field_step_count == 2
        res_m = s_div.divide_cell("cell_0", volume_fraction=0.6, area_fraction=0.6)
        assert res_m.executed is True
        # Now configure auto_trigger so only cell_0 (~3.65e-3 pL > 3.0e-3 pL > cell_1 ~2.69e-3 pL)
        # fires at next exchange boundary (field_step_count == 4) after another off-grid split!
        s_div.advance_to(2.0 * dt + dt_q, observe=None)
        s_div.set_rotor_controls(directions={"r_0": +1})
        s_div.set_division_thresholds(volume_pL=3.0e-3, volume_fraction=0.5, area_fraction=0.5, auto_trigger=True)
        s_div.advance_to(5.0 * dt, observe=None)
        assert len(s_div.division_history) == 2
        assert s_div.division_history[0].time == pytest.approx(2.0 * dt, rel=0.0, abs=1e-15)
        assert s_div.division_history[1].time == pytest.approx(4.0 * dt, rel=0.0, abs=1e-15)
        end_div = s_div.checkpoint.state
        rep_div = s_div.export_replay_spec(exact_grid=True)
    off_div = run_windowed(rep_div, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert _same_state(end_div, off_div.final.state)

    # B3. K_exch == 1 consecutive live port moves + prescribed trajectory mode after off-grid splits!
    sp_k1 = parse_spec(_swimmer_raw(k_exch=1, end_steps=3, jit=False))
    with LiveMotorSession(sp_k1, live_ports=True) as s_k1:
        s_k1.advance_to(dt_q, observe=None)
        s_k1.set_rotor_controls(directions={"r0": -1})
        s_k1.advance_to(dt, observe=None)
        u1 = s_k1.set_port_positions({"p0": (1.2e-6, 0.5e-6, 0.5e-6)})
        assert u1.step_index == 1
        s_k1.advance_to(dt + dt_q, observe=None)
        s_k1.set_rotor_controls(directions={"r0": +1})
        s_k1.advance_to(2.0 * dt, observe=None)
        u2 = s_k1.set_port_positions({"p0": (1.8e-6, 0.8e-6, 0.5e-6)})
        assert u2.step_index == 2
        s_k1.advance_to(3.0 * dt, observe=None)
        tr_k1 = s_k1.export_continuum_trajectories()
        assert [wp["time"] for wp in tr_k1["p0"]] == [0.0, dt, 2.0 * dt]
        end_k1 = s_k1.checkpoint.state
        rep_k1 = s_k1.export_replay_spec(exact_grid=True)
    off_k1 = run_windowed(rep_k1, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert _same_state(end_k1, off_k1.final.state)

    # Prescribed trajectory mode (live_ports=False): current_port_positions uses field_step_count!
    wps_presc = [
        {"time": 0.0, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
        {"time": 2.0 * dt, "position_m": [1.5e-6, 0.5e-6, 0.5e-6]},
    ]
    sp_presc = parse_spec(_swimmer_raw(k_exch=2, end_steps=3, jit=False, waypoints=wps_presc))
    with LiveMotorSession(sp_presc, live_ports=False) as s_pr:
        s_pr.advance_to(dt_q, observe=None)
        s_pr.set_rotor_controls(directions={"r0": -1})
        s_pr.advance_to(2.0 * dt_q, observe=None)
        s_pr.set_rotor_controls(directions={"r0": +1})
        s_pr.advance_to(dt, observe=None)
        assert s_pr.step_index == 3 and s_pr.field_step_count == 1
        cp = s_pr.current_port_positions
        assert cp is not None and cp.step_index == 1
        assert cp.positions_m["p0"][0] == pytest.approx(1.0e-6, rel=0.0, abs=1e-15)
        s_pr.advance_to(2.0 * dt, observe=None)
        assert s_pr.field_step_count == 2
        cp2 = s_pr.current_port_positions
        assert cp2 is not None and cp2.step_index == 2
        assert cp2.positions_m["p0"][0] == pytest.approx(1.5e-6, rel=0.0, abs=1e-15)
        end_pr = s_pr.checkpoint.state
        rep_pr = s_pr.export_replay_spec(exact_grid=True)
    off_pr = run_windowed(rep_pr, policy=WindowPolicy(window_steps=16, row_checks="host"))
    assert _same_state(end_pr, off_pr.final.state)








