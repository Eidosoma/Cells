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

    # 4. Spherocylinder closed-form Stokes resistance & GrandResistanceCoupling helper (§2.5).
    eta = 1.0e-3
    R = 0.5e-6
    L1, L2 = 2.0e-6, 4.0e-6
    rbb1 = spherocylinder_body_resistance_si(L1, R, eta)
    rbb2 = spherocylinder_body_resistance_si(L2, R, eta)
    # Exact analytical check at L1 = 2 um, R = 0.5 um (q = 0.25).
    q1 = R / L1
    ln1 = math.log(L1 / R)
    g_par_ref = (2.0 * math.pi * eta * L1) / (ln1 - 0.207 + 0.980 * q1 - 0.133 * q1 * q1)
    g_perp_ref = (4.0 * math.pi * eta * L1) / (ln1 + 0.839 + 0.185 * q1 + 0.233 * q1 * q1)
    g_rpar_ref = 4.0 * math.pi * eta * R * R * L1
    g_rperp_ref = (math.pi * eta * L1**3) / (3.0 * (ln1 - 0.662 + 0.917 * q1 - 0.050 * q1 * q1))
    assert np.allclose(np.diag(rbb1), [g_perp_ref, g_perp_ref, g_par_ref, g_rperp_ref, g_rperp_ref, g_rpar_ref], rtol=1e-14)
    assert np.all(np.diag(rbb2) > np.diag(rbb1))  # strictly monotonic with length

    # GrandResistanceCoupling Schur complement & mobility check (single mapping & sequence forms).
    r_bw = np.array([[0.0], [0.0], [-1.5e-15], [0.0], [0.0], [2.5e-21]])
    r_ww = np.array([[4.0e-21]])
    c1 = spherocylinder_grand_resistance(L1, R, eta, {"rotor_ids": ("r0",), "R_BW": r_bw, "R_WW": r_ww})
    c1_seq = spherocylinder_grand_resistance(L1, R, eta, [{"rotor_id": "r0", "R_BW": r_bw[:, 0], "R_WW": 4.0e-21}])
    assert np.array_equal(c1.effective_shaft_resistance_pN_nm_s_per_rad(), c1_seq.effective_shaft_resistance_pN_nm_s_per_rad())
    c2 = spherocylinder_grand_resistance(L2, R, eta, {"rotor_ids": ("r0",), "R_BW": r_bw, "R_WW": r_ww})
    r_eff1_ref = 1e21 * (4.0e-21 - (1.5e-15) ** 2 / g_par_ref - (2.5e-21) ** 2 / g_rpar_ref)
    assert abs(float(c1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) - r_eff1_ref) < 1e-13
    # Longer rod -> larger R_eff (stiffer shaft load) and smaller forward mobility M_v[2, 0].
    assert float(c2.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) > float(c1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    mv1, mo1 = c1.propulsion_mobility()
    mv2, _ = c2.propulsion_mobility()
    assert abs(float(mv1[2, 0]) - (1.5e-15 / g_par_ref)) < 1e-18
    assert abs(float(mo1[2, 0]) - (-2.5e-21 / g_rpar_ref)) < 1e-14
    assert float(mv2[2, 0]) < float(mv1[2, 0])
    with pytest.raises(ConfigError, match="length_m"):
        spherocylinder_body_resistance_si(1.5 * R, R, eta)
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


