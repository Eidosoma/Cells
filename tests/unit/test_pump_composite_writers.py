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

The planted operator `tests.operator.writer@1` is an in-step process that moves nothing and declares
the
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
                        **(
                            {"area_rate_m2_per_s": area_rate} if area_coupling == "explicit" else {}
                        ),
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
            else dict(
                counter_ion="Cl", background_ionic_strength_mM=140.0, max_liquid_junction_V=1e-3
            )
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
            membrane_controls=[
                dict(membrane_id="m_0", schedule=[dict(time=0.0, availability=1.0)])
            ],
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
    history = model.STATE_TYPE(
        *(
            np.stack([np.asarray(getattr(r, f)) for r in rows], axis=0)
            for f in model.STATE_TYPE._fields
        )
    )
    model.check_values(history, spec, steps=range(n_steps + 1), layout=p)
    obs = (
        model.observe_history(times, history, p, spec.experiment.observation_times, spec)
        if observe
        else None
    )
    return st, p, obs


# ------------------------------------------------------------------ FR-65/FR-73 Phase B1:
# moving_slot_division@1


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
                [
                    min((0.5 + i) * spacing_m, (grid_shape[0] - 0.5) * spacing_m),
                    0.5 * spacing_m,
                    0.5 * spacing_m,
                ]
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
            t_ctrls.append(
                dict(transporter_id=f"rot_pop_{i}", schedule=[dict(time=0.0, availability=1.0)])
            )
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
                events=[
                    dict(
                        time=0.004,
                        mother="cell_0",
                        daughter="cell_1",
                        volume_fraction=0.4,
                        area_fraction=0.6,
                    )
                ],
            )
        )

    # 3. Asymmetric split without mismatch_carriers refused at parse time.
    with pytest.raises(ConfigError, match="mismatch_carriers"):
        parse_spec(
            _msd_phase2b_world(
                mismatch_carriers=[],
                events=[
                    dict(
                        time=0.004,
                        mother="cell_0",
                        daughter="cell_1",
                        volume_fraction=0.4,
                        area_fraction=0.6,
                    )
                ],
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
    raw_bad_q["model"]["extracellular"][1]["fixed_charge_equivalent_fmol"] -= (
        1e-18 / CHARGE_PER_FMOL
    )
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
        events=[
            dict(
                time=0.002,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.99,
                area_fraction=0.01,
            )
        ],
        end_time=0.004,
    )
    # Force low intracellular K so mismatch carrier shift exceeds daughter K inventory.
    raw_dep["model"]["cells"][0]["initial_amount_fmol"]["K"] = 1e-10
    raw_dep["model"]["cells"][0]["fixed_charge_equivalent_fmol"] = raw_dep["model"]["cells"][0][
        "initial_charge_C"
    ] / CHARGE_PER_FMOL - (
        raw_dep["model"]["cells"][0]["initial_amount_fmol"]["K"]
        - raw_dep["model"]["cells"][0]["initial_amount_fmol"]["Cl"]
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
        events=[
            dict(
                time=0.002,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                rotor_fraction=1.0,
            )
        ],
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

    # 12. D148 static absence: non-dividing worlds carry zero division_* fields and untouched
    # operators.
    spec_ng = parse_spec(_cg_grounded_phase2b_world(with_continuum=True))
    m_ng = get_model(spec_ng.model)
    assert not any(f.startswith("division_") for f in m_ng.STATE_TYPE._fields)
    assert not any(f.startswith("division_") for f in m_ng.LAYOUT_TYPE._fields)
    assert any(op is cfe_op.OVERLAP_OPERATOR for op in m_ng.operators)
    assert not any(op.LAW_ID == msd_op.LAW_ID for op in m_ng.operators)
