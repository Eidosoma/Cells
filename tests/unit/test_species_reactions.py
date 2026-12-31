"""Tier-1 smoke of cells.operator.local_species_reactions@1: its contract (D152 version 1,
milestones 1 and 2).

docs/SHARED_INVENTORY_REACTIONS_DESIGN.md §1.4, §2.1-§2.5, §3.3, §4.5, §4.6, §10.4 (C1) and §11.
Host side, no compile on the canonical enzyme network (species_reactions_fixtures), plus one
compiled CPU JAX value+grad regression for FR-89 float64 overflow / equilibrium slopes:
* the registration and the contract's declarations; the field map (one owner per row: @3 owns both
  amount fields and the operator writes them, booked in its own accumulators); the energy roles
  (heat and work fields in the flows and the dissipation check; the standard-potential term and the
  magnitudes in neither);
* the definition round trip; every law parameter bound per world as a layout array and every
  multiplier a control (per-site overrides), with identities and parameters outside the batch
  signature and the static network in it;
* idleness against the live half-step: no routes, statically idle; every multiplier zero, the
  start state selected bitwise (planted -0.0 kept); with one route on, an idle node keeps every
  field and a catalyst's row (read, never written) keeps its planted -0.0;
* the ledger terms against @3's own balances: a hand-built consistent booking (c0 != 1, mu° != 0, a
  mixed cell and a driven outside node) closes the material ledgers exactly and the energy ledger at
  rounding, and three misbookings (the heat's sign, a dropped standard term, one accumulator) fail
  the ledger each touches; the operator's domain refuses its own misbookings (a heat element at
  -1e-18 pJ is the dissipation check's);
* the stationary analysis' refusal, and the energy-guard statement in the docstring.
"""

import copy
import math
import re
from decimal import Decimal, getcontext
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import resources
from cells.execution.errors import NumericalError
from cells.execution.schedule import control_values
from cells.operators import OPERATORS, species_reactions
from cells.operators.contract import check_declarations
from cells.registry.models import get_model
from validation.tissue import species_reactions_fixtures as rfx

getcontext().prec = 50
R_SI = Decimal("6.02214076e23") * Decimal("1.380649e-23")  # N_A k_B, exact (SI 2019).
RT_PJ = Decimal("1e-3") * R_SI * Decimal("310")  # pJ/fmol at the fixtures' 310 K.
LAW = species_reactions.LAW_ID
OWN = tuple(species_reactions.STATE_AXES)


@pytest.fixture(scope="module")
def bound():
    spec = parse_spec(rfx.enzyme_network(c0=0.5))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    return spec, model, model.operators[0], state, p


def row(spec, name):
    return list(spec.model.species_ids).index(name)


# ------------------------------------------------------------------ the contract


def test_the_operator_is_registered_with_its_declarations():
    op = OPERATORS[LAW]
    assert type(op) is species_reactions.LocalSpeciesReactions
    check_declarations(type(op))
    assert op.SPLIT and op.RK4 == "split" and not op.EVENT and not op.PROCESS
    assert op.HEAT_FIELDS == (
        "reaction_dissipated_energy_pJ",
        "reaction_outside_dissipated_energy_pJ",
    )
    assert op.WORK_FIELDS == ("reaction_work_pJ", "reaction_outside_work_pJ")
    assert op.CONFLICTS_VIEW == ("outside_active", "extracellular_amount_reference")
    assert op.VIEW_READS == (
        "volume",
        "extracellular_volume",
        "active",
    )  # Read current (FR-43 / D315; FR-90).
    assert dict(op.ENTITY_WRITES) == {
        "amount_increment": ("reaction_produced_fmol", "reaction_consumed_fmol"),
        "extracellular_amount_increment": (
            "reaction_outside_produced_fmol",
            "reaction_outside_consumed_fmol",
        ),
    }
    for name in ("VIEW_FIELDS", "CONTROL_FACTORS", "REPLACES", "ACCEPTS_WRITES", "EVENT_REPLACES"):
        assert not getattr(op, name), name
    assert op.CONTROL_FIELDS == ("reaction_multiplier",)
    assert op.EXPERIMENT_KEYS == ("reaction_controls",)


def test_the_field_map_gives_one_owner_per_row(bound):
    spec, model, _, _, _ = bound
    fields = model.field_owners(spec)
    for name in ("amount_increment", "extracellular_amount_increment"):
        assert fields["state"][name] == {"owner": "inner", "writers": [LAW]}
    for name in OWN:
        assert fields["state"][name] == {"owner": LAW, "writers": []}
    for name in species_reactions.LAYOUT_FIELDS:
        assert fields["layout"][name] == LAW
    assert fields["control"]["reaction_multiplier"] == LAW
    assert fields["views"] == {}
    assert {k: v for k, v in fields["observations"].items() if v == [LAW]} == {
        k: [LAW] for k in (*OWN, *species_reactions.READOUT_COLUMNS)
    }


def test_heat_and_work_are_flows_and_the_standard_term_is_not(bound):
    _, model, op, _, _ = bound
    flows = set(model.ENERGY_FLOW_FIELDS)
    assert set(op.HEAT_FIELDS) | set(op.WORK_FIELDS) <= flows
    assert set(op.HEAT_FIELDS) <= set(model.DISSIPATION_FIELDS)
    for name in (
        "reaction_standard_energy_pJ",
        "reaction_outside_standard_energy_pJ",
        "reaction_energy_magnitude_pJ",
        "reaction_outside_energy_magnitude_pJ",
        "reaction_extent_fmol",
    ):
        assert name not in flows and name not in model.DISSIPATION_FIELDS


# ------------------------------------------------------------------ definition and binding


def per_site_world():
    """The enzyme network with removal at both nodes, a reaction schedule and a site override."""
    raw = rfx.enzyme_network()
    block = raw["model"]["operators"][0]
    removal = next(r for r in block["reactions"] if r["id"] == "removal")
    removal["sites"] = {"cells": "all", "outside": ["ecs_0"]}
    raw["experiment"]["reaction_controls"] = [
        c for c in raw["experiment"]["reaction_controls"] if c["reaction_id"] != "removal"
    ] + [
        dict(
            reaction_id="removal",
            site=None,
            schedule=[dict(time=0.0, multiplier=1.0), dict(time=0.002, multiplier=0.5)],
        ),
        dict(
            reaction_id="removal",
            site="ecs_0",
            schedule=[dict(time=0.0, multiplier=0.0), dict(time=0.001, multiplier=2.0)],
        ),
    ]
    return raw


def test_the_definition_round_trips():
    for raw in (rfx.enzyme_network(c0=0.5), per_site_world()):
        spec = parse_spec(raw)
        assert parse_spec(cs.to_dict(spec)) == spec


def test_parameters_are_per_world_bindings_and_the_network_is_the_signature(bound):
    spec, model, op, _, p = bound
    names = list(spec.model.species_ids)
    assert np.asarray(p.reaction_rows).tolist() == [names.index(s) for s in "SECP"]
    assert np.asarray(p.reaction_route_law).tolist() == [0, 1, 2, 1, 1]
    assert np.asarray(p.reaction_route_outside).tolist() == [False, False, True, False, True]
    assert np.asarray(p.reaction_rate_constant).tolist() == [10.0, 1.0, 1.0, 1e-4, 0.5]
    assert np.asarray(p.reaction_saturation_mM).tolist() == [1.0, 1.0, 5e-4, 1.0, 1.0]
    assert np.asarray(p.reaction_standard_mu_RT).tolist() == [0.0, 0.0, -2.0, -1.0]
    assert float(p.reaction_standard_concentration_mM) == 0.5
    # E + S <-> C in the cell: sparse per-entry [route, M] rows (ascending), alpha, beta;
    # and the catalyst E (row 1) of the conversion at route 2.
    assert np.asarray(p.reaction_entry_row).shape == (5, 3)
    assert np.asarray(p.reaction_entry_row).dtype == np.int64
    assert np.asarray(p.reaction_entry_alpha).dtype == np.float64
    assert np.asarray(p.reaction_entry_beta).dtype == np.float64
    assert np.asarray(p.reaction_entry_row)[0].tolist() == [0, 1, 2]
    assert np.asarray(p.reaction_entry_alpha)[0].tolist() == [1.0, 1.0, 0.0]
    assert np.asarray(p.reaction_entry_beta)[0].tolist() == [0.0, 0.0, 1.0]
    assert np.asarray(p.reaction_entry_row)[2].tolist() == [0, 3, 0]
    assert np.asarray(p.reaction_entry_alpha)[2].tolist() == [1.0, 0.0, 0.0]
    assert np.asarray(p.reaction_entry_beta)[2].tolist() == [0.0, 1.0, 0.0]
    assert np.asarray(p.reaction_route_catalyst).tolist() == [0, 0, 1, 0, 0]
    assert np.asarray(p.reaction_route_catalyst).dtype == np.int64
    assert np.asarray(p.reaction_route_has_catalyst).tolist() == [False, False, True, False, False]
    assert np.asarray(p.reaction_route_has_catalyst).dtype == np.bool_
    assert np.asarray(p.reaction_factor_kind).tolist() == [[0], [0], [0], [0], [2]]
    for name in ("reaction_rate_constant", "reaction_standard_mu_RT", "reaction_saturation_mM"):
        assert np.asarray(getattr(p, name)).dtype == np.float64
    # Another world's parameters (k, K_M, Hill, mu°, c0) and identities change only their bindings.
    raw = rfx.enzyme_network(c0=0.25, mu=(0.1, 0.2, -1.5, -0.5))
    block = raw["model"]["operators"][0]
    for reaction in block["reactions"]:
        for key in ("rate_constant", "forward_rate_per_s", "catalytic_rate_per_s"):
            if key in reaction:
                reaction[key] *= 1.7
        if "saturation_mM" in reaction:
            reaction["saturation_mM"] *= 3.0
        for factor in reaction["factors"]:
            factor.update(half_saturation_mM=2e-3, hill_coefficient=1.5)
    block["species"][0].update(catalogue=dict(catalogue="cells-proteins@0", entry="X"))
    block["species"][0]["evidence"] = "label_only"
    other = parse_spec(raw)
    assert get_model(other.model) is model
    assert model.batch_signature(other.model) == model.batch_signature(spec.model)
    _, q = model.initial_values(other)
    differ = {
        k
        for k in p._fields
        if np.asarray(getattr(p, k)).tobytes() != np.asarray(getattr(q, k)).tobytes()
    }
    assert differ == {
        "reaction_rate_constant",
        "reaction_saturation_mM",
        "reaction_factor_half_saturation_mM",
        "reaction_factor_coefficient",
        "reaction_standard_mu_RT",
        "reaction_standard_concentration_mM",
    }
    # A change of the network is a change of the signature.
    changed = rfx.enzyme_network()
    changed["model"]["operators"][0]["reactions"][1]["products"] = {"E": 1, "S": 1}
    assert model.batch_signature(parse_spec(changed).model) != model.batch_signature(spec.model)


def test_multipliers_are_controls_with_site_overrides():
    spec = parse_spec(per_site_world())
    model = get_model(spec.model)
    op = model.operators[0]
    routes = spec.model.operators[0].routes
    names = [(r.reaction, r.node) for r in routes]
    assert names[-2:] == [("removal", "cell_0"), ("removal", "ecs_0")]
    times = [0.0, 0.001, 0.002, 0.003]
    values = np.asarray(control_values(spec, times).reaction_multiplier)
    assert values.shape == (4, len(routes))
    assert values[:, -2].tolist() == [1.0, 1.0, 0.5, 0.5]  # The reaction's schedule.
    assert values[:, -1].tolist() == [0.0, 2.0, 2.0, 2.0]  # The site's own.
    assert np.all(values[:, :-2] == 1.0)
    assert sorted(op.schedule_times(spec.experiment.operators[0].data)) == sorted(
        [0.0] * 4 + [0.0, 0.002, 0.0, 0.001]
    )


def test_the_summary_reports_each_routes_parameters_under_their_law_names(bound):
    """The lead's ruling Q8: law-specific names and units per route; one internal rate array."""
    spec, _, op, _, _ = bound
    summary = op.summary(spec, spec.model.operators[0], None, None)
    routes = summary["reaction_routes"]
    assert [(r["reaction"], r["site"]) for r in routes] == [
        ("binding", "cell_0"),
        ("catalysis", "cell_0"),
        ("conversion", "ecs_0"),
        ("supply", "cell_0"),
        ("removal", "ecs_0"),
    ]
    by = {r["reaction"]: r for r in routes}
    assert by["binding"]["parameters"] == {"forward_rate_per_s": 10.0}
    assert by["binding"]["units"] == {"forward_rate_per_s": "1/s"}
    assert by["catalysis"]["units"] == {"rate_constant": "1/s"}  # First order.
    assert by["supply"]["units"] == {"rate_constant": "mM/s"}  # Zeroth order.
    assert by["conversion"]["parameters"] == {
        "catalytic_rate_per_s": 1.0,
        "saturation_mM": 5e-4,
        "catalyst": "E",
    }
    assert by["conversion"]["units"] == {"catalytic_rate_per_s": "1/s", "saturation_mM": "mM"}
    assert by["removal"]["factors"] == [
        dict(law="hill_inhibition", species="S", half_saturation_mM=1e-3, hill_coefficient=2.0)
    ]
    assert summary["reaction_species"]["C"] == dict(
        catalogue=None, evidence=None, moieties={"X": 1, "Y": 1}, standard_mu_RT=-2.0
    )
    assert summary["reaction_network"]["supply"]["kind"] == "source"
    assert summary["reaction_standard_concentration_mM"] == 0.5
    raw = rfx.enzyme_network()
    conversion = next(
        r for r in raw["model"]["operators"][0]["reactions"] if r["id"] == "conversion"
    )
    conversion.update(catalyst=None, max_rate_mM_per_s=2e-3)
    del conversion["catalytic_rate_per_s"]
    plain = parse_spec(raw)
    entry = get_model(plain.model).operators[0].summary(plain, plain.model.operators[0], None, None)
    (uncatalysed,) = [r for r in entry["reaction_routes"] if r["reaction"] == "conversion"]
    assert uncatalysed["parameters"] == {"max_rate_mM_per_s": 2e-3, "saturation_mM": 5e-4}
    assert uncatalysed["units"] == {"max_rate_mM_per_s": "mM/s", "saturation_mM": "mM"}


# ------------------------------------------------------------------ idleness


def control(p, values):
    return SimpleNamespace(reaction_multiplier=np.asarray(values, dtype=float))


def planted(spec, state):
    """The start state with -0.0 planted where an added computed zero would flip it: an ion row,
    the catalyst E's row at ecs_0 (read by the conversion, never written) and the cell's work."""
    ecs = [c.id for c in spec.model.extracellular].index("ecs_0")
    s = state._replace(
        amount_increment=state.amount_increment.copy(),
        extracellular_amount_increment=state.extracellular_amount_increment.copy(),
        reaction_work_pJ=state.reaction_work_pJ.copy(),
    )
    s.amount_increment[row(spec, "Na"), 0] = -0.0
    s.extracellular_amount_increment[row(spec, "E"), ecs] = -0.0
    s.reaction_work_pJ[0] = -0.0
    return s, ecs


def bits(value):
    return np.asarray(value).tobytes()


def test_zero_multipliers_select_the_start_state_bitwise(bound):
    """§4.5 against the live half-step: with every multiplier zero every field is its start value
    bit for bit (planted -0.0 kept); the operator is not statically idle."""
    spec, _, op, state, p = bound
    start, _ = planted(spec, state)
    idle, ok = op.half_step(start, 0.5, control(p, np.zeros(5)), p, xp=np)
    assert ok
    for a, b in zip(idle, start, strict=True):
        assert bits(a) == bits(b)
    assert not op.statically_idle(p)


def test_an_active_node_never_offsets_a_read_row_and_an_idle_node_stays_bitwise(bound):
    """Only the conversion at ecs_0 is on: the cell, whose routes are all off, keeps every field
    bit for bit; at ecs_0 the catalyst E's row (read, never written) keeps its planted -0.0, while
    S and P move."""
    spec, _, op, state, p = bound
    start, ecs = planted(spec, state)
    moved, ok = op.half_step(start, 0.01, control(p, [0.0, 0.0, 1.0, 0.0, 0.0]), p, xp=np)
    assert ok
    assert bits(moved.amount_increment) == bits(start.amount_increment)  # The idle cell.
    for name in species_reactions.CELL_FIELDS:
        assert bits(getattr(moved, name)) == bits(getattr(start, name)), name
    outside = moved.extracellular_amount_increment
    assert bits(outside[row(spec, "E"), ecs]) == bits(np.float64(-0.0))
    assert outside[row(spec, "S"), ecs] < 0 < outside[row(spec, "P"), ecs]
    others = [k for k in range(outside.shape[0]) if k not in (row(spec, "S"), row(spec, "P"))]
    assert bits(outside[others]) == bits(start.extracellular_amount_increment[others])
    extent = moved.reaction_extent_fmol
    assert extent[2] > 0 and bits(extent[[0, 1, 3, 4]]) == bits(
        start.reaction_extent_fmol[[0, 1, 3, 4]]
    )


def test_no_routes_is_statically_idle():
    raw = rfx.enzyme_network()
    raw["model"]["operators"][0]["reactions"] = []
    raw["experiment"]["reaction_controls"] = []
    spec = parse_spec(raw)
    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    assert model.operators[0].statically_idle(p)
    assert model.operators[0].fixed_working_size(spec) == 0
    assert np.asarray(control_values(spec, [0.0]).reaction_multiplier).shape == (1, 0)


# ------------------------------------------------------------------ ledgers against @3's balances


def chemical(n, dn, volume):
    """The exact change of RT n (ln(n/V) - 1) from n to n + dn, pJ (50 digits)."""
    n, dn, volume = (Decimal(float(x)) for x in (n, dn, volume))

    def g(x):
        return RT_PJ * x * ((x / volume).ln() - 1)

    return g(n + dn) - g(n)


def change(spec, moves, reference, volume, index, standard):
    """(chemical, standard) dG of `moves` {species: fmol} at one node (Decimal)."""
    chem = sum(
        chemical(reference[row(spec, s), index], dn, volume[index]) for s, dn in moves.items()
    )
    return chem, sum(standard[s] * Decimal(dn) for s, dn in moves.items())


def booking(spec, state, p):
    """A consistent booking by hand. In the cell, a mixed node: C -> E + S (the passive binding
    in reverse, downhill, 1e-6 fmol) and 0 -> S (the driven supply, 2e-7 fmol), with H the
    binding's own -dG and W = dG + H. At ecs_0, a driven node: S -> P (3e-7 fmol), W = dG.
    Returns the booked state, each node's (chemical, standard) dG and the heat (Decimal)."""
    mu = dict(S=Decimal(0), E=Decimal(0), C=Decimal(-2), P=Decimal(-1))
    standard = {s: RT_PJ * (mu[s] - Decimal("0.5").ln()) for s in mu}  # mu°' at c0 = 0.5 mM.
    delta, supply, conversion = 1e-6, 2e-7, 3e-7
    moves = dict(
        cell=dict(C=-delta, E=delta, S=delta + supply), outside=dict(S=-conversion, P=conversion)
    )
    ecs = [c.id for c in spec.model.extracellular].index("ecs_0")
    s = state._replace(**{k: np.array(getattr(state, k), copy=True) for k in state._fields})
    nodes = dict(
        cell=(0, s.amount_increment, p.amount_reference, p.volume, "reaction_"),
        outside=(
            ecs,
            s.extracellular_amount_increment,
            p.extracellular_amount_reference,
            p.extracellular_volume,
            "reaction_outside_",
        ),
    )
    terms = {}
    for where, (index, increment, reference, volume, prefix) in nodes.items():
        for name, dn in moves[where].items():
            r = row(spec, name)
            increment[r, index] = dn
            getattr(s, prefix + ("produced_fmol" if dn > 0 else "consumed_fmol"))[r, index] = abs(
                dn
            )
        terms[where] = change(spec, moves[where], reference, volume, index, standard)
        getattr(s, prefix + "standard_energy_pJ")[index] = float(terms[where][1])
        getattr(s, prefix + "energy_magnitude_pJ")[index] = float(sum(abs(t) for t in terms[where]))
    binding = change(
        spec, dict(C=-delta, E=delta, S=delta), p.amount_reference, p.volume, 0, standard
    )
    heat = -sum(binding)
    assert heat > 0
    s.reaction_dissipated_energy_pJ[0] = float(heat)
    s.reaction_work_pJ[0] = float(sum(terms["cell"]) + heat)
    s.reaction_outside_work_pJ[ecs] = float(sum(terms["outside"]))
    return s, terms, heat


def test_a_consistent_booking_closes_every_ledger_against_the_balances(bound):
    spec, model, _, state, p = bound
    s, terms, heat = booking(spec, state, p)
    b = model.balances(s, p)
    for name in ("local", "outside", "total"):
        assert np.max(np.abs(b[name])) == 0.0, name
    total = sum(abs(t) for pair in terms.values() for t in pair) + 2 * abs(heat)
    assert abs(b["energy"]) <= 1e-15 * float(total)
    diagnostics = model.check_values(s, spec, steps=[1])
    assert diagnostics["max_energy_balance_error_pJ"] <= 1e-15 * float(total)


def test_misbookings_fail_the_ledger_they_touch(bound):
    spec, model, _, state, p = bound
    s, terms, heat = booking(spec, state, p)
    standard = float(terms["cell"][1])
    flipped = s._replace(reaction_dissipated_energy_pJ=-s.reaction_dissipated_energy_pJ)
    assert np.isclose(model.balances(flipped, p)["energy"], -2 * float(heat), rtol=1e-12)
    dropped = s._replace(reaction_standard_energy_pJ=np.zeros_like(s.reaction_standard_energy_pJ))
    assert np.isclose(model.balances(dropped, p)["energy"], -standard, rtol=1e-12)
    for wrong in (flipped, dropped):
        with pytest.raises(NumericalError):
            model.check_values(wrong, spec, steps=[1])
    # One accumulator misbooked far below the ions' floor (1e-10 fmol) and far above the species'
    # (1e-20 fmol) fails the species' row of the local ledger alone.
    S = row(spec, "S")
    produced = s.reaction_produced_fmol.copy()
    produced[S, 0] += 1e-16
    misbooked = s._replace(reaction_produced_fmol=produced)
    local = model.balances(misbooked, p)["local"]
    assert abs(local[S, 0]) > 1e-17 and np.max(np.abs(np.delete(local, S, axis=0))) == 0.0
    with pytest.raises(NumericalError, match="local"):
        model.check_values(misbooked, spec, steps=[1])


def test_the_domain_refuses_its_own_misbookings(bound):
    spec, model, op, state, p = bound
    assert op.domain_valid(state, p, None, xp=np)
    E, Na = row(spec, "E"), row(spec, "Na")
    cases = dict(
        negative_produced=("reaction_produced_fmol", (E, 0), -1e-18),
        ion_row=("reaction_consumed_fmol", (Na, 0), 1e-18),
        held_bath=("reaction_outside_work_pJ", (0,), 1e-18),  # The bath (outside slot 0).
        driven_extent=("reaction_extent_fmol", (1,), -1e-18),
        non_finite=("reaction_work_pJ", (0,), np.nan),
    )
    for name, (field, index, value) in cases.items():
        array = np.array(getattr(state, field), copy=True)
        array[index] = value
        assert not op.domain_valid(state._replace(**{field: array}), p, None, xp=np), name
    passive = np.array(state.reaction_extent_fmol, copy=True)
    passive[0] = -1e-18  # A passive route's extent is signed.
    assert op.domain_valid(state._replace(reaction_extent_fmol=passive), p, None, xp=np)
    # A heat element at -1e-18 pJ (a passive-only node's -dG at rounding, §3.3) is the composite's
    # dissipation check's to judge (-1e-12 pJ), not the domain's.
    heat = np.array(state.reaction_outside_dissipated_energy_pJ, copy=True)
    heat[1] = -1e-18
    assert op.domain_valid(
        state._replace(reaction_outside_dissipated_energy_pJ=heat), p, None, xp=np
    )


# ------------------------------------------------------------------ refusals and statements


def test_the_stationary_analysis_does_not_admit_the_composite():
    from cells.analysis import stationary

    with pytest.raises(ConfigError, match="not cells.model.resolved_pump_composite@1"):
        stationary.problem(parse_spec(rfx.enzyme_network()))


def test_the_energy_guard_statement_is_in_the_docstring():
    def normalized(text):
        return re.sub(r"\s+", " ", text)

    statement = normalized(species_reactions.ENERGY_GUARD_STATEMENT)
    assert statement in normalized(species_reactions.__doc__)  # The full statement, as D150's.
    for phrase in ("0.35 times", "409 times at nM", "face-free", "NumPy ΔG test per law"):
        assert phrase in statement, phrase


def test_padding_and_copies_do_not_change_the_contract():
    raw = rfx.enzyme_network()
    raw["execution"]["capacity"] += 1
    raw["execution"]["extracellular_capacity"] += 1
    spec = parse_spec(copy.deepcopy(raw))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    assert state.reaction_produced_fmol.shape == (len(spec.model.species_ids), 2)
    assert state.reaction_outside_work_pJ.shape == (3,)
    op = model.operators[0]
    assert op.domain_valid(state, p, None, xp=np)
    work = np.array(state.reaction_work_pJ, copy=True)
    work[1] = 1e-18  # The padded cell slot.
    assert not op.domain_valid(state._replace(reaction_work_pJ=work), p, None, xp=np)


def test_fixed_working_size_scales_with_factor_width():
    """D328 & FR-43 sparse layout: fixed_working_size prices the sparse [route, entry_width]
    arrays, per-species and per-route vectors, and [route, width] factor arrays plus declared
    factor slots (with >= 8x margin over actual bound LAYOUT_FIELDS bytes at both low and high
    entry width M and factor width)."""
    op = OPERATORS[LAW]
    factor = dict(law="hill_inhibition", species="S", half_saturation_mM=1e-3, hill_coefficient=2.0)

    def make(factors_by_reaction):
        raw = rfx.enzyme_network()
        for r in raw["model"]["operators"][0]["reactions"]:
            if r["id"] in factors_by_reaction:
                r["factors"] = [dict(factor) for _ in range(factors_by_reaction[r["id"]])]
        spec = parse_spec(raw)
        _, p = get_model(spec.model).initial_values(spec)
        layout_bytes = sum(
            np.asarray(getattr(p, f)).nbytes for f in species_reactions.LAYOUT_FIELDS
        )
        return spec, p, layout_bytes

    plain, _, plain_bytes = make({"removal": 0})
    one, _, _ = make({"removal": 1})
    wide_one, p_wide_one, wide_one_bytes = make({"removal": 128})
    wide_two, p_wide_two, wide_two_bytes = make({"removal": 128, "catalysis": 128})
    k, count, entry_width = 4, 5, 3  # k = 4 species, count = 5 routes, M = 3 max touched species.
    assert op.fixed_working_size(plain) == 8 * (2 * k + 1 + count * (3 * entry_width + 16))
    assert op.fixed_working_size(one) == 8 * (
        2 * k + 1 + count * (3 * entry_width + 4 * 1 + 16) + 1
    )
    assert op.fixed_working_size(wide_one) == 8 * (
        2 * k + 1 + count * (3 * entry_width + 4 * 128 + 16) + 128
    )
    assert op.fixed_working_size(wide_two) == 8 * (
        2 * k + 1 + count * (3 * entry_width + 4 * 128 + 16) + 256
    )
    assert len(p_wide_one.reaction_factor_slots) == 128
    assert len(p_wide_two.reaction_factor_slots) == 256
    assert (
        op.fixed_working_size(plain)
        < op.fixed_working_size(one)
        < op.fixed_working_size(wide_one)
        < op.fixed_working_size(wide_two)
    )
    # Without the factor-width term, plain's estimate falls below wide_one's layout.
    assert resources.fixed_bytes(plain) < wide_one_bytes
    assert resources.fixed_bytes(plain) >= 8 * plain_bytes
    assert resources.fixed_bytes(wide_one) >= 8 * wide_one_bytes
    assert resources.fixed_bytes(wide_two) >= 8 * wide_two_bytes
    # High entry width M = 9 (1 reactant + 8 products): >= 8x coverage holds too.
    products = tuple(f"P{i}" for i in range(1, 9))
    raw_wide_m = rfx.face_free_network(
        products,
        [rfx.species("S", moieties={f"M{i}": 1 for i in range(1, 9)})]
        + [rfx.species(name, moieties={f"M{i}": 1}) for i, name in enumerate(products, 1)],
        [
            rfx.mass_action(
                "split8", {"cells": ["cell_0"]}, {"S": 1}, dict.fromkeys(products, 1), 1.0
            )
        ],
        rfx.always(["split8"]),
        profile=dict(S=dict(cell_0=1e-3)),
        end=0.1,
        dt=0.01,
    )
    spec_wide_m = parse_spec(raw_wide_m)
    _, p_wide_m = get_model(spec_wide_m.model).initial_values(spec_wide_m)
    assert np.asarray(p_wide_m.reaction_entry_row).shape == (1, 9)
    wide_m_bytes = sum(
        np.asarray(getattr(p_wide_m, f)).nbytes for f in species_reactions.LAYOUT_FIELDS
    )
    assert op.fixed_working_size(spec_wide_m) == 8 * (2 * 9 + 1 + 1 * (3 * 9 + 16))
    assert resources.fixed_bytes(spec_wide_m) >= 8 * wide_m_bytes


# ------------------------------------------------------------------ FR-89 extended operator & D148


def _fr89_extended_world(
    *,
    denominator="common_modular",
    affinity_share=2,
    saturation_mM=None,
    basal_fraction=0.1,
    catalyst="E",
    rate=2.0,
):
    raw = rfx.species_world(("P", "E", "R"), faces=False, dt=0.01, end=0.02)
    listed = [
        rfx.species("S", moieties={"m": 1}, mu=0.5),
        rfx.species("P", moieties={"m": 1}, mu=-0.5),
        rfx.species("E", moieties={"e": 1}, mu=0.0),
        rfx.species("R", moieties={"r": 1}, mu=0.0),
    ]
    key = species_reactions.CATALYTIC_RATE if catalyst is not None else species_reactions.MAX_RATE
    rxn = {
        "id": "rev_enz",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S": 1},
        "products": {"P": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": catalyst,
        key: rate,
        "saturation_mM": {"S": 0.5, "P": 0.5} if saturation_mM is None else saturation_mM,
        "denominator": denominator,
        "affinity_share": affinity_share,
        "factors": [
            {
                "law": "hill_inhibition",
                "species": "R",
                "half_saturation_mM": 1.0,
                "hill_coefficient": 2.0,
                **({"basal_fraction": basal_fraction} if basal_fraction > 0.0 else {}),
            }
        ],
    }
    return rfx.with_reactions(raw, listed, [rxn], [("rev_enz", None, [(0.0, 1.0)])], c0=1.0)


def test_fr89_extended_operator_contract_field_owners_and_working_sizes():
    """ExtendedLocalSpeciesReactions passes check_declarations, keeps reaction_route_heat_pJ out
    of HEAT_FIELDS/ENERGY_FLOW_FIELDS/DISSIPATION_FIELDS, exposes
    reaction_dissipation_rate_pJ_per_s, prices working_size and fixed_working_size with >= 8x
    margin, and preserves bitwise idleness."""
    op = species_reactions.EXTENDED_OPERATOR
    assert type(op) is species_reactions.ExtendedLocalSpeciesReactions
    check_declarations(type(op))
    spec = parse_spec(_fr89_extended_world())
    assert species_reactions.uses_extended_passive_kinetics(spec.model)
    model = get_model(spec.model)
    assert model.operators[0] is op
    assert ("extended_species_reactions", True) in model.structure_key

    fields = model.field_owners(spec)
    assert fields["state"]["reaction_route_heat_pJ"] == {"owner": LAW, "writers": []}
    assert "reaction_route_heat_pJ" not in model.ENERGY_FLOW_FIELDS
    assert "reaction_route_heat_pJ" not in model.DISSIPATION_FIELDS
    assert "reaction_route_heat_pJ" not in op.HEAT_FIELDS
    for name in species_reactions.EXTENDED_LAYOUT_FIELDS:
        assert fields["layout"][name] == LAW
    assert fields["observations"]["reaction_dissipation_rate_pJ_per_s"] == [LAW]

    state, p = model.initial_values(spec)
    layout_bytes = sum(
        np.asarray(getattr(p, f)).nbytes for f in species_reactions.EXTENDED_LAYOUT_FIELDS
    )
    assert resources.fixed_bytes(spec) >= 8 * layout_bytes
    assert op.working_size(spec) > OPERATORS[LAW].working_size(spec)

    # Bitwise idleness at multiplier=0 (including planted -0.0 in reaction_route_heat_pJ).
    neg_zero = state._replace(reaction_route_heat_pJ=np.array([-0.0]))
    ctrl0 = SimpleNamespace(reaction_multiplier=np.array([0.0]))
    idle, ok = op.half_step(neg_zero, 0.005, ctrl0, p, xp=np)
    assert bool(ok)
    for a, b in zip(neg_zero, idle, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # Observe reports consistent instantaneous dissipation rate RT * rate * affinity >= 0.
    ctrl1 = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    cols = op.observe({}, state, ctrl1, p, None, model, spec)
    rt = 1e-3 * float(R_SI) * float(p.temperature)
    expected_diss = rt * float(cols["reaction_rate_fmol_per_s"][0]) * float(
        cols["reaction_affinity_RT"][0]
    )
    assert float(cols["reaction_dissipation_rate_pJ_per_s"][0]) == pytest.approx(
        expected_diss, rel=1e-14
    )
    assert float(cols["reaction_dissipation_rate_pJ_per_s"][0]) >= 0.0
    cols0 = op.observe({}, state, ctrl0, p, None, model, spec)
    assert float(cols0["reaction_rate_fmol_per_s"][0]) == 0.0
    assert float(cols0["reaction_dissipation_rate_pJ_per_s"][0]) == 0.0
    assert float(cols0["reaction_affinity_RT"][0]) == pytest.approx(
        float(cols["reaction_affinity_RT"][0]), rel=1e-14
    )

    # Run-view metadata resolves every extended state and readout column cleanly.
    from cells.records import run_view

    plan = run_view.Plan(spec, None, p)
    for col in ("reaction_route_heat_pJ", "reaction_dissipation_rate_pJ_per_s"):
        assert col in plan.fields, plan.problems
    assert not plan.problems


def test_fr89_batch_signature_separates_static_structure():
    """affinity_share, denominator, saturation pattern, and basal_fraction > 0 enter
    batch_signature, while numeric parameter values (rate, K_M value, nonzero basal value) stay
    per-world bindings."""
    base = parse_spec(_fr89_extended_world())
    sig = get_model(base.model).batch_signature(base.model)
    same_struct = parse_spec(
        _fr89_extended_world(rate=5.0, saturation_mM={"S": 2.0, "P": 3.0}, basal_fraction=0.25)
    )
    assert get_model(same_struct.model).batch_signature(same_struct.model) == sig
    for diff in (
        _fr89_extended_world(affinity_share=3),
        _fr89_extended_world(denominator="independent"),
        _fr89_extended_world(saturation_mM={"S": 0.5}),
        _fr89_extended_world(basal_fraction=0.0),
    ):
        other = parse_spec(diff)
        assert get_model(other.model).batch_signature(other.model) != sig


def test_fr89_one_way_labels_and_conversion_stages_close_for_affinity_share():
    """FR-42 / FR-58 compatibility: ExtendedLocalSpeciesReactions returns exact unidirectional
    (J+, J-) moves for m > 1 so into - out equals booked dn to machine rounding."""
    spec = parse_spec(_fr89_extended_world(affinity_share=4))
    model = get_model(spec.model)
    op = model.operators[0]
    state, p = model.initial_values(spec)
    ctrl = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    rows = np.array([row(spec, "S"), row(spec, "P")], dtype=np.int64)
    arrival = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    st_plain, ok_plain = op.half_step(state, 0.005, ctrl, p, xp=np)
    st_lbl, ok_lbl, moves, conv = op.half_step(
        state, 0.005, ctrl, p, xp=np, labels=(rows, arrival), stages=True
    )
    assert bool(ok_plain) and bool(ok_lbl)
    for a, b in zip(st_plain, st_lbl, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    out, into, transfers = moves
    assert transfers == ()
    assert np.all(out >= 0.0) and np.all(into >= 0.0)
    assert (
        conv.amounts.shape[0] == 3
        and conv.forward.shape == (3, 1)
        and conv.reverse.shape == (3, 1)
    )
    assert np.all(conv.forward > 0.0) and np.all(conv.reverse > 0.0)
    # Booked change at cell_0 equals into - out to FP64 rounding.
    net_lbl = np.sum(into, axis=1)[:, 0] - out[:, 0]
    booked = np.array(
        [
            float(
                st_lbl.amount_increment[row(spec, "S"), 0]
                - state.amount_increment[row(spec, "S"), 0]
            ),
            float(
                st_lbl.amount_increment[row(spec, "P"), 0]
                - state.amount_increment[row(spec, "P"), 0]
            ),
        ]
    )
    np.testing.assert_allclose(net_lbl, booked, rtol=1e-13, atol=1e-15)


def _fr89_ab_world(
    a_mM,
    b_mM,
    capacity,
    *,
    affinity_share=1,
    stoich=1,
    dt=1e-2,
    end=1e-2,
    mu_b=0.0,
):
    raw = rfx.species_world(("A", "B"), faces=False, dt=dt, end=end)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = 1.0
    cell["initial_amount_fmol"]["A"] = float(a_mM)
    cell["initial_amount_fmol"]["B"] = float(b_mM)
    listed = [
        rfx.species("A", moieties={"m": 1}, mu=0.0),
        rfx.species("B", moieties={"m": 1}, mu=float(mu_b)),
    ]
    rxn = {
        "id": "ab",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"A": int(stoich)},
        "products": {"B": int(stoich)},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": float(capacity),
        "saturation_mM": {},
        "denominator": "common_modular",
        "affinity_share": int(affinity_share),
        "factors": [],
    }
    return rfx.with_reactions(raw, listed, [rxn], [("ab", None, [(0.0, 1.0)])], c0=1.0)



def test_fr89_spectral_bound_and_stage_rates_float64_overflow_host():
    """Host (NumPy) regression for Lean Bug 2, BLOCKER-1 normal-float64 high/small stock scaling,
    and BLOCKER-2 extreme-h extent / quadrature / one_way_moves (compiled CPU JAX & XLA barrier
    counterparts live in Tier-3 test_species_reactions_composition.py to preserve Tier-1 cost)."""
    op = species_reactions.EXTENDED_OPERATOR

    with np.errstate(all="raise"):
        for r_v, d_v, h_v, exp_v in (
            (2.0, 1e308, 1e308, 2.0),
            (0.6, 1e308, 1e308, 0.6),
            (2e-148, 2.5e-308, 1e-160, 0.8),
            (1e308, 100.0, 1e-307, 0.1),
            (1e308, 100.0, 6e-307, 0.6),
            (0.0, 1e308, 1e308, 0.0),
            (1e-200, 1.0, 1e-200, 0.0),
            (1e308, 1.0, 1e308, math.inf),
        ):
            got = float(
                species_reactions._scaled_rate_over_denom(
                    np.array([r_v]), np.array([d_v]), h_v, xp=np
                )[0]
            )
            if math.isinf(exp_v):
                assert math.isinf(got) and got > 0.0
            elif exp_v == 0.0:
                assert got == 0.0
            else:
                assert got == pytest.approx(exp_v, rel=1e-12)

    def bind_case(a_mM, b_mM, capacity, *, affinity_share=1, stoich=1, h=1e-307, sat=None):
        dt = 2 * h if 2 * h <= 1e307 else 1e-2
        raw = _fr89_ab_world(
            a_mM, b_mM, capacity, affinity_share=affinity_share, stoich=stoich, dt=dt, end=dt
        )
        if sat is not None:
            raw["model"]["operators"][0]["reactions"][0]["saturation_mM"] = dict(sat)
        spec = parse_spec(raw)
        model = get_model(spec.model)
        assert model.MODEL_ID == "cells.model.resolved_pump_composite@1"
        assert model.operators[0] is op
        state, p = model.initial_values(spec)
        return spec, model, state, p

    h = 1e-307
    m_np = np.array([1.0])
    ctrl = SimpleNamespace(reaction_multiplier=m_np)

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        # 1. Exact Lean Bug 2 reproducer + stage_report + observe + closed ledgers.
        spec, model, state, p = bind_case(100.0, 100.0, 1e306, affinity_share=1, stoich=1, h=h)
        net_np = species_reactions._extended_network(p, m_np, xp=np)
        n_np = species_reactions.node_amounts(state, p, xp=np)
        rates_np, ok_np, hl_np, hrho_np, (fwd_np, rev_np) = (
            species_reactions._extended_stage_rates(n_np, net_np, p, h, xp=np)
        )
        st_np, step_ok_np = op.half_step(state, h, ctrl, p, xp=np)
        assert bool(ok_np) and bool(step_ok_np) and bool(op.domain_valid(st_np, p, None, xp=np))
        assert float(rates_np.rate[0]) == 0.0
        assert float(fwd_np[0]) == pytest.approx(1e308, rel=1e-12)
        assert float(rev_np[0]) == pytest.approx(1e308, rel=1e-12)
        assert float(hl_np) == pytest.approx(0.1, rel=1e-12)
        assert float(hrho_np) == pytest.approx(0.2, rel=1e-12)
        bal = model.balances(st_np, p)
        for name in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal[name]))) == 0.0
        assert float(abs(bal["energy"])) == 0.0
        model.check_values(st_np, spec, steps=[1])
        rep = species_reactions.stage_report(state, ctrl, p, 2 * h)
        assert rep["admitted"] and rep["valid"]
        assert rep["max_hL"] == pytest.approx(0.1, rel=1e-12)
        assert rep["max_h_rho"] == pytest.approx(0.2, rel=1e-12)
        assert rep["start_rho_per_s"] == pytest.approx(2e306, rel=1e-12)
        cols = op.observe({}, st_np, ctrl, p, None, model, spec)
        assert float(cols["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(cols["reaction_dissipation_rate_pJ_per_s"][0]) == 0.0

        # 2. Stoichiometric 2A <-> 2B overflow control & stiff h*rho > 1 refusal control.
        _, model2, state2, p2 = bind_case(100.0, 100.0, 1e304, stoich=2, h=h)
        net2 = species_reactions._extended_network(p2, m_np, xp=np)
        n2 = species_reactions.node_amounts(state2, p2, xp=np)
        _, ok2, hl2, hrho2, _ = species_reactions._extended_stage_rates(n2, net2, p2, h, xp=np)
        st2, step_ok2 = op.half_step(state2, h, ctrl, p2, xp=np)
        assert bool(ok2) and bool(step_ok2)
        assert float(hl2) == pytest.approx(0.2, rel=1e-12)
        assert float(hrho2) == pytest.approx(0.8, rel=1e-12)
        assert float(abs(model2.balances(st2, p2)["energy"])) == 0.0
        _, ok2_s, hl2_s, hrho2_s, _ = species_reactions._extended_stage_rates(
            n2, net2, p2, 2 * h, xp=np
        )
        _, step_ok2_s = op.half_step(state2, 2 * h, ctrl, p2, xp=np)
        assert not (bool(ok2_s) or bool(step_ok2_s))
        assert float(hl2_s) == pytest.approx(0.4, rel=1e-12)
        assert float(hrho2_s) == pytest.approx(1.6, rel=1e-12)

        # 3. High/small normal stock refusals & extreme-h quadrature zero-warning check.
        for a_v, cap_v, sat_v, h_v, exp_hl, exp_hrho in (
            (1e308, 4.0, {"A": 1.0, "B": 1.0}, 1e308, 2.0, 4.0),
            (1e308, 1.2, {"A": 1.0, "B": 1.0}, 1e308, 0.6, 1.2),
            (2.5e-308, 8e159, {}, 1e-160, 0.8, 1.6),
        ):
            _, _, st_b, p_b = bind_case(a_v, a_v, cap_v, h=1e-2, sat=sat_v)
            terms_b = species_reactions._extended_half_step_terms(st_b, m_np, h_v, p_b, xp=np)
            assert not bool(terms_b.valid)
            assert float(terms_b.max_hl) == pytest.approx(exp_hl, rel=1e-12)
            assert float(terms_b.max_h_rho) == pytest.approx(exp_hrho, rel=1e-12)
            assert math.isfinite(float(terms_b.quadrature[0]))
            assert float(terms_b.quadrature[0]) == 0.0

        # 4. Combined Bug 1 + Bug 2 off-equilibrium step (log_scale = log(2e308), h=1e-307).
        _, model_c, st_c, p_c = bind_case(400.0, 396.0, 1e307, affinity_share=2, h=h)
        st_c_np, ok_c_np = op.half_step(st_c, h, ctrl, p_c, xp=np)
        assert bool(ok_c_np)
        assert float(st_c_np.reaction_dissipated_energy_pJ[0]) > 0.0
        assert float(st_c_np.reaction_work_pJ[0]) == 0.0
        assert abs(float(model_c.balances(st_c_np, p_c)["energy"])) <= 1e-12



def test_fr89_export_extended_reaction_graph_batch_signature_and_working_size():
    """export_extended_reaction_graph exposes read-only JSON-serializable stoichiometry,
    thermodynamics, molecularity/witness metadata, and all 6 modifier declarations with resolved
    indices; fixed_working_size covers >= 8x layout bytes; batch_signature separates static
    modifier topology while keeping numeric modifier parameters per-world bound."""
    import json

    def make_world(*, budget=2.0, exponent=2, cw_access=0.3, ref_mM=0.5, include_pr=True):
        raw = rfx.species_world(("P", "A0", "A1", "C0", "R", "P0"), faces=False, dt=0.01, end=0.02)
        listed = [
            rfx.species("S", moieties={"m": 1}, mu=0.6),
            rfx.species("P", moieties={"m": 1}, mu=-0.4),
            rfx.species("A0", moieties={"a0": 1}, mu=0.0),
            rfx.species("A1", moieties={"a1": 1}, mu=0.0),
            rfx.species("C0", moieties={"c0": 1}, mu=0.0),
            rfx.species("R", moieties={"r": 1}, mu=0.0),
            rfx.species("P0", moieties={"p0": 1}, mu=0.0),
        ]
        mods = [
            {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"},
            {"kind": "workload_competition", "class_id": "wc_0"},
            {
                "kind": "rational_activity_factor",
                "channel": "team_0",
                "mode": "inactive",
                "half_saturation": 0.4,
                "reference_activity": 0.7,
            },
            {
                "kind": "power_binding",
                "species": "R",
                "reference_mM": ref_mM,
                "exponent": exponent,
            },
            {
                "kind": "discrete_motor_gate",
                "shaft": 0,
                "mode": "cw_access",
                "cw_access": cw_access,
                "release_fraction": 0.2,
                "default_cw": 1,
            },
        ]
        if include_pr:
            mods.append(
                {
                    "kind": "precursor_renewal",
                    "precursors": [
                        {
                            "species": "P0",
                            "scale_mM": 1.5,
                            "half_saturation_mM": 0.5,
                            "exponent": 3,
                        }
                    ],
                }
            )
        rxn = {
            "id": "r_exp",
            "sites": {"cells": ["cell_0"]},
            "reactants": {"S": 1},
            "products": {"P": 1},
            "law": species_reactions.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.5,
            "saturation_mM": {"S": 0.5, "P": 0.5},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": mods,
            "lumped_elementary_witness": {
                "intermediates": ["I0"],
                "steps": [
                    {
                        "id": "st1",
                        "reactants": {"S": 1},
                        "products": {"I0": 1},
                        "standard_delta_g_RT": -0.4,
                    },
                    {
                        "id": "st2",
                        "reactants": {"I0": 1},
                        "products": {"P": 1},
                        "standard_delta_g_RT": -0.6,
                    },
                ],
            },
        }
        raw = rfx.with_reactions(raw, listed, [rxn], [("r_exp", None, [(0.0, 1.0)])], c0=1.0)
        op_b = raw["model"]["operators"][0]
        op_b["collective_teams"] = [
            {
                "id": "ens_0",
                "team_gain": 1.5,
                "mixture": [[0.7, 0.3], [0.3, 0.7]],
                "teams": [
                    {
                        "id": "team_0",
                        "abundance": 0.5,
                        "rest_logit": -0.2,
                        "site_logit": 1.0,
                        "setpoint": 0.5,
                        "total_scale_mM": 1.0,
                        "species_weights": {"A0": 1.0},
                    },
                    {
                        "id": "team_1",
                        "abundance": 0.5,
                        "rest_logit": -0.2,
                        "site_logit": 1.0,
                        "setpoint": 0.5,
                        "total_scale_mM": 1.0,
                        "species_weights": {"A1": 1.0},
                    },
                ],
                "logit_shifts": [
                    {"kind": "external_signal", "signal_id": "bias_0", "gain": 1.0}
                ],
            }
        ]
        op_b["workload_classes"] = [
            {
                "id": "wc_0",
                "budget": budget,
                "half": 0.5,
                "terms": [{"species": "A0", "demand": 1.0, "cofactor": "C0"}],
            }
        ]
        op_b["motor_shaft_count"] = 2
        return raw

    spec = parse_spec(make_world())
    model = get_model(spec.model)
    op = model.operators[0]
    st, p = model.initial_values(spec)
    assert species_reactions._has_constitutive_modifiers(p)
    layout_bytes = sum(
        np.asarray(getattr(p, f)).nbytes for f in species_reactions.EXTENDED_LAYOUT_FIELDS
    )
    assert resources.fixed_bytes(spec) >= 8 * layout_bytes

    # Export helper (both module function and ExtendedLocalSpeciesReactions method).
    g_fn = species_reactions.export_extended_reaction_graph(spec)
    g_meth = op.export_extended_reaction_graph(spec.model.operators[0], spec=spec)
    assert g_fn == g_meth
    serialized = json.dumps(g_fn, sort_keys=True)
    assert json.loads(serialized) == g_fn
    assert g_fn["max_molecularity_cap"] == 16
    assert g_fn["motor_shaft_count"] == 2
    assert g_fn["motor_default_cw"] == [1, 0]
    assert g_fn["external_signals"] == [{"index": 0, "id": "bias_0", "default_value": 0.0}]
    assert g_fn["summary"]["modifier_kinds"] == sorted(species_reactions.MODIFIER_KINDS)
    assert g_fn["summary"]["n_witnessed_reactions"] == 1
    rxn_g = g_fn["reactions"][0]
    assert rxn_g["thermodynamics"]["delta_g_standard_RT"] == pytest.approx(-1.0, abs=1e-15)
    assert rxn_g["thermodynamics"]["thermodynamically_neutral_modifiers"] is True
    assert rxn_g["lumped_elementary_witness"]["observed_max_elementary_molecularity"] == 1
    assert rxn_g["lumped_elementary_witness"]["total_delta_g_standard_RT"] == pytest.approx(-1.0)
    # Read-only copy: mutating returned dict does not affect subsequent exports.
    g_fn["reactions"][0]["id"] = "mutated"
    assert species_reactions.export_extended_reaction_graph(spec)["reactions"][0]["id"] == "r_exp"

    # Batch signature: numeric parameter changes reuse signature; structural changes separate it.
    spec_same = parse_spec(make_world(budget=5.0, exponent=4, cw_access=0.8, ref_mM=2.0))
    spec_diff = parse_spec(make_world(include_pr=False))
    assert model.batch_signature(spec_same.model) == model.batch_signature(spec.model)
    assert model.batch_signature(spec_diff.model) != model.batch_signature(spec.model)

    # Observe reflects runtime motor_cw override cleanly with non-negative dissipation rate.
    ctrl = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    obs_cw = op.observe({}, st, ctrl, p, None, model, spec, motor_cw={0: 1})
    obs_ccw = op.observe({}, st, ctrl, p, None, model, spec, motor_cw={0: 0})
    assert float(obs_cw["reaction_rate_fmol_per_s"][0]) == pytest.approx(
        0.3 * float(obs_ccw["reaction_rate_fmol_per_s"][0]), rel=1e-13
    )
    assert float(obs_cw["reaction_dissipation_rate_pJ_per_s"][0]) >= 0.0
    assert float(obs_ccw["reaction_dissipation_rate_pJ_per_s"][0]) >= 0.0

    # Observe fails closed on invalid runtime motor_cw (non-binary) & non-finite external_signals.
    for bad_cw in ([0.5, 0.0], [-1.0, 0.0], [2.0, 0.0], [np.nan, 0.0]):
        with pytest.raises(species_reactions.ConfigError, match="invalid constitutive modifier"):
            op.observe({}, st, ctrl, p, None, model, spec, motor_cw=bad_cw)
    for bad_ext in ([np.nan], [np.inf], [-np.inf]):
        with pytest.raises(species_reactions.ConfigError, match="invalid constitutive modifier"):
            op.observe({}, st, ctrl, p, None, model, spec, external_signals=bad_ext)

    # Non-modifier ExtendedLocalSpeciesReactions refuses non-None motor_cw / external_signals.
    raw_nm = rfx.species_world(("P",), faces=False, dt=0.01, end=0.02)
    listed_nm = [
        rfx.species("S", moieties={"m": 1}, mu=0.3),
        rfx.species("P", moieties={"m": 1}, mu=-0.3),
    ]
    rxn_nm = {
        "id": "r_nm",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S": 1},
        "products": {"P": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.5,
        "saturation_mM": {"S": 0.5, "P": 0.5},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
    }
    raw_nm = rfx.with_reactions(raw_nm, listed_nm, [rxn_nm], [("r_nm", None, [(0.0, 1.0)])], c0=1.0)
    spec_nm = parse_spec(raw_nm)
    model_nm = get_model(spec_nm.model)
    op_nm = model_nm.operators[0]
    st_nm, p_nm = model_nm.initial_values(spec_nm)
    assert not species_reactions._has_constitutive_modifiers(p_nm)
    for kw in (dict(motor_cw={0: 1}), dict(motor_cw=[0]), dict(external_signals=[0.0])):
        with pytest.raises(species_reactions.ConfigError, match="no constitutive modifiers"):
            op_nm.half_step(st_nm, 0.001, ctrl, p_nm, xp=np, **kw)
        with pytest.raises(species_reactions.ConfigError, match="no constitutive modifiers"):
            op_nm.observe({}, st_nm, ctrl, p_nm, None, model_nm, spec_nm, **kw)
        with pytest.raises(species_reactions.ConfigError, match="no constitutive modifiers"):
            species_reactions.stage_report(st_nm, ctrl, p_nm, 0.002, **kw)
