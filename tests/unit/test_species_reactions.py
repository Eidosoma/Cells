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
import itertools
import math
import re
import warnings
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


def test_fr89_d148_static_absence_keeps_legacy_operator_and_jaxpr():
    """Legacy cells.operator.local_species_reactions@1 worlds never trigger
    ExtendedLocalSpeciesReactions and keep exact legacy LAYOUT_FIELDS, STATE_AXES,
    READOUT_COLUMNS, and traced jaxpr; non-modifier ExtendedLocalSpeciesReactions worlds bind
    0-byte modifier arrays and trace zero modifier ops."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    spec = parse_spec(rfx.enzyme_network(c0=0.5))
    assert not species_reactions.uses_extended_passive_kinetics(spec.model)
    model = get_model(spec.model)
    op = model.operators[0]
    assert op is OPERATORS[LAW]
    assert type(op) is species_reactions.LocalSpeciesReactions
    assert ("extended_species_reactions", True) not in model.structure_key
    state, p = model.initial_values(spec)
    assert not hasattr(state, "reaction_route_heat_pJ")
    assert not hasattr(p, "reaction_entry_km_mM")
    mult_j = jnp.ones(len(spec.model.operators[0].routes), dtype=jnp.float64)
    st_j = type(state)(*(jnp.asarray(v) for v in state))
    p_j = type(p)(*(jnp.asarray(v) for v in p))
    jaxpr = jax.make_jaxpr(
        lambda s, m: op.half_step(s, 0.005, SimpleNamespace(reaction_multiplier=m), p_j, xp=jnp)
    )(st_j, mult_j)
    assert len(jaxpr.jaxpr.outvars) == len(state) + 1

    # Non-modifier ExtendedLocalSpeciesReactions world: 0-byte modifier arrays & 0-diff jaxpr
    # against a synthetic non-modifier layout without modifier fields.
    spec_ext = parse_spec(_fr89_extended_world())
    model_ext = get_model(spec_ext.model)
    op_ext = model_ext.operators[0]
    st_ext, p_ext = model_ext.initial_values(spec_ext)
    assert not species_reactions._has_constitutive_modifiers(p_ext)
    mod_fields = [
        f for f in species_reactions.EXTENDED_LAYOUT_FIELDS if f.startswith("reaction_mod_")
    ]
    assert mod_fields and sum(np.asarray(getattr(p_ext, f)).nbytes for f in mod_fields) == 0
    st_ej = type(st_ext)(*(jnp.asarray(v) for v in st_ext))
    p_ej = type(p_ext)(*(jnp.asarray(v) for v in p_ext))
    from collections import namedtuple

    kept_fields = [f for f in p_ext._fields if not f.startswith("reaction_mod_")]
    stripped_type = namedtuple("StrippedLayout", kept_fields)
    p_stripped = stripped_type(*(getattr(p_ej, f) for f in kept_fields))
    m_ej = jnp.ones(len(spec_ext.model.operators[0].routes), dtype=jnp.float64)
    jx_full = jax.make_jaxpr(
        lambda s, m: op_ext.half_step(
            s, 0.005, SimpleNamespace(reaction_multiplier=m), p_ej, xp=jnp
        )
    )(st_ej, m_ej)
    jx_stripped = jax.make_jaxpr(
        lambda s, m: op_ext.half_step(
            s, 0.005, SimpleNamespace(reaction_multiplier=m), p_stripped, xp=jnp
        )
    )(st_ej, m_ej)
    assert str(jx_full) == str(jx_stripped)
    assert not species_reactions._has_collective_teams(p_ext)
    jx_na = jax.make_jaxpr(lambda s: species_reactions.node_amounts(s, p_ej, xp=jnp))(st_ej)
    assert "bitcast_convert_type" not in str(jx_na)
    assert "custom_jvp_call" not in str(jx_na)
    ctrl_ext = jax.tree.map(lambda v: jnp.asarray(v[0]), control_values(spec_ext, np.array([0.0])))
    jx_split_ext = jax.make_jaxpr(
        lambda s, c: model_ext.split_step(s, 0.005, c, p_ej, xp=jnp)
    )(st_ej, ctrl_ext)
    jx_split_stripped = jax.make_jaxpr(
        lambda s, c: model_ext.split_step(s, 0.005, c, p_stripped, xp=jnp)
    )(st_ej, ctrl_ext)
    assert str(jx_split_ext) == str(jx_split_stripped)
    assert "_add_subnormal_zero_safe_jax" not in str(jx_split_ext)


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


def test_fr89_ps_net_float64_overflow_and_equilibrium_zero():
    """Lean Bug 1 regression: unsaturated A <-> B with capacity=1e308, affinity_share=2, A=4 mM,
    B in {3.96, 4.00, 4.04} mM has finite float64 one-way and net rates (2e308 overflows exp
    before -expm1(ps_y) without the log-space guard, giving +Inf, NaN, -Inf). Verified in NumPy
    and compiled CPU JAX against 50-digit Decimal, halving-capacity control, exact JAX autodiff
    equilibrium slopes dJ/dB = -1/m for m=1..8, and extreme ps_y signs."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    @jax.jit
    def val_and_grad_j(amounts, mult, pj):
        net = species_reactions._extended_network(pj, mult, xp=jnp)

        def net_with_aux(amt):
            rates, (fwd, rev) = species_reactions._extended_route_rates(amt, net, pj, xp=jnp)
            return rates.rate[0], (fwd[0], rev[0])

        (rate0, (fwd0, rev0)), grad = jax.value_and_grad(net_with_aux, has_aux=True)(amounts)
        return rate0, fwd0, rev0, grad

    # Reuse one pytree NamedTuple class across identical-shape A<->B specs so jax.jit compiles once.
    base_spec = parse_spec(_fr89_ab_world(4.0, 4.0, 1e308, affinity_share=2))
    base_st, base_p = get_model(base_spec.model).initial_values(base_spec)
    st_cls, p_cls = type(base_st), type(base_p)
    row_a, row_b = row(base_spec, "A"), row(base_spec, "B")
    m_np = np.array([1.0])
    m_j = jnp.array([1.0], dtype=jnp.float64)

    def eval_bound(state, p):
        net_np = species_reactions._extended_network(p, m_np, xp=np)
        n_np = species_reactions.node_amounts(state, p, xp=np)
        rates_np, (fwd_np, rev_np) = species_reactions._extended_route_rates(
            n_np, net_np, p, xp=np
        )
        st_j = st_cls(*(jnp.asarray(v) for v in state))
        p_j = p_cls(*(jnp.asarray(v) for v in p))
        n_j = species_reactions.node_amounts(st_j, p_j, xp=jnp)
        r_j, f_j, rv_j, g_j = val_and_grad_j(n_j, m_j, p_j)
        return (
            (float(rates_np.rate[0]), float(fwd_np[0]), float(rev_np[0])),
            (float(r_j), float(f_j), float(rv_j)),
            np.asarray(g_j),
        )

    def with_params(a_mM, b_mM, capacity, *, affinity_share=2, mu_b=0.0):
        amt = np.array(base_p.amount_reference, copy=True)
        amt[row_a, 0] = float(a_mM)
        amt[row_b, 0] = float(b_mM)
        mu_arr = np.array([0.0, float(mu_b)], dtype=np.float64)
        p_mod = base_p._replace(
            amount_reference=amt,
            reaction_rate_constant=np.array([float(capacity)], dtype=np.float64),
            reaction_route_affinity_share=np.array([int(affinity_share)], dtype=np.int64),
            reaction_standard_mu_RT=mu_arr,
            reaction_route_gamma0=np.array([float(mu_b) / float(affinity_share)], dtype=np.float64),
        )
        return base_st, p_mod

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        saved = {}
        for cap_str, cap in (("1e308", 1e308), ("5e307", 5e307)):
            d_cap = Decimal(cap_str)
            d_a = Decimal("4")
            for b_str, b_val in (("3.96", 3.96), ("4.00", 4.00), ("4.04", 4.04)):
                d_b = Decimal(b_str)
                exact_net = float(d_cap * (d_a.sqrt() - d_b.sqrt()))
                exact_fwd = float(d_cap * d_a.sqrt() / (Decimal(1) + (d_b / d_a).sqrt()))
                exact_rev = float(d_cap * d_b.sqrt() / (Decimal(1) + (d_a / d_b).sqrt()))
                if cap == 1e308:
                    spec = parse_spec(_fr89_ab_world(4.0, b_val, cap, affinity_share=2))
                    state, p = get_model(spec.model).initial_values(spec)
                else:
                    state, p = with_params(4.0, b_val, cap, affinity_share=2)
                np_out, jax_out, g_b = eval_bound(state, p)
                saved[(cap, b_val)] = np_out
                for net_v, fwd_v, rev_v in (np_out, jax_out):
                    assert all(math.isfinite(v) for v in (net_v, fwd_v, rev_v))
                    assert fwd_v == pytest.approx(exact_fwd, rel=1e-12)
                    assert rev_v == pytest.approx(exact_rev, rel=1e-12)
                    if b_val == 4.00:
                        assert net_v == 0.0
                    else:
                        assert net_v == pytest.approx(exact_net, rel=1e-12)
                assert np.all(np.isfinite(g_b))
                assert float(g_b[0, 0]) == pytest.approx(+cap / (2.0 * math.sqrt(4.0)), rel=1e-12)
                assert float(g_b[1, 0]) == pytest.approx(-cap / (2.0 * math.sqrt(b_val)), rel=1e-12)

        # Halving-capacity linearity control at B = 3.96 and B = 4.04:
        for b_val in (3.96, 4.04):
            r_full, f_full, rv_full = saved[(1e308, b_val)]
            r_half, f_half, rv_half = saved[(5e307, b_val)]
            assert r_full == pytest.approx(2.0 * r_half, rel=1e-12)
            assert f_full == pytest.approx(2.0 * f_half, rel=1e-12)
            assert rv_full == pytest.approx(2.0 * rv_half, rel=1e-12)

        # Exact JAX autodiff equilibrium slope dJ/dB = -1/m, dJ/dA = +1/m for every share m=1..8:
        for m_share in range(1, species_reactions.MAX_AFFINITY_SHARE + 1):
            _, _, g_m = eval_bound(*with_params(1.0, 1.0, 1.0, affinity_share=m_share))
            assert float(g_m[0, 0]) == pytest.approx(+1.0 / m_share, rel=1e-14)
            assert float(g_m[1, 0]) == pytest.approx(-1.0 / m_share, rel=1e-14)

        # Extreme ps_y signs with log_scale > 700: tiny |ps_y| = 0.5e-300 and large |ps_y| = 1000.
        for mu_b, expected in ((-1e-300, 1e8), (1e-300, -1e8)):
            np_out, jax_out, _ = eval_bound(*with_params(4.0, 4.0, 1e308, mu_b=mu_b))
            assert np_out[0] == pytest.approx(expected, rel=1e-12)
            assert jax_out[0] == pytest.approx(expected, rel=1e-12)
        for mu_b, cap, expected in (
            (-2000.0, 1e306, 1e306),
            (2000.0, math.exp(703.0 - 1000.0), -math.exp(703.0)),
        ):
            np_out, jax_out, _ = eval_bound(*with_params(1.0, 1.0, cap, mu_b=mu_b))
            assert np_out[0] == pytest.approx(expected, rel=1e-12)
            assert jax_out[0] == pytest.approx(expected, rel=1e-12)

        # Sibling guards: (E1) MM V_max=1e200, c_S=1e200, K_M=1 -> 1e200 (not +Inf);
        # (E2/E3) disabled ideal_passive & driven at c=1e200, alpha=2 -> rate=0, finite affinity.
        raw_sib = rfx.species_world(("A", "B"), faces=False, dt=1e-2, end=1e-2)
        raw_sib["model"]["cells"][0]["volume_pL"] = 1.0
        raw_sib["model"]["cells"][0]["initial_amount_fmol"]["A"] = 1e200
        raw_sib["model"]["cells"][0]["initial_amount_fmol"]["B"] = 2e200
        listed_sib = [
            rfx.species("A", moieties={"m": 1}, mu=0.0),
            rfx.species("B", moieties={"m": 1}, mu=0.0),
        ]
        rxns_sib = [
            {
                "id": "ps_ref",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 1},
                "products": {"B": 1},
                "law": species_reactions.PASSIVE_SATURABLE_LAW,
                "catalyst": None,
                "max_rate_mM_per_s": 1.0,
                "saturation_mM": {"A": 1.0, "B": 1.0},
                "denominator": "common_modular",
                "affinity_share": 1,
                "factors": [],
            },
            {
                "id": "mm_big",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 1},
                "products": {"B": 1},
                "law": species_reactions.MICHAELIS_MENTEN,
                "catalyst": None,
                "max_rate_mM_per_s": 1e200,
                "saturation_mM": 1.0,
                "factors": [],
            },
            {
                "id": "ideal_hi",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 2},
                "products": {"B": 2},
                "law": species_reactions.PASSIVE_LAW,
                "forward_rate_per_s": 1.0,
                "factors": [],
            },
            {
                "id": "driven_hi",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 2},
                "products": {"B": 2},
                "law": species_reactions.MASS_ACTION,
                "rate_constant": 1.0,
                "factors": [],
            },
        ]
        spec_sib = parse_spec(
            rfx.with_reactions(
                raw_sib,
                listed_sib,
                rxns_sib,
                [(r["id"], None, [(0.0, 1.0)]) for r in rxns_sib],
                c0=1.0,
            )
        )
        st_sib, p_sib = get_model(spec_sib.model).initial_values(spec_sib)
        n_sib = species_reactions.node_amounts(st_sib, p_sib, xp=np)
        net_on = species_reactions._extended_network(p_sib, np.array([1.0, 1.0, 0.0, 0.0]), xp=np)
        r_sib, (f_sib, rv_sib) = species_reactions._extended_route_rates(
            n_sib, net_on, p_sib, xp=np, include_consumption=False
        )
        assert float(r_sib.rate[1]) == pytest.approx(1e200, rel=1e-12)
        assert float(r_sib.rate[2]) == 0.0 and float(r_sib.rate[3]) == 0.0
        assert float(f_sib[2]) == 0.0 and float(rv_sib[2]) == 0.0 and float(f_sib[3]) == 0.0
        assert float(r_sib.affinity[2]) == pytest.approx(-2.0 * math.log(2.0), rel=1e-12)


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


def test_driven_only_large_delta_mu_masks_passive_exponentials(bound):
    """Driven routes (mass_action, michaelis_menten at +/-1400 RT) and switched-off passive routes
    (multiplier == 0 at +1400 RT or extreme log(a), both idle and co-located with an active driven
    route) must mask passive exponentials so observe, half_step, stage_report, and compiled CPU
    JAX (+ grad) emit zero RuntimeWarnings, keep finite readouts/affinities, preserve passive
    m == 0 affinities bit-for-bit, and match an identical delta_mu_RT == 0 control bitwise on
    conserved stocks and extents."""
    import jax
    import jax.numpy as jnp

    from cells.laws.reactions.mass_action import reversible_flux_entries

    jax.config.update("jax_enable_x64", True)

    def make_network(
        reactions, controls, *, mu_p=1400.0, c0=1.0, extra=("P",), species=None, profile=None
    ):
        sp = (
            [
                rfx.species("S", moieties={"m": 1}, mu=0.0),
                rfx.species("P", moieties={"m": 1}, mu=float(mu_p)),
            ]
            if species is None
            else species
        )
        prof = dict(S=dict(cell_0=1.0), P=dict(cell_0=1.0)) if profile is None else profile
        raw = rfx.face_free_network(
            extra,
            sp,
            reactions,
            controls,
            profile=prof,
            end=0.01,
            dt=0.001,
            c0=c0,
        )
        spec = parse_spec(raw)
        model = get_model(spec.model)
        state, p = model.initial_values(spec)
        return spec, model, model.operators[0], state, p

    def make_driven(mu_p):
        return make_network(
            [rfx.mass_action("drive", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0)],
            rfx.always(["drive"]),
            mu_p=mu_p,
        )

    spec_hi, model, op, state, p_hi = make_driven(1400.0)
    spec_lo, _, _, _, p_lo = make_driven(-1400.0)
    spec_0, _, _, _, p_0 = make_driven(0.0)
    p_hi_k0 = p_hi._replace(reaction_rate_constant=np.array([0.0], dtype=np.float64))
    p_lo_k0 = p_lo._replace(reaction_rate_constant=np.array([0.0], dtype=np.float64))
    h = 0.0005
    ctrl_on = control(p_hi, [1.0])
    ctrl_off = control(p_hi, [0.0])

    # Co-located switched-off passive + active driven network (also backs the single JAX compile).
    spec_mix, model_mix, op_mix, st_mix, p_mix = make_network(
        [
            rfx.passive("rev_off", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0),
            rfx.mass_action("drive_on", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0),
        ],
        [("rev_off", None, [(0.0, 0.0)]), ("drive_on", None, [(0.0, 1.0)])],
        mu_p=1400.0,
    )
    st_mix_j = type(st_mix)(*(jnp.asarray(v) for v in st_mix))
    p_mix_j = type(p_mix)(*(jnp.asarray(v) for v in p_mix))

    @jax.jit
    def eval_jax(mu_rt, rate_k, mult_j, law):
        pj = p_mix_j._replace(
            reaction_standard_mu_RT=mu_rt,
            reaction_rate_constant=rate_k,
            reaction_route_law=law,
        )
        net_j = species_reactions.network(pj, mult_j, xp=jnp)
        n_j = species_reactions.node_amounts(st_mix_j, pj, xp=jnp)

        def rate_and_aff(amt):
            r = species_reactions.route_rates(amt, net_j, pj, xp=jnp)
            return jnp.sum(r.rate), (r.rate, r.affinity)

        (_, (rates_j, affs_j)), grad_n = jax.value_and_grad(rate_and_aff, has_aux=True)(n_j)
        st_next, ok = op_mix.half_step(
            st_mix_j, h, SimpleNamespace(reaction_multiplier=mult_j), pj, xp=jnp
        )
        return (
            st_next.amount_increment,
            st_next.reaction_extent_fmol,
            st_next.reaction_standard_energy_pJ,
            st_next.reaction_work_pJ,
            ok,
            rates_j,
            affs_j,
            grad_n,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. Host NumPy: driven-only mass_action at delta_mu_RT = +1400 and -1400 vs 0 control.
        obs_0 = op.observe({}, state, ctrl_on, p_0, None, model, spec_0)
        st_0, ok_0 = op.half_step(state, h, ctrl_on, p_0, xp=np)
        assert bool(ok_0)
        for spec_c, p_c, p_k0 in ((spec_hi, p_hi, p_hi_k0), (spec_lo, p_lo, p_lo_k0)):
            obs_c = op.observe({}, state, ctrl_on, p_c, None, model, spec_c)
            assert np.all(np.isfinite(obs_c["reaction_rate_fmol_per_s"]))
            assert np.all(np.isfinite(obs_c["reaction_affinity_RT"]))
            assert float(obs_c["reaction_affinity_RT"][0]) == 0.0
            assert bits(obs_c["reaction_rate_fmol_per_s"]) == bits(
                obs_0["reaction_rate_fmol_per_s"]
            )
            assert bits(obs_c["reaction_affinity_RT"]) == bits(obs_0["reaction_affinity_RT"])

            st_c, ok_c = op.half_step(state, h, ctrl_on, p_c, xp=np)
            assert bool(ok_c)
            for field in (
                "amount_increment",
                "reaction_extent_fmol",
                "reaction_produced_fmol",
                "reaction_consumed_fmol",
            ):
                assert bits(getattr(st_c, field)) == bits(getattr(st_0, field)), field
            assert math.isfinite(float(st_c.reaction_standard_energy_pJ[0]))
            assert math.isfinite(float(st_c.reaction_work_pJ[0]))
            bal = model.balances(st_c, p_c)
            for ledger in ("local", "outside", "total"):
                assert float(np.max(np.abs(bal[ledger]))) == 0.0, ledger
            model.check_values(st_c, spec_c, steps=[1])

            rep_c = species_reactions.stage_report(state, ctrl_on, p_c, 2 * h)
            assert rep_c["admitted"] and rep_c["valid"]

            # Zero-rate and zero-multiplier driven routes (0 * inf = NaN without guard).
            for p_case, ctrl_case in ((p_k0, ctrl_on), (p_c, ctrl_off)):
                obs_z = op.observe({}, state, ctrl_case, p_case, None, model, spec_c)
                assert float(obs_z["reaction_rate_fmol_per_s"][0]) == 0.0
                assert float(obs_z["reaction_affinity_RT"][0]) == 0.0
                st_z, ok_z = op.half_step(state, h, ctrl_case, p_case, xp=np)
                assert bool(ok_z)
                assert float(st_z.reaction_extent_fmol[0]) == 0.0
                assert bits(st_z.amount_increment) == bits(state.amount_increment)

        # 2. Host NumPy: driven-only michaelis_menten at +/-1400 RT vs 0 control (zero extra JIT).
        def make_mm(mu_p):
            return make_network(
                [
                    rfx.michaelis_menten(
                        "mm_plain", {"cells": ["cell_0"]}, "S", {"P": 1}, 1.0, 0.5, catalyst=None
                    ),
                    rfx.michaelis_menten(
                        "mm_cat", {"outside": ["ecs_0"]}, "S", {"P": 1}, 1.2, 0.5, catalyst="E"
                    ),
                ],
                rfx.always(["mm_plain", "mm_cat"]),
                extra=("P", "E"),
                species=[
                    rfx.species("S", moieties={"m": 1}, mu=0.0),
                    rfx.species("P", moieties={"m": 1}, mu=float(mu_p)),
                    rfx.species("E", moieties={"e": 1}, mu=0.0),
                ],
                profile=dict(
                    S=dict(cell_0=1.0, ecs_0=0.8),
                    P=dict(cell_0=1.0, ecs_0=0.7),
                    E=dict(cell_0=0.5, ecs_0=0.5),
                ),
            )

        spec_mm0, model_mm, op_mm, st_mm, p_mm0 = make_mm(0.0)
        ctrl_mm = control(p_mm0, [1.0, 1.0])
        obs_mm0 = op_mm.observe({}, st_mm, ctrl_mm, p_mm0, None, model_mm, spec_mm0)
        st_mm0, ok_mm0 = op_mm.half_step(st_mm, h, ctrl_mm, p_mm0, xp=np)
        assert bool(ok_mm0)
        for mu_mm in (1400.0, -1400.0):
            spec_mm, _, _, _, p_mm = make_mm(mu_mm)
            obs_mm = op_mm.observe({}, st_mm, ctrl_mm, p_mm, None, model_mm, spec_mm)
            assert np.all(np.isfinite(obs_mm["reaction_rate_fmol_per_s"]))
            assert np.all(obs_mm["reaction_affinity_RT"] == 0.0)
            assert bits(obs_mm["reaction_rate_fmol_per_s"]) == bits(
                obs_mm0["reaction_rate_fmol_per_s"]
            )
            st_mm_next, ok_mm = op_mm.half_step(st_mm, h, ctrl_mm, p_mm, xp=np)
            assert bool(ok_mm)
            for field in (
                "amount_increment",
                "extracellular_amount_increment",
                "reaction_extent_fmol",
            ):
                assert bits(getattr(st_mm_next, field)) == bits(getattr(st_mm0, field)), field
            bal_mm = model_mm.balances(st_mm_next, p_mm)
            for ledger in ("local", "outside", "total"):
                assert float(np.max(np.abs(bal_mm[ledger]))) == 0.0, ledger
            model_mm.check_values(st_mm_next, spec_mm, steps=[1])
            rep_mm = species_reactions.stage_report(st_mm, ctrl_mm, p_mm, 2 * h)
            assert rep_mm["admitted"] and rep_mm["valid"]

        # 3. Host NumPy: switched-off passive (m == 0) at +1400 RT and extreme log(a), idle and
        #    co-located with an active driven route.
        for mu_p, c0, stoich, expected_aff in (
            (1400.0, 1.0, 1, -1400.0),
            (0.0, 1e-120, 3, 0.0),
        ):
            spec_poff, model_poff, op_poff, st_poff, p_poff = make_network(
                [rfx.passive("rev_off", {"cells": ["cell_0"]}, {"S": stoich}, {"P": stoich}, 1.0)],
                [("rev_off", None, [(0.0, 0.0)])],
                mu_p=mu_p,
                c0=c0,
            )
            ctrl_poff = control(p_poff, [0.0])
            obs_poff = op_poff.observe({}, st_poff, ctrl_poff, p_poff, None, model_poff, spec_poff)
            assert float(obs_poff["reaction_rate_fmol_per_s"][0]) == 0.0
            assert float(obs_poff["reaction_affinity_RT"][0]) == expected_aff
            # D136 bitwise idleness (planted -0.0 kept).
            planted_inc = st_poff.amount_increment.copy()
            planted_inc[row(spec_poff, "S"), 0] = -0.0
            planted_work = st_poff.reaction_work_pJ.copy()
            planted_work[0] = -0.0
            st_planted = st_poff._replace(
                amount_increment=planted_inc, reaction_work_pJ=planted_work
            )
            st_poff_next, ok_poff = op_poff.half_step(st_planted, h, ctrl_poff, p_poff, xp=np)
            assert bool(ok_poff)
            for a, b in zip(st_poff_next, st_planted, strict=True):
                assert bits(a) == bits(b)
            rep_poff = species_reactions.stage_report(st_poff, ctrl_poff, p_poff, 2 * h)
            assert rep_poff["admitted"] and rep_poff["valid"] and rep_poff["max_hL"] == 0.0

        # Co-located switched-off passive (m == 0, dmu = +1400) + active driven route (m == 1).
        ctrl_mix = control(p_mix, [0.0, 1.0])
        obs_mix = op_mix.observe({}, st_mix, ctrl_mix, p_mix, None, model_mix, spec_mix)
        assert float(obs_mix["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(obs_mix["reaction_affinity_RT"][0]) == -1400.0
        assert bits(obs_mix["reaction_rate_fmol_per_s"][1]) == bits(
            obs_0["reaction_rate_fmol_per_s"][0]
        )
        assert float(obs_mix["reaction_affinity_RT"][1]) == 0.0
        st_mix_next, ok_mix = op_mix.half_step(st_mix, h, ctrl_mix, p_mix, xp=np)
        assert bool(ok_mix)
        assert float(st_mix_next.reaction_extent_fmol[0]) == 0.0
        assert bits(st_mix_next.reaction_extent_fmol[1]) == bits(st_0.reaction_extent_fmol[0])
        assert bits(st_mix_next.amount_increment) == bits(st_0.amount_increment)
        assert math.isfinite(float(st_mix_next.reaction_standard_energy_pJ[0]))
        assert math.isfinite(float(st_mix_next.reaction_work_pJ[0]))
        bal_mix = model_mix.balances(st_mix_next, p_mix)
        for ledger in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal_mix[ledger]))) == 0.0, ledger
        model_mix.check_values(st_mix_next, spec_mix, steps=[1])
        rep_mix = species_reactions.stage_report(st_mix, ctrl_mix, p_mix, 2 * h)
        assert rep_mix["admitted"] and rep_mix["valid"]

        # 4. Compiled CPU JAX (single compile, dynamic law/mu/k/m): driven-only (+/-1400, k=0, m=0),
        #    idle switched-off passive (+1400), and co-located switched-off passive + active driven.
        mu_hi_j = jnp.array([0.0, 1400.0], dtype=jnp.float64)
        mu_lo_j = jnp.array([0.0, -1400.0], dtype=jnp.float64)
        mu_0_j = jnp.array([0.0, 0.0], dtype=jnp.float64)
        k11_j = jnp.array([1.0, 1.0], dtype=jnp.float64)
        k00_j = jnp.array([0.0, 0.0], dtype=jnp.float64)
        m10_j = jnp.array([1.0, 0.0], dtype=jnp.float64)
        m01_j = jnp.array([0.0, 1.0], dtype=jnp.float64)
        m00_j = jnp.array([0.0, 0.0], dtype=jnp.float64)
        law_dd_j = jnp.array(
            [species_reactions.DRIVEN_MASS_ACTION, species_reactions.DRIVEN_MASS_ACTION],
            dtype=jnp.int64,
        )
        law_pd_j = jnp.array(
            [species_reactions.PASSIVE, species_reactions.DRIVEN_MASS_ACTION], dtype=jnp.int64
        )

        # Driven-only +1400 and -1400 vs 0 control.
        inc_0, ext_0, _, _, ok_j0, r_j0, a_j0, g_j0 = eval_jax(mu_0_j, k11_j, m10_j, law_dd_j)
        assert bool(ok_j0)
        for mu_j in (mu_hi_j, mu_lo_j):
            inc_d, ext_d, std_d, wrk_d, ok_jd, r_jd, a_jd, g_jd = eval_jax(
                mu_j, k11_j, m10_j, law_dd_j
            )
            assert bool(ok_jd)
            assert np.all(np.isfinite(np.asarray(r_jd))) and np.all(np.asarray(a_jd) == 0.0)
            assert math.isfinite(float(std_d[0])) and math.isfinite(float(wrk_d[0]))
            assert bits(r_jd) == bits(r_j0) and bits(a_jd) == bits(a_j0)
            assert bits(inc_d) == bits(inc_0) and bits(ext_d) == bits(ext_0)
            assert np.all(np.isfinite(np.asarray(g_jd))) and bits(g_jd) == bits(g_j0)

        # Driven-only zero-rate and zero-multiplier at +1400 RT.
        for k_case, m_case in ((k00_j, m10_j), (k11_j, m00_j)):
            inc_z, ext_z, _, _, ok_jz, r_jz, a_jz, g_jz = eval_jax(
                mu_hi_j, k_case, m_case, law_dd_j
            )
            assert bool(ok_jz)
            assert np.all(np.asarray(r_jz) == 0.0) and np.all(np.asarray(a_jz) == 0.0)
            assert np.all(np.asarray(ext_z) == 0.0) and bits(inc_z) == bits(st_mix.amount_increment)
            assert np.all(np.isfinite(np.asarray(g_jz))) and np.all(np.asarray(g_jz) == 0.0)

        # Switched-off passive idle at +1400 RT (m == [0, 0]).
        inc_pi, ext_pi, std_pi, wrk_pi, ok_pi, r_pi, a_pi, g_pi = eval_jax(
            mu_hi_j, k11_j, m00_j, law_pd_j
        )
        assert bool(ok_pi)
        assert np.all(np.asarray(r_pi) == 0.0) and bool(np.signbit(float(r_pi[0])))
        assert float(a_pi[0]) == -1400.0 and float(a_pi[1]) == 0.0
        assert np.all(np.asarray(ext_pi) == 0.0) and bits(inc_pi) == bits(st_mix.amount_increment)
        assert float(std_pi[0]) == 0.0 and float(wrk_pi[0]) == 0.0
        assert np.all(np.isfinite(np.asarray(g_pi))) and np.all(np.asarray(g_pi) == 0.0)

        # Explicit k_passive == 0.0 with m == 1.0 at +1400 RT (host + compiled JAX, -0.0 parity).
        p_mix_k0 = p_mix._replace(reaction_rate_constant=np.array([0.0, 1.0], dtype=np.float64))
        n_mix_np = species_reactions.node_amounts(st_mix, p_mix_k0, xp=np)
        r_pk0_np = species_reactions.route_rates(
            n_mix_np,
            species_reactions.network(p_mix_k0, np.array([1.0, 0.0]), xp=np),
            p_mix_k0,
            xp=np,
        )
        assert float(r_pk0_np.rate[0]) == 0.0 and bool(np.signbit(float(r_pk0_np.rate[0])))
        assert float(r_pk0_np.affinity[0]) == -1400.0
        st_pk0, ok_pk0 = op_mix.half_step(st_mix, h, control(p_mix_k0, [1.0, 0.0]), p_mix_k0, xp=np)
        assert bool(ok_pk0) and float(st_pk0.reaction_extent_fmol[0]) == 0.0
        _, ext_pk0_j, _, _, ok_pk0_j, r_pk0_j, a_pk0_j, g_pk0_j = eval_jax(
            mu_hi_j, jnp.array([0.0, 1.0], dtype=jnp.float64), m10_j, law_pd_j
        )
        assert bool(ok_pk0_j) and float(ext_pk0_j[0]) == 0.0
        assert float(r_pk0_j[0]) == 0.0 and bool(np.signbit(float(r_pk0_j[0])))
        assert float(a_pk0_j[0]) == -1400.0
        assert np.all(np.isfinite(np.asarray(g_pk0_j))) and np.all(np.asarray(g_pk0_j) == 0.0)

        # Active passive whose k_passive * multiplier underflows float64 (1e-200 * 1e-200 == 0.0)
        # while dmu0 = 400 * ln(10) gives representable reverse flux -1.0 fmol/s (log-space), and
        # unrepresentable overflow at dmu0 = 2000 fails closed cleanly with 0 warnings (host + JAX).
        dmu_400 = 400.0 * math.log(10.0)
        p_uf = p_mix._replace(
            reaction_standard_mu_RT=np.array([0.0, dmu_400], dtype=np.float64),
            reaction_rate_constant=np.array([1e-200, 1.0], dtype=np.float64),
        )
        m_uf = np.array([1e-200, 0.0], dtype=np.float64)
        net_uf = species_reactions.network(p_uf, m_uf, xp=np)
        assert float(net_uf.passive_scale[0]) == 0.0  # Float64 product underflow.
        r_uf, (f_uf, rv_uf) = species_reactions.route_rates(
            n_mix_np, net_uf, p_uf, xp=np, one_way=True
        )
        assert float(r_uf.rate[0]) == pytest.approx(-1.0, rel=1e-12)
        assert float(f_uf[0]) == 0.0 and float(rv_uf[0]) == pytest.approx(1.0, rel=1e-12)
        st_uf, ok_uf = op_mix.half_step(st_mix, h, control(p_uf, m_uf), p_uf, xp=np)
        assert bool(ok_uf)
        expected_ext_uf = -h * (1.0 - 0.5 * h + h * h / 6.0)
        assert float(st_uf.reaction_extent_fmol[0]) == pytest.approx(expected_ext_uf, rel=1e-12)
        bal_uf = model_mix.balances(st_uf, p_uf)
        for ledger in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal_uf[ledger]))) == 0.0, ledger
        assert abs(float(bal_uf["energy"])) <= 1e-12
        _, ext_uf_j, _, _, ok_uf_j, r_uf_j, _, g_uf_j = eval_jax(
            jnp.array([0.0, dmu_400], dtype=jnp.float64),
            jnp.array([1e-200, 1.0], dtype=jnp.float64),
            jnp.array([1e-200, 0.0], dtype=jnp.float64),
            law_pd_j,
        )
        assert bool(ok_uf_j)
        assert float(r_uf_j[0]) == pytest.approx(-1.0, rel=1e-12)
        assert float(ext_uf_j[0]) == pytest.approx(expected_ext_uf, rel=1e-12)
        assert np.all(np.isfinite(np.asarray(g_uf_j)))

        p_ov = p_uf._replace(reaction_standard_mu_RT=np.array([0.0, 2000.0], dtype=np.float64))
        _, ok_ov = op_mix.half_step(st_mix, h, control(p_ov, m_uf), p_ov, xp=np)
        assert not bool(ok_ov)
        _, _, _, _, ok_ov_j, _, _, _ = eval_jax(
            jnp.array([0.0, 2000.0], dtype=jnp.float64),
            jnp.array([1e-200, 1.0], dtype=jnp.float64),
            jnp.array([1e-200, 0.0], dtype=jnp.float64),
            law_pd_j,
        )
        assert not bool(ok_ov_j)

        # ExtendedLocalSpeciesReactions shares the same log-space underflow & overflow handling
        # (including dmu0 = 200*ln(10) where |rev_log| <= 700 yet passive_scale == 0.0).
        _, _, _, st_uf_e, p_uf_e = make_network(
            [
                rfx.passive("rev_id", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1e-200),
                {
                    "id": "rev_ps",
                    "sites": {"cells": ["cell_0"]},
                    "reactants": {"S": 1},
                    "products": {"P": 1},
                    "law": species_reactions.PASSIVE_SATURABLE_LAW,
                    "catalyst": None,
                    "max_rate_mM_per_s": 1e-200,
                    "saturation_mM": {},
                    "denominator": "common_modular",
                    "affinity_share": 1,
                    "factors": [],
                },
            ],
            [("rev_id", None, [(0.0, 1e-200)]), ("rev_ps", None, [(0.0, 1e-200)])],
            mu_p=dmu_400,
        )
        n_uf_e = species_reactions.node_amounts(st_uf_e, p_uf_e, xp=np)
        m_uf_e = np.array([1e-200, 1e-200], dtype=np.float64)
        for dmu_e, expected_r in ((dmu_400, -1.0), (200.0 * math.log(10.0), -1e-200)):
            pe = p_uf_e._replace(
                reaction_standard_mu_RT=np.array([0.0, dmu_e], dtype=np.float64),
                reaction_route_gamma0=np.array([0.0, dmu_e], dtype=np.float64),
            )
            re_out, _ = species_reactions._extended_route_rates(
                n_uf_e, species_reactions._extended_network(pe, m_uf_e, xp=np), pe, xp=np
            )
            assert float(re_out.rate[0]) == pytest.approx(expected_r, rel=1e-12)
            assert float(re_out.rate[1]) == pytest.approx(expected_r, rel=1e-12)

        # Switched-off passive (+1400 RT, m == 0) co-located with active driven route (m == 1).
        inc_m0, ext_m0, _, _, ok_m0, r_m0, a_m0, g_m0 = eval_jax(mu_0_j, k11_j, m01_j, law_pd_j)
        inc_mh, ext_mh, std_mh, wrk_mh, ok_mh, r_mh, a_mh, g_mh = eval_jax(
            mu_hi_j, k11_j, m01_j, law_pd_j
        )
        assert bool(ok_m0) and bool(ok_mh)
        assert float(r_mh[0]) == 0.0 and float(a_mh[0]) == -1400.0 and float(a_mh[1]) == 0.0
        assert float(ext_mh[0]) == 0.0
        assert bits(r_mh[1]) == bits(r_m0[1]) and bits(ext_mh[1]) == bits(ext_m0[1])
        assert bits(inc_mh) == bits(inc_m0)
        assert math.isfinite(float(std_mh[0])) and math.isfinite(float(wrk_mh[0]))
        assert np.all(np.isfinite(np.asarray(g_mh))) and bits(g_mh) == bits(g_m0)

        # 5. Passive route with multiplier == 0 keeps reaction_affinity_RT intact in observe.
        spec_b, model_b, op_b, st_b, p_b = bound
        obs_b_on = op_b.observe({}, st_b, control(p_b, np.ones(5)), p_b, None, model_b, spec_b)
        obs_b_off = op_b.observe({}, st_b, control(p_b, np.zeros(5)), p_b, None, model_b, spec_b)
        assert float(obs_b_off["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(obs_b_off["reaction_affinity_RT"][0]) != 0.0
        assert bits(obs_b_off["reaction_affinity_RT"][0]) == bits(
            obs_b_on["reaction_affinity_RT"][0]
        )

    # 6. Non-vacuous planted unmasked check: calling reversible_flux_entries unmasked overflows exp.
    net_hi = species_reactions.network(p_hi, np.array([1.0]), xp=np)
    n_hi = species_reactions.node_amounts(state, p_hi, xp=np)
    unmasked_log_a = np.log(
        n_hi[net_hi.entry_row, net_hi.node[:, None]]
        / (net_hi.route_volume * p_hi.reaction_standard_concentration_mM)[:, None]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="overflow encountered in exp"):
            reversible_flux_entries(
                unmasked_log_a,
                net_hi.entry_alpha,
                net_hi.entry_beta,
                net_hi.delta_mu_RT,
                net_hi.passive_scale,
                xp=np,
            )


def test_passive_mixed_heat_sign_and_equilibrium_autodiff():
    """Regressions for Findings 4, 10, 11 (extreme edge blockers) & 12 on classic and FR-89
    reactions:
    (1) On the 4-species mixed passive+driven counterexample where nonreversing == True yet raw
        endpoint share < 0, the FIRST half-step books non-negative stage quadrature (never negative
        share), checked directly on route_heat independently of full-step energy closure;
    (2) On S <-> P with unit amounts and rates (h = 0.05 s), jax.grad of the half-step extent wrt
        initial S matches centered finite differences and the exact 3rd-order SSPRK(3,3) tangent
        h * (1 - h + 2/3 h^2) = 0.04758333333 at exact equilibrium (S == P, flux == 0.0) and on
        both sides (S < P, S > P);
    (3) Under warnings.simplefilter("error"): Finding 10 intermediate subnormal underflow in
        _safe_scale_product (m = 1e-200, k = 1e200, c0 = 3e-124 mM and all 24 factor permutations +
        signed/overflow recovery) matches exact rate 1.0 and half-step extent 0.047583333333 on
        NumPy and compiled CPU JAX (finite exact jax.grad wrt (S, P, k, m)) across classic and
        FR-89 (common_modular & independent); plus compiled CPU JAX value_and_grad on log-space
        2S <-> P equilibrium (S = 1e200, P = 1, k = m = 1e-200, dmu0 = 400*ln(10) -> (2e-200, -1)),
        FR-89 half_step/stage_report at dmu0 = 2000 / -400*ln(10), both-inf fluxes for all three
        affinity signs (+ scale-product overflow), classic passive masking of driven exp/multiply
        (V = 1e-200, S = k = 1e200), and divided_potential extreme-activity steps (S = 1e-200,
        P = 1e200)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    cell = {"cells": ["cell_0"]}

    # --- Finding 4: classic LocalSpeciesReactions 4-species mixed passive+driven counterexample ---
    names = ("A", "B", "C", "D")
    n0 = [0.2040836628907579, 0.2641417585238525, 0.0599052425476627, 18.3039462501608]
    q_mat = [
        [-0.0877650964586264, 0.1382447307581076, 0.20802501486099645, 0.04865943922441259],
        [0.018003132974609475, -0.3414044407634149, 0.25968913819404515, 0.08282119448951432],
        [0.04260440815372779, 0.11073818621476413, -0.4835422910634544, 0.15958591271082495],
        [0.02715755533028914, 0.0924215237905432, 0.01582813800841282, -0.2910665464247518],
    ]
    raw4 = rfx.species_world(names, faces=False, dt=2.0, end=2.0)
    raw4["model"]["cells"][0]["volume_pL"] = 1.0
    for s_name, amt in zip(names, n0, strict=True):
        raw4["model"]["cells"][0]["initial_amount_fmol"][s_name] = amt
    listed4 = [
        rfx.species("A", moieties={"u": 1}, mu=0.0),
        rfx.species("B", moieties={"u": 1}, mu=0.0),
        rfx.species("C", moieties={"u": 1}, mu=-3.15),
        rfx.species("D", moieties={"u": 1}, mu=0.0),
    ]
    rxns4 = [rfx.passive("passive_abcd", cell, {"A": 1, "B": 1}, {"C": 1, "D": 1}, 0.001)]
    for i in range(4):
        for j in range(4):
            if i != j:
                rxns4.append(
                    rfx.mass_action(
                        f"q_{j}_to_{i}", cell, {names[j]: 1}, {names[i]: 1}, q_mat[i][j]
                    )
                )
    raw4 = rfx.with_reactions(
        raw4, listed4, rxns4, [(r["id"], None, [(0.0, 1.0)]) for r in rxns4], c0=1.0
    )
    spec4 = parse_spec(raw4)
    model4 = get_model(spec4.model)
    assert type(model4.operators[0]) is species_reactions.LocalSpeciesReactions
    st4, p4 = model4.initial_values(spec4)
    m4 = np.ones(len(rxns4), dtype=np.float64)
    h4 = 1.0
    step4 = species_reactions.half_step_terms(st4, m4, h4, p4, xp=np)
    rt = float(1e-3 * species_reactions.R * p4.temperature)
    net4 = species_reactions.network(p4, m4, xp=np)
    n4 = species_reactions.node_amounts(st4, p4, xp=np)
    pot4 = species_reactions.divided_potential(n4, step4.dn, net4, xp=np)
    raw_share = float(
        -step4.extent[0] * np.sum(net4.entry_nu[0] * pot4[net4.entry_row[0], net4.node[0]])
    )
    quad4 = float(
        h4
        * rt
        * (
            step4.rates[0][0] * step4.affinities[0][0]
            + step4.rates[1][0] * step4.affinities[1][0]
            + 4.0 * step4.rates[2][0] * step4.affinities[2][0]
        )
        / 6.0
    )
    assert raw_share / rt == pytest.approx(-6.083023969e-6, rel=1e-6)
    assert quad4 / rt == pytest.approx(+8.276835388e-6, rel=1e-6)
    assert bool(step4.valid) and bool(step4.mixed[0]) and bool(step4.nonreversing[0])
    assert float(step4.route_heat[0]) >= 0.0
    assert float(step4.route_heat[0]) == pytest.approx(quad4, rel=1e-12)
    assert float(step4.heat[0]) == pytest.approx(quad4, rel=1e-12)
    assert float(step4.work[0] - step4.heat[0] - step4.free_energy[0]) == pytest.approx(
        0.0, abs=1e-14
    )

    # --- Finding 12: JAX autodiff of 1-route S <-> P half-step extent at equilibrium & sides ---
    raw12 = rfx.face_free_network(
        ("P",),
        [rfx.species("S", moieties={"m": 1}, mu=0.0), rfx.species("P", moieties={"m": 1}, mu=0.0)],
        [rfx.passive("eq", cell, {"S": 1}, {"P": 1}, 1.0)],
        [("eq", None, [(0.0, 1.0)])],
        profile=dict(S=dict(cell_0=1.0), P=dict(cell_0=1.0)),
        end=0.1,
        dt=0.1,
        c0=1.0,
    )
    spec12 = parse_spec(raw12)
    model12 = get_model(spec12.model)
    op12 = model12.operators[0]
    st12, p12 = model12.initial_values(spec12)
    st12_j = type(st12)(*(jnp.asarray(v) for v in st12))
    p12_j = type(p12)(*(jnp.asarray(v) for v in p12))
    s_row, p_row = row(spec12, "S"), row(spec12, "P")
    h12 = 0.05
    exact_tangent = h12 * (1.0 - h12 + (2.0 / 3.0) * h12 * h12)

    @jax.jit
    def eval_classic_jax(s0, p0, k0, m0, c0_val, s2, p2):
        def ext_and_rate(sv, pv, kv, mv):
            pj = p12_j._replace(
                amount_reference=p12_j.amount_reference.at[s_row, 0].set(sv).at[p_row, 0].set(pv),
                reaction_rate_constant=jnp.array([kv], dtype=jnp.float64),
                reaction_standard_concentration_mM=jnp.asarray(c0_val, dtype=jnp.float64),
            )
            mj = jnp.array([mv], dtype=jnp.float64)
            step = species_reactions.half_step_terms(st12_j, mj, h12, pj, xp=jnp)
            return step.extent[0], (step.rates[0][0], step.valid)

        def rate_2sp(sv, pv):
            pj = p_2j._replace(
                amount_reference=p_2j.amount_reference.at[s2_row, 0].set(sv).at[p2_row, 0].set(pv)
            )
            n = species_reactions.node_amounts(st_2j, pj, xp=jnp)
            net = species_reactions.network(pj, jnp.array([1e-200], dtype=jnp.float64), xp=jnp)
            return species_reactions.route_rates(n, net, pj, xp=jnp).rate[0]

        return (
            jax.value_and_grad(ext_and_rate, argnums=(0, 1, 2, 3), has_aux=True)(s0, p0, k0, m0),
            jax.value_and_grad(rate_2sp, argnums=(0, 1))(s2, p2),
        )

    @jax.jit
    def eval_safe_prod_jax(a, b, c, d):
        return jax.value_and_grad(
            lambda x0, x1, x2, x3: species_reactions._safe_scale_product(
                x0, x1, x2, x3, xp=jnp
            )[0],
            argnums=(0, 1, 2, 3),
        )(a, b, c, d)

    @jax.jit
    def eval_safe_prod2_jax(a, b):
        return jax.value_and_grad(
            lambda x0, x1: species_reactions._safe_scale_product(x0, x1, xp=jnp)[0],
            argnums=(0, 1),
        )(a, b)

    dmu_400 = 400.0 * math.log(10.0)
    raw_2sp = rfx.face_free_network(
        ("P",),
        [
            rfx.species("S", moieties={"m": 1}, mu=0.0),
            rfx.species("P", moieties={"m": 2}, mu=dmu_400),
        ],
        [rfx.passive("dim", cell, {"S": 2}, {"P": 1}, 1e-200)],
        [("dim", None, [(0.0, 1e-200)])],
        profile=dict(S=dict(cell_0=1e200), P=dict(cell_0=1.0)),
        end=0.1,
        dt=0.1,
        c0=1.0,
    )
    spec_2sp = parse_spec(raw_2sp)
    model_2sp = get_model(spec_2sp.model)
    op_2sp = model_2sp.operators[0]
    st_2sp, p_2sp = model_2sp.initial_values(spec_2sp)
    s2_row, p2_row = row(spec_2sp, "S"), row(spec_2sp, "P")
    st_2j = type(st_2sp)(*(jnp.asarray(v) for v in st_2sp))
    p_2j = type(p_2sp)(*(jnp.asarray(v) for v in p_2sp))

    eq_rate = species_reactions.route_rates(
        species_reactions.node_amounts(st12, p12, xp=np),
        species_reactions.network(p12, np.array([1.0]), xp=np),
        p12,
        xp=np,
    ).rate[0]
    assert float(eq_rate) == 0.0
    eps = 1e-6
    s2_eq, p2_eq = jnp.float64(1e200), jnp.float64(1.0)
    one_j = jnp.float64(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for s_val in (0.8, 1.0, 1.2):
            ((ext_val, _), grads_12), (val_2sp, (gs_2sp, gp_2sp)) = eval_classic_jax(
                jnp.float64(s_val), one_j, one_j, one_j, one_j, s2_eq, p2_eq
            )
            ((ext_p, _), _), _ = eval_classic_jax(
                jnp.float64(s_val + eps), one_j, one_j, one_j, one_j, s2_eq, p2_eq
            )
            ((ext_m, _), _), _ = eval_classic_jax(
                jnp.float64(s_val - eps), one_j, one_j, one_j, one_j, s2_eq, p2_eq
            )
            fd = (float(ext_p) - float(ext_m)) / (2.0 * eps)
            grad_val = grads_12[0]
            if s_val == 1.0:
                assert float(ext_val) == 0.0
                # Blocker 3: log-space 2S <-> P equilibrium JAX AD (no driven-branch NaN poisoning).
                assert float(val_2sp) == 0.0
                assert float(gs_2sp) == pytest.approx(2e-200, rel=1e-12)
                assert float(gp_2sp) == pytest.approx(-1.0, rel=1e-12)
            assert abs(float(grad_val) - exact_tangent) < 1e-10
            assert abs(float(grad_val) - fd) < 1e-10

        # Finding 10: intermediate subnormal underflow in _safe_scale_product (m=1e-200, k=1e200,
        # c0=3e-124 mM) on NumPy + compiled CPU JAX (+ exact finite jax.grad wrt (S, P, k, m)),
        # all 24 permuted factor orders (forward + reverse-AD suffix guards), reverse-overflow
        # tuples, signed/ordinary zero preservation, and subnormal DAZ/FTZ NaN-free AD + parity.
        tiny_normal = species_reactions.TINY_NORMAL
        d_ext_d_alpha = h12 - 2.0 * h12 * h12 + 2.0 * h12 * h12 * h12
        for s_f10, exp_r10, exp_e10, exp_gk, exp_gm in (
            (2.0, 1.0, exact_tangent, d_ext_d_alpha * 1e-200, d_ext_d_alpha * 1e200),
            (1.0, 0.0, 0.0, 0.0, 0.0),
        ):
            ((ext_f10, (rate_f10, ok_f10)), g_f10), _ = eval_classic_jax(
                jnp.float64(s_f10),
                one_j,
                jnp.float64(1e200),
                jnp.float64(1e-200),
                jnp.float64(3e-124),
                s2_eq,
                p2_eq,
            )
            assert bool(ok_f10)
            assert float(rate_f10) == pytest.approx(exp_r10, rel=1e-12, abs=1e-15)
            assert float(ext_f10) == pytest.approx(exp_e10, rel=1e-12, abs=1e-15)
            assert all(math.isfinite(float(g)) for g in g_f10)
            assert float(g_f10[0]) == pytest.approx(+exact_tangent, rel=1e-10)
            assert float(g_f10[1]) == pytest.approx(-exact_tangent, rel=1e-10)
            if exp_gk == 0.0:
                assert float(g_f10[2]) == 0.0
                assert float(g_f10[3]) == 0.0
            else:
                assert float(g_f10[2]) == pytest.approx(exp_gk, rel=1e-10)
                assert float(g_f10[3]) == pytest.approx(exp_gm, rel=1e-10)

        # Classic half_step_terms subnormal m/k inputs: zero NaN grads on compiled CPU JAX.
        sub_below_tiny = math.nextafter(tiny_normal, 0.0)
        for k_sub, m_sub in (
            (1e200, 1e-308),
            (1e-308, 1e200),
            (1e200, 1e-315),
            (1.0, sub_below_tiny),
        ):
            ((ext_sub, (rate_sub, ok_sub)), g_sub), _ = eval_classic_jax(
                jnp.float64(2.0),
                one_j,
                jnp.float64(k_sub),
                jnp.float64(m_sub),
                one_j,
                s2_eq,
                p2_eq,
            )
            assert bool(ok_sub)
            assert float(rate_sub) == 0.0
            assert float(ext_sub) == 0.0
            assert all(math.isfinite(float(g)) and float(g) == 0.0 for g in g_sub)

        for perm in itertools.permutations((1e-200, 1.0, 3e-124, 1e200)):
            np_p = float(
                species_reactions._safe_scale_product(*(np.array([x]) for x in perm), xp=np)[0]
            )
            j_p, j_pg = eval_safe_prod_jax(*(jnp.array([x], dtype=jnp.float64) for x in perm))
            assert np_p == pytest.approx(3e-124, rel=1e-12)
            assert float(j_p) == pytest.approx(3e-124, rel=1e-12)
            for x_i, g_i in zip(perm, j_pg, strict=True):
                gf = float(g_i[0])
                assert math.isfinite(gf)
                exp_g = 3e-124 / x_i
                if exp_g >= tiny_normal:
                    assert gf == pytest.approx(exp_g, rel=1e-12)

        # Forward-safe / reverse-overflow tuples, signed/ordinary zeros, and sign recovery.
        for tup, exp_p, exp_grads in (
            ((-1e-200, 1.0, 3e-124, 1e200), -3e-124, (+3e76, -3e-124, -1.0, 0.0)),
            ((1e200, 1e200, 1e-200, 1e-200), 1.0, (1e-200, 1e-200, 1e200, 1e200)),
            ((1e-200, 1e-100, 1e200, 1e200), 1e100, (1e300, 1e200, 1e-100, 1e-100)),
            ((1.0, 1e-200, 1e200, 1e200), 1e200, (1e200, math.inf, 1.0, 1.0)),
            ((0.0, 2.0, 3.0, 4.0), 0.0, (24.0, 0.0, 0.0, 0.0)),
            ((0.0, 1e-200, 3e-124, 1e200), 0.0, (0.0, 0.0, 0.0, 0.0)),
            ((1e-308, 1e308, 1e-308, 1e308), 0.0, (0.0, 0.0, 0.0, 0.0)),
        ):
            np_p = float(
                species_reactions._safe_scale_product(*(np.array([x]) for x in tup), xp=np)[0]
            )
            j_p, j_pg = eval_safe_prod_jax(*(jnp.array([x], dtype=jnp.float64) for x in tup))
            assert np_p == pytest.approx(exp_p, rel=1e-12, abs=0.0)
            assert float(j_p) == pytest.approx(exp_p, rel=1e-12, abs=0.0)
            for gf_arr, eg in zip(j_pg, exp_grads, strict=True):
                gf = float(gf_arr[0])
                if math.isinf(eg):
                    assert math.isinf(gf) and math.copysign(1.0, gf) == math.copysign(1.0, eg)
                elif eg == 0.0:
                    assert gf == 0.0
                else:
                    assert gf == pytest.approx(eg, rel=1e-12)

        # Subnormal inputs & exact TINY_NORMAL / signed -0.0 boundaries: NP == JAX parity & no NaNs.
        for tup2, exp2, exp_g2, check_sign in (
            ((1e-308, 1e200), 0.0, (0.0, 0.0), False),
            ((1e-315, 1e200), 0.0, (0.0, 0.0), False),
            ((sub_below_tiny, 1.0), 0.0, (0.0, 0.0), False),
            ((1e-308, math.inf), math.nan, (0.0, 0.0), False),
            ((tiny_normal, 1.0), tiny_normal, (1.0, tiny_normal), False),
            ((-0.0, 2.0), -0.0, (2.0, 0.0), True),
        ):
            np_2 = float(
                species_reactions._safe_scale_product(*(np.array([x]) for x in tup2), xp=np)[0]
            )
            j_2, j_2g = eval_safe_prod2_jax(*(jnp.array([x], dtype=jnp.float64) for x in tup2))
            j_2f = float(j_2)
            if math.isnan(exp2):
                assert math.isnan(np_2) and math.isnan(j_2f)
            else:
                assert np_2 == pytest.approx(exp2, rel=1e-12, abs=0.0)
                assert j_2f == pytest.approx(exp2, rel=1e-12, abs=0.0)
                if check_sign:
                    assert math.copysign(1.0, np_2) == math.copysign(1.0, exp2)
                    assert math.copysign(1.0, j_2f) == math.copysign(1.0, exp2)
            for gf_arr, eg in zip(j_2g, exp_g2, strict=True):
                gf = float(gf_arr[0])
                assert math.isfinite(gf)
                if eg == 0.0:
                    assert gf == 0.0
                else:
                    assert gf == pytest.approx(eg, rel=1e-12)

        # Eager JAX under jax.debug_nans + jax.debug_infs: finite inputs never create eager inf/nan.
        with jax.debug_nans(True), jax.debug_infs(True):
            for dbg_tup, dbg_exp in (
                ((1.0, 2.0, 3.0), 6.0),
                ((-0.0, 2.0), -0.0),
                ((1e-200, 1.0, 3e-124, 1e200), 3e-124),
                ((-1e-200, 1.0, 3e-124, 1e200), -3e-124),
                ((1e-308, 1e200), 0.0),
            ):
                dbg_out = float(
                    species_reactions._safe_scale_product(
                        *(jnp.array([x], dtype=jnp.float64) for x in dbg_tup), xp=jnp
                    )[0]
                )
                assert dbg_out == pytest.approx(dbg_exp, rel=1e-12, abs=0.0)

    # --- Extreme edge regressions (Blockers 1-4 + scale overflow) under strict warnings ---
    def _ctrl(vals):
        return SimpleNamespace(reaction_multiplier=np.asarray(vals, dtype=np.float64))

    def _p12(s_amt, p_amt, k_val, dmu=0.0, vol=1.0, c0_val=1.0):
        amt_ref = p12.amount_reference.copy()
        amt_ref[s_row, 0] = s_amt
        amt_ref[p_row, 0] = p_amt
        return p12._replace(
            amount_reference=amt_ref,
            volume=np.array([vol], dtype=np.float64),
            reaction_rate_constant=np.array([k_val], dtype=np.float64),
            reaction_standard_mu_RT=np.array([0.0, dmu], dtype=np.float64),
            reaction_standard_concentration_mM=np.asarray(c0_val, dtype=np.float64),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Finding 10 (classic host NumPy): observe, half_step, stage_report, and ledgers at
        # m = 1e-200, k = 1e200, c0 = 3e-124 mM match compiled CPU JAX identically.
        p_f10 = _p12(2.0, 1.0, 1e200, c0_val=3e-124)
        ctrl_f10 = _ctrl([1e-200])
        obs_f10 = op12.observe({}, st12, ctrl_f10, p_f10, None, model12, spec12)
        assert float(obs_f10["reaction_rate_fmol_per_s"][0]) == pytest.approx(1.0, rel=1e-12)
        st_f10, ok_f10 = op12.half_step(st12, h12, ctrl_f10, p_f10, xp=np)
        assert bool(ok_f10)
        assert float(st_f10.reaction_extent_fmol[0]) == pytest.approx(exact_tangent, rel=1e-12)
        rep_f10 = species_reactions.stage_report(st12, ctrl_f10, p_f10, 2.0 * h12)
        assert rep_f10["admitted"] and rep_f10["valid"]
        bal_f10 = model12.balances(st_f10, p_f10)
        for ledger in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal_f10[ledger]))) == 0.0, ledger
        assert abs(float(bal_f10["energy"])) <= 1e-12

        # Blocker 4 (classic): divided_potential x*x overflow guard on extreme activity step.
        p_ext_act = _p12(1e-200, 1e200, 1e-200)
        st_ea, ok_ea = op12.half_step(st12, h12, _ctrl([1.0]), p_ext_act, xp=np)
        assert bool(ok_ea)
        assert float(st_ea.amount_increment[s_row, 0]) == pytest.approx(0.05, rel=1e-12)
        assert float(st_ea.amount_increment[p_row, 0]) == pytest.approx(-0.05, rel=1e-12)

        # Blocker 2 (classic) + scale-product overflow guard: both_inf across all 3 affinity signs.
        for k_bi, m_bi in ((1e150, 1e100), (1e200, 1e200)):
            for s_bi, p_bi, exp_sign in (
                (2e200, 1e200, 1.0),
                (1e200, 2e200, -1.0),
                (1e200, 1e200, 0.0),
            ):
                p_bi_c = _p12(s_bi, p_bi, k_bi)
                net_bi = species_reactions.network(p_bi_c, np.array([m_bi]), xp=np)
                r_bi = species_reactions.route_rates(
                    species_reactions.node_amounts(st12, p_bi_c, xp=np), net_bi, p_bi_c, xp=np
                )
                _, ok_bi = op12.half_step(st12, h12, _ctrl([m_bi]), p_bi_c, xp=np)
                assert not bool(ok_bi)
                if exp_sign == 0.0:
                    assert float(r_bi.rate[0]) == 0.0
                else:
                    assert (
                        math.isinf(float(r_bi.rate[0])) and np.sign(float(r_bi.rate[0])) == exp_sign
                    )

        # Blocker 3 (classic host): mask driven catalysis_log/scale on passive routes.
        p_ov_cat = _p12(1e200, 1.0, 1e200)
        r_ovc = species_reactions.route_rates(
            species_reactions.node_amounts(st12, p_ov_cat, xp=np),
            species_reactions.network(p_ov_cat, np.array([1.0]), xp=np),
            p_ov_cat,
            xp=np,
        )
        assert math.isinf(float(r_ovc.rate[0])) and float(r_ovc.rate[0]) > 0.0
        _, ok_ovc = op12.half_step(st12, h12, _ctrl([1.0]), p_ov_cat, xp=np)
        assert not bool(ok_ovc)

        # V = 1e-200, 2S <-> P passive (S=1, P=1, k=1e-200, m=1): unmasked exp(2*log(1e200))
        # overflows.
        amt_v = p_2sp.amount_reference.copy()
        amt_v[s2_row, 0] = 1.0
        amt_v[p2_row, 0] = 1.0
        p_2sp_v = p_2sp._replace(
            amount_reference=amt_v,
            volume=np.array([1e-200], dtype=np.float64),
            reaction_standard_mu_RT=np.array([0.0, 0.0], dtype=np.float64),
        )
        r_2v = species_reactions.route_rates(
            species_reactions.node_amounts(st_2sp, p_2sp_v, xp=np),
            species_reactions.network(p_2sp_v, np.array([1.0]), xp=np),
            p_2sp_v,
            xp=np,
        )
        assert float(r_2v.rate[0]) == pytest.approx(1.0, rel=1e-12)
        _, ok_2v = op_2sp.half_step(st_2sp, h12, _ctrl([1.0]), p_2sp_v, xp=np)
        assert bool(ok_2v)

        # Blockers 1, 2, 4 (FR-89 ExtendedLocalSpeciesReactions, common_modular & independent).
        raw_ext = rfx.face_free_network(
            ("P",),
            [
                rfx.species("S", moieties={"m": 1}, mu=0.0),
                rfx.species("P", moieties={"m": 1}, mu=0.0),
            ],
            [
                rfx.passive("rev_id", cell, {"S": 1}, {"P": 1}, 1e-200),
                {
                    "id": "rev_ps",
                    "sites": cell,
                    "reactants": {"S": 1},
                    "products": {"P": 1},
                    "law": species_reactions.PASSIVE_SATURABLE_LAW,
                    "catalyst": None,
                    "max_rate_mM_per_s": 1e-200,
                    "saturation_mM": {},
                    "denominator": "common_modular",
                    "affinity_share": 1,
                    "factors": [],
                },
            ],
            [("rev_id", None, [(0.0, 1e-200)]), ("rev_ps", None, [(0.0, 1e-200)])],
            profile=dict(S=dict(cell_0=1.0), P=dict(cell_0=1.0)),
            end=0.1,
            dt=0.1,
            c0=1.0,
        )
        spec_ext = parse_spec(raw_ext)
        model_ext = get_model(spec_ext.model)
        op_ext = model_ext.operators[0]
        assert type(op_ext) is species_reactions.ExtendedLocalSpeciesReactions
        st_ext, p_ext = model_ext.initial_values(spec_ext)
        se_row, pe_row = row(spec_ext, "S"), row(spec_ext, "P")

        for denom_ind in (False, True):
            # Blocker 1: dmu0 = 2000 (inf/inf fail-closed) and dmu0 = -400*ln(10) (valid underflow).
            for dmu_e, exp_ok in ((2000.0, False), (-dmu_400, True)):
                pe = p_ext._replace(
                    reaction_rate_constant=np.array([1e-200, 1e-200], dtype=np.float64),
                    reaction_standard_mu_RT=np.array([0.0, dmu_e], dtype=np.float64),
                    reaction_route_gamma0=np.array([0.0, dmu_e], dtype=np.float64),
                    reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
                )
                m_e = np.array([1e-200, 1e-200], dtype=np.float64)
                _, ok_e = op_ext.half_step(st_ext, h12, _ctrl(m_e), pe, xp=np)
                rep_e = species_reactions.stage_report(st_ext, _ctrl(m_e), pe, 2.0 * h12)
                assert bool(ok_e) is exp_ok and bool(rep_e["valid"]) is exp_ok
                assert bool(rep_e["admitted"]) is exp_ok

            # Blocker 2 (extended): both_inf on PASSIVE_LAW + PASSIVE_SATURABLE_LAW (all 3 signs).
            for s_bi, p_bi, exp_sign in (
                (2e200, 1e200, 1.0),
                (1e200, 2e200, -1.0),
                (1e200, 1e200, 0.0),
            ):
                amt_e = p_ext.amount_reference.copy()
                amt_e[se_row, 0] = s_bi
                amt_e[pe_row, 0] = p_bi
                pe_bi = p_ext._replace(
                    amount_reference=amt_e,
                    reaction_rate_constant=np.array([1e150, 1e150], dtype=np.float64),
                    reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
                )
                m_bi_e = np.array([1e100, 1e100], dtype=np.float64)
                r_ebi, _ = species_reactions._extended_route_rates(
                    species_reactions.node_amounts(st_ext, pe_bi, xp=np),
                    species_reactions._extended_network(pe_bi, m_bi_e, xp=np),
                    pe_bi,
                    xp=np,
                )
                _, ok_ebi = op_ext.half_step(st_ext, h12, _ctrl(m_bi_e), pe_bi, xp=np)
                assert not bool(ok_ebi)
                if exp_sign == 0.0:
                    assert np.all(r_ebi.rate == 0.0)
                else:
                    assert np.all(np.isinf(r_ebi.rate)) and np.all(np.sign(r_ebi.rate) == exp_sign)

            # Finding 10 (extended host NumPy): m = 1e-200, k = 1e200, c0 = 3e-124 mM across both
            # PASSIVE_LAW and PASSIVE_SATURABLE_LAW (common_modular & independent).
            amt_f10 = p_ext.amount_reference.copy()
            amt_f10[se_row, 0] = 2.0
            amt_f10[pe_row, 0] = 1.0
            pe_f10 = p_ext._replace(
                amount_reference=amt_f10,
                reaction_rate_constant=np.array([1e200, 3e76], dtype=np.float64),
                reaction_standard_concentration_mM=np.asarray(3e-124, dtype=np.float64),
                reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
            )
            for idx_r, m_pair in ((0, [1e-200, 0.0]), (1, [0.0, 1e-200])):
                obs_ef10 = op_ext.observe(
                    {}, st_ext, _ctrl(m_pair), pe_f10, None, model_ext, spec_ext
                )
                assert float(obs_ef10["reaction_rate_fmol_per_s"][idx_r]) == pytest.approx(
                    1.0, rel=1e-12
                )
                st_ef10, ok_ef10 = op_ext.half_step(st_ext, h12, _ctrl(m_pair), pe_f10, xp=np)
                assert bool(ok_ef10)
                assert float(st_ef10.reaction_extent_fmol[idx_r]) == pytest.approx(
                    exact_tangent, rel=1e-12
                )

            # Blocker 4 (extended): divided_potential x*x overflow guard on extreme activity.
            amt_ea = p_ext.amount_reference.copy()
            amt_ea[se_row, 0] = 1e-200
            amt_ea[pe_row, 0] = 1e200
            pe_ea = p_ext._replace(
                amount_reference=amt_ea,
                reaction_rate_constant=np.array([1e-200, 1e-200], dtype=np.float64),
                reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
            )
            op_ext.half_step(st_ext, h12, _ctrl([1.0, 1.0]), pe_ea, xp=np)

        # FR-89 subnormal m/k JAX AD across PASSIVE, PASSIVE_SATURABLE, and DRIVEN_MASS_ACTION:
        # zero NaN poisoning (including on PASSIVE_SATURABLE routes whose passive/driven scales
        # are unused).
        amt_esub = p_ext.amount_reference.copy()
        amt_esub[se_row, 0] = 2.0
        amt_esub[pe_row, 0] = 1.0
        st_ext_j = type(st_ext)(*(jnp.asarray(v) for v in st_ext))
        p_ext_j = type(p_ext)(
            *(jnp.asarray(v) for v in p_ext._replace(amount_reference=amt_esub))
        )

        @jax.jit
        def eval_ext_sub_jax(kv, mv, law_vec):
            def fn(k_, m_):
                pe_j = p_ext_j._replace(
                    reaction_rate_constant=k_,
                    reaction_route_law=law_vec,
                )
                step = species_reactions._extended_half_step_terms(
                    st_ext_j, m_, h12, pe_j, xp=jnp
                )
                return jnp.sum(step.extent), step.valid

            return jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(kv, mv)

        laws_passive = jnp.array(
            [species_reactions.PASSIVE, species_reactions.PASSIVE_SATURABLE], dtype=jnp.int64
        )
        laws_driven = jnp.array(
            [species_reactions.DRIVEN_MASS_ACTION, species_reactions.PASSIVE_SATURABLE],
            dtype=jnp.int64,
        )
        for kvec, mvec, law_vec in (
            ([1e200, 1.0], [1e-308, 0.0], laws_passive),
            ([1e-308, 1.0], [1e200, 0.0], laws_passive),
            ([1.0, 1e200], [0.0, 1e-308], laws_passive),
            ([1.0, sub_below_tiny], [0.0, 1.0], laws_passive),
            ([1e200, 1.0], [1e-308, 0.0], laws_driven),
            ([1e-308, 1.0], [1e200, 0.0], laws_driven),
        ):
            (ext_es, ok_es), (gk_es, gm_es) = eval_ext_sub_jax(
                jnp.array(kvec, dtype=jnp.float64),
                jnp.array(mvec, dtype=jnp.float64),
                law_vec,
            )
            assert bool(ok_es)
            assert float(ext_es) == 0.0
            assert np.all(np.isfinite(np.asarray(gk_es))) and np.all(np.asarray(gk_es) == 0.0)
            assert np.all(np.isfinite(np.asarray(gm_es))) and np.all(np.asarray(gm_es) == 0.0)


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


def test_fr89_canonical_dict_order_snapshot_reload_and_cancelling_weights(tmp_path):
    """Finding 6b + Numerical Limit #2 regression: FR-89 dict-keyed fields (team species_weights,
    weighted-mode team weights, saturation_mM, passive_saturable reactants/products, and
    lumped_elementary_witness reactants/products) canonicalize keys in sorted order before slot
    assignment, signature construction, graph export, and compensated summation so:
    (a) unsorted team weights {"A1": 0.3, "A0": 0.7} round-trip through public
        write_snapshot -> load_snapshot -> continue bitwise equal to an uninterrupted run;
    (b) all 6 key-insertion permutations of extreme cancelling weights produce identical
        fingerprint, batch_signature, layout arrays, exported graph, and bitwise-equal activity;
    (c) all 6 assignments of (+1e17, -1e17, 2.4) across equally concentrated sensors ("A0", "A1",
        "A2")—plus setpoint/rest_logit/mixture/TeamShift cancellation—recover exact w_sum == 2.4
        and activity == 1 / (1 + exp(-1.0)) == 0.7310585786300049 (never 0.1978...) on BOTH NumPy
        and compiled CPU JAX (jax.jit + exact value_and_grad);
    (d) weighted-mode team combinations (mode="weighted" via _weighted_log_activity) across all
        assignments of (1.0, 1e-16, 1e-16) to equally active teams—and the >16-term lax.scan
        compensated fold path—stay bitwise-invariant and exact on BOTH NumPy and compiled CPU
        JAX."""
    from cells.execution.state import Checkpoint, initialise
    from cells.records.io import load_snapshot, write_snapshot

    def make_world(
        team0_weights,
        *,
        weighted_map=None,
        sat_map=None,
        rxn_reactants=None,
        rxn_products=None,
        witness_step1_reactants=None,
        rest_logit=0.0,
        setpoint=0.0,
        site_logit=1.0,
        total_scale_mM=1.0,
    ):
        extra = ("S1", "P0", "P1", "A0", "A1", "A2")
        raw = rfx.species_world(extra, faces=False, dt=0.01, end=0.02)
        raw["model"]["cells"][0]["volume_pL"] = 1.0
        for sp_id, amt in (
            ("S", 1.4),
            ("S1", 1.2),
            ("P0", 0.5),
            ("P1", 0.6),
            ("A0", 1.0),
            ("A1", 1.0),
            ("A2", 1.0),
        ):
            raw["model"]["cells"][0]["initial_amount_fmol"][sp_id] = amt
        listed = [
            rfx.species("S", moieties={"m0": 1}, mu=0.4),
            rfx.species("S1", moieties={"m1": 1}, mu=0.2),
            rfx.species("P0", moieties={"m0": 1}, mu=-0.3),
            rfx.species("P1", moieties={"m1": 1}, mu=-0.1),
            rfx.species("A0", moieties={"a0": 1}, mu=0.0),
            rfx.species("A1", moieties={"a1": 1}, mu=0.0),
            rfx.species("A2", moieties={"a2": 1}, mu=0.0),
        ]
        rxn = {
            "id": "r_team",
            "sites": {"cells": ["cell_0"]},
            "reactants": {"S1": 1, "S": 1} if rxn_reactants is None else rxn_reactants,
            "products": {"P1": 1, "P0": 1} if rxn_products is None else rxn_products,
            "law": species_reactions.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.5,
            "saturation_mM": (
                {"S1": 0.6, "S": 0.5, "P1": 0.8, "P0": 0.7} if sat_map is None else sat_map
            ),
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": [
                {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"},
                {
                    "kind": "collective_team_activity",
                    "mode": "weighted",
                    "weights": {"team_1": 0.4, "team_0": 0.6}
                    if weighted_map is None
                    else weighted_map,
                },
            ],
            "lumped_elementary_witness": {
                "intermediates": ["I0"],
                "steps": [
                    {
                        "id": "w1",
                        "reactants": (
                            {"S1": 1, "S": 1}
                            if witness_step1_reactants is None
                            else witness_step1_reactants
                        ),
                        "products": {"I0": 1},
                        "standard_delta_g_RT": -0.5,
                    },
                    {
                        "id": "w2",
                        "reactants": {"I0": 1},
                        "products": {"P1": 1, "P0": 1},
                        "standard_delta_g_RT": -0.5,
                    },
                ],
            },
        }
        raw = rfx.with_reactions(raw, listed, [rxn], [("r_team", None, [(0.0, 1.0)])], c0=1.0)
        raw["model"]["operators"][0]["collective_teams"] = [
            {
                "id": "ens_0",
                "team_gain": 1.0,
                "mixture": [[1.0, 0.0], [0.0, 1.0]],
                "teams": [
                    {
                        "id": "team_0",
                        "abundance": 0.5,
                        "rest_logit": rest_logit,
                        "site_logit": site_logit,
                        "setpoint": setpoint,
                        "total_scale_mM": total_scale_mM,
                        "species_weights": team0_weights,
                    },
                    {
                        "id": "team_1",
                        "abundance": 0.5,
                        "rest_logit": 0.0,
                        "site_logit": 1.0,
                        "setpoint": 0.5,
                        "total_scale_mM": 1.0,
                        "species_weights": {"A1": 0.25, "A0": 0.75},
                    },
                ],
            }
        ]
        return raw

    # (a) Unsorted weights {"A1": 0.3, "A0": 0.7} + unsorted dicts across all FR-89 surfaces:
    #     public write_snapshot -> load_snapshot -> continue matches uninterrupted run bitwise.
    spec_unsorted = parse_spec(make_world({"A1": 0.3, "A0": 0.7}, setpoint=0.5))
    spec_sorted = parse_spec(
        make_world(
            {"A0": 0.7, "A1": 0.3},
            weighted_map={"team_0": 0.6, "team_1": 0.4},
            sat_map={"P0": 0.7, "P1": 0.8, "S": 0.5, "S1": 0.6},
            rxn_reactants={"S": 1, "S1": 1},
            rxn_products={"P0": 1, "P1": 1},
            witness_step1_reactants={"S": 1, "S1": 1},
            setpoint=0.5,
        )
    )
    assert spec_unsorted == spec_sorted
    assert spec_unsorted.fingerprint == spec_sorted.fingerprint
    model = get_model(spec_unsorted.model)
    op = model.operators[0]
    assert model.batch_signature(spec_unsorted.model) == model.batch_signature(spec_sorted.model)
    assert species_reactions.export_extended_reaction_graph(
        spec_unsorted
    ) == species_reactions.export_extended_reaction_graph(spec_sorted)

    ckpt0 = initialise(spec_unsorted)
    s0 = model.STATE_TYPE(*(np.asarray(v) for v in ckpt0.state))
    p0 = type(ckpt0.layout)(*(np.asarray(v) for v in ckpt0.layout))
    ctrl = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    # Uninterrupted 2-step (four Strang halves, dt = 0.01 s) evolution on the face-free world.
    s1a, ok1a = op.half_step(s0, 0.005, ctrl, p0, xp=np)
    s1, ok1b = op.half_step(s1a, 0.005, ctrl, p0, xp=np)
    s2a, ok2a = op.half_step(s1, 0.005, ctrl, p0, xp=np)
    s2_unint, ok2b = op.half_step(s2a, 0.005, ctrl, p0, xp=np)
    assert bool(ok1a and ok1b and ok2a and ok2b)
    assert float(s2_unint.reaction_extent_fmol[0]) > float(s1.reaction_extent_fmol[0]) > 0.0
    obs_unint = op.observe({}, s2_unint, ctrl, p0, None, model, spec_unsorted)

    ckpt1 = Checkpoint(s1, p0, time=0.01, step_index=1, event_index=ckpt0.event_index)
    snap_dir = tmp_path / "fr89_unsorted_weights_snap"
    write_snapshot(snap_dir, spec_unsorted, ckpt1)
    loaded = load_snapshot(snap_dir)
    assert loaded.spec == spec_unsorted
    assert loaded.spec.fingerprint == spec_unsorted.fingerprint
    assert model.batch_signature(loaded.spec.model) == model.batch_signature(spec_unsorted.model)
    for a, b in zip(loaded.checkpoint.layout, p0, strict=True):
        assert bits(a) == bits(b)

    s_ld = model.STATE_TYPE(*(np.asarray(v) for v in loaded.checkpoint.state))
    p_ld = type(loaded.checkpoint.layout)(*(np.asarray(v) for v in loaded.checkpoint.layout))
    s2ca, ok2ca = op.half_step(s_ld, 0.005, ctrl, p_ld, xp=np)
    s2_cont, ok2cb = op.half_step(s2ca, 0.005, ctrl, p_ld, xp=np)
    assert bool(ok2ca and ok2cb)
    for a, b in zip(s2_cont, s2_unint, strict=True):
        assert bits(a) == bits(b)
    obs_cont = op.observe({}, s2_cont, ctrl, p_ld, None, model, loaded.spec)
    for col in obs_unint:
        assert bits(obs_cont[col]) == bits(obs_unint[col]), col

    # (b) Extreme cancelling weights across all 3! = 6 dict key permutations: identical
    #     fingerprint, batch_signature, layout, exported graph, and bitwise-identical activity
    #     (uncanonicalized order previously shifted activity from ~0.731 to ~0.198 under one
    #     fingerprint!).
    cancelling_items = [("A0", 1e17), ("A1", -1e17), ("A2", 2.4)]
    ref_fp = ref_sig = ref_graph = ref_tw_sp = ref_tw_val = ref_act_bits = ref_rate_bits = None
    for perm in itertools.permutations(cancelling_items):
        sp = parse_spec(make_world(dict(perm), rest_logit=-1.4, setpoint=0.0))
        m = get_model(sp.model)
        st, p = m.initial_values(sp)
        n = species_reactions.node_amounts(st, p, xp=np)
        log_a, _, _, team_ok = species_reactions.evaluate_collective_teams(
            n, np.log(n), p, xp=np, node_mask=p.reaction_routed_node_mask
        )
        assert bool(team_ok)
        act = float(np.exp(log_a[0, 0]))
        assert act == pytest.approx(1.0 / (1.0 + math.exp(-1.0)), rel=1e-14)
        obs = m.operators[0].observe({}, st, ctrl, p, None, m, sp)
        sig = m.batch_signature(sp.model)
        graph = species_reactions.export_extended_reaction_graph(sp)
        if ref_fp is None:
            ref_fp = sp.fingerprint
            ref_sig = sig
            ref_graph = graph
            ref_tw_sp = bits(p.reaction_mod_team_weight_species)
            ref_tw_val = bits(p.reaction_mod_team_weight_val)
            ref_act_bits = bits(np.float64(act))
            ref_rate_bits = bits(obs["reaction_rate_fmol_per_s"])
        else:
            assert sp.fingerprint == ref_fp
            assert sig == ref_sig
            assert graph == ref_graph
            assert bits(p.reaction_mod_team_weight_species) == ref_tw_sp
            assert bits(p.reaction_mod_team_weight_val) == ref_tw_val
            assert bits(np.float64(act)) == ref_act_bits
            assert bits(obs["reaction_rate_fmol_per_s"]) == ref_rate_bits

    # (c) Numerical Limit #2: ALL 6 assignments of (+1e17, -1e17, 2.4) across equally
    #     concentrated sensors ("A0", "A1", "A2") on BOTH NumPy AND compiled CPU JAX (jax.jit).
    #     Previously, assignments with +1e17 and 2.4 adjacent in sorted order (e.g. {"A0": 1e17,
    #     "A1": 2.4, "A2": -1e17}) suffered catastrophic cancellation to w_sum == 0.0 and
    #     activity == 0.19781611... instead of 1 / (1 + exp(-1.0)) == 0.7310585786300049.
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    expected_act = 1.0 / (1.0 + math.exp(-1.0))
    eval_teams_j = jax.jit(
        lambda nv, pv: species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), pv, xp=jnp, node_mask=pv.reaction_routed_node_mask
        )
    )
    jax_act_bits = None
    jax_log_a_bits = None
    for weights_tuple in itertools.permutations((1e17, -1e17, 2.4)):
        assigned = {"A0": weights_tuple[0], "A1": weights_tuple[1], "A2": weights_tuple[2]}
        sp_a = parse_spec(make_world(assigned, rest_logit=-1.4, setpoint=0.0))
        m_a = get_model(sp_a.model)
        st_a, p_a = m_a.initial_values(sp_a)
        n_a = species_reactions.node_amounts(st_a, p_a, xp=np)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            log_a_np, _, _, ok_np = species_reactions.evaluate_collective_teams(
                n_a, np.log(n_a), p_a, xp=np, node_mask=p_a.reaction_routed_node_mask
            )
        assert bool(ok_np)
        act_np = float(np.exp(log_a_np[0, 0]))
        assert act_np == pytest.approx(expected_act, rel=1e-14)
        assert bits(np.float64(act_np)) == ref_act_bits
        obs_a = m_a.operators[0].observe({}, st_a, ctrl, p_a, None, m_a, sp_a)
        assert bits(obs_a["reaction_rate_fmol_per_s"]) == ref_rate_bits

        p_aj = type(p_a)(*(jnp.asarray(v) for v in p_a))
        n_aj = jnp.asarray(n_a)
        log_a_j, _, _, ok_j = eval_teams_j(n_aj, p_aj)
        assert bool(ok_j)
        act_j = float(np.exp(np.asarray(log_a_j)[0, 0]))
        assert act_j == pytest.approx(expected_act, rel=1e-14)
        assert bits(np.float64(act_j)) == ref_act_bits
        if jax_act_bits is None:
            jax_act_bits = bits(np.float64(act_j))
            jax_log_a_bits = bits(np.asarray(log_a_j))
        else:
            assert bits(np.float64(act_j)) == jax_act_bits
            assert bits(np.asarray(log_a_j)) == jax_log_a_bits

    # Verify setpoint/rest_logit/1e35/non-power-of-2 total_scale cancellation (guarding against
    # XLA broadcast-divide reciprocal hoisting on total_scale in {7, 9, 11, 13, 49} with
    # A0 = 381/16, where A0 / sc != A0 * (1 / sc) for all 5 scales while the division rounding
    # error stays well within 1e-13) and exact JAX AD gradient on {"A0": 1e17, "A1": 2.4,
    # "A2": -1e17} (reusing compiled eval_teams_j).
    for sp_cancel, exp_c_act in (
        (
            parse_spec(
                make_world(
                    {"A0": 1e17, "A1": 2.4, "A2": 0.0},
                    rest_logit=-1.4,
                    setpoint=1e17,
                    site_logit=1.0,
                    total_scale_mM=1.0,
                )
            ),
            expected_act,
        ),
        *(
            (
                parse_spec(
                    make_world(
                        {"A0": 381.0 / 16.0, "A1": 2.4, "A2": 0.0},
                        rest_logit=-1.4,
                        setpoint=(381.0 / 16.0) / sc,
                        site_logit=sc,
                        total_scale_mM=sc,
                    )
                ),
                expected_act,
            )
            for sc in (7.0, 9.0, 11.0, 13.0, 49.0)
        ),
        (
            parse_spec(
                make_world({"A0": 1e17, "A1": 2.4, "A2": 0.0}, rest_logit=-1e17, setpoint=0.0)
            ),
            1.0 / (1.0 + math.exp(-2.4)),
        ),
        (
            parse_spec(
                make_world({"A0": 1e35, "A1": 2.4, "A2": -1e35}, rest_logit=-1.4, setpoint=0.0)
            ),
            expected_act,
        ),
        (
            parse_spec(
                make_world({"A0": 1e17, "A1": 2.4, "A2": -1e17}, rest_logit=-1.4, setpoint=0.0)
            ),
            expected_act,
        ),
    ):
        m_c = get_model(sp_cancel.model)
        st_c, p_c = m_c.initial_values(sp_cancel)
        n_c = species_reactions.node_amounts(st_c, p_c, xp=np)
        log_c_np, _, _, ok_c_np = species_reactions.evaluate_collective_teams(
            n_c, np.log(n_c), p_c, xp=np, node_mask=p_c.reaction_routed_node_mask
        )
        log_c_j, _, _, ok_c_j = eval_teams_j(
            jnp.asarray(n_c), type(p_c)(*(jnp.asarray(v) for v in p_c))
        )
        assert bool(ok_c_np) and bool(ok_c_j)
        act_c_np = float(np.exp(log_c_np[0, 0]))
        act_c_j = float(np.exp(np.asarray(log_c_j)[0, 0]))
        assert act_c_np == pytest.approx(exp_c_act, rel=1e-14)
        assert act_c_j == pytest.approx(exp_c_act, rel=1e-14)
        assert bits(np.float64(act_c_np)) == bits(np.float64(act_c_j))
    # Cancelling TeamShift sequence (+1e17, 2.4, -1e17) on local shifts (NumPy & compiled JAX).
    raw_sh = make_world({"A0": 0.0, "A1": 0.0, "A2": 0.0}, rest_logit=-1.4, setpoint=0.0)
    raw_sh["model"]["operators"][0]["collective_teams"][0]["teams"][0]["shifts"] = [
        {
            "kind": "linear_fraction",
            "species": sp_k,
            "gain": g_k,
            "scale_mM": 1.0,
            "reference": 0.0,
        }
        for sp_k, g_k in (("A0", 1e17), ("A1", 2.4), ("A2", -1e17))
    ]
    sp_sh = parse_spec(raw_sh)
    m_sh = get_model(sp_sh.model)
    st_sh, p_sh = m_sh.initial_values(sp_sh)
    n_sh = species_reactions.node_amounts(st_sh, p_sh, xp=np)
    log_sh_np, _, _, ok_sh_np = species_reactions.evaluate_collective_teams(
        n_sh, np.log(n_sh), p_sh, xp=np, node_mask=p_sh.reaction_routed_node_mask
    )
    log_sh_j, _, _, ok_sh_j = eval_teams_j(
        jnp.asarray(n_sh), type(p_sh)(*(jnp.asarray(v) for v in p_sh))
    )
    assert bool(ok_sh_np) and bool(ok_sh_j)
    assert float(np.exp(log_sh_np[0, 0])) == pytest.approx(expected_act, rel=1e-14)
    assert float(np.exp(np.asarray(log_sh_j)[0, 0])) == pytest.approx(expected_act, rel=1e-14)
    p_grad_j = type(p_c)(*(jnp.asarray(v) for v in p_c))
    n_grad_j = jnp.asarray(n_c)

    def _act_fn(nv):
        la, _, _, ok = species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), p_grad_j, xp=jnp, node_mask=p_grad_j.reaction_routed_node_mask
        )
        return jnp.exp(la[0, 0]), ok

    (g_act, g_ok), g_n = jax.jit(jax.value_and_grad(_act_fn, has_aux=True))(n_grad_j)
    assert bool(g_ok) and float(g_act) == pytest.approx(expected_act, rel=1e-14)
    slope = expected_act * (1.0 - expected_act)
    sp_names = [s.identity.id for s in sp_cancel.model.operators[0].species]
    for sp_id, w_exp in (("A0", 1e17), ("A1", 2.4), ("A2", -1e17)):
        assert float(g_n[sp_names.index(sp_id), 0]) == pytest.approx(slope * w_exp, rel=1e-13)

    # (d) Weighted-mode team combination (mode="weighted" via _weighted_log_activity) across all
    #     assignments of (1.0, 1e-16, 1e-16) to 3 equally active teams on NumPy AND compiled CPU
    #     JAX, plus cancelling mixture & TeamShift rows and the >16-term lax.scan compensated path.
    def make_3team_world(weighted_map, *, rest_logit=100.0, team_weights_list=None, mix=None):
        raw3 = make_world({"A0": 1.0}, weighted_map={"team_0": 0.5, "team_1": 0.5})
        raw3["model"]["operators"][0]["reactions"][0]["modifiers"] = [
            {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"},
            {"kind": "collective_team_activity", "mode": "weighted", "weights": weighted_map},
        ]
        tw_list = (
            [{"A0": 1e17, "A1": 2.4, "A2": -1e17}] * 3
            if team_weights_list is None
            else team_weights_list
        )
        raw3["model"]["operators"][0]["collective_teams"] = [
            {
                "id": "ens_3",
                "team_gain": 1.0,
                "mixture": (
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] if mix is None else mix
                ),
                "teams": [
                    {
                        "id": f"team_{i}",
                        "abundance": 1.0 / 3.0 if i < 2 else 1.0 - 2.0 / 3.0,
                        "rest_logit": rest_logit,
                        "site_logit": 1.0,
                        "setpoint": 0.0,
                        "total_scale_mM": 1.0,
                        "species_weights": tw_list[i],
                    }
                    for i in range(3)
                ],
            }
        ]
        return raw3

    eval_3team_j = jax.jit(
        lambda nv, pv: species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), pv, xp=jnp, node_mask=pv.reaction_routed_node_mask
        )
    )
    wt_assignments = (
        {"team_0": 1.0, "team_1": 1e-16, "team_2": 1e-16},
        {"team_0": 1e-16, "team_1": 1.0, "team_2": 1e-16},
        {"team_0": 1e-16, "team_1": 1e-16, "team_2": 1.0},
    )
    # At rest_logit = 100.0 (a == 1.0, log_a == 0.0), naive serial summation yielded 0.0 for
    # (1.0, 1e-16, 1e-16) and (1e-16, 1.0, 1e-16) vs 2.22e-16 for (1e-16, 1e-16, 1.0).
    ref_wt0_bits = None
    for wmap in wt_assignments:
        sp3 = parse_spec(make_3team_world(wmap, rest_logit=100.0))
        m3 = get_model(sp3.model)
        st3, p3 = m3.initial_values(sp3)
        n3 = species_reactions.node_amounts(st3, p3, xp=np)
        _, _, log_wt_np, ok3_np = species_reactions.evaluate_collective_teams(
            n3, np.log(n3), p3, xp=np, node_mask=p3.reaction_routed_node_mask
        )
        _, _, log_wt_j, ok3_j = eval_3team_j(
            jnp.asarray(n3), type(p3)(*(jnp.asarray(v) for v in p3))
        )
        assert bool(ok3_np) and bool(ok3_j)
        assert float(log_wt_np[0, 0]) == pytest.approx(math.log1p(2e-16), rel=1e-13)
        assert float(np.asarray(log_wt_j)[0, 0]) == pytest.approx(math.log1p(2e-16), rel=1e-13)
        b_np = bits(log_wt_np)
        b_j = bits(np.asarray(log_wt_j))
        assert b_np == b_j
        if ref_wt0_bits is None:
            ref_wt0_bits = b_np
        else:
            assert b_np == ref_wt0_bits

    # Weighted mode combining 3 teams whose own species_weights are distinct cancelling
    # permutations + a cancelling mixture row [1e17, 2.4, -1e17] -> all 3 teams equal 0.7310585...
    cancelling_3 = [
        {"A0": 1e17, "A1": 2.4, "A2": -1e17},
        {"A0": 2.4, "A1": -1e17, "A2": 1e17},
        {"A0": -1e17, "A1": 1e17, "A2": 2.4},
    ]
    ref_wt1_bits = None
    exp_wt1_log = math.log(expected_act) + math.log1p(2e-16)
    for wmap in wt_assignments:
        sp3c = parse_spec(
            make_3team_world(wmap, rest_logit=-1.4, team_weights_list=cancelling_3)
        )
        m3c = get_model(sp3c.model)
        st3c, p3c = m3c.initial_values(sp3c)
        n3c = species_reactions.node_amounts(st3c, p3c, xp=np)
        log_a3_np, _, log_wt3_np, ok3c_np = species_reactions.evaluate_collective_teams(
            n3c, np.log(n3c), p3c, xp=np, node_mask=p3c.reaction_routed_node_mask
        )
        log_a3_j, _, log_wt3_j, ok3c_j = eval_3team_j(
            jnp.asarray(n3c), type(p3c)(*(jnp.asarray(v) for v in p3c))
        )
        assert bool(ok3c_np) and bool(ok3c_j)
        for t_idx in range(3):
            assert float(np.exp(log_a3_np[t_idx, 0])) == pytest.approx(expected_act, rel=1e-14)
            assert float(np.exp(np.asarray(log_a3_j)[t_idx, 0])) == pytest.approx(
                expected_act, rel=1e-14
            )
        assert float(log_wt3_np[0, 0]) == pytest.approx(exp_wt1_log, rel=1e-14)
        assert float(np.asarray(log_wt3_j)[0, 0]) == pytest.approx(exp_wt1_log, rel=1e-14)
        if ref_wt1_bits is None:
            ref_wt1_bits = (bits(log_wt3_np), bits(np.asarray(log_wt3_j)))
        else:
            assert bits(log_wt3_np) == ref_wt1_bits[0]
            assert bits(np.asarray(log_wt3_j)) == ref_wt1_bits[1]

    # Cancelling mixture row [1e17, 2.4, -1e17] with unit team shifts -> exact activity 0.7310585...
    sp3m = parse_spec(
        make_3team_world(
            {"team_0": 1.0},
            rest_logit=-1.4,
            team_weights_list=[{"A0": 1.0, "A1": 0.0, "A2": 0.0}] * 3,
            mix=[[1e17, 2.4, -1e17], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
    )
    m3m = get_model(sp3m.model)
    st3m, p3m = m3m.initial_values(sp3m)
    n3m = species_reactions.node_amounts(st3m, p3m, xp=np)
    log_am_np, _, _, okm_np = species_reactions.evaluate_collective_teams(
        n3m, np.log(n3m), p3m, xp=np, node_mask=p3m.reaction_routed_node_mask
    )
    log_am_j, _, _, okm_j = eval_3team_j(
        jnp.asarray(n3m), type(p3m)(*(jnp.asarray(v) for v in p3m))
    )
    assert bool(okm_np) and bool(okm_j)
    assert float(np.exp(log_am_np[0, 0])) == pytest.approx(expected_act, rel=1e-14)
    assert float(np.exp(np.asarray(log_am_j)[0, 0])) == pytest.approx(expected_act, rel=1e-14)

    # >16-term jax.lax.scan compensated fold path matches NumPy bitwise with exact unit grad.
    scan_terms = np.array([1e17] + [0.1] * 24 + [-1e17], dtype=np.float64)[:, None]
    sh_np, sl_np = species_reactions._compensated_fold_pair(scan_terms, xp=np)
    sh_j, sl_j = jax.jit(lambda x: species_reactions._compensated_fold_pair(x, xp=jnp))(
        jnp.asarray(scan_terms)
    )
    assert float(sh_np[0] + sl_np[0]) == pytest.approx(2.4, rel=1e-14)
    assert bits(sh_np) == bits(np.asarray(sh_j)) and bits(sl_np) == bits(np.asarray(sl_j))
    g_scan = jax.jit(jax.grad(lambda x: species_reactions._compensated_fold(x, xp=jnp)[0]))(
        jnp.asarray(scan_terms)
    )
    assert np.all(np.asarray(g_scan) == 1.0)

    # 4-limb (~212-bit) cascade exactness across (110, 55) all 120 permutations + nonzero controls
    # on both unrolled (width 5, UNROLLED_TERMS) and scan (UNROLLED_TERMS + 1) widths, plus 4-tier
    # exactness, non-cancelling tiny tail, and 5-tier catastrophic cancellation fail-closed guard.
    from fractions import Fraction

    big3, mid3 = 2.0**110, 2.0**55
    seed3 = [big3, mid3, 1.0, -mid3, -big3]
    perms3 = list(itertools.permutations(seed3))
    ctrls3 = [[big3, 1.0, 2.0, -4.0, 0.0], [-big3, -1.0, -2.0, 4.0, 0.0]]
    vals3 = np.array(perms3 + ctrls3, dtype=np.float64).T
    exp3 = [sum(map(Fraction, row)) for row in vals3.T]
    fold_checked_j = jax.jit(lambda x: species_reactions._compensated_fold_pair_checked(x, xp=jnp))
    for width in (5, species_reactions.UNROLLED_TERMS, species_reactions.UNROLLED_TERMS + 1):
        padded = np.pad(vals3, ((0, width - len(seed3)), (0, 0)))
        h_np, l_np, ok_np = species_reactions._compensated_fold_pair_checked(padded, xp=np)
        h_j, l_j, ok_j = fold_checked_j(jnp.asarray(padded))
        h_j_np, l_j_np, ok_j_np = np.asarray(h_j), np.asarray(l_j), np.asarray(ok_j)
        assert bits(h_np) == bits(h_j_np) and bits(l_np) == bits(l_j_np)
        assert bool(np.all(ok_np)) and bool(np.all(ok_j_np))
        assert all(
            Fraction(float(a)) + Fraction(float(b)) == target
            for a, b, target in zip(h_np, l_np, exp3, strict=True)
        )

    # 4-tier exactness (165, 110, 55, 0) and non-cancelling tiny tail (no false trigger).
    t4_arr = np.array(
        [
            [2.0**165, 2.0**110, 2.0**55, 1.0, -(2.0**55), -(2.0**110), -(2.0**165)],
            [1.0, 1e-70, 1e-70, 1e-70, 1e-70, 0.0, 0.0],
        ],
        dtype=np.float64,
    ).T
    h4_np, l4_np, ok4_np = species_reactions._compensated_fold_pair_checked(t4_arr, xp=np)
    h4_j, l4_j, ok4_j = fold_checked_j(jnp.asarray(t4_arr))
    assert float(h4_np[0]) == 1.0 and float(l4_np[0]) == 0.0
    assert bits(h4_np) == bits(np.asarray(h4_j)) and bits(l4_np) == bits(np.asarray(l4_j))
    assert bool(np.all(ok4_np)) and bool(np.all(np.asarray(ok4_j)))

    # 5-tier catastrophic cancellation beyond 4 limbs (~212 bits) fails closed in direct fold,
    # evaluate_collective_teams, half_step (NumPy & JAX), and observe (never silent wrong flux).
    t5 = [
        2.0**220,
        2.0**165,
        2.0**110,
        2.0**55,
        1.0,
        -(2.0**55),
        -(2.0**110),
        -(2.0**165),
        -(2.0**220),
    ]
    t5_col = np.array(t5, dtype=np.float64)[:, None]
    h5_np, l5_np, drop5_np = species_reactions._compensated_fold_quad(t5_col, xp=np)
    _, _, ok5_np = species_reactions._compensated_fold_pair_checked(t5_col, xp=np)
    _, _, ok5_j = fold_checked_j(jnp.asarray(t5_col))
    assert float(drop5_np[0]) >= 1.0 and float(h5_np[0]) == 0.0 and float(l5_np[0]) == 0.0
    assert not bool(ok5_np[0]) and not bool(np.asarray(ok5_j)[0])

    def make_weighted_cancel_world(
        weights,
        *,
        as_shifts: bool = False,
        total_scale_mM: float = 1.0,
        site_logit: float = 1.0,
        team_gain: float = 1.0,
        mixture_val: float = 1.0,
        setpoint: float = 0.0,
        rest_logit: float = 0.0,
    ):
        site_ids = [f"W{i:02d}" for i in range(len(weights))]
        names = ["A", "B", *site_ids]
        raw_w = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
        raw_w["model"]["cells"][0]["volume_pL"] = 1.0
        raw_w["model"]["cells"][0]["initial_amount_fmol"].update(
            {k: 0.5 if k == "B" else 1.0 for k in names}
        )
        listed_w = [rfx.species(s, moieties={"u": 1}, mu=0.0) for s in names]
        rxn_w = {
            "id": "r_w",
            "sites": {"cells": ["cell_0"]},
            "reactants": {"A": 1},
            "products": {"B": 1},
            "law": species_reactions.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 1.0,
            "saturation_mM": {"A": 1.0, "B": 1.0},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": [{"kind": "collective_team_activity", "channel": "t0", "mode": "active"}],
        }
        doc = rfx.with_reactions(raw_w, listed_w, [rxn_w], [("r_w", None, [(0.0, 1.0)])])
        if as_shifts:
            team_cfg = {
                "id": "t0",
                "abundance": 1.0,
                "rest_logit": 0.0,
                "site_logit": 0.0,
                "setpoint": 0.0,
                "total_scale_mM": float(total_scale_mM),
                "species_weights": {},
                "shifts": [
                    {
                        "kind": "linear_fraction",
                        "species": sid,
                        "scale_mM": 1.0,
                        "reference": 0.0,
                        "gain": float(val),
                    }
                    for sid, val in zip(site_ids, weights, strict=True)
                ],
            }
        else:
            team_cfg = {
                "id": "t0",
                "abundance": 1.0,
                "rest_logit": float(rest_logit),
                "site_logit": float(site_logit),
                "setpoint": float(setpoint),
                "total_scale_mM": float(total_scale_mM),
                "species_weights": dict(zip(site_ids, weights, strict=True)),
            }
        doc["model"]["operators"][0]["collective_teams"] = [
            {
                "id": "ens",
                "team_gain": float(team_gain),
                "mixture": [[float(mixture_val)]],
                "teams": [team_cfg],
            }
        ]
        return doc

    # 3-tier (110, 55) nested & adjacent weights deliver exact flux = sigmoid(1) / 5 on NumPy & JAX.
    target_act = 1.0 / (1.0 + math.exp(-1.0))
    for w_terms in ([big3, mid3, 1.0, -mid3, -big3], [big3, -big3, mid3, -mid3, 1.0]):
        sp_ok = parse_spec(make_weighted_cancel_world(w_terms))
        m_ok = get_model(sp_ok.model)
        st_ok, p_ok = m_ok.initial_values(sp_ok)
        n_ok = species_reactions.node_amounts(st_ok, p_ok, xp=np)
        net_ok = species_reactions._extended_network(p_ok, np.array([1.0]), xp=np)
        rates_ok, _ = species_reactions._extended_route_rates(n_ok, net_ok, p_ok, xp=np)
        la_ok, _, _, tv_ok = species_reactions.evaluate_collective_teams(
            n_ok, np.log(n_ok), p_ok, xp=np, node_mask=p_ok.reaction_routed_node_mask
        )
        assert bool(tv_ok)
        assert math.isclose(math.exp(float(la_ok[0, 0])), target_act, rel_tol=1e-13, abs_tol=0.0)
        assert math.isclose(float(rates_ok.rate[0]), target_act / 5.0, rel_tol=1e-13, abs_tol=0.0)

    # 5-tier cancelling weights and local shifts fail closed across evaluate, half_step, observe.
    ctrl_w = SimpleNamespace(reaction_multiplier=np.array([1.0]))
    for as_shifts in (False, True):
        sp_5 = parse_spec(make_weighted_cancel_world(t5, as_shifts=as_shifts))
        m_5 = get_model(sp_5.model)
        op_5 = m_5.operators[0]
        st_5, p_5 = m_5.initial_values(sp_5)
        n_5 = species_reactions.node_amounts(st_5, p_5, xp=np)
        _, _, _, tv5_np = species_reactions.evaluate_collective_teams(n_5, np.log(n_5), p_5, xp=np)
        assert not bool(tv5_np)
        _, hs5_np = op_5.half_step(st_5, 0.005, ctrl_w, p_5, xp=np)
        assert not bool(hs5_np)
        p5_j = type(p_5)(*(jnp.asarray(v) for v in p_5))
        n5_j = jnp.asarray(n_5)
        m5_j = jnp.array([1.0], dtype=jnp.float64)

        @jax.jit
        def _eval_5_jax(nv, pv, mv):
            net_j = species_reactions._extended_network(pv, mv, xp=jnp)
            _, _, mod_ok = species_reactions.evaluate_constitutive_modifiers(
                nv, net_j, pv, xp=jnp
            )
            return mod_ok

        mod5_j = _eval_5_jax(n5_j, p5_j, m5_j)
        assert not bool(mod5_j)
        with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
            op_5.observe({}, st_5, ctrl_w, p_5, None, m_5, sp_5)
        if not as_shifts:
            hist_5 = type(st_5)(*(np.asarray(v)[None] for v in st_5))
            with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
                m_5.observe_history(np.array([0.0]), hist_5, p_5, np.array([0.0]), sp_5)

    # B1 scale-bypass regression: 1e-14-scaled 5-tier cancellation amplified by
    # total_scale_mM=1e-14, site_logit=1e14, mixture=1e14, or team_gain=1e14 MUST fail closed
    # (never silent 31.6% flux error), while trace total_scale_mM=1e-14 succeeds with exact AD.
    t5_trace = [1e-14 * v for v in t5]
    _, _, ok_tr_direct = species_reactions._compensated_fold_pair_checked(
        np.array(t5_trace, dtype=np.float64)[:, None], xp=np
    )
    assert not bool(ok_tr_direct[0])
    for scale_kw in (
        {"as_shifts": False, "total_scale_mM": 1e-14, "site_logit": 1.0, "team_gain": 1.0},
        {"as_shifts": False, "total_scale_mM": 1.0, "site_logit": 1e14, "team_gain": 1.0},
        {"as_shifts": False, "total_scale_mM": 1.0, "site_logit": 1.0, "mixture_val": 1e14},
        {"as_shifts": True, "total_scale_mM": 1.0, "team_gain": 1e14},
    ):
        doc_sc = make_weighted_cancel_world(t5_trace, **scale_kw)
        sp_sc = parse_spec(doc_sc)
        m_sc = get_model(sp_sc.model)
        op_sc = m_sc.operators[0]
        st_sc, p_sc = m_sc.initial_values(sp_sc)
        n_sc = species_reactions.node_amounts(st_sc, p_sc, xp=np)
        _, _, _, tv_sc = species_reactions.evaluate_collective_teams(
            n_sc, np.log(n_sc), p_sc, xp=np
        )
        assert not bool(tv_sc), f"Scale-bypass not caught for {scale_kw}"
        _, hs_sc = op_sc.half_step(st_sc, 0.005, ctrl_w, p_sc, xp=np)
        assert not bool(hs_sc), f"Scale-bypass half_step not refused for {scale_kw}"

    # Well-conditioned trace ligand (total_scale_mM=1e-14, no 5-tier cancellation) succeeds cleanly
    # with exact activity and finite jax.grad / jax.jacfwd.
    sp_trace_ok = parse_spec(
        make_weighted_cancel_world(
            [1e-14 * big3, 1e-14 * mid3, 1e-14, -1e-14 * mid3, -1e-14 * big3],
            total_scale_mM=1e-14,
        )
    )
    m_tok = get_model(sp_trace_ok.model)
    st_tok, p_tok = m_tok.initial_values(sp_trace_ok)
    n_tok = species_reactions.node_amounts(st_tok, p_tok, xp=np)
    la_tok, _, _, tv_tok = species_reactions.evaluate_collective_teams(
        n_tok, np.log(n_tok), p_tok, xp=np, node_mask=p_tok.reaction_routed_node_mask
    )
    assert bool(tv_tok)
    assert math.isclose(math.exp(float(la_tok[0, 0])), target_act, rel_tol=1e-13, abs_tol=0.0)
    p_tok_j = type(p_tok)(*(jnp.asarray(v) for v in p_tok))
    n_tok_j = jnp.asarray(n_tok)

    def _trace_log_a0(nv, pp_j):
        la, _, _, _ = species_reactions.evaluate_collective_teams(
            nv, jnp.log(nv), pp_j, xp=jnp
        )
        return la[0, 0]

    j_grad_tok = jax.jit(
        lambda x, pp_j: (
            jax.grad(_trace_log_a0, argnums=0)(x, pp_j),
            jax.jacfwd(_trace_log_a0, argnums=0)(x, pp_j),
        )
    )
    g_rev_tok, g_fwd_tok = j_grad_tok(n_tok_j, p_tok_j)
    assert np.all(np.isfinite(np.asarray(g_rev_tok))) and np.all(np.isfinite(np.asarray(g_fwd_tok)))

    # NB1: direct NumPy _safe_two_sum / _compensated_fold_pair_checked on overflow / +Inf + (-Inf)
    # emits zero RuntimeWarning under strict warning mode and fails closed cleanly.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        s_ov, e_ov = species_reactions._safe_two_sum(
            np.array([1e308, np.inf]), np.array([1e308, -np.inf]), xp=np
        )
        _, _, ok_ov = species_reactions._compensated_fold_pair_checked(
            np.array([[1e308, np.inf], [1e308, -np.inf], [-1e308, 1.0]]), xp=np
        )
    assert not caught
    assert np.isinf(s_ov[0]) and np.isnan(s_ov[1]) and np.all(e_ov == 0.0)
    assert not bool(np.any(ok_ov))

    # Collapse-error bound and 4-limb offset cancellation regression:
    # (1) direct _compensated_fold_quad on [2^110, 2^55, 1.0] must report drop >= 1.0 (never 0.0);
    # (2) team weights perm(2^110, 2^55, 1.0) cancelled across setpoint=2^110 and rest_logit=-2^55
    #     must yield exact valid=True, logit=1.0, rate=sigmoid(1)/5 on NumPy and compiled CPU JAX.
    col_hi, col_lo, col_drop = species_reactions._compensated_fold_quad(
        np.array([big3, mid3, 1.0], dtype=np.float64)[:, None], xp=np
    )
    assert float(col_hi[0]) == big3 and float(col_lo[0]) == mid3 and float(col_drop[0]) >= 1.0
    for perm_off in itertools.permutations((big3, mid3, 1.0)):
        sp_off = parse_spec(
            make_weighted_cancel_world(list(perm_off), setpoint=big3, rest_logit=-mid3)
        )
        m_off = get_model(sp_off.model)
        st_off, p_off = m_off.initial_values(sp_off)
        n_off = species_reactions.node_amounts(st_off, p_off, xp=np)
        net_off = species_reactions._extended_network(p_off, np.array([1.0]), xp=np)
        rates_off, _, mod_ok_off = species_reactions._extended_route_rates(
            n_off, net_off, p_off, xp=np, return_mod_valid=True
        )
        c_off = n_off / net_off.volume[None, :]
        on_off, off_off, _, tv_off = species_reactions.evaluate_collective_teams(
            c_off,
            np.log(c_off),
            p_off,
            xp=np,
            node_mask=p_off.reaction_routed_node_mask & net_off.mask,
        )
        node_off = int(net_off.node[0])
        z_off = float(on_off[0, node_off] - off_off[0, node_off])
        assert bool(mod_ok_off) and bool(tv_off) and abs(z_off - 1.0) < 1e-13
        assert math.isclose(float(rates_off.rate[0]), target_act / 5.0, rel_tol=1e-13, abs_tol=0.0)

    p_off_j = type(p_off)(*(jnp.asarray(v) for v in p_off))
    n_off_j = jnp.asarray(n_off)

    @jax.jit
    def _eval_off_jax(nv, pv):
        net_j = species_reactions._extended_network(pv, jnp.ones(1, dtype=jnp.float64), xp=jnp)
        rates_j, _, mod_ok_j = species_reactions._extended_route_rates(
            nv, net_j, pv, xp=jnp, return_mod_valid=True
        )
        return rates_j.rate[0], mod_ok_j

    r_off_j, tv_off_j = _eval_off_jax(n_off_j, p_off_j)
    assert bool(tv_off_j)
    assert math.isclose(float(r_off_j), target_act / 5.0, rel_tol=1e-13, abs_tol=0.0)
    # 5-tier offset cancellation across setpoint + rest_logit still fails closed.
    sp_off5 = parse_spec(
        make_weighted_cancel_world(
            [2.0**220, 2.0**165, big3, mid3, 1.0, -(2.0**165), -big3],
            setpoint=2.0**220,
            rest_logit=-mid3,
        )
    )
    m_off5 = get_model(sp_off5.model)
    st_off5, p_off5 = m_off5.initial_values(sp_off5)
    n_off5 = species_reactions.node_amounts(st_off5, p_off5, xp=np)
    net_off5 = species_reactions._extended_network(p_off5, np.array([1.0]), xp=np)
    _, _, mod_ok_off5 = species_reactions._extended_route_rates(
        n_off5, net_off5, p_off5, xp=np, return_mod_valid=True
    )
    c_off5 = n_off5 / net_off5.volume[None, :]
    _, _, _, tv_off5 = species_reactions.evaluate_collective_teams(
        c_off5,
        np.log(c_off5),
        p_off5,
        xp=np,
        node_mask=p_off5.reaction_routed_node_mask & net_off5.mask,
    )
    assert not bool(mod_ok_off5) and not bool(tv_off5)

    # Non-power-of-two scalar mul/div rounding cancellation guard (total_scale_mM, site_logit,
    # team_gain, mixture = 1.3) fails closed on NumPy, compiled CPU JAX, and runner.run while
    # well-conditioned 1.3 worlds still succeed with exact AD; plus DAZ/FTZ-immune upper addition.
    w53 = (1.0 + 2.0**-52) * (2.0**53)
    w55 = (1.0 + 2.0**-52) * (2.0**55)
    for idx_np2, np2_doc in enumerate(
        (
            make_weighted_cancel_world(
                [big3, mid3, 1.0],
                total_scale_mM=1.3,
                setpoint=big3 / 1.3,
                rest_logit=-(mid3 / 1.3),
            ),
            make_weighted_cancel_world([w53, 1.0], site_logit=1.3, rest_logit=-(1.3 * w53)),
            make_weighted_cancel_world(
                [big3, w55, 1.0],
                setpoint=big3,
                team_gain=1.3,
                rest_logit=-(1.3 * w55),
            ),
        )
    ):
        np2_doc["execution"]["jit"] = False
        sp_np2 = parse_spec(np2_doc)
        m_np2 = get_model(sp_np2.model)
        st_np2, p_np2 = m_np2.initial_values(sp_np2)
        n_np2 = species_reactions.node_amounts(st_np2, p_np2, xp=np)
        net_np2 = species_reactions._extended_network(p_np2, np.array([1.0]), xp=np)
        _, _, ok_np2_np = species_reactions._extended_route_rates(
            n_np2, net_np2, p_np2, xp=np, return_mod_valid=True
        )
        assert not bool(ok_np2_np), f"non-pow2 exploit #{idx_np2} must fail closed on NumPy"
        _, hs_np2 = m_np2.operators[0].half_step(st_np2, 0.005, ctrl_w, p_np2, xp=np)
        assert not bool(hs_np2), f"non-pow2 exploit #{idx_np2} must fail closed in half_step"
        if idx_np2 == 0:
            p_np2_j = type(p_np2)(*(jnp.asarray(v) for v in p_np2))
            _, ok_np2_j = _eval_off_jax(jnp.asarray(n_np2), p_np2_j)
            assert not bool(ok_np2_j)

    # 2-team non-power-of-two mixture=[[1.3, -1.0], [0.0, 1.0]] cancellation fails closed.
    sp_mix_np2 = parse_spec(
        make_3team_world(
            {"team_0": 1.0},
            rest_logit=0.0,
            team_weights_list=[
                {"A0": w53, "A1": 1.0, "A2": 0.0},
                {"A0": 1.3 * w53, "A1": 0.0, "A2": 0.0},
                {"A0": 0.0, "A1": 0.0, "A2": 0.0},
            ],
            mix=[[1.3, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
    )
    m_mnp2 = get_model(sp_mix_np2.model)
    st_mnp2, p_mnp2 = m_mnp2.initial_values(sp_mix_np2)
    n_mnp2 = species_reactions.node_amounts(st_mnp2, p_mnp2, xp=np)
    _, _, _, tv_mnp2_np = species_reactions.evaluate_collective_teams(
        n_mnp2, np.log(n_mnp2), p_mnp2, xp=np, node_mask=p_mnp2.reaction_routed_node_mask
    )
    _, _, _, tv_mnp2_j = eval_3team_j(
        jnp.asarray(n_mnp2), type(p_mnp2)(*(jnp.asarray(v) for v in p_mnp2))
    )
    assert not bool(tv_mnp2_np) and not bool(tv_mnp2_j)

    # Well-conditioned non-power-of-two 1.3 world passes cleanly on NumPy & JAX with finite grad
    # (padded with 4 zero weights to reuse j_grad_tok without an extra XLA compilation).
    sp_np2_ok = parse_spec(
        make_weighted_cancel_world(
            [1.3, 0.0, 0.0, 0.0, 0.0],
            total_scale_mM=1.3,
            site_logit=1.3,
            team_gain=1.3,
            rest_logit=-0.69,
        )
    )
    m_np2_ok = get_model(sp_np2_ok.model)
    st_np2_ok, p_np2_ok = m_np2_ok.initial_values(sp_np2_ok)
    n_np2_ok = species_reactions.node_amounts(st_np2_ok, p_np2_ok, xp=np)
    la_13, _, _, tv_13 = species_reactions.evaluate_collective_teams(
        n_np2_ok, np.log(n_np2_ok), p_np2_ok, xp=np
    )
    assert bool(tv_13) and math.isclose(
        math.exp(float(la_13[0, 0])), 1.0 / (1.0 + math.exp(-1.0)), rel_tol=1e-13, abs_tol=0.0
    )
    p_13_j = type(p_np2_ok)(*(jnp.asarray(v) for v in p_np2_ok))
    g_13, _ = j_grad_tok(jnp.asarray(n_np2_ok), p_13_j)
    assert np.all(np.isfinite(np.asarray(g_13)))

    # DAZ/FTZ-immune _safe_nonneg_add_upper: normal-near-subnormal and subnormal pairs agree
    # bitwise between NumPy and compiled CPU JAX and strictly satisfy u >= a + b.
    daz_a = np.array([2.0**-971, 2.0**-971, 2.0**-1023, 2.0**-1074, 2.0**-919], dtype=np.float64)
    daz_b = np.array(
        [
            1.25 * (2.0**-1022),
            (2.0**-1022) + (2.0**-1074),
            2.0**-1074,
            2.0**-1074,
            (2.0**-971) + (2.0**-1023),
        ],
        dtype=np.float64,
    )
    u_daz_np = species_reactions._safe_nonneg_add_upper(daz_a, daz_b, xp=np)
    for xa, xb, xu in zip(daz_a, daz_b, u_daz_np, strict=True):
        assert Fraction(float(xu)) >= Fraction(float(xa)) + Fraction(float(xb))

    # Exact RNDU directed-rounding checks on _safe_nonneg_scale and _safe_nonneg_div:
    # (1) gain=9, d=fl(1e-13/9) -> 9*d > 1e-13 refuses; adjacent low control passes;
    # (2) scale=7, d=fl(1e-13*7) -> d/7 > 1e-13 refuses; adjacent low control passes.
    tol_f = species_reactions.COMPENSATED_FOLD_PRECISION_TOL
    pows_5 = [2.0**220, 2.0**165, big3, mid3]
    for g_rndu, sc_rndu in ((9.0, 1.0), (1.0, 7.0)):
        d0_r = tol_f * sc_rndu / g_rndu
        for d_r, expect_ok in ((math.nextafter(d0_r, 0.0), True), (d0_r, False)):
            w_r = [*pows_5, d_r, *(-v for v in reversed(pows_5))]
            sp_r = parse_spec(
                make_weighted_cancel_world(w_r, total_scale_mM=sc_rndu, team_gain=g_rndu)
            )
            m_r = get_model(sp_r.model)
            st_r, p_r = m_r.initial_values(sp_r)
            n_r = species_reactions.node_amounts(st_r, p_r, xp=np)
            net_r = species_reactions._extended_network(p_r, np.array([1.0]), xp=np)
            _, _, ok_r_np = species_reactions._extended_route_rates(
                n_r, net_r, p_r, xp=np, return_mod_valid=True
            )
            assert bool(ok_r_np) is expect_ok
    rndu_vals = np.array(
        [
            math.nextafter(tol_f / 9.0, 0.0),
            tol_f / 9.0,
            math.nextafter(tol_f * 7.0, 0.0),
            tol_f * 7.0,
        ],
        dtype=np.float64,
    )
    rndu_s = np.array([9.0, 9.0, 7.0, 7.0], dtype=np.float64)
    rndu_m = np.ones(4, dtype=bool)
    sc_u_np = species_reactions._safe_nonneg_scale(rndu_s[:2], rndu_vals[:2], rndu_m[:2], xp=np)
    dv_u_np = species_reactions._safe_nonneg_div(rndu_vals[2:], rndu_s[2:], rndu_m[2:], xp=np)
    assert float(sc_u_np[0]) <= tol_f < float(sc_u_np[1])
    assert float(dv_u_np[0]) <= tol_f < float(dv_u_np[1])

    # Sensor product rounding & subnormal-underflow guard: cancellation (u=2^-27) and tiny_product
    # (2^-1022 * 0.5) fail closed on NumPy & compiled CPU JAX, while exact_product (1+2u)^2 and
    # normal_product (2*2^-1022 * 0.5) succeed with exact logit=1.0 (3-slot weight width reuses
    # compiled _eval_off_jax with zero extra XLA compilation).
    t_min, u_p = 2.0**-1022, 2.0**-27
    prod_cases = (
        ("cancellation", [1.0 + u_p, -(1.0 + 2.0 * u_p), 0.0], 1.0 + u_p, u_p * u_p, False),
        ("tiny_product", [t_min, 0.0, 0.0], 0.5, t_min, False),
        (
            "exact_product",
            [1.0 + 2.0 * u_p, -(1.0 + 4.0 * u_p), 0.0],
            1.0 + 2.0 * u_p,
            4.0 * u_p * u_p,
            True,
        ),
        ("normal_product", [2.0 * t_min, 0.0, 0.0], 0.5, t_min, True),
    )

    for p_name, p_w, p_c0, p_sc, p_expect in prod_cases:
        p_doc = make_weighted_cancel_world(p_w, total_scale_mM=p_sc)
        p_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = float(p_c0)
        sp_p = parse_spec(p_doc)
        m_p = get_model(sp_p.model)
        op_p = m_p.operators[0]
        st_p, pp = m_p.initial_values(sp_p)
        n_p = species_reactions.node_amounts(st_p, pp, xp=np)
        net_p = species_reactions._extended_network(pp, np.array([1.0]), xp=np)
        _, _, ok_p_np = species_reactions._extended_route_rates(
            n_p, net_p, pp, xp=np, return_mod_valid=True
        )
        _, hs_p_np = op_p.half_step(st_p, 0.005, ctrl_w, pp, xp=np)
        assert bool(ok_p_np) is p_expect and bool(hs_p_np) is p_expect, p_name
        pp_j = type(pp)(*(jnp.asarray(v) for v in pp))
        _, ok_p_j = _eval_off_jax(jnp.asarray(n_p), pp_j)
        assert bool(ok_p_j) is p_expect, p_name

    # B1-R5 subnormal-to-normal-min round-up cliff (exact 2^-1022 - 2^-1075), subnormal
    # site_logit/team_gain/sensor-quotient refusals, and runtime _safe_nonneg_div(2^-1074, 2^-1074).
    b1r5_doc = make_weighted_cancel_world(
        [(2.0 - 2.0**-52) * (2.0**-512), -t_min, 0.0],
        total_scale_mM=t_min,
        site_logit=2.0**53,
    )
    b1r5_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = 2.0**-511
    sp_b1r5 = parse_spec(b1r5_doc)
    m_b1r5 = get_model(sp_b1r5.model)
    st_b1r5, p_b1r5 = m_b1r5.initial_values(sp_b1r5)
    n_b1r5 = species_reactions.node_amounts(st_b1r5, p_b1r5, xp=np)
    net_b1r5 = species_reactions._extended_network(p_b1r5, np.array([1.0]), xp=np)
    _, _, ok_b1r5_np = species_reactions._extended_route_rates(
        n_b1r5, net_b1r5, p_b1r5, xp=np, return_mod_valid=True
    )
    _, ok_b1r5_j = _eval_off_jax(
        jnp.asarray(n_b1r5), type(p_b1r5)(*(jnp.asarray(v) for v in p_b1r5))
    )
    assert not bool(ok_b1r5_np) and not bool(ok_b1r5_j)

    _node_amounts_j = jax.jit(lambda s, pp: species_reactions.node_amounts(s, pp, xp=jnp))
    big_c = 2.0**1023
    for c_label, c_doc, c_expect in (
        ("sub_site", make_weighted_cancel_world([big_c, 0.0, 0.0], site_logit=t_min / 2.0), False),
        ("sub_gain", make_weighted_cancel_world([big_c, 0.0, 0.0], team_gain=t_min / 2.0), False),
        ("sub_sensor", make_weighted_cancel_world([big_c, 0.0, 0.0]), False),
        ("sub_quot", make_weighted_cancel_world([1.0, 0.0, 0.0], total_scale_mM=t_min), False),
        ("norm_quot", make_weighted_cancel_world([1.0, 0.0, 0.0], total_scale_mM=t_min), True),
    ):
        if c_label == "sub_sensor":
            c_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = t_min / 2.0
        elif c_label in ("sub_quot", "norm_quot"):
            c_doc["model"]["cells"][0]["volume_pL"] = 2.0
            c_doc["model"]["cells"][0]["initial_amount_fmol"]["W00"] = (
                t_min if c_label == "sub_quot" else 2.0 * t_min
            )
        sp_cc = parse_spec(c_doc)
        m_cc = get_model(sp_cc.model)
        st_cc, p_cc = m_cc.initial_values(sp_cc)
        n_cc = species_reactions.node_amounts(st_cc, p_cc, xp=np)
        p_cc_j = type(p_cc)(*(jnp.asarray(v) for v in p_cc))
        st_cc_j = type(st_cc)(*(jnp.asarray(v) for v in st_cc))
        n_cc_j = _node_amounts_j(st_cc_j, p_cc_j)
        net_cc = species_reactions._extended_network(p_cc, np.array([1.0]), xp=np)
        _, _, ok_cc_np = species_reactions._extended_route_rates(
            n_cc, net_cc, p_cc, xp=np, return_mod_valid=True
        )
        _, ok_cc_j = _eval_off_jax(n_cc_j, p_cc_j)
        assert bool(ok_cc_np) is c_expect and bool(ok_cc_j) is c_expect, c_label

    ulp0 = np.array([math.ulp(0.0)], dtype=np.float64)
    div_rt_np = species_reactions._safe_nonneg_div(ulp0, ulp0, np.array([True]), xp=np)
    assert np.isinf(div_rt_np[0])

    # DAZ/FTZ-immune exact binary64 addition in _add_subnormal_zero_safe and node_amounts:
    # covers all 4 D569 subnormal-regime checkpoint splits, signed zeros, subnormal boundaries,
    # power-of-two rounding cliffs, exp=60/61 threshold boundary, non-finite inputs, and exact AD.
    u_sub = math.ulp(0.0)
    max_sub = math.nextafter(t_min, 0.0)
    add_a = np.array(
        [
            t_min,
            2.0 * t_min,
            0.5 * t_min,
            1.5 * t_min,
            t_min,
            -0.5 * t_min,
            u_sub,
            u_sub,
            max_sub,
            0.0,
            -0.0,
            0.0,
            -0.0,
            2.0**-970 + t_min,
            2.0**-969,
            2.0**-969,
            math.nextafter(2.0**-962, 0.0),
            2.0**-962,
            1.0,
            math.inf,
            -math.inf,
            math.inf,
            math.nan,
        ],
        dtype=np.float64,
    )
    add_b = np.array(
        [
            0.5 * t_min,
            -0.5 * t_min,
            0.5 * t_min,
            -t_min,
            -1.5 * t_min,
            -0.5 * t_min,
            u_sub,
            -u_sub,
            u_sub,
            0.0,
            -0.0,
            -0.0,
            0.0,
            0.5 * t_min,
            -max_sub,
            -0.5 * t_min,
            math.nextafter(2.0**-962, 0.0),
            -0.5 * t_min,
            u_sub,
            0.5 * t_min,
            0.5 * t_min,
            -math.inf,
            0.5 * t_min,
        ],
        dtype=np.float64,
    )
    with np.errstate(all="ignore"):
        add_ref = add_a + add_b
        add_np = species_reactions._add_subnormal_zero_safe(add_a, add_b, xp=np)
    ref_nan = np.isnan(add_ref)
    assert np.array_equal(ref_nan, np.isnan(add_np))
    assert bits(add_ref[~ref_nan]) == bits(add_np[~ref_nan])

    # End-to-end node_amounts, route_rates, and half_step parity on the 4 D569 checkpoint splits
    # (reusing _node_amounts_j and _eval_off_jax with zero extra world-level JIT compiles).
    split_doc = make_weighted_cancel_world([1.0, 0.0, 0.0], total_scale_mM=t_min)
    sp_split = parse_spec(split_doc)
    m_split = get_model(sp_split.model)
    op_split = m_split.operators[0]
    st_split0, p_split0 = m_split.initial_values(sp_split)
    w00_idx = list(sp_split.model.species_ids).index("W00")
    w00_row = np.asarray(p_split0.reaction_rows).tolist().index(w00_idx)
    for sp_label, ref_val, inc_val, expect_amt, expect_ok in (
        ("add_half", t_min, 0.5 * t_min, 1.5 * t_min, True),
        ("subtract_half", 2.0 * t_min, -0.5 * t_min, 1.5 * t_min, True),
        ("two_halves", 0.5 * t_min, 0.5 * t_min, t_min, True),
        ("cancel_to_half", 1.5 * t_min, -t_min, 0.5 * t_min, False),
    ):
        ref_arr = np.array(p_split0.amount_reference, copy=True)
        ref_arr[w00_idx, 0] = ref_val
        inc_arr = np.array(st_split0.amount_increment, copy=True)
        inc_arr[w00_idx, 0] = inc_val
        p_sp = p_split0._replace(amount_reference=ref_arr)
        st_sp = st_split0._replace(amount_increment=inc_arr)
        p_sp_j = type(p_sp)(*(jnp.asarray(v) for v in p_sp))
        st_sp_j = type(st_sp)(*(jnp.asarray(v) for v in st_sp))
        n_sp_np = species_reactions.node_amounts(st_sp, p_sp, xp=np)
        n_sp_j = np.asarray(_node_amounts_j(st_sp_j, p_sp_j))
        assert bits(n_sp_np) == bits(n_sp_j), sp_label
        assert float(n_sp_j[w00_row, 0]) == expect_amt, sp_label
        net_sp = species_reactions._extended_network(p_sp, np.array([1.0]), xp=np)
        r_sp_np, _, ok_sp_np = species_reactions._extended_route_rates(
            n_sp_np, net_sp, p_sp, xp=np, return_mod_valid=True
        )
        r_sp_j, ok_sp_j = _eval_off_jax(jnp.asarray(n_sp_j), p_sp_j)
        _, hs_sp_np = op_split.half_step(st_sp, 0.005, ctrl_w, p_sp, xp=np)
        assert (
            bool(ok_sp_np) is expect_ok
            and bool(ok_sp_j) is expect_ok
            and bool(hs_sp_np) is expect_ok
        ), sp_label
        if expect_ok:
            assert math.isclose(
                float(r_sp_j), float(r_sp_np.rate[0]), rel_tol=1e-13, abs_tol=0.0
            ), sp_label

    # DAZ/FTZ-immune power-of-2 bit unscaling (exact IEEE-754 RNE incl. carry-to-normal and
    # 2^-1075 tie-to-even), sign-part helpers, and scheduled subnormal supply (4t, 8t, 12t fmol/s).
    unsc_in = np.array(
        [
            0.0,
            -0.0,
            math.ldexp(1.0, -766),
            math.ldexp(1.0, -767),
            math.ldexp(1.5, -767),
            math.nextafter(math.ldexp(1.0, -766), 0.0),
            -math.nextafter(math.ldexp(1.0, -766), 0.0),
            math.ldexp(1.0, -819),
            math.nextafter(math.ldexp(1.0, -819), math.inf),
            -math.nextafter(math.ldexp(1.0, -819), math.inf),
            math.ldexp(1.0, -820),
            math.inf,
            -math.inf,
            math.nan,
        ],
        dtype=np.float64,
    )
    with np.errstate(all="ignore"):
        unsc_ref = unsc_in * math.ldexp(1.0, -256)
        unsc_np = species_reactions._unscale_f64_pow2(unsc_in, np.uint64(256), xp=np)
    sp_vals = np.array(
        [0.0, -0.0, 0.25 * t_min, -0.25 * t_min, 0.5 * t_min, -0.5 * t_min, t_min, -t_min, math.nan]
    )
    g_add_x = np.array([1.0, t_min, 0.5 * t_min, 0.0], dtype=np.float64)
    g_add_y = np.array([2.0, 0.5 * t_min, 0.5 * t_min, 0.0], dtype=np.float64)

    @jax.jit
    def _batch_sub_helpers_a(
        da, db, rs, rv, rm, u0a, aa, ab, gax, gay, ui, sv
    ):
        g_pair = jax.vmap(
            jax.grad(
                lambda x, y: species_reactions._add_subnormal_zero_safe(x, y, xp=jnp),
                argnums=(0, 1),
            )
        )(gax, gay)
        return (
            species_reactions._safe_nonneg_add_upper(da, db, xp=jnp),
            species_reactions._safe_nonneg_scale(rs[:2], rv[:2], rm[:2], xp=jnp),
            species_reactions._safe_nonneg_div(rv[2:], rs[2:], rm[2:], xp=jnp),
            species_reactions._safe_nonneg_div(u0a, u0a, jnp.array([True]), xp=jnp),
            species_reactions._add_subnormal_zero_safe(aa, ab, xp=jnp),
            g_pair[0],
            g_pair[1],
            species_reactions._unscale_f64_pow2(ui, jnp.uint64(256), xp=jnp),
            species_reactions._pos_part_subnormal_safe(sv, xp=jnp),
            species_reactions._neg_part_subnormal_safe(sv, xp=jnp),
        )

    (
        u_daz_j,
        sc_u_j,
        dv_u_j,
        div_rt_j,
        add_j,
        ga_j,
        gb_j,
        unsc_j,
        pos_j,
        neg_j,
    ) = (
        np.asarray(x)
        for x in _batch_sub_helpers_a(
            jnp.asarray(daz_a),
            jnp.asarray(daz_b),
            jnp.asarray(rndu_s),
            jnp.asarray(rndu_vals),
            jnp.asarray(rndu_m),
            jnp.asarray(ulp0),
            jnp.asarray(add_a),
            jnp.asarray(add_b),
            jnp.asarray(g_add_x),
            jnp.asarray(g_add_y),
            jnp.asarray(unsc_in),
            jnp.asarray(sp_vals),
        )
    )
    assert bits(u_daz_np) == bits(u_daz_j)
    assert bits(sc_u_np) == bits(sc_u_j) and bits(dv_u_np) == bits(dv_u_j)
    assert np.isinf(div_rt_j[0]) and bits(div_rt_np) == bits(div_rt_j)
    assert np.array_equal(ref_nan, np.isnan(add_j))
    assert bits(add_ref[~ref_nan]) == bits(add_j[~ref_nan])
    assert np.all(ga_j == 1.0) and np.all(gb_j == 1.0)
    un_nan = np.isnan(unsc_ref)
    assert np.array_equal(un_nan, np.isnan(unsc_np)) and np.array_equal(un_nan, np.isnan(unsc_j))
    assert bits(unsc_ref[~un_nan]) == bits(unsc_np[~un_nan]) == bits(unsc_j[~un_nan])
    sp_nan = np.isnan(sp_vals)
    assert bits(np.maximum(sp_vals, 0.0)[~sp_nan]) == bits(pos_j[~sp_nan])
    assert bits(np.maximum(-sp_vals, 0.0)[~sp_nan]) == bits(neg_j[~sp_nan])

    # Consolidated 4-cell scheduled subnormal supply (4t, 8t, 12t fmol/s for 1/8 s -> 0.5t, t,
    # 1.5t, plus preloaded 1.5t control on cell_3) with regulated K leak channels: ONE compiled
    # split_step verifies quadrature, idle inner transport preservation, step-2 A->B readout,
    # B1 reservoir guard, B1/B2 regulated K leak parity (t + 0.5t -> gate 0.6), and B3-R2 ranges.
    from collections import namedtuple

    from cells.operators import species_regulated_availability as sra
    from validation.tissue import regulated_availability_fixtures as raf

    dt_sup = 0.125
    sup_mults = (1.0, 2.0, 3.0)
    sup_cells = [(f"cell_{i}", 1.0) for i in range(4)]
    sup_raw = rfx.species_world(
        ("A", "B", "S00"),
        faces=False,
        cells=sup_cells,
        contacts=[(f"contact_{i}", c, "ecs_0") for i, (c, _) in enumerate(sup_cells)],
        dt=dt_sup,
        end=2.0 * dt_sup,
        observation_times=[0.0, dt_sup, 2.0 * dt_sup],
    )
    for c_entry, s0_val in zip(
        sup_raw["model"]["cells"], (t_min, t_min, t_min, 1.5 * t_min), strict=True
    ):
        amts = c_entry["initial_amount_fmol"]
        amts["K"], amts["Na"] = amts["Na"], amts["K"]
        amts.update({"A": 1.0, "B": 0.5, "S00": s0_val})
    sup_raw["model"]["channels"] = [
        {
            "id": f"leak_{i}",
            "membrane_id": f"wall_cell_{i}",
            "kinetic_law": "cells.channel.kleak_always_open@1",
            "max_permeability_m_per_s": 1e-11,
            "abundance": 1.0,
            "initial_gate": [],
            "permeant_ions": [{"species_id": "K", "relative_permeability": 1.0}],
        }
        for i in range(4)
    ]
    sup_raw["execution"]["channel_capacity"] = 4
    sup_raw["experiment"]["channel_controls"] = [
        {
            "channel_id": f"leak_{i}",
            "schedule": [{"time": 0.0, "availability": 1.0}, {"time": dt_sup, "availability": 0.0}],
        }
        for i in range(4)
    ]
    sup_listed = [rfx.species(s, moieties={"unit": 1}, mu=0.0) for s in ("A", "B", "S00")]
    sup_fill = rfx.mass_action("fill", {"cells": "all"}, {}, {"S00": 1}, 4.0 * t_min)
    sup_read = {
        "id": "read",
        "sites": {"cells": "all"},
        "reactants": {"A": 1},
        "products": {"B": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 1.0,
        "saturation_mM": {"A": 1.0, "B": 1.0},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t", "mode": "active"}],
    }
    sup_controls = [
        ("fill", f"cell_{i}", [(0.0, k), (dt_sup, 0.0)]) for i, k in enumerate((*sup_mults, 0.0))
    ] + [("read", None, [(0.0, 0.0), (dt_sup, 1.0)])]
    sup_doc = rfx.with_reactions(sup_raw, sup_listed, [sup_fill, sup_read], sup_controls, c0=1.0)
    sup_doc["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_sup",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t",
                    "abundance": 1.0,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.0,
                    "total_scale_mM": t_min,
                    "species_weights": {"S00": 1.0, "A": 0.0},
                }
            ],
        }
    ]
    ch_act = raf.hill_coupling(
        "read_s",
        "channel",
        [f"leak_{i}" for i in range(4)],
        "S00",
        "hill_activation",
        t_min,
        1.0,
    )
    sup_doc = raf.with_coupling(sup_doc, species=["S00"], couplings=[ch_act])
    sp_sup = parse_spec(sup_doc)
    m_sup = get_model(sp_sup.model)
    op_sup = m_sup.operators[0]
    st_sup0, p_sup = m_sup.initial_values(sp_sup)
    s00_i = list(sp_sup.model.species_ids).index("S00")
    k_idx = list(sp_sup.model.species_ids).index("K")
    ctrls_sup = cs.control_values(sp_sup, [0.0, dt_sup])
    ctrl_fill = m_sup.CONTROL_TYPE(*(v[0] for v in ctrls_sup))
    ctrl_read = m_sup.CONTROL_TYPE(*(v[1] for v in ctrls_sup))
    p_sup_j = type(p_sup)(*(jnp.asarray(v) for v in p_sup))
    st_sup0_j = type(st_sup0)(*(jnp.asarray(v) for v in st_sup0))
    ctrl_fill_j = jax.tree.map(jnp.asarray, ctrl_fill)
    ctrl_read_j = jax.tree.map(jnp.asarray, ctrl_read)

    step_sup_j = jax.jit(
        lambda s, c, ar, tw, tp: m_sup.checked_step(
            s,
            dt_sup,
            c,
            p_sup_j._replace(
                amount_reference=ar,
                reaction_mod_team_weight_val=tw,
                reaction_mod_team_params=tp,
            ),
            p_sup_j.active,
        )
    )
    mid_j, ok_m_j = step_sup_j(
        st_sup0_j,
        ctrl_fill_j,
        p_sup_j.amount_reference,
        p_sup_j.reaction_mod_team_weight_val,
        p_sup_j.reaction_mod_team_params,
    )
    assert bool(ok_m_j)
    # Pure NumPy 4-half-step reference (avoids compiling standalone inner.checked_step for xp=np).
    mid_ch, ok_ch_m = op_sup.half_step(st_sup0, 0.5 * dt_sup, ctrl_fill, p_sup, xp=np)
    mid_np, ok_m2_np = op_sup.half_step(mid_ch, 0.5 * dt_sup, ctrl_fill, p_sup, xp=np)
    end_np, ok_e1_np = op_sup.half_step(mid_np, 0.5 * dt_sup, ctrl_read, p_sup, xp=np)
    end_np, ok_e2_np = op_sup.half_step(end_np, 0.5 * dt_sup, ctrl_read, p_sup, xp=np)
    end_j, ok_e_j = step_sup_j(
        mid_j,
        ctrl_read_j,
        p_sup_j.amount_reference,
        p_sup_j.reaction_mod_team_weight_val,
        p_sup_j.reaction_mod_team_params,
    )
    assert bool(ok_ch_m) and bool(ok_m2_np) and bool(ok_e1_np) and bool(ok_e2_np) and bool(ok_e_j)

    # Non-power-of-two 1.3 cancellation refused on compiled checked_step (reuses step_sup_j).
    np2_sup_doc = copy.deepcopy(sup_doc)
    for c_entry in np2_sup_doc["model"]["cells"]:
        c_entry["initial_amount_fmol"]["S00"] = 1.0
    t_np2_cfg = np2_sup_doc["model"]["operators"][0]["collective_teams"][0]["teams"][0]
    t_np2_cfg.update(
        {
            "total_scale_mM": 1.0,
            "site_logit": 1.3,
            "rest_logit": -(1.3 * w53),
            "species_weights": {"S00": w53, "A": 1.0},
        }
    )
    sp_np2_step = parse_spec(np2_sup_doc)
    st_np2_step, p_np2_step = m_sup.initial_values(sp_np2_step)
    _, ok_np2_step_j = step_sup_j(
        type(st_np2_step)(*(jnp.asarray(v) for v in st_np2_step)),
        ctrl_read_j,
        jnp.asarray(p_np2_step.amount_reference),
        jnp.asarray(p_np2_step.reaction_mod_team_weight_val),
        jnp.asarray(p_np2_step.reaction_mod_team_params),
    )
    assert not bool(ok_np2_step_j)

    for idx, k_val in enumerate(sup_mults):
        target_sup = 0.5 * k_val * t_min
        for field_val in (
            float(mid_j.amount_increment[s00_i, idx]),
            float(mid_j.reaction_produced_fmol[s00_i, idx]),
            float(mid_j.reaction_extent_fmol[idx]),
        ):
            assert math.isclose(field_val, target_sup, rel_tol=1e-13, abs_tol=0.0)
        assert math.isclose(
            float(end_j.reaction_extent_fmol[4 + idx]),
            float(end_np.reaction_extent_fmol[4 + idx]),
            rel_tol=1e-13,
            abs_tol=0.0,
        )
    # Regulated K leak channel parity: cell_1 (fed t + 0.5t = 1.5t at mid-step) matches cell_3.
    assert float(mid_j.amount_increment[k_idx, 1]) != 0.0
    assert math.isclose(
        float(mid_j.amount_increment[k_idx, 1]),
        float(mid_j.amount_increment[k_idx, 3]),
        rel_tol=1e-13,
    )

    # Audit R1 & R2 regressions (B1-B5, NB1, NB3, B1-R2..B3-R2, NB1-R2):
    # (B5 & NB1) Scalar uint64 subtraction must emit zero RuntimeWarning; subnormal unscale exact.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert float(species_reactions._add_subnormal_zero_safe(t_min, t_min, xp=np)) == 2.0 * t_min
        assert float(species_reactions._add_subnormal_zero_safe(0.0, 0.0, xp=np)) == 0.0
        assert (
            float(species_reactions._unscale_f64_pow2(1.0, np.uint64(256), xp=np))
            == math.ldexp(1.0, -256)
        )
        assert (
            float(species_reactions._unscale_f64_pow2(0.5 * t_min, np.uint64(1), xp=np))
            == 0.25 * t_min
        )

    # (B4) _chemical_energy_subnormal_safe keeps normal energy when n >= 2^-423 & dn subnormal.
    b4_n = np.array([[1.0]], dtype=np.float64)
    b4_dn = np.array([[0.5 * t_min]], dtype=np.float64)
    b4_v = np.array([[2.0]], dtype=np.float64)
    b4_std = np.array([10.0], dtype=np.float64)
    c4_np, m4_np, s4_np = species_reactions._chemical_energy_subnormal_safe(
        b4_n, b4_dn, b4_v, 310.0, b4_std, xp=np
    )
    j_ce_unit = jax.jit(
        lambda a, b: species_reactions._chemical_energy_subnormal_safe(
            a, b, jnp.asarray(b4_v), 310.0, jnp.asarray(b4_std), xp=jnp
        )
    )
    c4_j, m4_j, s4_j = j_ce_unit(jnp.asarray(b4_n), jnp.asarray(b4_dn))
    assert math.isclose(float(c4_j[0, 0]), float(c4_np[0, 0]), rel_tol=1e-14)
    assert math.isclose(float(m4_j[0, 0]), float(m4_np[0, 0]), rel_tol=1e-14)
    assert float(s4_j[0, 0]) == 5.0 * t_min and float(c4_j[0, 0]) < 0.0

    # (B1 reservoir guard & NB3 raw-bit positivity) Illegal 0.5*t on reservoir refused on both
    # backends (reusing compiled step_sup_j); valid subnormal ref=t, inc=-0.5*t accepted.
    bad_res = np.array(st_sup0.extracellular_amount_increment, copy=True)
    bad_res[s00_i, 0] = 0.5 * t_min
    st_bad_res = st_sup0._replace(extracellular_amount_increment=bad_res)
    ok_res_np = m_sup.domain_valid(st_bad_res, p_sup, p_sup.active, xp=np)
    _, ok_res_j = step_sup_j(
        type(st_bad_res)(*(jnp.asarray(v) for v in st_bad_res)),
        ctrl_fill_j,
        p_sup_j.amount_reference,
        p_sup_j.reaction_mod_team_weight_val,
        p_sup_j.reaction_mod_team_params,
    )
    assert not bool(ok_res_np) and not bool(ok_res_j)

    b_idx = list(sp_sup.model.species_ids).index("B")
    ref_nb3 = np.array(p_sup.amount_reference, copy=True)
    ref_nb3[b_idx, 0] = t_min
    inc_nb3 = np.array(st_sup0.amount_increment, copy=True)
    inc_nb3[b_idx, 0] = -0.5 * t_min
    p_nb3 = p_sup._replace(amount_reference=ref_nb3)
    st_nb3 = st_sup0._replace(amount_increment=inc_nb3)
    dv_nb3_np = species_reactions._extended_reactions_domain_valid(st_nb3, p_nb3, xp=np)
    dv_nb3_j = jax.jit(
        lambda s, pp: species_reactions._extended_reactions_domain_valid(s, pp, xp=jnp)
    )(
        type(st_nb3)(*(jnp.asarray(v) for v in st_nb3)),
        type(p_nb3)(*(jnp.asarray(v) for v in p_nb3)),
    )
    assert bool(dv_nb3_np) is True and bool(dv_nb3_j) is True

    # (B2 & B3-R2) sra.route_factors and sra.range_valid on subnormal-fed and subnormal conc.
    rf_np = sra.route_factors(mid_ch, p_sup, xp=np)
    rf_j = np.asarray(
        jax.jit(lambda s, pp: sra.route_factors(s, pp, xp=jnp))(
            type(mid_ch)(*(jnp.asarray(v) for v in mid_ch)), p_sup_j
        )
    )
    assert math.isclose(float(rf_np[1]), 0.6, rel_tol=1e-12)
    assert math.isclose(float(rf_j[1]), float(rf_np[1]), rel_tol=1e-14)
    assert math.isclose(float(rf_j[3]), 0.6, rel_tol=1e-12)

    rng_extra = (
        "coupling_route_low",
        "coupling_route_high",
        "coupling_population_channel",
        "coupling_site_population",
    )
    RngLayout = namedtuple("RngLayout", (*p_sup._fields, *rng_extra))
    p_rng = RngLayout(
        *p_sup,
        np.full(4, 1.25 * t_min),
        np.full(4, 2.0 * t_min),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
    )
    used_rng = np.ones(4, dtype=bool)
    j_rv = jax.jit(lambda s, pp, u: sra.range_valid(s, pp, u, xp=jnp))
    rv_np = sra.range_valid(mid_ch, p_rng, used_rng, xp=np)
    rv_j = j_rv(
        type(mid_ch)(*(jnp.asarray(v) for v in mid_ch)),
        RngLayout(*(jnp.asarray(v) for v in p_rng)),
        jnp.asarray(used_rng),
    )
    assert bool(rv_np) is True and bool(rv_j) is True

    # (NB1-R2) _log_pos_subnormal_safe returns NaN on negative subnormals (not -inf) without warns.
    ulp0 = math.ldexp(1.0, -1074)
    neg_log_arr = np.array([-0.5 * t_min, -ulp0], dtype=np.float64)
    assert np.all(np.isnan(species_reactions._log_pos_subnormal_safe(neg_log_arr, xp=np)))

    # (B3-R2) sra.range_valid rejects out-of-range subnormal concentrations on both NumPy & JAX.
    le_cases = (
        (-0.0, 0.0, True),
        (0.0, -0.0, True),
        (-ulp0, 0.0, True),
        (0.0, -ulp0, False),
        (0.5 * t_min, 0.6 * t_min, True),
        (0.75 * t_min, 0.6 * t_min, False),
        (float("nan"), 0.5 * t_min, False),
    )
    le_a = np.array([c[0] for c in le_cases], dtype=np.float64)
    le_b = np.array([c[1] for c in le_cases], dtype=np.float64)
    le_exp = np.array([c[2] for c in le_cases], dtype=bool)
    assert np.array_equal(
        np.asarray(species_reactions._f64_le_subnormal_safe(le_a, le_b, xp=np)), le_exp
    )
    amt_sub_ref = np.array(p_rng.amount_reference, copy=True)
    amt_sub_ref[s00_i, :] = [1.0 * t_min, 1.5 * t_min, 1.0 * t_min, 1.5 * t_min]
    st_rng_sub = st_sup0._replace(amount_increment=np.zeros_like(st_sup0.amount_increment))
    st_rng_sub_j = type(st_rng_sub)(*(jnp.asarray(v) for v in st_rng_sub))
    for lo_v, hi_v, exp_ok in (
        ([0.6 * t_min] * 4, [2.0 * t_min] * 4, False),
        ([0.1 * t_min] * 4, [0.6 * t_min] * 4, False),
        ([0.5 * t_min, 0.75 * t_min, 0.5 * t_min, 0.75 * t_min],
         [0.5 * t_min, 0.75 * t_min, 0.5 * t_min, 0.75 * t_min], True),
    ):
        p_r_case = p_rng._replace(
            amount_reference=amt_sub_ref,
            volume=np.full(4, 2.0, dtype=np.float64),
            coupling_route_low=np.array(lo_v, dtype=np.float64),
            coupling_route_high=np.array(hi_v, dtype=np.float64),
        )
        ok_r_np = bool(sra.range_valid(st_rng_sub, p_r_case, used_rng, xp=np))
        p_r_case_j = RngLayout(*(jnp.asarray(v) for v in p_r_case))
        ok_r_j = bool(j_rv(st_rng_sub_j, p_r_case_j, jnp.asarray(used_rng)))
        assert ok_r_np is exp_ok and ok_r_j is exp_ok, (lo_v, hi_v, ok_r_np, ok_r_j)

    # (D576 #2b-ii) Exact 106-bit TwoProd cross-multiplication in sra.range_valid (reusing j_rv):
    # rejects the 3 quotient-rounding false-accept cases and handles exact boundaries, DBL_MAX,
    # 106-bit precision, vol<=0, ±inf, and NaN identically on NumPy & JAX with zero warnings.
    dbl_max = float(np.finfo(np.float64).max)
    eps52 = math.ldexp(1.0, -52)
    for amt_r, vol_r, lo_r, hi_r, exp_r in (
        (4.0 * ulp0, 3.0, 0.0, ulp0, False),
        (1.5 * t_min + ulp0, 3.0, 0.0, 0.5 * t_min, False),
        (2.0 * ulp0, 3.0, ulp0, t_min, False),
        (3.0 * ulp0, 3.0, ulp0, ulp0, True),
        (1.5 * t_min, 3.0, 0.5 * t_min, 0.5 * t_min, True),
        (dbl_max, 3.0, 0.0, dbl_max, True),
        (0.0, 0.0, 0.0, 1.0, False),
    ):
        amt_q = np.array(p_rng.amount_reference, copy=True)
        amt_q[s00_i, :] = amt_r
        p_q = p_rng._replace(
            amount_reference=amt_q,
            volume=np.full(4, vol_r, dtype=np.float64),
            coupling_route_low=np.full(4, lo_r, dtype=np.float64),
            coupling_route_high=np.full(4, hi_r, dtype=np.float64),
        )
        ok_q_np = bool(sra.range_valid(st_rng_sub, p_q, used_rng, xp=np))
        ok_q_j = bool(
            j_rv(st_rng_sub_j, RngLayout(*(jnp.asarray(v) for v in p_q)), jnp.asarray(used_rng))
        )
        assert ok_q_np is exp_r and ok_q_j is exp_r, (amt_r, vol_r, lo_r, hi_r, ok_q_np, ok_q_j)
    exact_cases = (
        (0.0, ulp0, 3.0, 4.0 * ulp0, False),
        (0.0, 0.5 * t_min, 3.0, 1.5 * t_min + ulp0, False),
        (ulp0, t_min, 3.0, 2.0 * ulp0, False),
        (1.0 + eps52, 2.0, 1.0 + eps52, 1.0 + 2.0 * eps52, False),
        (0.0, 1.0 + eps52, 1.0 + eps52, 1.0 + 2.0 * eps52, True),
        (0.0, 1.5, math.nextafter(4.0 / 3.0, 0.0), 2.0, False),
        (0.0, dbl_max / 4.0, 3.0, dbl_max, False),
        (math.inf, math.inf, 1e-308, 1e308, False),
        (-2.0, -1.0, 1.0, -1.5, True),
        (0.0, 1.0, -2.0, -1.0, True),
        (0.0, math.inf, 0.0, 1.0, True),
        (0.0, 1.0, 1.0, float("nan"), False),
    )
    ec_lo = np.array([c[0] for c in exact_cases], dtype=np.float64)
    ec_hi = np.array([c[1] for c in exact_cases], dtype=np.float64)
    ec_v = np.array([c[2] for c in exact_cases], dtype=np.float64)
    ec_a = np.array([c[3] for c in exact_cases], dtype=np.float64)
    ec_exp = np.array([c[4] for c in exact_cases], dtype=bool)
    ec_np = np.asarray(species_reactions._exact_prod_cmp_bounds(ec_lo, ec_hi, ec_v, ec_a, xp=np))
    assert np.array_equal(ec_np, ec_exp)

    # Consolidated 1-cell world for ONE compiled _extended_half_step_terms covering:
    # (B3) passive-only & mixed subnormal route_heat/heat/work,
    # (B1-R2) two passive routes forcing subnormal quadrature fallback at h=2^-6 & 2^-12,
    # (B2-R2) subnormal S00=0.5*t + normal fill 2^-955 alongside untouched subnormal S01/S02=0.5*t.
    b3_raw = rfx.species_world(
        ("A", "B", "S00", "S01", "S02"), faces=False, dt=dt_sup, end=2 * dt_sup
    )
    b3_raw["model"]["cells"][0]["volume_pL"] = 1.0
    b3_raw["model"]["cells"][0]["initial_amount_fmol"].update(
        {"A": 1.0, "B": 0.5, "S00": 4.0 * t_min, "S01": t_min, "S02": t_min}
    )
    b3_listed = [
        rfx.species(s, moieties={"unit": 1}, mu=0.0) for s in ("A", "B", "S00", "S01", "S02")
    ]
    b3_pas1 = {
        "id": "pas1",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S00": 1},
        "products": {"S01": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 10.0 * t_min,
        "saturation_mM": {"S00": t_min, "S01": t_min},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t", "mode": "active"}],
    }
    b3_pas2 = {
        "id": "pas2",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"S01": 1},
        "products": {"S02": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 10.0 * t_min,
        "saturation_mM": {"S01": t_min, "S02": t_min},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [],
    }
    b3_fill = rfx.mass_action("fill", {"cells": ["cell_0"]}, {}, {"S00": 1}, 4.0 * t_min)
    b3_doc = rfx.with_reactions(
        b3_raw,
        b3_listed,
        [b3_pas1, b3_pas2, b3_fill],
        [
            ("pas1", None, [(0.0, 1.0)]),
            ("pas2", None, [(0.0, 1.0)]),
            ("fill", None, [(0.0, 1.0)]),
        ],
        c0=1.0,
    )
    b3_doc["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_b3",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t",
                    "abundance": 1.0,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.0,
                    "total_scale_mM": 1.0,
                    "species_weights": {"A": 1.0},
                }
            ],
        }
    ]
    sp_b3 = parse_spec(b3_doc)
    st_b3, p_b3 = get_model(sp_b3.model).initial_values(sp_b3)
    st_b3_j = type(st_b3)(*(jnp.asarray(v) for v in st_b3))
    p_b3_j = type(p_b3)(*(jnp.asarray(v) for v in p_b3))
    j_terms_b3 = jax.jit(
        lambda s, mv, hv, ar, rk: species_reactions._extended_half_step_terms(
            s,
            mv,
            hv,
            p_b3_j._replace(amount_reference=ar, reaction_rate_constant=rk),
            xp=jnp,
        )
    )

    for b3_mode, mv_b3 in (("passive_only", [1.0, 0.0, 0.0]), ("mixed", [1.0, 0.0, 1.0])):
        mv_arr = np.array(mv_b3, dtype=np.float64)
        s_b3_np = species_reactions._extended_half_step_terms(
            st_b3, mv_arr, 0.5 * dt_sup, p_b3, xp=np
        )
        s_b3_j = j_terms_b3(
            st_b3_j,
            jnp.asarray(mv_arr),
            jnp.float64(0.5 * dt_sup),
            p_b3_j.amount_reference,
            p_b3_j.reaction_rate_constant,
        )
        assert bool(s_b3_np.valid) and bool(s_b3_j.valid), b3_mode
        assert 0.0 < float(s_b3_np.extent[0]) < t_min, b3_mode
        assert math.isclose(
            float(s_b3_j.route_heat[0]), float(s_b3_np.route_heat[0]), rel_tol=1e-13
        ) and float(s_b3_j.route_heat[0]) > 0.0, b3_mode
        assert math.isclose(
            float(s_b3_j.heat[0]), float(s_b3_np.heat[0]), rel_tol=1e-13
        ) and float(s_b3_j.heat[0]) > 0.0, b3_mode
        assert math.isclose(float(s_b3_j.work[0]), float(s_b3_np.work[0]), rel_tol=1e-13), b3_mode

    mv_b1r2 = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    for h_b1 in (2.0**-6, 2.0**-12):
        o_b1_np = species_reactions._extended_half_step_terms(st_b3, mv_b1r2, h_b1, p_b3, xp=np)
        o_b1_j = j_terms_b3(
            st_b3_j,
            jnp.asarray(mv_b1r2),
            jnp.float64(h_b1),
            p_b3_j.amount_reference,
            p_b3_j.reaction_rate_constant,
        )
        assert bool(o_b1_np.valid) and bool(o_b1_j.valid)
        rh_b1_np = np.asarray(o_b1_np.route_heat, dtype=np.float64)
        rh_b1_j = np.asarray(o_b1_j.route_heat, dtype=np.float64)
        assert np.all(np.isfinite(rh_b1_np)) and np.all(np.isfinite(rh_b1_j))
        assert math.isclose(float(np.sum(rh_b1_j)), -float(o_b1_j.free_energy[0]), rel_tol=1e-12)
        assert math.isclose(float(rh_b1_j[0]), float(rh_b1_np[0]), rel_tol=2e-3)

    # (B2-R2) divided_potential & _chemical_energy_subnormal_safe unit + end-to-end on j_terms_b3.
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    dp_rt = 1e-3 * float(R_SI) * 310.0
    dp_net_np = DpNet(np.array([2.0]), dp_rt, np.array([10.0]))
    dp_net_j = DpNet(jnp.array([2.0]), dp_rt, jnp.array([10.0]))
    j_dp = jax.jit(
        lambda n, dn: species_reactions.divided_potential(
            n, dn, dp_net_j, xp=jnp, subnormal_safe=True
        )
    )
    for n_v, dn_v in (
        (0.5 * t_min, 0.0),
        (0.5 * t_min, math.ldexp(1.0, -960)),
        (0.5 * t_min, 1.0),
        (0.5 * t_min, -0.25 * t_min),
    ):
        n_a, dn_a = np.array([[n_v]]), np.array([[dn_v]])
        dp_np = float(
            species_reactions.divided_potential(n_a, dn_a, dp_net_np, xp=np, subnormal_safe=True)[
                0, 0
            ]
        )
        dp_j = float(j_dp(jnp.array(n_a), jnp.array(dn_a))[0, 0])
        assert math.isfinite(dp_np) and math.isclose(dp_np, dp_j, rel_tol=1e-14)
        ce_np = tuple(
            float(x[0, 0])
            for x in species_reactions._chemical_energy_subnormal_safe(
                n_a, dn_a, dp_net_np.volume, 310.0, dp_net_np.standard_pJ, xp=np
            )
        )
        ce_j = tuple(float(x[0, 0]) for x in j_ce_unit(jnp.array(n_a), jnp.array(dn_a)))
        for c_np, c_j in zip(ce_np, ce_j, strict=True):
            assert math.isfinite(c_np) and math.isclose(c_np, c_j, rel_tol=1e-14)
        if dn_v != 0.0:
            assert math.isclose(ce_np[0] + ce_np[2], dp_np * dn_v, rel_tol=1e-12, abs_tol=1e-320)

    b2_names = list(sp_b3.model.species_ids)
    b2_ref = np.array(p_b3.amount_reference, copy=True)
    b2_inc = np.array(st_b3.amount_increment, copy=True)
    for sp_sub in ("S00", "S01", "S02"):
        row_s = b2_names.index(sp_sub)
        b2_ref[row_s, 0] = t_min
        b2_inc[row_s, 0] = -0.5 * t_min
    p_b2 = p_b3._replace(
        amount_reference=b2_ref,
        reaction_rate_constant=np.array(
            [10.0 * t_min, 10.0 * t_min, math.ldexp(1.0, -955)], dtype=np.float64
        ),
    )
    st_b2 = st_b3._replace(amount_increment=b2_inc)
    mv_b2 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    o_b2_np = species_reactions._extended_half_step_terms(st_b2, mv_b2, 0.5, p_b2, xp=np)
    o_b2_j = j_terms_b3(
        type(st_b2)(*(jnp.asarray(v) for v in st_b2)),
        jnp.asarray(mv_b2),
        jnp.float64(0.5),
        jnp.asarray(p_b2.amount_reference),
        jnp.asarray(p_b2.reaction_rate_constant),
    )
    assert bool(o_b2_np.valid) and bool(o_b2_j.valid)
    assert math.isfinite(float(o_b2_j.free_energy[0]))
    assert math.isclose(
        float(o_b2_j.free_energy[0]), float(o_b2_np.free_energy[0]), rel_tol=1e-12
    )

    # (D576 #2b-i) _extended_one_way_moves (into & out) and conversion_stages (forward & reverse)
    # preserve booked positive subnormal increments under compiled CPU JAX on has_teams=True worlds.
    h_lb = 1.0 / 16.0
    lb_rows = np.array([s00_i, b_idx], dtype=np.int32)
    lb_arr = np.eye(2, dtype=np.float64)
    lb_sup_np = (lb_rows, lb_arr)
    lb_sup_j = (jnp.asarray(lb_rows), jnp.asarray(lb_arr))
    _, gross_sup_np, amts_sup_np = species_reactions._extended_half_step_terms(
        st_sup0, ctrl_fill.reaction_multiplier, h_lb, p_sup, xp=np, stages=True
    )
    moves_sup_np = species_reactions._extended_one_way_moves(
        gross_sup_np, ctrl_fill.reaction_multiplier, h_lb, p_sup, lb_sup_np, xp=np
    )
    stg_sup_np = species_reactions.conversion_stages(
        gross_sup_np, amts_sup_np, h_lb, p_sup, lb_sup_np, xp=np
    )
    j_moves_stg = jax.jit(
        lambda gr, am, mv, pp, lb: (
            species_reactions._extended_one_way_moves(gr, mv, jnp.float64(h_lb), pp, lb, xp=jnp),
            species_reactions.conversion_stages(gr, am, jnp.float64(h_lb), pp, lb, xp=jnp),
        )
    )
    gross_sup_j = tuple((jnp.asarray(f), jnp.asarray(r)) for f, r in gross_sup_np)
    amts_sup_j = tuple(jnp.asarray(a) for a in amts_sup_np)
    mv_sup_j = jnp.asarray(ctrl_fill.reaction_multiplier)
    moves_sup_j, stg_sup_j = j_moves_stg(gross_sup_j, amts_sup_j, mv_sup_j, p_sup_j, lb_sup_j)
    into_sup_j = np.asarray(moves_sup_j[1])[0, 0, 0:3]
    fwd_sup_j = np.asarray(stg_sup_j.forward)[:, 0:3]
    assert np.all(into_sup_j > 0.0) and np.all(into_sup_j < t_min)
    assert np.allclose(into_sup_j, moves_sup_np[1][0, 0, 0:3], rtol=1e-14, atol=0.0)
    assert np.all(fwd_sup_j > 0.0) and np.all(fwd_sup_j < t_min)
    assert np.allclose(fwd_sup_j, stg_sup_np.forward[:, 0:3], rtol=1e-14, atol=0.0)
    # Reuse the same compiled j_moves_stg with a subnormal reverse rate on passive route `read`
    # (index 4: A <-> B at cell_0) to verify out/into and conversion_stages.reverse stay subnormal.
    rev_rate = np.zeros_like(gross_sup_np[0][1])
    rev_rate[4] = 8.0 * t_min
    gross_rev_np = tuple((f, rev_rate) for f, _ in gross_sup_np)
    mv_rev_np = species_reactions._extended_one_way_moves(
        gross_rev_np, ctrl_read.reaction_multiplier, h_lb, p_sup, lb_sup_np, xp=np
    )
    stg_rev_np = species_reactions.conversion_stages(
        gross_rev_np, amts_sup_np, h_lb, p_sup, lb_sup_np, xp=np
    )
    mv_rev_j, stg_rev_j = j_moves_stg(
        tuple((jnp.asarray(f), jnp.asarray(r)) for f, r in gross_rev_np),
        amts_sup_j,
        jnp.asarray(ctrl_read.reaction_multiplier),
        p_sup_j,
        lb_sup_j,
    )
    assert 0.0 < float(np.asarray(mv_rev_j[0])[1, 0]) < t_min
    assert 0.0 < float(np.asarray(stg_rev_j.reverse)[0, 4]) < t_min
    assert np.allclose(np.asarray(mv_rev_j[0]), mv_rev_np[0], rtol=1e-14, atol=0.0)
    assert np.allclose(np.asarray(stg_rev_j.reverse), stg_rev_np.reverse, rtol=1e-14, atol=0.0)

    # (D576 #2a) Exact JAX AD (jacfwd & jacrev) across all bit-cast subnormal helpers, exact
    # _exact_prod_cmp_bounds on JAX, equilibrium AD at dn==0, and a full 5 ms A -> B collective-team
    # half-step (cell + outside consumed & energy magnitude vs NumPy centered FD).
    def _unit_ad_vec(x):
        (xs,) = species_reactions._scale_f64_256_vals((x[0],), xp=jnp)
        rt_v = species_reactions._unscale_f64_pow2(xs * 3.5, jnp.uint64(256), xp=jnp)
        log_v = jnp.where(
            jnp.array([True, False]),
            species_reactions._log_pos_subnormal_safe(jnp.array([x[1], 0.0]), xp=jnp),
            0.0,
        )[0]
        div_v = jnp.where(
            jnp.array([True, False]),
            species_reactions._div_subnormal_safe(
                jnp.array([x[2], 1.0]), jnp.array([x[3], 0.0]), xp=jnp
            ),
            0.0,
        )[0]
        return jnp.array(
            [
                species_reactions._abs_subnormal_safe(x[0], xp=jnp),
                species_reactions._pos_part_subnormal_safe(x[0], xp=jnp),
                species_reactions._neg_part_subnormal_safe(x[0], xp=jnp),
                rt_v,
                log_v,
                species_reactions._mul_subnormal_safe(x[2], x[3], xp=jnp),
                div_v,
            ]
        )

    # Equilibrium AD (dn == 0) at 0.5*t & deep subnormal 2^-1070 (B1), nonzero-dn huge-ratio and
    # subnormal AD (B1-R2), c_mag_n overflow boundary (B1-R3), masked invalid lanes (B2, B2-R2,
    # NB1-R2, B1-R3, NB1-R3), and warning-free NumPy subnormal n+dn <= 0 (B3-R2) in one JIT.
    eq_n = jnp.array(
        [
            [
                0.5 * t_min,
                math.ldexp(1.0, -1070),
                1.0,
                math.ldexp(1.0, -600),
                t_min,
                math.ldexp(1.0, -1070),
                math.ldexp(1.0, -423),
                0.5 * t_min,
                t_min,
                0.0,
                1.0,
                0.5 * t_min,
                1.0,
                0.5 * t_min,
                1.0,
                t_min,
                1.0,
            ]
        ],
        dtype=jnp.float64,
    )
    eq_dn = jnp.array(
        [
            [
                0.0,
                0.0,
                0.0,
                math.ldexp(1.0, -100),
                0.5 * t_min,
                math.ldexp(1.0, -960),
                math.ldexp(1.0, -1074),
                1.0,
                1.0,
                0.0,
                -1.0,
                math.inf,
                -math.inf,
                math.nan,
                0.1,
                1.0,
                1e308,
            ]
        ],
        dtype=jnp.float64,
    )
    eq_vol = jnp.array([2.0] * 14 + [0.0, 2.0, 2.0], dtype=jnp.float64)
    eq_mask = jnp.array([[True] * 9 + [False] * 8])

    def _eq_ad_all(n_a, dn_a, vol_a):
        c_e, m_e, s_e = species_reactions._chemical_energy_subnormal_safe(
            n_a, dn_a, vol_a, 310.0, dp_net_j.standard_pJ, xp=jnp
        )
        dp_e = species_reactions.divided_potential(
            n_a, dn_a, DpNet(vol_a, dp_rt, dp_net_j.standard_pJ), xp=jnp, subnormal_safe=True
        )
        cs_m = jnp.where(eq_mask, c_e + s_e, 0.0)[0]
        mg_m = jnp.where(eq_mask, m_e, 0.0)[0]
        dp_m = jnp.where(eq_mask, dp_e, 0.0)[0]
        return jnp.array(
            [
                cs_m[0],
                cs_m[1],
                mg_m[1],
                dp_m[0],
                dp_m[1],
                cs_m[2],
                dp_m[2],
                cs_m[3],
                dp_m[3],
                dp_m[4],
                dp_m[5],
                cs_m[5],
                cs_m[6],
                mg_m[7],
                mg_m[8],
            ]
        )

    # D582 #4b: 2nd-order AD across all 12 @jax.custom_jvp subnormal helpers (including low-exp
    # 2^-980, subnormal 0.5*t_min/0.75*t_min, subnormal _mul Hessian, and masked 2nd-order Hessian).
    c_lo2 = math.ldexp(1.0, -980)

    def _helpers_2nd(t_v):
        x_v = 2.0 * t_v
        y_v = -3.0 * t_v
        a_lo = t_v * c_lo2
        b_lo = (1.0 + t_v) * c_lo2
        (sc_x,) = species_reactions._scale_f64_256_vals((x_v,), xp=jnp)
        unsc_b = species_reactions._unscale_f64_pow2(
            sc_x, jnp.uint64(256), xp=jnp, _barrier_in=True
        )
        unsc_nb = species_reactions._unscale_f64_pow2(
            sc_x, jnp.uint64(256), xp=jnp, _barrier_in=False
        )
        div_lo = species_reactions._div_subnormal_safe(a_lo, b_lo, xp=jnp)
        log_lo = species_reactions._log_pos_subnormal_safe(b_lo, xp=jnp)
        dp_lo = species_reactions.divided_potential(
            jnp.array([[b_lo]]),
            jnp.array([[a_lo]]),
            DpNet(jnp.array([2.0]), dp_rt, dp_net_j.standard_pJ),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]
        ce_lo = species_reactions._chemical_energy_subnormal_safe(
            jnp.array([[t_v]]),
            jnp.array([[0.25 * t_v]]),
            jnp.array([2.0]),
            310.0,
            dp_net_j.standard_pJ,
            xp=jnp,
        )
        a_sub = species_reactions._add_subnormal_zero_safe(
            0.5 * t_min, (t_v - 1.0) * t_min, xp=jnp
        )
        b_sub = species_reactions._add_subnormal_zero_safe(
            0.75 * t_min, (t_v - 1.0) * t_min, xp=jnp
        )
        div_sub = species_reactions._div_subnormal_safe(a_sub, b_sub, xp=jnp)
        log_sub = species_reactions._log_pos_subnormal_safe(b_sub, xp=jnp)
        ce_sub = species_reactions._chemical_energy_subnormal_safe(
            jnp.array([[b_sub]]),
            jnp.array([[a_sub]]),
            jnp.array([2.0]),
            310.0,
            dp_net_j.standard_pJ,
            xp=jnp,
        )
        return jnp.array(
            [
                species_reactions._add_subnormal_zero_safe(x_v, 1.0, xp=jnp) ** 2,
                sc_x**2 * math.ldexp(1.0, -512),
                unsc_b**2,
                unsc_nb**2,
                species_reactions._abs_subnormal_safe(y_v, xp=jnp) ** 2,
                species_reactions._pos_part_subnormal_safe(x_v, xp=jnp) ** 2,
                species_reactions._neg_part_subnormal_safe(y_v, xp=jnp) ** 2,
                species_reactions._mul_subnormal_safe(x_v, y_v, xp=jnp) ** 2,
                div_lo,
                div_lo**2,
                log_lo,
                dp_lo,
                ce_lo[0][0, 0] ** 2,
                ce_lo[1][0, 0] ** 2,
                div_sub,
                div_sub**2,
                log_sub,
                ce_sub[0][0, 0] * math.ldexp(1.0, 1000),
                ce_sub[1][0, 0] * math.ldexp(1.0, 1000),
            ]
        )

    def _helpers_2nd_ref(t_v):
        b_r, a_r = 1.0 + t_v, t_v
        dp_r = (
            dp_rt
            * (
                jnp.log(b_r)
                + ((b_r + a_r) / a_r) * jnp.log((b_r + a_r) / b_r)
                - jnp.log(2.0)
                - 1.0
            )
            + 10.0
        )
        n_r, dn_r = t_v, 0.25 * t_v
        t1_r = dn_r * (jnp.log(n_r / 2.0) - 1.0)
        t2_r = (n_r + dn_r) * jnp.log1p(dn_r / n_r)
        a_s = (0.5 + (t_v - 1.0)) * math.ldexp(1.0, -22)
        b_s = (0.75 + (t_v - 1.0)) * math.ldexp(1.0, -22)
        ln_cs = jnp.log(0.75 + (t_v - 1.0)) - 1023.0 * math.log(2.0)
        t1_s = a_s * (ln_cs - 1.0)
        t2_s = (b_s + a_s) * jnp.log1p(a_s / b_s)
        return jnp.array(
            [
                dp_r,
                (dp_rt * (t1_r + t2_r)) ** 2,
                (dp_rt * (jnp.abs(t1_r) + jnp.abs(t2_r))) ** 2,
                dp_rt * (t1_s + t2_s),
                dp_rt * (jnp.abs(t1_s) + jnp.abs(t2_s)),
            ]
        )

    def _dp_sub_2nd(t_v):
        a_sub = species_reactions._add_subnormal_zero_safe(
            0.5 * t_min, (t_v - 1.0) * t_min, xp=jnp
        )
        b_sub = species_reactions._add_subnormal_zero_safe(
            0.75 * t_min, (t_v - 1.0) * t_min, xp=jnp
        )
        return species_reactions.divided_potential(
            jnp.array([[b_sub]]),
            jnp.array([[a_sub]]),
            DpNet(jnp.array([2.0]), dp_rt, dp_net_j.standard_pJ),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    mask_ce2 = jnp.array([[True, False]])

    def _masked_ce_dp_sq(x_m):
        n_m, dn_m = x_m[:, 0:1].T, x_m[:, 1:2].T
        v_m = jnp.array([2.0, 0.0])
        c_m, m_m, s_m = species_reactions._chemical_energy_subnormal_safe(
            n_m, dn_m, v_m, 310.0, dp_net_j.standard_pJ, xp=jnp
        )
        dp_m = species_reactions.divided_potential(
            n_m, dn_m, DpNet(v_m, dp_rt, dp_net_j.standard_pJ), xp=jnp, subnormal_safe=True
        )
        return jnp.sum(
            jnp.where(mask_ce2, c_m, 0.0) ** 2
            + jnp.where(mask_ce2, m_m, 0.0) ** 2
            + jnp.where(mask_ce2, s_m, 0.0) ** 2
            + jnp.where(mask_ce2, dp_m, 0.0) ** 2
        )

    # Audit R1 Blocker 1 (|denom| >= 2^1022 FTZ) & NB2 (huge tangents on low-exp _div) regressions
    # batched inside the existing unit-AD JIT (zero extra compile blocks).
    def _dp_5e307(n_v, dn_v, vol_v, rt_v):
        return species_reactions.divided_potential(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            DpNet(jnp.array([vol_v]), rt_v, dp_net_j.standard_pJ),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    def _ce_5e307(n_v, dn_v, vol_v, temp_v):
        return species_reactions._chemical_energy_subnormal_safe(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            jnp.array([vol_v]),
            temp_v,
            dp_net_j.standard_pJ,
            xp=jnp,
        )[0][0, 0]

    u_pt = jnp.array([-0.5 * t_min, 0.5 * t_min, 0.25 * t_min, 0.5 * t_min], dtype=jnp.float64)
    unsc1_j, neg_log_j, le_j, div0_j, ec_j, jf_u, jr_u, eq_f, eq_r, div_huge_j = jax.jit(
        lambda lo, hi, v, a, u, na, dna, va, nl, la, lb: (
            species_reactions._unscale_f64_pow2(jnp.float64(0.5 * t_min), jnp.uint64(1), xp=jnp),
            species_reactions._log_pos_subnormal_safe(nl, xp=jnp),
            species_reactions._f64_le_subnormal_safe(la, lb, xp=jnp),
            species_reactions._div_subnormal_safe(
                jnp.float64(0.0), jnp.float64(0.5 * t_min), xp=jnp
            ),
            species_reactions._exact_prod_cmp_bounds(lo, hi, v, a, xp=jnp),
            jax.jacfwd(_unit_ad_vec)(u),
            jax.jacrev(_unit_ad_vec)(u),
            jax.jacfwd(_eq_ad_all, argnums=(0, 1, 2))(na, dna, va),
            jax.jacrev(_eq_ad_all, argnums=(0, 1, 2))(na, dna, va),
            jax.jvp(
                lambda x, y: species_reactions._div_subnormal_safe(x, y, xp=jnp),
                (
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                ),
                (jnp.array([1e250, 1e250]), jnp.array([1e250, 1e250])),
            )[1],
        )
    )(
        jnp.asarray(ec_lo),
        jnp.asarray(ec_hi),
        jnp.asarray(ec_v),
        jnp.asarray(ec_a),
        u_pt,
        eq_n,
        eq_dn,
        eq_vol,
        jnp.asarray(neg_log_arr),
        jnp.asarray(le_a),
        jnp.asarray(le_b),
    )
    h2_ff, h2_ref, dp_sub_ff = jax.jit(
        lambda t1: (
            jax.jacfwd(jax.jacfwd(_helpers_2nd))(t1),
            jax.jacfwd(jax.jacfwd(_helpers_2nd_ref))(t1),
            jax.jacfwd(jax.jacfwd(_dp_sub_2nd))(t1),
        )
    )(jnp.float64(1.0))
    h2_rr, hmul_sub, h_ce_mask = jax.jit(
        lambda t1, xm: (
            jax.jacrev(jax.jacrev(_helpers_2nd))(t1),
            jax.hessian(lambda p: species_reactions._mul_subnormal_safe(p[0], p[1], xp=jnp))(
                jnp.array([0.5 * t_min, 0.25 * t_min])
            ),
            jax.hessian(_masked_ce_dp_sq)(xm),
        )
    )(jnp.float64(1.0), jnp.array([[1.5, 0.3], [0.0, math.nan]]))
    dp5_f, dp5_r, dp5_ff2, dp5_rr2 = jax.jit(
        lambda: (
            jax.jacfwd(_dp_5e307, argnums=(0, 1, 2, 3))(
                jnp.float64(1.0), jnp.float64(5e307), jnp.float64(1.0), jnp.float64(dp_rt)
            ),
            jax.jacrev(_dp_5e307, argnums=(0, 1, 2, 3))(
                jnp.float64(1.0), jnp.float64(5e307), jnp.float64(1.0), jnp.float64(dp_rt)
            ),
            jax.jacfwd(jax.jacfwd(lambda t: _dp_5e307(1.0, t * 5e307, 1.0, dp_rt)))(
                jnp.float64(1.0)
            ),
            jax.jacrev(jax.jacrev(lambda t: _dp_5e307(1.0, t * 5e307, 1.0, dp_rt)))(
                jnp.float64(1.0)
            ),
        )
    )()
    cev5_f, cev5_r, cet5_f, cet5_r, cet5_ff2 = jax.jit(
        lambda: (
            jax.jacfwd(_ce_5e307, argnums=2)(
                jnp.float64(5e307), jnp.float64(5e307), jnp.float64(5e307), jnp.float64(310.0)
            ),
            jax.jacrev(_ce_5e307, argnums=2)(
                jnp.float64(5e307), jnp.float64(5e307), jnp.float64(5e307), jnp.float64(310.0)
            ),
            jax.jacfwd(_ce_5e307, argnums=3)(
                jnp.float64(1.0), jnp.float64(1e-300), jnp.float64(2.0), jnp.float64(5e307)
            ),
            jax.jacrev(_ce_5e307, argnums=3)(
                jnp.float64(1.0), jnp.float64(1e-300), jnp.float64(2.0), jnp.float64(5e307)
            ),
            jax.jacfwd(jax.jacfwd(lambda t: _ce_5e307(1.0, 1e-300, 2.0, t)))(jnp.float64(5e307)),
        )
    )()
    assert float(unsc1_j) == 0.25 * t_min
    assert np.all(np.isnan(np.asarray(neg_log_j)))
    assert np.array_equal(np.asarray(le_j), le_exp)
    assert float(div0_j) == 0.0
    assert np.array_equal(np.asarray(ec_j), ec_exp)
    exp_dp5_drt = math.log1p(5e307) - 1.0
    assert math.isclose(float(dp5_f[3]), exp_dp5_drt, rel_tol=1e-13)
    assert math.isclose(float(dp5_r[3]), exp_dp5_drt, rel_tol=1e-13)
    assert math.isclose(float(dp5_f[1]), dp_rt / 5e307, rel_tol=1e-13)
    assert math.isclose(float(dp5_r[1]), dp_rt / 5e307, rel_tol=1e-13)
    assert math.isclose(float(dp5_ff2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(dp5_rr2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(cev5_f), -dp_rt, rel_tol=1e-13)
    assert math.isclose(float(cev5_r), -dp_rt, rel_tol=1e-13)
    exp_cet5 = 1e-3 * float(R_SI) * 1e-300 * (
        math.log(0.5) - 1.0 + (1.0 + 1e-300) * math.log1p(1e-300) / 1e-300
    )
    assert math.isclose(float(cet5_f), exp_cet5, rel_tol=1e-12)
    assert math.isclose(float(cet5_r), exp_cet5, rel_tol=1e-12)
    assert float(cet5_ff2) == 0.0
    assert np.all(np.asarray(div_huge_j) == 0.0)
    h2_ff, h2_rr, h2_ref = np.asarray(h2_ff), np.asarray(h2_rr), np.asarray(h2_ref)
    assert np.all(np.isfinite(h2_ff)) and np.all(np.isfinite(h2_rr))
    assert np.allclose(h2_ff, h2_rr, rtol=1e-12, atol=1e-12)
    h2_exp = np.array(
        [
            8.0,
            8.0,
            8.0,
            8.0,
            18.0,
            8.0,
            18.0,
            432.0,
            -0.25,
            -0.125,
            -0.25,
            h2_ref[0],
            h2_ref[1],
            h2_ref[2],
            -32.0 / 27.0,
            -32.0 / 27.0,
            -16.0 / 9.0,
            h2_ref[3],
            h2_ref[4],
        ]
    )
    assert np.allclose(h2_ff, h2_exp, rtol=1e-12, atol=1e-12)
    assert math.isfinite(float(dp_sub_ff)) and float(dp_sub_ff) < -5.0
    assert np.allclose(np.asarray(hmul_sub), [[0.0, 1.0], [1.0, 0.0]], atol=1e-14, rtol=0.0)
    h_ce_mask = np.asarray(h_ce_mask)
    assert np.all(np.isfinite(h_ce_mask))
    assert np.all(h_ce_mask[1] == 0.0) and np.all(h_ce_mask[:, :, 1, :] == 0.0)
    jf_u, jr_u = np.asarray(jf_u), np.asarray(jr_u)
    assert np.all(np.isfinite(jf_u)) and np.all(np.isfinite(jr_u))
    assert np.allclose(jf_u, jr_u, rtol=1e-13, atol=0.0)
    assert jf_u[0, 0] == -1.0 and jf_u[1, 0] == 0.0 and jf_u[2, 0] == -1.0 and jf_u[3, 0] == 3.5
    assert math.isclose(jf_u[4, 1], 1.0 / (0.5 * t_min), rel_tol=1e-14)
    assert math.isclose(jf_u[6, 2], 1.0 / (0.5 * t_min), rel_tol=1e-14)
    assert math.isclose(jf_u[6, 3], -0.5 / (0.5 * t_min), rel_tol=1e-14)
    eq_fn, eq_fdn, eq_fv = np.asarray(eq_f[0]), np.asarray(eq_f[1]), np.asarray(eq_f[2])
    eq_rn, eq_rdn, eq_rv = np.asarray(eq_r[0]), np.asarray(eq_r[1]), np.asarray(eq_r[2])
    # B1: equilibrium at 0.5*t and deep subnormal 2^-1070 (jacfwd == jacrev, finite c+s & mag,
    # exact 0.0 wrt n, and +inf == +inf with zero NaN for divided_potential).
    exp_eq0 = dp_rt * (math.log(0.5 * t_min) - math.log(2.0)) + 10.0
    exp_eq_1070_cs = dp_rt * (math.log(math.ldexp(1.0, -1070)) - math.log(2.0)) + 10.0
    exp_eq_1070_mg = dp_rt * (math.log(math.ldexp(1.0, -1070)) - math.log(2.0))
    assert math.isclose(float(eq_fdn[0, 0, 0]), exp_eq0, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[0, 0, 0]), exp_eq0, rel_tol=1e-13)
    assert math.isclose(float(eq_fdn[1, 0, 1]), exp_eq_1070_cs, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[1, 0, 1]), exp_eq_1070_cs, rel_tol=1e-13)
    assert math.isclose(float(eq_fdn[2, 0, 1]), exp_eq_1070_mg, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[2, 0, 1]), exp_eq_1070_mg, rel_tol=1e-13)
    assert float(eq_fn[1, 0, 1]) == 0.0 and float(eq_rn[1, 0, 1]) == 0.0
    assert float(eq_fn[2, 0, 1]) == 0.0 and float(eq_rn[2, 0, 1]) == 0.0
    assert math.isclose(float(eq_fdn[3, 0, 0]), dp_rt / t_min, rel_tol=1e-13)
    assert math.isclose(float(eq_rdn[3, 0, 0]), dp_rt / t_min, rel_tol=1e-13)
    assert math.isinf(float(eq_fdn[4, 0, 1])) and float(eq_fdn[4, 0, 1]) > 0.0
    assert math.isinf(float(eq_rdn[4, 0, 1])) and float(eq_rdn[4, 0, 1]) > 0.0
    # B1-R2: nonzero dn AD across huge normal ratio (col 3: 2^-600, 2^-100), t_min + 0.5*t_min
    # (col 4), deep subnormal (col 5: 2^-1070, 2^-960), and low_dn_only edge (col 6).
    exp_huge_cn = dp_rt * math.log1p(math.ldexp(1.0, 500))
    assert math.isclose(float(eq_fn[7, 0, 3]), exp_huge_cn, rel_tol=1e-12)
    assert math.isclose(float(eq_rn[7, 0, 3]), float(eq_fn[7, 0, 3]), rel_tol=1e-12)
    for out_i, col_i, n_c, dn_c in (
        (8, 3, math.ldexp(1.0, -600), math.ldexp(1.0, -100)),
        (9, 4, t_min, 0.5 * t_min),
        (10, 5, math.ldexp(1.0, -1070), math.ldexp(1.0, -960)),
    ):
        x_c = dn_c / n_c
        lx_c = math.log1p(x_c)
        exp_dn_c = dp_rt * lx_c / dn_c
        exp_ddn_c = dp_rt * (1.0 - lx_c / x_c) / dn_c
        assert math.isclose(float(eq_fn[out_i, 0, col_i]), exp_dn_c, rel_tol=1e-12)
        assert math.isclose(float(eq_rn[out_i, 0, col_i]), exp_dn_c, rel_tol=1e-12)
        assert math.isclose(float(eq_fdn[out_i, 0, col_i]), exp_ddn_c, rel_tol=1e-12)
        assert math.isclose(float(eq_rdn[out_i, 0, col_i]), exp_ddn_c, rel_tol=1e-12)
    exp_deep_cn = dp_rt * math.log1p(math.ldexp(1.0, 110))
    assert math.isclose(float(eq_fn[11, 0, 5]), exp_deep_cn, rel_tol=1e-12)
    assert math.isclose(float(eq_rn[11, 0, 5]), float(eq_fn[11, 0, 5]), rel_tol=1e-12)
    assert math.isclose(float(eq_fn[12, 0, 6]), dp_rt * math.ldexp(1.0, -651), rel_tol=1e-12)
    assert math.isclose(float(eq_rn[12, 0, 6]), float(eq_fn[12, 0, 6]), rel_tol=1e-12)
    # B1-R3: DBL_MAX / (2*RT) < dn/n <= DBL_MAX ((0.5*t_min, 1.0) col 7 & (t_min, 1.0) col 8):
    # finite d(mag)/d(dn) and d(mag)/d(vol) with jacfwd == jacrev and exact -inf d(mag)/dn.
    for out_i, col_i, n_c in ((13, 7, 0.5 * t_min), (14, 8, t_min)):
        exp_mg_dn = dp_rt * (math.log(2.0) + 2.0 - 2.0 * math.log(n_c))
        assert math.isinf(float(eq_fn[out_i, 0, col_i])) and float(eq_fn[out_i, 0, col_i]) < 0.0
        assert math.isinf(float(eq_rn[out_i, 0, col_i])) and float(eq_rn[out_i, 0, col_i]) < 0.0
        assert math.isclose(float(eq_fdn[out_i, 0, col_i]), exp_mg_dn, rel_tol=1e-12)
        assert math.isclose(float(eq_rdn[out_i, 0, col_i]), exp_mg_dn, rel_tol=1e-12)
        assert math.isclose(float(eq_fv[out_i, col_i]), dp_rt / 2.0, rel_tol=1e-12)
        assert math.isclose(float(eq_rv[out_i, col_i]), dp_rt / 2.0, rel_tol=1e-12)
    # B2 & B2-R2 & NB1-R2 & B1-R3 & NB1-R3: masked lanes (cols 9..16) yield exact 0.0 cotangents.
    assert np.all(eq_fn[:, 0, 9:] == 0.0) and np.all(eq_fdn[:, 0, 9:] == 0.0)
    assert np.all(eq_rn[:, 0, 9:] == 0.0) and np.all(eq_rdn[:, 0, 9:] == 0.0)
    assert np.all(eq_fv[:, 9:] == 0.0) and np.all(eq_rv[:, 9:] == 0.0)
    assert math.isclose(
        float(eq_rdn[5, 0, 2]), dp_rt * (math.log(1.0) - math.log(2.0)) + 10.0, rel_tol=1e-13
    )
    assert math.isclose(float(eq_rdn[6, 0, 2]), dp_rt / 2.0, rel_tol=1e-13)
    # B3-R2: NumPy subnormal n + dn <= 0 returns (nan, nan, nan) with zero RuntimeWarning.
    c_b3, m_b3, s_b3 = species_reactions._chemical_energy_subnormal_safe(
        np.array([[0.5 * t_min, math.ldexp(1.0, -1070), 0.5 * t_min]], dtype=np.float64),
        np.array([[-0.5 * t_min, -math.ldexp(1.0, -1070), -t_min]], dtype=np.float64),
        np.array([2.0, 2.0, 2.0], dtype=np.float64),
        310.0,
        np.array([10.0], dtype=np.float64),
        xp=np,
    )
    assert np.all(np.isnan(c_b3)) and np.all(np.isnan(m_b3)) and np.all(np.isnan(s_b3))

    # Full 5 ms A -> B collective-team AD (cell + outside) vs centered FD.
    raw_ad = rfx.species_world(
        ("A", "B"),
        nodes=(("ecs_0", 1.0),),
        faces=False,
        dt=0.005,
        end=0.01,
        profile={"A": {"cell_0": 2.0, "ecs_0": 1.8}, "B": {"cell_0": 0.5, "ecs_0": 0.4}},
    )
    raw_ad["model"]["cells"][0]["volume_pL"] = 1.0
    raw_ad["model"]["cells"][0]["initial_amount_fmol"].update({"A": 2.0, "B": 0.5})
    ext_ad = raw_ad["model"]["extracellular"]
    out_ad = next(nd for nd in ext_ad if not nd.get("reservoir", False))
    out_ad_idx = ext_ad.index(out_ad)
    out_ad["volume_pL"] = 1.0
    out_ad["initial_amount_fmol"].update({"A": 1.8, "B": 0.4})
    listed_ad = [
        rfx.species("A", moieties={"m": 1}, mu=1.2),
        rfx.species("B", moieties={"m": 1}, mu=-0.8),
    ]
    rxn_ad_cell = {
        "id": "r_ad_c",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"A": 1},
        "products": {"B": 1},
        "law": species_reactions.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.5,
        "saturation_mM": {"A": 1.0, "B": 1.0},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t0", "mode": "active"}],
    }
    rxn_ad_out = {
        **rxn_ad_cell,
        "id": "r_ad_o",
        "sites": {"outside": [out_ad["id"]]},
        "max_rate_mM_per_s": 0.4,
    }
    doc_ad = rfx.with_reactions(
        raw_ad,
        listed_ad,
        [rxn_ad_cell, rxn_ad_out],
        [("r_ad_c", None, [(0.0, 1.0)]), ("r_ad_o", None, [(0.0, 1.0)])],
        c0=1.0,
    )
    doc_ad["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_ad",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t0",
                    "abundance": 1.0,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.0,
                    "total_scale_mM": 1.0,
                    "species_weights": {"A": 1.0},
                }
            ],
        }
    ]
    sp_ad = parse_spec(doc_ad)
    m_ad = get_model(sp_ad.model)
    op_ad = m_ad.operators[0]
    st_ad, p_ad = m_ad.initial_values(sp_ad)
    st_ad_j = type(st_ad)(*(jnp.asarray(v) for v in st_ad))
    p_ad_j = type(p_ad)(*(jnp.asarray(v) for v in p_ad))
    ad_ids = list(sp_ad.model.species_ids)
    ad_a, ad_b = ad_ids.index("A"), ad_ids.index("B")

    def _ad_step_vec(mult_s):
        ctrl_ad = SimpleNamespace(reaction_multiplier=jnp.array([mult_s, mult_s]))
        ns, _ = op_ad.half_step(st_ad_j, jnp.float64(0.005), ctrl_ad, p_ad_j, xp=jnp)
        return jnp.array(
            [
                ns.reaction_extent_fmol[0],
                -ns.amount_increment[ad_a, 0],
                ns.reaction_produced_fmol[ad_b, 0],
                ns.reaction_consumed_fmol[ad_a, 0],
                ns.reaction_outside_consumed_fmol[ad_a, out_ad_idx],
                ns.reaction_energy_magnitude_pJ[0],
                ns.reaction_outside_energy_magnitude_pJ[out_ad_idx],
            ]
        )

    def _ad_step_np(mult_s):
        ctrl_ad = SimpleNamespace(reaction_multiplier=np.array([mult_s, mult_s], dtype=np.float64))
        ns, _ = op_ad.half_step(st_ad, 0.005, ctrl_ad, p_ad, xp=np)
        return np.array(
            [
                ns.reaction_extent_fmol[0],
                -ns.amount_increment[ad_a, 0],
                ns.reaction_produced_fmol[ad_b, 0],
                ns.reaction_consumed_fmol[ad_a, 0],
                ns.reaction_outside_consumed_fmol[ad_a, out_ad_idx],
                ns.reaction_energy_magnitude_pJ[0],
                ns.reaction_outside_energy_magnitude_pJ[out_ad_idx],
            ],
            dtype=np.float64,
        )

    eps_fd = 1e-6
    ad_fd = (_ad_step_np(1.0 + eps_fd) - _ad_step_np(1.0 - eps_fd)) / (2.0 * eps_fd)
    eps_fd2 = 1e-4
    ad_sq_fd2 = (
        _ad_step_np(1.0 + eps_fd2) ** 2
        - 2.0 * _ad_step_np(1.0) ** 2
        + _ad_step_np(1.0 - eps_fd2) ** 2
    ) / (eps_fd2**2)

    def _ad_val_and_sq(mult_s):
        v = _ad_step_vec(mult_s)
        return v, v**2

    # Compute 1st- and 2nd-order AD for all 7 observables in only 2 JITs: nested jvp(jvp) for
    # (val, jf1, sq_ff2) and forward-over-reverse jvp(jacrev(y**2)) for (sq_jr1, sq_fr2).
    ad_val_j, ad_jf_j, ad_sq_ff2_j = jax.jit(
        lambda m: (
            lambda p1, t1: (p1[0][0], p1[1][0], t1[1][1])
        )(
            *jax.jvp(
                lambda x: jax.jvp(_ad_val_and_sq, (x,), (jnp.float64(1.0),)),
                (m,),
                (jnp.float64(1.0),),
            )
        )
    )(jnp.float64(1.0))
    ad_sq_jr1_j, ad_sq_fr2_j = jax.jit(
        lambda m: jax.jvp(
            jax.jacrev(lambda x: _ad_step_vec(x) ** 2), (m,), (jnp.float64(1.0),)
        )
    )(jnp.float64(1.0))
    ad_val, ad_jf, ad_sq_ff2 = np.asarray(ad_val_j), np.asarray(ad_jf_j), np.asarray(ad_sq_ff2_j)
    ad_jr = np.asarray(ad_sq_jr1_j) / (2.0 * ad_val)
    ad_sq_fr2 = np.asarray(ad_sq_fr2_j)
    assert np.all(np.abs(ad_fd) > 1e-6)
    assert np.allclose(ad_jf, ad_fd, rtol=1e-8, atol=0.0)
    assert np.allclose(ad_jr, ad_fd, rtol=1e-8, atol=0.0)
    assert np.allclose(ad_jf, ad_jr, rtol=1e-13, atol=0.0)
    assert np.all(ad_sq_fd2 > 0.0)
    assert np.allclose(ad_sq_ff2, ad_sq_fd2, rtol=1e-6, atol=0.0)
    assert np.allclose(ad_sq_fr2, ad_sq_fd2, rtol=1e-6, atol=0.0)
    assert np.allclose(ad_sq_ff2, ad_sq_fr2, rtol=1e-12, atol=0.0)


def test_fr89_extreme_power_binding_refuses_nonfinite_in_observe_and_step():
    """Other #6 regression: extreme allowed power_binding modifiers whose power, modified rate,
    or instantaneous dissipation overflows float64 must be flagged/refused cleanly on BOTH the
    step path (NumPy & JAX) and direct observation paths (op.observe & model.observe_history)
    rather than returning inf."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def make_pb_world(
        *,
        r_mM=100.0,
        ref_mM=1e-3,
        exponent=100,
        max_rate=0.5,
        mu_s=0.5,
        mu_p=-0.5,
        sat=None,
        with_zero_gate=False,
    ):
        raw = rfx.species_world(("P", "R"), faces=False, dt=0.01, end=0.02)
        raw["model"]["cells"][0]["volume_pL"] = 1.0
        raw["model"]["cells"][0]["initial_amount_fmol"]["S"] = 1.5
        raw["model"]["cells"][0]["initial_amount_fmol"]["P"] = 0.5
        raw["model"]["cells"][0]["initial_amount_fmol"]["R"] = float(r_mM)
        listed = [
            rfx.species("S", moieties={"m": 1}, mu=float(mu_s)),
            rfx.species("P", moieties={"m": 1}, mu=float(mu_p)),
            rfx.species("R", moieties={"r": 1}, mu=0.0),
        ]
        mods = [
            {
                "kind": "power_binding",
                "species": "R",
                "reference_mM": float(ref_mM),
                "exponent": exponent,
            }
        ]
        if with_zero_gate:
            mods.append(
                {
                    "kind": "discrete_motor_gate",
                    "shaft": 0,
                    "mode": "release",
                    "release_fraction": 0.5,
                    "default_cw": 0,
                }
            )
        rxn = {
            "id": "r_pb",
            "sites": {"cells": ["cell_0"]},
            "reactants": {"S": 1},
            "products": {"P": 1},
            "law": species_reactions.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": float(max_rate),
            "saturation_mM": {"S": 0.5, "P": 0.5} if sat is None else sat,
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": mods,
        }
        return rfx.with_reactions(raw, listed, [rxn], [("r_pb", None, [(0.0, 1.0)])], c0=1.0)

    ctrl = SimpleNamespace(reaction_multiplier=np.array([1.0]))

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        # 1. Power exponentiation overflow: (100 / 1e-3)^100 = 1e500 -> +inf.
        #    Refused on evaluate_constitutive_modifiers (NumPy & JAX), half_step (NumPy & JAX),
        #    stage_report, op.observe, and model.observe_history (even with tiny k or 0-gate).
        for max_r, zgate in ((0.5, False), (1e-250, False), (0.5, True)):
            spec = parse_spec(
                make_pb_world(
                    r_mM=100.0, ref_mM=1e-3, exponent=100, max_rate=max_r, with_zero_gate=zgate
                )
            )
            model = get_model(spec.model)
            op = model.operators[0]
            st, p = model.initial_values(spec)
            net_np = species_reactions._extended_network(p, np.array([1.0]), xp=np)
            n_np = species_reactions.node_amounts(st, p, xp=np)
            _, _, mod_ok_np = species_reactions.evaluate_constitutive_modifiers(
                n_np, net_np, p, xp=np
            )
            assert not bool(mod_ok_np)
            _, ok_step_np = op.half_step(st, 0.005, ctrl, p, xp=np)
            assert not bool(ok_step_np)
            rep = species_reactions.stage_report(st, ctrl, p, 0.01)
            assert not rep["valid"]
            with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
                op.observe({}, st, ctrl, p, None, model, spec)
            if not zgate and max_r == 0.5:
                # Also verify public model.observe_history and JAX evaluate_constitutive_modifiers
                # + half_step refuse identically.
                hist = type(st)(*(np.asarray(v)[None] for v in st))
                with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
                    model.observe_history(np.array([0.0]), hist, p, np.array([0.0]), spec)
                st_j = type(st)(*(jnp.asarray(v) for v in st))
                p_j = type(p)(*(jnp.asarray(v) for v in p))
                m_j = jnp.array([1.0], dtype=jnp.float64)

                @jax.jit
                def check_pb_jax(s_in, p_in, m_in, _op=op):
                    net_j = species_reactions._extended_network(p_in, m_in, xp=jnp)
                    n_j = species_reactions.node_amounts(s_in, p_in, xp=jnp)
                    _, _, mod_ok_j = species_reactions.evaluate_constitutive_modifiers(
                        n_j, net_j, p_in, xp=jnp
                    )
                    _, ok_step_j = _op.half_step(
                        s_in, 0.005, SimpleNamespace(reaction_multiplier=m_in), p_in, xp=jnp
                    )
                    return mod_ok_j, ok_step_j

                mod_ok_j, ok_step_j = check_pb_jax(st_j, p_j, m_j)
                assert not bool(mod_ok_j)
                assert not bool(ok_step_j)

        # 2. Finite power_binding (1e250) combined with huge max_rate (1e100) -> rate overflows
        #    float64 to +inf: refused cleanly on both half_step and observe (NumericalError).
        spec_rate_ov = parse_spec(
            make_pb_world(r_mM=100.0, ref_mM=1e-3, exponent=50, max_rate=1e100)
        )
        m_ro = get_model(spec_rate_ov.model)
        op_ro = m_ro.operators[0]
        st_ro, p_ro = m_ro.initial_values(spec_rate_ov)
        _, ok_ro = op_ro.half_step(st_ro, 0.005, ctrl, p_ro, xp=np)
        assert not bool(ok_ro)
        assert not species_reactions.stage_report(st_ro, ctrl, p_ro, 0.01)["valid"]
        with pytest.raises(NumericalError, match="non-finite reaction rate"):
            op_ro.observe({}, st_ro, ctrl, p_ro, None, m_ro, spec_rate_ov)

        # 3. Finite power_binding (1e300) + finite rate (~1.5e308), but instantaneous dissipation
        #    RT * rate * affinity overflows float64 to +inf: refused cleanly in observe.
        spec_diss_ov = parse_spec(
            make_pb_world(
                r_mM=100.0,
                ref_mM=1e-3,
                exponent=60,
                max_rate=1e8,
                mu_s=10.0,
                mu_p=-10.0,
                sat={},
            )
        )
        m_do = get_model(spec_diss_ov.model)
        op_do = m_do.operators[0]
        st_do, p_do = m_do.initial_values(spec_diss_ov)
        _, ok_do = op_do.half_step(st_do, 0.005, ctrl, p_do, xp=np)
        assert not bool(ok_do)
        with pytest.raises(NumericalError, match="non-finite reaction dissipation rate in observe"):
            op_do.observe({}, st_do, ctrl, p_do, None, m_do, spec_diss_ov)

        # 4. Underflow control: (1e-3 / 100)^100 = 1e-500 -> exact finite 0.0 (admitted!).
        spec_uf = parse_spec(make_pb_world(r_mM=1e-3, ref_mM=100.0, exponent=100))
        m_uf = get_model(spec_uf.model)
        op_uf = m_uf.operators[0]
        st_uf, p_uf = m_uf.initial_values(spec_uf)
        _, ok_uf = op_uf.half_step(st_uf, 0.005, ctrl, p_uf, xp=np)
        assert bool(ok_uf)
        obs_uf = op_uf.observe({}, st_uf, ctrl, p_uf, None, m_uf, spec_uf)
        assert float(obs_uf["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(obs_uf["reaction_dissipation_rate_pJ_per_s"][0]) == 0.0

    # 5. Exponent exceeding int64 range is refused cleanly at parse time with ConfigError.
    with pytest.raises(ConfigError, match="exceeds int64 range"):
        parse_spec(make_pb_world(exponent=1 << 63))

