"""Tier-1 tests of cells.operator.local_species_reactions@1's definition refusals (D152 version 1, milestone 1).

docs/SHARED_INVENTORY_REACTIONS_DESIGN.md §1.1, §1.3, §1.4, §2.1, §2.2, §2.5, §3.1, §4.6, §5 and
§7.2. Host side, no compile. Each refusal names its reason:
* the species (charged, permeant, through a channel whose law declares its material term or not,
  undeclared, moieties, standard potentials, identity), the laws
  (molecularity, coefficients, closure, sources and sinks, Michaelis-Menten's one substrate and its
  read-only catalyst, factors on driven laws only, every parameter's domain), the sites (a held
  bath, undeclared nodes) and the schedule (the dt grid, the horizon, time 0, coverage);
* the composition: RK4; more than the species cap (D150's, 1,024 since FR-43 / D315); an identity
  that differs from a D150 operator's, in either order; a turnover route on a row the network writes
  (a catalyst's row is admitted); a cell route on a slot that replacement@1 replaces (outside routes
  compose); and every provider or closer of the declared volumes, masks and outside anchors, with
  the operators version 1 composes with admitted (the contract's structure check, and one refusal
  through the parser).
"""

import copy
import dataclasses
import re

import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.laws.channels import cav1p2_m2h, kleak_always_open
from cells.laws.routes import constant_field_permeation
from cells.models import pump_composite
from cells.models import pump_composite_adapter as adapter
from cells.operators import OPERATORS
from cells.operators import species_common as common
from cells.operators import species_reactions as sr
from cells.registry import laws as law_registry
from cells.registry.inventory_species import add_inventory_species
from cells.registry.models import get_model
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import species_reactions_fixtures as rfx

LAW = "cells.operator.local_species_reactions@1"


def block(raw):
    return next(b for b in raw["model"]["operators"] if b["law"] == LAW)


def reaction(raw, name):
    return next(r for r in block(raw)["reactions"] if r["id"] == name)


def controls(raw, name):
    return next(c for c in raw["experiment"]["reaction_controls"] if c["reaction_id"] == name)


def species_entry(raw, name):
    return next(s for s in block(raw)["species"] if s["id"] == name)


def uncatalysed(raw, rate):
    """The conversion without its catalyst, so declared with a maximum rate (V_max, mM/s)."""
    conversion = reaction(raw, "conversion")
    conversion.update(catalyst=None, max_rate_mM_per_s=rate)
    del conversion["catalytic_rate_per_s"]


CASES = {
    # The species.
    # A charged row is admitted (FR-15 S1), but not one on @3's own routes that is no counter-ion.
    "charged and permeant": (
        lambda raw: (
            species_entry(raw, "S").update(id="Na"),
            raw["model"]["membranes"][1]["permeability_m_per_s"].update(Na=1e-9),
        ),
        "zero membrane, junction and channel permeability only",
    ),
    "permeant": (
        lambda raw: raw["model"]["membranes"][1]["permeability_m_per_s"].update(S=1e-9),
        "zero membrane, junction and channel permeability only",
    ),
    "undeclared species": (
        lambda raw: species_entry(raw, "S").update(id="Q"),
        "does not declare",
    ),
    "species twice": (
        lambda raw: block(raw)["species"].append(copy.deepcopy(species_entry(raw, "S"))),
        "lists a species twice",
    ),
    "species keys": (lambda raw: species_entry(raw, "S").pop("standard_mu_RT"), "missing"),
    "moiety count": (
        lambda raw: species_entry(raw, "S").update(moieties={"X": 0}),
        "moiety counts are positive integers",
    ),
    "moiety fraction": (
        lambda raw: species_entry(raw, "S").update(moieties={"X": 1.5}),
        "moiety counts are positive integers",
    ),
    "no moiety": (
        lambda raw: species_entry(raw, "S").update(moieties={}),
        "integer counts",
    ),
    "standard potential": (
        lambda raw: species_entry(raw, "S").update(standard_mu_RT=float("inf")),
        "finite number",
    ),
    "evidence": (
        lambda raw: species_entry(raw, "S").update(catalogue=dict(catalogue="c", entry="e")),
        "kind of evidence",
    ),
    "standard concentration": (
        lambda raw: block(raw).update(standard_concentration_mM=0.0),
        "standard_concentration_mM must be > 0",
    ),
    # The reactions and their laws.
    "unknown law": (lambda raw: reaction(raw, "supply").update(law="hill"), "law is one of"),
    "law keys": (
        lambda raw: reaction(raw, "supply").update(saturation_mM=1.0),
        "unknown=['saturation_mM']",
    ),
    "unlisted species": (
        lambda raw: reaction(raw, "supply").update(products={"Q": 1}),
        "not a listed species",
    ),
    "fractional coefficient": (
        lambda raw: reaction(raw, "catalysis").update(reactants={"C": 1.5}),
        "positive integers",
    ),
    "boolean coefficient": (
        lambda raw: reaction(raw, "catalysis").update(reactants={"C": True}),
        "positive integers",
    ),
    "zero coefficient": (
        lambda raw: reaction(raw, "catalysis").update(reactants={"C": 0}),
        "positive integers",
    ),
    "unbalanced": (
        lambda raw: reaction(raw, "binding").update(products={"C": 2}),
        "neither a pure source",
    ),
    "no change": (
        lambda raw: reaction(raw, "catalysis").update(products={"C": 1}),
        "changes no species",
    ),
    "open passive": (
        lambda raw: reaction(raw, "binding").update(reactants={}, products={"S": 1}),
        "passive reaction binding must be closed",
    ),
    "passive factors": (
        lambda raw: reaction(raw, "binding").update(
            factors=[rfx.hill("hill_activation", "S", 1e-3, 1.0)]
        ),
        "takes no factors",
    ),
    "passive molecularity": (
        lambda raw: reaction(raw, "binding").update(reactants={"E": 2, "S": 2}, products={"C": 2}),
        "molecularity above 3",
    ),
    "driven molecularity": (
        lambda raw: reaction(raw, "catalysis").update(reactants={"S": 4}, products={"P": 4}),
        "molecularity above 3",
    ),
    "second substrate": (
        lambda raw: reaction(raw, "conversion").update(
            reactants={"S": 1, "C": 1}, products={"P": 1, "C": 1}
        ),
        "consumes one substrate",
    ),
    "substrate order": (
        lambda raw: reaction(raw, "conversion").update(reactants={"S": 2}, products={"P": 2}),
        "consumes one substrate",
    ),
    "unlisted catalyst": (
        lambda raw: reaction(raw, "conversion").update(catalyst="Q"),
        "is not a listed species",
    ),
    "written catalyst": (
        lambda raw: reaction(raw, "conversion").update(catalyst="P"),
        "read, never written",
    ),
    "saturation": (
        lambda raw: reaction(raw, "conversion").update(saturation_mM=0.0),
        "saturation_mM must be > 0",
    ),
    "negative rate": (
        lambda raw: reaction(raw, "catalysis").update(rate_constant=-1.0),
        "rate_constant must be >= 0",
    ),
    "negative catalytic rate": (
        lambda raw: reaction(raw, "conversion").update(catalytic_rate_per_s=-1.0),
        "catalytic_rate_per_s must be >= 0",
    ),
    "maximum rate with a catalyst": (
        lambda raw: reaction(raw, "conversion").update(max_rate_mM_per_s=1e-3),
        "declares a catalyst, so its rate is catalytic_rate_per_s",
    ),
    "catalytic rate without a catalyst": (
        lambda raw: reaction(raw, "conversion").update(catalyst=None),
        "declares no catalyst, so its rate is max_rate_mM_per_s",
    ),
    "negative maximum rate": (lambda raw: uncatalysed(raw, -1.0), "max_rate_mM_per_s must be >= 0"),
    "no catalyst key": (
        lambda raw: reaction(raw, "conversion").pop("catalyst"),
        "declares its catalyst",
    ),
    "forward rate": (
        lambda raw: reaction(raw, "binding").update(forward_rate_per_s=0.0),
        "forward_rate_per_s must be > 0",
    ),
    "factor law": (
        lambda raw: reaction(raw, "removal")["factors"][0].update(law="logistic"),
        "a factor's law is one of",
    ),
    "factor species": (
        lambda raw: reaction(raw, "removal")["factors"][0].update(species="Q"),
        "not a listed species",
    ),
    "factor constant": (
        lambda raw: reaction(raw, "removal")["factors"][0].update(half_saturation_mM=0.0),
        "half_saturation_mM must be > 0",
    ),
    "factor coefficient": (
        lambda raw: reaction(raw, "removal")["factors"][0].update(hill_coefficient=-1.0),
        "hill_coefficient must be > 0",
    ),
    "reaction twice": (
        lambda raw: block(raw)["reactions"].append(copy.deepcopy(reaction(raw, "supply"))),
        "reaction IDs are unique",
    ),
    # The sites.
    "held bath": (
        lambda raw: reaction(raw, "removal").update(sites={"outside": ["bath"]}),
        "held bath",
    ),
    "undeclared cell": (
        lambda raw: reaction(raw, "supply").update(sites={"cells": ["ghost"]}),
        "not a declared cell",
    ),
    "cell as outside": (
        lambda raw: reaction(raw, "supply").update(sites={"outside": ["cell_0"]}),
        "not a declared outside node",
    ),
    "site twice": (
        lambda raw: reaction(raw, "supply").update(sites={"cells": ["cell_0", "cell_0"]}),
        "lists a site twice",
    ),
    "empty sites": (
        lambda raw: reaction(raw, "supply").update(sites={"cells": []}),
        "non-empty list or 'all'",
    ),
    "site kind": (
        lambda raw: reaction(raw, "supply").update(sites={"nodes": ["cell_0"]}),
        "declares its sites as",
    ),
    # The schedule.
    "off the grid": (
        lambda raw: controls(raw, "supply")["schedule"].append(dict(time=0.0015, multiplier=1.0)),
        "on the clock's grid",
    ),
    "beyond the horizon": (
        lambda raw: controls(raw, "supply")["schedule"].append(dict(time=1.0, multiplier=1.0)),
        "outside the horizon",
    ),
    "late start": (
        lambda raw: controls(raw, "supply")["schedule"][0].update(time=0.001),
        "starts at time 0",
    ),
    "unordered": (
        lambda raw: controls(raw, "supply")["schedule"].extend(
            [dict(time=0.002, multiplier=1.0), dict(time=0.001, multiplier=1.0)]
        ),
        "increase strictly",
    ),
    "negative multiplier": (
        lambda raw: controls(raw, "supply")["schedule"][0].update(multiplier=-1.0),
        "multiplier of the schedule of supply must be >= 0",
    ),
    "empty schedule": (
        lambda raw: controls(raw, "supply").update(schedule=[]),
        "lists its changes",
    ),
    "undeclared reaction": (
        lambda raw: controls(raw, "supply").update(reaction_id="ghost"),
        "undeclared reaction",
    ),
    "foreign site": (
        lambda raw: controls(raw, "supply").update(site="ecs_0"),
        "not a site of reaction supply",
    ),
    "schedule twice": (
        lambda raw: raw["experiment"]["reaction_controls"].append(
            copy.deepcopy(controls(raw, "supply"))
        ),
        "one schedule per reaction and site",
    ),
    "unscheduled route": (
        lambda raw: raw["experiment"]["reaction_controls"].remove(controls(raw, "supply")),
        "reaction supply needs a schedule at cell_0",
    ),
    "unused schedule": (
        lambda raw: raw["experiment"]["reaction_controls"].append(
            dict(reaction_id="supply", site="cell_0", schedule=[dict(time=0.0, multiplier=1.0)])
        ),
        "applies to no site",
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_definition_refusals(name):
    change, message = CASES[name]
    raw = rfx.enzyme_network()
    change(raw)
    with pytest.raises(ConfigError, match=re.escape(message)):
        parse_spec(raw)


def _counter(raw, **changes):
    species_entry(raw, "K").update(changes)


def _no_counter(raw):
    del species_entry(raw, "K")["counter_ion"]


def _permeant_trace(raw):
    """X permeant on cell_0's patch and flagged as a counter-ion (a charged trace row)."""
    raw["model"]["membranes"][0]["permeability_m_per_s"]["X"] = 1e-9
    species_entry(raw, "X")["counter_ion"] = True


CHARGED = {  # FR-15 S1 on the charge-neutral source 0 -> X + K (X: z = -1, a 1 uM trace).
    "admitted": (lambda raw: None, None),
    "charge not conserved": (
        lambda raw: reaction(raw, "make").update(products={"X": 1}),
        "changes the net charge by sum(nu z) = -1",
    ),
    "permeant counter-ion without the flag": (_no_counter, "zero membrane, junction and channel"),
    "trace counter-ion": (_permeant_trace, "counter-ion 'X' is not covered by @3's explicit-rate"),
    "neutral counter-ion": (
        lambda raw: block(raw)["species"].append(dict(rfx.species("S"), counter_ion=True)),
        "a counter-ion is charged; 'S' has valence 0",
    ),
    "counter_ion not a boolean": (lambda raw: _counter(raw, counter_ion=1), "is true or false"),
}


@pytest.mark.parametrize("name", sorted(CHARGED))
def test_charged_rows_need_charge_conserving_reactions_and_covered_counter_ions(name):
    """FR-15 S1 (the lead's rulings of 19 November 2026): charged rows are admitted where every
    reaction conserves charge, in integers, and a charged row on @3's own routes is a declared
    counter-ion that @3's explicit-rate bound covers (K here, permeant on cell_0's patch, its
    margin checked); a charged trace row flagged as one is refused, its permeation the
    passive-routes kind's. Host side."""
    change, message = CHARGED[name]
    raw = rfx.charge_neutral_source()
    change(raw)
    if message is None:
        spec = parse_spec(raw)
        listed = spec.model.operators[0].species
        assert [s.counter_ion for s in listed] == [False, True]
        margin, route = common.counter_ion_margin(cs.projection(spec), "K")
        assert margin >= common.COUNTER_ION_COVERAGE and route.startswith("membrane")
        assert parse_spec(cs.to_dict(spec)).model.operators == spec.model.operators
        return
    with pytest.raises(ConfigError, match=re.escape(message)):
        parse_spec(raw)


# The reactions door (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §5.4).
TERM = constant_field_permeation.material_slope_per_s.__name__


def potassium_law(term):
    """A planted always-open law of K, the ion that needs no material term (code 99)."""
    return dataclasses.replace(
        kleak_always_open.LAW, law_id="tests.channel.door_channel@1", code=99, material_term=term
    )


def through(raw, law, gates=()):
    """raw with one population of `law` on cell_0's first patch."""
    m = raw["model"]
    ions = [dict(species_id=ion, relative_permeability=ratio) for ion, _, ratio in law.permeant]
    m["channels"] = [
        dict(
            id="channel_0", membrane_id=m["membranes"][0]["id"], kinetic_law=law.law_id,
            max_permeability_m_per_s=1e-9, abundance=1.0, initial_gate=list(gates),
            permeant_ions=ions,
        )
    ]  # fmt: skip
    raw["experiment"]["channel_controls"] = [
        dict(channel_id="channel_0", schedule=[dict(time=0.0, availability=1.0)])
    ]
    raw["execution"]["channel_capacity"] = 1
    return raw


def calcium_buffer():
    """Calcium (1e-4 mM in cell_0) binds a buffer there, beside a calcium channel on its patch."""
    raw = rfx.species_world(("B",), faces=False, end=0.01, dt=1e-3)
    raw = rfx.with_charged_trace(raw, "Ca", 2, concentrations_mM=dict(cell_0=1e-4))
    raw = rfx.with_charged_trace(raw, "CaB", 2)
    listed = [
        rfx.species("Ca", moieties={"Ca": 1}),
        rfx.species("B", moieties={"site": 1}),
        rfx.species("CaB", moieties={"Ca": 1, "site": 1}, mu=-2.0),
    ]
    cell = {"cells": ["cell_0"]}
    reactions = [rfx.passive("binding", cell, {"Ca": 1, "B": 1}, {"CaB": 1}, 10.0)]
    raw = rfx.with_reactions(raw, listed, reactions, [("binding", None, [(0.0, 1.0)])])
    return through(raw, cav1p2_m2h.LAW, (0.2, 0.7))


def potassium_source(term):
    """The charge-neutral source, whose K crosses by a planted K law's channel alone."""
    raw = rfx.charge_neutral_source()
    raw["model"]["membranes"][0]["permeability_m_per_s"]["K"] = 0.0
    del species_entry(raw, "K")["counter_ion"]
    return through(raw, potassium_law(term))


def leaking(raw):
    raw["model"]["membranes"][0]["permeability_m_per_s"]["Ca"] = 1e-12
    return raw


def on_rk4(raw):
    raw["execution"]["solver"] = "rk4"
    return raw


DOOR = {
    "calcium's law declares its term": (calcium_buffer, None),
    "a law with its term": (lambda: potassium_source(TERM), None),
    "a law that declares none": (lambda: potassium_source(None), "'K' has a route through channel"),
    "a membrane permeability": (
        lambda: leaking(calcium_buffer()),
        "'Ca' has a route through membrane",
    ),
    "RK4": (lambda: on_rk4(calcium_buffer()), "refuses RK4 in version 1"),
}


@pytest.mark.parametrize("name", sorted(DOOR))
def test_a_reaction_writes_a_channel_s_ion_where_its_law_declares_a_material_term(name):
    """The door is the reactions' alone: the same species stays refused to any other operator."""
    world, message = DOOR[name]
    law = potassium_law(TERM if name == "a law with its term" else None)
    with law_registry.scope(law_registry.BUILTIN.extended(law)):
        if message is not None:
            with pytest.raises(ConfigError, match=re.escape(message)):
                parse_spec(world())
            return
        spec = parse_spec(world())
        ion = spec.model.channels[0].permeant_ions[0].species_id
        assert ion in [s.identity.id for s in spec.model.operators[0].species]
        with pytest.raises(ConfigError, match=f"'{ion}' has a route through channel channel_0"):
            common.check_impermeant(spec.model, ion, fx.TURNOVER)


def test_all_sites_resolve_to_the_cells_and_finite_outside_nodes():
    raw = rfx.enzyme_network()
    reaction(raw, "removal").update(sites={"cells": "all", "outside": "all"})
    spec = parse_spec(raw)
    routes = [(r.kind, r.node) for r in spec.model.operators[0].routes if r.reaction == "removal"]
    assert routes == [("cell", "cell_0"), ("outside", "ecs_0")]  # Never the held bath.


# ------------------------------------------------------------------ the composition


def test_rk4_is_refused_with_its_reasons():
    raw = rfx.enzyme_network(solver="rk4", dt=1e-4, end=4e-4)
    with pytest.raises(ConfigError, match="refuses RK4 in version 1") as error:
        parse_spec(raw)
    assert "no consumer needs it" in str(error.value)


def test_more_species_than_the_cap_are_refused(monkeypatch):
    """D150's cap counts every species (FR-43 / D315: 1,024, test_species_cap.py); set to 16 here,
    so the world stays small: the reactions read it at their definition check."""
    monkeypatch.setattr(common, "MAX_SPECIES", 16)
    raw = rfx.enzyme_network()  # 3 ions and S, E, C, P: 7.
    for i in range(9):  # Nine more: 16, admitted.
        raw = add_inventory_species(
            raw, f"X{i}", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
        )
    parse_spec(raw)
    raw = add_inventory_species(
        raw, "Y", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
    )
    with pytest.raises(ConfigError, match="at most 16 species per world") as error:
        parse_spec(raw)
    assert "cells.operator.local_species_reactions@1 admits" in str(error.value)


def with_turnover(raw, routes, *, first=False, species=None):
    """routes: (id, species, node, kind); D150's turnover on the network's world."""
    out = copy.deepcopy(raw)
    names = sorted({s for _, s, _, _ in routes})
    turnover = dict(
        law=fx.TURNOVER,
        species=species or [dict(id=s, catalogue=None, evidence=None) for s in names],
        routes=[dict(id=r, species=s, node=n, kind=k) for r, s, n, k in routes],
        templates=[],
    )
    out["model"]["operators"].insert(0 if first else len(out["model"]["operators"]), turnover)
    out["experiment"]["turnover_controls"] = [
        dict(
            route_id=r,
            carrier_id=n if n.startswith("cell") else None,
            schedule=[dict(time=0.0, rate=0.1)],
        )
        for r, _, n, _ in routes
    ]
    return out


def test_turnover_on_a_row_the_network_writes_is_refused():
    raw = rfx.enzyme_network()
    for first in (False, True):
        with pytest.raises(ConfigError, match="which reaction conversion writes"):
            parse_spec(with_turnover(raw, [("clear_P", "P", "ecs_0", "clearance")], first=first))
        with pytest.raises(ConfigError, match="which reaction binding writes"):
            parse_spec(with_turnover(raw, [("make_S", "S", "cell_0", "production")], first=first))
    # The catalyst E is read at ecs_0, never written there: its clearance composes.
    parse_spec(with_turnover(raw, [("clear_E", "E", "ecs_0", "clearance")]))


def test_identities_must_agree_with_the_d150_operators_in_either_order():
    raw = rfx.enzyme_network()
    gzmk = dict(catalogue=dict(catalogue="cells-proteins@0", entry="GZMK"), evidence="label_only")
    species_entry(raw, "E").update(gzmk)
    other = [
        dict(
            id="E",
            catalogue=dict(catalogue="cells-proteins@0", entry="BMP2B"),
            evidence="label_only",
        )
    ]
    same = [dict(id="E", **gzmk)]
    routes = [("clear_E", "E", "ecs_0", "clearance")]
    for first in (False, True):
        with pytest.raises(ConfigError, match="another identity"):
            parse_spec(with_turnover(raw, routes, first=first, species=other))
        parse_spec(with_turnover(raw, routes, first=first, species=same))
    exchange = fx.with_exchange(
        raw,
        [("export_P", "contact_0", "export", "first_order")],
        [("export_P", "cell_0", [(0.0, 0.1)])],
        species=[dict(id="P", catalogue=dict(catalogue="c", entry="p"), evidence="model")],
    )
    exchange["model"]["operators"][-1]["routes"][0]["species"] = "P"
    with pytest.raises(ConfigError, match="another identity"):
        parse_spec(exchange)


def replaced(outside_only):
    raw = rfx.enzyme_network()
    if outside_only:  # The network's cell reactions dropped: only ecs_0's routes remain.
        keep = {"conversion", "removal"}
        block(raw)["reactions"] = [r for r in block(raw)["reactions"] if r["id"] in keep]
        raw["experiment"]["reaction_controls"] = [
            c for c in raw["experiment"]["reaction_controls"] if c["reaction_id"] in keep
        ]
    template = fx.template(raw, "cell_0", "T")
    return fx.with_replacement(raw, [template], [(0.002, "cell_0", "T", "c0_new")])


def _cell_0_reactions():
    """The enzyme network's reactions with a cell route in cell_0, in declared order."""
    spec = parse_spec(rfx.enzyme_network())
    declaration = next(d for o, d, _ in cs.entries(spec) if o.LAW_ID == sr.LAW_ID)
    return list(
        dict.fromkeys(
            r.reaction for r in declaration.routes if (r.kind, r.node) == ("cell", "cell_0")
        )
    )


def test_cell_routes_on_replaced_slots_take_the_newcomers_template_multipliers():
    """FR-26's occupant rule for D152 (D244; NumPy host tables, no world compiled): a cell route on
    a replaced slot is admitted where its newcomer's template gives its reaction's multiplier, and
    refused without it, naming the templates; outside routes compose as before. The multipliers
    switch from the founder's schedule to the template's at t_e; a founder's change after its death,
    a template that is not a replacement template and an unused multiplier are refused; without
    templates the declaration round-trips with no templates key."""
    with pytest.raises(ConfigError, match="takes no multiplier for it: declare it"):
        parse_spec(replaced(outside_only=False))
    parse_spec(replaced(outside_only=True))
    cell = _cell_0_reactions()
    raw = replaced(outside_only=False)
    block(raw)["templates"] = [dict(template_id="T", multipliers=dict.fromkeys(cell, 0.25))]
    spec = parse_spec(raw)
    assert parse_spec(cs.to_dict(spec)) == spec
    assert (
        "templates"
        not in cs.to_dict(parse_spec(replaced(outside_only=True)))["model"]["operators"][-1]
    )
    model = get_model(spec.model)
    names = list(model.CONTROL_TYPE._fields)
    k = names.index("reaction_multiplier")
    declaration = next(d for o, d, _ in cs.entries(spec) if o.LAW_ID == sr.LAW_ID)
    on_cell = [
        i for i, r in enumerate(declaration.routes) if (r.kind, r.node) == ("cell", "cell_0")
    ]
    before, after = (cs.control_values(spec, [t])[k][0] for t in (0.001, 0.002))
    assert all(before[i] == 1.0 and after[i] == 0.25 for i in on_cell)
    others = [i for i in range(len(declaration.routes)) if i not in on_cell]
    assert all(before[i] == after[i] for i in others)
    late = copy.deepcopy(raw)
    for c in late["experiment"]["reaction_controls"]:
        if c["reaction_id"] == cell[0]:
            c["schedule"].append(dict(time=0.003, multiplier=0.5))
    with pytest.raises(ConfigError, match="after its founder's death at 0.002 s"):
        parse_spec(late)
    stray = copy.deepcopy(raw)
    block(stray)["templates"][0]["template_id"] = "U"
    with pytest.raises(ConfigError, match="declares multipliers for U, not a replacement template"):
        parse_spec(stray)
    unused = replaced(outside_only=True)
    block(unused)["templates"] = [dict(template_id="T", multipliers={"conversion": 1.0})]
    with pytest.raises(ConfigError, match="applies to no cell route on a slot its newcomers fill"):
        parse_spec(unused)


# Operator lists with each provider or closer (requirements first) and the reason. The volumes are
# current reads (FR-43 / D315): water is admitted before the network (test_water_...), and the
# lumens and replacement@2 are refused by name at the definition (check_volume_changers); the
# lumens' insertions still provide the outside mask and anchors it reads as declared.
REFUSED = {
    "lumen@1": (
        (
            "cells.operator.membrane_entity_state@1",
            "cells.operator.scheduled_membrane_insertion@1",
            "cells.operator.restricted_cleft_lumen@1",
        ),
        "reads outside_active as declared",
    ),
    "lumen@2": (
        (
            "cells.operator.membrane_entity_state@1",
            "cells.operator.scheduled_membrane_insertion@2",
            "cells.operator.restricted_cleft_lumen@2",
        ),
        "reads outside_active as declared",
    ),
    "insertion@1": (
        ("cells.operator.membrane_entity_state@1", "cells.operator.scheduled_membrane_insertion@1"),
        "reads outside_active as declared",
    ),
    "insertion@1 anchors": (
        ("cells.operator.membrane_entity_state@1", "cells.operator.scheduled_membrane_insertion@1"),
        "reads extracellular_amount_reference as declared",
    ),
    "insertion@2": (
        ("cells.operator.membrane_entity_state@1", "cells.operator.scheduled_membrane_insertion@2"),
        "reads outside_active as declared, but cells.operator.scheduled_membrane_insertion@2 "
        "closes it",
    ),
}
ADMITTED = (
    (),
    ("cells.operator.electrode_current_injection@1",),
    ("cells.operator.membrane_entity_state@1",),
    ("cells.operator.membrane_entity_state@1", "cells.operator.isopotential_partition@1"),
    ("cells.operator.scheduled_cell_replacement@1",),
    ("cells.operator.scheduled_species_turnover@1",),
    ("cells.operator.scheduled_species_exchange@1",),
    ("cells.operator.scheduled_species_turnover@1", "cells.operator.scheduled_species_exchange@1"),
)


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_providers_and_closers_of_what_it_reads_as_declared_are_refused(name):
    laws, message = REFUSED[name]
    for order in ((*laws, LAW), (LAW, *laws)):
        errors = pump_composite.structure_errors(adapter, tuple(OPERATORS[k] for k in order))
        mine = [e for e in errors if e.startswith(LAW)]
        assert any(message in e for e in mine), (order, errors)


@pytest.mark.parametrize("laws", ADMITTED, ids=lambda laws: "+".join(laws) or "alone")
def test_the_operators_version_1_composes_with_are_admitted(laws):
    for order in ((*laws, LAW), (LAW, *laws)):
        errors = pump_composite.structure_errors(adapter, tuple(OPERATORS[k] for k in order))
        assert not [e for e in errors if LAW in e], (order, errors)


def water_world():
    """A heredity cell under water, with a D152 source of S (the network after water)."""
    from validation.tissue import pump_water_fixtures as wfx

    base = wfx.heredity_cell("H", dt=1e-3, end_time=0.004)
    base["experiment"]["observation_times"] = [0.0, 0.004]
    water = cs.frozen_definition(wfx.with_water(base, pf_m_s=5e-4))
    water = add_inventory_species(
        water, "S", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
    )
    cell = water["model"]["cells"][0]["id"]
    return rfx.with_reactions(
        water,
        [rfx.species("S")],
        [rfx.mass_action("supply", {"cells": [cell]}, {}, {"S": 1}, 1e-6)],
        [("supply", None, [(0.0, 1.0)])],
    )


def test_water_is_admitted_before_the_network_and_refused_after():
    """FR-43 / D315: the network reads the volumes current at the split, so water, their changer,
    is admitted declared before it (its first half precedes the network's), and refused after it
    rather than giving the network a lagged volume (the composite's order rule, C2)."""
    water = "cells.operator.ideal_osmosis_linear_compliance_water@1"
    before = pump_composite.structure_errors(adapter, (OPERATORS[water], OPERATORS[LAW]))
    assert not [e for e in before if LAW in e], before
    after = pump_composite.structure_errors(adapter, (OPERATORS[LAW], OPERATORS[water]))
    assert any(
        f"reads the view volume at stage split before {water} changes it" in e for e in after
    )
    spec = parse_spec(water_world())  # And through the parser.
    assert [d.law for d in spec.model.operators] == [water, LAW]


@pytest.mark.parametrize(
    "changer",
    [
        "cells.operator.scheduled_cell_replacement@2",
        "cells.operator.restricted_cleft_lumen@1",
        "cells.operator.restricted_cleft_lumen@2",
    ],
)
def test_the_other_volume_changers_are_refused_by_name(changer, monkeypatch):
    """Water is the one volume changer admitted beside the network (FR-43 / D315), which reads the
    volumes at every finite node: a lumen (its lumen volumes) and replacement@2 (a newcomer's
    volume into water's state) stay refused (species_common.check_volume_changers). FR-65's route
    B: a lumen names its nodes (changed_volume_nodes; on a parsed world, the cleft), so a reader of
    other nodes admits it, and replacement@2 changes the cell volume, refused whatever nodes are
    read. Planted: the hook's default, every node, refuses that reader too."""
    from types import SimpleNamespace

    from cells.operators.contract import Operator
    from tests import membrane_insertion_fixtures as mfx
    from tests import partition_fixtures as pfx

    water = "cells.operator.ideal_osmosis_linear_compliance_water@1"
    nodes = [SimpleNamespace(id=k, reservoir=k == "bath") for k in ("bath", "cleft", "ecs")]
    spec = SimpleNamespace(model=SimpleNamespace(extracellular=nodes))
    lumen = SimpleNamespace(lumens=(SimpleNamespace(node_id="cleft"),))

    def entries(laws):
        return lambda _: tuple((OPERATORS[k], lumen if "lumen" in k else None, None) for k in laws)

    monkeypatch.setattr(common.composite_spec, "entries", entries((water, LAW)))
    common.check_volume_changers(spec, LAW, common.finite_nodes(spec))
    monkeypatch.setattr(common.composite_spec, "entries", entries((water, changer, LAW)))
    with pytest.raises(ConfigError, match=re.escape(f"{changer} changes the volumes it reads")):
        common.check_volume_changers(spec, LAW, common.finite_nodes(spec))
    if "lumen" not in changer:
        with pytest.raises(ConfigError, match=re.escape(f"{changer} changes the volumes it reads")):
            common.check_volume_changers(spec, LAW, ())
        return
    with pytest.raises(ConfigError, match=re.escape("the outside volume at cleft)")):
        common.check_volume_changers(spec, LAW, (1,))
    common.check_volume_changers(spec, LAW, (2,))  # Route B: a reader of ecs alone admits it.
    default = Operator.changed_volume_nodes  # Planted: every node.
    monkeypatch.setattr(type(OPERATORS[changer]), "changed_volume_nodes", default)
    with pytest.raises(ConfigError, match=re.escape("the outside volume at ecs)")):
        common.check_volume_changers(spec, LAW, (2,))
    monkeypatch.undo()
    if changer.endswith("@1"):  # The hook on a parsed world: the cleft, its one lumen node.
        raw = mfx.with_operators(mfx.cleft_cell(), mfx.furrow_insertion())
        raw["model"]["operators"].append(
            dict(law=changer, lumens=[dict(node_id="cleft", source_id="bath_0", gap_width_m=2e-6)])
        )
    else:
        raw = pfx.cleft_divided()
    parsed = parse_spec(raw)
    ((op, declaration, _),) = [e for e in cs.entries(parsed) if e[0].LAW_ID == changer]
    cleft = [c.id for c in parsed.model.extracellular].index("cleft")
    assert op.changed_volume_nodes(parsed, declaration) == (cleft,)


# ------------------------------------------------------------------ the batch signature (Q11 (c))


def batch(*worlds):
    from cells.execution.batch import parse_batch

    execution = dict(
        mapping="lax_map", max_worlds=4, max_padded_steps=10**6, max_working_bytes=2**31
    )
    return parse_batch(
        dict(
            schema_version=1,
            kind="independent_worlds",
            worlds=[dict(world_id=i + 1, simulation=w) for i, w in enumerate(worlds)],
            execution=execution,
        )
    )


def test_the_batch_signature_refuses_two_structures_in_one_batch():
    """The lead's ruling Q11 (c): one network per batch. Other parameters, potentials, c0 and
    multipliers are per-world bindings and admitted; another stoichiometry, law kind or factor
    species is refused."""
    base = rfx.enzyme_network()
    values = rfx.enzyme_network({"binding": 2.0, "supply": 0.0}, c0=0.5, mu=(0.1, 0.2, -1.0, -2.0))
    reaction(values, "catalysis")["rate_constant"] = 3.0
    reaction(values, "removal")["factors"][0]["half_saturation_mM"] = 2e-3
    batch(base, values)  # Admitted: the same network.
    stoichiometry = copy.deepcopy(base)
    reaction(stoichiometry, "catalysis")["products"] = {"E": 1, "S": 1}
    kind = copy.deepcopy(base)
    binding = reaction(kind, "binding")
    binding.update(law="mass_action", rate_constant=binding.pop("forward_rate_per_s"))
    factor = copy.deepcopy(base)
    reaction(factor, "removal")["factors"][0]["species"] = "E"
    for other in (stoichiometry, kind, factor):
        parse_spec(other)  # Each is a valid world on its own.
        with pytest.raises(ConfigError, match="matching model array axes"):
            batch(base, other)


# ------------------------------------------------------------------ FR-89 refusals, round-trip & FR-68


def _fr89_reaction(
    rid="rev_sat",
    sites=None,
    reactants=None,
    products=None,
    *,
    catalyst=None,
    rate=0.5,
    saturation_mM=None,
    denominator="common_modular",
    affinity_share=1,
    factors=None,
):
    key = sr.CATALYTIC_RATE if catalyst is not None else sr.MAX_RATE
    return {
        "id": rid,
        "sites": {"cells": ["cell_0"]} if sites is None else sites,
        "reactants": {"S": 1} if reactants is None else reactants,
        "products": {"P": 1} if products is None else products,
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": catalyst,
        key: rate,
        "saturation_mM": {"S": 0.5, "P": 0.5} if saturation_mM is None else saturation_mM,
        "denominator": denominator,
        "affinity_share": affinity_share,
        "factors": [] if factors is None else factors,
    }


def _fr89_base_world(
    *,
    reactions=None,
    species=None,
    c0=1.0,
    extra_species=("P", "E", "R"),
    moieties=None,
    registry_mu=None,
    solver=None,
    backend="cpu",
):
    raw = rfx.species_world(extra_species, faces=False, dt=0.01, end=0.02)
    if solver is not None:
        raw["execution"]["solver"] = solver
    raw["execution"]["backend"] = backend
    if moieties is not None:
        raw["model"]["moieties"] = moieties
    if registry_mu is not None:
        raw["model"]["standard_concentration_mM"] = c0
        for entry in raw["model"]["species"]:
            if entry["id"] in registry_mu:
                entry["standard_mu_RT"] = registry_mu[entry["id"]]
    if species is None:
        species = [
            rfx.species("S", moieties={"m": 1}, mu=0.5),
            rfx.species("P", moieties={"m": 1}, mu=-0.5),
            rfx.species("E", moieties={"e": 1}, mu=0.0),
            rfx.species("R", moieties={"r": 1}, mu=0.0),
        ]
    if reactions is None:
        reactions = [_fr89_reaction()]
    sched = [(r["id"], None, [(0.0, 1.0)]) for r in reactions]
    return rfx.with_reactions(raw, species, reactions, sched, c0=c0)


def _fr89_buffered_rotor_world(
    *,
    use_rapid_binding=True,
    multi_ligand=False,
    with_rotor=True,
    with_ndh2=False,
    reactions=None,
    extra_listed=(),
    with_templates=False,
    with_water=False,
    with_cfe_port_route=False,
    backend="cpu",
    solver=None,
):
    import math

    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial, nadh_quinone_oxidoreductase_nonpumping
    from cells.laws.electrochemistry import F
    from cells.operators import continuum_field_exchange

    charge_per_fmol = F * 1e-15
    c0 = 1.0
    v_cell, v_bath = 1.0, 1e6
    cap, v_m0 = 1e-12, -0.08
    val = {"Na": 1, "K": 1, "Cl": -1, "H": 1, "B": 0, "S": 0, "P": 0, "E": 0, "R": 0}
    if multi_ligand:
        val["Mg"] = 2
    if with_ndh2:
        val.update({"NAD": -1, "NADH": -2, "Q": 0, "QH2": 0})
    mu = {s: 0.0 for s in val}
    mu["S"], mu["P"] = 0.5, -0.5
    k_b = 1e-4
    mu_bh = math.log(k_b / c0)
    h_in = 1e-4
    b_in = 20.0
    h_eq = h_in + b_in * h_in / (h_in + k_b)
    cell_c = {s: 1.0 for s in val}
    cell_c.update({"Na": 15.0, "K": 140.0, "Cl": 30.0, "H": h_eq, "B": b_in})
    bath_c = dict(cell_c)
    bath_c.update({"Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_in, "B": 1e-6})
    fixed_c = cap * v_m0 / charge_per_fmol - sum(val[s] * cell_c[s] * v_cell for s in val)
    fixed_b = -sum(val[s] * bath_c[s] * v_bath for s in val)

    sp_list = []
    for s, z in val.items():
        entry = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B":
            if use_rapid_binding:
                forms = [{"id": "BH", "counts": {"H": 1}, "standard_mu_RT": mu_bh, "valence": 1}]
                if multi_ligand:
                    forms.append(
                        {"id": "BMg", "counts": {"Mg": 1}, "standard_mu_RT": 0.0, "valence": 2}
                    )
                entry["forms"] = forms
            else:
                entry["protonated_standard_mu_RT"] = mu_bh
        sp_list.append(entry)

    extracellular = [
        {
            "id": "bath_0",
            "volume_pL": v_bath,
            "initial_amount_fmol": {s: bath_c[s] * v_bath for s in val},
            "fixed_charge_equivalent_fmol": fixed_b,
            "initial_charge_C": 0.0,
            "reservoir": True,
            "boundary_potential_V": 0.0,
        }
    ]
    perm_zero = dict.fromkeys(val, 0.0)
    perm_mem = dict(perm_zero, K=1e-10)
    membranes = [
        {
            "id": "mem_0",
            "inside": "cell_0",
            "outside": "bath_0",
            "area_m2": 1e-10,
            "capacitance_F": cap,
            "permeability_m_per_s": perm_mem,
            "law": "cells.route.constant_field@1",
            "pump": None,
            "calcium_pump": None,
        }
    ]
    p_routes = [
        {
            "id": "h_leak",
            "patch": "mem_0",
            "law": (
                "cells.route.proton_constant_field_leak@2"
                if use_rapid_binding
                else "cells.route.proton_constant_field_leak@1"
            ),
            "species": "H",
            "permeability_m_per_s": 1e-8,
        }
    ]
    if with_cfe_port_route:
        extracellular.append(
            {
                "id": "port_0",
                "volume_pL": 1.0,
                "initial_amount_fmol": {s: bath_c[s] * 1.0 for s in val},
                "fixed_charge_equivalent_fmol": -sum(val[s] * bath_c[s] for s in val),
                "initial_charge_C": 0.0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        membranes.append(
            {
                "id": "port_mem_0",
                "inside": "cell_0",
                "outside": "port_0",
                "area_m2": 1e-10,
                "capacitance_F": 1e-15,
                "permeability_m_per_s": dict(perm_zero),
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        p_routes.append(
            {
                "id": "s_port",
                "patch": "port_mem_0",
                "law": "cells.route.passive_neutral_permeation@1",
                "species": "S",
                "permeability_m_per_s": 1e-7,
            }
        )

    if use_rapid_binding:
        pb = [
            {
                "read_id": "cells.binding.rapid_binding@1",
                "ligand_rows": ["H", "Mg"] if multi_ligand else ["H"],
                "binders": {"cell_0": ["B"]},
                "k_on_per_mM_s": {"B": {"H": 1e7, "Mg": 1e7} if multi_ligand else {"H": 1e7}},
                "proton_row": "H",
            }
        ]
    else:
        pb = [
            {
                "read_id": "cells.kind.rapid_proton_buffer@1",
                "proton_row": "H",
                "buffers": {"cell_0": ["B"]},
                "k_on_per_mM_s": {"B": 1e7},
            }
        ]

    pops, rots, t_ctrls, r_ctrls = [], [], [], []
    if with_rotor:
        pops.append(
            {
                "id": "mot_0",
                "host": "mem_0",
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-7,
                "roles": {"ion": "H"},
                "parameters": {
                    "steps_per_turn": 26,
                    "intermediate_energy_kT": 1.5,
                    "inhibition_k_mM": 1e-3,
                },
                "held_rows": [],
                "one_way": True,
            }
        )
        rots.append(
            {
                "id": "rot_0",
                "host": "mem_0",
                "count": 100,
                "drag": {"value": 0.05, "per": "rad_per_s"},
                "turned_by": "mot_0",
                "external_source": "load",
            }
        )
        t_ctrls.append({"transporter_id": "mot_0", "schedule": [{"time": 0.0, "availability": 1.0}]})
        r_ctrls.append({"rotor_id": "rot_0", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]})
    if with_ndh2:
        pops.append(
            {
                "id": "ndh2_0",
                "host": "mem_0",
                "law": nadh_quinone_oxidoreductase_nonpumping.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"NADH": "NADH", "Q": "Q", "NAD": "NAD", "QH2": "QH2", "H": "H"},
                "parameters": {"K_NADH_mM": 0.1, "K_Q_mM": 0.2},
                "held_rows": [],
            }
        )
        t_ctrls.append({"transporter_id": "ndh2_0", "schedule": [{"time": 0.0, "availability": 1.0}]})

    model_dict = {
        "id": "cells.model.resolved_pump_tissue@3",
        "temperature_K": 310.15,
        "standard_concentration_mM": c0,
        "species": sp_list,
        "cells": [
            {
                "id": "cell_0",
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
                "fixed_charge_equivalent_fmol": fixed_c,
                "initial_charge_C": cap * v_m0,
            }
        ],
        "extracellular": extracellular,
        "closure": {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
        },
        "membranes": membranes,
        "channels": [],
        "junctions": [],
        "faces": [],
        "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING} if pops else {},
        proton_buffer.MODEL_KEY: pb,
        passive_routes.MODEL_KEY: p_routes,
    }
    if pops:
        model_dict[transporter.MODEL_KEY] = {"populations": pops, "rotors": rots}

    exp = {
        "end_time": 0.002,
        "observation_times": [0.0, 0.002],
        "membrane_controls": [
            {"membrane_id": m["id"], "schedule": [{"time": 0.0, "availability": 1.0}]}
            for m in membranes
        ],
        "channel_controls": [],
        "pump_controls": [],
        "calcium_pump_controls": [],
        "junction_controls": [],
    }
    if pops:
        exp["transporter_controls"] = t_ctrls
        if rots:
            exp[transporter.ROTOR_SCHEDULE_KEY] = r_ctrls
    raw = {
        "schema_version": 1,
        "model": model_dict,
        "experiment": exp,
        "execution": {
            "backend": backend,
            "solver": fx.IMEX if solver is None else solver,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 0.001,
            "max_steps": 6,
            "capacity": 1,
            "extracellular_capacity": len(extracellular),
            "membrane_capacity": len(membranes),
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 26,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(val, 1e-10),
        },
    }
    if with_water:
        from validation.tissue import pump_water_fixtures as wfx

        raw = wfx.with_water(raw, pf_m_s=5e-4)
    raw = cs.frozen_definition(raw)
    listed = [
        rfx.species("H", moieties={"h": 1}, mu=0.0),
        rfx.species("S", moieties={"m": 1}, mu=0.5),
        rfx.species("P", moieties={"m": 1}, mu=-0.5),
        rfx.species("E", moieties={"e": 1}, mu=0.0),
        rfx.species("R", moieties={"r": 1}, mu=0.0),
        *extra_listed,
    ]
    if reactions is None:
        reactions = [
            _fr89_reaction(
                catalyst="E",
                rate=1.0,
                factors=[
                    {
                        "law": "hill_inhibition",
                        "species": "R",
                        "half_saturation_mM": 1.0,
                        "hill_coefficient": 2.0,
                        "basal_fraction": 0.1,
                    }
                ],
                sites={"outside": ["port_0"]} if with_cfe_port_route else {"cells": ["cell_0"]},
            )
        ]
    sched = [(r["id"], None, [(0.0, 1.0)]) for r in reactions]
    raw = rfx.with_reactions(raw, listed, reactions, sched, c0=c0)
    if with_templates:
        tmpl = fx.template(raw, "cell_0", "T")
        raw["model"]["operators"][-1]["templates"] = [
            {"template_id": "T", "multipliers": {reactions[0]["id"]: 0.5}}
        ]
        raw = fx.with_replacement(raw, [tmpl], [(0.001, "cell_0", "T", "c0_new")])
    if with_cfe_port_route:
        raw["model"]["operators"].append(
            {
                "law": continuum_field_exchange.LAW_ID,
                "grid": {
                    "shape": [3, 3, 3],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [1e-5, 1e-5, 1e-5],
                    "boundaries": dict.fromkeys(
                        ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                        {"kind": "neumann"},
                    ),
                },
                "species": [
                    {
                        "id": "S",
                        "diffusivity_m2_per_s": [1e-10, 1e-10, 1e-10],
                        "initial": {"form": "uniform", "concentration_mM": 1.0},
                        "catalogue": None,
                        "evidence": None,
                    }
                ],
                "ports": [
                    {
                        "id": "p_0",
                        "outside_node": "port_0",
                        "footprint": {"law": "trilinear"},
                        "exchange_interval_steps": 1,
                        "initial_position_m": [1.0e-5, 1.0e-5, 1.0e-5],
                    }
                ],
            }
        )
        raw["experiment"]["continuum_field_trajectories"] = {
            "p_0": [
                {"time": 0.0, "position_m": [1.0e-5, 1.0e-5, 1.0e-5]},
                {"time": 0.002, "position_m": [1.0e-5, 1.0e-5, 1.0e-5]},
            ]
        }
    return raw


@pytest.mark.parametrize(
    ("label", "builder", "pattern"),
    [
        (
            "R1_open_source",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(reactants={}, products={"S": 1}, saturation_mM={})]),
            "must be closed",
        ),
        (
            "R2_no_change",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(reactants={"S": 1}, products={"S": 1}, saturation_mM={})]),
            "changes no species",
        ),
        (
            "R3_charge_imbalance",
            lambda: _fr89_base_world(
                extra_species=("P",),
                species=[
                    {**rfx.species("K", moieties={"k": 1}, mu=0.0), "counter_ion": True},
                    rfx.species("S", moieties={"k": 1}, mu=0.0),
                ],
                reactions=[_fr89_reaction(reactants={"K": 1}, products={"S": 1}, saturation_mM={})],
            ),
            "changes the net charge",
        ),
        (
            "R4_mol17_refused",
            lambda: _fr89_base_world(
                reactions=[
                    _fr89_reaction(reactants={"S": 17}, products={"P": 17}, saturation_mM={})
                ]
            ),
            "side molecularity above 16",
        ),
        (
            "R4_legacy_mol4_refused",
            lambda: _fr89_base_world(
                reactions=[rfx.passive("p4", {"cells": ["cell_0"]}, {"S": 4}, {"P": 4}, 1.0)]
            ),
            "molecularity above 3",
        ),
        (
            "R5_share_bool",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=True)]),
            "affinity_share must be an integer",
        ),
        (
            "R5_share_zero",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=0)]),
            "affinity_share must be an integer",
        ),
        (
            "R5_share_nine",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=9)]),
            "affinity_share must be an integer",
        ),
        (
            "R5_share_float",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=2.0)]),
            "affinity_share must be an integer",
        ),
        (
            "R6_denom_convenience_refused",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(denominator="convenience")]),
            "denominator must be one of common_modular, independent",
        ),
        (
            "R6_denom_unknown",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(denominator="hill")]),
            "denominator must be one of common_modular, independent",
        ),
        (
            "R7_sat_not_dict",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(saturation_mM=0.5)]),
            "saturation_mM must be a mapping",
        ),
        (
            "R7_sat_non_participant",
            lambda: _fr89_base_world(
                reactions=[_fr89_reaction(catalyst="E", saturation_mM={"S": 0.5, "E": 0.5})]
            ),
            "does not participate as a reactant or product",
        ),
        (
            "R7_sat_non_positive",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(saturation_mM={"S": 0.0})]),
            "must be > 0",
        ),
        (
            "R7_sat_nan",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(saturation_mM={"S": float("nan")})]),
            "finite number",
        ),
        (
            "R8_rate_key_mismatch_with_cat",
            lambda: _fr89_base_world(
                reactions=[
                    {**_fr89_reaction(catalyst=None), "catalyst": "E"}  # max_rate with catalyst
                ]
            ),
            "catalytic_rate_per_s",
        ),
        (
            "R8_rate_key_mismatch_no_cat",
            lambda: _fr89_base_world(
                reactions=[
                    {**_fr89_reaction(catalyst="E"), "catalyst": None}  # k_cat without catalyst
                ]
            ),
            "max_rate_mM_per_s",
        ),
        (
            "R8_rate_zero",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(rate=0.0)]),
            "must be > 0",
        ),
        (
            "R9_cat_unlisted",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(catalyst="NOPE")]),
            "not a listed species",
        ),
        (
            "R9_cat_is_reactant",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(catalyst="S")]),
            "catalyst is read, never written",
        ),
        (
            "R10_basal_one",
            lambda: _fr89_base_world(
                reactions=[
                    _fr89_reaction(
                        factors=[
                            {
                                "law": "hill_activation",
                                "species": "R",
                                "half_saturation_mM": 0.5,
                                "hill_coefficient": 2.0,
                                "basal_fraction": 1.0,
                            }
                        ]
                    )
                ]
            ),
            r"basal_fraction must lie in \[0, 1\)",
        ),
        (
            "R10_basal_negative",
            lambda: _fr89_base_world(
                reactions=[
                    _fr89_reaction(
                        factors=[
                            {
                                "law": "hill_inhibition",
                                "species": "R",
                                "half_saturation_mM": 0.5,
                                "hill_coefficient": 2.0,
                                "basal_fraction": -0.1,
                            }
                        ]
                    )
                ]
            ),
            "must be >= 0",
        ),
        (
            "R10_basal_on_driven_refused",
            lambda: _fr89_base_world(
                reactions=[
                    rfx.mass_action(
                        "ma",
                        {"cells": ["cell_0"]},
                        {"S": 1},
                        {"P": 1},
                        1.0,
                        factors=[
                            {
                                "law": "hill_activation",
                                "species": "R",
                                "half_saturation_mM": 0.5,
                                "hill_coefficient": 2.0,
                                "basal_fraction": 0.1,
                            }
                        ],
                    )
                ]
            ),
            "factor",
        ),
        (
            "R11_unknown_key",
            lambda: _fr89_base_world(reactions=[{**_fr89_reaction(), "extra": 1}]),
            "unknown=.*extra",
        ),
        (
            "R12_held_bath_site",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(sites={"outside": ["bath"]})]),
            "held bath",
        ),
        (
            "R13_model_moiety_violation",
            lambda: _fr89_base_world(
                moieties=[{"id": "S_only", "weights": {"S": 1}}],
                reactions=[_fr89_reaction()],
            ),
            "changes moiety S_only by -1 per turnover",
        ),
        (
            "R14_registry_potential_mismatch",
            lambda: _fr89_base_world(registry_mu={"S": 9.0, "P": -0.5}),
            "one authority for each standard potential",
        ),
        (
            "R15_inert_buffer_named",
            lambda: _fr89_buffered_rotor_world(
                extra_listed=(rfx.species("B", moieties={"b": 1}, mu=0.0),)
            ),
            "B",
        ),
        (
            "R16_multi_ligand_buffer",
            lambda: _fr89_buffered_rotor_world(multi_ligand=True, with_rotor=False),
            "monoprotic one-site proton buffer",
        ),
        (
            "R17_v1_buffer_with_ndh2",
            lambda: _fr89_buffered_rotor_world(use_rapid_binding=False, with_ndh2=True),
            "material term",
        ),
        (
            "R18_driven_beside_rotor",
            lambda: _fr89_buffered_rotor_world(
                reactions=[rfx.mass_action("ma", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0)]
            ),
            "only passive closed reactions",
        ),
        (
            "R18_templates_beside_rotor",
            lambda: _fr89_buffered_rotor_world(with_templates=True),
            "cells.operator.scheduled_cell_replacement@1|cell-replacement templates are refused",
        ),
        (
            "R19_gpu_beside_rotor",
            lambda: _fr89_buffered_rotor_world(backend="gpu"),
            "cpu backend only",
        ),
        (
            "R19_rk4",
            lambda: _fr89_base_world(solver="rk4"),
            "refuses RK4",
        ),
        (
            "R20_volume_changer_beside_buffer",
            lambda: _fr89_buffered_rotor_world(with_water=True),
            "counts bound ligands twice|volume-changing operator",
        ),
        (
            "R20_reaction_on_cfe_port",
            lambda: _fr89_buffered_rotor_world(with_cfe_port_route=True, with_rotor=False),
            "continuum_field_exchange@1",
        ),
        (
            "R21_exact_patch_heat",
            lambda: (
                lambda r: (
                    r["model"].update(
                        heat_bookings={"membranes": "cells.heat.exact_free_energy_heat@1"}
                    ),
                    r,
                )[1]
            )(_fr89_base_world()),
            "cells.heat.exact_free_energy_heat@1",
        ),
        (
            "R21_initially_empty_passive",
            lambda: (
                lambda r: (
                    r["model"].update(initially_empty={"ecs_0": ["S"]}),
                    r["model"]["extracellular"][1]["initial_amount_fmol"].update(S=0.0),
                    r,
                )[2]
            )(_fr89_base_world(reactions=[_fr89_reaction(sites={"outside": ["ecs_0"]})])),
            "require driven mass action",
        ),
    ],
)
def test_fr89_refusals_fail_closed(label, builder, pattern):
    with pytest.raises(ConfigError, match=pattern):
        parse_spec(builder())


def test_fr89_admission_round_trip_parameters_and_fr68_loop_closure():
    """FR-89 valid admission (mol 12, both denominators, catalyst + basal-Hill beside
    cells.binding.rapid_binding@1 + rotor), exact to_dict round-trip, parameters() units, and
    FR-68 thermodynamic loop closure."""
    from cells.registry import thermodynamic_consistency as tc

    # 1. Admission beside monoprotic cells.binding.rapid_binding@1 + rotor with catalyst & factor.
    spec_buf = parse_spec(_fr89_buffered_rotor_world())
    assert parse_spec(cs.to_dict(spec_buf)) == spec_buf
    rxn_decl = next(d for o, d, _ in cs.entries(spec_buf) if o.LAW_ID == sr.LAW_ID)
    p_info = sr.parameters(rxn_decl.reactions[0])
    assert p_info["law"] == sr.PASSIVE_SATURABLE_LAW
    assert p_info["units"][sr.CATALYTIC_RATE] == "1/s"
    assert p_info["parameters"]["catalyst"] == "E"
    assert p_info["parameters"]["denominator"] == "common_modular"
    assert p_info["factors"][0]["basal_fraction"] == 0.1

    # 2. Maximum side molecularity 12 admitted cleanly + both denominators + empty saturation.
    raw_12 = _fr89_base_world(
        reactions=[
            _fr89_reaction(
                rid="mol12",
                reactants={"S": 12},
                products={"P": 12},
                saturation_mM={},
                denominator="independent",
                affinity_share=8,
            )
        ]
    )
    spec_12 = parse_spec(raw_12)
    assert parse_spec(cs.to_dict(spec_12)) == spec_12
    assert sr.parameters(spec_12.model.operators[0].reactions[0])["units"][sr.MAX_RATE] == "mM/s"

    # Direct template guard check on buffered_proton_composition.passive_reactions_refusal:
    from dataclasses import replace as dc_replace
    from cells.registry import buffered_proton_composition as bpc

    reason_tmpl = bpc.passive_reactions_refusal(
        spec_buf, dc_replace(rxn_decl, templates=(("T", (("rev_sat", 0.5),)),))
    )
    assert reason_tmpl is not None and "cell-replacement templates are refused" in reason_tmpl

    # 3. FR-68 thermodynamic_consistency.audit_spec classifies FR-89 passive reactions as passive
    #    in rational loop closure and catches a planted inconsistent potential.
    raw_tc = _fr89_base_world(
        extra_species=("P", "Q"),
        species=[
            rfx.species("S", moieties={"m": 1}, mu=1.0),
            rfx.species("P", moieties={"m": 1}, mu=0.2),
            rfx.species("Q", moieties={"m": 1}, mu=-0.5),
        ],
        registry_mu={"S": 1.0, "P": 0.2, "Q": -0.5},
        reactions=[
            _fr89_reaction("r1", reactants={"S": 1}, products={"P": 1}, saturation_mM={"S": 0.5}),
            _fr89_reaction("r2", reactants={"P": 1}, products={"Q": 1}, saturation_mM={"P": 0.5}),
            _fr89_reaction("r3", reactants={"Q": 1}, products={"S": 1}, saturation_mM={"Q": 0.5}),
        ],
    )
    spec_tc = parse_spec(raw_tc)
    report = tc.audit_spec(spec_tc)
    assert report["ok"] and report["joint_feasible"]
    rxn_entries = {e["reaction_id"]: e for e in report["reactions"]}
    assert set(rxn_entries) == {"r1", "r2", "r3"}
    for entry in rxn_entries.values():
        assert entry["class"] == "passive" and entry["included_in_loop_closure"] is True
    # Plant a loop-breaking cited reaction edge on the exact same cycle (S -> P -> Q -> S).
    planted_bad = tc.audit_spec(
        spec_tc,
        cited_reactions=[
            {
                "id": "planted_break",
                "stoichiometry": {"S": -1, "P": 1},
                "dG_RT": -0.1,  # True dG_RT = 0.2 - 1.0 = -0.8 -> breaks loop closure!
                "standard_concentration_mM": 1.0,
                "source": "planted_test",
            }
        ],
    )
    assert not planted_bad["ok"] and not planted_bad["joint_feasible"]


# ------------------------------------------------------------------ FR-90 partition refusals


def test_partition_composition_refusals():
    """FR-90: fail-closed boundary for cells.operator.local_species_reactions@1 beside
    cells.operator.isopotential_partition@1. Admits equal-volume symmetric splits (both operator
    orders) with mass_action and cells.species_reaction.ideal_detailed_balance_mass_action@1;
    refuses bridge closure, non-equal volume fractions, asymmetric patch fractions / mismatch
    carriers, FR-89 saturable passive kinetics, michaelis_menten, templates, labels, proton
    buffers, rotors, initially_empty, and all other mask providers."""
    from tests import partition_fixtures as pfx

    # Admitted in both orders (partition -> reactions and reactions -> partition).
    spec_after = parse_spec(pfx.with_reactions(pfx.divided()))
    spec_before = parse_spec(pfx.with_reactions(pfx.divided(), before_partition=True))
    assert [d.law for d in spec_after.model.operators][-2:] == [pfx.PARTITION, LAW]
    assert [d.law for d in spec_before.model.operators][-2:] == [LAW, pfx.PARTITION]

    # 1. Cytoplasmic bridge closure refused in both orders.
    for before in (False, True):
        bridged = pfx.with_reactions(
            pfx.divided(bridge=("linear", 0.001)), before_partition=before
        )
        with pytest.raises(ConfigError, match=re.escape(sr.BRIDGE_LAW)):
            parse_spec(bridged)

    # 2. Non-equal volume fraction refused.
    unequal = pfx.with_reactions(pfx.divided(f=0.6))
    with pytest.raises(ConfigError, match="equal-volume divisions"):
        parse_spec(unequal)

    # 3. Asymmetric patch fractions / mismatch carriers refused.
    asym = pfx.with_reactions(
        pfx.divided(f=0.5, area_fraction=0.6, carriers={"K": 0.5, "M": 0.5})
    )
    with pytest.raises(ConfigError, match="asymmetric patch fractions or mismatch carriers"):
        parse_spec(asym)

    # 4. FR-89 saturable passive kinetics refused.
    fr89_part = pfx.with_reactions(
        pfx.divided(),
        reactions=[
            _fr89_reaction(
                rid="sat",
                sites={"cells": "all"},
                reactants={"A": 1},
                products={"B": 1},
                saturation_mM={"A": 0.5, "B": 0.5},
            )
        ],
        controls=[("sat", None, [(0.0, 1.0)])],
    )
    with pytest.raises(ConfigError, match=re.escape(sr.PASSIVE_SATURABLE_LAW)):
        parse_spec(fr89_part)

    # 5. Michaelis-Menten refused.
    mm_part = pfx.with_reactions(
        pfx.divided(),
        reactions=[rfx.michaelis_menten("mm", {"cells": "all"}, "A", {"B": 1}, 1.0, 0.5)],
        controls=[("mm", None, [(0.0, 1.0)])],
    )
    with pytest.raises(ConfigError, match="michaelis_menten"):
        parse_spec(mm_part)

    # 6. Templates refused.
    templated = pfx.with_reactions(pfx.divided())
    block(templated)["templates"] = [dict(template_id="T", multipliers={"supply": 1.0})]
    with pytest.raises(ConfigError, match="templates are refused beside"):
        parse_spec(templated)

    # 7. initially_empty refused (finite outside node grounded through a standalone cell).
    empty_raw = pfx.with_reactions(
        pfx.divided(),
        reactions=[rfx.mass_action("supply", {"cells": "all"}, {}, {"A": 1}, 0.4)],
        controls=[("supply", None, [(0.0, 1.0)])],
    )
    bath = empty_raw["model"]["extracellular"][0]
    scale = 1.0 / bath["volume_pL"]
    cell_extra = copy.deepcopy(empty_raw["model"]["cells"][0])
    cell_extra["id"] = "cell_extra"
    empty_raw["model"]["cells"].append(cell_extra)
    empty_raw["execution"]["capacity"] += 1
    empty_raw["model"]["extracellular"].append(
        dict(
            id="ecs_empty",
            volume_pL=1.0,
            initial_amount_fmol={
                **{k: v * scale for k, v in bath["initial_amount_fmol"].items()},
                "A": 0.0,
            },
            fixed_charge_equivalent_fmol=bath["fixed_charge_equivalent_fmol"] * scale,
            initial_charge_C=0.0,
            reservoir=False,
            boundary_potential_V=0.0,
        )
    )
    empty_raw["execution"]["extracellular_capacity"] += 1
    for pid, out_id in (("mem_extra_bath", bath["id"]), ("mem_extra_empty", "ecs_empty")):
        patch_tpl = copy.deepcopy(empty_raw["model"]["membranes"][0])
        patch_tpl.update(
            id=pid,
            inside="cell_extra",
            outside=out_id,
            permeability_m_per_s={s["id"]: 0.0 for s in empty_raw["model"]["species"]},
            capacitance_F=1e-12,
            pump=None,
        )
        empty_raw["model"]["membranes"].append(patch_tpl)
        empty_raw["execution"]["membrane_capacity"] += 1
        empty_raw["experiment"]["membrane_controls"].append(
            dict(membrane_id=pid, schedule=[dict(time=0.0, availability=1.0)])
        )
    empty_raw["model"]["initially_empty"] = {"ecs_empty": ["A"]}
    with pytest.raises(ConfigError, match="initially_empty"):
        parse_spec(empty_raw)

    # 8. Arrival labels refused beside partition + reactions.
    labelled = pfx.with_reactions(pfx.divided())
    labelled["model"]["operators"].append(
        dict(
            law=sr.LABELS_LAW,
            species=[dict(id="A", labels=["base", "tag"], initial=[1.0, 0.0])],
        )
    )
    labelled["experiment"]["label_arrivals"] = []
    with pytest.raises(
        ConfigError, match=f"{re.escape(sr.LABELS_LAW)}|closer|cannot run with|arrival labels"
    ):
        parse_spec(labelled)

    # 9. Rapid proton buffer / rapid binding, rotors/transporters, and initially_empty second wall.
    from types import SimpleNamespace

    parsed_ok = parse_spec(pfx.with_reactions(pfx.divided()))
    rxn_decl = next(d for o, d, _ in cs.entries(parsed_ok) if o.LAW_ID == LAW)
    fake_empty = SimpleNamespace(
        model=SimpleNamespace(
            operators=parsed_ok.model.operators,
            initially_empty=(("ecs_empty", ("A",)),),
            kinds=(),
        ),
        experiment=parsed_ok.experiment,
    )
    with pytest.raises(ConfigError, match="initially_empty is refused beside"):
        sr.check_partition_composition(fake_empty, rxn_decl)
    for kind_id in ("cells.kind.rapid_proton_buffer@1", "cells.kind.transporter@1"):
        fake_model = SimpleNamespace(
            operators=parsed_ok.model.operators,
            initially_empty=(),
            kinds=((kind_id, SimpleNamespace()),),
        )
        fake_spec = SimpleNamespace(model=fake_model, experiment=parsed_ok.experiment)
        with pytest.raises(ConfigError, match=re.escape(kind_id)):
            sr.check_partition_composition(fake_spec, rxn_decl)

    # 10. Other mask providers (insertion@2 / lumen@2) remain refused alongside partition.
    cleft_rxn = pfx.with_reactions(pfx.cleft_divided())
    with pytest.raises(ConfigError, match="reads outside_active as declared"):
        parse_spec(cleft_rxn)


# ------------------------------------------------------------------ FR-89 witnesses & modifiers


def _fr89_mod_world(
    *,
    reactions=None,
    collective_teams=None,
    workload_classes=None,
    motor_shaft_count=None,
    extra_species=("P", "E", "R", "A0", "A1", "C0", "P0", "P1"),
    mu_map=None,
):
    mu = dict(S=1.0, P=-0.5, E=0.0, R=0.0, A0=0.0, A1=0.0, C0=0.0, P0=0.0, P1=0.0)
    if mu_map:
        mu.update(mu_map)
    listed = [rfx.species("S", moieties={"m": 1}, mu=mu["S"])] + [
        rfx.species(s, moieties={"m": 1} if s == "P" else {f"k_{s}": 1}, mu=mu.get(s, 0.0))
        for s in extra_species
    ]
    rxns = (
        [
            _fr89_reaction(
                rid="rev_mod",
                reactants={"S": 1},
                products={"P": 1},
                saturation_mM={"S": 0.5, "P": 0.5},
            )
        ]
        if reactions is None
        else reactions
    )
    raw = _fr89_base_world(extra_species=extra_species, species=listed, reactions=rxns)
    op_block = block(raw)
    if collective_teams is not None:
        op_block["collective_teams"] = collective_teams
    if workload_classes is not None:
        op_block["workload_classes"] = workload_classes
    if motor_shaft_count is not None:
        op_block["motor_shaft_count"] = motor_shaft_count
    return raw


def _sample_team_ensemble(eid="ens_0"):
    return {
        "id": eid,
        "team_gain": 2.0,
        "mixture": [[0.8, 0.2], [0.2, 0.8]],
        "teams": [
            {
                "id": "team_0",
                "abundance": 0.6,
                "rest_logit": -0.5,
                "site_logit": 1.5,
                "setpoint": 0.5,
                "total_scale_mM": 1.0,
                "species_weights": {"A0": 1.0},
            },
            {
                "id": "team_1",
                "abundance": 0.4,
                "rest_logit": -0.5,
                "site_logit": 1.5,
                "setpoint": 0.5,
                "total_scale_mM": 1.0,
                "species_weights": {"A1": 1.0},
            },
        ],
    }


def _valid_2step_witness():
    # Lumped S -> P has dG_RT = mu_P - mu_S = -0.5 - 1.0 = -1.5.
    return {
        "max_elementary_molecularity": 4,
        "intermediates": ["I0"],
        "steps": [
            {
                "id": "s1",
                "reactants": {"S": 1},
                "products": {"I0": 1},
                "standard_delta_g_RT": -0.6,
            },
            {
                "id": "s2",
                "reactants": {"I0": 1},
                "products": {"P": 1},
                "standard_delta_g_RT": -0.9,
            },
        ],
    }


@pytest.mark.parametrize(
    ("label", "builder", "pattern"),
    [
        # Lumped elementary witness refusals.
        (
            "witness_empty_list",
            lambda: _fr89_mod_world(
                reactions=[{**_fr89_reaction(), "lumped_elementary_witness": []}]
            ),
            "empty witness refused",
        ),
        (
            "witness_empty_dict_steps",
            lambda: _fr89_mod_world(
                reactions=[{**_fr89_reaction(), "lumped_elementary_witness": {"steps": []}}]
            ),
            "empty witness refused",
        ),
        (
            "witness_stoich_mismatch",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 2},
                                    "products": {"P": 2},
                                    "standard_delta_g_RT": -1.5,
                                }
                            ]
                        },
                    }
                ]
            ),
            "net stoichiometry",
        ),
        (
            "witness_uncancelled_intermediate",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "intermediates": ["I0"],
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 1},
                                    "products": {"I0": 2},
                                    "standard_delta_g_RT": -0.6,
                                },
                                {
                                    "id": "s2",
                                    "reactants": {"I0": 1},
                                    "products": {"P": 1},
                                    "standard_delta_g_RT": -0.9,
                                },
                            ],
                        },
                    }
                ]
            ),
            "net stoichiometry",
        ),
        (
            "witness_dg_mismatch",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 1},
                                    "products": {"P": 1},
                                    "standard_delta_g_RT": -1.49,
                                }
                            ]
                        },
                    }
                ]
            ),
            "thermodynamic sum",
        ),
        (
            "witness_keq_mismatch",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 1},
                                    "products": {"P": 1},
                                    "equilibrium_constant": 1.0,
                                }
                            ]
                        },
                    }
                ]
            ),
            "thermodynamic sum",
        ),
        (
            "witness_keq_non_positive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 1},
                                    "products": {"P": 1},
                                    "equilibrium_constant": 0.0,
                                }
                            ]
                        },
                    }
                ]
            ),
            "must be > 0",
        ),
        (
            "witness_both_thermo_keys",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 1},
                                    "products": {"P": 1},
                                    "standard_delta_g_RT": -1.5,
                                    "equilibrium_constant": 4.48,
                                }
                            ]
                        },
                    }
                ]
            ),
            "exactly one of standard_delta_g_RT or equilibrium_constant",
        ),
        (
            "witness_non_positive_count",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 0},
                                    "products": {"P": 1},
                                    "standard_delta_g_RT": -1.5,
                                }
                            ]
                        },
                    }
                ]
            ),
            "positive integer counts",
        ),
        (
            "witness_bool_count",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": True},
                                    "products": {"P": 1},
                                    "standard_delta_g_RT": -1.5,
                                }
                            ]
                        },
                    }
                ]
            ),
            "positive integer counts",
        ),
        (
            "witness_exceeds_elem_mol_bound",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(reactants={"S": 5}, products={"P": 5}, saturation_mM={}),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 5},
                                    "products": {"P": 5},
                                    "standard_delta_g_RT": -7.5,
                                }
                            ]
                        },
                    }
                ]
            ),
            "exceeds elementary molecularity bound 4",
        ),
        (
            "witness_bound_above_6",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "max_elementary_molecularity": 7,
                            "steps": _valid_2step_witness()["steps"],
                            "intermediates": ["I0"],
                        },
                    }
                ]
            ),
            r"must be an integer in \[1, 6\]",
        ),
        (
            "witness_unknown_species",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "steps": [
                                {
                                    "id": "s1",
                                    "reactants": {"S": 1},
                                    "products": {"GHOST": 1},
                                    "standard_delta_g_RT": -0.6,
                                },
                                {
                                    "id": "s2",
                                    "reactants": {"GHOST": 1},
                                    "products": {"P": 1},
                                    "standard_delta_g_RT": -0.9,
                                },
                            ]
                        },
                    }
                ]
            ),
            "unknown species 'GHOST'",
        ),
        (
            "witness_on_legacy_passive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **rfx.passive("p1", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0),
                        "lumped_elementary_witness": _valid_2step_witness(),
                    }
                ]
            ),
            "lumped_elementary_witness is admitted on",
        ),
        # Constitutive modifier refusals.
        (
            "modifiers_on_legacy_passive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **rfx.passive("p1", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "R",
                                "reference_mM": 1.0,
                                "exponent": 1,
                            }
                        ],
                    }
                ]
            ),
            "constitutive modifiers are admitted on",
        ),
        (
            "modifier_unknown_kind",
            lambda: _fr89_mod_world(
                reactions=[{**_fr89_reaction(), "modifiers": [{"kind": "mystery"}]}]
            ),
            "modifier kind must be one of",
        ),
        (
            "top_level_teams_without_extended_rxn",
            lambda: _fr89_mod_world(
                reactions=[rfx.passive("p1", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0)],
                collective_teams=[_sample_team_ensemble()],
            ),
            "require at least one",
        ),
        # collective_team_activity refusals.
        (
            "ct_abundances_not_one",
            lambda: _fr89_mod_world(
                collective_teams=[
                    {
                        **_sample_team_ensemble(),
                        "teams": [
                            {**_sample_team_ensemble()["teams"][0], "abundance": 0.5},
                            {**_sample_team_ensemble()["teams"][1], "abundance": 0.3},
                        ],
                    }
                ]
            ),
            "abundances must sum to 1.0",
        ),
        (
            "ct_bad_mixture_shape",
            lambda: _fr89_mod_world(
                collective_teams=[{**_sample_team_ensemble(), "mixture": [[1.0]]}]
            ),
            "2x2 matrix",
        ),
        (
            "ct_unknown_weight_species",
            lambda: _fr89_mod_world(
                collective_teams=[
                    {
                        **_sample_team_ensemble(),
                        "teams": [
                            {
                                **_sample_team_ensemble()["teams"][0],
                                "species_weights": {"NO_SP": 1.0},
                            },
                            _sample_team_ensemble()["teams"][1],
                        ],
                    }
                ]
            ),
            "unknown species 'NO_SP'",
        ),
        (
            "ct_unknown_channel",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "channel": "team_missing",
                                "mode": "active",
                            }
                        ],
                    }
                ],
            ),
            "unknown team channel 'team_missing'",
        ),
        (
            "ct_weighted_zero_sum",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "mode": "weighted",
                                "weights": {"team_0": 0.0, "team_1": 0.0},
                            }
                        ],
                    }
                ],
            ),
            "weights must sum to > 0",
        ),
        (
            "ct_dup_inline_team_across_reactions",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(rid="r_a"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {
                                    **_sample_team_ensemble(),
                                    "id": "ens_a",
                                    "mean_channel": "mean_a",
                                },
                            }
                        ],
                    },
                    {
                        **_fr89_reaction(rid="r_b"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {
                                    **_sample_team_ensemble(),
                                    "id": "ens_b",
                                    "mean_channel": "mean_b",
                                },
                            }
                        ],
                    },
                ]
            ),
            "duplicate team activity channel id 'team_0'",
        ),
        (
            "ct_dup_inline_mean_channel_across_reactions",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(rid="r_a"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {
                                    **_sample_team_ensemble(),
                                    "id": "ens_a",
                                    "mean_channel": "shared_mean",
                                    "teams": [
                                        {**_sample_team_ensemble()["teams"][0], "id": "ta0"},
                                        {**_sample_team_ensemble()["teams"][1], "id": "ta1"},
                                    ],
                                },
                            }
                        ],
                    },
                    {
                        **_fr89_reaction(rid="r_b"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {
                                    **_sample_team_ensemble(),
                                    "id": "ens_b",
                                    "mean_channel": "shared_mean",
                                    "teams": [
                                        {**_sample_team_ensemble()["teams"][0], "id": "tb0"},
                                        {**_sample_team_ensemble()["teams"][1], "id": "tb1"},
                                    ],
                                },
                            }
                        ],
                    },
                ]
            ),
            "duplicate team activity channel id 'shared_mean'",
        ),
        (
            "ct_inline_team_collides_with_top_level",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(rid="r_a"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {
                                    **_sample_team_ensemble(),
                                    "id": "ens_inl",
                                    "mean_channel": "mean_inl",
                                },
                            }
                        ],
                    }
                ],
            ),
            "duplicate team activity channel id 'team_0'",
        ),
        (
            "ct_inline_channel_not_visible_to_other_reaction",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(rid="r_a"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {**_sample_team_ensemble(), "id": "ens_priv"},
                            }
                        ],
                    },
                    {
                        **_fr89_reaction(rid="r_b"),
                        "modifiers": [
                            {
                                "kind": "rational_activity_factor",
                                "channel": "team_0",
                                "half_saturation": 0.3,
                                "reference_activity": 0.5,
                            }
                        ],
                    },
                ]
            ),
            "unknown team channel 'team_0'",
        ),
        (
            "ct_conflicting_signal_default_value",
            lambda: _fr89_mod_world(
                collective_teams=[
                    {
                        **_sample_team_ensemble(),
                        "logit_shifts": [
                            {
                                "kind": "external_signal",
                                "signal_id": "sig_x",
                                "gain": 1.0,
                                "default_value": 0.1,
                            },
                            {
                                "kind": "external_signal",
                                "signal_id": "sig_x",
                                "gain": 0.5,
                                "default_value": 0.2,
                            },
                        ],
                    }
                ]
            ),
            "conflicting default values for signal_id 'sig_x'",
        ),
        (
            "ct_conflicting_pmf_default_across_inline",
            lambda: _fr89_mod_world(
                collective_teams=[
                    {
                        **_sample_team_ensemble(),
                        "shared_shifts": [
                            {
                                "kind": "pmf_logistic",
                                "gain": 1.0,
                                "reference_mV": -140.0,
                                "scale_mV": 26.7,
                                "signal_id": "pmf_mV",
                                "default_pmf_mV": -150.0,
                            }
                        ],
                    }
                ],
                reactions=[
                    {
                        **_fr89_reaction(rid="r_inl"),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": {
                                    "id": "ens_pmf2",
                                    "mixture": [[1.0]],
                                    "teams": [
                                        {
                                            **_sample_team_ensemble()["teams"][0],
                                            "id": "team_pmf2",
                                            "abundance": 1.0,
                                        }
                                    ],
                                    "shared_shifts": [
                                        {
                                            "kind": "pmf_tanh",
                                            "gain": 0.5,
                                            "reference_mV": -140.0,
                                            "scale_mV": 30.0,
                                            "signal_id": "pmf_mV",
                                            "default_pmf_mV": -135.0,
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                ],
            ),
            "conflicting default values for signal_id 'pmf_mV'",
        ),
        # workload_competition refusals.
        (
            "wc_budget_non_positive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "workload_competition",
                                "budget": 0.0,
                                "half": 1.0,
                                "terms": [{"species": "A0", "demand": 1.0}],
                            }
                        ],
                    }
                ]
            ),
            "budget must be > 0",
        ),
        (
            "wc_half_non_positive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "workload_competition",
                                "budget": 1.0,
                                "half": -0.5,
                                "terms": [{"species": "A0", "demand": 1.0}],
                            }
                        ],
                    }
                ]
            ),
            "half must be > 0",
        ),
        (
            "wc_negative_demand",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "workload_competition",
                                "budget": 1.0,
                                "half": 1.0,
                                "terms": [{"species": "A0", "demand": -0.1}],
                            }
                        ],
                    }
                ]
            ),
            "demand for 'A0' must be >= 0",
        ),
        (
            "wc_unknown_species",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "workload_competition",
                                "budget": 1.0,
                                "half": 1.0,
                                "terms": [{"species": "MISSING", "demand": 1.0}],
                            }
                        ],
                    }
                ]
            ),
            "unknown species 'MISSING'",
        ),
        (
            "wc_unknown_cofactor",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "workload_competition",
                                "budget": 1.0,
                                "half": 1.0,
                                "terms": [
                                    {"species": "A0", "demand": 1.0, "cofactor": "NO_COF"}
                                ],
                            }
                        ],
                    }
                ]
            ),
            "unknown cofactor species 'NO_COF'",
        ),
        (
            "wc_unknown_class_id",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {"kind": "workload_competition", "class_id": "missing_cls"}
                        ],
                    }
                ]
            ),
            "unknown workload class 'missing_cls'",
        ),
        # rational_activity_factor refusals.
        (
            "ra_k_non_positive",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "rational_activity_factor",
                                "channel": "team_0",
                                "half_saturation": 0.0,
                                "reference_activity": 0.5,
                            }
                        ],
                    }
                ],
            ),
            "half_saturation must be > 0",
        ),
        (
            "ra_aref_above_1",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "rational_activity_factor",
                                "channel": "team_0",
                                "half_saturation": 0.2,
                                "reference_activity": 1.1,
                            }
                        ],
                    }
                ],
            ),
            r"reference_activity must lie in \[0, 1\]",
        ),
        (
            "ra_aref_negative",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "rational_activity_factor",
                                "channel": "team_0",
                                "half_saturation": 0.2,
                                "reference_activity": -0.05,
                            }
                        ],
                    }
                ],
            ),
            "must be >= 0",
        ),
        (
            "ra_unknown_channel",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "rational_activity_factor",
                                "channel": "ghost_team",
                                "half_saturation": 0.2,
                                "reference_activity": 0.5,
                            }
                        ],
                    }
                ],
            ),
            "unknown team channel 'ghost_team'",
        ),
        # power_binding refusals.
        (
            "pb_xref_non_positive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "R",
                                "reference_mM": 0.0,
                                "exponent": 2,
                            }
                        ],
                    }
                ]
            ),
            "reference_mM must be > 0",
        ),
        (
            "pb_exponent_zero",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "R",
                                "reference_mM": 1.0,
                                "exponent": 0,
                            }
                        ],
                    }
                ]
            ),
            "positive integer >= 1",
        ),
        (
            "pb_exponent_float",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "R",
                                "reference_mM": 1.0,
                                "exponent": 1.5,
                            }
                        ],
                    }
                ]
            ),
            "positive integer >= 1",
        ),
        (
            "pb_exponent_bool",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "R",
                                "reference_mM": 1.0,
                                "exponent": True,
                            }
                        ],
                    }
                ]
            ),
            "positive integer >= 1",
        ),
        (
            "pb_unknown_species",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "GHOST",
                                "reference_mM": 1.0,
                                "exponent": 2,
                            }
                        ],
                    }
                ]
            ),
            "unknown species 'GHOST'",
        ),
        # discrete_motor_gate refusals.
        (
            "mg_negative_shaft",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {"kind": "discrete_motor_gate", "shaft": -1, "cw_access": 0.5}
                        ],
                    }
                ]
            ),
            "non-negative integer",
        ),
        (
            "mg_shaft_out_of_range",
            lambda: _fr89_mod_world(
                motor_shaft_count=3,
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {"kind": "discrete_motor_gate", "shaft": 3, "cw_access": 0.5}
                        ],
                    }
                ],
            ),
            "out of range for motor_shaft_count=3",
        ),
        (
            "mg_cw_access_above_1",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {"kind": "discrete_motor_gate", "shaft": 0, "cw_access": 1.2}
                        ],
                    }
                ]
            ),
            r"cw_access must lie in \[0, 1\]",
        ),
        (
            "mg_release_fraction_negative",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "discrete_motor_gate",
                                "shaft": 0,
                                "mode": "release",
                                "release_fraction": -0.1,
                            }
                        ],
                    }
                ]
            ),
            "must be >= 0",
        ),
        (
            "mg_conflicting_default_cw",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "discrete_motor_gate",
                                "shaft": 0,
                                "cw_access": 0.5,
                                "default_cw": 1,
                            },
                            {
                                "kind": "discrete_motor_gate",
                                "shaft": 0,
                                "mode": "retain",
                                "release_fraction": 0.2,
                                "default_cw": 0,
                            },
                        ],
                    }
                ]
            ),
            "conflicting default_cw",
        ),
        # precursor_renewal refusals.
        (
            "pr_empty_precursors",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [{"kind": "precursor_renewal", "precursors": []}],
                    }
                ]
            ),
            "non-empty precursors list",
        ),
        (
            "pr_k_non_positive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "precursor_renewal",
                                "precursors": [
                                    {
                                        "species": "P0",
                                        "scale_mM": 2.0,
                                        "half_saturation_mM": 0.0,
                                        "exponent": 4,
                                    }
                                ],
                            }
                        ],
                    }
                ]
            ),
            "half_saturation_mM must be > 0",
        ),
        (
            "pr_exponent_non_positive",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "precursor_renewal",
                                "precursors": [
                                    {
                                        "species": "P0",
                                        "scale_mM": 2.0,
                                        "half_saturation_mM": 1.0,
                                        "exponent": 0.0,
                                    }
                                ],
                            }
                        ],
                    }
                ]
            ),
            "exponent must be > 0",
        ),
        (
            "pr_unknown_species",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "precursor_renewal",
                                "precursors": [
                                    {
                                        "species": "GHOST_P",
                                        "scale_mM": 2.0,
                                        "half_saturation_mM": 1.0,
                                        "exponent": 1,
                                    }
                                ],
                            }
                        ],
                    }
                ]
            ),
            "unknown species 'GHOST_P'",
        ),
        # Addendum 2.2: strict unknown-key / unknown-type / zero-silent-drop refusals across every
        # modifier, team ensemble, workload class, witness, and top-level operator block.
        (
            "strict_mod_type_instead_of_kind",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "type": "power_binding",
                                "species": "R",
                                "reference_mM": 1.0,
                                "exponent": 1,
                            }
                        ],
                    }
                ]
            ),
            "modifier kind must be one of",
        ),
        (
            "strict_mod_extra_tag_ct",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "channel": "team_0",
                                "tag": "extra",
                            }
                        ],
                    }
                ],
            ),
            "unknown=.*tag",
        ),
        (
            "strict_mod_null_channel_ct",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "collective_team_activity",
                                "ensemble": _sample_team_ensemble(),
                                "channel": None,
                            }
                        ],
                    }
                ]
            ),
            "unknown team channel None",
        ),
        (
            "strict_mod_extra_key_wc_class",
            lambda: _fr89_mod_world(
                workload_classes=[
                    {
                        "id": "wc_0",
                        "budget": 1.0,
                        "half": 0.5,
                        "terms": [{"species": "A0", "demand": 1.0}],
                    }
                ],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {"kind": "workload_competition", "class_id": "wc_0", "budget": 2.0}
                        ],
                    }
                ],
            ),
            "unknown=.*budget",
        ),
        (
            "strict_mod_extra_key_wc_inline",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "workload_competition",
                                "budget": 1.0,
                                "half": 0.5,
                                "terms": [{"species": "A0", "demand": 1.0}],
                                "extra_tag": 1,
                            }
                        ],
                    }
                ]
            ),
            "unknown=.*extra_tag",
        ),
        (
            "strict_mod_extra_key_ra",
            lambda: _fr89_mod_world(
                collective_teams=[_sample_team_ensemble()],
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "rational_activity_factor",
                                "channel": "team_0",
                                "half_saturation": 0.2,
                                "reference_activity": 0.5,
                                "misspelled": 1,
                            }
                        ],
                    }
                ],
            ),
            "unknown=.*misspelled",
        ),
        (
            "strict_mod_extra_key_pb",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "power_binding",
                                "species": "R",
                                "reference_mM": 1.0,
                                "exponent": 2,
                                "extra": True,
                            }
                        ],
                    }
                ]
            ),
            "unknown=.*extra",
        ),
        (
            "strict_mod_extra_key_mg",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "discrete_motor_gate",
                                "shaft": 0,
                                "cw_access": 0.5,
                                "unknown_gate_opt": 0.1,
                            }
                        ],
                    }
                ]
            ),
            "unknown=.*unknown_gate_opt",
        ),
        (
            "strict_mod_extra_key_pr",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "modifiers": [
                            {
                                "kind": "precursor_renewal",
                                "precursors": [
                                    {
                                        "species": "P0",
                                        "scale_mM": 2.0,
                                        "half_saturation_mM": 1.0,
                                        "exponent": 1,
                                        "typo": 0,
                                    }
                                ],
                            }
                        ],
                    }
                ]
            ),
            "unknown=.*typo",
        ),
        (
            "strict_ensemble_extra_key_and_null_mean",
            lambda: _fr89_mod_world(
                collective_teams=[{**_sample_team_ensemble(), "extra_ens": 1}]
            ),
            "unknown=.*extra_ens",
        ),
        (
            "strict_ensemble_null_mean_channel",
            lambda: _fr89_mod_world(
                collective_teams=[{**_sample_team_ensemble(), "mean_channel": None}]
            ),
            "IDs require nonempty ASCII",
        ),
        (
            "strict_team_shift_unknown_kind",
            lambda: _fr89_mod_world(
                collective_teams=[
                    {
                        **_sample_team_ensemble(),
                        "shared_shifts": [{"kind": "mystery_shift", "gain": 1.0}],
                    }
                ]
            ),
            "shift kind must be one of",
        ),
        (
            "strict_workload_class_extra_key",
            lambda: _fr89_mod_world(
                workload_classes=[
                    {
                        "id": "wc_0",
                        "budget": 1.0,
                        "half": 0.5,
                        "terms": [{"species": "A0", "demand": 1.0, "extra_t": 1}],
                    }
                ]
            ),
            "unknown=.*extra_t",
        ),
        (
            "strict_witness_extra_key_outer",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            **_valid_2step_witness(),
                            "unused_note": "drop_me",
                        },
                    }
                ]
            ),
            "unknown=.*unused_note",
        ),
        (
            "strict_witness_extra_key_step",
            lambda: _fr89_mod_world(
                reactions=[
                    {
                        **_fr89_reaction(),
                        "lumped_elementary_witness": {
                            "intermediates": ["I0"],
                            "steps": [
                                {
                                    **_valid_2step_witness()["steps"][0],
                                    "tag": "bad",
                                },
                                _valid_2step_witness()["steps"][1],
                            ],
                        },
                    }
                ]
            ),
            "unknown=.*tag",
        ),
        (
            "strict_top_level_extra_key",
            lambda: (
                lambda r: (
                    r["model"]["operators"][0].update(unknown_modifier_pool=[]),
                    r,
                )[1]
            )(_fr89_mod_world()),
            "unknown=.*unknown_modifier_pool",
        ),
    ],
)
def test_fr89_witness_and_modifier_refusals_fail_closed(label, builder, pattern):
    with pytest.raises(ConfigError, match=pattern):
        parse_spec(builder())


def test_fr89_mol16_witness_all_modifiers_round_trip_and_wegscheider():
    """Molecularity 16, valid lumped_elementary_witness, and all 6 constitutive modifiers
    round-trip cleanly via to_dict and preserve FR-68 exact Wegscheider cycle closure."""
    from cells.registry import thermodynamic_consistency as tc

    raw = _fr89_mod_world(
        collective_teams=[_sample_team_ensemble()],
        workload_classes=[
            {
                "id": "wc_shared",
                "budget": 2.0,
                "half": 0.5,
                "terms": [{"species": "A0", "demand": 1.2, "cofactor": "C0"}],
            }
        ],
        motor_shaft_count=2,
        reactions=[
            {
                **_fr89_reaction(
                    rid="r_all6",
                    reactants={"S": 1},
                    products={"P": 1},
                    saturation_mM={"S": 0.5, "P": 0.5},
                ),
                "lumped_elementary_witness": _valid_2step_witness(),
                "modifiers": [
                    {"kind": "collective_team_activity", "channel": "team_0", "mode": "inactive"},
                    {"kind": "workload_competition", "class_id": "wc_shared"},
                    {
                        "kind": "rational_activity_factor",
                        "channel": "team_0",
                        "mode": "inactive",
                        "half_saturation": 0.3,
                        "reference_activity": 0.6,
                    },
                    {"kind": "power_binding", "species": "R", "reference_mM": 0.5, "exponent": 3},
                    {
                        "kind": "discrete_motor_gate",
                        "shaft": 1,
                        "mode": "cw_access",
                        "cw_access": 0.25,
                        "release_fraction": 0.1,
                        "default_cw": 1,
                    },
                    {
                        "kind": "precursor_renewal",
                        "precursors": [
                            {
                                "species": "P0",
                                "scale_mM": 1.5,
                                "half_saturation_mM": 0.5,
                                "exponent": 4,
                            },
                            {
                                "species": "P1",
                                "scale_mM": 1.2,
                                "half_saturation_mM": 0.4,
                                "exponent": 1,
                            },
                        ],
                    },
                ],
            },
            _fr89_reaction(
                rid="r_mol16",
                reactants={"S": 16},
                products={"P": 16},
                saturation_mM={},
            ),
        ],
    )
    spec = parse_spec(raw)
    assert parse_spec(cs.to_dict(spec)) == spec
    decl = spec.model.operators[0]
    p_info = sr.parameters(decl.reactions[0])
    assert len(p_info["modifiers"]) == 6
    assert p_info["lumped_elementary_witness"]["max_elementary_molecularity"] == 4
    # FR-68 exact rational Wegscheider cycle audit passes cleanly with neutral modifiers.
    report = tc.audit_spec(spec)
    assert report["ok"] and report["joint_feasible"]

    # D582 #4b + D586 2nd-order JAX AD across all @jax.custom_jvp subnormal helpers (batched
    # low-exp 2^-980 & subnormal 0.5*t/0.75*t, subnormal _mul Hessian, masked 2nd-order Hessian,
    # >= 2^1022 / 5e307 FTZ-safe quotients, huge 1e250 tangents on low-exp _div, D586
    # divided_potential DAZ/FTZ slopes + 4-mode curvatures + near-empty withdrawal, plus full
    # 5 ms collective-team A -> B 1st- and 2nd-order AD across all 7 observables).
    import math
    from collections import namedtuple
    from decimal import Decimal, localcontext
    from types import SimpleNamespace

    import jax
    import jax.numpy as jnp
    import numpy as np

    t_min = math.ldexp(1.0, -1022)
    c_lo2 = math.ldexp(1.0, -980)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    r_si_dec = Decimal("6.02214076e23") * Decimal("1.380649e-23")
    rt_dec = Decimal("1e-3") * r_si_dec * Decimal("310")
    dp_rt = float(rt_dec)
    std_j = jnp.array([10.0], dtype=jnp.float64)
    std_j2 = jnp.array([10.0, 10.0], dtype=jnp.float64)

    def _helpers_2nd(t_v):
        x_v = 2.0 * t_v
        y_v = -3.0 * t_v
        a_lo = t_v * c_lo2
        b_lo = (1.0 + t_v) * c_lo2
        (sc_x,) = sr._scale_f64_256_vals((x_v,), xp=jnp)
        unsc_b = sr._unscale_f64_pow2(sc_x, jnp.uint64(256), xp=jnp, _barrier_in=True)
        unsc_nb = sr._unscale_f64_pow2(sc_x, jnp.uint64(256), xp=jnp, _barrier_in=False)
        a_sub = sr._add_subnormal_zero_safe(0.5 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        b_sub = sr._add_subnormal_zero_safe(0.75 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        div_pair = sr._div_subnormal_safe(
            jnp.array([a_lo, a_sub]), jnp.array([b_lo, b_sub]), xp=jnp
        )
        log_pair = sr._log_pos_subnormal_safe(jnp.array([b_lo, b_sub]), xp=jnp)
        dp_pair = sr.divided_potential(
            jnp.array([[b_lo], [b_sub]]),
            jnp.array([[a_lo], [a_sub]]),
            DpNet(jnp.array([2.0]), dp_rt, std_j2),
            xp=jnp,
            subnormal_safe=True,
        )[:, 0]
        ce_pair = sr._chemical_energy_subnormal_safe(
            jnp.array([[t_v], [b_sub]]),
            jnp.array([[0.25 * t_v], [a_sub]]),
            jnp.array([2.0]),
            310.0,
            std_j2,
            xp=jnp,
        )
        return jnp.array(
            [
                sr._add_subnormal_zero_safe(x_v, 1.0, xp=jnp) ** 2,
                sc_x**2 * math.ldexp(1.0, -512),
                unsc_b**2,
                unsc_nb**2,
                sr._abs_subnormal_safe(y_v, xp=jnp) ** 2,
                sr._pos_part_subnormal_safe(x_v, xp=jnp) ** 2,
                sr._neg_part_subnormal_safe(y_v, xp=jnp) ** 2,
                sr._mul_subnormal_safe(x_v, y_v, xp=jnp) ** 2,
                div_pair[0],
                div_pair[0] ** 2,
                log_pair[0],
                dp_pair[0],
                ce_pair[0][0, 0] ** 2,
                ce_pair[1][0, 0] ** 2,
                div_pair[1],
                div_pair[1] ** 2,
                log_pair[1],
                ce_pair[0][1, 0] * math.ldexp(1.0, 1000),
                ce_pair[1][1, 0] * math.ldexp(1.0, 1000),
                dp_pair[1],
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

    mask_ce2 = jnp.array([[True, False]])

    def _masked_ce_dp_sq(x_m):
        n_m, dn_m = x_m[:, 0:1].T, x_m[:, 1:2].T
        v_m = jnp.array([2.0, 0.0])
        c_m, m_m, s_m = sr._chemical_energy_subnormal_safe(
            n_m, dn_m, v_m, 310.0, std_j, xp=jnp
        )
        dp_m = sr.divided_potential(
            n_m, dn_m, DpNet(v_m, dp_rt, std_j), xp=jnp, subnormal_safe=True
        )
        return jnp.sum(
            jnp.where(mask_ce2, c_m, 0.0) ** 2
            + jnp.where(mask_ce2, m_m, 0.0) ** 2
            + jnp.where(mask_ce2, s_m, 0.0) ** 2
            + jnp.where(mask_ce2, dp_m, 0.0) ** 2
        )

    def _dp_scalar(n_v, dn_v, vol_v, rt_v, std_v):
        return sr.divided_potential(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            DpNet(jnp.array([vol_v]), rt_v, jnp.array([std_v])),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    def _ce_5e307(n_v, dn_v, vol_v, temp_v):
        return sr._chemical_energy_subnormal_safe(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            jnp.array([vol_v]),
            temp_v,
            std_j,
            xp=jnp,
        )[0][0, 0]

    h2_ff, h2_ref, div_huge_j = jax.jit(
        lambda t1: (
            jax.jacfwd(jax.jacfwd(_helpers_2nd))(t1),
            jax.jacfwd(jax.jacfwd(_helpers_2nd_ref))(t1),
            jax.jvp(
                lambda x, y: sr._div_subnormal_safe(x, y, xp=jnp),
                (
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                ),
                (jnp.array([1e250, 1e250]), jnp.array([1e250, 1e250])),
            )[1],
        )
    )(jnp.float64(1.0))
    _h2_rr_fn = jax.jit(
        lambda t1, w: jax.grad(jax.grad(lambda t: jnp.dot(w, _helpers_2nd(t))))(t1)
    )
    eyes_20 = jnp.eye(20, dtype=jnp.float64)
    h2_rr = np.array([float(_h2_rr_fn(jnp.float64(1.0), eyes_20[k])) for k in range(20)])
    hmul_sub, h_ce_mask = jax.jit(
        lambda xm: (
            jax.hessian(lambda p_m: sr._mul_subnormal_safe(p_m[0], p_m[1], xp=jnp))(
                jnp.array([0.5 * t_min, 0.25 * t_min])
            ),
            jax.hessian(_masked_ce_dp_sq)(xm),
        )
    )(jnp.array([[1.5, 0.3], [0.0, math.nan]]))
    dp5_f, dp5_r, dp5_ff2, dp5_rr2, cev5_f, cev5_r, cet5_f, cet5_r, cet5_ff2 = jax.jit(
        lambda: (
            jax.jacfwd(_dp_scalar, argnums=(1, 3))(
                jnp.float64(1.0),
                jnp.float64(5e307),
                jnp.float64(1.0),
                jnp.float64(dp_rt),
                jnp.float64(10.0),
            ),
            jax.jacrev(_dp_scalar, argnums=(1, 3))(
                jnp.float64(1.0),
                jnp.float64(5e307),
                jnp.float64(1.0),
                jnp.float64(dp_rt),
                jnp.float64(10.0),
            ),
            jax.jacfwd(jax.jacfwd(lambda t: _dp_scalar(1.0, t * 5e307, 1.0, dp_rt, 10.0)))(
                jnp.float64(1.0)
            ),
            jax.jacrev(jax.jacrev(lambda t: _dp_scalar(1.0, t * 5e307, 1.0, dp_rt, 10.0)))(
                jnp.float64(1.0)
            ),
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
    exp_dp5_drt = math.log1p(5e307) - 1.0
    assert math.isclose(float(dp5_f[1]), exp_dp5_drt, rel_tol=1e-13)
    assert math.isclose(float(dp5_r[1]), exp_dp5_drt, rel_tol=1e-13)
    assert math.isclose(float(dp5_f[0]), dp_rt / 5e307, rel_tol=1e-13)
    assert math.isclose(float(dp5_r[0]), dp_rt / 5e307, rel_tol=1e-13)
    assert math.isclose(float(dp5_ff2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(dp5_rr2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(cev5_f), -dp_rt, rel_tol=1e-13)
    assert math.isclose(float(cev5_r), -dp_rt, rel_tol=1e-13)
    exp_cet5 = 1e-3 * float(r_si_dec) * 1e-300 * (
        math.log(0.5) - 1.0 + (1.0 + 1e-300) * math.log1p(1e-300) / 1e-300
    )
    assert math.isclose(float(cet5_f), exp_cet5, rel_tol=1e-12)
    assert math.isclose(float(cet5_r), exp_cet5, rel_tol=1e-12)
    assert float(cet5_ff2) == 0.0
    assert np.all(np.asarray(div_huge_j) == 0.0)
    h2_ff, h2_ref = np.asarray(h2_ff), np.asarray(h2_ref)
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
    assert np.allclose(h2_ff[:19], h2_exp, rtol=1e-12, atol=1e-12)
    assert math.isfinite(float(h2_ff[19])) and float(h2_ff[19]) < -5.0
    assert np.allclose(np.asarray(hmul_sub), [[0.0, 1.0], [1.0, 0.0]], atol=1e-14, rtol=0.0)
    h_ce_mask = np.asarray(h_ce_mask)
    assert np.all(np.isfinite(h_ce_mask))
    assert np.all(h_ce_mask[1] == 0.0) and np.all(h_ce_mask[:, :, 1, :] == 0.0)

    # D586 divided_potential DAZ/FTZ fixed-increment slopes, 4-mode curvatures (ff/fr/rf/rr),
    # near-empty withdrawal Sterbenz accuracy, and overflowing dn/n^2 guard in one vmapped JIT.
    dp_dn_edge = math.ldexp(dp_rt, 1022)
    dp_cases = [
        ("large_control", 1.0, 5e307, 1.0, 10.0, True),
        ("last_normal_factor", 1.0, dp_dn_edge, 1.0, 10.0, True),
        ("next_increment", 1.0, math.nextafter(dp_dn_edge, math.inf), 1.0, 10.0, False),
        ("large_increment", 1.0, math.ldexp(1.5, 1023), 1.0, 10.0, False),
        ("overflowing_ratio", 0.5, math.ldexp(1.5, 1023), 1.0, 10.0, True),
        ("small_start", math.ldexp(1.0, -1000), math.ldexp(1.5, 1023), 1.0, 10.0, True),
        (
            "same_conc_1018",
            math.ldexp(1.0, 1018),
            math.ldexp(1.5, 1023),
            math.ldexp(1.0, 1022),
            0.0,
            False,
        ),
        ("near_empty", 1.5, -1.5 + math.ldexp(1.0, -52), 1.0, 0.0, True),
        ("boundary_neg_half", 1.5, -0.75, 1.0, 0.0, True),
        ("huge_ratio_finite_hnn", math.ldexp(1.0, -400), math.ldexp(1.0, 300), 1.0, 10.0, True),
    ]

    def _dp_one(nv, dnv, vv, sv):
        return _dp_scalar(nv, dnv, vv, jnp.float64(dp_rt), sv)

    _dp_batch = jax.jit(
        jax.vmap(
            lambda nv, dnv, vv, sv: (
                _dp_one(nv, dnv, vv, sv),
                jax.jacfwd(_dp_one, 0)(nv, dnv, vv, sv),
                jax.jacrev(_dp_one, 0)(nv, dnv, vv, sv),
                jax.jacfwd(jax.jacfwd(_dp_one, 0), 0)(nv, dnv, vv, sv),
                jax.jacfwd(jax.jacrev(_dp_one, 0), 0)(nv, dnv, vv, sv),
                jax.jacrev(jax.jacfwd(_dp_one, 0), 0)(nv, dnv, vv, sv),
                jax.jacrev(jax.jacrev(_dp_one, 0), 0)(nv, dnv, vv, sv),
            )
        )
    )
    vals_b, gnf_b, gnr_b, ff_b, fr_b, rf_b, rr_b = [
        np.asarray(arr)
        for arr in _dp_batch(
            jnp.array([c[1] for c in dp_cases], dtype=jnp.float64),
            jnp.array([c[2] for c in dp_cases], dtype=jnp.float64),
            jnp.array([c[3] for c in dp_cases], dtype=jnp.float64),
            jnp.array([c[4] for c in dp_cases], dtype=jnp.float64),
        )
    ]
    with localcontext() as ctx:
        ctx.prec = 1200
        for idx, (label, nv, dnv, vv, sv, check_hnn) in enumerate(dp_cases):
            nd, dnd, vd, sd = map(Decimal, (nv, dnv, vv, sv))
            n1 = nd + dnd
            va = rt_dec * (nd / vd).ln() + sd
            vb = rt_dec * (n1 / vd).ln() + sd
            exp_val = float((n1 * (vb - rt_dec) - nd * (va - rt_dec)) / dnd)
            exp_gn = float((vb - va) / dnd)
            exp_hnn = float(-rt_dec / (nd * n1))
            assert math.isclose(float(vals_b[idx]), exp_val, rel_tol=0.0, abs_tol=2e-12), label
            assert math.isclose(float(gnf_b[idx]), exp_gn, rel_tol=1e-13, abs_tol=0.0), label
            assert math.isclose(float(gnr_b[idx]), exp_gn, rel_tol=1e-13, abs_tol=0.0), label
            if check_hnn:
                for mode_val in (ff_b[idx], fr_b[idx], rf_b[idx], rr_b[idx]):
                    assert math.isclose(
                        float(mode_val), exp_hnn, rel_tol=1e-12, abs_tol=0.0
                    ), label
    ne_np = float(
        sr.divided_potential(
            np.array([[1.5]]),
            np.array([[-1.5 + math.ldexp(1.0, -52)]]),
            DpNet(np.array([1.0]), dp_rt, np.array([0.0])),
            xp=np,
            subnormal_safe=True,
        )[0, 0]
    )
    assert math.isclose(ne_np, float(vals_b[7]), rel_tol=0.0, abs_tol=2e-12)

    # Full 5 ms collective-team A -> B (cell + outside) 2-JIT 1st- and 2nd-order AD across all 7
    # observables (nested jvp(jvp) for (val, jf1, sq_ff2) & scalar jvp(grad) for (sq_jr1, sq_fr2)).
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
        "law": sr.PASSIVE_SATURABLE_LAW,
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
    _ad_grad_sq = jax.jit(
        lambda m, w: jax.jvp(
            lambda x: jax.grad(lambda z: jnp.dot(w, _ad_step_vec(z) ** 2))(x),
            (m,),
            (jnp.float64(1.0),),
        )
    )
    ad_eyes = jnp.eye(7, dtype=jnp.float64)
    ad_rev_pairs = [_ad_grad_sq(jnp.float64(1.0), ad_eyes[k]) for k in range(7)]
    ad_sq_jr1_j = jnp.array([pair[0] for pair in ad_rev_pairs], dtype=jnp.float64)
    ad_sq_fr2_j = jnp.array([pair[1] for pair in ad_rev_pairs], dtype=jnp.float64)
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

    # Audit R1 Blocker 1 (5-step +-512 scaling for |exp| in (1536, 2560]) & Blocker 2 (rt-free
    # normalized slopes, symmetric 4-mode H[rt, n/dn/vol] on large dn/vol & rt==0, 3rd-order 0).
    s5_j = jax.jit(sr._scale_mul_pow2_5step_jax)
    assert float(
        s5_j(jnp.float64(math.ldexp(1.0, -900)), jnp.float64(1.5), jnp.int64(1537))
    ) == math.ldexp(1.5, 637)
    assert float(
        s5_j(jnp.float64(math.ldexp(1.0, -1000)), jnp.float64(1.5), jnp.int64(2000))
    ) == math.ldexp(1.5, 1000)
    assert float(
        s5_j(jnp.float64(math.ldexp(1.0, 1000)), jnp.float64(1.5), jnp.int64(-2000))
    ) == math.ldexp(1.5, -1000)
    assert float(s5_j(jnp.float64(0.0), jnp.float64(1.5), jnp.int64(4096))) == 0.0
    assert float(s5_j(jnp.float64(t_min), jnp.float64(1.0), jnp.int64(4096))) == math.inf

    def _dp_4v(x4):
        return _dp_scalar(x4[0], x4[1], x4[2], x4[3], jnp.float64(10.0))

    b1_sc = jnp.array(
        [math.ldexp(1.0, -899), math.ldexp(1.0, -1000), math.ldexp(1.0, 1000)], dtype=jnp.float64
    )
    b1_rt = jnp.array([5e305, 5e305, math.ldexp(1.0, -1000)], dtype=jnp.float64)
    b1_g1, b1_g2 = jax.jit(
        jax.vmap(
            lambda sc, rt_v: (
                jax.jacfwd(lambda u: _dp_scalar(u * sc, sc, jnp.float64(1.0), rt_v, 10.0))(
                    jnp.float64(1.0)
                ),
                jax.jacfwd(
                    jax.jacfwd(lambda u: _dp_scalar(u * sc, sc, jnp.float64(1.0), rt_v, 10.0))
                )(jnp.float64(1.0)),
            )
        )
    )(b1_sc, b1_rt)
    np.testing.assert_allclose(np.asarray(b1_g1), np.asarray(b1_rt) * math.log(2.0), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(b1_g2), -0.5 * np.asarray(b1_rt), rtol=1e-13)

    b2_pts = jnp.array(
        [
            [0.5, math.ldexp(1.5, 1023), 1.0, dp_rt],
            [1.0, 1e290, 1.0, dp_rt],
            [1.0, 1.0, 1e290, dp_rt],
            [1.0, 1.0, 4e307, dp_rt],
            [1.0, 0.5, 1.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    b2_ff, b2_fr, b2_rf, b2_rr = [
        np.asarray(h)
        for h in jax.jit(
            jax.vmap(
                lambda x4: (
                    jax.jacfwd(jax.jacfwd(_dp_4v))(x4),
                    jax.jacfwd(jax.jacrev(_dp_4v))(x4),
                    jax.jacrev(jax.jacfwd(_dp_4v))(x4),
                    jax.jacrev(jax.jacrev(_dp_4v))(x4),
                )
            )
        )(b2_pts)
    ]
    b2_exp_rtn = [
        (math.log(math.ldexp(1.5, 1023)) - math.log(0.5)) / math.ldexp(1.5, 1023),
        math.log(1e290) / 1e290,
        math.log(2.0),
        math.log(2.0),
        math.log(1.5) / 0.5,
    ]
    b2_exp_rtdn = [
        0.0,
        1e-290,
        1.0 - math.log(2.0),
        1.0 - math.log(2.0),
        2.0 * (1.0 - 2.0 * math.log(1.5)),
    ]
    b2_exp_rtv = [-1.0, -1.0, -1e-290, -2.5e-308, -1.0]
    for h_arr in (b2_ff, b2_fr, b2_rf, b2_rr):
        assert np.all(np.isfinite(h_arr))
        for k_i in range(5):
            assert math.isclose(
                float(h_arr[k_i, 3, 0]), b2_exp_rtn[k_i], rel_tol=1e-12, abs_tol=0.0
            )
            assert math.isclose(
                float(h_arr[k_i, 0, 3]), b2_exp_rtn[k_i], rel_tol=1e-12, abs_tol=0.0
            )
            if b2_exp_rtdn[k_i] != 0.0:
                assert math.isclose(
                    float(h_arr[k_i, 3, 1]), b2_exp_rtdn[k_i], rel_tol=1e-12, abs_tol=0.0
                )
                assert math.isclose(
                    float(h_arr[k_i, 1, 3]), b2_exp_rtdn[k_i], rel_tol=1e-12, abs_tol=0.0
                )
            assert math.isclose(
                float(h_arr[k_i, 3, 2]), b2_exp_rtv[k_i], rel_tol=1e-12, abs_tol=0.0
            )
            assert math.isclose(
                float(h_arr[k_i, 2, 3]), b2_exp_rtv[k_i], rel_tol=1e-12, abs_tol=0.0
            )
    d3_rt2_n = jax.jit(
        lambda rtv: jax.jacfwd(
            jax.jacfwd(
                jax.jacfwd(lambda n, r: _dp_scalar(n, 0.5, 1.0, r, 10.0), 0), 1
            ),
            1,
        )(jnp.float64(1.0), rtv)
    )
    assert float(d3_rt2_n(jnp.float64(dp_rt))) == 0.0
    assert float(d3_rt2_n(jnp.float64(0.0))) == 0.0

    # D582 #4a/#4c: mass_action 2nd-order AD of composed J^2 at equilibrium (dense & sparse),
    # k=20 common log-activity shifts, huge asymmetric gap (100, -100, 1), and masked Hessian.
    from cells.laws.reactions.mass_action import reversible_flux, reversible_flux_entries

    alpha2 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    beta2 = jnp.array([0.0, 1.0], dtype=jnp.float64)
    mask2 = jnp.array([True, False])

    def _ma_dense_scalar(x4):
        return reversible_flux(
            jnp.array([[x4[0]], [x4[1]]]),
            alpha2[:, None],
            beta2[:, None],
            jnp.array([x4[2]]),
            jnp.array([x4[3]]),
        )[0][0]

    def _ma_entries_scalar(x4):
        return reversible_flux_entries(x4[:2], alpha2, beta2, x4[2], x4[3])[0]

    def _ma_dense_sq_1d(x_s):
        return (
            reversible_flux(
                jnp.array([[x_s], [1.0]]),
                alpha2[:, None],
                beta2[:, None],
                jnp.array([0.0]),
                jnp.array([1.0]),
            )[0][0]
            ** 2
        )

    def _ma_entries_sq_1d(x_s):
        return (
            reversible_flux_entries(
                jnp.array([jnp.log(x_s), 0.0]), alpha2, beta2, jnp.float64(0.0), jnp.float64(1.0)
            )[0]
            ** 2
        )

    def _ma_shift_flux(t_s, eps_a, sc_v):
        return reversible_flux_entries(
            jnp.stack((eps_a + t_s, jnp.broadcast_to(t_s, eps_a.shape)), axis=-1),
            alpha2,
            beta2,
            jnp.zeros_like(eps_a),
            sc_v,
        )[0]

    def _ma_gap_scalar(x_g):
        return reversible_flux_entries(x_g[:2], alpha2, beta2, jnp.float64(0.0), x_g[2])[0]

    def _ma_masked_sq_loss(x_m):
        n_v, a_v = reversible_flux_entries(
            x_m[:, :2], alpha2, beta2, jnp.zeros_like(x_m[:, 0]), x_m[:, 2]
        )
        return jnp.sum(jnp.where(mask2, n_v, 0.0) ** 2 + jnp.where(mask2, a_v, 0.0))

    (
        hess_d_sq,
        hess_e_sq,
        sq1d_d_ff,
        sq1d_d_rr,
        sq1d_e_ff,
        sq1d_e_rr,
        mh_bad,
        sh_d1,
        sh_d2,
        gap_f,
        gap_r,
        gap_h,
    ) = jax.jit(
        lambda p_d, p_e, x_m, sh_e, sh_s, x_g: (
            jax.hessian(lambda q: _ma_dense_scalar(q) ** 2)(p_d),
            jax.hessian(lambda q: _ma_entries_scalar(q) ** 2)(p_e),
            jax.jacfwd(jax.jacfwd(_ma_dense_sq_1d))(jnp.float64(1.0)),
            jax.jacrev(jax.jacrev(_ma_dense_sq_1d))(jnp.float64(1.0)),
            jax.jacfwd(jax.jacfwd(_ma_entries_sq_1d))(jnp.float64(1.0)),
            jax.jacrev(jax.jacrev(_ma_entries_sq_1d))(jnp.float64(1.0)),
            jax.hessian(_ma_masked_sq_loss)(x_m),
            jax.jacfwd(_ma_shift_flux)(jnp.float64(0.0), sh_e, sh_s),
            jax.jacfwd(jax.jacfwd(_ma_shift_flux))(jnp.float64(0.0), sh_e, sh_s),
            jax.jacfwd(_ma_gap_scalar)(x_g),
            jax.jacrev(_ma_gap_scalar)(x_g),
            jax.hessian(_ma_gap_scalar)(x_g),
        )
    )(
        jnp.array([2.0, 1.0, math.log(2.0), 3.0]),
        jnp.array([math.log(2.0), 0.0, math.log(2.0), 3.0]),
        jnp.array([[math.log(2.0), math.log(2.0), 3.0], [1000.0, math.nan, math.inf]]),
        jnp.array([1e-20, 1e-20, -1e-20, -1e-20]),
        jnp.array([1e20, -1e20, 1e20, -1e20]),
        jnp.array([100.0, -100.0, 1.0]),
    )
    for sq_val in (sq1d_d_ff, sq1d_d_rr, sq1d_e_ff, sq1d_e_rr):
        assert math.isclose(float(sq_val), 2.0, abs_tol=1e-14, rel_tol=0.0)
    gd_eq = np.array([3.0, -6.0, -6.0, 0.0])
    ge_eq = np.array([6.0, -6.0, -6.0, 0.0])
    np.testing.assert_allclose(
        np.asarray(hess_d_sq), 2.0 * np.outer(gd_eq, gd_eq), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(hess_e_sq), 2.0 * np.outer(ge_eq, ge_eq), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(sh_d1), np.array([1.0, -1.0, -1.0, 1.0]), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        np.asarray(sh_d2), np.array([1.0, -1.0, -1.0, 1.0]), rtol=1e-14, atol=0
    )
    gap_f, gap_r, gap_h = np.asarray(gap_f), np.asarray(gap_r), np.asarray(gap_h)
    exp_neg100 = math.exp(-100.0)
    assert math.isclose(float(gap_f[1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_r[1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_h[1, 1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_h[1, 2]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    mh_bad = np.asarray(mh_bad)
    assert np.all(np.isfinite(mh_bad))
    assert np.all(mh_bad[1, :, :, :] == 0.0) and np.all(mh_bad[:, :, 1, :] == 0.0)
    np.testing.assert_allclose(
        mh_bad[0, :, 0, :],
        2.0 * np.outer([6.0, -6.0, 0.0], [6.0, -6.0, 0.0]),
        atol=1e-12,
        rtol=0.0,
    )
