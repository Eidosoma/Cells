"""cells.operator.liquid_routing@1's wash-form exchange in NumPy and a compiled kernel, no world
compiled: the rows of the retired cells.operator.scheduled_compartment_wash@1 (FR-27, D246),
renamed with the operator (D437; docs/LIQUID_ROUTING_DESIGN.md §8.4).

Each washed world is the wash's as declared (validation/tissue/wash_schedule_fixtures.py, pinned
with FR-45 and FR-49) re-declared through the takeover (validation/liquid_routing/takeover.py,
router_side: each wash a portion event with a sample to a sink and the buffer from an inlet, at
its fraction), so every row reads the router's own bits and names. The takeover's harness showed
each such world bit for bit against the wash at one revision (validation/liquid_routing/
retirement.py; the retirement's README lists the seven record-level differences XLA's contraction
makes and the no-FMA run that attributes them); these rows hold the physics, at the router.

docs/COMPARTMENT_WASH_DESIGN.md. Rows, each a claim: the wash's own ID is refused at parse, naming
the router and the takeover; every refusal fires with its reason, the router's by name; the event map on the review's well (60 fmol free, 30 on the specimen's sites and
10 on the wall's, half exchanged with buffer at the trace) books the sample, the supply and the
free-energy split, keeps every site field and every ion amount bit for bit, and closes @3's ledgers
at the event; the whole exchange is FR-20's booking; the mixing heat stands against a 50-digit
reference, at the trace too, and each plant breaks it; the host's domain check reads every
event's heat; two exchanges of one node keep their own fractions and buffers. FR-44 (D327): the
label owner beside the router parses in either order; with labels= the event reports its own
sample and supply, in NumPy and compiled; a whole exchange after an earlier one leaves no label
behind, where the cumulative gain (plant 5) would; a labelled gene unit's export and a labelled
exchange route at the routed node are refused, each parsing beside an exchange of another node.
FR-49's narrowing (D327; validation/fr49/REGISTRATION.md, Part H's Wash row, taken over): a
compartment's node among the routed nodes is refused by name, before the surface rule, whether or
not an event names it; an exchange of another finite node beside a compartment parses: FR-49's C1
world and World B, each judged by its registered run on the wash. About 10 s together.

Removed with the wash (D224's list, in the retirement's README): "a face at the node" (the router
admits an event at a faced node in the lift's form, FR-54's item 3; test_liquid_routing.py's
faced-node rows hold both sides), "times not increasing" (the router's events are one per
instant, in any declared order), and the draw from chosen regions (FR-37's synthetic draw, whose
three worlds are the takeover's draw pairs, bit for bit in the harness; the router's own
collector rows draw portions from chosen nodes).
"""

import copy
import math
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.laws.electrochemistry import R
from cells.models import surface_pump as first
from cells.numerics import ideal_mixing
from cells.numerics import label_shares as ls
from cells.operators import OPERATORS
from cells.operators import liquid_routing as lr
from cells.operators import site_occupancy as so
from cells.registry.models import get_model
from validation.gene_regulation import kernel as gene_kernel
from validation.gene_regulation import worlds as gene_worlds
from validation.liquid_routing import takeover
from validation.tissue import bath_schedule_fixtures as bfx
from validation.tissue import compartment_fixtures as cfx
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import wash_schedule_fixtures as wfx

S = wfx.TRACER
T_E = 1.0  # s: the wash, on the well's 10 ms grid.
EPS = np.finfo(float).eps


def washed(raw=None, events=((T_E, "well", 0.5, {S: wfx.TRACE_mM}),), nodes=("well",), **kw):
    """The wash's world as declared, re-declared on the router (takeover.router_side)."""
    return takeover.router_side(
        wfx.with_wash(wfx.well() if raw is None else raw, nodes, events, **kw)
    )


def changed(raw, edit):
    out = copy.deepcopy(raw)
    edit(out)
    return out


def _permeant(raw):
    patch = next(p for p in raw["model"]["membranes"] if p["id"] == "specimen_face")
    patch["permeability_m_per_s"][S] = 1e-9


def _route(raw):
    """The review's crossing by a registered route (D263 finding 2): species exchange imports S
    from the well into the specimen through its patch, at first order."""
    return fx.with_exchange(
        raw,
        [("uptake", "specimen_face", "import", "first_order")],
        [("uptake", "specimen", [(0.0, 0.5)])],
    )


def _kind_route(raw):
    raw["model"]["passive_routes"] = [
        dict(id="s_route", patch="specimen_face", law="cells.route.passive_neutral_permeation@1", species=S,
             permeability_m_per_s=1e-12)
    ]  # fmt: skip


def _internalising(raw):
    sites = next(
        o for o in raw["model"]["operators"] if o["law"] == "cells.operator.site_occupancy@1"
    )
    population = next(q for q in sites["populations"] if q["id"] == "specimen_sites")
    population["internalisation"] = dict(rate_per_s=0.01, destination="cell")
    raw["experiment"]["site_controls"].append(
        dict(population="specimen_sites", route="internalisation",
             schedule=[dict(time=0.0, multiplier=1.0)])
    )  # fmt: skip


def _with_well_flow(raw, rate=1.0):
    """Add a balanced flow buffer -> well -> collector_k to a router-side well definition."""
    out = copy.deepcopy(raw)
    router = next(o for o in out["model"]["operators"] if o["law"] == lr.LAW_ID)
    router["collectors"].append("collector_k")
    router["links"].append({"from": "well", "to": "collector_k"})
    out["experiment"][lr.FLOWS_KEY] = [
        {"from": "buffer", "to": "well", "schedule": [dict(time=0.0, rate_pL_per_s=rate)]},
        {"from": "well", "to": "collector_k", "schedule": [dict(time=0.0, rate_pL_per_s=rate)]},
    ]
    return out


def _event(time=T_E, fraction=0.5, buffer=None, node="well"):
    return (time, node, fraction, {S: wfx.TRACE_mM} if buffer is None else buffer)


def _gene_unit(*, outside=True, other_node=False):
    """The gene unit's export world (validation/gene_regulation/worlds.with_export on R1 at
    p = 0.75, truncated to 600 s): R exported from cell_0 into the finite node space_0, with its
    outside degradation there unless outside is False. other_node adds space_1, a copy of space_0
    and of its patch that nothing exports into (D327's passing control)."""
    raw = gene_worlds.with_export(
        gene_kernel.truncated(gene_worlds.r1(0.75), 600.0), k_E=1e-3, outside=outside
    )
    if other_node:
        m, e, x = raw["model"], raw["experiment"], raw["execution"]
        node = copy.deepcopy(next(n for n in m["extracellular"] if n["id"] == gene_worlds.SPACE))
        node["id"] = "space_1"
        m["extracellular"].append(node)
        x["extracellular_capacity"] = len(m["extracellular"])
        patch = copy.deepcopy(next(p for p in m["membranes"] if p["outside"] == gene_worlds.SPACE))
        patch.update(id="patch_cell_0_space_1", outside="space_1")
        m["membranes"].append(patch)
        x["membrane_capacity"] = len(m["membranes"])
        control = next(c for c in e["membrane_controls"] if c["membrane_id"] != "patch_0")
        e["membrane_controls"].append(dict(copy.deepcopy(control), membrane_id=patch["id"]))
    return raw


def _labelled(raw, species):
    """raw with the label owner labelling `species` (base and cohort, every node at the base)."""
    out = copy.deepcopy(raw)
    out["model"]["operators"].append(dict(law="cells.operator.neutral_arrival_labels@1", species=[
        dict(id=s, labels=["base", "cohort"], initial=[]) for s in species
    ]))  # fmt: skip
    out["experiment"]["label_arrivals"] = []
    return out


def _second_well(raw):
    """raw with well_2, a copy of the well, joined to the specimen by a copy of its patch."""
    out = copy.deepcopy(raw)
    m, e, x = out["model"], out["experiment"], out["execution"]
    node = copy.deepcopy(next(n for n in m["extracellular"] if n["id"] == "well"))
    node["id"] = "well_2"
    m["extracellular"].append(node)
    x["extracellular_capacity"] = len(m["extracellular"])
    patch = copy.deepcopy(next(p for p in m["membranes"] if p["id"] == "specimen_face"))
    patch.update(id="specimen_face_2", outside="well_2")
    m["membranes"].append(patch)
    x["membrane_capacity"] = len(m["membranes"])
    for c in [c for c in e["membrane_controls"] if c["membrane_id"] == "specimen_face"]:
        e["membrane_controls"].append(dict(copy.deepcopy(c), membrane_id="specimen_face_2"))
    return out


def _c1_world():
    """FR-49's C1 shape (validation/fr49/REGISTRATION.md §5; D327), which is also the inherited
    three-way composition (cells.operator.cell_owned_compartments@1, cells.operator.neutral_arrival_labels@1, and the wash at an
    external node). It is World L, a compartment with labelled S (validation/fr49/worlds.py), plus
    a well joined to cell_0 by a copy of the bounding patch, which carries no S route. The well's S
    is labelled x 0.6 and base 0.4, and the well is washed by half at 900 s for a buffer with S at
    1e-9 mM."""
    from validation import id_table
    from validation.fr49 import worlds as fr49

    raw = id_table.translate(fr49.world_l())
    m, e, x = raw["model"], raw["experiment"], raw["execution"]
    node = copy.deepcopy(next(n for n in m["extracellular"] if n["id"] == fr49.NODE))
    node["id"] = "well"
    m["extracellular"].append(node)
    x["extracellular_capacity"] = len(m["extracellular"])
    patch = copy.deepcopy(next(p for p in m["membranes"] if p["id"] == fr49.PATCH))
    patch.update(id="patch_cell_0_well", outside="well")
    m["membranes"].append(patch)
    x["membrane_capacity"] = len(m["membranes"])
    control = next(c for c in e["membrane_controls"] if c["membrane_id"] == fr49.PATCH)
    e["membrane_controls"].append(dict(copy.deepcopy(control), membrane_id=patch["id"]))
    owner = next(o for o in m["operators"] if o["law"] == id_table.translate(fr49.LABELS))
    owner["species"][0]["initial"].append(dict(node="well", shares={"x": 0.6, "base": 0.4}))
    neutral = [s["id"] for s in m["species"] if s["valence"] == 0]
    buffer = {s: node["initial_amount_fmol"][s] / node["volume_pL"] for s in neutral}
    events = [(900.0, "well", 0.5, buffer | {fr49.S: 1e-9})]
    return takeover.router_side(wfx.with_wash(raw, ["well"], events))


def _world_b_lys_declared():
    """FR-49's World B with the compartment's node lys among the routed nodes, its event at the
    well only: the narrowing reads the declaration's nodes, not only the events."""
    from validation.fr49 import worlds_bc

    return takeover.router_side(worlds_bc.world_b(nodes=("well", worlds_bc.LYS)))


def _washed_at(raw, node):
    """raw with half of `node` washed at 300 s, its buffer every neutral species at the node's
    own declared concentration."""
    m = raw["model"]
    entry = next(n for n in m["extracellular"] if n["id"] == node)
    neutral = [s["id"] for s in m["species"] if s["valence"] == 0]
    buffer = {s: entry["initial_amount_fmol"][s] / entry["volume_pL"] for s in neutral}
    return takeover.router_side(wfx.with_wash(raw, [node], [(300.0, node, 0.5, buffer)]))


def _named(name, words):
    """A router refusal's whole head and the words after it (lr.refusal_name reads the head)."""
    return f"{lr.LAW_ID}: {name}: {words}"


# The wash's refusals, each re-declared on the router and refused by the router's name (the site
# operator's own rule for an inlet below a ligand's trace, which reads the router's inlets).
REFUSALS = {
    # The retirement (D437): the wash's own ID, as declared, is refused at parse, the message naming
    # the router and the takeover.
    "the wash's own ID": (
        lambda: wfx.with_wash(wfx.well(), ["well"], [_event()]),
        "cells.operator.scheduled_compartment_wash@1 is retired \\(D437\\): "
        "cells.operator.liquid_routing@1 takes its place.*takeover.*router_side",
    ),
    "a held bath": (
        lambda: washed(nodes=("bath",), events=[]),
        _named(lr.NODE, "'bath' is a held bath"),
    ),
    "an undeclared node": (
        lambda: washed(nodes=("pond",), events=[]),
        _named(lr.NODE, "'pond' is not a finite outside node"),
    ),
    "a node twice": (
        lambda: washed(nodes=("well", "well"), events=[]),
        _named(lr.LINK, "holder 'well' is declared twice"),
    ),
    "ions not the node's own": (lambda: washed(ions="formula_units"), _named(lr.IONS, "version 1")),
    "a buffer without a species": (
        lambda: washed(events=[_event(buffer={})]),
        _named(lr.INLET, "inlet buffer declares no S"),
    ),
    "a buffer with an ion": (
        lambda: washed(events=[_event(buffer={S: 1e-9, "K": 5.0})]),
        _named(lr.INLET, "inlet buffer declares 'K', which is no neutral species"),
    ),
    "an exact zero": (
        lambda: washed(events=[_event(fraction=1.0, buffer={S: 0.0})]),
        _named(lr.INLET, "exact neutral zeros require balanced partial single-node wash events"),
    ),
    "a fraction of 0": (
        lambda: washed(events=[_event(fraction=0.0)]),
        _named(lr.SCHEDULE, "a portion's fraction lies in"),
    ),
    "a fraction above 1": (
        lambda: washed(events=[_event(fraction=1.5)]),
        _named(lr.SCHEDULE, "a portion's fraction lies in"),
    ),
    "a time off the grid": (
        lambda: washed(events=[_event(time=1.005)]),
        _named(lr.SCHEDULE, "an event at 1.005 s: inside \\(0, end\\) and on the clock's grid"),
    ),
    "a time at 0": (
        lambda: washed(events=[_event(time=0.0)]),
        _named(lr.SCHEDULE, "an event at 0.0 s"),
    ),
    "a time at the end": (
        lambda: washed(events=[_event(time=2.0)]),
        _named(lr.SCHEDULE, "an event at 2.0 s"),
    ),
    "an event at a node not declared": (
        lambda: washed(events=[_event(node="bath")]),
        _named(lr.NODE, "link bath -> sample: 'bath' is not routed"),
    ),
    "a neutral species across a facing patch": (
        lambda: washed(changed(wfx.well(sites=False), _permeant)),
        _named(lr.SURFACE, "S may cross node well's surface by patch specimen_face"),
    ),
    # D263 finding 2 (a second review): the same crossing by a registered route was admitted.
    "a neutral species across the surface by an exchange route": (
        lambda: washed(_route(wfx.well(sites=False))),
        "S may cross node well's surface by cells.operator.scheduled_species_exchange@1's route "
        "uptake",
    ),
    "a neutral species across the surface by a kind's route": (
        lambda: washed(changed(wfx.well(sites=False), _kind_route)),
        "by cells.kind.passive_routes@1 \\(cells.route.passive_neutral_permeation@1\\)",
    ),
    "a ligand internalised across the surface": (
        lambda: _with_well_flow(washed(changed(wfx.well(), _internalising))),
        "by cells.operator.site_occupancy@1's internalisation specimen_sites",
    ),
    # D327, the fail-open fix: amendment T's export and outside degradation, each by name.
    "a gene unit's export into the node": (
        lambda: _washed_at(_gene_unit(outside=False), "space_0"),
        "R may cross node space_0's surface by cells.operator.templated_polymerisation@1's export "
        "export_R",
    ),
    "a gene unit's outside degradation at the node": (
        lambda: _washed_at(_gene_unit(), "space_0"),
        "also R by cells.operator.templated_polymerisation@1's outside degradation deg_R_space_0",
    ),
    "a buffer below a site ligand's trace": (
        lambda: washed(events=[_event(buffer={S: 1e-13})]),
        "cells.operator.site_occupancy@1: ligand S is declared at 1e-13 mM at inlet buffer from 0 "
        "s, below its declared trace",
    ),
    # FR-49's narrowing (ruling 5), taken over: a compartment's node is refused by name, before the
    # surface rule that its load route would meet (the plant row below).
    "beside the compartments": (
        lambda: takeover.router_side(
            wfx.with_wash(cfx.loaded_compartment(), ["ecs_0"], [(0.01, "ecs_0", 0.5, {S: 1e-6})])
        ),
        _named(lr.COMPARTMENT_NODE, "'ecs_0' is compartment 'lys_0' of 'cell_0'"),
    ),
    "a compartment's node among the nodes, with no event there": (
        _world_b_lys_declared,
        _named(lr.COMPARTMENT_NODE, "'lys' is compartment 'lys_0' of 'specimen'"),
    ),
    # FR-44 (D327): the paths that FR-44's labels would follow unmeasured stay refused by name.
    "a labelled gene unit's export into the node": (
        lambda: _washed_at(_labelled(_gene_unit(outside=False), ["R", "R_s"]), "space_0"),
        "R may cross node space_0's surface by cells.operator.templated_polymerisation@1's export "
        "export_R",
    ),
    "a labelled exchange route through a patch facing the node": (
        lambda: washed(_labelled(_route(wfx.well(sites=False)), [S])),
        "S may cross node well's surface by cells.operator.scheduled_species_exchange@1's route "
        "uptake",
    ),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_each_refusal_fires_with_its_reason(name):
    build, message = REFUSALS[name]
    with pytest.raises(ConfigError, match=message):
        parse_spec(build())


def _fr49(name, **kwargs):
    from validation.fr49 import worlds_bc

    return lambda: takeover.router_side(getattr(worlds_bc, name)(**kwargs))


# FR-49's narrowing (D327), taken over: an exchange of another finite node beside a compartment
# parses on the router, each composition judged by its registered run on the wash
# (validation/fr49/REGISTRATION.md §4 and §5), its router form bit for bit in the harness.
FR49_ADMITTED = {
    "FR-49's C1 world: labels beside a compartment and a wash at another node (FR-44's shape)": (
        _c1_world
    ),
    "C1, as registered": _fr49("world_c1"),
    "C1's twin, the wash declared with no event": _fr49("world_c1", event=False),
    "World B, lumen sites and the well washed": _fr49("world_b"),
    "World B's twin, the wash declared with no event": _fr49("world_b", event=False),
}


@pytest.mark.parametrize("name", sorted(FR49_ADMITTED))
def test_fr49_a_wash_elsewhere_beside_a_compartment_parses(name):
    """Part H's Wash row, its admitted half, on the router: an exchange of another finite node in a
    compartment world parses, the inherited three-way composition (C1's world) included."""
    parse_spec(FR49_ADMITTED[name]())


def test_fr49_the_compartment_node_refusal_names_the_reason(monkeypatch):
    """Part H's Wash plant, on the router: without the narrowing's check, the case 'beside the
    compartments' meets the surface rule instead (its load route crosses ecs_0's surface), so the
    compartment's reason comes from the check alone."""
    monkeypatch.setattr(lr, "refuse_compartment_nodes", lambda spec, declaration: None)
    build, _ = REFUSALS["beside the compartments"]
    with pytest.raises(
        ConfigError,
        match="may cross node ecs_0's surface by "
        "cells.operator.scheduled_species_exchange@1's route load",
    ):
        parse_spec(build())


def test_every_path_across_a_washed_surface_is_classified(monkeypatch):
    """D263 finding 2, fail closed (host only, parse): every registered operator law is read for its
    routes (exchange, sites, the gene unit's exports and outside degradations), shown local or
    refused with its reason, so a new law is refused beside the router until it is classified here
    (the wash's classification, the router's since D437). Planted: turnover unclassified, a world
    with it is refused. The review's well with its sites, a route-free exchange, and the gene unit's
    export world exchanged at a node it neither exports into nor degrades at (D327's passing
    control) stay admitted."""
    from cells.operators import OPERATORS

    read = set(lr.READ)
    lists = [read, set(lr.SHOWN_LOCAL), set(lr.REFUSED)]
    assert sorted(set(OPERATORS) - set().union(*lists)) == [], "classify the new law here"
    assert sum(len(x) for x in lists) == len(set().union(*lists))
    parse_spec(washed())
    parse_spec(washed(wfx.well(sites=False)))
    parse_spec(_washed_at(_gene_unit(other_node=True), "space_1"))
    raw = fx.with_turnover(
        wfx.well(sites=False),
        [("make", "specimen", "production")],
        [("make", "specimen", [(0.0, 1e-6)])],
    )
    parse_spec(washed(raw))
    shown = {
        k: v
        for k, v in lr.SHOWN_LOCAL.items()
        if k != "cells.operator.scheduled_species_turnover@1"
    }
    monkeypatch.setattr(lr, "SHOWN_LOCAL", shown)
    with pytest.raises(
        ConfigError, match="cells.operator.scheduled_species_turnover@1, which is not classified"
    ):
        parse_spec(washed(raw))


def test_admitted_beside_a_dose_at_a_held_bath_and_the_declaration_round_trips():
    """Door S: the router's event reads the well alone, so the bath schedule's dose at the held
    bath (a measured KCl-for-NaCl step, on its 1 ms grid) is admitted beside it and the sites."""
    raw = washed(wfx.well(dt=1e-3, end=1.5))
    raw = bfx.with_bath_schedule(
        raw, ["bath"], bfx.SALTS, [(0.5, ["bath"], {"KCl": 2.5, "NaCl": -2.5})]
    )
    spec = parse_spec(raw)
    assert parse_spec(cs.to_dict(spec)) == spec
    ((op, declaration, _),) = [e for e in cs.entries(spec) if e[0].LAW_ID == lr.LAW_ID]
    well = [c.id for c in spec.model.extracellular].index("well")
    assert op.read_slots(spec, declaration) == dict.fromkeys(lr.LiquidRouting.SCOPED_READS, (well,))


@pytest.mark.parametrize("owner_first", [False, True])
def test_admitted_beside_the_label_owner_in_either_order(owner_first):
    """FR-44 (D327; parses only): the label owner beside the router parses with either one declared
    first. The owner is shown local to the router, and it admits the router's exchanging event.
    Its record of what left is then sized [labelled species, label, outside node]."""
    raw = washed(wfx.well(sites=False))
    block = dict(law="cells.operator.neutral_arrival_labels@1", species=[dict(
        id=S, labels=["base", "cohort"], initial=[dict(node="well", shares={"cohort": 1.0})]
    )])  # fmt: skip
    operators = raw["model"]["operators"]
    operators.insert(len(operators) - 1 if owner_first else len(operators), block)
    raw["experiment"]["label_arrivals"] = []
    spec = parse_spec(raw)
    laws = [op.LAW_ID for op, _, _ in cs.entries(spec)]
    assert (
        laws.index("cells.operator.neutral_arrival_labels@1") < laws.index(lr.LAW_ID)
    ) == owner_first
    state, _ = get_model(spec.model).initial_values(spec)
    shape = (1, 2, spec.execution.extracellular_capacity)
    assert np.shape(state.label_outside_removed_fmol) == shape


LABELLED_ELSEWHERE = {  # FR-44 (D327): each refused path above, labelled, beside one elsewhere.
    "the gene unit, its export node unwashed": lambda: _washed_at(
        _labelled(_gene_unit(other_node=True), ["R", "R_s"]), "space_1"
    ),
    "an exchange route facing another node": lambda: washed(
        _labelled(_route(_second_well(wfx.well(sites=False))), [S]),
        events=((T_E, "well_2", 0.5, {S: wfx.TRACE_mM}),),
        nodes=("well_2",),
    ),
}


@pytest.mark.parametrize("case", sorted(LABELLED_ELSEWHERE))
def test_a_labelled_path_beside_a_wash_of_another_node_is_admitted(case):
    """FR-44 (D327; parses only): the passing controls of the two labelled refusals above. The gene
    unit with labelled R and R_s, and an exchange route with labelled S, each parse beside the
    router's exchange of a node their paths do not cross: the triples of the labels, the router
    (the wash's, D437) and each of the two laws."""
    parse_spec(LABELLED_ELSEWHERE[case]())


# ------------------------------------------------------------------ the event map, in NumPy


def at_event(raw, time=T_E, count=None):
    """(spec, model, the bound state, p, the control at `time`, the state after the event maps,
    their validity)."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [time])))
    if count is not None:
        control = control._replace(
            routing_events_due=np.full_like(control.routing_events_due, count)
        )
    after, valid = state, True
    for op in model.events:
        after, ok = op.event(after, control, p, xp=np)
        valid &= ok is None or bool(ok)
    return spec, model, state, p, control, after, valid


def energy(spec, model, row, p, steps=1):
    """(@3's energy residual with the operators' terms, its bound at `steps`, and the router's own
    term) at `row`."""
    tol = np.asarray(spec.execution.material_balance_atol_fmol)
    rtol = first.ENERGY_RTOL[spec.execution.solver]
    magnitudes = model.magnitudes(row, p)
    _, limits = model.ledger_limits(row, p, tol, rtol, steps=steps, magnitudes=magnitudes)
    own = (
        row.routing_mixing_heat_pJ
        - row.routing_supplied_free_energy_pJ
        + row.routing_removed_free_energy_pJ
    )
    return float(model.inner_balances(row, p)["energy"]), float(limits[6]), float(np.sum(own))


def in_turn(raw, times):
    """(spec, model, p, the states after the event maps at each of `times` in turn, no step
    between; the bound state first)."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    states = [state]
    for time in times:
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [time])))
        for op in model.events:
            state, ok = op.event(state, control, p, xp=np)
            assert ok is None or bool(ok)
        states.append(state)
    return spec, model, p, states


def reference(n, volume, fraction, buffer, temperature):
    """(H_mix, F_sample, F_buffer) of one species' wash, 50 digits."""
    with localcontext() as ctx:
        ctx.prec = 50
        n, v, f, cb = (Decimal(float(x)) for x in (n, volume, fraction, buffer))
        rt = Decimal("1e-3") * Decimal(R) * Decimal(temperature)
        c = n / v
        c1 = (1 - f) * c + f * cb

        def phi(x):
            return x * x.ln() - x + 1 if x > 0 else Decimal(1)

        heat = rt * v * c1 * ((1 - f) * phi(c / c1) + f * phi(cb / c1))
        return heat, rt * f * n * (c.ln() - 1), rt * f * v * cb * (cb.ln() - 1)


def close(value, expected, ulps, rel=0.0):
    """Within `ulps` of the value's spacing, plus `rel` of the reference."""
    bound = ulps * Decimal(np.spacing(abs(value))) + Decimal(rel) * abs(expected)
    return math.isfinite(value) and abs(Decimal(value) - expected) <= bound


def test_the_wash_books_the_sample_the_buffer_and_its_free_energy_and_keeps_the_rest():
    """The review's well at t_e: 60 fmol free become 30 plus the buffer's trace, the sample is 30,
    the sites and the ions keep their bits, and @3's ledgers close at the event with the router's
    terms (the energy residual about 1e-13 pJ, its bound 2e-8 pJ), while the router's energy term
    alone is about 4e10 times that bound."""
    spec, model, state, p, control, after, valid = at_event(washed())
    assert valid
    ids = list(spec.model.species_ids)
    s, w = ids.index(S), [c.id for c in spec.model.extracellular].index("well")
    n = np.asarray(p.extracellular_amount_reference) + np.asarray(
        state.extracellular_amount_increment
    )
    collected, supplied = (
        np.asarray(after.routing_removed_fmol),
        np.asarray(after.routing_supplied_fmol),
    )
    assert collected[s, w] == 0.5 * n[s, w] == 30.0
    assert supplied[s, w] == 0.5 * wfx.V_WELL * wfx.TRACE_mM
    moved = np.asarray(after.extracellular_amount_increment) - np.asarray(
        state.extracellular_amount_increment
    )
    assert moved[s, w] == supplied[s, w] - collected[s, w]
    for i, z in enumerate(spec.model.valence):  # Ions: f n out and the same in, the amount kept.
        if z:
            assert (
                collected[i, w].tobytes() == supplied[i, w].tobytes() == (0.5 * n[i, w]).tobytes()
            )
            assert moved[i, w] == 0.0
    assert np.count_nonzero(moved) == 1  # Only the tracer at the well moved.
    for name in so.STATE_AXES:  # Bound material is not liquid: every site field keeps its bits.
        assert (
            np.asarray(getattr(after, name)).tobytes() == np.asarray(getattr(state, name)).tobytes()
        )
    heat, f_sample, f_buffer = reference(
        n[s, w], wfx.V_WELL, 0.5, wfx.TRACE_mM, spec.model.temperature_K
    )
    assert close(float(after.routing_mixing_heat_pJ[w]), heat, 64)
    assert after.routing_last_mixing_heat_pJ[w] == after.routing_mixing_heat_pJ[w] > 0
    assert close(float(after.routing_removed_free_energy_pJ[w]), f_sample, 8)
    assert close(float(after.routing_supplied_free_energy_pJ[w]), f_buffer, 8)
    assert after.routing_events_applied[0] == 1
    op = next(op for op in model.events if op.LAW_ID == lr.LAW_ID)
    assert not np.any(op.own_ledgers(after, p, xp=np)["routing_ions"])
    # @3's ledgers at the event, with the router's terms: the chemical jump against the split.
    b = model.inner_balances(after, p)
    tol = np.asarray(spec.execution.material_balance_atol_fmol)
    rtol = first.ENERGY_RTOL[spec.execution.solver]
    _, limits = model.ledger_limits(
        after, p, tol, rtol, steps=1, magnitudes=model.magnitudes(after, p)
    )
    assert np.all(np.abs(b["outside"]) <= limits[1]) and np.all(np.abs(b["total"]) <= limits[2])
    assert abs(b["energy"]) <= 1e-3 * limits[6]
    split = float(
        np.sum(
            after.routing_mixing_heat_pJ
            - after.routing_supplied_free_energy_pJ
            + after.routing_removed_free_energy_pJ
        )
    )
    assert abs(b["energy"] - split) > 1e9 * limits[6]  # Without its term the ledger fails.
    # Nothing more is due at the same control: the state, bit for bit.
    again, ok = op.event(after, control, p, xp=np)
    assert ok and all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(again, after, strict=True)
    )
    # A count the state has not reached refuses the step.
    _, _, _, _, _, _, valid = at_event(washed(), count=2)
    assert not valid


def test_the_whole_wash_is_fr20s_booking_and_the_trace_limit_of_its_amounts():
    """f = 1: the sink takes F(old pool), the source F(fresh pool), with no mixing heat, and @3's
    energy ledger closes at the event's own step (steps = 1), for 1 uL and 10 mL wells to traces
    down to 1e-14 mM (the new amount, anchor plus increment, is rounded at eps times the stored
    amounts: its magnitude term). The node at 1 mM: at 2^-60 mM the buffer's amount lies below one
    ulp of the node's anchor and the event refuses the step; at f = 0.5 it is admitted, its heat
    finite."""
    one = wfx.well(sites=False, free=wfx.V_WELL)  # 1 mM.
    spec, model, state, p, _, after, valid = at_event(
        washed(one, [_event(fraction=1.0, buffer={S: 1e-9})])
    )
    assert valid
    residual, bound, _ = energy(spec, model, after, p)
    assert abs(residual) <= bound
    for volume, buffer in ((1e10, 1e-12), (1e10, 1e-14)):  # Ratios 1.3 and 4.8 without the term.
        big = wfx.well(sites=False, volume=volume, free=volume)
        spec_b, model_b, _, p_b, _, after_b, valid_b = at_event(
            washed(big, [_event(fraction=1.0, buffer={S: buffer})])
        )
        residual, bound, _ = energy(spec_b, model_b, after_b, p_b)
        assert valid_b and abs(residual) <= 0.2 * bound
    s, w = (
        list(spec.model.species_ids).index(S),
        [c.id for c in spec.model.extracellular].index("well"),
    )
    n = float(
        np.asarray(p.extracellular_amount_reference)[s, w]
        + np.asarray(state.extracellular_amount_increment)[s, w]
    )
    assert after.routing_mixing_heat_pJ[w] == 0.0 and after.routing_removed_fmol[s, w] == n
    _, f_old, f_fresh = reference(n, wfx.V_WELL, 1.0, 1e-9, spec.model.temperature_K)
    assert close(float(after.routing_removed_free_energy_pJ[w]), f_old, 8)
    assert close(float(after.routing_supplied_free_energy_pJ[w]), f_fresh, 8)
    left = float(
        np.asarray(p.extracellular_amount_reference)[s, w]
        + np.asarray(after.extracellular_amount_increment)[s, w]
    )
    assert left == pytest.approx(wfx.V_WELL * 1e-9, rel=1e-6)  # eps x the anchor, absolute.
    trace = 2.0**-60
    assert not at_event(washed(one, [_event(fraction=1.0, buffer={S: trace})]))[-1]
    spec, _, state, p, _, after, valid = at_event(
        washed(one, [_event(fraction=0.5, buffer={S: trace})])
    )
    heat, _, _ = reference(n, wfx.V_WELL, 0.5, trace, spec.model.temperature_K)
    assert valid and close(float(after.routing_mixing_heat_pJ[w]), heat, 8)


def test_the_domain_check_reads_every_events_heat():
    """The host's row check (the composite's check_values): the row after the exchange passes; with
    a negative heat at the latest event it fails the domain, though the cumulative record stays
    positive (the host check of H_mix >= 0 at every event, D246)."""
    spec, model, _, _, _, after, _ = at_event(washed())
    w = [c.id for c in spec.model.extracellular].index("well")
    model.check_values(after, spec)
    last = np.array(after.routing_last_mixing_heat_pJ)
    last[w] = -1e-9
    assert after.routing_mixing_heat_pJ[w] > 0
    with pytest.raises(NumericalError, match="Invalid"):
        model.check_values(after._replace(routing_last_mixing_heat_pJ=last), spec)


def test_two_washes_of_one_node_keep_their_own_fractions_and_buffers():
    """Half the well with the trace at 1 s, then a quarter with 2e-5 mM at 1.5 s: two applied, the
    second's sample a quarter of what the first left, its buffer its own, the records summed, the
    latest heat the second's, and @3's energy ledger closed after both."""
    events = [_event(), _event(time=1.5, fraction=0.25, buffer={S: 2e-5})]
    spec, model, p, (_, first_wash, second) = in_turn(washed(events=events), [T_E, 1.5])
    s, w = (
        list(spec.model.species_ids).index(S),
        [c.id for c in spec.model.extracellular].index("well"),
    )
    left = float(
        np.asarray(p.extracellular_amount_reference)[s, w]
        + np.asarray(first_wash.extracellular_amount_increment)[s, w]
    )
    assert second.routing_events_applied[0] == 2
    assert second.routing_removed_fmol[s, w] == first_wash.routing_removed_fmol[s, w] + 0.25 * left
    supply = 0.25 * wfx.V_WELL * 2e-5
    assert second.routing_supplied_fmol[s, w] == first_wash.routing_supplied_fmol[s, w] + supply
    heat, _, _ = reference(left, wfx.V_WELL, 0.25, 2e-5, spec.model.temperature_K)
    assert close(float(second.routing_last_mixing_heat_pJ[w]), heat, 64)
    total = first_wash.routing_mixing_heat_pJ[w] + second.routing_last_mixing_heat_pJ[w]
    assert second.routing_mixing_heat_pJ[w] == total
    residual, bound, _ = energy(spec, model, second, p)
    assert abs(residual) <= 1e-3 * bound


def test_with_labels_the_event_reports_its_own_sample_and_supply():
    """FR-44 (D327), the router alone on the review's well at t_e, in NumPy and compiled (the event
    map alone; about 1 s). With labels= (S's and Cl's rows):
    - the state and validity are the unlabelled call's, bit for bit;
    - the LiquidExchange report is the two per-event level records at those rows where the event
      is due: S's 30 fmol sample and its buffer, and Cl's sample twice, since an ion's supply is
      its sample. It is zero at the held bath, and it carries and collects nothing.
    Called again at the same control, nothing is due: the report is zero, though the records
    persist."""
    spec, model, state, p, control, _, _ = at_event(washed())
    op = next(op for op in model.events if op.LAW_ID == lr.LAW_ID)
    ids = list(spec.model.species_ids)
    rows = np.array([ids.index(S), ids.index("Cl")])
    w = [c.id for c in spec.model.extracellular].index("well")
    calls = {
        "NumPy": (
            lambda s: op.event(s, control, p, xp=np, labels=rows),
            lambda s: op.event(s, control, p, xp=np),
        ),
        "compiled": (  # The layout passed in, on the device, as the runner's step takes it.
            lambda s: jax.jit(lambda s, q: op.event(s, control, q, xp=jnp, labels=rows))(s, p),
            lambda s: jax.jit(lambda s, q: op.event(s, control, q, xp=jnp))(s, p),
        ),
    }
    for name, (labelled, plain) in calls.items():
        new, ok, report = labelled(state)
        base, ok_plain = plain(state)
        assert all(
            np.asarray(a).tobytes() == np.asarray(b).tobytes()
            for a, b in zip(new, base, strict=True)
        ), name
        assert bool(ok) and bool(ok_plain), name
        removed, supplied = np.asarray(report.removed), np.asarray(report.supplied)
        sample = np.asarray(new.routing_last_removed_fmol)[rows]
        supply = np.asarray(new.routing_last_supplied_fmol)[rows]
        assert report.carried == () and report.collected == (), name
        assert removed[:, w].tobytes() == sample[:, w].tobytes(), name
        assert supplied[:, w].tobytes() == supply[:, w].tobytes(), name
        assert removed[0, w] == 30.0 and supplied[0, w] == 0.5 * wfx.V_WELL * wfx.TRACE_mM, name
        assert removed[1, w].tobytes() == supplied[1, w].tobytes(), name  # Cl: its own sample.
        others = np.arange(removed.shape[1]) != w
        assert not np.any(removed[:, others]) and not np.any(supplied[:, others]), name
        again, ok_again, nothing = labelled(new)
        assert bool(ok_again), name
        assert not np.any(np.asarray(nothing.removed)), name
        assert not np.any(np.asarray(nothing.supplied)), name
        assert np.asarray(again.routing_last_removed_fmol)[rows[0], w] == 30.0, name  # Persists.


@pytest.mark.parametrize("free, buffer, sign", [(60.0, 3e-5, -1.0), (70.0, 1e-5, 1.0)])
def test_a_whole_wash_after_an_earlier_one_leaves_no_label_behind(free, buffer, sign):
    """FR-44's regression (D327), the router alone in NumPy: 3/7 of the well at 1 s, then all of it
    at 1.5 s.
    - The second report removes that event's own sample, fl(1.0 n) = n, so the kept part is
      exactly 0. The label map then leaves the cohort's share exactly 0 and the base's exactly 1.
    - Plant 5 takes the cumulative record's gain as the removed amount instead. On these numbers it
      leaves a kept part of about 7e-15 fmol: negative on the first row, a negative share that the
      owner's domain refuses, and positive on the second, a cohort share that should be 0."""
    events = [_event(fraction=3 / 7, buffer={S: buffer}),
              _event(time=1.5, fraction=1.0, buffer={S: buffer})]  # fmt: skip
    spec = parse_spec(washed(wfx.well(free=free), events=events))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    op = next(op for op in model.events if op.LAW_ID == lr.LAW_ID)
    rows = np.array([list(spec.model.species_ids).index(S)])
    w = [c.id for c in spec.model.extracellular].index("well")
    states, reports = [state], []
    for time in (T_E, 1.5):
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [time])))
        state, ok, report = op.event(state, control, p, xp=np, labels=rows)
        assert ok
        states.append(state)
        reports.append(report)
    n0 = (p.extracellular_amount_reference + states[1].extracellular_amount_increment)[rows]
    removed, supplied = reports[1].removed, reports[1].supplied  # FR-57: carried, collected ().
    assert removed[0, w] == n0[0, w] and n0[0, w] - removed[0, w] == 0.0
    shares = np.zeros((1, 2, n0.shape[1]))
    shares[0, 0] = 1.0
    shares[0, :, w] = (2 / 3, 1 / 3)
    present = np.ones((1, 2), dtype=bool)
    new = ls.exchange(shares, n0, removed, supplied, present, xp=np)
    assert new[0, 1, w] == 0.0 and new[0, 0, w] == 1.0
    gain = (states[2].routing_removed_fmol - states[1].routing_removed_fmol)[rows]  # Plant 5.
    kept = n0[0, w] - gain[0, w]
    assert np.sign(kept) == sign and abs(kept) < 1e-13
    planted = ls.exchange(shares, n0, gain, supplied, present, xp=np)
    assert planted[0, 1, w] != 0.0 and (planted[0, 1, w] < 0) == (sign < 0)
    assert bool(ls.domain_valid(planted, present, xp=np)) == (sign > 0)


# ------------------------------------------------------------------ the mixing heat, a kernel table


def kernel(n, volume, fraction, buffer, compiled):
    """(H_mix, F_sample, F_buffer) per column of one neutral species, from the router's
    wash_terms (the retired wash's kernel, moved verbatim, D437)."""
    args = (
        np.asarray(n, float)[None, :],
        np.asarray(volume, float)[None, :],
        np.asarray(fraction, float)[None, :],
        np.asarray(buffer, float)[None, :],
    )
    ion = np.zeros((1, 1), dtype=bool)
    if compiled:
        out = jax.jit(lambda *a: lr.wash_terms(*a, ion, 310.0, xp=jnp))(*args)
    else:
        with np.errstate(all="ignore"):
            out = lr.wash_terms(*args, ion, 310.0, xp=np)
    return np.asarray(out[5])[0], np.asarray(out[3])[0], np.asarray(out[4])[0]


def columns(row):
    """(n, volume, fraction, buffer) for a row of the table."""
    if row in ("trace_buffer", "trace_node"):
        c, cb = (1.0, 2.0**-60) if row == "trace_buffer" else (2.0**-60, 1.0)
        f = np.array([0.5, 0.1, 0.9])
        return np.full(3, c * 1e6), np.full(3, 1e6), f, np.full(3, cb)
    if row == "threshold_edge":  # c_b / c' from about 2^-59 to 2^-41, below RATIO_BELOW.
        cb = 2.0 ** -np.linspace(42, 60, 12)
        return np.full(12, 1e3), np.full(12, 1e3), np.full(12, 0.5), cb
    # Ordinary: buffer-to-node ratios from 1e-6 to 1e6; within 2e-3 of 1, where the e-form takes
    # over from the series; within 1e-5 of 1, the series; and fractions to 1.
    rng = np.random.default_rng(27)
    sign = rng.choice([-1.0, 1.0], 16)
    ratio = np.concatenate(
        [
            10 ** rng.uniform(-6, 6, 32),
            1 + sign * rng.uniform(2e-4, 2e-3, 16),
            1 + rng.uniform(-1e-5, 1e-5, 16),
        ]
    )
    c = 10 ** rng.uniform(-6, 2, 64)
    f = np.concatenate([rng.uniform(0.01, 1.0, 60), [1.0, 1.0, 0.5, 1e-3]])
    volume = 2.0 ** rng.integers(0, 20, 64)  # So c = n / V is exact, as the reference's is.
    return c * volume, volume, f, c * ratio


def heat_failures(row):
    out = []
    n, volume, f, cb = columns(row)
    expected = [reference(*x, 310.0)[0] for x in zip(n, volume, f, cb, strict=True)]
    # The form's own accuracy: a few ulps from the ratio and the series; the e-form keeps about
    # eps |ln r| of phi far from 1 and about 2 eps / |e| just above the series' 1e-4.
    rel = 1e-11 if row == "ordinary" else 0.0
    for compiled in (False, True):
        heat = kernel(n, volume, f, cb, compiled)[0]
        bad = [
            j
            for j, (h, x) in enumerate(zip(heat, expected, strict=True))
            if not (h >= 0 and close(float(h), x, 16, rel))
        ]
        if bad:
            out.append(f"heat off the reference at {bad} ({compiled=})")
    return out


def e_alone(e, ratio, *, xp):  # Planted: the e-form as the cleft first had it, the ratio unread.
    small = xp.abs(e) < ideal_mixing.SERIES_BELOW
    safe = xp.where(small, 1.0, e)
    return xp.where(
        small,
        e * e * (0.5 - e * (1.0 / 6.0 - e * (1.0 / 12.0 - e / 20.0))),
        (1.0 + safe) * xp.log1p(safe) - safe,
    )


HEATS = (  # Each plant: the e-form alone, or the ratio form everywhere.
    pytest.param("trace_buffer", ("phi", e_alone), id="trace_buffer"),
    pytest.param("trace_node", ("phi", e_alone), id="trace_node"),
    pytest.param("threshold_edge", ("phi", e_alone), id="threshold_edge"),
    pytest.param("ordinary", ("RATIO_BELOW", np.inf), id="ordinary"),
)


@pytest.mark.parametrize("row, plant", HEATS)
def test_the_mixing_heat_against_a_50_digit_reference_and_each_plant_breaks_it(
    row, plant, monkeypatch
):
    assert heat_failures(row) == []
    monkeypatch.setattr(ideal_mixing, *plant)
    assert heat_failures(row) != []


def test_it_registers_with_its_run_view():
    """The router's run view (docs/RUN_VIEW_DESIGN.md §3): one prescribed layer, and each wash, now
    a portion event, viewed as its two portions: the sample from the well into the sink, and the
    buffer from its inlet into the well (the wash's view was one event at the well, D437)."""
    op = OPERATORS[lr.LAW_ID]
    assert op.IDENTITY_ROLE == "user" and [layer["representation"] for layer in op.VIEW_LAYERS] == [
        "prescribed"
    ]
    spec = parse_spec(washed(events=[_event(time=0.5), _event(time=1.5, fraction=1.0)]))
    ((_, declaration, schedule),) = [e for e in cs.entries(spec) if e[0].LAW_ID == lr.LAW_ID]
    events = op.view_events(spec, declaration, schedule)
    assert [(e["time"], e["at"], e["from"], e["layer"]) for e in events] == [
        (t, at, source, "routing")
        for t in (0.5, 1.5)
        for at, source in (  # In the view's order, by each portion's label.
            ({"outside": "well"}, {"routing_inlet": "buffer"}),
            ({"routing_sink": "sample"}, {"outside": "well"}),
        )
    ]


def test_exact_zero_neutral_inlet_balanced_partial_wash_and_sterile_rows():
    """FR-75: exact-zero neutral inlet concentrations on balanced partial single-node washes
    retain (1 - f) of resident material, book exact zero supply on sterile rows, match independent
    ideal-solution dilution mixing heat, close material and energy ledgers, and refuse negative
    concentrations, full replacement (f=1), site-occupancy ligand zero, and non-CPU backends."""
    # 1. Positive resident S with 90% partial wash at exact 0 mM inlet -> 10% retained, 0 supply
    raw = washed(wfx.well(sites=False), events=[_event(time=0.5, fraction=0.9, buffer={S: 0.0})])
    spec, model, state, p, ctrl, new, ok = at_event(raw, time=0.5)
    op = OPERATORS[lr.LAW_ID]
    assert bool(ok) and bool(op.control_valid(ctrl, p, xp=np))
    assert bool(op.domain_valid(new, p, True, xp=np))
    assert bool(model.domain_valid(new, p, p.active, xp=np))
    s_idx = spec.model.species_ids.index(S)
    w_idx = [c.id for c in spec.model.extracellular].index("well")
    n0 = float(p.extracellular_amount_reference[s_idx, w_idx]) + float(
        state.extracellular_amount_increment[s_idx, w_idx]
    )
    n_after = float(
        p.extracellular_amount_reference[s_idx, w_idx]
        + new.extracellular_amount_increment[s_idx, w_idx]
    )
    assert abs(n_after - 0.1 * n0) <= 1e-15 * n0
    assert float(new.routing_supplied_fmol[s_idx, w_idx]) == 0.0
    assert abs(float(new.routing_removed_fmol[s_idx, w_idx]) - 0.9 * n0) <= 1e-15 * n0
    # Independent ideal-solution dilution mixing heat: -RT * (0.1 * n0) * ln(0.1)
    rt = 1e-3 * R * float(p.temperature)
    expected_heat = -rt * (0.1 * n0) * math.log(0.1)
    assert abs(float(new.routing_last_mixing_heat_pJ[w_idx]) - expected_heat) <= (
        1e-14 * expected_heat
    )
    res, bound, _ = energy(spec, model, new, p)
    assert abs(res) <= bound and abs(res) <= 1e-12

    # 2. Sterile initially_empty neutral row + exact 0 mM inlet -> stays exact 0, 0 supply, 0 heat
    sterile = washed(
        wfx.well(sites=False), events=[_event(time=0.5, fraction=0.9, buffer={S: 0.0})]
    )
    well = next(n for n in sterile["model"]["extracellular"] if n["id"] == "well")
    well["initial_amount_fmol"][S] = 0.0
    sterile["model"]["initially_empty"] = {"well": [S]}
    spec_s, model_s, _, p_s, ctrl_s, new_s, ok_s = at_event(sterile, time=0.5)
    assert bool(ok_s) and bool(op.control_valid(ctrl_s, p_s, xp=np))
    assert bool(op.domain_valid(new_s, p_s, True, xp=np))
    assert bool(model_s.domain_valid(new_s, p_s, p_s.active, xp=np))
    assert float(new_s.extracellular_amount_increment[s_idx, w_idx]) == 0.0
    assert float(new_s.routing_supplied_fmol[s_idx, w_idx]) == 0.0
    assert float(new_s.routing_last_mixing_heat_pJ[w_idx]) == 0.0
    res_s, bound_s, _ = energy(spec_s, model_s, new_s, p_s)
    assert abs(res_s) <= bound_s and abs(res_s) <= 1e-12

    # 3. Refusals: negative inlet, full replacement f=1.0, site_occupancy ligand trace, GPU backend
    with pytest.raises(ConfigError, match="negative"):
        parse_spec(
            washed(wfx.well(sites=False), events=[_event(time=0.5, fraction=0.9, buffer={S: -0.1})])
        )
    with pytest.raises(ConfigError, match="balanced partial single-node wash events"):
        parse_spec(
            washed(wfx.well(sites=False), events=[_event(time=0.5, fraction=1.0, buffer={S: 0.0})])
        )
    with pytest.raises(ConfigError, match="below its declared trace"):
        parse_spec(washed(events=[_event(time=0.5, fraction=0.9, buffer={S: 0.0})]))
    gpu = washed(wfx.well(sites=False), events=[_event(time=0.5, fraction=0.9, buffer={S: 0.0})])
    gpu["execution"]["backend"] = "gpu"
    with pytest.raises(ConfigError, match="cpu backend only"):
        parse_spec(gpu)


# -------------------------------------------------------- FR-91: replacement + site internalisation

FR91_V_WELL = 100.0  # pL
FR91_V_CELL = 10.0  # pL
FR91_CAPACITY = 0.05  # fmol
FR91_K_ON = 2000.0  # per mM per s
FR91_K_OFF = 2.0  # per s (K_d = 1e-3 mM)
FR91_K_INT = 3.0  # per s
FR91_TRACE_mM = 1e-12  # <= 1e-6 * K_d


def fr91_world(
    *,
    c0_mM=2e-3,
    c_cell_mM=1e-6,
    theta0=0.6,
    c_in_mM=1e-7,
    fraction=0.9,
    use_volume_pL=False,
    t_ev=0.05,
    dt=0.01,
    end=0.10,
    k_int=FR91_K_INT,
    router_first=False,
    include_router=True,
    events=None,
):
    """Minimal FR-91 world: 1 cell, 1 finite well, 1 outward patch site population with binding
    and internalisation, and events-only instantaneous equal-volume liquid replacement."""
    from validation.tissue import site_occupancy_fixtures as sfx

    raw = fx.world(
        cells=(("specimen", FR91_V_CELL),),
        nodes=(("well", FR91_V_WELL),),
        baths=("bath",),
        contacts=(("specimen_face", "specimen", "well"),),
        faces=(),
        dt=dt,
        end=end,
        observation_times=[round(k * dt, 12) for k in range(round(end / dt) + 1)],
        trace_mM=FR91_TRACE_mM,
        concentrations_mM={"well": c0_mM, "specimen": c_cell_mM},
    )
    pop = sfx.population(
        "specimen_sites",
        patch="specimen_face",
        face="outside",
        copies=FR91_CAPACITY * so.SITES_PER_FMOL,
        sites_per_copy=1,
        alpha=1.0,
        k_on=FR91_K_ON,
        k_off=FR91_K_OFF,
        theta0=theta0,
        k_int=k_int,
        unit="specimen_site",
    )
    raw = sfx.with_site_occupancy(raw, [pop], ligands=[sfx.ligand(trace_mM=FR91_TRACE_mM)])
    if not include_router:
        return raw
    router_block = dict(
        law=lr.LAW_ID,
        nodes=["well"],
        inlets=["buffer"],
        sinks=["sample"],
        collectors=[],
        links=[{"from": "well", "to": "sample"}, {"from": "buffer", "to": "well"}],
        ions=lr.IONS_SAME,
    )
    if router_first:
        raw["model"]["operators"].insert(0, router_block)
    else:
        raw["model"]["operators"].append(router_block)
    raw["experiment"][lr.INLETS_KEY] = [
        dict(inlet="buffer", species=S, schedule=[dict(time=0.0, concentration_mM=c_in_mM)])
    ]
    raw["experiment"][lr.FLOWS_KEY] = []
    if events is None:
        portion_amt = (
            {"volume_pL": fraction * FR91_V_WELL} if use_volume_pL else {"fraction": fraction}
        )
        raw["experiment"][lr.EVENTS_KEY] = [
            dict(
                time=t_ev,
                portions=[
                    {"from": "well", "to": "sample", **portion_amt},
                    {"from": "buffer", "to": "well", **portion_amt},
                ],
            )
        ]
    else:
        raw["experiment"][lr.EVENTS_KEY] = list(events)
    return raw


def fr91_ode_reference(
    times, *, c0_mM, c_cell_mM, theta0, c_in_mM, fraction, t_ev, k_int=FR91_K_INT
):
    """Independent SciPy DOP853 reference for (n_well, B, n_cell) with instantaneous equal-volume
    replacement of free solute at t_ev preserving B and n_cell."""
    from scipy.integrate import solve_ivp

    def rhs(_t, y):
        n_w, b, _n_c = y
        r = FR91_CAPACITY - b
        j = FR91_K_ON * (n_w / FR91_V_WELL) * r - FR91_K_OFF * b
        u = k_int * b
        return (-j, j - u, u)

    times = np.asarray(times, dtype=float)
    y0 = np.array([c0_mM * FR91_V_WELL, theta0 * FR91_CAPACITY, c_cell_mM * FR91_V_CELL])
    pre_mask = times <= t_ev
    pre_times = times[pre_mask]
    sol_pre = solve_ivp(
        rhs, (0.0, t_ev), y0, method="DOP853", t_eval=pre_times, rtol=1e-12, atol=1e-15
    )
    assert sol_pre.success
    y_ev_minus = sol_pre.y[:, -1] if pre_times[-1] == t_ev else solve_ivp(
        rhs, (0.0, t_ev), y0, method="DOP853", rtol=1e-12, atol=1e-15
    ).y[:, -1]
    y_ev_plus = np.array(
        [
            (1.0 - fraction) * y_ev_minus[0] + fraction * FR91_V_WELL * c_in_mM,
            y_ev_minus[1],
            y_ev_minus[2],
        ]
    )
    post_mask = times > t_ev
    post_times = times[post_mask]
    out = np.empty((times.size, 3), dtype=float)
    out[pre_mask] = sol_pre.y.T
    if post_times.size:
        sol_post = solve_ivp(
            rhs,
            (t_ev, float(times[-1])),
            y_ev_plus,
            method="DOP853",
            t_eval=post_times,
            rtol=1e-12,
            atol=1e-15,
        )
        assert sol_post.success
        out[post_mask] = sol_post.y.T
    return out


def _fr91_numpy_rollout(raw):
    """Pure-NumPy step-by-step rollout (event + Strang site half-steps; zero ion/inner flux)."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    dt, end = spec.execution.dt, spec.experiment.end_time
    n_steps = round(end / dt)
    times = np.array([round(k * dt, 12) for k in range(n_steps + 1)], dtype=float)
    controls = cs.control_values(spec, times[:-1])
    router_op = next((op for op in model.events if op.LAW_ID == lr.LAW_ID), None)
    site_op = next(op for op in model.splits if op.LAW_ID == so.LAW_ID)
    rows = [state]
    pre_post_event = None
    for step_idx in range(n_steps):
        ctrl = model.CONTROL_TYPE(*(v[step_idx] for v in controls))
        before = state
        if router_op is not None:
            after_ev, ok = router_op.event(before, ctrl, p, xp=np)
            assert ok is None or bool(ok)
            if int(after_ev.routing_events_applied[0]) != int(before.routing_events_applied[0]):
                pre_post_event = (before, after_ev)
            state = after_ev
        state, ok = site_op.half_step(state, 0.5 * dt, ctrl, p, xp=np)
        assert bool(ok)
        state, ok = site_op.half_step(state, 0.5 * dt, ctrl, p, xp=np)
        assert bool(ok)
        rows.append(state)
    history = model.STATE_TYPE(
        *(
            np.stack([np.asarray(getattr(r, f)) for r in rows])
            for f in model.STATE_TYPE._fields
        )
    )
    return spec, model, p, times, history, pre_post_event


def test_fr91_equal_volume_replacement_with_site_internalisation_host_and_refusals():
    """FR-91 host qualification (NumPy + SciPy ODE reference, no compiled worlds):
    1. Wash-down (partial f=0.9 & full f=1.0) and step-up replacement with active outward
       cells.operator.site_occupancy@1 internalisation: bit-for-bit preservation of bound sites,
       internalised material, intracellular stock, and ions across the replacement instant; clean
       post-event dissociation/uptake & continued internalisation; < 1e-12 material and energy
       closure at every step; independent SciPy DOP853 ODE agreement before and after t_ev (and
       dt/2 order); round-trip, operator-order invariance, equal-volume volume_pL form, and
       multi-site well.
    2. Fail-closed planted refusals: flows, cells.operator.neutral_arrival_labels@1 (both orders),
       charged ligand, unbalanced portions, compartment node, collector link, node-to-node link,
       touching face (even under exact heat), and multi-inlet split.
    3. D148 static-absence check on existing binding-only liquid_routing and internalising
       site_occupancy worlds."""
    # 1. Wash-down (f=0.9 and f=1.0), step-up (f=0.9), and volume_pL equal-volume form.
    cases = (
        dict(name="wash_down", c0_mM=2e-3, theta0=0.6, c_in_mM=1e-7, fraction=0.9),
        dict(name="wash_down_full", c0_mM=2e-3, theta0=0.6, c_in_mM=1e-7, fraction=1.0),
        dict(name="step_up", c0_mM=5e-5, theta0=0.05, c_in_mM=5e-3, fraction=0.9),
        dict(
            name="wash_down_vol",
            c0_mM=2e-3,
            theta0=0.6,
            c_in_mM=1e-7,
            fraction=0.9,
            use_volume_pL=True,
        ),
    )
    results = {}
    for cfg in cases:
        name = cfg.pop("name")
        raw = fr91_world(**cfg)
        spec, model, p, times, history, pre_post = _fr91_numpy_rollout(raw)
        assert parse_spec(cs.to_dict(spec)) == spec, name
        # Host checks on every accepted row (domain, @3 ledgers, site + routing own ledgers).
        model.check_values(history, spec, steps=np.arange(times.size))
        s_idx = list(spec.model.species_ids).index(S)
        w_idx = [c.id for c in spec.model.extracellular].index("well")
        c_idx = [c.id for c in spec.model.cells].index("specimen")
        # Exact bit-for-bit preservation of site state, cell stock, and ions across t_ev.
        before_ev, after_ev = pre_post
        for field in so.STATE_AXES:
            assert (
                np.asarray(getattr(after_ev, field)).tobytes()
                == np.asarray(getattr(before_ev, field)).tobytes()
            ), (name, field)
        assert (
            np.asarray(after_ev.amount_increment).tobytes()
            == np.asarray(before_ev.amount_increment).tobytes()
        ), name
        for i, z in enumerate(spec.model.valence):
            if z != 0:
                assert float(after_ev.extracellular_amount_increment[i, w_idx]) == float(
                    before_ev.extracellular_amount_increment[i, w_idx]
                ), (name, i)
        # Material conservation & energy closure at EVERY step.
        n_free = float(p.extracellular_amount_reference[s_idx, w_idx]) + np.asarray(
            history.extracellular_amount_increment
        )[:, s_idx, w_idx]
        n_cell = float(p.amount_reference[s_idx, c_idx]) + np.asarray(
            history.amount_increment
        )[:, s_idx, c_idx]
        bound = float(p.site_bound_anchor_fmol[0]) + np.asarray(
            history.site_bound_increment_fmol
        )[:, 0]
        free_sites = float(p.site_free_anchor_fmol[0]) + np.asarray(
            history.site_free_increment_fmol
        )[:, 0]
        internalised = np.asarray(history.site_internalised_fmol)[:, 0]
        bound_net = np.asarray(history.site_bound_net_fmol)[:, 0]
        sink = np.asarray(history.routing_sink_fmol)[:, s_idx, 0]
        inlet = np.asarray(history.routing_inlet_supplied_fmol)[:, s_idx, 0]
        assert np.max(np.abs(free_sites + bound - FR91_CAPACITY)) <= 1e-15, name
        total = n_free + bound + n_cell + sink - inlet
        assert np.max(np.abs(total - total[0])) <= 1e-12, name
        for k in range(times.size):
            row = model.STATE_TYPE(*(getattr(history, f)[k] for f in model.STATE_TYPE._fields))
            res, lim, _ = energy(spec, model, row, p, steps=max(k, 1))
            assert abs(res) <= lim and abs(res) <= 1e-12, (name, k, res, lim)
        # Non-vacuous energy check: omitting site_work or routing energy term breaks the ledger.
        last_row = model.STATE_TYPE(*(getattr(history, f)[-1] for f in model.STATE_TYPE._fields))
        res_last, lim_last, own_routing = energy(spec, model, last_row, p, steps=times.size - 1)
        assert abs(res_last - own_routing) > 100.0 * lim_last, name
        assert abs(res_last + float(last_row.site_work_pJ[0])) > 10.0 * lim_last, name
        # Independent SciPy ODE reference comparison before and after t_ev.
        ref_cfg = {k: v for k, v in cfg.items() if k != "use_volume_pL"}
        ref = fr91_ode_reference(times, c_cell_mM=1e-6, t_ev=0.05, **ref_cfg)
        got = np.column_stack([n_free, bound, n_cell])
        assert np.max(np.abs(got - ref)) <= 5e-7, (name, np.max(np.abs(got - ref)))
        # Post-event physics: internalisation continues; wash-down dissociates, step-up binds.
        k_ev = int(np.flatnonzero(times == 0.05)[0])
        assert internalised[k_ev] > 0.0 and internalised[-1] > internalised[k_ev], name
        assert n_cell[-1] > n_cell[k_ev] > n_cell[0], name
        if name.startswith("wash_down"):
            assert n_free[k_ev + 1] < 0.25 * n_free[k_ev], name
            assert bound_net[-1] < bound_net[k_ev], name  # Net dissociation after wash-down.
        else:
            assert n_free[k_ev + 1] > 20.0 * n_free[k_ev], name
            assert bound[-1] > bound[k_ev] and bound_net[-1] > bound_net[k_ev], name
        results[name] = (got, history)

    # Equal-volume volume_pL form matches fraction wash-form on physical trajectories.
    np.testing.assert_allclose(
        results["wash_down_vol"][0], results["wash_down"][0], rtol=1e-14, atol=1e-15
    )

    # dt/2 convergence against SciPy ODE reference (SSPRK(3,3) is 3rd-order -> ~8x error drop).
    _, _, p_half, times_half, hist_half, _ = _fr91_numpy_rollout(
        fr91_world(c0_mM=2e-3, theta0=0.6, c_in_mM=1e-7, fraction=0.9, dt=0.005)
    )
    ref_half = fr91_ode_reference(
        times_half, c0_mM=2e-3, c_cell_mM=1e-6, theta0=0.6, c_in_mM=1e-7, fraction=0.9, t_ev=0.05
    )
    ref_coarse = fr91_ode_reference(
        np.linspace(0.0, 0.10, 11),
        c0_mM=2e-3,
        c_cell_mM=1e-6,
        theta0=0.6,
        c_in_mM=1e-7,
        fraction=0.9,
        t_ev=0.05,
    )
    s_idx_h = list(parse_spec(fr91_world()).model.species_ids).index(S)
    w_idx_h = [c.id for c in parse_spec(fr91_world()).model.extracellular].index("well")
    c_idx_h = [c.id for c in parse_spec(fr91_world()).model.cells].index("specimen")
    got_half = np.column_stack(
        [
            float(p_half.extracellular_amount_reference[s_idx_h, w_idx_h])
            + np.asarray(hist_half.extracellular_amount_increment)[:, s_idx_h, w_idx_h],
            float(p_half.site_bound_anchor_fmol[0])
            + np.asarray(hist_half.site_bound_increment_fmol)[:, 0],
            float(p_half.amount_reference[s_idx_h, c_idx_h])
            + np.asarray(hist_half.amount_increment)[:, s_idx_h, c_idx_h],
        ]
    )
    err_coarse = float(np.max(np.abs(results["wash_down"][0] - ref_coarse)))
    err_half = float(np.max(np.abs(got_half - ref_half)))
    assert err_half < err_coarse / 6.0, (err_coarse, err_half)

    # Operator declaration order invariance: [router, sites] == [sites, router] bit for bit.
    _, _, _, _, hist_rf, _ = _fr91_numpy_rollout(fr91_world(router_first=True))
    for field in results["wash_down"][1]._fields:
        assert (
            np.asarray(getattr(hist_rf, field)).tobytes()
            == np.asarray(getattr(results["wash_down"][1], field)).tobytes()
        ), field

    # Multi-population review well (internalising specimen_sites + binding-only wall_sites).
    spec_w, model_w, p_w, times_w, hist_w, _ = _fr91_numpy_rollout(
        washed(changed(wfx.well(dt=0.01, end=0.04), _internalising), events=[_event(time=0.02)])
    )
    model_w.check_values(hist_w, spec_w, steps=np.arange(times_w.size))
    assert float(hist_w.site_internalised_fmol[-1, 0]) > 0.0
    assert float(hist_w.site_internalised_fmol[-1, 1]) == 0.0

    # 2. Planted refusals outside FR-91 qualified scope (fail closed).
    # (a) Flows + outward internalisation -> lr.SURFACE.
    with pytest.raises(ConfigError) as refused:
        parse_spec(_with_well_flow(fr91_world(), rate=0.1))
    assert lr.refusal_name(str(refused.value)) == lr.SURFACE

    # (b) cells.operator.neutral_arrival_labels@1 + outward internalisation -> refused in BOTH
    #     operator orders, even when labelling a second un-bound species Q.
    from cells.registry.inventory_species import add_inventory_species

    for router_first in (False, True):
        labelled_s = _labelled(fr91_world(router_first=router_first), [S])
        with pytest.raises(ConfigError):
            parse_spec(labelled_s)
        with_q = add_inventory_species(
            fr91_world(router_first=router_first),
            "Q",
            trace_mM=1e-9,
            diffusivity_m2_per_s=1e-10,
            floor_fmol=1e-20,
        )
        with_q["experiment"][lr.INLETS_KEY].append(
            dict(inlet="buffer", species="Q", schedule=[dict(time=0.0, concentration_mM=1e-9)])
        )
        labelled_q = _labelled(with_q, ["Q"])
        with pytest.raises(ConfigError):
            parse_spec(labelled_q)

    # (c) Charged ligand in site_occupancy -> refused.
    charged_raw = copy.deepcopy(fr91_world())
    sites_op = next(o for o in charged_raw["model"]["operators"] if o["law"] == so.LAW_ID)
    sites_op["species"][0]["id"] = "K"
    sites_op["populations"][0]["ligand"] = "K"
    with pytest.raises(ConfigError, match="neutral species only"):
        parse_spec(charged_raw)

    # (d) Unbalanced / non-equal-volume portions -> lr.UNBALANCED.
    unbal = copy.deepcopy(fr91_world())
    unbal["experiment"][lr.EVENTS_KEY][0]["portions"][1]["fraction"] = 0.5
    with pytest.raises(ConfigError) as refused:
        parse_spec(unbal)
    assert lr.refusal_name(str(refused.value)) == lr.UNBALANCED

    # (e) Compartment node -> refused (lr.COMPARTMENT_NODE when router runs first, site_occupancy
    #     internalisation-from-compartment refusal when site_occupancy runs first).
    comp = cfx.with_compartments(
        fr91_world(router_first=True),
        [cfx.compartment("endosome", node="well", patch="specimen_face", owner="specimen")],
    )
    with pytest.raises(ConfigError) as refused:
        parse_spec(comp)
    assert lr.refusal_name(str(refused.value)) == lr.COMPARTMENT_NODE
    comp_sites_first = cfx.with_compartments(
        fr91_world(router_first=False),
        [cfx.compartment("endosome", node="well", patch="specimen_face", owner="specimen")],
    )
    with pytest.raises(ConfigError, match="internalises from compartment"):
        parse_spec(comp_sites_first)

    # (f) Collector link touching internalising node (events-only, no flows) -> lr.SURFACE.
    col = copy.deepcopy(fr91_world())
    col_op = next(o for o in col["model"]["operators"] if o["law"] == lr.LAW_ID)
    col_op["sinks"] = []
    col_op["collectors"] = ["sample_col"]
    col_op["links"] = [{"from": "well", "to": "sample_col"}, {"from": "buffer", "to": "well"}]
    col["experiment"][lr.EVENTS_KEY][0]["portions"][0]["to"] = "sample_col"
    with pytest.raises(ConfigError) as refused:
        parse_spec(col)
    assert lr.refusal_name(str(refused.value)) == lr.SURFACE

    # (g) Node-to-node link touching internalising node (events-only) -> lr.SURFACE.
    n2n = _second_well(fr91_world())
    n2n_op = next(o for o in n2n["model"]["operators"] if o["law"] == lr.LAW_ID)
    n2n_op["nodes"] = ["well", "well_2"]
    n2n_op["links"] = [
        {"from": "buffer", "to": "well"},
        {"from": "well", "to": "well_2"},
        {"from": "well_2", "to": "sample"},
    ]
    n2n["experiment"][lr.EVENTS_KEY] = [
        dict(
            time=0.05,
            portions=[
                {"from": "buffer", "to": "well", "fraction": 0.5},
                {"from": "well", "to": "well_2", "fraction": 0.5},
                {"from": "well_2", "to": "sample", "fraction": 0.5},
            ],
        )
    ]
    with pytest.raises(ConfigError) as refused:
        parse_spec(n2n)
    assert lr.refusal_name(str(refused.value)) == lr.SURFACE

    # (h) Diffusive face touching internalising node (even under exact heat) -> lr.SURFACE.
    faced = _second_well(fr91_world())
    faced["model"]["faces"] = [
        dict(
            id="face_w",
            sender="well",
            receiver="well_2",
            area_m2=1e-11,
            length_m=1e-5,
            diffusivity_m2_per_s={
                s["id"]: (1e-10 if s["id"] == S else 0.0) for s in faced["model"]["species"]
            },
            law="cells.route.logmean_electrodiffusion@1",
        )
    ]
    faced["execution"]["face_capacity"] = 1
    faced["model"]["heat_bookings"] = {"faces": lr.EXACT_HEAT}
    with pytest.raises(ConfigError) as refused:
        parse_spec(faced)
    assert lr.refusal_name(str(refused.value)) == lr.SURFACE

    # (i) Multi-inlet split into internalising node (events-only) -> lr.SURFACE.
    split_in = copy.deepcopy(fr91_world())
    s_op = next(o for o in split_in["model"]["operators"] if o["law"] == lr.LAW_ID)
    s_op["inlets"] = ["buffer", "buffer_2"]
    s_op["links"].append({"from": "buffer_2", "to": "well"})
    split_in["experiment"][lr.INLETS_KEY].append(
        dict(inlet="buffer_2", species=S, schedule=[dict(time=0.0, concentration_mM=1e-7)])
    )
    split_in["experiment"][lr.EVENTS_KEY] = [
        dict(
            time=0.05,
            portions=[
                {"from": "well", "to": "sample", "fraction": 0.6},
                {"from": "buffer", "to": "well", "fraction": 0.3},
                {"from": "buffer_2", "to": "well", "fraction": 0.3},
            ],
        )
    ]
    with pytest.raises(ConfigError) as refused:
        parse_spec(split_in)
    assert lr.refusal_name(str(refused.value)) == lr.SURFACE

    # 3. D148 static-absence / bitwise check on existing worlds:
    # (a) Existing binding-only liquid_routing world has zero admitted site internalisations.
    plain_wash = parse_spec(washed())
    decl_w, prog_w = lr._own_entry(plain_wash)
    assert lr.admitted_site_internalisations(plain_wash, decl_w, prog_w) == []
    # (b) Existing internalising site_occupancy world matches an idle-router twin bit for bit.
    _, _, _, _, hist_no_router, _ = _fr91_numpy_rollout(fr91_world(include_router=False))
    _, _, _, _, hist_idle_router, _ = _fr91_numpy_rollout(fr91_world(events=[]))
    for field in hist_no_router._fields:
        assert (
            np.asarray(getattr(hist_no_router, field)).tobytes()
            == np.asarray(getattr(hist_idle_router, field)).tobytes()
        ), field
