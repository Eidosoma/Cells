"""cells.operator.liquid_routing@1 (FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md) in NumPy and
decimal, no world compiled.

The host propagator (cells/numerics/liquid_propagator.py), each row a claim:
- a chain of two equal wells collects FR-57's two targets at one residence time, 1 - 2/e forward
  and 1 - 1/e reversed, at 2 and 32 steps to a residence time, within the derived bound
  2 S (K + 12) eps of the total;
- unequal wells and a clean inflow follow the two-rate closed form, and nearly equal wells the
  confluent one by a stable divided difference, with no special case in the propagator;
- m equal wells in series follow (at)^(j-1) e^(-at) / (j-1)!;
- a ring with a side outlet and a split network match a 60-digit exponential of the declared
  doubles entry by entry within 8 eps (ENTRY_EPS), the ring at a throughput of 0.9; half-steps
  compose;
- the throughput is Q11's, exact: rho = 1 is admitted and the next double above it refused, by
  node; flow off is the identity bit for bit; a negative or non-finite entry, a column off its sum
  and more than 64 nodes are refused (plants).

The operator (cells/operators/liquid_routing.py), on invented worlds, parsed and bound on the host:
- each refusal at the definition is raised by its name, read whole from the message; an admitted
  world round-trips; a clock step other than dt, an option attached after the definition (X2) and a
  batch, of one world too and on either batch path, are refused by name;
- a wash re-declared as portions books the wash's bits: its event against
  wash_schedule.apply_events on one pre-event state, every mapped record (ion rows included), the
  ion ledger's error, the increments, @3's ledger terms and magnitudes, at a whole exchange and a
  3/7 one at one instant;
- a flow's half-steps follow the chain's closed form, its collector grows by Q t, and its heat is
  the free energy lost; flow off is the start state bit for bit; a uniform stream loses nothing;
- a collector takes its first portion as it is (loss +0.0) and pools the next by the fill form, the
  same total in either order with its resident and arriving terms swapped;
- a general event (two draws into one collector and two refills) draws from the state before it,
  closes its books, is applied once, and a stale count is refused and named;
- FR-54's item 3, the lift: an exchange at a faced node is admitted by rule under either heat, its
  sample f times the amount just before, its refill f V c_buf, the far well bit for bit and its heat
  LAWS §3's form at 50 digits; a second neutral species or an ion on the face, a second face and a
  patch stay refused by name; under the default heat kh above 0.2 is refused at parse (admitted
  under the exact heat) and chi above 0.25 at run time, named by refusal_condition with chi and kh;
  a flow at a faced node is refused under the default heat and, the lift (FR-57's arm 6), admitted
  under the exact heat for the same form.

Every network and world here is invented (the protocol's first-run rule, the lead's ruling of 28
November 2026): its volume ratios, flows and starts are none of the registration's, and FR-57's two
targets are closed forms at invented volumes. About 3 s.
"""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from cells.numerics import liquid_propagator as lp

EPS = np.finfo(float).eps


def chain(volumes, rate, n_collectors=1):
    """A chain inlet -> node 0 -> node 1 -> ... -> the collector, every link at `rate`: (node links,
    inlet links)."""
    nodes = len(volumes)
    links = [(k, k + 1, rate) for k in range(nodes)]  # The last enters the collector (index nodes).
    return links, [(0, rate)]


def run(volumes, n_collectors, node_links, inlet_links, step, steps, start, inflow):
    """Amounts [holder] after `steps` steps of `step`, each two half-steps of the exact propagator,
    from start [holder] with each inlet link at concentration inflow [inlet link] (NumPy, with the
    kept parts and arrivals summed plainly: the device's one-expression form is the operator's)."""
    p = lp.propagator(volumes, n_collectors, node_links, inlet_links, step / 2)
    nodes = len(volumes)
    n = np.asarray(start, dtype=float)
    supply = p.inlets @ np.asarray(inflow, dtype=float)
    for _ in range(2 * steps):
        kept = np.concatenate([np.zeros(nodes), n[nodes:]])
        n = p.nodes @ n[:nodes] + kept + supply
    return n


def bound(steps, nodes, total):
    """The note's §3.3: over S steps each amount lies within 2 S (K + 12) eps of the total from the
    exact one."""
    return 2 * steps * (nodes + 12) * EPS * total


@pytest.mark.parametrize("per_residence", [2, 32])
def test_two_equal_wells_collect_the_requests_targets_at_one_residence_time(per_residence):
    """FR-57's two targets (1 - 2/e forward, 1 - 1/e reversed) at invented volumes: 3 pL wells at
    0.75 pL/s, one residence time 4 s; and plant 1 (the chain declared in reverse gives the other
    target)."""
    volume, rate, residence, total = 3.0, 0.75, 4.0, 1.0
    step = residence / per_residence
    links, inlets = chain([volume, volume], rate)
    forward = run([volume, volume], 1, links, inlets, step, per_residence, [total, 0, 0], [0.0])
    assert abs(forward[2] - total * (1 - 2 / math.e)) <= bound(per_residence, 2, total)
    # Reversed: the inlet feeds node 1, which feeds node 0, which feeds the collector; the tracer is
    # in node 0, now the chain's last well.
    reverse_links, reverse_inlets = [(1, 0, rate), (0, 2, rate)], [(1, rate)]
    reverse = run([volume, volume], 1, reverse_links, reverse_inlets, step, per_residence,
                  [total, 0, 0], [0.0])  # fmt: skip
    assert abs(reverse[2] - total * (1 - 1 / math.e)) <= bound(per_residence, 2, total)
    assert abs(forward[2] - reverse[2]) > 0.3 * total  # Plant 1: 26.42% against 63.21%.


def two_rate(t, volumes, rate, start, x):
    """LAWS §4's chain I -> A -> B -> K closed form at time t (floats, stable where a ~ b)."""
    va, vb = volumes
    a, b = rate / va, rate / vb
    delta = rate * (va - vb) / (va * vb)  # b - a, exactly as a difference of declared doubles.
    ua, ub = start[0] - va * x, start[1] - vb * x
    e = math.exp(-a * t) * t * (-math.expm1(-delta * t) / (delta * t) if delta else 1.0)
    na = va * x + ua * math.exp(-a * t)
    nb = vb * x + ub * math.exp(-b * t) + a * ua * e
    nk = start[0] + start[1] + rate * x * t - na - nb
    return np.array([na, nb, nk])


@pytest.mark.parametrize(
    "volumes, x",
    [
        ((4.0, 2.0), 0.2),  # The downstream well half the upstream's, a clean inflow at 0.2 mM.
        ((1.5, 1.5 * (1 + 2.0**-20)), 0.0),  # Nearly equal wells: the confluent form's neighbour.
        ((1.5, 1.5), 0.05),  # Equal wells: the confluent form itself (E = t e^(-at)).
    ],
)
def test_a_chain_follows_the_two_rate_and_the_confluent_closed_forms(volumes, x):
    rate, step, start = 0.5, 1.0, (3.0, 0.5)
    links, inlets = chain(list(volumes), rate)
    for steps in (3, 6, 12):
        got = run(list(volumes), 1, links, inlets, step, steps, [*start, 0.0], [x])
        total = start[0] + start[1] + rate * x * steps * step
        want = two_rate(steps * step, volumes, rate, start, x)
        assert np.max(np.abs(got - want)) <= bound(steps, 2, total) + 8 * EPS * total


def test_equal_wells_in_series_follow_the_poisson_form():
    """m = 5 equal wells, the tracer in the first: n_j = N (at)^(j-1) e^(-at) / (j-1)!."""
    volume, rate, step, steps, total = 1.5, 0.3, 0.5, 20, 2.0
    a, t = rate / volume, step * steps
    links, inlets = chain([volume] * 5, rate)
    got = run([volume] * 5, 1, links, inlets, step, steps, [total, 0, 0, 0, 0, 0], [0.0])
    want = [total * (a * t) ** j * math.exp(-a * t) / math.factorial(j) for j in range(5)]
    assert np.max(np.abs(got[:5] - want)) <= bound(steps, 5, total)
    assert abs(got[5] - (total - math.fsum(want))) <= bound(steps, 5, total)


# ------------------------------------------------------------------ a 60-digit exponential


def decimal_generator(volumes, n_collectors, node_links, inlet_links, half_step):
    """[[M h, B], [0, 0]] in Decimal, from the declared doubles exactly (the reference's matrix)."""
    holders = len(volumes) + n_collectors
    size = holders + len(inlet_links)
    z = [[Decimal(0)] * size for _ in range(size)]
    for source, destination, rate in node_links:
        entry = Decimal(rate) * Decimal(half_step) / Decimal(volumes[source])
        z[destination][source] += entry
        z[source][source] -= entry
    for k, (fed, rate) in enumerate(inlet_links):
        z[fed][holders + k] = Decimal(rate) * Decimal(half_step) / Decimal(volumes[fed])
    return z


def decimal_expm(z, digits=60):
    """e^z by scaling and squaring a Taylor series, carrying 20 digits more than are compared."""
    with localcontext() as context:
        context.prec = digits + 20
        n = len(z)

        def product(a, b):
            return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

        norm = max((sum(abs(z[i][j]) for i in range(n)) for j in range(n)), default=Decimal(0))
        squarings = 0
        while norm > Decimal(2) ** -8:
            norm /= 2
            squarings += 1
        scale = Decimal(2) ** squarings
        a = [[entry / scale for entry in row] for row in z]
        identity = [[Decimal(int(i == j)) for j in range(n)] for i in range(n)]
        total, term, k = identity, identity, 1
        while True:
            term = [[entry / k for entry in row] for row in product(term, a)]
            total = [
                [x + y for x, y in zip(r, s, strict=True)] for r, s in zip(total, term, strict=True)
            ]
            if max(abs(entry) for row in term for entry in row) < Decimal(10) ** -(digits + 10):
                break
            k += 1
        for _ in range(squarings):
            total = product(total, total)
        return total


RING = dict(  # Four wells in a ring with a side outlet, fed at the first: no registered network.
    volumes=[2.0, 5.0, 3.0, 1.0],
    n_collectors=1,
    node_links=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9), (3, 0, 0.6), (3, 4, 0.3)],
    inlet_links=[(0, 0.3)],
)
SPLIT = dict(  # One well split into two that each reach the collector, with no merge well.
    volumes=[2.0, 0.5, 3.0],
    n_collectors=1,
    node_links=[(0, 1, 0.4), (0, 2, 0.6), (1, 3, 0.4), (2, 3, 0.6)],
    inlet_links=[(0, 1.0)],
)


@pytest.mark.parametrize(
    "network, half_step", [(RING, 1.0), (RING, 0.0625), (SPLIT, 0.5), (SPLIT, 0.125)]
)
def test_the_propagator_matches_a_60_digit_exponential_entry_by_entry(network, half_step):
    rho = max(lp.throughputs(network["volumes"], network["node_links"], 2 * half_step))
    assert rho <= 1
    p = lp.propagator(half_step=half_step, **network)
    exact = decimal_expm(decimal_generator(half_step=half_step, **network))
    nodes = len(network["volumes"])
    holders = nodes + network["n_collectors"]
    worst = 0.0
    for i in range(holders):
        for j in range(nodes):
            worst = max(worst, abs(float(Decimal(p.nodes[i, j]) - exact[i][j])))
        for k in range(len(network["inlet_links"])):
            worst = max(worst, abs(float(Decimal(p.inlet_fractions[i, k]) - exact[i][holders + k])))
    assert worst <= lp.ENTRY_EPS * EPS, worst / EPS
    for j in range(nodes):
        assert abs(math.fsum(p.nodes[:, j]) - 1.0) <= lp.COLUMN_EPS * EPS


def test_half_steps_compose_and_the_inlet_columns_hold_the_inflow():
    """P(h) P(h) = P(2h) within the entry bound carried through the product (column sums are 1,
    row sums r), and each inlet column's volume is Q h, the liquid the link brought in, wherever it
    ended."""
    half, full = (lp.propagator(half_step=h, **RING) for h in (0.25, 0.5))
    block = half.nodes[:4, :4]
    composed = block @ block
    rows = np.abs(block).sum(axis=1).max()
    tolerance = lp.ENTRY_EPS * EPS * (2 + rows) + 4 * EPS  # Both factors, the result, the sums.
    assert np.max(np.abs(composed - full.nodes[:4, :4])) <= tolerance
    for p, h in ((half, 0.25), (full, 0.5)):
        assert abs(math.fsum(p.inlets[:, 0]) - 0.3 * h) <= lp.COLUMN_EPS * EPS * RING["volumes"][0]


# ------------------------------------------------------------------ the admitted step and the check


def test_the_throughput_is_q11s_exactly_and_named_by_node():
    """rho_i = outflow_i × (h/2) / V_i: links into a node and from an inlet do not count, rho = 1 is
    admitted, and the next double above the step is refused, naming the node and its rho."""
    volumes, links = [2.0, 4.0], [(0, 1, 0.5), (1, 2, 0.5)]
    assert lp.throughputs(volumes, links, 8.0) == [Fraction(1), Fraction(1, 2)]
    assert lp.throughputs([], [], 8.0) == []  # An inlet into a collector: no node, rho 0.
    lp.propagator(volumes, 1, links, [(0, 0.5)], 4.0)  # rho = 1 at node 0: admitted.
    with pytest.raises(lp.PropagatorError, match=r"node 0's throughput .* above 1\.0") as refused:
        lp.propagator(volumes, 1, links, [(0, 0.5)], np.nextafter(4.0, 5.0))
    assert refused.value.kind == "throughput"


def test_flow_off_is_the_identity_bit_for_bit():
    p = lp.propagator([2.0, 4.0], 1, [(0, 1, 0.0), (1, 2, 0.0)], [(0, 0.0)], 0.5)
    assert p.nodes.tobytes() == np.eye(3, 2).tobytes()
    assert p.inlets.tobytes() == np.zeros((3, 1)).tobytes()


@pytest.mark.parametrize(
    "plant, kind",
    [
        (lambda e: e.__setitem__((1, 0), -1e-30), "negative entry"),
        (lambda e: e.__setitem__((1, 0), np.nan), "not finite"),
        (lambda e: e.__setitem__((1, 0), e[1, 0] + 8 * EPS), "eps from its value"),
    ],
)
def test_a_propagator_outside_its_check_is_refused(monkeypatch, plant, kind):
    import scipy.linalg

    honest = scipy.linalg.expm

    def planted(z):
        out = honest(z)
        plant(out)
        return out

    monkeypatch.setattr(scipy.linalg, "expm", planted)
    with pytest.raises(lp.PropagatorError, match=kind) as refused:
        lp.propagator([2.0, 4.0], 1, [(0, 1, 0.5), (1, 2, 0.5)], [(0, 0.5)], 0.5)
    assert refused.value.kind == "check"


def test_more_than_64_nodes_are_refused():
    volumes = [1.0] * (lp.MAX_NODES + 1)
    links, inlets = chain(volumes, 0.1)
    with pytest.raises(lp.PropagatorError, match="65 routed nodes, above 64"):
        lp.propagator(volumes, 1, links, inlets, 0.5)


# ------------------------------------------------------------------ the operator: invented worlds

import copy  # noqa: E402

from cells.definitions import pump_composite_spec as cs  # noqa: E402
from cells.definitions.specs import ConfigError, parse_spec  # noqa: E402
from cells.operators import OPERATORS  # noqa: E402
from cells.operators import liquid_routing as lr  # noqa: E402
from cells.operators import wash_schedule as ws  # noqa: E402
from cells.registry.models import get_model  # noqa: E402
from validation.tissue import secreted_species_fixtures as fx  # noqa: E402
from validation.tissue import wash_schedule_fixtures as wfx  # noqa: E402

S = fx.SPECIES
ROUTER = OPERATORS[lr.LAW_ID]


def base(nodes=(("A", 3.0), ("B", 1.5)), faces=(), dt=0.5, end=6.0, concentrations=None):
    """A quiescent invented world (secreted_species_fixtures.world): one cell with a contact
    patch, impermeant to S, on each finite node."""
    contacts = tuple((f"contact_{n}", "cell_0", n) for n, _ in nodes)
    return fx.world(
        cells=(("cell_0", 1.0),),
        nodes=nodes,
        contacts=contacts,
        faces=faces,
        dt=dt,
        end=end,
        observation_times=[0.0, end],
        concentrations_mM=concentrations or {"A": 2.0, "B": 0.1},
    )


def routed(
    raw,
    *,
    nodes=("A", "B"),
    inlets=("I",),
    sinks=(),
    collectors=("K",),
    links=(("I", "A"), ("A", "B"), ("B", "K")),
    flows=None,
    events=(),
    inlet_mM=None,
    ions="same_as_compartment",
):
    """raw with the router's block and its three schedules: flows {(from, to): pL/s} from 0.0,
    events ((time, ((from, to, {"fraction": f} or {"volume_pL": v}), ...)), ...), each inlet at
    inlet_mM[(inlet, species)] (1e-9 mM by default) for every neutral species."""
    out = copy.deepcopy(raw)
    out["model"]["operators"].append(
        dict(
            law=lr.LAW_ID,
            nodes=list(nodes),
            inlets=list(inlets),
            sinks=list(sinks),
            collectors=list(collectors),
            links=[{"from": a, "to": b} for a, b in links],
            ions=ions,
        )
    )
    neutral = [s["id"] for s in out["model"]["species"] if s["valence"] == 0]
    mM = inlet_mM or {}
    e = out["experiment"]
    e[lr.INLETS_KEY] = [
        dict(inlet=i, species=s, schedule=[dict(time=0.0, concentration_mM=mM.get((i, s), 1e-9))])
        for i in inlets
        for s in neutral
    ]
    e[lr.FLOWS_KEY] = [
        {"from": a, "to": b, "schedule": [dict(time=0.0, rate_pL_per_s=q)]}
        for (a, b), q in (flows or {}).items()
    ]
    e[lr.EVENTS_KEY] = [
        dict(time=t, portions=[{"from": a, "to": b, **amount} for a, b, amount in portions])
        for t, portions in events
    ]
    return out


def flow_chain(q=0.6, **kw):
    return routed(base(**kw), flows={("I", "A"): q, ("A", "B"): q, ("B", "K"): q})


def edited(raw, edit):
    out = copy.deepcopy(raw)
    edit(out)
    return out


def permeable(name, species, value=1e-8):
    def edit(raw):
        patch = next(m for m in raw["model"]["membranes"] if m["id"] == name)
        patch["permeability_m_per_s"][species] = value

    return edit


def unequal_ions(raw):
    node = next(c for c in raw["model"]["extracellular"] if c["id"] == "B")
    node["initial_amount_fmol"]["Na"] *= 1.01
    node["fixed_charge_equivalent_fmol"] -= node["initial_amount_fmol"]["Na"] / 1.01 * 0.01


def with_reaction(raw, node="A"):
    """raw with a second neutral species Q made at `node` by a mass-action reaction (a partner of
    the router's, beside events; FR-44's twins make one at a washed node)."""
    from cells.registry.inventory_species import add_inventory_species
    from validation.tissue import species_reactions_fixtures as rfx

    raw = add_inventory_species(
        raw, "Q", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
    )
    make = rfx.mass_action("make_q", {"outside": [node]}, {}, {"Q": 1}, 1e-4)
    species = [rfx.species("Q", moieties={"Y": 1})]
    return rfx.with_reactions(raw, species, [make], rfx.always(["make_q"]))


def with_sites(raw, node="A"):
    """raw with a private site population binding S at `node`, owned by the node itself."""
    from validation.tissue import site_occupancy_fixtures as sfx

    population = sfx.population("bind", node=node, copies=1e5, k_on=1e3, k_off=1.0, theta0=0.1)
    return sfx.with_site_occupancy(raw, [population], ligands=[sfx.ligand()])


def routed_compartment_node():
    """FR-49's World B as the router's portion events (takeover.router_side), with its compartment's
    node added to the router's nodes: refused, as the wash's narrowing refused washing it (D437)."""
    from validation.fr49 import worlds_bc
    from validation.liquid_routing import takeover

    raw = takeover.router_side(worlds_bc.world_b())
    block = next(b for b in raw["model"]["operators"] if b["law"] == lr.LAW_ID)
    compartments = next(b for b in raw["model"]["operators"] if "compartments" in b)
    block["nodes"].append(compartments["compartments"][0]["node"])
    return raw


FACE = (("face_AB", "A", "B", 1e-10, 1e-5),)
DRAIN = dict(sinks=("drain",), links=(("I", "A"), ("A", "drain")))
SPARSE = "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"

REFUSALS = {
    lr.THROUGHPUT: lambda: flow_chain(dt=8.0, end=16.0),  # rho at B: 0.6 × 4 / 1.5 = 1.6.
    lr.UNBALANCED: lambda: routed(
        base(), flows={("I", "A"): 0.6, ("A", "B"): 0.5, ("B", "K"): 0.5}
    ),
    lr.FACED_FLOW: lambda: flow_chain(faces=FACE),
    lr.NODE: lambda: routed(base(), nodes=("A", "B", "bath")),
    lr.LINK: lambda: routed(base(), links=(("I", "A"), ("A", "B"), ("K", "B"))),
    lr.SINK_FLOW: lambda: routed(base(), **DRAIN, flows={("I", "A"): 0.1, ("A", "drain"): 0.1}),
    lr.IONS: lambda: routed(base(), ions="neutral_formula_units"),
    lr.LINKED_IONS: lambda: edited(flow_chain(), unequal_ions),
    lr.CHARGED_MOVER: lambda: edited(flow_chain(), permeable("contact_A", "K")),
    lr.INLET: lambda: routed(base(), inlet_mM={("I", S): 0.0}),
    lr.SURFACE: lambda: edited(routed(base()), permeable("contact_A", S)),
    lr.FLOW_WRITER: lambda: routed(
        with_reaction(base()), flows={("I", "A"): 0.6, ("A", "B"): 0.6, ("B", "K"): 0.6}
    ),
    lr.PARTNER: lambda: edited(
        routed(base()),
        lambda r: (
            r["model"]["operators"].append(
                dict(law="cells.operator.electrode_current_injection@1", electrodes=[])
            ),
            r["experiment"].update(injection_controls=[]),
        ),
    ),
    lr.COMPARTMENT_NODE: lambda: routed_compartment_node(),
    # The wash's takeover (D437): turnover is admitted beside the router's events only.
    lr.EVENTS_ONLY: lambda: fx.with_turnover(
        flow_chain(), [("cleared", "A", "clearance")], [("cleared", None, [(0.0, 1e-3)])]
    ),
    lr.WASH: lambda: wfx.with_wash(routed(base()), ["A"], [(1.0, "A", 0.5, {S: 1e-9})]),
    lr.OPTION: lambda: edited(routed(base()), lambda r: r["execution"].update(field_solver=SPARSE)),
    lr.SCHEDULE: lambda: routed(
        base(),
        **DRAIN,
        events=[(1.25, [("A", "drain", {"fraction": 0.5}), ("I", "A", {"fraction": 0.5})])],
    ),
    # The lift's (lr-lift; D327): its flow beside a face, under the exact heat, beside labels.
    lr.LABELLED_FACED_FLOW: lambda: with_labels(
        edited(flow_chain(faces=SLOW_FACE), lambda r: r["model"].update(heat_bookings=dict(EXACT))),
        [(S, ["base", "tag"], {"A": {"tag": 1.0}})],
    ),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_each_refusal_at_the_definition_is_raised_by_name(name):
    with pytest.raises(ConfigError) as refused:
        parse_spec(REFUSALS[name]())
    assert lr.refusal_name(str(refused.value)) == name, str(refused.value)


def test_an_admitted_world_round_trips_and_every_refusal_name_is_read_whole():
    spec = parse_spec(flow_chain())
    assert parse_spec(spec.to_dict()).to_dict() == spec.to_dict()
    for name in (*lr.REFUSALS, *lr.DOMAIN_REFUSALS, *lr.RUN_TIME):
        assert ": " not in name
        assert lr.refusal_name(f"Invalid composite definition: {lr.LAW_ID}: {name}: x") == name
    assert (
        lr.refusal_name(f"{lr.LAW_ID}: a throughput above 10: x") is None
    )  # Whole, never a prefix.


def test_a_clock_step_other_than_dt_and_options_attached_later_are_refused_by_name():
    spec = parse_spec(flow_chain())
    declaration, program = lr._own_entry(spec)
    check = ROUTER.bind_check_steps(spec, declaration, program, None)
    check(np.full(4, 0.5))
    with pytest.raises(ConfigError) as refused:
        check(np.array([0.5, 0.5, 0.25]))
    assert lr.refusal_name(str(refused.value)) == lr.CLOCK
    import dataclasses

    with pytest.raises(ConfigError) as refused:
        lr.refuse_attached(dataclasses.replace(spec, energy_check=object()))
    assert lr.refusal_name(str(refused.value)) == lr.OPTION and "X2" in str(refused.value)
    with pytest.raises(ConfigError) as refused:
        ROUTER.batch_signature(declaration)
    assert lr.refusal_name(str(refused.value)) == lr.OPTION
    from cells.execution.batch import BatchSpec, WorldSpec, plan_batch
    from cells.execution.vector_windows import plan_vector_windows

    one = BatchSpec((WorldSpec(1, spec),), 1, 10**6, 2**31)  # A batch of one world (D327).
    for admit in (plan_batch, plan_vector_windows):
        with pytest.raises(ConfigError) as refused:
            admit(one)
        assert lr.refusal_name(str(refused.value)) == lr.OPTION and "batch" in str(refused.value)


# ------------------------------------------------------------------ the takeover, in NumPy


def bound_world(raw, t):
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    controls = cs.control_values(spec, [t])
    control = model.CONTROL_TYPE(*(v[0] for v in controls))
    return spec, model, state, control, p


TAKEOVER_T = 1.0
WASHES = (("A", 1.0, {S: 2e-9}), ("B", 3 / 7, {S: 5e-4}))  # Two nodes at one instant, one whole.


def washed_pair():
    """An invented wash of two nodes at one instant, and the same as the router's portions."""
    world = base()
    wash = wfx.with_wash(world, ["A", "B"], [(TAKEOVER_T, n, f, b) for n, f, b in WASHES])
    router = routed(
        world,
        inlets=("wa", "wb"),
        sinks=("drain",),
        collectors=(),
        links=(("A", "drain"), ("B", "drain"), ("wa", "A"), ("wb", "B")),
        inlet_mM={("wa", S): WASHES[0][2][S], ("wb", S): WASHES[1][2][S]},
        events=[
            (
                TAKEOVER_T,
                [
                    ("A", "drain", {"fraction": 1.0}),
                    ("wa", "A", {"fraction": 1.0}),
                    ("B", "drain", {"fraction": 3 / 7}),
                    ("wb", "B", {"fraction": 3 / 7}),
                ],
            )
        ],
    )
    return wash, router


MEANINGS = {  # The takeover map's eight required meanings (A-FORMS, A3).
    "wash_last_sample_fmol": "routing_last_removed_fmol",
    "wash_last_supply_fmol": "routing_last_supplied_fmol",
    "wash_last_mixing_heat_pJ": "routing_last_mixing_heat_pJ",
    "wash_collected_fmol": "routing_removed_fmol",
    "wash_supplied_fmol": "routing_supplied_fmol",
    "wash_mixing_heat_pJ": "routing_mixing_heat_pJ",
    "wash_sample_free_energy_pJ": "routing_removed_free_energy_pJ",
    "wash_buffer_free_energy_pJ": "routing_supplied_free_energy_pJ",
    "wash_energy_magnitude_pJ": "routing_energy_magnitude_pJ",
}


def test_a_wash_redeclared_as_portions_books_the_washs_bits_in_numpy():
    """The router's wash-form exchange against wash_schedule.apply_events on one invented pre-event
    state, bit for bit: every mapped record (ion rows included), the increments, @3's ledger terms
    and magnitudes, at a whole exchange and a 3/7 one at one instant."""
    wash_raw, router_raw = washed_pair()
    _, wash_model, wash_state, wash_control, wash_p = bound_world(wash_raw, TAKEOVER_T)
    _, router_model, router_state, router_control, router_p = bound_world(router_raw, TAKEOVER_T)
    rng = np.random.default_rng(11)
    increment = rng.uniform(-0.2, 0.2, wash_state.extracellular_amount_increment.shape)
    increment *= np.abs(np.asarray(wash_p.extracellular_amount_reference))
    wash_state = wash_state._replace(extracellular_amount_increment=increment)
    router_state = router_state._replace(extracellular_amount_increment=increment)
    wash_op, router_op = OPERATORS[ws.LAW_ID], ROUTER
    wash_new, wash_ok = wash_op.event(wash_state, wash_control, wash_p, xp=np)
    router_new, router_ok = router_op.event(router_state, router_control, router_p, xp=np)
    assert bool(wash_ok) and bool(router_ok)
    bits = lambda v: np.asarray(v).tobytes()  # noqa: E731
    assert bits(router_new.extracellular_amount_increment) == bits(
        wash_new.extracellular_amount_increment
    )
    assert bits(wash_new.extracellular_amount_increment) != bits(increment)  # It acted.
    for wash_name, router_name in MEANINGS.items():
        assert bits(getattr(router_new, router_name)) == bits(getattr(wash_new, wash_name)), (
            router_name
        )
    s, o = increment.shape

    def terms(op, row, p):
        result = dict(outside=np.zeros((s, o)), total=np.zeros(s), energy=0.0)
        result, _ = op.ledger_terms(result, row, p, xp=np)
        magnitudes = op.magnitude_terms(
            [None, np.zeros((s, o)), np.zeros(s)] + [None] * 7, row, p, xp=np
        )
        return [
            result["outside"],
            result["total"],
            result["energy"],
            magnitudes[1],
            magnitudes[2],
            magnitudes[6],
        ]

    for a, b in zip(
        terms(router_op, router_new, router_p), terms(wash_op, wash_new, wash_p), strict=True
    ):
        assert bits(a) == bits(b)
    ledgers = router_op.own_ledgers(router_new, router_p, xp=np)
    assert bits(ledgers["routing_ions"]) == bits(np.zeros((s, o)))  # One expression (D266).
    # The ninth meaning (amendment 7, item 14): the ion ledger's error, the wash's own expression.
    assert bits(ledgers["routing_ions"]) == bits(
        wash_op.own_ledgers(wash_new, wash_p, xp=np)["wash_ions"]
    )
    assert bits(router_op.own_magnitudes(router_new, router_p, xp=np)[2]) == bits(
        wash_op.own_magnitudes(wash_new, wash_p, xp=np)[0]
    )
    assert abs(float(ledgers["routing_volume"])) <= 4 * EPS * 3.0
    assert np.max(np.abs(ledgers["routing_material"])) <= 8 * EPS * 10.0


# ------------------------------------------------------------------ flows and portions, in NumPy

RT = (
    1e-3 * 8.314462618153241 * 310.0
)  # pJ/fmol at the fixtures' 310 K (cells.laws.electrochemistry.R).


def series(result, spec, node, species=S):
    """A compiled run's amounts of `species` at an outside node, one per saved row."""
    _, p = get_model(spec.model).initial_values(spec)
    outside = [c.id for c in spec.model.extracellular]
    row = list(spec.model.species_ids).index(species)
    j = outside.index(node)
    reference = np.asarray(p.extracellular_amount_reference)[row, j]
    return reference + np.asarray(result.history.extracellular_amount_increment)[:, row, j]


def bits(value):
    return np.asarray(value).tobytes()


def node_amount(state, p, spec, node, species=S):
    outside = [c.id for c in spec.model.extracellular]
    row = list(spec.model.species_ids).index(species)
    j = outside.index(node)
    return float(
        p.extracellular_amount_reference[row, j] + state.extracellular_amount_increment[row, j]
    )


def half_steps(state, control, p, dt, count):
    for _ in range(count):
        state, ok = ROUTER.half_step(state, dt / 2, control, p, xp=np)
        assert bool(ok)
    return state


def chemical(n, v):
    return RT * n * (math.log(n / v) - 1.0)


def test_a_flow_follows_the_chain_and_its_heat_is_the_state_function_balance():
    """The router's half-steps alone (no inner step: nothing else moves S here), at an invented
    chain of 3 and 1.5 pL wells at 0.6 pL/s and a 2e-3 mM inlet: amounts within the bound of the
    closed form, the collector's volume Q t, and the total heat equal to the free energy lost."""
    q, dt, steps, x = 0.6, 0.5, 12, 2e-3
    raw = routed(
        base(), flows={("I", "A"): q, ("A", "B"): q, ("B", "K"): q}, inlet_mM={("I", S): x}
    )
    spec, model, state, control, p = bound_world(raw, 0.0)
    rt = 1e-3 * lr.R * float(p.temperature)
    start = (node_amount(state, p, spec, "A"), node_amount(state, p, spec, "B"))
    end = half_steps(state, control, p, dt, 2 * steps)
    t = dt * steps
    want = two_rate(t, (3.0, 1.5), q, start, x)
    total = start[0] + start[1] + q * x * t
    got = [node_amount(end, p, spec, "A"), node_amount(end, p, spec, "B")]
    row = list(spec.model.species_ids).index(S)
    got.append(float(end.routing_collector_fmol[row, 0]))
    assert np.max(np.abs(np.array(got) - want)) <= bound(steps, 2, total) + 8 * EPS * total
    assert abs(float(end.routing_collector_volume_pL[0]) - q * t) <= 64 * EPS * q * t
    heat = float(np.sum(end.routing_mixing_heat_pJ) + np.sum(end.routing_collector_mixing_heat_pJ))
    lost = (
        sum(rt / RT * chemical(n, v) for n, v in zip(start, (3.0, 1.5), strict=True))
        - sum(rt / RT * chemical(n, v) for n, v in zip(got[:2], (3.0, 1.5), strict=True))
        + float(end.routing_inlet_free_energy_pJ[0])
        - float(end.routing_collector_free_energy_pJ[0])
    )
    assert heat > 0 and abs(heat - lost) <= 1e-12 * rt * total * 10
    assert np.all(np.diff([0.0, heat]) >= 0)


def test_flow_off_is_the_start_state_and_a_uniform_stream_loses_nothing():
    q0 = routed(base(), flows={("I", "A"): 0.0, ("A", "B"): 0.0, ("B", "K"): 0.0})
    _, _, state, control, p = bound_world(q0, 0.0)
    end = half_steps(state, control, p, 0.5, 4)
    assert all(
        np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in zip(end, state, strict=True)
    )
    c = 0.7
    uniform = routed(
        base(concentrations={"A": c, "B": c}),
        flows={("I", "A"): 0.6, ("A", "B"): 0.6, ("B", "K"): 0.6},
        inlet_mM={("I", S): c},
    )
    spec, _, state, control, p = bound_world(uniform, 0.0)
    end = half_steps(state, control, p, 0.5, 16)
    held = node_amount(state, p, spec, "A") + node_amount(state, p, spec, "B")
    heat = float(np.sum(end.routing_mixing_heat_pJ) + np.sum(end.routing_collector_mixing_heat_pJ))
    assert 0.0 <= heat <= (16 * EPS) ** 2 * RT * (held + 0.6 * 4.0 * c) * 9


def delivered(order):
    """An invented collector fed by two portion events from two inlets: 2 pL at 0.5 mM and 1 pL at
    2.0 mM, in `order`, with no node (the registered collector's volumes and levels are others)."""
    portions = {"P1": ("P1", "K", {"volume_pL": 2.0}), "P2": ("P2", "K", {"volume_pL": 1.0})}
    raw = routed(
        base(),
        nodes=(),
        inlets=("P1", "P2"),
        collectors=("K",),
        links=(("P1", "K"), ("P2", "K")),
        inlet_mM={("P1", S): 0.5, ("P2", S): 2.0},
        events=[(1.0, [portions[order[0]]]), (2.0, [portions[order[1]]])],
    )
    spec, model, state, _, p = bound_world(raw, 0.0)
    rows = []
    for t in (1.0, 2.0):
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [t])))
        state, ok = ROUTER.event(state, control, p, xp=np)
        assert bool(ok)
        rows.append(state)
    return spec, p, rows


def test_the_growing_collector_takes_its_first_portion_as_it_is_and_pools_the_next():
    """The first portion into zero volume is taken as it is (its loss +0.0); the second pools by
    the fill form, here RT ln 2 in either order, its resident and arriving terms swapped by the
    order."""
    for order, (resident, arriving) in (
        (("P1", "P2"), (2 * (0.5 * math.log(0.5) + 0.5), 2 * math.log(2) - 1)),
        (("P2", "P1"), (2 * math.log(2) - 1, 2 * (0.5 * math.log(0.5) + 0.5))),
    ):
        spec, p, (first_row, second) = delivered(order)
        rt = 1e-3 * lr.R * float(p.temperature)
        assert (
            np.asarray(first_row.routing_collector_last_loss_pJ).tobytes() == np.zeros(1).tobytes()
        )
        assert float(first_row.routing_collector_mixing_heat_pJ[0]) == 0.0
        row = list(spec.model.species_ids).index(S)
        assert float(second.routing_collector_fmol[row, 0]) == 3.0
        assert float(second.routing_collector_volume_pL[0]) == 3.0
        loss = float(second.routing_collector_last_loss_pJ[0])
        assert abs(loss - rt * math.log(2)) <= 32 * EPS * rt * 3.0
        assert (
            abs(float(second.routing_collector_last_resident_pJ[0]) - rt * resident)
            <= 32 * EPS * rt * 3.0
        )
        assert (
            abs(float(second.routing_collector_last_arriving_pJ[0]) - rt * arriving)
            <= 32 * EPS * rt * 3.0
        )
        stored = rt * 3.0 * (math.log(1.0) - 1.0)
        assert abs(float(second.routing_collector_free_energy_pJ[0]) - stored) <= 8 * EPS * rt * 3.0


def test_a_general_event_draws_from_the_state_before_it_and_closes_its_books():
    """Two draws into one collector and two refills at one instant (FR-37's uneven draw in the
    router's own form, at invented volumes): every portion from the state before the event, each
    node's kept part the exact remainder, and the heat the free energy lost."""
    raw = routed(
        base(),
        inlets=("I",),
        collectors=("K",),
        links=(("A", "K"), ("B", "K"), ("I", "A"), ("I", "B")),
        inlet_mM={("I", S): 1e-6},
        events=[
            (
                1.0,
                [
                    ("A", "K", {"fraction": 0.75}),
                    ("I", "A", {"fraction": 0.75}),
                    ("B", "K", {"volume_pL": 0.375}),
                    ("I", "B", {"volume_pL": 0.375}),
                ],
            )
        ],
    )
    spec, model, state, _, p = bound_world(raw, 0.0)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
    a0, b0 = node_amount(state, p, spec, "A"), node_amount(state, p, spec, "B")
    new, ok = ROUTER.event(state, control, p, xp=np)
    assert bool(ok)
    rt = 1e-3 * lr.R * float(p.temperature)
    a1, b1 = node_amount(new, p, spec, "A"), node_amount(new, p, spec, "B")
    assert abs(a1 - (0.25 * a0 + 0.75 * 3.0 * 1e-6)) <= 4 * EPS * a0
    assert abs(b1 - (0.75 * b0 + 0.375 * 1e-6)) <= 4 * EPS * b0
    row = list(spec.model.species_ids).index(S)
    k = float(new.routing_collector_fmol[row, 0])
    assert abs(k - (0.75 * a0 + 0.25 * b0)) <= 4 * EPS * (a0 + b0)
    assert float(new.routing_collector_volume_pL[0]) == 2.25 + 0.375
    heat = float(np.sum(new.routing_mixing_heat_pJ) + new.routing_collector_mixing_heat_pJ[0])
    lost = (
        rt / RT * (chemical(a0, 3.0) + chemical(b0, 1.5) - chemical(a1, 3.0) - chemical(b1, 1.5))
        + float(new.routing_inlet_free_energy_pJ[0])
        - float(new.routing_collector_free_energy_pJ[0])
    )
    assert heat > 0 and abs(heat - lost) <= 64 * EPS * rt * (a0 + b0) * 10
    assert int(new.routing_events_applied[0]) == 1
    again, ok = ROUTER.event(new, control, p, xp=np)  # Applied once: the count is spent.
    assert bool(ok) and all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(again, new, strict=True)
    )
    stale = new._replace(routing_events_applied=np.zeros(1, dtype=np.int64) + 5)
    assert not bool(ROUTER.event(stale, control, p, xp=np)[1])
    assert lr.refusal_condition(stale, control, p, 0.5)[0] == lr.STALE


def test_a_mixed_event_keeps_each_parts_latest_records():
    """An exchange in the wash's form at A and a general draw from B into a collector at one
    instant: A's latest records are the exchange's alone, bit for bit, and B's the draw's (the
    general part writes only the nodes its own portions touch)."""
    exchange = [("A", "drain", {"fraction": 0.5}), ("I", "A", {"fraction": 0.5})]
    draw = [("B", "K", {"fraction": 0.25}), ("I", "B", {"fraction": 0.25})]

    def applied(portions):
        raw = routed(
            base(),
            inlets=("I",),
            sinks=("drain",),
            collectors=("K",),
            links=(("A", "drain"), ("I", "A"), ("B", "K"), ("I", "B")),
            inlet_mM={("I", S): 1e-6},
            events=[(1.0, portions)],
        )
        spec, model, state, _, p = bound_world(raw, 0.0)
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
        new, ok = ROUTER.event(state, control, p, xp=np)
        assert bool(ok)
        return spec, new

    spec, mixed = applied(exchange + draw)
    _, alone = applied(exchange)
    outside = [c.id for c in spec.model.extracellular]
    a, b = outside.index("A"), outside.index("B")
    row = list(spec.model.species_ids).index(S)
    for name in ("routing_last_removed_fmol", "routing_last_supplied_fmol"):
        assert getattr(mixed, name)[:, a].tobytes() == getattr(alone, name)[:, a].tobytes()
        assert getattr(mixed, name)[row, b] > 0 == getattr(alone, name)[row, b]
    heat = mixed.routing_last_mixing_heat_pJ
    assert heat[a].tobytes() == alone.routing_last_mixing_heat_pJ[a].tobytes() and heat[a] > 0
    assert float(mixed.routing_collector_last_volume_pL[0]) == 0.375


# ------------------------------------------------------------------ FR-54, item 3: the faced node

SLOW_FACE = (("face_AB", "A", "B", 1e-11, 1e-5),)  # PA = D A / L = 0.1 pL/s with the fixture's D.
EXACT = {"faces": lr.EXACT_HEAT}


def faced(
    fraction=0.25, buffer_mM=0.02, bookings=None, nodes=(("A", 3.0), ("B", 3.0)), time=1.0, **kw
):
    """Two invented wells joined by one face carrying S, a part of well A exchanged at 1 s with
    buffer (a sink and an inlet): 9 and 1 fmol, a quarter exchange (none of the registration's)."""
    raw = base(nodes=nodes, faces=SLOW_FACE, concentrations={"A": 3.0, "B": 1 / 3}, **kw)
    if bookings:
        raw["model"]["heat_bookings"] = dict(bookings)
    return routed(
        raw,
        nodes=("A",),
        inlets=("buffer",),
        sinks=("sample",),
        collectors=(),
        links=(("A", "sample"), ("buffer", "A")),
        inlet_mM={("buffer", S): buffer_mM},
        events=[
            (
                time,
                [("A", "sample", {"fraction": fraction}), ("buffer", "A", {"fraction": fraction})],
            )
        ],
    )


def exchange_heat(n, v, f, x, rt):
    """LAWS §3's H_ev at 50 digits: RT [(1 - f) n ln(c/c') + f V x ln(x/c')]."""
    with localcontext() as context:
        context.prec = 50
        n, v, f, x = (Decimal(z) for z in (n, v, f, x))
        c = n / v
        mixed = ((1 - f) * n + f * v * x) / v
        return float(Decimal(rt) * ((1 - f) * n * (c / mixed).ln() + f * v * x * (x / mixed).ln()))


@pytest.mark.parametrize("bookings", [None, EXACT], ids=["default heat", "exact heat"])
def test_an_exchange_at_a_faced_node_is_admitted_for_the_lifts_form(bookings):
    """FR-54's target on the event map, at invented wells (9 and 1 fmol, a quarter exchange): the
    sample is f times the amount just before, the refill f V c_buf, the far well bit for bit, and
    the refill's heat LAWS §3's form at 50 digits; under either heat, by rule, with no opt-in
    key."""
    spec, model, state, _, p = bound_world(faced(bookings=bookings), 0.0)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
    before = node_amount(state, p, spec, "A")
    assert before == 9.0 and node_amount(state, p, spec, "B") == 1.0
    new, ok = ROUTER.event(state, control, p, xp=np)
    assert bool(ok)
    outside = [c.id for c in spec.model.extracellular]
    row, a, b = list(spec.model.species_ids).index(S), outside.index("A"), outside.index("B")
    assert float(new.routing_last_removed_fmol[row, a]) == 0.25 * 9.0
    assert float(new.routing_last_supplied_fmol[row, a]) == 0.25 * 3.0 * 0.02
    after = node_amount(new, p, spec, "A")
    assert abs(after - (0.75 * 9.0 + 0.25 * 3.0 * 0.02)) <= 2 * EPS * 9.0
    far = (new.extracellular_amount_increment[:, b], state.extracellular_amount_increment[:, b])
    assert far[0].tobytes() == far[1].tobytes()
    rt = 1e-3 * lr.R * float(p.temperature)
    heat = float(new.routing_last_mixing_heat_pJ[a])
    assert abs(heat - exchange_heat(9.0, 3.0, 0.25, 0.02, rt)) <= 64 * EPS * rt * 9.0 * 4


FACE_REFUSALS = {
    "a second neutral species on the face": (
        lambda raw: raw["model"]["faces"][0]["diffusivity_m2_per_s"].update(Q=1e-10),
        lr.FACE_FORM,
    ),
    "an ion on the face": (
        lambda raw: raw["model"]["faces"][0]["diffusivity_m2_per_s"].update(K=1e-10),
        lr.FACE_FORM,
    ),
    "a second face at the node": (
        lambda raw: (
            raw["model"]["faces"].append(
                dict(raw["model"]["faces"][0], id="face_A_bath", receiver="bath")
            ),
            raw["execution"].update(face_capacity=2),
        ),
        lr.FACE_FORM,
    ),
    "a patch carrying the species": (permeable("contact_A", S), lr.SURFACE),
}


def with_q(raw):
    from cells.registry.inventory_species import add_inventory_species

    return add_inventory_species(
        raw, "Q", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
    )


@pytest.mark.parametrize("case", sorted(FACE_REFUSALS))
def test_everything_else_at_a_faced_node_stays_refused_by_name(case):
    edit, name = FACE_REFUSALS[case]
    raw = faced()
    if "second neutral" in case:
        raw = routed(
            with_q(
                base(
                    nodes=(("A", 3.0), ("B", 3.0)),
                    faces=SLOW_FACE,
                    concentrations={"A": 3.0, "B": 1 / 3},
                )
            ),
            nodes=("A",),
            inlets=("buffer",),
            sinks=("sample",),
            collectors=(),
            links=(("A", "sample"), ("buffer", "A")),
            events=[
                (1.0, [("A", "sample", {"fraction": 0.25}), ("buffer", "A", {"fraction": 0.25})])
            ],
        )
    raw = edited(raw, edit)
    with pytest.raises(ConfigError) as refused:
        parse_spec(raw)
    assert lr.refusal_name(str(refused.value)) == name, str(refused.value)


def test_the_default_heats_exchange_is_held_to_q7_and_named_and_a_faced_flow_is_refused():
    """Under the default face heat: kh above 0.2 is refused at parse with its kh, admitted under
    the exact heat; a whole exchange with a clean buffer leaves chi far above 0.25, so the step is
    refused and refusal_condition names it with chi and kh. A flow at a faced node: refused under
    the default heat, admitted under the exact heat for the lift's form (the lift of FR-57's arm
    6)."""
    one_pL = dict(nodes=(("A", 1.0), ("B", 1.0)), dt=1.25, end=5.0, time=2.5)  # kh = 0.2 × 1.25.
    with pytest.raises(ConfigError) as refused:
        parse_spec(faced(**one_pL))
    message = str(refused.value)
    assert lr.refusal_name(message) == lr.EVENT_DOMAIN and "kh = 0.2499" in message
    parse_spec(faced(**one_pL, bookings=EXACT))
    spec, model, state, _, p = bound_world(faced(fraction=1.0, buffer_mM=1e-9), 0.0)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
    assert not bool(ROUTER.event(state, control, p, xp=np)[1])
    name, details = lr.refusal_condition(state, control, p, spec.execution.dt)
    assert name == lr.EVENT_DOMAIN and "chi = " in details and "kh = " in details
    raw = flow_chain(faces=SLOW_FACE)
    with pytest.raises(ConfigError) as refused:
        parse_spec(raw)  # The default heat: refused at a flow's faced nodes, lift or not.
    assert lr.refusal_name(str(refused.value)) == lr.FACED_FLOW
    raw["model"]["heat_bookings"] = dict(EXACT)
    parse_spec(raw)  # The lift: a flow at a faced node under the exact heat (FR-57's arm 6).


# ------------------------------------------------------------------ FR-54, item 2: a stop's numbers

from cells.execution import errors  # noqa: E402
from cells.execution.errors import NumericalError  # noqa: E402
from cells.models import surface_pump  # noqa: E402

NUMBER = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


def m1(message, ledger, unit):
    """(residual, tolerance) of a ledger's clause in the registered form (M1, amendment 5's V6)."""
    import re

    pattern = rf"(?<![A-Za-z0-9_]){ledger} ledger: residual ({NUMBER}) {unit}, "
    found = re.search(pattern + rf"tolerance ({NUMBER}) {unit}", message)
    assert found, message
    return float(found.group(1)), float(found.group(2))


def test_no_head_holds_the_separator_and_a_check_is_named_by_its_whole_head():
    heads = [surface_pump.DOMAIN_MESSAGE, surface_pump.DISSIPATION_MESSAGE]
    heads += [surface_pump.LEDGER_MESSAGE + name for name in surface_pump.LEDGERS]
    heads += [op.LEDGER_MESSAGE + name for op in OPERATORS.values() for name in op.LEDGERS]
    assert all(errors.HEAD_SEPARATOR not in head for head in heads)
    checks = ("electrode", "electrode_work", "energy")
    message = errors.stop_message(surface_pump.LEDGER_MESSAGE + "electrode_work", ["x"], step=3)
    found = errors.failed_check(message, checks, surface_pump.device_failure_message)
    assert found == "electrode_work"  # A bare prefix would name "electrode" (D424).
    assert errors.failed_check("Other failure", checks, surface_pump.device_failure_message) is None


def test_a_stop_names_every_failing_ledger_on_its_row_with_its_numbers(monkeypatch):
    """P8's event seam zeroed on an invented exchange (no heat booked): @3's energy ledger stops
    on the event's row, its residual the missing heat (M2's reading); a record planted on the same
    row also fails the router's own material ledger, and the one message names both, each in M1's
    form, the head the first failing ledger's, as today's; a heat falling on that row is named
    beside the energy ledger (the lead's M1 ruling: neither failure hides the other)."""
    spec, model, state, _, p = bound_world(faced(bookings=EXACT), 0.0)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
    honest, _ = ROUTER.event(state, control, p, xp=np)
    missing = float(np.sum(honest.routing_mixing_heat_pJ))
    monkeypatch.setattr(lr, "event_heat", lambda heat, *, xp: xp.zeros_like(heat))
    planted, ok = ROUTER.event(state, control, p, xp=np)
    assert bool(ok) and float(np.sum(planted.routing_mixing_heat_pJ)) == 0.0
    rows = type(state)(*(np.stack([a, b]) for a, b in zip(state, planted, strict=True)))
    with pytest.raises(NumericalError) as stopped:
        model.check_values(rows, spec, steps=[0, 1])
    message = str(stopped.value)
    assert errors.message_head(message) == surface_pump.LEDGER_MESSAGE + "energy"
    residual, tolerance = m1(message, "energy", "pJ")
    assert abs(residual) > tolerance > 0 and abs(abs(residual) - missing) <= tolerance
    sink = planted.routing_sink_fmol.copy()
    sink[list(spec.model.species_ids).index(S), 0] += 1.0  # A record the books do not hold.
    both = rows._replace(routing_sink_fmol=np.stack([state.routing_sink_fmol, sink]))
    with pytest.raises(NumericalError) as stopped:
        model.check_values(both, spec, steps=[0, 1])
    message = str(stopped.value)
    assert errors.message_head(message) == surface_pump.LEDGER_MESSAGE + "energy"
    m1(message, "energy", "pJ")
    residual, tolerance = m1(message, "routing_material", "fmol")
    assert abs(residual) > tolerance > 0 and message.endswith("accepted step 1")
    field = model.DISSIPATION_FIELDS[0]
    start = np.asarray(getattr(state, field), dtype=float)
    fallen = np.array(getattr(planted, field), dtype=float, copy=True)
    fallen.flat[0] = start.flat[0] - (10 * missing + 1.0)  # A fall well beyond its 1e-12 pJ.
    heats = rows._replace(**{field: np.stack([start, fallen])})
    with pytest.raises(NumericalError) as stopped:
        model.check_values(heats, spec, steps=[0, 1])
    message = str(stopped.value)
    assert errors.message_head(message) == surface_pump.LEDGER_MESSAGE + "energy"
    m1(message, "energy", "pJ")
    residual, tolerance = m1(message, "dissipation", "pJ")
    assert residual < -tolerance < 0 and f"element {field}[" in message


# ------------------------------------------------------------------ D327: what the router admits

DRAIN_EVENT = dict(
    sinks=("drain",),
    collectors=(),
    links=(("A", "drain"), ("I", "A")),
    events=[(1.0, [("A", "drain", {"fraction": 0.5}), ("I", "A", {"fraction": 0.5})])],
)


def test_the_router_admits_its_partners_only_and_each_with_its_check():
    """D327's sweep (validation/liquid_routing/d327_sweep.py) lists what parses beside the router.
    Its partners: the reactions beside events (a wash-form exchange at their node; at a flow's node
    the router's sole rows refuse them, REFUSALS); private sites beside events at their node, the
    router's event leaving the site fields bit for bit, and beside a flow at a node no link touches
    (F7's form); an inlet below a ligand's trace refused by name. The label owner's check is the
    label path's rows (below, and test_liquid_routing_labels.py). Every other law is refused by
    name (REFUSALS' turnover). The
    event's rows: the partner's own fields bit for bit, and the reactions' product Q exchanged at A
    as any neutral species (half kept, half the inlet's level)."""
    for raw, prefix in (
        (routed(with_reaction(base()), **DRAIN_EVENT), "reaction_"),
        (routed(with_sites(base()), **DRAIN_EVENT), "site_"),
    ):
        spec, model, state, _, p = bound_world(raw, 0.0)
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
        new, ok = ROUTER.event(state, control, p, xp=np)
        assert bool(ok)
        own = [name for name in model.STATE_TYPE._fields if name.startswith(prefix)]
        assert own and all(
            np.asarray(getattr(new, n)).tobytes() == np.asarray(getattr(state, n)).tobytes()
            for n in own
        )
        if prefix == "reaction_":
            before, after = (node_amount(x, p, spec, "A", species="Q") for x in (state, new))
            want = 0.5 * before + 0.5 * 3.0 * 1e-9  # routed's default inlet level, 1e-9 mM.
            assert abs(after - want) <= 4 * EPS * max(before, want)
    parse_spec(
        routed(
            with_sites(base(nodes=(("A", 3.0), ("B", 1.5), ("C", 1.0))), node="C"),
            flows={("I", "A"): 0.6, ("A", "B"): 0.6, ("B", "K"): 0.6},
        )
    )
    with pytest.raises(ConfigError) as refused:
        parse_spec(
            routed(with_sites(base()), flows={("I", "A"): 0.6, ("A", "B"): 0.6, ("B", "K"): 0.6})
        )
    assert lr.refusal_name(str(refused.value)) == lr.FLOW_WRITER  # Binding at a flow's node.
    with pytest.raises(ConfigError) as refused:
        parse_spec(routed(with_sites(base()), **DRAIN_EVENT, inlet_mM={("I", S): 1e-15}))
    assert lr.refusal_name(str(refused.value)) == lr.INLET  # Below the ligand's trace.


# ------------------------------------------------------------------ FR-57: the label path

from cells.numerics import label_shares as ls  # noqa: E402
from cells.operators.contract import EXCHANGED, LiquidExchange  # noqa: E402
from tests.unit.test_neutral_arrival_labels import with_labels  # noqa: E402

TAG = 1  # The labels' order: ["base", "tag"].


def labelled_chain(window=False):
    """The chain I -> A -> B -> K at 0.6 pL/s, its inlet at 2e-3 mM, with S labelled in A alone
    (A's whole S "tag", B's the base), and with `window` the tag's window open from t = 0, so that
    a buffer joining an open window's label would show."""
    raw = routed(
        base(), flows={("I", "A"): 0.6, ("A", "B"): 0.6, ("B", "K"): 0.6}, inlet_mM={("I", S): 2e-3}
    )
    arrivals = [(S, [(0.0, "tag")])] if window else ()
    return with_labels(raw, [(S, ["base", "tag"], {"A": {"tag": 1.0}})], arrivals)


def windowed_exchange(shares, n0, removed, supplied, present, transfers, lost, *, xp):
    """Plant 11's second case: the exact map with the inlets' liquid joining the label in force (the
    open window's tag) instead of the base."""
    arriving, leaving = ls.carried(shares, transfers, xp=xp)
    out = removed + leaving + (0.0 if lost is None else lost)
    x = np.maximum(n0 - out, 0.0)[:, None, :] * shares + arriving
    x[:, TAG, :] += supplied
    total = x.sum(axis=1)
    return np.where(
        (total > 0)[:, None, :], x / np.where(total > 0, total, 1.0)[:, None, :], shares
    )


@pytest.mark.parametrize(
    "plant, window",
    [
        (None, False),
        (None, True),
        ("a carried portion at its destination's shares", False),
        ("an inlet at the open window", True),
        ("a collector's portion at its outlet's shares", False),
    ],
)
def test_a_labelled_half_step_carries_each_portion_at_its_origins_shares(
    plant, window, monkeypatch
):
    """FR-57 (docs/LIQUID_ROUTING_DESIGN.md §3.5) on the labelled chain, in NumPy: the labelled
    half-step's state and validity are the unlabelled call's, bit for bit; its report's portions
    are route's, so the exact map gives each node's label materials as P's portions of the start
    materials (A's kept tag; B's kept base, A's tag carried in, the inlet's base supplied) and the
    collector's record by origin: what reached K from A at A's shares, from B at B's, from the inlet
    at the base, within a few ulps; the tag is conserved. Plant 11's three cases each fail: a
    carried portion at its destination's shares, an inlet at the open window's label, and a
    collector's portion at its outlet node's shares (B's), which leaves the collector without A's
    tag."""
    raw = labelled_chain(window=window)  # Open or not, the inlets' liquid joins the base.
    spec, model, state, control, p = bound_world(raw, 0.0)
    owner, h = model.label_owner, 0.5 * spec.execution.dt
    labels = owner.labels(control, p)
    plain, ok = ROUTER.half_step(state, h, control, p, xp=np)
    new, labelled_ok, report = ROUTER.half_step(state, h, control, p, xp=np, labels=labels)
    assert all(
        np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in zip(plain, new, strict=True)
    )
    assert bool(ok) and bool(labelled_ok)
    outside = [c.id for c in spec.model.extracellular]
    a, b, s = outside.index("A"), outside.index("B"), list(spec.model.species_ids).index(S)
    if plant == "a carried portion at its destination's shares":
        honest = ls.carried

        def at_destination(shares, transfers, *, xp):
            swapped = [(amount, destination, destination) for amount, _, destination in transfers]
            into, _ = honest(shares, swapped, xp=xp)
            return into, honest(shares, transfers, xp=xp)[1]

        monkeypatch.setattr(ls, "carried", at_destination)
    elif plant == "an inlet at the open window":
        monkeypatch.setattr(ls, "routed_exchange", windowed_exchange)
    elif plant == "a collector's portion at its outlet's shares":
        amount, source, destination = report.collected
        report = report._replace(collected=(amount, np.where(source >= 0, b, source), destination))
    after = owner.advance(state, new, report, p, xp=np, kind=EXCHANGED)
    n0 = _amounts(state, p)[s]
    n1 = _amounts(new, p)[s]
    nodes = lp_columns(spec, p, control)  # (P's node columns [D, R], the inlet's [D, I]).
    part, inlet = nodes
    r = 2  # The routed nodes A, B in declared order, then the collector K.
    c_in = control.routing_inlet_mM[s]
    kept_a = n0[a] - (part[1, 0] + part[r, 0]) * n0[a]
    to_b, to_k_from_a, to_k_from_b = part[1, 0] * n0[a], part[r, 0] * n0[a], part[r, 1] * n0[b]
    kept_b = n0[b] - to_k_from_b
    supply_a, supply_b, supply_k = (inlet[d, 0] * c_in[0] for d in (0, 1, r))
    shares = np.asarray(after.label_outside_share)[0]
    record = np.asarray(after.label_collected_fmol)[0, :, 0]
    want = {
        "A": (supply_a, kept_a),
        "B": (kept_b + supply_b, to_b),
        "K": (to_k_from_b + supply_k, to_k_from_a),
    }
    got = {
        "A": tuple(n1[a] * shares[:, a]),
        "B": tuple(n1[b] * shares[:, b]),
        "K": tuple(record),
    }
    holds = all(
        abs(x - y) <= 16 * EPS * max(n0[a], n0[b], 1e-300)
        for k in want
        for x, y in zip(got[k], want[k], strict=True)
    )
    tag = n1[a] * shares[TAG, a] + n1[b] * shares[TAG, b] + record[TAG]
    holds &= abs(tag - n0[a]) <= 16 * EPS * n0[a]  # The tag is conserved: none leaves the world.
    assert holds == (plant is None), (plant, got, want)


def lp_columns(spec, p, control):
    """The flow segment in force's propagator, (node part [D, R], inlet part [D, I]) as bound."""
    segment = int(np.asarray(control.routing_segment)[0])
    return np.asarray(p.routing_segment_nodes[segment]), np.asarray(
        p.routing_segment_inlets[segment]
    )


def _amounts(state, p):
    return np.asarray(p.extracellular_amount_reference) + np.asarray(
        state.extracellular_amount_increment
    )


def test_an_event_books_a_sink_and_a_collector_apart():
    """One node's portions at one event, a quarter of A to a sink and a quarter to a collector, and
    half refilled from an inlet: the owner records the sink's at A's shares in
    label_outside_removed_fmol and the collector's in label_collected_fmol, each a quarter of A's
    labelled material, while route's Routed.removed lumps the two; A keeps its shares on what stays,
    and the inlet's liquid joins the base."""
    raw = routed(
        base(),
        inlets=("I",),
        sinks=("drain",),
        collectors=("K",),
        links=(("A", "drain"), ("A", "K"), ("I", "A")),
        inlet_mM={("I", S): 1e-3},
        events=[
            (1.0, [("A", "drain", {"fraction": 0.25}), ("A", "K", {"fraction": 0.25}),
                   ("I", "A", {"fraction": 0.5})]),
        ],
    )  # fmt: skip
    raw = with_labels(raw, [(S, ["base", "tag"], {"A": {"base": 0.25, "tag": 0.75}})])
    spec, model, state, _, p = bound_world(raw, 0.0)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [1.0])))
    owner = model.label_owner
    plain, ok = ROUTER.event(state, control, p, xp=np)
    new, labelled_ok, report = ROUTER.event(state, control, p, xp=np, labels=owner.rows(p))
    assert all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(plain, new, strict=True)
    )
    assert bool(ok) and bool(labelled_ok) and isinstance(report, LiquidExchange)
    after = owner.advance_event(state, new, report, control, p, kind=EXCHANGED, xp=np)
    outside = [c.id for c in spec.model.extracellular]
    a, s = outside.index("A"), list(spec.model.species_ids).index(S)
    n0 = _amounts(state, p)[s, a]
    quarter = 0.25 * n0 * np.array([0.25, 0.75])
    sink = np.asarray(after.label_outside_removed_fmol)[0, :, a]
    collected = np.asarray(after.label_collected_fmol)[0, :, 0]
    assert np.max(np.abs(sink - quarter)) <= 4 * EPS * n0  # The sink's alone, not the collector's.
    assert np.max(np.abs(collected - quarter)) <= 4 * EPS * n0
    n1 = _amounts(new, p)[s, a]
    supply = 0.5 * 3.0 * 1e-3
    material = n1 * np.asarray(after.label_outside_share)[0, :, a]
    want = 0.5 * n0 * np.array([0.25, 0.75]) + np.array([supply, 0.0])
    assert np.max(np.abs(material - want)) <= 8 * EPS * n1
    lumped = float(np.sum(np.asarray(report.removed)))  # Sinks only: a quarter of A's S.
    assert abs(lumped - 0.25 * n0) <= 4 * EPS * n0
