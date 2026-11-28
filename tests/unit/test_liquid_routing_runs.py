"""cells.operator.liquid_routing@1 compiled, by the runner and under its host checks on every row
(FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md §8.4). Invented worlds only (the protocol's first-run
rule): tests/unit/test_liquid_routing.py's builders.

- **A flow** (a chain of 3 and 1.5 pL wells at 0.6 pL/s into a collector): its rows against the
  chain's closed form within the derived bound, the collector's volume Q t, and every node's and the
  collector's heat never falling. The only compiled path through the router's split part.
- **The takeover** (Q1): a wash of two nodes at one instant, one whole and one 3/7, and the same as
  the router's portions, each run compiled: every state field both save, the nine mapped records
  and @3's ledgers on every row, bit for bit. arm 7's registered pairs are not run here.
- **An idle router** (nodes declared, no link, no schedule): every field of the world without it,
  bit for bit (D148; the lead's ruling on delta 8).
- **An exchange at a faced node** under the exact heat (FR-54, item 3): the sample is the fraction
  times the row before the event, and the rows up to the event are the no-event twin's.

Seven compiles. Their reason (D224): no other file runs the router's step through the runner; the
tier row gives the measured seconds.
"""

import math

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.registry.models import get_model
from tests.unit import test_liquid_routing as t

S = t.S


def series(result, spec, node):
    _, p = get_model(spec.model).initial_values(spec)
    outside = [c.id for c in spec.model.extracellular]
    row = list(spec.model.species_ids).index(S)
    j = outside.index(node)
    reference = np.asarray(p.extracellular_amount_reference)[row, j]
    return reference + np.asarray(result.history.extracellular_amount_increment)[:, row, j]


def bits(value):
    return np.asarray(value).tobytes()


def test_a_flow_runs_compiled_against_the_chains_closed_form():
    q, x = 0.6, 2e-3
    raw = t.routed(
        t.base(), flows={("I", "A"): q, ("A", "B"): q, ("B", "K"): q}, inlet_mM={("I", S): x}
    )
    raw["experiment"]["observation_times"] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    spec = parse_spec(raw)
    result = run(spec)  # Every row's host checks run; a failure raises.
    times = np.asarray(result.times)
    a, b = series(result, spec, "A"), series(result, spec, "B")
    start = (float(a[0]), float(b[0]))
    row = list(spec.model.species_ids).index(S)
    for k, time in enumerate(times):
        steps = round(time / spec.execution.dt)
        want = t.two_rate(float(time), (3.0, 1.5), q, start, x) if time else np.array([*start, 0.0])
        got = np.array([a[k], b[k], np.asarray(result.history.routing_collector_fmol)[k, row, 0]])
        total = sum(start) + q * x * time
        assert np.max(np.abs(got - want)) <= t.bound(max(steps, 1), 2, total) + 8 * t.EPS * total
    volume = np.asarray(result.history.routing_collector_volume_pL)[:, 0]
    assert np.max(np.abs(volume - q * times)) <= 64 * t.EPS * q * times[-1]
    heats = np.concatenate(
        [
            np.asarray(result.history.routing_mixing_heat_pJ),
            np.asarray(result.history.routing_collector_mixing_heat_pJ),
        ],
        axis=1,
    )
    assert np.all(np.diff(heats, axis=0) >= 0) and heats[-1].max() > 0


def test_a_wash_redeclared_as_portions_is_the_wash_bit_for_bit_compiled():
    wash_raw, router_raw = t.washed_pair()
    for raw in (wash_raw, router_raw):
        raw["experiment"]["observation_times"] = [0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 6.0]
    wash_spec, router_spec = parse_spec(wash_raw), parse_spec(router_raw)
    wash, router = run(wash_spec), run(router_spec)
    assert bits(wash.times) == bits(router.times)
    shared = set(wash.history._fields) & set(router.history._fields)
    assert len(shared) > 10
    for name in sorted(shared):
        assert bits(getattr(router.history, name)) == bits(getattr(wash.history, name)), name
    for wash_name, router_name in t.MEANINGS.items():
        assert bits(getattr(router.history, router_name)) == bits(getattr(wash.history, wash_name))
    models = get_model(wash_spec.model), get_model(router_spec.model)
    (_, wash_p), (_, router_p) = (
        models[0].initial_values(wash_spec),
        models[1].initial_values(router_spec),
    )
    for k in range(len(wash.times)):
        rows = [type(r.history)(*(np.asarray(v)[k] for v in r.history)) for r in (wash, router)]
        ledgers = models[0].balances(rows[0], wash_p), models[1].balances(rows[1], router_p)
        for name in ledgers[0]:
            if name == "wash_ions":
                assert bits(ledgers[1]["routing_ions"]) == bits(ledgers[0][name])
            else:
                assert bits(ledgers[1][name]) == bits(ledgers[0][name]), (k, name)


def test_an_idle_router_keeps_every_field_bit_for_bit():
    plain = t.base()
    plain["experiment"]["observation_times"] = [0.0, 3.0, 6.0]
    idle = t.routed(plain, nodes=("A", "B"), inlets=(), collectors=(), links=())
    spec = parse_spec(idle)
    assert get_model(spec.model).initial_values(spec)[1].routing_segment_nodes.shape[0] == 0
    a, b = run(parse_spec(plain)), run(spec)
    routing = lambda r: [n for n in r.history._fields if n.startswith("routing_")]  # noqa: E731
    assert not routing(a) and routing(b)  # The twin has no router; the idle world declares one.
    assert bits(a.times) == bits(b.times)
    for name in a.history._fields:
        assert bits(getattr(a.history, name)) == bits(getattr(b.history, name)), name


def test_an_exchange_at_a_faced_node_runs_under_the_exact_heat():
    raw = t.faced(bookings=t.EXACT)
    twin = t.edited(raw, lambda r: r["experiment"].update({"liquid_routing_events": []}))
    for world in (raw, twin):
        world["experiment"]["observation_times"] = [0.0, 0.5, 1.0, 1.5, 2.0, 6.0]
    spec = parse_spec(raw)
    result, none = run(spec), run(parse_spec(twin))
    times = np.asarray(result.times)
    k = int(np.flatnonzero(times == 1.0)[0])  # The row at the event's time: the state before it.
    for name in result.history._fields:  # Bit for bit up to and including that row.
        assert bits(np.asarray(getattr(result.history, name))[: k + 1]) == bits(
            np.asarray(getattr(none.history, name))[: k + 1]
        ), name
    before = series(result, spec, "A")[k]
    outside = [c.id for c in spec.model.extracellular]
    row, a = list(spec.model.species_ids).index(S), outside.index("A")
    sample = float(np.asarray(result.history.routing_last_removed_fmol)[k + 1, row, a])
    assert sample == 0.25 * before  # The sample is f times the amount just before (54.3).
    assert math.isfinite(float(np.asarray(result.history.face_dissipated_energy_pJ)[-1].sum()))
