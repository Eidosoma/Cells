"""cells.operator.liquid_routing@1 compiled against its twins, by the runner and under its host
checks on every row (FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md §8.4). Invented worlds only (the
protocol's first-run rule): tests/unit/test_liquid_routing.py's builders.

- **An idle router** (nodes declared, no link, no schedule): every field of the world without it,
  bit for bit (D148; the lead's ruling on delta 8).
- **An exchange at a faced node** under the exact heat (FR-54, item 3): the sample is the fraction
  times the row before the event, and the rows up to the event are the no-event twin's.

Four compiles, about 60 s on one core. Their reason (D224): no other file runs a router world
against its twin through the runner (tests/unit/test_liquid_routing_runs.py runs the flow and the
takeover).
"""

import math

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.registry.models import get_model
from tests.unit import test_liquid_routing as t

S = t.S
series, bits = t.series, t.bits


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
