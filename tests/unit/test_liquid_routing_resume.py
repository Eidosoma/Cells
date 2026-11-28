"""cells.operator.liquid_routing@1 resumes bit for bit (docs/LIQUID_ROUTING_DESIGN.md §3.6), on an
invented world (the protocol's first-run rule): a chain of 3 and 1.5 pL wells, still until a Q
switch at 2 s and at 0.6 pL/s from it, and a portion of 0.5 pL from an inlet into the empty
collector at 1 s, its first delivery.
- **At the portion row, 1 s**, resumed directly: the checkpoint holds the state the event acts on,
  the collector at zero volume, and the resumed first step applies the event (FR-44's cut, D352).
- **Exactly at the Q switch, 2 s**, through a written snapshot: the resumed first step leaves the
  switch under the new segment (D283's same_instant), from controls bound as the uninterrupted
  run's.
- **Mid-flow, 3 s**: the propagator's segment held, the collector filling.
Each resumed run is the uninterrupted run, bit for bit, on every field and row.

The plants, each caught (the note's §3.6):
- the restored event count one over at the portion row, so the portion is skipped;
- one short at the Q switch, so the portion is redone;
- the collector's volume restored as zero, which the router's own volume ledger refuses;
- a resumed binding whose propagator takes h in place of h/2, which the runner's checkpoint check
  refuses by the layout field's name (the checkpoint carries the bound propagator).

Four compiles: the run and the three resumes; a plant reuses its cut's program, or is refused
before one. Their reason (D224): no other file restarts across a flow, at a flow's switch or at a
portion into a collector.
"""

import dataclasses

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError, message_head
from cells.execution.runner import run
from cells.numerics import liquid_propagator
from cells.operators import liquid_routing as lr
from cells.records.io import load_snapshot, write_snapshot
from tests.unit import test_liquid_routing as t

T_EVENT, T_SWITCH, Q = 1.0, 2.0, 0.6


def world():
    raw = t.routed(
        t.base(),
        inlets=("I", "P"),
        links=(("I", "A"), ("A", "B"), ("B", "K"), ("P", "K")),
        inlet_mM={("I", t.S): 2e-3, ("P", t.S): 0.4},
        events=[(T_EVENT, [("P", "K", {"volume_pL": 0.5})])],
    )
    raw["experiment"][lr.FLOWS_KEY] = [
        {
            "from": a,
            "to": b,
            "schedule": [dict(time=0.0, rate_pL_per_s=0.0), dict(time=T_SWITCH, rate_pL_per_s=Q)],
        }
        for a, b in (("I", "A"), ("A", "B"), ("B", "K"))
    ]
    raw["experiment"]["observation_times"] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    return raw


def same(resumed, full, start):
    return all(
        np.asarray(a).tobytes() == np.asarray(b)[start:].tobytes()
        for a, b in zip(resumed.history, full.history, strict=True)
    )


def test_a_routed_run_resumes_bit_for_bit_at_a_portion_and_at_a_flows_switch(tmp_path, monkeypatch):
    """The module docstring's cuts and plants."""
    full = run(parse_spec(world()))
    spec = full.spec
    times = np.asarray(full.times)
    at_event = full.checkpoint_at(times[int(np.argmin(np.abs(times - T_EVENT)))])
    assert int(at_event.state.routing_events_applied[0]) == 0
    assert float(at_event.state.routing_collector_volume_pL[0]) == 0.0  # Zero, not a trace.
    resumed = run(spec, at_event)
    assert same(resumed, full, at_event.step_index)
    skipped = dataclasses.replace(
        at_event, state=at_event.state._replace(routing_events_applied=np.ones(1, dtype=np.int64))
    )
    caught = run(spec, skipped)  # It completes: no refusal catches it, the comparison does.
    assert not same(caught, full, at_event.step_index)
    at_switch = full.checkpoint_at(times[int(np.argmin(np.abs(times - T_SWITCH)))])
    write_snapshot(tmp_path / "checkpoint", spec, at_switch)
    loaded = load_snapshot(tmp_path / "checkpoint")
    resumed = run(loaded.spec, loaded.checkpoint)
    assert same(resumed, full, at_switch.step_index)
    state = loaded.checkpoint.state
    redone = dataclasses.replace(
        loaded.checkpoint, state=state._replace(routing_events_applied=np.zeros(1, dtype=np.int64))
    )
    caught = run(loaded.spec, redone)  # The portion again, at the resumed first step.
    assert not same(caught, full, at_switch.step_index)
    emptied = dataclasses.replace(
        loaded.checkpoint, state=state._replace(routing_collector_volume_pL=np.zeros(1))
    )
    with pytest.raises(NumericalError) as refused:
        run(loaded.spec, emptied)
    assert message_head(str(refused.value)) == lr.LEDGER_MESSAGE + "routing_volume"
    mid_flow = full.checkpoint_at(3.0)
    assert float(mid_flow.state.routing_collector_volume_pL[0]) > 0.5  # The portion and the flow.
    assert same(run(spec, mid_flow), full, mid_flow.step_index)
    honest = liquid_propagator.propagator
    monkeypatch.setattr(
        liquid_propagator,
        "propagator",
        lambda volumes, c, nodes, inlets, half: honest(volumes, c, nodes, inlets, 2 * half),
    )
    with pytest.raises(ConfigError, match="Checkpoint layout routing_segment_nodes does not match"):
        run(loaded.spec, loaded.checkpoint)  # P(h) bound for each half-step.
