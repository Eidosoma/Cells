"""cells.operator.liquid_routing@1 beside the label owner, compiled, by the runner and under its
host checks on every row (FR-57; docs/LIQUID_ROUTING_DESIGN.md §3.5). Invented worlds only (the
protocol's first-run rule): tests/unit/test_liquid_routing.py's builders.

- **A flow and a general event, labelled and not:** the chain I -> A -> B -> K at 0.6 pL/s with S
  labelled in A alone, and at 2 s a quarter of B drawn into K and refilled from the inlet. The
  labelled run's physical fields, observations and diagnostics are the unlabelled run's, bit for
  bit, and it adds the label owner's fields alone (same_physics): its reports, built from barriered
  copies, leave the physical program's fusions as they were. On every saved row the tag is
  conserved (A's, B's and K's tag add to A's start), and K's record by label adds to K's amount.
The wash and its router form, labelled alike, are tests/unit/test_liquid_routing_labelled_wash.py.

Two compiles, about 41 s on one core. Their reason (D224): no other file runs the labelled router
through the runner.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit import test_liquid_routing as t
from tests.unit.test_neutral_arrival_labels import same_physics, with_labels

S, EPS, TAG = t.S, t.EPS, t.TAG
series, bits = t.series, t.bits


def chain_with_event():
    raw = t.routed(
        t.base(),
        links=(("I", "A"), ("A", "B"), ("B", "K"), ("I", "B")),
        flows={("I", "A"): 0.6, ("A", "B"): 0.6, ("B", "K"): 0.6},
        inlet_mM={("I", S): 2e-3},
        events=[(2.0, [("B", "K", {"fraction": 0.25}), ("I", "B", {"fraction": 0.25})])],
    )
    raw["experiment"]["observation_times"] = [k * 0.5 for k in range(13)]
    return raw


def test_a_labelled_flow_and_event_keep_the_physics_and_follow_the_tag():
    plain_raw = chain_with_event()
    raw = with_labels(plain_raw, [(S, ["base", "tag"], {"A": {"tag": 1.0}})])
    spec = parse_spec(raw)
    labelled, plain = run(spec), run(parse_spec(plain_raw))
    same_physics(labelled, plain)
    h = labelled.history
    outside = [c.id for c in spec.model.extracellular]
    a, b, s = outside.index("A"), outside.index("B"), list(spec.model.species_ids).index(S)
    n_a, n_b = series(labelled, spec, "A"), series(labelled, spec, "B")
    shares = np.asarray(h.label_outside_share)[:, 0]  # [row, label, outside]
    record = np.asarray(h.label_collected_fmol)[:, 0, :, 0]  # [row, label]
    start = float(n_a[0])
    tag = n_a * shares[:, TAG, a] + n_b * shares[:, TAG, b] + record[:, TAG]
    assert np.max(np.abs(tag - start)) <= 256 * EPS * start  # None of A's liquid leaves the world.
    collector = np.asarray(h.routing_collector_fmol)[:, s, 0]
    assert np.max(np.abs(record.sum(axis=1) - collector)) <= 256 * EPS * collector[-1]
    assert record[-1, TAG] > 0 and record[-1, 0] > 0  # A's tag and the base both reached K.
