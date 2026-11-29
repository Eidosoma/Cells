"""cells.operator.liquid_routing@1's takeover of the wash beside the label owner, compiled, by the
runner and under its host checks on every row (FR-57; docs/LIQUID_ROUTING_DESIGN.md §3.5). An
invented world only (the protocol's first-run rule): tests/unit/test_liquid_routing.py's wash pair,
two nodes washed at one instant (one whole, one 3/7), with S labelled at both nodes, as the wash
and as the router's portions. Every field both declare, the label owner's included, is bit for
bit: the router's report at a wash-form exchange is the wash's own.

Two compiles, about 39 s on one core. Their reason (D224): no other file runs a labelled
takeover through the runner (tests/unit/test_liquid_routing_runs.py's is unlabelled).
"""

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit import test_liquid_routing as t
from tests.unit.test_neutral_arrival_labels import with_labels

S, bits = t.S, t.bits


def test_a_labelled_wash_and_its_router_form_are_bit_for_bit():
    wash_raw, router_raw = t.washed_pair()
    initial = {"A": {"tag": 1.0}, "B": {"base": 0.5, "tag": 0.5}}
    runs = []
    for raw in (wash_raw, router_raw):
        raw = with_labels(raw, [(S, ["base", "tag"], initial)])
        raw["experiment"]["observation_times"] = [0.0, 2.0, 4.0, 6.0]  # One segment length.
        runs.append(run(parse_spec(raw)))
    wash, router = runs
    shared = set(wash.history._fields) & set(router.history._fields)
    assert {"label_outside_share", "label_outside_removed_fmol", "label_collected_fmol"} <= shared
    for name in sorted(shared):
        assert bits(getattr(router.history, name)) == bits(getattr(wash.history, name)), name
    for wash_name, router_name in t.MEANINGS.items():
        assert bits(getattr(router.history, router_name)) == bits(getattr(wash.history, wash_name))
