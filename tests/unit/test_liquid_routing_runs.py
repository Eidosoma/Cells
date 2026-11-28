"""cells.operator.liquid_routing@1 compiled, by the runner and under its host checks on every row
(FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md §8.4). Invented worlds only (the protocol's first-run
rule): tests/unit/test_liquid_routing.py's builders.

- **A flow** (a chain of 3 and 1.5 pL wells at 0.6 pL/s into a collector): its rows against the
  chain's closed form within the derived bound, the collector's volume Q t, and every node's and the
  collector's heat never falling. The only compiled path through the router's split part.
- **The takeover** (Q1): a wash of two nodes at one instant, one whole and one 3/7, and the same as
  the router's portions, each run compiled: every state field both save, the nine mapped records
  and @3's ledgers on every row, bit for bit. arm 7's registered pairs are not run here.

Three compiles, about 55 s on one core. Their reason (D224): no other file runs the router's step
through the runner (its twins, tests/unit/test_liquid_routing_twins.py, run no flow and no
takeover).
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.registry.models import get_model
from tests.unit import test_liquid_routing as t

S = t.S


series, bits = t.series, t.bits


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
