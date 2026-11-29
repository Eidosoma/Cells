"""cells.operator.liquid_routing@1 compiled, by the runner and under its host checks on every row
(FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md §8.4). Invented worlds only (the protocol's first-run
rule): tests/unit/test_liquid_routing.py's builders.

- **A flow** (a chain of 3 and 1.5 pL wells at 0.6 pL/s into a collector): its rows against the
  chain's closed form within the derived bound, the collector's volume Q t, and every node's and the
  collector's heat never falling. The only compiled path through the router's split part.
- **The takeover** (Q1) was a wash of two nodes at one instant and the same as the router's
  portions, compiled, bit for bit. With the wash retired (D437) it has no wash side: the
  retirement's harness ran it bit for bit at its commits A and A2 (validation/liquid_routing/
  retirement.py), and the router's wash-form runs are tests/unit/test_liquid_routing_wash_runs.py.

One compile, about 25 s on one core. Its reason (D224): no other file runs the router's split part
through the runner (its twins, tests/unit/test_liquid_routing_twins.py, run no flow).
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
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
