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

Every network here is invented (the protocol's first-run rule, the lead's ruling of 28 November
2026): its volume ratios, flows and starts are none of the registration's, and FR-57's two targets
are closed forms at invented volumes. About 1 s.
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
