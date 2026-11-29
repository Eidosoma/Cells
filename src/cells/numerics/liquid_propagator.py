"""The exact step of a prescribed liquid flow between well-mixed holders: the host propagator of
cells.operator.liquid_routing@1 (FR-57; docs/LIQUID_ROUTING_DESIGN.md §2 and §3.3).

**The system.** With every node's volume fixed and every rate constant within a step, every
dissolved species obeys one linear system, the same for every species (species-blind):

    dn/dt = M n + sum over inlet links l of Q_l c_l e_l,

with M_ji = Q_ij / V_i for a flow link from node i to holder j (a node or a collector), M_ii =
-Q_out,i / V_i, a collector's column zero (records only receive), and e_l the node inlet link l
feeds. Its exact step over h is e^(Mh), with the inlet columns from the same exponential (Van
Loan's block form):

    exp([[M h, B], [0, 0]]) = [[e^(Mh), W], [0, I]],   B's column l = (Q_l h / V_l) e_l,

V_l the volume of the node link l feeds. W's column l, times V_l, is the volume of link l's inlet
liquid that ends in each holder within the step; e^(Mh)'s column i is the fraction of node i's
start liquid that ends in each holder. The step is therefore one routed exchange whose portions
come from these columns (the note's §2, "the step as portions"). An inlet's link into a collector
feeds no node and needs no column: within a step of h it delivers Q h of its liquid, exactly.

**Dimensionless.** Every entry of [[M h, B], [0, 0]] is a rate times the step over a volume.
Where the throughput is at most 1 (below), each column of M h has an absolute sum of at most 2
and each entry of B is at most 1: the basis on which the bounds were measured (the dt study's
addendum-rho1; the note's §3.3: a column in fmol would not be bounded by the throughput).

**The routine** is scipy.linalg.expm (Al-Mohy and Higham's scaling and squaring with Pade
approximants), on the host, once per schedule segment. Its version is pinned (pyproject.toml)
and recorded with every run (records/io.RUNTIME_PACKAGES), and its BLAS runs at one thread
(D190), so the propagator's bits follow the declared rates, volumes and step, the scipy version
and the CPU type, as every other host computation's do. The diagonal of M h is minus the
correctly rounded sum of its column's other entries (math.fsum), so each column of M h sums to
zero within half an ulp.

**The admitted step** (the coordinator's ruling Q11, 25 November 2026, which the registered SPEC
§1 holds word for word): "The throughput of a node over a step of h is its outflow × (h/2) / its
volume. Its outflow is the sum of the declared rates, in the segment of the schedule in force, of
the flow links that leave it, to another node or to a collector. A link that leaves an inlet is
not a node's outflow, and a link that enters a node is not counted. The throughput rho of a flow
is the largest over its nodes, and 0 where it has none (an inlet into a collector). A flow is
admitted for a step of h only where rho is at most 1." throughputs() evaluates it exactly, in
rational arithmetic of the declared doubles, so rho = 1 is admitted and the next double above it
is not.

**The check**, as each segment's propagator is computed (the note's §3.3): every entry is finite
and non-negative (e^(Mh) of a matrix whose off-diagonal entries are non-negative is
non-negative, so a negative entry is refused rather than booked), and every node column sums to
1, and every inlet column to its entry of B, within COLUMN_EPS eps, by the exact sum of its
stored entries (math.fsum). The dt study measured at most 1.89 eps on column sums and 1.36 eps on
entries over 657 networks at rho <= 1 (chains, splits and merges, and loops of 2, 8 and 64
nodes), against the 4 and 8 declared; the first failure it sampled was at rho = 2. Another
balanced network has this check at its own segment, which fails closed, and no entry check but
the registered protocol's.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

COLUMN_EPS = 4  # A column's sum within 4 eps of its exact value (the note's §3.3).
ENTRY_EPS = 8  # The entries' declared bound, 8 eps absolute (‖P‖ <= 1); the protocol checks it.
MAX_THROUGHPUT = Fraction(1)  # Q11: a flow is admitted for a step only where rho is at most 1.
MAX_NODES = 64  # The propagator is dense; a sparse form is a later item (the note's §6).
EPS = float(np.finfo(float).eps)


class PropagatorError(ValueError):
    """A segment the propagator refuses: a throughput above MAX_THROUGHPUT, too many nodes, or a
    computed propagator outside its check. kind is "throughput", "nodes" or "check"; the message
    names the node or the column and its numbers."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Propagator:
    """One segment's exact step over half_step.

    nodes [holder, node]: the fraction of each node's start liquid that ends in each holder (the
    nodes first, in declared order, then the collectors); each column sums to 1.
    inlets [holder, inlet link]: the volume (pL) of each inlet link's liquid that ends in each
    holder within the step (W's column times the fed node's volume).
    inlet_fractions [holder, inlet link]: W itself, dimensionless; each column sums to its entry
    of b [inlet link] = Q_l half_step / V_l.
    """

    nodes: np.ndarray
    inlets: np.ndarray
    inlet_fractions: np.ndarray
    b: np.ndarray


def outflows(n_nodes, node_links):
    """[node] each node's outflow, exactly: the sum of the declared rates of the flow links that
    leave it (to a node or a collector), as Fractions of the declared doubles."""
    out = [Fraction(0)] * n_nodes
    for source, _, rate in node_links:
        out[source] += Fraction(rate)
    return out


def throughputs(volumes, node_links, step):
    """[node] rho_i = outflow_i × (step / 2) / V_i, exactly (Fractions of the declared doubles):
    Q11's definition for a step of `step`, the full step h. A node no flow link leaves has 0."""
    half = Fraction(step) / 2
    flows = outflows(len(volumes), node_links)
    return [q * half / Fraction(v) for q, v in zip(flows, volumes, strict=True)]


def check_throughputs(volumes, node_links, step):
    """Refuses (PropagatorError "throughput") the first node whose rho exceeds MAX_THROUGHPUT,
    naming its index and rho; returns rho [node] as floats otherwise."""
    rho = throughputs(volumes, node_links, step)
    for node, value in enumerate(rho):
        if value > MAX_THROUGHPUT:
            raise PropagatorError(
                "throughput",
                f"node {node}'s throughput over a step of {step!r} s is {float(value)!r}, above "
                f"{float(MAX_THROUGHPUT)!r} (outflow × (h/2) / volume)",
            )
    return [float(value) for value in rho]


def generator(volumes, n_collectors, node_links, inlet_links, half_step):
    """(Z, b): the augmented dimensionless matrix [[M h, B], [0, 0]] of the module docstring, h the
    half_step, holders ordered nodes then collectors, then one column per inlet link; and b
    [inlet link], B's entries.

    node_links: ((source node, destination holder, rate pL/s), ...), a destination below the
    node count a node and at or above it a collector; inlet_links: ((fed node, rate pL/s), ...).
    A link is declared once, and never from a node to itself."""
    nodes = len(volumes)
    holders = nodes + n_collectors
    size = holders + len(inlet_links)
    z = np.zeros((size, size))
    seen = set()
    for source, destination, rate in node_links:
        if not (0 <= source < nodes and 0 <= destination < holders and destination != source):
            raise ValueError(
                f"a flow link from node {source} to holder {destination} is not routable"
            )
        if (source, destination) in seen:
            raise ValueError(f"the flow link from node {source} to {destination} is declared twice")
        seen.add((source, destination))
        z[destination, source] = rate * half_step / volumes[source]
    for source in range(nodes):
        # The column sums to zero within half an ulp; 0.0 - keeps a zero diagonal +0.0.
        z[source, source] = 0.0 - math.fsum(z[:holders, source])
    b = np.zeros(len(inlet_links))
    for k, (fed, rate) in enumerate(inlet_links):
        if not 0 <= fed < nodes:
            raise ValueError(f"inlet link {k} feeds no node ({fed})")
        b[k] = rate * half_step / volumes[fed]
        z[fed, holders + k] = b[k]
    return z, b


def propagator(volumes, n_collectors, node_links, inlet_links, half_step):
    """The segment's Propagator over half_step (module docstring), with its check.

    Refuses (PropagatorError) more than MAX_NODES nodes, a node whose throughput over a step of
    2 × half_step exceeds MAX_THROUGHPUT, and a computed propagator with an entry that is not
    finite or is negative, or a column whose exact sum misses its value by more than COLUMN_EPS
    eps."""
    from scipy.linalg import expm  # The routine, pinned (module docstring).

    volumes = [float(v) for v in volumes]
    nodes, holders = len(volumes), len(volumes) + n_collectors
    if nodes > MAX_NODES:
        raise PropagatorError("nodes", f"{nodes} routed nodes, above {MAX_NODES}")
    check_throughputs(volumes, node_links, 2 * half_step)
    z, b = generator(volumes, n_collectors, node_links, inlet_links, half_step)
    exponential = expm(z) if z.size else z
    p = np.ascontiguousarray(exponential[:holders, :nodes])
    w = np.ascontiguousarray(exponential[:holders, holders:])
    for name, block in (("node", p), ("inlet", w)):
        if not np.all(np.isfinite(block)):
            raise PropagatorError("check", f"a {name} column of the propagator is not finite")
        if np.any(block < 0):
            column = int(np.flatnonzero(np.any(block < 0, axis=0))[0])
            raise PropagatorError(
                "check",
                f"{name} column {column} of the propagator has a negative entry, "
                f"{float(block[:, column].min())!r}",
            )
    for name, block, expected in (("node", p, np.ones(nodes)), ("inlet", w, b)):
        for column in range(block.shape[1]):
            defect = abs(math.fsum(block[:, column]) - float(expected[column]))
            if defect > COLUMN_EPS * EPS:
                raise PropagatorError(
                    "check",
                    f"{name} column {column} of the propagator sums {defect / EPS:.3g} eps from "
                    f"its value, above {COLUMN_EPS} eps",
                )
    fed = np.asarray([volumes[node] for node, _ in inlet_links], dtype=float)
    return Propagator(nodes=p, inlets=w * fed[None, :], inlet_fractions=w, b=b)
