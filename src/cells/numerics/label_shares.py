"""Neutral arrival-time labels' shares over one applied move (FR-42, option A, D289).

docs/NEUTRAL_LABELS_DESIGN.md. Each labelled row at each node holds shares s [label], each in
[0, 1] and summing to 1. Label 0 is the species' base, which holds unlabelled material. The row's
amount n is the engine's own: no law reads a share, so a label never changes the dynamics or the
energy. Shares are not stored amounts, so a share may be exactly 0 while the row stays positive,
and a cohort starts at exactly zero.

**One application's report** (operators/contract.py: one interface for every mover): out, the
one-way amount the row lost at the node; into [label], the one-way amount it gained, by label (new
material at the label the step's window names, material that keeps its labels at theirs).

**The update** (advance). Over one application the shares follow the exact solution for a constant
per-molecule loss rate k and constant arrival rates a_l: n(t) = n0 e^(-k t) + A (1 - e^(-k t)) / k,
with A = sum_l a_l. Over the application (length h, u = k h, I = A h) this is

    n1 = n0 e^(-u) + I phi(u),   phi(u) = (1 - e^(-u)) / u   (phi(0) = 1).

u >= 0 is solved from the engine's own n0, n1 and I (survival_exponent: bisection with a fixed
iteration count, so no data-dependent loop is traced). Then each label's material is
x_l = n0 s_l e^(-u) + into_l phi(u), and the shares are x over its own sum, so they sum to 1 at
rounding.
- **Non-negative for any step.** Every term is non-negative, whatever the step and the loss law.
- **No arrivals:** the shares are kept exactly, bit for bit. Every molecule of a well-mixed
  population has one per-molecule loss rate, so losses never change the shares, whatever the loss
  law (FR-42's reference case, dN/dt = -N^2, is exact).
- **A zero share stays zero** exactly until its label receives arrivals: a new cohort starts at
  zero.
- **Exact** for a constant per-molecule loss rate and constant arrival rates within the
  application (first-order clearance with constant production, for example).
- **Otherwise second order.** With k(t) and a(t) varying within the application, the new
  material it attributes exceeds the exact amount by (a(0) k'(0) - a'(0) k(0)) h^3 / 12 + O(h^4),
  and the old material falls short by as much (old material's e^(-u) against e^(-integral of k)):
  third order per application, so second order over a run, as Strang splitting is. It vanishes
  when a and k vary in proportion. The totals are the engine's and carry no such error.
- **The closure** (closure_residual): n1 - (n0 + sum(into) - out) is the report's rounding where
  every mover of the row reported. out enters nothing else.

**A liquid exchange** (exchange; FR-44) is an event, not a rate. A well-mixed sample carries the
node's shares away, and a buffer brings unlabelled material, which joins the base. So each label's
material is the kept part times its share, plus the supply at the base: exact in the amounts it
is given, with no survival exponent. The continuous update above would not be exact here (it
spreads arrivals over an application).

**Routed liquid** (routed_exchange; FR-57) adds liquid carried between nodes and other losses to
the exchange: each portion keeps its source's shares, which is exact for a flow's propagator too.

**A label on an exchangeable group** (advance_conversions; FR-58, docs/EXCHANGEABLE_LABEL_DESIGN.md
§6.2, K1) follows a group of copies that a conversion moves whole from one species to another. It
takes the converting reporter's own three stages (SSPRK(3,3)'s): with x = c n s the copies by label
on each group row (c its copies per molecule), each stage's one-way amounts move copies at their
donor's stage share x_s/(c y_s), y_s the stage's amounts, and x_2 = x + D_1,
x_3 = x + (D_1 + D_2)/4 and x' = x + (D_1 + D_2 + 4 D_3)/6. Each label's total is kept at rounding
(a carry leaves one row and enters another once), the labels sum to the row's copies at rounding,
and under the reporter's own stage condition (h L <= 1/2) every term is non-negative. A row where
nothing arrives keeps its shares bit for bit.

**Complete cycles inside the inner step** (advance_sites_k4; FR-58's option (b), K4,
docs/EXCHANGEABLE_LABEL_DESIGN.md §16.2) follow a group's copies on sites (a group row at a node)
over one inner step, from the step's one-way amounts between sites (a cycle mode's conversions and
the rows' crossings) and its sources and sinks (a held node's inflow at the base, and what reaches
it). Each site takes advance's survival exponent from its own amounts, and the step's departures by
label are solved at their exact fixed point, D = (I - B)^-1 a with B[j, i] = (1 - phi(u_j))
A(i->j)/O_i: a column-diagonally dominant M-matrix, eliminated without pivoting, so every term
stays non-negative (§16.2's condition: every u below about 1e14). Each label's total is exact to
the solve's residuals (§16.2's stated bound), the partition holds by the engine's closure, and the
update is second order, as the inner step is. A site where nothing arrives keeps its shares bit for
bit. Version 1 caps the sites at K4_MAX_SITES.

**Checking against the run's own per-molecule loss rate** (FR-42's check 2): a cohort's survivors
are the arrivals of its window's steps, each carried forward by exp(-integral of k dt) to the
observation, with k = (one-way loss) / n per step from the run's records. Where k is constant
within each step (first-order clearance at a scheduled rate), that calculation and the update agree
at rounding; elsewhere they agree to the update's second order.
"""

import math

import jax
import jax.numpy as jnp

from cells.numerics.species_sums import entity_sum

# Bisection halvings of u's bracket [0, hi] (hi at most a few hundred in double precision): 2^-96
# of it is below double precision's resolution of u.
ITERATIONS = 96
SERIES_BELOW = 1e-8  # phi(u) = 1 - u/2 + u^2/6 below it (relative error below 1e-24).
SHARE_ULPS = 128  # The domain's rounding allowance on a row's sum of shares (up to 64 labels).
EPS = math.ulp(1.0)


def phi(u, *, xp=jnp):
    """(1 - e^(-u)) / u for u >= 0, with phi(0) = 1, accurate near 0."""
    small = u < SERIES_BELOW
    safe = xp.where(small, 1.0, u)
    return xp.where(small, 1.0 - u / 2 + u * u / 6, -xp.expm1(-safe) / safe)


def survival_exponent(n0, n1, arrived, *, xp=jnp, iterations=ITERATIONS):
    """u >= 0 with n1 = n0 e^(-u) + arrived phi(u), elementwise (module docstring).

    The right-hand side falls strictly from n0 + arrived at u = 0 towards 0, so where
    0 < n1 < n0 + arrived the root is unique, and the bracket [0, hi] holds it: hi makes
    n0 e^(-hi) < n1 / 2 and arrived phi(hi) < arrived / hi < n1 / 2. Elsewhere (no loss, or an
    empty row) u = 0."""
    lost = (n1 > 0) & (n1 < n0 + arrived)
    safe = xp.where(lost, n1, 1.0)
    hi = (
        xp.log(xp.maximum(2.0 * xp.where(lost, n0, 0.0) / safe, 1.0))
        + 2.0 * xp.where(lost, arrived, 0.0) / safe
        + 1.0
    )
    lo = xp.zeros_like(hi)

    def halve(_, bracket):
        a, b = bracket
        mid = 0.5 * (a + b)
        above = n0 * xp.exp(-mid) + arrived * phi(mid, xp=xp) > n1
        return xp.where(above, mid, a), xp.where(above, b, mid)

    if xp is jnp:
        lo, hi = jax.lax.fori_loop(0, iterations, halve, (lo, hi))
    else:
        for i in range(iterations):
            lo, hi = halve(i, (lo, hi))
    return xp.where(lost, 0.5 * (lo + hi), 0.0)


def advance(shares, n0, n1, into, present, *, xp=jnp):
    """The shares after one application (module docstring).

    shares [m, label, node] at its start; n0 and n1 [m, node] the rows' amounts at its start and
    end (the engine's); into [m, label, node] the one-way gains by label; present [m, label] the
    declared labels, or [m, label, node] per node (sites of several species). Where nothing
    arrived the start's shares are kept bit for bit."""
    declared = present if present.ndim == 3 else present[:, :, None]
    gained = xp.where(declared, into, 0.0)
    arrived = entity_sum(gained, axis=1, xp=xp)
    u = survival_exponent(n0, n1, arrived, xp=xp)
    x = (n0 * xp.exp(-u))[:, None, :] * shares + gained * phi(u, xp=xp)[:, None, :]
    x = xp.where(declared, x, 0.0)
    total = entity_sum(x, axis=1, xp=xp)
    moved = (arrived > 0) & (total > 0)
    out = x / xp.where(moved, total, 1.0)[:, None, :]
    return xp.where(moved[:, None, :], out, shares)


def _scatter_nodes(base, index, values, *, xp):
    """base [..., node] with values [..., entity] added at the nodes `index` [entity] names."""
    if xp is jnp:
        return base.at[..., index].add(values)
    out = xp.array(base, copy=True)
    xp.add.at(xp.moveaxis(out, -1, 0), xp.asarray(index), xp.moveaxis(values, -1, 0))
    return out


def carried(shares, transfers, *, xp=jnp):
    """(into [m, label, node], out [m, node]): each transfer (amount [m, entity], source [entity],
    destination [entity]) arriving at its destination apportioned by its source's shares, and
    leaving its source. The node axis is the shares' (cells, then outside nodes)."""
    m, width, nodes = shares.shape
    into, out = xp.zeros((m, width, nodes)), xp.zeros((m, nodes))
    for amount, source, destination in transfers:
        into = _scatter_nodes(into, destination, amount[:, None, :] * shares[:, :, source], xp=xp)
        out = _scatter_nodes(out, source, amount, xp=xp)
    return into, out


def advance_transfers(shares, n0, n1, transfers, present, held, *, xp=jnp, into=None):
    """The shares after a step of transport between nodes (FR-42's stage 2): each node advanced by
    advance(), its arrivals carrying their sources' shares, first at the step's start
    (predictor), then at the mean of start and predicted end (corrector): second order in the
    step, non-negative, and exact (at rounding) where no source's shares change. held [node]:
    nodes whose shares are kept (held baths). into [m, label, node]: new material arriving
    besides the transfers, by label (D296's sources and pools), or None."""
    fixed = 0.0 if into is None else into
    arriving, _ = carried(shares, transfers, xp=xp)
    predicted = advance(shares, n0, n1, arriving + fixed, present, xp=xp)
    arriving, _ = carried(0.5 * (shares + predicted), transfers, xp=xp)
    new = advance(shares, n0, n1, arriving + fixed, present, xp=xp)
    return xp.where(held[None, None, :], shares, new)


def exchange(shares, n0, removed, supplied, present, *, xp=jnp):
    """The shares after a liquid exchange at each node (FR-44): a well-mixed sample takes removed
    [m, node] of the row away, carrying the node's shares, and a buffer brings supplied [m, node]
    of unlabelled material, which joins the base (label 0).

    shares [m, label, node] are those just before the exchange, and n0 [m, node] the engine's
    amounts then. present [m, label] gives the declared labels. Each label's material after is
    (n0 - removed) s_k + supplied [k = 0], and the shares are that over its own sum, so they sum
    to 1 at rounding whatever the engine's new amount rounds to. The map is exact in the amounts
    it is given:
    - n' s_k' = (1 - f) n0 s_k for every other label;
    - a zero share stays exactly 0, and a base-only row stays exactly (1, 0, ...);
    - with removed = fl(1.0 * n0), a whole exchange, every other share is exactly 0;
    - where nothing is exchanged (removed = supplied = 0) the shares are kept bit for bit.
    The node axis is the caller's, so the same map serves any node axis."""
    declared = present if present.ndim == 3 else present[:, :, None]
    base = (xp.arange(shares.shape[1]) == 0)[None, :, None]
    kept = (n0 - removed)[:, None, :] * shares
    x = xp.where(declared, kept + xp.where(base, supplied[:, None, :], 0.0), 0.0)
    total = entity_sum(x, axis=1, xp=xp)
    moved = ((removed > 0) | (supplied > 0)) & (total > 0)
    out = x / xp.where(moved, total, 1.0)[:, None, :]
    return xp.where(moved[:, None, :], out, shares)


def routed_exchange(shares, n0, removed, supplied, present, transfers, lost, *, xp=jnp):
    """The shares after routed liquid at each node (FR-57; docs/LIQUID_ROUTING_DESIGN.md §3.5, the
    exact map): exchange's map with liquid carried between nodes and the node's other losses.

    transfers, ((amount [m, entity], source [entity], destination [entity]), ...), is liquid moved
    between nodes, each portion keeping its source's shares just before the move; lost [m, node]
    (or None) the node's other one-way losses (liquid that reached a collector); removed [m, node]
    what went into sinks, and supplied [m, node] what came from inlets, which joins the base.
    Each label's material is kept s_k + the sum over arrivals of amount s_source,k + supplied
    [k = 0], with kept = n0 - removed - every transfer out - lost (at least 0), and the shares are
    that over its own sum. It is exact for a flow, not only for an event: each label's material
    obeys the same linear, species-blind system, so the start shares carried along the
    propagator's portions give the end materials. Where nothing moves at a node its shares keep
    their bits."""
    declared = present if present.ndim == 3 else present[:, :, None]
    base = (xp.arange(shares.shape[1]) == 0)[None, :, None]
    arriving, leaving = carried(shares, transfers, xp=xp)
    out = removed + leaving + (0.0 if lost is None else lost)
    kept = xp.maximum(n0 - out, 0.0)[:, None, :] * shares
    x = kept + arriving + xp.where(base, supplied[:, None, :], 0.0)
    x = xp.where(declared, x, 0.0)
    total = entity_sum(x, axis=1, xp=xp)
    gained = entity_sum(arriving, axis=1, xp=xp)
    moved = ((out > 0) | (supplied > 0) | (gained > 0)) & (total > 0)
    new = x / xp.where(moved, total, 1.0)[:, None, :]
    return xp.where(moved[:, None, :], new, shares)


def _scatter_sites(base, rows, nodes, values, *, xp):
    """base [G, label, node] with values [P, label] added at (rows[p], :, nodes[p])."""
    if xp is jnp:
        return base.at[rows, :, nodes].add(values)
    out = xp.array(base, copy=True)
    xp.add.at(out, (xp.asarray(rows), slice(None), xp.asarray(nodes)), values)
    return out


def advance_conversions(shares, copies, amounts, forward, reverse, pairs, arrival, present, *,
                        xp=jnp):
    """K1 (module docstring; FR-58): a group's rows over one half-step of a converting reporter.

    shares [G, label, node] the group rows' shares at the half-step's start; copies [G] each row's
    copies per molecule; amounts [3, G, node] each row's carrier amount at the three stages (fmol,
    stage 1 the start's); forward and reverse [3, route] each route's one-way amounts at each stage
    (fmol of extent); pairs (route [P], source [P], destination [P], count [P], node [P]), each a
    carry of count copies per unit extent from group row source to destination at a node, source -1
    for new copies (a source) and destination -1 for lost ones (a sink); arrival [G, label] one-hot,
    the label each row's new copies join; present [G, label] the declared labels.

    A forward extent carries its donor's stage share to the destination; a reverse one the
    destination's back to the source. New copies join the arrival label; lost ones leave at the
    row's stage share. Returns (shares after it [G, label, node], each row's copies after it
    [G, node], the copies it moved [G, node]: what arrived and what left, for the closure's scale,
    and whether anything arrived [G, node])."""
    route, source, destination, count, node = pairs
    c = copies[:, None]  # [G, 1]
    x0 = (c * amounts[0])[:, None, :] * xp.where(present[:, :, None], shares, 0.0)
    made = source < 0
    lost = destination < 0
    src = xp.where(made, 0, source)
    dst = xp.where(lost, 0, destination)
    weights = (1.0, 1.0, 4.0)

    def stage(x, s):
        """(D_s [G, label, node], arrivals [G, node], departures [G, node]) at stage s from x."""
        held = c * amounts[s]  # [G, node]
        share = x / xp.where(held > 0, held, 1.0)[:, None, :]
        f = count * forward[s][route]  # [P]
        r = count * reverse[s][route]
        donor = share[src, :, node]  # [P, label]: the source row's share at the conversion's node.
        taker = share[dst, :, node]
        new_at_dst = arrival[dst]  # [P, label]: new copies' label at the destination.
        new_at_src = arrival[src]
        # Forward: from the source (or new copies, at the arrival label) to the destination (or
        # lost). Reverse: from the destination (or new copies) back to the source (or lost).
        f_moved = f[:, None] * xp.where(made[:, None], new_at_dst, donor)
        r_moved = r[:, None] * xp.where(lost[:, None], new_at_src, taker)
        zero = xp.zeros_like(f_moved)
        d = xp.zeros_like(x)
        d = _scatter_sites(d, dst, node, xp.where(lost[:, None], zero, f_moved), xp=xp)
        d = _scatter_sites(d, src, node, -xp.where(made[:, None], zero, f_moved), xp=xp)
        d = _scatter_sites(d, src, node, xp.where(made[:, None], zero, r_moved), xp=xp)
        d = _scatter_sites(d, dst, node, -xp.where(lost[:, None], zero, r_moved), xp=xp)
        gained = xp.zeros_like(held)
        gained = _scatter_sites(gained[:, None, :], dst, node,
                                xp.where(lost, 0.0, f)[:, None], xp=xp)[:, 0, :]
        gained = _scatter_sites(gained[:, None, :], src, node,
                                xp.where(made, 0.0, r)[:, None], xp=xp)[:, 0, :]
        left = xp.zeros_like(held)
        left = _scatter_sites(left[:, None, :], src, node,
                              xp.where(made, 0.0, f)[:, None], xp=xp)[:, 0, :]
        left = _scatter_sites(left[:, None, :], dst, node,
                              xp.where(lost, 0.0, r)[:, None], xp=xp)[:, 0, :]
        return d, gained, left

    d1, g1, l1 = stage(x0, 0)
    d2, g2, l2 = stage(x0 + d1, 1)
    d3, g3, l3 = stage(x0 + 0.25 * (d1 + d2), 2)
    x = x0 + (d1 + d2 + 4.0 * d3) / 6.0
    x = xp.where(present[:, :, None], x, 0.0)
    total = entity_sum(x, axis=1, xp=xp)
    gained = sum(w * g for w, g in zip(weights, (g1, g2, g3), strict=True))
    left = sum(w * g for w, g in zip(weights, (l1, l2, l3), strict=True))
    arrived = gained > 0
    moved = arrived & (total > 0)
    new = x / xp.where(moved, total, 1.0)[:, None, :]
    new = xp.where(moved[:, None, :], new, shares)
    return new, total, (gained + left) / 6.0, arrived


K4_MAX_SITES = 64  # Version 1's static cap on K4's sites (the lead's ruling, 30 November 2026).
# K4's survival exponent where every copy leaves a site over the step (F9): e^-u = 0 and
# 1 - phi(u) = 1 in float64, while u * u stays finite in phi's series branch (no host overflow).
ALL_OUT = 1e150
ONE_MINUS_PHI_SERIES = 0.1  # 1 - phi(u) by its series to u^10 below it (truncation below 1e-18).
_ONE_MINUS_PHI_TERMS = tuple((-1.0) ** (k + 1) / math.factorial(k + 1) for k in range(1, 11))


def _one_minus_phi(u, *, xp):
    """1 - phi(u) for u >= 0 (FR-58's K4, IA2's F1): its series to u^10 below ONE_MINUS_PHI_SERIES,
    else (u + expm1(-u)) / u, whose only rounding is expm1's, about 2 eps / u relative. Against 60
    digits: 2.1e-16 relative below the switch, 1.5e-15 at worst above it on the host and 6.1e-15
    jitted (fr58-l2-build-20261130/ia2fix/one_minus_phi_check.json). Finite up to ALL_OUT."""
    small = u < ONE_MINUS_PHI_SERIES
    s, v = xp.where(small, 1.0, u), xp.where(small, u, 0.0)  # Each branch on its own range.
    series = 0.0
    for c in reversed(_ONE_MINUS_PHI_TERMS):  # Horner: sum of (-1)^(k+1) v^k / (k+1)!.
        series = v * (c + series)
    return xp.where(small, series, (s + xp.expm1(-s)) / s)


def _exponent_from_losses(n0, lost, arrived, *, xp, iterations=ITERATIONS):
    """K4's survival exponent (IA2's F1): u >= 0 with lost = n0 (1 - e^-u) + arrived (1 - phi(u)),
    from the step's reported losses, never by subtracting its stored end amounts, so a slow carry
    keeps its relative precision. The right-hand side rises from 0 at u = 0 towards n0 + arrived,
    so where 0 < lost < n0 + arrived the root is unique. Its bracket [0, hi] is relative where the
    loss is small: g(u) >= (n0 + arrived/2) u (1 - u/2), so u <= 4 lost / (n0 + arrived/2) below
    1; else hi = (n0 + arrived)/(n0 + arrived - lost) + 1, since 1 - phi(u) > 1 - 1/u. Every copy
    leaving (lost >= n0 + arrived > 0) gives ALL_OUT, so an emptied site passes its labels on (F9);
    no loss gives 0."""
    total = n0 + arrived
    some = (lost > 0) & (lost < total)
    gap = xp.where(some, total - lost, 1.0)
    small = xp.where(some, 4.0 * lost / xp.where(some, n0 + 0.5 * arrived, 1.0), 2.0)
    hi = xp.where(small < 1.0, small, total / gap + 1.0)
    lo = xp.zeros_like(hi)

    def halve(_, bracket):
        a, b = bracket
        mid = 0.5 * (a + b)
        below = n0 * -xp.expm1(-mid) + arrived * _one_minus_phi(mid, xp=xp) < lost
        return xp.where(below, mid, a), xp.where(below, b, mid)

    if xp is jnp:
        lo, hi = jax.lax.fori_loop(0, iterations, halve, (lo, hi))
    else:
        for i in range(iterations):
            lo, hi = halve(i, (lo, hi))
    u = xp.where(some, 0.5 * (lo + hi), 0.0)
    return xp.where((lost > 0) & (lost >= total), ALL_OUT, u)


def _eliminate_no_pivot(m, b, *, xp):
    """x with m x = b (m [S, S], b [S, L]) by Gaussian elimination without pivoting (module
    docstring, K4): m = I - B is a column-diagonally dominant M-matrix, so every multiplier is
    <= 0, the off-diagonals stay <= 0 and b stays >= 0, and the computed x is >= 0 for b >= 0.
    Under JAX the eliminations run in a fori_loop over S with masked rows, so the program does not
    grow with S; in NumPy, plain loops."""
    n = m.shape[0]
    if xp is jnp:
        index = jnp.arange(n)

        def eliminate(k, carry):
            mk, bk = carry
            below = index > k
            f = jnp.where(below, mk[:, k] / mk[k, k], 0.0)
            return mk - f[:, None] * mk[k][None, :], bk - f[:, None] * bk[k][None, :]

        m, b = jax.lax.fori_loop(0, n, eliminate, (m, b))

        def substitute(i, x):
            k = n - 1 - i
            above = jnp.where(index > k, m[k], 0.0)
            return x.at[k].set((b[k] - above @ x) / m[k, k])

        return jax.lax.fori_loop(0, n, substitute, jnp.zeros_like(b))
    m, b = xp.array(m, dtype=float, copy=True), xp.array(b, dtype=float, copy=True)
    for k in range(n):
        f = m[k + 1:, k] / m[k, k]
        m[k + 1:, k:] -= f[:, None] * m[k, k:][None, :]
        b[k + 1:] -= f[:, None] * b[k][None, :]
    x = xp.zeros_like(b)
    for k in reversed(range(n)):
        x[k] = (b[k] - m[k, k + 1:] @ x[k + 1:]) / m[k, k]
    return x


def advance_sites_k4(shares, n0, n1, amounts, src, dst, fixed, sinks, present, *, xp=jnp):
    """K4 (module docstring; FR-58's option (b), docs/EXCHANGEABLE_LABEL_DESIGN.md §16.2): the
    shares of S sites over one inner step, the step's departures by label solved at their exact
    fixed point.

    shares [S, label] at the step's start; n0 and n1 [S] each site's copies at its start and end
    (the engine's amounts times the carrier's copies); amounts [E] >= 0 the copies moved one way
    along each edge over the step, src [E] and dst [E] its sites (static); fixed [S, label] copies
    arriving from outside the graph by label (a held node's inflow, at the base); sinks [S] >= 0
    copies leaving the graph (to a held node), at the site's departing labels; present [S, label]
    the declared labels. S <= K4_MAX_SITES, checked at the definition.

    Per site: u from the step's losses, O = n0 (1 - e^-u) + I (1 - phi(u)) (_exponent_from_losses;
    I the in-edges plus fixed, O the out-edges plus the sink), which the engine's closure makes the
    same equation as n1 = n0 e^-u + I phi(u) but which keeps a slow carry's relative precision
    (IA2's F1; n1 is not read, and stays in the signature for the caller's closure); the routing
    B[j, i] = (1 - phi(u_j)) A(i->j)/O_i; the start's departures a = X (1 - e^-u) + fixed
    (1 - phi(u)) with X = n0 s, each factor without cancellation (expm1, _one_minus_phi);
    D = (I - B)^-1 a, one elimination for every label; the arrivals in = R D, R[j, i] =
    A(i->j)/O_i; then x = X e^-u + (in + fixed) phi(u), and the shares x over their own sum where
    anything arrived, the start's kept bit for bit elsewhere. A site every copy leaves passes them
    all on (F9). Returns (new shares [S, label], the arrivals I [S], the losses O [S], sinks
    included)."""
    s = shares.shape[0]
    declared = xp.asarray(present)
    fixed = xp.where(declared, fixed, 0.0)
    zero = xp.zeros((s,), dtype=n0.dtype)
    if xp is jnp:
        into = zero.at[dst].add(amounts)
        out = zero.at[src].add(amounts)
        route = jnp.zeros((s, s), dtype=n0.dtype).at[dst, src].add(amounts)
    else:
        into, out = xp.array(zero, copy=True), xp.array(zero, copy=True)
        xp.add.at(into, xp.asarray(dst), amounts)
        xp.add.at(out, xp.asarray(src), amounts)
        route = xp.zeros((s, s), dtype=n0.dtype)
        xp.add.at(route, (xp.asarray(dst), xp.asarray(src)), amounts)
    arrived = into + entity_sum(fixed, axis=1, xp=xp)
    lost = out + sinks
    del n1  # u comes from the losses (IA2's F1).
    u = _exponent_from_losses(n0, lost, arrived, xp=xp)
    e, p = xp.exp(-u), phi(u, xp=xp)
    leaves, stays = -xp.expm1(-u), _one_minus_phi(u, xp=xp)  # 1 - e^-u and 1 - phi(u).
    route = route / xp.where(lost > 0, lost, 1.0)[None, :]  # R[j, i] = A(i->j) / O_i.
    m = xp.eye(s, dtype=n0.dtype) - stays[:, None] * route
    x0 = n0[:, None] * xp.where(declared, shares, 0.0)
    a = x0 * leaves[:, None] + fixed * stays[:, None]
    departures = _eliminate_no_pivot(m, a, xp=xp)
    x = x0 * e[:, None] + (route @ departures + fixed) * p[:, None]
    x = xp.where(declared, x, 0.0)
    total = entity_sum(x, axis=1, xp=xp)
    moved = (arrived > 0) & (total > 0)
    new = x / xp.where(moved, total, 1.0)[:, None]
    return xp.where(moved[:, None], new, shares), arrived, lost


def closure_residual(n0, n1, into, out, *, xp=jnp):
    """|n1 - (n0 + sum(into) - out)| [m, node]: the report's closure, rounding where every mover of
    the row reported."""
    return xp.abs(n1 - (n0 + entity_sum(into, axis=1, xp=xp) - out))


def domain_valid(shares, present, *, xp=jnp):
    """Shares finite, each in [0, 1], 0 at every undeclared label (present [m, label] or
    [m, label, node]), and each row's summing to 1 within SHARE_ULPS ulps (zero shares
    allowed)."""
    declared = present if present.ndim == 3 else present[:, :, None]
    inside = (shares >= 0) & (shares <= 1)
    ok = xp.all(xp.isfinite(shares))
    ok &= xp.all(xp.where(declared, inside, shares == 0))
    return ok & xp.all(xp.abs(entity_sum(shares, axis=1, xp=xp) - 1.0) <= SHARE_ULPS * EPS)
