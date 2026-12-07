"""A static-pattern sparse Cholesky for the field's node-space SPD systems (FR-17 stage 1;
docs/FIELD_SOLVER_INTERFACE_DESIGN.md §8, approved 23 November 2026, D317).

Phases, as §6 and §8.3 of the design state them:
- `bind` (host, NumPy and the standard library only, once per definition) takes the pattern of an
  SPD system: its size and its off-diagonal coordinates (topology fixes them; the diagonal is
  implied). It returns a `Symbolic` (host only): a minimum-degree order of our own (the lead's
  ruling, 23 November: no new dependency), the filled factor pattern, the elimination tree and its
  levels. From a Symbolic, `factor_plan` and `solve_plan` give the plans of the numeric passes, and
  `product_plan` gives a matrix-vector product's plan on a pattern. A plan is a NamedTuple of
  integer and boolean arrays whose shapes fix every static choice (the number of levels, their
  padded widths, the pairwise steps), so it can be bound as layout leaves: a checkpoint carries it
  and validate_checkpoint compares it, as any layout array.
- `factor` (xp NumPy or jax.numpy) computes the numeric factor on the bound pattern, level by level.
- `solve` is forward and back substitution, level by level.
- `product` is the matrix-vector product on a pattern.
No n x n array is formed anywhere.

Numerics:
- Left-looking Cholesky by levels: each entry is its assembled value minus the sum of its update
  terms L_ik L_jk (k the earlier columns that hold both rows); a pivot is the square root of its
  entry, and a below entry is multiplied by the reciprocal of its column's pivot (dpotf2's order).
- The solves apply each pivot as the dense path does on the same backend. On the device they
  multiply by its reciprocal, as XLA's dtrsm does: measured on this jaxlib (0.11.1, OpenBLAS), the
  dense cho_solve of a diagonal system is (b (1/l)) (1/l) bit for bit at every size tried, and
  differs from (b / l) / l on about 40% of entries. On the host (NumPy) they divide, as the dense
  host solve (surface_field.cholesky_solve, NumPy's dgesv on blocks) does: (b / l) / l, measured
  likewise (/mnt/workspaces/Cells/fr17-sparse-20261123/tools/). So a diagonal reduction's host
  results, which bind stores in the layout, are the dense ID's too, and its device results are.
  The host and the device therefore differ in the last bit of a solve, as the dense ID's do; the
  factor and every sum are the same on both.
- Every sum is a pairwise sum in a fixed tree (`pairwise_plan`, `fold`): one output's terms in
  ascending order of their column, added in adjacent pairs, step by step until one partial is left.
  It is a defined order on the host and the device alike. No scatter-add is used anywhere (XLA
  leaves the order of duplicate updates undefined); every scatter here writes distinct positions,
  apart from padding's writes to a sink slot that nothing reads. The terms are products: on the
  device they pass an optimization barrier first, so XLA cannot contract a product into the add
  that follows it (FMA), as numerics/species_sums does. A pairwise tree rather than a serial fold,
  because a hub row (a bath that holds every cell's patch) would make a serial fold as many
  dependent steps as the hub has entries.
- A diagonal system has one level and no terms: its factor is the square root of each diagonal entry
  and its solve two applications of the pivot, the dense path's operations. A zero right-hand side
  keeps its sign here; from 64 rows the dense device path's blocked dtrsm turns some -0.0 into
  +0.0 (measured), so the two can differ in the sign of a zero, never in a value.
- Not bitwise to a dense factorisation in general: the elimination and summation orders differ. The
  method is backward stable for SPD systems in any order.

Padding (plans are padded to uniform shapes across levels): a padded entry or node reads and writes
a sink slot appended to the value array (position F, or n for a node vector), which nothing real
reads; a padded pairwise step adds -0.0, the exact identity of IEEE addition; an output with no
terms takes +0.0, so subtracting it leaves its value exactly (signed zeros included).

A pivot that is not positive gives NaN (the square root of a negative) or an infinite reciprocal in
the factor, as the dense Cholesky's does. The callers' acceptance checks (finite factors, the
solves' residuals) refuse it; nothing here regularises.
"""

import heapq
import math
from typing import NamedTuple

import numpy as np

# The level loop's static gate (by the plan's shape): up to this many levels a single-band pass is
# unrolled as written; above, the same pass runs as a lax.fori_loop over the levels on the device
# (the host always loops in Python). Multi-band plans unroll only 1-level bands (capped at
# UNROLLED_LEVELS) so compile graphs stay compact. All forms perform the exact same operations in
# the exact same order.
UNROLLED_LEVELS = 16
# Rank #3: index arrays in device/layout plans use int32 (SPARSE_MAX_ENTRIES = 2^24 << 2^31 - 1)
# and split large multi-level elimination trees into <= MAX_BANDS contiguous level bands to avoid
# padding narrow upper levels to the widest leaf level (0 ULP bitwise identical).
INDEX_DTYPE = np.int32
INDEX_MAX = int(np.iinfo(INDEX_DTYPE).max)
MAX_BANDS = 3
BAND_MIN_ENTRIES = 16_384
BAND_SAVING_RATIO = 0.85


def _check_index_bound(maximum):
    if int(maximum) > INDEX_MAX:
        raise ValueError(
            f"Sparse plan index {int(maximum)} exceeds {INDEX_DTYPE.__name__} limit ({INDEX_MAX})"
        )


def index_array(values):
    """Convert non-negative sparse plan indices to INDEX_DTYPE after checking the int32 bound."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.size:
        low, high = int(arr.min()), int(arr.max())
        if low < 0:
            raise ValueError(f"Sparse plan index {low} must be non-negative")
        _check_index_bound(high)
    return arr.astype(INDEX_DTYPE, copy=False)


class Symbolic(NamedTuple):
    """The host's structure of one SPD pattern in its elimination order (not layout leaves).

    The factor's entries are stored column by column in elimination order: column k (the k-th
    eliminated node, order[k]) holds its diagonal, then its below rows ascending in rank."""

    size: int
    order: object  # [n] int64: the elimination order (order[k] is the k-th eliminated node).
    rank: object  # [n] int64: the inverse permutation.
    column_start: object  # [n + 1] int64: column k's entries are column_start[k]:column_start[k+1].
    row: object  # [F] int64: each entry's row, as a node.
    column: object  # [F] int64: each entry's column, as a node.
    parent: object  # [n] int64: the elimination tree by rank (-1 at a root).
    level: object  # [n] int64: each column's level by rank (leaves 0; a parent above its children).
    structure: tuple  # per rank: the ranks of the column's below rows, ascending.
    position: dict  # (row rank, column rank) -> the entry's position, row rank >= column rank.


class _FactorBand(NamedTuple):
    entry: object
    pivot: object
    is_pivot: object
    terms: object
    pairs: object
    out: object


class FactorPlan(NamedTuple):
    """The numeric factor's plan: up to MAX_BANDS contiguous level bands (Band 0 plus optional
    Band 1 and Band 2, empty [0, ...] when unused), each holding its columns' entries and update
    terms in int32, plus the shared factor column array."""

    entry: object  # [L0, E0] int32: band 0's entries (factor positions; padding: the sink F).
    pivot: object  # [L0, E0] int32: each entry's column pivot, as a slot of `entry` (padding: 0).
    is_pivot: object  # [L0, E0] bool.
    terms: object  # [L0, 2, T0] int32: each update term's two factor positions (padding: 0).
    pairs: object  # [L0, 2, S0, N0] int32: the terms' pairwise sums per entry (pairwise_plan).
    out: object  # [L0, E0] int32: each entry's sum among the last partials.
    b1_entry: object  # [L1, E1] int32 (L1 == 0 when single-band).
    b1_pivot: object  # [L1, E1] int32.
    b1_is_pivot: object  # [L1, E1] bool.
    b1_terms: object  # [L1, 2, T1] int32.
    b1_pairs: object  # [L1, 2, S1, N1] int32.
    b1_out: object  # [L1, E1] int32.
    b2_entry: object  # [L2, E2] int32 (L2 == 0 when <= 2 bands).
    b2_pivot: object  # [L2, E2] int32.
    b2_is_pivot: object  # [L2, E2] bool.
    b2_terms: object  # [L2, 2, T2] int32.
    b2_pairs: object  # [L2, 2, S2, N2] int32.
    b2_out: object  # [L2, E2] int32.
    column: object  # [F] int32: each factor entry's column, as a node (its shape is the factor's).


class _SolveBand(NamedTuple):
    node: object
    pivot: object
    forward: object
    forward_pairs: object
    forward_out: object
    back: object
    back_pairs: object
    back_out: object


class SolvePlan(NamedTuple):
    """The solves' plan: up to MAX_BANDS contiguous level bands (Band 0 plus optional Band 1 and
    Band 2, empty [0, ...] when unused), each holding its columns as nodes, pivots, and terms."""

    node: object  # [L0, P0] int32: band 0's columns, as nodes (padding: the sink n).
    pivot: object  # [L0, P0] int32: their pivots' factor positions (padding: 0).
    forward: object  # [L0, 2, Tf0] int32: each forward term's factor position and node.
    forward_pairs: object  # [L0, 2, Sf0, Nf0] int32.
    forward_out: object  # [L0, P0] int32.
    back: object  # [L0, 2, Tb0] int32: each back term's factor position and node.
    back_pairs: object  # [L0, 2, Sb0, Nb0] int32.
    back_out: object  # [L0, P0] int32.
    b1_node: object  # [L1, P1] int32 (L1 == 0 when single-band).
    b1_pivot: object  # [L1, P1] int32.
    b1_forward: object  # [L1, 2, Tf1] int32.
    b1_forward_pairs: object  # [L1, 2, Sf1, Nf1] int32.
    b1_forward_out: object  # [L1, P1] int32.
    b1_back: object  # [L1, 2, Tb1] int32.
    b1_back_pairs: object  # [L1, 2, Sb1, Nb1] int32.
    b1_back_out: object  # [L1, P1] int32.
    b2_node: object  # [L2, P2] int32 (L2 == 0 when <= 2 bands).
    b2_pivot: object  # [L2, P2] int32.
    b2_forward: object  # [L2, 2, Tf2] int32.
    b2_forward_pairs: object  # [L2, 2, Sf2, Nf2] int32.
    b2_forward_out: object  # [L2, P2] int32.
    b2_back: object  # [L2, 2, Tb2] int32.
    b2_back_pairs: object  # [L2, 2, Sb2, Nb2] int32.
    b2_back_out: object  # [L2, P2] int32.


class ProductPlan(NamedTuple):
    """A matrix-vector product's plan on a symmetric pattern with its whole diagonal. Its entries
    are in row order, then column order; a value array on the pattern follows that order."""

    row: object  # [nnz] int32: each entry's row.
    column: object  # [nnz] int32: each entry's column.
    pairs: object  # [2, S, N] int32: the row sums' pairwise plan over the entries.
    out: object  # [n] int32: each row's sum among the last partials.
    diagonal: object  # [n] int32: each row's diagonal entry.


def _neighbours(size, rows, columns):
    rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
    if rows.shape != columns.shape or rows.ndim != 1:
        raise ValueError("A sparse pattern's coordinates must be two equal one-dimensional arrays")
    if rows.size and (min(rows.min(), columns.min()) < 0 or max(rows.max(), columns.max()) >= size):
        raise ValueError("A sparse pattern's coordinates must lie within its size")
    neighbours = [set() for _ in range(size)]
    for i, j in zip(rows.tolist(), columns.tolist(), strict=True):
        if i != j:
            neighbours[i].add(j)
            neighbours[j].add(i)
    return neighbours


def minimum_degree(size, rows, columns):
    """A minimum-degree elimination order of a symmetric pattern (its off-diagonal coordinates,
    either or both triangles): repeatedly the node of least current degree in the elimination graph,
    ties by the least original degree and then the smallest index (so an arrowhead's hub, tied at
    the end with its last leaf, goes last: two levels); its neighbours then form a clique. A heap of
    (degree, original degree, index), entries made stale by a degree change skipped. Deterministic,
    NumPy and the standard library only."""
    adjacency = _neighbours(size, rows, columns)
    original = [len(a) for a in adjacency]
    heap = [(original[i], original[i], i) for i in range(size)]
    heapq.heapify(heap)
    alive = [True] * size
    order = []
    while heap:
        degree, _, node = heapq.heappop(heap)
        if not alive[node] or degree != len(adjacency[node]):
            continue
        alive[node] = False
        order.append(node)
        neighbours = adjacency[node]
        for a in neighbours:
            adjacency[a].discard(node)
            adjacency[a] |= neighbours - {a}
            heapq.heappush(heap, (len(adjacency[a]), original[a], a))
        adjacency[node] = set()
    return np.asarray(order, dtype=np.int64)


def bind(size, rows, columns, order=None):
    """The Symbolic of an SPD pattern of `size` nodes whose off-diagonal entries are at (rows,
    columns) (either or both triangles; the diagonal is implied), in `order` (default
    minimum_degree)."""
    if type(size) is not int or size < 1:
        raise ValueError("A sparse pattern needs a positive integer size")
    neighbours = _neighbours(size, rows, columns)
    if order is None:
        order = minimum_degree(size, rows, columns)
    order = np.asarray(order, dtype=np.int64)
    if order.shape != (size,) or sorted(order.tolist()) != list(range(size)):
        raise ValueError("The elimination order must be a permutation")
    rank = np.empty(size, dtype=np.int64)
    rank[order] = np.arange(size)
    # Symbolic factorisation: column k's rows are its own later neighbours and those of every child
    # column above k (the elimination tree's union rule).
    below = [set() for _ in range(size)]
    for i in range(size):
        r = int(rank[i])
        below[r].update(int(rank[a]) for a in neighbours[i] if rank[a] > r)
    parent = np.full(size, -1, dtype=np.int64)
    for k in range(size):
        if below[k]:
            p = min(below[k])
            parent[k] = p
            below[p] |= below[k] - {p}
    structure = tuple(tuple(sorted(b)) for b in below)
    column_start = np.zeros(size + 1, dtype=np.int64)
    column_start[1:] = np.cumsum([1 + len(b) for b in structure])
    entry_row, entry_column, position = [], [], {}
    for k, rows_k in enumerate(structure):
        for r in (k, *rows_k):
            position[(r, k)] = len(entry_row)
            entry_row.append(int(order[r]))
            entry_column.append(int(order[k]))
    level = np.zeros(size, dtype=np.int64)
    for k in range(size):
        if parent[k] >= 0:
            level[parent[k]] = max(level[parent[k]], level[k] + 1)
    return Symbolic(
        size=size,
        order=order,
        rank=rank,
        column_start=column_start,
        row=np.asarray(entry_row, dtype=np.int64),
        column=np.asarray(entry_column, dtype=np.int64),
        parent=parent,
        level=level,
        structure=structure,
        position=position,
    )


def positions(symbolic, rows, columns):
    """The factor positions of the entries (rows[q], columns[q]) (nodes, either orientation), each
    in the bound pattern (a KeyError otherwise)."""
    s = symbolic
    _check_index_bound(int(s.column_start[-1]))
    out = np.empty(len(rows), dtype=INDEX_DTYPE)
    pairs = zip(np.asarray(rows).tolist(), np.asarray(columns).tolist(), strict=True)
    for q, (i, j) in enumerate(pairs):
        a, b = int(s.rank[i]), int(s.rank[j])
        out[q] = s.position[(max(a, b), min(a, b))]
    return out


def _row_structures(symbolic):
    """Per rank r, the column ranks m < r whose column holds row r, ascending."""
    rows = [[] for _ in range(symbolic.size)]
    for m, rows_m in enumerate(symbolic.structure):
        for r in rows_m:
            rows[r].append(m)
    return rows


def _levels(symbolic):
    """The column ranks of each level, ascending."""
    count = int(symbolic.level.max(initial=-1)) + 1
    return [np.flatnonzero(symbolic.level == value).tolist() for value in range(count)]


def _pairwise_steps(segments):
    """The pairwise steps of one set of segments (lists of indices into the partials before the
    first step): a list of steps, each a list of (left, right) pairs whose None stands for the
    identity slot; and each segment's final partial (None when empty)."""
    current = [list(segment) for segment in segments]
    steps = []
    while any(len(c) > 1 for c in current):
        step, following = [], []
        for c in current:
            new = []
            for a in range(0, len(c), 2):
                step.append((c[a], c[a + 1] if a + 1 < len(c) else None))
                new.append(len(step) - 1)
            following.append(new)
        steps.append(step)
        current = following
    return steps, [c[0] if c else None for c in current]


def _padded_folds(groups, term_count):
    """pairs [G, 2, S, N] and out [G, M] for G groups of segments (each group: a list of segments, a
    segment a list of term indices into an array of term_count terms), padded to common shapes. The
    identity slot follows each step's input (index term_count before the first step, N after); the
    empty slot is the one after it. A group with fewer steps passes its partials through."""
    built = [_pairwise_steps(segments) for segments in groups]
    depth = max((len(steps) for steps, _ in built), default=0)
    padded = []
    for steps, finals in built:
        steps = [list(step) for step in steps]
        live = len(steps[-1]) if steps else None  # Partials alive after the last real step.
        while len(steps) < depth:
            if live is None:  # No step yet: the terms pass through, one partial each.
                live = max((f + 1 for f in finals if f is not None), default=0)
            steps.append([(k, None) for k in range(live)])
        padded.append((steps, finals))
    width = max((len(step) for steps, _ in padded for step in steps), default=0)
    count = len(groups)
    outputs = max((len(finals) for _, finals in padded), default=0)
    _check_index_bound(max(term_count, width) + 1)
    pairs = np.zeros((count, 2, depth, width), dtype=INDEX_DTYPE)
    out = np.zeros((count, outputs), dtype=INDEX_DTYPE)
    for g, (steps, finals) in enumerate(padded):
        for s, step in enumerate(steps):
            identity = term_count if s == 0 else width
            pairs[g, :, s, :] = identity
            for k, (a, b) in enumerate(step):
                pairs[g, 0, s, k] = a
                pairs[g, 1, s, k] = identity if b is None else b
        empty = (term_count if depth == 0 else width) + 1
        out[g, :] = empty
        for m, f in enumerate(finals):
            out[g, m] = empty if f is None else f
    return pairs, out


def pairwise_plan(segments, term_count):
    """pairs [2, S, N] and out [M] for fold: segment m's terms (indices into an array of term_count
    terms, in summation order) summed in adjacent pairs, step by step."""
    pairs, out = _padded_folds([segments], term_count)
    return pairs[0], out[0]


def _barrier(values, xp):
    """jax.lax.optimization_barrier on the device; the identity on the host."""
    if xp is np:
        return values
    import jax

    return jax.lax.optimization_barrier(values)


def _tail(partial, xp):
    """The identity (-0.0) and empty (+0.0) slots appended after a partial array's first axis."""
    shape = (1, *partial.shape[1:])
    return xp.concatenate(
        (partial, xp.full(shape, -0.0, dtype=partial.dtype), xp.zeros(shape, dtype=partial.dtype))
    )


def fold(terms, pairs, out, *, xp):
    """Segmented pairwise sums along the first axis (pairwise_plan's plan): one sum per output, +0.0
    for an output with no terms. Trailing axes are independent."""
    partial = terms
    for s in range(pairs.shape[-2]):
        padded = _tail(partial, xp)
        partial = padded[pairs[0, s]] + padded[pairs[1, s]]
    return _tail(partial, xp)[out]


def _broadcast(values, like):
    """values [k] shaped to multiply an array [k, ...] along its first axis."""
    return values.reshape(values.shape + (1,) * (like.ndim - 1))


def _set(values, index, updates, *, xp):
    if xp is np:
        out = np.array(values, copy=True)
        out[index] = updates
        return out
    return values.at[index].set(updates)


def _arrays(plan, xp):
    """The plan's arrays as xp arrays (the device's level loop indexes them by a traced level)."""
    return plan if xp is np else type(plan)(*(xp.asarray(a) for a in plan))


def _loop(count, body, carry, *, xp, reverse=False, unroll=None):
    """body(level, carry) for each level in order (or reversed): unrolled up to `unroll` (default
    UNROLLED_LEVELS), a lax.fori_loop on the device above (same operations in the same order)."""
    limit = UNROLLED_LEVELS if unroll is None else unroll
    if xp is np or count <= limit:
        for k in reversed(range(count)) if reverse else range(count):
            carry = body(k, carry)
        return carry
    import jax

    if reverse:
        return jax.lax.fori_loop(0, count, lambda i, c: body(count - 1 - i, c), carry)
    return jax.lax.fori_loop(0, count, body, carry)


def _fold_stats(segments):
    """(depth, real_width, passthrough_width) for one level's pairwise fold."""
    longest = max((len(seg) for seg in segments), default=0)
    depth = 0 if longest <= 1 else math.ceil(math.log2(longest))
    if depth > 0:
        return depth, sum((len(seg) + 1) // 2 for seg in segments), 0
    return 0, 0, max((seg[0] + 1 for seg in segments if seg), default=0)


def _dp_band_cuts(n_levels, max_bands, row_cost_fn):
    """Exact O(K * L^2) DP partitioning [0, n_levels) into <= max_bands contiguous bands minimizing
    total padded plan entries. Returns [0, n_levels] (single band) unless the 1-band plan meets
    BAND_MIN_ENTRIES and multi-band cuts entries below BAND_SAVING_RATIO of the 1-band cost."""
    if not (1 <= max_bands <= MAX_BANDS):
        raise ValueError(f"max_bands must lie in 1..{MAX_BANDS}, got {max_bands}")
    if n_levels <= 1 or max_bands == 1:
        return [0, n_levels]
    single = row_cost_fn(0, n_levels)
    if single < BAND_MIN_ENTRIES:
        return [0, n_levels]
    k_max = min(max_bands, n_levels)
    inf = 1 << 62
    dp = [[inf] * (n_levels + 1) for _ in range(k_max + 1)]
    prev = [[-1] * (n_levels + 1) for _ in range(k_max + 1)]
    dp[0][0] = 0
    for k in range(1, k_max + 1):
        for j in range(k, n_levels + 1):
            best, best_i = row_cost_fn(k - 1, j, dp[k - 1])
            dp[k][j] = best
            prev[k][j] = best_i
    best_k = min(range(1, k_max + 1), key=lambda k: dp[k][n_levels])
    if dp[best_k][n_levels] >= BAND_SAVING_RATIO * single:
        return [0, n_levels]
    cuts = [n_levels]
    cur, k = n_levels, best_k
    while k > 0:
        cur = prev[k][cur]
        cuts.append(cur)
        k -= 1
    cuts.reverse()
    return cuts


def _empty_factor_band():
    return _FactorBand(
        np.zeros((0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 0), dtype=bool),
        np.zeros((0, 2, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 2, 0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 0), dtype=INDEX_DTYPE),
    )


def _empty_solve_band():
    return _SolveBand(
        np.zeros((0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 2, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 2, 0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 2, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 2, 0, 0), dtype=INDEX_DTYPE),
        np.zeros((0, 0), dtype=INDEX_DTYPE),
    )


def _factor_bands(plan):
    all_bands = (
        _FactorBand(plan.entry, plan.pivot, plan.is_pivot, plan.terms, plan.pairs, plan.out),
        _FactorBand(
            plan.b1_entry, plan.b1_pivot, plan.b1_is_pivot, plan.b1_terms, plan.b1_pairs,
            plan.b1_out,
        ),
        _FactorBand(
            plan.b2_entry, plan.b2_pivot, plan.b2_is_pivot, plan.b2_terms, plan.b2_pairs,
            plan.b2_out,
        ),
    )
    return tuple(b for b in all_bands if b.entry.shape[0] > 0)


def _solve_bands(plan):
    all_bands = (
        _SolveBand(
            plan.node, plan.pivot, plan.forward, plan.forward_pairs, plan.forward_out,
            plan.back, plan.back_pairs, plan.back_out,
        ),
        _SolveBand(
            plan.b1_node, plan.b1_pivot, plan.b1_forward, plan.b1_forward_pairs,
            plan.b1_forward_out, plan.b1_back, plan.b1_back_pairs, plan.b1_back_out,
        ),
        _SolveBand(
            plan.b2_node, plan.b2_pivot, plan.b2_forward, plan.b2_forward_pairs,
            plan.b2_forward_out, plan.b2_back, plan.b2_back_pairs, plan.b2_back_out,
        ),
    )
    return tuple(b for b in all_bands if b.node.shape[0] > 0)


def factor_levels(plan):
    """Total number of elimination levels across all non-empty bands of a FactorPlan."""
    return sum(int(b.entry.shape[0]) for b in _factor_bands(plan))


def solve_levels(plan):
    """Total number of elimination levels across all non-empty bands of a SolvePlan."""
    return sum(int(b.node.shape[0]) for b in _solve_bands(plan))


def factor_plan(symbolic, *, max_bands=MAX_BANDS):
    """The FactorPlan of a Symbolic (host)."""
    s, rows_of = symbolic, _row_structures(symbolic)
    sink = int(s.column_start[-1])
    _check_index_bound(max(sink, s.size))
    levels, groups, entries, pivots, flags, all_terms = _levels(s), [], [], [], [], []
    e_len, t_len, d_len, pw_r, pw_p = [], [], [], [], []
    for columns in levels:
        entry, pivot, is_pivot, terms, segments = [], [], [], [], []
        for k in columns:
            own = len(entry)
            for r in (k, *s.structure[k]):
                entry.append(s.position[(r, k)])
                pivot.append(own)
                is_pivot.append(r == k)
                common = rows_of[k] if r == k else sorted(set(rows_of[r]) & set(rows_of[k]))
                segment = []
                for m in common:
                    segment.append(len(terms))
                    terms.append((s.position[(r, m)], s.position[(k, m)]))
                segments.append(segment)
        entries.append(entry)
        pivots.append(pivot)
        flags.append(is_pivot)
        all_terms.append(terms)
        groups.append(segments)
        e_len.append(len(entry))
        t_len.append(len(terms))
        d, pr, pp = _fold_stats(segments)
        d_len.append(d)
        pw_r.append(pr)
        pw_p.append(pp)

    def row_cost(lo_min, j, prev_dp=None):
        mx_w = mx_tc = mx_d = mx_pr = mx_pp = 0
        best, best_i = 1 << 62, -1
        for i in range(j - 1, lo_min - 1, -1):
            if e_len[i] > mx_w:
                mx_w = e_len[i]
            if t_len[i] > mx_tc:
                mx_tc = t_len[i]
            if d_len[i] > mx_d:
                mx_d = d_len[i]
            if pw_r[i] > mx_pr:
                mx_pr = pw_r[i]
            if pw_p[i] > mx_pp:
                mx_pp = pw_p[i]
            pw = (mx_pr if mx_pr >= mx_pp else mx_pp) if mx_d > 0 else 0
            cost = (j - i) * (4 * mx_w + 2 * mx_tc + 2 * mx_d * pw)
            if prev_dp is None:
                if i == lo_min:
                    return cost
            else:
                cand = prev_dp[i] + cost
                if cand < best:
                    best, best_i = cand, i
        return best, best_i

    cuts = _dp_band_cuts(len(levels), max_bands, row_cost)
    built = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        count = hi - lo
        b_entries, b_pivots, b_flags = entries[lo:hi], pivots[lo:hi], flags[lo:hi]
        b_terms, b_groups = all_terms[lo:hi], groups[lo:hi]
        width = max(len(e) for e in b_entries)
        term_count = max(len(t) for t in b_terms)
        _check_index_bound(max(sink, width, term_count))
        pairs, out = _padded_folds(b_groups, term_count)
        shape = (count, width)
        plan_entry = np.full(shape, sink, dtype=INDEX_DTYPE)
        plan_pivot = np.zeros(shape, dtype=INDEX_DTYPE)
        plan_is_pivot = np.zeros(shape, dtype=bool)
        plan_terms = np.zeros((count, 2, term_count), dtype=INDEX_DTYPE)
        for v in range(count):
            n_e = len(b_entries[v])
            plan_entry[v, :n_e] = b_entries[v]
            plan_pivot[v, :n_e] = b_pivots[v]
            plan_is_pivot[v, :n_e] = b_flags[v]
            if b_terms[v]:
                plan_terms[v, :, : len(b_terms[v])] = np.asarray(b_terms[v], dtype=INDEX_DTYPE).T
        built.append(
            _FactorBand(plan_entry, plan_pivot, plan_is_pivot, plan_terms, pairs, out[:, :width])
        )
    while len(built) < MAX_BANDS:
        built.append(_empty_factor_band())
    return FactorPlan(*built[0], *built[1], *built[2], index_array(s.column))


def solve_plan(symbolic, *, max_bands=MAX_BANDS):
    """The SolvePlan of a Symbolic (host)."""
    s, rows_of = symbolic, _row_structures(symbolic)
    _check_index_bound(max(int(s.column_start[-1]), s.size))
    levels = _levels(s)
    forward_groups, forward_terms, back_groups, back_terms = [], [], [], []
    w_len, ft_len, fd_len, fpw_r, fpw_p = [], [], [], [], []
    bt_len, bd_len, bpw_r, bpw_p = [], [], [], []
    for columns in levels:
        terms, segments = [], []
        for k in columns:  # Forward: row k's earlier columns.
            segments.append(list(range(len(terms), len(terms) + len(rows_of[k]))))
            terms += [(s.position[(k, m)], int(s.order[m])) for m in rows_of[k]]
        forward_groups.append(segments)
        forward_terms.append(terms)
        fd, fpr, fpp = _fold_stats(segments)
        w_len.append(len(columns))
        ft_len.append(len(terms))
        fd_len.append(fd)
        fpw_r.append(fpr)
        fpw_p.append(fpp)

        terms, segments = [], []
        for k in columns:  # Back: column k's later rows.
            segments.append(list(range(len(terms), len(terms) + len(s.structure[k]))))
            terms += [(s.position[(r, k)], int(s.order[r])) for r in s.structure[k]]
        back_groups.append(segments)
        back_terms.append(terms)
        bd, bpr, bpp = _fold_stats(segments)
        bt_len.append(len(terms))
        bd_len.append(bd)
        bpw_r.append(bpr)
        bpw_p.append(bpp)

    def row_cost(lo_min, j, prev_dp=None):
        mx_w = mx_ft = mx_fd = mx_fpr = mx_fpp = 0
        mx_bt = mx_bd = mx_bpr = mx_bpp = 0
        best, best_i = 1 << 62, -1
        for i in range(j - 1, lo_min - 1, -1):
            if w_len[i] > mx_w:
                mx_w = w_len[i]
            if ft_len[i] > mx_ft:
                mx_ft = ft_len[i]
            if fd_len[i] > mx_fd:
                mx_fd = fd_len[i]
            if fpw_r[i] > mx_fpr:
                mx_fpr = fpw_r[i]
            if fpw_p[i] > mx_fpp:
                mx_fpp = fpw_p[i]
            if bt_len[i] > mx_bt:
                mx_bt = bt_len[i]
            if bd_len[i] > mx_bd:
                mx_bd = bd_len[i]
            if bpw_r[i] > mx_bpr:
                mx_bpr = bpw_r[i]
            if bpw_p[i] > mx_bpp:
                mx_bpp = bpw_p[i]
            fpw = (mx_fpr if mx_fpr >= mx_fpp else mx_fpp) if mx_fd > 0 else 0
            bpw = (mx_bpr if mx_bpr >= mx_bpp else mx_bpp) if mx_bd > 0 else 0
            cost = (j - i) * (4 * mx_w + 2 * (mx_ft + mx_bt) + 2 * (mx_fd * fpw + mx_bd * bpw))
            if prev_dp is None:
                if i == lo_min:
                    return cost
            else:
                cand = prev_dp[i] + cost
                if cand < best:
                    best, best_i = cand, i
        return best, best_i

    cuts = _dp_band_cuts(len(levels), max_bands, row_cost)
    def _pack_terms(groups, terms, rows, out_width):
        count = max(len(t) for t in terms)
        pairs, out = _padded_folds(groups, count)
        packed = np.zeros((rows, 2, count), dtype=INDEX_DTYPE)
        for v, t in enumerate(terms):
            if t:
                packed[v, :, : len(t)] = np.asarray(t, dtype=INDEX_DTYPE).T
        return packed, pairs, out[:, :out_width]

    built = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        sub = levels[lo:hi]
        m = hi - lo
        width = max(len(c) for c in sub)
        node = np.full((m, width), s.size, dtype=INDEX_DTYPE)
        pivot = np.zeros((m, width), dtype=INDEX_DTYPE)
        for v, columns in enumerate(sub):
            node[v, : len(columns)] = s.order[columns]
            pivot[v, : len(columns)] = s.column_start[columns]

        built.append(
            _SolveBand(
                node,
                pivot,
                *_pack_terms(forward_groups[lo:hi], forward_terms[lo:hi], m, width),
                *_pack_terms(back_groups[lo:hi], back_terms[lo:hi], m, width),
            )
        )
    while len(built) < MAX_BANDS:
        built.append(_empty_solve_band())
    return SolvePlan(*built[0], *built[1], *built[2])


def product_plan(size, rows, columns):
    """The ProductPlan of the symmetric pattern of `size` nodes with off-diagonal entries at (rows,
    columns) (either or both triangles) and its whole diagonal."""
    neighbours = _neighbours(size, rows, columns)
    entry_row, entry_column, segments = [], [], []
    diagonal = np.zeros(size, dtype=INDEX_DTYPE)
    for i in range(size):
        start = len(entry_row)
        for j in sorted(neighbours[i] | {i}):
            if j == i:
                _check_index_bound(len(entry_row))
                diagonal[i] = len(entry_row)
            entry_row.append(i)
            entry_column.append(j)
        segments.append(list(range(start, len(entry_row))))
    _check_index_bound(max(size, len(entry_row)))
    pairs, out = pairwise_plan(segments, len(entry_row))
    return ProductPlan(
        np.asarray(entry_row, dtype=INDEX_DTYPE),
        np.asarray(entry_column, dtype=INDEX_DTYPE),
        pairs,
        out,
        diagonal,
    )


def product(values, x, plan, *, xp):
    """A x for the matrix A whose entries on the plan's pattern are `values` (x [n] or [n, ...]; its
    trailing axes are independent): each row's products summed in the plan's pairwise order."""
    terms = _barrier(_broadcast(values, x) * x[plan.column], xp)
    return fold(terms, plan.pairs, plan.out, xp=xp)


def factor(values, plan, *, xp):
    """The numeric factor (module docstring) of an assembled value array [F] (the system's entries
    at their factor positions, zero at the fill): the factor's entries at the same positions."""
    plan = _arrays(plan, xp)
    bands = _factor_bands(plan)
    unroll = UNROLLED_LEVELS if len(bands) == 1 else min(UNROLLED_LEVELS, 1)
    v = xp.concatenate((values, xp.zeros(1, dtype=values.dtype)))  # The sink.
    for band in bands:
        with_terms = band.terms.shape[-1] > 0

        def level(k, v, band=band, with_terms=with_terms):
            entry, pivot, is_pivot = band.entry[k], band.pivot[k], band.is_pivot[k]
            acc = v[entry]
            if with_terms:
                terms = _barrier(v[band.terms[k, 0]] * v[band.terms[k, 1]], xp)
                acc = acc - fold(terms, band.pairs[k], band.out[k], xp=xp)
            root = xp.sqrt(xp.where(is_pivot, acc, 1.0))
            return _set(v, entry, xp.where(is_pivot, root, acc * (1.0 / root[pivot])), xp=xp)

        v = _loop(band.entry.shape[0], level, v, xp=xp, unroll=unroll)
    return v[:-1]


def solve(factor_values, rhs, plan, *, xp):
    """x with A x = rhs for the factored A (rhs [n] or [n, ...], in node order; its trailing axes
    are independent)."""
    f, plan = factor_values, _arrays(plan, xp)
    bands = _solve_bands(plan)
    unroll = UNROLLED_LEVELS if len(bands) == 1 else min(UNROLLED_LEVELS, 1)
    y = xp.concatenate((rhs, xp.zeros((1, *rhs.shape[1:]), dtype=rhs.dtype)))  # The sink.

    def substitute(k, y, band, terms, pairs, out):
        node, pivot = band.node[k], _broadcast(f[band.pivot[k]], y)
        known = y[node]
        if terms.shape[-1] > 0:
            products = _barrier(_broadcast(f[terms[k, 0]], y) * y[terms[k, 1]], xp)
            known = known - fold(products, pairs[k], out[k], xp=xp)
        if xp is np:  # The dense host solve's division (module docstring).
            return _set(y, node, known / pivot, xp=xp)
        return _set(y, node, known * (1.0 / pivot), xp=xp)  # The device dtrsm's reciprocal.

    for band in bands:
        y = _loop(
            band.node.shape[0],
            lambda k, y, band=band: substitute(
                k, y, band, band.forward, band.forward_pairs, band.forward_out
            ),
            y,
            xp=xp,
            unroll=unroll,
        )
    for band in reversed(bands):
        y = _loop(
            band.node.shape[0],
            lambda k, y, band=band: substitute(
                k, y, band, band.back, band.back_pairs, band.back_out
            ),
            y,
            xp=xp,
            reverse=True,
            unroll=unroll,
        )
    return y[:-1]


def finite(factor_values, *, xp):
    """Whether every factor entry is finite (the sink excluded: factor returns none)."""
    return xp.all(xp.isfinite(factor_values))
