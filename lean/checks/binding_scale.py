"""Check all-direction bounds for one saved three-ligand binding input.

Run on the JSON from binding_response.py --curvature. Only 'stored' uses
the engine matrices. 'before_rounding' encloses the true response and then
allows a full binary64 neighbor either side of each nearest entry.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import binding_pivot as pivot

K, W, M = pivot.K, pivot.W, math.lcm(*pivot.K)
GAMMA = (Q(3, 10**22), Q(3, 2000), Q(47, 50))
EPS = Q(1, 2**51)


def squared_error(lower, upper, low, high, scale):
    """Upper bound the squared error in units D_i D_j, entry by entry."""
    return max(
        max(abs(lower[i][j] - high[i][j]), abs(upper[i][j] - low[i][j])) ** 2
        / (scale[i] * scale[j])
        for i in pivot.INDEX
        for j in pivot.INDEX
    )


def adjacent(a, direction):
    return pivot.matrix(lambda i, j: pivot.neighbor(a[i][j], direction))


def down(value):
    """Shorten reported bounds outwards, after all exact comparisons."""
    return Q(math.floor(value * 10**60), 10**60)


def report(rows):
    first = pivot.report(rows)
    assert all(k * w == M for k, w in zip(K, W, strict=True))
    # Halving the log first tightens the share bounds even for the
    # smallest concentration. The power is applied to exact fractions.
    xlo, xhi = zip(*(pivot.exponential(u / 2) for u in pivot.LOGS), strict=True)
    xlo = tuple(x * x for x in xlo)
    xhi = tuple(x * x for x in xhi)
    partition_lo = 1 + sum(x**-k for x, k in zip(xhi, K, strict=True))
    partition_hi = 1 + sum(x**-k for x, k in zip(xlo, K, strict=True))
    p_lo = [x**-k / partition_hi for x, k in zip(xhi, K, strict=True)]
    free_lo, free_hi = ([x * w**2 for x, w in zip(xs, W, strict=True)] for xs in (xlo, xhi))
    hlo, hhi = pivot.enclose()
    records = []
    for j, gamma in enumerate(GAMMA):
        # Unit binder. D is the free contribution plus a second moment
        # around release j. Test the hypotheses with rational bounds.
        if not (
            0 < gamma < 1 and gamma <= p_lo[j] and gamma * (2 - gamma) * sum(free_hi) <= free_lo[j]
        ):
            raise ArithmeticError("insufficient pivot share")
        scale = [x + k**2 * p for x, k, p in zip(xlo, K, p_lo, strict=True)]
        scale[j] = sum(free_lo) + M**2 / partition_hi
        assert min(scale) > 0
        low, high = pivot.change(hlo, j), pivot.change(hhi, j)
        nearest = first["reference_before_rounding"][j]["nearest_mM"]
        lo = adjacent(nearest, -math.inf)
        hi = adjacent(nearest, math.inf)
        # Check the full Cartesian product of intervals, without relying
        # on failure or success at any particular perturbed matrix.
        if squared_error(lo, hi, low, high, scale) > EPS**2:
            raise ArithmeticError("entry envelope exceeded")
        bound = len(K) * EPS / gamma
        records.append(
            dict(
                column=j + 1,
                gamma=str(gamma),
                release_share_lower=str(down(p_lo[j])),
                free_share_lower=str(down(free_lo[j] / sum(free_hi))),
                upper=str(2 - gamma),
                relative_error_upper=str(bound),
                strict_sign_certified=bound < 1,
            )
        )

    # The pivot coordinate probes w for every column choice. An exact
    # congruence of stored entries is a different experiment.
    def common(a):
        return sum(a[i][j] * W[i] * W[j] for i in pivot.INDEX for j in pivot.INDEX)

    # All released forms have the same projected count. Only the
    # base differs. This expression avoids subtracting large moments.
    lower = sum(free_lo) + M**2 * (1 - 1 / partition_lo) / partition_hi
    upper = sum(free_hi) + M**2 * (1 - 1 / partition_hi) / partition_lo
    if not 0 < common(hlo) <= lower <= upper <= common(hhi):
        raise ArithmeticError("projected and entry bounds disagree")
    stored = {}
    for r in rows:
        if tuple(r["release_counts"]) == K:
            h = [[Q(z) for z in row] for row in r["matrix_mM"]]
            along = common(h)
            stored[r["backend"]] = dict(
                common_mM=str(along),
                relative_error_lower=str(down(max(Q(), lower - along, along - upper) / upper)),
            )
    return dict(
        weights=W,
        epsilon=str(EPS),
        before_rounding=records,
        stored=stored,
        reference_mM=[str(down(lower)), str(-down(-upper))],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curvature", type=Path)
    args = parser.parse_args()
    try:
        result = report(json.loads(args.curvature.read_text())["rows"])
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))
