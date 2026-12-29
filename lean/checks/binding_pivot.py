"""Project the saved unit-binder, three-release test into each possible basis.

Reads binding_response.py --curvature output. Only the original matrices
are engine observations. A separate rational calculation changes coordinates
before rounding, then varies the entries of each nearest symmetric matrix
by up to one binary64 neighbor each way. No Newton iteration is run.
"""

import argparse
import itertools
import json
import math
from fractions import Fraction as Q
from pathlib import Path

from binding_resolution import BACKENDS, nearest

K = (7, 9, 11)
W = tuple(math.lcm(*K) // k for k in K)
LOGS = (-41.10934415174217, -36.84594798216156, -30.647473966933717)
INDEX = range(3)


def exponential(u):
    """Enclose exp(u) for -64 < u < 0, using the exact binary input."""
    if not -64 < u < 0:
        raise ValueError("log concentration outside series bounds")
    t = Q(u) / 64
    # Alternating Taylor bounds at t. Round outward before and after
    # taking the 64th power to keep all integers small.
    scale = 2**256
    lower = sum(t**i / math.factorial(i) for i in range(40))
    upper = lower + t**40 / math.factorial(40)
    lo = Q(math.floor(lower * scale), scale) ** 64
    hi = Q(math.ceil(upper * scale), scale) ** 64
    return Q(math.floor(lo * scale), scale), Q(math.ceil(hi * scale), scale)


def matrix(f):
    return [[f(i, j) for j in INDEX] for i in INDEX]


def enclose():
    low, high = zip(*(exponential(u) for u in LOGS), strict=True)
    small = [high[i] ** -K[i] for i in INDEX]
    large = [low[i] ** -K[i] for i in INDEX]
    # The base form has weight one. Bound each form's normalized weight.
    pl = [v / (1 + sum(large)) for v in small]
    ph = [v / (1 + sum(small)) for v in large]

    def end(x, p, q):
        def entry(i, j):
            pos = x[i] + K[i] ** 2 * p[i] if i == j else 0
            return pos - K[i] * K[j] * q[i] * q[j]

        return matrix(entry)

    return end(low, pl, ph), end(high, ph, pl)


def change(h, pivot):
    # All basis entries are nonnegative, preserving entrywise bounds.
    a = matrix(lambda i, j: W[i] if j == pivot else int(i == j))
    return matrix(lambda i, j: sum(a[k][i] * h[k][r] * a[r][j] for k in INDEX for r in INDEX))


def det(h):
    (a, b, c), (d, e, f), (g, h1, i) = h
    return a * (e * i - f * h1) - b * (d * i - f * g) + c * (d * h1 - e * g)


def neighbor(z, direction):
    return Q(math.nextafter(float(z), direction))


def robust(h):
    """Sufficient pair inequalities from BindingPivot.interval_posDef."""
    lo = [neighbor(h[i][i], -math.inf) for i in INDEX]
    if min(lo) <= 0:
        return False
    return all(
        4 * neighbor(abs(h[i][j]), math.inf) ** 2 < lo[i] * lo[j]
        for i in INDEX
        for j in INDEX
        if i != j
    )


def positive_count(h):
    """Count positive definite matrices on the three-point symmetric grid."""
    pairs = list(itertools.combinations_with_replacement(INDEX, 2))
    choices = []
    for i, j in pairs:
        x = h[i][j]
        choices.append((neighbor(x, -math.inf), x, neighbor(x, math.inf)))
    count = 0
    t = matrix(lambda i, j: 0)
    for values in itertools.product(*choices):
        for (i, j), v in zip(pairs, values, strict=True):
            t[i][j] = t[j][i] = v
        # Sylvester's criterion, using exact rational principal minors.
        if t[0][0] > 0 and t[0][0] * t[1][1] > t[0][1] ** 2 and det(t) > 0:
            count += 1
    return count


def before(low, high, pivot):
    lo, hi = change(low, pivot), change(high, pivot)
    h = matrix(lambda i, j: nearest(lo[i][j], hi[i][j]))
    negative = []
    for i in INDEX:
        trial = [r.copy() for r in h]
        trial[i][i] = neighbor(h[i][i], -math.inf)
        if det(trial) < 0:
            negative.append(i + 1)
    positive = positive_count(h)
    certified = robust(h)
    if certified and positive != 3**6:
        raise ArithmeticError("interval proof conflicts with a grid point")
    return dict(
        replaced_column=pivot + 1,
        score_mM=float(
            nearest(low[pivot][pivot] * W[pivot] ** 2, high[pivot][pivot] * W[pivot] ** 2)
        ),
        nearest_mM=[[float(v) for v in row] for row in h],
        nearest_ratio=float(det(h) / math.prod(h[i][i] for i in INDEX)),
        negative_after_one_step_down=negative,
        positive_definite_of_729=positive,
        symmetric_interval_certified=certified,
    )


def report(rows):
    low, high = enclose()
    v = (0, Q(1, 9), Q(1, 11))

    def project(h):
        return sum(v[i] * h[i][j] * v[j] for i in INDEX for j in INDEX)

    originals = {}
    for r in rows:
        if tuple(r["release_counts"]) != K:
            continue
        key = r["backend"]
        if key in originals or key not in BACKENDS:
            raise ValueError("unexpected or duplicate matrix")
        if r["binder_mM"] != 1 or tuple(r["log_free_over_1mM"]) != LOGS:
            raise ValueError("different concentration inputs")
        h = [[Q(z) for z in row] for row in r["matrix_mM"]]
        if len(h) != 3 or any(len(row) != 3 for row in h):
            raise ValueError("expected three rows and three columns")
        value = project(h)
        if (
            tuple(map(Q, r["direction"])) != v
            or value != Q(r["quadratic_mM"])
            or r["positive"] is not (value > 0)
        ):
            raise ValueError("inconsistent direction or quadratic form")
        ref = Q(r["reference_mM"])
        if not project(low) <= ref <= project(high):
            raise ValueError("inconsistent reference")
        for j in INDEX:
            if det(change(h, j)) != W[j] ** 2 * det(h):
                raise ArithmeticError("determinant identity failed")
        originals[key] = dict(
            determinant_mM3=float(det(h)),
            symmetric=all(h[i][j] == h[j][i] for i in INDEX for j in INDEX),
        )
    if set(originals) != set(BACKENDS):
        raise ValueError("missing matrix")
    return dict(
        weights=W,
        stored=originals,
        reference_before_rounding=[before(low, high, j) for j in INDEX],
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
