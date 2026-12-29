"""Check response error bounds at the five positive signed binding equilibria.

Read binding_reference.py --rays JSON. Decimal arithmetic proposes brackets
for one scalar base concentration. Rational inequalities certify them and
the nearest entries in the new basis. The matrices here are references.
An exit of zero verifies the diagnostic and leaves solver decisions intact.
"""

import argparse
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as Q
from pathlib import Path

import binding_pivot as pivot

# BindingDemand.controls uses these triples and their primitive integer directions.
COUNTS = ((7, 9, 11), (7, 8, 13), (1, 18, 26), (7, 10, 11), (7, 9, 13))
FLOOR = Q(1, 10**13)
EPS = Q(1, 2**51)
DEMAND = Q(49, 100)


def brackets(k, t, spare):
    """Enclose the free concentrations and the amount b of the base form.

    Each b = x_i^k_i (x_i - t_i) / k_i increases with x_i > 0.
    The inventory b + sum(x_i / k_i) thus also increases with b.
    """

    def decimal(value):
        return D(value.numerator) / value.denominator

    with localcontext() as ctx:
        ctx.prec = 80
        deficits = list(map(decimal, (-v for v in t)))

        def roots(base):
            for n, deficit in zip(k, deficits, strict=True):
                x = ((n * base / deficit).ln() / n).exp()
                for _ in range(3):
                    x -= ((x + deficit) * x**n - n * base) / (
                        x ** (n - 1) * ((n + 1) * x + n * deficit)
                    )
                yield x

        lo = D(0)
        hi = decimal(min((n * spare) ** n for n in k))
        for _ in range(150):
            b = (lo + hi) / 2
            if b + sum(x / n for x, n in zip(roots(b), k, strict=True)) < decimal(spare):
                lo = b
            else:
                hi = b

        def endpoint(side):
            base = b * (1 + side * D("1e-34"))
            inward, outward = Q(base), []
            for x, n, v in zip(roots(base), k, t, strict=True):
                left = Q(x) * (1 - Q(1, 10**40))
                right = Q(x) * (1 + Q(1, 10**40))
                if not (
                    0 < left < right and (left - v) * left**n < n * Q(base) < (right - v) * right**n
                ):
                    raise ArithmeticError("coordinate is not bracketed")
                # Even the inward endpoints must straddle the inventory.
                inward += (right if side < 0 else left) / n
                outward.append(left if side < 0 else right)
            if side * (inward - spare) <= 0:
                raise ArithmeticError("base inventory is not bracketed")
            return Q(base), outward

        return endpoint(-1), endpoint(1)


def entry_bounds(k, t, w, m, lower, upper):
    """Use p_i = (x_i - t_i)/k_i. Only the base differs on the common axis."""
    b0, low = lower
    b1, high = upper
    pl = [(low[i] - t[i]) / k[i] for i in pivot.INDEX]
    ph = [(high[i] - t[i]) / k[i] for i in pivot.INDEX]
    if not (
        0 < b0 < b1 < 1 and all(0 < left < right < 1 for left, right in zip(pl, ph, strict=True))
    ):
        raise ArithmeticError("invalid fraction bounds")

    def entry(i, j):
        if j < i:
            return entry(j, i)
        if i == 2:
            return (
                sum(w[r] ** 2 * low[r] for r in pivot.INDEX) + m**2 * b0 * (1 - b1),
                sum(w[r] ** 2 * high[r] for r in pivot.INDEX) + m**2 * b1 * (1 - b0),
            )
        if j == 2:
            return w[i] * low[i] + m * k[i] * b0 * pl[i], w[i] * high[i] + m * k[i] * b1 * ph[i]
        if i == j:
            return low[i] + k[i] ** 2 * pl[i] * (1 - ph[i]), high[i] + k[i] ** 2 * ph[i] * (
                1 - pl[i]
            )
        return -k[i] * k[j] * ph[i] * ph[j], -k[i] * k[j] * pl[i] * pl[j]

    return pivot.matrix(entry)


def reference(k, t, w, spare):
    m = math.lcm(*k)
    share = -t[2] / k[2]
    budget = [-k[0] * t[0], -k[1] * t[1], m**2 * spare / max(k)]
    if share < DEMAND or min(budget) < FLOOR:
        raise ArithmeticError("demand or diagonal floor too small")
    lower, upper = brackets(k, t, spare)
    ranges = entry_bounds(k, t, w, m, lower, upper)
    nearest = pivot.matrix(lambda i, j: pivot.nearest(*ranges[i][j]))
    worst = Q(0)
    for i in pivot.INDEX:
        for j in pivot.INDEX:
            lo, hi = ranges[i][j]
            left = pivot.neighbor(nearest[i][j], -math.inf)
            right = pivot.neighbor(nearest[i][j], math.inf)
            # Lower bound on max(floor, |true entry|), including at zero.
            allowed = EPS * max(FLOOR, lo, -hi)
            worst = max(worst, max(hi - left, right - lo) / allowed)
    if worst > 1:
        raise ArithmeticError("rounding interval exceeds entry allowance")
    count = pivot.positive_count(nearest)
    if count != 3**6:
        raise ArithmeticError("a symmetric grid point contradicts positivity")
    return dict(
        counts=k,
        weights=w,
        denominator=sum(w),
        required_fraction=str(share),
        lower_scales_mM=list(map(str, budget)),
        free_mM=[list(map(str, pair)) for pair in zip(lower[1], upper[1], strict=True)],
        nearest_mM=[[float(z) for z in row] for row in nearest],
        fraction_of_allowance_upper=str(Q(math.ceil(worst * 10**9), 10**9)),
        positive_definite_of_729=count,
    )


def report(rows):
    results = []
    for k in COUNTS:
        m = math.lcm(*k)
        w = tuple(m // n for n in k)
        t = (-Q(k[0], 4), -Q(k[1], 4), Q(math.nextafter(-k[2] / 2, math.inf)))
        spare = 1 + sum(v / n for v, n in zip(t, k, strict=True))
        backends = set()
        for row in rows:
            if tuple(row["counts"]) != k or tuple(row["totals_mM"]) != t:
                continue
            name = row["backend"]
            if (
                name in backends
                or tuple(row["weights"]) != w
                or row["denominator"] != sum(w)
                or Q(row["room_mM"]) != spare
                or Q(row["exact_margin_mM"]) != m * spare / sum(w)
                or row["expected"] is not True
            ):
                raise ValueError("duplicate or inconsistent release input")
            backends.add(name)
        if backends != {"numpy", "jax_jit_cpu"}:
            raise ValueError("missing positive release input")
        results.append(reference(k, t, w, spare))
    return dict(
        epsilon=str(EPS),
        floor_mM=str(FLOOR),
        relative_error_upper=str(12 * EPS / DEMAND),
        reference_equilibria=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rays", type=Path, help="JSON from binding_reference.py --rays")
    args = parser.parse_args()
    try:
        result = report(json.loads(args.rays.read_text())["rows"])
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))
