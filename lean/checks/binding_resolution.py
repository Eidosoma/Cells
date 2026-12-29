"""Resolve one-mM exclusive binding in saved binding_response.py --curvature output.

The five log pairs have integer components. Use rational enclosures of e
from Real.exp_one_near_20, independent of the exponential used by the
engine and the Decimal reference. The report compares exact sums of the
stored matrices with exact sums of individually nearest entries. Success
means that the diagnostic ran, regardless of the original sign verdict.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from pathlib import Path

LOGS = ((-2, -3), (-34, -35), (-36, -37), (-40, -41), (-40, -40))
BACKENDS = ("numpy", "jax_jit_cpu", "residual_jacobian")
E = Q(363916618873, 133877442384)
ERROR = Q(1, 10**20)
TICK = Q(1, 2**55)


def nearest(lo, hi):
    """Certify by the two exact midpoints, including at a power of two."""
    f = float(lo)
    a = Q(math.nextafter(f, -math.inf))
    b = Q(math.nextafter(f, math.inf))
    if not (a + Q(f) < 2 * lo <= 2 * hi < b + Q(f)):
        raise ArithmeticError("interval does not identify one nearest number")
    return Q(f)


def reference(u, v):
    # For negative powers, the upper bound on e gives the lower concentration.
    x, y = (E + ERROR) ** u, (E + ERROR) ** v
    x_hi, y_hi = (E - ERROR) ** u, (E - ERROR) ** v
    # Cross-entry magnitude c = xy/(x+y+xy)^2. Diagonals are x+(1+y)c, y+(1+x)c.
    c = x * y / (x_hi + y_hi + x_hi * y_hi) ** 2
    c_hi = x_hi * y_hi / (x + y + x * y) ** 2
    diagonal_x = nearest(x + (1 + y) * c, x_hi + (1 + y_hi) * c_hi)
    diagonal_y = nearest(y + (1 + x) * c, y_hi + (1 + x_hi) * c_hi)
    cross = nearest(c, c_hi)
    ideal = (diagonal_x, -cross, -cross, diagonal_y)
    return (x + y) * (1 + c), (x_hi + y_hi) * (1 + c_hi), ideal


def report(rows):
    selected = {}
    for row in rows:
        if row["release_counts"] != [1, 1] or row["binder_mM"] != 1:
            continue
        logs = tuple(row["log_free_over_1mM"])
        key = logs, row["backend"]
        if key in selected or logs not in LOGS or row["backend"] not in BACKENDS:
            raise ValueError("duplicate or unknown two-release case")
        if row["direction"] != ["1", "1"]:
            raise ValueError("expected the common direction")
        selected[key] = row
    results = []
    for logs in LOGS:
        lo, hi, ideal = reference(*logs)
        observed = {}
        for backend in BACKENDS:
            row = selected[logs, backend]
            matrix = row["matrix_mM"]
            if len(matrix) != 2 or any(len(r) != 2 for r in matrix):
                raise ValueError("expected a two-by-two matrix")
            entries = tuple(Q(z) for r in matrix for z in r)
            value = sum(entries)
            if not lo <= Q(row["reference_mM"]) <= hi or Q(row["quadratic_mM"]) != value:
                raise ValueError("inconsistent reference or stored sum")
            if row["positive"] is not (value > 0):
                raise ValueError("inconsistent sign")
            in_band = all(abs(z) > Q(1, 8) for z in entries)
            limited = in_band and hi < TICK / 2
            if in_band and (value / TICK).denominator != 1:
                raise ArithmeticError("stored sum off grid")
            if limited and 0 < value <= 2 * hi:
                raise ArithmeticError("positive sum within the excluded interval")
            observed[backend] = dict(
                exact_sum_mM=str(value),
                nearest_entries=entries == ideal,
                resolution_limited=limited,
            )
        results.append(
            dict(
                log_free_over_1mM=logs,
                reference_mM=float((lo + hi) / 2),
                nearest_entries_mM=list(map(str, ideal)),
                nearest_sum_mM=str(sum(ideal)),
                stored=observed,
            )
        )
    return dict(tick_mM=str(TICK), cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curvature", type=Path)
    args = parser.parse_args()
    try:
        result = report(json.loads(args.curvature.read_text())["rows"])
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))
