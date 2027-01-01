"""D606 CPU lower bounds against points on actual straight segments.

A single witnessed distance is an upper bound on the minimum. Square
using the exact binary inputs to decide the sign, even at tangency.
The static and moving controls use one straight cell per wire.
"""

import json
import math
from fractions import Fraction as F

import numpy as np

from cells.execution.cuda_fused.swept_clearance import (
    SweptPolylineClearanceCpu,
    eval_piecewise_legendre_cpu,
    support_8corners_cpu,
)


def crossing(d):
    return np.array([[[61.0, 0.0, 0.0], [65.0, 0.0, 0.0]], [[64.0, -3.0, d], [64.0, 1.0, d]]])


def cases():
    # Orthogonal rods. Closest points have x = 64 and y = 0.
    z = 0.001
    for name, start, end, diam, time in (
        ("apart", 1.0, None, 1 / 8, 0),
        ("moving_apart", 1.0, 3 / 4, 1 / 8, 1),
        ("moving_hit", 1 / 8, -1 / 8, 1 / 8, F(1, 2)),
        ("overlap", 1 / 8, None, 1 / 4, 0),
        ("slack", z, None, math.nextafter(z, math.inf), 0),
        ("slack_dyadic", 2**-12 + 2**-54, None, 2**-12 + 3 * 2**-55, 0),
    ):
        yield (
            name,
            crossing(start),
            None if end is None else crossing(end),
            4.0,
            diam,
            (F(3, 4), F(3, 4), time),
        )

    # Closest squared distance is 2 at both midpoints. Changing the
    # lengths changes the corner projections, leaving that distance fixed.
    for k in (4, 8):
        h = k * math.sqrt(2.0)
        base = np.array(
            [[[0.0, 0.0, -h], [0.0, 0.0, h]], [[1.0 - k, 1.0 + k, 0.0], [1.0 + k, 1.0 - k, 0.0]]]
        )
        base[:, :, 0] += 64.0
        yield (
            f"midpoint_{k}",
            base,
            None,
            2 * h,
            math.nextafter(math.sqrt(2.0), math.inf),
            (F(1, 2), F(1, 2), 0),
        )

    # Both lengths are 84. A point of the two segments is exactly common.
    a = np.array([2.0, 6.0, -3.0])
    b = np.array([-2.0, -3.0, -6.0])
    base = np.array([[9 * a, -3 * a], [8 * b, -4 * b]]) + [256.0, 0.0, 0.0]
    yield "intersection", base, None, 84.0, 2**-54, (F(3, 4), F(2, 3), 0)


def witness(start, end, params):
    s, u, t = params

    def on_line(X, i, j, v):
        return (1 - v) * F(X[i, 0, j]) + v * F(X[i, 1, j])

    def diff(X, j):
        return on_line(X, 0, j, s) - on_line(X, 1, j, u)

    if not all(0 <= r <= 1 for r in params):
        raise ArithmeticError("witness is outside the swept segments")
    w = tuple((1 - t) * diff(start, j) + t * diff(end, j) for j in range(3))
    square = sum(r * r for r in w)
    # This attainable upper bound is also a lower bound. Certify all
    # eight corners without normalizing w or rounding a square root.
    for X in (start, end):
        for a in X[0]:
            for b in X[1]:
                if sum((F(a[j]) - F(b[j])) * w[j] for j in range(3)) < square:
                    raise ArithmeticError("uncertified witness")
    return square


def admissible(lower, cost, square):
    # A negative clearance can still overstate the true clearance.
    value = F(lower) + F(cost)
    return value <= 0 or value**2 <= square


def evaluate(cpu, name, start, end, ds, diameter, params):
    idx = np.zeros(2, np.int32)
    weights = np.array([[0.0], [ds]])
    table = cpu.upload_interpolation_table(idx, weights)

    def segment(X):
        tangent = (X[:, 1] - X[:, 0])[:, None, None, :] / ds
        if not np.array_equal(eval_piecewise_legendre_cpu(X, tangent, idx, weights), X):
            raise ArithmeticError("changed endpoints")
        return X, tangent

    begin = segment(start)
    finish = (None, None) if end is None else segment(end)
    stop = start if end is None else end
    square = witness(start, stop, params)
    corners = np.array([a - b for X in (start, stop) for a in X[0] for b in X[1]])
    support = support_8corners_cpu(corners)
    results = []
    for planes in (False, True):
        result = cpu.evaluate_swept(
            table,
            *begin,
            *finish,
            active_ids=np.arange(2, dtype=np.int32),
            anchors=start[:, 0],
            speed_cover=np.linalg.norm(stop - start, axis=2),
            accel_bound=np.zeros((2, 2)),
            bend_bound=np.zeros(2),
            curvature_bound=np.zeros(2),
            constants=dict(
                ds=ds,
                pad=0.0,
                diameter=diameter,
                layer=1.0,
                capsule_half_len=1.0,
                capsule_radius=0.1,
                anchor_clearance=0.0,
            ),
            enable_planes=planes,
            plane_trigger=1.0,
            plane_pad=0.0,
        )
        if (
            result.evaluated_boxes != 1
            or result.plane_retried != int(planes)
            or min(result.capsule_margin, result.anchor_margin) <= 0
        ):
            raise ArithmeticError("wire check was not isolated")
        results.append(result)
    base, retry = results
    if base.wire_lower != retry.wire_lower:
        raise ArithmeticError("inconsistent centroid result")
    lower = retry.plane_wire_lower
    upper = F(base.wire_upper) + F(diameter)
    checks = dict(
        support=admissible(support, 0.0, square),
        centroid=admissible(base.wire_lower, diameter, square),
        retry=admissible(lower, diameter, square),
        upper=(upper >= 0 and upper**2 >= square),
    )
    # The two well-separated controls should still certify clearance.
    if square > F(diameter) ** 2:
        checks["separates"] = lower > 0
    return dict(
        name=name,
        witness_squared=str(square),
        diameter=diameter,
        overlap=bool(square < F(diameter) ** 2),
        support=support,
        centroid=base.wire_lower,
        upper=base.wire_upper,
        retry=lower,
        checks=checks,
        ok=all(checks.values()),
    )


if __name__ == "__main__":
    with SweptPolylineClearanceCpu() as cpu:
        rows = [evaluate(cpu, *case) for case in cases()]
    print(json.dumps(rows, sort_keys=True, allow_nan=False))
    raise SystemExit(int(not all(row["ok"] for row in rows)))
