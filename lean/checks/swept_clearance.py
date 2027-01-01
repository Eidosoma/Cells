"""CPU clearance bounds against points on actual straight segments.

A single witnessed distance is an upper bound on the minimum. Square
using the exact binary inputs to decide the sign, even at tangency.
The static and moving controls use one straight cell per wire.
"""

import argparse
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


def bounds():
    """Endpoint minima, a doubled pad, exact touch, motion and a positive control."""
    # The near ends have squared separation 3. Binary64 sqrt(3) rounds down.
    corner = np.array([[[60.0, 0, 0], [64.0, 0, 0]], [[65.0, 5, 1], [65.0, 1, 1]]])
    # Differences in both transverse coordinates lose 2^-53 at subtraction.
    e, z = 2**-53, 43 / 32
    opposed = np.array([[[60.0, -e, -e], [64.0, -e, -e]], [[68.0, 1, z], [64.0, 1, z]]])
    d = math.nextafter(math.sqrt(1 + z * z), math.inf)
    for power in (-8, 0, 8):
        scale = 2.0**power

        def rescale(x, factor=scale):
            points = x * factor
            points[:, :, 0] += 64 * max(0, 1 - factor)
            return points

        for name, begin, end, diameter, pad, at, positive in (
            ("norm", corner, None, math.sqrt(3), 0.0, 1, False),
            ("sub_norm", opposed, None, d, 0.0, 1, False),
            ("touch", crossing(0.25), None, 0.25, 0.0, F(3, 4), False),
            ("pad", crossing(0.25), None, math.nextafter(0.25, 0.0), 2**-55, F(3, 4), False),
            ("moving", crossing(0.5), crossing(0.25), 0.25, 0.0, F(3, 4), False),
            ("apart", crossing(0.5), crossing(0.375), 0.25, 2**-10, F(3, 4), True),
        ):
            for order in (1, -1):
                yield (
                    f"{name}_{power}_{order}",
                    rescale(begin[::order]),
                    None if end is None else rescale(end[::order]),
                    4 * scale,
                    diameter * scale,
                    (at, at, int(end is not None)),
                    pad * scale,
                    scale,
                    positive,
                )


def rounded_square(corners, params):
    # The standalone support routine receives rounded differences. Use a
    # point of that actual input hull, independently of the wire certificate.
    s, u, t = params
    weights = [a * b * c for a in (1 - t, t) for b in (1 - s, s) for c in (1 - u, u)]
    return sum(sum(w * F(x) for w, x in zip(weights, axis, strict=True)) ** 2 for axis in corners.T)


def filters():
    """All these boxes contain a pair inside the declared active layer."""
    for order in (1, -1):
        # Translate both cells by a single coordinate tick. At offset one
        # the two midpoints are exactly halfway between floats, outward.
        for power in (0, 40):
            origin = 65.0 * 2**power
            tick = math.ulp(origin)
            ds = 1 + tick
            diam = math.nextafter(0.125, math.inf) if power == 0 else 0.125 + tick / 8
            for offset in (0, 1):
                a = origin + offset * tick
                x = np.array(
                    [
                        [[a - ds, 0.0, 0.0], [a, 0.0, 0.0]],
                        [[a + 0.125 + ds, 0.0, 0.0], [a + 0.125, 0.0, 0.0]],
                    ]
                )
                if any(abs(F(p[0, 0]) - F(p[1, 0])) != F(ds) for p in x):
                    raise ArithmeticError("wrong cell length")
                yield (
                    f"center_{power}_{offset}_{order}",
                    x[::order],
                    None,
                    ds,
                    diam,
                    (1, 1, 0),
                    0.0,
                    tick / 4,
                    False,
                )
        for power in (-4, -55):
            for sign in (1, -1):
                initial = crossing(1.0)
                end = initial.copy()
                end[0, :, 2] = sign * 2.0**power
                yield (
                    f"motion_{power}_{sign}_{order}",
                    initial[::order],
                    end[::order],
                    4.0,
                    0.25,
                    (F(3, 4), F(3, 4), int(sign > 0)),
                    0.0,
                    1.0,
                    True,
                )
        # Reordering the four terms can help a single motion but does
        # not guarantee an upper bound. In the middle case both the
        # relative separations and the two travels round to equal pairs.
        tiny = 2.0**-55
        for name, start_z, stop_z, at in (
            ("travel", (0.0, tiny), (1.0, 1.0), 1),
            ("both", (tiny, 1.0), (1.0, 2.0), 0),
            ("resolved", (1 / 64, 1.0), (1.0, 2.0), 0),
        ):
            initial, end = crossing(start_z[1]), crossing(stop_z[1])
            initial[0, :, 2], end[0, :, 2] = start_z[0], stop_z[0]
            yield (
                f"common_{name}_{order}",
                initial[::order],
                end[::order],
                4.0,
                0.125,
                (F(3, 4), F(3, 4), at),
                0.0,
                1.0,
                name != "travel",
            )


def relative_squared(start, stop):
    """Bound the displacements using exact differences of endpoint motions."""
    return max(
        sum(
            ((F(stop[0, i, k]) - F(start[0, i, k])) - (F(stop[1, j, k]) - F(start[1, j, k]))) ** 2
            for k in range(3)
        )
        for i in (0, 1)
        for j in (0, 1)
    )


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


def evaluate(
    cpu,
    name,
    start,
    end,
    ds,
    diameter,
    params,
    pad=0.0,
    layer=1.0,
    positive=None,
    *,
    inspect_filter=False,
):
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
    speed_cover = np.linalg.norm(stop - start, axis=2)
    if inspect_filter:
        for wire in (0, 1):
            for point in (0, 1):
                motion = sum(
                    (F(stop[wire, point, i]) - F(start[wire, point, i])) ** 2 for i in range(3)
                )
                if F(speed_cover[wire, point]) ** 2 < motion:
                    raise ArithmeticError("understated endpoint motion")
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
            speed_cover=speed_cover,
            accel_bound=np.zeros((2, 2)),
            bend_bound=np.zeros(2),
            curvature_bound=np.zeros(2),
            constants=dict(
                ds=ds,
                pad=pad,
                diameter=diameter,
                layer=layer,
                capsule_half_len=1.0,
                capsule_radius=0.1,
                anchor_clearance=0.0,
            ),
            enable_planes=planes,
            plane_trigger=layer,
            plane_pad=0.0,
        )
        if min(result.capsule_margin, result.anchor_margin) <= 0:
            raise ArithmeticError("wire check was not isolated")
        results.append(result)
    base, retry = results
    if base.wire_lower != retry.wire_lower or base.wire_upper != retry.wire_upper:
        raise ArithmeticError("inconsistent primary bounds")
    lower = retry.plane_wire_lower
    cost = F(diameter) + 2 * F(pad)
    evaluated = all(x.evaluated_boxes == 1 and x.plane_retried == i for i, x in enumerate(results))
    if not inspect_filter and not evaluated:
        raise ArithmeticError("expected one box and one plane retry")
    upper = F(base.wire_upper) + F(diameter) if math.isfinite(base.wire_upper) else None
    checks = dict(
        support=admissible(support, 0.0, rounded_square(corners, params)),
        centroid=admissible(base.wire_lower, cost, square),
        retry=admissible(lower, cost, square),
        upper=(upper is not None and upper >= 0 and upper**2 >= square),
    )
    details = {}
    if inspect_filter:
        if square >= (cost + F(layer)) ** 2:
            raise ArithmeticError("witness outside the layer")
        speed = relative_squared(start, stop)
        checks["evaluated"] = evaluated
        checks["speed"] = all(
            x.max_relative_speed >= 0 and F(x.max_relative_speed) ** 2 >= speed for x in results
        )
        details = dict(
            leaf_pairs=base.leaf_pairs,
            evaluated_boxes=base.evaluated_boxes,
            max_relative_speed=base.max_relative_speed,
            speed_squared=str(speed),
        )
    # A conservative lower bound can be inconclusive at a tiny positive gap.
    if positive is True or (positive is None and square > cost**2):
        checks["separates"] = lower > 0
    return dict(
        name=name,
        witness_squared=str(square),
        diameter=diameter,
        overlap=bool(square < F(diameter) ** 2),
        **({"pad": pad, "below_padded_cost": square < cost**2} if positive is not None else {}),
        support=support,
        centroid=base.wire_lower,
        upper=base.wire_upper if upper is not None else None,
        **details,
        retry=lower,
        checks=checks,
        ok=all(checks.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    series = parser.add_mutually_exclusive_group()
    series.add_argument(
        "--bounds", action="store_true", help="run the separate endpoint and pad series"
    )
    series.add_argument(
        "--filters", action="store_true", help="check pair retention and active-layer speed"
    )
    args = parser.parse_args()
    samples = filters() if args.filters else bounds() if args.bounds else cases()
    with SweptPolylineClearanceCpu() as cpu:
        rows = [evaluate(cpu, *case, inspect_filter=args.filters) for case in samples]
    print(json.dumps(rows, sort_keys=True, allow_nan=False))
    raise SystemExit(int(not all(row["ok"] for row in rows)))
