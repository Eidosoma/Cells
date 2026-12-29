"""Test the value of the signed margin in mM for mutually exclusive releases.

Each binder has a base form and one alternative per ligand. Solve the
inventory equation without vertices, cross-check by exact intersections,
then call the production margin with its own normalized directions.
"""

import json
import math
from fractions import Fraction as Q

import jax
import numpy as np
from binding_feasibility import MARGINS
from binding_reference import RAY_COUNTS
from binding_vertices import exact_margin, reference_vertices

from cells.laws.reactions import rapid_binding as kernel
from tests.unit import test_rapid_binding_kernel as fixture


def level(counts, totals, binder):
    """Fill to the next target until the available inventory runs out."""
    ordered = sorted(zip(totals, counts, strict=True))
    weight, budget = Q(0), binder
    for j, (target, k) in enumerate(ordered):
        weight += Q(1, k)
        budget += Q(target, k)
        h = budget / weight
        if j + 1 == len(ordered) or h <= ordered[j + 1][0]:
            break
    assert sum(max(h - t, Q(0)) / k for t, k in ordered) == binder
    w = [Q(1, k) if t < h else Q(0) for t, k in zip(totals, counts, strict=True)]
    total = sum(w)
    return h, tuple(v / total for v in w)


def late_scaling(vertices, cost):
    # Deliberately minimize the unnormalized integer projections first.
    # Include every tie so the control is independent of iteration order.
    raw = []
    for d in vertices:
        scale = math.lcm(*(v.denominator for v in d))
        raw.append((cost(tuple(v * scale for v in d)), scale))
    low = min(raw)[0]
    return sorted({m / s for m, s in raw if m == low})


def rows(counts):
    ligands = ("X", "Y", "Z")
    forms = (("base", (), 0.0),) + tuple(
        (f"rel{s}", ((s, -k),), 0.0) for s, k in zip(ligands, counts, strict=True)
    )
    net = kernel.network(ligands, (("choice", forms, 1.0, tuple((s, 1.0) for s in ligands)),))
    a, b, c = counts
    shapes = [[(0, 0, 0), (-a, 0, 0), (0, -b, 0), (0, 0, -c)]]
    assert np.array_equal(net["counts"], shapes) and net["present"].all()
    vertices = reference_vertices(shapes, 3)
    cases = (
        ("all", (1, 1, 1), 1),
        ("two", (0, 0, 64), 1),
        ("one", (64, 0, 64), 1),
        ("tie", (0, a, a), 1),
        ("negative", (-2 * a, 0, 64), 1),
        ("boundary", (-a, 0, 64), 1),
        ("unequal", (1, 2, 0), 0.5),
        ("mixed", (1, -b, -c / 2), 2),
    )
    tl = np.array([t for _, t, _ in cases], dtype=float).T.copy()
    tb = np.array([[v for _, _, v in cases]], dtype=float)
    held, _, _ = fixture.masks(net, len(cases))
    assert held.all()
    bounds = fixture.margin_bound(tl, tb, net)
    args = tl, tb, net["counts"], net["present"], net["margin_vertices"], held
    actual = {name: np.asarray(run(*args)) for name, run in MARGINS.items()}
    for col, (label, _, _) in enumerate(cases):
        t, binder = tuple(map(Q, tl[:, col])), Q(tb[0, col])
        h, direction = level(counts, t, binder)

        def cost(d, t=t, binder=binder):
            return exact_margin(d, shapes, t, [binder])

        assert direction in vertices and cost(direction) == h == min(map(cost, vertices))
        late = late_scaling(vertices, cost)
        bound = Q(bounds[col])
        if label == "all":
            assert all(abs(v - h) > bound and v > 0 for v in late)
            if counts == (7, 9, 11):
                assert h == Q(932, 239) and late == [8]
        for name, margins in actual.items():
            value = float(margins[col])
            close = math.isfinite(value) and abs(Q(value) - h) <= bound
            sign = (value > 0) == (h > 0)
            yield dict(
                counts=counts,
                case=label,
                backend=name,
                totals_mM=tl[:, col].tolist(),
                binder_mM=float(binder),
                exact_mM=str(h),
                direction=list(map(str, direction)),
                late_scaling_control_mM=list(map(str, late)),
                observed_mM=value if math.isfinite(value) else str(value),
                bound_mM=float(bound),
                nearest=value == float(h),
                positive_matches=sign,
                passed=close and (sign or abs(h) <= bound),
            )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]):
        checks = [row for counts in RAY_COUNTS for row in rows(counts)]
    passed = all(r["passed"] for r in checks)
    print(json.dumps(dict(rows=checks, passed=passed), indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
