"""The Armijo ladder and its small-step override in rapid binding.

Use a synthetic single ligand and a 64-site binder with every intermediate
form present. The three inputs differ only in binder amount. Read the same
inputs through the direct kernel and the tissue parser. Independently bound
the root and the old undamped Newton map with outward rational arithmetic.
The two boxes remain a reference even when the solver uses a different step.
"""

import json
import math
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as Q
from functools import cache

import binding_feasibility as bf
import binding_reference as ref
import numpy as np
from binding_pivot import exponential

from cells.laws.reactions import rapid_binding as kernel
from tests.unit.test_rapid_binding_world import buffered_world, general

TOTALS = (Q(1, 1024), Q(3, 1024), Q(5, 1024))
HIGH = (Q(-1, 1000), Q(5, 1000))
LOW = (Q(-185, 1000), Q(-183, 1000))
BETA = (0.0,) + (-8.0,) * 63 + (6.5,)
# Round out at each multiplication. This controls denominator growth.
SCALE = 2**192


@cache
def exp_bounds(u):
    if u == 0:
        return Q(1), Q(1)
    if u < 0:
        return exponential(u)
    left, right = exponential(-u)
    return 1 / right, 1 / left


def moments(left, right, shift):
    """Enclose the three unnormalized moments about a count of 0 or 64."""
    xl = exp_bounds(left)[0]
    xr = exp_bounds(right)[1]
    lo, hi = [Q(0)] * 3, [Q(0)] * 3
    a = b = Q(1)
    for i, beta in enumerate(BETA):
        al, ar = exp_bounds(Q(beta))
        low, high = al * a, ar * b
        for power in range(3):
            weight = (i - shift) ** power
            lo[power] += min(weight * low, weight * high)
            hi[power] += max(weight * low, weight * high)
        a = Q(math.floor(a * xl * SCALE), SCALE)
        b = Q(math.ceil(b * xr * SCALE), SCALE)
    return (xl, xr), lo, hi


def ratio(x, y, d, e):
    assert x <= y and 0 < d <= e
    return min(x / d, x / e), max(y / d, y / e)


def bounds(left, right, binder, shift):
    """Bound residual and curvature in mM over one log-concentration interval."""
    (x, y), low, high = moments(left, right, shift)
    a, b = ratio(low[1], high[1], low[0], high[0])
    c, d = ratio(low[2], high[2], low[0], high[0])
    assert a * b >= 0  # Every shifted count has the same weak sign.
    g = (x - 1 + binder * (shift + a), y - 1 + binder * (shift + b))
    h = (x + binder * (c - max(a * a, b * b)), y + binder * (d - min(a * a, b * b)))
    assert 0 < h[0] <= h[1]
    return g, h


def image(source, dest, shift, pieces=32):
    """For every point of one box, check the shortcut and the opposite landing box."""
    start, end = source
    step = (end - start) / pieces
    images, sizes, margins = [], [], []
    for i in range(pieces):
        lo = start + i * step
        hi = lo + step
        g, h = bounds(lo, hi, TOTALS[1], shift)
        a, b = ratio(*g, *h)
        images.extend((lo - b, hi - a))
        sizes.extend((abs(a), abs(b)))
        margins.append(g[0] if shift else -g[1])
    assert dest[0] < min(images) <= max(images) < dest[1]
    assert max(sizes) < Q(1, 4) and min(margins) > Q(16, 100)
    return dict(
        source=list(map(float, source)),
        destination=list(map(float, dest)),
        parts=pieces,
        image=[float(min(images)), float(max(images))],
        abs_residual_lower_mM=float(min(margins)),
        abs_step_upper=float(max(sizes)),
    )


def evaluate(u, binder):
    """Direct power sum in the 1 mM standard frame, independent of the solver."""
    x = u.exp()
    weights = [(D(beta) + i * u).exp() for i, beta in enumerate(BETA)]
    z = sum(weights)
    mean = sum(i * w for i, w in enumerate(weights)) / z
    variance = sum((i - mean) ** 2 * w for i, w in enumerate(weights)) / z
    b = D(binder.numerator) / binder.denominator
    return x - 1 + b * mean, x + b * variance, x - u + b * z.ln()


def root(binder):
    """Decimal proposes a log root. Rational signs certify its enclosure."""
    with localcontext() as ctx:
        ctx.prec = 75
        u = D("-0.1")
        for _ in range(14):
            g, h, _ = evaluate(u, binder)
            u -= g / h
        a, b = Q(u) - Q(1, 10**28), Q(u) + Q(1, 10**28)
    assert bounds(a, a, binder, 0)[0][1] < 0 < bounds(b, b, binder, 0)[0][0]
    lo, hi = exp_bounds(a)[0], exp_bounds(b)[1]
    assert 0 < lo < hi < 1 and float(lo) == float(hi)
    return float(lo)


def certificate_probe():
    """The real Newton step at the first negative trial has a usable half step."""
    with localcontext() as ctx:
        ctx.prec = 75
        b = TOTALS[1]
        g, h, _ = evaluate(D(0), b)
        u = -g / h
        g, h, value = evaluate(u, b)
        d = -g / h
        assert 0 < d < D("0.25") and 64 * d > 1
        trials = []
        for alpha in (1, 1 / 2, 1 / 512, -1 / 512):
            change = evaluate(u + D(alpha) * d, b)[2] - value
            target = D("0.0001") * D(alpha) * g * d
            trials.append(dict(alpha=alpha, delta_phi_mM=float(change), armijo=change <= target))
        assert [t["armijo"] for t in trials] == [False, True, True, False]
        return dict(
            start_log_mM=float(u), direction=float(d), form_span=float(64 * d), trials=trials
        )


def tissue(binder, expected):
    raw = general(buffered_world(quiet=True))
    model = raw["model"]
    model["standard_concentration_mM"] = 1.0
    b = next(r for r in model["species"] if r["id"] == "B")
    b["forms"] = [dict(id=f"HB{i}", counts={"H": i}, standard_mu_RT=-BETA[i]) for i in range(1, 65)]
    cell = model["cells"][0]
    n, v = cell["initial_amount_fmol"], cell["volume_pL"]
    cell["fixed_charge_equivalent_fmol"] -= (v - n["H"]) - (binder * v - n["B"])
    n.update(H=v, B=binder * v)
    assert n["B"] / v == binder
    return ref.tissue(raw, expected)


def report():
    forms = (("B", (), 0.0),) + tuple((f"HB{i}", (("H", i),), BETA[i]) for i in range(1, 65))
    net = kernel.network(("H",), (("B", forms, 1.0, (("H", 1e7),)),))
    assert net["path"] == "newton" and net["step_matrix"].shape[1] == 64
    assert np.array_equal(net["log_beta"][0], BETA)
    assert np.array_equal(net["counts"][0, :, 0], np.arange(65))
    rows = []
    for b in TOTALS:
        expected = root(b)
        rows.append(
            dict(binder_mM=float(b), root_mM=expected, tissue=tissue(float(b), expected), direct={})
        )

    args = (
        np.ones((1, len(rows))),
        np.array([[row["binder_mM"] for row in rows]]),
        net["log_beta"],
        net["counts"],
        net["present"],
        *bf.fixture.masks(net, len(rows)),
    )
    assert kernel.NEWTON_STEPS == 48
    for name, solve in bf.SOLVERS.items():
        traces = [[] for _ in rows]
        for step in (0, 1, 2, 47, 48):
            u, valid = solve(*args, steps=step, vertices=net["margin_vertices"])
            for i, row in enumerate(rows):
                value = float(u[0, i])
                ok = bool(valid[i])
                with localcontext() as ctx:
                    ctx.prec = 75
                    g, _, phi = evaluate(D(value), TOTALS[i])
                traces[i].append(
                    dict(step=step, log_mM=value, residual_mM=float(g), phi_mM=float(phi), valid=ok)
                )
                if step == kernel.NEWTON_STEPS:
                    result = ref.measure(ok, math.exp(value), row["root_mM"])
                    row["direct"][name] = dict(**result, trials=traces[i])
    for row in rows:
        row["passed"] = row["tissue"]["passed"] and all(v["passed"] for v in row["direct"].values())
    return dict(
        ligand_total_mM=1.0,
        log_weights_at_1mM=BETA,
        full_step_limit=kernel.FULL_STEP,
        undamped_map=[image(HIGH, LOW, 64), image(LOW, HIGH, 0)],
        second_step=certificate_probe(),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    result = report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
