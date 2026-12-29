"""Sufficient conditions for trial curvature and a downhill binding step.

Observe solver prefixes for the five positive-margin columns from
binding_reference.py --rays. Preserve invalid and nonfinite trials.
At each eligible point form a separate matrix from pairwise differences
of form counts. Test its storage, a proposed Newton solve and the last
Armijo step. These reference operations neither advance the engine nor
imply that its own update succeeded.
"""

import json
import math
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as Q
from itertools import combinations

import binding_demand as demand
import binding_feasibility as bf
import binding_pivot as pivot
import numpy as np
from binding_ladder import exp_bounds

from cells.laws.reactions import rapid_binding as kernel

PREFIXES = (0, 1, 8, 16, 24, 32, 40, 48)
INDEX = range(3)
ERROR = 12 * demand.EPS / demand.DEMAND
DEFECT = Q(1, 8)


def problem(k):
    names = ("X", "Y", "Z")
    forms = (("base", (), 0.0),) + tuple(
        (f"rel{s}", ((s, -n),), 0.0) for s, n in zip(names, k, strict=True)
    )
    net = kernel.network(names, (("choice", forms, 1.0, tuple((s, 1.0) for s in names)),))
    a, b, c = k
    edge = -c / 2
    t = np.array(
        [[-a / 4, -b / 4, math.nextafter(edge, z)] for z in (-math.inf, edge, math.inf)]
    ).T.copy()
    assert np.array_equal(net["counts"][0, 1:], -np.diag(k))
    assert net["present"].all() and not net["log_beta"].any()
    return net, (
        t,
        np.ones((1, 3)),
        net["log_beta"],
        net["counts"],
        net["present"],
        *bf.fixture.masks(net, 3),
    )


def exp_interval(u):
    """Enclose exp at an exact binary log, even below binary64 range."""
    pieces = 1
    while abs(u) >= 32 * pieces:
        pieces *= 2
    lo, hi = exp_bounds(u / pieces)
    # Keep at least 160 relative bits by rounding out after each square.
    while pieces > 1:
        lo, hi = lo**2, hi**2
        unit = Q(2) ** (lo.numerator.bit_length() - lo.denominator.bit_length() - 164)
        lo, hi = math.floor(lo / unit) * unit, math.ceil(hi / unit) * unit
        pieces //= 2
    assert 0 < lo <= hi
    return lo, hi


def scaled(v, pair):
    a, b = pair
    return (v * a, v * b) if v >= 0 else (v * b, v * a)


def add(intervals):
    a = b = Q(0)
    for left, right in intervals:
        a += left
        b += right
    return a, b


def projected(k, w, x, p):
    """Transform counts first. Covariance is the sum over unordered pairs."""
    basis = pivot.matrix(lambda i, j: w[i] if j == 2 else int(i == j))
    forms = [[-k[i] * v for v in basis[i]] for i in INDEX] + [[0, 0, 0]]
    pairs = {(i, j): (p[i][0] * p[j][0], p[i][1] * p[j][1]) for i, j in combinations(range(4), 2)}

    def entry(i, j):
        terms = [scaled(basis[r][i] * basis[r][j], x[r]) for r in INDEX]
        for (s, r), bounds in pairs.items():
            a, b = forms[s], forms[r]
            terms.append(scaled((a[i] - b[i]) * (a[j] - b[j]), bounds))
        return add(terms)

    return pivot.matrix(entry)


def store(entries):
    """The nearest number and both neighbors must meet the entry condition."""
    a = pivot.matrix(lambda i, j: pivot.nearest(*entries[i][j]))
    worst = Q(0)
    for i in INDEX:
        for j in INDEX:
            x, y = entries[i][j]
            left, right = (pivot.neighbor(a[i][j], sign) for sign in (-math.inf, math.inf))
            allowed = demand.EPS * max(demand.FLOOR, x, -y)
            worst = max(worst, max(y - left, right - x) / allowed)
    assert worst <= 1
    return a, worst


def direction(a, rhs):
    """Cramer's rule for the *stored* 3 by 3 system. Round its solution once."""
    det = pivot.det(a)
    assert det > 0

    def component(j):
        column = pivot.matrix(lambda i, col: -rhs[i] if col == j else a[i][col])
        return Q(float(pivot.det(column) / det))

    return [component(j) for j in INDEX]


def armijo(u, k, t, d, cap):
    """Cross-check the mathematical step with a separate decimal objective evaluation."""

    def decimal(x):
        return D(x.numerator) / x.denominator

    with localcontext() as ctx:
        ctx.prec = 100
        u, t, d = [list(map(decimal, seq)) for seq in (u, t, d)]

        def at(h):
            v = [u[i] + h * d[i] for i in INDEX]
            x = [y.exp() for y in v]
            weights = [x[i] ** -k[i] for i in INDEX]
            z = 1 + sum(weights)
            phi = z.ln() + sum(x[i] - v[i] * t[i] for i in INDEX)
            slope = sum((x[i] - t[i] - k[i] * weights[i] / z) * d[i] for i in INDEX)
            return phi, slope

        start, slope = at(D(0))
        h = decimal(cap) / 512
        trial, _ = at(h)
        wrong, _ = at(-h)
        assert trial <= start + h * slope / 10000 < start < wrong
        return float(start - trial)


def certify(k, t, u):
    m = math.lcm(*k)
    w = [m // n for n in k]
    if max(map(abs, u)) > 1024:
        raise ValueError("trial outside the finite log range covered by this check")
    x = [exp_interval(z) for z in u]
    weights = [exp_interval(-n * z) for n, z in zip(k, u, strict=True)] + [(Q(1), Q(1))]
    lo, hi = add(weights)
    p = [(left / (left + hi - h), h / (h + lo - left)) for left, h in weights]
    assert all(0 < left <= h < 1 for left, h in p)
    # e = x - k*p - t. Upper bounds on e give lower bounds on -(t+e).
    e = [add([x[i], scaled(-k[i], p[i]), (-t[i], -t[i])]) for i in INDEX]
    deficit = [-t[i] - e[i][1] for i in INDEX]
    share = deficit[2] / k[2]
    room = add([p[-1]] + [scaled(Q(1, k[i]), x[i]) for i in INDEX])
    spare = 1 + sum(t[i] / k[i] for i in INDEX)
    separate = spare - sum(max(map(abs, e[i])) / k[i] for i in INDEX)
    budgets = [deficit[i] * k[i] for i in (0, 1)] + [room[0] * m**2 / max(k)]
    row = dict(
        positive_deficits=min(deficit) >= 0,
        pivot_demand_lower=float(share),
        projected_spare_lower_mM=float(room[0]),
        separate_spare_lower_mM=float(separate),
        min_budget_lower_mM=float(min(budgets)),
        eligible=min(deficit) >= 0 and share >= demand.DEMAND and min(budgets) >= demand.FLOOR,
    )
    if not row["eligible"]:
        return row

    # Common coordinate of Bᵀe from the projected residual, before rounding.
    common = scaled(m, (room[0] - spare, room[1] - spare))
    rhs = [e[0], e[1], common]
    intervals = projected(k, w, x, p)
    a, worst = store(intervals)
    z = direction(a, [Q(float((left + h) / 2)) for left, h in rhs])
    d = [w[i] * z[2] + (z[i] if i != 2 else 0) for i in INDEX]
    # Everything below up to the objective cross-check uses rationals.
    s0, s1 = add(scaled(z[i], rhs[i]) for i in INDEX)
    energy = sum(z[i] * a[i][j] * z[j] for i in INDEX for j in INDEX)
    assert 0 < energy
    defect = (energy + s1) / energy
    assert defect <= DEFECT and (1 - DEFECT) * (1 - ERROR) >= Q(4, 5)
    assert s0 <= s1 < 0
    assert (energy - s0) / energy > DEFECT  # Negating z must fail the solve test.
    cap = min(Q(1), Q(4) / max(map(abs, d)))
    assert max(k) <= 64 and max(abs(cap * v) for v in d) <= 4
    changes = [0, *(-k[i] * d[i] for i in INDEX)]
    span = max(changes) - min(changes)
    row.update(
        full_step_condition=span <= 1 and max(map(abs, d)) <= Q(1, 4),
        form_span=float(span),
        storage_fraction_upper=float(worst),
        projected_defect_upper=float(defect),
        downhill_slope_upper_mM=float(s1),
        direction_log=list(map(float, d)),
        cap=float(cap),
        tenth_drop_mM=armijo(u, k, t, d, cap),
    )
    return row


def log_error(k, t, room, u):
    """Compare *rounded* log values with the independent equilibrium brackets."""
    lower, upper = demand.brackets(k, t, room)
    with localcontext() as ctx:
        ctx.prec = 90
        return float(
            max(
                abs(D(z) - (D(x.numerator) / x.denominator).ln())
                for end in (lower, upper)
                for x, z in zip(end[1], u, strict=True)
            )
        )


def starting_point(k, t):
    """Check the real-arithmetic construction after computing logs in binary64."""
    shares = [-t[i] / k[i] for i in INDEX]
    room = 1 - sum(shares)
    assert room > 0 and min(shares) > 0
    log_share = list(map(math.log, shares))
    # Do not round room by subtracting order-one floats or form the small power.
    log_base = min(math.log(room), *(log_share[i] + k[i] * math.log(k[i] * room) for i in INDEX))
    logs = [(log_base - log_share[i]) / k[i] for i in INDEX]
    checks = certify(k, t, tuple(map(Q, logs)))
    assert checks["eligible"] and checks["full_step_condition"]
    d = checks["direction_log"]
    after = [logs[i] + d[i] for i in INDEX]
    # Negative control at u = 0, which fails the chosen demand threshold.
    assert not certify(k, t, (Q(0),) * 3)["eligible"]
    before = log_error(k, t, room, logs)
    improved = log_error(k, t, room, after)
    assert improved < before
    return dict(
        counts=k,
        reserve_mM=str(room),
        trial_log_mM=logs,
        peak_log_error_before=before,
        peak_log_error_after_one_step=improved,
        trial_all_positive_binary64=all(math.exp(x) > 0 for x in logs),
        certificate=checks,
    )


def report():
    assert (kernel.STEP_CAP, kernel.LINE_STEPS, kernel.ARMIJO) == (4, 10, 1e-4)
    rows, starts = [], []
    for k in demand.COUNTS:
        net, args = problem(k)
        t = tuple(map(Q, args[0][:, 2]))
        starts.append(starting_point(k, t))
        for name, solve in bf.SOLVERS.items():
            for n in PREFIXES:
                with np.errstate(all="ignore"):
                    u, ok = solve(*args, vertices=net["margin_vertices"], steps=n)
                logs = tuple(map(float, u[:, 2]))
                finite = all(map(math.isfinite, logs))
                row = dict(
                    counts=k,
                    backend=name,
                    totals_mM=list(map(float, t)),
                    steps=n,
                    engine_valid=bool(ok[2]),
                    finite=finite,
                    log_mM=logs if finite else None,
                )
                if finite:
                    row.update(certify(k, t, tuple(map(Q, logs))))
                rows.append(row)
    for name in bf.SOLVERS:
        for k in demand.COUNTS:
            series = [r for r in rows if r["counts"] == k and r["backend"] == name]
            assert tuple(r["steps"] for r in series) == PREFIXES
    eligible = [r for r in rows if r.get("eligible")]
    assert eligible, "no eligible engine trial to compare"
    return dict(
        scope="Independent trial certificates. Invalid partial solves remain diagnostic inputs.",
        common_demand=str(demand.DEMAND),
        floor_mM=str(demand.FLOOR),
        epsilon=str(demand.EPS),
        response_error_bound=str(ERROR),
        defect_limit=str(DEFECT),
        finite=sum(r["finite"] for r in rows),
        eligible=len(eligible),
        separate_inconclusive=sum(r["separate_spare_lower_mM"] <= 0 for r in eligible),
        starting_points=starts,
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
