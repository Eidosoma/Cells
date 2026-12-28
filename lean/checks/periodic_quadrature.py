"""Resolve a periodic short-lag error into integration, table storage and evaluation.

The default is the 20 ms half-period move. --series covers 17 distinct
histories. Compare one positive cutoff per history and order. The companion
periodic_short_lag.py checks the other side, wider controls and translations.

I is the continuous-time debit enclosed by the Fourier/image calculation.
Q is a Gauss rule on the specified binary64 panel endpoints, with real nodes
and weights. S uses every stored word of each CPU width and lag weight.
E is the exact sum of the two returned CPU debit words. For D577 the
extra columns are hypothetical residuals. For a two-word table we also
evaluate the high words alone and the effects of dropping either correction.
None of these numerical interval computations is implemented in Lean.
"""

import argparse
import json
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import cache
from math import ceil, cos, floor, isqrt, pi

if __package__:
    from . import periodic_short_lag as lag
else:
    import periodic_short_lag as lag

U = 1 << 240  # fixed denominator for outward rounding
ORDERS = ((40, 12), (80, 24), (160, 48))


@dataclass(frozen=True, slots=True)
class Box:
    """Closed interval [lo/U, hi/U]. Operands use the same denominator."""

    lo: int
    hi: int

    def __post_init__(self):
        assert self.lo <= self.hi

    def __add__(self, b):
        return Box(self.lo + b.lo, self.hi + b.hi)

    def __sub__(self, b):
        return Box(self.lo - b.hi, self.hi - b.lo)

    def __mul__(self, b):
        values = (self.lo * b.lo, self.lo * b.hi, self.hi * b.lo, self.hi * b.hi)
        return Box(min(values) // U, -(-max(values) // U))

    def __truediv__(self, b):
        assert b.lo > 0
        d = b.hi if self.lo >= 0 else b.lo
        e = b.lo if self.hi >= 0 else b.hi
        return Box(self.lo * U // d, -(-self.hi * U // e))

    def sqrt(self):
        assert self.lo >= 0
        top = isqrt(self.hi * U)
        return Box(isqrt(self.lo * U), top + (top * top < self.hi * U))

    def word(self):
        """Return a single binary64 value only if the whole interval rounds to it."""
        x = float(F(self.lo, U))
        assert x == float(F(self.hi, U))
        return x

    def split(self):
        high = point(self.word())
        return high + point((self - high).word())

    def out(self, scale):
        return [self.lo * scale // U, -(-self.hi * scale // U)]


def point(value):
    v = F(value) * U
    return Box(floor(v), ceil(v))


ZERO, ONE, TWO = point(0), point(1), point(2)


def legendre(n, x):
    """P_n and P_(n−1) by recurrence, for decimal seeds or directed intervals."""
    a, b = (ONE, x) if isinstance(x, Box) else (Decimal(1), x)
    for j in range(2, n + 1):
        if isinstance(x, Box):
            a, b = b, (point(2 * j - 1) * x * b - point(j - 1) * a) / point(j)
        else:
            a, b = b, ((2 * j - 1) * x * b - (j - 1) * a) / j
    return b, a


@cache
def gauss(n):
    """Opposite signs at n disjoint brackets account for every degree-n root."""
    assert 1 <= n <= 40
    nodes = []
    with localcontext() as ctx:
        ctx.prec = 74
        for j in range(n):
            x = Decimal(-cos(pi * (j + 0.75) / (n + 0.5)))
            for _ in range(8):
                p, prev = legendre(n, x)
                x -= p * (1 - x * x) / (n * (prev - x * p))
            center = round(x * U)
            # Certify both sides independently of the Newton approximation.
            r = 1 << 68
            low, high = center - r, center + r
            assert -U < low < high < U and (not nodes or nodes[-1][0].hi < low)
            pl = legendre(n, Box(low, low))[0]
            ph = legendre(n, Box(high, high))[0]
            assert pl.hi < 0 < ph.lo or ph.hi < 0 < pl.lo
            root = Box(low, high) if center else ZERO  # odd degree has P_n(0) = 0
            assert center or n % 2
            prev = legendre(n, root)[1]
            d = point(n) * prev
            w = TWO * (ONE - root * root) / (d * d)
            assert w.lo > 0
            nodes.append((root, w))
    # Check all polynomial moments through the rule's exactness degree.
    powers = [ONE] * n
    for k in range(2 * n):
        moment = sum((w * v for (_, w), v in zip(nodes, powers, strict=True)), ZERO)
        true = (0 if k % 2 else F(2, k + 1)) * U
        assert moment.lo <= true <= moment.hi
        powers = [v * x for (x, _), v in zip(nodes, powers, strict=True)]
    return nodes


def schedule(dt, inner, outer, paired):
    """The two wide-cube schedules on this particular range of step lengths."""
    width = (point(4) * point(dt)).sqrt()
    stop = 0.125 / (6 * width.word())
    assert 0 < 3 * stop < 0.3 and inner in (40, 80, 160)
    a = max(4 if paired else 6, min(inner // 3, round(inner * (1.7 * stop))))
    # On the new schedule an odd leftover node goes to the transition panel.
    b = (inner - a + int(paired)) // 2
    return width, stop, (a, b, inner - a - b, outer)


def panels(dt, inner, outer, *, paired=False, extra_middle=0):
    width, stop, counts = schedule(dt, inner, outer, paired)
    edges = (0.0, stop, 0.3, 1.0, 2.0)
    for i, n in enumerate(counts):
        if i == 1:
            n += extra_middle
        chunks = ceil(n / 40)
        left, right = edges[i : i + 2]
        low = point(left)
        for j in range(chunks):
            high = point(right if j + 1 == chunks else left + (right - left) * ((j + 1) / chunks))
            count = n // chunks + (j < n % chunks)
            half, mid = (high - low) / TWO, (low + high) / TWO
            for x, weight in gauss(count):
                t, wt = mid + half * x, half * weight
                if i < 3:  # inner variable u, s = u²
                    s, ds = t * t, TWO * t * wt
                    yield width * t, (ONE - s) * ds, s * ds
                else:  # outer variable s
                    yield width * t.sqrt(), ZERO, (TWO - t) * wt
            low = high


def atan_inv(n):
    """Consecutive alternating partial sums for arctan(1/n)."""
    p = sum(F((-1) ** k, (2 * k + 1) * n ** (2 * k + 1)) for k in range(60))
    return Box(floor(p * U), ceil((p + F(1, 121 * n**121)) * U))


PI = point(16) * atan_inv(5) - point(4) * atan_inv(239)  # Machin identity
assert lag.PI_LO * U < PI.lo <= PI.hi < lag.PI_HI * U
DEN = TWO * PI.sqrt()
TAIL = U >> 140  # exp(-100) < 2^-140, since exp(5) > 128 by its first eight terms


@cache
def excess(b, k):
    """E[(Y−x)₊], x=k/8, Y with density exp(−(y/width)²)/(width √π), width=b/U."""
    assert 0 < b < U and k >= 0
    x = k * (U // 8)
    if x >= 10 * b:
        return Box(0, TAIL)
    # y = (x/width)². Integrate the exponential series to get
    # width/(2√π) * [1 + Σ (-1)^(j-1)y^j/(j!(2j−1))] − x/2.
    # Horner from N, with the alternating tail between zero and its first term
    # since y < N. Guard bits absorb cancellation from terms up to exp(100).
    p, q = x * x, b * b
    n, v = 100 + 3 * p // q, 1 << 320
    lo, hi = 0, -(-v // (2 * n - 1))
    for j in range(n - 1, 0, -1):
        d = (j + 1) * q
        lo, hi = v // (2 * j - 1) + (-p * hi) // d, -(-v // (2 * j - 1)) - (p * lo) // d
    lo, hi = v + p * lo // q, v - (-p * hi) // q
    factor = Box(lo * U // v, -(-hi * U // v))
    return Box(b, b) * factor / DEN - Box(x // 2, x // 2)


@cache
def axis(width, quarters):
    """Use the disjoint width-1/8 complement triangles of the periodic overlap."""
    assert 0 < width.lo <= width.hi < U // 2 and quarters in (0, 1, 2)
    b = width.lo
    value = point(F(3, 4))
    for j in range(-6, 7):
        k = abs(8 * j + 2 * quarters)
        if (k - 1) * (U // 8) >= 10 * b:
            continue
        # Center m=k/8. E[triangle(Y−m)] is a second difference. For m=0
        # the first argument is negative, so E[(Y+x)₊] = E[(Y−x)₊] + x.
        if not k:
            value += point(F(1, 8))
        value += excess(b, abs(k - 1)) - TWO * excess(b, k) + excess(b, k + 1)
    # All skipped supports, including |j| >= 7, have |Y| >= 10*width
    # at the lower endpoint, and |Y| >= 1/8. Their union contributes at
    # most E[|Y|; |Y| >= 10*width]. Then use overlap_change and E|Y/width| < 1.
    change = width.hi - b
    return (value + Box(-change, TAIL + change)) / point(lag.W**2)


def debit(table, quarters):
    """The current predictor stays centered. Only the previous lag is displaced."""
    total = ZERO
    for b, w0, w1 in table:
        a = axis(b, 0)
        total += a * a * (w0 * a + w1 * axis(b, quarters))
    return total / point(4)  # 1/4 zmol withdrawn in a unit cube


def refined(ms, quarters, boxes):
    """Resolve even the small integration terms in the half-period example."""
    cuts = []
    if ms == 20 and quarters == 2:
        cuts = [(680, 288), (760, 312)]
        for cut in cuts:
            boxes.append(
                lag.enclosure(
                    *cut,
                    quarters=quarters,
                    monotone=True,
                    pi_bounds=(F(PI.lo, U), F(PI.hi, U)),
                )
            )
    lo = max(a for a, _ in boxes)
    hi = min(b for _, b in boxes)
    assert lo <= hi
    return cuts, Box(floor(lo * U), ceil(hi * U))


def inside(value, boxes):
    return all(a * U <= value.lo <= value.hi <= b * U for a, b in boxes)


def verdict(value, m):
    """The two adjacent strict decisions agree iff the floor in ticks agrees."""
    lo = F(value.lo, U) // lag.TICK
    hi = F(value.hi, U) // lag.TICK
    assert lo == hi
    return lo == m


def table_bound(real, stored):
    """Sum the absolute effects of every width and weight before cancellation.

    Use PeriodicQuadrature.table_bound with E|u| = 1/√π ≤ 1, the side
    7/8 and a 1/4 zmol withdrawal in each lag term in the unit cube.
    Width errors multiply stored weights, one per lag. Keep the integer
    numerators on the Box grid until the final conversion to µM.
    """

    def size(x):
        return max(abs(x.lo), abs(x.hi))

    widths = weights = 0
    for (b, p, q), (B, P, Q) in zip(real, stored, strict=True):
        widths += size(B - b) * (size(P) + size(Q))
        weights += size(P - p) + size(Q - q)
    return (3 * F(8, 7) ** 4 * F(widths, U**2) + F(8, 7) ** 3 * F(weights, U)) / 4


def margin_budget(integral, Q, S, E, cut, table_error, scale):
    """Apply adjacent_budget to exact subtraction at both thresholds.

    Round component bounds up and margins down before comparing. The
    magnitude test may be inconclusive even if the signed check passes.
    """

    def upper(v):
        return ceil(F(max(abs(v.lo), abs(v.hi)) * scale, U))

    storage = ceil(table_error * scale)
    assert inside(S - Q, [(-table_error, table_error)])
    budget = upper(Q - integral) + storage + upper(E - S)
    below = (E - point(cut - lag.TICK)).out(scale)[0]
    above = (point(cut) - E).out(scale)[0]
    return dict(
        table_upper=storage,
        error_upper=budget,
        lower_clearance=below - budget,
        upper_clearance=above - budget,
        both=below >= budget and above > budget,
    )


def analyze(order, quarters, ms, dt, span, integral, boxes, m):
    inner, outer = order
    bg, k, positive, control = span
    first = F(1, 8) - 8 * lag.TICK
    cut = bg - first - k * lag.TICK
    assert positive and not control and cut == (m + 1) * lag.TICK
    captured = []
    row = lag.run(
        inner,
        outer,
        bg - lag.BG,
        k,
        F(integral.lo, U),
        F(integral.hi, U),
        dt=dt,
        first=first,
        move=(0.0, quarters / 4),
        capture=captured.append,
    )
    ((actual, low),) = captured
    paired = low is not None
    assert actual.shape == (inner + outer, 3)
    E = point(lag.stored_debit(row))
    assert E.lo == E.hi
    real = list(panels(dt, inner, outer, paired=paired))
    high = [tuple(point(float(v)) for v in triple) for triple in actual]
    if paired:
        assert low.shape == actual.shape
        split = [
            tuple(hi + point(float(lo)) for hi, lo in zip(head, tail, strict=True))
            for head, tail in zip(high, low, strict=True)
        ]
    else:
        split = [tuple(v.split() for v in triple) for triple in real]
    mismatches = [
        sum(t[j].word() != float(r[j]) for t, r in zip(real, actual, strict=True)) for j in range(3)
    ]
    Q = debit(real, quarters)
    S = debit(split if paired else high, quarters)
    # Keep one set of residuals at a time at the same panel boundaries and orders.
    alternatives = {
        "width_only": debit(
            [(b[0], w[1], w[2]) for b, w in zip(split, high, strict=True)], quarters
        ),
        "weights_only": debit(
            [(b[0], w[1], w[2]) for b, w in zip(high, split, strict=True)], quarters
        ),
    }
    if paired:
        alternatives["high_only"] = debit(high, quarters)
    else:
        alternatives["all"] = debit(split, quarters)
    if not paired and inner == 40:
        # Sensitivity only. Add one node to the panel from the first split to u=0.3.
        more = panels(dt, inner, outer, extra_middle=1)
        alternatives["extra_node_all"] = debit(
            [tuple(v.split() for v in t) for t in more], quarters
        )

    scale = 10**36
    estimates = dict(Q=Q, S=S, E=E, **alternatives)
    assert all(v.hi - v.lo < F(U, scale) for v in estimates.values())
    flags = {}
    if paired:
        flags["words_per_column"] = 2
        flags["panel_counts"] = schedule(dt, inner, outer, paired)[2]
        flags["margin_budget"] = margin_budget(
            integral, Q, S, E, cut, table_bound(real, split), scale
        )
    elif ms == 20 and quarters == 2:
        assert cut == F(29113400949467104, 2**56)
        assert inside(
            integral, [(F("0.404029600740528404312402"), F("0.404029600740528404312940"))]
        )
        if inner == 40:
            q = ("0.404029600740528405333279", "0.404029600740528405333280")
            s = ("0.404029600740528406928451", "0.404029600740528406928452")
        else:
            q = ("0.404029600740528404312742", "0.404029600740528404312744")
            s = ("0.404029600740528405899461", "0.404029600740528408447587")
        assert inside(Q, [(F(q[0]), F(q[1]))])
        flags["D577_lemma_premises"] = inside(S, [(F(s[0]), F(s[1]))]) and inside(
            E - S, [(F(-1, 10**27), F(1, 10**27))]
        )
    return dict(
        step_ms=ms,
        displacement_um=quarters / 4,
        nodes=order,
        cutoff_ticks=m + 1,
        offer=row,
        table_word_mismatches=mismatches,
        scaled_uM={
            name: v.out(scale)
            for name, v in dict(
                I=integral,
                **estimates,
                cut_minus_I=point(cut) - integral,
                Q_minus_I=Q - integral,
                S_minus_Q=S - Q,
                E_minus_S=E - S,
            ).items()
        },
        adjacent_signs={name: verdict(v, m) for name, v in estimates.items()},
        inside_original_intervals={name: inside(v, boxes[:2]) for name, v in estimates.items()},
        inside_all_reference_intervals={name: inside(v, boxes) for name, v in estimates.items()},
        **flags,
        passed=row["sign_ok"] and row["same_sign_on_engine_inputs"],
    )


def replay(series):
    rows, inputs = [], []
    for quarters in (0, 1, 2) if series else (2,):
        for ms, dt, cuts, boxes, _, _, m in lag.step_enclosures(quarters):
            if not series and ms != 20:
                continue
            extra, integral = refined(ms, quarters, boxes)
            inputs.append(
                dict(
                    step_ms=ms,
                    dt_s_hex=float(dt).hex(),
                    displacement_um=quarters / 4,
                    cuts=[*cuts, *extra],
                    scaled_reference=[[floor(a * 10**36), ceil(b * 10**36)] for a, b in boxes],
                )
            )
            (span,) = (v for v in lag.cutoff_inputs(m, boxes) if v[2] and v[3] == 0)
            for order in ORDERS:
                rows.append(analyze(order, quarters, ms, dt, span, integral, boxes, m))
                axis.cache_clear()
                excess.cache_clear()
    assert len(rows) == (51 if series else 3)
    return dict(
        unit="10^-36 uM per integer",
        inputs=inputs,
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", action="store_true", help="Check all 17 histories")
    report = replay(parser.parse_args().series)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)
