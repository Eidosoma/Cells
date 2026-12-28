"""Enclose a periodic cube's two short lags independently of the engine quadrature.

Unit periodic box. Only the uniform mode survives in the older history by
construction (k_max=0). The first two lags still include all spatial modes.
Use rational endpoints and integers scaled by S. Convert to float only for
the CPU inputs or for displaying results after comparisons.
"""

import argparse
import csv
import json
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import ceil, floor, inf, isfinite, isqrt, nextafter

S = 2**120
# Mathlib v4.19.0, Mathlib/Data/Real/Pi/Bounds.lean, Real.pi_{gt,lt}_d20.
PI_LO, PI_HI = F("3.14159265358979323846"), F("3.14159265358979323847")
W = F(7, 8)
DT = F(0.02)  # exact value of the supplied binary64 step
BG = F(2427774404183945, 2**52)
TICK = F(1, 2**56)
FIRST = F(1, 8) - 2 * TICK


def sqrt_lower(x):
    return F(isqrt(floor(S**2 * x)), S)


def early(z, dt, *, moved=False, pi_bounds=(PI_LO, PI_HI)):
    """Use t=z*u², u in [0,1]. Integrate the cubed linear part analytically."""
    # For Y normal with variance 2*dt*t, the overlap is w - |Y| up to
    # |Y| = 1-w. Beyond that the correction is between 0 and |Y|.
    # E[|Y|; |Y| >= 1-w] / w² = b*u*exp(-(1-w)²/(4*dt*t)).
    a = 1 / W
    pi_lo, pi_hi = pi_bounds
    b_lo = 2 * sqrt_lower(dt * z / pi_hi) / W**2
    b_hi = 2 * (sqrt_lower(dt * z / pi_lo) + F(1, S)) / W**2
    assert 0 < b_lo < b_hi < a
    # exp(1)>2. Bound the uniform one-axis correction, then the cube.
    delta = b_hi / 2 ** floor((1 - W) ** 2 / (4 * dt * z))

    def area(b):
        fixed = z * (a**3 - 2 * a**2 * b + F(3, 2) * a * b**2 - F(2, 5) * b**3)
        if not moved:
            return fixed
        # A displacement of 1/4 or 1/2 leaves the two 1/8-wide
        # complements disjoint until |Y| >= 1/8. Any excess overlap
        # is at most 1/8, so the same delta bounds the shifted axis.
        # Integrate 2zu [(1-t)L^3 + t C L^2], t = z u², L = a - b u.
        c = (2 * W - 1) / W**2
        assert a - b >= c > 0 and z <= 1
        return fixed + 2 * z**2 * (
            (c * a**2 - a**3) / 4
            + (3 * a**2 - 2 * c * a) * b / 5
            + (c - 3 * a) * b**2 / 6
            + b**3 / 7
        )

    return area(b_hi), area(b_lo) + 3 * z * a**2 * delta


def exp_minus(lo, hi):
    """Scaled bounds on exp(-x) for rational 0 <= lo <= x <= hi < 1."""
    assert 0 <= lo <= hi < 1

    def series(x, n):
        # Alternating Taylor partial sum, including degree n.
        v = F(1)
        for i in range(n, 0, -1):
            v = 1 - x * v / i
        return v

    return floor(S * series(hi, 33)), ceil(S * series(lo, 32))


def up(n, d):
    """Integer ceiling division."""
    return -(-n // d)


def time_weights(z, cutoff, gl, gh, *, previous=False):
    """Scaled decay bounds gl and gh are for the unit squared frequency."""
    a, b = F(gl, S), F(gh, S)
    ql, qh = exp_minus(a * z, b * z)
    vl, vh = exp_minus(a, b)
    zero = (1 - z**2 / 2 if previous else F(3, 2) - z) * S
    weights = [(floor(zero), ceil(zero))]
    q_min = q_max = v_min = v_max = S
    for r in range(1, cutoff**2 + 1):
        # x = 4π² dt r. The combined time weight is 1 on [z,1],
        # then 2-t on [1,2]. Its integral against exp(-x*t) is
        # q/x - v*(1-v)/x² with q=exp(-x*z), v=exp(-x).
        xl, xh = gl * r, gh * r
        q_min, q_max = q_min * ql // S, up(q_max * qh, S)
        v_min, v_max = v_min * vl // S, up(v_max * vh, S)
        if previous:
            # Only the lag-1 weight moves. For fixed x the integral
            # is ((1+xz)q - v(2-v))/x². v(2-v) increases on [0,1].
            assert xl == xh
            factor = z.denominator * S + z.numerator * xl
            den = z.denominator * xl**2
            lo = (factor * q_min - z.denominator * v_max * (2 * S - v_max)) * S // den
            hi = up((factor * q_max - z.denominator * v_min * (2 * S - v_min)) * S, den)
        else:
            lo = q_min * S // xh - up(v_max * (S - v_min) * S, xl**2)
            hi = up(q_max * S, xl) - v_min * (S - v_max) * S // xh**2
        assert 0 <= v_min <= v_max <= S and hi >= max(0, lo)
        weights.append((max(0, lo), hi))

    # For omitted r, x >= 1 and the time integral is at most q.
    # Per axis, 1 + 2*sum(1/k²)/(π*w)² <= 1 + 4/(π*w)² < 2.
    assert gl * cutoff**2 >= S and 4 < (PI_LO * W) ** 2
    return weights, F(8 * q_max, S)


def axis_weights(cutoff, pi_bounds=(PI_LO, PI_HI)):
    """Pair ±k and use sin²(7πk/8) = sin²(πk/8) before bounding π."""
    pi_lo, pi_hi = pi_bounds
    s = sqrt_lower(2)
    # sin² for residues 0..4. The sign of the sqrt(2) term varies.
    lower = (0, (2 - s - F(1, S)) / 4, F(1, 2), (2 + s) / 4, 1)
    upper = (0, (2 - s) / 4, F(1, 2), (2 + s + F(1, S)) / 4, 1)
    yield 0, S, S
    for k in range(1, cutoff + 1):
        i = min(k % 8, 8 - k % 8)
        if i:
            lo = floor(2 * S * lower[i] / (pi_hi * W * k) ** 2)
            hi = ceil(2 * S * upper[i] / (pi_lo * W * k) ** 2)
            yield k * k, lo, hi


def enclosure(split, cutoff, dt=DT, *, monotone=False, quarters=0, pi_bounds=(PI_LO, PI_HI)):
    """Include all sign choices and permutations inside a sphere in mode space."""
    z = F(1, split)
    assert quarters in (0, 1, 2)
    pi_lo, pi_hi = pi_bounds
    assert PI_LO <= pi_lo <= pi_hi <= PI_HI
    start_lo, start_hi = early(z, dt, moved=bool(quarters), pi_bounds=pi_bounds)
    gl, gh = floor(S * 4 * pi_lo**2 * dt), ceil(S * 4 * pi_hi**2 * dt)
    if monotone:
        # The whole time integral decreases with the decay constant.
        # Evaluate the two endpoints separately to retain that dependence
        # across both terms of the difference, especially at short steps.
        below, _ = time_weights(z, cutoff, gh, gh)
        above, tail = time_weights(z, cutoff, gl, gl)
        weights = [(a[0], b[1]) for a, b in zip(below, above, strict=True)]
        assert all(0 <= a <= b for a, b in weights)
    else:
        weights, tail = time_weights(z, cutoff, gl, gh)
    if quarters:
        prev_lo, _ = time_weights(z, cutoff, gh, gh, previous=True)
        prev_hi, _ = time_weights(z, cutoff, gl, gl, previous=True)
        # 1 - cos(2π k d) for displacement d along a single axis.
        loss = {k * k: (0, 1, 2, 1)[(k * quarters) % 4] for k in range(cutoff + 1)}
    low = high = 0
    for (i, il, ih), (j, jl, jh), (k, kl, kh) in combinations_with_replacement(
        axis_weights(cutoff, pi_bounds), 3
    ):
        r = i + j + k
        if r > cutoff**2:
            continue
        mult = 1 if i == k else 3 if i == j or j == k else 6
        wl, wh = weights[r]
        low += mult * il * jl * kl * wl
        high += mult * ih * jh * kh * wh
        if quarters:
            # Average over which frequency lies on the moved axis,
            # counting exactly the distinct permutations of the triple.
            count, rem = divmod(mult * (loss[i] + loss[j] + loss[k]), 3)
            assert not rem
            low -= count * ih * jh * kh * prev_hi[r][1]
            high -= count * il * jl * kl * prev_lo[r][0]
    # The most recent local withdrawal is 1/4 zmol.
    # With a moving source the omitted modes can have either sign.
    # Their absolute time weights are bounded by the stationary ones.
    return (start_lo + F(low, S**4) - (tail if quarters else 0)) / 4, (
        start_hi + F(high, S**4) + tail
    ) / 4


def refusal_minimum(exc, label):
    """Error -20 also covers nonfinite offers. Require a finite nonpositive minimum."""
    message = str(exc)
    prefix, suffix = f"{label}: min_conc=", " uM"
    if not (message.startswith(prefix) and message.endswith(suffix)):
        raise exc
    minimum = float(message[len(prefix) : -len(suffix)])
    if not isfinite(minimum) or minimum > 0:
        raise ValueError(f"Unexpected refusal minimum {minimum!r}") from exc
    return minimum


def stored_debit(row):
    """Reconstruct the debit without rounding a two-word result back to its high word."""
    high = F(float.fromhex(row["engine_short_uM_hex"]))
    if "engine_short_low_uM_hex" in row:
        return high + F(float.fromhex(row["engine_short_low_uM_hex"]))
    return high


def run(inner, outer, offset, ticks, lo, hi, *, dt=DT, first=FIRST, move=None, capture=None):
    import numpy as np

    from cells.execution.cuda_fused import periodic_contact as pc

    bg, peer = BG + offset, TICK * ticks
    assert F(float(bg)) == bg and F(float(first + peer)) == first + peer
    assert F(float(first)) == first and F(float(dt)) == dt
    # The older, spatially uniform deficit is first in the unit box.
    lower, upper = bg - first - peer - hi, bg - first - peer - lo
    assert (0 < lower <= upper) or (lower <= upper < 0)

    spec = pc.PeriodicCubeContactSpec.create(
        box_lengths_um=(1.0,) * 3,
        cube_side_um=float(W),
        diffusivity_um2_s=1.0,
        dt_s=float(dt),
        background_conc_uM=float(bg),
        n_bodies=1,
        mode="focal_matched",
        k_max=0,
        gl_inner_nodes=inner,
        gl_outer_nodes=outer,
    )
    pos = np.zeros((1, 3))
    target = pos.copy()
    if move is not None:
        pos[0, 0], target[0, 0] = move
    with pc.PeriodicCubeContactCpu(spec) as field:
        field.step(pos, [float(first)], matched_totals=float(first + peer))
        field.step(pos, [0.25], matched_totals=0.25)
        if capture is not None:
            # gl_nodes exposes only the high words even on two-word engines.
            low = getattr(field, "_nodes_lo", None)
            if hasattr(pc, "build_gauss_legendre_nodes_dd") and low is None:
                raise RuntimeError("The engine's low node table is unavailable")
            capture((field.gl_nodes, None if low is None else low.copy()))
        state = field.export_state()
        assert F(state["delayed"].item()) == first
        for stem, expected in (("incoming", peer), ("prior_u", F(0))):
            total = sum(
                F(state[stem + suffix].item())
                for suffix in ("", "_err", "_err2")
                if stem + suffix in state
            )
            assert stem in state and total == expected
        # Diagnose subtraction separately from the integral. Read at the
        # actual target. A high-word helper alone can hide the correction.
        words = {}
        split = getattr(field, "_eval_short_range_dd", None)
        if split is not None:
            high, low = split(target[None, :, :])
            words["engine_short_uM_hex"] = high.item().hex()
            words["engine_short_low_uM_hex"] = low.item().hex()
        elif move is None:
            words["engine_short_uM_hex"] = field._eval_short_range(target[None, :, :]).item().hex()
        minimum = None
        try:
            value = field.step(target, [0.0], matched_totals=0.0).item()
            assert field.step_index == 3 and np.isfinite(value) and value > 0
        except pc.PeriodicContactError as exc:
            minimum = refusal_minimum(exc, pc.decode_pcc_error(-20))
            assert field.step_index == 2
            value = None
        diagnostic = {}
        if words:
            cutoff = bg - first - peer
            exact = cutoff - stored_debit(words)
            words["exact_on_engine_inputs_uM"] = float(exact)
            diagnostic["same_sign_on_engine_inputs"] = (value is not None) == (exact > 0)
            if split is not None:
                high = F(float.fromhex(words["engine_short_uM_hex"]))
                diagnostic["same_sign_on_high_only"] = (value is not None) == (cutoff > high)
        if move is not None:
            return dict(
                nodes=[inner, outer],
                x_um=move,
                background_uM_hex=float(bg).hex(),
                peer_ticks=ticks,
                reference_uM=[nextafter(float(lower), -inf), nextafter(float(upper), inf)],
                reference_positive=lower > 0,
                returned_uM=value,
                refused_minimum_uM=minimum,
                sign_ok=(value is not None) == (lower > 0),
                **words,
                **diagnostic,
            )

    return dict(
        nodes=[inner, outer],
        background_offset_uM=float(offset),
        peer_ticks=ticks,
        reference_uM=[nextafter(float(lower), -inf), nextafter(float(upper), inf)],
        **words,
        returned_uM=value,
        **diagnostic,
        passed=(value is not None) == (lower > 0),
    )


def replay():
    # Repeat the same integral with a different split and spherical cutoff.
    cuts = [(512, 200), (384, 176)]
    boxes = [enclosure(*cut) for cut in cuts]
    for low, high in boxes:
        assert low <= high <= F("0.414074208424125355")
        assert high - low < F(1, 10**21)
    lo, hi = max(x[0] for x in boxes), min(x[1] for x in boxes)
    assert lo <= hi and BG - FIRST - hi - 4 * TICK > F("1.96e-15")

    # Four near-zero cases and one control well to each side, all at
    # the original quadrature order and at two refinements.
    cases = [(F(0), k) for k in (0, 1, 2, 4)] + [(F(i, 2**20), 0) for i in (-1, 1)]
    rows = [
        run(inner, outer, offset, k, lo, hi)
        for (inner, outer), (offset, k) in product(((40, 12), (80, 24), (160, 48)), cases)
    ]
    return dict(
        tick_zmol=float(TICK),
        cuts=[dict(split=s, cutoff=c) for s, c in cuts],
        short_bounds_in_1e_minus_24_uM=[[floor(10**24 * a), ceil(10**24 * b)] for a, b in boxes],
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


def classify(cut, bounds):
    """Independent rational comparison. Equality is a nonpositive offer."""
    lo, hi = bounds
    assert lo <= hi
    if hi < cut:
        return True
    if cut <= lo:
        return False
    return None


def margin():
    """Move only the background and the older peer debit in the unit box."""
    # At the two endpoints the strict decision is asymmetric. The third
    # check also catches an indiscriminate 'refine on equality' policy.
    assert classify(1, (0, 1)) is None
    assert classify(0, (0, 1)) is False
    assert classify(0, (0, 0)) is False
    assert classify(1, (0, 0)) is True

    # All 80 histories share the debit. Each refinement keeps the earlier
    # bounds. The last two cuts independently check the first two decisions.
    cuts = [(192, 96), (256, 120), (512, 200), (384, 176)]
    boxes = [enclosure(*cut) for cut in cuts]
    coarse = boxes[0]
    fine = max(a for a, _ in boxes[:2]), min(b for _, b in boxes[:2])
    lo, hi = max(a for a, _ in boxes), min(b for _, b in boxes)
    assert coarse[0] <= fine[0] <= lo <= hi <= fine[1] <= coarse[1]
    for a, b in boxes[2:]:
        assert F("0.414074208424125354") <= a <= b <= F("0.414074208424125355")
    # In this binade each background step is eight ticks and the nearest
    # debit words are four ticks apart. Check the whole independent interval.
    rounded = 29837191212201984 * TICK
    assert rounded - 2 * TICK < lo <= hi < rounded + 2 * TICK
    assert F(float(lo)) == F(float(hi)) == rounded
    assert (BG - FIRST) / TICK == 29837191212202130

    cases = []
    for n, k in product(range(20), (0, 1, 2, 4)):
        offset = -8 * n * TICK
        cut = BG + offset - FIRST - k * TICK
        initial = classify(cut, coarse)
        final = initial if initial is not None else classify(cut, fine)
        assert final is (8 * n + k <= 145)
        assert all(classify(cut, box) is final for box in boxes[2:])
        assert (rounded < cut) is final
        cases.append((offset, k, n, initial, final))

    rows, orders = [], []
    for inner, outer in ((40, 12), (80, 24), (160, 48)):
        group = []
        for offset, k, n, initial, final in cases:
            row = run(inner, outer, offset, k, lo, hi)
            row.update(steps_down=n, first_decision=initial, reference_positive=final)
            assert row["passed"] == ((row["returned_uM"] is not None) == final)
            group.append(row)
        rows.extend(group)
        # A common engine debit is a diagnostic, never an input to the oracle.
        debits = sorted({stored_debit(r) for r in group})
        orders.append(
            dict(
                nodes=[inner, outer],
                available_ticks=[str((BG - FIRST - d) / TICK) for d in debits],
                matched=sum(r["passed"] for r in group),
                same_sign_on_engine_inputs=sum(r["same_sign_on_engine_inputs"] for r in group),
                false_accept=sum(not r["passed"] and not r["reference_positive"] for r in group),
                false_refusal=sum(not r["passed"] and r["reference_positive"] for r in group),
            )
        )
    return dict(
        tick_zmol=float(TICK),
        background_uM_hex=float(BG).hex(),
        cuts=[dict(split=s, cutoff=c) for s, c in cuts],
        short_bounds_in_1e_minus_24_uM=[[floor(10**24 * a), ceil(10**24 * b)] for a, b in boxes],
        distinct_inputs=len(cases),
        needed_refinement=sum(x[3] is None for x in cases),
        nearest_debit_uM_hex=float(rounded).hex(),
        orders=orders,
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


def step_enclosures(quarters=0):
    """The moving checks reuse the 16 and 20 ms stationary examples."""
    steps = (16, 20) if quarters else range(12, 25)
    for ms in steps:
        dt = F(ms / 1000)
        # Hold dt * split_time roughly fixed across the family. The two
        # evaluations share analytic bounds but use different cutoffs.
        cuts = ((20 * ms, 176), (24 * ms, 200))
        boxes = [enclosure(*cut, dt=dt, monotone=True, quarters=quarters) for cut in cuts]
        lo, hi = max(a for a, _ in boxes), min(b for _, b in boxes)
        assert lo <= hi
        m = floor(lo / TICK)
        for a, b in boxes:
            assert F(1, 4) < a <= b < F(1, 2)
            assert m * TICK < a and b < (m + 1) * TICK
            assert b - a < F(1, 10**21)
            if ms == 16 and not quarters:
                # Both evaluations must imply the hypothesis of sixteen_ms.
                assert F("0.419932783689512164075866") <= a <= b <= F("0.419932783689512164076338")
            if ms == 20 and quarters == 1:
                # The interval in quarter_decisions is rounded outwards.
                assert F("0.407408499989914980386431") <= a <= b <= F("0.407408499989914980386940")
        yield ms, dt, cuts, boxes, lo, hi, m


def cutoff_inputs(m, boxes):
    """Use one fixed history for two neighboring cutoffs and their wider controls."""
    first = F(1, 8) - 8 * TICK
    for j in (m, m + 1):
        k = (-j) % 8
        base = first + (j + k) * TICK
        assert base - first - k * TICK == j * TICK
        for delta in (0, -1 if j == m else 1):
            bg = base + F(delta, 2**20)
            assert (bg / TICK) % 8 == 0 and F(float(bg)) == bg
            assert all(classify(bg - first - k * TICK, box) is (j > m) for box in boxes)
            yield bg, k, j > m, delta


def split_test(high, low, spans):
    """Subtract the high word first in binary64. Compare to the low word last."""
    first = F(1, 8) - 8 * TICK
    assert (high / TICK) % 4 == 0
    passed = []
    for bg, k, positive, _ in spans:
        # Check the hypotheses of remaining_exact and every rounded operation.
        n = (bg - first - k * TICK) / TICK
        assert n.denominator == 1 and n >= 0 and 0 <= k <= 7
        assert abs(n - high / TICK) <= 2**37
        x = float(bg) - float(high)
        y = x - float(first)
        z = y - float(k * TICK)
        assert F(x) == bg - high and F(y) == bg - high - first
        assert F(z) == n * TICK - high
        observed = float(low) < z
        assert observed == (high + low < n * TICK)
        passed.append(observed == positive)
    return passed


def judge_wrap(pair):
    """Compare returned words, or the printed minimum for two refused offers."""
    left, right = pair
    same = all(left[k] == right[k] for k in ("returned_uM", "refused_minimum_uM"))
    for row in pair:
        row.update(same_across_wrap=same, passed=row["sign_ok"] and same)


def moving():
    """Displace only the previous source relative to the final readout."""
    first = F(1, 8) - 8 * TICK
    rows, intervals = [], []
    for quarters in (1, 2):
        delta = quarters / 4
        paths = ((0.0, delta), (0.875, (0.875 + delta) % 1))
        for ms, dt, cuts, boxes, lo, hi, m in step_enclosures(quarters):
            spans = list(cutoff_inputs(m, boxes))
            if ms == 20 and quarters == 1:
                bg = F(4795509444326931, 2**53)
                assert [s for s in spans if not s[3]] == [(bg, 3, False, 0), (bg, 2, True, 0)]
            intervals.append(
                dict(
                    step_ms=ms,
                    dt_s_hex=float(dt).hex(),
                    displacement_um=delta,
                    cuts=cuts,
                    short_bounds_in_1e_minus_24_uM=[
                        [floor(10**24 * a), ceil(10**24 * b)] for a, b in boxes
                    ],
                    floor_ticks=m,
                    both_possible_with_one_binary64=m % 4 == 0,
                )
            )
            for (inner, outer), (bg, k, positive, control) in product(
                ((40, 12), (80, 24), (160, 48)), spans
            ):
                pair = []
                for path in paths:
                    r = run(inner, outer, bg - BG, k, lo, hi, dt=dt, first=first, move=path)
                    assert r["reference_positive"] is positive
                    r.update(step_ms=ms, displacement_um=delta, control=bool(control))
                    pair.append(r)
                judge_wrap(pair)
                rows.extend(pair)
    return dict(
        first_zmol_hex=float(first).hex(),
        tick_zmol=float(TICK),
        intervals=intervals,
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


def images(path, *, motion=False):
    """Compare optional binary128 real-space estimates with both rational enclosures."""
    with open(path, newline="", encoding="ascii") as f:
        data = list(csv.DictReader(f))
    by_key = {
        (int(r.get("quarters", 0)), int(r["ms"]), int(r["subdivisions"])): r["debit_uM"]
        for r in data
    }
    orders = (16, 32, 64, 128)
    shifts, steps = ((1, 2), (16, 20)) if motion else ((0,), range(12, 25))
    if len(data) != len(by_key) or set(by_key) != set(product(shifts, steps, orders)):
        raise ValueError("Expected one debit per timestep and resolution")
    rows = []
    for quarters, (ms, _, _, boxes, _, _, m) in (
        (q, values) for q in shifts for values in step_enclosures(q)
    ):
        spans = list(cutoff_inputs(m, boxes))
        for n in orders:
            value = by_key[quarters, ms, n]
            q = F(value)
            high = F(float(q))
            low = F(float(q - high))
            if not motion and ms == 16 and n == 128:
                assert high == 30259346050315872 * TICK
                assert low == F(2974949119668827, 2**107)
            if quarters == 1 and ms == 20 and n == 128:
                assert high == 29356876299874460 * TICK
                assert low == F(711963330273775, 2**49) * TICK
            # The representation test uses exact arithmetic on the two
            # reported words. Do not round the sum back into one word.
            rows.append(
                dict(
                    step_ms=ms,
                    subdivisions=n,
                    debit_uM=value,
                    high_hex=float(high).hex(),
                    low_hex=float(low).hex(),
                    inside=[a <= q <= b for a, b in boxes],
                    split_inside=[a <= high + low <= b for a, b in boxes],
                    binary64_signs=split_test(high, low, spans),
                    one_word=m * TICK <= high < (m + 1) * TICK,
                    two_words=m * TICK - high <= low < (m + 1) * TICK - high,
                )
            )
            if motion:
                rows[-1]["displacement_um"] = quarters / 4

    def counts(test):
        return {n: sum(test(r) for r in rows if r["subdivisions"] == n) for n in orders}

    return dict(
        rows=rows,
        inside_both=counts(lambda r: all(r["inside"])),
        both_signs_one_word=counts(lambda r: r["one_word"]),
        both_signs_two_words=counts(lambda r: r["two_words"]),
        all_four_binary64=counts(lambda r: all(r["binary64_signs"])),
        passed=all(
            all(r["inside"])
            and all(r["split_inside"])
            and r["two_words"]
            and all(r["binary64_signs"])
            for r in rows
            if r["subdivisions"] == orders[-1]
        ),
    )


def thresholds():
    """Bracket each independent debit with neighboring representable cutoffs."""
    # The first local debit sits eight ticks below 1/8. Adding 0..7
    # peer ticks is exact. This realizes any integer cutoff by choosing
    # a background on its own eight-tick lattice. Neither history alters
    # the short-lag integral.
    first = F(1, 8) - 8 * TICK
    rows, intervals = [], []
    for ms, dt, cuts, boxes, lo, hi, m in step_enclosures():
        # The nearest binary64 word is diagnostic. Construct both
        # cutoffs without using this word or any value from the engine.
        rounded = F(float(lo))
        assert rounded == F(float(hi)) and (rounded / TICK) % 4 == 0
        assert all(rounded - 2 * TICK < a <= b < rounded + 2 * TICK for a, b in boxes)
        possible = m % 4 == 0
        assert possible == (rounded == m * TICK)
        spans = list(cutoff_inputs(m, boxes))
        groups = []
        for inner, outer in ((40, 12), (80, 24), (160, 48)):
            group = []
            for bg, k, positive, control in spans:
                r = run(inner, outer, bg - BG, k, lo, hi, dt=dt, first=first)
                assert r["passed"] == ((r["returned_uM"] is not None) == positive)
                r.update(
                    step_ms=ms,
                    background_uM_hex=float(bg).hex(),
                    reference_positive=positive,
                    control=bool(control),
                )
                group.append(r)
            rows.extend(group)
            # The same estimated debit must apply on both sides. A split
            # estimate can lie strictly between adjacent integer cutoffs.
            short = {stored_debit(x) for x in group}
            assert len(short) == 1
            ticks = short.pop() / TICK
            assert all(F(float.fromhex(x["engine_short_uM_hex"])) % (4 * TICK) == 0 for x in group)
            assert (floor(ticks) == m) == all(
                (r["exact_on_engine_inputs_uM"] > 0) == r["reference_positive"]
                for r in group
                if not r["control"]
            )
            groups.append(
                dict(
                    nodes=[inner, outer],
                    stored_minus_floor_ticks=int(ticks - m)
                    if ticks.denominator == 1
                    else str(ticks - m),
                    matched=sum(x["passed"] for x in group),
                    word_sign_matches=sum(x["same_sign_on_engine_inputs"] for x in group),
                )
            )
        intervals.append(
            dict(
                step_ms=ms,
                dt_s_hex=float(dt).hex(),
                cuts=cuts,
                short_bounds_in_1e_minus_24_uM=[
                    [floor(10**24 * a), ceil(10**24 * b)] for a, b in boxes
                ],
                floor_ticks=m,
                both_possible_with_one_binary64=possible,
                nearest_minus_floor_ticks=int(rounded / TICK - m),
                orders=groups,
            )
        )
    return dict(
        first_zmol_hex=float(first).hex(),
        tick_zmol=float(TICK),
        intervals=intervals,
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--margin", action="store_true", help="Check both sides of the integer offer cutoff"
    )
    group.add_argument(
        "--thresholds", action="store_true", help="Compare neighboring cutoffs at 12–24 ms"
    )
    group.add_argument(
        "--images", metavar="CSV", help="Check periodic_images.cpp estimates without the engine"
    )
    group.add_argument("--moving", action="store_true", help="Move a quarter or half period")
    group.add_argument(
        "--moving-images", metavar="CSV", help="Check periodic_images.cpp --moving estimates"
    )
    args = parser.parse_args()
    if args.moving_images is not None:
        report = images(args.moving_images, motion=True)
    elif args.moving:
        report = moving()
    elif args.images is not None:
        report = images(args.images)
    elif args.thresholds:
        report = thresholds()
    elif args.margin:
        report = margin()
    else:
        report = replay()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)
