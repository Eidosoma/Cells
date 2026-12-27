"""Stage 4 switch. Compare four-state heat, conditional choices and verifier decisions on CPU."""

import argparse
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from itertools import product

import numpy as np
import switch_ring as legacy

from cells.execution.cuda_fused import hooks

KB_T = legacy.KBT
Q = legacy.Q
N = 6
CYCLE = ((0, 0), (1, 0), (1, 1), (0, 1))


def table(coupled, *, equal=False, flat=False, fault=0.0):
    shape = (1, N + 1, 2, 2)
    rates = np.empty(shape)
    logs = np.zeros(shape)
    weights = np.zeros(shape)
    for n in range(N + 1):
        # Distinct rate pairs, including different clocks with the same odds.
        rates[0, n] = ((1, 4), (2, 8) if equal else (4, 1))
        if not flat:
            weights[0, n] = ((n / 8, -0.125), (-n / 8, 0.25))
            logs[0, n, :, 0] = [0.25, -0.125]
        logs[0, n, :, 1] = logs[0, n, :, 0] + np.log(rates[0, n, :, 0] / rates[0, n, :, 1])
    logs[0, 2, 1, 1] += fault
    return make_spec(coupled, rates, logs, weights)


def make_spec(
    coupled, rates, logs, weights, *, table_mode="conformational", mode="boltzmann_ring_flip"
):
    return hooks.SwitchRingSpec.create(
        n_shafts=1,
        max_ring_sites=rates.shape[1] - 1,
        refresh_streams_per_shaft=2,
        refresh_rates_s=[4.0],
        ring_weight_table=weights,
        switch_rate_table=rates,
        switch_log_table=logs,
        entry_bound_rate_s=8.0,
        exit_bound_rate_s=8.0,
        refresh_transition_mode=mode,
        ring_occupancy_mode="complement_empty",
        refresh_couple_direction_log=coupled,
        switch_table_mode=table_mode,
        allow_zero_ring_species=True,
    )


def redraw(spec, n, k, c, d, draw):
    state = Q * np.array([spec.max_ring_sites - n, n - k, k])
    before = state.copy()
    result = hooks.apply_refresh_transition_cpu(
        spec,
        hooks.ThinningTrackerCpu(),
        0.01,
        0,
        draw,
        state,
        c,
        ring_first=0,
        unit_to_uM=Q,
        native_dir_bit=d,
        kb_t_pJ=KB_T,
    )
    assert result.ok and result.delta_G_pJ == -result.transition_heat_pJ
    assert result.did_transition == (result.new_ring_state != c)
    assert np.array_equal(state, before)
    return result.new_ring_state, result.transition_heat_pJ / KB_T


def mark(spec, n, c, d, draw):
    sign = 1 - 2 * d
    args = (spec, 0, n, d, sign, draw)
    ok, hit, nxt, token, q, err = hooks.eval_reversible_mark_switch_cpu(
        *args, kb_t_pJ=KB_T, ring_conf_state=c
    )
    assert ok and err == 0 and token == (sign if hit else 0)
    assert (nxt != d) == hit
    replay = hooks.eval_imposed_direction_tape_cpu(
        [token], 0, spec, 0, n, d, kb_t_pJ=KB_T, ring_conf_state=c
    )
    assert replay == (True, hit, nxt, q, 0)
    separate = hooks.eval_decoupled_direction_tape_cpu(
        [0], 0, spec, 0, n, d, d, sign, draw, kb_t_pJ=KB_T, ring_conf_state=c
    )
    assert separate.ok and separate.native_heat_pJ == q and separate.new_native_state == nxt
    assert not separate.mech_did_switch and separate.mech_heat_pJ == 0
    return nxt, q / KB_T


def cycle(spec, n, k, reverse=False):
    points = CYCLE[::-1] if reverse else CYCLE
    heats = []
    for (c, d), (u, v) in zip(points, points[1:] + points[:1], strict=True):
        if c != u:
            nxt, heat = redraw(spec, n, k, c, d, 0.01 if u else 0.9999)
            assert nxt == u
        else:
            nxt, heat = mark(spec, n, c, d, 0.01)
            assert nxt == v
        heats.append(heat)
    return heats


def offsets():
    # A common additive constant leaves every Gibbs probability unchanged.
    # At k=1 a half-ulp in each absolute log weight rounds in opposite directions.
    rows = []
    for exponent in (19, 52):
        base = 2.0**exponent
        u = math.ulp(base)
        for b in (0.0, base):
            shape = (1, N + 1, 2, 2)
            rates = np.empty(shape)
            rates[:] = [math.exp(u), 1.0]
            logs = np.empty(shape)
            logs[:] = [u / 2, 3 * u / 2]
            weights = np.empty(shape)
            weights[:] = ((b, 0.0), (b, u))
            spec = make_spec(True, rates, logs, weights)
            errors = spec.verify(1)
            row = dict(common=b, unit=u, errors=errors, passed=bool(b))
            if not errors:
                heat = [math.fsum(cycle(spec, N, k)) for k in range(N + 1)]
                edges = cycle(spec, 2, 1)
                bit = [redraw(spec, 2, 1, 0, d, 0.8)[0] for d in (0, 1)]
                # The exact probability is logistic(u), below 0.8 for both u.
                assert D(u).exp() < 4
                row.update(
                    heat_by_k=heat,
                    edges_k1=edges,
                    draw_08=bit,
                    passed=max(map(abs, heat + [math.fsum(edges)])) <= 1e-10 and bit == [0, 0],
                )
            rows.append(row)
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


def ordinary():
    rows = marks = redraws = cycles = 0
    worst = 0.0
    # Build the joint weights independently, using the exact odds, in 70 digits.
    for equal in (False, True):
        spec = table(True, equal=equal)
        assert not spec.verify(1)
        assert table(True, equal=equal, fault=0.125).verify(1)
        for n in range(N + 1):
            for k in range(n + 1):
                rows += 1
                u, v = ((D(n - k) / 8 + D("0.25")).exp(), (D(2 * k - n) / 8 - D("0.125")).exp())
                w = ((u, u / 4), (v, v / 4 if equal else 4 * v))
                for c, d in product((0, 1), repeat=2):
                    # Exact midpoint count in eight proposals recovers each integer rate.
                    rate = ((1, 4), (2, 8) if equal else (4, 1))[c][d]
                    for i in range(8):
                        nxt, q = mark(spec, n, c, d, (i + 0.5) / 8)
                        assert nxt == (1 - d if i < rate else d)
                        assert abs(q - float((w[c][nxt] / w[c][d]).ln())) < 2e-14
                        marks += 1
                    p = w[1][d] / (w[0][d] + w[1][d])
                    for delta in (-1e-12, 1e-12):
                        nxt, q = redraw(spec, n, k, c, d, float(p) + delta)
                        assert nxt == int(delta < 0)
                        assert abs(q - float((w[nxt][d] / w[c][d]).ln())) < 2e-14
                        redraws += 1
                for rev in (False, True):
                    worst = max(worst, abs(math.fsum(cycle(spec, n, k, rev))))
                    cycles += 1
    assert worst < 2e-14
    return dict(
        rows=rows,
        marks=marks,
        redraws=redraws,
        cycles=cycles,
        max_abs_kBT=worst,
        planted_rejected=2,
        passed=True,
    )


def direction():
    """In direction mode the two marks use only the diagonal, with a minus sign."""
    worst = 0.0
    cycles = 0
    for coupled in (False, True):
        spec = legacy.ring(
            [(4.0, 1.0)] * (N + 1), mode="boltzmann_ring_flip", coupled=coupled, zero=True
        )
        assert spec.switch_table_mode == "direction" and not spec.verify(1)
        for n in range(N + 1):
            for k in range(n + 1):
                gap = (D(k) - 3) / 4 + (D(4).ln() + D("0.25") if coupled else 0)
                expected = (gap, D(4).ln(), -gap, -D(4).ln())
                for rev in (False, True):
                    edges = cycle(spec, n, k, rev)
                    # The reversed vertex order starts at 01 and takes a forward redraw.
                    target = (gap, -D(4).ln(), -gap, D(4).ln()) if rev else expected
                    assert all(
                        abs(D(q) - t) < D("2e-14") for q, t in zip(edges, target, strict=True)
                    )
                    worst = max(worst, abs(math.fsum(edges)))
                    cycles += 1
    assert worst < 2e-14

    rates = legacy.ring([(1.0, 1.0)] * (N + 1)).switch_rate_table

    def probe(c, b, *, diag=0.0, coupled=True, mode="boltzmann_ring_flip"):
        # Change only an interior occupancy. Equal rates and flat weights isolate
        # both signs of the one-ULP boundary without cancellation in the base gap.
        logs = np.zeros_like(rates)
        logs[0, 2] = ((diag, b), (c, diag))
        return make_spec(
            coupled, rates, logs, np.zeros_like(logs), table_mode="direction", mode=mode
        )

    tol = 1e-10
    verdicts = []
    for sign, distance in product((-1, 1), (math.nextafter(tol, 0), tol, math.nextafter(tol, 1))):
        errors = probe(0, sign * distance).verify(1)
        assert bool(errors) == (distance > tol)
        assert not errors or any(
            "off-diagonal" in e and "4-state cycle closure" in e for e in errors
        )
        verdicts.append(dict(residual_hex=(sign * distance).hex(), accepted=not errors))

    # The earlier 0.25, 0.5 pair has 0.75 kBT of cycle heat only when it is read.
    old_errors = probe(0.25, 0.5).verify(1)
    assert any("off-diagonal" in e and "4-state cycle closure" in e for e in old_errors)
    assert not probe(0.25, 0.5, coupled=False).verify(1)
    assert not probe(0.25, 0.5, mode="audit_only").verify(1)
    # Both pair sums are inside tolerance, but the full heat is -2^-33.
    mixed_errors = probe(0, 0, diag=2.0**-35).verify(1)
    assert any("4-state cycle heat" in e for e in mixed_errors)

    # At equal rates the direction bits would be indistinguishable at exact
    # closure. Use a legal small skew and one draw between the thresholds.
    skew = 2.0**-34
    tilted = probe(skew, 0.0)
    assert not tilted.verify(1)
    draw = 0.5 + skew / 8
    p = D(skew).exp() / (1 + D(skew).exp())
    assert D("0.5") < D(draw) < p <= D("0.5") + D(skew) / 4
    for state, bit in product((0, 1), repeat=2):
        nxt, q = redraw(tilted, 2, 1, state, bit, draw)
        assert nxt == 1 - bit and q == (nxt - state) * skew * (1 - bit)
    return dict(
        cycles=cycles,
        max_abs_kBT=worst,
        boundary=verdicts,
        old_refusal=old_errors,
        mixed_refusal=mixed_errors,
        inactive_controls=2,
        skew_redraws=4,
        passed=True,
    )


def large_rings():
    """Hold the same reachable (n,k) fixed across the verifier's size boundary."""
    n, k = 57, 32
    rows = []
    for size, mode, sign, stress in product(
        (64, 65, 129), ("direction", "conformational"), (-1, 1), (False, True)
    ):
        # Both coupled gaps are k*slope. At the large offset, k*slope is
        # half a spacing. Rounding the base first can erase it in both gaps.
        slope = sign * 2.0**-35
        offset = sign * 2.0**23 if stress else 0.0
        rates = legacy.ring([(1.0, 1.0)] * (size + 1)).switch_rate_table.copy()
        logs, weights = np.zeros_like(rates), np.zeros_like(rates)
        if mode == "direction":
            logs[0, n] = ((0, offset), (-offset, 0))
        else:
            rates.fill(1.0)
            logs[0, n, 1] = -offset
        weights[0, n, 1] = (offset, slope)
        spec = make_spec(True, rates, logs, weights, table_mode=mode)
        errors = spec.verify(1)
        gap = k * slope
        draw = 0.5 + sign * 2.0**-33
        expected = int(D(draw) / (1 - D(draw)) < D(gap).exp())
        # Ordinary inputs must run. At extreme scale allow a safe refusal.
        row = dict(
            size=size,
            mode=mode,
            offset=offset,
            slope=slope,
            draw=draw,
            expected=expected,
            gap_kBT=gap,
            errors=errors,
            passed=stress and bool(errors),
        )
        if not errors:
            choices = [redraw(spec, n, k, 0, d, draw)[0] for d in (0, 1)]
            forced = [redraw(spec, n, k, 0, d, 0.1) for d in (0, 1)]
            row.update(
                choices=choices,
                forced=forced,
                passed=choices == [expected] * 2
                and all(c == 1 and abs(q - gap) <= 1e-10 for c, q in forced),
            )
        rows.append(row)
    return dict(
        n=n,
        k=k,
        total=len(rows),
        matched=sum(r["passed"] for r in rows),
        refused=sum(bool(r["errors"]) for r in rows),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


def precision_tables():
    """All stressed rows use the same reachable interior count (n=5,k=2)."""
    unit = math.log(2)
    large = 2.0**54
    for slope, a in product((0.0, 2.0**20), (0.0, 2.0**-35)):
        # Separate pair checks allow these logs. The cycle books -6a.
        yield "direction", True, 1, ((a, 0), (-2 * a, a)), (-2 * slope, slope)
    for slope, odds in product((0.0, large), (1, 2)):
        for coupled in (False, True):
            yield (
                "conformational",
                coupled,
                odds,
                ((0, 0), (0, math.log(odds))),
                (-2 * slope, slope),
            )
        if slope:
            # Move an offset between W and L without changing either coupled gap.
            yield (
                "conformational",
                True,
                odds,
                ((-slope, -slope), (0, math.log(odds))),
                (-3 * slope, slope),
            )
    for b, g in ((0.0, unit), (large, unit), (large, 0.0)):
        # Both gaps equal g regardless of the common offset. Even a wrong
        # shared gap gives zero cycle heat, so check a draw and a forced flip.
        yield "direction", True, 2 if g else 1, ((-g, -b), (b, g)), (-b, 0)
        yield "conformational", True, 1, ((-b, -b), (g, g)), (-b, 0)


def redraw_precision():
    rows = []
    n, k = 5, 2
    for mode, coupled, odds, log, weight in precision_tables():
        direction_mode = mode == "direction"
        rates = legacy.ring([(1.0, 1.0)] * (N + 1)).switch_rate_table.copy()
        if not direction_mode:
            rates.fill(1.0)
        rates[0, n, 0 if direction_mode else 1, 0] = odds
        logs = np.zeros_like(rates)
        weights = np.zeros_like(rates)
        logs[0, n], weights[0, n, 1] = log, weight
        spec = make_spec(coupled, rates, logs, weights, table_mode=mode)
        # Combine binary64 inputs as exact fractions before rounding once.
        a, b, c, d = (F(x) for pair in log for x in pair)
        w = F(weight[0]) + k * F(weight[1])
        gaps = (w + c - a, w + d - b) if coupled else (w, w)
        entry, exit_heat = (-a, -d) if direction_mode else (d - c, a - b)
        exact = gaps[0] + entry - gaps[1] + exit_heat
        invalid = abs(exact) > F(1e-10)
        errors = spec.verify(1)
        # Permit conservative refusal at extreme scales. Ordinary balanced
        # controls must run, and algebraically invalid inputs must be refused.
        extreme = max(map(abs, weight)) >= 2.0**20
        result = dict(
            mode=mode,
            coupled=coupled,
            odds=odds,
            log=log,
            weight=weight,
            gaps_kBT=list(map(float, gaps)),
            cycle_kBT=float(exact),
            errors=errors,
            invalid=invalid,
            passed=bool(errors) and (invalid or extreme),
        )
        if not errors:
            heat = [math.fsum(cycle(spec, n, k, rev)) for rev in (False, True)]
            forced = [redraw(spec, n, k, 0, bit, 0.1) for bit in (0, 1)]
            choices = [redraw(spec, n, k, 0, bit, 0.6)[0] for bit in (0, 1)]
            # u < sigmoid(g) iff u/(1-u) < exp(g).
            u = D(0.6)
            expect = [int(u / (1 - u) < (D(g.numerator) / g.denominator).exp()) for g in gaps]
            gap_ok = all(
                st == 1 and abs(q - float(g)) < 2e-14
                for (st, q), g in zip(forced, gaps, strict=True)
            )
            result.update(
                measured_cycles_kBT=heat,
                forced=forced,
                choices=choices,
                expected=expect,
                passed=not invalid
                and max(map(abs, heat)) <= 1e-10
                and gap_ok
                and choices == expect,
            )
        rows.append(result)
    return dict(
        total=len(rows),
        refused=sum(bool(r["errors"]) for r in rows),
        matched=sum(r["passed"] for r in rows),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


def uncoupled():
    rows = []
    for coupled, equal in product((True, False), repeat=2):
        spec = table(coupled, equal=equal, flat=True)
        errors = spec.verify(1)
        must_refuse = not coupled and not equal
        # The two coupled and equal-odds cases are controls. A blanket
        # refusal of uncoupled inputs also prevents a spurious passive cycle.
        ok = not coupled if errors else not must_refuse
        row = dict(coupled=coupled, equal_odds=equal, errors=errors, passed=ok)
        if not errors:
            backward = cycle(spec, 2, 1, True)
            forward = cycle(spec, 2, 1)
            row.update(
                edges_kBT=forward, total_kBT=math.fsum(forward), reverse_kBT=math.fsum(backward)
            )
            assert abs(math.fsum(forward + backward)) < 2e-14
            assert abs(math.fsum(forward) - (math.log(16) if must_refuse else 0.0)) < 2e-14
        rows.append(row)
    return dict(rows=rows, passed=all(row["passed"] for row in rows))


def limits():
    # The ordinary, overflow and zero-quotient controls live in the original driver.
    rows = legacy.limits()["rows"]
    for a, b in (
        (2.0**-511, 2.0**511),
        (2.0**-537, 2.0**537),
        (2.0**-537, 3.0 * 2.0**536),
        (2.0**-537, 2.0**538),
    ):
        for f, r in ((a, b), (b, a)):
            ref = float((D(f) / D(r)).ln())
            for mode, offset in product(
                ("mark", "jump"), (0.0, math.copysign(math.log(1.5), -ref))
            ):
                try:
                    errors = (
                        legacy.ring([(f, r)] * 2, offset=offset).verify(1)
                        if mode == "mark"
                        else legacy.jump_errors(f, r, offset)
                    )
                    actual = "refused" if errors else "accepted"
                except ValueError as exc:
                    actual = str(exc)
                expected = "refused" if offset else "accepted"
                rows.append(
                    dict(
                        pair=mode,
                        f=f,
                        r=r,
                        offset=offset,
                        log_ratio=ref,
                        expected=expected,
                        actual=actual,
                        passed=actual == expected,
                    )
                )
    return dict(
        cases=len(rows),
        failures=[row for row in rows if not row["passed"]],
        passed=all(row["passed"] for row in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--limits", action="store_true", help="Test rate verifiers including subnormal quotients"
    )
    mode.add_argument("--uncoupled", action="store_true", help="Check the uncoupled passive cycle")
    mode.add_argument(
        "--offsets", action="store_true", help="Check common shifts at interior bound counts"
    )
    mode.add_argument(
        "--direction", action="store_true", help="Test direction-mode cycles and closure limits"
    )
    mode.add_argument(
        "--redraw-precision",
        action="store_true",
        help="Check interior cycles and common redraw errors",
    )
    mode.add_argument(
        "--large-rings", action="store_true", help="Check redraws at 64, 65 and 129 sites"
    )
    args = parser.parse_args()
    if not args.limits and not hasattr(hooks, "SwitchTableMode"):
        parser.error("This replay needs the conformational switch tables from Stage 4")
    with localcontext() as ctx:
        ctx.prec = 70
        if args.limits:
            report = limits()
        elif args.large_rings:
            report = large_rings()
        elif args.redraw_precision:
            report = redraw_precision()
        elif args.direction:
            report = direction()
        elif args.uncoupled:
            report = uncoupled()
        elif args.offsets:
            report = offsets()
        else:
            report = ordinary()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not report["passed"]))
