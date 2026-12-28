"""Independent CPU checks for the continuous periodic cube-contact solver."""

import argparse
import json
import math
from fractions import Fraction
from functools import cache
from itertools import pairwise, product

import numpy as np
from scipy.integrate import quad

from cells.execution.cuda_fused import periodic_contact as pc

if __package__:
    from .periodic_short_lag import refusal_minimum
else:
    from periodic_short_lag import refusal_minimum

MODES = ("shared", "focal_self", "focal_matched")
ATOL = 1e-14  # µM, the design's absolute zero-mode tolerance


def spec(mode, background=20.0, n=1, lengths=(1, 1, 1), width=0.5, *, k_max=2):
    return pc.PeriodicCubeContactSpec.create(
        box_lengths_um=lengths,
        cube_side_um=width,
        diffusivity_um2_s=1.0,
        dt_s=0.02,
        background_conc_uM=background,
        n_bodies=n,
        mode=mode,
        k_max=k_max,
    )


def axis(d, length, w, sigma):
    # If Z is normal with mean d+jL and SD sigma, each image contributes
    # E[max(0,w-|Z|)]/w². Integrate the two linear pieces using the
    # probability and first moment of a truncated normal.
    terms = []
    for j in range(-3, 4):  # for this fixture, first omitted image is > 11 SD away
        mu = d + j * length
        if abs(mu) > w + 11 * sigma:
            continue
        a, b, c = (-w - mu) / sigma, -mu / sigma, (w - mu) / sigma
        fa, fb, fc = (math.erf(t / math.sqrt(2)) * 0.5 for t in (a, b, c))
        da, db, dc = (math.exp(-0.5 * t * t) / math.sqrt(2 * math.pi) for t in (a, b, c))
        terms.append(w * (fc - fa) + mu * (2 * fb - fa - fc) + sigma * (da - 2 * db + dc))
    return math.fsum(terms) / w**2


@cache
def short(lengths, width, d, dt_d, lag):
    def integrand(u):
        t = u * u
        weight = 1 - abs(t - lag)
        sigma = math.sqrt(2 * dt_d) * u
        return (
            2
            * u
            * weight
            * math.prod(
                axis(delta, length, width, sigma) for delta, length in zip(d, lengths, strict=True)
            )
        )

    return quad(integrand, 0, math.sqrt(lag + 1), points=[1.0], epsabs=2e-11, epsrel=2e-12)[0]


@cache
def delayed(lengths, width, d, dt_d, lag):
    # Sum whole frequency groups from displacements. The engine projects
    # individual sine and cosine coordinates and evolves two state arrays.
    values = []
    for indices in product(range(3), repeat=3):  # k_max=2
        weight = 1.0
        exponent = 0.0
        for i, length, delta in zip(indices, lengths, d, strict=True):
            k = 2 * math.pi * i / length
            z = k * width / 2
            weight *= (2 * (math.sin(z) / z) ** 2 * math.cos(k * delta) if i else 1) / length
            exponent += dt_d * k**2
        carry = -math.expm1(-exponent) / exponent if exponent else 1.0
        values.append(weight * carry**2 * math.exp(-(lag - 1) * exponent))
    return math.fsum(values)


def reference(s, pos, q, totals, t, i):
    terms = []
    lengths = tuple(s.box_lengths_um)
    for lag in range(t + 1) if t else ():
        r = t - lag
        # The lag-zero predictor reuses last withdrawals at current positions.
        for j in range(s.n_bodies) if s.mode == "shared" else (i,):
            d = tuple(
                abs(math.remainder(x - y, length))
                for x, y, length in zip(pos[t, i], pos[r, j], lengths, strict=True)
            )
            fun = short if lag < 2 else delayed
            g = fun(lengths, s.cube_side_um, d, s.diffusivity_um2_s * s.dt_s, lag)
            terms.append(g * q[min(t - 1, r), j])
        if s.mode == "focal_matched":
            m = min(t - 1, r)
            terms.append((totals[m] - q[m, i]) * (0.5 if not lag else 1) / math.prod(lengths))
    return s.background_conc_uM - math.fsum(terms)


def ordinary():
    lengths = (1.0, 1.25, 1.5)
    pos = (
        np.array(
            [
                [[15, 0, 0], [1, 1, 0]],
                [[0, 1, 1], [2, 0, 0]],
                [[1, 0, 0], [3, 1, 0]],
                [[2, 1, 1], [4, 0, 0]],
                [[3, 0, 0], [5, 1, 0]],
            ]
        )
        / 16
    )
    q = np.array([[4, 2], [3, 5], [0, 0], [7, 2], [2, 6]]) / 128
    peer = np.array([7, 6, 0, 10, 4]) / 128
    rows = []
    for mode, explicit in [(m, False) for m in MODES] + [("focal_matched", True)]:
        s = spec(mode, n=2, lengths=lengths, width=0.25)
        totals = peer if explicit else q.sum(axis=1)
        ref = np.array([[reference(s, pos, q, totals, t, i) for i in range(2)] for t in range(5)])
        z, shifted, resumed = (pc.PeriodicCubeContactCpu(s) for _ in range(3))
        history, trans = [], []
        for t in range(5):
            mt = float(totals[t]) if explicit else None
            history.append(z.step(pos[t], q[t], matched_totals=mt))
            other = pos[t] + [0.25, -0.125, 0.5] + [[1, 0, -1.5], [-1, 1.25, 0]]
            trans.append(shifted.step(other, q[t], matched_totals=mt))
            if t == 1:
                resumed.import_state(z.export_state())
            if t > 1:
                assert np.array_equal(history[t], resumed.step(pos[t], q[t], matched_totals=mt))
        assert np.array_equal(resumed.export_spectrum(), z.export_spectrum())
        offer_error = float(np.max(np.abs(ref - history)))
        shift_error = float(np.max(np.abs(np.subtract(history, trans))))
        kwargs = dict(
            mean_deficit_uM=z.mean_deficit_uM(),
            withdrawals_history=q,
            offered_history=history,
            matched_totals_history=totals if explicit else None,
            sample_positions_um=pos,
        )
        f = z.export_spectrum()
        audit = pc.audit_periodic_contact_conservation(s, spectrum=f, **kwargs)
        bad = f.copy()
        bad.flat[0] += 1e-6
        detected = not pc.audit_periodic_contact_conservation(s, spectrum=bad, **kwargs).ok
        passed = audit.ok and detected and offer_error < 2e-10 and shift_error < 2e-12
        rows.append(
            dict(
                mode=mode,
                explicit=explicit,
                offers=int(ref.size),
                offer_error_uM=offer_error,
                translation_error_uM=shift_error,
                mass_error_uM=audit.max_mass_residual_uM,
                kernel_asymmetry=audit.max_kernel_asymmetry,
                detected=detected,
                passed=passed,
            )
        )
    return rows


def audit_zero(s, f, meter, kwargs, v, total):
    candidate = f.copy()
    candidate[..., 0, 0, 0] = v
    return pc.audit_periodic_contact_conservation(
        s, spectrum=candidate, mean_deficit_uM=np.full_like(meter, total), **kwargs
    )


def mass():
    rows = []
    for mode in MODES:
        for name, history in (
            ("short", [0.1] * 10),
            ("long", [0.1] * 100),
            ("signed", [512.0, 2.0**-45, -512.0]),
            ("positive", [128.0, 2.0**-46, 2.0**-46]),
        ):
            s = spec(mode, 6000.0 if name in ("positive", "signed") else 20.0)
            z = pc.PeriodicCubeContactCpu(s)
            offers = [z.step(np.zeros((1, 3)), [q]) for q in history]
            f = z.export_spectrum()
            meter = z.mean_deficit_uM()
            observed = f[..., 0, 0, 0].item()  # unit volume
            expected = math.fsum(history)
            kwargs = dict(withdrawals_history=np.array(history)[:, None], offered_history=offers)

            actual = audit_zero(s, f, meter, kwargs, observed, meter.item())
            corrected = audit_zero(s, f, meter, kwargs, expected, expected)
            shifted = audit_zero(s, f, meter, kwargs, expected + 2**-42, expected)
            right = abs(observed - expected) <= ATOL and abs(meter.item() - expected) <= ATOL
            rows.append(
                dict(
                    mode=mode,
                    case=name,
                    expected_uM=expected,
                    zero_uM=observed,
                    meter_uM=meter.item(),
                    min_offer_uM=float(np.min(offers)),
                    audit_ok=actual.ok,
                    mass_residual_uM=actual.max_mass_residual_uM,
                    reference_ok=corrected.ok,
                    planted_error_rejected=not shifted.ok,
                    within_bound=right,
                    passed=right and actual.ok and corrected.ok and not shifted.ok,
                )
            )
    return rows


def export_spacing():
    # Bracket the exact coefficient q/sqrt(V) without trusting a floating
    # sqrt. It lies below the midpoint, so lo is the unique nearest word.
    vol, q, tol = Fraction(5, 4), 300, Fraction(1, 10**14)
    target = q / vol
    lo = Fraction(4720478864176477, 2**44)
    hi = lo + Fraction(1, 2**44)
    assert target == 240 and Fraction(math.nextafter(float(lo), math.inf)) == hi
    assert lo**2 < vol * (target - tol) ** 2 < q**2 / vol < ((lo + hi) / 2) ** 2
    assert vol * (target + tol) ** 2 < hi**2
    rows = []
    for mode in MODES:
        s = spec(mode, 6000.0, lengths=(1.0, 1.0, float(vol)))
        z = pc.PeriodicCubeContactCpu(s)
        pos = np.zeros((1, 3))
        offer = z.step(pos, [float(q)])
        f = z.export_spectrum()
        measured = f[..., 0, 0, 0].item()
        meter = z.mean_deficit_uM()
        kwargs = dict(withdrawals_history=[[float(q)]], offered_history=[offer])
        actual = audit_zero(s, f, meter, kwargs, measured, meter.item())
        adjacent = audit_zero(s, f, meter, kwargs, float(hi), float(target))
        bad_mode = audit_zero(s, f, meter, kwargs, float(lo) + 1e-6, float(target))
        bad_meter = audit_zero(s, f, meter, kwargs, float(lo), float(target) + 1e-6)
        rows.append(
            dict(
                mode=mode,
                expected_uM=float(target),
                meter_uM=meter.item(),
                nearest_mode=float(lo),
                exported=measured,
                adjacent_above=float(hi),
                next_offer_uM=z.offer(pos).item(),
                audit_ok=actual.ok,
                adjacent_ok=adjacent.ok,
                mass_residual_uM=actual.max_mass_residual_uM,
                planted_mode_rejected=not bad_mode.ok,
                planted_meter_rejected=not bad_meter.ok,
                passed=measured == float(lo)
                and meter.item() == float(target)
                and actual.ok
                and not bad_mode.ok
                and not bad_meter.ok,
            )
        )
    return rows


def initial_balance():
    # In the unit box both the coefficient and mean equal the inventory.
    # Subtotal rounding loses a quarter step or a half step just above -512.
    # A full spacing is a positive control for the same audit path.
    rows = []
    pos = np.zeros((1, 3))
    for mode, explicit in [(m, False) for m in MODES] + [("focal_matched", True)]:
        for exponent in (-46, -45, -44):
            s = spec(mode, 6000.0)
            z = pc.PeriodicCubeContactCpu(s)
            initial = np.zeros(s.spectrum_shape)
            initial[..., 0, 0, 0] = 512.0
            z.import_spectrum(initial)
            history = [-512.0, 2.0**exponent]
            # In the explicit matched case only peers contribute.
            q = np.zeros((2, 1)) if explicit else np.array(history)[:, None]
            offers = [
                z.step(pos, own, matched_totals=total if explicit else None)
                for own, total in zip(q, history, strict=True)
            ]
            exact = sum(map(Fraction, history), Fraction(512))
            expected = float(exact)
            assert Fraction(expected) == exact and expected > ATOL
            f = z.export_spectrum()
            mode0 = f[..., 0, 0, 0].item()
            meter = z.mean_deficit_uM()
            kwargs = dict(
                withdrawals_history=q,
                matched_totals_history=history if explicit else None,
                initial_spectrum=initial,
                offered_history=offers,
            )
            actual = audit_zero(s, f, meter, kwargs, mode0, meter.item())
            planted = audit_zero(s, f, meter, kwargs, 0.0, 0.0)
            rows.append(
                dict(
                    mode=mode,
                    explicit_peers=explicit,
                    expected_uM=expected,
                    meter_uM=meter.item(),
                    zero_uM=mode0,
                    min_offer_uM=float(np.min(offers)),
                    audit_ok=actual.ok,
                    planted_zero_rejected=not planted.ok,
                    passed=mode0 == meter.item() == expected and actual.ok and not planted.ok,
                )
            )
    return rows


def meter_spacing():
    # A compensated internal inventory can still have a one-word readout.
    # Check that rounding only the final reference permits the nearest word.
    rows = []
    for mode in MODES:
        for vol, history in ((Fraction(9, 8), [300.0]), (Fraction(1), [512.0, 2.0**-45])):
            s = spec(mode, 6000.0, lengths=(1.0, 1.0, float(vol)))
            z = pc.PeriodicCubeContactCpu(s)
            offers = [z.step(np.zeros((1, 3)), [q]) for q in history]
            f = z.export_spectrum()
            meter = z.mean_deficit_uM()
            mode0 = f[..., 0, 0, 0].item()
            exact = sum(map(Fraction, history)) / vol
            nearest = float(exact)
            error = abs(Fraction(nearest) - exact)
            assert error > Fraction(1, 10**14)
            for towards in (-math.inf, math.inf):
                assert error < abs(Fraction(math.nextafter(nearest, towards)) - exact)
            kwargs = dict(withdrawals_history=np.array(history)[:, None], offered_history=offers)
            actual = audit_zero(s, f, meter, kwargs, mode0, meter.item())
            planted = audit_zero(s, f, meter, kwargs, mode0, nearest + 1e-6)
            rows.append(
                dict(
                    mode=mode,
                    volume_um3=float(vol),
                    exact_uM=str(exact),
                    nearest_uM=nearest,
                    unavoidable_error_uM=float(error),
                    meter_uM=meter.item(),
                    audit_ok=actual.ok,
                    planted_meter_rejected=not planted.ok,
                    passed=meter.item() == nearest and actual.ok and not planted.ok,
                )
            )
    return rows


def meter_midpoint():
    # Compare against the exact rational result rounded once, ties to even.
    # Keep the excess over the nearest error separate from the word mismatch.
    b = 32.0 + 9 * 2.0**-47
    half = 2.0**-44
    histories = (
        ("exact", 1.0, [256.0, 256.0]),
        ("unit_tie", 1.0, [512.0, half]),
        ("unit_above", 1.0, [512.0, half, 2.0**-97]),
        ("unit_resolved", 1.0, [512.0, half, 2.0**-96]),
        ("box_below", 1.125, [544.0, math.nextafter(b, 0.0)]),
        ("box_tie", 1.125, [544.0, b]),
        ("box_above", 1.125, [544.0, math.nextafter(b, math.inf)]),
    )
    mid = Fraction(512) + Fraction(half)
    lower, upper = 512.0, math.nextafter(512.0, math.inf)
    assert Fraction(lower) + Fraction(upper) == 2 * mid
    rows = []
    for mode, (name, vol, values) in product(MODES, histories):
        s = spec(mode, 6000.0, lengths=(1.0, 1.0, vol))
        exact = sum(map(Fraction, values)) / Fraction(vol)
        assert lower <= exact <= upper
        nearest = lower if exact <= mid else upper
        assert float(exact) == nearest
        for order, history in (("forward", values), ("reverse", values[::-1])):
            z = pc.PeriodicCubeContactCpu(s)
            offers = [z.step(np.zeros((1, 3)), [q]) for q in history]
            f = z.export_spectrum()
            meter = z.mean_deficit_uM()
            mode0 = f[..., 0, 0, 0].item()
            kwargs = dict(withdrawals_history=np.array(history)[:, None], offered_history=offers)
            actual = audit_zero(s, f, meter, kwargs, mode0, meter.item())
            control = audit_zero(s, f, meter, kwargs, mode0, nearest)
            # At an exactly representable mean, even one extra ULP is detectable.
            bad = upper if exact == lower else nearest + 1e-6
            planted = audit_zero(s, f, meter, kwargs, mode0, bad)
            excess = abs(exact - Fraction(meter.item())) - abs(exact - Fraction(nearest))
            saved = cumulative(z) / Fraction(vol)
            rows.append(
                dict(
                    mode=mode,
                    case=name,
                    order=order,
                    volume_um3=vol,
                    withdrawals_zmol=history,
                    exact_uM=str(exact),
                    from_midpoint_uM=str(exact - mid),
                    nearest_even_uM=nearest,
                    meter_uM=meter.item(),
                    excess_error_uM=str(excess),
                    stored_error_uM=str(saved - exact),
                    within_inventory_bound=abs(saved - exact) <= Fraction(1, 10**14),
                    audit_ok=actual.ok,
                    reference_ok=control.ok,
                    planted_meter_rejected=not planted.ok,
                    passed=meter.item() == nearest and actual.ok and control.ok and not planted.ok,
                )
            )
    return rows


def cumulative(z):
    # Single body, measured in zmol. In matched mode its peer term vanishes
    # for our implicit totals. Sum the words exactly before any conversion.
    state = z.export_state()
    assert state["incoming"].item() == state["incoming_err"].item() == 0
    total = Fraction(state["cum_uptake"].item()) + Fraction(state["cum_err"].item())
    # Earlier checkpoints have two words. A three-word export carries a
    # second residual for both the cumulative and incoming amounts.
    assert ("cum_err2" in state) == ("incoming_err2" in state)
    if "cum_err2" in state:
        assert state["incoming_err2"].item() == 0
        total += Fraction(state["cum_err2"].item())
    return total


def single_history(s, history):
    z = pc.PeriodicCubeContactCpu(s)
    pos = np.zeros((1, 3))
    offers = [z.step(pos, [q]) for q in history]
    kwargs = dict(withdrawals_history=np.array(history)[:, None], offered_history=offers)
    return z.export_spectrum(), z.mean_deficit_uM(), kwargs, cumulative(z)


def inventory():
    """Judge stored amounts separately from the engine's reported-word audit."""
    rows = []
    delta, tol = 2.0**-45, Fraction(1, 10**14)
    for mode, k, large in product(MODES, (0, 2), (False, True)):
        s = spec(mode, 2.0**67 if large else 6000.0, k_max=k)
        prefix = [2.0**62, 256.0] if large else [512.0]
        histories = [("control", [*prefix, 0.0]), ("extra", [*prefix, delta])]
        if large:
            histories.append(("reordered", [prefix[0], delta, prefix[1]]))
        ref, baseline, base_inputs, stored0 = single_history(s, histories[0][1])
        for name, history in histories:
            f, meter, inputs, stored = single_history(s, history)
            expected = sum(map(Fraction, history))
            actual = pc.audit_periodic_contact_conservation(
                s, spectrum=f, mean_deficit_uM=meter, **inputs
            )
            # Swap the entire audit history with that of the reference run.
            # Identical public readouts cannot distinguish these two histories.
            crossed = pc.audit_periodic_contact_conservation(
                s, spectrum=ref, mean_deficit_uM=baseline, **inputs
            )
            same = (
                f.tobytes() == ref.tobytes()
                and meter.tobytes() == baseline.tobytes()
                and np.array_equal(inputs["offered_history"], base_inputs["offered_history"])
            )
            rows.append(
                dict(
                    mode=mode,
                    k_max=k,
                    extreme=large,
                    case=name,
                    withdrawals_zmol=history,
                    exact_uM=str(expected),
                    stored_uM=str(stored),
                    stored_error_uM=str(stored - expected),
                    meter_uM=meter.item(),
                    audit_ok=actual.ok,
                    same_readouts=same,
                    audit_with_control_readouts_ok=crossed.ok,
                    control_inventory_fits=abs(stored0 - expected) <= tol,
                    passed=abs(stored - expected) <= tol,
                )
            )
    return rows


def nearest_meter(volume, initial, history, lower):
    """Select between adjacent meter words bracketing (initial*sqrt(V) + sum(q))/V."""
    v, a = Fraction(volume), Fraction(initial)
    q = sum(map(Fraction, history))
    assert v > 0

    def compare(boundary):
        # PeriodicContact.meter_cut. Signed squares retain the order on both
        # sides of zero and eliminate sqrt(V) without approximating it.
        d = boundary * v - q
        return a * abs(a) * v - d * abs(d)

    upper = math.nextafter(lower, math.inf)
    lo, hi = Fraction(lower), Fraction(upper)
    assert compare(lo) >= 0 and compare(hi) <= 0
    side = compare((lo + hi) / 2)
    if side:
        return upper if side > 0 else lower
    index = lo / (hi - lo)
    assert index.denominator == 1
    return lower if index.numerator % 2 == 0 else upper


def initial_boundary():
    """Check the audit of a nonzero initial spectrum in a box of volume 5/4."""
    rows = []
    # q0/V is an exact midpoint. Add a*sqrt(V) via the initial spectrum
    # and subtract a*factor in the history. The two factors straddle sqrt(V).
    cases = [(0.0, 1.0)]
    cases.extend(product((2.0**-44, -(2.0**-44), 2.0**-224, -(2.0**-224)), (1.0, 1.25)))
    for mode, parity, (a, factor) in product(MODES, (0, 1), cases):
        lower = 512.0 + parity * 2.0**-43
        upper = math.nextafter(lower, math.inf)
        history = [640.0, (2 * parity + 1) * 5 * 2.0**-46, -a * factor]
        nearest = nearest_meter(1.25, a, history, lower)
        if a == 0:
            assert nearest == (upper if parity else lower)
        else:
            assert (nearest == upper) == ((a > 0) == (factor == 1.0))
        s = spec(mode, 6000.0, lengths=(1.0, 1.0, 1.25))
        z = pc.PeriodicCubeContactCpu(s)
        initial = np.zeros(s.spectrum_shape)
        initial[..., 0, 0, 0] = a
        z.import_spectrum(initial)
        offers = [z.step(np.zeros((1, 3)), [q]) for q in history]
        inputs = dict(
            withdrawals_history=np.array(history)[:, None],
            offered_history=offers,
            initial_spectrum=initial,
        )
        f, meter = z.export_spectrum(), z.mean_deficit_uM()
        zero = f[..., 0, 0, 0].item()
        other = lower if nearest == upper else upper
        correct = audit_zero(s, f, meter, inputs, zero, nearest)
        wrong = audit_zero(s, f, meter, inputs, zero, other)
        rows.append(
            dict(
                mode=mode,
                lower_parity=parity,
                initial_coefficient=a,
                factor=factor,
                withdrawals_zmol=history,
                nearest_uM=nearest,
                other_uM=other,
                actual_meter_uM=meter.item(),
                nearest_ok=correct.ok,
                other_ok=wrong.ok,
                passed=correct.ok and not wrong.ok,
            )
        )
    return rows


def meter_reference():
    """Test the audit just above a binary midpoint, using exact sums as the reference."""
    rows = []
    half = Fraction(1, 2**44)
    for mode, power, reverse in product(MODES, (96, 97, 220, 223, 224, 225, 250), (False, True)):
        history = [512.0, float(half), 2.0**-power]
        if reverse:
            history.reverse()
        s = spec(mode, 6000.0)
        f, meter, inputs, _ = single_history(s, history)
        exact = sum(map(Fraction, history))
        # Strictly above the midpoint. Do not use a finite-precision decimal
        # sum or the meter itself as the judge for which neighbor is closer.
        upper = math.nextafter(512.0, math.inf)
        assert Fraction(512) + half < exact < Fraction(upper)
        assert float(exact) == upper and upper - 512.0 > ATOL
        assert nearest_meter(1, 0, history, 512.0) == upper
        mode0 = f[..., 0, 0, 0].item()
        nearest = audit_zero(s, f, meter, inputs, mode0, upper)
        lower = audit_zero(s, f, meter, inputs, mode0, 512.0)
        rows.append(
            dict(
                mode=mode,
                order="reverse" if reverse else "forward",
                excess_power=power,
                withdrawals_zmol=history,
                actual_meter_uM=meter.item(),
                exact_uM=str(exact),
                nearest_uM=upper,
                nearest_ok=nearest.ok,
                lower_ok=lower.ok,
                passed=nearest.ok and not lower.ok,
            )
        )
    return rows


def restart():
    rows = []
    for mode in MODES:
        s = spec(mode, 5.0)
        z, f, full = (pc.PeriodicCubeContactCpu(s) for _ in range(3))
        pos = np.zeros((1, 3))
        mt = mode == "focal_matched"
        z.step(pos, [0.1], matched_totals=0.2 if mt else None)
        z.step(pos, [0.0], matched_totals=0.0 if mt else None)
        f.import_spectrum(z.export_spectrum())
        assert np.array_equal(z.export_spectrum(), f.export_spectrum())
        full.import_state(z.export_state())
        a, b, c = [u.step(pos, [0.1], matched_totals=0.5 if mt else None) for u in (z, f, full)]
        assert np.array_equal(a, c) and np.array_equal(z.export_spectrum(), full.export_spectrum())
        rows.append(
            dict(
                mode=mode,
                identical_offer=np.array_equal(a, b),
                uninterrupted=z.export_spectrum()[..., 0, 0, 0].item(),
                resumed=f.export_spectrum()[..., 0, 0, 0].item(),
                passed=np.array_equal(a, b)
                and np.array_equal(z.export_spectrum(), f.export_spectrum()),
            )
        )
    return rows


def meter_output():
    """Score the emitted word on the same histories as the two audit tests."""
    rows = []
    for source, run in (
        ("meter-reference", meter_reference),
        ("initial-boundary", initial_boundary),
    ):
        for r in run():
            rows.append(
                {
                    **r,
                    "source": source,
                    "audit_ok": r["passed"],
                    "passed": r["actual_meter_uM"] == r["nearest_uM"],
                }
            )
    return rows


def peer_sign():
    """No local uptake. The entire third offer is a uniform peer correction."""
    rows = []
    pos = np.zeros((1, 3))
    for volume, k_max in product((1.0, 1.5), (0, 2)):
        if volume == 1:
            bg, first, tick, last = 0.75 + 2.0**-53, 0.375, 2.0**-54, 0.25 + 2.0**-53
            offsets = (0, 1, 2)
        else:
            bg, first, tick, last = 5 / 12, 0.25, 2.0**-55, 0.25 + 2.0**-54
            offsets = (-2, 0, 1, 2, 3, 8)
        s = spec("focal_matched", bg, lengths=(1.0, 1.0, volume), k_max=k_max)
        for k in offsets:
            peers = [first - k * tick, last]
            total = sum(map(Fraction, peers))
            exact = Fraction(bg) - (total + Fraction(last) / 2) / Fraction(volume)
            z, resumed = pc.PeriodicCubeContactCpu(s), pc.PeriodicCubeContactCpu(s)
            offers = [z.step(pos, [0.0], matched_totals=q) for q in peers]
            checkpoint = z.export_state()
            words = [
                checkpoint[key].item()
                for key in ("incoming", "incoming_err", "incoming_err2")
                if key in checkpoint
            ]
            assert checkpoint["prior_u"].item() == last
            resumed.import_state(checkpoint)
            observed = []
            for engine in (z, resumed):
                try:
                    value = engine.step(pos, [0.0], matched_totals=0.0).item()
                    assert math.isfinite(value) and value > 0 and engine.step_index == 3
                except pc.PeriodicContactError as exc:
                    refusal_minimum(exc, pc.decode_pcc_error(-20))
                    assert engine.step_index == 2
                    value = None
                observed.append(value)
            if observed[0] is not None:
                offers.append(np.array([observed[0]]))
                peers.append(0.0)
            report = pc.audit_periodic_contact_conservation(
                s,
                spectrum=z.export_spectrum(),
                mean_deficit_uM=z.mean_deficit_uM(),
                withdrawals_history=np.zeros((len(peers), 1)),
                offered_history=offers,
                matched_totals_history=np.array(peers),
            )
            saved_ok = sum(map(Fraction, words)) == total
            sign_ok = (observed[0] is not None) == (exact > 0)
            rows.append(
                dict(
                    volume_um3=volume,
                    k_max=k_max,
                    k=k,
                    background_uM=bg,
                    first_two_peer_totals_zmol=peers[:2],
                    incoming_words_zmol=words,
                    exact_offer_uM=str(exact),
                    direct_uM=observed[0],
                    restored_uM=observed[1],
                    inventory_exact=saved_ok,
                    sign_ok=sign_ok,
                    audit_ok=report.ok,
                    passed=sign_ok and saved_ok and report.ok and observed[0] == observed[1],
                )
            )
    return rows


def peer_order():
    """Increasing earlier peer withdrawal cannot turn a refusal into an acceptance."""
    base = float.fromhex("0x1.140188de98f12p-1")
    tick = 2.0**-56
    first = 0.125 - 2 * tick
    rows = []
    for n, offset in product((1, 2), (-(2.0**-20), 0.0, 2.0**-20)):
        # One focal body with explicit totals, then the same peers represented
        # by an actual second body. The first body's local history stays fixed.
        s = spec("focal_matched", background=base + offset, n=n, width=0.875, k_max=0)
        pos = np.array([[0.0] * 3, [0.375] * 3])[:n]
        records = []
        for h in (0.0, tick, 2 * tick, 4 * tick):
            assert Fraction(first + h) == Fraction(first) + Fraction(h)
            z = pc.PeriodicCubeContactCpu(s)
            for own, peer in ((first, h), (0.25, 0.0)):
                if n == 1:
                    z.step(pos, [own], matched_totals=own + peer)
                else:
                    z.step(pos, [own, peer])
            checkpoint = z.export_state()
            assert checkpoint["incoming"].flat[0] == h
            assert checkpoint["prior_u"].flat[0] == 0.0
            resumed = pc.PeriodicCubeContactCpu(s)
            resumed.import_state(checkpoint)
            offers = []
            for engine in (z, resumed):
                try:
                    offered = engine.step(pos, np.zeros(n), matched_totals=0.0 if n == 1 else None)
                    assert engine.step_index == 3 and np.all(np.isfinite(offered) & (offered > 0))
                    value = float(offered[0])
                except pc.PeriodicContactError as exc:
                    refusal_minimum(exc, pc.decode_pcc_error(-20))
                    assert engine.step_index == 2
                    value = None
                offers.append(value)
            records.append(dict(peer_zmol=h, direct_uM=offers[0], restored_uM=offers[1]))
        direct = [r["direct_uM"] for r in records]
        # The two shifted backgrounds prevent a blanket refusal or acceptance
        # from passing. The middle series needs no fitted lag or absolute zero.
        controls = offset == 0 or all((v is not None) == (offset > 0) for v in direct)
        ordered = all(b is None or (a is not None and b <= a) for a, b in pairwise(direct))
        same = all(r["direct_uM"] == r["restored_uM"] for r in records)
        rows.append(
            dict(
                bodies=n,
                background_uM=s.background_conc_uM,
                first_zmol=first,
                history=records,
                ordered=ordered,
                controls=controls,
                restart=same,
                passed=ordered and controls and same,
            )
        )
    return rows


def inventory_return():
    """Reveal a small signed amount by returning the two larger withdrawals."""
    rows = []
    pos = np.zeros((1, 3))
    for mode, k_max, sign, early in product(MODES, (0, 2), (1, -1), (True, False)):
        s = spec(mode, 2.0**67, k_max=k_max)
        big, middle, tiny = sign * 2.0**62, sign * 256.0, sign * 2.0**-45
        history = [
            big,
            middle,
            tiny if early else 0.0,
            0.0,
            -big,
            -middle,
            0.0 if early else tiny,
            0.0,
        ]
        z, resumed = pc.PeriodicCubeContactCpu(s), pc.PeriodicCubeContactCpu(s)
        offers = [z.step(pos, [q]) for q in history[:4]]
        state = z.export_state()
        assert state["recent"][..., 0, 0, 0].item() == state["recent_err"].item() == 0
        prefix = sum(map(Fraction, history[:4]))
        saved = cumulative(z)
        spectral = Fraction(state["delayed"][..., 0, 0, 0].item()) + Fraction(
            state["delayed_err"].item()
        )
        resumed.import_state(state)
        for q in history[4:]:
            offers.append(z.step(pos, [q]))
            np.testing.assert_array_equal(resumed.step(pos, [q]), offers[-1])
        f, meter, stored = z.export_spectrum(), z.mean_deficit_uM(), cumulative(z)
        np.testing.assert_array_equal(resumed.export_spectrum(), f)
        np.testing.assert_array_equal(resumed.mean_deficit_uM(), meter)
        assert cumulative(resumed) == stored
        expected = sum(map(Fraction, history))
        assert expected == Fraction(tiny)
        actual = f[..., 0, 0, 0].item()
        kwargs = dict(withdrawals_history=np.array(history)[:, None], offered_history=offers)
        report = audit_zero(s, f, meter, kwargs, actual, meter.item())
        restored_zero = audit_zero(s, f, meter, kwargs, tiny, meter.item())
        rows.append(
            dict(
                mode=mode,
                k_max=k_max,
                early=early,
                withdrawals_zmol=history,
                prefix_inventory_error_zmol=str(saved - prefix),
                prefix_delayed_pair_error_zmol=str(spectral - prefix),
                expected_uM=tiny,
                meter_uM=meter.item(),
                exported_zero_uM=actual,
                final_inventory_error_zmol=str(stored - expected),
                audit_ok=report.ok,
                corrected_zero_audit_ok=restored_zero.ok,
                passed=saved == prefix
                and stored == expected
                and meter.item() == tiny
                and abs(actual - tiny) <= ATOL
                and report.ok
                and restored_zero.ok,
            )
        )
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--mass", action="store_true", help="Check the zero mode and the audit separately"
    )
    group.add_argument(
        "--restart", action="store_true", help="Check the scope of spectrum-only restart"
    )
    group.add_argument(
        "--export", action="store_true", help="Check the audit on a correctly rounded zero mode"
    )
    group.add_argument(
        "--initial",
        action="store_true",
        help="Cancel an initial inventory against signed withdrawals",
    )
    group.add_argument(
        "--meter",
        action="store_true",
        help="Check the nearest meter reading against an exact inventory",
    )
    group.add_argument(
        "--inventory",
        action="store_true",
        help="Compare the exact sum of all saved uptake words with the history in a unit cube",
    )
    group.add_argument(
        "--meter-reference",
        action="store_true",
        help="Check the audit against the two adjacent meter words near a midpoint",
    )
    group.add_argument(
        "--initial-boundary",
        action="store_true",
        help="Check both midpoint parities with signed initial coefficients at volume 5/4",
    )
    group.add_argument(
        "--midpoint",
        action="store_true",
        help="Check rounding to nearest even at a meter midpoint and on either side",
    )
    group.add_argument(
        "--peer-sign", action="store_true", help="Decide the sign of a peer-only offer at depletion"
    )
    group.add_argument(
        "--peer-order",
        action="store_true",
        help="Compare zero and positive peer withdrawals with local uptake",
    )
    group.add_argument(
        "--inventory-return", action="store_true", help="Return the two largest signed withdrawals"
    )
    group.add_argument(
        "--meter-output",
        action="store_true",
        help="Check the meter itself on the meter-reference and initial-boundary histories",
    )
    args = parser.parse_args()
    if args.mass:
        rows = mass()
    elif args.restart:
        rows = restart()
    elif args.export:
        rows = export_spacing()
    elif args.initial:
        rows = initial_balance()
    elif args.meter:
        rows = meter_spacing()
    elif args.midpoint:
        rows = meter_midpoint()
    elif args.inventory:
        rows = inventory()
    elif args.meter_reference:
        rows = meter_reference()
    elif args.initial_boundary:
        rows = initial_boundary()
    elif args.peer_sign:
        rows = peer_sign()
    elif args.peer_order:
        rows = peer_order()
    elif args.inventory_return:
        rows = inventory_return()
    elif args.meter_output:
        rows = meter_output()
    else:
        rows = ordinary()
    passed = all(row["passed"] for row in rows)
    print(json.dumps(dict(rows=rows, passed=passed), indent=2, allow_nan=False))
    raise SystemExit(int(not passed))
