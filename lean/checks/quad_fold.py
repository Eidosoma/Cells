"""FR-89. Check the four-word sum, truncation guard and cancellation after a team offset."""

import argparse
import itertools
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction as F
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from saturable_reaction import bind, fx, route

from cells.operators import species_reactions as sr


def bind_team(terms, setpoint=0.0, rest=0.0, gain=1.0, scale=1.0, first=1.0, site=1.0, volume=1.0):
    sensors = [f"S{i:02}" for i in range(len(terms))]
    names = ["A", "B", *sensors]
    raw = fx.species_world(names, faces=False, dt=0.01, end=0.02)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = volume
    cell["initial_amount_fmol"].update({k: volume / 2 if k == "B" else volume for k in names})
    cell["initial_amount_fmol"][sensors[0]] = first
    species = [fx.species(s, moieties={"unit": 1}, mu=0.0) for s in names]
    r = route("r", {"A": 1}, {"B": 1}, km={"A": 1.0, "B": 1.0})
    r["modifiers"] = [dict(kind="collective_team_activity", channel="t", mode="active")]
    data = fx.with_reactions(raw, species, [r], [("r", None, [(0.0, 1.0)])])
    set_team(data, dict(zip(sensors, terms, strict=True)), setpoint, rest, gain, scale, site)
    return bind(data)


def set_team(data, weights, setpoint=0.0, rest=0.0, gain=1.0, scale=1.0, site=1.0):
    team = dict(
        id="t",
        abundance=1.0,
        rest_logit=rest,
        site_logit=site,
        setpoint=setpoint,
        total_scale_mM=scale,
        species_weights=weights,
    )
    data["model"]["operators"][0]["collective_teams"] = [
        dict(id="ensemble", team_gain=gain, mixture=[[1.0]], teams=[team])
    ]


def fixture(terms, setpoint=0.0, rest=0.0, gain=1.0, scale=1.0):
    _, _, _, state, p = bind_team(terms, setpoint, rest, gain, scale)
    return sr.node_amounts(state, p, xp=np), p


def read(n, p, xp):
    net = sr._extended_network(p, xp.ones(1), xp=xp)
    rates, _, valid = sr._extended_route_rates(n, net, p, xp=xp, return_mod_valid=True)
    # Judge the actual modifier on the single routed cell. The unused bath
    # has a different sensor concentration and its own rounding budget.
    c = n / net.volume[None, :]
    on, off, _, _ = sr.evaluate_collective_teams(
        c, xp.log(c), p, xp=xp, node_mask=p.reaction_routed_node_mask & net.mask
    )
    node = net.node[0]
    return rates.rate[0], on[0, node] - off[0, node], valid


def fold_checks():
    # The fifth magnitude is harmless only when its error budget covers it.
    # Each column sums to +/-1 or +/-2^-60 in exact arithmetic.
    controls = []
    for exps in ((165, 110, 55), (220, 165, 110, 55)):
        powers = [2.0**k for k in exps]
        for order in itertools.permutations(powers):
            for tiny in (1.0, 2.0**-60):
                for sign in (1.0, -1.0):
                    controls.append(
                        [sign * t for t in order] + [sign * tiny] + [-sign * t for t in order[::-1]]
                    )
    expected = [sum(map(F, line)) for line in controls]

    def run(x, xp):
        hi, lo, drop = sr._compensated_fold_quad(x, xp=xp)
        ok = sr._compensated_fold_pair_checked(x, xp=xp)[2]
        return hi, lo, drop, ok

    compiled = jax.jit(lambda x: run(x, jnp))
    rows = []
    for width in (sr.UNROLLED_TERMS, sr.UNROLLED_TERMS + 1):
        x = np.array([line + [0.0] * (width - len(line)) for line in controls]).T.copy()
        host = run(x, np)
        device = tuple(map(np.asarray, compiled(x)))
        same = all(a.tobytes() == b.tobytes() for a, b in zip(host, device, strict=True))
        for backend, result in (("numpy", host), ("jax_cpu", device)):
            exact = refused = bad = 0
            for target, a, b, bound, ok in zip(expected, *result, strict=True):
                difference = abs(target - F(a) - F(b))
                exact += int(ok and not difference)
                refused += int(not ok and bool(difference))
                if not (F(bound) >= difference and bool(ok) == (difference == 0)):
                    bad += 1
            rows.append(
                dict(
                    backend=backend,
                    width=width,
                    exact=exact,
                    refused=refused,
                    cases=len(controls),
                    bitwise=same,
                    failed=bad,
                )
            )
    return dict(folds=rows, passed=all(row["bitwise"] and not row["failed"] for row in rows))


def offsets():
    # A and B have concentrations 1 and 1/2, and both saturation scales
    # are one. Thus the net rate is sigmoid(z) * (1-1/2)/(1+1+1/2).
    compiled = jax.jit(lambda x, p: read(x, p, jnp))
    rows = []
    for top, second in ((103, 52), (110, 55)):
        big, mid = 2.0**top, 2.0**second
        for i, terms in enumerate(itertools.permutations((big, mid, 1.0))):
            reference = sum(map(F, terms)) - F(big) - F(mid)
            assert reference == 1
            target = 1 / (1 + math.exp(-float(reference))) / 5
            x, p = fixture(terms, big, -mid)
            for name, output in (("numpy", read(x, p, np)), ("jax_cpu", compiled(x, p))):
                flux, z, valid = output
                match = (
                    bool(valid)
                    and abs(float(z) - 1) < 1e-13
                    and math.isclose(float(flux), target, rel_tol=1e-13, abs_tol=0.0)
                )
                # Refusing an unrepresentable intermediate is safe. Require
                # actual agreement on the smaller, representable control.
                passed = match or (top == 110 and not bool(valid))
                rows.append(
                    dict(
                        backend=name,
                        powers=[top, second],
                        order=i,
                        valid=bool(valid),
                        logit=float(z) if valid else None,
                        rate_fmol_s=float(flux) if valid else None,
                        expected_fmol_s=target,
                        passed=passed,
                    )
                )
    return dict(rows=rows, passed=all(row["passed"] for row in rows))


def budget():
    # Unit concentrations and a zero offset leave d * gain / scale as the
    # exact logit. The four larger words cancel after the fold has seen d.
    # Computing this reference in float64 would round the two misses away.
    t = 1.0e-13
    assert sr.COMPENSATED_FOLD_PRECISION_TOL == t
    powers = [2.0**k for k in (220, 165, 110, 55)]
    compiled = jax.jit(lambda x, p: read(x, p, jnp))
    rows = []
    for gain, scale in ((8.0, 1.0), (9.0, 1.0), (1.0, 8.0), (1.0, 7.0)):
        center = t * scale / gain
        for point, d in (
            ("low", math.nextafter(center, 0.0)),
            ("center", center),
            ("high", math.nextafter(center, math.inf)),
        ):
            terms = [*powers, d, *(-a for a in reversed(powers))]
            truth = sum(map(F, terms)) * F(gain) / F(scale)
            x, p = fixture(terms, gain=gain, scale=scale)
            assert list(p.reaction_mod_team_params[0, :5]) == [0.0, 1.0, 0.0, scale, gain]
            assert list(p.reaction_mod_team_weight_val[0, : len(terms)]) == terms
            # Enforce acceptance on the exact in-budget controls. A conservative
            # refusal is allowed when a non-power-of-two operation needs slack.
            required = (gain == 8.0 or scale == 8.0) and truth <= F(t)
            for name, output in (("numpy", read(x, p, np)), ("jax_cpu", compiled(x, p))):
                flux, z, valid = output
                finite = math.isfinite(float(z)) and math.isfinite(float(flux))
                error = abs(truth - F(float(z))) if valid and finite else None
                passed = (error is not None and error <= F(t)) if valid else not required
                rows.append(
                    dict(
                        backend=name,
                        gain=gain,
                        scale_mM=scale,
                        point=point,
                        dropped_hex=d.hex(),
                        exact_logit_minus_limit=str(truth - F(t)),
                        acceptance_required=required,
                        valid=bool(valid),
                        logit=float(z) if valid and finite else None,
                        error_minus_limit=str(error - F(t)) if error is not None else None,
                        passed=passed,
                    )
                )
    return dict(limit_hex=t.hex(), rows=rows, passed=all(row["passed"] for row in rows))


def products():
    # Exact rational products start *before* the engine's compensated sum.
    # t is the smallest positive normal binary64. All input values are normal
    # except for the explicit subnormal-weight control and exact zeros.
    t, u = 2.0**-1022, 2.0**-27
    cases = [
        ("unit", (1.0, 0.0), 1.0, 1.0, True),
        ("unamplified", (1 + u, -(1 + 2 * u)), 1 + u, 1.0, True),
        ("exact_product", (1 + 2 * u, -(1 + 4 * u)), 1 + 2 * u, 4 * u * u, True),
        ("cancellation", (1 + u, -(1 + 2 * u)), 1 + u, u * u, False),
        ("unit_scale", (2.0**54 * (1 + u), -(2.0**54) * (1 + 2 * u)), 1 + u, 1.0, False),
        ("negative", (-(1 + u), 1 + 2 * u), 1 + u, u * u, False),
        ("normal_product", (2 * t, 0.0), 0.5, t, True),
        ("tiny_product", (t, 0.0), 0.5, t, False),
        ("tiny_weight", (t / 2, 0.0), 1.0, t, False),
    ]
    return reaction_rows(ReactionCase(*case) for case in cases)


class ReactionCase(NamedTuple):
    name: str
    weights: tuple[float, float]
    first: float = 1.0  # S00 amount in fmol
    scale: float = 1.0  # mM
    required: bool = True
    gain: float = 1.0
    site: float = 1.0
    volume: float = 1.0  # pL
    increment: float = 0.0  # S00 amount added to the stored reference, fmol

    def logit(self, concentration):
        dot = F(self.weights[0]) * concentration + F(self.weights[1])
        return F(self.gain) * F(self.site) * dot / F(self.scale)


def coefficients():
    # A subnormal multiplier can still make a unit contribution. Keep the
    # zero controls and the smallest normal multipliers as required successes.
    t, big = 2.0**-1022, 2.0**1023
    unit = (1.0, 0.0)
    cases = [
        ReactionCase("unit", unit),
        ReactionCase("normal_gain", (big / 2, 0.0), gain=t),
        ReactionCase("normal_site", (big / 2, 0.0), site=t),
        ReactionCase("zero_gain", (big, 0.0), gain=0.0),
        ReactionCase("zero_site", (big, 0.0), site=0.0),
        ReactionCase("small_gain", (big, 0.0), gain=t / 2, required=False),
        ReactionCase("small_site", (big, 0.0), site=t / 2, required=False),
        ReactionCase("rescaled_gain", (2.0**50, 0.0), scale=2.0**-973, gain=t / 2, required=False),
        ReactionCase("small_sensor", (big, 0.0), first=t / 2, required=False),
        ReactionCase("rescaled_sensor", unit, first=t / 2, scale=t, required=False),
        ReactionCase("small_scale", (t, 0.0), scale=t / 2, required=False),
        ReactionCase("small_weight_and_scale", (t / 2, 0.0), scale=t / 2, required=False),
        # Both start with normal inputs. Only the second concentration is subnormal.
        ReactionCase("normal_quotient", unit, first=2 * t, scale=t, volume=2.0),
        ReactionCase("small_quotient", unit, first=t, scale=t, volume=2.0, required=False),
    ]
    return reaction_rows(cases)


def binary64_input(reference, increment, volume):
    """D569 rounds once to the node amount and again to the concentration.

    Start from the exact values of the input words. Convert the rational
    result of each operation to its nearest float, independently of XLA.
    Weighting, cancellation and scaling in the oracle remain exact.
    """
    amount = float(F(reference) + F(increment))
    return amount, F(float(F(amount) / F(volume)))


def formation(*, binary64=False):
    # Compare from the two amount words, before division and sensor products.
    t, m = 2.0**-1022, 2.0**53
    a, q = math.nextafter(2.0, 0.0), 1.0 / 3
    unit = (1.0, 0.0)
    cases = [
        # The product or quotient is half a subnormal spacing below t.
        ReactionCase("product_tie", (a * 2.0**-512, -t), 2.0**-511, t, False, site=m),
        ReactionCase("product_exact", (2.0**-511, -t), 2.0**-511, t, site=m),
        ReactionCase("quotient_tie", (1.0, -t), a * t, t, False, site=m, volume=2.0),
        ReactionCase("quotient_exact", (1.0, -t), 2 * t, t, site=m, volume=2.0),
        # Rounding 1/3 before cancellation loses a third of one grid spacing.
        ReactionCase("third_unscaled", (1.0, -q), volume=3.0),
        ReactionCase("third", (1.0, -q), scale=2.0**-54, volume=3.0, required=False),
        ReactionCase("third_weights", (2.0**54, -q * 2.0**54), volume=3.0, required=False),
        ReactionCase("tenth", (1.0, -0.1), scale=2.0**-55, volume=10.0, required=False),
        ReactionCase("rounded_third", (1.0, -q), q, 2.0**-54),
        ReactionCase("quarter", (1.0, -0.25), scale=2.0**-54, volume=4.0),
        # Changing the split of an exactly representable total must not
        # change the rate or the amount transferred in an accepted step.
        ReactionCase("unsplit", unit, 1.5 * t, t),
        ReactionCase("add_half", unit, t, t, False, increment=t / 2),
        ReactionCase("subtract_half", unit, 2 * t, t, False, increment=-t / 2),
        ReactionCase("two_halves", unit, t / 2, t, False, increment=t / 2),
        ReactionCase("cancel_to_half", unit, 1.5 * t, t, False, increment=-t),
        ReactionCase("two_normals", unit, t, t, increment=t),
        ReactionCase("normal_difference", unit, 2 * t, t, increment=-t),
    ]
    return dict(inputs=[c._asdict() for c in cases], **reaction_rows(cases, binary64=binary64))


def reaction_rows(cases, *, binary64=False):
    h = 0.005

    def run(state, p, xp):
        rate, z, valid = read(sr.node_amounts(state, p, xp=xp), p, xp)
        control = SimpleNamespace(reaction_multiplier=xp.ones(1))
        after, ok = op.half_step(state, h, control, p, xp=xp)
        return rate, z, valid, after.amount_increment[:, 0], ok

    # Every case binds the same stateless operator and species ordering.
    _, _, op, _, _ = bind_team((1.0, 0.0))
    compiled = jax.jit(lambda state, p: run(state, p, jnp))
    # Keep this diagnostic separate so asking for the node amount cannot
    # change compilation of the route and half-step under test.
    node_probe = jax.jit(lambda state, p: sr.node_amounts(state, p, xp=jnp))
    rows = []
    for case in cases:
        name, weights, first, scale, required, gain, site, vol, inc = case
        spec, _, operator, state, p = bind_team(
            weights, gain=gain, scale=scale, first=first, site=site, volume=vol
        )
        assert type(operator) is type(op)
        ids = list(spec.model.species_ids)
        i, j = ids.index("A"), ids.index("B")
        assert list(p.reaction_mod_team_weight_val[0, :2]) == list(weights)
        assert list(p.reaction_mod_team_params[0, :5]) == [0.0, site, 0.0, scale, gain]
        assert list(sr.node_amounts(state, p, xp=np)[:, 0]) == [vol, vol / 2, first, vol]
        if inc:
            # Inject a checkpoint state. No claim that a trajectory reached it.
            increments = np.array(state.amount_increment, copy=True)
            increments[ids.index("S00"), 0] = inc
            state = state._replace(amount_increment=increments)
        stored = case.logit((F(first) + F(inc)) / F(vol))
        if binary64:
            amount, c = binary64_input(first, inc, vol)
            truth = case.logit(c)
        else:
            truth = stored
        # A+B = 1.5 mM, so both coefficients equal sigmoid(z)/2.5.
        # ReactionSpectralBound.linear_pair_extent starts at a difference
        # of 0.5 mM. Convert both rate and extent to amounts using volume.
        speed = 1 / (5 * (1 + math.exp(-float(truth))))
        rate_ref = vol * speed
        kh = 2 * speed * h
        extent = vol * 0.5 * kh * (1 - kh + 2 * kh**2 / 3)
        expected = np.array(state.amount_increment[:, 0], copy=True)
        expected[i], expected[j] = -extent, extent
        for backend, result in (("numpy", run(state, p, np)), ("jax_cpu", compiled(state, p))):
            rate, z, valid, delta, ok = result
            detail = {}
            if binary64:
                probe = (
                    sr.node_amounts(state, p, xp=np) if backend == "numpy" else node_probe(state, p)
                )
                # node_amounts projects global species onto the reaction rows.
                sensor = np.asarray(p.reaction_rows).tolist().index(ids.index("S00"))
                measured = float(np.asarray(probe)[sensor, 0])
                detail = dict(
                    stored_logit=str(stored),
                    expected_amount_hex=amount.hex(),
                    expected_concentration_hex=float(c).hex(),
                    probed_amount_hex=measured.hex(),
                    amount_matches=measured == amount,
                )
            route_ok = (
                (
                    abs(float(z) - float(truth)) <= 1e-13
                    and math.isclose(float(rate), rate_ref, rel_tol=1e-13)
                )
                if valid
                else not required
            )
            step_ok = (
                (bool(valid) and np.allclose(np.asarray(delta), expected, rtol=1e-13, atol=0.0))
                if ok
                else not required
            )
            rows.append(
                dict(
                    backend=backend,
                    case=name,
                    expected_logit=str(truth),
                    expected_rate_fmol_s=rate_ref,
                    expected_extent_fmol=extent,
                    acceptance_required=required,
                    valid=bool(valid),
                    logit=float(z) if valid else None,
                    rate_fmol_s=float(rate) if valid else None,
                    accepted=bool(ok),
                    extent_fmol=float(delta[j]) if ok else None,
                    route_passed=bool(route_ok),
                    step_passed=bool(step_ok),
                    passed=bool(route_ok and step_ok),
                    **detail,
                )
            )
    return dict(h_s=h, rows=rows, passed=all(row["passed"] for row in rows))


def scheduled_world(refs, dt, scale, *, other, other_weight, rate, multipliers=None, channel=False):
    names = ("A", "B", "S00", "S01")
    cells = [(f"cell_{i}", 1.0) for i in range(len(refs))]
    times = [0.0, dt] if channel else [0.0, dt, 2 * dt]
    topology = (
        dict(nodes=(), contacts=())
        if channel
        else dict(contacts=[(f"contact_{i}", cell, "ecs_0") for i, (cell, _) in enumerate(cells)])
    )
    raw = fx.species_world(
        names, faces=False, cells=cells, dt=dt, end=times[-1], observation_times=times, **topology
    )
    for cell, ref in zip(raw["model"]["cells"], refs, strict=True):
        cell["initial_amount_fmol"].update(A=1.0, B=0.5, S00=ref, S01=other)
    listed = [fx.species(s, moieties={"unit": 1}, mu=0.0) for s in names]
    fill = fx.mass_action("fill", {"cells": "all"}, {}, {"S00": 1}, rate)
    readout = route("read", {"A": 1}, {"B": 1}, km={"A": 1.0, "B": 1.0})
    readout["sites"] = {"cells": "all"}
    readout["modifiers"] = [dict(kind="collective_team_activity", channel="t", mode="active")]
    fills = (
        [(None, 1.0)]
        if multipliers is None
        else zip((name for name, _ in cells), multipliers, strict=True)
    )
    controls = [("fill", site, [(0.0, k), (dt, 0.0)]) for site, k in fills]
    controls.append(("read", None, [(0.0, 0.0), (dt, 1.0)]))
    if channel:
        controls = [(name, site, schedule[:1]) for name, site, schedule in controls]
    data = fx.with_reactions(raw, listed, [fill, readout], controls)
    set_team(data, {"S00": 1.0, "S01": other_weight}, scale=scale)
    if channel:
        data = with_sensor_channel(data, scale)
    return bind(data)


def source_then_response(scale):
    # A one-tick change to the reference survives in the two stored words.
    # The outer cells differ by a full spacing even after adding the source.
    ticks = (-4, -1, 0, 1, 4)
    dt, unit = 1 / 8, 2.0**-57
    bound = scheduled_world(
        [1 / 32 + k * unit for k in ticks], dt, scale, other=5 / 32, other_weight=-1.0, rate=1.0
    )
    return bound, ticks, dt, unit


def transfer_reference(logit):
    # c = half-step × sigmoid(z) / (1 + A + B), with A+B fixed at 1.5.
    # ReactionSpectralBound.two_half_transfer, with A-B initially 0.5.
    c = 1 / (40 * (1 + math.exp(-float(logit))))
    u = c * (1 - c + 2 * c**2 / 3)
    return u * (1 - u)


def transfer_diagnostic(z, rounded, booked):
    # Solve the same isolated reaction by SSPRK stages, independently of
    # the closed-form polynomial, under both input conventions.
    def stages(logit):
        value = Decimal(logit.numerator) / Decimal(logit.denominator)
        activity = 1 / (1 + (-value).exp())

        def euler(a, b):
            transfer = activity * (a - b) / (1 + a + b) / 16
            return a - transfer, b + transfer

        a, b = Decimal(1), Decimal("0.5")
        for _ in range(2):
            x, y = euler(a, b)
            x, y = euler(x, y)
            x, y = euler((3 * a + x) / 4, (3 * b + y) / 4)
            a, b = (a + 2 * x) / 3, (b + 2 * y) / 3
        return b - Decimal("0.5")

    with localcontext() as ctx:
        ctx.prec = 120
        reference, alternative = stages(z), stages(rounded)
        assert min(reference, alternative) > 0
        gap = abs(z - rounded)
        change = abs(reference - alternative) / max(reference, alternative)
        assert F(change) <= gap  # ReactionSpectralBound.sensor_transfer_budget
        error = abs(Decimal(transfer_reference(z)) - reference) / reference
        assert error < Decimal("1e-15")
        assert (
            abs(Decimal(transfer_reference(rounded)) - alternative) < Decimal("1e-15") * alternative
        )
        return dict(
            logit_gap=str(gap),
            relative_input_effect=float(change),
            relative_reference_error=float(error),
            relative_error_from_rounded_input=float(
                abs(Decimal(booked) - alternative) / alternative
            ),
        )


def scheduled_histories(bound, dt, scale, multipliers):
    from cells.execution.runner import NumericalError, run

    spec, _, op, initial, p = bound
    assert spec.execution.backend == "cpu" and spec.execution.jit
    count = len(multipliers)
    # The transport interval is idle. Apply just the four reaction halves
    # on NumPy, then run the complete scheduled composite through JAX.
    fill = np.concatenate((multipliers, np.zeros(count)))
    readout = np.repeat([0.0, 1.0], count)
    host = [initial]
    state = initial
    for mult in (fill, readout):
        control = SimpleNamespace(reaction_multiplier=mult)
        for _ in range(2):
            state, ok = op.half_step(state, dt / 2, control, p, xp=np)
            if not ok:
                break
        if not ok:
            break
        host.append(state)
    outcomes = {"numpy_halves": host if len(host) == 3 else None}
    try:
        result = run(spec)
    except NumericalError as exc:
        if " domain failure on [" not in str(exc):
            raise
        outcomes["jax_cpu_runner"] = None
    else:
        np.testing.assert_array_equal(result.times, [0.0, dt, 2 * dt])
        outcomes["jax_cpu_runner"] = [result.checkpoint_at(x).state for x in result.times]
    for backend, history in outcomes.items():
        summary = dict(backend=backend, scale_mM=scale, accepted=history is not None)
        if history is not None and backend == "jax_cpu_runner":
            summary["max_balance_error_fmol"] = float(result.max_balance_error)
            summary["max_energy_balance_error_pJ"] = float(
                result.diagnostics["max_energy_balance_error_pJ"]
            )
        yield summary, history


def trajectory(*, binary64=False):
    """Start with a parsed world. Compare stored inputs, booked extent and both species."""

    rows, runs = [], []
    for scale in (1.0, 2.0**-57):
        bound, ticks, dt, unit = source_then_response(scale)
        spec, _, _, _, p = bound
        a, b, s, t = (list(spec.model.species_ids).index(n) for n in ("A", "B", "S00", "S01"))
        count = len(ticks)
        np.testing.assert_array_equal(p.reaction_route_node, list(range(count)) * 2)
        np.testing.assert_array_equal(p.amount_reference[s], [1 / 32 + k * unit for k in ticks])

        for summary, history in scheduled_histories(bound, dt, scale, np.ones(count)):
            backend = summary["backend"]
            runs.append(summary)
            if history is None:
                continue
            start, middle, end = history
            np.testing.assert_array_equal(start.amount_increment, 0.0)
            for state in (middle, end):
                np.testing.assert_array_equal(state.amount_increment[s], dt)
                np.testing.assert_array_equal(state.amount_increment[t], 0.0)
                np.testing.assert_array_equal(state.reaction_extent_fmol[:count], dt)
            np.testing.assert_array_equal(middle.amount_increment[a], 0.0)
            np.testing.assert_array_equal(middle.amount_increment[b], 0.0)
            np.testing.assert_array_equal(middle.reaction_extent_fmol[count:], 0.0)
            for i, k in enumerate(ticks):
                n, dn = float(p.amount_reference[s, i]), float(middle.amount_increment[s, i])
                other = float(p.amount_reference[t, i])
                z = (F(n) + F(dn) - F(other)) / F(scale)
                assert z == k * F(unit) / F(scale)
                rounded = (binary64_input(n, dn, 1)[1] - F(other)) / F(scale)
                expected = transfer_reference(rounded if binary64 else z)
                inputs = (
                    {"stored_logit": str(z), "expected_logit": str(rounded)}
                    if binary64
                    else {"exact_logit": str(z)}
                )
                booked = float(end.reaction_extent_fmol[count + i])
                loss, gain = -float(end.amount_increment[a, i]), float(end.amount_increment[b, i])
                rows.append(
                    dict(
                        backend=backend,
                        scale_mM=scale,
                        ticks=k,
                        reference_fmol=n,
                        increment_fmol=dn,
                        **inputs,
                        rounded_amount_logit=float(rounded),
                        **transfer_diagnostic(z, rounded, booked),
                        expected_fmol=expected,
                        booked_fmol=booked,
                        loss_fmol=loss,
                        gain_fmol=gain,
                        passed=all(
                            math.isclose(x, expected, rel_tol=1e-13, abs_tol=0.0)
                            for x in (booked, loss, gain)
                        ),
                    )
                )
    return dict(
        runs=runs,
        rows=rows,
        passed=all(r["accepted"] for r in runs) and all(r["passed"] for r in rows),
    )


def source_controls(unit):
    # The amount unit is also the sensor scale in a 1 pL cell. For each
    # source multiplier, preload a second cell at the exact endpoint.
    cases = [(1.0, 0.0)]
    for k in (1.0, 2.0, 3.0, 8.0):
        cases.extend(((1.0, k), (1 + k / 2, 0.0)))
    bound = scheduled_world(
        [ref * unit for ref, _ in cases],
        1 / 8,
        unit,
        other=1.0,
        other_weight=0.0,
        rate=4 * unit,
        multipliers=[k for _, k in cases],
    )
    spec, _, _, _, p = bound
    count = len(cases)
    np.testing.assert_array_equal(p.reaction_route_node, list(range(count)) * 2)
    np.testing.assert_array_equal(p.reaction_rate_constant[:count], 4 * unit)
    sensor = list(spec.model.species_ids).index("S00")
    np.testing.assert_array_equal(p.amount_reference[sensor], [ref * unit for ref, _ in cases])
    return bound, cases, sensor


def relative_match(measured, expected):
    # Keep the 10^-13 relative tolerance meaningful even below the normal
    # threshold. Work in exact fractions, with no absolute floor at zero.
    a, b = F(measured), F(expected)
    return abs(a - b) * 10**13 <= max(abs(a), abs(b))


def source_stages():
    """Separate first-half diagnostic. The full runner does not call this probe."""

    def probe(state, p, mult, xp):
        step, _, stages = sr._extended_half_step_terms(state, mult, 1 / 16, p, xp=xp, stages=True)
        return step.rates, stages, step.extent, step.valid

    compiled = jax.jit(lambda state, p, m: probe(state, p, m, jnp))
    rows = []
    for unit in (1.0, 2.0**-1022):
        (_, _, _, state, p), cases, sensor = source_controls(unit)
        s = list(p.reaction_rows).index(sensor)
        mult = np.array([k for _, k in cases] + [0.0] * len(cases))
        for backend, result in (
            ("numpy", probe(state, p, mult, np)),
            ("jax_cpu", compiled(state, p, mult)),
        ):
            rates, stages, extent, valid = result
            for i, (ref, k) in enumerate(cases):
                js = [float(j[i]) for j in rates]
                ys = [float(y[s, i]) for y in stages]
                rate_ok = all(relative_match(j, 4 * k * unit) for j in js)
                # Constant source: Y1, Y2, Y3 at times 0, h, h/2.
                stages_ok = all(
                    relative_match(y, z * unit)
                    for y, z in zip(ys, (ref, ref + k / 4, ref + k / 8), strict=True)
                )
                j1, j2, j3 = map(F, js)
                exact = F(1, 16) * (j1 + j2 + 4 * j3) / 6
                amount = float(extent[i])
                extent_ok = relative_match(amount, exact) and relative_match(
                    amount, F(k) * F(unit) / 4
                )
                rows.append(
                    dict(
                        backend=backend,
                        scale_mM=unit,
                        multiplier=k,
                        start_units=ref,
                        valid=bool(valid),
                        rates_fmol_s=js,
                        stages_fmol=ys,
                        quadrature_units=str(exact / F(unit)),
                        extent_hex=amount.hex(),
                        rates_ok=rate_ok,
                        stages_ok=stages_ok,
                        extent_ok=extent_ok,
                        passed=bool(valid) and rate_ok and stages_ok and extent_ok,
                    )
                )
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


def source_boundary():
    """Judge the scheduled supply and the readout conditional on what arrived."""
    rows, runs = [], []
    for unit in (1.0, 2.0**-1022):
        bound, cases, s = source_controls(unit)
        spec, _, _, _, p = bound
        a, b = (list(spec.model.species_ids).index(n) for n in ("A", "B"))
        count = len(cases)
        for summary, history in scheduled_histories(bound, 1 / 8, unit, [k for _, k in cases]):
            runs.append(summary)
            if history is None:
                continue
            start, mid, end = history
            np.testing.assert_array_equal(start.amount_increment, 0.0)
            np.testing.assert_array_equal(mid.reaction_extent_fmol[count:], 0.0)
            np.testing.assert_array_equal(np.asarray(mid.amount_increment)[[a, b]], 0.0)
            np.testing.assert_array_equal(mid.amount_increment[s], end.amount_increment[s])
            np.testing.assert_array_equal(
                mid.reaction_extent_fmol[:count], end.reaction_extent_fmol[:count]
            )
            for i, (ref, k) in enumerate(cases):
                # In 1 pL the prescribed 1/8 s dose is k/2 times the sensor scale.
                d = float(mid.amount_increment[s, i])
                produced = float(mid.reaction_produced_fmol[s, i])
                source = float(mid.reaction_extent_fmol[i])
                target = F(k) * F(unit) / 2
                supply_ok = all(relative_match(x, target) for x in (d, produced, source))
                n = float(p.amount_reference[s, i])
                intended = F(ref) + F(k) / 2
                actual = binary64_input(n, d, 1)[1] / F(unit)
                expected = transfer_reference(intended)
                conditional = transfer_reference(actual)
                booked = float(end.reaction_extent_fmol[count + i])
                loss, gain = -float(end.amount_increment[a, i]), float(end.amount_increment[b, i])
                checkpoint_ok = all(relative_match(x, conditional) for x in (booked, loss, gain))
                response_ok = all(relative_match(x, expected) for x in (booked, loss, gain))
                rows.append(
                    dict(
                        backend=summary["backend"],
                        scale_mM=unit,
                        multiplier=k,
                        start_units=ref,
                        expected_supply_hex=float(target).hex(),
                        increment_hex=d.hex(),
                        produced_hex=produced.hex(),
                        source_extent_hex=source.hex(),
                        expected_logit=float(intended),
                        checkpoint_logit=float(actual),
                        expected_fmol=expected,
                        booked_fmol=booked,
                        loss_fmol=loss,
                        gain_fmol=gain,
                        from_checkpoint_fmol=conditional,
                        **transfer_diagnostic(intended, actual, booked),
                        supply_ok=supply_ok,
                        response_ok=response_ok,
                        checkpoint_response_ok=checkpoint_ok,
                        passed=supply_ok and response_ok and checkpoint_ok,
                    )
                )
    return dict(
        runs=runs,
        rows=rows,
        passed=all(r["accepted"] for r in runs) and all(r["passed"] for r in rows),
    )


def with_sensor_channel(raw, scale):
    """One independent K leak per cell. The sensor gates it between the two reaction halves."""
    from validation.tissue import regulated_availability_fixtures as rf

    channels = []
    for i, cell in enumerate(raw["model"]["cells"]):
        amounts = cell["initial_amount_fmol"]
        amounts["K"], amounts["Na"] = amounts["Na"], amounts["K"]
        channels.append(
            dict(
                id=f"leak_{i}",
                membrane_id=f"wall_{cell['id']}",
                kinetic_law="cells.channel.kleak_always_open@1",
                max_permeability_m_per_s=1e-11,
                abundance=1.0,
                initial_gate=[],
                permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
            )
        )
    raw["model"]["channels"] = channels
    raw["execution"]["channel_capacity"] = len(channels)
    ids = [c["id"] for c in channels]
    raw["experiment"]["channel_controls"] = [
        dict(channel_id=name, schedule=[dict(time=0.0, availability=1.0)]) for name in ids
    ]
    activation = rf.hill_coupling("read_s", "channel", ids, "S00", "hill_activation", scale, 1.0)
    return rf.with_coupling(raw, species=["S00"], couplings=[activation])


def channel_readouts(model, control, mid, p, sensor, scale):
    """Hold the first-half state fixed and vary only the control reader."""
    host = model.control_view(control, mid, p, xp=np).channel
    compiled = jax.jit(model.control_view)(control, mid, p).channel
    for path, values in (("numpy", host), ("jax_cpu_jit", compiled)):
        gates = np.asarray(values)
        assert gates.shape == (5,) and np.all(np.isfinite(gates))
        for k, fed, pre in ((2, 1, 2), (8, 3, 4)):
            half = float(mid.amount_increment[sensor, fed])
            assert relative_match(half, F(scale) * k / 4)
            expected = F(4 + k, 8 + k)
            baseline_ok = relative_match(float(gates[0]), F(1, 2))
            preload_ok = relative_match(float(gates[pre]), expected)
            fed_ok = relative_match(float(gates[fed]), expected)
            yield dict(
                backend=path,
                scale_mM=scale,
                multiplier=k,
                host_first_half_hex=half.hex(),
                expected=float(expected),
                baseline=float(gates[0]),
                preloaded=float(gates[pre]),
                fed=float(gates[fed]),
                baseline_ok=baseline_ok,
                preload_ok=preload_ok,
                fed_ok=fed_ok,
                passed=baseline_ok and preload_ok and fed_ok,
            )


def source_channel(*, reader_only=False):
    """Compare matched midpoint inputs at the gate or through an active K channel."""
    from cells.definitions import pump_composite_spec as cs
    from cells.execution.runner import run

    rows = []
    dt = 1 / 8
    # Baseline, then two (fed, preloaded) pairs. All have the same ionic initial state.
    for scale in (1.0, 2.0**-1022):
        spec, model, op, state, p = scheduled_world(
            [r * scale for r in (1.0, 1.0, 1.5, 1.0, 3.0)],
            dt,
            scale,
            other=1.0,
            other_weight=0.0,
            rate=4 * scale,
            multipliers=[0.0, 2.0, 0.0, 8.0, 0.0],
            channel=True,
        )
        assert spec.execution.backend == "cpu" and spec.execution.jit
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.0])))
        sensor, potassium = (list(spec.model.species_ids).index(n) for n in ("S00", "K"))
        # A separate host diagnostic. The runner supplies the integrated K changes below.
        mid, valid = op.half_step(state, dt / 2, control, p, xp=np)
        assert bool(valid)
        if reader_only:
            rows.extend(channel_readouts(model, control, mid, p, sensor, scale))
            continue
        factors = model.control_view(control, mid, p, xp=np).channel
        host, valid = model.split_step(state, dt, control, p, xp=np)
        assert bool(valid)
        result = run(spec)
        np.testing.assert_array_equal(result.times, [0.0, dt])
        final = result.checkpoint_at(dt).state
        for path, end in (("split_step_xp_numpy", host), ("jax_cpu_runner", final)):
            dk = np.asarray(end.amount_increment[potassium])
            ds = np.asarray(end.amount_increment[sensor])
            assert np.all(np.isfinite(dk)) and np.all(dk < 0)
            assert ds[0] == ds[2] == ds[4] == 0.0
            for k, fed, pre in ((2, 1, 2), (8, 3, 4)):
                # The first half adds k/4 scale units to one unit. The companion
                # starts there. Compare K directly, without assuming K flux linear in the gate.
                expected = F(4 + k, 8 + k)
                half = float(mid.amount_increment[sensor, fed])
                assert relative_match(half, F(scale) * k / 4)
                assert all(relative_match(float(factors[i]), expected) for i in (fed, pre))
                assert dk[pre] < dk[0] and not relative_match(float(dk[pre]), float(dk[0]))
                same = relative_match(float(dk[fed]), float(dk[pre]))
                dose = relative_match(float(ds[fed]), F(scale) * k / 2)
                rows.append(
                    dict(
                        backend=path,
                        scale_mM=scale,
                        multiplier=k,
                        host_first_half_hex=half.hex(),
                        midpoint_gate=float(expected),
                        host_direct_gate=float(factors[fed]),
                        final_supply_hex=float(ds[fed]).hex(),
                        baseline_K_fmol=float(dk[0]),
                        fed_K_fmol=float(dk[fed]),
                        preloaded_K_fmol=float(dk[pre]),
                        relative_K_gap=float(abs(dk[fed] - dk[pre]) / abs(dk[pre])),
                        dose_ok=dose,
                        channel_ok=same,
                        passed=dose and same,
                    )
                )
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


if __name__ == "__main__":
    if not (
        __debug__
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and not jax.config.jax_disable_jit
    ):
        raise RuntimeError("Use float64 CPU JAX with compilation and assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary64",
        action="store_true",
        help="Score formation or trajectory at the D569 rounded concentration input",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--products",
        action="store_true",
        help="Check sensor products and accepted half-step amounts on either reducer",
    )
    mode.add_argument(
        "--coefficients",
        action="store_true",
        help="Check subnormal coefficients and sensors against true zeros and normal controls",
    )
    mode.add_argument(
        "--formation",
        action="store_true",
        help="Compare from stored amounts through concentration, sensor product and transfer",
    )
    mode.add_argument(
        "--trajectory",
        action="store_true",
        help="Supply a sensor in one interval, then read it in a compiled composite run",
    )
    mode.add_argument(
        "--budget",
        action="store_true",
        help="Check scaled loss against the exact binary64 cutoff and adjacent controls",
    )
    mode.add_argument(
        "--offsets",
        action="store_true",
        help="Check the final logit after applying setpoint and rest",
    )
    mode.add_argument(
        "--source-boundary",
        action="store_true",
        help="Check a scheduled supply against preloaded sensor controls at two scales",
    )
    mode.add_argument(
        "--source-stages",
        action="store_true",
        help="Check source quadrature against the three measured rates in the first half-step",
    )
    mode.add_argument(
        "--source-channel",
        action="store_true",
        help="Compare potassium changes at matched midpoint sensor concentrations",
    )
    mode.add_argument(
        "--source-reader",
        action="store_true",
        help="Read the same first-half state with NumPy and compiled CPU JAX before transport",
    )
    args = parser.parse_args()
    if args.binary64 and not (args.formation or args.trajectory):
        parser.error("--binary64 requires --formation or --trajectory")
    uses_fold = not (args.products or args.coefficients or args.formation or args.trajectory)
    if uses_fold and not hasattr(sr, "_compensated_fold_quad"):
        parser.error("The four-word FR-89 reducer is required")
    if args.products:
        report = products()
    elif args.coefficients:
        report = coefficients()
    elif args.formation:
        report = formation(binary64=args.binary64)
    elif args.source_stages:
        report = source_stages()
    elif args.source_boundary:
        report = source_boundary()
    elif args.source_channel or args.source_reader:
        report = source_channel(reader_only=args.source_reader)
    elif args.trajectory:
        report = trajectory(binary64=args.binary64)
    elif args.budget:
        report = budget()
    elif args.offsets:
        report = offsets()
    else:
        report = fold_checks()
    if args.binary64:
        report["reference"] = "D569 binary64 node amount, then binary64 concentration"
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not report["passed"]))
