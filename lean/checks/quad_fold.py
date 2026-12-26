"""FR-89. Check the four-word sum, truncation guard and cancellation after a team offset."""

import argparse
import itertools
import json
import math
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
    team = dict(
        id="t",
        abundance=1.0,
        rest_logit=rest,
        site_logit=site,
        setpoint=setpoint,
        total_scale_mM=scale,
        species_weights=dict(zip(sensors, terms, strict=True)),
    )
    data["model"]["operators"][0]["collective_teams"] = [
        dict(id="ensemble", team_gain=gain, mixture=[[1.0]], teams=[team])
    ]
    return bind(data)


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


def reaction_rows(cases):
    h = 0.005

    def run(state, p, xp):
        rate, z, valid = read(sr.node_amounts(state, p, xp=xp), p, xp)
        control = SimpleNamespace(reaction_multiplier=xp.ones(1))
        after, ok = op.half_step(state, h, control, p, xp=xp)
        return rate, z, valid, after.amount_increment[:, 0], ok

    # Every case binds the same stateless operator and species ordering.
    _, _, op, _, _ = bind_team((1.0, 0.0))
    compiled = jax.jit(lambda state, p: run(state, p, jnp))
    rows = []
    for name, weights, first, scale, required, gain, site, vol in cases:
        spec, _, operator, state, p = bind_team(
            weights, gain=gain, scale=scale, first=first, site=site, volume=vol
        )
        assert type(operator) is type(op)
        ids = list(spec.model.species_ids)
        i, j = ids.index("A"), ids.index("B")
        assert list(p.reaction_mod_team_weight_val[0, :2]) == list(weights)
        assert list(p.reaction_mod_team_params[0, :5]) == [0.0, site, 0.0, scale, gain]
        assert list(sr.node_amounts(state, p, xp=np)[:, 0]) == [vol, vol / 2, first, vol]
        c = F(first) / F(vol)
        truth = F(gain) * F(site) * (F(weights[0]) * c + F(weights[1])) / F(scale)
        # A+B = 1.5 mM, so both coefficients equal sigmoid(z)/2.5.
        # ReactionSpectralBound.linear_pair_extent starts at a difference
        # of 0.5 mM. Convert both rate and extent to amounts using volume.
        speed = 1 / (5 * (1 + math.exp(-float(truth))))
        rate_ref = vol * speed
        kh = 2 * speed * h
        extent = vol * 0.5 * kh * (1 - kh + 2 * kh**2 / 3)
        expected = np.zeros(len(ids))
        expected[i], expected[j] = -extent, extent
        for backend, result in (("numpy", run(state, p, np)), ("jax_cpu", compiled(state, p))):
            rate, z, valid, delta, ok = result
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
                )
            )
    return dict(h_s=h, rows=rows, passed=all(row["passed"] for row in rows))


if __name__ == "__main__":
    if not (
        __debug__
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and not jax.config.jax_disable_jit
    ):
        raise RuntimeError("Use float64 CPU JAX with compilation and assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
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
        "--budget",
        action="store_true",
        help="Check scaled loss against the exact binary64 cutoff and adjacent controls",
    )
    mode.add_argument(
        "--offsets",
        action="store_true",
        help="Check the final logit after applying setpoint and rest",
    )
    args = parser.parse_args()
    if not (args.products or args.coefficients) and not hasattr(sr, "_compensated_fold_quad"):
        parser.error("The four-word FR-89 reducer is required")
    if args.products:
        report = products()
    elif args.coefficients:
        report = coefficients()
    elif args.budget:
        report = budget()
    elif args.offsets:
        report = offsets()
    else:
        report = fold_checks()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not report["passed"]))
