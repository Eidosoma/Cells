"""D557 signed modifier accumulation and weighted log activity, independently replayed."""

import argparse
import itertools
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
from saturable_reaction import bind, fx, route

from cells.operators import species_reactions as sr


def binding(terms):
    sites = [f"S{i:02}" for i in range(len(terms))]
    names = ["A", "B", *sites]
    raw = fx.species_world(names, faces=False, dt=0.01, end=0.02)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = 1.0
    cell["initial_amount_fmol"].update({k: 0.5 if k == "B" else 1.0 for k in names})
    listed = [fx.species(s, moieties={"unit": 1}, mu=0.0) for s in names]
    r = route("r", {"A": 1}, {"B": 1}, km={"A": 1.0, "B": 1.0})
    r["modifiers"] = [dict(kind="collective_team_activity", channel="t", mode="active")]
    data = fx.with_reactions(raw, listed, [r], [("r", None, [(0.0, 1.0)])])
    team = dict(
        id="t",
        abundance=1.0,
        rest_logit=0.0,
        site_logit=1.0,
        setpoint=0.0,
        total_scale_mM=1.0,
        species_weights=dict(zip(sites, terms, strict=True)),
    )
    data["model"]["operators"][0]["collective_teams"] = [
        dict(id="ensemble", team_gain=1.0, mixture=[[1.0]], teams=[team])
    ]
    _, _, _, state, p = bind(data)
    return sr.node_amounts(state, p, xp=np), p


def folds(high, low):
    # One tick is the unit. Permute formed terms, leaving products out of this test.
    big, mid = 2.0**high, 2.0**low
    seed = [big, mid, 1.0, -mid, -big]
    orderings = list(itertools.permutations(seed))
    # Also check nonzero low words, both signs, and both sides of the scan threshold.
    controls = [[big, 1, 2, -4, 0], [-big, -1, -2, 4, 0]]
    values = np.array(orderings + controls).T
    expected = [sum(map(Fraction, row)) for row in values.T]
    run = jax.jit(lambda x: sr._compensated_fold_pair(x, xp=jnp))
    rows = []
    for width in (5, sr.UNROLLED_TERMS, sr.UNROLLED_TERMS + 1):
        terms = np.pad(values, ((0, width - len(seed)), (0, 0)))
        host = np.array(sr._compensated_fold_pair(terms, xp=np))
        device = np.array(run(terms))
        for mode, result in (("numpy", host), ("jax_cpu", device)):
            exact = [
                Fraction(a) + Fraction(b) == t for (a, b), t in zip(result.T, expected, strict=True)
            ]
            assert all(exact[-2:])
            rows.append(
                dict(
                    width=width,
                    engine=mode,
                    permutations=len(orderings),
                    exact=sum(exact[:-2]),
                    controls=sum(exact[-2:]),
                    bitwise=bool(np.array_equal(host.view(np.uint64), device.view(np.uint64))),
                )
            )
    return rows


def weighted():
    # For each column, activities are exp(log_vals). Include masked teams,
    # tied pivots, an extreme common offset and unnormalised custom weights.
    w = np.array(
        [[1.0, 0, 0], [0, 0.5, 0.5], [0.125, 0.25, 0.625], [1, 2.0**-54, 2.0**-54], [0.0, 2.0, 7.0]]
    )
    logs = np.array(
        [
            [0.0, 0.0, 0.0],
            [-1000.0, -1200.0, -1030.0],
            [-2.0, -2.0, -2.0],
            [-0.25, -8.0, -0.125],
            [-600.0, -1.0, -200.0],
        ]
    ).T
    expected = np.empty((len(w), logs.shape[1]))
    with localcontext() as ctx:
        ctx.prec = 80
        for i, weights in enumerate(w):
            for j, values in enumerate(logs.T):
                total = sum(
                    D(float(m)) * D(float(v)).exp() for m, v in zip(weights, values, strict=True)
                )
                expected[i, j] = float(total.ln())
    compiled = jax.jit(lambda weights, vals: sr._weighted_log_activity(weights, vals, xp=jnp))
    rows = []
    for mode, actual in (
        ("numpy", sr._weighted_log_activity(w, logs, xp=np)),
        ("jax_cpu", np.asarray(compiled(w, logs))),
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=2e-15)
        # The small positive log would be missed by the ordinary absolute tolerance.
        assert math.isclose(actual[3, 0], expected[3, 0], rel_tol=3e-14, abs_tol=0)
        rows.append(
            dict(
                engine=mode,
                cases=int(expected.size),
                tiny_log=float(actual[3, 0]),
                max_error=float(abs(actual - expected).max()),
            )
        )
    return rows


def routes(high, low):
    # Match a parsed route with [A,B] = [1, 1/2] and denominator 1+A+B.
    # Unit team concentrations make each product exact.
    def evaluate(n, p, xp):
        net = sr._extended_network(p, xp.ones(1), xp=xp)
        r, (f, b) = sr._extended_route_rates(n, net, p, xp=xp)
        active, inactive, _, valid = sr.evaluate_collective_teams(n, xp.log(n), p, xp=xp)
        return r.rate[0], f[0], b[0], active[0, 0], inactive[0, 0], valid

    compiled = jax.jit(lambda n, p: evaluate(n, p, jnp))
    big, mid = 2.0**high, 2.0**low
    rows = []
    for order, terms in (
        ("nested", [big, mid, 1.0, -mid, -big]),
        ("adjacent", [big, -big, mid, -mid, 1.0]),
    ):
        n, p = binding(terms)
        logit = sum(map(Fraction, terms))
        assert logit == 1
        target = 1 / (1 + math.exp(-float(logit)))
        for mode, values in (("numpy", evaluate(n, p, np)), ("jax_cpu", compiled(n, p))):
            rate, fwd, rev, la, li, valid = map(float, values)
            assert valid and math.isclose(math.exp(la) + math.exp(li), 1.0, rel_tol=1e-14)
            ok = all(
                math.isclose(v, t, rel_tol=1e-13, abs_tol=0)
                for v, t in zip(
                    (math.exp(la), rate, fwd, rev),
                    (target, target / 5, 2 * target / 5, target / 5),
                    strict=True,
                )
            )
            rows.append(
                dict(
                    order=order,
                    engine=mode,
                    activity=math.exp(la),
                    rate_fmol_s=rate,
                    expected_fmol_s=target / 5,
                    passed=ok,
                )
            )
    return rows


if __name__ == "__main__":
    if (
        not __debug__
        or not jax.config.x64_enabled
        or jax.default_backend() != "cpu"
        or jax.config.jax_disable_jit
    ):
        raise RuntimeError("Use CPU JAX float64 with compilation and assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limits", action="store_true", help="Probe cancellation outside the proved grid bound"
    )
    high, low = (110, 55) if parser.parse_args().limits else (103, 52)
    signed = folds(high, low)
    activities = weighted()
    rates = routes(high, low)
    ok = all(r["exact"] == r["permutations"] and r["bitwise"] for r in signed) and all(
        r["passed"] for r in rates
    )
    print(
        json.dumps(
            dict(
                passed=ok,
                absolute_ticks=2 ** (high + 1) + 2 ** (low + 1) + 1,
                folds=signed,
                logs=activities,
                routes=rates,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(int(not ok))
