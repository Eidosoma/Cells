"""Diagnose the two projected balances in BindingProjection.lean.

Read binding_reference.py --rays output. No engine imports or fitted
constants. Check a hypothetical rounded direction and its rounded form
products against each saved positive return. Refusals provide no trial
vector. The strict sign and positive-root tests stay in the original
reader. This check reports only the two directions above denominator 256.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from pathlib import Path

# (release counts, denominator, common binary scale, relative error excluded)
CASES = (((7, 10, 11), 257, 54, Q(57, 1000)), ((7, 9, 13), 271, 55, Q(2, 5)))
TAU = Q(1, 10**9)


def bound(k, den, exponent, epsilon):
    """Build the two exact scaled inequalities from the input counts alone."""
    w = tuple(math.lcm(*k) // n for n in k)
    assert sum(w) == den
    direction = [Q(float(Q(i, den))) for i in w]
    v = [int(d * 2**exponent) for d in direction]
    assert all(d == Q(z, 2**exponent) for d, z in zip(direction, v, strict=True))
    g = [n * z for n, z in zip(k, v, strict=True)]
    h = [int(float(z)) for z in g]
    high = max(h)
    edge = (-k[0] / 4, -k[1] / 4, -k[2] / 2)
    t = tuple(map(Q, (*edge[:2], math.nextafter(edge[2], math.inf))))
    room = 1 + sum(a / n for a, n in zip(t, k, strict=True))
    margin = high + sum(z * a for z, a in zip(v, t, strict=True))
    # Exact dot products on these stored weights still miss zero at the edge.
    exact_edge = max(g) + sum(z * Q(a) for z, a in zip(v, edge, strict=True))
    assert exact_edge > 0 and room > 0 and margin > 0
    slack = [high - z for z in h]
    floor = sum(s * (-a / n - TAU) for s, a, n in zip(slack, t, k, strict=True))
    upper = ((1 + TAU) * margin - floor) / min(g)
    needed = (1 - epsilon) * (room - (k[2] * room) ** k[2])
    assert upper < needed
    return dict(
        counts=k,
        denominator=den,
        exponent=exponent,
        direction=v,
        products=g,
        rounded_products=h,
        boundary_margin_exact_products=str(exact_edge / 2**exponent),
        free_share_cap=str(upper / room),
        free_share_needed=str(needed / room),
        excludes_relative_error_at_most=str(epsilon),
    ), (t, w, room, margin)


def assess(free, case, inputs):
    if free is None:
        return dict(verdict="refused")
    if len(free) != 3 or not all(type(z) is float and math.isfinite(z) and z > 0 for z in free):
        raise ValueError("expected three finite positive free concentrations")
    t, _, room, margin = inputs
    k, v, h = (case[key] for key in ("counts", "direction", "rounded_products"))
    y = tuple(map(Q, free))
    weights = [a ** (-n) for a, n in zip(y, k, strict=True)]
    base = 1 / (1 + sum(weights))
    p = [base * z for z in weights]
    components = max(abs((z - a) / n - u) for z, a, n, u in zip(y, t, k, p, strict=True))
    total = max(h) * base + sum(
        d * z + (max(h) - r) * u for d, z, r, u in zip(v, y, h, p, strict=True)
    )
    # The theorem needs only the upper bound. Retain the signed residual.
    error = total / margin - 1
    conflict = components <= TAU and error <= TAU
    share = sum(z / n for z, n in zip(y, k, strict=True)) / room
    return dict(
        verdict="contradicted" if conflict else "outside_hypotheses",
        divided_residual_mM=float(components),
        projected_relative_residual=float(error),
        free_share=float(share),
    )


def report(rows):
    """Use only the two higher neighbors and the production concentrations."""
    results = []
    for spec in CASES:
        case, inputs = bound(*spec)
        targets, weights = inputs[:2]
        observations = {}
        for row in rows:
            if tuple(row["counts"]) != spec[0] or tuple(row["totals_mM"]) != targets:
                continue
            name = row["backend"]
            if (
                name in observations
                or row["denominator"] != spec[1]
                or tuple(row["weights"]) != weights
            ):
                raise ValueError("duplicate or altered direction")
            native = row["native"]
            if native["valid"] is not (native["free_mM"] is not None):
                raise ValueError("validity and returned concentrations disagree")
            observations[name] = assess(native["free_mM"], case, inputs)
        if set(observations) != {"numpy", "jax_jit_cpu"}:
            raise ValueError("expected both higher-neighbor returns or refusals")
        results.append(dict(**case, observations=observations))
    conflicts = sum(
        row["verdict"] == "contradicted"
        for case in results
        for row in case["observations"].values()
    )
    return dict(allowance=str(TAU), cases=results, contradictions=conflicts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rays", type=Path, help="JSON from binding_reference.py --rays")
    args = parser.parse_args()
    try:
        result = report(json.loads(args.rays.read_text())["rows"])
    except (KeyError, OSError, TypeError, ValueError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(1 if result["contradictions"] else 0)
