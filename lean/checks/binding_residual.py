"""Bound each free concentration from one residual in saved binding reads.

Run on the two JSON reports of binding_free_pool.py (default and --mixtures).
No engine import or root solve. The new estimate reads only totals, log
weights, empty binder t and the reported concentrations. Compare with the
earlier classifications only after independently bounding each ratio.
"""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from pathlib import Path

from binding_pivot import exponential

LIMIT = Q(1, 10**13)
BACKENDS = ("numpy", "jax_jit_cpu")


def number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("expected a finite reading")
    return Q(x)


@cache
def exp_range(u):
    """Use the alternating series at half the magnitude, then square."""
    if u == 0:
        return Q(1), Q(1)
    lo, hi = exponential(-abs(u) / 2)
    return (lo**2, hi**2) if u < 0 else (1 / hi**2, 1 / lo**2)


def bounds(binder, totals, logs, trial):
    """The true empty amount b satisfies (b-t)/b <= score <= (b-t)/t."""
    b, t = number(binder), number(trial)
    amounts = tuple(map(number, totals))
    weights = tuple(exp_range(number(w)) for w in logs)
    if not amounts or len(weights) != len(amounts) or not 0 < t <= b or min(amounts) <= 0:
        raise ValueError("expected positive totals and a positive empty binder within supply")

    def free(i, empty, side):
        return amounts[i] / (1 + weights[i][side] * empty)

    # Form B - sum(T) exactly, including the sign of a sub-ulp excess.
    lo = hi = b - sum(amounts) - t
    dmin = dmax = t
    for i, (k, h) in enumerate(weights):
        x, y = free(i, t, 1), free(i, t, 0)
        lo += x
        hi += y
        dmin += t * k * x / (1 + h * t)
        dmax += t * h * y / (1 + k * t)
    lower = min(lo / dmin, lo / dmax)
    upper = max(hi / dmin, hi / dmax)
    left = max(Q(0), t * (1 + lower))
    right = min(b, t / (1 - upper)) if upper < 1 else b
    if not 0 <= left <= right <= b:
        raise ArithmeticError("empty or invalid physical interval")
    limits = [(free(i, right, 1), free(i, left, 0)) for i in range(len(amounts))]
    return (lower, upper), (left, right), limits


def outward(lo, hi):
    return [
        0.0 if lo == 0 else math.nextafter(float(lo), -math.inf),
        0.0 if hi == 0 else math.nextafter(float(hi), math.inf),
    ]


def classify(observed, reference):
    a, b = observed
    x, y = reference
    lo, hi = a / y, b / x
    if lo >= 1 - LIMIT and hi <= 1 + LIMIT:
        status = "within"
    elif hi < 1 - LIMIT or lo > 1 + LIMIT:
        status = "outside"
    else:
        status = "unresolved"
    return dict(status=status, ratio=outward(lo, hi))


def assess(row):
    if row["accepted"] is not True:
        raise ValueError("the residual check needs a returned equilibrium")
    score, empty, limits = bounds(
        row["binder_mM"], row["totals_mM"], row["log_weights"], row["empty_trial_mM"]
    )
    pairs = []
    for item, ref in zip(row["ligands"], limits, strict=True):
        x = number(item["exported_mM"])
        if x <= 0:
            raise ValueError("expected positive free concentrations")
        pairs.append(
            dict(
                log=classify(exp_range(number(item["log_free"])), ref),
                exported=classify((x, x), ref),
                free_mM=outward(*ref),
            )
        )
    return dict(score=outward(*score), empty_mM=outward(*empty), ligands=pairs)


def report(synthetic, mixtures):
    """Require both backends, each input once, and agreement on both reads."""
    if synthetic["free_relative_limit"] != float(LIMIT):
        raise ValueError("unexpected comparison limit")
    groups = {"synthetic": synthetic["rows"]}
    data = json.loads(
        Path(__file__).with_name("data").joinpath("competitive_binding.json").read_text()
    )
    if mixtures["studies"].keys() != data.keys():
        raise ValueError("unexpected mixture series")
    for key in data:
        groups[key] = mixtures["studies"][key]["rows"]
    output = []
    for group, rows in groups.items():
        inputs = {name: set() for name in BACKENDS}
        for row in rows:
            name = row["backend"]
            key = (row["binder_mM"], tuple(row["totals_mM"]), tuple(row["log_weights"]))
            if name not in inputs or key in inputs[name]:
                raise ValueError("unknown backend or duplicate input")
            inputs[name].add(key)
            result = assess(row)
            correct = True
            for observation, pair in zip(row["ligands"], result["ligands"], strict=True):
                old = observation["status"]
                correct &= (
                    old in ("within", "outside")
                    and pair["log"]["status"] == pair["exported"]["status"] == old
                )
            output.append(
                dict(
                    group=group,
                    backend=name,
                    binder_mM=key[0],
                    totals_mM=key[1],
                    log_weights=key[2],
                    **result,
                    matches=correct,
                )
            )
        a, b = inputs.values()
        if a != b:
            raise ValueError("missing or unpaired inputs")
        if group == "synthetic":
            if len(a) != 9 or any(item[0] != 1 for item in a):
                raise ValueError("expected nine trials with 1 mM binder")
        else:
            weights = tuple(math.log(k / 1000) for k in data[group]["association_per_M"])
            expected = {
                (host, tuple(totals), weights)
                for host, *totals in data[group]["mixtures_host_first_mM"]
            }
            if a != expected:
                raise ValueError("unexpected mixture totals or log weights")
    counts = Counter(
        result[k]["status"]
        for row in output
        for result in row["ligands"]
        for k in ("log", "exported")
    )
    return dict(
        check="agreement of the single-residual and equilibrium interval tests",
        counts=counts,
        rows=output,
        passed=all(row["matches"] for row in output),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("mixtures", type=Path)
    args = parser.parse_args()
    result = report(json.loads(args.synthetic.read_text()), json.loads(args.mixtures.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
