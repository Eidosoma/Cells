"""Try a scalar correction on the saved one-site binding reads.

Inputs are the default and --mixtures reports of binding_free_pool.py and
the --equal report of binding_voxel_lag.py. The candidate gets only B, T,
the log weights and the original empty binder. Check the new free logs
and the separately evaluated concentrations against an interval computed
at that trial. For symmetric inputs, feed the logs to the unmodified lag
kernel. This diagnostic never replaces the recorded voxel result.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from binding_free_pool import CASES
from binding_inverse import TOL, lag, layout
from binding_residual import BACKENDS, assess, bounds, exp_range, number, outward, report
from binding_voxel_lag import BUDGET, EQUAL

from cells.laws.reactions import rapid_binding as kernel

LIMIT = Q(1, 1000)
STEPS = 16


def refine(binder, totals, logs, trial, *, xp):
    """Newton for one empty form and one exclusive bound form per ligand."""
    # Subtracting the rounded sum of the totals loses the two small imbalances.
    excess = kernel._exact_sum_axis0(xp.concatenate((binder, -totals)), xp=xp)
    weights = xp.exp(logs)

    def step(_, t):
        den = 1 + weights * t
        free = totals / den
        slope = 1 + xp.sum(weights * free / den)
        new = t + ((excess - t) + xp.sum(free)) / slope
        return xp.where((new > 0) & (new <= binder[0]), new, t / 2)

    if xp is jnp:
        trial = jax.lax.fori_loop(0, STEPS, step, trial)
    else:
        for i in range(STEPS):
            trial = step(i, trial)
    u = xp.log(totals / (1 + weights * trial))
    return trial, u, xp.exp(u)


def enclose_lag(weight, free, drive):
    """BindingEqualDrive.trial_bounds in pX, with a checked log 10 bracket."""
    c = Q("2.30258509299404568401799145468436420760")
    d = c + Q(1, 10**38)
    if not exp_range(c)[1] < 10 < exp_range(d)[0]:
        raise ArithmeticError("invalid base conversion")
    k, m = exp_range(number(weight))
    a, z = free
    t = number(drive)
    lo = (k / (m + (1 + 2 * m * z) ** 2)) ** 2 * (1 / z + 2 * k) * t / d
    hi = (m / (k + (1 + 2 * k * a) ** 2)) ** 2 * (1 / a + 2 * m) * t / c
    if not 0 <= lo <= hi or lo <= LIMIT < hi:
        raise ArithmeticError("lag decision unresolved")
    return (lo, hi), hi <= LIMIT


def symmetric(row, trial, logs, call, recorded):
    """Check all seven layouts, including signed drives in both orders."""
    s = row["log_weights"][0]
    net = layout(float(s))
    original, other = (number(x["log_free"]) for x in row["ligands"])
    if original != other or logs[0] != logs[1]:
        raise ValueError("symmetric case requires equal returned logs")
    root = bounds(1, row["totals_mM"], row["log_weights"], trial)[2][0]
    t = dict(EQUAL)[s]
    values = {}
    for rate in (0.0, t, 2 * t, -2 * t):
        v = np.asarray(call(logs[:, None], np.ones((1, 1)), np.full((2, 1), rate), net))
        if v.shape != (2, 1) or not np.isfinite(v).all():
            raise ValueError("invalid lag vector")
        values[rate] = tuple(float(y) / math.log(10) for y in v[:, 0])
    for drives in ((0.0,), (t,), (2 * t,), (0.0, t), (t, 0.0), (t, -2 * t), (-2 * t, t)):
        key = (row["backend"], s, drives)
        source = recorded.pop(key)
        magnitude = max(map(abs, drives))
        (lo, hi), expected = enclose_lag(s, root, magnitude)
        before, predicts = enclose_lag(s, exp_range(original), magnitude)
        after, corrected = enclose_lag(s, exp_range(number(float(logs[0]))), magnitude)
        if source["expect_accept"] is not expected or type(source["accepted"]) is not bool:
            raise ValueError("budget or layout mismatch")
        measured = max(abs(y) for q in drives for y in values[q])
        within = True
        for q in drives:
            (a, b), _ = enclose_lag(s, root, abs(q))
            for y in values[q]:
                signed = Q(y if q >= 0 else -y)
                within &= (1 - Q(float(TOL))) * b <= signed <= (1 + Q(float(TOL))) * a
        yield dict(
            backend=key[0],
            log_weight=s,
            drives_fmol_s=drives,
            true_pX=outward(lo, hi),
            original_log_pX=outward(*before),
            refined_log_pX=outward(*after),
            signed_pX=[values[q] for q in drives],
            direct_pX=measured,
            original_decision=source["accepted"],
            expected_decision=expected,
            explained=source["accepted"] is predicts,
            passed=within and corrected == expected and (measured <= BUDGET) == expected,
        )


def run(synthetic, mixtures, equal):
    if not report(synthetic, mixtures)["passed"]:
        raise ValueError("inconsistent input reports")
    cases = {(tuple(x["totals_mM"]), tuple(x["log_weights"])) for x in synthetic["rows"]}
    lag_rows = equal["rows"]
    recorded = {(x["backend"], x["log_weight"], tuple(x["x_drives_fmol_s"])): x for x in lag_rows}
    if cases != set(CASES) or len(recorded) != len(lag_rows) or equal["budget_pX"] != BUDGET:
        raise ValueError("unexpected free or lag cases")
    concentrations, decisions = [], []
    sources = synthetic["rows"] + [r for g in mixtures["studies"].values() for r in g["rows"]]
    for name, xp in zip(BACKENDS, (np, jnp), strict=True):
        solve, call = partial(refine, xp=xp), partial(lag, xp=xp)
        if xp is jnp:
            solve, call = jax.jit(solve), jax.jit(call)
        for row in sources:
            if row["backend"] != name:
                continue
            total, weights = row["totals_mM"], row["log_weights"]
            trial, logs, free = solve(
                np.array([row["binder_mM"]]),
                np.array(total, dtype=float),
                np.array(weights, dtype=float),
                np.float64(row["empty_trial_mM"]),
            )
            logs = np.asarray(logs)
            ligands = [
                dict(log_free=float(u), exported_mM=float(a))
                for u, a in zip(logs, free, strict=True)
            ]
            check = assess(dict(row, empty_trial_mM=float(trial), ligands=ligands))
            ok = all(
                x[k]["status"] == "within" for x in check["ligands"] for k in ("log", "exported")
            )
            concentrations.append(
                dict(
                    backend=name,
                    binder_mM=row["binder_mM"],
                    totals_mM=total,
                    log_weights=weights,
                    trial_mM=float(trial),
                    readings=ligands,
                    **check,
                    passed=ok,
                )
            )
            if row["binder_mM"] == 1 and total == [0.5, 0.5] and weights[0] == weights[1]:
                decisions.extend(symmetric(row, float(trial), logs, call, recorded))
    if recorded:
        raise ValueError("unmatched voxel layouts")
    return dict(
        check="one-site trial refinement and direct lag at refined logs",
        steps=STEPS,
        concentrations=concentrations,
        decisions=decisions,
        explanations_match=all(r["explained"] for r in decisions),
        passed=all(r["passed"] for r in concentrations + decisions),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("CPU binary64 required")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("synthetic", "mixtures", "equal"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(*(json.loads(p.read_text()) for p in (args.synthetic, args.mixtures, args.equal)))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
