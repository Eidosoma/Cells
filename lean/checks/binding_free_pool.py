"""Free concentration accuracy for a single finite competitive binding site.

For each accepted log, compare both exp(log) and the free concentration
exported by speciation with an independent one-dimensional enclosure.
The 1e-13 relative target here concerns the free species. The engine's
own stopping rule concerns total inventories and remains a separate flag.
All input concentrations are in mM. The default uses 1 mM binder.
--mixtures transfers separately measured affinity estimates to two
published NMR series. Only the order of the two ligands is compared.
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
from binding_inverse import read, sqrt_lo
from binding_trial import exp_interval

from cells.laws.reactions import rapid_binding as kernel

TARGET = Q(1, 10**13)
# Totals, then log coefficients at 1 mM. The first two repeat binding_inverse --lag.
CASES = (
    ((0.5, 0.5), (0, 0)),
    ((0.5, 0.5), (80, 80)),
    ((0.75, 0.25), (0, 8)),
    ((0.25, 0.5), (4, 7)),
    ((0.5, 0.75), (8, 4)),
    ((0.25, 0.75), (79, 80)),
    ((0.25, 0.5, 0.25), (1, 2, 3)),
    ((math.nextafter(0.5, 0.0), 0.5), (80, 80)),
    ((math.nextafter(0.5, 1.0), 0.5), (80, 80)),
)


def direct_interval(t, kl, kh, excess):
    """Outward bounds on empty binder from the totals alone.

    Form the excess as an exact dyadic difference. Summing the two
    machine totals first would erase both neighbors of 0.5 mM.
    """
    zmin = sum(x / k for x, k in zip(t, kh, strict=True))
    zmax = sum(x / k for x, k in zip(t, kl, strict=True))
    d, big = 1 / max(kh), 1 / min(kl)
    if excess == 0:
        return sqrt_lo(zmin) - big / 2, zmax / sqrt_lo(zmax)
    left = (excess - big + sqrt_lo((excess + big) ** 2 + 4 * zmin)) / 2
    disc = (excess + d) ** 2 + 4 * zmax
    right = (excess - d + disc / sqrt_lo(disc)) / 2
    return left, right


def enclose(totals, logs, trial, binder=1):
    """Use the empty binder b. Verify both final signs without relying on the trial."""
    t, binder = tuple(map(Q, totals)), Q(binder)
    kl, kh = zip(*(exp_interval(Q(s)) for s in logs), strict=True)

    def free(k, b):
        return tuple(x / (1 + z * b) for x, z in zip(t, k, strict=True))

    def available(k, b):
        return binder - sum(t) + sum(free(k, b))

    # Decreasing in both arguments. Round the trial bracket outward to
    # dyadics to keep every later bisection step cheap and exact.
    grid = 2**240

    def outward(lo, hi):
        return Q(math.floor(grid * lo), grid), Q(math.ceil(grid * hi), grid)

    excess = binder - sum(t)
    left, right = direct_interval(t, kl, kh, excess)
    direct = 0 < left <= right <= (1 + Q(1, 10**17)) * left
    if direct:
        lo, hi = outward(left, right)
    else:
        low, high = available(kh, trial), available(kl, trial)
        lo, hi = outward(max(0, min(trial, low)), min(binder, max(trial, high)))

        # F(trial) - trial = (root - trial) * factor. Use the previous
        # bracket for both factors. The residual may straddle zero.
        def factor(n, k, b):
            return 1 + sum(
                m * x / (1 + z * b) for m, x, z in zip(n, free(k, trial), k, strict=True)
            )

        f, g = factor(kl, kh, hi), factor(kh, kl, lo)
        assert 1 <= f <= g
        m, n = low - trial, high - trial
        lo, hi = outward(max(lo, trial + min(m / f, m / g)), min(hi, trial + max(n / f, n / g)))
    for steps in range(241):
        if hi - lo <= lo / 10**17:
            break
        if steps == 240:
            raise ArithmeticError("unresolved empty binder interval")
        mid = (lo + hi) / 2
        lower, upper = available(kh, mid), available(kl, mid)
        if lower >= mid:
            lo = mid
        elif upper <= mid:
            hi = mid
        else:
            lo, hi = max(lo, lower), min(hi, upper)
    assert 0 < lo <= hi <= binder and lo <= available(kh, lo) and available(kl, hi) <= hi
    bounds = tuple(zip(free(kh, hi), free(kl, lo), strict=True))
    assert all(0 < a <= b <= (1 + Q(1, 10**16)) * a for a, b in bounds)
    return bounds, dict(
        excess_mM=str(excess), empty_mM=[str(lo), str(hi)], square_root=direct, steps=steps
    )


def interval(lo, hi):
    return [math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)]


def inventory_error(totals, logs, u, binder=1):
    """Maximum error relative to each input total, reevaluated at the exported logs."""
    weights = [exp_interval(Q(s) + Q(y)) for s, y in zip(logs, u, strict=True)]
    zl, zh = (1 + sum(side) for side in zip(*weights, strict=True))
    errors = []
    for t, y, (wl, wh) in zip(totals, u, weights, strict=True):
        xl, xh = exp_interval(Q(y))
        errors.extend(
            (
                abs((xl + Q(binder) * wl / zh) / Q(t) - 1),
                abs((xh + Q(binder) * wh / zl) / Q(t) - 1),
            )
        )
    return math.nextafter(float(max(errors)), math.inf)


def compare(bounds, u, x):
    # Enclose the exact exponential of the log and the binary speciation result.
    lo, hi = bounds
    a, b = exp_interval(Q(u))
    lower, upper = min(a, Q(x)) / hi, max(b, Q(x)) / lo
    if 1 - TARGET <= lower <= upper <= 1 + TARGET:
        status = "within"
    elif upper < 1 - TARGET or lower > 1 + TARGET:
        status = "outside"
    else:
        status = "unresolved"
    return dict(
        log_free=u,
        exported_mM=x,
        reference_mM=interval(lo, hi),
        ratio=interval(lower, upper),
        status=status,
    )


def case(solve, totals, logs, binder=1.0):
    names = tuple("XYZ"[: len(totals)])
    forms = (("B", (), 0.0),) + tuple(
        (f"B{s}", ((s, 1),), float(v)) for s, v in zip(names, logs, strict=True)
    )
    net = kernel.network(names, (("B", forms, 1.0, tuple((s, 1.0) for s in names)),))
    assert net.pop("path") == "newton"
    held, cl, cb = kernel.connected_sets(np.ones((1, 1), dtype=bool), net["counts"])
    net.update(held=held, cl=cl, cb=cb)
    assert held.all() and net["present"].all()
    assert np.array_equal(net["counts"][0, 1:], np.eye(len(names)))
    assert np.array_equal(net["log_beta"][0], (0, *logs))
    u, ok, x, f = map(np.asarray, solve(np.array(totals)[:, None], np.array([[binder]]), net))
    row = dict(totals_mM=totals, binder_mM=binder, log_weights=logs, accepted=bool(ok[0]))
    if not ok[0] or not all(np.isfinite(a).all() for a in (u, x, f)) or f[0, 0, 0] < 0:
        return dict(**row, passed=False, error="refused or invalid read")
    trial = float(f[0, 0, 0])
    bounds, cert = enclose(totals, logs, Q(trial), binder)
    ligands = [compare(bound, float(u[i, 0]), float(x[i, 0])) for i, bound in enumerate(bounds)]
    return dict(
        **row,
        relative_to_input_totals_upper=inventory_error(totals, logs, u[:, 0].tolist(), binder),
        bound_mM=f[0, 1:, 0].tolist(),
        empty_trial_mM=trial,
        certificate=cert,
        ligands=ligands,
        passed=all(c["status"] == "within" for c in ligands),
    )


def readers():
    return (
        ("numpy", partial(read, xp=np)),
        ("jax_jit_cpu", jax.jit(partial(read, xp=jnp))),
    )


def mixtures():
    """Report one NMR selectivity per study regardless of the number of mixtures."""
    path = Path(__file__).with_name("data") / "competitive_binding.json"
    studies = json.loads(path.read_text(encoding="utf-8"))
    results = {}
    for key, study in studies.items():
        logs = [math.log(k / 1000) for k in study["association_per_M"]]
        rows = []
        for backend, solve in readers():
            for binder, *totals in study["mixtures_host_first_mM"]:
                row = case(solve, totals, logs, binder)
                if "ligands" in row:
                    x, y = (c["exported_mM"] for c in row["ligands"])
                    bx, by = row["bound_mM"]
                    if min(x, y, bx, by) > 0:
                        row["selectivity"] = (bx / x) / (by / y)
                rows.append(dict(backend=backend, **row))
        expected = study["nmr_ratio"]
        same = all((r.get("selectivity", 1) - 1) * (expected - 1) > 0 for r in rows)
        results[key] = dict(
            nmr_ratio=expected,
            rows=rows,
            same_preference=same,
            resolved=all(r["passed"] for r in rows),
        )
    return dict(
        check="within-study ligand preference in competitive mixtures",
        studies=results,
        passed=all(s["same_preference"] and s["resolved"] for s in results.values()),
    )


def report():
    rows = []
    for backend, solve in readers():
        for totals, logs in CASES:
            rows.append(dict(backend=backend, **case(solve, totals, logs)))
    return dict(
        check="relative free concentration at 1 mM binder",
        free_relative_limit=float(TARGET),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("the reference requires Python assertions")
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixtures", action="store_true", help="compare NMR ligand preference")
    result = mixtures() if parser.parse_args().mixtures else report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
