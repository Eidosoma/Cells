"""Maximum first-order lag and its decision for one buffered 1 pL voxel.

The two ligands each have 0.5 fmol total. Each drive (t,-t,0) in
fmol/s leaves the binder total fixed. Use the equilibrium lag gain
from binding_inverse, independently of the voxel's equilibrium read.
The paired cases test both orders of rates at the same voxel state.
--equal applies (t,t,0) instead, with its own equilibrium drift. For each
single rate report the lag kernel at the true logs as a control. Only the
unmodified end-to-end voxel read counts towards the primary result.
"""

import argparse
import json
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from binding_inverse import TOL, equilibrium, lag, layout, response

from cells.laws.reactions import rapid_binding
from cells.numerics import continuum_grid as grid

BUDGET = 0.001
CASES = ((0, 2.0**-9), (80, 2.0**-126))
EQUAL = ((0, 2.0**-8), (80, 2.0**-124))


def observe(net, amounts, rate, extra, *, xp):
    params = grid.BufferedClosureParams(
        is_general=True,
        is_b4=xp.asarray(False),
        lig_idx=xp.array([0, 1]),
        bind_idx=xp.array([2]),
        unheld_idx=xp.zeros((0,), dtype=xp.int64),
        k_mM=xp.ones(1),
        k_on=xp.ones(1),
        mu_base_prime=xp.zeros(1),
        comp_l=net["cl"][:, :, 0],
        comp_b=net["cb"][:, :, 0],
        **{k: v for k, v in net.items() if k not in ("cl", "cb", "held")},
    )
    return grid.buffered_voxel_lag_check(
        amounts, rate, 1.0, params, extra_rate_amounts_per_s=extra, xp=xp
    )


def check(run, net, amounts, gain, drives, sign=-1):
    expected = max(map(abs, drives)) * gain / math.log(10)
    row = dict(x_drives_fmol_s=drives, reference_pX=expected, expect_accept=expected <= BUDGET)
    rates = [np.array([t, sign * t, 0.0]).reshape(amounts.shape) for t in drives]
    try:
        lag, accepted = run(net, amounts, rates[0], rates[1] if len(rates) == 2 else None)
    except np.linalg.LinAlgError as exc:
        return dict(**row, error=str(exc), passed=False)
    lag = float(lag)
    return dict(
        **row,
        observed_pX=lag if math.isfinite(lag) else str(lag),
        accepted=bool(accepted),
        passed=bool(abs(lag - expected) <= TOL * expected)
        and bool(accepted) == row["expect_accept"],
    )


def report(*, equal=False):
    assert rapid_binding.LAG_BUDGET_PX == BUDGET
    amounts = np.array([0.5, 0.5, 1.0]).reshape(3, 1, 1, 1)
    rows = []
    controls = []
    cases = EQUAL if equal else CASES
    for backend, xp in (("numpy", np), ("jax_jit_cpu", jnp)):
        run, direct = partial(observe, xp=xp), partial(lag, xp=xp)
        if xp is jnp:
            run, direct = jax.jit(run), jax.jit(direct)
        for s, t in cases:
            net = layout(float(s))
            ref = equilibrium(s)
            gain = ref["lag_gain"]
            if equal:
                # At equilibrium b = 2x, p = 1/2-x. The fraction of the
                # drive going to either bound form is p/(1-x). J = 2x².
                x = ref["free_mM"]
                gain = ((0.5 - x) / (1 - x)) ** 2 / (2 * x**2)
                u = np.full((2, 1), math.log(x))
                for drive in (0.0, t, 2 * t):
                    rate = np.full_like(u, drive)
                    control = response(direct, (u, np.ones((1, 1)), rate, net), rate * gain)
                    controls.append(
                        dict(backend=backend, log_weight=s, drive_fmol_s=drive, **control)
                    )
            assert t * gain / math.log(10) < BUDGET < 2 * t * gain / math.log(10)
            # Exercise both orderings above and below the limit.
            for drives in ((0.0,), (t,), (2 * t,), (0.0, t), (t, 0.0), (t, -2 * t), (-2 * t, t)):
                case = check(run, net, amounts, gain, drives, 1 if equal else -1)
                rows.append(dict(backend=backend, log_weight=s, **case))
    result = dict(
        check="maximum lag in one buffered voxel",
        budget_pX=BUDGET,
        relative_limit=float(TOL),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )
    if equal:
        result.update(
            check="maximum lag in one buffered voxel under equal ligand drives",
            prescribed_logs=controls,
            prescribed_passed=all(r["passed"] for r in controls),
        )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("this reader requires Python assertions")
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal", action="store_true", help="drive both ligands together")
    result = report(equal=parser.parse_args().equal)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
