"""Maximum first-order lag and its decision for one buffered 1 pL voxel.

The two ligands each have 0.5 fmol total. Each drive (t,-t,0) in
fmol/s leaves the binder total fixed. Use the equilibrium lag gain
from binding_inverse, independently of the voxel's equilibrium read.
The paired cases test both orders of rates at the same voxel state.
"""

import json
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from binding_inverse import TOL, equilibrium, layout

from cells.laws.reactions import rapid_binding
from cells.numerics import continuum_grid as grid

BUDGET = 0.001
CASES = ((0, 2.0**-9), (80, 2.0**-126))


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


def check(run, net, amounts, gain, drives):
    expected = max(map(abs, drives)) * gain / math.log(10)
    row = dict(x_drives_fmol_s=drives, reference_pX=expected, expect_accept=expected <= BUDGET)
    rates = [np.array([t, -t, 0.0]).reshape(amounts.shape) for t in drives]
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


def report():
    assert rapid_binding.LAG_BUDGET_PX == BUDGET
    amounts = np.array([0.5, 0.5, 1.0]).reshape(3, 1, 1, 1)
    rows = []
    for backend, run in (
        ("numpy", partial(observe, xp=np)),
        ("jax_jit_cpu", jax.jit(partial(observe, xp=jnp))),
    ):
        for s, t in CASES:
            net = layout(float(s))
            gain = equilibrium(s)["lag_gain"]
            assert t * gain / math.log(10) < BUDGET < 2 * t * gain / math.log(10)
            # Exercise both orderings above and below the limit.
            for drives in ((0.0,), (t,), (2 * t,), (0.0, t), (t, 0.0), (t, -2 * t), (-2 * t, t)):
                case = check(run, net, amounts, gain, drives)
                rows.append(dict(backend=backend, log_weight=s, **case))
    return dict(
        check="maximum lag in one buffered voxel",
        budget_pX=BUDGET,
        relative_limit=float(TOL),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("this reader requires Python assertions")
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    result = report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
