"""Does the inverse retain the common response lost by the stored Hessian?

Use the five prescribed two-release inputs of binding_response --curvature.
Compare the sum S of the exported ligand inverse entries with the exact
inverse sum. Only at the two weak inputs is 4/S also tested as an estimate
of the common response. Sums and ratios of the exported words are exact
rationals. Volume 1 pL makes the mM and fmol numerical values coincide.
"""

import json
import math
from fractions import Fraction as Q
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from binding_resolution import ERROR, LOGS, TICK, E, reference

from cells.laws.reactions import rapid_binding as kernel

TOL = Q(1, 2**45)
WEAK_BOUND = (TOL + TICK) / (1 - TOL)


def inverse_sum(u, v):
    """Enclose S = (4c+a+b)/(c(a+b)+ab) using positive terms only.

    For weights 1,1/x,1/y the cross magnitude is c = xy/(x+y+xy)^2,
    row sums a = x+yc and b = y+xc. All logs are negative integers.
    """
    x, y = (E + ERROR) ** u, (E + ERROR) ** v
    x_hi, y_hi = (E - ERROR) ** u, (E - ERROR) ** v
    c = x * y / (x_hi + y_hi + x_hi * y_hi) ** 2
    c_hi = x_hi * y_hi / (x + y + x * y) ** 2
    a, b = x + y * c, y + x * c
    a_hi, b_hi = x_hi + y_hi * c_hi, y_hi + x_hi * c_hi
    lo = (4 * c + a + b) / (c_hi * (a_hi + b_hi) + a_hi * b_hi)
    hi = (4 * c_hi + a_hi + b_hi) / (c * (a + b) + a * b)
    qlo, qhi, _ = reference(u, v)
    assert 0 < lo <= hi and (a + b, a_hi + b_hi) == (qlo, qhi)
    if max(u, v) <= -40:
        assert c > Q(1, 8) and qhi < TICK / 2
    return (lo, hi), (qlo, qhi)


def observe(u, total, beta, counts, present, *, xp):
    held = xp.ones_like(u, dtype=bool)
    member = xp.ones_like(total, dtype=bool)
    _, forms = kernel.speciation(u, total, beta, counts, present, xp=xp)
    d, keep = kernel.free_log_sensitivity_block(
        u,
        forms[:, 0],
        beta,
        counts,
        present,
        held,
        member,
        xp.ones_like(u[0]),
        xp.arange(3),
        3,
        xp=xp,
    )
    h = kernel._hessian(u, total, beta, counts, present, held, xp=xp)
    return d[:2, :2], keep, h


def error(value, limits):
    return max(abs(value / endpoint - 1) for endpoint in limits)


def compare(logs, data, ref):
    inverse, keep, h = data
    if not keep.all() or not np.isfinite(inverse).all() or not np.isfinite(h).all():
        return dict(logs=logs, passed=False, error="nonfinite or masked read")
    s = sum(map(Q, inverse.ravel().tolist()))
    q = sum(map(Q, h.ravel().tolist()))
    if s <= 0:
        return dict(logs=logs, passed=False, error="nonpositive inverse sum")
    s_range, q_range = ref
    weak = max(logs) <= -40
    err = error(s, s_range)
    estimate = 4 / s
    gap = error(estimate, q_range)
    return dict(
        logs=logs,
        stored_hessian_sum_mM=float(q),
        stored_inverse_per_fmol=inverse.tolist(),
        sum_per_fmol=float(s),
        sum_relative_error_upper=math.nextafter(float(err), math.inf),
        response_mM=float(sum(q_range) / 2),
        reciprocal_mM=float(estimate),
        reciprocal_relative_error_upper=math.nextafter(float(gap), math.inf),
        weak=weak,
        passed=err <= TOL and (not weak or gap <= WEAK_BOUND),
    )


def report():
    forms = (("B", (), 0.0), ("BX", (("X", -1),), 0.0), ("BY", (("Y", -1),), 0.0))
    net = kernel.network(("X", "Y"), (("B", forms, 1.0, (("X", 1.0), ("Y", 1.0))),))
    logs = np.array(LOGS, dtype=float).T.copy()
    args = (logs, np.ones((1, len(LOGS))), net["log_beta"], net["counts"], net["present"])
    refs = [inverse_sum(*pair) for pair in LOGS]
    rows = []
    for backend, run in (
        ("numpy", partial(observe, xp=np)),
        ("jax_jit_cpu", jax.jit(partial(observe, xp=jnp))),
    ):
        matrices = tuple(map(np.asarray, run(*args)))
        for i, pair in enumerate(LOGS):
            data = tuple(a[..., i] for a in matrices)
            rows.append(dict(backend=backend, **compare(pair, data, refs[i])))
    return dict(
        check="two-release inverse sum at 1 pL",
        sum_relative_limit=float(TOL),
        weak_relative_limit=str(WEAK_BOUND),
        rows=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("the reference requires Python assertions")
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    result = report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
