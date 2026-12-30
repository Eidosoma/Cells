"""Can the 65-form step be certified at the *stored* trial point?

Use engine residuals, responses, solves and objectives, then select a trial
outside the engine. Compare the usual Armijo ladder alone with a shortcut
restricted to a unit span of projected log weights. Check the actual stored
displacements by outward rational arithmetic. For the engine verdict run
binding_ladder.py separately.
"""

import json
import math
from fractions import Fraction as Q
from functools import cache, partial
from itertools import product

import binding_ladder as ladder
import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions import rapid_binding as kernel

BINDERS = ladder.TOTALS
STEPS = tuple(2.0**-i for i in range(10))
# Unconverged perturbations of both signs spanning the objective noise floor.
OFFSETS = tuple(s * 2.0**-k for k, s in product(range(12, 43), (-1, 1)))
# A scalar point found during a separate search over 768 perturbed starts.
# It need not occur along a trajectory initialized by the tissue parser.
WITNESS = float.fromhex("-0x1.caa3af15208b0p-4")


def inputs(binders):
    beta = np.array([ladder.BETA])
    counts = np.arange(65, dtype=float)[None, :, None]
    present = np.ones_like(beta, dtype=bool)
    total = np.ones((1, len(binders)))
    held, cl, cb = kernel.connected_sets(total.astype(bool), counts)
    return total, np.array([binders], dtype=float), beta, counts, present, held, cl, cb


def candidates(u, total, binder, beta, counts, present, held, cl, cb, *, xp):
    """One ligand and one binder per node. The ten multipliers start at one."""
    args = beta, counts, present, held
    g, scale = kernel.residual(u, total, binder, *args, xp=xp)
    h = kernel._hessian(u, binder, *args, xp=xp)
    d = -kernel._spd_solve(h, g, xp=xp)

    def objective(v):
        return kernel._phi(v, total, binder, *args, cl, cb, xp=xp)

    value = objective(u)
    trials = xp.stack([u + step * d for step in STEPS])
    costs = xp.stack([objective(v) for v in trials])
    lines = xp.stack([value + kernel.ARMIJO * step * (g * d) for step in STEPS])
    return g, scale, d, value, trials, costs, lines


READERS = {
    "numpy": partial(candidates, xp=np),
    "jax_jit_cpu": jax.jit(partial(candidates, xp=jnp)),
}


def read(fn, starts, binders):
    result = fn(np.array([starts]), *inputs(binders))
    assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in map(np.asarray, result))
    g, scale, d, value, trials, costs, lines = (
        np.asarray(x).reshape(-1, len(starts)) for x in result
    )
    assert np.max(np.abs(d)) <= kernel.STEP_CAP
    for i, u in enumerate(starts):
        yield dict(
            u=u,
            g=float(g[0, i]),
            scale=float(scale[0, i]),
            d=float(d[0, i]),
            phi=float(value[0, i]),
            trials=trials[:, i].tolist(),
            phi_trials=costs[:, i].tolist(),
            lines=lines[:, i].tolist(),
        )


def armijo(row):
    return next(
        (i for i, (a, b) in enumerate(zip(row["phi_trials"], row["lines"], strict=True)) if a <= b),
        None,
    )


def shortcut(d):
    # All counts 0 through 64 are present. The factor is exact in this range.
    return abs(d) <= kernel.FULL_STEP and 64 * abs(d) <= 1


def scaled(interval, x):
    a, b = interval
    return (a * x, b * x) if x >= 0 else (b * x, a * x)


@cache
def state(u, b):
    """Outward intervals for free concentration, partition, gradient and curvature."""
    (x, y), lo, hi = ladder.moments(u, u, 0)
    g, h = ladder.bounds(u, u, b, 0)
    return (x, y), (lo[0], hi[0]), g, h


def partition_test(u, v, b, target):
    """Compare Z(v)/Z(u) to exp((target + v-u - (exp(v)-exp(u)))/b).

    Use the exact gradient interval and binary direction at the stored
    endpoint. An unresolved comparison is an error, never a pass.
    """
    (x, y), (a, c), _, _ = state(u, b)
    (z, w), (f, k), _, _ = state(v, b)
    scale = ladder.SCALE
    left = Q(math.floor((target[0] + v - u - w + x) / b * scale), scale)
    right = Q(math.ceil((target[1] + v - u - z + y) / b * scale), scale)
    assert left <= right and 0 < a <= c and 0 < f <= k
    if k / a <= ladder.exp_bounds(left)[0]:
        return True
    if f / c > ladder.exp_bounds(right)[1]:
        return False
    raise ArithmeticError("unresolved partition comparison")


def certify(row, b, i):
    """Check the nominal slope and the displacement after storing v."""
    u, d, v = (Q(x) for x in (row["u"], row["d"], row["trials"][i]))
    delta = v - u
    _, _, g, h = state(u, b)
    nominal = scaled(g, Q(STEPS[i]) * d)
    realized = scaled(g, delta)
    assert nominal[1] < 0 and realized[1] <= nominal[0] / 2
    assert partition_test(u, v, b, scaled(nominal, Q(1, 10000)))
    if shortcut(row["d"]):
        assert i == 0 and 64 * abs(delta) <= 1
        assert h[1] * delta**2 <= -Q(5, 4) * realized[1]
        assert partition_test(u, v, b, scaled(nominal, Q(1, 32)))
    for j in range(i):
        target = scaled(g, Q(STEPS[j]) * d / 10000)
        assert not partition_test(u, Q(row["trials"][j]), b, target)
    return dict(
        stored_span=float(64 * abs(delta)),
        armijo_certified=True,
        shortcut_certified=shortcut(row["d"]),
        larger_rejected=i,
    )


def trace(fn, b, expected, guarded, u=0.0):
    steps = []
    for _ in range(kernel.NEWTON_STEPS + 1):
        row = next(read(fn, [u], [b]))
        if abs(row["g"]) <= kernel.RESIDUAL_RTOL * row["scale"]:
            break
        index = armijo(row)
        i = 0 if guarded and shortcut(row["d"]) else index
        if i is None or len(steps) == kernel.NEWTON_STEPS:
            break
        v = row["trials"][i]
        step = dict(u=u, d=row["d"], armijo_index=index, fraction=STEPS[i], stored=v)
        if guarded:
            step.update(certify(row, b, i))
        steps.append(step)
        if v == u:
            break
        u = v
    g = state(Q(u), b)[2]
    # No signed counts here. A(u) = 1 + g(u) in mM.
    relative = max(map(abs, g)) / (1 + g[0])
    ok = (
        relative <= Q(1, 10**13)
        and abs(math.exp(u) / expected - 1) <= ladder.ref.ROOT_RTOL
        and abs(row["g"]) <= kernel.RESIDUAL_RTOL * row["scale"]
    )
    return dict(
        steps=steps,
        final_log_mM=u,
        free_mM=math.exp(u),
        relative_residual_upper=math.nextafter(float(relative), math.inf),
        passed=ok,
    )


def near_root(fn, roots):
    cases = [(b, du) for b in BINDERS for du in OFFSETS]
    starts = [math.log(roots[b]) + du for b, du in cases]
    rows = read(fn, starts, [b for b, _ in cases])
    rejected = []
    for (b, du), row in zip(cases, rows, strict=True):
        assert abs(row["g"]) > kernel.RESIDUAL_RTOL * row["scale"] and shortcut(row["d"])
        certify(row, b, 0)
        if armijo(row) != 0:
            rejected.append(
                dict(
                    binder_mM=float(b),
                    offset=du,
                    start=row["u"],
                    stored=row["trials"][0],
                    phi=row["phi"],
                    full=row["phi_trials"][0],
                    bound=row["lines"][0],
                    armijo_index=armijo(row),
                )
            )
    return dict(certified=len(starts), full_steps_rejected_by_rounded_ladder=rejected)


def witness(fn, roots):
    """Resolve each sign independently, including every shortened trial."""
    b = BINDERS[2]
    row = next(read(fn, [WITNESS], [b]))
    u, d = Q(WITNESS), Q(row["d"])
    _, _, g, _ = state(u, b)
    assert max(g[0], -g[1]) > (1 + g[1]) / 10**13
    assert shortcut(row["d"])
    for step, v in zip(STEPS, row["trials"], strict=True):
        assert partition_test(u, Q(v), b, scaled(g, Q(step) * d / 10000))
    guarded = trace(fn, b, roots[b], True, WITNESS)
    assert guarded["passed"] and len(guarded["steps"]) == 1
    return dict(
        binder_mM=float(b),
        start_hex=WITNESS.hex(),
        candidate=row,
        rounded_index=armijo(row),
        certified=len(STEPS),
        guarded=guarded,
    )


def report():
    if not __debug__:
        raise RuntimeError("the interval checks require Python assertions")
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    assert kernel.LINE_STEPS == len(STEPS) and kernel.ARMIJO == 1e-4
    assert kernel.STEP_CAP == 4 and kernel.FULL_STEP == 0.25
    assert kernel.RESIDUAL_RTOL == 1e-13 and kernel.NEWTON_STEPS == 48
    for sign in (-1, 1):
        assert shortcut(sign / 64) and not shortcut(sign * math.nextafter(1 / 64, math.inf))
    roots = {b: ladder.root(b) for b in BINDERS}
    answers = {}
    for name, fn in READERS.items():
        results = []
        for b in BINDERS:
            guarded = trace(fn, b, roots[b], True)
            plain = trace(fn, b, roots[b], False)
            results.append(
                dict(binder_mM=float(b), root_mM=roots[b], guarded=guarded, ladder_only=plain)
            )
        second = results[1]["guarded"]["steps"][1]
        assert abs(second["d"]) <= kernel.FULL_STEP and second["fraction"] == 0.5
        # The original shortcut takes an uphill full step. Reverse the half step
        # from the same start as a separate negative control.
        u, d = Q(second["u"]), Q(second["d"])
        for v in (float(u + d), float(u - d / 2)):
            assert not partition_test(u, Q(v), BINDERS[1], (Q(0), Q(0)))
        answers[name] = dict(
            paths=results, perturbations=near_root(fn, roots), rounding_witness=witness(fn, roots)
        )
    passed = all(p["guarded"]["passed"] for v in answers.values() for p in v["paths"])
    return dict(
        scope="external trial selection on engine kernel outputs", results=answers, passed=passed
    )


if __name__ == "__main__":
    result = report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
