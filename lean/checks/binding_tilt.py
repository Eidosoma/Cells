"""Projection accuracy near the common mode for the equal-release fixture.

All readouts are in mM. The original strict sign test remains separate.
Here score magnitude against an outward rational interval with the
existing scalar projection tolerance. No fit and no nonlinear solve.
"""

import json
from fractions import Fraction as Q
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from binding_contrast import TOL, projected, projected_jvp
from binding_resolution import ERROR, E, reference
from binding_response import curvature_rows


def bounds(s):
    # At equal log concentration, x = exp(-40), each release has
    # probability 1/(2+x). Enclose the two positive contributions.
    x0, x1 = (E + ERROR) ** -40, (E - ERROR) ** -40

    def response(x, p):
        return 2 * x * (1 + p**2) + 2 * (x + p) * s**2

    return response(x0, 1 / (2 + x1)), response(x1, 1 / (2 + x0))


def inspect(value, lo, hi):
    return dict(
        value_mM=float(value),
        fraction=float(value / lo),
        positive=value > 0,
        below_tenth=10 * value < lo,
        ok=max(abs(value - lo), abs(value - hi)) <= lo * TOL,
    )


def run():
    logs = (-40.0, -40.0)
    rows = list(curvature_rows((1, 1), [(logs, 1.0)]))
    matrices = {r["backend"]: tuple(Q(x) for row in r["matrix_mM"] for x in row) for r in rows}
    ideal = reference(-40, -40)[2]
    host, device = partial(projected, xp=np), jax.jit(partial(projected, xp=jnp))
    derivative = jax.jit(projected_jvp)
    results = []
    for n in (0, -31, 31, -30, 30, -24, 24, -2, 2):
        s = Q(0) if n == 0 else Q(1 if n > 0 else -1, 2 ** abs(n))
        v = (1 + s, 1 - s)
        lo, hi = bounds(s)
        dense = {}
        for name, (a, b, c, d) in matrices.items():
            value = a * v[0] ** 2 + (b + c) * v[0] * v[1] + d * v[1] ** 2
            dense[name] = inspect(value, lo, hi)
        args = (np.array(logs), 1.0, np.ones(2), np.array(v, dtype=float))
        scalar = {
            k: inspect(Q(float(u)), lo, hi)
            for k, u in (
                ("numpy", host(*args)[0]),
                ("jax_jit_cpu", device(*args)[0]),
                ("jvp", derivative(*args)),
            )
        }
        results.append(dict(tilt=str(s), reference_mM=float(lo), dense=dense, scalar=scalar))
    return dict(
        rows=results,
        nearest={k: v == ideal for k, v in matrices.items()},
        entry_checks=all(r["entries_within_tolerance"] for r in rows),
        ok=all(x["ok"] for r in results for kind in ("dense", "scalar") for x in r[kind].values()),
    )


if __name__ == "__main__":
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("requires CPU JAX with binary64")
    report = run()
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(int(not report["ok"]))
