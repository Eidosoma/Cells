"""Replay multi-port neutral field heat against a high-precision free-energy ledger."""

import argparse
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
from overlapping_field_exchange import exact_return

from cells.numerics import continuum_grid

TEMP_K = 310
RT = Decimal("8.31446261815324") * TEMP_K / 1000  # pJ/fmol
CASES = {
    # Grid stock, geometric rows, prescribed endpoints (fmol). Each voxel is 1 pL.
    "counterflow": ((1,), ((1,), (1,)), (0.25, 0.75)),
    "symmetric_secretion": ((1,), ((1,), (1,)), (0.75, 0.75)),
    "no_exchange": ((1,), ((1,), (1,)), (0.5, 0.5)),
    "inactive_neighbor": ((1,), ((1,), (1,)), (0.25, 0.5)),
    "disjoint": ((1, 2), ((1, 0), (0, 1)), (0.75, 3)),
    "partial_overlap": (
        (1, 2, 4),
        ((0.75, 0.25, 0), (0.5, 0.5, 0), (0, 0.25, 0.75)),
        (0.5, 1.5, 3.5),
    ),
}


def decimal(value):
    q = Fraction(value)
    return Decimal(q.numerator) / Decimal(q.denominator)


def ideal(n, volume):
    return n * ((n / volume).ln() - 1)


def relative(n, mean):
    return n * (n / mean).ln() - n + mean


def reference(stock, rows, ends):
    final, divisors = exact_return(stock, rows, ends)
    grid = list(map(decimal, stock))
    final = list(map(decimal, final))
    after = list(map(decimal, ends))
    pre, own, rem = ([Decimal(0)] * len(rows) for _ in range(3))
    scales = [1 / decimal(d) for d in divisors]
    shares = [[s * decimal(w) for w in row] for s, row in zip(scales, rows, strict=True)]
    starts = [sum(u * x for u, x in zip(row, grid, strict=True)) for row in shares]
    stage = []
    for p, (a, b, s) in enumerate(zip(starts, after, scales, strict=True)):
        stage.append(RT * (ideal(b, s) - ideal(a, s)))
        if a == b:
            continue
        for v, x in enumerate(grid):
            y = x * b / a if b < a else x + (b - a) / s
            u = shares[p][v]
            pre[p] += RT * u * (relative(x, a / s) - relative(y, b / s))
            own[p] += RT * u * relative(y, final[v])
            used = sum(row[v] for i, row in enumerate(shares) if starts[i] != after[i])
            if u:
                rem[p] += RT * (u / used) * (1 - used) * relative(x, final[v])
    heat = [a + b + c for a, b, c in zip(pre, own, rem, strict=True)]
    grid_change = RT * sum(ideal(y, 1) - ideal(x, 1) for x, y in zip(grid, final, strict=True))
    assert abs(sum(stage) - grid_change - sum(heat)) < Decimal("1e-58")
    assert min(pre + own + rem) >= Decimal("-1e-58")
    return {
        "starts": list(map(float, starts)),
        "final": list(map(float, final)),
        "stage_pJ": list(map(float, stage)),
        "grid_change_pJ": float(grid_change),
        "heat_pJ": list(map(float, heat)),
        "pre_pJ": list(map(float, pre)),
        "own_pJ": list(map(float, own)),
        "untouched_pJ": list(map(float, rem)),
    }


def unstage(grid, rows, starts, ends, xp):
    ports, voxels = rows.shape
    indices = xp.broadcast_to(xp.arange(voxels), (ports, voxels))
    scales, _ = continuum_grid.compute_overlap_partitions(indices, rows, voxels, xp=xp)
    final, heat, stage, _, _, admitted = continuum_grid.unstage_ports_overlapping(
        grid.reshape((1, 1, 1, voxels)),
        indices,
        rows,
        scales,
        starts[None, :],
        ends[None, :],
        1.0,
        float(TEMP_K),
        xp=xp,
    )
    return final.ravel(), heat, stage, admitted


@jax.jit
def compiled(grid, rows, starts, ends):
    return unstage(grid, rows, starts, ends, jnp)


def replay(stock, rows, ends, expected):
    outputs = []
    for order in permutations(range(len(rows))):
        perm = list(order)
        inputs = [np.asarray(a, dtype=np.float64) for a in (stock, rows, expected["starts"], ends)]
        inputs = [inputs[0], *(a[perm] for a in inputs[1:])]
        for backend in ("numpy", "jax_cpu"):
            final, heat, stage, ok = (
                unstage(*inputs, np) if backend == "numpy" else compiled(*inputs)
            )
            assert bool(ok), (backend, order)
            heat, stage = (np.asarray(a)[np.argsort(order)] for a in (heat, stage))
            for actual, target in ((final, "final"), (heat, "heat_pJ"), (stage, "stage_pJ")):
                np.testing.assert_allclose(actual, expected[target], atol=2e-14, rtol=2e-14)
            residual = float(stage.sum() - expected["grid_change_pJ"] - heat.sum())
            assert abs(residual) < 2e-14 and min(heat) >= 0
            exact_zeros = np.asarray(expected["heat_pJ"]) == 0
            assert np.all(heat[exact_zeros] == 0)
            outputs.append(
                {
                    "backend": backend,
                    "order": order,
                    "named_heat_pJ": heat.tolist(),
                    "energy_residual_pJ": residual,
                }
            )
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 72
        refs = {name: reference(*case) for name, case in CASES.items()}
    counter = refs["counterflow"]
    assert (
        counter["final"] == [1] and sum(counter["heat_pJ"]) > 0.33 and sum(counter["pre_pJ"]) == 0
    )
    assert refs["inactive_neighbor"]["heat_pJ"][1] == 0
    first, second, inactive = refs["partial_overlap"]["untouched_pJ"]
    # Omitting the untouched contribution or dividing it equally fails the per-port check.
    assert first > 1e-4 and second - first > 1e-4 and inactive == 0
    result = {"reference": refs, "engine_status": "not_run"}
    status = 0
    if not args.reference_only:
        if hasattr(continuum_grid, "unstage_ports_overlapping"):
            assert jax.default_backend() == "cpu" and jax.config.x64_enabled
            result.update(
                engine_status="ran",
                controls={name: replay(*case, refs[name]) for name, case in CASES.items()},
            )
        else:
            result["engine_status"] = "overlap operator unavailable at this revision"
            status = 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
