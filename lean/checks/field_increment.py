"""Arithmetic controls for proposed FR-84 increment storage, independent of a grid solve.

Use the current log and ideal-mixing helpers to compare two equivalent ways of
evaluating the stage term. All amounts are fmol. The displayed energy is dF/RT.
"""

import json
import math
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np

from cells.numerics import continuum_grid, ideal_mixing

# name, baseline, sampled increment, final increment, volume, partition scale
CASES = (
    ("zero_baseline", 0.0, 2.0, 1.75, 1.0, 1.0),
    ("shared_volume", 4.0, -2.0, -1.5, 1.0, 0.5),
    ("outside_split", 4.0, -3.5, -3.25, 2.0, 1.0),
    ("small_increment", 1.0, 1e-12, 2e-12, 1.0, 1.0),
    ("bulk", 55000.0, 1e-12, -1e-12, 1.0, 1.0),
    ("unit_gain", 15 / 16, 1 / 16, math.nextafter(1 / 16, math.inf), 1.0, 1.0),
    ("unit_loss", 13 / 16, 3 / 16, math.nextafter(3 / 16, -math.inf), 1.0, 1.0),
)


def reference(inputs):
    """Subtract endpoint energies at 100 digits using the actual binary64 inputs."""
    with localcontext() as ctx:
        ctx.prec = 100
        base, start, end, volume, scale = map(Decimal.from_float, inputs)

        def energy(inc):
            n = base + inc
            return scale * n * ((n / volume).ln() - 1)

        return float(energy(end) - energy(start))


def arithmetic(b, d, end, v, scale, *, xp):
    n = b + d
    change = end - d
    use_split = (b > 0) & (xp.abs(d) <= b / 2)
    safe_b = xp.where(use_split, b, 1.0)
    safe_d = xp.where(use_split, d, 0.0)
    log_c = xp.where(
        use_split,
        continuum_grid._safe_log_ratio(safe_b, v, xp=xp) + xp.log1p(safe_d / safe_b),
        continuum_grid._safe_log_ratio(n, v, xp=xp),
    )
    # Only test the alternative near unit concentration, with an exactly
    # subtractable baseline and volume. Avoid evaluating a risky inactive branch.
    diff = (b - v) + d
    near = use_split & (v / 2 <= b) & (b <= 2 * v) & (xp.abs(diff) <= v / 2)
    centered = xp.where(near, xp.log1p(xp.where(near, diff, 0.0) / v), log_c)
    curvature = n * ideal_mixing.phi(change / n, (b + end) / n, xp=xp)
    return (
        log_c,
        centered,
        scale * (change * log_c + curvature),
        scale * (change * centered + curvature),
    )


def restage_control():
    previous = -27500.0
    target = 1e-12
    booked = target - previous
    rebuilt = previous + booked
    assert rebuilt == 0.0 and 0 < target < math.ulp(booked) / 2
    return dict(
        previous=previous,
        target=target,
        booked=booked,
        reconstructed=rebuilt,
        spacing=math.ulp(booked),
    )


def main():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    inputs = np.array([case[1:] for case in CASES], dtype=np.float64).T
    records = []
    for label, xp in (("numpy", np), ("jax_cpu", jnp)):
        run = arithmetic if xp is np else jax.jit(arithmetic, static_argnames=("xp",))
        result = np.array(run(*inputs, xp=xp))
        assert np.isfinite(result).all()
        for (name, *params), values in zip(CASES, result.T, strict=True):
            log, centered, split_change, centered_change = map(float, values)
            exact = reference(params)
            assert math.isclose(centered_change, exact, rel_tol=1e-13)
            if name.startswith("unit_"):
                assert exact > 0 and centered == 0
            else:
                assert math.isclose(split_change, exact, rel_tol=1e-13)
            records.append(
                dict(
                    case=name,
                    backend=label,
                    guarded_log=log,
                    centered_log=centered,
                    reference=exact,
                    guarded_change=split_change,
                    centered_change=centered_change,
                    guarded_sign_matches=split_change * exact > 0,
                )
            )
    print(
        json.dumps(
            {"restage_fmol": restage_control(), "energy_over_RT_fmol": records},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
