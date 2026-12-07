"""FR-61/62. Compare the compiled stage's rate and its exact-real residual bound."""

import json
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.mechanics import overdamped_rotor as rotor

# log of the unloaded forward capacity, affinity, external load, drag, load share,
# and the scale from fmol/s to cycles/s per rotor. All six inputs are binary-exact.
CASES = {
    "forward": (0, -2, 0.25, 2, 0.25, 2),
    "reverse": (1, 1, 0.5, 1, 0.75, 0.5),
    "stall": (0, -1, 1, 8, 0.5, 1),
    "near_stall": (0, -1 + 2**-30, 1, 8, 0.5, 1),
    "zero_drag": (-1, 1, 0, 0, 0.5, 4),
    "zero_share": (0, -1, 0, 4, 0, 2),
    "full_share": (0, 1, 0, 4, 1, 2),
}


def reference(inputs, candidate):
    log_b, x, w0, drag, share, scale = map(Decimal, inputs)
    b = scale * log_b.exp()

    def residual(j):
        w = w0 + drag * j
        return j - b * (-share * w).exp() + b * (x + (1 - share) * w).exp()

    free = -residual(Decimal(0))
    lo, hi = sorted((Decimal(0), free))
    for _ in range(216):
        mid = (lo + hi) / 2
        if residual(mid) < 0:
            lo = mid
        else:
            hi = mid
    assert residual(lo) <= 0 <= residual(hi)
    return (lo + hi) / 2, hi - lo, abs(residual(candidate)), free


def replay():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    inputs = np.array(list(CASES.values()), dtype=np.float64)
    roots = jax.jit(rotor.solve)(*jnp.asarray(inputs.T))
    np.testing.assert_array_equal(rotor.root_admitted(roots), np.ones(len(CASES), dtype=bool))
    results = {}
    with localcontext() as ctx:
        ctx.prec = 80
        for i, (name, values) in enumerate(CASES.items()):
            rate = Decimal.from_float(float(roots.j[i]))
            root, width, residual, free = reference(values, rate)
            error = abs(rate - root)
            # The reference midpoint has finite bracket width; the final decimal
            # evaluation can itself round, including at exact stall.
            assert error <= residual + width + Decimal("1e-76")
            turnover = Decimal.from_float(float(roots.j_plus[i] + roots.j_minus[i]))
            tolerance = 32 * Decimal.from_float(np.finfo(float).eps) * turnover
            assert error <= tolerance
            if name in ("forward", "reverse"):
                assert abs(free - root) > tolerance  # Plant: omit drag.
            results[name] = dict(rate_per_s=float(rate), error_per_s=float(error),
                                 reference_abs_residual_per_s=float(residual),
                                 reference_bracket_width_per_s=float(width))
    return results


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
