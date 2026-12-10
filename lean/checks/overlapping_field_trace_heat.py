"""Compare the heat of each port at trace concentration to a 440-digit reference."""

import json
import warnings
from decimal import localcontext

import jax
import numpy as np
from overlapping_field_heat import compiled, reference, unstage

from cells.numerics import continuum_grid

ROWS = ((0.25, 0.75), (0.75, 0.25))
CASES = ((1e10, 10.0), (1e30, 10.0), (1e30, 1.0 + 1e-10))
TOLERANCE = 1e-13


def compare(high_stock, secretion_factor):
    stock = (1e-300, high_stock)
    # The compiled input is rounded to binary64 before evaluating the reference.
    input_secretor = 0.75 * stock[0] + 0.25 * stock[1]
    ends = (1e-300, input_secretor * secretion_factor)
    with localcontext() as ctx:
        ctx.prec = 440
        ref = reference(stock, ROWS, ends)
    result = []
    for order in ((0, 1), (1, 0)):
        perm = list(order)
        inputs = (
            np.array(stock),
            np.array(ROWS)[perm],
            np.array(ref["starts"])[perm],
            np.array(ends)[perm],
        )
        for backend in ("numpy", "jax_cpu"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                grid, heat, stage, ok = (
                    unstage(*inputs, np) if backend == "numpy" else compiled(*inputs)
                )
                grid, heat, stage = (
                    np.asarray(grid),
                    np.asarray(heat)[perm],
                    np.asarray(stage)[perm],
                )
            ratios = {}
            for key, actual in (("final", grid), ("heat_pJ", heat), ("stage_pJ", stage)):
                expected = np.asarray(ref[key])
                ratios[key] = float(
                    np.max(np.abs(actual - expected) / np.maximum(1.0, np.abs(expected)))
                )
            # Normalize the total balance separately. A small residual can hide a wrong port.
            closure = float(
                abs(stage.sum() - ref["grid_change_pJ"] - heat.sum())
                / max(1.0, abs(stage.sum()), abs(ref["grid_change_pJ"]), heat.sum())
            )
            numerical_warnings = [
                str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)
            ]
            passed = bool(
                ok
                and np.all(heat > 0)
                and not numerical_warnings
                and max(closure, *ratios.values()) <= TOLERANCE
            )
            result.append(
                {
                    "backend": backend,
                    "order": order,
                    "admitted": bool(ok),
                    "port_heat_pJ": heat.tolist(),
                    "scaled_errors": ratios,
                    "balance_error": closure,
                    "warnings": numerical_warnings,
                    "passed": passed,
                }
            )
    return {
        "high_stock_fmol": high_stock,
        "secretion_factor": secretion_factor,
        "reference": ref,
        "observations": result,
    }


def main():
    if not hasattr(continuum_grid, "unstage_ports_overlapping"):
        print(json.dumps({"engine_status": "overlap operator unavailable at this revision"}))
        return 2
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    cases = [compare(high, factor) for high, factor in CASES]
    passed = all(row["passed"] for case in cases for row in case["observations"])
    print(
        json.dumps(
            {"engine_status": "ran", "tolerance": TOLERANCE, "passed": passed, "cases": cases},
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
