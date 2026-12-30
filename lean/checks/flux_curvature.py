"""Second derivatives of ideal rates at and beside reversal, compiled CPU x64.

Use A ⇌ B, reverse log = log(B) + bias. The two public interfaces have
different first two input coordinates. Each Hessian is checked in its own
coordinates, in all four compositions of forward and reverse AD.
"""

import argparse
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions import mass_action as ma

MODES = {"f": jax.jacfwd, "r": jax.jacrev}
# The matrix entries have ordinary scale here. The common-shift check
# deliberately resolves tiny rates and allows no absolute slack.
MATRIX_ATOL = 2e-12
SHIFT_RTOL = 2e-13


def dense(x):
    a, b, delta, scale = x
    alpha, beta = jnp.eye(2, dtype=x.dtype)
    rate, _ = ma.reversible_flux(
        jnp.stack((a, b))[:, None], alpha[:, None], beta[:, None], delta, scale
    )
    return rate[0]


def entries(x):
    alpha, beta = jnp.eye(2, dtype=x.dtype)
    rate, _ = ma.reversible_flux_entries(x[:2][None, :], alpha[None, :], beta[None, :], x[2], x[3])
    return rate[0]


def oracle(inputs, *, logs):
    """Differentiate J=s(A-B exp(δ)) directly, without log-sum or branch operations."""
    a, b, delta, s = map(D.from_float, inputs)
    e = delta.exp()
    if logs:
        a, b = a.exp(), b.exp()
    rate = s * (a - b * e)
    da, db = (a, b) if logs else (D(1), D(1))
    grad = (s * da, -s * db * e, -s * b * e, a - b * e)
    h = [[D(0) for _ in range(4)] for _ in range(4)]
    if logs:
        h[0][0], h[1][1] = grad[:2]
    h[2][2] = grad[2]
    h[1][2] = h[2][1] = grad[1]
    h[0][3] = h[3][0] = da
    h[1][3] = h[3][1] = -db * e
    h[2][3] = h[3][2] = -b * e
    squared = [[2 * (grad[i] * grad[j] + rate * h[i][j]) for j in range(4)] for i in range(4)]
    return np.array([h, squared], dtype=np.float64)


def finite(values):
    """Preserve a failure even when a derivative is not representable."""
    x = np.asarray(values)
    return x.tolist() if np.isfinite(x).all() else None


def curvature(read):
    logs = read is entries
    cases = []
    for a, b, s in ((1.0, 1.0, 1.0), (2.0, 1.0, 3.0), (1.0, 2.0, 0.5), (2.0, 2.0, 0.75)):
        for side in (-1, 0, 1):
            a0 = a * (1 + side / 32)
            first = (math.log(a0), math.log(b)) if logs else (a0, b)
            cases.append((*first, math.log(a / b), s))

    def pair(x):
        j = read(x)
        return jnp.stack((j, j * j))

    # Differentiate one lane, then vectorize, so all 16 entries can be read
    # without constructing mostly-zero cross-batch blocks.
    batch = jnp.asarray(cases, dtype=jnp.float64)
    values = np.asarray(jax.jit(jax.vmap(read))(batch))
    matrices = {
        outer_key + inner_key: np.asarray(jax.jit(jax.vmap(outer(inner(pair))))(batch))
        for (outer_key, outer), (inner_key, inner) in product(MODES.items(), repeat=2)
    }
    for i, x in enumerate(cases):
        eq = i % 3 == 1
        reference = oracle(x, logs=logs)
        if eq:
            # At a balance, the Hessian of J² has a nonzero activity column
            # and a zero scale column (up to the input rounding of log 2).
            assert reference[1, 0, 0] > 0 and np.max(np.abs(reference[1, :, 3])) < MATRIX_ATOL
        results = {}
        for mode, h in matrices.items():
            error = np.max(np.abs(h[i] - reference), axis=(1, 2))
            results[mode] = dict(
                max_abs_errors=finite(error),
                square_aa=finite(h[i, 1, 0, 0]),
                passed=bool(np.all(error <= MATRIX_ATOL)),
            )
        yield dict(
            api=read.__name__,
            inputs=x,
            equilibrium=eq,
            rate=finite(values[i]),
            hessians=reference.tolist(),
            modes=results,
            passed=bool((values[i] == 0) == eq and np.isfinite(values[i]))
            and all(r["passed"] for r in results.values()),
        )


def shifts():
    """Both first and second forward directional derivatives must equal J.

    Keep the offset as one scalar argument. A reverse sweep can round large
    opposite partials before summing. Record that contraction separately.
    """

    def common(t, x):
        return entries(x.at[:2].add(t))

    def evaluate(x):
        f = jax.jacfwd(common)
        return jnp.stack(
            (common(0.0, x), f(0.0, x), jax.jacfwd(f)(0.0, x), jax.grad(common)(0.0, x))
        )

    cases = []
    for f, r in (
        (0.0, 0.0),
        (0.0, 2.0**-55),
        (20.0, math.nextafter(20.0, math.inf)),
        (-20.0, math.nextafter(-20.0, -math.inf)),
        (1.0, -50.0),
    ):
        cases.append((f, r, 0.0, 3.0))
        if f != r:
            cases.append((r, f, 0.0, 3.0))
    values = np.asarray(jax.jit(jax.vmap(evaluate))(jnp.asarray(cases)))
    for x, row in zip(cases, values, strict=True):
        f, r, _, s = map(D.from_float, x)
        ref = float(s * (f.exp() - r.exp()))
        ok = [math.isclose(t, ref, rel_tol=SHIFT_RTOL, abs_tol=0.0) for t in row]
        yield dict(
            inputs=x,
            reference=ref,
            rate=finite(row[0]),
            first=finite(row[1]),
            second=finite(row[2]),
            reverse_sum=finite(row[3]),
            reverse_close=ok[3],
            passed=all(ok[:3]),
        )


def resolution():
    """Diagnostic for the six common shifts covered by ShiftResolution.lean.

    Materialize the two partials in a separate compilation. Their sum and
    the reverse derivative of the scalar shift are different observations.
    One can agree with the other without sharing its evaluation order.
    """
    # In this orientation the real derivative is closest to k ticks.
    cases = (
        (2.0**-55, 0.0, 2.0**-51, 0),
        (20.0 + 2.0**-48, 20.0, 2.0**-22, 22),
        (-20.0 - 2.0**-48, -20.0, 2.0**-80, -27),
    )
    pairs = [(a, b, q, k) for f, r, q, i in cases for a, b, k in ((f, r, i), (r, f, -i))]
    actual = {row["inputs"]: row for row in shifts()}
    inputs = [(a, b, 0.0, 3.0) for a, b, _, _ in pairs]
    partials = np.asarray(jax.jit(jax.vmap(jax.grad(entries)))(jnp.asarray(inputs)))
    rows = []
    for x, (_, _, q, k), grad in zip(inputs, pairs, partials, strict=True):
        f, r, _, s = map(D.from_float, x)
        tick = D.from_float(q)
        exact = (s * f.exp(), -s * r.exp())
        ref = sum(exact) / tick
        # Check the orientation and spacing against the high-precision oracle.
        assert abs(ref - k) < D("0.5") and abs(ref - k) * 100 > abs(ref)
        row = actual[x]
        assert float(sum(exact)) == row["reference"]
        values = grad[:2]
        valid = bool(np.isfinite(values).all())
        sizes = [float(v) / q for v in values] if valid else []
        on_grid = (
            valid
            and sizes[0] > 0 > sizes[1]
            and all(t.is_integer() and 2**52 < abs(t) < 2**53 for t in sizes)
        )
        errors = (
            [abs(D.from_float(float(v)) - z) / tick for v, z in zip(values, exact, strict=True)]
            if valid
            else []
        )
        total = sum(map(int, sizes)) if on_grid else None
        if on_grid:
            assert abs(D(total) - ref) >= abs(D(k) - ref)
        rows.append(
            dict(
                inputs=x,
                tick_fmol_per_s=q,
                reference_ticks=float(ref),
                nearest_ticks=k,
                separate_partials=finite(values),
                absolute_errors_ticks=list(map(float, errors)) if valid else None,
                within_one_tick=valid and max(errors) <= 1,
                on_grid=on_grid,
                exact_sum_ticks=total,
                reverse_sum=row["reverse_sum"],
                reverse_nearest=row["reverse_sum"] == k * q,
                reverse_matches_sum=on_grid and row["reverse_sum"] == total * q,
                reverse_close=row["reverse_close"],
            )
        )
    return dict(rows=rows, reverse_rtol=SHIFT_RTOL)


def mixed():
    """Check both log orders at the derivative switch, including adjacent floats.

    All four entries of each 2x2 block are representable. A large log gap
    separates exact zero for J from a finite mixed derivative for J squared.
    """
    cases = [(0.0, 0.0, 1.0)]
    for f, r, s in (
        (math.nextafter(1.0, 0.0), 0.0, 3.0),
        (1.0, 0.0, 3.0),
        (math.nextafter(1.0, math.inf), 0.0, 3.0),
        (2.0, 1.0, 3.0),
        (350.0, 0.0, 1.0),
        (354.0, -355.0, 1.0),
    ):
        cases.extend(((f, r, s), (r, f, s)))

    def pair(logs, scale):
        rate = entries(jnp.stack((logs[0], logs[1], 0.0, scale)))
        return jnp.stack((rate, rate * rate))

    batch = jnp.asarray(cases, dtype=jnp.float64)
    blocks = {
        a + b: np.asarray(jax.jit(jax.vmap(outer(inner(pair))))(batch[:, :2], batch[:, 2]))
        for (a, outer), (b, inner) in product(MODES.items(), repeat=2)
    }
    rows = []
    for i, (f, r, s) in enumerate(cases):
        ref = oracle((f, r, 0.0, s), logs=True)[:, :2, :2]
        assert np.isfinite(ref).all() and ref[1, 0, 1] < 0.0
        # Exact on the separable branch. Near reversal keep the existing
        # ordinary-scale tolerance only on the two analytically zero entries.
        atol = np.zeros_like(ref)
        if abs(f - r) < 1.0:
            atol[0, 0, 1] = atol[0, 1, 0] = MATRIX_ATOL
        modes = {}
        for mode, values in blocks.items():
            h = values[i]
            ok = np.isfinite(h) & (np.abs(h - ref) <= atol + SHIFT_RTOL * np.abs(ref))
            modes[mode] = dict(blocks=finite(h), passed=bool(ok.all()))
        rows.append(dict(inputs=(f, r, s), reference=ref.tolist(), modes=modes))
    return dict(
        rows=rows,
        near_zero_atol=MATRIX_ATOL,
        nonzero_rtol=SHIFT_RTOL,
        passed=all(m["passed"] for row in rows for m in row["modes"].values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resolution", action="store_true", help="inspect the separate partials")
    group.add_argument("--mixed", action="store_true", help="check both log Hessians at the switch")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]), localcontext() as ctx:
        ctx.prec = 80
        if args.mixed:
            report = mixed()
            print(json.dumps(report, indent=2, allow_nan=False))
            raise SystemExit(int(not report["passed"]))
        if args.resolution:
            report = resolution()
            print(json.dumps(report, indent=2, allow_nan=False))
            raise SystemExit(
                int(any(not r["on_grid"] or r["reverse_sum"] is None for r in report["rows"]))
            )
        hessian = [row for read in (dense, entries) for row in curvature(read)]
        shift = list(shifts())
    passed = all(x["passed"] for x in hessian + shift)
    print(
        json.dumps(
            dict(
                hessians=hessian,
                shifts=shift,
                passed=passed,
                matrix_atol=MATRIX_ATOL,
                forward_shift_rtol=SHIFT_RTOL,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(0 if passed else 1)
