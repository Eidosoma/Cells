"""Compare direct and stored two-ligand responses at a fixed total.

The default tests the ligand entries of free_log_sensitivity_block and
reports the untransformed Hessian solve at a prescribed symmetric read.
--lag tests the public lag on accepted reads, with an equivalent change
of conservation rows as a separate diagnostic. Neither control repairs
an engine result. All concentrations are in mM, volume is 1 pL.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from binding_pivot import exponential
from binding_resolution import ERROR, E, nearest

from cells.laws.reactions import rapid_binding as kernel

TOL = 128 * np.finfo(float).eps
CASES = ((0, 1.0), (80, 2.0**-116))
DIRECTION = np.array([[1.0], [-1.0]])
# Row 3 is the sum of ligand rows minus the binder row. Apply this
# to the counts, before multiplying by the concentrations.
CHANGE = np.array([[1, 0, 0], [0, 1, 0], [1, 1, -1]])


def layout(strength):
    forms = (("B", (), 0.0), ("BX", (("X", 1),), strength), ("BY", (("Y", 1),), strength))
    net = kernel.network(("X", "Y"), (("B", forms, 1.0, (("X", 1.0), ("Y", 1.0))),))
    held, cl, cb = kernel.connected_sets(np.ones((1, 1), dtype=bool), net["counts"])
    return {**{k: v for k, v in net.items() if k != "path"}, "held": held, "cl": cl, "cb": cb}


def read(total, binder, net, *, xp):
    species = net["log_beta"], net["counts"], net["present"]
    u, ok = kernel.free_ligands(
        total,
        binder,
        *species,
        net["held"],
        net["cl"],
        net["cb"],
        vertices=net["margin_vertices"],
        xp=xp,
    )
    return u, ok, *kernel.speciation(u, binder, *species, xp=xp)


def evaluate(u, binder, drive, net, *, xp):
    species = net["log_beta"], net["counts"], net["present"]
    held = net["held"]
    x, forms = kernel.speciation(u, binder, *species, xp=xp)
    d, keep = kernel.free_log_sensitivity_block(
        u, forms[:, 0], *species, held, binder > 0, xp.ones_like(u[0]), xp.arange(3), 3, xp=xp
    )
    h = kernel._hessian(u, binder, *species, held, xp=xp)
    du = kernel._spd_solve(h, drive, xp=xp)
    return x, forms, d, keep, h, du


def lag(u, binder, drive, net, *, xp):
    species = net["log_beta"], net["counts"], net["present"]
    _, forms = kernel.speciation(u, binder, *species, xp=xp)
    return kernel.lag_first_order(
        u,
        forms,
        binder,
        drive,
        xp.zeros_like(binder),
        *species,
        net["held"],
        net["step_matrix"],
        net["step_from"],
        net["step_ligand"],
        net["step_kon"],
        net["conservation"],
        xp=xp,
    )


def sqrt_lo(q):
    scale = 2**180
    return Q(math.isqrt(q.numerator * scale**2 // q.denominator), scale)


def equilibrium(s):
    """Enclose the root and both inverse entries before any engine call."""
    a = sqrt_lo(1 + 4 * (E - ERROR) ** s)
    b = sqrt_lo(1 + 4 * (E + ERROR) ** s) + Q(1, 2**180)
    lo, hi = 1 / (1 + b), 1 / (1 + a)
    assert 0 < lo <= hi < Q(1, 2)
    x = nearest(lo, hi)
    z = 1 / (4 * hi * (1 - lo)), 1 / (4 * lo * (1 - hi))
    words = [nearest(z[0] + sign, z[1] + sign) for sign in (1, -1)]
    if s == 80:
        assert words == [117692633418510000] * 2 and math.ulp(float(words[0])) == 16

    # With k_on = 1, J = 2*x^2 at the root. The gain decreases with x.
    def gain(q):
        return (1 - 2 * q) ** 2 / (2 * q**2)

    return dict(
        lag_gain=float(nearest(gain(hi), gain(lo))),
        free_mM=float(x),
        inverse_row_nearest=list(map(float, words)),
        exact_action=[2, -2],
        rounded_action=[float(words[0] - words[1]), float(words[1] - words[0])],
    )


def weight_bounds(s, u):
    score = s + Q(u)
    w = exponential(score) if score < 0 else tuple(1 / z for z in reversed(exponential(-score)))
    return exponential(Q(u)), w


def local_inverse(s, u, base):
    """Recompute for the actual binary log and supplied free base.

    For w = exp(s+u) each bound amount is base*w. The common and
    opposite eigenvalues are x + base*w/(1+2*w) and x + base*w.
    Use monotonicity in x and w, then combine reciprocal intervals.
    """
    x, w = weight_bounds(s, u)
    common = [1 / (2 * (a + base * z / (1 + 2 * z))) for a, z in zip(x, w, strict=True)]
    diff = [1 / (2 * (a + base * z)) for a, z in zip(x, w, strict=True)]
    diag = nearest(common[1] + diff[1], common[0] + diff[0])
    off = nearest(common[1] - diff[0], common[0] - diff[1])
    entries = np.array([[float(diag), float(off)], [float(off), float(diag)]])
    # The separate raw solve takes unit total binder directly.
    action = [1 / (a + z / (1 + 2 * z)) for a, z in zip(x, w, strict=True)]
    return entries, float(nearest(action[1], action[0])) * DIRECTION


def vector(v):
    return [float(z) if math.isfinite(z) else str(float(z)) for z in np.ravel(v)]


def agrees(v, ref):
    """Elementwise relative test. A zero reference requires exact zero."""
    return bool(np.all(np.isfinite(v) & (np.abs(v - ref) <= TOL * np.abs(ref))))


def block_row(call, net, s, ref):
    # Keep the Newton stopping rule out of this comparison.
    u = math.log(ref["free_mM"])
    args = (np.full((2, 1), u), np.ones((1, 1)), DIRECTION, net)
    x, f, d, keep, h, du = map(np.asarray, call(*args))
    assert keep.all() and x[0, 0] == x[1, 0] and f[0, 1, 0] == f[0, 2, 0]
    base = Q(float(f[0, 0, 0]))
    target, raw = local_inverse(s, u, base)
    actual = d[:2, :2, 0]
    # Report the action of the stored entries and the raw SPD routine
    # separately. A rounded singular matrix violates its SPD premise.
    stored = actual[:, 0] - actual[:, 1]
    a, b, c, e = map(Q, vector(h))
    det = a * e - b * c
    return dict(
        u=u,
        base_mM=float(base),
        reference_per_fmol=target.tolist(),
        entries_per_fmol=[vector(r) for r in actual],
        stored_action=vector(stored),
        raw_hessian_mM=[vector(r) for r in h[:, :, 0]],
        raw_det_mM2=float(det),
        raw_reference=vector(raw),
        raw_solve=vector(du),
        raw_solve_matches=agrees(du, raw),
        passed=agrees(actual, target),
    )


def response(call, args, ref):
    try:
        y = np.asarray(call(*args))
    except np.linalg.LinAlgError as exc:
        return dict(error=str(exc), passed=False)
    return dict(lag=vector(y), passed=agrees(y, ref))


def resolution(s, u, x, forms, net, ref):
    """Replay the symmetric balance at the accepted log without adding x to p."""
    xs, ws = weight_bounds(s, u)
    xs_mid, w = sum(xs) / 2, sum(ws) / 2
    b = 1 / (1 + 2 * w)
    # 2*(x + p - 1/2) = 2*x - b. The ordinary check uses x + p.
    diff = abs(2 * xs_mid - b)
    m = net["conservation"]
    amounts = np.concatenate((x, forms[0]))[:, 0]
    gram = (m * amounts) @ m.T
    v = CHANGE[-1]
    return dict(
        free_mM=vector(x),
        free_to_root=float(xs_mid / Q(ref["free_mM"])),
        total_relative=float(diff / (2 * xs_mid + 1 - b)),
        free_pool_relative=float(diff / (2 * xs_mid + b)),
        free_pool_mM=float(sum(Q(float(c)) for c in amounts[:3])),
        host_gram_projection_mM=float(v @ gram @ v),
    )


def lag_row(solve, call, net, s, magnitude, ref):
    binder = np.ones((1, 1))
    u, ok, x, forms = map(np.asarray, solve(np.full((2, 1), 0.5), binder, net))
    if not bool(ok[0]) or not np.isfinite(u).all():
        return dict(accepted=False, u=vector(u), passed=False)
    assert u[0, 0] == u[1, 0]
    alt = {**net, "conservation": CHANGE @ net["conservation"]}
    fixed = np.full_like(u, math.log(ref["free_mM"]))
    rows = []
    for t in (0.0, magnitude, -magnitude):
        args = u, binder, t * DIRECTION
        target = (t * ref["lag_gain"]) * DIRECTION
        rows.append(
            dict(
                drive_mM_s=vector(args[2]),
                target=vector(target),
                native=response(call, (*args, net), target),
                prescribed_log=response(call, (fixed, *args[1:], net), target),
                changed_rows=response(call, (*args, alt), target),
            )
        )
    return dict(
        accepted=True,
        u=vector(u),
        resolution=resolution(s, float(u[0, 0]), x, forms, net, ref),
        cases=rows,
        passed=all(r["native"]["passed"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lag", action="store_true", help="Check lag after the native Newton read")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    rows = []
    for backend, xp in (("numpy", np), ("jax_jit_cpu", jnp)):

        def bind(fn, xp=xp):
            f = partial(fn, xp=xp)
            return f if xp is np else jax.jit(f)

        solve, call = bind(read), bind(lag if args.lag else evaluate)
        for s, magnitude in CASES:
            ref = equilibrium(s)
            net = layout(float(s))
            if args.lag:
                result = lag_row(solve, call, net, s, magnitude, ref)
            else:
                result = block_row(call, net, s, ref)
            rows.append(dict(backend=backend, log_weight=s, equilibrium=ref, **result))
    passed = all(r["passed"] for r in rows)
    print(
        json.dumps(
            dict(
                check="native_lag" if args.lag else "ligand_inverse_entries",
                tolerance=TOL,
                rows=rows,
                passed=passed,
            ),
            allow_nan=False,
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
