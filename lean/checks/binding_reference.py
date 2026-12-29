"""Binding coordinates, a small H inventory and a shared release limit.

--rays tests exclusive release forms with different integer counts. Only
the normalized network directions determine the score. Primitive integer
directions are a separate diagnostic.

NumPy and compiled CPU JAX solve the same direct Newton equations. Only
the positive-input cases also pass through the tissue parser and stage
read. A refused iterate is never used as an equilibrium measurement.
"""

import argparse
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction

import binding_feasibility as bf
import binding_vertices as bv
import jax
import numpy as np

from cells.kinds import proton_buffer
from cells.laws.reactions import rapid_binding as kernel
from tests.unit.test_proton_buffer_kind import host

# Independent root checks in these well-conditioned scalar coordinates.
# These are diagnostics, not a change to the engine's residual test.
ROOT_RTOL = 1e-11
READ_RTOL = 1e-9  # Reconstructing a held amount from the increment loses digits.


def measure(valid, x, expected, *, rtol=ROOT_RTOL):
    """A zero or negative margin requires refusal. It has no reference root."""
    if not valid:
        return dict(valid=False, passed=expected is None)
    if x is None or not math.isfinite(x) or x <= 0 or expected is None:
        return dict(valid=True, passed=False)
    return dict(
        valid=True,
        free_H_mM=x,
        relative_error=x / expected - 1,
        passed=math.isclose(x, expected, rel_tol=rtol, abs_tol=0.0),
    )


def solve(net, tl, tb, expected):
    # Use the general Newton path explicitly for *both* coordinates.
    # The network's preferred shortcut for a one-site buffer is a separate check.
    args = tl, tb, net["log_beta"], net["counts"], net["present"], *bf.fixture.masks(net, 1)
    out = {}
    for name, read in bf.SOLVERS.items():
        with np.errstate(all="ignore"):
            u, ok = read(*args, vertices=net["margin_vertices"])
        x = math.exp(float(u[0, 0])) if ok[0] else None
        out[name] = measure(bool(ok[0]), x, expected)
    return out


def rebase(net):
    """[1, K/x] becomes [1, x/K] in the opposite order, shifting H by sum(B)."""
    assert net["path"] == "newton" and np.all(net["counts"][:, :, 0] == [0, -1])
    binders = tuple(
        (f"b{i}", ((f"u{i}", (), 0.0), (f"v{i}", (("H", 1),), -float(w))), 1.0, (("H", 1.0),))
        for i, w in enumerate(net["log_beta"][:, 1])
    )
    other = kernel.network(("H",), binders)
    assert np.array_equal(other["counts"], net["counts"][:, ::-1] + 1)
    assert np.array_equal(other["log_beta"], net["log_beta"][:, ::-1] - net["log_beta"][:, 1:])
    assert np.array_equal(other["margin_vertices"], net["margin_vertices"])
    return other


def signed_rows():
    """One declared order per case. binding_feasibility.py --orders covers permutations."""
    for case, h, amounts in bf.RELEASE_CASES:
        signed = bf.release_network(len(amounts))
        shifted = rebase(signed)
        tb = np.array(amounts)[:, None]
        targets = [h]
        if not case.endswith("_control"):
            targets += [math.nextafter(h, side * math.inf) for side in (-1, 1)]
        for total in targets:
            ticks, denominator = bf.release_ticks(total, amounts)
            room = Fraction(ticks, denominator)
            assert Fraction(float(room)) == room
            bracket = bf.positive_bracket(signed, total, ticks, denominator)
            root = bracket["positive_root_mM"] if bracket else None
            original = solve(signed, np.array([[total]]), tb, root)
            translated = solve(shifted, np.array([[float(room)]]), tb, root)
            yield dict(
                case=case,
                total_H_mM=total,
                binder_totals_mM=amounts,
                exact_room_mM=str(room),
                root_mM=root,
                signed=original,
                shifted=translated,
                passed=all(x["passed"] for t in (original, translated) for x in t.values()),
            )


def independent_root(h, b, k):
    """Monotone one-site balance x + B x/(K+x) = H in mM."""
    lo, hi = D(0), h
    for _ in range(240):
        mid = (lo + hi) / 2
        if mid + b * mid / (k + mid) > h:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) / 2)


def search_steps(net, tl, tb, k, root):
    """At twice the root, test descent and a planted uphill direction.

    Hold every other ligand fixed. In both fixtures this component consists
    of H and buf1 alone. Compare changes to 80-digit evaluations at the
    same binary64 trial positions, independently of the stopping iteration.
    """
    h, b = D.from_float(float(tl[0, 0])), D.from_float(float(tb[0, 0]))
    held, cl, cb = bf.fixture.masks(net, 1)
    label = int(np.flatnonzero(cl[:, 0, 0])[0])
    assert cl[label, :, 0].sum() == cb[label, :, 0].sum() == cb[label, 0, 0] == 1
    args = tl, tb, net["log_beta"], net["counts"], net["present"], held, cl, cb
    u = np.zeros_like(tl)
    u[0, 0] = math.log(2 * root)
    gradient = kernel.residual(u, *args[:6], xp=np)[0]
    step = -kernel._spd_solve(kernel._hessian(u, *args[1:6], xp=np), gradient, xp=np)
    assert kernel.FULL_STEP < -step[0, 0] < kernel.STEP_CAP

    def energy(v):
        z = D.from_float(float(v[0, 0]))
        ref = z.exp() - h * z + b * (1 + z.exp() / k).ln()
        return float(kernel._phi(v, *args, xp=np)[label, 0]), ref

    phi, exact = energy(u)
    log_p = float(kernel._forms(u, *args[2:5], xp=np)[1][0, 0])
    tail = float((1 + D.from_float(float(u[0, 0])).exp() / k).ln())
    assert tail > 0  # A dropped tail cannot pass a purely relative check.
    trials = []
    for alpha in [2.0**-j for j in range(kernel.LINE_STEPS)] + [-1.0]:
        v = u.copy()
        v[0, 0] += alpha * step[0, 0]
        trial, oracle = energy(v)
        arm = float(kernel.ARMIJO * alpha * (gradient[0, 0] * step[0, 0]))
        accept = trial <= phi + arm
        expected = oracle <= exact + D.from_float(arm)
        assert expected == (alpha > 0)
        trials.append(
            dict(
                alpha=alpha,
                drop=phi - trial,
                reference_drop=float(exact - oracle),
                accept=accept,
                expected=expected,
                passed=accept == expected,
            )
        )
    return dict(
        log_partition=log_p,
        expected_log_partition=tail,
        trials=trials,
        passed=math.isclose(log_p, tail, rel_tol=ROOT_RTOL, abs_tol=0.0)
        and all(t["passed"] for t in trials),
    )


def tissue(raw, root):
    stage = "parse"
    try:
        spec = bf.parse_spec(raw)
        stage = "bind"
        _, state, p, _ = host(spec)
        stage = "read"
        read, ok = proton_buffer.stage_read(state, p, xp=np)
    except (bf.ConfigError, ValueError) as exc:
        return dict(stage=stage, refusal=str(exc), valid=False, passed=False)
    row = list(spec.model.species_ids).index("H")
    x = float((p.amount_reference + read.amount_increment)[row, 0] / p.volume[0])
    return dict(stage=stage, **measure(bool(ok), x, root, rtol=READ_RTOL))


def positive_rows():
    for series in ("S1", "S5"):
        lig, binders, _, net = bf.fixture.system(series)
        assert lig[0] == "H" and binders[0] == "buf1"
        counts = net["counts"]
        assert np.array_equal(counts[0, :, 0], [0, 1]) and not counts[0, :, 1:].any()
        assert not counts[1:, :, 0].any() and net["log_beta"][0, 0] == 0.0
        k = (-D.from_float(float(net["log_beta"][0, 1]))).exp()
        tl, tb = (a[:, :1].copy() for a in bf.fixture.totals(series, lig, binders))
        vol = bf.reference_cell(series, 0)[0]["model"]["cells"][0]["volume_pL"]
        unit = 1.0 / (602214076.0 * vol)
        traces = [2.0**-52, 2.0**-54, 3 * 2.0**-54, 3 * 2.0**-53]
        for target in [None, 1e-12, unit, 10 * unit, *traces]:
            raw, _ = bf.reference_cell(series, 0)
            cell = raw["model"]["cells"][0]
            stock = cell["initial_amount_fmol"]
            assert vol == cell["volume_pL"]
            if target is not None:
                cell["fixed_charge_equivalent_fmol"] -= vol * target - stock["H"]
                stock["H"] = vol * target
            h, b = stock["H"] / vol, stock["buf1"] / vol
            tl[0, 0], tb[0, 0] = h, b
            root = independent_root(D.from_float(h), D.from_float(b), k)
            direct = solve(net, tl, tb, root)
            x, ok = kernel.b4.free_proton(
                np.array([h]), np.array([[b]]), np.array([[float(k)]]), xp=np
            )
            one = measure(bool(ok[0]), float(x[0]), root)
            read = tissue(raw, root)
            step = search_steps(net, tl, tb, k, root) if target in traces else None
            yield dict(
                series=series,
                target_mM=target,
                stored_H_mM=h,
                binder_mM=b,
                volume_pL=vol,
                H_molecule_equivalents=stock["H"] * 602214076.0,
                root_mM=root,
                direct=direct,
                one_buffer=one,
                tissue=read,
                search=step,
                passed=all(t["passed"] for t in (*direct.values(), one, read))
                and (step is None or step["passed"]),
            )


def competing_root(totals, room):
    """For unit-weight release forms x_i (x_i - H_i) = C.

    C is the unspent binder and C + sum(x_i) = room. This scalar left
    side increases from zero for our negative H_i. Bisect it independently
    of the engine's log-space Newton iteration and its residual scale.
    """
    h = tuple(map(D.from_float, totals))
    assert min(-x for x in h) > 0 and room > 0
    amount = D(room.numerator) / room.denominator

    def concentrations(c):
        return [2 * c / ((v * v + 4 * c).sqrt() - v) for v in h]

    a, b = D(0), amount
    for _ in range(210):
        c = (a + b) / 2
        if c + sum(concentrations(c)) > amount:
            b = c
        else:
            a = c
    c = (a + b) / 2
    free = concentrations(c)
    assert abs(c + sum(free) - amount) < D("1e-58") * amount
    assert all(abs(x * (x - v) - c) < D("1e-58") * c for x, v in zip(free, h, strict=True))
    return list(map(float, free))


def joint_rows():
    """Reuse the three-ligand vertex control with one release at most per binder.

    The exact feasibility boundary lies at H0+H1+H2+B=0 for negative totals.
    Compare positivity of the minimum and the guarded solver separately.
    No tissue run is implied by these signed direct-kernel inputs.
    """
    (triple,) = (x for x in bv.controls() if x[0] == "three_ligand_interior")
    _, counts, present, _, diagonal = triple
    ligands = ("X", "Y", "Z")
    forms = (("base", (), 0.0),) + tuple(
        (f"rel{i}", ((s, -1),), 0.0) for i, s in enumerate(ligands)
    )
    net = kernel.network(ligands, (("choice", forms, 1.0, tuple((s, 1.0) for s in ligands)),))
    assert np.array_equal(net["counts"], counts)
    assert np.array_equal(net["present"], present)
    shapes = [tuple(tuple(map(int, row)) for row in counts[0])]
    exact, vertices = kernel.margin_vertices(counts, present)
    assert np.array_equal(vertices, net["margin_vertices"])
    assert set(exact) == bv.reference_vertices(shapes, 3)
    assert len(exact) == 7 and diagonal == (Fraction(1, 3),) * 3
    # Diagnostic only. Each exact ray admits zero/one weights. Rescaling
    # preserves positivity, but need not preserve the value or the minimizer.
    rays = np.array([[int(x > 0) for x in v] for v in exact], dtype=float)
    assert np.array_equal(vertices, rays / rays.sum(axis=1, keepdims=True))
    # The first two points have comfortable margins on either side.
    points = [(-0.25, -0.25, -0.25), (-0.375, -0.375, -0.375)]
    for h in (-1 / 16, -3 / 8, -7 / 16):
        boundary = -1.0 - 2 * h
        points.extend(
            (h, h, z)
            for z in (
                math.nextafter(boundary, -math.inf),
                boundary,
                math.nextafter(boundary, math.inf),
            )
        )
    tb = np.ones((1, 1))
    held, cl, cb = bf.fixture.masks(net, 1)
    assert held.all()
    for totals in points:
        tl = np.array(totals)[:, None]
        ticks = tuple(map(Fraction, totals))
        room = 1 + sum(ticks)
        margins = {d: bv.exact_margin(d, shapes, ticks, [1]) for d in exact}
        expected = room > 0
        assert margins[diagonal] == min(margins.values()) == room / 3
        assert (min(margins.values()) > 0) == expected
        weighted = math.fsum(x * (1 / 3) for x in (*totals, 1.0))
        scaled = math.fsum((*totals, 1.0)) / 3
        assert scaled == float(room / 3)
        reference = competing_root(totals, room) if expected else None
        for name, run in bf.MARGINS.items():
            margin = float(run(tl, tb, net["counts"], net["present"], vertices, held)[0])
            ray_positive = bool(run(tl, tb, net["counts"], net["present"], rays, held)[0] > 0)
            args = tl, tb, net["log_beta"], net["counts"], net["present"], held, cl, cb
            with np.errstate(all="ignore"):
                u, ok = bf.SOLVERS[name](*args, vertices=vertices)
            good = bool(ok[0])
            free = [math.exp(float(y)) for y in u[:, 0]] if good else None
            root_ok = None
            if good and expected:
                root_ok = bool(np.allclose(free, reference, rtol=ROOT_RTOL, atol=0.0))
            yield dict(
                totals_mM=totals,
                binder_mM=1.0,
                exact_mM=str(room / 3),
                expected=expected,
                rounded_products_mM=weighted,
                scale_after_sum_mM=scaled,
                backend=name,
                margin_mM=margin,
                valid=good,
                margin_ok=(margin > 0) == expected,
                integer_ray_positive=ray_positive,
                reference_free_mM=reference,
                returned_free_mM=free,
                root_ok=root_ok,
                passed=(margin > 0) == expected and good == expected and root_ok is not False,
            )


def ray_budget(counts, totals, room, returned):
    """Bound the free concentrations from one 1 mM binder and unit form weights."""
    y = tuple(map(Fraction, returned))
    assert room > 0 and min(y) > 0 and max(totals) < 0 and min(counts) > 0
    weighted = sum(v / k for v, k in zip(y, counts, strict=True))
    # At the root, x_j <= k_j R. The base b equals p_j x_j^k_j,
    # where 0 < p_j <= 1 is the concentration of release form j.
    cap = min((k * room) ** k for k in counts)
    assert cap < room
    lower_error = max(Fraction(), weighted / room - 1, 1 - weighted / (room - cap))

    def bases(scale):
        for v, k, t in zip(y, counts, totals, strict=True):
            x = scale * v
            yield (x - t) * x**k / k

    # Some true x_j is >= y_j (R-cap)/weighted and some x_i <= y_i R/weighted.
    # Each form's base estimate increases with x, so compare intervals for b.
    lo = min(bases((room - cap) / weighted))
    hi = max(bases(room / weighted))
    tol = Fraction(1, 10**11)
    certified = max(bases(1 / (1 + tol))) <= lo and hi <= min(bases(1 / (1 - tol)))
    assert not certified or lower_error <= tol
    return dict(
        free_share=float(weighted / room),
        base_share_upper=str(cap / room),
        relative_error_lower=str(lower_error),
        relative_tolerance=str(tol),
        contradicted=lower_error > tol,
        certified=certified,
    )


# Five synthetic binders straddle the denominator clearing limit of 256.
# Each has seven vertices, with one strictly inside the simplex.
RAY_COUNTS = ((7, 9, 11), (7, 8, 13), (1, 18, 26), (7, 10, 11), (7, 9, 13))


def ray_rows(release):
    """Change only the last total by one float on each side of zero room."""
    ligands = ("X", "Y", "Z")
    forms = (("base", (), 0.0),) + tuple(
        (f"rel{s}", ((s, -k),), 0.0) for s, k in zip(ligands, release, strict=True)
    )
    net = kernel.network(ligands, (("choice", forms, 1.0, tuple((s, 1.0) for s in ligands)),))
    counts, present = net["counts"], net["present"]
    a, b, c = release
    shapes = [[(0, 0, 0), (-a, 0, 0), (0, -b, 0), (0, 0, -c)]]
    assert np.array_equal(counts, shapes) and present.all() and not net["log_beta"].any()
    exact, vertices = kernel.margin_vertices(counts, present)
    assert np.array_equal(vertices, net["margin_vertices"])
    assert len(exact) == 7 and set(exact) == bv.reference_vertices(shapes, 3)
    integer = [[int(x * math.lcm(*(v.denominator for v in ray))) for x in ray] for ray in exact]
    rays = np.array(integer, dtype=float)
    common = math.lcm(*release)
    weights = [common // k for k in release]
    assert weights in integer
    den = sum(weights)
    edge = -c / 2
    totals = np.array(
        [[-a / 4, -b / 4, math.nextafter(edge, z)] for z in (-math.inf, edge, math.inf)]
    ).T.copy()
    tb = np.ones((1, 3))
    held, cl, cb = bf.fixture.masks(net, 3)
    assert held.all()

    def solve(name, directions):
        margin = bf.MARGINS[name](totals, tb, counts, present, directions, held)
        with np.errstate(all="ignore"):
            u, ok = bf.SOLVERS[name](
                totals, tb, net["log_beta"], counts, present, held, cl, cb, vertices=directions
            )
        return np.asarray(margin), np.asarray(u), np.asarray(ok)

    for name in bf.MARGINS:
        # Only the normalized rows are production inputs. Integer rays
        # preserve the strict sign but rescale the different margins.
        native, control = solve(name, vertices), solve(name, rays)
        for col, values in enumerate(totals.T):
            t = tuple(map(Fraction, values))
            room = 1 + sum(x / k for x, k in zip(t, release, strict=True))
            expected = room > 0
            target = min(bv.exact_margin(d, shapes, t, [1]) for d in exact)
            assert target == common * room / den
            assert expected == (col == 2)
            # A unit release obeys b = x(x-t) > x(-t). If even the base
            # cap forces x below half a subnormal, require a correct
            # positive margin and a refusal. Retain the real-valued test.
            cap = min((k * room) ** k for k in release) if expected else None
            below_range = expected and any(
                k == 1 and cap <= -v / 2**1075 for k, v in zip(release, t, strict=True)
            )
            results = []
            for margins, u, ok in (native, control):
                valid = bool(ok[col])
                free = [math.exp(float(v)) for v in u[:, col]] if valid else None
                budget = None
                if valid and expected and min(free) > 0:
                    budget = ray_budget(release, t, room, free)
                results.append(
                    dict(
                        margin_positive=bool(margins[col] > 0),
                        valid=valid,
                        free_mM=free,
                        budget=budget,
                    )
                )
            prod, alt = results
            margin_ok = prod["margin_positive"] == expected
            raw = margin_ok and prod["valid"] == expected
            if expected and prod["valid"]:
                raw = raw and prod["budget"] is not None and prod["budget"]["certified"]
            yield dict(
                counts=release,
                weights=weights,
                denominator=den,
                totals_mM=values.tolist(),
                room_mM=str(room),
                exact_margin_mM=str(target),
                expected=expected,
                backend=name,
                margin_mM=float(native[0][col]),
                native=prod,
                integer_control=alt,
                margin_ok=margin_ok,
                real_valued_pass=raw,
                below_binary64=below_range,
                passed=(margin_ok and not prod["valid"]) if below_range else raw,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--joint", action="store_true", help="three competing release forms")
    modes.add_argument(
        "--rays", action="store_true", help="unequal release counts near a shared limit"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]), localcontext() as ctx:
        ctx.prec = 80
        if args.joint or args.rays:
            rows = (
                list(joint_rows()) if args.joint else [r for ks in RAY_COUNTS for r in ray_rows(ks)]
            )
            passed = all(r["passed"] for r in rows)
            print(json.dumps(dict(rows=rows, passed=passed), indent=2, allow_nan=False))
            raise SystemExit(0 if passed else 1)
        signed, positive = list(signed_rows()), list(positive_rows())
    passed = all(r["passed"] for r in signed + positive)
    print(
        json.dumps(
            dict(
                signed=signed,
                positive=positive,
                root_rtol=ROOT_RTOL,
                read_rtol=READ_RTOL,
                passed=passed,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(0 if passed else 1)
