"""Compare paired cell and exterior charges, split work and integer rotor quotas.

The paired and rotor sections score the event kernel with CPU JAX x64 and NumPy.
The windows and live sections follow the cutoff cases through compiled and host execution.
Precision checks the exact stored-input convention separately from rounded multiplication.
"""

import argparse
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.execution.errors import NumericalError
from cells.execution.windows import WindowPolicy, iter_windows
from cells.kinds import transporter
from cells.laws.electrochemistry import CHARGE_PER_FMOL, R
from cells.models import pump_composite_adapter as adapter
from cells.operators import cell_growth
from cells.operators import moving_slot_division as division
from cells.registry.models import get_model
from tests.unit.test_pump_composite_writers import _msd_phase2b_world
from tests.unit.test_rotary_load_restart import _msd_tier3_compiled_world

BELOW = math.nextafter(0.5, 0.0)
ABOVE = math.nextafter(0.5, 1.0)


def event(f, a, r):
    return dict(
        time=0.004,
        mother="cell_0",
        daughter="cell_1",
        volume_fraction=f,
        area_fraction=a,
        rotor_fraction=r,
    )


def run_event(spec, compiled, fraction):
    model = get_model(spec.model)
    st, p = model.initial_values(spec)
    controls = control_values(spec, [0.004])
    u = type(controls)(*(v[0] for v in controls))
    assert list(st.division_active_cell_mask) == [1, 0] and u.division_due[0]
    assert float(u.division_rotor_fraction[0]) == fraction
    # The event comparisons start from the declared stocks at an exchange boundary.
    # The windows check below advances through the preceding four steps as well.
    for name, fn in (("numpy", partial(division.apply_events, xp=np)), ("jax", compiled)):
        post, ok = fn(st, u, p)
        post = jax.tree.map(np.asarray, post)
        if ok:
            assert list(post.division_active_cell_mask) == [1, 1]
            assert list(post.division_active_outside_mask) == [1, 1]
            assert list(post.division_event_count) == [1, 1]
        else:
            assert all(np.array_equal(x, y) for x, y in zip(st, post, strict=True))
        yield name, model, st, p, post, bool(ok)


def reference_work(f, a, q, stocks, outer, t):
    """Absolute ideal endpoints at equal exterior volumes. Standard terms cancel."""
    with localcontext() as ctx:
        ctx.prec = 60
        f, a, q, t, F = map(Decimal, map(float, (f, a, q, t, CHARGE_PER_FMOL)))
        cell = Decimal(0)
        for n, z, w in zip(stocks, (1, -1), (0.25, 0.75), strict=True):
            n = Decimal(float(n))
            diff = Decimal(w) * (a - f) * q / (z * F)
            x = f * n + diff
            y = n - x
            cell += x * (x / f).ln() + y * (y / (1 - f)).ln() - n * n.ln()
        # The exterior carrier is chloride. Both volumes are equal and fixed.
        first, second = map(Decimal, map(float, outer))
        tr = (1 - a) * q / F
        old = first * first.ln() + second * second.ln()
        new = (first - tr) * (first - tr).ln() + (second + tr) * (second + tr).ln()
        rt = Decimal(float(R)) * t / 1000
        return float(rt * cell), float(rt * (new - old))


def paired():
    compiled = jax.jit(partial(division.apply_events, xp=jnp))
    rows = []
    for storage in ("total", "increment"):
        for v, f, a in ((-0.060, 0.5, 0.5), (-0.060, 0.4, 0.6), (0.040, 0.6, 0.4), (0.0, 0.4, 0.6)):
            raw = _msd_phase2b_world(
                v_m0=v,
                with_channels=True,
                mismatch_carriers=[dict(species="K", weight=0.25), dict(species="Cl", weight=0.75)],
                events=[event(f, a, a)],
            )
            next(op for op in raw["model"]["operators"] if "grid" in op)["grid"]["storage_mode"] = (
                storage
            )
            spec = parse_spec(raw)
            assert list(spec.model.species_ids)[:2] == ["K", "Cl"]
            for backend, model, st, p, out, ok in run_event(spec, compiled, a):
                assert ok and int(p.division_counter_ion_row) == 1
                assert p.extracellular_volume[0] == p.extracellular_volume[1]
                view = model.view(p, out, xp=np)
                phi = adapter.node_potentials(out, view, xp=np)
                vm = np.asarray(adapter.patch_voltages(phi, view, xp=np))
                q = float(p.initial_cell_charge_C[0])
                actual = p.amount_reference + out.amount_increment
                mother = p.amount_reference[:, 0] + st.amount_increment[:, 0]
                expected = f * mother
                expected[:2] += (a - f) * q / CHARGE_PER_FMOL * np.array([0.25, -0.75])
                stock_err = max(
                    np.max(abs(actual[:, 0] - expected)), np.max(abs(actual.sum(axis=1) - mother))
                )
                ci = (1 - a) * q / CHARGE_PER_FMOL
                ext_delta = out.extracellular_amount_increment - st.extracellular_amount_increment
                transfer = np.zeros_like(ext_delta)
                transfer[1] = [-ci, ci]
                charge = CHARGE_PER_FMOL * p.valence
                inside = view.initial_cell_charge_C + (charge * out.amount_increment).sum(axis=0)
                outside = view.initial_outside_charge_C + (
                    charge * out.extracellular_amount_increment
                ).sum(axis=0)
                q_err = np.max(abs(inside - q * np.array([a, 1 - a])))
                plate_err = np.max(abs(inside + outside))
                voltage_err = np.max(abs(vm - v))
                caps = p.membrane_capacitance + out.membrane_capacitance_increment_F
                cap_err = abs((caps @ (vm**2) - p.membrane_capacitance[0] * v**2) * 0.5e12)
                cell, ext = reference_work(
                    f, a, q, mother[:2], p.extracellular_amount_reference[1], p.temperature
                )
                work = float(out.division_split_work_pJ.sum())
                work_err = abs(work - (cell + ext))
                assert cell >= -1e-50 and (f == a or v == 0 or cell > 0)
                assert division.OPERATOR.HEAT_FIELDS == ()
                other_err = np.max(abs(ext_delta - transfer))
                passed = (
                    stock_err < 1e-15
                    and other_err < 1e-18
                    and q_err < 1e-25
                    and plate_err < 1e-25
                    and voltage_err < 1e-13
                    and cap_err < 1e-14
                    and work_err < 1e-13
                )
                rows.append(
                    dict(
                        storage=storage,
                        backend=backend,
                        V=v,
                        volume_share=f,
                        area_share=a,
                        stock_error_fmol=float(stock_err),
                        exterior_error_fmol=float(other_err),
                        charge_error_C=float(q_err),
                        pair_error_C=float(plate_err),
                        voltage_error_V=float(voltage_err),
                        capacitor_error_pJ=float(cap_err),
                        work_pJ=work,
                        cell_pJ=cell,
                        exterior_pJ=ext,
                        work_error_pJ=work_err,
                        passed=bool(passed),
                    )
                )
    return rows


def rotor_spec(n, r, allow):
    raw = _msd_tier3_compiled_world(events=[event(0.5, 0.5, r)])
    model = raw["model"]
    model[transporter.MODEL_KEY]["rotors"][0]["count"] = n
    next(op for op in model["operators"] if op["law"] == division.LAW_ID)[
        "allow_nonmotile_daughter"
    ] = allow
    return parse_spec(raw)


def decision(n, r, allow, actual):
    quota = Fraction(r) * n
    assert quota == Fraction(r * n)  # powers of two remove multiplication ambiguity
    first = math.floor(quota)
    expected = [first, n - first] if allow or 0 < first < n else None
    return dict(
        rotors=n,
        fraction=r,
        quota=float(quota),
        allow_nonmotile=allow,
        expected=expected,
        observed=actual,
        passed=expected == actual,
    )


def rotors():
    compiled = jax.jit(partial(division.apply_events, xp=jnp))
    rows = []
    for n in (2, 4):
        for r in (0.25, BELOW, 0.5, ABOVE, 0.75, math.nextafter(1.0, 0.0)):
            for allow in (False, True):
                spec = rotor_spec(n, r, allow)
                for backend, _, _, p, post, ok in run_event(spec, compiled, r):
                    assert p.rotor_count[0] == n
                    actual = (
                        (p.rotor_count + post.division_rotor_count_increment).tolist()
                        if ok
                        else None
                    )
                    rows.append(dict(backend=backend, **decision(n, r, allow, actual)))
    return rows


def quota_grid():
    """Concentrate the arithmetic test on integer cuts, up to the public count cap."""
    samples = set()
    for n in [*range(2, 65), 100, 2**20 + 1, 2**32 - 1, 2**52 + 1, 2**53 - 1, 2**53]:
        cuts = range(1, n + 1) if n <= 100 else (1, 2, n // 2, n - 1, n)
        samples.add((n, 0.0))
        for k in cuts:
            t = k / n
            for r in (math.nextafter(t, 0.0), t, math.nextafter(t, 1.0)):
                samples.add((n, r))
    return sorted(samples)


def compare_products():
    # For a rounded integer p only, the lost product's sign decides which side
    # of p contains the exact quota. Check the sign directly against Fractions.
    points = quota_grid()
    n, r = np.asarray(points, dtype=np.float64).T
    exact = [Fraction(x) * count for count, x in points]
    floor = np.asarray([math.floor(x) for x in exact], dtype=np.int64)
    nearest = np.asarray([float(x) for x in exact])
    correction = np.asarray([x < Fraction(float(x)) for x in exact])
    nj, rj = jnp.asarray(n), jnp.asarray(r)

    def product(a, b, xp=jnp):
        p, e = cell_growth._two_prod(a, b, xp=xp)
        k = xp.floor(p)
        down = (p == k) & (e < 0)
        # Keep separate diagnostics for the rounded product and remainder,
        # but score the actual quota function used by the event on D534.
        return p, down, division._exact_product_floor(a, b, xp=xp)

    checks = {
        "numpy": product(n, r, xp=np),
        "jax": jax.jit(product)(nj, rj),
        "fixed_count": jax.jit(lambda b: product(nj, b))(rj),
        "fixed_share": jax.jit(lambda a: product(a, rj))(nj),
        "fixed_both": jax.jit(lambda: product(nj, rj))(),
    }
    stats = {}
    for key, (p, down, recovered) in checks.items():
        p, down, recovered = np.asarray(p), np.asarray(down), np.asarray(recovered)
        at_cut = p == np.floor(p)
        stats[key] = dict(
            rounding_misses=int(np.sum(p != nearest)),
            sign_misses=int(np.sum(down != (at_cut & correction))),
            corrected_floor_misses=int(np.sum(recovered != floor)),
        )
    return dict(
        samples=len(points),
        plain_product_misses=int(np.sum(np.floor(nearest) != floor)),
        modes=stats,
        passed=all(not any(v.values()) for v in stats.values()),
    )


def precision():
    """Compare the published event to floor of the exact product of the two inputs."""
    compiled = jax.jit(partial(division.apply_events, xp=jnp))
    rows = []
    for n, r in (
        (2, BELOW),
        (3, 1 / 3),
        (3, math.nextafter(1 / 3, 1.0)),
        (3, 2 / 3),
        (10, 0.1),
        (10, 0.3),
        (100, 0.58),
        (4, 0.5),
    ):
        quota = Fraction(r) * n
        first = math.floor(quota)
        for allow in (False, True):
            expected = [first, n - first] if allow or 0 < first < n else None
            for backend, _, _, p, post, ok in run_event(rotor_spec(n, r, allow), compiled, r):
                assert p.rotor_count[0] == n
                actual = (
                    (p.rotor_count + post.division_rotor_count_increment).tolist() if ok else None
                )
                rows.append(
                    dict(
                        backend=backend,
                        rotors=n,
                        fraction=r,
                        allow_nonmotile=allow,
                        exact_product=str(quota),
                        rounded_product=r * n,
                        plain_floor=math.floor(r * n),
                        exact_floor=first,
                        expected=expected,
                        observed=actual,
                        passed=actual == expected,
                    )
                )
    return rows


def live():
    """Replay the six D513 host decisions and check accepted allocations after a real step."""
    from cells.definitions.specs import ConfigError
    from cells.execution.live_session import LiveMotorSession

    rows = []
    for n, r in (
        (2, 0.25),
        (2, BELOW),
        (2, 0.5),
        (4, BELOW),
        (4, 0.5),
        (4, math.nextafter(1.0, 0.0)),
    ):
        raw = _msd_tier3_compiled_world(events=[], jit=False)
        raw["model"][transporter.MODEL_KEY]["rotors"][0]["count"] = n
        with LiveMotorSession(parse_spec(raw)) as session:
            session.advance_to(0.004, observe="end")
            before = session.checkpoint
            assert session.active_cell_ids == ("cell_0",) and not session.division_history
            try:
                session.divide_cell("cell_0", rotor_fraction=r)
            except ConfigError as exc:
                if "moving_slot_division.apply_division_event refused" not in str(exc):
                    raise
                assert not session.division_history and session.checkpoint is before
                actual = None
            else:
                session.advance_to(0.006, observe="end")
                assert len(session.division_history) == 1
                assert session.active_cell_ids == ("cell_0", "cell_1")
                cp = session.checkpoint
                actual = np.asarray(
                    cp.layout.rotor_count + cp.state.division_rotor_count_increment
                ).tolist()
            rows.append(decision(n, r, False, actual))
    return rows


def windows():
    rows = []
    for n in (2, 4):
        spec = rotor_spec(n, BELOW, False)
        last = None
        try:
            for w in iter_windows(spec, WindowPolicy(window_steps=2, row_checks="device")):
                assert w.row_checks.decided_by == "device" and not w.row_checks.failing
                last = w.final
        except NumericalError as exc:
            if n != 2 or "domain failure on [0.004, 0.005]" not in str(exc):
                raise
            actual = None
        else:
            assert list(last.state.division_active_cell_mask) == [1, 1]
            actual = np.asarray(
                last.layout.rotor_count + last.state.division_rotor_count_increment
            ).tolist()
        rows.append(decision(n, BELOW, False, actual))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sections = dict(paired=paired, rotors=rotors, windows=windows, precision=precision, live=live)
    parser.add_argument("section", choices=sections)
    selected = parser.parse_args().section
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    rows = sections[selected]()
    result = dict(rows=rows, passed=all(r["passed"] for r in rows))
    if selected == "precision":
        result["arithmetic"] = compare_products()
        result["passed"] &= result["arithmetic"]["passed"]
    print(json.dumps({selected: result}, indent=2, allow_nan=False))
    raise SystemExit(int(not result["passed"]))
