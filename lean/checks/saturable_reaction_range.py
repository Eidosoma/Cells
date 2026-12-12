"""FR-89 CPU replay of stage admission, booked extent and one-way amounts at extreme scales."""

import argparse
import json
import math
from decimal import Decimal, localcontext
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from saturable_reaction import DATA, extreme, host, route

from cells.definitions.specs import parse_spec
from cells.execution.runner import NumericalError, run, timeline
from cells.operators import species_reactions as sr
from tests.unit.test_species_reactions_halfstep import RT_PJ, row


def execution_modes(read, state, layout, h):
    """Vary which native arguments the CPU compiler knows when it traces the half-step."""
    native = partial(read, xp=jnp)
    s, p = jax.tree.map(jnp.asarray, (state, layout))
    return {
        "numpy": read(state, layout, h, xp=np),
        "jax_runtime": jax.jit(native)(s, p, jnp.asarray(h)),
        "jax_fixed_h": jax.jit(lambda st, ly: native(st, ly, h))(s, p),
        "jax_fixed_layout_and_h": jax.jit(lambda st: native(st, p, h))(s),
        "jax_fixed": jax.jit(lambda: native(s, p, h))(),
    }


def compare(expected, modes):
    observations = {}
    failures = {}
    for mode, values in modes.items():
        assert values.keys() == expected.keys()
        measured = {key: np.asarray(value).item() for key, value in values.items()}
        failed = []
        for key, want in expected.items():
            actual = measured[key]
            if isinstance(want, bool):
                agrees = actual == want
            else:
                agrees = math.isclose(actual, want, rel_tol=5e-12, abs_tol=0.0)
                if not math.isfinite(actual):
                    measured[key] = str(actual)
            if not agrees:
                failed.append(key)
        observations[mode] = measured
        if failed:
            failures[mode] = failed
    return dict(expected=expected, observations=observations, failures=failures)


def admission(stock, capacity, h, saturated):
    # At A = B the one-share spectral number equals twice the consumption number.
    a, k, dt = map(Decimal.from_float, (stock, capacity, h))
    denominator = 1 + 2 * a if saturated else 1
    load = dt * k / denominator
    accepted = load <= Decimal("0.5") and 2 * load <= 1
    km = {"A": 1.0, "B": 1.0} if saturated else {}
    _, _, op, state, layout = host(
        ("A", "B"), [stock, stock], [route("ab", {"A": 1}, {"B": 1}, rate=capacity, km=km)]
    )

    def read(st, p, dt, *, xp):
        multiplier = xp.ones(1)
        net = sr._extended_network(p, multiplier, xp=xp)
        amounts = sr.node_amounts(st, p, xp=xp)
        _, stage_ok, load, spectral, _ = sr._extended_stage_rates(amounts, net, p, dt, xp=xp)
        _, half_step_ok = op.half_step(
            st, dt, SimpleNamespace(reaction_multiplier=multiplier), p, xp=xp
        )
        result = dict(
            load=load, spectral=spectral, stage_accepted=stage_ok, half_step_accepted=half_step_ok
        )
        if accepted:
            result["stage_heat_pJ"] = sr._extended_half_step_terms(
                st, multiplier, dt, p, xp=xp
            ).quadrature[0]
        return result

    expected = dict(
        load=float(load),
        spectral=float(2 * load),
        stage_accepted=accepted,
        half_step_accepted=accepted,
    )
    if accepted:
        expected["stage_heat_pJ"] = 0.0
    return compare(expected, execution_modes(read, state, layout, h))


def transfer_reference(a, b, capacity, h):
    """Integrate the linear A ⇌ B stage rates with exact rational SSPRK weights in Decimal."""
    a, b, capacity, h = map(Decimal.from_float, (a, b, capacity, h))
    k = h * capacity
    e1 = k * (a - b)
    a2, b2 = a - e1, b + e1
    e2 = k * (a2 - b2)
    a3, b3 = a - (e1 + e2) / 4, b + (e1 + e2) / 4
    stages = ((a, b, 1), (a2, b2, 1), (a3, b3, 4))
    forward = sum(w * k * x for x, _, w in stages) / 6
    reverse = sum(w * k * y for _, y, w in stages) / 6
    # The A − B mode has eigenvalue −2 × capacity. Factor its SSPRK(3,3) polynomial
    # before evaluating the change so small extents survive subtraction from the initial state.
    extent = (a - b) * k * (1 - k + 2 * k**2 / 3)
    quad = RT_PJ * sum(w * k * (x - y) * (x / y).ln() for x, y, w in stages) / 6
    return dict(
        plain_accepted=True,
        labelled_accepted=True,
        extent=float(extent),
        delta_a=float(-extent),
        delta_b=float(extent),
        forward=float(forward),
        reverse=float(reverse),
        stage_forward=float(forward),
        stage_reverse=float(reverse),
        stage_heat_pJ=float(quad),
    )


def transfer(a, b, capacity, h):
    spec, _, op, state, layout = host(
        ("A", "B"), [a, b], [route("ab", {"A": 1}, {"B": 1}, rate=capacity)]
    )
    ra, rb = row(spec, "A"), row(spec, "B")

    def read(st, p, dt, *, xp):
        m = xp.ones(1)
        control = SimpleNamespace(reaction_multiplier=m)
        after, ok = op.half_step(st, dt, control, p, xp=xp)
        labels = (xp.asarray([ra, rb]), xp.asarray([[1.0, 0.0], [1.0, 0.0]]))
        _, label_ok, (out, _, _), stages = op.half_step(
            st, dt, control, p, xp=xp, labels=labels, stages=True
        )
        terms = sr._extended_half_step_terms(st, m, dt, p, xp=xp)
        # Weight the three *amounts* returned by the label interface, after multiplying by h.
        weights = xp.asarray([1.0, 1.0, 4.0])
        return dict(
            plain_accepted=ok,
            labelled_accepted=label_ok,
            extent=after.reaction_extent_fmol[0] - st.reaction_extent_fmol[0],
            delta_a=after.amount_increment[ra, 0] - st.amount_increment[ra, 0],
            delta_b=after.amount_increment[rb, 0] - st.amount_increment[rb, 0],
            forward=out[0, 0],
            reverse=out[1, 0],
            stage_forward=xp.sum(weights * stages.forward[:, 0]) / 6,
            stage_reverse=xp.sum(weights * stages.reverse[:, 0]) / 6,
            stage_heat_pJ=terms.quadrature[0],
        )

    return compare(transfer_reference(a, b, capacity, h), execution_modes(read, state, layout, h))


def runner_cases():
    """Compare one compiled composite tick (two reaction half-steps) with the exact extent."""
    cases = [
        ("ordinary_transfer", 1.0, 0.5, 1.0, 1e-7, True),
        ("tiny_step_transfer", 1.0, 0.5, 1e300, 1e-307, True),
        ("ordinary_refusal", 1.0, 1.0, 80.0, 0.01, False),
        ("small_stock_refusal", 2.5e-308, 2.5e-308, 8e159, 1e-160, False),
        ("small_stock_admitted", 2.5e-308, 2.5e-308, 8e159, 1.25e-161, True),
    ]
    rows = []
    for name, a, b, capacity, h, admitted in cases:
        spec, _, _, _, _ = host(
            ("A", "B"), [a, b], [route("ab", {"A": 1}, {"B": 1}, rate=capacity)]
        )
        raw = spec.to_dict()
        raw["execution"].update(dt=2 * h, jit=True)
        raw["experiment"].update(end_time=2 * h, observation_times=[0.0, 2 * h])
        spec = parse_spec(raw)
        np.testing.assert_array_equal(timeline(spec), [0.0, 2 * h])
        k = Decimal.from_float(h) * Decimal.from_float(capacity)
        q = k * (1 - k + 2 * k**2 / 3)
        # One half-step transfers q times the concentration difference; the second
        # sees that difference multiplied by (1 − 2q).
        extent = float(2 * q * (1 - q) * (Decimal.from_float(a) - Decimal.from_float(b)))
        expected = {"accepted": admitted}
        if admitted:
            expected.update(extent=extent, delta_a=-extent, delta_b=extent)
        try:
            result = run(spec)
        except NumericalError as exc:
            if " domain failure on [" not in str(exc):
                raise
            outcome = {"accepted": False, "refusal": str(exc)}
        else:
            final = result.final.state
            np.testing.assert_array_equal(result.times, [0.0, 2 * h])
            outcome = dict(
                accepted=True,
                extent=float(final.reaction_extent_fmol[0]),
                delta_a=float(final.amount_increment[row(spec, "A"), 0]),
                delta_b=float(final.amount_increment[row(spec, "B"), 0]),
            )
        passed = outcome["accepted"] == admitted
        if passed and admitted:
            passed = all(
                math.isclose(outcome[key], expected[key], rel_tol=5e-12, abs_tol=0.0)
                for key in ("extent", "delta_a", "delta_b")
            )
        rows.append(
            dict(
                case=name,
                a=a,
                b=b,
                capacity=capacity,
                half_step_s=h,
                expected=expected,
                observed=outcome,
                passed=passed,
            )
        )
    return rows


def main(runner_only=False):
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    if runner_only:
        with localcontext() as ctx:
            ctx.prec = 90
            rows = runner_cases()
        passed = all(r["passed"] for r in rows)
        print(json.dumps(dict(passed=passed, composite=rows), indent=2, allow_nan=False))
        return 0 if passed else 1
    # All equal-stock cases have normal float64 reference values for both bounds.
    stocks = [(100.0, 1e306, dt, False) for dt in (1e-307, 6e-307, 3e-306)]
    stocks.extend(
        [
            (1e308, 4.0, 1e308, True),
            (1e308, 1.2, 1e308, True),
            (2.5e-308, 8e159, 1e-160, False),
            (1e308, 0.2, 1e308, True),
        ]
    )
    # Each extreme transfer has an ordinary-scale control with the same capacity × step.
    transfers = [
        (2.0, 1.0, 1.0, 1e-7),
        (2.0, 1.0, 1e300, 1e-307),
        (1.0, 0.5, 1.0, 1e-7),
        (1.0, 0.5, 1e300, 1e-307),
        (2.0, 1.0, 1.0, 5e-19),
        (2.0, 1.0, 1e289, 5e-308),
    ]
    with localcontext() as ctx, np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ctx.prec = 90
        fluxes = extreme(json.loads(DATA.read_text())["range_probe"])
        bounds = [
            dict(stock=stock, capacity=cap, h=h, saturated=sat, **admission(stock, cap, h, sat))
            for stock, cap, h, sat in stocks
        ]
        amounts = [
            dict(a=a, b=b, capacity=cap, h=h, **transfer(a, b, cap, h))
            for a, b, cap, h in transfers
        ]
    passed = all(r["net_class"] == ["finite", "finite"] for r in fluxes) and all(
        not r["failures"] for r in bounds + amounts
    )
    print(
        json.dumps(
            dict(passed=passed, fluxes=fluxes, admission=bounds, transfers=amounts),
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--composite", action="store_true", help="run the five complete one-tick worlds"
    )
    raise SystemExit(main(parser.parse_args().composite))
