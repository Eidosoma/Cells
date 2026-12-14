"""Growth geometry, capacitor energy and repeated-volume bookkeeping on CPU."""

import argparse
import json
import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.laws.electrochemistry import R
from cells.numerics import buffered_volume_gauge as gauge
from cells.operators import cell_growth as growth
from cells.registry.models import get_model
from tests.unit.test_pump_composite_writers import _cg_grounded_phase2b_world, _cg_host_rollout


def bind_growth(raw, xp):
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, params = model.initial_values(spec)
    op = next(o for o in model.splits if o.LAW_ID == growth.LAW_ID)
    batch = cs.control_values(spec, np.array([0.0]))
    control = type(batch)(*(np.asarray(v)[0] for v in batch))

    def step(st, p, u, h):
        return model._half_step(op, st, h, u, p, xp=xp)

    if xp is jnp:
        state, params, control = jax.tree.map(jnp.asarray, (state, params, control))
    return spec, model, state, params, control, step


def bind_probe(fn, p, xp, binding):
    """Keep each measurement in its own compilation. Fusing it with the step
    can change how the compiler evaluates the very division under test.
    """
    if xp is np:
        return lambda state, *args: fn(state, p, *args)
    if binding == "runtime":
        run = jax.jit(fn)
        return lambda state, *args: run(state, p, *args)
    if binding == "fixed_p":
        return jax.jit(lambda state, *args: fn(state, p, *args))
    if binding == "state_only":
        return lambda state, *args: jax.jit(lambda st: fn(st, p, *args))(state)
    if binding == "fixed_all":
        return lambda state, *args: jax.jit(lambda: fn(state, p, *args))()
    raise ValueError(binding)


def plain_division(voxel, xp, binding):
    """A constant denominator can turn even a scalar division into multiplication."""

    def peak(assigned, denom):
        return xp.max(assigned) / denom

    if xp is np:
        return lambda x: peak(x, voxel)
    if binding == "runtime":
        dynamic = jax.jit(peak)
        return lambda x: dynamic(x, voxel)
    if binding == "fixed_all":
        return lambda x: jax.jit(lambda: peak(x, voxel))()
    return jax.jit(lambda x: peak(x, voxel))


def voxel_limit(mode, spacing, target, cap, xp, binding):
    """Admit equality and refuse above the dilute limit in a real one-port grid."""
    h = 2.0**-11
    dv = 2.0**-21
    v0 = target - dv
    raw = _cg_grounded_phase2b_world(
        spacing_m=spacing,
        v_cell=v0,
        v_m0=0.0,
        volume_rate=dv / h,
        dt=2 * h,
        end_time=8 * h,
        max_dilute=cap,
    )
    grid = next(o["grid"] for o in raw["model"]["operators"] if "grid" in o)
    grid["storage_mode"] = mode
    _, _, state, p, u, step = bind_growth(raw, xp)
    assert hasattr(state, "field_amount_fmol") == (mode == "total")
    assert hasattr(state, "field_amount_increment_fmol") == (mode == "increment")
    assert float(p.growth_max_dilute_volume_fraction) == cap
    voxel = float(p.field_voxel_volume_pL)
    assert voxel == 1e15 * spacing * spacing * spacing
    assert v0 + dv == target
    # A single active cell maps with unit weight to the nearest voxel.
    np.testing.assert_array_equal(p.growth_port_cell_weights, [[1.0]])
    np.testing.assert_array_equal(state.field_anchored_weights, [[1.0]])

    def fraction(st, par, volumes):
        return growth.max_voxel_volume_fraction(st, volumes, par.active, par, xp=xp)

    def valid(st, par):
        return growth.own_valid(st, par, xp=xp)

    advance = bind_probe(step, p, xp, binding)
    measure = bind_probe(fraction, p, xp, binding)
    recheck = bind_probe(valid, p, xp, binding)
    control = plain_division(p.field_voxel_volume_pL, xp, binding)
    host_params = jax.tree.map(np.asarray, p)
    rows = []
    for scale in (0.5, 1.0, 1.5):
        proposed = v0 + scale * dv
        # Score the actual binary64 inputs. In these cases rounding the direct
        # quotient once preserves the exact side of the declared limit.
        exact = Fraction(proposed) / Fraction(voxel)
        expected = exact <= Fraction(cap)
        assert (float(exact) <= cap) == expected
        measured = float(measure(state, xp.asarray([proposed])))
        result, ok = advance(state, u, xp.asarray(scale * h))
        # The 2 × 2 × 2 grid has one occupied voxel and seven empty ones.
        assigned = xp.asarray([proposed] + [0.0] * 7)
        scalar = float(control(assigned))
        accepted = bool(ok)
        if accepted:
            assert float(result.growth_volume_increment_pL[0]) == scale * dv
        else:
            for name, old, new in zip(state._fields, state, result, strict=True):
                assert np.asarray(old).tobytes() == np.asarray(new).tobytes(), name
        native_valid = bool(recheck(result))
        host_valid = bool(growth.own_valid(jax.tree.map(np.asarray, result), host_params, xp=np))
        rows.append(
            dict(
                half_step_s=scale * h,
                proposed_pL=proposed,
                direct_fraction=float(exact),
                reciprocal_fraction=proposed * (1.0 / voxel),
                measured_fraction=measured,
                maximum_then_divide=scalar,
                fraction_matches=measured == float(exact),
                expected=expected,
                accepted=accepted,
                native_valid_after_step=native_valid,
                host_valid_after_step=host_valid,
                agrees=accepted == expected and native_valid and host_valid,
            )
        )
    assert rows[0]["expected"] and not rows[-1]["expected"]
    return dict(storage=mode, spacing_m=spacing, voxel_pL=voxel, initial_pL=v0, cap=cap, rows=rows)


def trial(geometry, work, rate, steps, xp):
    r = 0.5e-6
    length = 2.0e-6
    volume, area, extra = 1.0, 1e-11, {}
    if geometry == "rod_constant_radius":
        volume = math.pi * r**2 * (length - 2 * r / 3) * 1e15
        area = 2 * math.pi * r * length
        extra.update(radius_m=r, initial_length_m=length)
    elif geometry == "isotropic_sphere":
        area = 4 * math.pi * (3e-15 * volume / (4 * math.pi)) ** (2 / 3)
    cap = 0.01 * area
    voltage = 0.0 if geometry == "explicit" else -0.060
    # Hold the positive volume rate and the 32-second interval fixed across grids.
    h = 32 / steps if geometry == "explicit" else 1.0
    raw = _cg_grounded_phase2b_world(
        v_cell=volume,
        area_m2=area,
        cap_F=cap,
        v_m0=voltage,
        area_coupling=geometry,
        volume_rate=rate * volume,
        area_rate=0.0,
        with_continuum=False,
        capacitance_accounting="electromechanical_work" if work else "dissipated_heat",
        dt=2 * h,
        end_time=steps * h,
        **extra,
    )
    spec, model, state, params, control, step = bind_growth(raw, xp)
    if xp is jnp:
        step = jax.jit(step)
    for _ in range(steps):
        state, ok = step(state, params, control, xp.asarray(h))
        assert bool(ok)
    expected_v = rate * h * steps * volume
    expected_area = 0.0
    if geometry == "rod_constant_radius":
        expected_area = 2 * math.pi * r * (expected_v * 1e-15 / (math.pi * r**2))
    elif geometry == "isotropic_sphere":
        expected_area = area * ((1 + steps * rate * h) ** (2 / 3) - 1)
    expected_cap = 0.01 * expected_area
    # Constant charge, single patch. Compare against the two endpoint field energies.
    released = 0.5e12 * (cap * voltage) ** 2 * (1 / cap - 1 / (cap + expected_cap))
    assert np.all(np.asarray(state.amount_increment) == 0)
    expected = [
        expected_v,
        expected_area,
        expected_cap,
        0.0 if work else released,
        -released if work else 0.0,
    ]
    actual = [
        float(x[0])
        for x in (
            state.growth_volume_increment_pL,
            state.growth_inserted_area_m2,
            state.growth_inserted_capacitance_F,
            state.growth_cap_dissipated_energy_pJ,
            state.growth_cap_work_pJ,
        )
    ]
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=0.0)
    osmoles = sum(raw["model"]["cells"][0]["initial_amount_fmol"].values())
    reference = -1e-3 * R * raw["model"]["temperature_K"] * osmoles * math.log1p(steps * rate * h)
    booked = float(state.growth_volume_work_pJ[0])
    # Keep the energy law, changing only how the two endpoint volumes are supplied.
    # Dyadic increments in the matched grids below are exactly representable.
    endpoints = volume + np.arange(steps + 1) * (volume * rate * h)
    bp = gauge.unbuffered_params(1)

    def from_endpoints(x):
        return gauge.buffered_volume_change_pJ(
            xp.full((1, steps), osmoles), x[:-1], x[1:], raw["model"]["temperature_K"], bp, xp=xp
        )

    f = from_endpoints if xp is np else jax.jit(from_endpoints)
    terms, _, valid = f(xp.asarray(endpoints))
    assert np.all(np.asarray(valid))
    shadow = math.fsum(np.asarray(terms))
    assert math.isclose(shadow, reference, rel_tol=2e-12)
    result = dict(
        geometry=geometry,
        work_mode=work,
        half_steps=steps,
        half_step_s=h,
        relative_step=rate * h,
        volume_gain_pL=actual[0],
        area_gain_m2=actual[1],
        heat_pJ=actual[3],
        cap_work_pJ=actual[4],
        reference_pJ=reference,
        volume_work_pJ=booked,
        endpoint_control_pJ=shadow,
        agrees=math.isclose(booked, reference, rel_tol=2e-12, abs_tol=0.0),
    )
    if xp is np:
        final, p, _ = _cg_host_rollout(spec, observe=False)
        result["composite_energy_residual_pJ"] = float(model.balances(final, p)["energy"])
        np.testing.assert_allclose(final.growth_volume_work_pJ[0], booked, rtol=2e-12, atol=0.0)
    return result


if __name__ == "__main__":
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--voxel-cap", action="store_true", help="Check both grids with runtime and fixed inputs."
    )
    if parser.parse_args().voxel_cap:
        # Exact equality at 3/32 and one direct quotient ULP above 0.10.
        cases = [
            (2.0**-18, 3e15 * 2.0**-59, 3 / 32),
            (3.2e-6, math.nextafter(0.0032768, math.inf), 0.1),
        ]
        report = {}
        for key, xp, binding in (
            ("numpy", np, "runtime"),
            ("jax_cpu", jnp, "runtime"),
            ("jax_fixed_p", jnp, "fixed_p"),
            ("jax_state_only", jnp, "state_only"),
            ("jax_fixed_all", jnp, "fixed_all"),
        ):
            report[key] = [
                voxel_limit(mode, *c, xp, binding) for mode in ("total", "increment") for c in cases
            ]
        print(json.dumps(report, indent=2, allow_nan=False))
        agrees = all(
            row["agrees"] and row["fraction_matches"]
            for runs in report.values()
            for run in runs
            for row in run["rows"]
        )
        raise SystemExit(int(not agrees))
    cases = [
        ("explicit", False, 2**-54, 32),
        ("explicit", False, 2**-54, 2),
        ("rod_constant_radius", False, 0.125, 2),
        ("isotropic_sphere", True, 0.125, 2),
    ]
    rows = {
        key: [trial(*case, xp) for case in cases] for key, xp in (("numpy", np), ("jax_cpu", jnp))
    }
    print(json.dumps(rows, indent=2, allow_nan=False))
    raise SystemExit(int(not all(row["agrees"] for series in rows.values() for row in series)))
