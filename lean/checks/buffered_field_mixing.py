"""Replay fractional-volume returns using an independent microscopic free-energy balance."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.numerics import continuum_grid as cg
from cells.operators import continuum_field_exchange as field
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_phase2b_raw

MANIFEST = Path(__file__).parent / "data/buffered_field_mixing.json"
R = Decimal("8.31446261815324")  # J/(mol K)


def forms(totals, k):
    """Analytical positive quadratic root for H + B ⇌ HB, in mM."""
    ligand, binder = totals
    a = k + binder - ligand
    disc = (a * a + 4 * k * ligand).sqrt()
    h = 2 * k * ligand / (disc + a) if a >= 0 else (disc - a) / 2
    return h, binder * k / (k + h), binder * h / (k + h)


def energy(totals, k):
    h, b, hb = forms(totals, k)
    return sum(c * (c.ln() - 1) for c in (h, b, hb)) + hb * k.ln()


def relative(src, dst, k):
    pairs = zip(forms(src, k), forms(dst, k), strict=True)
    return sum(x * (x.ln() - y.ln()) - x + y for x, y in pairs)


def reference(case, k, rt):
    # The inputs are binary fractions and each voxel in the test has volume one pL.
    w = np.asarray(case["weights"], dtype=float).astype(object)
    x = np.asarray(case["voxels"], dtype=float).astype(object)
    w = np.vectorize(Decimal.from_float, otypes=[object])(w)
    x = np.vectorize(Decimal.from_float, otypes=[object])(x)
    ports, voxels = w.shape
    loads = w.sum(axis=0)
    scale = np.array([Decimal(1) / max(1, max(loads[row > 0])) for row in w])
    share = w * scale[:, None]
    stage_in = share @ x
    stage_out = stage_in.copy()
    for p, end in enumerate(case["returns"]):
        if end is not None:
            stage_out[p] = [Decimal.from_float(float(v)) for v in end]
    active = np.any(stage_in != stage_out, axis=1)
    used = share * active[:, None]
    remainder = 1 - used.sum(axis=0)
    source = stage_in / scale[:, None]
    returned = stage_out / scale[:, None]
    final = remainder[:, None] * x + used.T @ returned
    debit = used[:, :, None] * (x[None, :, :] - returned[:, None, :])
    stage_energy = [
        rt * s * (energy(y, k) - energy(a, k))
        for s, a, y in zip(scale, source, returned, strict=True)
    ]
    grid_energy = rt * sum(energy(z, k) - energy(a, k) for a, z in zip(x, final, strict=True))
    heat = [Decimal(0)] * ports
    for p in range(ports):
        for v in range(voxels):
            u = used[p, v]
            if u:
                share_untouched = u * remainder[v] / (1 - remainder[v])
                heat[p] += rt * (
                    u * relative(x[v], source[p], k)
                    + u * relative(returned[p], final[v], k)
                    + share_untouched * relative(x[v], final[v], k)
                )
    assert all(q >= 0 for q in heat)
    assert abs(sum(stage_energy) - grid_energy - sum(heat)) < Decimal("1e-70")
    assert np.all(debit.sum(axis=1) == stage_in - stage_out)

    def numeric(values):
        return np.asarray(values, dtype=float)

    return dict(
        starts=numeric(stage_in),
        ends=numeric(stage_out),
        final=numeric(final),
        heat=numeric(heat),
        stage=numeric(stage_energy),
        grid_change=float(grid_energy),
        debit=numeric(debit),
    )


def buffered_host():
    raw = _fr84_phase2b_raw(grid_shape=(2, 1, 1), k_exch=1, leak_perm=0.0)
    spec = parse_spec(raw)
    host = get_model(spec.model)
    op = host.operators[0]
    assert isinstance(op, field.BufferedContinuumFieldExchange)
    state, p = host.initial_values(spec)
    controls = control_values(spec, [0.0])
    control = type(controls)(*(c[0] for c in controls))
    state, ok = op.event(state, control, p, xp=np)
    assert ok
    for _ in range(2):
        state, ok = op.half_step(state, spec.execution.dt / 2, control, p, xp=np)
        assert ok
    assert op.domain_valid(state, p, True, xp=np)
    return field._closure_params_from_layout(p)


def native(grid, weights, ends, temp, vol, bp, xp):
    ports, voxels = weights.shape
    indices = xp.broadcast_to(xp.arange(voxels), (ports, voxels))
    stocks = grid.T.reshape((2, 1, 1, voxels))
    scale, _ = cg.compute_overlap_partitions(indices, weights, voxels, xp=xp)
    starts = cg.sample_ports_partitioned(stocks, indices, weights, scale, xp=xp)
    final, heat, stage, _, debit, ok = cg.unstage_ports_buffered(
        stocks, indices, weights, scale, starts, ends.T, vol, temp, bp, xp=xp
    )
    return starts.T, final.reshape(2, voxels).T, heat, stage, debit.transpose(1, 2, 0), ok


def depletion_controls(specs, evaluate):
    """Compare the kernel verdict and returned material with an exactly representable endpoint."""
    grid = np.array([[1.0, 1.0]])
    weights = np.ones((2, 1))
    results = []
    for spec in specs:
        h = [2.0**a for a in spec["return_H_binary_exponents"]]
        total = sum(map(Fraction.from_float, h))
        exact = float(total)
        assert exact > 0 and Fraction.from_float(exact) == total
        ends = np.column_stack((h, [0.5, 0.5]))
        for order in ([0, 1], [1, 0]):
            _, final, _, _, debit, ok = map(np.asarray, evaluate(grid, weights, ends[order]))
            if not ok:
                assert np.array_equal(final, grid) and np.all(debit == 0.0)
            assert ok and final[0, 0] == exact and final[0, 1] == 1.0
            results.append(
                {
                    "order": order,
                    "exact_H_fmol": exact,
                    "accepted": bool(ok),
                    "returned_H_fmol": float(final[0, 0]),
                    "delivered_endpoint": bool(ok and final[0, 0] == exact),
                }
            )
    return results


def run(data):
    bp = buffered_host()
    temp, volume = data["temperature_K"], data["voxel_pL"]
    assert volume == 1 and np.array_equal(bp.lig_idx, [0]) and np.array_equal(bp.bind_idx, [1])
    # The host converts its pK and concentration standard to mM via logarithms.
    np.testing.assert_allclose(bp.k_mM[0], data["dissociation_mM"], rtol=8e-15, atol=0)
    k, rt = Decimal(str(data["dissociation_mM"])), R * temp / 1000
    jbp = bp._replace(
        **{field: jnp.asarray(getattr(bp, field)) for field in bp._fields if field != "is_general"}
    )
    compiled = jax.jit(lambda g, w, e: native(g, w, e, temp, volume, jbp, jnp))

    def numpy_return(grid, weights, ends):
        return native(grid, weights, ends, temp, volume, bp, np)

    backends = {"numpy": numpy_return, "jax_cpu": compiled}
    results = []
    for case in data["cases"]:
        expected = reference(case, k, rt)
        x = np.array(case["voxels"], dtype=float)
        weights = np.array(case["weights"], dtype=float)
        obs = []
        for backend, evaluate in backends.items():
            baseline = None
            for perm in permutations(range(len(weights))):
                order = list(perm)
                output = evaluate(x, weights[order], expected["ends"][order])
                starts, final, heat, stage, debit, ok = map(np.asarray, output)
                assert ok and np.all(heat >= 0), (case["name"], backend, order)
                for actual, want in (
                    (starts, expected["starts"][order]),
                    (final, expected["final"]),
                    (debit, expected["debit"][order]),
                ):
                    np.testing.assert_allclose(actual, want, rtol=0, atol=2e-15)
                np.testing.assert_allclose(stage, expected["stage"][order], rtol=2e-12, atol=2e-13)
                np.testing.assert_allclose(heat, expected["heat"][order], rtol=2e-12, atol=2e-13)
                for p, q in enumerate(expected["heat"][order]):
                    if q == 0:
                        assert heat[p] == 0
                residual = float(sum(stage) - sum(heat) - expected["grid_change"])
                assert abs(residual) < 2e-12
                named = (final, heat[np.argsort(order)], debit[np.argsort(order)])
                if baseline is None:
                    baseline = named
                assert all(a.tobytes() == b.tobytes() for a, b in zip(named, baseline, strict=True))
                obs.append(
                    {
                        "backend": backend,
                        "order": order,
                        "named_heat_pJ": named[1].tolist(),
                        "residual_pJ": residual,
                        "max_port_error_pJ": float(np.max(np.abs(heat - expected["heat"][order]))),
                    }
                )
        row = {
            "case": case["name"],
            "reference_heat_pJ": expected["heat"].tolist(),
            "observations": obs,
        }
        if case["name"] == "proportional_uptake_control":
            # Compare the same staged endpoints with the alternative ligand-proportional debit.
            grid = np.array([[Decimal(float(v)) for v in voxel] for voxel in x])
            w = [Decimal(float(value)) for value in weights[0]]
            start = Decimal(float(expected["starts"][0, 0]))
            end = Decimal(float(expected["ends"][0, 0]))
            bad = grid.copy()
            for v, weight in enumerate(w):
                bad[v, 0] -= weight * grid[v, 0] * (start - end) / start
            change = rt * sum(energy(y, k) - energy(z, k) for z, y in zip(grid, bad, strict=True))
            stage_change = rt * (energy((end, grid[0, 1]), k) - energy((start, grid[0, 1]), k))
            row["proportional_debit_heat_pJ"] = float(stage_change - change)
            assert row["proportional_debit_heat_pJ"] < 0 < expected["heat"][0]
        results.append(row)
    return {
        "model": "cells.model.resolved_pump_composite@1",
        "operator": "cells.operator.continuum_field_exchange@1",
        "cases": results,
        "endpoint_controls": {
            backend: depletion_controls(data["depletion_controls"], evaluate)
            for backend, evaluate in backends.items()
        },
    }


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    with localcontext() as ctx:
        ctx.prec = 90
        print(json.dumps(run(json.loads(MANIFEST.read_text())), indent=2, allow_nan=False))
