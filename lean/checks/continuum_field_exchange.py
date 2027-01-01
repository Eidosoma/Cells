"""Replay one finite neutral port exchange against an independent ideal-energy difference."""

import argparse
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.numerics import continuum_grid as cg
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_raw

TEMPERATURE_K = 310.0
VOXEL_PL = 1.0
SHAPE = (4, 4, 4)
DX_M = 1e-5


@jax.jit
def exchange(grid, indices, weights, factor):
    start = cg.sample_ports(grid, indices, weights, xp=jnp)
    end = factor * start
    new, heat, stage_energy, _, ok = cg.unstage_ports(
        grid, indices, weights, start, end, VOXEL_PL, TEMPERATURE_K, xp=jnp
    )
    return new, start, end, heat, stage_energy, ok


def reference(grid, indices, weights, factor):
    # The indices and weights are measured inputs to this check of the unstaging step.
    initial = [Decimal.from_float(float(x)) for x in grid.flat]
    footprint = [
        (int(i), Decimal.from_float(float(w)))
        for i, w in zip(indices.flat, weights.flat, strict=True) if w > 0
    ]
    assert len({i for i, _ in footprint}) == len(footprint)
    start = sum(w * initial[i] for i, w in footprint)
    end = start * Decimal.from_float(factor)
    final = list(initial)
    for i, w in footprint:
        share = w * initial[i] / start if end < start else w
        final[i] += share * (end - start)

    rt = Decimal("0.001") * Decimal("8.31446261815324") * Decimal.from_float(TEMPERATURE_K)

    def energy(n):
        return rt * n * ((n / Decimal.from_float(VOXEL_PL)).ln() - 1)

    stage = energy(end) - energy(start)
    grid_change = sum(energy(final[i]) - energy(initial[i]) for i, _ in footprint)
    expected = np.asarray(final, dtype=float).reshape(grid.shape)
    return expected, float(start), float(stage), float(stage - grid_change)


def run_case(name, grid, kind, position, factor):
    kind_id = cg.FOOTPRINT_NAMES[kind]
    indices, weights = cg.compute_stencils(
        np.array([position]) * DX_M, np.zeros(3), np.full(3, DX_M), SHAPE,
        np.ones(3, dtype=bool), np.array([kind_id]), np.zeros(1),
        cg.FOOTPRINT_SIZES[kind_id], xp=np,
    )
    new, start, end, heat, stage, ok = map(np.asarray, exchange(grid, indices, weights, factor))
    assert ok.item() and np.all(new > 0)
    expected, ref_start, ref_stage, ref_heat = reference(grid, indices, weights, factor)
    np.testing.assert_allclose(new, expected, atol=1e-14, rtol=3e-14)
    np.testing.assert_allclose(start.item(), ref_start, atol=1e-14, rtol=3e-14)
    np.testing.assert_allclose(
        [stage.item(), heat.item()], [ref_stage, ref_heat], atol=2e-13, rtol=3e-14
    )
    mass_residual = float(np.sum(new - grid) - (end.item() - start.item()))
    assert abs(mass_residual) <= 1e-13
    if factor == 1:
        assert np.array_equal(new, grid) and stage.item() == 0.0
    if factor == 1 or kind == "nearest":
        assert heat.item() == 0.0
    else:
        assert heat.item() > 0 and ref_heat > 0
    return {
        "case": name,
        "active_voxels": int(np.count_nonzero(weights)),
        "stage_start_fmol": start.item(),
        "stage_end_fmol": end.item(),
        "heat_pJ": heat.item(),
        "reference_heat_pJ": ref_heat,
        "mass_residual_fmol": mass_residual,
        "max_voxel_error_fmol": float(np.max(np.abs(new - expected))),
    }


@jax.jit
def nearest_endpoint(start, target):
    stock = jnp.reshape(start, (1, 1))
    return cg.unstage_ports(
        stock.reshape(1, 1, 1, 1), jnp.array([[0]]), jnp.array([[1.0]]),
        stock, jnp.reshape(target, (1, 1)), VOXEL_PL, TEMPERATURE_K, xp=jnp,
    )


def nearest_depletion_boundary(start=1.0):
    # The 1 pL voxels make initial mM numerically equal to fmol. The smaller initial
    # port reference makes each prescribed end amount representable before unstaging.
    spacing = (1e-4, 1e-5, 1e-6)
    first = [d / 2 for d in spacing]
    second = [1.5 * spacing[0], *first[1:]]
    raw = _fr84_raw(
        grid_shape=SHAPE, spacing_m=spacing, footprint="nearest", k_exch=1,
        diffusivity=0.0, permeability=0.0, init_pos=first,
        waypoints=[{"time": 0.0, "position_m": first}, {"time": 0.01, "position_m": second}],
        c_grid_init={"form": "explicit_array", "concentration_mM":
                     [0.25] + [start] * (np.prod(SHAPE) - 1)},
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    op = model.operators[0]
    state, params = model.initial_values(spec)
    controls = control_values(spec, [0.0, 0.01])
    for step in range(2):
        ctrl = type(controls)(*(v[step] for v in controls))
        state, ok_event = op.event(state, ctrl, params, xp=np)
        state, ok_first = op.half_step(state, 0.005, ctrl, params, xp=np)
        assert ok_event and ok_first
        if step == 0:
            state, ok = op.half_step(state, 0.005, ctrl, params, xp=np)
            assert ok
    row = int(params.field_species_rows[0])
    slot = int(params.field_port_outside_slots[0])
    anchor = params.extracellular_amount_reference[row, slot]
    voxel = state.field_anchored_voxels.item()
    assert anchor == 0.25 and state.field_stage_in_amount_fmol.item() == start

    results = []
    gap = start - math.nextafter(start, 0.0)
    for label, target in (("full_spacing", gap), ("midpoint", gap / 2), ("below", gap / 4)):
        increment = state.extracellular_amount_increment.copy()
        increment[row, slot] = target - anchor
        assert anchor + increment[row, slot] == target
        boundary = state._replace(extracellular_amount_increment=increment)
        with np.errstate(invalid="ignore", divide="ignore"):
            after, admitted = op.half_step(boundary, 0.005, ctrl, params, xp=np)
        # Separate unit-volume kernel control shows the candidate before operator rollback.
        grid, heat, stage, _, ok = map(np.asarray, nearest_endpoint(start, target))
        # The previous implementation subtracted a single rounded debit.
        # Keep this diagnostic separate from recovery of the supplied endpoint.
        exact_start = Fraction.from_float(start)
        debit = float(exact_start - Fraction.from_float(target))
        remainder = float(exact_start - Fraction.from_float(debit))
        expected_admission = remainder > 0
        expected_voxel = remainder if expected_admission else start
        recorded = float(after.field_amount_fmol.flat[voxel])
        rollback = None if admitted else all(
            np.asarray(a).tobytes() == np.asarray(b).tobytes()
            for a, b in zip(jax.tree.leaves(boundary), jax.tree.leaves(after), strict=True)
        )
        # F(n) = RT n (ln(n/V) - 1), V = 1 pL. Score the finite endpoint energy on both paths.
        d0, d1 = Decimal.from_float(start), Decimal.from_float(target)
        rt = Decimal("0.001") * Decimal("8.31446261815324") * Decimal.from_float(TEMPERATURE_K)
        ref_stage = float(rt * (d1 * (d1.ln() - 1) - d0 * (d0.ln() - 1)))
        energy_agrees = math.isclose(stage.item(), ref_stage, rel_tol=3e-14, abs_tol=2e-13)
        results.append({
            "start_fmol": start, "case": label, "rounded_remainder_fmol": remainder,
            "target_fmol": target, "expected_heat_pJ": 0.0,
            "kernel_voxel_fmol": grid.item(), "kernel_valid": ok.item(),
            "kernel_heat_pJ": heat.item(),
            "kernel_stage_energy_finite": bool(np.isfinite(stage.item())),
            "operator_admitted": bool(admitted), "operator_voxel_fmol": recorded,
            "refused_state_preserved": rollback, "endpoint_energy_agrees": energy_agrees,
            "fp64_agrees": bool(ok.item() == expected_admission and admitted == expected_admission
                                and grid.item() == expected_voxel and recorded == expected_voxel
                                and rollback is not False and energy_agrees),
            "agrees": bool(ok and admitted and grid.item() == target and recorded == target
                           and heat.item() == 0.0 and energy_agrees),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp64-boundary", action="store_true",
                        help="Check historical one-word admission, rollback and energy.")
    args = parser.parse_args()
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    uniform = np.ones((1, *SHAPE))
    gradient = np.exp2((np.indices(SHAPE).sum(axis=0) % 7) - 3)[None, ...]
    split = (1.0, 0.5, 0.5)
    interior = (1.75, 2.25, 1.25)
    cases = [
        ("uniform_half_uptake", uniform, "trilinear", split, 0.5),
        ("uniform_half_secretion", uniform, "trilinear", split, 1.5),
        ("zero_transfer", gradient, "trilinear", interior, 1.0),
        ("single_voxel_uptake", uniform, "nearest", split, 0.5),
        ("single_voxel_secretion", uniform, "nearest", split, 1.5),
        ("gradient_deep_uptake", gradient, "trilinear", interior, 0.0001),
        ("gradient_secretion", gradient, "trilinear", interior, 6.0),
    ]
    with localcontext() as ctx:
        ctx.prec = 70
        finite = [run_case(*case) for case in cases]
        starts = (1.0, math.nextafter(1.0, math.inf), 1.0 + 2**-51)
        boundary = [row for start in starts for row in nearest_depletion_boundary(start)]
    exact = all(case["agrees"] for case in boundary)
    rounded = all(case["fp64_agrees"] for case in boundary)
    passed = rounded if args.fp64_boundary else exact
    print(json.dumps({"passed": passed, "all_exact_endpoints_match": exact,
                      "fp64_boundary_passed": rounded, "finite_exchange": finite,
                      "nearest_depletion_boundary": boundary}, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
