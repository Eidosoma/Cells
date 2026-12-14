"""D502. Compare refreshed grounded fields with direct SI-unit charge equations."""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cells.models import pump_composite_adapter as adapter
from cells.models import surface_tissue
from cells.numerics import surface_field
from tests.unit.test_pump_composite_adapter import _grounded_world_raw, layout

EPS = np.finfo(np.float64).eps


def fixture(cells, *, shared=1, extra=0, parallel=False):
    raw = _grounded_world_raw(cells, cells_per_gauge=shared, extra_free_outside_per_cell=extra)
    if parallel:
        patches = raw["model"]["membranes"]
        patches.append(dict(patches[0], id="parallel"))
        controls = raw["experiment"]["membrane_controls"]
        controls.append(dict(controls[0], membrane_id="parallel"))
        raw["execution"]["membrane_capacity"] += 1
    bound = layout(raw)
    adapter.check_field_inputs(bound, cells + bound.outside_active.size)
    return bound


def changed(bound, dormant=0):
    # Exactly representable F. Vary each active patch independently of its binding.
    n = bound.active.size
    m = bound.membrane_active.size
    caps = (2 + np.arange(m) % 7) * 2.0**-38
    if not dormant:
        return bound._replace(membrane_capacitance=caps)
    active = np.arange(n) < n - dormant
    return bound._replace(
        active=active,
        outside_active=active,
        membrane_active=active[bound.membrane_cell],
        membrane_capacitance=caps,
    )


def reference(q):
    """Form the incidence product and solve only for unknown voltages, without scaling."""
    n = q.active.size
    eye = np.eye(n + q.outside_active.size)
    edges = eye[q.membrane_cell] - eye[n + q.membrane_outside]
    c = np.where(q.membrane_active, q.membrane_capacitance, 0.0)
    matrix = edges.T @ (c[:, None] * edges)
    free = np.r_[q.active, q.outside_active & ~q.field_gauge_mask & ~q.reservoir]
    # Equal and opposite patch charges keep each connected component neutral.
    charge = edges.T @ np.where(q.membrane_active, (np.arange(len(c)) % 5 - 2) * 2.0**-43, 0)
    principal = matrix[np.ix_(free, free)]
    voltage = np.zeros_like(charge)
    voltage[free] = np.linalg.solve(principal, charge[free])
    scale = np.max(np.abs(matrix))
    reduced = eye.copy()
    reduced[np.ix_(free, free)] = principal / scale
    return free, matrix, scale, reduced, charge, voltage


def solve(q, bound, charge, boundary, *, xp):
    new = adapter.refresh_field(q, bound, xp=xp)
    p = surface_tissue.field_layout(new)
    v = surface_field._capacitor_solve(charge, boundary, p, xp=xp)
    # Independently force the diagonal routine to check its eligibility flag.
    *_, allowed = adapter._diagonal_solve_factor(
        p.capacitor_matrix, p.fixed, q.membrane_capacitance, q.active.size, xp=xp
    )
    return (
        p.fixed,
        p.capacitor_matrix,
        p.capacitor_scale,
        p.capacitor_solve_matrix,
        p.capacitor_factor,
        v,
        allowed,
    )


def verify(name, bound, q, run):
    free, matrix, scale, expected, charge, v = reference(q)
    fixed, k, s, reduced, factor, voltage, allowed = map(
        np.asarray, run(q, bound, charge, np.zeros_like(charge))
    )
    np.testing.assert_array_equal(fixed, ~free)
    np.testing.assert_array_equal(k, matrix)
    assert s == scale
    np.testing.assert_allclose(reduced, expected, rtol=8 * EPS, atol=0)
    np.testing.assert_allclose(factor, np.linalg.cholesky(expected), rtol=32 * EPS, atol=0)
    np.testing.assert_allclose(factor @ factor.T, expected, atol=32 * EPS, rtol=0)
    assert np.all(voltage[fixed] == 0)
    dv = float(np.max(np.abs(voltage - v)))
    dq = float(np.max(np.abs(matrix @ voltage - charge)))
    assert dv <= 128 * EPS * np.max(np.abs(v))
    assert dq <= 128 * EPS * np.max(np.abs(charge))
    # Shift the voltage origin of every live component at the linear-solver
    # interface. The parsed worlds themselves all use zero gauge references.
    live = np.r_[q.active, q.outside_active]
    offset = 0.0625 * live
    shifted = np.asarray(run(q, bound, charge, fixed * offset)[-2])
    np.testing.assert_array_equal(shifted[fixed], offset[fixed])
    shift_error = float(np.max(np.abs(shifted - (v + offset))))
    assert shift_error <= 128 * EPS * np.max(np.abs(v + offset))
    diagonal = np.diag(expected)
    gap = float(np.max(np.abs(np.where(free, charge / scale / diagonal, 0) - v)))
    if name == "free_outside":
        # Dropping the free cell-to-outside coupling must give the wrong voltage.
        assert gap > 1e-3 and not allowed
    else:
        assert allowed and gap <= 128 * EPS * np.max(np.abs(v))
        if name == "shared_parallel":
            assert np.max(np.diag(matrix)[free]) < scale
    return dict(
        case=name,
        nodes=len(v),
        free=int(free.sum()),
        scale_F=float(s),
        max_voltage_error_V=dv,
        shifted_voltage_error_V=shift_error,
        max_charge_residual_C=dq,
        diagonal_only_error_V=gap,
    )


def invalid(q, bound, *, xp):
    _, finite = adapter.field_arrays(q, xp=xp)
    refreshed = adapter.refresh_field(q, bound, xp=xp)
    return finite, xp.all(xp.isnan(refreshed.field_capacitor_factor))


def bind(fn, xp):
    call = partial(fn, xp=xp)
    return call if xp is np else jax.jit(call)


def main():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    shared = fixture(4, shared=2, parallel=True)
    many = fixture(33)
    coupled = fixture(1, extra=1)
    assert many.active.size + many.outside_active.size > adapter.FIELD_INPUT_NODE_CAP
    cases = [
        ("shared_parallel", shared, changed(shared)),
        ("above_cap", many, changed(many)),
        ("dormant_subset", many, changed(many, dormant=5)),
        ("free_outside", coupled, changed(coupled)),
    ]
    result = {}
    for backend, xp in (("numpy", np), ("jax_cpu", jnp)):
        run = bind(solve, xp)
        trials = [verify(label, b, q, run) for label, b, q in cases]
        check = bind(invalid, xp)
        refused = []
        for label, bound, cap in (
            ("uncovered", many, 0.0),
            ("negative_parallel", shared, -(2.0**-38)),
        ):
            q = changed(bound)
            caps = q.membrane_capacitance.copy()
            caps[0] = cap
            if label == "negative_parallel":
                # Positive summed capacitance alone would accept the bad patch.
                assert np.sum(caps[q.membrane_cell == q.membrane_cell[0]]) > 0
            finite, poisoned = check(q._replace(membrane_capacitance=caps), bound)
            assert not finite and poisoned
            refused.append(label)
        result[backend] = dict(solves=trials, invalid_refresh=refused)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
