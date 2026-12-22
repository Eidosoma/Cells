"""Compare D540 neutral box contact with exact physical intersections.

Default: check the NumPy geometry and feed it to both partition/return kernels.
--events: also construct the geometry inside each backend's field event at t=0.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from cells.numerics import continuum_grid as cg
from cells.operators.continuum_field_exchange import BoundarySpec, FootprintSpec, GridSpec

# Centre and full side lengths in µm. The 4 µm domain is periodic along x.
CUBE = ((1, 1, 1), (2, 2, 2))
CASES = {
    "adjacent": (CUBE, ((3, 1, 1), (2, 2, 2))),
    "coincident": (CUBE, CUBE),
    "shared_voxel": (((0.5, 1, 1), (1, 2, 2)), ((1.5, 1, 1), (1, 2, 2))),
    "unequal": (((1.5, 1.5, 1.5), (2, 2, 2)), ((2, 1.5, 1.5), (1, 2, 1))),
    "wrapped": (((0.5, 1, 1), (4, 2, 2)), ((3.5, 1, 1), (1.5, 1.5, 1.5))),
}
RTOL = 64 * np.finfo(np.float64).eps


def intersection(box, xyz, step):
    """Enumerate periodic images against one voxel. Return exact pL."""
    centre, sides = box
    volume = Q(1, 1000)
    for axis, i in enumerate(xyz):
        lo, hi = i * step, (i + 1) * step
        a, r = Q(centre[axis]), Q(sides[axis]) / 2
        volume *= sum(
            max(0, min(hi, a + shift + r) - max(lo, a + shift - r))
            for shift in ((-4, 0, 4) if axis == 0 else (0,))
        )
    return volume


def reference(boxes, step):
    """Integrate concentration over the physical portions allocated to each port."""
    xyz = [p[::-1] for p in product(range(4 // step), repeat=3)]
    voxel = Q(step**3, 1000)
    portions = np.array([[intersection(b, v, step) for v in xyz] for b in boxes], dtype=object)
    contact = np.array([math.prod(map(Q, sides)) / 1000 for _, sides in boxes])
    assert np.array_equal(portions.sum(axis=1), contact)
    load = portions.sum(axis=0) / voxel
    scale = np.array([1 / max(Q(1), max(load[row > 0])) for row in portions])
    allocated = scale[:, None] * portions
    assert max(allocated.sum(axis=0)) <= voxel

    # A uniform field and a nonuniform field. Each contains both signs of transfer.
    c = np.array([[Q(2)] * len(xyz), [Q(4 + x + 2 * y + 3 * z, 4) for x, y, z in xyz]])
    stock = c * voxel
    drawn = c[:, None, :] * allocated
    stage = drawn.sum(axis=2)
    weights = portions / contact[:, None]
    debit = np.array(
        [
            [drawn[0, 0] / 4, -stage[0, 1] * weights[1] / 2],
            [-stage[1, 0] * weights[0] / 2, drawn[1, 1] / 4],
        ]
    )
    final = stock - debit.sum(axis=1)
    assert final.min() > 0
    assert np.all((final - stock).sum(axis=1) + debit.sum(axis=(1, 2)) == 0)
    return {
        k: np.asarray(v, dtype=float)
        for k, v in dict(
            stock=stock,
            weights=weights,
            load=load,
            sigma=scale,
            volume=scale * contact,
            stage=stage,
            concentration=c @ weights.T,
            debit=debit,
            final=final,
        ).items()
    }


def evaluate(stock, base, idx, w, volumes, ds, *, xp):
    """Isolate the partition and return from the compiled box construction."""
    shape = stock.shape[1:][::-1]
    voxel, contact = volumes[0], volumes[1:]
    args = dict(volume_ratios=contact / voxel, xp=xp)
    sigma, load = cg.compute_overlap_partitions(idx, w, math.prod(shape), **args)
    stage = cg.sample_ports_partitioned(stock, idx, w, sigma, **args)
    total = cg.unstage_ports_overlapping(
        stock, idx, w, sigma, stage, stage - ds, voxel, 310.0, **args
    )
    delta = stock - base[:, None, None, None]
    inc_stage, _ = cg.sample_ports_partitioned_increment(delta, base, idx, w, sigma, **args)
    inc = cg.unstage_ports_overlapping_increment(
        delta, base, idx, w, sigma, inc_stage, ds, voxel, 310.0, **args
    )
    return sigma, load, (stage, total), (inc_stage, inc)


def dense(idx, values, count):
    """Sum by physical index, including zero-weight padding."""
    out = np.zeros((*values.shape[:-1], count))
    np.add.at(out, (..., np.arange(len(idx))[:, None], idx), values)
    return out


def score(ref, order, volumes, base, idx, w, raw):
    sigma, load, *modes = jax.tree.map(np.asarray, raw)
    for ids, row in zip(idx, w, strict=True):
        assert np.all(row >= 0) and len(np.unique(ids[row > 0])) == np.count_nonzero(row)
    weights = dense(idx, w, len(load))[order]
    volume = (sigma * volumes[1:])[order]
    assert (volume @ weights).max() <= volumes[0] * (1 + RTOL)
    common = dict(weights=weights, sigma=sigma[order], load=load, volume=volume)
    for key, actual in common.items():
        np.testing.assert_allclose(actual, ref[key], rtol=RTOL, atol=0, err_msg=key)
    for name, (stage, (grid, _, _, _, slots, ok)) in zip(
        ("total", "increment"), modes, strict=True
    ):
        assert bool(ok), name
        if name == "increment":
            grid = grid + base[:, None, None, None]
        assert grid.min() > 0
        actual = dict(
            stage=stage[:, order],
            concentration=stage[:, order] / volume,
            debit=dense(idx, slots, len(load))[:, order],
            final=grid.reshape(2, -1),
        )
        for key, values in actual.items():
            np.testing.assert_allclose(values, ref[key], rtol=RTOL, atol=0, err_msg=key)
        residual = []
        for change, debit in zip(actual["final"] - ref["stock"], actual["debit"], strict=True):
            error = abs(math.fsum(change) + math.fsum(debit.flat))
            assert error <= RTOL * math.fsum(np.abs(debit).flat)
            residual.append(error)
        yield name, {**common, **actual}, max(residual)


def partitions():
    compiled = jax.jit(evaluate, static_argnames=("xp",))
    results = []
    for step in (2, 1):
        dx = step * 1e-6
        grid = GridSpec(
            (4 // step,) * 3,
            (0.0,) * 3,
            (dx,) * 3,
            (BoundarySpec("periodic"),) * 2 + (BoundarySpec("neumann"),) * 4,
        )
        for case, boxes in CASES.items():
            ref = reference(boxes, step)
            stock = ref["stock"].reshape(2, *grid.shape[::-1])
            pos, sides = (np.asarray(x) * 1e-6 for x in zip(*boxes, strict=True))
            specs = [FootprintSpec("box", size_m=tuple(d)) for d in sides]
            contact = np.array([s.contact_volume_pL(grid) for s in specs])
            span = tuple(map(max, zip(*(s.box_span_xyz(grid) for s in specs), strict=True)))
            base = grid.voxel_volume_pL * np.array([2.0, 1.5])
            ds = ref["debit"].sum(axis=2)
            idx, w = cg.compute_stencils(
                pos,
                np.zeros(3),
                np.full(3, dx),
                grid.shape,
                np.array([True, False, False]),
                np.full(2, cg.FOOTPRINT_BOX),
                np.ones(2),
                math.prod(span),
                box_sizes_m=sides,
                box_span_xyz=span,
                xp=np,
            )
            for backend, kernel in (("numpy", evaluate), ("jax_cpu", compiled)):
                previous = {}
                for order in ([0, 1], [1, 0]):
                    volumes = np.r_[grid.voxel_volume_pL, contact[order]]
                    raw = kernel(
                        stock,
                        base,
                        idx[order],
                        w[order],
                        volumes,
                        ds[:, order],
                        xp=np if backend == "numpy" else jnp,
                    )
                    for mode, actual, residual in score(
                        ref, order, volumes, base, idx[order], w[order], raw
                    ):
                        if mode in previous:
                            for key, value in actual.items():
                                np.testing.assert_array_equal(value, previous[mode][key])
                        previous[mode] = actual
                        results.append(
                            dict(
                                passed=True,
                                case=case,
                                dx_um=step,
                                backend=backend,
                                order=order,
                                storage=mode,
                                volume_pL=actual["volume"].tolist(),
                                uniform_fmol=actual["stage"][0].tolist(),
                                balance_error_fmol=residual,
                            )
                        )
            if case == "coincident" and step == 1:
                # Omitting the volume ratio must violate the physical capacity here.
                legacy, _ = cg.compute_overlap_partitions(idx, w, math.prod(grid.shape), xp=np)
                assert np.all(legacy == 1) and np.all(ref["sigma"] == 0.5)
                assert (legacy * contact @ ref["weights"]).max() > 1.9 * grid.voxel_volume_pL
    return results


def events():
    """Exercise the operator with geometry, state, controls and layout all live."""
    from cells.definitions.pump_composite_spec import control_values
    from cells.definitions.specs import parse_spec
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _make_box_world_raw

    results = []
    for step, mode, wall in product((2, 1), ("total", "increment"), ("periodic", "neumann")):
        raw = _make_box_world_raw(
            grid_shape=(4 // step,) * 3,
            spacing_m=(step * 1e-6,) * 3,
            c_grid_init={
                "form": "linear_gradient",
                "base_mM": 0.5,
                "gradient_mM_per_m": [5e5, 0.0, 0.0],
            },
            bc_x=wall,
            box_size_m=2e-6,
            init_pos=(1e-6,) * 3,
            overlap_mode="volume_partitioned",
            storage_mode=mode,
            extra_ports=[
                {"id": "p1", "outside_node": "port_1", "initial_position_m": [3e-6, 1e-6, 1e-6]}
            ],
        )
        spec = parse_spec(raw)
        model = get_model(spec.model)
        state, layout = model.initial_values(spec)
        ctrl = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(spec, [0.0])))
        op = next(op for op in model.operators if op.LAW_ID == cfe.LAW_ID)
        expected = reference(CASES["adjacent"], step)["weights"]
        for backend, fn in (
            ("numpy", lambda s, c, p, op=op: op.event(s, c, p, xp=np)),
            ("jax_cpu", jax.jit(lambda s, c, p, op=op: op.event(s, c, p, xp=jnp))),
        ):
            after, ok = fn(state, ctrl, layout)
            idx = np.asarray(after.field_anchored_voxels)
            w = np.asarray(after.field_anchored_weights)
            sigma = np.asarray(after.field_stage_volume_scale)
            sample = np.asarray(after.field_sampled_concentration_mM)[0]
            amount = np.asarray(after.field_stage_in_amount_fmol)[0]
            checks = {
                "accepted": bool(ok),
                "geometry": np.allclose(
                    dense(idx, w, expected.shape[1]), expected, rtol=RTOL, atol=0
                ),
                "support": bool(np.all(np.count_nonzero(w, axis=1) == (2 // step) ** 3)),
                "volume": np.allclose(sigma, 1, rtol=RTOL, atol=0),
                "sample": np.allclose(sample, [1.0, 2.0], rtol=RTOL, atol=0),
                "stage": np.allclose(amount, [0.008, 0.016], rtol=RTOL, atol=0),
            }
            results.append(
                dict(
                    dx_um=step,
                    storage=mode,
                    boundary_x=wall,
                    backend=backend,
                    voxels=[ids[row > 0].tolist() for ids, row in zip(idx, w, strict=True)],
                    concentration_mM=sample.tolist(),
                    sigma=sigma.tolist(),
                    amount_fmol=amount.tolist(),
                    checks=checks,
                    passed=all(checks.values()),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events", action="store_true", help="score the public field event including geometry"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if not __debug__ or jax.default_backend() != "cpu" or jax.config.jax_disable_jit:
        raise RuntimeError("Use CPU JAX with JIT and Python assertions enabled.")
    results = events() if args.events else partitions()
    passed = sum(r["passed"] for r in results)
    print(
        json.dumps(
            dict(passed=passed, total=len(results), rtol=RTOL, results=results),
            allow_nan=False,
            indent=2,
        )
    )
    return int(passed != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
