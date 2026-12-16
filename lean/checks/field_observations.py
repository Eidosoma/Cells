"""Check a moving field and a growing cell against independent physical observables.

Use CPU JAX x64. Each section runs on its own or as part of the complete report.
A discrepancy gives a nonzero exit status. Package structure and mass balance
are controls independent of the stored concentration and gradient checks.
"""

import argparse
import json
import math
from fractions import Fraction
from functools import partial
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.numerics import continuum_grid as grid
from cells.operators import continuum_field_exchange as exchange
from cells.records import continuum_replay as recorder
from cells.registry.models import get_model
from tests.unit import test_spatial_replay_recorder as package
from tests.unit.test_pump_composite_writers import _cg_grounded_phase2b_world, _cg_host_rollout
from tests.unit.test_species_exchange import _fr84_phase2b_raw, _fr84_raw


def neutral(shape, dx, values, position, **kwargs):
    return _fr84_raw(
        grid_shape=shape,
        spacing_m=dx,
        init_pos=position,
        permeability=0.0,
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        c_grid_init=dict(form="explicit_array", concentration_mM=values),
        **kwargs,
    )


def field_op(raw):
    return next(op for op in raw["model"]["operators"] if "grid" in op)


def initial(raw):
    spec = parse_spec(raw)
    return get_model(spec.model).initial_values(spec)


def backends(f):
    return (("numpy", lambda *args: f(*args, np)), ("jax", jax.jit(lambda *args: f(*args, jnp))))


def gaussian():
    shape, dx = (3, 3, 1), [1e-6, 1e-6, 50e-6]
    start, end = [1.5e-6, 1.5e-6, 25e-6], [1.5e-6, 1.5e-6, 1e-6]
    sigma = 0.5e-6
    values = [1.0, 2.0, 3.0] * 3
    # Eliminate z analytically before evaluating the nine reference weights.
    d2 = (np.arange(3) - 1.0) ** 2
    ref = np.exp(-2 * (d2[:, None] + d2[None, :])).ravel()
    ref /= ref.sum()

    def sample(pos, xp):
        indices, weights = grid.compute_stencils(
            pos,
            xp.zeros(3),
            xp.array(dx),
            shape,
            xp.array([False] * 3),
            xp.array([grid.FOOTPRINT_GAUSSIAN] * 2),
            xp.array([sigma] * 2),
            27,
            xp=xp,
        )
        field = xp.array(values).reshape(1, 1, 3, 3)
        return grid.sample_ports(field, indices, weights, xp=xp), indices, weights

    rows = []
    for backend, fn in backends(sample):
        result, indices, weights = map(np.asarray, fn(np.array([start, end])))
        # Compare by voxel ID, allowing for stencil padding and reordering.
        actual = np.zeros((2, 9))
        for i, (idx, w) in enumerate(zip(indices, weights, strict=True)):
            np.add.at(actual[i], idx[w != 0], w[w != 0])
        error = float(np.max(abs(actual - ref)))
        ok = error < 1e-12 and np.all(actual > 0) and np.allclose(result, 2, atol=1e-12, rtol=0)
        rows.append(
            dict(
                backend=backend,
                sample_mM=result.ravel().tolist(),
                support=(actual > 0).sum(axis=1).tolist(),
                weight_error=error,
                passed=bool(ok),
            )
        )

    for mode in ("total", "increment"):
        raw = neutral(
            shape,
            dx,
            values,
            start,
            diffusivity=0.0,
            dt=0.001,
            k_exch=1,
            end=0.003,
            footprint="gaussian_3x3x3",
            sigma_m=sigma,
            waypoints=[dict(time=0.0, position_m=start), dict(time=0.001, position_m=end)],
        )
        field_op(raw)["grid"]["storage_mode"] = mode
        spec = parse_spec(raw)
        before, _ = get_model(spec.model).initial_values(spec)
        after, _, _ = _cg_host_rollout(spec, observe=False)
        samples = [float(x.field_sampled_concentration_mM[0, 0]) for x in (before, after)]
        rows.append(
            dict(storage=mode, sample_mM=samples, passed=max(abs(x - 2) for x in samples) < 1e-12)
        )
    return rows


def trace():
    rows = []
    for x in (3e-17, 1e-18):
        for mode in ("total", "increment"):
            raw = neutral(
                (2, 1, 1),
                [1e-5] * 3,
                [x, 1.0],
                [1.5e-5, 5e-6, 5e-6],
                diffusivity=0.0,
                footprint="nearest",
            )
            op = field_op(raw)
            op["grid"]["storage_mode"] = mode
            if mode == "increment":
                op["species"][0]["baseline_concentration_mM"] = 0.0
            row = dict(storage=mode, declared_mM=x)
            try:
                state, p = initial(raw)
            except ConfigError as error:
                if "initial increment concentration" not in str(error):
                    raise
                row.update(refused=True, passed=False)
            else:
                if mode == "increment":
                    assert np.all(p.field_baseline_amount_fmol == 0)
                    amounts = state.field_amount_increment_fmol
                else:
                    amounts = state.field_amount_fmol
                y = float(amounts.flat[0] / p.field_voxel_volume_pL)
                row.update(initial_mM=y, passed=math.isclose(x, y, rel_tol=1e-14))
            rows.append(row)
    return rows


def diffusion():
    # Reflecting two-voxel total binder, equal D for both chemical forms.
    d, dx, dt, stride = 1e-9, 1e-5, 0.02, 2
    shape = (2, 1, 1)
    r = d * dt * stride / (4 * dx**2)
    gain = ((1 - 2 * r) / (1 + 2 * r)) ** 2
    rows = []
    for buffered in (False, True):
        if buffered:
            raw = _fr84_phase2b_raw(
                grid_shape=shape,
                spacing_m=[dx] * 3,
                dt=dt,
                n_steps=2,
                leak_perm=0.0,
                d_h=d,
                d_b=d,
                k_exch=stride,
            )
        else:
            raw = neutral(
                shape,
                [dx] * 3,
                [1.0, 1.0],
                [dx / 2] * 3,
                diffusivity=d,
                dt=dt,
                k_exch=stride,
                end=stride * dt,
                footprint="nearest",
            )
        op = field_op(raw)
        op["grid"]["storage_mode"] = "increment"
        for key in op["grid"]["boundaries"]:
            op["grid"]["boundaries"][key] = dict(kind="neumann")
        state, layout = initial(raw)
        b = [s["id"] for s in op["species"]].index("B") if buffered else 0

        def sweep(g, p, xp, buffered=buffered, b=b):
            if buffered:
                bp = exchange._closure_params_from_layout(p)
                z, _, _, _, _, _, faces, valid = grid.adi_cn_3d_step_buffered_readout_increment(
                    g,
                    p,
                    p.temperature,
                    bp,
                    face_flux_readout="full_faces",
                    xp=xp,
                )
            else:
                z, _, _, _, _, _, _, faces, valid = grid.adi_cn_3d_step_phase2c_increment(
                    g,
                    None,
                    p,
                    p.temperature,
                    has_reservoirs=False,
                    face_flux_readout="full_faces",
                    xp=xp,
                )
            return z[b].ravel(), faces[0][b].ravel(), valid

        for backend, fn in backends(sweep):
            for amount in (5e-17, 5e-4):
                g = state.field_amount_increment_fmol.copy()
                g[b, 0, 0, :] = [amount, -amount]
                z, face, valid = map(np.asarray, fn(g, layout))
                measured = float((z[0] - z[1]) / (2 * amount))
                residual = float(np.max(abs(z - g[b].ravel() + np.diff(face))) / amount)
                ok = (
                    bool(valid)
                    and residual < 1e-11
                    and abs(measured - gain) < 1e-11
                    and abs(face[1] / amount - (1 - gain)) < 1e-11
                )
                rows.append(
                    dict(
                        buffered=buffered,
                        backend=backend,
                        magnitude_fmol=amount,
                        expected_gain=gain,
                        measured_gain=measured,
                        balance_relative=residual,
                        transfer_fmol=float(face[1]),
                        passed=bool(ok),
                    )
                )
    return rows


def cap():
    rows = []
    for mode in ("total", "increment"):
        for volume in (0.02, 0.0125):
            for growth in (False, True):
                raw = _cg_grounded_phase2b_world(end_time=0.004, v_cell=volume, v_m0=0.0)
                op = field_op(raw)
                op["grid"]["storage_mode"] = mode
                op["max_dilute_volume_fraction"] = 0.1
                port = op["ports"][0]
                port["initial_position_m"] = [5e-6] * 3
                port["footprint"]["law"] = "trilinear"
                raw["experiment"]["continuum_field_trajectories"]["p_0"] = [
                    dict(time=0.0, position_m=[5e-6] * 3),
                    dict(time=0.002, position_m=[2.5e-6] * 3),
                ]
                if not growth:
                    raw["model"]["operators"] = [op]
                    del raw["experiment"]["growth_controls"]
                # From an eight-voxel junction to one center, each voxel is 0.125 pL.
                peak = volume / 0.125
                row = dict(
                    storage=mode,
                    idle_growth=growth,
                    cell_pL=volume,
                    start_fraction=peak / 8,
                    final_fraction=peak,
                )
                try:
                    result = run(parse_spec(raw))
                except NumericalError as error:
                    if "domain failure on [0.002, 0.003]" not in str(error):
                        raise
                    row.update(accepted=False, passed=peak > 0.1)
                else:
                    weights = result.history.field_anchored_weights
                    seen = np.max(weights, axis=(-1, -2)) * peak
                    assert np.allclose(seen[[0, -1]], [peak / 8, peak], atol=1e-14, rtol=0)
                    row.update(accepted=True, observed_fraction=seen.tolist(), passed=peak <= 0.1)
                rows.append(row)
    return rows


# The first triple can round up. The second can round down even in ascending order.
PORT_CASES = (((0.008, 0.035, 0.042), 0.085), ((0.0075, 0.0082, 0.0084), 0.0241))


def three_ports(volumes, permutation, storage, cap, moving):
    """Only the order of the ports changes. Cell, membrane and schedule IDs stay fixed."""
    spacing = (1e-4, 1e-5, 1e-6)
    pos = [[(i + 0.5) * spacing[0], spacing[1] / 2, spacing[2] / 2] for i in range(3)]
    start = pos if moving else [pos[1]] * 3
    raw = neutral(
        (4, 1, 1),
        spacing,
        [1.0] * 4,
        start[0],
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        extra_ports=[
            dict(id=f"p{i}", outside_node=f"port_{i}", initial_position_m=start[i]) for i in (1, 2)
        ],
    )
    model = raw["model"]
    prototype = model["cells"].pop()
    for i, v in enumerate(volumes):
        amounts = {k: n * v for k, n in prototype["initial_amount_fmol"].items()}
        model["cells"].append(
            dict(prototype, id=f"cell_{i}", volume_pL=v, initial_amount_fmol=amounts)
        )
        model["membranes"][i]["inside"] = f"cell_{i}"
    model["closure"].update(gauge_reference=None, gauge_references=[f"port_{i}" for i in range(3)])
    raw["execution"]["capacity"] = 3
    op = field_op(raw)
    op.update(overlap_mode=exchange.OVERLAP_PARTITIONED, max_dilute_volume_fraction=cap)
    op["ports"] = [op["ports"][i] for i in permutation]
    op["grid"]["storage_mode"] = storage
    raw["experiment"][exchange.TRAJECTORIES_KEY] = {
        f"p{i}": [dict(time=0.0, position_m=start[i]), dict(time=0.01, position_m=pos[1])]
        for i in range(3)
    }
    spec = parse_spec(raw)
    bound = get_model(spec.model)
    state, layout = bound.initial_values(spec)
    assert layout.field_voxel_volume_pL == 1.0
    return spec, bound.operators[0], state, layout


def order():
    """Check the inclusive cap and its two neighboring floats at bind and restaging."""
    rows = []
    for storage, (volumes, limit) in product(("total", "increment"), PORT_CASES):
        exact = sum(map(Fraction, volumes))
        assert exact == Fraction(limit)
        caps = (math.nextafter(limit, 0.0), limit, math.nextafter(limit, 1.0))
        compiled = None
        for cap, ids in product(caps, permutations(range(3))):
            expected = exact <= Fraction(cap)
            row = dict(
                storage=storage,
                volumes_pL=volumes,
                exact_fraction=limit,
                cap=cap,
                ports=list(ids),
                expected=expected,
            )
            try:
                three_ports(volumes, ids, storage, cap, False)
                accepted = True
            except ConfigError as exc:
                if not any(
                    msg in str(exc)
                    for msg in (
                        "initial voxel cellular volume fraction",
                        "Initial composite domain invalid",
                    )
                ):
                    raise
                accepted = False
            row["initial"] = accepted

            spec, op, state, p = three_ports(volumes, ids, storage, cap, True)
            controls = control_values(spec, [0.0, 0.01])
            first, second = [type(controls)(*(v[i] for v in controls)) for i in range(2)]
            state, valid = op.event(state, first, p, xp=np)
            assert valid
            for _ in range(2):
                state, valid = op.half_step(state, 0.005, first, p, xp=np)
                assert valid
            # Both backends see the identical pre-event state and control.
            if compiled is None:
                compiled = jax.jit(partial(op.event, xp=jnp))
            for backend, event in (("numpy", partial(op.event, xp=np)), ("jax", compiled)):
                after, valid = event(state, second, p)
                if valid:
                    assert np.all(np.asarray(after.field_anchored_voxels) == 1)
                row[backend] = bool(valid)
            row["passed"] = all(row[key] == expected for key in ("initial", "numpy", "jax"))
            rows.append(row)
    return rows


def concentration():
    rows = []
    for rate in (0.0, 1.0):
        raw = _cg_grounded_phase2b_world(volume_rate=rate, end_time=0.002, v_m0=0.0)
        raw["experiment"]["observation_times"] = [0.0, 0.001, 0.002]
        spec = parse_spec(raw)
        result = run(spec)
        cell = raw["model"]["cells"][0]
        i = list(spec.model.species_ids).index("S")
        n = cell["initial_amount_fmol"]["S"] + result.history.amount_increment[:, i, 0]
        v = cell["volume_pL"] + result.history.growth_volume_increment_pL[:, 0]
        np.testing.assert_allclose(n, 0.004, atol=1e-15, rtol=0)
        np.testing.assert_allclose(v, 0.002 + rate * result.times, atol=1e-15, rtol=0)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "replay"
            recorder.export_continuum_replay(
                folder,
                spec,
                result,
                metadata=package._continuum_metadata(),
                options=recorder.ContinuumReplayOptions(include_intracellular_species=("S",)),
            )
            report = package.V.check(folder)
            assert report["readable"] and not report["problems"]
            manifest = json.loads((folder / package.C.MANIFEST_FILE).read_text())
            run_id = manifest["runs"][0]["run_id"]
            tracks, _ = package.entries(folder, run_id)
            saved = np.concatenate(
                [
                    package.stored(folder, segment["arrays"]["value"], run_id)
                    for segment in tracks["cell-conc-S"]
                ]
            ).ravel()
        assert saved.shape == v.shape
        error = float(np.max(abs(saved * v - n) / n))
        rows.append(
            dict(
                rate_pL_s=rate,
                volume_pL=v.tolist(),
                amount_fmol=n.tolist(),
                expected_mM=(n / v).tolist(),
                saved_mM=saved.tolist(),
                inventory_error_relative=error,
                passed=bool(error <= 8 * np.finfo(saved.dtype).eps),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    checks = (gaussian, trace, diffusion, cap, concentration, order)
    parser.add_argument("section", nargs="?", choices=[f.__name__ for f in checks])
    selected = parser.parse_args().section
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    report = {}
    for check in checks:
        if selected in (None, check.__name__):
            rows = check()
            report[check.__name__] = dict(rows=rows, passed=all(r["passed"] for r in rows))
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not all(x["passed"] for x in report.values())))
