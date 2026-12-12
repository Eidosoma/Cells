"""Check oriented 3D face transfers and an independent two-reservoir implicit solve."""

import json
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.numerics import continuum_grid as cg
from cells.operators.continuum_field_exchange import _closure_params_from_layout
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_phase2b_raw, _fr84_raw


def reservoir(volume, concentration):
    return dict(
        kind="finite_reservoir", volume_pL=volume, initial_concentration_mM={"S": concentration}
    )


def bind(raw):
    spec = parse_spec(raw)
    model = get_model(spec.model)
    st, p = model.initial_values(spec)
    return spec, model.operators[0], st, p


def neutral(shape, volumes, diffusivity=1e-10):
    raw = _fr84_raw(
        grid_shape=shape,
        spacing_m=(1e-5,) * 3,
        bc_x=reservoir(volumes[0], 4.0),
        bc_y="neumann",
        bc_z="neumann",
        c_grid_init={"form": "uniform", "concentration_mM": 2.0},
        permeability=0.0,
        diffusivity=diffusivity,
        init_pos=(5e-6,) * 3,
        k_exch=1,
        dt=0.01,
        end=0.02,
        footprint="nearest",
    )
    cfg = raw["model"]["operators"][0]
    cfg["overlap_mode"] = "volume_partitioned"
    cfg["grid"]["boundaries"]["x_high"] = reservoir(volumes[1], 0.25)
    cfg["grid"]["face_flux_readout"] = "full_faces"
    return bind(raw)


def divergence(faces):
    # Array layout is (species, z, y, x). A positive face points along the named axis.
    return sum(np.diff(f, axis=-(axis + 1)) for axis, f in enumerate(faces))


def device_arrays(tree):
    return jax.tree.map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, tree)


def host_faces(is_buffered):
    if is_buffered:
        raw = _fr84_phase2b_raw(
            grid_shape=(3, 2, 2),
            k_exch=1,
            leak_perm=0,
            gradient_h=(0.01, 0.02, 0.03),
            max_lj_V=1e-2,
        )
        raw["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
        spec, op, st, p = bind(raw)
    else:
        spec, op, st, p = neutral((3, 2, 2), (4.0, 7.0))
    controls = control_values(spec, [0.0])
    ctrl = type(controls)(*(v[0] for v in controls))
    st, ok = op.event(st, ctrl, p, xp=np)
    assert ok
    st, ok = op.half_step(st, spec.execution.dt / 2, ctrl, p, xp=np)
    assert ok
    old = st.field_amount_fmol.copy()
    if not is_buffered:
        # Prescribe a 1/8 fmol uptake at the staged port before returning it.
        delta = st.extracellular_amount_increment.copy()
        delta[int(p.field_species_rows[0]), int(p.field_port_outside_slots[0])] -= 0.125
        st = st._replace(extracellular_amount_increment=delta)
    idx = st.field_anchored_voxels
    new, ok = op.half_step(st, spec.execution.dt / 2, ctrl, p, xp=np)
    assert ok
    faces = [getattr(new, "field_last_interval_face_transfer_" + axis + "_fmol") for axis in "xyz"]
    debit = np.zeros_like(old).reshape(old.shape[0], -1)
    for s in range(old.shape[0]):
        np.add.at(debit[s], idx.ravel(), new.field_last_interval_slot_debit_fmol[s].ravel())
    residual = new.field_amount_fmol - old + divergence(faces) + debit.reshape(old.shape)
    assert np.max(np.abs(residual)) < 3e-14
    reversed_x = residual - 2 * np.diff(faces[0], axis=-1)
    assert np.max(np.abs(reversed_x)) > 1e-12
    np.testing.assert_allclose(debit.sum(), 0 if is_buffered else 0.125, rtol=0, atol=1e-14)
    magnitudes = [float(np.max(np.abs(f))) for f in faces]
    if is_buffered:
        assert all(v > 0 for v in magnitudes)
        bp = device_arrays(_closure_params_from_layout(p))
        layout = device_arrays(p)

        @jax.jit
        def diffuse(g):
            return cg.adi_cn_3d_step_buffered_readout(
                g, layout, layout.temperature, bp, face_flux_readout="full_faces", xp=jnp
            )

        g, _, _, _, _, _, f, ok = diffuse(old)
        assert ok
        assert np.max(np.abs(np.asarray(g) - old + divergence(f))) < 3e-14
    else:
        dr = new.field_reservoir_amount_increment_fmol - st.field_reservoir_amount_increment_fmol
        np.testing.assert_allclose(
            dr[0], [-faces[0][0, ..., 0].sum(), faces[0][0, ..., -1].sum()], atol=2e-15
        )
        assert np.all(new.field_bc_work_pJ == 0)
    return dict(
        kind="buffered" if is_buffered else "neutral",
        max_residual_fmol=float(np.max(np.abs(residual))),
        slot_debit_fmol=float(debit.sum()),
        max_face_fmol_xyz=magnitudes,
    )


def chamber(volumes, diffusion):
    spec, _, st, p = neutral((1, 1, 1), volumes, diffusion)
    original = st.field_amount_fmol
    v = float(p.field_voxel_volume_pL)
    # Independent dense Crank–Nicolson on the three inventories. Solve for increments to
    # preserve transfers smaller than the spacing of a macroscopic reservoir inventory.
    ref = p.field_reservoir_initial_amount_fmol
    c = np.array([original.item() / v, 4.0, 0.25])
    vol = np.array([v, *volumes])
    conductance = 2 * diffusion / (1e-5) ** 2 * v
    lap = conductance * np.array([[-2.0, 1.0, 1.0], [1.0, -1.0, 0.0], [1.0, 0.0, -1.0]])
    dt = spec.execution.dt / 2
    generator = lap / vol[None, :]
    inc = np.zeros(3)
    for _ in range(2):
        inc += np.linalg.solve(np.eye(3) - dt / 2 * generator, dt * (lap @ c + generator @ inc))

    def kernel(g, layout, xp):
        anchor = layout.field_reservoir_initial_amount_fmol
        return cg.adi_cn_3d_step_phase2c(
            g,
            xp.zeros_like(anchor),
            layout,
            layout.temperature,
            has_reservoirs=True,
            face_flux_readout="full_faces",
            res_ref=anchor,
            xp=xp,
        )

    rows = []
    jax_layout = device_arrays(p)
    for label, fn in (
        ("numpy", lambda g: kernel(g, p, np)),
        ("jax_cpu", jax.jit(lambda g: kernel(g, jax_layout, jnp))),
    ):
        g, dr, q, src, sink, work, _, faces, ok = fn(original)
        assert (
            ok
            and np.all(np.asarray(work) == 0)
            and np.all(np.asarray(src) == 0)
            and np.all(np.asarray(sink) == 0)
        )
        actual = np.array([float(np.asarray(g).item() - original.item()), *np.asarray(dr)[0]])
        np.testing.assert_allclose(actual, inc, rtol=2e-10, atol=7e-15)
        np.testing.assert_allclose(
            np.asarray(dr)[0],
            [-np.asarray(faces[0]).ravel()[0], np.asarray(faces[0]).ravel()[-1]],
            rtol=2e-12,
            atol=1e-25,
        )
        assert abs(actual.sum()) < 1e-14 and np.all(np.asarray(q) >= 0)
        with localcontext() as ctx:
            ctx.prec = 90
            d = Decimal.from_float
            energy = Decimal(0)
            for volume, initial, change in zip(vol, c, actual, strict=True):
                old = d(float(initial)) * d(float(volume))
                final = old + d(float(change))
                energy += final * ((final / d(float(volume))).ln() - 1) - old * (
                    (old / d(float(volume))).ln() - 1
                )
            expected_heat = float(
                -energy * Decimal("8.31446261815324") * Decimal(str(p.temperature)) / 1000
            )
        heat = float(np.asarray(q).sum())
        assert abs(expected_heat - heat) < 2e-14
        hidden = (np.asarray(ref) + np.asarray(dr) == np.asarray(ref)) & (np.asarray(dr) != 0)
        rows.append(
            dict(
                backend=label,
                volumes_pL=volumes,
                increment_fmol=actual.tolist(),
                diffusion_heat_pJ=heat,
                max_dense_error_fmol=float(np.max(np.abs(actual - inc))),
                energy_residual_pJ=heat - expected_heat,
                increments_below_display_precision=int(hidden.sum()),
            )
        )
    return rows


def schur_factors(length, lines, volumes):
    """Compare both native inverse columns with a dense solve on every voxel and reservoir."""
    voxel_volume = 2.0
    tau = 0.5
    diffusivities = np.array([0.0, 0.25, 1.0])
    factors = cg.precompute_adi_axis_reservoir(
        length, cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR,
        diffusivities, 1.0, tau, lines, voxel_volume, *volumes,
    )
    voxels = length * lines
    low, high = voxels, voxels + 1
    edges = []
    for line in range(lines):
        first = line * length
        edges.append((low, first, 2.0))
        edges.extend((i, i + 1, 1.0) for i in range(first, first + length - 1))
        edges.append((first + length - 1, high, 2.0))
    incidence = np.zeros((len(edges), voxels + 2))
    for e, (left, right, _) in enumerate(edges):
        incidence[e, left], incidence[e, right] = 1.0, -1.0
    weights = np.array([w for _, _, w in edges])
    storage = np.diag(np.r_[np.ones(voxels), np.asarray(volumes) / voxel_volume])
    rhs = np.eye(voxels + 2)[:, -2:]
    rows = []
    for s, diffusion in enumerate(diffusivities):
        r = (tau / 2) * diffusion / factors.axis.substeps
        full = storage + incidence.T @ ((r * weights)[:, None] * incidence)
        columns = np.linalg.solve(full, rhs)[-2:]
        coupling = full[:voxels, -2:]
        schur = full[-2:, -2:] - coupling.T @ np.linalg.solve(full[:voxels, :voxels], coupling)
        native = np.array([[factors.inv_s00[s], factors.inv_s01[s]],
                           [factors.inv_s10[s], factors.inv_s11[s]]])
        assert np.all(np.linalg.eigvalsh(schur) > 0)
        np.testing.assert_allclose(native, columns, rtol=3e-13, atol=0)
        residual = float(np.max(np.abs(schur @ native - np.eye(2))))
        assert residual < 2e-14
        if length == lines == 1 and diffusion == 1.0:
            reversed_sign = native.copy()
            reversed_sign[0, 1] *= -1
            assert np.max(np.abs(schur @ reversed_sign - np.eye(2))) > 1e-3
        rows.append(dict(length=length, lines=lines, volumes_pL=volumes, diffusivity=diffusion,
                         substeps=factors.axis.substeps, determinant=float(np.linalg.det(schur)),
                         inverse_residual=residual))
    return rows


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    results = dict(
        faces=[host_faces(False), host_faces(True)],
        chambers=chamber([4.0, 7.0], 1e-10) + chamber([1e12, 1e12], 1e-15),
        schur=(
            schur_factors(1, 1, [4.0, 7.0])
            + schur_factors(2, 3, [0.5, 8.0])
            + schur_factors(5, 4, [16.0, 2.0])
        ),
    )
    print(json.dumps(results, indent=2, allow_nan=False))
