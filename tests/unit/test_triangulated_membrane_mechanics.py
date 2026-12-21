"""Unit tests for cells.model.triangulated_membrane_mechanics@1, membrane_morphometrics@1,
and pure-host Spatial Replay v2 export (cells.records.membrane_replay).

D224 cost note: compact Tier-1 suite sharing one padded topology capacity (V=48, F=96, E=144)
and one 4-step XLA compilation across all compiled runs (~17 s cold pytest / ~18 s wall on CPU,
below Tier 1's 20 s cap). Covers:
- analytical sphere (8 pi kappa (1 - C0 R / 2)^2 + 4 pi kappa_bar), Clifford/Willmore torus
  (E_bend = 4 pi^2 kappa, W = 2 pi^2), exact discrete Gauss-Bonnet, Meyer area partition of
  unity, and Laplace-Beltrami l=1 sphere eigenvalues;
- finite-difference vs jax.grad forces, NumPy vs compiled JAX parity, padding invariance, and
  conservative step_rate_bound >= Rayleigh Hessian curvature;
- periodic planar sheet small-amplitude bending dispersion omega(q) = kappa q^4 / eta_surf;
- scheduled spontaneous-curvature control work, E + D - W = E0 closure, friction-weighted
  momentum conservation, Euler & RK4 solvers, and bitwise checkpoint/restart parity;
- fail-closed parse & runtime refusals (GPU backend, flipped face, open boundary, planar volume,
  oversized dt, runtime domain failure);
- planted-fault checks (flipped face, C0 sign flip, dropped dissipation, naive Voronoi obtuse bug);
- zero-JAX host isolation and checked Spatial Replay v2 @3 export (sheet_geometry@1 +
  surface_quantity@1);
- read-only morphometrics, E_data/E_bend + force-residual discrepancy localization, and explicit
  (kappa, xi) degeneracy corridor reporting.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.analysis import membrane_morphometrics as morph
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.laws.mechanics import membrane_surface as ms
from cells.models import triangulated_membrane as tm
from cells.records import membrane_replay
from cells.records import spatial_replay as rec
from cells.records import spatial_replay_validate as V
from cells.records.io import load_snapshot, write_snapshot
from validation.membrane import helfrich_benchmarks as hb

jax.config.update("jax_enable_x64", True)

# Shared padded capacities so all compiled RK4 runs reuse a single XLA compilation.
PAD_V, PAD_F, PAD_E = 48, 96, 144


def _padded_def(verts, faces, **kw):
    nv, nf = verts.shape[0], faces.shape[0]
    info = morph.analyze_mesh(
        verts,
        faces,
        boundary_mode=kw.get("boundary_mode", "closed"),
        periods=kw.get("periods"),
        face_image=kw.get("face_image"),
        n_eigenvalues=2,
    )
    return hb.build_definition(
        verts,
        faces,
        extra_vertex_pad=PAD_V - nv,
        extra_face_pad=PAD_F - nf,
        extra_edge_pad=PAD_E - info.edge_count,
        **kw,
    )


def test_analytical_sphere_torus_gauss_bonnet_and_laplace_beltrami():
    # Sphere Helfrich energy converges at O(h^2) toward 8 pi kappa (1 - C0 R/2)^2 + 4 pi kappa_bar.
    kappa, kbar, c0, radius = 2.0, -0.5, 0.4, 1.25
    exact = 8.0 * math.pi * kappa * (1.0 - 0.5 * c0 * radius) ** 2 + 4.0 * math.pi * kbar
    errs = []
    for sub in (1, 2):
        v, f = hb.icosphere(sub, radius)
        e_tot, _, _, _, _ = morph.helfrich_energy_numpy(v, f, kappa=kappa, kappa_bar=kbar, c0=c0)
        info = morph.analyze_mesh(v, f, n_eigenvalues=6)
        errs.append(abs(e_tot - exact) / abs(exact))
        assert info.euler_characteristic == 2
        assert info.gauss_bonnet_residual < 1e-12
        assert info.area_partition_residual < 1e-13
        np.testing.assert_allclose(info.laplace_beltrami_eigenvalues[0], 0.0, atol=1e-11)
        np.testing.assert_allclose(
            info.laplace_beltrami_eigenvalues[1:4], 2.0 / (radius * radius), rtol=1e-3
        )
    assert errs[1] < 0.30 * errs[0] and errs[1] < 0.03

    # Clifford Willmore torus (R/r = sqrt(2)): W = int H^2 dA = 2 pi^2 => E_bend = 4 pi^2 kappa.
    vt, ft = hb.torus_mesh(24, 16, major_radius=math.sqrt(2.0), minor_radius=1.0)
    et, _, _, _, _ = morph.helfrich_energy_numpy(vt, ft, kappa=1.0)
    mt = morph.analyze_mesh(vt, ft, n_eigenvalues=4)
    assert mt.euler_characteristic == 0
    assert mt.gauss_bonnet_residual < 1e-12
    assert abs(et - 4.0 * math.pi**2) / (4.0 * math.pi**2) < 0.03

    # Flat periodic equilateral planar sheet: exact H = 0, E = 0, chi = 0, Gauss-Bonnet = 0.
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(6, 4, edge_length=1.0, amplitude=0.0)
    mp = morph.analyze_mesh(
        vp, fp, boundary_mode="periodic_planar", periods=periods, face_image=fimg, n_eigenvalues=4
    )
    assert mp.euler_characteristic == 0
    assert mp.gauss_bonnet_residual < 1e-13
    np.testing.assert_allclose(mp.mean_curvature, 0.0, atol=1e-14)
    assert morph.helfrich_energy_numpy(
        vp, fp, kappa=3.0, boundary_mode="periodic_planar", periods=periods, face_image=fimg
    )[0] == 0.0

    # Scale-invariant Laplace-Beltrami zero-mode clamp on tiny R = 1e-4 sphere.
    v_tiny, f_tiny = hb.icosphere(1, 1e-4)
    m_tiny = morph.analyze_mesh(v_tiny, f_tiny, n_eigenvalues=6)
    assert m_tiny.laplace_beltrami_eigenvalues[0] == 0.0
    np.testing.assert_allclose(m_tiny.laplace_beltrami_eigenvalues[1:4], 2.0e8, rtol=1e-3)

    # Independent SciPy axisymmetric Helfrich reference: smooth n_modes=6 vs 14 convergence at
    # v=0.60 (no negative-r cliff) and Z_span biconcave aspect_ratio.
    o6 = hb.solve_axisymmetric_helfrich(0.60, branch="oblate", n_modes=6, n_quad=64)
    o14 = hb.solve_axisymmetric_helfrich(0.60, branch="oblate", n_modes=14)
    p14 = hb.solve_axisymmetric_helfrich(0.60, branch="prolate", n_modes=14)
    assert o6.success and o14.success and p14.success
    assert o14.reduced_bending_energy > 1.0 and p14.reduced_bending_energy > 1.0
    assert (
        abs(o6.reduced_bending_energy - o14.reduced_bending_energy) / o14.reduced_bending_energy
        < 1e-4
    )
    assert 0.15 < o14.aspect_ratio < 0.35


def test_forces_fd_parity_numpy_jax_parity_and_step_bound():
    v, f = hb.icosphere(1, 1.0)
    rng = np.random.default_rng(7)
    v_pert = v + 0.03 * rng.standard_normal(v.shape)
    c0_v = np.linspace(-0.3, 0.5, v.shape[0])
    kbar_v = np.linspace(-0.2, 0.2, v.shape[0])
    defn = _padded_def(
        v_pert,
        f,
        kappa=1.5,
        kappa_bar=kbar_v,
        c0=c0_v,
        area_modulus=25.0,
        volume_modulus=20.0,
        pressure_difference=1.2,
        dt=1e-4,
        end_time=1e-3,
        observation_times=[0.0, 1e-3],
    )
    spec = parse_spec(defn)
    assert parse_spec(spec.to_dict()).to_dict() == spec.to_dict()
    state, layout = tm.initial_values(spec)
    topo = tm.topology(layout)
    mech = tm.mechanics(state)

    # NumPy vs JAX geometry and energy parity (avoiding eager un-jitted JAX overhead).
    g_np = ms.geometry(state.position, topo, xp=np)
    e_np = float(ms.energy(state.position, topo, mech, xp=np))
    # Compiled jax.grad forces match independent pure-NumPy central FD forces & vanish on padding.
    f_jx = np.asarray(tm._forces_jit(jnp.asarray(state.position), topo, mech))
    assert np.all(np.isfinite(f_jx))
    np.testing.assert_array_equal(f_jx[v.shape[0] :], 0.0)
    f_fd = morph.physical_force_residual(
        v_pert,
        f,
        kappa=1.5,
        kappa_bar=kbar_v,
        c0=c0_v,
        area_modulus=25.0,
        preferred_area=spec.model.preferred_area,
        volume_modulus=20.0,
        preferred_volume=spec.model.preferred_volume,
        pressure_difference=1.2,
    )
    np.testing.assert_allclose(f_jx[: v.shape[0]], f_fd, rtol=1e-7, atol=1e-7)
    # Translation invariance: net force sums to zero.
    np.testing.assert_allclose(np.sum(f_jx[: v.shape[0]], axis=0), 0.0, atol=1e-11)
    # Pure-NumPy morphometrics agrees with membrane_surface geometry & energy to machine precision.
    e_morph = morph.helfrich_energy_numpy(
        v_pert,
        f,
        kappa=1.5,
        kappa_bar=kbar_v,
        c0=c0_v,
        area_modulus=25.0,
        preferred_area=spec.model.preferred_area,
        volume_modulus=20.0,
        preferred_volume=spec.model.preferred_volume,
        pressure_difference=1.2,
    )[0]
    assert abs(e_np - e_morph) <= 1e-13 * max(abs(e_np), 1.0)
    assert float(np.max(np.abs(g_np.vertex_area[v.shape[0] :]))) == 0.0

    # Conservative step_rate_bound exceeds Hessian Rayleigh quotients along force & random modes.
    rho = float(ms.step_rate_bound(state.position, topo, mech, layout.friction, xp=np))
    x_np = state.position
    eps_h = 1e-6
    rand_dir = np.where(layout.vertex_active[:, None], rng.standard_normal(x_np.shape), 0.0)
    for vec in (f_jx, rand_dir):
        u = vec / max(float(np.linalg.norm(vec)), 1e-12)
        f_plus = np.asarray(tm._forces_jit(jnp.asarray(x_np + eps_h * u), topo, mech))
        f_minus = np.asarray(tm._forces_jit(jnp.asarray(x_np - eps_h * u), topo, mech))
        hv = -(f_plus - f_minus) / (2.0 * eps_h)
        rayleigh = abs(float(np.sum(u * hv)))
        assert rho >= rayleigh

    # guarded_norm returns exact 0.0 on active zero-length vectors with finite zero jax.grad.
    z_vec = jnp.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
    z_act = jnp.array([True, True])
    gn = ms.guarded_norm(z_vec, z_act)
    assert float(gn[0]) == 0.0 and float(gn[1]) == 5.0
    gn_grad = np.asarray(jax.grad(lambda arr: jnp.sum(ms.guarded_norm(arr, z_act)))(z_vec))
    assert np.all(np.isfinite(gn_grad))
    np.testing.assert_array_equal(gn_grad[0], 0.0)

    # Full-matrix Hessian lambda_max(eta^-1 H) <= step_rate_bound on obtuse non-uniform kappa_bar
    # tetrahedron and heterogeneous-eta / graded-area deformed icosahedron (reuses compiled
    # tm._forces_jit = -jax.grad(energy) at shared capacity so cold suite stays < 20 s Tier-1).
    def _assert_hessian_bounded(verts_c, faces_c, *, eps_col=1e-6, **kw):
        nv_c = verts_c.shape[0]
        spec_c = parse_spec(
            _padded_def(
                verts_c,
                faces_c,
                angle_floor=0.01,
                dt=1e-6,
                end_time=1e-6,
                observation_times=[0.0, 1e-6],
                **kw,
            )
        )
        st_c, lay_c = tm.initial_values(spec_c)
        topo_c, mech_c = tm.topology(lay_c), tm.mechanics(st_c)
        rho_c = float(ms.step_rate_bound(st_c.position, topo_c, mech_c, lay_c.friction, xp=np))
        dof = 3 * nv_c
        h_mat = np.empty((dof, dof), dtype=np.float64)
        base_pos = st_c.position.copy()
        for col in range(dof):
            vi, ax = divmod(col, 3)
            p_plus = base_pos.copy()
            p_plus[vi, ax] += eps_col
            p_minus = base_pos.copy()
            p_minus[vi, ax] -= eps_col
            f_p = np.asarray(tm._forces_jit(jnp.asarray(p_plus), topo_c, mech_c))[:nv_c].ravel()
            f_m = np.asarray(tm._forces_jit(jnp.asarray(p_minus), topo_c, mech_c))[:nv_c].ravel()
            h_mat[:, col] = -(f_p - f_m) / (2.0 * eps_col)
        inv_s = np.repeat(1.0 / np.sqrt(lay_c.friction[:nv_c]), 3)
        h_scaled = (h_mat * inv_s[:, None]) * inv_s[None, :]
        h_scaled = 0.5 * (h_scaled + h_scaled.T)
        lam_max = float(np.max(np.abs(np.linalg.eigvalsh(h_scaled))))
        assert rho_c >= lam_max

    obt_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.95, 0.12, 0.0], [0.0, 0.0, 1.0]])
    obt_f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    _assert_hessian_bounded(obt_v, obt_f, kappa=0.0, kappa_bar=[10.0, 0.0, 0.0, 0.0])
    _assert_hessian_bounded(obt_v, obt_f, kappa=1.0, kappa_bar=[10.0, 0.0, 0.0, 0.0], c0=1.5)
    v_ico0, f_ico0 = hb.icosphere(0, 1.0)
    v_grad = v_ico0.copy()
    v_grad[0] *= 0.85
    for idx in range(1, 6):
        v_grad[idx] = 0.65 * v_grad[idx] + 0.35 * v_grad[0]
    eta_het = np.ones(v_ico0.shape[0])
    eta_het[0] = 1000.0
    eta_het[1:6] = 0.01
    _assert_hessian_bounded(v_grad, f_ico0, kappa=2.0, c0=1.0, friction=eta_het)
    eta_het2 = np.ones(v_ico0.shape[0])
    eta_het2[0] = 0.001
    eta_het2[1:6] = 100.0
    _assert_hessian_bounded(v_grad, f_ico0, kappa=2.0, c0=1.0, friction=eta_het2)
    vp_h, fp_h, fimg_h, per_h = hb.periodic_planar_hex_mesh(4, 2, edge_length=1.0, amplitude=0.0)
    vp_obt = vp_h.copy()
    vp_obt[0, 0] += 0.45
    kb_hex = np.zeros(vp_h.shape[0])
    kb_hex[0] = 10.0
    _assert_hessian_bounded(
        vp_obt,
        fp_h,
        boundary_mode="periodic_planar",
        periods=per_h,
        face_image=fimg_h,
        kappa=0.0,
        kappa_bar=kb_hex,
    )
    # High-aspect (10:0.6) in-band tetrahedron with localized C0 / kappa (R2-B1).
    for cos_c in (0.020, 0.038):
        ang_c = math.acos(cos_c)
        v_ha = np.array(
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.6 * math.cos(ang_c), 0.6 * math.sin(ang_c), 0.0],
                [3.0, 0.3, 2.0],
            ]
        )
        _assert_hessian_bounded(v_ha, obt_f, kappa=10.0, c0=[20.0, 0.0, 0.0, 0.0])
        _assert_hessian_bounded(v_ha, obt_f, kappa=[10.0, 0.0, 0.0, 0.0], c0=20.0)

    # Folded 5-vertex closed bipyramid where opposing face normals nearly cancel at v0 (Finding 3):
    # every face angle >= 36 deg, yet d(n_hat_0)/dx and d^2(n_hat_0)/dx^2 scale as 1/||N_0||^2.
    bipyr_f = np.array([[0, 3, 1], [1, 3, 2], [2, 3, 0], [1, 4, 0], [2, 4, 1], [0, 4, 2]], np.int64)
    for y_fold in (1.5e-2, 1e-6):
        v_fold = np.array(
            [
                [0.0, 1.0, 0.5],
                [-0.65, 0.0, 0.0],
                [0.65, 0.0, 0.0],
                [0.65, y_fold, 1.0],
                [-0.65, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        v0_f, v1_f, v2_f = v_fold[bipyr_f[:, 0]], v_fold[bipyr_f[:, 1]], v_fold[bipyr_f[:, 2]]
        vol_f = float(np.sum(np.sum(v0_f * np.cross(v1_f, v2_f), axis=1)) / 6.0)
        f_fold = bipyr_f if vol_f > 0.0 else bipyr_f[:, [0, 2, 1]]
        info_fold = morph.analyze_mesh(v_fold, f_fold, n_eigenvalues=2)
        assert info_fold.enclosed_volume > 0.0
        eps_fold = min(1e-6, 1e-3 * y_fold)
        _assert_hessian_bounded(v_fold, f_fold, eps_col=eps_fold, kappa=1.0, c0=0.0)
        _assert_hessian_bounded(v_fold, f_fold, eps_col=eps_fold, kappa=1.0, c0=2.0)

    # On the moderately folded 5-vertex closed mesh (y = 1.5e-2), coarse unstable Euler/RK4 steps
    # are now refused by step_rate_bound while converged fine RK4 steps (4 steps, shared compile)
    # are accepted with tight energy balance closure.
    v_mod = np.array(
        [
            [0.0, 1.0, 0.5],
            [-0.65, 0.0, 0.0],
            [0.65, 0.0, 0.0],
            [0.65, 1.5e-2, 1.0],
            [-0.65, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    v0_m, v1_m, v2_m = v_mod[bipyr_f[:, 0]], v_mod[bipyr_f[:, 1]], v_mod[bipyr_f[:, 2]]
    vol_m = float(np.sum(np.sum(v0_m * np.cross(v1_m, v2_m), axis=1)) / 6.0)
    f_mod = bipyr_f if vol_m > 0.0 else bipyr_f[:, [0, 2, 1]]
    spec_mod = parse_spec(
        _padded_def(v_mod, f_mod, kappa=1.0, dt=1e-6, end_time=4e-6, observation_times=[0.0, 4e-6])
    )
    st_m, lay_m = tm.initial_values(spec_mod)
    g_m = ms.geometry(st_m.position, tm.topology(lay_m), xp=np)
    assert float(np.degrees(np.min(g_m.face_angles[lay_m.active]))) > 36.0
    rho_m = float(
        ms.step_rate_bound_from_geometry(
            g_m, tm.topology(lay_m), tm.mechanics(st_m), lay_m.friction, xp=np
        )
    )
    assert rho_m > 5e4
    with pytest.raises(ConfigError, match="exceeds the euler bound"):
        run(
            parse_spec(
                _padded_def(
                    v_mod,
                    f_mod,
                    kappa=1.0,
                    solver="euler",
                    dt=1e-3,
                    end_time=1e-3,
                    observation_times=[0.0, 1e-3],
                )
            )
        )
    fine_dt = 2.0 ** math.floor(math.log2(0.5 / rho_m))
    fine_run = run(
        parse_spec(
            _padded_def(
                v_mod,
                f_mod,
                kappa=1.0,
                solver="rk4",
                dt=fine_dt,
                end_time=4.0 * fine_dt,
                observation_times=[0.0, 4.0 * fine_dt],
            )
        )
    )
    assert fine_run.diagnostics["max_energy_balance_allowance_used"] < 1e-2
    assert fine_run.observations.energy[-1] <= fine_run.observations.energy[0]

    # High-aspect purely acute (face_in_blend == False) closed meshes where Meyer-Voronoi area
    # variation (kv h_v^2 / A_v) (dA_v)^2 dominates Term I (Audit Round 1 Blocker 1).
    r4 = 1.0 / math.sqrt(2.0)
    z4 = math.sqrt(9.97**2 - r4**2)
    v_b4 = np.array(
        [
            [r4, 0.0, 0.0],
            [0.0, r4, 0.0],
            [-r4, 0.0, 0.0],
            [0.0, -r4, 0.0],
            [0.0, 0.0, z4],
            [0.0, 0.0, -0.2],
        ]
    )
    f_b4 = np.array(
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]],
        dtype=np.int64,
    )
    _assert_hessian_bounded(v_b4, f_b4, kappa=1.0, c0=0.0)
    _assert_hessian_bounded(v_b4, f_b4, kappa=1.0, c0=100.0)
    v_tall_tet = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, math.sqrt(3.0) / 2.0, 0.0],
            [0.5, math.sqrt(3.0) / 6.0, 9.95],
        ]
    )
    _assert_hessian_bounded(v_tall_tet, obt_f, kappa=[1.0, 1.0, 1.0, 0.0], c0=0.0)

    # Collapsed normal cancellation (||N_v|| / sum A_f < NORMAL_CONDITION_FLOOR) fails closed.
    v_collapsed = v_mod.copy()
    v_collapsed[3, 1] = 1e-11
    with pytest.raises(ConfigError, match="normal conditioning"):
        parse_spec(
            _padded_def(
                v_collapsed,
                f_mod,
                kappa=1.0,
                dt=1e-6,
                end_time=1e-6,
                observation_times=[0.0, 1e-6],
            )
        )


def test_control_work_closure_restart_euler_and_planar_dispersion(tmp_path):
    # 1. Closed sphere with scheduled C0 jump: exact control work, E+D-W=E0, bitwise disk restart.
    v, f = hb.icosphere(1, 1.0)
    c0_jump = {f"v{i}": 1.2 for i in range(6)}
    controls = [
        {"time": 0.0, "bending_modulus": {}, "gaussian_modulus": {}, "spontaneous_curvature": {}},
        {
            "time": 0.001,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": c0_jump,
        },
    ]
    defn_half = _padded_def(
        v,
        f,
        kappa=1.0,
        area_modulus=20.0,
        volume_modulus=20.0,
        dt=5e-4,
        end_time=0.002,
        observation_times=[0.0, 0.001, 0.002],
        parameter_controls=controls,
        solver="rk4",
    )
    defn_full = copy.deepcopy(defn_half)
    defn_full["experiment"]["end_time"] = 0.004
    defn_full["experiment"]["observation_times"] = [0.0, 0.001, 0.002, 0.004]
    spec_half = parse_spec(defn_half)
    spec_full = parse_spec(defn_full)

    part1 = run(spec_half)
    obs = part1.observations
    assert obs.total_control_work[1] == 0.0
    # Verify exact control work jump at t = 0.001 matches E(x; new) - E(x; old).
    x_at_jump = obs.position[1, : v.shape[0]]
    c0_after = np.array([1.2 if i < 6 else 0.0 for i in range(v.shape[0])])
    e_before = morph.helfrich_energy_numpy(
        x_at_jump,
        f,
        kappa=1.0,
        area_modulus=20.0,
        preferred_area=spec_half.model.preferred_area,
        volume_modulus=20.0,
        preferred_volume=spec_half.model.preferred_volume,
    )[0]
    e_after = morph.helfrich_energy_numpy(
        x_at_jump,
        f,
        kappa=1.0,
        c0=c0_after,
        area_modulus=20.0,
        preferred_area=spec_half.model.preferred_area,
        volume_modulus=20.0,
        preferred_volume=spec_half.model.preferred_volume,
    )[0]
    assert abs(obs.total_control_work[-1] - (e_after - e_before)) <= 1e-12 * abs(
        e_after - e_before
    )
    assert part1.diagnostics["max_energy_balance_allowance_used"] < 1.0
    assert part1.diagnostics["max_momentum_drift"] < 1e-12
    assert part1.diagnostics["max_gauss_bonnet_error"] < 1e-12
    # Bitwise checkpoint/restart parity from disk (reuses exact 4-step compiled kernel).
    write_snapshot(tmp_path / "snap4", spec_full, part1.final)
    snap = load_snapshot(tmp_path / "snap4")
    assert snap.spec.to_dict() == spec_full.to_dict()
    direct_cont = run(spec_full, part1.final)
    resumed = run(snap.spec, snap.checkpoint)
    assert resumed.diagnostics["max_energy_balance_allowance_used"] < 1.0
    for a, b in zip(direct_cont.final.state, resumed.final.state, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # 2. Periodic planar sheet bending dispersion omega(q) = kappa q^4 / eta_surf (4 steps, cached).
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(
        nx=6, ny=4, edge_length=1.0, amplitude=1e-3, mode_x=1
    )
    a_patch = 0.5 * math.sqrt(3.0)
    qx = 2.0 * math.pi / periods[0]
    kappa_p = 1.0
    omega_exact = kappa_p * (qx**4)
    pdef = _padded_def(
        vp,
        fp,
        boundary_mode="periodic_planar",
        periods=periods,
        face_image=fimg,
        kappa=kappa_p,
        friction=a_patch,
        dt=2e-3,
        end_time=0.008,
        observation_times=[0.0, 0.008],
        solver="rk4",
    )
    prun = run(parse_spec(pdef))
    cos_m = np.cos(qx * vp[:, 0])
    a0 = float(np.dot(prun.observations.position[0, : vp.shape[0], 2], cos_m))
    a1 = float(np.dot(prun.observations.position[-1, : vp.shape[0], 2], cos_m))
    omega_sim = -math.log(a1 / a0) / 0.008
    # On nx=6 vertices/wavelength, discrete cotangent Laplacian has known ~13% O((qh)^2) softening.
    assert abs(omega_sim - omega_exact) / omega_exact < 0.16
    assert prun.diagnostics["max_energy_balance_allowance_used"] < 1e-2
    assert prun.diagnostics["max_gauss_bonnet_error"] < 1e-12

    # 3. Euler solver closure (reuses exact same 4-step compiled kernel via unified fori_loop).
    edef = copy.deepcopy(defn_half)
    edef["execution"]["solver"] = "euler"
    edef["execution"]["dt"] = 2.5e-4
    edef["experiment"]["end_time"] = 0.001
    edef["experiment"]["observation_times"] = [0.0, 0.001]
    edef["experiment"]["parameter_controls"] = controls[:1]
    erun = run(parse_spec(edef))
    assert erun.diagnostics["max_energy_balance_allowance_used"] < 1.0

    # 4. C^2 smooth Meyer 90-degree crossing at dt = 1e-7 (strictly acute -> obtuse, 4 steps).
    def _min_cos(verts_arr):
        p0, p1, p2 = verts_arr[f[:, 0]], verts_arr[f[:, 1]], verts_arr[f[:, 2]]
        e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
        l01 = np.linalg.norm(e01, axis=1)
        l12 = np.linalg.norm(e12, axis=1)
        l20 = np.linalg.norm(e20, axis=1)
        return float(
            np.min(
                np.concatenate(
                    (
                        np.sum(e01 * (-e20), axis=1) / (l01 * l20),
                        np.sum(e12 * (-e01), axis=1) / (l12 * l01),
                        np.sum(e20 * (-e12), axis=1) / (l20 * l12),
                    )
                )
            )
        )

    lo, hi = 0.4, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _min_cos(v * np.array([1.0, 1.0, mid])) > 1e-7:
            hi = mid
        else:
            lo = mid
    v_acute = v * np.array([1.0, 1.0, hi])
    info_ac = morph.analyze_mesh(v_acute, f, n_eigenvalues=2)
    cross_run = run(
        parse_spec(
            _padded_def(
                v_acute,
                f,
                kappa=1.0,
                area_modulus=400.0,
                preferred_area=1.5 * info_ac.total_area,
                volume_modulus=400.0,
                preferred_volume=0.3 * info_ac.enclosed_volume,
                dt=1e-7,
                end_time=4e-7,
                observation_times=[0.0, 4e-7],
                solver="rk4",
            )
        )
    )
    assert _min_cos(cross_run.observations.position[0, : v.shape[0]]) > 0.0
    assert _min_cos(cross_run.observations.position[-1, : v.shape[0]]) < 0.0
    assert cross_run.diagnostics["max_energy_balance_allowance_used"] < 1e-4

    # 5. Exact zero-energy flat periodic equilibrium returns 0.0 allowance (no NaN, no warning).
    vp0, fp0, fimg0, per0 = hb.periodic_planar_hex_mesh(6, 4, edge_length=1.0, amplitude=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flat_run = run(
            parse_spec(
                _padded_def(
                    vp0,
                    fp0,
                    boundary_mode="periodic_planar",
                    periods=per0,
                    face_image=fimg0,
                    kappa=1.0,
                    area_modulus=0.0,
                    dt=1e-4,
                    end_time=4e-4,
                    observation_times=[0.0, 4e-4],
                    solver="rk4",
                )
            )
        )
    assert flat_run.diagnostics["max_energy_balance_allowance_used"] == 0.0
    assert not any("invalid value" in str(w.message) for w in caught)

    # 6. Direct checked_step usability outside runner.run (raw NumPy stage tables from parameters).
    tet_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.9, 0.0], [0.5, 0.3, 0.9]])
    tet_f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    tet_spec = parse_spec(
        hb.build_definition(
            tet_v,
            tet_f,
            kappa=1.0,
            dt=1e-5,
            end_time=1e-5,
            observation_times=[0.0, 1e-5],
            solver="euler",
        )
    )
    st0, lay0 = tm.initial_values(tet_spec)
    ctrl0 = tm.Control(*(getattr(st0, k) for k in tm.Control._fields))
    p_raw = tm.parameters(tet_spec, lay0)
    assert isinstance(p_raw.stage_factors, np.ndarray)
    # Capturing p_raw as a closure constant exercises jnp.asarray(p.stage_factors) directly
    # inside lax.fori_loop without paying an extra standalone XLA compile.
    jaxpr = jax.make_jaxpr(lambda s, c: tm.checked_step(s, 1e-5, c, p_raw, lay0.active))(st0, ctrl0)
    assert len(jaxpr.eqns) > 0


def test_fail_closed_refusals_and_planted_faults():
    v, f = hb.icosphere(1, 1.0)
    base = _padded_def(v, f, kappa=1.0, dt=5e-4, end_time=0.002, observation_times=[0.0, 0.002])

    # Refusal 1: GPU backend is fail-closed refused in M1.
    gpu_def = copy.deepcopy(base)
    gpu_def["execution"]["backend"] = "gpu"
    with pytest.raises(ConfigError, match="CPU-only"):
        parse_spec(gpu_def)

    # Refusal 2 (Planted fault: flipped single face orientation).
    flipped = copy.deepcopy(base)
    fv = flipped["model"]["faces"][0]["vertices"]
    flipped["model"]["faces"][0]["vertices"] = [fv[0], fv[2], fv[1]]
    with pytest.raises(ConfigError, match="inconsistent face orientations"):
        parse_spec(flipped)

    # Refusal 3: open boundary mesh (dropped face).
    open_mesh = copy.deepcopy(base)
    open_mesh["model"]["faces"].pop()
    with pytest.raises(ConfigError, match="borders 1 faces"):
        parse_spec(open_mesh)

    # Refusal 4: inward-oriented closed surface (all faces inverted -> V < 0).
    inward = copy.deepcopy(base)
    for row in inward["model"]["faces"]:
        row["vertices"] = [row["vertices"][0], row["vertices"][2], row["vertices"][1]]
    with pytest.raises(ConfigError, match="positive initial volume"):
        parse_spec(inward)

    # Refusal 5: nonzero volume_modulus on periodic_planar.
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(6, 4, edge_length=1.0)
    bad_planar = _padded_def(
        vp, fp, boundary_mode="periodic_planar", periods=periods, face_image=fimg, dt=1e-3,
        end_time=0.002, observation_times=[0.0, 0.002],
    )
    bad_planar["model"]["volume_modulus"] = 1.0
    with pytest.raises(ConfigError, match="volume_modulus|pressure_difference"):
        parse_spec(bad_planar)

    # Refusal 6: oversized dt exceeds explicit RK4 step bound.
    big_dt = copy.deepcopy(base)
    big_dt["execution"]["dt"] = 0.05
    big_dt["experiment"]["end_time"] = 0.05
    big_dt["experiment"]["observation_times"] = [0.0, 0.05]
    with pytest.raises(ConfigError, match="exceeds the rk4 bound"):
        run(parse_spec(big_dt))

    # Refusal 7: runtime domain failure (edge drops below floor under negative pressure; 4 steps).
    collapse = _padded_def(
        v, f, kappa=0.0, pressure_difference=-60.0, length_floor=0.54,
        dt=5e-4, end_time=0.002, observation_times=[0.0, 0.002], jit=True,
    )
    with pytest.raises(NumericalError, match="domain failure|outside the domain"):
        run(parse_spec(collapse))

    # Refusal 8: non-manifold pinched-vertex double sphere (V=22, E=60, F=40, chi=2).
    v_ico0, f_ico0 = hb.icosphere(0, 1.0)
    opp = int(np.argmin(v_ico0 @ v_ico0[0]))
    keep = [i for i in range(12) if i not in (0, opp)]
    remap = {0: 0, opp: opp, **{old: idx for idx, old in enumerate(keep, start=12)}}
    v_pinch = np.vstack([v_ico0, (v_ico0 + np.array([3.0, 0.0, 0.0]))[keep]])
    f_pinch = np.vstack([f_ico0, np.vectorize(remap.get)(f_ico0)])
    pinch_def = copy.deepcopy(base)
    pinch_def["model"]["vertices"] = [
        {
            "id": f"v{i}",
            "position": v_pinch[i].tolist(),
            "friction": 1.0,
            "bending_modulus": 1.0,
            "gaussian_modulus": 0.0,
            "spontaneous_curvature": 0.0,
        }
        for i in range(22)
    ]
    pinch_def["model"]["faces"] = [
        {"id": f"f{i}", "vertices": [f"v{int(f_pinch[i, k])}" for k in range(3)]}
        for i in range(40)
    ]
    with pytest.raises(ConfigError, match="pinched vertex"):
        parse_spec(pinch_def)

    # Refusal 9: closed torus disguised as periodic_planar fails Stokes projected-area check.
    vt_d, ft_d = hb.torus_mesh(12, 8)
    torus_as_planar = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.triangulated_membrane_mechanics@1",
            "units": "reduced",
            "boundary_mode": "periodic_planar",
            "periods": [10.0, 10.0],
            "length_floor": 1e-3,
            "angle_floor": 0.05,
            "area_modulus": 0.0,
            "preferred_area": 100.0,
            "volume_modulus": 0.0,
            "preferred_volume": None,
            "pressure_difference": 0.0,
            "vertices": [
                {
                    "id": f"v{i}",
                    "position": vt_d[i].tolist(),
                    "friction": 1.0,
                    "bending_modulus": 1.0,
                    "gaussian_modulus": 0.0,
                    "spontaneous_curvature": 0.0,
                }
                for i in range(vt_d.shape[0])
            ],
            "faces": [
                {
                    "id": f"f{i}",
                    "vertices": [f"v{int(ft_d[i, k])}" for k in range(3)],
                    "image": [[0, 0], [0, 0], [0, 0]],
                }
                for i in range(ft_d.shape[0])
            ],
        },
        "experiment": copy.deepcopy(base["experiment"]),
        "execution": {
            **base["execution"],
            "capacity": int(ft_d.shape[0]),
            "vertex_capacity": int(vt_d.shape[0]),
            "edge_capacity": int(3 * ft_d.shape[0] // 2),
        },
    }
    with pytest.raises(ConfigError, match="Stokes projected xy area"):
        parse_spec(torus_as_planar)

    # Planted fault A: wrong sign on C0 shifts discrete energy by exact 2 kappa C0 sum(2 H_v A_v).
    m_v = morph.analyze_mesh(v, f, n_eigenvalues=2)
    h_int = float(np.sum(2.0 * m_v.mean_curvature * m_v.vertex_area))
    exact_discrete_shift = 2.0 * 2.0 * 0.5 * h_int
    e_pos = morph.helfrich_energy_numpy(v, f, kappa=2.0, c0=+0.5)[0]
    e_neg = morph.helfrich_energy_numpy(v, f, kappa=2.0, c0=-0.5)[0]
    assert abs((e_neg - e_pos) - exact_discrete_shift) < 1e-12

    # Planted fault B: dropped dissipation is caught by check_values (reuses 4-step compile).
    spec = parse_spec(
        _padded_def(
            v, f, kappa=1.0, pressure_difference=2.0, dt=5e-4, end_time=0.002,
            observation_times=[0.0, 0.002], jit=True,
        )
    )
    res = run(spec)
    tampered = res.final.state._replace(dissipated=np.zeros_like(res.final.state.dissipated))
    with pytest.raises(NumericalError, match="Energy balance"):
        tm.check_values(tampered, spec, steps=np.array([4.0]))

    # Planted fault C: obtuse triangle naive Voronoi goes negative while Meyer mixed stays positive.
    obt_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.9, 0.25, 0.0], [0.0, 0.0, 1.0]])
    obt_f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    # Obtuse corner (0, 2, 1): d0 = (p2-p0).(p1-p0) = -0.9 < 0 => naive Voronoi < 0.
    d0 = float(np.dot(obt_v[2] - obt_v[0], obt_v[1] - obt_v[0]))
    assert d0 < 0.0
    m_obt = morph.analyze_mesh(obt_v, obt_f, n_eigenvalues=2)
    assert np.all(m_obt.vertex_area > 0.0)
    assert m_obt.area_partition_residual < 1e-14


def test_pure_host_isolation_morphometrics_discrepancy_and_spatial_replay(tmp_path):
    # 1. Verify strict zero-JAX import isolation for both pure-host modules in a fresh subprocess.
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import cells.analysis.membrane_morphometrics, "
            "cells.records.membrane_replay; "
            "assert not any(m == 'jax' or m.startswith('jax.') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr

    # 2. Synthetic localized C0 patch on icosphere(1): discrepancy localization + (kappa, xi) scan.
    v, f = hb.icosphere(1, 1.0)
    patch = v[:, 2] > 0.55
    c0_patch = np.where(patch, 4.0, 0.0)
    bud_run = run(
        parse_spec(
            _padded_def(
                v, f, kappa=1.0, c0=c0_patch, area_modulus=40.0, volume_modulus=40.0,
                dt=8e-4, end_time=0.0032, observation_times=[0.0, 0.0016, 0.0032], solver="rk4",
            )
        )
    )
    x_obs = np.asarray(bud_run.observations.position[-1, : v.shape[0]])
    lipid_run = run(
        parse_spec(
            _padded_def(
                x_obs, f, kappa=1.0, c0=0.0, area_modulus=40.0, volume_modulus=40.0,
                dt=5e-4, end_time=0.002, observation_times=[0.0, 0.002], solver="rk4",
            )
        )
    )
    x_lipid = np.asarray(lipid_run.observations.position[-1, : v.shape[0]])

    disc_pos = morph.localize_discrepancy(
        x_obs, f, target_positions=x_lipid, kappa=1.0, c0=0.0, xi=10.0, coherence_weight=1.0,
        area_modulus=40.0, preferred_area=bud_run.observations.total_area[0],
        volume_modulus=40.0, preferred_volume=bud_run.observations.volume[0],
        compute_force_residual=True, inclusion_mask=patch,
    )
    assert disc_pos.auroc_data is not None and disc_pos.auroc_data > 0.80
    assert disc_pos.auroc_force is not None and disc_pos.auroc_force > 0.80
    assert disc_pos.ks_statistic is not None and disc_pos.ks_statistic > 0.5

    # Density-map guidance mode (Maurer et al. Eqs. 3-4) also runs cleanly and flags density dips.
    density = np.where(patch, 0.4, 1.0)
    disc_den = morph.localize_discrepancy(
        x_obs, f, density_values=density, kappa=1.0, c0=0.0, xi=5.0, coherence_weight=1.0,
        compute_force_residual=False, inclusion_mask=patch,
    )
    assert disc_den.mode == "density" and disc_den.auroc_data == 1.0
    for bad_kw in ({"xi": -1.0}, {"coherence_weight": -0.5}, {"ratio_floor": 0.0}):
        with pytest.raises(ValueError):
            morph.localize_discrepancy(
                x_obs, f, density_values=density, compute_force_residual=False, **bad_kw
            )

    # (kappa, xi) scan explicitly exposes the rank-1 single-snapshot degeneracy corridor on both
    # closed manifolds and periodic_planar sheets (with exact 0 RMSE on a flat periodic sheet).
    deg = morph.scan_kappa_xi_degeneracy(
        x_obs, f, kappa_grid=[0.5, 1.0, 2.0, 4.0], xi_grid=[1.0, 2.0, 4.0, 8.0]
    )
    assert deg.degeneracy_ratio < 1e-6
    np.testing.assert_allclose(np.diag(deg.rmse_grid), deg.rmse_grid[0, 0], rtol=1e-10)

    vp_f, fp_f, fimg_f, per_f = hb.periodic_planar_hex_mesh(4, 2, edge_length=1.0, amplitude=0.0)
    deg_flat = morph.scan_kappa_xi_degeneracy(
        vp_f, fp_f, [0.5, 1.0, 2.0], [1.0, 2.0, 4.0],
        boundary_mode="periodic_planar", periods=per_f, face_image=fimg_f,
    )
    assert float(np.max(deg_flat.rmse_grid)) < 1e-14
    vp_c, fp_c, fimg_c, per_c = hb.periodic_planar_hex_mesh(4, 2, edge_length=1.0, amplitude=0.05)
    deg_curv = morph.scan_kappa_xi_degeneracy(
        vp_c, fp_c, [0.5, 1.0, 2.0], [1.0, 2.0, 4.0],
        boundary_mode="periodic_planar", periods=per_c, face_image=fimg_c,
    )
    assert deg_curv.degeneracy_ratio < 1e-6 and deg_curv.rmse_grid[0, 0] > 0.0
    np.testing.assert_allclose(np.diag(deg_curv.rmse_grid), deg_curv.rmse_grid[0, 0], rtol=1e-10)

    # 3. Pure-host Spatial Replay v2 @3 export (Findings 6 & 7: fail-closed units, authentic
    # provenance + real UTC timestamp, integer categorical tracks, and Node package.js check).
    pkg_dir = tmp_path / "membrane-replay-pkg"
    obs = bud_run.observations
    nv = v.shape[0]
    disc_stack = np.broadcast_to(disc_pos.discrepancy_ratio[None, :], (obs.times.size, nv)).copy()
    domain_labels_u8 = np.broadcast_to(patch.astype(np.uint8)[None, :], (obs.times.size, nv)).copy()
    domain_labels_i64 = np.broadcast_to(
        patch.astype(np.int64)[None, :], (obs.times.size, nv)
    ).copy()
    regime_i32 = np.array([0, 1, 1], dtype=np.int32)

    # Finding 6 fail-closed: uncalibrated export without scales or schematic opt-in is refused.
    with pytest.raises(rec.RecordingRefused, match="length_scale"):
        membrane_replay.export_membrane_replay(
            tmp_path / "missing-scale",
            times=obs.times,
            positions=obs.position[:, :nv, :],
            faces=f,
        )
    with pytest.raises(rec.RecordingRefused, match="cannot be combined"):
        membrane_replay.export_membrane_replay(
            tmp_path / "conflicting-scale",
            times=obs.times,
            positions=obs.position[:, :nv, :],
            faces=f,
            length_scale=10.0,
            time_scale_s=1e-3,
            allow_uncalibrated_schematic=True,
        )
    # Finding 7 fail-closed: float categorical values, unknown codes, and linear policy refused.
    with pytest.raises(rec.RecordingRefused, match="integer array"):
        membrane_replay.export_membrane_replay(
            tmp_path / "bad-cat-float",
            times=obs.times,
            positions=obs.position[:, :nv, :],
            faces=f,
            length_scale=100.0,
            time_scale_s=1e-3,
            vertex_quantities={
                "bad-cat": {
                    "values": domain_labels_u8.astype(np.float64),
                    "meaning": "Invalid float categories",
                    "role": "categorical",
                    "categories": ["bulk", "cap"],
                }
            },
        )
    with pytest.raises(rec.RecordingRefused, match="not named in categories"):
        membrane_replay.export_membrane_replay(
            tmp_path / "bad-cat-code",
            times=obs.times,
            positions=obs.position[:, :nv, :],
            faces=f,
            length_scale=100.0,
            time_scale_s=1e-3,
            vertex_quantities={
                "bad-cat": {
                    "values": domain_labels_u8 + np.uint8(2),
                    "meaning": "Out of range category code",
                    "role": "categorical",
                    "categories": ["bulk", "cap"],
                }
            },
        )
    with pytest.raises(rec.RecordingRefused, match="interpolation"):
        membrane_replay.export_membrane_replay(
            tmp_path / "bad-cat-interp",
            times=obs.times,
            positions=obs.position[:, :nv, :],
            faces=f,
            length_scale=100.0,
            time_scale_s=1e-3,
            vertex_quantities={
                "bad-cat": {
                    "values": domain_labels_u8,
                    "meaning": "Invalid linear interpolation",
                    "role": "categorical",
                    "categories": ["bulk", "cap"],
                    "interpolation": "linear",
                }
            },
        )

    # Calibrated physical export (length_scale=100 nm, time_scale_s=1e-3 s) + categorical tracks.
    before_utc = datetime.now(timezone.utc).replace(microsecond=0)
    membrane_replay.export_membrane_replay(
        pkg_dir,
        times=obs.times,
        positions=obs.position[:, :nv, :],
        faces=f,
        length_unit="nm",
        length_scale=100.0,
        time_scale_s=1e-3,
        vertex_quantities={
            "mean-curvature": {
                "values": obs.mean_curvature[:, :nv] / 100.0,
                "meaning": "Discrete signed mean curvature H_v",
                "unit": "1/nm",
                "role": "diagnostic",
            },
            "discrepancy-ratio": {
                "values": disc_stack,
                "meaning": "Read-only E_data / E_bend discrepancy diagnostic",
                "unit": "1",
                "role": "diagnostic",
            },
            "domain-state-u8": {
                "values": domain_labels_u8,
                "meaning": "Discrete membrane inclusion state (uint8)",
                "role": "categorical",
                "categories": ["bulk_lipid", "curved_cap"],
            },
            "domain-state-i64": {
                "values": domain_labels_i64,
                "meaning": "Discrete membrane inclusion state (int64 narrowed to int32)",
                "role": "categorical",
                "categories": {0: "bulk_lipid", 1: "curved_cap"},
            },
        },
        entity_quantities={
            "total-energy": {
                "values": obs.energy,
                "meaning": "Total Helfrich + area + volume energy",
                "unit": "1",
                "role": "state",
            },
            "relaxation-regime": {
                "values": regime_i32,
                "meaning": "Discrete trajectory phase label",
                "role": "categorical",
                "categories": {0: "initial", 1: "relaxing"},
            },
        },
    )
    after_utc = datetime.now(timezone.utc).replace(microsecond=0)
    assert V.check(pkg_dir)["problems"] == []
    manifest = json.loads((pkg_dir / "experiment_package.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "cells.experiment_package@3"
    assert {"sheet_geometry@1", "surface_quantity@1", "entity_quantity@1"} <= set(
        manifest["required_capabilities"]
    )
    # Authentic provenance & UTC timestamp (never fake engine:false / "m1" / fixed date).
    prov = manifest["provenance"]
    assert prov["engine"] is True
    assert prov["source"].get("engine") is not False
    assert prov["source"].get("revision") != "m1"
    expected_src = rec.source_statement(rec.engine_source())
    assert prov["source"] == expected_src
    if expected_src["frozen_snapshot"]:
        assert prov["git_revision"] == expected_src["git_revision"]
        assert prov["clean"] is expected_src["clean"]
        assert prov["dirty"] is (not expected_src["clean"])
    else:
        git_head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        git_clean = (
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            == ""
        )
        assert prov["git_revision"] == git_head
        assert prov["clean"] is git_clean
        assert prov["dirty"] is (not git_clean)
    created_dt = datetime.strptime(manifest["created_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )
    assert before_utc <= created_dt <= after_utc
    assert manifest["created_utc"] != "2026-12-17T00:00:00Z"

    ev_doc = json.loads((pkg_dir / "runs" / "membrane-0" / "evidence.json").read_text("utf-8"))
    assert ev_doc["engine"] is True
    assert ev_doc["unit_calibration"]["calibrated"] is True
    assert ev_doc["unit_calibration"]["length_scale"] == 100.0
    assert ev_doc["unit_calibration"]["time_scale_s"] == 1e-3
    view_doc = json.loads((pkg_dir / "runs" / "membrane-0" / "view.json").read_text("utf-8"))
    assert math.isclose(view_doc["time"]["end_s"], float(obs.times[-1]) * 1e-3, rel_tol=1e-12)
    src_arrs = json.loads(
        (pkg_dir / "runs" / "membrane-0" / "source_arrays.json").read_text("utf-8")
    )["arrays"]
    assert src_arrs["domain-state-u8-value-s0"]["dtype"] == "uint8"
    assert src_arrs["domain-state-i64-value-s0"]["dtype"] == "int32"
    assert src_arrs["relaxation-regime-value-s0"]["dtype"] == "int32"

    # Pack source -> play and validate round-trip through BOTH Python validator and Node package.js.
    play_dir = tmp_path / "membrane-replay-play"
    pack_py = root / "visualizer/tools/pack_replay.py"
    subprocess.run(
        [sys.executable, str(pack_py), str(pkg_dir), str(play_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    play_chk = V.check(play_dir)
    assert play_chk["readable"] is True and play_chk["problems"] == [] and play_chk["notes"] == []
    node_bin = shutil.which("node")
    assert node_bin is not None
    pkg_js_uri = (root / "visualizer/src/spatial/package.js").as_uri()
    folder_mjs_uri = (root / "visualizer/tools/lib/package_folder.mjs").as_uri()
    js_script = f"""
import {{ checkPackage, openPackage }} from {json.dumps(pkg_js_uri)};
import {{ folderResolver }} from {json.dumps(folder_mjs_uri)};
const folder = {json.dumps(str(play_dir))};
const report = await checkPackage(folderResolver(folder));
const pkg = await openPackage(folderResolver(folder));
const run = await pkg.openRun("membrane-0");
const tMid = {json.dumps(float(obs.times[1]) * 1e-3)};
await run.prepare(tMid);
const surfU8 = run.onSurface("domain-state-u8", tMid);
const surfI32 = run.onSurface("domain-state-i64", tMid);
const reg = run.sample("relaxation-regime", tMid);
const geom = run.surface("membrane-surface", tMid);
console.log(JSON.stringify({{
  problems: report.problems,
  notes: report.notes,
  sourceForm: pkg.source()?.form ?? null,
  u8Vals: Array.from(surfU8.values),
  i32Vals: Array.from(surfI32.values),
  regValue: reg.value,
  regLabel: reg.label,
  v0x: geom.vertices[0],
}}));
"""
    js_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_script],
        check=True,
        capture_output=True,
        text=True,
    )
    js_res = json.loads(js_proc.stdout)
    assert js_res["problems"] == [] and js_res["notes"] == []
    assert js_res["sourceForm"] == ("snapshot" if expected_src["frozen_snapshot"] else "checkout")
    assert js_res["u8Vals"] == domain_labels_u8[1].tolist()
    assert js_res["i32Vals"] == domain_labels_i64[1].tolist()
    assert js_res["regValue"] == 1 and js_res["regLabel"] == "relaxing"
    assert math.isclose(js_res["v0x"], float(obs.position[1, 0, 0]) * 100.0, rel_tol=1e-12)

    # Periodic seam unwrapping with explicit uncalibrated schematic mode + categorical track.
    per_dir = tmp_path / "periodic-replay-pkg"
    for bad_kind in ("simulated", "reconstructed", "observed"):
        with pytest.raises(rec.RecordingRefused, match="origin_kind='illustrative'"):
            membrane_replay.export_membrane_replay(
                tmp_path / f"bad-schematic-origin-{bad_kind}",
                times=np.array([0.0]),
                positions=vp_c[None, :, :],
                faces=fp_c,
                periods=per_c,
                face_image=fimg_c,
                allow_uncalibrated_schematic=True,
                origin_kind=bad_kind,
            )
    with pytest.raises(rec.RecordingRefused, match="origin kind 'illustrative'"):
        membrane_replay.export_membrane_replay(
            tmp_path / "bad-schematic-track-origin",
            times=np.array([0.0]),
            positions=vp_c[None, :, :],
            faces=fp_c,
            periods=per_c,
            face_image=fimg_c,
            allow_uncalibrated_schematic=True,
            vertex_quantities={
                "z-height": {
                    "values": vp_c[None, :, 2],
                    "meaning": "z",
                    "unit": "1",
                    "origin": {"kind": "simulated", "says": "non-illustrative override"},
                }
            },
        )
    # Malformed caller source fails closed with RecordingRefused (never KeyError), and external
    # producer_source omits git_revision (recording revision instead).
    with pytest.raises(rec.RecordingRefused, match="git_revision"):
        membrane_replay.export_membrane_replay(
            tmp_path / "bad-source-dict",
            times=np.array([0.0]),
            positions=vp_c[None, :, :],
            faces=fp_c,
            periods=per_c,
            face_image=fimg_c,
            allow_uncalibrated_schematic=True,
            source={"git_revision": "0" * 40},
        )
    ext_dir = tmp_path / "external-producer-pkg"
    membrane_replay.export_membrane_replay(
        ext_dir,
        times=np.array([0.0]),
        positions=vp_c[None, :, :],
        faces=fp_c,
        periods=per_c,
        face_image=fimg_c,
        allow_uncalibrated_schematic=True,
        source=rec.producer_source("external-sim", "v1.2.3", clean=True),
    )
    ext_chk = V.check(ext_dir)
    assert ext_chk["readable"] is True and ext_chk["problems"] == [] and ext_chk["notes"] == []
    ext_man = json.loads((ext_dir / "experiment_package.json").read_text("utf-8"))
    ext_ev = json.loads((ext_dir / "runs" / "membrane-0" / "evidence.json").read_text("utf-8"))
    assert ext_man["provenance"]["engine"] is False
    assert "git_revision" not in ext_man["provenance"]
    assert ext_man["provenance"]["revision"] == "v1.2.3"
    assert "git_revision" not in ext_ev and ext_ev["revision"] == "v1.2.3"
    per_cat = (vp_c[None, :, 2] > 0.0).astype(np.uint8)
    membrane_replay.export_membrane_replay(
        per_dir,
        times=np.array([0.0]),
        positions=vp_c[None, :, :],
        faces=fp_c,
        periods=per_c,
        face_image=fimg_c,
        allow_uncalibrated_schematic=True,
        vertex_quantities={
            "z-height": {
                "values": vp_c[None, :, 2],
                "meaning": "Out-of-plane sheet displacement z (reduced)",
                "unit": "1",
            },
            "crest-mask": {
                "values": per_cat,
                "meaning": "Positive-z crest indicator",
                "role": "categorical",
                "categories": ["trough", "crest"],
            },
        },
    )
    assert V.check(per_dir)["problems"] == []
    per_view = json.loads((per_dir / "runs" / "membrane-0" / "view.json").read_text("utf-8"))
    assert per_view["representations"][0]["origin"]["kind"] == "illustrative"
    assert per_view["detail"]["rendering_representation"][0]["context_only"] is True
    per_ev = json.loads((per_dir / "runs" / "membrane-0" / "evidence.json").read_text("utf-8"))
    assert per_ev["unit_calibration"]["calibrated"] is False
    src_idx = json.loads((per_dir / "runs" / "membrane-0" / "source_arrays.json").read_text())
    assert src_idx["arrays"]["crest-mask-value-s0"]["dtype"] == "uint8"
    blob = (per_dir / "runs" / "membrane-0" / "data" / "arrays.bin").read_bytes()

    def _read_src(entry):
        src = entry["chunks"][0]["source"]
        off, nbytes = src["byte_offset"], src["byte_length"]
        return np.frombuffer(blob[off : off + nbytes], dtype=np.dtype(entry["dtype"])).reshape(
            entry["shape"]
        )

    arrs = {k: _read_src(entry) for k, entry in src_idx["arrays"].items()}
    fv_exp = arrs[next(k for k in arrs if "face_vertices" in k)].reshape(-1, 3)
    v_exp = arrs[next(k for k in arrs if "vertices" in k and "face" not in k)][0]
    e_lens = np.concatenate(
        (
            np.linalg.norm(v_exp[fv_exp[:, 1]] - v_exp[fv_exp[:, 0]], axis=1),
            np.linalg.norm(v_exp[fv_exp[:, 2]] - v_exp[fv_exp[:, 1]], axis=1),
            np.linalg.norm(v_exp[fv_exp[:, 0]] - v_exp[fv_exp[:, 2]], axis=1),
        )
    )
    assert float(np.max(e_lens)) < 1.15 and v_exp.shape[0] > vp_c.shape[0]
    # Shifted periodic vertex never appearing at (0, 0) emits zero orphan vertices (R2-B2).
    vp_sh = vp_c.copy()
    vp_sh[5, 0] -= 2.0 * per_c[0]
    fp_sh, fimg_sh = fp_c.copy(), fimg_c.copy()
    for fi in range(fp_sh.shape[0]):
        while fp_sh[fi, 0] == 5:
            fp_sh[fi] = np.roll(fp_sh[fi], -1)
            fimg_sh[fi] = np.roll(fimg_sh[fi], -1, axis=0)
            fimg_sh[fi] = fimg_sh[fi] - fimg_sh[fi, 0:1, :]
        for k in range(3):
            if fp_sh[fi, k] == 5:
                fimg_sh[fi, k, 0] += 2
    sh_dir = tmp_path / "periodic-shifted-replay-pkg"
    membrane_replay.export_membrane_replay(
        sh_dir,
        times=np.array([0.0]),
        positions=vp_sh[None, :, :],
        faces=fp_sh,
        periods=per_c,
        face_image=fimg_sh,
        allow_uncalibrated_schematic=True,
        vertex_quantities={"z-height": {"values": vp_sh[None, :, 2], "meaning": "z", "unit": "1"}},
    )
    assert V.check(sh_dir)["problems"] == []
    with pytest.raises(rec.RecordingRefused, match="integer dtype"):
        membrane_replay.export_membrane_replay(
            tmp_path / "bad-faces",
            times=np.array([0.0]),
            positions=vp_c,
            faces=fp_c.astype(float),
            allow_uncalibrated_schematic=True,
        )
