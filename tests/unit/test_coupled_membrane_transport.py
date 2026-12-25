"""Unit tests for cells.model.coupled_membrane_transport@1 and pure-host Spatial Replay v2 export.

D224 cost note: Tier-2 suite (~77 s cold single-core taskset via scripts/test_tiers.py measure,
below Tier 2's 90 s cap; ~26-30 s unpinned on CPU) sharing ONE 16-step XLA rollout compilation
across every runner.run call (V=48, F=96, E=144, S=2, M=2, n_steps=16) and ONE _coupled_forces_jit
compilation at PAD_V=48 across variational FD forces, 4-vertex obtuse tetrahedron + 12-config
icosahedron/adversarial full-matrix Hessian bound audits (mirroring
test_triangulated_membrane_mechanics.py; full 70-config exact jax.hessian audit lives in
validation/membrane/coupled_membrane_benchmarks.py), and observe_history. Covers:
- variational coupled forces (osmotic Pi_bulk + 2-D surface pressure pi_v + Helfrich) vs finite
  differences, NaN-free smoothness at exact n == 0, translation invariance, and NumPy == JAX
  transport parity (including empty-surface adsorption and empty-bulk desorption);
- exact jax.hessian Loewner coupled stiffness bound verification across smooth, stretched, oblate
  blend+obtuse, folded dimpled, heterogeneous friction, and adversarial hill-climber geometries
  (0 breaches), plus exact zero-inventory reduction rho_coupled == rho_mech;
- closed-form spherical vesicle coupled equilibrium (brentq), independent SciPy Radau transient
  coupled trajectory agreement, and 0-ULP padding invariance;
- scheduled mechanical control work, exact F + D_mech + H_chem - W_ctrl = F0 closure, Knuth TwoSum
  material & moiety conservation, friction-weighted momentum conservation, discrete Gauss-Bonnet,
  periodic planar undulation + lateral diffusion O(dt^2) Strang convergence, Euler & RK4 solvers,
  and bitwise checkpoint/restart snapshot parity;
- fail-closed parse & runtime refusals (GPU, pinched vertex, initial & mid-step non-Delaunay
  negative cotangent edge, folded normal below NORMAL_CONDITION_FLOOR = 1e-8, misspelled/missing
  species key, irreversible one-sided binding, bulkless planar misuse, oversized dt * rho_coupled,
  oversized h * L_max, subnormals, tampered ledgers);
- pure-host zero-JAX isolation and checked Spatial Replay v2 @3 export (sheet_geometry@1 +
  surface_quantity@1 + entity_quantity@1 + periodic seam unwrapping + integer categorical tracks +
  Node visualizer/src/spatial/package.js verification).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.execution.grid import EventGrid
from cells.execution.runner import branch_checkpoint, run, validate_checkpoint
from cells.execution.state import initialise
from cells.laws.mechanics import coupled_membrane_surface as cms
from cells.laws.mechanics import membrane_surface as ms
from cells.models import coupled_membrane_transport as cmt
from cells.records import coupled_membrane_replay
from cells.records import spatial_replay as rec
from cells.records import spatial_replay_validate as V
from cells.records.io import load_snapshot, write_run, write_snapshot
from validation.membrane import coupled_membrane_benchmarks as cmb
from validation.membrane import helfrich_benchmarks as hb

jax.config.update("jax_enable_x64", True)

PAD_V, PAD_F, PAD_E = 48, 96, 144
N_WIN = 16
_TR_JIT = jax.jit(cms.transport_half_step)


def _run_windows(
    make_def, dt_val: float, n_windows: int, *, record_windows: set[int] | None = None
):
    """Execute n_windows * N_WIN steps via runner.run using the single shared N_WIN compile."""
    ckpt = None
    last_res = None
    recorded: list[tuple[float, object]] = []
    agg_diag: dict[str, float] = {}
    for w in range(1, n_windows + 1):
        t_end = w * N_WIN * dt_val
        obs_t = [0.0, t_end]
        spec_w = parse_spec(make_def(dt_val, t_end, obs_t))
        res_w = run(spec_w, ckpt)
        if w == 1:
            recorded.append((0.0, (res_w.observations, 0)))
        if record_windows is None or w in record_windows:
            recorded.append((t_end, (res_w.observations, -1)))
        for k, val in res_w.diagnostics.items():
            if isinstance(val, (int, float)):
                if k.startswith("min_"):
                    agg_diag[k] = min(agg_diag[k], float(val)) if k in agg_diag else float(val)
                else:
                    agg_diag[k] = max(agg_diag[k], float(val)) if k in agg_diag else float(val)
        ckpt = res_w.final
        last_res = res_w
    return last_res, recorded, agg_diag


def _stack_observations(recorded: list[tuple[float, object]]) -> cmt.Observations:
    """Stack selected observation rows from chained windows into one Observations object."""
    first_obs = recorded[0][1][0]
    kwargs = {}
    for fld in first_obs.__dataclass_fields__:
        val0 = getattr(first_obs, fld)
        if isinstance(val0, np.ndarray):
            kwargs[fld] = np.stack([getattr(obs, fld)[idx] for _, (obs, idx) in recorded], axis=0)
        else:
            kwargs[fld] = val0
    return cmt.Observations(**kwargs)


def _count_edges(faces: np.ndarray, face_image: np.ndarray | None = None) -> int:
    nf = faces.shape[0]
    fimg = (
        np.zeros((nf, 3, 2), dtype=np.int64)
        if face_image is None
        else np.asarray(face_image, dtype=np.int64)
    )
    keys = set()
    for fi in range(nf):
        vs = faces[fi]
        imgs = fimg[fi]
        for k in range(3):
            a, b = int(vs[k]), int(vs[(k + 1) % 3])
            dx = int(imgs[(k + 1) % 3, 0] - imgs[k, 0])
            dy = int(imgs[(k + 1) % 3, 1] - imgs[k, 1])
            keys.add((a, b, dx, dy) if (a, 0, 0) < (b, dx, dy) else (b, a, -dx, -dy))
    return len(keys)


def _padded_def(verts: np.ndarray, faces: np.ndarray, **kw):
    nv, nf = verts.shape[0], faces.shape[0]
    ne = _count_edges(faces, kw.get("face_image"))
    return cmb.build_definition(
        verts,
        faces,
        extra_vertex_pad=PAD_V - nv,
        extra_face_pad=PAD_F - nf,
        extra_edge_pad=PAD_E - ne,
        **kw,
    )


def _two_species(*, has_bulk: bool = True):
    return [
        {
            "id": "A",
            "k_on_um_per_s": 0.4 if has_bulk else 0.0,
            "k_off_per_s": 0.2 if has_bulk else 0.0,
            "lateral_diffusivity_um2_per_s": 0.15,
            "initial_bulk_amount_fmol": 1.6 if has_bulk else 0.0,
            "moieties": {"M": 1, "N": 1},
        },
        {
            "id": "B",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.1,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 2, "N": 1},
        },
    ]


@pytest.fixture(scope="module")
def _sphere_run():
    """Shared 160-step (10x16) coupled sphere trajectory reused by equilibrium/IVP and replay."""
    r0 = 0.88
    n_b0, n_s0 = 1.6, 0.4
    kappa, kbar, c0 = 0.008, 0.0, 0.4
    k_a, a0 = 1.2, 4.0 * math.pi
    k_v, v0, dp = 0.6, (4.0 / 3.0) * math.pi, 0.0
    k_on, k_off, d_lat = 1.0, 0.5, 0.05
    eta_surf = 1.5
    gamma_cont = eta_surf * (4.0 * math.pi * r0 * r0)

    v, f = hb.icosphere(1, r0)
    va0 = cmb._sphere_dual_areas(v, f)
    eta_v = gamma_cont * (va0 / np.sum(va0))
    surf0_v = n_s0 * (va0 / np.sum(va0))
    sp = [
        {
            "id": "S",
            "k_on_um_per_s": k_on,
            "k_off_per_s": k_off,
            "lateral_diffusivity_um2_per_s": d_lat,
            "initial_bulk_amount_fmol": n_b0,
            "moieties": {"M": 1, "N": 1},
        },
        {
            "id": "I",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 1, "N": 1},
        },
    ]

    def _make_sphere_def(dt_val, t_end, obs_t):
        return _padded_def(
            v,
            f,
            species=sp,
            initial_surface_amounts={"S": surf0_v, "I": 0.0},
            kappa=kappa,
            kappa_bar=kbar,
            c0=c0,
            friction=eta_v,
            area_modulus=k_a,
            preferred_area=a0,
            volume_modulus=k_v,
            preferred_volume=v0,
            pressure_difference=dp,
            dt=dt_val,
            end_time=t_end,
            observation_times=obs_t,
            solver="rk4",
            jit=True,
        )

    _, recorded, agg_diag = _run_windows(
        _make_sphere_def, 1.0 / 64.0, 10, record_windows={1, 2, 4, 10}
    )
    obs = _stack_observations(recorded)
    return dict(
        obs=obs,
        diagnostics=agg_diag,
        v=v,
        f=f,
        sp=sp,
        surf0_v=surf0_v,
        eta_v=eta_v,
        obs_times=obs.times,
        params=dict(
            r0=r0,
            n_b0=n_b0,
            n_s0=n_s0,
            gamma_cont=gamma_cont,
            kappa=kappa,
            kbar=kbar,
            c0=c0,
            k_a=k_a,
            a0=a0,
            k_v=k_v,
            v0=v0,
            dp=dp,
            k_on=k_on,
            k_off=k_off,
        ),
    )


def test_variational_forces_transport_parity_and_exact_hessian_bound():
    v, f = hb.icosphere(1, 1.0)
    nv = v.shape[0]
    rng = np.random.default_rng(7)
    v_def = v * np.array([1.08, 0.96, 1.04])
    surf_a = rng.uniform(0.0, 0.08, size=nv)
    surf_a[:5] = 0.0  # Exact zero entries verify NaN-free jax.grad.
    surf_b = np.zeros(nv, dtype=np.float64)
    defn = _padded_def(
        v_def,
        f,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": surf_a, "B": surf_b},
        kappa=0.04,
        kappa_bar=-0.01,
        c0=0.3,
        friction=np.geomspace(0.2, 2.0, nv),
        area_modulus=0.8,
        volume_modulus=0.4,
        pressure_difference=0.05,
        dt=1e-3,
        end_time=4e-3,
        observation_times=[0.0, 4e-3],
    )
    spec = parse_spec(defn)
    st, lay = cmt.initial_values(spec)
    ctopo = cmt.coupled_topology(lay)
    mech = cmt.mechanics(st)
    rt = cms.R_PJ_PER_FMOL_K * float(lay.temperature_K[0])

    # 1. Exact jax.grad forces vs central finite differences & zero-inventory smoothness.
    n_b_tot = float(np.sum(lay.initial_bulk_amount))
    n_s_tot = np.sum(lay.initial_surface_amount, axis=0)
    ctopo_j = jax.tree.map(jnp.asarray, ctopo)
    mech_j = jax.tree.map(jnp.asarray, mech)
    rt_j = jnp.float64(rt)
    forces_jit = cmt._coupled_forces_jit
    f_ad = np.asarray(
        forces_jit(
            jnp.asarray(st.position),
            ctopo_j,
            mech_j,
            jnp.float64(n_b_tot),
            jnp.asarray(n_s_tot),
            rt_j,
        )
    )
    assert np.all(np.isfinite(f_ad))
    assert np.all(f_ad[nv:] == 0.0)
    np.testing.assert_allclose(np.sum(f_ad[:nv], axis=0), 0.0, atol=1e-13)

    eps = 1e-7
    for vi in (0, 7, 25):
        for axis in range(3):
            p_plus = st.position.copy()
            p_minus = st.position.copy()
            p_plus[vi, axis] += eps
            p_minus[vi, axis] -= eps
            e_plus = float(
                cms.coupled_position_potential(p_plus, ctopo, mech, n_b_tot, n_s_tot, rt, xp=np)
            )
            e_minus = float(
                cms.coupled_position_potential(p_minus, ctopo, mech, n_b_tot, n_s_tot, rt, xp=np)
            )
            fd = -(e_plus - e_minus) / (2.0 * eps)
            assert math.isclose(f_ad[vi, axis], fd, rel_tol=1e-7, abs_tol=1e-9)

    # Zero-inventory smoothness: N_bulk = 0, N_surf = 0 gives zero NaNs & rho_coupled == rho_mech.
    f_zero = np.asarray(
        forces_jit(
            jnp.asarray(st.position), ctopo_j, mech_j, jnp.float64(0.0), jnp.zeros(PAD_V), rt_j
        )
    )
    assert np.all(np.isfinite(f_zero))
    g0 = ms.geometry(st.position, ctopo.base, xp=np)
    rho_mech = float(ms.step_rate_bound_from_geometry(g0, ctopo.base, mech, lay.friction, xp=np))
    rho_zero = float(
        cms.coupled_step_rate_bound_from_geometry(
            g0, ctopo, mech, lay.friction, 0.0, np.zeros(PAD_V), rt, xp=np
        )
    )
    assert rho_zero == rho_mech

    # 2. NumPy vs JAX parity on transport_half_step (empty-surface & empty-bulk limits).
    _, w0 = cms.coupled_domain_valid_from_geometry(
        g0, st.position, ctopo, lay.length_floor[0], lay.angle_floor[0], xp=np
    )
    sp_p = cmt.species_parameters(lay)
    tr_jit = _TR_JIT
    sp_j = jax.tree.map(jnp.asarray, sp_p)
    for init_b_case, init_s_case in (
        (np.array([1.5, 0.0]), np.zeros((2, PAD_V))),
        (
            np.array([0.0, 0.0]),
            np.where(lay.vertex_active[None, :], np.array([[0.02], [0.01]]), 0.0),
        ),
    ):
        tr_np = cms.transport_half_step(
            np.zeros(2),
            np.zeros((2, PAD_V)),
            init_b_case,
            init_s_case,
            g0.volume,
            g0.vertex_area,
            w0,
            0.01,
            ctopo,
            sp_p,
            xp=np,
        )
        tr_jax = tr_jit(
            jnp.zeros(2),
            jnp.zeros((2, PAD_V)),
            jnp.asarray(init_b_case),
            jnp.asarray(init_s_case),
            jnp.asarray(g0.volume),
            jnp.asarray(g0.vertex_area),
            jnp.asarray(w0),
            jnp.float64(0.01),
            ctopo_j,
            sp_j,
        )
        assert bool(tr_np.valid) and bool(tr_jax.valid)
        np.testing.assert_allclose(
            tr_np.dn_bulk, np.asarray(tr_jax.dn_bulk), rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            tr_np.dn_surf, np.asarray(tr_jax.dn_surf), rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            tr_np.heat_pJ, np.asarray(tr_jax.heat_pJ), rtol=1e-13, atol=1e-15
        )
        assert float(tr_np.heat_pJ[0]) > 0.0

    # 3. Full-matrix coupled stiffness bound audit (0 breaches), reusing already-compiled
    #    cmt._coupled_forces_jit at shared PAD_V=48 (zero extra XLA compile, mirroring
    #    test_triangulated_membrane_mechanics.py; exact jax.hessian audit also runs in
    #    validation/membrane/coupled_membrane_benchmarks.py):
    #    (a) obtuse/high-aspect 4-vertex tetrahedron (12x12 full Hessian) in coupled, pure-surface,
    #        and pure-osmotic regimes;
    #    (b) 12-vertex icosahedron (36x36 full Hessian) across smooth, extreme prolate, oblate
    #        blend+obtuse, folded dimpled, pure chemical, heterogeneous friction, & 5-step
    #        adversarial hill-climber geometries (full 40-step hill-climber is in Benchmark 4).
    def _eval_full_hessian_ratio(
        ctopo_np,
        ctopo_jax,
        mech_np,
        mech_jax,
        pos_act,
        eta_act,
        nb_val,
        ns_act,
        mech_override=None,
    ):
        nv_loc = pos_act.shape[0]
        pos_p = np.zeros((PAD_V, 3), dtype=np.float64)
        pos_p[:nv_loc] = pos_act
        eta_p = np.ones(PAD_V, dtype=np.float64)
        eta_p[:nv_loc] = eta_act
        ns_p = np.zeros(PAD_V, dtype=np.float64)
        ns_p[:nv_loc] = ns_act
        m_np = mech_np if mech_override is None else mech_override
        m_use = mech_jax if mech_override is None else jax.tree.map(jnp.asarray, mech_override)
        g_loc = ms.geometry(pos_p, ctopo_np.base, xp=np)
        rho = float(
            cms.coupled_step_rate_bound_from_geometry(
                g_loc, ctopo_np, m_np, eta_p, nb_val, ns_p, rt, xp=np
            )
        )
        dof = 3 * nv_loc
        H_act = np.empty((dof, dof), dtype=np.float64)
        eps_c = 1e-6
        nb_j, ns_j = jnp.float64(nb_val), jnp.asarray(ns_p)
        for col in range(dof):
            vi, ax = divmod(col, 3)
            p_p, p_m = pos_p.copy(), pos_p.copy()
            p_p[vi, ax] += eps_c
            p_m[vi, ax] -= eps_c
            fp = np.asarray(
                forces_jit(jnp.asarray(p_p), ctopo_jax, m_use, nb_j, ns_j, rt_j)
            )[:nv_loc]
            fm = np.asarray(
                forces_jit(jnp.asarray(p_m), ctopo_jax, m_use, nb_j, ns_j, rt_j)
            )[:nv_loc]
            H_act[:, col] = -(fp - fm).ravel() / (2.0 * eps_c)
        inv_s = 1.0 / np.sqrt(np.repeat(eta_act, 3))
        H_eta = (inv_s[:, None] * H_act) * inv_s[None, :]
        H_eta = 0.5 * (H_eta + H_eta.T)
        spec_norm = float(np.max(np.abs(np.linalg.eigvalsh(H_eta))))
        assert spec_norm <= rho * (1.0 + 1e-10), (spec_norm, rho)
        return spec_norm / rho if rho > 0.0 else 0.0

    zero_mech = ms.Mechanics(
        bending_modulus=np.zeros(PAD_V),
        gaussian_modulus=np.zeros(PAD_V),
        spontaneous_curvature=np.zeros(PAD_V),
        area_modulus=np.zeros(1),
        preferred_area=np.ones(1),
        volume_modulus=np.zeros(1),
        preferred_volume=np.ones(1),
        pressure_difference=np.zeros(1),
    )

    tet_ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, math.sqrt(3.0) / 2.0, 0.0],
            [0.5, math.sqrt(3.0) / 6.0, math.sqrt(2.0 / 3.0)],
        ]
    )
    tet_obt = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 0.9, 0.0], [0.3, 0.3, 1.2]])
    tet_f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    def_tet = _padded_def(
        tet_ref,
        tet_f,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": 0.05, "B": 0.0},
        kappa=0.05,
        kappa_bar=-0.01,
        c0=0.4,
        friction=np.array([0.1, 0.5, 2.0, 5.0]),
        area_modulus=0.8,
        volume_modulus=0.4,
        angle_floor=1e-4,
        dt=1e-4,
        end_time=4e-4,
        observation_times=[0.0, 4e-4],
    )
    st_t, lay_t = cmt.initial_values(parse_spec(def_tet))
    ctopo_t = cmt.coupled_topology(lay_t)
    ctopo_tj = jax.tree.map(jnp.asarray, ctopo_t)
    mech_t = cmt.mechanics(st_t)
    mech_tj = jax.tree.map(jnp.asarray, mech_t)
    eta_t = lay_t.friction[:4]
    for pos_t, m_ovr, nb_t, ns_t in (
        (tet_ref, None, 3.0, np.array([0.0, 0.2, 0.5, 1.0])),
        (tet_obt, None, 3.0, np.array([0.1, 0.2, 0.5, 1.0])),
        (tet_obt * np.array([1.0, 1.0, 2.0]), zero_mech, 8.0, np.array([0.1, 0.4, 0.0, 0.8])),
        (tet_obt * np.array([1.0, 1.0, 0.4]), zero_mech, 0.0, np.array([0.5, 0.2, 0.9, 0.3])),
    ):
        _eval_full_hessian_ratio(
            ctopo_t, ctopo_tj, mech_t, mech_tj, pos_t, eta_t, nb_t, ns_t, m_ovr
        )

    v0_h, f0_h = hb.icosphere(0, 1.0)
    nv_h = v0_h.shape[0]
    def_h = _padded_def(
        v0_h,
        f0_h,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": 0.02, "B": 0.0},
        kappa=0.04,
        kappa_bar=-0.01,
        c0=0.3,
        friction=np.geomspace(0.2, 2.0, nv_h),
        area_modulus=0.8,
        volume_modulus=0.4,
        pressure_difference=0.05,
        dt=1e-3,
        end_time=4e-3,
        observation_times=[0.0, 4e-3],
    )
    st_h, lay_h = cmt.initial_values(parse_spec(def_h))
    ctopo_h = cmt.coupled_topology(lay_h)
    ctopo_hj = jax.tree.map(jnp.asarray, ctopo_h)
    mech_h = cmt.mechanics(st_h)
    mech_hj = jax.tree.map(jnp.asarray, mech_h)

    def _check_hess(pos_act, eta_act, nb_val, ns_act, mech_override=None):
        return _eval_full_hessian_ratio(
            ctopo_h, ctopo_hj, mech_h, mech_hj, pos_act, eta_act, nb_val, ns_act, mech_override
        )
    v_dimple = v0_h.copy()
    v_dimple[0] = 0.05 * v0_h[0]
    ratios = [
        _check_hess(
            v0_h * np.array([1.08, 0.96, 1.04]),
            np.geomspace(0.05, 5.0, nv_h),
            5.0,
            rng.uniform(0.0, 1.0, nv_h),
        ),
        _check_hess(
            v0_h * np.array([1.0, 1.0, 2.0]),
            np.geomspace(0.1, 10.0, nv_h),
            10.0,
            rng.uniform(0.0, 0.5, nv_h),
            zero_mech,
        ),
        _check_hess(
            v0_h * np.array([1.0, 1.0, 0.45]),
            np.geomspace(0.1, 2.0, nv_h),
            2.0,
            rng.uniform(0.05, 0.5, nv_h),
        ),
        _check_hess(
            v_dimple, np.geomspace(0.1, 3.0, nv_h), 3.0, rng.uniform(0.05, 1.0, nv_h)
        ),
        _check_hess(
            v0_h * np.array([1.2, 0.9, 1.1]),
            np.geomspace(0.02, 2.0, nv_h),
            0.0,
            rng.uniform(0.0, 2.0, nv_h),
            zero_mech,
        ),
        _check_hess(
            v0_h * np.array([1.3, 0.85, 1.0]),
            np.geomspace(0.05, 5.0, nv_h),
            20.0,
            np.zeros(nv_h),
            zero_mech,
        ),
    ]
    cur_pos = v0_h.copy()
    cur_eta = np.geomspace(0.05, 5.0, nv_h)
    cur_ns = rng.uniform(0.05, 1.5, nv_h)
    cur_r = _check_hess(cur_pos, cur_eta, 4.0, cur_ns)
    ratios.append(cur_r)
    for _ in range(5):
        cand_pos = cur_pos + rng.normal(0.0, 0.04, size=cur_pos.shape)
        cand_eta = np.clip(cur_eta * np.exp(rng.normal(0.0, 0.25, size=nv_h)), 0.02, 50.0)
        cand_ns = np.clip(cur_ns * np.exp(rng.normal(0.0, 0.3, size=nv_h)), 0.0, 10.0)
        pos_chk = np.zeros((PAD_V, 3), dtype=np.float64)
        pos_chk[:nv_h] = cand_pos
        if not bool(ms.domain_valid(pos_chk, ctopo_h.base, 1e-5, 1e-4, xp=np)):
            continue
        r = _check_hess(cand_pos, cand_eta, 4.0, cand_ns)
        ratios.append(r)
        if r > cur_r:
            cur_pos, cur_eta, cur_ns, cur_r = cand_pos, cand_eta, cand_ns, r
    assert max(ratios) < 1.0


def test_sphere_equilibrium_scipy_transient_and_padding_invariance(_sphere_run):
    obs = _sphere_run["obs"]
    diag = _sphere_run["diagnostics"]
    v, f = _sphere_run["v"], _sphere_run["f"]
    nv = v.shape[0]
    p = _sphere_run["params"]

    ref_ivp = cmb.solve_sphere_coupled_ivp(
        _sphere_run["obs_times"],
        r0=p["r0"],
        n_bulk0=p["n_b0"],
        n_surf0=p["n_s0"],
        gamma_radial=p["gamma_cont"],
        kappa=p["kappa"],
        kappa_bar=p["kbar"],
        c0=p["c0"],
        k_a=p["k_a"],
        a0=p["a0"],
        k_v=p["k_v"],
        v0=p["v0"],
        dp=p["dp"],
        k_on=p["k_on"],
        k_off=p["k_off"],
    )
    eq = cmb.solve_sphere_coupled_equilibrium(
        n_total=p["n_b0"] + p["n_s0"],
        kappa=p["kappa"],
        kappa_bar=p["kbar"],
        c0=p["c0"],
        k_a=p["k_a"],
        a0=p["a0"],
        k_v=p["k_v"],
        v0=p["v0"],
        dp=p["dp"],
        k_on=p["k_on"],
        k_off=p["k_off"],
    )

    r_sim = np.mean(np.linalg.norm(obs.position[:, :nv], axis=2), axis=1)
    nb_sim = obs.bulk_amount[:, 0]
    ns_sim = np.sum(obs.surface_amount[:, 0, :nv], axis=1)
    assert float(np.max(np.abs(r_sim - ref_ivp["radius_um"]) / ref_ivp["radius_um"])) < 0.05
    assert float(np.max(np.abs(nb_sim - ref_ivp["n_bulk_fmol"]) / ref_ivp["n_bulk_fmol"])) < 0.04
    assert float(np.max(np.abs(ns_sim - ref_ivp["n_surf_fmol"]) / ref_ivp["n_surf_fmol"])) < 0.03
    assert abs(float(r_sim[-1]) - eq["radius_um"]) / eq["radius_um"] < 0.05
    assert (
        abs(float(obs.bulk_concentration[-1, 0]) - eq["c_bulk_fmol_per_um3"])
        / eq["c_bulk_fmol_per_um3"]
        < 0.03
    )
    assert (
        abs(float(np.mean(obs.surface_density[-1, 0, :nv])) - eq["sigma_fmol_per_um2"])
        / eq["sigma_fmol_per_um2"]
        < 0.03
    )
    assert np.all(np.diff(obs.total_free_energy) <= 1e-12)
    assert diag["max_energy_balance_allowance_used"] < 0.01
    assert diag["max_material_residual_fmol"] < 1e-13
    assert diag["max_moiety_residual_fmol"] < 1e-13
    assert diag["max_momentum_drift_um"] < 1e-12
    assert diag["max_gauss_bonnet_error"] < 1e-12
    assert diag["min_cotangent_weight"] > 0.0

    # Padding invariance across (PAD_V, PAD_F, PAD_E) vs (+4, +8, +12): exact 0-ULP on geometry,
    # edge weights, chemical free energy, stiffness bound, & transport half-step; machine-precision
    # invariance (plus exact 0.0 on padded slots) on JAX coupled_forces.
    def_pad_a = _padded_def(
        v,
        f,
        species=_sphere_run["sp"],
        initial_surface_amounts={"S": _sphere_run["surf0_v"], "I": 0.0},
        kappa=p["kappa"],
        friction=_sphere_run["eta_v"],
        area_modulus=p["k_a"],
        volume_modulus=p["k_v"],
        dt=1.0 / 256.0,
        end_time=4.0 / 256.0,
        observation_times=[0.0, 4.0 / 256.0],
    )
    def_pad_b = copy.deepcopy(def_pad_a)
    def_pad_b["execution"]["vertex_capacity"] += 4
    def_pad_b["execution"]["capacity"] += 8
    def_pad_b["execution"]["edge_capacity"] += 12
    sa, la = cmt.initial_values(parse_spec(def_pad_a))
    sb, lb = cmt.initial_values(parse_spec(def_pad_b))
    ta, tb = cmt.coupled_topology(la), cmt.coupled_topology(lb)
    ma, mb = cmt.mechanics(sa), cmt.mechanics(sb)
    ga, gb = ms.geometry(sa.position, ta.base, xp=np), ms.geometry(sb.position, tb.base, xp=np)
    np.testing.assert_array_equal(ga.vertex_area[:nv], gb.vertex_area[:nv])
    np.testing.assert_array_equal(ga.vertex_area[nv:], 0.0)
    assert float(ga.volume) == float(gb.volume)
    _, wa = cms.coupled_domain_valid_from_geometry(
        ga, sa.position, ta, la.length_floor[0], la.angle_floor[0], xp=np
    )
    _, wb = cms.coupled_domain_valid_from_geometry(
        gb, sb.position, tb, lb.length_floor[0], lb.angle_floor[0], xp=np
    )
    ne_act = int(np.sum(la.edge_active))
    np.testing.assert_array_equal(wa[:ne_act], wb[:ne_act])
    np.testing.assert_array_equal(wa[ne_act:], 0.0)
    tra = cms.transport_half_step(
        sa.bulk_increment,
        sa.surface_increment,
        la.initial_bulk_amount,
        la.initial_surface_amount,
        ga.volume,
        ga.vertex_area,
        wa,
        1.0 / 512.0,
        ta,
        cmt.species_parameters(la),
        xp=np,
    )
    trb = cms.transport_half_step(
        sb.bulk_increment,
        sb.surface_increment,
        lb.initial_bulk_amount,
        lb.initial_surface_amount,
        gb.volume,
        gb.vertex_area,
        wb,
        1.0 / 512.0,
        tb,
        cmt.species_parameters(lb),
        xp=np,
    )
    np.testing.assert_array_equal(tra.dn_bulk, trb.dn_bulk)
    np.testing.assert_array_equal(tra.dn_surf[:, :nv], trb.dn_surf[:, :nv])
    np.testing.assert_array_equal(tra.dn_surf[:, nv:], 0.0)
    np.testing.assert_array_equal(tra.heat_pJ, trb.heat_pJ)
    rt_val = cms.R_PJ_PER_FMOL_K * float(la.temperature_K[0])
    nb_tot = float(np.sum(la.initial_bulk_amount))
    ns_a = np.sum(la.initial_surface_amount, axis=0)
    ns_b = np.sum(lb.initial_surface_amount, axis=0)
    rho_a = float(
        cms.coupled_step_rate_bound_from_geometry(
            ga, ta, ma, la.friction, nb_tot, ns_a, rt_val, xp=np
        )
    )
    rho_b = float(
        cms.coupled_step_rate_bound_from_geometry(
            gb, tb, mb, lb.friction, nb_tot, ns_b, rt_val, xp=np
        )
    )
    assert rho_a == rho_b
    f_a = np.asarray(
        cmt._coupled_forces_jit(
            jnp.asarray(sa.position),
            ta,
            ma,
            jnp.float64(nb_tot),
            jnp.asarray(ns_a),
            jnp.float64(rt_val),
        )
    )
    np.testing.assert_array_equal(f_a[nv:], 0.0)
    # Exact 0-ULP padding invariance on coupled position potential F_pos(x; n) (zero extra compile).
    pot_a = float(
        cms.coupled_position_potential(sa.position, ta, ma, nb_tot, ns_a, rt_val, xp=np)
    )
    pot_b = float(
        cms.coupled_position_potential(sb.position, tb, mb, nb_tot, ns_b, rt_val, xp=np)
    )
    assert pot_a == pot_b


def test_controls_planar_strang_convergence_euler_and_checkpoint_restart(tmp_path):
    # 1. Scheduled spontaneous-curvature + pressure control work + bitwise disk checkpoint/restart.
    # Every run() below uses N_WIN=16 steps, reusing the ONE shared XLA compile from _sphere_run!
    v, f = hb.icosphere(1, 1.0)
    nv = v.shape[0]
    dt = 1.0 / 256.0
    controls = [
        {"time": 0.0, "bending_modulus": {}, "gaussian_modulus": {}, "spontaneous_curvature": {}},
        {
            "time": 8 * dt,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {"v0": 1.2, "v1": -0.6},
            "pressure_difference": 0.15,
        },
    ]
    defn_half = _padded_def(
        v,
        f,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": np.linspace(0.0, 0.04, nv), "B": np.linspace(0.03, 0.01, nv)},
        kappa=0.02,
        friction=0.6,
        area_modulus=0.8,
        volume_modulus=0.4,
        dt=dt,
        end_time=N_WIN * dt,
        observation_times=[0.0, 8 * dt, N_WIN * dt],
        parameter_controls=controls,
        solver="rk4",
    )
    defn_full = copy.deepcopy(defn_half)
    defn_full["experiment"]["end_time"] = 2 * N_WIN * dt
    defn_full["experiment"]["observation_times"] = [0.0, 8 * dt, N_WIN * dt, 2 * N_WIN * dt]
    spec_half = parse_spec(defn_half)
    spec_full = parse_spec(defn_full)

    part1 = run(spec_half)
    assert math.isclose(float(part1.observations.pressure_difference[0, 0]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(part1.observations.pressure_difference[1, 0]), 0.15, abs_tol=1e-15)
    assert math.isclose(float(part1.observations.pressure_difference[2, 0]), 0.15, abs_tol=1e-15)
    assert math.isclose(
        float(part1.observations.total_control_work[1]),
        float(part1.observations.total_control_work[2]),
        rel_tol=1e-14,
        abs_tol=1e-15,
    )
    assert abs(float(part1.observations.total_control_work[-1])) > 1e-4
    assert part1.diagnostics["max_energy_balance_allowance_used"] < 1.0
    assert part1.diagnostics["max_material_residual_fmol"] < 1e-14
    assert part1.diagnostics["max_moiety_residual_fmol"] < 1e-14
    assert part1.diagnostics["max_momentum_drift_um"] < 1e-13

    # Disk snapshot at t = 16*dt -> load_snapshot -> bitwise-identical 16-step resume.
    snap_dir = tmp_path / "coupled-snap"
    write_snapshot(snap_dir, spec_full, part1.final)
    snap = load_snapshot(snap_dir)
    assert snap.spec.to_dict() == spec_full.to_dict()
    direct_cont = run(spec_full, part1.final)
    resumed = run(snap.spec, snap.checkpoint)
    assert resumed.diagnostics["max_energy_balance_allowance_used"] < 1.0
    for a, b in zip(direct_cont.final.state, resumed.final.state, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # 1b. Finding 6a regression: unsorted moiety dict keys ({"Z": 2, "A": 1}) canonicalize before
    #     layout/fingerprint assignment so snapshot write -> load -> continue succeeds and matches
    #     an uninterrupted run bitwise (shared PAD_V=48, S=2, M=2, N_WIN=16 -> 0 extra compiles!).
    sp_unsorted = [
        {
            "id": "S1",
            "k_on_um_per_s": 0.4,
            "k_off_per_s": 0.2,
            "lateral_diffusivity_um2_per_s": 0.05,
            "initial_bulk_amount_fmol": 0.5,
            "moieties": {"Z": 2, "A": 1},
        },
        {
            "id": "S2",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.05,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"Z": 1, "A": 3},
        },
    ]
    sp_sorted = copy.deepcopy(sp_unsorted)
    sp_sorted[0]["moieties"] = {"A": 1, "Z": 2}
    sp_sorted[1]["moieties"] = {"A": 3, "Z": 1}
    dt_m = 1e-3
    def_unsorted_16 = _padded_def(
        v,
        f,
        species=sp_unsorted,
        initial_surface_amounts={"S2": 0.02, "S1": 0.01},
        kappa=0.01,
        friction=1.0,
        area_modulus=0.2,
        volume_modulus=0.2,
        dt=dt_m,
        end_time=N_WIN * dt_m,
        observation_times=[0.0, 8 * dt_m, N_WIN * dt_m],
        parameter_controls=[
            {
                "time": 0.0,
                "bending_modulus": {"v3": 0.012, "v0": 0.008},
                "gaussian_modulus": {},
                "spontaneous_curvature": {},
            }
        ],
        solver="rk4",
        jit=True,
    )
    # Deliberately reverse dict key order in every vertex's initial_surface_amounts_fmol.
    for row in def_unsorted_16["model"]["vertices"]:
        row["initial_surface_amounts_fmol"] = {
            "S2": row["initial_surface_amounts_fmol"]["S2"],
            "S1": row["initial_surface_amounts_fmol"]["S1"],
        }
    def_unsorted_24 = copy.deepcopy(def_unsorted_16)
    def_unsorted_24["experiment"]["end_time"] = (N_WIN + 8) * dt_m
    def_unsorted_24["experiment"]["observation_times"] = [
        0.0,
        8 * dt_m,
        N_WIN * dt_m,
        (N_WIN + 8) * dt_m,
    ]
    def_sorted_16 = copy.deepcopy(def_unsorted_16)
    def_sorted_16["model"]["species"] = sp_sorted

    spec_u_16 = parse_spec(def_unsorted_16)
    spec_u_24 = parse_spec(def_unsorted_24)
    spec_s_16 = parse_spec(def_sorted_16)
    assert spec_u_16.fingerprint == spec_s_16.fingerprint
    assert spec_u_16.to_dict() == spec_s_16.to_dict()
    assert spec_u_16.model == spec_s_16.model
    _, lay_u = cmt.initial_values(spec_u_16)
    _, lay_s = cmt.initial_values(spec_s_16)
    np.testing.assert_array_equal(lay_u.moiety_matrix, lay_s.moiety_matrix)

    uninterrupted_u = run(spec_u_16)
    assert uninterrupted_u.observations.moiety_ids == ("A", "Z")
    ckpt_mid_u = uninterrupted_u.checkpoint_at(8 * dt_m)
    snap_u_dir = tmp_path / "unsorted-moiety-snap"
    write_snapshot(snap_u_dir, spec_u_24, ckpt_mid_u)
    snap_u = load_snapshot(snap_u_dir)
    resumed_u = run(snap_u.spec, snap_u.checkpoint)
    # Overlap at t = 16*dt (final of uninterrupted_u vs step +8 of resumed_u) matches bitwise!
    for a, b in zip(uninterrupted_u.final.state, resumed_u.history, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b)[8])
    np.testing.assert_array_equal(
        uninterrupted_u.observations.moiety_total[-1], resumed_u.observations.moiety_total[1]
    )

    # 1c. Finding 7 regression: scheduled pressure changes take effect AT the exact event time
    #     (0 -> 1 ms -> 2 ms -> 3 ms, across a checkpoint written right at the 1 ms jump, and at
    #     the final observation time), with exact energy ledger closure and zero double-counting.
    #     All runs below have N_WIN=16 steps at shared (PAD_V=48, S=2, M=2) -> 0 extra compiles!
    v_ico, f_ico = hb.icosphere(0, 1.0)
    sp_inert = [
        {
            "id": "A",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 1, "N": 1},
        },
        {
            "id": "B",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 2, "N": 1},
        },
    ]
    p_controls_16 = [
        {
            "time": 0.0,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "pressure_difference": 0.0,
        },
        {
            "time": 1e-3,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "pressure_difference": 0.2,
        },
        {
            "time": 2e-3,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "pressure_difference": 0.2,
        },
        {
            "time": 3e-3,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "pressure_difference": 0.5,
        },
        {
            "time": 16e-3,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "pressure_difference": 0.8,
        },
    ]
    def_p16 = _padded_def(
        v_ico,
        f_ico,
        species=sp_inert,
        initial_surface_amounts={"A": 0.0, "B": 0.0},
        kappa=0.0,
        area_modulus=0.0,
        volume_modulus=0.0,
        pressure_difference=0.0,
        dt=1e-3,
        end_time=N_WIN * 1e-3,
        observation_times=[0.0, 1e-3, 2e-3, 3e-3, 4e-3, N_WIN * 1e-3],
        parameter_controls=p_controls_16,
        solver="rk4",
        jit=True,
    )
    spec_p16 = parse_spec(def_p16)
    res_p16 = run(spec_p16)
    obs_p = res_p16.observations
    np.testing.assert_array_equal(
        obs_p.pressure_difference[:, 0], np.array([0.0, 0.2, 0.2, 0.5, 0.5, 0.8])
    )
    # Exact jump work at 1, 3, and final 16 ms; zero double-counting at 2 and 4 ms.
    w1_expected = -0.2 * float(obs_p.volume[1])
    w3_expected = w1_expected - 0.3 * float(obs_p.volume[3])
    w16_expected = w3_expected - 0.3 * float(obs_p.volume[5])
    assert float(obs_p.total_control_work[0]) == 0.0
    assert math.isclose(float(obs_p.total_control_work[1]), w1_expected, rel_tol=1e-14)
    assert math.isclose(
        float(obs_p.total_control_work[2]), float(obs_p.total_control_work[1]), rel_tol=1e-14
    )
    assert math.isclose(float(obs_p.total_control_work[3]), w3_expected, rel_tol=1e-14)
    assert math.isclose(
        float(obs_p.total_control_work[4]), float(obs_p.total_control_work[3]), rel_tol=1e-14
    )
    assert math.isclose(float(obs_p.total_control_work[5]), w16_expected, rel_tol=1e-14)
    assert float(obs_p.max_force[0]) == 0.0
    assert float(obs_p.max_force[1]) > 0.1
    assert float(obs_p.max_force[3]) > 2.4 * float(obs_p.max_force[2])
    assert float(obs_p.max_force[5]) > 1.5 * float(obs_p.max_force[4])
    assert np.all(
        np.abs(obs_p.energy_residual)
        <= obs_p.energy_allowance[:, 0] + 1e-12 * (1.0 + np.abs(obs_p.total_free_energy))
    )

    # Checkpoint written right at the 1 ms jump -> reload -> continue 16 steps (1 ms -> 17 ms):
    # observations at [1, 2, 3, 4, 16] ms match uninterrupted run bitwise with zero double-counting!
    def_p17 = copy.deepcopy(def_p16)
    def_p17["experiment"]["end_time"] = (N_WIN + 1) * 1e-3
    def_p17["experiment"]["observation_times"] = [
        0.0,
        1e-3,
        2e-3,
        3e-3,
        4e-3,
        N_WIN * 1e-3,
        (N_WIN + 1) * 1e-3,
    ]
    spec_p17 = parse_spec(def_p17)
    ckpt_1ms = res_p16.checkpoint_at(1e-3)
    snap_p_dir = tmp_path / "pressure-jump-1ms-snap"
    write_snapshot(snap_p_dir, spec_p17, ckpt_1ms)
    snap_p = load_snapshot(snap_p_dir)
    res_p17 = run(snap_p.spec, snap_p.checkpoint)
    for fld in (
        "pressure_difference",
        "control_work",
        "total_control_work",
        "mechanical_energy",
        "total_free_energy",
        "max_force",
        "position",
        "energy_residual",
    ):
        np.testing.assert_array_equal(
            getattr(obs_p, fld)[1:], getattr(res_p17.observations, fld)[:-1]
        )
    assert math.isclose(
        float(res_p17.observations.total_control_work[-1]),
        float(res_p17.observations.total_control_work[-2]),
        rel_tol=1e-14,
    )

    # Chained 0 -> 1 -> 2 -> 3 ms across 3x16-step windows (jump at 1 ms & final jump at 3 ms).
    p_controls_3 = p_controls_16[:4]
    dt_sub = 1e-3 / N_WIN
    def_w1 = _padded_def(
        v_ico,
        f_ico,
        species=sp_inert,
        initial_surface_amounts={"A": 0.0, "B": 0.0},
        kappa=0.0,
        area_modulus=0.0,
        volume_modulus=0.0,
        pressure_difference=0.0,
        dt=dt_sub,
        end_time=1e-3,
        observation_times=[0.0, 1e-3],
        parameter_controls=p_controls_3[:2],
        solver="rk4",
        jit=True,
    )
    def_w2 = copy.deepcopy(def_w1)
    def_w2["experiment"]["end_time"] = 2e-3
    def_w2["experiment"]["observation_times"] = [0.0, 1e-3, 2e-3]
    def_w2["experiment"]["parameter_controls"] = p_controls_3[:3]
    def_w3 = copy.deepcopy(def_w1)
    def_w3["experiment"]["end_time"] = 3e-3
    def_w3["experiment"]["observation_times"] = [0.0, 1e-3, 2e-3, 3e-3]
    def_w3["experiment"]["parameter_controls"] = p_controls_3
    w1_res = run(parse_spec(def_w1))
    assert math.isclose(float(w1_res.observations.pressure_difference[-1, 0]), 0.2, abs_tol=1e-15)
    assert float(w1_res.observations.max_force[-1]) > 0.1
    snap_w1_dir = tmp_path / "pressure-jump-w1-snap"
    write_snapshot(snap_w1_dir, parse_spec(def_w2), w1_res.final)
    snap_w1 = load_snapshot(snap_w1_dir)
    w2_res = run(snap_w1.spec, snap_w1.checkpoint)
    assert float(w2_res.observations.total_control_work[0]) == float(
        w1_res.observations.total_control_work[-1]
    )
    assert math.isclose(
        float(w2_res.observations.total_control_work[-1]),
        float(w2_res.observations.total_control_work[0]),
        rel_tol=1e-14,
    )
    w3_res = run(parse_spec(def_w3), w2_res.final)
    np.testing.assert_array_equal(
        w3_res.observations.pressure_difference[:, 0], np.array([0.2, 0.5])
    )
    assert math.isclose(
        float(w3_res.observations.total_control_work[-1])
        - float(w3_res.observations.total_control_work[0]),
        -0.3 * float(w3_res.observations.volume[-1]),
        rel_tol=1e-14,
    )
    assert float(w3_res.observations.max_force[-1]) > 2.4 * float(
        w3_res.observations.max_force[0]
    )
    assert np.all(
        np.abs(w3_res.observations.energy_residual)
        <= w3_res.observations.energy_allowance[:, 0]
        + 1e-12 * (1.0 + np.abs(w3_res.observations.total_free_energy))
    )

    # 2. Euler solver closure (16 steps: reuses exact same compiled kernel via fori_loop!).
    edef = copy.deepcopy(defn_half)
    edef["execution"]["solver"] = "euler"
    edef["execution"]["dt"] = 1.0 / 512.0
    edef["experiment"]["end_time"] = N_WIN / 512.0
    edef["experiment"]["observation_times"] = [0.0, N_WIN / 512.0]
    edef["experiment"]["parameter_controls"] = controls[:1]
    erun = run(parse_spec(edef))
    assert erun.diagnostics["max_energy_balance_allowance_used"] < 1.0
    assert erun.diagnostics["max_material_residual_fmol"] < 1e-14

    # 3. Periodic planar coupled undulation + multi-species lateral diffusion + O(dt^2) Strang
    # order via chained 16-step runner windows (1x16, 2x16, 4x16 = 7 cache-hit runs, 0 compiles!).
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(
        nx=6, ny=4, edge_length=1.0, amplitude=0.06, mode_x=1
    )
    nv_p = vp.shape[0]
    qx = 2.0 * math.pi / periods[0]
    a_patch = 0.5 * math.sqrt(3.0)
    sig_a = 0.05 * (1.0 + 0.5 * np.cos(qx * vp[:, 0]))
    sig_b = 0.04 * (1.0 - 0.4 * np.cos(qx * vp[:, 0]))

    def _make_planar(bulk_vol: float | None):
        def _builder(dt_val, t_end, obs_t):
            return _padded_def(
                vp,
                fp,
                species=_two_species(has_bulk=bulk_vol is not None),
                initial_surface_amounts={"A": sig_a * a_patch, "B": sig_b * a_patch},
                boundary_mode="periodic_planar",
                periods=periods,
                face_image=fimg,
                bulk_volume_um3=bulk_vol,
                kappa=0.03,
                friction=0.5,
                area_modulus=0.2,
                dt=dt_val,
                end_time=t_end,
                observation_times=obs_t,
                solver="rk4",
            )

        return _builder

    r_c, _, _ = _run_windows(_make_planar(40.0), 1.0 / 64.0, 1)
    r_m, _, _ = _run_windows(_make_planar(40.0), 1.0 / 128.0, 2)
    r_f, _, diag_f = _run_windows(_make_planar(40.0), 1.0 / 256.0, 4)
    # Exact Richardson self-convergence ratio for O(dt^2) Strang splitting: (h, h/2, h/4).
    pos_c, pos_m, pos_f = (
        r_c.observations.position[-1, :nv_p],
        r_m.observations.position[-1, :nv_p],
        r_f.observations.position[-1, :nv_p],
    )
    surf_c, surf_m, surf_f = (
        r_c.observations.surface_amount[-1, :, :nv_p],
        r_m.observations.surface_amount[-1, :, :nv_p],
        r_f.observations.surface_amount[-1, :, :nv_p],
    )
    assert (
        math.log2(float(np.linalg.norm(pos_c - pos_m)) / float(np.linalg.norm(pos_m - pos_f)))
        > 1.85
    )
    assert (
        math.log2(float(np.linalg.norm(surf_c - surf_m)) / float(np.linalg.norm(surf_m - surf_f)))
        > 1.85
    )
    assert diag_f["max_material_residual_fmol"] < 1e-14
    assert diag_f["max_moiety_residual_fmol"] < 1e-14
    assert diag_f["max_momentum_drift_um"] < 1e-13
    assert diag_f["max_gauss_bonnet_error"] < 1e-13
    assert diag_f["max_energy_balance_allowance_used"] < 1e-3

    # 4. Bulkless pure lateral + surface-pressure planar mode (16 steps, same compile!).
    r_nol, _, diag_nol = _run_windows(_make_planar(None), 1.0 / 64.0, 1)
    assert np.all(r_nol.observations.bulk_amount == 0.0)
    assert diag_nol["max_material_residual_fmol"] < 1e-14
    assert diag_nol["max_energy_balance_allowance_used"] < 1e-2

    # 5. Direct checked_step usability outside runner.run (raw NumPy stage tables from parameters).
    st0, lay0 = cmt.initial_values(spec_half)
    ctrl0 = cmt.Control(*(getattr(st0, k) for k in cmt.Control._fields))
    p_raw = cmt.parameters(spec_half, lay0)
    assert isinstance(p_raw.stage_factors, np.ndarray)
    jaxpr = jax.make_jaxpr(lambda s, c: cmt.checked_step(s, dt, c, p_raw, lay0.active))(st0, ctrl0)
    assert len(jaxpr.eqns) > 0


def test_fail_closed_refusals_and_planted_faults(tmp_path):
    v, f = hb.icosphere(1, 1.0)
    base = _padded_def(
        v,
        f,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": 0.01, "B": 0.01},
        dt=1e-3,
        end_time=4e-3,
        observation_times=[0.0, 4e-3],
    )

    # 1. GPU refused.
    gpu_def = copy.deepcopy(base)
    gpu_def["execution"]["backend"] = "gpu"
    with pytest.raises(ConfigError, match="CPU-only"):
        parse_spec(gpu_def)

    # 2. Pinched non-manifold vertex refused.
    v0_a, f0_a = hb.icosphere(0, 1.0)
    v0_b = v0_a.copy()
    v0_b[1:] += np.array([2.5, 0.0, 0.0])
    v_pinch = np.vstack((v0_a, v0_b[1:]))
    f0_b = np.where(f0_a == 0, 0, f0_a + (v0_a.shape[0] - 1))
    f_pinch = np.vstack((f0_a, f0_b))
    with pytest.raises(ConfigError, match="pinched vertex"):
        parse_spec(
            cmb.build_definition(
                v_pinch,
                f_pinch,
                species=_two_species(has_bulk=True),
                initial_surface_amounts={"A": 0.01, "B": 0.01},
            )
        )

    # 3. Initial non-Delaunay negative cotangent edge refused.
    with pytest.raises(ConfigError, match="Delaunay"):
        parse_spec(
            _padded_def(
                v * np.array([1.0, 1.0, 0.35]),
                f,
                species=_two_species(has_bulk=True),
                initial_surface_amounts={"A": 0.01, "B": 0.01},
                angle_floor=1e-4,
            )
        )

    # 4. Folded normal below NORMAL_CONDITION_FLOOR = 1e-8 refused.
    v_oct = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1e-10],
            [0.0, 0.0, -1e-10],
        ]
    )
    f_oct = np.array(
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]],
        dtype=np.int64,
    )
    with pytest.raises(ConfigError, match="outside the declared model domain"):
        parse_spec(
            cmb.build_definition(
                v_oct,
                f_oct,
                species=_two_species(has_bulk=True),
                initial_surface_amounts={"A": 0.01, "B": 0.01},
                angle_floor=1e-4,
            )
        )

    # 5. Mid-step non-Delaunay negative cotangent refusal (16 steps, reuses shared N_WIN compile!).
    lo_z, hi_z = 0.2, 0.9
    for _ in range(45):
        mid_z = 0.5 * (lo_z + hi_z)
        try:
            parse_spec(
                _padded_def(
                    v * np.array([1.0, 1.0, mid_z]),
                    f,
                    species=_two_species(has_bulk=True),
                    initial_surface_amounts={"A": 0.01, "B": 0.01},
                    angle_floor=1e-4,
                )
            )
            hi_z = mid_z
        except ConfigError:
            lo_z = mid_z
    eta_aniso = np.where(np.abs(v[:, 2]) > 0.4, 1.0, 100.0)
    mid_fail = _padded_def(
        v * np.array([1.0, 1.0, hi_z + 0.002]),
        f,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": 0.01, "B": 0.01},
        kappa=0.0,
        pressure_difference=-20.0,
        friction=eta_aniso,
        angle_floor=1e-4,
        dt=5e-4,
        end_time=N_WIN * 5e-4,
        observation_times=[0.0, N_WIN * 5e-4],
        jit=True,
    )
    with pytest.raises(NumericalError, match="domain failure"):
        run(parse_spec(mid_fail))

    # 6. One-sided irreversible binding (k_on > 0, k_off == 0) refused.
    irrev = copy.deepcopy(base)
    irrev["model"]["species"][0]["k_off_per_s"] = 0.0
    with pytest.raises(ConfigError, match="detailed-balance"):
        parse_spec(irrev)

    # 7. Unknown / misspelled and missing species keys in initial_surface_amounts_fmol refused.
    typo = copy.deepcopy(base)
    typo["model"]["vertices"][0]["initial_surface_amounts_fmol"] = {"A": 0.01, "B_typo": 0.01}
    with pytest.raises(ConfigError, match="unknown"):
        parse_spec(typo)
    missing = copy.deepcopy(base)
    missing["model"]["vertices"][0]["initial_surface_amounts_fmol"] = {"A": 0.01}
    with pytest.raises(ConfigError, match="missing"):
        parse_spec(missing)

    # 8. Closed surface with non-null bulk_volume_um3 & bulkless planar misuse refused.
    bad_bv = copy.deepcopy(base)
    bad_bv["model"]["bulk_volume_um3"] = 5.0
    with pytest.raises(ConfigError, match="bulk_volume_um3: null"):
        parse_spec(bad_bv)
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(nx=4, ny=2, edge_length=1.0)
    bad_pl = _padded_def(
        vp,
        fp,
        species=_two_species(has_bulk=False),
        initial_surface_amounts={"A": 0.01, "B": 0.01},
        boundary_mode="periodic_planar",
        periods=periods,
        face_image=fimg,
        bulk_volume_um3=None,
    )
    bad_pl_kon = copy.deepcopy(bad_pl)
    bad_pl_kon["model"]["species"][0]["k_on_um_per_s"] = 0.1
    bad_pl_kon["model"]["species"][0]["k_off_per_s"] = 0.1
    with pytest.raises(ConfigError, match="bulk_volume_um3=null"):
        parse_spec(bad_pl_kon)
    bad_pl_bs = copy.deepcopy(bad_pl)
    bad_pl_bs["model"]["vertices"][0]["binding_scale"] = 0.5
    with pytest.raises(ConfigError, match="binding_scale"):
        parse_spec(bad_pl_bs)

    # 9. Oversized dt * rho_coupled (passing SSP) and oversized h * L_max refused.
    big_mech = copy.deepcopy(base)
    big_mech["execution"]["dt"] = 0.2
    big_mech["experiment"]["end_time"] = 0.2
    big_mech["experiment"]["observation_times"] = [0.0, 0.2]
    with pytest.raises(ConfigError, match="stiffness bound"):
        run(parse_spec(big_mech))

    big_ssp = copy.deepcopy(base)
    big_ssp["model"]["species"][0]["k_on_um_per_s"] = 5000.0
    big_ssp["model"]["species"][0]["k_off_per_s"] = 5000.0
    for row in big_ssp["model"]["vertices"]:
        row["bending_modulus"] = 0.0
        row["friction"] = 100.0
    with pytest.raises(ConfigError, match="SSP bound"):
        run(parse_spec(big_ssp))

    # 10. Subnormal initial amount refused.
    sub_def = copy.deepcopy(base)
    sub_def["model"]["species"][0]["initial_bulk_amount_fmol"] = 1e-315
    with pytest.raises(ConfigError, match="normal float64"):
        parse_spec(sub_def)

    # 11. Planted fault: tampered dissipation or bulk increment caught by check_values.
    spec = parse_spec(base)
    st0, lay0 = cmt.initial_values(spec)
    bad_diss = st0._replace(dissipated_mech=np.where(lay0.vertex_active, 0.01, 0.0))
    with pytest.raises(NumericalError, match="Coupled energy balance"):
        cmt.check_values(bad_diss, spec)
    bad_mat = st0._replace(bulk_increment=np.array([1e-3, 0.0]))
    with pytest.raises(NumericalError, match="material conservation"):
        cmt.check_values(bad_mat, spec)

    # 12. Audit B1: extreme 1e306 planar bulk free-energy overflow refused upfront at parse_spec.
    ovf_sp = [
        {
            "id": "A",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 1e306,
            "moieties": {"M": 1},
        },
        {
            "id": "B",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 2},
        },
    ]
    with pytest.raises(ConfigError, match="overflows float64"):
        parse_spec(
            _padded_def(
                vp,
                fp,
                species=ovf_sp,
                initial_surface_amounts={"A": 0.0, "B": 0.0},
                boundary_mode="periodic_planar",
                periods=periods,
                face_image=fimg,
                bulk_volume_um3=10.0,
            )
        )

    # 13. Audit B1 & B2: check_values catches 1e308+1e308 overflow, 1e304+1e308 +inf/NaN energy
    #     bypass, and 3e-308-2e-308 XLA:CPU FTZ subnormal cancellation on BOTH <=256 & >256 rows.
    def _repeat_rows(row_state, n_rows: int):
        return cmt.CoupledMembraneState(
            *(np.repeat(np.asarray(a)[None], n_rows, axis=0) for a in row_state)
        )

    spec_hi = replace(
        spec,
        model=replace(
            spec.model,
            species=(
                replace(spec.model.species[0], initial_bulk_amount_fmol=1e308),
                spec.model.species[1],
            ),
        ),
    )
    st_hi, _ = cmt.initial_values(spec_hi)
    st_hi_ovf = st_hi._replace(bulk_increment=np.array([1e308, 0.0]))
    for n_rows in (1, 257):
        with pytest.raises(NumericalError, match="Negative, non-finite, or subnormal"):
            cmt.check_values(_repeat_rows(st_hi_ovf, n_rows), spec_hi)

    spec_inf_e = replace(
        spec,
        model=replace(
            spec.model,
            species=(
                replace(spec.model.species[0], initial_bulk_amount_fmol=1e306),
                spec.model.species[1],
            ),
        ),
    )
    st_inf_e, _ = cmt.initial_values(spec_inf_e)
    for n_rows in (1, 257):
        with pytest.raises(NumericalError, match="Coupled energy balance"):
            cmt.check_values(_repeat_rows(st_inf_e, n_rows), spec_inf_e)

    spec_tiny_def = copy.deepcopy(base)
    spec_tiny_def["model"]["species"][0]["initial_bulk_amount_fmol"] = 3e-308
    spec_tiny = parse_spec(spec_tiny_def)
    st_tiny, _ = cmt.initial_values(spec_tiny)
    for bad_inc in (-2e-308, -2.5e-308):  # subnormal DAZ input AND normal-normal FTZ cancel
        st_tiny_bad = st_tiny._replace(bulk_increment=np.array([bad_inc, 0.0]))
        for n_rows in (1, 257):
            with pytest.raises(NumericalError, match="subnormal"):
                cmt.check_values(_repeat_rows(st_tiny_bad, n_rows), spec_tiny)

    # 14. Audit M1: direct cms.transport_half_step refuses all unphysical inputs on NumPy & JAX.
    ctopo0 = cmt.coupled_topology(lay0)
    g0 = ms.geometry(st0.position, ctopo0.base, xp=np)
    _, w0 = cms.coupled_domain_valid_from_geometry(
        g0, st0.position, ctopo0, lay0.length_floor[0], lay0.angle_floor[0], xp=np
    )
    sp0 = cmt.species_parameters(lay0)
    ctopo0_j = jax.tree.map(jnp.asarray, ctopo0)
    z_b, z_s = np.zeros(2), np.zeros((2, PAD_V))
    w_neg = w0.copy()
    w_neg[0] = -0.1
    w_nan = w0.copy()
    w_nan[0] = np.nan
    bs_neg = sp0.binding_scale.copy()
    bs_neg[0] = -1.0
    bad_tr_cases = [
        (w_neg, sp0),
        (w_nan, sp0),
        (w0, sp0._replace(kon=np.array([-0.1, 0.0]))),
        (w0, sp0._replace(koff=np.array([-0.1, 0.0]))),
        (w0, sp0._replace(dlat=np.array([-0.1, 0.0]))),
        (w0, sp0._replace(binding_scale=bs_neg)),
        (w0, sp0._replace(temperature_K=np.float64(0.0))),
        (w0, sp0._replace(kon=np.array([0.4, 0.0]), koff=np.array([0.0, 0.0]))),
        (w0, sp0._replace(kon=np.array([0.0, 0.0]), koff=np.array([0.2, 0.0]))),
        (w0, sp0._replace(mu0_rt=np.array([np.nan, 0.0]))),
    ]
    for w_bad, sp_bad in bad_tr_cases:
        tr_np_b = cms.transport_half_step(
            z_b,
            z_s,
            lay0.initial_bulk_amount,
            lay0.initial_surface_amount,
            g0.volume,
            g0.vertex_area,
            w_bad,
            1e-3,
            ctopo0,
            sp_bad,
            xp=np,
        )
        tr_jx_b = _TR_JIT(
            jnp.asarray(z_b),
            jnp.asarray(z_s),
            jnp.asarray(lay0.initial_bulk_amount),
            jnp.asarray(lay0.initial_surface_amount),
            jnp.asarray(g0.volume),
            jnp.asarray(g0.vertex_area),
            jnp.asarray(w_bad),
            jnp.float64(1e-3),
            ctopo0_j,
            jax.tree.map(jnp.asarray, sp_bad),
        )
        assert not bool(tr_np_b.valid)
        assert not bool(tr_jx_b.valid)

    # 15. Audit N1: mixed [3e-308, 1e-3] step array refused upfront in check_steps.
    with pytest.raises(ConfigError, match="Half-step range"):
        cmt.check_steps(spec, np.array([3e-308, 1e-3]), None)

    # 16. Other #4 regression: planted-tamper checkpoints (10 fmol on disabled binding route AND
    #     inconsistent non-zero route totals on enabled routes) are refused cleanly on load.
    #     (a) 16-vertex bulkless periodic sheet (0.16 fmol total, binding disabled), N_WIN=16 steps.
    def_pl_nb = _padded_def(
        vp,
        fp,
        species=_two_species(has_bulk=False),
        initial_surface_amounts={"A": 0.01, "B": 0.0},
        boundary_mode="periodic_planar",
        periods=periods,
        face_image=fimg,
        bulk_volume_um3=None,
        dt=1e-3,
        end_time=N_WIN * 1e-3,
        observation_times=[0.0, N_WIN * 1e-3],
        jit=True,
    )
    spec_pl_nb = parse_spec(def_pl_nb)
    res_pl_nb = run(spec_pl_nb)
    validate_checkpoint(spec_pl_nb, res_pl_nb.final)

    bad_bind_disabled = np.array(res_pl_nb.final.state.binding_net, copy=True)
    bad_bind_disabled[0, 0] = 10.0
    with pytest.raises(NumericalError, match="disabled binding route"):
        validate_checkpoint(
            spec_pl_nb,
            replace(
                res_pl_nb.final,
                state=res_pl_nb.final.state._replace(binding_net=bad_bind_disabled),
            ),
        )

    #     (b) Closed sphere with enabled binding on species 0 ("A") and disabled binding on species
    #         1 ("B"), N_WIN=16 steps (reusing shared compile!).
    def_en = _padded_def(
        v,
        f,
        species=_two_species(has_bulk=True),
        initial_surface_amounts={"A": 0.01, "B": 0.01},
        dt=1e-3,
        end_time=N_WIN * 1e-3,
        observation_times=[0.0, N_WIN * 1e-3],
        jit=True,
    )
    spec_en = parse_spec(def_en)
    res_en = run(spec_en)
    validate_checkpoint(spec_en, res_en.final)

    # Disabled binding on species 1 ("B", k_on == k_off == 0) despite has_bulk == True.
    bad_b_sp1 = np.array(res_en.final.state.binding_net, copy=True)
    bad_b_sp1[1, 0] = 10.0
    with pytest.raises(NumericalError, match="disabled binding route"):
        validate_checkpoint(
            spec_en,
            replace(res_en.final, state=res_en.final.state._replace(binding_net=bad_b_sp1)),
        )

    # Inconsistent non-zero binding total on ENABLED route (violates bulk-binding reconciliation).
    bad_b_en = np.array(res_en.final.state.binding_net, copy=True)
    bad_b_en[0, 0] += 0.05
    with pytest.raises(NumericalError, match="reconcile with bulk inventory change"):
        validate_checkpoint(
            spec_en,
            replace(res_en.final, state=res_en.final.state._replace(binding_net=bad_b_en)),
        )

    # Zero-sum tamper on ENABLED binding route (passes bulk sum, caught by per-vertex surface div).
    bad_b_pair = np.array(res_en.final.state.binding_net, copy=True)
    bad_b_pair[0, 0] += 0.05
    bad_b_pair[0, 1] -= 0.05
    with pytest.raises(NumericalError, match="reconcile with surface inventory changes"):
        validate_checkpoint(
            spec_en,
            replace(res_en.final, state=res_en.final.state._replace(binding_net=bad_b_pair)),
        )

    # Inconsistent non-zero lateral total on ENABLED route (caught by per-vertex surface div).
    bad_lat_en = np.array(res_en.final.state.lateral_net, copy=True)
    bad_lat_en[0, 0] += 0.05
    with pytest.raises(NumericalError, match="reconcile with surface inventory changes"):
        validate_checkpoint(
            spec_en,
            replace(res_en.final, state=res_en.final.state._replace(lateral_net=bad_lat_en)),
        )

    # Inflated energy_allowance refused cleanly by solver step-bound ceiling.
    with pytest.raises(NumericalError, match="step-bound ceiling"):
        validate_checkpoint(
            spec_en,
            replace(
                res_en.final,
                state=res_en.final.state._replace(energy_allowance=np.array([100.0])),
            ),
        )

    # 17. Terminal/event-time energy, work, force & dissipation overflow regressions:
    #     must fail closed with NumericalError in observe_history, check_values, run() (both with
    #     and without end_time in observation_times), branch_checkpoint, validate_checkpoint,
    #     write_snapshot, and write_run() — never emitting status="complete" with inf/NaN!
    #     Reuses res_en and shared PAD_V=48 -> exact 0 extra XLA compiles (32 == 32).
    end_en = N_WIN * 1e-3
    def_term_ovf = copy.deepcopy(def_en)
    def_term_ovf["experiment"]["parameter_controls"].append(
        {
            "time": end_en,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "area_modulus": 1.0,
            "preferred_area": 1e160,
        }
    )
    spec_term_ovf = parse_spec(def_term_ovf)
    def_term_ovf_unobs = copy.deepcopy(def_term_ovf)
    def_term_ovf_unobs["experiment"]["observation_times"] = [0.0]
    spec_term_ovf_unobs = parse_spec(def_term_ovf_unobs)

    # (a) Direct observe_history refuses inf energy/work & NaN residual (reusing res_en).
    with pytest.raises(NumericalError, match="Non-finite"):
        cmt.observe_history(
            res_en.times,
            res_en.history,
            res_en.final.layout,
            [0.0, end_en],
            spec_term_ovf,
        )

    # (b) Even with area_modulus=0.0, 0.0 * inf -> NaN in preferred_area=1e160 is refused.
    def_term_nan = copy.deepcopy(def_term_ovf)
    def_term_nan["experiment"]["parameter_controls"][-1]["area_modulus"] = 0.0
    spec_term_nan = parse_spec(def_term_nan)
    with pytest.raises(NumericalError, match="Non-finite"):
        cmt.observe_history(
            res_en.times,
            res_en.history,
            res_en.final.layout,
            [0.0, end_en],
            spec_term_nan,
        )

    # (c) check_values, run(), branch_checkpoint, write_snapshot & write_run all fail closed
    #     before writing summary.json or manifest.json (both observed & unobserved end_time).
    ckpt_term_ovf = replace(res_en.final, event_index=1)
    for bad_spec in (spec_term_ovf, spec_term_ovf_unobs):
        with pytest.raises(NumericalError):
            cmt.check_values(res_en.history, bad_spec, steps=np.arange(N_WIN + 1))
        with pytest.raises(NumericalError):
            run(bad_spec, ckpt_term_ovf)
    with pytest.raises(NumericalError):
        branch_checkpoint(spec_en, res_en.final, spec_term_ovf)

    ovf_snap_dir = tmp_path / "terminal-ovf-snap"
    with pytest.raises(NumericalError):
        write_snapshot(ovf_snap_dir, spec_term_ovf, ckpt_term_ovf)
    assert not ovf_snap_dir.exists()

    ovf_run_dir = tmp_path / "terminal-ovf-run"
    with pytest.raises(NumericalError):
        write_run(ovf_run_dir, replace(res_en, spec=spec_term_ovf, final=ckpt_term_ovf))
    assert not (ovf_run_dir / "summary.json").exists()
    assert not (ovf_run_dir / "manifest.json").exists()

    # (d) validate_checkpoint refuses terminal area_modulus=1e308 and volume_modulus=1e308 where
    #     E_mech & scale stay finite, yet ||F_v|| and ||F_v||^2 / eta_v overflow.
    for mod_key in ("area_modulus", "volume_modulus"):
        def_mod308 = copy.deepcopy(def_en)
        def_mod308["experiment"]["parameter_controls"].append(
            {
                "time": end_en,
                "bending_modulus": {},
                "gaussian_modulus": {},
                "spontaneous_curvature": {},
                mod_key: 1e308,
            }
        )
        spec_mod308 = parse_spec(def_mod308)
        with pytest.raises(NumericalError, match="force or dissipation"):
            validate_checkpoint(spec_mod308, ckpt_term_ovf, times=EventGrid(spec_mod308))

    # (e) Unobserved terminal force/dissipation overflow (pressure_difference=1e160 @ end_time,
    #     dt=1e-170, observation_times=[0.0]): energy & rounding scale stay finite, yet ||F_v||
    #     and ||F_v||^2 / eta_v overflow -> check_values, run, branch_checkpoint,
    #     validate_checkpoint, write_snapshot, write_run, and observe_history all fail closed.
    dt_f = 1e-170
    sp_inert_f = [
        {
            "id": "A",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 1, "N": 1},
        },
        {
            "id": "B",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 2, "N": 1},
        },
    ]
    def_f_ok = _padded_def(
        v,
        f,
        species=sp_inert_f,
        initial_surface_amounts={"A": 0.0, "B": 0.0},
        kappa=0.0,
        area_modulus=0.0,
        volume_modulus=0.0,
        pressure_difference=0.0,
        dt=dt_f,
        end_time=dt_f,
        observation_times=[0.0],
        solver="rk4",
        jit=True,
    )
    spec_f_ok = parse_spec(def_f_ok)
    init_f = initialise(spec_f_ok)
    ckpt_f_end = replace(init_f, time=dt_f, step_index=1, event_index=0)
    validate_checkpoint(spec_f_ok, ckpt_f_end)

    def_f_unobs = copy.deepcopy(def_f_ok)
    def_f_unobs["experiment"]["parameter_controls"].append(
        {
            "time": dt_f,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
            "pressure_difference": 1e160,
        }
    )
    spec_f_unobs = parse_spec(def_f_unobs)
    ckpt_f_ovf = replace(ckpt_f_end, event_index=1)
    hist_f = cmt.CoupledMembraneState(
        *(np.repeat(np.asarray(a)[None], 2, axis=0) for a in init_f.state)
    )
    with pytest.raises(NumericalError, match="force or dissipation"):
        cmt.check_values(hist_f, spec_f_unobs, steps=np.arange(2))
    with pytest.raises(NumericalError, match="force or dissipation"):
        run(spec_f_unobs, ckpt_f_ovf)
    with pytest.raises(NumericalError, match="force or dissipation"):
        branch_checkpoint(spec_f_ok, ckpt_f_end, spec_f_unobs)
    f_snap_dir = tmp_path / "terminal-force-ovf-snap"
    with pytest.raises(NumericalError, match="force or dissipation"):
        write_snapshot(f_snap_dir, spec_f_unobs, ckpt_f_ovf)
    assert not f_snap_dir.exists()
    f_run_dir = tmp_path / "terminal-force-ovf-run"
    with pytest.raises(NumericalError, match="force or dissipation"):
        write_run(
            f_run_dir,
            replace(
                res_en,
                spec=spec_f_unobs,
                final=ckpt_f_ovf,
                times=np.array([0.0, dt_f]),
                history=hist_f,
            ),
        )
    assert not (f_run_dir / "summary.json").exists()
    assert not (f_run_dir / "manifest.json").exists()
    with pytest.raises(NumericalError, match="force or dissipation"):
        cmt.observe_history(
            np.array([0.0, dt_f]),
            hist_f,
            init_f.layout,
            [0.0, dt_f],
            spec_f_unobs,
        )

    # (f) E3 regression: changes[0]-only specs with finite energy & valid check_steps but
    #     overflowing ||F_v|| or ||F_v||^2 / eta_v (dP=1e160 @ dt=1e-170 AND eta=1e-200,
    #     dP=1e60 @ dt=1e-270) fail closed across check_values (steps=None and steps=...),
    #     validate_checkpoint, write_snapshot, and zero-step run(sp0, ckpt_end0).
    for case_tag, friction_val, dp_val, dt0 in (
        ("dp1e160", 1.0, 1e160, 1e-170),
        ("eta1e-200-dp1e60", 1e-200, 1e60, 1e-270),
    ):
        def_c0 = _padded_def(
            v,
            f,
            species=sp_inert_f,
            initial_surface_amounts={"A": 0.0, "B": 0.0},
            kappa=0.0,
            friction=friction_val,
            area_modulus=0.0,
            volume_modulus=0.0,
            pressure_difference=dp_val,
            dt=dt0,
            end_time=dt0,
            observation_times=[0.0],
            solver="rk4",
            jit=True,
        )
        sp0 = parse_spec(def_c0)
        init0 = initialise(sp0)
        ckpt_end0 = replace(init0, time=dt0, step_index=1, event_index=0)
        hist0 = cmt.CoupledMembraneState(
            *(np.repeat(np.asarray(a)[None], 2, axis=0) for a in init0.state)
        )
        with pytest.raises(NumericalError, match="force or dissipation"):
            cmt.check_values(init0.state, sp0)
        with pytest.raises(NumericalError, match="force or dissipation"):
            cmt.check_values(hist0, sp0, steps=np.arange(2))
        with pytest.raises(NumericalError, match="force or dissipation"):
            validate_checkpoint(sp0, ckpt_end0)
        c0_snap_dir = tmp_path / f"changes0-ovf-snap-{case_tag}"
        with pytest.raises(NumericalError, match="force or dissipation"):
            write_snapshot(c0_snap_dir, sp0, ckpt_end0)
        assert not c0_snap_dir.exists()
        with pytest.raises(NumericalError, match="force or dissipation"):
            run(sp0, ckpt_end0)

    # (g) E4 regression: direct observe_history with invalid (<=0, inf, NaN) active friction fails
    #     closed with NumericalError and emits zero RuntimeWarnings.
    for bad_eta_val in (0.0, -1.0, np.inf, np.nan):
        bad_friction = np.array(res_en.final.layout.friction, copy=True)
        bad_friction[0] = bad_eta_val
        bad_layout = res_en.final.layout._replace(friction=bad_friction)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            with pytest.raises(NumericalError, match="vertex friction"):
                cmt.observe_history(
                    res_en.times,
                    res_en.history,
                    bad_layout,
                    [0.0],
                    spec_en,
                )
        assert not caught, caught


def test_pure_host_spatial_replay_v2_export_and_node_check(tmp_path, _sphere_run):
    root = Path(__file__).resolve().parents[2]

    # 1. Pure-host zero-JAX isolation check in a fresh subprocess.
    probe = (
        "import sys\n"
        "import cells.records.coupled_membrane_replay as cmr\n"
        "forbidden = [m for m in sys.modules if m == 'jax' or m.startswith(('jax.', 'jaxlib', "
        "'cells.laws', 'cells.models', 'cells.operators', 'cells.definitions', "
        "'cells.execution.runner'))]\n"
        "assert not forbidden, forbidden\n"
        "print('PURE_HOST_OK')\n"
    )
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True, env=env
    )
    assert "PURE_HOST_OK" in proc.stdout

    # 2. Export the shared coupled sphere trajectory to Spatial Replay v2 @3 + categorical tracks.
    obs = _sphere_run["obs"]
    f = _sphere_run["f"]
    nv = _sphere_run["v"].shape[0]

    v_cat_u8 = np.zeros((obs.times.size, nv), dtype=np.uint8)
    v_cat_u8[:, : nv // 2] = 1
    regime_i64 = np.array([0, 1, 1, 1, 2], dtype=np.int64)

    pkg_dir = tmp_path / "coupled-replay-src"
    report = coupled_membrane_replay.export_coupled_membrane_replay(
        pkg_dir,
        times_s=obs.times,
        positions_um=obs.position[:, :nv],
        faces=f,
        surface_densities_fmol_per_um2={
            "S": obs.surface_density[:, 0, :nv],
            "I": obs.surface_density[:, 1, :nv],
        },
        surface_amounts_fmol={"S": obs.surface_amount[:, 0, :nv]},
        vertex_areas_um2=obs.vertex_area[:, :nv],
        mean_curvature_per_um=obs.mean_curvature[:, :nv],
        surface_pressure_pJ_per_um2=obs.surface_pressure[:, :nv],
        dissipated_mech_pJ=obs.dissipated_mech[:, :nv],
        bulk_concentrations_fmol_per_um3={"S": obs.bulk_concentration[:, 0]},
        enclosed_volume_um3=obs.volume,
        total_free_energy_pJ=obs.total_free_energy,
        mechanical_energy_pJ=obs.mechanical_energy,
        chemical_free_energy_pJ=obs.chemical_free_energy,
        dissipated_mech_total_pJ=obs.dissipated_mech_energy,
        dissipated_chem_total_pJ=obs.dissipated_chem_energy,
        material_residuals_fmol={"S": obs.material_residual[:, 0]},
        vertex_quantities={
            "zone-label": {
                "values": v_cat_u8,
                "meaning": "Membrane spatial zone category",
                "role": "categorical",
                "categories": {0: "south", 1: "north"},
            }
        },
        entity_quantities={
            "phase-state": {
                "values": regime_i64,
                "meaning": "Relaxation phase category",
                "role": "categorical",
                "categories": {0: "initial", 1: "relaxing", 2: "equilibrated"},
            }
        },
    )
    assert report["readable"] is True and report["problems"] == []
    chk = V.check(pkg_dir)
    assert chk["readable"] is True and chk["problems"] == [] and chk["notes"] == []

    manifest = json.loads((pkg_dir / "experiment_package.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "cells.experiment_package@3"
    assert {"sheet_geometry@1", "surface_quantity@1", "entity_quantity@1"} <= set(
        manifest["required_capabilities"]
    )
    assert manifest["experiment"]["id"] == "coupled-membrane-transport-replay"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", manifest["created_utc"])
    assert manifest["provenance"]["source"] == rec.source_statement(rec.engine_source())
    view_doc = json.loads(
        (pkg_dir / "runs" / "coupled-membrane-0" / "view.json").read_text("utf-8")
    )
    assert view_doc["coordinates"]["length_unit"] == "um"
    # Label correction regression: during reversible bulk-surface exchange, surface amount changes
    # while combined bulk+surface stays conserved — surface-only tracks must NOT claim "conserved".
    surf_s_tot = np.sum(obs.surface_amount[:, 0, :nv], axis=1)
    assert abs(float(surf_s_tot[-1] - surf_s_tot[0])) > 1e-3
    by_tid = {tr["track_id"]: tr for tr in view_doc["tracks"]}
    for tid in (
        "surface_density_S",
        "surface_density_I",
        "surface_amount_S",
        "total_surface_amount_S",
    ):
        tr = by_tid[tid]
        assert "conserved" not in tr.get("label", "").lower(), (tid, tr.get("label"))
        assert "conserved" not in tr["quantity"].get("meaning", "").lower(), (tid, tr["quantity"])
        assert tr["segments"], tid
        for seg in tr["segments"]:
            assert "conserved" not in seg["interpolation"].get("basis", "").lower(), (
                tid,
                seg["interpolation"],
            )
        assert "conserved" not in json.dumps(tr).lower(), (tid, tr)
    assert "bulk+surface" in by_tid["material_residual_S"]["quantity"]["meaning"].lower()
    src_arrs = json.loads(
        (pkg_dir / "runs" / "coupled-membrane-0" / "source_arrays.json").read_text("utf-8")
    )["arrays"]
    assert src_arrs["zone-label-value-s0"]["dtype"] == "uint8"
    assert src_arrs["phase-state-value-s0"]["dtype"] == "int32"

    # Pack source -> play and verify through BOTH Python validator and Node package.js.
    play_dir = tmp_path / "coupled-replay-play"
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
    if node_bin is not None:
        pkg_js_uri = (root / "visualizer/src/spatial/package.js").as_uri()
        folder_mjs_uri = (root / "visualizer/tools/lib/package_folder.mjs").as_uri()
        js_script = f"""
import {{ checkPackage, openPackage }} from {json.dumps(pkg_js_uri)};
import {{ folderResolver }} from {json.dumps(folder_mjs_uri)};
const folder = {json.dumps(str(play_dir))};
const report = await checkPackage(folderResolver(folder));
const pkg = await openPackage(folderResolver(folder));
const run = await pkg.openRun("coupled-membrane-0");
const tMid = {json.dumps(float(obs.times[1]))};
await run.prepare(tMid);
const surfS = run.onSurface("surface_density_S", tMid);
const zone = run.onSurface("zone-label", tMid);
const phase = run.sample("phase-state", tMid);
const geom = run.surface("membrane-surface", tMid);
console.log(JSON.stringify({{
  problems: report.problems,
  notes: report.notes,
  surfS0: surfS.values[0],
  zoneVals: Array.from(zone.values),
  phaseVal: phase.value,
  phaseLabel: phase.label,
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
        assert math.isclose(js_res["surfS0"], float(obs.surface_density[1, 0, 0]), rel_tol=1e-12)
        assert js_res["zoneVals"] == v_cat_u8[1].tolist()
        assert js_res["phaseVal"] == 1 and js_res["phaseLabel"] == "relaxing"
        assert math.isclose(js_res["v0x"], float(obs.position[1, 0, 0]), rel_tol=1e-12)

    # 3. Other #5 regression: periodic planar seam-unwrapping export check (16 physical vertices ->
    #    27 displayed vertices) emits categorical source_vertex_id mapping every duplicated seam
    #    vertex back to 0..15, unique-vertex total_surface_amount_A == 0.16 fmol, and disclosure.
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(nx=4, ny=2, edge_length=1.0, amplitude=0.05)
    assert vp.shape[0] == 16
    phys_amt = np.full((1, vp.shape[0]), 0.01, dtype=np.float64)
    per_dir = tmp_path / "coupled-periodic-replay"
    coupled_membrane_replay.export_coupled_membrane_replay(
        per_dir,
        times_s=np.array([0.0]),
        positions_um=vp,
        faces=fp,
        periods_um=periods,
        face_image=fimg,
        surface_densities_fmol_per_um2={"A": np.full((1, vp.shape[0]), 0.05)},
        surface_amounts_fmol={"A": phys_amt},
    )
    per_chk = V.check(per_dir)
    assert per_chk["readable"] is True and per_chk["problems"] == [] and per_chk["notes"] == []

    per_run_dir = per_dir / "runs" / "coupled-membrane-0"
    per_view = json.loads((per_run_dir / "view.json").read_text("utf-8"))
    per_evid = json.loads((per_run_dir / "evidence.json").read_text("utf-8"))
    per_idx = json.loads((per_run_dir / "source_arrays.json").read_text("utf-8"))["arrays"]
    assert per_view["domains"][0]["epochs"][0]["vertex_count"] == 27
    assert per_evid["physical_vertex_count"] == 16
    assert per_evid["displayed_vertex_count"] == 27
    assert per_evid["periodic_seam_unwrapped"] is True
    assert any(
        entry["id"] == "periodic-seam-unwrapping"
        for entry in per_view["detail"]["rendering_representation"]
    )
    for entry in per_view["detail"]["rendering_representation"]:
        assert "conserved" not in entry.get("says", "").lower()
    for tr in per_view["tracks"]:
        if tr["track_id"].startswith(("surface_", "total_surface_")):
            assert "conserved" not in tr.get("label", "").lower()
            assert "conserved" not in tr["quantity"].get("meaning", "").lower()
            for seg in tr["segments"]:
                assert "conserved" not in seg["interpolation"].get("basis", "").lower()
            assert "conserved" not in json.dumps(tr).lower()

    def _read_raw_array(run_dir: Path, desc: dict) -> np.ndarray:
        chunk = desc["chunks"][0]["source"]
        raw = (run_dir / chunk["resource"]).read_bytes()
        sl = raw[chunk["byte_offset"] : chunk["byte_offset"] + chunk["byte_length"]]
        return np.frombuffer(sl, dtype=np.dtype(desc["dtype"]).newbyteorder("<")).reshape(
            desc["shape"]
        )

    src_id_arr = _read_raw_array(per_run_dir, per_idx["source_vertex_id-value-s0"])
    surf_amt_arr = _read_raw_array(per_run_dir, per_idx["surface_amount_A-value-s0"])
    tot_amt_arr = _read_raw_array(per_run_dir, per_idx["total_surface_amount_A-value-s0"])
    assert src_id_arr.shape == (1, 27) and src_id_arr.dtype == np.int32
    assert surf_amt_arr.shape == (1, 27)
    unique_ids, first_idx = np.unique(src_id_arr[0], return_index=True)
    assert unique_ids.tolist() == list(range(16))
    # Naive sum over duplicated seam vertices is 0.27 fmol; deduplicated sum is exact 0.16 fmol.
    assert math.isclose(float(np.sum(surf_amt_arr[0])), 0.27, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(np.sum(surf_amt_arr[0, first_idx])), 0.16, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(tot_amt_arr[0, 0]), 0.16, rel_tol=0.0, abs_tol=1e-15)
    # Every duplicated seam vertex carries the exact physical value of its source vertex.
    np.testing.assert_array_equal(surf_amt_arr[0], phys_amt[0, src_id_arr[0]])

    per_play_dir = tmp_path / "coupled-periodic-play"
    subprocess.run(
        [sys.executable, str(pack_py), str(per_dir), str(per_play_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    per_play_chk = V.check(per_play_dir)
    assert (
        per_play_chk["readable"] is True
        and per_play_chk["problems"] == []
        and per_play_chk["notes"] == []
    )
    if node_bin is not None:
        js_per = f"""
import {{ checkPackage, openPackage }} from {json.dumps(pkg_js_uri)};
import {{ folderResolver }} from {json.dumps(folder_mjs_uri)};
const folder = {json.dumps(str(per_play_dir))};
const report = await checkPackage(folderResolver(folder));
const pkg = await openPackage(folderResolver(folder));
const run = await pkg.openRun("coupled-membrane-0");
await run.prepare(0.0);
const srcId = run.onSurface("source_vertex_id", 0.0);
const surfA = run.onSurface("surface_amount_A", 0.0);
const totA = run.sample("total_surface_amount_A", 0.0);
console.log(JSON.stringify({{
  problems: report.problems,
  notes: report.notes,
  srcIds: Array.from(srcId.values),
  surfA: Array.from(surfA.values),
  totA: totA.value,
}}));
"""
        js_per_proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_per],
            check=True,
            capture_output=True,
            text=True,
        )
        js_per_res = json.loads(js_per_proc.stdout)
        assert js_per_res["problems"] == [] and js_per_res["notes"] == []
        assert js_per_res["srcIds"] == src_id_arr[0].tolist()
        assert math.isclose(float(js_per_res["totA"]), 0.16, rel_tol=0.0, abs_tol=1e-15)
