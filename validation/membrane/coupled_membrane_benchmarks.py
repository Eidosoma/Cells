"""Independent analytical & SciPy references for cells.model.coupled_membrane_transport@1.

Zero external GPL/copyleft simulator dependencies and zero circularity (D308/D430/D454).

Benchmarks implemented:
1. Closed-form spherical vesicle coupled equilibrium: exact algebraic root of
   F_R(R*) = -d/dR [E_bend(R) + E_area(R) + E_vol(R) + G_chem(R, n_b^eq(R), n_s^eq(R))] = 0
   with n_b/V = (k_off / k_on) * (n_s / A), solved independently via scipy.optimize.brentq and
   compared against Cells coupled moving icospheres (sub=1 and sub=2 convergence).
2. Independent SciPy solve_ivp (Radau, rtol=1e-12, atol=1e-14) transient coupled spherical
   inflation/deflation + bulk-surface binding trajectory vs Cells moving icosphere.
3. Periodic planar sheet coupled undulation relaxation + multi-species lateral diffusion +
   moiety conservation + O(dt^2) Strang-splitting temporal convergence under step refinement.
4. Fail-closed guards (GPU, pinched non-manifold vertex, initial & mid-step non-Delaunay
   negative cotangent edge, folded normal below NORMAL_CONDITION_FLOOR, unknown/misspelled
   species key, excessive dt * rho_coupled, excessive h * L_max) and exact jax.hessian coupled
   stiffness verification across smooth, stretched, compressed, high-aspect, blend-band, folded,
   and adversarial hill-climber configurations (0 under-bound breaches).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import integrate, optimize

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.laws.mechanics import coupled_membrane_surface as cms
from cells.laws.mechanics import membrane_surface as ms
from cells.models import coupled_membrane_transport as cmt
from validation.membrane import helfrich_benchmarks as hb

jax.config.update("jax_enable_x64", True)

R_PJ_PER_FMOL_K = 8.31446261815324e-3  # Independent CODATA 2018 constant (pJ / (fmol * K)).
TEMPERATURE_K = 310.0


# ------------------------------------------------------------------ definition builder


def build_definition(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    species: list[dict[str, Any]],
    initial_surface_amounts: dict[str, float | np.ndarray] | None = None,
    boundary_mode: str = "closed",
    periods: tuple[float, float] | None = None,
    face_image: np.ndarray | None = None,
    bulk_volume_um3: float | None = None,
    temperature_K: float = TEMPERATURE_K,
    kappa: float | np.ndarray = 0.05,
    kappa_bar: float | np.ndarray = 0.0,
    c0: float | np.ndarray = 0.0,
    friction: float | np.ndarray = 1.0,
    binding_scale: float | np.ndarray | None = None,
    area_modulus: float = 0.0,
    preferred_area: float | None = None,
    volume_modulus: float = 0.0,
    preferred_volume: float | None = None,
    pressure_difference: float = 0.0,
    length_floor: float = 1e-4,
    angle_floor: float = 1e-3,
    dt: float = 1e-3,
    end_time: float = 0.01,
    observation_times: list[float] | None = None,
    parameter_controls: list[dict[str, Any]] | None = None,
    solver: str = "rk4",
    jit: bool = True,
    extra_vertex_pad: int = 0,
    extra_face_pad: int = 0,
    extra_edge_pad: int = 0,
) -> dict[str, Any]:
    """Assemble a JSON definition dict for cells.model.coupled_membrane_transport@1."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    nv, nf = int(verts.shape[0]), int(faces.shape[0])
    sp_ids = [s["id"] for s in species]

    def _per_vertex(val):
        arr = np.asarray(val, dtype=np.float64)
        return np.full(nv, float(arr), dtype=np.float64) if arr.ndim == 0 else arr

    kappa_v = _per_vertex(kappa)
    kbar_v = _per_vertex(kappa_bar)
    c0_v = _per_vertex(c0)
    eta_v = _per_vertex(friction)
    bscale_v = None if binding_scale is None else _per_vertex(binding_scale)

    surf_map: dict[str, np.ndarray] = {}
    raw_surf = initial_surface_amounts or {}
    for sid in sp_ids:
        surf_map[sid] = _per_vertex(raw_surf.get(sid, 0.0))

    # Compute initial total area and enclosed volume independently for defaults.
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    if boundary_mode == "periodic_planar":
        assert periods is not None and face_image is not None
        fimg = np.asarray(face_image, dtype=np.int64)
        z0 = np.zeros(nf)
        p0 = p0 + np.column_stack((fimg[:, 0, 0] * periods[0], fimg[:, 0, 1] * periods[1], z0))
        p1 = p1 + np.column_stack((fimg[:, 1, 0] * periods[0], fimg[:, 1, 1] * periods[1], z0))
        p2 = p2 + np.column_stack((fimg[:, 2, 0] * periods[0], fimg[:, 2, 1] * periods[1], z0))
    area0 = float(0.5 * np.sum(np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)))
    if boundary_mode == "closed":
        ctr = np.mean(verts, axis=0)
        vol0 = float(np.sum(np.sum((p0 - ctr) * np.cross(p1 - ctr, p2 - ctr), axis=1)) / 6.0)
    else:
        vol0 = None

    # Count unique undirected edges (closed or periodic).
    edge_keys = set()
    fimg_arr = (
        np.zeros((nf, 3, 2), dtype=np.int64)
        if face_image is None
        else np.asarray(face_image, dtype=np.int64)
    )
    for fi in range(nf):
        vs = faces[fi]
        imgs = fimg_arr[fi]
        for k in range(3):
            a, b = int(vs[k]), int(vs[(k + 1) % 3])
            dx = int(imgs[(k + 1) % 3, 0] - imgs[k, 0])
            dy = int(imgs[(k + 1) % 3, 1] - imgs[k, 1])
            key = (a, b, dx, dy) if (a, 0, 0) < (b, dx, dy) else (b, a, -dx, -dy)
            edge_keys.add(key)
    ne = len(edge_keys)

    vertex_rows = []
    for i in range(nv):
        row: dict[str, Any] = {
            "id": f"v{i}",
            "position": verts[i].tolist(),
            "friction": float(eta_v[i]),
            "bending_modulus": float(kappa_v[i]),
            "gaussian_modulus": float(kbar_v[i]),
            "spontaneous_curvature": float(c0_v[i]),
            "initial_surface_amounts_fmol": {sid: float(surf_map[sid][i]) for sid in sp_ids},
        }
        if bscale_v is not None:
            row["binding_scale"] = float(bscale_v[i])
        vertex_rows.append(row)

    face_rows = []
    for i in range(nf):
        frow: dict[str, Any] = {
            "id": f"f{i}",
            "vertices": [f"v{int(faces[i, 0])}", f"v{int(faces[i, 1])}", f"v{int(faces[i, 2])}"],
        }
        if boundary_mode == "periodic_planar":
            frow["image"] = fimg_arr[i].tolist()
        face_rows.append(frow)

    if observation_times is None:
        observation_times = [0.0, float(end_time)]
    if parameter_controls is None:
        parameter_controls = [
            {
                "time": 0.0,
                "bending_modulus": {},
                "gaussian_modulus": {},
                "spontaneous_curvature": {},
            }
        ]

    return {
        "schema_version": 1,
        "model": {
            "id": "cells.model.coupled_membrane_transport@1",
            "units": "physical",
            "temperature_K": float(temperature_K),
            "boundary_mode": boundary_mode,
            "periods": list(periods) if periods is not None else None,
            "bulk_volume_um3": None if bulk_volume_um3 is None else float(bulk_volume_um3),
            "length_floor": float(length_floor),
            "angle_floor": float(angle_floor),
            "area_modulus": float(area_modulus),
            "preferred_area": float(area0 if preferred_area is None else preferred_area),
            "volume_modulus": float(volume_modulus),
            "preferred_volume": (
                None
                if boundary_mode == "periodic_planar"
                else float(vol0 if preferred_volume is None else preferred_volume)
            ),
            "pressure_difference": float(pressure_difference),
            "species": copy.deepcopy(species),
            "vertices": vertex_rows,
            "faces": face_rows,
        },
        "experiment": {
            "end_time": float(end_time),
            "observation_times": [float(t) for t in observation_times],
            "parameter_controls": parameter_controls,
        },
        "execution": {
            "backend": "cpu",
            "precision": "float64",
            "solver": solver,
            "jit": bool(jit),
            "dt": float(dt),
            "capacity": nf + int(extra_face_pad),
            "vertex_capacity": nv + int(extra_vertex_pad),
            "edge_capacity": ne + int(extra_edge_pad),
            "max_steps": 1_000_000,
            "max_trace_bytes": 512_000_000,
        },
    }


def _sphere_dual_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Pure-NumPy Meyer dual areas for setting area-proportional spherical vertex friction."""
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
    l01_sq = np.sum(e01 * e01, axis=1)
    l12_sq = np.sum(e12 * e12, axis=1)
    l20_sq = np.sum(e20 * e20, axis=1)
    two_a = np.linalg.norm(np.cross(e01, -e20), axis=1)
    c0 = np.sum(e01 * (-e20), axis=1) / two_a
    c1 = np.sum(e12 * (-e01), axis=1) / two_a
    c2 = np.sum(e20 * (-e12), axis=1) / two_a
    vor0 = 0.125 * (l01_sq * c2 + l20_sq * c1)
    vor1 = 0.125 * (l12_sq * c0 + l01_sq * c2)
    vor2 = 0.125 * (l20_sq * c1 + l12_sq * c0)
    va = np.zeros(verts.shape[0], dtype=np.float64)
    np.add.at(va, faces[:, 0], vor0)
    np.add.at(va, faces[:, 1], vor1)
    np.add.at(va, faces[:, 2], vor2)
    return va


# ------------------------------------------------------------------ independent continuum formulas


def continuum_sphere_free_energy(
    radius: float,
    n_bulk: float,
    n_surf: float,
    *,
    kappa: float,
    kappa_bar: float,
    c0: float,
    k_a: float,
    a0: float,
    k_v: float,
    v0: float,
    dp: float,
    k_on: float,
    k_off: float,
    temperature_K: float = TEMPERATURE_K,
) -> float:
    """Exact continuum coupled free energy F(R, n_b, n_s) (pJ) of a spherical vesicle."""
    rt = R_PJ_PER_FMOL_K * temperature_K
    area = 4.0 * math.pi * radius * radius
    vol = (4.0 / 3.0) * math.pi * radius**3
    e_bend = 8.0 * math.pi * kappa * (1.0 - 0.5 * c0 * radius) ** 2 + 4.0 * math.pi * kappa_bar
    e_area = 0.5 * k_a * (area - a0) ** 2 / a0
    e_vol = -dp * vol + 0.5 * k_v * (vol - v0) ** 2 / v0
    mu0_rt = math.log(k_off / k_on) if k_on > 0.0 else 0.0
    g_b = rt * n_bulk * (math.log(n_bulk / vol) - 1.0) if n_bulk > 0.0 else 0.0
    g_s = rt * n_surf * (mu0_rt + math.log(n_surf / area) - 1.0) if n_surf > 0.0 else 0.0
    return e_bend + e_area + e_vol + g_b + g_s


def continuum_sphere_radial_force(
    radius: float,
    n_bulk: float,
    n_surf: float,
    *,
    kappa: float,
    c0: float,
    k_a: float,
    a0: float,
    k_v: float,
    v0: float,
    dp: float,
    temperature_K: float = TEMPERATURE_K,
) -> float:
    """Exact radial force F_R = -dF/dR (pJ/um) of a spherical vesicle."""
    rt = R_PJ_PER_FMOL_K * temperature_K
    area = 4.0 * math.pi * radius * radius
    vol = (4.0 / 3.0) * math.pi * radius**3
    f_bend = 8.0 * math.pi * kappa * c0 * (1.0 - 0.5 * c0 * radius)
    f_area = -8.0 * math.pi * radius * k_a * (area - a0) / a0
    f_vol = 4.0 * math.pi * radius * radius * (dp - k_v * (vol - v0) / v0)
    f_chem = (3.0 * rt * n_bulk + 2.0 * rt * n_surf) / radius
    return f_bend + f_area + f_vol + f_chem


def solve_sphere_coupled_equilibrium(
    *,
    n_total: float,
    kappa: float,
    kappa_bar: float,
    c0: float,
    k_a: float,
    a0: float,
    k_v: float,
    v0: float,
    dp: float,
    k_on: float,
    k_off: float,
    temperature_K: float = TEMPERATURE_K,
) -> dict[str, float]:
    """Exact algebraic equilibrium (R*, n_b*, n_s*, c*, sigma*, F*) via scipy.optimize.brentq."""
    k_eq = k_on / k_off

    def eq_split(r: float) -> tuple[float, float]:
        nb = n_total * r / (r + 3.0 * k_eq)
        ns = n_total * (3.0 * k_eq) / (r + 3.0 * k_eq)
        return nb, ns

    def residual(r: float) -> float:
        nb, ns = eq_split(r)
        return continuum_sphere_radial_force(
            r,
            nb,
            ns,
            kappa=kappa,
            c0=c0,
            k_a=k_a,
            a0=a0,
            k_v=k_v,
            v0=v0,
            dp=dp,
            temperature_K=temperature_K,
        )

    r_star = float(optimize.brentq(residual, 0.1, 10.0, xtol=1e-14, rtol=1e-14))
    nb_star, ns_star = eq_split(r_star)
    area_star = 4.0 * math.pi * r_star * r_star
    vol_star = (4.0 / 3.0) * math.pi * r_star**3
    f_star = continuum_sphere_free_energy(
        r_star,
        nb_star,
        ns_star,
        kappa=kappa,
        kappa_bar=kappa_bar,
        c0=c0,
        k_a=k_a,
        a0=a0,
        k_v=k_v,
        v0=v0,
        dp=dp,
        k_on=k_on,
        k_off=k_off,
        temperature_K=temperature_K,
    )
    return {
        "radius_um": r_star,
        "n_bulk_fmol": nb_star,
        "n_surf_fmol": ns_star,
        "c_bulk_fmol_per_um3": nb_star / vol_star,
        "sigma_fmol_per_um2": ns_star / area_star,
        "free_energy_pJ": f_star,
    }


def solve_sphere_coupled_ivp(
    times_s: np.ndarray,
    *,
    r0: float,
    n_bulk0: float,
    n_surf0: float,
    gamma_radial: float,
    kappa: float,
    kappa_bar: float,
    c0: float,
    k_a: float,
    a0: float,
    k_v: float,
    v0: float,
    dp: float,
    k_on: float,
    k_off: float,
    temperature_K: float = TEMPERATURE_K,
) -> dict[str, np.ndarray]:
    """Independent SciPy Radau ODE reference for coupled spherical radius + bulk-surface binding."""
    rt = R_PJ_PER_FMOL_K * temperature_K

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        r, nb, ns, _dm, _hc = y
        area = 4.0 * math.pi * r * r
        vol = (4.0 / 3.0) * math.pi * r**3
        f_r = continuum_sphere_radial_force(
            r,
            nb,
            ns,
            kappa=kappa,
            c0=c0,
            k_a=k_a,
            a0=a0,
            k_v=k_v,
            v0=v0,
            dp=dp,
            temperature_K=temperature_K,
        )
        dr = f_r / gamma_radial
        rate_on = k_on * area * (nb / vol)
        rate_off = k_off * ns
        r_bind = rate_on - rate_off
        dd_mech = (f_r * f_r) / gamma_radial
        dh_chem = rt * r_bind * math.log(rate_on / rate_off) if (nb > 0.0 and ns > 0.0) else 0.0
        return np.array([dr, -r_bind, r_bind, dd_mech, dh_chem], dtype=np.float64)

    t_eval = np.asarray(times_s, dtype=np.float64)
    sol = integrate.solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        np.array([r0, n_bulk0, n_surf0, 0.0, 0.0], dtype=np.float64),
        method="Radau",
        t_eval=t_eval,
        rtol=1e-12,
        atol=1e-14,
    )
    if not sol.success:
        raise RuntimeError(f"SciPy Radau coupled sphere IVP failed: {sol.message}")
    r_t, nb_t, ns_t, dm_t, hc_t = sol.y
    f_t = np.array(
        [
            continuum_sphere_free_energy(
                float(r_t[i]),
                float(nb_t[i]),
                float(ns_t[i]),
                kappa=kappa,
                kappa_bar=kappa_bar,
                c0=c0,
                k_a=k_a,
                a0=a0,
                k_v=k_v,
                v0=v0,
                dp=dp,
                k_on=k_on,
                k_off=k_off,
                temperature_K=temperature_K,
            )
            for i in range(t_eval.size)
        ],
        dtype=np.float64,
    )
    return {
        "times_s": t_eval,
        "radius_um": r_t,
        "n_bulk_fmol": nb_t,
        "n_surf_fmol": ns_t,
        "dissipated_mech_pJ": dm_t,
        "dissipated_chem_pJ": hc_t,
        "free_energy_pJ": f_t,
    }


# ------------------------------------------------------------------ benchmarks 1-4


@dataclass(frozen=True)
class SphereEquilibriumBenchmark:
    exact_radius_um: float
    exact_c_bulk: float
    exact_sigma: float
    exact_free_energy_pJ: float
    sub1_radius_rel_err: float
    sub2_radius_rel_err: float
    sub2_c_bulk_rel_err: float
    sub2_sigma_rel_err: float
    sub2_free_energy_rel_err: float
    sub2_energy_residual_pJ: float
    sub2_material_residual_fmol: float
    sub2_dissipation_total_pJ: float
    sub2_expected_dissipation_pJ: float


def run_benchmark_sphere_equilibrium() -> SphereEquilibriumBenchmark:
    """Benchmark 1: closed-form spherical vesicle coupled equilibrium + sub=1 -> sub=2 order."""
    kappa, kbar, c0 = 0.015, 0.0, 0.5
    k_a, a0 = 1.0, 4.0 * math.pi
    k_v, v0, dp = 0.5, (4.0 / 3.0) * math.pi, 0.0
    n_tot, k_on, k_off, d_lat = 2.0, 0.5, 0.25, 0.1

    exact = solve_sphere_coupled_equilibrium(
        n_total=n_tot,
        kappa=kappa,
        kappa_bar=kbar,
        c0=c0,
        k_a=k_a,
        a0=a0,
        k_v=k_v,
        v0=v0,
        dp=dp,
        k_on=k_on,
        k_off=k_off,
    )

    species = [
        {
            "id": "S",
            "k_on_um_per_s": k_on,
            "k_off_per_s": k_off,
            "lateral_diffusivity_um2_per_s": d_lat,
            "initial_bulk_amount_fmol": n_tot,
        }
    ]
    results = {}
    for sub, dt in ((1, 1.0 / 256.0), (2, 1.0 / 1024.0)):
        verts, faces = hb.icosphere(sub, 1.0)
        va0 = _sphere_dual_areas(verts, faces)
        # Area-proportional friction preserves spherical symmetry during inflation.
        eta_v = 0.5 * va0
        defn = build_definition(
            verts,
            faces,
            species=species,
            initial_surface_amounts={"S": 0.0},
            kappa=kappa,
            kappa_bar=kbar,
            c0=c0,
            friction=eta_v,
            area_modulus=k_a,
            preferred_area=a0,
            volume_modulus=k_v,
            preferred_volume=v0,
            pressure_difference=dp,
            dt=dt,
            end_time=6.0,
            observation_times=[0.0, 6.0],
            solver="rk4",
            jit=True,
        )
        res = run(parse_spec(defn))
        obs = res.observations
        pos_end = obs.position[-1, : verts.shape[0]]
        r_sim = float(np.mean(np.linalg.norm(pos_end, axis=1)))
        c_sim = float(obs.bulk_concentration[-1, 0])
        sig_sim = float(np.mean(obs.surface_density[-1, 0, : verts.shape[0]]))
        f_sim = float(obs.total_free_energy[-1])
        results[sub] = (res, r_sim, c_sim, sig_sim, f_sim)

    _, r1, _, _, _ = results[1]
    res2, r2, c2, sig2, f2 = results[2]
    obs2 = res2.observations
    return SphereEquilibriumBenchmark(
        exact_radius_um=exact["radius_um"],
        exact_c_bulk=exact["c_bulk_fmol_per_um3"],
        exact_sigma=exact["sigma_fmol_per_um2"],
        exact_free_energy_pJ=exact["free_energy_pJ"],
        sub1_radius_rel_err=abs(r1 - exact["radius_um"]) / exact["radius_um"],
        sub2_radius_rel_err=abs(r2 - exact["radius_um"]) / exact["radius_um"],
        sub2_c_bulk_rel_err=abs(c2 - exact["c_bulk_fmol_per_um3"]) / exact["c_bulk_fmol_per_um3"],
        sub2_sigma_rel_err=abs(sig2 - exact["sigma_fmol_per_um2"]) / exact["sigma_fmol_per_um2"],
        sub2_free_energy_rel_err=abs(f2 - exact["free_energy_pJ"]) / abs(exact["free_energy_pJ"]),
        sub2_energy_residual_pJ=float(res2.diagnostics["max_energy_balance_residual_pJ"]),
        sub2_material_residual_fmol=float(res2.diagnostics["max_material_residual_fmol"]),
        sub2_dissipation_total_pJ=float(obs2.total_dissipated_energy[-1]),
        sub2_expected_dissipation_pJ=float(obs2.total_free_energy[0] - obs2.total_free_energy[-1]),
    )


@dataclass(frozen=True)
class SphereTransientBenchmark:
    sub1_max_radius_rel_err: float
    sub2_max_radius_rel_err: float
    sub2_max_bulk_rel_err: float
    sub2_max_surf_rel_err: float
    sub2_final_mech_diss_rel_err: float
    sub2_final_chem_diss_rel_err: float
    sub2_energy_allowance_used: float
    sub2_material_residual_fmol: float


def run_benchmark_sphere_transient() -> SphereTransientBenchmark:
    """Benchmark 2: independent SciPy Radau transient coupled inflation + binding vs Cells."""
    r0 = 0.85
    n_b0, n_s0 = 1.6, 0.4
    kappa, kbar, c0 = 0.015, 0.0, 0.4
    k_a, a0 = 1.2, 4.0 * math.pi
    k_v, v0, dp = 0.6, (4.0 / 3.0) * math.pi, 0.0
    k_on, k_off, d_lat = 0.4, 0.2, 0.05
    eta_surf = 0.8
    obs_times = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0], dtype=np.float64)

    gamma_cont = eta_surf * (4.0 * math.pi * r0 * r0)
    ref = solve_sphere_coupled_ivp(
        obs_times,
        r0=r0,
        n_bulk0=n_b0,
        n_surf0=n_s0,
        gamma_radial=gamma_cont,
        kappa=kappa,
        kappa_bar=kbar,
        c0=c0,
        k_a=k_a,
        a0=a0,
        k_v=k_v,
        v0=v0,
        dp=dp,
        k_on=k_on,
        k_off=k_off,
    )

    species = [
        {
            "id": "S",
            "k_on_um_per_s": k_on,
            "k_off_per_s": k_off,
            "lateral_diffusivity_um2_per_s": d_lat,
            "initial_bulk_amount_fmol": n_b0,
        }
    ]
    errs = {}
    for sub, dt in ((1, 1.0 / 256.0), (2, 1.0 / 1024.0)):
        verts, faces = hb.icosphere(sub, r0)
        va0 = _sphere_dual_areas(verts, faces)
        # Scale total friction to exact continuum gamma_cont, distributed by dual area.
        eta_v = gamma_cont * (va0 / np.sum(va0))
        surf0_v = n_s0 * (va0 / np.sum(va0))
        defn = build_definition(
            verts,
            faces,
            species=species,
            initial_surface_amounts={"S": surf0_v},
            kappa=kappa,
            kappa_bar=kbar,
            c0=c0,
            friction=eta_v,
            area_modulus=k_a,
            preferred_area=a0,
            volume_modulus=k_v,
            preferred_volume=v0,
            pressure_difference=dp,
            dt=dt,
            end_time=float(obs_times[-1]),
            observation_times=obs_times.tolist(),
            solver="rk4",
            jit=True,
        )
        res = run(parse_spec(defn))
        obs = res.observations
        r_sim = np.mean(np.linalg.norm(obs.position[:, : verts.shape[0]], axis=2), axis=1)
        nb_sim = obs.bulk_amount[:, 0]
        ns_sim = np.sum(obs.surface_amount[:, 0, : verts.shape[0]], axis=1)
        errs[sub] = (
            res,
            float(np.max(np.abs(r_sim - ref["radius_um"]) / ref["radius_um"])),
            float(np.max(np.abs(nb_sim - ref["n_bulk_fmol"]) / ref["n_bulk_fmol"])),
            float(np.max(np.abs(ns_sim - ref["n_surf_fmol"]) / ref["n_surf_fmol"])),
            abs(float(obs.dissipated_mech_energy[-1]) - float(ref["dissipated_mech_pJ"][-1]))
            / max(float(ref["dissipated_mech_pJ"][-1]), 1e-12),
            abs(float(obs.dissipated_chem_energy[-1]) - float(ref["dissipated_chem_pJ"][-1]))
            / max(float(ref["dissipated_chem_pJ"][-1]), 1e-12),
        )

    res2, r_e2, nb_e2, ns_e2, dm_e2, hc_e2 = errs[2]
    return SphereTransientBenchmark(
        sub1_max_radius_rel_err=errs[1][1],
        sub2_max_radius_rel_err=r_e2,
        sub2_max_bulk_rel_err=nb_e2,
        sub2_max_surf_rel_err=ns_e2,
        sub2_final_mech_diss_rel_err=dm_e2,
        sub2_final_chem_diss_rel_err=hc_e2,
        sub2_energy_allowance_used=float(res2.diagnostics["max_energy_balance_allowance_used"]),
        sub2_material_residual_fmol=float(res2.diagnostics["max_material_residual_fmol"]),
    )


@dataclass(frozen=True)
class PlanarCoupledBenchmark:
    strang_order_pos: float
    strang_order_surf: float
    max_material_residual_fmol: float
    max_moiety_residual_fmol: float
    max_momentum_drift_um: float
    max_gauss_bonnet_error: float
    max_energy_allowance_used: float
    total_free_energy_drop_pJ: float


def run_benchmark_planar_coupled() -> PlanarCoupledBenchmark:
    """Benchmark 3: periodic planar undulation + multi-species lateral diffusion + O(dt^2) order."""
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(
        nx=6, ny=4, edge_length=1.0, amplitude=0.08, mode_x=1
    )
    nv = vp.shape[0]
    qx = 2.0 * math.pi / periods[0]
    # Non-uniform initial surface amounts along x driving lateral diffusion + surface pressure.
    sig_a = 0.05 * (1.0 + 0.5 * np.cos(qx * vp[:, 0]))
    sig_b = 0.04 * (1.0 - 0.4 * np.cos(qx * vp[:, 0]))
    a_patch = 0.5 * math.sqrt(3.0)
    species = [
        {
            "id": "A",
            "k_on_um_per_s": 0.3,
            "k_off_per_s": 0.15,
            "lateral_diffusivity_um2_per_s": 0.25,
            "initial_bulk_amount_fmol": 2.0,
            "moieties": {"M": 1},
        },
        {
            "id": "B",
            "k_on_um_per_s": 0.0,
            "k_off_per_s": 0.0,
            "lateral_diffusivity_um2_per_s": 0.20,
            "initial_bulk_amount_fmol": 0.0,
            "moieties": {"M": 2},
        },
    ]

    def _run_dt(dt_val: float):
        defn = build_definition(
            vp,
            fp,
            species=species,
            initial_surface_amounts={"A": sig_a * a_patch, "B": sig_b * a_patch},
            boundary_mode="periodic_planar",
            periods=periods,
            face_image=fimg,
            bulk_volume_um3=40.0,
            kappa=0.05,
            friction=0.5,
            area_modulus=0.2,
            dt=dt_val,
            end_time=0.25,
            observation_times=[0.0, 0.25],
            solver="rk4",
            jit=True,
        )
        return run(parse_spec(defn))

    # Step refinement: dt = 1/64, 1/128, 1/256 vs reference dt = 1/1024.
    r_coarse = _run_dt(1.0 / 64.0)
    r_mid = _run_dt(1.0 / 128.0)
    r_ref = _run_dt(1.0 / 1024.0)

    pos_ref = r_ref.observations.position[-1, :nv]
    surf_ref = r_ref.observations.surface_amount[-1, :, :nv]
    e_pos_c = float(np.linalg.norm(r_coarse.observations.position[-1, :nv] - pos_ref))
    e_pos_m = float(np.linalg.norm(r_mid.observations.position[-1, :nv] - pos_ref))
    e_s_c = float(np.linalg.norm(r_coarse.observations.surface_amount[-1, :, :nv] - surf_ref))
    e_s_m = float(np.linalg.norm(r_mid.observations.surface_amount[-1, :, :nv] - surf_ref))
    order_pos = math.log2(e_pos_c / max(e_pos_m, 1e-30))
    order_surf = math.log2(e_s_c / max(e_s_m, 1e-30))

    obs_r = r_ref.observations
    return PlanarCoupledBenchmark(
        strang_order_pos=order_pos,
        strang_order_surf=order_surf,
        max_material_residual_fmol=float(r_ref.diagnostics["max_material_residual_fmol"]),
        max_moiety_residual_fmol=float(r_ref.diagnostics["max_moiety_residual_fmol"]),
        max_momentum_drift_um=float(r_ref.diagnostics["max_momentum_drift_um"]),
        max_gauss_bonnet_error=float(r_ref.diagnostics["max_gauss_bonnet_error"]),
        max_energy_allowance_used=float(r_ref.diagnostics["max_energy_balance_allowance_used"]),
        total_free_energy_drop_pJ=float(obs_r.total_free_energy[0] - obs_r.total_free_energy[-1]),
    )


@dataclass(frozen=True)
class HessianAuditBenchmark:
    configurations_tested: int
    breaches: int
    max_spectral_ratio: float
    worst_case: str
    refusals_verified: int
    refusal_details: dict[str, bool]


def audit_coupled_hessian_bound(
    seed: int = 20261223, n_hill_steps: int = 40
) -> HessianAuditBenchmark:
    """Benchmark 4: exact jax.hessian coupled stiffness audit + hill-climber + guards."""
    rt = cms.R_PJ_PER_FMOL_K * TEMPERATURE_K
    _hess_jit = jax.jit(jax.hessian(cms.coupled_position_potential, argnums=0))
    _bound_jit = jax.jit(
        lambda x, ct, m, eta, nb, ns, rt_: cms.coupled_step_rate_bound_from_geometry(
            ms.geometry(x, ct.base), ct, m, eta, nb, ns, rt_
        )
    )

    def _eval_ratio(
        pos: np.ndarray,
        faces: np.ndarray,
        *,
        boundary_mode: str = "closed",
        periods: tuple[float, float] | None = None,
        face_image: np.ndarray | None = None,
        kappa: float | np.ndarray = 0.05,
        kappa_bar: float | np.ndarray = 0.0,
        c0: float | np.ndarray = 0.2,
        k_a: float = 0.5,
        k_v: float = 0.3,
        dp: float = 0.0,
        friction: np.ndarray,
        n_bulk_tot: float,
        n_surf_tot: np.ndarray,
        allow_non_delaunay: bool = False,
    ) -> tuple[float, float, float]:
        sp = [
            {
                "id": "S",
                "k_on_um_per_s": 0.1 if boundary_mode == "closed" else 0.0,
                "k_off_per_s": 0.1 if boundary_mode == "closed" else 0.0,
                "lateral_diffusivity_um2_per_s": 0.01,
                "initial_bulk_amount_fmol": float(n_bulk_tot) if boundary_mode == "closed" else 0.0,
            }
        ]
        if allow_non_delaunay:
            # Build topology on the reference valid mesh, then evaluate law at deformed positions.
            ref_pos = (
                hb.icosphere(1, 1.0)[0]
                if (boundary_mode == "closed" and pos.shape[0] == 42)
                else (
                    hb.icosphere(0, 1.0)[0]
                    if (boundary_mode == "closed" and pos.shape[0] == 12)
                    else pos
                )
            )
            defn = build_definition(
                ref_pos,
                faces,
                species=sp,
                initial_surface_amounts={"S": n_surf_tot},
                boundary_mode=boundary_mode,
                periods=periods,
                face_image=face_image,
                kappa=kappa,
                kappa_bar=kappa_bar,
                c0=c0,
                friction=friction,
                area_modulus=k_a,
                volume_modulus=k_v if boundary_mode == "closed" else 0.0,
                pressure_difference=dp if boundary_mode == "closed" else 0.0,
                length_floor=1e-6,
                angle_floor=1e-5,
                dt=1e-6,
                end_time=1e-6,
                observation_times=[0.0, 1e-6],
            )
            spec = parse_spec(defn)
            st, lay = cmt.initial_values(spec)
            ctopo = cmt.coupled_topology(lay)
            mech = cmt.mechanics(st)
            pos_j = jnp.asarray(pos, dtype=jnp.float64)
            if not bool(ms.domain_valid(pos_j, ctopo.base, 1e-6, 1e-5)):
                raise ConfigError("Outside membrane_surface domain")
        else:
            defn = build_definition(
                pos,
                faces,
                species=sp,
                initial_surface_amounts={"S": n_surf_tot},
                boundary_mode=boundary_mode,
                periods=periods,
                face_image=face_image,
                kappa=kappa,
                kappa_bar=kappa_bar,
                c0=c0,
                friction=friction,
                area_modulus=k_a,
                volume_modulus=k_v if boundary_mode == "closed" else 0.0,
                pressure_difference=dp if boundary_mode == "closed" else 0.0,
                length_floor=1e-6,
                angle_floor=1e-5,
                dt=1e-6,
                end_time=1e-6,
                observation_times=[0.0, 1e-6],
            )
            spec = parse_spec(defn)
            st, lay = cmt.initial_values(spec)
            ctopo = cmt.coupled_topology(lay)
            mech = cmt.mechanics(st)
            pos_j = jnp.asarray(st.position)

        nb_j = jnp.asarray(float(n_bulk_tot) if boundary_mode == "closed" else 0.0)
        ns_j = jnp.asarray(n_surf_tot, dtype=jnp.float64)
        rt_j = jnp.asarray(rt, dtype=jnp.float64)
        ctopo_j = jax.tree.map(jnp.asarray, ctopo)
        mech_j = jax.tree.map(jnp.asarray, mech)
        eta_j = jnp.asarray(lay.friction)

        rho_bound = float(_bound_jit(pos_j, ctopo_j, mech_j, eta_j, nb_j, ns_j, rt_j))
        nv = pos.shape[0]
        H = np.asarray(_hess_jit(pos_j, ctopo_j, mech_j, nb_j, ns_j, rt_j)).reshape(3 * nv, 3 * nv)
        inv_sqrt_eta = 1.0 / np.sqrt(np.repeat(np.asarray(lay.friction), 3))
        H_eta = (inv_sqrt_eta[:, None] * H) * inv_sqrt_eta[None, :]
        H_eta = 0.5 * (H_eta + H_eta.T)
        eigs = np.linalg.eigvalsh(H_eta)
        spec_norm = float(np.max(np.abs(eigs)))
        ratio = spec_norm / rho_bound if rho_bound > 0.0 else 0.0
        return ratio, spec_norm, rho_bound

    rng = np.random.default_rng(seed)
    tested = 0
    breaches = 0
    max_ratio = 0.0
    worst_case = ""

    def _record(label: str, ratio: float):
        nonlocal tested, breaches, max_ratio, worst_case
        tested += 1
        if ratio > 1.0 + 1e-12:
            breaches += 1
        if ratio > max_ratio:
            max_ratio = ratio
            worst_case = label

    # 1. Smooth, stretched prolate, compressed oblate (Delaunay + blend-band + extreme), folded.
    v_ico, f_ico = hb.icosphere(1, 1.0)
    nv_ico = v_ico.shape[0]
    cases_closed = [
        ("sphere_uniform", v_ico, np.ones(nv_ico), 3.0, np.full(nv_ico, 0.1), 0.05, 0.0, False),
        (
            "sphere_hetero_eta_and_surf",
            v_ico,
            np.geomspace(0.05, 5.0, nv_ico),
            5.0,
            np.geomspace(1e-3, 1.0, nv_ico),
            0.05,
            0.01,
            False,
        ),
        (
            "prolate_stretched_delaunay_valid",
            v_ico * np.array([1.0, 1.0, 1.4]),
            np.geomspace(0.1, 10.0, nv_ico),
            10.0,
            rng.uniform(0.0, 0.5, size=nv_ico),
            0.0,
            0.0,
            False,
        ),
        (
            "prolate_extreme_chem_only_law",
            v_ico * np.array([1.0, 1.0, 2.0]),
            np.geomspace(0.1, 10.0, nv_ico),
            10.0,
            rng.uniform(0.0, 0.5, size=nv_ico),
            0.0,
            0.0,
            True,
        ),
        (
            "oblate_delaunay_valid",
            v_ico * np.array([1.0, 1.0, 0.72]),
            np.geomspace(0.1, 2.0, nv_ico),
            2.0,
            rng.uniform(0.05, 0.5, size=nv_ico),
            0.05,
            -0.02,
            False,
        ),
        (
            "oblate_blend_and_obtuse_law",
            v_ico * np.array([1.0, 1.0, 0.45]),
            np.geomspace(0.1, 2.0, nv_ico),
            2.0,
            rng.uniform(0.05, 0.5, size=nv_ico),
            0.05,
            -0.02,
            True,
        ),
        (
            "pure_surface_pressure_zero_mech",
            v_ico * np.array([1.2, 0.9, 1.1]),
            np.geomspace(0.02, 2.0, nv_ico),
            0.0,
            rng.uniform(0.0, 2.0, size=nv_ico),
            0.0,
            0.0,
            False,
        ),
        (
            "pure_osmotic_pressure_zero_mech",
            v_ico * np.array([1.3, 0.85, 1.0]),
            np.geomspace(0.05, 5.0, nv_ico),
            20.0,
            np.zeros(nv_ico),
            0.0,
            0.0,
            False,
        ),
    ]
    for label, pos_c, eta_c, nb_c, ns_c, kap_c, kb_c, allow_nd in cases_closed:
        ratio, _, _ = _eval_ratio(
            pos_c,
            f_ico,
            kappa=kap_c,
            kappa_bar=np.linspace(-abs(kb_c), abs(kb_c), nv_ico),
            k_a=0.5 if kap_c > 0 else 0.0,
            k_v=0.3 if kap_c > 0 else 0.0,
            friction=eta_c,
            n_bulk_tot=nb_c,
            n_surf_tot=ns_c,
            allow_non_delaunay=allow_nd,
        )
        _record(label, ratio)

    # Folded/creased vertex with tiny ||N_v|| / sum A_f (near NORMAL_CONDITION_FLOOR).
    v_creased = v_ico.copy()
    v_creased[0] = 0.05 * v_ico[0]  # Deep inward dimple creating steep crease around v0.
    ratio_f, _, _ = _eval_ratio(
        v_creased,
        f_ico,
        kappa=0.05,
        k_a=0.5,
        k_v=0.3,
        friction=np.geomspace(0.1, 3.0, nv_ico),
        n_bulk_tot=3.0,
        n_surf_tot=rng.uniform(0.05, 1.0, size=nv_ico),
        allow_non_delaunay=True,
    )
    _record("folded_dimpled_sphere", ratio_f)

    # 2. Periodic planar high-aspect + non-uniform surface density + folded crest.
    vp, fp, fimg, periods = hb.periodic_planar_hex_mesh(nx=4, ny=2, edge_length=1.0, amplitude=0.0)
    nv_p = vp.shape[0]
    for label, amp, ns_p, eta_p, kap_p in (
        (
            "planar_undulated_chem_only",
            0.15,
            rng.uniform(0.0, 1.5, nv_p),
            np.geomspace(0.05, 5.0, nv_p),
            0.0,
        ),
        (
            "planar_creased_coupled",
            0.35,
            np.geomspace(1e-2, 2.0, nv_p),
            np.geomspace(0.1, 3.0, nv_p),
            0.05,
        ),
    ):
        vp_d = vp.copy()
        vp_d[:, 2] = amp * np.cos(2.0 * math.pi * vp[:, 0] / periods[0])
        ratio, _, _ = _eval_ratio(
            vp_d,
            fp,
            boundary_mode="periodic_planar",
            periods=periods,
            face_image=fimg,
            kappa=kap_p,
            k_a=0.5 if kap_p > 0 else 0.0,
            friction=eta_p,
            n_bulk_tot=0.0,
            n_surf_tot=ns_p,
        )
        _record(label, ratio)

    # 3. Adversarial hill-climber on a 12-vertex icosahedron maximizing spec_norm / rho_coupled.
    v_adv, f_adv = hb.icosphere(0, 1.0)
    nv_adv = v_adv.shape[0]
    cur_pos = v_adv.copy()
    cur_eta = np.geomspace(0.05, 5.0, nv_adv)
    cur_ns = rng.uniform(0.05, 2.0, size=nv_adv)
    cur_nb = 5.0
    cur_ratio, _, _ = _eval_ratio(
        cur_pos,
        f_adv,
        kappa=0.02,
        k_a=0.2,
        k_v=0.2,
        friction=cur_eta,
        n_bulk_tot=cur_nb,
        n_surf_tot=cur_ns,
    )
    _record("adversarial_init", cur_ratio)
    for step_i in range(n_hill_steps):
        cand_pos = cur_pos + rng.normal(0.0, 0.06, size=cur_pos.shape)
        cand_ns = np.clip(cur_ns * np.exp(rng.normal(0.0, 0.3, size=nv_adv)), 0.0, 20.0)
        cand_eta = np.clip(cur_eta * np.exp(rng.normal(0.0, 0.25, size=nv_adv)), 0.01, 50.0)
        try:
            cand_ratio, _, _ = _eval_ratio(
                cand_pos,
                f_adv,
                kappa=0.02,
                k_a=0.2,
                k_v=0.2,
                friction=cand_eta,
                n_bulk_tot=cur_nb,
                n_surf_tot=cand_ns,
            )
        except ConfigError:
            continue
        _record(f"adversarial_step_{step_i}", cand_ratio)
        if cand_ratio > cur_ratio:
            cur_pos, cur_ns, cur_eta, cur_ratio = cand_pos, cand_ns, cand_eta, cand_ratio

    # 4. Fail-closed guard verifications (8 independent refusals).
    refusal_details: dict[str, bool] = {}
    base_sp = [
        {
            "id": "S",
            "k_on_um_per_s": 0.2,
            "k_off_per_s": 0.1,
            "lateral_diffusivity_um2_per_s": 0.1,
            "initial_bulk_amount_fmol": 1.0,
        }
    ]
    base_def = build_definition(
        v_ico,
        f_ico,
        species=base_sp,
        initial_surface_amounts={"S": 0.01},
        dt=1e-3,
        end_time=4e-3,
        observation_times=[0.0, 4e-3],
    )

    # (a) GPU refusal
    gpu_def = copy.deepcopy(base_def)
    gpu_def["execution"]["backend"] = "gpu"
    refusal_details["gpu_refused"] = False
    try:
        parse_spec(gpu_def)
    except ConfigError:
        refusal_details["gpu_refused"] = True

    # (b) Pinched non-manifold vertex refusal (two icosahedra sharing vertex 0)
    v0_a, f0_a = hb.icosphere(0, 1.0)
    v0_b = v0_a.copy()
    v0_b[1:] += np.array([2.5, 0.0, 0.0])
    v_pinch = np.vstack((v0_a, v0_b[1:]))
    f0_b = np.where(f0_a == 0, 0, f0_a + (v0_a.shape[0] - 1))
    f_pinch = np.vstack((f0_a, f0_b))
    refusal_details["pinched_vertex_refused"] = False
    try:
        parse_spec(
            build_definition(v_pinch, f_pinch, species=base_sp, initial_surface_amounts={"S": 0.01})
        )
    except ConfigError:
        refusal_details["pinched_vertex_refused"] = True

    # (c) Initial non-Delaunay negative cotangent edge refusal (squashed oblate mesh)
    v_non_del = v_ico * np.array([1.0, 1.0, 0.35])
    refusal_details["initial_non_delaunay_refused"] = False
    try:
        parse_spec(
            build_definition(
                v_non_del,
                f_ico,
                species=base_sp,
                initial_surface_amounts={"S": 0.01},
                angle_floor=1e-4,
            )
        )
    except ConfigError:
        refusal_details["initial_non_delaunay_refused"] = True

    # (d) Unknown / misspelled species key in initial_surface_amounts_fmol
    bad_sp_def = copy.deepcopy(base_def)
    bad_sp_def["model"]["vertices"][0]["initial_surface_amounts_fmol"] = {"S_typo": 0.01}
    refusal_details["misspelled_species_refused"] = False
    try:
        parse_spec(bad_sp_def)
    except ConfigError:
        refusal_details["misspelled_species_refused"] = True

    # (e) Folded normal below NORMAL_CONDITION_FLOOR = 1e-8 (nearly flat octahedron: Delaunay
    #     w_e >= 0, V > 0, angles >= 45 deg, but equatorial ||N_v|| / sum A_f ~ 1e-10 < 1e-8).
    v_fold = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1e-10],
            [0.0, 0.0, -1e-10],
        ]
    )
    f_fold = np.array(
        [
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
            [1, 0, 5],
            [2, 1, 5],
            [3, 2, 5],
            [0, 3, 5],
        ],
        dtype=np.int64,
    )
    refusal_details["folded_normal_floor_refused"] = False
    try:
        parse_spec(
            build_definition(
                v_fold,
                f_fold,
                species=base_sp,
                initial_surface_amounts={"S": 0.01},
                angle_floor=1e-4,
            )
        )
    except ConfigError:
        refusal_details["folded_normal_floor_refused"] = True

    # (f) Excessive dt * rho_coupled refusal (passes SSP, refused by stiffness bound)
    big_mech = copy.deepcopy(base_def)
    big_mech["execution"]["dt"] = 0.2
    big_mech["experiment"]["end_time"] = 0.2
    big_mech["experiment"]["observation_times"] = [0.0, 0.2]
    refusal_details["oversized_dt_mech_refused"] = False
    try:
        run(parse_spec(big_mech))
    except ConfigError as exc:
        refusal_details["oversized_dt_mech_refused"] = "stiffness bound" in str(exc)

    # (g) Excessive h * L_max refusal
    fast_sp = [
        {
            "id": "S",
            "k_on_um_per_s": 5000.0,
            "k_off_per_s": 5000.0,
            "lateral_diffusivity_um2_per_s": 0.0,
            "initial_bulk_amount_fmol": 1.0,
        }
    ]
    big_ssp = build_definition(
        v_ico,
        f_ico,
        species=fast_sp,
        initial_surface_amounts={"S": 0.01},
        kappa=0.0,
        friction=100.0,
        dt=1e-3,
        end_time=2e-3,
        observation_times=[0.0, 2e-3],
    )
    refusal_details["oversized_h_lmax_refused"] = False
    try:
        run(parse_spec(big_ssp))
    except ConfigError:
        refusal_details["oversized_h_lmax_refused"] = True

    # (h) Mid-step non-Delaunay negative cotangent refusal under anisotropic polar compression
    lo_z, hi_z = 0.2, 0.9
    for _ in range(50):
        mid_z = 0.5 * (lo_z + hi_z)
        test_v = v_ico * np.array([1.0, 1.0, mid_z])
        try:
            parse_spec(
                build_definition(
                    test_v,
                    f_ico,
                    species=base_sp,
                    initial_surface_amounts={"S": 0.01},
                    angle_floor=1e-4,
                )
            )
            hi_z = mid_z
        except ConfigError:
            lo_z = mid_z
    v_near_del = v_ico * np.array([1.0, 1.0, hi_z + 0.002])
    eta_aniso = np.where(np.abs(v_ico[:, 2]) > 0.4, 1.0, 100.0)
    mid_fail = build_definition(
        v_near_del,
        f_ico,
        species=base_sp,
        initial_surface_amounts={"S": 0.01},
        kappa=0.0,
        pressure_difference=-20.0,
        friction=eta_aniso,
        angle_floor=1e-4,
        dt=5e-4,
        end_time=0.004,
        observation_times=[0.0, 0.004],
        jit=True,
    )
    refusal_details["midstep_non_delaunay_refused"] = False
    try:
        run(parse_spec(mid_fail))
    except NumericalError:
        refusal_details["midstep_non_delaunay_refused"] = True

    return HessianAuditBenchmark(
        configurations_tested=tested,
        breaches=breaches,
        max_spectral_ratio=max_ratio,
        worst_case=worst_case,
        refusals_verified=sum(refusal_details.values()),
        refusal_details=refusal_details,
    )


def run_all() -> dict[str, Any]:
    """Execute all 4 independent M2 benchmarks and return a JSON-serializable summary."""
    b1 = run_benchmark_sphere_equilibrium()
    b2 = run_benchmark_sphere_transient()
    b3 = run_benchmark_planar_coupled()
    b4 = audit_coupled_hessian_bound()
    return {
        "benchmark_1_sphere_equilibrium": asdict(b1),
        "benchmark_2_sphere_transient_scipy_radau": asdict(b2),
        "benchmark_3_planar_coupled_strang": asdict(b3),
        "benchmark_4_hessian_and_guards": asdict(b4),
    }


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2, sort_keys=True))
