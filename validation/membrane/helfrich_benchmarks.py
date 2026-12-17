"""Independent mathematical references for cells.model.triangulated_membrane_mechanics@1.

Zero external GPL/copyleft simulator dependencies and zero network dependencies (D308/D430/D454).

Benchmarks implemented:
1. Analytical sphere Helfrich energy 8 pi kappa (1 - C0 R / 2)^2 + 4 pi kappa_bar, discrete
   Gauss-Bonnet sum Theta_v = 4 pi, and exact Laplace-Hooke equilibrium radius under DeltaP.
2. Analytical Clifford/Willmore torus minimum E_bend = 2 kappa W = 4 pi^2 kappa (Willmore energy
   W = int H^2 dA = 2 pi^2) at R/r = sqrt(2) (chi = 0) and overdamped relaxation from R/r = 1.75.
3. Periodic rectangular equilateral planar sheet small-amplitude relaxation dispersion
   omega(q) = kappa q^4 / eta_surf (chi = 0).
4. Completely independent SciPy continuum axisymmetric Helfrich variational solver (Gauss-Legendre
   quadrature over arc-length tangent angle psi(u), zero triangulated-mesh code) benchmarked
   against relaxed prolate (v0 = 0.80) and oblate/discoid (v0 = 0.65) triangulated vesicles.
5. Synthetic localized spontaneous-curvature inclusion (BUD-like patch) verifying pure-host
   membrane_morphometrics.localize_discrepancy separation (AUROC / KS) and explicit (kappa, xi)
   degeneracy corridor reporting via scan_kappa_xi_degeneracy.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import optimize

from cells.analysis import membrane_morphometrics as morph
from cells.definitions.specs import parse_spec
from cells.execution.runner import run

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------ mesh builders


def icosphere(subdivisions: int = 2, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented Loop-subdivided icosahedron projected onto a sphere of radius R."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_faces = []
        for a, b, c in faces:
            mids = []
            for p_idx, q_idx in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                key = (p_idx, q_idx) if p_idx < q_idx else (q_idx, p_idx)
                idx = mid_cache.get(key)
                if idx is None:
                    m = 0.5 * (new_verts[p_idx] + new_verts[q_idx])
                    m = m / np.linalg.norm(m)
                    idx = len(new_verts)
                    new_verts.append(m)
                    mid_cache[key] = idx
                mids.append(idx)
            ab, bc, ca = mids
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)

    verts = verts * float(radius)
    # Enforce outward orientation (positive signed volume).
    cross_prod = np.cross(verts[faces[:, 1]], verts[faces[:, 2]])
    vol = np.sum(np.sum(verts[faces[:, 0]] * cross_prod, axis=1)) / 6.0
    if vol < 0.0:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def torus_mesh(
    nu: int = 16,
    nv: int = 12,
    major_radius: float = math.sqrt(2.0),
    minor_radius: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented staggered-ring triangulation of a torus (avoids 90-degree quads)."""
    if nv % 2 != 0:
        raise ValueError("nv must be even for staggered periodic ring closure")
    verts = np.zeros((nu * nv, 3), dtype=np.float64)
    for j in range(nv):
        v_ang = TWO_PI * j / nv
        shift = 0.5 if (j % 2 == 1) else 0.0
        for i in range(nu):
            u_ang = TWO_PI * (i + shift) / nu
            r = major_radius + minor_radius * math.cos(v_ang)
            idx = j * nu + i
            verts[idx] = (r * math.cos(u_ang), r * math.sin(u_ang), minor_radius * math.sin(v_ang))

    faces = []
    for j in range(nv):
        jn = (j + 1) % nv
        for i in range(nu):
            inext = (i + 1) % nu
            v00 = j * nu + i
            v10 = j * nu + inext
            v01 = jn * nu + i
            v11 = jn * nu + inext
            if j % 2 == 0:
                faces.append((v00, v10, v01))
                faces.append((v10, v11, v01))
            else:
                faces.append((v00, v10, v11))
                faces.append((v00, v11, v01))
    faces_arr = np.asarray(faces, dtype=np.int64)
    vol = (
        np.sum(
            np.sum(
                verts[faces_arr[:, 0]] * np.cross(verts[faces_arr[:, 1]], verts[faces_arr[:, 2]]),
                axis=1,
            )
        )
        / 6.0
    )
    if vol < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]]
    return verts, faces_arr


def periodic_planar_hex_mesh(
    nx: int = 8,
    ny: int = 4,
    edge_length: float = 1.0,
    amplitude: float = 0.0,
    mode_x: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Periodic rectangular equilateral-triangle sheet in (x, y) with z(x) = a cos(2 pi m x / Lx).

    Every triangle in the flat state is exact 60-60-60 equilateral with area sqrt(3)/4 * h^2 and
    uniform Voronoi dual vertex area sqrt(3)/2 * h^2. Returns (verts, faces, face_image, (Lx, Ly)).
    """
    h = float(edge_length)
    dy = 0.5 * math.sqrt(3.0) * h
    n_rows = 2 * ny
    lx = nx * h
    ly = n_rows * dy
    qx = TWO_PI * mode_x / lx

    verts = np.zeros((nx * n_rows, 3), dtype=np.float64)
    for j in range(n_rows):
        x_off = 0.5 * h if (j % 2 == 1) else 0.0
        for i in range(nx):
            x = i * h + x_off
            y = j * dy
            z = float(amplitude) * math.cos(qx * x)
            verts[j * nx + i] = (x, y, z)

    def idx_and_img(i_raw: int, j_raw: int) -> tuple[int, tuple[int, int]]:
        ix, i_mod = divmod(i_raw, nx)
        iy, j_mod = divmod(j_raw, n_rows)
        return j_mod * nx + i_mod, (ix, iy)

    faces = []
    face_images = []
    for j in range(n_rows):
        for i in range(nx):
            if j % 2 == 0:
                tri_specs = (
                    ((i, j), (i + 1, j), (i, j + 1)),
                    ((i + 1, j), (i + 1, j + 1), (i, j + 1)),
                )
            else:
                tri_specs = (
                    ((i, j), (i + 1, j), (i + 1, j + 1)),
                    ((i, j), (i + 1, j + 1), (i, j + 1)),
                )
            for c0, c1, c2 in tri_specs:
                v0, im0 = idx_and_img(*c0)
                v1, im1 = idx_and_img(*c1)
                v2, im2 = idx_and_img(*c2)
                rel1 = (im1[0] - im0[0], im1[1] - im0[1])
                rel2 = (im2[0] - im0[0], im2[1] - im0[1])
                faces.append((v0, v1, v2))
                face_images.append(((0, 0), rel1, rel2))

    return (
        verts,
        np.asarray(faces, dtype=np.int64),
        np.asarray(face_images, dtype=np.int64),
        (lx, ly),
    )


def build_definition(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    boundary_mode: str = "closed",
    periods: tuple[float, float] | None = None,
    face_image: np.ndarray | None = None,
    kappa: float | np.ndarray = 1.0,
    kappa_bar: float | np.ndarray = 0.0,
    c0: float | np.ndarray = 0.0,
    friction: float | np.ndarray = 1.0,
    area_modulus: float = 0.0,
    preferred_area: float | None = None,
    volume_modulus: float = 0.0,
    preferred_volume: float | None = None,
    pressure_difference: float = 0.0,
    length_floor: float = 1e-3,
    angle_floor: float = 0.05,
    end_time: float = 1.0,
    observation_times: list[float] | None = None,
    dt: float = 1e-3,
    solver: str = "rk4",
    jit: bool = True,
    parameter_controls: list[dict] | None = None,
    extra_vertex_pad: int = 0,
    extra_face_pad: int = 0,
    extra_edge_pad: int = 0,
) -> dict:
    """Build a valid cells.model.triangulated_membrane_mechanics@1 definition dictionary."""
    nv = verts.shape[0]
    nf = faces.shape[0]
    info = morph.analyze_mesh(
        verts,
        faces,
        boundary_mode=boundary_mode,
        periods=periods,
        face_image=face_image,
        n_eigenvalues=2,
    )
    ne = info.edge_count

    def _per_v(val):
        arr = np.asarray(val, dtype=np.float64)
        return np.full(nv, float(arr)) if arr.ndim == 0 else arr

    kv, kbv, c0v, etav = _per_v(kappa), _per_v(kappa_bar), _per_v(c0), _per_v(friction)
    a0 = info.total_area if preferred_area is None else float(preferred_area)
    v0 = (
        None
        if boundary_mode == "periodic_planar"
        else (info.enclosed_volume if preferred_volume is None else float(preferred_volume))
    )

    face_rows = []
    for f_idx in range(nf):
        row = {
            "id": f"f{f_idx}",
            "vertices": [f"v{int(faces[f_idx, k])}" for k in range(3)],
        }
        if boundary_mode == "periodic_planar":
            im = np.zeros((3, 2), dtype=int) if face_image is None else face_image[f_idx]
            row["image"] = [[int(im[k, 0]), int(im[k, 1])] for k in range(3)]
        face_rows.append(row)

    controls = parameter_controls or [
        {
            "time": 0.0,
            "bending_modulus": {},
            "gaussian_modulus": {},
            "spontaneous_curvature": {},
        }
    ]
    obs_times = [0.0, float(end_time)] if observation_times is None else list(observation_times)
    max_steps = max(int(math.ceil(end_time / dt)) + 64, 1024)

    return {
        "schema_version": 1,
        "model": {
            "id": "cells.model.triangulated_membrane_mechanics@1",
            "units": "reduced",
            "boundary_mode": boundary_mode,
            "periods": list(periods) if periods is not None else None,
            "length_floor": float(length_floor),
            "angle_floor": float(angle_floor),
            "area_modulus": float(area_modulus),
            "preferred_area": float(a0),
            "volume_modulus": float(volume_modulus),
            "preferred_volume": v0,
            "pressure_difference": float(pressure_difference),
            "vertices": [
                {
                    "id": f"v{i}",
                    "position": [float(verts[i, 0]), float(verts[i, 1]), float(verts[i, 2])],
                    "friction": float(etav[i]),
                    "bending_modulus": float(kv[i]),
                    "gaussian_modulus": float(kbv[i]),
                    "spontaneous_curvature": float(c0v[i]),
                }
                for i in range(nv)
            ],
            "faces": face_rows,
        },
        "experiment": {
            "end_time": float(end_time),
            "observation_times": obs_times,
            "parameter_controls": controls,
        },
        "execution": {
            "dt": float(dt),
            "capacity": nf + int(extra_face_pad),
            "vertex_capacity": nv + int(extra_vertex_pad),
            "edge_capacity": ne + int(extra_edge_pad),
            "jit": bool(jit),
            "max_steps": max_steps,
            "max_trace_bytes": 1 << 28,
            "backend": "cpu",
            "precision": "float64",
            "solver": solver,
        },
    }


# ---------------------------------------------------------- independent SciPy axisymmetric solver


@dataclass(frozen=True)
class AxisymmetricSolution:
    """Independent continuum axisymmetric Helfrich minimum (zero triangulated-mesh code)."""

    branch: str
    reduced_volume: float
    c0_reduced: float  # C0 * R_A where R_A = sqrt(A / (4 pi))
    reduced_bending_energy: float  # E_bend / (8 pi kappa)
    aspect_ratio: float  # Z_span / (2 * r_max)
    success: bool


def solve_axisymmetric_helfrich(
    reduced_volume: float,
    *,
    branch: str = "prolate",
    c0_reduced: float = 0.0,
    n_modes: int = 6,
    n_quad: int = 96,
) -> AxisymmetricSolution:
    """Solve continuum axisymmetric Helfrich minimum at fixed (A=4 pi, V=4/3 pi v) in SciPy.

    Parametrizes equatorial-symmetric arc-length tangent angle on u = s / L in [0, 1] as
        psi(u) = pi u + sum_{m=1}^{n_modes} c_m sin(2 m pi u),
    integrating dr/du = L cos(psi), dz/du = -L sin(psi) by spectral Gauss-Legendre quadrature.
    Completely independent of Cells' 3-D triangulated mesh implementation.
    """
    if not 0.35 <= reduced_volume <= 0.999:
        raise ValueError("reduced_volume should be in [0.35, 0.999]")
    n_quad_eff = max(int(n_quad), 6 * int(n_modes))
    nodes, weights = np.polynomial.legendre.leggauss(n_quad_eff)
    u = 0.5 * (nodes + 1.0)
    w = 0.5 * weights

    # Precompute cumulative spectral integration matrix on Gauss-Legendre nodes via exact
    # Legendre antiderivatives on [-1, 1] for r(u) = L * int_0^u cos(psi(t)) dt.
    leg_v = np.polynomial.legendre.legvander(nodes, n_quad_eff - 1)
    # Integral of P_k(t) from -1 to x:
    # k=0: x + 1; k>=1: (P_{k+1}(x) - P_{k-1}(x)) / (2k + 1).
    p_all = np.polynomial.legendre.legvander(nodes, n_quad_eff)
    int_v = np.zeros_like(leg_v)
    int_v[:, 0] = nodes + 1.0
    for k in range(1, n_quad_eff):
        int_v[:, k] = (p_all[:, k + 1] - p_all[:, k - 1]) / (2.0 * k + 1.0)
    # Operator mapping function values at Gauss-Legendre nodes -> integral from u=0 to u_i.
    int_op = 0.5 * (int_v @ np.linalg.solve(leg_v, np.eye(n_quad_eff)))

    modes = 2 * np.arange(1, n_modes + 1, dtype=np.float64)
    sin_basis = np.sin(np.outer(u, modes * math.pi))
    cos_basis = np.cos(np.outer(u, modes * math.pi)) * (modes * math.pi)[None, :]

    target_area = 4.0 * math.pi
    target_vol = (4.0 / 3.0) * math.pi * float(reduced_volume)

    def eval_profile(params):
        length = params[0]
        coeffs = params[1:]
        psi = math.pi * u + sin_basis @ coeffs
        dpsi_du = math.pi + cos_basis @ coeffs
        r = length * (int_op @ np.cos(psi))
        z = -length * (int_op @ np.sin(psi))
        c1 = dpsi_du / length
        # Keep the bending integrand strictly non-negative on infeasible r <= 0 trial steps
        # while evaluating the exact L'Hopital pole limit c2 -> c1 where both r and sin(psi) -> 0.
        r_floor = 1e-8
        r_pos = np.maximum(r, r_floor)
        near_pole = (np.abs(r) < 1e-6) & (np.abs(np.sin(psi)) < 1e-5)
        c2 = np.where(near_pole, c1, np.sin(psi) / r_pos)
        neg_r = np.minimum(r, 0.0)
        neg_penalty = 1e4 * float(np.dot(w, neg_r * neg_r))
        area = TWO_PI * length * float(np.dot(w, r))
        vol = math.pi * length * float(np.dot(w, r * r * np.sin(psi)))
        e_red = (length / 8.0) * float(
            np.dot(w, r_pos * (c1 + c2 - float(c0_reduced)) ** 2)
        ) + neg_penalty
        return e_red, area, vol, r, z

    # Seed prolate (c_1 > 0) vs oblate (c_1 < 0).
    c_init = np.zeros(n_modes, dtype=np.float64)
    c_init[0] = 0.35 if branch == "prolate" else -0.45
    l_init = math.pi * (1.15 if branch == "prolate" else 1.05)
    x0 = np.concatenate(([l_init], c_init))

    constraints = (
        {"type": "eq", "fun": lambda p: eval_profile(p)[1] - target_area},
        {"type": "eq", "fun": lambda p: eval_profile(p)[2] - target_vol},
        {"type": "ineq", "fun": lambda p: float(np.min(eval_profile(p)[3])) + 1e-9},
    )
    bounds = [(1.5, 8.0)] + [(-1.8, 1.8)] * n_modes
    res = optimize.minimize(
        lambda p: eval_profile(p)[0],
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": 400},
    )
    e_red, area, vol, r, z = eval_profile(res.x)
    z_span = float(np.max(z) - np.min(z))
    aspect = float(z_span / (2.0 * max(float(np.max(r)), 1e-12)))
    ok = bool(
        res.success
        and abs(area - target_area) < 1e-6
        and abs(vol - target_vol) < 1e-6
        and np.min(r) >= -1e-7
    )
    return AxisymmetricSolution(
        branch=branch,
        reduced_volume=float(reduced_volume),
        c0_reduced=float(c0_reduced),
        reduced_bending_energy=float(e_red),
        aspect_ratio=aspect,
        success=ok,
    )


# ------------------------------------------------------------------ benchmark suite


def run_all_benchmarks() -> dict:
    """Run all five independent benchmarks and return structured quantitative metrics."""
    results: dict = {}

    # 1. Analytical sphere + Gauss-Bonnet + Laplace-Hooke equilibrium
    sphere_rows = []
    kappa, kbar, c0, radius = 2.0, -0.5, 0.4, 1.25
    exact_sphere = 8.0 * math.pi * kappa * (1.0 - 0.5 * c0 * radius) ** 2 + 4.0 * math.pi * kbar
    for sub in (1, 2, 3):
        v, f = icosphere(sub, radius)
        e_tot, _, _, _, _ = morph.helfrich_energy_numpy(v, f, kappa=kappa, kappa_bar=kbar, c0=c0)
        info = morph.analyze_mesh(v, f, n_eigenvalues=10)
        sphere_rows.append(
            {
                "subdivisions": sub,
                "vertices": int(v.shape[0]),
                "energy": e_tot,
                "exact_energy": exact_sphere,
                "rel_error": abs(e_tot - exact_sphere) / abs(exact_sphere),
                "gauss_bonnet_residual": info.gauss_bonnet_residual,
                "area_partition_residual": info.area_partition_residual,
                "lb_l1_mean": float(np.mean(info.laplace_beltrami_eigenvalues[1:4])),
                "lb_l1_exact": 2.0 / (radius * radius),
            }
        )

    # Laplace pressure balance on an icosphere: 2 K_A (A/A0 - 1) / R = DeltaP.
    vs, fs = icosphere(2, 1.0)
    info_s = morph.analyze_mesh(vs, fs, n_eigenvalues=2)
    ka_lp, dp_lp = 40.0, 4.0
    a0_lp = info_s.total_area
    r_eff0 = math.sqrt(a0_lp / (4.0 * math.pi))
    r_exact_laplace = float(
        optimize.brentq(
            lambda r: 2.0 * ka_lp * ((r / r_eff0) ** 2 - 1.0) / r - dp_lp, 0.5, 2.0
        )
    )
    laplace_def = build_definition(
        vs,
        fs,
        kappa=0.0,
        area_modulus=ka_lp,
        preferred_area=a0_lp,
        pressure_difference=dp_lp,
        end_time=0.6,
        observation_times=[0.0, 0.6],
        dt=5e-4,
        solver="rk4",
    )
    laplace_res = run(parse_spec(laplace_def))
    r_sim_laplace = math.sqrt(float(laplace_res.observations.total_area[-1]) / (4.0 * math.pi))
    results["sphere"] = {
        "convergence": sphere_rows,
        "laplace_radius_exact": r_exact_laplace,
        "laplace_radius_sim": r_sim_laplace,
        "laplace_rel_error": abs(r_sim_laplace - r_exact_laplace) / r_exact_laplace,
        "laplace_energy_residual": float(laplace_res.diagnostics["max_energy_balance_residual"]),
    }

    # 2. Clifford/Willmore torus (R/r = sqrt(2), W = int H^2 dA = 2 pi^2 => E_bend = 4 pi^2 kappa)
    willmore_exact = 4.0 * (math.pi**2)
    torus_conv = []
    for nu, nv in ((16, 12), (24, 16), (32, 24)):
        vt, ft = torus_mesh(nu, nv, major_radius=math.sqrt(2.0), minor_radius=1.0)
        et, _, _, _, _ = morph.helfrich_energy_numpy(vt, ft, kappa=1.0)
        mt = morph.analyze_mesh(vt, ft, n_eigenvalues=4)
        torus_conv.append(
            {
                "grid": f"{nu}x{nv}",
                "helfrich_energy": et,
                "exact_helfrich_willmore": willmore_exact,
                "willmore_W": 0.5 * et,
                "exact_willmore_W": 2.0 * (math.pi**2),
                "rel_error": abs(et - willmore_exact) / willmore_exact,
                "gauss_bonnet_residual": mt.gauss_bonnet_residual,
            }
        )
    vt0, ft0 = torus_mesh(16, 12, major_radius=1.75, minor_radius=1.0)
    torus_def = build_definition(
        vt0,
        ft0,
        kappa=1.0,
        end_time=0.04,
        observation_times=[0.0, 0.04],
        dt=1e-4,
        solver="rk4",
    )
    torus_run = run(parse_spec(torus_def))
    results["willmore_torus"] = {
        "convergence": torus_conv,
        "perturbed_initial_energy": float(torus_run.observations.energy[0]),
        "perturbed_final_energy": float(torus_run.observations.energy[-1]),
        "exact_helfrich_willmore": willmore_exact,
        "energy_decreased_toward_willmore": bool(
            torus_run.observations.energy[-1] < torus_run.observations.energy[0]
        ),
        "max_energy_balance_allowance_used": float(
            torus_run.diagnostics["max_energy_balance_allowance_used"]
        ),
        "max_gauss_bonnet_error": float(torus_run.diagnostics["max_gauss_bonnet_error"]),
    }

    # 3. Periodic planar sheet bending dispersion omega(q) = kappa q^4 / eta_surf
    vp, fp, fimg, periods = periodic_planar_hex_mesh(
        nx=10, ny=4, edge_length=1.0, amplitude=1e-3, mode_x=1
    )
    a_patch = 0.5 * math.sqrt(3.0)
    eta_surf = 1.0
    kappa_p = 2.0
    qx = TWO_PI / periods[0]
    omega_exact = kappa_p * (qx**4) / eta_surf
    planar_def = build_definition(
        vp,
        fp,
        boundary_mode="periodic_planar",
        periods=periods,
        face_image=fimg,
        kappa=kappa_p,
        friction=eta_surf * a_patch,
        end_time=0.5,
        observation_times=[0.0, 0.25, 0.5],
        dt=2e-4,
        solver="rk4",
    )
    planar_run = run(parse_spec(planar_def))
    cos_mode = np.cos(qx * vp[:, 0])
    a_init = float(np.dot(planar_run.observations.position[0, :, 2], cos_mode))
    a_end = float(np.dot(planar_run.observations.position[-1, :, 2], cos_mode))
    omega_sim = -math.log(a_end / a_init) / 0.5
    results["planar_dispersion"] = {
        "qx": qx,
        "omega_exact": omega_exact,
        "omega_sim": omega_sim,
        "rel_error": abs(omega_sim - omega_exact) / omega_exact,
        "max_energy_balance_allowance_used": float(
            planar_run.diagnostics["max_energy_balance_allowance_used"]
        ),
        "max_gauss_bonnet_error": float(planar_run.diagnostics["max_gauss_bonnet_error"]),
    }

    # 4. Independent SciPy axisymmetric Helfrich reference vs relaxed 3-D triangulated vesicles
    # Also verify the classic Seifert-Berndl-Lipowsky (1991) prolate/oblate crossover near v*=0.652.
    p80 = solve_axisymmetric_helfrich(0.80, branch="prolate")
    o80 = solve_axisymmetric_helfrich(0.80, branch="oblate")
    p65 = solve_axisymmetric_helfrich(0.65, branch="prolate")
    o65 = solve_axisymmetric_helfrich(0.65, branch="oblate")
    results["axisymmetric_crossover"] = {
        "v080_prolate_lt_oblate": bool(p80.reduced_bending_energy < o80.reduced_bending_energy),
        "v080_prolate_E": p80.reduced_bending_energy,
        "v080_oblate_E": o80.reduced_bending_energy,
        "v065_oblate_lt_prolate": bool(o65.reduced_bending_energy < p65.reduced_bending_energy),
        "v065_prolate_E": p65.reduced_bending_energy,
        "v065_oblate_E": o65.reduced_bending_energy,
    }

    mode_conv_rows = []
    for branch in ("prolate", "oblate"):
        for v_chk in (0.60, 0.65, 0.75, 0.85, 0.90):
            s6 = solve_axisymmetric_helfrich(v_chk, branch=branch, n_modes=6)
            s14 = solve_axisymmetric_helfrich(v_chk, branch=branch, n_modes=14)
            mode_conv_rows.append(
                {
                    "branch": branch,
                    "reduced_volume": v_chk,
                    "E_n6": s6.reduced_bending_energy,
                    "E_n14": s14.reduced_bending_energy,
                    "rel_diff_n6_vs_n14": abs(
                        s6.reduced_bending_energy - s14.reduced_bending_energy
                    )
                    / max(abs(s14.reduced_bending_energy), 1e-12),
                    "aspect_ratio_n14": s14.aspect_ratio,
                    "success_both": bool(s6.success and s14.success),
                }
            )
    results["axisymmetric_mode_convergence"] = mode_conv_rows

    axi_rows = []
    for branch, v_target, stretch_z, dt_v in (
        ("prolate", 0.84, 1.55, 5e-5),
        ("oblate", 0.80, 0.56, 4e-5),
    ):
        v_base, f_base = icosphere(2, 1.0)
        scale_xy = 1.0 / math.sqrt(stretch_z)
        v_init = v_base * np.array([scale_xy, scale_xy, stretch_z])
        info0 = morph.analyze_mesh(v_init, f_base, n_eigenvalues=2)
        a_target = 4.0 * math.pi
        v_init = v_init * math.sqrt(a_target / info0.total_area)
        v_vol_target = (4.0 / 3.0) * math.pi * v_target
        ves_def = build_definition(
            v_init,
            f_base,
            kappa=1.0,
            area_modulus=200.0,
            preferred_area=a_target,
            volume_modulus=200.0,
            preferred_volume=v_vol_target,
            end_time=0.08,
            observation_times=[0.0, 0.08],
            dt=dt_v,
            solver="rk4",
        )
        ves_run = run(parse_spec(ves_def))
        e_bend_red = float(ves_run.observations.bending_energy[-1]) / (8.0 * math.pi)
        v_red_sim = float(ves_run.observations.reduced_volume[-1])
        # By Lagrange equivalence, the relaxed mesh at (A_sim, V_sim) corresponds to the
        # continuum axisymmetric minimum at its achieved reduced volume v_red_sim.
        ref_axi = solve_axisymmetric_helfrich(v_red_sim, branch=branch, c0_reduced=0.0)
        axi_rows.append(
            {
                "branch": branch,
                "target_reduced_volume": v_target,
                "sim_reduced_volume": v_red_sim,
                "scipy_axi_ref": asdict(ref_axi),
                "sim_reduced_bending_energy": e_bend_red,
                "rel_energy_diff_vs_scipy_axi": abs(e_bend_red - ref_axi.reduced_bending_energy)
                / ref_axi.reduced_bending_energy,
                "max_energy_balance_allowance_used": float(
                    ves_run.diagnostics["max_energy_balance_allowance_used"]
                ),
            }
        )
    results["axisymmetric_comparison"] = axi_rows

    # 5. Synthetic localized spontaneous-curvature inclusion (BUD-like) discrepancy + degeneracy
    vb, fb = icosphere(2, 1.0)
    patch_mask = vb[:, 2] > 0.72
    c0_patch = np.where(patch_mask, 4.5, 0.0)
    info_b = morph.analyze_mesh(vb, fb, n_eigenvalues=2)
    bud_def = build_definition(
        vb,
        fb,
        kappa=1.0,
        c0=c0_patch,
        area_modulus=60.0,
        preferred_area=info_b.total_area,
        volume_modulus=60.0,
        preferred_volume=info_b.enclosed_volume,
        end_time=0.04,
        observation_times=[0.0, 0.04],
        dt=1e-4,
        solver="rk4",
    )
    bud_obs = run(parse_spec(bud_def))
    x_obs = np.asarray(bud_obs.observations.position[-1])
    # Lipid-only (C0 = 0) baseline relaxed briefly from x_obs mimics a data-vs-physics offset.
    lipid_def = build_definition(
        x_obs,
        fb,
        kappa=1.0,
        c0=0.0,
        area_modulus=60.0,
        preferred_area=info_b.total_area,
        volume_modulus=60.0,
        preferred_volume=info_b.enclosed_volume,
        end_time=0.01,
        observation_times=[0.0, 0.01],
        dt=1e-4,
        solver="rk4",
    )
    lipid_run = run(parse_spec(lipid_def))
    x_lipid = np.asarray(lipid_run.observations.position[-1])

    disc = morph.localize_discrepancy(
        x_obs,
        fb,
        target_positions=x_lipid,
        kappa=1.0,
        c0=0.0,
        xi=10.0,
        coherence_weight=1.0,
        area_modulus=60.0,
        preferred_area=info_b.total_area,
        volume_modulus=60.0,
        preferred_volume=info_b.enclosed_volume,
        compute_force_residual=True,
        inclusion_mask=patch_mask,
    )
    deg = morph.scan_kappa_xi_degeneracy(
        x_obs,
        fb,
        kappa_grid=np.geomspace(0.5, 8.0, 5),
        xi_grid=np.geomspace(1.0, 16.0, 5),
    )
    results["discrepancy_and_degeneracy"] = {
        "patch_vertices": int(np.sum(patch_mask)),
        "total_vertices": int(vb.shape[0]),
        "ks_statistic": disc.ks_statistic,
        "ks_pvalue": disc.ks_pvalue,
        "auroc_data": disc.auroc_data,
        "auroc_ratio": disc.auroc_ratio,
        "auroc_force": disc.auroc_force,
        "degeneracy_ratio": deg.degeneracy_ratio,
        "corridor_fraction": deg.corridor_fraction,
        "jacobian_singular_values": deg.jacobian_singular_values.tolist(),
    }
    return results


if __name__ == "__main__":
    print(json.dumps(run_all_benchmarks(), indent=2))
