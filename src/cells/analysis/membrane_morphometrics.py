"""membrane_morphometrics@1: pure-host, read-only 3-D membrane morphometrics and discrepancy.

Opt-in read-only analysis (pure NumPy + SciPy; zero JAX imports; never feeds forces into a
forward simulation). Mirrors ``cells.analysis.junction_tension_inference@1`` in separating
diagnostic analysis and explicit parameter-identifiability reporting from autonomous engine laws.

Provides:
- ``analyze_mesh``: discrete Meyer et al. (2003) mixed Voronoi/barycentric dual areas A_v,
  cotangent-Laplacian signed mean curvature H_v, exact angle-deficit Gaussian curvature K_v and
  Theta_v, exact discrete Gauss-Bonnet residual, total area, enclosed/reduced volume, and the
  smallest generalized Laplace-Beltrami eigenvalues (L phi = lambda M phi).
- ``localize_discrepancy``: per-vertex competition between a data-guidance term E_data (either
  density-map guidance with 1-ring neighbor coherence penalty or harmonic target-mesh restraint)
  and minimal physical Helfrich bending energy E_bend, plus exact pure-NumPy physical force-balance
  residual ||grad E_phys||, localizing regions where unmodeled curvature-inducing physics acts.
- ``scan_kappa_xi_degeneracy``: evaluates the (kappa, xi) equilibrium RMSE surface and Jacobian
  singular spectrum to report parameter-degeneracy corridors explicitly rather than claiming
  unique single-snapshot modulus inversion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse, stats
from scipy.sparse import linalg as splinalg

ANALYSIS_ID = "membrane_morphometrics@1"
TWO_PI = 2.0 * math.pi
# Matches cells.laws.mechanics.membrane_surface.MEYER_BLEND_COS_BAND without importing JAX.
MEYER_BLEND_COS_BAND = 0.05


def _smoothstep5(u: np.ndarray) -> np.ndarray:
    t = np.clip(u, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


@dataclass(frozen=True)
class MeshMorphometrics:
    """Intrinsic and extrinsic discrete geometry of one 3-D triangulated surface."""

    boundary_mode: str
    vertex_count: int
    edge_count: int
    face_count: int
    euler_characteristic: int
    total_area: float
    enclosed_volume: float
    reduced_volume: float | None
    gauss_bonnet_residual: float
    area_partition_residual: float
    vertex_area: np.ndarray  # [V] Meyer mixed area A_v
    vertex_normal: np.ndarray  # [V, 3] unit area-weighted outward normal
    mean_curvature: np.ndarray  # [V] signed H_v
    gaussian_curvature: np.ndarray  # [V] K_v = Theta_v / A_v
    angle_deficit: np.ndarray  # [V] Theta_v = 2 pi - sum theta
    laplace_beltrami_eigenvalues: np.ndarray  # [k] smallest generalized eigenvalues


@dataclass(frozen=True)
class DiscrepancyReport:
    """Per-vertex physics-vs-data discrepancy diagnostics (strictly read-only)."""

    mode: str  # "density" or "target_positions"
    bending_energy_per_vertex: np.ndarray  # [V]
    data_energy_per_vertex: np.ndarray  # [V]
    coherence_penalty_per_vertex: np.ndarray  # [V]
    discrepancy_ratio: np.ndarray  # [V] E_data / (E_bend + ratio_floor)
    physical_force_residual_norm: np.ndarray | None  # [V] ||grad_v E_phys||
    ks_statistic: float | None
    ks_pvalue: float | None
    auroc_data: float | None
    auroc_ratio: float | None
    auroc_force: float | None


@dataclass(frozen=True)
class DegeneracyScan:
    """(kappa, xi) parameter-identifiability scan exposing single-snapshot degeneracy corridors."""

    kappa_grid: np.ndarray  # [K]
    xi_grid: np.ndarray  # [X]
    rmse_grid: np.ndarray  # [K, X] vertex displacement RMSE vs observed mesh
    ratio_grid: np.ndarray  # [K, X] kappa / xi
    corridor_fraction: float  # fraction of grid within corridor_rel_band of median/target RMSE
    jacobian_singular_values: np.ndarray  # [2] singular values of d(x*)/d(log kappa, log xi)
    degeneracy_ratio: float  # s_min / s_max (near 0 indicates rank-1 kappa/xi ridge)


def _validate_mesh(vertices, faces, boundary_mode, periods, face_image):
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ValueError("vertices must have shape [V, 3] with V >= 3")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices must be finite")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError("faces must have shape [F, 3] with F >= 1")
    if np.any(tris < 0) or np.any(tris >= verts.shape[0]):
        raise ValueError("face vertex indices out of range")
    if boundary_mode not in ("closed", "periodic_planar"):
        raise ValueError("boundary_mode must be 'closed' or 'periodic_planar'")

    if boundary_mode == "closed":
        per = np.zeros(2, dtype=np.float64)
        imgs = np.zeros((tris.shape[0], 3, 2), dtype=np.float64)
    else:
        if periods is None or len(periods) != 2 or periods[0] <= 0 or periods[1] <= 0:
            raise ValueError("periodic_planar requires positive periods=(Lx, Ly)")
        per = np.asarray(periods, dtype=np.float64)
        if face_image is None:
            imgs = np.zeros((tris.shape[0], 3, 2), dtype=np.float64)
        else:
            imgs = np.asarray(face_image, dtype=np.float64)
            if imgs.shape != (tris.shape[0], 3, 2):
                raise ValueError("face_image must have shape [F, 3, 2]")
    return verts, tris, per, imgs


def _unique_edges_and_neighbors(nv, tris, imgs):
    edge_set = set()
    neighbors = [set() for _ in range(nv)]
    for f_idx in range(tris.shape[0]):
        v0, v1, v2 = int(tris[f_idx, 0]), int(tris[f_idx, 1]), int(tris[f_idx, 2])
        im = imgs[f_idx]
        vs = (v0, v1, v2)
        for k in range(3):
            a, b = vs[k], vs[(k + 1) % 3]
            dx = int(round(im[(k + 1) % 3, 0] - im[k, 0]))
            dy = int(round(im[(k + 1) % 3, 1] - im[k, 1]))
            key = (a, b, dx, dy) if (a, 0, 0) < (b, dx, dy) else (b, a, -dx, -dy)
            edge_set.add(key)
            neighbors[a].add(b)
            neighbors[b].add(a)
    return len(edge_set), [sorted(n) for n in neighbors]


def _mesh_geometry(verts, tris, per, imgs, *, closed, build_stiffness=False):
    nv = verts.shape[0]
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]

    shifts = np.zeros((tris.shape[0], 3, 3), dtype=np.float64)
    shifts[:, :, 0] = imgs[:, :, 0] * per[0]
    shifts[:, :, 1] = imgs[:, :, 1] * per[1]
    corners = verts[tris] + shifts
    p0, p1, p2 = corners[:, 0, :], corners[:, 1, :], corners[:, 2, :]

    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    l01_sq = np.sum(e01 * e01, axis=-1)
    l12_sq = np.sum(e12 * e12, axis=-1)
    l20_sq = np.sum(e20 * e20, axis=-1)

    cross_f = np.cross(e01, -e20)
    two_area = np.linalg.norm(cross_f, axis=-1)
    if np.any(two_area <= 0.0):
        raise ValueError("Degenerate triangle with zero area")
    face_area = 0.5 * two_area

    d0 = np.sum(e01 * (-e20), axis=-1)
    d1 = np.sum(e12 * (-e01), axis=-1)
    d2 = np.sum(e20 * (-e12), axis=-1)

    a0 = np.arctan2(two_area, d0)
    a1 = np.arctan2(two_area, d1)
    a2 = np.arctan2(two_area, d2)

    c0 = d0 / two_area
    c1 = d1 / two_area
    c2 = d2 / two_area

    # C^2 smooth Meyer et al. (2003) mixed Voronoi / barycentric dual area (mirrors engine).
    cos0 = d0 / np.sqrt(l01_sq * l20_sq)
    cos1 = d1 / np.sqrt(l12_sq * l01_sq)
    cos2 = d2 / np.sqrt(l20_sq * l12_sq)
    vor0 = 0.125 * (l01_sq * c2 + l20_sq * c1)
    vor1 = 0.125 * (l12_sq * c0 + l01_sq * c2)
    vor2 = 0.125 * (l20_sq * c1 + l12_sq * c0)
    delta = MEYER_BLEND_COS_BAND
    s0 = _smoothstep5((delta - cos0) / delta)
    s1 = _smoothstep5((delta - cos1) / delta)
    s2 = _smoothstep5((delta - cos2) / delta)
    w_obt = 1.0 - (1.0 - s0) * (1.0 - s1) * (1.0 - s2)
    ts0 = s0 * (1.0 - 0.5 * (s1 + s2) + (1.0 / 3.0) * s1 * s2)
    ts1 = s1 * (1.0 - 0.5 * (s2 + s0) + (1.0 / 3.0) * s2 * s0)
    ts2 = s2 * (1.0 - 0.5 * (s0 + s1) + (1.0 / 3.0) * s0 * s1)
    mix0 = (1.0 - w_obt) * vor0 + 0.25 * face_area * (w_obt + ts0)
    mix1 = (1.0 - w_obt) * vor1 + 0.25 * face_area * (w_obt + ts1)
    mix2 = (1.0 - w_obt) * vor2 + 0.25 * face_area * (w_obt + ts2)

    vertex_area = np.zeros(nv, dtype=np.float64)
    np.add.at(vertex_area, i0, mix0)
    np.add.at(vertex_area, i1, mix1)
    np.add.at(vertex_area, i2, mix2)
    if np.any(vertex_area <= 0.0):
        raise ValueError("Non-positive dual vertex area encountered")

    n_sum = np.zeros((nv, 3), dtype=np.float64)
    half_cross = 0.5 * cross_f
    np.add.at(n_sum, i0, half_cross)
    np.add.at(n_sum, i1, half_cross)
    np.add.at(n_sum, i2, half_cross)
    n_norm = np.linalg.norm(n_sum, axis=-1)
    if np.any(n_norm <= 0.0):
        raise ValueError("Degenerate zero vertex normal encountered")
    vertex_normal = n_sum / n_norm[:, None]

    k_sum = np.zeros((nv, 3), dtype=np.float64)
    np.add.at(k_sum, i0, c2[:, None] * (-e01) + c1[:, None] * e20)
    np.add.at(k_sum, i1, c0[:, None] * (-e12) + c2[:, None] * e01)
    np.add.at(k_sum, i2, c1[:, None] * (-e20) + c0[:, None] * e12)
    mean_curvature_vec = k_sum / (2.0 * vertex_area[:, None])
    twice_h = np.sum(mean_curvature_vec * vertex_normal, axis=-1)

    angle_sum = np.zeros(nv, dtype=np.float64)
    np.add.at(angle_sum, i0, a0)
    np.add.at(angle_sum, i1, a1)
    np.add.at(angle_sum, i2, a2)
    angle_deficit = TWO_PI - angle_sum
    gaussian_curvature = angle_deficit / vertex_area

    total_area = float(np.sum(face_area))
    if closed:
        centroid = np.mean(verts, axis=0)
        q0, q1, q2 = p0 - centroid, p1 - centroid, p2 - centroid
        volume = float(np.sum(np.sum(q0 * np.cross(q1, q2), axis=-1)) / 6.0)
    else:
        volume = 0.0

    stiffness = None
    if build_stiffness:
        # Symmetric positive-semidefinite cotangent stiffness matrix L (L x_unwrapped = M K_vec).
        rows = np.concatenate((i0, i1, i1, i2, i2, i0, i0, i1, i2))
        cols = np.concatenate((i1, i0, i2, i1, i0, i2, i0, i1, i2))
        w01, w12, w20 = 0.5 * c2, 0.5 * c0, 0.5 * c1
        data = np.concatenate(
            (-w01, -w01, -w12, -w12, -w20, -w20, w01 + w20, w01 + w12, w12 + w20)
        )
        stiffness = sparse.coo_matrix((data, (rows, cols)), shape=(nv, nv)).tocsc()

    return {
        "face_area": face_area,
        "vertex_area": vertex_area,
        "vertex_normal": vertex_normal,
        "mean_curvature_vec": mean_curvature_vec,
        "twice_h": twice_h,
        "angle_deficit": angle_deficit,
        "gaussian_curvature": gaussian_curvature,
        "total_area": total_area,
        "volume": volume,
        "stiffness": stiffness,
    }


def _laplace_beltrami_spectrum(stiffness, vertex_area, n_eigenvalues):
    nv = vertex_area.shape[0]
    k = max(1, min(int(n_eigenvalues), nv - 1))
    area_scale = 1.0 / max(float(np.sum(vertex_area)), 1e-300)
    diag_scale = float(np.mean(stiffness.diagonal())) / max(float(np.mean(vertex_area)), 1e-300)
    eig_scale = max(diag_scale, area_scale)
    if nv <= 512:
        l_dense = stiffness.toarray()
        l_dense = 0.5 * (l_dense + l_dense.T)
        inv_sqrt_m = 1.0 / np.sqrt(vertex_area)
        sym = (l_dense * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
        vals = linalg.eigvalsh(sym, subset_by_index=[0, k - 1])
    else:
        mass = sparse.diags(vertex_area, format="csc")
        vals = splinalg.eigsh(
            stiffness,
            k=k,
            M=mass,
            sigma=-1e-6 * area_scale,
            which="LM",
            return_eigenvectors=False,
        )
        vals = np.sort(np.real(vals))
    zero_tol = 1e-11 * eig_scale
    vals = np.where(np.abs(vals) < zero_tol, 0.0, vals)
    return np.asarray(vals, dtype=np.float64)


def analyze_mesh(
    vertices,
    faces,
    *,
    boundary_mode="closed",
    periods=None,
    face_image=None,
    n_eigenvalues=10,
) -> MeshMorphometrics:
    """Compute discrete curvatures, Gauss-Bonnet residual, volume, and Laplace-Beltrami spectrum."""
    verts, tris, per, imgs = _validate_mesh(vertices, faces, boundary_mode, periods, face_image)
    closed = boundary_mode == "closed"
    ne, _ = _unique_edges_and_neighbors(verts.shape[0], tris, imgs)
    chi = int(verts.shape[0] - ne + tris.shape[0])
    g = _mesh_geometry(verts, tris, per, imgs, closed=closed, build_stiffness=True)

    gb_residual = abs(float(np.sum(g["angle_deficit"])) - TWO_PI * chi)
    area_residual = abs(float(np.sum(g["vertex_area"])) - g["total_area"])
    red_vol = (
        float(3.0 * math.sqrt(4.0 * math.pi) * g["volume"] / (g["total_area"] ** 1.5))
        if closed and g["volume"] > 0.0
        else None
    )
    eigs = _laplace_beltrami_spectrum(g["stiffness"], g["vertex_area"], n_eigenvalues)

    return MeshMorphometrics(
        boundary_mode=boundary_mode,
        vertex_count=int(verts.shape[0]),
        edge_count=int(ne),
        face_count=int(tris.shape[0]),
        euler_characteristic=chi,
        total_area=g["total_area"],
        enclosed_volume=g["volume"],
        reduced_volume=red_vol,
        gauss_bonnet_residual=gb_residual,
        area_partition_residual=area_residual,
        vertex_area=g["vertex_area"],
        vertex_normal=g["vertex_normal"],
        mean_curvature=0.5 * g["twice_h"],
        gaussian_curvature=g["gaussian_curvature"],
        angle_deficit=g["angle_deficit"],
        laplace_beltrami_eigenvalues=eigs,
    )


def _broadcast_vertex_param(val, nv, name):
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(nv, float(arr), dtype=np.float64)
    if arr.shape != (nv,):
        raise ValueError(f"{name} must be a scalar or have shape [{nv}]")
    return arr


def helfrich_energy_numpy(
    vertices,
    faces,
    *,
    kappa=20.0,
    kappa_bar=0.0,
    c0=0.0,
    area_modulus=0.0,
    preferred_area=None,
    volume_modulus=0.0,
    preferred_volume=None,
    pressure_difference=0.0,
    boundary_mode="closed",
    periods=None,
    face_image=None,
):
    """Pure-NumPy Helfrich + area + volume energy matching membrane_surface.energy."""
    verts, tris, per, imgs = _validate_mesh(vertices, faces, boundary_mode, periods, face_image)
    closed = boundary_mode == "closed"
    nv = verts.shape[0]
    g = _mesh_geometry(verts, tris, per, imgs, closed=closed, build_stiffness=False)

    k_v = _broadcast_vertex_param(kappa, nv, "kappa")
    kb_v = _broadcast_vertex_param(kappa_bar, nv, "kappa_bar")
    c0_v = _broadcast_vertex_param(c0, nv, "c0")

    diff = g["twice_h"] - c0_v
    e_bend = 0.5 * k_v * diff * diff * g["vertex_area"]
    e_gauss = kb_v * g["angle_deficit"]

    a0 = g["total_area"] if preferred_area is None else float(preferred_area)
    e_area = 0.5 * float(area_modulus) * (g["total_area"] - a0) ** 2 / a0

    if closed:
        v0 = g["volume"] if preferred_volume is None else float(preferred_volume)
        e_vol = (
            -float(pressure_difference) * g["volume"]
            + 0.5 * float(volume_modulus) * (g["volume"] - v0) ** 2 / v0
        )
    else:
        e_vol = 0.0

    total = float(np.sum(e_bend) + np.sum(e_gauss) + e_area + e_vol)
    return total, e_bend, e_gauss, float(e_area), float(e_vol)


def physical_force_residual(
    vertices,
    faces,
    *,
    kappa=20.0,
    kappa_bar=0.0,
    c0=0.0,
    area_modulus=0.0,
    preferred_area=None,
    volume_modulus=0.0,
    preferred_volume=None,
    pressure_difference=0.0,
    boundary_mode="closed",
    periods=None,
    face_image=None,
    fd_step=1e-6,
):
    """Pure-NumPy central finite-difference physical force -grad E_phys [V, 3]."""
    verts = np.asarray(vertices, dtype=np.float64)
    nv = verts.shape[0]
    work = verts.copy()
    force = np.zeros_like(verts)
    h = float(fd_step)
    kw = dict(
        kappa=kappa,
        kappa_bar=kappa_bar,
        c0=c0,
        area_modulus=area_modulus,
        preferred_area=preferred_area,
        volume_modulus=volume_modulus,
        preferred_volume=preferred_volume,
        pressure_difference=pressure_difference,
        boundary_mode=boundary_mode,
        periods=periods,
        face_image=face_image,
    )
    for i in range(nv):
        for axis in range(3):
            orig = work[i, axis]
            work[i, axis] = orig + h
            e_plus = helfrich_energy_numpy(work, faces, **kw)[0]
            work[i, axis] = orig - h
            e_minus = helfrich_energy_numpy(work, faces, **kw)[0]
            work[i, axis] = orig
            force[i, axis] = -(e_plus - e_minus) / (2.0 * h)
    return force


def _auroc(scores, mask):
    pos = scores[mask]
    neg = scores[~mask]
    if pos.size == 0 or neg.size == 0:
        return None
    # Exact Mann-Whitney U / AUROC without ties bias.
    stat = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(stat / (pos.size * neg.size))


def localize_discrepancy(
    vertices,
    faces,
    *,
    density_values=None,
    target_positions=None,
    kappa=20.0,
    kappa_bar=0.0,
    c0=0.0,
    xi=5.0,
    coherence_weight=1.0,
    theta_thr=0.0,
    theta_max=None,
    ratio_floor=1e-9,
    area_modulus=0.0,
    preferred_area=None,
    volume_modulus=0.0,
    preferred_volume=None,
    pressure_difference=0.0,
    boundary_mode="closed",
    periods=None,
    face_image=None,
    compute_force_residual=True,
    inclusion_mask=None,
) -> DiscrepancyReport:
    """Compute per-vertex E_data, E_bend, E_data/E_bend, and physical force-balance residuals.

    Exactly one of ``density_values`` (pre-sampled per-vertex density values [V], evaluated at
    mesh vertices from an external volume; Maurer et al. Eqs. 3-4) or ``target_positions``
    (harmonic geometric restraint against an observed/reference mesh) must be supplied.
    """
    if (density_values is None) == (target_positions is None):
        raise ValueError("Supply exactly one of density_values or target_positions")
    xi_f = float(xi)
    lam = float(coherence_weight)
    r_floor = float(ratio_floor)
    if not math.isfinite(xi_f) or xi_f < 0.0:
        raise ValueError("xi must be finite and non-negative")
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("coherence_weight must be finite and non-negative")
    if not math.isfinite(r_floor) or r_floor <= 0.0:
        raise ValueError("ratio_floor must be finite and strictly positive")
    verts, tris, per, imgs = _validate_mesh(vertices, faces, boundary_mode, periods, face_image)
    nv = verts.shape[0]
    _, neighbors = _unique_edges_and_neighbors(nv, tris, imgs)

    _, e_bend, _, _, _ = helfrich_energy_numpy(
        verts,
        tris,
        kappa=kappa,
        kappa_bar=kappa_bar,
        c0=c0,
        area_modulus=area_modulus,
        preferred_area=preferred_area,
        volume_modulus=volume_modulus,
        preferred_volume=preferred_volume,
        pressure_difference=pressure_difference,
        boundary_mode=boundary_mode,
        periods=periods,
        face_image=face_image,
    )

    if density_values is not None:
        mode = "density"
        theta = np.asarray(density_values, dtype=np.float64)
        if theta.shape != (nv,) or not np.all(np.isfinite(theta)):
            raise ValueError(f"density_values must be finite with shape [{nv}]")
        t_max = float(np.quantile(theta, 0.999)) if theta_max is None else float(theta_max)
        denom = t_max - float(theta_thr)
        if denom <= 0.0:
            raise ValueError("theta_max must exceed theta_thr")
        normed = np.clip((theta - float(theta_thr)) / denom, 0.0, 1.0)
        e_raw = np.where(theta >= float(theta_thr), xi_f * (1.0 - normed), xi_f)
    else:
        mode = "target_positions"
        target = np.asarray(target_positions, dtype=np.float64)
        if target.shape != (nv, 3) or not np.all(np.isfinite(target)):
            raise ValueError(f"target_positions must be finite with shape [{nv}, 3]")
        disp_sq = np.sum((verts - target) ** 2, axis=-1)
        e_raw = 0.5 * xi_f * disp_sq

    # 1-ring neighbor coherence penalty (Maurer et al. Eq. 4).
    coherence = np.zeros(nv, dtype=np.float64)
    if lam > 0.0:
        for i, nbrs in enumerate(neighbors):
            if nbrs:
                coherence[i] = lam * abs(e_raw[i] - float(np.mean(e_raw[nbrs])))
    e_data = e_raw + coherence
    ratio = e_data / (e_bend + r_floor)

    force_norm = None
    if compute_force_residual:
        f_phys = physical_force_residual(
            verts,
            tris,
            kappa=kappa,
            kappa_bar=kappa_bar,
            c0=c0,
            area_modulus=area_modulus,
            preferred_area=preferred_area,
            volume_modulus=volume_modulus,
            preferred_volume=preferred_volume,
            pressure_difference=pressure_difference,
            boundary_mode=boundary_mode,
            periods=periods,
            face_image=face_image,
        )
        force_norm = np.linalg.norm(f_phys, axis=-1)

    ks_stat = ks_pval = auroc_d = auroc_r = auroc_f = None
    if inclusion_mask is not None:
        mask = np.asarray(inclusion_mask, dtype=bool)
        if mask.shape != (nv,):
            raise ValueError(f"inclusion_mask must have shape [{nv}]")
        if np.any(mask) and np.any(~mask):
            res = stats.ks_2samp(ratio[mask], ratio[~mask])
            ks_stat, ks_pval = float(res.statistic), float(res.pvalue)
            auroc_d = _auroc(e_data, mask)
            auroc_r = _auroc(ratio, mask)
            if force_norm is not None:
                auroc_f = _auroc(force_norm, mask)

    return DiscrepancyReport(
        mode=mode,
        bending_energy_per_vertex=e_bend,
        data_energy_per_vertex=e_data,
        coherence_penalty_per_vertex=coherence,
        discrepancy_ratio=ratio,
        physical_force_residual_norm=force_norm,
        ks_statistic=ks_stat,
        ks_pvalue=ks_pval,
        auroc_data=auroc_d,
        auroc_ratio=auroc_r,
        auroc_force=auroc_f,
    )


def scan_kappa_xi_degeneracy(
    observed_vertices,
    faces,
    kappa_grid,
    xi_grid,
    *,
    boundary_mode="closed",
    periods=None,
    face_image=None,
    corridor_rel_band=0.15,
) -> DegeneracyScan:
    """Scan (kappa, xi) under the linearized Helfrich + harmonic data-restraint balance.

    Solving for the periodic displacement delta_x = x* - x_obs minimizing
        0.5 * kappa * ||M^{-1/2} (M K_vec + L delta_x)||^2 + 0.5 * xi * ||delta_x||^2
    yields
        (kappa * B + xi * I) delta_x = -kappa * L^T K_vec,    B = L^T M^{-1} L,
    where K_vec is already periodically unwrapped (so both closed manifolds and periodic_planar
    sheets have zero seam jump and delta_x == 0 identically on a flat periodic sheet). Because
    delta_x depends strictly on the ratio kappa / xi, this reports both the RMSE grid and the
    2-parameter Jacobian singular values at the grid midpoint, exposing the degeneracy corridor.
    """
    verts, tris, per, imgs = _validate_mesh(
        observed_vertices, faces, boundary_mode, periods, face_image
    )
    closed = boundary_mode == "closed"
    kappas = np.asarray(kappa_grid, dtype=np.float64)
    xis = np.asarray(xi_grid, dtype=np.float64)
    if kappas.ndim != 1 or xis.ndim != 1 or np.any(kappas <= 0.0) or np.any(xis <= 0.0):
        raise ValueError("kappa_grid and xi_grid must be 1-D arrays of positive numbers")

    g = _mesh_geometry(verts, tris, per, imgs, closed=closed, build_stiffness=True)
    nv = verts.shape[0]
    stiff = g["stiffness"]
    inv_m = sparse.diags(1.0 / g["vertex_area"], format="csc")
    biharmonic = (stiff.T @ inv_m @ stiff).tocsc()
    eye = sparse.eye(nv, format="csc")
    rhs_base = stiff.T @ g["mean_curvature_vec"]

    def solve_displacement(kap, xi_val):
        mat = kap * biharmonic + xi_val * eye
        return splinalg.spsolve(mat, -kap * rhs_base)

    rmse = np.zeros((kappas.size, xis.size), dtype=np.float64)
    ratios = kappas[:, None] / xis[None, :]
    for ik, kap in enumerate(kappas):
        for ix, xi_val in enumerate(xis):
            delta_x = solve_displacement(float(kap), float(xi_val))
            rmse[ik, ix] = float(np.sqrt(np.mean(np.sum(delta_x * delta_x, axis=-1))))

    # Measure fraction of (kappa, xi) pairs matching the center-ratio RMSE within corridor_rel_band.
    mid_k, mid_x = kappas.size // 2, xis.size // 2
    ref_rmse = rmse[mid_k, mid_x]
    tol = float(corridor_rel_band) * max(ref_rmse, 1e-12)
    corridor_fraction = float(np.mean(np.abs(rmse - ref_rmse) <= tol))

    # Log-parameter sensitivity Jacobian [3V, 2] around the grid midpoint.
    k0, x0 = float(kappas[mid_k]), float(xis[mid_x])
    eps = 1e-4
    dx_dlogk = (
        solve_displacement(k0 * math.exp(eps), x0) - solve_displacement(k0 * math.exp(-eps), x0)
    ) / (2.0 * eps)
    dx_dlogx = (
        solve_displacement(k0, x0 * math.exp(eps)) - solve_displacement(k0, x0 * math.exp(-eps))
    ) / (2.0 * eps)
    jac = np.column_stack((dx_dlogk.ravel(), dx_dlogx.ravel()))
    svals = np.asarray(linalg.svdvals(jac), dtype=np.float64)
    deg_ratio = float(svals[-1] / svals[0]) if svals[0] > 0.0 else 0.0

    return DegeneracyScan(
        kappa_grid=kappas,
        xi_grid=xis,
        rmse_grid=rmse,
        ratio_grid=ratios,
        corridor_fraction=corridor_fraction,
        jacobian_singular_values=svals,
        degeneracy_ratio=deg_ratio,
    )
