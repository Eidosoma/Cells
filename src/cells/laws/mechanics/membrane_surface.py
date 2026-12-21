"""3-D triangulated membrane mechanics: discrete Helfrich bending, area, volume and step bound.

Pure functions of 3-D vertex positions, padded static-shape topology and membrane parameters,
written for numpy (host checks) and jax.numpy (device steps and reverse-mode gradients).

Energy (Helfrich 1973, Z Naturforsch C 28:693; Meyer et al. 2003, Visualization and
Mathematics III, pp. 35-57):

    E = sum_v [ kappa_v / 2 * (2 H_v - C0_v)^2 * A_v + kappa_bar_v * Theta_v ]
        + (K_A / (2 A_0)) * (A - A_0)^2
        + [closed] ( -DeltaP * V + (K_V / (2 V_0)) * (V - V_0)^2 )

where:
- A_v is the Meyer et al. (2003) mixed Voronoi / barycentric dual area (exact partition of unity
  sum_v A_v = sum_f A_f = A);
- 2 H_v = K_v . n_hat_v is the signed twice mean curvature obtained by projecting the cotangent
  mean-curvature normal vector K_v = (1 / (2 A_v)) sum_{j in N(v)} (cot alpha_ij + cot beta_ij)
  (x_v - x_j) onto the normalized area-weighted outward vertex normal n_hat_v (positive +2/R on
  an outward-oriented sphere of radius R, identically 0 on any flat triangulation, smooth across
  H_v = 0 with no sqrt(0) gradient singularity);
- Theta_v = 2 pi - sum_{f ni v} theta_{f,v} is the exact angle-deficit Gaussian curvature integral
  (discrete Gauss-Bonnet: sum_v Theta_v = 2 pi chi identically);
- V is the signed enclosed volume of a closed orientable surface (0 for periodic planar sheets).

Supports two fixed-topology boundary modes in one padded layout:
- closed orientable 2-manifolds (closed=True, periods=(0, 0), zero face/edge images);
- periodic rectangular planar sheets in x, y with free z (closed=False, periods=(Lx, Ly),
  integer periodic image offsets per face corner and per edge).

All norms and arctan2 calls are double-where guarded on inactive padding so padded slots never
produce NaN gradients under jax.grad.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

TWO_PI = 2.0 * np.pi
GAUSS_BONNET_RTOL = 1e-11
# C^2 quintic smoothstep band on cos(theta_k) in [0, MEYER_BLEND_COS_BAND] (~[87.13 deg, 90 deg])
# smoothing Meyer et al.'s Voronoi/obtuse switch across 90 degrees while staying bitwise identical
# to exact Meyer Voronoi whenever cos(theta_k) >= MEYER_BLEND_COS_BAND for all three corners.
MEYER_BLEND_COS_BAND = 0.05
# Fail-closed normal-cancellation floor on ||N_v|| / sum_{f ni v} A_f: below 1e-8, float64
# cancellation in the area-weighted vertex normal leaves <8 digits in n_hat_v and pushes
# 1 / ||N_v||^2 curvature conditioning past double-precision reliability.
NORMAL_CONDITION_FLOOR = 1e-8


class Topology(NamedTuple):
    """Padded fixed-topology 3-D triangular mesh (closed manifold or periodic planar sheet)."""

    vertex_active: Any  # [V] bool
    faces: Any  # [F, 3] int64 vertex slots
    face_image: Any  # [F, 3, 2] float64 integer periodic shifts relative to corner 0
    face_active: Any  # [F] bool
    edges: Any  # [E, 2] int64 (tail, head) vertex slots
    edge_image: Any  # [E, 2] float64 integer periodic shift of head relative to tail
    edge_active: Any  # [E] bool
    periods: Any  # [2] float64 (Lx, Ly); (0.0, 0.0) when closed
    closed: Any  # scalar bool (True: closed manifold; False: periodic planar sheet)
    euler_characteristic: Any  # scalar int64 chi = V_active - E_active + F_active


class Mechanics(NamedTuple):
    """Membrane energy parameters in effect (reduced units)."""

    bending_modulus: Any  # [V] float64 kappa_v >= 0
    gaussian_modulus: Any  # [V] float64 kappa_bar_v
    spontaneous_curvature: Any  # [V] float64 C0_v
    area_modulus: Any  # [1] float64 K_A >= 0
    preferred_area: Any  # [1] float64 A_0 > 0
    volume_modulus: Any  # [1] float64 K_V >= 0
    preferred_volume: Any  # [1] float64 V_0 > 0
    pressure_difference: Any  # [1] float64 DeltaP (P_in - P_out)


class Geometry(NamedTuple):
    """Discrete differential geometry evaluated at one vertex configuration."""

    face_area: Any  # [F] float64
    face_normal: Any  # [F, 3] float64 unit normal
    face_angles: Any  # [F, 3] float64 interior angles in (0, pi)
    face_cot: Any  # [F, 3] float64 cotangents at each face corner
    face_edge_sq: Any  # [F, 3] float64 squared lengths (l01^2, l12^2, l20^2)
    face_inv_sin: Any  # [F, 3] float64 1 / sin(theta_{f,k}) per face corner
    face_in_blend: Any  # [F] bool whether any corner is in the C^2 Meyer transition band
    edge_length: Any  # [E] float64
    vertex_area: Any  # [V] float64 smooth C^2 Meyer mixed dual area A_v
    vertex_normal: Any  # [V, 3] float64 unit area-weighted vertex normal
    vertex_normal_norm: Any  # [V] float64 ||N_v||
    mean_curvature_vector: Any  # [V, 3] float64 K_v = 2 H_v n_hat_v
    twice_mean_curvature: Any  # [V] float64 2 H_v = K_v . n_hat_v
    angle_deficit: Any  # [V] float64 Theta_v = 2 pi - sum theta
    gaussian_curvature: Any  # [V] float64 K_v = Theta_v / A_v
    total_area: Any  # scalar float64
    volume: Any  # scalar float64 (0 for periodic_planar)
    cotangent_row_sum: Any  # [V] float64 sum_{j in N(v)} |w_ij|


def scatter_add(values, index, size, *, xp=jnp):
    if xp is jnp:
        return jnp.zeros((size,) + values.shape[1:], values.dtype).at[index].add(values)
    result = np.zeros((size,) + values.shape[1:], values.dtype)
    np.add.at(result, index, values)
    return result


def guarded_norm(vectors, active, *, xp=jnp):
    """||v|| on active rows, 0 on padding or zero vectors, with finite gradient everywhere."""
    squared = xp.sum(vectors * vectors, axis=-1)
    pos = active & (squared > 0.0)
    return xp.where(pos, xp.sqrt(xp.where(pos, squared, 1.0)), 0.0)


def _smoothstep5(u, *, xp=jnp):
    """Quintic C^2 smoothstep on [0, 1] with zero 1st and 2nd derivatives at endpoints."""
    t = xp.clip(u, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def _periodic_shift_3d(image_xy, periods, *, xp=jnp):
    """Lift 2-D integer image offsets [..., 2] into 3-D box shifts [..., 3] (z shift = 0)."""
    sx = image_xy[..., 0] * periods[0]
    sy = image_xy[..., 1] * periods[1]
    sz = xp.zeros_like(sx)
    return xp.stack((sx, sy, sz), axis=-1)


def geometry(position, topology, *, xp=jnp):
    """Compute discrete areas, normals, angles, cotangents, curvatures and volume."""
    t = topology
    v_size = t.vertex_active.shape[0]
    fa = t.face_active
    va = t.vertex_active
    ea = t.edge_active

    # Unwrapped face corners [F, 3, 3].
    raw_corners = position[t.faces]
    shifts = _periodic_shift_3d(t.face_image, t.periods, xp=xp)
    corners = xp.where(fa[:, None, None], raw_corners + shifts, 0.0)
    p0, p1, p2 = corners[:, 0, :], corners[:, 1, :], corners[:, 2, :]

    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2

    l01_sq = xp.sum(e01 * e01, axis=-1)
    l12_sq = xp.sum(e12 * e12, axis=-1)
    l20_sq = xp.sum(e20 * e20, axis=-1)

    cross_f = xp.cross(e01, -e20)
    cross_sq = xp.sum(cross_f * cross_f, axis=-1)
    valid_cross = fa & (cross_sq > 0.0)
    safe_cross_sq = xp.where(valid_cross, cross_sq, 1.0)
    two_area = xp.where(valid_cross, xp.sqrt(safe_cross_sq), 0.0)
    safe_two_area = xp.where(valid_cross, two_area, 1.0)

    face_area = 0.5 * two_area
    face_normal = xp.where(valid_cross[:, None], cross_f / safe_two_area[:, None], 0.0)

    # Interior dot products at corners 0, 1, 2 (outgoing edge pairs).
    d0 = xp.sum(e01 * (-e20), axis=-1)
    d1 = xp.sum(e12 * (-e01), axis=-1)
    d2 = xp.sum(e20 * (-e12), axis=-1)

    # Double-where guard on atan2 so inactive/degenerate slots never differentiate atan2(0, 0).
    a0 = xp.where(valid_cross, xp.arctan2(safe_two_area, xp.where(valid_cross, d0, 1.0)), 0.0)
    a1 = xp.where(valid_cross, xp.arctan2(safe_two_area, xp.where(valid_cross, d1, 1.0)), 0.0)
    a2 = xp.where(valid_cross, xp.arctan2(safe_two_area, xp.where(valid_cross, d2, 1.0)), 0.0)
    face_angles = xp.stack((a0, a1, a2), axis=-1)

    c0 = xp.where(valid_cross, d0 / safe_two_area, 0.0)
    c1 = xp.where(valid_cross, d1 / safe_two_area, 0.0)
    c2 = xp.where(valid_cross, d2 / safe_two_area, 0.0)
    face_cot = xp.stack((c0, c1, c2), axis=-1)

    # Corner cosines and 1 / sin(theta_k) with double-where guards.
    p0_sq = l01_sq * l20_sq
    p1_sq = l12_sq * l01_sq
    p2_sq = l20_sq * l12_sq
    denom0 = xp.sqrt(xp.where(valid_cross & (p0_sq > 0.0), p0_sq, 1.0))
    denom1 = xp.sqrt(xp.where(valid_cross & (p1_sq > 0.0), p1_sq, 1.0))
    denom2 = xp.sqrt(xp.where(valid_cross & (p2_sq > 0.0), p2_sq, 1.0))
    cos0 = xp.where(valid_cross, d0 / denom0, 1.0)
    cos1 = xp.where(valid_cross, d1 / denom1, 1.0)
    cos2 = xp.where(valid_cross, d2 / denom2, 1.0)
    inv_sin0 = xp.where(valid_cross, denom0 / safe_two_area, 0.0)
    inv_sin1 = xp.where(valid_cross, denom1 / safe_two_area, 0.0)
    inv_sin2 = xp.where(valid_cross, denom2 / safe_two_area, 0.0)
    face_edge_sq = xp.stack((l01_sq, l12_sq, l20_sq), axis=-1)
    face_inv_sin = xp.stack((inv_sin0, inv_sin1, inv_sin2), axis=-1)

    # C^2 smooth Meyer et al. (2003) mixed Voronoi / barycentric area per face corner.
    # On acute triangles with cos(theta_k) >= delta, s_k = 0 and A_{f,k} == vor_k bitwise.
    # Across cos(theta_k) in [0, delta], quintic smoothstep s_k blends smoothly to (A_f/2, A_f/4,
    # A_f/4) with exact partition of unity sum_k A_{f,k} = A_f and strict positivity everywhere.
    vor0 = 0.125 * (l01_sq * c2 + l20_sq * c1)
    vor1 = 0.125 * (l12_sq * c0 + l01_sq * c2)
    vor2 = 0.125 * (l20_sq * c1 + l12_sq * c0)

    delta = MEYER_BLEND_COS_BAND
    s0 = _smoothstep5((delta - cos0) / delta, xp=xp)
    s1 = _smoothstep5((delta - cos1) / delta, xp=xp)
    s2 = _smoothstep5((delta - cos2) / delta, xp=xp)
    w_obt = 1.0 - (1.0 - s0) * (1.0 - s1) * (1.0 - s2)
    ts0 = s0 * (1.0 - 0.5 * (s1 + s2) + (1.0 / 3.0) * s1 * s2)
    ts1 = s1 * (1.0 - 0.5 * (s2 + s0) + (1.0 / 3.0) * s2 * s0)
    ts2 = s2 * (1.0 - 0.5 * (s0 + s1) + (1.0 / 3.0) * s0 * s1)

    mix0 = (1.0 - w_obt) * vor0 + 0.25 * face_area * (w_obt + ts0)
    mix1 = (1.0 - w_obt) * vor1 + 0.25 * face_area * (w_obt + ts1)
    mix2 = (1.0 - w_obt) * vor2 + 0.25 * face_area * (w_obt + ts2)

    mix0 = xp.where(valid_cross, mix0, 0.0)
    mix1 = xp.where(valid_cross, mix1, 0.0)
    mix2 = xp.where(valid_cross, mix2, 0.0)

    face_in_blend = valid_cross & (
        ((cos0 > 0.0) & (cos0 < delta))
        | ((cos1 > 0.0) & (cos1 < delta))
        | ((cos2 > 0.0) & (cos2 < delta))
    )

    i0, i1, i2 = t.faces[:, 0], t.faces[:, 1], t.faces[:, 2]
    vertex_area = scatter_add(mix0, i0, v_size, xp=xp)
    vertex_area = vertex_area + scatter_add(mix1, i1, v_size, xp=xp)
    vertex_area = vertex_area + scatter_add(mix2, i2, v_size, xp=xp)
    vertex_area = xp.where(va, vertex_area, 0.0)

    # Area-weighted outward vertex normal: N_v = sum_{f ni v} A_f n_hat_f = 0.5 sum cross_f.
    half_cross = xp.where(valid_cross[:, None], 0.5 * cross_f, 0.0)
    n_sum = scatter_add(half_cross, i0, v_size, xp=xp)
    n_sum = n_sum + scatter_add(half_cross, i1, v_size, xp=xp)
    n_sum = n_sum + scatter_add(half_cross, i2, v_size, xp=xp)
    n_sum = xp.where(va[:, None], n_sum, 0.0)
    n_sq = xp.sum(n_sum * n_sum, axis=-1)
    valid_n = va & (n_sq > 0.0)
    vertex_normal_norm = xp.where(valid_n, xp.sqrt(xp.where(valid_n, n_sq, 1.0)), 0.0)
    safe_n_norm = xp.where(valid_n, vertex_normal_norm, 1.0)
    vertex_normal = xp.where(valid_n[:, None], n_sum / safe_n_norm[:, None], 0.0)

    # Cotangent mean-curvature vector:
    # 2 A_v K_v = sum_{f ni v} [ cot(theta_j)(p_v - p_k) + cot(theta_k)(p_v - p_j) ]
    #           = 2 grad_{x_v} A_total  (points outward on a convex sphere).
    k_contrib0 = c2[:, None] * (-e01) + c1[:, None] * e20
    k_contrib1 = c0[:, None] * (-e12) + c2[:, None] * e01
    k_contrib2 = c1[:, None] * (-e20) + c0[:, None] * e12

    k_sum = scatter_add(xp.where(valid_cross[:, None], k_contrib0, 0.0), i0, v_size, xp=xp)
    k_sum = k_sum + scatter_add(xp.where(valid_cross[:, None], k_contrib1, 0.0), i1, v_size, xp=xp)
    k_sum = k_sum + scatter_add(xp.where(valid_cross[:, None], k_contrib2, 0.0), i2, v_size, xp=xp)

    valid_va = va & (vertex_area > 0.0)
    safe_va = xp.where(valid_va, vertex_area, 1.0)
    mean_curvature_vector = xp.where(valid_va[:, None], k_sum / (2.0 * safe_va[:, None]), 0.0)
    twice_mean_curvature = xp.where(
        valid_va, xp.sum(mean_curvature_vector * vertex_normal, axis=-1), 0.0
    )

    # Cotangent weight row sum: sum_{j in N(v)} |w_ij| = 0.5 sum_{f ni v} (|cot_j| + |cot_k|).
    w_row0 = 0.5 * (xp.abs(c2) + xp.abs(c1))
    w_row1 = 0.5 * (xp.abs(c0) + xp.abs(c2))
    w_row2 = 0.5 * (xp.abs(c1) + xp.abs(c0))
    cot_row = scatter_add(xp.where(valid_cross, w_row0, 0.0), i0, v_size, xp=xp)
    cot_row = cot_row + scatter_add(xp.where(valid_cross, w_row1, 0.0), i1, v_size, xp=xp)
    cot_row = cot_row + scatter_add(xp.where(valid_cross, w_row2, 0.0), i2, v_size, xp=xp)
    cot_row = xp.where(va, cot_row, 0.0)

    # Exact angle-deficit Gaussian curvature: Theta_v = 2 pi - sum_{f ni v} theta_{f,v}.
    angle_sum = scatter_add(a0, i0, v_size, xp=xp)
    angle_sum = angle_sum + scatter_add(a1, i1, v_size, xp=xp)
    angle_sum = angle_sum + scatter_add(a2, i2, v_size, xp=xp)
    angle_deficit = xp.where(va, TWO_PI - angle_sum, 0.0)
    gaussian_curvature = xp.where(valid_va, angle_deficit / safe_va, 0.0)

    # Edge lengths (with periodic image unwrapping).
    edge_shift = _periodic_shift_3d(t.edge_image, t.periods, xp=xp)
    edge_vec = position[t.edges[:, 1]] + edge_shift - position[t.edges[:, 0]]
    edge_vec = xp.where(ea[:, None], edge_vec, 0.0)
    edge_length = guarded_norm(edge_vec, ea, xp=xp)

    total_area = xp.sum(face_area)

    # Translation-invariant enclosed signed volume (closed surfaces only).
    active_count = xp.maximum(xp.sum(xp.where(va, 1.0, 0.0)), 1.0)
    centroid = xp.sum(xp.where(va[:, None], position, 0.0), axis=0) / active_count
    q0 = xp.where(fa[:, None], p0 - centroid[None, :], 0.0)
    q1 = xp.where(fa[:, None], p1 - centroid[None, :], 0.0)
    q2 = xp.where(fa[:, None], p2 - centroid[None, :], 0.0)
    vol_closed = xp.sum(xp.where(fa, xp.sum(q0 * xp.cross(q1, q2), axis=-1), 0.0)) / 6.0
    volume = xp.where(t.closed, vol_closed, 0.0)

    return Geometry(
        face_area=face_area,
        face_normal=face_normal,
        face_angles=face_angles,
        face_cot=face_cot,
        face_edge_sq=face_edge_sq,
        face_inv_sin=face_inv_sin,
        face_in_blend=face_in_blend,
        edge_length=edge_length,
        vertex_area=vertex_area,
        vertex_normal=vertex_normal,
        vertex_normal_norm=vertex_normal_norm,
        mean_curvature_vector=mean_curvature_vector,
        twice_mean_curvature=twice_mean_curvature,
        angle_deficit=angle_deficit,
        gaussian_curvature=gaussian_curvature,
        total_area=total_area,
        volume=volume,
        cotangent_row_sum=cot_row,
    )


def energy_terms_from_geometry(g, topology, mechanics, *, xp=jnp):
    """(bending_per_vertex, gaussian_per_vertex, area_scalar, volume_scalar) from Geometry."""
    t, m = topology, mechanics
    va = t.vertex_active

    diff_h = g.twice_mean_curvature - m.spontaneous_curvature
    bending = xp.where(va, 0.5 * m.bending_modulus * diff_h * diff_h * g.vertex_area, 0.0)
    gaussian = xp.where(va, m.gaussian_modulus * g.angle_deficit, 0.0)

    a0 = m.preferred_area[0]
    area_e = 0.5 * m.area_modulus[0] * (g.total_area - a0) ** 2 / a0

    v0 = m.preferred_volume[0]
    vol_quad = 0.5 * m.volume_modulus[0] * (g.volume - v0) ** 2 / v0
    vol_p = -m.pressure_difference[0] * g.volume
    volume_e = xp.where(t.closed, vol_p + vol_quad, 0.0)
    return bending, gaussian, area_e, volume_e


def energy_terms(position, topology, mechanics, *, xp=jnp):
    """(bending_per_vertex, gaussian_per_vertex, area_scalar, volume_scalar)."""
    g = geometry(position, topology, xp=xp)
    return energy_terms_from_geometry(g, topology, mechanics, xp=xp)


def energy(position, topology, mechanics, *, xp=jnp):
    bending, gaussian, area_e, volume_e = energy_terms(position, topology, mechanics, xp=xp)
    return xp.sum(bending) + xp.sum(gaussian) + area_e + volume_e


def energy_magnitude_from_geometry(g, topology, mechanics, *, xp=jnp):
    """Sum of absolute energy terms from precomputed Geometry."""
    t, m = topology, mechanics
    va = t.vertex_active

    diff_h = g.twice_mean_curvature - m.spontaneous_curvature
    bending = xp.where(va, 0.5 * m.bending_modulus * diff_h * diff_h * g.vertex_area, 0.0)
    gaussian = xp.where(va, m.gaussian_modulus * g.angle_deficit, 0.0)

    a0 = m.preferred_area[0]
    area_e = 0.5 * m.area_modulus[0] * (g.total_area - a0) ** 2 / a0

    v0 = m.preferred_volume[0]
    vol_quad = xp.where(t.closed, 0.5 * m.volume_modulus[0] * (g.volume - v0) ** 2 / v0, 0.0)
    vol_p = xp.where(t.closed, xp.abs(m.pressure_difference[0] * g.volume), 0.0)
    return (
        xp.sum(xp.abs(bending))
        + xp.sum(xp.abs(gaussian))
        + xp.abs(area_e)
        + xp.abs(vol_quad)
        + vol_p
    )


def energy_magnitude(position, topology, mechanics, *, xp=jnp):
    """Sum of absolute energy terms: the scale that floating-point rounding acts on."""
    return energy_magnitude_from_geometry(
        geometry(position, topology, xp=xp), topology, mechanics, xp=xp
    )


def forces(position, topology, mechanics):
    """Conservative forces F = -dE/dx via jax.grad, strictly zero on inactive vertices."""
    grad = jax.grad(energy)(position, topology, mechanics)
    return jnp.where(topology.vertex_active[:, None], -grad, 0.0)


def energy_and_forces(position, topology, mechanics):
    """(E, F = -dE/dx) in a single value_and_grad pass."""
    val, grad = jax.value_and_grad(energy)(position, topology, mechanics)
    return val, jnp.where(topology.vertex_active[:, None], -grad, 0.0)


def domain_valid_from_geometry(g, position, topology, length_floor, angle_floor, *, xp=jnp):
    """Fail-closed geometric validity from precomputed Geometry."""
    t = topology
    va, fa, ea = t.vertex_active, t.face_active, t.edge_active
    max_angle = np.pi - angle_floor

    ok = xp.all(xp.isfinite(position))
    ok = ok & xp.all(xp.where(ea, g.edge_length >= length_floor, True))
    ok = ok & xp.all(xp.where(fa, g.face_area > 0.0, True))
    ok = ok & xp.all(
        xp.where(
            fa[:, None],
            (g.face_angles >= angle_floor) & (g.face_angles <= max_angle),
            True,
        )
    )
    fa_area = xp.where(fa, g.face_area, 0.0)
    incident_area = scatter_add(
        xp.broadcast_to(fa_area[:, None], t.faces.shape).reshape(-1),
        t.faces.reshape(-1),
        va.shape[0],
        xp=xp,
    )
    ok = ok & xp.all(
        xp.where(
            va,
            (g.vertex_area > 0.0)
            & (g.vertex_normal_norm > 0.0)
            & (g.vertex_normal_norm >= NORMAL_CONDITION_FLOOR * incident_area),
            True,
        )
    )
    ok = ok & xp.where(t.closed, g.volume > 0.0, True)

    gb_target = TWO_PI * xp.asarray(t.euler_characteristic, dtype=xp.float64)
    gb_sum = xp.sum(g.angle_deficit)
    gb_scale = TWO_PI * xp.maximum(xp.sum(xp.where(va, 1.0, 0.0)), 1.0)
    ok = ok & (xp.abs(gb_sum - gb_target) <= GAUSS_BONNET_RTOL * gb_scale)
    return ok


def domain_valid(position, topology, length_floor, angle_floor, *, xp=jnp):
    """Fail-closed geometric validity: finite, edge/angle bounds, positive areas and volume."""
    return domain_valid_from_geometry(
        geometry(position, topology, xp=xp), position, topology, length_floor, angle_floor, xp=xp
    )


def step_rate_bound_from_geometry(g, topology, mechanics, friction, *, xp=jnp):
    """Conservative explicit stiffness rate bound rho >= lambda_max(eta^-1 H) from Geometry.

    Every quadratic-form contribution (the full Term I Gauss-Newton bending square over
    dk_v . n_hat_v - 2 H_v dA_v + (k_perp . dN_v)/||N_v|| using exact closed-form Meyer-Voronoi
    and smooth-blend area-gradient bounds, Term II normal-cancellation derivatives d(n_hat_v)/dx
    and d^2(n_hat_v)/dx^2 up to 1/||N_v||^2 plus obtuse curvature derivatives, Term III Voronoi
    and smooth-Meyer transition second derivatives, Gaussian angle-deficit Hessian with
    1/sin(theta), area tension, and closed-volume pressure) is assembled onto its incident
    vertices BEFORE dividing by local friction eta_v, so heterogeneous friction, folded/creased
    vertices with small ||N_v||, high-aspect acute Voronoi triangles, graded dual areas, and
    obtuse triangles with non-uniform kappa_bar cannot under-bound lambda_max(eta^-1 H).
    """
    t, m = topology, mechanics
    va, fa, ea = t.vertex_active, t.face_active, t.edge_active
    v_size = va.shape[0]
    i0, i1, i2 = t.faces[:, 0], t.faces[:, 1], t.faces[:, 2]
    faces_flat = t.faces.reshape(-1)

    def _scatter_faces(v0, v1, v2):
        return scatter_add(xp.stack((v0, v1, v2), axis=1).reshape(-1), faces_flat, v_size, xp=xp)

    safe_va = xp.where(va & (g.vertex_area > 0.0), g.vertex_area, 1.0)
    safe_eta = xp.where(va, friction, 1.0)
    safe_n = xp.where(va & (g.vertex_normal_norm > 0.0), g.vertex_normal_norm, 1.0)

    kv = xp.where(va, m.bending_modulus, 0.0)
    w_v = g.cotangent_row_sum
    h_v = g.twice_mean_curvature
    abs_h = xp.abs(h_v)
    dh_v = xp.abs(h_v - m.spontaneous_curvature)

    c0 = xp.where(fa, g.face_cot[:, 0], 0.0)
    c1 = xp.where(fa, g.face_cot[:, 1], 0.0)
    c2 = xp.where(fa, g.face_cot[:, 2], 0.0)
    ac0, ac1, ac2 = xp.abs(c0), xp.abs(c1), xp.abs(c2)

    l01_sq = g.face_edge_sq[:, 0]
    l12_sq = g.face_edge_sq[:, 1]
    l20_sq = g.face_edge_sq[:, 2]
    m01, m12, m20 = fa & (l01_sq > 0.0), fa & (l12_sq > 0.0), fa & (l20_sq > 0.0)
    l01 = xp.where(m01, xp.sqrt(xp.where(m01, l01_sq, 1.0)), 0.0)
    l12 = xp.where(m12, xp.sqrt(xp.where(m12, l12_sq, 1.0)), 0.0)
    l20 = xp.where(m20, xp.sqrt(xp.where(m20, l20_sq, 1.0)), 0.0)
    inv_l01 = xp.where(m01, 1.0 / xp.where(m01, l01, 1.0), 0.0)
    inv_l12 = xp.where(m12, 1.0 / xp.where(m12, l12, 1.0), 0.0)
    inv_l20 = xp.where(m20, 1.0 / xp.where(m20, l20, 1.0), 0.0)
    inv_l01_sq = inv_l01 * inv_l01
    inv_l12_sq = inv_l12 * inv_l12
    inv_l20_sq = inv_l20 * inv_l20
    inv_sin0 = xp.where(fa, g.face_inv_sin[:, 0], 0.0)
    inv_sin1 = xp.where(fa, g.face_inv_sin[:, 1], 0.0)
    inv_sin2 = xp.where(fa, g.face_inv_sin[:, 2], 0.0)

    # Per-vertex incident edge-length sum L_v = sum_{e ni v} l_e (exact 1-norm bound of dN_v).
    el_active = xp.where(ea, g.edge_length, 0.0)
    edge_len_sum = scatter_add(
        xp.stack((el_active, el_active), axis=1).reshape(-1),
        t.edges.reshape(-1),
        v_size,
        xp=xp,
    )

    # 1. Helfrich bending stiffness: exact Loewner-order Term I square over
    # (dk_v . n_hat_v - 2 H_v dA_v + (k_perp . dN_v)/||N_v||)^2, exact normal-derivative Term II
    # bounds (1/||N_v|| and 1/||N_v||^2), and curvature / Voronoi / smooth-Meyer Term IIc & III.
    # Exact 1-norm of dk_v where k_{f,0} = n_hat_f x e12:
    # ||dk_{f,0}|| <= (|c1| + |c2|)||dx0|| + max(|c2|, 1)||dx1|| + max(|c1|, 1)||dx2||.
    m01_k = xp.where(fa, xp.maximum(ac2, 1.0), 0.0)
    m12_k = xp.where(fa, xp.maximum(ac0, 1.0), 0.0)
    m20_k = xp.where(fa, xp.maximum(ac1, 1.0), 0.0)
    dk_nbr_sum = _scatter_faces(m01_k + m20_k, m12_k + m01_k, m20_k + m12_k)
    m_dk_v = 2.0 * w_v + dk_nbr_sum

    # Exact closed-form Meyer-Voronoi gradient norms ||grad_{p_m} vor_{f,k}|| via squared edge
    # lengths (a=l12^2, b=l20^2, c=l01^2): vor0 = (a(b+c) - (b-c)^2) / (32 A_f), etc.
    af = g.face_area
    valid_af = fa & (af > 0.0)
    safe_2a = xp.where(valid_af, 2.0 * af, 1.0)
    inv_32a = xp.where(valid_af, 1.0 / (16.0 * safe_2a), 0.0)
    d0_dot = safe_2a * c0
    d1_dot = safe_2a * c1
    d2_dot = safe_2a * c2
    a_sq, b_sq, c_sq = l12_sq, l20_sq, l01_sq
    vor0 = 0.125 * (c_sq * c2 + b_sq * c1)
    vor1 = 0.125 * (a_sq * c0 + c_sq * c2)
    vor2 = 0.125 * (b_sq * c1 + a_sq * c0)

    def _safe_sqrt_af(val):
        pos = valid_af & (val > 0.0)
        return xp.where(pos, xp.sqrt(xp.where(pos, val, 1.0)), 0.0)

    def _vor_grad_norms(qa, qb, qc):
        n0 = 2.0 * _safe_sqrt_af(qb * qb * b_sq + qc * qc * c_sq + 2.0 * qb * qc * d0_dot)
        n1 = 2.0 * _safe_sqrt_af(qc * qc * c_sq + qa * qa * a_sq + 2.0 * qc * qa * d1_dot)
        n2 = 2.0 * _safe_sqrt_af(qa * qa * a_sq + qb * qb * b_sq + 2.0 * qa * qb * d2_dot)
        return n0, n1, n2

    dv0_0, dv0_1, dv0_2 = _vor_grad_norms(
        (b_sq + c_sq - 8.0 * vor0 * c0) * inv_32a,
        (a_sq - 2.0 * (b_sq - c_sq) - 8.0 * vor0 * c1) * inv_32a,
        (a_sq + 2.0 * (b_sq - c_sq) - 8.0 * vor0 * c2) * inv_32a,
    )
    dv1_0, dv1_1, dv1_2 = _vor_grad_norms(
        (b_sq + 2.0 * (c_sq - a_sq) - 8.0 * vor1 * c0) * inv_32a,
        (c_sq + a_sq - 8.0 * vor1 * c1) * inv_32a,
        (b_sq - 2.0 * (c_sq - a_sq) - 8.0 * vor1 * c2) * inv_32a,
    )
    dv2_0, dv2_1, dv2_2 = _vor_grad_norms(
        (c_sq - 2.0 * (a_sq - b_sq) - 8.0 * vor2 * c0) * inv_32a,
        (c_sq + 2.0 * (a_sq - b_sq) - 8.0 * vor2 * c1) * inv_32a,
        (a_sq + b_sq - 8.0 * vor2 * c2) * inv_32a,
    )

    # Exact angle gradient norms ||grad_{p_m} theta_j|| and C^2 Meyer smoothstep derivatives
    # (identically zero outside cos(theta_j) in (0, MEYER_BLEND_COS_BAND)).
    gt0_0, gt0_1, gt0_2 = l12 * inv_l01 * inv_l20, inv_l01, inv_l20
    gt1_0, gt1_1, gt1_2 = inv_l01, l20 * inv_l12 * inv_l01, inv_l12
    gt2_0, gt2_1, gt2_2 = inv_l20, inv_l12, l01 * inv_l20 * inv_l12

    cos0 = xp.where(fa, xp.cos(g.face_angles[:, 0]), 1.0)
    cos1 = xp.where(fa, xp.cos(g.face_angles[:, 1]), 1.0)
    cos2 = xp.where(fa, xp.cos(g.face_angles[:, 2]), 1.0)
    sin0 = xp.where(fa, xp.sin(g.face_angles[:, 0]), 0.0)
    sin1 = xp.where(fa, xp.sin(g.face_angles[:, 1]), 0.0)
    sin2 = xp.where(fa, xp.sin(g.face_angles[:, 2]), 0.0)
    delta = MEYER_BLEND_COS_BAND
    t0 = xp.clip((delta - cos0) / delta, 0.0, 1.0)
    t1 = xp.clip((delta - cos1) / delta, 0.0, 1.0)
    t2 = xp.clip((delta - cos2) / delta, 0.0, 1.0)
    s0 = t0 * t0 * t0 * (10.0 - 15.0 * t0 + 6.0 * t0 * t0)
    s1 = t1 * t1 * t1 * (10.0 - 15.0 * t1 + 6.0 * t1 * t1)
    s2 = t2 * t2 * t2 * (10.0 - 15.0 * t2 + 6.0 * t2 * t2)
    ds0_dth = 30.0 * t0 * t0 * (1.0 - t0) * (1.0 - t0) * sin0 / delta
    ds1_dth = 30.0 * t1 * t1 * (1.0 - t1) * (1.0 - t1) * sin1 / delta
    ds2_dth = 30.0 * t2 * t2 * (1.0 - t2) * (1.0 - t2) * sin2 / delta

    w_obt = 1.0 - (1.0 - s0) * (1.0 - s1) * (1.0 - s2)
    ts0 = s0 * (1.0 - 0.5 * (s1 + s2) + (1.0 / 3.0) * s1 * s2)
    ts1 = s1 * (1.0 - 0.5 * (s2 + s0) + (1.0 / 3.0) * s2 * s0)
    ts2 = s2 * (1.0 - 0.5 * (s0 + s1) + (1.0 / 3.0) * s0 * s1)

    q0_b, q1_b, q2_b = 0.25 * af - vor0, 0.25 * af - vor1, 0.25 * af - vor2
    dw0 = (1.0 - s1) * (1.0 - s2)
    dw1 = (1.0 - s2) * (1.0 - s0)
    dw2 = (1.0 - s0) * (1.0 - s1)
    dts0_0 = 1.0 - 0.5 * (s1 + s2) + (1.0 / 3.0) * s1 * s2
    dts1_1 = 1.0 - 0.5 * (s2 + s0) + (1.0 / 3.0) * s2 * s0
    dts2_2 = 1.0 - 0.5 * (s0 + s1) + (1.0 / 3.0) * s0 * s1

    b0_t0 = xp.abs(q0_b * dw0 + 0.25 * af * dts0_0) * ds0_dth
    b0_t1 = xp.abs(q0_b * dw1 + 0.25 * af * s0 * (-0.5 + (1.0 / 3.0) * s2)) * ds1_dth
    b0_t2 = xp.abs(q0_b * dw2 + 0.25 * af * s0 * (-0.5 + (1.0 / 3.0) * s1)) * ds2_dth

    b1_t0 = xp.abs(q1_b * dw0 + 0.25 * af * s1 * (-0.5 + (1.0 / 3.0) * s2)) * ds0_dth
    b1_t1 = xp.abs(q1_b * dw1 + 0.25 * af * dts1_1) * ds1_dth
    b1_t2 = xp.abs(q1_b * dw2 + 0.25 * af * s1 * (-0.5 + (1.0 / 3.0) * s0)) * ds2_dth

    b2_t0 = xp.abs(q2_b * dw0 + 0.25 * af * s2 * (-0.5 + (1.0 / 3.0) * s1)) * ds0_dth
    b2_t1 = xp.abs(q2_b * dw1 + 0.25 * af * s2 * (-0.5 + (1.0 / 3.0) * s0)) * ds1_dth
    b2_t2 = xp.abs(q2_b * dw2 + 0.25 * af * dts2_2) * ds2_dth

    one_m_w = 1.0 - w_obt
    fw0, fw1, fw2 = 0.125 * (w_obt + ts0), 0.125 * (w_obt + ts1), 0.125 * (w_obt + ts2)

    # Full corner area-gradient upper bounds B_{f,k,m} >= ||grad_{p_m} A_{f,k}||.
    ba0_0 = xp.where(
        fa, one_m_w * dv0_0 + fw0 * l12 + b0_t0 * gt0_0 + b0_t1 * gt1_0 + b0_t2 * gt2_0, 0.0
    )
    ba0_1 = xp.where(
        fa, one_m_w * dv0_1 + fw0 * l20 + b0_t0 * gt0_1 + b0_t1 * gt1_1 + b0_t2 * gt2_1, 0.0
    )
    ba0_2 = xp.where(
        fa, one_m_w * dv0_2 + fw0 * l01 + b0_t0 * gt0_2 + b0_t1 * gt1_2 + b0_t2 * gt2_2, 0.0
    )
    ba1_0 = xp.where(
        fa, one_m_w * dv1_0 + fw1 * l12 + b1_t0 * gt0_0 + b1_t1 * gt1_0 + b1_t2 * gt2_0, 0.0
    )
    ba1_1 = xp.where(
        fa, one_m_w * dv1_1 + fw1 * l20 + b1_t0 * gt0_1 + b1_t1 * gt1_1 + b1_t2 * gt2_1, 0.0
    )
    ba1_2 = xp.where(
        fa, one_m_w * dv1_2 + fw1 * l01 + b1_t0 * gt0_2 + b1_t1 * gt1_2 + b1_t2 * gt2_2, 0.0
    )
    ba2_0 = xp.where(
        fa, one_m_w * dv2_0 + fw2 * l12 + b2_t0 * gt0_0 + b2_t1 * gt1_0 + b2_t2 * gt2_0, 0.0
    )
    ba2_1 = xp.where(
        fa, one_m_w * dv2_1 + fw2 * l20 + b2_t0 * gt0_1 + b2_t1 * gt1_1 + b2_t2 * gt2_1, 0.0
    )
    ba2_2 = xp.where(
        fa, one_m_w * dv2_2 + fw2 * l01 + b2_t0 * gt0_2 + b2_t1 * gt1_2 + b2_t2 * gt2_2, 0.0
    )
    m_da_v = _scatter_faces(ba0_0 + ba0_1 + ba0_2, ba1_0 + ba1_1 + ba1_2, ba2_0 + ba2_1 + ba2_2)

    # Tangential component k_perp = k_v - (k_v . n_hat_v) n_hat_v of k_v = 2 A_v K_v.
    k_vec = 2.0 * g.vertex_area[:, None] * g.mean_curvature_vector
    p_v = 2.0 * g.vertex_area * h_v
    k_perp = k_vec - p_v[:, None] * g.vertex_normal
    k_perp_norm = guarded_norm(k_perp, va, xp=xp)
    k_perp_over_n = xp.where(va, k_perp_norm / safe_n, 0.0)

    # Exact unified Term I Loewner bound via single weighted Cauchy-Schwarz over all 3 pieces:
    # (kv/(4 A_v)) (dk_v.n_hat - 2 h_v dA_v + (k_perp.dN_v)/||N_v||)^2
    #   <= (kv S_v / (4 A_v)) (Q_k + 2 |h_v| Q_A + (||k_perp||/||N_v||) Q_N),
    # with S_v = M_{k,v} + 2 |h_v| M_{A,v} + (||k_perp||/||N_v||) L_v (zero division by zero).
    s_term1_v = m_dk_v + 2.0 * abs_h * m_da_v + k_perp_over_n * edge_len_sum
    t1_scale = xp.where(va, (kv * s_term1_v) / (4.0 * safe_va), 0.0)

    # Term IIa cross term: kv |2 H_v - C0_v| ||dk_v|| ||dN_v|| / ||N_v|| via L_v / M_k split.
    safe_m_dk = xp.where(va & (m_dk_v > 0.0), m_dk_v, 1.0)
    safe_l_sum = xp.where(va & (edge_len_sum > 0.0), edge_len_sum, 1.0)
    c_dk_term2a = xp.where(va, 0.5 * kv * dh_v * edge_len_sum / (safe_n * safe_m_dk), 0.0)
    w_dn_term2a = xp.where(va, 0.5 * kv * dh_v * m_dk_v / (safe_n * safe_l_sum), 0.0)
    # Term IIb second derivative of n_hat_v: (kv/2)|2 H_v - C0_v| |k_v . d^2 n_hat_v|
    # <= U_v ||d^2 N_v|| + w_dn_term2b ||dN_v||^2 with exact spectral bound on the quadratic form.
    spec_sq = p_v * p_v + 4.0 * k_perp_norm * k_perp_norm
    spec_pos = va & (spec_sq > 0.0)
    spec_n = xp.abs(p_v) + xp.where(spec_pos, xp.sqrt(xp.where(spec_pos, spec_sq, 1.0)), 0.0)
    u_d2n = xp.where(va, 0.5 * kv * dh_v * k_perp_norm / safe_n, 0.0)
    w_dn_term2b = xp.where(va, 0.25 * kv * dh_v * spec_n / (safe_n * safe_n), 0.0)

    # Scatter Q_k (Term I + Term IIa), Q_A (Term I), and Q_N / ||d^2 N_v|| (Term I + Term II).
    ck_tot = t1_scale + c_dk_term2a * m_dk_v
    bend_self = ck_tot * (2.0 * w_v)
    bend_nbr0 = xp.where(fa, ck_tot[i1] * m01_k + ck_tot[i2] * m20_k, 0.0)
    bend_nbr1 = xp.where(fa, ck_tot[i2] * m12_k + ck_tot[i0] * m01_k, 0.0)
    bend_nbr2 = xp.where(fa, ck_tot[i0] * m20_k + ck_tot[i1] * m12_k, 0.0)

    ca_v = t1_scale * (2.0 * abs_h)
    area_t1_f0 = xp.where(fa, ca_v[i0] * ba0_0 + ca_v[i1] * ba1_0 + ca_v[i2] * ba2_0, 0.0)
    area_t1_f1 = xp.where(fa, ca_v[i0] * ba0_1 + ca_v[i1] * ba1_1 + ca_v[i2] * ba2_1, 0.0)
    area_t1_f2 = xp.where(fa, ca_v[i0] * ba0_2 + ca_v[i1] * ba1_2 + ca_v[i2] * ba2_2, 0.0)

    wl_dn = t1_scale * k_perp_over_n + (w_dn_term2a + w_dn_term2b) * edge_len_sum
    norm_f0 = xp.where(fa, 0.5 * l12 * (wl_dn[i1] + wl_dn[i2]) + 0.5 * (u_d2n[i1] + u_d2n[i2]), 0.0)
    norm_f1 = xp.where(fa, 0.5 * l20 * (wl_dn[i2] + wl_dn[i0]) + 0.5 * (u_d2n[i2] + u_d2n[i0]), 0.0)
    norm_f2 = xp.where(fa, 0.5 * l01 * (wl_dn[i0] + wl_dn[i1]) + 0.5 * (u_d2n[i0] + u_d2n[i1]), 0.0)

    # Term IIc (d^2 k_v . n_hat_v) and Term III (0.5 kv |C0^2 - h^2| |d^2 A_v|), including
    # acute Meyer-Voronoi O(aspect^2 / sin(theta)) second derivatives outside the blend band.
    kh2_v = kv * xp.abs(m.spontaneous_curvature * m.spontaneous_curvature - h_v * h_v)
    kh_v = kv * dh_v
    kh2_f = xp.maximum(kh2_v[i0], xp.maximum(kh2_v[i1], kh2_v[i2]))
    kh_f = xp.maximum(kh_v[i0], xp.maximum(kh_v[i1], kh_v[i2]))
    w_f = 1.0 + ac0 + ac1 + ac2
    s_f = xp.maximum(inv_sin0, xp.maximum(inv_sin1, inv_sin2))
    max_l_sq_f = xp.maximum(l01_sq, xp.maximum(l12_sq, l20_sq))
    inv_min_l_sq_f = xp.maximum(inv_l01_sq, xp.maximum(inv_l12_sq, inv_l20_sq))
    has_inv_min = fa & (inv_min_l_sq_f > 0.0)
    inv_min_l_f = xp.where(has_inv_min, xp.sqrt(xp.where(has_inv_min, inv_min_l_sq_f, 1.0)), 0.0)
    aspect_sq_f = max_l_sq_f * inv_min_l_sq_f
    vor_d2_f = one_m_w * (0.5 * aspect_sq_f * s_f + 2.0 * w_f) + w_obt * (2.0 * w_f)
    band_f = xp.where(g.face_in_blend, (12.0 / MEYER_BLEND_COS_BAND) * aspect_sq_f, 0.0)
    has_max_l = fa & (max_l_sq_f > 0.0)
    max_l_f = xp.where(has_max_l, xp.sqrt(xp.where(has_max_l, max_l_sq_f, 1.0)), 0.0)
    d2k_scale = xp.maximum(
        2.0 * (s_f * s_f) * inv_min_l_f,
        2.0 * (max_l_f * max_l_sq_f) / (safe_2a * safe_2a),
    )
    geom_f = xp.where(
        fa,
        kh2_f * (vor_d2_f + band_f) + kh_f * d2k_scale,
        0.0,
    )

    # 2. Non-uniform Gaussian curvature angle-deficit Hessian: exact per-face 1/sin(theta)
    # quadratic-form bound scattered to incident vertices before dividing by eta_v.
    kb0 = m.gaussian_modulus[i0]
    kb1 = m.gaussian_modulus[i1]
    kb2 = m.gaussian_modulus[i2]
    kb_mean = (kb0 + kb1 + kb2) / 3.0
    dk0 = xp.abs(kb0 - kb_mean)
    dk1 = xp.abs(kb1 - kb_mean)
    dk2 = xp.abs(kb2 - kb_mean)
    g_f0 = xp.where(
        fa,
        6.0
        * (
            dk0 * inv_sin0 * (inv_l01_sq + inv_l20_sq)
            + dk1 * inv_sin1 * inv_l01_sq
            + dk2 * inv_sin2 * inv_l20_sq
        ),
        0.0,
    )
    g_f1 = xp.where(
        fa,
        6.0
        * (
            dk1 * inv_sin1 * (inv_l12_sq + inv_l01_sq)
            + dk2 * inv_sin2 * inv_l12_sq
            + dk0 * inv_sin0 * inv_l01_sq
        ),
        0.0,
    )
    g_f2 = xp.where(
        fa,
        6.0
        * (
            dk2 * inv_sin2 * (inv_l20_sq + inv_l12_sq)
            + dk0 * inv_sin0 * inv_l20_sq
            + dk1 * inv_sin1 * inv_l12_sq
        ),
        0.0,
    )

    # 3. Global area elasticity (exact eta-weighted rank-1 + per-face tension Hessian).
    a0 = m.preferred_area[0]
    grad_a = g.vertex_area[:, None] * g.mean_curvature_vector
    grad_a_eta = xp.sum(xp.where(va[:, None], (grad_a * grad_a) / safe_eta[:, None], 0.0))
    area_rank1 = (m.area_modulus[0] / a0) * grad_a_eta
    tension_mag = m.area_modulus[0] * xp.abs(g.total_area - a0) / a0
    ah0 = xp.where(fa, 2.0 * tension_mag * (1.0 + ac2 + ac1), 0.0)
    ah1 = xp.where(fa, 2.0 * tension_mag * (1.0 + ac0 + ac2), 0.0)
    ah2 = xp.where(fa, 2.0 * tension_mag * (1.0 + ac1 + ac0), 0.0)

    face_diag = _scatter_faces(
        bend_nbr0 + area_t1_f0 + norm_f0 + geom_f + g_f0 + ah0,
        bend_nbr1 + area_t1_f1 + norm_f1 + geom_f + g_f1 + ah1,
        bend_nbr2 + area_t1_f2 + norm_f2 + geom_f + g_f2 + ah2,
    )

    # 4. Closed-surface volume / pressure coupling (exact eta-weighted rank-1 + Hessian).
    v0 = m.preferred_volume[0]
    grad_v = (1.0 / 3.0) * g.vertex_normal_norm[:, None] * g.vertex_normal
    grad_v_eta = xp.sum(xp.where(va[:, None], (grad_v * grad_v) / safe_eta[:, None], 0.0))
    vol_rank1 = xp.where(t.closed, (m.volume_modulus[0] / v0) * grad_v_eta, 0.0)

    p_eff = xp.abs(m.pressure_difference[0]) + m.volume_modulus[0] * xp.abs(g.volume - v0) / v0
    vol_hess = xp.where(t.closed, 2.0 * p_eff * edge_len_sum, 0.0)

    local_rate = xp.where(va, (bend_self + face_diag + vol_hess) / safe_eta, 0.0)
    return xp.max(local_rate) + area_rank1 + vol_rank1


def step_rate_bound(position, topology, mechanics, friction, *, xp=jnp):
    """Conservative explicit stiffness rate bound rho >= lambda_max(eta^-1 H) for Euler/RK4."""
    return step_rate_bound_from_geometry(
        geometry(position, topology, xp=xp), topology, mechanics, friction, xp=xp
    )
