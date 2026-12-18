"""Pure-host 3-D triangulated mesh bridge and Spatial Replay v2 (@3) exporter for FR-69.

Provides:
1. ``triangulated_mesh_patch_graph``: pure-NumPy extraction of Meyer et al. (2003) smooth C^2 dual
   vertex areas A_v (um^2), nonnegative cotangent edge conductances
   w_ij = 0.5 * (cot(alpha_ij) + cot(beta_ij)), enclosed signed volume V (um^3) for closed
   surfaces, and ready-to-declare FR-69 ``patches`` / ``edges`` blocks for
   ``cells.operator.volume_surface_exchange@1``.
2. ``export_volume_surface_replay``: pure-host writer of checked ``cells.experiment_package@3``
   Spatial Replay v2 packages using existing ``sheet_geometry@1``, ``surface_quantity@1``, and
   ``entity_quantity@1`` capabilities with zero contract changes and authentic FR-69 provenance.

Hard isolation invariants (D148 zero-diff):
- Pure host: imports ONLY Python stdlib, ``numpy``, and ``cells.records.spatial_replay*``. Zero
  direct or transitive JAX imports, and zero imports from ``cells.laws``, ``cells.models``,
  ``cells.operators``, ``cells.execution``, or ``cells.definitions``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V

__all__ = [
    "MEYER_BLEND_COS_BAND",
    "MODEL_ID",
    "OPERATOR_ID",
    "RECORDER",
    "MeshPatchGraph",
    "export_volume_surface_replay",
    "triangulated_mesh_patch_graph",
]

RECORDER = {"module": "cells.records.volume_surface_replay", "version": "0.1.0"}
MODEL_ID = "cells.model.resolved_pump_composite@1"
OPERATOR_ID = "cells.operator.volume_surface_exchange@1"
# Exact match to cells.laws.mechanics.membrane_surface.MEYER_BLEND_COS_BAND (D526).
MEYER_BLEND_COS_BAND = 0.05
COTANGENT_ROUNDING_TOL = 1e-12


@dataclass(frozen=True)
class MeshPatchGraph:
    """Pure-host patch/edge surface graph extracted from a 3-D triangulated mesh."""

    patch_ids: tuple[str, ...]
    patch_areas_um2: np.ndarray  # [V] float64 > 0
    edge_ids: tuple[str, ...]
    edge_pairs: np.ndarray  # [E, 2] int64 canonical undirected (a < b)
    edge_conductances: np.ndarray  # [E] float64 >= 0
    total_area_um2: float
    enclosed_volume_um3: float | None
    enclosed_volume_pL: float | None

    def to_operator_blocks(
        self,
        *,
        species_ids: Sequence[str],
        bulk_node: Mapping[str, str] | Sequence[Mapping[str, str] | None] | None = None,
        initial_amounts_fmol: Mapping[str, float | Sequence[float] | np.ndarray] | None = None,
        binding_scale: float | Sequence[float] | np.ndarray | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build JSON-serializable ``patches`` and ``edges`` blocks for FR-69 declarations."""
        n_v = len(self.patch_ids)
        sp_list = [str(s) for s in species_ids]
        if not sp_list:
            raise ValueError("species_ids must be a non-empty sequence")

        if bulk_node is None:
            bulk_per_patch: list[dict[str, str] | None] = [None] * n_v
        elif isinstance(bulk_node, Mapping):
            bulk_per_patch = [dict(bulk_node) for _ in range(n_v)]
        else:
            if len(bulk_node) != n_v:
                raise ValueError(f"bulk_node sequence length {len(bulk_node)} != {n_v}")
            bulk_per_patch = [None if b is None else dict(b) for b in bulk_node]

        if binding_scale is None:
            scale_arr = np.asarray(
                [0.0 if b is None else 1.0 for b in bulk_per_patch], dtype=np.float64
            )
        elif np.ndim(binding_scale) == 0:
            scale_arr = np.full(n_v, float(binding_scale), dtype=np.float64)
        else:
            scale_arr = np.asarray(binding_scale, dtype=np.float64)
            if scale_arr.shape != (n_v,):
                raise ValueError(f"binding_scale must have shape ({n_v},), got {scale_arr.shape}")

        init_map: dict[str, np.ndarray] = {}
        raw_init = dict(initial_amounts_fmol or {})
        for sid in sp_list:
            val = raw_init.get(sid, 0.0)
            if np.ndim(val) == 0:
                init_map[sid] = np.full(n_v, float(val), dtype=np.float64)
            else:
                arr = np.asarray(val, dtype=np.float64)
                if arr.shape != (n_v,):
                    raise ValueError(
                        f"initial_amounts_fmol[{sid!r}] must have shape ({n_v},), got {arr.shape}"
                    )
                init_map[sid] = arr

        patches = [
            {
                "id": self.patch_ids[i],
                "area_um2": float(self.patch_areas_um2[i]),
                "bulk_node": bulk_per_patch[i],
                "initial_amounts_fmol": {sid: float(init_map[sid][i]) for sid in sp_list},
                "binding_scale": float(scale_arr[i]),
            }
            for i in range(n_v)
        ]
        edges = [
            {
                "id": self.edge_ids[e],
                "patch_a": self.patch_ids[int(self.edge_pairs[e, 0])],
                "patch_b": self.patch_ids[int(self.edge_pairs[e, 1])],
                "conductance": float(self.edge_conductances[e]),
            }
            for e in range(len(self.edge_ids))
        ]
        return patches, edges


def _smoothstep5(u: np.ndarray) -> np.ndarray:
    t = np.clip(u, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def triangulated_mesh_patch_graph(
    positions_um: np.ndarray,
    faces: np.ndarray,
    *,
    closed: bool = True,
    patch_prefix: str = "v",
    edge_prefix: str = "e",
) -> MeshPatchGraph:
    """Extract dual Meyer vertex areas and cotangent conductances from a 3-D triangulated mesh.

    Matches ``cells.laws.mechanics.membrane_surface.geometry`` (Meyer et al. 2003, C^2 quintic
    blending across cos(theta) in [0, 0.05]) in pure NumPy with zero JAX imports. Fails closed if:
    - any triangle is degenerate or repeats a vertex,
    - any directed half-edge is duplicated (duplicate face or inconsistently wound/flipped face),
    - any undirected edge is shared by more than 2 faces (non-manifold edge),
    - ``closed=True`` and any edge is not shared by exactly 2 faces (open boundary),
    - any vertex is unreferenced or has non-positive dual area,
    - ``closed=True`` and enclosed signed volume is non-positive, or
    - any edge has a non-Delaunay negative cotangent sum (below ``-COTANGENT_ROUNDING_TOL``).
    """
    pos = np.asarray(positions_um, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 3 or not np.all(np.isfinite(pos)):
        raise ValueError("positions_um must be a finite float64 array of shape [V, 3] with V >= 3")
    nv = int(pos.shape[0])

    tris_raw = np.asarray(faces)
    if not np.issubdtype(tris_raw.dtype, np.integer):
        raise ValueError(f"faces must have an integer dtype, got {tris_raw.dtype}")
    if tris_raw.ndim != 2 or tris_raw.shape[1] != 3 or tris_raw.shape[0] < 1:
        raise ValueError("faces must have shape [F, 3] with F >= 1")
    tris = tris_raw.astype(np.int64, copy=False)
    if np.any(tris < 0) or np.any(tris >= nv):
        raise ValueError("face vertex indices out of range")
    if np.any((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0])):
        raise ValueError("faces must not contain repeated vertices")

    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2

    l01_sq = np.sum(e01 * e01, axis=-1)
    l12_sq = np.sum(e12 * e12, axis=-1)
    l20_sq = np.sum(e20 * e20, axis=-1)

    cross_f = np.cross(e01, -e20)
    cross_sq = np.sum(cross_f * cross_f, axis=-1)
    if np.any(cross_sq <= 0.0) or not np.all(np.isfinite(cross_sq)):
        raise ValueError("mesh contains degenerate zero-area triangle(s)")
    two_area = np.sqrt(cross_sq)
    face_area = 0.5 * two_area

    d0 = np.sum(e01 * (-e20), axis=-1)
    d1 = np.sum(e12 * (-e01), axis=-1)
    d2 = np.sum(e20 * (-e12), axis=-1)

    c0 = d0 / two_area
    c1 = d1 / two_area
    c2 = d2 / two_area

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
    np.add.at(vertex_area, tris[:, 0], mix0)
    np.add.at(vertex_area, tris[:, 1], mix1)
    np.add.at(vertex_area, tris[:, 2], mix2)
    if np.any(~np.isfinite(vertex_area)) or np.any(vertex_area <= 0.0):
        raise ValueError("every mesh vertex must be referenced with strictly positive dual area")

    # Validate oriented manifold topology while assembling cotangent conductances.
    half_edges: set[tuple[int, int]] = set()
    edge_counts: dict[tuple[int, int], int] = {}
    edge_weights: dict[tuple[int, int], float] = {}
    i0 = tris[:, 0]
    i1 = tris[:, 1]
    i2 = tris[:, 2]
    for f_idx in range(tris.shape[0]):
        a, b, c = int(i0[f_idx]), int(i1[f_idx]), int(i2[f_idx])
        for u, v, cot_opp in (
            (a, b, float(c2[f_idx])),
            (b, c, float(c0[f_idx])),
            (c, a, float(c1[f_idx])),
        ):
            key = (u, v) if u < v else (v, u)
            cnt = edge_counts.get(key, 0) + 1
            if cnt > 2:
                raise ValueError(
                    f"non-manifold edge {key} shared by more than 2 faces (encountered in "
                    f"face {f_idx})"
                )
            if (u, v) in half_edges:
                raise ValueError(
                    f"duplicate or inconsistently oriented half-edge {(u, v)} in face {f_idx}; "
                    "mesh must be an oriented 2-manifold without duplicate or flipped faces"
                )
            half_edges.add((u, v))
            edge_counts[key] = cnt
            edge_weights[key] = edge_weights.get(key, 0.0) + 0.5 * cot_opp

    if closed:
        boundary_edges = [k for k, cnt in edge_counts.items() if cnt != 2]
        if boundary_edges:
            raise ValueError(
                f"closed surface has {len(boundary_edges)} boundary edge(s) not shared by "
                f"exactly 2 faces (first: {boundary_edges[0]})"
            )

    ordered_edges = sorted(edge_weights)
    pairs = np.asarray(ordered_edges, dtype=np.int64).reshape((-1, 2))
    conductances = np.empty(len(ordered_edges), dtype=np.float64)
    for idx, key in enumerate(ordered_edges):
        w = edge_weights[key]
        if not np.isfinite(w) or w < -COTANGENT_ROUNDING_TOL:
            raise ValueError(
                f"non-Delaunay negative cotangent conductance {w:.6g} on edge {key}; "
                "volume_surface_exchange@1 requires nonnegative edge conductances"
            )
        conductances[idx] = 0.0 if w < 0.0 else w

    total_area = float(np.sum(face_area))
    if closed:
        centroid = np.mean(pos, axis=0)
        q0 = p0 - centroid[None, :]
        q1 = p1 - centroid[None, :]
        q2 = p2 - centroid[None, :]
        vol_um3 = float(np.sum(np.sum(q0 * np.cross(q1, q2), axis=-1)) / 6.0)
        if not np.isfinite(vol_um3) or vol_um3 <= 0.0:
            raise ValueError(
                f"closed surface enclosed volume must be positive, got {vol_um3:.6g} um^3 "
                "(check outward face orientation)"
            )
        vol_pL: float | None = vol_um3 * 1e-3
    else:
        vol_um3 = None
        vol_pL = None

    patch_ids = tuple(f"{patch_prefix}{i}" for i in range(nv))
    edge_ids = tuple(f"{edge_prefix}{i}" for i in range(len(ordered_edges)))
    return MeshPatchGraph(
        patch_ids=patch_ids,
        patch_areas_um2=vertex_area,
        edge_ids=edge_ids,
        edge_pairs=pairs,
        edge_conductances=conductances,
        total_area_um2=total_area,
        enclosed_volume_um3=vol_um3,
        enclosed_volume_pL=vol_pL,
    )


def _surface_topology_arrays(faces: np.ndarray, nv: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate integer triangle indices [F, 3] and pack into face_offsets & face_vertices."""
    faces_raw = np.asarray(faces)
    if not np.issubdtype(faces_raw.dtype, np.integer):
        raise rec.RecordingRefused(f"faces must have an integer dtype, got {faces_raw.dtype}")
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or faces_raw.shape[0] < 1:
        raise rec.RecordingRefused("faces must have shape [F, 3] with F >= 1")
    if np.any(faces_raw < 0) or np.any(faces_raw >= nv):
        raise rec.RecordingRefused("face vertex indices out of range")
    tris = np.asarray(faces_raw, dtype=np.uint32)
    n_faces = int(tris.shape[0])
    face_offsets = np.arange(0, 3 * n_faces + 1, 3, dtype=np.uint32)
    face_vertices = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint32)
    return face_offsets, face_vertices, n_faces


def export_volume_surface_replay(
    directory: str | Path,
    *,
    times: np.ndarray,
    positions_um: np.ndarray,
    faces: np.ndarray,
    surface_densities_fmol_per_um2: Mapping[str, np.ndarray],
    surface_amounts_fmol: Mapping[str, np.ndarray] | None = None,
    patch_areas_um2: np.ndarray | None = None,
    binding_fluxes_fmol_per_um2_s: Mapping[str, np.ndarray] | None = None,
    entity_quantities: Mapping[str, Mapping[str, Any]] = (),
    experiment_id: str = "fr69-volume-surface-replay",
    title: str = "Conservative volume-surface exchange trajectory",
    question: str = (
        "How do neutral solutes exchange conservatively between finite bulk volumes and a "
        "connected 3-D membrane surface?"
    ),
    summary: str = (
        "Volume-surface binding/unbinding and lateral diffusion trajectory exported to "
        "Spatial Replay v2 (@3) via surface_quantity@1."
    ),
    status: str = (
        "Development trajectory from cells.model.resolved_pump_composite@1 with "
        "cells.operator.volume_surface_exchange@1."
    ),
    run_id: str = "volume-surface-0",
    case_id: str = "default",
    run_label: str = "Volume-surface exchange mesh",
    entity_id: str = "cell_surface",
    created_utc: str = "2026-12-18T00:00:00Z",
    licence: str = "MIT",
    visibility: str = "private",
    provenance: dict | None = None,
    source: dict | None = None,
    evidence: dict | None = None,
) -> dict:
    """Write a checked Spatial Replay v2 (@3) package for FR-69 surface density/amount fields.

    Encodes a static 2-D ``[V, 3]`` surface mesh once in the surface domain's static epoch arrays
    (no duplicate moving vertex frames across ``T`` timestamps), or a moving ``[T, V, 3]`` surface
    track when 3-D vertex positions are provided, alongside per-vertex ``surface_quantity@1``
    tracks and scalar bulk/conserved ``entity_quantity@1`` tracks with authentic FR-69 provenance.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size < 1 or not np.all(np.isfinite(t)):
        raise rec.RecordingRefused("times must be a nonempty 1-D finite float64 array")
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        raise rec.RecordingRefused("times must be strictly increasing")

    pos = np.asarray(positions_um, dtype=np.float64)
    if pos.ndim == 2 and pos.shape[1] == 3:
        moving = False
        nv = int(pos.shape[0])
    elif pos.ndim == 3 and pos.shape[0] == t.size and pos.shape[2] == 3:
        moving = True
        nv = int(pos.shape[1])
    else:
        raise rec.RecordingRefused(
            f"positions_um must have shape [V, 3] or [{t.size}, V, 3], got {pos.shape}"
        )
    if nv < 3 or not np.all(np.isfinite(pos)):
        raise rec.RecordingRefused("positions_um must be finite with at least 3 vertices")

    if not surface_densities_fmol_per_um2:
        raise rec.RecordingRefused("surface_densities_fmol_per_um2 must name at least one species")

    face_offsets, face_vertices, nf = _surface_topology_arrays(faces, nv)

    vertex_quantities: dict[str, dict[str, Any]] = {}
    for sid, arr in surface_densities_fmol_per_um2.items():
        vals = np.asarray(arr, dtype=np.float64)
        if vals.shape != (t.size, nv) or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"surface density for {sid!r} must be finite with shape ({t.size}, {nv})"
            )
        vertex_quantities[f"surface_density_{sid}"] = {
            "values": vals,
            "meaning": f"Areal surface density sigma of {sid} on each membrane patch",
            "unit": "fmol/um2",
            "role": "state",
            "label": f"{sid} surface density",
        }

    for sid, arr in (surface_amounts_fmol or {}).items():
        vals = np.asarray(arr, dtype=np.float64)
        if vals.shape != (t.size, nv) or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"surface amount for {sid!r} must be finite with shape ({t.size}, {nv})"
            )
        vertex_quantities[f"surface_amount_{sid}"] = {
            "values": vals,
            "meaning": f"Areal surface inventory n_surf of {sid} on each membrane patch",
            "unit": "fmol",
            "role": "state",
            "label": f"{sid} surface amount",
        }

    if patch_areas_um2 is not None:
        areas = np.asarray(patch_areas_um2, dtype=np.float64)
        if areas.ndim == 1 and areas.shape == (nv,):
            areas_tv = np.broadcast_to(areas[None, :], (t.size, nv)).copy()
        elif areas.shape == (t.size, nv):
            areas_tv = areas
        else:
            raise rec.RecordingRefused(
                f"patch_areas_um2 must have shape ({nv},) or ({t.size}, {nv}), got {areas.shape}"
            )
        if not np.all(np.isfinite(areas_tv)) or np.any(areas_tv <= 0.0):
            raise rec.RecordingRefused("patch_areas_um2 must be finite and strictly positive")
        vertex_quantities["patch_area"] = {
            "values": areas_tv,
            "meaning": "Physical dual patch surface area A_p",
            "unit": "um2",
            "role": "diagnostic",
            "label": "Patch area",
        }

    for sid, arr in (binding_fluxes_fmol_per_um2_s or {}).items():
        vals = np.asarray(arr, dtype=np.float64)
        if vals.shape != (t.size, nv) or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"binding flux for {sid!r} must be finite with shape ({t.size}, {nv})"
            )
        vertex_quantities[f"binding_flux_{sid}"] = {
            "values": vals,
            "meaning": f"Bulk-to-surface binding flux J of {sid} on each membrane patch",
            "unit": "fmol/(um2*s)",
            "role": "rate",
            "label": f"{sid} binding flux",
        }

    domain_id = f"{entity_id}-surface"
    epoch_id = "e0"
    start_s = float(t[0])
    end_s = float(t[-1]) if t.size > 1 else float(t[0])
    max_gap = float(np.max(np.diff(t))) if t.size > 1 else 1.0
    origin = {
        "kind": "simulated",
        "says": f"Computed by {MODEL_ID} with {OPERATOR_ID}.",
    }

    epoch_meta = {
        "epoch_id": epoch_id,
        "start_s": start_s,
        "end_s": None,
        "vertex_count": nv,
        "face_count": nf,
    }
    static_arrays: dict[str, np.ndarray] = {
        "face_offsets": face_offsets,
        "face_vertices": face_vertices,
    }
    if not moving:
        static_arrays["vertices"] = np.ascontiguousarray(pos, dtype=np.float64)

    domain = rec.Domain(
        {
            "domain_id": domain_id,
            "kind": "surface",
            "entity_id": entity_id,
            "frame_id": "world",
            "epochs": [epoch_meta],
        },
        {epoch_id: static_arrays},
    )

    tracks: list[rec.Track] = []
    if moving:
        tracks.append(
            rec.Track(
                {
                    "track_id": f"{entity_id}-mesh",
                    "kind": "surface",
                    "entity_ids": [entity_id],
                    "domain_id": domain_id,
                    "stream_id": "samples",
                    "origin": origin,
                },
                {"vertices": {epoch_id: np.ascontiguousarray(pos, dtype=np.float64)}},
                {
                    "vertices": "linear" if t.size > 1 else "hold",
                    **(
                        {
                            "max_gap_s": max_gap,
                            "basis": "Accepted trajectory samples of surface vertex positions.",
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot surface vertex positions."}
                    ),
                },
                "same",
            )
        )

    for track_id, spec in vertex_quantities.items():
        vals = np.asarray(spec["values"], dtype=np.float64)
        fields = {
            "track_id": str(track_id),
            "kind": "quantity",
            "entity_ids": [entity_id],
            "domain_id": domain_id,
            "association": "vertex",
            "stream_id": "samples",
            "quantity": {
                "meaning": str(spec["meaning"]),
                "unit": str(spec.get("unit", "1")),
                "role": str(spec.get("role", "diagnostic")),
            },
            "origin": dict(spec.get("origin", origin)),
        }
        if "label" in spec:
            fields["label"] = str(spec["label"])
        tracks.append(
            rec.Track(
                fields,
                {"value": {epoch_id: np.ascontiguousarray(vals, dtype=np.float64)}},
                {
                    "value": "linear" if t.size > 1 else "hold",
                    **(
                        {
                            "max_gap_s": max_gap,
                            "basis": (
                                "Per-patch volume-surface readout at accepted trajectory rows."
                            ),
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot surface patch readout."}
                    ),
                },
                "same",
            )
        )

    for track_id, spec in (dict(entity_quantities) if entity_quantities else {}).items():
        vals = np.asarray(spec["values"], dtype=np.float64)
        if vals.ndim == 1:
            vals = vals[:, None]
        if vals.shape != (t.size, 1) or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"entity quantity {track_id!r} must be finite with shape ({t.size}, 1)"
            )
        fields = {
            "track_id": str(track_id),
            "kind": "quantity",
            "entity_ids": [entity_id],
            "stream_id": "samples",
            "quantity": {
                "meaning": str(spec["meaning"]),
                "unit": str(spec.get("unit", "1")),
                "role": str(spec.get("role", "diagnostic")),
            },
            "origin": dict(spec.get("origin", origin)),
        }
        if "label" in spec:
            fields["label"] = str(spec["label"])
        tracks.append(
            rec.Track(
                fields,
                {"value": np.ascontiguousarray(vals, dtype=np.float64)},
                {
                    "value": "linear" if t.size > 1 else "hold",
                    **(
                        {
                            "max_gap_s": max_gap,
                            "basis": "Conserved bulk/surface readout at accepted trajectory rows.",
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot scalar readout."}
                    ),
                },
                "same",
            )
        )

    view = {
        "time": {
            "origin": "First recorded volume-surface sample",
            "start_s": start_s,
            "end_s": end_s,
        },
        "completion": {
            "status": "complete",
            "valid_intervals": [{"start_s": start_s, "end_s": end_s}],
        },
        "coordinates": {
            "handedness": "right",
            "length_unit": "um",
            "quaternion_order": "xyzw",
        },
        "frames": [],
        "entities": [
            {
                "id": entity_id,
                "label": run_label,
                "type": "membrane.volume_surface_exchange",
                "instance_kind": "individual",
                "lifetime": {"birth_s": None, "death_s": None},
            }
        ],
        "relationships": [],
        "representations": [
            {
                "representation_id": f"{entity_id}-surface-view",
                "entity_id": entity_id,
                "frame_id": "world",
                "kind": "surface",
                "domain_id": domain_id,
                "origin": origin,
            }
        ],
        "unavailable": [],
        "detail": {
            "physical_approximation": [
                {
                    "id": "fr69-volume-surface-exchange-v1",
                    "applies_to": "run",
                    "says": (
                        "Conservative neutral-solute binding/unbinding between finite bulk "
                        "compartments and a fixed connected membrane surface with symmetric "
                        "area-weighted/cotangent lateral diffusion (SSPRK(3,3) Strang split, "
                        "Henry-surface thermodynamics)."
                    ),
                }
            ],
            "recording_reduction": [],
            "rendering_representation": [],
        },
    }
    stream = rec.Stream("samples", "Accepted volume-surface trajectory samples", t)
    run_obj = rec.Run(
        run_id=run_id,
        case_id=case_id,
        label=run_label,
        view=view,
        streams=(stream,),
        tracks=tuple(tracks),
        events=(),
        evidence=dict(
            evidence or {"model_id": MODEL_ID, "operator_id": OPERATOR_ID, "exporter": RECORDER}
        ),
        parameters={},
        domains=(domain,),
    )

    exp_doc = {
        "id": experiment_id,
        "title": title,
        "question": question,
        "description": summary,
        "status": status,
        "judgement": {"judged": False},
    }
    subjects = [{"id": entity_id, "label": run_label}]
    prov = dict(
        provenance
        or {
            "made_by": "cells.records.volume_surface_replay",
            "model_id": MODEL_ID,
            "operator_id": OPERATOR_ID,
            "schema_version": C.SCHEMA_VERSION,
        }
    )
    src = source or rec.producer_source(
        "cells.records.volume_surface_replay",
        "fr69",
        clean=True,
        says=f"Pure-host Spatial Replay v2 exporter for {MODEL_ID} with {OPERATOR_ID}.",
    )
    report = rec.write(
        directory,
        experiment=exp_doc,
        subjects=subjects,
        runs=(run_obj,),
        provenance=prov,
        created_utc=created_utc,
        licence=licence,
        visibility=visibility,
        source=src,
    )
    checked = V.check(Path(directory))
    if checked["problems"]:
        raise rec.PackageInvalid(checked["problems"])
    return report
