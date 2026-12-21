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

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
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


def _numeric_patch_array(val: Any, n_v: int, label: str) -> np.ndarray:
    """Validate a scalar or length-``n_v`` numeric patch parameter, rejecting booleans."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric, not bool")
    arr = np.asarray(val)
    if arr.dtype == np.bool_ or (
        arr.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in arr.flat)
    ):
        raise ValueError(f"{label} must be numeric, not bool")
    if arr.ndim == 0:
        return np.full(n_v, float(arr.item()), dtype=np.float64)
    arr_f = arr.astype(np.float64, copy=False)
    if arr_f.shape != (n_v,):
        raise ValueError(f"{label} must have shape ({n_v},), got {arr_f.shape}")
    return arr_f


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
        if len(set(sp_list)) != len(sp_list):
            raise ValueError(f"species_ids must not contain duplicate species: {sp_list!r}")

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
        else:
            scale_arr = _numeric_patch_array(binding_scale, n_v, "binding_scale")

        if initial_amounts_fmol is None:
            raw_init: dict[str, Any] = {}
        elif not isinstance(initial_amounts_fmol, Mapping):
            raise ValueError("initial_amounts_fmol must be a mapping keyed by declared species IDs")
        else:
            raw_init = dict(initial_amounts_fmol)
            unknown_species = sorted(set(raw_init) - set(sp_list), key=str)
            if unknown_species:
                raise ValueError(
                    f"initial_amounts_fmol contains unknown species key(s) {unknown_species!r}; "
                    f"declared species_ids are {sp_list!r}"
                )

        init_map: dict[str, np.ndarray] = {}
        for sid in sp_list:
            val = raw_init.get(sid, 0.0)
            init_map[sid] = _numeric_patch_array(val, n_v, f"initial_amounts_fmol[{sid!r}]")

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
    - any vertex is a non-manifold pinched vertex whose incident faces do not form a single cycle
      (interior vertex, >= 3 faces) or single open fan (boundary vertex when ``closed=False``),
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
    umbrella_next: list[dict[int, int]] = [{} for _ in range(nv)]
    face_count_at = np.zeros(nv, dtype=np.int64)
    i0 = tris[:, 0]
    i1 = tris[:, 1]
    i2 = tris[:, 2]
    for f_idx in range(tris.shape[0]):
        a, b, c = int(i0[f_idx]), int(i1[f_idx]), int(i2[f_idx])
        for u, v, w_vert, cot_opp in (
            (a, b, c, float(c2[f_idx])),
            (b, c, a, float(c0[f_idx])),
            (c, a, b, float(c1[f_idx])),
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
            umbrella_next[u][v] = w_vert
            face_count_at[u] += 1
            edge_counts[key] = cnt
            edge_weights[key] = edge_weights.get(key, 0.0) + 0.5 * cot_opp

    if closed:
        boundary_edges = [k for k, cnt in edge_counts.items() if cnt != 2]
        if boundary_edges:
            raise ValueError(
                f"closed surface has {len(boundary_edges)} boundary edge(s) not shared by "
                f"exactly 2 faces (first: {boundary_edges[0]})"
            )

    # Single-cycle / single-chain vertex-umbrella manifold check (O(F)): refuses non-manifold
    # pinched vertices whose incident faces split into multiple disconnected fans or cycles.
    for v_idx in range(nv):
        links = umbrella_next[v_idx]
        expected = int(face_count_at[v_idx])
        targets = set(links.values())
        starts = [u for u in links if u not in targets]
        if len(starts) == 0:
            start = next(iter(links))
            cur: int | None = start
            visited_faces = 0
            while visited_faces < expected:
                cur = links.get(cur) if cur is not None else None
                if cur is None:
                    break
                visited_faces += 1
                if cur == start:
                    break
            if cur != start or visited_faces != expected or expected < 3:
                raise ValueError(
                    f"vertex {v_idx} is a non-manifold pinched vertex "
                    f"(umbrella cycle visits {visited_faces} of {expected} incident faces)"
                )
        elif len(starts) == 1:
            cur = starts[0]
            visited_faces = 0
            while cur in links and visited_faces < expected:
                cur = links[cur]
                visited_faces += 1
            if cur in links or visited_faces != expected:
                raise ValueError(
                    f"vertex {v_idx} is a non-manifold pinched vertex "
                    f"(umbrella fan visits {visited_faces} of {expected} incident faces)"
                )
        else:
            raise ValueError(
                f"vertex {v_idx} is a non-manifold pinched vertex "
                f"(incident faces split into {len(starts)} boundary fans)"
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


_CATEGORY_KEY_RE = re.compile(C.CATEGORY_PATTERN)
_CATEGORICAL_DTYPES = (np.dtype("uint8"), np.dtype("int32"), np.dtype("uint32"))


def _normalize_categories(raw_categories: Any, track_id: str) -> tuple[dict[str, str], set[int]]:
    """Validate and canonicalize a categorical quantity's ``categories`` map."""
    if not isinstance(raw_categories, Mapping) or not raw_categories:
        raise rec.RecordingRefused(
            f"categorical quantity {track_id!r} must declare a non-empty 'categories' mapping"
        )
    out: dict[str, str] = {}
    codes: set[int] = set()
    for raw_key, raw_label in raw_categories.items():
        if isinstance(raw_key, (bool, np.bool_)):
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} category key must be a nonnegative integer, "
                f"got bool {raw_key!r}"
            )
        if isinstance(raw_key, (int, np.integer)):
            code = int(raw_key)
            if code < 0 or code > C.MEMBER_NUMBER_LIMIT:
                raise rec.RecordingRefused(
                    f"categorical quantity {track_id!r} category key {code!r} out of uint32 range"
                )
            key_str = str(code)
        elif isinstance(raw_key, str) and _CATEGORY_KEY_RE.fullmatch(raw_key):
            if len(raw_key) > 10 or (code := int(raw_key)) > C.MEMBER_NUMBER_LIMIT:
                raise rec.RecordingRefused(
                    f"categorical quantity {track_id!r} category key out of uint32 range"
                )
            key_str = raw_key
        else:
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} category key {raw_key!r} must be a canonical "
                "nonnegative integer string or int"
            )
        if key_str in out:
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} declares duplicate category key {key_str!r}"
            )
        if not C.words(raw_label):
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} category {key_str!r} label must be non-empty"
            )
        out[key_str] = str(raw_label)
        codes.add(code)
    return out, codes


def _prepare_quantity_spec(
    track_id: str,
    spec: Mapping[str, Any],
    *,
    n_times: int,
    width: int,
    allow_1d_squeeze: bool,
    max_gap: float,
    default_basis: str,
    single_basis: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Validate values, quantity metadata, and interpolation for a numeric or categorical track."""
    if not isinstance(spec, Mapping) or "values" not in spec or "meaning" not in spec:
        raise rec.RecordingRefused(
            f"quantity {track_id!r} must be a mapping with 'values' and 'meaning'"
        )
    if "role" in spec and spec["role"] is not None:
        role = str(spec["role"])
    elif spec.get("categories") is not None:
        role = "categorical"
    else:
        role = "diagnostic"
    if role not in C.QUANTITY_ROLES:
        raise rec.RecordingRefused(
            f"quantity {track_id!r} has unknown role {role!r}; expected one of {C.QUANTITY_ROLES}"
        )
    meaning = str(spec["meaning"])
    unit = str(spec.get("unit", "1"))
    raw = np.asarray(spec["values"])
    if allow_1d_squeeze and raw.ndim == 1:
        raw = raw[:, None]
    expected_shape = (n_times, width)
    if raw.shape != expected_shape:
        raise rec.RecordingRefused(
            f"quantity {track_id!r} must have shape {expected_shape}, got {raw.shape}"
        )

    quantity_meta: dict[str, Any] = {"meaning": meaning, "unit": unit, "role": role}
    if role == "categorical":
        categories_map, valid_codes = _normalize_categories(spec.get("categories"), track_id)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} values must have an integer dtype, "
                f"got {raw.dtype}"
            )
        if raw.dtype in _CATEGORICAL_DTYPES:
            vals = np.ascontiguousarray(raw)
        else:
            min_v = int(np.min(raw))
            max_v = int(np.max(raw))
            if min_v < 0 or max_v > C.MEMBER_NUMBER_LIMIT:
                raise rec.RecordingRefused(
                    f"categorical quantity {track_id!r} values [{min_v}, {max_v}] outside "
                    "contract integer range [0, 2^32 - 1]"
                )
            target_dtype = np.int32 if max_v <= (1 << 31) - 1 else np.uint32
            vals = np.ascontiguousarray(raw, dtype=target_dtype)
        present_codes = {int(v) for v in np.unique(vals)}
        unknown_codes = sorted(present_codes - valid_codes)
        if unknown_codes:
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} contains undeclared category value(s) "
                f"{unknown_codes}; declared categories are {sorted(valid_codes)}"
            )
        quantity_meta["categories"] = categories_map
        policy = str(spec.get("interpolation", "hold"))
        if policy not in ("hold", "sample_only"):
            raise rec.RecordingRefused(
                f"categorical quantity {track_id!r} interpolation must be 'hold' or "
                f"'sample_only', got {policy!r}"
            )
        interp: dict[str, Any] = {
            "value": policy,
            "basis": str(
                spec.get(
                    "basis",
                    "Discrete categorical state held piecewise constant between accepted samples.",
                )
            ),
        }
        return vals, quantity_meta, interp

    if "categories" in spec and spec["categories"] is not None:
        raise rec.RecordingRefused(
            f"non-categorical quantity {track_id!r} (role={role!r}) cannot declare 'categories'"
        )
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
    ):
        raise rec.RecordingRefused(
            f"numeric quantity {track_id!r} values must be real numbers, got dtype {raw.dtype}"
        )
    target_dtype = np.float32 if raw.dtype == np.float32 else np.float64
    vals = np.ascontiguousarray(raw, dtype=target_dtype)
    if not np.all(np.isfinite(vals)):
        raise rec.RecordingRefused(
            f"quantity {track_id!r} must be finite with shape {expected_shape}"
        )
    default_policy = "linear" if n_times > 1 else "hold"
    policy = str(spec.get("interpolation", default_policy))
    if policy not in ("linear", "hold", "sample_only"):
        raise rec.RecordingRefused(
            f"quantity {track_id!r} interpolation must be 'linear', 'hold', or 'sample_only', "
            f"got {policy!r}"
        )
    if policy == "linear" and n_times > 1:
        interp = {
            "value": "linear",
            "max_gap_s": max_gap,
            "basis": str(spec.get("basis", default_basis)),
        }
    else:
        interp = {
            "value": "hold" if (policy == "linear" and n_times <= 1) else policy,
            "basis": str(spec.get("basis", single_basis)),
        }
    return vals, quantity_meta, interp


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
    vertex_quantities: Mapping[str, Mapping[str, Any]] = (),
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
    created_utc: str | None = None,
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

    vertex_quantities_map: dict[str, dict[str, Any]] = {}
    for sid, arr in surface_densities_fmol_per_um2.items():
        vals = np.asarray(arr, dtype=np.float64)
        if vals.shape != (t.size, nv) or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"surface density for {sid!r} must be finite with shape ({t.size}, {nv})"
            )
        vertex_quantities_map[f"surface_density_{sid}"] = {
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
        vertex_quantities_map[f"surface_amount_{sid}"] = {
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
        vertex_quantities_map["patch_area"] = {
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
        vertex_quantities_map[f"binding_flux_{sid}"] = {
            "values": vals,
            "meaning": f"Bulk-to-surface binding flux J of {sid} on each membrane patch",
            "unit": "fmol/(um2*s)",
            "role": "rate",
            "label": f"{sid} binding flux",
        }

    if vertex_quantities and not isinstance(vertex_quantities, Mapping):
        raise rec.RecordingRefused("vertex_quantities must be a mapping")
    for track_id, spec in (dict(vertex_quantities) if vertex_quantities else {}).items():
        tid = str(track_id)
        if tid in vertex_quantities_map:
            raise rec.RecordingRefused(
                f"custom vertex quantity {tid!r} collides with built-in FR-69 surface track"
            )
        if not isinstance(spec, Mapping):
            raise rec.RecordingRefused(
                f"quantity {tid!r} must be a mapping with 'values' and 'meaning'"
            )
        vertex_quantities_map[tid] = dict(spec)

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

    for track_id, spec in vertex_quantities_map.items():
        vals, quantity_meta, interp = _prepare_quantity_spec(
            str(track_id),
            spec,
            n_times=t.size,
            width=nv,
            allow_1d_squeeze=False,
            max_gap=max_gap,
            default_basis="Per-patch volume-surface readout at accepted trajectory rows.",
            single_basis="Single-snapshot surface patch readout.",
        )
        fields = {
            "track_id": str(track_id),
            "kind": "quantity",
            "entity_ids": [entity_id],
            "domain_id": domain_id,
            "association": "vertex",
            "stream_id": "samples",
            "quantity": quantity_meta,
            "origin": dict(spec.get("origin", origin)),
        }
        if "label" in spec:
            fields["label"] = str(spec["label"])
        tracks.append(rec.Track(fields, {"value": {epoch_id: vals}}, interp, "same"))

    if entity_quantities and not isinstance(entity_quantities, Mapping):
        raise rec.RecordingRefused("entity_quantities must be a mapping")
    for track_id, spec in (dict(entity_quantities) if entity_quantities else {}).items():
        vals, quantity_meta, interp = _prepare_quantity_spec(
            str(track_id),
            spec,
            n_times=t.size,
            width=1,
            allow_1d_squeeze=True,
            max_gap=max_gap,
            default_basis="Conserved bulk/surface readout at accepted trajectory rows.",
            single_basis="Single-snapshot scalar readout.",
        )
        fields = {
            "track_id": str(track_id),
            "kind": "quantity",
            "entity_ids": [entity_id],
            "stream_id": "samples",
            "quantity": quantity_meta,
            "origin": dict(spec.get("origin", origin)),
        }
        if "label" in spec:
            fields["label"] = str(spec["label"])
        tracks.append(rec.Track(fields, {"value": vals}, interp, "same"))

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
    created_stamp = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if created_utc is None
        else created_utc
    )
    src = rec.engine_source() if source is None else source
    report = rec.write(
        directory,
        experiment=exp_doc,
        subjects=subjects,
        runs=(run_obj,),
        provenance=prov,
        created_utc=created_stamp,
        licence=licence,
        visibility=visibility,
        source=src,
    )
    checked = V.check(Path(directory))
    if checked["problems"]:
        raise rec.PackageInvalid(checked["problems"])
    return report
