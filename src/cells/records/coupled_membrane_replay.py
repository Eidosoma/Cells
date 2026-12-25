"""Pure-host, zero-JAX Spatial Replay v2 (@3 / 3.0.0) exporter for M2 coupled membrane transport.

Exports ``cells.model.coupled_membrane_transport@1`` moving or static 3-D membrane trajectories
with coupled bulk/surface species densities, areas, curvatures, pressures, dissipation, and free
energy ledgers into checked ``cells.experiment_package@3`` packages using existing
``sheet_geometry@1``, ``surface_quantity@1``, and ``entity_quantity@1`` capabilities with zero
contract changes.

Hard isolation invariants (D148 zero-diff):
- Pure host: imports ONLY Python stdlib, ``numpy``, and
  ``cells.records.spatial_replay{,_contract,_validate}``. Zero direct or transitive JAX imports,
  and zero imports from ``cells.laws``, ``cells.models``, ``cells.operators``, ``cells.execution``,
  or ``cells.definitions``.
- Native physical units (``um``, ``s``, ``fmol``, ``pJ``), authentic
  ``spatial_replay.engine_source()`` provenance with live checkout Git revision/clean status, real
  UTC creation timestamps, periodic seam unwrapping, and integer categorical track support
  (``uint8``/``int32``/``uint32``).
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V

__all__ = ["MODEL_ID", "RECORDER", "export_coupled_membrane_replay"]

RECORDER = {"module": "cells.records.coupled_membrane_replay", "version": "0.1.0"}
MODEL_ID = "cells.model.coupled_membrane_transport@1"

_CATEGORY_KEY_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_CATEGORICAL_DTYPES = ("uint8", "int32", "uint32")
_CATEGORICAL_POLICIES = ("hold", "sample_only")
_NUMERIC_POLICIES = ("linear", "hold", "sample_only")


def _checkout_git_identity() -> tuple[str | None, bool | None]:
    """Read live checkout Git commit SHA and clean/dirty status without exposing host paths."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        rev_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if rev_proc.returncode != 0:
            return None, None
        revision = rev_proc.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            return None, None
        status_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status_proc.returncode != 0:
            return revision, None
        return revision, status_proc.stdout.strip() == ""
    except (OSError, subprocess.SubprocessError):
        return None, None


def _surface_topology_arrays(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tris = np.asarray(faces, dtype=np.uint32)
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise rec.RecordingRefused("faces must have shape [F, 3] with F >= 1")
    n_faces = tris.shape[0]
    face_offsets = np.arange(0, 3 * n_faces + 1, 3, dtype=np.uint32)
    face_vertices = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint32)
    return face_offsets, face_vertices


def _unwrap_periodic_seam(
    pos_arr: np.ndarray,
    faces_int: np.ndarray,
    periods: tuple[float, float],
    face_image: np.ndarray,
    *,
    moving: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    per = np.asarray(periods, dtype=np.float64)
    if per.shape != (2,) or not np.all(np.isfinite(per)) or per[0] <= 0.0 or per[1] <= 0.0:
        raise rec.RecordingRefused("periods must be a pair of finite positive numbers (Lx, Ly)")
    imgs_raw = np.asarray(face_image)
    if imgs_raw.shape != (faces_int.shape[0], 3, 2) or not np.all(np.isfinite(imgs_raw)):
        raise rec.RecordingRefused(
            f"face_image must be finite with shape ({faces_int.shape[0]}, 3, 2)"
        )
    if not np.all(imgs_raw == np.rint(imgs_raw)):
        raise rec.RecordingRefused("face_image entries must be integer periodic shifts")
    imgs = np.rint(imgs_raw).astype(np.int64)
    if not np.any(imgs != 0):
        return pos_arr, faces_int, None

    used_pairs: set[tuple[int, int, int]] = set()
    for f_idx in range(faces_int.shape[0]):
        for k in range(3):
            used_pairs.add(
                (int(faces_int[f_idx, k]), int(imgs[f_idx, k, 0]), int(imgs[f_idx, k, 1]))
            )
    ordered_pairs = sorted(used_pairs, key=lambda item: (item[1] != 0 or item[2] != 0, *item))
    pair_to_slot = {pair: idx for idx, pair in enumerate(ordered_pairs)}
    src_list = [pair[0] for pair in ordered_pairs]
    shift_list = [(pair[1], pair[2]) for pair in ordered_pairs]

    faces_out = np.empty_like(faces_int, dtype=np.int64)
    for f_idx in range(faces_int.shape[0]):
        for k in range(3):
            key = (int(faces_int[f_idx, k]), int(imgs[f_idx, k, 0]), int(imgs[f_idx, k, 1]))
            faces_out[f_idx, k] = pair_to_slot[key]

    src_idx = np.asarray(src_list, dtype=np.int64)
    shifts_xy = np.asarray(shift_list, dtype=np.float64)
    shifts_3d = np.zeros((src_idx.size, 3), dtype=np.float64)
    shifts_3d[:, 0] = shifts_xy[:, 0] * per[0]
    shifts_3d[:, 1] = shifts_xy[:, 1] * per[1]
    if moving:
        pos_out = pos_arr[:, src_idx, :] + shifts_3d[None, :, :]
    else:
        pos_out = pos_arr[src_idx, :] + shifts_3d
    return pos_out, faces_out, src_idx


def _normalize_categories(raw: Any, track_id: str) -> dict[str, str]:
    if raw is None:
        raise rec.RecordingRefused(
            f"categorical track {track_id!r} requires a non-empty 'categories' mapping or sequence"
        )
    out: dict[str, str] = {}
    if isinstance(raw, Mapping):
        if not raw:
            raise rec.RecordingRefused(f"categorical track {track_id!r} categories cannot be empty")
        for key, label in raw.items():
            if isinstance(key, (bool, np.bool_)):
                raise rec.RecordingRefused(
                    f"categorical track {track_id!r} category key cannot be bool ({key!r})"
                )
            if isinstance(key, (int, np.integer)):
                ival = int(key)
                if ival < 0 or ival > np.iinfo(np.uint32).max:
                    raise rec.RecordingRefused(
                        f"categorical track {track_id!r} category key {ival} out of uint32 range"
                    )
                kstr = str(ival)
            elif isinstance(key, str) and _CATEGORY_KEY_RE.fullmatch(key):
                ival = int(key)
                if ival > np.iinfo(np.uint32).max:
                    raise rec.RecordingRefused(
                        f"categorical track {track_id!r} category key {key!r} out of uint32 range"
                    )
                kstr = key
            else:
                raise rec.RecordingRefused(
                    f"categorical track {track_id!r} category key {key!r} must be a non-negative "
                    "integer or canonical decimal string"
                )
            if kstr in out:
                raise rec.RecordingRefused(
                    f"categorical track {track_id!r} has duplicate category key {kstr!r}"
                )
            if not isinstance(label, str) or not label.strip():
                raise rec.RecordingRefused(
                    f"categorical track {track_id!r} label for category {kstr!r} must be non-empty"
                )
            out[kstr] = label
        return out
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if len(raw) == 0:
            raise rec.RecordingRefused(f"categorical track {track_id!r} categories cannot be empty")
        for idx, label in enumerate(raw):
            if not isinstance(label, str) or not label.strip():
                raise rec.RecordingRefused(
                    f"categorical track {track_id!r} label at index {idx} must be non-empty"
                )
            out[str(idx)] = label
        return out
    raise rec.RecordingRefused(
        f"categorical track {track_id!r} categories must be a mapping or sequence of strings"
    )


def _prepare_categorical_array(
    raw_values: Any,
    *,
    track_id: str,
    categories: Mapping[str, str],
    requested_dtype: str | None = None,
) -> np.ndarray:
    raw = np.asarray(raw_values)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise rec.RecordingRefused(
            f"categorical track {track_id!r} requires an integer array (got dtype {raw.dtype})"
        )
    if raw.size == 0:
        raise rec.RecordingRefused(f"categorical track {track_id!r} values cannot be empty")
    min_val = int(np.min(raw))
    max_val = int(np.max(raw))
    if min_val < 0:
        raise rec.RecordingRefused(
            f"categorical track {track_id!r} contains negative code {min_val}; "
            "Spatial Replay v2 category keys must be non-negative integers"
        )
    known_codes = {int(k) for k in categories}
    present = {int(v) for v in np.unique(raw)}
    stray = sorted(present - known_codes)
    if stray:
        raise rec.RecordingRefused(
            f"categorical track {track_id!r} stores code(s) {stray} not named in categories "
            f"({sorted(known_codes)})"
        )
    if requested_dtype is not None:
        if requested_dtype not in _CATEGORICAL_DTYPES:
            raise rec.RecordingRefused(
                f"categorical track {track_id!r} dtype {requested_dtype!r} must be one of "
                f"{_CATEGORICAL_DTYPES}"
            )
        target_dtype = np.dtype(requested_dtype)
        info = np.iinfo(target_dtype)
        if min_val < info.min or max_val > info.max:
            raise rec.RecordingRefused(
                f"categorical track {track_id!r} values [{min_val}, {max_val}] do not fit in "
                f"{requested_dtype}"
            )
        return np.ascontiguousarray(raw.astype(target_dtype, copy=False))
    if raw.dtype.name in _CATEGORICAL_DTYPES:
        return np.ascontiguousarray(raw)
    if max_val <= np.iinfo(np.int32).max:
        return np.ascontiguousarray(raw.astype(np.int32))
    if max_val <= np.iinfo(np.uint32).max:
        return np.ascontiguousarray(raw.astype(np.uint32))
    raise rec.RecordingRefused(
        f"categorical track {track_id!r} max code {max_val} exceeds uint32 contract limit"
    )


def _build_quantity_track(
    track_id: str,
    spec: Mapping[str, Any],
    *,
    is_vertex: bool,
    n_times: int,
    nv_in: int,
    src_idx: np.ndarray | None,
    max_gap: float,
    default_origin: dict[str, str],
    entity_id: str,
    domain_id: str,
    epoch_id: str,
) -> rec.Track:
    if not isinstance(spec, Mapping) or "values" not in spec or "meaning" not in spec:
        raise rec.RecordingRefused(
            f"quantity track {track_id!r} must be a mapping declaring 'values' and 'meaning'"
        )
    if "role" in spec and spec["role"] is not None:
        role = str(spec["role"])
    elif spec.get("categories") is not None:
        role = "categorical"
    else:
        role = "diagnostic"
    if role not in C.QUANTITY_ROLES:
        raise rec.RecordingRefused(
            f"quantity track {track_id!r} role {role!r} must be one of {C.QUANTITY_ROLES}"
        )
    kind_label = "vertex quantity" if is_vertex else "entity quantity"

    if role == "categorical":
        categories = _normalize_categories(spec.get("categories"), track_id)
        vals = _prepare_categorical_array(
            spec["values"],
            track_id=track_id,
            categories=categories,
            requested_dtype=spec.get("dtype"),
        )
        if not is_vertex and vals.ndim == 1:
            vals = vals[:, None]
        want_shape = (n_times, nv_in) if is_vertex else (n_times, 1)
        if vals.shape != want_shape:
            raise rec.RecordingRefused(
                f"categorical {kind_label} {track_id!r} must have shape {want_shape}, "
                f"got {vals.shape}"
            )
        if is_vertex and src_idx is not None:
            vals = np.ascontiguousarray(vals[:, src_idx])
        policy = str(spec.get("interpolation", "hold"))
        if policy not in _CATEGORICAL_POLICIES:
            raise rec.RecordingRefused(
                f"categorical {kind_label} {track_id!r} interpolation {policy!r} must be one of "
                f"{_CATEGORICAL_POLICIES}"
            )
        interp: dict[str, Any] = {
            "value": policy,
            "basis": str(
                spec.get(
                    "basis",
                    "Discrete categorical state held piecewise constant between accepted rows.",
                )
            ),
        }
        quantity_doc: dict[str, Any] = {
            "meaning": str(spec["meaning"]),
            "unit": str(spec.get("unit", "1")),
            "role": "categorical",
            "categories": categories,
        }
    else:
        if "categories" in spec and spec["categories"] is not None:
            raise rec.RecordingRefused(
                f"{kind_label} {track_id!r} declares 'categories' with non-categorical "
                f"role {role!r}"
            )
        raw = np.asarray(spec["values"])
        if raw.dtype == np.bool_ or not (
            np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
        ):
            raise rec.RecordingRefused(
                f"{kind_label} {track_id!r} requires a numeric array, got dtype {raw.dtype}"
            )
        target_dtype = np.float32 if raw.dtype == np.float32 else np.float64
        vals = np.asarray(raw, dtype=target_dtype)
        if not is_vertex and vals.ndim == 1:
            vals = vals[:, None]
        want_shape = (n_times, nv_in) if is_vertex else (n_times, 1)
        if vals.shape != want_shape or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"{kind_label} {track_id!r} must be finite with shape {want_shape}"
            )
        if is_vertex and src_idx is not None:
            vals = np.ascontiguousarray(vals[:, src_idx])
        else:
            vals = np.ascontiguousarray(vals)
        policy = str(spec.get("interpolation", "linear" if n_times > 1 else "hold"))
        if policy not in _NUMERIC_POLICIES:
            raise rec.RecordingRefused(
                f"{kind_label} {track_id!r} interpolation {policy!r} must be one of "
                f"{_NUMERIC_POLICIES}"
            )
        if policy == "linear" and n_times <= 1:
            raise rec.RecordingRefused(
                f"{kind_label} {track_id!r} cannot use linear interpolation with 1 sample"
            )
        default_basis = (
            "Per-vertex coupled membrane readout at accepted trajectory rows."
            if is_vertex
            else "Coupled membrane scalar readout at accepted trajectory rows."
        )
        interp = {"value": policy, "basis": str(spec.get("basis", default_basis))}
        if policy == "linear":
            interp["max_gap_s"] = max_gap
        quantity_doc = {
            "meaning": str(spec["meaning"]),
            "unit": str(spec.get("unit", "1")),
            "role": role,
        }

    raw_origin = spec.get("origin")
    if raw_origin is None:
        track_origin = dict(default_origin)
    else:
        if not isinstance(raw_origin, Mapping):
            raise rec.RecordingRefused(
                f"{kind_label} {track_id!r} origin must be a mapping, got {raw_origin!r}"
            )
        track_origin = dict(raw_origin)

    fields: dict[str, Any] = {
        "track_id": str(track_id),
        "kind": "quantity",
        "entity_ids": [entity_id],
        "stream_id": "samples",
        "quantity": quantity_doc,
        "origin": track_origin,
    }
    if is_vertex:
        fields["domain_id"] = domain_id
        fields["association"] = "vertex"
    if "label" in spec:
        fields["label"] = str(spec["label"])
    track_values: dict[str, Any] = {"value": {epoch_id: vals}} if is_vertex else {"value": vals}
    return rec.Track(fields, track_values, interp, "same")


def export_coupled_membrane_replay(
    directory: str | Path,
    *,
    times_s: np.ndarray,
    positions_um: np.ndarray,
    faces: np.ndarray,
    surface_densities_fmol_per_um2: Mapping[str, np.ndarray],
    surface_amounts_fmol: Mapping[str, np.ndarray] | None = None,
    vertex_areas_um2: np.ndarray | None = None,
    mean_curvature_per_um: np.ndarray | None = None,
    surface_pressure_pJ_per_um2: np.ndarray | None = None,
    dissipated_mech_pJ: np.ndarray | None = None,
    bulk_concentrations_fmol_per_um3: Mapping[str, np.ndarray] | None = None,
    enclosed_volume_um3: np.ndarray | None = None,
    total_free_energy_pJ: np.ndarray | None = None,
    mechanical_energy_pJ: np.ndarray | None = None,
    chemical_free_energy_pJ: np.ndarray | None = None,
    dissipated_mech_total_pJ: np.ndarray | None = None,
    dissipated_chem_total_pJ: np.ndarray | None = None,
    material_residuals_fmol: Mapping[str, np.ndarray] | None = None,
    periods_um: tuple[float, float] | None = None,
    face_image: np.ndarray | None = None,
    vertex_quantities: Mapping[str, Mapping[str, Any]] = (),
    entity_quantities: Mapping[str, Mapping[str, Any]] = (),
    experiment_id: str = "coupled-membrane-transport-replay",
    title: str = "Coupled moving 3-D membrane and bulk-surface transport trajectory",
    question: str = (
        "How do 3-D membrane shape relaxation, osmotic/surface pressure, bulk-surface binding, "
        "and lateral surface diffusion co-evolve under one conserved free-energy ledger?"
    ),
    summary: str = (
        "Coupled moving triangulated membrane + conservative volume-surface transport trajectory "
        "exported in native physical units (um, s, fmol, pJ) to Spatial Replay v2 (@3)."
    ),
    status: str = f"Development trajectory from {MODEL_ID}.",
    run_id: str = "coupled-membrane-0",
    case_id: str = "default",
    run_label: str = "Coupled triangulated membrane",
    entity_id: str = "membrane",
    flat: bool = False,
    created_utc: str | None = None,
    licence: str = "MIT",
    visibility: str = "private",
    provenance: dict | None = None,
    source: dict | None = None,
    evidence: dict | None = None,
) -> dict:
    """Write a checked Spatial Replay v2 (@3) package for ``coupled_membrane_transport@1``."""
    if created_utc is None:
        created_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        if not isinstance(created_utc, str) or not re.fullmatch(C.CREATED_PATTERN, created_utc):
            raise rec.RecordingRefused(
                f"created_utc must match YYYY-MM-DDTHH:MM:SSZ, got {created_utc!r}"
            )
        created_str = created_utc

    t = np.asarray(times_s, dtype=np.float64)
    if t.ndim != 1 or t.size < 1 or not np.all(np.isfinite(t)):
        raise rec.RecordingRefused("times_s must be a nonempty 1-D finite float64 array")
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        raise rec.RecordingRefused("times_s must be strictly increasing")

    pos_arr = np.asarray(positions_um, dtype=np.float64)
    if pos_arr.ndim == 2 and pos_arr.shape[1] == 3:
        moving = False
        nv_in = int(pos_arr.shape[0])
    elif pos_arr.ndim == 3 and pos_arr.shape[0] == t.size and pos_arr.shape[2] == 3:
        moving = True
        nv_in = int(pos_arr.shape[1])
    else:
        raise rec.RecordingRefused(
            f"positions_um must have shape [V, 3] or [{t.size}, V, 3], got {pos_arr.shape}"
        )
    if nv_in < 3 or not np.all(np.isfinite(pos_arr)):
        raise rec.RecordingRefused("positions_um must be finite with at least 3 vertices")

    faces_raw = np.asarray(faces)
    if not np.issubdtype(faces_raw.dtype, np.integer):
        raise rec.RecordingRefused(f"faces must have an integer dtype, got {faces_raw.dtype}")
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or faces_raw.shape[0] < 1:
        raise rec.RecordingRefused("faces must have shape [F, 3] with F >= 1")
    if np.any(faces_raw < 0) or np.any(faces_raw >= nv_in):
        raise rec.RecordingRefused("face vertex indices out of range")
    faces_int = faces_raw.astype(np.int64, copy=False)

    if (periods_um is None) != (face_image is None):
        raise rec.RecordingRefused("periods_um and face_image must be provided together")
    src_idx = None
    if periods_um is not None and face_image is not None:
        pos_arr, faces_int, src_idx = _unwrap_periodic_seam(
            pos_arr, faces_int, periods_um, face_image, moving=moving
        )

    nv = pos_arr.shape[1] if moving else pos_arr.shape[0]
    face_offsets, face_vertices = _surface_topology_arrays(faces_int)
    nf = int(faces_int.shape[0])

    if not surface_densities_fmol_per_um2:
        raise rec.RecordingRefused("surface_densities_fmol_per_um2 must name at least one species")

    built_vertex: dict[str, dict[str, Any]] = {}
    built_entity: dict[str, dict[str, Any]] = {}
    if src_idx is not None:
        id_dtype = np.int32 if nv_in - 1 <= np.iinfo(np.int32).max else np.uint32
        phys_ids = np.broadcast_to(
            np.arange(nv_in, dtype=id_dtype)[None, :], (int(t.size), nv_in)
        )
        built_vertex["source_vertex_id"] = {
            "values": phys_ids,
            "meaning": (
                f"Physical source vertex index (0..{nv_in - 1}) prior to periodic seam "
                "unwrapping; deduplicate by source_vertex_id before summing per-vertex "
                "extensive quantities"
            ),
            "unit": "1",
            "role": "categorical",
            "dtype": np.dtype(id_dtype).name,
            "interpolation": "hold",
            "categories": {str(v_idx): f"v{v_idx}" for v_idx in range(nv_in)},
            "basis": (
                "Constant mapping from each displayed periodic-seam vertex to its unique "
                "physical vertex index (0..N_phys-1)."
            ),
            "label": "Physical source vertex ID",
        }
    for sid, arr in surface_densities_fmol_per_um2.items():
        built_vertex[f"surface_density_{sid}"] = {
            "values": arr,
            "meaning": f"Areal surface density sigma of {sid} on each membrane vertex",
            "unit": "fmol/um2",
            "role": "state",
            "label": f"{sid} surface density",
        }
    for sid, arr in (surface_amounts_fmol or {}).items():
        arr_raw = np.asarray(arr)
        if arr_raw.dtype == np.bool_ or not (
            np.issubdtype(arr_raw.dtype, np.floating) or np.issubdtype(arr_raw.dtype, np.integer)
        ):
            raise rec.RecordingRefused(
                f"vertex quantity 'surface_amount_{sid}' requires a numeric array, got dtype "
                f"{arr_raw.dtype}"
            )
        arr_f64 = np.asarray(arr_raw, dtype=np.float64)
        want_sa = (int(t.size), nv_in)
        if arr_f64.shape != want_sa or not np.all(np.isfinite(arr_f64)):
            raise rec.RecordingRefused(
                f"vertex quantity 'surface_amount_{sid}' must be finite with shape {want_sa}"
            )
        built_vertex[f"surface_amount_{sid}"] = {
            "values": arr,
            "meaning": (
                f"Surface amount n_surf of {sid} on each displayed vertex "
                f"(periodic seam images repeat physical vertices per source_vertex_id; "
                f"use total_surface_amount_{sid} or deduplicate by source_vertex_id for "
                "unique physical surface totals)"
                if src_idx is not None
                else f"Surface amount n_surf of {sid} on each membrane vertex"
            ),
            "unit": "fmol",
            "role": "state",
            "label": f"{sid} surface amount",
        }
        built_entity[f"total_surface_amount_{sid}"] = {
            "values": np.sum(arr_f64, axis=1),
            "meaning": (
                f"Total surface amount sum_v n_surf of {sid} over the "
                f"{nv_in} unique physical vertices"
                + (" (excludes periodic seam duplicates)" if src_idx is not None else "")
            ),
            "unit": "fmol",
            "role": "state",
            "label": f"{sid} total surface amount (physical vertices)",
        }
    if vertex_areas_um2 is not None:
        built_vertex["vertex_area"] = {
            "values": vertex_areas_um2,
            "meaning": "Smooth C^2 Meyer-Voronoi dual vertex area A_v",
            "unit": "um2",
            "role": "diagnostic",
            "label": "Dual vertex area",
        }
    if mean_curvature_per_um is not None:
        built_vertex["mean_curvature"] = {
            "values": mean_curvature_per_um,
            "meaning": "Signed discrete cotangent mean curvature H_v",
            "unit": "1/um",
            "role": "diagnostic",
            "label": "Mean curvature",
        }
    if surface_pressure_pJ_per_um2 is not None:
        built_vertex["surface_pressure"] = {
            "values": surface_pressure_pJ_per_um2,
            "meaning": "2-D ideal surface pressure pi_v = RT (sum_s n_{s,v}) / A_v",
            "unit": "pJ/um2",
            "role": "diagnostic",
            "label": "Surface pressure",
        }
    if dissipated_mech_pJ is not None:
        built_vertex["dissipated_mech"] = {
            "values": dissipated_mech_pJ,
            "meaning": "Cumulative per-vertex overdamped mechanical dissipation D_v",
            "unit": "pJ",
            "role": "cumulative",
            "label": "Vertex mechanical dissipation",
        }

    if vertex_quantities and not isinstance(vertex_quantities, Mapping):
        raise rec.RecordingRefused("vertex_quantities must be a mapping")
    for tid, spec in (dict(vertex_quantities) if vertex_quantities else {}).items():
        if str(tid) in built_vertex:
            raise rec.RecordingRefused(
                f"custom vertex quantity {tid!r} collides with built-in coupled membrane track"
            )
        built_vertex[str(tid)] = dict(spec)

    for sid, arr in (bulk_concentrations_fmol_per_um3 or {}).items():
        built_entity[f"bulk_concentration_{sid}"] = {
            "values": arr,
            "meaning": f"Bulk concentration c = n_bulk / V of {sid}",
            "unit": "fmol/um3",
            "role": "state",
            "label": f"{sid} bulk concentration",
        }
    if enclosed_volume_um3 is not None:
        built_entity["enclosed_volume"] = {
            "values": enclosed_volume_um3,
            "meaning": "Enclosed membrane volume V(x) (or declared planar bulk volume)",
            "unit": "um3",
            "role": "diagnostic",
            "label": "Bulk volume",
        }
    if total_free_energy_pJ is not None:
        built_entity["total_free_energy"] = {
            "values": total_free_energy_pJ,
            "meaning": "Total coupled variational free energy F = E_mech + G_chem",
            "unit": "pJ",
            "role": "diagnostic",
            "label": "Total free energy",
        }
    if mechanical_energy_pJ is not None:
        built_entity["mechanical_energy"] = {
            "values": mechanical_energy_pJ,
            "meaning": "Discrete Helfrich + area + volume/pressure mechanical energy E_mech",
            "unit": "pJ",
            "role": "diagnostic",
            "label": "Mechanical energy",
        }
    if chemical_free_energy_pJ is not None:
        built_entity["chemical_free_energy"] = {
            "values": chemical_free_energy_pJ,
            "meaning": "Ideal bulk + Henry-surface chemical free energy G_chem",
            "unit": "pJ",
            "role": "diagnostic",
            "label": "Chemical free energy",
        }
    if dissipated_mech_total_pJ is not None:
        built_entity["dissipated_mech_energy"] = {
            "values": dissipated_mech_total_pJ,
            "meaning": "Cumulative total mechanical dissipation sum_v D_v",
            "unit": "pJ",
            "role": "cumulative",
            "label": "Mechanical dissipation",
        }
    if dissipated_chem_total_pJ is not None:
        built_entity["dissipated_chem_energy"] = {
            "values": dissipated_chem_total_pJ,
            "meaning": "Cumulative total passive chemical dissipation H_chem",
            "unit": "pJ",
            "role": "cumulative",
            "label": "Chemical dissipation",
        }
    for sid, arr in (material_residuals_fmol or {}).items():
        built_entity[f"material_residual_{sid}"] = {
            "values": arr,
            "meaning": f"Knuth TwoSum bulk+surface material conservation residual for {sid}",
            "unit": "fmol",
            "role": "diagnostic",
            "label": f"{sid} material residual",
        }

    if entity_quantities and not isinstance(entity_quantities, Mapping):
        raise rec.RecordingRefused("entity_quantities must be a mapping")
    for tid, spec in (dict(entity_quantities) if entity_quantities else {}).items():
        if str(tid) in built_entity:
            raise rec.RecordingRefused(
                f"custom entity quantity {tid!r} collides with built-in coupled membrane track"
            )
        built_entity[str(tid)] = dict(spec)

    domain_id = f"{entity_id}-surface"
    epoch_id = "e0"
    start_s = float(t[0])
    end_s = float(t[-1]) if t.size > 1 else float(t[0])
    max_gap = float(np.max(np.diff(t))) if t.size > 1 else 1.0
    origin = {
        "kind": "simulated",
        "says": f"Computed by {MODEL_ID} in physical units (um, s, fmol, pJ).",
    }

    epoch_meta = {
        "epoch_id": epoch_id,
        "start_s": start_s,
        "end_s": None,
        "vertex_count": int(nv),
        "face_count": nf,
    }
    static_arrays: dict[str, np.ndarray] = {
        "face_offsets": face_offsets,
        "face_vertices": face_vertices,
    }
    if not moving:
        static_arrays["vertices"] = np.ascontiguousarray(pos_arr, dtype=np.float64)

    domain_fields: dict[str, Any] = {
        "domain_id": domain_id,
        "kind": "surface",
        "entity_id": entity_id,
        "frame_id": "world",
        "epochs": [epoch_meta],
    }
    if flat:
        domain_fields["flat"] = True
    domain = rec.Domain(domain_fields, {epoch_id: static_arrays})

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
                {"vertices": {epoch_id: np.ascontiguousarray(pos_arr, dtype=np.float64)}},
                {
                    "vertices": "linear" if t.size > 1 else "hold",
                    **(
                        {
                            "max_gap_s": max_gap,
                            "basis": (
                                "Accepted trajectory samples of coupled moving membrane vertices."
                            ),
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot surface vertex positions."}
                    ),
                },
                "same",
            )
        )

    for tid, spec in built_vertex.items():
        tracks.append(
            _build_quantity_track(
                tid,
                spec,
                is_vertex=True,
                n_times=int(t.size),
                nv_in=int(nv_in),
                src_idx=src_idx,
                max_gap=max_gap,
                default_origin=origin,
                entity_id=entity_id,
                domain_id=domain_id,
                epoch_id=epoch_id,
            )
        )
    for tid, spec in built_entity.items():
        tracks.append(
            _build_quantity_track(
                tid,
                spec,
                is_vertex=False,
                n_times=int(t.size),
                nv_in=int(nv_in),
                src_idx=None,
                max_gap=max_gap,
                default_origin=origin,
                entity_id=entity_id,
                domain_id=domain_id,
                epoch_id=epoch_id,
            )
        )

    src = rec.engine_source() if source is None else source
    statement = rec.source_statement(src)
    is_engine = statement.get("engine") is not False
    git_revision: str | None = None
    producer_revision: str | None = None
    git_clean: bool | None = None
    if statement.get("frozen_snapshot") is True:
        git_revision = str(statement["git_revision"])
        git_clean = bool(statement["clean"])
    elif is_engine:
        git_revision, git_clean = _checkout_git_identity()
    else:
        producer_revision = str(statement["revision"])
        git_clean = bool(statement["clean"])

    phys_entry: dict[str, Any] = {
        "id": "coupled-membrane-transport-m2",
        "applies_to": "run",
        "says": (
            "Fixed-topology overdamped 3-D Helfrich membrane mechanics variationally coupled to "
            "conservative neutral bulk-surface binding/unbinding and Delaunay cotangent lateral "
            "diffusion in physical units (um, s, fmol, pJ) via Strang-split SSPRK(3,3) + RK4/Euler."
        ),
    }
    if is_engine:
        phys_entry["pieces"] = [{"id": MODEL_ID, "role": "model"}]

    rendering_detail: list[dict[str, Any]] = []
    if src_idx is not None:
        rendering_detail.append(
            {
                "id": "periodic-seam-unwrapping",
                "applies_to": {"representations": [f"{entity_id}-surface-view"]},
                "tessellation": "periodic_seam_unwrapped_vertices",
                "says": (
                    f"Periodic seam faces are unwrapped for continuous rendering by duplicating "
                    f"seam vertices ({nv} displayed vertices from {nv_in} unique physical "
                    "vertices). Per-vertex extensive quantities (such as surface_amount_*) are "
                    "replicated on duplicated seam vertices; deduplicate by the categorical "
                    "source_vertex_id track or read total_surface_amount_* entity tracks for "
                    "unique physical surface totals."
                ),
            }
        )

    view = {
        "time": {
            "origin": "First recorded coupled membrane sample (physical seconds)",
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
                "type": "membrane.coupled_triangulated_surface",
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
            "physical_approximation": [phys_entry],
            "recording_reduction": [],
            "rendering_representation": rendering_detail,
        },
    }

    default_evidence: dict[str, Any] = {
        "model_id": MODEL_ID,
        "exporter": RECORDER,
        "units": {"length": "um", "time": "s", "amount": "fmol", "energy": "pJ"},
        "physical_vertex_count": int(nv_in),
        "displayed_vertex_count": int(nv),
        "periodic_seam_unwrapped": bool(src_idx is not None),
        "git_clean": git_clean,
    }
    if git_revision is not None:
        default_evidence["git_revision"] = git_revision
    elif producer_revision is not None:
        default_evidence["producer_revision"] = producer_revision
    if evidence:
        default_evidence.update(evidence)

    default_prov: dict[str, Any] = {
        "made_by": RECORDER["module"],
        "exporter_version": RECORDER["version"],
        "model_id": MODEL_ID,
        "schema_version": C.SCHEMA_VERSION,
        "git_clean": git_clean,
    }
    if git_revision is not None:
        default_prov["git_revision"] = git_revision
    elif producer_revision is not None:
        default_prov["producer_revision"] = producer_revision
    if provenance:
        default_prov.update(provenance)

    stream = rec.Stream("samples", "Accepted coupled membrane trajectory samples", t)
    run_obj = rec.Run(
        run_id=run_id,
        case_id=case_id,
        label=run_label,
        view=view,
        streams=(stream,),
        tracks=tuple(tracks),
        events=(),
        evidence=default_evidence,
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
    report = rec.write(
        directory,
        experiment=exp_doc,
        subjects=subjects,
        runs=(run_obj,),
        provenance=default_prov,
        created_utc=created_str,
        licence=licence,
        visibility=visibility,
        source=src,
    )
    checked = V.check(Path(directory))
    if checked["problems"]:
        raise rec.PackageInvalid(checked["problems"])
    return report
