"""Opt-in, pure-host Spatial Replay v2 (@3 / 3.0.0) exporter for 3-D triangulated membranes.

Exports ``cells.model.triangulated_membrane_mechanics@1`` trajectories (or static/sampled 3-D
meshes with per-vertex continuous or categorical state/curvature/discrepancy maps) into checked
``cells.experiment_package@3`` packages using the existing ``sheet_geometry@1``,
``surface_quantity@1``, and ``entity_quantity@1`` capabilities with zero contract changes.

Hard isolation invariants (D148 zero-diff):
- Pure host: imports ONLY the Python standard library, ``numpy``, and
  ``cells.records.spatial_replay{,_contract,_validate}``. Zero direct or transitive JAX imports,
  and zero imports from ``cells.laws``, ``cells.models``, ``cells.execution``, or
  ``cells.definitions``.
- Passive: reads finished host observation arrays only; never alters a simulation step.
- Authentic provenance & units: never stamps fake ``engine: false`` / ``"m1"`` / ``clean: true``
  or hardcoded creation dates, and refuses to label uncalibrated reduced-unit coordinates or
  times as physical ``nm`` / ``s`` unless explicit positive ``length_scale`` and ``time_scale_s``
  conversions are provided (or ``allow_uncalibrated_schematic=True`` is explicitly requested for
  an illustrative schematic view).
"""

from __future__ import annotations

import math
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

__all__ = ["RECORDER", "export_membrane_replay"]

RECORDER = {"module": "cells.records.membrane_replay", "version": "0.2.0"}
MODEL_ID = "cells.model.triangulated_membrane_mechanics@1"

_CATEGORY_KEY_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_CATEGORICAL_DTYPES = ("uint8", "int32", "uint32")
_CATEGORICAL_POLICIES = ("hold", "sample_only")
_NUMERIC_POLICIES = ("linear", "hold", "sample_only")


def _positive_scale(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise rec.RecordingRefused(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise rec.RecordingRefused(f"{name} must be a finite positive number, got {value!r}")
    return out


def _checkout_git_identity() -> tuple[str | None, bool | None]:
    """Read live checkout Git commit SHA and clean/dirty status without exposing any host path."""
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
        clean = status_proc.stdout.strip() == ""
        return revision, clean
    except (OSError, subprocess.SubprocessError):
        return None, None


def _surface_topology_arrays(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode validated integer triangle indices [F, 3] into face_offsets & face_vertices."""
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
    """Duplicate seam-image vertices (v, ix, iy) so periodic_planar tiles render with zero tears."""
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

    # Collect only referenced (v_idx, ix, iy) pairs so shifted periodic vertices that never appear
    # at image (0, 0) never leave an unreferenced orphan vertex in the exported surface domain.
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


def _normalize_positions(positions: np.ndarray, n_times: int) -> tuple[np.ndarray, bool]:
    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        if n_times != 1:
            raise rec.RecordingRefused("Static 2-D positions [V, 3] require exactly 1 timestamp")
        return arr, False
    if arr.ndim == 3 and arr.shape[0] == n_times and arr.shape[2] == 3:
        return arr, True
    raise rec.RecordingRefused(
        f"positions must have shape [V, 3] (static) or [{n_times}, V, 3] (moving); got {arr.shape}"
    )


def _normalize_categories(raw: Any, track_id: str) -> dict[str, str]:
    """Normalize a categorical label mapping or sequence into contract ``{decimal_str: label}``."""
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
    """Validate and preserve an integer categorical array under Spatial Replay v2 dtypes."""
    raw = np.asarray(raw_values)
    if not np.issubdtype(raw.dtype, np.integer):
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
    schematic: bool = False,
) -> rec.Track:
    if not isinstance(spec, Mapping) or "values" not in spec or "meaning" not in spec:
        raise rec.RecordingRefused(
            f"quantity track {track_id!r} must be a mapping declaring 'values' and 'meaning'"
        )
    role = str(spec.get("role", "diagnostic"))
    if role not in C.QUANTITY_ROLES:
        raise rec.RecordingRefused(
            f"quantity track {track_id!r} role {role!r} must be one of {C.QUANTITY_ROLES}"
        )
    is_cat = role == "categorical"
    kind_label = "vertex quantity" if is_vertex else "entity quantity"

    if is_cat:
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
        default_basis = (
            "Discrete per-vertex categorical state evaluated at accepted trajectory rows."
            if is_vertex
            else "Discrete per-entity categorical state evaluated at accepted trajectory rows."
        )
        interp: dict[str, Any] = {
            "value": policy,
            "basis": str(spec.get("basis", default_basis)),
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
            (
                "Per-vertex scalar evaluated at accepted trajectory rows."
                if n_times > 1
                else "Single-snapshot surface quantity."
            )
            if is_vertex
            else (
                "Conserved scalar readout at accepted trajectory rows."
                if n_times > 1
                else "Single-snapshot scalar readout."
            )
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
        if schematic and track_origin.get("kind") != "illustrative":
            raise rec.RecordingRefused(
                f"Uncalibrated schematic {kind_label} {track_id!r} requires "
                f"origin kind 'illustrative' (got {track_origin.get('kind')!r})"
            )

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


def export_membrane_replay(
    directory: str | Path,
    *,
    times: np.ndarray,
    positions: np.ndarray,
    faces: np.ndarray,
    periods: tuple[float, float] | None = None,
    face_image: np.ndarray | None = None,
    vertex_quantities: Mapping[str, Mapping[str, Any]] = (),
    entity_quantities: Mapping[str, Mapping[str, Any]] = (),
    length_unit: str = "nm",
    length_scale: float | None = None,
    time_scale_s: float | None = None,
    allow_uncalibrated_schematic: bool = False,
    experiment_id: str = "triangulated-membrane-replay",
    title: str = "3-D triangulated membrane trajectory",
    question: str = (
        "How does a 3-D triangulated Helfrich membrane relax under bending, area, and volume laws?"
    ),
    summary: str = (
        "Overdamped 3-D Helfrich triangulated membrane trajectory exported to Spatial Replay v2."
    ),
    status: str = "Development trajectory from cells.model.triangulated_membrane_mechanics@1.",
    run_id: str = "membrane-0",
    case_id: str = "default",
    run_label: str = "3-D triangulated membrane",
    entity_id: str = "membrane",
    flat: bool = False,
    created_utc: str | None = None,
    licence: str = "MIT",
    visibility: str = "private",
    provenance: dict | None = None,
    source: dict | None = None,
    evidence: dict | None = None,
    origin_kind: str | None = None,
    origin_says: str | None = None,
) -> dict:
    """Write a checked ``cells.experiment_package@3`` bundle for a 3-D triangulated membrane.

    Physical units & calibration (fail-closed):
    ``cells.model.triangulated_membrane_mechanics@1`` runs in reduced units, whereas Spatial
    Replay v2 (``@3``) requires physical ``coordinates.length_unit`` in ``("m", "mm", "um", "nm")``
    and timestamps in seconds (``s``). Callers must either:
    - supply both explicit positive physical conversions ``length_scale`` (physical ``length_unit``
      per reduced length unit) and ``time_scale_s`` (physical seconds per reduced time unit),
      which scale exported positions, periods, and timestamps into calibrated physical units; OR
    - explicitly opt into ``allow_uncalibrated_schematic=True`` (without scales), which writes an
      uncalibrated illustrative presentation (``origin.kind = "illustrative"`` plus a
      ``context_only: true`` entry in ``detail.rendering_representation``) so reduced coordinates
      and times are never mistaken for physical ``nm`` / ``s``.

    Provenance & timestamps:
    - ``source=None`` (default) uses ``spatial_replay.engine_source()`` (authentic frozen snapshot
      identity when ``SNAPSHOT.json`` exists, or checkout development statement when run from a
      checkout; never fabricates ``engine: false`` / ``"m1"`` / ``clean: true``). Real Git HEAD
      revision and clean/dirty status are recorded in ``provenance`` and ``evidence``.
    - ``created_utc=None`` (default) stamps the real current UTC timestamp in
      ``YYYY-MM-DDTHH:MM:SSZ`` format.

    Tracks:
    ``vertex_quantities`` and ``entity_quantities`` support both continuous float tracks
    (``role`` in ``state|rate|cumulative|diagnostic``) and discrete integer categorical tracks
    (``role="categorical"``, integer values preserved as ``uint8``/``int32``/``uint32``,
    ``categories`` mapping or sequence, and ``"hold"``/``"sample_only"`` interpolation).
    """
    if length_unit not in C.LENGTH_UNITS:
        raise rec.RecordingRefused(
            f"length_unit {length_unit!r} must be one of {C.LENGTH_UNITS}"
        )

    if created_utc is None:
        created_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        if not isinstance(created_utc, str) or not re.fullmatch(C.CREATED_PATTERN, created_utc):
            raise rec.RecordingRefused(
                f"created_utc must match YYYY-MM-DDTHH:MM:SSZ, got {created_utc!r}"
            )
        created_str = created_utc

    if allow_uncalibrated_schematic:
        if length_scale is not None or time_scale_s is not None:
            raise rec.RecordingRefused(
                "allow_uncalibrated_schematic=True cannot be combined with physical "
                "length_scale or time_scale_s"
            )
        if origin_kind not in (None, "illustrative"):
            raise rec.RecordingRefused(
                f"Uncalibrated schematic exports require origin_kind='illustrative' "
                f"(got {origin_kind!r}); supply physical length_scale and time_scale_s for "
                "non-illustrative origins"
            )
        l_scale = 1.0
        t_scale = 1.0
        resolved_origin_kind = "illustrative"
        resolved_origin_says = origin_says or (
            f"Uncalibrated reduced-unit output from {MODEL_ID} mapped 1:1 onto schematic "
            f"Spatial Replay v2 display axes ({length_unit}, s); not physical lengths or seconds."
        )
        time_origin_str = (
            "Uncalibrated reduced simulation time mapped 1:1 onto display seconds "
            "(not physical seconds)"
        )
        unit_calibration: dict[str, Any] = {
            "calibrated": False,
            "mode": "uncalibrated_schematic",
            "input_units": "reduced",
            "display_length_unit": length_unit,
            "display_time_unit": "s",
        }
    else:
        if length_scale is None or time_scale_s is None:
            raise rec.RecordingRefused(
                f"Spatial Replay v2 (@3) exports require physical units ({length_unit}, s), "
                f"whereas {MODEL_ID} runs in reduced units. Pass explicit positive length_scale "
                f"(in {length_unit} per reduced length unit) and time_scale_s (in s per reduced "
                "time unit), or pass allow_uncalibrated_schematic=True for an explicitly "
                "uncalibrated illustrative presentation."
            )
        l_scale = _positive_scale(length_scale, "length_scale")
        t_scale = _positive_scale(time_scale_s, "time_scale_s")
        resolved_origin_kind = origin_kind or "simulated"
        resolved_origin_says = origin_says or (
            f"Computed by {MODEL_ID} in reduced units and converted via explicit physical scale "
            f"(1 reduced length = {l_scale:g} {length_unit}, 1 reduced time = {t_scale:g} s)."
        )
        time_origin_str = (
            f"First recorded membrane sample (scaled from reduced time by {t_scale:g} s per "
            "reduced time unit)"
        )
        unit_calibration = {
            "calibrated": True,
            "mode": "physical_scaled",
            "input_units": "reduced",
            "length_unit": length_unit,
            "length_scale": l_scale,
            "time_unit": "s",
            "time_scale_s": t_scale,
        }

    t_raw = np.asarray(times, dtype=np.float64)
    if t_raw.ndim != 1 or t_raw.size < 1 or not np.all(np.isfinite(t_raw)):
        raise rec.RecordingRefused("times must be a nonempty 1-D finite float64 array")
    if t_raw.size > 1 and np.any(np.diff(t_raw) <= 0.0):
        raise rec.RecordingRefused("times must be strictly increasing")
    t = np.ascontiguousarray(t_raw * t_scale, dtype=np.float64)
    if not np.all(np.isfinite(t)) or (t.size > 1 and np.any(np.diff(t) <= 0.0)):
        raise rec.RecordingRefused("Scaled times must remain finite and strictly increasing")

    pos_raw, moving = _normalize_positions(positions, t.size)
    if not np.all(np.isfinite(pos_raw)):
        raise rec.RecordingRefused("positions must be finite")
    pos_arr = np.ascontiguousarray(pos_raw * l_scale, dtype=np.float64)
    if not np.all(np.isfinite(pos_arr)):
        raise rec.RecordingRefused("Scaled positions must remain finite")

    nv_in = pos_arr.shape[1] if moving else pos_arr.shape[0]
    faces_raw = np.asarray(faces)
    if not np.issubdtype(faces_raw.dtype, np.integer):
        raise rec.RecordingRefused(f"faces must have an integer dtype, got {faces_raw.dtype}")
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or faces_raw.shape[0] < 1:
        raise rec.RecordingRefused("faces must have shape [F, 3] with F >= 1")
    if np.any(faces_raw < 0) or np.any(faces_raw >= nv_in):
        raise rec.RecordingRefused("face vertex indices out of range")
    faces_int = faces_raw.astype(np.int64, copy=False)

    if (periods is None) != (face_image is None):
        raise rec.RecordingRefused("periods and face_image must be provided together")
    src_idx = None
    if periods is not None and face_image is not None:
        per_in = np.asarray(periods, dtype=np.float64)
        if per_in.shape != (2,) or not np.all(np.isfinite(per_in)) or np.any(per_in <= 0.0):
            raise rec.RecordingRefused("periods must be a pair of finite positive numbers (Lx, Ly)")
        scaled_periods = (float(per_in[0] * l_scale), float(per_in[1] * l_scale))
        pos_arr, faces_int, src_idx = _unwrap_periodic_seam(
            pos_arr, faces_int, scaled_periods, face_image, moving=moving
        )

    nv = pos_arr.shape[1] if moving else pos_arr.shape[0]
    tris = np.asarray(faces_int, dtype=np.uint32)
    face_offsets, face_vertices = _surface_topology_arrays(tris)
    nf = int(tris.shape[0])

    domain_id = f"{entity_id}-surface"
    epoch_id = "e0"
    start_s = float(t[0])
    end_s = float(t[-1]) if t.size > 1 else float(t[0])
    max_gap = float(np.max(np.diff(t))) if t.size > 1 else 1.0

    origin = {"kind": resolved_origin_kind, "says": resolved_origin_says}
    epoch_meta = {
        "epoch_id": epoch_id,
        "start_s": start_s,
        "end_s": None,
        "vertex_count": int(nv),
        "face_count": nf,
    }
    static_arrays = {"face_offsets": face_offsets, "face_vertices": face_vertices}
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
                            "basis": "Accepted trajectory samples of overdamped vertex positions.",
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot surface vertex positions."}
                    ),
                },
                "same",
            )
        )

    for track_id, spec in (dict(vertex_quantities) if vertex_quantities else {}).items():
        tracks.append(
            _build_quantity_track(
                str(track_id),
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
                schematic=allow_uncalibrated_schematic,
            )
        )

    for track_id, spec in (dict(entity_quantities) if entity_quantities else {}).items():
        tracks.append(
            _build_quantity_track(
                str(track_id),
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
                schematic=allow_uncalibrated_schematic,
            )
        )

    # Authentic source identity: validate via spatial_replay.source_statement first so malformed
    # caller dicts raise RecordingRefused cleanly (never KeyError), and never stamp git_revision
    # on external non-engine producer_source runs.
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
        "id": "helfrich-membrane-m1",
        "applies_to": "run",
        "says": (
            (
                "Fixed-topology overdamped 3-D Helfrich bending, area-stretch, and closed-surface "
                f"volume/pressure mechanics computed in reduced units and mapped via explicit "
                f"physical conversion (1 reduced length = {l_scale:g} {length_unit}, "
                f"1 reduced time = {t_scale:g} s)."
            )
            if not allow_uncalibrated_schematic
            else (
                "Fixed-topology overdamped 3-D Helfrich bending, area-stretch, and closed-surface "
                "volume/pressure mechanics in uncalibrated reduced units."
            )
        ),
    }
    if is_engine:
        phys_entry["pieces"] = [{"id": MODEL_ID, "role": "model"}]

    rendering_entries: list[dict[str, Any]] = []
    if allow_uncalibrated_schematic:
        rendering_entries.append(
            {
                "id": "uncalibrated-reduced-units",
                "applies_to": "run",
                "says": (
                    "Uncalibrated reduced simulation coordinates and reduced time are displayed "
                    f"1:1 on the Spatial Replay v2 coordinate ({length_unit}) and time (s) axes "
                    "for schematic inspection only; numeric values are NOT calibrated physical "
                    "lengths or seconds."
                ),
                "magnification": (
                    f"1 reduced length unit = 1 {length_unit} (uncalibrated schematic); "
                    "1 reduced time unit = 1 s (uncalibrated schematic)"
                ),
                "context_only": True,
            }
        )

    view = {
        "time": {"origin": time_origin_str, "start_s": start_s, "end_s": end_s},
        "completion": {
            "status": "complete",
            "valid_intervals": [{"start_s": start_s, "end_s": end_s}],
        },
        "coordinates": {
            "handedness": "right",
            "length_unit": length_unit,
            "quaternion_order": "xyzw",
        },
        "frames": [],
        "entities": [
            {
                "id": entity_id,
                "label": run_label,
                "type": "membrane.triangulated_surface",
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
            "rendering_representation": rendering_entries,
        },
    }

    default_evidence: dict[str, Any] = {
        "model_id": MODEL_ID,
        "exporter": RECORDER,
        "engine": is_engine,
        "unit_calibration": unit_calibration,
    }
    if git_revision is not None:
        default_evidence["git_revision"] = git_revision
    elif producer_revision is not None:
        default_evidence["revision"] = producer_revision
    if git_clean is not None:
        default_evidence["clean"] = git_clean
        default_evidence["dirty"] = not git_clean
    ev_doc = {**default_evidence, **dict(evidence)} if evidence is not None else default_evidence

    stream = rec.Stream("samples", "Accepted membrane trajectory samples", t)
    run_obj = rec.Run(
        run_id=run_id,
        case_id=case_id,
        label=run_label,
        view=view,
        streams=(stream,),
        tracks=tuple(tracks),
        events=(),
        evidence=ev_doc,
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
    subjects = [
        {
            "id": entity_id,
            "label": run_label,
        }
    ]
    default_prov: dict[str, Any] = {
        "made_by": "cells.records.membrane_replay",
        "model_id": MODEL_ID,
        "schema_version": C.SCHEMA_VERSION,
        "engine": is_engine,
    }
    if git_revision is not None:
        default_prov["git_revision"] = git_revision
    elif producer_revision is not None:
        default_prov["revision"] = producer_revision
    if git_clean is not None:
        default_prov["clean"] = git_clean
        default_prov["dirty"] = not git_clean
    prov = {**default_prov, **dict(provenance)} if provenance is not None else default_prov

    report = rec.write(
        directory,
        experiment=exp_doc,
        subjects=subjects,
        runs=(run_obj,),
        provenance=prov,
        created_utc=created_str,
        licence=licence,
        visibility=visibility,
        source=src,
    )
    # Double-check written package directly through the canonical validator.
    checked = V.check(Path(directory))
    if checked["problems"]:
        raise rec.PackageInvalid(checked["problems"])
    return report
