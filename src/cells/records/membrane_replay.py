"""Opt-in, pure-host Spatial Replay v2 (@3 / 3.0.0) exporter for 3-D triangulated membranes.

Exports ``cells.model.triangulated_membrane_mechanics@1`` trajectories (or static/sampled 3-D
meshes with per-vertex curvature / discrepancy scalar maps) into checked
``cells.experiment_package@3`` packages using the existing ``sheet_geometry@1``,
``surface_quantity@1``, and ``entity_quantity@1`` capabilities with zero contract changes.

Hard isolation invariants (D148 zero-diff):
- Pure host: imports ONLY the Python standard library, ``numpy``, and
  ``cells.records.spatial_replay{,_contract,_validate}``. Zero direct or transitive JAX imports,
  and zero imports from ``cells.laws``, ``cells.models``, ``cells.execution``, or
  ``cells.definitions``.
- Passive: reads finished host observation arrays only; never alters a simulation step.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V

__all__ = ["RECORDER", "export_membrane_replay"]

RECORDER = {"module": "cells.records.membrane_replay", "version": "0.1.0"}
MODEL_ID = "cells.model.triangulated_membrane_mechanics@1"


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
    length_unit: str = "nm",
    flat: bool = False,
    created_utc: str = "2026-12-17T00:00:00Z",
    licence: str = "MIT",
    visibility: str = "private",
    provenance: dict | None = None,
    source: dict | None = None,
    evidence: dict | None = None,
    origin_kind: str = "simulated",
    origin_says: str = (
        "Computed by cells.model.triangulated_membrane_mechanics@1 in reduced units."
    ),
) -> dict:
    """Write a checked ``cells.experiment_package@3`` bundle for a 3-D triangulated membrane.

    When exporting a ``periodic_planar`` mesh, pass ``periods=(Lx, Ly)`` and ``face_image``
    (shape ``[F, 3, 2]`` integer shifts) so seam-crossing triangles duplicate periodic-image
    corners cleanly onto an unwrapped single tile with zero torn edges.

    ``vertex_quantities`` maps track_id -> ``{"values": [T, V] float64, "meaning": str,
    "unit": str, "role": "state"|"rate"|"cumulative"|"categorical"|"diagnostic" (default
    "diagnostic"), "label": optional str}``.
    ``entity_quantities`` maps track_id -> ``{"values": [T] or [T, 1] float64, "meaning": str,
    "unit": str, "role": str, "label": optional str}``.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size < 1 or not np.all(np.isfinite(t)):
        raise rec.RecordingRefused("times must be a nonempty 1-D finite float64 array")
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        raise rec.RecordingRefused("times must be strictly increasing")
    pos_arr, moving = _normalize_positions(positions, t.size)
    if not np.all(np.isfinite(pos_arr)):
        raise rec.RecordingRefused("positions must be finite")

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
        pos_arr, faces_int, src_idx = _unwrap_periodic_seam(
            pos_arr, faces_int, periods, face_image, moving=moving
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

    origin = {"kind": origin_kind, "says": origin_says}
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

    domain_fields = {
        "domain_id": domain_id,
        "kind": "surface",
        "entity_id": entity_id,
        "frame_id": "world",
        "epochs": [epoch_meta],
    }
    if flat:
        domain_fields["flat"] = True
    domain = rec.Domain(domain_fields, {epoch_id: static_arrays})

    tracks = []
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
        vals = np.asarray(spec["values"], dtype=np.float64)
        if vals.shape != (t.size, nv_in) or not np.all(np.isfinite(vals)):
            raise rec.RecordingRefused(
                f"vertex quantity {track_id!r} must be finite with shape ({t.size}, {nv_in})"
            )
        if src_idx is not None:
            vals = vals[:, src_idx]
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
                            "basis": "Per-vertex scalar evaluated at accepted trajectory rows.",
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot surface quantity."}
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
                            "basis": "Conserved scalar readout at accepted trajectory rows.",
                        }
                        if t.size > 1
                        else {"basis": "Single-snapshot scalar readout."}
                    ),
                },
                "same",
            )
        )

    view = {
        "time": {"origin": "First recorded membrane sample", "start_s": start_s, "end_s": end_s},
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
            "physical_approximation": [
                {
                    "id": "helfrich-membrane-m1",
                    "applies_to": "run",
                    "says": (
                        "Fixed-topology overdamped 3-D Helfrich bending, area-stretch, and "
                        "closed-surface volume/pressure mechanics in reduced units."
                    ),
                }
            ],
            "recording_reduction": [],
            "rendering_representation": [],
        },
    }
    stream = rec.Stream("samples", "Accepted membrane trajectory samples", t)
    run_obj = rec.Run(
        run_id=run_id,
        case_id=case_id,
        label=run_label,
        view=view,
        streams=(stream,),
        tracks=tuple(tracks),
        events=(),
        evidence=dict(evidence or {"model_id": MODEL_ID, "exporter": RECORDER}),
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
    prov = dict(
        provenance
        or {
            "made_by": "cells.records.membrane_replay",
            "model_id": MODEL_ID,
            "schema_version": C.SCHEMA_VERSION,
        }
    )
    src = source or rec.producer_source(
        "cells.records.membrane_replay",
        "m1",
        clean=True,
        says=(
            "Pure-host Spatial Replay v2 exporter for "
            "cells.model.triangulated_membrane_mechanics@1."
        ),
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
    # Double-check written package directly through the canonical validator.
    checked = V.check(Path(directory))
    if checked["problems"]:
        raise rec.PackageInvalid(checked["problems"])
    return report
