"""General-purpose FP64 CUDA & CPU swept polyline clearance evaluator.

Certifies continuous non-intersection margins for ``M >= 1`` moving 3D
piecewise-Legendre polylines over a static configuration or swept ``[0, 1]``
time interval:

- **Piecewise-Legendre endpoint evaluation:** Evaluates ``M * (N + 1)`` 3D
  polyline endpoints directly from segment base offsets, Legendre-basis blocks,
  and pre-uploaded interpolation tables ``(seg_idx, weights)``.
- **Capsule & foreign-anchor exclusions:** Computes signed minimum clearance to
  an x-aligned body capsule ``(|x| <= capsule_half_len, radius=capsule_radius)``
  and to foreign polyline anchors (excluding each polyline's own anchor),
  applying two-face interval recovery when the ``t = 0`` bound is non-positive.
- **16-cell AABB broad-phase (fail-closed overflow):** Groups every polyline's
  ``N`` cells into 16-cell bounding blocks, prunes disjoint block pairs, and
  fails closed with dedicated status code ``-4`` (``SweptClearanceError``) if
  the broad-phase block-pair buffer overflows.
- **Exact 8-corner swept narrow-phase & canonical ``(i, j)`` reduction:**
  Projects all 8 swept difference corners onto their normalized centroid vector,
  reduces candidate tiles into per-wire-pair slots ``wp = i*(i+1)//2 + j``
  (``0 <= j <= i < M``), and accumulates in canonical order with early stop
  when ``not enable_planes and wire_lower <= 0.0``.
- **Optional 92-direction convex-hull separating-plane audit:** Retries boxes
  with ``h <= plane_trigger`` over all 8 vertices, ``C(8, 2) = 28`` edge
  closest points, and ``C(8, 3) = 56`` two-sided face normals using the
  downward-rounded unit scale ``(1 - 64 * DBL_EPS) / norm``.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .engine import CudaExecutionError
from .toolchain import (
    CudaToolchain,
    PtxasDiagnostics,
    default_cache_dir,
    find_toolchain,
    parse_ptxas_log,
)

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_SC_KERNEL_SOURCE = KERNELS_DIR / "swept_clearance.cu"

_DBL_EPS = float(np.finfo(np.float64).eps)
_EXTRA_BOX = 1.0e-10
_SELF_PRUNE_RADIUS = 0.20
_SELF_PRUNE_BEND = 0.75
_SELF_ARC_EXCLUSION = 0.25
_AABB_BLK = 16
_INT32_MAX = 2_147_483_647

DEFAULT_MAX_BLOCK_PAIRS = 524_288

REQUIRED_CONSTANT_KEYS: tuple[str, ...] = (
    "ds",
    "pad",
    "diameter",
    "layer",
    "capsule_half_len",
    "capsule_radius",
    "anchor_clearance",
)

# Precomputed canonical combinatorial indices for the 8-corner separating-plane audit:
# 8 vertices, C(8, 2) = 28 edges, C(8, 3) = 56 faces.
_EDGE_PAIRS = [(i, j) for i in range(8) for j in range(i)]
_EDGE_I = np.array([p[0] for p in _EDGE_PAIRS], dtype=np.intp)
_EDGE_J = np.array([p[1] for p in _EDGE_PAIRS], dtype=np.intp)

_FACE_TRIPLES = [(i, j, k) for i in range(8) for j in range(i) for k in range(j)]
_FACE_I = np.array([t[0] for t in _FACE_TRIPLES], dtype=np.intp)
_FACE_J = np.array([t[1] for t in _FACE_TRIPLES], dtype=np.intp)
_FACE_K = np.array([t[2] for t in _FACE_TRIPLES], dtype=np.intp)

_TILE_OFF = np.arange(_AABB_BLK, dtype=np.int64)


class SweptClearanceError(CudaExecutionError):
    """Raised when swept polyline clearance execution or buffer capacity fails."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


SWEPT_CLEARANCE_ERROR_MESSAGES: dict[int, str] = {
    0: "Success",
    -1: "Invalid null pointer or out-of-range dimension/parameter",
    -2: "Invalid or mismatched interpolation table",
    -3: "Invalid active wire index, segment index, or non-finite input",
    -4: "Broad-phase block-pair buffer overflow (increase max_block_pairs)",
    -5: "Invalid clearance constant or negative padding parameter",
    -6: "Invalid max_block_pairs capacity (must be >= 1)",
}


def decode_swept_clearance_error(code: int) -> str:
    """Return a human-readable diagnostic string for a swept-clearance status code."""
    ic = int(code)
    if ic in SWEPT_CLEARANCE_ERROR_MESSAGES:
        return SWEPT_CLEARANCE_ERROR_MESSAGES[ic]
    if ic <= -1000:
        return f"CUDA runtime error (cudaError_t={-(ic + 1000)})"
    return f"Unknown swept clearance error code ({ic})"


@dataclass(frozen=True)
class SweptClearanceResult:
    """Certified clearance bounds and narrow-phase audit counters."""

    capsule_margin: float
    anchor_margin: float
    wire_lower: float
    wire_upper: float
    max_relative_speed: float
    leaf_pairs: int
    evaluated_boxes: int
    plane_wire_lower: float | None = None
    plane_retried: int = 0
    plane_layer_boxes: int = 0


@dataclass(frozen=True)
class _TableMeta:
    n_pts: int
    degree: int
    min_seg: int
    max_seg: int


@dataclass(frozen=True)
class _CpuTable:
    meta: _TableMeta
    seg_idx: np.ndarray  # [n_pts] int32
    weights: np.ndarray  # [n_pts, degree] float64


@dataclass(frozen=True)
class _GpuTable:
    meta: _TableMeta
    handle: ct.c_void_p


@dataclass(frozen=True)
class _ValidatedSweptInputs:
    n_wires: int
    n_active: int
    n_cells: int
    n_segs: int
    degree: int
    d_cols: int
    moving: bool
    active_ids: np.ndarray       # [M] int32
    base0: np.ndarray            # contiguous float64 [W, n_segs+1, 3, d_cols]
    blocks0: np.ndarray          # contiguous float64 [W, n_segs, degree, 3, d_cols]
    base1: np.ndarray | None     # contiguous float64 [W, n_segs+1, 3, d_cols] or None
    blocks1: np.ndarray | None   # contiguous float64 [W, n_segs, degree, 3, d_cols] or None
    anchors: np.ndarray          # contiguous float64 [M, 3]
    speed_cover: np.ndarray      # contiguous float64 [M, N+1]
    accel_bound: np.ndarray      # contiguous float64 [M, N+1]
    bend_bound: np.ndarray       # contiguous float64 [M]
    curvature_bound: np.ndarray  # contiguous float64 [M]
    constants_vec: np.ndarray    # contiguous float64 [7]
    enable_planes: bool
    plane_trigger: float
    plane_pad: float


# ---------------------------------------------------------------------------
# Strict Input Validation Helpers
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _validate_finite_scalar(val: Any, label: str, *, allow_negative: bool = True) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label} must be a real finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {val!r}")
    if not allow_negative and fv < 0.0:
        raise ValueError(f"{label} must be non-negative, got {fv!r}")
    return fv


def _as_strict_int32_1d(raw: Any, label: str) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype == np.dtype(object):
        flat: list[int] = []
        for elem in arr.flat:
            if not _is_strict_int(elem):
                raise ValueError(f"{label} must contain strict integers, got {elem!r}")
            flat.append(int(elem))
        arr = np.array(flat, dtype=np.int64).reshape(arr.shape)
    elif arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label} must have an integer dtype, got {arr.dtype!r}")
    if arr.ndim != 1:
        raise ValueError(f"{label} must be a 1D integer array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{label} must be non-empty")
    if int(np.min(arr)) < 0 or int(np.max(arr)) > _INT32_MAX:
        raise ValueError(f"{label} entries must lie in [0, {_INT32_MAX}]")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_finite_f64_array(raw: Any, label: str, *, non_negative: bool = False) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{label} must have a numeric dtype, got {arr.dtype!r}")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{label} contains non-finite values")
    if non_negative and out.size > 0 and float(np.min(out)) < 0.0:
        raise ValueError(f"{label} must contain non-negative values")
    return out


def _validate_interpolation_table(
    seg_idx: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, _TableMeta]:
    seg_c = _as_strict_int32_1d(seg_idx, "seg_idx")
    w_c = _as_finite_f64_array(weights, "weights")
    if seg_c.shape[0] < 2:
        raise ValueError(
            f"seg_idx must contain at least 2 endpoints (N >= 1 cell), got {seg_c.shape[0]}"
        )
    if w_c.ndim != 2:
        raise ValueError(f"weights must be 2D (n_pts, degree), got shape {w_c.shape}")
    if w_c.shape[0] != seg_c.shape[0]:
        raise ValueError(
            f"weights row count {w_c.shape[0]} does not match seg_idx length {seg_c.shape[0]}"
        )
    if w_c.shape[1] < 1:
        raise ValueError(f"weights degree must be >= 1, got {w_c.shape[1]}")
    meta = _TableMeta(
        n_pts=int(seg_c.shape[0]),
        degree=int(w_c.shape[1]),
        min_seg=int(np.min(seg_c)),
        max_seg=int(np.max(seg_c)),
    )
    return seg_c, w_c, meta


def _normalize_curve_pair(
    base: np.ndarray,
    blocks: np.ndarray,
    *,
    label_suffix: str,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    base_c = _as_finite_f64_array(base, f"base{label_suffix}")
    blocks_c = _as_finite_f64_array(blocks, f"blocks{label_suffix}")
    if base_c.ndim == 3 and blocks_c.ndim == 4:
        if base_c.shape[2] != 3 or blocks_c.shape[3] != 3:
            raise ValueError(
                f"Expected 3D coordinates on base{label_suffix} {base_c.shape} "
                f"and blocks{label_suffix} {blocks_c.shape}"
            )
        base_4d = base_c[..., None]
        blocks_5d = blocks_c[..., None]
    elif base_c.ndim == 4 and blocks_c.ndim == 5:
        if base_c.shape[2] != 3 or blocks_c.shape[3] != 3:
            raise ValueError(
                f"Expected 3D coordinates on axis 2/3 of base{label_suffix} {base_c.shape} "
                f"and blocks{label_suffix} {blocks_c.shape}"
            )
        if base_c.shape[3] != blocks_c.shape[4]:
            raise ValueError(
                f"Trailing column count mismatch: base{label_suffix} has {base_c.shape[3]}, "
                f"blocks{label_suffix} has {blocks_c.shape[4]}"
            )
        base_4d = base_c
        blocks_5d = blocks_c
    else:
        raise ValueError(
            f"base{label_suffix} and blocks{label_suffix} must have matching ranks "
            f"(3D/4D or 4D/5D), got {base_c.shape} and {blocks_c.shape}"
        )

    n_wires, n_base_segs, _, d_cols = base_4d.shape
    b_wires, n_segs, degree, _, _ = blocks_5d.shape
    if n_wires < 1 or b_wires != n_wires:
        raise ValueError(
            f"Wire count mismatch: base{label_suffix} has {n_wires}, "
            f"blocks{label_suffix} has {b_wires}"
        )
    if n_segs < 1 or n_base_segs != n_segs + 1:
        raise ValueError(
            f"Segment count mismatch: expected base{label_suffix}.shape[1] == n_segs + 1 "
            f"({n_segs + 1}), got {n_base_segs}"
        )
    if degree < 1 or d_cols < 1:
        raise ValueError(
            f"Invalid curve dimensions degree={degree}, d_cols={d_cols} on "
            f"blocks{label_suffix}"
        )
    return base_4d, blocks_5d, int(n_wires), int(n_segs), int(degree), int(d_cols)


def _select_active_rows(
    arr: np.ndarray,
    active_ids: np.ndarray,
    n_wires: int,
    expected_tail: tuple[int, ...],
    label: str,
) -> np.ndarray:
    n_active = int(active_ids.shape[0])
    if arr.ndim != 1 + len(expected_tail) or arr.shape[1:] != expected_tail:
        raise ValueError(
            f"{label} must have shape ({n_active}, {', '.join(map(str, expected_tail))}) "
            f"or ({n_wires}, {', '.join(map(str, expected_tail))}), got {arr.shape}"
        )
    if arr.shape[0] == n_wires:
        return np.ascontiguousarray(arr[active_ids], dtype=np.float64)
    if arr.shape[0] == n_active:
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(
        f"{label} first axis must equal active count {n_active} or wire count {n_wires}, "
        f"got {arr.shape[0]}"
    )


def _validate_constants(constants: Any) -> np.ndarray:
    if not isinstance(constants, Mapping):
        raise ValueError(f"constants must be a mapping, got {type(constants).__name__}")
    keys = set(constants.keys())
    required = set(REQUIRED_CONSTANT_KEYS)
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"constants missing required keys: {missing}")
    extra = sorted(keys - required)
    if extra:
        raise ValueError(f"constants contains unexpected keys: {extra}")
    vals = [
        _validate_finite_scalar(constants[k], f"constants[{k!r}]", allow_negative=False)
        for k in REQUIRED_CONSTANT_KEYS
    ]
    return np.ascontiguousarray(vals, dtype=np.float64)


def _validate_swept_inputs(
    table_meta: _TableMeta,
    base0: np.ndarray,
    blocks0: np.ndarray,
    base1: np.ndarray | None,
    blocks1: np.ndarray | None,
    *,
    active_ids: np.ndarray,
    anchors: np.ndarray,
    speed_cover: np.ndarray,
    accel_bound: np.ndarray,
    bend_bound: np.ndarray,
    curvature_bound: np.ndarray,
    constants: Mapping[str, float],
    enable_planes: bool,
    plane_trigger: float,
    plane_pad: float,
) -> _ValidatedSweptInputs:
    if (base1 is None) != (blocks1 is None):
        raise ValueError("base1 and blocks1 must either both be None or both be provided")
    if not isinstance(enable_planes, (bool, np.bool_)):
        raise ValueError(f"enable_planes must be a bool, got {enable_planes!r}")
    trig_f = _validate_finite_scalar(plane_trigger, "plane_trigger", allow_negative=True)
    ppad_f = _validate_finite_scalar(plane_pad, "plane_pad", allow_negative=False)
    const_vec = _validate_constants(constants)

    base0_4d, blocks0_5d, n_wires, n_segs, degree, d_cols = _normalize_curve_pair(
        base0, blocks0, label_suffix="0"
    )
    if degree != table_meta.degree:
        raise ValueError(
            f"blocks0 degree ({degree}) does not match interpolation table degree "
            f"({table_meta.degree})"
        )
    if table_meta.min_seg < 0 or table_meta.max_seg >= n_segs:
        raise ValueError(
            f"Interpolation table segment indices [{table_meta.min_seg}, {table_meta.max_seg}] "
            f"out of range for n_segs={n_segs}"
        )

    moving = base1 is not None
    base1_4d: np.ndarray | None = None
    blocks1_5d: np.ndarray | None = None
    if moving:
        assert base1 is not None and blocks1 is not None
        if np.asarray(base1).ndim != np.asarray(base0).ndim:
            raise ValueError(
                f"base1 rank ({np.asarray(base1).ndim}) does not match "
                f"base0 rank ({np.asarray(base0).ndim})"
            )
        base1_4d, blocks1_5d, w1, s1, deg1, dc1 = _normalize_curve_pair(
            base1, blocks1, label_suffix="1"
        )
        if (w1, s1, deg1, dc1) != (n_wires, n_segs, degree, d_cols):
            raise ValueError(
                f"End-of-interval curve shapes {base1_4d.shape}/{blocks1_5d.shape} "
                f"do not match start-of-interval shapes {base0_4d.shape}/{blocks0_5d.shape}"
            )

    act_c = _as_strict_int32_1d(active_ids, "active_ids")
    if act_c.shape[0] > 46340:
        raise ValueError(f"active_ids count {act_c.shape[0]} exceeds int32 pair-index limit")
    if int(np.max(act_c)) >= n_wires:
        raise ValueError(
            f"active_ids contains wire index {int(np.max(act_c))} >= n_wires ({n_wires})"
        )
    if np.unique(act_c).size != act_c.size:
        raise ValueError("active_ids must not contain duplicate wire indices")

    n_pts = table_meta.n_pts
    n_cells = n_pts - 1
    anc_raw = _as_finite_f64_array(anchors, "anchors")
    sp_raw = _as_finite_f64_array(speed_cover, "speed_cover", non_negative=True)
    acc_raw = _as_finite_f64_array(accel_bound, "accel_bound", non_negative=True)
    bend_raw = _as_finite_f64_array(bend_bound, "bend_bound", non_negative=True)
    curv_raw = _as_finite_f64_array(curvature_bound, "curvature_bound", non_negative=True)

    anc_act = _select_active_rows(anc_raw, act_c, n_wires, (3,), "anchors")
    sp_act = _select_active_rows(sp_raw, act_c, n_wires, (n_pts,), "speed_cover")
    acc_act = _select_active_rows(acc_raw, act_c, n_wires, (n_pts,), "accel_bound")
    bend_act = _select_active_rows(bend_raw, act_c, n_wires, (), "bend_bound")
    curv_act = _select_active_rows(curv_raw, act_c, n_wires, (), "curvature_bound")

    return _ValidatedSweptInputs(
        n_wires=n_wires,
        n_active=int(act_c.shape[0]),
        n_cells=n_cells,
        n_segs=n_segs,
        degree=degree,
        d_cols=d_cols,
        moving=moving,
        active_ids=act_c,
        base0=base0_4d,
        blocks0=blocks0_5d,
        base1=base1_4d,
        blocks1=blocks1_5d,
        anchors=anc_act,
        speed_cover=sp_act,
        accel_bound=acc_act,
        bend_bound=bend_act,
        curvature_bound=curv_act,
        constants_vec=const_vec,
        enable_planes=bool(enable_planes),
        plane_trigger=trig_f,
        plane_pad=ppad_f,
    )


# ---------------------------------------------------------------------------
# Pure-CPU Reference Primitives (Piecewise-Legendre & 92-Dir Convex-Hull)
# ---------------------------------------------------------------------------


def eval_piecewise_legendre_cpu(
    base: np.ndarray,
    blocks: np.ndarray,
    seg_idx: np.ndarray,
    weights: np.ndarray,
    *,
    active_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate 3D piecewise-Legendre polyline points on CPU.

    Matches ``k_eval_polyline_pos_fp64`` accumulation order:
    ``x[aw, pt, c] = base[w, seg, c, 0] + sum_l weights[pt, l] * blocks[w, seg, l, c, 0]``.
    """
    seg_c, w_c, meta = _validate_interpolation_table(seg_idx, weights)
    base_4d, blocks_5d, n_wires, n_segs, degree, _ = _normalize_curve_pair(
        base, blocks, label_suffix=""
    )
    if degree != meta.degree:
        raise ValueError(f"blocks degree ({degree}) does not match weights degree ({meta.degree})")
    if meta.max_seg >= n_segs:
        raise ValueError(f"seg_idx max ({meta.max_seg}) out of range for n_segs={n_segs}")
    if active_ids is None:
        act_c = np.arange(n_wires, dtype=np.int32)
    else:
        act_c = _as_strict_int32_1d(active_ids, "active_ids")
        if int(np.max(act_c)) >= n_wires:
            raise ValueError(f"active_ids contains wire index >= n_wires ({n_wires})")
    return _eval_polyline_pos_cpu(base_4d, blocks_5d, act_c, seg_c, w_c)


def _eval_polyline_pos_cpu(
    base_4d: np.ndarray,
    blocks_5d: np.ndarray,
    active_ids: np.ndarray,
    seg_idx: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    b0 = base_4d[active_ids, :, :, 0]        # [M, n_segs+1, 3]
    k0 = blocks_5d[active_ids, :, :, :, 0]   # [M, n_segs, degree, 3]
    out = b0[:, seg_idx, :].copy()           # [M, n_pts, 3]
    blk_sel = k0[:, seg_idx, :, :]           # [M, n_pts, degree, 3]
    degree = weights.shape[1]
    for l_idx in range(degree):
        out += weights[None, :, l_idx, None] * blk_sel[:, :, l_idx, :]
    return out


def _support_8corners_batch_cpu(pts: np.ndarray) -> np.ndarray:
    """Vectorized exact 92-direction convex-hull separating-plane support on CPU.

    Tests all 8 vertices, C(8, 2) = 28 edge closest points, and C(8, 3) = 56
    two-sided face normals using the downward-rounded unit normalization
    ``(1.0 - 64.0 * DBL_EPS) / norm``.
    """
    n_boxes = pts.shape[0]
    best = np.zeros(n_boxes, dtype=np.float64)
    if n_boxes == 0:
        return best

    scale_num = 1.0 - 64.0 * _DBL_EPS

    def _apply_dirs(dirs: np.ndarray, both: bool) -> None:
        nonlocal best
        dx = dirs[..., 0]
        dy = dirs[..., 1]
        dz = dirs[..., 2]
        m = np.maximum(np.abs(dx), np.maximum(np.abs(dy), np.abs(dz)))
        nz = m > 0.0
        safe_m = np.where(nz, m, 1.0)
        vx = np.where(nz, dx / safe_m, 0.0)
        vy = np.where(nz, dy / safe_m, 0.0)
        vz = np.where(nz, dz / safe_m, 0.0)
        norm = np.sqrt(vx * vx + vy * vy + vz * vz)
        inv_len = np.where(nz, scale_num / np.where(nz, norm, 1.0), 0.0)
        vx = vx * inv_len
        vy = vy * inv_len
        vz = vz * inv_len

        dots = (
            pts[:, None, :, 0] * vx[:, :, None]
            + pts[:, None, :, 1] * vy[:, :, None]
            + pts[:, None, :, 2] * vz[:, :, None]
        )
        lo = np.where(nz, np.min(dots, axis=2), 0.0)
        best = np.maximum(best, np.max(lo, axis=1))
        if both:
            hi = np.where(nz, -np.max(dots, axis=2), 0.0)
            best = np.maximum(best, np.max(hi, axis=1))

    # 1. 8 vertex directions (one-sided)
    _apply_dirs(pts, both=False)

    # 2. C(8, 2) = 28 edge closest-point directions (one-sided)
    pi_e = pts[:, _EDGE_I, :]
    pj_e = pts[:, _EDGE_J, :]
    u_e = pj_e - pi_e
    den_e = u_e[..., 0] * u_e[..., 0] + u_e[..., 1] * u_e[..., 1] + u_e[..., 2] * u_e[..., 2]
    nz_e = den_e > 0.0
    num_e = -(
        pi_e[..., 0] * u_e[..., 0]
        + pi_e[..., 1] * u_e[..., 1]
        + pi_e[..., 2] * u_e[..., 2]
    )
    t_e = np.clip(np.where(nz_e, num_e / np.where(nz_e, den_e, 1.0), 0.0), 0.0, 1.0)
    edge_dirs = np.where(nz_e[..., None], pi_e + t_e[..., None] * u_e, 0.0)
    _apply_dirs(edge_dirs, both=False)

    # 3. C(8, 3) = 56 face normal directions (two-sided)
    pi_f = pts[:, _FACE_I, :]
    u_f = pts[:, _FACE_J, :] - pi_f
    v_f = pts[:, _FACE_K, :] - pi_f
    face_dirs = np.stack(
        (
            u_f[..., 1] * v_f[..., 2] - u_f[..., 2] * v_f[..., 1],
            u_f[..., 2] * v_f[..., 0] - u_f[..., 0] * v_f[..., 2],
            u_f[..., 0] * v_f[..., 1] - u_f[..., 1] * v_f[..., 0],
        ),
        axis=-1,
    )
    _apply_dirs(face_dirs, both=True)
    return best


def support_8corners_cpu(corners: np.ndarray) -> float:
    """Compute exact 92-direction convex-hull distance lower bound for one 8-corner box."""
    pts = _as_finite_f64_array(corners, "corners")
    if pts.shape != (8, 3):
        raise ValueError(f"corners must have shape (8, 3), got {pts.shape}")
    return float(_support_8corners_batch_cpu(pts[None, :, :])[0])


# ---------------------------------------------------------------------------
# Pure-CPU Reference Evaluator
# ---------------------------------------------------------------------------


class SweptPolylineClearanceCpu:
    """Exact FP64 NumPy reference evaluator for swept piecewise-Legendre clearance."""

    def __init__(self, *, max_block_pairs: int | None = None) -> None:
        if max_block_pairs is not None:
            if not (_is_strict_int(max_block_pairs) and 1 <= int(max_block_pairs) <= _INT32_MAX):
                raise ValueError(
                    f"max_block_pairs must be None or a strict int in [1, {_INT32_MAX}], "
                    f"got {max_block_pairs!r}"
                )
            self._max_block_pairs: int | None = int(max_block_pairs)
        else:
            self._max_block_pairs = None
        self._tables: dict[int, _CpuTable] = {}
        self._next_table_id = 1
        self._closed = False

    @property
    def max_block_pairs(self) -> int | None:
        return self._max_block_pairs

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise SweptClearanceError("SweptPolylineClearanceCpu is closed")

    def close(self) -> None:
        """Idempotently release stored interpolation tables."""
        self._tables.clear()
        self._closed = True

    def __enter__(self) -> SweptPolylineClearanceCpu:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def upload_interpolation_table(self, seg_idx: np.ndarray, weights: np.ndarray) -> int:
        """Validate and register an interpolation table, returning an opaque ``table_id``."""
        self._ensure_open()
        seg_c, w_c, meta = _validate_interpolation_table(seg_idx, weights)
        table_id = self._next_table_id
        self._next_table_id += 1
        self._tables[table_id] = _CpuTable(meta=meta, seg_idx=seg_c.copy(), weights=w_c.copy())
        return table_id

    def evaluate_swept(
        self,
        table_id: int,
        base0: np.ndarray,
        blocks0: np.ndarray,
        base1: np.ndarray | None,
        blocks1: np.ndarray | None,
        *,
        active_ids: np.ndarray,
        anchors: np.ndarray,
        speed_cover: np.ndarray,
        accel_bound: np.ndarray,
        bend_bound: np.ndarray,
        curvature_bound: np.ndarray,
        constants: Mapping[str, float],
        enable_planes: bool = False,
        plane_trigger: float = 0.0,
        plane_pad: float = 0.0,
    ) -> SweptClearanceResult:
        """Evaluate swept polyline clearance on CPU matching GPU kernels identically."""
        self._ensure_open()
        if not _is_strict_int(table_id) or int(table_id) not in self._tables:
            raise ValueError(f"Unknown or invalid table_id={table_id!r}")
        tab = self._tables[int(table_id)]

        inp = _validate_swept_inputs(
            tab.meta,
            base0,
            blocks0,
            base1,
            blocks1,
            active_ids=active_ids,
            anchors=anchors,
            speed_cover=speed_cover,
            accel_bound=accel_bound,
            bend_bound=bend_bound,
            curvature_bound=curvature_bound,
            constants=constants,
            enable_planes=enable_planes,
            plane_trigger=plane_trigger,
            plane_pad=plane_pad,
        )

        m = inp.n_active
        n = inp.n_cells
        ds = float(inp.constants_vec[0])
        pad = float(inp.constants_vec[1])
        diam = float(inp.constants_vec[2])
        layer = float(inp.constants_vec[3])
        capsule_half_len = float(inp.constants_vec[4])
        capsule_radius = float(inp.constants_vec[5])
        anchor_clearance = float(inp.constants_vec[6])

        # 1. Piecewise-Legendre endpoint evaluation
        x0 = _eval_polyline_pos_cpu(
            inp.base0, inp.blocks0, inp.active_ids, tab.seg_idx, tab.weights
        )
        if inp.moving:
            assert inp.base1 is not None and inp.blocks1 is not None
            x1 = _eval_polyline_pos_cpu(
                inp.base1, inp.blocks1, inp.active_ids, tab.seg_idx, tab.weights
            )
        else:
            x1 = x0

        # 2. Capsule & foreign-anchor margins at both interval faces
        cover = 0.5 * ds + inp.speed_cover + pad  # [M, N+1]
        cap_end = [math.inf, math.inf]
        anc_end = [math.inf, math.inf]
        faces = (x0, x1) if inp.moving else (x0,)
        for t_idx, xf in enumerate(faces):
            axial = np.maximum(0.0, np.abs(xf[:, :, 0]) - capsule_half_len)
            d_cap = (
                np.sqrt(axial * axial + xf[:, :, 1] * xf[:, :, 1] + xf[:, :, 2] * xf[:, :, 2])
                - capsule_radius
                - 0.5 * diam
                - cover
            )
            cap_end[t_idx] = float(np.min(d_cap))
            if m > 1:
                f_min = math.inf
                for i in range(m):
                    xi = xf[i]
                    ci = cover[i]
                    for l_idx in range(m):
                        if l_idx == i:
                            continue
                        dv = xi - inp.anchors[l_idx]
                        d_anc = np.sqrt(
                            dv[:, 0] * dv[:, 0] + dv[:, 1] * dv[:, 1] + dv[:, 2] * dv[:, 2]
                        ) - ci
                        v_min = float(np.min(d_anc))
                        if v_min < f_min:
                            f_min = v_min
                anc_end[t_idx] = f_min
        if not inp.moving:
            cap_end[1] = cap_end[0]
            anc_end[1] = anc_end[0]
        if m > 1:
            anc_end[0] -= anchor_clearance + diam
            anc_end[1] -= anchor_clearance + diam
        if cap_end[0] <= 0.0 or anc_end[0] <= 0.0:
            capsule_margin = max(cap_end[0], cap_end[1])
            anchor_margin = max(anc_end[0], anc_end[1])
        else:
            capsule_margin = cap_end[0]
            anchor_margin = anc_end[0]

        # 3. Cell midpoints, bounding radii, and 16-cell AABBs
        cell_c = 0.5 * (x0[:, :-1, :] + x0[:, 1:, :])  # [M, N, 3]
        cell_r = (
            0.5 * ds
            + inp.speed_cover[:, 1:]
            + inp.curvature_bound[:, None] * (ds * ds) * 0.125
            + pad
        )  # [M, N]
        wire_max_r = np.max(cell_r, axis=1)  # [M]

        n_blk = (n + _AABB_BLK - 1) // _AABB_BLK
        pad_n = n_blk * _AABB_BLK - n
        lo_cells = cell_c - cell_r[:, :, None]
        hi_cells = cell_c + cell_r[:, :, None]
        if pad_n > 0:
            lo_pad = np.full((m, pad_n, 3), math.inf, dtype=np.float64)
            hi_pad = np.full((m, pad_n, 3), -math.inf, dtype=np.float64)
            lo_cells = np.concatenate((lo_cells, lo_pad), axis=1)
            hi_cells = np.concatenate((hi_cells, hi_pad), axis=1)
        blk_lo = np.min(lo_cells.reshape(m, n_blk, _AABB_BLK, 3), axis=2)  # [M, n_blk, 3]
        blk_hi = np.max(hi_cells.reshape(m, n_blk, _AABB_BLK, 3), axis=2)  # [M, n_blk, 3]

        # 4. Broad-phase across all canonical (u, v) pairs with optional capacity guard
        cutoff = diam + layer
        lim = cutoff + _EXTRA_BOX
        ba_idx = np.arange(n_blk, dtype=np.int64)
        ba_begin = ba_idx * _AABB_BLK
        bb_end = np.minimum(n, (ba_idx + 1) * _AABB_BLK)
        same_blk_mask = (ba_idx[None, :] >= ba_idx[:, None]) & (
            (bb_end[None, :] - ba_begin[:, None]) * ds > _SELF_ARC_EXCLUSION
        )

        pair_blocks: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        total_bp = 0
        for u in range(m):
            for v in range(u + 1):
                if (
                    u == v
                    and cutoff + wire_max_r[u] + wire_max_r[v] < _SELF_PRUNE_RADIUS
                    and inp.bend_bound[u] < _SELF_PRUNE_BEND
                ):
                    empty_idx = np.empty(0, dtype=np.int64)
                    pair_blocks.append((u, v, empty_idx, empty_idx))
                    continue
                lo_u, hi_u = blk_lo[u], blk_hi[u]
                lo_v, hi_v = blk_lo[v], blk_hi[v]
                ov = (
                    (lo_u[:, None, 0] - hi_v[None, :, 0] <= lim)
                    & (lo_v[None, :, 0] - hi_u[:, None, 0] <= lim)
                    & (lo_u[:, None, 1] - hi_v[None, :, 1] <= lim)
                    & (lo_v[None, :, 1] - hi_u[:, None, 1] <= lim)
                    & (lo_u[:, None, 2] - hi_v[None, :, 2] <= lim)
                    & (lo_v[None, :, 2] - hi_u[:, None, 2] <= lim)
                )
                if u == v:
                    ov &= same_blk_mask
                ba_arr, bb_arr = np.nonzero(ov)
                total_bp += int(ba_arr.size)
                pair_blocks.append((u, v, ba_arr, bb_arr))

        if self._max_block_pairs is not None and total_bp > self._max_block_pairs:
            raise SweptClearanceError(
                f"SweptPolylineClearanceCpu broad-phase overflow (-4): "
                f"{decode_swept_clearance_error(-4)} "
                f"(needed {total_bp} > max_block_pairs={self._max_block_pairs})",
                code=-4,
            )

        # 5. Narrow-phase 8-corner swept projection in canonical (u, v) order
        h_lo = layer
        h_hi = math.inf
        h_spd = 0.0
        h_pw = layer
        leaf_pairs = 0
        evaluated_boxes = 0
        plane_retried = 0
        plane_layer_boxes = 0

        if total_bp > 0:
            for u, v, ba_arr, bb_arr in pair_blocks:
                pair_lo = layer
                pair_hi = math.inf
                pair_spd = 0.0
                pair_pw = layer
                pair_leaves = 0
                pair_calls = 0
                pair_retried = 0
                pair_layer = 0

                if ba_arr.size > 0:
                    same = u == v
                    i_vals = ba_arr[:, None, None] * _AABB_BLK + _TILE_OFF[None, :, None]
                    j_vals = bb_arr[:, None, None] * _AABB_BLK + _TILE_OFF[None, None, :]
                    valid = (i_vals < n) & (j_vals < n)
                    if same:
                        valid &= (j_vals > i_vals) & (
                            (j_vals - i_vals + 1) * ds > _SELF_ARC_EXCLUSION
                        )
                    pair_leaves = int(np.count_nonzero(valid))
                    if pair_leaves > 0:
                        bp_idx, ti, tj = np.nonzero(valid)
                        ii = ba_arr[bp_idx] * _AABB_BLK + ti
                        jj = bb_arr[bp_idx] * _AABB_BLK + tj
                        dcv = cell_c[u, ii] - cell_c[v, jj]
                        dc = np.sqrt(
                            dcv[:, 0] * dcv[:, 0]
                            + dcv[:, 1] * dcv[:, 1]
                            + dcv[:, 2] * dcv[:, 2]
                        )
                        rsum = cell_r[u, ii] + cell_r[v, jj] + cutoff
                        cand = dc <= rsum
                        pair_calls = int(np.count_nonzero(cand))
                        if pair_calls > 0:
                            ic = ii[cand]
                            jc = jj[cand]
                            pts = np.empty((pair_calls, 8, 3), dtype=np.float64)
                            pts[:, 0] = x0[u, ic] - x0[v, jc]
                            pts[:, 1] = x0[u, ic] - x0[v, jc + 1]
                            pts[:, 2] = x0[u, ic + 1] - x0[v, jc]
                            pts[:, 3] = x0[u, ic + 1] - x0[v, jc + 1]
                            pts[:, 4] = x1[u, ic] - x1[v, jc]
                            pts[:, 5] = x1[u, ic] - x1[v, jc + 1]
                            pts[:, 6] = x1[u, ic + 1] - x1[v, jc]
                            pts[:, 7] = x1[u, ic + 1] - x1[v, jc + 1]

                            nx = np.zeros(pair_calls, dtype=np.float64)
                            ny = np.zeros(pair_calls, dtype=np.float64)
                            nz = np.zeros(pair_calls, dtype=np.float64)
                            for q_idx in range(8):
                                nx += pts[:, q_idx, 0] * 0.125
                                ny += pts[:, q_idx, 1] * 0.125
                                nz += pts[:, q_idx, 2] * 0.125
                            n_len = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1.0e-100)
                            nx /= n_len
                            ny /= n_len
                            nz /= n_len

                            proj_all = (
                                pts[:, :, 0] * nx[:, None]
                                + pts[:, :, 1] * ny[:, None]
                                + pts[:, :, 2] * nz[:, None]
                            )
                            proj = np.min(proj_all, axis=1)

                            sq_all = (
                                pts[:, :, 0] * pts[:, :, 0]
                                + pts[:, :, 1] * pts[:, :, 1]
                                + pts[:, :, 2] * pts[:, :, 2]
                            )
                            hi2 = np.min(sq_all, axis=1)

                            dt_pts = pts[:, 4:8, :] - pts[:, 0:4, :]
                            rate2 = np.max(
                                dt_pts[:, :, 0] * dt_pts[:, :, 0]
                                + dt_pts[:, :, 1] * dt_pts[:, :, 1]
                                + dt_pts[:, :, 2] * dt_pts[:, :, 2],
                                axis=1,
                            )

                            arc = (inp.curvature_bound[u] + inp.curvature_bound[v]) * (ds * ds)
                            acc_sum = inp.accel_bound[u, ic + 1] + inp.accel_bound[v, jc + 1]
                            h_vals = proj - (arc + acc_sum) * 0.125 - diam - 2.0 * pad

                            pair_lo = min(layer, float(np.min(h_vals)))
                            pair_hi = float(np.min(np.sqrt(hi2) - diam))
                            if not same:
                                in_layer = h_vals < layer
                                if bool(np.any(in_layer)):
                                    spd_vals = (
                                        np.sqrt(rate2[in_layer])
                                        + arc * 0.25
                                        + acc_sum[in_layer] * 0.5
                                        + 4.0 * pad
                                    )
                                    pair_spd = float(np.max(spd_vals))

                            if inp.enable_planes:
                                pair_layer = int(np.count_nonzero(h_vals < layer))
                                retry_mask = h_vals <= inp.plane_trigger
                                pair_retried = int(np.count_nonzero(retry_mask))
                                q_wire = h_vals.copy()
                                if pair_retried > 0:
                                    supp = _support_8corners_batch_cpu(pts[retry_mask])
                                    alt = (
                                        supp
                                        - inp.plane_pad
                                        - (proj[retry_mask] - h_vals[retry_mask])
                                    )
                                    q_wire[retry_mask] = np.maximum(h_vals[retry_mask], alt)
                                pair_pw = min(layer, float(np.min(q_wire)))

                h_lo = min(h_lo, pair_lo)
                h_hi = min(h_hi, pair_hi)
                h_spd = max(h_spd, pair_spd)
                h_pw = min(h_pw, pair_pw)
                leaf_pairs += pair_leaves
                evaluated_boxes += pair_calls
                plane_retried += pair_retried
                plane_layer_boxes += pair_layer
                if (not inp.enable_planes) and h_lo <= 0.0:
                    break

        return SweptClearanceResult(
            capsule_margin=float(capsule_margin),
            anchor_margin=float(anchor_margin),
            wire_lower=float(h_lo),
            wire_upper=float(h_hi),
            max_relative_speed=float(h_spd),
            leaf_pairs=int(leaf_pairs),
            evaluated_boxes=int(evaluated_boxes),
            plane_wire_lower=float(h_pw) if inp.enable_planes else None,
            plane_retried=int(plane_retried) if inp.enable_planes else 0,
            plane_layer_boxes=int(plane_layer_boxes) if inp.enable_planes else 0,
        )


# ---------------------------------------------------------------------------
# Content-Addressed NVCC Compilation Cache & GPU ctypes Driver
# ---------------------------------------------------------------------------

_DLL_CACHE_LOCK = threading.Lock()
_DLL_CACHE: dict[tuple[str, bool, str], tuple[ct.CDLL, Path, PtxasDiagnostics | None]] = {}


def _as_double_ptr(arr: np.ndarray | None):
    if arr is None:
        return ct.POINTER(ct.c_double)()
    return arr.ctypes.data_as(ct.POINTER(ct.c_double))


def _as_int32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ct.POINTER(ct.c_int))


def _as_uint64_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ct.POINTER(ct.c_ulonglong))


def _bind_sc_cdll(so_path: Path) -> ct.CDLL:
    dll = ct.CDLL(str(so_path))
    dp = ct.POINTER(ct.c_double)
    ip = ct.POINTER(ct.c_int)
    up = ct.POINTER(ct.c_ulonglong)
    vp = ct.c_void_p
    vpp = ct.POINTER(ct.c_void_p)

    dll.cells_sc_create.argtypes = [ct.c_int, ct.c_int, vpp]
    dll.cells_sc_create.restype = ct.c_int

    dll.cells_sc_destroy.argtypes = [vp]
    dll.cells_sc_destroy.restype = None

    dll.cells_sc_table_upload.argtypes = [vp, ct.c_int, ct.c_int, ip, dp, vpp]
    dll.cells_sc_table_upload.restype = ct.c_int

    dll.cells_sc_table_destroy.argtypes = [vp, vp]
    dll.cells_sc_table_destroy.restype = None

    dll.cells_sc_evaluate_swept.argtypes = [
        vp,          # handle
        vp,          # table_handle
        ct.c_int,    # n_wires
        ct.c_int,    # n_active
        ip,          # h_active_ids
        ct.c_int,    # moving
        ct.c_int,    # n_segs
        ct.c_int,    # degree
        ct.c_int,    # d_cols
        dp,          # h_base0
        dp,          # h_blocks0
        dp,          # h_base1
        dp,          # h_blocks1
        dp,          # h_anchors
        dp,          # h_speed_cover
        dp,          # h_accel_bound
        dp,          # h_bend_bound
        dp,          # h_curvature_bound
        dp,          # constants
        ct.c_int,    # enable_planes
        ct.c_double, # plane_trigger
        ct.c_double, # plane_pad
        dp,          # out_scalars[6]
        up,          # out_counts[4]
    ]
    dll.cells_sc_evaluate_swept.restype = ct.c_int
    return dll


def compile_swept_clearance_library(
    *,
    arch: str | None = None,
    fmad: bool = False,
    cache_dir: Path | None = None,
    toolchain: CudaToolchain | None = None,
) -> tuple[Path, PtxasDiagnostics | None]:
    """Compile (or reuse cached) FP64 shared library for ``swept_clearance.cu``.

    Defaults to ``fmad=False`` (pedantic IEEE-754 math with ``-ffp-contract=off``
    and ``-Wall -Wextra -Werror`` on host code) with content-addressed caching
    under ``default_cache_dir()`` and atomic rename into place.
    """
    tc = find_toolchain(arch=arch) if toolchain is None else toolchain
    src_bytes = _SC_KERNEL_SOURCE.read_bytes()
    h = hashlib.sha256()
    h.update(src_bytes)
    h.update(f"|arch={tc.arch}|fmad={int(bool(fmad))}|nvcc={tc.nvcc_version}".encode())
    build_id = h.hexdigest()[:24]

    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    build_dir = root / "swept_clearance" / f"sc_{build_id}"
    out_so = build_dir / "libcells_swept_clearance.so"
    ptxas_log = build_dir / "ptxas.log"

    if out_so.is_file():
        diag = (
            parse_ptxas_log(ptxas_log.read_text(encoding="utf-8"))
            if ptxas_log.is_file()
            else None
        )
        return out_so, diag

    build_dir.mkdir(parents=True, exist_ok=True)
    tmp_so = build_dir / f".tmp.{os.getpid()}.{threading.get_ident()}.so"
    try:
        _, diag = tc.compile_shared(
            _SC_KERNEL_SOURCE,
            tmp_so,
            include_dirs=(KERNELS_DIR,),
            fmad=bool(fmad),
            extra_flags=("-Xcompiler", "-Werror"),
        )
        os.replace(tmp_so, out_so)
        return out_so, diag
    finally:
        if tmp_so.exists():
            try:
                tmp_so.unlink()
            except OSError:
                pass


def _load_sc_dll(
    *,
    arch: str | None = None,
    fmad: bool = False,
    cache_dir: Path | None = None,
    toolchain: CudaToolchain | None = None,
) -> tuple[ct.CDLL, Path, PtxasDiagnostics | None]:
    tc = find_toolchain(arch=arch) if toolchain is None else toolchain
    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    cache_key = (
        tc.arch,
        bool(fmad),
        f"{tc.nvcc_version}|{root.resolve()}",
    )
    with _DLL_CACHE_LOCK:
        cached = _DLL_CACHE.get(cache_key)
        if cached is not None and cached[1].is_file():
            return cached
        so_path, diag = compile_swept_clearance_library(
            arch=tc.arch,
            fmad=fmad,
            cache_dir=root,
            toolchain=tc,
        )
        dll = _bind_sc_cdll(so_path)
        entry = (dll, so_path, diag)
        _DLL_CACHE[cache_key] = entry
        return entry


class SweptPolylineClearanceGpu:
    """Persistent GPU evaluator for piecewise-Legendre swept polyline clearance."""

    def __init__(
        self,
        *,
        device_id: int = 0,
        max_block_pairs: int = DEFAULT_MAX_BLOCK_PAIRS,
        fmad: bool = False,
        arch: str | None = None,
        cache_dir: Path | None = None,
        toolchain: CudaToolchain | None = None,
    ) -> None:
        if not (_is_strict_int(device_id) and int(device_id) >= 0):
            raise ValueError(f"device_id must be a strict int >= 0, got {device_id!r}")
        if not (_is_strict_int(max_block_pairs) and 1 <= int(max_block_pairs) <= _INT32_MAX):
            raise ValueError(
                f"max_block_pairs must be a strict int in [1, {_INT32_MAX}], "
                f"got {max_block_pairs!r}"
            )
        self._device_id = int(device_id)
        self._max_block_pairs = int(max_block_pairs)
        self._fmad = bool(fmad)
        self._handle: ct.c_void_p | None = None
        self._tables: dict[int, _GpuTable] = {}
        self._next_table_id = 1
        self._closed = False

        self._dll, self._lib_path, self._ptxas = _load_sc_dll(
            arch=arch,
            fmad=self._fmad,
            cache_dir=cache_dir,
            toolchain=toolchain,
        )

        handle = ct.c_void_p()
        rc = self._dll.cells_sc_create(
            self._device_id,
            self._max_block_pairs,
            ct.byref(handle),
        )
        if rc != 0 or not handle.value:
            raise SweptClearanceError(
                f"cells_sc_create failed ({rc}): {decode_swept_clearance_error(rc)}",
                code=int(rc),
            )
        self._handle = handle
        self._out_scalars = np.empty(6, dtype=np.float64)
        self._out_counts = np.empty(4, dtype=np.uint64)

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def max_block_pairs(self) -> int:
        return self._max_block_pairs

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def library_path(self) -> Path:
        return self._lib_path

    @property
    def ptxas_diagnostics(self) -> PtxasDiagnostics | None:
        return self._ptxas

    def _ensure_open(self) -> ct.c_void_p:
        if self._closed or self._handle is None:
            raise SweptClearanceError("SweptPolylineClearanceGpu is closed")
        return self._handle

    def __enter__(self) -> SweptPolylineClearanceGpu:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Idempotently release all uploaded tables and GPU workspace buffers."""
        if not self._closed:
            if self._handle is not None:
                for tab in self._tables.values():
                    if tab.handle.value:
                        self._dll.cells_sc_table_destroy(self._handle, tab.handle)
                self._tables.clear()
                self._dll.cells_sc_destroy(self._handle)
                self._handle = None
            else:
                self._tables.clear()
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def upload_interpolation_table(self, seg_idx: np.ndarray, weights: np.ndarray) -> int:
        """Upload a piecewise-Legendre endpoint table to GPU and return ``table_id``."""
        handle = self._ensure_open()
        seg_c, w_c, meta = _validate_interpolation_table(seg_idx, weights)
        tab_handle = ct.c_void_p()
        rc = self._dll.cells_sc_table_upload(
            handle,
            meta.n_pts,
            meta.degree,
            _as_int32_ptr(seg_c),
            _as_double_ptr(w_c),
            ct.byref(tab_handle),
        )
        if rc != 0 or not tab_handle.value:
            raise SweptClearanceError(
                f"cells_sc_table_upload failed ({rc}): {decode_swept_clearance_error(rc)}",
                code=int(rc),
            )
        table_id = self._next_table_id
        self._next_table_id += 1
        self._tables[table_id] = _GpuTable(meta=meta, handle=tab_handle)
        return table_id

    def evaluate_swept(
        self,
        table_id: int,
        base0: np.ndarray,
        blocks0: np.ndarray,
        base1: np.ndarray | None,
        blocks1: np.ndarray | None,
        *,
        active_ids: np.ndarray,
        anchors: np.ndarray,
        speed_cover: np.ndarray,
        accel_bound: np.ndarray,
        bend_bound: np.ndarray,
        curvature_bound: np.ndarray,
        constants: Mapping[str, float],
        enable_planes: bool = False,
        plane_trigger: float = 0.0,
        plane_pad: float = 0.0,
    ) -> SweptClearanceResult:
        """Evaluate swept polyline clearance on GPU with fail-closed overflow guard."""
        handle = self._ensure_open()
        if not _is_strict_int(table_id) or int(table_id) not in self._tables:
            raise ValueError(f"Unknown or invalid table_id={table_id!r}")
        tab = self._tables[int(table_id)]

        inp = _validate_swept_inputs(
            tab.meta,
            base0,
            blocks0,
            base1,
            blocks1,
            active_ids=active_ids,
            anchors=anchors,
            speed_cover=speed_cover,
            accel_bound=accel_bound,
            bend_bound=bend_bound,
            curvature_bound=curvature_bound,
            constants=constants,
            enable_planes=enable_planes,
            plane_trigger=plane_trigger,
            plane_pad=plane_pad,
        )

        rc = self._dll.cells_sc_evaluate_swept(
            handle,
            tab.handle,
            inp.n_wires,
            inp.n_active,
            _as_int32_ptr(inp.active_ids),
            1 if inp.moving else 0,
            inp.n_segs,
            inp.degree,
            inp.d_cols,
            _as_double_ptr(inp.base0),
            _as_double_ptr(inp.blocks0),
            _as_double_ptr(inp.base1),
            _as_double_ptr(inp.blocks1),
            _as_double_ptr(inp.anchors),
            _as_double_ptr(inp.speed_cover),
            _as_double_ptr(inp.accel_bound),
            _as_double_ptr(inp.bend_bound),
            _as_double_ptr(inp.curvature_bound),
            _as_double_ptr(inp.constants_vec),
            1 if inp.enable_planes else 0,
            float(inp.plane_trigger),
            float(inp.plane_pad),
            _as_double_ptr(self._out_scalars),
            _as_uint64_ptr(self._out_counts),
        )
        if rc != 0:
            raise SweptClearanceError(
                f"cells_sc_evaluate_swept failed ({rc}): {decode_swept_clearance_error(rc)}",
                code=int(rc),
            )

        return SweptClearanceResult(
            capsule_margin=float(self._out_scalars[0]),
            anchor_margin=float(self._out_scalars[1]),
            wire_lower=float(self._out_scalars[2]),
            wire_upper=float(self._out_scalars[3]),
            max_relative_speed=float(self._out_scalars[4]),
            leaf_pairs=int(self._out_counts[0]),
            evaluated_boxes=int(self._out_counts[1]),
            plane_wire_lower=float(self._out_scalars[5]) if inp.enable_planes else None,
            plane_retried=int(self._out_counts[2]) if inp.enable_planes else 0,
            plane_layer_boxes=int(self._out_counts[3]) if inp.enable_planes else 0,
        )


__all__ = [
    "DEFAULT_MAX_BLOCK_PAIRS",
    "REQUIRED_CONSTANT_KEYS",
    "SWEPT_CLEARANCE_ERROR_MESSAGES",
    "SweptClearanceError",
    "SweptClearanceResult",
    "SweptPolylineClearanceCpu",
    "SweptPolylineClearanceGpu",
    "compile_swept_clearance_library",
    "decode_swept_clearance_error",
    "eval_piecewise_legendre_cpu",
    "support_8corners_cpu",
]
