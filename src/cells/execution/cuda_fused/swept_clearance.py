"""General-purpose FP64 CUDA & CPU swept polyline clearance evaluator.

Certifies continuous non-intersection margins for ``M >= 1`` moving 3D
piecewise-Legendre polylines over a static configuration or swept ``[0, 1]``
time interval:

- **Piecewise-Legendre endpoint evaluation:** Evaluates ``M * (N + 1)`` 3D
  polyline endpoints directly from segment base offsets, Legendre-basis blocks,
  and pre-uploaded interpolation tables ``(seg_idx, weights)``.
- **Capsule & foreign-anchor exclusions:** Computes signed minimum clearance to
  an x-aligned body capsule ``(|x| <= capsule_half_len, radius=capsule_radius)``
  and to foreign polyline anchors (excluding each polyline's own anchor) using
  conservative directed IEEE-754 rounding (upward-rounded covers/costs,
  downward-rounded axial clamping, downward-rounded Euclidean norms, and
  downward-rounded margin subtraction), applying two-face interval recovery when
  the ``t = 0`` bound is non-positive.
- **16-cell AABB broad-phase (fail-closed overflow):** Groups every polyline's
  ``N`` cells into 16-cell bounding blocks enclosing all four swept cell
  endpoints plus both-endpoint ``speed_cover`` and ``0.125 * accel_bound``
  motion slack, curvature chord deviation ``0.125 * curvature_bound * ds^2``,
  and ``pad``; prunes disjoint block pairs and fails closed with dedicated
  status code ``-4`` (``SweptClearanceError``) if the broad-phase block-pair
  buffer overflows.
- **Exact 8-corner swept narrow-phase & canonical ``(i, j)`` reduction:**
  Projects all 8 swept difference corners onto their normalized centroid vector,
  deducts conservative spatial curvature and both-endpoint temporal acceleration
  slack ``0.125 * ((curv[u] + curv[v]) * ds^2 + max(acc[u, i], acc[u, i+1]) +
  max(acc[v, j], acc[v, j+1])) + diam + 2 * pad``, reduces candidate tiles into
  per-wire-pair slots ``wp = i*(i+1)//2 + j`` (``0 <= j <= i < M``), and
  accumulates in canonical order with early stop when
  ``not enable_planes and wire_lower <= 0.0``.
- **Optional 92-direction convex-hull separating-plane audit:** Retries boxes
  with ``h <= plane_trigger`` over all 8 vertices, ``C(8, 2) = 28`` edge
  closest points, and ``C(8, 3) = 56`` two-sided face normals using the
  downward-rounded unit scale ``(1 - 64 * DBL_EPS) / norm`` and certified
  IEEE-754 dot-product, cost, and subtraction rounding bounds.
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
from typing import Any, Literal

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
_DBL_MIN = float(np.finfo(np.float64).tiny)
_DBL_MAX = float(np.finfo(np.float64).max)
_UNIT_SCALE = 1.0 - 64.0 * _DBL_EPS
_DOT_ERR_REL = 8.0 * _DBL_EPS
_DOT_ERR_ABS = 8.0 * _DBL_MIN
_UPPER_NORM_SCALE = 1.0 + 8.0 * _DBL_EPS
_DOWN_NORM_SCALE = 1.0 - 8.0 * _DBL_EPS
_DOWN_NORM_OVERFLOW_LO = math.nextafter(_DBL_MAX * _DOWN_NORM_SCALE, -math.inf)
_EXTRA_BOX = 1.0e-10
_SELF_PRUNE_RADIUS = 0.20
_SELF_PRUNE_BEND = 0.75
_SELF_ARC_EXCLUSION = 0.25
_AABB_BLK = 16
_INT32_MAX = 2_147_483_647

DEFAULT_MAX_BLOCK_PAIRS = 524_288

VALID_PER_WIRE_LAYOUTS: tuple[str, ...] = ("active", "wire")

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
    -5: (
        "Invalid clearance constant "
        "(layer must be > 0; constants and padding must be finite and >= 0)"
    ),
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
    layout: Literal["active", "wire"],
) -> np.ndarray:
    n_active = int(active_ids.shape[0])
    expected_first = n_active if layout == "active" else n_wires
    expected_shape = (expected_first, *expected_tail)
    if arr.shape != expected_shape:
        raise ValueError(
            f"{label} must have shape {expected_shape} for per_wire_layout={layout!r}, "
            f"got {arr.shape}"
        )
    if layout == "wire":
        return np.ascontiguousarray(arr[active_ids], dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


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
    if not (vals[3] > 0.0):
        raise ValueError(f"constants['layer'] must be strictly positive (> 0), got {vals[3]!r}")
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
    per_wire_layout: Literal["active", "wire"],
) -> _ValidatedSweptInputs:
    if not isinstance(per_wire_layout, str) or per_wire_layout not in VALID_PER_WIRE_LAYOUTS:
        raise ValueError(
            f"per_wire_layout must be one of {VALID_PER_WIRE_LAYOUTS}, got {per_wire_layout!r}"
        )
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

    anc_act = _select_active_rows(anc_raw, act_c, n_wires, (3,), "anchors", per_wire_layout)
    sp_act = _select_active_rows(sp_raw, act_c, n_wires, (n_pts,), "speed_cover", per_wire_layout)
    acc_act = _select_active_rows(
        acc_raw, act_c, n_wires, (n_pts,), "accel_bound", per_wire_layout
    )
    bend_act = _select_active_rows(bend_raw, act_c, n_wires, (), "bend_bound", per_wire_layout)
    curv_act = _select_active_rows(
        curv_raw, act_c, n_wires, (), "curvature_bound", per_wire_layout
    )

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


def _add_up_nonneg_scalar(a: float, b: float) -> float:
    """Conservative upward-rounded addition for non-negative scalars (exact on 0.0)."""
    if math.isnan(a) or math.isnan(b):
        return math.inf
    if a == 0.0:
        return b
    if b == 0.0:
        return a
    s = a + b
    return math.nextafter(s, math.inf) if math.isfinite(s) else math.inf


def _mul_up_nonneg_scalar(a: float, b: float) -> float:
    """Conservative upward-rounded multiplication for non-negative scalars (exact on 0.0)."""
    if math.isnan(a) or math.isnan(b):
        return math.inf
    if a == 0.0 or b == 0.0:
        return 0.0
    p = a * b
    return math.nextafter(p, math.inf) if math.isfinite(p) else math.inf


def _add_up_nonneg_arr(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Vectorized upward-rounded addition for non-negative operands (exact on 0.0)."""
    with np.errstate(over="ignore", invalid="ignore"):
        aa, bb = np.broadcast_arrays(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        s = aa + bb
        fin_s = np.isfinite(s)
        bumped = np.where(fin_s, np.nextafter(np.where(fin_s, s, 0.0), math.inf), math.inf)
        out = np.where(bb == 0.0, aa, bumped)
        out = np.where(aa == 0.0, bb, out)
        return np.where(np.isnan(aa) | np.isnan(bb), math.inf, out)


def _mul_up_nonneg_arr(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Vectorized upward-rounded multiplication for non-negative operands (exact on 0.0)."""
    with np.errstate(over="ignore", invalid="ignore"):
        aa, bb = np.broadcast_arrays(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        p = aa * bb
        fin_p = np.isfinite(p)
        bumped = np.where(fin_p, np.nextafter(np.where(fin_p, p, 0.0), math.inf), math.inf)
        out = np.where((aa == 0.0) | (bb == 0.0), 0.0, bumped)
        return np.where(np.isnan(aa) | np.isnan(bb), math.inf, out)


def _sub_down_arr(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Vectorized downward-rounded subtraction (<= a - b in exact extended reals)."""
    with np.errstate(over="ignore", invalid="ignore"):
        aa, bb = np.broadcast_arrays(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        both_fin = np.isfinite(aa) & np.isfinite(bb)
        safe_a = np.where(both_fin, aa, 0.0)
        safe_b = np.where(both_fin, bb, 0.0)
        d = safe_a - safe_b
        fin_d = np.isfinite(d)
        fin_res = np.where(
            fin_d,
            np.nextafter(np.where(fin_d, d, 0.0), -math.inf),
            np.where(d > 0.0, _DBL_MAX, -math.inf),
        )
        fin_res = np.where(safe_a == safe_b, 0.0, fin_res)
        nonfin_res = np.where(
            (~np.isnan(aa)) & (~np.isnan(bb)) & (aa == math.inf) & (bb != math.inf),
            math.inf,
            -math.inf,
        )
        return np.where(both_fin, fin_res, nonfin_res)


def _sub_up_arr(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Vectorized upward-rounded subtraction (>= a - b in exact extended reals)."""
    with np.errstate(over="ignore", invalid="ignore"):
        aa, bb = np.broadcast_arrays(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        both_fin = np.isfinite(aa) & np.isfinite(bb)
        safe_a = np.where(both_fin, aa, 0.0)
        safe_b = np.where(both_fin, bb, 0.0)
        d = safe_a - safe_b
        fin_d = np.isfinite(d)
        fin_res = np.where(
            fin_d,
            np.nextafter(np.where(fin_d, d, 0.0), math.inf),
            np.where(d < 0.0, -_DBL_MAX, math.inf),
        )
        fin_res = np.where(safe_b == 0.0, safe_a, fin_res)
        fin_res = np.where(safe_a == 0.0, -safe_b, fin_res)
        fin_res = np.where(safe_a == safe_b, 0.0, fin_res)
        nonfin_res = np.where(
            (~np.isnan(aa)) & (~np.isnan(bb)) & (aa == -math.inf) & (bb != -math.inf),
            -math.inf,
            math.inf,
        )
        return np.where(both_fin, fin_res, nonfin_res)


def _add_up_signed_arr(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Vectorized upward-rounded addition (>= a + b in exact extended reals)."""
    with np.errstate(over="ignore", invalid="ignore"):
        aa, bb = np.broadcast_arrays(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        both_fin = np.isfinite(aa) & np.isfinite(bb)
        safe_a = np.where(both_fin, aa, 0.0)
        safe_b = np.where(both_fin, bb, 0.0)
        s = safe_a + safe_b
        fin_s = np.isfinite(s)
        fin_res = np.where(
            fin_s,
            np.nextafter(np.where(fin_s, s, 0.0), math.inf),
            np.where(s < 0.0, -_DBL_MAX, math.inf),
        )
        fin_res = np.where(safe_a == -safe_b, 0.0, fin_res)
        fin_res = np.where(safe_a == 0.0, safe_b, fin_res)
        fin_res = np.where(safe_b == 0.0, safe_a, fin_res)
        nonfin_res = np.where(
            (~np.isnan(aa))
            & (~np.isnan(bb))
            & (
                ((aa == -math.inf) & (bb != math.inf))
                | ((bb == -math.inf) & (aa != math.inf))
            ),
            -math.inf,
            math.inf,
        )
        return np.where(both_fin, fin_res, nonfin_res)


def _max_up_arr(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """NaN-safe conservative maximum (returns +inf if either operand is NaN)."""
    aa, bb = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )
    return np.where(np.isnan(aa) | np.isnan(bb), math.inf, np.maximum(aa, bb))


def _norm3_safe_cpu(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Overflow- and underflow-safe Euclidean norm matching CUDA ``norm3_safe``."""
    with np.errstate(over="ignore", invalid="ignore"):
        m = np.maximum(np.abs(x), np.maximum(np.abs(y), np.abs(z)))
        finite_pos = np.isfinite(m) & (m > 0.0)
        need_scale = finite_pos & ((m > 1.0e100) | (m < 1.0e-100))
        fast_mask = finite_pos & (~need_scale)

        out = np.where(np.isfinite(m), 0.0, math.inf)
        if bool(np.any(fast_mask)):
            xf = np.where(fast_mask, x, 0.0)
            yf = np.where(fast_mask, y, 0.0)
            zf = np.where(fast_mask, z, 0.0)
            out = np.where(fast_mask, np.sqrt((xf * xf + yf * yf) + zf * zf), out)
        if bool(np.any(need_scale)):
            safe_m = np.where(need_scale, m, 1.0)
            sx = np.where(need_scale, x, 0.0) / safe_m
            sy = np.where(need_scale, y, 0.0) / safe_m
            sz = np.where(need_scale, z, 0.0) / safe_m
            out = np.where(need_scale, safe_m * np.sqrt((sx * sx + sy * sy) + sz * sz), out)
        return out


def _norm3_up_diff_cpu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unconditional upward bound on exact ||a - b||_2 matching CUDA ``norm3_up_diff``."""
    with np.errstate(over="ignore", invalid="ignore"):
        fin_in = np.all(np.isfinite(a), axis=-1) & np.all(np.isfinite(b), axis=-1)
        sa = np.where(fin_in[..., None], a, 0.0)
        sb = np.where(fin_in[..., None], b, 0.0)
        d = sa - sb
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        fin_d = fin_in & np.isfinite(dx) & np.isfinite(dy) & np.isfinite(dz)
        zero = fin_d & (dx == 0.0) & (dy == 0.0) & (dz == 0.0)
        n = _norm3_safe_cpu(
            np.where(fin_d, dx, 0.0),
            np.where(fin_d, dy, 0.0),
            np.where(fin_d, dz, 0.0),
        )
        up = _mul_up_nonneg_arr(n, _UPPER_NORM_SCALE)
        return np.where(fin_d, np.where(zero, 0.0, up), math.inf)


def _norm3_lo_finite_cpu(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Unconditional downward bound on exact ||(x, y, z)||_2 matching CUDA ``norm3_lo_finite``.

    Uses ``_DOWN_NORM_OVERFLOW_LO = nextafter(DBL_MAX * DOWN_NORM_SCALE, -inf)``
    whenever finite coordinates overflow ``_norm3_safe_cpu`` to ``+inf``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        fin_in = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        n = _norm3_safe_cpu(
            np.where(fin_in, x, 0.0),
            np.where(fin_in, y, 0.0),
            np.where(fin_in, z, 0.0),
        )
        fin_n = fin_in & np.isfinite(n)
        n_safe = np.where(fin_n, n, 0.0)
        lo_pos = np.maximum(0.0, np.nextafter(n_safe * _DOWN_NORM_SCALE, -math.inf))
        lo_fin = np.where(n_safe == 0.0, 0.0, lo_pos)
        return np.where(fin_in, np.where(fin_n, lo_fin, _DOWN_NORM_OVERFLOW_LO), -math.inf)


def _norm3_lo_diff_cpu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unconditional downward bound on exact ||a - b||_2 matching CUDA ``norm3_lo_diff``.

    Uses ``_DOWN_NORM_OVERFLOW_LO = nextafter(DBL_MAX * DOWN_NORM_SCALE, -inf)``
    whenever finite endpoint differences or ``_norm3_safe_cpu`` overflow to ``+inf``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        fin_in = np.all(np.isfinite(a), axis=-1) & np.all(np.isfinite(b), axis=-1)
        sa = np.where(fin_in[..., None], a, 0.0)
        sb = np.where(fin_in[..., None], b, 0.0)
        d = sa - sb
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        fin_d = fin_in & np.isfinite(dx) & np.isfinite(dy) & np.isfinite(dz)
        n = _norm3_safe_cpu(
            np.where(fin_d, dx, 0.0),
            np.where(fin_d, dy, 0.0),
            np.where(fin_d, dz, 0.0),
        )
        fin_n = fin_d & np.isfinite(n)
        n_safe = np.where(fin_n, n, 0.0)
        lo_pos = np.maximum(0.0, np.nextafter(n_safe * _DOWN_NORM_SCALE, -math.inf))
        lo_fin = np.where(n_safe == 0.0, 0.0, lo_pos)
        return np.where(fin_in, np.where(fin_n, lo_fin, _DOWN_NORM_OVERFLOW_LO), -math.inf)


def _two_diff_arr(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Knuth Error-Free Transformation TwoDiff matching CUDA ``two_diff``."""
    s = x - y
    bb = s - x
    e = (x - (s - bb)) - (y + bb)
    return s, e


def _abs_rel_motion_comp_cpu(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> np.ndarray:
    """Unconditional upward bound on exact |(a1 - a0) - (b1 - b0)| via Knuth TwoDiff."""
    with np.errstate(over="ignore", invalid="ignore"):
        fin_in = np.isfinite(a0) & np.isfinite(a1) & np.isfinite(b0) & np.isfinite(b1)
        sa0 = np.where(fin_in, a0, 0.0)
        sa1 = np.where(fin_in, a1, 0.0)
        sb0 = np.where(fin_in, b0, 0.0)
        sb1 = np.where(fin_in, b1, 0.0)
        da_hi, da_lo = _two_diff_arr(sa1, sa0)
        db_hi, db_lo = _two_diff_arr(sb1, sb0)
        fin1 = (
            fin_in
            & np.isfinite(da_hi)
            & np.isfinite(da_lo)
            & np.isfinite(db_hi)
            & np.isfinite(db_lo)
        )
        hi, e1 = _two_diff_arr(np.where(fin1, da_hi, 0.0), np.where(fin1, db_hi, 0.0))
        lo_s, lo_e = _two_diff_arr(np.where(fin1, da_lo, 0.0), np.where(fin1, db_lo, 0.0))
        fin2 = fin1 & np.isfinite(hi) & np.isfinite(e1) & np.isfinite(lo_s) & np.isfinite(lo_e)
        zero = fin2 & (hi == 0.0) & (e1 == 0.0) & (lo_s == 0.0) & (lo_e == 0.0)
        shi = np.where(fin2, hi, 0.0)
        se1 = np.where(fin2, e1, 0.0)
        slos = np.where(fin2, lo_s, 0.0)
        sloe = np.where(fin2, lo_e, 0.0)
        t = (sloe + slos) + se1
        val = shi + t
        fin3 = fin2 & np.isfinite(t) & np.isfinite(val)
        mag_sum = _add_up_nonneg_arr(
            _add_up_nonneg_arr(np.abs(shi), np.abs(se1)),
            _add_up_nonneg_arr(np.abs(slos), np.abs(sloe)),
        )
        err_k = _mul_up_nonneg_arr(4.0 * _DBL_EPS, mag_sum)
        bound = _add_up_nonneg_arr(np.abs(np.where(fin3, val, 0.0)), err_k)
        return np.where(fin3, np.where(zero, 0.0, bound), math.inf)


def _support_8corners_batch_cpu(pts: np.ndarray) -> np.ndarray:
    """Vectorized exact 92-direction convex-hull separating-plane support on CPU.

    Tests all 8 vertices, C(8, 2) = 28 edge closest points, and C(8, 3) = 56
    two-sided face normals using the downward-rounded unit normalization
    ``(1.0 - 64.0 * DBL_EPS) / norm`` and deducting an unconditional IEEE-754
    dot-product and endpoint-difference error bound ``8 * DBL_EPS * abs_sum +
    8 * DBL_MIN`` via downward-rounded subtraction. Edge vectors and face cross
    products are max-component rescaled before squaring/crossing, and any
    non-finite direction, dot product, or error bound is skipped cleanly so the
    result is always finite and >= 0 (never +inf or NaN).
    """
    n_boxes = pts.shape[0]
    best = np.zeros(n_boxes, dtype=np.float64)
    if n_boxes == 0:
        return best

    def _apply_dirs(dirs: np.ndarray, both: bool) -> None:
        nonlocal best
        dx = dirs[..., 0]
        dy = dirs[..., 1]
        dz = dirs[..., 2]
        m = np.maximum(np.abs(dx), np.maximum(np.abs(dy), np.abs(dz)))
        nz = np.isfinite(m) & (m > 0.0)
        safe_m = np.where(nz, m, 1.0)
        vx = np.where(nz, dx, 0.0) / safe_m
        vy = np.where(nz, dy, 0.0) / safe_m
        vz = np.where(nz, dz, 0.0) / safe_m
        norm = np.sqrt((vx * vx + vy * vy) + vz * vz)
        nz = nz & np.isfinite(norm) & (norm > 0.0)
        inv_len = np.where(nz, _UNIT_SCALE, 0.0) / np.where(nz, norm, 1.0)
        vx = vx * inv_len
        vy = vy * inv_len
        vz = vz * inv_len

        px = pts[:, None, :, 0] * vx[:, :, None]
        py = pts[:, None, :, 1] * vy[:, :, None]
        pz = pts[:, None, :, 2] * vz[:, :, None]
        dots = (px + py) + pz
        abs_sum = (np.abs(px) + np.abs(py)) + np.abs(pz)
        err = _DOT_ERR_REL * abs_sum + _DOT_ERR_ABS
        dir_ok = nz & np.all(np.isfinite(dots) & np.isfinite(err), axis=2)
        safe_d = np.where(dir_ok[:, :, None], dots, 0.0)
        safe_e = np.where(dir_ok[:, :, None], err, 0.0)
        d_lo = _sub_down_arr(safe_d, safe_e)
        lo = np.where(dir_ok, np.min(d_lo, axis=2), 0.0)
        best = np.maximum(best, np.max(lo, axis=1))
        if both:
            d_neg_lo = _sub_down_arr(-safe_d, safe_e)
            lo_neg = np.where(dir_ok, np.min(d_neg_lo, axis=2), 0.0)
            best = np.maximum(best, np.max(lo_neg, axis=1))

    with np.errstate(over="ignore", invalid="ignore"):
        # 1. 8 vertex directions (one-sided)
        _apply_dirs(pts, both=False)

        # 2. C(8, 2) = 28 edge closest-point directions (one-sided, max-component rescaled)
        pi_e = pts[:, _EDGE_I, :]
        pj_e = pts[:, _EDGE_J, :]
        u_e = pj_e - pi_e
        um_e = np.maximum(
            np.abs(u_e[..., 0]), np.maximum(np.abs(u_e[..., 1]), np.abs(u_e[..., 2]))
        )
        ok_u = np.isfinite(um_e) & (um_e > 0.0)
        safe_um = np.where(ok_u, um_e, 1.0)
        su = np.where(ok_u[..., None], u_e, 0.0) / safe_um[..., None]
        sden = (su[..., 0] * su[..., 0] + su[..., 1] * su[..., 1]) + su[..., 2] * su[..., 2]
        pdot = (
            pi_e[..., 0] * su[..., 0] + pi_e[..., 1] * su[..., 1]
        ) + pi_e[..., 2] * su[..., 2]
        ok_e = ok_u & np.isfinite(sden) & (sden > 0.0) & np.isfinite(pdot)
        t_raw = -(np.where(ok_e, pdot, 0.0) / safe_um) / np.where(ok_e, sden, 1.0)
        ok_e = ok_e & np.isfinite(t_raw)
        t_e = np.clip(np.where(ok_e, t_raw, 0.0), 0.0, 1.0)
        edge_dirs = np.where(ok_e[..., None], pi_e + t_e[..., None] * u_e, 0.0)
        _apply_dirs(edge_dirs, both=False)

        # 3. C(8, 3) = 56 face normal directions (two-sided, max-component rescaled)
        pi_f = pts[:, _FACE_I, :]
        u_f = pts[:, _FACE_J, :] - pi_f
        v_f = pts[:, _FACE_K, :] - pi_f
        um_f = np.maximum(
            np.abs(u_f[..., 0]), np.maximum(np.abs(u_f[..., 1]), np.abs(u_f[..., 2]))
        )
        vm_f = np.maximum(
            np.abs(v_f[..., 0]), np.maximum(np.abs(v_f[..., 1]), np.abs(v_f[..., 2]))
        )
        ok_f = np.isfinite(um_f) & (um_f > 0.0) & np.isfinite(vm_f) & (vm_f > 0.0)
        su_f = np.where(ok_f[..., None], u_f, 0.0) / np.where(ok_f, um_f, 1.0)[..., None]
        sv_f = np.where(ok_f[..., None], v_f, 0.0) / np.where(ok_f, vm_f, 1.0)[..., None]
        face_dirs = np.stack(
            (
                su_f[..., 1] * sv_f[..., 2] - su_f[..., 2] * sv_f[..., 1],
                su_f[..., 2] * sv_f[..., 0] - su_f[..., 0] * sv_f[..., 2],
                su_f[..., 0] * sv_f[..., 1] - su_f[..., 1] * sv_f[..., 0],
            ),
            axis=-1,
        )
        face_dirs = np.where(ok_f[..., None], face_dirs, 0.0)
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
        per_wire_layout: Literal["active", "wire"] = "active",
    ) -> SweptClearanceResult:
        """Evaluate swept polyline clearance on CPU matching GPU kernels identically.

        Args:
            table_id: Opaque ID returned by ``upload_interpolation_table``.
            base0, blocks0: Start-of-interval piecewise-Legendre curve coefficients
                for all ``W`` stored wires.
            base1, blocks1: End-of-interval curve coefficients (same shapes as
                ``base0``/``blocks0``), or both ``None`` for a static configuration.
            active_ids: 1D unique wire indices of length ``M >= 1`` in ``[0, W)``.
            anchors: Per-wire 3D anchor coordinates (shape ``(M, 3)`` or
                ``(W, 3)``, length units). Each wire excludes its own anchor
                when computing foreign-anchor clearance.
            speed_cover: Per-vertex non-negative upper bound on endpoint
                displacement speed over the normalized ``t in [0, 1]`` time
                interval (shape ``(M, N+1)`` or ``(W, N+1)``, units of length
                per unit normalized time, i.e., ``dt * sup ||dr/dt||``). Applied
                per vertex in capsule/foreign-anchor covers (``0.5 * ds +
                speed_cover + pad``) and via ``max(speed_cover[u, i],
                speed_cover[u, i+1])`` in cell broad-phase bounding radii.
            accel_bound: Per-vertex non-negative upper bound on endpoint
                temporal second derivative over the normalized ``t in [0, 1]``
                time interval (shape ``(M, N+1)`` or ``(W, N+1)``, units of
                length per unit normalized time squared, i.e.,
                ``dt^2 * sup ||d^2 r/dt^2||``). For every cell ``(u, i)``
                spanning vertices ``(i, i+1)``, both endpoints contribute via
                ``acc_u = max(accel_bound[u, i], accel_bound[u, i+1])`` to
                broad-phase cell radii (``0.125 * acc_u``), narrow-phase and
                separating-plane clearance slack (``0.125 * (acc_u + acc_v)``),
                and active-layer ``max_relative_speed`` (``0.5 * (acc_u +
                acc_v)``).
            bend_bound: Per-wire non-negative upper bound on total tangent
                turning angle (shape ``(M,)`` or ``(W,)``, radians) used only
                for self-pair (``u == v``) broad-phase pruning.
            curvature_bound: Per-wire non-negative upper bound on spatial
                second derivative ``sup_{s, t} ||d^2 r/ds^2||`` (shape ``(M,)``
                or ``(W,)``, units ``1 / length``). Bounds per-cell chord-to-
                curve deviation by ``0.125 * curvature_bound[u] * ds^2`` in
                broad-phase radii and narrow-phase/plane slack, and by
                ``0.25 * (curvature_bound[u] + curvature_bound[v]) * ds^2`` in
                active-layer ``max_relative_speed``.
            constants: Mapping with exact keys ``ds``, ``pad``, ``diameter``,
                ``layer`` (strictly ``> 0.0``), ``capsule_half_len``,
                ``capsule_radius``, and ``anchor_clearance`` (all finite and
                ``>= 0.0``). Self-pair (``u == v``) broad/narrow-phase pruning
                uses ``SELF_PRUNE_RADIUS = 0.20``, ``SELF_PRUNE_BEND = 0.75``,
                and ``SELF_ARC_EXCLUSION = 0.25``.
            enable_planes: If ``True``, run the 92-direction convex-hull
                separating-plane audit on boxes with ``h <= plane_trigger`` and
                disable canonical early-stop.
            plane_trigger: Threshold ``h <= plane_trigger`` triggering plane audit.
            plane_pad: Non-negative safety margin subtracted from plane support.
            per_wire_layout: Explicit indexing layout for the five per-wire inputs
                (``anchors``, ``speed_cover``, ``accel_bound``, ``bend_bound``,
                ``curvature_bound``):
                - ``"active"`` (default): leading axis must equal ``M = len(active_ids)``
                  and rows are already aligned with ``active_ids`` (never re-indexed).
                - ``"wire"``: leading axis must equal ``W = base0.shape[0]`` and rows
                  are indexed by ``active_ids``.
        """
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
            per_wire_layout=per_wire_layout,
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

        # 2. Capsule & foreign-anchor margins at both interval faces (directed IEEE-754)
        with np.errstate(over="ignore", invalid="ignore"):
            half_ds = _mul_up_nonneg_scalar(0.5, ds)
            half_diam = _mul_up_nonneg_scalar(0.5, diam)
            cap_base = _add_up_nonneg_scalar(capsule_radius, half_diam)
            anc_base = _add_up_nonneg_scalar(anchor_clearance, diam)
            cover = _add_up_nonneg_arr(
                _add_up_nonneg_arr(half_ds, inp.speed_cover), pad
            )  # [M, N+1]
            cap_cost = _add_up_nonneg_arr(cap_base, cover)  # [M, N+1]
            anc_cost = _add_up_nonneg_arr(cover, anc_base)  # [M, N+1]
            cap_end = [math.inf, math.inf]
            anc_end = [math.inf, math.inf]
            faces = (x0, x1) if inp.moving else (x0,)
            for t_idx, xf in enumerate(faces):
                fin_xf = np.all(np.isfinite(xf), axis=-1)
                safe_xf = np.where(fin_xf[..., None], xf, 0.0)
                axial_raw = _sub_down_arr(np.abs(safe_xf[:, :, 0]), capsule_half_len)
                axial = np.where(axial_raw > 0.0, axial_raw, 0.0)
                d_cap_lo = _norm3_lo_finite_cpu(axial, safe_xf[:, :, 1], safe_xf[:, :, 2])
                d_cap = np.where(fin_xf, _sub_down_arr(d_cap_lo, cap_cost), -math.inf)
                cap_end[t_idx] = float(np.min(d_cap))
                if m > 1:
                    f_min = math.inf
                    for i in range(m):
                        xi = xf[i]
                        aci = anc_cost[i]
                        for l_idx in range(m):
                            if l_idx == i:
                                continue
                            d_anc_lo = _norm3_lo_diff_cpu(xi, inp.anchors[l_idx][None, :])
                            d_anc = _sub_down_arr(d_anc_lo, aci)
                            v_min = float(np.min(d_anc))
                            if v_min < f_min:
                                f_min = v_min
                    anc_end[t_idx] = f_min
            if not inp.moving:
                cap_end[1] = cap_end[0]
                anc_end[1] = anc_end[0]
            if cap_end[0] <= 0.0 or anc_end[0] <= 0.0:
                capsule_margin = max(cap_end[0], cap_end[1])
                anchor_margin = max(anc_end[0], anc_end[1])
            else:
                capsule_margin = cap_end[0]
                anchor_margin = anc_end[0]

            # 3. Cell midpoints, certified bounding radii, and 16-cell AABBs
            cell_c = 0.5 * x0[:, :-1, :] + 0.5 * x0[:, 1:, :]  # [M, N, 3]
            e0 = _norm3_up_diff_cpu(x0[:, :-1, :], cell_c)
            e1 = _norm3_up_diff_cpu(x0[:, 1:, :], cell_c)
            end_span = _max_up_arr(e0, e1)
            half_span = _max_up_arr(half_ds, end_span)
            sp_cell = _max_up_arr(inp.speed_cover[:, :-1], inp.speed_cover[:, 1:])
            if inp.moving:
                e10 = _norm3_up_diff_cpu(x1[:, :-1, :], cell_c)
                e11 = _norm3_up_diff_cpu(x1[:, 1:, :], cell_c)
                end_span = _max_up_arr(end_span, _max_up_arr(e10, e11))
            acc_cell = _max_up_arr(inp.accel_bound[:, :-1], inp.accel_bound[:, 1:])
            acc_term = _mul_up_nonneg_arr(acc_cell, 0.125)
            base_span = _max_up_arr(
                _add_up_nonneg_arr(half_span, sp_cell),
                _add_up_nonneg_arr(end_span, acc_term),
            )
            ds2_up_cell = _mul_up_nonneg_scalar(ds, ds)
            if math.isfinite(ds2_up_cell):
                curv_term = np.where(
                    inp.curvature_bound == 0.0,
                    0.0,
                    _mul_up_nonneg_arr(
                        _mul_up_nonneg_arr(inp.curvature_bound, ds2_up_cell), 0.125
                    ),
                )
            else:
                curv_term = np.where(
                    inp.curvature_bound == 0.0,
                    0.0,
                    _mul_up_nonneg_arr(
                        _mul_up_nonneg_arr(_mul_up_nonneg_arr(inp.curvature_bound, ds), ds),
                        0.125,
                    ),
                )
            cell_r = _add_up_nonneg_arr(
                _add_up_nonneg_arr(base_span, curv_term[:, None]), pad
            )  # [M, N]
            wire_max_r = np.max(cell_r, axis=1)  # [M]

            n_blk = (n + _AABB_BLK - 1) // _AABB_BLK
            pad_n = n_blk * _AABB_BLK - n
            lo_cells = _sub_down_arr(cell_c, cell_r[:, :, None])
            hi_cells = _add_up_signed_arr(cell_c, cell_r[:, :, None])
            if pad_n > 0:
                lo_pad = np.full((m, pad_n, 3), math.inf, dtype=np.float64)
                hi_pad = np.full((m, pad_n, 3), -math.inf, dtype=np.float64)
                lo_cells = np.concatenate((lo_cells, lo_pad), axis=1)
                hi_cells = np.concatenate((hi_cells, hi_pad), axis=1)
            blk_lo = np.min(lo_cells.reshape(m, n_blk, _AABB_BLK, 3), axis=2)  # [M, n_blk, 3]
            blk_hi = np.max(hi_cells.reshape(m, n_blk, _AABB_BLK, 3), axis=2)  # [M, n_blk, 3]

            # 4. Broad-phase across all canonical (u, v) pairs with optional capacity guard
            cutoff = _add_up_nonneg_scalar(diam, layer)
            lim = _add_up_nonneg_scalar(cutoff, _EXTRA_BOX)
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
                        and _add_up_nonneg_scalar(
                            cutoff,
                            _add_up_nonneg_scalar(float(wire_max_r[u]), float(wire_max_r[v])),
                        )
                        < _SELF_PRUNE_RADIUS
                        and inp.bend_bound[u] < _SELF_PRUNE_BEND
                    ):
                        empty_idx = np.empty(0, dtype=np.int64)
                        pair_blocks.append((u, v, empty_idx, empty_idx))
                        continue
                    lo_u, hi_u = blk_lo[u], blk_hi[u]
                    lo_v, hi_v = blk_lo[v], blk_hi[v]
                    ov = (
                        ~(_sub_down_arr(lo_u[:, None, 0], hi_v[None, :, 0]) > lim)
                        & ~(_sub_down_arr(lo_v[None, :, 0], hi_u[:, None, 0]) > lim)
                        & ~(_sub_down_arr(lo_u[:, None, 1], hi_v[None, :, 1]) > lim)
                        & ~(_sub_down_arr(lo_v[None, :, 1], hi_u[:, None, 1]) > lim)
                        & ~(_sub_down_arr(lo_u[:, None, 2], hi_v[None, :, 2]) > lim)
                        & ~(_sub_down_arr(lo_v[None, :, 2], hi_u[:, None, 2]) > lim)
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
                            dc = _norm3_safe_cpu(dcv[:, 0], dcv[:, 1], dcv[:, 2])
                            dc_fin = np.isfinite(dc)
                            dc_safe = np.where(dc_fin, dc, 0.0)
                            dc_lo = np.where(
                                dc_fin,
                                np.where(
                                    dc_safe == 0.0,
                                    0.0,
                                    np.maximum(
                                        0.0,
                                        np.nextafter(dc_safe * _DOWN_NORM_SCALE, -math.inf),
                                    ),
                                ),
                                math.inf,
                            )
                            rsum = _add_up_nonneg_arr(
                                _add_up_nonneg_arr(cell_r[u, ii], cell_r[v, jj]), cutoff
                            )
                            cand = (~dc_fin) | (~(dc_lo > rsum))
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
                                nm = np.maximum(
                                    np.abs(nx), np.maximum(np.abs(ny), np.abs(nz))
                                )
                                proj_ok = np.isfinite(nm)
                                nm_pos = proj_ok & (nm > 0.0)
                                nx_u = np.zeros(pair_calls, dtype=np.float64)
                                ny_u = np.zeros(pair_calls, dtype=np.float64)
                                nz_u = np.zeros(pair_calls, dtype=np.float64)
                                if bool(np.any(nm_pos)):
                                    safe_nm = np.where(nm_pos, nm, 1.0)
                                    sx = np.where(nm_pos, nx, 0.0) / safe_nm
                                    sy = np.where(nm_pos, ny, 0.0) / safe_nm
                                    sz = np.where(nm_pos, nz, 0.0) / safe_nm
                                    n_len = np.sqrt((sx * sx + sy * sy) + sz * sz)
                                    len_ok = nm_pos & np.isfinite(n_len) & (n_len > 0.0)
                                    proj_ok = proj_ok & ((~nm_pos) | len_ok)
                                    inv_len = np.where(len_ok, _UNIT_SCALE, 0.0) / np.where(
                                        len_ok, n_len, 1.0
                                    )
                                    nx_u = np.where(len_ok, sx * inv_len, nx_u)
                                    ny_u = np.where(len_ok, sy * inv_len, ny_u)
                                    nz_u = np.where(len_ok, sz * inv_len, nz_u)

                                px = pts[:, :, 0] * nx_u[:, None]
                                py = pts[:, :, 1] * ny_u[:, None]
                                pz = pts[:, :, 2] * nz_u[:, None]
                                dots = (px + py) + pz
                                abs_sum = (np.abs(px) + np.abs(py)) + np.abs(pz)
                                err = _DOT_ERR_REL * abs_sum + _DOT_ERR_ABS
                                proj_ok = proj_ok & np.all(
                                    np.isfinite(dots) & np.isfinite(err), axis=1
                                )
                                safe_d = np.where(proj_ok[:, None], dots, 0.0)
                                safe_e = np.where(proj_ok[:, None], err, 0.0)
                                proj_lo = np.min(_sub_down_arr(safe_d, safe_e), axis=1)
                                proj = np.where(proj_ok, proj_lo, -math.inf)

                                norms_all = _norm3_safe_cpu(
                                    pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
                                )
                                hi_d = np.min(norms_all, axis=1)

                                curv_sum = _add_up_nonneg_scalar(
                                    float(inp.curvature_bound[u]),
                                    float(inp.curvature_bound[v]),
                                )
                                ds2_up = _mul_up_nonneg_scalar(ds, ds)
                                if curv_sum == 0.0:
                                    arc = 0.0
                                elif math.isfinite(ds2_up):
                                    arc = _mul_up_nonneg_scalar(curv_sum, ds2_up)
                                else:
                                    arc = _mul_up_nonneg_scalar(
                                        _mul_up_nonneg_scalar(curv_sum, ds), ds
                                    )
                                acc_u = _max_up_arr(
                                    inp.accel_bound[u, ic],
                                    inp.accel_bound[u, ic + 1],
                                )
                                acc_v = _max_up_arr(
                                    inp.accel_bound[v, jc],
                                    inp.accel_bound[v, jc + 1],
                                )
                                acc_sum = _add_up_nonneg_arr(acc_u, acc_v)
                                gap_term = _mul_up_nonneg_arr(
                                    _add_up_nonneg_arr(arc, acc_sum), 0.125
                                )
                                pad2 = _mul_up_nonneg_scalar(2.0, pad)
                                slack = _add_up_nonneg_arr(
                                    _add_up_nonneg_arr(gap_term, diam), pad2
                                )
                                h_vals = _sub_down_arr(proj, slack)

                                pair_lo = min(layer, float(np.min(h_vals)))
                                hi_d_up = _mul_up_nonneg_arr(hi_d, _UPPER_NORM_SCALE)
                                pair_hi = float(np.min(_sub_up_arr(hi_d_up, diam)))
                                if not same:
                                    in_layer = h_vals < layer
                                    if bool(np.any(in_layer)):
                                        ic_l = ic[in_layer]
                                        jc_l = jc[in_layer]
                                        a0_l = np.stack(
                                            (
                                                x0[u, ic_l],
                                                x0[u, ic_l],
                                                x0[u, ic_l + 1],
                                                x0[u, ic_l + 1],
                                            ),
                                            axis=1,
                                        )
                                        a1_l = np.stack(
                                            (
                                                x1[u, ic_l],
                                                x1[u, ic_l],
                                                x1[u, ic_l + 1],
                                                x1[u, ic_l + 1],
                                            ),
                                            axis=1,
                                        )
                                        b0_l = np.stack(
                                            (
                                                x0[v, jc_l],
                                                x0[v, jc_l + 1],
                                                x0[v, jc_l],
                                                x0[v, jc_l + 1],
                                            ),
                                            axis=1,
                                        )
                                        b1_l = np.stack(
                                            (
                                                x1[v, jc_l],
                                                x1[v, jc_l + 1],
                                                x1[v, jc_l],
                                                x1[v, jc_l + 1],
                                            ),
                                            axis=1,
                                        )
                                        abs_rel = _abs_rel_motion_comp_cpu(
                                            a0_l, a1_l, b0_l, b1_l
                                        )
                                        rx = abs_rel[..., 0]
                                        ry = abs_rel[..., 1]
                                        rz = abs_rel[..., 2]
                                        rel_fin = (
                                            np.isfinite(rx) & np.isfinite(ry) & np.isfinite(rz)
                                        )
                                        rel_zero = (
                                            rel_fin & (rx == 0.0) & (ry == 0.0) & (rz == 0.0)
                                        )
                                        rel_n = _norm3_safe_cpu(
                                            np.where(rel_fin, rx, 0.0),
                                            np.where(rel_fin, ry, 0.0),
                                            np.where(rel_fin, rz, 0.0),
                                        )
                                        rel_up = np.where(
                                            rel_fin,
                                            np.where(
                                                rel_zero,
                                                0.0,
                                                _mul_up_nonneg_arr(rel_n, _UPPER_NORM_SCALE),
                                            ),
                                            math.inf,
                                        )
                                        rate_d = np.max(rel_up, axis=1)
                                        arc_term = _mul_up_nonneg_scalar(arc, 0.25)
                                        acc_term = _mul_up_nonneg_arr(acc_sum[in_layer], 0.5)
                                        pad_term = _mul_up_nonneg_scalar(4.0, pad)
                                        spd_vals = _add_up_nonneg_arr(
                                            _add_up_nonneg_arr(
                                                _add_up_nonneg_arr(rate_d, arc_term), acc_term
                                            ),
                                            pad_term,
                                        )
                                        pair_spd = float(np.max(spd_vals))

                                if inp.enable_planes:
                                    pair_layer = int(np.count_nonzero(h_vals < layer))
                                    retry_mask = h_vals <= inp.plane_trigger
                                    pair_retried = int(np.count_nonzero(retry_mask))
                                    q_wire = h_vals.copy()
                                    if pair_retried > 0:
                                        supp = _support_8corners_batch_cpu(pts[retry_mask])
                                        plane_cost = _add_up_nonneg_arr(
                                            slack[retry_mask], inp.plane_pad
                                        )
                                        alt = _sub_down_arr(supp, plane_cost)
                                        q_wire[retry_mask] = np.where(
                                            np.isnan(alt),
                                            h_vals[retry_mask],
                                            np.maximum(h_vals[retry_mask], alt),
                                        )
                                    q_wire = np.where(np.isnan(q_wire), -math.inf, q_wire)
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
        per_wire_layout: Literal["active", "wire"] = "active",
    ) -> SweptClearanceResult:
        """Evaluate swept polyline clearance on GPU with fail-closed overflow guard.

        Args:
            table_id: Opaque ID returned by ``upload_interpolation_table``.
            base0, blocks0: Start-of-interval piecewise-Legendre curve coefficients
                for all ``W`` stored wires.
            base1, blocks1: End-of-interval curve coefficients (same shapes as
                ``base0``/``blocks0``), or both ``None`` for a static configuration.
            active_ids: 1D unique wire indices of length ``M >= 1`` in ``[0, W)``.
            anchors: Per-wire 3D anchor coordinates (shape ``(M, 3)`` or
                ``(W, 3)``, length units). Each wire excludes its own anchor
                when computing foreign-anchor clearance.
            speed_cover: Per-vertex non-negative upper bound on endpoint
                displacement speed over the normalized ``t in [0, 1]`` time
                interval (shape ``(M, N+1)`` or ``(W, N+1)``, units of length
                per unit normalized time, i.e., ``dt * sup ||dr/dt||``). Applied
                per vertex in capsule/foreign-anchor covers (``0.5 * ds +
                speed_cover + pad``) and via ``max(speed_cover[u, i],
                speed_cover[u, i+1])`` in cell broad-phase bounding radii.
            accel_bound: Per-vertex non-negative upper bound on endpoint
                temporal second derivative over the normalized ``t in [0, 1]``
                time interval (shape ``(M, N+1)`` or ``(W, N+1)``, units of
                length per unit normalized time squared, i.e.,
                ``dt^2 * sup ||d^2 r/dt^2||``). For every cell ``(u, i)``
                spanning vertices ``(i, i+1)``, both endpoints contribute via
                ``acc_u = max(accel_bound[u, i], accel_bound[u, i+1])`` to
                broad-phase cell radii (``0.125 * acc_u``), narrow-phase and
                separating-plane clearance slack (``0.125 * (acc_u + acc_v)``),
                and active-layer ``max_relative_speed`` (``0.5 * (acc_u +
                acc_v)``).
            bend_bound: Per-wire non-negative upper bound on total tangent
                turning angle (shape ``(M,)`` or ``(W,)``, radians) used only
                for self-pair (``u == v``) broad-phase pruning.
            curvature_bound: Per-wire non-negative upper bound on spatial
                second derivative ``sup_{s, t} ||d^2 r/ds^2||`` (shape ``(M,)``
                or ``(W,)``, units ``1 / length``). Bounds per-cell chord-to-
                curve deviation by ``0.125 * curvature_bound[u] * ds^2`` in
                broad-phase radii and narrow-phase/plane slack, and by
                ``0.25 * (curvature_bound[u] + curvature_bound[v]) * ds^2`` in
                active-layer ``max_relative_speed``.
            constants: Mapping with exact keys ``ds``, ``pad``, ``diameter``,
                ``layer`` (strictly ``> 0.0``), ``capsule_half_len``,
                ``capsule_radius``, and ``anchor_clearance`` (all finite and
                ``>= 0.0``). Self-pair (``u == v``) broad/narrow-phase pruning
                uses ``SELF_PRUNE_RADIUS = 0.20``, ``SELF_PRUNE_BEND = 0.75``,
                and ``SELF_ARC_EXCLUSION = 0.25``.
            enable_planes: If ``True``, run the 92-direction convex-hull
                separating-plane audit on boxes with ``h <= plane_trigger`` and
                disable canonical early-stop.
            plane_trigger: Threshold ``h <= plane_trigger`` triggering plane audit.
            plane_pad: Non-negative safety margin subtracted from plane support.
            per_wire_layout: Explicit indexing layout for the five per-wire inputs
                (``anchors``, ``speed_cover``, ``accel_bound``, ``bend_bound``,
                ``curvature_bound``):
                - ``"active"`` (default): leading axis must equal ``M = len(active_ids)``
                  and rows are already aligned with ``active_ids`` (never re-indexed).
                - ``"wire"``: leading axis must equal ``W = base0.shape[0]`` and rows
                  are indexed by ``active_ids``.
        """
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
            per_wire_layout=per_wire_layout,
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
    "VALID_PER_WIRE_LAYOUTS",
    "SweptClearanceError",
    "SweptClearanceResult",
    "SweptPolylineClearanceCpu",
    "SweptPolylineClearanceGpu",
    "compile_swept_clearance_library",
    "decode_swept_clearance_error",
    "eval_piecewise_legendre_cpu",
    "support_8corners_cpu",
]
