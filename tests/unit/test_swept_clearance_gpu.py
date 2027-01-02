"""Unit and guarded live-GPU tests for swept piecewise-Legendre polyline clearance.

Cold CPU runtime: ~1.5 s (Tier 1).
Reason: validates fail-closed input & constant guards, exact piecewise-Legendre
centerline evaluation vs analytic polynomials (< 1e-14), capsule & foreign-anchor
exclusion margins, canonical (i, j) early-stop reduction on rejected intervals,
exact 92-direction convex-hull separating-plane tightening & intersection safety,
certified IEEE-754 rounding bounds, pair retention, and relative-motion bounds
(D610/D611 Lean 67-case witness/bounds/filters suite + 1e308 adversarial edges),
active-layer relative speed bounds, and guarded live-GPU compilation, CPU/GPU
parity (0-ULP on Lean suites, <= 1e-14 on multi-wire bundles, exact integer counts),
and planted -4 overflow refusal (skipped cleanly when CUDA_VISIBLE_DEVICES="" or
no CUDA GPU/toolchain).
"""

from __future__ import annotations

import ctypes as ct
import math
import os
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from cells.execution.cuda_fused.engine import CudaExecutionError
from cells.execution.cuda_fused.swept_clearance import (
    REQUIRED_CONSTANT_KEYS,
    SweptClearanceError,
    SweptClearanceResult,
    SweptPolylineClearanceCpu,
    SweptPolylineClearanceGpu,
    compile_swept_clearance_library,
    decode_swept_clearance_error,
    eval_piecewise_legendre_cpu,
    support_8corners_cpu,
)
from cells.execution.cuda_fused.toolchain import has_cuda_gpu, has_cuda_toolchain


def _cuda_visible_devices_allows_gpu() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return True
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        return False
    if tokens[0] in ("-1", "NoDevFiles"):
        return False
    return not all(tok in ("-1", "NoDevFiles") for tok in tokens)


_HAS_LIVE_CUDA = (
    _cuda_visible_devices_allows_gpu() and has_cuda_toolchain() and has_cuda_gpu()
)
_SKIP_NO_GPU = pytest.mark.skipif(
    not _HAS_LIVE_CUDA,
    reason="CUDA toolchain and live GPU required",
)


# ---------------------------------------------------------------------------
# Neutral Piecewise Gauss-Legendre Curve & Table Helpers
# ---------------------------------------------------------------------------


def _build_uniform_legendre_table(
    n_cells: int,
    n_segs: int,
    degree: int,
    total_length: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact piecewise Gauss-Legendre antiderivative weights on [0, total_length].

    On each segment g of width h_g = total_length / n_segs, given derivative
    samples r'(s_g + h_g * tau_l) at mapped Gauss-Legendre nodes tau_l in (0, 1),
    W[pt, l] = h_g * integral_0^u L_l(tau) dtau integrates polynomials of degree
    <= degree - 1 exactly.
    """
    xi, wi = np.polynomial.legendre.leggauss(degree)
    tau = 0.5 * (xi + 1.0)  # [degree] in (0, 1)
    h_seg = total_length / float(n_segs)

    # Precompute barycentric denominators for Lagrange basis L_l on tau
    denom = np.ones(degree, dtype=np.float64)
    for l_idx in range(degree):
        for m_idx in range(degree):
            if m_idx != l_idx:
                denom[l_idx] *= tau[l_idx] - tau[m_idx]

    n_pts = n_cells + 1
    s_grid = np.linspace(0.0, total_length, n_pts, dtype=np.float64)
    seg_idx = np.empty(n_pts, dtype=np.int32)
    weights = np.zeros((n_pts, degree), dtype=np.float64)

    for pt in range(n_pts):
        s_val = float(s_grid[pt])
        seg = min(int(math.floor(s_val / h_seg)), n_segs - 1)
        u = (s_val - seg * h_seg) / h_seg
        seg_idx[pt] = seg
        if u == 0.0:
            continue
        # Integrate L_l on [0, u] with degree-point Gauss-Legendre quadrature (exact to deg 2*d-1)
        q_pts = 0.5 * u * (xi + 1.0)   # [degree]
        q_wts = 0.5 * u * wi           # [degree]
        for l_idx in range(degree):
            poly = np.ones(degree, dtype=np.float64)
            for m_idx in range(degree):
                if m_idx != l_idx:
                    poly *= q_pts - tau[m_idx]
            weights[pt, l_idx] = h_seg * float(np.dot(q_wts, poly / denom[l_idx]))

    return seg_idx, weights, s_grid


def _pack_curves_from_derivatives(
    origins: np.ndarray,
    deriv_fns: list,
    n_segs: int,
    degree: int,
    total_length: float,
    *,
    d_cols: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact (base, blocks) arrays from start points and derivative callables r'(s)."""
    xi, wi = np.polynomial.legendre.leggauss(degree)
    tau = 0.5 * (xi + 1.0)
    h_seg = total_length / float(n_segs)
    w_q = 0.5 * h_seg * wi
    n_wires = len(deriv_fns)

    base_3 = np.zeros((n_wires, n_segs + 1, 3), dtype=np.float64)
    blocks_4 = np.zeros((n_wires, n_segs, degree, 3), dtype=np.float64)
    for w_idx in range(n_wires):
        base_3[w_idx, 0] = origins[w_idx]
        for g in range(n_segs):
            s_nodes = g * h_seg + h_seg * tau
            dv = np.asarray(deriv_fns[w_idx](s_nodes), dtype=np.float64)  # [degree, 3]
            blocks_4[w_idx, g] = dv
            base_3[w_idx, g + 1] = base_3[w_idx, g] + w_q @ dv

    if d_cols is None:
        return base_3, blocks_4

    # Populate dummy trailing columns to verify strided d_cols > 1 handling ignores cols >= 1.
    rng = np.random.default_rng(12345 + n_wires + degree)
    base_4 = rng.normal(scale=7.0, size=(n_wires, n_segs + 1, 3, d_cols))
    blocks_5 = rng.normal(scale=7.0, size=(n_wires, n_segs, degree, 3, d_cols))
    base_4[..., 0] = base_3
    blocks_5[..., 0] = blocks_4
    return base_4, blocks_5


def _line_curve_set(
    starts: np.ndarray,
    directions: np.ndarray,
    *,
    n_segs: int = 2,
    degree: int = 4,
    total_length: float = 2.0,
    d_cols: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create straight-line polylines r_w(s) = starts[w] + s * directions[w]."""
    fns = [
        (lambda s, d=directions[w]: np.broadcast_to(d[None, :], (len(s), 3)).copy())
        for w in range(len(starts))
    ]
    return _pack_curves_from_derivatives(
        starts, fns, n_segs=n_segs, degree=degree, total_length=total_length, d_cols=d_cols
    )


def _helical_bundle(
    n_wires: int,
    n_cells: int,
    *,
    n_segs: int = 4,
    degree: int = 6,
    total_length: float = 4.0,
    ring_radius: float = 0.28,
    helix_amp: float = 0.06,
    phase_shift: float = 0.0,
    radial_shift: float = 0.0,
    d_cols: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a smooth M-wire helical bundle outside an x-aligned capsule."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_wires, endpoint=False) + phase_shift
    r_ring = ring_radius + radial_shift
    anchors = np.stack(
        (
            np.full(n_wires, 1.15, dtype=np.float64),
            r_ring * np.cos(angles),
            r_ring * np.sin(angles),
        ),
        axis=1,
    )
    starts = anchors + np.array([0.08, 0.0, 0.0], dtype=np.float64)
    k_wave = 2.0 * math.pi / 2.2
    fns = []
    for w_idx in range(n_wires):
        ang = float(angles[w_idx])

        def _deriv(s: np.ndarray, a: float = ang) -> np.ndarray:
            phi = k_wave * s + a
            dx = np.full_like(s, 0.96)
            dy = -helix_amp * k_wave * np.sin(phi)
            dz = helix_amp * k_wave * np.cos(phi)
            return np.stack((dx, dy, dz), axis=1)

        fns.append(_deriv)

    base, blocks = _pack_curves_from_derivatives(
        starts, fns, n_segs=n_segs, degree=degree, total_length=total_length, d_cols=d_cols
    )
    return base, blocks, anchors


def _default_constants(
    ds: float,
    *,
    pad: float = 1.0e-5,
    diameter: float = 0.02,
    layer: float = 0.04,
    capsule_half_len: float = 0.5,
    capsule_radius: float = 0.4,
    anchor_clearance: float = 0.05,
) -> dict[str, float]:
    return {
        "ds": ds,
        "pad": pad,
        "diameter": diameter,
        "layer": layer,
        "capsule_half_len": capsule_half_len,
        "capsule_radius": capsule_radius,
        "anchor_clearance": anchor_clearance,
    }


def _assert_results_parity(
    gpu_res: SweptClearanceResult,
    cpu_res: SweptClearanceResult,
    *,
    atol: float = 1.0e-14,
) -> None:
    assert gpu_res.leaf_pairs == cpu_res.leaf_pairs
    assert gpu_res.evaluated_boxes == cpu_res.evaluated_boxes
    assert gpu_res.plane_retried == cpu_res.plane_retried
    assert gpu_res.plane_layer_boxes == cpu_res.plane_layer_boxes

    for field_name in (
        "capsule_margin",
        "anchor_margin",
        "wire_lower",
        "wire_upper",
        "max_relative_speed",
    ):
        gv = getattr(gpu_res, field_name)
        cv = getattr(cpu_res, field_name)
        if math.isinf(cv):
            assert math.isinf(gv) and (gv > 0) == (cv > 0), (field_name, gv, cv)
        else:
            assert abs(gv - cv) <= atol, (field_name, gv, cv, abs(gv - cv))

    if cpu_res.plane_wire_lower is None:
        assert gpu_res.plane_wire_lower is None
    else:
        assert gpu_res.plane_wire_lower is not None
        assert abs(gpu_res.plane_wire_lower - cpu_res.plane_wire_lower) <= atol


# ===========================================================================
# 1. Error Decoder, Input Validation & Fail-Closed Refusals (CPU)
# ===========================================================================


class TestSweptClearanceValidation:
    def test_error_hierarchy_and_decoder(self) -> None:
        assert issubclass(SweptClearanceError, CudaExecutionError)
        err = SweptClearanceError("overflow", code=-4)
        assert err.code == -4
        assert "Success" in decode_swept_clearance_error(0)
        assert "overflow" in decode_swept_clearance_error(-4).lower()
        assert "CUDA runtime error" in decode_swept_clearance_error(-1002)
        assert "Unknown" in decode_swept_clearance_error(42)

    def test_table_upload_refusals(self) -> None:
        with SweptPolylineClearanceCpu() as ev:
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(np.array([0], dtype=np.int32), np.zeros((1, 2)))
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(np.array([0, -1], dtype=np.int32), np.zeros((2, 2)))
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(np.array([0.0, 0.0]), np.zeros((2, 2)))
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(np.array([False, True]), np.zeros((2, 2)))
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(
                    np.array([[0, 0]], dtype=np.int32), np.zeros((2, 2))
                )
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(np.array([0, 0], dtype=np.int32), np.zeros((3, 2)))
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(np.array([0, 0], dtype=np.int32), np.zeros((2, 0)))
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(
                    np.array([0, 0], dtype=np.int32),
                    np.array([[0.0, math.nan], [0.0, 0.0]]),
                )
            with pytest.raises(ValueError):
                ev.upload_interpolation_table(
                    np.array([0, 0], dtype=np.int32),
                    np.array([[True, False], [False, True]]),
                )

        # Closed evaluator refuses upload and evaluation
        assert ev.closed is True
        with pytest.raises(SweptClearanceError, match="closed"):
            ev.upload_interpolation_table(np.array([0, 0], dtype=np.int32), np.zeros((2, 2)))

    def test_evaluate_swept_fail_closed_guards(self) -> None:
        n_cells, n_segs, degree = 16, 2, 4
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, 2.0)
        starts = np.array([[1.5, 0.2, 0.0], [1.5, -0.2, 0.0]], dtype=np.float64)
        dirs = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        base0, blocks0 = _line_curve_set(starts, dirs, n_segs=n_segs, degree=degree)
        anchors = np.array([[1.4, 0.2, 0.0], [1.4, -0.2, 0.0]], dtype=np.float64)
        active = np.array([0, 1], dtype=np.int32)
        sp = np.zeros((2, n_cells + 1), dtype=np.float64)
        acc = np.zeros((2, n_cells + 1), dtype=np.float64)
        bend = np.zeros(2, dtype=np.float64)
        curv = np.zeros(2, dtype=np.float64)
        consts = _default_constants(2.0 / n_cells)

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)

            # Invalid table_id
            for bad_tid in (-1, 0, tid + 1, True, 1.0):
                with pytest.raises(ValueError, match="table_id"):
                    ev.evaluate_swept(
                        bad_tid,  # type: ignore[arg-type]
                        base0, blocks0, None, None,
                        active_ids=active, anchors=anchors,
                        speed_cover=sp, accel_bound=acc,
                        bend_bound=bend, curvature_bound=curv,
                        constants=consts,
                    )

            # Mismatched base1 / blocks1 presence
            with pytest.raises(ValueError, match="base1 and blocks1"):
                ev.evaluate_swept(
                    tid, base0, blocks0, base0, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            with pytest.raises(ValueError, match="base1 and blocks1"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, blocks0,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )

            # Out-of-range seg_idx relative to n_segs
            bad_seg = seg_idx.copy()
            bad_seg[-1] = n_segs
            bad_tid = ev.upload_interpolation_table(bad_seg, weights)
            with pytest.raises(ValueError, match="segment indices"):
                ev.evaluate_swept(
                    bad_tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )

            # Out-of-range, empty, negative, duplicate, bool active_ids
            for bad_act in (
                np.array([], dtype=np.int32),
                np.array([-1, 0], dtype=np.int32),
                np.array([0, 2], dtype=np.int32),
                np.array([1, 1], dtype=np.int32),
                np.array([True, False]),
            ):
                with pytest.raises(ValueError):
                    ev.evaluate_swept(
                        tid, base0, blocks0, None, None,
                        active_ids=bad_act, anchors=anchors,
                        speed_cover=sp, accel_bound=acc,
                        bend_bound=bend, curvature_bound=curv,
                        constants=consts,
                    )

            # Non-finite values in base0, blocks0, base1, anchors, speed_cover, curvature_bound
            b_nan = base0.copy()
            b_nan[0, 0, 0] = math.nan
            with pytest.raises(ValueError, match="non-finite"):
                ev.evaluate_swept(
                    tid, b_nan, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            k_inf = blocks0.copy()
            k_inf[0, 0, 0, 0] = math.inf
            with pytest.raises(ValueError, match="non-finite"):
                ev.evaluate_swept(
                    tid, base0, k_inf, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            with pytest.raises(ValueError, match="non-finite"):
                ev.evaluate_swept(
                    tid, base0, blocks0, b_nan, blocks0,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            anc_nan = anchors.copy()
            anc_nan[0, 1] = math.nan
            with pytest.raises(ValueError, match="non-finite"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anc_nan,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )

            # Negative bounds
            sp_neg = sp.copy()
            sp_neg[0, 0] = -1.0e-6
            with pytest.raises(ValueError, match="non-negative"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp_neg, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )

            # Shape mismatches
            with pytest.raises(ValueError):
                ev.evaluate_swept(
                    tid, base0[:, :-1, :], blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            with pytest.raises(ValueError):
                ev.evaluate_swept(
                    tid, base0, blocks0[:, :, :-1, :], None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            with pytest.raises(ValueError):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp[:, :-1], accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )

            # Missing / unexpected / negative / non-finite constants keys
            for req_key in REQUIRED_CONSTANT_KEYS:
                c_missing = {k: v for k, v in consts.items() if k != req_key}
                with pytest.raises(ValueError, match="missing"):
                    ev.evaluate_swept(
                        tid, base0, blocks0, None, None,
                        active_ids=active, anchors=anchors,
                        speed_cover=sp, accel_bound=acc,
                        bend_bound=bend, curvature_bound=curv,
                        constants=c_missing,
                    )
                for bad_val in (-1.0e-9, math.nan, math.inf, True):
                    c_bad = dict(consts)
                    c_bad[req_key] = bad_val  # type: ignore[assignment]
                    with pytest.raises(ValueError):
                        ev.evaluate_swept(
                            tid, base0, blocks0, None, None,
                            active_ids=active, anchors=anchors,
                            speed_cover=sp, accel_bound=acc,
                            bend_bound=bend, curvature_bound=curv,
                            constants=c_bad,
                        )
            c_extra = dict(consts)
            c_extra["unexpected"] = 1.0
            with pytest.raises(ValueError, match="unexpected"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=c_extra,
                )

            # Blocker 1: layer == 0.0 must be rejected strictly (> 0.0 required)
            c_zero_layer = dict(consts)
            c_zero_layer["layer"] = 0.0
            with pytest.raises(ValueError, match="layer"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=c_zero_layer,
                )

            # Blocker 2: invalid per_wire_layout and layout/shape mismatches fail closed
            for bad_layout in ("", "auto", "bad", 0, None):
                with pytest.raises(ValueError, match="per_wire_layout"):
                    ev.evaluate_swept(
                        tid, base0, blocks0, None, None,
                        active_ids=active, anchors=anchors,
                        speed_cover=sp, accel_bound=acc,
                        bend_bound=bend, curvature_bound=curv,
                        constants=consts,
                        per_wire_layout=bad_layout,  # type: ignore[arg-type]
                    )
            # Passing W-length arrays when per_wire_layout="active" and M < W fails closed
            with pytest.raises(ValueError, match="per_wire_layout"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=np.array([0], dtype=np.int32),
                    anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                    per_wire_layout="active",
                )
            # Passing M-length arrays when per_wire_layout="wire" and M < W fails closed
            with pytest.raises(ValueError, match="per_wire_layout"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=np.array([0], dtype=np.int32),
                    anchors=anchors[:1],
                    speed_cover=sp[:1], accel_bound=acc[:1],
                    bend_bound=bend[:1], curvature_bound=curv[:1],
                    constants=consts,
                    per_wire_layout="wire",
                )

            # plane_pad / plane_trigger / enable_planes validation
            with pytest.raises(ValueError, match="plane_pad"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts, enable_planes=True, plane_pad=-1.0e-6,
                )
            with pytest.raises(ValueError, match="plane_trigger"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts, enable_planes=True, plane_trigger=math.nan,
                )
            with pytest.raises(ValueError, match="enable_planes"):
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts, enable_planes=1,  # type: ignore[arg-type]
                )

            # Mismatched rank between 3D base0 and 4D base1 with d_cols=1 fails closed
            with pytest.raises(ValueError, match="rank"):
                ev.evaluate_swept(
                    tid, base0, blocks0, base0[..., None], blocks0[..., None],
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )

        # GPU constructor validation fails closed before touching CUDA
        with pytest.raises(ValueError, match="device_id"):
            SweptPolylineClearanceGpu(device_id=-1)
        with pytest.raises(ValueError, match="max_block_pairs"):
            SweptPolylineClearanceGpu(max_block_pairs=0)
        with pytest.raises(ValueError, match="max_block_pairs"):
            SweptPolylineClearanceGpu(max_block_pairs=True)

    def test_cpu_overflow_code_minus_4(self) -> None:
        n_cells, n_segs, degree = 64, 2, 4
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, 2.0)
        starts = np.array([[1.5, 0.0, 0.0], [1.5, 0.03, 0.0]], dtype=np.float64)
        dirs = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        base0, blocks0 = _line_curve_set(starts, dirs, n_segs=n_segs, degree=degree)
        anchors = starts - np.array([0.2, 0.0, 0.0])
        with SweptPolylineClearanceCpu(max_block_pairs=1) as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            with pytest.raises(SweptClearanceError) as exc_info:
                ev.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=np.array([0, 1], dtype=np.int32),
                    anchors=anchors,
                    speed_cover=np.zeros((2, n_cells + 1)),
                    accel_bound=np.zeros((2, n_cells + 1)),
                    bend_bound=np.zeros(2),
                    curvature_bound=np.zeros(2),
                    constants=_default_constants(2.0 / n_cells),
                )
            assert exc_info.value.code == -4


# ===========================================================================
# 2. Piecewise-Legendre Centerline Evaluator & Exact Geometry (CPU)
# ===========================================================================


class TestPiecewiseLegendreAndMargins:
    @pytest.mark.parametrize("poly_deg", [0, 1, 2, 3])
    @pytest.mark.parametrize("n_segs", [1, 4])
    @pytest.mark.parametrize("d_cols", [None, 5])
    def test_exact_polynomial_curves(
        self, poly_deg: int, n_segs: int, d_cols: int | None
    ) -> None:
        total_length = 3.0
        n_cells = 48
        # Derivative has degree max(0, poly_deg - 1); degree = poly_deg + 1 integrates exactly.
        quad_deg = poly_deg + 1
        seg_idx, weights, s_grid = _build_uniform_legendre_table(
            n_cells, n_segs, quad_deg, total_length
        )

        # Two distinct vector polynomials r_w(s) = sum_{k=0}^{poly_deg} c_{w, k} s^k
        coeffs = np.array(
            [
                [[0.7, -0.3, 0.4], [1.2, -0.5, 0.25], [-0.15, 0.35, -0.2], [0.04, -0.06, 0.05]],
                [[-0.2, 0.9, -0.5], [0.8, 0.4, -0.3], [0.22, -0.18, 0.12], [-0.03, 0.05, -0.02]],
            ],
            dtype=np.float64,
        )[:, : poly_deg + 1, :]
        origins = coeffs[:, 0, :]

        def _make_deriv(c: np.ndarray):
            def _df(s: np.ndarray) -> np.ndarray:
                out = np.zeros((len(s), 3), dtype=np.float64)
                for k in range(1, c.shape[0]):
                    out += (k * (s ** (k - 1)))[:, None] * c[k][None, :]
                return out

            return _df

        base, blocks = _pack_curves_from_derivatives(
            origins,
            [_make_deriv(coeffs[0]), _make_deriv(coeffs[1])],
            n_segs=n_segs,
            degree=quad_deg,
            total_length=total_length,
            d_cols=d_cols,
        )
        got = eval_piecewise_legendre_cpu(base, blocks, seg_idx, weights)

        expected = np.zeros((2, n_cells + 1, 3), dtype=np.float64)
        for w_idx in range(2):
            for k in range(poly_deg + 1):
                expected[w_idx] += (s_grid**k)[:, None] * coeffs[w_idx, k][None, :]

        assert float(np.max(np.abs(got - expected))) < 1.0e-14

    def test_capsule_and_foreign_anchor_margins_static_and_swept(self) -> None:
        n_cells, n_segs, degree = 32, 2, 4
        length = 1.0
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        # Wire 0 starts right at its OWN anchor (0.0, 0.70, 0.0) along +y (inside capsule |x|<=0.5).
        # Wire 1 starts at (1.20, 0.0, 0.0) along +x (outside capsule endcap at x=0.5).
        starts0 = np.array([[0.0, 0.70, 0.0], [1.20, 0.0, 0.0]], dtype=np.float64)
        dirs = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        base0, blocks0 = _line_curve_set(
            starts0, dirs, n_segs=n_segs, degree=degree, total_length=length
        )

        # Wire 0's anchor is AT its start point (0, 0.70, 0); must be excluded for wire 0!
        # Wire 1's anchor is at (1.20, 0.0, 0.0).
        anchors = starts0.copy()
        consts = _default_constants(
            ds,
            pad=1.0e-4,
            diameter=0.02,
            layer=0.05,
            capsule_half_len=0.5,
            capsule_radius=0.4,
            anchor_clearance=0.05,
        )
        sp = np.full((2, n_cells + 1), 0.01, dtype=np.float64)
        acc = np.zeros((2, n_cells + 1), dtype=np.float64)
        bend = np.zeros(2, dtype=np.float64)
        curv = np.zeros(2, dtype=np.float64)

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            res = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
            )
            cover = 0.5 * ds + 0.01 + consts["pad"]
            # Wire 0 min capsule dist = 0.70 - 0.40 = 0.30;
            # Wire 1 min capsule dist = (1.20 - 0.50) - 0.40 = 0.30
            expected_cap = 0.30 - 0.5 * consts["diameter"] - cover
            # Min foreign anchor dist is ||(0, 0.70, 0) - (1.20, 0, 0)|| = sqrt(1.44 + 0.49)
            expected_anc = (
                math.hypot(1.20, 0.70)
                - cover
                - (consts["anchor_clearance"] + consts["diameter"])
            )
            assert abs(res.capsule_margin - expected_cap) < 1.0e-14
            assert abs(res.anchor_margin - expected_anc) < 1.0e-14

            # Move wire 1's anchor right next to wire 0 -> catches foreign anchor violation (< 0)
            bad_anchors = np.array([[0.0, 0.70, 0.0], [0.02, 0.70, 0.0]], dtype=np.float64)
            res_bad = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=bad_anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
            )
            assert res_bad.anchor_margin < 0.0

            # Swept two-face recovery: t=0 violates capsule (y=0.39 < 0.4), t=1 clears (y=0.70)
            starts_in = np.array([[0.0, 0.39, 0.0], [1.20, 0.0, 0.0]], dtype=np.float64)
            base_in, blocks_in = _line_curve_set(
                starts_in, dirs, n_segs=n_segs, degree=degree, total_length=length
            )
            res_rec = ev.evaluate_swept(
                tid, base_in, blocks_in, base0, blocks0,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
            )
            assert abs(res_rec.capsule_margin - expected_cap) < 1.0e-14
            assert res_rec.capsule_margin > 0.0

            # Single active polyline (M=1): anchor_margin is +inf, capsule_margin is exact
            res_single = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=np.array([0], dtype=np.int32),
                anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
                per_wire_layout="wire",
            )
            assert math.isinf(res_single.anchor_margin) and res_single.anchor_margin > 0.0
            assert abs(res_single.capsule_margin - expected_cap) < 1.0e-14

    def test_permuted_active_ids_when_m_equals_w_no_double_permutation(self) -> None:
        # Blocker 2 regression: M == W == 3 with non-identity permutation active_ids=[2, 0, 1].
        # Distinct asymmetric anchors make any silent double-permutation corrupt anchor_margin.
        n_cells, n_segs, degree = 16, 1, 2
        length = 0.5
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        # Wire 0 at y=0, Wire 1 at y=1.0, Wire 2 at y=3.0; each anchor sits at its OWN start!
        starts = np.array(
            [[1.5, 0.0, 0.0], [1.5, 1.0, 0.0], [1.5, 3.0, 0.0]],
            dtype=np.float64,
        )
        dirs = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (3, 3)).copy()
        base0, blocks0 = _line_curve_set(
            starts, dirs, n_segs=n_segs, degree=degree, total_length=length
        )
        anchors_wire = starts.copy()
        active = np.array([2, 0, 1], dtype=np.int32)
        anchors_active = anchors_wire[active]

        sp_wire = np.array(
            [
                np.full(n_cells + 1, 0.01),
                np.full(n_cells + 1, 0.02),
                np.full(n_cells + 1, 0.03),
            ],
            dtype=np.float64,
        )
        acc_wire = np.zeros((3, n_cells + 1), dtype=np.float64)
        bend_wire = np.zeros(3, dtype=np.float64)
        curv_wire = np.zeros(3, dtype=np.float64)
        consts = _default_constants(ds, pad=0.0, diameter=0.02, layer=0.05, anchor_clearance=0.05)

        # True minimum foreign-anchor distance is between wire 1 (y=1, sp=0.02) and wire 0's
        # anchor (y=0), i.e. 1.0 - (0.5*ds + 0.02) - (0.05 + 0.02).
        # If anchors_active were double-permuted, wire 0 would see its own anchor at dist 0!
        expected_anc = 1.0 - (0.5 * ds + 0.02) - (0.05 + 0.02)

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            res_wire = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=active,
                anchors=anchors_wire,
                speed_cover=sp_wire, accel_bound=acc_wire,
                bend_bound=bend_wire, curvature_bound=curv_wire,
                constants=consts,
                per_wire_layout="wire",
            )
            res_active = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=active,
                anchors=anchors_active,
                speed_cover=sp_wire[active], accel_bound=acc_wire[active],
                bend_bound=bend_wire[active], curvature_bound=curv_wire[active],
                constants=consts,
                per_wire_layout="active",
            )
        assert abs(res_wire.anchor_margin - expected_anc) < 1.0e-14
        assert abs(res_active.anchor_margin - expected_anc) < 1.0e-14
        _assert_results_parity(res_active, res_wire, atol=0.0)

    def test_large_scale_1e160_crossing_wires_no_false_separation_cpu(self) -> None:
        # Blocker 3 regression (CPU): at ~1e160 scale, unscaled cross products overflow to inf;
        # crossing wires must NEVER be falsely certified as separated (+layer) and must emit
        # zero RuntimeWarnings.
        scale = 1.0e160
        n_cells, n_segs, degree = 8, 1, 2
        length = 2.0 * scale
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        # Two directly crossing swept wires around origin at ~1e160 scale
        base0, blocks0 = _line_curve_set(
            np.array([[-scale, 0.0, -0.01 * scale], [0.0, -scale, 0.0]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
            n_segs=n_segs, degree=degree, total_length=length,
        )
        base1, blocks1 = _line_curve_set(
            np.array([[-scale, 0.0, 0.01 * scale], [0.0, -scale, 0.0]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
            n_segs=n_segs, degree=degree, total_length=length,
        )
        anchors = np.array([[-1.2 * scale, 0.0, 0.0], [0.0, -1.2 * scale, 0.0]], dtype=np.float64)
        consts = _default_constants(
            ds, pad=0.0, diameter=0.001 * scale, layer=0.05 * scale,
            capsule_half_len=0.0, capsule_radius=0.0, anchor_clearance=0.0,
        )

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            res = ev.evaluate_swept(
                tid, base0, blocks0, base1, blocks1,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=np.full((2, n_cells + 1), 0.03 * scale),
                accel_bound=np.zeros((2, n_cells + 1)),
                bend_bound=np.zeros(2),
                curvature_bound=np.zeros(2),
                constants=consts,
                enable_planes=True,
                plane_trigger=0.05 * scale,
                plane_pad=0.0,
            )
        assert res.evaluated_boxes > 0
        assert res.plane_retried > 0
        assert res.wire_lower <= 0.0
        assert res.plane_wire_lower is not None
        assert res.plane_wire_lower <= 0.0

        # Direct extreme-scale support_8corners_cpu checks (1e160 crossing, 1e160 separated,
        # and 1e307 crossing where edge differences overflow to inf): always finite >= 0.
        eps = float(np.finfo(np.float64).eps)
        cross_160 = np.array(
            [[a * scale, b * scale, c * scale]
             for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)],
            dtype=np.float64,
        )
        assert support_8corners_cpu(cross_160) == 0.0

        sep_160 = cross_160.copy()
        sep_160[:, 2] += 3.0 * scale  # z in [2*scale, 4*scale] -> exact dist = 2*scale
        supp_sep = support_8corners_cpu(sep_160)
        assert math.isfinite(supp_sep)
        assert abs(supp_sep - 2.0 * scale * (1.0 - 64.0 * eps)) / (2.0 * scale) < 1.0e-13

        cross_307 = cross_160 * 1.0e147  # 1e307: corner differences overflow to inf
        assert support_8corners_cpu(cross_307) == 0.0


# ===========================================================================
# 3. Canonical Early-Stop, 92-Dir Convex-Hull Planes & Active-Layer Speed (CPU)
# ===========================================================================


class TestSweptMechanicsAndPlanesCpu:
    def test_canonical_early_stop_vs_full_planes_on_rejected_interval(self) -> None:
        n_cells, n_segs, degree = 64, 2, 4
        length = 2.0
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        # 4 parallel wires along +x:
        #   pair (1, 0): gap = 0.015 vs diameter 0.02 -> shallow collision h ~ -0.005
        #   pair (3, 2): gap = 0.002 vs diameter 0.02 -> deeper collision h ~ -0.018
        starts = np.array(
            [
                [1.5, 0.000, 0.0],
                [1.5, 0.015, 0.0],
                [1.5, 1.000, 0.0],
                [1.5, 1.002, 0.0],
            ],
            dtype=np.float64,
        )
        dirs = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (4, 3)).copy()
        base0, blocks0 = _line_curve_set(
            starts, dirs, n_segs=n_segs, degree=degree, total_length=length
        )
        anchors = starts - np.array([0.25, 0.0, 0.0])
        consts = _default_constants(ds, pad=0.0, diameter=0.02, layer=0.04)

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            res_early = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=np.array([0, 1, 2, 3], dtype=np.int32),
                anchors=anchors,
                speed_cover=np.zeros((4, n_cells + 1)),
                accel_bound=np.zeros((4, n_cells + 1)),
                bend_bound=np.zeros(4),
                curvature_bound=np.zeros(4),
                constants=consts,
                enable_planes=False,
            )
            res_full = ev.evaluate_swept(
                tid, base0, blocks0, None, None,
                active_ids=np.array([0, 1, 2, 3], dtype=np.int32),
                anchors=anchors,
                speed_cover=np.zeros((4, n_cells + 1)),
                accel_bound=np.zeros((4, n_cells + 1)),
                bend_bound=np.zeros(4),
                curvature_bound=np.zeros(4),
                constants=consts,
                enable_planes=True,
                plane_trigger=0.01,
                plane_pad=0.0,
            )

        # Early-stop halts right after wp=(1, 0), before evaluating (3, 2)!
        assert res_early.wire_lower <= 0.0
        assert res_full.wire_lower < res_early.wire_lower
        assert res_early.evaluated_boxes < res_full.evaluated_boxes
        assert res_early.leaf_pairs < res_full.leaf_pairs
        assert res_early.plane_wire_lower is None
        assert res_full.plane_wire_lower is not None

        # Accepted interval: early-stop never triggers, so counts and wire_lower match exactly.
        starts_ok = np.array(
            [
                [1.5, 0.000, 0.0],
                [1.5, 0.035, 0.0],
                [1.5, 1.000, 0.0],
                [1.5, 1.032, 0.0],
            ],
            dtype=np.float64,
        )
        base_ok, blocks_ok = _line_curve_set(
            starts_ok, dirs, n_segs=n_segs, degree=degree, total_length=length
        )
        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            ok_no_p = ev.evaluate_swept(
                tid, base_ok, blocks_ok, None, None,
                active_ids=np.array([0, 1, 2, 3], dtype=np.int32),
                anchors=starts_ok - np.array([0.25, 0.0, 0.0]),
                speed_cover=np.zeros((4, n_cells + 1)),
                accel_bound=np.zeros((4, n_cells + 1)),
                bend_bound=np.zeros(4),
                curvature_bound=np.zeros(4),
                constants=consts,
                enable_planes=False,
            )
            ok_p = ev.evaluate_swept(
                tid, base_ok, blocks_ok, None, None,
                active_ids=np.array([0, 1, 2, 3], dtype=np.int32),
                anchors=starts_ok - np.array([0.25, 0.0, 0.0]),
                speed_cover=np.zeros((4, n_cells + 1)),
                accel_bound=np.zeros((4, n_cells + 1)),
                bend_bound=np.zeros(4),
                curvature_bound=np.zeros(4),
                constants=consts,
                enable_planes=True,
                plane_trigger=0.02,
            )
        assert ok_no_p.wire_lower > 0.0
        assert ok_no_p.wire_lower == ok_p.wire_lower
        assert ok_no_p.leaf_pairs == ok_p.leaf_pairs
        assert ok_no_p.evaluated_boxes == ok_p.evaluated_boxes

    def test_92_direction_convex_hull_support_and_plane_tightening(self) -> None:
        # 1. Direct unit check of support_8corners_cpu across vertex, edge, face & origin-inside
        eps = float(np.finfo(np.float64).eps)
        scale = 1.0 - 64.0 * eps

        # Vertex-closest: box [1, 2] x [2, 3] x [3, 4], closest point (1, 2, 3)
        cube = np.array(
            [[1 + a, 2 + b, 3 + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)],
            dtype=np.float64,
        )
        assert abs(support_8corners_cpu(cube) - math.sqrt(14.0) * scale) < 1.0e-13

        # Face-closest (tilted plane x + y + z = 3): distance = 3 / sqrt(3) = sqrt(3)
        face_pts = np.array(
            [
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 3.0],
                [1.0, 1.0, 1.0],
                [4.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 4.0],
                [2.0, 2.0, 2.0],
            ],
            dtype=np.float64,
        )
        assert abs(support_8corners_cpu(face_pts) - math.sqrt(3.0) * scale) < 1.0e-13

        # Edge-closest: segment (1, -1, 0)..(1, 1, 0) shifted in z >= 0 -> closest (1, 0, 0)
        edge_pts = np.array(
            [
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, -1.0, 1.0],
                [2.0, 1.0, 1.0],
                [3.0, -2.0, 2.0],
                [3.0, 2.0, 2.0],
                [2.5, -1.5, 0.5],
                [2.5, 1.5, 0.5],
            ],
            dtype=np.float64,
        )
        assert abs(support_8corners_cpu(edge_pts) - 1.0 * scale) < 1.0e-13

        # Origin strictly inside convex hull -> support == 0.0
        around_zero = np.array(
            [[a, b, c] for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)],
            dtype=np.float64,
        )
        assert support_8corners_cpu(around_zero) == 0.0

        # 2. Skewed swept polylines: centroid box bound h < 0, separating plane certifies > 0!
        # Wire 0 moves along +x at z=0 from y=-0.02 to y=+0.06;
        # Wire 1 runs along +y at z=0.025 (strictly separated in z by 0.025 > diameter 0.020!).
        # Because the 8-corner swept box is wide in (x, y) while narrow in z, the centroid vector
        # tilts away from +z and produces proj < diameter (h < 0), whereas the separating plane
        # along -z recovers exact separation 0.025 - 0.020 = +0.005 > 0!
        n_cells, n_segs, degree = 8, 1, 2
        length = 0.8
        ds = length / n_cells  # 0.1
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        base0, blocks0 = _line_curve_set(
            np.array([[1.2, -0.02, 0.0], [1.55, -0.40, 0.025]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
            n_segs=n_segs,
            degree=degree,
            total_length=length,
        )
        base1, blocks1 = _line_curve_set(
            np.array([[1.2, 0.06, 0.0], [1.55, -0.40, 0.025]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
            n_segs=n_segs,
            degree=degree,
            total_length=length,
        )
        anchors = np.array([[1.0, 0.0, 0.0], [1.55, -0.60, 0.025]], dtype=np.float64)
        consts = _default_constants(ds, pad=0.0, diameter=0.02, layer=0.04)

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            res_skew = ev.evaluate_swept(
                tid, base0, blocks0, base1, blocks1,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=np.full((2, n_cells + 1), 0.08),
                accel_bound=np.zeros((2, n_cells + 1)),
                bend_bound=np.zeros(2),
                curvature_bound=np.zeros(2),
                constants=consts,
                enable_planes=True,
                plane_trigger=0.01,
                plane_pad=0.0,
            )
            assert res_skew.wire_lower < 0.0
            assert res_skew.plane_retried > 0
            assert res_skew.plane_wire_lower is not None
            assert res_skew.plane_wire_lower > res_skew.wire_lower
            assert res_skew.plane_wire_lower > 0.0
            assert abs(res_skew.plane_wire_lower - (0.025 - 0.020)) < 1.0e-12

            # 3. True crossing swept collision (z swaps -0.025 -> +0.025): 0 in conv(pts) -> <= 0!
            base_cross0, blocks_cross0 = _line_curve_set(
                np.array([[1.2, 0.0, -0.025], [1.55, -0.40, 0.0]], dtype=np.float64),
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
                n_segs=n_segs,
                degree=degree,
                total_length=length,
            )
            base_cross1, blocks_cross1 = _line_curve_set(
                np.array([[1.2, 0.0, 0.025], [1.55, -0.40, 0.0]], dtype=np.float64),
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
                n_segs=n_segs,
                degree=degree,
                total_length=length,
            )
            res_cross = ev.evaluate_swept(
                tid, base_cross0, blocks_cross0, base_cross1, blocks_cross1,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=np.full((2, n_cells + 1), 0.06),
                accel_bound=np.zeros((2, n_cells + 1)),
                bend_bound=np.zeros(2),
                curvature_bound=np.zeros(2),
                constants=consts,
                enable_planes=True,
                plane_trigger=0.01,
                plane_pad=0.0,
            )
            assert res_cross.wire_lower <= 0.0
            assert res_cross.plane_wire_lower is not None
            assert res_cross.plane_wire_lower <= 0.0

    def test_max_relative_speed_active_layer_bound(self) -> None:
        n_cells, n_segs, degree = 32, 2, 4
        length = 2.0
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        # Two parallel wires moving apart in y by dy = 0.012 across [0, 1]
        dirs = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        base0, blocks0 = _line_curve_set(
            np.array([[1.5, 0.0, 0.0], [1.5, 0.040, 0.0]], dtype=np.float64),
            dirs, n_segs=n_segs, degree=degree, total_length=length,
        )
        base1, blocks1 = _line_curve_set(
            np.array([[1.5, 0.0, 0.0], [1.5, 0.052, 0.0]], dtype=np.float64),
            dirs, n_segs=n_segs, degree=degree, total_length=length,
        )
        anchors = np.array([[1.2, 0.0, 0.0], [1.2, 0.04, 0.0]], dtype=np.float64)
        sp = np.full((2, n_cells + 1), 0.02, dtype=np.float64)
        acc = np.full((2, n_cells + 1), 0.002, dtype=np.float64)
        curv = np.array([0.1, 0.15], dtype=np.float64)
        pad = 1.0e-4
        consts_in = _default_constants(ds, pad=pad, diameter=0.02, layer=0.05)

        with SweptPolylineClearanceCpu() as ev:
            tid = ev.upload_interpolation_table(seg_idx, weights)
            res_in = ev.evaluate_swept(
                tid, base0, blocks0, base1, blocks1,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=np.zeros(2), curvature_bound=curv,
                constants=consts_in,
            )
            # Inside active layer (h < 0.05): rate = 0.012, arc = 0.25*ds^2, acc_sum = 0.004
            arc = (0.1 + 0.15) * (ds * ds)
            expected_spd = 0.012 + arc * 0.25 + 0.004 * 0.5 + 4.0 * pad
            assert abs(res_in.max_relative_speed - expected_spd) < 1.0e-14

            # Outside active layer (wire gap 0.50 >> layer 0.05): max_relative_speed == 0.0
            base_far0, blocks_far0 = _line_curve_set(
                np.array([[1.5, 0.0, 0.0], [1.5, 0.50, 0.0]], dtype=np.float64),
                dirs, n_segs=n_segs, degree=degree, total_length=length,
            )
            base_far1, blocks_far1 = _line_curve_set(
                np.array([[1.5, 0.0, 0.0], [1.5, 0.512, 0.0]], dtype=np.float64),
                dirs, n_segs=n_segs, degree=degree, total_length=length,
            )
            res_far = ev.evaluate_swept(
                tid, base_far0, blocks_far0, base_far1, blocks_far1,
                active_ids=np.array([0, 1], dtype=np.int32),
                anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=np.zeros(2), curvature_bound=curv,
                constants=consts_in,
            )
            assert res_far.max_relative_speed == 0.0

    def test_d610_lean_witness_rounding_safety_cpu(self) -> None:
        with SweptPolylineClearanceCpu() as cpu:
            for name, start, end, ds, diam, params in _lean_d609_witness_cases():
                stop = start if end is None else end
                square = _exact_witness_squared(start, stop, params)
                corners = np.array(
                    [a - b for X in (start, stop) for a in X[0] for b in X[1]],
                    dtype=np.float64,
                )
                supp = support_8corners_cpu(corners)
                assert _is_admissible(supp, 0.0, square), (name, "support", supp)

                base, retry = _eval_single_segment_pair(
                    cpu, start, end, ds, diameter=diam, both_modes=True
                )
                assert base.evaluated_boxes == 1 and retry.evaluated_boxes == 1
                assert base.plane_retried == 0 and retry.plane_retried == 1
                assert min(base.capsule_margin, base.anchor_margin) > 0.0
                assert base.wire_lower == retry.wire_lower
                assert retry.plane_wire_lower is not None

                assert _is_admissible(base.wire_lower, diam, square), (name, "centroid", base)
                assert _is_admissible(retry.plane_wire_lower, diam, square), (name, "retry", retry)
                upper = F(base.wire_upper) + F(diam)
                assert upper >= 0 and upper**2 >= square, (name, "upper", base.wire_upper)
                if square > F(diam) ** 2:
                    assert retry.plane_wire_lower > 0.0, (name, "separates", retry)

    def test_d610_adversarial_rounding_edge_cases_cpu(self) -> None:
        with SweptPolylineClearanceCpu() as cpu:
            # 1. sqrt(3) corner distance (where fl(sqrt(3))^2 < 3) and exact hi_d == 0.0 (-diam).
            # Closest corner difference is (1, 1, 1) -> exact squared distance = 3.
            seg_sqrt3 = np.array(
                [
                    [[10.0, 0.0, 0.0], [10.0, 0.0, -2.0]],
                    [[11.0, 1.0, 1.0], [11.0, 1.0, 3.0]],
                ],
                dtype=np.float64,
            )
            sq3 = _exact_witness_squared(seg_sqrt3, seg_sqrt3, (F(0), F(0), F(0)))
            assert sq3 == F(3)
            for diam in (0.0, 0.5):
                _, res3 = _eval_single_segment_pair(
                    cpu, seg_sqrt3, None, 2.0, diameter=diam, layer=4.0, plane_trigger=4.0
                )
                assert res3.evaluated_boxes == 1
                upper3 = F(res3.wire_upper) + F(diam)
                assert upper3 >= 0 and upper3**2 >= sq3
                assert abs(res3.wire_upper - (math.sqrt(3.0) - diam)) < 1.0e-14

            # Exact touching endpoint -> hi_d == 0.0 -> wire_upper == -diam exactly.
            seg_touch = np.array(
                [
                    [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]],
                    [[10.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
                ],
                dtype=np.float64,
            )
            diam_touch = 0.125
            _, res_touch = _eval_single_segment_pair(
                cpu, seg_touch, None, 1.0, diameter=diam_touch, layer=2.0, plane_trigger=2.0
            )
            assert res_touch.evaluated_boxes == 1
            assert res_touch.wire_upper == -diam_touch
            assert res_touch.wire_lower <= 0.0
            assert res_touch.plane_wire_lower is not None and res_touch.plane_wire_lower <= 0.0

            # 2. Non-zero curv/acc/pad/plane_pad sub-ULP rounding-up cost check.
            # Distance between segments is exactly 1.0; diam = 1.0 plus sub-ULP costs
            # would be swallowed by RN float64 addition if not rounded upward.
            seg_unit = np.array(
                [
                    [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]],
                    [[10.0, 0.0, 1.0], [11.0, 0.0, 1.0]],
                ],
                dtype=np.float64,
            )
            ds_u = 1.0
            diam_u = 1.0
            pad_u = 2.0**-54
            ppad_u = 2.0**-53
            curv_u = (2.0**-53, 2.0**-53)
            acc_u = (2.0**-53, 2.0**-53)
            base_u, retry_u = _eval_single_segment_pair(
                cpu,
                seg_unit,
                None,
                ds_u,
                diameter=diam_u,
                pad=pad_u,
                plane_pad=ppad_u,
                curvature=curv_u,
                accel=acc_u,
                layer=2.0,
                plane_trigger=2.0,
                both_modes=True,
            )
            slack_exact = (
                (F(curv_u[0]) + F(curv_u[1])) * F(ds_u) ** 2 * F(1, 8)
                + (F(acc_u[0]) + F(acc_u[1])) * F(1, 8)
                + F(diam_u)
                + 2 * F(pad_u)
            )
            plane_cost_exact = slack_exact + F(ppad_u)
            assert base_u.wire_lower < 0.0
            assert retry_u.plane_wire_lower is not None and retry_u.plane_wire_lower < 0.0
            assert _is_admissible(base_u.wire_lower, slack_exact, F(1))
            assert _is_admissible(retry_u.plane_wire_lower, plane_cost_exact, F(1))

            # 3. Cancelled large-offset crossing segments (1e8 offset & span, 1e-3 z-gap).
            off = 1.0e8
            gap = 1.0e-3
            seg_big = np.array(
                [
                    [[off - 1.0e8, off, 0.0], [off + 1.0e8, off, 0.0]],
                    [[off, off - 1.0e8, gap], [off, off + 1.0e8, gap]],
                ],
                dtype=np.float64,
            )
            sq_big = _exact_witness_squared(seg_big, seg_big, (F(1, 2), F(1, 2), F(0)))
            assert sq_big == F(gap) ** 2
            diam_over = math.nextafter(gap, math.inf)
            base_bo, retry_bo = _eval_single_segment_pair(
                cpu, seg_big, None, 2.0e8, diameter=diam_over, layer=1.0, plane_trigger=1.0,
                both_modes=True,
            )
            assert base_bo.evaluated_boxes == 1 and retry_bo.plane_retried == 1
            assert retry_bo.plane_wire_lower is not None and retry_bo.plane_wire_lower <= 0.0
            assert _is_admissible(base_bo.wire_lower, diam_over, sq_big)
            assert _is_admissible(retry_bo.plane_wire_lower, diam_over, sq_big)

            diam_sep = 5.0e-4
            _, retry_bs = _eval_single_segment_pair(
                cpu, seg_big, None, 2.0e8, diameter=diam_sep, layer=1.0, plane_trigger=1.0
            )
            assert retry_bs.plane_wire_lower is not None and retry_bs.plane_wire_lower > 0.0
            assert _is_admissible(retry_bs.plane_wire_lower, diam_sep, sq_big)

            # 4. Tiny subnormal scale (~1e-315): sound, finite, zero warnings.
            sub = 1.0e-315
            seg_sub = np.array(
                [
                    [[-sub, 0.0, 0.0], [sub, 0.0, 0.0]],
                    [[0.0, -sub, sub], [0.0, sub, sub]],
                ],
                dtype=np.float64,
            )
            sq_sub = _exact_witness_squared(seg_sub, seg_sub, (F(1, 2), F(1, 2), F(0)))
            assert sq_sub == F(sub) ** 2
            diam_sub = 2.0 * sub
            base_sub, retry_sub = _eval_single_segment_pair(
                cpu,
                seg_sub,
                None,
                2.0 * sub,
                diameter=diam_sub,
                layer=1.0,
                plane_trigger=1.0,
                capsule_half_len=0.0,
                capsule_radius=0.0,
                both_modes=True,
            )
            assert base_sub.evaluated_boxes == 1 and retry_sub.plane_retried == 1
            assert math.isfinite(base_sub.wire_lower) and math.isfinite(base_sub.wire_upper)
            assert retry_sub.plane_wire_lower is not None
            assert math.isfinite(retry_sub.plane_wire_lower)
            assert base_sub.wire_lower <= 0.0 and retry_sub.plane_wire_lower <= 0.0
            assert _is_admissible(base_sub.wire_lower, diam_sub, sq_sub)
            assert _is_admissible(retry_sub.plane_wire_lower, diam_sub, sq_sub)
            upper_sub = F(base_sub.wire_upper) + F(diam_sub)
            assert upper_sub >= 0 and upper_sub**2 >= sq_sub

            # 5. Extreme 1e160 and 1e307 crossing scales (+ 1e308 overflowing support_8corners).
            for s_ext in (1.0e160, 1.0e307):
                seg_ext_0 = np.array(
                    [
                        [[-s_ext, 0.0, -0.01 * s_ext], [s_ext, 0.0, -0.01 * s_ext]],
                        [[0.0, -s_ext, 0.0], [0.0, s_ext, 0.0]],
                    ],
                    dtype=np.float64,
                )
                seg_ext_1 = np.array(
                    [
                        [[-s_ext, 0.0, 0.01 * s_ext], [s_ext, 0.0, 0.01 * s_ext]],
                        [[0.0, -s_ext, 0.0], [0.0, s_ext, 0.0]],
                    ],
                    dtype=np.float64,
                )
                _, retry_ext = _eval_single_segment_pair(
                    cpu,
                    seg_ext_0,
                    seg_ext_1,
                    2.0 * s_ext,
                    diameter=0.001 * s_ext,
                    layer=0.05 * s_ext,
                    plane_trigger=0.05 * s_ext,
                    capsule_half_len=0.0,
                    capsule_radius=0.0,
                )
                assert retry_ext.evaluated_boxes == 1 and retry_ext.plane_retried == 1
                assert retry_ext.wire_lower <= 0.0
                assert retry_ext.plane_wire_lower is not None
                assert retry_ext.plane_wire_lower <= 0.0

            cross_308 = np.array(
                [
                    [a * 1.0e308, b * 1.0e308, c * 1.0e308]
                    for a in (-1.0, 1.0)
                    for b in (-1.0, 1.0)
                    for c in (-1.0, 1.0)
                ],
                dtype=np.float64,
            )
            assert support_8corners_cpu(cross_308) == 0.0

    def test_d611_lean_bounds_filters_and_1e308_broadphase_cpu(self) -> None:
        bounds_cases = _lean_d611_bounds_cases()
        filter_cases = _lean_d611_filter_cases()
        assert len(bounds_cases) == 36
        assert len(filter_cases) == 22

        with SweptPolylineClearanceCpu() as cpu:
            for case in bounds_cases:
                _assert_lean_case_valid(cpu, case, inspect_filter=False)
            for case in filter_cases:
                _assert_lean_case_valid(cpu, case, inspect_filter=True)

            # 1e308 midpoint non-overflow (1.0e308 + 1.2e308 overflows float64,
            # while 0.5*a + 0.5*b = 1.1e308 stays finite) and AABB +inf broadphase safety.
            for seg0, seg1, ds, diam, layer, exp_boxes, exp_colliding in _extreme_1e308_cases():
                base, retry = _eval_single_segment_pair(
                    cpu,
                    seg0,
                    seg1,
                    ds,
                    diameter=diam,
                    layer=layer,
                    plane_trigger=layer,
                    capsule_half_len=0.0,
                    capsule_radius=0.0,
                    both_modes=True,
                )
                assert base.evaluated_boxes == exp_boxes
                assert retry.evaluated_boxes == exp_boxes
                if exp_colliding:
                    assert base.wire_lower <= 0.0
                    assert retry.plane_wire_lower is not None and retry.plane_wire_lower <= 0.0

    def test_d614_rotate612_both_endpoint_accel_and_broadphase_cpu(self) -> None:
        with SweptPolylineClearanceCpu() as cpu:
            _assert_rotate612_and_broadphase_valid(cpu)

    def test_d614_swept612_middle_hinge_crossing_cpu(self) -> None:
        with SweptPolylineClearanceCpu() as cpu:
            _assert_swept612_middle_hinge_valid(cpu)

    def test_d614_vertex_reversal_invariance_heterogeneous_bounds_cpu(self) -> None:
        with SweptPolylineClearanceCpu() as cpu:
            _assert_vertex_reversal_invariance_valid(cpu)

    def test_d614_static_tiny_overlap_capsule_and_anchor_pad_zero_cpu(self) -> None:
        with SweptPolylineClearanceCpu() as cpu:
            _assert_static_capsule_anchor_tiny_overlap_valid(cpu)


def _pack_piecewise_linear_exact(
    pts: np.ndarray,
    ds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack exact piecewise-linear polylines of shape ``(M, N+1, 3)`` into Legendre inputs."""
    n_wires, n_pts, dim = pts.shape
    assert dim == 3 and n_pts >= 2
    n_cells = n_pts - 1
    seg_idx = np.array([*range(n_cells), n_cells - 1], dtype=np.int32)
    weights = np.zeros((n_pts, 1), dtype=np.float64)
    weights[-1, 0] = ds
    base = np.ascontiguousarray(pts, dtype=np.float64)
    blocks = np.zeros((n_wires, n_cells, 1, 3), dtype=np.float64)
    blocks[:, -1, 0, :] = (pts[:, -1, :] - pts[:, -2, :]) / ds
    got = eval_piecewise_legendre_cpu(base, blocks, seg_idx, weights)
    assert np.array_equal(got, pts)
    return base, blocks, seg_idx, weights


def _assert_rotate612_and_broadphase_valid(
    ev: SweptPolylineClearanceCpu | SweptPolylineClearanceGpu,
    *,
    ref_ev: SweptPolylineClearanceCpu | None = None,
) -> None:
    """Verify exact D612 rotate612 moving-rod reproducer and x0 == x1 broadphase retention."""
    ds = 0.25
    diam = 2.0**-10  # 0.0009765625
    gap_y = 2.0**-9  # 0.001953125
    # Verify exact analytic crossing time t* ~= 0.26611244 where theta(t) = 0.08*t*(1-t)
    # intersects fixed rod 1 at (64.125, 2^-9, 0) with true surface gap -2^-10.
    theta_hit = math.atan2(gap_y, 0.125)
    t_hit = 0.5 * (1.0 - math.sqrt(1.0 - 4.0 * (theta_hit / 0.08)))
    assert abs(t_hit - 0.26611244) < 1.0e-7
    assert 0.125 / math.cos(theta_hit) < ds
    # Max tip speed = 0.25 * 0.08 = 0.020 <= 0.021;
    # max tip accel <= 0.25 * (0.16 + 0.08^2) = 0.0416 <= 0.042.
    assert 0.25 * 0.08 <= 0.021
    assert 0.25 * (0.16 + 0.08**2) <= 0.042

    seg_tip_first = np.array(
        [
            [[64.25, 0.0, 0.0], [64.0, 0.0, 0.0]],
            [[64.125, gap_y, -0.125], [64.125, gap_y, 0.125]],
        ],
        dtype=np.float64,
    )
    seg_reversed = np.array([seg_tip_first[0, ::-1], seg_tip_first[1]], dtype=np.float64)
    variants = (
        ("tip_first", seg_tip_first, [[0.021, 0.0], [0.0, 0.0]], [[0.042, 0.0], [0.0, 0.0]]),
        ("reversed", seg_reversed, [[0.0, 0.021], [0.0, 0.0]], [[0.0, 0.042], [0.0, 0.0]]),
        ("uniform_acc", seg_tip_first, [[0.021, 0.0], [0.0, 0.0]], [[0.042, 0.042], [0.0, 0.0]]),
    )
    consts = {
        "ds": ds,
        "pad": 0.0,
        "diameter": diam,
        "layer": 0.05,
        "capsule_half_len": 1.0,
        "capsule_radius": 0.1,
        "anchor_clearance": 0.0,
    }
    expected_bound = gap_y - diam - 0.125 * 0.042  # -0.0042734375

    recorded: dict[tuple[str, bool], SweptClearanceResult] = {}
    for label, pts, sp_list, acc_list in variants:
        b0, k0, seg_idx, weights = _pack_piecewise_linear_exact(pts, ds)
        tid = ev.upload_interpolation_table(seg_idx, weights)
        tid_ref = ref_ev.upload_interpolation_table(seg_idx, weights) if ref_ev is not None else -1
        sp = np.array(sp_list, dtype=np.float64)
        acc = np.array(acc_list, dtype=np.float64)
        for enable_planes in (False, True):
            kw: dict[str, object] = dict(
                active_ids=np.arange(2, dtype=np.int32),
                anchors=pts[:, 0],
                speed_cover=sp,
                accel_bound=acc,
                bend_bound=np.zeros(2, dtype=np.float64),
                curvature_bound=np.zeros(2, dtype=np.float64),
                constants=consts,
                enable_planes=enable_planes,
                plane_trigger=0.05,
                plane_pad=0.0,
            )
            res = ev.evaluate_swept(tid, b0, k0, b0, k0, **kw)  # type: ignore[arg-type]
            assert res.evaluated_boxes == 1, (label, enable_planes)
            assert res.wire_lower <= expected_bound, (label, enable_planes, res)
            assert abs(res.wire_lower - expected_bound) < 1.0e-12, (label, enable_planes, res)
            if enable_planes:
                assert res.plane_retried == 1
                assert res.plane_wire_lower is not None
                assert res.plane_wire_lower <= expected_bound
                assert abs(res.plane_wire_lower - expected_bound) < 1.0e-12
            if ref_ev is not None:
                res_ref = ref_ev.evaluate_swept(tid_ref, b0, k0, b0, k0, **kw)  # type: ignore[arg-type]
                _assert_results_parity(res, res_ref, atol=0.0)
            recorded[(label, enable_planes)] = res

    for enable_planes in (False, True):
        r_tf = recorded[("tip_first", enable_planes)]
        r_rv = recorded[("reversed", enable_planes)]
        r_un = recorded[("uniform_acc", enable_planes)]
        assert r_tf.wire_lower == r_rv.wire_lower == r_un.wire_lower
        assert r_tf.plane_wire_lower == r_rv.plane_wire_lower == r_un.plane_wire_lower

    # Broad-phase curved-motion retention when x0 == x1, speed_cover == 0.0, and static gap
    # (0.004) strictly exceeds diam (0.001) + layer (0.001) + 2*(0.5*ds) (0.001):
    # cell_r must still inflate by 0.125 * max(acc[i], acc[i+1]) = 0.005 so the crossing pair
    # is never pruned by AABB or sphere screening.
    ds_bp = 0.001
    pts_bp = np.array(
        [
            [[64.0, 0.0, 0.0], [64.0 + ds_bp, 0.0, 0.0]],
            [[64.0, 0.004, 0.0], [64.0 + ds_bp, 0.004, 0.0]],
        ],
        dtype=np.float64,
    )
    b_bp, k_bp, seg_bp, w_bp = _pack_piecewise_linear_exact(pts_bp, ds_bp)
    tid_bp = ev.upload_interpolation_table(seg_bp, w_bp)
    tid_bp_ref = ref_ev.upload_interpolation_table(seg_bp, w_bp) if ref_ev is not None else -1
    consts_bp = {
        "ds": ds_bp,
        "pad": 0.0,
        "diameter": 0.001,
        "layer": 0.001,
        "capsule_half_len": 1.0,
        "capsule_radius": 0.1,
        "anchor_clearance": 0.0,
    }
    for acc_row in ([0.040, 0.0], [0.0, 0.040]):
        acc_bp = np.array([acc_row, [0.0, 0.0]], dtype=np.float64)
        for enable_planes in (False, True):
            kw_bp: dict[str, object] = dict(
                active_ids=np.arange(2, dtype=np.int32),
                anchors=np.array([[60.0, 0.0, 0.0], [60.0, 0.004, 0.0]], dtype=np.float64),
                speed_cover=np.zeros((2, 2), dtype=np.float64),
                accel_bound=acc_bp,
                bend_bound=np.zeros(2, dtype=np.float64),
                curvature_bound=np.zeros(2, dtype=np.float64),
                constants=consts_bp,
                enable_planes=enable_planes,
                plane_trigger=0.001,
                plane_pad=0.0,
            )
            res_bp = ev.evaluate_swept(tid_bp, b_bp, k_bp, b_bp, k_bp, **kw_bp)  # type: ignore[arg-type]
            assert res_bp.evaluated_boxes == 1
            assert res_bp.wire_lower <= -0.002
            if enable_planes:
                assert res_bp.plane_retried == 1
                assert res_bp.plane_wire_lower is not None and res_bp.plane_wire_lower <= -0.002
            if ref_ev is not None:
                res_bp_ref = ref_ev.evaluate_swept(
                    tid_bp_ref, b_bp, k_bp, b_bp, k_bp, **kw_bp  # type: ignore[arg-type]
                )
                _assert_results_parity(res_bp, res_bp_ref, atol=0.0)


def _assert_swept612_middle_hinge_valid(
    ev: SweptPolylineClearanceCpu | SweptPolylineClearanceGpu,
    *,
    ref_ev: SweptPolylineClearanceCpu | None = None,
) -> None:
    """Verify D612 swept612 two-cell fixed-ends moving-middle-hinge crossing reproducer."""
    ds = 0.125  # 2 cells * 0.125 = 0.25 <= SELF_ARC_EXCLUSION (0.25), isolating cross-wire pair
    diam = 2.0**-10  # 0.0009765625
    gap_y = 2.0**-9  # 0.001953125
    # Two-cell polyline (3 vertices, total length 0.25): ends (0 and 2) are fixed; middle hinge
    # (vertex 1) moves along y(t) = A * t * (1 - t) and returns to 0 at t = 1 (x0 == x1).
    # Fixed wire 1 crosses cell 1 midpoint (x = 64.1875, y = 2^-9) at t* = 0.22568223 where
    # 0.5 * y_hinge(t*) = 2^-9 -> A = 2^-8 / (t*(1-t*)) ~= 0.02235339.
    t_cross = 0.22568223
    a_hinge = (2.0 * gap_y) / (t_cross * (1.0 - t_cross))
    v_bound = 0.023  # >= a_hinge ~= 0.02235
    acc_hinge = 0.045  # >= 2 * a_hinge ~= 0.04471
    assert a_hinge <= v_bound and 2.0 * a_hinge <= acc_hinge

    # Wire 0 forward: v0=(64.0,0,0) --cell 0-- v1=(64.125,0,0) --cell 1-- v2=(64.25,0,0)
    # Fixed wire 1 cell 0 crosses cell 1 midpoint symmetrically at x = 64.1875, y = 2^-9,
    # z in [-0.0625, +0.0625] (centroid aligned with y so buggy D612 reported +2^-10 > 0).
    pts_fwd = np.array(
        [
            [[64.0, 0.0, 0.0], [64.125, 0.0, 0.0], [64.25, 0.0, 0.0]],
            [[64.1875, gap_y, -0.0625], [64.1875, gap_y, 0.0625], [64.1875, gap_y, 0.1875]],
        ],
        dtype=np.float64,
    )
    pts_rev = np.array([pts_fwd[0, ::-1], pts_fwd[1]], dtype=np.float64)
    sp = np.array([[0.0, v_bound, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    acc = np.array([[0.0, acc_hinge, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    consts = {
        "ds": ds,
        "pad": 0.0,
        "diameter": diam,
        "layer": 0.05,
        "capsule_half_len": 1.0,
        "capsule_radius": 0.1,
        "anchor_clearance": 0.0,
    }
    expected_bound = gap_y - diam - 0.125 * acc_hinge  # -0.0046484375

    out: dict[tuple[str, bool], SweptClearanceResult] = {}
    for label, pts in (("fwd", pts_fwd), ("rev", pts_rev)):
        b0, k0, seg_idx, weights = _pack_piecewise_linear_exact(pts, ds)
        tid = ev.upload_interpolation_table(seg_idx, weights)
        tid_ref = ref_ev.upload_interpolation_table(seg_idx, weights) if ref_ev is not None else -1
        for enable_planes in (False, True):
            kw: dict[str, object] = dict(
                active_ids=np.arange(2, dtype=np.int32),
                anchors=np.array([[60.0, 0.0, 0.0], [60.0, gap_y, -0.25]], dtype=np.float64),
                speed_cover=sp,
                accel_bound=acc,
                bend_bound=np.zeros(2, dtype=np.float64),
                curvature_bound=np.zeros(2, dtype=np.float64),
                constants=consts,
                enable_planes=enable_planes,
                plane_trigger=0.05,
                plane_pad=0.0,
            )
            res = ev.evaluate_swept(tid, b0, k0, b0, k0, **kw)  # type: ignore[arg-type]
            assert res.evaluated_boxes >= 1
            assert res.wire_lower <= expected_bound
            assert abs(res.wire_lower - expected_bound) < 1.0e-12
            if enable_planes:
                assert res.plane_retried >= 1
                assert res.plane_wire_lower is not None
                assert res.plane_wire_lower <= expected_bound
                assert abs(res.plane_wire_lower - expected_bound) < 1.0e-12
            if ref_ev is not None:
                res_ref = ref_ev.evaluate_swept(tid_ref, b0, k0, b0, k0, **kw)  # type: ignore[arg-type]
                _assert_results_parity(res, res_ref, atol=0.0)
            out[(label, enable_planes)] = res

    for enable_planes in (False, True):
        lo_fwd = out[("fwd", enable_planes)].wire_lower
        lo_rev = out[("rev", enable_planes)].wire_lower
        assert abs(lo_fwd - lo_rev) < 1.0e-14
        if enable_planes:
            assert out[("fwd", True)].plane_wire_lower is not None
            assert out[("rev", True)].plane_wire_lower is not None
            assert (
                abs(
                    out[("fwd", True)].plane_wire_lower
                    - out[("rev", True)].plane_wire_lower
                )
                < 1.0e-14
            )


def _assert_vertex_reversal_invariance_valid(
    ev: SweptPolylineClearanceCpu | SweptPolylineClearanceGpu,
    *,
    ref_ev: SweptPolylineClearanceCpu | None = None,
) -> None:
    """Verify full vertex-reversal invariance under heterogeneous per-vertex speed/accel."""
    n_cells = 6
    ds = 0.03125  # 2^-5: total length 0.1875 <= SELF_ARC_EXCLUSION (0.25), exact dyadic ds
    s = np.arange(n_cells + 1, dtype=np.float64) * ds
    pts0 = np.stack(
        (
            np.stack((10.0 + s, 0.006 * np.sin(8.0 * s), 0.005 * np.cos(7.0 * s)), axis=1),
            np.stack((10.0 + s, 0.045 + 0.005 * np.cos(9.0 * s), -0.004 * np.sin(8.0 * s)), axis=1),
        ),
        axis=0,
    )
    pts1 = pts0.copy()
    pts1[0, :, 1] += 0.004 * (s / (n_cells * ds))
    pts1[0, :, 2] -= 0.003 * (1.0 - s / (n_cells * ds))
    pts1[1, :, 1] -= 0.005 * np.sin(math.pi * s / (n_cells * ds))
    pts1[1, :, 2] += 0.002 * (s / (n_cells * ds))

    sp_base = np.array(
        [
            [0.025, 0.004, 0.018, 0.001, 0.014, 0.002, 0.009],
            [0.003, 0.021, 0.005, 0.019, 0.002, 0.016, 0.007],
        ],
        dtype=np.float64,
    )
    acc_base = np.array(
        [
            [0.044, 0.002, 0.031, 0.000, 0.019, 0.005, 0.001],
            [0.001, 0.037, 0.004, 0.028, 0.000, 0.022, 0.003],
        ],
        dtype=np.float64,
    )
    anchors = np.array([[8.0, 0.0, 0.0], [8.0, 0.5, 0.0]], dtype=np.float64)
    bend = np.array([0.4, 0.35], dtype=np.float64)
    curv = np.array([0.12, 0.08], dtype=np.float64)
    consts = _default_constants(ds, pad=1.0e-5, diameter=0.015, layer=0.08)

    for enable_planes in (False, True):
        baseline: SweptClearanceResult | None = None
        for rev0 in (False, True):
            for rev1 in (False, True):
                p0 = pts0.copy()
                p1 = pts1.copy()
                sp = sp_base.copy()
                acc = acc_base.copy()
                if rev0:
                    p0[0] = p0[0, ::-1]
                    p1[0] = p1[0, ::-1]
                    sp[0] = sp[0, ::-1]
                    acc[0] = acc[0, ::-1]
                if rev1:
                    p0[1] = p0[1, ::-1]
                    p1[1] = p1[1, ::-1]
                    sp[1] = sp[1, ::-1]
                    acc[1] = acc[1, ::-1]

                b0, k0, seg_idx, weights = _pack_piecewise_linear_exact(p0, ds)
                b1, k1, _, _ = _pack_piecewise_linear_exact(p1, ds)
                tid = ev.upload_interpolation_table(seg_idx, weights)
                kw: dict[str, object] = dict(
                    active_ids=np.arange(2, dtype=np.int32),
                    anchors=anchors,
                    speed_cover=sp,
                    accel_bound=acc,
                    bend_bound=bend,
                    curvature_bound=curv,
                    constants=consts,
                    enable_planes=enable_planes,
                    plane_trigger=0.08,
                    plane_pad=1.0e-6,
                )
                res = ev.evaluate_swept(tid, b0, k0, b1, k1, **kw)  # type: ignore[arg-type]
                if ref_ev is not None:
                    tid_ref = ref_ev.upload_interpolation_table(seg_idx, weights)
                    res_ref = ref_ev.evaluate_swept(tid_ref, b0, k0, b1, k1, **kw)  # type: ignore[arg-type]
                    _assert_results_parity(res, res_ref, atol=0.0)
                if baseline is None:
                    baseline = res
                    assert res.evaluated_boxes > 0
                    assert res.max_relative_speed > 0.0
                else:
                    assert res.leaf_pairs == baseline.leaf_pairs
                    assert res.evaluated_boxes == baseline.evaluated_boxes
                    assert res.capsule_margin == baseline.capsule_margin
                    assert res.anchor_margin == baseline.anchor_margin
                    assert res.wire_upper == baseline.wire_upper
                    assert abs(res.max_relative_speed - baseline.max_relative_speed) <= 1.0e-14
                    assert abs(res.wire_lower - baseline.wire_lower) <= 1.0e-14
                    if enable_planes:
                        assert res.plane_wire_lower is not None
                        assert baseline.plane_wire_lower is not None
                        assert abs(res.plane_wire_lower - baseline.plane_wire_lower) <= 1.0e-14


def _assert_static_capsule_anchor_tiny_overlap_valid(
    ev: SweptPolylineClearanceCpu | SweptPolylineClearanceGpu,
    *,
    ref_ev: SweptPolylineClearanceCpu | None = None,
    check_zero_ulp_parity: bool = True,
) -> None:
    """Verify static capsule and foreign-anchor margins never certify > 0 on genuine overlaps."""
    def _eval_case(
        pts: np.ndarray,
        anchors: np.ndarray,
        sp: np.ndarray,
        ds: float,
        *,
        diameter: float,
        capsule_half_len: float,
        capsule_radius: float,
        anchor_clearance: float,
    ) -> SweptClearanceResult:
        b0, k0, seg_idx, weights = _pack_piecewise_linear_exact(pts, ds)
        tid = ev.upload_interpolation_table(seg_idx, weights)
        consts = {
            "ds": ds,
            "pad": 0.0,
            "diameter": diameter,
            "layer": 0.1,
            "capsule_half_len": capsule_half_len,
            "capsule_radius": capsule_radius,
            "anchor_clearance": anchor_clearance,
        }
        kw: dict[str, object] = dict(
            active_ids=np.arange(2, dtype=np.int32),
            anchors=anchors,
            speed_cover=sp,
            accel_bound=np.zeros((2, 2), dtype=np.float64),
            bend_bound=np.zeros(2, dtype=np.float64),
            curvature_bound=np.zeros(2, dtype=np.float64),
            constants=consts,
            enable_planes=False,
        )
        res = ev.evaluate_swept(tid, b0, k0, None, None, **kw)  # type: ignore[arg-type]
        if ref_ev is not None:
            tid_ref = ref_ev.upload_interpolation_table(seg_idx, weights)
            res_ref = ref_ev.evaluate_swept(tid_ref, b0, k0, None, None, **kw)  # type: ignore[arg-type]
            if check_zero_ulp_parity:
                _assert_results_parity(res, res_ref, atol=0.0)
        return res

    # 1. Capsule radial sqrt(5) overlap (unrounded D612 returned +8.33e-17 > 0):
    ds_1 = 0.25
    pts_1 = np.array(
        [
            [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0 + ds_1]],
            [[10.0, 1.0, 2.0], [10.0, 1.0, 2.0 + ds_1]],
        ],
        dtype=np.float64,
    )
    r_cap_1 = 2.0
    diam_1 = 0.22213595499957944
    req_1 = F(r_cap_1) + F(0.5) * F(diam_1) + F(0.5) * F(ds_1)
    assert req_1**2 > F(5)
    res_1 = _eval_case(
        pts_1,
        np.array([[0.0, 10.0, 2.0], [10.0, 10.0, 2.0]], dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
        ds_1,
        diameter=diam_1,
        capsule_half_len=0.5,
        capsule_radius=r_cap_1,
        anchor_clearance=0.0,
    )
    assert res_1.capsule_margin <= 0.0
    assert _is_admissible(res_1.capsule_margin, req_1, F(5))

    # 2. Capsule axial clamping overlap (unrounded D612 returned +2.78e-17 > 0):
    px_2 = 1.0 + 2.0**-52
    L_2 = 2.0**-54
    r_cap_2 = 0.875
    diam_2 = 7.0 * 2.0**-54
    exact_ax_2 = F(px_2) - F(L_2)
    req_2 = F(r_cap_2) + F(0.5) * F(diam_2) + F(0.5) * F(ds_1)
    assert req_2 > exact_ax_2
    pts_2 = np.array(
        [
            [[px_2, 0.0, 0.0], [px_2 + ds_1, 0.0, 0.0]],
            [[10.0, 0.0, 0.0], [10.0 + ds_1, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    res_2 = _eval_case(
        pts_2,
        np.array([[0.0, 10.0, 0.0], [10.0, 10.0, 0.0]], dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
        ds_1,
        diameter=diam_2,
        capsule_half_len=L_2,
        capsule_radius=r_cap_2,
        anchor_clearance=0.0,
    )
    assert res_2.capsule_margin <= 0.0
    assert _is_admissible(res_2.capsule_margin, req_2, exact_ax_2**2)

    # 3. Capsule sub-ULP speed_cover swallow overlap (0.5*ds + 2^-55 rounds to 0.5*ds in RN):
    pts_3 = np.array(
        [
            [[0.0, 1.0, 0.0], [0.0, 1.0 + ds_1, 0.0]],
            [[10.0, 1.0, 0.0], [10.0, 1.0 + ds_1, 0.0]],
        ],
        dtype=np.float64,
    )
    sp_sub = 2.0**-55
    req_3 = F(0.875) + F(0.5) * F(ds_1) + F(sp_sub)
    assert req_3 > F(1)
    res_3 = _eval_case(
        pts_3,
        np.array([[0.0, 10.0, 0.0], [10.0, 10.0, 0.0]], dtype=np.float64),
        np.full((2, 2), sp_sub, dtype=np.float64),
        ds_1,
        diameter=0.0,
        capsule_half_len=0.5,
        capsule_radius=0.875,
        anchor_clearance=0.0,
    )
    assert res_3.capsule_margin < 0.0
    assert _is_admissible(res_3.capsule_margin, req_3, F(1))

    # 4. Foreign-anchor endpoint-subtraction + cost rounding overlap
    #    (unrounded D612 returned +2.22e-16 > 0 on this genuine overlap):
    px_4 = 2.0 + 2.0**-51
    ax_4 = -5.0 * 2.0**-54
    ds_4 = 1.0
    ac_4 = 1.5
    diam_4 = 27.0 * 2.0**-55
    exact_dx_4 = F(px_4) - F(ax_4)
    req_4 = F(ac_4) + F(diam_4) + F(0.5) * F(ds_4)
    assert req_4 > exact_dx_4
    pts_4 = np.array(
        [
            [[px_4, 0.0, 0.0], [px_4 + ds_4, 0.0, 0.0]],
            [[10.0, 0.0, 0.0], [10.0 + ds_4, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    res_4 = _eval_case(
        pts_4,
        np.array([[0.0, 10.0, 0.0], [ax_4, 0.0, 0.0]], dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
        ds_4,
        diameter=diam_4,
        capsule_half_len=0.0,
        capsule_radius=0.0,
        anchor_clearance=ac_4,
    )
    assert res_4.anchor_margin <= 0.0
    assert _is_admissible(res_4.anchor_margin, req_4, exact_dx_4**2)

    # 5. Foreign-anchor sub-ULP speed_cover swallow overlap & exact tangency (must be <= 0.0):
    pts_5 = np.array(
        [
            [[1.0, 0.0, 0.0], [1.0 + ds_1, 0.0, 0.0]],
            [[10.0, 0.0, 0.0], [10.0 + ds_1, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    for sp_val in (0.0, 2.0**-55):
        req_5 = F(0.5) + F(0.375) + F(0.5) * F(ds_1) + F(sp_val)
        res_5 = _eval_case(
            pts_5,
            np.array([[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
            np.full((2, 2), sp_val, dtype=np.float64),
            ds_1,
            diameter=0.375,
            capsule_half_len=0.0,
            capsule_radius=0.6875,  # exact tangency for capsule: 0.6875 + 0.1875 + 0.125 == 1.0
            anchor_clearance=0.5,
        )
        assert res_5.capsule_margin <= 0.0
        assert res_5.anchor_margin <= 0.0
        assert _is_admissible(
            res_5.capsule_margin, F(0.6875) + F(0.1875) + F(0.5) * F(ds_1) + F(sp_val), F(1)
        )
        assert _is_admissible(res_5.anchor_margin, req_5, F(1))

    # 6. Positive separated control: both capsule & foreign anchor still certify strictly > 0:
    res_sep = _eval_case(
        pts_5,
        np.array([[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
        ds_1,
        diameter=0.1,
        capsule_half_len=0.0,
        capsule_radius=0.4,
        anchor_clearance=0.4,
    )
    assert res_sep.capsule_margin > 0.42
    assert res_sep.anchor_margin > 0.37
    assert _is_admissible(res_sep.capsule_margin, F(0.4) + F(0.05) + F(0.125), F(1))
    assert _is_admissible(res_sep.anchor_margin, F(0.4) + F(0.1) + F(0.125), F(1))

    # 7. Near-DBL_MAX norm-overflow foreign-anchor & capsule overlaps (ds = 0.0, pad = 0.0):
    #    norm3_safe overflows to +inf even though the exact Euclidean norm is ~1 ULP below
    #    DBL_MAX; returning unscaled DBL_MAX would give a false-positive anchor_margin > 0
    #    and inadmissible capsule_margin == 0.0.
    dbl_max = float(np.finfo(np.float64).max)
    seg_zero = np.array([0, 1], dtype=np.int32)
    w_zero = np.zeros((2, 1), dtype=np.float64)
    tid_zero = ev.upload_interpolation_table(seg_zero, w_zero)
    tid_zero_ref = ref_ev.upload_interpolation_table(seg_zero, w_zero) if ref_ev is not None else -1

    def _eval_zero_ds(
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        anchors: np.ndarray,
        *,
        capsule_radius: float,
        anchor_clearance: float,
    ) -> SweptClearanceResult:
        base_z = np.zeros((2, 3, 3), dtype=np.float64)
        base_z[0, 0] = p0
        base_z[0, 1] = p0
        base_z[1, 0] = p1
        base_z[1, 1] = p1
        blocks_z = np.zeros((2, 2, 1, 3), dtype=np.float64)
        consts_z = {
            "ds": 0.0,
            "pad": 0.0,
            "diameter": 0.0,
            "layer": 1.0,
            "capsule_half_len": 0.0,
            "capsule_radius": capsule_radius,
            "anchor_clearance": anchor_clearance,
        }
        kw_z: dict[str, object] = dict(
            active_ids=np.arange(2, dtype=np.int32),
            anchors=anchors,
            speed_cover=np.zeros((2, 2), dtype=np.float64),
            accel_bound=np.zeros((2, 2), dtype=np.float64),
            bend_bound=np.zeros(2, dtype=np.float64),
            curvature_bound=np.zeros(2, dtype=np.float64),
            constants=consts_z,
            enable_planes=False,
        )
        res_z = ev.evaluate_swept(tid_zero, base_z, blocks_z, None, None, **kw_z)  # type: ignore[arg-type]
        if ref_ev is not None:
            res_z_ref = ref_ev.evaluate_swept(
                tid_zero_ref, base_z, blocks_z, None, None, **kw_z  # type: ignore[arg-type]
            )
            if check_zero_ulp_parity:
                _assert_results_parity(res_z, res_z_ref, atol=0.0)
        return res_z

    a_max = (1.5158333121675953e+308, 8.214492426663374e+307, 5.090885174279789e+307)
    neg_a_max = (-a_max[0], -a_max[1], -a_max[2])
    b_max = tuple(math.nextafter(0.5 * math.ulp(c), 0.0) for c in a_max)
    ac_max = math.nextafter(dbl_max, 0.0)
    anc_sq_max = sum((F(c) - F(d)) ** 2 for c, d in zip(a_max, b_max, strict=True))
    assert anc_sq_max < F(ac_max) ** 2
    eps_f = float(np.finfo(np.float64).eps)
    ovf_lo = math.nextafter(dbl_max * (1.0 - 8.0 * eps_f), -math.inf)
    exp_anc_max = math.nextafter(ovf_lo - ac_max, -math.inf)
    # Wire 0 at a_max vs anchor 1 (b_max) triggers norm3_safe overflow;
    # wire 1 at -a_max vs anchor 0 (a_max) triggers dx overflow -> both yield ovf_lo.
    res_anc_max = _eval_zero_ds(
        a_max,
        neg_a_max,
        np.array([a_max, b_max], dtype=np.float64),
        capsule_radius=0.0,
        anchor_clearance=ac_max,
    )
    assert res_anc_max.anchor_margin < 0.0
    assert res_anc_max.anchor_margin == exp_anc_max
    assert _is_admissible(res_anc_max.anchor_margin, ac_max, anc_sq_max)

    p_cap_max = (0.0, 1.6365097773379841e+308, 7.440002391184302e+307)
    cap_sq_max = F(p_cap_max[1]) ** 2 + F(p_cap_max[2]) ** 2
    assert cap_sq_max < F(dbl_max) ** 2
    exp_cap_max = math.nextafter(ovf_lo - dbl_max, -math.inf)
    res_cap_max = _eval_zero_ds(
        p_cap_max,
        p_cap_max,
        np.array([p_cap_max, (0.0, 0.0, 0.0)], dtype=np.float64),
        capsule_radius=dbl_max,
        anchor_clearance=0.0,
    )
    assert res_cap_max.capsule_margin < 0.0
    assert res_cap_max.capsule_margin == exp_cap_max
    assert _is_admissible(res_cap_max.capsule_margin, dbl_max, cap_sq_max)


def _lean_crossing(d: float) -> np.ndarray:
    return np.array(
        [[[61.0, 0.0, 0.0], [65.0, 0.0, 0.0]], [[64.0, -3.0, d], [64.0, 1.0, d]]],
        dtype=np.float64,
    )


def _lean_d609_witness_cases() -> list[
    tuple[str, np.ndarray, np.ndarray | None, float, float, tuple[F, F, F]]
]:
    """Exact 9 static/moving witness geometries from lean/checks/swept_clearance.py."""
    out: list[tuple[str, np.ndarray, np.ndarray | None, float, float, tuple[F, F, F]]] = []
    z = 0.001
    for name, start_z, end_z, diam, time in (
        ("apart", 1.0, None, 1.0 / 8.0, F(0)),
        ("moving_apart", 1.0, 3.0 / 4.0, 1.0 / 8.0, F(1)),
        ("moving_hit", 1.0 / 8.0, -1.0 / 8.0, 1.0 / 8.0, F(1, 2)),
        ("overlap", 1.0 / 8.0, None, 1.0 / 4.0, F(0)),
        ("slack", z, None, math.nextafter(z, math.inf), F(0)),
        ("slack_dyadic", 2.0**-12 + 2.0**-54, None, 2.0**-12 + 3.0 * 2.0**-55, F(0)),
    ):
        out.append(
            (
                name,
                _lean_crossing(start_z),
                None if end_z is None else _lean_crossing(end_z),
                4.0,
                diam,
                (F(3, 4), F(3, 4), time),
            )
        )

    for k in (4, 8):
        h = k * math.sqrt(2.0)
        base = np.array(
            [[[0.0, 0.0, -h], [0.0, 0.0, h]], [[1.0 - k, 1.0 + k, 0.0], [1.0 + k, 1.0 - k, 0.0]]],
            dtype=np.float64,
        )
        base[:, :, 0] += 64.0
        out.append(
            (
                f"midpoint_{k}",
                base,
                None,
                2.0 * h,
                math.nextafter(math.sqrt(2.0), math.inf),
                (F(1, 2), F(1, 2), F(0)),
            )
        )

    a = np.array([2.0, 6.0, -3.0], dtype=np.float64)
    b = np.array([-2.0, -3.0, -6.0], dtype=np.float64)
    base_int = np.array([[9.0 * a, -3.0 * a], [8.0 * b, -4.0 * b]], dtype=np.float64)
    base_int += np.array([256.0, 0.0, 0.0], dtype=np.float64)
    out.append(("intersection", base_int, None, 84.0, 2.0**-54, (F(3, 4), F(2, 3), F(0))))
    return out


_LeanExtendedCase = tuple[
    str,
    np.ndarray,
    np.ndarray | None,
    float,
    float,
    tuple[F, F, F],
    float,
    float,
    bool,
]


def _lean_d611_bounds_cases() -> list[_LeanExtendedCase]:
    """Exact 36 --bounds cases from lean/checks/swept_clearance.py."""
    corner = np.array(
        [[[60.0, 0.0, 0.0], [64.0, 0.0, 0.0]], [[65.0, 5.0, 1.0], [65.0, 1.0, 1.0]]],
        dtype=np.float64,
    )
    e, z = 2.0**-53, 43.0 / 32.0
    opposed = np.array(
        [[[60.0, -e, -e], [64.0, -e, -e]], [[68.0, 1.0, z], [64.0, 1.0, z]]],
        dtype=np.float64,
    )
    d = math.nextafter(math.sqrt(1.0 + z * z), math.inf)
    out: list[_LeanExtendedCase] = []
    for power in (-8, 0, 8):
        scale = 2.0**power

        def _rescale(x: np.ndarray, factor: float = scale) -> np.ndarray:
            points = x * factor
            points[:, :, 0] += 64.0 * max(0.0, 1.0 - factor)
            return points

        for name, begin, end, diameter, pad, at, positive in (
            ("norm", corner, None, math.sqrt(3.0), 0.0, F(1), False),
            ("sub_norm", opposed, None, d, 0.0, F(1), False),
            ("touch", _lean_crossing(0.25), None, 0.25, 0.0, F(3, 4), False),
            (
                "pad",
                _lean_crossing(0.25),
                None,
                math.nextafter(0.25, 0.0),
                2.0**-55,
                F(3, 4),
                False,
            ),
            ("moving", _lean_crossing(0.5), _lean_crossing(0.25), 0.25, 0.0, F(3, 4), False),
            ("apart", _lean_crossing(0.5), _lean_crossing(0.375), 0.25, 2.0**-10, F(3, 4), True),
        ):
            for order in (1, -1):
                out.append(
                    (
                        f"{name}_{power}_{order}",
                        _rescale(begin[::order]),
                        None if end is None else _rescale(end[::order]),
                        4.0 * scale,
                        diameter * scale,
                        (at, at, F(int(end is not None))),
                        pad * scale,
                        scale,
                        positive,
                    )
                )
    return out


def _lean_d611_filter_cases() -> list[_LeanExtendedCase]:
    """Exact 22 --filters cases from lean/checks/swept_clearance.py."""
    out: list[_LeanExtendedCase] = []
    for order in (1, -1):
        for power in (0, 40):
            origin = 65.0 * (2.0**power)
            tick = math.ulp(origin)
            ds = 1.0 + tick
            diam = math.nextafter(0.125, math.inf) if power == 0 else 0.125 + tick / 8.0
            for offset in (0, 1):
                a = origin + offset * tick
                x = np.array(
                    [
                        [[a - ds, 0.0, 0.0], [a, 0.0, 0.0]],
                        [[a + 0.125 + ds, 0.0, 0.0], [a + 0.125, 0.0, 0.0]],
                    ],
                    dtype=np.float64,
                )
                out.append(
                    (
                        f"center_{power}_{offset}_{order}",
                        x[::order],
                        None,
                        ds,
                        diam,
                        (F(1), F(1), F(0)),
                        0.0,
                        tick / 4.0,
                        False,
                    )
                )
        for power in (-4, -55):
            for sign in (1, -1):
                initial = _lean_crossing(1.0)
                end = initial.copy()
                end[0, :, 2] = sign * (2.0**power)
                out.append(
                    (
                        f"motion_{power}_{sign}_{order}",
                        initial[::order],
                        end[::order],
                        4.0,
                        0.25,
                        (F(3, 4), F(3, 4), F(int(sign > 0))),
                        0.0,
                        1.0,
                        True,
                    )
                )
        tiny = 2.0**-55
        for name, start_z, stop_z, at in (
            ("travel", (0.0, tiny), (1.0, 1.0), 1),
            ("both", (tiny, 1.0), (1.0, 2.0), 0),
            ("resolved", (1.0 / 64.0, 1.0), (1.0, 2.0), 0),
        ):
            initial, end = _lean_crossing(start_z[1]), _lean_crossing(stop_z[1])
            initial[0, :, 2], end[0, :, 2] = start_z[0], stop_z[0]
            out.append(
                (
                    f"common_{name}_{order}",
                    initial[::order],
                    end[::order],
                    4.0,
                    0.125,
                    (F(3, 4), F(3, 4), F(at)),
                    0.0,
                    1.0,
                    name != "travel",
                )
            )
    return out


def _extreme_1e308_cases() -> list[
    tuple[np.ndarray, np.ndarray | None, float, float, float, int, bool]
]:
    """Adversarial 1e308 midpoint non-overflow, AABB +inf retention, and far-separation cases."""
    return [
        # 1. Colliding parallel segments where x0[prev] + x0[curr] = 2.2e308 overflows float64,
        #    while 0.5*x0[prev] + 0.5*x0[curr] = 1.1e308 stays finite.
        (
            np.array(
                [
                    [[1.0e308, 0.0, 0.0], [1.2e308, 0.0, 0.0]],
                    [[1.0e308, 1.0e307, 0.0], [1.2e308, 1.0e307, 0.0]],
                ],
                dtype=np.float64,
            ),
            None,
            0.2e308,
            2.0e307,
            1.0e307,
            1,
            True,
        ),
        # 2. Colliding moving segments near 1.5e308 whose cell AABB upper bound overflows to +inf:
        #    sub_down(lo, +inf) = -inf must retain the colliding pair identically on CPU and GPU.
        (
            np.array(
                [
                    [[1.4e308, 0.0, 0.0], [1.6e308, 0.0, 0.0]],
                    [[1.4e308, 1.0e307, 0.0], [1.6e308, 1.0e307, 0.0]],
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    [[1.4e308, 0.5e308, 0.0], [1.6e308, 0.5e308, 0.0]],
                    [[1.4e308, 1.0e307, 0.0], [1.6e308, 1.0e307, 0.0]],
                ],
                dtype=np.float64,
            ),
            0.2e308,
            2.0e307,
            1.0e307,
            1,
            True,
        ),
        # 3. Widely separated 1e308 segments (gap ~ 2.8e308 > DBL_MAX): sub_down clamps to
        #    DBL_MAX > lim and discards identically on CPU and GPU.
        (
            np.array(
                [
                    [[-1.5e308, 0.0, 0.0], [-1.4e308, 0.0, 0.0]],
                    [[1.4e308, 0.0, 0.0], [1.5e308, 0.0, 0.0]],
                ],
                dtype=np.float64,
            ),
            None,
            0.1e308,
            1.0,
            1.0,
            0,
            False,
        ),
    ]


def _rounded_hull_squared(corners: np.ndarray, params: tuple[F, F, F]) -> F:
    s, u, t = params
    weights = [a * b * c for a in (1 - t, t) for b in (1 - s, s) for c in (1 - u, u)]
    return sum(
        (sum((w * F(float(x)) for w, x in zip(weights, axis, strict=True)), F(0)) ** 2
         for axis in corners.T),
        F(0),
    )


def _exact_relative_squared(start: np.ndarray, stop: np.ndarray) -> F:
    return max(
        sum(
            (
                (
                    (F(float(stop[0, i, k])) - F(float(start[0, i, k])))
                    - (F(float(stop[1, j, k])) - F(float(start[1, j, k])))
                )
                ** 2
                for k in range(3)
            ),
            F(0),
        )
        for i in (0, 1)
        for j in (0, 1)
    )


def _assert_lean_case_valid(
    ev: SweptPolylineClearanceCpu | SweptPolylineClearanceGpu,
    case: _LeanExtendedCase,
    *,
    inspect_filter: bool,
) -> tuple[SweptClearanceResult, SweptClearanceResult]:
    name, start, end, ds, diam, params, pad, layer, positive = case
    stop = start if end is None else end
    square = _exact_witness_squared(start, stop, params)
    corners = np.array(
        [a - b for X in (start, stop) for a in X[0] for b in X[1]],
        dtype=np.float64,
    )
    supp = support_8corners_cpu(corners)
    assert _is_admissible(supp, 0.0, _rounded_hull_squared(corners, params)), (name, "support")

    base, retry = _eval_single_segment_pair(
        ev,
        start,
        end,
        ds,
        diameter=diam,
        pad=pad,
        layer=layer,
        plane_trigger=layer,
        both_modes=True,
    )
    assert base.evaluated_boxes == 1 and retry.evaluated_boxes == 1, (name, "evaluated")
    assert base.plane_retried == 0 and retry.plane_retried == 1, (name, "retried")
    assert min(base.capsule_margin, base.anchor_margin) > 0.0, (name, "isolated")
    assert base.wire_lower == retry.wire_lower and base.wire_upper == retry.wire_upper, name
    assert retry.plane_wire_lower is not None

    cost = F(diam) + 2 * F(pad)
    assert _is_admissible(base.wire_lower, cost, square), (name, "centroid", base)
    assert _is_admissible(retry.plane_wire_lower, cost, square), (name, "retry", retry)
    assert math.isfinite(base.wire_upper), (name, "upper_finite")
    upper = F(base.wire_upper) + F(diam)
    assert upper >= 0 and upper**2 >= square, (name, "upper", base.wire_upper)
    if inspect_filter:
        assert square < (cost + F(layer)) ** 2, (name, "witness_in_layer")
        rel_sq = _exact_relative_squared(start, stop)
        for res in (base, retry):
            assert res.max_relative_speed >= 0.0, (name, "speed_nonneg")
            assert F(res.max_relative_speed) ** 2 >= rel_sq, (name, "speed", res)
    if positive:
        assert retry.plane_wire_lower > 0.0, (name, "separates", retry)
    return base, retry


def _exact_witness_squared(
    start: np.ndarray,
    stop: np.ndarray,
    params: tuple[F, F, F],
) -> F:
    """Certify exact rational minimum squared distance via the 8-corner witness lemma."""
    s, u, t = params

    def _on_line(x_arr: np.ndarray, i: int, j: int, v: F) -> F:
        return (1 - v) * F(float(x_arr[i, 0, j])) + v * F(float(x_arr[i, 1, j]))

    def _diff(x_arr: np.ndarray, j: int) -> F:
        return _on_line(x_arr, 0, j, s) - _on_line(x_arr, 1, j, u)

    assert all(0 <= r <= 1 for r in params)
    w = tuple((1 - t) * _diff(start, j) + t * _diff(stop, j) for j in range(3))
    square = sum((r * r for r in w), F(0))
    for x_arr in (start, stop):
        for a in x_arr[0]:
            for b in x_arr[1]:
                proj = sum(((F(float(a[j])) - F(float(b[j]))) * w[j] for j in range(3)), F(0))
                assert proj >= square
    return square


def _is_admissible(lower: float, cost: float | F, square: F) -> bool:
    if not math.isfinite(lower):
        return lower == -math.inf
    val = F(lower) + (cost if isinstance(cost, F) else F(cost))
    return val <= 0 or val**2 <= square


def _eval_single_segment_pair(
    ev: SweptPolylineClearanceCpu | SweptPolylineClearanceGpu,
    start: np.ndarray,
    end: np.ndarray | None,
    ds: float,
    *,
    diameter: float,
    pad: float = 0.0,
    plane_pad: float = 0.0,
    curvature: tuple[float, float] = (0.0, 0.0),
    accel: tuple[float, float] = (0.0, 0.0),
    layer: float = 1.0,
    plane_trigger: float = 1.0,
    capsule_half_len: float = 1.0,
    capsule_radius: float = 0.1,
    both_modes: bool = False,
) -> tuple[SweptClearanceResult, SweptClearanceResult]:
    """Evaluate a 2-wire 1-cell straight segment pair on CPU or GPU."""
    idx = np.zeros(2, dtype=np.int32)
    weights = np.array([[0.0], [ds]], dtype=np.float64)
    tid = ev.upload_interpolation_table(idx, weights)

    def _pack(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tangent = ((x_arr[:, 1] - x_arr[:, 0]) / ds)[:, None, None, :]
        return x_arr, tangent

    b0, k0 = _pack(start)
    if end is None:
        b1, k1 = None, None
        stop = start
    else:
        b1, k1 = _pack(end)
        stop = end

    diff = stop - start
    sp = np.array(
        [
            [math.hypot(float(diff[w, p, 0]), float(diff[w, p, 1]), float(diff[w, p, 2]))
             for p in range(2)]
            for w in range(2)
        ],
        dtype=np.float64,
    )
    acc_arr = np.array([[0.0, accel[0]], [0.0, accel[1]]], dtype=np.float64)
    curv_arr = np.array([curvature[0], curvature[1]], dtype=np.float64)
    consts = {
        "ds": ds,
        "pad": pad,
        "diameter": diameter,
        "layer": layer,
        "capsule_half_len": capsule_half_len,
        "capsule_radius": capsule_radius,
        "anchor_clearance": 0.0,
    }
    kwargs: dict[str, object] = dict(
        active_ids=np.arange(2, dtype=np.int32),
        anchors=start[:, 0],
        speed_cover=sp,
        accel_bound=acc_arr,
        bend_bound=np.zeros(2, dtype=np.float64),
        curvature_bound=curv_arr,
        constants=consts,
        plane_trigger=plane_trigger,
        plane_pad=plane_pad,
    )
    retry = ev.evaluate_swept(tid, b0, k0, b1, k1, enable_planes=True, **kwargs)  # type: ignore[arg-type]
    if not both_modes:
        return retry, retry
    base = ev.evaluate_swept(tid, b0, k0, b1, k1, enable_planes=False, **kwargs)  # type: ignore[arg-type]
    return base, retry


# ===========================================================================
# 4. Guarded Live-GPU Compilation, Parity & Planted-Fault Tests
# ===========================================================================


@pytest.fixture(scope="module")
def _gpu_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("swept_clearance_gpu_cache")


@_SKIP_NO_GPU
class TestSweptPolylineClearanceGpu:
    def test_compile_zero_warnings_and_ptxas_diagnostics(self, tmp_path: Path) -> None:
        so_path, diag = compile_swept_clearance_library(fmad=False, cache_dir=tmp_path)
        assert so_path.is_file()
        assert diag is not None
        assert len(diag.kernels) >= 5
        assert diag.max_registers > 0
        assert all(
            k.spill_stores_bytes == 0 and k.spill_loads_bytes == 0 for k in diag.kernels
        ), diag.raw_log
        assert "warning" not in diag.raw_log.lower(), diag.raw_log

        # Second invocation hits cache cleanly without recompilation
        mtime_before = so_path.stat().st_mtime_ns
        so_path2, diag2 = compile_swept_clearance_library(fmad=False, cache_dir=tmp_path)
        assert so_path2 == so_path
        assert so_path2.stat().st_mtime_ns == mtime_before
        assert diag2 is not None and len(diag2.kernels) == len(diag.kernels)

    @pytest.mark.parametrize(
        ("n_wires", "n_cells", "d_cols", "swept"),
        [
            (3, 64, None, False),
            (4, 128, 6, True),
            (5, 256, 8, True),
            (6, 512, None, True),
        ],
    )
    def test_static_and_swept_multi_wire_parity(
        self,
        _gpu_cache_dir: Path,
        n_wires: int,
        n_cells: int,
        d_cols: int | None,
        swept: bool,
    ) -> None:
        total_length = 4.0
        n_segs, degree = 4, 6
        ds = total_length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(
            n_cells, n_segs, degree, total_length
        )
        base0, blocks0, anchors = _helical_bundle(
            n_wires,
            n_cells,
            n_segs=n_segs,
            degree=degree,
            total_length=total_length,
            ring_radius=0.055,
            helix_amp=0.04,
            phase_shift=0.0,
            d_cols=d_cols,
        )
        if swept:
            base1, blocks1, _ = _helical_bundle(
                n_wires,
                n_cells,
                n_segs=n_segs,
                degree=degree,
                total_length=total_length,
                ring_radius=0.055,
                helix_amp=0.04,
                phase_shift=0.03,
                radial_shift=0.004,
                d_cols=d_cols,
            )
        else:
            base1, blocks1 = None, None

        active = np.arange(n_wires, dtype=np.int32)
        sp = np.linspace(0.005, 0.025, n_cells + 1)[None, :] * np.ones((n_wires, 1))
        acc = np.linspace(0.0005, 0.003, n_cells + 1)[None, :] * np.ones((n_wires, 1))
        bend = np.full(n_wires, 0.35, dtype=np.float64)
        curv = np.full(n_wires, 0.45, dtype=np.float64)
        consts = _default_constants(ds, pad=1.0e-5, diameter=0.02, layer=0.08)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)
            res_c = cpu.evaluate_swept(
                tid_c, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
                enable_planes=False,
            )
            res_g = gpu.evaluate_swept(
                tid_g, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
                enable_planes=False,
            )
            assert res_g.evaluated_boxes > 0
            _assert_results_parity(res_g, res_c, atol=1.0e-14)

            if not swept:
                # Passing base1=base0, blocks1=blocks0 must match static base1=None, blocks1=None
                res_g_eq = gpu.evaluate_swept(
                    tid_g, base0, blocks0, base0, blocks0,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                    enable_planes=False,
                )
                _assert_results_parity(res_g_eq, res_g, atol=0.0)

    def test_tight_accepted_interval_with_planes_parity(self, _gpu_cache_dir: Path) -> None:
        # Skewed swept bundle where centroid box bound drops below plane_trigger (< 0),
        # while the 92-direction convex-hull separating plane rescues a strictly positive bound!
        n_cells, n_segs, degree = 64, 2, 4
        length = 1.6
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        base0, blocks0 = _line_curve_set(
            np.array(
                [
                    [1.20, -0.02, 0.000],
                    [1.55, -0.80, 0.026],
                    [1.20, 0.08, 0.055],
                    [1.55, -0.80, 0.082],
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            ),
            n_segs=n_segs,
            degree=degree,
            total_length=length,
        )
        base1, blocks1 = _line_curve_set(
            np.array(
                [
                    [1.20, 0.05, 0.000],
                    [1.55, -0.80, 0.026],
                    [1.20, 0.14, 0.055],
                    [1.55, -0.80, 0.082],
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            ),
            n_segs=n_segs,
            degree=degree,
            total_length=length,
        )
        anchors = np.array(
            [
                [1.0, -0.02, 0.000],
                [1.55, -1.00, 0.026],
                [1.0, 0.08, 0.055],
                [1.55, -1.00, 0.082],
            ],
            dtype=np.float64,
        )
        active = np.arange(4, dtype=np.int32)
        sp = np.full((4, n_cells + 1), 0.075, dtype=np.float64)
        acc = np.zeros((4, n_cells + 1), dtype=np.float64)
        bend = np.zeros(4, dtype=np.float64)
        curv = np.zeros(4, dtype=np.float64)
        consts = _default_constants(ds, pad=1.0e-6, diameter=0.02, layer=0.05)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)
            res_c = cpu.evaluate_swept(
                tid_c, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
                enable_planes=True,
                plane_trigger=0.02,
                plane_pad=1.0e-6,
            )
            res_g = gpu.evaluate_swept(
                tid_g, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
                enable_planes=True,
                plane_trigger=0.02,
                plane_pad=1.0e-6,
            )

        assert res_g.plane_retried > 0
        assert res_g.plane_layer_boxes > 0
        assert res_g.plane_wire_lower is not None
        assert res_g.plane_wire_lower > res_g.wire_lower
        assert res_g.plane_wire_lower > 0.0
        _assert_results_parity(res_g, res_c, atol=1.0e-14)

    def test_rejected_colliding_interval_early_stop_and_planes_parity(
        self, _gpu_cache_dir: Path
    ) -> None:
        n_cells, n_segs, degree = 128, 3, 4
        length = 3.0
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        # 5 wires: pair (1, 0) collides moderately, pair (4, 3) collides much deeper!
        base0, blocks0 = _line_curve_set(
            np.array(
                [
                    [1.3, 0.000, 0.00],
                    [1.3, 0.014, 0.00],
                    [1.3, 0.400, 0.00],
                    [1.3, 0.900, 0.00],
                    [1.3, 0.903, 0.00],
                ],
                dtype=np.float64,
            ),
            np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (5, 3)).copy(),
            n_segs=n_segs,
            degree=degree,
            total_length=length,
        )
        base1, blocks1 = _line_curve_set(
            np.array(
                [
                    [1.3, 0.000, 0.000],
                    [1.3, 0.012, 0.004],
                    [1.3, 0.400, 0.000],
                    [1.3, 0.900, 0.000],
                    [1.3, 0.901, -0.003],
                ],
                dtype=np.float64,
            ),
            np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (5, 3)).copy(),
            n_segs=n_segs,
            degree=degree,
            total_length=length,
        )
        anchors = np.array(
            [
                [1.0, 0.000, 0.0],
                [1.0, 0.050, 0.0],
                [1.0, 0.400, 0.0],
                [1.0, 0.900, 0.0],
                [1.0, 0.950, 0.0],
            ],
            dtype=np.float64,
        )
        active = np.arange(5, dtype=np.int32)
        sp = np.full((5, n_cells + 1), 0.01, dtype=np.float64)
        acc = np.full((5, n_cells + 1), 0.001, dtype=np.float64)
        bend = np.full(5, 0.2, dtype=np.float64)
        curv = np.full(5, 0.2, dtype=np.float64)
        consts = _default_constants(ds, pad=1.0e-5, diameter=0.02, layer=0.05)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)

            for enable_p in (False, True):
                res_c = cpu.evaluate_swept(
                    tid_c, base0, blocks0, base1, blocks1,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                    enable_planes=enable_p,
                    plane_trigger=0.01,
                    plane_pad=1.0e-5,
                )
                res_g = gpu.evaluate_swept(
                    tid_g, base0, blocks0, base1, blocks1,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                    enable_planes=enable_p,
                    plane_trigger=0.01,
                    plane_pad=1.0e-5,
                )
                assert res_g.wire_lower <= 0.0
                _assert_results_parity(res_g, res_c, atol=1.0e-14)
                if enable_p:
                    assert res_g.plane_retried > 0
                    assert res_g.plane_wire_lower is not None
                    assert res_g.plane_wire_lower <= 0.0

    def test_subset_active_ids_mapping_parity(self, _gpu_cache_dir: Path) -> None:
        n_total = 6
        n_cells, n_segs, degree = 128, 4, 5
        total_length = 3.2
        ds = total_length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(
            n_cells, n_segs, degree, total_length
        )
        base0, blocks0, anchors_all = _helical_bundle(
            n_total, n_cells, n_segs=n_segs, degree=degree,
            total_length=total_length, ring_radius=0.06, helix_amp=0.035, d_cols=4,
        )
        base1, blocks1, _ = _helical_bundle(
            n_total, n_cells, n_segs=n_segs, degree=degree,
            total_length=total_length, ring_radius=0.06, helix_amp=0.035,
            phase_shift=0.04, d_cols=4,
        )

        # Non-trivial permuted subset of the 6-wire bundle
        active = np.array([5, 1, 3, 0], dtype=np.int32)
        sp_all = np.linspace(0.005, 0.02, n_total)[:, None] * np.ones((1, n_cells + 1))
        acc_all = np.linspace(0.0005, 0.002, n_total)[:, None] * np.ones((1, n_cells + 1))
        bend_all = np.linspace(0.1, 0.9, n_total)
        curv_all = np.linspace(0.1, 0.6, n_total)
        consts = _default_constants(ds, pad=1.0e-5, diameter=0.02, layer=0.06)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)

            # Form A: full-bundle (W_total, ...) anchors & bounds via per_wire_layout="wire"
            res_c_full = cpu.evaluate_swept(
                tid_c, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors_all,
                speed_cover=sp_all, accel_bound=acc_all,
                bend_bound=bend_all, curvature_bound=curv_all,
                constants=consts, enable_planes=True, plane_trigger=0.03,
                per_wire_layout="wire",
            )
            res_g_full = gpu.evaluate_swept(
                tid_g, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors_all,
                speed_cover=sp_all, accel_bound=acc_all,
                bend_bound=bend_all, curvature_bound=curv_all,
                constants=consts, enable_planes=True, plane_trigger=0.03,
                per_wire_layout="wire",
            )
            _assert_results_parity(res_g_full, res_c_full, atol=1.0e-14)

            # Form B: pre-sliced (M, ...) via default per_wire_layout="active" (+ Fortran/int64)
            res_g_sliced = gpu.evaluate_swept(
                tid_g,
                np.asfortranarray(base0),
                np.asfortranarray(blocks0),
                np.asfortranarray(base1),
                np.asfortranarray(blocks1),
                active_ids=active.astype(np.int64),
                anchors=np.asfortranarray(anchors_all[active]),
                speed_cover=np.asfortranarray(sp_all[active]),
                accel_bound=np.asfortranarray(acc_all[active]),
                bend_bound=bend_all[active],
                curvature_bound=curv_all[active],
                constants=consts,
                enable_planes=True,
                plane_trigger=0.03,
            )
            _assert_results_parity(res_g_sliced, res_g_full, atol=0.0)

    def test_permuted_active_ids_m_equals_w_and_layer_zero_c_abi_gpu(
        self, _gpu_cache_dir: Path
    ) -> None:
        # Blocker 1 (GPU + C ABI layer==0 refusal) & Blocker 2 (M==W==3 permuted [2,0,1] parity)
        n_cells, n_segs, degree = 32, 1, 2
        length = 0.5
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)
        starts = np.array(
            [[1.5, 0.0, 0.0], [1.5, 1.0, 0.0], [1.5, 3.0, 0.0]],
            dtype=np.float64,
        )
        dirs = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (3, 3)).copy()
        base0, blocks0 = _line_curve_set(
            starts, dirs, n_segs=n_segs, degree=degree, total_length=length
        )
        anchors_wire = starts.copy()
        active = np.array([2, 0, 1], dtype=np.int32)
        sp_wire = np.array(
            [
                np.full(n_cells + 1, 0.01),
                np.full(n_cells + 1, 0.02),
                np.full(n_cells + 1, 0.03),
            ],
            dtype=np.float64,
        )
        acc_wire = np.zeros((3, n_cells + 1), dtype=np.float64)
        bend_wire = np.zeros(3, dtype=np.float64)
        curv_wire = np.zeros(3, dtype=np.float64)
        consts = _default_constants(ds, pad=0.0, diameter=0.02, layer=0.05, anchor_clearance=0.05)
        expected_anc = 1.0 - (0.5 * ds + 0.02) - (0.05 + 0.02)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)

            for layout, anc_in, sp_in in (
                ("wire", anchors_wire, sp_wire),
                ("active", anchors_wire[active], sp_wire[active]),
            ):
                rc = cpu.evaluate_swept(
                    tid_c, base0, blocks0, None, None,
                    active_ids=active, anchors=anc_in,
                    speed_cover=sp_in, accel_bound=acc_wire,
                    bend_bound=bend_wire, curvature_bound=curv_wire,
                    constants=consts, per_wire_layout=layout,  # type: ignore[arg-type]
                )
                rg = gpu.evaluate_swept(
                    tid_g, base0, blocks0, None, None,
                    active_ids=active, anchors=anc_in,
                    speed_cover=sp_in, accel_bound=acc_wire,
                    bend_bound=bend_wire, curvature_bound=curv_wire,
                    constants=consts, per_wire_layout=layout,  # type: ignore[arg-type]
                )
                assert abs(rg.anchor_margin - expected_anc) < 1.0e-14
                _assert_results_parity(rg, rc, atol=1.0e-14)

            # Blocker 1: Python GPU guard rejects layer == 0.0
            c_zero = dict(consts)
            c_zero["layer"] = 0.0
            with pytest.raises(ValueError, match="layer"):
                gpu.evaluate_swept(
                    tid_g, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors_wire[active],
                    speed_cover=sp_wire[active], accel_bound=acc_wire,
                    bend_bound=bend_wire, curvature_bound=curv_wire,
                    constants=c_zero,
                )

            # Blocker 1: Direct C ABI call with constants[3] == 0.0 returns -5
            c_vec = np.array([ds, 0.0, 0.02, 0.0, 0.5, 0.4, 0.05], dtype=np.float64)
            out_s = np.empty(6, dtype=np.float64)
            out_c = np.empty(4, dtype=np.uint64)
            b0_c = np.ascontiguousarray(base0, dtype=np.float64)
            k0_c = np.ascontiguousarray(blocks0, dtype=np.float64)
            anc_c = np.ascontiguousarray(anchors_wire[active], dtype=np.float64)
            sp_c = np.ascontiguousarray(sp_wire[active], dtype=np.float64)
            rc_abi = gpu._dll.cells_sc_evaluate_swept(
                gpu._handle,
                gpu._tables[tid_g].handle,
                3, 3, active.ctypes.data_as(ct.POINTER(ct.c_int)),
                0, n_segs, degree, 1,
                b0_c.ctypes.data_as(ct.POINTER(ct.c_double)),
                k0_c.ctypes.data_as(ct.POINTER(ct.c_double)),
                ct.POINTER(ct.c_double)(),
                ct.POINTER(ct.c_double)(),
                anc_c.ctypes.data_as(ct.POINTER(ct.c_double)),
                sp_c.ctypes.data_as(ct.POINTER(ct.c_double)),
                acc_wire.ctypes.data_as(ct.POINTER(ct.c_double)),
                bend_wire.ctypes.data_as(ct.POINTER(ct.c_double)),
                curv_wire.ctypes.data_as(ct.POINTER(ct.c_double)),
                c_vec.ctypes.data_as(ct.POINTER(ct.c_double)),
                0, 0.0, 0.0,
                out_s.ctypes.data_as(ct.POINTER(ct.c_double)),
                out_c.ctypes.data_as(ct.POINTER(ct.c_ulonglong)),
            )
            assert rc_abi == -5

    def test_large_scale_1e160_crossing_wires_no_false_separation_gpu(
        self, _gpu_cache_dir: Path
    ) -> None:
        # Blocker 3 regression (live L4 GPU + CPU parity): crossing wires at ~1e160 scale must
        # return plane_wire_lower <= 0.0 (never +layer) with zero warnings and exact parity.
        scale = 1.0e160
        n_cells, n_segs, degree = 16, 1, 2
        length = 2.0 * scale
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)

        base0, blocks0 = _line_curve_set(
            np.array([[-scale, 0.0, -0.01 * scale], [0.0, -scale, 0.0]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
            n_segs=n_segs, degree=degree, total_length=length,
        )
        base1, blocks1 = _line_curve_set(
            np.array([[-scale, 0.0, 0.01 * scale], [0.0, -scale, 0.0]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
            n_segs=n_segs, degree=degree, total_length=length,
        )
        anchors = np.array([[-1.2 * scale, 0.0, 0.0], [0.0, -1.2 * scale, 0.0]], dtype=np.float64)
        active = np.array([0, 1], dtype=np.int32)
        sp = np.full((2, n_cells + 1), 0.03 * scale, dtype=np.float64)
        acc = np.zeros((2, n_cells + 1), dtype=np.float64)
        bend = np.zeros(2, dtype=np.float64)
        curv = np.zeros(2, dtype=np.float64)
        consts = _default_constants(
            ds, pad=0.0, diameter=0.001 * scale, layer=0.05 * scale,
            capsule_half_len=0.0, capsule_radius=0.0, anchor_clearance=0.0,
        )

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)
            res_c = cpu.evaluate_swept(
                tid_c, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts, enable_planes=True,
                plane_trigger=0.05 * scale, plane_pad=0.0,
            )
            res_g = gpu.evaluate_swept(
                tid_g, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts, enable_planes=True,
                plane_trigger=0.05 * scale, plane_pad=0.0,
            )

        assert res_g.evaluated_boxes > 0
        assert res_g.plane_retried > 0
        assert res_g.wire_lower <= 0.0
        assert res_g.plane_wire_lower is not None
        assert res_g.plane_wire_lower <= 0.0
        assert res_c.plane_wire_lower is not None
        assert res_c.plane_wire_lower <= 0.0
        assert res_g.leaf_pairs == res_c.leaf_pairs
        assert res_g.evaluated_boxes == res_c.evaluated_boxes
        assert res_g.plane_retried == res_c.plane_retried
        assert res_g.plane_layer_boxes == res_c.plane_layer_boxes
        assert abs(res_g.plane_wire_lower - res_c.plane_wire_lower) <= 1.0e-14 * scale
        assert abs(res_g.wire_lower - res_c.wire_lower) <= 1.0e-14 * scale

    def test_self_folding_hairpin_wire_pair_parity(self, _gpu_cache_dir: Path) -> None:
        # Single polyline (M=1) bent into a U-hairpin so its two arms approach within the
        # active layer at arc separation > 0.25: exercises u == v self-pair narrow-phase,
        # separating planes, and verifies self-pairs never contribute to max_relative_speed.
        n_cells, n_segs, degree = 96, 4, 6
        total_length = 2.0
        ds = total_length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(
            n_cells, n_segs, degree, total_length
        )

        def _hairpin_deriv(s: np.ndarray, tilt: float) -> np.ndarray:
            theta = math.pi * (s / total_length)
            dx = np.cos(theta)
            dy = 0.08 * np.sin(theta)
            dz = tilt * np.sin(2.0 * theta)
            return np.stack((dx, dy, dz), axis=1)

        origin = np.array([[1.2, 0.0, 0.0]], dtype=np.float64)
        base0, blocks0 = _pack_curves_from_derivatives(
            origin, [lambda s: _hairpin_deriv(s, 0.01)], n_segs, degree, total_length
        )
        base1, blocks1 = _pack_curves_from_derivatives(
            origin, [lambda s: _hairpin_deriv(s, 0.025)], n_segs, degree, total_length
        )
        anchors = origin.copy()
        active = np.array([0], dtype=np.int32)
        sp = np.full((1, n_cells + 1), 0.02, dtype=np.float64)
        acc = np.full((1, n_cells + 1), 0.001, dtype=np.float64)
        bend = np.array([math.pi], dtype=np.float64)
        curv = np.array([math.pi / total_length], dtype=np.float64)
        consts = _default_constants(ds, pad=1.0e-5, diameter=0.02, layer=0.08)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            tid_c = cpu.upload_interpolation_table(seg_idx, weights)
            tid_g = gpu.upload_interpolation_table(seg_idx, weights)
            res_c = cpu.evaluate_swept(
                tid_c, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts, enable_planes=True, plane_trigger=0.05,
            )
            res_g = gpu.evaluate_swept(
                tid_g, base0, blocks0, base1, blocks1,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts, enable_planes=True, plane_trigger=0.05,
            )
            assert res_g.evaluated_boxes > 0
            assert res_g.plane_retried > 0
            assert res_g.max_relative_speed == 0.0
            assert math.isinf(res_g.anchor_margin) and res_g.anchor_margin > 0.0
            _assert_results_parity(res_g, res_c, atol=1.0e-14)

    def test_planted_fault_broadphase_overflow_returns_minus_4(
        self, _gpu_cache_dir: Path
    ) -> None:
        n_cells, n_segs, degree = 128, 2, 4
        length = 2.0
        ds = length / n_cells
        seg_idx, weights, _ = _build_uniform_legendre_table(n_cells, n_segs, degree, length)
        base0, blocks0, anchors = _helical_bundle(
            4, n_cells, n_segs=n_segs, degree=degree,
            total_length=length, ring_radius=0.04, helix_amp=0.02,
        )
        active = np.arange(4, dtype=np.int32)
        sp = np.full((4, n_cells + 1), 0.02, dtype=np.float64)
        acc = np.zeros((4, n_cells + 1), dtype=np.float64)
        bend = np.zeros(4, dtype=np.float64)
        curv = np.zeros(4, dtype=np.float64)
        consts = _default_constants(ds, pad=1.0e-5, diameter=0.02, layer=0.08)

        # Force broad-phase buffer overflow with max_block_pairs=1: MUST fail closed with -4!
        with SweptPolylineClearanceGpu(
            max_block_pairs=1, fmad=False, cache_dir=_gpu_cache_dir
        ) as gpu_tiny:
            assert gpu_tiny.max_block_pairs == 1
            tid = gpu_tiny.upload_interpolation_table(seg_idx, weights)
            with pytest.raises(SweptClearanceError) as exc_info:
                gpu_tiny.evaluate_swept(
                    tid, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts,
                )
            assert exc_info.value.code == -4
            assert "-4" in str(exc_info.value)
            assert "overflow" in str(exc_info.value).lower()

        # Sufficient capacity succeeds cleanly on the exact same inputs
        with SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu_ok:
            tid_ok = gpu_ok.upload_interpolation_table(seg_idx, weights)
            res = gpu_ok.evaluate_swept(
                tid_ok, base0, blocks0, None, None,
                active_ids=active, anchors=anchors,
                speed_cover=sp, accel_bound=acc,
                bend_bound=bend, curvature_bound=curv,
                constants=consts,
            )
            assert res.evaluated_boxes > 0

    def test_workspace_reuse_multiple_tables_and_close_lifecycle(
        self, _gpu_cache_dir: Path
    ) -> None:
        seg_a, w_a, _ = _build_uniform_legendre_table(64, 2, 4, 2.0)
        seg_b, w_b, _ = _build_uniform_legendre_table(256, 4, 8, 4.0)

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            assert gpu.device_id == 0
            assert gpu.closed is False
            assert gpu.library_path.is_file()
            assert gpu.ptxas_diagnostics is not None

            ta_c = cpu.upload_interpolation_table(seg_a, w_a)
            tb_c = cpu.upload_interpolation_table(seg_b, w_b)
            ta_g = gpu.upload_interpolation_table(seg_a, w_a)
            tb_g = gpu.upload_interpolation_table(seg_b, w_b)
            assert ta_g != tb_g

            # Grow workspace across M = 1 -> 3 -> 6 and alternate tables A & B
            for m_cur, use_b in ((1, False), (3, True), (6, False), (5, True)):
                n_cells = 256 if use_b else 64
                n_segs = 4 if use_b else 2
                deg = 8 if use_b else 4
                length = 4.0 if use_b else 2.0
                base0, blocks0, anchors = _helical_bundle(
                    m_cur, n_cells, n_segs=n_segs, degree=deg,
                    total_length=length, ring_radius=0.055, helix_amp=0.03,
                )
                active = np.arange(m_cur, dtype=np.int32)
                sp = np.full((m_cur, n_cells + 1), 0.015, dtype=np.float64)
                acc = np.full((m_cur, n_cells + 1), 0.001, dtype=np.float64)
                bend = np.full(m_cur, 0.85, dtype=np.float64)
                curv = np.full(m_cur, 0.3, dtype=np.float64)
                consts = _default_constants(length / n_cells, diameter=0.02, layer=0.06)

                res_c = cpu.evaluate_swept(
                    tb_c if use_b else ta_c, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts, enable_planes=use_b, plane_trigger=0.04,
                )
                res_g = gpu.evaluate_swept(
                    tb_g if use_b else ta_g, base0, blocks0, None, None,
                    active_ids=active, anchors=anchors,
                    speed_cover=sp, accel_bound=acc,
                    bend_bound=bend, curvature_bound=curv,
                    constants=consts, enable_planes=use_b, plane_trigger=0.04,
                )
                _assert_results_parity(res_g, res_c, atol=1.0e-14)

        # Exiting context manager closes cleanly and idempotently
        assert gpu.closed is True
        gpu.close()
        with pytest.raises(SweptClearanceError, match="closed"):
            gpu.upload_interpolation_table(seg_a, w_a)

    def test_d610_lean_witnesses_and_adversarial_edge_cases_gpu(
        self, _gpu_cache_dir: Path
    ) -> None:
        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
        ):
            # 1. All 9 Lean D609 exact-rational witness cases on live GPU + exact CPU/GPU parity
            for name, start, end, ds, diam, params in _lean_d609_witness_cases():
                stop = start if end is None else end
                square = _exact_witness_squared(start, stop, params)
                corners = np.array(
                    [a - b for X in (start, stop) for a in X[0] for b in X[1]],
                    dtype=np.float64,
                )
                assert _is_admissible(support_8corners_cpu(corners), 0.0, square), name

                base_c, retry_c = _eval_single_segment_pair(
                    cpu, start, end, ds, diameter=diam, both_modes=True
                )
                base_g, retry_g = _eval_single_segment_pair(
                    gpu, start, end, ds, diameter=diam, both_modes=True
                )
                assert base_g.wire_lower == retry_g.wire_lower
                assert retry_g.plane_wire_lower is not None
                assert _is_admissible(base_g.wire_lower, diam, square), (name, "centroid")
                assert _is_admissible(retry_g.plane_wire_lower, diam, square), (name, "retry")
                upper_g = F(base_g.wire_upper) + F(diam)
                assert upper_g >= 0 and upper_g**2 >= square, (name, "upper")
                if square > F(diam) ** 2:
                    assert retry_g.plane_wire_lower > 0.0, (name, "separates")
                _assert_results_parity(base_g, base_c, atol=0.0)
                _assert_results_parity(retry_g, retry_c, atol=0.0)

            # 2. sqrt(3) wire_upper & exact hi_d == 0.0 (-diam) on GPU + parity
            seg_sqrt3 = np.array(
                [
                    [[10.0, 0.0, 0.0], [10.0, 0.0, -2.0]],
                    [[11.0, 1.0, 1.0], [11.0, 1.0, 3.0]],
                ],
                dtype=np.float64,
            )
            _, rc3 = _eval_single_segment_pair(
                cpu, seg_sqrt3, None, 2.0, diameter=0.0, layer=4.0, plane_trigger=4.0
            )
            _, rg3 = _eval_single_segment_pair(
                gpu, seg_sqrt3, None, 2.0, diameter=0.0, layer=4.0, plane_trigger=4.0
            )
            assert F(rg3.wire_upper) ** 2 >= F(3)
            _assert_results_parity(rg3, rc3, atol=0.0)

            seg_touch = np.array(
                [
                    [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]],
                    [[10.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
                ],
                dtype=np.float64,
            )
            _, rct = _eval_single_segment_pair(
                cpu, seg_touch, None, 1.0, diameter=0.125, layer=2.0, plane_trigger=2.0
            )
            _, rgt = _eval_single_segment_pair(
                gpu, seg_touch, None, 1.0, diameter=0.125, layer=2.0, plane_trigger=2.0
            )
            assert rgt.wire_upper == -0.125
            _assert_results_parity(rgt, rct, atol=0.0)

            # 3. Non-zero sub-ULP curv/acc/pad/plane_pad on GPU + parity
            seg_unit = np.array(
                [
                    [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]],
                    [[10.0, 0.0, 1.0], [11.0, 0.0, 1.0]],
                ],
                dtype=np.float64,
            )
            curv_u = (2.0**-53, 2.0**-53)
            acc_u = (2.0**-53, 2.0**-53)
            pad_u = 2.0**-54
            ppad_u = 2.0**-53
            _, rcu = _eval_single_segment_pair(
                cpu, seg_unit, None, 1.0, diameter=1.0, pad=pad_u, plane_pad=ppad_u,
                curvature=curv_u, accel=acc_u, layer=2.0, plane_trigger=2.0,
            )
            _, rgu = _eval_single_segment_pair(
                gpu, seg_unit, None, 1.0, diameter=1.0, pad=pad_u, plane_pad=ppad_u,
                curvature=curv_u, accel=acc_u, layer=2.0, plane_trigger=2.0,
            )
            slack_exact = (
                (F(curv_u[0]) + F(curv_u[1])) * F(1, 8)
                + (F(acc_u[0]) + F(acc_u[1])) * F(1, 8)
                + F(1)
                + 2 * F(pad_u)
            )
            assert rgu.wire_lower < 0.0
            assert rgu.plane_wire_lower is not None and rgu.plane_wire_lower < 0.0
            assert _is_admissible(rgu.wire_lower, slack_exact, F(1))
            assert _is_admissible(rgu.plane_wire_lower, slack_exact + F(ppad_u), F(1))
            _assert_results_parity(rgu, rcu, atol=0.0)

            # 4. Cancelled large-offset crossing segments (1e8 offset & span, 1e-3 gap) on GPU
            off = 1.0e8
            gap = 1.0e-3
            seg_big = np.array(
                [
                    [[off - 1.0e8, off, 0.0], [off + 1.0e8, off, 0.0]],
                    [[off, off - 1.0e8, gap], [off, off + 1.0e8, gap]],
                ],
                dtype=np.float64,
            )
            diam_over = math.nextafter(gap, math.inf)
            _, rcb = _eval_single_segment_pair(
                cpu, seg_big, None, 2.0e8, diameter=diam_over, layer=1.0, plane_trigger=1.0
            )
            _, rgb = _eval_single_segment_pair(
                gpu, seg_big, None, 2.0e8, diameter=diam_over, layer=1.0, plane_trigger=1.0
            )
            assert rgb.plane_wire_lower is not None and rgb.plane_wire_lower <= 0.0
            assert _is_admissible(rgb.plane_wire_lower, diam_over, F(gap) ** 2)
            _assert_results_parity(rgb, rcb, atol=0.0)

            # 5. Tiny subnormal scale (~1e-315) & extreme 1e307 crossing scale on GPU + parity
            sub = 1.0e-315
            seg_sub = np.array(
                [
                    [[-sub, 0.0, 0.0], [sub, 0.0, 0.0]],
                    [[0.0, -sub, sub], [0.0, sub, sub]],
                ],
                dtype=np.float64,
            )
            _, rcs = _eval_single_segment_pair(
                cpu, seg_sub, None, 2.0 * sub, diameter=2.0 * sub, layer=1.0, plane_trigger=1.0,
                capsule_half_len=0.0, capsule_radius=0.0,
            )
            _, rgs = _eval_single_segment_pair(
                gpu, seg_sub, None, 2.0 * sub, diameter=2.0 * sub, layer=1.0, plane_trigger=1.0,
                capsule_half_len=0.0, capsule_radius=0.0,
            )
            assert rgs.wire_lower <= 0.0
            assert rgs.plane_wire_lower is not None and rgs.plane_wire_lower <= 0.0
            assert _is_admissible(rgs.plane_wire_lower, 2.0 * sub, F(sub) ** 2)
            _assert_results_parity(rgs, rcs, atol=0.0)

            s307 = 1.0e307
            seg_307_0 = np.array(
                [
                    [[-s307, 0.0, -0.01 * s307], [s307, 0.0, -0.01 * s307]],
                    [[0.0, -s307, 0.0], [0.0, s307, 0.0]],
                ],
                dtype=np.float64,
            )
            seg_307_1 = np.array(
                [
                    [[-s307, 0.0, 0.01 * s307], [s307, 0.0, 0.01 * s307]],
                    [[0.0, -s307, 0.0], [0.0, s307, 0.0]],
                ],
                dtype=np.float64,
            )
            _, rc307 = _eval_single_segment_pair(
                cpu, seg_307_0, seg_307_1, 2.0 * s307, diameter=0.001 * s307,
                layer=0.05 * s307, plane_trigger=0.05 * s307,
                capsule_half_len=0.0, capsule_radius=0.0,
            )
            _, rg307 = _eval_single_segment_pair(
                gpu, seg_307_0, seg_307_1, 2.0 * s307, diameter=0.001 * s307,
                layer=0.05 * s307, plane_trigger=0.05 * s307,
                capsule_half_len=0.0, capsule_radius=0.0,
            )
            assert rg307.evaluated_boxes == 1 and rg307.plane_retried == 1
            assert rg307.wire_lower <= 0.0
            assert rg307.plane_wire_lower is not None and rg307.plane_wire_lower <= 0.0
            _assert_results_parity(rg307, rc307, atol=0.0)

    def test_d611_lean_bounds_filters_1e308_and_fmad_gpu(
        self, _gpu_cache_dir: Path
    ) -> None:
        witness_cases = _lean_d609_witness_cases()
        bounds_cases = _lean_d611_bounds_cases()
        filter_cases = _lean_d611_filter_cases()
        assert len(witness_cases) == 9
        assert len(bounds_cases) == 36
        assert len(filter_cases) == 22

        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
            SweptPolylineClearanceGpu(fmad=True, cache_dir=_gpu_cache_dir) as gpu_fmad,
        ):
            # Verify 0 B spills and 0 warnings on BOTH fmad=False and fmad=True builds.
            for ev_gpu in (gpu, gpu_fmad):
                diag = ev_gpu.ptxas_diagnostics
                assert diag is not None and len(diag.kernels) >= 5
                assert all(
                    k.spill_stores_bytes == 0 and k.spill_loads_bytes == 0 for k in diag.kernels
                ), diag.raw_log
                assert "warning" not in diag.raw_log.lower(), diag.raw_log

            # 1. All 36 Lean --bounds cases and 22 Lean --filters cases on live GPU:
            #    exact 0-ULP CPU/GPU parity (fmad=False) and certified soundness (fmad=True).
            for cases_seq, is_filt in ((bounds_cases, False), (filter_cases, True)):
                for case in cases_seq:
                    bc, rc = _assert_lean_case_valid(cpu, case, inspect_filter=is_filt)
                    bg, rg = _assert_lean_case_valid(gpu, case, inspect_filter=is_filt)
                    _assert_results_parity(bg, bc, atol=0.0)
                    _assert_results_parity(rg, rc, atol=0.0)
                    _assert_lean_case_valid(gpu_fmad, case, inspect_filter=is_filt)

            # 2. All 9 Lean base witness cases under fmad=True on live GPU.
            for name, start, end, ds, diam, params in witness_cases:
                stop = start if end is None else end
                square = _exact_witness_squared(start, stop, params)
                bf, rf = _eval_single_segment_pair(
                    gpu_fmad, start, end, ds, diameter=diam, both_modes=True
                )
                assert bf.evaluated_boxes == 1 and rf.evaluated_boxes == 1
                assert bf.plane_retried == 0 and rf.plane_retried == 1
                assert bf.wire_lower == rf.wire_lower and bf.wire_upper == rf.wire_upper
                assert rf.plane_wire_lower is not None
                assert _is_admissible(bf.wire_lower, diam, square), (name, "fmad_centroid")
                assert _is_admissible(rf.plane_wire_lower, diam, square), (name, "fmad_retry")
                upper_f = F(bf.wire_upper) + F(diam)
                assert upper_f >= 0 and upper_f**2 >= square, (name, "fmad_upper")
                if square > F(diam) ** 2:
                    assert rf.plane_wire_lower > 0.0, (name, "fmad_separates")

            # 3. 1e308 midpoint non-overflow & broadphase parity (CPU == GPU at 0-ULP).
            for seg0, seg1, ds, diam, layer, exp_boxes, exp_colliding in _extreme_1e308_cases():
                bc, rc = _eval_single_segment_pair(
                    cpu, seg0, seg1, ds, diameter=diam, layer=layer, plane_trigger=layer,
                    capsule_half_len=0.0, capsule_radius=0.0, both_modes=True,
                )
                bg, rg = _eval_single_segment_pair(
                    gpu, seg0, seg1, ds, diameter=diam, layer=layer, plane_trigger=layer,
                    capsule_half_len=0.0, capsule_radius=0.0, both_modes=True,
                )
                assert bg.evaluated_boxes == exp_boxes and rg.evaluated_boxes == exp_boxes
                if exp_colliding:
                    assert bg.wire_lower <= 0.0
                    assert rg.plane_wire_lower is not None and rg.plane_wire_lower <= 0.0
                _assert_results_parity(bg, bc, atol=0.0)
                _assert_results_parity(rg, rc, atol=0.0)

    def test_d614_rotate612_swept612_and_vertex_reversal_gpu(
        self, _gpu_cache_dir: Path
    ) -> None:
        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
            SweptPolylineClearanceGpu(fmad=True, cache_dir=_gpu_cache_dir) as gpu_fmad,
        ):
            _assert_rotate612_and_broadphase_valid(gpu, ref_ev=cpu)
            _assert_swept612_middle_hinge_valid(gpu, ref_ev=cpu)
            _assert_vertex_reversal_invariance_valid(gpu, ref_ev=cpu)
            _assert_rotate612_and_broadphase_valid(gpu_fmad)
            _assert_swept612_middle_hinge_valid(gpu_fmad)
            _assert_vertex_reversal_invariance_valid(gpu_fmad)

    def test_d614_static_tiny_overlap_capsule_and_anchor_pad_zero_gpu(
        self, _gpu_cache_dir: Path
    ) -> None:
        with (
            SweptPolylineClearanceCpu() as cpu,
            SweptPolylineClearanceGpu(fmad=False, cache_dir=_gpu_cache_dir) as gpu,
            SweptPolylineClearanceGpu(fmad=True, cache_dir=_gpu_cache_dir) as gpu_fmad,
        ):
            _assert_static_capsule_anchor_tiny_overlap_valid(
                gpu, ref_ev=cpu, check_zero_ulp_parity=True
            )
            _assert_static_capsule_anchor_tiny_overlap_valid(
                gpu_fmad, ref_ev=cpu, check_zero_ulp_parity=False
            )
