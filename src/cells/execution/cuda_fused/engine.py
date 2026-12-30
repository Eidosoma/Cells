"""Python runtime wrapper for the fused graph-to-CUDA execution backend.

Provides:
- Content-addressed atomic compiled ``.so`` caching keyed by rendered header
  bytes (eliminating stale-hash collisions), SM arch, FMA mode, register cap,
  NVCC version, and codegen/kernel source hashes,
- Dynamic SM-aware auto-dispatch between coalesced SoA ``thread-per-cell``
  (``B > auto_warp_max_batch``) and SMEM-resident 32-lane ``warp-per-cell``
  (``B <= auto_warp_max_batch``, with ``min(1024, 16 * sm_count)`` and ``896``
  fallback when no CUDA runtime ``sm_count`` is supplied),
- SM-wave-aligned L2/VRAM-aware batch chunking with local Chebyshev table
  remapping and true outer whole-call wall timing,
- Outer ``cudaGraph_t`` window pipeline capture (thread-local capture mode for
  safe concurrent multi-GPU sharding),
- Unified 4-tier recording contract (``endpoint``, ``study``, ``viz``,
  ``forensic``) with ``recording='off' | 'viz' | 'full'`` aliases, decimated
  on-device viz extraction, compact discrete motor-switch timestamps, and
  statically-gated unwrapped rotor phase + body counter-roll accumulation,
- Explicit ``exact_log=True`` audit mode vs zero-division cached-log secant heat,
- Fixed-motor-history batched Chebyshev calibration (donors in ``CLOSED_LOOP``,
  15 off-center knots in ``IMPOSED_SCHEDULE``),
- On-GPU Philox-4x32-10 event tape generation alongside full support for
  external precomputed event tapes,
- Multi-GPU batch sharding via ``MultiGpuFusedEngine`` (``cudaSetDevice`` per
  shard with key-preserving partitioning and per-shard table remapping).
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .codegen import emit_graph_header, render_graph_header
from .graph_ir import (
    DEFAULT_CHEBYSHEV_BASE,
    DEFAULT_VIZ_CHANNELS,
    TIER_TO_RECORDING,
    AdaptiveSubstepConfig,
    ChebyshevPolicyTable,
    FusedGraphIR,
    PhiloxTapeSpec,
    PolicyMode,
    PrecomputedTapes,
    RecordingPolicy,
    WorldFieldMode,
    WorldFieldParams,
    build_chebyshev_grid,
    default_motor_bound_rate,
    generate_tapes_philox_cpu,
    parse_policy_mode,
    philox_initial_headings,
    plan_device_shards,
    plan_l2_batch_chunk,
    resolve_recording_policy,
)
from .hooks import (
    HOOK_ERROR_MESSAGES,
    DirectionTapeBundle,
    _validate_direction_initial_motor_states,
    _validate_direction_tape_1d,
    extract_mark_schedule,
    validate_direction_tape_schedules,
)
from .toolchain import (
    CudaToolchain,
    CudaToolchainError,
    PtxasDiagnostics,
    default_cache_dir,
    find_toolchain,
    parse_ptxas_log,
)

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

_ISSUE_DT_S = 0.0125
_FRAME_HZ = 160.0
_FRAME_DT_S = 0.00625
_INT32_MAX = 2_147_483_647

_VALID_SAMPLE_FIELDS: tuple[str, ...] = (
    "view",
    "delta",
    "x",
    "rings",
    "copies",
    "cycles",
    "extents",
    "tangent",
    "pivot_shape",
)


class _CellsCfWave2bArgs(ct.Structure):
    """C ABI extension struct matching ``CellsCfWave2bArgs`` in ``swimmer_driver.cu``."""

    _fields_ = [
        ("seed_x_batched", ct.c_int),
        ("seed_delta_batched", ct.c_int),
        ("bath_tape_start", ct.c_int),
        ("bath_tape_end", ct.c_int),
        ("record_exch_bath", ct.c_int),
        ("max_native_direction_tape_out", ct.c_int),
        ("record_native_direction_tape", ct.c_int),
        ("n_sample_frames", ct.c_int),
        ("h_initial_ring_states", ct.POINTER(ct.c_int)),
        ("h_seed_jump_copies", ct.POINTER(ct.c_int32)),
        ("h_initial_pivot_shape", ct.POINTER(ct.c_double)),
        ("h_bath_tape", ct.POINTER(ct.c_double)),
        ("h_exch_bath_out", ct.POINTER(ct.c_double)),
        ("h_native_direction_tape_out", ct.POINTER(ct.c_int32)),
        ("h_final_native_ring_states", ct.POINTER(ct.c_int)),
        ("h_sample_frame_to_slot", ct.POINTER(ct.c_int)),
        ("h_sample_view", ct.POINTER(ct.c_double)),
        ("h_sample_delta", ct.POINTER(ct.c_double)),
        ("h_sample_x", ct.POINTER(ct.c_double)),
        ("h_sample_rings", ct.POINTER(ct.c_int)),
        ("h_sample_copies", ct.POINTER(ct.c_int32)),
        ("h_sample_cycles", ct.POINTER(ct.c_double)),
        ("h_sample_extents", ct.POINTER(ct.c_double)),
        ("h_sample_tangent", ct.POINTER(ct.c_double)),
        ("h_sample_pivot_shape", ct.POINTER(ct.c_double)),
        ("h_initial_motor_states", ct.POINTER(ct.c_int)),
    ]


class _CellsCfWave2bFinishArgs(ct.Structure):
    """C ABI extension struct matching ``CellsCfWave2bFinishArgs`` in ``swimmer_driver.cu``."""

    _fields_ = [
        ("max_native_direction_tape_out", ct.c_int),
        ("max_exch_bath_len", ct.c_int),
        ("h_native_direction_tape_out", ct.POINTER(ct.c_int32)),
        ("h_final_native_ring_states", ct.POINTER(ct.c_int)),
        ("h_exch_bath_out", ct.POINTER(ct.c_double)),
    ]


def _resolve_initial_tangents_arg(
    initial_tangents: np.ndarray | None,
    initial_tangent: np.ndarray | None,
) -> np.ndarray | None:
    if initial_tangents is not None and initial_tangent is not None:
        raise ValueError("Cannot supply both initial_tangent and initial_tangents")
    return initial_tangents if initial_tangents is not None else initial_tangent


def _parse_strict_int_array(raw: Any, label: str) -> np.ndarray:
    """Parse an integer array strictly rejecting booleans, floats, and object entries."""
    if not isinstance(raw, np.ndarray):
        def _chk(obj: Any) -> None:
            if isinstance(obj, np.ndarray):
                if obj.dtype == np.dtype(object):
                    for elem in obj.flat:
                        _chk(elem)
                elif obj.dtype == np.bool_ or not np.issubdtype(obj.dtype, np.integer):
                    raise ValueError(f"{label} must have an integer dtype, got {obj.dtype}")
            elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
                for item in obj:
                    _chk(item)
            elif isinstance(obj, (bool, np.bool_)) or not isinstance(obj, (int, np.integer)):
                raise ValueError(
                    f"{label} must contain strict integers (rejecting bool/float), got {obj!r}"
                )

        _chk(raw)
    arr = np.asarray(raw)
    if arr.dtype == np.dtype(object):
        vals: list[int] = []
        for elem in arr.flat:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                raise ValueError(
                    f"{label} must contain strict integers (rejecting bool/float), got {elem!r}"
                )
            vals.append(int(elem))
        try:
            return np.array(vals, dtype=np.int64).reshape(arr.shape)
        except OverflowError as exc:
            raise ValueError(f"{label} entries exceed supported int64 range") from exc
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label} must have an integer dtype, got {arr.dtype}")
    if np.issubdtype(arr.dtype, np.unsignedinteger) and arr.size > 0:
        if bool(np.any(arr > np.uint64(_INT32_MAX))):
            raise ValueError(f"{label} entries exceed supported int32 range [0, {_INT32_MAX}]")
    return arr.astype(np.int64, copy=False)


def _as_numeric_f64_array(raw: Any, label: str) -> np.ndarray:
    """Convert numeric array to contiguous float64, rejecting bool and non-numeric inputs."""
    arr = np.asarray(raw)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{label} must have a numeric dtype, got {arr.dtype!r}")
    return np.ascontiguousarray(arr, dtype=np.float64)


class CudaExecutionError(RuntimeError):
    """Raised when a CUDA kernel or runtime call fails or receives invalid inputs."""


_BASELINE_ERROR_MESSAGES: dict[int, str] = {
    0: "Success",
    # Negative host API codes (-1..-11)
    -1: "Invalid null pointer or non-positive dimension argument",
    -2: "Missing imposed command schedule array or mark buffer capacity exceeded",
    -3: "Invalid Chebyshev policy table index or missing table data",
    -4: "Invalid GPU Philox tape generation arguments",
    -5: "GPU Philox mark generation overflowed max_marks_per_shaft",
    -6: "Total motor marks exceeded int32 indexing limit",
    -7: "Missing prescribed bath levels array for cell with has_levels != 0",
    -8: "Invalid viz recording stride, channel count, or null output buffer",
    -9: "Invalid max_switch_events or null switch-event output buffer",
    -10: "Invalid world field mode or non-positive baseline concentration",
    -11: "Invalid or inconsistent motor proposal_bound_rate_s",
    # Positive device error codes (1..23)
    1: "Non-positive physics step dt or initial physical flux evaluation failed",
    2: "Initial physical flux evaluation or single-step chemical derivative failed",
    3: "Half-step chemical predictor derivative failed",
    4: "Midpoint physical flux evaluation failed",
    6: "Chemistry substep stage-A derivative failed",
    7: "Chemistry substep stage-B derivative or entropy/heat positivity failed",
    8: "Chemistry substep species concentration became non-positive or non-finite",
    12: "Invalid motor event shaft index or zero token",
    13: "Inconsistent motor entry acceptance state transition",
    17: "External step bath concentration was non-positive or non-finite",
    18: "Non-monotonic event/arc integration timestamp",
    19: "Non-finite physical or chemical secant heat",
    20: "Negative secant channel heat exceeded -1e-13 pJ guard",
    21: "Policy command evaluation failed (e.g. Chebyshev lookup out of range)",
    22: "Applied motor command rate exceeded proposal_bound_rate_s or was non-finite",
    23: "Initial environmental substrate concentration was non-positive or non-finite",
}


def decode_cuda_error(code: int) -> str:
    """Decode a host return code (negative) or device cell error code (positive)."""
    c = int(code)
    if c in HOOK_ERROR_MESSAGES:
        return HOOK_ERROR_MESSAGES[c]
    if c in _BASELINE_ERROR_MESSAGES:
        return _BASELINE_ERROR_MESSAGES[c]
    if c <= -1000:
        return f"CUDA runtime error cudaError_t={-(c + 1000)} (rc={c})"
    return f"Unknown CUDA backend error code {c}"


def _build_cache_header_bytes(header_src: str) -> bytes:
    """Return canonical non-comment lines of a rendered header for ``.so`` cache keying.

    Excludes ``//`` comment lines (such as the IR SHA-256 banner) so changing
    only read-only global table payloads (e.g. Hook A LUT coefficients at
    identical grid/degree/fallback metadata) hits the compiled ``.so`` cache
    with zero NVCC recompilation.
    """
    body_lines = [ln for ln in header_src.splitlines() if not ln.lstrip().startswith("//")]
    return "\n".join(body_lines).encode("utf-8")


def make_view_names(n_shafts: int = 5) -> tuple[str, ...]:
    """Return the neutral view column names for a ``n_shafts``-motor swimmer."""
    return (
        "time_s",
        "x",
        "y",
        "z",
        "hx",
        "hy",
        "hz",
        "tx",
        "ty",
        "tz",
        "remaining",
        "angular",
        "free_s",
        "cw",
        "entries",
        "returns",
        "turns",
        "distance_um",
        "held_uM",
        "exposure_uM_s",
        "speed_um_s",
        "energy_ratio",
        "pH",
        "pmf_mV",
        "voltage_mV",
        "redox_fraction",
        "activity",
        "surrogate_log",
        "fixed_transport_mM",
        "leak_mM",
        "shaft_mM",
        "body_heat_pJ",
        "bath_pJ",
        "fluid_heat_pJ",
        "shaft_work_pJ",
        "reaction_heat_pJ",
        "additional_bath_pJ",
        "fuel_G_pJ",
        "minimum_step_heat_pJ",
        "minimum_biochemical_uM",
        "minimum_pool_mM",
        "minimum_energy_ratio",
        "substeps",
        "arc_ends",
        "last_dt_s",
        "minimum_acceptor_mM",
        "signal_charge_mM",
        "reference_log_substrate",
        "molecular_log_substrate",
        "reference_substrate_mM",
        "molecular_substrate_mM",
        *(f"motor{i}" for i in range(n_shafts)),
        *(f"occupancy{i}" for i in range(n_shafts)),
        *(f"sites{i}" for i in range(n_shafts)),
    )


def make_event_names(n_shafts: int = 5) -> tuple[str, ...]:
    """Return the neutral event column names for a ``n_shafts``-motor swimmer."""
    return (
        "time_s",
        "shaft",
        "token",
        "draw",
        "threshold",
        "duration",
        "angle",
        "azimuth",
        "applied",
        "free",
        "ready",
        "switch",
        "start",
        "cw_before",
        "arc_before",
        "x",
        "hx",
        "field",
        "energy_ratio",
        "pmf_mV",
        *(f"token{i}" for i in range(n_shafts)),
        *(f"rate{i}" for i in range(n_shafts)),
    )


VIEW_NAMES = make_view_names(5)
VIEW_ROW = {name: i for i, name in enumerate(VIEW_NAMES)}
EVENT_NAMES = make_event_names(5)
EVENT_COL = {name: i for i, name in enumerate(EVENT_NAMES)}


def validate_clocks(
    seconds: float,
    physics: int = 1,
    bath: int = 1,
    chemistry: int = 2,
) -> tuple[int, int, int, int, float]:
    """Validate refinement clocks and return ``(n_issues, n_frames, step_ticks, exch_ticks, h)``."""
    if isinstance(seconds, (bool, np.bool_)):
        raise ValueError(f"seconds must be a positive number, got {seconds!r}")
    sec = float(seconds)
    if not (math.isfinite(sec) and sec > 0.0):
        raise ValueError(f"seconds must be finite and positive, got {seconds!r}")
    n_issues = int(round(sec / _ISSUE_DT_S))
    if n_issues <= 0 or abs(sec - n_issues * _ISSUE_DT_S) > 1.0e-9:
        raise ValueError(
            f"seconds={seconds!r} must be a positive multiple of {_ISSUE_DT_S} s (80 Hz)"
        )
    for cname, val in (("physics", physics), ("bath", bath), ("chemistry", chemistry)):
        if (
            isinstance(val, (bool, np.bool_))
            or not isinstance(val, (int, np.integer))
            or int(val) <= 0
        ):
            raise ValueError(f"{cname} clock divisor must be a positive integer, got {val!r}")
    ph, ba, ch = int(physics), int(bath), int(chemistry)
    if (4 * ph) % ba != 0:
        raise ValueError(
            f"Incommensurate clocks: (4 * physics) % bath != 0 "
            f"(physics={ph}, bath={ba}, chemistry={ch})"
        )
    step_ticks = 64 * ph
    exchange_ticks = (4 * ph) // ba
    if exchange_ticks <= 0 or (step_ticks // 2) % exchange_ticks != 0:
        raise ValueError(
            f"Invalid clock subdivision: step_ticks={step_ticks}, exchange_ticks={exchange_ticks}"
        )
    h_phys = _ISSUE_DT_S / step_ticks
    return n_issues, 2 * n_issues, step_ticks, exchange_ticks, h_phys


DEFAULT_AUTO_WARP_MAX_BATCH = 896  # Fallback when no CUDA runtime sm_count is supplied


def compute_auto_warp_max_batch(sm_count: int | None) -> int:
    """Return ``min(1024, 16 * sm_count)``, or ``896`` when ``sm_count is None``."""
    if sm_count is None:
        return DEFAULT_AUTO_WARP_MAX_BATCH
    if isinstance(sm_count, (bool, np.bool_)) or not isinstance(sm_count, (int, np.integer)):
        raise ValueError(f"sm_count must be a positive integer or None, got {sm_count!r}")
    sm = int(sm_count)
    if sm <= 0:
        raise ValueError(f"sm_count must be a positive integer, got {sm_count!r}")
    return min(1024, 16 * sm)


def _validate_auto_warp_max_batch(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"auto_warp_max_batch must be a non-negative integer or None, got {value!r}"
        )
    out = int(value)
    if out < 0:
        raise ValueError(f"auto_warp_max_batch must be a non-negative integer, got {value!r}")
    return out


def resolve_kernel_mode(
    batch_size: int,
    kernel_mode: int | str = "auto",
    *,
    auto_warp_max_batch: int | None = None,
    sm_count: int | None = None,
    has_discrete_jumps: bool = False,
) -> int:
    """Resolve ``kernel_mode`` into ``0`` (thread-per-cell) or ``1`` (warp-per-cell).

    In ``auto`` mode, when ``has_discrete_jumps`` is ``True``, unconditionally
    selects 32-lane SMEM warp-per-cell (``1``) to avoid the thread-mode stack
    spill and serialized jump-channel scan cliff above ``auto_warp_max_batch``.
    Otherwise, when ``auto_warp_max_batch`` is ``None``, the crossover is
    ``compute_auto_warp_max_batch(sm_count)`` (``min(1024, 16 * sm_count)``, or
    ``896`` when ``sm_count is None``): ``B <= threshold`` uses 32-lane SMEM
    warp-per-cell (``1``) and ``B > threshold`` uses coalesced SoA thread-per-cell
    (``0``). An explicit non-negative ``auto_warp_max_batch`` always overrides
    ``sm_count`` (``0`` forces thread mode for all ``B >= 1`` when
    ``has_discrete_jumps`` is ``False``). Explicit ``kernel_mode`` values
    (``"thread"`` / ``"warp"`` / ``0`` / ``1``) are always honored verbatim.
    """
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    b_int = int(batch_size)
    if b_int <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(has_discrete_jumps, bool):
        raise ValueError(
            f"has_discrete_jumps must be a bool, got {has_discrete_jumps!r}"
        )
    threshold: int | None = (
        None
        if auto_warp_max_batch is None
        else _validate_auto_warp_max_batch(auto_warp_max_batch)
    )
    sm_threshold = compute_auto_warp_max_batch(sm_count)
    if isinstance(kernel_mode, str):
        key = kernel_mode.strip().lower()
        if key == "auto":
            if has_discrete_jumps:
                return 1
            eff_threshold = sm_threshold if threshold is None else threshold
            return 1 if b_int <= eff_threshold else 0
        if key in ("thread", "thread_per_cell", "soa"):
            return 0
        if key in ("warp", "warp_per_cell", "smem"):
            return 1
        raise ValueError(f"Unsupported kernel_mode: {kernel_mode!r}")
    if isinstance(kernel_mode, (bool, np.bool_)) or not isinstance(
        kernel_mode, (int, np.integer)
    ):
        raise ValueError(f"kernel_mode must be 0, 1, or string, got {kernel_mode!r}")
    mode_i = int(kernel_mode)
    if mode_i not in (0, 1):
        raise ValueError(f"kernel_mode must be 0 (thread) or 1 (warp), got {kernel_mode!r}")
    return mode_i


def resolve_viz_channel_layout(
    policy: RecordingPolicy,
    n_shafts: int,
    n_frames: int,
) -> tuple[int, tuple[str, ...], np.ndarray, np.ndarray]:
    """Resolve decimated viz stride, channel names, device column IDs, and frame times."""
    if policy.tier != "viz":
        raise ValueError(f"resolve_viz_channel_layout requires tier='viz', got {policy.tier!r}")
    view_names = make_view_names(n_shafts)
    col_map: dict[str, int] = {nm: idx for idx, nm in enumerate(view_names)}
    col_map["exposure_lo"] = -1
    col_map["pivot_shape0"] = -20
    col_map["pivot_shape1"] = -21
    col_map["elastic_storage_pJ"] = -22
    col_map["hinge_heat_pJ"] = -23
    phase_names = tuple(f"rotor_phase{k}" for k in range(n_shafts)) + ("body_roll",)
    if policy.accumulate_rotor_phases:
        for k in range(n_shafts):
            col_map[f"rotor_phase{k}"] = -10 - k
        col_map["body_roll"] = -2

    default_channels = (
        DEFAULT_VIZ_CHANNELS + phase_names
        if policy.accumulate_rotor_phases
        else DEFAULT_VIZ_CHANNELS
    )

    if policy.viz_channels is not None:
        selected = tuple(policy.viz_channels)
    elif policy.channel_mask is not None:
        if isinstance(policy.channel_mask, int):
            bits = int(policy.channel_mask)
            if bits >= (1 << len(default_channels)):
                raise ValueError(
                    f"Integer channel_mask={bits:#x} enables bits beyond "
                    f"{len(default_channels)} default viz channels"
                )
            selected = tuple(
                ch for idx, ch in enumerate(default_channels) if (bits & (1 << idx)) != 0
            )
            if not selected:
                raise ValueError("Integer channel_mask selected zero viz channels")
        else:
            for ch in policy.channel_mask:
                if ch not in col_map:
                    if ch in phase_names and not policy.accumulate_rotor_phases:
                        raise ValueError(
                            f"Channel {ch!r} requires accumulate_rotor_phases=True"
                        )
                    raise ValueError(f"Unknown viz channel in channel_mask: {ch!r}")
            selected = tuple(ch for ch, on in policy.channel_mask.items() if on)
    else:
        selected = default_channels

    col_ids: list[int] = []
    for ch in selected:
        if ch not in col_map:
            if ch in phase_names and not policy.accumulate_rotor_phases:
                raise ValueError(f"Viz channel {ch!r} requires accumulate_rotor_phases=True")
            raise ValueError(f"Unknown viz channel: {ch!r}")
        col_ids.append(col_map[ch])

    if policy.viz_hz is not None:
        if policy.viz_hz > _FRAME_HZ + 1.0e-9:
            raise ValueError(
                f"viz_hz={policy.viz_hz} exceeds native {_FRAME_HZ:.1f} Hz frame rate"
            )
        hz_stride = max(1, int(round(_FRAME_HZ / policy.viz_hz)))
        if policy.viz_stride is not None and policy.viz_stride != hz_stride:
            raise ValueError(
                f"Conflicting viz_stride={policy.viz_stride} and viz_hz={policy.viz_hz} "
                f"(expected stride {hz_stride} at {_FRAME_HZ:.1f} Hz)"
            )
        stride = hz_stride
    elif policy.viz_stride is not None:
        stride = int(policy.viz_stride)
    else:
        stride = 8  # default 20 Hz (<= 2% forensic D2H/VRAM)

    n_viz_frames = (n_frames // stride) + 1
    viz_times = np.arange(n_viz_frames, dtype=np.float64) * (stride * _FRAME_DT_S)
    return stride, selected, np.ascontiguousarray(col_ids, dtype=np.int32), viz_times


def _ptr(arr: np.ndarray | None, ctype: type = ct.c_double):
    if arr is None:
        return ct.POINTER(ctype)()
    return arr.ctypes.data_as(ct.POINTER(ctype))


@dataclass(frozen=True)
class CudaDeviceInfo:
    """Runtime CUDA device properties queried from ``cudaGetDeviceProperties``."""

    device_id: int
    sm_major: int
    sm_minor: int
    sm_count: int
    l2_cache_bytes: int
    total_global_mem_bytes: int
    max_optin_smem_bytes: int = 0


@dataclass
class _DeviceReadOnlyTables:
    """Per-device persistent read-only global memory handles (L2-cached via __ldg)."""

    device_id: int
    coupled_lut_ptr: int = 0
    coupled_lut_sha256: str = ""
    coupled_lut_nbytes: int = 0
    ring_weight_ptr: int = 0
    switch_rate_ptr: int = 0
    switch_log_ptr: int = 0
    switch_rings_sha256: str = ""
    switch_rings_nbytes: int = 0


@dataclass
class BatchResult:
    """Outputs, recording metadata, and phase timings from a fused CUDA trajectory run."""

    final_view: np.ndarray            # [B, view_COUNT]
    final_delta: np.ndarray           # [B, n_pools]
    final_x: np.ndarray               # [B, n_internal]
    final_cycles: np.ndarray          # [B, n_cycles]
    final_extents: np.ndarray | None  # [B, n_reactions] or None
    final_heat: np.ndarray            # [B, 3]
    final_low: np.ndarray             # [B]
    events: list[np.ndarray] | None   # list of [nmarks_b, event_COUNT] or None
    proposed: np.ndarray | None       # [B, n_issues + 1, n_shafts] or None
    applied: np.ndarray | None        # [B, n_issues + 1, n_shafts] or None
    frames_low: np.ndarray | None     # [B, 2*n_issues + 1] or None
    frames_view: np.ndarray | None
    frames_delta: np.ndarray | None
    frames_x: np.ndarray | None
    frames_cycles: np.ndarray | None
    frames_extents: np.ndarray | None
    err_codes: np.ndarray             # [B]
    timings_ms: dict[str, float]
    viz_frames: np.ndarray | None = None
    viz_times_s: np.ndarray | None = None
    viz_channel_names: tuple[str, ...] | None = None
    viz_switches: list[np.ndarray] | None = None
    final_rotor_phases: np.ndarray | None = None
    final_pivot_aux: np.ndarray | None = None
    final_jump_stats: np.ndarray | None = None
    final_jump_copies: np.ndarray | None = None
    jump_logs: list[np.ndarray] | None = None
    direction_tape: DirectionTapeBundle | None = None
    final_switch_stats: np.ndarray | None = None
    final_ring_states: np.ndarray | None = None
    thinned_logs: list[np.ndarray] | None = None
    recording_tier: str = "study"
    metadata: dict[str, Any] = field(default_factory=dict)
    native_direction_tape: DirectionTapeBundle | None = None
    final_native_ring_states: np.ndarray | None = None
    exch_bath_uM: np.ndarray | None = None
    sample_frames: np.ndarray | None = None
    sample_times_s: np.ndarray | None = None
    sample_view: np.ndarray | None = None
    sample_delta: np.ndarray | None = None
    sample_x: np.ndarray | None = None
    sample_rings: np.ndarray | None = None
    sample_copies: np.ndarray | None = None
    sample_cycles: np.ndarray | None = None
    sample_extents: np.ndarray | None = None
    sample_tangent: np.ndarray | None = None
    sample_pivot_shape: np.ndarray | None = None

    @property
    def final_elastic_storage_pJ(self) -> np.ndarray | None:
        if self.final_pivot_aux is None:
            return None
        return self.final_pivot_aux[:, 2]

    @property
    def final_hinge_heat_pJ(self) -> np.ndarray | None:
        if self.final_pivot_aux is None:
            return None
        return self.final_pivot_aux[:, 3]

    @property
    def final_switch_heat_pJ(self) -> np.ndarray | None:
        if self.final_switch_stats is None:
            return None
        return self.final_switch_stats[:, 0]

    @property
    def final_switch_dG_pJ(self) -> np.ndarray | None:
        if self.final_switch_stats is None:
            return None
        return self.final_switch_stats[:, 1]


def _slice_tables_for_indices(
    chebyshev_tables: Sequence[ChebyshevPolicyTable] | None,
    table_ids: np.ndarray | None,
    indices: np.ndarray,
    *,
    pol_arr: np.ndarray | None = None,
) -> tuple[list[ChebyshevPolicyTable] | None, np.ndarray | None]:
    """Slice & remap ``chebyshev_tables`` to only tables referenced by ``indices``."""
    if not chebyshev_tables:
        return None, None
    if pol_arr is not None and not np.any(pol_arr[indices] == int(PolicyMode.CHEBYSHEV_LOOKUP)):
        return None, None
    if table_ids is None:
        return [chebyshev_tables[0]], np.zeros(len(indices), dtype=np.int32)
    sub_tids = table_ids[indices]
    used = np.unique(sub_tids)
    sub_tables = [chebyshev_tables[int(u)] for u in used]
    local_tids = np.searchsorted(used, sub_tids).astype(np.int32)
    return sub_tables, local_tids


PrecomputedTapeInput = (
    PrecomputedTapes
    | Mapping[str, Any]
    | tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]
)

DirectionTapeInput = DirectionTapeBundle | Mapping[str, Any] | Sequence[np.ndarray]


def _validate_optional_bound_value(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label} must be a finite positive float, got {value!r}")
    out = float(value)
    if not (math.isfinite(out) and out > 0.0):
        raise ValueError(f"{label} must be finite and strictly positive, got {value!r}")
    return out


def _extract_tape_bound_rate(precomputed_tapes: Any) -> float | None:
    """Extract an optional ``bound_rate_s`` tag from precomputed motor-event tapes."""
    if isinstance(precomputed_tapes, PrecomputedTapes):
        return _validate_optional_bound_value(
            precomputed_tapes.bound_rate_s, "precomputed_tapes['bound_rate_s']"
        )
    if isinstance(precomputed_tapes, Mapping):
        if "bound_rate_s" not in precomputed_tapes or precomputed_tapes["bound_rate_s"] is None:
            return None
        return _validate_optional_bound_value(
            precomputed_tapes["bound_rate_s"], "precomputed_tapes['bound_rate_s']"
        )
    return None


def _validate_event_mode_value(value: Any, label: str) -> str:
    if not isinstance(value, str) or value not in ("baseline", "reversible"):
        raise ValueError(f"{label} must be 'baseline' or 'reversible', got {value!r}")
    return value


def _validate_positive_int_tag(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    iv = int(value)
    if iv < 1:
        raise ValueError(f"{label} must be >= 1, got {value!r}")
    return iv


def _extract_clock_dt_from_mapping(mapping: Mapping[str, Any], label: str) -> float | None:
    dt_val: float | None = None
    if "issue_dt_s" in mapping and mapping["issue_dt_s"] is not None:
        dt_val = _validate_optional_bound_value(mapping["issue_dt_s"], f"{label}['issue_dt_s']")
    if "dt" in mapping and mapping["dt"] is not None:
        dt_alias = _validate_optional_bound_value(mapping["dt"], f"{label}['dt']")
        if dt_val is not None and not math.isclose(
            dt_val, dt_alias, rel_tol=1.0e-15, abs_tol=1.0e-15
        ):
            raise ValueError(
                f"Contradictory {label}['issue_dt_s']={dt_val!r} and ['dt']={dt_alias!r}"
            )
        dt_val = dt_alias
    for hz_key in ("issue_hz", "clock_hz"):
        if hz_key in mapping and mapping[hz_key] is not None:
            hz = _validate_optional_bound_value(mapping[hz_key], f"{label}[{hz_key!r}]")
            dt_hz = 1.0 / hz
            if dt_val is not None and not math.isclose(
                dt_val, dt_hz, rel_tol=1.0e-15, abs_tol=1.0e-15
            ):
                raise ValueError(
                    f"Contradictory {label} issue_dt_s={dt_val!r} and {hz_key}={hz!r}"
                )
            dt_val = dt_hz
    return dt_val


def _extract_precomputed_tape_meta(precomputed_tapes: Any) -> dict[str, Any]:
    """Extract and validate optional metadata tags from ``PrecomputedTapes`` or mapping."""
    meta: dict[str, Any] = {}
    if isinstance(precomputed_tapes, PrecomputedTapes):
        meta["event_mode"] = precomputed_tapes.event_mode
        if precomputed_tapes.n_shafts is not None:
            meta["n_shafts"] = int(precomputed_tapes.n_shafts)
        if precomputed_tapes.issue_dt_s is not None:
            meta["issue_dt_s"] = float(precomputed_tapes.issue_dt_s)
        if precomputed_tapes.n_issues is not None:
            meta["n_issues"] = int(precomputed_tapes.n_issues)
        if precomputed_tapes.duration_s is not None:
            meta["duration_s"] = float(precomputed_tapes.duration_s)
        return meta
    if isinstance(precomputed_tapes, Mapping):
        if "event_mode" in precomputed_tapes and precomputed_tapes["event_mode"] is not None:
            meta["event_mode"] = _validate_event_mode_value(
                precomputed_tapes["event_mode"], "precomputed_tapes['event_mode']"
            )
        if "n_shafts" in precomputed_tapes and precomputed_tapes["n_shafts"] is not None:
            meta["n_shafts"] = _validate_positive_int_tag(
                precomputed_tapes["n_shafts"], "precomputed_tapes['n_shafts']"
            )
        dt_val = _extract_clock_dt_from_mapping(precomputed_tapes, "precomputed_tapes")
        if dt_val is not None:
            meta["issue_dt_s"] = dt_val
        if "n_issues" in precomputed_tapes and precomputed_tapes["n_issues"] is not None:
            meta["n_issues"] = _validate_positive_int_tag(
                precomputed_tapes["n_issues"], "precomputed_tapes['n_issues']"
            )
        if "duration_s" in precomputed_tapes and precomputed_tapes["duration_s"] is not None:
            meta["duration_s"] = _validate_optional_bound_value(
                precomputed_tapes["duration_s"], "precomputed_tapes['duration_s']"
            )
    return meta


def _extract_direction_tape_meta(
    direction_tape: Any,
    tapes_list: list[np.ndarray],
    *,
    expected_n_shafts: int | None = None,
) -> dict[str, Any]:
    """Extract and validate optional clock/mode/schedule/motor metadata from ``direction_tape``."""
    meta: dict[str, Any] = {}
    if isinstance(direction_tape, DirectionTapeBundle):
        meta["event_mode"] = direction_tape.event_mode
        if direction_tape.issue_dt_s is not None:
            meta["issue_dt_s"] = float(direction_tape.issue_dt_s)
        if direction_tape.n_issues is not None:
            meta["n_issues"] = int(direction_tape.n_issues)
        if direction_tape.duration_s is not None:
            meta["duration_s"] = float(direction_tape.duration_s)
        if direction_tape.event_schedules is not None:
            meta["event_schedules"] = list(direction_tape.event_schedules)
        if direction_tape.initial_motor_states is not None:
            meta["initial_motor_states"] = _validate_direction_initial_motor_states(
                direction_tape.initial_motor_states,
                batch_size=len(tapes_list),
                n_shafts=(
                    int(expected_n_shafts)
                    if expected_n_shafts is not None
                    else int(direction_tape.n_shafts)
                ),
                label="direction_tape.initial_motor_states",
            )
        return meta
    if isinstance(direction_tape, Mapping):
        if "event_mode" in direction_tape and direction_tape["event_mode"] is not None:
            meta["event_mode"] = _validate_event_mode_value(
                direction_tape["event_mode"], "direction_tape['event_mode']"
            )
        dt_val = _extract_clock_dt_from_mapping(direction_tape, "direction_tape")
        if dt_val is not None:
            meta["issue_dt_s"] = dt_val
        if "n_issues" in direction_tape and direction_tape["n_issues"] is not None:
            meta["n_issues"] = _validate_positive_int_tag(
                direction_tape["n_issues"], "direction_tape['n_issues']"
            )
        if "duration_s" in direction_tape and direction_tape["duration_s"] is not None:
            meta["duration_s"] = _validate_optional_bound_value(
                direction_tape["duration_s"], "direction_tape['duration_s']"
            )
        if "event_schedules" in direction_tape and direction_tape["event_schedules"] is not None:
            raw_sc = direction_tape["event_schedules"]
            if isinstance(raw_sc, (str, bytes)) or not isinstance(raw_sc, Sequence):
                raise ValueError("direction_tape['event_schedules'] must be a sequence")
            if len(raw_sc) != len(tapes_list):
                raise ValueError(
                    f"direction_tape['event_schedules'] length {len(raw_sc)} != "
                    f"tapes length {len(tapes_list)}"
                )
            sched_list: list[np.ndarray] = []
            for idx_s, (sc_raw, tp_b) in enumerate(zip(raw_sc, tapes_list, strict=True)):
                sc = extract_mark_schedule(
                    sc_raw, label=f"direction_tape['event_schedules'][{idx_s}]"
                )
                if sc.shape[0] != tp_b.shape[0]:
                    raise ValueError(
                        f"direction_tape['event_schedules'][{idx_s}] length {sc.shape[0]} != "
                        f"tapes[{idx_s}] length {tp_b.shape[0]}"
                    )
                sched_list.append(sc)
            meta["event_schedules"] = sched_list
        if (
            "initial_motor_states" in direction_tape
            and direction_tape["initial_motor_states"] is not None
        ):
            ns_tag: int | None = None
            if "n_shafts" in direction_tape and direction_tape["n_shafts"] is not None:
                ns_tag = _validate_positive_int_tag(
                    direction_tape["n_shafts"], "direction_tape['n_shafts']"
                )
                if expected_n_shafts is not None and ns_tag != int(expected_n_shafts):
                    raise ValueError(
                        f"direction_tape['n_shafts']={ns_tag} != expected {int(expected_n_shafts)}"
                    )
            ns_use = int(expected_n_shafts) if expected_n_shafts is not None else ns_tag
            meta["initial_motor_states"] = _validate_direction_initial_motor_states(
                direction_tape["initial_motor_states"],
                batch_size=len(tapes_list),
                n_shafts=ns_use,
                label="direction_tape['initial_motor_states']",
            )
    return meta


def _extract_tape_exit_bound_rate(precomputed_tapes: Any) -> tuple[bool, float | None]:
    """Return ``(has_exit_tag, exit_bound_rate_s)`` for precomputed motor-event tapes."""
    if isinstance(precomputed_tapes, PrecomputedTapes):
        ex = precomputed_tapes.exit_bound_rate_s
        if ex is None:
            return True, None
        return True, _validate_optional_bound_value(ex, "precomputed_tapes['exit_bound_rate_s']")
    if isinstance(precomputed_tapes, Mapping):
        has_ex_key = "exit_bound_rate_s" in precomputed_tapes
        ev_mode = (
            _validate_event_mode_value(
                precomputed_tapes["event_mode"], "precomputed_tapes['event_mode']"
            )
            if "event_mode" in precomputed_tapes and precomputed_tapes["event_mode"] is not None
            else None
        )
        if not has_ex_key:
            if ev_mode == "baseline":
                return True, None
            if ev_mode == "reversible":
                raise ValueError(
                    "precomputed_tapes declares event_mode='reversible' but omits "
                    "'exit_bound_rate_s'"
                )
            return False, None
        ex = precomputed_tapes["exit_bound_rate_s"]
        if ex is None:
            if ev_mode == "reversible":
                raise ValueError(
                    "precomputed_tapes declares event_mode='reversible' with "
                    "exit_bound_rate_s=None"
                )
            return True, None
        ex_v = _validate_optional_bound_value(ex, "precomputed_tapes['exit_bound_rate_s']")
        if ev_mode == "baseline":
            raise ValueError(
                f"precomputed_tapes declares event_mode='baseline' with positive "
                f"exit_bound_rate_s={ex_v!r}"
            )
        return True, ex_v
    return False, None


def _unpack_precomputed_tapes(
    precomputed_tapes: Any,
) -> tuple[Any, Any, Any, Any, float | None, float | None]:
    """Unpack ``PrecomputedTapes``, mapping dict, or raw 4-tuple into arrays + optional bounds."""
    if isinstance(precomputed_tapes, PrecomputedTapes):
        bound = _validate_optional_bound_value(
            precomputed_tapes.bound_rate_s, "precomputed_tapes['bound_rate_s']"
        )
        ex = (
            None
            if precomputed_tapes.exit_bound_rate_s is None
            else _validate_optional_bound_value(
                precomputed_tapes.exit_bound_rate_s, "precomputed_tapes['exit_bound_rate_s']"
            )
        )
        return (
            precomputed_tapes.headings,
            precomputed_tapes.marks,
            precomputed_tapes.kicks,
            precomputed_tapes.noise,
            bound,
            ex,
        )
    if isinstance(precomputed_tapes, Mapping):
        required = ("headings", "marks", "kicks", "noise")
        missing = [k for k in required if k not in precomputed_tapes]
        if missing:
            raise ValueError(
                f"precomputed_tapes mapping missing required keys {missing!r}; "
                f"expected {required!r} (plus 'bound_rate_s')"
            )
        bound = _extract_tape_bound_rate(precomputed_tapes)
        _, ex = _extract_tape_exit_bound_rate(precomputed_tapes)
        return (
            precomputed_tapes["headings"],
            precomputed_tapes["marks"],
            precomputed_tapes["kicks"],
            precomputed_tapes["noise"],
            bound,
            ex,
        )
    if (
        isinstance(precomputed_tapes, Sequence)
        and not isinstance(precomputed_tapes, (str, bytes))
        and len(precomputed_tapes) == 4
    ):
        h_in, m_in, k_in, n_in = precomputed_tapes
        return h_in, m_in, k_in, n_in, None, None
    raise ValueError(
        "precomputed_tapes must be a PrecomputedTapes bundle, a mapping with keys "
        "('headings', 'marks', 'kicks', 'noise', optional 'bound_rate_s'), or a 4-tuple "
        "(headings, marks, kicks, noise)"
    )


def _slice_precomputed_tapes(
    precomputed_tapes: PrecomputedTapeInput | None,
    indices: np.ndarray,
) -> (
    PrecomputedTapes
    | dict[str, Any]
    | tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]
    | None
):
    """Slice precomputed event tapes cleanly along an arbitrary index array.

    Preserves exact tag-key presence on ``Mapping`` inputs (never dropping or
    fabricating ``bound_rate_s`` / ``exit_bound_rate_s``).
    """
    if precomputed_tapes is None:
        return None
    if isinstance(precomputed_tapes, PrecomputedTapes):
        return precomputed_tapes.select(indices)
    h_all, m_all, k_all, n_all, bound, ex_bound = _unpack_precomputed_tapes(precomputed_tapes)
    h_sub = np.ascontiguousarray(np.asarray(h_all, dtype=np.float64)[indices], dtype=np.float64)
    m_sub = [m_all[int(i)] for i in indices]
    k_sub = np.ascontiguousarray(np.asarray(k_all, dtype=np.float64)[indices], dtype=np.float64)
    n_sub = np.ascontiguousarray(np.asarray(n_all, dtype=np.float64)[indices], dtype=np.float64)
    if isinstance(precomputed_tapes, Mapping):
        out: dict[str, Any] = {
            "headings": h_sub,
            "marks": m_sub,
            "kicks": k_sub,
            "noise": n_sub,
        }
        if "bound_rate_s" in precomputed_tapes:
            out["bound_rate_s"] = bound
        if "exit_bound_rate_s" in precomputed_tapes:
            out["exit_bound_rate_s"] = ex_bound
        for opt_k in (
            "event_mode",
            "n_shafts",
            "issue_dt_s",
            "dt",
            "issue_hz",
            "clock_hz",
            "n_issues",
            "duration_s",
        ):
            if opt_k in precomputed_tapes:
                out[opt_k] = precomputed_tapes[opt_k]
        return out
    return h_sub, m_sub, k_sub, n_sub


def _unpack_direction_tape(
    direction_tape: Any,
    *,
    batch_size: int | None = None,
) -> tuple[list[np.ndarray], float | None, bool, float | None, int | None]:
    """Unpack and strictly validate a ``DirectionTapeBundle``, mapping, or raw sequence.

    Returns ``(tapes_list, bound_rate_s, has_exit_tag, exit_bound_rate_s, n_shafts)``.
    Every per-cell tape is validated as a 1D integer array (rejecting bool/float/NaN)
    with entries strictly in ``{-1, 0, +1}``.
    """
    if isinstance(direction_tape, DirectionTapeBundle):
        if not direction_tape.complete:
            raise ValueError(
                "Refusing incomplete direction_tape (complete=False): "
                "only complete direction tapes may be replayed"
            )
        tapes_raw: Sequence[Any] = direction_tape.tapes
        bound: float | None = _validate_optional_bound_value(
            direction_tape.bound_rate_s, "direction_tape.bound_rate_s"
        )
        has_exit = True
        ex: float | None = (
            None
            if direction_tape.exit_bound_rate_s is None
            else _validate_optional_bound_value(
                direction_tape.exit_bound_rate_s, "direction_tape.exit_bound_rate_s"
            )
        )
        n_shafts: int | None = int(direction_tape.n_shafts)
    elif isinstance(direction_tape, Mapping):
        if "tapes" not in direction_tape:
            raise ValueError("direction_tape mapping missing required key 'tapes'")
        if "complete" in direction_tape:
            comp_val = direction_tape["complete"]
            if not isinstance(comp_val, bool):
                raise ValueError(
                    f"direction_tape['complete'] must be a bool, got {comp_val!r}"
                )
            if not comp_val:
                raise ValueError(
                    "Refusing incomplete direction_tape (complete=False): "
                    "only complete direction tapes may be replayed"
                )
        tapes_raw = direction_tape["tapes"]
        if (
            "bound_rate_s" in direction_tape
            and direction_tape["bound_rate_s"] is not None
        ):
            bound = _validate_optional_bound_value(
                direction_tape["bound_rate_s"], "direction_tape['bound_rate_s']"
            )
        else:
            bound = None
        ev_mode_m = (
            _validate_event_mode_value(
                direction_tape["event_mode"], "direction_tape['event_mode']"
            )
            if "event_mode" in direction_tape and direction_tape["event_mode"] is not None
            else None
        )
        if "exit_bound_rate_s" in direction_tape:
            has_exit = True
            ex_raw = direction_tape["exit_bound_rate_s"]
            ex = (
                None
                if ex_raw is None
                else _validate_optional_bound_value(
                    ex_raw, "direction_tape['exit_bound_rate_s']"
                )
            )
            if ev_mode_m == "baseline" and ex is not None:
                raise ValueError(
                    f"direction_tape declares event_mode='baseline' with positive "
                    f"exit_bound_rate_s={ex!r}"
                )
            if ev_mode_m == "reversible" and ex is None:
                raise ValueError(
                    "direction_tape declares event_mode='reversible' with exit_bound_rate_s=None"
                )
        else:
            if ev_mode_m == "baseline":
                has_exit = True
                ex = None
            elif ev_mode_m == "reversible":
                raise ValueError(
                    "direction_tape declares event_mode='reversible' but omits 'exit_bound_rate_s'"
                )
            else:
                has_exit = False
                ex = None
        if "n_shafts" in direction_tape and direction_tape["n_shafts"] is not None:
            ns_val = direction_tape["n_shafts"]
            if isinstance(ns_val, (bool, np.bool_)) or not isinstance(ns_val, (int, np.integer)):
                raise ValueError(
                    f"direction_tape['n_shafts'] must be a positive integer, got {ns_val!r}"
                )
            n_shafts = int(ns_val)
            if n_shafts <= 0:
                raise ValueError(
                    f"direction_tape['n_shafts'] must be > 0, got {ns_val!r}"
                )
        else:
            n_shafts = None
    elif (
        isinstance(direction_tape, Sequence)
        and not isinstance(direction_tape, (str, bytes))
    ):
        tapes_raw = direction_tape
        bound = None
        has_exit = False
        ex = None
        n_shafts = None
    else:
        raise ValueError(
            "direction_tape must be a DirectionTapeBundle, a mapping with key 'tapes', "
            "or a sequence of per-cell 1D integer arrays"
        )

    if not isinstance(tapes_raw, Sequence) or isinstance(tapes_raw, (str, bytes)):
        raise ValueError("direction_tape tapes must be a sequence of per-cell 1D arrays")
    if len(tapes_raw) == 0:
        raise ValueError("direction_tape must be non-empty")
    if batch_size is not None and len(tapes_raw) != int(batch_size):
        raise ValueError(
            f"direction_tape length {len(tapes_raw)} != batch size {int(batch_size)}"
        )

    validated = [
        _validate_direction_tape_1d(arr, f"direction_tape[{idx}]")
        for idx, arr in enumerate(tapes_raw)
    ]
    return validated, bound, has_exit, ex, n_shafts


def _slice_direction_tapes(
    direction_tape: DirectionTapeInput | None,
    indices: np.ndarray,
) -> DirectionTapeBundle | dict[str, Any] | list[np.ndarray] | None:
    """Slice per-cell direction tapes cleanly along an arbitrary index array.

    Preserves exact tag-key presence on ``Mapping`` inputs (never dropping
    ``exit_bound_rate_s``, never fabricating ``exit_bound_rate_s=None``, and
    never hardcoding ``n_shafts``).
    """
    if direction_tape is None:
        return None
    if isinstance(direction_tape, DirectionTapeBundle):
        return direction_tape.select(indices)
    tapes_list, bound, has_exit, ex, n_shafts = _unpack_direction_tape(direction_tape)
    sub = [tapes_list[int(i)] for i in indices]
    if isinstance(direction_tape, Mapping):
        out: dict[str, Any] = {"tapes": sub}
        if "bound_rate_s" in direction_tape:
            out["bound_rate_s"] = bound
        if "exit_bound_rate_s" in direction_tape:
            out["exit_bound_rate_s"] = ex
        if "n_shafts" in direction_tape:
            out["n_shafts"] = n_shafts
        for opt_k in (
            "event_mode",
            "issue_dt_s",
            "dt",
            "issue_hz",
            "clock_hz",
            "n_issues",
            "duration_s",
            "complete",
        ):
            if opt_k in direction_tape:
                out[opt_k] = direction_tape[opt_k]
        if "event_schedules" in direction_tape:
            raw_sc = direction_tape["event_schedules"]
            out["event_schedules"] = (
                None if raw_sc is None else [raw_sc[int(i)] for i in indices]
            )
        if "initial_motor_states" in direction_tape:
            raw_ims = direction_tape["initial_motor_states"]
            if raw_ims is None:
                out["initial_motor_states"] = None
            else:
                ims_arr = _validate_direction_initial_motor_states(
                    raw_ims,
                    batch_size=len(tapes_list),
                    n_shafts=n_shafts,
                    label="direction_tape['initial_motor_states']",
                )
                out["initial_motor_states"] = np.array(
                    ims_arr[indices], dtype=np.int32, order="C", copy=True
                )
        return out
    return sub


def _slice_world_params_batch(
    world_params_batch: Sequence[WorldFieldParams] | None,
    indices: np.ndarray,
) -> list[WorldFieldParams] | None:
    """Slice per-cell ``WorldFieldParams`` cleanly along an arbitrary index array."""
    if world_params_batch is None:
        return None
    return [world_params_batch[int(i)] for i in indices]


def _pack_world_params_batch(
    world_params_batch: Sequence[WorldFieldParams] | None,
) -> np.ndarray | None:
    """Pack validated per-cell ``WorldFieldParams`` into contiguous ``[B, 10]`` float64."""
    if world_params_batch is None:
        return None
    return np.ascontiguousarray(
        np.stack([w.to_c_array() for w in world_params_batch], axis=0),
        dtype=np.float64,
    )


def _partition_indices(
    batch_size: int,
    n_shards: int,
    *,
    keys: np.ndarray | None = None,
    table_ids: np.ndarray | None = None,
    min_per_shard: int = 2,
) -> list[np.ndarray]:
    """Partition row indices across shards, keeping complete keys/tables together when possible."""
    if n_shards <= 1 or batch_size < max(1, min_per_shard) * n_shards:
        return [np.arange(batch_size, dtype=np.int64)]

    group_arr = table_ids if table_ids is not None else keys
    if group_arr is not None:
        groups: dict[int, list[int]] = {}
        for row_idx, gval in enumerate(group_arr.tolist()):
            groups.setdefault(int(gval), []).append(row_idx)
        if len(groups) >= n_shards:
            # Greedy largest-group-first bin packing preserves key locality with balanced counts
            buckets: list[list[int]] = [[] for _ in range(n_shards)]
            counts = [0] * n_shards
            for grp_rows in sorted(groups.values(), key=len, reverse=True):
                tgt = min(range(n_shards), key=lambda s: counts[s])
                buckets[tgt].extend(grp_rows)
                counts[tgt] += len(grp_rows)
            return [np.asarray(sorted(b), dtype=np.int64) for b in buckets if b]

    shards = plan_device_shards(batch_size, tuple(range(n_shards)), min_per_shard=min_per_shard)
    return [np.arange(sh.start, sh.stop, dtype=np.int64) for sh in shards]


def _reassemble_results(
    parts: list[BatchResult],
    index_groups: list[np.ndarray],
    total_B: int,
    *,
    outer_wall_ms: float,
    parallel_wall: bool = False,
) -> BatchResult:
    """Reassemble chunked or sharded ``BatchResult`` objects in exact original row order."""
    if len(parts) == 1 and len(index_groups[0]) == total_B and np.array_equal(
        index_groups[0], np.arange(total_B)
    ):
        p0 = parts[0]
        p0.timings_ms = dict(p0.timings_ms)
        p0.timings_ms["wall_ms"] = float(outer_wall_ms)
        return p0

    def place_arr(getter):
        first = getter(parts[0])
        if first is None:
            return None
        out = np.empty((total_B, *first.shape[1:]), dtype=first.dtype)
        for p, idx in zip(parts, index_groups, strict=True):
            out[idx] = getter(p)
        return out

    def place_list(getter):
        first = getter(parts[0])
        if first is None:
            return None
        out: list[np.ndarray] = [np.empty(0)] * total_B
        for p, idx in zip(parts, index_groups, strict=True):
            vals = getter(p)
            assert vals is not None
            for local_i, global_i in enumerate(idx.tolist()):
                out[global_i] = vals[local_i]
        return out

    timings: dict[str, float] = {}
    for k in parts[0].timings_ms:
        if k == "wall_ms":
            timings[k] = float(outer_wall_ms)
        elif parallel_wall:
            timings[k] = float(max(p.timings_ms[k] for p in parts))
        else:
            timings[k] = float(sum(p.timings_ms[k] for p in parts))

    meta = dict(parts[0].metadata)
    if any(bool(p.metadata.get("switch_events_overflow", False)) for p in parts):
        meta["switch_events_overflow"] = True
    if any(bool(p.metadata.get("jump_log_overflow", False)) for p in parts):
        meta["jump_log_overflow"] = True
    if any(bool(p.metadata.get("thinned_log_overflow", False)) for p in parts):
        meta["thinned_log_overflow"] = True
    meta["n_parts"] = len(parts)

    def _reassemble_dir_bundle(getter) -> DirectionTapeBundle | None:
        dt0 = getter(parts[0])
        if dt0 is None:
            return None
        out_tapes: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * total_B
        has_sched = dt0.event_schedules is not None
        out_scheds: list[np.ndarray] | None = (
            [np.zeros((0, 3), dtype=np.float64)] * total_B if has_sched else None
        )
        has_init_ms = dt0.initial_motor_states is not None
        out_init_ms: np.ndarray | None = (
            np.empty((total_B, int(dt0.n_shafts)), dtype=np.int32) if has_init_ms else None
        )
        for p, idx in zip(parts, index_groups, strict=True):
            dt_p = getter(p)
            assert dt_p is not None
            if (dt_p.initial_motor_states is not None) != has_init_ms:
                raise ValueError(
                    "Contradictory presence of initial_motor_states across reassembled "
                    "direction tapes"
                )
            if out_init_ms is not None and dt_p.initial_motor_states is not None:
                out_init_ms[idx] = dt_p.initial_motor_states
            for local_i, global_i in enumerate(idx.tolist()):
                out_tapes[global_i] = dt_p.tapes[local_i]
                if out_scheds is not None and dt_p.event_schedules is not None:
                    out_scheds[global_i] = dt_p.event_schedules[local_i]
        return DirectionTapeBundle(
            tapes=tuple(out_tapes),
            bound_rate_s=dt0.bound_rate_s,
            exit_bound_rate_s=dt0.exit_bound_rate_s,
            n_shafts=dt0.n_shafts,
            event_mode=dt0.event_mode,
            issue_dt_s=dt0.issue_dt_s,
            n_issues=dt0.n_issues,
            duration_s=dt0.duration_s,
            event_schedules=None if out_scheds is None else tuple(out_scheds),
            complete=dt0.complete,
            initial_motor_states=out_init_ms,
        )

    reassembled_dir_tape = _reassemble_dir_bundle(lambda p: p.direction_tape)
    reassembled_nat_dir_tape = _reassemble_dir_bundle(lambda p: p.native_direction_tape)

    return BatchResult(
        final_view=place_arr(lambda p: p.final_view),
        final_delta=place_arr(lambda p: p.final_delta),
        final_x=place_arr(lambda p: p.final_x),
        final_cycles=place_arr(lambda p: p.final_cycles),
        final_extents=place_arr(lambda p: p.final_extents),
        final_heat=place_arr(lambda p: p.final_heat),
        final_low=place_arr(lambda p: p.final_low),
        events=place_list(lambda p: p.events),
        proposed=place_arr(lambda p: p.proposed),
        applied=place_arr(lambda p: p.applied),
        frames_low=place_arr(lambda p: p.frames_low),
        frames_view=place_arr(lambda p: p.frames_view),
        frames_delta=place_arr(lambda p: p.frames_delta),
        frames_x=place_arr(lambda p: p.frames_x),
        frames_cycles=place_arr(lambda p: p.frames_cycles),
        frames_extents=place_arr(lambda p: p.frames_extents),
        err_codes=place_arr(lambda p: p.err_codes),
        timings_ms=timings,
        viz_frames=place_arr(lambda p: p.viz_frames),
        viz_times_s=parts[0].viz_times_s,
        viz_channel_names=parts[0].viz_channel_names,
        viz_switches=place_list(lambda p: p.viz_switches),
        final_rotor_phases=place_arr(lambda p: p.final_rotor_phases),
        final_pivot_aux=place_arr(lambda p: p.final_pivot_aux),
        final_jump_stats=place_arr(lambda p: p.final_jump_stats),
        final_jump_copies=place_arr(lambda p: p.final_jump_copies),
        jump_logs=place_list(lambda p: p.jump_logs),
        direction_tape=reassembled_dir_tape,
        final_switch_stats=place_arr(lambda p: p.final_switch_stats),
        final_ring_states=place_arr(lambda p: p.final_ring_states),
        thinned_logs=place_list(lambda p: p.thinned_logs),
        recording_tier=parts[0].recording_tier,
        metadata=meta,
        native_direction_tape=reassembled_nat_dir_tape,
        final_native_ring_states=place_arr(lambda p: p.final_native_ring_states),
        exch_bath_uM=place_arr(lambda p: p.exch_bath_uM),
        sample_frames=(
            None if parts[0].sample_frames is None else parts[0].sample_frames.copy()
        ),
        sample_times_s=(
            None if parts[0].sample_times_s is None else parts[0].sample_times_s.copy()
        ),
        sample_view=place_arr(lambda p: p.sample_view),
        sample_delta=place_arr(lambda p: p.sample_delta),
        sample_x=place_arr(lambda p: p.sample_x),
        sample_rings=place_arr(lambda p: p.sample_rings),
        sample_copies=place_arr(lambda p: p.sample_copies),
        sample_cycles=place_arr(lambda p: p.sample_cycles),
        sample_extents=place_arr(lambda p: p.sample_extents),
        sample_tangent=place_arr(lambda p: p.sample_tangent),
        sample_pivot_shape=place_arr(lambda p: p.sample_pivot_shape),
    )


def resolve_world_and_bath(
    *,
    batch_size: int,
    world: WorldFieldParams | None,
    default_world: WorldFieldParams,
    bath_uM: np.ndarray | float | None,
    signs: np.ndarray,
    levels: np.ndarray | None = None,
    has_explicit_default_world: bool = False,
    allow_per_cell_bath_override: bool = False,
    world_params_batch: Sequence[WorldFieldParams] | None = None,
) -> tuple[WorldFieldParams, np.ndarray]:
    """Resolve effective ``WorldFieldParams`` and launch ``bath_uM`` once on host.

    Fails closed (``ValueError``) on contradictory ``world`` / ``world_params_batch``
    vs ``bath_uM`` / ``levels`` declarations rather than silently substituting a
    default bath concentration.
    """
    B = int(batch_size)
    if signs.shape != (B,):
        raise ValueError(f"signs shape {signs.shape} != ({B},)")
    if not np.all((signs == -1) | (signs == 0) | (signs == 1)):
        raise ValueError(f"signs entries must be in {{-1, 0, 1}}, got {np.unique(signs).tolist()}")

    if levels is not None and np.any(signs != 0):
        raise ValueError("Forced levels array is only valid when all signs == 0")

    explicit_bath_arr: np.ndarray | None = None
    if bath_uM is not None:
        if np.ndim(bath_uM) == 0:
            if isinstance(bath_uM, (bool, np.bool_)):
                raise ValueError(f"bath_uM must be finite and positive, got {bath_uM!r}")
            bv = float(bath_uM)
            if not (math.isfinite(bv) and bv > 0.0):
                raise ValueError(f"bath_uM must be finite and positive, got {bath_uM!r}")
            explicit_bath_arr = np.full(B, bv, dtype=np.float64)
        else:
            explicit_bath_arr = np.ascontiguousarray(bath_uM, dtype=np.float64)
            if explicit_bath_arr.shape != (B,):
                raise ValueError(f"bath_uM shape {explicit_bath_arr.shape} != ({B},)")
            if not (np.all(np.isfinite(explicit_bath_arr)) and np.all(explicit_bath_arr > 0.0)):
                raise ValueError("bath_uM must be finite and strictly positive")

    if world_params_batch is not None:
        if world is not None:
            raise ValueError(
                "Cannot supply both world and world_params_batch; pass one or the other"
            )
        if not isinstance(world_params_batch, Sequence) or isinstance(
            world_params_batch, (str, bytes)
        ):
            raise ValueError("world_params_batch must be a sequence of WorldFieldParams")
        if len(world_params_batch) != B:
            raise ValueError(
                f"world_params_batch length {len(world_params_batch)} != batch size {B}"
            )
        valid_modes = (
            WorldFieldMode.GAUSSIAN_PLUME,
            WorldFieldMode.LOGISTIC_SLOPE,
            WorldFieldMode.CONSTANT,
        )
        world_init = np.empty(B, dtype=np.float64)
        for idx_b, wb in enumerate(world_params_batch):
            if not isinstance(wb, WorldFieldParams):
                raise ValueError(
                    f"world_params_batch[{idx_b}] must be a WorldFieldParams, "
                    f"got {type(wb).__name__}"
                )
            if wb.field_mode not in valid_modes or not (
                math.isfinite(float(wb.base)) and float(wb.base) > 0.0
            ):
                raise ValueError(
                    f"world_params_batch[{idx_b}] has invalid field_mode={wb.field_mode!r} "
                    f"or non-positive base={wb.base!r}"
                )
            init_b = float(wb.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, int(signs[idx_b])))
            if not (math.isfinite(init_b) and init_b > 0.0):
                raise ValueError(
                    f"world_params_batch[{idx_b}] evaluated invalid initial field {init_b!r} uM"
                )
            world_init[idx_b] = init_b
        if levels is not None:
            for idx_b, wb in enumerate(world_params_batch):
                if (
                    wb.field_mode == WorldFieldMode.CONSTANT
                    and not np.allclose(levels[idx_b], wb.base, rtol=0.0, atol=1.0e-12)
                ):
                    raise ValueError(
                        f"world_params_batch[{idx_b}]: contradictory constant world "
                        f"base={wb.base!r} uM and forced levels[{idx_b}]"
                    )
            lvl0 = np.ascontiguousarray(levels[:, 0], dtype=np.float64)
            if explicit_bath_arr is not None and not np.allclose(
                explicit_bath_arr, lvl0, rtol=0.0, atol=1.0e-12
            ):
                raise ValueError(
                    "Contradictory bath_uM and levels[:, 0] initial concentrations"
                )
            return world_params_batch[0], lvl0
        if explicit_bath_arr is not None:
            mismatch = np.flatnonzero(np.abs(explicit_bath_arr - world_init) > 1.0e-12)
            if mismatch.size > 0:
                idx0 = int(mismatch[0])
                wb0 = world_params_batch[idx0]
                assert wb0.field_mode is not None
                raise ValueError(
                    f"Contradictory bath_uM[{idx0}]={float(explicit_bath_arr[idx0])!r} uM and "
                    f"world_params_batch[{idx0}] initial value {float(world_init[idx0])!r} uM "
                    f"(world={wb0.name!r}, mode={wb0.field_mode.name}, sign={int(signs[idx0])})"
                )
            return world_params_batch[0], explicit_bath_arr
        return world_params_batch[0], world_init

    enforce_world = (world is not None) or (
        has_explicit_default_world and not allow_per_cell_bath_override
    )
    if enforce_world:
        wspec = default_world if world is None else world
        world_init = np.array(
            [wspec.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, int(s)) for s in signs],
            dtype=np.float64,
        )
        if levels is not None:
            if (
                world is not None
                and wspec.field_mode == WorldFieldMode.CONSTANT
                and not np.allclose(levels, wspec.base, rtol=0.0, atol=1.0e-12)
            ):
                raise ValueError(
                    f"Contradictory constant world base={wspec.base!r} uM and forced levels array"
                )
            lvl0 = np.ascontiguousarray(levels[:, 0], dtype=np.float64)
            if explicit_bath_arr is not None and not np.allclose(
                explicit_bath_arr, lvl0, rtol=0.0, atol=1.0e-12
            ):
                raise ValueError(
                    "Contradictory bath_uM and levels[:, 0] initial concentrations"
                )
            return wspec, lvl0
        if explicit_bath_arr is not None:
            mismatch = np.flatnonzero(np.abs(explicit_bath_arr - world_init) > 1.0e-12)
            if mismatch.size > 0:
                idx0 = int(mismatch[0])
                assert wspec.field_mode is not None
                raise ValueError(
                    f"Contradictory bath_uM={float(explicit_bath_arr[idx0])!r} uM and "
                    f"world field initial value {float(world_init[idx0])!r} uM for "
                    f"world={wspec.name!r} (mode={wspec.field_mode.name}, sign={int(signs[idx0])})"
                )
            return wspec, explicit_bath_arr
        return wspec, world_init

    # Caller did not pass an explicit world (and engine has no explicit default_world, or
    # calibration explicitly requested a per-cell constant-bath sweep).
    if explicit_bath_arr is None:
        wspec = default_world
        if levels is not None:
            return wspec, np.ascontiguousarray(levels[:, 0], dtype=np.float64)
        world_init = np.array(
            [wspec.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, int(s)) for s in signs],
            dtype=np.float64,
        )
        return wspec, world_init

    if levels is not None and not np.allclose(
        explicit_bath_arr, levels[:, 0], rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("Contradictory bath_uM and levels[:, 0] initial concentrations")

    if np.all(explicit_bath_arr == explicit_bath_arr[0]):
        wspec = WorldFieldParams.constant_bath(float(explicit_bath_arr[0]))
        return wspec, explicit_bath_arr

    if np.any(signs != 0):
        raise ValueError(
            "Per-cell varying bath_uM without an explicit spatial world requires all signs == 0"
        )
    wspec = WorldFieldParams.constant_bath(float(explicit_bath_arr[0]))
    return wspec, explicit_bath_arr


def resolve_proposal_bound_rate(
    ir: FusedGraphIR,
    pol_arr: np.ndarray,
    *,
    tape_spec: PhiloxTapeSpec | None = None,
    proposal_bound_rate_s: float | None = None,
    precomputed_tapes: Any | None = None,
    imposed_arr: np.ndarray | None = None,
    chebyshev_tables: Sequence[ChebyshevPolicyTable] | None = None,
) -> float:
    """Resolve and validate the single authoritative motor proposal-rate thinning bound (s^-1).

    Ensures proposal generation, precomputed tape replay, host dominance checks, and
    device switch acceptance (``command <= bound``) all share one exact positive bound
    with zero host/device boundary discrepancy and no silent fallback on untagged tapes.
    """
    model_ceiling = float(ir.motor.base_entry / ir.motor.bias)
    default_bound = default_motor_bound_rate(ir.motor.base_entry, ir.motor.bias)

    sources: list[tuple[str, float]] = []
    if precomputed_tapes is not None:
        tape_bound = _extract_tape_bound_rate(precomputed_tapes)
        if tape_bound is not None:
            sources.append(("precomputed_tapes['bound_rate_s']", tape_bound))
    if tape_spec is not None:
        spec_bound = _validate_optional_bound_value(
            tape_spec.bound_rate_s, "tape_spec.bound_rate_s"
        )
        sources.append(("tape_spec.bound_rate_s", spec_bound))
    if proposal_bound_rate_s is not None:
        pbr = _validate_optional_bound_value(proposal_bound_rate_s, "proposal_bound_rate_s")
        sources.append(("proposal_bound_rate_s", pbr))

    if not sources:
        if precomputed_tapes is not None:
            raise ValueError(
                "Refusing untagged precomputed motor-event tapes without 'bound_rate_s': "
                "pass tagged tapes carrying 'bound_rate_s' or provide an explicit "
                "proposal_bound_rate_s / tape_spec"
            )
        eff_bound = default_bound
    else:
        first_name, eff_bound = sources[0]
        for other_name, other_val in sources[1:]:
            if other_val != eff_bound:
                raise ValueError(
                    f"Contradictory {first_name}={eff_bound!r} and {other_name}={other_val!r}"
                )

    if not (math.isfinite(eff_bound) and eff_bound > 0.0):
        raise ValueError(
            f"Motor proposal_bound_rate_s must be finite and strictly positive, got {eff_bound!r}"
        )

    uses_model_cmd = bool(
        np.any(
            (pol_arr == int(PolicyMode.CLOSED_LOOP))
            | (pol_arr == int(PolicyMode.FIXED_BASELINE))
        )
    )
    if uses_model_cmd and eff_bound < model_ceiling:
        raise ValueError(
            f"Motor proposal_bound_rate_s={eff_bound!r} s^-1 is below the graph motor "
            f"command ceiling base_entry/bias={model_ceiling!r} s^-1"
        )
    if imposed_arr is not None and np.any(pol_arr == int(PolicyMode.IMPOSED_SCHEDULE)):
        imp_rows = imposed_arr[pol_arr == int(PolicyMode.IMPOSED_SCHEDULE)]
        max_imp = float(np.max(imp_rows)) if imp_rows.size > 0 else 0.0
        if max_imp > eff_bound:
            raise ValueError(
                f"Imposed motor command rate {max_imp!r} s^-1 exceeds "
                f"proposal_bound_rate_s={eff_bound!r} s^-1"
            )
    if chebyshev_tables and np.any(pol_arr == int(PolicyMode.CHEBYSHEV_LOOKUP)):
        for idx, tbl in enumerate(chebyshev_tables):
            if float(tbl.upper) > eff_bound:
                raise ValueError(
                    f"chebyshev_tables[{idx}].upper={float(tbl.upper)!r} s^-1 exceeds "
                    f"proposal_bound_rate_s={eff_bound!r} s^-1"
                )
            if tbl.data.size > 0 and float(np.max(tbl.data)) > eff_bound:
                raise ValueError(
                    f"chebyshev_tables[{idx}].data max={float(np.max(tbl.data))!r} s^-1 exceeds "
                    f"proposal_bound_rate_s={eff_bound!r} s^-1"
                )
    return eff_bound


def resolve_proposal_bounds(
    ir: FusedGraphIR,
    pol_arr: np.ndarray,
    *,
    tape_spec: PhiloxTapeSpec | None = None,
    proposal_bound_rate_s: float | None = None,
    exit_bound_rate_s: float | None = None,
    precomputed_tapes: Any | None = None,
    direction_tape: DirectionTapeInput | None = None,
    imposed_arr: np.ndarray | None = None,
    chebyshev_tables: Sequence[ChebyshevPolicyTable] | None = None,
    decoupled_native_ring: bool = False,
) -> tuple[float, float | None]:
    """Resolve authoritative ``(entry_bound_rate_s, exit_bound_rate_s)`` across all sources.

    Fails closed (``ValueError``) on:
    - ``PolicyMode.REVERSIBLE_MARK_SWITCH`` or ``IMPOSED_DIRECTION_TAPE`` without
      ``ir.switch_rings``,
    - missing ``direction_tape`` when any cell uses ``IMPOSED_DIRECTION_TAPE``,
    - untagged ``precomputed_tapes`` or untagged raw ``direction_tape`` without
      explicit ``proposal_bound_rate_s`` / ``tape_spec``,
    - contradictory ``bound_rate_s`` or ``exit_bound_rate_s`` (including
      unidirectional ``None`` vs reversible ``float``) across ``precomputed_tapes``,
      ``direction_tape``, ``tape_spec``, and explicit kwargs,
    - reversible entry/exit ceilings below ``max(switch_rate_table[..., 0/1])``,
    - reversible ``exit_bound_rate_s`` paired with baseline unidirectional policies.
    """
    uses_rev_switch = bool(np.any(pol_arr == int(PolicyMode.REVERSIBLE_MARK_SWITCH)))
    uses_dir_tape = bool(np.any(pol_arr == int(PolicyMode.IMPOSED_DIRECTION_TAPE)))
    uses_baseline_pol = bool(
        np.any(
            (pol_arr == int(PolicyMode.CLOSED_LOOP))
            | (pol_arr == int(PolicyMode.FIXED_BASELINE))
            | (pol_arr == int(PolicyMode.IMPOSED_SCHEDULE))
            | (pol_arr == int(PolicyMode.CHEBYSHEV_LOOKUP))
        )
    )
    if (uses_rev_switch or uses_dir_tape) and ir.switch_rings is None:
        raise ValueError(
            "PolicyMode.REVERSIBLE_MARK_SWITCH / IMPOSED_DIRECTION_TAPE requires "
            "FusedGraphIR.switch_rings to be enabled"
        )
    if uses_dir_tape and direction_tape is None:
        raise ValueError("PolicyMode.IMPOSED_DIRECTION_TAPE requires a direction_tape bundle")
    if direction_tape is not None and ir.switch_rings is None:
        raise ValueError("direction_tape requires FusedGraphIR.switch_rings to be enabled")

    dt_entry: float | None = None
    dt_has_exit = False
    dt_exit: float | None = None
    if direction_tape is not None:
        _, dt_entry, dt_has_exit, dt_exit, dt_n_shafts = _unpack_direction_tape(direction_tape)
        if dt_n_shafts is not None and dt_n_shafts != ir.n_shafts:
            raise ValueError(
                f"direction_tape.n_shafts={dt_n_shafts} != ir.n_shafts={ir.n_shafts}"
            )
        if dt_entry is None and proposal_bound_rate_s is None and tape_spec is None:
            raise ValueError(
                "Refusing untagged direction_tape without 'bound_rate_s': pass a tagged "
                "DirectionTapeBundle or provide explicit proposal_bound_rate_s / tape_spec"
            )

    # Delegate entry bound resolution to resolve_proposal_bound_rate (preserving
    # backward-compatibility for callers & tests).
    entry_arg_for_base = proposal_bound_rate_s
    if (
        entry_arg_for_base is None
        and precomputed_tapes is None
        and tape_spec is None
    ):
        if dt_entry is not None:
            entry_arg_for_base = dt_entry
        elif uses_rev_switch and ir.switch_rings is not None:
            default_entry = float(ir.switch_rings.entry_bound_rate_s)
            if bool(
                np.any(
                    (pol_arr == int(PolicyMode.CLOSED_LOOP))
                    | (pol_arr == int(PolicyMode.FIXED_BASELINE))
                )
            ):
                default_entry = max(
                    default_entry,
                    default_motor_bound_rate(ir.motor.base_entry, ir.motor.bias),
                )
            entry_arg_for_base = default_entry

    eff_entry = resolve_proposal_bound_rate(
        ir,
        pol_arr,
        tape_spec=tape_spec,
        proposal_bound_rate_s=entry_arg_for_base,
        precomputed_tapes=precomputed_tapes,
        imposed_arr=imposed_arr,
        chebyshev_tables=chebyshev_tables,
    )
    if dt_entry is not None and dt_entry != eff_entry:
        raise ValueError(
            f"Contradictory direction_tape['bound_rate_s']={dt_entry!r} and "
            f"resolved proposal_bound_rate_s={eff_entry!r}"
        )

    # Resolve exit_bound_rate_s across all authoritative sources
    exit_sources: list[tuple[str, float | None]] = []
    if precomputed_tapes is not None:
        pt_has_ex, pt_ex = _extract_tape_exit_bound_rate(precomputed_tapes)
        if pt_has_ex:
            exit_sources.append(("precomputed_tapes['exit_bound_rate_s']", pt_ex))
    if direction_tape is not None and dt_has_exit:
        exit_sources.append(("direction_tape['exit_bound_rate_s']", dt_exit))
    if tape_spec is not None:
        ts_ex = (
            None
            if tape_spec.exit_bound_rate_s is None
            else _validate_optional_bound_value(
                tape_spec.exit_bound_rate_s, "tape_spec.exit_bound_rate_s"
            )
        )
        exit_sources.append(("tape_spec.exit_bound_rate_s", ts_ex))
    if exit_bound_rate_s is not None:
        ex_val = _validate_optional_bound_value(exit_bound_rate_s, "exit_bound_rate_s")
        exit_sources.append(("exit_bound_rate_s", ex_val))

    if exit_sources:
        first_name, eff_exit = exit_sources[0]
        for other_name, other_val in exit_sources[1:]:
            if other_val != eff_exit:
                raise ValueError(
                    f"Contradictory {first_name}={eff_exit!r} and {other_name}={other_val!r}"
                )
    elif uses_rev_switch:
        assert ir.switch_rings is not None
        eff_exit = float(ir.switch_rings.exit_bound_rate_s)
    else:
        eff_exit = None

    if (
        direction_tape is not None
        and not dt_has_exit
        and eff_exit is not None
        and exit_bound_rate_s is None
        and (tape_spec is None or tape_spec.exit_bound_rate_s is None)
    ):
        raise ValueError(
            "Refusing untagged direction_tape without explicit exit_bound_rate_s for "
            "reversible mark stream"
        )

    if eff_exit is not None and uses_baseline_pol:
        raise ValueError(
            "Reversible exit_bound_rate_s cannot be combined with unidirectional baseline "
            "policies (CLOSED_LOOP / FIXED_BASELINE / IMPOSED_SCHEDULE / CHEBYSHEV_LOOKUP)"
        )

    if ir.switch_rings is not None:
        sr = ir.switch_rings
        has_coop_rj = (
            ir.discrete_jumps is not None
            and ir.discrete_jumps.ring_binding_jumps is not None
        )
        if (
            bool(sr.refresh_couple_direction_log)
            and (sr.refresh_transition_mode == "boltzmann_ring_flip" or has_coop_rj)
            and uses_baseline_pol
        ):
            raise ValueError(
                "SwitchRingSpec with refresh_couple_direction_log=True under "
                "boltzmann_ring_flip or CooperativeRingJumpSpec requires reversible "
                "ring policies (PolicyMode.REVERSIBLE_MARK_SWITCH or "
                "PolicyMode.IMPOSED_DIRECTION_TAPE); non-ring baseline policies do not "
                "book direction-switch heat"
            )
        max_entry_rate = float(np.max(sr.switch_rate_table[:, :, :, 0]))
        max_exit_rate = float(np.max(sr.switch_rate_table[:, :, :, 1]))
        needs_native_reversible = uses_rev_switch or (uses_dir_tape and bool(decoupled_native_ring))
        if needs_native_reversible:
            if eff_entry < max_entry_rate:
                raise ValueError(
                    f"Motor proposal_bound_rate_s={eff_entry!r} s^-1 is below "
                    f"switch_rate_table entry max={max_entry_rate!r} s^-1"
                )
            if eff_exit is None:
                raise ValueError(
                    "PolicyMode.REVERSIBLE_MARK_SWITCH (and decoupled_native_ring=True with "
                    "IMPOSED_DIRECTION_TAPE) requires a positive exit_bound_rate_s"
                )
            if eff_exit < max_exit_rate:
                raise ValueError(
                    f"Motor exit_bound_rate_s={eff_exit!r} s^-1 is below "
                    f"switch_rate_table exit max={max_exit_rate!r} s^-1"
                )
        elif uses_dir_tape and eff_exit is not None:
            if eff_entry < max_entry_rate:
                raise ValueError(
                    f"Motor proposal_bound_rate_s={eff_entry!r} s^-1 is below "
                    f"switch_rate_table entry max={max_entry_rate!r} s^-1"
                )
            if eff_exit < max_exit_rate:
                raise ValueError(
                    f"Motor exit_bound_rate_s={eff_exit!r} s^-1 is below "
                    f"switch_rate_table exit max={max_exit_rate!r} s^-1"
                )

    return eff_entry, eff_exit


def _resolve_run_recording(
    *,
    recording_policy: RecordingPolicy | None,
    tier: str | None,
    recording: str | None,
    base_tier: str | None,
    viz_stride: int | None,
    viz_hz: float | None,
    viz_channels: Sequence[str] | None,
    channel_mask: Mapping[str, bool] | int | None,
    accumulate_rotor_phases: bool | None,
    capture_discrete_events: bool | None,
    track_extents: bool | None,
    record_frames: bool | None,
    record_events: bool | None,
    record_exposure_frames: bool | None,
    record_command_schedules: bool | None = None,
) -> tuple[RecordingPolicy | None, str, bool, bool, bool, bool, bool, bool, bool]:
    """Resolve 4-tier RecordingPolicy alongside legacy boolean flags, failing closed on conflict.

    Returns ``(policy, resolved_tier, track_extents, record_frames, record_events,
    record_exposure_frames, accum_phases, capture_switches, record_command_schedules)``.
    """
    explicit_policy = any(
        v is not None
        for v in (
            recording_policy,
            tier,
            recording,
            base_tier,
            viz_stride,
            viz_hz,
            viz_channels,
            channel_mask,
            accumulate_rotor_phases,
            capture_discrete_events,
        )
    )
    if not explicit_policy:
        eff_track = False if track_extents is None else bool(track_extents)
        eff_frames = False if record_frames is None else bool(record_frames)
        eff_events = True if record_events is None else bool(record_events)
        eff_exp_frames = True if record_exposure_frames is None else bool(record_exposure_frames)
        eff_cmd_sched = (
            eff_frames if record_command_schedules is None else bool(record_command_schedules)
        )
        inferred_tier = "forensic" if eff_frames else ("study" if eff_track else "endpoint")
        return (
            None,
            inferred_tier,
            eff_track,
            eff_frames,
            eff_events,
            eff_exp_frames,
            False,
            False,
            eff_cmd_sched,
        )

    pol = resolve_recording_policy(
        recording_policy,
        tier=tier,
        recording=recording,
        base_tier=base_tier,
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=viz_channels,
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
        capture_discrete_events=capture_discrete_events,
    )
    assert pol.tier is not None

    if track_extents is not None:
        if pol.tier == "endpoint" and bool(track_extents):
            raise ValueError("Conflicting tier='endpoint' and track_extents=True")
        if pol.tier in ("study", "forensic") and not bool(track_extents):
            raise ValueError(f"Conflicting tier={pol.tier!r} and track_extents=False")
        if pol.tier == "viz" and bool(track_extents) != (pol.base_tier == "study"):
            raise ValueError(
                f"Conflicting tier='viz' base_tier={pol.base_tier!r} and "
                f"track_extents={track_extents!r}"
            )
        eff_track = bool(track_extents)
    else:
        eff_track = pol.checks_enabled

    if record_frames is not None:
        if bool(record_frames) != (pol.tier == "forensic"):
            raise ValueError(
                f"Conflicting tier={pol.tier!r} and record_frames={record_frames!r}"
            )
    eff_frames = pol.tier == "forensic"
    eff_events = (pol.tier == "forensic") if record_events is None else bool(record_events)
    eff_exp_frames = (
        (pol.tier == "forensic")
        if record_exposure_frames is None
        else bool(record_exposure_frames)
    )
    eff_cmd_sched = (
        (pol.tier == "forensic")
        if record_command_schedules is None
        else bool(record_command_schedules)
    )
    eff_accum = bool(pol.accumulate_rotor_phases)
    eff_switches = bool(pol.tier == "viz" and pol.capture_discrete_events)
    return (
        pol,
        pol.tier,
        eff_track,
        eff_frames,
        eff_events,
        eff_exp_frames,
        eff_accum,
        eff_switches,
        eff_cmd_sched,
    )


class FusedCudaEngine:
    """Compiled fused CUDA backend for a declarative ``FusedGraphIR``."""

    def __init__(
        self,
        ir: FusedGraphIR,
        *,
        default_world: WorldFieldParams | None = None,
        fmad: bool = True,
        maxrregcount: int | None = None,
        device_id: int = 0,
        toolchain: CudaToolchain | None = None,
        cache_dir: Path | None = None,
        auto_warp_max_batch: int | None = None,
    ) -> None:
        report = ir.verify()
        if not report.ok:
            raise ValueError(f"Refusing to build CUDA engine for invalid IR: {report.errors}")
        self._auto_warp_max_batch_override: int | None = (
            None
            if auto_warp_max_batch is None
            else _validate_auto_warp_max_batch(auto_warp_max_batch)
        )
        self.ir = ir
        self._has_explicit_default_world = default_world is not None
        self.default_world = default_world or WorldFieldParams.constant_bath(18.5)
        self.fmad = bool(fmad)
        self.maxrregcount = maxrregcount
        self.device_id = int(device_id)
        self._dev_lock = threading.Lock()
        self._device_info_cache: dict[int, CudaDeviceInfo] = {}
        self._device_tables: dict[int, _DeviceReadOnlyTables] = {}
        self._closed = False
        self.dll: Any = None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.tc = toolchain or find_toolchain()

        self.so_path, self.compile_s, self.build_id, self.ptxas_diagnostics = self._build()
        self.dll = ct.CDLL(str(self.so_path))
        self._bind_abi()

        n_dev = self.device_count
        if n_dev <= 0:
            raise CudaToolchainError(
                "No CUDA runtime devices visible; refusing silent CPU fallback"
            )
        if not (0 <= self.device_id < n_dev):
            raise CudaExecutionError(
                f"Requested CUDA device {self.device_id} out of range [0, {n_dev})"
            )
        self.device_info = self._get_cached_device_info(self.device_id)
        self.auto_warp_max_batch = self.effective_auto_warp_max_batch(self.device_id)
        if self._has_device_tables():
            self._ensure_device_tables(self.device_id)

    def _has_device_tables(self) -> bool:
        has_lut = (
            self.ir.coupled_activity_lut is not None
            and self.ir.coupled_activity_lut.coeffs is not None
        )
        has_rings = self.ir.switch_rings is not None
        return has_lut or has_rings

    def _build(self) -> tuple[Path, float, str, PtxasDiagnostics]:
        header_src = render_graph_header(self.ir)
        header_body_bytes = _build_cache_header_bytes(header_src)
        h = hashlib.sha256()
        h.update(b"hdr_body=")
        h.update(hashlib.sha256(header_body_bytes).digest())
        h.update(
            f"|arch={self.tc.arch}|fmad={int(self.fmad)}|regs={self.maxrregcount}"
            f"|{self.tc.nvcc_version}".encode("utf-8")
        )
        h.update((Path(__file__).resolve().parent / "codegen.py").read_bytes())
        for fn in sorted(KERNELS_DIR.glob("*")):
            if fn.is_file():
                h.update(fn.name.encode("utf-8"))
                h.update(fn.read_bytes())
        build_id = h.hexdigest()[:20]
        safe_name = (
            "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in self.ir.name)
            .strip("_")
            or "graph"
        )
        bdir = self.cache_dir / f"fused_{safe_name}_{build_id}"
        so = bdir / "libcells_cuda_fused.so"
        ptxas_log = bdir / "ptxas.log"
        t0 = time.perf_counter()
        if not so.is_file():
            bdir.mkdir(parents=True, exist_ok=True)
            emit_graph_header(self.ir, bdir / "fused_graph.cuh")
            tmp_so = bdir / f".libcells_cuda_fused.{os.getpid()}.{threading.get_ident()}.so.tmp"
            try:
                _, diag = self.tc.compile_shared(
                    KERNELS_DIR / "swimmer_driver.cu",
                    tmp_so,
                    include_dirs=(bdir, KERNELS_DIR),
                    fmad=self.fmad,
                    maxrregcount=self.maxrregcount,
                )
                os.replace(tmp_so, so)
            except Exception:
                if tmp_so.exists():
                    tmp_so.unlink(missing_ok=True)
                raise
        else:
            raw = ptxas_log.read_text(encoding="utf-8") if ptxas_log.is_file() else ""
            diag = parse_ptxas_log(raw)
        return so, time.perf_counter() - t0, build_id, diag

    def _bind_abi(self) -> None:
        dp = ct.POINTER(ct.c_double)
        ip = ct.POINTER(ct.c_int)
        i32p = ct.POINTER(ct.c_int32)
        u32p = ct.POINTER(ct.c_uint32)
        u8p = ct.POINTER(ct.c_uint8)
        u64p = ct.POINTER(ct.c_uint64)
        llp = ct.POINTER(ct.c_longlong)

        self.dll.cells_cf_get_device_count.argtypes = []
        self.dll.cells_cf_get_device_count.restype = ct.c_int

        self.dll.cells_cf_get_warp_smem_bytes.argtypes = []
        self.dll.cells_cf_get_warp_smem_bytes.restype = ct.c_int

        self.dll.cells_cf_get_warp_occupancy.argtypes = [
            ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        ]
        self.dll.cells_cf_get_warp_occupancy.restype = ct.c_int

        self.dll.cells_cf_get_device_info.argtypes = [ct.c_int, ip, ip, ip, ip, llp, llp]
        self.dll.cells_cf_get_device_info.restype = ct.c_int

        self.dll.cells_cf_generate_tapes.argtypes = [
            ct.c_int, ct.c_int, ct.c_int, ct.c_double,
            ct.c_double, ct.c_double, ct.c_double, ct.c_double,
            ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_int,
            u64p, dp, dp, dp, ip, ct.c_int, dp, dp,
        ]
        self.dll.cells_cf_generate_tapes.restype = ct.c_int

        self.dll.cells_cf_upload_readonly_f64.argtypes = [
            ct.c_int, dp, ct.c_size_t, u64p,
        ]
        self.dll.cells_cf_upload_readonly_f64.restype = ct.c_int

        self.dll.cells_cf_free_readonly.argtypes = [ct.c_int, ct.c_uint64]
        self.dll.cells_cf_free_readonly.restype = ct.c_int

        self.dll.cells_cf_probe_coupled_lut.argtypes = [
            ct.c_int, ct.c_int, ct.c_uint64, dp, dp, ip,
        ]
        self.dll.cells_cf_probe_coupled_lut.restype = ct.c_int

        self.dll.cells_cf_probe_stokes_pivot.argtypes = [
            ct.c_int, ct.c_int, ip, dp, dp, dp, dp, ip,
        ]
        self.dll.cells_cf_probe_stokes_pivot.restype = ct.c_int

        self.dll.cells_cf_probe_refresh_queue.argtypes = [
            ct.c_int, ct.c_int, ct.c_uint64, ct.c_uint64,
            dp, ip, dp, u32p, ip,
        ]
        self.dll.cells_cf_probe_refresh_queue.restype = ct.c_int

        self.dll.cells_cf_probe_switch_rings.argtypes = [
            ct.c_int, ct.c_int, ct.c_uint64, ct.c_uint64,
            ip, ip, ip, ip, dp,
            ct.c_double, ct.c_double,
            ip, ip, i32p, dp, ip,
        ]
        self.dll.cells_cf_probe_switch_rings.restype = ct.c_int

        self.dll.cells_cf_eval_rhs_batch.argtypes = [
            ct.c_int, ct.c_int, ct.c_int,
            dp, dp, dp, dp, dp,
            dp, dp, dp, ip, dp,
            ct.c_uint64,
        ]
        self.dll.cells_cf_eval_rhs_batch.restype = ct.c_int

        self.dll.cells_cf_run_trajectories_batch.argtypes = [
            ct.c_int, ct.c_int, dp, ct.c_int, ct.c_double, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            # viz, discrete switch, rotor-phase controls
            ct.c_int, ct.c_int, ip, ct.c_int, ct.c_int,
            # initial conditions & per-trajectory inputs
            dp, dp, dp, dp, ip, ip, ip, ip,
            ct.c_int, dp, ip, dp, dp, dp, dp,
            # Philox & authoritative motor proposal-rate bound
            ct.c_int, u64p, dp, ct.c_int, ct.c_double,
            # Chebyshev tables
            ct.c_int, dp, dp, dp, dp, dp, u8p, ct.c_double,
            # outputs (events, proposed, applied, frames, viz, switches, rotor phases, finals)
            dp, dp, dp, dp, dp, dp, dp, dp, dp,
            dp, dp, ip, dp,
            dp, dp, dp, dp, dp, dp, dp, ip, dp,
            # Hooks A, B, C optional arguments
            ct.c_uint64, dp, dp, ct.c_int, dp, ip, ip, dp,
            # Hook D optional arguments
            ct.c_double, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            i32p, ip, i32p, ct.c_int,
            ct.c_int, dp, u32p, ip, dp, ip,
            # Stage 3 optional arguments
            ct.c_int, ct.c_int, ct.c_double, ct.c_int, dp, i32p,
        ]
        self.dll.cells_cf_run_trajectories_batch.restype = ct.c_int

        # Track B: Persistent GPU-resident stateful step session ABI
        vp = ct.c_void_p
        vpp = ct.POINTER(ct.c_void_p)
        self.dll.cells_cf_session_open.argtypes = [
            ct.c_int, ct.c_int, dp, ct.c_int, ct.c_double, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ip, ct.c_int, ct.c_int,
            # initial conditions & per-trajectory inputs
            dp, dp, dp, dp, ip, ip, ip, ip,
            ct.c_int, dp, ip, dp, dp, dp, dp,
            # Philox & motor proposal bound
            ct.c_int, u64p, dp, ct.c_int, ct.c_double,
            # Chebyshev tables
            ct.c_int, dp, dp, dp, dp, dp, u8p, ct.c_double,
            # Hooks A, B, C
            ct.c_uint64, dp, ct.c_int,
            # Hook D
            ct.c_double, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            i32p, ip, ct.c_int, ct.c_int,
            # Stage 3
            ct.c_int, ct.c_int, ct.c_double, ct.c_int, dp,
            # Init frame-0 readouts & opaque handle output
            dp, dp, dp, ip, vpp,
        ]
        self.dll.cells_cf_session_open.restype = ct.c_int

        self.dll.cells_cf_session_step.argtypes = [
            vp, dp, ct.c_int, dp, dp, dp, ip, dp,
        ]
        self.dll.cells_cf_session_step.restype = ct.c_int

        self.dll.cells_cf_session_step_prescribed.argtypes = [
            vp, dp, ct.c_int, ip, dp,
        ]
        self.dll.cells_cf_session_step_prescribed.restype = ct.c_int

        self.dll.cells_cf_session_step_device_ptrs.argtypes = [
            vp, ct.c_uint64, ct.c_int, ct.c_uint64, ct.c_uint64, dp,
        ]
        self.dll.cells_cf_session_step_device_ptrs.restype = ct.c_int

        self.dll.cells_cf_session_finish.argtypes = [
            vp,
            dp, dp, dp, dp, dp, dp, dp, dp, dp,
            dp, dp, ip, dp,
            dp, dp, dp, dp, dp, dp, dp, ip, dp,
            dp, dp, ip, ip, dp, i32p, ct.c_int, dp, u32p, ip, dp, ip, i32p, ip,
        ]
        self.dll.cells_cf_session_finish.restype = ct.c_int

        self.dll.cells_cf_session_close.argtypes = [vp]
        self.dll.cells_cf_session_close.restype = ct.c_int

        # Stage 5 Wave 2B extension ABI (bound conditionally so legacy mocks stay untouched)
        if hasattr(self.dll, "cells_cf_run_trajectories_batch_ext"):
            self.dll.cells_cf_run_trajectories_batch_ext.argtypes = [
                *self.dll.cells_cf_run_trajectories_batch.argtypes,
                ct.POINTER(_CellsCfWave2bArgs),
            ]
            self.dll.cells_cf_run_trajectories_batch_ext.restype = ct.c_int
        if hasattr(self.dll, "cells_cf_session_open_ext"):
            self.dll.cells_cf_session_open_ext.argtypes = [
                *self.dll.cells_cf_session_open.argtypes,
                ct.POINTER(_CellsCfWave2bArgs),
            ]
            self.dll.cells_cf_session_open_ext.restype = ct.c_int
        if hasattr(self.dll, "cells_cf_session_finish_ext"):
            self.dll.cells_cf_session_finish_ext.argtypes = [
                *self.dll.cells_cf_session_finish.argtypes,
                ct.POINTER(_CellsCfWave2bFinishArgs),
            ]
            self.dll.cells_cf_session_finish_ext.restype = ct.c_int

    def _ensure_device_tables(self, device_id: int) -> _DeviceReadOnlyTables:
        """Ensure per-device persistent read-only global tables are resident on ``device_id``.

        Uploads Hook A coupled-activity LUT coefficients and/or Hook D switch-ring
        lookup tables (``ring_weight_table``, ``switch_rate_table``, ``switch_log_table``)
        into read-only global memory (L2-cached via ``__ldg``). Thread-safe and
        idempotent; always called before CUDA Graph capture or probe launches so
        no device allocation occurs during capture.
        """
        dev = int(device_id)
        with self._dev_lock:
            if self._closed:
                raise CudaExecutionError("FusedCudaEngine has been closed")
            lut = self.ir.coupled_activity_lut
            need_lut = lut is not None and lut.coeffs is not None
            rings = self.ir.switch_rings
            need_rings = rings is not None
            if not need_lut and not need_rings:
                return _DeviceReadOnlyTables(device_id=dev)

            cached = self._device_tables.get(dev)
            lut_ok = (not need_lut) or (
                cached is not None
                and cached.coupled_lut_ptr != 0
                and lut is not None
                and cached.coupled_lut_sha256 == lut.coeffs_sha256
            )
            rings_ok = (not need_rings) or (
                cached is not None
                and cached.ring_weight_ptr != 0
                and cached.switch_rate_ptr != 0
                and cached.switch_log_ptr != 0
                and rings is not None
                and cached.switch_rings_sha256 == rings.tables_sha256
            )
            if cached is not None and lut_ok and rings_ok:
                return cached

            def _upload_f64(arr: np.ndarray) -> tuple[int, int]:
                flat = np.ascontiguousarray(arr, dtype=np.float64).ravel()
                ptr_out = ct.c_uint64(0)
                rc = self.dll.cells_cf_upload_readonly_f64(
                    dev, _ptr(flat), ct.c_size_t(flat.size), ct.byref(ptr_out)
                )
                if rc != 0:
                    raise CudaExecutionError(
                        f"cells_cf_upload_readonly_f64(device={dev}) failed with rc={rc}: "
                        f"{decode_cuda_error(rc)}"
                    )
                return int(ptr_out.value), int(flat.nbytes)

            def _free_ptrs(ptrs: Sequence[int]) -> None:
                for p in ptrs:
                    if p != 0:
                        try:
                            self.dll.cells_cf_free_readonly(dev, ct.c_uint64(p))
                        except Exception:
                            pass

            newly_alloc: list[int] = []
            old_to_free: list[int] = []
            try:
                lut_ptr = cached.coupled_lut_ptr if (cached is not None and lut_ok) else 0
                lut_sha = cached.coupled_lut_sha256 if (cached is not None and lut_ok) else ""
                lut_nb = cached.coupled_lut_nbytes if (cached is not None and lut_ok) else 0
                if need_lut and not lut_ok:
                    assert lut is not None and lut.coeffs is not None
                    if cached is not None and cached.coupled_lut_ptr != 0:
                        old_to_free.append(cached.coupled_lut_ptr)
                    lut_ptr, lut_nb = _upload_f64(lut.coeffs)
                    newly_alloc.append(lut_ptr)
                    lut_sha = lut.coeffs_sha256

                rw_ptr = cached.ring_weight_ptr if (cached is not None and rings_ok) else 0
                sr_ptr = cached.switch_rate_ptr if (cached is not None and rings_ok) else 0
                sl_ptr = cached.switch_log_ptr if (cached is not None and rings_ok) else 0
                rings_sha = cached.switch_rings_sha256 if (cached is not None and rings_ok) else ""
                rings_nb = cached.switch_rings_nbytes if (cached is not None and rings_ok) else 0
                if need_rings and not rings_ok:
                    assert rings is not None
                    if cached is not None:
                        old_to_free.extend(
                            p
                            for p in (
                                cached.ring_weight_ptr,
                                cached.switch_rate_ptr,
                                cached.switch_log_ptr,
                            )
                            if p != 0
                        )
                    rw_ptr, nb0 = _upload_f64(rings.ring_weight_table)
                    newly_alloc.append(rw_ptr)
                    sr_ptr, nb1 = _upload_f64(rings.switch_rate_table)
                    newly_alloc.append(sr_ptr)
                    sl_ptr, nb2 = _upload_f64(rings.switch_log_table)
                    newly_alloc.append(sl_ptr)
                    rings_sha = rings.tables_sha256
                    rings_nb = nb0 + nb1 + nb2
            except Exception:
                _free_ptrs(newly_alloc)
                raise

            _free_ptrs(old_to_free)
            tbl = _DeviceReadOnlyTables(
                device_id=dev,
                coupled_lut_ptr=lut_ptr,
                coupled_lut_sha256=lut_sha,
                coupled_lut_nbytes=lut_nb,
                ring_weight_ptr=rw_ptr,
                switch_rate_ptr=sr_ptr,
                switch_log_ptr=sl_ptr,
                switch_rings_sha256=rings_sha,
                switch_rings_nbytes=rings_nb,
            )
            self._device_tables[dev] = tbl
            return tbl

    def close(self) -> None:
        """Release all persistent per-device read-only GPU buffers."""
        lock = getattr(self, "_dev_lock", None)
        if lock is None:
            return
        with lock:
            if getattr(self, "_closed", False):
                return
            dll = getattr(self, "dll", None)
            tables = getattr(self, "_device_tables", {})
            for dev_id, tbl in list(tables.items()):
                if dll is not None:
                    for ptr_val in (
                        tbl.coupled_lut_ptr,
                        tbl.ring_weight_ptr,
                        tbl.switch_rate_ptr,
                        tbl.switch_log_ptr,
                    ):
                        if ptr_val != 0:
                            try:
                                dll.cells_cf_free_readonly(int(dev_id), ct.c_uint64(ptr_val))
                            except Exception:
                                pass
            tables.clear()
            self._closed = True

    def __enter__(self) -> FusedCudaEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def device_count(self) -> int:
        return int(self.dll.cells_cf_get_device_count())

    @property
    def warp_smem_bytes(self) -> int:
        """Dynamic shared-memory footprint (bytes) of ``WarpSwimSmem`` for this compiled IR."""
        if self._closed:
            raise CudaExecutionError("FusedCudaEngine has been closed")
        return int(self.dll.cells_cf_get_warp_smem_bytes())

    def get_warp_occupancy(
        self,
        *,
        track_extents: bool = False,
        fast_log: bool = True,
        accum_phases: bool = False,
        device_id: int | None = None,
    ) -> int:
        """Return max active warp-per-cell blocks per SM via CUDA occupancy API."""
        if self._closed:
            raise CudaExecutionError("FusedCudaEngine has been closed")
        dev = self.device_id if device_id is None else int(device_id)
        blocks = int(
            self.dll.cells_cf_get_warp_occupancy(
                dev,
                int(bool(track_extents)),
                int(bool(fast_log)),
                int(bool(accum_phases)),
            )
        )
        if blocks < 0:
            raise CudaExecutionError(
                f"cells_cf_get_warp_occupancy(device={dev}) failed with rc={blocks}: "
                f"{decode_cuda_error(blocks)}"
            )
        return blocks

    def get_device_info(self, device_id: int | None = None) -> CudaDeviceInfo:
        dev = self.device_id if device_id is None else int(device_id)
        sm_maj = ct.c_int(0)
        sm_min = ct.c_int(0)
        sm_cnt = ct.c_int(0)
        l2_b = ct.c_int(0)
        mem_b = ct.c_longlong(0)
        optin_smem_b = ct.c_longlong(0)
        rc = self.dll.cells_cf_get_device_info(
            dev,
            ct.byref(sm_maj),
            ct.byref(sm_min),
            ct.byref(sm_cnt),
            ct.byref(l2_b),
            ct.byref(mem_b),
            ct.byref(optin_smem_b),
        )
        if rc != 0:
            raise CudaExecutionError(f"cells_cf_get_device_info(device={dev}) failed with rc={rc}")
        return CudaDeviceInfo(
            device_id=dev,
            sm_major=int(sm_maj.value),
            sm_minor=int(sm_min.value),
            sm_count=int(sm_cnt.value),
            l2_cache_bytes=int(l2_b.value),
            total_global_mem_bytes=int(mem_b.value),
            max_optin_smem_bytes=int(optin_smem_b.value),
        )

    def _get_cached_device_info(self, device_id: int | None = None) -> CudaDeviceInfo:
        dev = self.device_id if device_id is None else int(device_id)
        with self._dev_lock:
            cached = self._device_info_cache.get(dev)
            if cached is not None:
                return cached
            info = self.get_device_info(dev)
            self._device_info_cache[dev] = info
            return info

    def effective_auto_warp_max_batch(self, device_id: int | None = None) -> int:
        """Return the effective auto warp-mode batch threshold for ``device_id``."""
        if self._auto_warp_max_batch_override is not None:
            return self._auto_warp_max_batch_override
        dev_info = self._get_cached_device_info(device_id)
        sm_arg = None if dev_info.sm_count == 0 else dev_info.sm_count
        return compute_auto_warp_max_batch(sm_arg)

    def _validate_tape_spec(self, tape_spec: PhiloxTapeSpec) -> None:
        if tape_spec.n_shafts != self.ir.n_shafts:
            raise ValueError(
                f"tape_spec.n_shafts={tape_spec.n_shafts} != ir.n_shafts={self.ir.n_shafts}"
            )
        if not math.isclose(tape_spec.issue_dt_s, _ISSUE_DT_S, rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError(
                f"tape_spec.issue_dt_s={tape_spec.issue_dt_s} != engine issue step {_ISSUE_DT_S} s"
            )

    def _validate_inputs(
        self,
        *,
        B: int,
        n_issues: int,
        n_frames: int,
        world: WorldFieldParams | None,
        bath_uM: np.ndarray | float | None,
        signs_arr: np.ndarray,
        seed_x: np.ndarray | None,
        seed_delta: np.ndarray | None,
        pol_arr: np.ndarray,
        imposed: np.ndarray | None,
        levels: np.ndarray | None,
        chebyshev_tables: Sequence[ChebyshevPolicyTable] | None,
        table_ids: Sequence[int] | np.ndarray | None,
        precomputed_tapes: PrecomputedTapeInput | None,
        tape_spec: PhiloxTapeSpec | None,
        proposal_bound_rate_s: float | None = None,
        exit_bound_rate_s: float | None = None,
        direction_tape: DirectionTapeInput | None = None,
        allow_per_cell_bath_override: bool = False,
        keys_arr: np.ndarray | None = None,
        allow_cross_schedule_intervention: bool = False,
        world_params_batch: Sequence[WorldFieldParams] | None = None,
        decoupled_native_ring: bool = False,
        step_ticks: int = 64,
        h_phys: float | None = None,
    ) -> tuple[
        WorldFieldParams,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        float,
        float | None,
        list[np.ndarray] | None,
        np.ndarray | None,
    ]:
        # 1. levels (validated early so world/bath resolution can check consistency)
        levels_arr: np.ndarray | None = None
        if levels is not None:
            levels_arr = np.ascontiguousarray(levels, dtype=np.float64)
            exp_lvl = (B, n_frames)
            if levels_arr.shape != exp_lvl:
                raise ValueError(f"levels shape {levels_arr.shape} != expected {exp_lvl}")
            if not (np.all(np.isfinite(levels_arr)) and np.all(levels_arr > 0.0)):
                raise ValueError("levels must be finite and strictly positive")

        # 2. Resolve world field & initial bath concentration once authoritatively
        wspec, bath_arr = resolve_world_and_bath(
            batch_size=B,
            world=world,
            default_world=self.default_world,
            bath_uM=bath_uM,
            signs=signs_arr,
            levels=levels_arr,
            has_explicit_default_world=self._has_explicit_default_world,
            allow_per_cell_bath_override=allow_per_cell_bath_override,
            world_params_batch=world_params_batch,
        )
        worlds_batch_arr = _pack_world_params_batch(world_params_batch)

        # 3. seed_x / seed_delta (1D broadcast OR rank-2 per-cell [B, MOL] / [B, NS])
        sx = (
            self.ir.signal0.copy()
            if seed_x is None
            else _as_numeric_f64_array(seed_x, "seed_x")
        )
        sd = (
            self.ir.start_delta.copy()
            if seed_delta is None
            else _as_numeric_f64_array(seed_delta, "seed_delta")
        )
        allow_zero_ring = bool(
            self.ir.switch_rings is not None
            and self.ir.switch_rings.allow_zero_ring_species
            and self.ir.signal_roles.ring_first >= 0
        )
        if sx.shape not in ((self.ir.n_internal,), (B, self.ir.n_internal)):
            raise ValueError(
                f"seed_x must have shape ({self.ir.n_internal},) or ({B}, {self.ir.n_internal}), "
                f"got {sx.shape}"
            )
        sx_2d = sx[None, :] if sx.ndim == 1 else sx
        if allow_zero_ring:
            ring_mask = np.zeros(self.ir.n_internal, dtype=bool)
            r0 = int(self.ir.signal_roles.ring_first)
            r1 = min(self.ir.n_internal, r0 + 3 * self.ir.n_shafts)
            if r0 < r1:
                ring_mask[r0:r1] = True
            sx_ok = bool(
                np.all(np.isfinite(sx_2d))
                and np.all(np.where(ring_mask[None, :], sx_2d >= 0.0, sx_2d > 0.0))
            )
        else:
            sx_ok = bool(np.all(np.isfinite(sx_2d)) and np.all(sx_2d > 0.0))
        if not sx_ok:
            raise ValueError(
                f"seed_x must have shape ({self.ir.n_internal},) or ({B}, {self.ir.n_internal}) "
                f"with finite positive values"
                + (" (>= 0.0 allowed on ring slots)" if allow_zero_ring else "")
            )
        if (
            self.ir.switch_rings is not None
            and self.ir.signal_roles.ring_first >= 0
            and self.ir.signal_roles.ring_first + 3 * self.ir.n_shafts <= self.ir.n_internal
        ):
            sw = self.ir.switch_rings
            inv_unit = 1.0 / float(self.ir.motor.unit_to_uM)
            max_rs = int(sw.max_ring_sites)
            r0 = int(self.ir.signal_roles.ring_first)
            for row_i in range(sx_2d.shape[0]):
                if sw.ring_occupancy_mode == "complement_empty":
                    for s_i in range(self.ir.n_shafts):
                        sp_idx = r0 + 3 * s_i
                        scaled = float(sx_2d[row_i, sp_idx]) * inv_unit
                        cnt = (
                            int(math.floor(scaled + 0.5))
                            if scaled >= 0.0
                            else int(math.ceil(scaled - 0.5))
                        )
                        if not (
                            math.isfinite(scaled)
                            and -1.0 <= scaled <= float(max_rs) + 1.0
                            and 0 <= cnt <= max_rs
                        ):
                            raise ValueError(
                                f"seed_x[{sp_idx}]={float(sx_2d[row_i, sp_idx]):g} uM gives "
                                f"empty-site count {cnt} outside [0, max_ring_sites={max_rs}] for "
                                f"ring_occupancy_mode='complement_empty' (shaft {s_i}, "
                                f"unit_to_uM={float(self.ir.motor.unit_to_uM):g})"
                            )
                if sw.refresh_transition_mode == "boltzmann_ring_flip":
                    for s_i in range(self.ir.n_shafts):
                        sp_idx = r0 + 3 * s_i + 2
                        scaled = float(sx_2d[row_i, sp_idx]) * inv_unit
                        cnt = (
                            int(math.floor(scaled + 0.5))
                            if scaled >= 0.0
                            else int(math.ceil(scaled - 0.5))
                        )
                        if not (
                            math.isfinite(scaled)
                            and -1.0 <= scaled <= float(max_rs) + 1.0
                            and 0 <= cnt <= max_rs
                        ):
                            raise ValueError(
                                f"seed_x[{sp_idx}]={float(sx_2d[row_i, sp_idx]):g} uM gives "
                                f"bound-site count {cnt} outside [0, max_ring_sites={max_rs}] for "
                                f"refresh_transition_mode='boltzmann_ring_flip' (shaft {s_i}, "
                                f"unit_to_uM={float(self.ir.motor.unit_to_uM):g})"
                            )
                if (
                    self.ir.discrete_jumps is not None
                    and self.ir.discrete_jumps.ring_binding_jumps is not None
                ):
                    q_ring = float(self.ir.discrete_jumps.molecule_quantum_uM)
                    q_tol = 1.0e-9 * q_ring
                    for s_i in range(self.ir.n_shafts):
                        trip_sum = 0
                        for off in range(3):
                            sp_idx = r0 + 3 * s_i + off
                            xv = float(sx_2d[row_i, sp_idx])
                            zv = int(round(xv / q_ring))
                            if zv < 0 or abs(xv - float(zv) * q_ring) > q_tol:
                                raise ValueError(
                                    f"seed_x[{row_i}, {sp_idx}]={xv:g} uM is not an exact "
                                    f"integer multiple of quantum={q_ring:g} uM for cooperative "
                                    f"ring-binding jumps (shaft {s_i})"
                                )
                            trip_sum += zv
                        if trip_sum != max_rs:
                            raise ValueError(
                                f"seed_x[{row_i}] shaft {s_i} cooperative ring triplet sums to "
                                f"{trip_sum} != max_ring_sites={max_rs}"
                            )
        if sd.shape not in ((self.ir.n_pools,), (B, self.ir.n_pools)) or not np.all(
            np.isfinite(sd)
        ):
            raise ValueError(
                f"seed_delta must have shape ({self.ir.n_pools},) or ({B}, {self.ir.n_pools}) "
                f"with finite values, got {sd.shape}"
            )
        sd_2d = sd[None, :] if sd.ndim == 1 else sd
        if not np.all((self.ir.model_initial[None, :] + sd_2d) > 0.0):
            raise ValueError("model_initial + seed_delta must be strictly positive")

        # 4. imposed
        imposed_arr: np.ndarray | None = None
        if imposed is not None:
            imposed_arr = np.ascontiguousarray(imposed, dtype=np.float64)
            exp_imp = (B, n_issues + 1, self.ir.n_shafts)
            if imposed_arr.shape != exp_imp:
                raise ValueError(f"imposed shape {imposed_arr.shape} != expected {exp_imp}")
            if not (np.all(np.isfinite(imposed_arr)) and np.all(imposed_arr >= 0.0)):
                raise ValueError("imposed command schedule must be finite and non-negative")
        if np.any(pol_arr == int(PolicyMode.IMPOSED_SCHEDULE)) and imposed_arr is None:
            raise ValueError(
                "PolicyMode.IMPOSED_SCHEDULE requires an imposed command schedule array"
            )

        # 5. chebyshev_tables & table_ids
        need_lookup = bool(np.any(pol_arr == int(PolicyMode.CHEBYSHEV_LOOKUP)))
        tids_arr: np.ndarray | None = None
        if table_ids is not None:
            tids_arr = np.ascontiguousarray(table_ids, dtype=np.int32)
            if tids_arr.shape != (B,):
                raise ValueError(f"table_ids shape {tids_arr.shape} != ({B},)")

        if chebyshev_tables:
            n_tab = len(chebyshev_tables)
            g0 = np.asarray(chebyshev_tables[0].grid, dtype=np.float64)
            up0 = float(chebyshev_tables[0].upper)
            exp_data = (16, n_issues + 1, self.ir.n_shafts)
            exp_same = (n_issues + 1, self.ir.n_shafts)
            for idx, tbl in enumerate(chebyshev_tables):
                if int(tbl.degree) != 5 or tbl.grid.shape != (16,) or tbl.nodes.shape != (16,):
                    raise ValueError(
                        f"chebyshev_tables[{idx}] must be degree 5 with 16 knots"
                    )
                if tbl.weights.shape != (6,):
                    raise ValueError(
                        f"chebyshev_tables[{idx}].weights shape {tbl.weights.shape} != (6,)"
                    )
                if tbl.data.shape != exp_data or tbl.values.shape != exp_data:
                    raise ValueError(
                        f"chebyshev_tables[{idx}] data/values shape {tbl.data.shape} != {exp_data}"
                    )
                if tbl.same.shape != exp_same:
                    raise ValueError(
                        f"chebyshev_tables[{idx}].same shape {tbl.same.shape} != {exp_same}"
                    )
                if not np.array_equal(tbl.grid, g0) or float(tbl.upper) != up0:
                    raise ValueError(
                        f"chebyshev_tables[{idx}] grid or upper differs from chebyshev_tables[0]"
                    )
                if not (
                    math.isfinite(float(tbl.upper))
                    and float(tbl.upper) > 0.0
                    and np.all(np.isfinite(tbl.grid))
                    and np.all(np.isfinite(tbl.data))
                    and np.all(np.isfinite(tbl.values))
                ):
                    raise ValueError(f"chebyshev_tables[{idx}] contains non-finite values")
            if tids_arr is not None:
                if int(tids_arr.min()) < 0 or int(tids_arr.max()) >= n_tab:
                    raise ValueError(
                        f"table_ids entries out of range [0, {n_tab}): "
                        f"min={int(tids_arr.min())}, max={int(tids_arr.max())}"
                    )
        elif need_lookup:
            raise ValueError(
                "PolicyMode.CHEBYSHEV_LOOKUP requires at least one ChebyshevPolicyTable"
            )
        if need_lookup and tids_arr is None and len(chebyshev_tables or ()) > 1:
            raise ValueError(
                "PolicyMode.CHEBYSHEV_LOOKUP with multiple tables requires explicit table_ids"
            )

        # 6. precomputed_tapes, direction_tape, tape_spec & authoritative motor bounds
        if not isinstance(allow_cross_schedule_intervention, (bool, np.bool_)):
            raise ValueError(
                "allow_cross_schedule_intervention must be a bool, "
                f"got {allow_cross_schedule_intervention!r}"
            )
        if tape_spec is not None:
            self._validate_tape_spec(tape_spec)
        expected_duration_s = float(n_issues) * _ISSUE_DT_S
        eff_h_phys = (_ISSUE_DT_S / float(int(step_ticks))) if h_phys is None else float(h_phys)
        final_edge_s = float(int(n_issues) * int(step_ticks)) * eff_h_phys
        pre_marks_lens: list[int] | None = None
        pre_marks_list: list[np.ndarray] | None = None
        if precomputed_tapes is not None:
            pt_meta = _extract_precomputed_tape_meta(precomputed_tapes)
            if "n_shafts" in pt_meta and int(pt_meta["n_shafts"]) != self.ir.n_shafts:
                raise ValueError(
                    f"precomputed_tapes n_shafts={int(pt_meta['n_shafts'])} != "
                    f"ir.n_shafts={self.ir.n_shafts}"
                )
            if "issue_dt_s" in pt_meta and not math.isclose(
                float(pt_meta["issue_dt_s"]), _ISSUE_DT_S, rel_tol=0.0, abs_tol=1.0e-15
            ):
                raise ValueError(
                    f"precomputed_tapes issue_dt_s={float(pt_meta['issue_dt_s'])!r} != "
                    f"engine issue step {_ISSUE_DT_S} s"
                )
            if "n_issues" in pt_meta and int(pt_meta["n_issues"]) != int(n_issues):
                raise ValueError(
                    f"precomputed_tapes n_issues={int(pt_meta['n_issues'])} != "
                    f"run n_issues={int(n_issues)}"
                )
            if "duration_s" in pt_meta and not math.isclose(
                float(pt_meta["duration_s"]), expected_duration_s, rel_tol=1.0e-15, abs_tol=1.0e-15
            ):
                raise ValueError(
                    f"precomputed_tapes duration_s={float(pt_meta['duration_s'])!r} s != "
                    f"run duration {expected_duration_s!r} s"
                )
            h_in, m_in, k_in, n_in, _, _ = _unpack_precomputed_tapes(precomputed_tapes)
            h_arr = np.asarray(h_in, dtype=np.float64)
            k_arr = np.asarray(k_in, dtype=np.float64)
            n_arr = np.asarray(n_in, dtype=np.float64)
            if h_arr.shape != (B, 3) or not np.all(np.isfinite(h_arr)):
                raise ValueError(f"precomputed headings shape {h_arr.shape} != ({B}, 3)")
            if k_arr.shape != (B, n_issues) or not np.all(np.isfinite(k_arr)):
                raise ValueError(f"precomputed kicks shape {k_arr.shape} != ({B}, {n_issues})")
            if n_arr.shape != (B, n_issues + 1) or not np.all(np.isfinite(n_arr)):
                raise ValueError(f"precomputed noise shape {n_arr.shape} != ({B}, {n_issues + 1})")
            if len(m_in) != B:
                raise ValueError(f"precomputed marks_list length {len(m_in)} != {B}")
            tot_m = 0
            pre_marks_lens = []
            pre_marks_list = []
            for b_idx, mb in enumerate(m_in):
                ma = np.asarray(mb, dtype=np.float64)
                if ma.size == 0:
                    pre_marks_lens.append(0)
                    pre_marks_list.append(np.zeros((0, 7), dtype=np.float64))
                    continue
                if ma.ndim != 2 or ma.shape[1] != 7 or not np.all(np.isfinite(ma)):
                    raise ValueError(
                        f"precomputed marks_list[{b_idx}] must have shape (N, 7) with finite values"
                    )
                t_col = ma[:, 0]
                if float(t_col[0]) <= 0.0:
                    raise ValueError(
                        f"precomputed marks_list[{b_idx}] contains non-positive timestamp "
                        f"{float(t_col[0])!r} s (GPU requires strictly positive mark times)"
                    )
                if t_col.shape[0] > 1 and bool(np.any(np.diff(t_col) < 0.0)):
                    raise ValueError(
                        f"precomputed marks_list[{b_idx}] timestamps must be non-decreasing"
                    )
                if float(t_col[-1]) > final_edge_s:
                    raise ValueError(
                        f"precomputed marks_list[{b_idx}] timestamp {float(t_col[-1])!r} s "
                        f"exceeds run horizon {final_edge_s!r} s"
                    )
                sh_col = ma[:, 1]
                sh_int = np.trunc(sh_col)
                if (
                    not np.all(sh_col == sh_int)
                    or float(np.min(sh_int)) < 0.0
                    or float(np.max(sh_int)) >= float(self.ir.n_shafts)
                ):
                    raise ValueError(
                        f"precomputed marks_list[{b_idx}] contains non-exact-integer or "
                        f"out-of-range shaft index (expected exact integers in "
                        f"[0, {self.ir.n_shafts}))"
                    )
                tok_col = ma[:, 2]
                tok_int = np.trunc(tok_col)
                if (
                    not np.all(tok_col == tok_int)
                    or np.any(tok_int == 0.0)
                    or np.any(np.abs(tok_int) > float(_INT32_MAX))
                ):
                    raise ValueError(
                        f"precomputed marks_list[{b_idx}] contains non-exact-integer, zero, "
                        "or out-of-range mark token"
                    )
                tot_m += int(ma.shape[0])
                pre_marks_lens.append(int(ma.shape[0]))
                pre_marks_list.append(ma)
                if tot_m > _INT32_MAX:
                    raise ValueError(
                        f"Total precomputed marks ({tot_m}) exceed int32 indexing limit"
                    )

        dir_tape_list: list[np.ndarray] | None = None
        dir_meta: dict[str, Any] = {}
        if direction_tape is not None:
            dir_tape_list, _, _, _, _ = _unpack_direction_tape(direction_tape, batch_size=B)
            dir_meta = _extract_direction_tape_meta(
                direction_tape, dir_tape_list, expected_n_shafts=self.ir.n_shafts
            )
            if "issue_dt_s" in dir_meta and not math.isclose(
                float(dir_meta["issue_dt_s"]), _ISSUE_DT_S, rel_tol=0.0, abs_tol=1.0e-15
            ):
                raise ValueError(
                    f"direction_tape issue_dt_s={float(dir_meta['issue_dt_s'])!r} != "
                    f"engine issue step {_ISSUE_DT_S} s"
                )
            if "n_issues" in dir_meta and int(dir_meta["n_issues"]) != int(n_issues):
                raise ValueError(
                    f"direction_tape n_issues={int(dir_meta['n_issues'])} != "
                    f"run n_issues={int(n_issues)}"
                )
            if "duration_s" in dir_meta and not math.isclose(
                float(dir_meta["duration_s"]), expected_duration_s, rel_tol=1.0e-15, abs_tol=1.0e-15
            ):
                raise ValueError(
                    f"direction_tape duration_s={float(dir_meta['duration_s'])!r} s != "
                    f"run duration {expected_duration_s!r} s"
                )
            if pre_marks_lens is not None:
                for b_idx, (dt_b, exp_len) in enumerate(
                    zip(dir_tape_list, pre_marks_lens, strict=True)
                ):
                    if int(dt_b.shape[0]) != exp_len:
                        raise ValueError(
                            f"direction_tape[{b_idx}] length {int(dt_b.shape[0])} != "
                            f"precomputed marks[{b_idx}] length {exp_len}"
                        )

        eff_proposal_bound, eff_exit_bound = resolve_proposal_bounds(
            self.ir,
            pol_arr,
            tape_spec=tape_spec,
            proposal_bound_rate_s=proposal_bound_rate_s,
            exit_bound_rate_s=exit_bound_rate_s,
            precomputed_tapes=precomputed_tapes,
            direction_tape=direction_tape,
            imposed_arr=imposed_arr,
            chebyshev_tables=chebyshev_tables,
            decoupled_native_ring=decoupled_native_ring,
        )

        # Enforce ordered per-cell event-schedule identity on IMPOSED_DIRECTION_TAPE replay
        if (
            "event_schedules" in dir_meta
            and not bool(allow_cross_schedule_intervention)
            and bool(np.any(pol_arr == int(PolicyMode.IMPOSED_DIRECTION_TAPE)))
        ):
            if pre_marks_list is not None:
                validate_direction_tape_schedules(
                    dir_meta["event_schedules"],
                    pre_marks_list,
                    allow_cross_schedule_intervention=False,
                )
            elif keys_arr is not None:
                eff_tspec = tape_spec or PhiloxTapeSpec(
                    bound_rate_s=eff_proposal_bound,
                    exit_bound_rate_s=eff_exit_bound,
                    n_shafts=self.ir.n_shafts,
                )
                ref_tapes = generate_tapes_philox_cpu(
                    keys_arr, expected_duration_s, spec=eff_tspec
                )
                validate_direction_tape_schedules(
                    dir_meta["event_schedules"],
                    ref_tapes.marks,
                    allow_cross_schedule_intervention=False,
                )

        return (
            wspec,
            bath_arr,
            sx,
            sd,
            imposed_arr,
            levels_arr,
            tids_arr,
            eff_proposal_bound,
            eff_exit_bound,
            dir_tape_list,
            worlds_batch_arr,
        )

    def eval_rhs(
        self,
        x: np.ndarray,
        delta: np.ndarray,
        g_uM: np.ndarray,
        directions: np.ndarray,
        noise: np.ndarray,
        *,
        kernel_mode: int | str = "auto",
        device_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Evaluate single-step coupled chemical-physical RHS across B states on GPU."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        delta = np.ascontiguousarray(delta, dtype=np.float64)
        g_uM = np.ascontiguousarray(g_uM, dtype=np.float64)
        directions = np.ascontiguousarray(directions, dtype=np.float64)
        noise = np.ascontiguousarray(noise, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] <= 0:
            raise ValueError(f"x must be a non-empty 2D array, got shape {x.shape}")
        B = int(x.shape[0])
        if x.shape != (B, self.ir.n_internal) or delta.shape != (B, self.ir.n_pools):
            raise ValueError("Input x or delta shape mismatch against FusedGraphIR dimensions")
        if g_uM.shape != (B,) or directions.shape != (B, self.ir.n_shafts) or noise.shape != (B,):
            raise ValueError("Input g_uM, directions, or noise shape mismatch")

        dev = self.device_id if device_id is None else int(device_id)
        tbl = self._ensure_device_tables(dev)
        km = resolve_kernel_mode(
            B,
            kernel_mode,
            auto_warp_max_batch=self.effective_auto_warp_max_batch(dev),
        )
        out_deriv = np.empty((B, self.ir.n_internal + self.ir.n_pools), dtype=np.float64)
        out_rates = np.empty((B, self.ir.n_reactions + self.ir.n_cycles), dtype=np.float64)
        out_extras = np.empty((B, 13), dtype=np.float64)
        status = np.empty(B, dtype=np.int32)
        kern_ms = ct.c_double(0.0)
        rc = self.dll.cells_cf_eval_rhs_batch(
            dev,
            B,
            km,
            _ptr(x),
            _ptr(delta),
            _ptr(g_uM),
            _ptr(directions),
            _ptr(noise),
            _ptr(out_deriv),
            _ptr(out_rates),
            _ptr(out_extras),
            _ptr(status, ct.c_int),
            ct.byref(kern_ms),
            ct.c_uint64(tbl.coupled_lut_ptr),
        )
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_eval_rhs_batch failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        return out_deriv, out_rates, out_extras, status, float(kern_ms.value)

    def probe_coupled_lut(
        self,
        p: np.ndarray,
        *,
        device_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Directly evaluate Hook A ``eval_coupled_activity_all`` on GPU over ``p`` ``[N, 3]``."""
        p_arr = np.ascontiguousarray(p, dtype=np.float64)
        if p_arr.ndim != 2 or p_arr.shape[0] <= 0 or p_arr.shape[1] != 3:
            raise ValueError(f"p must have shape (N, 3) with N >= 1, got {p_arr.shape}")
        N = int(p_arr.shape[0])
        dev = self.device_id if device_id is None else int(device_id)
        tbl = self._ensure_device_tables(dev)
        out = np.empty((N, 3), dtype=np.float64)
        status = np.empty(N, dtype=np.int32)
        rc = self.dll.cells_cf_probe_coupled_lut(
            dev,
            N,
            ct.c_uint64(tbl.coupled_lut_ptr),
            _ptr(p_arr),
            _ptr(out),
            _ptr(status, ct.c_int),
        )
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_probe_coupled_lut failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        return out, status

    def probe_stokes_pivot(
        self,
        masks: Sequence[int] | np.ndarray,
        drv: Sequence[float] | np.ndarray,
        free_h_mM: Sequence[float] | np.ndarray,
        shape: np.ndarray | None = None,
        *,
        device_id: int | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Directly evaluate Hook B ``stokes_pivot_solve`` on GPU for ``N`` queries."""
        if self._closed:
            raise CudaExecutionError("FusedCudaEngine has been closed")
        m_arr = np.ascontiguousarray(masks, dtype=np.int32)
        d_arr = np.ascontiguousarray(drv, dtype=np.float64)
        h_arr = np.ascontiguousarray(free_h_mM, dtype=np.float64)
        if m_arr.ndim != 1 or m_arr.shape[0] <= 0:
            raise ValueError(f"masks must be a non-empty 1D array, got {m_arr.shape}")
        N = int(m_arr.shape[0])
        if d_arr.shape != (N,) or h_arr.shape != (N,):
            raise ValueError(f"drv/free_h_mM shapes {d_arr.shape}/{h_arr.shape} != ({N},)")
        if shape is None:
            s_arr = np.zeros((N, 2), dtype=np.float64)
        else:
            s_arr = np.ascontiguousarray(shape, dtype=np.float64)
            if s_arr.shape != (N, 2):
                raise ValueError(f"shape array {s_arr.shape} != ({N}, 2)")
        dev = self.device_id if device_id is None else int(device_id)
        out = np.empty((N, 28), dtype=np.float64)
        status = np.empty(N, dtype=np.int32)
        rc = self.dll.cells_cf_probe_stokes_pivot(
            dev,
            N,
            _ptr(m_arr, ct.c_int),
            _ptr(d_arr),
            _ptr(h_arr),
            _ptr(s_arr),
            _ptr(out),
            _ptr(status, ct.c_int),
        )
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_probe_stokes_pivot failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        fields = {
            "j": out[:, 0:5].copy(),
            "speed": out[:, 5].copy(),
            "spin": out[:, 6].copy(),
            "rate_perp": out[:, 7:9].copy(),
            "abs_omega": out[:, 9:14].copy(),
            "rel_omega": out[:, 14:19].copy(),
            "shaft_current_mM_s": out[:, 19].copy(),
            "delivered_work_pJ_s": out[:, 20].copy(),
            "motor_heat_pJ_s": out[:, 21].copy(),
            "fluid_viscous_pJ_s": out[:, 22].copy(),
            "hinge_heat_pJ_s": out[:, 23].copy(),
            "storage_pJ": out[:, 24].copy(),
            "shape_target": out[:, 25:27].copy(),
            "max_residual": out[:, 27].copy(),
        }
        return fields, status

    def probe_refresh_queue(
        self,
        n_events: int,
        key64: int,
        *,
        salt: int = 0,
        device_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Directly evaluate Hook D ``StreamingRefreshQueue`` on GPU for ``n_events`` pops."""
        if self._closed:
            raise CudaExecutionError("FusedCudaEngine has been closed")
        if isinstance(n_events, (bool, np.bool_)) or not isinstance(n_events, (int, np.integer)):
            raise ValueError(f"n_events must be a positive integer, got {n_events!r}")
        ne = int(n_events)
        if ne <= 0:
            raise ValueError(f"n_events must be > 0, got {n_events!r}")
        dev = self.device_id if device_id is None else int(device_id)
        times = np.empty(ne, dtype=np.float64)
        streams = np.empty(ne, dtype=np.int32)
        draws = np.empty(ne, dtype=np.float64)
        ords = np.empty(ne, dtype=np.uint32)
        status = np.zeros(1, dtype=np.int32)
        rc = self.dll.cells_cf_probe_refresh_queue(
            dev,
            ne,
            ct.c_uint64(int(key64)),
            ct.c_uint64(int(salt)),
            _ptr(times),
            _ptr(streams, ct.c_int),
            _ptr(draws),
            _ptr(ords, ct.c_uint32),
            _ptr(status, ct.c_int),
        )
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_probe_refresh_queue failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        return times, streams, draws, ords, int(status[0])

    def probe_switch_rings(
        self,
        shaft: Sequence[int] | np.ndarray,
        n_sites: Sequence[int] | np.ndarray,
        ring_state: Sequence[int] | np.ndarray,
        token: Sequence[int] | np.ndarray,
        draw: Sequence[float] | np.ndarray,
        *,
        entry_bound_rate_s: float | None = None,
        exit_bound_rate_s: float | None = None,
        device_id: int | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Directly evaluate Hook D ``eval_reversible_mark_switch`` on GPU over ``N`` queries."""
        if self._closed:
            raise CudaExecutionError("FusedCudaEngine has been closed")
        sh_arr = np.ascontiguousarray(shaft, dtype=np.int32)
        ns_arr = np.ascontiguousarray(n_sites, dtype=np.int32)
        st_arr = np.ascontiguousarray(ring_state, dtype=np.int32)
        tk_arr = np.ascontiguousarray(token, dtype=np.int32)
        dr_arr = np.ascontiguousarray(draw, dtype=np.float64)
        if sh_arr.ndim != 1 or sh_arr.shape[0] <= 0:
            raise ValueError(f"shaft must be a non-empty 1D array, got {sh_arr.shape}")
        N = int(sh_arr.shape[0])
        for nm, arr in (
            ("n_sites", ns_arr),
            ("ring_state", st_arr),
            ("token", tk_arr),
            ("draw", dr_arr),
        ):
            if arr.shape != (N,):
                raise ValueError(f"{nm} shape {arr.shape} != ({N},)")
        if entry_bound_rate_s is None:
            eb = (
                float(self.ir.switch_rings.entry_bound_rate_s)
                if self.ir.switch_rings is not None
                else 1.0
            )
        else:
            eb = _validate_optional_bound_value(entry_bound_rate_s, "entry_bound_rate_s")
        if exit_bound_rate_s is None:
            xb = (
                float(self.ir.switch_rings.exit_bound_rate_s)
                if self.ir.switch_rings is not None
                else 1.0
            )
        else:
            xb = _validate_optional_bound_value(exit_bound_rate_s, "exit_bound_rate_s")

        dev = self.device_id if device_id is None else int(device_id)
        tbl = self._ensure_device_tables(dev)
        did = np.empty(N, dtype=np.int32)
        new_st = np.empty(N, dtype=np.int32)
        rec_dir = np.empty(N, dtype=np.int32)
        heat_pJ = np.empty(N, dtype=np.float64)
        status = np.empty(N, dtype=np.int32)
        rc = self.dll.cells_cf_probe_switch_rings(
            dev,
            N,
            ct.c_uint64(tbl.switch_rate_ptr),
            ct.c_uint64(tbl.switch_log_ptr),
            _ptr(sh_arr, ct.c_int),
            _ptr(ns_arr, ct.c_int),
            _ptr(st_arr, ct.c_int),
            _ptr(tk_arr, ct.c_int),
            _ptr(dr_arr),
            float(eb),
            float(xb),
            _ptr(did, ct.c_int),
            _ptr(new_st, ct.c_int),
            _ptr(rec_dir, ct.c_int32),
            _ptr(heat_pJ),
            _ptr(status, ct.c_int),
        )
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_probe_switch_rings failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        return (
            {
                "did_switch": did,
                "new_state": new_st,
                "recorded_dir": rec_dir,
                "heat_pJ": heat_pJ,
            },
            status,
        )

    def generate_tapes_gpu(
        self,
        keys: Sequence[int] | np.ndarray,
        seconds: float,
        tape_spec: PhiloxTapeSpec | None = None,
        *,
        device_id: int | None = None,
    ) -> PrecomputedTapes:
        """Generate deterministic Philox-4x32-10 headings, marks, kicks, and noise on GPU.

        Returns a tagged ``PrecomputedTapes`` bundle carrying ``bound_rate_s`` that supports
        both legacy 5-tuple unpacking ``(headings, marks, kicks, noise, kernel_ms)`` and
        mapping access ``tapes["bound_rate_s"]``.
        """
        if tape_spec is None:
            tape_spec = PhiloxTapeSpec(
                bound_rate_s=default_motor_bound_rate(self.ir.motor.base_entry, self.ir.motor.bias),
                n_shafts=self.ir.n_shafts,
            )
        self._validate_tape_spec(tape_spec)
        n_issues, _, _, _, _ = validate_clocks(seconds)
        keys_arr = np.ascontiguousarray(keys, dtype=np.uint64)
        if keys_arr.ndim != 1 or keys_arr.shape[0] <= 0:
            raise ValueError("keys must be a non-empty 1D sequence")
        B = int(keys_arr.shape[0])
        horizon = n_issues * tape_spec.issue_dt_s
        dev = self.device_id if device_id is None else int(device_id)

        headings = np.empty((B, 3), dtype=np.float64)
        kicks = np.empty((B, n_issues), dtype=np.float64)
        noise = np.empty((B, n_issues + 1), dtype=np.float64)
        offsets = np.empty(B + 1, dtype=np.int32)
        ms1 = ct.c_double(0.0)

        # Pass 1: count marks + generate headings/kicks/noise
        exit_bound_c = (
            0.0 if tape_spec.exit_bound_rate_s is None else float(tape_spec.exit_bound_rate_s)
        )
        rc = self.dll.cells_cf_generate_tapes(
            dev,
            B,
            n_issues,
            horizon,
            tape_spec.bound_rate_s,
            exit_bound_c,
            tape_spec.mean_cw_duration_s,
            tape_spec.mean_turn_angle_rad,
            tape_spec.turn_angle_spread_rad,
            tape_spec.noise_sigma,
            tape_spec.noise_tau_s,
            tape_spec.issue_dt_s,
            tape_spec.max_marks_per_shaft,
            _ptr(keys_arr, ct.c_uint64),
            _ptr(headings),
            _ptr(kicks),
            _ptr(noise),
            _ptr(offsets, ct.c_int),
            0,
            None,
            ct.byref(ms1),
        )
        if rc == -5:
            raise ValueError(
                f"GPU Philox mark generation overflowed max_marks_per_shaft="
                f"{tape_spec.max_marks_per_shaft} over horizon={horizon:.6f}s"
            )
        if rc == -6:
            raise ValueError("GPU Philox total_marks exceeded int32 indexing limit")
        if rc != 0:
            raise CudaExecutionError(f"cells_cf_generate_tapes (pass 1) failed with rc={rc}")

        total_marks = int(offsets[B])
        marks_flat = np.empty((max(total_marks, 1), 7), dtype=np.float64)
        ms2 = ct.c_double(0.0)
        if total_marks > 0:
            rc = self.dll.cells_cf_generate_tapes(
                dev,
                B,
                n_issues,
                horizon,
                tape_spec.bound_rate_s,
                exit_bound_c,
                tape_spec.mean_cw_duration_s,
                tape_spec.mean_turn_angle_rad,
                tape_spec.turn_angle_spread_rad,
                tape_spec.noise_sigma,
                tape_spec.noise_tau_s,
                tape_spec.issue_dt_s,
                tape_spec.max_marks_per_shaft,
                _ptr(keys_arr, ct.c_uint64),
                None,
                None,
                None,
                _ptr(offsets, ct.c_int),
                total_marks,
                _ptr(marks_flat),
                ct.byref(ms2),
            )
            if rc != 0:
                raise CudaExecutionError(f"cells_cf_generate_tapes (pass 2) failed with rc={rc}")

        marks_list = [
            marks_flat[int(offsets[b]) : int(offsets[b + 1])].copy()
            for b in range(B)
        ]
        return PrecomputedTapes(
            headings,
            marks_list,
            kicks,
            noise,
            bound_rate_s=float(tape_spec.bound_rate_s),
            exit_bound_rate_s=tape_spec.exit_bound_rate_s,
            event_mode="reversible" if tape_spec.exit_bound_rate_s is not None else "baseline",
            n_shafts=int(tape_spec.n_shafts),
            issue_dt_s=float(tape_spec.issue_dt_s),
            n_issues=int(n_issues),
            duration_s=float(horizon),
            kernel_ms=float(ms1.value + ms2.value),
        )

    def _validate_initial_tangents(
        self,
        initial_tangents: np.ndarray | None,
        B: int,
        keys_arr: np.ndarray,
        precomputed_tapes: PrecomputedTapeInput | None,
    ) -> np.ndarray | None:
        """Validate caller-supplied Hook B initial body tangents are unit & orthogonal to ``h``."""
        if initial_tangents is None:
            return None
        if self.ir.stokes_pivot is None:
            raise ValueError(
                "initial_tangents requires FusedGraphIR.stokes_pivot to be enabled"
            )
        raw_tan = _as_numeric_f64_array(initial_tangents, "initial_tangents")
        if raw_tan.shape == (3,):
            init_tan_arr = np.ascontiguousarray(np.broadcast_to(raw_tan, (B, 3)), dtype=np.float64)
        elif raw_tan.shape == (B, 3):
            init_tan_arr = raw_tan
        else:
            raise ValueError(
                f"initial_tangents must have shape (3,) or ({B}, 3) with finite values, "
                f"got {raw_tan.shape}"
            )
        if not np.all(np.isfinite(init_tan_arr)):
            raise ValueError("initial_tangents must contain finite values")
        tan_norms = np.linalg.norm(init_tan_arr, axis=1)
        if not np.all(np.abs(tan_norms - 1.0) <= 1.0e-6):
            raise ValueError(
                "initial_tangents rows must be unit vectors (| ||t|| - 1 | <= 1e-6)"
            )
        if precomputed_tapes is not None:
            h_pre, _, _, _, _, _ = _unpack_precomputed_tapes(precomputed_tapes)
            h_arr_chk = np.asarray(h_pre, dtype=np.float64)
            if h_arr_chk.shape != (B, 3) or not np.all(np.isfinite(h_arr_chk)):
                raise ValueError(
                    f"precomputed headings shape {h_arr_chk.shape} != ({B}, 3)"
                )
            h_norms = np.linalg.norm(h_arr_chk, axis=1, keepdims=True)
            if not np.all(h_norms > 1.0e-12):
                raise ValueError("precomputed headings must have strictly positive norm")
            h_unit = h_arr_chk / h_norms
        else:
            h_unit = philox_initial_headings(keys_arr)
        dots = np.abs(np.sum(init_tan_arr * h_unit, axis=1))
        if not np.all(dots <= 1.0e-6):
            raise ValueError(
                "initial_tangents rows must be orthogonal to initial headings "
                "(|dot(t, h)| <= 1e-6)"
            )
        return init_tan_arr

    def _effective_initial_motor_states(
        self,
        *,
        B: int,
        pol_arr: np.ndarray,
        init_rings_arr: np.ndarray | None,
        init_motors_arr: np.ndarray | None,
    ) -> np.ndarray:
        """Compute exact per-cell starting motor directions matching ``k_init_cells``."""
        if init_motors_arr is not None:
            return np.array(init_motors_arr, dtype=np.int32, order="C", copy=True)
        if self.ir.switch_rings is None:
            return np.zeros((B, self.ir.n_shafts), dtype=np.int32)
        ring_pol_mask = (pol_arr == int(PolicyMode.REVERSIBLE_MARK_SWITCH)) | (
            pol_arr == int(PolicyMode.IMPOSED_DIRECTION_TAPE)
        )
        eff_rings_2d = (
            init_rings_arr
            if init_rings_arr is not None
            else np.broadcast_to(
                np.asarray(self.ir.switch_rings.initial_ring_states, dtype=np.int32)[None, :],
                (B, self.ir.n_shafts),
            )
        )
        return np.ascontiguousarray(
            np.where(ring_pol_mask[:, None], eff_rings_2d, np.int32(0)),
            dtype=np.int32,
        )

    def _resolve_direction_tape_initial_motors(
        self,
        *,
        B: int,
        pol_arr: np.ndarray,
        direction_tape: DirectionTapeInput | None,
        initial_ring_states: np.ndarray | Sequence[int] | None,
        initial_motor_states: np.ndarray | Sequence[int] | None,
    ) -> np.ndarray | Sequence[int] | None:
        """Resolve and cross-check ``direction_tape.initial_motor_states`` before validation."""
        if direction_tape is None:
            return initial_motor_states
        tape_init_motors: np.ndarray | None = None
        if isinstance(direction_tape, DirectionTapeBundle):
            if direction_tape.initial_motor_states is not None:
                tape_init_motors = _validate_direction_initial_motor_states(
                    direction_tape.initial_motor_states,
                    batch_size=B,
                    n_shafts=self.ir.n_shafts,
                    label="direction_tape.initial_motor_states",
                )
        elif isinstance(direction_tape, Mapping):
            raw_ims = direction_tape.get("initial_motor_states")
            if raw_ims is not None:
                tape_init_motors = _validate_direction_initial_motor_states(
                    raw_ims,
                    batch_size=B,
                    n_shafts=self.ir.n_shafts,
                    label="direction_tape['initial_motor_states']",
                )
        if tape_init_motors is None:
            return initial_motor_states

        imp_mask = pol_arr == int(PolicyMode.IMPOSED_DIRECTION_TAPE)
        if not bool(np.any(imp_mask)):
            return initial_motor_states

        if initial_motor_states is None:
            synth = np.zeros((B, self.ir.n_shafts), dtype=np.int32)
            rev_mask = pol_arr == int(PolicyMode.REVERSIBLE_MARK_SWITCH)
            if bool(np.any(rev_mask)):
                if initial_ring_states is not None:
                    if self.ir.switch_rings is None:
                        raise ValueError(
                            "initial_ring_states requires FusedGraphIR.switch_rings to be enabled"
                        )
                    r_raw = _parse_strict_int_array(initial_ring_states, "initial_ring_states")
                    if r_raw.shape == (self.ir.n_shafts,):
                        r_2d = np.broadcast_to(r_raw[None, :], (B, self.ir.n_shafts))
                    elif r_raw.shape == (B, self.ir.n_shafts):
                        r_2d = r_raw
                    else:
                        raise ValueError(
                            f"initial_ring_states must have shape ({self.ir.n_shafts},) or "
                            f"({B}, {self.ir.n_shafts}), got {r_raw.shape}"
                        )
                    if not bool(np.all((r_2d == 0) | (r_2d == 1))):
                        raise ValueError("initial_ring_states entries must be strictly in {0, 1}")
                    eff_rings_2d = np.ascontiguousarray(r_2d, dtype=np.int32)
                else:
                    assert self.ir.switch_rings is not None
                    eff_rings_2d = np.broadcast_to(
                        np.asarray(self.ir.switch_rings.initial_ring_states, dtype=np.int32)[
                            None, :
                        ],
                        (B, self.ir.n_shafts),
                    )
                synth[rev_mask] = eff_rings_2d[rev_mask]
            synth[imp_mask] = tape_init_motors[imp_mask]
            return synth

        m_raw = _parse_strict_int_array(initial_motor_states, "initial_motor_states")
        if m_raw.shape == (self.ir.n_shafts,):
            m_2d = np.broadcast_to(m_raw[None, :], (B, self.ir.n_shafts))
        elif m_raw.shape == (B, self.ir.n_shafts):
            m_2d = m_raw
        else:
            raise ValueError(
                f"initial_motor_states must have shape ({self.ir.n_shafts},) or "
                f"({B}, {self.ir.n_shafts}), got {m_raw.shape}"
            )
        if not bool(np.all((m_2d == 0) | (m_2d == 1))):
            raise ValueError("initial_motor_states entries must be strictly in {0, 1}")
        exp_motors_2d = np.ascontiguousarray(m_2d, dtype=np.int32)
        if not bool(np.array_equal(exp_motors_2d[imp_mask], tape_init_motors[imp_mask])):
            raise ValueError(
                "Explicit initial_motor_states disagrees with "
                "direction_tape.initial_motor_states on PolicyMode.IMPOSED_DIRECTION_TAPE cells"
            )
        return exp_motors_2d

    def _validate_wave2b_initial_states(
        self,
        *,
        B: int,
        sx: np.ndarray,
        pol_arr: np.ndarray,
        initial_ring_states: np.ndarray | Sequence[int] | None,
        seed_jump_copies: np.ndarray | Sequence[int] | None,
        initial_pivot_shape: np.ndarray | None,
        initial_motor_states: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[
        np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None
    ]:
        """Validate 2B.4 rank-1/rank-2 per-cell initial states upfront before CUDA or sharding."""
        init_rings_arr: np.ndarray | None = None
        if initial_ring_states is not None:
            if self.ir.switch_rings is None:
                raise ValueError(
                    "initial_ring_states requires FusedGraphIR.switch_rings to be enabled"
                )
            r_raw = _parse_strict_int_array(initial_ring_states, "initial_ring_states")
            if r_raw.shape == (self.ir.n_shafts,):
                r_2d = np.broadcast_to(r_raw[None, :], (B, self.ir.n_shafts))
            elif r_raw.shape == (B, self.ir.n_shafts):
                r_2d = r_raw
            else:
                raise ValueError(
                    f"initial_ring_states must have shape ({self.ir.n_shafts},) or "
                    f"({B}, {self.ir.n_shafts}), got {r_raw.shape}"
                )
            if not bool(np.all((r_2d == 0) | (r_2d == 1))):
                raise ValueError("initial_ring_states entries must be strictly in {0, 1}")
            init_rings_arr = np.ascontiguousarray(r_2d, dtype=np.int32)

        init_motors_arr: np.ndarray | None = None
        if initial_motor_states is not None:
            m_raw = _parse_strict_int_array(initial_motor_states, "initial_motor_states")
            if m_raw.shape == (self.ir.n_shafts,):
                m_2d = np.broadcast_to(m_raw[None, :], (B, self.ir.n_shafts))
            elif m_raw.shape == (B, self.ir.n_shafts):
                m_2d = m_raw
            else:
                raise ValueError(
                    f"initial_motor_states must have shape ({self.ir.n_shafts},) or "
                    f"({B}, {self.ir.n_shafts}), got {m_raw.shape}"
                )
            if not bool(np.all((m_2d == 0) | (m_2d == 1))):
                raise ValueError("initial_motor_states entries must be strictly in {0, 1}")
            init_motors_arr = np.ascontiguousarray(m_2d, dtype=np.int32)

            ring_pol_mask = (pol_arr == int(PolicyMode.REVERSIBLE_MARK_SWITCH)) | (
                pol_arr == int(PolicyMode.IMPOSED_DIRECTION_TAPE)
            )
            non_ring_mask = ~ring_pol_mask
            if bool(np.any(non_ring_mask)) and bool(np.any(init_motors_arr[non_ring_mask] != 0)):
                raise ValueError(
                    "Non-zero initial_motor_states requires a reversible ring policy "
                    "(REVERSIBLE_MARK_SWITCH or IMPOSED_DIRECTION_TAPE); paired-token "
                    "baseline policies must start all shafts CCW (0)"
                )
            if (
                self.ir.switch_rings is not None
                and self.ir.switch_rings.switch_table_mode != "conformational"
                and bool(np.any(ring_pol_mask))
            ):
                eff_rings_2d = (
                    init_rings_arr
                    if init_rings_arr is not None
                    else np.broadcast_to(
                        np.asarray(self.ir.switch_rings.initial_ring_states, dtype=np.int32)[
                            None, :
                        ],
                        (B, self.ir.n_shafts),
                    )
                )
                if not bool(
                    np.array_equal(init_motors_arr[ring_pol_mask], eff_rings_2d[ring_pol_mask])
                ):
                    raise ValueError(
                        "initial_motor_states must match effective initial_ring_states for cells "
                        "using REVERSIBLE_MARK_SWITCH or IMPOSED_DIRECTION_TAPE under "
                        "SwitchTableMode.DIRECTION (use SwitchTableMode.CONFORMATIONAL to "
                        "decouple initial motor direction from ring conformation)"
                    )

        seed_copies_arr: np.ndarray | None = None
        if seed_jump_copies is not None:
            if self.ir.discrete_jumps is None:
                raise ValueError(
                    "seed_jump_copies requires FusedGraphIR.discrete_jumps to be enabled"
                )
            dj = self.ir.discrete_jumps
            c_raw = _parse_strict_int_array(seed_jump_copies, "seed_jump_copies")
            if c_raw.shape == (dj.n_jump_species,):
                c_2d = np.broadcast_to(c_raw[None, :], (B, dj.n_jump_species))
            elif c_raw.shape == (B, dj.n_jump_species):
                c_2d = c_raw
            else:
                raise ValueError(
                    f"seed_jump_copies must have shape ({dj.n_jump_species},) or "
                    f"({B}, {dj.n_jump_species}), got {c_raw.shape}"
                )
            if c_2d.size > 0 and (int(np.min(c_2d)) < 0 or int(np.max(c_2d)) > _INT32_MAX):
                raise ValueError(
                    f"seed_jump_copies entries must lie in [0, {_INT32_MAX}]"
                )
            sx_2d = sx[None, :] if sx.ndim == 1 else sx
            sp_idx = dj.species_indices.astype(np.intp, copy=False)
            rem = sx_2d[:, sp_idx] - c_2d.astype(np.float64) * float(dj.molecule_quantum_uM)
            if not (bool(np.all(np.isfinite(rem))) and bool(np.all(rem > 0.0))):
                raise ValueError(
                    "seed_x - seed_jump_copies * molecule_quantum_uM must be strictly positive "
                    "for every cell and discrete jump species"
                )
            seed_copies_arr = np.ascontiguousarray(c_2d, dtype=np.int32)

        init_shape_arr: np.ndarray | None = None
        if initial_pivot_shape is not None:
            if self.ir.stokes_pivot is None:
                raise ValueError(
                    "initial_pivot_shape requires FusedGraphIR.stokes_pivot to be enabled"
                )
            sh_raw = _as_numeric_f64_array(initial_pivot_shape, "initial_pivot_shape")
            if sh_raw.shape == (2,):
                sh_2d = np.ascontiguousarray(np.broadcast_to(sh_raw, (B, 2)), dtype=np.float64)
            elif sh_raw.shape == (B, 2):
                sh_2d = sh_raw
            else:
                raise ValueError(
                    f"initial_pivot_shape must have shape (2,) or ({B}, 2), got {sh_raw.shape}"
                )
            if not bool(np.all(np.isfinite(sh_2d))):
                raise ValueError("initial_pivot_shape must contain finite values")
            if float(self.ir.stokes_pivot.viscoelastic_tau_s) <= 0.0 and bool(
                np.any(sh_2d != 0.0)
            ):
                raise ValueError(
                    "Non-zero initial_pivot_shape requires viscoelastic stokes_pivot "
                    "(viscoelastic_tau_s > 0.0)"
                )
            init_shape_arr = sh_2d

        return init_rings_arr, seed_copies_arr, init_shape_arr, init_motors_arr

    def _validate_bath_tape_and_exch(
        self,
        *,
        B: int,
        n_frames: int,
        step_ticks: int,
        exchange_ticks: int,
        bath_tape_uM: np.ndarray | None,
        bath_tape_window: tuple[int, int] | None,
        record_exch_bath: bool,
        levels: np.ndarray | None,
        world: WorldFieldParams | None,
        world_params_batch: Sequence[WorldFieldParams] | None,
        bath_uM: np.ndarray | float | None,
    ) -> tuple[np.ndarray | None, int, int, int, bool]:
        """Validate 2B.6 exchange-Hz bath_tape_uM, window, and record_exch_bath upfront."""
        if not isinstance(record_exch_bath, (bool, np.bool_)):
            raise ValueError(f"record_exch_bath must be a bool, got {record_exch_bath!r}")
        eff_rec_exch = bool(record_exch_bath)
        n_total_exch = int(n_frames) * ((int(step_ticks) // 2) // int(exchange_ticks))

        if bath_tape_uM is None:
            if bath_tape_window is not None:
                raise ValueError("bath_tape_window requires bath_tape_uM to be provided")
            return None, 0, 0, n_total_exch, eff_rec_exch

        if levels is not None:
            raise ValueError("Cannot supply both levels and bath_tape_uM; pass one or the other")

        tape_all = _as_numeric_f64_array(bath_tape_uM, "bath_tape_uM")
        if tape_all.ndim != 2 or tape_all.shape[0] != B:
            raise ValueError(
                f"bath_tape_uM must be 2D with leading dimension B={B}, got shape {tape_all.shape}"
            )
        if not (bool(np.all(np.isfinite(tape_all))) and bool(np.all(tape_all > 0.0))):
            raise ValueError("bath_tape_uM must contain finite strictly positive concentrations")

        if bath_tape_window is None:
            start_exch, end_exch = 0, n_total_exch
            if tape_all.shape != (B, n_total_exch):
                raise ValueError(
                    f"bath_tape_uM shape {tape_all.shape} != expected ({B}, {n_total_exch}) "
                    f"for full-run exchange cadence ({n_total_exch} ticks)"
                )
            tape_win = tape_all
            if (
                world is not None
                and world.field_mode == WorldFieldMode.CONSTANT
                and not np.allclose(tape_win, float(world.base), rtol=0.0, atol=1.0e-12)
            ):
                raise ValueError(
                    f"Contradictory constant world base={world.base!r} uM and full-run "
                    f"bath_tape_uM (pass world=None or explicit bath_tape_window)"
                )
            if world_params_batch is not None:
                for idx_b, wb in enumerate(world_params_batch):
                    if (
                        isinstance(wb, WorldFieldParams)
                        and wb.field_mode == WorldFieldMode.CONSTANT
                        and not np.allclose(
                            tape_win[idx_b], float(wb.base), rtol=0.0, atol=1.0e-12
                        )
                    ):
                        raise ValueError(
                            f"world_params_batch[{idx_b}]: contradictory constant world "
                            f"base={wb.base!r} uM and full-run bath_tape_uM[{idx_b}]"
                        )
            if bath_uM is not None:
                b0 = (
                    np.full(B, float(bath_uM), dtype=np.float64)
                    if np.ndim(bath_uM) == 0 and not isinstance(bath_uM, (bool, np.bool_))
                    else _as_numeric_f64_array(bath_uM, "bath_uM")
                )
                if b0.shape != (B,) or not np.allclose(b0, tape_win[:, 0], rtol=0.0, atol=1.0e-12):
                    raise ValueError(
                        "Contradictory bath_uM and bath_tape_uM[:, 0] initial concentrations"
                    )
        else:
            if (
                isinstance(bath_tape_window, (str, bytes))
                or not isinstance(bath_tape_window, Sequence)
                or len(bath_tape_window) != 2
            ):
                raise ValueError(
                    "bath_tape_window must be a 2-tuple (start_exch, end_exch), "
                    f"got {bath_tape_window!r}"
                )
            s_raw, e_raw = bath_tape_window[0], bath_tape_window[1]
            for nm, val in (("start_exch", s_raw), ("end_exch", e_raw)):
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                    raise ValueError(
                        f"bath_tape_window {nm} must be an integer, got {val!r}"
                    )
            start_exch, end_exch = int(s_raw), int(e_raw)
            if not (0 <= start_exch <= end_exch <= n_total_exch):
                raise ValueError(
                    f"bath_tape_window=({start_exch}, {end_exch}) violates "
                    f"0 <= start_exch <= end_exch <= n_total_exch ({n_total_exch})"
                )
            win_len = end_exch - start_exch
            if tape_all.shape == (B, win_len):
                tape_win = tape_all
            elif tape_all.shape == (B, n_total_exch):
                tape_win = np.ascontiguousarray(tape_all[:, start_exch:end_exch], dtype=np.float64)
            else:
                raise ValueError(
                    f"bath_tape_uM shape {tape_all.shape} != expected ({B}, {win_len}) "
                    f"for window ({start_exch}, {end_exch}) or full length ({B}, {n_total_exch})"
                )
            if win_len == 0:
                return None, start_exch, end_exch, n_total_exch, eff_rec_exch

        return tape_win, start_exch, end_exch, n_total_exch, eff_rec_exch

    def _validate_sample_frames(
        self,
        *,
        n_frames: int,
        eff_track_extents: bool,
        sample_frames: Sequence[int] | np.ndarray | None,
        sample_fields: Sequence[str] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, tuple[str, ...], int]:
        """Validate 2B.6 zero-SMEM sparse sample_frames & opt-in sample_fields upfront."""
        if sample_frames is None:
            if sample_fields is not None:
                raise ValueError("sample_fields requires sample_frames to be specified")
            return None, None, (), 0
        if isinstance(sample_frames, (str, bytes)):
            raise ValueError("sample_frames must be a 1D sequence/array of frame indices")
        sf_i64 = _parse_strict_int_array(sample_frames, "sample_frames")
        if sf_i64.ndim != 1 or sf_i64.size == 0:
            raise ValueError(
                f"sample_frames must be a non-empty 1D integer sequence, got shape {sf_i64.shape}"
            )
        if int(sf_i64[0]) < 0 or int(sf_i64[-1]) > int(n_frames) or int(np.min(sf_i64)) < 0 or int(
            np.max(sf_i64)
        ) > int(n_frames):
            raise ValueError(
                f"sample_frames indices must lie within [0, {int(n_frames)}]"
            )
        if sf_i64.size > 1 and not bool(np.all(sf_i64[1:] > sf_i64[:-1])):
            raise ValueError(
                "sample_frames must be strictly increasing with no duplicates"
            )
        sf_arr = np.ascontiguousarray(sf_i64, dtype=np.int32)
        slot_map = np.full(int(n_frames) + 1, -1, dtype=np.int32)
        slot_map[sf_arr] = np.arange(sf_arr.size, dtype=np.int32)

        if sample_fields is None:
            fields_list: list[str] = ["view", "delta", "x", "cycles"]
            if eff_track_extents:
                fields_list.append("extents")
            if self.ir.switch_rings is not None:
                fields_list.append("rings")
            if self.ir.discrete_jumps is not None:
                fields_list.append("copies")
            if self.ir.stokes_pivot is not None:
                fields_list.extend(("tangent", "pivot_shape"))
            eff_fields = tuple(fields_list)
        else:
            if isinstance(sample_fields, (str, bytes)) or not isinstance(sample_fields, Sequence):
                raise ValueError("sample_fields must be a non-empty sequence of field names")
            if len(sample_fields) == 0:
                raise ValueError("sample_fields must be non-empty when provided")
            seen: set[str] = set()
            fields_out: list[str] = []
            for f_nm in sample_fields:
                if not isinstance(f_nm, str) or f_nm not in _VALID_SAMPLE_FIELDS:
                    raise ValueError(
                        f"Unknown sample_fields entry {f_nm!r}; valid fields: "
                        f"{_VALID_SAMPLE_FIELDS!r}"
                    )
                if f_nm in seen:
                    raise ValueError(f"Duplicate sample_fields entry {f_nm!r}")
                seen.add(f_nm)
                if f_nm == "extents" and not eff_track_extents:
                    raise ValueError(
                        "sample_fields entry 'extents' requires track_extents=True"
                    )
                if f_nm == "rings" and self.ir.switch_rings is None:
                    raise ValueError(
                        "sample_fields entry 'rings' requires FusedGraphIR.switch_rings"
                    )
                if f_nm == "copies" and self.ir.discrete_jumps is None:
                    raise ValueError(
                        "sample_fields entry 'copies' requires FusedGraphIR.discrete_jumps"
                    )
                if f_nm in ("tangent", "pivot_shape") and self.ir.stokes_pivot is None:
                    raise ValueError(
                        f"sample_fields entry {f_nm!r} requires FusedGraphIR.stokes_pivot"
                    )
                fields_out.append(f_nm)
            eff_fields = tuple(fields_out)

        view_width = 51 + 3 * self.ir.n_shafts
        n_jump_sp = (
            int(self.ir.discrete_jumps.n_jump_species)
            if self.ir.discrete_jumps is not None
            else 0
        )
        bytes_per_sample = 0
        if "view" in eff_fields:
            bytes_per_sample += 8 * view_width
        if "delta" in eff_fields:
            bytes_per_sample += 8 * self.ir.n_pools
        if "x" in eff_fields:
            bytes_per_sample += 8 * self.ir.n_internal
        if "rings" in eff_fields:
            bytes_per_sample += 4 * self.ir.n_shafts
        if "copies" in eff_fields:
            bytes_per_sample += 4 * n_jump_sp
        if "cycles" in eff_fields:
            bytes_per_sample += 8 * self.ir.n_cycles
        if "extents" in eff_fields:
            bytes_per_sample += 8 * self.ir.n_reactions
        if "tangent" in eff_fields:
            bytes_per_sample += 8 * 3
        if "pivot_shape" in eff_fields:
            bytes_per_sample += 8 * 2
        return sf_arr, slot_map, eff_fields, bytes_per_sample

    def _validate_hook_run_options(
        self,
        pol_arr: np.ndarray,
        *,
        max_jump_log: int = 0,
        record_direction_tape: bool = False,
        max_thinned_log: int = 0,
        decoupled_native_ring: bool = False,
        adaptive_substep: AdaptiveSubstepConfig | None = None,
    ) -> tuple[int, bool, int, bool, AdaptiveSubstepConfig | None]:
        """Upfront fail-closed validation of Hook C/D & Stage 3 options before uploads or shards."""
        if isinstance(max_jump_log, (bool, np.bool_)) or not isinstance(
            max_jump_log, (int, np.integer)
        ):
            raise ValueError(f"max_jump_log must be a non-negative integer, got {max_jump_log!r}")
        eff_max_jump_log = int(max_jump_log)
        if eff_max_jump_log < 0:
            raise ValueError(f"max_jump_log must be >= 0, got {eff_max_jump_log!r}")
        if eff_max_jump_log > 0 and self.ir.discrete_jumps is None:
            raise ValueError(
                "max_jump_log > 0 requires FusedGraphIR.discrete_jumps to be enabled"
            )

        if not isinstance(record_direction_tape, (bool, np.bool_)):
            raise ValueError(
                f"record_direction_tape must be a bool, got {record_direction_tape!r}"
            )
        eff_record_dir_tape = bool(record_direction_tape)
        if eff_record_dir_tape:
            if self.ir.switch_rings is None:
                raise ValueError(
                    "record_direction_tape=True requires FusedGraphIR.switch_rings to be enabled"
                )
            ring_pol_mask = (pol_arr == int(PolicyMode.REVERSIBLE_MARK_SWITCH)) | (
                pol_arr == int(PolicyMode.IMPOSED_DIRECTION_TAPE)
            )
            if not bool(np.all(ring_pol_mask)):
                raise ValueError(
                    "record_direction_tape=True requires every cell policy to be "
                    "PolicyMode.REVERSIBLE_MARK_SWITCH or PolicyMode.IMPOSED_DIRECTION_TAPE"
                )

        if isinstance(max_thinned_log, (bool, np.bool_)) or not isinstance(
            max_thinned_log, (int, np.integer)
        ):
            raise ValueError(
                f"max_thinned_log must be a non-negative integer, got {max_thinned_log!r}"
            )
        eff_max_thinned_log = int(max_thinned_log)
        if eff_max_thinned_log < 0:
            raise ValueError(f"max_thinned_log must be >= 0, got {eff_max_thinned_log!r}")
        if eff_max_thinned_log > 0 and self.ir.switch_rings is None:
            raise ValueError(
                "max_thinned_log > 0 requires FusedGraphIR.switch_rings to be enabled"
            )

        if not isinstance(decoupled_native_ring, (bool, np.bool_)):
            raise ValueError(
                f"decoupled_native_ring must be a bool, got {decoupled_native_ring!r}"
            )
        eff_decoupled_native = bool(decoupled_native_ring)
        if eff_decoupled_native and self.ir.switch_rings is None:
            raise ValueError(
                "decoupled_native_ring=True requires FusedGraphIR.switch_rings to be enabled"
            )

        if adaptive_substep is not None:
            if not isinstance(adaptive_substep, AdaptiveSubstepConfig):
                raise ValueError(
                    "adaptive_substep must be an AdaptiveSubstepConfig or None, "
                    f"got {type(adaptive_substep).__name__}"
                )
            sub_errs = adaptive_substep.verify()
            if sub_errs:
                raise ValueError("Invalid adaptive_substep: " + "; ".join(sub_errs))

        return (
            eff_max_jump_log,
            eff_record_dir_tape,
            eff_max_thinned_log,
            eff_decoupled_native,
            adaptive_substep,
        )

    def run_trajectories(
        self,
        *,
        keys: Sequence[int] | np.ndarray,
        signs: Sequence[int] | np.ndarray,
        policies: Sequence[int | str | PolicyMode] | np.ndarray,
        world: WorldFieldParams | None = None,
        world_params_batch: Sequence[WorldFieldParams] | None = None,
        seconds: float = 25.0,
        physics: int = 1,
        bath: int = 1,
        chemistry: int = 2,
        bath_uM: np.ndarray | float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        initial_ring_states: np.ndarray | Sequence[int] | None = None,
        initial_motor_states: np.ndarray | Sequence[int] | None = None,
        seed_jump_copies: np.ndarray | Sequence[int] | None = None,
        imposed: np.ndarray | None = None,
        levels: np.ndarray | None = None,
        bath_tape_uM: np.ndarray | None = None,
        bath_tape_window: tuple[int, int] | None = None,
        record_exch_bath: bool = False,
        chebyshev_tables: Sequence[ChebyshevPolicyTable] | None = None,
        table_ids: Sequence[int] | np.ndarray | None = None,
        precomputed_tapes: PrecomputedTapeInput | None = None,
        tape_spec: PhiloxTapeSpec | None = None,
        proposal_bound_rate_s: float | None = None,
        exit_bound_rate_s: float | None = None,
        direction_tape: DirectionTapeInput | None = None,
        record_direction_tape: bool = False,
        decoupled_native_ring: bool = False,
        allow_cross_schedule_intervention: bool = False,
        adaptive_substep: AdaptiveSubstepConfig | None = None,
        max_thinned_log: int = 0,
        record_events: bool | None = None,
        kernel_mode: int | str = "auto",
        track_extents: bool | None = None,
        exact_log: bool = False,
        issues_per_node: int = 0,
        use_cuda_graph: bool = True,
        threads_per_block: int = 64,
        record_frames: bool | None = None,
        record_exposure_frames: bool | None = None,
        record_command_schedules: bool | None = None,
        recording_policy: RecordingPolicy | None = None,
        tier: str | None = None,
        recording: str | None = None,
        base_tier: str | None = None,
        viz_stride: int | None = None,
        viz_hz: float | None = None,
        viz_channels: Sequence[str] | None = None,
        channel_mask: Mapping[str, bool] | int | None = None,
        accumulate_rotor_phases: bool | None = None,
        capture_discrete_events: bool | None = None,
        max_switch_events: int | None = None,
        sample_frames: Sequence[int] | np.ndarray | None = None,
        sample_fields: Sequence[str] | None = None,
        initial_tangents: np.ndarray | None = None,
        initial_tangent: np.ndarray | None = None,
        initial_pivot_shape: np.ndarray | None = None,
        max_jump_log: int = 0,
        max_batch_chunk: int | None = None,
        device_id: int | None = None,
        _allow_per_cell_bath_override: bool = False,
    ) -> BatchResult:
        """Run a batch of B independent coupled trajectories on GPU."""
        t_outer0 = time.perf_counter()
        n_issues, n_frames, step_ticks, exchange_ticks, h_phys = validate_clocks(
            seconds, physics, bath, chemistry
        )
        if threads_per_block <= 0 or threads_per_block > 1024:
            raise ValueError(f"threads_per_block must be in [1, 1024], got {threads_per_block!r}")

        (
            pol_obj,
            resolved_tier,
            eff_track_extents,
            eff_record_frames,
            eff_record_events,
            eff_record_exp_frames,
            eff_accum_phases,
            eff_capture_switches,
            eff_record_cmd_schedules,
        ) = _resolve_run_recording(
            recording_policy=recording_policy,
            tier=tier,
            recording=recording,
            base_tier=base_tier,
            viz_stride=viz_stride,
            viz_hz=viz_hz,
            viz_channels=viz_channels,
            channel_mask=channel_mask,
            accumulate_rotor_phases=accumulate_rotor_phases,
            capture_discrete_events=capture_discrete_events,
            track_extents=track_extents,
            record_frames=record_frames,
            record_events=record_events,
            record_exposure_frames=record_exposure_frames,
            record_command_schedules=record_command_schedules,
        )

        keys_arr = np.ascontiguousarray(keys, dtype=np.uint64)
        if keys_arr.ndim != 1 or keys_arr.shape[0] <= 0:
            raise ValueError("Batch size B must be positive and keys must be 1D")
        B = int(keys_arr.shape[0])

        signs_arr = np.ascontiguousarray(signs, dtype=np.int32)
        if signs_arr.shape != (B,):
            raise ValueError(f"signs shape {signs_arr.shape} != ({B},)")

        pol_arr = np.ascontiguousarray(
            [int(parse_policy_mode(p)) for p in policies], dtype=np.int32
        )
        if pol_arr.shape != (B,):
            raise ValueError(f"policies shape {pol_arr.shape} != ({B},)")

        (
            eff_max_jump_log,
            eff_record_dir_tape,
            eff_max_thinned_log,
            eff_decoupled_native,
            eff_adaptive,
        ) = self._validate_hook_run_options(
            pol_arr,
            max_jump_log=max_jump_log,
            record_direction_tape=record_direction_tape,
            max_thinned_log=max_thinned_log,
            decoupled_native_ring=decoupled_native_ring,
            adaptive_substep=adaptive_substep,
        )

        (
            bath_tape_arr,
            bt_start,
            bt_end,
            n_total_exch,
            eff_record_exch_bath,
        ) = self._validate_bath_tape_and_exch(
            B=B,
            n_frames=n_frames,
            step_ticks=step_ticks,
            exchange_ticks=exchange_ticks,
            bath_tape_uM=bath_tape_uM,
            bath_tape_window=bath_tape_window,
            record_exch_bath=record_exch_bath,
            levels=levels,
            world=world,
            world_params_batch=world_params_batch,
            bath_uM=bath_uM,
        )
        is_full_bath_tape = bath_tape_arr is not None and bath_tape_window is None

        (
            wspec,
            bath_arr,
            sx,
            sd,
            imposed_arr,
            levels_arr,
            tids_arr,
            eff_proposal_bound,
            eff_exit_bound,
            dir_tape_list,
            worlds_batch_arr,
        ) = self._validate_inputs(
            B=B,
            n_issues=n_issues,
            n_frames=n_frames,
            world=world,
            bath_uM=None if is_full_bath_tape else bath_uM,
            signs_arr=signs_arr,
            seed_x=seed_x,
            seed_delta=seed_delta,
            pol_arr=pol_arr,
            imposed=imposed,
            levels=levels,
            chebyshev_tables=chebyshev_tables,
            table_ids=table_ids,
            precomputed_tapes=precomputed_tapes,
            tape_spec=tape_spec,
            proposal_bound_rate_s=proposal_bound_rate_s,
            exit_bound_rate_s=exit_bound_rate_s,
            direction_tape=direction_tape,
            allow_per_cell_bath_override=_allow_per_cell_bath_override,
            keys_arr=keys_arr,
            allow_cross_schedule_intervention=allow_cross_schedule_intervention,
            world_params_batch=world_params_batch,
            decoupled_native_ring=eff_decoupled_native,
            step_ticks=step_ticks,
            h_phys=h_phys,
        )
        if is_full_bath_tape:
            assert bath_tape_arr is not None
            bath_arr = np.ascontiguousarray(bath_tape_arr[:, 0], dtype=np.float64)

        eff_init_motors_arg = self._resolve_direction_tape_initial_motors(
            B=B,
            pol_arr=pol_arr,
            direction_tape=direction_tape,
            initial_ring_states=initial_ring_states,
            initial_motor_states=initial_motor_states,
        )
        init_rings_arr, seed_copies_arr, init_shape_arr, init_motors_arr = (
            self._validate_wave2b_initial_states(
                B=B,
                sx=sx,
                pol_arr=pol_arr,
                initial_ring_states=initial_ring_states,
                seed_jump_copies=seed_jump_copies,
                initial_pivot_shape=initial_pivot_shape,
                initial_motor_states=eff_init_motors_arg,
            )
        )
        sf_arr, sample_slot_map, eff_sample_fields, sample_bytes_per_frame = (
            self._validate_sample_frames(
                n_frames=n_frames,
                eff_track_extents=eff_track_extents,
                sample_frames=sample_frames,
                sample_fields=sample_fields,
            )
        )

        # Resolve decimated viz layout & switch capacity before chunking (fail closed on bad args)
        eff_viz_stride = 0
        viz_ch_names: tuple[str, ...] | None = None
        viz_col_ids: np.ndarray | None = None
        viz_times_s: np.ndarray | None = None
        if pol_obj is not None and pol_obj.tier == "viz":
            eff_viz_stride, viz_ch_names, viz_col_ids, viz_times_s = resolve_viz_channel_layout(
                pol_obj, self.ir.n_shafts, n_frames
            )
        n_viz_ch = len(viz_ch_names) if viz_ch_names is not None else 0

        eff_max_sw = 0
        if eff_capture_switches:
            eff_max_sw = (
                int(max_switch_events)
                if max_switch_events is not None
                else max(
                    64,
                    int(math.ceil(float(seconds) * self.ir.n_shafts * eff_proposal_bound)),
                )
            )
            if eff_max_sw <= 0:
                raise ValueError(f"max_switch_events must be positive, got {eff_max_sw!r}")

        eff_init_tan_in = _resolve_initial_tangents_arg(initial_tangents, initial_tangent)
        init_tan_arr = self._validate_initial_tangents(
            eff_init_tan_in, B, keys_arr, precomputed_tapes
        )

        world_arr = np.ascontiguousarray(wspec.to_c_array(), dtype=np.float64)
        dev = self.device_id if device_id is None else int(device_id)
        dev_info = self._get_cached_device_info(dev)
        eff_auto_warp = self.effective_auto_warp_max_batch(dev)
        km = resolve_kernel_mode(
            B,
            kernel_mode,
            auto_warp_max_batch=eff_auto_warp,
            has_discrete_jumps=(self.ir.discrete_jumps is not None),
        )

        # Duration- & recording-tier-aware L2/VRAM batch chunking
        l2_bytes = dev_info.l2_cache_bytes or self.tc.arch_profile.l2_cache_bytes
        est_marks_per_cell: int | None = None
        if precomputed_tapes is not None:
            _, marks_in, _, _, _, _ = _unpack_precomputed_tapes(precomputed_tapes)
            tot_pre = sum(len(m) for m in marks_in)
            est_marks_per_cell = int(math.ceil(1.1 * tot_pre / max(B, 1)))
        fixed_vram_bytes = 0
        if chebyshev_tables and np.any(pol_arr == int(PolicyMode.CHEBYSHEV_LOOKUP)):
            n_tab_est = len(chebyshev_tables)
            fixed_vram_bytes = (
                n_tab_est * (2 * 16 * 8 + 1) * (n_issues + 1) * self.ir.n_shafts + 38 * 8
            )
        coupled_lut_bytes = (
            int(self.ir.coupled_activity_lut.coeffs.nbytes)
            if (
                self.ir.coupled_activity_lut is not None
                and self.ir.coupled_activity_lut.coeffs is not None
            )
            else 0
        )
        n_jump_ch = (
            int(self.ir.discrete_jumps.total_jump_channels)
            if self.ir.discrete_jumps is not None
            else 0
        )
        n_jump_sp = (
            int(self.ir.discrete_jumps.n_jump_species)
            if self.ir.discrete_jumps is not None
            else 0
        )
        switch_ring_bytes = (
            int(self.ir.switch_rings.nbytes) if self.ir.switch_rings is not None else 0
        )
        has_refresh_q = bool(
            self.ir.switch_rings is not None
            and self.ir.switch_rings.refresh_streams_per_shaft > 0
        )

        chunk_plan = plan_l2_batch_chunk(
            self.ir.n_internal,
            self.ir.n_ports,
            self.ir.n_pools,
            self.ir.n_cycles,
            self.ir.n_reactions,
            self.ir.n_shafts,
            B,
            l2_cache_bytes=l2_bytes,
            track_extents=eff_track_extents,
            sm_count=dev_info.sm_count or 58,
            threads_per_block=int(threads_per_block),
            total_global_mem_bytes=dev_info.total_global_mem_bytes,
            n_issues=n_issues,
            n_frames=n_frames,
            record_frames=eff_record_frames,
            record_events=eff_record_events,
            record_exposure_frames=eff_record_exp_frames,
            record_command_schedules=eff_record_cmd_schedules,
            viz_stride=eff_viz_stride,
            n_viz_channels=n_viz_ch,
            max_switch_events=eff_max_sw,
            accumulate_rotor_phases=eff_accum_phases,
            has_imposed=imposed_arr is not None,
            has_levels=levels_arr is not None,
            proposal_bound_rate_s=eff_proposal_bound,
            exit_bound_rate_s=eff_exit_bound,
            marks_per_cell=est_marks_per_cell,
            fixed_vram_bytes=fixed_vram_bytes,
            coupled_lut_bytes=coupled_lut_bytes,
            switch_ring_bytes=switch_ring_bytes,
            n_jump_channels=n_jump_ch,
            n_jump_species=n_jump_sp,
            max_jump_log=eff_max_jump_log,
            max_thinned_log=eff_max_thinned_log,
            has_stokes_pivot=self.ir.stokes_pivot is not None,
            has_switch_rings=self.ir.switch_rings is not None,
            has_refresh_queue=has_refresh_q,
            has_direction_tape=(dir_tape_list is not None or eff_record_dir_tape),
            kernel_mode=km,
            is_rk3_simpson=bool(
                self.ir.discrete_jumps is not None
                and self.ir.discrete_jumps.chemistry_integrator == "rk3_simpson"
            ),
            has_world_params_batch=worlds_batch_arr is not None,
            n_sample_frames=0 if sf_arr is None else int(sf_arr.size),
            sample_bytes_per_frame_per_cell=sample_bytes_per_frame,
            bath_tape_len=0 if bath_tape_arr is None else int(bath_tape_arr.shape[1]),
            record_exch_bath=eff_record_exch_bath,
            n_total_exch=n_total_exch,
            has_native_direction_tape=bool(eff_decoupled_native and eff_record_dir_tape),
        )
        if max_batch_chunk is None:
            eff_chunk = chunk_plan.chunk_size if chunk_plan.n_chunks > 1 else 0
        else:
            eff_chunk = int(max_batch_chunk)
            if eff_chunk < 0:
                raise ValueError(f"max_batch_chunk must be >= 0 or None, got {max_batch_chunk!r}")

        if eff_chunk > 0 and B > eff_chunk:
            parts: list[BatchResult] = []
            idx_groups: list[np.ndarray] = []
            for s0 in range(0, B, eff_chunk):
                s1 = min(s0 + eff_chunk, B)
                idx = np.arange(s0, s1, dtype=np.int64)
                idx_groups.append(idx)
                sub_tables, sub_tids = _slice_tables_for_indices(
                    chebyshev_tables, tids_arr, idx, pol_arr=pol_arr
                )
                sub_tapes = _slice_precomputed_tapes(precomputed_tapes, idx)
                sub_dir_tape = _slice_direction_tapes(direction_tape, idx)
                sub_worlds = _slice_world_params_batch(world_params_batch, idx)
                parts.append(
                    self.run_trajectories(
                        keys=keys_arr[idx],
                        signs=signs_arr[idx],
                        policies=pol_arr[idx],
                        world=world,
                        world_params_batch=sub_worlds,
                        seconds=seconds,
                        physics=physics,
                        bath=bath,
                        chemistry=chemistry,
                        bath_uM=bath_arr[idx] if bath_uM is not None else None,
                        seed_x=sx[idx] if sx.ndim == 2 else sx,
                        seed_delta=sd[idx] if sd.ndim == 2 else sd,
                        initial_ring_states=(
                            init_rings_arr[idx] if init_rings_arr is not None else None
                        ),
                        initial_motor_states=(
                            init_motors_arr[idx] if init_motors_arr is not None else None
                        ),
                        seed_jump_copies=(
                            seed_copies_arr[idx] if seed_copies_arr is not None else None
                        ),
                        imposed=imposed_arr[idx] if imposed_arr is not None else None,
                        levels=levels_arr[idx] if levels_arr is not None else None,
                        bath_tape_uM=bath_tape_arr[idx] if bath_tape_arr is not None else None,
                        bath_tape_window=(
                            (None if bath_tape_window is None else (bt_start, bt_end))
                            if bath_tape_arr is not None
                            else None
                        ),
                        record_exch_bath=eff_record_exch_bath,
                        chebyshev_tables=sub_tables,
                        table_ids=sub_tids,
                        precomputed_tapes=sub_tapes,
                        tape_spec=tape_spec,
                        proposal_bound_rate_s=proposal_bound_rate_s,
                        exit_bound_rate_s=exit_bound_rate_s,
                        direction_tape=sub_dir_tape,
                        record_direction_tape=eff_record_dir_tape,
                        decoupled_native_ring=eff_decoupled_native,
                        allow_cross_schedule_intervention=allow_cross_schedule_intervention,
                        adaptive_substep=eff_adaptive,
                        max_thinned_log=eff_max_thinned_log,
                        record_events=eff_record_events,
                        kernel_mode=km,
                        track_extents=eff_track_extents,
                        exact_log=exact_log,
                        issues_per_node=issues_per_node,
                        use_cuda_graph=use_cuda_graph,
                        threads_per_block=threads_per_block,
                        record_frames=eff_record_frames,
                        record_exposure_frames=eff_record_exp_frames,
                        record_command_schedules=eff_record_cmd_schedules,
                        recording_policy=pol_obj,
                        max_switch_events=max_switch_events,
                        sample_frames=sf_arr,
                        sample_fields=eff_sample_fields if sf_arr is not None else None,
                        initial_tangents=init_tan_arr[idx] if init_tan_arr is not None else None,
                        initial_pivot_shape=(
                            init_shape_arr[idx] if init_shape_arr is not None else None
                        ),
                        max_jump_log=eff_max_jump_log,
                        max_batch_chunk=0,
                        device_id=dev,
                        _allow_per_cell_bath_override=_allow_per_cell_bath_override,
                    )
                )
            outer_wall_ms = (time.perf_counter() - t_outer0) * 1000.0
            return _reassemble_results(
                parts, idx_groups, B, outer_wall_ms=outer_wall_ms, parallel_wall=False
            )

        t_prep0 = time.perf_counter()
        use_gpu_philox = 0
        philox_params_arr: np.ndarray | None = None
        max_marks_per_shaft = 2048
        headings: np.ndarray | None = None
        marks_flat: np.ndarray | None = None
        offsets: np.ndarray | None = None
        kicks: np.ndarray | None = None
        noise: np.ndarray | None = None
        total_marks = 0

        if precomputed_tapes is not None:
            headings, marks_list, kicks, noise, _, _ = _unpack_precomputed_tapes(precomputed_tapes)
            headings = np.ascontiguousarray(headings, dtype=np.float64)
            kicks = np.ascontiguousarray(kicks, dtype=np.float64)
            noise = np.ascontiguousarray(noise, dtype=np.float64)
            offsets = np.zeros(B + 1, dtype=np.int32)
            running_marks = 0
            for b, m_b in enumerate(marks_list):
                running_marks += len(m_b)
                offsets[b + 1] = running_marks
            total_marks = int(offsets[-1])
            non_empty = [m for m in marks_list if len(m) > 0]
            marks_flat = (
                np.ascontiguousarray(np.vstack(non_empty), dtype=np.float64)
                if total_marks > 0
                else np.zeros((1, 7), dtype=np.float64)
            )
        else:
            tspec = tape_spec or PhiloxTapeSpec(
                bound_rate_s=eff_proposal_bound,
                exit_bound_rate_s=eff_exit_bound,
                n_shafts=self.ir.n_shafts,
            )
            self._validate_tape_spec(tspec)
            if eff_record_events or eff_record_dir_tape:
                tapes_gen = self.generate_tapes_gpu(
                    keys_arr, seconds, tspec, device_id=dev
                )
                headings = tapes_gen.headings
                marks_list = tapes_gen.marks
                kicks = tapes_gen.kicks
                noise = tapes_gen.noise
                offsets = np.zeros(B + 1, dtype=np.int32)
                for b, m_b in enumerate(marks_list):
                    offsets[b + 1] = offsets[b] + len(m_b)
                total_marks = int(offsets[-1])
                non_empty = [m for m in marks_list if len(m) > 0]
                marks_flat = (
                    np.ascontiguousarray(np.vstack(non_empty), dtype=np.float64)
                    if total_marks > 0
                    else np.zeros((1, 7), dtype=np.float64)
                )
            else:
                use_gpu_philox = 1
                max_marks_per_shaft = tspec.max_marks_per_shaft
                philox_params_arr = np.array(
                    [
                        eff_proposal_bound,
                        tspec.mean_cw_duration_s,
                        tspec.mean_turn_angle_rad,
                        tspec.turn_angle_spread_rad,
                        tspec.noise_sigma,
                        tspec.noise_tau_s,
                        tspec.issue_dt_s,
                    ],
                    dtype=np.float64,
                )

        # Flatten direction_tape CSR input (if supplied)
        dir_tape_flat: np.ndarray | None = None
        dir_tape_offsets: np.ndarray | None = None
        if dir_tape_list is not None:
            dir_tape_offsets = np.zeros(B + 1, dtype=np.int32)
            for b, dt_b in enumerate(dir_tape_list):
                dir_tape_offsets[b + 1] = dir_tape_offsets[b] + int(dt_b.shape[0])
            tot_dt = int(dir_tape_offsets[-1])
            non_empty_dt = [d for d in dir_tape_list if d.size > 0]
            dir_tape_flat = (
                np.ascontiguousarray(np.concatenate(non_empty_dt), dtype=np.int32)
                if tot_dt > 0
                else np.zeros(1, dtype=np.int32)
            )

        has_levels = (
            np.ones(B, dtype=np.int32)
            if levels_arr is not None
            else np.zeros(B, dtype=np.int32)
        )

        # Slice tables locally to only those actually referenced by this launch
        n_tables = 0
        n_grid = n_nodes = n_weights = n_data = n_values = n_same = None
        n_upper = 0.0
        if chebyshev_tables:
            idx_all = np.arange(B, dtype=np.int64)
            used_tables, local_tids = _slice_tables_for_indices(
                chebyshev_tables, tids_arr, idx_all, pol_arr=pol_arr
            )
            if used_tables is not None and local_tids is not None:
                table_ids_arr = local_tids
                n_tables = len(used_tables)
                n_grid = np.ascontiguousarray(used_tables[0].grid, dtype=np.float64)
                n_nodes = np.ascontiguousarray(used_tables[0].nodes, dtype=np.float64)
                n_weights = np.ascontiguousarray(used_tables[0].weights, dtype=np.float64)
                n_upper = float(used_tables[0].upper)
                n_data = np.ascontiguousarray(
                    np.stack([t.data for t in used_tables], axis=0), dtype=np.float64
                )
                n_values = np.ascontiguousarray(
                    np.stack([t.values for t in used_tables], axis=0), dtype=np.float64
                )
                n_same = np.ascontiguousarray(
                    np.stack([t.same.astype(np.uint8) for t in used_tables], axis=0),
                    dtype=np.uint8,
                )
            else:
                table_ids_arr = np.zeros(B, dtype=np.int32)
        else:
            table_ids_arr = (
                tids_arr if tids_arr is not None else np.zeros(B, dtype=np.int32)
            )

        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        view_width = 51 + 3 * self.ir.n_shafts
        event_width = 20 + 2 * self.ir.n_shafts
        events_flat = (
            np.full((max(total_marks, 1), event_width), np.nan, dtype=np.float64)
            if (eff_record_events and not use_gpu_philox)
            else None
        )
        proposed = (
            np.empty((B, n_issues + 1, self.ir.n_shafts), dtype=np.float64)
            if eff_record_cmd_schedules
            else None
        )
        applied = (
            np.empty((B, n_issues + 1, self.ir.n_shafts), dtype=np.float64)
            if eff_record_cmd_schedules
            else None
        )
        frames_low = (
            np.empty((B, n_frames + 1), dtype=np.float64) if eff_record_exp_frames else None
        )
        final_view = np.empty((B, view_width), dtype=np.float64)
        final_delta = np.empty((B, self.ir.n_pools), dtype=np.float64)
        final_x = np.empty((B, self.ir.n_internal), dtype=np.float64)
        final_cycles = np.empty((B, self.ir.n_cycles), dtype=np.float64)
        final_extents = (
            np.empty((B, self.ir.n_reactions), dtype=np.float64) if eff_track_extents else None
        )
        final_heat = np.empty((B, 3), dtype=np.float64)
        final_low = np.empty(B, dtype=np.float64)
        err_codes = np.empty(B, dtype=np.int32)
        timings_arr = np.zeros(4, dtype=np.float64)

        if eff_record_frames:
            frames_view = np.empty((B, n_frames + 1, view_width), dtype=np.float64)
            frames_delta = np.empty((B, n_frames + 1, self.ir.n_pools), dtype=np.float64)
            frames_x = np.empty((B, n_frames + 1, self.ir.n_internal), dtype=np.float64)
            frames_cycles = np.empty((B, n_frames + 1, self.ir.n_cycles), dtype=np.float64)
            frames_extents = (
                np.empty((B, n_frames + 1, self.ir.n_reactions), dtype=np.float64)
                if eff_track_extents
                else None
            )
        else:
            frames_view = frames_delta = frames_x = frames_cycles = frames_extents = None

        viz_frames: np.ndarray | None = None
        if eff_viz_stride > 0 and viz_times_s is not None:
            viz_frames = np.empty((B, len(viz_times_s), n_viz_ch), dtype=np.float64)

        sw_events_buf: np.ndarray | None = None
        sw_counts_buf: np.ndarray | None = None
        if eff_capture_switches:
            sw_events_buf = np.empty((B, eff_max_sw, 4), dtype=np.float64)
            sw_counts_buf = np.zeros(B, dtype=np.int32)

        final_rotor_phases = (
            np.empty((B, self.ir.n_shafts + 1), dtype=np.float64) if eff_accum_phases else None
        )
        final_pivot_aux = (
            np.empty((B, 4), dtype=np.float64) if self.ir.stokes_pivot is not None else None
        )
        final_jump_stats = (
            np.empty((B, 4), dtype=np.float64) if self.ir.discrete_jumps is not None else None
        )
        final_jump_copies = (
            np.empty((B, self.ir.discrete_jumps.n_jump_species), dtype=np.int32)
            if self.ir.discrete_jumps is not None
            else None
        )
        jump_log_buf: np.ndarray | None = None
        jump_log_counts: np.ndarray | None = None
        jump_log_overflow: np.ndarray | None = None
        if self.ir.discrete_jumps is not None and eff_max_jump_log > 0:
            jump_log_buf = np.empty((B, eff_max_jump_log, 2), dtype=np.float64)
            jump_log_counts = np.zeros(B, dtype=np.int32)
            jump_log_overflow = np.zeros(B, dtype=np.int32)

        final_switch_stats = (
            np.empty((B, 5), dtype=np.float64) if self.ir.switch_rings is not None else None
        )
        final_ring_states = (
            np.empty((B, self.ir.n_shafts), dtype=np.int32)
            if self.ir.switch_rings is not None
            else None
        )
        final_native_ring_states = (
            np.empty((B, self.ir.n_shafts), dtype=np.int32)
            if (self.ir.switch_rings is not None and eff_decoupled_native)
            else None
        )
        dir_tape_out_flat: np.ndarray | None = None
        max_dir_tape_out = 0
        if eff_record_dir_tape:
            max_dir_tape_out = max(total_marks, 1)
            dir_tape_out_flat = np.zeros(max_dir_tape_out, dtype=np.int32)

        native_dir_tape_out_flat: np.ndarray | None = None
        max_native_dir_tape_out = 0
        if eff_record_dir_tape and eff_decoupled_native:
            max_native_dir_tape_out = max(total_marks, 1)
            native_dir_tape_out_flat = np.zeros(max_native_dir_tape_out, dtype=np.int32)

        exch_bath_out = (
            np.empty((B, n_total_exch + 1), dtype=np.float64)
            if eff_record_exch_bath
            else None
        )

        n_sf = 0 if sf_arr is None else int(sf_arr.size)
        sample_view = (
            np.empty((B, n_sf, view_width), dtype=np.float64)
            if (n_sf > 0 and "view" in eff_sample_fields)
            else None
        )
        sample_delta = (
            np.empty((B, n_sf, self.ir.n_pools), dtype=np.float64)
            if (n_sf > 0 and "delta" in eff_sample_fields)
            else None
        )
        sample_x = (
            np.empty((B, n_sf, self.ir.n_internal), dtype=np.float64)
            if (n_sf > 0 and "x" in eff_sample_fields)
            else None
        )
        sample_rings = (
            np.empty((B, n_sf, self.ir.n_shafts), dtype=np.int32)
            if (n_sf > 0 and "rings" in eff_sample_fields)
            else None
        )
        sample_copies = (
            np.empty((B, n_sf, self.ir.discrete_jumps.n_jump_species), dtype=np.int32)
            if (
                n_sf > 0
                and "copies" in eff_sample_fields
                and self.ir.discrete_jumps is not None
            )
            else None
        )
        sample_cycles = (
            np.empty((B, n_sf, self.ir.n_cycles), dtype=np.float64)
            if (n_sf > 0 and "cycles" in eff_sample_fields)
            else None
        )
        sample_extents = (
            np.empty((B, n_sf, self.ir.n_reactions), dtype=np.float64)
            if (n_sf > 0 and "extents" in eff_sample_fields)
            else None
        )
        sample_tangent = (
            np.empty((B, n_sf, 3), dtype=np.float64)
            if (n_sf > 0 and "tangent" in eff_sample_fields)
            else None
        )
        sample_pivot_shape = (
            np.empty((B, n_sf, 2), dtype=np.float64)
            if (n_sf > 0 and "pivot_shape" in eff_sample_fields)
            else None
        )

        thinned_log_buf: np.ndarray | None = None
        thinned_log_counts: np.ndarray | None = None
        thinned_log_overflow: np.ndarray | None = None
        if self.ir.switch_rings is not None and eff_max_thinned_log > 0:
            thinned_log_buf = np.empty((B, eff_max_thinned_log, 3), dtype=np.float64)
            thinned_log_counts = np.zeros(B, dtype=np.uint32)
            thinned_log_overflow = np.zeros(B, dtype=np.int32)

        # Ensure per-device persistent read-only tables are resident BEFORE CUDA Graph capture
        dev_tables = self._ensure_device_tables(dev)

        fast_log = 0 if exact_log else 1
        exit_bound_c = 0.0 if eff_exit_bound is None else float(eff_exit_bound)
        eff_launch_double = (
            1 if (eff_adaptive is not None and eff_adaptive.launch_double_first_exchange) else 0
        )
        eff_post_window = (
            float(eff_adaptive.post_switch_window_s) if eff_adaptive is not None else 0.0
        )
        eff_post_factor = (
            int(eff_adaptive.post_switch_substep_factor) if eff_adaptive is not None else 1
        )
        use_wave2b_ext = (
            sx.ndim == 2
            or sd.ndim == 2
            or init_rings_arr is not None
            or init_motors_arr is not None
            or seed_copies_arr is not None
            or init_shape_arr is not None
            or bath_tape_arr is not None
            or exch_bath_out is not None
            or native_dir_tape_out_flat is not None
            or final_native_ring_states is not None
            or n_sf > 0
        )
        base_call_args = (
            dev,
            B,
            _ptr(world_arr),
            n_issues,
            h_phys,
            step_ticks,
            exchange_ticks,
            int(chemistry),
            km,
            int(eff_track_extents),
            fast_log,
            int(issues_per_node),
            int(use_cuda_graph),
            int(threads_per_block),
            int(eff_record_frames),
            int(eff_viz_stride),
            int(n_viz_ch),
            _ptr(viz_col_ids, ct.c_int),
            int(eff_max_sw),
            int(eff_accum_phases),
            _ptr(sx),
            _ptr(sd),
            _ptr(headings),
            _ptr(bath_arr),
            _ptr(signs_arr, ct.c_int),
            _ptr(pol_arr, ct.c_int),
            _ptr(table_ids_arr, ct.c_int),
            _ptr(has_levels, ct.c_int),
            total_marks,
            _ptr(marks_flat),
            _ptr(offsets, ct.c_int),
            _ptr(kicks),
            _ptr(noise),
            _ptr(imposed_arr),
            _ptr(levels_arr),
            use_gpu_philox,
            _ptr(keys_arr, ct.c_uint64),
            _ptr(philox_params_arr),
            int(max_marks_per_shaft),
            float(eff_proposal_bound),
            n_tables,
            _ptr(n_grid),
            _ptr(n_nodes),
            _ptr(n_weights),
            _ptr(n_data),
            _ptr(n_values),
            _ptr(n_same, ct.c_uint8),
            float(n_upper),
            _ptr(events_flat),
            _ptr(proposed),
            _ptr(applied),
            _ptr(frames_view),
            _ptr(frames_low),
            _ptr(frames_delta),
            _ptr(frames_x),
            _ptr(frames_cycles),
            _ptr(frames_extents),
            _ptr(viz_frames),
            _ptr(sw_events_buf),
            _ptr(sw_counts_buf, ct.c_int),
            _ptr(final_rotor_phases),
            _ptr(final_view),
            _ptr(final_delta),
            _ptr(final_x),
            _ptr(final_cycles),
            _ptr(final_extents),
            _ptr(final_heat),
            _ptr(final_low),
            _ptr(err_codes, ct.c_int),
            _ptr(timings_arr),
            ct.c_uint64(dev_tables.coupled_lut_ptr),
            _ptr(init_tan_arr),
            _ptr(final_pivot_aux),
            int(eff_max_jump_log),
            _ptr(jump_log_buf),
            _ptr(jump_log_counts, ct.c_int),
            _ptr(jump_log_overflow, ct.c_int),
            _ptr(final_jump_stats),
            exit_bound_c,
            ct.c_uint64(dev_tables.ring_weight_ptr),
            ct.c_uint64(dev_tables.switch_rate_ptr),
            ct.c_uint64(dev_tables.switch_log_ptr),
            _ptr(dir_tape_flat, ct.c_int32),
            _ptr(dir_tape_offsets, ct.c_int),
            _ptr(dir_tape_out_flat, ct.c_int32),
            int(max_dir_tape_out),
            int(eff_max_thinned_log),
            _ptr(thinned_log_buf),
            _ptr(thinned_log_counts, ct.c_uint32),
            _ptr(thinned_log_overflow, ct.c_int),
            _ptr(final_switch_stats),
            _ptr(final_ring_states, ct.c_int),
            int(eff_decoupled_native),
            int(eff_launch_double),
            float(eff_post_window),
            int(eff_post_factor),
            _ptr(worlds_batch_arr),
            _ptr(final_jump_copies, ct.c_int32),
        )
        if use_wave2b_ext:
            if not hasattr(self.dll, "cells_cf_run_trajectories_batch_ext"):
                raise CudaExecutionError(
                    "Compiled CUDA library does not export cells_cf_run_trajectories_batch_ext"
                )
            ext_args = _CellsCfWave2bArgs(
                seed_x_batched=1 if sx.ndim == 2 else 0,
                seed_delta_batched=1 if sd.ndim == 2 else 0,
                bath_tape_start=int(bt_start),
                bath_tape_end=int(bt_end),
                record_exch_bath=1 if exch_bath_out is not None else 0,
                max_native_direction_tape_out=int(max_native_dir_tape_out),
                record_native_direction_tape=1 if native_dir_tape_out_flat is not None else 0,
                n_sample_frames=int(n_sf),
                h_initial_ring_states=_ptr(init_rings_arr, ct.c_int),
                h_seed_jump_copies=_ptr(seed_copies_arr, ct.c_int32),
                h_initial_pivot_shape=_ptr(init_shape_arr),
                h_bath_tape=_ptr(bath_tape_arr),
                h_exch_bath_out=_ptr(exch_bath_out),
                h_native_direction_tape_out=_ptr(native_dir_tape_out_flat, ct.c_int32),
                h_final_native_ring_states=_ptr(final_native_ring_states, ct.c_int),
                h_sample_frame_to_slot=_ptr(sample_slot_map, ct.c_int),
                h_sample_view=_ptr(sample_view),
                h_sample_delta=_ptr(sample_delta),
                h_sample_x=_ptr(sample_x),
                h_sample_rings=_ptr(sample_rings, ct.c_int),
                h_sample_copies=_ptr(sample_copies, ct.c_int32),
                h_sample_cycles=_ptr(sample_cycles),
                h_sample_extents=_ptr(sample_extents),
                h_sample_tangent=_ptr(sample_tangent),
                h_sample_pivot_shape=_ptr(sample_pivot_shape),
                h_initial_motor_states=_ptr(init_motors_arr, ct.c_int),
            )
            rc = self.dll.cells_cf_run_trajectories_batch_ext(*base_call_args, ct.byref(ext_args))
        else:
            rc = self.dll.cells_cf_run_trajectories_batch(*base_call_args)
        wall_ms = (time.perf_counter() - t_outer0) * 1000.0
        if rc == -5:
            raise ValueError(
                f"GPU Philox mark generation overflowed max_marks_per_shaft={max_marks_per_shaft}"
            )
        if rc == -6:
            raise ValueError("GPU Philox total_marks exceeded int32 indexing limit")
        if rc == -12:
            raise ValueError(
                f"Direction tape length mismatch against motor mark stream "
                f"(rc={rc}: {decode_cuda_error(rc)})"
            )
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_run_trajectories_batch failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        if np.any(err_codes != 0):
            bad = np.flatnonzero(err_codes != 0)
            pairs = list(zip(bad.tolist(), err_codes[bad].tolist(), strict=True))[:10]
            first_code = int(err_codes[bad[0]])
            raise CudaExecutionError(
                f"GPU cell integration error codes: {pairs} "
                f"(first={first_code}: {decode_cuda_error(first_code)})"
            )

        events_per_cell: list[np.ndarray] | None = None
        if events_flat is not None and offsets is not None:
            events_per_cell = [
                events_flat[int(offsets[b]) : int(offsets[b + 1])].copy()
                for b in range(B)
            ]

        viz_switches: list[np.ndarray] | None = None
        sw_overflow = False
        if sw_events_buf is not None and sw_counts_buf is not None:
            sw_overflow = bool(np.any(sw_counts_buf > eff_max_sw))
            viz_switches = [
                sw_events_buf[b, : min(int(sw_counts_buf[b]), eff_max_sw)].copy()
                for b in range(B)
            ]

        jump_logs: list[np.ndarray] | None = None
        jump_overflow = False
        if (
            jump_log_buf is not None
            and jump_log_counts is not None
            and jump_log_overflow is not None
        ):
            jump_overflow = bool(np.any(jump_log_overflow != 0))
            jump_logs = [
                jump_log_buf[b, : min(int(jump_log_counts[b]), eff_max_jump_log)].copy()
                for b in range(B)
            ]

        recorded_dir_bundle: DirectionTapeBundle | None = None
        recorded_nat_dir_bundle: DirectionTapeBundle | None = None
        if dir_tape_out_flat is not None and offsets is not None:
            eff_init_motors = self._effective_initial_motor_states(
                B=B,
                pol_arr=pol_arr,
                init_rings_arr=init_rings_arr,
                init_motors_arr=init_motors_arr,
            )
            per_cell_dt = tuple(
                dir_tape_out_flat[int(offsets[b]) : int(offsets[b + 1])].copy()
                if int(offsets[b + 1]) > int(offsets[b])
                else np.empty(0, dtype=np.int32)
                for b in range(B)
            )
            per_cell_sched = tuple(
                extract_mark_schedule(
                    marks_flat[int(offsets[b]) : int(offsets[b + 1])]
                    if int(offsets[b + 1]) > int(offsets[b])
                    else np.zeros((0, 7), dtype=np.float64)
                )
                for b in range(B)
            )
            recorded_dir_bundle = DirectionTapeBundle(
                tapes=per_cell_dt,
                bound_rate_s=float(eff_proposal_bound),
                exit_bound_rate_s=eff_exit_bound,
                n_shafts=self.ir.n_shafts,
                event_mode="reversible" if eff_exit_bound is not None else "baseline",
                issue_dt_s=_ISSUE_DT_S,
                n_issues=int(n_issues),
                duration_s=float(n_issues * _ISSUE_DT_S),
                event_schedules=per_cell_sched,
                initial_motor_states=eff_init_motors,
            )
            if native_dir_tape_out_flat is not None:
                per_cell_nat = tuple(
                    native_dir_tape_out_flat[int(offsets[b]) : int(offsets[b + 1])].copy()
                    if int(offsets[b + 1]) > int(offsets[b])
                    else np.empty(0, dtype=np.int32)
                    for b in range(B)
                )
                recorded_nat_dir_bundle = DirectionTapeBundle(
                    tapes=per_cell_nat,
                    bound_rate_s=float(eff_proposal_bound),
                    exit_bound_rate_s=eff_exit_bound,
                    n_shafts=self.ir.n_shafts,
                    event_mode="reversible" if eff_exit_bound is not None else "baseline",
                    issue_dt_s=_ISSUE_DT_S,
                    n_issues=int(n_issues),
                    duration_s=float(n_issues * _ISSUE_DT_S),
                    event_schedules=per_cell_sched,
                    initial_motor_states=eff_init_motors,
                )

        thinned_logs: list[np.ndarray] | None = None
        thinned_overflow = False
        if (
            thinned_log_buf is not None
            and thinned_log_counts is not None
            and thinned_log_overflow is not None
        ):
            thinned_overflow = bool(np.any(thinned_log_overflow != 0))
            thinned_logs = [
                thinned_log_buf[b, : min(int(thinned_log_counts[b]), eff_max_thinned_log)].copy()
                for b in range(B)
            ]

        unmeasured_fields: tuple[str, ...] = (
            ()
            if eff_track_extents
            else ("final_extents", "stoich_uM", "pools_mM", "cell_work_pJ", "network_work_pJ")
        )
        meta: dict[str, Any] = {
            "recording_tier": resolved_tier,
            "recording_mode": TIER_TO_RECORDING[resolved_tier],
            "base_tier": pol_obj.base_tier if pol_obj is not None else (
                "study" if eff_track_extents else "endpoint"
            ),
            "checks_enabled": bool(eff_track_extents),
            "unmeasured_fields": unmeasured_fields,
            "accumulate_rotor_phases": bool(eff_accum_phases),
            "record_command_schedules": bool(eff_record_cmd_schedules),
            "proposal_bound_rate_s": float(eff_proposal_bound),
            "exit_bound_rate_s": eff_exit_bound,
            "vram_bytes_per_cell": int(chunk_plan.vram_bytes_per_cell),
            "viz_stride": eff_viz_stride if eff_viz_stride > 0 else None,
            "viz_hz": (_FRAME_HZ / eff_viz_stride) if eff_viz_stride > 0 else None,
            "switch_events_overflow": sw_overflow,
            "jump_log_overflow": jump_overflow,
            "thinned_log_overflow": thinned_overflow,
            "kernel_mode": "thread" if km == 0 else "warp",
            "auto_warp_max_batch": int(eff_auto_warp),
            "decoupled_native_ring": bool(eff_decoupled_native),
            "adaptive_substep": (
                None if eff_adaptive is None else eff_adaptive.to_dict()
            ),
            "heterogeneous_worlds": worlds_batch_arr is not None,
            "bath_tape_window": (int(bt_start), int(bt_end)) if bath_tape_arr is not None else None,
            "n_total_exch": int(n_total_exch),
            "exch_hz": float(n_total_exch / (n_issues * _ISSUE_DT_S)),
            "sample_fields": eff_sample_fields if sf_arr is not None else (),
            "device_id": dev,
            "n_parts": 1,
        }

        return BatchResult(
            final_view=final_view,
            final_delta=final_delta,
            final_x=final_x,
            final_cycles=final_cycles,
            final_extents=final_extents,
            final_heat=final_heat,
            final_low=final_low,
            events=events_per_cell,
            proposed=proposed,
            applied=applied,
            frames_low=frames_low,
            frames_view=frames_view,
            frames_delta=frames_delta,
            frames_x=frames_x,
            frames_cycles=frames_cycles,
            frames_extents=frames_extents,
            err_codes=err_codes,
            timings_ms={
                "prep_ms": prep_ms,
                "h2d_ms": float(timings_arr[0]),
                "capture_ms": float(timings_arr[1]),
                "kernel_ms": float(timings_arr[2]),
                "d2h_ms": float(timings_arr[3]),
                "wall_ms": wall_ms,
            },
            viz_frames=viz_frames,
            viz_times_s=viz_times_s,
            viz_channel_names=viz_ch_names,
            viz_switches=viz_switches,
            final_rotor_phases=final_rotor_phases,
            final_pivot_aux=final_pivot_aux,
            final_jump_stats=final_jump_stats,
            final_jump_copies=final_jump_copies,
            jump_logs=jump_logs,
            direction_tape=recorded_dir_bundle,
            final_switch_stats=final_switch_stats,
            final_ring_states=final_ring_states,
            thinned_logs=thinned_logs,
            recording_tier=resolved_tier,
            metadata=meta,
            native_direction_tape=recorded_nat_dir_bundle,
            final_native_ring_states=final_native_ring_states,
            exch_bath_uM=exch_bath_out,
            sample_frames=None if sf_arr is None else sf_arr.copy(),
            sample_times_s=(
                None
                if sf_arr is None
                else np.ascontiguousarray(sf_arr.astype(np.float64) * _FRAME_DT_S)
            ),
            sample_view=sample_view,
            sample_delta=sample_delta,
            sample_x=sample_x,
            sample_rings=sample_rings,
            sample_copies=sample_copies,
            sample_cycles=sample_cycles,
            sample_extents=sample_extents,
            sample_tangent=sample_tangent,
            sample_pivot_shape=sample_pivot_shape,
        )

    def open_session(
        self,
        *,
        keys: Sequence[int] | np.ndarray,
        signs: Sequence[int] | np.ndarray,
        policies: Sequence[int | str | PolicyMode] | np.ndarray,
        world: WorldFieldParams | None = None,
        world_params_batch: Sequence[WorldFieldParams] | None = None,
        seconds: float = 25.0,
        physics: int = 1,
        bath: int = 1,
        chemistry: int = 2,
        bath_uM: np.ndarray | float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        initial_ring_states: np.ndarray | Sequence[int] | None = None,
        initial_motor_states: np.ndarray | Sequence[int] | None = None,
        seed_jump_copies: np.ndarray | Sequence[int] | None = None,
        imposed: np.ndarray | None = None,
        levels: np.ndarray | None = None,
        bath_tape_uM: np.ndarray | None = None,
        bath_tape_window: tuple[int, int] | None = None,
        record_exch_bath: bool = False,
        chebyshev_tables: Sequence[ChebyshevPolicyTable] | None = None,
        table_ids: Sequence[int] | np.ndarray | None = None,
        precomputed_tapes: PrecomputedTapeInput | None = None,
        tape_spec: PhiloxTapeSpec | None = None,
        proposal_bound_rate_s: float | None = None,
        exit_bound_rate_s: float | None = None,
        direction_tape: DirectionTapeInput | None = None,
        record_direction_tape: bool = False,
        decoupled_native_ring: bool = False,
        allow_cross_schedule_intervention: bool = False,
        adaptive_substep: AdaptiveSubstepConfig | None = None,
        max_thinned_log: int = 0,
        record_events: bool | None = None,
        kernel_mode: int | str = "auto",
        track_extents: bool | None = None,
        exact_log: bool = False,
        threads_per_block: int = 64,
        record_frames: bool | None = None,
        record_exposure_frames: bool | None = None,
        record_command_schedules: bool | None = None,
        recording_policy: RecordingPolicy | None = None,
        tier: str | None = None,
        recording: str | None = None,
        base_tier: str | None = None,
        viz_stride: int | None = None,
        viz_hz: float | None = None,
        viz_channels: Sequence[str] | None = None,
        channel_mask: Mapping[str, bool] | int | None = None,
        accumulate_rotor_phases: bool | None = None,
        capture_discrete_events: bool | None = None,
        max_switch_events: int | None = None,
        initial_tangents: np.ndarray | None = None,
        initial_tangent: np.ndarray | None = None,
        initial_pivot_shape: np.ndarray | None = None,
        max_jump_log: int = 0,
        device_id: int | None = None,
    ):
        """Open a persistent GPU-resident stateful step session for incremental stepping."""
        from .session import FusedCudaSession

        return FusedCudaSession(
            self,
            keys=keys,
            signs=signs,
            policies=policies,
            world=world,
            world_params_batch=world_params_batch,
            seconds=seconds,
            physics=physics,
            bath=bath,
            chemistry=chemistry,
            bath_uM=bath_uM,
            seed_x=seed_x,
            seed_delta=seed_delta,
            initial_ring_states=initial_ring_states,
            initial_motor_states=initial_motor_states,
            seed_jump_copies=seed_jump_copies,
            imposed=imposed,
            levels=levels,
            bath_tape_uM=bath_tape_uM,
            bath_tape_window=bath_tape_window,
            record_exch_bath=record_exch_bath,
            chebyshev_tables=chebyshev_tables,
            table_ids=table_ids,
            precomputed_tapes=precomputed_tapes,
            tape_spec=tape_spec,
            proposal_bound_rate_s=proposal_bound_rate_s,
            exit_bound_rate_s=exit_bound_rate_s,
            direction_tape=direction_tape,
            record_direction_tape=record_direction_tape,
            decoupled_native_ring=decoupled_native_ring,
            allow_cross_schedule_intervention=allow_cross_schedule_intervention,
            adaptive_substep=adaptive_substep,
            max_thinned_log=max_thinned_log,
            record_events=record_events,
            kernel_mode=kernel_mode,
            track_extents=track_extents,
            exact_log=exact_log,
            threads_per_block=threads_per_block,
            record_frames=record_frames,
            record_exposure_frames=record_exposure_frames,
            record_command_schedules=record_command_schedules,
            recording_policy=recording_policy,
            tier=tier,
            recording=recording,
            base_tier=base_tier,
            viz_stride=viz_stride,
            viz_hz=viz_hz,
            viz_channels=viz_channels,
            channel_mask=channel_mask,
            accumulate_rotor_phases=accumulate_rotor_phases,
            capture_discrete_events=capture_discrete_events,
            max_switch_events=max_switch_events,
            initial_tangents=initial_tangents,
            initial_tangent=initial_tangent,
            initial_pivot_shape=initial_pivot_shape,
            max_jump_log=max_jump_log,
            device_id=device_id,
        )

    def calibrate_chebyshev_tables(
        self,
        keys: Sequence[int] | np.ndarray,
        *,
        seconds: float = 25.0,
        grid: Sequence[float] | None = None,
        center_bath_uM: float | None = None,
        upper: float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        initial_ring_states: np.ndarray | Sequence[int] | None = None,
        initial_motor_states: np.ndarray | Sequence[int] | None = None,
        seed_jump_copies: np.ndarray | Sequence[int] | None = None,
        initial_tangents: np.ndarray | None = None,
        initial_tangent: np.ndarray | None = None,
        initial_pivot_shape: np.ndarray | None = None,
        tape_spec: PhiloxTapeSpec | None = None,
        proposal_bound_rate_s: float | None = None,
        precomputed_key_tapes: Mapping[int, Any] | None = None,
        flat_donors: Mapping[int, np.ndarray] | None = None,
        extra_levels_per_key: Sequence[float] = (),
        kernel_mode: int | str = "auto",
        exact_log: bool = False,
        use_cuda_graph: bool = True,
        issues_per_node: int = 0,
        device_id: int | None = None,
    ) -> tuple[list[ChebyshevPolicyTable], BatchResult]:
        """Calibrate K x 16-knot Chebyshev tables using fixed-motor-history donors.

        Step 1 runs all missing uniform donors (``sign=0``, ``PolicyMode.CLOSED_LOOP``)
        at ``center_bath_uM`` (default ``18.5 uM``) in one batched launch to obtain each
        donor's fixed motor command schedule. Step 2 reuses each donor directly as the
        central knot and runs all 15 off-center knots (plus any optional
        ``extra_levels_per_key``) in ``PolicyMode.IMPOSED_SCHEDULE`` imposing that
        donor's fixed command history.
        """
        return _calibrate_chebyshev_fixed_donor(
            runner=self,
            ir=self.ir,
            keys=keys,
            seconds=seconds,
            grid=grid,
            center_bath_uM=center_bath_uM,
            upper=upper,
            seed_x=seed_x,
            seed_delta=seed_delta,
            initial_ring_states=initial_ring_states,
            initial_motor_states=initial_motor_states,
            seed_jump_copies=seed_jump_copies,
            initial_tangents=initial_tangents,
            initial_tangent=initial_tangent,
            initial_pivot_shape=initial_pivot_shape,
            tape_spec=tape_spec,
            proposal_bound_rate_s=proposal_bound_rate_s,
            precomputed_key_tapes=precomputed_key_tapes,
            flat_donors=flat_donors,
            extra_levels_per_key=extra_levels_per_key,
            kernel_mode=kernel_mode,
            exact_log=exact_log,
            use_cuda_graph=use_cuda_graph,
            issues_per_node=issues_per_node,
            extra_run_kwargs={"device_id": device_id},
        )


def _unpack_single_key_tape_arrays(
    key: int, h_k: Any, m_k: Any, az_k: Any, ns_k: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize one key's precomputed tape arrays (accepting flat 1D or batch-1 2D)."""
    h_arr = np.asarray(h_k, dtype=np.float64)
    az_arr = np.asarray(az_k, dtype=np.float64)
    ns_arr = np.asarray(ns_k, dtype=np.float64)
    if (
        h_arr.shape == (1, 3)
        and az_arr.ndim == 2
        and az_arr.shape[0] == 1
        and ns_arr.ndim == 2
        and ns_arr.shape[0] == 1
    ):
        if isinstance(m_k, Sequence) and not isinstance(m_k, (str, bytes, np.ndarray)):
            if len(m_k) != 1:
                raise ValueError(
                    f"precomputed_key_tapes[{key!r}] batch-1 entry must have 1 marks array, "
                    f"got {len(m_k)}"
                )
            m_out = np.asarray(m_k[0], dtype=np.float64)
        else:
            m_out = np.asarray(m_k, dtype=np.float64)
        return h_arr[0], m_out, az_arr[0], ns_arr[0]
    if h_arr.shape == (3,) and az_arr.ndim == 1 and ns_arr.ndim == 1:
        if isinstance(m_k, Sequence) and not isinstance(m_k, (str, bytes, np.ndarray)):
            if len(m_k) == 1 and isinstance(m_k[0], np.ndarray) and m_k[0].ndim == 2:
                m_out = np.asarray(m_k[0], dtype=np.float64)
            else:
                m_out = np.asarray(m_k, dtype=np.float64)
        else:
            m_out = np.asarray(m_k, dtype=np.float64)
        return h_arr, m_out, az_arr, ns_arr
    raise ValueError(
        f"precomputed_key_tapes[{key!r}] must contain a single-cell tape with shapes "
        f"(3,)/(n_issues,)/(n_issues+1,) or (1, 3)/(1, n_issues)/(1, n_issues+1), "
        f"got headings={h_arr.shape}, kicks={az_arr.shape}, noise={ns_arr.shape}"
    )


def _assemble_key_tapes(
    flat_keys: list[int],
    precomputed_key_tapes: Mapping[int, Any] | None,
    *,
    expected_n_shafts: int | None = None,
    expected_n_issues: int | None = None,
    expected_issue_dt_s: float | None = None,
    expected_duration_s: float | None = None,
) -> (
    PrecomputedTapes
    | dict[str, Any]
    | tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]
    | None
):
    if precomputed_key_tapes is None:
        return None
    if not flat_keys:
        raise ValueError("flat_keys must be non-empty when precomputed_key_tapes is provided")

    meta_keys = ("event_mode", "n_shafts", "issue_dt_s", "n_issues", "duration_s")
    headings = np.empty((len(flat_keys), 3), dtype=np.float64)
    marks_list: list[np.ndarray] = []
    kicks: np.ndarray | None = None
    noise: np.ndarray | None = None

    common_bound: float | None = None
    saw_untagged_bound = False
    common_has_exit: bool | None = None
    common_exit: float | None = None
    common_meta_present: dict[str, bool] = {}
    common_meta_val: dict[str, Any] = {}
    saw_any_mapping = False

    for idx, k in enumerate(flat_keys):
        raw_k = precomputed_key_tapes[k]
        if isinstance(raw_k, Mapping):
            saw_any_mapping = True
        h_raw, m_raw, az_raw, ns_raw, b_k, ex_k = _unpack_precomputed_tapes(raw_k)
        has_ex_k, ex_tag_val = _extract_tape_exit_bound_rate(raw_k)
        assert ex_tag_val == ex_k
        meta_k = _extract_precomputed_tape_meta(raw_k)
        h_1d, m_2d, az_1d, ns_1d = _unpack_single_key_tape_arrays(k, h_raw, m_raw, az_raw, ns_raw)

        n_iss_k = int(az_1d.shape[0])
        if ns_1d.shape[0] != n_iss_k + 1:
            raise ValueError(
                f"precomputed_key_tapes[{k!r}] noise length {ns_1d.shape[0]} != "
                f"kicks length + 1 ({n_iss_k + 1})"
            )
        if "n_issues" in meta_k and int(meta_k["n_issues"]) != n_iss_k:
            raise ValueError(
                f"precomputed_key_tapes[{k!r}] n_issues={int(meta_k['n_issues'])} disagrees "
                f"with kicks length {n_iss_k}"
            )
        if "issue_dt_s" in meta_k and "duration_s" in meta_k:
            eff_n_k = int(meta_k.get("n_issues", n_iss_k))
            exp_dur_k = float(eff_n_k) * float(meta_k["issue_dt_s"])
            if not math.isclose(
                float(meta_k["duration_s"]), exp_dur_k, rel_tol=1.0e-15, abs_tol=1.0e-15
            ):
                raise ValueError(
                    f"precomputed_key_tapes[{k!r}] duration_s={float(meta_k['duration_s'])!r} "
                    f"disagrees with n_issues * issue_dt_s = {exp_dur_k!r}"
                )

        if kicks is None or noise is None:
            kicks = np.empty((len(flat_keys), n_iss_k), dtype=np.float64)
            noise = np.empty((len(flat_keys), n_iss_k + 1), dtype=np.float64)
        elif n_iss_k != kicks.shape[1]:
            raise ValueError(
                f"Contradictory kicks length across precomputed_key_tapes: "
                f"{kicks.shape[1]} vs key {k!r}={n_iss_k}"
            )

        if b_k is None:
            saw_untagged_bound = True
            if common_bound is not None:
                raise ValueError(
                    f"precomputed_key_tapes[{k!r}] is missing 'bound_rate_s' while another key "
                    f"declares bound_rate_s={common_bound!r}"
                )
        else:
            if saw_untagged_bound:
                raise ValueError(
                    f"precomputed_key_tapes[{k!r}] declares bound_rate_s={b_k!r} while another "
                    "key is untagged"
                )
            if common_bound is None:
                common_bound = b_k
            elif b_k != common_bound:
                raise ValueError(
                    f"Contradictory bound_rate_s across precomputed_key_tapes: "
                    f"{common_bound!r} vs key {k!r}={b_k!r}"
                )

        if common_has_exit is None:
            common_has_exit = has_ex_k
            common_exit = ex_k
        elif has_ex_k != common_has_exit:
            raise ValueError(
                f"Mixed tagged/untagged 'exit_bound_rate_s' across precomputed_key_tapes at "
                f"key {k!r}"
            )
        elif has_ex_k and ex_k != common_exit:
            raise ValueError(
                f"Contradictory exit_bound_rate_s across precomputed_key_tapes: "
                f"{common_exit!r} vs key {k!r}={ex_k!r}"
            )

        for mkey in meta_keys:
            present = mkey in meta_k
            if mkey not in common_meta_present:
                common_meta_present[mkey] = present
                if present:
                    common_meta_val[mkey] = meta_k[mkey]
            elif present != common_meta_present[mkey]:
                raise ValueError(
                    f"Mixed tagged/untagged {mkey!r} across precomputed_key_tapes at key {k!r}"
                )
            elif present:
                prev_v = common_meta_val[mkey]
                cur_v = meta_k[mkey]
                if mkey in ("issue_dt_s", "duration_s"):
                    if not math.isclose(
                        float(cur_v), float(prev_v), rel_tol=1.0e-15, abs_tol=1.0e-15
                    ):
                        raise ValueError(
                            f"Contradictory {mkey} across precomputed_key_tapes: "
                            f"{prev_v!r} vs key {k!r}={cur_v!r}"
                        )
                elif cur_v != prev_v:
                    raise ValueError(
                        f"Contradictory {mkey} across precomputed_key_tapes: "
                        f"{prev_v!r} vs key {k!r}={cur_v!r}"
                    )

        if (
            expected_n_shafts is not None
            and "n_shafts" in meta_k
            and int(meta_k["n_shafts"]) != int(expected_n_shafts)
        ):
            raise ValueError(
                f"precomputed_key_tapes[{k!r}] n_shafts={int(meta_k['n_shafts'])} != "
                f"target n_shafts={int(expected_n_shafts)}"
            )
        if expected_issue_dt_s is not None and "issue_dt_s" in meta_k and not math.isclose(
            float(meta_k["issue_dt_s"]),
            float(expected_issue_dt_s),
            rel_tol=0.0,
            abs_tol=1.0e-15,
        ):
            raise ValueError(
                f"precomputed_key_tapes[{k!r}] issue_dt_s={float(meta_k['issue_dt_s'])!r} != "
                f"target issue step {float(expected_issue_dt_s)!r} s"
            )
        if expected_n_issues is not None:
            if "n_issues" in meta_k and int(meta_k["n_issues"]) != int(expected_n_issues):
                raise ValueError(
                    f"precomputed_key_tapes[{k!r}] n_issues={int(meta_k['n_issues'])} != "
                    f"target n_issues={int(expected_n_issues)}"
                )
            if n_iss_k != int(expected_n_issues):
                raise ValueError(
                    f"precomputed_key_tapes[{k!r}] kicks length {n_iss_k} != "
                    f"target n_issues={int(expected_n_issues)}"
                )
        if expected_duration_s is not None and "duration_s" in meta_k and not math.isclose(
            float(meta_k["duration_s"]),
            float(expected_duration_s),
            rel_tol=1.0e-15,
            abs_tol=1.0e-15,
        ):
            raise ValueError(
                f"precomputed_key_tapes[{k!r}] duration_s={float(meta_k['duration_s'])!r} s != "
                f"target duration {float(expected_duration_s)!r} s"
            )

        headings[idx] = h_1d
        marks_list.append(m_2d)
        kicks[idx] = az_1d
        noise[idx] = ns_1d

    assert kicks is not None and noise is not None
    if common_bound is not None:
        return PrecomputedTapes(
            headings,
            marks_list,
            kicks,
            noise,
            bound_rate_s=common_bound,
            exit_bound_rate_s=common_exit,
            event_mode=common_meta_val.get("event_mode"),
            n_shafts=common_meta_val.get("n_shafts"),
            issue_dt_s=common_meta_val.get("issue_dt_s"),
            n_issues=common_meta_val.get("n_issues"),
            duration_s=common_meta_val.get("duration_s"),
        )
    if saw_any_mapping or bool(common_has_exit) or bool(common_meta_val):
        out_dict: dict[str, Any] = {
            "headings": headings,
            "marks": marks_list,
            "kicks": kicks,
            "noise": noise,
        }
        if common_has_exit:
            out_dict["exit_bound_rate_s"] = common_exit
        for mkey, mval in common_meta_val.items():
            out_dict[mkey] = mval
        return out_dict
    return headings, marks_list, kicks, noise


def _project_calibration_init_array(
    raw: Any,
    *,
    label: str,
    tail: int,
    is_int: bool,
    keys_list: list[int],
    first_pos_by_key: dict[int, int],
    missing_indices: list[int],
    n_branches_per_key: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate and project a rank-1 or rank-2 (K, tail) initial-state array for calibration."""
    if raw is None:
        return None, None
    arr = _parse_strict_int_array(raw, label) if is_int else _as_numeric_f64_array(raw, label)
    K = len(keys_list)
    if arr.shape == (tail,):
        if not is_int and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{label} must contain finite values")
        return arr, arr
    if arr.shape != (K, tail):
        raise ValueError(f"{label} must have shape ({tail},) or ({K}, {tail}), got {arr.shape}")
    if not is_int and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} must contain finite values")
    for pos, k in enumerate(keys_list):
        pos0 = first_pos_by_key[k]
        if pos != pos0 and not bool(np.array_equal(arr[pos], arr[pos0])):
            raise ValueError(
                f"Duplicate key {k} in calibrate_chebyshev_tables carries conflicting {label} "
                f"rows (indices {pos0} and {pos})"
            )
    donor_arr = np.ascontiguousarray(arr[missing_indices]) if missing_indices else None
    branch_arr = np.ascontiguousarray(np.repeat(arr, n_branches_per_key, axis=0))
    return donor_arr, branch_arr


def _calibrate_chebyshev_fixed_donor(
    *,
    runner: FusedCudaEngine | MultiGpuFusedEngine,
    ir: FusedGraphIR,
    keys: Sequence[int] | np.ndarray,
    seconds: float,
    grid: Sequence[float] | None,
    center_bath_uM: float | None,
    upper: float | None,
    seed_x: np.ndarray | None,
    seed_delta: np.ndarray | None,
    initial_ring_states: np.ndarray | Sequence[int] | None = None,
    initial_motor_states: np.ndarray | Sequence[int] | None = None,
    seed_jump_copies: np.ndarray | Sequence[int] | None = None,
    initial_tangents: np.ndarray | None = None,
    initial_tangent: np.ndarray | None = None,
    initial_pivot_shape: np.ndarray | None = None,
    tape_spec: PhiloxTapeSpec | None,
    proposal_bound_rate_s: float | None,
    precomputed_key_tapes: Mapping[int, Any] | None,
    flat_donors: Mapping[int, np.ndarray] | None,
    extra_levels_per_key: Sequence[float],
    kernel_mode: int | str,
    exact_log: bool,
    use_cuda_graph: bool,
    issues_per_node: int,
    extra_run_kwargs: dict[str, Any],
) -> tuple[list[ChebyshevPolicyTable], BatchResult]:
    t_cal0 = time.perf_counter()
    n_issues, _, _, _, _ = validate_clocks(seconds)
    keys_list = [int(k) for k in keys]
    if not keys_list:
        raise ValueError("keys must be non-empty")
    g_tuple = build_chebyshev_grid() if grid is None else tuple(float(x) for x in grid)
    if center_bath_uM is None:
        if DEFAULT_CHEBYSHEV_BASE in g_tuple:
            center_uM = DEFAULT_CHEBYSHEV_BASE
        else:
            center_uM = g_tuple[len(g_tuple) // 2]
    else:
        center_uM = float(center_bath_uM)
        if center_uM not in g_tuple:
            raise ValueError(f"center_bath_uM={center_uM!r} is not present in Chebyshev grid")

    eff_init_tan = _resolve_initial_tangents_arg(initial_tangents, initial_tangent)
    if initial_ring_states is not None and ir.switch_rings is None:
        raise ValueError("initial_ring_states requires FusedGraphIR.switch_rings to be enabled")
    if seed_jump_copies is not None and ir.discrete_jumps is None:
        raise ValueError("seed_jump_copies requires FusedGraphIR.discrete_jumps to be enabled")
    if eff_init_tan is not None and ir.stokes_pivot is None:
        raise ValueError("initial_tangents requires FusedGraphIR.stokes_pivot to be enabled")
    if initial_pivot_shape is not None and ir.stokes_pivot is None:
        raise ValueError("initial_pivot_shape requires FusedGraphIR.stokes_pivot to be enabled")

    # Step 1: Collect or run uniform donors at center_uM under PolicyMode.CLOSED_LOOP
    donor_proposed: dict[int, np.ndarray] = {}
    first_pos_by_key: dict[int, int] = {}
    missing_keys: list[int] = []
    missing_indices: list[int] = []
    seen_missing: set[int] = set()
    for pos, k in enumerate(keys_list):
        first_pos_by_key.setdefault(k, pos)
        if flat_donors is not None and k in flat_donors:
            sched = np.ascontiguousarray(flat_donors[k], dtype=np.float64)
            if sched.shape != (n_issues + 1, ir.n_shafts):
                raise ValueError(
                    f"flat_donors[{k}] shape {sched.shape} != ({n_issues + 1}, {ir.n_shafts})"
                )
            donor_proposed[k] = sched
        elif k not in seen_missing:
            missing_keys.append(k)
            missing_indices.append(pos)
            seen_missing.add(k)

    off_knots = [g for g in g_tuple if g != center_uM]
    extra_lvls = [float(x) for x in extra_levels_per_key]
    branch_levels = off_knots + extra_lvls
    n_branches_per_key = len(branch_levels)

    proj_kw = dict(
        keys_list=keys_list,
        first_pos_by_key=first_pos_by_key,
        missing_indices=missing_indices,
        n_branches_per_key=n_branches_per_key,
    )
    donor_sx, branch_sx = _project_calibration_init_array(
        seed_x, label="seed_x", tail=ir.n_internal, is_int=False, **proj_kw
    )
    donor_sd, branch_sd = _project_calibration_init_array(
        seed_delta, label="seed_delta", tail=ir.n_pools, is_int=False, **proj_kw
    )
    donor_rings, branch_rings = _project_calibration_init_array(
        initial_ring_states,
        label="initial_ring_states",
        tail=ir.n_shafts,
        is_int=True,
        **proj_kw,
    )
    if branch_rings is not None and not bool(np.all((branch_rings == 0) | (branch_rings == 1))):
        raise ValueError("initial_ring_states entries must be strictly in {0, 1}")
    donor_motors, branch_motors = _project_calibration_init_array(
        initial_motor_states,
        label="initial_motor_states",
        tail=ir.n_shafts,
        is_int=True,
        **proj_kw,
    )
    if branch_motors is not None:
        if not bool(np.all((branch_motors == 0) | (branch_motors == 1))):
            raise ValueError("initial_motor_states entries must be strictly in {0, 1}")
        if bool(np.any(branch_motors != 0)):
            raise ValueError(
                "Non-zero initial_motor_states requires a reversible ring policy; "
                "calibrate_chebyshev_tables runs baseline CLOSED_LOOP/IMPOSED_SCHEDULE policies"
            )
    donor_copies, branch_copies = _project_calibration_init_array(
        seed_jump_copies,
        label="seed_jump_copies",
        tail=(ir.discrete_jumps.n_jump_species if ir.discrete_jumps is not None else 0),
        is_int=True,
        **proj_kw,
    )
    if branch_copies is not None and branch_copies.size > 0:
        if int(np.min(branch_copies)) < 0 or int(np.max(branch_copies)) > _INT32_MAX:
            raise ValueError(f"seed_jump_copies entries must lie in [0, {_INT32_MAX}]")
    donor_tan, branch_tan = _project_calibration_init_array(
        eff_init_tan,
        label="initial_tangents",
        tail=3,
        is_int=False,
        **proj_kw,
    )
    donor_shape, branch_shape = _project_calibration_init_array(
        initial_pivot_shape,
        label="initial_pivot_shape",
        tail=2,
        is_int=False,
        **proj_kw,
    )

    donor_extra_init: dict[str, Any] = {}
    branch_extra_init: dict[str, Any] = {}
    for kw_name, d_val, b_val in (
        ("initial_ring_states", donor_rings, branch_rings),
        ("initial_motor_states", donor_motors, branch_motors),
        ("seed_jump_copies", donor_copies, branch_copies),
        ("initial_tangents", donor_tan, branch_tan),
        ("initial_pivot_shape", donor_shape, branch_shape),
    ):
        if d_val is not None:
            donor_extra_init[kw_name] = d_val
        if b_val is not None:
            branch_extra_init[kw_name] = b_val

    expected_duration_s = float(n_issues) * _ISSUE_DT_S
    if precomputed_key_tapes is not None:
        _assemble_key_tapes(
            list(dict.fromkeys(keys_list)),
            precomputed_key_tapes,
            expected_n_shafts=ir.n_shafts,
            expected_n_issues=n_issues,
            expected_issue_dt_s=_ISSUE_DT_S,
            expected_duration_s=expected_duration_s,
        )

    res_donors: BatchResult | None = None
    if missing_keys:
        res_donors = runner.run_trajectories(
            keys=missing_keys,
            signs=[0] * len(missing_keys),
            policies=[PolicyMode.CLOSED_LOOP] * len(missing_keys),
            world=WorldFieldParams.constant_bath(center_uM),
            seconds=seconds,
            seed_x=donor_sx,
            seed_delta=donor_sd,
            precomputed_tapes=_assemble_key_tapes(
                missing_keys,
                precomputed_key_tapes,
                expected_n_shafts=ir.n_shafts,
                expected_n_issues=n_issues,
                expected_issue_dt_s=_ISSUE_DT_S,
                expected_duration_s=expected_duration_s,
            ),
            tape_spec=tape_spec,
            proposal_bound_rate_s=proposal_bound_rate_s,
            record_events=False,
            record_command_schedules=True,
            kernel_mode=kernel_mode,
            track_extents=False,
            exact_log=exact_log,
            use_cuda_graph=use_cuda_graph,
            issues_per_node=issues_per_node,
            **donor_extra_init,
            **extra_run_kwargs,
        )
        assert res_donors.proposed is not None
        for idx, k in enumerate(missing_keys):
            donor_proposed[k] = res_donors.proposed[idx].copy()

    # Step 2: Run the 15 off-center knots (+ any extra validation levels) under IMPOSED_SCHEDULE
    branch_keys: list[int] = []
    branch_bath: list[float] = []
    branch_imposed = np.empty(
        (len(keys_list) * n_branches_per_key, n_issues + 1, ir.n_shafts),
        dtype=np.float64,
    )
    row = 0
    for k in keys_list:
        sched_k = donor_proposed[k]
        for lvl in branch_levels:
            branch_keys.append(k)
            branch_bath.append(lvl)
            branch_imposed[row] = sched_k
            row += 1

    res_branches = runner.run_trajectories(
        keys=branch_keys,
        signs=[0] * len(branch_keys),
        policies=[PolicyMode.IMPOSED_SCHEDULE] * len(branch_keys),
        seconds=seconds,
        bath_uM=np.array(branch_bath, dtype=np.float64),
        seed_x=branch_sx,
        seed_delta=branch_sd,
        imposed=branch_imposed,
        precomputed_tapes=_assemble_key_tapes(
            branch_keys,
            precomputed_key_tapes,
            expected_n_shafts=ir.n_shafts,
            expected_n_issues=n_issues,
            expected_issue_dt_s=_ISSUE_DT_S,
            expected_duration_s=expected_duration_s,
        ),
        tape_spec=tape_spec,
        proposal_bound_rate_s=proposal_bound_rate_s,
        record_events=False,
        record_command_schedules=True,
        kernel_mode=kernel_mode,
        track_extents=False,
        exact_log=exact_log,
        use_cuda_graph=use_cuda_graph,
        issues_per_node=issues_per_node,
        _allow_per_cell_bath_override=True,
        **branch_extra_init,
        **extra_run_kwargs,
    )
    assert res_branches.proposed is not None

    bound = (
        default_motor_bound_rate(ir.motor.base_entry, ir.motor.bias)
        if upper is None
        else float(upper)
    )
    tables: list[ChebyshevPolicyTable] = []
    extra_proposed: dict[int, dict[float, np.ndarray]] = {}
    for ki, k in enumerate(keys_list):
        base = ki * n_branches_per_key
        samples: dict[float, np.ndarray] = {center_uM: donor_proposed[k]}
        for gi, g_val in enumerate(off_knots):
            samples[g_val] = res_branches.proposed[base + gi]
        tables.append(ChebyshevPolicyTable.from_samples(samples, bound, grid=g_tuple))
        if extra_lvls:
            extra_proposed[k] = {
                lvl: res_branches.proposed[base + len(off_knots) + ei]
                for ei, lvl in enumerate(extra_lvls)
            }

    res_branches.metadata = dict(res_branches.metadata)
    res_branches.metadata.update(
        {
            "calibration_mode": "fixed_motor_history_imposed",
            "center_bath_uM": center_uM,
            "off_center_levels": tuple(off_knots),
            "extra_levels": tuple(extra_lvls),
            "donor_result": res_donors,
            "donor_proposed": donor_proposed,
            "extra_proposed": extra_proposed,
            "total_calibration_wall_ms": (time.perf_counter() - t_cal0) * 1000.0,
        }
    )
    return tables, res_branches


class MultiGpuFusedEngine:
    """Shard large ensembles linearly across visible CUDA GPUs (e.g., 4x GH200 nodes)."""

    def __init__(
        self,
        ir: FusedGraphIR,
        *,
        devices: Sequence[int] | None = None,
        allow_duplicate_devices: bool = False,
        default_world: WorldFieldParams | None = None,
        fmad: bool = True,
        maxrregcount: int | None = None,
        toolchain: CudaToolchain | None = None,
        cache_dir: Path | None = None,
        auto_warp_max_batch: int | None = None,
    ) -> None:
        self.primary = FusedCudaEngine(
            ir,
            default_world=default_world,
            fmad=fmad,
            maxrregcount=maxrregcount,
            device_id=0,
            toolchain=toolchain,
            cache_dir=cache_dir,
            auto_warp_max_batch=auto_warp_max_batch,
        )
        n_dev = self.primary.device_count
        if devices is None:
            self.devices = tuple(range(max(1, n_dev)))
        else:
            dev_t = tuple(int(d) for d in devices)
            if not dev_t:
                raise ValueError("devices must be non-empty")
            if not allow_duplicate_devices and len(set(dev_t)) != len(dev_t):
                raise ValueError(
                    f"Duplicate device IDs in {dev_t}; set allow_duplicate_devices=True for testing"
                )
            for d in dev_t:
                if not (0 <= d < n_dev):
                    raise CudaExecutionError(f"Requested CUDA device {d} out of range [0, {n_dev})")
            self.devices = dev_t
        self.device_infos: dict[int, CudaDeviceInfo] = {}
        self.auto_warp_max_batch_by_device: dict[int, int] = {}
        for dev_id in dict.fromkeys(self.devices):
            self.device_infos[dev_id] = self.primary._get_cached_device_info(dev_id)
            self.auto_warp_max_batch_by_device[dev_id] = (
                self.primary.effective_auto_warp_max_batch(dev_id)
            )
            if self.primary._has_device_tables():
                self.primary._ensure_device_tables(dev_id)

    def close(self) -> None:
        self.primary.close()

    def __enter__(self) -> MultiGpuFusedEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def run_trajectories(
        self,
        *,
        keys: Sequence[int] | np.ndarray,
        signs: Sequence[int] | np.ndarray,
        policies: Sequence[int | str | PolicyMode] | np.ndarray,
        world: WorldFieldParams | None = None,
        world_params_batch: Sequence[WorldFieldParams] | None = None,
        bath_uM: np.ndarray | float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        initial_ring_states: np.ndarray | Sequence[int] | None = None,
        initial_motor_states: np.ndarray | Sequence[int] | None = None,
        seed_jump_copies: np.ndarray | Sequence[int] | None = None,
        imposed: np.ndarray | None = None,
        levels: np.ndarray | None = None,
        bath_tape_uM: np.ndarray | None = None,
        bath_tape_window: tuple[int, int] | None = None,
        record_exch_bath: bool = False,
        chebyshev_tables: Sequence[ChebyshevPolicyTable] | None = None,
        table_ids: Sequence[int] | np.ndarray | None = None,
        precomputed_tapes: PrecomputedTapeInput | None = None,
        proposal_bound_rate_s: float | None = None,
        exit_bound_rate_s: float | None = None,
        direction_tape: DirectionTapeInput | None = None,
        record_direction_tape: bool = False,
        decoupled_native_ring: bool = False,
        allow_cross_schedule_intervention: bool = False,
        adaptive_substep: AdaptiveSubstepConfig | None = None,
        max_thinned_log: int = 0,
        max_jump_log: int = 0,
        record_command_schedules: bool | None = None,
        sample_frames: Sequence[int] | np.ndarray | None = None,
        sample_fields: Sequence[str] | None = None,
        initial_tangents: np.ndarray | None = None,
        initial_tangent: np.ndarray | None = None,
        initial_pivot_shape: np.ndarray | None = None,
        **kwargs,
    ) -> BatchResult:
        """Shard a batch deterministically across ``self.devices`` via ``cudaSetDevice``.

        Preserves key/table locality across shards, slices & remaps ``chebyshev_tables``
        locally per shard, slices ``precomputed_tapes``, ``direction_tape``,
        ``world_params_batch``, rank-2 initial states, and ``bath_tape_uM`` cleanly,
        reassembles outputs in exact original row order, and reports true outer
        whole-call ``wall_ms``.
        """
        t_outer0 = time.perf_counter()
        keys_arr = np.ascontiguousarray(keys, dtype=np.uint64)
        if keys_arr.ndim != 1 or keys_arr.shape[0] <= 0:
            raise ValueError("Batch size B must be positive and keys must be 1D")
        B = int(keys_arr.shape[0])

        tids_arr = (
            np.ascontiguousarray(table_ids, dtype=np.int32) if table_ids is not None else None
        )
        index_groups = _partition_indices(
            B, len(self.devices), keys=keys_arr, table_ids=tids_arr
        )
        if len(index_groups) == 1:
            return self.primary.run_trajectories(
                keys=keys_arr,
                signs=signs,
                policies=policies,
                world=world,
                world_params_batch=world_params_batch,
                bath_uM=bath_uM,
                seed_x=seed_x,
                seed_delta=seed_delta,
                initial_ring_states=initial_ring_states,
                initial_motor_states=initial_motor_states,
                seed_jump_copies=seed_jump_copies,
                imposed=imposed,
                levels=levels,
                bath_tape_uM=bath_tape_uM,
                bath_tape_window=bath_tape_window,
                record_exch_bath=record_exch_bath,
                chebyshev_tables=chebyshev_tables,
                table_ids=table_ids,
                precomputed_tapes=precomputed_tapes,
                proposal_bound_rate_s=proposal_bound_rate_s,
                exit_bound_rate_s=exit_bound_rate_s,
                direction_tape=direction_tape,
                record_direction_tape=record_direction_tape,
                decoupled_native_ring=decoupled_native_ring,
                allow_cross_schedule_intervention=allow_cross_schedule_intervention,
                adaptive_substep=adaptive_substep,
                max_thinned_log=max_thinned_log,
                max_jump_log=max_jump_log,
                record_command_schedules=record_command_schedules,
                sample_frames=sample_frames,
                sample_fields=sample_fields,
                initial_tangents=initial_tangents,
                initial_tangent=initial_tangent,
                initial_pivot_shape=initial_pivot_shape,
                device_id=self.devices[0],
                **kwargs,
            )

        # Validate top-level array shapes before spawning shard threads
        signs_arr = np.ascontiguousarray(signs, dtype=np.int32)
        if signs_arr.shape != (B,):
            raise ValueError(f"signs shape {signs_arr.shape} != ({B},)")
        pol_arr = np.ascontiguousarray(
            [int(parse_policy_mode(p)) for p in policies], dtype=np.int32
        )
        if pol_arr.shape != (B,):
            raise ValueError(f"policies shape {pol_arr.shape} != ({B},)")
        if tids_arr is not None and tids_arr.shape != (B,):
            raise ValueError(f"table_ids shape {tids_arr.shape} != ({B},)")
        eff_init_tan_in = _resolve_initial_tangents_arg(initial_tangents, initial_tangent)
        init_tan_arr = self.primary._validate_initial_tangents(
            eff_init_tan_in, B, keys_arr, precomputed_tapes
        )
        (
            eff_max_jump_log,
            eff_record_dir_tape,
            eff_max_thinned_log,
            eff_decoupled_native,
            eff_adaptive,
        ) = self.primary._validate_hook_run_options(
            pol_arr,
            max_jump_log=max_jump_log,
            record_direction_tape=record_direction_tape,
            max_thinned_log=max_thinned_log,
            decoupled_native_ring=decoupled_native_ring,
            adaptive_substep=adaptive_substep,
        )

        # Validate global shapes, clocks, world/bath, & proposal/exit bounds once up front
        n_issues, n_frames, step_ticks, exchange_ticks, h_phys = validate_clocks(
            kwargs.get("seconds", 25.0),
            kwargs.get("physics", 1),
            kwargs.get("bath", 1),
            kwargs.get("chemistry", 2),
        )
        _, _, eff_track_extents, *_ = _resolve_run_recording(
            recording_policy=kwargs.get("recording_policy"),
            tier=kwargs.get("tier"),
            recording=kwargs.get("recording"),
            base_tier=kwargs.get("base_tier"),
            viz_stride=kwargs.get("viz_stride"),
            viz_hz=kwargs.get("viz_hz"),
            viz_channels=kwargs.get("viz_channels"),
            channel_mask=kwargs.get("channel_mask"),
            accumulate_rotor_phases=kwargs.get("accumulate_rotor_phases"),
            capture_discrete_events=kwargs.get("capture_discrete_events"),
            track_extents=kwargs.get("track_extents"),
            record_frames=kwargs.get("record_frames"),
            record_events=kwargs.get("record_events"),
            record_exposure_frames=kwargs.get("record_exposure_frames"),
            record_command_schedules=record_command_schedules,
        )
        (
            bath_tape_arr,
            bt_start,
            bt_end,
            _,
            eff_record_exch_bath,
        ) = self.primary._validate_bath_tape_and_exch(
            B=B,
            n_frames=n_frames,
            step_ticks=step_ticks,
            exchange_ticks=exchange_ticks,
            bath_tape_uM=bath_tape_uM,
            bath_tape_window=bath_tape_window,
            record_exch_bath=record_exch_bath,
            levels=levels,
            world=world,
            world_params_batch=world_params_batch,
            bath_uM=bath_uM,
        )
        is_full_bath_tape = bath_tape_arr is not None and bath_tape_window is None
        _, bath_arr, sx, sd, imposed_arr, levels_arr, _, _, _, _, _ = (
            self.primary._validate_inputs(
                B=B,
                n_issues=n_issues,
                n_frames=n_frames,
                world=world,
                bath_uM=None if is_full_bath_tape else bath_uM,
                signs_arr=signs_arr,
                seed_x=seed_x,
                seed_delta=seed_delta,
                pol_arr=pol_arr,
                imposed=imposed,
                levels=levels,
                chebyshev_tables=chebyshev_tables,
                table_ids=tids_arr,
                precomputed_tapes=precomputed_tapes,
                tape_spec=kwargs.get("tape_spec"),
                proposal_bound_rate_s=proposal_bound_rate_s,
                exit_bound_rate_s=exit_bound_rate_s,
                direction_tape=direction_tape,
                allow_per_cell_bath_override=bool(
                    kwargs.get("_allow_per_cell_bath_override", False)
                ),
                keys_arr=keys_arr,
                allow_cross_schedule_intervention=allow_cross_schedule_intervention,
                world_params_batch=world_params_batch,
                decoupled_native_ring=eff_decoupled_native,
                step_ticks=step_ticks,
                h_phys=h_phys,
            )
        )
        if is_full_bath_tape:
            assert bath_tape_arr is not None
            bath_arr = np.ascontiguousarray(bath_tape_arr[:, 0], dtype=np.float64)
        eff_init_motors_arg = self.primary._resolve_direction_tape_initial_motors(
            B=B,
            pol_arr=pol_arr,
            direction_tape=direction_tape,
            initial_ring_states=initial_ring_states,
            initial_motor_states=initial_motor_states,
        )
        init_rings_arr, seed_copies_arr, init_shape_arr, init_motors_arr = (
            self.primary._validate_wave2b_initial_states(
                B=B,
                sx=sx,
                pol_arr=pol_arr,
                initial_ring_states=initial_ring_states,
                seed_jump_copies=seed_jump_copies,
                initial_pivot_shape=initial_pivot_shape,
                initial_motor_states=eff_init_motors_arg,
            )
        )
        sf_arr, _, eff_sample_fields, _ = self.primary._validate_sample_frames(
            n_frames=n_frames,
            eff_track_extents=eff_track_extents,
            sample_frames=sample_frames,
            sample_fields=sample_fields,
        )

        # Pre-warm per-device read-only tables on every target shard GPU before concurrent capture
        if self.primary._has_device_tables():
            for si in range(len(index_groups)):
                self.primary._ensure_device_tables(self.devices[si])

        def _worker(dev_id: int, idx: np.ndarray) -> BatchResult:
            sub_tables, sub_tids = _slice_tables_for_indices(
                chebyshev_tables, tids_arr, idx, pol_arr=pol_arr
            )
            sub_tapes = _slice_precomputed_tapes(precomputed_tapes, idx)
            sub_dir_tape = _slice_direction_tapes(direction_tape, idx)
            sub_worlds = _slice_world_params_batch(world_params_batch, idx)
            return self.primary.run_trajectories(
                keys=keys_arr[idx],
                signs=signs_arr[idx],
                policies=pol_arr[idx],
                world=world,
                world_params_batch=sub_worlds,
                bath_uM=bath_arr[idx] if bath_uM is not None else None,
                seed_x=sx[idx] if sx.ndim == 2 else sx,
                seed_delta=sd[idx] if sd.ndim == 2 else sd,
                initial_ring_states=(
                    init_rings_arr[idx] if init_rings_arr is not None else None
                ),
                initial_motor_states=(
                    init_motors_arr[idx] if init_motors_arr is not None else None
                ),
                seed_jump_copies=(
                    seed_copies_arr[idx] if seed_copies_arr is not None else None
                ),
                imposed=imposed_arr[idx] if imposed_arr is not None else None,
                levels=levels_arr[idx] if levels_arr is not None else None,
                bath_tape_uM=bath_tape_arr[idx] if bath_tape_arr is not None else None,
                bath_tape_window=(
                    (None if bath_tape_window is None else (bt_start, bt_end))
                    if bath_tape_arr is not None
                    else None
                ),
                record_exch_bath=eff_record_exch_bath,
                chebyshev_tables=sub_tables,
                table_ids=sub_tids,
                precomputed_tapes=sub_tapes,
                proposal_bound_rate_s=proposal_bound_rate_s,
                exit_bound_rate_s=exit_bound_rate_s,
                direction_tape=sub_dir_tape,
                record_direction_tape=eff_record_dir_tape,
                decoupled_native_ring=eff_decoupled_native,
                allow_cross_schedule_intervention=allow_cross_schedule_intervention,
                adaptive_substep=eff_adaptive,
                max_thinned_log=eff_max_thinned_log,
                max_jump_log=eff_max_jump_log,
                record_command_schedules=record_command_schedules,
                sample_frames=sf_arr,
                sample_fields=eff_sample_fields if sf_arr is not None else None,
                initial_tangents=init_tan_arr[idx] if init_tan_arr is not None else None,
                initial_pivot_shape=(
                    init_shape_arr[idx] if init_shape_arr is not None else None
                ),
                device_id=dev_id,
                **kwargs,
            )

        with ThreadPoolExecutor(max_workers=len(index_groups)) as pool:
            futs = [
                pool.submit(_worker, self.devices[si], idx)
                for si, idx in enumerate(index_groups)
            ]
            parts = [f.result() for f in futs]
        outer_wall_ms = (time.perf_counter() - t_outer0) * 1000.0
        return _reassemble_results(
            parts, index_groups, B, outer_wall_ms=outer_wall_ms, parallel_wall=True
        )

    def calibrate_chebyshev_tables(
        self,
        keys: Sequence[int] | np.ndarray,
        *,
        seconds: float = 25.0,
        grid: Sequence[float] | None = None,
        center_bath_uM: float | None = None,
        upper: float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        initial_ring_states: np.ndarray | Sequence[int] | None = None,
        initial_motor_states: np.ndarray | Sequence[int] | None = None,
        seed_jump_copies: np.ndarray | Sequence[int] | None = None,
        initial_tangents: np.ndarray | None = None,
        initial_tangent: np.ndarray | None = None,
        initial_pivot_shape: np.ndarray | None = None,
        tape_spec: PhiloxTapeSpec | None = None,
        proposal_bound_rate_s: float | None = None,
        precomputed_key_tapes: Mapping[int, Any] | None = None,
        flat_donors: Mapping[int, np.ndarray] | None = None,
        extra_levels_per_key: Sequence[float] = (),
        kernel_mode: int | str = "auto",
        exact_log: bool = False,
        use_cuda_graph: bool = True,
        issues_per_node: int = 0,
    ) -> tuple[list[ChebyshevPolicyTable], BatchResult]:
        """Calibrate K x 16-knot Chebyshev tables (fixed-donor IMPOSED) across ``self.devices``."""
        return _calibrate_chebyshev_fixed_donor(
            runner=self,
            ir=self.primary.ir,
            keys=keys,
            seconds=seconds,
            grid=grid,
            center_bath_uM=center_bath_uM,
            upper=upper,
            seed_x=seed_x,
            seed_delta=seed_delta,
            initial_ring_states=initial_ring_states,
            initial_motor_states=initial_motor_states,
            seed_jump_copies=seed_jump_copies,
            initial_tangents=initial_tangents,
            initial_tangent=initial_tangent,
            initial_pivot_shape=initial_pivot_shape,
            tape_spec=tape_spec,
            proposal_bound_rate_s=proposal_bound_rate_s,
            precomputed_key_tapes=precomputed_key_tapes,
            flat_donors=flat_donors,
            extra_levels_per_key=extra_levels_per_key,
            kernel_mode=kernel_mode,
            exact_log=exact_log,
            use_cuda_graph=use_cuda_graph,
            issues_per_node=issues_per_node,
            extra_run_kwargs={},
        )
