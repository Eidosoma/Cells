"""Persistent GPU-resident stateful step session for ``FusedCudaEngine``.

Keeps full per-cell biochemical state, Kahan compensations, discrete jump
inventories, streaming refresh queues, and mechanical body state resident on
device across incremental exchange-interval steps (160 Hz single-frame, 80 Hz
two-frame, single-launch prescribed bath tapes, or zero-copy GPU device-pointer
exchange with external continuum solvers).
"""

from __future__ import annotations

import ctypes as ct
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .graph_ir import (
    TIER_TO_RECORDING,
    AdaptiveSubstepConfig,
    ChebyshevPolicyTable,
    PhiloxTapeSpec,
    PolicyMode,
    RecordingPolicy,
    WorldFieldParams,
    parse_policy_mode,
    plan_l2_batch_chunk,
)
from .hooks import DirectionTapeBundle, extract_mark_schedule

if TYPE_CHECKING:
    from .engine import BatchResult, DirectionTapeInput, FusedCudaEngine, PrecomputedTapeInput


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


@dataclass(frozen=True)
class SessionStepSnapshot:
    """Compact per-step host readout returned by ``FusedCudaSession.step``."""

    positions: np.ndarray            # (B, 3) float64 in um
    headings: np.ndarray             # (B, 3) float64 unit vectors
    uptake_mM: np.ndarray            # (B,) float64 per-step substrate uptake (cell-volume mM);
                                     # NaN on first step() after step_prescribed()/step_device()
    cumulative_uptake_mM: np.ndarray  # (B,) float64 cumulative molecular substrate uptake (mM)
    frame_index: int
    time_s: float
    kernel_ms: float


class FusedCudaSession:
    """Persistent GPU-resident trajectory step session opened via ``FusedCudaEngine.open_session``.

    Use as a context manager (``with engine.open_session(...) as sess:``) to guarantee
    prompt release of persistent device and pinned host buffers. Calling ``step``,
    ``step_prescribed``, ``step_device``, or ``finish`` after ``finish()`` or ``close()``
    fails closed with ``RuntimeError``.
    """

    def __init__(
        self,
        engine: FusedCudaEngine,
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
    ) -> None:
        from .engine import (
            _FRAME_DT_S,
            _FRAME_HZ,
            _ISSUE_DT_S,
            CudaExecutionError,
            _CellsCfWave2bArgs,
            _ptr,
            _resolve_initial_tangents_arg,
            _resolve_run_recording,
            _slice_tables_for_indices,
            _unpack_precomputed_tapes,
            decode_cuda_error,
            resolve_kernel_mode,
            resolve_viz_channel_layout,
            validate_clocks,
        )

        # Initialize lifecycle sentinels first so __del__ is always safe on early exception
        self._handle: ct.c_void_p | None = None
        self._closed = False
        self._finished = False
        self._device_error: str | None = None
        self._engine = engine
        self._t_open0 = time.perf_counter()
        self._frame_dt_s = float(_FRAME_DT_S)
        self._frame_hz = float(_FRAME_HZ)
        self._issue_dt_s = float(_ISSUE_DT_S)

        if engine._closed:
            raise CudaExecutionError("FusedCudaEngine has been closed")

        n_issues, n_frames, step_ticks, exchange_ticks, h_phys = validate_clocks(
            seconds, physics, bath, chemistry
        )
        if not _is_strict_int(threads_per_block) or int(threads_per_block) <= 0 or int(
            threads_per_block
        ) > 1024:
            raise ValueError(
                f"threads_per_block must be in [1, 1024], got {threads_per_block!r}"
            )
        tpb = int(threads_per_block)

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
        ) = engine._validate_hook_run_options(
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
        ) = engine._validate_bath_tape_and_exch(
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
        ) = engine._validate_inputs(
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
            allow_per_cell_bath_override=(world is None and bath_uM is not None),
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

        eff_init_motors_arg = engine._resolve_direction_tape_initial_motors(
            B=B,
            pol_arr=pol_arr,
            direction_tape=direction_tape,
            initial_ring_states=initial_ring_states,
            initial_motor_states=initial_motor_states,
        )
        init_rings_arr, seed_copies_arr, init_shape_arr, init_motors_arr = (
            engine._validate_wave2b_initial_states(
                B=B,
                sx=sx,
                pol_arr=pol_arr,
                initial_ring_states=initial_ring_states,
                seed_jump_copies=seed_jump_copies,
                initial_pivot_shape=initial_pivot_shape,
                initial_motor_states=eff_init_motors_arg,
            )
        )
        self._eff_init_motors: np.ndarray | None = (
            engine._effective_initial_motor_states(
                B=B,
                pol_arr=pol_arr,
                init_rings_arr=init_rings_arr,
                init_motors_arr=init_motors_arr,
            )
            if eff_record_dir_tape
            else None
        )

        eff_viz_stride = 0
        viz_ch_names: tuple[str, ...] | None = None
        viz_col_ids: np.ndarray | None = None
        viz_times_s: np.ndarray | None = None
        if pol_obj is not None and pol_obj.tier == "viz":
            eff_viz_stride, viz_ch_names, viz_col_ids, viz_times_s = resolve_viz_channel_layout(
                pol_obj, engine.ir.n_shafts, n_frames
            )
        n_viz_ch = len(viz_ch_names) if viz_ch_names is not None else 0

        eff_max_sw = 0
        if eff_capture_switches:
            eff_max_sw = (
                int(max_switch_events)
                if max_switch_events is not None
                else max(
                    64,
                    int(math.ceil(float(seconds) * engine.ir.n_shafts * eff_proposal_bound)),
                )
            )
            if eff_max_sw <= 0:
                raise ValueError(f"max_switch_events must be positive, got {eff_max_sw!r}")

        eff_init_tan_in = _resolve_initial_tangents_arg(initial_tangents, initial_tangent)
        init_tan_arr = engine._validate_initial_tangents(
            eff_init_tan_in, B, keys_arr, precomputed_tapes
        )

        world_arr = np.ascontiguousarray(wspec.to_c_array(), dtype=np.float64)
        if device_id is None:
            dev = engine.device_id
        else:
            if not _is_strict_int(device_id) or int(device_id) < 0:
                raise ValueError(
                    f"device_id must be a non-negative integer, got {device_id!r}"
                )
            dev = int(device_id)
        dev_info = engine._get_cached_device_info(dev)
        eff_auto_warp = engine.effective_auto_warp_max_batch(dev)
        km = resolve_kernel_mode(
            B,
            kernel_mode,
            auto_warp_max_batch=eff_auto_warp,
            has_discrete_jumps=(engine.ir.discrete_jumps is not None),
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
                n_shafts=engine.ir.n_shafts,
            )
            engine._validate_tape_spec(tspec)
            if eff_record_events or eff_record_dir_tape:
                tapes_gen = engine.generate_tapes_gpu(keys_arr, seconds, tspec, device_id=dev)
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
            table_ids_arr = tids_arr if tids_arr is not None else np.zeros(B, dtype=np.int32)

        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        # Compute VRAM plan metadata for BatchResult consistency
        l2_bytes = dev_info.l2_cache_bytes or engine.tc.arch_profile.l2_cache_bytes
        chunk_plan = plan_l2_batch_chunk(
            engine.ir.n_internal,
            engine.ir.n_ports,
            engine.ir.n_pools,
            engine.ir.n_cycles,
            engine.ir.n_reactions,
            engine.ir.n_shafts,
            B,
            l2_cache_bytes=l2_bytes,
            track_extents=eff_track_extents,
            sm_count=dev_info.sm_count or 58,
            threads_per_block=tpb,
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
            has_stokes_pivot=engine.ir.stokes_pivot is not None,
            has_switch_rings=engine.ir.switch_rings is not None,
            has_refresh_queue=bool(
                engine.ir.switch_rings is not None
                and engine.ir.switch_rings.refresh_streams_per_shaft > 0
            ),
            has_direction_tape=(dir_tape_list is not None or eff_record_dir_tape),
            kernel_mode=km,
            is_rk3_simpson=bool(
                engine.ir.discrete_jumps is not None
                and engine.ir.discrete_jumps.chemistry_integrator == "rk3_simpson"
            ),
            has_world_params_batch=worlds_batch_arr is not None,
            bath_tape_len=0 if bath_tape_arr is None else int(bath_tape_arr.shape[1]),
            record_exch_bath=eff_record_exch_bath,
            n_total_exch=n_total_exch,
            has_native_direction_tape=bool(eff_decoupled_native and eff_record_dir_tape),
        )

        # Ensure persistent read-only tables (Hooks A & D) are resident on dev
        dev_tables = engine._ensure_device_tables(dev)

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

        init_pos = np.empty((B, 3), dtype=np.float64)
        init_hdg = np.empty((B, 3), dtype=np.float64)
        init_upt = np.empty(B, dtype=np.float64)
        init_err = np.empty(B, dtype=np.int32)
        handle = ct.c_void_p()

        use_open_ext = (
            sx.ndim == 2
            or sd.ndim == 2
            or init_rings_arr is not None
            or init_motors_arr is not None
            or seed_copies_arr is not None
            or init_shape_arr is not None
            or bath_tape_arr is not None
            or eff_record_exch_bath
            or (eff_decoupled_native and eff_record_dir_tape)
        )
        open_args = (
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
            tpb,
            int(eff_record_frames),
            int(eff_record_events and not use_gpu_philox),
            int(eff_record_cmd_schedules),
            int(eff_record_exp_frames),
            int(eff_record_frames and eff_track_extents),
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
            ct.c_uint64(dev_tables.coupled_lut_ptr),
            _ptr(init_tan_arr),
            int(eff_max_jump_log),
            exit_bound_c,
            ct.c_uint64(dev_tables.ring_weight_ptr),
            ct.c_uint64(dev_tables.switch_rate_ptr),
            ct.c_uint64(dev_tables.switch_log_ptr),
            _ptr(dir_tape_flat, ct.c_int32),
            _ptr(dir_tape_offsets, ct.c_int),
            int(eff_record_dir_tape),
            int(eff_max_thinned_log),
            int(eff_decoupled_native),
            int(eff_launch_double),
            float(eff_post_window),
            int(eff_post_factor),
            _ptr(worlds_batch_arr),
            _ptr(init_pos),
            _ptr(init_hdg),
            _ptr(init_upt),
            _ptr(init_err, ct.c_int),
            ct.byref(handle),
        )
        if use_open_ext:
            if not hasattr(engine.dll, "cells_cf_session_open_ext"):
                raise CudaExecutionError(
                    "Compiled CUDA library does not export cells_cf_session_open_ext"
                )
            open_ext = _CellsCfWave2bArgs(
                seed_x_batched=1 if sx.ndim == 2 else 0,
                seed_delta_batched=1 if sd.ndim == 2 else 0,
                bath_tape_start=int(bt_start),
                bath_tape_end=int(bt_end),
                record_exch_bath=1 if eff_record_exch_bath else 0,
                max_native_direction_tape_out=0,
                record_native_direction_tape=(
                    1 if (eff_decoupled_native and eff_record_dir_tape) else 0
                ),
                n_sample_frames=0,
                h_initial_ring_states=_ptr(init_rings_arr, ct.c_int),
                h_seed_jump_copies=_ptr(seed_copies_arr, ct.c_int32),
                h_initial_pivot_shape=_ptr(init_shape_arr),
                h_bath_tape=_ptr(bath_tape_arr),
                h_initial_motor_states=_ptr(init_motors_arr, ct.c_int),
            )
            rc = engine.dll.cells_cf_session_open_ext(*open_args, ct.byref(open_ext))
        else:
            rc = engine.dll.cells_cf_session_open(*open_args)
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
        if rc != 0 or not handle.value:
            raise CudaExecutionError(
                f"cells_cf_session_open failed with rc={rc}: {decode_cuda_error(rc)}"
            )

        self._handle = handle
        if np.any(init_err != 0):
            bad = np.flatnonzero(init_err != 0)
            pairs = list(zip(bad.tolist(), init_err[bad].tolist(), strict=True))[:10]
            first_code = int(init_err[bad[0]])
            self.close()
            raise CudaExecutionError(
                f"GPU session init error codes: {pairs} "
                f"(first={first_code}: {decode_cuda_error(first_code)})"
            )

        self._B = B
        self._dev = dev
        self._km = km
        self._eff_auto_warp = eff_auto_warp
        self._n_issues = n_issues
        self._n_frames = n_frames
        self._step_ticks = step_ticks
        self._exchange_ticks = exchange_ticks
        self._n_total_exch = n_total_exch
        self._eff_record_exch_bath = eff_record_exch_bath
        self._bath_tape_window = (
            (int(bt_start), int(bt_end)) if bath_tape_arr is not None else None
        )
        self._h_phys = h_phys
        self._cur_frame = 0
        self._use_gpu_philox = use_gpu_philox
        self._total_marks = total_marks
        self._offsets = offsets
        self._marks_flat = marks_flat
        self._prep_ms = prep_ms
        self._pol_obj = pol_obj
        self._resolved_tier = resolved_tier
        self._eff_track_extents = eff_track_extents
        self._eff_record_frames = eff_record_frames
        self._eff_record_events = eff_record_events
        self._eff_record_exp_frames = eff_record_exp_frames
        self._eff_accum_phases = eff_accum_phases
        self._eff_capture_switches = eff_capture_switches
        self._eff_record_cmd_schedules = eff_record_cmd_schedules
        self._eff_viz_stride = eff_viz_stride
        self._viz_ch_names = viz_ch_names
        self._viz_times_s = viz_times_s
        self._n_viz_ch = n_viz_ch
        self._eff_max_sw = eff_max_sw
        self._eff_max_jump_log = eff_max_jump_log
        self._eff_record_dir_tape = eff_record_dir_tape
        self._eff_max_thinned_log = eff_max_thinned_log
        self._eff_decoupled_native = eff_decoupled_native
        self._eff_adaptive = eff_adaptive
        self._eff_proposal_bound = eff_proposal_bound
        self._eff_exit_bound = eff_exit_bound
        self._has_worlds_batch = worlds_batch_arr is not None
        self._vram_bytes_per_cell = int(chunk_plan.vram_bytes_per_cell)
        self._prev_cum_uptake_mM: np.ndarray | None = init_upt.copy()
        self._initial_snapshot = SessionStepSnapshot(
            positions=init_pos.copy(),
            headings=init_hdg.copy(),
            uptake_mM=np.zeros(B, dtype=np.float64),
            cumulative_uptake_mM=init_upt.copy(),
            frame_index=0,
            time_s=0.0,
            kernel_ms=0.0,
        )

    @property
    def batch_size(self) -> int:
        return self._B

    @property
    def total_frames(self) -> int:
        return self._n_frames

    @property
    def total_issues(self) -> int:
        return self._n_issues

    @property
    def frame_index(self) -> int:
        return self._cur_frame

    @property
    def time_s(self) -> float:
        return float(self._cur_frame * self._frame_dt_s)

    @property
    def remaining_frames(self) -> int:
        return self._n_frames - self._cur_frame

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def initial_snapshot(self) -> SessionStepSnapshot:
        return self._initial_snapshot

    def _require_open(self, *, allow_errored: bool = False) -> ct.c_void_p:
        from .engine import CudaExecutionError

        if self._finished:
            raise RuntimeError("FusedCudaSession has already been finished")
        if self._closed or self._handle is None:
            raise RuntimeError("FusedCudaSession has been closed")
        if self._engine._closed:
            raise CudaExecutionError("Parent FusedCudaEngine has been closed")
        if not allow_errored and self._device_error is not None:
            raise CudaExecutionError(
                f"FusedCudaSession is halted after a prior device error: {self._device_error}"
            )
        return self._handle

    def _validate_n_frames(self, n_frames: int) -> int:
        if not _is_strict_int(n_frames):
            raise ValueError(f"n_frames must be a positive integer, got {n_frames!r}")
        nf = int(n_frames)
        if nf <= 0:
            raise ValueError(f"n_frames must be > 0, got {nf}")
        if self._cur_frame + nf > self._n_frames:
            raise ValueError(
                f"Step n_frames={nf} from frame_index={self._cur_frame} exceeds "
                f"total_frames={self._n_frames}"
            )
        return nf

    def __enter__(self) -> FusedCudaSession:
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        """Idempotently free persistent device and pinned host buffers."""
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._handle = None
            try:
                self._engine.dll.cells_cf_session_close(handle)
            except Exception:
                pass
        self._closed = True

    def step(
        self,
        bath_uM: np.ndarray | float | None = None,
        n_frames: int = 2,
    ) -> SessionStepSnapshot:
        """Advance all ``B`` resident cells by ``n_frames`` 160 Hz frames.

        When ``bath_uM`` is provided (scalar or shape ``(B,)`` finite ``> 0``), holds that
        bath concentration fixed over all ``n_frames`` frames; when ``None``, evaluates the
        configured ``world`` / ``world_params_batch`` / ``levels`` field identically to
        monolithic ``run_trajectories``.

        Note: ``uptake_mM`` reports the delta of ``cumulative_uptake_mM`` since the previous
        ``step()`` (or open). Because ``step_prescribed()`` and ``step_device()`` do not pull
        cumulative uptake back to host, the first ``step()`` immediately after either call
        reports ``uptake_mM = NaN`` while ``cumulative_uptake_mM`` remains exact, and
        subsequent ``step()`` calls resume exact per-step deltas.
        """
        from .engine import CudaExecutionError, _ptr, decode_cuda_error

        handle = self._require_open()
        nf = self._validate_n_frames(n_frames)

        bath_arr: np.ndarray | None = None
        if bath_uM is not None:
            if isinstance(bath_uM, (bool, np.bool_)):
                raise ValueError(f"bath_uM must be numeric, got {bath_uM!r}")
            raw = np.asarray(bath_uM)
            if raw.dtype == np.bool_ or not (
                np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
            ):
                raise ValueError(f"bath_uM must have numeric dtype, got {raw.dtype!r}")
            if raw.ndim == 0:
                val = float(raw.item())
                if not (math.isfinite(val) and val > 0.0):
                    raise ValueError(f"bath_uM must be finite and > 0.0, got {val!r}")
                bath_arr = np.full(self._B, val, dtype=np.float64)
            elif raw.ndim == 1 and raw.shape == (self._B,):
                bath_arr = np.ascontiguousarray(raw, dtype=np.float64)
                if not (np.all(np.isfinite(bath_arr)) and np.all(bath_arr > 0.0)):
                    raise ValueError("bath_uM entries must be finite and strictly positive")
            else:
                raise ValueError(
                    f"bath_uM must be scalar or shape ({self._B},), got shape {raw.shape}"
                )

        pos = np.empty((self._B, 3), dtype=np.float64)
        hdg = np.empty((self._B, 3), dtype=np.float64)
        cum_upt = np.empty(self._B, dtype=np.float64)
        err_codes = np.empty(self._B, dtype=np.int32)
        kern_ms = ct.c_double(0.0)

        rc = self._engine.dll.cells_cf_session_step(
            handle,
            _ptr(bath_arr),
            nf,
            _ptr(pos),
            _ptr(hdg),
            _ptr(cum_upt),
            _ptr(err_codes, ct.c_int),
            ct.byref(kern_ms),
        )
        if rc != 0:
            msg = f"cells_cf_session_step failed with rc={rc}: {decode_cuda_error(rc)}"
            if rc > 0:
                self._device_error = msg
            raise CudaExecutionError(msg)
        self._cur_frame += nf
        if np.any(err_codes != 0):
            bad = np.flatnonzero(err_codes != 0)
            pairs = list(zip(bad.tolist(), err_codes[bad].tolist(), strict=True))[:10]
            first_code = int(err_codes[bad[0]])
            msg = (
                f"GPU session step error codes at frame {self._cur_frame}: {pairs} "
                f"(first={first_code}: {decode_cuda_error(first_code)})"
            )
            self._device_error = msg
            raise CudaExecutionError(msg)

        if self._prev_cum_uptake_mM is not None:
            step_upt = cum_upt - self._prev_cum_uptake_mM
        else:
            step_upt = np.full(self._B, np.nan, dtype=np.float64)
        self._prev_cum_uptake_mM = cum_upt.copy()

        return SessionStepSnapshot(
            positions=pos,
            headings=hdg,
            uptake_mM=step_upt,
            cumulative_uptake_mM=cum_upt,
            frame_index=self._cur_frame,
            time_s=float(self._cur_frame * self._frame_dt_s),
            kernel_ms=float(kern_ms.value),
        )

    def step_prescribed(self, bath_uM_frames: np.ndarray) -> float:
        """Upload per-frame forced bath tape ``(n_frames, B)`` and advance in one GPU launch.

        Resets the host per-step uptake baseline so a subsequent ``step()`` reports
        ``uptake_mM = NaN`` while ``cumulative_uptake_mM`` remains exact.
        """
        from .engine import CudaExecutionError, _ptr, decode_cuda_error

        handle = self._require_open()
        raw = np.asarray(bath_uM_frames)
        if raw.dtype == np.bool_ or not (
            np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
        ):
            raise ValueError(f"bath_uM_frames must have numeric dtype, got {raw.dtype!r}")
        if raw.ndim != 2 or raw.shape[1] != self._B:
            raise ValueError(
                f"bath_uM_frames must have shape (n_frames, {self._B}), got {raw.shape}"
            )
        nf = self._validate_n_frames(int(raw.shape[0]))
        arr = np.ascontiguousarray(raw, dtype=np.float64)
        if not (np.all(np.isfinite(arr)) and np.all(arr > 0.0)):
            raise ValueError("bath_uM_frames must be finite and strictly positive")

        err_codes = np.empty(self._B, dtype=np.int32)
        kern_ms = ct.c_double(0.0)
        rc = self._engine.dll.cells_cf_session_step_prescribed(
            handle,
            _ptr(arr),
            nf,
            _ptr(err_codes, ct.c_int),
            ct.byref(kern_ms),
        )
        if rc != 0:
            msg = f"cells_cf_session_step_prescribed failed with rc={rc}: {decode_cuda_error(rc)}"
            if rc > 0:
                self._device_error = msg
            raise CudaExecutionError(msg)
        self._cur_frame += nf
        self._prev_cum_uptake_mM = None
        if np.any(err_codes != 0):
            bad = np.flatnonzero(err_codes != 0)
            pairs = list(zip(bad.tolist(), err_codes[bad].tolist(), strict=True))[:10]
            first_code = int(err_codes[bad[0]])
            msg = (
                f"GPU session prescribed step error codes at frame {self._cur_frame}: {pairs} "
                f"(first={first_code}: {decode_cuda_error(first_code)})"
            )
            self._device_error = msg
            raise CudaExecutionError(msg)
        return float(kern_ms.value)

    def step_device(
        self,
        d_bath_ptr: int = 0,
        n_frames: int = 2,
        d_pos_ptr: int = 0,
        d_uptake_ptr: int = 0,
    ) -> float:
        """Advance ``n_frames`` frames exchanging device-resident pointers with zero data copies.

        When non-zero, ``d_pos_ptr`` receives ``(B, 3)`` float64 positions (um) and
        ``d_uptake_ptr`` receives ``(B,)`` float64 **cumulative** ``view_molecular_substrate_mM``
        (cell-volume mM, not a per-step delta; coupled solvers should difference against their
        previous device snapshot to obtain per-step uptake). The session stream is synchronized
        before returning so any non-zero device error code fails closed immediately with
        ``CudaExecutionError`` and halts subsequent step calls. Also resets the host ``step()``
        uptake baseline so a subsequent ``step()`` reports ``uptake_mM = NaN`` while
        ``cumulative_uptake_mM`` remains exact.
        """
        from .engine import CudaExecutionError, decode_cuda_error

        handle = self._require_open()
        nf = self._validate_n_frames(n_frames)
        for pname, pval in (
            ("d_bath_ptr", d_bath_ptr),
            ("d_pos_ptr", d_pos_ptr),
            ("d_uptake_ptr", d_uptake_ptr),
        ):
            if not _is_strict_int(pval) or int(pval) < 0:
                raise ValueError(f"{pname} must be a non-negative integer pointer, got {pval!r}")

        kern_ms = ct.c_double(0.0)
        rc = self._engine.dll.cells_cf_session_step_device_ptrs(
            handle,
            ct.c_uint64(int(d_bath_ptr)),
            nf,
            ct.c_uint64(int(d_pos_ptr)),
            ct.c_uint64(int(d_uptake_ptr)),
            ct.byref(kern_ms),
        )
        if rc != 0:
            msg = (
                f"cells_cf_session_step_device_ptrs failed with rc={rc}: "
                f"{decode_cuda_error(rc)}"
            )
            if rc > 0:
                self._cur_frame += nf
                self._prev_cum_uptake_mM = None
                self._device_error = msg
            raise CudaExecutionError(msg)
        self._cur_frame += nf
        self._prev_cum_uptake_mM = None
        return float(kern_ms.value)

    def finish(self, *, require_complete: bool = True) -> BatchResult:
        """Finalize session on GPU, copy outputs D2H, release VRAM, and return ``BatchResult``."""
        from .engine import (
            BatchResult,
            CudaExecutionError,
            _CellsCfWave2bFinishArgs,
            _ptr,
            decode_cuda_error,
        )

        handle = self._require_open(allow_errored=True)
        if not isinstance(require_complete, bool):
            raise ValueError(f"require_complete must be a bool, got {require_complete!r}")
        if require_complete and self._cur_frame != self._n_frames:
            raise ValueError(
                f"Session incomplete: frame_index={self._cur_frame} != "
                f"total_frames={self._n_frames} (pass require_complete=False to finalize early)"
            )

        ir = self._engine.ir
        B = self._B
        n_issues = self._n_issues
        n_frames = self._n_frames
        is_partial = self._cur_frame < n_frames
        n_done_frames = self._cur_frame + 1
        n_done_issues = (self._cur_frame // 2) + 1
        completed_time_s = float(self._cur_frame * self._frame_dt_s)
        edge_time_s = float(self._cur_frame * (self._step_ticks // 2)) * self._h_phys
        total_marks = self._total_marks
        view_width = 51 + 3 * ir.n_shafts
        event_width = 20 + 2 * ir.n_shafts

        events_flat = (
            np.full((max(total_marks, 1), event_width), np.nan, dtype=np.float64)
            if (self._eff_record_events and not self._use_gpu_philox)
            else None
        )
        proposed = (
            np.empty((B, n_issues + 1, ir.n_shafts), dtype=np.float64)
            if self._eff_record_cmd_schedules
            else None
        )
        applied = (
            np.empty((B, n_issues + 1, ir.n_shafts), dtype=np.float64)
            if self._eff_record_cmd_schedules
            else None
        )
        frames_low = (
            np.empty((B, n_frames + 1), dtype=np.float64)
            if self._eff_record_exp_frames
            else None
        )
        final_view = np.empty((B, view_width), dtype=np.float64)
        final_delta = np.empty((B, ir.n_pools), dtype=np.float64)
        final_x = np.empty((B, ir.n_internal), dtype=np.float64)
        final_cycles = np.empty((B, ir.n_cycles), dtype=np.float64)
        final_extents = (
            np.empty((B, ir.n_reactions), dtype=np.float64)
            if self._eff_track_extents
            else None
        )
        final_heat = np.empty((B, 3), dtype=np.float64)
        final_low = np.empty(B, dtype=np.float64)
        err_codes = np.empty(B, dtype=np.int32)
        timings_arr = np.zeros(4, dtype=np.float64)

        if self._eff_record_frames:
            frames_view = np.empty((B, n_frames + 1, view_width), dtype=np.float64)
            frames_delta = np.empty((B, n_frames + 1, ir.n_pools), dtype=np.float64)
            frames_x = np.empty((B, n_frames + 1, ir.n_internal), dtype=np.float64)
            frames_cycles = np.empty((B, n_frames + 1, ir.n_cycles), dtype=np.float64)
            frames_extents = (
                np.empty((B, n_frames + 1, ir.n_reactions), dtype=np.float64)
                if self._eff_track_extents
                else None
            )
        else:
            frames_view = frames_delta = frames_x = frames_cycles = frames_extents = None

        viz_frames: np.ndarray | None = None
        if self._eff_viz_stride > 0 and self._viz_times_s is not None:
            viz_frames = np.empty((B, len(self._viz_times_s), self._n_viz_ch), dtype=np.float64)

        sw_events_buf: np.ndarray | None = None
        sw_counts_buf: np.ndarray | None = None
        if self._eff_capture_switches:
            sw_events_buf = np.empty((B, self._eff_max_sw, 4), dtype=np.float64)
            sw_counts_buf = np.zeros(B, dtype=np.int32)

        final_rotor_phases = (
            np.empty((B, ir.n_shafts + 1), dtype=np.float64) if self._eff_accum_phases else None
        )
        final_pivot_aux = (
            np.empty((B, 4), dtype=np.float64) if ir.stokes_pivot is not None else None
        )
        final_jump_stats = (
            np.empty((B, 4), dtype=np.float64) if ir.discrete_jumps is not None else None
        )
        final_jump_copies = (
            np.empty((B, ir.discrete_jumps.n_jump_species), dtype=np.int32)
            if ir.discrete_jumps is not None
            else None
        )
        jump_log_buf: np.ndarray | None = None
        jump_log_counts: np.ndarray | None = None
        jump_log_overflow: np.ndarray | None = None
        if ir.discrete_jumps is not None and self._eff_max_jump_log > 0:
            jump_log_buf = np.empty((B, self._eff_max_jump_log, 2), dtype=np.float64)
            jump_log_counts = np.zeros(B, dtype=np.int32)
            jump_log_overflow = np.zeros(B, dtype=np.int32)

        final_switch_stats = (
            np.empty((B, 5), dtype=np.float64) if ir.switch_rings is not None else None
        )
        final_ring_states = (
            np.empty((B, ir.n_shafts), dtype=np.int32) if ir.switch_rings is not None else None
        )
        final_native_ring_states = (
            np.empty((B, ir.n_shafts), dtype=np.int32)
            if (ir.switch_rings is not None and self._eff_decoupled_native)
            else None
        )
        dir_tape_out_flat: np.ndarray | None = None
        max_dir_tape_out = 0
        if self._eff_record_dir_tape and not is_partial:
            max_dir_tape_out = max(total_marks, 1)
            dir_tape_out_flat = np.zeros(max_dir_tape_out, dtype=np.int32)

        native_dir_tape_out_flat: np.ndarray | None = None
        max_native_dir_tape_out = 0
        if self._eff_record_dir_tape and self._eff_decoupled_native and not is_partial:
            max_native_dir_tape_out = max(total_marks, 1)
            native_dir_tape_out_flat = np.zeros(max_native_dir_tape_out, dtype=np.int32)

        exch_bath_out = (
            np.empty((B, self._n_total_exch + 1), dtype=np.float64)
            if self._eff_record_exch_bath
            else None
        )

        completed_marks = np.full(B, -1, dtype=np.int32)

        thinned_log_buf: np.ndarray | None = None
        thinned_log_counts: np.ndarray | None = None
        thinned_log_overflow: np.ndarray | None = None
        if ir.switch_rings is not None and self._eff_max_thinned_log > 0:
            thinned_log_buf = np.empty((B, self._eff_max_thinned_log, 3), dtype=np.float64)
            thinned_log_counts = np.zeros(B, dtype=np.uint32)
            thinned_log_overflow = np.zeros(B, dtype=np.int32)

        use_finish_ext = (
            native_dir_tape_out_flat is not None
            or final_native_ring_states is not None
            or exch_bath_out is not None
        )
        finish_args = (
            handle,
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
            _ptr(final_pivot_aux),
            _ptr(jump_log_buf),
            _ptr(jump_log_counts, ct.c_int),
            _ptr(jump_log_overflow, ct.c_int),
            _ptr(final_jump_stats),
            _ptr(dir_tape_out_flat, ct.c_int32),
            int(max_dir_tape_out),
            _ptr(thinned_log_buf),
            _ptr(thinned_log_counts, ct.c_uint32),
            _ptr(thinned_log_overflow, ct.c_int),
            _ptr(final_switch_stats),
            _ptr(final_ring_states, ct.c_int),
            _ptr(final_jump_copies, ct.c_int32),
            _ptr(completed_marks, ct.c_int),
        )
        try:
            if use_finish_ext:
                if not hasattr(self._engine.dll, "cells_cf_session_finish_ext"):
                    raise CudaExecutionError(
                        "Compiled CUDA library does not export cells_cf_session_finish_ext"
                    )
                fin_ext = _CellsCfWave2bFinishArgs(
                    max_native_direction_tape_out=int(max_native_dir_tape_out),
                    max_exch_bath_len=(
                        int(self._n_total_exch + 1) if exch_bath_out is not None else 0
                    ),
                    h_native_direction_tape_out=_ptr(native_dir_tape_out_flat, ct.c_int32),
                    h_final_native_ring_states=_ptr(final_native_ring_states, ct.c_int),
                    h_exch_bath_out=_ptr(exch_bath_out),
                )
                rc = self._engine.dll.cells_cf_session_finish_ext(*finish_args, ct.byref(fin_ext))
            else:
                rc = self._engine.dll.cells_cf_session_finish(*finish_args)
        finally:
            self._finished = True
            self.close()

        wall_ms = (time.perf_counter() - self._t_open0) * 1000.0
        if rc != 0:
            raise CudaExecutionError(
                f"cells_cf_session_finish failed with rc={rc}: {decode_cuda_error(rc)}"
            )
        if np.any(err_codes != 0):
            bad = np.flatnonzero(err_codes != 0)
            pairs = list(zip(bad.tolist(), err_codes[bad].tolist(), strict=True))[:10]
            first_code = int(err_codes[bad[0]])
            raise CudaExecutionError(
                f"GPU session finalize error codes: {pairs} "
                f"(first={first_code}: {decode_cuda_error(first_code)})"
            )

        if np.any(completed_marks < -1):
            bad_cm = int(np.flatnonzero(completed_marks < -1)[0])
            raise CudaExecutionError(
                f"GPU session finalize reported invalid negative completed_marks[{bad_cm}]="
                f"{int(completed_marks[bad_cm])}"
            )
        if self._offsets is not None:
            if not is_partial:
                for b in range(B):
                    m_tot = int(self._offsets[b + 1]) - int(self._offsets[b])
                    cm_b = int(completed_marks[b])
                    if cm_b != m_tot:
                        raise CudaExecutionError(
                            f"GPU session finalized full horizon with incomplete or out-of-range "
                            f"mark consumption on cell {b}: completed_marks={cm_b} != "
                            f"scheduled={m_tot}"
                        )
            else:
                has_sentinel = bool(np.any(completed_marks == -1))
                has_non_sentinel = bool(np.any(completed_marks >= 0))
                if has_sentinel and has_non_sentinel:
                    raise CudaExecutionError(
                        "GPU session finalize reported mixed populated and sentinel (-1) "
                        "completed_marks on partial run"
                    )
                if has_non_sentinel:
                    for b in range(B):
                        m_tot = int(self._offsets[b + 1]) - int(self._offsets[b])
                        cm_b = int(completed_marks[b])
                        if cm_b < 0 or cm_b > m_tot:
                            raise CudaExecutionError(
                                f"GPU session partial finalize reported out-of-range "
                                f"completed_marks[{b}]={cm_b} (scheduled={m_tot})"
                            )

        events_per_cell: list[np.ndarray] | None = None
        if events_flat is not None and self._offsets is not None:
            if is_partial:
                events_per_cell = []
                for b in range(B):
                    m_beg = int(self._offsets[b])
                    m_end = int(self._offsets[b + 1])
                    m_tot = m_end - m_beg
                    cm_b = int(completed_marks[b])
                    if cm_b >= 0:
                        n_done = cm_b
                    elif self._cur_frame == 0 or m_tot == 0 or self._marks_flat is None:
                        n_done = 0
                    else:
                        n_done = int(
                            np.searchsorted(
                                self._marks_flat[m_beg:m_end, 0], edge_time_s, side="right"
                            )
                        )
                    if n_done > 0:
                        events_per_cell.append(events_flat[m_beg : m_beg + n_done].copy())
                    else:
                        events_per_cell.append(np.empty((0, event_width), dtype=np.float64))
            else:
                events_per_cell = [
                    events_flat[int(self._offsets[b]) : int(self._offsets[b + 1])].copy()
                    for b in range(B)
                ]

        viz_times_out = self._viz_times_s
        if is_partial:
            if proposed is not None:
                proposed = proposed[:, :n_done_issues, :].copy()
            if applied is not None:
                applied = applied[:, :n_done_issues, :].copy()
            if frames_low is not None:
                frames_low = frames_low[:, :n_done_frames].copy()
            if frames_view is not None:
                frames_view = frames_view[:, :n_done_frames, :].copy()
            if frames_delta is not None:
                frames_delta = frames_delta[:, :n_done_frames, :].copy()
            if frames_x is not None:
                frames_x = frames_x[:, :n_done_frames, :].copy()
            if frames_cycles is not None:
                frames_cycles = frames_cycles[:, :n_done_frames, :].copy()
            if frames_extents is not None:
                frames_extents = frames_extents[:, :n_done_frames, :].copy()
            if self._eff_viz_stride > 0 and self._viz_times_s is not None:
                n_done_viz = (self._cur_frame // self._eff_viz_stride) + 1
                if viz_frames is not None:
                    viz_frames = viz_frames[:, :n_done_viz, :].copy()
                viz_times_out = self._viz_times_s[:n_done_viz].copy()
            if exch_bath_out is not None:
                exch_per_frame = (self._step_ticks // 2) // self._exchange_ticks
                n_done_exch = self._cur_frame * exch_per_frame + 1
                exch_bath_out = exch_bath_out[:, :n_done_exch].copy()

        viz_switches: list[np.ndarray] | None = None
        sw_overflow = False
        if sw_events_buf is not None and sw_counts_buf is not None:
            sw_overflow = bool(np.any(sw_counts_buf > self._eff_max_sw))
            viz_switches = [
                sw_events_buf[b, : min(int(sw_counts_buf[b]), self._eff_max_sw)].copy()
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
                jump_log_buf[b, : min(int(jump_log_counts[b]), self._eff_max_jump_log)].copy()
                for b in range(B)
            ]

        recorded_dir_bundle: DirectionTapeBundle | None = None
        recorded_nat_dir_bundle: DirectionTapeBundle | None = None
        if (
            dir_tape_out_flat is not None
            and self._offsets is not None
            and self._marks_flat is not None
        ):
            per_cell_dt = tuple(
                dir_tape_out_flat[int(self._offsets[b]) : int(self._offsets[b + 1])].copy()
                if int(self._offsets[b + 1]) > int(self._offsets[b])
                else np.empty(0, dtype=np.int32)
                for b in range(B)
            )
            per_cell_sched = tuple(
                extract_mark_schedule(
                    self._marks_flat[int(self._offsets[b]) : int(self._offsets[b + 1])]
                    if int(self._offsets[b + 1]) > int(self._offsets[b])
                    else np.zeros((0, 7), dtype=np.float64)
                )
                for b in range(B)
            )
            eff_init_motors = getattr(self, "_eff_init_motors", None)
            recorded_dir_bundle = DirectionTapeBundle(
                tapes=per_cell_dt,
                bound_rate_s=float(self._eff_proposal_bound),
                exit_bound_rate_s=self._eff_exit_bound,
                n_shafts=ir.n_shafts,
                event_mode="reversible" if self._eff_exit_bound is not None else "baseline",
                issue_dt_s=self._issue_dt_s,
                n_issues=int(n_issues),
                duration_s=float(n_issues * self._issue_dt_s),
                event_schedules=per_cell_sched,
                initial_motor_states=eff_init_motors,
            )
            if native_dir_tape_out_flat is not None:
                per_cell_nat = tuple(
                    native_dir_tape_out_flat[
                        int(self._offsets[b]) : int(self._offsets[b + 1])
                    ].copy()
                    if int(self._offsets[b + 1]) > int(self._offsets[b])
                    else np.empty(0, dtype=np.int32)
                    for b in range(B)
                )
                recorded_nat_dir_bundle = DirectionTapeBundle(
                    tapes=per_cell_nat,
                    bound_rate_s=float(self._eff_proposal_bound),
                    exit_bound_rate_s=self._eff_exit_bound,
                    n_shafts=ir.n_shafts,
                    event_mode="reversible" if self._eff_exit_bound is not None else "baseline",
                    issue_dt_s=self._issue_dt_s,
                    n_issues=int(n_issues),
                    duration_s=float(n_issues * self._issue_dt_s),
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
                thinned_log_buf[
                    b, : min(int(thinned_log_counts[b]), self._eff_max_thinned_log)
                ].copy()
                for b in range(B)
            ]

        unmeasured_fields: tuple[str, ...] = (
            ()
            if self._eff_track_extents
            else ("final_extents", "stoich_uM", "pools_mM", "cell_work_pJ", "network_work_pJ")
        )
        meta: dict[str, Any] = {
            "recording_tier": self._resolved_tier,
            "recording_mode": TIER_TO_RECORDING[self._resolved_tier],
            "base_tier": (
                self._pol_obj.base_tier
                if self._pol_obj is not None
                else ("study" if self._eff_track_extents else "endpoint")
            ),
            "checks_enabled": bool(self._eff_track_extents),
            "unmeasured_fields": unmeasured_fields,
            "accumulate_rotor_phases": bool(self._eff_accum_phases),
            "record_command_schedules": bool(self._eff_record_cmd_schedules),
            "proposal_bound_rate_s": float(self._eff_proposal_bound),
            "exit_bound_rate_s": self._eff_exit_bound,
            "vram_bytes_per_cell": self._vram_bytes_per_cell,
            "viz_stride": self._eff_viz_stride if self._eff_viz_stride > 0 else None,
            "viz_hz": (self._frame_hz / self._eff_viz_stride)
            if self._eff_viz_stride > 0
            else None,
            "switch_events_overflow": sw_overflow,
            "jump_log_overflow": jump_overflow,
            "thinned_log_overflow": thinned_overflow,
            "kernel_mode": "thread" if self._km == 0 else "warp",
            "auto_warp_max_batch": int(self._eff_auto_warp),
            "decoupled_native_ring": bool(self._eff_decoupled_native),
            "adaptive_substep": (
                None if self._eff_adaptive is None else self._eff_adaptive.to_dict()
            ),
            "heterogeneous_worlds": self._has_worlds_batch,
            "device_id": self._dev,
            "n_parts": 1,
            "session_mode": True,
            "completed_frames": int(self._cur_frame),
            "total_frames": int(n_frames),
            "partial_run": bool(is_partial),
            "completed_time_s": completed_time_s,
            "total_time_s": float(n_frames * self._frame_dt_s),
            "direction_tape_suppressed": bool(is_partial and self._eff_record_dir_tape),
            "bath_tape_window": self._bath_tape_window,
            "n_total_exch": int(self._n_total_exch),
            "exch_hz": float(self._n_total_exch / (n_issues * self._issue_dt_s)),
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
                "prep_ms": float(self._prep_ms),
                "h2d_ms": float(timings_arr[0]),
                "capture_ms": float(timings_arr[1]),
                "kernel_ms": float(timings_arr[2]),
                "d2h_ms": float(timings_arr[3]),
                "wall_ms": wall_ms,
            },
            viz_frames=viz_frames,
            viz_times_s=viz_times_out,
            viz_channel_names=self._viz_ch_names,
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
            recording_tier=self._resolved_tier,
            metadata=meta,
            native_direction_tape=recorded_nat_dir_bundle,
            final_native_ring_states=final_native_ring_states,
            exch_bath_uM=exch_bath_out,
        )


__all__ = [
    "FusedCudaSession",
    "SessionStepSnapshot",
]
