"""Generic heterogeneous CPU+GPU execution and cross-project runtime contracts.

Project-agnostic execution infrastructure shared across Cells workloads (whole-cell models,
tissues, continuum grids, ``vector_windows``, ``LiveMotorSession``, fused device backends, and
passive ``cells.records.spatial_replay`` packaging):

1. ``CpuPoolBackend``: CUDA/JAX-safe ``spawn`` CPU worker pool with explicit core reservation
   (host submission cores per GPU plus optional async-overlap cores), 1-to-1 ``sched_setaffinity``
   pinning, single-threaded BLAS/OpenMP, normal scheduling priority (``nice == 0``), and structured
   worker health probes.
2. ``HybridExecutor``: dynamic deque work-stealing across complete logical work units (keys,
   replicates, or worlds) with saturated left-end GPU chunks, right-end CPU stealing, a
   ``cpu_tail_guard`` straggler guard, ``cpu_only_below`` small-batch routing, automatic local
   table remapping, exact ``0..N-1`` order reassembly, rich provenance, and fail-closed error
   propagation.
3. ``remap_local_tables`` / ``slice_batch_inputs``: deterministic per-chunk table extraction and
   local ``0..K_sub-1`` index remapping with pre-dispatch bounds and shape validation.
4. ``AsyncPipelineOverlap``: bounded asynchronous overlap of independent CPU audits, input
   preparation, and passive ``cells.records.spatial_replay.write`` (``@3``) packaging with
   backpressure and fail-closed draining.
5. Standardized cross-project GPU/hybrid engineering contracts:
   - ``validate_clock_and_batch_inputs``: strict pre-launch clock commensurability, shape, policy,
     finiteness, and table-bounds validation.
   - ``compute_compiler_fingerprint`` & ``SeedProvenance`` / ``verify_seed_provenance``: complete
     IEEE-754-exact SHA-256 compiler input fingerprinting (with runtime-key exclusion) and
     cross-spec seed reuse guards.
   - ``evaluate_trajectory_audit`` & ``run_cancelling_fault_self_check``: ``study`` vs ``quick``
     audit separation (explicit ``None``/``unmeasured``, never silent ``0.0``), full-class
     coverage, independent boundary-work reconstruction, and cancelling-fault self-checks.
   - ``BenchmarkBreakdown`` & ``probe_gpu_exclusivity``: matched full-horizon benchmark records
     that reject extrapolated or inconsistent timings, plus ``nvidia-smi`` contention probing.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import inspect
import math
import multiprocessing as mp
import os
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from cells.definitions.specs import ConfigError

__all__ = [
    "AsyncPipelineMetrics",
    "AsyncPipelineOverlap",
    "AsyncTaskHandle",
    "AuditCallableProtocol",
    "AuditCheckResult",
    "AuditFailedError",
    "AuditReport",
    "BatchRunnerProtocol",
    "BenchmarkBreakdown",
    "CancellingFaultSelfCheckReport",
    "ClassAuditReport",
    "ClockValidationResult",
    "CoreAllocation",
    "CpuPoolBackend",
    "DeviceBatchRunnerProtocol",
    "GpuDeviceProbe",
    "GpuExclusivityReport",
    "GpuProcessInfo",
    "HybridBatchResult",
    "HybridExecutor",
    "LocalTableSlice",
    "LogicalUnit",
    "ReplayPackCallableProtocol",
    "SeedProvenance",
    "SeedVerificationResult",
    "TrajectoryAuditInput",
    "WorkerInfo",
    "WorkerProbeReport",
    "allocate_cpu_cores",
    "compute_compiler_fingerprint",
    "current_peak_rss_mib",
    "evaluate_trajectory_audit",
    "get_worker_core",
    "get_worker_state",
    "hash_seed_state",
    "partition_logical_units",
    "probe_gpu_exclusivity",
    "reassemble_batch_outputs",
    "remap_local_tables",
    "run_cancelling_fault_self_check",
    "select_cpu_ids",
    "slice_batch_inputs",
    "validate_clock_and_batch_inputs",
    "verify_seed_provenance",
]

_SINGLE_THREAD_ENV_VARS: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Process-local worker state initialized once per spawned CPU worker process.
_WORKER_CORE: int | None = None
_WORKER_STATE: Any = None
_SPAWN_ENV_LOCK = threading.Lock()
_WORKER_STARTUP_TIMEOUT_S = 30.0
_ENV_UNSET = object()
_MISSING_ATTR = object()


def _touch_cancel_sentinel(cancel_path: str | None) -> None:
    if not cancel_path:
        return
    try:
        fd = os.open(cancel_path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
    except OSError:
        pass


def _reconstruct_audit_failed_error(message: str, report: Any) -> AuditFailedError:
    return AuditFailedError(message, report=report)


class AuditFailedError(RuntimeError):
    """Raised when an audit callback returns a failing verdict (``passed=False``)."""

    def __init__(self, message: str, *, report: Any = None) -> None:
        super().__init__(message)
        self.report = report

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        report = self.report
        if report is not None:
            try:
                import pickle

                pickle.dumps(report)
            except Exception:
                report = repr(report)
        return (_reconstruct_audit_failed_error, (str(self), report))


class _PipelineAbortedError(concurrent.futures.CancelledError):
    """Internal marker for tasks aborted by an upstream pipeline failure or close."""


# ---------------------------------------------------------------------------
# Duck-typed integration protocols (compose cleanly without eager imports)
# ---------------------------------------------------------------------------


@runtime_checkable
class BatchRunnerProtocol(Protocol):
    """Single-device or CPU batch runner callable."""

    def __call__(self, batch_inputs: Mapping[str, Any]) -> Any: ...


@runtime_checkable
class DeviceBatchRunnerProtocol(Protocol):
    """Multi-device batch runner callable accepting an explicit device index."""

    def __call__(self, batch_inputs: Mapping[str, Any], device_id: int) -> Any: ...


@runtime_checkable
class AuditCallableProtocol(Protocol):
    """Independent per-chunk audit callable."""

    def __call__(self, chunk_inputs: Mapping[str, Any], chunk_output: Any) -> Any: ...


@runtime_checkable
class ReplayPackCallableProtocol(Protocol):
    """Passive per-chunk replay packaging callable (e.g. spatial_replay.write)."""

    def __call__(self, chunk_inputs: Mapping[str, Any], chunk_output: Any) -> Any: ...


# ---------------------------------------------------------------------------
# Validation primitives
# ---------------------------------------------------------------------------


def _require_strict_int(value: Any, name: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        bound = f" >= {minimum}" if minimum is not None else ""
        raise ConfigError(f"{name} must be an integer{bound}, got {value!r}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {out}")
    return out


def _require_finite_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ConfigError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    if strictly_positive and out <= 0.0:
        raise ConfigError(f"{name} must be strictly positive, got {out!r}")
    if minimum is not None and out < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {out!r}")
    return out


def _reject_nested_bools(value: Any, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{name} must not contain boolean values, got {value!r}")
    if isinstance(value, (list, tuple)):
        for elem in value:
            _reject_nested_bools(elem, name)


def _as_int_array_1d(values: Any, name: str) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray)):
        raise ConfigError(f"{name} must be a 1D integer sequence, got {type(values).__name__}")
    _reject_nested_bools(values, name)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ConfigError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ConfigError(f"{name} must have an integer dtype (not bool/float), got {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


# ---------------------------------------------------------------------------
# Part 1.1: Core Reservation & CUDA/JAX-Safe Pinned CPU Worker Pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoreAllocation:
    """Deterministic CPU core partition respecting process affinity."""

    available_cores: tuple[int, ...]
    reserved_gpu_cores: tuple[int, ...]
    reserved_async_cores: tuple[int, ...]
    worker_cores: tuple[int, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "available_cores",
            "reserved_gpu_cores",
            "reserved_async_cores",
            "worker_cores",
        ):
            raw = getattr(self, field_name)
            vals = tuple(_require_strict_int(c, f"{field_name} element", minimum=0) for c in raw)
            if len(set(vals)) != len(vals):
                raise ConfigError(f"{field_name} contains duplicate core IDs: {list(vals)}")

        avail_set = set(self.available_cores)
        gpu_set = set(self.reserved_gpu_cores)
        async_set = set(self.reserved_async_cores)
        worker_set = set(self.worker_cores)
        for field_name, cset in (
            ("reserved_gpu_cores", gpu_set),
            ("reserved_async_cores", async_set),
            ("worker_cores", worker_set),
        ):
            outside = sorted(cset - avail_set)
            if outside:
                raise ConfigError(
                    f"{field_name} {outside} lie outside available_cores "
                    f"{list(self.available_cores)}"
                )
        if not worker_set.isdisjoint(gpu_set):
            raise ConfigError(
                f"worker_cores {list(self.worker_cores)} overlap reserved_gpu_cores "
                f"{list(self.reserved_gpu_cores)}"
            )
        if not worker_set.isdisjoint(async_set):
            raise ConfigError(
                f"worker_cores {list(self.worker_cores)} overlap reserved_async_cores "
                f"{list(self.reserved_async_cores)}"
            )
        if not gpu_set.isdisjoint(async_set):
            raise ConfigError(
                f"reserved_gpu_cores {list(self.reserved_gpu_cores)} overlap "
                f"reserved_async_cores {list(self.reserved_async_cores)}"
            )

    @property
    def reserved_cores(self) -> tuple[int, ...]:
        return self.reserved_gpu_cores + self.reserved_async_cores


def _validate_explicit_cores(
    cores: Sequence[int],
    name: str,
    avail: tuple[int, ...],
) -> tuple[int, ...]:
    if isinstance(cores, (str, bytes)):
        raise ConfigError(f"{name} must be a sequence of core IDs, got {type(cores).__name__}")
    chosen = tuple(_require_strict_int(c, f"{name} element", minimum=0) for c in cores)
    if not chosen:
        raise ConfigError(f"{name} must be non-empty when explicitly specified")
    if len(set(chosen)) != len(chosen):
        raise ConfigError(f"{name} must contain distinct core IDs, got {chosen}")
    avail_set = set(avail)
    invalid = [c for c in chosen if c not in avail_set]
    if invalid:
        raise ConfigError(f"{name} {invalid} lie outside process affinity {list(avail)}")
    return chosen


def _process_available_cores(available_cores: Sequence[int] | None = None) -> tuple[int, ...]:
    if available_cores is not None:
        raw = [
            _require_strict_int(c, "available_cores element", minimum=0) for c in available_cores
        ]
        if not raw:
            raise ConfigError("available_cores must be non-empty")
        if len(set(raw)) != len(raw):
            raise ConfigError(f"available_cores contains duplicates: {raw}")
        return tuple(sorted(raw))
    if hasattr(os, "sched_getaffinity"):
        return tuple(sorted(int(c) for c in os.sched_getaffinity(0)))
    return tuple(range(os.cpu_count() or 1))


def allocate_cpu_cores(
    n_workers: int | None = None,
    *,
    reserved_per_gpu: int = 2,
    n_gpus: int = 1,
    reserved_for_async: int = 0,
    cpu_ids: Sequence[int] | None = None,
    async_cpu_ids: Sequence[int] | None = None,
    available_cores: Sequence[int] | None = None,
    strict_affinity: bool = False,
    allow_zero_workers: bool = False,
) -> CoreAllocation:
    """Partition current process affinity cores into disjoint GPU, async, and CPU-worker sets.

    Reserves ``reserved_per_gpu * n_gpus`` cores for CUDA/JAX host submission, async D2H, and
    accounting, plus ``reserved_for_async`` cores for pipelined host audits/prep/packaging, and
    assigns the remaining unreserved cores 1-to-1 to spawned CPU workers. Never modifies ``nice``
    and never places a CPU worker on a reserved GPU or async core.
    """
    avail = _process_available_cores(available_cores)
    res_per_gpu = _require_strict_int(reserved_per_gpu, "reserved_per_gpu", minimum=0)
    gpu_count = _require_strict_int(n_gpus, "n_gpus", minimum=0)
    res_async = _require_strict_int(reserved_for_async, "reserved_for_async", minimum=0)
    if n_workers is not None:
        n_workers = _require_strict_int(n_workers, "n_workers", minimum=0)
    if not isinstance(strict_affinity, bool):
        raise ConfigError("strict_affinity must be a boolean")
    if not isinstance(allow_zero_workers, bool):
        raise ConfigError("allow_zero_workers must be a boolean")

    n_gpu_reserve = res_per_gpu * gpu_count

    explicit_workers: tuple[int, ...] | None = None
    if cpu_ids is not None:
        explicit_workers = _validate_explicit_cores(cpu_ids, "cpu_ids", avail)
        if n_workers is not None and len(explicit_workers) != n_workers:
            raise ConfigError(
                f"n_workers={n_workers} does not match len(cpu_ids)={len(explicit_workers)}"
            )

    explicit_async: tuple[int, ...] | None = None
    if async_cpu_ids is not None:
        explicit_async = _validate_explicit_cores(async_cpu_ids, "async_cpu_ids", avail)
        if res_async > 0 and len(explicit_async) != res_async:
            raise ConfigError(
                f"reserved_for_async={res_async} does not match "
                f"len(async_cpu_ids)={len(explicit_async)}"
            )
        if explicit_workers is not None:
            overlap = sorted(set(explicit_workers) & set(explicit_async))
            if overlap:
                raise ConfigError(f"cpu_ids and async_cpu_ids overlap on cores {overlap}")

    if explicit_workers is not None:
        async_set = set(explicit_async) if explicit_async is not None else set()
        taken = set(explicit_workers) | async_set
        remaining = [c for c in avail if c not in taken]
        gpu_reserved = tuple(remaining[: min(n_gpu_reserve, len(remaining))])
        after_gpu = remaining[len(gpu_reserved) :]
        if explicit_async is not None:
            async_reserved = explicit_async
        else:
            async_reserved = tuple(after_gpu[: min(res_async, len(after_gpu))])
        if strict_affinity:
            if len(gpu_reserved) < n_gpu_reserve:
                raise ConfigError(
                    f"Insufficient cores to reserve {n_gpu_reserve} GPU host cores alongside "
                    f"cpu_ids={list(explicit_workers)} within affinity {list(avail)}"
                )
            if explicit_async is None and len(async_reserved) < res_async:
                raise ConfigError(
                    f"Insufficient cores to reserve {res_async} async cores alongside "
                    f"cpu_ids={list(explicit_workers)} within affinity {list(avail)}"
                )
        return CoreAllocation(
            available_cores=avail,
            reserved_gpu_cores=gpu_reserved,
            reserved_async_cores=async_reserved,
            worker_cores=explicit_workers,
        )

    # Automatic disjoint partitioning from available affinity cores.
    if explicit_async is not None:
        async_reserved = explicit_async
        remaining = [c for c in avail if c not in set(async_reserved)]
        gpu_reserved = tuple(remaining[: min(n_gpu_reserve, len(remaining))])
        pool_avail = tuple(remaining[len(gpu_reserved) :])
    else:
        gpu_reserved = tuple(avail[: min(n_gpu_reserve, len(avail))])
        after_gpu = avail[len(gpu_reserved) :]
        async_reserved = tuple(after_gpu[: min(res_async, len(after_gpu))])
        pool_avail = tuple(after_gpu[len(async_reserved) :])

    if strict_affinity:
        if n_workers is None:
            needed_workers = 0 if allow_zero_workers else 1
        else:
            needed_workers = n_workers
        if (
            len(gpu_reserved) < n_gpu_reserve
            or (explicit_async is None and len(async_reserved) < res_async)
            or len(pool_avail) < needed_workers
        ):
            raise ConfigError(
                f"Insufficient affinity cores ({len(avail)}) for n_gpu_reserve={n_gpu_reserve}, "
                f"reserved_for_async={res_async}, n_workers={needed_workers}"
            )

    if n_workers == 0 or not pool_avail:
        worker_cores: tuple[int, ...] = ()
    elif n_workers is None:
        worker_cores = pool_avail
    else:
        worker_cores = pool_avail[: min(n_workers, len(pool_avail))]

    return CoreAllocation(
        available_cores=avail,
        reserved_gpu_cores=gpu_reserved,
        reserved_async_cores=async_reserved,
        worker_cores=worker_cores,
    )


def select_cpu_ids(
    n_workers: int | None = None,
    *,
    reserved_per_gpu: int = 2,
    n_gpus: int = 1,
    reserved_for_async: int = 0,
    cpu_ids: Sequence[int] | None = None,
    async_cpu_ids: Sequence[int] | None = None,
    available_cores: Sequence[int] | None = None,
    strict_affinity: bool = False,
    allow_zero_workers: bool = False,
) -> tuple[int, ...]:
    """Return the selected CPU worker core IDs from :func:`allocate_cpu_cores`."""
    return allocate_cpu_cores(
        n_workers,
        reserved_per_gpu=reserved_per_gpu,
        n_gpus=n_gpus,
        reserved_for_async=reserved_for_async,
        cpu_ids=cpu_ids,
        async_cpu_ids=async_cpu_ids,
        available_cores=available_cores,
        strict_affinity=strict_affinity,
        allow_zero_workers=allow_zero_workers,
    ).worker_cores


def get_worker_core() -> int | None:
    """Return the pinned core ID inside a spawned :class:`CpuPoolBackend` worker, else ``None``."""
    return _WORKER_CORE


def get_worker_state() -> Any:
    """Return the per-worker state created by ``worker_init`` inside a spawned worker."""
    return _WORKER_STATE


def _resolve_worker_expect_x64() -> bool:
    """Return True unless parent explicitly opted into x64=0 without enabling JAX x64."""
    raw_x64 = os.environ.get("JAX_ENABLE_X64")
    explicit_opt_out = raw_x64 is not None and raw_x64.strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    )
    jax_mod = sys.modules.get("jax")
    parent_jax_x64 = False
    if jax_mod is not None:
        cfg = getattr(jax_mod, "config", None)
        read_fn = getattr(cfg, "read", None)
        if callable(read_fn):
            try:
                parent_jax_x64 = bool(read_fn("jax_enable_x64"))
            except Exception:
                parent_jax_x64 = False
    return (not explicit_opt_out) or parent_jax_x64


def _check_jax_x64_roundtrip(jax_mod: Any) -> tuple[bool, str]:
    """Verify effective JAX float64 config AND a precision-sensitive float64 round-trip."""
    cfg = getattr(jax_mod, "config", None)
    read_fn = getattr(cfg, "read", None)
    if not callable(read_fn):
        return False, "jax.config.read is unavailable"
    try:
        enabled = bool(read_fn("jax_enable_x64"))
    except Exception as exc:
        return False, f"jax.config.read('jax_enable_x64') raised {type(exc).__name__}: {exc}"
    if not enabled:
        return False, "jax.config.read('jax_enable_x64') is False"
    jnp = getattr(jax_mod, "numpy", None)
    if jnp is None:
        import jax.numpy as jnp  # jax is already loaded in sys.modules
    probe_val = 1.0 + 1e-12
    arr = jnp.asarray([probe_val], dtype=jnp.float64)
    arr_np = np.asarray(arr)
    if str(arr.dtype) != "float64" or arr_np.dtype != np.float64:
        return False, f"expected float64 dtype, got {arr.dtype}"
    val_out = float(arr_np[0])
    drift = abs(val_out - probe_val)
    if val_out == 1.0 or drift != 0.0:
        return False, f"float64 precision lost on round-trip (val={val_out!r}, drift={drift!r})"
    return True, ""


def _enforce_worker_jax_x64_if_loaded(*, expect_x64: bool) -> None:
    """Enforce and verify float64 when JAX is already imported in a spawned CPU worker."""
    if not expect_x64:
        return
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return
    cfg = getattr(jax_mod, "config", None)
    update_fn = getattr(cfg, "update", None)
    if callable(update_fn):
        update_fn("jax_enable_x64", True)
    ok, reason = _check_jax_x64_roundtrip(jax_mod)
    if not ok:
        raise RuntimeError(f"Spawned CPU worker failed float64 (x64) verification: {reason}")


def _enforce_single_thread_runtime(*, expect_x64: bool = True) -> None:
    for var in _SINGLE_THREAD_ENV_VARS:
        os.environ[var] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    # Preserve float64 precision and CPU-only isolation if a spawned CPU worker unpickles or
    # imports JAX (zero eager JAX import here).
    if expect_x64:
        os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.pop("JAX_PLATFORM_NAME", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    try:
        import threadpoolctl

        threadpoolctl.threadpool_limits(limits=1)
    except Exception:
        pass
    _enforce_worker_jax_x64_if_loaded(expect_x64=expect_x64)


def _pinned_worker_init(
    core_queue: Any,
    worker_init: Callable[..., Any] | None,
    worker_initargs: tuple[Any, ...],
    expect_x64: bool = True,
    init_sync_dir: str | None = None,
) -> None:
    """Initialize a spawned CPU worker: 1-thread BLAS/OpenMP, 1-to-1 core affinity, nice 0."""
    global _WORKER_CORE, _WORKER_STATE
    try:
        _enforce_single_thread_runtime(expect_x64=expect_x64)
        core_id = int(core_queue.get())
        _WORKER_CORE = core_id
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {core_id})
        if worker_init is not None:
            _WORKER_STATE = worker_init(*worker_initargs)
            _enforce_worker_jax_x64_if_loaded(expect_x64=expect_x64)
        else:
            _WORKER_STATE = None
    except BaseException as exc:
        if init_sync_dir:
            fail_path = os.path.join(init_sync_dir, f"fail.{os.getpid()}")
            try:
                with open(fail_path, "w", encoding="utf-8") as fh:
                    fh.write(f"{type(exc).__name__}: {exc}")
            except OSError:
                pass
        raise


def _wake_process_pool_manager(pool: ProcessPoolExecutor) -> None:
    """Best-effort wakeup so ProcessPoolExecutor monitors all newly spawned worker sentinels."""
    wakeup_obj = getattr(pool, "_executor_manager_thread_wakeup", None)
    wakeup_fn = getattr(wakeup_obj, "wakeup", None)
    if callable(wakeup_fn):
        try:
            wakeup_fn()
        except Exception:
            pass


def _has_dead_pool_worker(pool: ProcessPoolExecutor) -> bool:
    """Return True if any worker tracked by ``pool`` has already exited."""
    procs = getattr(pool, "_processes", None)
    if not isinstance(procs, Mapping):
        return False
    for proc in list(procs.values()):
        is_alive = getattr(proc, "is_alive", None)
        if callable(is_alive):
            try:
                if not is_alive():
                    return True
            except Exception:
                pass
    return False


def _worker_handshake(sync_dir: str, release_path: str, timeout_s: float) -> None:
    """Crash-safe all-worker synchronization using filesystem markers (zero POSIX Condition)."""
    ready_path = os.path.join(sync_dir, f"ready.{os.getpid()}")
    try:
        fd = os.open(ready_path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
    except OSError:
        return
    deadline = time.monotonic() + float(timeout_s)
    while not os.path.exists(release_path):
        if time.monotonic() >= deadline or not os.path.isdir(sync_dir):
            break
        time.sleep(0.001)


def _await_worker_handshake(
    pool: ProcessPoolExecutor,
    futures: Sequence[Future[Any]],
    sync_dir: str,
    release_path: str,
    n_workers: int,
    timeout_s: float,
) -> str | None:
    """Wait until all ``n_workers`` distinct PIDs arrive or a worker fails, then release.

    Returns an error detail string if a worker failure marker or premature exit was observed,
    else ``None``.
    """
    _wake_process_pool_manager(pool)
    deadline = time.monotonic() + float(timeout_s)
    failure_detail: str | None = None
    try:
        while True:
            if any(f.done() for f in futures):
                break
            try:
                entries = os.listdir(sync_dir)
            except OSError:
                break
            fail_entries = [name for name in entries if name.startswith("fail.")]
            if fail_entries:
                try:
                    with open(os.path.join(sync_dir, fail_entries[0]), encoding="utf-8") as fh:
                        failure_detail = fh.read().strip() or "worker initializer failed"
                except OSError:
                    failure_detail = "worker initializer failed"
                _wake_process_pool_manager(pool)
                break
            if _has_dead_pool_worker(pool):
                failure_detail = "a spawned CPU worker process exited prematurely"
                _wake_process_pool_manager(pool)
                break
            ready_count = sum(1 for name in entries if name.startswith("ready."))
            if ready_count >= n_workers:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            concurrent.futures.wait(
                futures,
                timeout=min(0.002, remaining),
                return_when=FIRST_COMPLETED,
            )
    finally:
        # Non-blocking O(1) release: never deadlocks even if sibling workers were terminated.
        _touch_cancel_sentinel(release_path)
    return failure_detail


def _warmup_worker_task(sync_dir: str, release_path: str, timeout_s: float) -> int:
    _worker_handshake(sync_dir, release_path, timeout_s)
    return os.getpid()


def _probe_worker_task(
    sync_dir: str,
    release_path: str,
    timeout_s: float,
    verify_jax_x64: bool = False,
) -> WorkerInfo:
    _worker_handshake(sync_dir, release_path, timeout_s)
    affinity = (
        tuple(sorted(int(c) for c in os.sched_getaffinity(0)))
        if hasattr(os, "sched_getaffinity")
        else ()
    )
    nice_val = int(os.nice(0)) if hasattr(os, "nice") else 0
    if verify_jax_x64:
        import jax

        jax_mod: Any = jax
    else:
        jax_mod = sys.modules.get("jax")
    jax_imported = jax_mod is not None
    if jax_mod is not None:
        x64_ok, _ = _check_jax_x64_roundtrip(jax_mod)
        jax_x64_enabled: bool | None = x64_ok
    else:
        jax_x64_enabled = None
    return WorkerInfo(
        pid=os.getpid(),
        core=_WORKER_CORE,
        affinity=affinity,
        nice=nice_val,
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        omp_threads=os.environ.get("OMP_NUM_THREADS"),
        mkl_threads=os.environ.get("MKL_NUM_THREADS"),
        numexpr_threads=os.environ.get("NUMEXPR_NUM_THREADS"),
        dont_write_bytecode=bool(
            sys.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
        ),
        jax_imported=jax_imported,
        jax_x64_enabled=jax_x64_enabled,
    )


def _execute_cpu_chunk(
    cpu_fn: Callable[[Any], Any],
    chunk_inputs: Any,
) -> tuple[Any, int, float]:
    """Top-level picklable wrapper returning ``(output, pinned_core_id, elapsed_ms)``."""
    t0 = time.perf_counter()
    output = cpu_fn(chunk_inputs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    core_id = _WORKER_CORE if _WORKER_CORE is not None else -1
    return output, int(core_id), elapsed_ms


@dataclass(frozen=True)
class WorkerInfo:
    """Live runtime inspection record for one spawned CPU worker process."""

    pid: int
    core: int | None
    affinity: tuple[int, ...]
    nice: int
    openblas_threads: str | None
    omp_threads: str | None
    mkl_threads: str | None
    numexpr_threads: str | None
    dont_write_bytecode: bool
    jax_imported: bool = False
    jax_x64_enabled: bool | None = None


@dataclass(frozen=True)
class WorkerProbeReport:
    """Structured health report returned by :meth:`CpuPoolBackend.probe_workers`."""

    workers: tuple[WorkerInfo, ...]
    worker_cores: tuple[int, ...]
    reserved_gpu_cores: tuple[int, ...]
    reserved_async_cores: tuple[int, ...]
    all_distinct_pids: bool
    all_pinned_one_to_one: bool
    all_nice_zero: bool
    all_single_thread_blas: bool
    all_jax_x64_enabled: bool | None = None

    @property
    def reserved_cores(self) -> tuple[int, ...]:
        return self.reserved_gpu_cores + self.reserved_async_cores

    @property
    def healthy(self) -> bool:
        return (
            len(self.workers) == len(self.worker_cores)
            and self.all_distinct_pids
            and self.all_pinned_one_to_one
            and self.all_nice_zero
            and self.all_single_thread_blas
            and self.all_jax_x64_enabled is not False
        )


class CpuPoolBackend:
    """CUDA/JAX-safe ``spawn`` CPU worker pool pinned 1-to-1 at normal priority (``nice == 0``).

    Reserves host cores for GPU submission and optional async overlap, isolates each worker to a
    dedicated core with single-threaded BLAS/OpenMP, supports one-time ``worker_init`` setup, and
    tears down cleanly with zero zombie processes on normal exit or worker exceptions.
    """

    def __init__(
        self,
        *,
        n_workers: int | None = None,
        reserved_per_gpu: int = 2,
        n_gpus: int = 1,
        reserved_for_async: int = 0,
        cpu_ids: Sequence[int] | None = None,
        async_cpu_ids: Sequence[int] | None = None,
        worker_init: Callable[..., Any] | None = None,
        worker_initargs: tuple[Any, ...] = (),
        strict_affinity: bool = False,
        allow_zero_workers: bool = False,
    ) -> None:
        if worker_init is not None and not callable(worker_init):
            raise ConfigError("worker_init must be callable when provided")
        self.allocation = allocate_cpu_cores(
            n_workers,
            reserved_per_gpu=reserved_per_gpu,
            n_gpus=n_gpus,
            reserved_for_async=reserved_for_async,
            cpu_ids=cpu_ids,
            async_cpu_ids=async_cpu_ids,
            strict_affinity=strict_affinity,
            allow_zero_workers=allow_zero_workers,
        )
        self.worker_cores: tuple[int, ...] = self.allocation.worker_cores
        self.n_workers: int = len(self.worker_cores)
        self._worker_init = worker_init
        self._worker_initargs = tuple(worker_initargs)
        self._ctx = mp.get_context("spawn")
        self._pool: ProcessPoolExecutor | None = None
        self._core_queue: Any = None
        self._expect_x64: bool = True
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()

    @property
    def cpu_ids(self) -> tuple[int, ...]:
        return self.worker_cores

    @property
    def reserved_gpu_cores(self) -> tuple[int, ...]:
        return self.allocation.reserved_gpu_cores

    @property
    def reserved_async_cores(self) -> tuple[int, ...]:
        return self.allocation.reserved_async_cores

    @property
    def reserved_cores(self) -> tuple[int, ...]:
        return self.allocation.reserved_cores

    def _ensure_pool(self) -> ProcessPoolExecutor:
        """Lazily create and eagerly warm all spawned workers under a locked CPU-only env.

        Note: ``os.environ`` is temporarily adjusted under ``_SPAWN_ENV_LOCK`` while workers spawn
        (so concurrent non-pool threads reading ``os.environ`` during cold startup may briefly
        observe CPU-only/x64 worker settings) and is always restored in ``finally:``, including
        on partial multi-worker initialization failure.
        """
        with self._lock:
            if self._pool is None:
                if self.n_workers == 0:
                    raise ConfigError("CpuPoolBackend has 0 CPU workers configured")
                expect_x64 = _resolve_worker_expect_x64()
                self._expect_x64 = expect_x64
                core_queue = self._ctx.Queue()
                for cid in self.worker_cores:
                    core_queue.put(int(cid))
                pool: ProcessPoolExecutor | None = None
                warmup_futs: list[Future[int]] = []
                sync_dir = tempfile.mkdtemp(prefix="cells-pool-warmup-")
                release_path = os.path.join(sync_dir, "release")
                managed_keys = (
                    "JAX_ENABLE_X64",
                    "JAX_PLATFORMS",
                    "JAX_PLATFORM_NAME",
                    "CUDA_VISIBLE_DEVICES",
                    "PYTHONDONTWRITEBYTECODE",
                    *_SINGLE_THREAD_ENV_VARS,
                )
                with _SPAWN_ENV_LOCK:
                    saved_env: dict[str, Any] = {
                        k: os.environ.get(k, _ENV_UNSET) for k in managed_keys
                    }
                    try:
                        if expect_x64:
                            os.environ["JAX_ENABLE_X64"] = "1"
                        os.environ["JAX_PLATFORMS"] = "cpu"
                        os.environ.pop("JAX_PLATFORM_NAME", None)
                        os.environ["CUDA_VISIBLE_DEVICES"] = ""
                        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
                        for var in _SINGLE_THREAD_ENV_VARS:
                            os.environ[var] = "1"

                        pool = ProcessPoolExecutor(
                            max_workers=self.n_workers,
                            mp_context=self._ctx,
                            initializer=_pinned_worker_init,
                            initargs=(
                                core_queue,
                                self._worker_init,
                                self._worker_initargs,
                                expect_x64,
                                sync_dir,
                            ),
                        )
                        # Eagerly spawn & synchronize ALL workers via crash-safe filesystem
                        # handshake before restoring parent env so every child inherits
                        # JAX_ENABLE_X64=1 and CPU-only env before importing __main__.
                        warmup_futs = [
                            pool.submit(
                                _warmup_worker_task,
                                sync_dir,
                                release_path,
                                _WORKER_STARTUP_TIMEOUT_S,
                            )
                            for _ in range(self.n_workers)
                        ]
                        failure_detail = _await_worker_handshake(
                            pool,
                            warmup_futs,
                            sync_dir,
                            release_path,
                            self.n_workers,
                            _WORKER_STARTUP_TIMEOUT_S,
                        )
                        if failure_detail is not None:
                            raise concurrent.futures.process.BrokenProcessPool(
                                f"CpuPoolBackend worker initialization failed: {failure_detail}"
                            )
                        for fut in warmup_futs:
                            fut.result(timeout=_WORKER_STARTUP_TIMEOUT_S + 5.0)
                    except BaseException:
                        _touch_cancel_sentinel(release_path)
                        for fut in warmup_futs:
                            fut.cancel()
                        if pool is not None:
                            pool.shutdown(wait=True, cancel_futures=True)
                        try:
                            core_queue.cancel_join_thread()
                            core_queue.close()
                        except Exception:
                            pass
                        raise
                    finally:
                        shutil.rmtree(sync_dir, ignore_errors=True)
                        for k, orig in saved_env.items():
                            if orig is _ENV_UNSET:
                                os.environ.pop(k, None)
                            else:
                                os.environ[k] = orig

                self._core_queue = core_queue
                self._pool = pool
            return self._pool

    def start(self) -> CpuPoolBackend:
        """Eagerly spawn the worker pool."""
        if self.n_workers > 0:
            self._ensure_pool()
        return self

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        """Submit a top-level/picklable callable to the spawned CPU pool."""
        pool = self._ensure_pool()
        return pool.submit(fn, *args, **kwargs)

    def map_tasks(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        """Execute ``fn(item)`` across the pool in exact input order, failing closed on error."""
        if not items:
            return []
        pool = self._ensure_pool()
        futures = [pool.submit(fn, item) for item in items]
        results: list[Any] = [None] * len(futures)
        try:
            for idx, fut in enumerate(futures):
                results[idx] = fut.result()
        except BaseException:
            for pending in futures:
                pending.cancel()
            concurrent.futures.wait(futures)
            raise
        return results

    def probe_workers(
        self,
        *,
        timeout_s: float = 15.0,
        verify_jax_x64: bool = False,
    ) -> WorkerProbeReport:
        """Probe every live worker concurrently and verify PIDs, core pinning, nice 0, and BLAS.

        Note: if the parent explicitly opted into ``JAX_ENABLE_X64=0`` and a worker loads JAX in
        float32, ``all_jax_x64_enabled`` and ``healthy`` both report ``False`` (fail-closed for
        Cells float64 precision).
        """
        _require_finite_float(timeout_s, "timeout_s", strictly_positive=True)
        if not isinstance(verify_jax_x64, bool):
            raise ConfigError("verify_jax_x64 must be a boolean")
        pool = self._ensure_pool()
        with self._probe_lock:
            sync_dir = tempfile.mkdtemp(prefix="cells-pool-probe-")
            release_path = os.path.join(sync_dir, "release")
            futures = [
                pool.submit(
                    _probe_worker_task,
                    sync_dir,
                    release_path,
                    float(timeout_s),
                    verify_jax_x64,
                )
                for _ in range(self.n_workers)
            ]
            try:
                failure_detail = _await_worker_handshake(
                    pool,
                    futures,
                    sync_dir,
                    release_path,
                    self.n_workers,
                    float(timeout_s),
                )
                if failure_detail is not None:
                    raise concurrent.futures.process.BrokenProcessPool(
                        f"CpuPoolBackend worker probe failed: {failure_detail}"
                    )
                infos = tuple(f.result(timeout=float(timeout_s) + 5.0) for f in futures)
            except BaseException:
                _touch_cancel_sentinel(release_path)
                for f in futures:
                    f.cancel()
                raise
            finally:
                shutil.rmtree(sync_dir, ignore_errors=True)

        parent_pid = os.getpid()
        pids = {w.pid for w in infos}
        all_distinct_pids = len(pids) == self.n_workers and parent_pid not in pids
        has_affinity = hasattr(os, "sched_getaffinity")
        if has_affinity:
            all_pinned = (
                sorted(w.core for w in infos if w.core is not None) == sorted(self.worker_cores)
                and all(w.core is not None and w.affinity == (w.core,) for w in infos)
            )
        else:
            all_pinned = sorted(w.core for w in infos if w.core is not None) == sorted(
                self.worker_cores
            )
        all_nice_zero = all(w.nice == 0 for w in infos)
        all_single_thread = all(
            w.openblas_threads == "1"
            and w.omp_threads == "1"
            and w.mkl_threads == "1"
            and w.numexpr_threads == "1"
            and w.dont_write_bytecode
            for w in infos
        )
        jax_workers = [w for w in infos if w.jax_imported]
        if verify_jax_x64:
            all_jax_x64: bool | None = all(w.jax_x64_enabled is True for w in infos)
        elif jax_workers:
            all_jax_x64 = all(w.jax_x64_enabled is True for w in jax_workers)
        else:
            all_jax_x64 = None
        return WorkerProbeReport(
            workers=infos,
            worker_cores=self.worker_cores,
            reserved_gpu_cores=self.reserved_gpu_cores,
            reserved_async_cores=self.reserved_async_cores,
            all_distinct_pids=all_distinct_pids,
            all_pinned_one_to_one=all_pinned,
            all_nice_zero=all_nice_zero,
            all_single_thread_blas=all_single_thread,
            all_jax_x64_enabled=all_jax_x64,
        )

    def close(self, *, cancel_futures: bool = False) -> None:
        """Idempotently shut down the worker pool and release spawn synchronization queues."""
        with self._lock:
            pool = self._pool
            core_queue = self._core_queue
            self._pool = None
            self._core_queue = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=cancel_futures)
        if core_queue is not None:
            try:
                core_queue.close()
                core_queue.join_thread()
            except Exception:
                pass

    def __enter__(self) -> CpuPoolBackend:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(cancel_futures=exc_type is not None)


# ---------------------------------------------------------------------------
# Part 1.3: Local Table & Batch Input Sharding + Exact Reassembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalTableSlice:
    """Compact per-chunk slice of only referenced global tables with local ``0..K_sub-1`` IDs."""

    tables: Any
    local_table_ids: np.ndarray
    global_table_indices: np.ndarray


def _is_jax_array(value: Any) -> bool:
    """Return True for a ``jax.Array`` without eagerly importing ``jax``."""
    if isinstance(value, np.ndarray):
        return False
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        jax_array_cls = getattr(jax_mod, "Array", None)
        if jax_array_cls is not None and isinstance(value, jax_array_cls):
            return True
    mod = type(value).__module__
    return (
        mod.startswith(("jax.", "jaxlib."))
        and isinstance(getattr(value, "ndim", None), int)
        and isinstance(getattr(value, "shape", None), tuple)
        and hasattr(value, "dtype")
    )


def _is_plain_numpy_ndarray(value: Any) -> bool:
    """Return True for a standard NumPy ``ndarray`` (excluding masked/matrix subclasses)."""
    return isinstance(value, np.ndarray) and not isinstance(value, (np.ma.MaskedArray, np.matrix))


def _is_ambiguous_array_or_sequence(value: Any) -> bool:
    """Return True for array-like or sequence-like objects not explicitly sliceable."""
    if isinstance(value, (np.ma.MaskedArray, np.matrix)):
        return True
    if (
        isinstance(value, (np.ndarray, list, tuple, str, bytes, bytearray, np.generic))
        or _is_jax_array(value)
    ):
        return False
    if isinstance(value, (Sequence, deque, memoryview, set, frozenset)):
        return True
    if (
        not isinstance(value, Mapping)
        and hasattr(value, "__len__")
        and hasattr(value, "__getitem__")
    ):
        return True
    if any(
        hasattr(value, attr)
        for attr in (
            "__array__",
            "__jax_array__",
            "__dlpack__",
            "__array_interface__",
            "__cuda_array_interface__",
        )
    ):
        return True
    return isinstance(getattr(value, "shape", None), tuple) and isinstance(
        getattr(value, "ndim", None), int
    )


def _as_bool_array_1d(
    values: Any,
    name: str,
    *,
    expected_len: int | None = None,
) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray)) or _is_ambiguous_array_or_sequence(values):
        raise ConfigError(
            f"{name} must be a 1D boolean ndarray, jax.Array, list, or tuple, "
            f"got {type(values).__name__}"
        )
    if not (
        _is_plain_numpy_ndarray(values)
        or _is_jax_array(values)
        or isinstance(values, (list, tuple))
    ):
        raise ConfigError(
            f"{name} must be a 1D boolean ndarray, jax.Array, list, or tuple, "
            f"got {type(values).__name__}"
        )
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ConfigError(f"{name} must be 1D, got shape {arr.shape}")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ConfigError(f"{name} must have shape ({expected_len},), got {arr.shape}")
    if arr.size == 0:
        return np.empty(0, dtype=np.bool_)
    if arr.dtype != np.bool_:
        raise ConfigError(f"{name} must have bool dtype, got {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.bool_)


def _slice_row_dependent_value(
    value: Any,
    row_idx: np.ndarray,
    row_idx_list: list[int],
    *,
    name: str,
) -> Any:
    """Apply one canonical row permutation/slice to a supported row-dependent container."""
    if _is_plain_numpy_ndarray(value) and value.ndim >= 1:
        return np.ascontiguousarray(value[row_idx])
    if _is_jax_array(value) and value.ndim >= 1:
        return value[row_idx]
    if isinstance(value, list):
        return [value[i] for i in row_idx_list]
    if isinstance(value, tuple):
        return tuple(value[i] for i in row_idx_list)
    raise ConfigError(
        f"Row-dependent input {name!r} has unsupported type {type(value).__name__}"
    )


def _validate_table_bounds(
    tables: Any,
    table_ids: Sequence[int] | np.ndarray,
    *,
    active_mask: Sequence[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, Literal["numpy", "jax", "sequence"], int, np.ndarray | None]:
    """Validate table container shape and global active ``table_ids`` without copying tables."""
    if _is_ambiguous_array_or_sequence(table_ids):
        raise ConfigError(
            f"table_ids must be a 1D integer ndarray, jax.Array, list, or tuple, "
            f"got {type(table_ids).__name__}"
        )
    tids_all = _as_int_array_1d(table_ids, "table_ids")
    n_total = len(tids_all)

    table_kind: Literal["numpy", "jax", "sequence"]
    if _is_plain_numpy_ndarray(tables):
        if tables.ndim < 1:
            raise ConfigError("tables ndarray must have at least 1 dimension (n_tables, ...)")
        n_tables = int(tables.shape[0])
        table_kind = "numpy"
    elif _is_jax_array(tables):
        if tables.ndim < 1:
            raise ConfigError("tables jax.Array must have at least 1 dimension (n_tables, ...)")
        n_tables = int(tables.shape[0])
        table_kind = "jax"
    elif isinstance(tables, Sequence) and not isinstance(tables, (str, bytes, bytearray)):
        n_tables = len(tables)
        table_kind = "sequence"
    else:
        raise ConfigError(
            f"tables must be an ndarray, jax.Array, or sequence, got {type(tables).__name__}"
        )

    mask_arr: np.ndarray | None = None
    if active_mask is not None:
        mask_arr = _as_bool_array_1d(active_mask, "active_mask", expected_len=n_total)
        global_active_tids = tids_all[mask_arr]
    else:
        global_active_tids = tids_all

    if global_active_tids.size > 0:
        min_tid = int(global_active_tids.min())
        max_tid = int(global_active_tids.max())
        if n_tables == 0 or min_tid < 0 or max_tid >= n_tables:
            raise ConfigError(
                f"table_ids out of bounds for n_tables={n_tables}: min={min_tid}, max={max_tid}"
            )

    return tids_all, table_kind, n_tables, mask_arr


def remap_local_tables(
    tables: Any,
    table_ids: Sequence[int] | np.ndarray,
    row_indices: Sequence[int] | np.ndarray,
    *,
    active_mask: Sequence[bool] | np.ndarray | None = None,
    inactive_fill: int = 0,
) -> LocalTableSlice:
    """Extract only tables referenced by ``row_indices`` and remap IDs to ``0..K_sub-1``.

    Fails closed with :class:`ConfigError` on out-of-bounds ``table_ids`` (``< 0`` or ``>= K``),
    invalid ``row_indices``, or shape mismatches before any dispatch.
    """
    fill_val = _require_strict_int(inactive_fill, "inactive_fill", minimum=None)
    tids_all, table_kind, _n_tables, mask_arr = _validate_table_bounds(
        tables, table_ids, active_mask=active_mask
    )
    n_total = len(tids_all)
    row_idx = _as_int_array_1d(row_indices, "row_indices")
    if row_idx.size > 0 and (int(row_idx.min()) < 0 or int(row_idx.max()) >= n_total):
        raise ConfigError(
            f"row_indices out of bounds for table_ids length {n_total}: "
            f"min={int(row_idx.min())}, max={int(row_idx.max())}"
        )

    slice_mask = (
        mask_arr[row_idx] if mask_arr is not None else np.ones(len(row_idx), dtype=np.bool_)
    )
    slice_tids = tids_all[row_idx]
    active_slice_tids = slice_tids[slice_mask]
    if active_slice_tids.size == 0:
        global_unique = np.empty(0, dtype=np.int64)
        local_tids = np.full(len(row_idx), fill_val, dtype=np.int64)
        if table_kind == "numpy":
            sub_tables: Any = tables[:0].copy()
        elif table_kind == "jax":
            sub_tables = tables[:0]
        else:
            sub_tables = ()
        return LocalTableSlice(
            tables=sub_tables,
            local_table_ids=local_tids,
            global_table_indices=global_unique,
        )

    global_unique = np.unique(active_slice_tids).astype(np.int64, copy=False)
    local_tids = np.full(len(row_idx), fill_val, dtype=np.int64)
    local_tids[slice_mask] = np.searchsorted(global_unique, active_slice_tids).astype(np.int64)

    if table_kind == "numpy":
        sub_tables = np.ascontiguousarray(tables[global_unique])
    elif table_kind == "jax":
        sub_tables = tables[global_unique]
    else:
        sub_tables = tuple(tables[int(g)] for g in global_unique.tolist())

    return LocalTableSlice(
        tables=sub_tables,
        local_table_ids=local_tids,
        global_table_indices=global_unique,
    )


def _infer_batch_size(
    inputs: Mapping[str, Any],
    *,
    batch_size: int | None,
    table_id_key: str | None,
    table_key: str | None,
    table_active_mask_key: str | None = None,
    shared_keys: set[str],
    per_item_keys: set[str] | None,
) -> int:
    if batch_size is not None:
        return _require_strict_int(batch_size, "batch_size", minimum=0)
    if table_id_key is not None and table_id_key in inputs and inputs[table_id_key] is not None:
        if _is_ambiguous_array_or_sequence(inputs[table_id_key]):
            raise ConfigError(
                f"Input {table_id_key!r} has unsupported/ambiguous type "
                f"{type(inputs[table_id_key]).__name__}"
            )
        return len(_as_int_array_1d(inputs[table_id_key], table_id_key))
    if (
        table_active_mask_key is not None
        and table_active_mask_key in inputs
        and inputs[table_active_mask_key] is not None
    ):
        return len(_as_bool_array_1d(inputs[table_active_mask_key], table_active_mask_key))
    candidates = per_item_keys if per_item_keys is not None else set(inputs.keys())
    for k in sorted(candidates):
        if k in shared_keys or k == table_key or k not in inputs:
            continue
        v = inputs[k]
        if _is_plain_numpy_ndarray(v) and v.ndim >= 1:
            return int(v.shape[0])
        if _is_jax_array(v) and v.ndim >= 1:
            return int(v.shape[0])
        if isinstance(v, (list, tuple)):
            return len(v)
        if _is_ambiguous_array_or_sequence(v):
            raise ConfigError(
                f"Unsupported or ambiguous array/sequence type {type(v).__name__} for input "
                f"{k!r}; convert to numpy.ndarray, jax.Array, list, or tuple, or declare {k!r} "
                "in shared_keys if batch-invariant"
            )
    raise ConfigError(
        "Unable to infer batch_size from inputs; pass batch_size explicitly or include a "
        "per-item array/sequence"
    )


def _validate_key_declarations(
    inputs: Mapping[str, Any],
    *,
    table_id_key: str | None,
    table_key: str | None,
    table_active_mask_key: str | None,
    shared_keys: set[str],
    per_item_keys: set[str] | None,
) -> None:
    if (table_id_key is None) != (table_key is None):
        raise ConfigError("table_id_key and table_key must either both be provided or both be None")
    if table_key is not None and table_key == table_id_key:
        raise ConfigError(f"table_key and table_id_key must be distinct, got {table_key!r}")
    if table_id_key is not None and table_id_key in shared_keys:
        raise ConfigError(
            f"Conflicting declaration: table_id_key {table_id_key!r} is row-dependent and "
            "cannot appear in shared_keys"
        )
    if table_key is not None and table_key in shared_keys:
        raise ConfigError(
            f"Conflicting declaration: table_key {table_key!r} is remapped per chunk and "
            "cannot appear in shared_keys"
        )
    if table_active_mask_key is not None:
        if table_active_mask_key not in inputs:
            raise ConfigError(
                f"table_active_mask_key {table_active_mask_key!r} not found in inputs"
            )
        if table_active_mask_key in (table_key, table_id_key):
            raise ConfigError(
                f"table_active_mask_key {table_active_mask_key!r} must be distinct from "
                "table_key and table_id_key"
            )
        if table_active_mask_key in shared_keys:
            raise ConfigError(
                f"Conflicting declaration: table_active_mask_key {table_active_mask_key!r} is "
                "row-dependent and cannot appear in shared_keys"
            )

    if per_item_keys is not None:
        missing = sorted(k for k in per_item_keys if k not in inputs)
        if missing:
            raise ConfigError(f"per_item_keys missing from inputs: {missing}")
        conflict = sorted(shared_keys & per_item_keys)
        if conflict:
            raise ConfigError(
                f"Conflicting declaration: keys present in both shared_keys and per_item_keys: "
                f"{conflict}"
            )
        if table_key is not None and table_key in per_item_keys:
            raise ConfigError(
                f"Conflicting declaration: table_key {table_key!r} is indexed by table_ids and "
                "cannot appear in per_item_keys"
            )


def _validate_batch_inputs_layout(
    inputs: Mapping[str, Any],
    *,
    batch_size: int,
    table_id_key: str | None,
    table_key: str | None,
    table_active_mask_key: str | None,
    shared_keys: set[str],
    per_item_keys: set[str] | None,
) -> None:
    _validate_key_declarations(
        inputs,
        table_id_key=table_id_key,
        table_key=table_key,
        table_active_mask_key=table_active_mask_key,
        shared_keys=shared_keys,
        per_item_keys=per_item_keys,
    )

    for k, v in inputs.items():
        if k == table_key:
            continue
        if k == table_id_key:
            if v is not None:
                if _is_ambiguous_array_or_sequence(v):
                    raise ConfigError(
                        f"Input {k!r} has unsupported/ambiguous type {type(v).__name__}"
                    )
                arr = _as_int_array_1d(v, k)
                if len(arr) != batch_size:
                    raise ConfigError(
                        f"Input {k!r} has length {len(arr)} != batch_size {batch_size}"
                    )
            continue
        if k == table_active_mask_key:
            _as_bool_array_1d(v, k, expected_len=batch_size)
            continue
        if k in shared_keys:
            continue
        if per_item_keys is not None:
            if k not in per_item_keys:
                continue
            if _is_plain_numpy_ndarray(v) or _is_jax_array(v):
                if v.ndim < 1 or v.shape[0] != batch_size:
                    raise ConfigError(
                        f"Per-item array {k!r} has shape {v.shape}, expected leading axis "
                        f"{batch_size}"
                    )
            elif isinstance(v, (list, tuple)):
                if len(v) != batch_size:
                    raise ConfigError(
                        f"Per-item sequence {k!r} has length {len(v)}, expected {batch_size}"
                    )
            else:
                raise ConfigError(
                    f"Per-item key {k!r} must be a numpy.ndarray, jax.Array, list, or tuple, "
                    f"got {type(v).__name__}"
                )
        else:
            if _is_plain_numpy_ndarray(v) or _is_jax_array(v):
                if v.ndim >= 1 and v.shape[0] != batch_size:
                    raise ConfigError(
                        f"Array input {k!r} has leading dimension {v.shape[0]} != batch_size "
                        f"{batch_size}; include it in shared_keys if it is batch-invariant"
                    )
            elif isinstance(v, (list, tuple)):
                if len(v) != batch_size:
                    raise ConfigError(
                        f"Sequence input {k!r} has length {len(v)} != batch_size {batch_size}; "
                        "include it in shared_keys if it is batch-invariant"
                    )
            elif _is_ambiguous_array_or_sequence(v):
                raise ConfigError(
                    f"Unsupported or ambiguous array/sequence type {type(v).__name__} for input "
                    f"{k!r}; convert to numpy.ndarray, jax.Array, list, or tuple, or declare "
                    f"{k!r} in shared_keys if batch-invariant"
                )

    if table_key is not None and table_id_key is not None:
        tables_val = inputs.get(table_key)
        tids_val = inputs.get(table_id_key)
        if tables_val is not None:
            if tids_val is None:
                raise ConfigError(
                    f"Input {table_key!r} was provided without corresponding {table_id_key!r}"
                )
            active_mask = (
                inputs[table_active_mask_key] if table_active_mask_key is not None else None
            )
            # Validate global table bounds in O(N) over table_ids without copying any table data.
            _validate_table_bounds(tables_val, tids_val, active_mask=active_mask)


def slice_batch_inputs(
    inputs: Mapping[str, Any],
    row_indices: Sequence[int] | np.ndarray,
    *,
    batch_size: int | None = None,
    table_id_key: str | None = None,
    table_key: str | None = None,
    table_active_mask_key: str | None = None,
    shared_keys: Collection[str] = (),
    per_item_keys: Collection[str] | None = None,
    inactive_fill: int = 0,
    _validated: bool = False,
) -> dict[str, Any]:
    """Slice per-item arrays/sequences to ``row_indices`` and remap referenced tables locally."""
    if not isinstance(inputs, Mapping):
        raise ConfigError(f"inputs must be a Mapping, got {type(inputs).__name__}")
    shared_set = set(shared_keys)
    per_item_set = set(per_item_keys) if per_item_keys is not None else None
    if not _validated:
        _validate_key_declarations(
            inputs,
            table_id_key=table_id_key,
            table_key=table_key,
            table_active_mask_key=table_active_mask_key,
            shared_keys=shared_set,
            per_item_keys=per_item_set,
        )
    n_total = _infer_batch_size(
        inputs,
        batch_size=batch_size,
        table_id_key=table_id_key,
        table_key=table_key,
        table_active_mask_key=table_active_mask_key,
        shared_keys=shared_set,
        per_item_keys=per_item_set,
    )
    if not _validated:
        _validate_batch_inputs_layout(
            inputs,
            batch_size=n_total,
            table_id_key=table_id_key,
            table_key=table_key,
            table_active_mask_key=table_active_mask_key,
            shared_keys=shared_set,
            per_item_keys=per_item_set,
        )

    row_idx = _as_int_array_1d(row_indices, "row_indices")
    if row_idx.size > 0 and (int(row_idx.min()) < 0 or int(row_idx.max()) >= n_total):
        raise ConfigError(
            f"row_indices out of bounds for batch_size={n_total}: "
            f"min={int(row_idx.min())}, max={int(row_idx.max())}"
        )

    out: dict[str, Any] = {}
    remapped_tables: LocalTableSlice | None = None
    if table_key is not None and table_id_key is not None:
        tables_val = inputs.get(table_key)
        tids_val = inputs.get(table_id_key)
        if tables_val is not None and tids_val is not None:
            active_mask = (
                inputs[table_active_mask_key] if table_active_mask_key is not None else None
            )
            remapped_tables = remap_local_tables(
                tables_val,
                tids_val,
                row_idx,
                active_mask=active_mask,
                inactive_fill=inactive_fill,
            )

    row_idx_list = row_idx.tolist()
    for k, v in inputs.items():
        if k == table_key and remapped_tables is not None:
            out[k] = remapped_tables.tables
            continue
        if k == table_id_key:
            if remapped_tables is not None:
                out[k] = remapped_tables.local_table_ids
            elif v is None:
                out[k] = None
            elif _is_jax_array(v):
                out[k] = v[row_idx]
            else:
                out[k] = _as_int_array_1d(v, k)[row_idx]
            continue
        if k == table_active_mask_key:
            out[k] = _slice_row_dependent_value(v, row_idx, row_idx_list, name=k)
            continue
        if k in shared_set or k == table_key:
            out[k] = v
            continue
        if per_item_set is not None:
            if k not in per_item_set:
                out[k] = v
            else:
                out[k] = _slice_row_dependent_value(v, row_idx, row_idx_list, name=k)
            continue
        if (
            (_is_plain_numpy_ndarray(v) and v.ndim >= 1)
            or (_is_jax_array(v) and v.ndim >= 1)
            or isinstance(v, (list, tuple))
        ):
            out[k] = _slice_row_dependent_value(v, row_idx, row_idx_list, name=k)
        else:
            out[k] = v
    return out


def reassemble_batch_outputs(
    chunks: Sequence[tuple[np.ndarray | Sequence[int], Any]],
    total_items: int,
) -> Any:
    """Reassemble chunk outputs into exact original input order ``0..total_items-1``.

    Supports ``np.ndarray``, nested ``dict``/``Mapping`` of arrays/sequences/``None``, ``list``,
    ``tuple``, and all-``None`` outputs. Fails closed if row coverage is incomplete, duplicated,
    or if chunks return incompatible structures, shapes, or dtypes.
    """
    n_total = _require_strict_int(total_items, "total_items", minimum=1)
    if not chunks:
        raise ConfigError("chunks must be non-empty for reassembly")

    norm_chunks: list[tuple[np.ndarray, Any]] = []
    counts = np.zeros(n_total, dtype=np.int64)
    for raw_idx, payload in chunks:
        idx = _as_int_array_1d(raw_idx, "chunk row_indices")
        if idx.size == 0:
            continue
        if int(idx.min()) < 0 or int(idx.max()) >= n_total:
            raise ConfigError(
                f"Chunk row_indices out of range [0, {n_total - 1}]: "
                f"min={int(idx.min())}, max={int(idx.max())}"
            )
        np.add.at(counts, idx, 1)
        if np.any(counts[idx] > 1):
            dups = np.unique(idx[counts[idx] > 1]).tolist()
            raise ConfigError(
                f"Duplicate row index encountered during output reassembly: {dups}"
            )
        norm_chunks.append((idx, payload))

    if not np.all(counts == 1):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ConfigError(f"Incomplete row coverage during output reassembly; missing {missing}")

    return _reassemble_payload(norm_chunks, n_total)


def _reassemble_payload(chunks: list[tuple[np.ndarray, Any]], n_total: int) -> Any:
    first = chunks[0][1]
    if first is None:
        if any(payload is not None for _, payload in chunks):
            raise ConfigError("Inconsistent None vs non-None chunk outputs during reassembly")
        return None

    if _is_plain_numpy_ndarray(first):
        if first.ndim < 1:
            raise ConfigError("Per-chunk ndarray output must have ndim >= 1")
        tail_shape = first.shape[1:]
        dtype = first.dtype
        out = np.empty((n_total, *tail_shape), dtype=dtype)
        for idx, arr in chunks:
            if not _is_plain_numpy_ndarray(arr):
                raise ConfigError(
                    f"Inconsistent chunk output type: expected ndarray, got {type(arr).__name__}"
                )
            if arr.shape != (len(idx), *tail_shape):
                raise ConfigError(
                    f"Inconsistent chunk array shape: expected {(len(idx), *tail_shape)}, "
                    f"got {arr.shape}"
                )
            if arr.dtype != dtype:
                raise ConfigError(
                    f"Inconsistent chunk array dtype: expected {dtype}, got {arr.dtype}"
                )
            out[idx] = arr
        return out

    if _is_jax_array(first):
        if first.ndim < 1:
            raise ConfigError("Per-chunk jax.Array output must have ndim >= 1")
        tail_shape = first.shape[1:]
        dtype = np.dtype(first.dtype)
        out = np.empty((n_total, *tail_shape), dtype=dtype)
        for idx, arr in chunks:
            if not _is_jax_array(arr):
                raise ConfigError(
                    f"Inconsistent chunk output type: expected jax.Array, got {type(arr).__name__}"
                )
            if arr.shape != (len(idx), *tail_shape):
                raise ConfigError(
                    f"Inconsistent chunk array shape: expected {(len(idx), *tail_shape)}, "
                    f"got {arr.shape}"
                )
            if np.dtype(arr.dtype) != dtype:
                raise ConfigError(
                    f"Inconsistent chunk array dtype: expected {dtype}, got {arr.dtype}"
                )
            out[idx] = np.asarray(arr)
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None and hasattr(jax_mod, "numpy"):
            return jax_mod.numpy.asarray(out)
        return out

    if isinstance(first, Mapping):
        keys = tuple(first.keys())
        key_set = set(keys)
        for _, payload in chunks[1:]:
            if not isinstance(payload, Mapping) or set(payload.keys()) != key_set:
                raise ConfigError(
                    "Inconsistent mapping keys across chunk outputs during reassembly"
                )
        return {
            k: _reassemble_payload([(idx, payload[k]) for idx, payload in chunks], n_total)
            for k in keys
        }

    if isinstance(first, (list, tuple)):
        expected_type = type(first)
        out_list: list[Any] = [None] * n_total
        for idx, seq in chunks:
            if type(seq) is not expected_type:
                raise ConfigError(
                    f"Inconsistent chunk output container type: expected "
                    f"{expected_type.__name__}, got {type(seq).__name__}"
                )
            if len(seq) != len(idx):
                raise ConfigError(
                    f"Chunk sequence length {len(seq)} != chunk row count {len(idx)}"
                )
            for local_i, orig_i in enumerate(idx.tolist()):
                out_list[orig_i] = seq[local_i]
        return tuple(out_list) if expected_type is tuple else out_list

    raise ConfigError(
        f"Unsupported output type {type(first).__name__} for automatic reassembly; "
        "provide a custom reassemble_fn"
    )


# ---------------------------------------------------------------------------
# Part 1.4: Pipelined Async Overlap (Audits, Input Prep, Spatial Replay @3)
# ---------------------------------------------------------------------------


def _verdict_is_false(verdict: Any) -> bool:
    """Return True if ``verdict`` is explicit boolean False (incl. NumPy/JAX 0-d bool)."""
    if isinstance(verdict, (bool, np.bool_)):
        return not bool(verdict)
    if isinstance(verdict, np.ndarray) and verdict.ndim == 0 and verdict.dtype == np.bool_:
        return not bool(verdict.item())
    if _is_jax_array(verdict) and verdict.ndim == 0 and np.dtype(verdict.dtype) == np.bool_:
        return not bool(np.asarray(verdict).item())
    return False


def _format_audit_failure_message(result: Any) -> str:
    if isinstance(result, AuditReport):
        parts = [f"Audit failed (mode={result.mode!r})"]
        if result.failed_checks:
            parts.append(f"failed_checks={list(result.failed_checks)}")
        if result.missing_classes:
            parts.append(f"missing_classes={list(result.missing_classes)}")
        return ": ".join(parts)
    if isinstance(result, ClassAuditReport):
        failed = [k for k, v in result.checks.items() if v.status == "failed"]
        return (
            f"Audit failed for class {result.class_name!r} (mode={result.mode!r}): "
            f"failed_checks={failed}"
        )
    if isinstance(result, CancellingFaultSelfCheckReport):
        return (
            "Cancelling-fault audit self-check failed "
            f"(baseline_passed={result.baseline_passed}, "
            f"cancelling_heat_bath_caught={result.cancelling_heat_bath_caught}, "
            f"reserve_violation_caught={result.reserve_violation_caught})"
        )
    if isinstance(result, AuditCheckResult):
        return (
            f"Audit check {result.name!r} failed "
            f"(value={result.value!r}, threshold={result.threshold!r}, detail={result.detail!r})"
        )
    if isinstance(result, Mapping):
        failed_checks = result.get("failed_checks")
        if failed_checks:
            return f"Audit failed (passed=False): failed_checks={failed_checks!r}"
        return "Audit failed (passed=False)"
    failed_checks = getattr(result, "failed_checks", None)
    if failed_checks:
        return f"Audit failed (passed=False): failed_checks={failed_checks!r}"
    return "Audit failed (passed=False)"


def _enforce_audit_verdict(result: Any) -> Any:
    """Fail closed with :class:`AuditFailedError` if an audit returned a failing verdict."""
    if _verdict_is_false(result):
        raise AuditFailedError(_format_audit_failure_message(result), report=result)
    if isinstance(result, AuditCheckResult):
        if result.status == "failed":
            raise AuditFailedError(_format_audit_failure_message(result), report=result)
        return result
    if isinstance(result, Mapping) and "passed" in result:
        verdict = result["passed"]
        if not callable(verdict) and _verdict_is_false(verdict):
            raise AuditFailedError(_format_audit_failure_message(result), report=result)
        return result
    verdict = getattr(result, "passed", _MISSING_ATTR)
    if verdict is not _MISSING_ATTR and not callable(verdict) and _verdict_is_false(verdict):
        raise AuditFailedError(_format_audit_failure_message(result), report=result)
    return result


def _run_timed_task(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    cancel_path: str | None = None,
    check_audit: bool = False,
) -> tuple[Any, float]:
    if cancel_path is not None and os.path.exists(cancel_path):
        raise _PipelineAbortedError("AsyncPipelineOverlap aborted")
    t0 = time.perf_counter()
    try:
        res = fn(*args, **kwargs)
        if check_audit:
            _enforce_audit_verdict(res)
    except BaseException:
        if cancel_path is not None:
            _touch_cancel_sentinel(cancel_path)
        raise
    return res, (time.perf_counter() - t0) * 1000.0


def _run_timed_task_guarded(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    failed_event: threading.Event,
    error_getter: Callable[[], BaseException | None],
    check_audit: bool = False,
) -> tuple[Any, float]:
    if failed_event.is_set():
        err = error_getter()
        if err is not None:
            raise err
        raise _PipelineAbortedError("AsyncPipelineOverlap aborted")
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if check_audit:
        _enforce_audit_verdict(res)
    return res, elapsed_ms


def _spatial_replay_write_impl(
    directory: Any,
    kwargs: dict[str, Any],
    is_cancelled: Callable[[], bool],
    make_abort_error: Callable[[], BaseException],
) -> Any:
    """Lazy passive spatial_replay.write wrapper with pre-execution and pre-commit abort checks."""
    from cells.records import spatial_replay

    if is_cancelled():
        raise make_abort_error()

    target = Path(directory)
    # Preserve exact RecordingRefused refusal when target already exists or is a symlink.
    if target.exists() or target.is_symlink():
        return spatial_replay.write(target, **kwargs)

    stage_dir = target.parent / f".{target.name}.hybrid_stage.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    created_parents: list[Path] = []
    try:
        for parent in reversed(target.parents):
            if not parent.exists():
                parent.mkdir()
                created_parents.append(parent)
        report = spatial_replay.write(stage_dir, **kwargs)
        # Pre-commit cancellation check right before publishing target on disk.
        if is_cancelled():
            raise make_abort_error()
        if target.exists() or target.is_symlink():
            shutil.rmtree(stage_dir, ignore_errors=True)
            return spatial_replay.write(target, **kwargs)
        stage_dir.rename(target)
        return {**report, "folder": target.name}
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        for parent in reversed(created_parents):
            try:
                parent.rmdir()
            except OSError:
                pass
        raise


def _spatial_replay_write_task(directory: Any, kwargs: dict[str, Any]) -> Any:
    """Lazy passive wrapper around ``cells.records.spatial_replay.write`` (``@3``)."""
    from cells.records import spatial_replay

    return spatial_replay.write(directory, **kwargs)


def _spatial_replay_write_guarded_thread(
    directory: Any,
    kwargs: dict[str, Any],
    failed_event: threading.Event,
    error_getter: Callable[[], BaseException | None],
) -> Any:
    def _make_err() -> BaseException:
        return error_getter() or _PipelineAbortedError("AsyncPipelineOverlap aborted")

    return _spatial_replay_write_impl(directory, kwargs, failed_event.is_set, _make_err)


def _spatial_replay_write_guarded_process(
    directory: Any,
    kwargs: dict[str, Any],
    cancel_path: str | None,
) -> Any:
    def _is_cancelled() -> bool:
        return cancel_path is not None and os.path.exists(cancel_path)

    def _make_err() -> BaseException:
        return _PipelineAbortedError("AsyncPipelineOverlap aborted")

    return _spatial_replay_write_impl(directory, kwargs, _is_cancelled, _make_err)


@dataclass
class _AsyncHandleState:
    accounted: bool = False
    error_reported: bool = False
    aborted_by_upstream: bool = False
    user_cancelled: bool = False
    drained: bool = False
    generation: int = 0


@dataclass(frozen=True)
class AsyncTaskHandle:
    """Handle to a background task scheduled on :class:`AsyncPipelineOverlap`."""

    category: Literal["audit", "prep", "pack"]
    sequence_id: int
    future: Future[tuple[Any, float]]
    _state: _AsyncHandleState = dataclasses.field(
        default_factory=_AsyncHandleState, compare=False, repr=False
    )
    _owner_id: int | None = dataclasses.field(default=None, compare=False, repr=False)
    _owner_ref: weakref.ReferenceType[AsyncPipelineOverlap] | None = dataclasses.field(
        default=None, compare=False, repr=False
    )

    def cancel(self) -> bool:
        """Atomically cancel this task if it has not yet been promoted or started."""
        owner = self._owner_ref() if self._owner_ref is not None else None
        if owner is not None:
            return owner._cancel_handle(self)
        cancelled = self.future.cancel()
        if cancelled:
            self._state.user_cancelled = True
        return cancelled

    def cancelled(self) -> bool:
        """Return True if this task was cancelled."""
        return self.future.cancelled()

    def done(self) -> bool:
        """Return True if this task has completed or been cancelled."""
        return self.future.done()


@dataclass
class _StagedPackTask:
    handle: AsyncTaskHandle
    gate_future: Future[tuple[Any, float]]
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    remaining_deps: set[int]
    cancel_path: str | None = None
    slot_held: bool = True


@dataclass(frozen=True)
class AsyncPipelineMetrics:
    """Timing summary for :class:`AsyncPipelineOverlap`."""

    audit_ms: float
    prep_ms: float
    pack_ms: float
    tasks_completed: int
    drain_wait_ms: float
    submit_wait_ms: float
    overlap_saved_ms: float


def _pin_async_thread(core_queue: Any, error_box: list[BaseException]) -> None:
    if core_queue is None or not hasattr(os, "sched_setaffinity"):
        return
    try:
        core_id = int(core_queue.get_nowait())
        os.sched_setaffinity(0, {core_id})
    except BaseException as exc:
        error_box.append(exc)
        raise


class AsyncPipelineOverlap:
    """Bounded async pipeline overlapping audits, input prep, and passive replay packaging.

    Supports either lightweight bounded host threads (``backend="thread"``, optionally pinned
    per thread to reserved async cores on Linux) or a dedicated spawned :class:`CpuPoolBackend`
    (``backend="process"``) pinned 1-to-1 on reserved async cores. Enforces atomic bounded
    backpressure (``max_in_flight``) across concurrent submitters, signals background failures
    immediately so subsequent submissions fail fast, stages packaging behind pending audits so
    packaging never publishes unverified or post-failure chunks, enforces failing audit verdicts
    (``passed=False`` -> :class:`AuditFailedError`), and surfaces any unobserved background
    exception on :meth:`wait`, :meth:`drain`, :meth:`close`, or ``__exit__``.
    """

    def __init__(
        self,
        *,
        max_workers: int = 1,
        max_in_flight: int = 4,
        backend: Literal["thread", "process"] = "thread",
        cpu_ids: Sequence[int] | None = None,
        worker_init: Callable[..., Any] | None = None,
        worker_initargs: tuple[Any, ...] = (),
    ) -> None:
        if backend not in ("thread", "process"):
            raise ConfigError(f"backend must be 'thread' or 'process', got {backend!r}")
        self.backend: Literal["thread", "process"] = backend
        self.max_workers = _require_strict_int(max_workers, "max_workers", minimum=1)
        self.max_in_flight = _require_strict_int(max_in_flight, "max_in_flight", minimum=1)
        if cpu_ids is not None:
            avail = _process_available_cores()
            self.cpu_ids: tuple[int, ...] = _validate_explicit_cores(cpu_ids, "cpu_ids", avail)
            self.max_workers = len(self.cpu_ids)
        elif backend == "process":
            proc_alloc = allocate_cpu_cores(
                self.max_workers,
                reserved_per_gpu=0,
                n_gpus=0,
                strict_affinity=False,
            )
            if not proc_alloc.worker_cores:
                raise ConfigError("AsyncPipelineOverlap(backend='process') requires >= 1 CPU core")
            self.cpu_ids = proc_alloc.worker_cores
            self.max_workers = len(self.cpu_ids)
        else:
            self.cpu_ids = ()
        self._worker_init = worker_init
        self._worker_initargs = tuple(worker_initargs)
        self._thread_pool: ThreadPoolExecutor | None = None
        self._process_pool: CpuPoolBackend | None = None
        self._cancel_dir: str | None = None
        self._cancel_dir_finalizer: weakref.finalize | None = None
        self._init_errors: list[BaseException] = []
        self._init_error_observed: bool = False
        self._slots = threading.BoundedSemaphore(self.max_in_flight)
        self._lock = threading.Lock()
        self._failed_event = threading.Event()
        self._handles: dict[int, AsyncTaskHandle] = {}
        self._pool_futures: dict[int, tuple[AsyncTaskHandle, Future[Any]]] = {}
        self._active_audits: dict[int, AsyncTaskHandle] = {}
        self._staged_packs: dict[int, _StagedPackTask] = {}
        self._error_callbacks: list[Callable[[BaseException], None]] = []
        self._closing: bool = False
        self._generation: int = 0
        self._next_seq = 0
        self._audit_ms = 0.0
        self._prep_ms = 0.0
        self._pack_ms = 0.0
        self._tasks_completed = 0
        self._drain_wait_ms = 0.0
        self._submit_wait_ms = 0.0
        self._first_error: BaseException | None = None
        self._error_observed: bool = False

    def _cancel_path_locked(self) -> str | None:
        if self.backend != "process":
            return None
        if self._cancel_dir is None:
            self._cancel_dir = tempfile.mkdtemp(prefix="cells-async-cancel-")
            self._cancel_dir_finalizer = weakref.finalize(
                self, shutil.rmtree, self._cancel_dir, True
            )
        return os.path.join(self._cancel_dir, f"cancel_gen_{self._generation}")

    def _current_cancel_path_if_created_locked(self) -> str | None:
        if self._cancel_dir is None:
            return None
        return os.path.join(self._cancel_dir, f"cancel_gen_{self._generation}")

    def _cleanup_cancel_dir(self) -> None:
        with self._lock:
            cancel_dir = self._cancel_dir
            finalizer = self._cancel_dir_finalizer
            self._cancel_dir = None
            self._cancel_dir_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        if cancel_dir is not None:
            shutil.rmtree(cancel_dir, ignore_errors=True)

    @property
    def has_failed(self) -> bool:
        """Return True if any background task or worker initialization has failed."""
        return self._failed_event.is_set() or bool(self._init_errors)

    def _add_error_callback(self, callback: Callable[[BaseException], None]) -> None:
        with self._lock:
            self._error_callbacks.append(callback)

    def _remove_error_callback(self, callback: Callable[[BaseException], None]) -> None:
        with self._lock:
            try:
                self._error_callbacks.remove(callback)
            except ValueError:
                pass

    def _get_first_error(self) -> BaseException | None:
        with self._lock:
            if self._first_error is not None:
                return self._first_error
            if self._init_errors:
                return self._init_errors[0]
            return None

    def _check_completed_failures_locked(self) -> BaseException | None:
        if self._first_error is not None:
            return self._first_error
        for handle, fut in list(self._pool_futures.values()):
            if handle._state.drained or handle._state.generation != self._generation:
                continue
            if fut.done() and not fut.cancelled():
                exc = fut.exception()
                if exc is not None and not isinstance(exc, _PipelineAbortedError):
                    self._first_error = exc
                    self._error_observed = bool(handle._state.error_reported)
                    self._failed_event.set()
                    _touch_cancel_sentinel(self._current_cancel_path_if_created_locked())
                    return exc
        if self._init_errors:
            return self._init_errors[0]
        return None

    def _raise_if_failed(self) -> None:
        err: BaseException | None = None
        with self._lock:
            self._check_completed_failures_locked()
            if self._first_error is not None:
                err = self._first_error
                self._error_observed = True
            elif self._init_errors:
                err = self._init_errors[0]
                self._init_error_observed = True
        if err is not None:
            raise err

    def _pop_dependent_staged_locked(self, cancelled_seq: int) -> list[_StagedPackTask]:
        aborted: list[_StagedPackTask] = []
        frontier = deque([cancelled_seq])
        while frontier:
            dep_seq = frontier.popleft()
            to_pop = [
                seq
                for seq, staged in self._staged_packs.items()
                if dep_seq in staged.remaining_deps
            ]
            for seq in to_pop:
                staged = self._staged_packs.pop(seq)
                aborted.append(staged)
                frontier.append(seq)
        return aborted

    def _abort_staged_tasks(
        self,
        staged_list: list[_StagedPackTask],
        exc: BaseException,
    ) -> None:
        for staged in staged_list:
            staged.handle._state.aborted_by_upstream = True
            if not staged.gate_future.done():
                try:
                    staged.gate_future.set_exception(exc)
                except concurrent.futures.InvalidStateError:
                    pass
            release_slot = False
            with self._lock:
                if staged.slot_held:
                    staged.slot_held = False
                    release_slot = True
            if release_slot:
                self._slots.release()

    def _cancel_staged_tasks(self, staged_list: list[_StagedPackTask]) -> None:
        """Cancel staged dependents cleanly due to user cancellation (never poisoning pipeline)."""
        for staged in staged_list:
            seq = staged.handle.sequence_id
            release_slot = False
            with self._lock:
                staged.handle._state.user_cancelled = True
                self._handles.pop(seq, None)
                if staged.slot_held:
                    staged.slot_held = False
                    release_slot = True
            staged.gate_future.cancel()
            if release_slot:
                self._slots.release()

    def _cancel_handle(self, handle: AsyncTaskHandle) -> bool:
        seq = handle.sequence_id
        release_slot = False
        dependents_to_cancel: list[_StagedPackTask] = []
        with self._lock:
            staged = self._staged_packs.pop(seq, None)
            if staged is not None:
                handle._state.user_cancelled = True
                self._handles.pop(seq, None)
                if staged.slot_held:
                    staged.slot_held = False
                    release_slot = True
                dependents_to_cancel = self._pop_dependent_staged_locked(seq)
        if staged is not None:
            cancelled = staged.gate_future.cancel()
            if release_slot:
                self._slots.release()
            if dependents_to_cancel:
                self._cancel_staged_tasks(dependents_to_cancel)
            return cancelled
        cancelled = handle.future.cancel()
        if cancelled:
            with self._lock:
                handle._state.user_cancelled = True
                self._handles.pop(seq, None)
        return cancelled

    def _make_gate_cancel_callback(
        self,
        staged: _StagedPackTask,
    ) -> Callable[[Future[tuple[Any, float]]], None]:
        seq = staged.handle.sequence_id

        def _on_gate_done(gate_fut: Future[tuple[Any, float]]) -> None:
            if not gate_fut.cancelled():
                return
            release_slot = False
            dependents_to_cancel: list[_StagedPackTask] = []
            with self._lock:
                staged.handle._state.user_cancelled = True
                self._handles.pop(seq, None)
                popped = self._staged_packs.pop(seq, None)
                if popped is not None and popped.slot_held:
                    popped.slot_held = False
                    release_slot = True
                dependents_to_cancel = self._pop_dependent_staged_locked(seq)
            if release_slot:
                self._slots.release()
            if dependents_to_cancel:
                self._cancel_staged_tasks(dependents_to_cancel)

        return _on_gate_done

    def _record_failure(
        self,
        exc: BaseException,
        *,
        source_handle: AsyncTaskHandle | None = None,
        observed: bool = False,
    ) -> None:
        if isinstance(exc, _PipelineAbortedError):
            return
        with self._lock:
            if source_handle is not None and (
                source_handle._state.drained
                or source_handle._state.generation != self._generation
            ):
                return
            if (
                not observed
                and source_handle is not None
                and (
                    source_handle._state.aborted_by_upstream
                    or source_handle._state.user_cancelled
                )
            ):
                return
            if observed and source_handle is not None:
                source_handle._state.error_reported = True
            already_reported = bool(
                observed or (source_handle is not None and source_handle._state.error_reported)
            )
            if self._first_error is None:
                self._first_error = exc
                self._error_observed = already_reported
            elif self._first_error is exc and already_reported:
                self._error_observed = True
            if (
                self._init_errors
                and already_reported
                and isinstance(exc, concurrent.futures.BrokenExecutor)
            ):
                self._init_error_observed = True
            self._failed_event.set()
            cancel_path = self._current_cancel_path_if_created_locked()
            queued_futs = [fut for _, fut in self._pool_futures.values()]
            staged_list = list(self._staged_packs.values())
            self._staged_packs.clear()
            callbacks = list(self._error_callbacks)
        _touch_cancel_sentinel(cancel_path)
        for qfut in queued_futs:
            qfut.cancel()
        self._abort_staged_tasks(staged_list, exc)
        for cb in callbacks:
            try:
                cb(exc)
            except Exception:
                pass

    def _submit_to_pool_locked(
        self,
        category: Literal["audit", "prep", "pack"],
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        cancel_path: str | None = None,
    ) -> Future[tuple[Any, float]]:
        check_audit = category == "audit"
        if self.backend == "thread":
            assert self._thread_pool is not None
            return self._thread_pool.submit(
                _run_timed_task_guarded,
                fn,
                args,
                kwargs,
                self._failed_event,
                self._get_first_error,
                check_audit,
            )
        assert self._process_pool is not None
        eff_cancel = cancel_path if cancel_path is not None else self._cancel_path_locked()
        return self._process_pool.submit(_run_timed_task, fn, args, kwargs, eff_cancel, check_audit)

    def _promote_ready_packs(self, completed_seq: int) -> None:
        promoted: list[tuple[_StagedPackTask, Future[tuple[Any, float]]]] = []
        failed_promotions: list[tuple[_StagedPackTask, BaseException]] = []
        cancelled_dependents: list[_StagedPackTask] = []
        slots_to_release = 0
        with self._lock:
            if self._failed_event.is_set() or self._closing:
                return
            ready_keys: list[int] = []
            for seq, staged in self._staged_packs.items():
                staged.remaining_deps.discard(completed_seq)
                if not staged.remaining_deps:
                    ready_keys.append(seq)
            for seq in sorted(ready_keys):
                staged = self._staged_packs.pop(seq, None)
                if staged is None:
                    continue
                if (
                    staged.handle._state.user_cancelled
                    or staged.gate_future.done()
                    or not staged.gate_future.set_running_or_notify_cancel()
                ):
                    staged.handle._state.user_cancelled = True
                    self._handles.pop(seq, None)
                    if staged.slot_held:
                        staged.slot_held = False
                        slots_to_release += 1
                    cancelled_dependents.extend(self._pop_dependent_staged_locked(seq))
                    continue
                try:
                    real_fut = self._submit_to_pool_locked(
                        staged.handle.category,
                        staged.fn,
                        staged.args,
                        staged.kwargs,
                        cancel_path=staged.cancel_path,
                    )
                except BaseException as exc:
                    failed_promotions.append((staged, exc))
                else:
                    self._pool_futures[seq] = (staged.handle, real_fut)
                    promoted.append((staged, real_fut))

        for _ in range(slots_to_release):
            self._slots.release()

        if cancelled_dependents:
            self._cancel_staged_tasks(cancelled_dependents)

        for staged, exc in failed_promotions:
            self._record_failure(exc, source_handle=staged.handle)
            self._abort_staged_tasks([staged], exc)

        for staged, real_fut in promoted:
            real_fut.add_done_callback(self._make_staged_done_callback(staged))

    def _make_staged_done_callback(
        self,
        staged: _StagedPackTask,
    ) -> Callable[[Future[tuple[Any, float]]], None]:
        seq = staged.handle.sequence_id

        def _on_staged_done(real_fut: Future[tuple[Any, float]]) -> None:
            try:
                if real_fut.cancelled():
                    abort_err = self._get_first_error() or _PipelineAbortedError(
                        "AsyncPipelineOverlap pack task cancelled"
                    )
                    staged.handle._state.aborted_by_upstream = True
                    if not staged.gate_future.done():
                        try:
                            staged.gate_future.set_exception(abort_err)
                        except concurrent.futures.InvalidStateError:
                            pass
                else:
                    exc = real_fut.exception()
                    if exc is not None:
                        if isinstance(exc, _PipelineAbortedError):
                            abort_err = self._get_first_error() or exc
                            staged.handle._state.aborted_by_upstream = True
                            if not staged.gate_future.done():
                                try:
                                    staged.gate_future.set_exception(abort_err)
                                except concurrent.futures.InvalidStateError:
                                    pass
                        else:
                            self._record_failure(exc, source_handle=staged.handle)
                            if not staged.gate_future.done():
                                try:
                                    staged.gate_future.set_exception(exc)
                                except concurrent.futures.InvalidStateError:
                                    pass
                    else:
                        res = real_fut.result()
                        if not staged.gate_future.done():
                            try:
                                staged.gate_future.set_result(res)
                            except concurrent.futures.InvalidStateError:
                                pass
                with self._lock:
                    self._pool_futures.pop(seq, None)
                if not real_fut.cancelled() and real_fut.exception() is None:
                    self._promote_ready_packs(seq)
            finally:
                release_slot = False
                with self._lock:
                    if staged.slot_held:
                        staged.slot_held = False
                        release_slot = True
                if release_slot:
                    self._slots.release()

        return _on_staged_done

    def _make_done_callback(
        self,
        handle: AsyncTaskHandle,
    ) -> Callable[[Future[tuple[Any, float]]], None]:
        seq = handle.sequence_id

        def _on_done(fut: Future[tuple[Any, float]]) -> None:
            try:
                exc: BaseException | None = None
                cancelled = fut.cancelled()
                if not cancelled:
                    exc = fut.exception()
                if cancelled:
                    user_cancel = False
                    with self._lock:
                        if not self._failed_event.is_set() and not self._closing:
                            handle._state.user_cancelled = True
                            self._handles.pop(seq, None)
                            user_cancel = True
                        else:
                            handle._state.aborted_by_upstream = True
                        self._pool_futures.pop(seq, None)
                        self._active_audits.pop(seq, None)
                        dependents = self._pop_dependent_staged_locked(seq)
                    if dependents:
                        if user_cancel:
                            self._cancel_staged_tasks(dependents)
                        else:
                            abort_err = self._get_first_error() or _PipelineAbortedError(
                                "Prerequisite task was cancelled"
                            )
                            self._abort_staged_tasks(dependents, abort_err)
                    return
                if isinstance(exc, _PipelineAbortedError):
                    with self._lock:
                        handle._state.aborted_by_upstream = True
                        self._pool_futures.pop(seq, None)
                        self._active_audits.pop(seq, None)
                        dependents = self._pop_dependent_staged_locked(seq)
                    if dependents:
                        abort_err = self._get_first_error() or exc
                        self._abort_staged_tasks(dependents, abort_err)
                    return
                if exc is not None:
                    self._record_failure(exc, source_handle=handle)
                with self._lock:
                    self._pool_futures.pop(seq, None)
                    self._active_audits.pop(seq, None)
                if exc is None:
                    self._promote_ready_packs(seq)
            finally:
                self._slots.release()

        return _on_done

    def _ensure_executor(self) -> None:
        with self._lock:
            if self._closing:
                raise ConfigError("AsyncPipelineOverlap is closed")
            if self.backend == "thread":
                if self._thread_pool is None:
                    self._init_errors = []
                    self._init_error_observed = False
                    if self.cpu_ids:
                        import queue as std_queue

                        q: std_queue.Queue[int] = std_queue.Queue()
                        for cid in self.cpu_ids:
                            q.put(cid)
                        self._thread_pool = ThreadPoolExecutor(
                            max_workers=self.max_workers,
                            thread_name_prefix="cells-async-overlap",
                            initializer=_pin_async_thread,
                            initargs=(q, self._init_errors),
                        )
                    else:
                        self._thread_pool = ThreadPoolExecutor(
                            max_workers=self.max_workers,
                            thread_name_prefix="cells-async-overlap",
                        )
            else:
                if self._process_pool is None:
                    self._process_pool = CpuPoolBackend(
                        n_workers=self.max_workers,
                        reserved_per_gpu=0,
                        n_gpus=0,
                        cpu_ids=self.cpu_ids if self.cpu_ids else None,
                        worker_init=self._worker_init,
                        worker_initargs=self._worker_initargs,
                    )
                    self._process_pool.start()

    def _account_result_locked(self, handle: AsyncTaskHandle, elapsed_ms: float) -> None:
        if not handle._state.accounted:
            handle._state.accounted = True
            if handle.category == "audit":
                self._audit_ms += elapsed_ms
            elif handle.category == "prep":
                self._prep_ms += elapsed_ms
            else:
                self._pack_ms += elapsed_ms
            self._tasks_completed += 1

    def _submit_internal(
        self,
        category: Literal["audit", "prep", "pack"],
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        depends_on: AsyncTaskHandle | None = None,
    ) -> AsyncTaskHandle:
        if category not in ("audit", "prep", "pack"):
            raise ConfigError(f"category must be 'audit', 'prep', or 'pack', got {category!r}")
        if not callable(fn):
            raise ConfigError("Task fn must be callable")
        if depends_on is not None:
            if not isinstance(depends_on, AsyncTaskHandle):
                raise ConfigError(
                    f"depends_on must be an AsyncTaskHandle, got {type(depends_on).__name__}"
                )
            if depends_on._owner_id != id(self):
                raise ConfigError(
                    "depends_on AsyncTaskHandle belongs to a different AsyncPipelineOverlap "
                    "instance"
                )

        self._raise_if_failed()
        if depends_on is not None and depends_on.future.done():
            if depends_on.future.cancelled():
                raise self._get_first_error() or concurrent.futures.CancelledError(
                    "Prerequisite task was cancelled"
                )
            dep_exc = depends_on.future.exception()
            if dep_exc is not None:
                if (
                    depends_on._state.user_cancelled
                    or depends_on._state.aborted_by_upstream
                    or isinstance(dep_exc, concurrent.futures.CancelledError)
                ):
                    raise self._get_first_error() or dep_exc
                self._record_failure(dep_exc, source_handle=depends_on, observed=True)
                raise dep_exc

        self._ensure_executor()

        if not self._slots.acquire(blocking=False):
            t_wait0 = time.perf_counter()
            self._slots.acquire(blocking=True)
            wait_ms = (time.perf_counter() - t_wait0) * 1000.0
            with self._lock:
                self._submit_wait_ms += wait_ms

        staged_task: _StagedPackTask | None = None
        direct_fut: Future[tuple[Any, float]] | None = None
        try:
            self._raise_if_failed()
            with self._lock:
                if self._closing:
                    raise ConfigError("AsyncPipelineOverlap is closed")
                if self._failed_event.is_set():
                    err = self._first_error
                    self._error_observed = True
                    if err is not None:
                        raise err
                    raise concurrent.futures.CancelledError("AsyncPipelineOverlap aborted")

                pending_deps: set[int] = set()
                if category == "pack":
                    for a_seq, a_handle in list(self._active_audits.items()):
                        if a_handle.future.done():
                            if a_handle.future.cancelled():
                                raise self._first_error or concurrent.futures.CancelledError(
                                    "Prerequisite audit task was cancelled"
                                )
                            a_exc = a_handle.future.exception()
                            if a_exc is not None:
                                if (
                                    a_handle._state.user_cancelled
                                    or a_handle._state.aborted_by_upstream
                                    or isinstance(a_exc, concurrent.futures.CancelledError)
                                ):
                                    raise self._first_error or a_exc
                                if self._first_error is None:
                                    self._first_error = a_exc
                                self._error_observed = True
                                self._failed_event.set()
                                _touch_cancel_sentinel(
                                    self._current_cancel_path_if_created_locked()
                                )
                                raise self._first_error or a_exc
                        else:
                            pending_deps.add(a_seq)
                if depends_on is not None:
                    if depends_on.future.done():
                        if depends_on.future.cancelled():
                            raise self._first_error or concurrent.futures.CancelledError(
                                "Prerequisite task was cancelled"
                            )
                        dep_exc = depends_on.future.exception()
                        if dep_exc is not None:
                            if (
                                depends_on._state.user_cancelled
                                or depends_on._state.aborted_by_upstream
                                or isinstance(dep_exc, concurrent.futures.CancelledError)
                            ):
                                raise self._first_error or dep_exc
                            self._first_error = self._first_error or dep_exc
                            self._error_observed = True
                            self._failed_event.set()
                            _touch_cancel_sentinel(
                                self._current_cancel_path_if_created_locked()
                            )
                            raise self._first_error or dep_exc
                    else:
                        pending_deps.add(depends_on.sequence_id)

                cancel_path = self._cancel_path_locked() if self.backend == "process" else None
                exec_fn = fn
                exec_args = args
                exec_kwargs = kwargs
                if fn is _spatial_replay_write_task:
                    directory_arg, replay_kwargs = args
                    if self.backend == "thread":
                        exec_fn = _spatial_replay_write_guarded_thread
                        exec_args = (
                            directory_arg,
                            replay_kwargs,
                            self._failed_event,
                            self._get_first_error,
                        )
                        exec_kwargs = {}
                    else:
                        exec_fn = _spatial_replay_write_guarded_process
                        exec_args = (directory_arg, replay_kwargs, cancel_path)
                        exec_kwargs = {}

                seq = self._next_seq
                self._next_seq += 1
                owner_ref = weakref.ref(self)

                if pending_deps:
                    gate_fut: Future[tuple[Any, float]] = Future()
                    handle = AsyncTaskHandle(
                        category=category,
                        sequence_id=seq,
                        future=gate_fut,
                        _state=_AsyncHandleState(generation=self._generation),
                        _owner_id=id(self),
                        _owner_ref=owner_ref,
                    )
                    staged_task = _StagedPackTask(
                        handle=handle,
                        gate_future=gate_fut,
                        fn=exec_fn,
                        args=exec_args,
                        kwargs=exec_kwargs,
                        remaining_deps=pending_deps,
                        cancel_path=cancel_path,
                    )
                    self._handles[seq] = handle
                    self._staged_packs[seq] = staged_task
                else:
                    direct_fut = self._submit_to_pool_locked(
                        category,
                        exec_fn,
                        exec_args,
                        exec_kwargs,
                        cancel_path=cancel_path,
                    )
                    handle = AsyncTaskHandle(
                        category=category,
                        sequence_id=seq,
                        future=direct_fut,
                        _state=_AsyncHandleState(generation=self._generation),
                        _owner_id=id(self),
                        _owner_ref=owner_ref,
                    )
                    self._handles[seq] = handle
                    self._pool_futures[seq] = (handle, direct_fut)
                    if category == "audit":
                        self._active_audits[seq] = handle
        except BaseException:
            self._slots.release()
            raise

        if staged_task is not None:
            staged_task.gate_future.add_done_callback(self._make_gate_cancel_callback(staged_task))
            return handle
        assert direct_fut is not None
        direct_fut.add_done_callback(self._make_done_callback(handle))
        return handle

    def submit(
        self,
        category: Literal["audit", "prep", "pack"],
        fn: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncTaskHandle:
        """Schedule a categorized background task with atomic ``max_in_flight`` backpressure."""
        return self._submit_internal(category, fn, args, kwargs)

    def submit_audit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> AsyncTaskHandle:
        return self._submit_internal("audit", fn, args, kwargs)

    def submit_prep(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> AsyncTaskHandle:
        return self._submit_internal("prep", fn, args, kwargs)

    def submit_pack(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> AsyncTaskHandle:
        return self._submit_internal("pack", fn, args, kwargs)

    def submit_gated_pack(
        self,
        audit_handle: AsyncTaskHandle,
        fn: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncTaskHandle:
        """Schedule a packaging task strictly gated on ``audit_handle`` (and all active audits)."""
        return self._submit_internal("pack", fn, args, kwargs, depends_on=audit_handle)

    def submit_spatial_replay_write(
        self,
        directory: Any,
        *,
        depends_on: AsyncTaskHandle | None = None,
        **write_kwargs: Any,
    ) -> AsyncTaskHandle:
        """Schedule passive ``cells.records.spatial_replay.write`` (``@3``) packaging."""
        return self._submit_internal(
            "pack",
            _spatial_replay_write_task,
            (directory, dict(write_kwargs)),
            {},
            depends_on=depends_on,
        )

    def wait(self, handle: AsyncTaskHandle) -> Any:
        """Wait for one handle idempotently (metrics counted once), re-raising any failure."""
        if not isinstance(handle, AsyncTaskHandle):
            raise ConfigError(f"handle must be an AsyncTaskHandle, got {type(handle).__name__}")
        if handle._owner_id is not None and handle._owner_id != id(self):
            raise ConfigError(
                "AsyncTaskHandle belongs to a different AsyncPipelineOverlap instance"
            )
        already_done = handle.future.done()
        t0 = time.perf_counter()
        try:
            res, elapsed_ms = handle.future.result()
        except concurrent.futures.CancelledError as exc:
            wait_ms = 0.0 if already_done else (time.perf_counter() - t0) * 1000.0
            upstream: BaseException | None = None
            is_real_failure = False
            with self._lock:
                self._drain_wait_ms += wait_ms
                self._handles.pop(handle.sequence_id, None)
                if handle._state.user_cancelled or (
                    handle.future.cancelled() and not self._failed_event.is_set()
                ):
                    handle._state.user_cancelled = True
                    raise
                if (
                    isinstance(exc, _PipelineAbortedError)
                    or handle.future.cancelled()
                    or handle._state.aborted_by_upstream
                ):
                    handle._state.aborted_by_upstream = True
                    handle._state.error_reported = True
                    self._check_completed_failures_locked()
                    upstream = self._first_error or (
                        self._init_errors[0] if self._init_errors else None
                    )
                    if upstream is not None:
                        if upstream is self._first_error:
                            self._error_observed = True
                        else:
                            self._init_error_observed = True
                else:
                    handle._state.error_reported = True
                    is_real_failure = True
            if is_real_failure:
                self._record_failure(exc, source_handle=handle, observed=True)
                raise
            if upstream is not None:
                raise upstream from None
            raise
        except BaseException as exc:
            wait_ms = 0.0 if already_done else (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._drain_wait_ms += wait_ms
                self._handles.pop(handle.sequence_id, None)
                handle._state.error_reported = True
            self._record_failure(exc, source_handle=handle, observed=True)
            raise
        wait_ms = 0.0 if already_done else (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._drain_wait_ms += wait_ms
            self._handles.pop(handle.sequence_id, None)
            self._account_result_locked(handle, elapsed_ms)
            init_err = self._init_errors[0] if self._init_errors else None
            if init_err is not None:
                self._init_error_observed = True
        if init_err is not None:
            raise init_err
        return res

    def drain(self) -> AsyncPipelineMetrics:
        """Wait for every pending task to finish and fail closed if any task raised."""
        t0 = time.perf_counter()
        any_waited = False
        unreported_err: BaseException | None = None
        processed_handles: list[AsyncTaskHandle] = []
        while True:
            with self._lock:
                handles = sorted(self._handles.values(), key=lambda h: h.sequence_id)
                self._handles.clear()
            if not handles:
                break
            processed_handles.extend(handles)
            for handle in handles:
                if not handle.future.done():
                    any_waited = True
                try:
                    _, elapsed_ms = handle.future.result()
                except concurrent.futures.CancelledError as exc:
                    record_exc = False
                    with self._lock:
                        if handle._state.user_cancelled or (
                            handle.future.cancelled() and not self._failed_event.is_set()
                        ):
                            handle._state.user_cancelled = True
                        elif (
                            isinstance(exc, _PipelineAbortedError)
                            or handle.future.cancelled()
                            or handle._state.aborted_by_upstream
                        ):
                            handle._state.aborted_by_upstream = True
                        else:
                            already_observed_first = bool(
                                self._error_observed and exc is self._first_error
                            )
                            if not handle._state.error_reported and not already_observed_first:
                                handle._state.error_reported = True
                                if unreported_err is None:
                                    unreported_err = exc
                            elif already_observed_first:
                                handle._state.error_reported = True
                            record_exc = True
                    if record_exc:
                        self._record_failure(exc, source_handle=handle, observed=True)
                except BaseException as exc:
                    with self._lock:
                        already_observed_first = bool(
                            self._error_observed and exc is self._first_error
                        )
                        if (
                            not handle._state.error_reported
                            and not handle._state.aborted_by_upstream
                            and not handle._state.user_cancelled
                            and not already_observed_first
                        ):
                            handle._state.error_reported = True
                            if unreported_err is None:
                                unreported_err = exc
                        elif already_observed_first:
                            handle._state.error_reported = True
                    self._record_failure(exc, source_handle=handle, observed=True)
                else:
                    with self._lock:
                        self._account_result_locked(handle, elapsed_ms)

        wait_ms = (time.perf_counter() - t0) * 1000.0 if any_waited else 0.0
        with self._lock:
            self._drain_wait_ms += wait_ms
            for handle in processed_handles:
                handle._state.drained = True
                self._pool_futures.pop(handle.sequence_id, None)
                self._active_audits.pop(handle.sequence_id, None)
            err_to_raise: BaseException | None = None
            if self._first_error is not None and not self._error_observed:
                err_to_raise = self._first_error
                self._error_observed = True
                if self._init_errors and isinstance(
                    err_to_raise, concurrent.futures.BrokenExecutor
                ):
                    self._init_error_observed = True
            elif unreported_err is not None:
                err_to_raise = unreported_err
                if self._init_errors and isinstance(
                    err_to_raise, concurrent.futures.BrokenExecutor
                ):
                    self._init_error_observed = True
            elif self._init_errors and not self._init_error_observed:
                err_to_raise = self._init_errors[0]
                self._init_error_observed = True

            if not self._handles and not self._staged_packs and not self._init_errors:
                self._generation += 1
                self._pool_futures.clear()
                self._active_audits.clear()
                self._first_error = None
                self._error_observed = False
                self._failed_event.clear()
            metrics = self._snapshot_metrics_locked()
        if err_to_raise is not None:
            raise err_to_raise
        return metrics

    def _snapshot_metrics_locked(self) -> AsyncPipelineMetrics:
        total_work = self._audit_ms + self._prep_ms + self._pack_ms
        blocked = self._drain_wait_ms + self._submit_wait_ms
        return AsyncPipelineMetrics(
            audit_ms=self._audit_ms,
            prep_ms=self._prep_ms,
            pack_ms=self._pack_ms,
            tasks_completed=self._tasks_completed,
            drain_wait_ms=self._drain_wait_ms,
            submit_wait_ms=self._submit_wait_ms,
            overlap_saved_ms=max(0.0, total_work - blocked),
        )

    def metrics(self) -> AsyncPipelineMetrics:
        """Return cumulative metrics recorded so far."""
        with self._lock:
            return self._snapshot_metrics_locked()

    def reset_metrics(self) -> None:
        """Reset cumulative timing counters (when idle)."""
        with self._lock:
            self._audit_ms = 0.0
            self._prep_ms = 0.0
            self._pack_ms = 0.0
            self._tasks_completed = 0
            self._drain_wait_ms = 0.0
            self._submit_wait_ms = 0.0

    def close(self, *, cancel_futures: bool = False, _raise_unobserved: bool = True) -> None:
        """Shut down pools cleanly and raise any unobserved background exception."""
        with self._lock:
            abort = bool(cancel_futures or self._failed_event.is_set())
            cancel_path = self._current_cancel_path_if_created_locked() if abort else None
            staged_to_abort: list[_StagedPackTask] = []
            queued_to_cancel: list[Future[Any]] = []
            if abort:
                self._closing = True
                staged_to_abort = list(self._staged_packs.values())
                self._staged_packs.clear()
                queued_to_cancel = [fut for _, fut in self._pool_futures.values()]
            pending_handles = sorted(self._handles.values(), key=lambda h: h.sequence_id)

        if abort:
            _touch_cancel_sentinel(cancel_path)
            for qfut in queued_to_cancel:
                qfut.cancel()
            abort_err = self._get_first_error() or _PipelineAbortedError(
                "AsyncPipelineOverlap closed"
            )
            self._abort_staged_tasks(staged_to_abort, abort_err)
        elif pending_handles:
            # Wait for pending tasks (including staged packs promoted as audits pass) to settle.
            for handle in pending_handles:
                try:
                    _, elapsed_ms = handle.future.result()
                except concurrent.futures.CancelledError as exc:
                    if handle._state.user_cancelled or (
                        handle.future.cancelled() and not self._failed_event.is_set()
                    ):
                        with self._lock:
                            handle._state.user_cancelled = True
                    elif (
                        isinstance(exc, _PipelineAbortedError)
                        or handle.future.cancelled()
                        or handle._state.aborted_by_upstream
                    ):
                        with self._lock:
                            handle._state.aborted_by_upstream = True
                    else:
                        self._record_failure(exc, source_handle=handle)
                except BaseException as exc:
                    self._record_failure(exc, source_handle=handle)
                else:
                    with self._lock:
                        self._account_result_locked(handle, elapsed_ms)

        with self._lock:
            self._closing = True
            leftover_staged = list(self._staged_packs.values())
            self._staged_packs.clear()
            all_handles = list(self._handles.values())
            self._handles.clear()
            self._active_audits.clear()
            self._pool_futures.clear()
            tpool = self._thread_pool
            ppool = self._process_pool
            self._thread_pool = None
            self._process_pool = None
            final_cancel_path = (
                self._current_cancel_path_if_created_locked()
                if (cancel_futures or self._failed_event.is_set())
                else None
            )

        if final_cancel_path is not None:
            _touch_cancel_sentinel(final_cancel_path)

        if leftover_staged:
            abort_err = self._get_first_error() or _PipelineAbortedError(
                "AsyncPipelineOverlap closed"
            )
            self._abort_staged_tasks(leftover_staged, abort_err)

        shutdown_cancel = bool(cancel_futures or self._failed_event.is_set())
        if tpool is not None:
            tpool.shutdown(wait=True, cancel_futures=shutdown_cancel)
        if ppool is not None:
            ppool.close(cancel_futures=shutdown_cancel)
        self._cleanup_cancel_dir()

        err_to_raise: BaseException | None = None
        seen_handles = {h.sequence_id: h for h in pending_handles}
        for h in all_handles:
            seen_handles[h.sequence_id] = h
        with self._lock:
            for handle in sorted(seen_handles.values(), key=lambda h: h.sequence_id):
                if handle.future.done() and not handle.future.cancelled():
                    exc = handle.future.exception()
                    if (
                        exc is not None
                        and not isinstance(exc, _PipelineAbortedError)
                        and not handle._state.error_reported
                        and not handle._state.aborted_by_upstream
                        and not handle._state.user_cancelled
                    ):
                        handle._state.error_reported = True
                        if self._first_error is None:
                            self._first_error = exc
                            self._error_observed = False
                        elif self._first_error is not exc and self._error_observed:
                            self._first_error = exc
                            self._error_observed = False
            if _raise_unobserved:
                if self._first_error is not None and not self._error_observed:
                    err_to_raise = self._first_error
                    self._error_observed = True
                elif self._init_errors and not self._init_error_observed:
                    err_to_raise = self._init_errors[0]
                    self._init_error_observed = True
        if err_to_raise is not None:
            raise err_to_raise

    def __enter__(self) -> AsyncPipelineOverlap:
        self._ensure_executor()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(cancel_futures=exc_type is not None, _raise_unobserved=exc_type is None)


# ---------------------------------------------------------------------------
# Part 1.2: Dynamic Heterogeneous Work-Stealing HybridExecutor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogicalUnit:
    """One atomic work unit (e.g. all interleaved rows belonging to one key or world)."""

    unit_index: int
    group_id: Any
    row_indices: tuple[int, ...]


def partition_logical_units(
    batch_size: int,
    group_ids: Sequence[Any] | np.ndarray | None = None,
) -> tuple[LogicalUnit, ...]:
    """Partition ``0..batch_size-1`` into atomic logical units preserving group appearance order."""
    n_total = _require_strict_int(batch_size, "batch_size", minimum=1)
    if group_ids is None:
        return tuple(LogicalUnit(i, i, (i,)) for i in range(n_total))

    if _is_plain_numpy_ndarray(group_ids) or _is_jax_array(group_ids):
        if group_ids.ndim != 1 or group_ids.shape[0] != n_total:
            raise ConfigError(
                f"group_ids must have shape ({n_total},), got {group_ids.shape}"
            )
        gid_list = np.asarray(group_ids).tolist()
    elif isinstance(group_ids, Sequence) and not isinstance(group_ids, (str, bytes, bytearray)):
        if len(group_ids) != n_total:
            raise ConfigError(f"group_ids length {len(group_ids)} != batch_size {n_total}")
        gid_list = list(group_ids)
    else:
        raise ConfigError(
            f"group_ids must be a 1D sequence/ndarray/jax.Array, got {type(group_ids).__name__}"
        )

    grouped: dict[Any, list[int]] = {}
    for row_i, gid in enumerate(gid_list):
        try:
            grouped.setdefault(gid, []).append(row_i)
        except TypeError as exc:
            raise ConfigError(
                f"group_ids elements must be hashable; got unhashable "
                f"{type(gid).__name__} at index {row_i}"
            ) from exc
    return tuple(
        LogicalUnit(unit_idx, gid, tuple(rows))
        for unit_idx, (gid, rows) in enumerate(grouped.items())
    )


@dataclass(frozen=True)
class HybridBatchResult:
    """Reassembled batch output plus exact per-item provenance and outer wall-clock timings."""

    output: Any
    n_items: int
    n_units: int
    executed_by: tuple[Literal["gpu", "cpu"], ...]
    device_or_core: tuple[int, ...]
    gpu_items: int
    cpu_items: int
    gpu_wall_ms: float
    cpu_wall_ms: float
    total_wall_ms: float
    audit_ms: float
    prep_ms: float
    pack_ms: float
    overlap_saved_ms: float
    worker_cores: tuple[int, ...]
    reserved_cores: tuple[int, ...]
    route_reason: str
    audit_results: tuple[Any, ...] = ()
    pack_results: tuple[Any, ...] = ()


def _gpu_runner_call_mode(fn: Callable[..., Any]) -> Literal["none", "positional", "keyword"]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "none"
    params = list(sig.parameters.values())
    if "device_id" in sig.parameters:
        param = sig.parameters["device_id"]
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            return "positional"
        if param.kind in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return "keyword"
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2 and positional[1].default is inspect.Parameter.empty:
        return "positional"
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return "positional"
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return "keyword"
    return "none"


def _invoke_gpu_runner(fn: Callable[..., Any], chunk_inputs: Any, device_id: int) -> Any:
    mode = _gpu_runner_call_mode(fn)
    if mode == "keyword":
        return fn(chunk_inputs, device_id=device_id)
    if mode == "positional":
        return fn(chunk_inputs, device_id)
    return fn(chunk_inputs)


def _pop_left_units(
    work_deque: deque[int],
    units: tuple[LogicalUnit, ...],
    *,
    chunk_size: int,
    chunk_unit: Literal["units", "rows"],
) -> list[int]:
    taken: list[int] = []
    rows_taken = 0
    while work_deque:
        if taken:
            if chunk_unit == "units" and len(taken) >= chunk_size:
                break
            if chunk_unit == "rows" and rows_taken >= chunk_size:
                break
        u = work_deque.popleft()
        taken.append(u)
        rows_taken += len(units[u].row_indices)
    return taken


def _pop_right_units_guarded(
    work_deque: deque[int],
    units: tuple[LogicalUnit, ...],
    remaining_rows: int,
    *,
    chunk_size: int,
    chunk_unit: Literal["units", "rows"],
    tail_guard: int,
    tail_guard_unit: Literal["units", "rows"],
    apply_tail_guard: bool,
) -> tuple[list[int], int]:
    taken: list[int] = []
    rows_taken = 0
    rem_rows = remaining_rows
    while work_deque:
        if apply_tail_guard:
            rem_measure = len(work_deque) if tail_guard_unit == "units" else rem_rows
            if rem_measure <= tail_guard:
                break
        if taken:
            if chunk_unit == "units" and len(taken) >= chunk_size:
                break
            if chunk_unit == "rows" and rows_taken >= chunk_size:
                break
        candidate = work_deque[-1]
        cand_rows = len(units[candidate].row_indices)
        if apply_tail_guard and tail_guard_unit == "rows" and (rem_rows - cand_rows) < tail_guard:
            break
        u = work_deque.pop()
        taken.append(u)
        rows_taken += cand_rows
        rem_rows -= cand_rows
    return taken, rem_rows


def _validate_external_cpu_pool(cpu_pool: CpuPoolBackend) -> CoreAllocation:
    """Validate an external ``CpuPoolBackend`` and verify its core sets are strictly disjoint."""
    if not isinstance(cpu_pool, CpuPoolBackend):
        raise ConfigError(f"cpu_pool must be a CpuPoolBackend, got {type(cpu_pool).__name__}")
    raw_alloc = cpu_pool.allocation
    if not isinstance(raw_alloc, CoreAllocation):
        raise ConfigError(
            f"cpu_pool.allocation must be a CoreAllocation, got {type(raw_alloc).__name__}"
        )
    verified = CoreAllocation(
        available_cores=tuple(raw_alloc.available_cores),
        reserved_gpu_cores=tuple(raw_alloc.reserved_gpu_cores),
        reserved_async_cores=tuple(raw_alloc.reserved_async_cores),
        worker_cores=tuple(raw_alloc.worker_cores),
    )
    pool_workers = tuple(
        _require_strict_int(c, "cpu_pool.worker_cores element", minimum=0)
        for c in cpu_pool.worker_cores
    )
    if pool_workers != verified.worker_cores:
        raise ConfigError(
            f"External cpu_pool.worker_cores {list(pool_workers)} does not match "
            f"cpu_pool.allocation.worker_cores {list(verified.worker_cores)}"
        )
    live_avail = _process_available_cores()
    live_set = set(live_avail)
    for field_name, ctuple in (
        ("worker_cores", verified.worker_cores),
        ("reserved_gpu_cores", verified.reserved_gpu_cores),
        ("reserved_async_cores", verified.reserved_async_cores),
    ):
        outside = sorted(set(ctuple) - live_set)
        if outside:
            raise ConfigError(
                f"External cpu_pool {field_name} {outside} lie outside process affinity "
                f"{list(live_avail)}"
            )
    return verified


def _extract_pipeline_cores(pipe: AsyncPipelineOverlap) -> tuple[int, ...]:
    """Validate an external ``AsyncPipelineOverlap`` and return its actual pinned CPU cores."""
    if not isinstance(pipe, AsyncPipelineOverlap):
        raise ConfigError(
            f"async_pipeline must be an AsyncPipelineOverlap, got {type(pipe).__name__}"
        )
    cores = tuple(
        _require_strict_int(c, "async_pipeline.cpu_ids element", minimum=0) for c in pipe.cpu_ids
    )
    if len(set(cores)) != len(cores):
        raise ConfigError(f"async_pipeline.cpu_ids contains duplicate cores: {list(cores)}")
    proc_pool = getattr(pipe, "_process_pool", None)
    if proc_pool is not None:
        proc_cores = tuple(
            _require_strict_int(c, "async_pipeline process worker core", minimum=0)
            for c in proc_pool.worker_cores
        )
        if len(set(proc_cores)) != len(proc_cores):
            raise ConfigError(
                f"async_pipeline process pool contains duplicate cores: {list(proc_cores)}"
            )
        if cores and set(proc_cores) != set(cores):
            raise ConfigError(
                f"async_pipeline.cpu_ids {list(cores)} does not match active process pool "
                f"worker_cores {list(proc_cores)}"
            )
        cores = proc_cores
    if cores:
        live_avail = _process_available_cores()
        outside = sorted(set(cores) - set(live_avail))
        if outside:
            raise ConfigError(
                f"External async_pipeline cpu_ids {outside} lie outside process affinity "
                f"{list(live_avail)}"
            )
    return cores


class HybridExecutor:
    """Heterogeneous GPU + pinned multi-CPU executor with dynamic deque work-stealing.

    Supports single-GPU (e.g. 1x L4), multi-GPU (e.g. 4x GH200), CPU-only small-batch routing
    (``cpu_only_below``), complete logical work-unit partitioning across interleaved rows,
    per-chunk local table remapping, ``cpu_tail_guard`` straggler prevention, optional async
    audit/packaging overlap, exact ``0..N-1`` reassembly, and fail-closed error handling.
    """

    def __init__(
        self,
        *,
        gpu_fn: Callable[..., Any] | None = None,
        gpu_devices: Sequence[int] | None = None,
        gpu_runners: Sequence[tuple[int, Callable[..., Any]]] | None = None,
        cpu_fn: Callable[..., Any] | None = None,
        cpu_pool: CpuPoolBackend | None = None,
        n_cpu_workers: int = 0,
        reserved_per_gpu: int = 2,
        reserved_for_async: int = 0,
        cpu_ids: Sequence[int] | None = None,
        async_cpu_ids: Sequence[int] | None = None,
        worker_init: Callable[..., Any] | None = None,
        worker_initargs: tuple[Any, ...] = (),
        async_pipeline: AsyncPipelineOverlap | None = None,
        async_backend: Literal["thread", "process"] = "thread",
        async_max_in_flight: int = 4,
        gpu_chunk_size: int = 64,
        cpu_chunk_size: int = 1,
        chunk_unit: Literal["units", "rows"] = "units",
        cpu_tail_guard: int = 0,
        cpu_tail_guard_unit: Literal["units", "rows"] = "units",
        cpu_only_below: int = 0,
    ) -> None:
        if gpu_fn is not None and gpu_runners is not None:
            raise ConfigError("Pass either gpu_fn or gpu_runners, not both")
        if chunk_unit not in ("units", "rows"):
            raise ConfigError(f"chunk_unit must be 'units' or 'rows', got {chunk_unit!r}")
        if cpu_tail_guard_unit not in ("units", "rows"):
            raise ConfigError(
                f"cpu_tail_guard_unit must be 'units' or 'rows', got {cpu_tail_guard_unit!r}"
            )

        self.gpu_chunk_size = _require_strict_int(gpu_chunk_size, "gpu_chunk_size", minimum=1)
        self.cpu_chunk_size = _require_strict_int(cpu_chunk_size, "cpu_chunk_size", minimum=1)
        self.chunk_unit: Literal["units", "rows"] = chunk_unit
        self.cpu_tail_guard = _require_strict_int(cpu_tail_guard, "cpu_tail_guard", minimum=0)
        self.cpu_tail_guard_unit: Literal["units", "rows"] = cpu_tail_guard_unit
        self.cpu_only_below = _require_strict_int(cpu_only_below, "cpu_only_below", minimum=0)

        runners: list[tuple[int, Callable[..., Any]]] = []
        if gpu_runners is not None:
            seen_devs: set[int] = set()
            for dev_id, fn in gpu_runners:
                dev_int = _require_strict_int(dev_id, "gpu_runners device_id", minimum=0)
                if not callable(fn):
                    raise ConfigError(f"GPU runner for device {dev_int} is not callable")
                if dev_int in seen_devs:
                    raise ConfigError(f"Duplicate GPU device_id {dev_int} in gpu_runners")
                seen_devs.add(dev_int)
                runners.append((dev_int, fn))
        elif gpu_fn is not None:
            if not callable(gpu_fn):
                raise ConfigError("gpu_fn must be callable")
            devs = (0,) if gpu_devices is None else tuple(gpu_devices)
            if not devs:
                raise ConfigError("gpu_devices must be non-empty when gpu_fn is provided")
            seen_devs = set()
            for dev_id in devs:
                dev_int = _require_strict_int(dev_id, "gpu_devices element", minimum=0)
                if dev_int in seen_devs:
                    raise ConfigError(f"Duplicate GPU device_id {dev_int} in gpu_devices")
                seen_devs.add(dev_int)
                runners.append((dev_int, gpu_fn))

        self.gpu_runners: tuple[tuple[int, Callable[..., Any]], ...] = tuple(runners)
        self.n_gpus = len(self.gpu_runners)
        if cpu_fn is not None and not callable(cpu_fn):
            raise ConfigError("cpu_fn must be callable")
        self.cpu_fn = cpu_fn

        res_async = _require_strict_int(reserved_for_async, "reserved_for_async", minimum=0)
        n_cpu_workers = _require_strict_int(n_cpu_workers, "n_cpu_workers", minimum=0)
        if async_pipeline is not None and (async_cpu_ids is not None or res_async > 0):
            raise ConfigError(
                "Pass either async_pipeline or async_cpu_ids/reserved_for_async, not both"
            )
        if cpu_pool is not None and (cpu_ids is not None or n_cpu_workers > 0):
            raise ConfigError("Pass either cpu_pool or cpu_ids/n_cpu_workers, not both")

        ext_async_cores: tuple[int, ...] = (
            _extract_pipeline_cores(async_pipeline) if async_pipeline is not None else ()
        )

        self._owns_cpu_pool = False
        if cpu_pool is not None:
            ext_alloc = _validate_external_cpu_pool(cpu_pool)
            self.cpu_pool: CpuPoolBackend | None = cpu_pool
            if async_pipeline is not None:
                if ext_async_cores:
                    overlap_workers = sorted(set(ext_async_cores) & set(ext_alloc.worker_cores))
                    if overlap_workers:
                        raise ConfigError(
                            f"External async_pipeline cpu_ids {list(ext_async_cores)} overlap "
                            f"external cpu_pool worker_cores {list(ext_alloc.worker_cores)}: "
                            f"{overlap_workers}"
                        )
                    overlap_gpu = sorted(set(ext_async_cores) & set(ext_alloc.reserved_gpu_cores))
                    if overlap_gpu:
                        raise ConfigError(
                            f"External async_pipeline cpu_ids {list(ext_async_cores)} overlap "
                            f"external cpu_pool reserved_gpu_cores "
                            f"{list(ext_alloc.reserved_gpu_cores)}: {overlap_gpu}"
                        )
                    merged_async = tuple(
                        dict.fromkeys(ext_alloc.reserved_async_cores + ext_async_cores)
                    )
                    merged_avail = tuple(
                        sorted(set(ext_alloc.available_cores) | set(merged_async))
                    )
                    self.allocation = CoreAllocation(
                        available_cores=merged_avail,
                        reserved_gpu_cores=ext_alloc.reserved_gpu_cores,
                        reserved_async_cores=merged_async,
                        worker_cores=ext_alloc.worker_cores,
                    )
                else:
                    self.allocation = ext_alloc
            elif async_cpu_ids is not None:
                avail_now = _process_available_cores()
                explicit_async = _validate_explicit_cores(
                    async_cpu_ids, "async_cpu_ids", avail_now
                )
                if res_async > 0 and len(explicit_async) != res_async:
                    raise ConfigError(
                        f"reserved_for_async={res_async} does not match "
                        f"len(async_cpu_ids)={len(explicit_async)}"
                    )
                overlap_workers = sorted(set(explicit_async) & set(ext_alloc.worker_cores))
                if overlap_workers:
                    raise ConfigError(
                        f"async_cpu_ids {list(explicit_async)} overlap external cpu_pool "
                        f"worker_cores {list(ext_alloc.worker_cores)}: {overlap_workers}"
                    )
                overlap_gpu = sorted(set(explicit_async) & set(ext_alloc.reserved_gpu_cores))
                if overlap_gpu:
                    raise ConfigError(
                        f"async_cpu_ids {list(explicit_async)} overlap external cpu_pool "
                        f"reserved_gpu_cores {list(ext_alloc.reserved_gpu_cores)}: {overlap_gpu}"
                    )
                merged_avail = tuple(sorted(set(ext_alloc.available_cores) | set(explicit_async)))
                self.allocation = CoreAllocation(
                    available_cores=merged_avail,
                    reserved_gpu_cores=ext_alloc.reserved_gpu_cores,
                    reserved_async_cores=explicit_async,
                    worker_cores=ext_alloc.worker_cores,
                )
            elif res_async > 0:
                if len(ext_alloc.reserved_async_cores) >= res_async:
                    chosen_async = ext_alloc.reserved_async_cores[:res_async]
                else:
                    taken = (
                        set(ext_alloc.reserved_gpu_cores)
                        | set(ext_alloc.worker_cores)
                        | set(ext_alloc.reserved_async_cores)
                    )
                    unused = [c for c in _process_available_cores() if c not in taken]
                    needed_extra = res_async - len(ext_alloc.reserved_async_cores)
                    if len(unused) < needed_extra:
                        raise ConfigError(
                            f"Cannot reserve {res_async} async cores alongside external cpu_pool "
                            f"(only {len(ext_alloc.reserved_async_cores) + len(unused)} disjoint "
                            "cores available)"
                        )
                    chosen_async = ext_alloc.reserved_async_cores + tuple(unused[:needed_extra])
                merged_avail = tuple(sorted(set(ext_alloc.available_cores) | set(chosen_async)))
                self.allocation = CoreAllocation(
                    available_cores=merged_avail,
                    reserved_gpu_cores=ext_alloc.reserved_gpu_cores,
                    reserved_async_cores=chosen_async,
                    worker_cores=ext_alloc.worker_cores,
                )
            else:
                self.allocation = ext_alloc
        elif n_cpu_workers > 0 or cpu_ids is not None:
            eff_async_ids = ext_async_cores if ext_async_cores else async_cpu_ids
            eff_res_async = len(ext_async_cores) if ext_async_cores else res_async
            self.cpu_pool = CpuPoolBackend(
                n_workers=n_cpu_workers if n_cpu_workers > 0 else None,
                reserved_per_gpu=reserved_per_gpu,
                n_gpus=self.n_gpus,
                reserved_for_async=eff_res_async,
                cpu_ids=cpu_ids,
                async_cpu_ids=eff_async_ids,
                worker_init=worker_init,
                worker_initargs=worker_initargs,
            )
            self.allocation = self.cpu_pool.allocation
            self._owns_cpu_pool = True
        else:
            eff_async_ids = ext_async_cores if ext_async_cores else async_cpu_ids
            eff_res_async = len(ext_async_cores) if ext_async_cores else res_async
            self.cpu_pool = None
            self.allocation = allocate_cpu_cores(
                0,
                reserved_per_gpu=reserved_per_gpu,
                n_gpus=self.n_gpus,
                reserved_for_async=eff_res_async,
                async_cpu_ids=eff_async_ids,
            )

        self._owns_async_pipeline = False
        if async_pipeline is not None:
            if ext_async_cores:
                overlap_w = sorted(set(ext_async_cores) & set(self.allocation.worker_cores))
                if overlap_w:
                    raise ConfigError(
                        f"External async_pipeline cpu_ids {list(ext_async_cores)} overlap "
                        f"worker_cores {list(self.allocation.worker_cores)}: {overlap_w}"
                    )
                overlap_g = sorted(set(ext_async_cores) & set(self.allocation.reserved_gpu_cores))
                if overlap_g:
                    raise ConfigError(
                        f"External async_pipeline cpu_ids {list(ext_async_cores)} overlap "
                        f"reserved_gpu_cores {list(self.allocation.reserved_gpu_cores)}: "
                        f"{overlap_g}"
                    )
            self.async_pipeline: AsyncPipelineOverlap | None = async_pipeline
        elif res_async > 0 or async_cpu_ids is not None:
            async_cores = self.allocation.reserved_async_cores
            if res_async > 0 and len(async_cores) < res_async:
                raise ConfigError(
                    f"Insufficient disjoint cores to reserve reserved_for_async={res_async} "
                    f"(allocated {len(async_cores)})"
                )
            self.async_pipeline = AsyncPipelineOverlap(
                max_workers=len(async_cores),
                max_in_flight=async_max_in_flight,
                backend=async_backend,
                cpu_ids=async_cores,
            )
            self._owns_async_pipeline = True
        else:
            self.async_pipeline = None

        has_gpu = self.n_gpus > 0
        has_cpu = (
            self.cpu_fn is not None and self.cpu_pool is not None and self.cpu_pool.n_workers > 0
        )
        if not has_gpu and not has_cpu:
            raise ConfigError(
                "HybridExecutor requires at least one GPU runner or a configured CPU pool + cpu_fn"
            )

    @property
    def worker_cores(self) -> tuple[int, ...]:
        return self.cpu_pool.worker_cores if self.cpu_pool is not None else ()

    @property
    def reserved_cores(self) -> tuple[int, ...]:
        return self.allocation.reserved_cores

    def start(self) -> HybridExecutor:
        if self.cpu_pool is not None and self.cpu_pool.n_workers > 0:
            self.cpu_pool.start()
        return self

    def close(self, *, cancel_futures: bool = False, _raise_unobserved: bool = True) -> None:
        pipe_err: BaseException | None = None
        if self._owns_async_pipeline and self.async_pipeline is not None:
            try:
                self.async_pipeline.close(
                    cancel_futures=cancel_futures, _raise_unobserved=_raise_unobserved
                )
            except BaseException as exc:
                pipe_err = exc
        if self._owns_cpu_pool and self.cpu_pool is not None:
            self.cpu_pool.close(cancel_futures=cancel_futures)
        if pipe_err is not None:
            raise pipe_err

    def __enter__(self) -> HybridExecutor:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(cancel_futures=exc_type is not None, _raise_unobserved=exc_type is None)

    def execute(
        self,
        inputs: Mapping[str, Any],
        *,
        batch_size: int | None = None,
        group_ids: Sequence[Any] | np.ndarray | None = None,
        key_ids: Sequence[Any] | np.ndarray | None = None,
        table_id_key: str | None = None,
        table_key: str | None = None,
        table_active_mask_key: str | None = None,
        shared_keys: Collection[str] = (),
        per_item_keys: Collection[str] | None = None,
        slice_fn: Callable[[Mapping[str, Any], np.ndarray], Any] | None = None,
        reassemble_fn: Callable[[Sequence[tuple[np.ndarray, Any]], int], Any] | None = None,
        audit_fn: Callable[[Any, Any], Any] | None = None,
        pack_fn: Callable[[Any, Any], Any] | None = None,
        gpu_chunk_size: int | None = None,
        cpu_chunk_size: int | None = None,
        cpu_tail_guard: int | None = None,
        cpu_only_below: int | None = None,
    ) -> HybridBatchResult:
        """Execute a batch across active GPU(s) and pinned CPU workers in parallel."""
        t_outer0 = time.perf_counter()
        if not isinstance(inputs, Mapping):
            raise ConfigError(f"inputs must be a Mapping, got {type(inputs).__name__}")

        eff_gpu_chunk = (
            self.gpu_chunk_size
            if gpu_chunk_size is None
            else _require_strict_int(gpu_chunk_size, "gpu_chunk_size", minimum=1)
        )
        eff_cpu_chunk = (
            self.cpu_chunk_size
            if cpu_chunk_size is None
            else _require_strict_int(cpu_chunk_size, "cpu_chunk_size", minimum=1)
        )
        eff_tail_guard = (
            self.cpu_tail_guard
            if cpu_tail_guard is None
            else _require_strict_int(cpu_tail_guard, "cpu_tail_guard", minimum=0)
        )
        eff_cpu_only_below = (
            self.cpu_only_below
            if cpu_only_below is None
            else _require_strict_int(cpu_only_below, "cpu_only_below", minimum=0)
        )

        shared_set = set(shared_keys)
        per_item_set = set(per_item_keys) if per_item_keys is not None else None
        _validate_key_declarations(
            inputs,
            table_id_key=table_id_key,
            table_key=table_key,
            table_active_mask_key=table_active_mask_key,
            shared_keys=shared_set,
            per_item_keys=per_item_set,
        )
        n_total = _infer_batch_size(
            inputs,
            batch_size=batch_size,
            table_id_key=table_id_key,
            table_key=table_key,
            table_active_mask_key=table_active_mask_key,
            shared_keys=shared_set,
            per_item_keys=per_item_set,
        )
        if n_total <= 0:
            raise ConfigError(f"batch_size must be >= 1, got {n_total}")

        if group_ids is not None and key_ids is not None:
            raise ConfigError("Pass either group_ids or key_ids, not both")
        effective_groups = group_ids if group_ids is not None else key_ids

        _validate_batch_inputs_layout(
            inputs,
            batch_size=n_total,
            table_id_key=table_id_key,
            table_key=table_key,
            table_active_mask_key=table_active_mask_key,
            shared_keys=shared_set,
            per_item_keys=per_item_set,
        )
        units = partition_logical_units(n_total, group_ids=effective_groups)
        n_units = len(units)

        has_gpu = self.n_gpus > 0
        has_cpu = (
            self.cpu_fn is not None
            and self.cpu_pool is not None
            and self.cpu_pool.n_workers > 0
        )

        def _make_chunk(row_idx: np.ndarray) -> tuple[Any, float]:
            tp0 = time.perf_counter()
            if slice_fn is not None:
                sliced = slice_fn(inputs, row_idx)
            else:
                sliced = slice_batch_inputs(
                    inputs,
                    row_idx,
                    batch_size=n_total,
                    table_id_key=table_id_key,
                    table_key=table_key,
                    table_active_mask_key=table_active_mask_key,
                    shared_keys=shared_set,
                    per_item_keys=per_item_set,
                    _validated=True,
                )
            return sliced, (time.perf_counter() - tp0) * 1000.0

        # Snapshot baseline metrics if an AsyncPipelineOverlap is active.
        pipe = self.async_pipeline
        pipe_before = pipe.metrics() if pipe is not None else None
        audit_handles: list[tuple[int, AsyncTaskHandle]] = []
        pack_handles: list[tuple[int, AsyncTaskHandle]] = []
        inline_audit_results: list[tuple[int, Any]] = []
        inline_pack_results: list[tuple[int, Any]] = []
        inline_audit_ms = 0.0
        inline_pack_ms = 0.0
        prep_ms = 0.0

        state_lock = threading.Lock()
        cancel_event = threading.Event()
        first_error: BaseException | None = None
        chunk_outputs: list[tuple[np.ndarray, Any]] = []
        executed_by: list[Literal["gpu", "cpu"] | None] = [None] * n_total
        device_or_core: list[int] = [-1] * n_total
        gpu_items = 0
        cpu_items = 0

        def _record_error(
            exc: BaseException,
            work_deque: deque[int],
            *,
            from_pipe: bool = False,
        ) -> None:
            nonlocal first_error
            with state_lock:
                if first_error is None:
                    first_error = exc
                work_deque.clear()
            cancel_event.set()
            if not from_pipe and pipe is not None and (audit_fn is not None or pack_fn is not None):
                pipe._record_failure(exc, observed=True)

        def _schedule_post(order_key: int, chunk_in: Any, chunk_out: Any) -> None:
            nonlocal inline_audit_ms, inline_pack_ms
            if cancel_event.is_set():
                return
            audit_handle: AsyncTaskHandle | None = None
            if audit_fn is not None:
                if pipe is not None:
                    audit_handle = pipe.submit_audit(audit_fn, chunk_in, chunk_out)
                    with state_lock:
                        audit_handles.append((order_key, audit_handle))
                else:
                    ta0 = time.perf_counter()
                    a_res = audit_fn(chunk_in, chunk_out)
                    dt_a = (time.perf_counter() - ta0) * 1000.0
                    with state_lock:
                        inline_audit_ms += dt_a
                    _enforce_audit_verdict(a_res)
                    with state_lock:
                        inline_audit_results.append((order_key, a_res))
            if pack_fn is not None and not cancel_event.is_set():
                if pipe is not None:
                    if audit_handle is not None:
                        h = pipe.submit_gated_pack(audit_handle, pack_fn, chunk_in, chunk_out)
                    else:
                        h = pipe.submit_pack(pack_fn, chunk_in, chunk_out)
                    with state_lock:
                        pack_handles.append((order_key, h))
                else:
                    tk0 = time.perf_counter()
                    p_res = pack_fn(chunk_in, chunk_out)
                    dt_k = (time.perf_counter() - tk0) * 1000.0
                    with state_lock:
                        inline_pack_ms += dt_k
                        inline_pack_results.append((order_key, p_res))

        def _rows_for_units(unit_ids: Sequence[int]) -> np.ndarray:
            rows: list[int] = []
            for uid in unit_ids:
                rows.extend(units[uid].row_indices)
            return np.asarray(rows, dtype=np.int64)

        # Determine routing mode.
        use_cpu_only = has_cpu and (not has_gpu or n_total <= eff_cpu_only_below)
        use_gpu = has_gpu and not use_cpu_only
        use_cpu = has_cpu and (use_cpu_only or True)

        work_deque: deque[int] = deque(range(n_units))
        remaining_rows = n_total

        # Pre-claim each active GPU coordinator's opening saturated chunk deterministically so
        # fast CPU threads never starve the GPU's first wave or breach cpu_tail_guard on startup.
        initial_gpu_chunks: dict[int, list[int]] = {}
        if use_gpu:
            for dev_id, _ in self.gpu_runners:
                taken = _pop_left_units(
                    work_deque,
                    units,
                    chunk_size=eff_gpu_chunk,
                    chunk_unit=self.chunk_unit,
                )
                remaining_rows -= sum(len(units[u].row_indices) for u in taken)
                initial_gpu_chunks[dev_id] = taken

        gpu_start_ts: float | None = None
        gpu_end_ts: float | None = None
        cpu_wall_ms = 0.0

        def _gpu_worker(dev_id: int, runner_fn: Callable[..., Any]) -> None:
            nonlocal remaining_rows, prep_ms, gpu_items, gpu_start_ts, gpu_end_ts
            pending_units = initial_gpu_chunks.get(dev_id, [])
            if not pending_units:
                return
            t_g0 = time.perf_counter()
            with state_lock:
                if gpu_start_ts is None or t_g0 < gpu_start_ts:
                    gpu_start_ts = t_g0
            try:
                while pending_units and not cancel_event.is_set():
                    row_idx = _rows_for_units(pending_units)
                    chunk_in, dt_prep = _make_chunk(row_idx)
                    with state_lock:
                        prep_ms += dt_prep
                    chunk_out = _invoke_gpu_runner(runner_fn, chunk_in, dev_id)
                    with state_lock:
                        chunk_outputs.append((row_idx, chunk_out))
                        for r in row_idx.tolist():
                            executed_by[r] = "gpu"
                            device_or_core[r] = dev_id
                        gpu_items += len(row_idx)
                    _schedule_post(pending_units[0], chunk_in, chunk_out)

                    if cancel_event.is_set():
                        break
                    with state_lock:
                        pending_units = _pop_left_units(
                            work_deque,
                            units,
                            chunk_size=eff_gpu_chunk,
                            chunk_unit=self.chunk_unit,
                        )
                        remaining_rows -= sum(len(units[u].row_indices) for u in pending_units)
            except BaseException as exc:
                _record_error(exc, work_deque)
            finally:
                t_g1 = time.perf_counter()
                with state_lock:
                    if gpu_end_ts is None or t_g1 > gpu_end_ts:
                        gpu_end_ts = t_g1

        def _cpu_coordinator() -> None:
            nonlocal remaining_rows, prep_ms, cpu_items, cpu_wall_ms
            assert self.cpu_pool is not None and self.cpu_fn is not None
            t_c0 = time.perf_counter()
            did_work = False
            in_flight: dict[Future[Any], tuple[np.ndarray, int, Any]] = {}

            def _steal_more() -> None:
                nonlocal remaining_rows, prep_ms, did_work
                assert self.cpu_pool is not None and self.cpu_fn is not None
                while len(in_flight) < self.cpu_pool.n_workers and not cancel_event.is_set():
                    with state_lock:
                        taken, remaining_rows = _pop_right_units_guarded(
                            work_deque,
                            units,
                            remaining_rows,
                            chunk_size=eff_cpu_chunk,
                            chunk_unit=self.chunk_unit,
                            tail_guard=eff_tail_guard,
                            tail_guard_unit=self.cpu_tail_guard_unit,
                            apply_tail_guard=use_gpu,
                        )
                    if not taken:
                        break
                    row_idx = _rows_for_units(taken)
                    chunk_in, dt_prep = _make_chunk(row_idx)
                    with state_lock:
                        prep_ms += dt_prep
                    did_work = True
                    fut = self.cpu_pool.submit(_execute_cpu_chunk, self.cpu_fn, chunk_in)
                    in_flight[fut] = (row_idx, taken[0], chunk_in)

            try:
                _steal_more()
                while in_flight:
                    if cancel_event.is_set():
                        for f in list(in_flight.keys()):
                            f.cancel()
                        concurrent.futures.wait(list(in_flight.keys()))
                        in_flight.clear()
                        break
                    done, _ = concurrent.futures.wait(
                        list(in_flight.keys()),
                        timeout=0.02,
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        row_idx, order_key, chunk_in = in_flight.pop(fut)
                        chunk_out, core_id, _ = fut.result()
                        with state_lock:
                            chunk_outputs.append((row_idx, chunk_out))
                            for r in row_idx.tolist():
                                executed_by[r] = "cpu"
                                device_or_core[r] = core_id
                            cpu_items += len(row_idx)
                        _schedule_post(order_key, chunk_in, chunk_out)
                    _steal_more()
            except BaseException as exc:
                _record_error(exc, work_deque)
                for f in list(in_flight.keys()):
                    f.cancel()
                if in_flight:
                    concurrent.futures.wait(list(in_flight.keys()))
                    in_flight.clear()
            finally:
                cpu_wall_ms = (time.perf_counter() - t_c0) * 1000.0 if did_work else 0.0

        threads: list[threading.Thread] = []
        if use_gpu:
            for dev_id, runner_fn in self.gpu_runners:
                if initial_gpu_chunks.get(dev_id):
                    t = threading.Thread(
                        target=_gpu_worker,
                        args=(dev_id, runner_fn),
                        name=f"cells-hybrid-gpu-{dev_id}",
                    )
                    threads.append(t)
        if use_cpu:
            t_cpu = threading.Thread(target=_cpu_coordinator, name="cells-hybrid-cpu")
            threads.append(t_cpu)

        pipe_error_cb: Callable[[BaseException], None] | None = None
        if pipe is not None and (audit_fn is not None or pack_fn is not None):
            def _on_pipe_error(exc: BaseException) -> None:
                _record_error(exc, work_deque, from_pipe=True)

            pipe_error_cb = _on_pipe_error
            pipe._add_error_callback(pipe_error_cb)

        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            if pipe is not None and pipe_error_cb is not None:
                pipe._remove_error_callback(pipe_error_cb)

        # Always wait for every audit/pack task submitted by this execute() call so none outlive it.
        pipe_error: BaseException | None = None
        collected_audit: list[tuple[int, Any]] = []
        collected_pack: list[tuple[int, Any]] = []
        if pipe is not None:
            for order_key, handle in sorted(audit_handles, key=lambda pair: pair[0]):
                try:
                    collected_audit.append((order_key, pipe.wait(handle)))
                except BaseException as exc:
                    if pipe_error is None:
                        pipe_error = exc
            for order_key, handle in sorted(pack_handles, key=lambda pair: pair[0]):
                try:
                    collected_pack.append((order_key, pipe.wait(handle)))
                except BaseException as exc:
                    if pipe_error is None:
                        pipe_error = exc
            pipe_after = pipe.metrics()
        else:
            pipe_after = None

        if first_error is not None:
            raise first_error
        if pipe_error is not None:
            raise pipe_error

        if reassemble_fn is not None:
            output = reassemble_fn(chunk_outputs, n_total)
        else:
            output = reassemble_batch_outputs(chunk_outputs, n_total)

        if pipe is not None and pipe_before is not None and pipe_after is not None:
            delta_audit = max(0.0, pipe_after.audit_ms - pipe_before.audit_ms)
            delta_prep = max(0.0, pipe_after.prep_ms - pipe_before.prep_ms)
            delta_pack = max(0.0, pipe_after.pack_ms - pipe_before.pack_ms)
            delta_wait = max(0.0, pipe_after.drain_wait_ms - pipe_before.drain_wait_ms) + max(
                0.0, pipe_after.submit_wait_ms - pipe_before.submit_wait_ms
            )
            audit_ms = inline_audit_ms + delta_audit
            pack_ms = inline_pack_ms + delta_pack
            prep_ms += delta_prep
            overlap_saved_ms = max(0.0, (delta_audit + delta_prep + delta_pack) - delta_wait)
            audit_results = tuple(val for _, val in collected_audit)
            pack_results = tuple(val for _, val in collected_pack)
        else:
            audit_ms = inline_audit_ms
            pack_ms = inline_pack_ms
            overlap_saved_ms = 0.0
            audit_results = tuple(
                val for _, val in sorted(inline_audit_results, key=lambda pair: pair[0])
            )
            pack_results = tuple(
                val for _, val in sorted(inline_pack_results, key=lambda pair: pair[0])
            )

        gpu_wall_ms = (
            max(0.0, (gpu_end_ts - gpu_start_ts) * 1000.0)
            if (gpu_start_ts is not None and gpu_end_ts is not None)
            else 0.0
        )

        if use_cpu_only:
            route_reason = "cpu_only_below" if has_gpu else "cpu_only_no_gpu"
        elif not has_cpu:
            route_reason = "gpu_only_no_cpu_pool"
        elif gpu_items > 0 and cpu_items > 0:
            route_reason = "hybrid_work_stealing"
        elif cpu_items == 0 and eff_tail_guard > 0:
            route_reason = "gpu_only_tail_guarded"
        elif cpu_items == 0:
            route_reason = "gpu_only_saturated_first_wave"
        else:
            route_reason = "cpu_only_work_stealing"

        exec_by_final: tuple[Literal["gpu", "cpu"], ...] = tuple(
            e for e in executed_by if e is not None
        )
        if len(exec_by_final) != n_total:
            raise ConfigError("Internal provenance mismatch: missing executed_by entries")

        total_wall_ms = (time.perf_counter() - t_outer0) * 1000.0
        return HybridBatchResult(
            output=output,
            n_items=n_total,
            n_units=n_units,
            executed_by=exec_by_final,
            device_or_core=tuple(device_or_core),
            gpu_items=gpu_items,
            cpu_items=cpu_items,
            gpu_wall_ms=gpu_wall_ms,
            cpu_wall_ms=cpu_wall_ms,
            total_wall_ms=total_wall_ms,
            audit_ms=audit_ms,
            prep_ms=prep_ms,
            pack_ms=pack_ms,
            overlap_saved_ms=overlap_saved_ms,
            worker_cores=self.worker_cores,
            reserved_cores=self.reserved_cores,
            route_reason=route_reason,
            audit_results=audit_results,
            pack_results=pack_results,
        )


# ---------------------------------------------------------------------------
# Part 2.1: Strict Pre-Launch Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClockValidationResult:
    """Validated clock ratios and batch dimensions ready for device/worker launch."""

    horizon_s: float | None
    n_steps: int | None
    base_substeps: int
    physics_refine: int
    bath_refine: int
    chemistry_refine: int
    exchange_ticks: int
    total_substeps: int
    batch_size: int


def _check_finite_array(arr: np.ndarray, name: str) -> None:
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
        if not np.all(np.isfinite(arr)):
            raise ConfigError(f"Array {name!r} contains non-finite values (NaN or Inf)")


def _check_finite_value(value: Any, name: str) -> None:
    if value is None or isinstance(value, (bool, int, np.bool_, np.integer, str, bytes)):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            for i, elem in enumerate(value.flat):
                _check_finite_value(elem, f"{name}[{i}]")
        else:
            _check_finite_array(value, name)
        return
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ConfigError(f"Input {name!r} contains non-finite value {value!r}")
        return
    if isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ConfigError(f"Input {name!r} contains non-finite complex value {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for i, elem in enumerate(value):
            _check_finite_value(elem, f"{name}[{i}]")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite_value(v, f"{name}[{k!r}]")


def validate_clock_and_batch_inputs(
    *,
    batch_size: int,
    horizon_s: float | None = None,
    n_steps: int | None = None,
    base_substeps: int = 1,
    physics_refine: int = 1,
    bath_refine: int = 1,
    chemistry_refine: int = 1,
    arrays: Mapping[str, tuple[Any, tuple[int | None, ...]]] | None = None,
    policies: Sequence[str] | np.ndarray | None = None,
    allowed_policies: Collection[str] | None = None,
    policy_requirements: Mapping[str, Collection[str]] | None = None,
    provided_inputs: Mapping[str, Any] | None = None,
    table_ids: Sequence[int] | np.ndarray | None = None,
    n_tables: int | None = None,
    table_policy_values: Collection[str] | None = None,
    require_finite: bool = True,
) -> ClockValidationResult:
    """Validate clock commensurability, shapes, policies, finiteness, and table bounds pre-launch.

    Fails closed with :class:`ConfigError` (a ``ValueError`` subclass) before any device call:
    - Clock commensurability: ``(base_substeps * physics_refine) % bath_refine == 0`` with positive
      integer ``exchange_ticks >= 1`` (rejecting e.g. ``base_substeps=4, physics_refine=1,
      bath_refine=8`` where integer division would yield ``0``).
    - Positive finite ``horizon_s`` and/or positive integer ``n_steps``.
    - Exact shapes and finiteness for all declared ``arrays``.
    - Required inputs per active policy mode and ``0 <= table_ids < n_tables``.
    """
    n_batch = _require_strict_int(batch_size, "batch_size", minimum=1)
    if horizon_s is None and n_steps is None:
        raise ConfigError("At least one of horizon_s or n_steps must be specified")
    valid_horizon = (
        _require_finite_float(horizon_s, "horizon_s", strictly_positive=True)
        if horizon_s is not None
        else None
    )
    valid_steps = (
        _require_strict_int(n_steps, "n_steps", minimum=1) if n_steps is not None else None
    )

    b_sub = _require_strict_int(base_substeps, "base_substeps", minimum=1)
    p_ref = _require_strict_int(physics_refine, "physics_refine", minimum=1)
    bath_ref = _require_strict_int(bath_refine, "bath_refine", minimum=1)
    chem_ref = _require_strict_int(chemistry_refine, "chemistry_refine", minimum=1)

    numerator = b_sub * p_ref
    if numerator % bath_ref != 0:
        raise ConfigError(
            f"Incommensurable clocks: (base_substeps={b_sub} * physics_refine={p_ref})="
            f"{numerator} is not divisible by bath_refine={bath_ref}"
        )
    exchange_ticks = numerator // bath_ref
    if exchange_ticks < 1:
        raise ConfigError(
            f"Incommensurable clocks yield non-positive exchange_ticks={exchange_ticks}"
        )

    if arrays is not None:
        for name, (raw_val, expected_shape) in arrays.items():
            if raw_val is None:
                raise ConfigError(f"Required array {name!r} is None")
            arr = np.asarray(raw_val)
            if arr.ndim != len(expected_shape):
                raise ConfigError(
                    f"Array {name!r} has ndim={arr.ndim} (shape {arr.shape}), expected shape "
                    f"{expected_shape}"
                )
            for axis, (actual_dim, exp_dim) in enumerate(
                zip(arr.shape, expected_shape, strict=True)
            ):
                if exp_dim is not None and actual_dim != exp_dim:
                    raise ConfigError(
                        f"Array {name!r} axis {axis} has length {actual_dim}, expected {exp_dim} "
                        f"(full shape {arr.shape} vs {expected_shape})"
                    )
            if require_finite:
                _check_finite_array(arr, name)

    pol_list: list[str] | None = None
    if policies is not None:
        if isinstance(policies, (str, bytes)):
            raise ConfigError("policies must be a sequence of per-item mode strings")
        pol_arr = np.asarray(policies)
        if pol_arr.ndim != 1 or pol_arr.shape[0] != n_batch:
            raise ConfigError(
                f"policies must have shape ({n_batch},), got {pol_arr.shape}"
            )
        pol_list = [str(p) for p in pol_arr.tolist()]
        if allowed_policies is not None:
            allowed_set = set(allowed_policies)
            bad = sorted({p for p in pol_list if p not in allowed_set})
            if bad:
                raise ConfigError(
                    f"Unknown policy modes {bad}; allowed={sorted(allowed_set)}"
                )
        if policy_requirements is not None:
            provided = provided_inputs or {}
            present_policies = sorted(set(pol_list))
            for pol in present_policies:
                for req_key in policy_requirements.get(pol, ()):
                    if req_key not in provided or provided[req_key] is None:
                        raise ConfigError(
                            f"Policy mode {pol!r} requires input {req_key!r}, which is missing"
                        )
                    if require_finite:
                        _check_finite_value(provided[req_key], req_key)

    if provided_inputs is not None and require_finite:
        for k, v in provided_inputs.items():
            _check_finite_value(v, k)

    table_policy_set = set(table_policy_values) if table_policy_values is not None else None
    if table_policy_set is not None and pol_list is not None:
        active_table_mask = np.asarray([p in table_policy_set for p in pol_list], dtype=np.bool_)
    else:
        active_table_mask = np.ones(n_batch, dtype=np.bool_)

    needs_tables = bool(np.any(active_table_mask)) if table_policy_set is not None else (
        table_ids is not None
    )
    if needs_tables:
        if table_ids is None:
            raise ConfigError("Active table-driven policy rows require table_ids")
        tids = _as_int_array_1d(table_ids, "table_ids")
        if len(tids) != n_batch:
            raise ConfigError(f"table_ids length {len(tids)} != batch_size {n_batch}")
        active_tids = tids[active_table_mask]
        if active_tids.size > 0:
            if n_tables is None:
                raise ConfigError("n_tables must be provided when table_ids are active")
            valid_n_tables = _require_strict_int(n_tables, "n_tables", minimum=1)
            min_t = int(active_tids.min())
            max_t = int(active_tids.max())
            if min_t < 0 or max_t >= valid_n_tables:
                raise ConfigError(
                    f"table_ids out of bounds for n_tables={valid_n_tables}: "
                    f"min={min_t}, max={max_t}"
                )
    elif table_ids is not None:
        tids = _as_int_array_1d(table_ids, "table_ids")
        if len(tids) != n_batch:
            raise ConfigError(f"table_ids length {len(tids)} != batch_size {n_batch}")

    step_factor = valid_steps if valid_steps is not None else 1
    total_substeps = step_factor * b_sub * p_ref * chem_ref
    return ClockValidationResult(
        horizon_s=valid_horizon,
        n_steps=valid_steps,
        base_substeps=b_sub,
        physics_refine=p_ref,
        bath_refine=bath_ref,
        chemistry_refine=chem_ref,
        exchange_ticks=exchange_ticks,
        total_substeps=total_substeps,
        batch_size=n_batch,
    )


# ---------------------------------------------------------------------------
# Part 2.2: Complete Compiler-Input Fingerprinting & Seed Provenance Guard
# ---------------------------------------------------------------------------


def _write_len_bytes(hasher: Any, tag: bytes, data: bytes) -> None:
    hasher.update(tag)
    hasher.update(struct.pack("<Q", len(data)))
    hasher.update(data)


def _canonical_ndarray_bytes(arr: np.ndarray) -> tuple[bytes, bytes]:
    """Return canonical little-endian dtype tag and exact raw IEEE-754/integer bytes."""
    dt = arr.dtype
    if dt.byteorder == ">":
        canonical_dt = dt.newbyteorder("<")
        arr_c = np.ascontiguousarray(arr.astype(canonical_dt, copy=False))
    else:
        canonical_dt = dt
        arr_c = np.ascontiguousarray(arr)
    # Normalize native '=' to '<' in dtype label so fingerprints stay portable across hosts.
    dt_label = canonical_dt.str.replace("=", "<").encode("utf-8")
    return dt_label, arr_c.tobytes()


def _hash_canonical(
    hasher: Any,
    value: Any,
    *,
    exclude_paths: frozenset[str],
    exclude_top_keys: frozenset[str],
    path: str = "",
) -> None:
    if value is None:
        hasher.update(b"N;")
        return
    if isinstance(value, bool):
        hasher.update(b"B1;" if value else b"B0;")
        return
    if isinstance(value, np.bool_):
        hasher.update(b"NB1;" if bool(value) else b"NB0;")
        return
    if isinstance(value, int):
        raw = str(value).encode("ascii")
        _write_len_bytes(hasher, b"I", raw)
        return
    if isinstance(value, np.integer):
        arr = np.asarray(value)
        dt_label, raw = _canonical_ndarray_bytes(arr)
        _write_len_bytes(hasher, b"NI", dt_label + b":" + raw)
        return
    if isinstance(value, float):
        # Exact IEEE-754 float64 bit pattern: distinguishes +0.0 vs -0.0 and distinct NaNs.
        hasher.update(b"F")
        hasher.update(struct.pack("<d", value))
        return
    if isinstance(value, np.floating):
        arr = np.asarray(value)
        dt_label, raw = _canonical_ndarray_bytes(arr)
        _write_len_bytes(hasher, b"NF", dt_label + b":" + raw)
        return
    if isinstance(value, complex):
        hasher.update(b"C")
        hasher.update(struct.pack("<dd", value.real, value.imag))
        return
    if isinstance(value, np.complexfloating):
        arr = np.asarray(value)
        dt_label, raw = _canonical_ndarray_bytes(arr)
        _write_len_bytes(hasher, b"NC", dt_label + b":" + raw)
        return
    if isinstance(value, str):
        _write_len_bytes(hasher, b"S", value.encode("utf-8"))
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        _write_len_bytes(hasher, b"Y", bytes(value))
        return
    if isinstance(value, np.ndarray):
        hasher.update(b"A")
        hasher.update(struct.pack("<Q", value.ndim))
        for dim in value.shape:
            hasher.update(struct.pack("<Q", int(dim)))
        if value.dtype.hasobject:
            hasher.update(b"OBJ")
            for elem in value.flat:
                _hash_canonical(
                    hasher,
                    elem,
                    exclude_paths=exclude_paths,
                    exclude_top_keys=exclude_top_keys,
                    path=path,
                )
        else:
            dt_label, raw = _canonical_ndarray_bytes(value)
            _write_len_bytes(hasher, b"DT", dt_label)
            _write_len_bytes(hasher, b"RAW", raw)
        return
    if isinstance(value, Mapping):
        items: list[tuple[str, Any, Any]] = []
        for k, v in value.items():
            if not isinstance(k, (str, int, float, bool, tuple)):
                raise ConfigError(
                    f"Unsupported mapping key type in compiler inputs: {type(k).__name__}"
                )
            k_str = str(k)
            child_path = f"{path}.{k_str}" if path else k_str
            if (not path and k_str in exclude_top_keys) or child_path in exclude_paths:
                continue
            items.append((f"{type(k).__qualname__}:{k_str}", k, v))
        items.sort(key=lambda triple: triple[0])
        hasher.update(b"M")
        hasher.update(struct.pack("<Q", len(items)))
        for _, k, v in items:
            k_str = str(k)
            child_path = f"{path}.{k_str}" if path else k_str
            _hash_canonical(
                hasher,
                k,
                exclude_paths=exclude_paths,
                exclude_top_keys=exclude_top_keys,
                path=child_path,
            )
            _hash_canonical(
                hasher,
                v,
                exclude_paths=exclude_paths,
                exclude_top_keys=exclude_top_keys,
                path=child_path,
            )
        return
    if isinstance(value, (list, tuple)):
        tag = b"L" if isinstance(value, list) else b"T"
        hasher.update(tag)
        hasher.update(struct.pack("<Q", len(value)))
        for elem in value:
            _hash_canonical(
                hasher,
                elem,
                exclude_paths=exclude_paths,
                exclude_top_keys=exclude_top_keys,
                path=path,
            )
        return
    if isinstance(value, (set, frozenset)):
        digests = []
        for elem in value:
            sub = hashlib.sha256()
            _hash_canonical(
                sub,
                elem,
                exclude_paths=exclude_paths,
                exclude_top_keys=exclude_top_keys,
                path=path,
            )
            digests.append(sub.digest())
        digests.sort()
        hasher.update(b"E")
        hasher.update(struct.pack("<Q", len(digests)))
        for d in digests:
            hasher.update(d)
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        type_name = f"{type(value).__module__}.{type(value).__qualname__}".encode("utf-8")
        _write_len_bytes(hasher, b"D", type_name)
        field_map = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        _hash_canonical(
            hasher,
            field_map,
            exclude_paths=exclude_paths,
            exclude_top_keys=exclude_top_keys,
            path=path,
        )
        return
    if hasattr(value, "to_dict") and callable(value.to_dict):
        type_name = f"{type(value).__module__}.{type(value).__qualname__}".encode("utf-8")
        _write_len_bytes(hasher, b"O", type_name)
        _hash_canonical(
            hasher,
            value.to_dict(),
            exclude_paths=exclude_paths,
            exclude_top_keys=exclude_top_keys,
            path=path,
        )
        return

    raise ConfigError(
        f"Unsupported value type {type(value).__name__!r} in compiler inputs at path {path!r}"
    )


def compute_compiler_fingerprint(
    compiler_inputs: Any,
    *,
    exclude_runtime_keys: Collection[str] = (),
) -> str:
    """Compute a deterministic SHA-256 fingerprint over all compiler-entering inputs.

    Hashes scalars, booleans, flags, strings, tables, reactions, and arrays using exact dtype,
    shape, and raw IEEE-754 bytes (distinguishing ``+0.0`` vs ``-0.0`` and distinct NaN bit
    patterns). Top-level keys or dotted paths declared in ``exclude_runtime_keys`` are stripped
    so one compiled executable serves all runtime environment/world configurations.
    """
    exclude_paths = frozenset(str(k) for k in exclude_runtime_keys if "." in str(k))
    exclude_top_keys = frozenset(str(k) for k in exclude_runtime_keys if "." not in str(k))
    hasher = hashlib.sha256()
    hasher.update(b"cells.compiler_fingerprint@1\n")
    _hash_canonical(
        hasher,
        compiler_inputs,
        exclude_paths=exclude_paths,
        exclude_top_keys=exclude_top_keys,
        path="",
    )
    return hasher.hexdigest()


def hash_seed_state(seed_state: Any) -> str:
    """Compute a deterministic IEEE-754-exact SHA-256 hash of a seed state payload."""
    hasher = hashlib.sha256()
    hasher.update(b"cells.seed_state@1\n")
    _hash_canonical(
        hasher,
        seed_state,
        exclude_paths=frozenset(),
        exclude_top_keys=frozenset(),
        path="",
    )
    return hasher.hexdigest()


@dataclass(frozen=True)
class SeedProvenance:
    """Provenance binding an initial-state seed to the model specification that produced it."""

    seed_kind: Literal["stationary_rest", "shared_start"]
    spec_fingerprint: str
    seed_hash: str
    label: str = ""

    def __post_init__(self) -> None:
        if self.seed_kind not in ("stationary_rest", "shared_start"):
            raise ConfigError(
                f"seed_kind must be 'stationary_rest' or 'shared_start', got {self.seed_kind!r}"
            )
        if not isinstance(self.spec_fingerprint, str) or not self.spec_fingerprint.strip():
            raise ConfigError("spec_fingerprint must be a non-empty string")
        if not isinstance(self.seed_hash, str) or not self.seed_hash.strip():
            raise ConfigError("seed_hash must be a non-empty string")
        if not isinstance(self.label, str):
            raise ConfigError("label must be a string")


@dataclass(frozen=True)
class SeedVerificationResult:
    """Explicit audit record returned by :func:`verify_seed_provenance`."""

    accepted: bool
    seed_kind: Literal["stationary_rest", "shared_start"]
    spec_matched: bool
    cross_spec_shared_start: bool
    seed_spec_fingerprint: str
    current_spec_fingerprint: str
    seed_hash: str
    label: str
    reason: str


def verify_seed_provenance(
    seed_provenance: SeedProvenance,
    current_spec_fingerprint: str,
    *,
    allow_shared_start: bool = False,
) -> SeedVerificationResult:
    """Guard against silent reuse of a seed state across mutated model specifications.

    - Refuses a ``stationary_rest`` seed whenever ``spec_fingerprint != current_spec_fingerprint``
      (even when ``allow_shared_start=True``).
    - Allows cross-spec reuse ONLY when ``seed_kind == "shared_start"`` AND
      ``allow_shared_start=True``, recording the intentional cross-spec start explicitly.
    """
    if not isinstance(seed_provenance, SeedProvenance):
        raise ConfigError(
            f"seed_provenance must be a SeedProvenance, got {type(seed_provenance).__name__}"
        )
    if not isinstance(current_spec_fingerprint, str) or not current_spec_fingerprint.strip():
        raise ConfigError("current_spec_fingerprint must be a non-empty string")
    if not isinstance(allow_shared_start, bool):
        raise ConfigError("allow_shared_start must be a boolean")

    matched = seed_provenance.spec_fingerprint == current_spec_fingerprint
    if matched:
        return SeedVerificationResult(
            accepted=True,
            seed_kind=seed_provenance.seed_kind,
            spec_matched=True,
            cross_spec_shared_start=False,
            seed_spec_fingerprint=seed_provenance.spec_fingerprint,
            current_spec_fingerprint=current_spec_fingerprint,
            seed_hash=seed_provenance.seed_hash,
            label=seed_provenance.label,
            reason="spec_fingerprint_matched",
        )

    if seed_provenance.seed_kind == "stationary_rest":
        raise ConfigError(
            f"Refusing stationary_rest seed {seed_provenance.label!r} on mutated model spec: "
            f"seed spec_fingerprint={seed_provenance.spec_fingerprint!r} != "
            f"current_spec_fingerprint={current_spec_fingerprint!r}"
        )

    if not allow_shared_start:
        raise ConfigError(
            f"Refusing cross-spec shared_start seed {seed_provenance.label!r} without explicit "
            f"allow_shared_start=True: seed spec_fingerprint={seed_provenance.spec_fingerprint!r} "
            f"!= current_spec_fingerprint={current_spec_fingerprint!r}"
        )

    return SeedVerificationResult(
        accepted=True,
        seed_kind=seed_provenance.seed_kind,
        spec_matched=False,
        cross_spec_shared_start=True,
        seed_spec_fingerprint=seed_provenance.spec_fingerprint,
        current_spec_fingerprint=current_spec_fingerprint,
        seed_hash=seed_provenance.seed_hash,
        label=seed_provenance.label,
        reason="intentional_cross_spec_shared_start",
    )


# ---------------------------------------------------------------------------
# Part 2.3: study vs quick Audit Separation & Cancelling-Fault Self-Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryAuditInput:
    """Host-side trajectory observables for one trajectory class (e.g. donors/calibration/scored).

    First-law sign convention: ``bath_work = delta_internal_energy + heat``.
    """

    reported_heat: np.ndarray
    reported_bath_work: np.ndarray
    delta_internal_energy: np.ndarray
    reaction_extents: np.ndarray | None = None
    cycle_work_weights: np.ndarray | None = None
    conservation_matrix: np.ndarray | None = None
    delta_species_amounts: np.ndarray | None = None
    external_exchange_amounts: np.ndarray | None = None
    min_reserve_ratio: np.ndarray | None = None


@dataclass(frozen=True)
class AuditCheckResult:
    """Outcome of one individual audit check (``value=None`` when ``status='unmeasured'``)."""

    name: str
    status: Literal["passed", "failed", "unmeasured"]
    value: float | None
    threshold: float | None
    detail: str = ""


@dataclass(frozen=True)
class ClassAuditReport:
    """Audit report for one trajectory class."""

    class_name: str
    mode: Literal["study", "quick"]
    n_trajectories: int
    passed: bool
    checks: Mapping[str, AuditCheckResult]
    max_reported_energy_residual: float | None
    max_bath_work_mismatch: float | None
    max_reconstructed_energy_residual: float | None
    max_conservation_residual: float | None
    min_reserve_ratio: float | None


@dataclass(frozen=True)
class AuditReport:
    """Cross-class trajectory audit report separating ``study`` and ``quick`` rigor."""

    mode: Literal["study", "quick"]
    passed: bool
    expected_classes: tuple[str, ...]
    audited_classes: tuple[str, ...]
    missing_classes: tuple[str, ...]
    class_reports: Mapping[str, ClassAuditReport]
    failed_checks: tuple[str, ...]
    unmeasured_checks: tuple[str, ...]


@dataclass(frozen=True)
class CancellingFaultSelfCheckReport:
    """Verification that independent reconstruction and reserve checks catch planted faults."""

    passed: bool
    baseline_passed: bool
    cancelling_heat_bath_caught: bool
    reserve_violation_caught: bool
    injected_eps: float
    injected_reserve_ratio: float
    cancelling_reported_energy_residual: float | None
    cancelling_bath_mismatch: float | None
    cancelling_reconstructed_energy_residual: float | None
    cancelling_failed_checks: tuple[str, ...]
    reserve_failed_checks: tuple[str, ...]


def _as_real_float_array(arr: Any, name: str) -> np.ndarray:
    if isinstance(arr, (str, bytes, bytearray)) or _is_ambiguous_array_or_sequence(arr):
        raise ConfigError(
            f"{name} must be a real numeric ndarray, jax.Array, list, or tuple, "
            f"got {type(arr).__name__}"
        )
    _reject_nested_bools(arr, name)
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.number) and not np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ConfigError(
            f"{name} must have a real numeric dtype (not bool/complex/object), got {raw.dtype}"
        )
    return np.asarray(raw, dtype=np.float64)


def _as_float_1d(
    arr: Any,
    name: str,
    expected_len: int | None = None,
    *,
    min_len: int = 0,
) -> np.ndarray:
    out = _as_real_float_array(arr, name)
    if out.ndim != 1:
        raise ConfigError(f"{name} must be 1D, got shape {out.shape}")
    if out.shape[0] < min_len:
        raise ConfigError(f"{name} must have length >= {min_len}, got shape {out.shape}")
    if expected_len is not None and out.shape[0] != expected_len:
        raise ConfigError(f"{name} length {out.shape[0]} != expected {expected_len}")
    return out


def _as_float_2d(
    arr: Any,
    name: str,
    expected_rows: int,
    *,
    expected_cols: int | None = None,
    min_cols: int = 1,
) -> np.ndarray:
    out = _as_real_float_array(arr, name)
    if out.ndim != 2 or out.shape[0] != expected_rows or out.shape[1] < min_cols:
        raise ConfigError(
            f"{name} must have shape ({expected_rows}, >={min_cols}), got {out.shape}"
        )
    if expected_cols is not None and out.shape[1] != expected_cols:
        raise ConfigError(
            f"{name} width {out.shape[1]} != expected {expected_cols} (shape {out.shape})"
        )
    return out


def _audit_one_class(
    class_name: str,
    data: TrajectoryAuditInput,
    *,
    mode: Literal["study", "quick"],
    energy_tol: float,
    bath_work_tol: float,
    conservation_tol: float,
    min_reserve_threshold: float,
    reconstruct_bath_work_fn: Callable[[np.ndarray], np.ndarray] | None,
    require_conservation: bool,
    expected_n_trajectories: int | None = None,
) -> ClassAuditReport:
    heat = _as_float_1d(data.reported_heat, f"{class_name}.reported_heat")
    n_traj = int(heat.shape[0])
    if n_traj == 0:
        raise ConfigError(f"Trajectory class {class_name!r} must contain at least 1 trajectory")
    if expected_n_trajectories is not None and n_traj != expected_n_trajectories:
        raise ConfigError(
            f"Trajectory class {class_name!r} has {n_traj} trajectories != expected "
            f"{expected_n_trajectories}"
        )
    bath_work = _as_float_1d(
        data.reported_bath_work, f"{class_name}.reported_bath_work", expected_len=n_traj
    )
    delta_u = _as_float_1d(
        data.delta_internal_energy, f"{class_name}.delta_internal_energy", expected_len=n_traj
    )

    # Pre-validate ALL provided optional arrays strictly before any arithmetic (never broadcast,
    # never silently drop mismatched or partial inputs in either study or quick mode).
    has_extents = data.reaction_extents is not None
    has_weights = data.cycle_work_weights is not None
    has_recon = reconstruct_bath_work_fn is not None or has_weights
    extents_arr: np.ndarray | None = None
    weights_arr: np.ndarray | None = None
    if has_extents:
        extents_arr = _as_float_2d(
            data.reaction_extents,
            f"{class_name}.reaction_extents",
            expected_rows=n_traj,
            min_cols=1,
        )
    if has_weights:
        weights_arr = _as_float_1d(
            data.cycle_work_weights,
            f"{class_name}.cycle_work_weights",
            expected_len=extents_arr.shape[1] if extents_arr is not None else None,
            min_len=1,
        )
    if has_extents and not has_recon:
        raise ConfigError(
            f"Audit for class {class_name!r} received reaction_extents without "
            "cycle_work_weights or reconstruct_bath_work_fn"
        )
    if has_weights and not has_extents:
        raise ConfigError(
            f"Audit for class {class_name!r} received cycle_work_weights without reaction_extents"
        )

    has_c_mat = data.conservation_matrix is not None
    has_d_species = data.delta_species_amounts is not None
    has_ext_exch = data.external_exchange_amounts is not None
    c_mat_arr: np.ndarray | None = None
    d_species_arr: np.ndarray | None = None
    ext_exch_arr: np.ndarray | None = None
    if has_c_mat != has_d_species:
        raise ConfigError(
            f"Audit for class {class_name!r} requires both conservation_matrix and "
            "delta_species_amounts together (received only one)"
        )
    if has_ext_exch and not has_d_species:
        raise ConfigError(
            f"Audit for class {class_name!r} received external_exchange_amounts without "
            "conservation_matrix and delta_species_amounts"
        )
    if has_c_mat and has_d_species:
        raw_c_mat = _as_real_float_array(
            data.conservation_matrix, f"{class_name}.conservation_matrix"
        )
        if raw_c_mat.ndim != 2 or raw_c_mat.shape[0] < 1 or raw_c_mat.shape[1] < 1:
            raise ConfigError(
                f"{class_name}.conservation_matrix must be 2D with non-empty shape (C>=1, S>=1), "
                f"got shape {raw_c_mat.shape}"
            )
        c_mat_arr = raw_c_mat
        d_species_arr = _as_float_2d(
            data.delta_species_amounts,
            f"{class_name}.delta_species_amounts",
            expected_rows=n_traj,
            expected_cols=c_mat_arr.shape[1],
            min_cols=1,
        )
        if has_ext_exch:
            ext_exch_arr = _as_float_2d(
                data.external_exchange_amounts,
                f"{class_name}.external_exchange_amounts",
                expected_rows=n_traj,
                expected_cols=c_mat_arr.shape[1],
                min_cols=1,
            )

    reserves_arr: np.ndarray | None = None
    if data.min_reserve_ratio is not None:
        reserves_arr = _as_float_1d(
            data.min_reserve_ratio, f"{class_name}.min_reserve_ratio", expected_len=n_traj
        )

    checks: dict[str, AuditCheckResult] = {}

    # 1. Reported energy balance: bath_work - (delta_u + heat).
    base_inputs_finite = bool(
        np.all(np.isfinite(heat))
        and np.all(np.isfinite(bath_work))
        and np.all(np.isfinite(delta_u))
    )
    rep_residual_vec = (bath_work - (delta_u + heat)) if base_inputs_finite else None
    if rep_residual_vec is None or not np.all(np.isfinite(rep_residual_vec)):
        max_rep_energy = float("nan")
        checks["reported_energy_balance"] = AuditCheckResult(
            name="reported_energy_balance",
            status="failed",
            value=max_rep_energy,
            threshold=energy_tol,
            detail="Non-finite heat, bath work, or internal energy delta",
        )
    else:
        max_rep_energy = float(np.max(np.abs(rep_residual_vec)))
        checks["reported_energy_balance"] = AuditCheckResult(
            name="reported_energy_balance",
            status="passed" if max_rep_energy <= energy_tol else "failed",
            value=max_rep_energy,
            threshold=energy_tol,
        )

    # 2. Independent boundary-work reconstruction from integrated reaction/cycle extents.
    max_bath_mismatch: float | None = None
    max_recon_energy: float | None = None
    if extents_arr is not None and has_recon:
        extents_finite = bool(np.all(np.isfinite(extents_arr)))
        recon_bath: np.ndarray | None
        if reconstruct_bath_work_fn is not None:
            recon_bath = _as_float_1d(
                reconstruct_bath_work_fn(extents_arr),
                f"{class_name}.reconstructed_bath_work",
                expected_len=n_traj,
            )
            weights_finite = True
        else:
            assert weights_arr is not None
            weights_finite = bool(np.all(np.isfinite(weights_arr)))
            recon_bath = (
                (extents_arr @ weights_arr) if (extents_finite and weights_finite) else None
            )

        recon_finite = bool(recon_bath is not None and np.all(np.isfinite(recon_bath)))
        bath_finite = bool(np.all(np.isfinite(bath_work)))
        mismatch_vec = (
            (bath_work - recon_bath)
            if (extents_finite and weights_finite and bath_finite and recon_finite)
            else None
        )
        if mismatch_vec is None or not np.all(np.isfinite(mismatch_vec)):
            max_bath_mismatch = float("nan")
            checks["independent_bath_work"] = AuditCheckResult(
                name="independent_bath_work",
                status="failed",
                value=max_bath_mismatch,
                threshold=bath_work_tol,
                detail="Non-finite independent bath work reconstruction",
            )
        else:
            max_bath_mismatch = float(np.max(np.abs(mismatch_vec)))
            checks["independent_bath_work"] = AuditCheckResult(
                name="independent_bath_work",
                status="passed" if max_bath_mismatch <= bath_work_tol else "failed",
                value=max_bath_mismatch,
                threshold=bath_work_tol,
            )

        recon_energy_vec = (
            (recon_bath - (delta_u + heat))
            if (extents_finite and weights_finite and base_inputs_finite and recon_finite)
            else None
        )
        if recon_energy_vec is None or not np.all(np.isfinite(recon_energy_vec)):
            max_recon_energy = float("nan")
            checks["reconstructed_energy_balance"] = AuditCheckResult(
                name="reconstructed_energy_balance",
                status="failed",
                value=max_recon_energy,
                threshold=energy_tol,
                detail="Non-finite reconstructed energy balance",
            )
        else:
            max_recon_energy = float(np.max(np.abs(recon_energy_vec)))
            checks["reconstructed_energy_balance"] = AuditCheckResult(
                name="reconstructed_energy_balance",
                status="passed" if max_recon_energy <= energy_tol else "failed",
                value=max_recon_energy,
                threshold=energy_tol,
            )
    else:
        if mode == "study":
            raise ConfigError(
                f"Study audit for class {class_name!r} requires reaction_extents and either "
                "cycle_work_weights or reconstruct_bath_work_fn"
            )
        checks["independent_bath_work"] = AuditCheckResult(
            name="independent_bath_work",
            status="unmeasured",
            value=None,
            threshold=bath_work_tol,
            detail="Omitted in quick mode",
        )
        checks["reconstructed_energy_balance"] = AuditCheckResult(
            name="reconstructed_energy_balance",
            status="unmeasured",
            value=None,
            threshold=energy_tol,
            detail="Omitted in quick mode",
        )

    # 3. Conservation checks (mass / moieties / charge via projection matrix).
    max_conservation: float | None = None
    if c_mat_arr is not None and d_species_arr is not None:
        cons_inputs_finite = bool(
            np.all(np.isfinite(c_mat_arr))
            and np.all(np.isfinite(d_species_arr))
            and (ext_exch_arr is None or np.all(np.isfinite(ext_exch_arr)))
        )
        if not cons_inputs_finite:
            cons_res: np.ndarray | None = None
        else:
            net_change = d_species_arr - ext_exch_arr if ext_exch_arr is not None else d_species_arr
            cons_res = net_change @ c_mat_arr.T
        if cons_res is None or not np.all(np.isfinite(cons_res)):
            max_conservation = float("nan")
            checks["conservation"] = AuditCheckResult(
                name="conservation",
                status="failed",
                value=max_conservation,
                threshold=conservation_tol,
                detail="Non-finite conservation residual",
            )
        else:
            max_conservation = float(np.max(np.abs(cons_res)))
            checks["conservation"] = AuditCheckResult(
                name="conservation",
                status="passed" if max_conservation <= conservation_tol else "failed",
                value=max_conservation,
                threshold=conservation_tol,
            )
    else:
        if mode == "study" and require_conservation:
            raise ConfigError(
                f"Study audit for class {class_name!r} requires conservation_matrix and "
                "delta_species_amounts"
            )
        checks["conservation"] = AuditCheckResult(
            name="conservation",
            status="unmeasured",
            value=None,
            threshold=conservation_tol,
            detail="Omitted in quick mode" if mode == "quick" else "Not configured",
        )

    # 4. Physiological reserve threshold check.
    min_reserve_val: float | None = None
    if reserves_arr is not None:
        if not np.all(np.isfinite(reserves_arr)):
            min_reserve_val = float("nan")
            checks["reserve_threshold"] = AuditCheckResult(
                name="reserve_threshold",
                status="failed",
                value=min_reserve_val,
                threshold=min_reserve_threshold,
                detail="Non-finite reserve ratio",
            )
        else:
            min_reserve_val = float(np.min(reserves_arr))
            reserve_ok = (
                math.isfinite(min_reserve_val)
                and min_reserve_val >= 0.0
                and min_reserve_val >= min_reserve_threshold
            )
            checks["reserve_threshold"] = AuditCheckResult(
                name="reserve_threshold",
                status="passed" if reserve_ok else "failed",
                value=min_reserve_val,
                threshold=min_reserve_threshold,
                detail="Negative reserve ratio" if min_reserve_val < 0.0 else "",
            )
    else:
        if mode == "study":
            raise ConfigError(
                f"Study audit for class {class_name!r} requires min_reserve_ratio"
            )
        checks["reserve_threshold"] = AuditCheckResult(
            name="reserve_threshold",
            status="unmeasured",
            value=None,
            threshold=min_reserve_threshold,
            detail="Omitted in quick mode",
        )

    class_passed = all(c.status != "failed" for c in checks.values()) and (
        not (mode == "study" and require_conservation)
        or all(c.status == "passed" for c in checks.values())
    )
    return ClassAuditReport(
        class_name=class_name,
        mode=mode,
        n_trajectories=n_traj,
        passed=class_passed,
        checks=dict(checks),
        max_reported_energy_residual=max_rep_energy,
        max_bath_work_mismatch=max_bath_mismatch,
        max_reconstructed_energy_residual=max_recon_energy,
        max_conservation_residual=max_conservation,
        min_reserve_ratio=min_reserve_val,
    )


def evaluate_trajectory_audit(
    trajectories_by_class: Mapping[str, TrajectoryAuditInput],
    *,
    mode: Literal["study", "quick"] = "study",
    expected_classes: Sequence[str] | None = None,
    expected_trajectories: int | Mapping[str, int] | None = None,
    energy_tol: float = 1e-9,
    bath_work_tol: float = 1e-9,
    conservation_tol: float = 1e-11,
    min_reserve_threshold: float = 0.8,
    reconstruct_bath_work_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    require_conservation: bool = True,
) -> AuditReport:
    """Evaluate conservation, independent boundary work, and reserve thresholds across classes.

    - ``mode="study"`` refuses missing expected trajectory classes and requires full extents,
      conservation, and reserve checks on every class (including calibration and withheld paths).
    - ``mode="quick"`` marks omitted checks with ``status="unmeasured"`` and ``value=None``
      (never silently ``0.0``).
    """
    if mode not in ("study", "quick"):
        raise ConfigError(f"Audit mode must be 'study' or 'quick', got {mode!r}")
    if not isinstance(trajectories_by_class, Mapping) or not trajectories_by_class:
        raise ConfigError("trajectories_by_class must be a non-empty mapping")

    e_tol = _require_finite_float(energy_tol, "energy_tol", minimum=0.0)
    b_tol = _require_finite_float(bath_work_tol, "bath_work_tol", minimum=0.0)
    c_tol = _require_finite_float(conservation_tol, "conservation_tol", minimum=0.0)
    r_thr = _require_finite_float(min_reserve_threshold, "min_reserve_threshold", minimum=0.0)

    present_classes = {str(k) for k in trajectories_by_class}
    exp_traj_uniform: int | None = None
    exp_traj_by_class: dict[str, int] | None = None
    if expected_trajectories is not None:
        if isinstance(expected_trajectories, Mapping):
            if not expected_trajectories:
                raise ConfigError("expected_trajectories mapping must be non-empty when provided")
            exp_traj_by_class = {
                str(k): _require_strict_int(v, f"expected_trajectories[{k!r}]", minimum=1)
                for k, v in expected_trajectories.items()
            }
            missing_exp_traj = sorted(c for c in exp_traj_by_class if c not in present_classes)
            if missing_exp_traj:
                raise ConfigError(
                    f"expected_trajectories references missing trajectory classes: "
                    f"{missing_exp_traj}"
                )
        else:
            exp_traj_uniform = _require_strict_int(
                expected_trajectories, "expected_trajectories", minimum=1
            )

    if expected_classes is not None:
        if isinstance(expected_classes, (str, bytes)) or not isinstance(
            expected_classes, Collection
        ):
            raise ConfigError(
                "expected_classes must be a non-string sequence or set of class names"
            )
        exp_tuple = tuple(str(c) for c in expected_classes)
    else:
        exp_tuple = ()
    missing = tuple(c for c in exp_tuple if c not in trajectories_by_class)
    if mode == "study" and missing:
        raise ConfigError(
            f"Study audit refused: missing expected trajectory classes {list(missing)}"
        )

    reports: dict[str, ClassAuditReport] = {}
    failed_checks: list[str] = []
    unmeasured_checks: list[str] = []
    for cname, payload in trajectories_by_class.items():
        if not isinstance(payload, TrajectoryAuditInput):
            raise ConfigError(
                f"Class {cname!r} payload must be a TrajectoryAuditInput, "
                f"got {type(payload).__name__}"
            )
        cname_str = str(cname)
        exp_n = (
            exp_traj_by_class.get(cname_str)
            if exp_traj_by_class is not None
            else exp_traj_uniform
        )
        rep = _audit_one_class(
            cname_str,
            payload,
            mode=mode,
            energy_tol=e_tol,
            bath_work_tol=b_tol,
            conservation_tol=c_tol,
            min_reserve_threshold=r_thr,
            reconstruct_bath_work_fn=reconstruct_bath_work_fn,
            require_conservation=require_conservation,
            expected_n_trajectories=exp_n,
        )
        reports[cname_str] = rep
        for chk_name, chk in rep.checks.items():
            if chk.status == "failed":
                failed_checks.append(f"{cname}:{chk_name}")
            elif chk.status == "unmeasured":
                unmeasured_checks.append(f"{cname}:{chk_name}")

    overall_passed = (len(failed_checks) == 0) and (len(missing) == 0)
    return AuditReport(
        mode=mode,
        passed=overall_passed,
        expected_classes=exp_tuple,
        audited_classes=tuple(reports.keys()),
        missing_classes=missing,
        class_reports=dict(reports),
        failed_checks=tuple(failed_checks),
        unmeasured_checks=tuple(unmeasured_checks),
    )


def run_cancelling_fault_self_check(
    baseline_trajectories: Mapping[str, TrajectoryAuditInput],
    *,
    eps: float = 1e-4,
    synthetic_reserve_ratio: float = 0.5,
    energy_tol: float = 1e-9,
    bath_work_tol: float = 1e-9,
    conservation_tol: float = 1e-11,
    min_reserve_threshold: float = 0.8,
    expected_classes: Sequence[str] | None = None,
    reconstruct_bath_work_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    require_conservation: bool = True,
) -> CancellingFaultSelfCheckReport:
    """Verify non-vacuous detection of cancelling ``+eps`` heat/bath faults and reserve dips.

    1. Injects equal ``+eps`` errors into ``reported_heat`` and ``reported_bath_work`` (so naive
       reported energy balance cancels out) and confirms independent reconstruction catches it.
    2. Injects ``synthetic_reserve_ratio < min_reserve_threshold`` (targeting ``calibration`` when
       present) and confirms the reserve check catches it.
    """
    eps_val = _require_finite_float(eps, "eps", strictly_positive=True)
    e_tol = _require_finite_float(energy_tol, "energy_tol", minimum=0.0)
    b_tol = _require_finite_float(bath_work_tol, "bath_work_tol", minimum=0.0)
    r_thr = _require_finite_float(min_reserve_threshold, "min_reserve_threshold", minimum=0.0)
    syn_res = _require_finite_float(
        synthetic_reserve_ratio, "synthetic_reserve_ratio", minimum=0.0
    )
    if eps_val <= max(e_tol, b_tol):
        raise ConfigError(
            f"eps={eps_val} must exceed max(energy_tol={e_tol}, bath_work_tol={b_tol}) "
            "for a non-vacuous cancelling-fault self-check"
        )
    if syn_res >= r_thr:
        raise ConfigError(
            f"synthetic_reserve_ratio={syn_res} must be < min_reserve_threshold={r_thr} "
            "for a non-vacuous reserve violation self-check"
        )

    baseline = evaluate_trajectory_audit(
        baseline_trajectories,
        mode="study",
        expected_classes=expected_classes,
        energy_tol=e_tol,
        bath_work_tol=b_tol,
        conservation_tol=conservation_tol,
        min_reserve_threshold=r_thr,
        reconstruct_bath_work_fn=reconstruct_bath_work_fn,
        require_conservation=require_conservation,
    )

    class_names = list(baseline_trajectories.keys())
    target_a = class_names[0]
    orig_a = baseline_trajectories[target_a]
    planted_a = dict(baseline_trajectories)
    planted_a[target_a] = dataclasses.replace(
        orig_a,
        reported_heat=np.asarray(orig_a.reported_heat, dtype=np.float64) + eps_val,
        reported_bath_work=np.asarray(orig_a.reported_bath_work, dtype=np.float64) + eps_val,
    )
    report_a = evaluate_trajectory_audit(
        planted_a,
        mode="study",
        expected_classes=expected_classes,
        energy_tol=e_tol,
        bath_work_tol=b_tol,
        conservation_tol=conservation_tol,
        min_reserve_threshold=r_thr,
        reconstruct_bath_work_fn=reconstruct_bath_work_fn,
        require_conservation=require_conservation,
    )
    rep_a_cls = report_a.class_reports[target_a]
    cancelling_caught = (
        not report_a.passed
        and rep_a_cls.checks["reported_energy_balance"].status == "passed"
        and rep_a_cls.checks["independent_bath_work"].status == "failed"
        and rep_a_cls.checks["reconstructed_energy_balance"].status == "failed"
    )

    target_b = "calibration" if "calibration" in baseline_trajectories else class_names[0]
    orig_b = baseline_trajectories[target_b]
    assert orig_b.min_reserve_ratio is not None
    mutated_reserves = np.asarray(orig_b.min_reserve_ratio, dtype=np.float64).copy()
    mutated_reserves[0] = syn_res
    planted_b = dict(baseline_trajectories)
    planted_b[target_b] = dataclasses.replace(orig_b, min_reserve_ratio=mutated_reserves)
    report_b = evaluate_trajectory_audit(
        planted_b,
        mode="study",
        expected_classes=expected_classes,
        energy_tol=e_tol,
        bath_work_tol=b_tol,
        conservation_tol=conservation_tol,
        min_reserve_threshold=r_thr,
        reconstruct_bath_work_fn=reconstruct_bath_work_fn,
        require_conservation=require_conservation,
    )
    reserve_caught = (
        not report_b.passed
        and f"{target_b}:reserve_threshold" in report_b.failed_checks
    )

    return CancellingFaultSelfCheckReport(
        passed=bool(baseline.passed and cancelling_caught and reserve_caught),
        baseline_passed=baseline.passed,
        cancelling_heat_bath_caught=cancelling_caught,
        reserve_violation_caught=reserve_caught,
        injected_eps=eps_val,
        injected_reserve_ratio=syn_res,
        cancelling_reported_energy_residual=rep_a_cls.max_reported_energy_residual,
        cancelling_bath_mismatch=rep_a_cls.max_bath_work_mismatch,
        cancelling_reconstructed_energy_residual=rep_a_cls.max_reconstructed_energy_residual,
        cancelling_failed_checks=report_a.failed_checks,
        reserve_failed_checks=report_b.failed_checks,
    )


# ---------------------------------------------------------------------------
# Part 2.4: Honest Matched Full-Horizon Benchmarking & GPU Exclusivity Probe
# ---------------------------------------------------------------------------


def current_peak_rss_mib() -> float:
    """Return the current process peak resident set size in MiB."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


@dataclass(frozen=True)
class GpuProcessInfo:
    """One active GPU compute process reported by ``nvidia-smi``."""

    gpu_index: int
    gpu_uuid: str
    pid: int
    process_name: str
    used_memory_mib: float | None


@dataclass(frozen=True)
class GpuDeviceProbe:
    """Instantaneous telemetry for one GPU device from ``nvidia-smi``."""

    index: int
    uuid: str
    name: str
    utilization_gpu_pct: float | None
    memory_used_mib: float | None
    memory_total_mib: float | None


@dataclass(frozen=True)
class GpuExclusivityReport:
    """Structured GPU exclusivity and contention report."""

    nvidia_smi_available: bool
    devices: tuple[GpuDeviceProbe, ...]
    compute_processes: tuple[GpuProcessInfo, ...]
    other_processes: tuple[GpuProcessInfo, ...]
    current_pid: int
    exclusive: bool
    reason: str


def _parse_optional_float(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned or cleaned.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"):
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def probe_gpu_exclusivity(
    device_indices: Sequence[int] | None = None,
    *,
    max_unattributed_util_pct: float = 5.0,
    timeout_s: float = 5.0,
    _run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> GpuExclusivityReport:
    """Query ``nvidia-smi`` cleanly to report GPU compute processes, utilization, and exclusivity.

    Handles CPU-only hosts (missing ``nvidia-smi``) without raising.
    """
    _require_finite_float(max_unattributed_util_pct, "max_unattributed_util_pct", minimum=0.0)
    _require_finite_float(timeout_s, "timeout_s", strictly_positive=True)
    selected_indices: set[int] | None = None
    if device_indices is not None:
        selected_indices = {
            _require_strict_int(i, "device_indices element", minimum=0) for i in device_indices
        }

    current_pid = os.getpid()
    runner = _run_cmd if _run_cmd is not None else subprocess.run

    if _run_cmd is None and shutil.which("nvidia-smi") is None:
        return GpuExclusivityReport(
            nvidia_smi_available=False,
            devices=(),
            compute_processes=(),
            other_processes=(),
            current_pid=current_pid,
            exclusive=False,
            reason="nvidia_smi_not_found",
        )

    gpu_cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    apps_cmd = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]

    try:
        res_gpu = runner(gpu_cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        res_apps = runner(apps_cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        return GpuExclusivityReport(
            nvidia_smi_available=False,
            devices=(),
            compute_processes=(),
            other_processes=(),
            current_pid=current_pid,
            exclusive=False,
            reason=f"nvidia_smi_error:{type(exc).__name__}",
        )

    if res_gpu.returncode != 0 or res_apps.returncode != 0:
        return GpuExclusivityReport(
            nvidia_smi_available=False,
            devices=(),
            compute_processes=(),
            other_processes=(),
            current_pid=current_pid,
            exclusive=False,
            reason=f"nvidia_smi_exit:{res_gpu.returncode}/{res_apps.returncode}",
        )

    devices: list[GpuDeviceProbe] = []
    uuid_to_idx: dict[str, int] = {}
    for line in res_gpu.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        uuid = parts[1]
        uuid_to_idx[uuid] = idx
        if selected_indices is not None and idx not in selected_indices:
            continue
        devices.append(
            GpuDeviceProbe(
                index=idx,
                uuid=uuid,
                name=parts[2],
                utilization_gpu_pct=_parse_optional_float(parts[3]),
                memory_used_mib=_parse_optional_float(parts[4]),
                memory_total_mib=_parse_optional_float(parts[5]),
            )
        )

    selected_uuids = {d.uuid for d in devices}
    processes: list[GpuProcessInfo] = []
    for line in res_apps.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 4:
            continue
        uuid = parts[0]
        if uuid not in selected_uuids:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        processes.append(
            GpuProcessInfo(
                gpu_index=uuid_to_idx.get(uuid, -1),
                gpu_uuid=uuid,
                pid=pid,
                process_name=parts[2],
                used_memory_mib=_parse_optional_float(parts[3]),
            )
        )

    other_procs = tuple(p for p in processes if p.pid != current_pid)
    if not devices:
        return GpuExclusivityReport(
            nvidia_smi_available=True,
            devices=(),
            compute_processes=tuple(processes),
            other_processes=other_procs,
            current_pid=current_pid,
            exclusive=False,
            reason="no_matching_gpu_devices",
        )
    if selected_indices is not None and {d.index for d in devices} != selected_indices:
        return GpuExclusivityReport(
            nvidia_smi_available=True,
            devices=tuple(devices),
            compute_processes=tuple(processes),
            other_processes=other_procs,
            current_pid=current_pid,
            exclusive=False,
            reason="missing_selected_gpu_device",
        )
    if other_procs:
        return GpuExclusivityReport(
            nvidia_smi_available=True,
            devices=tuple(devices),
            compute_processes=tuple(processes),
            other_processes=other_procs,
            current_pid=current_pid,
            exclusive=False,
            reason=f"contended_by_{len(other_procs)}_other_processes",
        )

    own_uuids = {p.gpu_uuid for p in processes if p.pid == current_pid}
    for dev in devices:
        if (
            dev.uuid not in own_uuids
            and dev.utilization_gpu_pct is not None
            and dev.utilization_gpu_pct > max_unattributed_util_pct
        ):
            return GpuExclusivityReport(
                nvidia_smi_available=True,
                devices=tuple(devices),
                compute_processes=tuple(processes),
                other_processes=other_procs,
                current_pid=current_pid,
                exclusive=False,
                reason=f"unattributed_gpu_utilization_{dev.utilization_gpu_pct:.1f}pct",
            )

    return GpuExclusivityReport(
        nvidia_smi_available=True,
        devices=tuple(devices),
        compute_processes=tuple(processes),
        other_processes=(),
        current_pid=current_pid,
        exclusive=True,
        reason="exclusive",
    )


@dataclass(frozen=True)
class BenchmarkBreakdown:
    """Validated immutable full-horizon benchmark breakdown (refuses extrapolated timings)."""

    horizon_s: float
    batch_size: int
    cold_compile_ms: float
    warm_compile_ms: float
    prep_ms: float
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    audit_ms: float
    total_wall_ms: float
    peak_rss_mib: float
    exclusivity_verified: bool
    active_gpu_processes: int
    is_extrapolated: bool = False
    label: str = ""

    def validate_for_report(
        self,
        *,
        require_exclusivity: bool = True,
        allow_overlapped_stages: bool = True,
        timing_slack_ms: float = 0.05,
    ) -> BenchmarkBreakdown:
        """Fail closed with :class:`ConfigError` on extrapolated, non-finite, or bad timings."""
        if not isinstance(self.is_extrapolated, bool):
            raise ConfigError("is_extrapolated must be a boolean")
        if self.is_extrapolated:
            raise ConfigError(
                "Extrapolated benchmark timings (is_extrapolated=True) are refused for reports; "
                "measure the matched full horizon directly"
            )
        if not isinstance(self.exclusivity_verified, bool):
            raise ConfigError("exclusivity_verified must be a boolean")

        _require_finite_float(self.horizon_s, "horizon_s", strictly_positive=True)
        _require_strict_int(self.batch_size, "batch_size", minimum=1)
        n_procs = _require_strict_int(
            self.active_gpu_processes, "active_gpu_processes", minimum=0
        )
        slack = _require_finite_float(timing_slack_ms, "timing_slack_ms", minimum=0.0)

        for field_name in (
            "cold_compile_ms",
            "warm_compile_ms",
            "prep_ms",
            "h2d_ms",
            "kernel_ms",
            "d2h_ms",
            "audit_ms",
            "total_wall_ms",
            "peak_rss_mib",
        ):
            _require_finite_float(getattr(self, field_name), field_name, minimum=0.0)

        if self.total_wall_ms <= 0.0:
            raise ConfigError(
                f"total_wall_ms must be strictly positive for a measured run, "
                f"got {self.total_wall_ms}"
            )

        for stage_name in ("prep_ms", "h2d_ms", "kernel_ms", "d2h_ms", "audit_ms"):
            stage_val = float(getattr(self, stage_name))
            if self.total_wall_ms + slack < stage_val:
                raise ConfigError(
                    f"Inconsistent benchmark breakdown: total_wall_ms={self.total_wall_ms:.3f} < "
                    f"{stage_name}={stage_val:.3f} (slack={slack:.3f} ms)"
                )

        if not allow_overlapped_stages:
            serial_sum = (
                self.prep_ms + self.h2d_ms + self.kernel_ms + self.d2h_ms + self.audit_ms
            )
            if self.total_wall_ms + slack < serial_sum:
                raise ConfigError(
                    f"Inconsistent non-overlapped benchmark breakdown: "
                    f"total_wall_ms={self.total_wall_ms:.3f} < stage_sum={serial_sum:.3f}"
                )

        if require_exclusivity and not self.exclusivity_verified:
            raise ConfigError(
                "Publication benchmark requires verified GPU exclusivity "
                "(exclusivity_verified=True)"
            )
        if self.exclusivity_verified and n_procs > 1:
            raise ConfigError(
                f"Contradictory benchmark record: exclusivity_verified=True with "
                f"active_gpu_processes={n_procs}"
            )
        return self

    @property
    def throughput_items_per_s(self) -> float:
        return (self.batch_size * 1000.0 / self.total_wall_ms) if self.total_wall_ms > 0.0 else 0.0

    @property
    def sim_seconds_per_wall_second(self) -> float:
        return (
            (self.batch_size * self.horizon_s * 1000.0 / self.total_wall_ms)
            if self.total_wall_ms > 0.0
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
