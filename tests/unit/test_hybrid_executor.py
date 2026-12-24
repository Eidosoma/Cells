"""Unit tests for generic heterogeneous CPU+GPU execution and cross-project runtime contracts.

Covers:
1. Core allocation, CUDA/JAX-safe ``spawn`` CPU worker pool, 1-to-1 ``sched_setaffinity``,
   reserved GPU and async cores, ``nice == 0``, single-threaded BLAS/OpenMP, and ``worker_init``.
2. Local table remapping (``0..K_sub-1``) and batch slicing with pre-dispatch bounds/shape guards.
3. Simultaneous GPU + pinned multi-CPU deque work-stealing across interleaved multi-key batches,
   multi-GPU dispatch, exact ``0..N-1`` order reassembly, floating-point parity, and zero discrete
   event diffs (including real JAX/CUDA L4 execution when a GPU is available).
4. ``cpu_only_below`` small-batch routing and ``cpu_tail_guard`` straggler prevention.
5. Fail-closed propagation of GPU, CPU worker, and async pipeline exceptions with zero deadlocks.
6. ``AsyncPipelineOverlap`` concurrent audit/prep/pack execution, backpressure, and fail-closed
   draining.
7. Cross-project contracts: ``validate_clock_and_batch_inputs``, ``compute_compiler_fingerprint`` +
   ``SeedProvenance`` / ``verify_seed_provenance``, ``study`` vs ``quick`` trajectory audits +
   ``run_cancelling_fault_self_check``, and ``BenchmarkBreakdown`` + ``probe_gpu_exclusivity``.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Sequence
from concurrent.futures.thread import BrokenThreadPool
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from cells.definitions.specs import ConfigError
from cells.execution.hybrid import (
    AsyncPipelineOverlap,
    BenchmarkBreakdown,
    CpuPoolBackend,
    HybridExecutor,
    SeedProvenance,
    TrajectoryAuditInput,
    allocate_cpu_cores,
    compute_compiler_fingerprint,
    current_peak_rss_mib,
    evaluate_trajectory_audit,
    get_worker_core,
    get_worker_state,
    hash_seed_state,
    partition_logical_units,
    probe_gpu_exclusivity,
    reassemble_batch_outputs,
    remap_local_tables,
    run_cancelling_fault_self_check,
    select_cpu_ids,
    slice_batch_inputs,
    validate_clock_and_batch_inputs,
    verify_seed_provenance,
)

# ---------------------------------------------------------------------------
# Top-level picklable worker functions for CUDA/JAX-safe "spawn" tests
# ---------------------------------------------------------------------------


def _sample_worker_init(scale: float) -> tuple[float, int | None]:
    return (float(scale), get_worker_core())


def _read_worker_init_state(_: int) -> tuple[Any, int | None, int]:
    return (get_worker_state(), get_worker_core(), os.getpid())


def _toy_physics_numpy(batch: dict[str, Any]) -> dict[str, Any]:
    """Deterministic project-agnostic coupled readout + discrete threshold-crossing kernel."""
    x0 = np.asarray(batch["x0"], dtype=np.float64)
    rate = np.asarray(batch["rate"], dtype=np.float64)
    tids = np.asarray(batch["table_ids"], dtype=np.int64)
    tables = np.asarray(batch["tables"], dtype=np.float64)
    steps = int(batch["steps"])
    dt = float(batch["dt"])

    # Verify strict local table sharding contract on every chunk.
    assert tids.ndim == 1 and len(tids) == len(x0)
    assert tables.ndim == 2 and int(tids.min()) >= 0 and int(tids.max()) < tables.shape[0]
    if batch.get("expect_sharded_below") is not None:
        assert tables.shape[0] < int(batch["expect_sharded_below"])

    delay_s = float(batch.get("cpu_delay_s", 0.0))
    if delay_s > 0.0:
        time.sleep(delay_s)

    n = x0.shape[0]
    state = x0.copy()
    events = np.zeros(n, dtype=np.int64)
    event_logs: list[np.ndarray] = [[] for _ in range(n)]  # type: ignore[list-item]
    drive = tables[tids]  # (n, K_cols)
    n_cols = drive.shape[1]

    for s in range(steps):
        col = s % n_cols
        forcing = drive[:, col : col + 1]
        prev = state[:, 0].copy()
        state = state + dt * (-rate[:, None] * state + forcing)
        crossed = (prev < 1.0) & (state[:, 0] >= 1.0)
        events += crossed.astype(np.int64)
        for idx in np.flatnonzero(crossed).tolist():
            event_logs[idx].append(s)  # type: ignore[attr-defined]

    readout = np.sum(state * state, axis=1)
    return {
        "state": state,
        "readout": readout,
        "events": events,
        "event_log": [np.asarray(log, dtype=np.int64) for log in event_logs],
    }


def _slow_cpu_unit_fn(batch: dict[str, Any]) -> np.ndarray:
    time.sleep(float(batch.get("cpu_delay_s", 0.08)))
    return np.asarray(batch["x"], dtype=np.float64) * 2.0 + 1.0


def _failing_cpu_fn(batch: dict[str, Any]) -> np.ndarray:
    vals = np.asarray(batch["x"], dtype=np.float64)
    if np.any(vals < 0.0):
        raise ValueError("planted_cpu_worker_failure")
    time.sleep(0.01)
    return vals * 3.0


def _async_process_audit(x: float) -> float:
    time.sleep(0.03)
    return x * 10.0


def _async_process_fail(_: int) -> None:
    raise RuntimeError("planted_async_process_failure")


@pytest.fixture(scope="module")
def shared_cpu_pool() -> CpuPoolBackend:
    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(8))
    if len(avail) < 3:
        res_gpu = 0
        n_workers = 1
    else:
        res_gpu = 2
        n_workers = min(4, len(avail) - res_gpu)
    pool = CpuPoolBackend(n_workers=n_workers, reserved_per_gpu=res_gpu, n_gpus=1)
    pool.start()
    yield pool
    pool.close()


# ---------------------------------------------------------------------------
# 1. Core Allocation & Spawned CPU Worker Pool
# ---------------------------------------------------------------------------


def test_core_allocation_partitioning_and_refusals() -> None:
    alloc = allocate_cpu_cores(
        8,
        reserved_per_gpu=2,
        n_gpus=4,
        reserved_for_async=2,
        available_cores=list(range(32)),
        strict_affinity=True,
    )
    assert alloc.reserved_gpu_cores == tuple(range(0, 8))
    assert alloc.reserved_async_cores == (8, 9)
    assert alloc.worker_cores == tuple(range(10, 18))
    assert alloc.reserved_cores == tuple(range(0, 10))
    assert not (set(alloc.worker_cores) & set(alloc.reserved_cores))

    assert select_cpu_ids(
        4, reserved_per_gpu=2, n_gpus=1, available_cores=list(range(12))
    ) == (2, 3, 4, 5)

    # Explicit cpu_ids + async_cpu_ids validated strictly against affinity.
    explicit = allocate_cpu_cores(
        cpu_ids=[6, 7],
        async_cpu_ids=[4, 5],
        reserved_per_gpu=2,
        n_gpus=1,
        available_cores=list(range(10)),
        strict_affinity=True,
    )
    assert explicit.worker_cores == (6, 7)
    assert explicit.reserved_async_cores == (4, 5)
    assert explicit.reserved_gpu_cores == (0, 1)

    with pytest.raises(ConfigError, match="outside process affinity"):
        allocate_cpu_cores(cpu_ids=[0, 99], available_cores=[0, 1, 2, 3])
    with pytest.raises(ConfigError, match="distinct"):
        allocate_cpu_cores(cpu_ids=[1, 1], available_cores=[0, 1, 2, 3])
    with pytest.raises(ConfigError, match="overlap"):
        allocate_cpu_cores(cpu_ids=[2, 3], async_cpu_ids=[3], available_cores=[0, 1, 2, 3, 4])
    with pytest.raises(ConfigError, match="Insufficient"):
        allocate_cpu_cores(
            4,
            reserved_per_gpu=2,
            n_gpus=1,
            reserved_for_async=1,
            available_cores=[0, 1, 2, 3],
            strict_affinity=True,
        )

    # Finding 1 regression: reserved GPU/async cores are NEVER over-subscribed into worker_cores.
    with pytest.raises(ConfigError, match="Insufficient"):
        allocate_cpu_cores(
            n_workers=None,
            reserved_per_gpu=2,
            n_gpus=2,
            available_cores=[0, 1, 2, 3],
            strict_affinity=True,
        )
    with pytest.raises(ConfigError, match="Insufficient"):
        allocate_cpu_cores(
            n_workers=None,
            reserved_per_gpu=1,
            n_gpus=1,
            reserved_for_async=3,
            available_cores=[0, 1, 2, 3],
            strict_affinity=True,
        )
    zero_ok = allocate_cpu_cores(
        n_workers=None,
        reserved_per_gpu=2,
        n_gpus=2,
        available_cores=[0, 1, 2, 3],
        strict_affinity=True,
        allow_zero_workers=True,
    )
    assert zero_ok.worker_cores == ()
    assert zero_ok.reserved_gpu_cores == (0, 1, 2, 3)

    non_strict_gpu = allocate_cpu_cores(
        n_workers=2,
        reserved_per_gpu=2,
        n_gpus=2,
        available_cores=[0, 1, 2, 3],
        strict_affinity=False,
    )
    assert non_strict_gpu.worker_cores == ()
    assert set(non_strict_gpu.worker_cores).isdisjoint(non_strict_gpu.reserved_gpu_cores)

    non_strict_async = allocate_cpu_cores(
        n_workers=None,
        reserved_per_gpu=1,
        n_gpus=1,
        reserved_for_async=3,
        available_cores=[0, 1, 2, 3],
        strict_affinity=False,
    )
    assert non_strict_async.worker_cores == ()
    assert set(non_strict_async.worker_cores).isdisjoint(non_strict_async.reserved_async_cores)


def _assert_worker_probe_health(rep: Any) -> None:
    parent_nice = int(os.nice(0)) if hasattr(os, "nice") else 0
    assert rep.all_distinct_pids is True
    assert rep.all_pinned_one_to_one is True
    assert rep.all_single_thread_blas is True
    assert all(w.nice == parent_nice for w in rep.workers)
    if parent_nice == 0:
        assert rep.all_nice_zero is True
        assert rep.healthy is True
    else:
        assert rep.all_nice_zero is False
        assert rep.healthy is False


def test_cpu_pool_spawn_pinning_nice_blas_worker_init_and_clean_teardown() -> None:
    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(8))
    if len(avail) < 3:
        res_gpu = 0
        res_async = 0
        n_workers = 1
    elif len(avail) < 6:
        res_gpu = 2
        res_async = 0
        n_workers = len(avail) - 2
    else:
        res_gpu = 2
        res_async = 2
        n_workers = min(3, len(avail) - 4)

    with CpuPoolBackend(
        n_workers=n_workers,
        reserved_per_gpu=res_gpu,
        n_gpus=1,
        reserved_for_async=res_async,
        worker_init=_sample_worker_init,
        worker_initargs=(7.5,),
    ) as pool:
        # Probe twice to verify barrier reusability across multiple health checks.
        rep1 = pool.probe_workers()
        rep2 = pool.probe_workers()

        for rep in (rep1, rep2):
            _assert_worker_probe_health(rep)
            assert len(rep.workers) == n_workers
            assert sorted(w.core for w in rep.workers) == sorted(pool.worker_cores)
            assert set(rep.worker_cores).isdisjoint(rep.reserved_gpu_cores)
            assert set(rep.worker_cores).isdisjoint(rep.reserved_async_cores)
            assert set(rep.reserved_gpu_cores).isdisjoint(rep.reserved_async_cores)
            for w in rep.workers:
                assert w.pid != os.getpid()
                assert w.openblas_threads == "1"
                assert w.omp_threads == "1"
                assert w.mkl_threads == "1"
                assert w.numexpr_threads == "1"
                assert w.dont_write_bytecode is True
                if hasattr(os, "sched_getaffinity"):
                    assert w.affinity == (w.core,)

        # Verify worker_init ran once per spawned worker with its pinned core.
        init_states = pool.map_tasks(_read_worker_init_state, list(range(n_workers * 2)))
        for state, core, pid in init_states:
            assert state == (7.5, core)
            assert core in pool.worker_cores
            assert pid != os.getpid()

        worker_pids = {w.pid for w in rep1.workers}

    # Idempotent close & zero lingering worker processes.
    pool.close()
    for pid in worker_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


# ---------------------------------------------------------------------------
# 2. Local Table Remapping & Batch Input Sharding
# ---------------------------------------------------------------------------


def test_remap_local_tables_and_slice_batch_inputs() -> None:
    global_tables = np.arange(8 * 6, dtype=np.float64).reshape(8, 6)
    table_ids = np.array([5, 2, 5, 7, 2, 0], dtype=np.int64)

    # Interleaved slice referencing global tables {2, 5} only.
    sl = remap_local_tables(global_tables, table_ids, [0, 1, 2, 4])
    assert sl.global_table_indices.tolist() == [2, 5]
    assert sl.local_table_ids.tolist() == [1, 0, 1, 0]
    assert sl.tables.shape == (2, 6)
    np.testing.assert_array_equal(
        sl.tables[sl.local_table_ids], global_tables[table_ids[[0, 1, 2, 4]]]
    )

    # Sequence-of-objects table support + active_mask ignoring inactive rows.
    obj_tables = [f"T{i}" for i in range(4)]
    masked = remap_local_tables(
        obj_tables,
        table_ids=[99, 3, -5, 1],
        row_indices=[0, 1, 3],
        active_mask=[False, True, False, True],
        inactive_fill=-1,
    )
    assert masked.tables == ("T1", "T3")
    assert masked.global_table_indices.tolist() == [1, 3]
    assert masked.local_table_ids.tolist() == [-1, 1, 0]

    # Full batch input slicing with shared keys & auto local table remapping.
    batch_in = {
        "x": np.arange(6 * 2, dtype=np.float64).reshape(6, 2),
        "labels": ["a", "b", "c", "d", "e", "f"],
        "tags": (10, 20, 30, 40, 50, 60),
        "tables": global_tables,
        "table_ids": table_ids,
        "grid_knots": np.array([0.0, 0.5, 1.0]),
        "dt": 0.01,
    }
    sub = slice_batch_inputs(
        batch_in,
        [3, 1, 5],
        table_id_key="table_ids",
        table_key="tables",
        shared_keys=("grid_knots",),
    )
    assert sub["x"].shape == (3, 2)
    assert sub["labels"] == ["d", "b", "f"]
    assert sub["tags"] == (40, 20, 60)
    assert sub["tables"].shape == (3, 6)
    assert sub["table_ids"].tolist() == [2, 1, 0]
    np.testing.assert_array_equal(sub["grid_knots"], batch_in["grid_knots"])
    assert sub["dt"] == 0.01

    # Fail closed on out-of-bounds table_ids, negative indices, or mismatched shapes.
    with pytest.raises(ConfigError, match="out of bounds"):
        remap_local_tables(global_tables, [0, 8], [0, 1])
    with pytest.raises(ConfigError, match="out of bounds"):
        remap_local_tables(global_tables, [-1, 0], [0, 1])
    with pytest.raises(ConfigError, match="leading dimension"):
        slice_batch_inputs(
            {"x": np.zeros((4, 2)), "bad": np.zeros((3, 2))},
            [0, 1],
            batch_size=4,
        )
    with pytest.raises(ConfigError, match="integer dtype"):
        remap_local_tables(global_tables, [0.0, 1.0], [0, 1])

    # Finding 2 regression: slice_batch_inputs MUST NOT access or copy unreferenced global tables.
    class _TrackingTableSeq(Sequence):
        def __init__(self, n: int) -> None:
            self._n = n
            self.accessed: list[int] = []

        def __len__(self) -> int:
            return self._n

        def __getitem__(self, idx: int) -> str:
            self.accessed.append(int(idx))
            return f"tbl_{idx}"

    tracker = _TrackingTableSeq(10)
    tracked_batch = {
        "x": np.arange(10, dtype=np.float64),
        "tables": tracker,
        "table_ids": np.arange(10, dtype=np.int64),
    }
    sliced_t = slice_batch_inputs(
        tracked_batch, [2, 5], table_id_key="table_ids", table_key="tables"
    )
    assert tracker.accessed == [2, 5]
    assert sliced_t["tables"] == ("tbl_2", "tbl_5")
    assert sliced_t["table_ids"].tolist() == [0, 1]

    # O(chunk_tables) timing over an 8 MB table bank (50 single-row slices avoid copying 400 MB).
    big_tables = np.zeros((1000, 1000), dtype=np.float64)
    big_batch = {
        "x": np.arange(1000, dtype=np.float64),
        "tables": big_tables,
        "table_ids": np.arange(1000, dtype=np.int64),
    }
    t0 = time.perf_counter()
    for row in range(50):
        one = slice_batch_inputs(big_batch, [row], table_id_key="table_ids", table_key="tables")
        assert one["tables"].shape == (1, 1000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0

    # Item 10 regression: slice_batch_inputs honors custom inactive_fill (including empty chunks).
    inactive_batch = {
        "x": np.arange(4, dtype=np.float64),
        "tables": np.ones((2, 3), dtype=np.float64),
        "table_ids": np.array([99, 1, 99, 0], dtype=np.int64),
        "active": np.array([False, True, False, True], dtype=np.bool_),
    }
    empty_active_chunk = slice_batch_inputs(
        inactive_batch,
        [0, 2],
        table_id_key="table_ids",
        table_key="tables",
        table_active_mask_key="active",
        inactive_fill=-1,
    )
    assert empty_active_chunk["tables"].shape == (0, 3)
    assert empty_active_chunk["table_ids"].tolist() == [-1, -1]


def test_partition_logical_units_and_reassemble_outputs() -> None:
    units = partition_logical_units(6, group_ids=["k1", "k2", "k1", "k3", "k2", "k1"])
    assert [(u.group_id, u.row_indices) for u in units] == [
        ("k1", (0, 2, 5)),
        ("k2", (1, 4)),
        ("k3", (3,)),
    ]

    # Item 9 regression: unhashable group_ids raise ConfigError (not raw TypeError).
    with pytest.raises(ConfigError, match="hashable"):
        partition_logical_units(2, group_ids=[{"a": 1}, {"b": 2}])

    reassembled = reassemble_batch_outputs(
        [
            ([0, 2, 5], {"a": np.array([10.0, 12.0, 15.0]), "ev": [[0], [2], [5]], "opt": None}),
            ([1, 4], {"a": np.array([11.0, 14.0]), "ev": [[1], [4]], "opt": None}),
            ([3], {"a": np.array([13.0]), "ev": [[3]], "opt": None}),
        ],
        total_items=6,
    )
    np.testing.assert_array_equal(reassembled["a"], np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0]))
    assert reassembled["ev"] == [[0], [1], [2], [3], [4], [5]]
    assert reassembled["opt"] is None

    with pytest.raises(ConfigError, match="Duplicate"):
        reassemble_batch_outputs([([0, 1], np.zeros(2)), ([1, 2], np.zeros(2))], total_items=3)
    # Finding 3 regression: intra-chunk duplicate row indices MUST be rejected.
    with pytest.raises(ConfigError, match="Duplicate"):
        reassemble_batch_outputs([([0, 0, 1], np.array([10.0, 20.0, 30.0]))], total_items=2)
    # Item 11 regression: mixing list and tuple across chunks MUST fail closed.
    with pytest.raises(ConfigError, match="container type"):
        reassemble_batch_outputs([([0], ["a"]), ([1], ("b",))], total_items=2)
    with pytest.raises(ConfigError, match="Incomplete"):
        reassemble_batch_outputs([([0, 2], np.zeros(2))], total_items=3)


# ---------------------------------------------------------------------------
# 3. Simultaneous GPU + Multi-CPU Execution, Multi-GPU, Parity & Routing
# ---------------------------------------------------------------------------


def _build_interleaved_batch(
    n_keys: int = 8,
    rows_per_key: int = 3,
    *,
    cpu_delay_s: float = 0.0,
) -> tuple[dict[str, Any], np.ndarray]:
    rng = np.random.default_rng(20261223)
    n_total = n_keys * rows_per_key
    # Interleave keys across 0..N-1: [0, 1, ..., K-1, 0, 1, ..., K-1, ...].
    group_ids = np.tile(np.arange(n_keys, dtype=np.int64), rows_per_key)
    tables = rng.uniform(0.3, 1.8, size=(n_keys, 6))
    x0 = rng.uniform(0.1, 0.9, size=(n_total, 2))
    rate = rng.uniform(0.2, 0.7, size=n_total)
    batch = {
        "x0": x0,
        "rate": rate,
        "table_ids": group_ids.copy(),
        "tables": tables,
        "steps": 40,
        "dt": 0.05,
        "cpu_delay_s": cpu_delay_s,
        "expect_sharded_below": n_keys,
    }
    return batch, group_ids


def test_hybrid_simultaneous_gpu_and_cpu_interleaved_multikey_parity(
    shared_cpu_pool: CpuPoolBackend,
) -> None:
    batch, group_ids = _build_interleaved_batch(n_keys=8, rows_per_key=3, cpu_delay_s=0.015)

    def simulated_gpu_runner(chunk: dict[str, Any], device_id: int) -> dict[str, Any]:
        assert device_id == 0
        time.sleep(0.025)
        return _toy_physics_numpy(chunk)

    # Pure GPU reference (all 8 keys on device 0; relax sharded assertion when all keys together).
    ref_batch = dict(batch, expect_sharded_below=None, cpu_delay_s=0.0)
    ref_gpu = _toy_physics_numpy(ref_batch)

    # Pure CPU reference through HybridExecutor (no GPU).
    cpu_only_exec = HybridExecutor(
        cpu_fn=_toy_physics_numpy,
        cpu_pool=shared_cpu_pool,
        cpu_chunk_size=1,
    )
    res_cpu_only = cpu_only_exec.execute(
        batch,
        group_ids=group_ids,
        table_id_key="table_ids",
        table_key="tables",
    )
    assert res_cpu_only.gpu_items == 0 and res_cpu_only.cpu_items == 24
    assert res_cpu_only.route_reason == "cpu_only_no_gpu"
    np.testing.assert_allclose(res_cpu_only.output["state"], ref_gpu["state"], rtol=0.0, atol=1e-13)

    # Simultaneous GPU + Multi-CPU work-stealing across 8 interleaved logical units.
    hybrid = HybridExecutor(
        gpu_fn=simulated_gpu_runner,
        gpu_devices=(0,),
        cpu_fn=_toy_physics_numpy,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=2,
        cpu_chunk_size=1,
        cpu_tail_guard=0,
    )
    res = hybrid.execute(
        batch,
        key_ids=group_ids,
        table_id_key="table_ids",
        table_key="tables",
    )

    assert res.n_items == 24 and res.n_units == 8
    assert res.gpu_items > 0 and res.cpu_items > 0
    assert res.gpu_items + res.cpu_items == 24
    assert res.route_reason == "hybrid_work_stealing"
    assert res.total_wall_ms >= res.gpu_wall_ms
    assert res.total_wall_ms >= res.cpu_wall_ms
    assert res.worker_cores == shared_cpu_pool.worker_cores
    assert res.reserved_cores == shared_cpu_pool.reserved_cores

    # Every interleaved row belonging to the same key stayed atomic on one device/core.
    for key in range(8):
        rows = np.flatnonzero(group_ids == key).tolist()
        assert len({res.executed_by[r] for r in rows}) == 1
        assert len({res.device_or_core[r] for r in rows}) == 1
        if res.executed_by[rows[0]] == "cpu":
            assert res.device_or_core[rows[0]] in shared_cpu_pool.worker_cores
        else:
            assert res.device_or_core[rows[0]] == 0

    # Exact floating-point parity & 0 discrete event diffs in exact 0..N-1 order.
    np.testing.assert_allclose(res.output["state"], ref_gpu["state"], rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(res.output["readout"], ref_gpu["readout"], rtol=0.0, atol=1e-13)
    assert int(np.count_nonzero(res.output["events"] != ref_gpu["events"])) == 0
    for i in range(24):
        np.testing.assert_array_equal(res.output["event_log"][i], ref_gpu["event_log"][i])


def test_multi_gpu_and_cpu_simultaneous_dispatch(shared_cpu_pool: CpuPoolBackend) -> None:
    batch, group_ids = _build_interleaved_batch(n_keys=10, rows_per_key=2, cpu_delay_s=0.01)
    seen_devices: set[int] = set()
    lock = threading.Lock()

    def multi_dev_runner(chunk: dict[str, Any], device_id: int) -> dict[str, Any]:
        with lock:
            seen_devices.add(device_id)
        time.sleep(0.02)
        return _toy_physics_numpy(chunk)

    hybrid = HybridExecutor(
        gpu_fn=multi_dev_runner,
        gpu_devices=(0, 1),
        cpu_fn=_toy_physics_numpy,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=2,
        cpu_chunk_size=1,
        cpu_tail_guard=0,
    )
    res = hybrid.execute(
        batch,
        key_ids=group_ids,
        table_id_key="table_ids",
        table_key="tables",
    )
    assert seen_devices == {0, 1}
    assert res.gpu_items > 0 and res.cpu_items > 0
    ref = _toy_physics_numpy(dict(batch, expect_sharded_below=None, cpu_delay_s=0.0))
    np.testing.assert_allclose(res.output["state"], ref["state"], rtol=0.0, atol=1e-13)


def test_cpu_only_below_routes_tiny_batch_to_cpu(shared_cpu_pool: CpuPoolBackend) -> None:
    gpu_called = False

    def forbidden_gpu(_: dict[str, Any]) -> Any:
        nonlocal gpu_called
        gpu_called = True
        raise AssertionError("GPU should not be invoked for batch <= cpu_only_below")

    batch, group_ids = _build_interleaved_batch(n_keys=2, rows_per_key=2, cpu_delay_s=0.0)
    batch["expect_sharded_below"] = None

    hybrid = HybridExecutor(
        gpu_fn=forbidden_gpu,
        cpu_fn=_toy_physics_numpy,
        cpu_pool=shared_cpu_pool,
        cpu_only_below=4,
    )
    res = hybrid.execute(
        batch,
        key_ids=group_ids,
        table_id_key="table_ids",
        table_key="tables",
    )
    assert not gpu_called
    assert res.gpu_items == 0
    assert res.cpu_items == 4
    assert res.route_reason == "cpu_only_below"
    assert res.executed_by == ("cpu", "cpu", "cpu", "cpu")
    assert all(c in shared_cpu_pool.worker_cores for c in res.device_or_core)
    ref = _toy_physics_numpy(batch)
    np.testing.assert_allclose(res.output["state"], ref["state"], rtol=0.0, atol=1e-13)


def test_cpu_tail_guard_prevents_cpu_straggler_delay(shared_cpu_pool: CpuPoolBackend) -> None:
    def fast_gpu(chunk: dict[str, Any]) -> np.ndarray:
        time.sleep(0.008)
        return np.asarray(chunk["x"], dtype=np.float64) * 2.0 + 1.0

    # Case A: N=12 units, gpu_chunk_size=4, cpu_tail_guard=8 -> GPU pre-claims 4 leaving 8 <= 8,
    # so slow CPU workers steal 0 units and total wall time stays well below one slow CPU unit.
    x12 = np.arange(12, dtype=np.float64)
    hybrid_full_guard = HybridExecutor(
        gpu_fn=fast_gpu,
        cpu_fn=_slow_cpu_unit_fn,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=4,
        cpu_chunk_size=1,
        cpu_tail_guard=8,
    )
    res_a = hybrid_full_guard.execute({"x": x12, "cpu_delay_s": 0.25})
    assert res_a.cpu_items == 0
    assert res_a.gpu_items == 12
    assert res_a.route_reason == "gpu_only_tail_guarded"
    assert res_a.total_wall_ms < 180.0
    np.testing.assert_array_equal(res_a.output, x12 * 2.0 + 1.0)

    # Case B: N=10 units, gpu_chunk_size=4, cpu_tail_guard=4 -> GPU claims [0..3], CPU can steal
    # at most 2 units ([9], [8]), and the protected tail [4..7] stays exclusively on GPU.
    x10 = np.arange(10, dtype=np.float64)
    hybrid_partial_guard = HybridExecutor(
        gpu_fn=fast_gpu,
        cpu_fn=_slow_cpu_unit_fn,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=4,
        cpu_chunk_size=1,
        cpu_tail_guard=4,
    )
    res_b = hybrid_partial_guard.execute({"x": x10, "cpu_delay_s": 0.03})
    assert res_b.cpu_items <= 2
    assert all(res_b.executed_by[i] == "gpu" for i in range(4, 8))
    np.testing.assert_array_equal(res_b.output, x10 * 2.0 + 1.0)

    # Case C: Row-based tail guard across multi-row units.
    hybrid_row_guard = HybridExecutor(
        gpu_fn=fast_gpu,
        cpu_fn=_slow_cpu_unit_fn,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=2,
        cpu_chunk_size=1,
        cpu_tail_guard=4,
        cpu_tail_guard_unit="rows",
    )
    gids = np.repeat(np.arange(4), 2)  # 4 units x 2 rows = 8 rows
    res_c = hybrid_row_guard.execute(
        {"x": np.arange(8, dtype=np.float64), "cpu_delay_s": 0.2}, group_ids=gids
    )
    # GPU pre-claims 2 units (4 rows), leaving 4 rows <= guard 4 -> CPU steals 0.
    assert res_c.cpu_items == 0 and res_c.gpu_items == 8


# ---------------------------------------------------------------------------
# 4. Fail-Closed Error Propagation (Zero Deadlocks)
# ---------------------------------------------------------------------------


def test_hybrid_exception_propagation_gpu_cpu_and_pre_dispatch(
    shared_cpu_pool: CpuPoolBackend,
) -> None:
    # A: CPU worker exception propagates cleanly without deadlock.
    def ok_gpu(chunk: dict[str, Any]) -> np.ndarray:
        time.sleep(0.02)
        return np.asarray(chunk["x"], dtype=np.float64) * 3.0

    exec_cpu_err = HybridExecutor(
        gpu_fn=ok_gpu,
        cpu_fn=_failing_cpu_fn,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=2,
        cpu_chunk_size=1,
        cpu_tail_guard=0,
    )
    x_bad = np.array([1.0, 2.0, 3.0, 4.0, 5.0, -9.0], dtype=np.float64)
    with pytest.raises(ValueError, match="planted_cpu_worker_failure"):
        exec_cpu_err.execute({"x": x_bad})

    # B: GPU coordinator exception cancels remaining CPU steals and propagates cleanly.
    def failing_gpu(_: dict[str, Any]) -> np.ndarray:
        time.sleep(0.01)
        raise RuntimeError("planted_gpu_coordinator_failure")

    exec_gpu_err = HybridExecutor(
        gpu_fn=failing_gpu,
        cpu_fn=_failing_cpu_fn,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=2,
        cpu_chunk_size=1,
        cpu_tail_guard=0,
    )
    with pytest.raises(RuntimeError, match="planted_gpu_coordinator_failure"):
        exec_gpu_err.execute({"x": np.arange(1, 9, dtype=np.float64)})

    # C: Pre-dispatch invalid table_ids fails closed BEFORE GPU or CPU is invoked.
    invoked = False

    def spy_gpu(chunk: dict[str, Any]) -> np.ndarray:
        nonlocal invoked
        invoked = True
        return np.asarray(chunk["x"], dtype=np.float64)

    exec_pre = HybridExecutor(gpu_fn=spy_gpu, cpu_fn=_failing_cpu_fn, cpu_pool=shared_cpu_pool)
    with pytest.raises(ConfigError, match="out of bounds"):
        exec_pre.execute(
            {"x": np.ones(4), "tables": np.zeros((2, 3)), "table_ids": [0, 1, 2, 0]},
            table_id_key="table_ids",
            table_key="tables",
        )
    assert not invoked

    # Pool remains healthy (preserving parent nice) after exceptions.
    _assert_worker_probe_health(shared_cpu_pool.probe_workers())


# ---------------------------------------------------------------------------
# 5. Pipelined Async Overlap (Audit, Prep, Passive Pack & Backpressure)
# ---------------------------------------------------------------------------


def test_async_pipeline_overlap_thread_and_process_and_fail_closed(
    tmp_path,
    shared_cpu_pool: CpuPoolBackend,
) -> None:
    main_aff_before = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    max_concurrent = 0
    active_now = 0
    lock = threading.Lock()

    def bounded_audit(val: float) -> float:
        nonlocal max_concurrent, active_now
        with lock:
            active_now += 1
            max_concurrent = max(max_concurrent, active_now)
        try:
            time.sleep(0.025)
            return val + 1.0
        finally:
            with lock:
                active_now -= 1

    def prep_next(tag: str) -> str:
        time.sleep(0.02)
        return f"prepared:{tag}"

    def pack_artifact(name: str, payload: np.ndarray) -> str:
        time.sleep(0.02)
        out_path = tmp_path / f"{name}.npy"
        np.save(out_path, payload)
        return str(out_path)

    async_core = [main_aff_before[-1]] if main_aff_before and len(main_aff_before) >= 2 else None
    with AsyncPipelineOverlap(
        max_workers=2,
        max_in_flight=2,
        backend="thread",
        cpu_ids=async_core,
    ) as pipe:
        h_a1 = pipe.submit_audit(bounded_audit, 1.0)
        h_p1 = pipe.submit_prep(prep_next, "batch2")
        h_k1 = pipe.submit_pack(pack_artifact, "chunk0", np.array([1.0, 2.0]))
        h_a2 = pipe.submit_audit(bounded_audit, 2.0)

        # Simulate GPU work overlapping concurrently with background tasks.
        time.sleep(0.06)
        metrics = pipe.drain()

        assert pipe.wait(h_a1) == 2.0
        assert pipe.wait(h_p1) == "prepared:batch2"
        assert (tmp_path / "chunk0.npy").exists()
        assert pipe.wait(h_k1).endswith("chunk0.npy")
        assert pipe.wait(h_a2) == 3.0
        assert max_concurrent <= 2
        assert metrics.audit_ms > 0.0
        assert metrics.prep_ms > 0.0
        assert metrics.pack_ms > 0.0
        assert metrics.overlap_saved_ms > 0.0

        # Finding 4a regression: drain() followed by wait(h) and double wait(h) never double-count.
        after_waits = pipe.metrics()
        assert after_waits.tasks_completed == 4
        assert after_waits.audit_ms == metrics.audit_ms
        assert after_waits.prep_ms == metrics.prep_ms
        assert after_waits.pack_ms == metrics.pack_ms
        assert pipe.wait(h_a1) == 2.0
        assert pipe.metrics().tasks_completed == 4
        assert pipe.metrics().audit_ms == metrics.audit_ms

        # Verify passive spatial_replay.write wrapper fails closed on existing directory.
        existing_dir = tmp_path / "already_exists"
        existing_dir.mkdir()
        pipe.submit_spatial_replay_write(
            existing_dir,
            experiment={},
            subjects=[],
            runs=[],
            provenance={},
            created_utc="2026-12-23T00:00:00Z",
            licence="MIT",
            visibility="private",
        )
        with pytest.raises(Exception, match="already"):
            pipe.drain()

    # Main thread affinity must never be altered by thread-pinned async workers.
    if main_aff_before is not None:
        assert sorted(os.sched_getaffinity(0)) == main_aff_before

    # Process-backed async pipeline on a reserved core + fail-closed drain.
    with AsyncPipelineOverlap(max_workers=1, max_in_flight=2, backend="process") as p_pipe:
        # Warm the spawned worker once so steady-state overlap excludes cold process startup.
        h_warm = p_pipe.submit_prep(_async_process_audit, 1.0)
        assert p_pipe.wait(h_warm) == 10.0
        p_pipe.drain()
        p_pipe.reset_metrics()

        h_ok = p_pipe.submit_audit(_async_process_audit, 4.0)
        time.sleep(0.05)
        pm = p_pipe.drain()
        assert p_pipe.wait(h_ok) == 40.0
        assert pm.audit_ms > 0.0
        assert pm.overlap_saved_ms > 0.0

        p_pipe.submit_audit(_async_process_fail, 1)
        with pytest.raises(RuntimeError, match="planted_async_process_failure"):
            p_pipe.drain()

    # HybridExecutor integrated with AsyncPipelineOverlap + audit failure propagation.
    def simple_gpu(chunk: dict[str, Any]) -> np.ndarray:
        time.sleep(0.025)
        return np.asarray(chunk["x"], dtype=np.float64) + 10.0

    def chunk_audit(_in: dict[str, Any], out: np.ndarray) -> float:
        time.sleep(0.02)
        return float(np.max(out))

    def chunk_pack(_in: dict[str, Any], out: np.ndarray) -> int:
        time.sleep(0.015)
        return int(out.shape[0])

    with AsyncPipelineOverlap(max_workers=2, max_in_flight=4, backend="thread") as pipe2:
        hyb = HybridExecutor(
            gpu_fn=simple_gpu,
            cpu_fn=_toy_physics_numpy,
            cpu_pool=None,
            async_pipeline=pipe2,
            gpu_chunk_size=2,
        )
        res = hyb.execute(
            {"x": np.arange(6, dtype=np.float64)},
            audit_fn=chunk_audit,
            pack_fn=chunk_pack,
        )
        assert res.audit_ms > 0.0 and res.pack_ms > 0.0
        assert res.overlap_saved_ms > 0.0
        assert res.audit_results == (11.0, 13.0, 15.0)
        assert res.pack_results == (2, 2, 2)

        def failing_audit(_in: dict[str, Any], _out: np.ndarray) -> None:
            raise ValueError("planted_chunk_audit_failure")

        with pytest.raises(ValueError, match="planted_chunk_audit_failure"):
            hyb.execute({"x": np.arange(4, dtype=np.float64)}, audit_fn=failing_audit)


def test_async_backpressure_pinning_gpu_runner_signatures_and_external_pool_async(
    monkeypatch,
    shared_cpu_pool: CpuPoolBackend,
) -> None:
    # Finding 4b regression: concurrent submitters MUST NOT breach max_in_flight.
    active = 0
    peak_active = 0
    state_lock = threading.Lock()

    def timed_work(x: int) -> int:
        nonlocal active, peak_active
        with state_lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(0.015)
            return x * 2
        finally:
            with state_lock:
                active -= 1

    with AsyncPipelineOverlap(max_workers=4, max_in_flight=2, backend="thread") as pipe:
        barrier = threading.Barrier(4)
        handles: list[Any] = []
        h_lock = threading.Lock()

        def submitter(tid: int) -> None:
            barrier.wait()
            for j in range(3):
                h = pipe.submit_audit(timed_work, tid * 10 + j)
                with h_lock:
                    handles.append(h)

        threads = [threading.Thread(target=submitter, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        m = pipe.drain()
        assert m.tasks_completed == 12
        assert peak_active <= 2

    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    # Finding 4c regression: invalid/duplicate/empty cpu_ids refused; pinning OSError surfaces.
    with pytest.raises(ConfigError, match="outside process affinity"):
        AsyncPipelineOverlap(backend="thread", cpu_ids=[999999])
    with pytest.raises(ConfigError, match="distinct"):
        AsyncPipelineOverlap(backend="thread", cpu_ids=[avail[0], avail[0]])
    with pytest.raises(ConfigError, match="non-empty"):
        AsyncPipelineOverlap(backend="thread", cpu_ids=[])
    if hasattr(os, "sched_setaffinity"):

        def _failing_setaffinity(_pid: int, _mask: set[int]) -> None:
            raise OSError("planted_affinity_failure")

        monkeypatch.setattr(os, "sched_setaffinity", _failing_setaffinity)
        with AsyncPipelineOverlap(backend="thread", cpu_ids=[avail[-1]]) as bad_pin_pipe:
            bad_pin_pipe.submit_audit(lambda x: x, 1)
            with pytest.raises((BrokenThreadPool, OSError)):
                bad_pin_pipe.drain()
        monkeypatch.undo()

    # Finding 5 regression: _invoke_gpu_runner handles keyword-only device_id & optional params.
    x = np.array([3.0, 4.0], dtype=np.float64)

    def kw_only_runner(chunk: dict[str, Any], *, device_id: int) -> np.ndarray:
        return np.asarray(chunk["x"], dtype=np.float64) + float(device_id) * 100.0

    def opt_scale_runner(chunk: dict[str, Any], scale: float = 2.0) -> np.ndarray:
        return np.asarray(chunk["x"], dtype=np.float64) * scale

    def mixed_runner(
        chunk: dict[str, Any], scale: float = 3.0, device_id: int = 99
    ) -> np.ndarray:
        return np.asarray(chunk["x"], dtype=np.float64) * scale + float(device_id)

    def pos_dev_runner(chunk: dict[str, Any], dev_idx: int) -> np.ndarray:
        return np.asarray(chunk["x"], dtype=np.float64) + float(dev_idx) * 10.0

    res_kw = HybridExecutor(gpu_fn=kw_only_runner, gpu_devices=(2,)).execute({"x": x})
    np.testing.assert_array_equal(res_kw.output, x + 200.0)

    res_opt = HybridExecutor(gpu_fn=opt_scale_runner, gpu_devices=(0,)).execute({"x": x})
    np.testing.assert_array_equal(res_opt.output, x * 2.0)

    res_mixed = HybridExecutor(gpu_fn=mixed_runner, gpu_devices=(1,)).execute({"x": x})
    np.testing.assert_array_equal(res_mixed.output, x * 3.0 + 1.0)

    res_pos = HybridExecutor(gpu_fn=pos_dev_runner, gpu_devices=(3,)).execute({"x": x})
    np.testing.assert_array_equal(res_pos.output, x + 30.0)

    # Finding 6 regression: external cpu_pool honors async_cpu_ids & reserved_for_async.
    taken = set(shared_cpu_pool.worker_cores) | set(shared_cpu_pool.reserved_gpu_cores)
    free_cores = [c for c in avail if c not in taken]
    if free_cores:
        free_c = free_cores[-1]
        with HybridExecutor(
            gpu_fn=opt_scale_runner,
            cpu_fn=_toy_physics_numpy,
            cpu_pool=shared_cpu_pool,
            async_cpu_ids=[free_c],
        ) as hyb_async:
            assert hyb_async.async_pipeline is not None
            assert hyb_async.async_pipeline.cpu_ids == (free_c,)
            assert hyb_async.allocation.reserved_async_cores == (free_c,)

        with HybridExecutor(
            gpu_fn=opt_scale_runner,
            cpu_fn=_toy_physics_numpy,
            cpu_pool=shared_cpu_pool,
            reserved_for_async=1,
        ) as hyb_res_async:
            assert hyb_res_async.async_pipeline is not None
            assert len(hyb_res_async.async_pipeline.cpu_ids) == 1
            assert set(hyb_res_async.async_pipeline.cpu_ids).isdisjoint(taken)

        with pytest.raises(ConfigError, match="does not match"):
            HybridExecutor(
                gpu_fn=opt_scale_runner,
                cpu_fn=_toy_physics_numpy,
                cpu_pool=shared_cpu_pool,
                reserved_for_async=2,
                async_cpu_ids=[free_c],
            )

    with pytest.raises(ConfigError, match="overlap external cpu_pool worker_cores"):
        HybridExecutor(
            gpu_fn=opt_scale_runner,
            cpu_fn=_toy_physics_numpy,
            cpu_pool=shared_cpu_pool,
            async_cpu_ids=[shared_cpu_pool.worker_cores[0]],
        )
    if shared_cpu_pool.reserved_gpu_cores:
        with pytest.raises(ConfigError, match="overlap external cpu_pool reserved_gpu_cores"):
            HybridExecutor(
                gpu_fn=opt_scale_runner,
                cpu_fn=_toy_physics_numpy,
                cpu_pool=shared_cpu_pool,
                async_cpu_ids=[shared_cpu_pool.reserved_gpu_cores[0]],
            )


# ---------------------------------------------------------------------------
# 6. Contract 2.1: Strict Pre-Launch Validation
# ---------------------------------------------------------------------------


def test_validate_clock_and_batch_inputs() -> None:
    ok = validate_clock_and_batch_inputs(
        batch_size=4,
        horizon_s=10.0,
        n_steps=200,
        base_substeps=8,
        physics_refine=1,
        bath_refine=4,
        chemistry_refine=2,
        arrays={"state": (np.zeros((4, 3)), (4, 3)), "weights": (np.ones((4, 5)), (4, None))},
        policies=["free", "imposed", "table", "free"],
        allowed_policies=("free", "imposed", "table"),
        policy_requirements={"imposed": ("imposed_tape",), "table": ("tables",)},
        provided_inputs={"imposed_tape": np.zeros((4, 10)), "tables": np.zeros((2, 6))},
        table_ids=[0, 0, 1, 0],
        n_tables=2,
        table_policy_values=("table",),
    )
    assert ok.exchange_ticks == 2
    assert ok.total_substeps == 200 * 8 * 1 * 2
    assert ok.batch_size == 4

    # Incommensurable clocks: (4 * 1) % 8 != 0 (would truncate to 0 exchange ticks!).
    with pytest.raises(ConfigError, match="Incommensurable clocks"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, base_substeps=4, physics_refine=1, bath_refine=8
        )
    # Non-divisible ratio: (5 * 1) % 2 != 0.
    with pytest.raises(ConfigError, match="Incommensurable clocks"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, base_substeps=5, physics_refine=1, bath_refine=2
        )
    # Non-positive/non-finite horizon, bool refine, bad shape, NaN, missing policy input, OOB IDs.
    with pytest.raises(ConfigError, match="strictly positive"):
        validate_clock_and_batch_inputs(batch_size=2, horizon_s=0.0)
    with pytest.raises(ConfigError, match="finite"):
        validate_clock_and_batch_inputs(batch_size=2, horizon_s=float("nan"))
    with pytest.raises(ConfigError, match="integer"):
        validate_clock_and_batch_inputs(batch_size=2, horizon_s=1.0, physics_refine=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="expected 3"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, arrays={"state": (np.zeros((2, 4)), (2, 3))}
        )
    with pytest.raises(ConfigError, match="non-finite"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, arrays={"state": (np.array([[1.0], [np.inf]]), (2, 1))}
        )
    with pytest.raises(ConfigError, match="requires input"):
        validate_clock_and_batch_inputs(
            batch_size=2,
            horizon_s=1.0,
            policies=["free", "imposed"],
            policy_requirements={"imposed": ("imposed_tape",)},
            provided_inputs={},
        )
    with pytest.raises(ConfigError, match="out of bounds"):
        validate_clock_and_batch_inputs(
            batch_size=2,
            horizon_s=1.0,
            policies=["table", "table"],
            table_ids=[0, 2],
            n_tables=2,
            table_policy_values=("table",),
        )
    with pytest.raises(ConfigError, match="out of bounds"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, table_ids=[-1, 0], n_tables=2
        )
    # Item 8 regression: finiteness checked on Python scalars and sequences in provided_inputs.
    with pytest.raises(ConfigError, match="non-finite"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, provided_inputs={"gain": float("nan")}
        )
    with pytest.raises(ConfigError, match="non-finite"):
        validate_clock_and_batch_inputs(
            batch_size=2, horizon_s=1.0, provided_inputs={"series": [1.0, float("inf")]}
        )


# ---------------------------------------------------------------------------
# 7. Contract 2.2: Compiler Fingerprinting & Seed Provenance Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DummyCompilerSpec:
    k_fwd: float
    flag: bool


def test_compiler_fingerprint_and_seed_provenance() -> None:
    base_inputs: dict[str, Any] = {
        "model_flag": True,
        "order": 2,
        "rate": 1.25,
        "label": "generic_pathway",
        "stoich": np.array([[1.0, -1.0], [0.0, 2.0]], dtype=np.float64),
        "reactions": [{"id": "r1", "k": 0.5}],
        "spec": _DummyCompilerSpec(k_fwd=0.25, flag=False),
        "world_field": "uniform",
        "runtime": {"origin": 0, "device": "gpu0"},
    }
    fp_base = compute_compiler_fingerprint(
        base_inputs, exclude_runtime_keys=("world_field", "runtime.origin", "runtime.device")
    )

    # Runtime-field changes must NOT alter the compiler fingerprint.
    changed_runtime = dict(
        base_inputs,
        world_field="linear_gradient",
        runtime={"origin": 42, "device": "gpu3"},
    )
    fp_runtime = compute_compiler_fingerprint(
        changed_runtime, exclude_runtime_keys=("world_field", "runtime.origin", "runtime.device")
    )
    assert fp_runtime == fp_base

    # Every compiler-entering change MUST change the fingerprint.
    mutations = [
        dict(base_inputs, model_flag=False),
        dict(base_inputs, model_flag=1),  # bool vs int distinction
        dict(base_inputs, order=3),
        dict(base_inputs, rate=1.25 + 1e-12),
        dict(base_inputs, label="generic_pathway_v2"),
        dict(base_inputs, stoich=base_inputs["stoich"].astype(np.float32)),  # dtype distinction
        dict(base_inputs, stoich=base_inputs["stoich"].reshape(4, 1)),  # shape distinction
        dict(base_inputs, reactions=[{"id": "r1", "k": 0.5001}]),
        dict(base_inputs, spec=_DummyCompilerSpec(k_fwd=0.25, flag=True)),
    ]
    for mutated in mutations:
        assert (
            compute_compiler_fingerprint(
                mutated, exclude_runtime_keys=("world_field", "runtime.origin", "runtime.device")
            )
            != fp_base
        )

    # Signed zero (+0.0 vs -0.0) and distinct NaN bit patterns MUST produce distinct fingerprints.
    fp_pos_zero = compute_compiler_fingerprint({"x": 0.0, "arr": np.array([0.0], dtype=np.float64)})
    fp_neg_zero = compute_compiler_fingerprint(
        {"x": -0.0, "arr": np.array([0.0], dtype=np.float64)}
    )
    fp_arr_neg_zero = compute_compiler_fingerprint(
        {"x": 0.0, "arr": np.array([-0.0], dtype=np.float64)}
    )
    assert len({fp_pos_zero, fp_neg_zero, fp_arr_neg_zero}) == 3

    nan_a = np.frombuffer(bytes.fromhex("010000000000f87f"), dtype="<f8")
    nan_b = np.frombuffer(bytes.fromhex("020000000000f87f"), dtype="<f8")
    assert compute_compiler_fingerprint({"nan": nan_a}) != compute_compiler_fingerprint(
        {"nan": nan_b}
    )

    # Unsupported arbitrary object fails closed.
    with pytest.raises(ConfigError, match="Unsupported value type"):
        compute_compiler_fingerprint({"bad": object()})

    # SeedProvenance & verify_seed_provenance guards.
    seed_hash = hash_seed_state({"amounts": np.array([1.0, 2.0])})
    rest_seed = SeedProvenance(
        seed_kind="stationary_rest",
        spec_fingerprint=fp_base,
        seed_hash=seed_hash,
        label="rest_v1",
    )
    shared_seed = SeedProvenance(
        seed_kind="shared_start",
        spec_fingerprint=fp_base,
        seed_hash=seed_hash,
        label="shared_v1",
    )

    ok_match = verify_seed_provenance(rest_seed, fp_base)
    assert ok_match.accepted and ok_match.spec_matched and not ok_match.cross_spec_shared_start

    fp_mutated = compute_compiler_fingerprint(dict(base_inputs, rate=2.0))
    # Mutated spec ALWAYS refuses stationary_rest seed (even with allow_shared_start=True).
    with pytest.raises(ConfigError, match="stationary_rest"):
        verify_seed_provenance(rest_seed, fp_mutated, allow_shared_start=False)
    with pytest.raises(ConfigError, match="stationary_rest"):
        verify_seed_provenance(rest_seed, fp_mutated, allow_shared_start=True)

    # Mutated spec refuses shared_start unless allow_shared_start=True.
    with pytest.raises(ConfigError, match="allow_shared_start=True"):
        verify_seed_provenance(shared_seed, fp_mutated, allow_shared_start=False)

    ok_cross = verify_seed_provenance(shared_seed, fp_mutated, allow_shared_start=True)
    assert ok_cross.accepted is True
    assert ok_cross.spec_matched is False
    assert ok_cross.cross_spec_shared_start is True
    assert ok_cross.reason == "intentional_cross_spec_shared_start"


# ---------------------------------------------------------------------------
# 8. Contract 2.3: study vs quick Audit Separation & Cancelling-Fault Self-Check
# ---------------------------------------------------------------------------


def _make_clean_audit_classes() -> dict[str, TrajectoryAuditInput]:
    weights = np.array([10.0, -4.0, 2.5], dtype=np.float64)
    c_mat = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)

    def _one(seed: int, n: int) -> TrajectoryAuditInput:
        rng = np.random.default_rng(seed)
        extents = rng.uniform(0.5, 3.0, size=(n, 3))
        bath_work = extents @ weights
        delta_u = rng.uniform(-1.0, 1.0, size=n)
        heat = bath_work - delta_u
        # Construct conserved species delta in nullspace of c_mat: [a, -a, a].
        a = rng.uniform(-0.5, 0.5, size=(n, 1))
        delta_species = np.hstack([a, -a, a])
        reserves = rng.uniform(0.88, 0.99, size=n)
        return TrajectoryAuditInput(
            reported_heat=heat,
            reported_bath_work=bath_work,
            delta_internal_energy=delta_u,
            reaction_extents=extents,
            cycle_work_weights=weights,
            conservation_matrix=c_mat,
            delta_species_amounts=delta_species,
            min_reserve_ratio=reserves,
        )

    return {
        "donors": _one(1, 4),
        "calibration": _one(2, 6),
        "withheld": _one(3, 3),
        "scored": _one(4, 8),
    }


def test_study_vs_quick_audit_and_cancelling_fault_self_check() -> None:
    classes = _make_clean_audit_classes()
    expected = ("donors", "calibration", "withheld", "scored")

    study_rep = evaluate_trajectory_audit(classes, mode="study", expected_classes=expected)
    assert study_rep.passed is True
    assert study_rep.failed_checks == ()
    assert study_rep.unmeasured_checks == ()
    for cname in expected:
        cls_rep = study_rep.class_reports[cname]
        assert cls_rep.passed is True
        assert cls_rep.max_bath_work_mismatch is not None and cls_rep.max_bath_work_mismatch < 1e-12
        assert (
            cls_rep.max_conservation_residual is not None
            and cls_rep.max_conservation_residual < 1e-12
        )
        assert cls_rep.min_reserve_ratio is not None and cls_rep.min_reserve_ratio >= 0.8

    # Study mode refuses omitted expected classes or omitted extents/conservation/reserve inputs.
    missing_cal = {k: v for k, v in classes.items() if k != "calibration"}
    with pytest.raises(ConfigError, match="missing expected trajectory classes"):
        evaluate_trajectory_audit(missing_cal, mode="study", expected_classes=expected)

    no_extents = dict(classes)
    no_extents["scored"] = TrajectoryAuditInput(
        reported_heat=classes["scored"].reported_heat,
        reported_bath_work=classes["scored"].reported_bath_work,
        delta_internal_energy=classes["scored"].delta_internal_energy,
    )
    with pytest.raises(ConfigError, match="requires reaction_extents"):
        evaluate_trajectory_audit(no_extents, mode="study", expected_classes=expected)

    # Quick mode explicitly marks omitted checks as None + status="unmeasured" (NEVER 0.0!).
    quick_rep = evaluate_trajectory_audit(no_extents, mode="quick")
    sc_quick = quick_rep.class_reports["scored"]
    assert sc_quick.checks["independent_bath_work"].status == "unmeasured"
    assert sc_quick.checks["independent_bath_work"].value is None
    assert sc_quick.checks["reconstructed_energy_balance"].status == "unmeasured"
    assert sc_quick.checks["reconstructed_energy_balance"].value is None
    assert sc_quick.checks["conservation"].status == "unmeasured"
    assert sc_quick.checks["conservation"].value is None
    assert sc_quick.checks["reserve_threshold"].status == "unmeasured"
    assert sc_quick.checks["reserve_threshold"].value is None
    assert sc_quick.max_bath_work_mismatch is None
    assert sc_quick.max_reconstructed_energy_residual is None
    assert sc_quick.max_conservation_residual is None
    assert sc_quick.min_reserve_ratio is None
    assert "scored:independent_bath_work" in quick_rep.unmeasured_checks

    # Study mode catches reserve dip specifically inside the calibration trajectory class.
    cal_dip = dict(classes)
    bad_cal_res = classes["calibration"].min_reserve_ratio.copy()  # type: ignore[union-attr]
    bad_cal_res[2] = 0.72
    cal_dip["calibration"] = TrajectoryAuditInput(
        reported_heat=classes["calibration"].reported_heat,
        reported_bath_work=classes["calibration"].reported_bath_work,
        delta_internal_energy=classes["calibration"].delta_internal_energy,
        reaction_extents=classes["calibration"].reaction_extents,
        cycle_work_weights=classes["calibration"].cycle_work_weights,
        conservation_matrix=classes["calibration"].conservation_matrix,
        delta_species_amounts=classes["calibration"].delta_species_amounts,
        min_reserve_ratio=bad_cal_res,
    )
    dip_rep = evaluate_trajectory_audit(cal_dip, mode="study", expected_classes=expected)
    assert dip_rep.passed is False
    assert "calibration:reserve_threshold" in dip_rep.failed_checks

    # Cancelling-fault self-check catches BOTH +eps heat/bath cancellation and 0.5 reserve dip.
    self_chk = run_cancelling_fault_self_check(
        classes,
        eps=1e-4,
        synthetic_reserve_ratio=0.5,
        expected_classes=expected,
    )
    assert self_chk.passed is True
    assert self_chk.baseline_passed is True
    assert self_chk.cancelling_heat_bath_caught is True
    assert self_chk.reserve_violation_caught is True
    assert self_chk.cancelling_reported_energy_residual is not None
    assert self_chk.cancelling_reported_energy_residual < 1e-12
    assert self_chk.cancelling_bath_mismatch is not None
    assert self_chk.cancelling_bath_mismatch == pytest.approx(1e-4, rel=1e-6)
    assert "calibration:reserve_threshold" in self_chk.reserve_failed_checks

    # Vacuous self-check parameters are refused.
    with pytest.raises(ConfigError, match="non-vacuous"):
        run_cancelling_fault_self_check(classes, eps=1e-12, energy_tol=1e-9, bath_work_tol=1e-9)
    with pytest.raises(ConfigError, match="non-vacuous"):
        run_cancelling_fault_self_check(
            classes, synthetic_reserve_ratio=0.9, min_reserve_threshold=0.8
        )

    # Item 7 regressions: empty 0-row conservation_matrix & bare string expected_classes refused.
    empty_c_classes = dict(classes)
    empty_c_classes["scored"] = TrajectoryAuditInput(
        reported_heat=classes["scored"].reported_heat,
        reported_bath_work=classes["scored"].reported_bath_work,
        delta_internal_energy=classes["scored"].delta_internal_energy,
        reaction_extents=classes["scored"].reaction_extents,
        cycle_work_weights=classes["scored"].cycle_work_weights,
        conservation_matrix=np.empty((0, 3), dtype=np.float64),
        delta_species_amounts=classes["scored"].delta_species_amounts,
        min_reserve_ratio=classes["scored"].min_reserve_ratio,
    )
    with pytest.raises(ConfigError, match="non-empty shape"):
        evaluate_trajectory_audit(empty_c_classes, mode="study", expected_classes=expected)
    with pytest.raises(ConfigError, match="non-string"):
        evaluate_trajectory_audit(classes, mode="study", expected_classes="scored")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. Contract 2.4: Honest Benchmarking & GPU Exclusivity Probing
# ---------------------------------------------------------------------------


def test_benchmark_breakdown_and_gpu_exclusivity() -> None:
    good = BenchmarkBreakdown(
        horizon_s=25.0,
        batch_size=128,
        cold_compile_ms=850.0,
        warm_compile_ms=1.2,
        prep_ms=4.5,
        h2d_ms=1.5,
        kernel_ms=92.0,
        d2h_ms=2.0,
        audit_ms=6.0,
        total_wall_ms=110.0,
        peak_rss_mib=current_peak_rss_mib(),
        exclusivity_verified=True,
        active_gpu_processes=1,
        is_extrapolated=False,
        label="matched_25s",
    )
    assert good.validate_for_report() is good
    assert good.throughput_items_per_s > 0.0
    assert good.sim_seconds_per_wall_second > 0.0
    assert good.to_dict()["is_extrapolated"] is False

    # Reject extrapolated benchmarks.
    with pytest.raises(ConfigError, match="Extrapolated"):
        BenchmarkBreakdown(**{**good.to_dict(), "is_extrapolated": True}).validate_for_report()

    # Reject inconsistent sub-timings (total_wall_ms < kernel_ms).
    with pytest.raises(ConfigError, match="Inconsistent benchmark breakdown"):
        BenchmarkBreakdown(**{**good.to_dict(), "total_wall_ms": 50.0}).validate_for_report()

    # Reject non-overlapped stage sum exceeding total_wall_ms when overlap disallowed.
    with pytest.raises(ConfigError, match="non-overlapped"):
        BenchmarkBreakdown(**{**good.to_dict(), "total_wall_ms": 95.0}).validate_for_report(
            allow_overlapped_stages=False
        )

    # Reject negative / NaN timings and contradictory exclusivity flags.
    with pytest.raises(ConfigError, match=">= 0.0"):
        BenchmarkBreakdown(**{**good.to_dict(), "d2h_ms": -0.5}).validate_for_report()
    with pytest.raises(ConfigError, match="finite"):
        BenchmarkBreakdown(**{**good.to_dict(), "kernel_ms": float("nan")}).validate_for_report()
    with pytest.raises(ConfigError, match="exclusivity"):
        BenchmarkBreakdown(
            **{**good.to_dict(), "exclusivity_verified": False}
        ).validate_for_report()
    with pytest.raises(ConfigError, match="Contradictory"):
        BenchmarkBreakdown(**{**good.to_dict(), "active_gpu_processes": 2}).validate_for_report()

    # probe_gpu_exclusivity: missing nvidia-smi never crashes.
    def _missing_smi(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    rep_missing = probe_gpu_exclusivity(_run_cmd=_missing_smi)
    assert rep_missing.nvidia_smi_available is False
    assert rep_missing.exclusive is False

    # Simulated exclusive GPU.
    def _exclusive_smi(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if any("query-gpu" in a for a in cmd):
            out = "0, GPU-aaaa, NVIDIA L4, 0, 12, 23034\n"
        else:
            out = ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    rep_ex = probe_gpu_exclusivity(device_indices=[0], _run_cmd=_exclusive_smi)
    assert rep_ex.nvidia_smi_available is True
    assert rep_ex.exclusive is True
    assert len(rep_ex.devices) == 1 and rep_ex.devices[0].name == "NVIDIA L4"

    # Simulated contention by another PID.
    other_pid = os.getpid() + 12345
    def _contended_smi(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if any("query-gpu" in a for a in cmd):
            out = "0, GPU-aaaa, NVIDIA L4, 82, 4096, 23034\n"
        else:
            out = f"GPU-aaaa, {other_pid}, python, 4096\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    rep_busy = probe_gpu_exclusivity(device_indices=[0], _run_cmd=_contended_smi)
    assert rep_busy.exclusive is False
    assert len(rep_busy.other_processes) == 1 and rep_busy.other_processes[0].pid == other_pid

    # Real host probe never crashes on either CPU-only or GPU hosts.
    live_probe = probe_gpu_exclusivity()
    assert isinstance(live_probe.exclusive, bool)


# ---------------------------------------------------------------------------
# 10. Real JAX/CUDA GPU + Pinned Multi-CPU Parity (Runs on Real GPU Hosts)
# ---------------------------------------------------------------------------


def test_real_jax_gpu_plus_pinned_cpu_hybrid_parity(
    shared_cpu_pool: CpuPoolBackend,
) -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    try:
        gpu_devs = jax.devices("gpu")
    except RuntimeError:
        gpu_devs = []
    if not gpu_devs:
        pytest.skip("No CUDA GPU device available in this environment")

    gpu_dev = gpu_devs[0]

    @jax.jit
    def _jax_step_rollout(x0: jax.Array, rate: jax.Array, drive: jax.Array, dt: float):
        n_cols = drive.shape[1]

        def body(carry, step_idx):
            state, events = carry
            forcing = drive[:, step_idx % n_cols][:, None]
            prev = state[:, 0]
            nxt = state + dt * (-rate[:, None] * state + forcing)
            crossed = (prev < 1.0) & (nxt[:, 0] >= 1.0)
            return (nxt, events + crossed.astype(jnp.int64)), crossed

        (final_state, final_events), crossed_hist = jax.lax.scan(
            body,
            (x0, jnp.zeros(x0.shape[0], dtype=jnp.int64)),
            jnp.arange(40, dtype=jnp.int32),
        )
        readout = jnp.sum(final_state * final_state, axis=1)
        return final_state, readout, final_events, crossed_hist

    def real_jax_gpu_runner(chunk: dict[str, Any]) -> dict[str, Any]:
        x0 = jax.device_put(np.asarray(chunk["x0"], dtype=np.float64), gpu_dev)
        rate = jax.device_put(np.asarray(chunk["rate"], dtype=np.float64), gpu_dev)
        tids = np.asarray(chunk["table_ids"], dtype=np.int64)
        tables = np.asarray(chunk["tables"], dtype=np.float64)
        if chunk.get("expect_sharded_below") is not None:
            assert tables.shape[0] < int(chunk["expect_sharded_below"])
        drive = jax.device_put(tables[tids], gpu_dev)
        final_state, readout, final_events, crossed_hist = _jax_step_rollout(
            x0, rate, drive, float(chunk["dt"])
        )
        jax.block_until_ready((final_state, readout, final_events, crossed_hist))
        if chunk.get("gpu_overlap_pause_s"):
            time.sleep(float(chunk["gpu_overlap_pause_s"]))
        ch_host = np.asarray(crossed_hist)
        return {
            "state": np.asarray(final_state, dtype=np.float64),
            "readout": np.asarray(readout, dtype=np.float64),
            "events": np.asarray(final_events, dtype=np.int64),
            "event_log": [
                np.flatnonzero(ch_host[:, i]).astype(np.int64) for i in range(ch_host.shape[1])
            ],
        }

    # Warm JIT once outside timing.
    batch, group_ids = _build_interleaved_batch(n_keys=12, rows_per_key=2, cpu_delay_s=0.0)
    batch["gpu_overlap_pause_s"] = 0.015
    warm_sub = slice_batch_inputs(
        batch, [0, 12], table_id_key="table_ids", table_key="tables"
    )
    warm_sub["gpu_overlap_pause_s"] = 0.0
    _ = real_jax_gpu_runner(warm_sub)

    ref_pure_gpu = real_jax_gpu_runner(
        dict(batch, expect_sharded_below=None, gpu_overlap_pause_s=0.0)
    )
    ref_pure_cpu = _toy_physics_numpy(dict(batch, expect_sharded_below=None))

    hybrid = HybridExecutor(
        gpu_fn=real_jax_gpu_runner,
        gpu_devices=(0,),
        cpu_fn=_toy_physics_numpy,
        cpu_pool=shared_cpu_pool,
        gpu_chunk_size=3,
        cpu_chunk_size=1,
        cpu_tail_guard=0,
    )
    res = hybrid.execute(
        batch,
        key_ids=group_ids,
        table_id_key="table_ids",
        table_key="tables",
    )

    assert res.gpu_items > 0 and res.cpu_items > 0
    assert res.route_reason == "hybrid_work_stealing"
    np.testing.assert_allclose(res.output["state"], ref_pure_gpu["state"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res.output["state"], ref_pure_cpu["state"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res.output["readout"], ref_pure_gpu["readout"], rtol=0.0, atol=1e-12)
    assert int(np.count_nonzero(res.output["events"] != ref_pure_gpu["events"])) == 0
    assert int(np.count_nonzero(res.output["events"] != ref_pure_cpu["events"])) == 0
    for i in range(res.n_items):
        np.testing.assert_array_equal(res.output["event_log"][i], ref_pure_gpu["event_log"][i])

    gpu_probe = probe_gpu_exclusivity(device_indices=[0])
    assert gpu_probe.nvidia_smi_available is True
    assert len(gpu_probe.devices) == 1
