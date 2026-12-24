# Hybrid CPU+GPU Execution & Cross-Project Runtime Contracts

**Module:** `src/cells/execution/hybrid.py`  
**Tests:** `tests/unit/test_hybrid_executor.py`  
**Scope:** Project-agnostic heterogeneous CPU+GPU orchestration and standardized GPU/hybrid
verification, fingerprinting, auditing, and benchmarking contracts shared across every Cells
model family.

---

## 1. Purpose and Design Principles

Modern Cells hosts combine one or more GPUs with dozens to hundreds of CPU cores (for example,
1x NVIDIA L4 + 32 x86 cores on a local workstation, up to 4x NVIDIA GH200 + 288 Grace CPU cores
per node on JUPITER). Without a shared heterogeneous execution layer, each project ends up
re-implementing multiprocessing setup, core affinity, chunk slicing, table remapping, audit
separation, seed guards, and benchmark reporting inconsistently.

`cells.execution.hybrid` provides one open-source, model-agnostic execution layer that every
Cells workload — whole-cell models, resolved surface tissues, continuum grids,
`cells.execution.vector_windows`, `cells.execution.live_session.LiveMotorSession`, fused CUDA
kernels, and passive `cells.records.spatial_replay` (`@3`) packaging — composes via plain
callables and duck-typed protocols with zero eager JAX/CUDA imports.

Core invariants:

1. **CUDA/JAX-safe multiprocessing:** CPU workers always launch via
   `multiprocessing.get_context("spawn")`, never `fork()` after CUDA or JAX initialization.
2. **Normal priority, deterministic contention control:** workers never alter `nice`
   (`nice == 0`), enforce single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`,
   `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, matching D190), disable
   bytecode writes (`PYTHONDONTWRITEBYTECODE=1`), and pin 1-to-1 via `os.sched_setaffinity`.
3. **Explicit core reservation:** host cores are partitioned deterministically from the process's
   current affinity mask (`os.sched_getaffinity(0)`) into GPU host-submission cores
   (`reserved_per_gpu * n_gpus`), optional async-pipeline cores (`reserved_for_async`), and
   dedicated 1-to-1 CPU worker cores.
4. **Zero silent fallbacks or unmeasured zeros:** invalid clocks, out-of-bounds table indices,
   mutated-spec seeds, omitted `study` audit inputs, extrapolated benchmarks, and background task
   exceptions all fail closed with `ConfigError` or the original worker exception.

---

## 2. Architecture Overview

```mermaid
flowchart LR
    IN["Batch Inputs (0..N-1) + Tables (0..K-1)"] --> VAL["Pre-Dispatch Validation + Logical Unit Partition"]
    VAL -->|"N <= cpu_only_below"| CPUONLY["CpuPoolBackend (spawn, 1-to-1 pinned)"]
    VAL -->|"N > cpu_only_below"| DEQ["Thread-Safe Deque of Atomic Logical Units"]

    DEQ -->|"popleft: large saturated chunks"| GPU0["GPU Coordinator 0 (reserved host cores)"]
    DEQ -->|"popleft: large saturated chunks"| GPUN["GPU Coordinator d (multi-GPU)"]
    DEQ -->|"popright: small chunks while remaining > cpu_tail_guard"| CPU["CPU Coordinator -> CpuPoolBackend"]

    GPU0 --> SLICE["slice_batch_inputs + remap_local_tables (0..K_sub-1)"]
    GPUN --> SLICE
    CPU --> SLICE

    SLICE --> OUT["Exact 0..N-1 Reassembly + HybridBatchResult Provenance"]
    GPU0 -.->|"async post-chunk"| PIPE["AsyncPipelineOverlap (audit / prep / spatial_replay @3)"]
    CPU -.->|"async post-chunk"| PIPE
    PIPE -->|"fail-closed drain"| OUT
```

### 2.1 Core Allocation and `CpuPoolBackend`

- `allocate_cpu_cores(...)` inspects `os.sched_getaffinity(0)` (never assuming all host CPUs are
  available inside a cgroup/Slurm allocation) and returns a `CoreAllocation` splitting
  `available_cores` into **strictly disjoint** `reserved_gpu_cores`, `reserved_async_cores`, and
  `worker_cores` (enforced unconditionally in `CoreAllocation.__post_init__`, along with
  duplicate-core and out-of-affinity checks). When GPU/async
  reservations consume all available cores, `strict_affinity=True` fails closed with `ConfigError`
  (unless `allow_zero_workers=True` with `n_workers=None`), while `strict_affinity=False` degrades
  cleanly to `worker_cores=()` (GPU-only) rather than overlapping a reserved core.
- Caller-supplied external `CpuPoolBackend` and `AsyncPipelineOverlap` instances passed into
  `HybridExecutor` are validated for strict pairwise core disjointness across `worker_cores`,
  `reserved_gpu_cores`, and actual pinned async cores (including process-backed async workers),
  failing closed with `ConfigError` on any overlap or contradictory core arguments.
- `CpuPoolBackend` creates a `ProcessPoolExecutor` under `mp.get_context("spawn")` while
  temporarily applying a locked CPU-only spawn environment under `_SPAWN_ENV_LOCK`
  (`JAX_ENABLE_X64=1` unless parent explicitly opted out without enabling JAX x64,
  `JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORM_NAME` cleared, single-threaded
  BLAS/OpenMP, and `PYTHONDONTWRITEBYTECODE=1`) and synchronizing eager worker startup via a
  crash-safe filesystem handshake (zero `multiprocessing.Barrier`/`Condition`, so partial
  multi-worker initializer failures never deadlock) before always restoring parent `os.environ` in
  `finally:`. Concurrent non-pool threads reading `os.environ` during cold startup may briefly
  observe the CPU-only worker settings until startup finishes. Every child inherits x64 and
  CPU-only isolation before Python imports `__main__`. The module-level worker initializer:
  1. clamps BLAS/OpenMP environment variables and active `threadpoolctl` pools to `1` thread;
  2. when `jax` is already loaded in the worker, enforces `jax.config.update("jax_enable_x64",
     True)` and verifies a real float64 round-trip (`1.0 + 1e-12 != 1.0`, `0.0` drift), failing
     closed with `RuntimeError` if float64 is unavailable (with zero eager `jax` import otherwise);
  3. pops one dedicated core ID from a spawn-context queue and pins via `os.sched_setaffinity`;
  4. optionally invokes a caller-provided `worker_init(*worker_initargs)` once per worker and
     exposes the resulting state via `get_worker_state()` and `get_worker_core()`.
- `probe_workers(timeout_s=15.0, verify_jax_x64=False)` synchronizes all workers concurrently via
  a crash-safe per-probe filesystem handshake and returns a `WorkerProbeReport` verifying distinct
  worker PIDs, 1-to-1 affinity matching `worker_cores`, `nice == 0`, single-threaded BLAS/OpenMP,
  reserved core sets, and per-worker `jax_imported` / `jax_x64_enabled` status (`None` when `jax`
  is not loaded unless `verify_jax_x64=True`). When a parent explicitly opts into
  `JAX_ENABLE_X64=0` and runs JAX in float32, `all_jax_x64_enabled` and `healthy` both report
  `False` (fail-closed for Cells float64 precision).
- `CpuPoolBackend` implements a context manager and idempotent `close()` with deterministic
  queue teardown so worker exceptions leave zero zombie processes or hung queues.

### 2.2 Dynamic Work-Stealing `HybridExecutor`

Incoming rows `0..N-1` are partitioned into atomic `LogicalUnit` records via
`partition_logical_units(N, group_ids=...)`. Interleaved rows sharing a logical key, replicate,
or world ID stay grouped inside one unit and never split across devices.

Two complementary dispatch paths share the same pre-validation and reassembly pipeline:

1. **Small-batch CPU routing (`cpu_only_below`):** when `N <= cpu_only_below` and CPU workers
   are configured, the entire batch routes straight to `CpuPoolBackend` (`gpu_items == 0`,
   `route_reason="cpu_only_below"`), keeping GPUs free for saturated waves.
2. **Simultaneous GPU + multi-CPU deque work-stealing:**
   - Each active GPU device runs in its own coordinator thread (supporting both 1x L4 and
     multi-GPU nodes via `gpu_runners=[(dev_id, fn), ...]` or `gpu_fn` + `gpu_devices`).
   - Each GPU coordinator pre-claims one opening saturated chunk (`gpu_chunk_size` units or
     rows) from the **left** end (`popleft`) so fast CPU threads cannot starve the first GPU
     wave or breach the tail guard on startup.
   - The CPU coordinator steals small chunks (`cpu_chunk_size`, default `1` logical unit) from
     the **right** end (`pop`) while remaining queued work strictly exceeds `cpu_tail_guard`.
   - Once remaining queued work drops to `<= cpu_tail_guard` (measured in logical units or rows),
     CPU workers stop stealing so slower CPU units never create a straggler tail after the GPU
     finishes.
   - If any GPU coordinator, CPU worker, or async audit/packaging task raises, a shared
     cancellation event immediately clears the deque, cancels pending futures, joins all threads
     and workers cleanly without deadlock, and re-raises the original exception.

`reassemble_batch_outputs(...)` restores arrays, nested mappings of arrays/sequences/`None`,
lists, and tuples to exact original row order `0..N-1` (even for interleaved multi-key inputs),
failing closed on duplicate, missing, or mismatched-shape/dtype chunks. `HybridBatchResult`
records per-item `executed_by` (`"gpu"` / `"cpu"`), `device_or_core`, `gpu_items`, `cpu_items`,
`gpu_wall_ms`, `cpu_wall_ms`, **true outer whole-call `total_wall_ms`** (measured across the
entire `execute()` call, never `max()` across serial chunks), `audit_ms`, `prep_ms`, `pack_ms`,
`overlap_saved_ms`, `worker_cores`, `reserved_cores`, and `route_reason`.

### 2.3 Local Table & State Sharding

`remap_local_tables(tables, table_ids, row_indices, active_mask=...)` extracts only the unique
global tables referenced by `row_indices` (`K_sub <= K`) in deterministic ascending index order,
builds compact `local_table_ids` in `0..K_sub-1`, and returns a `LocalTableSlice(tables,
local_table_ids, global_table_indices)`. Out-of-bounds `table_ids` (`< 0` or `>= K`) or
mismatched array shapes fail closed with `ConfigError` before any dispatch.

`slice_batch_inputs(inputs, row_indices, table_id_key=..., table_key=...)` applies one canonical
row permutation/slice to every row-dependent input — NumPy arrays, JAX arrays (`jax.Array`,
detected without eagerly importing `jax`), `list`/`tuple` sequences, `table_ids`, and
`table_active_mask_key` (even when `per_item_keys` is specified) — and remaps local tables
automatically per GPU chunk and per CPU worker unit, eliminating cross-process serialization of
unreferenced tables. Ambiguous array/sequence types and conflicting `shared_keys` / `per_item_keys`
/ table key declarations fail closed with `ConfigError`.

### 2.4 Pipelined Async Overlap (`AsyncPipelineOverlap`)

`AsyncPipelineOverlap` overlaps independent host work with active GPU execution:

- **Backends:** bounded dedicated host threads (`backend="thread"`, optionally thread-pinned to
  `reserved_async_cores` on Linux without touching the main thread's affinity) or a dedicated
  spawned `CpuPoolBackend` (`backend="process"`) on `reserved_async_cores`.
- **Categories:** `submit_audit`, `submit_prep`, `submit_pack`, `submit_gated_pack`, and passive
  `submit_spatial_replay_write` (which lazily invokes `cells.records.spatial_replay.write` for
  `@3` experiment packages without importing `spatial_replay` eagerly).
- **Backpressure, audit-verdict gating & fail-fast error propagation:** bounds concurrent tasks via
  `max_in_flight`, records `audit_ms`, `prep_ms`, `pack_ms`, `drain_wait_ms`, `submit_wait_ms`, and
  `overlap_saved_ms`. Audit callbacks returning a failing verdict (`AuditReport`,
  `ClassAuditReport`, mapping, object with `passed=False`, or bare `False`) immediately fail closed
  with `AuditFailedError` (carrying `.report`) across inline, thread, and process modes. Any
  background or batch failure signals both in-process events and a per-generation cross-process
  cancellation sentinel checked pre-execution and pre-commit (staged atomic rename in
  `submit_spatial_replay_write`), halting remaining chunks and aborting staged or queued packs with
  zero published packages. `AsyncTaskHandle.cancel()` and `handle.future.cancel()` synchronize
  atomically with staged-pack promotion so a cancelled handle never runs and an already-promoted
  handle honestly returns `False`. Unobserved background exceptions surface on `wait()`, `drain()`,
  `close()`, or normal `__exit__()` without double-raising the same already-observed upstream
  error across `wait(h_pack)` + `drain()` or under thread preemption.

---

## 3. Standardized Cross-Project GPU/Hybrid Engineering Contracts

Every Cells GPU or hybrid driver can inherit four standardized contracts directly from
`cells.execution.hybrid`:

### 3.1 Strict Pre-Launch Validation (`validate_clock_and_batch_inputs`)

Runs on host before any device allocation or kernel launch, failing closed with `ConfigError`:

- **Clock commensurability:** verifies strict positive integers `base_substeps`, `physics_refine`,
  `bath_refine`, `chemistry_refine` and enforces
  `(base_substeps * physics_refine) % bath_refine == 0` with `exchange_ticks >= 1` (explicitly
  rejecting invalid ratios such as `base_substeps=4, physics_refine=1, bath_refine=8` that would
  truncate to `0` exchange ticks under floor division).
- **Horizon & batch dimensions:** requires positive finite `horizon_s` and/or positive integer
  `n_steps`, and positive integer `batch_size`.
- **Exact shapes, finiteness, policies, and table bounds:** verifies exact array shapes
  `(N, ...)`, rejects `NaN`/`Inf`, checks every active policy's required inputs (such as imposed
  control tapes or lookup tables), and validates `0 <= table_ids < n_tables` for every active
  table-driven row.

### 3.2 Complete Compiler-Input Fingerprinting & Seed Provenance Guard

- `compute_compiler_fingerprint(compiler_inputs, exclude_runtime_keys=...)` computes a tagged
  canonical SHA-256 over all compiler-entering scalars, booleans, flags, strings, tables,
  reactions, dataclasses, `.to_dict()` specs, and arrays. Arrays and floats are hashed from
  canonical little-endian dtype, shape, and raw IEEE-754 bit patterns so `+0.0` vs `-0.0`,
  `float32` vs `float64`, and distinct NaN payloads produce distinct digests. Declared runtime
  world/environment keys (top-level keys or dotted nested paths) are stripped so one compiled
  binary serves all runtime fields. Unsupported object types fail closed instead of hashing
  non-deterministic `repr()` strings.
- `SeedProvenance(seed_kind, spec_fingerprint, seed_hash, label)` +
  `verify_seed_provenance(seed_provenance, current_spec_fingerprint, allow_shared_start=False)`:
  - refuses silent reuse of a `"stationary_rest"` seed on any mutated model spec
    (`spec_fingerprint != current_spec_fingerprint`), even if `allow_shared_start=True`;
  - permits cross-spec reuse only when `seed_kind == "shared_start"` AND
    `allow_shared_start=True`, returning a `SeedVerificationResult` that explicitly records
    `cross_spec_shared_start=True`.

### 3.3 `study` vs `quick` Audit Separation & Cancelling-Fault Self-Checks

Under the first-law sign convention `bath_work = delta_internal_energy + heat`:

- `evaluate_trajectory_audit(trajectories_by_class, mode="study" | "quick", ...)` audits every
  trajectory class (`donors`, `calibration`, `withheld`, `scored`, or any custom class set):
  - **`mode="study"`:** refuses missing `expected_classes`, validates exact dimensions, real numeric
    dtypes, and paired optional inputs before any arithmetic (never broadcasting dropped rows or
    accepting non-finite / negative reserve ratios), and requires full `reaction_extents`
    (plus `cycle_work_weights` or `reconstruct_bath_work_fn`), conservation inputs, and
    `min_reserve_ratio` on **every** class — catching reserve dips on calibration trajectories as
    well as scored trajectories. Boundary work is reconstructed independently from integrated
    extents rather than trusting device-reported bath work alone. Reports (`AuditReport`,
    `ClassAuditReport`) use plain `dict` mappings so they pickle cleanly across process-backed
    audit workers.
  - **`mode="quick"`:** explicitly reports omitted checks with `status="unmeasured"` and
    `value=None` (never silently `0.0`).
- `run_cancelling_fault_self_check(...)` executes two non-vacuous planted faults against a clean
  `study` baseline:
  1. adds equal cancelling `+eps` perturbations to both `reported_heat` and `reported_bath_work`
     (confirming naive reported energy balance passes while independent boundary-work
     reconstruction and reconstructed energy balance fail);
  2. injects a synthetic reserve violation (`synthetic_reserve_ratio < min_reserve_threshold`,
     targeting `"calibration"` when present) and confirms detection.

### 3.4 Honest Matched Full-Horizon Benchmarking & GPU Exclusivity

- `BenchmarkBreakdown` is a frozen record storing `horizon_s`, `batch_size`, `cold_compile_ms`,
  `warm_compile_ms`, `prep_ms`, `h2d_ms`, `kernel_ms`, `d2h_ms`, `audit_ms`, `total_wall_ms`,
  `peak_rss_mib`, `exclusivity_verified`, `active_gpu_processes`, and `is_extrapolated=False`.
  `validate_for_report()` fails closed on `is_extrapolated=True`, non-finite or negative values,
  `total_wall_ms < stage_ms` (including `total_wall_ms < kernel_ms`), missing exclusivity, or
  contradictory `exclusivity_verified=True` with `active_gpu_processes > 1`.
- `probe_gpu_exclusivity(device_indices=None)` runs `nvidia-smi` cleanly (handling missing
  `nvidia-smi` on CPU-only hosts without crashing) to report compute processes, GPU utilization,
  and whether the selected device(s) are uncontended.

---

## 4. Integration Across Cells Execution Surfaces

All integrations use duck-typed callables so `cells.execution.hybrid` has zero coupling to
model-specific or optional CUDA/replay modules:

| Cells Surface | How It Composes with `cells.execution.hybrid` |
| --- | --- |
| `cells.execution.vector_windows` | Wrap vmapped window execution as `gpu_fn(chunk_inputs, device_id)`; partition worlds by `group_ids` (cohorts or replicate keys); route small batches (`N <= cpu_only_below`) to `CpuPoolBackend`; overlap host observation checks via `AsyncPipelineOverlap`. |
| `cells.execution.live_session.LiveMotorSession` | Run independent live-session ensembles across `HybridExecutor` with one-time per-worker session template setup via `worker_init`, while pre-validating event-grid clocks with `validate_clock_and_batch_inputs` and protecting seeds with `verify_seed_provenance`. |
| Whole-cell, tissue, and continuum grids | Compute executable cache keys via `compute_compiler_fingerprint(..., exclude_runtime_keys=...)` so one compiled artifact serves all runtime environments; shard per-case lookup tables with `slice_batch_inputs` / `remap_local_tables`. |
| Fused CUDA backends | Pass one bound device launcher per GPU via `gpu_runners=[(dev, launcher), ...]`; overlap independent host conservation/energy audits (`evaluate_trajectory_audit(..., mode="study")`) and `run_cancelling_fault_self_check` while GPUs integrate subsequent chunks; verify exclusivity with `probe_gpu_exclusivity` and record full-horizon timings with `BenchmarkBreakdown`. |
| Passive `RecordingPolicy` / `cells.records.spatial_replay` (`@3`) | Pass a host-side `pack_fn` or schedule `AsyncPipelineOverlap.submit_spatial_replay_write(...)` after chunk D2H transfer; passive recording never feeds back into integration and fails closed on `drain()` if validation refuses a package. |

---

## 5. Verification Plan

`tests/unit/test_hybrid_executor.py` verifies all requirements in under 15 seconds cold on CPU
(Tier 1 budget) and additionally exercises real JAX/CUDA execution when an NVIDIA GPU is present:

1. Core allocation, distinct spawned worker PIDs, 1-to-1 `sched_setaffinity`, reserved GPU and
   async cores, `nice == 0`, single-threaded BLAS/OpenMP, and one-time `worker_init`.
2. Simultaneous GPU (real JAX/CUDA on GPU when available, plus deterministic multi-device
   simulator on CPU) and pinned multi-CPU execution on interleaved multi-key batches with local
   table remapping (`0..K_sub-1`), verifying exact floating-point parity against pure-GPU and
   pure-CPU baselines, exact `0..N-1` ordering, and zero discrete event diffs.
3. Small-batch `cpu_only_below` routing (`gpu_items == 0`).
4. `cpu_tail_guard` straggler protection keeping slow CPU workers off the protected tail.
5. Fail-closed propagation of GPU coordinator, CPU worker, and async audit exceptions with zero
   deadlocks or zombie workers.
6. `AsyncPipelineOverlap` concurrent overlap of audit, prep, and passive replay-write callbacks
   with `overlap_saved_ms > 0`, bounded `max_in_flight` backpressure, and fail-closed `drain()`.
7. All four cross-project contracts: pre-launch clock `(4*1)%8 != 0` and shape/OOB refusals,
   compiler fingerprint stability/sensitivity + `SeedProvenance` guards, `study` vs `quick` audit
   separation (`None`/`unmeasured` never `0.0`) + calibration reserve dips + cancelling `+eps`
   self-checks, and `BenchmarkBreakdown` + `probe_gpu_exclusivity`.
