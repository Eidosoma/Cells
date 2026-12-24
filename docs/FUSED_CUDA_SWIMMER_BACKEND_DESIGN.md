# Fused Graph-to-CUDA Swimmer Execution Backend

## Overview

`cells.execution.cuda_fused` lowers a flat, declarative, self-verifying
chemical-mechanical-motor-field specification (`FusedGraphIR`) into **one fused
CUDA C++17 kernel** instead of dispatching $N$ reactions as separate CUDA Graph
nodes or per-step Python/JAX calls. It preserves strict IEEE-754 FP64
conservation, exact world free-energy closure, and explicit fail-closed
refusals while delivering high-throughput ensemble execution on Ada (`SM 8.9`,
L4) and Hopper (`SM 9.0`, GH200) GPUs.

## Package Layout

| Module | Responsibility |
| --- | --- |
| `toolchain.py` | Dynamic CUDA discovery (`CELLS_CUDA_ROOT`, `CUDA_HOME`, `CUDA_PATH`, `sys.prefix` wheel bundles, `/usr/local/cuda*`, `PATH`), SM 8.9 / SM 9.0 architecture profiling, NVCC shared-library compilation (`--fmad=false`/`true`, `-ffp-contract=off`, non-double-counted `--ptxas-options=-v` parsing), and optional in-process NVRTC PTX compilation. |
| `graph_ir.py` | Immutable, JSON-serializable `FusedGraphIR`, static finiteness/bounds/charge/inventory/consistency verification, fluent parameter transforms, runtime `WorldFieldParams`, 16-knot piecewise degree-5 barycentric `ChebyshevPolicyTable`, unified 4-tier `RecordingPolicy`, counter-based Philox-4x32-10 tape specification & fail-closed CPU generator, SM-wave-aligned L2/VRAM chunking, multi-GPU shard planning, and independent CPU auditing (`audit_batch` with `mode='study'|'quick'` + cancelling-fault `verify_planted_fault`). |
| `codegen.py` | Single fused CUDA C++17 graph emitter (`render_graph_header` / atomic `emit_graph_header`) with sanitized comment tokens, IEEE-754 hex constant tables, compiled sparse charge and active-cycle evaluators, straight-line non-site reaction blocks, pre-folded covalent site hypercube tables with per-site cofactor rate sums, and deterministic CSR gather tables for zero-atomic warp execution. |
| `kernels/common.cuh` | FMA-immune two-word Kahan EFT (`__dadd_rn`/`__dsub_rn`), degree-6 `log1p(u)` cached-log primitives, Philox-4x32-10 PRNG, buffered proton capacitor, warm-start multi-shaft rotary motor solver (with optional `omega`/`spin` extraction), 3D run-and-tumble kinematics, runtime `WorldFieldParams`, fail-closed `ChebyshevLookup`, and secant `ChannelHeat` (thread & warp). |
| `kernels/chem_graph_thread.cuh` | Coalesced SoA thread-per-cell chemical evaluator with zero large local stack arrays and an algebraic 8-op fused pair kernel when individual site extents are not tracked. |
| `kernels/chem_graph_warp.cuh` | 32-lane SMEM-resident zero-atomic chemical evaluator parallelizing all non-site reactions, site write/erase pairs, reductions, and chemical heat across the warp. |
| `kernels/swimmer_driver.cu` | RAII-guarded batched single-step RHS kernels, fail-closed on-GPU Philox-4x32-10 tape generation, full multi-step integrators with statically-gated unwrapped rotor-phase accumulation (`ACCUM_PHASES`) and decimated viz/switch output, thread-local `cudaGraph_t` window capture (`cudaStreamCaptureModeThreadLocal`), `cudaSetDevice` multi-GPU support, device property query (`cells_cf_get_device_info`, including `max_optin_smem_bytes` from `sharedMemPerBlockOptin`), and separate CUDA-event timings (`h2d_ms`, `capture_ms`, `kernel_ms`, `d2h_ms`). |
| `engine.py` | Atomic header-content-hashed `.so` cache, thread-safe per-device `CudaDeviceInfo` caching (including `max_optin_smem_bytes`), pre-launch clock & shape validation, dynamic SM-aware auto-dispatch (`auto_warp_max_batch = min(1024, 16 * sm_count)`, `896` fallback when `sm_count is None`), SM-wave-aligned chunking with local Chebyshev table remapping, unified 4-tier recording API, fixed-motor-history Chebyshev calibration (`CLOSED_LOOP` donors + 15 off-center `IMPOSED_SCHEDULE` knots), and `MultiGpuFusedEngine` (with per-device heterogeneous thresholds). |

## Dual-Dispatch Architecture

```text
FusedGraphIR (verified, JSON-serializable, SHA-256 + rendered-header fingerprinted)
   │
   ▼  codegen.py -> fused_graph.cuh (sanitized, exact hex FP64, zero large thread stack)
   │
   ├── B > auto_warp_max_batch: Thread-per-cell (coalesced SoA, SM-wave-aligned chunking, MaxL1 carveout)
   │             • Pre-folded pair rates + per-class hypercube cache
   │             • Algebraic 8-op pair fusion + pre-aggregated site cofactor sums (lean mode)
   │
   └── B <= auto_warp_max_batch: Warp-per-cell (32 lanes/cell, SMEM, warps_per_block = 1)
                 • Dynamic SM-aware crossover: min(1024, 16 * sm_count)
                   (928 on 58-SM Ada, 1024 on 132-SM Hopper, 896 fallback without runtime sm_count)
                 • Parallel pool logs, active cycles, non-site CSR gather, pair gather, heat
                 • Zero atomics, zero register spills, full SM spread on small/medium batches
   │
   ▼  Outer cudaGraph_t window pipeline (cudaStreamCaptureModeThreadLocal)
```

## Unified 4-Tier Recording Contract

`FusedCudaEngine.run_trajectories` and `MultiGpuFusedEngine.run_trajectories`
implement the neutral 4-tier recording contract (`RecordingPolicy`,
`tier="endpoint" | "study" | "viz" | "forensic"`, with aliases
`recording="off" | "viz" | "full"`):

| Tier | Alias | Extents | Per-Frame D2H | Notes |
| --- | --- | --- | --- | --- |
| `endpoint` | `off` | Off | None (`0 B`) | Endpoint state + minima only; omitted ledger fields explicitly flagged in `metadata["unmeasured_fields"]`. |
| `study` | `off` (default) | On | None (`0 B`) | Production sweep tier: endpoint + integrated reaction/cycle extents for independent study audits. |
| `viz` | `viz` | `base_tier` | Decimated (`<= 2%` forensic) | On-device decimation at `viz_stride` / `viz_hz` over compact `viz_channels` / `channel_mask`, plus compact discrete motor-switch timestamps (`viz_switches`) and optional statically-gated unwrapped `rotor_phase[0..N-1]` & `body_roll`. |
| `forensic` | `full` | On | Full 160 Hz | Full per-frame state/observation dump for refinement convergence and deep audits. |

- **0-ULP Physics & RNG Invariance:** Recording and optional rotor-phase
  accumulation never feed back into physical integration or RNG streams;
  identical batches produce bitwise-identical endpoints across all 4 tiers.
- **Zero Cost When Off:** `accumulate_rotor_phases=True` is refused under
  `tier in ("endpoint", "study")` and statically gated via
  `template <..., bool ACCUM_PHASES>` so off-mode kernels incur zero extra
  state, registers, or FLOPs.
- **Two-Pass Hero Replay Ready:** Any subset of batch indices replayed from its
  initial state/seed/tapes under `tier="viz"` or `"forensic"` reproduces Pass-1
  `tier="study"` / `"endpoint"` endpoints bit-for-bit.

## Numerical Guarantees

1. **FMA-immune two-word Kahan EFT:** Every compensated accumulator (species
   concentrations, bulk pool deltas, reaction/cycle extents, two-word exposure
   `hi + lo`, unwrapped rotor phases, and heat/work/bath ledgers) uses
   `__dadd_rn` and `__dsub_rn` so `--fmad=true` preserves world free-energy
   closure to `< 1e-15 pJ` (audit gate `< 1e-13 pJ`).
2. **Zero-division cached-log secant heat with explicit exact-log audit mode:**
   In default mode (`exact_log=False`), `(log_x, inv_x)` are refreshed exactly at
   every command-issue boundary and updated per chemistry substep using a
   degree-6 Taylor `log1p(u)` (`|u| < 1e-3`, truncation error `< 1.5e-22`) plus
   a 1-step quadratic-Newton reciprocal update (`O(u^6) < 1e-18`), reusing
   initial pool logs and reciprocals in midpoint flux and secant `ChannelHeat`.
   Setting `exact_log=True` disables all log/reciprocal caching and evaluates
   exact IEEE-754 `log()` everywhere for independent audits.
3. **Zero recompile across runtime field geometries:** Environmental field
   parameters (`WorldFieldParams` with explicit `WorldFieldMode`:
   `GAUSSIAN_PLUME = 0`, `LOGISTIC_SLOPE = 1`, `CONSTANT = 2`) are passed per
   launch as kernel arguments. Initial bath concentration vs world field base is
   resolved once on host (`resolve_world_and_bath`, failing closed on
   contradictory overrides) and evaluated consistently at launch and every
   exchange across all signs (`-1, 0, +1`), using an overflow-safe sigmoid on
   both host and device for arbitrarily steep logistic slopes.
4. **Authoritative motor proposal-rate thinning bound & tagged precomputed tapes:**
   One validated positive `proposal_bound_rate_s` (`resolve_proposal_bound_rate`,
   defaulting via exact `default_motor_bound_rate(base_entry, bias)` so
   `command <= bound` matches identically on host and device) is threaded
   consistently across Philox mark generation, device switch acceptance
   (`SwimmerBody::switch_shaft`), and event threshold diagnostics. Precomputed
   motor-event tapes (`PrecomputedTapes` from `generate_tapes_gpu` /
   `generate_tapes_philox_cpu` or dict inputs) carry `"bound_rate_s"`, and
   untagged precomputed replay without an explicit bound or `tape_spec` fails
   closed (`ValueError`).

## Eliminating Host Bottlenecks at Multi-GPU Scale

- **Fixed-motor-history batched Chebyshev calibration:**
  `calibrate_chebyshev_tables(keys)` batches all `K` uniform donors
  (`sign=0`, `CLOSED_LOOP` at the center knot), reuses each donor directly as
  the center knot, and runs all `K * 15` off-center knots (plus optional
  withheld validation levels) in one batched `IMPOSED_SCHEDULE` launch imposing
  each donor's fixed command schedule.
- **On-GPU Philox-4x32-10 tape generation alongside external tapes:**
  Counter-based Philox-4x32-10 generates isotropic 3D launch headings,
  rotational diffusion azimuths, issue-clock OU/Gaussian fluctuations, and
  sorted Poisson thinning motor marks directly in GPU memory with zero host
  tape preparation, while external precomputed event tapes remain first-class
  across chunking, multi-GPU sharding, and all 4 recording tiers.
- **Duration- & recording-tier-aware SM-wave chunking & optional command schedules:**
  `plan_l2_batch_chunk` combines L2 working-set alignment (`sm_count * tpb`) with
  full per-cell VRAM accounting over simulation horizon (`seconds` / `n_issues` /
  `n_frames`) and `RecordingPolicy` tier (`endpoint`, `study`, `viz`, `forensic`),
  shrinking chunks safely below one SM wave when forensic frames require it while
  keeping `endpoint`/`study` batches like `B = 11,136` on 24 GiB L4 at 1 launch.
  Per-issue command-schedule buffers (`proposed` / `applied`) are allocated only
  when requested (`record_command_schedules=True`, forensic tier, or Chebyshev
  calibration). Both chunking and `MultiGpuFusedEngine` preserve key locality,
  remap `chebyshev_tables` locally per chunk/device (`0..K_sub-1`), reassemble
  outputs in exact original row order, and report true outer whole-call `wall_ms`.

## Admission and Refusal Discipline

- No silent CPU fallback: constructing `FusedCudaEngine` without a discoverable
  CUDA toolkit or runtime GPU raises `CudaToolchainError`.
- Invalid graphs (`NaN`/`inf`, non-positive `outside`/`share`, charge/inventory
  imbalance, negative rates, non-contiguous IDs, inverted `[write_first, write_end)`,
  missing or in-site cofactors, mismatched write/erase endpoints or cofactors,
  out-of-class site endpoints / negative class-local indices, OOB modifier
  `shaft`/`gate_id`, `n_classes == 0`, malformed/non-rank-2 `km`/`sat_index`
  saturation tables or cycle saturation mismatches, or lowered-array mismatches)
  are refused statically by `FusedGraphIR.verify()` and defensively by `codegen.py`.
- Invalid refinement clocks (`(4 * physics) % bath != 0`), contradictory `world`
  vs `bath_uM` overrides, non-positive or undersized `proposal_bound_rate_s`,
  mismatched array shapes (`bath_uM`, `imposed`, `levels`, `table_ids`,
  `precomputed_tapes`, `chebyshev_tables`, `tape_spec`), GPU Chebyshev
  out-of-bounds queries (`err_code = 21`), runtime command rates exceeding the
  thinning bound (`err_code = 22`), and Philox `max_marks_per_shaft` / `int32`
  overflows fail closed with explicit errors and zero CUDA resource leaks.
- Independent CPU accounting (`FusedGraphIR.audit_batch`) strictly validates all
  array ranks, batch sizes, and column bounds before arithmetic (refusing
  implicit NumPy broadcasting), requires finite positive minima (`minimum_energy_ratio`,
  `minimum_biochemical_uM`) and non-negative reserves directly in `passed`,
  reconstructs bulk-pool increments and boundary work from `final_cycles` +
  `final_extents` under `mode="study"` (catching cancelling `heat + bath` faults),
  explicitly marks omitted checks under `mode="quick"`, and is timed separately
  from GPU runs.
