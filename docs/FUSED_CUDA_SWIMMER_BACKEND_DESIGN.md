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
| `toolchain.py` | Dynamic CUDA discovery (`CELLS_CUDA_ROOT`, `CUDA_HOME`, `CUDA_PATH`, `sys.prefix` wheel bundles, `/usr/local/cuda*`, `PATH`), SM 8.9 / SM 9.0 architecture profiling, NVCC shared-library compilation (`--fmad=false`/`true`, `-ffp-contract=off`, `--ptxas-options=-v` parsing), and optional in-process NVRTC PTX compilation. |
| `graph_ir.py` | Immutable, JSON-serializable `FusedGraphIR`, static charge/inventory/neutrality verification, fluent parameter transforms, runtime `WorldFieldParams`, 16-knot piecewise degree-5 barycentric `ChebyshevPolicyTable`, counter-based Philox-4x32-10 tape specification & CPU reference generator, L2-aware chunking, multi-GPU shard planning, and vectorized independent CPU auditing (`audit_batch` + `verify_planted_fault`). |
| `codegen.py` | Single fused CUDA C++17 graph emitter producing IEEE-754 hex constant tables, compiled sparse charge and active-cycle evaluators, straight-line non-site reaction blocks, pre-folded covalent site hypercube tables with per-site cofactor rate sums, and deterministic CSR gather tables for zero-atomic warp execution. |
| `kernels/common.cuh` | FMA-immune two-word Kahan EFT (`__dadd_rn`/`__dsub_rn`), degree-6 `log1p(u)` cached-log primitives, Philox-4x32-10 PRNG, buffered proton capacitor, warm-start multi-shaft rotary motor solver, 3D run-and-tumble kinematics, runtime `WorldFieldParams`, `ChebyshevLookup`, and secant `ChannelHeat` (thread & warp). |
| `kernels/chem_graph_thread.cuh` | Coalesced SoA thread-per-cell chemical evaluator with zero large local stack arrays and an algebraic 8-op fused pair kernel when individual site extents are not tracked. |
| `kernels/chem_graph_warp.cuh` | 32-lane SMEM-resident zero-atomic chemical evaluator parallelizing all non-site reactions, site write/erase pairs, reductions, and chemical heat across the warp. |
| `kernels/swimmer_driver.cu` | Batched single-step RHS kernels, on-GPU Philox-4x32-10 tape generation, full multi-step integrators, outer `cudaGraph_t` window capture/launch, `cudaSetDevice` multi-GPU support, and separate CUDA-event timings (`h2d_ms`, `capture_ms`, `kernel_ms`, `d2h_ms`). |
| `engine.py` | Content-addressed compiled `.so` cache, auto-dispatch (`B >= 512` thread-per-cell vs `B < 512` warp-per-cell), L2-aware chunking, cross-key `K x 16` Chebyshev calibration, and `MultiGpuFusedEngine`. |

## Dual-Dispatch Architecture

```text
FusedGraphIR (verified, JSON-serializable, SHA-256 fingerprinted)
   │
   ▼  codegen.py -> fused_graph.cuh (exact hex FP64, zero large thread stack)
   │
   ├── B >= 512: Thread-per-cell (coalesced SoA, L2-aware chunking, MaxL1 carveout)
   │             • Pre-folded pair rates + per-class hypercube cache
   │             • Algebraic 8-op pair fusion + pre-aggregated site cofactor sums (lean mode)
   │
   └── B = 1..256 (auto B < 512): Warp-per-cell (32 lanes/cell, SMEM, warps_per_block = 1)
                 • Parallel pool logs, active cycles, non-site CSR gather, pair gather, heat
                 • Zero atomics, zero register spills, full SM spread on small batches
   │
   ▼  Outer cudaGraph_t window pipeline (issues_per_node = 0 or chunked multi-node)
```

## Numerical Guarantees

1. **FMA-immune two-word Kahan EFT:** Every compensated accumulator (species
   concentrations, bulk pool deltas, reaction/cycle extents, two-word exposure
   `hi + lo`, and heat/work/bath ledgers) uses `__dadd_rn` and `__dsub_rn` so
   `--fmad=true` preserves world free-energy closure to `< 1e-15 pJ` (audit gate
   `< 1e-13 pJ`).
2. **Zero-division cached-log secant heat with explicit exact-log audit mode:**
   In default mode (`exact_log=False`), `(log_x, inv_x)` are refreshed exactly at
   every command-issue boundary and updated per chemistry substep using a
   degree-6 Taylor `log1p(u)` (`|u| < 1e-3`, truncation error `< 1.5e-22`) plus
   a 1-step quadratic-Newton reciprocal update (`O(u^6) < 1e-18`), reusing
   initial pool logs and reciprocals in midpoint flux and secant `ChannelHeat`.
   Setting `exact_log=True` disables all log/reciprocal caching and evaluates
   exact IEEE-754 `log()` everywhere for independent audits.
3. **Zero recompile across runtime field geometries:** Environmental field
   parameters (`WorldFieldParams`, covering both logistic-slope and
   advecting/diffusing Gaussian-plume fields) are passed per launch as kernel
   arguments.

## Eliminating Host Bottlenecks at Multi-GPU Scale

- **Cross-key batched Chebyshev calibration:** `calibrate_chebyshev_tables(keys)`
  runs all `K * 16` constant-bath trajectories in a single batched launch (or
  sharded linearly across GPUs in `MultiGpuFusedEngine`).
- **On-GPU Philox-4x32-10 tape generation:** Counter-based Philox-4x32-10
  generates isotropic 3D launch headings, rotational diffusion azimuths,
  issue-clock OU/Gaussian fluctuations, and sorted Poisson thinning motor marks
  directly in GPU memory with zero host tape preparation or H2D tape transfer,
  matching the pure-CPU reference generator to machine precision.
- **L2-aware batch chunking & multi-GPU sharding:** `plan_l2_batch_chunk` sizes
  thread-per-cell chunks to stay resident inside GPU L2 (`48 MiB` on SM 8.9,
  `50 MiB` on SM 9.0), while `MultiGpuFusedEngine` partitions ensembles across
  `devices=(0, 1, 2, 3)` with explicit `cudaSetDevice` per shard thread.

## Admission and Refusal Discipline

- No silent CPU fallback: constructing `FusedCudaEngine` without a discoverable
  CUDA toolkit or runtime GPU raises `CudaToolchainError`.
- Invalid graphs (charge imbalance, moiety inventory imbalance, negative rates,
  non-site reactions touching the covalent site hypercube, or non-contiguous
  site classes) are refused statically by `FusedGraphIR.verify()` before codegen.
- Invalid refinement clocks (`4 * physics % bath != 0`), missing imposed
  schedules or Chebyshev lookup tables, and out-of-range device IDs raise
  explicit errors.
- Independent CPU accounting (`FusedGraphIR.audit_batch`) is always timed
  separately from GPU execution and verified fail-closed via
  `verify_planted_fault`.
