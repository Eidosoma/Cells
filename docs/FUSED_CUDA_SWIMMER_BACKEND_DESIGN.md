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
| `hooks.py` | Neutral Hook A–D IR specifications (`IonReadoutMode`, `CoupledActivityFallbackMode`, `CoupledActivityLutSpec`, `StokesPivotSpec`, `DiscreteJumpSpec`, `SwitchRingSpec`, `DirectionTapeBundle`), canonical binary `.npy` sidecar serialization & SHA-256 tamper verification, static validators, unified error codes (`24..29`, `-12..-14`), and independent CPU reference evaluators (3D Horner, analytic pair / exact `3^K` contact patch, 5×5 Cholesky Newton, `SO(3)` Rodrigues / Shepperd quaternion / geodesic parallel transport, SplitMix64, hybrid discrete-jump midpoint stepper, `StreamingRefreshQueueCpu`, Lewis–Shedler thinning, and reversible switch / direction-tape replay). |
| `graph_ir.py` | Immutable, JSON-serializable `FusedGraphIR` (with optional `coupled_activity_lut`, `stokes_pivot`, `discrete_jumps`, `switch_rings` hooks and `.npy` sidecar I/O), `PolicyMode` (`0..5`, adding `REVERSIBLE_MARK_SWITCH = 4` and `IMPOSED_DIRECTION_TAPE = 5`), static finiteness/bounds/charge/inventory/consistency verification, fluent parameter transforms, runtime `WorldFieldParams`, 16-knot piecewise degree-5 barycentric `ChebyshevPolicyTable`, unified 4-tier `RecordingPolicy`, counter-based Philox-4x32-10 tape specification & fail-closed CPU generator (unidirectional and optional reversible entry+exit `exit_bound_rate_s`), SM-wave-aligned L2/VRAM chunking (accounting for Hook A global LUT, Hook C SoA state, and Hook D read-only tables + `StreamingRefreshQueue`), multi-GPU shard planning, and independent CPU auditing (`audit_batch` with `mode='study'|'quick'`, Hook B mechanical power closure, Hook D switch-ring work/heat closure, + cancelling-fault `verify_planted_fault`). |
| `codegen.py` | Single fused CUDA C++17 graph emitter (`render_graph_header` / atomic `emit_graph_header`) with sanitized comment tokens, IEEE-754 hex constant tables, compiled sparse charge and active-cycle evaluators, straight-line non-site reaction blocks, pre-folded covalent site hypercube tables with per-site cofactor rate sums, deterministic CSR gather tables, Hook A–D `constexpr` & compact `__constant__` tables (`[1]` sentinels when disabled; never embeds Hook A LUT or Hook D lookup-table float payloads as C++ text), and strict `<= 52 KiB` `__constant__` budget enforcement. |
| `kernels/common.cuh` | FMA-immune two-word Kahan EFT (`__dadd_rn`/`__dsub_rn`), degree-6 `log1p(u)` cached-log primitives, Philox-4x32-10 PRNG (`PhiloxTapeParams` with optional `exit_bound_rate_s`), buffered proton capacitor, sentinel-safe warm-start multi-shaft rotary motor solver, 3D kinematics with zero-overhead EBCO Hook B shape storage, runtime `WorldFieldParams`, fail-closed `ChebyshevLookup`, unified device error codes `1..29`, and secant `ChannelHeat` (thread & warp). |
| `kernels/lut_hook.cuh` | Hook A: L2-cached read-only (`__ldg`) 3D tensor-product nested-Horner polynomial coupled-activity lookup, `__noinline__` analytic pair & exact `3^K` contact-patch fallbacks, and split electrical-logistic + bound-fraction membrane-ion readout (`ION_READOUT_MODE == 1`). |
| `kernels/hydro_5x5.cuh` | Hook B: 5×5 symmetric SPD Schur-complement assembly, unrolled register-resident 5×5 Cholesky-damped interior Newton solver (`stokes_pivot_solve`), `SO(3)` Rodrigues rigid-body kinematics with exact small-angle Taylor series and viscoelastic shear update (`stokes_pivot_travel`), and geodesic tangent parallel transport (`stokes_pivot_kick`). |
| `kernels/discrete_jump.cuh` | Hook C: Hybrid continuous-ODE + discrete integer-molecule Poisson midpoint stepper with stateless SplitMix64 counter-addressed hazard channels, exact secant-reservoir detailed balance, deterministic tie-broken `warp_argmin`, coalesced SoA / warp-SMEM state management, and bounded forensic jump logs. |
| `kernels/poisson_stream.cuh` | Hook D: Zero-heap `StreamingRefreshQueue` (`408 B/cell`, up to `20` streams with ascending `(time, stream)` tie-breaking), Lewis–Shedler thinning `thinning_offer` + `ThinningTracker` support/monotonicity guards (`27`, `28`), read-only `__ldg` lookup helpers, reversible bidirectional mark-switch (`eval_reversible_mark_switch`), and imposed signed direction-tape replay (`eval_imposed_direction_tape`, `29`). |
| `kernels/chem_graph_thread.cuh` | Coalesced SoA thread-per-cell chemical evaluator with zero large local stack arrays, Hook A coupled-activity & split ion readout wiring, Hook C continuous site-pair omission (`CONT_SITE_PAIRS_ACTIVE`), and algebraic 8-op fused pair kernel when individual site extents are not tracked. |
| `kernels/chem_graph_warp.cuh` | 32-lane SMEM-resident zero-atomic chemical evaluator parallelizing all non-site reactions, 3-lane parallel Hook A LUT lookups, site write/erase pairs (or Hook C omission shrinking `WarpChemSmem::pair_net` to `[1]`), reductions, and chemical heat across the warp. |
| `kernels/swimmer_driver.cu` | RAII-guarded batched single-step RHS kernels, direct Hook A/B/D GPU probe kernels (`cells_cf_probe_coupled_lut`, `cells_cf_probe_stokes_pivot`, `cells_cf_probe_refresh_queue`, `cells_cf_probe_switch_rings`), persistent read-only device table upload/free (`cells_cf_upload_readonly_f64`, `cells_cf_free_readonly`), fail-closed on-GPU Philox-4x32-10 tape generation (unidirectional & reversible entry+exit), full multi-step integrators with statically-gated Hook A–D wiring and `ACCUM_PHASES` (retaining `2^3 = 8` template instantiations), dynamic SMEM opt-in guard (`HOST_ERR_SMEM_EXCEEDED = -13`), thread-local `cudaGraph_t` capture, and separate CUDA-event timings. |
| `engine.py` | Atomic header-body-hashed `.so` cache (zero NVCC recompile when only Hook A LUT or Hook D switch-ring table float values change), thread-safe per-device `CudaDeviceInfo` and persistent `_DeviceReadOnlyTables` caching with `close()` / context-manager lifecycle, pre-launch clock/shape/bound/direction-tape validation (`resolve_proposal_bounds`), dynamic SM-aware auto-dispatch (`min(1024, 16 * sm_count)`), SM-wave-aligned chunking & `_slice_direction_tapes`, unified 4-tier recording API (including Hook B viz channels `-20..-23`, Hook C `max_jump_log`, and Hook D `record_direction_tape` / `max_thinned_log`), GPU probes (`probe_coupled_lut`, `probe_stokes_pivot`, `probe_refresh_queue`, `probe_switch_rings`), `decode_cuda_error`, fixed-motor-history Chebyshev calibration, and `MultiGpuFusedEngine`. |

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
  verifies Hook B mechanical power closure (`|shaft_work_pJ - (fluid_heat_pJ +
  hinge_heat_pJ + delta_elastic_storage_pJ)| < work_tol_pJ`),
  explicitly marks omitted checks under `mode="quick"`, and is timed separately
  from GPU runs.

## Composable Physics Hooks (Hooks A, B, C, and D)

All four physics hooks are optional `FusedGraphIR` fields (defaulting to `None`)
compiled via `if constexpr` flags (`HAS_COUPLED_LUT`, `ION_READOUT_MODE`,
`HAS_STOKES_PIVOT`, `HAS_DISCRETE_JUMPS`, `JUMP_REPLACES_SITE_PAIRS`,
`HAS_SWITCH_RINGS`, `HAS_ACTIVE_REFRESH_QUEUE`) with empty-base-class storage
mixins so disabled graphs retain **0-ULP bitwise parity**, zero struct growth,
and zero register/spill regression. The template dispatch space remains strictly
`2^3 = 8` instantiations (`TRACK_EXTENTS × FAST_LOG × ACCUM_PHASES`).

### Hook A: Coupled-Activity 3D Polynomial LUT & Split Ion Readout

- **Specification (`CoupledActivityLutSpec`, `IonReadoutMode`):**
  - `SignalingArrayParams.ion_readout_mode = 1` (`SPLIT_BOUND_FRACTION`) blends
    electrical logistic and bound-sensor fraction readouts using neutral signed
    weights and references (`ion_readout_elec_weight`, `ion_readout_bound_weight`,
    `ion_readout_elec_ref`, `ion_readout_bound_ref`).
  - `CoupledActivityLutSpec` stores a contiguous FP64 3D polynomial table
    `[bins, bins, bins, 3, C(degree + 3, 3)]` (saved as a SHA-256-verified `.npy`
    sidecar on JSON export, never embedded in `fused_graph.cuh` text) plus
    `fallback_mode` (`FAIL_CLOSED = 0`, `CLAMP_BOUNDARY = 1`, `ANALYTIC_PAIR = 2`,
    `EXACT_CONTACT_PATCH = 3`).
- **Memory & Caching:** Uploaded once per `(FusedCudaEngine, device_id)` into
  persistent read-only global memory (accessed via `__ldg` through the L2/RO cache,
  accounted for in `plan_l2_batch_chunk(..., coupled_lut_bytes=...)`, bound before
  CUDA Graph capture, and freed via `close()` / context manager). Because `_build()`
  keys `.so` artifacts on non-comment header lines, updating raw `coeffs` values at
  identical `(bins, degree, domain, fallback_mode)` hits the `.so` cache with zero
  NVCC recompilation while `ir.sha256` preserves exact `coeffs_sha256` provenance.
- **Warp Execution & Error Handling:** In `chem_graph_warp.cuh`, lanes `0..2`
  evaluate the 3 sensor classes in parallel before `__syncwarp()`. Out-of-domain
  queries under `FAIL_CLOSED` fail closed with `ERR_LUT_OUT_OF_DOMAIN = 24`; missing
  device tables fail closed on host with `HOST_ERR_DEVICE_TABLE_MISSING = -14`.

### Hook B: 5×5 Stokes-Pivot Hydrodynamics & `SO(3)` Rodrigues Kinematics

- **Specification (`StokesPivotSpec`):** Requires `n_shafts == 5` (32 shaft
  direction masks). Emits `10,592 B` (`10.34 KiB`) of `__constant__` tables
  (`c_pivot_R[32][5][5]`, `c_pivot_body[32][2][5]`, `c_pivot_link[32][5]`,
  `c_pivot_ratio[32]`, `c_pivot_axis[5][2]`, `c_pivot_drag[2]`) while shrinking
  legacy motor hydrodynamics tables to `[1]` sentinels.
- **Solver & Kinematics:** Register-resident unrolled 5×5 Cholesky-damped interior
  Newton solver (`stokes_pivot_solve`) enforces residual, force/torque, power, and
  per-shaft entropy closure before returning `PivotPoint` (failing closed with
  `ERR_PIVOT_SOLVE_FAILED = 25`). `stokes_pivot_travel` advances position and the
  orthonormal body frame `(h, tangent, h × tangent)` via exact small-angle
  Rodrigues rotations plus exact exponential viscoelastic shear relaxation
  (`shape[2]`). `stokes_pivot_kick` applies geodesic tangent parallel transport.
- **Closure & Body-Frame Telemetry:** In viscoelastic mode, step-integrated hinge
  work `fluid_viscous_pJ_s + (step_hinge_heat_pJ + delta_storage_pJ) / dt` is
  booked into `mid.work`, preserving `< 1e-14 pJ` closure for both world free
  energy and Hook B mechanical power balance. Under `ACCUM_PHASES`, `rotor_phase[0..4]`
  integrates body-frame `rel_omega[k]` and `body_roll` integrates axial `spin`
  (matching baseline convention); callers may pass orthonormal `initial_tangents`
  and request extended viz channels `-20..-23` (`pivot_shape0`, `pivot_shape1`,
  `elastic_storage_pJ`, `hinge_heat_pJ`) alongside `BatchResult.final_pivot_aux`.

### Hook C: Hybrid Continuous-ODE + Discrete Integer-Molecule Jump Stepper

- **Specification (`DiscreteJumpSpec`):** Compact `int16_t` / `int8_t` / `double`
  `__constant__` topology tables (`~19 KiB` for 768 channels / 80 species / 48
  groups); when `replaces_continuous_site_pairs=True`, continuous site pair and
  pattern gather tables emit `[1]` sentinels (reclaiming `~15 KiB` of `__constant__`
  memory and shrinking `WarpChemSmem::pair_net` to `[1]`), keeping total
  `__constant__` usage under the enforced `52 KiB` (`MAX_CONSTANT_BYTES`) ceiling.
- **Stepper & Determinism:** Stateless counter-addressed SplitMix64 thresholds
  (`splitmix64_exp_threshold`), exact secant-reservoir half-transfer midpoint
  propensities (`eval_jump_channel_propensity`), deterministic ascending-index
  tie-broken `warp_argmin`, and integer-plus-fixed-remainder site updates
  (`copies[s] * QUANTUM_UM + rem_conc[s]`) guarantee exact thread-vs-warp parity,
  zero long-horizon concentration drift, and `< 1e-14 pJ` world energy closure
  (allowing transiently negative single-jump fluctuation heat while checking
  continuous physical heat non-negativity).
- **SMEM & Forensics:** Warp mode embeds `WarpJumpSmem` inside `WarpSwimSmem` and
  checks `sizeof(WarpSwimSmem) <= prop.sharedMemPerBlockOptin` before launch
  (returning `HOST_ERR_SMEM_EXCEEDED = -13` if exceeded). Bounded per-cell jump
  histories (`max_jump_log`) return `BatchResult.jump_logs` with explicit
  `metadata["jump_log_overflow"]` and summary `BatchResult.final_jump_stats`.

### Hook D: Streaming Poisson Refresh Queue, Thinning, Reversible Mark-Switch & Imposed Direction-Tape Replay

- **Specification (`SwitchRingSpec`, `DirectionTapeBundle`, `PolicyMode` `4..5`):**
  - Attaches as `FusedGraphIR.switch_rings: SwitchRingSpec | None = None`, with
    `PolicyMode.REVERSIBLE_MARK_SWITCH = 4` (`"reversible_mark_switch"`,
    `"reversible_switch"`) and `PolicyMode.IMPOSED_DIRECTION_TAPE = 5`
    (`"imposed_direction_tape"`, `"direction_tape"`).
  - Lookup tables (`ring_weight_table`, `switch_rate_table`, `switch_log_table`,
    each `[n_shafts, max_ring_sites + 1, 2, 2]`, `~26.72 KiB` total for
    `5 × 57 × 2 × 2`) are stored as SHA-256-verified `.npy` sidecars and uploaded
    once per `(FusedCudaEngine, device_id)` into persistent read-only global
    memory accessed via `__ldg` (never emitted into `__constant__` or header
    text). Total `__constant__` usage stays strictly `<= 52 KiB` even with
    Hooks A + B + C + D all enabled simultaneously, and changing only table float
    values at fixed `(n_shafts, max_ring_sites)` hits the `.so` cache with zero
    NVCC recompilation while updating `ir.sha256`.
  - When Hook C is also enabled, `SwitchRingSpec.verify()` requires
    `refresh_prng_channel_base >= discrete_jumps.n_jump_channels` so SplitMix64
    counter streams remain strictly disjoint.
- **Zero-Heap `StreamingRefreshQueue` (`408 B/cell`) & Lewis–Shedler Thinning:**
  - `StreamingRefreshQueue` maintains up to `MAX_REFRESH_STREAMS = 20` active
    streams (`n_shafts * refresh_streams_per_shaft <= 20`, `m ∈ {0, 1, 2, 4}`)
    using stateless SplitMix64 inter-arrival thresholds and uniform draws,
    popping in strict ascending `(time, stream)` order — bitwise identical to
    pre-generating and sorting all arrivals at any horizon with zero overflow.
  - `thinning_offer` tracks `last_thinned_time` (`ERR_THINNED_TIME_NONMONOTONIC = 27`),
    `thinned_count`, `max_local_ratio`, and `max_reverse_ratio`, failing closed
    with `ERR_SUPPORT_BOUND_VIOLATION = 28` if either ratio exceeds
    `(local_support_limit, reverse_support_limit)`. Bounded forensic thinning logs
    (`max_thinned_log`) return `BatchResult.thinned_logs` plus
    `metadata["thinned_log_overflow"]`.
- **Reversible Mark-Switch, Thermodynamic Accounting & Tagged Bounds:**
  - `PhiloxTapeSpec` and `PrecomputedTapes` gain backward-compatible optional
    `exit_bound_rate_s: float | None = None`; when set, Philox generates
    independent entry (`token > 0`, rate `bound_rate_s`) and exit (`token < 0`,
    rate `exit_bound_rate_s`) marks sorted deterministically by `(time, shaft, token)`.
  - `resolve_proposal_bounds` enforces entry/exit dominance
    (`entry_bound >= max(switch_rate_table[..., 0])`,
    `exit_bound >= max(switch_rate_table[..., 1])`), refuses contradictory
    `bound_rate_s` / `exit_bound_rate_s` across `precomputed_tapes`,
    `direction_tape`, `tape_spec`, and explicit kwargs (including unidirectional
    `None` vs reversible `float`), and refuses untagged raw `direction_tape`
    without explicit bounds.
  - Accepted ring switches book exact conformational transition heat
    `-kb_pJ * log_q` and conformational free-energy delta `+kb_pJ * log_q` into
    FMA-immune Kahan accumulators (`BatchResult.final_switch_heat_pJ`,
    `BatchResult.final_switch_dG_pJ`), verified to `< 1e-14 pJ` in
    `FusedGraphIR.audit_batch(mode="study")`.
- **Imposed Direction-Tape Replay (`PolicyMode.IMPOSED_DIRECTION_TAPE`):**
  - Donor runs with `record_direction_tape=True` return a tagged
    `DirectionTapeBundle` (`tapes`, `bound_rate_s`, `exit_bound_rate_s`, `n_shafts`)
    supporting `.select()` and `.concat()` across L2 chunking and
    `MultiGpuFusedEngine` shards.
  - Followers reject non-integer dtypes (bool/float/NaN), tokens outside
    `{-1, 0, +1}`, invalid state transitions (`ERR_DIRECTION_TAPE_INVALID = 29`),
    and per-cell length mismatches against marks (host pre-check or
    `HOST_ERR_DIRECTION_TAPE_LENGTH = -12` after GPU Philox Pass-1).

### Unified Hook Error Codes (`decode_cuda_error`)

| Code | Name | Meaning |
| --- | --- | --- |
| `24` | `ERR_LUT_OUT_OF_DOMAIN` | Hook A LUT query outside `[domain_min, domain_max]` under `FAIL_CLOSED` (or non-finite evaluation). |
| `25` | `ERR_PIVOT_SOLVE_FAILED` | Hook B 5×5 Cholesky/Newton solver failed convergence, SPD, force/torque, power, or heat closure. |
| `26` | `ERR_JUMP_STEP_FAILED` | Hook C midpoint fixed-point refinement, non-negative copy guard, or hazard-overshoot check failed. |
| `27` | `ERR_THINNED_TIME_NONMONOTONIC` | Hook D non-monotonic thinned proposal timestamp (`t < last_thinned_time` or non-finite). |
| `28` | `ERR_SUPPORT_BOUND_VIOLATION` | Hook D thinning local or reverse support-ratio bound exceeded (or invalid rate/bound). |
| `29` | `ERR_DIRECTION_TAPE_INVALID` | Hook D invalid imposed direction-tape token (`∉ {-1, 0, +1}`) or illegal transition for current ring state. |
| `-12` | `HOST_ERR_DIRECTION_TAPE_LENGTH` | Hook D missing imposed direction tape or per-cell length mismatch against mark counts. |
| `-13` | `HOST_ERR_SMEM_EXCEEDED` | Warp kernel `sizeof(WarpSwimSmem)` exceeded `prop.sharedMemPerBlockOptin`. |
| `-14` | `HOST_ERR_DEVICE_TABLE_MISSING` | Required persistent read-only device table pointer (Hook A LUT or Hook D switch-ring tables) was null/missing. |

### Stage 3 Architectural Extensions (Warp Occupancy, Hook B/C/D Modes & WS-3E)

All Stage 3 features compile out cleanly under `if constexpr` when set to their
default values, preserving exact `0-ULP` backward compatibility and unchanged
`FusedGraphIR.sha256` digests on all prior models:

1. **Warp SMEM Budget (`<= 12 KiB`) & `.rodata` Constant-Memory Split:**
   - `WarpSwimSmem` retains strictly hot per-substep arrays (`WarpChemSmem`, `x`,
     `pred`, ports, commands, `WarpJumpHotStorage`, and EBO-gated `WarpRk3Storage`),
     while cold per-step scratch (`WarpFluxScratch`, Kahan residuals, `log_x`/`inv_x`,
     `delta`, `v`/`err`, `Local`/`Rates`, `CellAux`, `PivotPoint[2]`, and
     `StreamingRefreshQueue`) lives in an L2-resident per-cell `WarpCellCold` buffer
     that persists across multi-node CUDA Graph chunks.
   - Hook C per-channel hazard/rate/fired buffers in warp mode use a coalesced
     `[b * N_JUMP_CHANNELS + e]` L2 view (`WarpJumpL2View`), and static Hook C
     per-channel topology tables emit as `__device__ const` (`.rodata` via `__ldg`),
     keeping `sizeof(WarpSwimSmem) <= 12,288 B` and `total_constant_bytes <= 52 KiB`
     even on 136-species / 192-pair / 768-channel graphs with all 4 hooks active.
   - `set_kernel_attr_one` configures `cudaSharedmemCarveoutMaxShared` for warp mode,
     and the C ABI exposes `cells_cf_get_warp_smem_bytes` (`engine.warp_smem_bytes`)
     and `cells_cf_get_warp_occupancy` (`engine.get_warp_occupancy(...)`).
2. **Hook B Extensions (`StokesPivotSpec`):**
   - `coupling_mode` (`"direct"` default or `"mask_averaged"` scaling the hinge
     stiffness and cross-coupling by the scalar geometric factor `s_perp`),
   - Optional `body_roll_ratio[32]` modulating integrated body roll `SO(3)` updates
     and `PivotPoint.roll_rate` while leaving fluid work dissipation exact,
   - Per-mask Newton warm-starting (`CellPivotAux.j_warm[5]`) and 2nd-order midpoint
     shape prediction (`stokes_pivot_predict_midpoint_shape` via `PivotPoint.shape_rate`).
3. **Hook C Extensions (`DiscreteJumpSpec`):**
   - `remainder_mode="evolving"` decomposes each jump species as `x = z * q + y_rem`
     with Stirling discrete propensities `z * q` and continuous reactions acting on
     `y_rem`, paired with exact separable free-energy accounting
     `G_disc(z) + G_cont(y_rem)` in `FusedGraphIR.audit_batch(..., final_jump_copies=...)`
     (via `BatchResult.final_jump_copies`).
   - `chemistry_integrator="rk3_simpson"` upgrades continuous chemistry substeps to
     3rd-order Kutta RK3 with Simpson `(1/6, 4/6, 1/6)` heat/work/extent quadrature
     and exact secant continuous heat telescoping.
   - `FusedGraphIR.with_reaction_rate_scale` proportionally rescales coupled jump
     channels, `DiscreteJumpSpec.verify()` cross-checks reversible pairs against
     parent reactions and detailed-balance ratios, and the CPU reference supports
     explicit activity-factor parity (`APPLY_ACTIVITY_FACTOR`).
4. **Hook D Extensions (`SwitchRingSpec`, `decoupled_native_ring`):**
   - `ring_occupancy_mode="complement_empty"` derives integer occupancy as
     `max_ring_sites - round(x[empty] / unit_to_uM)` with optional
     `allow_zero_ring_species=True` and `continuous_ring_exchange_disabled=True`.
   - `refresh_transition_mode` supports `"audit_only"` (default),
     `"boltzmann_ring_flip"` (Metropolis/Boltzmann ring-state flips with exact
     `switch_heat` / `-switch_dG` booking), and `"occupancy_step"` (discrete
     `±1` empty/occupied species jumps with exact secant heat and extent booking).
   - `decoupled_native_ring=True` under `PolicyMode.IMPOSED_DIRECTION_TAPE` advances
     the internal native chemical ring independently of imposed mechanical shaft
     replays with zero double-counted switch heat.
   - `DirectionTapeBundle` binds ordered per-cell `(time, shaft, token)` schedules
     and enforces strict metadata/duration/shaft matching unless
     `allow_cross_schedule_intervention=True` is explicitly requested.
5. **Adaptive Sub-Stepping & Heterogeneous World Batching:**
   - `AdaptiveSubstepConfig(launch_double_first_exchange, post_switch_window_s, post_switch_substep_factor)`
     (with aliases `launch_pair` and `post_switch_factor`) provides deterministic
     initial-exchange doubling and local post-switch time refinement identically across
     thread and warp kernels (`0-ULP` when disabled).
   - `world_params_batch: Sequence[WorldFieldParams] | None` packs per-cell
     `WorldFieldParams` (`[B, 10]` float64) sliced across chunks and multi-GPU shards,
     validated strictly against `world`, `bath_uM`, and `levels` before dispatch.
6. **Study-Mode Accounting & Hook A Bounds:**
   - `FusedGraphIR.audit_batch(mode="study")` never substitutes zeros for missing
     Hook B, Hook C (`final_jump_copies` under `"evolving"`), or Hook D partner
     energy arrays; any missing check fails closed (`passed=False`).
   - Hook A LUT evaluators (`hooks.py` and `lut_hook.cuh`) enforce physical `[0, 1]`
     activity bounds identically across single-class and all-class paths.

## 16. Stage 4 Extensions (Conformational Switch Tables, Copy Conservation & Stateful Sessions)

1. **Hook D Conformational-State Switch Indexing (`SwitchTableMode`):**
   - `SwitchRingSpec.switch_table_mode` selects `"direction"` (`SwitchTableMode.DIRECTION = 0`,
     default, `0-ULP` backward compatible with unchanged IR/cache hashes) or
     `"conformational"` (`SwitchTableMode.CONFORMATIONAL = 1`, permitted only when
     `refresh_transition_mode == "boltzmann_ring_flip"`).
   - Under `"conformational"`, `switch_rate_table[sh, n_sites, conf_s, dir_idx]` and state
     log-potentials `switch_log_table[sh, n_sites, conf_s, dir_bit]` are indexed by the
     shaft's independent conformational ring state `conf_s` while direction eligibility
     remains strictly governed by mechanical/native direction bit `dir_bit`.
   - `SwitchRingSpec.verify()` enforces exact detailed balance
     `L[conf_s, 1] - L[conf_s, 0] == ln(k_entry / k_exit)` (using overflow-safe log ratios),
     fixed-conformation `0 -> 1 -> 0` cycle closure, and mixed 4-state `(conf_s, dir_bit)`
     cycle `(0,0) -> (1,0) -> (1,1) -> (0,1) -> (0,0)` closure to `<= 1e-10 k_B T`.
2. **Hook C Connected-Component Copy Conservation (`DiscreteJumpSpec.connected_components`):**
   - `FusedGraphIR.audit_batch` independently computes undirected connected components of
     discrete species `0..n_jump_species-1` under `(src_species, dst_species)` and checks
     exact `int64` copy-count conservation per cell and component (`AuditSummary.max_jump_copy_err == 0`),
     blocking cross-component swaps and lost copies even at equal-free-energy remainder roots.
3. **Persistent GPU-Resident Stateful Step Session (`FusedCudaEngine.open_session`, `FusedCudaSession`):**
   - Exposes six `extern "C"` C ABI entrypoints (`cells_cf_session_open`, `cells_cf_session_step`,
     `cells_cf_session_step_prescribed`, `cells_cf_session_step_device_ptrs`,
     `cells_cf_session_finish`, `cells_cf_session_close`) backed by an opaque `CellsCfSession`
     handle that keeps all per-cell state, Kahan compensations, `WarpCellCold`, discrete jump
     state, refresh queues, and pinned staging buffers resident across calls with `0 B` growth
     in `WarpSwimSmem`.
   - Unified frame-bounded stepping in `k_advance_issues_{thread,warp}` supports both 80 Hz
     (`n_frames=2`) and 160 Hz (`n_frames=1`) increments, single-launch prescribed bath tapes
     `step_prescribed(bath_uM_frames[n_frames, B])`, and zero-copy GPU continuum coupling
     `step_device(d_bath_ptr, n_frames, d_pos_ptr, d_uptake_ptr)` matching monolithic
     `run_trajectories` bit-for-bit (`0-ULP`), returning a full `BatchResult` from `finish()`
     compatible with `FusedGraphIR.audit_batch(mode="study")`.
   - `step_device` writes **cumulative** `view_molecular_substrate_mM` (not a per-step delta) to
     `d_uptake_ptr`, synchronizes the session stream to inspect per-cell device error codes, and
     fails closed immediately with a sticky error latch on any non-zero device error. Calling
     `step()` immediately after `step_prescribed()` or `step_device()` reports `uptake_mM = NaN`
     while `cumulative_uptake_mM` remains exact; subsequent `step()` calls resume exact deltas.
     Early `finish(require_complete=False)` on an odd `frame_index` skips re-issuing the
     mid-issue motor command so previously recorded command schedules remain intact.

