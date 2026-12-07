# Pre-Registered L4 GPU Device-Checks and Composite Qualification Protocol

Date: 2026-12-07 (UTC; initial pre-registration tagged 2026-12-06, driver harness fix tagged 2026-12-07 with zero `src/` or threshold changes)  
Status: **PRE-REGISTERED — tagged before the complete L4 qualification run (D308, D336, D454)**  
Supersedes: D330 / D335 / D336 (which closed as failed on `G2` and remains permanently on record in `docs/WINDOW_DEVICE_CHECKS_DESIGN.md §10`).

> Harness fix note (2026-12-07): The initial 2026-12-06 run from `gpu-l4-device-checks-qualify-2026-12-06` (`2405345fe`) passed `G1`/`G2` on `W_GJ_13` (`total` spread `6.94e-18`, worst `1.20e-13`, `c1=True`) and `W_GJ_0` (`total` spread `0.0`, worst `9.05e-18`, `c1=True`), then exited on `W_T825_D` inside the validation driver (`validation/execution/gpu_row_checks.py:host_ratios` calling `model.magnitudes` on `cells.model.resolved_pump_tissue@3`, which exposes `channel_magnitudes`). Fixing that driver lookup and re-tagging `gpu-l4-device-checks-qualify-2026-12-07` changes zero `src/` lines and zero `G1`–`G7` criteria.

---

## 1. Purpose and Scientific Basis

D336 closed FR-17's earlier NVIDIA L4 GPU device-row-check qualification as **failed** for two distinct reasons:
1. **Scatter-add nondeterminism (`G1`/`G6`):** Unflagged XLA GPU atomic scatter-adds varied run-to-run. Setting `XLA_FLAGS="--xla_gpu_deterministic_ops=true"` fixed `G1` and `G6` completely (8/8 windows bitwise identical across fresh processes; autotune dumps empty under the flag).
2. **Global material (`total`) summation rounding spread (`G2`):** At steps 0–1 the `total` ledger bound is the bare `material_balance_atol_fmol` (`1e-20 fmol`). Uncompensated reductions over 625 cells read `0.202` on host NumPy, `0.088` on CPU XLA, and `0.690–0.715` on L4 GPU XLA (spread `0.489–0.514 > 0.291`), causing false handbacks on GPU and an extrapolated host false-refusal cliff at `90 × 90` to `120 × 120` cells.

With fixed-depth $O(\log_2 N)$ binary Knuth `TwoSum` tree compensated summation (`cells.numerics.compensated_sum`) wired across `surface_tissue`, `surface_pump_checks`, `surface_pump_v2`, `surface_pump_v3`, `pump_composite`, `kinds/transporter.py`, and all 9 `total`-updating operators, host NumPy, XLA CPU, and XLA GPU (scalar scan and vmapped cohorts) execute the exact same IEEE-754 binary64 tree and chain `(s, c)` double-double pairs across all global material terms.

Per D336 ("A new GPU attempt would be a fresh registration and the user's decision") and D308 (judge/criteria fixed before any registered run), this document pre-registers the complete qualification scope, worlds, acceptance criteria (`G1`–`G7`), and stop rule.

---

## 2. Preconditions (Must Hold Before Running)

1. **Engine precondition:** `compensated-total-sum` (`src/cells/numerics/compensated_sum.py` and its wired callers) is built, independently reviewed (`APPROVE`), and gated for landing on `main`.
2. **Deterministic GPU flag tripwire (on the qualification branch, NOT on `main` until pass):**
   - `cells.execution.row_checks.admit` and `cells.execution.vector_windows.refuse_unqualified_gpu` MUST verify that `XLA_FLAGS` contains the exact token `--xla_gpu_deterministic_ops=true` (parsed via `shlex.split`, failing closed on malformed quotes or substring traps) before touching CUDA, raising `ConfigError` if absent.
   - `main` retains its existing GPU refusals untouched until all criteria `G1`–`G6` pass, an independent non-builder reviewer approves, and the full Lane A `src/` gate passes.
3. **Immutable execution snapshot & quiet hardware:**
   - Every qualification run executes from one clean frozen snapshot (`scripts/gates/freeze_snapshot.py`) of the pre-registration tag.
   - Strictly cold: `JAX_ENABLE_COMPILATION_CACHE=false`, `OPENBLAS_NUM_THREADS=1`, `JAX_ENABLE_X64=1`, `JAX_THREEFRY_PARTITIONABLE=1`.
   - Exclusive GPU lock: `flock /mnt/workspaces/Cells/locks/gpu.lock`.
   - Host thread pinned (`taskset -c 4`) to one physical CPU core with its hyperthread sibling (`20`) idle under `/mnt/workspaces/Cells/locks/timed-cores-4-5.lock` (D335 Block 1).
   - Blindness preserved: `validation/execution/gpu_row_checks.py` records ratios, digests, timings, memory, and relative spreads only (no state amounts or GJ-N1 criteria printed).

---

## 3. Exact Scope Qualified on Pass (Fail-Closed Outside Scope)

Passing `G1`–`G6` qualifies **ONLY** the following on NVIDIA L4 (`cuda:0`) with `XLA_FLAGS` containing `--xla_gpu_deterministic_ops=true`:

| Path | Models | Field Solvers | Remaining Refusals Kept Intact |
| --- | --- | --- | --- |
| Scalar `WindowPolicy(..., row_checks="device")` | `cells.model.resolved_pump_tissue@1`, `@2`, `@3`; `cells.model.resolved_pump_composite@1` | `cells.solver.capacitive_reduction_gauged_damped_newton@2` (dense) and `cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1` (FR-17 Rank #3 sparse) | Refused without `--xla_gpu_deterministic_ops=true`; refused with any live retiring operator; refused without `jit=True`; refused for other model families or field solvers |
| Batched `run_vector_windowed` (`vector_windows`) | `cells.model.resolved_pump_tissue@1`, `@2`, `@3`; `cells.model.resolved_pump_composite@1` | Dense `@2` and FR-17 Rank #3 sparse `@1` | Refused without `--xla_gpu_deterministic_ops=true` (closing D336/D380 follow-up on `@1`/`@2`/`@3` batched GPU determinism too); refused for unqualified field solvers or unqualified GPU composite models |

Plain host-checked GPU runs (`row_checks="host"`) retain their existing D380 policy.

---

## 4. Qualification Worlds

1. **`W_GJ_13` (D336 failed world):** `neither.coupled_world(1e-13, neither.STAGE1_END_UNITS, shape="field")`, `625` cells, `1,200` junctions, `cells.operator.local_species_reactions@1`, `dt = 1/128 s`, FR-17 sparse solver.
2. **`W_GJ_0`:** `neither.coupled_world(0.0, neither.STAGE1_END_UNITS, shape="field")`, `625` cells, `dt = 1/8 s`, FR-17 sparse solver.
3. **`W_T825_D` and `W_T825_S`:** `surface_pump_v3_study.tissue_definition(dt=1e-3)` (`825` nodes, `cells.model.resolved_pump_tissue@3`) under dense `@2` and FR-17 sparse `@1`.
4. **`W_C825_S`:** `825`-node `cells.model.resolved_pump_composite@1` with `cells.operator.local_species_reactions@1` (neutral passive pair `A <-> B` on all `225` cells, since `M` is already an anion in `surface_pump_v3_study`) under FR-17 sparse `@1` (`dt = 1e-3 s`, `atol = 1e-20 fmol` on `A` and `B`).
5. **`W_VEC_E825`:** Heterogeneous `vector_windows` cohort of `W in {1, 4, 16, 64}` charge-balanced K-perturbed `W_T825_D` worlds (`SharedLeaf` Rank #2b) under dense `@2`.
6. **`W_VEC_GJ`:** Heterogeneous `vector_windows` cohort of `W in {1, 4, 16}` charge-balanced K-perturbed `W_GJ_13` composite worlds (`SharedLeaf` Rank #2b) under FR-17 sparse `@1`.

---

## 5. Pre-Registered Acceptance Criteria (`G1`–`G7`)

All pass/fail thresholds below are fixed BEFORE any qualification run and may NOT be loosened after observing GPU numbers.

- **`G1` (Scalar Host vs Device Mode Bitwise Identity):**
  - Run `gpu_row_checks.py pair` (`8` windows × `32` steps = `256` steps) on `W_GJ_13`, `W_GJ_0`, `W_T825_D`, `W_T825_S`, `W_C825_S`.
  - **PASS:** `c1_identical == true` on `5/5` worlds (every `times`, `history.*`, `observations.*`, and `final.state.*` array byte-identical between host and device modes across all 8 windows).

- **`G2` (Host-vs-Device Ledger Ratio Spread — Restored Strict Bound):**
  - Evaluated over **every window** of all `5` `G1` runs (including any window handed back to the host, per D335 Amendment 2) and **every ledger** of each model.
  - **PASS:**
    1. `max |host_ratio - device_ratio| <= 0.1` for **every ledger** on **every world** (restoring D330's original `0.1` bound — a fifth of the `0.5` guard band — with NO `0.291` relaxation);
    2. `max |host_ratio - device_ratio| <= 1e-12` specifically on the `"total"` ledger on all `5` worlds;
    3. `0` windows handed back on `W_GJ_13` and `W_GJ_0` (`max_device_ratio["total"] <= 0.1`).
  - Reported beside `G2` (informational): CPU pair spreads on the same snapshot.

- **`G3` (Planted Failures, Guard-Band Routing, and Flag Tripwire on L4, `CELLS_TEST_GPU=1`):**
  - Run GPU-enabled tests on L4 (`CELLS_TEST_GPU=1`, `XLA_FLAGS=--xla_gpu_deterministic_ops=true`):
    1. `tests/unit/test_window_row_checks.py` GPU row: planted residual under-read into `(0.5, 1]` handed back and refused by host with exact host exception class and message (and accepted if band raised to `1.0`); residual in `(0.5, 1]` within bound handed back and continues bitwise.
    2. `tests/unit/test_window_row_checks_composite.py` GPU row: GJ-N1 line under FR-17 sparse solver on GPU keeps bitwise arrays, `total` spread `<= 1e-12`, mixed host/device band merge, and catches planted `+2 × atol` single-cell `total` fault identically on host and L4 device.
    3. `tests/integration/test_integrated_ensemble_gpu.py` on L4 under `--xla_gpu_deterministic_ops=true`.
    4. Batched vector-window planted fault on L4 (`W_VEC_GJ`, `W = 4`): corrupted checkpoint in `world_id = 3` refused naming world `3`.
    5. Tripwire refusal checks (`tests/unit/test_row_checks_program.py`, host-side, zero CUDA init): omitting `--xla_gpu_deterministic_ops=true` (or passing substring traps / unqualified field solvers) raises `ConfigError` on BOTH `plan_windows(..., WindowPolicy(..., "device"))` and `plan_vector_windows(...)` for `backend="gpu"`.
  - **PASS:** `100%` of `G3` rows pass.

- **`G4` (Long-Run Stability and Handback Rate):**
  - Run `gpu_row_checks.py long` on `W_GJ_13` for `20,000` steps (`625` windows of `32` steps, `--sample-every 50`).
  - **PASS:** `0` refusals, `0` handbacks above the `0.5` band, sampled `G2` spread `<= 0.1` on every ledger (`<= 1e-12` on `"total"`) at every sampled window, `peak_bytes_in_use <= 2 GiB`.

- **`G5` (Memory Bounds):**
  - Record `temp_size_in_bytes` and `peak_bytes_in_use` on all `G1`, `G4`, and batched runs.
  - **PASS:** Scalar `peak_bytes_in_use <= 2 GiB`; batched `W = 64` `W_VEC_E825` `peak_bytes_in_use <= 12 GiB` (within L4's `23 GiB` VRAM).

- **`G6` (Multi-Process Bitwise Determinism + Batched Vector Parity + Unflagged Contrast):**
  - **Flagged repeatability (`--xla_gpu_deterministic_ops=true`):** Two fresh processes run `W_GJ_13`, `W_T825_S`, `W_C825_S` (scalar device mode, `8` windows), `W_VEC_E825` (`W = 4`), and `W_VEC_GJ` (`W = 4`).
    - **PASS:** `100%` identical per-window SHA-256 digests across both processes on all `5` runs (`0` differing bytes).
  - **Batched vector-vs-host ledger parity (`W_VEC_E825` `W = 4`, `W_VEC_GJ` `W = 4`):**
    - **PASS:** Every world's `device_checks` margins agree with host `balances`/`ledger_limits` to `<= 0.1` on every ledger (`<= 1e-12` on `"total"`), and `0` unexpected refusals.
  - **Diagnostic unflagged contrast (non-gating, recorded beside `G6`):** One `gpu_row_checks.py twice` run on `W_GJ_13` without `--xla_gpu_deterministic_ops=true` (in-memory tripwire bypass only, never committed) records whether unflagged scatter-adds vary run-to-run.

- **`G7` (Production-Path Speedup & Overhead Report, Informational):**
  - Steady-state `ms/step` (and `ms/world-step` for cohorts) after window 1 on L4 GPU (`--xla_gpu_deterministic_ops=true`) vs quiet single-core CPU for `W_GJ_13`, `W_GJ_0`, `W_T825_D`, `W_T825_S`, `W_C825_S`, `W_VEC_E825` (`W = 1, 16, 64`), and `W_VEC_GJ` (`W = 1, 4, 16`), plus host-mode vs device-mode overhead.

---

## 6. Stop Rule and Landing Gate

1. **Hard Stop Rule (D335):** If ANY of `G1`, `G2`, `G3`, `G4`, `G5`, or `G6` fails under `--xla_gpu_deterministic_ops=true`, record the failure permanently beside this protocol, stop the qualification immediately, do NOT amend any criterion post-data, and leave `main`'s GPU refusals untouched.
2. **Independent Verification & Landing on Pass:** If all of `G1`–`G6` pass, an independent non-builder reviewer audits the qualification logs, snapshot manifest, digests, and admission diff (`row_checks.py`, `vector_windows.py`, updated tests, and protocol doc). The admission PR then runs a full Lane A `src/` gate (`crossrev`, Tiers 1+2, G1, `ruff`, privacy scan) before merging onto `main`.
