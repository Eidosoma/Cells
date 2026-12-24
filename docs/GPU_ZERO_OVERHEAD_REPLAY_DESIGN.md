# Zero-Overhead Spatial Replay & Visualization Recording for GPU Batch/Vector Runs

## 1. Motivation & Goals

High-throughput vectorized GPU ensembles (`B >= 1,024` independent worlds per batch) spend most
wall time inside compiled `lax.scan` window kernels. Recording full multi-field observation rows at
every integration step across thousands of worlds saturates VRAM and PCIe device-to-host (D2H)
bandwidth, even when downstream workflows only inspect endpoints for 99%+ of worlds and render
detailed 3-D trajectories for a small set of selected hero worlds.

This design defines one project-agnostic, statically-gated 4-tier recording engine across all
Cells models (bacteria, minimal cells, amoeboid/plasmodial systems, membrane vesicles, tissues, and
continuum grids), paired with a deterministic two-pass hero replay orchestrator and a strictly
pure-host `cells.experiment_package@3` Spatial Replay bridge.

### Hard Invariants

1. **D148 Backward-Compatibility Invariance (`0-diff`):** Legacy callers of
   `cells.execution.windows` and `cells.execution.vector_windows` that omit `recording`, `tier`,
   and `recording_policy` continue through the exact legacy code path, compile key, and jaxpr with
   bitwise-identical outputs.
2. **4-Tier Physics & RNG Invariance:** Changing the recording tier (`endpoint`, `study`, `viz`,
   `forensic`) NEVER alters `checked_step`, solver math, or random streams. All four tiers produce
   bitwise-identical physical endpoints on every valid trajectory.
3. **Zero-Cost Static Gating:** Device trajectory buffers, channel extractors, discrete switch
   buffers, and unwrapped rotor phase accumulators are gated by Python static compile arguments so
   XLA emits zero extra allocations and zero extra instructions when disabled.
4. **Pure-Host `@3` Recording Isolation:** `cells.records.gpu_spatial_replay` imports only the
   Python standard library, NumPy, and `cells.records.spatial_replay{,_contract}` (zero JAX,
   zero `cells.execution`/`models`/`operators`/`laws`), writing validated
   `cells.experiment_package@3` packages with authentic `engine_source()` provenance.

---

## 2. Unified 4-Tier `RecordingPolicy`

Defined in `cells.execution.hero_replay.RecordingPolicy` (aliased as `RecordingConfig` and
re-exported from `windows.py` and `vector_windows.py`):

| `tier` | `recording` alias | Device checks (`ledgers_measured`) | Device trajectory buffer | Intended use |
| :--- | :--- | :--- | :--- | :--- |
| `"endpoint"` | `"off"` (explicit) | Omitted (`False`, flagged explicitly in provenance & summary) | None (`0` bytes) | Fast discovery sweeps; endpoints + refusal snapshots only |
| `"study"` *(sweep default)* | `"off"` | Full device checks (`True`) | None (`0` bytes) | Production scientific sweeps (`<= 0.5%` overhead, `0` extra VRAM) |
| `"viz"` | `"viz"` | Configurable via `base_tier="study" \| "endpoint"` (default `"study"`) | Compact `viz_channels` at `viz_stride` / `viz_hz` + discrete switch timestamps + optional rotor phases | Decimated visualization telemetry (`<= 1–2%` of full D2H/VRAM) |
| `"forensic"` | `"full"` | Full device checks (`True`) | Full observation rows | Fine-grained numerical audits and refinement convergence |

### Fail-Closed Validation Rules (`ConfigError`)

- Invalid `tier` or `recording`, or conflicting `(tier, recording)` pair.
- Non-positive or non-integer `viz_stride`; non-positive or non-finite `viz_hz`; `viz_hz` exceeding
  the simulation step frequency `1 / dt`; mutually inconsistent `viz_stride` + `viz_hz` for step
  size `dt`.
- Setting `viz_stride`, `viz_hz`, `viz_channels`, or `channel_mask` outside `tier="viz"`.
- Unknown channel names in `viz_channels` or `channel_mask`, out-of-range integer bitmasks, or
  conflicting `viz_channels` + `channel_mask`.
- Setting `accumulate_rotor_phases=True` under `recording="off"` (`tier="endpoint"` or `"study"`),
  or without a model/caller `rotor_omega_fn`.
- Whenever `ledgers_measured` is `False` (`tier="endpoint"`, or `tier="viz"` with
  `base_tier="endpoint"`), result provenance (`resources["recording"]`) and `WindowedResult.summary()`
  explicitly record `"ledgers_measured": False` and list `"unmeasured_checks"`.

---

## 3. Device-Side Implementation Details

### 3.1 Zero-Overhead `"study"` & `"endpoint"` Paths (`recording="off"`)

In `vector_windows._vector_window_recorded`, `record_tier` and `run_checks` are `static_argnames`
of `jax.jit`:

- Under `record_tier in ("endpoint", "study")`, no observation buffer is allocated and no scatter
  runs inside `lax.scan`.
- When `run_vector_windowed(..., sink=None, refusals="batch")` executes homogeneous-horizon cohorts
  in `endpoint`, `study`, or `viz` tiers, intermediate window endpoint D2H copies are deferred
  until the final round while per-window device-check summaries (`first`, `bits`, `maxima`) and
  compact `viz` chunks still transfer and validate every round.
- `run_vector_sweep(...)` defaults to `tier="study"` (`recording="off"`).

### 3.2 Compact Decimated `"viz"` Path & Async D2H Overlap

- For cohorts with identical clocks (matching `start_step`, `window_count`, `dt`, horizon, and
  event splits across all worlds), `viz_uniform=True` allocates a single contiguous buffer of shape
  `[viz_rows, B, ...]` where `viz_rows = ceil(window_width / viz_stride)` is constant across all
  windows (one compiled executable per run), indexing the first live world so `refusals="world"`
  never corrupts surviving worlds. Heterogeneous horizons, step sizes, or start offsets route
  automatically to `viz_uniform=False` with per-world 2-D `[F, B]` timestamp/step matrices.
- `viz_offset = first_step % viz_stride` is passed as a dynamic `int32` scalar, and
  `jax.lax.cond((viz_offset + row) % viz_stride == 0, write_viz, noop, ...)` skips channel
  extraction and memory writes completely on non-recording steps (`39 / 40` steps at 25 Hz on a
  1 kHz clock). Whenever a world's final horizon step does not land on a `viz_stride` boundary
  (`total_steps % viz_stride != 0`), the exact terminal frame (`t = end_time`, exact final state,
  validity, and rotor phases) is always captured into the `viz` stream, and `simulation_end_time_s`
  / `horizon_steps` are recorded on `VizTrajectory` and `resources["recording"]`.
- `build_state_viz_extractor` and `make_rotor_omega_fn` return value-hashable frozen callables so
  repeated `tier="viz"` and rotor-accumulating calls hit `_RECORDED_EXECUTABLES` with zero
  recompilation.
- Window `k + 1` is launched asynchronously on the GPU before extracting the populated `[:n_pop]`
  slice of window `k` to host memory (`async_d2h=True`), overlapping PCIe transfer with device
  compute.
- Compact discrete switch/event capture (`discrete_extractor`) likewise gates buffer writes behind
  `jax.lax.cond(jnp.any(changed), ...)` so silent steps incur zero memory writes while exact switch
  step indices are preserved in both `tier="viz"` and `tier="forensic"`, with explicit
  `discrete_event_overflow` / `has_discrete_event_overflow` reporting whenever the per-window cap
  is exceeded.

### 3.3 Direct Simulated Rotor Phases & Body Counter-Roll

When `accumulate_rotor_phases=True` (permitted only in `tier="viz"` or `"forensic"`), the device
carries a compact `RotorPhaseState(rotor_phases_rad, body_roll_rad, prev_rotor_omega, prev_roll_omega)`
updated via masked trapezoidal quadrature on every accepted step:

$$\theta_k^{(n+1)} = \theta_k^{(n)} + \tfrac{1}{2}\bigl(\omega_k^{(n)} + \omega_k^{(n+1)}\bigr)\Delta t, \qquad
\phi_{\mathrm{roll}}^{(n+1)} = \phi_{\mathrm{roll}}^{(n)} + \tfrac{1}{2}\bigl(\omega_{\mathrm{roll}}^{(n)} + \omega_{\mathrm{roll}}^{(n+1)}\bigr)\Delta t.$$

For torque-free Stokes swimmers without an explicit roll rate, `stokes_counter_roll_omega` computes
$\omega_{\mathrm{roll}} = -\sum_k c_k \omega_k$ from hydrodynamic drag ratios
$c_k = \gamma_{\mathrm{fil},k} / (\gamma_{\mathrm{body}} + \sum_j \gamma_{\mathrm{fil},j})$.
When `accumulate_rotor_phases=False`, `RotorPhaseState` is an empty pytree `()` with zero state
and zero FLOPs. When enabled, `rotor_phase_origin="simulated"` upgrades `rod_bacterium`
(`body_model@1`) flagellar phase tracks from `"reconstructed"` to `"simulated"`.

### 3.4 Failure-Instant Snapshot Capture on `WorldRefusal`

When any world fails a step or device check under any tier, the device loop freezes that world's
last accepted state (`step_index - 1`) in `final`. Both `refusals="batch"` (attached as
`exc.refusal_snapshot`) and `refusals="world"` (collected in `resources["refusal_snapshots"]`)
preserve a `RefusalSnapshot` with zero extra VRAM on healthy worlds.

---

## 4. Two-Pass Deterministic Hero Escalation (`hero_replay.py`)

`replay_selected_worlds` (aliased `replay_hero`) orchestrates:

1. **Pass 1:** Run all `B` worlds with `pass1_policy` (`tier="study"` default, or `"endpoint"`).
2. **Selection:** Pick hero world IDs explicitly (`selected_worlds`), by 0-based positional index
   resolved against input iteration order (`hero_indices`, e.g. `list(mapping.keys())[pos]` on an
   ordered `Mapping`, failing closed on out-of-bounds or ambiguous containers), or via
   `select_heroes(pass1_result)`.
3. **Pre-Pass-2 Snapshot & Pass 2:** Immediately capture an independent, read-only deep copy
   (including wrapper/container type schema and checkpoint metadata) of ONLY the selected Pass 1
   endpoints BEFORE subsetting or calling Pass 2, then deterministically re-run ONLY the selected
   hero worlds from their exact initial checkpoints and controls under `pass2_policy` (`tier="viz"`
   or `"forensic"`).
4. **Fail-Closed Parity Gate:** `verify_endpoint_parity` compares Pass 2 vs the immutable Pass 1
   snapshots for every selected hero world (asserting exact key-set match against `expected_worlds`,
   strict wrapper/container/type structural equality such as refusing `Checkpoint` vs raw state
   substitutions, canonical model/spec/layout identity equality across `Checkpoint.layout`,
   `WindowedResult.spec`, and explicit `model_fingerprint`/`layout_fingerprint`/`spec_fingerprint`/
   `model_id`/`state_layout` attributes, checkpoint metadata equality, and bitwise leaf equality at
   default `rtol=0.0, atol=0.0`). Any missing/extra hero ID, buffer-aliasing drift, model/layout
   substitution, structural/type mismatch, shape/dtype mismatch, or non-finite value raises
   `EndpointParityError` (a `NumericalError` / `RuntimeError`) before returning.

The orchestrator works directly on `BatchSpec` (via `vector_windows`) and accepts a generic
`runner(ensemble, recording_policy, checkpoints=...)` callback for alternative backends such as
fused CUDA engines.

---

## 5. Thin Declarative `ModelVizSchema` & Pure-Host `@3` Bridge

Models and projects only declare an immutable `ModelVizSchema` (channels, entity/population
metadata, optional `BodyModelBinding`, discrete event channels, and physical approximation
metadata) in `cells.records.gpu_spatial_replay`.

`export_gpu_spatial_replay` and `gpu_run_input_from_viz_telemetry` transform finished host NumPy
arrays into checked `cells.experiment_package@3` bundles (failing closed with `RecordingRefused`
if a higher-rank `[T, B, M, ...]` telemetry channel lacks an explicit `VizChannelSpec.reduction` or
`channel_reducers[name]` entry, if a discrete event references an undeclared entity ID, or if
recorded discrete events would be discarded without `allow_discard_events=True`), supporting:

- `populations@1` (hundreds to 10,000+ bodies with optional `lifetimes@1`), canonically ordering
  unsorted `uint32` population world IDs (and all aligned position/pose/direction/validity/quantity
  tracks plus discrete event routing) in ascending original-ID order so `@3` `numbers` directly
  carries true world IDs, recording lossless `population_world_mapping` (`member_world_ids`,
  `source_world_order`, `member_to_world_id`) in `evidence.json` (including for non-`uint32` or
  non-integer IDs), propagating per-world, per-frame `validity` masks into EVERY dependent
  population track (position/pose/direction AND every quantity track), enforcing declared
  `simulation_end_time_s` / `horizon_time_s` coverage (marking truncated telemetry `"partial"` with
  an `uncovered-horizon-tail` reduction and refusing past-end events), marking partial/failed
  completion status, recording `masked-invalid-samples` in `detail.recording_reduction`, and
  summarizing validity/refusals in `evidence.json`,
- `body_model@1` (`rod_bacterium`, taxon `83333`) with `"simulated"` `phase_attachment@1` tracks
  and body counter-roll composed into unit-norm hemisphere-continuous `rigid_pose` quaternions,
- `events@1` with compact switch streams, exact transition boundaries, population-member events
  (`<domain_id>:<number>`) preserved in population-only exports, and explicit overflow diagnostics
  (`discrete-event-overflow` in `detail.recording_reduction` and `evidence["discrete_events"]`),
- `field_rule@1` (analytical fields) and `field_grid@1` / `field_exchange@1` (3-D grids & uptake),
- Multi-arm `parameters` and `comparisons` (`control`, `sweep`, `models`),
- Authentic `engine_source()` provenance and real UTC timestamps, validated end-to-end by
  `cells.records.spatial_replay_validate`, `visualizer/tools/pack_replay.py`, and
  `visualizer/tools/check_replay_package.py`.
