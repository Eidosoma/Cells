# Live / Event-Time Public Motor Control and Stateful Segment Continuation (FR-87): Architectural Design Note

Date: 2026-12-09 (UTC)
Status: **Landed (FR-87)** — merged to `main` at `405f0a28e` (tag `fr87-live-motor-control-landed-2026-12-09`, D495)
Models covered: `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with `cells.kind.transporter@1` rotors (CPU FP64 execution).
Related designs: `docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md` (FR-85, D490), `docs/COUPLED_ROTARY_LOAD_DESIGN.md` (FR-78, D481), `docs/ROTARY_LOAD_DESIGN.md` (FR-61/FR-62, D463), `docs/MOVING_FIELD_EXCHANGE_DESIGN.md` (FR-84).

---

## 1. Purpose and Generality (D144)

FR-85 (`c2ebd3258`, D490) established piecewise-constant **offline prescribed** schedules for per-shaft rotational sense (`direction` $\in \{+1, -1\}$), uncoupled scalar viscous drag (`drag`), and coupled symmetric positive-definite (SPD) physical resistance matrices (`experiment.rotor_coupling_controls`), where Cells owns the orthogonal-involution motor-frame transform ($R_{\text{motor}} = \Gamma R_{\text{phys}} \Gamma$, $\boldsymbol{\tau}^{\text{motor}}_{\text{ext}} = \Gamma \boldsymbol{\tau}^{\text{phys}}_{\text{ext}}$), closes each preceding interval cleanly before switching, and preserves continuous shaft angles, signed cycle extents, mechanical work, Cholesky-mode viscous dissipation, and all conservation ledgers.

Offline schedules require every switch timestamp $t_k$ and control tuple $(\Gamma_k, R_{\text{phys}, k}, \boldsymbol{\eta}_k, \boldsymbol{\tau}_{\text{ext}, k}, \boldsymbol{\ell}_k)$ to be known at $t = 0$. Many general biophysical and mechanochemical experiments instead require **online, closed-loop, or event-driven control**, where an outer feedback law, stochastic switching calendar (e.g., continuous-time Markov jump process), or live state observer inspects the current electrochemical and mechanical state at runtime and decides the next shaft gear/sense, coupled SPD hydrodynamic resistance matrix, scalar drag, external torque, or lock state dynamically at an arbitrary event time $t_{\text{mark}}$.

This document specifies a 100% general, neutral Cells execution capability (**FR-87**) that:
1. Compiles `@3` or `resolved_pump_composite@1` **exactly once** and executes arbitrary sequences of online on-grid and off-grid control switches with **zero JAX re-tracing and zero XLA recompilation**.
2. Closes every preceding interval $[t_{\text{cur}}, t_{\text{mark}}]$ cleanly under the prior control before applying the next control atomically, with zero edge impulse and exact parity against offline FR-85 replay.
3. Preserves full conservation accounting (`material`, `charge`, `electrode`, `reservoir_work`, `energy`, `rotor_energy`, `rotor_turns`, and all composite operator ledgers), `cells.heat.trapezoid_nonnegative@1` (FR-72), and `row_checks="device"`.
4. Supports standard bit-for-bit split-checkpoint persistence and restart (`cells.records.io.write_snapshot` / `load_snapshot`) carrying active live rotor controls and history cleanly across process boundaries.
5. Maintains strict **D148 static-absence** (`0`-diff jaxprs, layouts, states, controls, and snapshots for every existing offline world).

---

## 2. Audit of Today's Capabilities and Gaps (`main` `d7788d4c4`)

Before proposing new APIs, we audit what Cells' existing execution stack (`runner.py`, `windows.py`, `grid.py`, `records/io.py`, `transporter.py`, `surface_pump_v3.py`, `pump_composite.py`) already provides and where it refuses, stalls, or recompiles if driven as an online controller.

### 2.1 What Already Works Today

1. **Dynamic device control pytrees (`ScheduledRotorEntry`):**
   In `src/cells/kinds/transporter.py` (`declared_fields` L2431–2443, `control_values` L1030–1096, `_turning_coupled` L3496–3524, `_rotor_values` L3715–3755, `book` L4189–4202), all FR-85 rotor controls—`rotor_direction`, `rotor_drag_gamma`, `rotor_resistance_matrix_ctrl`, `rotor_resistance_chol_ctrl` ($C_{\text{phys}} = L_{\text{phys}}^T$), `rotor_torque_pN_nm`, and `rotor_lock`—are **dynamic runtime array leaves** of `Control`, never compile-time static constants. The physical-to-motor coordinate transform `overdamped_rotor.motor_frame_load(r_phys, torque_w, dir_w)` already runs dynamically inside every IMEX stage.
2. **Fixed-width masked scan rollout (`_compiled_window_rollout`) and compiled device checks (`DeviceRowChecks`):**
   - `src/cells/execution/runner.py` (`_window_rollout`, L263–292) already compiles a single fixed-width `jax.lax.scan` of width `W_win` accepting dynamic arrays `(state, steps, controls, parameters, active, enabled)`. Disabled slots (`enabled[i] == False`) bypass `checked_step` via `jax.lax.cond(real_step & previous_ok, ...)` without touching state or evaluating padded controls. Dynamic `steps` already accepts variable step sizes $h \le \Delta t$ in any slot.
   - `src/cells/execution/row_checks.py` (`_window_checks` L146–178, `DeviceRowChecks` L221–304) already compiles a single fixed-width device check executable accepting dynamic `(start, history, count, first_step, parameters, constants)` with guard-band handback (`HOST_DECIDES_ABOVE = 0.5`) to host `model.check_values`.
3. **State-only conservation ledgers:**
   Both `surface_pump_v3.check_values` (L7157–7175) and `pump_composite.Composition.check_values` (L2867–2920), as well as their device counterparts, check all ledgers strictly from `(state, layout, steps)`—never reading experiment control schedules from `spec`. In particular, `rotor_turns` checks `rotor_angle_rad - rotor_geared_turn_rad` (accumulated per step in `transporter.book` under that step's held `control.rotor_direction`), and `rotor_energy` checks `rotor_population_energy_pJ + rotor_external_work_pJ - rotor_dissipated_energy_pJ`.
4. **Offline `branch_checkpoint` at exact switch boundaries:**
   `runner.branch_checkpoint(original, checkpoint, changed)` (L164–190) already allows mutating future `rotor_controls` and `rotor_coupling_controls` strictly at `t >= checkpoint.time` **provided** `original.model == changed.model` (meaning `ScheduledRotorEntry` flags already matched at $t = 0$), past `KindChange` records for `t < checkpoint.time` are identical, and `checkpoint.time` remains an exact boundary of `EventGrid(changed)`.

### 2.2 Concrete Gaps Preventing Online / Event-Driven Control Today

| Gap | Exact Code Location | Runtime Consequence |
|---|---|---|
| **G1. Per-switch XLA recompilation & $O(K^2)$ host re-parsing** | `runner.py:168-190, 449, 478-490`, `windows.py:201-205` | `_WindowExecution` asserts `window_execution.spec is not spec` and discards compiled executables when `run_windowed()` returns. Every `branch_checkpoint` round-trips `spec.to_dict()` $\to$ `parse_spec()` $\to$ `checked_grid()` over the entire growing history $[0, T_{\text{end}}]$ $\to$ `initialise()` twice $\to$ full XLA lowering & compilation (~20–60 s cold on CPU per coupled 5-shaft world). 100 online switches waste 30–100 minutes recompiling identical XLA code. Using `runner.run()` also changes the static `lax.scan` trip count on every segment length. |
| **G2. Static-absence structure mismatch on activation** | `transporter.py:566-580, 1781-1799`, `surface_pump_v3_spec.py:1344-1354` | `RotorDeclaration.with_schedule` binds `(scheduled_direction, scheduled_drag, scheduled_resistance)` at parse time. If a base spec omitted `rotor_controls.direction` or `rotor_coupling_controls` at $t = 0$, `branch_checkpoint` refuses adding them later (`original.model != changed.model`) because `STATE_TYPE` lacks `rotor_geared_turn_rad` and `CONTROL_TYPE` lacks the FR-85 control fields. |
| **G3. No online event-time advance to arbitrary off-grid marks** | `grid.py:233-295`, `runner.py:403-405` | `EventGrid(spec)` requires all off-grid split times to be declared before `run()` starts. There is no stateful session that advances an existing compiled rollout from $t_{\text{cur}}$ to a newly decided on-grid or off-grid $t_{\text{mark}}$, closes $[t_{\text{cur}}, t_{\text{mark}}]$ under the old control, and rejoins the zero-anchored lattice $k \Delta t$ afterward. |
| **G4. Observations/readouts bound to static `spec`** | `surface_pump_v3.py:7873-7880`, `pump_composite.py:3003-3029` | `observe_history(times, history, layout, requested, spec)` unconditionally calls `control_values(spec, requested)`. Without passing live controls or updating `spec`, inspecting live readouts (`rotor_speed_rad_s`, `rotor_population_torque_pN_nm`, `cycle_rate_fmol_s`) after a live switch reads stale $t = 0$ controls. |
| **G5. No live-control checkpoint/restart or history export** | `state.py:36-46`, `records/io.py:86-231` | `Checkpoint` holds `(state, layout, time, step_index, event_index, energy_check)` only; it carries no live control state or applied control history. Saving a snapshot at an off-grid online mark fails `validate_checkpoint` unless the snapshot's `spec` carries the exact past split marks and active controls up to `checkpoint.time`. |
| **G6. No unified fixed-`dt` operator guard for off-grid live marks** | `continuum_field_exchange.py` (lifted in **D540 `4c3f536ce`**), `liquid_routing.py:2074, 2391-2408` | Originally both `continuum_field_exchange@1` and non-idle `liquid_routing@1` precomputed fixed-$\Delta t$ operators in `layout` and failed on any step $|h - \Delta t| > 10^{-6}\Delta t$. **D540 (`4c3f536ce`)** lifted this restriction on `continuum_field_exchange@1` by adding Markovian `field_substep_elapsed_s` so exact off-grid motor-event sub-stepping runs on a fixed continuum field clock (removing `continuum_field_exchange@1` from `_FIXED_DT_ALWAYS`), while active `liquid_routing@1` remains on-grid only and fails closed on off-grid marks before stepping. |

---

## 3. Public Architecture: Option Comparison and Locked Design

### 3.1 Options Considered

| Criterion | Option A: Extend `runner.py` / `branch_checkpoint` + global compile cache | Option B: Thin compiled single-step wrapper (`step_once(state, dt, ctrl)`) | Option C (**LOCKED**): Dedicated `cells.execution.live_session.LiveMotorSession` |
|---|---|---|---|
| **Zero recompilation (`compile_count == 1`)** | Fragile: requires global mutable cache keyed by structure & width; risks memory retention across runs | Compiles once, but dispatches into XLA on every single $\Delta t$ step (5–20$\times$ Python dispatch overhead on CPU) | **Guaranteed structurally**: session instance owns one fixed-width `jax.stages.Compiled` rollout (`_compiled_window_rollout`) + optional `DeviceRowChecks`, compiled once and released cleanly on `close()` / GC |
| **Per-switch host latency** | Poor: $O(K^2)$ `to_dict()` $\to$ `parse_spec()` $\to$ full `checked_grid()` on every switch | Fast per switch, slow per step | **$O(1)$ per switch (< 0.1 ms)**: validates only updated rotor fields + $G \times G$ Cholesky ($G \le 16$) + host `control_domain` check |
| **Zero-anchored grid, D283 & composite schedules** | Re-evaluates whole schedule | Caller must reimplement grid, D283 snapping, operator controls, and `check_values` (high bug risk) | **First-class**: exact zero-anchored lattice + precomputed non-rotor `base_clock` lookup + `bind_step_checks` + automatic `DeviceRowChecks` / host fallback |
| **D148 static-absence risk** | High: modifies hot paths in `runner.py` and `windows.py` | Low, but bypasses `runner`/`row_checks` contracts | **Zero**: `runner.py`, `windows.py`, `grid.py`, `io.py`, and all traced JAX step kernels remain untouched |
| **Snapshot & FR-85 replay parity** | Requires caller to maintain growing JSON manually | Requires custom serialization format | **Standard `cells_complete_numerical_checkpoint` (schema v1)** + 1-line `export_fr85_controls()` / `export_replay_spec()` |

### 3.2 Locked Architecture: `cells.execution.live_session`

We lock **Option C**: a dedicated public execution module `src/cells/execution/live_session.py` centered on **`LiveMotorSession`**, **`LiveRotorControlSnapshot`**, and **`LiveSegmentResult`**.

```mermaid
flowchart TD
    BaseSpec["Base SimulationSpec (@3 or composite@1 with rotors)"] --> Normalize["Capability Normalization (t=0 FR-85 ScheduledRotorEntry)"]
    Normalize --> Preflight["Preflight Checks (CPU, IMEX, no X2/RK4/projective/fine_windows, no future rotor schedules)"]
    Preflight --> CompileOnce["Fixed-Width Compiled Rollout + Optional DeviceRowChecks (Compiled ONCE: compile_count == 1)"]
    Controller["Outer Closed-Loop / Event-Driven Controller"] -->|"1. Inspect state/readouts"| Readouts["observe() / readouts() / checkpoint"]
    Controller -->|"2. Atomic update"| SetCtrl["set_rotor_controls(directions, coupling_resistance, drag, torque, locked)"]
    SetCtrl -->|"Single source of truth: transporter.py SPD + Cholesky + control_domain"| Staged["Staged Live Control Row & History"]
    Controller -->|"3. Event-time continuation"| Advance["advance_to(t_mark) / advance_by(duration)"]
    Advance --> GridSlice["Zero-Anchored Event-Split Grid + D283 Snap/Near-Miss + Fixed-dt Operator Guard"]
    GridSlice --> ChunkLoop["Fixed-Width Chunk Loop (W_win): base_change_controls[idx] + live rotor overlay"]
    ChunkLoop --> CompileOnce
    CompileOnce --> RowChecks["DeviceRowChecks / Host check_values + Segment-Atomic Commit"]
    RowChecks --> SegResult["LiveSegmentResult"]
    Staged --> Export["export_fr85_controls() / export_replay_spec()"]
    RowChecks --> Snapshot["save_snapshot() -> standard cells.records.io.write_snapshot"]
    Snapshot --> Reload["LiveMotorSession.load_snapshot() -> bitwise-identical resume"]
```

---

## 4. Detailed Technical Specification

### 4.1 Capability Activation Without Touching Offline Models (Zero-Diff D148)

When `LiveMotorSession(spec, *, policy=DEFAULT_POLICY, live_direction="auto", live_resistance="auto", live_drag="auto", checkpoint=None)` is constructed:

1. **Validate base `spec`:** Accepts a parsed `SimulationSpec` or raw config dict (validated via `parse_spec` if dict or unparsed, reusing `windows._validate_simulation_spec`).
2. **Resolve capability flags** from `declaration: transporter.RotorDeclaration`:
   - `live_direction`: `"auto"` $\implies$ `any(r.turned for r in declaration.rotors)`. Explicitly passing `True` when no rotor is turned fails closed (`live_session_capability_unavailable`).
   - `live_resistance`: `"auto"` $\implies$ `bool(declaration.couplings)`. Explicitly passing `True` when `declaration.couplings` is empty fails closed (`live_session_capability_unavailable`).
   - `live_drag`: `"auto"` $\implies$ `any(r.id not in coupled_ids and r.drag_value > 0.0 for r in declaration.rotors)`. Explicitly passing `True` when no uncoupled positive-drag rotor exists fails closed (`live_session_capability_unavailable`).
   - (`torque` on rotors with `external_source is not None` and `locked` on all rotors are always dynamic fields of `RotorEntry`.)
3. **Seed trivial $t = 0.0$ FR-85 entries on the session's internal `_base_spec`:**
   - First verify that `spec` declares **no** rotor schedule breakpoints strictly after `start_time` (`0.0` for fresh runs; `checkpoint.time` on snapshot resume) in `rotor_controls` or `rotor_coupling_controls`; otherwise refuse fail-closed (`live_session_future_rotor_schedule`).
   - If `live_direction` is enabled and no rotor declares a `direction` series yet, seed `{"time": 0.0, "direction": 1}` for each turned rotor (retaining any existing $t = 0$ direction value if already present).
   - If `live_resistance` is enabled and a coupling `c` declares no `rotor_coupling_controls` entry yet, seed `{"coupling_id": c.id, "per": c.resistance_per, "resistance": [{"time": 0.0, "matrix": c.resistance_value}]}`.
   - If `live_drag` is enabled and an uncoupled positive-drag rotor `r` declares no `drag` series yet, seed `{"time": 0.0, "drag": r.drag_value}`.
   - Re-parse the normalized spec once via `parse_spec` (at session construction only).
4. **Why this is clean:**
   - `RotorDeclaration.with_schedule` automatically emits the exact FR-85 `ScheduledRotorEntry` with `rotor_geared_turn_rad` in `STATE_TYPE` and `rotor_direction`, `rotor_drag_gamma`, `rotor_resistance_matrix_ctrl`, `rotor_resistance_chol_ctrl` in `CONTROL_TYPE`.
   - Zero new state axes, zero new layout fields, zero new control fields, and zero changes to any JAX step kernel or offline `SimulationSpec`.

### 4.2 Zero-Anchored Event-Split Time Grid & Off-Grid Event Marks

To guarantee **exact bitwise parity** between an online session and offline FR-85 replay (`EventGrid`), `advance_to(t_mark)` uses the **zero-anchored event-split lattice**—never re-anchoring the lattice to off-grid switch times.

Given current session time $t_{\text{cur}}$, nominal step $\Delta t = \text{spec.execution.dt}$, horizon $T_{\text{end}} = \text{spec.experiment.end\_time}$, and sorted non-rotor schedule breakpoints $B_{\text{base}} = \{c.\text{time} : c \in \text{\_base\_spec.experiment.changes}\}$:

1. **Input validation on `t_mark`:**
   - Must be a finite real number (`not isinstance(t_mark, bool) and isinstance(t_mark, (int, float)) and math.isfinite(t_mark)`), converted to `float`.
   - Strict monotonicity: if `t_mark <= t_cur` or `clock_instants.same_instant(t_mark, t_cur)`, raise `ConfigError("live_session_invalid_time: ...")`.
   - Horizon bound: if `t_mark > T_end` and not `same_instant(t_mark, T_end)`, raise `ConfigError("live_session_invalid_time: ...")`.
2. **D283 same-instant snapping & near-miss refusal (exact `EventGrid._near_point` parity):**
   - Identify the bracketing nominal lattice indices $(k_{\text{lo}}, k_{\text{hi}})$ around `t_mark` via integer arithmetic ($k \cdot \Delta t$, exact binary guard around `floor(t_mark / dt)` without quotient drift) plus $T_{\text{end}}$ and any adjacent point in $B_{\text{base}}$.
   - **Snap:** If `same_instant(t_mark, p)` (within `ROUNDING_ULPS = 4` ULPs) for a lattice point $p = k \cdot \Delta t$, $T_{\text{end}}$, or $p \in B_{\text{base}}$, set `t_applied = p` and record `(float(t_mark), float(p))` in `snapped_events`.
   - **Near-miss refusal:** If `t_mark` did not snap, check:
     - `grid.near_miss(t_mark, p, step)` (`abs(t_mark - p) <= 1e-6 * step`) against bracketing nominal points $(p_{\text{lo}}, p_{\text{hi}})$ (matching `EventGrid._near_point` L322–339), AND
     - `t_mark - t_cur <= grid.NEAR_MISS * dt` (preventing vanishingly small sub-steps between two closely spaced online marks in the same cell).
     If either triggers, raise `ConfigError("live_session_near_miss_time: ...")`.
3. **Fixed-$\Delta t$ operator guard:**
   - Check whether `t_applied` is on-grid (`clock_instants.on_grid(t_applied, dt) is not None` or `same_instant(t_applied, T_end)` when $T_{\text{end}}$ is itself on-grid).
   - If `self.fixed_dt_operators` is non-empty and `t_applied` is off-grid, raise `ConfigError("live_session_off_grid_fixed_dt_operator: ...")` **before** executing any step.
4. **Construct exact segment boundary array `seg_times`:**
   - Collect all nominal lattice points $k \cdot \Delta t$ strictly in $(t_{\text{cur}}, t_{\text{applied}})$.
   - Collect all non-rotor base breakpoints $b \in B_{\text{base}}$ strictly in $(t_{\text{cur}}, t_{\text{applied}})$.
   - Form `seg_times = np.array(sorted({t_cur, *nominal_pts, *base_pts, t_applied}), dtype=np.float64)` and `seg_steps = np.diff(seg_times)`.
   - Verify `self.step_index + len(seg_steps) <= spec.execution.max_steps` (else raise `ConfigError("live_session_max_steps_exceeded: ...")`).
   - Run pre-bound `self._step_checks(seg_steps)` (`model.bind_step_checks(self._base_spec)`).
5. **Exact interval closure & zero edge impulse:**
   - Every step $[t_k, t_{k+1}]$ in `seg_times`—including the final off-grid sub-step $h = t_{\text{applied}} - k_{\text{last}}\Delta t$ (or $h = t_{\text{applied}} - t_{\text{cur}}$ when both lie in one cell)—is integrated using the **OLD** control staged prior to `advance_to(t_mark)`.
   - After `advance_to(t_mark)` returns, calling `set_rotor_controls(...)` stages the **NEW** control strictly for $[t_{\text{applied}}, \dots)$.
   - On the next `advance_to(t_next)`, the first step starts at $t_{\text{applied}}$ and steps to $(k_{\text{last}} + 1)\Delta t$ (or directly to $t_{\text{next}}$ if $t_{\text{next}} < (k_{\text{last}} + 1)\Delta t$) under the NEW control.
   - Because `seg_times` matches `EventGrid(replay_spec)` element-for-element and every `seg_steps[i] = seg_times[i+1] - seg_times[i]` is computed by the exact same float64 subtraction, **online and offline step sizes match to 0 ULP**.

#### Example Trace (Off-Grid Mark + Rejoin)
With $\Delta t = 0.001\text{ s}$:
- `advance_to(0.00837)` under control $u_0$:
  `seg_times = [0.0, 0.001, 0.002, ..., 0.008, 0.00837]` (8 steps of `0.001` + 1 final sub-step `0.00037`).
- `set_rotor_controls(u_1)` at $t = 0.00837$.
- `advance_to(0.012)` under control $u_1$:
  `seg_times = [0.00837, 0.009, 0.010, 0.011, 0.012]` (1 rejoin sub-step `0.00063` + 3 steps of `0.001`).
- Offline FR-85 replay with breakpoint `(0.00837, u_1)` yields `EventGrid = [0.0, 0.001, ..., 0.008, 0.00837, 0.009, 0.010, 0.011, 0.012]`—**identical bit-for-bit**.

### 4.3 Composite Operator Interaction Matrix

`pump_composite.rotor_errors` (L285–333) currently admits five composite operators beside declared rotors. Their exact interaction with variable off-grid sub-steps $0 < h < \Delta t$ in `LiveMotorSession` is:

| Composite Operator | Step Parts | Variable Sub-Step $h < \Delta t$ | Exact Engine Reason & Live Session Policy |
|---|---|---|---|
| `cells.operator.cell_owned_compartments@1` | Declaration-only (`EVENT=False`, `SPLIT=False`) | **Admitted (on-grid & off-grid)** | Zero step parts; adds no step-size restriction beyond `@3` IMEX bounds. |
| `cells.operator.local_species_reactions@1` (passive closed reactions admitted by `buffered_proton_composition`) | `SPLIT=True` (`SSPRK(3,3)` half-step) | **Admitted (on-grid & off-grid)** | `half_step(state, h, ...)` consumes dynamic $h = \frac{1}{2}\Delta t_{\text{step}}$ directly (`species_reactions.py:2212`); stability bound $h \max L \le \frac{1}{2}$ holds for every $h \le \frac{1}{2}\Delta t$; `control_values` evaluates right-continuously at arbitrary times. |
| `cells.operator.scheduled_bath_composition@1` (including FR-83 `BufferedScheduledBathComposition`) | `EVENT=True`, `SPLIT=False` | **Admitted (on-grid & off-grid)** | `apply_events` (`bath_schedule.py:835-900`) is $\Delta t$-independent (compares held vs target composition); zero-anchored lattice keeps every declared bath event on its exact $k \Delta t$ boundary; measured-region `MEASURED_DT` is an upper bound ($\Delta t_{\text{step}} \le \Delta t$). Between bath breakpoints, `due` is `False` on off-grid sub-steps. |
| `cells.operator.liquid_routing@1` | `EVENT=True`, `SPLIT=True` (exact matrix-exponential flow propagator) | **On-grid ONLY when active (`events` or `flows` non-empty); fail-closed off-grid** | Flow propagators are precomputed in `layout` for `p.routing_half_step_s = dt / 2`; both `bind_check_steps` (`liquid_routing.py:2391-2408`) and device `apply_half_step` (`liquid_routing.py:2074`) require $|\Delta t_{\text{step}} - \Delta t| \le 10^{-6}\Delta t$. On-grid live rotor switches (`on_grid(t_mark, dt) is not None`) are fully admitted; off-grid marks raise `ConfigError(live_session_off_grid_fixed_dt_operator)`. (An idle router with empty `events` and `flows` imposes no fixed-$\Delta t$ guard.) |
| `cells.operator.continuum_field_exchange@1` | `EVENT=True`, `SPLIT=True` (3D Strang ADI-CN + finite staging) | **Admitted on-grid & off-grid (updated in D540 `4c3f536ce`)** | ADI-CN Thomas/Sherman-Morrison factors remain precomputed in `layout` for the fixed field clock $K_{\text{exch}} \Delta t$, and **D540 (`4c3f536ce`)** added Markovian `field_substep_elapsed_s` so off-grid motor-event sub-stepping splits cell/rotor integration inside a step while staging, unstaging, ADI-CN diffusion, and port moves stay strictly on the fixed continuum field clock (`field_substep_elapsed_s == 0.0` & `field_step_count % K_exch == 0`; `continuum_field_exchange@1` removed from `_FIXED_DT_ALWAYS`, mid-step division guarded by `moving_slot_division@1`). Active `liquid_routing@1` above remains on-grid only. |

Additionally, because `advance_to` always runs `self._step_checks(seg_steps)` before stepping, any future operator admitted beside rotors with a fixed-$\Delta t$ `bind_check_steps` automatically fails closed.

### 4.4 Atomic Live Control Updates (`set_rotor_controls`) — Single Source of Truth

```python
snapshot = session.set_rotor_controls(
    *,
    directions: Mapping[str, int] | Sequence[int] | None = None,
    coupling_resistance: Mapping[str, MatrixLike] | MatrixLike | None = None,
    drag: Mapping[str, float] | Sequence[float] | None = None,
    torque: Mapping[str, float] | Sequence[float] | None = None,
    locked: Mapping[str, int] | Sequence[int] | None = None,
    coupling_per: Mapping[str, str] | str | None = None,
) -> LiveRotorControlSnapshot
```

**Semantics and single-source validation:**
1. **Merge-with-current, atomic commit (strong exception guarantee):** Omitted (`None`) parameters keep their currently staged values. Passing all `None` raises `ConfigError("live_session_empty_control_update: ...")`. All supplied parameters are validated completely on temporary copies before mutating any attribute on `self`. If any validation fails, `self` is 100% unchanged.
2. **Per-channel validation reusing `transporter.py`:**
   - **`directions`:** Requires `live_direction=True` (else `live_session_capability_not_enabled`). Accepts `{rotor_id: int}` (refusing unknown IDs or free rotors) or length-$W$ sequence/1D array in declared rotor order (free rotor slots must be `+1`). Every element must be strict integer `-1` or `+1` (booleans, floats `1.0`/`-1.0`, `0`, `2`, strings, `None`, non-int numpy dtypes refused—matching `transporter._direction_points`).
   - **`coupling_resistance`:** Requires `live_resistance=True` and non-empty `declaration.couplings`. Accepts `{coupling_id: matrix}` (unknown ID refused) or a bare 2D matrix **only** when `len(declaration.couplings) == 1`. Rejects non-2D arrays, boolean/complex/object/string dtypes, NaN/Inf, wrong $G \times G$ dimensions, asymmetric matrices ($|R_{ij} - R_{ji}| > 10^{-12}\max(1, |R_{ii}|, |R_{jj}|)$), and non-SPD / near-singular matrices via shared **`transporter.validate_live_spd_matrix`** $\to$ **`transporter._validate_spd_matrix`** (L2140–2197). Optional `coupling_per` must match each coupling's declared `c.resistance_per` (`"rad_per_s"` or `"Hz"`).
   - **`drag`:** Requires `live_drag=True`. Accepts `{rotor_id: float}` (unknown ID refused; **coupled rotor ID refused fail-closed** directing caller to `coupling_resistance`) or length-$W$ sequence **only** when the world has no coupled rotors. Values must be positive finite numbers (`> 0`, booleans/NaN/Inf refused) in each rotor's declared `r.drag_per` units, converted via `overdamped_rotor.drag_per_rad(val, r.drag_per)`.
   - **`torque`:** Accepts `{rotor_id: float}` (unknown ID refused; rotor with `external_source is None` refused fail-closed) or length-$W$ sequence only when every rotor declares `external_source`. Values must be signed finite numbers (`transporter._signed_finite`, booleans refused), in `pN·nm`.
   - **`locked`:** Accepts `{rotor_id: int}` or length-$W$ sequence. Every value must be strict integer `0` or `1` (booleans/floats/other integers refused, matching `transporter._lock_points`).
3. **Shared block-diagonal matrix & Cholesky assembly (`transporter.assemble_coupled_resistance_step`):**
   - Factor the exact global $[W, W]$ assembly from `transporter.control_values` (L1041–1086)—including uncoupled diagonal fill, ascending global rotor index permutation `order = np.argsort(idx)` prior to `np.linalg.cholesky`, scattering into global `[W, W]`, and transposing $C_{\text{phys}} = L_{\text{phys}}^T$—into a pure host helper `transporter.assemble_coupled_resistance_step(...)` called by **both** `transporter.control_values` and `LiveMotorSession`.
   - Crucially, `sym_declared` (in declared `per` units) is stored in `LiveRotorControlSnapshot`, and conversion to `rad_per_s` (`val / (2*pi)` for `"Hz"`) follows the exact floating-point operation order of `transporter.control_values`, guaranteeing **0-ULP bitwise identity** between live control arrays and FR-85 replay control arrays.
   - The gear-coordinate transform $R_{\text{motor}} = \Gamma R_{\text{phys}} \Gamma$ and $\boldsymbol{\tau}^{\text{motor}}_{\text{ext}} = \Gamma \boldsymbol{\tau}^{\text{phys}}_{\text{ext}}$ stays **exclusively inside `overdamped_rotor.motor_frame_load`** on the device (`transporter.py:3519`); `LiveMotorSession` never duplicates it.
4. **Defense-in-depth `control_domain` check:**
   - Before committing the staged control row, construct the single-step `Control` pytree row and assert `bool(transporter.control_domain(ctrl_row, host_layout, xp=np))` (L4211–4253). Any failure raises `ConfigError("live_session_control_domain_invalid: ...")` without mutating session state.
5. **History update:**
   - If `self._control_history[-1].time == self.time` (zero steps taken since the last update or off-grid hold mark at `self.time`), replace the tail record with the new `LiveRotorControlSnapshot(..., is_control_change=True)`.
   - Otherwise append a new `LiveRotorControlSnapshot(time=self.time, ..., is_control_change=True)`.

### 4.5 Compiled Execution Path, Zero-Recompilation Guarantee, and Transaction Semantics

1. **Precomputed non-rotor controls ($O(1)$ per segment):**
   At initialization, compute once:
   - `self._base_clock = np.asarray([c.time for c in self._base_spec.experiment.changes], dtype=np.float64)`
   - `self._base_change_controls = schedule.control_values(self._base_spec, self._base_clock)`
   - `self._parameters = jax.device_put(model.parameters(self._base_spec, self._checkpoint.layout), device)`
   - `self._active = self._checkpoint.layout.active`
   - `self._step_checks = model.bind_step_checks(self._base_spec)`
   - `self._row_checks = row_checks.DeviceRowChecks.build(self._base_spec, self._checkpoint, device)` (when `policy.row_checks == "device"`).

2. **Chunked fixed-width execution (`W_win = min(policy.window_steps, max(1, spec.execution.max_steps))`):**
   Inside `advance_to(t_mark)`:
   - Enforce `blas_threads.require_pinned("LiveMotorSession.advance_to")` (D190).
   - Partition `seg_times` (length $N + 1$, steps $N$) into consecutive chunks of at most $W_{\text{win}}$ steps.
   - For each chunk `[c_start : c_stop]` (`real_steps = c_stop - c_start <= W_win`):
     - Compute non-rotor controls via `idx = np.searchsorted(self._base_clock, chunk_times[:-1], side="right") - 1` and `jax.tree.map(lambda a: a[idx], self._base_change_controls)`.
     - Overlay the active live rotor control arrays broadcast to `(real_steps, ...)`.
     - Zero-pad `steps` and `controls` along axis 0 by `padding = W_win - real_steps` (preserving exact float64/int64/bool dtypes), and set `enabled = np.arange(W_win) < real_steps`.
     - **First chunk only (`self._compiled_rollout is None`, when `jit=True`):**
       Lower and compile `runner._compiled_window_rollout` once with `(state, steps, controls, parameters, active, enabled)` and static `(getattr(model, "rhs", None), getattr(model, "domain_valid", None), getattr(model, "checked_step", None))`. Increment `self._compile_count += 1`.
     - **Invoke `self._compiled_rollout(*args)` directly:** Because `jax.stages.Compiled.__call__` cannot re-trace or re-compile, `self._compile_count` is structurally locked to `1` for the entire lifetime of the session regardless of switch count or segment length.
     - Verify `valid[:real_steps]`; if any step fails, raise `NumericalError` immediately **without committing** any chunk of this `advance_to` call (segment-atomic rollback to pre-call `self._checkpoint`).
     - Run row checks:
       - If `policy.row_checks == "device"`: compile `self._row_checks` once on the first chunk (`self._row_checks_compile_count = 1`), launch `self._row_checks.launch(chunk_state, window_history, real_steps, chunk_step_index, self._parameters)`, evaluate `summary, outcome = self._row_checks.outcome(pending)`, and fall back to host `model.check_values(chunk_accepted, self._base_spec, steps=...)` whenever `outcome.decided_by == "host"` (guard band $> 0.5$ or failure).
       - If `policy.row_checks == "host"`: run `model.check_values(chunk_accepted, self._base_spec, steps=...)` directly.
   - **Segment-atomic commit:** Only after every chunk passes rollout validity and all ledger/domain/dissipation checks:
     - Update `self._checkpoint = Checkpoint(final_state, self._checkpoint.layout, float(t_applied), self.step_index + N, schedule.event_index(self._base_spec, float(t_applied)))`.
     - Merge chunk diagnostics into `self._diagnostics` via `windows.merge_diagnostics` and chunk device-check outcomes into `self._row_checks_report` via `row_checks.merge_outcomes`.
     - If `t_applied < self.end_time` and `t_applied` is off-grid (`on_grid(t_applied, dt) is None`), record an inspection/mark entry in `self._control_history` with `is_control_change=False` (carrying the currently active controls so `exact_grid=True` replay and snapshot validation know `t_applied` is an exact step boundary; overwritten cleanly if the caller next calls `set_rotor_controls` at `t_applied`).
   - **Eager mode (`execution.jit == False`):** Supported cleanly when `policy.row_checks == "host"` via `jax.disable_jit()` around `runner._discrete_rollout` (`compile_count == 0`); `row_checks="device"` refuses `jit=False` fail-closed via `row_checks.admit`.

### 4.6 Live Observations & Readouts (No Stale Controls, No Spec Reparse)

To allow closed-loop controllers to inspect instantaneous physical variables (e.g., `rotor_speed_rad_s`, `rotor_population_torque_pN_nm`, `cycle_rate_fmol_s`, `cycle_proton_motive_force_V`, `membrane_voltage_V`, concentrations, cumulative works and heat) without stale $t = 0$ controls or spec re-parsing:

1. Add an optional host-only keyword parameter `controls=None` to:
   - `surface_pump_v3.observe_history(times, history, layout, requested, spec, *, structure=None, controls=None)`
   - `pump_composite.Composition.observe_history(self, times, history, layout, requested, spec, *, controls=None)`
   When `controls is None` (all existing callers), both functions execute their exact existing `control_values(spec, requested)` path untouched. When `controls` is supplied (a stacked `CONTROL_TYPE` pytree of length `len(requested)`), `observe_history` uses it directly (and `pump_composite` slices/forwards the effective inner control to `self.inner.observe_history(..., controls=inner_ctrl_1)`).
2. **`session.observe()`**: returns the 1-row `model.Observations` at `(self.time, self._checkpoint.state)` under `self.current_controls` (matching FR-85's right-continuous convention: after `set_rotor_controls(u_new)` at `t_mark`, `observe()` immediately reflects `u_new`).
3. **`session.readouts()`**: evaluates `model.readouts(host_state, current_control_row, host_layout, xp=np)` directly for ultra-low-latency controller feedback loops.
4. **`advance_to(..., observe=...)`**: supports `observe="end"` (1-row `Observations` at `end_time` under the segment's active control), `observe="scheduled"` (rows in `spec.experiment.observation_times` falling in `(start_time, end_time]`), `observe="all"` (every accepted step boundary in the segment), explicit `Sequence[float]` of accepted times in `seg_times`, or `observe=None`.
5. **Group-total viscous heat reporting boundary (inherited from FR-78 / FR-85):** For coupled rotor groups, individual entries of `rotor_dissipated_energy_pJ` are ordering-dependent nonnegative Cholesky-mode allocations $10^{-9} N_r (L_{\text{phys}}^T \boldsymbol{\omega}^{\text{phys}})_i^2 \ge 0$. Consumers must report **group-total viscous dissipation** $\sum_{i \in g} Q_{\text{drag}, i}$ across coupled groups; per-shaft mechanical work ($W_{\text{pop}, i}$, $W_{\text{ext}, i}$), motor torque ($\tau^{\text{phys}}_{\text{motor}, i}$), and shaft speed ($\omega^{\text{phys}}_i$) are individually defined per shaft.

### 4.7 Continuity, Split-Checkpoint Persistence, and FR-85 Replay Export

#### Continuity Guarantee
Across every `set_rotor_controls` and `advance_to` call, `LiveMotorSession` never re-initializes or alters any field of `Checkpoint.state`:
- Capacitor plate charges & potentials (`amount_increment`, `extracellular_amount_increment`, `electrode_charge_transferred_C`, `electrode_work_pJ`, `reservoir_supplied`, `reservoir_work_pJ`),
- All cellular and extracellular species inventories and buffer states,
- Continuous unwrapped shaft angles (`rotor_angle_rad`) and cumulative geared turn integrals (`rotor_geared_turn_rad`),
- Signed cycle extents (`cycle_count`) and FR-50 one-way records (`cycle_forward_fmol`, `cycle_backward_fmol`, `cycle_one_way_gap_relative`),
- Accumulated motor work (`rotor_population_energy_pJ`), external torque work (`rotor_external_work_pJ`), Cholesky-mode viscous dissipation (`rotor_dissipated_energy_pJ`), and running ledger scales (`rotor_energy_scale_pJ`, `rotor_angle_scale_rad`),
- All FR-72 trapezoid heat/work companion bookings and all composite operator states/ledgers.

#### Exact Applied-Control History & FR-85 Export
- **`session.export_fr85_controls(*, include_inspection_marks: bool = False) -> dict`**:
  Returns a JSON-serializable dict containing `"rotor_controls"` and (when couplings exist and `live_resistance` is enabled) `"rotor_coupling_controls"` formatted strictly to the FR-85 schema (`docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md §2`):
  - Entries are emitted in canonical `declaration.rotors` / `declaration.couplings` order, starting at `time: 0.0` with strictly increasing timestamps.
  - When `include_inspection_marks=False` (default), redundant entries where a channel did not change (including `is_control_change=False` inspection marks) are compressed to the minimal FR-85 schedule (always keeping the $t = 0.0$ seed entry for enabled capabilities so `ScheduledRotorEntry` structure is preserved).
  - When `include_inspection_marks=True`, every off-grid segment mark is retained as a breakpoint so `EventGrid` reproduces the exact split steps.
- **`session.export_replay_spec(*, end_time: float | None = None, exact_grid: bool = True, observation_times: Sequence[float] | None = None) -> SimulationSpec`**:
  Constructs and validates via `parse_spec(...)` a standard offline FR-85 `SimulationSpec` combining `self._base_spec` with `export_fr85_controls(include_inspection_marks=exact_grid)`:
  - Default `end_time`: `self.time` when `self.time > 0.0`, else `self.end_time`. Fails closed (`ConfigError`) if `end_time < self.time`, `end_time > self.end_time`, or if a non-rotor scheduled operator declares an event at $t \ge \text{end\_time}$ (suggesting `end_time=session.end_time`).
  - Default `observation_times`: base `observation_times` filtered to $\le \text{end\_time}$ (falling back to `[0.0]` if empty).
  - Running `runner.run(replay_spec)` or `windows.run_windowed(replay_spec, policy=session.policy)` reproduces the live session's trajectory **bit-for-bit** (0 ULP on identical window width and CPU runtime; `< 1e-14` across distinct scan shapes).

#### Standard Split-Checkpoint Save / Load (Zero New Snapshot Schema)
- **`session.save_snapshot(directory: str | Path) -> Path`**:
  1. Builds `snap_spec = self.export_replay_spec(end_time=self.end_time, exact_grid=True)` (preserving the full declared horizon and all scheduled non-rotor events/observations).
  2. Syncs `ckpt = replace(self._checkpoint, event_index=schedule.event_index(snap_spec, self._checkpoint.time))`.
  3. Delegates directly to standard `cells.records.io.write_snapshot(directory, snap_spec, ckpt)`.
  - Because `snap_spec` contains all past off-grid marks $\le t_{\text{cur}}$ and the active right-continuous control at $t_{\text{cur}}$, `EventGrid(snap_spec)[ckpt.step_index] == ckpt.time` and `validate_checkpoint(snap_spec, ckpt)` pass unconditionally—whether `save_snapshot` is called at an on-grid mark or an off-grid mark, and whether called **before** or **after** `set_rotor_controls` at $t_{\text{cur}}$.
  - The written artifact is a 100% standard `cells_complete_numerical_checkpoint` (schema v1) with full SHA-256 manifest, `state.npz`, `spec_sha256`, `source_hashes`, and `runtime_identity`.
- **`LiveMotorSession.load_snapshot(directory: str | Path, *, policy=DEFAULT_POLICY) -> LiveMotorSession`**:
  1. Calls standard `saved = cells.records.io.load_snapshot(directory)` (enforcing every checksum, source hash, runtime identity, layout, and `validate_checkpoint` guard).
  2. Verifies the loaded spec satisfies `LiveMotorSession` preflight checks and contains no rotor schedule breakpoints strictly after `saved.checkpoint.time`.
  3. Infers `(live_direction, live_resistance, live_drag)` directly from `RotorDeclaration`'s `ScheduledRotorEntry` flags in `saved.spec` (preserving exact `STATE_TYPE` and `CONTROL_TYPE`).
  4. Reconstructs the complete `control_history` up to `saved.checkpoint.time` and active staged controls at `saved.checkpoint.time` directly from `saved.spec.experiment`, binds `self._checkpoint = saved.checkpoint`, and returns a ready session whose continuation is **bitwise identical** to an uninterrupted live run.

---

## 5. Module Placement, D148 Static-Absence, and Complete Fail-Closed Boundary Table

### 5.1 Exact Module Placement & Minimal Diff Footprint

| File | Change | D148 Impact on Offline Worlds |
|---|---|---|
| `src/cells/execution/live_session.py` **(NEW)** | `LiveMotorSession`, `LiveRotorControlSnapshot`, `LiveSegmentResult`, zero-anchored segment grid helper, compiled rollout/device-check lifecycle, snapshot save/load, FR-85 replay export | **None (0-diff):** Not imported by any offline path (`runner.py`, `windows.py`, `batch.py`, `vector_windows.py`, `models/`, `definitions/`). |
| `src/cells/kinds/transporter.py` **(SMALL HOST HELPER)** | Extract pure host helpers `validate_live_spd_matrix(mat, g, per, where)` (wrapping `_validate_spd_matrix`) and `assemble_coupled_resistance_step(declaration, *, drag_by_id, resistance_by_id)` (shared with `control_values` so Cholesky permutation and unit conversion have one single source of truth). | **None (0-diff):** Pure host NumPy helpers only; zero changes to `declared_fields`, `structure_entry`, `STATE_TYPE`, `LAYOUT_TYPE`, `CONTROL_TYPE`, `control_values` output bytes, or any traced JAX function. |
| `src/cells/models/surface_pump_v3.py` **(TINY HOST KWARG)** | Add optional `controls=None` kwarg to `observe_history(...)` (L7873; default `None` runs existing `control_values(spec, requested)`). | **None (0-diff):** Host-only NumPy observer; untouched when `controls is None`; never traced by JAX. |
| `src/cells/models/pump_composite.py` **(TINY HOST KWARG)** | Add optional `controls=None` kwarg to `Composition.observe_history(...)` (L3003; default `None` runs existing path; forwards effective inner control to `self.inner.observe_history(..., controls=...)`). | **None (0-diff):** Host-only NumPy observer; untouched when `controls is None`; never traced by JAX. |
| `src/cells/execution/runner.py`, `windows.py`, `grid.py`, `state.py`, `records/io.py`, `definitions/*` | **UNCHANGED** | **0 lines touched.** |

**D148 verification proof:** Every rotorless, static-rotor, coupled static-rotor, and offline FR-85 scheduled-rotor world produces bit-for-bit identical `to_dict()`, `fingerprint`, `InnerStructure`, `STATE_TYPE`, `LAYOUT_TYPE`, `CONTROL_TYPE`, `jax.make_jaxpr`, and snapshot manifests (`crossrev` untouched).

### 5.2 Exhaustive Named Fail-Closed Refusals

Every refusal below raises `ConfigError` (for configuration, schedule, domain, or invalid control/time inputs) or `NumericalError` (for runtime stage/ledger failures), leaving session state untouched:

| Named Refusal Prefix / Condition | Trigger | Exception |
|---|---|---|
| `live_session_unsupported_model` | Model ID is not `cells.model.resolved_pump_tissue@3` or `cells.model.resolved_pump_composite@1` | `ConfigError` |
| `live_session_no_rotors` | `model.transporters` absent or declares no `RotorDeclaration` / empty `rotors` | `ConfigError` |
| `live_session_cpu_only` | `execution.backend != "cpu"` (GPU refused in v1, matching FR-78/FR-85) | `ConfigError` |
| `live_session_projective_refused` | `execution.projective is not None` | `ConfigError` |
| `live_session_rk4_refused` | `execution.solver == "rk4"` | `ConfigError` |
| `live_session_energy_check_refused` | `execution.energy_check is not None` (X2; also catches N2 implicit conductances which mandate X2; users requiring X2 replay `export_replay_spec()` on `runner.run` / `windows.run_windowed`) | `ConfigError` |
| `live_session_fine_windows_refused` | `execution.fine_windows is not None` (restricted to `runner.run` and `windows`) | `ConfigError` |
| `live_session_future_rotor_schedule` | Input `spec` already contains `rotor_controls` or `rotor_coupling_controls` breakpoints strictly after `start_time` | `ConfigError` |
| `live_session_capability_unavailable` | Explicitly passing `live_direction=True` with no turned rotors, `live_resistance=True` with no couplings, or `live_drag=True` with no uncoupled positive-drag rotors | `ConfigError` |
| `live_session_capability_not_enabled` | Calling `set_rotor_controls` on `directions`, `coupling_resistance`, or `drag` when that capability was disabled (`False`) at session creation | `ConfigError` |
| `live_session_empty_control_update` | Calling `set_rotor_controls()` with all arguments `None` | `ConfigError` |
| `live_session_invalid_control` | Non-SPD, asymmetric, near-singular, wrong-shape, bool, complex, or non-finite `coupling_resistance`; bare matrix when `len(couplings) != 1`; unknown `coupling_id`/`rotor_id`; mismatched `coupling_per`; `direction` not strict int in `{-1, +1}` or on free rotor; `drag <= 0`, non-finite, or on coupled rotor; `torque` non-finite or on rotor without `external_source`; `locked` not strict int in `{0, 1}`; wrong sequence length | `ConfigError` |
| `live_session_control_domain_invalid` | Constructed control row fails `transporter.control_domain(ctrl_row, layout, xp=np)` | `ConfigError` |
| `live_session_invalid_time` | `t_mark` non-finite/bool, `t_mark <= t_cur`, `same_instant(t_mark, t_cur)`, `t_mark > end_time`, or `duration <= 0` in `advance_by` | `ConfigError` |
| `live_session_near_miss_time` | `t_mark` falls in D283 `NEAR_MISS` band (`<= 1e-6 * step` without snapping) of a nominal lattice point / scheduled breakpoint, or `0 < t_mark - t_cur <= 1e-6 * dt` | `ConfigError` |
| `live_session_off_grid_fixed_dt_operator` | Off-grid `t_mark` when composition contains `cells.operator.continuum_field_exchange@1` or non-idle `cells.operator.liquid_routing@1` | `ConfigError` |
| `live_session_max_steps_exceeded` | `step_index + len(seg_steps) > execution.max_steps` | `ConfigError` |
| `live_session_closed` | Calling control/advance/observe/snapshot methods after `session.close()` | `ConfigError` |
| Standard `windows` / `row_checks` / `blas_threads` guards | Window memory exceeds `max_trace_bytes`; `row_checks="device"` with `jit=False`; unpinned BLAS threads (D190); invalid `WindowPolicy` | `ConfigError` |
| Runtime stage / ledger failure | Domain failure, coupled Newton non-convergence, `ARGUMENT_BOUND` violation, or ledger failure inside `advance_to`; **atomic rollback** keeps `session.checkpoint` at pre-call state | `NumericalError` |

*(Version 2 note: If a future protocol requires live online X2 without offline replay, `LiveMotorSession` can opt into `energy.compiled_window_rollout` plus an explicit `session.finalize()` calling `energy.decide(...)`, reusing the exact same fixed-width session structure without changing the v1 API.)*

---

## 6. Independent Acceptance Criteria and Test Plan (D224: Zero New Test Files)

Strictly honoring **D224** (zero new test files; keep every Tier 2 file well below the 140 s single-core cold ceiling) and **D430/D454** (independent acceptance via reference parity + planted faults), verification is partitioned into two existing test files:

### 6.1 Fast Host Unit, Refusal, Export & D148 Tests — `tests/unit/test_cycle_kind.py` (Tier 2; adding `< 2 s`)

Add parametrized host-only tests (no JAX compilation, `< 2 s` total) covering:
1. **Shared SPD / Cholesky parity (`transporter.assemble_coupled_resistance_step`):** Bitwise equality between `assemble_coupled_resistance_step` and `transporter.control_values` across both `"rad_per_s"` and `"Hz"`, non-monotonic rotor indices in a coupling group, and mixed coupled + uncoupled rotors.
2. **Zero-anchored segment grid & D283 parity:** Exact bitwise match between concatenated `LiveMotorSession._segment_times` and `EventGrid(replay_spec)` across on-grid marks, single-cell double off-grid marks, off-grid rejoin marks, D283 4-ULP snaps, and interleaved non-rotor `base_clock` events.
3. **Atomic `set_rotor_controls` & all named fail-closed refusals:**
   - Non-SPD matrix (negative eigenvalue, zero pivot, asymmetric matrix, wrong shape, NaN/Inf, bool dtype, complex dtype);
   - Bad direction (`0`, `2`, `1.0`, `True`, `None`, free rotor target);
   - Scalar `drag` on a coupled shaft; non-positive `drag`;
   - `torque` on a rotor without `external_source`; bad `locked` (`True`, `2`, `0.5`);
   - Backward / equal / out-of-horizon / D283 near-miss `t_mark`;
   - Disabled capability update; empty control update;
   - GPU backend, RK4, projective, X2 (`energy_check`), N2, `fine_windows`, non-rotor model, future offline rotor schedule, invalid `WindowPolicy`, closed session;
   - Strong exception guarantee: failed `set_rotor_controls` (e.g., valid `directions` paired with non-SPD `coupling_resistance`) leaves `current_controls` and `control_history` bit-for-bit unchanged;
   - Fixed-`dt` operator refusal: off-grid `t_mark` refused on `continuum_field_exchange@1` and active `liquid_routing@1` while on-grid `t_mark` is admitted.
4. **FR-85 export & round-trip:** `export_fr85_controls()` and `export_replay_spec()` pass `parse_spec()` and round-trip exact values in both `"rad_per_s"` and `"Hz"`.
5. **D148 static-absence:** Existing rotorless, static uncoupled-rotor, static coupled-rotor, and offline FR-85 worlds keep bit-for-bit identical `InnerStructure`, `STATE_TYPE`, `LAYOUT_TYPE`, `CONTROL_TYPE`, and `jax.make_jaxpr`.

### 6.2 Compiled End-to-End Parity, Restart, Zero-Recompile & Planted-Fault Tests — `tests/unit/test_rotary_load_restart.py` (Tier 3; sharing one compiled world family)

Add compiled end-to-end tests with explicit landing cost and reason:
1. **Prescribed FR-85 Parity Witness (On-Grid AND Off-Grid Marks) + Conservation Closure:**
   - World: 5-shaft coupled SPD `cells.cycle.ion_rotary_serial@1` on a finite buffered membrane (`cells.kind.rapid_proton_buffer@1`) + passive proton leak (`cells.kind.passive_routes@1`) + passive closed reaction (`cells.operator.local_species_reactions@1`) + `cells.heat.trapezoid_nonnegative@1` (FR-72), zero external torque, `WindowPolicy(window_steps=32, row_checks="device")`.
   - Drive online via `LiveMotorSession` with mixed on-grid and off-grid marks (e.g., $t_1 = 0.00437\text{ s}$ flip shaft 0 to `-1` with state-dependent SPD $R_{\text{rev}}$; $t_2 = 0.00800\text{ s}$ inspection mark without switch; $t_3 = 0.01163\text{ s}$ flip shaft 0 back to `+1` with $R_{\text{nom}}$; $t_4 = 0.01600\text{ s}$ end).
   - Export `replay_spec = session.export_replay_spec(exact_grid=True)` and run offline via `windows.run_windowed(replay_spec, policy=session.policy)` AND `runner.run(replay_spec)`.
   - **Acceptance:**
     - Live vs offline windowed final state: **0-ULP bitwise identical** (`same_state`); vs `runner.run`: bitwise or `< 1e-14` relative across every state leaf.
     - Live `observe()` right after each switch matches offline `observations` (`rotor_speed_rad_s`, `rotor_population_torque_pN_nm`, `cycle_rate_fmol_s`) to `< 1e-14`.
     - **Conservation & thermodynamics:** inward proton transport (`cycle_count` strictly increasing on all 5 shafts across all intervals, including regulated `-1` reversal); `rotor_external_work_pJ == 0` identically; continuous unwrapped `rotor_angle_rad` and `rotor_geared_turn_rad` with zero edge impulse across both off-grid and on-grid switches; strictly non-negative per-shaft Cholesky-mode drag heat; group-total viscous heat matches total motor work $\big|\sum_i W_{\text{pop}, i} - \sum_i Q_{\text{drag}, i}\big| / \sum_i Q_{\text{drag}, i} \le 10^{-12}$; all `end_pairs` (`material`, `charge`, `electrode`, `reservoir_work`, `energy`, `rotor_energy`, `rotor_turns`) closed within tolerance; `row_checks="device"` clean (`host_decided["failed"] == 0`).
2. **Split-Checkpoint Save/Load Bitwise Identity (On-Grid & Off-Grid, Pre-Switch & Post-Switch):**
   - Save snapshot via `session.save_snapshot(tmp_path / "ckpt_offgrid")` right at off-grid mark $t_1 = 0.00437\text{ s}$ **after** `set_rotor_controls(directions={"r0": -1}, coupling_resistance=R_rev)` (and a second arm saved **before** `set_rotor_controls` and switched after reload).
   - Load via `LiveMotorSession.load_snapshot(...)`, continue to $t_4 = 0.016\text{ s}$, and assert **0-ULP bitwise identical** final state, `step_index`, `time`, and `export_fr85_controls()` against the uninterrupted live session AND against offline FR-85 replay.
3. **Zero-Recompilation Proof Across 50+ Live Switches:**
   - Run a single `LiveMotorSession` (same compiled 5-shaft coupled buffered world, `window_steps=16`, `row_checks="device"`) through **55 consecutive live switches** alternating direction vectors, distinct SPD resistance matrices, and mixed on-grid/off-grid sub-steps (including multi-chunk segments exceeding `window_steps`).
   - Independently instrument `runner._compiled_window_rollout.lower` and `row_checks._compiled_window_checks.lower` call counters alongside `session.compile_count` and `session.row_checks_compile_count`.
   - **Acceptance:** rollout lower/compile counter `== 1`, `session.compile_count == 1`, row-checks lower/compile counter `== 1`, `session.row_checks_compile_count == 1`, and all ledgers closed at end.
4. **Composite Operator Interleaving & Fixed-$\Delta t$ Guard:**
   - Live switches beside `cells.operator.scheduled_bath_composition@1` (with bath event occurring inside an `advance_to` span and an off-grid live motor switch) matching offline FR-85 replay bit-for-bit.
   - Live on-grid switch beside `cells.operator.continuum_field_exchange@1` (and `cells.operator.liquid_routing@1`) succeeding and matching offline FR-85 replay bit-for-bit, while an off-grid `t_mark` raises `ConfigError("live_session_off_grid_fixed_dt_operator...")` leaving session state untouched.
5. **Planted Faults (Independent Acceptance Witness):**
   - **Planted stale control (off-by-one step late):** Shift a single live switch by one step $\Delta t$ (applying the old control for one extra step); assert the FR-85 parity witness rejects it decisively (angle and velocity divergence $\gg 10^{-4}$ rad, orders of magnitude above the `< 1e-14` parity threshold).
   - **Planted non-SPD matrix / invalid direction / backward time / scalar drag on coupled shaft:** Caught fail-closed with `ConfigError` and zero state corruption, allowing the live session to proceed cleanly with a subsequent valid control update.
