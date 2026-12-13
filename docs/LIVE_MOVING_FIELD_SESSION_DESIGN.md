# FR-88: Live Closed-Loop Moving-Port & Propulsion Integration in `LiveMotorSession` (`FR-87` + `FR-84`)

**Status:** Implemented (FR-88, with adviser amendments recorded 2026-12-10)  
**Date:** 2026-12-09 (UTC); amended and implemented 2026-12-10 (UTC)  
**Baseline audited:** `main` at `d7c7821c8` (post-D494 FR-84 Phase 2a & post-D495 FR-87)  
**Engine models covered:** `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3` (and `@3` directly for propulsion/extent readouts) with `cells.kind.transporter@1` rotors and `cells.operator.continuum_field_exchange@1` (CPU FP64, `ARS(2,2,2)` and IMEX Euler)  
**Related specifications:** `docs/LIVE_MOTOR_CONTROL_DESIGN.md` (FR-87, D495), `docs/MOVING_FIELD_EXCHANGE_DESIGN.md` (FR-84 Phase 1, D491/D493), `docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md` (FR-84 Phase 2a landed D494; Phase 2b landed D496; Phase 2c landed D497), `docs/COUPLED_ROTARY_LOAD_DESIGN.md` (FR-78, D481), `docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md` (FR-85, D490).

---

## 0. Executive Summary

| Aspect | Locked FR-88 Architectural Decision |
| --- | --- |
| **Core capability** | Extends `cells.execution.live_session.LiveMotorSession` (FR-87) to drive **live closed-loop moving-port updates** on `cells.operator.continuum_field_exchange@1` (Phase 1 disjoint, Phase 2a Law A\* neutral overlapping, and Phase 2b Law A\* buffered/charged overlapping) alongside online FR-85/FR-87 rotor control updates with **`compile_count == 1`**, **`row_checks_compile_count == 1`**, **0-ULP offline FR-84 + FR-85 replay parity**, and **0-diff D148 static-absence**. |
| **Minimal kernel touch (D148)** | Direct codebase audit confirms `continuum_field_exchange@1`'s trajectory inputs `("field_port_anchor_time_s", "field_port_anchor_position_m", "field_port_velocity_m_per_s")` are **already dynamic `Control` leaves** and footprints `(idx, w)` + Law A\* volume partitions `sigma_p` are computed dynamically on-device inside `apply_event` / `apply_event_overlapping` / `apply_event_buffered`. FR-88's session implementation lives inside `src/cells/execution/live_session.py`, paired with a minimal XLA CPU FMA barrier helper `_evaluate_port_positions_m` in `src/cells/operators/continuum_field_exchange.py` (`jax.lax.optimization_barrier` on `t_k` and `dt_rel` at the 3 `apply_event*` sites so XLA CPU LLVM cannot FMA-contract `step_count * field_dt_s - anchor_time_s` at non-dyadic `dt` into a nonzero residual). Zero `@3` inner IMEX kernel, model, spec parser, or checkpoint writer edits; exact 0-diff D148 on all non-FR-84 worlds. |
| **Timing & grid semantics** | Keeps `continuum_field_exchange@1`'s fixed-$\Delta t$ contract untouched (Option 1 locked): off-grid marks remain refused fail-closed (`live_session_off_grid_fixed_dt_operator`); **motor/rotor switches** (`set_rotor_controls`) are admitted at **any** on-grid step $t_k = k\Delta t$ (both exchange boundaries and sub-interval steps); **port position updates** (`set_port_positions` / `set_controls`) are admitted strictly at **exchange-interval boundaries** $t_m = m K_{\text{exch}}\Delta t$ ($m \ge 1$) and refused fail-closed at $t = 0$ (`live_session_initial_port_position_immutable`) and mid-interval (`live_session_mid_exchange_port_update`). |
| **Explicit boundary rules (zero silent drift)** | Default `boundary_mode="strict"` refuses out-of-box coordinates fail-closed. Opt-in `boundary_mode="grid_reflect"` (reflecting non-periodic axial walls + periodic transverse walls across both `neumann` and `dirichlet` axial faces) or explicit per-axis `(rule_x, rule_y, rule_z)` $\in \{\text{"strict"}, \text{"periodic"}, \text{"reflect"}, \text{"clamp"}\}^3$ cross-checked fail-closed against `grid.boundaries`, backed by pure `map_port_positions(...)` using cancellation-free wall-distance reflection and half-open `[low, high)` periodic reduction with exact integer wrap/reflection tracking. |
| **Read-only alias-free readouts** | Lightweight end-of-segment and live helpers (avoiding unnecessary 3D-grid host copies): (1) `field_readout()` & pure `sample_field_at()` reproducing `continuum_field_exchange.py:1756-1765`'s exact partitioned staging arithmetic (`compute_overlap_partitions` + `sample_ports_partitioned` / `n_stage_in / (sigma_p * V_vox)`) for bit-for-bit neutral previews and remaining seamlessly ready for Phase 2b equilibrium free $\text{H}^+$ / $\text{pH}$ via declared `proton_row`; (2) `extents_readout()` & `LiveSegmentResult.extents` exposing cumulative + per-segment signed `cycle_count` (`cycle_extent_fmol`), `reaction_extent_fmol`, `field_debited_fmol`, `field_last_interval_uptake_fmol`, and `field_last_interval_slot_debit_fmol`; (3) `propulsion_readout()` & `LiveSegmentResult.propulsion` exposing instantaneous $(\mathbf{v}, \boldsymbol{\Omega})$ (body frame by default, or lab frame via validated $Q \in SO(3)$) and exact angle-integrated **body-frame** velocity/rotation integrals (`body_frame_integrated_displacement_m` $= \mathbf{M}_v\Delta\boldsymbol{\theta}^{\text{phys}}$, `body_frame_integrated_rotation_rad` $= \mathbf{M}_\Omega\Delta\boldsymbol{\theta}^{\text{phys}}$; lab displacement when turning requires integrating evolving orientation $\Delta\mathbf{x}_{\text{lab}} = \int Q(t)\mathbf{M}_v\boldsymbol{\omega}(t)\,dt$) from either a complete-block `GrandResistanceCoupling` (equilibrated Schur-complement consistency enforced across ALL load setters: `set_rotor_controls` and `set_controls`) or a kinematic-only `PropulsionMobilityCoupling`. |
| **Split-checkpoint & 0-ULP replay** | Untouched schema-v1 `cells_complete_numerical_checkpoint` (`records/io.py`, zero D239 `continuity=` bypass) preserving both live FR-85 rotor schedules and lossless FR-84 `continuum_field_trajectories` (preserving any original piecewise-linear prescribed prefix waypoints verbatim and appending a hold-waypoint live suffix, distinguishing synthetic hold waypoints from actual user updates). Standard `save_snapshot`/`load_snapshot` reproduces bitwise-identical numerical continuation under identical subsequent inputs; autonomous closed-loop restart additionally requires restoring caller pose/orientation, controller memory/RNG, and runtime propulsion bindings/boundary counters (`load_snapshot(..., propulsion=...)`). `export_replay_spec()` reproduces prescribed prefixes and live suffixes to **0 ULP**. |
| **Multi-cell Phase 2b scaling** | `17 <= MAX_DEVICE_CHECKS = 31` (`15` ledgers: 10 `@3` + 2 rotor + 0 reaction + 3 continuum; `20 <= 31` even with `scheduled_bath_composition@1`), compatible with `closure.gauge_references`, Law A\* $O(S_g(V+PK))$ overlap, and Phase 2b electroneutral re-staging. Concrete scaling audit from $N = 2$ to $N = 32+$ cells (noting future block-diagonal grouped Newton solve in `overdamped_rotor.solve_coupled` for $W = NG \ge 128$). |

---

## 1. Purpose and Generality (D144)

FR-84 (`2730fb2f3`, `d3339c177`) established conservative moving-cell $\leftrightarrow$ 3D reaction-diffusion continuum field exchange (`cells.operator.continuum_field_exchange@1`) via Coupled Finite-Extracellular-Node Staging and Law A\* Volume-Partitioned Simultaneous Finite Staging, extending in Phase 2b to buffered/charged exterior voxels and two-plate membrane capacitance. However, FR-84's offline schema (`experiment["continuum_field_trajectories"]`) requires every port's entire waypoint trajectory to be prescribed ahead of $t = 0$.

Independently, FR-87 (`405f0a28e`, D495) introduced `cells.execution.live_session.LiveMotorSession`, enabling compile-once (`compile_count == 1`), zero-retracing online switching of FR-85 rotary motor controls (`direction`, coupled SPD `coupling_resistance`, uncoupled `drag`, `torque`, `locked`) with `row_checks="device"`, standard schema-v1 split-checkpoint restart, and 0-ULP offline replay parity.

Many general biophysical and mechanochemical systems require **closed-loop coupling** between those two layers: autonomous motile, foraging, or chemotactic cells (single cells or interacting multi-cell populations in finite 3D chemical chambers) whose sensory, metabolic, and bioelectric states determine both:
1. Online motor gear/sense and hydrodynamic load configuration switches ($\Gamma(t), R_{\text{phys}}(t)$), and
2. Next-segment spatial propulsion velocities $(\mathbf{v}, \boldsymbol{\Omega})$ and moving-port coordinates $\mathbf{x}_p(t_m)$ inside a finite 3D chemical box with reflecting walls and/or periodic transverse boundaries—while simultaneously depleting, secreting into, and diffusing across the shared extracellular chemical field.

This document specifies **FR-88**, a 100% general, neutral, organism-independent extension of `LiveMotorSession` that closes this loop without modifying any `@3` inner IMEX kernel, any physical law, or any offline checkpoint format (adding only a minimal XLA FMA barrier in `continuum_field_exchange.py`'s port-position evaluator so exact wall anchors and `K_exch == 1` replay stay 0-ULP on compiled XLA CPU), with exact **D148 static-absence** (`0`-diff jaxprs on all non-FR-84 worlds).

### Explicit Non-Goals in FR-88

- Organism-specific sensory transduction pathways, taxis state machines, appendage-bundle geometry formulas, or reorientation-angle distributions (those live in outer caller controllers or `validation/` experiment drivers, never in `src/cells`).
- Continuum fluid momentum solvers (Stokes/Navier–Stokes flow fields) or multi-cell hydrodynamic pair-mobility tensors between distinct bodies (each declared propulsion body maps its own rotor group linearly to its rigid-body velocity).
- Sub-step off-grid splitting inside `continuum_field_exchange@1` (analyzed transparently in §3.3 as Option 2; deferred to preserve zero traced-kernel edits and 0-diff D148).
- GPU execution (inherits CPU FP64 scope from FR-78, FR-84, FR-85, and FR-87).

---

## 2. Exact Codebase Audit (`main` `f8d84c32e`)

We audit every subsystem that FR-88 touches or interacts with directly against `main` (`f8d84c32e`).

### 2.1 `continuum_field_exchange@1` Dynamic `Control` Leaves & On-Device Stencil Computation

Direct inspection of `src/cells/operators/continuum_field_exchange.py` and `src/cells/numerics/continuum_grid.py` establishes that **port trajectories are already dynamic runtime `Control` leaves—not static layout arrays or precomputed host stencils**:

1. **Dynamic `Control` fields (`continuum_field_exchange.py:155-159`, `2178-2189`):**
   - `CONTROL_FIELDS = ("field_port_anchor_time_s", "field_port_anchor_position_m", "field_port_velocity_m_per_s")` with shapes `[P]`, `[P, 3]`, `[P, 3]` (all `float64`).
   - Every phase variant—`ContinuumFieldExchange` (Phase 1), `OverlappingContinuumFieldExchange` (Phase 2a, L2441–2550), and the staged `BufferedContinuumFieldExchange` (Phase 2b)—inherits the exact same `CONTROL_FIELDS` and `LAW_ID = "cells.operator.continuum_field_exchange@1"`.
2. **On-device footprint & overlap evaluation (`continuum_field_exchange.py:1502-1601`, `1715-1820`):**
   - Inside `apply_event` (Phase 1) and `apply_event_overlapping` (Phase 2a):
     - `step_count = state.field_step_count[0]` (L1512, L1726),
     - `t_k = step_count.astype(xp.float64) * p.field_dt_s` (L1514, L1728),
     - `pos_m = control.field_port_anchor_position_m + (t_k - control.field_port_anchor_time_s)[:, None] * control.field_port_velocity_m_per_s` (L1515–1518, L1729–1732),
     - `pos_ok = xp.all(xp.isfinite(pos_m) & (pos_m >= p.field_low_m[None, :]) & (pos_m <= p.field_high_m[None, :]))` (L1519–1523, L1733–1737),
     - `at_start = (step_count % p.field_exchange_interval_steps) == 0` (L1524, L1738).
   - Stencil voxel indices and weights `(idx, w)` are computed **dynamically on-device** from `safe_pos` via `cg.compute_stencils(...)` (`continuum_grid.py:870-900`) and latched into `state.field_anchored_voxels` (`[P, K_st]`) and `state.field_anchored_weights` (`[P, K_st]`) whenever `at_start` is `True`.
   - In Phase 2a (`apply_event_overlapping`, L1756), Law A\* per-port volume-partition factors `sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, xp=xp)` (`continuum_grid.py:1154-1178`) are also computed **dynamically on-device** and latched into `state.field_stage_volume_scale`.
   - **Critical mid-interval invariant:** When `at_start` is `False` (`step_count % K_exch != 0`), `apply_mask = at_start & valid` (L1597, L1816) is `False`, so `out_state` is **bitwise identical** to `state` (the latched footprint from $t_m$ cannot change mid-interval). However, BOTH `pos_ok` inside `apply_event` (L1596, L1815) AND `control_valid` (L2313–2324, invoked every step by `pump_composite.split_step` L2037) STILL verify `pos_m` and `anchor_position_m` lie inside `[field_low_m, field_high_m]`.
3. **Initial-state staging binding (`continuum_field_exchange.py:1363-1389`):**
   - `_bind_base` evaluates `pos0 = [wps[0].position_m for wps in schedule.resolved]`, samples `n_stage_in_0`, and enforces `INITIAL_STAGE_MISMATCH` (`<= 1e-12` relative) against `inner_layout.extracellular_amount_reference`.
   - `parse_trajectories` (L875–934) enforces: waypoint times finite in `[0.0, end]`, `wps[0].time == 0.0`, strictly increasing, `on_grid(t, dt) is not None` for `t > 0`, every `position_m` in `[low_m, high_m]`, and `pt.initial_position_m == wps[0].position_m` when `initial_position_m` is declared.
   - `_segment_at` (L950–963) interpolates linearly between consecutive waypoints `(wp0, wp1)` and holds `vel = (0, 0, 0)` after the last waypoint.

### 2.2 Why `LiveMotorSession` Refuses Off-Grid Marks Beside `continuum_field_exchange@1`

Inspection of `src/cells/execution/live_session.py` (`_FIXED_DT_ALWAYS` L53, `_fixed_dt_operators` L199–209, `_segment_times` L1319–1324) and `src/cells/operators/continuum_field_exchange.py` shows four coupled fixed-$\Delta t$ contracts in `continuum_field_exchange@1`:

1. `bind_check_steps` (L2194–2206) refuses any step with `|step - dt| > 1e-6 * dt` (`step_size_mismatch`).
2. `_first_half` (L1605) and `_second_half` / `_second_half_overlapping` (L1663, L1876) enforce `|2h - p.field_dt_s| <= 1e-6 * p.field_dt_s` on-device.
3. Exchange-interval cadence is tracked by integer step ticks `state.field_step_count[0]`: interval start fires at `step_count % K_exch == 0` (L1524, L1738), interval end unstaging + ADI-CN diffusion fires at `(step_count + 1) % K_exch == 0` (L1675, L1888), and `apply_event` reconstructs physical time as `t_k = step_count * p.field_dt_s` (L1514, L1728).
4. ADI-CN 1D Thomas / Sherman-Morrison tridiagonal factors (`_bind_base` L1331–1348) are host-precomputed in `layout` strictly for the fixed exchange duration $\Delta t_{\text{exch}} = K_{\text{exch}} \Delta t$.

Consequently:
- **Exchange-interval boundaries** $t_m = m K_{\text{exch}} \Delta t$ (`step_index % K_exch == 0`): the previous interval $[t_{m-1}, t_m)$ has completed unstaging and ADI-CN diffusion (`field_interval_uptake_fmol == 0`, `field_half_phase == 0`), and the very next step $k = m K_{\text{exch}}$ will execute `apply_event` with `at_start == True` to sample and stage a new footprint.
- **Sub-interval on-grid steps** $t_k = k \Delta t$ (`step_index % K_exch != 0`): step size is exact $\Delta t$, so **FR-85/FR-87 motor control switches (`set_rotor_controls`) are already 100% admitted and conserved**; however, the finite staging node $o_p$ is mid-way through depleting/loading the parcel anchored at $t_m$, so footprint positions cannot change until $t_{m+1}$.
- **Off-grid marks** ($t \neq k \Delta t$): violate checks (1)–(3) and are refused before stepping by `live_session_off_grid_fixed_dt_operator` (L1319–1324).

### 2.3 How Coupled Resistance Matrices ($R_{\text{phys}}$ / $R_{\text{motor}}$) and Shaft Speeds $\boldsymbol{\omega}$ Are Exposed

Inspection of `src/cells/kinds/transporter.py`, `src/cells/laws/mechanics/overdamped_rotor.py`, `src/cells/models/surface_pump_v3.py`, and `src/cells/models/pump_composite.py`:

1. **Resistance storage & assembly (`transporter.py:1012-1080`, `2247`, `4317`, `live_session.py:734-763`):**
   - `transporter.assemble_coupled_resistance_step` assembles the global block-diagonal physical resistance $R_{\text{phys}}$ (`[W, W]`, `pN·nm·s/rad`) and transposed Cholesky factor $C_{\text{phys}} = L_{\text{phys}}^T$ (`[W, W]`) on host into `control.rotor_resistance_matrix_ctrl` and `control.rotor_resistance_chol_ctrl` (or static `layout.rotor_resistance_matrix` / `layout.rotor_resistance_chol` when resistance is unscheduled).
   - Inside `_turning_coupled` (`transporter.py:3591-3774`), `overdamped_rotor.motor_frame_load(r_phys, torque_w, dir_w)` (`overdamped_rotor.py:364-376`) computes $R_{\text{motor}} = \Gamma R_{\text{phys}} \Gamma$ and $\boldsymbol{\tau}^{\text{motor}}_{\text{ext}} = \Gamma \boldsymbol{\tau}^{\text{phys}}_{\text{ext}}$ dynamically at every stage; `schur_free_elimination` (L379–399) eliminates unlocked free shafts; `solve_coupled` (L402–471) solves the unique coupled SPD balance $\boldsymbol{w} - \boldsymbol{w}_0 - \tilde R \boldsymbol{j}(\boldsymbol{w}) = \mathbf{0}$.
2. **Physical shaft angular speeds $\boldsymbol{\omega}^{\text{phys}}$ & torques (`transporter.py:3817-3861`, `3932-3948`, `1714`):**
   - `_rotor_values` computes physical shaft angular velocity `values.omega` ($\omega^{\text{phys}}_i = \gamma_i \Theta_i j^{\text{motor}}_i$ on turned unlocked rotors, `free_omega` on free unlocked rotors, `0` on locked/inactive rotors; `[W]`, `rad/s`) and physical motor torque `values.torque` (`(R_phys @ omega)_i - tau_ext_i`; `[W]`, `pN·nm`).
   - In `session.readouts()` (`surface_pump_v3.py:2314-2420`, `pump_composite.py:2259-2300`): `derivative.rotor_angle_rad` IS literally `values.omega` (`[W]`, `rad/s`)!
   - In `session.observe()` (`surface_pump_v3.py:7873-7950`, `pump_composite.py:3032-3122`): `ROTOR_READOUT_COLUMNS = ("rotor_speed_rad_s", "rotor_population_torque_pN_nm")` exposes both arrays directly under the live staged `controls=`.
   - Cumulative unwrapped shaft angles live in `state.rotor_angle_rad` (`[W]`, `rad`), cumulative signed cycle extents in `state.cycle_count` (`[M, P_pop]`, `fmol`), and local reaction extents in `state.reaction_extent_fmol` (`[R_route]`, `fmol`, `species_reactions.py:210`).
3. **What is NOT stored inside `Cells`'s rotor law today:**
   - `Cells` stores only the $G \times G$ reduced shaft resistance $R_{\text{phys}}$ (which suffices for exact shaft speeds $\boldsymbol{\omega}^{\text{phys}}$ and exact total fluid dissipation $(\boldsymbol{\omega}^{\text{phys}})^T R_{\text{phys}} \boldsymbol{\omega}^{\text{phys}}$). It does **not** store the $6 \times G$ shaft-to-body kinematic propulsion coupling $\mathbf{M}_{U\omega} = -\mathcal{R}_{BB}^{-1}\mathcal{R}_{BS}$ needed to project $\boldsymbol{\omega}^{\text{phys}}$ onto rigid-body velocities $(\mathbf{v}, \boldsymbol{\Omega})$.

### 2.4 Concrete Gaps Between FR-87 (`f8d84c32e`) and FR-88

| Gap | Exact Code Location | Consequence Today |
| --- | --- | --- |
| **G1. No live port-position overlay or update API** | `live_session.py:594-601, 777-792` | `LiveMotorSession` overlays only rotor control fields; continuum port trajectories are frozen to `_base_change_controls` from $t = 0$. |
| **G2. No explicit kinematic box-boundary mapping** | `continuum_field_exchange.py:408-415, 2318-2322` | Out-of-box port coordinates fail `control_valid`/`pos_ok`; there is no general, drift-free reflecting/periodic/clamp boundary mapper aligned with `grid.boundaries` and exact wrap/reflection accounting. |
| **G3. No atomic combined rotor + port transaction** | `live_session.py:838-1212` | Callers cannot atomically validate and commit simultaneous motor gear/resistance and port-position updates at an exchange boundary. |
| **G4. No structured alias-free field / extent / propulsion readouts** | `live_session.py:88-104, 1727-1746` | Callers must manually unpack raw `CompositeState` / `Observations` internals, manually convert `view.extracellular_volume`, manually diff start/end states for segment extents, and have no validated linear hydrodynamic propulsion readout interface. |
| **G5. No live trajectory export or snapshot restoration** | `live_session.py:1750-1991` | `export_replay_spec()` and `save_snapshot()` export FR-85 rotor schedules only; live port histories are neither recorded, hold-waypoint-encoded, nor restored by `load_snapshot()`. |
| **G6. No live field preview at newly staged positions** | `continuum_field_exchange.py:1502-1601` | Between `advance_to(t_m)` and `advance_to(t_{m+1})`, `state.field_sampled_concentration_mM` reflects $t_{m-1}$; a closed-loop controller deciding $\Gamma(t_m)$ after relocating to $\mathbf{x}(t_m)$ has no read-only raw-voxel sampler at $\mathbf{x}(t_m)$ on $N(t_m)$. |

---

## 3. Compile-Once Live Moving-Port API & Boundary Semantics

### 3.1 Session Architecture & Backwards-Compatible Capability Resolution

FR-88 extends `LiveMotorSession` inside `src/cells/execution/live_session.py`, paired with the minimal XLA CPU FMA barrier helper `_evaluate_port_positions_m` in `src/cells/operators/continuum_field_exchange.py` (see §§0, 5.1, and 6.4; zero edits to `runner.py`, `windows.py`, `row_checks.py`, `grid.py`, `records/io.py`, `transporter.py`, `continuum_grid.py`, `surface_pump_v3.py`, or `pump_composite.py`):

```python
class LiveMotorSession:
    def __init__(
        self,
        spec: SimulationSpec | dict[str, Any],
        *,
        policy: WindowPolicy = DEFAULT_POLICY,
        live_direction: bool | Literal["auto"] = "auto",
        live_resistance: bool | Literal["auto"] = "auto",
        live_drag: bool | Literal["auto"] = "auto",
        live_ports: bool | Literal["auto"] = "auto",
        propulsion: Mapping[str, PropulsionCoupling] | None = None,
        checkpoint: Checkpoint | None = None,
    ) -> None: ...
```

**Capability resolution for `live_ports` (100% backwards-compatible with FR-87):**
1. Locate any `cells.operator.continuum_field_exchange@1` entry `(field_op, field_decl, field_sched)` from `composite_spec.entries(validated)` (automatically matching Phase 1 `ContinuumFieldExchange`, Phase 2a `OverlappingContinuumFieldExchange`, and Phase 2b `BufferedContinuumFieldExchange`).
2. **When no continuum field operator is declared:**
   - `live_ports == "auto"` or `False` $\implies$ `self._live_ports = False`.
   - `live_ports is True` $\implies$ raise `ConfigError("live_session_capability_unavailable: live_ports=True requires cells.operator.continuum_field_exchange@1")`.
3. **When `continuum_field_exchange@1` is declared:**
   - Compute `has_future_waypoints = any(wp.time > start_time and not same_instant(wp.time, start_time) for wps in field_sched.resolved for wp in wps)`.
   - `live_ports is False` $\implies$ prescribed-trajectory mode (`self._live_ports = False`; offline `continuum_field_trajectories` drives ports through `_base_change_controls`).
   - `live_ports is True`:
     - If `has_future_waypoints`: raise `ConfigError("live_session_future_port_trajectory: ...")` (mirroring `live_session_future_rotor_schedule`).
     - Else: `self._live_ports = True`.
   - `live_ports == "auto"`:
     - Resolves to `not has_future_waypoints`.
     - **Why this preserves 100% FR-87 compatibility:** Existing FR-87 specs carrying prescribed future waypoints (such as `tests/unit/test_rotary_load_restart.py:1155-1161`) stay in prescribed-trajectory mode automatically, while specs with stationary / initial-only ports (`continuum_field_trajectories: {}` + `initial_position_m`, or `t=0.0`-only waypoints) and reloaded live snapshots automatically activate `live_ports=True`.

**Zero structural mutation & `compile_count == 1` guarantee:**
- Because `continuum_field_exchange@1` **always** includes `("field_port_anchor_time_s", "field_port_anchor_position_m", "field_port_velocity_m_per_s")` in `CONTROL_TYPE`, enabling `live_ports=True` requires **zero** `_normalize_spec_capabilities` changes and produces identical `STATE_TYPE`, `LAYOUT_TYPE`, and `CONTROL_TYPE`.
- `self._port_overlay: dict[str, np.ndarray]` holds read-only (`write=False`) `float64` arrays:
  ```python
  {
      "field_port_anchor_time_s": np.full((P,), float(at_time), dtype=np.float64),
      "field_port_anchor_position_m": pos_array_p_3,       # shape (P, 3), -0.0 normalized to +0.0
      "field_port_velocity_m_per_s": np.zeros((P, 3), dtype=np.float64),
  }
  ```
- `_build_control_row` and `_build_controls_batch` read from the disjoint union `ov = self._rotor_overlay | self._port_overlay`. Every array shape `(W_win, ...)` and dtype passed into `self._compiled_rollout(*args)` and `self._row_checks.launch(...)` is invariant across every segment and switch, structurally locking **`compile_count == 1`** and **`row_checks_compile_count == 1`**.

```mermaid
flowchart TD
    Init["LiveMotorSession(spec, live_ports='auto', propulsion=...)"] --> Resolve["Resolve Rotor + Port Capabilities & Compile Rollout/DeviceRowChecks ONCE"]
    Controller["Closed-Loop Outer Controller"] -->|"1. Inspect end-of-segment state"| Read["field_readout() / extents_readout() / propulsion_readout()"]
    Controller -->|"2. Integrate body motion & map bounds"| Map["map_port_positions(raw_pos, velocities, boundary_mode='grid_reflect')"]
    Controller -->|"3. Preview field at new pos (optional)"| Preview["sample_field_at(mapped.positions)"]
    Controller -->|"4. Atomic update at t_m = m*K_exch*dt"| Update["set_controls(directions=..., coupling_resistance=..., port_positions=...)"]
    Update -->|"Validate SPD + Cholesky + Bounds + control_valid"| Overlay["Stage _rotor_overlay | _port_overlay (fixed shapes & dtypes)"]
    Controller -->|"5. Advance segment"| Advance["advance_to(t_{m+1}) / advance_by(dt_exch)"]
    Overlay --> Rollout["Compiled Fixed-Width Rollout (compile_count == 1) + DeviceRowChecks (compile_count == 1)"]
    Rollout --> Result["LiveSegmentResult (checkpoint, extents, field_readout, propulsion, observations)"]
    Overlay --> Export["export_replay_spec() -> 0-ULP FR-84 + FR-85 Replay"]
    Result --> Snap["save_snapshot() / load_snapshot() -> Untouched Schema v1"]
```

### 3.2 Public Live Port Update API & Properties

New frozen snapshot / mapping dataclasses and session methods:

```python
@dataclass(frozen=True)
class LivePortPositionSnapshot:
    """Immutable record of staged canonical port positions effective from `time` onward."""

    time: float
    step_index: int
    positions_m: Mapping[str, tuple[float, float, float]]
    wrap_increments: Mapping[str, tuple[int, int, int]]
    reflection_increments: Mapping[str, tuple[int, int, int]]
    clamped_axes: Mapping[str, tuple[bool, bool, bool]]
    is_position_change: bool = True

    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class PortBoundaryMapping:
    """Pure, side-effect-free result of `LiveMotorSession.map_port_positions`."""

    positions_m: Mapping[str, tuple[float, float, float]]
    positions_array_m: np.ndarray              # [P, 3] float64, write=False
    velocities_m_per_s: Mapping[str, tuple[float, float, float]] | None
    velocities_array_m_per_s: np.ndarray | None  # [P, 3] float64, write=False
    wrap_counts: Mapping[str, tuple[int, int, int]]
    reflection_counts: Mapping[str, tuple[int, int, int]]
    velocity_signs: Mapping[str, tuple[int, int, int]]  # each in {-1, 0, +1}
    clamped: Mapping[str, tuple[bool, bool, bool]]


@dataclass(frozen=True)
class LiveControlUpdateResult:
    """Result of an atomic combined `set_controls(...)` transaction."""

    rotors: LiveRotorControlSnapshot | None
    ports: LivePortPositionSnapshot | None
```

**New properties on `LiveMotorSession`:**
- `has_continuum_field -> bool`
- `port_ids -> tuple[str, ...]` (declared `continuum_field_exchange@1` port order; `()` without field operator)
- `exchange_interval_steps -> int | None` ($K_{\text{exch}}$; `None` without field operator)
- `current_port_positions -> LivePortPositionSnapshot | None`
- `port_position_history -> tuple[LivePortPositionSnapshot, ...]`
- `cumulative_port_wraps -> Mapping[str, tuple[int, int, int]]`
- `cumulative_port_reflections -> Mapping[str, tuple[int, int, int]]`
- `capabilities` gains `"ports": self._live_ports` (retaining `"direction"`, `"resistance"`, `"drag"`, `"torque"`, `"locked"`).

**New mutation methods (strong exception guarantee):**
1. **`set_port_positions(positions, *, boundary_mode="strict", wall_margin_m=(0.0, 0.0, 0.0)) -> LivePortPositionSnapshot`:**
   - Accepts `{port_id: (x, y, z)}` (non-empty mapping; omitted ports hold their current canonical positions) OR `[P, 3]` sequence/ndarray in `self.port_ids` order.
   - Validates atomically before mutating `self`:
     1. Session open (`live_session_closed`) and `self._live_ports` enabled (`live_session_capability_not_enabled`).
     2. Exchange-boundary timing check (§3.3): `self.step_index > 0` (`live_session_initial_port_position_immutable`) and `self.step_index % K_exch == 0` (`live_session_mid_exchange_port_update`).
     3. Every coordinate finite real (`not bool`, `not complex`, `math.isfinite`), exact 3-vector per port, known port IDs (`live_session_invalid_port_position`).
     4. Apply and validate `boundary_mode` and `wall_margin_m` (§3.4).
     5. Normalize `-0.0` $\to$ `+0.0` on every coordinate.
     6. If `field_decl.overlap_mode == "disjoint_only"` (Phase 1): evaluate `cg.compute_stencils(..., xp=np)` and refuse fail-closed if `bool(cg.footprints_overlap(idx, w, xp=np))` (`live_session_overlapping_ports_disjoint_mode`). If `overlap_mode == "volume_partitioned"` (Phase 2a/2b): evaluate `cg.compute_overlap_partitions(idx, w, n_vox, xp=np)` and confirm all $\sigma_p \in (0, 1]$ finite (`live_session_invalid_port_position`).
     7. Defense-in-depth: build candidate single-step `Control` row and assert `bool(field_op.control_valid(ctrl_row, self._host_layout, xp=np))` (`live_session_control_domain_invalid`).
   - Atomically commits `self._current_port_positions`, `self._port_overlay`, cumulative wrap/reflection counters, and appends (or replaces same-time tail of) `self._port_history`.
2. **`set_controls(*, directions=None, coupling_resistance=None, drag=None, torque=None, locked=None, coupling_per=None, port_positions=None, boundary_mode="strict", wall_margin_m=(0.0, 0.0, 0.0), propulsion=None) -> LiveControlUpdateResult`:**
   - Validates ALL supplied rotor controls, port positions, optional updated `propulsion` couplings (verifying every attached `GrandResistanceCoupling` matches a complete physical rotor-load block and passes Schur-complement consistency against the **new** candidate `coupling_resistance` and `drag`), and the combined candidate `Control` row (`transporter.control_domain` AND `field_op.control_valid`) BEFORE mutating any attribute on `self`.
   - Raises `ConfigError("live_session_empty_control_update: ...")` if all update arguments are `None`.
   - Any failure leaves rotor, port, and propulsion state/history 100% unchanged.
3. **Mechanical consistency on inherited `set_rotor_controls(...)` (Adviser Amendment 2):**
   - `set_rotor_controls(...)` enforces the exact same candidate `GrandResistanceCoupling` Schur-complement consistency check against `(new_resistance, new_drag)` BEFORE committing. Updating `coupling_resistance` or `drag` on a rotor block covered by an attached `GrandResistanceCoupling` without atomically supplying a matching updated `GrandResistanceCoupling` via `set_controls(..., propulsion=...)` is refused fail-closed (`live_session_propulsion_resistance_mismatch`), leaving all state unchanged.

### 3.3 Exact Timing Semantics & Interaction with FR-85 Off-Grid Motor Switches

We evaluate two architectural options for the interaction between FR-85 off-grid motor switches and fixed-$\Delta t$ `continuum_field_exchange@1`:

| Option | Off-Grid Motor Switch Inside $[t_m, t_{m+1})$? | Traced Kernel / `continuum_field_exchange.py` Edits | D148 Static-Absence | Offline Replay Parity | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Option 1 (LOCKED for FR-88 v1)** | On-grid only ($t_k = k\Delta t$); off-grid refused (`live_session_off_grid_fixed_dt_operator`) | Only the lazy `_evaluate_port_positions_m` XLA CPU FMA barrier at the 3 `apply_event*` sites (`continuum_field_exchange.py`, D497) | **Exact 0-diff** on all non-FR-84 worlds; **0-ULP** offline parity on Phase 1 / 2a / 2b worlds | **Exact 0-ULP** with existing `continuum_field_trajectories` & `EventGrid` | **LOCKED** |
| **Option 2 (Deferred future extension)** | Admitted via time-accumulated exchange clock (`field_interval_elapsed_s` vs $K_{\text{exch}}\Delta t$) | Requires new `STATE_AXES`, new static operator variant, relaxed `bind_check_steps` / `_first_half` / `_second_half`, and offline `EventGrid` split handling | Requires a 4th static variant to keep 0-diff | Requires verifying exact sub-step sum $= K_{\text{exch}}\Delta t$ across splits | Deferred: unnecessary at typical IMEX $\Delta t \le 1\text{ ms}$ |

**Locked Timing Contract (Option 1):**
1. **At `step_index == 0` ($t = 0.0$):**
   - `set_rotor_controls(...)` is admitted (existing FR-87 behavior).
   - `set_port_positions(...)` is **refused fail-closed** (`live_session_initial_port_position_immutable`): initial port coordinates are bound into `initialise(spec)` via `extracellular_amount_reference` (`INITIAL_STAGE_MISMATCH`) and `model.operators[*].ports[*].initial_position_m`. Declare initial positions in `spec` and relocate ports from $t_1 = K_{\text{exch}}\Delta t$ onward.
2. **At exchange-interval boundaries $t_m = m K_{\text{exch}}\Delta t$ (`step_index > 0` and `step_index % K_exch == 0`):**
   - Previous interval $[t_{m-1}, t_m)$ has completed unstaging and ADI-CN diffusion (`field_interval_uptake_fmol == 0`, `field_half_phase == 0`).
   - BOTH `set_rotor_controls(...)` AND `set_port_positions(...)` (or atomic `set_controls(...)`) are admitted.
   - On the subsequent `advance_to(t_next)`, the very first step $k = m K_{\text{exch}}$ enters `apply_event` / `apply_event_overlapping` with `at_start = (k % K_exch == 0) == True`, `t_k = float(k) * field_dt_s == self.time` (**0 ULP**), `pos_m = anchor_position_m + (t_k - anchor_time_s) * 0.0 == anchor_position_m` (**0 ULP**), recomputing `(idx, w)` and Law A\* `sigma_p`, re-staging $o_p$ (with exact electroneutral counter-ion pairing in Phase 2b), booking `field_restage_delta_fmol` and `field_restage_free_energy_pJ`, and latching all interval audit fields.
3. **At sub-interval on-grid steps $t_k = k \Delta t$ (`step_index % K_exch != 0`):**
   - `set_rotor_controls(...)` is **fully admitted** (enabling high-frequency motor switching inside a coarser exchange interval, e.g., switching motors at $1\text{ ms}$ while exchanging/diffusing every $K_{\text{exch}} = 10$ steps = $10\text{ ms}$).
   - `set_port_positions(...)` is **refused fail-closed** (`live_session_mid_exchange_port_update`) because `apply_event` skips restaging mid-interval (`at_start == False`) and `_second_half_boundary` must unstage onto the exact footprint anchored at $t_m$ to preserve Theorem 2/3 and Law A\* conservation.
4. **At off-grid marks ($t \neq k \Delta t$):**
   - `advance_to(t_mark)` refuses fail-closed before stepping (`live_session_off_grid_fixed_dt_operator`, existing `live_session.py:1319-1324`), leaving session state untouched.

### 3.4 Explicit Boundary Handling & Zero-Silent-Drift Mapping

A finite 3D chemical chamber separates two distinct concepts:
- **Chemical PDE boundary condition** (`grid.boundaries`, 6 faces in `FACE_KEYS` order: `neumann`, `periodic`, `dirichlet`, or Phase 2c `finite_reservoir`, D497), which governs diffusive solute flux across box walls and periodic stencil wrapping (`periodic_xyz`).
- **Kinematic port/body boundary rule** per axis $d \in \{x, y, z\}$ (`AxisBoundaryRule` $\in \{\text{"strict"}, \text{"periodic"}, \text{"reflect"}, \text{"clamp"}\}$), which governs how a moving body/port coordinate crossing `[low_m[d] + margin_d, high_m[d] - margin_d]` maps back into the canonical grid domain.

Notably, a chemotaxis chamber with a maintained axial chemical gradient often pairs **`dirichlet` (or `neumann`) axial faces** with **physically reflecting axial walls** and **`periodic` transverse faces**. Therefore:

| `boundary_mode` Value | Per-Axis Rule Resolution | Topological Cross-Check Against `grid.boundaries` |
| --- | --- | --- |
| `"strict"` **(default)** | `("strict", "strict", "strict")` | Always valid; refuses any coordinate outside `[low_m + margin, high_m - margin]` (`live_session_port_out_of_bounds`). Guarantees **zero silent drift**. |
| `"grid_reflect"` | `"periodic"` if `periodic_xyz[d]` else `"reflect"` | Always valid; delivers **reflecting axial + periodic transverse** behavior automatically for both `neumann` and `dirichlet` axial faces. |
| `(rule_x, rule_y, rule_z)` | Explicit per-axis rules in `{"strict", "periodic", "reflect", "clamp"}` | **Fail-closed (`live_session_boundary_rule_mismatch`):** `"periodic"` requires `periodic_xyz[d] == True` and `wall_margin_m[d] == 0.0`; `"reflect"` and `"clamp"` require `periodic_xyz[d] == False` and `0.0 <= 2 * wall_margin_m[d] < high_m[d] - low_m[d]`. |

**Exact 1D Axis Coordinate Maps (Verified in FP64 in `verify_fr88_math.py`):**

Let $a_d = x_{\text{low}, d} + m_d$, $b_d = x_{\text{high}, d} - m_d$, $S_d = b_d - a_d > 0$ (with $m_d = 0$, $S_d = L_d = x_{\text{high}, d} - x_{\text{low}, d}$ on periodic axes):

1. **`"periodic"` (exact half-open $[x_{\text{low}, d}, x_{\text{high}, d})$ + exact wrap count):**
   $$w = \left\lfloor \frac{x - x_{\text{low}, d}}{L_d} \right\rfloor, \qquad u = (x - x_{\text{low}, d}) - w L_d.$$
   Guard IEEE-754 boundary rounding (e.g., `(-1e-20) % L == L` in float64): if $u < 0$, set $u \leftarrow u + L_d$, $w \leftarrow w - 1$; set $x_{\text{map}} = x_{\text{low}, d} + u$; if $x_{\text{map}} \ge x_{\text{high}, d}$, set $x_{\text{map}} \leftarrow x_{\text{low}, d}$, $w \leftarrow w + 1$.
   - Returns `(x_map, wrap=w, reflections=0, velocity_sign=+1, clamped=False)`.
   - Exact unwrapped displacement recovery: $x_{\text{unwrapped}} = x_{\text{map}} + w_{\text{cum}} L_d$ agrees with raw $x$ to $\le 2\times 10^{-15}\max(L_d, |x|)$ across arbitrary multi-period crossings with zero drift.
2. **`"reflect"` (exact cancellation-free wall-distance folding on $[a_d, b_d]$):**
   - If $a_d \le x \le b_d$: returns `(x, wrap=0, reflections=0, velocity_sign=+1, clamped=False)`.
   - If $x < a_d$: let $d_{\text{wall}} = a_d - x > 0$, $q = \lfloor d_{\text{wall}} / S_d \rfloor \ge 0$, $r = \operatorname{clip}(d_{\text{wall}} - q S_d, 0, S_d)$,
     $$x_{\text{map}} = \begin{cases} a_d + r & (q\text{ even}), \\ b_d - r & (q\text{ odd}). \end{cases}$$
   - If $x > b_d$: let $d_{\text{wall}} = x - b_d > 0$, $q = \lfloor d_{\text{wall}} / S_d \rfloor \ge 0$, $r = \operatorname{clip}(d_{\text{wall}} - q S_d, 0, S_d)$,
     $$x_{\text{map}} = \begin{cases} b_d - r & (q\text{ even}), \\ a_d + r & (q\text{ odd}). \end{cases}$$
   - Total wall bounces $c = q + 1 \ge 1$; normal velocity/heading reflection factor $s_d = (-1)^c \in \{-1, +1\}$; final guard $x_{\text{map}} = \operatorname{clip}(x_{\text{map}}, a_d, b_d)$.
   - **Why wall-distance subtraction matters:** At $x = a_d - 10^{-20}$, $d_{\text{wall}} = a_d - x = +10^{-20}$ incurs **zero cancellation**, preserving exact bounce count $c = 1$, velocity flip $s_d = -1$, and reflected position $a_d + 10^{-20}$ (whereas naive modular shifting `x - low + span` loses all 53 bits and silently miscounts $c = 0$).
3. **`"clamp"`:** Clips to $[a_d, b_d]$; when clipped, sets `clamped=True` and `velocity_sign=0` (halts normal velocity at wall).
4. **Stencil footprint normalization near walls and periodic seams:**
   Every mapped coordinate satisfies $x_{\text{low}, d} \le x_{\text{map}} \le x_{\text{high}, d}$ (and $x_{\text{map}} < x_{\text{high}, d}$ on periodic axes). `continuum_grid.compute_stencils` (`continuum_grid.py:780-900`) automatically:
   - Wraps periodic neighbors modulo $N_d$ (with minimum-image distance for `gaussian_3x3x3`);
   - Clamps (`nearest`/`trilinear`) or masks out-of-box neighbors (`gaussian_3x3x3`) on non-periodic walls;
   - Merges duplicate voxel indices and applies exact pivot-remainder partition of unity ($\big|\sum_k w_{p,k} - 1\big| \le 16\varepsilon$, verified on-device by `own_valid` L1984–1986).

**Pure helper `session.map_port_positions(positions, *, velocities=None, boundary_mode="grid_reflect", wall_margin_m=(0.0, 0.0, 0.0)) -> PortBoundaryMapping`:**
- Side-effect-free (does not mutate session state or require `step_index % K_exch == 0`), allowing outer controllers to reflect body heading vectors via `mapping.velocity_signs`, track unwrapped lab coordinates via `mapping.wrap_counts`, inspect `mapping.reflection_counts`, and then pass canonical `mapping.positions_m` into `set_port_positions(..., boundary_mode="strict")`.

---

## 4. Per-Step / Per-Segment Readout Contract

All readout objects returned by `LiveMotorSession` and `LiveSegmentResult` are **frozen dataclasses** holding **read-only (`arr.setflags(write=False)`) alias-free NumPy copies**.

**Transfer-cost discipline:** When `policy.row_checks == "device"` decides a window cleanly on-device and `observe="end"` (the default for closed-loop stepping), `advance_to` transfers only the single end-of-segment `state` row (zero full-window 3D-grid device-to-host copies!). End-of-segment readouts (`LiveFieldReadout`, `LiveExtentsReadout`, `LivePropulsionReadout`) are assembled in host memory from `start_state` and `end_state` in $< 5\text{ KiB}$. Per-step readout sequences across a segment are obtained cleanly from `LiveSegmentResult.observations` whenever `observe="all"`, `"scheduled"`, or explicit step times are requested.

### 4.1 Local Extracellular Concentrations (`LiveFieldReadout` & `sample_field_at`)

```python
@dataclass(frozen=True)
class LiveFieldReadout:
    """Read-only, alias-free snapshot of continuum-port and local extracellular concentrations."""

    time: float
    species_ids: tuple[str, ...]                          # all model species (S,)
    outside_node_ids: tuple[str, ...]                     # all outside nodes (O,)
    field_species_ids: tuple[str, ...]                    # grid-carried species (S_g,)
    port_ids: tuple[str, ...]                             # continuum ports (P,)
    port_outside_nodes: tuple[str, ...]                   # outside node per port (P,)
    port_cell_ids: tuple[tuple[str, ...], ...]            # attached cell ID(s) per port
    # Continuum-grid interval audit fields (from committed state):
    sample_time_s: np.ndarray                             # [P] float64
    sampled_concentration_mM: np.ndarray                  # [S_g, P] float64 (free eq. H+/ligands in Phase 2b)
    post_exchange_concentration_mM: np.ndarray            # [S_g, P] float64
    stage_volume_scale: np.ndarray                        # [P] float64 (sigma_p; ones in Phase 1)
    anchored_voxels: np.ndarray                           # [P, K_st] int64
    anchored_weights: np.ndarray                          # [P, K_st] float64
    sampled_pH: np.ndarray | None                         # [P] float64 when proton_row is on grid (Phase 2b)
    max_liquid_junction_V: float | None                   # scalar when Phase 2b active, else None
    # Live instantaneous concentrations at self.time (using view.extracellular_volume + stage_read):
    live_outside_concentration_mM: np.ndarray             # [S, O] float64 (free concentrations on closure rows)
    live_port_concentration_mM: np.ndarray                # [S, P] float64 (slice for port_outside_nodes)
    live_outside_pH: np.ndarray | None                    # [O] float64 when proton_row declared
    live_cell_pH: np.ndarray | None                       # [N] float64 when proton_row declared
```

**Exact physical semantics:**
1. **`sampled_concentration_mM` (`[S_g, P]`):** Direct read-only copy of `state.field_sampled_concentration_mM`. In Phase 1 / Phase 2a (neutral grid), this is the raw-voxel overlap concentration $C_{s,p}^{\text{sample}}(t_m)$; in Phase 2b (buffered/charged grid, `MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §3.1` item 4), this is the **equilibrium free concentration** ($x_{i,p}^{\text{in}}$ on held ligands such as free $\text{H}^+$, $c_{B_k,\text{base},p}^{\text{in}}$ on binders, and $C_{u,p}^{\text{sample}}$ on unheld neutral rows).
2. **`sampled_pH` (`[P]` or `None`):** Computed **only** when a declared `cells.kind.rapid_proton_buffer@1` (v1 or general `rapid_binding@1`) explicitly names `proton_row` (respecting `proton_buffer.py:56`: *"The proton is declared, never inferred"*) AND `proton_row` is in `field_species_ids`:
   $$\text{pH}_p^{\text{sample}} = -\log_{10}\!\left(\frac{\text{sampled\_concentration\_mM}[s_H, p]}{\text{PH\_REFERENCE\_mM}}\right), \qquad \text{PH\_REFERENCE\_mM} = 1000.0\text{ mM}.$$
3. **`live_outside_concentration_mM` (`[S, O]`) & `live_port_concentration_mM` (`[S, P]`):** Evaluates `view = model.view(host_layout, host_state, xp=np)` (capturing Law A\*'s exact scoped `view.extracellular_volume[o_p] = sigma_p * V_vox`!) and runs `@3`'s `stage_read` (`_stage_read`), dividing physical free amounts by `view.extracellular_volume`. Thus even mid-interval or on a hybrid held ionic bath `o_bath`, controllers read exact live free concentrations and `pH` without stale `V_0` scaling.
4. **Pure raw-voxel preview `session.sample_field_at(positions=None, *, boundary_mode="strict", wall_margin_m=(0.0, 0.0, 0.0)) -> LiveFieldSample` (Adviser Amendment 2):**
   - Evaluates `cg.compute_stencils` directly on the committed `state.field_amount_fmol` at `positions` (defaulting to `self.current_port_positions`).
   - On **Phase 1 (`disjoint_only`) neutral grids:** reproduces `continuum_field_exchange.py:1544-1545` identically (`n_in = cg.sample_ports(grid, idx, w, xp=np)`, `c_sample = n_in / V_vox`, `sigma = ones`).
   - On **Phase 2a (`volume_partitioned`) neutral grids:** reproduces `continuum_field_exchange.py:1756-1765`'s exact partitioned staging arithmetic identically on host NumPy (`sigma, _ = cg.compute_overlap_partitions(idx, w, n_vox, xp=np)`, `n_in = cg.sample_ports_partitioned(grid, idx, w, safe_sigma, xp=np)`, `c_sample = n_in / (safe_sigma[None, :] * V_vox)`), guaranteeing **bit-for-bit (0-ULP)** parity with host `apply_event_overlapping(..., xp=np)` (even when $\sigma_p < 1$ causes non-trivial floating-point scaling) and agreement within host-vs-XLA FMA/reciprocal lowering ($\le 16\text{ ULP}$) against compiled XLA `apply_event_overlapping(..., xp=jnp)`, alongside the separate 0-ULP full-state offline replay check.
   - On **Phase 2b buffered & charged grids** (`BufferedContinuumFieldExchange`, landed in `398e54c07`): reproduces `continuum_field_exchange.py:apply_event_buffered` identically (`cfe._closure_params_from_layout(p)` + `cg.solve_buffered_equilibrium` + `cg._place_rows` on `c_tot_in = n_in / (sigma * V_vox)`), guaranteeing **0-ULP** parity vs host `apply_event_buffered(..., xp=np)` and $\le 16\text{ ULP}$ vs compiled XLA on conserved totals (`staged_amount_fmol`), equilibrium free concentrations (`sampled_concentration_mM`), `stage_volume_scale`, and `sampled_pH`—without mutating `self._checkpoint`.

### 4.2 Signed Transport and Reaction Extents (`LiveExtentsReadout` & `LiveSegmentExtents`)

```python
@dataclass(frozen=True)
class LiveExtentsReadout:
    """Cumulative signed transport, reaction, rotary, and field-exchange extents at `time`."""

    time: float
    cycle_population_ids: tuple[str, ...]                 # [P_pop]
    rotor_ids: tuple[str, ...]                            # [W]
    cycle_extent_fmol: np.ndarray                         # [M, P_pop] float64 (= state.cycle_count, signed N->P)
    rotor_angle_rad: np.ndarray                           # [W] float64 (continuous unwrapped)
    rotor_geared_turn_rad: np.ndarray | None              # [W] float64 (when direction scheduled)
    # Optional local_species_reactions@1 extents:
    reaction_route_ids: tuple[tuple[str, str], ...]       # ((reaction_id, node_id), ...)
    reaction_extent_fmol: np.ndarray | None               # [R_route] float64 (signed on passive routes)
    # Optional continuum_field_exchange@1 extents:
    field_species_ids: tuple[str, ...]                    # [S_g]
    port_ids: tuple[str, ...]                             # [P]
    field_debited_fmol: np.ndarray | None                 # [S_g, P] float64 (completed intervals, positive=from_field)
    field_interval_uptake_fmol: np.ndarray | None         # [S_g, P] float64 (pending mid-interval; 0 at boundary)
    field_last_interval_uptake_fmol: np.ndarray | None    # [S_g, P] float64 (most recently completed interval)
    field_last_interval_slot_debit_fmol: np.ndarray | None  # [S_g, P, K_st] float64 (Phase 2a/2b Law A*, else None)


@dataclass(frozen=True)
class LiveSegmentExtents:
    """End-of-segment cumulative extents paired with exact signed per-segment increments."""

    start_time: float
    end_time: float
    end: LiveExtentsReadout
    delta_cycle_extent_fmol: np.ndarray                   # [M, P_pop] = end - start
    delta_rotor_angle_rad: np.ndarray                     # [W] = end - start
    delta_reaction_extent_fmol: np.ndarray | None         # [R_route] = end - start
    delta_field_uptake_fmol: np.ndarray | None            # [S_g, P] = (debited + interval)_end - (debited + interval)_start
```

**Note on `delta_field_uptake_fmol`:** Using `(field_debited_fmol + field_interval_uptake_fmol)_end - (field_debited_fmol + field_interval_uptake_fmol)_start` gives the exact signed solute uptake across the segment whether the segment starts/ends on an exchange boundary OR on a mid-interval on-grid step (and equals `field_last_interval_uptake_fmol` to machine precision when advancing exactly one exchange interval $[t_m, t_{m+1})$!).

### 4.3 Solved Coupled Rotary-Propulsion Body Velocities (`v`, `omega_body`)

#### Clean Separation of Physics Responsibilities (D144)

Consider a general overdamped rigid body with 6 generalized velocities $\mathbf{U} = (\mathbf{v}, \boldsymbol{\Omega}) \in \mathbb{R}^6$ ($\mathbf{v} \in \mathbb{R}^3$ in $\text{m/s}$, $\boldsymbol{\Omega} \in \mathbb{R}^3$ in $\text{rad/s}$) and $G$ rotary shafts with physical angular velocities $\boldsymbol{\omega}^{\text{phys}} \in \mathbb{R}^G$ ($\text{rad/s}$) immersed in a low-Reynolds viscous fluid. Its general linear reciprocal hydrodynamic balance is governed by the symmetric positive-definite $(6+G) \times (6+G)$ grand resistance matrix $\mathcal{R} = \mathcal{R}^T \succ 0$:
$$\begin{pmatrix} \mathbf{F}_{\text{ext}} \\ \mathbf{T}_{\text{ext}} \\ \boldsymbol{\tau}^{\text{phys}}_{\text{motor}} + \boldsymbol{\tau}^{\text{phys}}_{\text{ext}} \end{pmatrix} = \begin{pmatrix} \mathcal{R}_{BB} & \mathcal{R}_{BS} \\ \mathcal{R}_{SB} & \mathcal{R}_{SS} \end{pmatrix} \begin{pmatrix} \mathbf{U} \\ \boldsymbol{\omega}^{\text{phys}} \end{pmatrix}, \qquad \mathcal{R}_{SB} = \mathcal{R}_{BS}^T.$$

For a force-free, torque-free autonomous body ($\mathbf{F}_{\text{ext}} = \mathbf{0}$, $\mathbf{T}_{\text{ext}} = \mathbf{0}$), exact Schur-complement elimination of $\mathbf{U}$ yields two exact coupled identities:
$$\mathbf{U} = \begin{pmatrix} \mathbf{v}_{\text{body}} \\ \boldsymbol{\Omega}_{\text{body}} \end{pmatrix} = \underbrace{\bigl(-\mathcal{R}_{BB}^{-1}\,\mathcal{R}_{BS}\bigr)}_{\mathbf{M}_{U\omega} \in \mathbb{R}^{6 \times G}}\,\boldsymbol{\omega}^{\text{phys}}, \qquad \boldsymbol{\tau}^{\text{phys}}_{\text{motor}} + \boldsymbol{\tau}^{\text{phys}}_{\text{ext}} = \underbrace{\bigl(\mathcal{R}_{SS} - \mathcal{R}_{SB}\,\mathcal{R}_{BB}^{-1}\,\mathcal{R}_{BS}\bigr)}_{R_{\text{phys}}^{\text{eff}} \in \mathbb{R}^{G \times G} \succ 0}\,\boldsymbol{\omega}^{\text{phys}},$$
with **exact total viscous dissipation invariance**:
$$\begin{pmatrix} \mathbf{U} \\ \boldsymbol{\omega}^{\text{phys}} \end{pmatrix}^T \mathcal{R} \begin{pmatrix} \mathbf{U} \\ \boldsymbol{\omega}^{\text{phys}} \end{pmatrix} \equiv (\boldsymbol{\omega}^{\text{phys}})^T R_{\text{phys}}^{\text{eff}}\,\boldsymbol{\omega}^{\text{phys}} \ge 0.$$

This defines an unambiguous, 100% general architectural boundary:
1. **What lives inside `Cells`'s existing coupled SPD rotary law (`overdamped_rotor.py`, `transporter.py`):**
   - Solves the coupled motor-load equilibrium using $R_{\text{phys}} \equiv R_{\text{phys}}^{\text{eff}}$ (and $\Gamma(t_k)$ via `motor_frame_load`), producing exact physical shaft speeds $\boldsymbol{\omega}^{\text{phys}}$ (`readouts().derivative.rotor_angle_rad` / `observe().rotor_speed_rad_s`), unwrapped shaft angles $\boldsymbol{\theta}^{\text{phys}}$, motor work, and exact total fluid viscous dissipation $\sum_{i \in g} Q_{\text{drag}, i} = \int 10^{-9} N_r (\boldsymbol{\omega}^{\text{phys}})^T R_{\text{phys}}^{\text{eff}} \boldsymbol{\omega}^{\text{phys}}\,dt$ (already accounting for BOTH body translation/rotation drag AND shaft rotation drag!).
2. **What lives in FR-88's general host-side propulsion readout interface (`live_session.py`):**
   - Because infinitely many $(\mathcal{R}_{BB}, \mathcal{R}_{BS}, \mathcal{R}_{SS})$ triples share one reduced $R_{\text{phys}}^{\text{eff}}$, the $6 \times G$ kinematic map $\mathbf{M}_{U\omega}$ cannot be inferred from $R_{\text{phys}}^{\text{eff}}$ alone and must be declared explicitly per body via either of two immutable, organism-neutral coupling types:

```python
@dataclass(frozen=True)
class GrandResistanceCoupling:
    """General linear low-Reynolds rigid-body + G-shaft SPD grand resistance matrix (SI units).

    `matrix_si` has shape (6 + G, 6 + G) in basis (v_x, v_y, v_z [m/s], Omega_x, Omega_y,
    Omega_z [rad/s], omega_0, ..., omega_{G-1} [rad/s]) with conjugate wrench/torque
    (F [N], T [N*m], tau_shaft [N*m]).
    """

    rotor_ids: tuple[str, ...]                  # G >= 1 declared rotor IDs
    matrix_si: tuple[tuple[float, ...], ...]    # (6+G, 6+G) symmetric positive definite
    coupling_id: str | None = None              # optional link to model rotor_coupling for Schur check
    tolerance_rtol: float = 1e-10               # Schur-complement vs active R_phys consistency check

    def effective_shaft_resistance_pN_nm_s_per_rad(self) -> np.ndarray: ...  # [G, G] = 1e21 * R_eff
    def propulsion_mobility(self) -> tuple[np.ndarray, np.ndarray]: ...       # (M_v [3,G] m/rad, M_Omega [3,G])


@dataclass(frozen=True)
class PropulsionMobilityCoupling:
    """Direct general linear propulsion velocity map: v = M_v @ omega, Omega = M_Omega @ omega."""

    rotor_ids: tuple[str, ...]                  # G >= 1 declared rotor IDs
    linear_m_per_rad: tuple[tuple[float, ...], ...]       # [3, G] m/rad
    angular_per_rad: tuple[tuple[float, ...], ...]        # [3, G] dimensionless (rad/rad)
    coupling_id: str | None = None              # optional metadata link to coupling group
```

**Numerical conditioning of mixed-unit SI grand resistance matrices (Symmetric Jacobi Equilibration):**
In realistic micro-scale SI units, $\mathcal{R}_{vv} \sim 2\times 10^{-8}\text{ N}\cdot\text{s/m}$ while $\mathcal{R}_{SS} \sim 2\times 10^{-22}\text{ N}\cdot\text{m}\cdot\text{s/rad}$, a **$10^{14}$ diagonal scale ratio**. Raw unscaled Cholesky or eigenvalue checks would suffer severe ill-conditioning. `GrandResistanceCoupling` therefore validates and solves strictly in **symmetrically Jacobi-equilibrated dimensionless coordinates**:
1. Check every diagonal entry $\mathcal{R}_{ii} > 0$ and scale-invariant symmetry $|\mathcal{R}_{ij} - \mathcal{R}_{ji}| \le 10^{-12}\sqrt{\mathcal{R}_{ii}\mathcal{R}_{jj}}$, then symmetrize $\mathcal{R} \leftarrow \tfrac{1}{2}(\mathcal{R} + \mathcal{R}^T)$.
2. Form $D = \operatorname{diag}(\mathcal{R})$, $\hat{\mathcal{R}} = D^{-1/2}\mathcal{R} D^{-1/2}$ (unit diagonal), verify $\lambda_{\min}(\hat{\mathcal{R}}) > 10^{-12}$ and Cholesky factorization of $\hat{\mathcal{R}}$ succeeds with all pivots $> 0$.
3. Factor $\hat{\mathcal{R}}_{BB} = \hat{L}_B \hat{L}_B^T$, solve $Y = \hat{L}_B^{-1}(D_B^{-1/2}\mathcal{R}_{BS})$ and $Z = \hat{L}_B^{-T} Y$, obtaining:
   $$\mathbf{M}_{U\omega} = -D_B^{-1/2} Z, \qquad R_{\text{phys}}^{\text{eff}} = \tfrac{1}{2}\bigl((\mathcal{R}_{SS} - Y^T Y) + (\mathcal{R}_{SS} - Y^T Y)^T\bigr), \qquad R_{\text{phys, pN}\cdot\text{nm}}^{\text{eff}} = 10^{21}\,R_{\text{phys}}^{\text{eff}}.$$
   *(Verified in `verify_fr88_math.py` across a $1.20 \times 10^{14}$ SI scale ratio with 5 coupled shafts: equilibrated Cholesky minimum pivot `0.9736`, exact dissipation identity relative error **`0.00e+00`**, force-free/torque-free residual **`1.35e-16`**!)*
4. **Complete-block requirement & fail-closed mechanical consistency across ALL load setters (Adviser Amendment 2):**
   - In FR-88 v1, every `GrandResistanceCoupling` MUST match a **complete** supported physical rotor-load block in the session's `RotorDeclaration`: either (a) an exact rotor-set match (in any permutation) to one declared `RotorCoupling` group (with `coupling_id` either `None` or equal to that group's `id`), OR (b) a single uncoupled rotor (`G == 1`, `rotor_id not in coupled_ids`, `coupling_id is None`). Partial subsets of a coupled group, mixed coupled/uncoupled sets, or multi-rotor uncoupled sets without a declared `RotorCoupling` are **refused fail-closed** (`live_session_invalid_propulsion`).
   - `LiveMotorSession` checks that $10^{21} R_{\text{phys}}^{\text{eff}}$ matches the active physical resistance matrix of that complete block (in `pN·nm·s/rad`, accounting for `"Hz"` conversion and rotor permutation) within `tolerance_rtol` (default `1e-10`), raising `live_session_propulsion_resistance_mismatch` on any mismatch.
   - This Schur-complement check is enforced BEFORE committing across **EVERY** API that binds or changes hydrodynamic loads: `__init__(..., propulsion=...)`, `load_snapshot(..., propulsion=...)`, `set_propulsion_couplings(...)`, `set_controls(...)`, AND inherited `set_rotor_controls(...)` (whenever `coupling_resistance` or `drag` is updated).
   - **Explicit scope distinction for `PropulsionMobilityCoupling`:** `PropulsionMobilityCoupling` is a declared **kinematic-only** velocity map $(\mathbf{M}_v, \mathbf{M}_\Omega)$ carrying no resistance blocks; its validation verifies rotor-ID membership, matrix shape/finiteness, and optional `coupling_id` rotor-set membership, and explicitly does **not** cross-check against `coupling_resistance` or `drag`.

**Propulsion Readout Object (`BodyPropulsionState` — Explicit Body-Frame vs Lab-Frame Labeling, Adviser Amendment 2):**

```python
@dataclass(frozen=True)
class BodyPropulsionState:
    """Instantaneous (and optional exact angle-integrated body-frame) rigid-body propulsion state.

    `body_frame_integrated_displacement_m = M_v @ delta_theta_phys` is the exact integral of
    body-frame linear velocity under a constant coupling map; it equals fixed-lab displacement ONLY
    for pure non-rotating translation (Omega == 0). For a turning body, lab-frame displacement
    requires integrating the evolving orientation: Delta_x_lab = integral Q(t) M_v omega(t) dt with
    dQ/dt = Q [Omega_body]_x in the outer caller.
    """

    body_id: str
    rotor_ids: tuple[str, ...]
    frame: Literal["body", "lab"]
    rotor_speed_rad_s: np.ndarray                               # [G] float64, write=False
    linear_velocity_m_per_s: np.ndarray                         # [3] float64 (M_v @ omega, or Q @ M_v @ omega in lab frame)
    angular_velocity_rad_per_s: np.ndarray                      # [3] float64 (M_Omega @ omega, or Q @ M_Omega @ omega in lab frame)
    # Populated on segment readouts (exact IMEX angle integrals in BODY frame under constant coupling):
    body_frame_integrated_displacement_m: np.ndarray | None = None        # [3] = M_v @ delta_theta_phys
    body_frame_integrated_rotation_rad: np.ndarray | None = None          # [3] = M_Omega @ delta_theta_phys
    body_frame_mean_linear_velocity_m_per_s: np.ndarray | None = None     # [3] = body_frame_integrated_displacement_m / dt_seg
    body_frame_mean_angular_velocity_rad_per_s: np.ndarray | None = None  # [3] = body_frame_integrated_rotation_rad / dt_seg
    total_viscous_power_pJ_s: float | None = None               # 1e-9 * N_r * omega^T R_eff omega (when GrandResistance)
```

- **`session.propulsion_readout(orientations=None) -> Mapping[str, BodyPropulsionState]`:** Evaluates instantaneous $\boldsymbol{\omega}^{\text{phys}}$ via `self.readouts()` under the currently staged live controls and returns alias-free read-only `BodyPropulsionState` per declared body ID (`frame="body"` by default; optionally rotating $(\mathbf{v}_{\text{body}}, \boldsymbol{\Omega}_{\text{body}})$ to `frame="lab"` via caller-supplied $Q \in SO(3)$, checked for $\|Q^T Q - I\|_\infty \le 10^{-10}$ and $|\det Q - 1| \le 10^{-10}$, refusing invalid rotations or unknown body IDs with `live_session_invalid_orientation`).
- **`session.set_propulsion_couplings(propulsion) -> None`:** Atomically replaces declared propulsion couplings (re-running all SPD, complete-block, rotor-ID, and Schur-complement consistency checks before committing).
- **Exact angle-integrated body-frame velocity integral on `LiveSegmentResult.propulsion`:** Because $\mathbf{M}_{U\omega}$ is held constant across one `advance_to` segment, integrating $\mathbf{v}_{\text{body}}(t) = \mathbf{M}_v\,\boldsymbol{\omega}^{\text{phys}}(t)$ and $\boldsymbol{\Omega}_{\text{body}}(t) = \mathbf{M}_\Omega\,\boldsymbol{\omega}^{\text{phys}}(t)$ over $[t_a, t_b]$ gives exact body-frame integrals `body_frame_integrated_displacement_m` $= \mathbf{M}_v \Delta\boldsymbol{\theta}^{\text{phys}}$ and `body_frame_integrated_rotation_rad` $= \mathbf{M}_\Omega \Delta\boldsymbol{\theta}^{\text{phys}}$ directly from `Cells`'s IMEX-integrated `rotor_angle_rad`—eliminating endpoint-quadrature error on speed variations while keeping the body-frame vs lab-frame distinction explicit (`frame="body"`). When a body rotates ($\boldsymbol{\Omega} \neq \mathbf{0}$), outer callers integrate lab pose via $\Delta\mathbf{x}_{\text{lab}} = \int_{t_a}^{t_b} Q(t)\mathbf{M}_v\boldsymbol{\omega}^{\text{phys}}(t)\,dt$ (e.g., midpoint / Lie-group exponential update $Q_{\text{mid}} = Q_k \exp(\tfrac{1}{2}[\Delta\boldsymbol{\theta}_b]_\times)$, $\mathbf{x}_{k+1} = \mathbf{x}_k + Q_{\text{mid}}\Delta\mathbf{s}_b$, $Q_{k+1} = Q_k \exp([\Delta\boldsymbol{\theta}_b]_\times)$).
- **`LiveSegmentResult` additions (all optional with default `None` for 100% FR-87 backwards compatibility):**
  - `port_positions: LivePortPositionSnapshot | None = None`
  - `field_readout: LiveFieldReadout | None = None`
  - `extents: LiveSegmentExtents | None = None`
  - `propulsion: Mapping[str, BodyPropulsionState] | None = None`

---

## 5. Split-Checkpoint Persistence (`write_snapshot`/`load_snapshot`) & 0-ULP Offline Replay Export

### 5.1 Prescribed-Prefix Preservation & Exact Integer-Step Hold-Waypoint Export (Adviser Amendment 1)

In `LiveMotorSession` with `live_ports=True`, live port updates appended during the session are piecewise-constant across exchange intervals $[t_m, t_{m+1})$, whereas `continuum_field_exchange@1`'s offline `continuum_field_trajectories` format (`continuum_field_exchange.py:875-967`) uses piecewise-linear interpolation between strictly increasing on-grid waypoints.

**Prescribed-Prefix Preservation Invariant (Adviser Amendment 1):**
When a session starts from a checkpoint at `start_time > 0` whose input `spec` already contains a piecewise-linear prescribed trajectory ending at or before `start_time` (e.g., `K_exch = 4`, prescribed waypoints `step 0 -> x = 0` and `step 8 -> x = 1`, checkpoint loaded at `step 9`), `LiveMotorSession` **MUST NOT** reinterpret those historical waypoints as a piecewise-constant live hold history (which would erroneously insert a step-4 hold at `x = 0` and corrupt the historical `step 4` sample `x = 0.5`). Instead:
- `self._prefix_waypoints[pid]` stores the exact original parsed waypoints `(step_i, time_i, pos_i)` from the input `spec` verbatim.
- `self._port_history` marks reconstructed synthetic hold waypoints (where every port's position equals the immediately preceding snapshot's position) with `is_position_change=False`, cleanly distinguishing synthetic holds from actual user updates (`is_position_change=True`).
- `self._live_port_updates` records exclusively live updates issued via `set_port_positions` / `set_controls(port_positions=...)` at `step_index >= start_step` (replacing the tail if updated multiple times at the same `step_index`).

**Exact Prefix + Hold-Waypoint Suffix Algorithm (`session.export_continuum_trajectories() -> dict[str, list[dict[str, Any]]]`):**
For each port `pid` in `self.port_ids`:
1. Initialize `wps = list(self._prefix_waypoints[pid])` (starting from `(0, 0.0, pos_0)` and preserving every prescribed prefix waypoint verbatim).
2. Walk each live update `(step_b, pos_b)` in `self._live_port_updates`, comparing against the current tail `(step_a, time_a, pos_a) = wps[-1]`:
   - If `step_b == step_a` (only possible when reloading directly at an exchange-boundary waypoint `start_step == step_a` and immediately overriding `pos` at `start_step` before executing `step_a`):
     - If `pos_b == pos_a`: no-op.
     - Otherwise: pop `(step_a, time_a, pos_a)`; for every executed historical exchange boundary `step_s = m * K_exch` strictly between `wps[-1][0]` and `step_b`, materialize its exact evaluated sample from the original prefix via `apply_event` arithmetic, append `(step_s, float(step_s) * dt, pos_s)`, and when $K_{\text{exch}} \ge 2$ and `step_s + K_exch - 1 < step_b`, also emit its zero-velocity hold `(step_s + K_exch - 1, float(step_s + K_exch - 1) * dt, pos_s)`; if `step_b - 1 > wps[-1][0]`, append hold `(step_b - 1, float(step_b - 1) * dt, wps[-1][2])`; then append `(step_b, float(step_b) * dt, pos_b)`.
   - Else (`step_b > step_a`):
     - If `pos_b == pos_a`: skip (port stayed stationary).
     - Else: let `step_hold = step_b - 1`; if `step_hold > step_a` (always true whenever $K_{\text{exch}} \ge 2$ and on multi-step holds at $K_{\text{exch}} = 1$), emit an exact on-grid **hold waypoint** `(step_hold, float(step_hold) * dt, pos_a)`; then emit `(step_b, float(step_b) * dt, pos_b)`.
3. Emit `[{"time": float(t), "position_m": list(pos)} for _, t, pos in wps]`.

**Theorem (Exact 0-ULP Offline Replay Parity for Prescribed Prefixes & Live Suffixes):**
Inside `continuum_field_exchange.py`, `_evaluate_port_positions_m` inserts `jax.lax.optimization_barrier` on `t_k = step_count.astype(float64) * field_dt_s` and `dt_rel = t_k - field_port_anchor_time_s` when tracing under JAX (`xp is not np`), preventing XLA CPU LLVM from FMA-contracting `step_count * dt - anchor_time_s` into a nonzero residual ($\sim 10^{-18}\,\text{s}$) at non-dyadic `dt` (such as `dt = 1e-3`). Consequently, for every step $k \in \{0, 1, \dots, K_{\text{end}} - 1\}$:
1. At every historical exchange-interval start $k = m K_{\text{exch}} < \text{start\_step}$ (`at_start == True`):
   - Either the original prescribed prefix segment covering $k$ is emitted completely untouched, OR (in the boundary-override case `step_b == step_a`) an exact anchor waypoint at $k$ carrying the prefix's exact `apply_event` evaluation (with a hold at $k + K_{\text{exch}} - 1$ when $K_{\text{exch}} \ge 2$) is materialized; in both cases `pos_off == pos_prefix` to **0 ULP** (e.g., for `K_exch = 4`, `(step 0, x=0) -> (step 8, x=1)` loaded at `step 9`, `step 4` retains `x = 0.5` identically).
2. At every live exchange-interval start $k = m K_{\text{exch}} \ge \text{start\_step}$ (`at_start == True`):
   - Whenever $K_{\text{exch}} \ge 2$ (or on any multi-step hold / terminal segment at $K_{\text{exch}} = 1$), $k$ lies inside a zero-velocity plateau `[step_a, step_b - 1]` (or terminal `[step_b, end]`) with **`field_port_velocity_m_per_s == (0.0, 0.0, 0.0)` identically**, matching `LiveMotorSession`'s live control row bit-for-bit on `anchor_position_m`, `anchor_time_s`, AND `velocity`.
   - At $K_{\text{exch}} = 1$ with consecutive single-step jumps (`step_b == step_a + 1`), pinning `anchor_time_s = float(step_a) * dt` paired with `_evaluate_port_positions_m`'s optimization barrier ensures `dt_rel == 0.0` identically under compiled XLA CPU, so `pos_off == anchor_position_m` to **0 ULP**.
3. At every mid-interval step $k = m K_{\text{exch}} + r$ ($1 \le r < K_{\text{exch}}$, `at_start == False`):
   - Because `_evaluate_port_positions_m` guarantees `dt_rel == 0.0` identically at `step_hold = step_b - 1` even when `pos_a` sits on an exact box face (`low_m[d]` or `high_m[d]`, including wall landings, `"clamp"` contacts, or periodic seams `y = 0.0` from `grid_reflect`), `pos_off` never undershoots `low_m` or overshoots `high_m` under XLA CPU FMA (`pos_ok == True` unconditionally) while `apply_mask = at_start & valid` is `False` (zero state mutation). $\blacksquare$

**`export_replay_spec(*, end_time=None, exact_grid=True, observation_times=None) -> SimulationSpec`:**
- Exports BOTH `export_fr85_controls(include_inspection_marks=exact_grid)` (into `rotor_controls` / `rotor_coupling_controls`) AND, when `self._live_ports` is `True`, `export_continuum_trajectories()` (into `experiment["continuum_field_trajectories"]`).
- Running `windows.run_windowed(replay_spec, policy=session.policy)` reproduces the entire closed-loop live session's final state, grid inventory, extents, shaft angles, and ledgers to **0 ULP**.

### 5.2 Standard Schema-v1 Split-Checkpoint Save & Load (Zero D239 Bypass)

- **`session.save_snapshot(directory: str | Path) -> Path`:**
  1. Calls `snap_spec = self.export_replay_spec(end_time=self.end_time, exact_grid=True)` — embedding the complete realized rotor control history AND complete realized port position history up to `self.time` (`<= self.end_time`), with zero waypoints strictly after `self.time`.
  2. Syncs `ckpt = replace(self._checkpoint, event_index=schedule.event_index(snap_spec, self._checkpoint.time))`.
  3. Delegates directly to **untouched** `cells.records.io.write_snapshot(directory, snap_spec, ckpt)`.
  - Works cleanly at exchange boundaries (both **before** and **after** `set_port_positions` / `set_controls`) AND at mid-exchange on-grid steps (where `state.field_anchored_voxels`, `state.field_anchored_weights`, `state.field_stage_volume_scale`, and `state.field_interval_uptake_fmol` travel inside `state.npz`).
  - `validate_checkpoint(snap_spec, ckpt)` passes unconditionally because `EventGrid(snap_spec)` retains the exact `k * dt` lattice, `wps[0].position_m == pos0` keeps `initialise(snap_spec).layout` bitwise identical to `ckpt.layout`, and `model.check_values` closes from `state` alone.
- **`LiveMotorSession.load_snapshot(directory: str | Path, *, policy=DEFAULT_POLICY, live_ports="auto", propulsion=None) -> LiveMotorSession`:**
  1. Calls **untouched** `saved = cells.records.io.load_snapshot(directory)` (no `continuity=` parameter—preserving D239's strict refusal of uncertified source/runtime changes).
  2. Restores `(live_direction, live_resistance, live_drag)` from `RotorDeclaration`'s `ScheduledRotorEntry` flags, and resolves `live_ports` (`"auto"` $\implies$ `True` whenever `continuum_field_exchange@1` is present with no future waypoints `> checkpoint.time`).
  3. Reconstructs BOTH `_control_history` AND `_port_history` up to `saved.checkpoint.time`, stages `_rotor_overlay | _port_overlay` at `saved.checkpoint.time`, and validates optional `propulsion` against restored active `coupling_resistance`.
  4. Continuing the reloaded session matches an uninterrupted live run AND offline FR-84 + FR-85 replay to **0 ULP**.
  - **Explicit persistence contract (Adviser Amendment 2):** Standard schema-v1 `save_snapshot` / `load_snapshot` (`cells_complete_numerical_checkpoint`, zero D239 `continuity=` bypass) reproduces **bitwise-identical (0-ULP) numerical continuation under identical subsequent control/position inputs**. Schema-v1 `manifest.json` stays 100% unchanged and does **not** persist caller-owned external state: autonomous closed-loop restart additionally requires the caller to persist and restore its own rigid-body pose/orientation ($\mathbf{x}_{\text{lab}}, Q \in SO(3)$), controller memory/RNG state, and runtime propulsion bindings / host boundary counters (passing `propulsion=...` to `LiveMotorSession.load_snapshot(...)`; `cumulative_port_wraps` and `cumulative_port_reflections` reset to `(0, 0, 0)` on reload with zero numerical effect).

---

## 6. Multi-Cell FR-84 Phase 2b Composition, Scaling (`N >= 2` → `N = 32+`), D148 Static-Absence & Device Checks

### 6.1 Exact `DEVICE_CHECKS` Budget (`MAX_DEVICE_CHECKS = 31`)

Auditing exact `LEDGERS` constants across `src/cells/`:

| Component | Source Citation | Ledger Names | Count |
| --- | --- | --- | ---: |
| Inner `@3` base | `surface_pump.py:697-708` | `local`, `outside`, `total`, `charge`, `electrode`, `global_charge`, `energy`, `reservoir_work`, `electrode_work`, `metabolic_work` | **10** |
| `transporter@1` rotors | `transporter.py:1715` | `rotor_energy`, `rotor_turns` | **2** |
| `local_species_reactions@1` | `species_reactions.py` | *(folds into `@3` ledgers; 0 own ledgers)* | **0** |
| `continuum_field_exchange@1` (Phase 1 / 2a / 2b) | `continuum_field_exchange.py:161` | `field_material`, `field_debit_sync`, `field_grid_energy` | **3** |
| `DEVICE_CHECKS` bookends | `pump_composite.py:1748` | `domain`, `dissipation` | **2** |
| **Total (pure or buffered continuum + rotors + reactions)** | — | `n_ledgers = 15` | **17 $\le$ 31** |
| **Total (+ `scheduled_bath_composition@1`, `bath_schedule.py:158`)** | — | `+3` (`bath_dose`, `bath_dose_free_energy`, `bath_neutrality`) $\implies$ `n_ledgers = 18` | **20 $\le$ 31** |

Both configurations leave **11–14 slots of headroom** below `vector_windows.MAX_DEVICE_CHECKS = 31` (`vector_windows.py:100`), and `DeviceRowChecks` (`row_checks.py:221-304`) executes all 17 (or 20) checks on-device with `row_checks_compile_count == 1` and guard-band handback (`HOST_DECIDES_ABOVE = 0.5`).

### 6.2 Multi-Cell Scaling Audit (`N = 2` $\to$ `N = 32+` Cells) & Phase 2b Composition

| Subsystem | $N = 2$ to $N = 32+$ Multi-Cell Workload | Codebase Limit & Behavior (`main` `f8d84c32e`) | FR-88 Scaling & Phase 2b Verdict |
| --- | --- | --- | --- |
| **Dynamic overlap & Law A\* $\sigma_p$** | $P = 32$ ports, $K_{\text{st}} \in \{1, 8, 27\}$, dynamic live relocations with heavy overlap ($W_{\mathbf{v}} \ge 6$) | `compute_overlap_partitions` & `unstage_ports_overlapping` (`continuum_grid.py:1154-1481`): $O(S_g(V + PK \log(PK)))$ canonical sorted scatter-add; zero $O(P^2 K^2)$ tensors | **Admitted & 0-ULP permutation-invariant** under live port moves; `field_last_interval_slot_debit_fmol` is `2–14 KiB` at $P = 32$. |
| **Door S scoped `extracellular_volume`** | 32 finite staging nodes `{o_0..o_31}` rescaled dynamically by $\sigma_p(t_m)$ | `FIELD_INPUT_NODE_CAP = 64` (`pump_composite_adapter.py:163`) applies only to `FIELD_INPUTS`; `extracellular_volume` $\notin$ `FIELD_INPUTS` | **Zero `refresh_field`**, zero 64-node cap hit! |
| **Multi-gauge two-plate capacitance (pure finite Phase 2a/2b)** | $N = 32$ electrically isolated `{cell_i, o_i}` components, zero held bath | `closure.gauge_references` (`surface_field.py:277-341`, `surface_pump_v3_spec.py:1280-1348`): `FACTORED_MAX_NODES = 2048`, `SPARSE_MAX_NODES = 65536`; exact $Q_{c_i} + Q_{o_i} \equiv 0$, $\phi_{o_i} \equiv 0$ | **Works seamlessly** with `LiveMotorSession` (`to_dict()` / `parse_spec()` round-trip verified at `surface_pump_v3_spec.py:1010-1015`). |
| **Phase 2b buffered/charged exterior & electroneutral re-staging** | Electrogenic `ion_rotary_serial@1` + proton leak directly on buffered continuum ports $o_p$ | `BufferedContinuumFieldExchange` (`MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md §3`): electroneutral `counter_ion` pairing ($\delta Q_{\text{restage}} \equiv 0.0\text{ C}$), Exact Fractional-Volume Well-Mixed Return ($\Phi_{\text{spec}} \ge 0$, $t^* > 0$), $|\Delta\phi_{\text{LJ}}| \le \Delta\phi_{\max}$ | **Zero FR-88 coupling assumptions:** `LiveMotorSession` discovers `field_op` via `composite_spec.entries`, automatically picking up Phase 1, Phase 2a, and Phase 2b; any Phase 2b runtime breach (`liquid_junction_envelope`, `buffered_voxel_closure`) triggers clean segment-atomic `NumericalError` rollback! |
| **32 independent coupled rotor groups** | $N = 32$ cells $\times$ $G \in \{2, 5\}$ coupled rotors ($W = 64$ to $160$) | `MAX_COUPLED_ROTORS = 16` (`overdamped_rotor.py:121`) is **per group**; all 32 groups admitted today! | **Host switching:** `< 0.2 ms` (32 tiny $G \times G$ Cholesky solves). **Device watch item:** `overdamped_rotor.solve_coupled` (`overdamped_rotor.py:437`) currently runs dense `[W, W]` LU across 24 Newton steps—fast at $N = 2\text{–}16$ ($W \le 64$), ~$5\text{–}15\text{ ms}$/stage at $W = 160$. Future pure optimization: block-diagonal grouped Newton over disjoint blocks ($O(NG^3)$ instead of $O(N^3 G^3)$, $1{,}024\times$ speedup at $N = 32$, zero physics change). |

### 6.3 Integration with Landed FR-84 Phase 2b (`398e54c07`)

FR-88 integrates directly with all three static variants of `cells.operator.continuum_field_exchange@1` (`ContinuumFieldExchange`, `OverlappingContinuumFieldExchange`, and landed Phase 2b `BufferedContinuumFieldExchange` in `398e54c07`, D496), with all session logic inside `src/cells/execution/live_session.py` and only the shared XLA FMA barrier helper `_evaluate_port_positions_m` in `src/cells/operators/continuum_field_exchange.py`:
- `LiveFieldReadout` exposes `field_sampled_concentration_mM` (equilibrium free concentrations in Phase 2b), `field_post_exchange_concentration_mM`, `field_stage_volume_scale`, `field_max_lj_potential_V`, `sampled_pH` (via declared `cells.kind.rapid_proton_buffer@1` `proton_row`), and live scoped free concentrations / `pH`.
- `sample_field_at()` dispatches `BufferedContinuumFieldExchange` directly through `cfe._closure_params_from_layout` + `cg.solve_buffered_equilibrium` for 0-ULP parity against host `apply_event_buffered(..., xp=np)`.
- End-to-end compiled 2-cell overlapping 3D Phase 2b live control + coupled electrogenic `cells.cycle.ion_rotary_serial@1` (`GrandResistanceCoupling`) + split-checkpoint + 0-ULP offline replay parity is verified directly in Tier 3 (`tests/unit/test_rotary_load_restart.py`).

### 6.4 D148 Static-Absence Proof

| File | FR-88 Change | D148 Impact on Non-Session & Offline Worlds |
| --- | --- | --- |
| `src/cells/execution/live_session.py` | Extend `LiveMotorSession` with `live_ports`, `set_port_positions`, `set_controls`, `map_port_positions`, `field_readout`, `sample_field_at`, `extents_readout`, `propulsion_readout`, `GrandResistanceCoupling`, `PropulsionMobilityCoupling`, `export_continuum_trajectories`, and snapshot integration | **Exact 0-diff:** Never imported by `runner.py`, `windows.py`, `batch.py`, `vector_windows.py`, `models/*`, `operators/*`, `kinds/*`, `definitions/*`, or `records/io.py`. |
| `src/cells/operators/continuum_field_exchange.py` | Minimal `_evaluate_port_positions_m` XLA FMA barrier (`jax.lax.optimization_barrier` on `t_k` and `dt_rel` when `xp is not np`) at `apply_event`, `apply_event_overlapping`, and `apply_event_buffered` | **Exact 0-diff on all non-FR-84 worlds** (`v3_no_rotors`, `v3_static_rotors`, `v3_fr85_scheduled_rotors`); exact IEEE-754 parity on all FR-84 Phase 1 / 2a / 2b worlds (eliminating latent XLA CPU FMA drift on non-dyadic `dt` anchors). |
| All other `src/cells/**` files | **0 lines touched** | **Guaranteed exact 0-diff `jax.make_jaxpr`, `to_dict()`, `fingerprint`, `STATE_TYPE`, `LAYOUT_TYPE`, `CONTROL_TYPE`, and `crossrev`.** |

---

## 7. Exhaustive Named Fail-Closed Refusals & Quantitative Independent Acceptance Criteria

### 7.1 Exhaustive Named Fail-Closed Refusals (Additions to FR-87 §5.2)

Every existing FR-87 refusal (`live_session_unsupported_model`, `live_session_no_rotors`, `live_session_cpu_only`, `live_session_projective_refused`, `live_session_rk4_refused`, `live_session_energy_check_refused`, `live_session_fine_windows_refused`, `live_session_future_rotor_schedule`, `live_session_capability_unavailable`, `live_session_capability_not_enabled`, `live_session_empty_control_update`, `live_session_invalid_control`, `live_session_control_domain_invalid`, `live_session_invalid_time`, `live_session_near_miss_time`, `live_session_off_grid_fixed_dt_operator`, `live_session_max_steps_exceeded`, `live_session_closed`) is preserved unchanged. FR-88 adds:

| Named Refusal Prefix | Trigger Condition | Exception | State Guarantee |
| --- | --- | --- | --- |
| `live_session_future_port_trajectory` | `live_ports=True` passed on a spec declaring `continuum_field_trajectories` waypoints strictly after `start_time` | `ConfigError` | Fails at `__init__` |
| `live_session_initial_port_position_immutable` | `set_port_positions` (or `set_controls(port_positions=...)`) called at `self.step_index == 0` (`t == 0.0`) | `ConfigError` | Unchanged |
| `live_session_mid_exchange_port_update` | `set_port_positions` (or `set_controls(port_positions=...)`) called when `self.step_index % K_exch != 0` | `ConfigError` | Unchanged |
| `live_session_invalid_port_position` | Unknown `port_id`; empty mapping; wrong `[P, 3]` shape; non-3-vector; bool/complex/string/NaN/Inf coordinate; non-finite Law A\* `sigma_p` | `ConfigError` | Atomic rollback |
| `live_session_port_out_of_bounds` | Under `"strict"` rule (default), any coordinate lies outside `[low_m[d] + margin_d, high_m[d] - margin_d]` | `ConfigError` | Atomic rollback |
| `live_session_boundary_rule_mismatch` | Unknown `boundary_mode` or axis rule; `"periodic"` on a non-periodic PDE axis; `"reflect"`/`"clamp"` on a `periodic` PDE axis; `wall_margin_m[d] < 0`, nonzero `wall_margin_m[d]` on a periodic axis, or `2 * wall_margin_m[d] >= high_m[d] - low_m[d]` | `ConfigError` | Atomic rollback |
| `live_session_overlapping_ports_disjoint_mode` | In Phase 1 `overlap_mode == "disjoint_only"`, candidate live port positions produce overlapping active stencils (`cg.footprints_overlap == True`) | `ConfigError` | Atomic rollback |
| `live_session_invalid_propulsion` | Non-mapping `propulsion`; non-string/empty `body_id`; empty/unknown/duplicate `rotor_ids`; wrong matrix shape; bool/complex/NaN/Inf entry; asymmetric or non-SPD `GrandResistanceCoupling` ($\lambda_{\min}(\hat{\mathcal{R}}) \le 10^{-12}$ or Cholesky failure); `GrandResistanceCoupling` failing to match a complete supported physical rotor-load block (partial coupled subset, mixed coupled/uncoupled, or multi-rotor uncoupled set); unknown `coupling_id` or `coupling_id` rotor-set mismatch | `ConfigError` | Atomic rollback |
| `live_session_propulsion_resistance_mismatch` | `GrandResistanceCoupling`'s equilibrated Schur complement $10^{21} R_{\text{phys}}^{\text{eff}}$ disagrees with active/candidate physical resistance in `Cells` beyond `tolerance_rtol` (enforced across `__init__`, `load_snapshot`, `set_propulsion_couplings`, `set_controls`, AND inherited `set_rotor_controls` when changing `coupling_resistance` or `drag`) | `ConfigError` | Atomic rollback |
| `live_session_invalid_orientation` | Orientation matrix $Q$ in `propulsion_readout(orientations=...)` is not `(3, 3)` finite real, or violates $\|Q^T Q - I\|_\infty \le 10^{-10}$ or $|\det Q - 1| \le 10^{-10}$ | `ConfigError` | Read-only |
| `live_session_no_continuum_field` | Calling `field_readout()`, `sample_field_at()`, `map_port_positions()`, or `export_continuum_trajectories()` on a session without `continuum_field_exchange@1` | `ConfigError` | Read-only |
| Runtime domain / Phase 2b envelope breach | `liquid_junction_envelope`, `buffered_voxel_closure`, `volume_partition_invariant`, `non_positive_inventory`, or ledger failure inside `advance_to` | `NumericalError` | Full segment-atomic rollback |

### 7.2 Quantitative Independent Acceptance Criteria & Cold D224 Test Budget Plan

Honoring **D224** (**zero new test files**; keep every Tier 2 file well below the `140 s` single-core cold cap) and **D430/D454** (independent references + planted faults):

#### Part A — Host Unit, Math, Refusal, Export & D148 Checks (`tests/unit/test_cycle_kind.py`, Tier 2, `+1` ID, `< 5 s` cold, zero JAX compiles)
1. **Boundary mapper exactness:** Periodic half-open `[low, high)` wrapping (including `-1e-20`, exact `high_m`, and multi-period wraps with unwrapped conservation $\le 2\times 10^{-15}\max(L, |x|)$), cancellation-free wall-distance reflection (including `-1e-20` past low wall, $+10^{-20}$ past high wall, single and double bounces, nonzero `wall_margin_m`, and velocity sign flips), `"clamp"`, and `"strict"` refusal.
2. **Grand-resistance equilibration, complete-block enforcement, propulsion math & circular-arc pose refinement:** $(6+G) \times (6+G)$ SI grand resistance spanning $10^{14}$ diagonal scale ratio reproduces exact force-free/torque-free residual $\le 10^{-14}$, exact dissipation identity $|[\mathbf{U};\boldsymbol{\omega}]^T\mathcal{R}[\mathbf{U};\boldsymbol{\omega}] - \boldsymbol{\omega}^T R_{\text{phys}}^{\text{eff}}\boldsymbol{\omega}| / P \le 10^{-14}$; `GrandResistanceCoupling` refuses partial coupled subsets and unmatched multi-rotor uncoupled sets (`live_session_invalid_propulsion`), and enforces Schur-complement consistency across BOTH `set_controls` AND inherited `set_rotor_controls` (`coupling_resistance` and `drag`), while `PropulsionMobilityCoupling` acts as a kinematic-only map without resistance cross-checking; constant-turning circular-arc test demonstrates `body_frame_integrated_displacement_m != lab_chord` when turning and verifies 2nd-order outer-caller $SE(3)$ pose integration convergence against the analytical circular arc.
3. **Prescribed-prefix preservation & hold-waypoint export parity (Adviser Amendment 1):** Verify `export_continuum_trajectories()` preserves original prescribed prefix waypoints cleanly (`K_exch = 4`, `(step 0, x=0) -> (step 8, x=1)` loaded at `step 9`, appending live updates afterward, keeping `step 4` at `x = 0.5` verbatim—never rewritten to a step-4 hold at `x = 0`) and reproduces exact 0-ULP `apply_event` positions across prescribed prefixes, multi-interval holds, boundary overrides, periodic wrap jumps, and wall contacts.
4. **Exact neutral `sample_field_at` arithmetic parity:** Verify `sample_field_at()` matches `continuum_field_exchange.py:1756-1765` (`compute_overlap_partitions` + `sample_ports_partitioned` / `n_in / (sigma_p * V_vox)`) to 0 ULP on overlapping Phase 2a footprints (`sigma_p < 1`).
5. **All 11 new named fail-closed refusals + strong exception guarantee:** Combined `set_controls(directions=valid, port_positions=OOB)` and `set_controls(coupling_resistance=non_SPD, port_positions=valid)` leave BOTH rotor, port, and propulsion state/history bit-for-bit unchanged; `live_ports="auto"` backwards compatibility on prescribed-trajectory specs.
6. **D148 static-absence:** Existing offline `@3`, FR-84 Phase 1/2a, and FR-85 worlds keep exact `0`-diff `jax.make_jaxpr`.

#### Part B — Compiled End-to-End Closed-Loop Parity, Restart, Prescribed-Prefix Continuation, Zero-Recompile, Multi-Cell Phase 2a & Planted Faults (`tests/unit/test_rotary_load_restart.py`, Tier 3, `+2` IDs, zero new test files)
1. **Closed-Loop Multi-Cell Moving-Port + Coupled-Rotor World (Phase 2a neutral overlapping `N >= 2`, `row_checks="device"`):**
   - $N = 2$ (with `closure.gauge_references` / overlapping Law A\* footprints `trilinear`, reflecting axial $x$ + periodic transverse $y, z$) moving cells carrying coupled SPD `ion_rotary_serial@1` motors (`GrandResistanceCoupling`), rapid proton buffers, passive intracellular reactions (`local_species_reactions@1`), and `cells.heat.trapezoid_nonnegative@1` (`K_exch = 2`).
   - Run an autonomous closed-loop feedback controller for `>= 20` exchange intervals (with periodic transverse wraps, axial wall reflections, overlapping port collisions $W_{\mathbf{v}} > 1$, mid-interval on-grid rotor switches, and coupled resistance/direction switches with atomic `propulsion` updates).
   - **Acceptance:**
     - **Compile-once proof:** Instrument `runner._compiled_window_rollout.lower` and `row_checks._compiled_window_checks.lower` call counts alongside `session.compile_count` and `session.row_checks_compile_count`: all four **`== 1`**.
     - **0-ULP offline replay parity:** `replay_spec = session.export_replay_spec(exact_grid=True)` run on `windows.run_windowed(replay_spec, policy=session.policy)` matches live final `state` to **0 ULP (`same_state`)** across every state leaf (`field_amount_fmol`, `cycle_count`, `reaction_extent_fmol`, `rotor_angle_rad`, `field_debited_fmol`, `field_last_interval_slot_debit_fmol`, and all heat/work accumulators).
     - **4-arm split-checkpoint parity (`write_snapshot` / `load_snapshot`):** Save at exchange boundary (both pre-update and post-update) and at a mid-exchange on-grid step; reload (re-attaching `propulsion=...`) and continue to `end_time`; every arm matches the uninterrupted live run and offline replay to **0 ULP**.
     - **Readout consistency & 6-check raw-voxel audit:** `sample_field_at()` at $t_m$ matches `advance_to(t_{m+1}).field_readout.sampled_concentration_mM` to **0 ULP** on neutral Phase 2a overlapping grids; `sum_k field_last_interval_slot_debit_fmol == field_last_interval_uptake_fmol` to `<= 8 eps`; `extents.delta_cycle_extent_fmol`, `extents.delta_reaction_extent_fmol`, and `extents.delta_field_uptake_fmol` match exact state diffs to `0 ULP`; `propulsion.body_frame_integrated_displacement_m == M_v @ delta_rotor_angle_rad` to `<= 1e-14`; all `17` device checks pass (`host_decided["failed"] == 0`), all conservation ledgers (`material`, `charge`, `energy`, `rotor_energy`, `rotor_turns`, `field_material`, `field_debit_sync`, `field_grid_energy`) closed within tolerance.
2. **Prescribed-Prefix-to-Live Continuation Regression (`K_exch = 4`, `step 0 -> x = 0`, `step 8 -> x = 1`, snapshot at `step 9`, live suffix) + Curved-Arc Pose Integration + Planted Faults (P1–P6):**
   - **Mandatory Adviser Amendment 1 compiled regression:** Run prescribed piecewise-linear trajectory (`K_exch = 4`, `step 0` at `x = 0`, `step 8` at `x = 1`) to `step 9`, save snapshot, reload into `LiveMotorSession.load_snapshot(...)`, append live port position updates at `step 12` and `step 20`, assert `step 4` retains `x = 0.5` (never rewritten to a step-4 hold at `x = 0`), and verify `export_replay_spec()` reproduces BOTH prescribed prefix AND live suffix to **0 ULP (`same_state`)** on `windows.run_windowed`!
   - **Planted Faults (Independent Acceptance Witnesses):**
     - **P1 (Stale hold-waypoint omission):** Drop an intermediate hold waypoint from an exported trajectory spanning a 2-interval stationary hold $\implies$ offline replay diverges decisively from live state (`field_sampled_concentration_mM` and `cycle_count` mismatch $\gg 10^{-4}$).
     - **P2 (Mid-exchange port update):** Call `set_port_positions` at `step_index % K_exch != 0` $\implies$ caught fail-closed (`live_session_mid_exchange_port_update`), zero state corruption.
     - **P3 (Mismatched `GrandResistanceCoupling` vs `coupling_resistance` on both `set_controls` and `set_rotor_controls`):** Perturb one off-diagonal entry by `1%` or mutate `coupling_resistance`/`drag` via `set_rotor_controls` without updating `GrandResistanceCoupling` $\implies$ caught fail-closed (`live_session_propulsion_resistance_mismatch`).
     - **P4 (Topological boundary mismatch):** Request `"periodic"` on a `neumann` axial wall or `"reflect"` on a `periodic` transverse wall $\implies$ caught fail-closed (`live_session_boundary_rule_mismatch`).
     - **P5 (Disjoint-mode overlap):** Move two Phase 1 `disjoint_only` ports onto overlapping voxels $\implies$ caught fail-closed at `set_port_positions` (`live_session_overlapping_ports_disjoint_mode`), leaving session state untouched.
     - **P6 (Unwrapped-position silent drift trap):** Pass an out-of-box coordinate under default `boundary_mode="strict"` $\implies$ caught fail-closed (`live_session_port_out_of_bounds`), proving zero silent clamping or wrapping.
