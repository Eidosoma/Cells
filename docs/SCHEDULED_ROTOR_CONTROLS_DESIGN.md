# Piecewise-Constant Scheduled Rotor Direction, Scalar Drag, and Coupled SPD Viscous Resistance (FR-85): Design Note

Date: 2026-12-08 (UTC)
Status: **Landed on `main` (`c2ebd3258`, D490; 2026-12-08)**
Models covered: `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with `cells.kind.transporter@1` (CPU execution).

---

## 1. Purpose and Generality (D144)

The overdamped rotary-load layer (`FR-61`, `FR-62`, `FR-72`, `FR-78`, `FR-81`) currently treats each rotor's motor-to-shaft rotational sense as fixed (`+1`), each uncoupled rotor's scalar viscous drag $\gamma_i$ as time-invariant, and each coupled group's reciprocal SPD resistance matrix $R_g$ as time-invariant. Time-varying mechanical controls are limited to external shaft torque $\tau_{x,i}(t)$ and shaft locking $\ell_i(t) \in \{0, 1\}$.

Many general biophysical and mechanochemical rotary assemblies require piecewise-constant time modulation of:
1. **Shaft gear / rotational sense** $\gamma_i(t) \in \{+1, -1\}$: a motor switches its physical shaft rotation sense while continuing to drive its ion-coupled cycle down the electrochemical gradient (distinct from applying opposing external torque to back-drive the cycle).
2. **Uncoupled scalar viscous drag** $\eta_i(t) > 0$: step changes in medium viscosity or load drag on an individual shaft.
3. **Coupled reciprocal SPD viscous resistance** $R_g(t) \succ 0$: step changes in medium viscosity or hydrodynamic/rigid-body resistance coupling across a multi-shaft assembly.

All three mechanisms are general overdamped rotary mechanics and nonequilibrium thermodynamics. Zero organism-specific, study-specific, or geometry-specific names or parameters appear in `src/cells`.

---

## 2. Schema and Separation of Model vs Experiment

Consistent with Cells' architecture (`model` = static structure + initial state; `experiment` = piecewise-constant time schedules), all three features are strictly **opt-in experiment-level schedules** on `cells.kind.transporter@1`. Existing static rotor definitions require zero model changes and keep identical `to_dict()` representations and fingerprints.

### 2.1 Scheduled Shaft Gear / Sense (`direction` in `experiment["rotor_controls"]`)

Optional key `"direction"` on an entry in `experiment["rotor_controls"]` (alongside optional `"torque"`, `"lock"`, and `"drag"`):

```json
{
  "rotor_id": "r0",
  "direction": [
    {"time": 0.0, "direction": 1},
    {"time": 0.008, "direction": -1},
    {"time": 0.016, "direction": 1}
  ]
}
```

- Non-empty list of `{"time": t, "direction": d}` entries.
- Times follow `kind_registry.Schedule`: finite, starting at `0.0`, strictly increasing, and `<= end_time`.
- `direction` is a strict Python integer in `{+1, -1}` (`type(d) is int and d in (-1, 1)`): booleans, floats (`1.0`, `-1.0`), `0`, `2`, strings, and `None` are refused with `ConfigError`.
- Default when omitted on a rotor: `+1`.
- **Free rotors (`turned_by` omitted):** scheduling `"direction"` on a free rotor is refused fail-closed with `ConfigError`, because a free rotor has no ion-driven motor gear transmission (its rotation is already directly determined by signed external torque $\omega = \tau_x / \eta$).

### 2.2 Scheduled Scalar Viscous Drag (`drag` in `experiment["rotor_controls"]`)

Optional key `"drag"` on an uncoupled rotor's entry in `experiment["rotor_controls"]`:

```json
{
  "rotor_id": "r0",
  "drag": [
    {"time": 0.0, "drag": 0.15},
    {"time": 0.008, "drag": 0.30},
    {"time": 0.016, "drag": 0.15}
  ]
}
```

- Non-empty list of `{"time": t, "drag": val}` entries; times finite, starting at `0.0`, strictly increasing, and `<= end_time`.
- Each `drag` value is a positive finite number (`> 0`, refusing `<= 0`, NaN, Inf, bool, string) in the rotor's declared `drag.per` convention (`"rad_per_s"` or `"Hz"`), converted once per change record to `pN·nm·s/rad` via `overdamped_rotor.drag_per_rad(val, r.drag_per)`.
- Stored in `kind_registry.Schedule` in declared units so `to_dict()` / `parse_spec()` round-trips without $2\pi$ drift.
- **Coupled rotors:** scheduling `"drag"` on any rotor belonging to a `model.transporters.rotor_couplings` group is refused fail-closed with `ConfigError`, directing the caller to `experiment["rotor_coupling_controls"]` so diagonal and off-diagonal SPD resistance entries remain jointly consistent.
- When another uncoupled rotor in the same world omits `"drag"`, it keeps its static declared `r.gamma` throughout.

### 2.3 Scheduled Coupled SPD Viscous Resistance (`experiment["rotor_coupling_controls"]`)

Opt-in experiment-level key `"rotor_coupling_controls"` owned by `cells.kind.transporter@1` (`TRANSPORTER.experiment_keys = ("transporter_controls", "rotor_controls", "rotor_coupling_controls")`):

```json
"rotor_coupling_controls": [
  {
    "coupling_id": "coupled_5",
    "resistance": [
      {"time": 0.0, "matrix": [[...]]},
      {"time": 0.008, "matrix": [[...]]}
    ]
  }
]
```

- Non-empty list of coupling control entries. Each entry declares `"coupling_id"`, `"resistance"`, and optional `"per"` (which, when supplied, must be in `("rad_per_s", "Hz")` and match the coupling group's declared `resistance.per`; omitted inherits `coupling.resistance_per`).
- Each `"resistance"` list is non-empty, with entries `{"time": t, "matrix": [[...]]}`, finite times starting at `0.0`, strictly increasing, and `<= end_time`.
- Every scheduled matrix is validated at parse time using the shared SPD validator:
  - exact $G \times G$ shape for the coupling group of size $G$, all entries signed finite numbers (booleans/strings/NaN/Inf refused);
  - converted via `overdamped_rotor.drag_per_rad(..., per)` to `pN·nm·s/rad`;
  - strictly symmetric within `1e-12 * max(1.0, |R_ii|, |R_jj|)`, then symmetrized via $\frac{1}{2}(R + R^T)$;
  - strictly positive definite via Cholesky factorization $R = L L^T$ with finite entries and every pivot $L_{ii} > 0$.
- Stored in `kind_registry.Schedule` as $G(G+1)/2$ upper-triangular scalar series `f"{coupling_id}.resistance[{i},{j}]"` ($0 \le i \le j < G$) in declared units, preserving every declared breakpoint time in `Schedule.times` (joining `EventGrid` step boundaries), snapshotting every matrix entry into `KindChange.kinds` for `branch_checkpoint` past-immutability checks, and round-tripping through `schedule_to_dict()` / `parse_spec()`.
- Refused fail-closed with `ConfigError`: declaring `rotor_coupling_controls` without `model.transporters` or without `model.transporters.rotor_couplings`, empty list, unknown or duplicate `coupling_id`, mismatched `per`, empty `resistance` list, malformed breakpoint entry, non-increasing or missing `t=0` times, wrong matrix dimensions, asymmetric or non-SPD matrix.

---

## 3. Exact Mechanics, Thermodynamics, and Ledgers

### 3.1 Orthogonal-Involution Coordinate Transformation (`overdamped_rotor.motor_frame_load`)

Over each integration step $[t_k, t_{k+1}]$, the step-start held controls $(\Gamma(t_k), R_{\text{phys}}(t_k), \boldsymbol{\tau}^{\text{phys}}_{\text{ext}}(t_k), \boldsymbol{\ell}(t_k))$ are constant across every IMEX stage, both `cells.heat.trapezoid_nonnegative@1` endpoints, and both FR-50 one-way record endpoints. Breakpoints join the `EventGrid` step boundaries, guaranteeing **zero edge impulse** at every switch.

Let $\gamma_i \in \{+1, -1\}$ be turned shaft $i$'s held gear/sense (with $\gamma_i \equiv +1$ on free rotors), and $\Gamma = \operatorname{diag}(\gamma_0, \dots, \gamma_{W-1})$. Then $\Gamma^T = \Gamma$ and $\Gamma^2 = I$.

- **Motor coordinates:** Positive net cycle flux $J^{\text{motor}}_i > 0$ moves ions in the population's declared forward (N $\to$ P) direction down their electrochemical gradient. Motor angular velocity is $\omega^{\text{motor}}_i = \Theta_i j^{\text{motor}}_i$ where $j^{\text{motor}}_i = s_i J^{\text{motor}}_i$ ($s_i = N_{\text{PER\_FMOL}} / N_{r,i}$).
- **Physical shaft velocity and angle:**
  $$\boldsymbol{\omega}^{\text{phys}} = \Gamma \boldsymbol{\omega}^{\text{motor}}, \qquad \frac{d\theta^{\text{phys}}_i}{dt} = \omega^{\text{phys}}_i = \gamma_i \Theta_i j^{\text{motor}}_i.$$
- **Exact torque balance transformation:** Physical overdamped torque balance
  $$\boldsymbol{\tau}^{\text{phys}}_{\text{motor}} + \boldsymbol{\tau}^{\text{phys}}_{\text{ext}} = R_{\text{phys}} \boldsymbol{\omega}^{\text{phys}}$$
  left-multiplied by $\Gamma$ with $\boldsymbol{\omega}^{\text{phys}} = \Gamma \boldsymbol{\omega}^{\text{motor}}$ yields identically:
  $$\underbrace{\Gamma \boldsymbol{\tau}^{\text{phys}}_{\text{motor}}}_{\boldsymbol{\tau}^{\text{motor}}_{\text{motor}}} + \underbrace{\Gamma \boldsymbol{\tau}^{\text{phys}}_{\text{ext}}}_{\boldsymbol{\tau}^{\text{motor}}_{\text{ext}}} = \underbrace{(\Gamma R_{\text{phys}} \Gamma)}_{R_{\text{motor}}} \boldsymbol{\omega}^{\text{motor}}.$$
  Because $\Gamma$ is an orthogonal involution:
  1. $R_{\text{motor}} = \Gamma R_{\text{phys}} \Gamma$ is **strictly symmetric positive definite** whenever $R_{\text{phys}} \succ 0$ (identical eigenvalues).
  2. For an uncoupled scalar rotor, $R_{\text{motor}, i} = \gamma_i^2 \eta_i = \eta_i$ is invariant, and $w_{0,i} = -\Theta_i \gamma_i \tau^{\text{phys}}_{\text{ext}, i} / (k_B T)$.
  3. On a coupled group mixing turned and free rotors ($\gamma_f = +1$ on free rotors), `overdamped_rotor.schur_free_elimination(R_motor, tau_ext_motor, turned_run_w, free_run_w)` eliminates free shafts identically in physical coordinates and produces the exact strictly-SPD effective motor resistance $\tilde{R}_{\text{motor}}$ for `overdamped_rotor.solve_coupled` and `overdamped_rotor.coupled_derivative_operator`.
  4. Strict local detailed balance $J^+_i / J^-_i = e^{-(x_i + w_i)}$ holds unconditionally at every stage for both `monomial` and `serial_loaded` motor laws.
  5. Exact implicit coupled sensitivities `d_j_d_psi`, `cross_d_psi`, `d_j_d_ln_c`, and `_coupled_cross_material` follow automatically from `op_a = (I + D R_tilde_motor)^(-1)` without any sign hacks on ion fluxes.

### 3.2 Exact Work, Nonnegative Viscous Dissipation, and Readouts

Let $R_{\text{phys}} = L_{\text{phys}} L_{\text{phys}}^T$ be the lower-triangular Cholesky factorization of $R_{\text{phys}}$ (precomputed once per change record on host when $R_{\text{phys}}$ is scheduled, stored transposed as $C_{\text{phys}} = L_{\text{phys}}^T$).

- **Motor mechanical power:**
  $$P_{\text{pop}, i} = 10^{-3} R T\, J^{\text{motor}}_i w_i = 10^{-9} N_{r,i}\,\tau^{\text{motor}}_{\text{motor}, i}\,\omega^{\text{motor}}_i = 10^{-9} N_{r,i}\,\tau^{\text{phys}}_{\text{motor}, i}\,\omega^{\text{phys}}_i.$$
- **External agent power:**
  $$P_{\text{ext}, i} = 10^{-9} N_{r,i}\,\tau^{\text{phys}}_{\text{ext}, i}\,\omega^{\text{phys}}_i \quad (\equiv 0\text{ identically when }\tau^{\text{phys}}_{\text{ext}, i} = 0).$$
- **Cholesky-mode viscous dissipation (strictly $\ge 0$ per shaft):**
  $$\boldsymbol{z} = L_{\text{phys}}^T \boldsymbol{\omega}^{\text{phys}}, \qquad q_{\text{drag}, i} = 10^{-9} N_{r,i}\, z_i^2 \ge 0.$$
  Because $\|L_{\text{phys}}^T \boldsymbol{\omega}^{\text{phys}}\|_2^2 = (\boldsymbol{\omega}^{\text{phys}})^T R_{\text{phys}} \boldsymbol{\omega}^{\text{phys}} = (\boldsymbol{\omega}^{\text{motor}})^T R_{\text{motor}} \boldsymbol{\omega}^{\text{motor}}$, summing over every coupled group $g$ closes
  $$\sum_{i \in g} (P_{\text{pop}, i} + P_{\text{ext}, i} - q_{\text{drag}, i}) = 0$$
  to machine precision (+ `SOLVE_SHARE`) at every stage, under both default IMEX tableaux and `cells.heat.trapezoid_nonnegative@1` (FR-72), across every gear switch and resistance switch.
  - **Reporting and interpretation boundary (group-total viscous heat):** Because $R_{\text{phys}} = L_{\text{phys}} L_{\text{phys}}^T$ is an ordering-dependent algebraic factorization of the coupled quadratic form $(\boldsymbol{\omega}^{\text{phys}})^T R_{\text{phys}} \boldsymbol{\omega}^{\text{phys}}$, individual entries $q_{\text{drag}, i}$ within a coupled group are nonnegative Cholesky-mode allocations and must **not** be presented as uniquely localized viscous heat production at each individual shaft. Report group-total viscous dissipation $\sum_{i \in g} Q_{\text{drag}, i}$ for coupled groups; per-shaft mechanical work ($W_{\text{pop}, i}$, $W_{\text{ext}, i}$) and physical speed ($\omega^{\text{phys}}_i$) remain individually defined per shaft.
- **Readouts:**
  - `rotor_speed_rad_s`: physical shaft velocity $\omega^{\text{phys}}_i = \gamma_i \omega^{\text{motor}}_i$ (signed with $\gamma_i$).
  - `rotor_population_torque_pN_nm`: physical motor shaft torque $\tau^{\text{phys}}_{\text{motor}, i} = (R_{\text{phys}}\boldsymbol{\omega}^{\text{phys}})_i - \tau^{\text{phys}}_{\text{ext}, i} = \gamma_i \tau^{\text{motor}}_{\text{motor}, i}$ ($0$ for free or locked rotors), satisfying $\tau^{\text{phys}}_{\text{motor}, i} \omega^{\text{phys}}_i = \dot{W}_{\text{pop}, i} / (10^{-9} N_{r,i})$.

### 3.3 Geared Turns Ledger (`rotor_turns`)

- **Static-direction worlds ($\gamma_i \equiv +1$, no `direction` scheduled):** unchanged (`rotor_turns = rotor_angle_rad - angle * cycles`, zero new state fields, exact D148 static absence).
- **Scheduled-direction worlds:** opt-in cumulative state field `rotor_geared_turn_rad` `(cycle_rotor,)` (unit `rad`, `record_kind="cumulative"`, `PartitionRole("history")`, initialized to `0.0`). At each step end in `book`, where `control.rotor_direction` is strictly constant over $[t_k, t_{k+1}]$, `rotor_geared_turn_rad` increments by
  $$\Delta \vartheta_i = \gamma_i(t_k)\,\Theta_i s_i\,\big(\Delta t\,\text{applied}(\text{"cycle\_count"})_{m_i, p_i}\big),$$
  matching the exact tableau-booked cycle increment with zero cancellation. The `rotor_turns` ledger checks
  $$\theta^{\text{phys}}_i - \vartheta_i = 0$$
  within rounding (`2.5 * eps * steps * rotor_angle_scale_rad`) + `angle * SOLVE_SHARE * turnover` on both host and `row_checks="device"`, while cumulative `cycle_count` remains strictly continuous and checked against species and charge balances.

---

## 4. Static-Absence Architecture (D148) and Fail-Closed Boundaries

### 4.1 Exact D148 Static-Absence

To preserve exact `0`-diff `jax.make_jaxpr` on all rotorless, uncoupled static-rotor, and FR-78 static coupled-rotor worlds without adding user-facing keys to `model`:
1. `RotorDeclaration` carries three internal boolean capability flags `(scheduled_direction, scheduled_drag, scheduled_resistance)`, all `False` by default and never written by `to_dict(declaration)`.
2. In `surface_pump_v3_spec.parse` (shared by `pump_composite_spec.parse` and all `@3` families), immediately after `_kind_schedules` parses `experiment.kinds`, `declaration.with_schedule(schedule)` sets those booleans strictly from whether the parsed `Schedule` contains any `.direction`, `.drag`, or `.resistance[...]` series. When none are present, `with_schedule` returns `self` unchanged.
3. When all three flags are `False`, `transporter.structure_entry(declaration)` returns the exact existing `RotorEntry` / `CoupledRotorEntry` / `OneWayEntry`, so `declared_fields`, `State`, `Layout`, `Control`, `InnerStructure`, `batch_signature`, and every compiled program are bit-for-bit unchanged.
4. When any flag is `True`, `structure_entry` wraps the rotor entry in `ScheduledRotorEntry(entry, direction, drag, resistance)`:
   - `direction=True`: adds state field `rotor_geared_turn_rad` `(W,)` and control field `rotor_direction` `(W,)`.
   - `coupled and (resistance or drag)`: adds control fields `rotor_resistance_matrix_ctrl` `(V, W)` and `rotor_resistance_chol_ctrl` `(V, W)` (handling scheduled coupled matrices and any mixed uncoupled sibling's scheduled scalar drag jointly in the block-diagonal resistance matrix).
   - `not coupled and drag`: adds control field `rotor_drag_gamma` `(W,)`.
5. `structured_batch_signature(model)` and `structure_key` incorporate `ScheduledRotorEntry`, guaranteeing incompatible worlds never share compiled programs or vector batches.

### 4.2 Fail-Closed Boundaries

- **Backend and coarse-stepping:** scheduled rotor direction, drag, and coupled resistance controls are CPU-only (`backend == "cpu"`) and refused beside `execution.projective` (matching FR-78).
- **Device control domain (`control_domain`):** verifies `rotor_direction` $\in \{+1, -1\}$ (and $+1$ on free rotors), `rotor_drag_gamma` finite and positive on free/scheduled rotors (nonnegative on unscheduled zero-drag turned rotors), and `rotor_resistance_matrix_ctrl` / `rotor_resistance_chol_ctrl` finite, symmetric, block-diagonal within `rotor_group_matrix`, positive Cholesky pivots, and satisfying $\|C^T C - R\| \le 10^{-10} \max(1, |R|)$.
- **Composition:** compatible with `ARS(2,2,2)`, `N2` implicit conductances, `IMEX Euler`, `cells.heat.trapezoid_nonnegative@1` (FR-72), FR-50 one-way records, `row_checks="device"`, checkpoint restart (at switch edges and mid-interval), `branch_checkpoint` (when the scheduled control family is declared from `t=0`), FR-71 proton buffers + passive closed reactions, and FR-81 `cells.operator.scheduled_bath_composition@1` + `cells.operator.liquid_routing@1`. Batch execution and `vector_windows` remain fail-closed for all rotor worlds (FR-61/FR-62, D327), while `structured_batch_signature` and `structure_key` separate static vs scheduled rotor structures.

---

## 5. Verification Plan

1. **Host unit, exact-balance, refusal, and D148 checks (`tests/unit/test_cycle_kind.py`):**
   - 5-shaft coupled SPD `cells.cycle.ion_rotary_serial@1` under scheduled direction reversal `[+1]*5 -> [-1,+1,+1,+1,+1] -> [+1]*5` with state-dependent SPD resistance and zero external torque: verify inward motor flux stays positive, shaft 0 reverses physical speed, neighbor speeds shift reciprocally, `rotor_speed_rad_s` and `rotor_population_torque_pN_nm` signs match $\tau^{\text{phys}}_{\text{motor}, i} \omega^{\text{phys}}_i = \dot{W}_{\text{pop}, i} / (10^{-9} N_r)$, exact finite-difference parity of coupled `dJ/dV` and `dJ/d ln c` under `direction = -1` and changed `R_phys`, `W_pop + W_ext == Q_drag` to `< 1e-12` relative, strictly non-negative per-shaft drag heat, closed `rotor_energy` & `rotor_turns` under FR-72 trapezoid.
   - Independent scheduled coupled SPD resistance (`nominal -> 2x full SPD -> nominal`, fixed direction `+1`, zero external torque) and mixed coupled + uncoupled sibling scheduled drag.
   - Uncoupled scheduled scalar `drag` (`rad_per_s` and `Hz` round-trip) and uncoupled scheduled `direction` on both `cells.cycle.ion_rotary_step@1` and `cells.cycle.ion_rotary_serial@1`, including nonzero physical external torque under `direction = -1` ($\tau^{\text{motor}}_{\text{ext}} = -\tau^{\text{phys}}_{\text{ext}}$ and $W_{\text{pop}} + W_{\text{ext}} = Q_{\text{drag}}$).
   - All fail-closed parse, definition, and `control_domain` refusals, `to_dict()` / `parse_spec()` round-trip parity, `B1` lifecycle axis checks, and D148 static-absence (`0`-diff `jax.make_jaxpr`).
2. **Compiled end-to-end verification (`tests/unit/test_rotary_load_restart.py`, Tier 3; keeping every Tier 2 file `< 140 s` cold on 1 core):**
   - 5-shaft coupled SPD `cells.cycle.ion_rotary_serial@1` on a finite buffered membrane (`FR-71`) + passive proton leak + passive closed reaction + `cells.heat.trapezoid_nonnegative@1` (`FR-72`) across 3 intervals (`0–8–16–24 ms`) with shaft-0 direction reversal and state-dependent SPD resistance (zero external torque), verifying zero edge impulse, inward proton transport in all 3 intervals, `motor_work == viscous_dissipation` (`< 1e-12` rel), `rotor_turns` & `rotor_energy` & `energy` ledgers, `dt/2` convergence, bitwise `row_checks="device"`, bitwise checkpoint restart at the `t = 8 ms` switch edge and mid-interval (`t = 12 ms`), and `branch_checkpoint`.
   - Independent scheduled coupled SPD resistance (`nominal -> 2x -> nominal`, fixed direction `+1`, zero external torque) + uncoupled scheduled `drag`/`direction` with nonzero external torque + `N2` implicit-conductance (`X2`) and `FR-81` `cells.operator.scheduled_bath_composition@1` / `cells.operator.liquid_routing@1` compatibility.
