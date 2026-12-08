# FR-83: Scheduled Buffered Held-Bath Thermodynamics

**Status:** Design & implementation note (D142)  
**Scope:** Exact chemical-equilibrium thermodynamics for `cells.operator.scheduled_bath_composition@1` acting on held baths (`node.reservoir == True`) held by `cells.kind.rapid_proton_buffer@1` (both version-1 monoprotic buffers and general multi-ligand / multi-binder `cells.binding.rapid_binding@1`) in `cells.model.resolved_pump_tissue@3` composites.

---

## 1. Motivation

FR-80 (`docs/BUFFERED_HELD_BATH_DESIGN.md`) admitted static buffered held baths by pricing reservoir supply at each held species' equilibrium free concentration $c_{s,\text{free}}$ via the envelope theorem of chemical equilibrium, while refusing `cells.operator.scheduled_bath_composition@1` targeting any buffered held bath fail-closed.

When a scheduled event at time $t_s$ changes the stored total composition $n_{\text{tot}}^{\text{old}} \to n_{\text{tot}}^{\text{new}}$ of a buffered held bath $b$ (for example, adding an electroneutral acid/base formula unit $\text{H}^+ + \text{M}^-$ to step bath free $\text{pH}$, adding a weak acid $\text{HA} = \{\text{H}: 1, \text{B}: 1\}$, or stepping an unbuffered neutral solute on a buffered bath):

1. The bath's internal binding equilibrium shifts from $c_{\text{free}}^{\text{old}}$ to $c_{\text{free}}^{\text{new}}$, changing both the ideal-solution free energy $F_{\text{ideal}}$ and the rapid-binding speciation free energy $S_c$.
2. Every post-switch membrane flux, passive route, channel, pump, instantaneous readout, observation, and reservoir-work step must see the live post-event equilibrium free concentrations $c_{\text{free}}^{\text{new}}$ (as well as the live total amounts $n_{\text{tot}}^{\text{new}}$).
3. The reservoir-work reconciliation terms $B$ and $K$ that bridge cumulative contemporaneous reservoir work $W_{\text{res}}(t)$ back to the declared $t=0$ chemical potential $\mu_0^{\text{free}}$ must use equilibrium **free** concentration ratios on buffered rows rather than total concentration ratios.

This note derives the exact thermodynamics of scheduled buffered held-bath events, documents the precomputed 53-bit host control design that preserves strict D148 static-absence on all unbuffered and static buffered worlds, specifies the fail-closed admission boundary and measured corners, and records independent verification numbers.

---

## 2. Exact Thermodynamics of Scheduled Switches on a Buffered Held Bath

Consider a held bath $b$ of fixed volume $V_b$, fixed temperature $T$, and fixed electrostatic potential $\phi_b$, governed by rapid chemical binding equilibrium (`cells.kind.rapid_proton_buffer@1` v1 or `cells.binding.rapid_binding@1`).

By the chemical-equilibrium envelope theorem (`docs/BUFFERED_HELD_BATH_DESIGN.md` §2), the equilibrium chemical free energy in `@3`'s standard-potential frame (which omits the linear baseline $\sum_r \mu_r^{\circ\prime} n_r$ on all stored species rows) decomposes as:
$$
F_{\text{eq}}(n_{\text{tot}}, V_b, T) = F_{\text{ideal}}(n_{\text{tot}}, V_b, T) + S_c(n_{\text{tot}}, V_b, T),
$$
whose exact total differential with respect to the conserved species totals $n_{\text{tot}}$ at fixed $(V_b, T)$ is:
$$
dF_{\text{eq}} = 10^{-3} RT \sum_r \ln c_{r,\text{free}}(n_{\text{tot}}, V_b)\, dn_{r,\text{tot}} \quad (\text{pJ}),
$$
where:
$$
c_{r,\text{free}} =
\begin{cases}
c_{L_i,\text{free}} & \text{if } r = L_i \text{ is a held ligand (in v1: free proton } h\text{)}, \\
c_{B_k,\text{base}} & \text{if } r = B_k \text{ is a held binder in } \texttt{cells.binding.rapid\_binding@1}, \\
n_r / V_b & \text{if } r \text{ is unheld at bath } b.
\end{cases}
$$

### 2.1 Bath Dose Free Energy ($\Delta F_{\text{dose}} = \Delta F_{\text{ideal}} + \Delta S_c$)

When a scheduled event at $t_s$ switches bath $b$ from $n_{\text{tot}}^{\text{old}}$ to $n_{\text{tot}}^{\text{new}}$ at fixed $(V_b, T)$, the reversible chemical free-energy change of the bath contents is state-function path-independent:
$$
\Delta F_{\text{dose}}(t_s)
= F_{\text{eq}}(n_{\text{tot}}^{\text{new}}, V_b, T) - F_{\text{eq}}(n_{\text{tot}}^{\text{old}}, V_b, T)
= \Delta F_{\text{ideal}}(n_{\text{tot}}^{\text{old}} \to n_{\text{tot}}^{\text{new}}) + \bigl(\Delta S_c^{\text{new}} - \Delta S_c^{\text{old}}\bigr),
$$
where $\Delta S_c(n) \equiv S_c(n, V_b, T) - S_c(n_0, V_b, T)$ is the cumulative speciation free-energy change relative to the declared $t=0$ state $n_0$.

Because $\Delta S_c(0) = 0$ and the per-event increments telescope across any sequence of switches $n_0 \to n_1 \to \dots \to n_m$:
$$
\sum_{j=1}^{m} \Delta F_{\text{dose}}(t_j)
= \Delta F_{\text{ideal}}(n_0 \to n_m) + \Delta S_c(n_m).
$$
Both the incremental accumulator `bath_dose_free_energy_pJ` (updated in `bath_schedule.apply_events`) and the endpoint ledger check `bath_dose_free_energy` (evaluated in `bath_schedule.own_ledgers`) include $\Delta S_c$ identically, so the `bath_dose_free_energy` ledger closes to machine precision.

#### Change-scale $\Delta S_c$ formulas (zero $O(V_b B)$ cancellation at large nominal $V_b$)

To retain full 53-bit accuracy even at large nominal bath volumes (e.g., $V_b = 10^9\text{ pL}$) and when binder totals change (e.g., weak-acid $\text{HA}$ titration), both closures evaluate $\Delta S_c(n_0 \to n)$ directly in change scale without subtracting two large $O(V_b)$ absolute free energies:

- **General `cells.binding.rapid_binding@1`:** uses `rapid_binding.booked_change_pJ` directly on the host equilibrium solutions $(u_0, u)$, which already evaluates $\Delta E_c - \Delta F_{\text{ideal}}$ in change scale with linear standard-potential baselines removed on every ligand and binder row.
- **Version-1 monoprotic `cells.kind.rapid_proton_buffer@1`:** `rapid_proton_buffer.speciation_change_pJ` (in `src/cells/laws/reactions/rapid_proton_buffer.py`, mirroring `rapid_binding.booked_change_pJ` so `src/cells/kinds/proton_buffer.py` obeys A7's summation rule) evaluates the exact Legendre identity in `@3`'s frame (omitting the linear standard-potential baseline on both the proton row and every buffer row):
  $$
  S_c^{\text{v1}}(H, B) = 10^{-3} RT \left[
    H \ln\!\left(\frac{h}{H / V_b}\right)
    + \sum_k B_k \ln\!\left(\frac{K_k}{h + K_k}\right)
    + H - h V_b
  \right],
  $$
  rewritten in cancellation-free change form for $(H_0, B_0, h_0) \to (H_1, B_1, h_1)$ using `log1p`, $\Delta H = H_1 - H_0$, $\Delta B_k = B_{k,1} - B_{k,0}$, and $\Delta(H - h V_b) = \sum_k \Delta(B_k \theta_k)$ (where $\theta_k = h / (h + K_k)$). Differentiating $F_{\text{ideal}} + S_c^{\text{v1}}$ verifies:
  $$
  \frac{\partial(F_{\text{ideal}} + S_c^{\text{v1}})}{\partial H} = 10^{-3} RT \ln h,
  \qquad
  \frac{\partial(F_{\text{ideal}} + S_c^{\text{v1}})}{\partial B_k} = 10^{-3} RT \ln\!\left(\frac{B_k}{V_b}\frac{K_k}{h + K_k}\right) = 10^{-3} RT \ln c_{B_k,\text{base}}.
  $$
  Thus v1 and monoprotic `cells.binding.rapid_binding@1` produce identical $\Delta S_c$ and $\Delta F_{\text{dose}}$ for both fixed-$B$ acid/base steps and changing-$B$ weak-acid titration, and match 64-point Gauss–Legendre reversible path integration $\int_0^1 \sum_r \mu_r^{\text{free}}(n(\lambda))\,dn_r$ to $\sim 10^{-16}$ relative even at $V_b = 10^9\text{ pL}$.

### 2.2 Live View Propagation

At each step, `bath_schedule.view` provides:
- `extracellular_amount_reference`: `state.bath_held_amount_fmol` at scheduled baths, `p.extracellular_amount_reference` elsewhere;
- `reservoir_free_concentration_mM` (when `bath_held_free_concentration_mM` is present on state): `state.bath_held_free_concentration_mM` on `(bath_scheduled & reservoir_free_mask)`, preserving `q.reservoir_free_concentration_mM` (or `p.reservoir_free_concentration_mM`) on unscheduled buffered baths and unbuffered rows.

Consequently:
- `surface_pump_v3.imex_step` reads the live post-event `view.reservoir_free_concentration_mM` when integrating contemporaneous `reservoir_work_pJ`, and passes the live `view` to `_stage_read`, so all membrane fluxes, passive routes, channels, pumps, and dissipation see $c_{\text{free}}^{\text{new}}$.
- `surface_pump_v3.readouts` and `proton_buffer.readouts` (`pH`, `free_proton_mM`, `free_ligand_mM`) read the live `view`, so instantaneous power balance and observations reflect every scheduled switch cleanly.
- `surface_tissue.balances`, `surface_pump_checks.tissue_balances`, and `surface_pump.ledger_magnitudes` continue to read the declared $t=0$ `p.reservoir_free_concentration_mM`, reconciled by `bath_schedule.reconciliation`.

### 2.3 Free-Concentration Reservoir-Work Reconciliation ($B$ and $K$)

Between switches, the step integrates contemporaneous reservoir work:
$$
W_{\text{res},b}(t) = 10^{-3} \int_0^t \sum_r \Bigl(RT \ln c_{r,\text{free},b}(\tau) + z_r F \phi_b\Bigr)\, dS_{r,b}(\tau).
$$
`surface_tissue.balances` and `surface_pump_checks.tissue_balances` form the declared-$t=0$ reference work $W_{\text{res},b}^{(0)}(t) = 10^{-3} \sum_r (RT \ln c_{r,\text{free},b}(0) + z_r F \phi_b)\, S_{r,b}(t)$. Integration by parts across piecewise-constant switch times $\{t_j\}$ gives the exact reconciliation identity:
$$
W_{\text{res},b}(t) - W_{\text{res},b}^{(0)}(t) = K_b(t),
$$
with:
$$
B_b(t_j^+) = B_b(t_j^-) + 10^{-3} RT \sum_r \ln\!\left(\frac{c_{r,\text{free},b}^{\text{old}}}{c_{r,\text{free},b}^{\text{new}}}\right) S_{r,b}(t_j^-),
$$
$$
K_b(t) = B_b(t) + 10^{-3} RT \sum_r \ln\!\left(\frac{c_{r,\text{free},b}(t)}{c_{r,\text{free},b}(0)}\right) S_{r,b}(t).
$$
On buffered rows (`bath_scheduled & reservoir_free_mask`), `apply_events` and `reconciliation` use the exact precomputed equilibrium free concentrations (`bath_held_free_concentration_mM` / `bath_target_free_concentration_mM` / `p.reservoir_free_concentration_mM`). On unbuffered rows (including neutral solutes on a buffered bath and unbuffered baths in a two-bath world), $c_{r,\text{free}} = n_r / V_b$ so the ratio reduces identically to $n_r^{\text{old}} / n_r^{\text{new}}$ and $n_r(t) / n_r(0)$.

---

## 3. Precomputed Host Controls & D148 Static-Absence Construction

To avoid tracing Newton/bisection loops inside `bath_schedule.event`, `view`, `reconciliation`, or `own_ledgers`, and to guarantee **0-diff identical jaxprs** (D148) on every world without a scheduled buffered held bath:

1. `ScheduledBathComposition` (`OPERATORS[LAW_ID]`) keeps its exact `STATE_AXES`, `CONTROL_FIELDS`, `VIEW_FIELDS`, and unbuffered expressions unchanged.
2. `BufferedScheduledBathComposition(ScheduledBathComposition)` (`BUFFERED_OPERATOR`, same `LAW_ID`) adds:
   - State fields (`BUFFERED_STATE_AXES`): `bath_held_free_concentration_mM` (`[species, extracellular_slot]`) and `bath_held_speciation_energy_pJ` (`[extracellular_slot]`).
   - Control fields (`BUFFERED_CONTROL_FIELDS`): `bath_target_free_concentration_mM` (`[species, extracellular_slot]`) and `bath_target_speciation_energy_pJ` (`[extracellular_slot]`).
3. `pump_composite_spec.operator_for(model, law)` and `pump_composite` (`implementation`, `model_for`, `Composition.__init__`, `Composition.batch_signature`) select `BUFFERED_OPERATOR` statically **if and only if** `bath_schedule.scheduled_buffered_baths(model)` is non-empty (at least one held bath is both buffered by a stage-read kind and scheduled by `cells.operator.scheduled_bath_composition@1`).
4. In `BufferedScheduledBathComposition.control_values`, `proton_buffer.evaluate_held_bath_targets` precomputes exact 53-bit host NumPy equilibrium free concentrations and cumulative $\Delta S_c$ for every distinct schedule record at control-building time (failing closed with `ConfigError` on invalid closure solves, non-positive/non-finite free concentrations, negative joint binding margin, or non-finite $\Delta S_c$).
5. Every runtime hook (`apply_events`, `reconciliation`, `own_valid`, `view`, `control_valid`, `own_ledgers`, `own_magnitudes`) dispatches statically on `hasattr(..., "bath_held_free_concentration_mM")` / `hasattr(..., "bath_held_speciation_energy_pJ")`, keeping the unbuffered (`else`) expressions statement-for-statement and operation-order identical to `634913520`.

### D148 verification

Comparing `jax.make_jaxpr(model.checked_step)` and `jax.make_jaxpr(model.device_checks)` (plus all state, layout, and control field lists) against `634913520` confirms **0-diff identical SHA-256 hashes** across all 6 unbuffered and static-buffered reference worlds:
- `plain_v3` (plain `@3` heredity cell),
- `fr80_static_v1` (static v1 buffered held bath + buffered cell),
- `fr80_static_general` (static `cells.binding.rapid_binding@1` buffered held bath),
- `fr10_ion` (unbuffered ion bath schedule),
- `fr10_ledger` (unbuffered neutral + ion bath schedule),
- `fr80_two_bath_unscheduled_buffered` (`bath_0` buffered unscheduled + `bath_1` unbuffered scheduled).

---

## 4. Fail-Closed Admission Boundary & Measured Region

| Case | Behavior | Enforcement |
| --- | --- | --- |
| Unknown stage-read kind (not `cells.kind.rapid_proton_buffer@1`) on a scheduled held bath | **Refused (`ConfigError`)** | `species_registry.check_stage_read_rows` & `bath_schedule.check_definition` |
| Non-CPU backend (`backend != "cpu"`) on any scheduled buffered held bath | **Refused (`ConfigError`)** | `bath_schedule.check_definition` |
| Non-electroneutral formula unit | **Refused (`ConfigError`)** | `bath_schedule.parse_declaration` (existing) |
| Invalid closure solve, non-positive/non-finite free concentration, or non-finite $\Delta S_c$ at any scheduled target | **Refused (`ConfigError`)** | `proton_buffer.evaluate_held_bath_targets` |
| **Unbuffered solute event on a buffered held bath** (changed species disjoint from the bath's closure rows, e.g., neutral solute $\text{G}$ on a pH-buffered bath) | **Admitted** under existing standard step rules (`_check_standard_step`: `MEASURED_POINTS` with faces, `FACE_FREE_MEASURED_POINTS` face-free). Equilibrium free concentrations on buffered rows stay fixed and $\Delta S_c = 0$. | `bath_schedule.refuse_unmeasured_steps` |
| **Closure-changing event on a buffered held bath** (changes any closure ligand or binder row, e.g. $\text{H}^+ + \text{M}^-$ or weak acid $\text{HA}$) | **Admitted only when ALL hold:** (1) `ARS(2,2,2)` at `dt <= 1 ms` (`RK4` / larger `dt` refused); (2) **face-free** bath topology (no active diffusive face to a finite outside node); (3) **no inward rectifier route** (`cells.route.inward_rectifier_linear_driving_force@1`) on any membrane patch facing the bath (unconditional across all species); (4) per-cell passive membrane rate $\sum P A / V \le 1.0\text{ s}^{-1}$ across patch permeabilities, `cells.kind.passive_routes@1`, and `@3` channels; (5) every changed closure-held row's equilibrium free concentration step within `BUFFERED_FACE_FREE_MEASURED_POINTS`; (6) every accompanying unheld row within neutral, standard ion, or monovalent counter-ion bounds. | `bath_schedule._check_buffered_closure_event` |
| Other unsupported combinations (`cells.operator.ideal_osmosis_linear_compliance_water@1`, `cells.operator.restricted_cleft_lumen@1`/`@2`, `projective`, `cells.heat.exact_free_energy_heat@1`, `initially_empty`, `rk4` with declared kinds) | **Refused (`ConfigError`)** | Existing stage-read, kind, and composite gates |

### Measured corners (`BUFFERED_FACE_FREE_MEASURED_POINTS`)

| Key | Direction | Admitted `(ratio, level mM)` corner | Meaning |
| --- | --- | --- | --- |
| `buffered_proton` | `up` / `down` | `(10.0, 1e-2)` | Up to $\pm 1.0\text{ pH}$ unit per step, free $[\text{H}^+] \le 10^{-2}\text{ mM}$ ($\text{pH} \ge 5.0$) |
| `buffered_species` | `up` / `down` | `(10.0, 50.0)` | Non-proton held ligand or held binder base form in `cells.binding.rapid_binding@1` (or v1 buffer base) |
| `buffered_counterion` | `up` / `down` | `(1.5, 200.0)` | Accompanying monovalent titration counter-ion (e.g. $\text{M}^-$, $\text{Cl}^-$, $\text{Na}^+$, $\text{K}^+$) |

Steps exceeding a corner must be broken into stairs inside the measured region; out-of-region steps fail closed at parse time with an explicit `ConfigError`.

> **Active movers (`@3` pumps and `cells.kind.transporter@1` / rotary motors):** `buffered_membrane_rates` bounds passive membrane permeabilities (`membrane.permeability_m_per_s`, `cells.kind.passive_routes@1`, and `@3` channels) at parse time. Active pumps and `cells.kind.transporter@1` / rotary motors (`cells.cycle.ion_rotary_step@1`, `cells.cycle.ion_rotary_serial@1`, `cells.heat.trapezoid_nonnegative@1`) are not summed into `buffered_membrane_rates` and instead remain guarded at every IMEX stage by their runtime `stage_term` (conductance) and `material_term` (material rate) bounds evaluated at the live post-event bath view.

---

## 5. Independent Verification Summary

All checks run on CPU in `float64` with `JAX_ENABLE_COMPILATION_CACHE=false`:

1. **V1 scheduled buffered held bath (`pH 7.0 -> 6.5 -> 7.2`, $1\text{ mM}$ buffer at $\text{p}K_a = 7.0$, $P_H = 10^{-6}\text{ m/s}$, $t \in [0, 6\text{ ms}]$):**
   - **Independent fine-step RK4 ODE (equivalent unbuffered free-$\text{H}^+$ bath):**
     - `Q_diss`: rel `7.615e-7` at `dt = 1 ms` $\to$ `1.903e-7` at `dt = 0.5 ms` (**4.002×** 2nd-order convergence).
     - `W_res`: rel `1.377e-8` at `dt = 1 ms` $\to$ `3.443e-9` at `dt = 0.5 ms` (**3.999×** 2nd-order convergence).
     - `S_H`: rel `1.378e-8`; membrane voltage `V_m`: abs `6.593e-14 V`.
   - **64-point Gauss–Legendre reversible work $\int \sum_r \mu_r^{\text{free}}\,dn_r$ vs `bath_dose_free_energy_pJ`:**
     - Normal $V_b = 100\text{ pL}$: `1.311890035994` vs `1.311890035994 pJ` (rel `8.463e-16`), `bath_dose_free_energy` error `6.661e-16 pJ`, `reservoir_work` error `-2.965e-21 pJ`.
     - Large nominal $V_b = 10^9\text{ pL}$: `1.311890035994e+09` vs `1.311890035994e+09 pJ` (rel `3.635e-16`), `bath_dose_free_energy` error `0.0 pJ`, `reservoir_work` error `-1.059e-21 pJ`.
   - **Step-doubled energy check X2 (`cells.execution.step_doubled_energy@1`):** PASSED at `dt = 1 ms` (`med_q = 4.00083`, `max_ratio = 3.205e-3`) and `dt = 0.5 ms` (`med_q = 4.00040`, `max_ratio = 1.611e-3`).
   - **Measured extreme corner (`pH 6.0 -> 5.0 -> 6.0`, ratio `10×`, level `1e-2 mM`, membrane rate `1.0/s`):** PASSED X2 (`med_q = 4.017`, `held_out_of_band = 0`, `max_ratio = 0.120`).
   - **Host vs device (`row_checks="device"`):** bitwise identical across all state arrays.
   - **Checkpoint restart:** bitwise identical across restarts at both switch times (`t = 2 ms`, `t = 4 ms`) and mid-segment (`t = 3 ms`).
   - **Live observations (`pH`, `free_proton_mM`):** exact piecewise-constant values `7.0 -> 6.5 -> 7.2` following the left-continuous step-start event convention.
   - **Planted total-vs-free reconciliation failure:** replacing free concentration ratios with total concentration ratios in `B`/`K` violates the `reservoir_work` ledger by $> 10^6\times$ its rounding bound.
2. **Weak-acid $\text{HA} = \{\text{H}: 1, \text{B}: 1\}$ titration (changing both $H_{\text{tot}}$ and $B_{\text{tot}}$):**
   - `bath_dose_free_energy_pJ = -12.26528284023 pJ` matches 64-point Gauss–Legendre quadrature to rel `2.897e-16`, `bath_dose_free_energy` error `0.0`, `reservoir_work` error `2.647e-23`.
3. **Neutral unbuffered solute ($\text{G}$) scheduled on a pH-buffered held bath:**
   - Admitted both face-free (`1 -> 2 mM`) and face-attached (`1e-3 -> 2e-3 mM`), preserving exact `bath_held_free_concentration_mM` and $\Delta S_c = 0$, matching exact ideal $\Delta F$ to `0.0` relative error with machine-precision ledger closure.
4. **General `cells.binding.rapid_binding@1`:**
   - Monoprotic (`cells.route.proton_constant_field_leak@2`): `bath_dose_free_energy_pJ = 1.311890035994 pJ` matches v1 identically; PASSED X2 (`med_q = 4.00083`).
   - Multi-ligand `H + Mg` on `nuc4` at $V_b = 10^9\text{ pL}$: stepping `H` +10% shifts all 3 coupled free concentrations (`H` `1.1383×`, `Mg` `1.0261×`, `nuc4` base `0.9642×`), with `bath_dose_free_energy_pJ = -9.092497591130e+07 pJ` matching 64-point Gauss–Legendre quadrature to `0.0` relative error and `0.0` `bath_dose_free_energy` residual.
5. **FR-81 rotor composition (`cells.cycle.ion_rotary_step@1` + `cells.cycle.ion_rotary_serial@1` + `cells.heat.trapezoid_nonnegative@1` + buffered cell + passive closed `cells.operator.local_species_reactions@1` facing a scheduled buffered held bath):**
   - Stepping bath free $\text{pH}$ across `7.0 -> 6.5` shifts rotor velocities cleanly in response to the live post-event free $\text{H}^+$ concentration, closes `energy`, `reservoir_work`, `rotor_energy`, and `bath_dose_free_energy` to machine precision, and maintains bitwise host/device parity and bitwise checkpoint restart across the switch boundary.
