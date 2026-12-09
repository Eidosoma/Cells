# FR-81: Qualified Rotor Composition with Scheduled Bath and Liquid Routing

**Status:** Landed 8 December 2026 (`12d0da14b`, D486); subsequently extended by FR-83 (`068dbebb5`, D489) for scheduled buffered held baths and FR-84 Phase 1 (`2730fb2f3`, D491) & Phase 2a (`d3339c177`, D494) to admit `cells.operator.continuum_field_exchange@1` beside rotors.
**Scope:** Composing declared rotors (`cells.kind.transporter@1` rotor axis: free and ion-driven, `cells.cycle.ion_rotary_step@1` and `cells.cycle.ion_rotary_serial@1`, uncoupled and FR-78 SPD coupled, with or without FR-71 proton buffers and passive closed reactions, FR-72 `cells.heat.trapezoid_nonnegative@1`, and FR-50 one-way records) with `cells.operator.scheduled_bath_composition@1` and `cells.operator.liquid_routing@1` inside `cells.model.pump_composite@1`.

---

## 1. Purpose and Admission Boundary

Prior to FR-81, `ROTOR_ADMITTED` in `src/cells/models/pump_composite.py` admitted only `cells.operator.cell_owned_compartments@1` beside declared rotors (plus passive closed `cells.operator.local_species_reactions@1` admitted conditionally under FR-71 via `cells.registry.buffered_proton_composition`). Every other composite operator was refused by name until qualified.

FR-81 widens `ROTOR_ADMITTED` to:

```python
ROTOR_ADMITTED = (
    "cells.operator.cell_owned_compartments@1",
    "cells.operator.scheduled_bath_composition@1",
    "cells.operator.liquid_routing@1",
)
```

Every operator outside `ROTOR_ADMITTED`, FR-71's passive closed reactions, and FR-84's subsequently admitted `cells.operator.continuum_field_exchange@1` (D491, D494) — namely `ideal_osmosis_linear_compliance_water@1`, `scheduled_cell_replacement@1/@2`, `scheduled_membrane_insertion@1/@2`, `isopotential_partition@1`, `site_occupancy@1`, `neutral_arrival_labels@1`, `scheduled_species_exchange@1`, `scheduled_species_turnover@1`, `species_regulated_availability@1/@2`, `restricted_cleft_lumen@1/@2`, `templated_polymerisation@1`, `electrode_current_injection@1`, `membrane_entity_state@1`, `scheduled_membrane_trafficking@1`, `population_unit_turnover@1`, etc. — remains refused by name beside any declared rotor.

All admission changes are purely host-side definition checks (`pump_composite.ROTOR_ADMITTED`, `pump_composite.rotor_errors`, and the stage-read guard in `species_registry.check_stage_read_rows`). No inner-step kernel, layout field, or JAX program of any existing qualified world is altered (D148 static-absence).

---

## 2. Interaction with `cells.operator.scheduled_bath_composition@1`

### 2.1 Step-Boundary Views and `trapezoid_nonnegative@1`

`cells.operator.scheduled_bath_composition@1` is an event-only operator (`EVENT = True`, `SPLIT = False`, `PROCESS = False`) with `VIEW_FIELDS = ("extracellular_amount_reference",)` and `VIEW_CHANGES = {"extracellular_amount_reference": Change("replace", "event", scoped=True)}`.

At a scheduled bath-switch instant $t_s$ (which `pump_composite.check_definition` requires to lie strictly inside the horizon and on the integration grid):

1. **Step ending at $t_s$ ($[t_s - \Delta t, t_s]$):**
   - `runner._segment` evaluates piecewise-constant step controls at step starts (`times[:-1]`), so this step receives controls at $t_s - \Delta t$, where `bath_target_amount_fmol == bath_held_amount_fmol == n_old`.
   - In `pump_composite.split_step`, `bath_schedule.event` finds `due = False` and returns the start state bitwise unchanged.
   - `self.view(p, current)` supplies `extracellular_amount_reference = n_old` at scheduled baths.
   - Inside `surface_pump_v3.imex_step`, stage 0 (`explicit[0]`), all implicit and explicit IMEX stages, contemporaneous `reservoir_work_pJ`, `trapezoid_nonnegative@1` (`start_rates` and `end_rates`), `transporter.book` (rotor ledger scales), FR-50 `_step_ends` (one-way records), and end-of-step `domain_valid` all evaluate with `p = view(n_old)`.
   - The accepted history row saved at $t_s$ therefore holds the pre-event bath state `bath_held_amount_fmol = n_old`.

2. **Step starting at $t_s$ ($[t_s, t_s + \Delta t]$):**
   - Controls are evaluated at $t_s$, where `bath_target_amount_fmol == n_new != n_old`.
   - `bath_schedule.event` executes **first** in `pump_composite.split_step` (before split half-steps and before the inner step):
     - Sets `bath_held_amount_fmol = n_new`.
     - Accumulates `bath_dose_fmol += n_new - n_old`.
     - Accumulates ideal-mixing reset free energy `bath_dose_free_energy_pJ += F_ideal(n_new, V) - F_ideal(n_old, V)`.
     - Accumulates `bath_compensation_charge_C -= F sum_s z_s (n_new,s - n_old,s)` (zero for electroneutral formula units).
     - Updates the reservoir-work reconciliation term $B \mathrel{+}= 10^{-3} R T \sum_s \ln(n_{\text{old},s} / n_{\text{new},s}) S_s(t_s)$, where $S_s(t_s)$ is cumulative `reservoir_supplied`.
     - Accumulates `bath_energy_magnitude_pJ`.
   - `self.view(p, current)` then produces `view(n_new)` with `extracellular_amount_reference = n_new` on scheduled held baths.
   - `surface_pump_v3.imex_step` executes stage 0 (`explicit[0]`), all subsequent stages, `reservoir_work_pJ`, `trapezoid_nonnegative@1` (`start_rates` and `end_rates`), `transporter.book`, FR-50 `_step_ends`, and `domain_valid` **all** at `p = view(n_new)`.

Consequently, `trapezoid_nonnegative@1` uses the pre-event view `n_old` for both endpoints of the step ending at $t_s$ and the post-event view `n_new` for both endpoints of the step starting at $t_s$. Pre-event and post-event bath concentrations are never mixed inside a single step's trapezoid heat or companion work quadrature.

At observation time $t_s$, `pump_composite.observe_history` observes the accepted row at $t_s$ through `self.view(p, state)` (pre-event `n_old`), consistent with all event-operator observations in `cells.model.pump_composite@1`; post-event observations appear from $t_s + \Delta t$ onward.

### 2.2 Energy, Reservoir-Work, and Rotor Ledgers Across Bath Switches

Held baths keep `extracellular_amount_increment == 0`, so their chemical free energy does not enter `surface_tissue.balances`'s stored chemical term; instead, the bath's instantaneous reset is accounted by `bath_schedule`'s three own ledgers (`bath_dose`, `bath_dose_free_energy`, `bath_neutrality`).

Across any number of bath switches $\{t_m\}$:

- **Contemporaneous reservoir work:** Every step integrates
  $$\Delta W_{\text{res}} = 10^{-3} \sum_s \left( R T \ln\frac{n_{\text{held},s}}{V_b} + z_s F \phi_b \right) \Delta S_s,$$
  including ion or neutral supply drawn from the bath by active ion-driven rotors (`ion_rotary_step@1`, `ion_rotary_serial@1`) and passive permeabilities.
- **Reservoir-work reconciliation:** `surface_tissue.balances` compares $W_{\text{res}}(t)$ against the declared $t=0$ potential $\mu_0$. `bath_schedule.reconciliation` subtracts
  $$K(t) = B(t) + 10^{-3} R T \sum_s \ln\frac{n_{\text{held},s}(t)}{n_{0,s}} S_s(t),$$
  which telescopes identically across every bath switch so $W_{\text{res}}(t) - 10^{-3}\sum_s \mu_{0,s} S_s(t) - K(t) = 0$ to rounding.
- **Rotor energy and turns ledgers:** At every step, `transporter` checks
  - `rotor_energy`: $W_{\text{pop}} + W_{\text{ext}} - Q_{\text{drag}} = 0$ (per shaft when uncoupled; summed per coupled group on its representative shaft under FR-78), bounded by per-step rounding on `rotor_energy_scale_pJ` plus the root-solve floor from FR-50 one-way turnover;
  - `rotor_turns`: $\theta - \Theta (N_A \cdot 10^{-15} / N_r) N_{\text{cycles}} = 0$ per turned rotor.
- **Total tissue energy closure:**
  $$\Delta F_{\text{cells}} + \Delta F_{\text{finite,out}} + \Delta E_{\text{elec}} + \Delta S_{\text{buf}} + \Delta U^{\circ} + Q_{\text{passive}} + Q_{\text{rxn}} + Q_{\text{cycle}} + Q_{\text{rotor,drag}} - W_{\text{res}} - W_{\text{elec}} - W_{\text{rotor,ext}} - W_{\text{met}} = 0.$$
  Because `ion_rotary_step@1` and `ion_rotary_serial@1` move one ion species between ends P and N, standard potentials $\mu^{\circ}_s$ cancel in the ion-transfer affinity $x$, and $\mu^{\circ}_s$ also cancels in $B$ ($\mu_{\text{old}} - \mu_{\text{new}} = RT \ln(n_{\text{old}}/n_{\text{new}})$).

### 2.3 Ledger Index Alignment (Host and Device Row Checks)

`surface_pump_v3.channel_magnitudes` always returns `@1`'s 10 base magnitudes (indices `0..9`), even when `structure.kind_ledgers` appends `rotor_energy` and `rotor_turns` to `self.inner.LEDGERS` (length 12). Operator `magnitude_terms` update fixed base indices (`7` for `bath_schedule`'s `reservoir_work`; `1`, `2`, `6` for `liquid_routing`'s `outside`, `total`, `energy`). In `pump_composite.ledger_limits`, `count = len(magnitudes) - sum(len(op.LEDGERS) for op in self.own_ledger_operators)` recovers the exact 10 base magnitudes, passes them to `self.inner.ledger_limits` (which runs `_kind_ledger_limits` to produce the 10 base + 2 rotor bounds), and appends each operator's `own_bounds` (`bath_dose`, `bath_dose_free_energy`, `bath_neutrality`, and/or `routing_material`, `routing_volume`, `routing_ions`). Host `check_values` and device `device_checks` (`surface_pump_checks.row_checks`) therefore align 1-to-1 across all inner, kind, and operator ledgers.

### 2.4 Composition with Proton Buffers and Passive Closed Reactions (FR-71, FR-83)

- **Buffered nodes and scheduled buffered held baths:** Under FR-83 (`docs/SCHEDULED_BUFFERED_BATH_DESIGN.md`), `cells.operator.scheduled_bath_composition@1` targeting a held bath held by `cells.kind.rapid_proton_buffer@1` (both version 1 and `cells.binding.rapid_binding@1`) is admitted within FR-83's qualified face-free CPU `ARS(2,2,2)` scope (`dt <= 1 ms`, passive per-cell membrane rate $\le 1\text{ s}^{-1}$, no inward rectifier route beside the bath, and step bounds within `BUFFERED_FACE_FREE_MEASURED_POINTS`), booking exact $\Delta F_{\text{dose}} = \Delta F_{\text{ideal}} + \Delta S_c$, updating live `reservoir_free_concentration_mM`, and reconciling `reservoir_work` at equilibrium free concentrations. Unknown stage-read kinds and out-of-scope combinations remain refused fail-closed, while scheduled unbuffered held baths beside buffered cells or separate static buffered held baths remain unaffected (`proton_buffer_initial_pJ` and $S_c$ on finite nodes are untouched by held-bath view substitution).
- **Door S scoping with `cells.operator.local_species_reactions@1`:** `bath_schedule.VIEW_CHANGES["extracellular_amount_reference"]` is scoped to held bath slots, while `species_reactions.SCOPED_READS["extracellular_amount_reference"]` is scoped to finite reaction nodes; Door S admits their composition because the slot sets are disjoint.
- **FR-71 volume guard:** `buffered_proton_composition.passive_reactions_refusal` rejects volume-changing operators (`VOLUME_FIELDS` / `volume_increment_pL`). Neither `cells.operator.scheduled_bath_composition@1` nor `cells.operator.liquid_routing@1` modifies volumes, so passive closed reactions beside buffers and rotors compose cleanly with both.
- **Step stability & measured-region enforcement:** `bath_schedule.refuse_unmeasured_steps` enforces `ARS(2,2,2)` at $\Delta t \le 1\text{ ms}$ (and `RK4` at $\Delta t \le 0.1\text{ ms}$ on unbuffered worlds), `MEASURED_POINTS` for face-attached neutral and K/Na ion steps, `FACE_FREE_MEASURED_POINTS` for face-free neutral steps, and `BUFFERED_FACE_FREE_MEASURED_POINTS` for closure-changing steps on face-free buffered held baths (unmeasured unbuffered ions such as unbuffered `H` remain refused). Passive membrane permeabilities are bounded at parse time, while active rotary motors (`cells.kind.transporter@1`) enforce per-stage `stage_term` (conductance) and `material_term` (material rate) at the live post-event bath view at every IMEX stage.

---

## 3. Interaction with `cells.operator.liquid_routing@1`

### 3.1 Splitting Order and Conservation

`cells.operator.liquid_routing@1` implements both discrete portion/wash events (`EVENT = True`) and exact continuous-flow half-step propagators (`SPLIT = True`, Strang splitting):

1. Scheduled portion/wash events apply at the start of the step at $t_e$ (updating `extracellular_amount_increment` for neutral species at routed finite nodes, plus collector, sink, inlet, and ideal-mixing-heat records).
2. If flows are active, the first exact flow half-step $H(\Delta t/2)$ advances neutral species across routed finite nodes and collectors.
3. The inner IMEX step advances all cells, finite extracellular nodes, diffusive faces, passive routes, proton buffers, passive closed reactions, and turning/free rotors over $\Delta t$ (with optional `cells.heat.trapezoid_nonnegative@1` on `cells.kind.transporter@1` and/or `cells.heat.exact_free_energy_heat@1` on `faces`).
4. If flows are active, the second exact flow half-step $H(\Delta t/2)$ completes the Strang step.

Because `liquid_routing@1` acts strictly on neutral rows (`~p.routing_ion`):
- **Charged rows (`valence != 0`) are untouched by routing:** Zero flow change, zero net wash change (`routing_removed_fmol == routing_supplied_fmol` bitwise behind an optimization barrier in wash-form events), zero mixing heat, and zero routing free-energy transfer.
- **Ion-driven rotors on routed finite nodes:** An active rotor moving a charged ion (such as `K+` or `H+`) across a membrane patch facing a finite routed node is not a neutral surface crossing and closes every tissue, rotor, and routing ledger (`outside`, `total`, `energy`, `rotor_energy`, `rotor_turns`, `routing_material`, `routing_volume`, `routing_ions`).
- **Exact neutral mass conservation:** On every accepted row,
  $$\sum_{\text{cells}} n_s + \sum_{\text{finite nodes}} n_s + \sum_{\text{collectors}} n_s + \sum_{\text{sinks}} n_s = n_{s,\text{initial}} + \sum_{\text{inlets}} n_{s,\text{supplied}}.$$
- **Faced-node lift (FR-54) with rotors:** Two finite extracellular nodes connected by a single-neutral-species diffusive face compose cleanly with partial washes (under default face heat with $kh \le 0.2$ and $\chi \le 0.25$, or under `exact_free_energy_heat@1`) and with continuous flows (requiring `heat_bookings = {"faces": "cells.heat.exact_free_energy_heat@1"}`), simultaneously with `heat_bookings["cells.kind.transporter@1"] = "cells.heat.trapezoid_nonnegative@1"`.

### 3.2 Audited Stage-Read Guard (Neutral Held Rows at Routed Nodes)

Auditing `liquid_routing@1` alongside `cells.kind.rapid_proton_buffer@1` and `cells.binding.rapid_binding@1` identified a fail-open gap in `species_registry.check_stage_read_rows`: because `liquid_routing@1` is neither `PROCESS = True` nor declares `species_identities`, a finite outside node buffered by a stage read with a **neutral** (`valence == 0`) held species (such as a neutral weak-base buffer or neutral ligand) would have that stored total row moved by `liquid_routing@1` using ideal mixing free energy while charged partner rows stayed untouched.

FR-81 closes this gap in `src/cells/registry/species_registry.py` (`ROUTING_LAWS` in `check_stage_read_rows`):
- If a stage read holds any species of `valence == 0` at a node listed in `liquid_routing@1`'s `nodes`, definition parsing refuses it with `ConfigError`.
- Worlds where the buffer acts only on cells (unbuffered routed outside nodes) or holds only charged species (`H+`, `B-`) at a routed outside node remain admitted, since `liquid_routing@1` leaves every charged row untouched.

### 3.3 Preserved `liquid_routing@1` Refusals

All existing `liquid_routing@1` refusals remain intact beside declared rotors:
- Reservoir (held-bath) endpoints refused (`parse_declaration`).
- Charged species or multiple species on a routed node's diffusive face refused (`FACE_FORM`).
- Neutral species crossing a routed node's membrane surface (including a neutral-substrate rotor or passive neutral membrane permeability on a patch facing a routed node) refused (`SURFACE`).
- Charged movers — including ion-driven rotors (`ion_rotary_step@1`, `ion_rotary_serial@1`) — acting at any node joined by a node-to-node advective link refused (`CHARGED_MOVER`), preserving equal ion concentrations across linked nodes.
- Cell-owned compartment nodes refused as routed nodes (`COMPARTMENT_NODE`).
- Flows alongside `EVENT_PARTNERS` (such as `scheduled_bath_composition@1` or `cell_owned_compartments@1`) refused (`EVENTS_ONLY`); events-only routing beside those partners remains admitted under Door S.
- Later options (`OPTION`): `@3`'s own `one_way_records` (FR-50 phase 2; note FR-50 phase 1 transporter population `one_way` records required by turning rotors are unaffected), FR-51 block, FR-64 voltage shift, sparse field solver, X2, projective mode, and fine windows remain refused.

---

## 4. Checkpoint Restart and Step-Doubled Energy Check (X2)

### 4.1 Bitwise Checkpoint Restart

Checkpoints capture the complete `CompositeState` (inner amounts, potentials/gates, transporter cycles, one-way records, rotor angles and scales, `bath_held_amount_fmol`, `bath_dose_*`, `bath_reservoir_work_term_pJ`, `routing_events_applied`, collector/sink/inlet accumulators) and validate every ledger against the accepted global step index.

- Restarting at a bath-switch boundary $t_s$ begins from the pre-event row (`bath_held_amount_fmol = n_old`), fires the bath event on the first resumed step $[t_s, t_s + \Delta t]$, and reproduces the uninterrupted rollout bit for bit.
- Restarting before $t_s$ (spanning the bath switch) or at/before a liquid-routing wash event $t_e$ reproduces the uninterrupted rollout bit for bit, because `routing_events_applied` tracks the exact event index and `bath_schedule.event` triggers on `bath_held_amount_fmol != bath_target_amount_fmol`.

### 4.2 Step-Doubled Energy Check (X2)

- **`scheduled_bath_composition@1` + rotors:** Fully compatible with X2 (`execution.energy_check`):
  - `energy_check.event_mask` marks every step starting at a bath-switch time $t_s$ (`operators != previous`) as a Rule-1 held event step (`held1 = True`).
  - Inside `energy_check.doubled`, the full step fires the bath switch once (`n_old -> n_new`), the first half-step fires it once (`n_old -> n_new`), and the second half-step sees `bath_held_amount_fmol == bath_target_amount_fmol == n_new` (`due = False`, idle), so both halves run at `n_new`.
  - `energy_check.rotor_solve_floor` adds D459's turned-rotor root-solve floor from FR-50 turnover records.
- **`liquid_routing@1` + rotors:** Retains `liquid_routing.refuse_attached`'s fail-closed X2 refusal (`OPTION`) until X2 is explicitly qualified for liquid routing.

---

## 5. Verification Plan

1. **World 1 (`scheduled_bath_composition@1` + rotors + proton buffer + passive closed reactions + trapezoid heat):**
   - *Arm 1a (neutral bath switch `5 mM -> 0.5 mM -> 2 mM`):* face-free held bath stepped across two switches within FR-77's neutral region, coupled to a cell with `rapid_proton_buffer@1`, passive closed `local_species_reactions@1` (both neutral substrate conversion and buffered-proton acid dissociation), an active proton-driven `ion_rotary_serial@1` rotor with `trapezoid_nonnegative@1`. Verified against an independent fine-step NumPy RK4 ODE/quadrature reference for contemporaneous reservoir work, ideal-mixing reset work, external shaft work, drag and cycle heat, energy closure at $\Delta t$ and $\Delta t/2$, device and host row checks, step-doubled X2, and bitwise checkpoint restart across the bath switches.
   - *Arm 1b (ion bath switch `KCl` for `NaCl` driving FR-78 coupled rotors):* `K` stepped `5 -> 15 mM` and `Na` stepped `145 -> 135 mM` directly beneath two FR-78 SPD-coupled rotors (`ion_rotary_step@1` + `ion_rotary_serial@1`, moving `K+` with `trapezoid_nonnegative@1`). Verified against an independent coupled-motor NumPy ODE reference for reservoir work (and control failing `reservoir_work` when reconciliation term $K$ is omitted), ideal-mixing reset work, shaft work, heat, $\Delta t/2$ convergence, and bitwise checkpoint restart across the bath switch.
2. **World 2 (`liquid_routing@1` + active rotor):**
   - Two finite extracellular nodes (`ecs_0`, `ecs_1`) linked by a single-neutral-species diffusive face, with `liquid_routing@1` running both continuous flow and a partial wash event into a collector under `exact_free_energy_heat@1` on faces, coupled to a cell with an active `ion_rotary_serial@1` rotor (`trapezoid_nonnegative@1`) moving `K+` across the membrane facing `ecs_0`. Verified for exact neutral and ion mass conservation, host and device ledger closure, agreement with an independent NumPy ODE reference, $\Delta t/2$ convergence, and bitwise checkpoint restart across the wash event.
3. **Fail-closed refusals:**
   - Unqualified operators (`ideal_osmosis_linear_compliance_water@1`, `scheduled_cell_replacement@1`, `site_occupancy@1`, `scheduled_membrane_insertion@1`, `neutral_arrival_labels@1`, and full registry sweep via `rotor_errors`) remain refused by name beside rotors.
   - Out-of-range bath schedules (unmeasured ion `H`, above-corner `K`, face-free neutral with $P A / V > 1\text{ s}^{-1}$) remain refused beside rotors.
   - All existing `liquid_routing@1` refusals (reservoir endpoint, charged species on routed face, neutral surface crossing by rotor, charged rotor at node-to-node link endpoint, X2) plus the new neutral buffered-row guard remain enforced.
4. **D148 Static-Absence:** Cross-revision jaxpr comparison against base commit `f40f8e729` verifying zero jaxpr differences across all existing qualified worlds.
