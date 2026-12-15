# D142 Design Note: Continuous Cell Growth (FR-65) and Both-Daughters Division (FR-73) Beside Moving Field-Coupled Rotary Worlds (FR-84 / FR-88 / FR-89)

**Status:** Active D142 architectural design note (baseline `main` `7813b80b9`; Phase A0 implemented, Phases A1–B2 staged cleanly behind it)  
**Target Models & Operators:** `cells.model.resolved_pump_composite@1`, `cells.operator.continuum_field_exchange@1` (Phase 2a/2b), `cells.kind.transporter@1` (`cells.cycle.ion_rotary_serial@1` + FR-78 coupled rotors), `cells.kind.rapid_proton_buffer@1` / `cells.binding.rapid_binding@1`, `cells.operator.local_species_reactions@1` (FR-89 `ExtendedLocalSpeciesReactions`), `cells.operator.membrane_entity_state@1`, `cells.operator.ideal_osmosis_linear_compliance_water@1`, `LiveMotorSession` (`FR-88`), and `cells.relations@2` lineage export.  
**Scope:** Composing continuous cell growth (volume $V_i(t)$, membrane area $A_i(t)$, capacitance $C_i(t) = c_m A_i(t)$, drag scaling) and dormant-slot both-daughters division (static JAX shapes, `compile_count == 1`) with moving field-coupled rotary/buffered/metabolic worlds, while preserving exact material, two-plate charge, and free-energy conservation, 0-ULP checkpoint/restart parity, and exact D148 static absence on existing fixed-volume/fixed-count worlds.

---

## 0. Executive Summary and Phased Landing Roadmap

Today, `cells.model.resolved_pump_composite@1` supports two largely disjoint capabilities:

1. **Tissue growth & division (static-bath / non-rotary / unbuffered):** `cells.operator.membrane_entity_state@1`, `cells.operator.scheduled_membrane_insertion@1` / `cells.operator.scheduled_membrane_insertion@2`, `cells.operator.ideal_osmosis_linear_compliance_water@1`, `cells.operator.isopotential_partition@1`, and `cells.operator.scheduled_species_turnover@1`.
2. **Moving field-coupled motile microbes (fixed-volume / fixed-cell-count):** `cells.operator.continuum_field_exchange@1` (Phase 2a/2b overlapping buffered charged ports), `cells.cycle.ion_rotary_serial@1` + FR-78 SPD coupled rotors, `cells.kind.rapid_proton_buffer@1`, FR-89 `ExtendedLocalSpeciesReactions`, and `LiveMotorSession` (`compile_count == 1`).

An audit of the live checkout reveals **17 distinct admission refusals** and **4 deep thermodynamic / numerical seams** blocking their composition. The four hardest seams are:

1. **Hidden grounded-finite-gauge field-refresh gap (`pump_composite_adapter.py:797,859-864`):** `field_arrays` omits `q.field_gauge_mask` from `fixed`, and `check_field_inputs` refuses *any* non-empty `field_floating_basis` — which immediately blocks **every** operator modifying `membrane_capacitance` or `active`/`outside_active`/`membrane_active` on Phase 2b grounded finite continuum ports (`reservoir=False`, `gauge_references=(o_0, ...)`), even though `field_offset_free` is identically `False` on every component. In addition, `FIELD_INPUT_NODE_CAP = 64` blocks dense refresh above 32 `{cell, port}` pairs.
2. **Volume-coupled buffered speciation free energy & osmolarity (`proton_buffer.py:354-357,821-835`, `species_registry.py:2521-2526`, `pump_composite.py:2823-2825`):** `proton_buffer.ledger_terms` evaluates $\Delta S_c$ at the **declared** layout volume $V_{i,0}$ rather than current $V_i(t)$, and `cells.operator.ideal_osmosis_linear_compliance_water@1` sums stored totals rather than free ligands + total binders (double-counting bound complexes). Both resolve cleanly via the exact envelope-theorem osmotic pressure $\Pi_{\text{buf}} = RT(\sum_i x_i + \sum_b B_b + \sum_u C_u + C_{\text{imp}})$ and a cancellation-free cell volume-gauge bridge $\Psi_{\text{cell}}(n, V_0 \to V)$ generalizing `continuum_grid.volume_gauge_bridge_pJ` to arbitrary $\sigma_i = V_i / V_{i,0} > 0$.
3. **Capacitor expansion thermodynamics on finite grounded ports (`pump_composite_adapter.py:1020-1055`, `membrane_insertion.py:485-505`):** On an isolated grounded finite `{cell_i, o_i}` component ($Q_{c,i} + Q_{o,i} = 0$, zero electrode clamp), expanding $C_i \to C_i + \Delta C_i$ leaves both $Q_{c,i}$ and $Q_{o,i}$ strictly invariant ($\Delta Q_{\text{image}} = 0$) and lowers electrostatic energy by exact finite-step $\Delta U_{\text{cap}} = -\frac{Q_{c,i}^2 \Delta C_i}{2 C_i C'_i} = -\frac{1}{2}[C_i(V'_i - V_i)^2 + \Delta C_i (V'_i)^2] \le 0$. We must explicitly distinguish passive uncharged-lipid insertion heat $H_{\text{cap}} = -\Delta U_{\text{cap}} \ge 0$ (matching `cells.operator.scheduled_membrane_insertion@2`) from reversible electromechanical work $W_{\text{cap}} = \Delta U_{\text{cap}}$ against an explicit membrane tension store.
4. **Two-plate exterior charge split & dormant-slot zeroing on division (`partition.py:893-902`, `continuum_field_exchange.py:2264-2321,3605-3768`, `transporter.py:5465`):** When mother slot $m$ splits off daughter 2 into a newly awakened dormant slot $d$ with its own grounded finite continuum port $o_d$, splitting only intracellular charge $Q_{c,m} \to (a Q_{c,m}, (1-a) Q_{c,m})$ violates per-component Gauss neutrality ($Q_{c,k} + Q_{o,k} = 0$) unless the exterior plate charge $Q_{o,m} = -Q_{c,m}$ is simultaneously split by transferring $(1-a) Q_{o,m}$ of the declared monovalent `counter_ion` from $o_m$ to $o_d$ before bulk continuum staging. Simultaneously, `transporter.py:5465` currently classifies `rotor_count` as `"intensive"` rather than extensive/split, and `proton_buffer.py:1384-1416` declares no lifecycle partition roles at all.

### Phased Landing Order (5 Independently Landable Phases)

| Phase | Deliverable | Key Capabilities Unlocked | Primary Files | D148 Static Absence |
|---|---|---|---|---|
| **A0** *(implemented)* | Grounded-finite field refresh + O(N) diagonal multi-gauge refresh + shared arbitrary-$\sigma > 0$ buffered volume-gauge & osmotic helper | Unblocks `FIELD_INPUTS` on Phase 2b multi-gauge finite components and $N_{\max} > 32$ worlds; provides $\sigma > 0$ buffered volume-gauge energy $\Psi_{\text{cell}}(n, V_0 \to V)$ and envelope-theorem $\Pi_{\text{buf}}$ | `surface_field.py`, `surface_pump_v3.py`, `pump_composite_adapter.py`, `buffered_volume_gauge.py` | Exact 0-diff jaxprs on reservoir-only @3, composite insertion, and Phase 2b fixed-capacitance worlds |
| **A1** | Continuous cell growth (`cells.operator.cell_growth@1`) beside rotors, proton buffers, FR-89 reactions, `cells.operator.continuum_field_exchange@1`, and `LiveMotorSession` | Continuous $V_i(t), A_i(t), C_i(t)$ growth; exact $\Delta F_{\text{eq}}(n, V_1 \to V_2)$ & $\Psi_{\text{cell}}$ ledger closure; exact $H_{\text{cap}}$ on grounded finite ports; fixed-charge dilution; live drag/$R_{BB}(L, R)$ rescaling in `LiveMotorSession` (`compile_count == 1`) | New `cell_growth.py`, `pump_composite.py`, `buffered_proton_composition.py`, `species_common.py`, `continuum_field_exchange.py`, `live_session.py` | Zero diff when `cells.operator.cell_growth@1` is absent |
| **A2** | Buffered osmotic water (`cells.operator.ideal_osmosis_linear_compliance_water@2` or buffered-mode extension of `@1`) with dynamic area | Lifts `species_registry.py:2521` (free-ligand osmolarity $\Pi_{\text{buf}}$) and `osmotic_water.py:501` (live `view.membrane_area` conductance) beside Phase 2b continuum ports | `osmotic_water.py`, `species_registry.py`, `buffered_proton_composition.py` | Zero diff on unbuffered / fixed-area `@1` worlds |
| **B1** | Dormant-slot masking & static-shape conserved split (`cells.operator.moving_slot_division@1`) in `cells.model.resolved_pump_composite@1` + `cells.operator.continuum_field_exchange@1` + `proton_buffer` + `transporter` + `species_reactions` | Pre-allocated `N_max` cells/ports/patches/rotors with `active_cell_mask`; B2 own-axis split maps for `cycle_population` & `cycle_rotor` (`rotor_count` extensive); `proton_buffer` lifecycle roles; `species_reactions` view-active masking; two-plate $Q_c + Q_o = 0$ counter-ion split; signed $W_{\text{split}}$ & zero-residual ledgers | New `moving_slot_division.py`, `continuum_field_exchange.py`, `proton_buffer.py`, `transporter.py`, `species_reactions.py`, `pump_composite.py` | Zero diff when `cells.operator.moving_slot_division@1` is absent |
| **B2** | `LiveMotorSession` online both-daughters division, daughter port displacement, dynamic `GrandResistanceCoupling` expansion, `cells.relations@2` lineage & checkpoint parity | Segment-boundary (`step_index % K_exch == 0`) division trigger; `compile_count == 1` & `row_checks_compile_count == 1`; daughter port displacement $\mathbf{x}_m \pm \frac{1}{2}\Delta\ell\,\hat{\mathbf{e}}$; active-block propulsion expansion; `status="incomplete"` on slot exhaustion; 0-ULP `save_snapshot`/`load_snapshot` + `cells.relations@2` export | `live_session.py`, `continuum_field_exchange.py`, `records/relations.py` consumer hook | Zero diff on fixed-count `LiveMotorSession` worlds |

---

## 1. Exact Current Admission Gaps & Coupling Physics Audit

Every refusal currently blocking growth (volume/area/capacitance change) and division beside rotors, proton buffers, FR-89 reactions, `cells.operator.continuum_field_exchange@1`, and `LiveMotorSession` is catalogued below with exact file and line citations from the checkout at baseline `main` `7813b80b9`.

### 1.1 Summary Matrix of Current Refusals

| # | Subsystem | File & Exact Lines | Exact Condition / Mechanism | Blocked Feature |
|---|---|---|---|---|
| **R1** | Rotors (`pump_composite`) | `src/cells/models/pump_composite.py:339-343, 346-387, 2489-2491` | `ROTOR_ADMITTED` allow-lists only `cells.operator.cell_owned_compartments@1`, `cells.operator.scheduled_bath_composition@1`, `cells.operator.liquid_routing@1` (+ guarded exceptions for passive `cells.operator.local_species_reactions@1` & `cells.operator.continuum_field_exchange@1`). Every growth, membrane, water, turnover, and division operator is refused by name. | All Phase A & B operators beside rotors |
| **R2** | Rotors / Transporters (`pump_composite`) | `src/cells/models/pump_composite.py:1259-1302` | `lifecycle_errors`: `TRANSPORTER` declares non-empty `own_axes` = `('cycle_population', 'cycle_rotor')` (`transporter.py:5471,5492,5543,5559`), hosted on `"patch"`. Any operator with `op.RETIRES = True` is refused ("until own-axis maps exist (B2)"). | Division beside `cells.cycle.ion_rotary_serial@1` or general transporters |
| **R3** | Rotors / Transporters (`transporter.py` & `pump_composite.py`) | `src/cells/kinds/transporter.py:5445, 5464-5468, 5528-5529`; `src/cells/models/pump_composite.py:1166-1172` | `_EXTENSIVE` omits `rotor_count`, so `PARTITION_ROLES` classifies `rotor_count` as `"intensive"` (would duplicate instead of split rotors!). `rotor_resistance_matrix` / `rotor_group_matrix` have `"VW"` shape (`V` internal). Also `pump_composite.py:1166-1172` refuses FR-50 `one_way_records` beside any slot closer/retirer. | Conserved rotor split on division |
| **R4** | Rotors + Continuum (`continuum_field_exchange`) | `src/cells/operators/continuum_field_exchange.py:1934-1970` (specifically `1954-1967`) | `admitted_beside_rotors` explicitly refuses any co-operator with `op.CLOSES`, `op.RETIRES`, `"volume"` or `"extracellular_volume"` in `op.VIEW_FIELDS`, or `"volume_increment_pL"` in `op.ENTITY_WRITES`. | Growth & division beside rotors + continuum |
| **R5** | Proton Buffers (`species_registry`) | `src/cells/registry/species_registry.py:2454-2455, 2521-2532` | `check_stage_read_rows` unconditionally refuses `WATER_LAWS` (`cells.operator.ideal_osmosis_linear_compliance_water@1`) beside any `stage_read` (double-counts bound ligands as free particles), and refuses `LUMEN_LAWS` on buffered outside nodes. | Osmotic volume change beside `cells.kind.rapid_proton_buffer@1` / `cells.binding.rapid_binding@1` |
| **R6** | Proton Buffers (`proton_buffer` lifecycle) | `src/cells/kinds/proton_buffer.py:1384-1416`; `src/cells/models/pump_composite_adapter.py:331-356`; `src/cells/models/pump_composite.py:1164-1165, 1407-1417` | `PROTON_BUFFER` declares no `partition_roles`, `field_axes`, `axis_hosts`, or `presence`. `kind_lifecycle_errors` returns `("roles", missing)`, so `_kinds_beside_closer` refuses any `CLOSES`, `RETIRES`, or mask-providing operator beside proton buffers. | Division / dormant slots beside proton buffers |
| **R7** | Proton Buffers (**Silent Physics Seam**) | `src/cells/models/pump_composite.py:2823-2825`; `src/cells/models/surface_pump_v3.py:6456`; `src/cells/kinds/proton_buffer.py:354-357, 821-835` | `inner.balances` receives the **declared** layout `inner_layout(p)` (fixed $V_0$, fixed `active`). While `imex_step` (`pump_composite.py:2092,2105`) passes current `view` to `stage_read`, `proton_buffer.ledger_terms` computes $\Delta S_c$ at declared $V_0$ and declared `active` — missing the intracellular volume-gauge term $\Psi_{\text{cell}}(n, V_0 \to V)$ and dormant-slot masking! | Exact energy closure for growing or dividing buffered cells |
| **R8** | FR-89 Reactions (`buffered_proton_composition`) | `src/cells/registry/buffered_proton_composition.py:90-118, 146-155`; called by `species_registry.py:2571-2576` & `pump_composite.py:364-372` | `_volume_changing_operator` + `passive_reactions_refusal` refuse any operator with `"volume"` in `VIEW_FIELDS` or `"volume_increment_pL"` in `ENTITY_WRITES`, and refuse any non-passive reaction law (e.g., driven biosynthesis) beside rotors/buffers. | Volume growth beside FR-89 buffered/rotor reactions |
| **R9** | FR-89 Reactions (`species_reactions` + `species_common`) | `src/cells/operators/species_reactions.py:2253`; `src/cells/operators/species_common.py:352, 360-394` | `check_volume_changers` admits ONLY `cells.operator.ideal_osmosis_linear_compliance_water@1` (`WATER`) as a `"volume"` provider or `"volume_increment_pL"` writer, refusing any other cell-volume growth operator by name. | Non-osmotic cell growth beside `cells.operator.local_species_reactions@1` |
| **R10** | FR-89 Reactions (`species_reactions` masks) | `src/cells/operators/species_reactions.py:1307, 1353, 2089, 2665, 3208, 3215` | `CONFLICTS_VIEW = ("active", "outside_active", "extracellular_amount_reference")` refuses any closer of `"active"` (`pump_composite.py:1065-1076`). `network()`, `node_amounts()`, `_extended_network()`, and `_extended_reactions_domain_valid()` read declared `p.active` instead of `view.active`, and reaction accumulators lack division/dormant-slot lifecycle rules. | Division / dormant slots beside `ExtendedLocalSpeciesReactions` |
| **R11** | Continuum Exchange (`continuum_field_exchange`) | `src/cells/operators/continuum_field_exchange.py:1863-1883, 1896, 2777-2778, 3170-3171` | `_check_composition_partners` refuses any `op.CLOSES`, `op.RETIRES`, `"volume"`/`"extracellular_volume"` provider, or `"volume_increment_pL"` writer. `CONFLICTS_VIEW` includes `"outside_active"` (refuses whole-field outside closers). | Growth & division beside `cells.operator.continuum_field_exchange@1` |
| **R12** | Continuum Exchange (port masking & $t=0$ bind) | `src/cells/operators/continuum_field_exchange.py:1570-1629, 2065-2078, 2264-2321, 3605-3768` | `_bind_base` enforces exact initial grid match on all $P$ ports at $t=0$; `apply_event` / `apply_event_overlapping` / `apply_event_buffered` compute stencils, overlap weights $W_{\mathbf{v}}$, $\sigma_p$, restage, debit, and stencil heat over all $P$ ports unconditionally without an `active_port_mask`. | Dormant daughter port slots in `cells.operator.continuum_field_exchange@1` |
| **R13** | Field Refresh (**Critical Hidden Seam**) | `src/cells/models/pump_composite_adapter.py:110, 163, 796-812, 833-864`; `src/cells/numerics/surface_field.py:342-353` | `field_arrays` computes `fixed = ~active | concat(zeros(n), q.reservoir)`, **omitting `q.field_gauge_mask`**! `check_field_inputs` refuses ANY non-empty `field_floating_basis` (`basis.shape[1] > 0`), which is ALWAYS non-empty on Phase 2b multi-gauge finite ports (`surface_field.py:349-353` appends a column with `offset_free = False`). Also `FIELD_INPUT_NODE_CAP = 64` caps dense refresh at $\le 32$ `{cell, port}` pairs, and `SPARSE_SOLVER_ID` refuses all `FIELD_INPUTS` (`pump_composite.py:2513-2514`, `pump_composite_adapter.py:833-839,849-850`). | **EVERY** capacitance-changing or mask-changing operator on Phase 2b continuum worlds, and any growth/division world with $> 32$ cell-port pairs |
| **R14** | Osmotic Water + Membrane Area | `src/cells/operators/osmotic_water.py:409-411, 501` | `OsmoticWater.CONFLICTS_VIEW = ("membrane_area",)` because `conductance_pL_per_Pa_s = 1e15 * A_0 * L_p` is bound from declared areas at initialization. | Composing osmotic water with `cells.operator.membrane_entity_state@1` / area growth |
| **R15** | Existing `cells.operator.isopotential_partition@1` | `src/cells/operators/partition.py:334-362, 370-373, 387-400, 1129` | `CONFLICTS_VIEW = ("volume",)`; refuses pumps on dividing cells; requires static declared anchors `fl(f * x)` on daughter slots (incompatible with variable-size grown cells); retires mother + opens 2 fresh slots (halving slot density vs FR-73). | Reusing `cells.operator.isopotential_partition@1` directly for grown motile microbes |
| **R16** | `LiveMotorSession` static topology & propulsion validation | `src/cells/execution/live_session.py:1164, 1222-1238, 1282-1289, 1388-1400, 1913-1994, 2659-2711` | Freezes `_active`, `_port_ids`, `_rotors_by_id`, `_couplings_by_id` at `__init__`; `_prepare_port_update` checks overlap/stencils across ALL `_port_ids` with no dormant-port masking; `_validate_propulsion_against_loads` requires complete-block coupling match without dormant-slot gating. | Online growth-coupled drag updates for changing active cell sets & online division with `compile_count == 1` |
| **R17** | `LiveMotorSession` snapshot & lineage export | `src/cells/execution/live_session.py:4262-4309` | `save_snapshot` / `load_snapshot` persists schema-v1 checkpoint + `export_replay_spec`, with no live growth-rate / division-event schedule replay or `cells.relations@2` lineage table writer. | 0-ULP checkpoint/restart and `cells.relations@2` lineage export across divisions |

### 1.2 Favorable Existing Engine Primitives We Can Reuse Directly

The audit also confirmed four high-value mechanisms already built and verified in the checkout:

1. **Rotor inactive-slot locking is already exact (`transporter.py:3618, 3639-3648, 3816-3820`, `surface_pump_v3.py:1775-1797`):** `_rotor_active(p)` already computes `host_table(p).active[p.rotor_host] & p.rotor_present`; `presence_gated` already ANDs `rotor_present` and `cycle_present` with host patch `membrane_active`; and `_turning_coupled` already locks inactive rotors (`locked_w = (control.rotor_lock > 0.5) | ~_rotor_active(p)`), ensuring `solve_coupled` and `schur_free_elimination` (`overdamped_rotor.py:121`, `MAX_COUPLED_ROTORS = 16` per independent group) produce bitwise `0.0` angular velocity, `0.0` torque, and `0.0` drag heat on dormant slots.
2. **Exact cancellation-free buffered volume-gauge math already exists (`continuum_grid.py:3005-3220`):** `volume_gauge_bridge_pJ` already implements the exact dual-form difference $F_{\text{eq}}(n, \sigma V_0) - F_{\text{eq}}(n, V_0)$ for both monoprotic (`cells.kind.rapid_proton_buffer@1`) and general multi-ligand/multi-binder (`cells.binding.rapid_binding@1`) closures without bulk energy subtraction — it only guards `sigma <= 1.0` (`continuum_grid.py:3026`), which generalizes cleanly to arbitrary $\sigma > 0$.
3. **Exact sum-of-squares fixed-charge capacitance heat already exists (`membrane_insertion.py:485-505`, `pump_composite_adapter.py:1020-1055`):** `heat_eq_squares` proves $H_{\text{cap}} = \frac{1}{2}\sum_k [C_k (V'_k - V_k)^2 + \Delta C_k (V'_k)^2] \ge 0$ manifestly at every ULP on general capacitor networks.
4. **Atomic zero-recompilation live control updates already exist (`live_session.py` `set_controls`):** Updating `coupling_resistance`, `drag`, `propulsion`, and `port_positions` atomically at exchange boundaries already runs with `compile_count == 1`.

---

## 2. Phase A — Continuous Cell Growth (Volume + Membrane Area Expansion) Beside Moving Field-Coupled Rotors & Buffers

### 2.1 Phase A0 Prerequisite: Grounded-Finite Field Refresh & Component-Block Solver

Before any capacitance-changing or mask-changing operator can run on Phase 2b buffered/charged continuum worlds, **R13** (`pump_composite_adapter.py:797, 859-864`) must be lifted cleanly.

#### 2.1.1 Fixing `field_arrays` and `check_field_inputs` for Grounded Finite Components

In `surface_field.py:342-353`, every active capacitor component with `reservoir=False` and one node in `gauge_references` has:
- `fixed[chosen] = True` for `chosen in gauge_nodes`,
- a column in `field_floating_basis`, **and**
- `field_offset_free[col] == False` (the component is grounded, **not** floating!).

A component is truly floating if and only if `np.any(p.field_offset_free)` is `True`. Therefore:

1. **Use `field_gauge_mask` on `@3`'s layout** (boolean array `[outside_capacity]`, already bound from `gauge` in `surface_field.py:316` via `surface_tissue.LAYOUT_TYPE` — all `False` on reservoir-only worlds, zero layout PyTree change).
2. **Generalize `pump_composite_adapter.field_arrays(q, xp=xp)` (`pump_composite_adapter.py:797`):**
   ```python
   gauge_or_res = q.reservoir | q.field_gauge_mask
   fixed = ~active | xp.concatenate((xp.zeros(n, dtype=bool), gauge_or_res))
   ```
   When `q.field_gauge_mask` is all `False` (every existing tissue world), `gauge_or_res` is bitwise identical to `q.reservoir` (**D148 0-diff**).
3. **Generalize `pump_composite_adapter.check_field_inputs(p, nodes)` (`pump_composite_adapter.py:859-864`):**
   Replace `if basis.size and basis.shape[1]:` with:
   ```python
   offset_free = np.asarray(p.field_offset_free, dtype=bool)
   if offset_free.size and np.any(offset_free):
       raise ConfigError(
           "An operator that changes capacitances or activity masks requires every "
           "capacitor component to hold a reservoir or declared gauge reference "
           "(no floating components)"
       )
   ```
   This strictly preserves the refusal of truly floating components while admitting Phase 2b grounded finite `{cell_i, o_i}` components!
4. **Verify `view_capacitor_terms` (`pump_composite_adapter.py:968-1004`):**
   Line 998 sets `held = changed & bound.reservoir`. On a grounded finite port (`reservoir=False, gauge=True`), `held` is `False` (zero spurious electrode charge is booked because $o_p$ has no voltage-clamp electrode; its plate charge $Q_{o_p} = -C_p V_{m,p}$ is carried by real ionic charge and is strictly conserved under $\Delta C_p$!). Let's verify the Gauss identity below (§2.3).

#### 2.1.2 Lifting `FIELD_INPUT_NODE_CAP = 64` via Multi-Gauge Component-Block Refresh

For Phase 2b moving-field worlds, `continuum_field_exchange.py:1570-1629` enforces that every cell component $\{c_i, o_i\}$ is an **isolated grounded two-node component** (one cell $c_i$, one grounded finite continuum port $o_i$ at $\phi_{o_i} \equiv 0$, zero inter-cell junctions or faces between distinct grounded components). For such star/single-patch grounded components (or general decoupled components of size $k_c \ll N$):
- The free-node capacitance matrix $K_{ff}$ is **strictly diagonal** (one scalar entry $K_{c_i, c_i} = \sum_{p \in \text{patches}(c_i)} C_p$ per cell, or small $k_c \times k_c$ blocks if a cell has internal compartments).
- Instead of an $O((2N)^3)$ dense Cholesky refactorization capped at `FIELD_INPUT_NODE_CAP = 64` (32 cells), when `surface_field.is_decoupled_single_cell_multi_gauge` holds (multi-gauge with zero floating components and exactly one active cell + one grounded outside node per component, verified statically at `check_field_inputs` without altering layout PyTree leaves), `refresh_field` eliminates dense Cholesky via **$O(N)$ elementwise diagonal factorization** (`sqrt(diag / scale)`), lifting `FIELD_INPUT_NODE_CAP` cleanly up to `FACTORED_MAX_NODES = 2048` (note: `FactoredLayout` still materializes $(2N)\times(2N)$ factor arrays in $O(N^2)$ memory) while keeping coupled dense tissue meshes capped at 64 and sparse-solver refusal intact!
- **D148 check:** Dense worlds with `nodes <= 64` and `~multi_gauge` execute the exact existing `field_arrays` Cholesky path bit-for-bit.

---

### 2.2 Conserved Physical State & Operator Architecture for Continuous Cell Growth (`cells.operator.cell_growth@1`)

#### 2.2.1 State Variables and Ownership

To avoid duplicating `cells.operator.membrane_entity_state@1`'s existing ledgers and contracts, **Phase A1** introduces a dedicated operator `cells.operator.cell_growth@1` that composes with `cells.operator.membrane_entity_state@1` (reusing its area/capacitance/channel-abundance increments via `ENTITY_WRITES` → `ACCEPTS_WRITES`!) while owning cell volume growth:

| Physical Quantity | State Array / Increment | Units | Owner / View Provider | Ledger |
|---|---|---|---|---|
| Cell volume $V_i(t) = V_{i,0} + \Delta V_i$ | `growth_volume_increment_pL` `[cell]` | $\text{pL}$ | `cells.operator.cell_growth@1` (`VIEW_FIELDS = ("volume",)` when no `osmotic_water`; or writes `volume_increment_pL` into `osmotic_water` when composed in Phase A2) | `growth_volume` |
| Membrane area $A_i(t) = A_{i,0} + \Delta A_i$ | writes `membrane_area_increment_m2` `[membrane]` | $\text{m}^2$ | `cells.operator.membrane_entity_state@1` (`VIEW_FIELDS`) | `membrane_area_entity` |
| Membrane capacitance $C_i(t) = C_{i,0} + \Delta C_i$, with $\Delta C_i = c_{m,k} \Delta A_i$ | writes `membrane_capacitance_increment_F` `[membrane]` | $\text{F}$ | `cells.operator.membrane_entity_state@1` (`VIEW_FIELDS`) | `membrane_capacitance_entity` |
| Channel units $N_j(t) = N_{j,0} + \Delta N_j$ | writes `population_abundance_increment` `[channel]` | units | `cells.operator.membrane_entity_state@1` (`VIEW_FIELDS`) | `population_abundance_entity` |
| Extensive transporter / rotor synthesis (optional Phase A1b) | `cycle_availability` (existing control) or `growth_capacity_increment` | $\text{fmol/s}$ / units | `transporter` control (Phase A1a keeps `rotor_count` & `cycle_capacity_fmol_s` constant during growth or modulated via `cycle_availability`; see §2.2.3) | `growth_work`, `growth_heat` |
| Cumulative reversible volume-dilution work | `growth_volume_work_pJ` `[cell]` | $\text{pJ}$ | `cells.operator.cell_growth@1` | composite `energy` |
| Cumulative electrostatic capacitance relaxation heat (or work) | `growth_cap_heat_pJ` `[membrane]` (or `growth_cap_work_pJ`) | $\text{pJ}$ | `cells.operator.cell_growth@1` | composite `energy` |

#### 2.2.2 Growth Rate Laws & Geometry Parameterization

Each active cell $i$ declares a growth law driving $(\dot V_i, \dot A_i)$ at each Strang half-step $h$ (all rates strictly $\ge 0$ in Phase A1; reversible shrinkage / retrieval is deferred to `membrane_trafficking` or Phase A2 osmotic water):

1. **Scheduled / Live-Modulated Volume & Area Rates (Primary Phase A1 mode):**
   - Controls: `growth_volume_rate_pL_s` ($\dot V_i \ge 0$) and either explicit `growth_area_rate_m2_s` ($\dot A_i \ge 0$) or **geometry-coupled area** derived analytically from $V_i$:
     - **Rod / spherocylinder growth at constant radius $R_i$** (canonical bacterial elongation: $V = \pi R^2 L_{\text{cyl}} + \frac{4}{3}\pi R^3$, $A = 2\pi R L_{\text{cyl}} + 4\pi R^2$):
       $$\frac{dA_i}{dV_i} = \frac{2}{R_i} \implies \Delta A_i = \frac{2}{R_i}\,\Delta V_i, \qquad \Delta L_i = \frac{\Delta V_i}{\pi R_i^2}.$$
       Note that $\Delta A_i / \Delta V_i = 2/R_i$ is **exact** (linear, zero quadrature error for finite $\Delta V_i$!) and yields the instantaneous body length $L_i(t) = L_{i,0} + \Delta V_i / (\pi R_i^2)$ needed for hydrodynamic drag scaling (§2.5)!
     - **Isotropic sphere growth** ($A(V) = (36\pi)^{1/3} V^{2/3}$): exact endpoint increment $\Delta A_i = (36\pi)^{1/3}[(V_i + \Delta V_i)^{2/3} - V_i^{2/3}]$ (exact, no linearization drift!).
   - Both $\dot V_i$ and $\dot A_i$ are zeroed on inactive/dormant cells (`view.active[i] == False`).
   - **Live control compatibility (`LiveMotorSession`):** `growth_volume_rate_pL_s` (and optional `growth_area_rate_m2_s`) are standard piecewise-constant right-continuous controls (like `rotor_drag_gamma`), so `LiveMotorSession` can modulate growth rate online from metabolic readouts (e.g., ATP/ADP ratio or carbon uptake rate) at any exchange boundary without recompilation (`compile_count == 1`), while exact replay is preserved in `export_replay_spec`!
2. **Metabolically Coupled Growth Mode (Optional Phase A1+ / FR-89 integration):**
   - Rather than coupling driven non-passive reactions inside `cells.operator.local_species_reactions@1` (which `buffered_proton_composition.py:149-155` currently refuses beside rotors), metabolic coupling in Phase A1 operates cleanly in two ways:
     - **Online (zero new engine reaction laws):** `LiveMotorSession` reads intracellular metabolite concentrations/fluxes at each exchange boundary `step_index % K_exch == 0` and updates `growth_volume_rate_pL_s` via `set_controls` (exact conservation; zero change to FR-89 passive-reaction admission).
     - **Closed-form biosynthetic reaction (Phase A1+ follow-up):** Admit an explicit electroneutral passive/ATP-hydrolysis-coupled biomass reaction in `ExtendedLocalSpeciesReactions` (all stoichiometric charge sums $\sum_s \nu_s z_s = 0$, standard free energy in registry) where $\dot V_i$ is driven by biomass accumulation — still strictly obeying `passive_reactions_refusal` once its volume-changer check admits `cells.operator.cell_growth@1` (§2.4.4).

#### 2.2.3 Channel, Transporter, and Rotor Abundance Behavior Under Growth

- **Channels (`cells.operator.membrane_entity_state@1`):** `channel_abundance` (`membrane_state.py:159-176`) is already computed as $a_0 (A_0 / A) + \Delta N / (A \rho_{\text{ref}})$. Setting channel insertion density $\rho_{\text{ins}, j} = 0$ keeps channel unit count $N_j$ strictly constant (surface dilution as $A_0 / A$); setting $\rho_{\text{ins}, j} > 0$ inserts $\Delta N_j = \rho_{\text{ins}, j} \Delta A_k$ units at constant surface density.
- **Transporters (`cycle_capacity_fmol_s`) and Rotors (`rotor_count`):** In `transporter.py`, both are extensive per-patch totals (not multiplied by `membrane_area`). During Phase A1 continuous growth:
  - Total `cycle_capacity_fmol_s` and `rotor_count` remain constant (physically: fixed motor count while cell elongates, or scaled via existing `cycle_availability` control if total pump abundance tracks surface area).
  - If rotor synthesis during growth is needed (e.g., growing from 1 flagellum to 2 before division), `rotor_count` can be promoted to a `VIEW_FIELDS` quantity (`rotor_count_increment`) or stepped at division; keeping `rotor_count` constant during Phase A1 and splitting integer/fractional `rotor_count` (or doubling pre-division via an explicit biosynthesis control) avoids modifying `_rotor_values` in Phase A1.

---

### 2.3 Two-Plate Charge Conservation, Fixed-Charge Dilution, and Exact Electrostatic Capacitance Work vs Heat

#### 2.3.1 Exact Two-Plate Charge Conservation ($Q_{c,i} + Q_{o,i} = 0$) & Fixed-Charge Dilution

In a Phase 2b moving-field world, each active cell $i$ and its finite grounded continuum port $o_i$ (`reservoir=False`, `gauge_reference=o_i`, $\phi_{o_i} \equiv 0$) form an isolated electrical component with total charges:
$$Q_{c,i}(t) = Q_{\text{fix},i} + F \sum_s z_s n_{s,c_i}(t), \qquad Q_{o,i}(t) = Q_{\text{fix},o_i} + F \sum_s z_s n_{s,o_i}(t), \qquad Q_{c,i}(t) + Q_{o,i}(t) = 0.$$

Crucial verification of **fixed-charge dilution during volume growth**:
- In `@3` (`surface_pump_v3`), background fixed charge $Q_{\text{fix},i} = F \cdot n_{\text{fix},i}$ is stored as an **extensive charge** (Coulombs, bundled into `initial_cell_charge_C`), **not** as a fixed concentration!
- Therefore, when cell volume expands $V_i \to V_i + \Delta V_i$ at fixed solute inventories $n_{s,c_i}$, the fixed-charge **amount** $Q_{\text{fix},i}$ is strictly invariant ($\Delta Q_{\text{fix},i} = 0$), while its effective intracellular **concentration** dilutes automatically as $c_{\text{fix},i}(t) = n_{\text{fix},i} / V_i(t) \propto V_i(t)^{-1}$.
- Consequently, $Q_{c,i}(t)$ and $Q_{o,i}(t) = -Q_{c,i}(t)$ are **strictly conserved to 0.0 C** across both the volume-growth and membrane-area-expansion half-steps!
- **Invariant guard:** If a future biosynthetic growth law synthesizes new anionic macromolecules ($\Delta Q_{\text{fix},i} \neq 0$), it MUST simultaneously draw balancing counter-ions from the same compartment ($\Delta Q_{\text{fix},i} + F \sum_s z_s \Delta n_{s,c_i} = 0$) so that net component charge remains identically zero.

#### 2.3.2 Exact Electrostatic Energy Change Under $C_i \to C_i + \Delta C_i$

Consider a single capacitance-expansion half-step $C_i \to C'_i = C_i + \Delta C_i$ ($\Delta C_i = c_m \Delta A_i \ge 0$) at fixed free-node ionic inventories ($Q_{c,i}$ fixed, $Q_{o,i} = -Q_{c,i}$ fixed, zero transmembrane ion transport during the growth half-step).

1. **Exact potential shift and zero image charge:**
   $$V_{m,i} = \frac{Q_{c,i}}{C_i}, \qquad V'_{m,i} = \frac{Q_{c,i}}{C'_i} = V_{m,i}\,\frac{C_i}{C'_i}, \qquad \delta_{c,i} = V'_{m,i} - V_{m,i} = -V_{m,i}\,\frac{\Delta C_i}{C'_i}.$$
   Checking the outside grounded port $o_i$ ($\phi_{o_i} \equiv 0$, `fixed[n + o_i] = True`, `reservoir[o_i] = False`):
   $$Q'_{o,i} = -C'_i V'_{m,i} = -C'_i \left(\frac{C_i}{C'_i} V_{m,i}\right) = -C_i V_{m,i} = Q_{o,i} \implies \Delta Q_{o,i} = 0!$$
   In `pump_composite_adapter.fixed_charge_change` (`pump_composite_adapter.py:1046-1047`), `(K' delta + dk)[n + o_i] = (-C'_i)(-V_{m,i} \Delta C_i / C'_i) - \Delta C_i V_{m,i} = 0$ identically! Zero electrode current is required or booked.

2. **Exact electrostatic free-energy change (general network & single-patch):**
   $$\Delta U_{\text{cap},i} = \frac{1}{2} C'_i (V'_{m,i})^2 - \frac{1}{2} C_i V_{m,i}^2 = \frac{Q_{c,i}^2}{2}\left(\frac{1}{C'_i} - \frac{1}{C_i}\right) = -\frac{Q_{c,i}^2\,\Delta C_i}{2 C_i C'_i} = -\frac{1}{2}\,\Delta C_i\,V_{m,i} V'_{m,i} \le 0.$$
   For any general grounded/reservoir network $K' = K + \Delta K$ with fixed-node potentials $\phi_b$ unchanged ($\delta_b = 0$) and free-node charges fixed ($K'_{ff}\phi'_f + K'_{fb}\phi_b = q_f$), algebraic rearrangement yields the **exact cancellation-free sum-of-squares identity** (generalizing `membrane_insertion.py:501` `heat_eq_squares`):
   $$-\Delta U_{\text{cap}} + \sum_{h \in \text{reservoir}} \phi_h \Delta Q_{\text{image},h} = \frac{1}{2} \sum_{k} \left[C_k (V'_k - V_k)^2 + \Delta C_k (V'_k)^2\right] \ge 0.$$
   For an isolated grounded finite port ($\phi_{o_i} = 0$, $\Delta Q_{\text{image}} = 0$), every term reduces to:
   $$-\Delta U_{\text{cap},i} = \frac{1}{2}\Bigl[C_i (V'_{m,i} - V_{m,i})^2 + \Delta C_i (V'_{m,i})^2\Bigr] = \frac{Q_{c,i}^2\,\Delta C_i}{2 C_i C'_i} \ge 0.$$

3. **Critical Thermodynamic Distinction — Irreversible Relaxation Heat ($H_{\text{cap}}$) vs Reversible Electromechanical Work ($W_{\text{cap}}$):**
   Take the continuous-time limit ($N$ sub-steps of $\Delta C / N \to 0$):
   - The second-order voltage-relaxation term vanishes: $\sum_{m=1}^N \frac{1}{2} C_m (\Delta V_m)^2 = O(1/N) \to 0$.
   - The first-order term **does not vanish**:
     $$\sum_{m=1}^N \frac{1}{2}\frac{\Delta C}{N} V_m^2 \longrightarrow \int_{C_0}^{C_1} \frac{1}{2} V(C)^2\,dC = \frac{Q^2}{2}\left(\frac{1}{C_0} - \frac{1}{C_1}\right) = -\Delta U_{\text{cap}} > 0.$$
   Physically, inserting uncharged dielectric lipid into an electric field lowers electrostatic energy at first order ($dU = -\frac{1}{2} V_m^2\,dC = -\frac{1}{2} c_m V_m^2\,dA < 0$: the **Lippmann / Maxwell-stress electrocompression effect**, effective surface tension reduction $\Delta \gamma_{\text{elec}} = -\frac{1}{2} c_m V_m^2$). The 1st-law energy ledger therefore admits two exact, cleanly separated accounting modes (declared explicitly on `cells.operator.cell_growth@1`):
   - **Mode 1 — Passive lipid insertion (`capacitance_accounting = "dissipated_heat"`, recommended default, matching `cells.operator.scheduled_membrane_insertion@2`):** No explicit mechanical surface-tension work store is coupled; the released electrostatic energy dissipates into the thermal bath as manifestly non-negative heat:
     $$H_{\text{cap}} = \frac{1}{2} \sum_k \Bigl[C_k (V'_k - V_k)^2 + \Delta C_k (V'_k)^2\Bigr] \ge 0, \qquad W_{\text{cap}} = 0.$$
     Satisfies D246 ruling 3 ($H \ge 0$ at every ULP) and matches `cells.operator.scheduled_membrane_insertion@2` verbatim.
   - **Mode 2 — Reversible electromechanical actuator (`capacitance_accounting = "electromechanical_work"`):** When the user models membrane area expansion against a coupled surface-tension / cell-wall actuator, the finite-step electrostatic energy change is split into exact signed Maxwell-stress work extracted by the expansion actuator plus zero (or $O(\Delta C^2)$ discretization) heat:
     $$W_{\text{cap}} = -\frac{1}{2}\sum_k \Delta C_k V_k V'_k = \Delta U_{\text{cap}} \le 0 \quad (\text{exact step-wise reversible}), \qquad H_{\text{cap}} = 0,$$
     or in midpoint-work form $W_{\text{cap}}^{\text{rev}} = -\frac{1}{2}\sum_k \Delta C_k (V'_k)^2$ with step-discretization heat $H_{\text{cap}}^{\text{disc}} = \frac{1}{2}\sum_k C_k (V'_k - V_k)^2 \ge 0$ (which vanishes as $O(\Delta t)$ under refinement!).

   **Recommendation:** Default to **Mode 1 (`dissipated_heat`)** in Phase A1 (zero ambiguity with `cells.operator.scheduled_membrane_insertion@2`, exact nonnegative sum of squares), while exposing the exact diagnostic readout `cap_electromechanical_work_equiv_pJ = -H_cap` (and optional Mode 2 if a coupled membrane-tension store is added later). In both modes, `view_capacitor_terms` closes the composite energy ledger to rounding ($< 10^{-12}\text{ pJ}$) with zero bulk energy subtraction!

---

### 2.4 Exact Volume-Coupled Buffered Intracellular Free Energy $S_c(n, V)$, Osmolarity, and FR-89 Reaction Composition

This is the single most subtle thermodynamic seam in Phase A (**R5, R7, R8, R9**).

#### 2.4.1 Exact Free Energy $F_{\text{eq}}(n, V)$ and the Envelope Theorem for Buffered Osmotic Pressure

For a cell compartment $i$ of current volume $V_i > 0$ containing:
- unheld solute amounts $n_{u,i}$ ($u \in \mathcal{U}$),
- total buffered ligand amounts $n_{L,\ell,i}$ ($\ell \in \mathcal{L}$, e.g., total protons $H_{\text{tot}}$ in `cells.kind.rapid_proton_buffer@1` or general ligands in `cells.binding.rapid_binding@1`),
- total binder amounts $n_{B,b,i}$ ($b \in \mathcal{B}$, e.g., buffer sites $B_b$),
- impermeant osmolyte amount $n_{\text{imp},i}$ (if any),

the chemical equilibrium speciation minimizes the total ideal-solution free energy over all micro-species (free ligands $x_\ell V_i$ and binder forms $c_{b,f} V_i$) subject to the conservation constraints $x_\ell V_i + \sum_{b,f} \nu_{b,f,\ell} c_{b,f} V_i = n_{L,\ell,i}$ and $\sum_f c_{b,f} V_i = n_{B,b,i}$:
$$F_{\text{eq}}(n_i, V_i) = \underbrace{F_{\text{ideal}}(n_i; V_i)}_{\text{ideal mixing on totals}} + \underbrace{S_c(n_i; V_i)}_{\text{binding speciation excess}}.$$

Writing $u_\ell = \ln x_\ell$ and the binder partition function $P_b(u) = \sum_f \beta'_{b,f} \exp(\nu_{b,f}\cdot u)$ (where in `cells.kind.rapid_proton_buffer@1`, $P_b(u) = 1 + h / K_b$ with $h = e^{u_H}$), the equilibrium free energy in dual form is:
$$F_{\text{eq}}(n_i, V_i) = 10^{-3} R T \left[ \sum_{u \in \mathcal{U}} n_{u,i}\!\left(\ln\frac{n_{u,i}}{V_i} - 1\right) + \sum_{\ell \in \mathcal{L}} \bigl(n_{L,\ell,i} u_\ell - V_i x_\ell\bigr) + \sum_{b \in \mathcal{B}} n_{B,b,i}\!\left(\ln\frac{n_{B,b,i}}{V_i} - 1 - \ln P_b(u)\right) \right] + \sum_\alpha n_\alpha \mu_\alpha^{\circ'}.$$

Differentiating with respect to $V_i$ at fixed conserved totals $(n_u, n_L, n_B)$ and applying the **envelope theorem** ($\partial F / \partial u_\ell = n_{L,\ell} - V_i x_\ell - \sum_b n_{B,b} \partial \ln P_b / \partial u_\ell \equiv 0$ at equilibrium!):
$$\frac{\partial F_{\text{eq}}(n_i, V_i)}{\partial V_i}\bigg|_{n_i} = -10^{-3} R T \left(\sum_{u \in \mathcal{U}} \frac{n_{u,i}}{V_i} + \sum_{\ell \in \mathcal{L}} x_\ell(n_i, V_i) + \sum_{b \in \mathcal{B}} \frac{n_{B,b,i}}{V_i} + \frac{n_{\text{imp},i}}{V_i}\right) = -10^{-3}\,\Pi_{\text{buf},i}(n_i, V_i)!$$

**Physical insight (why `species_registry.py:2521` refused `cells.operator.ideal_osmosis_linear_compliance_water@1`):**
- Every bound complex $HB$ is **one** osmotically active particle, already counted inside the total binder concentration $B_b = n_{B,b}/V_i = c_{b,\text{free}} + c_{b,\text{bound}}$.
- Adding total ligand concentration $H_{\text{tot}} = n_{L,H}/V_i = x_H + \sum_b c_{b,\text{bound}}$ counts every bound proton **twice**!
- The exact buffered osmolarity replaces $H_{\text{tot}}$ with the **free** ligand concentration $x_H$ (returned by `stage_read`), giving $\Pi_{\text{buf},i} = R T (\sum_{u} C_u + \sum_\ell x_\ell + \sum_b B_b + C_{\text{imp}})$ in $\text{Pa} = \text{J}/\text{m}^3$ (concentrations in $\text{mM} = \text{fmol}/\text{pL} = \text{mol}/\text{m}^3$) — which satisfies the exact Maxwell relation $\partial F_{\text{eq}} / \partial V = -10^{-3}\,\Pi_{\text{buf}}$ ($\text{pJ}/\text{pL}$, since $1\,\text{Pa}\cdot 1\,\text{pL} = 10^{-3}\,\text{pJ}$) identically!

#### 2.4.2 Exact Cancellation-Free Change $\Delta F_{\text{eq}}(n, V_1 \to V_2)$ for Arbitrary $\sigma = V_2 / V_1 > 0$

Evaluating $F_{\text{eq}}(n_i, V_2) - F_{\text{eq}}(n_i, V_1)$ by subtracting two bulk free energies loses $O(\epsilon_{\text{mach}} F_{\text{bulk}})$ digits when $|\Delta V / V| \ll 1$. Instead, subtracting the dual forms analytically with $\sigma \equiv V_2 / V_1 > 0$ (allowed to be $> 1$ for growth **and** $< 1$ for shrinkage/division!) and $d_\ell \equiv u_{2,\ell} - u_{1,\ell} = \ln(x_{2,\ell} / x_{1,\ell})$ yields the **exact cancellation-free identity**:
$$\Psi_{\text{cell}}(n_i;\, V_1 \to V_2) \equiv F_{\text{eq}}(n_i, V_2) - F_{\text{eq}}(n_i, V_1)$$
$$= 10^{-3} R T \left[ -\left(\sum_{u \in \mathcal{U}} n_{u,i}\right)\ln\sigma + \sum_{\ell \in \mathcal{L}} \Bigl(n_{L,\ell,i}\, d_\ell - V_1 x_{1,\ell}\,\operatorname{expm1}(d_\ell + \ln\sigma)\Bigr) - \sum_{b \in \mathcal{B}} n_{B,b,i}\Bigl(\ln\sigma + \Delta\ln P_b\Bigr) \right],$$
where for small shifts ($|d| < 0.5$):
- In `cells.kind.rapid_proton_buffer@1` (monoprotic, $p_{1,b} = h_1 / (h_1 + K_b)$):
  $$\Delta\ln P_b = \operatorname{log1p}\!\bigl(p_{1,b}\,\operatorname{expm1}(d_H)\bigr).$$
- In `cells.binding.rapid_binding@1` (general multi-ligand/multi-binder, form probabilities $p_{1,b,f}$, shift $s_{b,f} = \nu_{b,f}\cdot d$):
  $$\Delta\ln P_b = \operatorname{log1p}\!\left(\sum_f p_{1,b,f}\,\operatorname{expm1}(s_{b,f})\right).$$

**Properties of $\Psi_{\text{cell}}(n_i; V_1 \to V_2)$:**
1. Identically `0.0` (bitwise) when $V_2 = V_1$ ($\sigma = 1 \implies d = 0, \ln\sigma = 0, \Delta\ln P_b = 0$).
2. Every term is strictly $O(|\ln\sigma|)$ — **zero bulk subtraction**, machine-exact from $\Delta V / V = 10^{-15}$ up to $10\times$ expansion!
3. Identical algebra to `continuum_grid.volume_gauge_bridge_pJ` (`continuum_grid.py:3005-3130`), generalized simply by replacing `sig_ok = (sigma > 0) & (sigma <= 1.0)` at line 3026 with `sig_ok = (sigma > 0)` (plus existing log-concentration overflow guards `c0_in_range & c1_in_range`) and taking per-cell volumes `(v1_c, v2_c)` rather than scalar `v_vox`. We extract this into a single shared helper `buffered_volume_change_pJ(n_sc, v1_c, v2_c, temperature_K, bp, *, xp)` used by both `continuum_grid.py` and `cell_growth.py`!
4. **Exact path-independence:** Because $\Psi_{\text{cell}}$ is an exact potential difference $F_{\text{eq}}(n, V_2) - F_{\text{eq}}(n, V_1)$, taking $N$ half-steps at fixed $n$ telescopes identically to $\Psi_{\text{cell}}(n; V_0 \to V_N) = -10^{-3}\int_{V_0}^{V_N} \Pi_{\text{buf}}(n, V)\,dV$ (in $\text{pJ}$, with $\Pi_{\text{buf}}$ in $\text{Pa}$ and $V$ in $\text{pL}$) to machine precision!

#### 2.4.3 Closing the Composite Energy Ledger Without Modifying `@3` or `proton_buffer.ledger_terms` (Resolving R7!)

Look closely at what `pump_composite._ledgers` (`pump_composite.py:2823-2830`) currently computes on the **declared** layout `p` (volumes $V_{i,0}$):
- `@3`'s `balances` (`surface_pump_v3.py`) evaluates ideal mixing at $V_{i,0}$: $\Delta F_{\text{ideal}}(n_0 \to n; V_0)$.
- `proton_buffer.ledger_terms` (`proton_buffer.py:821-835`) evaluates speciation at $V_{i,0}$: $\Delta S_c(n_0 \to n; V_0)$.
- Their sum is $F_{\text{eq}}(n, V_0) - F_{\text{eq}}(n_0, V_0)$ — the equilibrium free-energy change evaluated at the **declared** volume $V_0$, missing the exact gauge difference between $V(t)$ and $V_0$!

Adding `cells.operator.cell_growth@1`'s exact volume-gauge bridge term in `cell_growth.ledger_terms`:
$$\Delta F_{\text{stored, cell } i}(t) = \underbrace{\Bigl[F_{\text{eq}}(n_i(t), V_{i,0}) - F_{\text{eq}}(n_{i,0}, V_{i,0})\Bigr]}_{\text{@3 balances + proton\_buffer.ledger\_terms}} + \underbrace{\Psi_{\text{cell}}\!\bigl(n_i(t);\, V_{i,0} \to V_i(t)\bigr)}_{\text{cell\_growth.ledger\_terms}} \equiv F_{\text{eq}}\!\bigl(n_i(t), V_i(t)\bigr) - F_{\text{eq}}\!\bigl(n_{i,0}, V_{i,0}\bigr)!$$

**Verify telescoping across EVERY half-step of Strang splitting!**
Over one full time step $t \to t + h$, split into:
1. **Growth half-step 1 ($h/2$):** $n$ held fixed; $V_i \to V_i'$, $A_i \to A_i'$, $C_i \to C_i'$.
   - Exact stored chemical free-energy change: $\Delta F_{\text{eq}} = \Psi_{\text{cell}}(n_i; V_i \to V_i')$.
   - Booked into `growth_volume_work_pJ` (exact reversible dilution work $W_{\text{vol}} = \Psi_{\text{cell}}(n_i; V_i \to V_i') < 0$ for expansion — or against compliance elastic energy $\Delta E_{\text{wall}}$ if compliance is declared).
   - Exact electrostatic capacitance change: $\Delta U_{\text{cap}} = -H_{\text{cap}}$ booked via `growth_cap_heat_pJ` (Mode 1) or `growth_cap_work_pJ` (Mode 2).
   - Residual of growth half-step: **0.0 pJ (exact to rounding)**!
2. **Reactions half-step 1 ($h/2$, FR-89 `ExtendedLocalSpeciesReactions`):** $V_i'$ held fixed; $n \to n'$.
   - `species_reactions` reads `view.volume` = $V_i'$ (`SCOPED_READS["volume"] = Read("current", "split")` already at `species_reactions.py:2095`!) and computes `_buffer_energy_change` (`species_reactions.py:1534-1566, 3063-3081`) at constant `net.volume = V_i'`.
   - Exact chemical change: $F_{\text{eq}}(n', V_i') - F_{\text{eq}}(n, V_i') = -H_{\text{rxn}} + W_{\text{rxn}}$.
   - Residual of reaction half-step: **0.0 pJ (exact to rounding)**!
3. **Inner transport + rotor IMEX step ($h$, `@3` + `transporter` + `proton_buffer.stage_read`):** $V_i', A_i', C_i'$ held fixed via `view`; $n' \to n''$.
   - `imex_step` (`pump_composite.py:2092, 2105`) passes `view` (current $V_i'$, current $C_i'$) to `@3` and `proton_buffer.stage_read`!
   - Thus every chemical potential $\mu_s(n, V_i')$, every free proton concentration $h(n, V_i')$, every rotor PMF drive $\Delta\tilde\mu_{H^+}$, and every membrane potential $V_{m,i} = Q_{c,i}/C_i'$ uses the **exact current** $(V_i', C_i')$!
   - Exact chemical + electrical + rotor change at fixed $(V_i', C_i')$: closed by `@3`'s own dissipation/work + trapezoid heat!
4. **Reactions half-step 2 ($h/2$) & Growth half-step 2 ($h/2$):** symmetric Strang mirror; exact closure.
5. **Continuum exchange event (at `step_index % K_exch == 0`):** updates exterior port $o_i$ at fixed $V_{o_i} = \sigma_i V_{\text{vox}}$ without touching cell volume $V_i$; exterior ledger closes identically via `continuum_field_exchange`!

Notice how the telescoping sum over ALL five sub-steps equals the exact physical $F_{\text{eq}}(n(T), V(T)) - F_{\text{eq}}(n(0), V(0)) + \frac{1}{2}\sum C(T) V_m(T)^2 - \frac{1}{2}\sum C(0) V_m(0)^2$, matching `@3 balances + proton_buffer.ledger_terms + cell_growth.volume_gauge_bridge + view_capacitor_terms` to **$O(\epsilon_{\text{mach}})$** — with **ZERO edits** to `@3`'s inner equations or `proton_buffer.ledger_terms` (strict D148 static absence!).

*Numerical precision note (change-scale evaluation):* When $n_i(t)$ is large and $V_i(t) \approx V_{i,0}$, $\Psi_{\text{cell}}(n_i(t); V_{i,0} \to V_i(t))$ is ALREADY strictly $O(|\ln(V_i/V_{i,0})|)$, so there is no bulk subtraction at small growth; and if $V_i$ grows by $2\times$, its magnitude is physically $O(n_i RT \ln 2)$, which matches `growth_volume_work_pJ` to $O(\epsilon_{\text{mach}} \cdot \text{steps})$ (bounded cleanly by `mag_p` returned alongside `psi_p` in `buffered_volume_change_pJ`).

#### 2.4.4 Lifting Reaction & Buffer Volume-Changer Refusals (R5, R8, R9, R14)

- **Phase A1 (`cells.operator.cell_growth@1` beside rotors, buffers, FR-89 reactions, continuum):**
  - `pump_composite.py:339-387` (`ROTOR_ADMITTED` / `rotor_errors`): admit `cells.operator.membrane_entity_state@1` + `cells.operator.cell_growth@1` via a guarded predicate `cell_growth.admitted_beside_rotors(spec, decl)` (requiring IMEX CPU solver, grounded finite/reservoir components, and Phase 2b electrolyte if paired with charged continuum ports).
  - `buffered_proton_composition.py:90-118, 146-148`: exempt `cells.operator.cell_growth@1` (which provides `"volume"` only on cells and closes $\Psi_{\text{cell}}$ in its own Strang half-step) from `_volume_changing_operator` refusal.
  - `species_common.py:352, 360-394`: expand `VOLUME_CHANGERS_ADMITTED = (WATER, CELL_GROWTH)` when cell-only volume changes run in split half-steps.
  - `continuum_field_exchange.py:1877-1883, 1954-1967`: distinguish **intracellular** `"volume"` providers (like `cells.operator.cell_growth@1`, which do NOT touch `"extracellular_volume"` or continuum voxels!) from `"extracellular_volume"` providers; admit cell-only `"volume"` providers beside `cells.operator.continuum_field_exchange@1` (subject to the dilute-suspension validity bound in §2.6).
- **Phase A2 (Buffered osmotic water + dynamic area):**
  - Lift `species_registry.py:2521-2526` for `cells.operator.ideal_osmosis_linear_compliance_water@2` (or buffered-mode `@1`) by computing $\Pi_{\text{buf},i}$ from `stage_read` free ligand concentrations $x_\ell$ plus total binder concentrations $B_b$ and unheld solutes $C_u$, and booking the exact buffered osmotic work/heat using `buffered_volume_change_pJ`.
  - Lift `osmotic_water.py:501` (`CONFLICTS_VIEW = ("membrane_area",)`) by replacing bound `conductance_pL_per_Pa_s` with `1e15 * view.membrane_area * p.water_permeability_m_per_Pa_s` when `membrane_area` is provided by `cells.operator.membrane_entity_state@1`.
  - When composed with `cells.operator.continuum_field_exchange@1`, keep the exterior continuum port volume fixed at $\sigma_p V_{\text{vox}}$ (dilute-suspension water reservoir: exterior port supplies/absorbs water at $\Pi_{\text{buf},o_p}$ without shrinking the 3D grid voxel, booking $-10^{-3}\,\Pi_{\text{buf},o_p}\,\Delta V_i$ in $\text{pJ}$ as exterior solvent-reservoir work, matching `osmotic_water.py:10`).

---

### 2.5 Hydrodynamic Drag and `GrandResistanceCoupling` Scaling in `LiveMotorSession`

As a motile microbe elongates during continuous growth (e.g., rod length $L_i(t) = L_{i,0} + \Delta V_i / (\pi R_i^2)$ at constant radius $R_i$, aspect ratio $p_i(t) = L_i(t) / (2 R_i)$ growing from $p \approx 2$ to $p \approx 4$ before division), its low-Reynolds-number body mobility drops substantially:

1. **Closed-form spherocylinder body resistance $R_{BB,i}(L_i, R_i; \eta)$** (Tirado & García de la Torre 1979, 1980 diameter-based cylinder Stokes resistance in viscosity $\eta$ with diameter-based aspect ratio $p = L / (2R)$, evaluated on the host at each exchange boundary `step_index % K_exch == 0`):
   - **Exact isotropic Stokes sphere limit** at $L = 2R$ ($|p - 1| \le 10^{-12}$):
     $\gamma_{\parallel} = \gamma_{\perp} = 6\pi \eta R$, $\gamma_{r,\parallel} = \gamma_{r,\perp} = 8\pi \eta R^3$ (strictly invariant under any unit body axis).
   - **Tirado & García de la Torre cylinder correlation range** $p = L / (2R) \in [2, 30]$ (with $10^{-12}$ endpoint tolerance):
     - Longitudinal drag $\gamma_{\parallel}(L, R) = \frac{2\pi \eta L}{\ln p - 0.207 + 0.980/p - 0.133/p^2}$,
     - Transverse drag $\gamma_{\perp}(L, R) = \frac{4\pi \eta L}{\ln p + 0.839 + 0.185/p + 0.233/p^2}$,
     - Cylinder axial roll rotational drag $\gamma_{r,\parallel}(L, R) = 4\pi \eta R^2 L$,
     - Pitch/yaw rotational drag $\gamma_{r,\perp}(L, R) = \frac{\pi \eta L^3}{3[\ln p - 0.662 + 0.917/p - 0.050/p^2]}$.
   - **Domain refusal:** Aspect ratios outside $\{p = 1\} \cup [2, 30]$ (i.e. $L < 2R$, $1 < p < 2$, or $p > 30$) are refused fail-closed with `ConfigError`.
2. **Coupled Grand Resistance Matrix Update (`GrandResistanceCoupling`):**
   Given body block $R_{BB,i}(L_i, R_i) \in \mathbb{R}^{6\times 6}$, shaft-body coupling $R_{BW,i} \in \mathbb{R}^{6\times G_i}$, and shaft-shaft block $R_{WW,i} \in \mathbb{R}^{G_i\times G_i}$ (all SPD), the equilibrated effective rotor resistance seen by the engine's `overdamped_rotor.solve_coupled` is the exact Schur complement:
   $$R_{\text{eff},i}(t) = R_{WW,i} - R_{BW,i}^T R_{BB,i}(L_i(t), R_i(t))^{-1} R_{BW,i} \succ 0.$$
   Notice that increasing $R_{BB,i}(L_i)$ **increases** $R_{\text{eff},i}$ monotonically (a longer, heavier cell body counter-rotates less, so the flagellar motor sees a slightly stiffer effective load, while the swimming speed $U_i = -R_{BB,i}^{-1} R_{BW,i} \omega_i$ decreases proportionally to $1/\gamma_{\parallel}(L_i)$!).
3. **Zero-Recompilation Execution in `LiveMotorSession` (`compile_count == 1`):**
   - `LiveMotorSession.set_controls` **already** accepts atomic simultaneous updates of `coupling_resistance` (or `drag`), `propulsion` (new `GrandResistanceCoupling` with updated $R_{BB,i}(t)$), `port_positions`, and (new in Phase A1) `growth_rates` at any exchange boundary `step_index % K_exch == 0`!
   - `_validate_propulsion_against_loads` (`live_session.py:1913-1994`) automatically verifies SPD and exact Schur-complement parity $R_{\text{eff},i} = R_{\text{engine},i}$ before committing.
   - Because `rotor_resistance_matrix_ctrl` and `growth_volume_rate_pL_s` are standard device control arrays of fixed shape, `compile_count` stays strictly `1` across the entire growth trajectory!
   - **Helper API (optional convenience in `live_session.py` or driver utility):** Provide a pure deterministic helper `spherocylinder_grand_resistance(length_m, radius_m, viscosity_Pa_s, flagellar_blocks)` so drivers don't hand-code Stokes tensors, keeping pure continuum/hydrodynamic geometry separate from the ODE/IMEX kernel.

---

### 2.6 Port Staging Boundary: Fixed-Voxel Dilute Continuum vs Excluded-Volume Fluid Displacement

A critical physical boundary must be stated explicitly:

- **Phase A/B model (Fixed-Voxel Dilute Continuum Approximation):**
  - Each active cell $i$ interacts with the 3D continuum grid solely through its moving stencil footprint $\{w_{i,\mathbf{v}}\}$ (`cells.operator.continuum_field_exchange@1`).
  - Growing cell $i$'s intracellular volume $V_i(t)$ does **not** subtract from the exterior grid voxel volume $V_{\text{vox}}$ or generate advective fluid displacement $\nabla \cdot \mathbf{u} \neq 0$.
  - **Quantitative validity regime:** Define the local cellular volume fraction in voxel $\mathbf{v}$:
    $$\phi_{\text{vol}}(\mathbf{v}, t) \equiv \frac{1}{V_{\text{vox}}} \sum_{i:\,\text{active}(i)} w_{i,\mathbf{v}}(t)\,V_i(t).$$
    For a typical bacterial cell ($V_i \approx 1\text{–}5\,\text{fL} = 10^{-3}\text{–}5\times 10^{-3}\,\text{pL}$) in a continuum voxel of side $\Delta x = 5\text{–}10\,\mu\text{m}$ ($V_{\text{vox}} = 0.125\text{–}1.0\,\text{pL}$), $\phi_{\text{vol}} \approx 10^{-3}\text{–}4\times 10^{-2} \ll 1$, so neglecting fluid displacement introduces $< 1\text{–}4\%$ exterior concentration error while keeping grid diffusion linear, volume-preserving, and FFT/stencil fast.
  - **Runtime guard & diagnostic:** `cells.operator.continuum_field_exchange@1` + `cells.operator.cell_growth@1` expose `max_voxel_volume_fraction` as an observable diagnostic and declare a configurable refusal cap `max_dilute_volume_fraction` (default `0.10`, failing closed if dense packing invalidates the point/stencil approximation!).
- **Explicitly Deferred (Future Phase C — Excluded-Volume Continuum):**
  - Variable fluid porosity $\varepsilon(\mathbf{v}, t) = 1 - \phi_{\text{vol}}(\mathbf{v}, t)$, Stefan-flow / Stokes-Darcy displaced fluid velocity, and cell-volume-coupled exterior voxel compression are **explicitly out of scope** for FR-65 + FR-73 + FR-84 Phase 2.

---

## 3. Phase B — Dormant-Slot Both-Daughters Division in Static-Shape Moving-Field Worlds (`compile_count == 1`)

### 3.1 Pre-Allocated Static-Shape Architecture & `active_cell_mask`

JAX compiles `imex_step`, `apply_event`, and `row_checks` once for fixed array shapes. To spawn daughter cells online inside `LiveMotorSession` with **`compile_count == 1` and `row_checks_compile_count == 1`**, the world is declared at its static slot capacity `N_max`:

| Entity Axis | Static Capacity | Dormant Slot State (`active_cell_mask[i] == False`) |
|---|---|---|
| `cell` | `N_max` | `view.active[i] = False`; amounts & increments fixed at `0.0` (padded); $Q_{c,i} = 0$, $V_i$ frozen at nominal positive anchor (preventing `0/0` NaNs while masked out of every sum/rate/ledger) |
| `outside` (continuum ports) | `N_max` (1 port $o_i$ per cell slot, plus any fixed baths) | `view.outside_active[o_i] = False`; port $i$ masked out of continuum stencil weight sum $W_{\mathbf{v}}$; $\sigma_i = 1.0$; zero restage, zero debit, zero stencil heat, zero volume-gauge bridge; $Q_{o_i} = 0$ |
| `membrane` (patches) | `M_per_cell * N_max` | `view.membrane_active[k] = False`; effective capacitance `0.0` in `field_arrays` (`fixed` pinned `True`, diagonal `1.0` in `solve_matrix` → strictly SPD!); zero flux, zero voltage, zero heat |
| `channel` | `C_per_cell * N_max` | `view.channel_active` masked via patch `membrane_active`; zero flux; gates initialized cleanly at awakening (`STATE_RESETS` pattern from `membrane_insertion_v2.py:30`) |
| `cycle_population` (`P`) | `P_per_cell * N_max` | `cycle_present` ANDed with patch `membrane_active` (`surface_pump_v3.py:1775-1797` ALREADY does this!) → exact `0.0` flux & `0.0` dissipation |
| `cycle_rotor` (`W`) | `G_per_cell * N_max` (disjoint per-cell coupling block of size $G_{\text{cell}} \le 16$) | `rotor_present` ANDed with patch `membrane_active` (`transporter.py:3816-3820`) → `_turning_coupled` sets `locked_w = True` (`transporter.py:3618`) → `solve_coupled` & `schur_free_elimination` output bitwise `0.0` omega, torque, and drag heat |
| `proton_buffer` | per-node masks on `N_max` cells + `N_max` ports | `active` mask excludes dormant nodes from `stage_read`, `readouts`, and `ledger_terms` (contributing `0.0 pJ`) |
| `species_reactions` | per-cell routes over `N_max` cells | `view.active` masks dormant cells in `network()`, `node_amounts()`, `_extended_network()`, `_extended_reactions_domain_valid()`, producing `0.0` rate, `0.0` extent, `0.0` heat |

#### Why Mother-In-Place (Daughter 1) + Lowest-Free-Dormant-Slot (Daughter 2) Beats Two-Fresh-Slots

We compare the two slot-allocation strategies:

| Property | Option 1: Retire mother + open 2 fresh slots (`cells.operator.isopotential_partition@1` style) | Option 2: Mother slot → Daughter 1 + lowest free dormant slot → Daughter 2 (**FR-73 `continuation="both"` style — RECOMMENDED**) |
|---|---|---|
| Live cells fit in `N_max` slots | At most $(N_{\max} + 1)/2$ (half of all slots are permanently dead graves!) | **Full $N_{\max}$ live cells** ($2\times$ denser, critical for 3D continuum grids & `N_max = 32..128` populations!) |
| Alignment with FR-73 & `cells.relations@2` | Diverges from FR-73 `CONTRACT["keys"]` | **Exact match to FR-73 `size_division.py:106-110`:** mother carrier ends `end_reason="divided"`; daughter 1 takes `s:c`, occupies mother's slot (`precedes_in_slot` edge), continues sub-lineage `s`; daughter 2 takes `s:c+1`, opens new sub-lineage `s'` in lowest free dormant slot `d`! |
| Cumulative history accumulators on slot $m$ | Reset on fresh slots; mother slot freezes | Mother slot $m$ keeps monotonic cumulative energy/transfer/angle totals (strictly continuous across division; lineage edges weigh intervals via `EVENT_ROWS` in `relations.py:27-30`!), while fresh slot $d$ starts at `0.0` history! |
| Interaction with `pump_composite.RETIRES` | Requires full retirement path (`_adjusted`) | **No slot is retired during division** — division is an **awakening closer** (`CLOSES = True`, opening dormant slot $d$ and transferring conserved $(1-f)$ fraction from live slot $m$ to newly awakened slot $d$)! |

**Key simplification:** Under Option 2, dormant slots start **closed** at $t = 0$ (like `cells.operator.scheduled_membrane_insertion@2`'s onset slots, `membrane_insertion_v2.py:10-22`!) and transition monotonically `False → True` upon division (with optional future lysis transitioning `True → False` as a separate retirement event if ever needed). Because every active `{cell_i, o_i}` component is initialized in `surface_field.bind` on the **declared** layout (all `N_max` components declared with `gauge_references = (o_0, ..., o_{N_max-1})`), closing dormant slots `(N_init .. N_max-1)` via the closer at $t = 0$ sets `fixed = True` and diagonal `1.0` in `solve_matrix` for every dormant component — guaranteeing SPD invertibility at every step from $t = 0$ through full capacity!

#### Required Masks in `cells.operator.continuum_field_exchange@1` for Dormant Ports (Resolving R11 & R12)

1. **`_bind_base` (`continuum_field_exchange.py:2065-2078`):** Skip the $t=0$ initial-grid-match assertion for ports declared initially dormant (`~initial_outside_active[o_p]`); bind their initial staged amounts and `field_anchored_voxels` to zero (`0.0`, masked by `active_port_mask`).
2. **Active-port-masked overlap weights $W_{\mathbf{v}}$ and $\sigma_p$ (`continuum_grid.py` & `continuum_field_exchange.py:2264-2321, 3605-3768`):**
   Define `active_port_mask[p] = view.outside_active[port_outside_idx[p]]` (boolean `[P]`).
   - Effective stencil weight: $\tilde w_{p,\mathbf{v}} = \mathbf{1}_{\text{active}(p)}\,w_{p,\mathbf{v}}$.
   - Voxel overlap sum: $W_{\mathbf{v}} = \sum_{p=0}^{P-1} \tilde w_{p,\mathbf{v}}$ (dormant ports contribute **exact `0.0`** to every voxel overlap weight, so a dormant port sitting at any dummy coordinate NEVER alters $\sigma_p$ of any active cell!).
   - For dormant ports: $\sigma_p = 1.0$, restage increment $= 0.0$, debit $= 0.0$, stencil mixing heat $= 0.0$, volume-gauge bridge $= 0.0$, and `outside_active` conflict (`continuum_field_exchange.py:2777-2778, 3170-3171`) is lifted specifically for `cells.operator.moving_slot_division@1` (which opens ports strictly at exchange-interval boundaries `step_index % K_exch == 0`!).
3. **First-awakening staging rule:** At the division event (executed at an exchange boundary immediately **after** unstaging active mothers back into the 3D grid and advancing exterior diffusion, and immediately **before** restaging the newly active ports from the 3D grid!):
   - Mother $m$ unstages its pre-division exterior port $o_m$ cleanly back into the 3D grid **except** its retained membrane plate charge $Q_{o,m} = -Q_{c,m}$ (remember: in Phase 2b `apply_event_buffered`, bulk electroneutral species unstage/restage cleanly while transmembrane charge balance is preserved!).
   - Division splits $m \to (m, d)$ (see exact equations in §3.2 below), awakens port $o_d$ at its displaced position $\mathbf{x}_d$, transfers exterior plate charge $(1-a) Q_{o,m}$ from $o_m$ to $o_d$, and **then** restages ALL active ports (including both $o_m$ at $\mathbf{x}_m'$ and newly awakened $o_d$ at $\mathbf{x}_d$!) from the 3D continuum grid using the updated `active_port_mask` and updated Law A* overlap factors $\sigma_p$!
   - **Why this ordering is golden:** Because division runs at the exact exchange-boundary unstage→diffuse→**[DIVIDE & AWAKEN]**→restage seam, dormant port $o_d$ NEVER misses a half-interval unstaging debit and NEVER leaves phantom mass on the grid! Staging is a read-only copy from the 3D grid onto $o_d$ (no moles are debited from the grid until $o_d$ unstages its net interval transfer at the next boundary), so physical exterior material at exchange boundaries is strictly the 3D continuum grid inventory (excluding staged copies; mid-interval physical exterior inventory equals `grid - field_interval_uptake_fmol`, since `field_interval_uptake_fmol = stage_in - inc_now` is positive for uptake from the grid), and awakening $o_d$ at a boundary preserves physical conservation identically!

---

### 3.2 Exact Conserved Split Equations at a Division Event

Consider mother cell $m$ dividing at an exchange boundary $t_{\text{div}}$ into daughter 1 (remaining in slot $m$) with volume fraction $f \in (0, 1)$ and area fraction $a \in (0, 1)$, and daughter 2 (awakening in lowest free dormant slot $d$) with volume fraction $1 - f$ and area fraction $1 - a$. (For symmetric division of a rod or sphere, $f = a = \frac{1}{2}$; keeping $(f, a)$ general captures asymmetric division and budding with exact thermodynamics.)

#### 3.2.1 Conserved Extensive Splits

Every extensive intracellular & membrane quantity of mother $m$ before division (primed = post-division on slots $m$ and $d$) splits with **exact zero-sum conservation** ($X'_m + X'_d \equiv X_m$):

1. **Cell volume:**
   $$V'_m = f\,V_m, \qquad V'_d = (1 - f)\,V_m, \qquad \Delta V_m = -(1 - f) V_m, \quad \Delta V_d = +(1 - f) V_m.$$
2. **Membrane area & capacitance (uniform specific capacitance $c_m$):**
   $$A'_m = a\,A_m, \quad A'_d = (1 - a)\,A_m, \qquad C'_m = a\,C_m, \quad C'_d = (1 - a)\,C_m.$$
3. **Intracellular conserved species totals (unheld solutes $n_u$, total buffered ligands $n_L$, total binders $n_B$) and fixed background charge $Q_{\text{fix}}$:**
   - First apply the volume-proportional material split:
     $$n^{(0)}_{s,m} = f\,n_{s,m}, \qquad n^{(0)}_{s,d} = (1 - f)\,n_{s,m}, \qquad Q_{\text{fix},m}' = f\,Q_{\text{fix},m}, \qquad Q_{\text{fix},d}' = (1 - f)\,Q_{\text{fix},m}.$$
   - **Crucial buffer speciation invariance theorem:** Because every conserved total $(n_L, n_B)$ scales by the **same** factor as volume ($n_L'/V' = n_L/V$ and $n_B'/V' = n_B/V$), the buffered chemical equilibrium solves to **identical free ligand concentrations and bound fractions**:
     $$x_{\ell,m}' = x_{\ell,d}' = x_{\ell,m}, \qquad \text{pH}'_m = \text{pH}'_d = \text{pH}_m, \qquad c'_{b,f,m} = c'_{b,f,d} = c_{b,f,m}!$$
     And the equilibrium free energy is strictly homogeneous of degree 1 in $(n, V)$:
     $$F_{\text{eq}}(f n_m, f V_m) + F_{\text{eq}}((1-f) n_m, (1-f) V_m) \equiv F_{\text{eq}}(n_m, V_m) \implies \Delta F_{\text{chem}}^{(0)} \equiv 0.0\text{ pJ}!$$
     (Exact **zero** chemical split work for $a = f$ even in the presence of arbitrary nonlinear multi-ligand rapid buffers!)
4. **Isopotential two-plate charge conservation ($Q_{c,k} + Q_{o,k} = 0$ on BOTH daughters!):**
   - To keep both daughters strictly **isopotential** at the mother's membrane voltage ($V'_{m,m} = V'_{m,d} = V_{m,m} = Q_{c,m} / C_m$, zero capacitive shock heat!), the intracellular plate charges must scale by **area fraction $a$**:
     $$Q'_{c,m} = a\,Q_{c,m}, \qquad Q'_{c,d} = (1 - a)\,Q_{c,m}.$$
   - **When $a \neq f$ (asymmetric area/volume ratio, e.g., sphere-to-two-spheres where $V' = V/2$ has $A' = 2^{-2/3} A$ or unequal budding):** Volume-proportional splitting gives $Q^{(0)}_{c,m} = f Q_{c,m}$, leaving an intracellular charge deficit $\Delta Q_{\text{mis}} = (a - f)\,Q_{c,m}$. Exactly as in `partition.py:893-902`, declared non-buffered intracellular mismatch carrier species $s \in \mathcal{M}$ with valence $z_s \neq 0$ and transfer weights $\sum_{s \in \mathcal{M}} t_s = 1$ shift between daughter $d$ and daughter $m$:
     $$\delta n_s = \frac{t_s\,(a - f)\,Q_{c,m}}{z_s F}, \qquad n'_{s,m} = f n_{s,m} + \delta n_s, \qquad n'_{s,d} = (1 - f) n_{s,m} - \delta n_s.$$
     (Refuse if any $n'_{s,m} \le 0$ or $n'_{s,d} \le 0$, or if any mismatch carrier is held by a `stage_read` buffer; when $a = f$, $\delta n_s \equiv 0$ identically!)
   - **CRITICAL EXTERIOR PLATE-CHARGE SPLIT ($o_m \to o_m', o_d$):**
     Before division, mother's grounded finite continuum port $o_m$ carries opposite plate charge $Q_{o,m} = -Q_{c,m}$. After division, daughter 1 sits on port $o_m$ with $Q'_{c,m} = a Q_{c,m}$, and daughter 2 awakens on its own grounded finite continuum port $o_d$ with $Q'_{c,d} = (1 - a) Q_{c,m}$.
     To satisfy Gauss's law $Q'_{c,k} + Q'_{o,k} = 0$ on **both** isolated grounded components AND conserve total exterior charge globally ($Q'_{o,m} + Q'_{o,d} = Q_{o,m}$), we transfer $(1 - a)\,Q_{o,m}$ of the declared Phase 2b monovalent `counter_ion` ($z_{\text{ci}} = \pm 1$, already required by `continuum_field_exchange.py` Phase 2b electrolyte!) from $o_m$ to $o_d$:
     $$\delta n_{\text{ci, ext}} = \frac{(1 - a)\,Q_{o,m}}{z_{\text{ci}} F} = -\frac{(1 - a)\,Q_{c,m}}{z_{\text{ci}} F}, \qquad n'_{\text{ci}, o_m} = n_{\text{ci}, o_m} - \delta n_{\text{ci, ext}}, \qquad n'_{\text{ci}, o_d} = n^{\text{staged}}_{\text{ci}, o_d} + \delta n_{\text{ci, ext}}.$$
     **Verify all four conservation laws simultaneously:**
     1. Total species $s$ (cells + ports + grid): strictly conserved ($\delta n_s - \delta n_s = 0$ inside; $-\delta n_{\text{ci,ext}} + \delta n_{\text{ci,ext}} = 0$ outside)!
     2. Daughter 1 component neutrality: $Q'_{c,m} + Q'_{o,m} = a Q_{c,m} + a Q_{o,m} = 0$!
     3. Daughter 2 component neutrality: $Q'_{c,d} + Q'_{o,d} = (1-a) Q_{c,m} + (1-a) Q_{o,m} = 0$!
     4. Isopotential membrane voltages & electrostatic energy:
        $$V'_{m,m} = \frac{a Q_{c,m}}{a C_m} = V_{m,m}, \qquad V'_{m,d} = \frac{(1-a) Q_{c,m}}{(1-a) C_m} = V_{m,m},$$
        $$U'_{\text{cap},m} + U'_{\text{cap},d} = \frac{1}{2}(a C_m) V_{m,m}^2 + \frac{1}{2}((1-a) C_m) V_{m,m}^2 = \frac{1}{2} C_m V_{m,m}^2 = U_{\text{cap},m} \implies \Delta U_{\text{cap}} \equiv 0.0\text{ pJ}!$$
     *(Note: the tiny counter-ion concentration perturbation $\delta n_{\text{ci,ext}} / V_{\text{vox}} \sim C_m V_m / (F V_{\text{vox}}) \sim 10^{-7}\text{ mM}$ on $o_m$ and $o_d$ is strictly positive for physiological $[{\text{counter\_ion}}] \sim 10\text{–}150\text{ mM}$ and its exact ideal-mixing chemical energy change is booked cleanly into the exact external split work $W_{\text{split}}$ below!)*
5. **Channels, Transporters, and Rotors (Resolving R2 & R3 — B2 Own-Axis Split Maps!):**
   - **Channels (`cells.operator.membrane_entity_state@1`):** unit counts $N_j$ split by area fraction $(a, 1-a)$ so `channel_abundance` stays identical on both daughters; channel gates on slot $d$ copy mother's live `channel_gate` at $t_{\text{div}}$ (exact isopotential & kinetic symmetry!).
   - **Transporter `cycle_population` (`cycle_capacity_fmol_s`, `transporter_capacity_fmol_s`):** Add B2 own-axis lifecycle map for `POPULATION_AXIS = "cycle_population"` hosted on `"patch"`: split `cycle_capacity_fmol_s` by area fraction $(a, 1-a)$ from mother's patch population slot $p_m$ to daughter's pre-allocated homologous slot $p_d$ (paired via static `daughter_population_of` / cell-template index map).
   - **Transporter `cycle_rotor` (`rotor_count`):**
     - **Fix R3 (`transporter.py:5445, 5465`):** Move `"rotor_count"` into `_EXTENSIVE` (or explicit `PartitionRole("extensive_rotor")`) in `transporter.py`!
     - At division, `rotor_count` splits from mother's rotor slot $w_m$ to daughter's homologous rotor slot $w_d$ according to a declared deterministic or integer-preserving split rule:
       - Continuous extensive split: $N'_{r,m} = a\,N_{r,m}$, $N'_{r,d} = (1-a)\,N_{r,m}$ (for continuous stator/motor abundance, e.g. $2.0 \to (1.0, 1.0)$), **or**
       - Exact integer split (for discrete flagellar motors when $N_{r,m} \in \mathbb{Z}_{\ge 2}$): $N'_{r,m} = \lfloor a N_{r,m} \rfloor$, $N'_{r,d} = N_{r,m} - N'_{r,m}$ (refusing $N'_{r,d} = 0$ unless `allow_nonmotile_daughter=True`, in which case $w_d$ stays locked with `rotor_present=False`).
     - Copy intensive kinetic parameters (`rotor_gamma`, `rotor_turned`, serial energies/drive splits) verbatim from the homologous template; set daughter's initial cumulative rotor angle `rotor_angle_rad[w_d] = 0.0` (history role).
     - **Coupled rotor blocks:** Each of the `N_max` cell slots has its own disjoint coupling block in `rotor_group_matrix` (size $G_{\text{cell}} \le 16$), so awakening slot $d$ automatically enables an independent SPD coupling solve for daughter 2 with zero cross-cell shaft coupling!
6. **Reaction accumulators & `proton_buffer` lifecycle (Resolving R6 & R10):**
   - Declare `PARTITION_ROLES`, `FIELD_AXES`, `AXIS_HOSTS`, and `PRESENCE` on `PROTON_BUFFER` (`proton_buffer.py:1384-1416`): buffer parameters (`proton_buffer_k_mM`, `log_beta`, `counts`) are `"intensive"` (copied/shared per slot), `proton_buffer_member` is `"structural"` (gated by `active`), and `proton_buffer_initial_pJ` is adjusted cleanly on awakening slot $d$ (`0.0` while dormant; initialized to $S_c(n'_d, V'_d)$ or bridged via `moving_slot_division.ledger_terms` so $\Delta S_c$ telescopes cleanly!).
   - In `species_reactions.py`: replace declared `p.active` reads at lines `1307, 1353, 2665, 3208, 3215` with `view.active` (keeping `CONFLICTS_VIEW` scoped/lifted for `cells.operator.moving_slot_division@1` while preserving refusal of `cells.operator.isopotential_partition@1` where untested); dormant cells produce `0.0` rate, `0.0` extent, and `0.0` heat; newly awakened daughter $d$ starts at `0.0` cumulative extent/heat.

#### 3.2.2 Exact Signed External Split Work $W_{\text{split}}$ and Boundary Heat

Aligned with `cells.operator.isopotential_partition@1` and `FR-73` (`size_division.py:114-116`), the division event is driven by an unmodelled cytokinetic agent (`source:unmodelled_agent`) whose **exact signed split work** closes the global free-energy change across the instantaneous division boundary:
$$W_{\text{split}} = \underbrace{\Bigl[F_{\text{eq}}(n'_m, V'_m) + F_{\text{eq}}(n'_d, V'_d) - F_{\text{eq}}(n_m, V_m)\Bigr]}_{\Delta F_{\text{cell, unmix}}\;\text{(= 0 when } a = f\text{!)}} + \underbrace{\Bigl[F_{\text{eq}}(n'_{o_m}, V'_{o_m}) + F_{\text{eq}}(n'_{o_d}, V'_{o_d}) - F_{\text{eq}}(n_{o_m}, V_{o_m}) - F_{\text{eq}}(n^{\text{pre}}_{o_d}, V'_{o_d})\Bigr]}_{\Delta F_{\text{ext, ci}}\;\text{(exact counter-ion plate shift on } o_m, o_d\text{)}} + \underbrace{\Delta U_{\text{cap}}}_{\equiv\, 0\;\text{(isopotential!)}}.$$

- **Boundary heat:** Because the split is strictly isopotential ($V'_{m,m} = V'_{m,d} = V_{m,m}$) and reversible in the unmixing work $W_{\text{split}}$, the instantaneous cytokinetic boundary heat is $H_{\text{div}} = 0.0\text{ pJ}$ (while the immediately subsequent continuum restaging at the displaced daughter positions $\mathbf{x}'_m, \mathbf{x}_d$ books its own standard non-negative stencil mixing heat $H_{\text{stencil}} \ge 0$!).
- **Exact cancellation-free evaluation of $\Delta F_{\text{cell, unmix}}$:**
  - When $a = f$: $\delta n_s = 0 \implies \Delta F_{\text{cell, unmix}} = 0.0$ **bitwise**!
  - When $a \neq f$: only the unheld mismatch carriers $s \in \mathcal{M}$ change concentration relative to $c_{s,m} = n_{s,m}/V_m$:
    $$\Delta F_{\text{cell, unmix}} = 10^{-3} R T \sum_{s \in \mathcal{M}} \left[n'_{s,m}\ln\!\left(1 + \frac{\delta n_s}{f n_{s,m}}\right) + n'_{s,d}\ln\!\left(1 - \frac{\delta n_s}{(1-f) n_{s,m}}\right)\right] \ge 0$$
    (manifestly cancellation-free via `log1p`, zero bulk energy subtraction, exact convex unmixing entropy!).
- **Exact cancellation-free evaluation of $\Delta F_{\text{ext, ci}}$:** Evaluates via the exact same `log1p` ideal-mixing difference on the single unheld monovalent `counter_ion` row at $o_m$ and $o_d$ (strictly $O(|\delta n_{\text{ci,ext}}|)$, zero bulk subtraction!).

---

### 3.3 `LiveMotorSession` Integration, Daughter Port Displacement, `GrandResistanceCoupling` Expansion & Checkpoint Parity (Phase B2)

#### 3.3.1 Division Trigger Timing and `compile_count == 1` Execution Flow

To guarantee **zero JAX recompilation** (`compile_count == 1`, `row_checks_compile_count == 1`), division events in `LiveMotorSession` follow the exact exchange-boundary cadence already enforced for live port relocation (`live_session.py:2672-2676`):

1. **Trigger evaluation (host, strictly at `step_index % K_exch == 0`):**
   - Either **size-threshold trigger** (FR-73 style: live cell $m$ reaches $V_m \ge V_{\text{div}}$ or $A_m \ge A_{\text{div}}$ or rod length $L_m \ge L_{\text{div}}$ at the exchange boundary) or **explicit caller API** `session.divide_cell(mother_cell_id, volume_fraction=0.5, area_fraction=0.5, separation_axis=..., separation_m=..., daughter_propulsion=..., daughter_resistance=...)`.
   - **Slot-exhaustion handling (aligned with FR-73 `size_division.py:104-105`):**
     If no dormant slot `d` (`active_cell_mask[d] == False`) remains available:
     - **Do NOT crash, corrupt state, or leave ledgers open.**
     - Set session termination status `status = "incomplete"`, `incomplete_reason = "slots_exhausted"` (recording the triggering cell ID, step index, and time), close all ledgers cleanly at the pre-division boundary, and refuse further `advance` calls with a clear `slots_exhausted` error (exact FR-73 semantics!).
2. **Pre-allocated static-shape division transition (compiled once):**
   - `cells.operator.moving_slot_division@1` exposes a compiled pure-JAX event kernel `apply_division_event(state, layout, event_payload)` where `event_payload` is a fixed-shape struct `(mother_idx: int32, daughter_idx: int32, vol_frac: float64, area_frac: float64, rotor_frac: float64, do_divide: bool)`.
   - Because `event_payload` has fixed static shapes regardless of which `(m, d)` pair divides (and supports batched simultaneous divisions up to `K_div_max` or sequential application of `apply_division_event` per dividing cell at the boundary), the compiled JAX executable is traced **once** (`compile_count == 1`)!
   - Between exchange boundaries, the step kernel runs with updated `state.division_active_cell_mask` (a state array, NOT a static compile-time constant!) — zero recompilation!

#### 3.3.2 Daughter Initial Port Positions (Avoiding Singular Overlap)

When mother cell $m$ at continuum position $\mathbf{x}_m$ with unit body orientation axis $\hat{\mathbf{e}}_m$ and pre-division rod length $L_m$ divides into two daughters of lengths $f L_m$ and $(1 - f) L_m$:

- Displace the two daughter centers symmetrically along the body axis by separation $\Delta \ell_m$ (default $\Delta \ell_m = \frac{1}{2} L_m$, or user-supplied `separation_m >= 0`):
  $$\mathbf{x}'_m = \mathbf{x}_m - (1 - f)\,\Delta \ell_m\,\hat{\mathbf{e}}_m, \qquad \mathbf{x}_d = \mathbf{x}_m + f\,\Delta \ell_m\,\hat{\mathbf{e}}_m.$$
  (Note: the center of mass $f \mathbf{x}'_m + (1-f) \mathbf{x}_d = \mathbf{x}_m$ is strictly preserved!)
- Pass both $\mathbf{x}'_m$ and $\mathbf{x}_d$ through `LiveMotorSession.map_port_positions(..., boundary_mode=..., wall_margin_m=...)` (`live_session.py:2678-2680`) so walls/periodic boundaries are respected identically to normal swimming updates.
- **Overlap semantics:**
  - In `overlap_mode="partitioned_law_a_star"` (Phase 2a/2b default): nearby daughter ports with overlapping Gaussian/trilinear stencils are **completely legal and exact** — Law A* automatically partitions shared voxel volume via $\sigma_m, \sigma_d \in (0, 1]$, and exact separation $\Delta \ell_m > 0$ avoids degenerate coincident ports while smoothly transitioning to disjoint footprints as the daughters swim apart!
  - In `overlap_mode="disjoint_only"`: `_prepare_port_update` validates disjointness over the **active** port set only (ignoring dormant slots!), refusing the division cleanly before committing if $\Delta \ell_m$ is too small for disjoint footprints.

#### 3.3.3 Dynamic Expansion of `GrandResistanceCoupling` Blocks in `LiveMotorSession`

To keep `compile_count == 1` while adding active propulsion bodies dynamically:

1. **Static declaration:** The world declares `N_max` disjoint per-cell `RotorCoupling` groups (or `N_max` single uncoupled rotors), one block per cell slot $i \in \{0, \dots, N_{\max}-1\}$, each of size $G_{\text{cell}} \le 16$.
2. **Dormant-slot masking in `_validate_propulsion_against_loads` (`live_session.py:1913-1994`):**
   - `LiveMotorSession` tracks live `_active_cell_slots` (derived from `checkpoint.state.division_active_cell_mask`).
   - Dormant rotor slots have `rotor_present == False` (locked in engine, `0` omega/torque/heat); they need NOT have an attached `GrandResistanceCoupling` in `propulsion` while dormant (keeping `_validate_propulsion_against_loads` checking only attached active bodies, and refusing attachment of a `GrandResistanceCoupling` to a dormant slot!).
3. **Atomic division update:** At division of mother $m \to (m, d)$:
   - Mother $m$'s `GrandResistanceCoupling` updates from pre-division length $L_m$ to shorter post-division length $f L_m$ (smaller body drag $R_{BB}(f L_m, R)$, updated shaft coupling $R_{BW}, R_{WW}$, updated Schur complement $R_{\text{eff},m}'$).
   - Daughter $d$ attaches a new `GrandResistanceCoupling` (body ID matching daughter carrier/slot) with length $(1 - f) L_m$ and Schur complement $R_{\text{eff},d}'$, while its engine `coupling_resistance` / `drag` control row switches atomically from dormant placeholder to $R_{\text{eff},d}'$ in the same control commit!
   - Both bodies now integrate independently via `step_propulsion` / caller kinematics with exact energy-conserving motor speeds and body velocities!

#### 3.3.4 Lineage Recording (`cells.relations@2`) and 0-ULP Checkpoint/Restart Parity

1. **Lineage tracking aligned with `cells.relations@2` (`src/cells/records/relations.py:55-80, 102-105`):**
   - Maintain a deterministic host lineage ledger inside `LiveMotorSession` (using `relations.Keys`, identical to FR-73 `size_division.py:106-110`):
     - Founders $0 \dots N_{\text{init}}-1$ start with keys `0:0`, `1:0`, …, `lineage=i`, `birth_kind="founder"`, occupying `slot:cell_i`.
     - When carrier $K$ (occupying `slot:cell_m`, with `lineage=s` and next counter `c`) divides at `(step_index, time)` into daughter 1 (`slot:cell_m`) and daughter 2 (`slot:cell_d`):
       - Carrier $K$ ends with `end_reason="divided"`, `end_event="event:division/<key_K>"`.
       - Daughter 1 is born with `birth_kind="division"`, key `s:c` (drawn from parent's sub-lineage `s`), continues `lineage=s` (advancing `s`'s counter to `c+2`), `parent=carrier:K`, `share=f`, `predecessor=carrier:K` (`precedes_in_slot` edge on `slot:cell_m`).
       - Daughter 2 is born with `birth_kind="division"`, key `s:(c+1)` (drawn from parent's sub-lineage `s`), opens the next fresh sub-lineage `lineage=s'` (for *its* own future daughters `s':0`, `s':1`, …), `parent=carrier:K`, `share=1-f`, occupying `slot:cell_d`.
       - Division event row records `source:unmodelled_agent` and `weight_record` pointing to `division_split_work_pJ` (exact zero-copy weight pointer per `relations.py:23-30`!).
   - Provide `session.write_relations(directory)` invoking `cells.records.relations.write(..., version="cells.relations@2")` so lineage trees, biomass/charge transfer graphs, and `status="incomplete"` truncations are exported in standard schema without reinventing formats.
2. **Exact 0-ULP `save_snapshot` / `load_snapshot` Parity (Resolving R17):**
   - All numerical division state (`division_active_cell_mask`, `growth_volume_increment_pL`, `membrane_*_increment_*`, `division_split_work_pJ`, `division_moved_*`, awakened `rotor_count` & `cycle_capacity` increments) lives in the compiled JAX `state` PyTree — automatically persisted verbatim in the standard schema-v1 checkpoint (`records_io.write_snapshot`)!
   - All realized division event records `(step_index, time, mother_idx, daughter_idx, f, a, rotor_frac)` and realized live growth-rate segments are exported deterministically in `export_replay_spec` (exact replay of offline runs without `LiveMotorSession`, and exact `schedule.event_index` advancement!).
   - Upon `LiveMotorSession.load_snapshot(directory, propulsion=...)`:
     - Active slot masks are reconstructed directly from `saved.checkpoint.state.division_active_cell_mask` (zero hidden host desynchronization!).
     - Realized division events prior to `checkpoint.time` are marked past; subsequent identical calls reproduce **bitwise-identical (0-ULP)** continuation with zero D239 `continuity=` bypass!
     - Lineage table state (carrier keys + completed life rows up to `checkpoint.time`) is deterministically re-derived from the recorded division event list in `export_replay_spec` (zero extra non-v1 manifest schema needed!).

---

## 4. D148 Static Absence, Scope Boundaries, Independent Acceptance Criteria & Implementation Plan

### 4.1 Exact D148 Static Absence Guarantees

Every change in Phases A0–B2 must preserve **bitwise-identical (0-diff)** trajectories, readouts, and ledger outputs on all existing fixed-volume, fixed-count, and tissue worlds:

| Modified Shared Module | Static Absence Mechanism |
|---|---|
| `pump_composite_adapter.py` | `field_gauge_mask` is all `False` on reservoir worlds (`field_offset_free.shape[0] == 0` statically takes the exact untouched dense Cholesky branch); `check_field_inputs` relaxes only when `~np.any(p.field_offset_free)` and lifts `FIELD_INPUT_NODE_CAP` only when `surface_field.is_decoupled_single_cell_multi_gauge` holds (dense Cholesky path untouched for existing worlds). |
| `continuum_grid.py` | Extract `buffered_volume_change_pJ` without altering `volume_gauge_bridge_pJ`'s floating-point operation order (`volume_gauge_bridge_pJ` remains bitwise identical on all Phase 2b runs!). |
| `continuum_field_exchange.py` | Static operator variant / boolean flag `has_dormant_ports`: when all ports are initially active and no division closer is declared, `apply_event*` executes the exact existing unmasked code path (no extra `where` masking or rounding perturbation). |
| `proton_buffer.py` | Declaring `PARTITION_ROLES` / `FIELD_AXES` / `AXIS_HOSTS` / `PRESENCE` is pure metadata on `Kind`; `ledger_terms` and `stage_read` remain bitwise identical when `active` is all `True` and no volume changer is declared. |
| `transporter.py` | Moving `rotor_count` into `_EXTENSIVE` affects **only** partition/division maps; zero runtime change when no dividing closer is present. |
| `species_reactions.py` | `view.active` equals declared `p.active` whenever no closer modifies `"active"`, and `network()` keeps its exact existing branch when no closer is declared. |
| `pump_composite.py` & `live_session.py` | New operators (`cells.operator.cell_growth@1`, `cells.operator.moving_slot_division@1`) are opt-in; existing worlds without them instantiate the exact unchanged operator tuple, step graph, and `LiveMotorSession` control arrays. |

Per AGENTS.md D148 governance, any phase touching shared qualified modules (`pump_composite.py`, `pump_composite_adapter.py`, `continuum_field_exchange.py`, `continuum_grid.py`, `proton_buffer.py`, `transporter.py`, `species_reactions.py`) runs a D148 static-absence verification round confirming bitwise identity across qualified worlds before landing.

### 4.2 Explicit Non-Goals (Scope Boundaries)

To keep Phases A and B scientifically honest, auditable, and tractable, the following are **explicitly out of scope** and fail closed if requested:

1. **Excluded-volume fluid displacement / variable voxel porosity / Navier–Stokes flow:** Exterior voxel volume $V_{\text{vox}}$ remains fixed (guarded by `max_dilute_volume_fraction`); dense-packed biofilms ($\phi_{\text{vol}} \gtrsim 0.1$) require a future excluded-volume continuum phase.
2. **Mechanical cell-cell pushing, steric contact pair forces, or soft-sphere collision resolution:** Daughter displacement $\mathbf{x}_m \pm \frac{1}{2}\Delta\ell\,\hat{\mathbf{e}}$ is kinematic at the division boundary; steric pair forces between swimming cells remain caller-owned or a future mechanics operator.
3. **Cytokinetic contractile ring / mitotic spindle mechanics:** Division energetics are booked via exact signed unmodelled-agent split work $W_{\text{split}}$ (aligned with `cells.operator.isopotential_partition@1` and `FR-73`), not explicit FtsZ/actomyosin ring mechanics.
4. **Full 3D Poisson–Nernst–Planck (PNP) / cross-cell exterior electrostatic coupling:** Each cell-port component remains an isolated grounded capacitor component (`multi_gauge`, $\phi_{o_i} \equiv 0$).
5. **Non-CPU / GPU qualification:** Following `buffered_proton_composition.py:140` and FR-84 Phase 2b, Phases A and B qualify on deterministic CPU (`float64`) first; GPU paths remain cleanly refused until separately qualified.
6. **Cell lysis / death / slot recycling in Phase B:** Phase B transitions dormant slots monotonically `False → True` and terminates cleanly with `status="incomplete"` on slot exhaustion; reversible slot recycling / lysis (`end_reason="lysed"`) is a clean follow-up once monotonic awakening is qualified.

### 4.3 Independent Analytical References & Acceptance Criteria

Per AGENTS.md risk-based acceptance (D430, D454 A4), every new physical seam must pass independent closed-form / quadrature references (distinct from engine code) plus planted-failure guards:

#### Reference 1 — Expanding Capacitor Analytical Solution (Phase A0/A1)
- **System:** Single cell + grounded finite Phase 2b continuum port (`reservoir=False`, `gauge_reference=o_0`), zero channels/pumps/reactions, initial charge $Q_{c,0} = C_0 V_0 \neq 0$, linear capacitance growth $C(t) = C_0 + \dot C t$ over $t \in [0, T]$ ($C(T) = 2 C_0$).
- **Exact analytical reference:**
  $$V_m(t) = \frac{V_0 C_0}{C(t)}, \qquad Q_c(t) \equiv Q_{c,0}, \qquad Q_o(t) \equiv -Q_{c,0}, \qquad \Delta U_{\text{cap}}(T) = -\frac{Q_{c,0}^2}{2}\left(\frac{1}{C_0} - \frac{1}{C(T)}\right) = -\frac{1}{4} C_0 V_0^2,$$
  and in Mode 1 (`dissipated_heat`), cumulative $H_{\text{cap}}(T) = -\Delta U_{\text{cap}}(T) = +\frac{1}{4} C_0 V_0^2$ **exact regardless of step size $h$** (telescoping of exact finite-step $\frac{Q^2 \Delta C}{2 C C'}$!).
- **Acceptance criteria:** $|V_m(T) - V_0/2| \le 10^{-14} |V_0|$; $|Q_c(T) + Q_o(T)| \le 10^{-25}\text{ C}$; $|H_{\text{cap}}(T) - \frac{1}{4} C_0 V_0^2| \le 10^{-13} |\Delta U|$; composite energy residual $\le 10^{-12}\text{ pJ}$; zero electrode charge booked.

#### Reference 2 — Buffered Growing Cell Dilution Entropy & pH Shift vs Independent Numerical Quadrature (Phase A1/A2)
- **System:** Single buffered cell (`cells.kind.rapid_proton_buffer@1` with 2 monoprotic buffers $K_1, K_2$, plus a second case with `cells.binding.rapid_binding@1` multi-ligand buffer) growing $V_0 \to 2 V_0$ at fixed conserved totals $(n_H, n_{B_1}, n_{B_2}, n_u)$ with zero transport.
- **Independent reference:** Compute free $[H^+](V)$ by independent 1D bisection (`scipy.optimize.brentq` / pure Python Newton) on $h + \sum_b \frac{B_b(V) h}{h + K_b} = H_{\text{tot}}(V)$ and integrate the exact envelope-theorem osmotic pressure by high-order Gauss–Legendre quadrature (`scipy.integrate.quad`, `rtol=1e-13`):
  $$W_{\text{ref}} = -\int_{V_0}^{2 V_0} 10^{-3} R T \left(\sum_u \frac{n_u}{V} + h(V) + \sum_b \frac{n_{B,b}}{V}\right)\,dV.$$
- **Acceptance criteria:**
  - Engine `growth_volume_work_pJ` and `cell_growth` volume-gauge bridge $\Psi_{\text{cell}}(n; V_0 \to 2 V_0)$ agree with $W_{\text{ref}}$ to relative error $< 10^{-12}$!
  - Final intracellular $\text{pH}(2 V_0)$ agrees with independent root-finder to $< 10^{-12}\text{ pH}$ units.
  - Composite energy residual (combining `@3 balances` + `proton_buffer.ledger_terms` + $\Psi_{\text{cell}}$ + `growth_volume_work_pJ`) closes to $< 10^{-12}\text{ pJ}$.
  - Coupled with active FR-89 passive reaction + `cells.cycle.ion_rotary_serial@1` rotor + moving Phase 2b continuum port: step-doubled X2 convergence (`ARS(2,2,2)`, D412/D417) shows 2nd-order convergence on $\text{pH}(T), V_m(T), \theta_{\text{rotor}}(T)$ and exact energy/material/charge closure across all steps!

#### Reference 3 — Growing Spherocylinder Hydrodynamic Drag Scaling in `LiveMotorSession` (Phase A1)
- **System:** Swimming rod-shaped cell with `cells.cycle.ion_rotary_serial@1` motor + `GrandResistanceCoupling`, elongating $L_0 \to 2 L_0$ at constant PMF and constant radius $R$.
- **Independent reference:** Closed-form Stokes resistance $R_{BB}(L(t), R)$ and analytic steady angular velocity $\omega_{\text{ss}}(t) = \tau_{\text{motor}}(V_m, \Delta\text{pH}) / R_{\text{eff}}(L(t))$ and swimming speed $U_{\text{ss}}(t) = |-(R_{BB}^{-1} R_{BW})_z\,\omega_{\text{ss}}(t)|$.
- **Acceptance criteria:** `compile_count == 1`; engine $\omega(t)$ and `BodyPropulsionState.linear_velocity_m_s` match analytical $R_{BB}(L(t), R)$ solution within stepper tolerance; motor drag heat matches $\int \omega^T R_{\text{eff}} \omega\,dt$ to rounding.

#### Reference 4 — Symmetric Daughter Split Exact Invariance & Asymmetric Unmixing Work (Phase B1/B2)
- **System 4a (Symmetric split $f = a = 0.5$):** Grown buffered motile cell (`V = 2 V_0, A = 2 A_0, C = 2 C_0, N_r = 2`) divides at $t_{\text{div}}$ inside a uniform Phase 2b continuum field into two equal daughters displaced symmetrically to $\mathbf{x}_m \pm \frac{1}{2}\Delta\ell\,\hat{\mathbf{e}}$ with identical post-division `GrandResistanceCoupling`.
- **Exact analytical invariance criteria:**
  - $W_{\text{split, cell}} = 0.0\text{ pJ}$ (bitwise); $H_{\text{div}} = 0.0\text{ pJ}$.
  - Immediately post-division: $V_{m,1} = V_{m,2} = V_{m,\text{mother}}$ to $< 10^{-15}\text{ V}$; $\text{pH}_1 = \text{pH}_2 = \text{pH}_{\text{mother}}$ to $< 10^{-14}$; $Q_{c,1} + Q_{o,1} = 0$ and $Q_{c,2} + Q_{o,2} = 0$ to $< 10^{-25}\text{ C}$.
  - Global conserved physical material totals — at exchange boundaries: sum of active cells + 3D continuum grid (excluding read-only staged port copies; mid-interval: `sum(active_cells) + sum(3D_grid) - sum(field_interval_uptake_fmol)`, since `field_interval_uptake_fmol` is positive for uptake from the grid) — for every species $s$ and total net charge match pre-division totals to $< 10^{-14}\text{ fmol}$ / $< 10^{-25}\text{ C}$ (verified with a zero-transfer control activating a second disjoint port on two 2-fmol voxels: physical exterior inventory stays exactly `4.0 fmol`, never counting staged copies).
  - Under symmetric uniform exterior grid and equal post-division drag, both daughters evolve with **identical** $\omega_1(t) = \omega_2(t)$, $V_{m,1}(t) = V_{m,2}(t)$, $\text{pH}_1(t) = \text{pH}_2(t)$!
  - Dormant slots (e.g., slots $2 \dots N_{\max}-1$ in an $N_{\max}=4$ world) exhibit bitwise `0.0` flux, `0.0` torque, `0.0` omega, `0.0` overlap perturbation on active cells (verified by comparing 1 active cell in `N_max=4` vs 1 active cell in `N_max=1` → **0-ULP identical**!).
- **System 4b (Asymmetric split $f = 0.4, a = 0.6$):** Verify exact match of `division_split_work_pJ` to the closed-form unmixing entropy $\Delta F_{\text{cell,unmix}} + \Delta F_{\text{ext,ci}}$ to $< 10^{-13}\text{ pJ}$, while maintaining $V_{m,1} = V_{m,2} = V_{m,\text{mother}}$ and $Q_{c,k} + Q_{o,k} = 0$!

#### Reference 5 — Multi-Generation Lineage, Slot Exhaustion, `compile_count == 1` & 0-ULP Restart (Phase B2)
- **System:** `N_max = 4` world starting with 1 founder (`0:0`), growing and dividing twice across 3 generations ($1 \to 2 \to 4$ live motile cells), then hitting a 5th division trigger.
- **Acceptance criteria:**
  - `compile_count == 1` and `row_checks_compile_count == 1` across the entire 3-generation run!
  - 5th division trigger returns `status="incomplete"`, `incomplete_reason="slots_exhausted"` with all ledgers strictly closed.
  - `cells.relations@2` output passes `relations.write` schema validation: exact 7 lives (3 ended `divided`, 4 live at `incomplete`), keys `0:0` (`lineage=0`) $\to$ `(0:1 [lineage=0], 0:2 [lineage=1])` $\to$ `(0:3, 0:4)` & `(1:0, 1:1)`, exact `parent_of` and `precedes_in_slot` edges, exact `weight_record` pointers.
  - Mid-run `save_snapshot` (after generation 1 division, before generation 2 division) followed by `load_snapshot` reproduces **0-ULP bitwise-identical** continuation through generation 2 division and slot exhaustion!

#### Planted-Failure Suite (Required Across All Phases)
1. **Double-counted bound-ligand osmolarity plant:** Perturbing $\Pi_{\text{buf}}$ to use $H_{\text{tot}}$ instead of $x_H$ MUST trigger energy ledger refusal / reference failure.
2. **Missing exterior plate-charge counter-ion split plant:** Omitting $\delta n_{\text{ci,ext}}$ on division MUST trigger per-component charge/field ledger refusal.
3. **Missing cell volume-gauge bridge $\Psi_{\text{cell}}$ plant:** Zeroing $\Psi_{\text{cell}}$ on a growing buffered cell MUST trigger composite energy ledger refusal.
4. **Dormant-port stencil leak plant:** Leaving dormant ports unmasked in $W_{\mathbf{v}}$ MUST trigger 1-of-4 vs 1-of-1 invariance failure and material conservation refusal.
5. **Truly floating component plant:** Submitting a floating component (`offset_free == True`) beside `cells.operator.cell_growth@1` MUST still be refused by `check_field_inputs`.
6. **Dilute-fraction overflow plant:** Growing $V_i / V_{\text{vox}} > \text{max\_dilute\_volume\_fraction}$ MUST fail closed cleanly.

### 4.4 Device-Check Budget & D224 Test-Cost Plan

#### Device-Check Bitmask Budget (`MAX_DEVICE_CHECKS = 31`, `vector_windows.py:100`)

The current 32-cell Phase 2b hybrid world (rotors + proton buffers + FR-89 reactions + `cells.operator.continuum_field_exchange@1`) consumes **15–17 device checks** out of 31.
- Adding `cells.operator.membrane_entity_state@1` (+3 ledgers: `membrane_area_entity`, `membrane_capacitance_entity`, `population_abundance_entity`) + `cells.operator.cell_growth@1` (+1 ledger: `growth_volume`; work & heat fold into existing composite `energy`) brings Phase A to **19–21 device checks** ($\le 31$).
- Adding `cells.operator.moving_slot_division@1` (+2 ledgers: `division_material_split`, `division_geometry_split`, or folding split conservation into existing entity writers so only +1–2 new check bits are added) brings full Phase A + Phase B combined to **21–23 device checks** — leaving **8–10 bits of headroom** below `MAX_DEVICE_CHECKS = 31`!

#### D224 Phased Test-Cost Budget

Per AGENTS.md D224 (keep test-suite cost down; parametrize existing tests where possible; state compiled seconds at landing):

| Phase | Test Strategy | Estimated Cold CPU Cost (4 cores) |
|---|---|---|
| **A0** | Extend existing `tests/unit/test_surface_field.py`, `tests/unit/test_pump_composite_adapter.py` (grounded-finite `field_gauge_mask`, `offset_free`, Reference 1 expanding capacitor, `N=128` diagonal block refresh), and `tests/unit/test_rapid_binding_kernel.py` (`buffered_volume_gauge.py` vs `scipy.integrate.quad` & 80-digit `Decimal` across $\sigma \in \{0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0\}$ + double-counted osmolarity plant). | ~3–5 s (Tier 1, pure NumPy/lightweight JAX) |
| **A1** | One consolidated test module `tests/operators/test_cell_growth_moving_field.py` covering References 1, 2, 3, planted failures 1/3/5/6, and D148 static-absence check (reusing small $4\times 4\times 4$ grid + 1–2 cells). | ~25–35 s (Tier 2; <8 s Tier 1 unit subset) |
| **A2** | Parametrized rows added to existing `tests/operators/test_osmotic_water.py` for buffered osmolarity $\Pi_{\text{buf}}$ and dynamic `view.membrane_area` conductance. | ~10–15 s (Tier 2) |
| **B1** | One consolidated test module `tests/operators/test_moving_slot_division.py` covering Reference 4a/4b (symmetric invariance, asymmetric unmixing work, dormant-slot 0-ULP isolation, exterior plate-charge split, rotor split) + planted failures 2/4. | ~30–40 s (Tier 2) |
| **B2** | Extend existing `tests/execution/test_live_motor_session.py` with parametrized Reference 5 (`N_max = 4` 3-generation division, `compile_count == 1`, `status="incomplete"`, `cells.relations@2` check, and 0-ULP `save_snapshot`/`load_snapshot`). | ~35–45 s (Tier 2) |

Total net suite addition across all 5 phases: **~100–140 s cold in Tier 2** (under 6% of current Tier 2), with fast unit coverage (<15 s) in Tier 1 and zero monolithic test bloat.
