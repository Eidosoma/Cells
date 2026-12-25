# Moving-slot cell division (`cells.operator.moving_slot_division@1`)

**In one sentence:** Splits a growing cell in place while awakening a dormant daughter slot, conserving volume, membrane, solutes, charge, and motors across diffusing fields with exact free-energy accounting.

## In plain words

Growing microbial populations expand by dividing a mother cell into two daughters that continue
exchanging solutes, maintaining charge balance, running reactions, and spinning motors inside a
three-dimensional diffusing medium. This [operator](../../GLOSSARY.md#operator) pre-allocates
static capacity with initially dormant daughter slots and their exclusive exterior
[finite nodes](../../GLOSSARY.md#finite-node) closed until division. At each division event, the
mother keeps one share in place while a dormant daughter awakens monotonically with the remainder.
Volume, membrane area, capacitance, channel units, intracellular solutes, immobile fixed charge,
exterior counter-ions, transporters, and rotary motors split conservatively. Rapid
[buffer](../../GLOSSARY.md#buffer) equilibria and [membrane voltage](../../GLOSSARY.md#membrane-voltage)
stay invariant, asymmetric splits book exact unmixing [work](../../GLOSSARY.md#work) with zero
division heat, and all composite [ledgers](../../GLOSSARY.md#ledger) close. Left out: cell death,
intercellular junctions on dormant slots, and mechanical septum contraction.

## Seen from each field

- **Biology:** symmetric or asymmetric binary fission of growing, metabolizing, and swimming cells
  across multiple generations with inherited channels, transporters, and integer or continuous
  flagellar motor splits.
- **Chemistry:** volume-proportional solute and fixed-charge partitioning preserving rapid
  proton-buffer and general multi-ligand equilibria, plus exact cancellation-free intracellular
  unmixing and exterior counter-ion chemical free energy.
- **Physics:** isopotential two-plate capacitor splitting ($V'_{m,1} = V'_{m,2} = V_{m,m}$,
  $\Delta U_{\text{cap}} = 0$) with exact grounded-port exterior plate-charge transfer
  ($Q'_c + Q'_o = 0$) and zero artificial division heat ($H_{\text{div}} = 0$).
- **Computing:** an event-stage closer (`CLOSES = ("active", "outside_active")`, `RETIRES = False`)
  using fixed-shape pre-allocated slots and static transporter/rotor variants so compiled CPU runs
  stay single-compilation (`compile_count == 1`) with exact static absence when omitted.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Operator, interface `cells.operator@1` ([its fields](../../DECLARATIONS_FORMAT.md#operators)) |
| ID | `cells.operator.moving_slot_division@1`; definitions write `cells.operator.moving_slot_division@1` |
| Runs in | `cells.model.resolved_pump_composite@1`, its host. Definitions of `cells.model.resolved_pump_composite@1` can declare it |
| Where it acts in the step | An event map, by `exact_moving_slot_division_events@1`; scheduled by `moving_slot_division_events` |
| Needs | `cells.operator.membrane_entity_state@1` and `cells.operator.cell_growth@1` before it in the operator list and the kinds `cells.kind.transporter@1` |
| Provenance | Not yet extracted: the composite's operator contract has no provenance field yet |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Field | Role | Axes | Unit | Which way is positive |
| --- | --- | --- | --- | --- |
| `division_active_cell_mask` | Owns | cell_slot | 1 | Not stated |
| `division_active_outside_mask` | Owns | extracellular_slot | 1 | Not stated |
| `division_moved_fmol` | Owns | species, cell_slot | fmol | Not stated |
| `division_ext_moved_fmol` | Owns | species, extracellular_slot | fmol | Not stated |
| `division_fixed_charge_increment_C` | Owns | cell_slot | C | Not stated |
| `division_volume_moved_pL` | Owns | cell_slot | pL | Not stated |
| `division_area_moved_m2` | Owns | membrane_slot | m2 | Not stated |
| `division_capacitance_moved_F` | Owns | membrane_slot | F | Not stated |
| `division_units_moved` | Owns | channel_slot | units | Not stated |
| `division_split_work_pJ` | Owns; work | cell_slot | pJ | Not stated |
| `division_energy_magnitude_pJ` | Owns | cell_slot | pJ | Not stated |
| `division_event_count` | Owns | cell_slot | 1 | Not stated |
| `division_cycle_capacity_increment_fmol_s` | Owns | cycle_population | fmol/s | Not stated |
| `division_rotor_count_increment` | Owns | cycle_rotor | 1 | Not stated |
| `division_rotor_turns_offset_rad` | Owns | cycle_rotor | Not stated | Not stated |
| `initial_cell_charge_C` | Provides | | C | Not stated |
| `cycle_capacity_fmol_s` | Provides | | fmol/s | Not stated |
| `rotor_count` | Provides | | 1 | Not stated |
| `rotor_present` | Provides | | 1 | Not stated |
| `cycle_rotor_scale` | Provides | | 1/fmol | Not stated |
| `division_due` | Controls | | Not stated | |
| `division_mother_slot` | Controls | | Not stated | |
| `division_volume_fraction` | Controls | | Not stated | |
| `division_area_fraction` | Controls | | Not stated | |
| `division_rotor_fraction` | Controls | | Not stated | |

Writes into other pieces' fields: `amount_increment`, booked in `division_moved_fmol`, `extracellular_amount_increment`, booked in `division_ext_moved_fmol`, `growth_volume_increment_pL`, booked in `division_volume_moved_pL`, `membrane_area_increment_m2`, booked in `division_area_moved_m2`, `membrane_capacitance_increment_F`, booked in `division_capacitance_moved_F` and `population_abundance_increment`, booked in `division_units_moved`. Ledgers: `division_material_split` and `division_geometry_split`. Records: `division_active_cell_mask` (level), `division_active_outside_mask` (level), `division_moved_fmol` (cumulative), `division_ext_moved_fmol` (cumulative), `division_fixed_charge_increment_C` (amount), `division_volume_moved_pL` (cumulative), `division_area_moved_m2` (cumulative), `division_capacitance_moved_F` (cumulative), `division_units_moved` (cumulative), `division_split_work_pJ` (cumulative), `division_energy_magnitude_pJ` (cumulative), `division_event_count` (cumulative), `division_cycle_capacity_increment_fmol_s` (amount), `division_rotor_count_increment` (amount) and `division_rotor_turns_offset_rad` (cumulative).

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

None declared.

<!-- /generated -->

**Option-2 monotonic awakening.** A world pre-allocates $N_{\max}$ static cell slots with
$N_{\text{init}} \ge 1$ initially live founders and $D = N_{\max} - N_{\text{init}}$ initially
dormant daughter slots (`division_active_cell_mask[d] == 0`). Each dormant cell $d$ and its
exclusive finite exterior node $o_d$ (if present) are closed at $t = 0$ and awaken monotonically
($0 \to 1$) at a scheduled division event. When composed with
`cells.operator.continuum_field_exchange@1` (under either `storage_mode = "total"` or
`storage_mode = "increment"`), this operator precedes continuum exchange and events occur strictly
at exchange-interval boundaries ($\text{step\_index} \bmod K_{\text{exch}} = 0$), between field
diffusion and port restaging.

**Conserved geometry, units, and transporter/rotor splits.** For a live mother slot $m$ dividing
into Daughter 1 (in-place at $m$) and awakened Daughter 2 (at dormant slot $d$) with volume
fraction $f \in (0, 1)$, area fraction $a \in (0, 1)$, and rotor fraction $r_f \in [0, 1]$, cell
volume $V_m$ (pL), homologous membrane patch areas $A_p$ ($\text{m}^2$), capacitances $C_p$ (F),
channel abundances $N_c$ (units), and transporter capacities $k_t$ (fmol/s) split conservatively:

$$V'_m = f V_m,\quad V'_d = V_m - V'_m,\qquad X'_m = a X_m,\quad X'_d = X_m - X'_m \quad (X \in \{A_p, C_p, N_c, k_t\}),$$

with channel gates copied from $m$ to $d$. When rotary transporters are declared
(`cells.kind.transporter@1` with rotors), rotor count $N_{r,m}$ splits either continuously
($N'_{r,m} = r_f N_{r,m}$, $N'_{r,d} = N_{r,m} - N'_{r,m}$) or by exact integer division
($N'_{r,m} = \lfloor r_f N_{r,m} \rfloor$, $N'_{r,d} = N_{r,m} - N'_{r,m}$), updating
`cycle_rotor_scale` to $N_{\text{Av}}^{\text{fmol}} / N'_r$ (1/fmol, or $0$ for a non-motile slot
when `allow_nonmotile_daughter = true`), resetting `rotor_angle_rad[d] = 0` (rad), and booking
exact scale-transition offset $\theta (s_{\text{old}} - s_{\text{new}}) \xi_{\text{before}}$ (rad)
in `division_rotor_turns_offset_rad`.

**Isopotential intracellular species, fixed-charge, and exterior plate-charge split.** Let
$n_{s,m} > 0$ (fmol) be mother species totals with valences $z_s$, Faraday constant per fmol
$F_{\text{fmol}}$ (C/fmol), total live cell charge $Q_{c,m}$ (C), and immobile background charge
$Q_{\text{fix},m} = Q_{c,m} - F_{\text{fmol}}\sum_s z_s n_{s,m}$ (C). Immobile charge splits by
volume ($Q'_{\text{fix},m} = f Q_{\text{fix},m}$, $Q'_{\text{fix},d} = Q_{\text{fix},m} - Q'_{\text{fix},m}$),
updating `division_fixed_charge_increment_C` relative to each slot's declared anchor
$Q_{\text{fix},0}$ so both daughters hold exact target charge even when $Q_{\text{fix},m} = 0$ and
$Q_{\text{fix},d,0} \neq 0$. Mobile species split as

$$n'_{s,m} = f n_{s,m} + \Delta n_s,\qquad n'_{s,d} = (1 - f) n_{s,m} - \Delta n_s,\qquad \Delta n_s = \frac{t_s (a - f) Q_{c,m}}{z_s F_{\text{fmol}}},$$

where non-buffered charged `mismatch_carriers` weights satisfy $\sum_s t_s = 1$ (and $\Delta n_s = 0$
identically when $a = f$). Because $Q'_{c,m} = a Q_{c,m}$ and $Q'_{c,d} = (1 - a) Q_{c,m}$ match
$C'_m = a C_m$ and $C'_d = (1 - a) C_m$, both daughters remain strictly isopotential
($V'_{m,m} = V'_{m,d} = V_{m,m}$, $\Delta U_{\text{cap}} = 0$ pJ). On grounded finite exterior
ports ($o_m, o_d$), transferring counter-ion inventory

$$\Delta n_{\text{ci},\text{ext}} = -\frac{(1 - a) Q_{c,m}}{z_{\text{ci}} F_{\text{fmol}}}\ \text{fmol}$$

from $o_m$ to $o_d$ preserves two-plate neutrality $Q'_{c,m} + Q'_{o,m} = 0$ and
$Q'_{c,d} + Q'_{o,d} = 0$.

**Cancellation-free split work and zero division heat.** With gas constant
$R = 8.314462618\ \text{J}/(\text{mol}\cdot\text{K})$, temperature $T$ (K), and
$\phi(e, r) = (1 + e)\ln r - e \ge 0$, the exact intracellular unmixing work and exterior
counter-ion chemical work are booked as signed external work in `division_split_work_pJ` (with
zero division heat, $H_{\text{div}} = 0$):

$$\Delta F_{\text{cell},\text{unmix}} = 10^{-3} R T \sum_s \left[n_{s,m}^{\text{base}}\,\phi\!\left(\frac{\Delta n_s}{n_{s,m}^{\text{base}}},\,1 + \frac{\Delta n_s}{n_{s,m}^{\text{base}}}\right) + n_{s,d}^{\text{base}}\,\phi\!\left(\frac{-\Delta n_s}{n_{s,d}^{\text{base}}},\,1 - \frac{\Delta n_s}{n_{s,d}^{\text{base}}}\right)\right] \ge 0\ \text{pJ},$$

$$W_{\text{split}} = \Delta F_{\text{cell},\text{unmix}} + \Delta F_{\text{ext},\text{ci}}\ \text{pJ},$$

where $\Delta F_{\text{cell},\text{unmix}} = 0$ bitwise when $a = f$, and `ledger_terms` adds
awakened-slot anchor energies $E_{\text{anchor}}(d) = F_{\text{ideal}}(n_d^{\text{ref}}, V_{d,0}) + F_{\text{buf},0}(d)$
so the composite energy ledger telescopes identically across arbitrary generations.

**Refused, never repaired ([refusal](../../GLOSSARY.md#refusal)):** non-CPU backends, RK4,
`execution.energy_check` (X2), projective mode, fine windows, floating capacitor components,
additional closers or retirers, buffered mismatch carriers, non-neutral dormant cell or exterior
anchors, intercellular junctions on dormant slots, off-boundary continuum division times,
non-homologous mother/daughter patches, channels, buffers, or transporters, cross-cell rotor
couplings, `face_flux_readout != "none"` or `finite_reservoir` continuum faces, and any split
yielding non-positive inventories, volumes, or disallowed zero-rotor daughters.

**Assumptions and what it leaves out:** homologous pre-allocated daughter slots, instantaneous
isopotential division at exchange boundaries, dilute well-mixed daughter interiors, no cell
retirement/lysis, no intercellular junctions on dormant slots, and no steric cell-pushing
mechanics.

## Sources

<!-- generated: provenance -->

Provenance: not yet extracted; the composite's operator contract has no provenance field yet.

<!-- /generated -->

| Work | What was taken | Mark |
| --- | --- | --- |
| Option-2 monotonic-awakening moving-slot division, isopotential mismatch splitting, grounded-port counter-ion plate split, and dormant-port isolation | All event, split-work, and ledger equations | Der: derived for this piece in [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md) |
| Cancellation-free relative-entropy $\phi(e, r)$ mixing work | Non-negative `ideal_mixing.phi` unmixing form | Relayed from Cells' ideal-mixing numerics via [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md) |
| Coupled rotary motor count/scale splitting and turns ledger reconciliation | `cycle_rotor_scale` update and turns offset identity | Der: derived for this piece alongside `cells.kind.transporter@1` in [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md) |

All physical parameters (dormant slot topology, mismatch carrier weights, rotor split mode, and
division schedules) belong to each definition, not to this operator.

## How it is checked

<!-- generated: tests -->

Declared test: not yet extracted; the composite's operator contract has no test field yet.

<!-- /generated -->

- **Independent analytical references:** symmetric splits ($f = a = 0.5$) verify exact material,
  volume, area, capacitance, channel-unit, and two-plate charge conservation ($Q'_c + Q'_o = 0$),
  membrane-voltage and rapid-buffer pH / free-ligand invariance (both monoprotic and general
  multi-ligand), bitwise zero unmixing work, and post-division daughter trajectory symmetry;
  asymmetric splits ($f \neq a$) match closed-form $\Delta F_{\text{cell},\text{unmix}} + \Delta F_{\text{ext},\text{ci}}$
  to $< 10^{-13}$ pJ; zero-transfer continuum grids confirm physical exterior inventory conservation
  without staging double-counting; `storage_mode = "increment"` buffered 3D grids close
  `field_grid_energy` to $< 10^{-12}$ pJ; and multi-generation compiled CPU JAX runs verify
  `compile_count == 1`, `len(DEVICE_CHECKS) <= 31`, and 0-ULP checkpoint/restart parity before,
  at, and after division boundaries.
- **Planted errors caught:** omitting the exterior counter-ion plate split breaks the charge
  ledger by $(1 - a)|Q_{c,m}|$; unmasked dormant ports distort overlap partition factor $\sigma$;
  electroneutral mothers with non-zero dormant fixed-charge anchors must preserve zero daughter
  charge; and unsupported backends, solvers, off-boundary timestamps, buffered mismatch carriers,
  and Phase 2c continuum face options are refused fail-closed.
- **Static absence:** omitting `cells.operator.moving_slot_division@1` preserves exact 0-diff
  compiled step and ledger jaxprs across unaffected continuum, growth, partition, rotary, and
  reaction worlds.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Landed on CPU with independent non-builder reviews for fixed preallocated slot capacity (monotonic dormant-slot awakening), LiveMotorSession online division with chronological daughter placement and observation-invariant propulsion (D513, D534, D548), exact Dekker/Veltkamp motor-allocation floor (D534), and mid-step field sub-tick division guard (D540); leaves out cell death, intercellular junctions on dormant slots, mechanical septum contraction, and non-CPU/RK4/X2/Phase-2c-continuum modes; no pre-registered comparison yet.
- **Source:** [`docs/DECISIONS.md` (D548)](../../../DECISIONS.md#d548-23-dec-external-review-wave-a2--manual-division-historical-propulsion-replay-7d1f0059e--8fa16e9e6-closing-finding-4--88-engine-findings-landed)
- **Scoped records:**
  - `landed` ([`docs/DECISIONS.md` (D509)](../../../DECISIONS.md#d509-fr-65fr-73-phase-b1-cellsoperatormoving_slot_division1-91414880c-and-continuumreplaylean-order-review-fixes-434ed804d-landed)): FR-65/FR-73 Phase B1 moving_slot_division@1 operator landed on CPU with 2-round independent non-builder review and full stack gate.
  - `landed` ([`docs/DECISIONS.md` (D513)](../../../DECISIONS.md#d513-fr-65fr-73-phase-b2-b95005ded-and-moving_slot_division--spatial_replay-hygiene-fixes-46ea58787-landed)): FR-65/FR-73 Phase B2 LiveMotorSession online division and empty-population hygiene fixes landed on CPU with 2-round independent review.
  - `landed` ([`docs/DECISIONS.md` (D534)](../../../DECISIONS.md#d534-20-december-external-review-wave-all-8-engine-findings--lean-motor-allocation-rounding-landed-as-3-head-stack-5925f9107-e67424344-b580f46fe)): Exact Dekker/Veltkamp _two_prod motor-allocation floor (Lean moving-slot-rotors 48/48 cleared), chronological daughter placement, and observation-invariant propulsion in LiveMotorSession landed on CPU with independent non-builder review and full stack gate.
  - `landed` ([`docs/DECISIONS.md` (D540)](../../../DECISIONS.md#d540-three-priority-moving-swimmer-upgrades--exact-motor-timing-4c3f536ce-compensated-restaging-accounting-eb075ed13-and-one-physical-box-contact-across-mesh-sizes-fe6bcd526-landed)): Mid-step field sub-tick division guard (field_substep_elapsed_s == 0.0) landed alongside exact motor-event sub-stepping on CPU with independent non-builder review and full stack gate.
  - `landed` ([`docs/DECISIONS.md` (D548)](../../../DECISIONS.md#d548-23-dec-external-review-wave-a2--manual-division-historical-propulsion-replay-7d1f0059e--8fa16e9e6-closing-finding-4--88-engine-findings-landed)): Manual-division historical propulsion replay hardening in LiveMotorSession (sparse boundary snapshots, explicit empty propulsion sub-segments, session-token reload guard, immutable base port positions) landed on CPU with 2-round independent non-builder audit and full Lane B stack gate.

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/operators/moving_slot_division.py`](../../../../src/cells/operators/moving_slot_division.py), class `MovingSlotDivision` (`cells.operators.moving_slot_division`).
- Runs in `cells.model.resolved_pump_composite@1`.
- Manifest entry: (operator, `cells.operator.moving_slot_division@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.operator.moving_slot_division@1`.

<!-- /generated -->

Further reading: [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md);
[the composite](../../../PUMP_COMPOSITE.md).
