# Continuous cell volume and membrane growth (`cells.operator.cell_growth@1`)

**In one sentence:** Expands active cell volumes and membrane areas continuously while conserving solute inventories, two-plate charge, and exact buffered chemical and electrostatic free energy.

## In plain words

Growing cells steadily increase their internal volume and expand their surrounding membrane while
continuing to exchange ions, buffer intracellular protons, run metabolic reactions, turn rotary
motors, and swim through a three-dimensional diffusing field. This
[operator](../../GLOSSARY.md#operator) advances each growing cell's volume and coupled membrane
area, capacitance, and optional channel units on exact split half-steps, updating the shared
membrane entity state and closing the composite energy [ledger](../../GLOSSARY.md#ledger).
Intracellular dilution accounts for both unbuffered solutes and rapid
[buffer](../../GLOSSARY.md#buffer) equilibria without bulk subtraction, while expanding membrane
capacitance preserves fixed-node plate charge and books exact electrostatic relaxation
[heat](../../GLOSSARY.md#heat) or reversible [work](../../GLOSSARY.md#work). Left out: cell
division, osmotic shrinkage, excluded-volume exterior fluid displacement, and active membrane
retrieval.

## Seen from each field

- **Biology:** continuous rod elongation, spherical growth, or scheduled surface expansion of
  metabolizing and swimming cells with live rate modulation.
- **Chemistry:** exact volume-coupled chemical dilution free energy across unbuffered solutes,
  monoprotic proton buffers, and general multi-ligand rapid-binding equilibria.
- **Physics:** fixed-charge two-plate capacitor expansion with exact sum-of-squares relaxation heat
  or Maxwell-stress electromechanical work, zero spurious electrode charge on grounded finite ports,
  and a dilute-suspension volume-fraction guard against a 3D continuum grid.
- **Computing:** a split composite operator requiring `cells.operator.membrane_entity_state@1`,
  pure FP64 JAX/NumPy kernels with zero-recompilation live control overlays in `LiveMotorSession`,
  and exact static absence when omitted.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Operator, interface `cells.operator@1` ([its fields](../../DECLARATIONS_FORMAT.md#operators)) |
| ID | `cells.operator.cell_growth@1`; definitions write `cells.operator.cell_growth@1` |
| Runs in | `cells.model.resolved_pump_composite@1`, its host. Definitions of `cells.model.resolved_pump_composite@1` can declare it |
| Where it acts in the step | A split part, by `exact_volume_area_growth_half_steps@1`; scheduled by `growth_controls` |
| Needs | `cells.operator.membrane_entity_state@1` before it in the operator list |
| Provenance | Not yet extracted: the composite's operator contract has no provenance field yet |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Field | Role | Axes | Unit | Which way is positive |
| --- | --- | --- | --- | --- |
| `membrane_area` | Reads (current, at the split stage) | | m2 | |
| `membrane_capacitance` | Reads (current, at the split stage) | | F | |
| `growth_volume_increment_pL` | Owns | cell_slot | pL | Not stated |
| `growth_booked_volume_pL` | Owns | cell_slot | pL | Not stated |
| `growth_inserted_area_m2` | Owns | membrane_slot | m2 | Not stated |
| `growth_inserted_capacitance_F` | Owns | membrane_slot | F | Not stated |
| `growth_inserted_units` | Owns | channel_slot | units | Not stated |
| `growth_image_charge_C` | Owns | extracellular_slot | C | Not stated |
| `growth_volume_work_pJ` | Owns; work | cell_slot | pJ | Not stated |
| `growth_cap_dissipated_energy_pJ` | Owns; heat | membrane_slot | pJ | Not stated |
| `growth_cap_work_pJ` | Owns; work | membrane_slot | pJ | Not stated |
| `growth_energy_magnitude_pJ` | Owns | cell_slot | pJ | Not stated |
| `growth_cap_energy_magnitude_pJ` | Owns | membrane_slot | pJ | Not stated |
| `volume` | Provides | | pL | Not stated |
| `growth_cell_volume_pL` | Provides | | pL | Not stated |
| `growth_cell_length_m` | Provides | | m | Not stated |
| `growth_cap_heat_pJ` | Provides | | pJ | Not stated |
| `growth_cap_electromechanical_work_equiv_pJ` | Provides | | pJ | Not stated |
| `max_voxel_volume_fraction` | Provides | | 1 | Not stated |
| `growth_volume_rate_pL_s` | Controls | | pL/s | |
| `growth_area_rate_m2_s` | Controls | | m2/s | |

Writes into other pieces' fields: `membrane_area_increment_m2`, booked in `growth_inserted_area_m2`, `membrane_capacitance_increment_F`, booked in `growth_inserted_capacitance_F`, `population_abundance_increment`, booked in `growth_inserted_units`, `electrode_charge_transferred_C`, booked in `growth_image_charge_C` and `electrode_work_pJ`, booked in `growth_cap_dissipated_energy_pJ`, `growth_cap_work_pJ` and `growth_cap_energy_magnitude_pJ`. Ledgers: `growth_volume`. Records: `growth_volume_increment_pL` (amount), `growth_booked_volume_pL` (cumulative), `growth_inserted_area_m2` (cumulative), `growth_inserted_capacitance_F` (cumulative), `growth_inserted_units` (cumulative), `growth_image_charge_C` (cumulative), `growth_volume_work_pJ` (cumulative), `growth_cap_dissipated_energy_pJ` (cumulative), `growth_cap_work_pJ` (cumulative), `growth_energy_magnitude_pJ` (cumulative), `growth_cap_energy_magnitude_pJ` (cumulative), `growth_cell_volume_pL` (level), `growth_cell_length_m` (level), `growth_cap_heat_pJ` (cumulative), `growth_cap_electromechanical_work_equiv_pJ` (cumulative) and `max_voxel_volume_fraction` (level).

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

None declared.

<!-- /generated -->

**Volume and coupled geometry increments.** Over each Strang half-step of duration $h \ge 0$ (s),
each active declared growing cell $i$ with piecewise-constant non-negative volume rate
$r_{V,i} \ge 0$ (pL/s) and optional explicit area rate $r_{A,i} \ge 0$ ($\text{m}^2/\text{s}$)
advances its volume $V_i = V_{i,0} + \Delta V_i^{\text{cum}}$ (pL) by $\Delta V_i = r_{V,i}\,h$
(pL; zeroed when `view.active[i]` is false) and its cell surface area increment $\Delta A_i \ge 0$
($\text{m}^2$) by one of three exact laws (with $\Delta V_{i,\text{m}^3} = 10^{-15}\Delta V_i$):

$$\Delta A_i = \begin{cases} \dfrac{2}{R_i}\,\Delta V_{i,\text{m}^3},\quad \Delta L_i = \dfrac{\Delta V_{i,\text{m}^3}}{\pi R_i^2} & (\text{rod at constant radius } R_i\ \text{m}), \\[8pt] (36\pi)^{1/3} 10^{-10}\, V_i^{2/3}\,\operatorname{expm1}\!\left(\dfrac{2}{3}\operatorname{log1p}\!\left(\dfrac{\Delta V_i}{V_i}\right)\right) & (\text{isotropic sphere}), \\[8pt] r_{A,i}\,h & (\text{explicit}). \end{cases}$$

Each cell's declared patches $k$ split $\Delta A_i$ by `area_fraction` $f_k > 0$ ($\sum_k f_k = 1$),
writing $\Delta A_k = f_k \Delta A_i$ ($\text{m}^2$), $\Delta C_k = c_{m,k} \Delta A_k$ (F, specific
capacitance $c_{m,k} > 0\ \text{F}/\text{m}^2$), and $\Delta N_j = \rho_j \Delta A_k$ (units)
into `cells.operator.membrane_entity_state@1`.

**Exact buffered and unbuffered chemical dilution work.** Holding conserved species totals
$n_{s,i}$ (fmol) fixed across $V_i \to V_i' = V_i + \Delta V_i$ ($\sigma_i = V_i' / V_i > 0$), the
cancellation-free equilibrium free-energy change evaluated by `buffered_volume_change_pJ` is

$$\Psi_{\text{cell}}(n_i;\, V_i \to V_i') = 10^{-3} R T \left[-\sum_{u \in \mathcal{U}} n_{u,i}\ln\sigma_i + \sum_{\ell \in \mathcal{L}}\bigl(n_{L,\ell,i}\,d_\ell - V_i x_{1,\ell}\operatorname{expm1}(d_\ell + \ln\sigma_i)\bigr) - \sum_{b \in \mathcal{B}} n_{B,b,i}(\ln\sigma_i + \Delta\ln P_b)\right]\ \text{pJ},$$

with gas constant $R = 8.314462618\ \text{J}/(\text{mol}\cdot\text{K})$, temperature $T$ (K),
free-ligand shift $d_\ell = \ln(x_{2,\ell}/x_{1,\ell})$, and binder partition-function log-shift
$\Delta\ln P_b$. Each half-step accumulates $\Psi_{\text{cell}}(n_i; V_i \to V_i')$ into
`growth_volume_work_pJ` (pJ), while `ledger_terms` adds the volume-gauge bridge
$+\Psi_{\text{cell}}(n_i(t); V_{i,0} \to V_i(t))$ so the composite energy ledger telescopes
identically to $F_{\text{eq}}(n(t), V(t)) - F_{\text{eq}}(n_0, V_0)$ without modifying the inner
model or `cells.kind.rapid_proton_buffer@1`.

**Fixed-charge capacitance relaxation and accounting modes.** Expanding patch capacitances
$C_k \to C_k + \Delta C_k$ at fixed free-node charges shifts patch voltages $V_k \to V_k'$ (V) and
releases electrostatic energy

$$H_{\text{cap},k} = \frac{1}{2}\times 10^{12}\Bigl[C_k (V_k' - V_k)^2 + \Delta C_k (V_k')^2\Bigr] \ge 0\ \text{pJ},$$

summing over all active patches to $-\Delta U_{\text{cap}} + \sum_{b \in \text{res}} \phi_b \Delta Q_b$.
On grounded finite continuum ports (`reservoir = False`, `gauge = True`), exterior plate charge
$Q_{o_i} = -C_i V_{m,i} = -Q_{c,i}$ is strictly invariant and zero electrode charge is booked. In
Mode 1 (`capacitance_accounting = "dissipated_heat"`, default), $H_{\text{cap},k}$ is booked as
monotone non-negative heat in `growth_cap_dissipated_energy_pJ`; in Mode 2
(`"electromechanical_work"`), $W_{\text{cap},k} = -H_{\text{cap},k} \le 0$ is booked as reversible
work in `growth_cap_work_pJ` with zero heat.

**Dilute-suspension continuum validity guard.** When composed with
`cells.operator.continuum_field_exchange@1` (voxel volume $V_{\text{vox}}$ pL, stencil weights
$w_{p,\mathbf{v}}$), the operator computes

$$\phi_{\text{vol}}(\mathbf{v}, t) = \frac{1}{V_{\text{vox}}}\sum_{p} w_{p,\mathbf{v}}(t)\,V_{\text{port},p}(t)$$

and fails closed at definition time and runtime whenever
$\max_{\mathbf{v}} \phi_{\text{vol}}(\mathbf{v}, t) > \phi_{\max}$ (`max_dilute_volume_fraction`,
default $0.10$).

**Refused, never repaired ([refusal](../../GLOSSARY.md#refusal)):** negative volume or area rates,
explicit area rates on geometry-coupled cells, floating capacitor components, non-CPU or RK4 runs
beside rotors, simultaneous non-closer writers of `membrane_capacitance_increment_F`, non-positive
volumes or invalid speciation states, and $\max_{\mathbf{v}}\phi_{\text{vol}} > \phi_{\max}$.

**Assumptions and what it leaves out:** non-negative growth rates only, uniform specific membrane
capacitance per declared patch, ideal dilute or rapid-equilibrium intracellular thermodynamics,
fixed-voxel dilute exterior continuum (no excluded-volume fluid displacement or cell-cell pushing),
and no division or lysis events.

## Sources

<!-- generated: provenance -->

Provenance: not yet extracted; the composite's operator contract has no provenance field yet.

<!-- /generated -->

| Work | What was taken | Mark |
| --- | --- | --- |
| Continuous growth architecture, two-plate grounded-finite capacitance accounting, volume-gauge ledger telescoping, and dilute volume-fraction guard | All half-step, ledger, and guard equations | Der: derived for this piece in [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md) |
| Cancellation-free buffered volume-gauge energy $\Psi_{\text{cell}}$ | Shared `buffered_volume_change_pJ` kernel | Relayed from Phase A0 `src/cells/numerics/buffered_volume_gauge.py` via [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md) |
| Sum-of-squares fixed-charge capacitor relaxation identity | Per-patch $H_{\text{cap},k} \ge 0$ form | Standard electrostatic identity matching `cells.operator.scheduled_membrane_insertion@2` |

All physical parameters (cell geometry, specific capacitances, channel insertion densities, growth
rate schedules, and dilute-fraction caps) belong to each definition, not to this operator.

## How it is checked

<!-- generated: tests -->

Declared test: not yet extracted; the composite's operator contract has no test field yet.

<!-- /generated -->

- **Independent analytical and quadrature references:** expanding capacitor on a grounded finite
  Phase 2b port matches $V_m(t) = V_0 C_0 / C(t)$, $Q_c + Q_o = 0$, and
  $H_{\text{cap}} = \frac{1}{4} C_0 V_0^2$ in both Mode 1 and Mode 2; buffered growing cells
  (monoprotic and general multi-ligand) match independent `scipy.integrate.quad` envelope-theorem
  osmotic work and 80-digit `Decimal` reference roots to $< 10^{-12}$; and growing rod swimmers in
  `LiveMotorSession` match closed-form Happel–Brenner / Tirado–de la Torre hydrodynamic drag
  scaling ($\omega_{\text{ss}}(t)$ and $U_{\text{ss}}(t)$) with `compile_count == 1`, step-doubled
  X2 convergence, and 0-ULP restart/replay parity.
- **Planted errors caught:** zeroing the volume-gauge bridge $\Psi_{\text{cell}}$ breaks composite
  energy ledger closure; floating capacitor components are refused; exceeding
  `max_dilute_volume_fraction` fails closed at definition time and runtime; and negative growth
  rates or non-CPU/RK4 rotor compositions are refused.
- **Static absence:** omitting `cells.operator.cell_growth@1` preserves exact 0-diff compiled
  jaxprs on existing fixed-volume worlds.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Landed on CPU with full stack gate and 1-ULP voxel-cap fix (D505) for continuous rod, spherical, and explicit volume/area/capacitance growth with exact buffered chemical dilution and capacitance energy accounting; leaves out osmotic shrinkage, excluded-volume exterior fluid displacement, and active membrane retrieval; no pre-registered comparison yet.
- **Source:** [`docs/DECISIONS.md` (D503)](../../../DECISIONS.md#d503-engine-stack-2-landed--fr-65fr-73-phase-a1-cellsoperatorcell_growth1-065a51bc6-and-public-frozen-snapshot-demo-a-spatial-replay-v2-package-d87680e85)
- **Scoped records:**
  - `landed` ([`docs/DECISIONS.md` (D503)](../../../DECISIONS.md#d503-engine-stack-2-landed--fr-65fr-73-phase-a1-cellsoperatorcell_growth1-065a51bc6-and-public-frozen-snapshot-demo-a-spatial-replay-v2-package-d87680e85)): FR-65/FR-73 Phase A1 continuous cell growth operator and LiveMotorSession drag scaling landed on CPU.
  - `landed` ([`docs/DECISIONS.md` (D505)](../../../DECISIONS.md#d505-engine-stack-3-landed--cell_growth-1-ulp-voxel-cap-fix-468b1915d-and-fr-90-local_species_reactions1--isopotential_partition1-composition-0e567014f)): 1-ULP XLA reciprocal-division voxel-cap fix landed and independently verified across all 5 NumPy/JAX execution modes (60/60).

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/operators/cell_growth.py`](../../../../src/cells/operators/cell_growth.py), class `CellGrowth` (`cells.operators.cell_growth`).
- Runs in `cells.model.resolved_pump_composite@1`.
- Manifest entry: (operator, `cells.operator.cell_growth@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.operator.cell_growth@1`.

<!-- /generated -->

Further reading: [the growth and division design note](../../../GROWTH_DIVISION_MOVING_FIELD_DESIGN.md);
[the composite](../../../PUMP_COMPOSITE.md).
