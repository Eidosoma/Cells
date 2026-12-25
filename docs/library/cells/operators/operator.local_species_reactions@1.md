# Local reactions on the shared species inventory (`cells.operator.local_species_reactions@1`)

**In one sentence:** Local reactions convert dissolved substances within cells and finite outside spaces on the shared inventory, conserving matter, charge, and free energy across driven and reversible enzymatic networks.

## In plain words

Molecules transported across membranes or between compartments also undergo chemical transformation
inside each compartment. This [operator](../../GLOSSARY.md#operator) runs one reaction network
directly on the inner model's [species rows](../../GLOSSARY.md#species-row) at cells and
[finite nodes](../../GLOSSARY.md#finite-node), acting as Strang halves in a
[split step](../../GLOSSARY.md#split-step) around transport. Every reaction declares integer
[stoichiometry](../../GLOSSARY.md#stoichiometry), conserves electric charge, and obeys moiety
conservation unless declared as a pure source or sink. Passive reactions obey detailed
balance—either elementary ideal mass action or saturable, catalysed, allosterically regulated
enzymatic kinetics with multi-step affinity sharing—while driven mass-action and Michaelis–Menten
laws model open or irreversible steps. Exact free-energy changes close the material and energy
[ledgers](../../GLOSSARY.md#ledger) beside rapid proton [buffers](../../GLOSSARY.md#buffer) and
osmotic volume changes. Left out: reactions in [held baths](../../GLOSSARY.md#held-bath), stiff
implicit integration, multi-ligand reacting speciation, and direct reactions on continuum staging
ports.

## Seen from each field

- **Biology:** intracellular metabolic pathways, reversible enzyme networks, allosteric feedback,
  catalytic substrate conversion, and extracellular reaction-diffusion morphogen networks.
- **Chemistry:** moiety- and charge-conserving reaction networks with ideal dilute chemical
  potentials, standard potentials $\mu_s^\circ(c_0)$, Haldane-consistent reversible modular rate
  laws, and rapid monoprotic proton-buffer equilibrium.
- **Physics:** Strang-split SSPRK(3,3) local reaction dynamics with exact First-Law free-energy
  closure, zero unexplained [work](../../GLOSSARY.md#work) on passive nodes, consistent
  [heat](../../GLOSSARY.md#heat) attribution, and exact local detailed balance
  $J^+/J^- = e^{-\Delta G/RT}$.
- **Computing:** one composite operator dispatched statically between minimal
  `LocalSpeciesReactions` (legacy mass-action, Michaelis–Menten, and elementary passive networks)
  and FR-89 `ExtendedLocalSpeciesReactions` (when
  `cells.species_reaction.reversible_saturable_detailed_balance@1` is declared) so unused FR-89
  state and layout arrays add zero cost to legacy worlds while `MANIFEST_VARIANTS` surfaces all
  fields in the declarations manifest.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Operator, interface `cells.operator@1` ([its fields](../../DECLARATIONS_FORMAT.md#operators)) |
| ID | `cells.operator.local_species_reactions@1`; definitions write `cells.operator.local_species_reactions@1` |
| Runs in | `cells.model.resolved_pump_composite@1`, its host. Definitions of `cells.model.resolved_pump_composite@1` can declare it |
| Where it acts in the step | A split part, by `ssprk33_unidirectional_stage_condition_exact_bookings@1`; scheduled by `reaction_controls` |
| Needs | No law or kind |
| Provenance | Not yet extracted: the composite's operator contract has no provenance field yet |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Field | Role | Axes | Unit | Which way is positive |
| --- | --- | --- | --- | --- |
| `volume` | Reads (current, at the split stage) | | pL | |
| `extracellular_volume` | Reads (current, at the split stage) | | pL | |
| `active` | Reads (current, at the split stage) | | 1 | |
| `active` | Reads (reference, at the end stage) | | 1 | |
| `outside_active` | Reads (fixed, at the split stage) | | 1 | |
| `extracellular_amount_reference` | Reads (fixed, at the split stage) | | fmol | |
| `reaction_extent_fmol` | Owns | reaction_route | fmol | From reactants to products: "a positive extent is net forward progress since the start: the route has turned its reactants into its products; a driven route's is zero or more" |
| `reaction_produced_fmol` | Owns | species, cell_slot | fmol | Not stated |
| `reaction_consumed_fmol` | Owns | species, cell_slot | fmol | Not stated |
| `reaction_outside_produced_fmol` | Owns | species, extracellular_slot | fmol | Not stated |
| `reaction_outside_consumed_fmol` | Owns | species, extracellular_slot | fmol | Not stated |
| `reaction_dissipated_energy_pJ` | Owns; heat | cell_slot | pJ | Not stated |
| `reaction_outside_dissipated_energy_pJ` | Owns; heat | extracellular_slot | pJ | Not stated |
| `reaction_work_pJ` | Owns; work | cell_slot | pJ | Not stated |
| `reaction_outside_work_pJ` | Owns; work | extracellular_slot | pJ | Not stated |
| `reaction_standard_energy_pJ` | Owns | cell_slot | pJ | Not stated |
| `reaction_outside_standard_energy_pJ` | Owns | extracellular_slot | pJ | Not stated |
| `reaction_energy_magnitude_pJ` | Owns | cell_slot | pJ | Not stated |
| `reaction_outside_energy_magnitude_pJ` | Owns | extracellular_slot | pJ | Not stated |
| `reaction_route_heat_pJ` | Owns | reaction_route | pJ | Not stated |
| `reaction_rate_fmol_per_s` | Provides | | fmol/s | From reactants to products: "a positive rate runs the route forward, its reactants into its products; a passive route's is its forward flux less its reverse flux, a driven route's is zero or more" |
| `reaction_affinity_RT` | Provides | | 1 | reactants less products: "A/RT, the reactants' chemical potential less the products' over RT (minus the reaction's free energy over RT): positive drives a passive route forward, zero at its equilibrium; 0 on driven routes" |
| `reaction_dissipation_rate_pJ_per_s` | Provides | | pJ/s | Not stated |
| `reaction_multiplier` | Controls | | Not stated | |

Writes into other pieces' fields: `amount_increment`, booked in `reaction_produced_fmol` and `reaction_consumed_fmol` and `extracellular_amount_increment`, booked in `reaction_outside_produced_fmol` and `reaction_outside_consumed_fmol`. Ledgers: none. Records: `reaction_extent_fmol` (cumulative), `reaction_produced_fmol` (cumulative), `reaction_consumed_fmol` (cumulative), `reaction_outside_produced_fmol` (cumulative), `reaction_outside_consumed_fmol` (cumulative), `reaction_standard_energy_pJ` (cumulative), `reaction_outside_standard_energy_pJ` (cumulative), `reaction_energy_magnitude_pJ` (cumulative), `reaction_outside_energy_magnitude_pJ` (cumulative), `reaction_rate_fmol_per_s` (rate), `reaction_affinity_RT` (level), `reaction_route_heat_pJ` (cumulative) and `reaction_dissipation_rate_pJ_per_s` (rate).

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

None declared.

<!-- /generated -->

**Shared inventory, stoichiometry, and thermodynamics.** Each reaction $r$ acts locally at a cell
or finite extracellular node $i$ of volume $V_i > 0$ (pL) on declared species amounts
$n_{s,i} > 0$ (fmol) with concentrations $c_{s,i} = n_{s,i}^{\text{eff}}/V_i$ (mM), where
$n_{H,i}^{\text{eff}} = V_i h_i$ uses equilibrium free proton concentration $h_i$ (mM) at routed
monoprotic buffered nodes and $n_{s,i}^{\text{eff}} = n_{s,i}$ otherwise. Integer reactant and
product counts $\alpha_{r,s}, \beta_{r,s} \in \mathbb{Z}_{\ge 0}$ define net stoichiometry
$\nu_{r,s} = \beta_{r,s} - \alpha_{r,s}$ (1), conserving electric charge
$\sum_s \nu_{r,s} z_s = 0$ (1) and every declared and model-level moiety on closed reactions
(open reactions must be pure sources $\nu_{r,s} \ge 0$ or pure sinks $\nu_{r,s} \le 0$). At
temperature $T$ (K), gas constant $R = 8.314462618$ J/(mol K), thermal scale
$RT = 10^{-3} R T$ (pJ/fmol), standard concentration $c_0 > 0$ (mM), and declared standard
potentials $\mu_s^\circ(c_0)/RT$ (1), the dimensionless reaction free energy $X_r$ (1) and affinity
$A_r/RT$ (1) are

$$\Delta g_r^\circ = \sum_s \nu_{r,s}\frac{\mu_s^\circ(c_0)}{RT}, \qquad X_r(\mathbf{c}) = \Delta g_r^\circ + \sum_s \nu_{r,s}\bigl(\ln c_s - \ln c_0\bigr), \qquad \frac{A_r}{RT} = -X_r(\mathbf{c}).$$

**Reaction rate laws.** With scheduled piecewise-constant multiplier $m_r \ge 0$ (1) and optional
Hill modulation product $\Phi_r(\mathbf{c}) \in (0, 1]$ (1, activating
$x^n/(K^n + x^n)$ or inhibiting $K^n/(K^n + x^n)$ with $K > 0$ mM and $n > 0$):

1. *Driven `mass_action`* (order $q = \sum_s \alpha_{r,s} \le 3$, rate constant $k_r \ge 0$
   $\text{mM}^{1-q}/\text{s}$): $J_r = m_r \Phi_r k_r V_i \prod_s c_s^{\alpha_{r,s}}$ (fmol/s).
2. *Driven `michaelis_menten`* (reactants $\{S: 1\}$, $K_M > 0$ mM):
   $J_r = m_r \Phi_r \kappa_r c_S / (K_M + c_S)$ (fmol/s), with catalytic scale
   $\kappa_r = V_i k_{\text{cat}} c_E$ (fmol/s) for read-only catalyst $E$ ($k_{\text{cat}} \ge 0$
   $\text{s}^{-1}$) or $\kappa_r = V_i V_{\max}$ ($V_{\max} \ge 0$ mM/s) when uncatalysed.
3. *Passive `cells.species_reaction.ideal_detailed_balance_mass_action@1`* (closed, no factors,
   $\sum\alpha, \sum\beta \le 3$, $k_f > 0$ $\text{s}^{-1}$):
   $J_r = m_r V_i c_0 k_f \bigl[\prod_s (c_s/c_0)^{\alpha_{r,s}} - e^{\Delta g_r^\circ}\prod_s (c_s/c_0)^{\beta_{r,s}}\bigr]$
   (fmol/s).
4. *FR-89 passive `cells.species_reaction.reversible_saturable_detailed_balance@1`* (dispatched
   statically to `ExtendedLocalSpeciesReactions`; closed, $1 \le \sum\alpha, \sum\beta \le 16$
   [raised from 12 in D550, with optional parse-validated `lumped_elementary_witness`
   decompositions], strictly positive rate parameter $k_{\text{cat}} > 0$ $\text{s}^{-1}$ with
   read-only catalyst $E$ or $V_{\max} > 0$ mM/s when uncatalysed giving $\kappa_r > 0$ fmol/s,
   per-species Michaelis saturation map `saturation_mM` $K_{r,s} > 0$ mM over any subset
   $\mathcal{S}_r$ of participating species, `denominator`
   $\in \{\text{"common\_modular"}, \text{"independent"}\}$, integer Horiuti–Boreskov
   `affinity_share` $m \in [1, 8]$, strictly positive Hill or leaky basal-Hill factors
   $\Phi_{\text{mod},r} \in (0, 1]$ with $b_f \in [0, 1)$, and optional detailed-balance-preserving
   symmetric constitutive modifiers [`collective_team_activity`, `workload_competition`,
   `rational_activity_factor`, `power_binding`, `discrete_motor_gate`, `precursor_renewal`] plus
   declarative `export_extended_reaction_graph`, D550). With per-share exponents
   $\tilde\alpha_{r,s} = \alpha_{r,s}/m$, $\tilde\beta_{r,s} = \beta_{r,s}/m$,
   $y_r = X_r / m$, log-space ratios $u_{r,s} = \ln c_s - \ln K_{r,s}^{\text{eff}}$ (using
   $K_{r,s}$ for $s \in \mathcal{S}_r$ and $c_0$ otherwise), and bind-time static Haldane log-ratio
   $\gamma_{0,r}$:

$$J_r = \frac{m_r \kappa_r \Phi_{\text{mod},r}}{D_r}\bigl(N_{+,r} - N_{-,r}\bigr) = J_r^+ - J_r^-, \qquad \frac{J_r^+}{J_r^-} \equiv e^{-X_r},$$

   with $D_r = \prod_{s \in \mathcal{S}_r}(1 + c_s/K_{r,s})^{\tilde\alpha_{r,s}} + \prod_{s \in \mathcal{S}_r}(1 + c_s/K_{r,s})^{\tilde\beta_{r,s}} - 1$
   (`common_modular`) or
   $D_r = \prod_{s \in \mathcal{S}_r}(1 + c_s/K_{r,s})^{\tilde\alpha_{r,s} + \tilde\beta_{r,s}}$
   (`independent`), evaluated in log space via $\operatorname{logaddexp}$, $\operatorname{expm1}$,
   and $\operatorname{log1p}$ so $J_r = 0 \iff X_r = 0$ on active routes ($m_r > 0$, with
   $J_r = J_r^+ = J_r^- = 0$ when $m_r = 0$) and the exact unidirectional split $(J_r^+, J_r^-)$
   closes both one-way labels and detailed balance.

**Strang-split SSPRK(3,3) half-step and stage bounds.** Around each transport step of length
$\Delta t$ (s), each half-step of duration $h = \Delta t / 2$ (s) advances every node by
three-stage SSPRK(3,3):

$$Y_1 = n, \qquad Y_2 = n + h\,\nu J(Y_1), \qquad Y_3 = n + \tfrac{h}{4}\,\nu\bigl(J(Y_1) + J(Y_2)\bigr), \qquad \Delta\xi = \tfrac{h}{6}\bigl(J(Y_1) + J(Y_2) + 4 J(Y_3)\bigr), \qquad \Delta n = \nu\,\Delta\xi.$$

Every stage enforces unidirectional SSP positivity $h \max_{s,i} L_{s,i}(Y_k) \le 1/2$ (with
unidirectional depletion load $L_{s,i}$ in $\text{s}^{-1}$), the rapid proton-buffer lag envelope
on buffered nodes (restricted to routed buffered nodes via `reaction_routed_node_mask` on
`ExtendedLocalSpeciesReactions` so unrouted buffered outside nodes such as exterior continuum ports
are skipped), and strict positivity of all stages and endpoints (except on declared neutral
`initially_empty` finite extracellular rows under legacy driven `mass_action`, where exact zero is
admitted). `ExtendedLocalSpeciesReactions` additionally enforces the $O(\text{entries})$ spectral
bound $h \max_i \rho_{\text{bound}, i}(Y_k) \le 1$, where
$\rho_{\text{bound}, i} = \min(\sum_{r\text{ at }i}\Lambda_r,\; \max_s G_{s,i})$ (with
$\Lambda_r, G_{s,i}, \rho_{\text{bound}, i}$ in $\text{s}^{-1}$); monotone contraction is proved in
the equilibrium-linearization domain ($X_r = 0$), while away from equilibrium the bound acts as an
$O(\text{entries})$ stiffness guard backed by the direct fail-closed per-half-step passive-heat
checks below. Inactive routes and idle steps preserve state arrays bit for bit.

**Free-energy, heat, work, and per-route diagnostics.** Over each half-step, the exact free-energy
change on touched rows at node $i$ is
$\Delta G_i^* = \Delta G_{\text{ideal},i} + \Delta G_{\text{std},i} + \Delta S_{c,i}$ (pJ), where
$\Delta G_{\text{std},i} = \sum_s RT(\mu_s^\circ/RT - \ln c_0)\Delta n_{s,i}$ (pJ) is owned in
`reaction_standard_energy_pJ` / `reaction_outside_standard_energy_pJ` and $\Delta S_{c,i}$ (pJ) is
the monoprotic proton-buffer speciation term. By node class: driven-only nodes book
$W_i = \Delta G_i^*$, $H_i = 0$; passive-only nodes book $H_i = -\Delta G_i^*$, $W_i = 0$; mixed
nodes book $H_i = \sum_{r\text{ at }i} H_r$ and $W_i = \Delta G_i^* + H_i$ using the per-route
hybrid (average-vector-field divided-potential share when non-reversing—and additionally
$H_r^{\text{share}} \ge 0$ in `ExtendedLocalSpeciesReactions`—else non-negative stage quadrature),
so $W_i - H_i = \Delta G_i^*$ closes the energy ledger identically. `ExtendedLocalSpeciesReactions`
checks raw passive-only $-\Delta G_i^* \ge -10^{-12}$ pJ and per-route $H_r \ge -10^{-12}$ pJ
fail-closed with zero silent clamping, books cumulative diagnostic per-route heat in
`reaction_route_heat_pJ` (outside `HEAT_FIELDS`, summing to $H_i$ without double-counting the
energy ledger), and reports instantaneous dissipation
`reaction_dissipation_rate_pJ_per_s` $= J_r A_r = RT\,J_r(A_r/RT) = -RT\,J_r X_r \ge 0$ (pJ/s) on
active passive routes ($0$ on driven or inactive routes).

**Refused, never repaired ([refusal](../../GLOSSARY.md#refusal)):** charge-changing reactions,
moiety-violating closed reactions (local or model-level), open passive reactions, held-bath sites,
RK4, non-deterministic GPU (buffered or rotor-coupled passive networks require CPU FP64 or GPU FP64
with `XLA_FLAGS` unambiguously setting `--xla_gpu_deterministic_ops=true`, D550; refused without
the flag) or driven/open/template networks beside proton buffers or rotors, molecularity above 3
(legacy) or 16 (FR-89 extended, D550), invalid `lumped_elementary_witness` stoichiometry or
thermodynamics, invalid constitutive modifier parameters or non-finite modifier evaluations in step
or observation paths (D550, D555), `affinity_share` outside `1..8`, denominators other than
`"common_modular"` or `"independent"`, invalid `saturation_mM` or `basal_fraction`, conflicting
`catalyst`/rate keys, turnover co-writers, non-water volume changers on read or routed nodes, water
ordered after the reaction network, any volume changer (including water) beside proton buffers or
rotors, multi-ligand reacting buffers, direct reaction routes on continuum staging ports, and any
runtime positivity, stage-bound, spectral-bound, buffer-lag, or passive-heat violation.

**Assumptions and what it leaves out:** well-mixed local nodes, ideal dilute or monoprotic
rapid-buffer thermodynamics, explicit SSPRK(3,3) stepping (no stiff implicit solver), no
multi-ligand reacting speciation, and no direct reaction routes on continuum staging ports.

## Sources

<!-- generated: provenance -->

Provenance: not yet extracted; the composite's operator contract has no provenance field yet.

<!-- /generated -->

| Work | What was taken | Mark |
| --- | --- | --- |
| Local shared-inventory reaction operator, unidirectional SSPRK(3,3) stage condition, and per-route hybrid mixed-node bookings | Operator architecture, step condition, and exact free-energy ledger bookings | Der: derived for this piece in [the shared-inventory reactions design note](../../../SHARED_INVENTORY_REACTIONS_DESIGN.md) |
| Gottlieb, Shu & Tadmor (2001), strong-stability-preserving high-order time discretization | Three-stage SSPRK(3,3) Butcher weights and positivity property | Relayed via [the shared-inventory reactions design note](../../../SHARED_INVENTORY_REACTIONS_DESIGN.md) |
| McLachlan, Quispel & Robidoux (1999), geometric integration using discrete gradients | Divided-difference chemical potential share for passive routes | Relayed via [the shared-inventory reactions design note](../../../SHARED_INVENTORY_REACTIONS_DESIGN.md) |
| Liebermeister, Uhlendorf & Klipp (2010), modular rate laws; Haldane (1930) / Cornish-Bowden (2012), reversible enzyme kinetics | `common_modular` and `independent` saturable denominators and Haldane thermodynamic consistency | Relayed via [the FR-89 reversible metabolic network design note](../../../REVERSIBLE_METABOLIC_NETWORK_COMPOSITION_DESIGN.md) |
| FR-89 Horiuti–Boreskov affinity-share extension, log-space evaluation, $O(\text{entries})$ equilibrium spectral bound, and buffered divided-potential per-route heat allocation | `ExtendedLocalSpeciesReactions` kernel, spectral stage guard, mixed-node amendment, and `reaction_route_heat_pJ` accounting | Der: derived for this piece in [the FR-89 reversible metabolic network design note](../../../REVERSIBLE_METABOLIC_NETWORK_COMPOSITION_DESIGN.md) |

All stoichiometries, standard potentials, rate constants, saturation constants, Hill constants, and
control schedules belong to each definition, not to this operator.

## How it is checked

<!-- generated: tests -->

Declared test: not yet extracted; the composite's operator contract has no test field yet.

<!-- /generated -->

- **Analytical and independent references:** face-free species-only worlds check exact First-Law
  closure to machine rounding; independent NumPy $\Delta G$ references check every law; a 60-digit
  decimal oracle verifies `common_modular` and `independent` saturable fluxes and unidirectional
  splits across affinity shares $1\text{–}8$, $|X| \le 500$, and extreme $c/K$ ratios;
  `1 mM` $\leftrightarrow$ `1000 mM` standard-state frame invariance and zero-concentration
  regularity down to $10^{-15}$ mM are checked directly; isolated half-steps verify third-order
  ($8\times$) convergence and Strang-split composites verify second-order ($4\times$) convergence.
- **Conservation, composition, and diagnostics:** exact integer charge and local/model-level moiety
  conservation, FR-68 exact rational Wegscheider loop closure, bitwise idleness at zero multiplier,
  zero unexplained work on passive-only nodes, exact per-route `reaction_route_heat_pJ` closure to
  node heat (both non-reversing and reversing steps), FR-42/FR-58 one-way label and conversion-stage
  closure, and compiled multi-physics worlds composing FR-89 networks with bioenergetic cycles,
  coupled rotors, scheduled buffered held baths, overlapping and buffered/charged 3D continuum
  fields, and compile-once live motor sessions.
- **Planted errors caught:** 4-on-4 high-molecularity equilibrium overshoot caught by the spectral
  contraction bound, the exact 4-species negative-endpoint-share mixed-node counterexample caught
  by the amended mixed-node heat rule, `"convenience"` denominator and invalid `basal_fraction`,
  stoichiometry, moiety, charge, catalyst, port, buffer, and solver refusals, and missing run-view
  declarations.
- **Static absence:** legacy and non-FR-89 worlds dispatch to minimal `LocalSpeciesReactions` with
  zero compiled-graph diff and zero extra state or layout arrays.
- **Recorded evidence, with its scope:** initial shared-inventory reactions (D152, `mg0c-turing-v1`),
  FR-43 / D315, and exchangeable-label stages (FR-58) are logged in
  [the November 2026 progress archive](../../../history/PROGRESS_2026-11-08_TO_2026-11-25.md), and
  sparse per-entry scaling (D466), FR-89 reversible saturable metabolic networks (D497, hardened
  D499/D504/D512/D518), D550 extensions (`EXTENDED_MAX_MOLECULARITY = 16`, validated
  `lumped_elementary_witness`, six symmetric constitutive modifiers, `export_extended_reaction_graph`,
  and deterministic GPU buffered/rotor admission), and D555 canonical sorted dict ordering and
  observation-path finiteness in [Progress](../../../../PROGRESS.md). No qualification status level
  is claimed on this page.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Landed on CPU FP64 and, beside proton buffers/rotors, deterministic GPU FP64 strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (D550; refused without flag; neutral initially_empty, moving_slot_division@1, and isopotential_partition@1 compositions stay CPU-only) with independent non-builder reviews and full stack gates (D497, D512, D518, D550, D555): Strang-split SSPRK(3,3) local reactions on the shared species inventory covering driven mass_action/michaelis_menten, passive ideal_detailed_balance_mass_action@1 (cap 3), and FR-89 reversible_saturable_detailed_balance@1 (EXTENDED_MAX_MOLECULARITY = 16, validated lumped_elementary_witness, 6 detailed-balance symmetric kinetic modifiers, export_extended_reaction_graph, canonical sorted dict ordering, and observation-path finiteness); leaves out held-bath reactions, RK4, stiff implicit integration, multi-ligand reacting speciation, and direct reactions on continuum staging ports; no pre-registered biological comparison yet.
- **Source:** [`docs/DECISIONS.md` (D555)](../../../DECISIONS.md#d555-24-dec-external-review-remediation-wave-2--fused-cuda-auditenvclockverifiervram-2d60921f3--c5eaa18c9-fr-89-canonical-reload--observation-finiteness-ef8f1ce3e--b7c601fcc-and-visualizer-head-26-d552-refresh-88cf21e46--a8b5d6087-landed)
- **Scoped records:**
  - `landed` ([`docs/DECISIONS.md` (D497)](../../../DECISIONS.md#d497-wave-2-landed-via-3-head-lane-a-full-src-stack-gate--fr-89-e4b1ed8a3-fr-88-0e8d3a4eb-and-fr-84-phase-2c-f0ad458b4)): FR-89 static-dispatched ExtendedLocalSpeciesReactions (reversible_saturable_detailed_balance@1, common_modular/independent denominators, affinity share 1..8, Hill/basal-Hill factors, spectral contraction bound, per-route reaction_route_heat_pJ, and bioenergetic/rotor/buffered/continuum composition) landed on CPU with independent review and full stack gate (later float64/subnormal hardened in D499, D504, D512, D518).
  - `landed` ([`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)): Raised EXTENDED_MAX_MOLECULARITY from 12 to 16 with parse-validated lumped_elementary_witness decompositions, six detailed-balance-preserving symmetric kinetic modifiers (collective_team_activity, workload_competition, rational_activity_factor, power_binding, discrete_motor_gate, precursor_renewal), declarative export_extended_reaction_graph, and deterministic GPU FP64 admission beside proton buffers/rotors strictly under unambiguous --xla_gpu_deterministic_ops=true (refused without flag).
  - `landed` ([`docs/DECISIONS.md` (D555)](../../../DECISIONS.md#d555-24-dec-external-review-remediation-wave-2--fused-cuda-auditenvclockverifiervram-2d60921f3--c5eaa18c9-fr-89-canonical-reload--observation-finiteness-ef8f1ce3e--b7c601fcc-and-visualizer-head-26-d552-refresh-88cf21e46--a8b5d6087-landed)): Canonical sorted dict key ordering across FR-89 modifier parsers, lumped_elementary_witness, saturable reactions, and graph exports for bitwise snapshot reload and permutation-invariant team sums, plus LOG_EXP_MAX and finiteness enforcement on power_binding and composed modifiers across step and observation paths.

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/operators/species_reactions.py`](../../../../src/cells/operators/species_reactions.py), class `LocalSpeciesReactions` (`cells.operators.species_reactions`).
- Runs in `cells.model.resolved_pump_composite@1`.
- Manifest entry: (operator, `cells.operator.local_species_reactions@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.operator.local_species_reactions@1`.

<!-- /generated -->

Further reading: [the shared-inventory reactions design note](../../../SHARED_INVENTORY_REACTIONS_DESIGN.md);
[the FR-89 reversible metabolic network design note](../../../REVERSIBLE_METABOLIC_NETWORK_COMPOSITION_DESIGN.md);
[the composite](../../../PUMP_COMPOSITE.md).
