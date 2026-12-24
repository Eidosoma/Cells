# FR-89: Reversible Intracellular Metabolic Network Kinetics and Full Bioenergetic + Rotor + Finite-Field Composition — Architectural Design Note (D142)

**Status:** Implemented (FR-89 landed D497 `e4b1ed8a3` with adviser amendments 2026-12-10; extended in D550 `b527e9aa5` / `8e56b0419` to `EXTENDED_MAX_MOLECULARITY = 16`, validated `lumped_elementary_witness`, 6 detailed-balance symmetric constitutive modifiers, `export_extended_reaction_graph`, and deterministic GPU buffered/rotor admission; hardened in D555 `b7c601fcc` for canonical sorted dict ordering and observation-path finiteness)  
**Baseline:** `main` `d7c7821c8` (originally audited at `f8d84c32e`)  
**Host model:** `cells.model.resolved_pump_composite@1` wrapping `cells.model.resolved_pump_tissue@3`  
**Primary operator & registries:** `cells.operator.local_species_reactions@1` (`src/cells/operators/species_reactions.py`), `src/cells/registry/buffered_proton_composition.py`, `src/cells/registry/species_registry.py`, `src/cells/registry/thermodynamic_consistency.py`, `src/cells/definitions/pump_composite_spec.py`, `src/cells/models/pump_composite.py`  
**Independent verification artifacts:** `/mnt/workspaces/Cells/fr89-design-20261209/audit_composition.py`, `/mnt/workspaces/Cells/fr89-design-20261209/verify_fr89_math.py`, and FR-89 unit/composition test suites

---

## Executive Summary

`cells.operator.local_species_reactions@1` previously admitted only one passive detailed-balance reaction law (`cells.species_reaction.ideal_detailed_balance_mass_action@1`), capped at side molecularity $\le 3$ with no substrate/product saturation, no read-only catalytic enzyme species, no positive allosteric modulation factors, and no Horiuti–Boreskov affinity share ($m = 1$ only). Meanwhile, the engine already possesses Frame-B transmembrane bioenergetic cycles (FR-82, FR-86), coupled multi-shaft viscous rotary motors with online control (FR-78, FR-85, FR-87), buffered held-bath scheduling (FR-83), and conservative moving continuum fields (FR-84 Phase 1 and Phase 2a).

**FR-89** completes reversible intracellular metabolic network kinetics and its full multi-physics composition while preserving exact thermodynamic closure and D148 zero-diff static-absence on all existing worlds:

1. **One unified, thermodynamically closed passive enzyme law** (`cells.species_reaction.reversible_saturable_detailed_balance@1`): combines optional read-only catalysis, per-species saturable Michaelis denominators (`common_modular` [Liebermeister, Uhlendorf & Klipp 2010] or `independent` [random-order independent binding; Liebermeister, Uhlendorf & Klipp 2010]), strictly positive allosteric Hill / basal-Hill modulation $\Phi_{\text{mod}}(\mathbf{c}) \in (0, 1]$, and our integer Horiuti–Boreskov affinity-share extension $m \in [1, 8]$ in an exact cancellation-free log-space form (`log(c) - log(K)` and `logaddexp(0.0, log(c) - log(K))` without forming `c / K` divisions) with exact local detailed balance $J^+/J^- \equiv e^{-\Delta G / RT}$, exact `1 mM` $\leftrightarrow$ `1 M` standard-state frame invariance, zero-concentration regularity ($J^+/c_r = O(c_r^{\alpha_r - 1})$, $J^-/c_p = O(c_p^{\beta_p - 1})$ bounded for every $m \in [1, 8]$), and fail-closed finite-result checks for all representable FP64 outputs.
2. **Lifted molecularity with an $O(\text{entries})$ equilibrium-contraction stage bound:** lifting per-side molecularity from `3` to `12` in FR-89 (subsequently raised to `EXTENDED_MAX_MOLECULARITY = 16` with optional parse-validated `lumped_elementary_witness` decompositions in D550; §6.1) reveals a genuine numerical hazard — on a 4-on-4 multi-cofactor reaction at $h \max_s L_s = 0.454 \le 0.5$, the reaction's equilibrium relaxation rate reaches $h|\lambda| = 3.60 > 2.5127$ (SSPRK(3,3)'s real stability limit), overshooting equilibrium and producing $-\Delta G^* = -1.463\times 10^{-4}\text{ pJ} < 0$. Adding the $O(\text{entries})$ spectral upper bound $h \max_i \rho_{\text{bound}, i} \le 1.0$, where $\rho_{\text{bound}, i} = \min(\sum_{r\text{ at }i}\Lambda_r,\; \max_s G_{s,i})$, proves monotone non-oscillatory contraction ($R(z) \in [1/3, 1)$) in the equilibrium linearization domain and restores strictly positive $-\Delta G^* > 0$ across all 1,807 random boundary steps tested, backed by direct fail-closed per-half-step energy checks (`-dG* >= -1e-12 pJ`).
3. **Exact passive-only and mixed-node heat booking with one explicit energy-rounding policy (zero silent clamping):**
   - Retains `species_reactions._buffer_energy_change`'s exact unrounded $\Delta h = (\Delta n_H / V) / \text{denom}$ formulation (`8.01x–8.11x` $O(h^3)$ heat convergence down to `1.87e-14 pJ`), extends divided potentials with the exact buffered proton term $\bar{\mu}_H^{\text{buf}} = \bar{\mu}_H^{\text{ideal}} + \Delta S_c / \Delta n_H$, and checks raw passive-only $-\Delta G^* \ge -10^{-12}\text{ pJ}$ fail-closed **before** per-route allocation.
   - Books per-route cumulative diagnostic heat in `reaction_route_heat_pJ` (`[reaction_route]`, in `EXTENDED_SIGNED_FIELDS` — never silently clamped, outside `HEAT_FIELDS` per `operators/contract.py`'s `HEAT_SUFFIX` rule so node-level `reaction_dissipated_energy_pJ` remains the sole energy-ledger flow), enforcing per-route $H_r \ge -10^{-12}\text{ pJ}$ and exact node sum $|\sum_{r\text{ at }i} H_r - H_i| \le 10^{-14}\text{ pJ}$ on both non-reversing and reversing steps (with normalized quadrature on reversing steps explicitly documented as a diagnostic allocation closing to node heat).
   - **Adviser Amendment 3 (mixed-node heat rule):** on `ExtendedLocalSpeciesReactions`, mixed (passive + driven, unbuffered, rotor-free) nodes select the endpoint divided-potential share ONLY when `nonreversing & (share >= 0.0)`, otherwise selecting the non-negative stage quadrature `quad`, preserving exact $W = \Delta G + H$ closure (verified on the exact 4-species adviser counterexample where `nonreversing == True` yet `share / RT ≈ -6.083e-6 < 0`).
4. **Live-audited composition fixes & single-owner boundary with FR-84 Phase 2b:**
   - Full bioenergetic composition (all four FR-82/FR-86 membrane cycles + coupled `ion_rotary_serial@1` rotors + `local_species_reactions@1` + FR-83 buffered bath schedule + FR-84 Phase 1/2a continuum fields) runs under one-ligand monoprotic `cells.binding.rapid_binding@1` (whereas v1 `rapid_proton_buffer@1` is refused by FR-82/FR-86 `material_term` cycles).
   - FR-89 closes three host/kernel gaps: (i) implementing `LocalSpeciesReactions.species_moieties` as an intentional admission correctness tightening enforcing model-level `moieties` on closed reactions while keeping execution on previously valid legacy worlds bit-for-bit unchanged; (ii) recognizing FR-89 passive laws in `buffered_proton_composition.py` (including read-only `catalyst` and `factors` strictly on `reversible_saturable_detailed_balance@1`) and FR-68 `thermodynamic_consistency.py`; and (iii) routed-node buffer masking in `ExtendedLocalSpeciesReactions._buffer_context` via `reaction_routed_node_mask`.
   - **Single-owner boundary with FR-84 Phase 2b (Adviser Amendment 5):** `_volume_changing_operator` in `src/cells/registry/buffered_proton_composition.py` and `_volume_read_nodes` in `src/cells/operators/species_reactions.py` are owned by FR-84 Phase 2b and remain untouched on the FR-89 branch.
5. **Strict D148 static-absence:** dispatching to a static subclass `ExtendedLocalSpeciesReactions` (`EXTENDED_OPERATOR`) inside `pump_composite_spec.operator_for` and `pump_composite._implementation` only when `uses_extended_passive_kinetics(model)` is `True` guarantees `0` layout/state/readout changes and `0`-diff `jax.make_jaxpr` on every existing legacy world.

---

## 0. Adviser Amendments Recorded (2026-12-10)

The following amendments from independent design review are incorporated directly into this specification and the FR-89 implementation:

1. **Amendment 3 — Mixed-node heat rule & 4-species counterexample regression:** On `ExtendedLocalSpeciesReactions`, mixed (passive + driven, unbuffered, rotor-free) nodes accept the AVF endpoint divided-potential share ONLY when `nonreversing & (share >= 0.0)`, falling back to the non-negative stage quadrature `quad` otherwise, preserving exact $W = \Delta G + H$ closure. Legacy `LocalSpeciesReactions` remains untouched for D148. The exact 4-species driven-`Q` + passive `A + B <-> C + D` counterexample (`max hL ≈ 0.484327`, `max passive h*rho ≈ 0.003384`, `nonreversing == True`, raw `share / RT ≈ -6.083023969e-6 < 0`, selected `quad / RT ≈ +8.276835388e-6 > 0`) is locked as a mandatory unit regression.
2. **Amendment 4 — `"common_modular"` naming, single explicit energy-rounding policy, log-space ratios, and spectral bound scope:**
   - Denominator `"convenience"` is renamed to `"common_modular"` (Liebermeister, Uhlendorf & Klipp 2010 common modular form $\prod_r (1+a_r)^{\tilde\alpha_r} + \prod_p (1+b_p)^{\tilde\beta_p} - 1$), distinguishing it explicitly from Liebermeister & Klipp (2006) convenience kinetics ($\prod_r \sum_{k=0}^{\alpha_r} a_r^k + \prod_p \sum_{k=0}^{\beta_p} b_p^k - 1$) when stoichiometric coefficients exceed 1, and separating the Horiuti–Boreskov affinity-share extension ($m \in [1, 8]$). Accepted values: `"common_modular"` and `"independent"`.
   - One explicit energy-rounding policy with zero silent clamping: raw passive-only `-dG* >= -1e-12 pJ` is checked fail-closed before allocation; diagnostic per-route heat `reaction_route_heat_pJ` (named `*_heat_pJ` outside `HEAT_FIELDS` per `operators/contract.py:1302-1308`'s `HEAT_SUFFIX` invariant and matching `templated_polymerisation.py`'s `poly_*_heat_pJ`) is kept in `EXTENDED_SIGNED_FIELDS` so rounding-sized residuals are preserved faithfully and never masked; per-route `H_r >= -1e-12 pJ` is enforced fail-closed with exact node sum `|sum_{r at i} H_r - H_i| <= 1e-14 pJ` across both non-reversing and reversing steps.
   - All concentration ratios are evaluated in log space (`log(c_s) - log(K_s)` and `logaddexp(0.0, log(c_s) - log(K_s))`) without forming `c_s / K_s` divisions; overflow-free claims are scoped accurately to representable FP64 outputs with finite-result checks retained.
   - The $O(\text{entries})$ spectral contraction stage bound `h * rho_bound <= 1.0` states its equilibrium-linearization proof domain accurately while keeping direct per-half-step energy checks active as the fail-closed backstop.
3. **Amendment 5 — Single-owner Phase 2b boundary, World C X2-off, max molecularity `12`, and `species_moieties` tightening:**
   - Single-owner boundary with FR-84 Phase 2b: FR-89 does not edit `_volume_changing_operator` (`buffered_proton_composition.py`) or `_volume_read_nodes` (`species_reactions.py`).
   - World C (`LiveMotorSession` over World A) runs strictly X2-off (as `LiveMotorSession` refuses `execution.energy_check`), paired with a separate offline X2 check on World A.
   - Maximum supported side molecularity (`12` at initial FR-89 landing; raised to `16` in D550, §6.1) is exercised directly in unit tests.
   - `LocalSpeciesReactions.species_moieties` is documented explicitly as an intentional admission correctness tightening on closed reactions while keeping execution on previously valid legacy worlds bit-for-bit unchanged.

---

## 1. Purpose and Generality (D144)

### 1.1 Physical Scope

Intracellular biochemical networks couple multi-cofactor reversible enzymatic reactions—phosphoryl transfers, redox reactions, isomerizations, condensations, and lumped multi-step reversible pathways—to transmembrane bioenergetic machinery (group-translocating uptake, respiratory electron transport, multi-ATP rotary synthesis), ion-driven mechanical work (coupled rotary motors), rapid cytoplasmic proton buffering, and extracellular nutrient/waste exchange across maintained baths or finite diffusing 3D fields.

Elementary ideal mass action (`ideal_detailed_balance_mass_action@1`) cannot express four universal features of enzymatic metabolism without introducing driven irreversible approximations that break thermodynamic closure:

1. **Multi-cofactor stoichiometry above molecularity 3:** e.g., coupled glycolytic redox-phosphorylation ($\text{G3P}^{2-} + \text{NAD}^- + \text{HPO}_4^{2-} + \text{ADP}^{3-} \rightleftharpoons \text{3PG}^{3-} + \text{NADH}^{2-} + \text{ATP}^{4-} + \text{H}^+$, molecularity 4 on each side) or reversible lumped multi-step segments ($\alpha, \beta \in [4, 16]$; raised from `12` in D550, §6.1).
2. **Substrate and product saturation (reversible Michaelis–Menten & modular rate laws):** physiological enzymes operate near or above $K_M$, bounding turnover rates and obeying the Haldane thermodynamic consistency relation between forward/reverse kinetic capacities, dissociation constants, and equilibrium constant $K_{\text{eq}} = \exp(-\Delta G^\circ/RT)$.
3. **Read-only enzyme catalysis and positive allosteric regulation:** cellular pathways modulate enzyme turnover via enzyme concentration ($c_E$) and allosteric feedback/feedforward effectors (Hill activation, Hill inhibition, or leaky basal-fraction allostery) without injecting free energy or shifting thermodynamic equilibria.
4. **Multi-step affinity sharing (Horiuti–Boreskov stoichiometric number $m \in [1, 8]$):** multi-step lumped reversible pathways with $m$ elementary turnover units per stoichiometric event obey $J \propto (1 - e^{\Delta G / (m RT)})$ while preserving exact overall local detailed balance $J^+ / J^- = e^{-\Delta G / RT}$, directly mirroring FR-86's parameterized `affinity_share` on membrane cycles.

### 1.2 Invariants Guaranteed by FR-89

Every FR-89 passive metabolic network inside `cells.model.resolved_pump_composite@1` satisfies:

| Invariant | Exact Mathematical Statement |
| --- | --- |
| **Zero unexplained work** | $W_i \equiv 0$ bitwise at every passive-only node $i$. |
| **Exact local detailed balance** | $J_r^+ / J_r^- \equiv \exp(-X_r) = \exp(-\Delta G_r / RT)$ for all $\mathbf{c} > 0$, all $m \in [1, 8]$, all $c_E > 0$, and all $\Phi_{\text{mod}}(\mathbf{c}) > 0$ within representable FP64 range. |
| **Exact equilibrium zero** | $X_r = 0 \iff J_r = 0$, independent of $c_E$, $\Phi_{\text{mod}}$, $K_s$, denominator choice, or $m$. |
| **Explicit Second-Law dissipation policy** | Instantaneous $\dot{H}_r = RT\, A_r J_r \ge 0$ per route; raw per-half-step passive-only $-\Delta G_i^* \ge -10^{-12}\text{ pJ}$ checked fail-closed before allocation; per-route diagnostic $H_r \ge -10^{-12}\text{ pJ}$ (unclamped in `EXTENDED_SIGNED_FIELDS`) with $|\sum_{r\text{ at }i} H_r - H_i| \le 10^{-14}\text{ pJ}$. |
| **Exact First-Law closure** | $\Delta G_{\text{ideal}, i} + \Delta G_{\text{std}, i} + \Delta S_{c, i} + H_i - W_i = 0$ to FP64 rounding at every half-step (both passive-only and mixed nodes). |
| **Exact conserved accounting** | $\sum_s \nu_{r,s} z_s = 0$ (exact integer charge), $\sum_s \nu_{r,s} w_{k,s} = 0$ (both operator-local moieties and model-level `species_registry` moieties), and explicit atom/electron/water stoichiometry. |
| **Standard-state frame invariance** | Shifting $c_0 \to c_0'$ with $\mu_s^\circ(c_0')/RT = \mu_s^\circ(c_0)/RT + \ln(c_0'/c_0)$ leaves $X_r$, $J_r^\pm$, $J_r$, $H_r$, and $W_i$ invariant to FP64 rounding (with unchanged kinetic parameters when all participating species declare finite $K_s$). |
| **Refinement convergence** | $O(h^3)$ (`8x` per halving) on isolated SSPRK(3,3) half-steps; $O(\Delta t^2)$ (`4x` per halving) when Strang-split around `ARS(2,2,2)` membrane transport and rotors. |

### 1.3 Explicit Non-Claims and Out-of-Scope Boundaries

- **Generic laws only (D144):** No organism-specific pathway parameters, enzyme identities, or biological constants are embedded in `src/cells/`. All stoichiometries, $K_M$, $V_{\max}/k_{\text{cat}}$, Hill constants, and standard potentials are declared per world.
- **Monoprotic one-site buffering only on reacting proton rows:** Multi-ligand rapid binding closures (e.g., simultaneous $\text{Mg}^{2+}$–$\text{ATP}$ / multi-proton speciation where metabolic reactants themselves carry `forms`) remain refused by `species_registry.check_two_form_rows` and `buffered_proton_composition.monoprotic_buffer_closure`; lifting multi-form reacting species is a separate future design requiring multi-ligand Newton solves inside SSPRK stages.
- **Passive-only beside buffers and rotors:** Driven reactions (`mass_action`, `michaelis_menten`), open sources/sinks, cell-replacement templates, volume-changing operators on reacting nodes, `rk4`, and non-deterministic GPU backends (GPU FP64 requires `XLA_FLAGS` to unambiguously set `--xla_gpu_deterministic_ops=true`, D550; refused without the flag) remain strictly refused beside proton buffers and rotors.
- **No reaction routes on continuum ports:** Intracellular reactions act on cellular (or non-port finite outside) nodes; routing reactions directly onto `continuum_field_exchange@1` staging ports remains refused.

---

## 2. Codebase Audit

All findings below were verified directly against source files in `src/cells/` and tested live via `audit_composition.py` (parsing, model construction, FR-68 `audit_spec`, and compiled CPU FP64 execution).

### 2.1 Critical Audit Findings

1. **`species_common.parse_species` and `check_impermeant` (`src/cells/operators/species_common.py:104-206`):**
   - Checks only legacy `@3` routes (`membrane.permeability_m_per_s`, `junction.permeability_m_per_s`, and `@3` channels whose law has `material_term is None`). All Frame-B bioenergetic species (`H`, `ATP`, `ADP`, `Pi`, `Water`, `NAD`, `NADH`, `Q`, `QH2`, `O2`, `Sugar`, `SugarP`, `PEP`, `Pyruvate`) are admitted alongside `transporter@1` and `passive_routes@1` provided their legacy `@3` `membrane.permeability_m_per_s` entries are `0.0` (or declared `counter_ion: true`).
2. **`species_registry.check_two_form_rows` (`src/cells/registry/species_registry.py:2130-2171`):**
   - Refuses `local_species_reactions@1` from declaring any species with `protonated_standard_mu_RT` or `forms`. Inert monoprotic buffer rows (`B`) are cleanly refused while all single-form Frame-B metabolic species pass.
3. **Legacy v1 `rapid_proton_buffer@1` vs One-Ligand Monoprotic `cells.binding.rapid_binding@1`:**
   - Under legacy v1 `cells.kind.rapid_proton_buffer@1`, `parse_spec` refuses FR-82/FR-86 proton-moving `material_term` cycles (`nadh_quinone_oxidoreductase_nonpumping@1`, `quinol_oxygen_proton_cycle@1`, `proton_coupled_multi_atp_synthase@1`) because v1's buffer lacks the material-term derivative `free_per_total`.
   - Under **one-ligand monoprotic `cells.binding.rapid_binding@1`** (`ligand_rows: ["H"]`, single-proton inert binders `forms: [{"counts": {"H": 1}, ...}]`), all four FR-82/FR-86 membrane cycles + coupled 2-shaft `ion_rotary_serial@1` rotors + `proton_constant_field_leak@2` + `trapezoid_nonnegative@1` + `local_species_reactions@1` + buffered held bath compose cleanly, including simultaneous composition with FR-83 `BufferedScheduledBathComposition` and FR-84 Phase 1 / Phase 2a `ContinuumFieldExchange` / `OverlappingContinuumFieldExchange`.
4. **FR-84 Phase 2b Composition & Single-Owner Boundary:**
   - FR-84 Phase 2b (landed on `main` `398e54c07`, D496) owns `_volume_changing_operator` in `src/cells/registry/buffered_proton_composition.py` and `_volume_read_nodes` in `src/cells/operators/species_reactions.py`. FR-89 preserves both Phase 2b implementations untouched, delivers routed-node masking inside `ExtendedLocalSpeciesReactions._extended_buffer_context` (`buffered &= p.reaction_routed_node_mask`), and dispatches `EXTENDED_OPERATOR` strictly when `reversible_saturable_detailed_balance@1` is declared (leaving Phase 2b non-FR-89 worlds on legacy `LocalSpeciesReactions` with 0-diff D148 jaxprs). A compiled FR-84 Phase 2b + FR-89 combined witness (buffered & charged 3D exterior continuum + FR-89 cytosolic metabolism + electrogenic bioenergetic cycle + coupled rotor, with `row_checks="device"` parity and split-checkpoint restart) is verified in `tests/unit/test_proton_buffer_kind.py`.
5. **Admission Correctness Tightening — `LocalSpeciesReactions.species_moieties`:**
   - Previously `LocalSpeciesReactions` did not implement `species_moieties(self, declaration)`, so a closed reaction violating a model-level `moieties` entry passed `parse_spec` silently. Implementing `species_moieties` for closed reactions intentionally closes this admission gap while leaving execution on every previously valid legacy world bit-for-bit unchanged.

### 2.2 Ownership & Change Inventory

| File | FR-89 Owned Changes |
| --- | --- |
| `src/cells/operators/species_reactions.py` | `PASSIVE_SATURABLE_LAW`, `PASSIVE_LAWS`, `EXTENDED_MAX_MOLECULARITY = 16` (initially `12`, raised in D550), `MAX_AFFINITY_SHARE = 8`, `DENOMINATORS = ("common_modular", "independent")`, `Factor.basal_fraction`, `Reaction.(saturation_map, denominator, affinity_share)`, validated `lumped_elementary_witness`, 6 detailed-balance symmetric constitutive modifiers & `export_extended_reaction_graph` (D550), canonical sorted dict key ordering & observation-path finiteness (D555), parsing/round-trip/`parameters()`, `LocalSpeciesReactions.species_moieties`, `uses_extended_passive_kinetics`, `ExtendedLocalSpeciesReactions` (`EXTENDED_OPERATOR`) with log-space kernel, $O(\text{entries})$ spectral contraction bound, routed-node `_buffer_context`, buffered divided potentials, mixed-node `nonreversing & (share >= 0.0)` rule, explicit fail-closed `-1e-12 pJ` energy-rounding policy, `reaction_route_heat_pJ` (`EXTENDED_SIGNED_FIELDS`), and `reaction_dissipation_rate_pJ_per_s`. (`_volume_read_nodes` and legacy `LocalSpeciesReactions` runtime untouched.) |
| `src/cells/registry/buffered_proton_composition.py` | `PASSIVE_REACTION_LAW_IDS` + admitting read-only `factors` and `catalyst` strictly on `reversible_saturable_detailed_balance@1` in `passive_reactions_refusal`. (`_volume_changing_operator` untouched.) |
| `src/cells/registry/thermodynamic_consistency.py` | `PASSIVE_REACTION_LAWS` for FR-68 exact rational Farkas / Wegscheider loop-closure audits. |
| `src/cells/definitions/pump_composite_spec.py` | `operator_for` static dispatch to `species_reactions.EXTENDED_OPERATOR` when `species_reactions.uses_extended_passive_kinetics(model)` is `True`. |
| `src/cells/models/pump_composite.py` | `implementation`, `_implementation`, `model_for`, `Composition.structure_key`, and `Composition.batch_signature` support for `extended_species_reactions` (mirroring FR-83 and FR-84 Phase 2a). |
| `tests/species_sum_entity_sums.json` | Audited non-species `entity_sum` entries for `ExtendedLocalSpeciesReactions` factor-axis and share-axis reductions. |

---

## 3. Thermodynamically Closed Passive Reversible Enzyme Kinetics

### 3.1 Unified Passive Law: `cells.species_reaction.reversible_saturable_detailed_balance@1`

Consider a closed, charge-conserving, moiety-conserving reaction $r$ at node $i$ (volume $V_i$ in pL, temperature $T$ in K, $RT = 10^{-3} R T$ in pJ/fmol, network standard concentration $c_0$ in mM):
$$\sum_{s} \alpha_{r,s} S_s \;\rightleftharpoons\; \sum_{s} \beta_{r,s} S_s, \qquad \nu_{r,s} = \beta_{r,s} - \alpha_{r,s}, \quad \alpha_{r,s}, \beta_{r,s} \in \mathbb{Z}_{\ge 0},$$
with non-empty reactants ($\sum_s \alpha_{r,s} \ge 1$), non-empty products ($\sum_s \beta_{r,s} \ge 1$), at least one nonzero net change ($\exists s: \nu_{r,s} \ne 0$), and per-side molecularity cap (raised from `12` to `16` in D550; §6.1):
$$1 \le \sum_s \alpha_{r,s} \le 16, \qquad 1 \le \sum_s \beta_{r,s} \le 16.$$
(Keeping `MAX_MOLECULARITY = 3` unchanged on `ideal_detailed_balance_mass_action@1` and driven `mass_action`.)

At each stage, species concentrations are $c_s = n_s^{\text{eff}} / V_i > 0$ (mM), where $n_H^{\text{eff}} = V_i h_i$ uses equilibrium free proton concentration $h_i$ at monoprotic buffered nodes and $n_s^{\text{eff}} = n_s$ for all other species. The dimensionless reaction free energy $X_r = \Delta G_r / RT$ and affinity $A_r / RT = -X_r$ are computed in log space:
$$\Delta g_r^\circ = \sum_s \nu_{r,s} \frac{\mu_s^\circ(c_0)}{RT}, \qquad X_r(\mathbf{c}) = \Delta g_r^\circ + \sum_s \nu_{r,s}\bigl(\ln c_s - \ln c_0\bigr), \qquad \frac{A_r}{RT} = -X_r(\mathbf{c}).$$

Each reaction declares:
- **Catalytic scale $\kappa_r$ (fmol/s):** matching `michaelis_menten`'s Q8 naming convention:
  - if `catalyst` is `null`: `max_rate_mM_per_s` ($V_{\max} > 0$, mM/s), giving $\kappa_r = V_i V_{\max}$;
  - if `catalyst` names a listed species $E$ (read-only: not a reactant or product, not an inert binder or non-proton stage-read row): `catalytic_rate_per_s` ($k_{\text{cat}} > 0$, $\text{s}^{-1}$), giving $\kappa_r = V_i k_{\text{cat}} c_E = k_{\text{cat}} n_E$.
- **Per-species Michaelis saturation map `saturation_mM`:** maps any subset of participating reactants/products (species with $\alpha_{r,s} > 0$ or $\beta_{r,s} > 0$) to a strictly positive finite $K_{r,s} > 0$ (mM). Participating species omitted from `saturation_mM` (e.g., bulk `Water` or unsaturated `H+`) are unsaturated ($K_{r,s} = \infty$ in the denominator, normalized by $c_0$ in the activity numerator). Empty `{}` is admitted.
- **Denominator form `denominator`:**
  - `"common_modular"` (Liebermeister, Uhlendorf & Klipp 2010 common modular rate law: $D = \prod_{s \in \mathcal{S}_r}(1 + c_s/K_{r,s})^{\tilde\alpha_{r,s}} + \prod_{s \in \mathcal{S}_r}(1 + c_s/K_{r,s})^{\tilde\beta_{r,s}} - 1$). Note that for repeated stoichiometric coefficients ($\alpha_{r,s} > 1$ or $\beta_{r,s} > 1$) at $m_r = 1$, this uses the 2010 common modular binomial product $(1 + c_s/K_{r,s})^{\alpha_{r,s}}$ rather than Liebermeister & Klipp (2006) convenience kinetics' geometric polynomial $\sum_{k=0}^{\alpha_{r,s}} (c_s/K_{r,s})^k$; for unit stoichiometries ($\alpha_{r,s}, \beta_{r,s} \in \{0, 1\}$) at $m_r = 1$ the two coincide identically.
  - `"independent"` (random-order independent binding; Liebermeister, Uhlendorf & Klipp 2010: $D = \prod_{s \in \mathcal{S}_r}(1 + c_s/K_{r,s})^{\tilde\alpha_{r,s} + \tilde\beta_{r,s}}$).
- **Horiuti–Boreskov affinity-share extension `affinity_share`:** integer $m_r \in \{1, 2, \dots, 8\}$ (matching FR-86 `forms.MAX_SHARE = 8`). This is FR-89's multi-step lumped-pathway extension scaling per-share exponents $\tilde{\alpha}_{r,s} = \alpha_{r,s}/m_r$, $\tilde{\beta}_{r,s} = \beta_{r,s}/m_r$ and driving term $(1 - e^{X_r / m_r})$ while preserving exact overall local detailed balance $J_r^+ / J_r^- = e^{-X_r}$.
- **Positive allosteric modulation `factors`:** explicit list (possibly empty) of read-only regulatory factors, each with `law` $\in \{\text{"hill\_activation"}, \text{"hill\_inhibition"}\}$, listed `species`, `half_saturation_mM` $K_f > 0$, `hill_coefficient` $n_f > 0$, and optional `basal_fraction` $b_f \in [0, 1)$ (default `0.0`).

### 3.2 Exact Log-Space Rate Law, Denominator, and Static Haldane Factoring

Define effective per-share stoichiometric exponents $\tilde{\alpha}_{r,s} = \alpha_{r,s} / m_r$ and $\tilde{\beta}_{r,s} = \beta_{r,s} / m_r$, effective reference log-scale $\ln K^{\text{eff}}_{r,s} = \ln K_{r,s}$ if species $s \in \mathcal{S}_r$ else $\ln c_0$, and the static Haldane log-ratio precomputed once at bind time without forming $K/c_0$ divisions:
$$\gamma_{0,r} \;\equiv\; \frac{1}{m_r}\left[\Delta g_r^\circ + \sum_{s:\,\beta_{r,s}>0} \beta_{r,s}\bigl(\ln K^{\text{eff}}_{r,s} - \ln c_0\bigr) - \sum_{s:\,\alpha_{r,s}>0} \alpha_{r,s}\bigl(\ln K^{\text{eff}}_{r,s} - \ln c_0\bigr)\right].$$

Define the log-space ratio $u_{r,s} = \ln c_s - \ln K^{\text{eff}}_{r,s}$ (never forming the raw quotient $c_s / K_{r,s}$, preventing intermediate division overflow when $c_s$ is large and $K_{r,s}$ is tiny) and the forward/reverse reduced log-numerators:
$$\log N_{+,r}(\mathbf{c}) = \sum_{s:\,\alpha_{r,s}>0} \tilde{\alpha}_{r,s}\, u_{r,s}, \qquad \log N_{-,r}(\mathbf{c}) = \gamma_{0,r} + \sum_{s:\,\beta_{r,s}>0} \tilde{\beta}_{r,s}\, u_{r,s}.$$
**Exact algebraic identity:** All $\ln K^{\text{eff}}_{r,s}$ terms cancel identically in the difference, yielding
$$\log N_{-,r}(\mathbf{c}) - \log N_{+,r}(\mathbf{c}) \;\equiv\; \frac{X_r(\mathbf{c})}{m_r} \;\equiv\; y_r.$$
When **all** participating species declare finite $K_{r,s} > 0$, every $\ln c_0$ term cancels completely from $\gamma_{0,r}$, so $V_{\max}$ / $k_{\text{cat}}$ and $K_{r,s}$ are **100% invariant under $c_0 = 1\text{ mM} \leftrightarrow c_0 = 1000\text{ mM}$ without modifying any kinetic parameter**.

**Log-space saturable denominator $\log D_r(\mathbf{c}) \ge 0$:**
Using the exact identity $\ln(1 + c_s / K_{r,s}) \equiv \operatorname{logaddexp}(0.0,\; \ln c_s - \ln K_{r,s})$ (overflow-free and accurate to 1 ULP across the full FP64 exponent range):
$$a_r = \sum_{s \in \mathcal{S}_r} \tilde{\alpha}_{r,s} \operatorname{logaddexp}(0.0,\; u_{r,s}) \ge 0, \qquad b_r = \sum_{s \in \mathcal{S}_r} \tilde{\beta}_{r,s} \operatorname{logaddexp}(0.0,\; u_{r,s}) \ge 0.$$
- For `denominator == "independent"`: $\log D_r = a_r + b_r$.
- For `denominator == "common_modular"`: $D_r = e^{a_r} + e^{b_r} - 1 \ge 1$, evaluated branch-free and cancellation-free for all representable $a_r, b_r \in [0, \infty)$ via $M = \max(a_r, b_r)$, $m_{\min} = \min(a_r, b_r)$:
  $$\log D_r \;=\; M + \operatorname{log1p}\!\Bigl(e^{m_{\min} - M}\,\bigl(-\operatorname{expm1}(-m_{\min})\bigr)\Bigr).$$
  Since $m_{\min} - M \le 0$ and $-m_{\min} \le 0$, both exponentials lie in $[0, 1]$ with zero intermediate overflow and zero cancellation as $m_{\min} \to 0^+$.

**Special-case checks ($m_r = 1$):**
- For $S \rightleftharpoons P$ with `common_modular`: $D = 1 + c_S/K_S + c_P/K_P$, $V_{\max}^- = V_{\max}^+ e^{\gamma_0} = V_{\max}^+ (K_P / K_S) e^{\Delta g^\circ}$, recovering the exact **reversible Michaelis–Menten / Haldane relation** $K_{\text{eq}} = (V_{\max}^+ K_P)/(V_{\max}^- K_S)$ (Haldane 1930; Cornish-Bowden 2012).
- For general multi-substrate/multi-product reactions with `common_modular` at $m_r = 1$: exact **Liebermeister, Uhlendorf & Klipp (2010) common modular rate law**.
- When $\mathcal{S}_r = \emptyset$ and $m_r = 1$: $D_r \equiv 1$, reducing identically to ideal detailed-balance mass action (times $\Phi_{\text{mod}}$ and optional catalyst $c_E$).

**Strictly positive allosteric modulation $\log \Phi_{\text{mod}, r}(\mathbf{c}) \le 0$:**
For each declared factor $f$ reading concentration $x_f > 0$ with $z_f = n_f(\ln x_f - \ln K_f)$ and $s_f = -1$ (`hill_activation`) or $+1$ (`hill_inhibition`):
$$\log f_0 = -\operatorname{logaddexp}(0,\; s_f z_f) \in (-\infty, 0),$$
$$\log f = \begin{cases} \log f_0 & b_f = 0, \\ \operatorname{logaddexp}\!\bigl(\ln b_f,\; \operatorname{log1p}(-b_f) + \log f_0\bigr) & b_f \in (0, 1), \end{cases} \qquad \log \Phi_{\text{mod}, r} = \sum_{f} \log f.$$
For every $x_f > 0$, $\Phi_{\text{mod}, r} \in (0, 1]$ is strictly positive and scales forward and reverse fluxes identically, preserving detailed balance, thermodynamic equilibrium, and $W \equiv 0$.

### 3.3 Horiuti–Boreskov Affinity Share $m \in [1, 8]$, Unidirectional Split $(J^+, J^-)$, and Positivity Theorem

Let $\log P_r = \ln(m_{\text{ctrl}, r}) + \ln V_i + \ln k_r + \mathbf{1}_{\text{cat}}\ln c_E + \log \Phi_{\text{mod}, r} - \log D_r$ on active routes (`m_ctrl > 0`), with $J_r = J_r^+ = J_r^- = 0$ identically whenever $m_{\text{ctrl}, r} = 0$.

**Net flux $J_r$ (subtraction-free near $X_r = 0$, safe for all representable FP64 outputs):**
$$J_r \;=\; \begin{cases} +\exp(\log P_r + \log N_{+,r})\,\bigl(-\operatorname{expm1}(y_r)\bigr), & y_r \le 0, \\ -\exp(\log P_r + \log N_{-,r})\,\bigl(-\operatorname{expm1}(-y_r)\bigr), & y_r > 0. \end{cases}$$
Unselected branches receive masked benign exponents `0.0` so neither branch ever evaluates a positive exponent in `expm1` or overflows in `exp` on benign/unselected paths. Any genuinely unrepresentable FP64 flux ($\log P_r + \log N_{\pm,r} > \ln(\text{DBL\_MAX})$) produces `inf` and is rejected fail-closed by the finiteness checks.

**Exact unidirectional split $(J_r^+, J_r^-)$:**
Define $\log \Sigma_m(y) \equiv \ln\sum_{j=0}^{m-1} e^{j y} = \max(0, (m-1)y) + \ln\sum_{j=0}^{m-1} \exp\bigl(j y - \max(0, (m-1)y)\bigr)$ (computed across static share axis $j = 0, \dots, 7$ masked by $j < m_r$, so every exponent is $\le 0$):
$$\log J_r^+ = \log P_r + \log N_{+,r} - \log \Sigma_{m_r}(y_r), \qquad \log J_r^- = \log P_r + \log N_{-,r} - \log \Sigma_{m_r}(-y_r).$$

**Theorem 1 (Exact Local Detailed Balance, Split Identity, and Zero-Concentration Regularity):**
For every positive state $\mathbf{c} \in (0, \infty)^S$ yielding representable FP64 fluxes, every integer $m \in [1, 8]$, and every $\alpha_{r,s}, \beta_{r,s} \in \mathbb{Z}_{\ge 0}$:
1. **Exact local detailed balance:** $\log J_r^+ - \log J_r^- = -y - (m-1)y = -m y = -X_r \implies J_r^+ / J_r^- \equiv e^{-X_r}$.
2. **Exact split identity:** $J_r^+ - J_r^- = J_r^+(1 - e^{X_r}) = e^{\log P_r + \log N_{+,r}}(1 - e^{y_r}) \equiv J_r$.
3. **Representable FP64 range without artificial $|X| \le 80$ cap:** Because $\log N_{+,r}$, $\log N_{-,r}$, $\log D_r$, and $\log \Sigma_m(\pm y_r)$ operate in log space, $J_r$, $J_r^+$, and $J_r^-$ stay finite with zero intermediate overflow whenever the physical output flux itself is representable in FP64 (verified across $|X_r| \le 500$ and extreme $c_s / K_{r,s}$ ratios such as $c_s = 10^{200}, K_{r,s} = 10^{-200}$).
4. **Zero-concentration positivity regularity (for ALL $m \ge 1$):**
   - As any reactant $c_r \to 0^+$ ($y \to +\infty$): $J_r^+ = O(c_r^{\alpha_r})$ so $J_r^+ / c_r = O(c_r^{\alpha_r - 1})$ is bounded, while $J_r^- = e^{\log P_r + \log N_-}(1 + o(1))$ stays finite and consumes only products.
   - Symmetrically, as any product $c_p \to 0^+$ ($y \to -\infty$): $J_r^- = O(c_p^{\beta_p})$ so $J_r^- / c_p = O(c_p^{\beta_p - 1})$ is bounded, while $J_r^+$ stays finite and consumes only reactants.

**JAX invalid-stage safety:** During SSPRK(3,3) evaluation, if stage 1 violates the step bound, $Y_2$ can transiently become $\le 0$ before the validity predicate rejects the step. The traced kernel guards `safe_amounts = xp.where(amounts > 0.0, amounts, 1.0)` inside all logarithms while the stage validity predicate rejects any non-positive or non-finite stage cleanly with zero NaNs.

### 3.4 Lifting Molecularity (`EXTENDED_MAX_MOLECULARITY = 16`, initially `12`) and the Spectral Contraction Stage Bound

**Linearized Equilibrium Proof Domain:**
At equilibrium ($\mathbf{c} = \mathbf{c}_{\text{eq}}$, $J_r^+ = J_r^- = J_{0,r}$, $X_r = 0$), the free-energy Hessian on node $i$ (including monoprotic proton buffering) is $H_G = \operatorname{diag}(1 / n_s^{\text{eff}})$, where
$$n_{s,i}^{\text{eff}} = \begin{cases} \min\!\bigl(n_{H,i},\; V_i h_i / (dh/dH)_i\bigr), & s = H \text{ at a buffered node}, \\ n_{s,i}, & \text{otherwise}. \end{cases}$$
The linearized reaction dynamics $\delta\dot{\mathbf{n}} = -\bigl(\sum_{r\text{ at }i} J_{0,r}\,\boldsymbol{\nu}_r \boldsymbol{\nu}_r^T\bigr) H_G \delta\mathbf{n}$ are similar to the symmetric negative semidefinite matrix $M_i = -H_G^{1/2}\bigl(\sum_{r\text{ at }i} J_{0,r}\,\boldsymbol{\nu}_r \boldsymbol{\nu}_r^T\bigr)H_G^{1/2}$. For a 4-on-4 reaction ($\sum_s |\nu_{r,s}| = 8$) with equal pool sizes at $h \max_s L_s = 0.454 \le 0.5$, $h|\lambda_r| = 3.600 > 2.5127$ exceeds SSPRK(3,3)'s real stability limit and produces $-\Delta G^* = -1.463\times 10^{-4}\text{ pJ} < 0$.

**Theorem 2 ($O(\text{entries})$ Equilibrium Spectral Upper Bound):**
At each SSPRK(3,3) stage, define for each active passive route $r$ at node $i$ with $\bar{J}_r = \frac{1}{2}(J_r^+ + J_r^-)$ and $\sigma_r = \sum_s |\nu_{r,s}|$:
$$\Lambda_r \;=\; \bar{J}_r \sum_s \frac{\nu_{r,s}^2}{n_{s,i}^{\text{eff}}}, \qquad G_{s,i} \;=\; \frac{1}{n_{s,i}^{\text{eff}}} \sum_{r\text{ at }i} \sigma_r\,|\nu_{r,s}|\,\bar{J}_r, \qquad \rho_{\text{bound}, i} \;\equiv\; \min\!\left(\sum_{r\text{ at }i} \Lambda_r,\;\; \max_s G_{s,i}\right).$$
In the equilibrium linearization domain ($X_r = 0$), both $\sum_r \Lambda_r = \operatorname{tr}(-M_i)$ and $\max_s G_{s,i} \ge \|H_G(\sum_r J_{0,r}\boldsymbol{\nu}_r\boldsymbol{\nu}_r^T)\|_\infty$ upper-bound $\rho(M_i)$, so $h \rho_{\text{bound}, i} \le 1.0$ guarantees $z = h\lambda \in [-1, 0] \implies R(z) \in [1/3, 1)$ for every coupled mode at equilibrium. Away from equilibrium (where the nonlinear Jacobian is no longer strictly symmetric), $h \rho_{\text{bound}, i} \le 1.0$ acts as an effective $O(\text{entries})$ stiffness guard and the **direct per-half-step energy check** ($-\Delta G_i^* \ge -10^{-12}\text{ pJ}$, $H_r \ge -10^{-12}\text{ pJ}$) serves as the unconditional fail-closed Second-Law backstop.

**FR-89 Extended Stage Condition:** Every SSPRK(3,3) stage $k \in \{1, 2, 3\}$ enforces:
1. Unidirectional SSP positivity: $h \max_{s,i} L_{s,i}(Y_k) \le 0.5$,
2. Spectral contraction bound: $h \max_i \rho_{\text{bound}, i}(Y_k) \le 1.0$,
3. Rapid proton buffer lag envelope: `rapid_proton_buffer.envelope_valid` at every routed buffered node,
4. Strict positivity and finiteness of all stage and endpoint amounts, plus the direct energy-rounding checks below.

### 3.5 Exact Second-Law Heat Booking, Single Explicit Energy-Rounding Policy, and Mixed-Node Rule

#### Passive-Only Node Booking & `_buffer_energy_change`
At a passive-only node $i$ (`passive_only = passive_on & ~driven_on & net.mask`), the half-step books:
$$W_i \;\equiv\; 0, \qquad H_i \;=\; -\Delta G_i^* \;=\; -\bigl(\Delta G_{\text{ideal}, i} + \Delta G_{\text{std}, i} + \Delta S_{c, i}\bigr),$$
retaining `_buffer_energy_change`'s exact unrounded $\Delta h = (\Delta n_H / V_i) / \text{denom}$ formulation (avoiding `speciation_change_pJ`'s endpoint subtraction amplification on small reaction half-steps at fixed inert binders).

#### Exact Buffered Divided Potential
On `ExtendedLocalSpeciesReactions`, the buffered proton row's divided potential carries its exact thermodynamic counterpart:
$$\bar{\mu}_{H, i}^{\text{buf}} \;=\; \bar{\mu}_{H, i}^{\text{ideal}} + \begin{cases} \Delta S_{c, i} / \Delta n_{H, i}, & |\Delta n_{H, i}| > 10^{-30}\, n_{H, i}, \\ RT (\ln h_{0,i} - \ln H_{0,i}), & \text{otherwise.} \end{cases}$$
For every passive route $r$ at node $i$, the AVF share and stage quadrature are:
$$H_r^{\text{share}} \;=\; -\Delta\xi_r \sum_s \nu_{r,s}\,\bar{\mu}_{s,i}^{\text{eff}}, \qquad H_r^{\text{quad}} \;=\; \frac{h}{6}\, RT \bigl(J_r(Y_1) A_r(Y_1) + J_r(Y_2) A_r(Y_2) + 4 J_r(Y_3) A_r(Y_3)\bigr) \;\ge\; 0.$$

#### Single Explicit Energy-Rounding Policy (Zero Silent Clamping)
1. **Pre-allocation fail-closed energy check:** On every `passive_only` node $i$, check raw $-\Delta G_i^* \ge -10^{-12}\text{ pJ}$ **before** per-route allocation. Any substantive violation ($-\Delta G_i^* < -10^{-12}\text{ pJ}$) sets `valid = False` and rejects the step cleanly.
2. **Passive-only per-route allocation (`reaction_route_heat_pJ`):** Let $\text{all\_clean}_i \equiv \bigwedge_{r\text{ at }i,\;\text{on}} \bigl(\text{nonreversing}_r \land (H_r^{\text{share}} \ge 0)\bigr)$, $Q_i = \sum_{q\text{ at }i,\;\text{on}} H_q^{\text{quad}}$, and $N_i$ the count of active passive routes at node $i$. Then for each active passive route $r$ at passive-only node $i$:
   $$H_r^{\text{route}} \;=\; \begin{cases} H_r^{\text{share}}, & \text{all\_clean}_i, \\ H_i \cdot \dfrac{H_r^{\text{quad}}}{Q_i}, & \neg\text{all\_clean}_i \land (Q_i > 0), \\ H_i / N_i, & \neg\text{all\_clean}_i \land (Q_i = 0). \end{cases}$$
   Notice there is **zero silent clamping**: when $H_i \in [-10^{-12}, 0)$ (rounding-sized residual at equilibrium), $H_r^{\text{route}}$ preserves that signed residual faithfully while satisfying both $H_r^{\text{route}} \ge -10^{-12}\text{ pJ}$ and $\sum_{r\text{ at }i} H_r^{\text{route}} = H_i$ to FP64 rounding (`<= 1e-14 pJ`). Normalized quadrature on reversing steps is explicitly documented as a diagnostic allocation closing exactly to node heat $H_i = -\Delta G_i^*$.
3. **Per-route fail-closed check:** Enforce `H_r >= -1e-12 pJ` on every active passive route inside `half_step_terms` (`valid &= ...`).
4. **Mixed-node heat rule (Adviser Amendment 3):** At a mixed (passive + driven, unbuffered, rotor-free) node $i$, each active passive route books:
   $$H_r^{\text{mixed}} \;=\; \begin{cases} H_r^{\text{share}}, & \text{nonreversing}_r \land (H_r^{\text{share}} \ge 0), \\ H_r^{\text{quad}}, & \text{otherwise}, \end{cases}$$
   with $H_i = \sum_{r\text{ at }i} H_r^{\text{mixed}} \ge 0$, $W_i = \Delta G_i + H_i$ (exact First-Law closure $W_i - H_i = \Delta G_i$), and driven routes booking `0.0` in `reaction_route_heat_pJ`.
   - **Exact 4-species adviser counterexample:** unbuffered, rotor-free, 4 neutral species carrying one moiety, $V = 1\text{ pL}, c_0 = 1\text{ mM}, h = 1\text{ s}$, passive `A + B <-> C + D` (`affinity_share = 1`, `saturation_mM = {}`, `max_rate_mM_per_s = 0.001`, $\Delta g^\circ = -3.15$), driven conversions $Q\,\mathbf{n}$ with `max hL ≈ 0.484327`, `max passive h*rho ≈ 0.003384`: `nonreversing == True` yet raw $H^{\text{share}}/RT \approx -6.083023969\times 10^{-6} < 0$; the amended mixed-node rule rejects the negative endpoint share and selects $H^{\text{quad}}/RT \approx +8.276835388\times 10^{-6} > 0$ with exact $W = \Delta G + H$ closure.
5. **Contract-compliant naming & no double counting:** Per `src/cells/operators/contract.py:1302-1308`, any owned state field ending in `_dissipated_energy_pJ` must belong to `HEAT_FIELDS` (which joins `ENERGY_FLOW_FIELDS` and would double-count reaction heat). Therefore the diagnostic per-route cumulative breakdown is named `reaction_route_heat_pJ` (matching `templated_polymerisation.py`'s `poly_*_heat_pJ` and `pump_composite.py:1210`), placed in `EXTENDED_SIGNED_FIELDS` (never clamped), kept outside `HEAT_FIELDS` and `ledger_terms["energy"]`, and paired with the instantaneous readout `reaction_dissipation_rate_pJ_per_s` (`[reaction_route]`, $RT\,J_r A_r \ge 0$, unit `"pJ/s"`, kind `"rate"`).

---

## 4. Composition Matrix and Guarded Admission Rules

### 4.1 Full Multi-Physics Composition Matrix

| Partner Feature / Subsystem | Status with FR-89 Passive Network | Admission Mechanism & Key Requirements |
| --- | --- | --- |
| **One-ligand monoprotic `cells.binding.rapid_binding@1`** (cytosol and/or held bath) | **ADMITTED** | Required whenever FR-82/FR-86 `material_term` cycles move `H` at a buffered node. Inert binder rows refused in reactions, catalysts, and factors. |
| **Legacy v1 `cells.kind.rapid_proton_buffer@1`** | **ADMITTED** (without FR-82/FR-86 `material_term` proton cycles) | Admitted with FR-89 passive reactions, `proton_constant_field_leak@1`, and `ion_rotary_serial@1` rotors. Refused beside FR-82/FR-86 `material_term` proton cycles by `@3`'s existing guard. |
| **Multi-ligand / non-monoprotic `cells.binding.rapid_binding@1`** | **REFUSED** (fail-closed) | `monoprotic_buffer_closure` returns `None`. |
| **FR-82 & FR-86 bioenergetic cycles** | **ADMITTED** | Share `H`, `ATP`, `ADP`, `Pi`, `Water`, `NAD`, `NADH`, `Q`, `QH2`, `O2`, `Sugar`, `SugarP`, `PEP`, `Pyruvate`; `species_moieties` enforces joint moiety conservation. |
| **FR-78 / FR-85 / FR-87 rotors & `LiveMotorSession`** | **ADMITTED** (CPU FP64, IMEX only) | `ExtendedLocalSpeciesReactions` preserves `CONTROL_FIELDS = ("reaction_multiplier",)` and zero event maps; `LiveMotorSession` runs X2-off (`compile_count == 1`, `row_checks="device"`, snapshot and replay parity). |
| **FR-83 `scheduled_bath_composition@1`** | **ADMITTED** | Door S scoped reads separate finite reacting nodes (`reservoir=False`) from scheduled held baths (`reservoir=True`). |
| **FR-84 Phase 1 & Phase 2a `continuum_field_exchange@1`** | **ADMITTED** (neutral ports; zero reaction routes on ports) | 2-cell overlapping Law A* with cytosolic buffer + all 4 FR-82/FR-86 cycles + coupled rotors + FR-89 passive reactions. |
| **FR-84 Phase 2b (buffered & charged exterior continuum ports)** | **ADMITTED & WITNESSED** (merged with `398e54c07` / D496; zero reaction routes on ports) | Buffered & charged 3D exterior continuum (`BufferedContinuumFieldExchange`, uniform `phi_o == 0`, two-plate capacitance) + cytoplasmic proton buffer + FR-89 saturable intracellular metabolism + electrogenic FR-82/FR-86 cycles + coupled `ion_rotary_serial@1` rotor, with `row_checks="device"` parity and split-checkpoint restart (`test_proton_buffer_kind.py`); reactions on continuum ports remain strictly refused. |
| **FR-42 / FR-58 neutral & exchangeable labels** | **ADMITTED** | `ExtendedLocalSpeciesReactions` computes exact unidirectional `(J+, J-)` per stage and passes them directly to `one_way_moves` and `ConversionStages`. |
| **FR-68 `audit-thermodynamics`** | **ADMITTED & INTEGRATED** | `PASSIVE_REACTION_LAWS` includes `reversible_saturable_detailed_balance@1` as `"class": "passive"`, `"included_in_loop_closure": True`. |
| **FR-59 `exact_free_energy_heat@1`, FR-74 `initially_empty`, driven/open/templates beside buffers or rotors** | **REFUSED** (fail-closed) | Existing guards retained intact. |

---

## 5. D148 Static-Absence, Schema, Refusal Table, Acceptance Criteria, and Test Plan

### 5.1 D148 Static-Absence Architecture (`0`-Diff Jaxprs on All Existing Worlds)

1. Pure host predicate `species_reactions.uses_extended_passive_kinetics(model)` returns `True` iff `local_species_reactions@1` declares any `reversible_saturable_detailed_balance@1` reaction. It is `False` on every legacy and FR-84 Phase 2b non-FR-89 world.
2. `pump_composite_spec.operator_for(model, law)` and `pump_composite._implementation` dispatch `species_reactions.EXTENDED_OPERATOR` (`ExtendedLocalSpeciesReactions`) strictly when `uses_extended_passive_kinetics(model)` is `True`, and record `("extended_species_reactions", True)` in `structure_key` and `batch_signature`.
3. `LocalSpeciesReactions` (`OPERATORS[LAW_ID]`) stays bit-for-bit untouched in `LAYOUT_FIELDS`, `STATE_AXES`, `READOUT_COLUMNS`, `bind`, `network`, `route_rates`, `half_step_terms`, `_buffer_context`, `observe`, `working_size`, `fixed_working_size`, and `batch_signature`.
4. `ExtendedLocalSpeciesReactions` adds 7 layout arrays (`reaction_entry_km_mM`, `reaction_entry_saturated`, `reaction_route_affinity_share`, `reaction_route_denom_independent`, `reaction_route_gamma0`, `reaction_factor_basal`, `reaction_routed_node_mask`), 1 diagnostic state field (`reaction_route_heat_pJ` in `EXTENDED_SIGNED_FIELDS`), and 1 readout (`reaction_dissipation_rate_pJ_per_s`).

### 5.2 Exact JSON Schema (`cells.species_reaction.reversible_saturable_detailed_balance@1`)

```json
{
  "id": "gapdh_pgk_coupled",
  "sites": {"cells": "all"},
  "reactants": {"G3P": 1, "NAD": 1, "Pi": 1, "ADP": 1},
  "products": {"PG3": 1, "NADH": 1, "ATP": 1, "H": 1},
  "law": "cells.species_reaction.reversible_saturable_detailed_balance@1",
  "catalyst": null,
  "max_rate_mM_per_s": 0.2,
  "saturation_mM": {
    "G3P": 0.2, "NAD": 0.5, "Pi": 2.0, "ADP": 0.4,
    "PG3": 0.3, "NADH": 0.2, "ATP": 1.5, "H": 1e-4
  },
  "denominator": "common_modular",
  "affinity_share": 2,
  "factors": [
    {
      "law": "hill_inhibition",
      "species": "ATP",
      "half_saturation_mM": 4.0,
      "hill_coefficient": 2.0,
      "basal_fraction": 0.15
    }
  ]
}
```

**Schema rules (explicit-keys contract):**
- Required keys: `id`, `sites`, `reactants`, `products`, `law`, `catalyst`, rate key (`catalytic_rate_per_s` iff `catalyst is not None`, else `max_rate_mM_per_s`, finite `> 0`), `saturation_mM` (dict mapping subset of participating species to finite `> 0` float; empty `{}` allowed), `denominator` (`"common_modular"` or `"independent"`), `affinity_share` (integer `1..8`, bool refused), `factors` (list).
- Factor keys: required `law` (`"hill_activation"` or `"hill_inhibition"`), `species` (listed species), `half_saturation_mM` (`> 0`), `hill_coefficient` (`> 0`); optional `basal_fraction` (finite float in `[0, 1)`, omitted defaults to `0.0`, refused on legacy laws).

### 5.3 Exhaustive Fail-Closed Refusal Table (R1–R22)

| # | Phase | Trigger Condition | Enforcing Site |
| --- | --- | --- | --- |
| R1 | Parse | Open reaction (`kind != "closed"`) on `PASSIVE_SATURABLE_LAW` | `species_reactions._reaction` |
| R2 | Parse | Empty reactants or empty products, or all $\nu_s = 0$ | `species_reactions._reaction` / `_kind` |
| R3 | Parse | Net charge change $\sum_s \nu_s z_s \ne 0$ (integer) | `species_reactions._kind` |
| R4 | Parse | Side molecularity $\sum \alpha > 16$ or $\sum \beta > 16$ on `PASSIVE_SATURABLE_LAW` (raised from `12` in D550, verified by `R4_mol17_refused`; or $> 3$ on `PASSIVE_LAW`) | `species_reactions._reaction` |
| R5 | Parse | `affinity_share` not `int` (incl. `bool`), or `< 1`, or `> 8` | `species_reactions._reaction` |
| R6 | Parse | `denominator` not in `{"common_modular", "independent"}` (incl. `"convenience"`) | `species_reactions._reaction` |
| R7 | Parse | `saturation_mM` not a dict, names a non-participating species, or value $\le 0$ / non-finite | `species_reactions._reaction` |
| R8 | Parse | Rate key mismatch with `catalyst`, or rate $\le 0$ / non-finite | `species_reactions._law_keys` / `_reaction` |
| R9 | Parse | `catalyst` unlisted, or also a reactant/product of the reaction | `species_reactions._reaction` |
| R10 | Parse | Factor `half_saturation_mM <= 0`, `hill_coefficient <= 0`, `basal_fraction` outside `[0, 1)` (incl. `1.0`, `< 0`, non-finite, `bool`, or declared on legacy laws) | `species_reactions._factors` |
| R11 | Parse | Unknown/missing keys on reaction or factor | `species_reactions._fields` |
| R12 | Parse | Reaction site is a held bath (`reservoir=True`) | `species_reactions._sites` |
| R13 | Definition | Closed reaction violates any model-level `moieties` entry | `species_registry.check_moieties` via `LocalSpeciesReactions.species_moieties` |
| R14 | Definition | Operator `standard_mu_RT` disagrees with `species_registry` | `species_registry.check_potentials` |
| R15 | Definition | Any listed species (including catalyst/factor) is an inert buffer row or multi-form row | `species_registry.check_two_form_rows` & `buffered_proton_composition` |
| R16 | Definition | Multi-ligand or non-monoprotic `rapid_binding@1` closure beside reactions touching closure or rotors | `buffered_proton_composition.monoprotic_buffer_closure` |
| R17 | Definition | Legacy v1 `rapid_proton_buffer@1` beside FR-82/FR-86 `material_term` proton cycles | `transporter.py` |
| R18 | Definition | Driven reaction, open source/sink, or replacement template beside buffer or rotors | `buffered_proton_composition.passive_reactions_refusal` |
| R19 | Definition | Non-CPU backend without unambiguous `XLA_FLAGS="--xla_gpu_deterministic_ops=true"` (D550), or `rk4` solver beside buffers/rotors | `species_reactions.check_definition` & `buffered_proton_composition` |
| R20 | Definition | Volume-changing operator on reacting/buffered node, or reaction routed on a `continuum_field_exchange@1` port | `species_common.check_volume_changers`, `buffered_proton_composition`, `continuum_field_exchange.py` |
| R21 | Definition | `exact_free_energy_heat@1` on `@3` membranes/channels/pumps, or `initially_empty` outside rows on passive reaction | `pump_composite.exact_patch_errors`, `pump_composite.empty_row_errors` |
| R22 | Runtime | Any stage has `h * max L > 0.5`, `h * max rho_bound > 1.0`, `free_proton` non-convergence, `envelope_valid == False`, non-positive/non-finite stage or end amount, or passive node/route heat `< -1e-12 pJ` | `_extended_half_step_terms` / composite checks |

### 5.4 Acceptance Criteria & D224 Test Placement (Zero New Test Files)

Following D224 (zero new test files) and test-tier budgets (Tier 1 $\le 20\text{ s}$, Tier 2 $\le 90\text{ s}$):

| Existing Test File | Tier | FR-89 Additions |
| --- | --- | --- |
| `tests/unit/test_species_reactions_refusals.py` | Tier 1 | Parametrized refusals R1–R21 (incl. `R4_mol17_refused` replacing the prior cap-12 row in D550, `"convenience"` refusal, `basal_fraction` domain/legacy refusal, `lumped_elementary_witness` and 6 constitutive modifier refusals, `species_moieties` closed-reaction refusal, `to_dict` round-trip, `parameters()`, FR-68 `audit_spec` passive loop closure & planted loop mismatch). |
| `tests/unit/test_species_reactions_halfstep.py` | Tier 1 | 60-digit `Decimal` oracle (`common_modular` & `independent`, $m \in \{1..8\}$, log-space extreme $c/K$ ratio, $|X| \le 500$), `1 mM <-> 1000 mM` frame invariance, zero-concentration finiteness down to `1e-15 mM`, high side molecularity (`12` and D550 up to `16` with `lumped_elementary_witness` and 6 symmetric modifiers), 4-on-4 stiffness counterexample + spectral bound, exact 4-species adviser mixed-node counterexample, buffered 6-reaction network $O(h^3)$ convergence + `_buffer_energy_change` + per-route `reaction_route_heat_pJ` closure (non-reversing & reversing), and planted faults. |
| `tests/unit/test_species_reactions.py` | Tier 1 | D148 static-absence (`0`-diff `jax.make_jaxpr` + `LAYOUT_FIELDS` invariance on legacy worlds), `ExtendedLocalSpeciesReactions` contract/field-owners/batch-signature/readout/idleness/one-way label checks, `export_extended_reaction_graph` (D550), and canonical sorted dict reload, permutation-invariant cancelling team sums, and observation-path `power_binding`/modifier finiteness checks (D555). |
| `tests/unit/test_proton_buffer_kind.py` | Tier 3 | Heavy compiled full-bioenergetic multi-physics compositions: World A (all 4 FR-82/FR-86 cycles + coupled 2-shaft rotors + FR-89 network + FR-83 buffered held-bath jump + separate offline X2 check), World B (FR-84 Phase 2a 2-cell overlapping continuum field + FR-89 network), World C (`LiveMotorSession` strictly X2-off over World A verifying `compile_count == 1` and replay parity). |

---

## 6. Constitutive Thermodynamically Neutral Modifiers, Raised Molecularity (`16`), Elementary Witnesses, and Graph Export

### 6.1 Raised Molecularity Cap (`EXTENDED_MAX_MOLECULARITY = 16`) and `lumped_elementary_witness`

To support lumped multi-step synthesis and renewal pathways (such as 10-reactant to 15-product reversible synthesis steps) without compromising thermodynamic or stoichiometric auditability:

1. **Molecularity cap:** `EXTENDED_MAX_MOLECULARITY` on `cells.species_reaction.reversible_saturable_detailed_balance@1` is raised from `12` to `16` (both reactant and product sides $\le 16$). Legacy `ideal_detailed_balance_mass_action@1` and driven `mass_action` retain `MAX_MOLECULARITY = 3`.
2. **Optional `lumped_elementary_witness`:** An extended reaction may declare a list or mapping of elementary sub-steps (`steps`, optional `max_elementary_molecularity` integer in `[1, 6]` defaulting to `4`, optional transient `intermediates` disjoint from listed network species). Each step specifies positive integer `reactants` and `products` (each side $\le$ elementary molecularity bound, non-empty, non-noop, all species in `listed | intermediates`) and **exclusively one** of `standard_delta_g_RT` ($\Delta g_k^\circ$) or `equilibrium_constant` ($K_{\text{eq}, k} > 0$, mapped to $-\ln K_{\text{eq}, k}$). Parse-time validation fails closed (`ConfigError`) unless:
   - exact integer net stoichiometry summed across all elementary steps equals the lumped reaction's exact net stoichiometry (`products - reactants`, automatically verifying exact cancellation of all transient intermediates), and
   - $|\sum_k \Delta g_k^\circ - \Delta g_{\text{lumped}}^\circ| \le 10^{-9} \max(1, |\Delta g_{\text{lumped}}^\circ|)$.

### 6.2 Six Thermodynamically Neutral Constitutive Modifiers

Every constitutive modifier on `PASSIVE_SATURABLE_LAW` scales forward and reverse fluxes **identically**:
$$J_r = m_r(\mathbf{c}, \mathbf{u})\bigl(J_r^+ - J_r^-\bigr), \qquad m_r(\mathbf{c}, \mathbf{u}) = \prod_{k} m_{r,k}(\mathbf{c}, \mathbf{u}) \ge 0.$$
Because $m_r \ge 0$ multiplies both $J_r^+$ and $J_r^-$ identically (evaluated in log space as $\sum_k \ln m_{r,k}$ paired with an explicit zero-gate mask `route_mod_active`), **exact local detailed balance** ($J_r^+ / J_r^- \equiv e^{-\Delta G_r / RT}$), **exact equilibrium zero** ($\Delta G_r = 0 \implies J_r = 0$), **Wegscheider cycle closure**, **non-negative entropy production** ($\dot{H}_r = RT\,J_r A_r \ge 0$), and **zero unexplained work** ($W_i \equiv 0$ on passive-only nodes) hold identically for every modifier individually and under arbitrary composition.

| Modifier `kind` | Mathematical Form $m(\mathbf{c}, \mathbf{u})$ | Fail-Closed Parse & Runtime Guards |
| --- | --- | --- |
| `collective_team_activity` | Coupled team logits $z_c = z_{0,c} + g_{\text{team}}\bigl(\sum_{k} M_{c,k} s_k + \Delta_{\text{shared}}\bigr) + \Delta_{\text{logit}}$ from weighted species-group shifts $g_{\text{site},c}(\sum_j w_{c,j} c_j / T_c - \theta_c)$ plus `linear_fraction`, `ratio`, `pmf_logistic`, `pmf_tanh` (with optional log-ratio proton sensor), and `external_signal` shifts; overflow-safe stabilized log-activities $\ln a_c = -\operatorname{logaddexp}(0, -z_c)$, $\ln(1-a_c) = -\operatorname{logaddexp}(0, z_c)$, abundance-weighted mean $\bar{a} = \sum_c \phi_c a_c$, or custom non-negative weighted sum $\sum_c w_c a_c$. Publishes globally unique named channels consumable by `rational_activity_factor`. | Empty teams, non-unit abundance sum, `total_scale_mM <= 0`, non-$C\times C$ mixture, duplicate team/`mean_channel` IDs across top-level or inline ensembles, conflicting `default_value`/`default_pmf_mV` per `signal_id`, unknown species/channel, invalid mode, non-finite external signal, `0/0` ratio, `c <= 0` proton sensor, negative/non-finite concentrations, or logit overflow (`mod_valid = False`, enforced in `half_step` and `observe`). |
| `workload_competition` | $\text{budget} / \bigl(\text{half} + \sum_j \text{demand}_j\, c_j\, c_{\text{cofactor},j}\bigr)$ over a named `workload_classes` pool or inline reaction class (evaluated overflow-free via shifted log-sum-exp; exact $\text{budget}/\text{half}$ limit at $c_j = 0$). | `budget <= 0`, `half <= 0`, `demand < 0`, empty terms, unknown species/cofactor/class, negative/non-finite concentrations. |
| `rational_activity_factor` | $(K + a_{\text{ref}}) / (K + a_{\text{eff}})$ with $a_{\text{eff}} = a_c$ (`mode="active"`) or $1 - a_c$ (`mode="inactive"`) from a declared team activity channel. | `half_saturation <= 0`, `reference_activity` outside `[0, 1]`, unknown channel, invalid mode. |
| `power_binding` | $(c_k / x_{\text{ref}})^m$ evaluated in log space as $m(\ln c_k - \ln x_{\text{ref}})$ for positive integer $m \ge 1$ (exact zero-gate at $c_k = 0$ without `log(0)`). | `reference_mM <= 0`, non-integer or `< 1` exponent (bool refused), unknown species, negative/non-finite concentration. |
| `discrete_motor_gate` | Per-shaft discrete binary state $s_k \in \{0, 1\}$ (0 = CCW, 1 = CW): `cw_access` ($c_{\text{cw}}$ if CW else $1$), `release` ($s_k f_{\text{rel}}$), or `retain` ($1 - s_k f_{\text{rel}}$). Accepts runtime shaft state array/dict (`motor_cw=`) or bound layout defaults; zero gates bypass `log(0)` cleanly. | Invalid/negative/out-of-range shaft index, `cw_access` or `release_fraction` outside `[0, 1]`, conflicting `default_cw`, non-binary shaft state (refused at parse, `observe()`, or `valid = False` in JIT), non-`None` overrides on non-modifier worlds. |
| `precursor_renewal` | $\prod_i \bigl(P_i / (c_i + K_i)\bigr)^{n_i}$ evaluated overflow/underflow-safely in log space as $\sum_i n_i (\ln P_i - \operatorname{logaddexp}(\ln c_i, \ln K_i))$ with exact finite limit $(P_i / K_i)^{n_i}$ at $c_i = 0$. | Empty precursor list, `scale_mM <= 0`, `half_saturation_mM <= 0`, `exponent <= 0`, unknown species, negative/non-finite concentrations. |

### 6.3 Declarative Export & D148 Static-Absence Invariance

- **Declarative graph export (`export_extended_reaction_graph`):** Exposed both at module level (`cells.operators.species_reactions.export_extended_reaction_graph`) and as `ExtendedLocalSpeciesReactions.export_extended_reaction_graph(declaration_or_spec, spec=None)`. Returns a fresh, read-only, JSON-serializable descriptor of normalized species, stoichiometry, standard thermodynamics ($\Delta g^\circ$, $\ln K_{\text{eq}}$, Haldane $\gamma_0$), molecularity and validated witness metadata, resolved modifier declarations, external signals, motor shaft counts/defaults, and route mappings for downstream fused GPU/CPU graph compilers.
- **Strict D148 `0`-diff invariance:** Legacy `LocalSpeciesReactions` worlds stay untouched. Non-modifier `ExtendedLocalSpeciesReactions` worlds bind `0`-length (`0`-byte) modifier layout arrays, fail the static shape predicate `_has_constitutive_modifiers(p)`, and trace character-for-character `0`-diff jaxprs with unchanged `batch_signature` and `fixed_working_size`.
- **Canonical dict ordering & observation-path finiteness (D555, `b7c601fcc`):** All FR-89 modifier parsers, `lumped_elementary_witness` mappings, `PASSIVE_SATURABLE_LAW` dicts, and `export_extended_reaction_graph` canonicalize dict keys in sorted order so JSON-sorted snapshots reload cleanly (`write_snapshot -> load_snapshot -> continue` bitwise identical) and permutations of cancelling team weights produce identical fingerprints, layouts, and activities. `LOG_EXP_MAX` and finiteness checks on `power_binding` and composed modifiers are enforced consistently across `evaluate_constitutive_modifiers`, `half_step`, `stage_report`, `observe`, and `observe_history` (including `DormantExtendedLocalSpeciesReactions`), refusing extreme int64-overflowing exponents and `inf` rates/dissipations while cleanly admitting underflow to `0.0`.
