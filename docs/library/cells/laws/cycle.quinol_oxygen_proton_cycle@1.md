# Stoichiometric proton-translocating quinol:oxygen terminal oxidase (`cells.cycle.quinol_oxygen_proton_cycle@1`)

**In one sentence:** Two quinols reduce one oxygen molecule to water while pumping a declared integer number of protons across the membrane against the electrochemical gradient.

## In plain words

Respiratory terminal oxidases couple the four-electron reduction of molecular oxygen by membrane
quinols to proton translocation across the membrane, building the proton-motive force that powers
ATP synthesis and transport. Different terminal oxidases translocate different integer numbers of
protons per oxygen molecule: zero for uncoupled alternative oxidases, four for non-pumping Q-loop
oxidases, and eight for proton-pumping heme-copper oxidases. This law lets each
[population](../../GLOSSARY.md#population) declare that integer count from zero to twelve along
with an oxygen half-saturation constant, while reading all standard potentials from the species
registry. Its four-electron affinity-shared monomial kinetics obey exact detailed balance across
strongly exergonic states and vanish at stall. It leaves out proton slip, peroxide intermediates,
and enzyme-specific catalytic mechanisms.

## Seen from each field

- **Biology:** general quinol:oxygen terminal oxidase spanning uncoupled, Q-loop, and
  proton-pumping heme-copper respiratory branches.
- **Chemistry:** reversible oxidation of two quinols by one dioxygen to two quinones and two waters
  with zero scalar proton imbalance and n_H translocated protons.
- **Physics:** an electrogenic four-electron redox pump moving charge plus n_H from N to P against
  the proton-motive force, obeying local detailed balance.
- **Computing:** a monomial `CycleForm` with parameterized integer proton stoichiometry, oxygen
  saturation, and affinity share four, run by the transporter kind.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.quinol_oxygen_proton_cycle@1`; definitions write `cells.cycle.quinol_oxygen_proton_cycle@1` |
| Runs in | `cells.kind.transporter@1`, its host, in `cells.model.resolved_pump_tissue@3`. Definitions of `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` can declare it |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Role | What | Unit | Which way is positive |
| --- | --- | --- | --- |
| Reads | `cells.binding.rapid_binding@1`, current at each inner stage | | |
| Changes | `QH2@N`: -2 per cycle | | inward-positive, per forward cycle |
| Changes | `O2@N`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `Q@N`: 2 per cycle | | inward-positive, per forward cycle |
| Changes | `H@N`: `-n_H` per cycle | | inward-positive, per forward cycle |
| Changes | `H@P`: `n_H` per cycle | | inward-positive, per forward cycle |

Energy role: not yet extracted; the law template has no energy role yet.

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

| Declared | Value | Unit |
| --- | --- | --- |
| Stage term | `stage_term` |  |
| Material term | `material_term` |  |
| Fuel kinds | none |  |

<!-- /generated -->

A [population](../../GLOSSARY.md#population) on a membrane [patch](../../GLOSSARY.md#patch) binds
$\text{QH}_2$, $\text{O}_2$, $\text{Q}$ and $\text{H}^+$, and declares its capacity $k$ (fmol
cycles/s), integer [stoichiometry](../../GLOSSARY.md#stoichiometry) $n_H \in \{0, \dots, 12\}$, and
oxygen affinity $k_{\text{O}_2}$ (M). With [availability](../../GLOSSARY.md#availability)
$v \in [0, 1]$, free concentrations in M (standard state $c^\circ = 1000$ mM), and dimensionless
voltage $\psi = F(\phi_N - \phi_P)/RT$ (with $F$ in C/mol, $R$ in J/(mol·K), $T$ in K), one forward
cycle per $\text{O}_2$ moves $q = +n_H$ elementary charges from N to P:

$$2\,\text{QH}_2(N) + \text{O}_2(N) + n_H\,\text{H}^+(N) \rightleftharpoons 2\,\text{Q}(N) + n_H\,\text{H}^+(P) \quad (+\,2\,\text{H}_2\text{O}).$$

The [cycle free energy](../../GLOSSARY.md#cycle-free-energy) over $RT$ comes solely from the
species registry's standard potentials ($g^\circ$):

$$x = g^\circ + 2\ln\frac{[\text{Q}]_N}{[\text{QH}_2]_N} - \ln[\text{O}_2]_N + n_H\ln\frac{[\text{H}^+]_P}{[\text{H}^+]_N} - n_H\psi.$$

With four-electron affinity share $n = 4$, its reversible prefactor and fluxes (fmol cycles/s) are

$$S_0 = \left(1 + \frac{k_{\text{O}_2}}{[\text{O}_2]_N}\right)^{-1}
        \left(1 + \frac{[\text{Q}]_N}{[\text{QH}_2]_N}\right)^{-2}, \qquad
  S = \frac{S_0}{1 + e^{x/4} + e^{x/2} + e^{3x/4}},$$

$$J^+ = k v S, \qquad J^- = J^+ e^x, \qquad J = J^+ - J^- = k v S_0\,(1 - e^{x/4}).$$

- **Detailed balance and respiratory control:** $J^+/J^- = e^{-x}$ identically, $J = 0 \iff x = 0$,
  and the booked [heat](../../GLOSSARY.md#heat) $-RT\,J\,x \ge 0$. At $n_H = 0$, proton rows are
  unmoved, $q = 0$, and the charge conductance vanishes identically.
- **Domain:** one-sided monomial domain $x \le 80$ with positive concentrations, admitting strongly
  exergonic $\text{O}_2$ reduction ($x < -100$) without refusal.
- **Step rules and closures:** declares both the charge slope and the population's own material
  rate, and base forms reading `cells.binding.rapid_binding@1`, keeping buffered proton totals
  exact in the [inventory](../../GLOSSARY.md#inventory).
- **Left out:** uncoupled proton slip, reactive oxygen side reactions, and enzyme-specific heme
  intermediates.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** general reversible n_H-proton-translocating quinol:O2 terminal oxidase stoichiometry in Frame B with local detailed balance, O2 saturation and four-electron affinity sharing
- **Place:** docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.3; local detailed balance as in Seifert (2012) §9.4.5
- **Licence of the numbers:** no biochemical number is taken: n_H, k_O2 and capacity are declared by the population, and all standard potentials come from species_registry
- **Departures:** the O2 saturation and quinol-fraction prefactor with affinity share 4 is a synthetic detailed-balance form, not a measured catalytic cycle of a specific terminal oxidase; tight coupling of n_H protons per O2 (0..12); slip and partial-reduction side reactions are not modelled
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

- **Frame-B stoichiometry and synthetic kinetics (`Der`):** derived in [the stoichiometric
  bioenergetic cycles design](../../../STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md) (§2.3) with no
  biochemical constants embedded in the law.
- **Local detailed balance (`relayed`):** Seifert (2012) §9.4.5, relayed from the rotary-step law's
  reading, setting $J^+/J^- = e^{-x}$ while leaving oxygen saturation, quinol-fraction weighting,
  and four-electron sharing as a synthetic form.

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_four_bioenergetic_cycle_laws_meet_thermodynamics_and_each_plant_misses`.

<!-- /generated -->

Checked against an independent 60-digit decimal reference across $n_H \in \{0, 4, 8\}$ including
strongly exergonic states ($x < -100$), exact stall ($x = 0$, $J = 0$), and reverse states for
fluxes, local detailed balance, charge transfer, oxygen saturation, conductance, and concentration
slopes. Planted errors verify refusal of out-of-range $n_H$, missing standard potentials, and
corrupted prefactors, alongside a composed bioenergetic world checking
[ledger](../../GLOSSARY.md#ledger) closure and step-halving convergence.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Aggregate configurable Frame-B quinol:oxygen terminal oxidase cycle law (FR-82, integer n_H in 0..12 H+/O2, q = +n_H, affinity share 4, synthetic O2-saturation detailed-balance prefactor, stage_term and material_term) landed on CPU with 3-round independent non-builder review (60-digit Decimal audit, ledger closure, 0-diff D148 jaxprs) and full stack gate (D488); leaves out uncoupled proton slip, peroxide/ROS side reactions, and enzyme-specific catalytic schemes; no pre-registered comparison protocol yet, and does NOT model a full biological electron-transport complex or multi-subunit assembly machine.
- **Source:** [`docs/DECISIONS.md` (D488)](../../../DECISIONS.md#d488-fr-79-f8570d48e-fr-82-eaaa5be6e-and-fr-68-e730ade68-landed-via-3-head-lane-a-full-src-stack-gate)

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/quinol_oxygen_proton_cycle.py`](../../../../src/cells/laws/cycles/quinol_oxygen_proton_cycle.py) (`cells.laws.cycles.quinol_oxygen_proton_cycle`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.quinol_oxygen_proton_cycle@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.quinol_oxygen_proton_cycle@1`.

<!-- /generated -->
