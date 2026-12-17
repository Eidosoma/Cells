# Stoichiometric proton-coupled ATP synthase (`cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`)

**In one sentence:** A declared integer number of protons cross a membrane down their electrochemical gradient to synthesize one ATP molecule from ADP and phosphate, reversing into proton-pumping hydrolysis when the gradient falls.

## In plain words

Membrane ATP synthases couple the inward flow of protons to the synthesis of ATP from ADP and
inorganic phosphate, and run backward to pump protons out when ATP is abundant and the proton
gradient is weak. Different rotors use different integer numbers of protons per ATP, such as three
in many mitochondria and four in many bacteria and chloroplasts. This law lets each
[population](../../GLOSSARY.md#population) declare that integer count from one to eight, keeping
exact charge and base-form proton balance across the [patch](../../GLOSSARY.md#patch) while taking
every standard free energy from the species registry. Its saturable reversible kinetics enforce
detailed balance at every state with zero hardcoded biochemical constants. It leaves out uncoupled
proton slip, enzyme-specific Mg speciation constants beyond a declared binding closure, and rotor
inertia.

## Seen from each field

- **Biology:** reversible proton-translocating F1F0 ATP synthase with a configurable integer
  proton-to-ATP gear ratio.
- **Chemistry:** base-form synthesis of ATP4- from ADP3- and HPO4 2- consuming one scalar proton
  alongside n_H translocated protons, conserving charge and atoms.
- **Physics:** an electrogenic reversible cycle moving charge minus n_H from N to P, obeying local
  detailed balance against the proton-motive force and chemical affinity.
- **Computing:** a declarative monomial `CycleForm` using an exact integer `Affine` count on `H@N`
  and affine exponents in its translocation barrier, run by the transporter kind.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`; definitions write `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1` |
| Runs in | `cells.kind.transporter@1`, its host, in `cells.model.resolved_pump_tissue@3`. Definitions of `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` can declare it |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Role | What | Unit | Which way is positive |
| --- | --- | --- | --- |
| Reads | `cells.binding.rapid_binding@1`, current at each inner stage | | |
| Changes | `ADP@N`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `Pi@N`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `ATP@N`: 1 per cycle | | inward-positive, per forward cycle |
| Changes | `H@N`: `n_H - 1` per cycle | | inward-positive, per forward cycle |
| Changes | `H@P`: `-n_H` per cycle | | inward-positive, per forward cycle |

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
base-form $\text{ADP}^{3-}$, $\text{HPO}_4^{2-}$, $\text{ATP}^{4-}$ and $\text{H}^+$, and
declares its capacity $k$ (fmol cycles/s), integer [stoichiometry](../../GLOSSARY.md#stoichiometry)
$n_H \in \{1, \dots, 8\}$, and half-saturation constants $K_\text{ADP}$, $K_\text{Pi}$ and
$K_\text{ATP}$ (mM). With [availability](../../GLOSSARY.md#availability) $v \in [0, 1]$, free
concentrations in mM, and dimensionless voltage $\psi = F(\phi_N - \phi_P)/RT$ (where $F$ is the
Faraday constant in C/mol, $R$ the gas constant in J/(mol·K), and $T$ temperature in K), one
forward cycle moves $q = -n_H$ elementary charges from N to P:

$$\text{ADP}^{3-}(N) + \text{HPO}_4^{2-}(N) + n_H\,\text{H}^+(P) \rightleftharpoons \text{ATP}^{4-}(N) + (n_H - 1)\,\text{H}^+(N) \quad (+\,\text{H}_2\text{O}).$$

The [cycle free energy](../../GLOSSARY.md#cycle-free-energy) over $RT$ is computed solely from the
species registry's standard potentials ($g^\circ$ at standard concentration $c_0$):

$$x = g^\circ + \ln\frac{[\text{ATP}^{4-}]_N}{[\text{ADP}^{3-}]_N [\text{HPO}_4^{2-}]_N} + (n_H - 1)\ln[\text{H}^+]_N - n_H\ln[\text{H}^+]_P + n_H\psi.$$

With standard state $c^\circ = 1$ mM, its reversible saturable prefactor and fluxes (fmol cycles/s)
are

$$S = \left(1 + \frac{K_\text{ADP}}{[\text{ADP}]_N}\right)^{-1}
      \left(1 + \frac{K_\text{Pi}}{[\text{Pi}]_N}\right)^{-1}
      \left(1 + \frac{[\text{ATP}]_N}{K_\text{ATP}}\right)^{-1}
      \left(1 + \left(\frac{[\text{H}^+]_N}{[\text{H}^+]_P} e^\psi\right)^{n_H/2}\right)^{-1},$$

$$J^+ = k v S, \qquad J^- = J^+ e^x, \qquad J = J^+ - J^- = J^+(1 - e^x).$$

- **Detailed balance and dissipation:** $J^+/J^- = e^{-x}$ identically, $J = 0$ if and only if
  $x = 0$, and the booked [heat](../../GLOSSARY.md#heat) $-RT\,J\,x$ is never negative. Both
  $J^+$ and $J^-$ stay finite as any non-proton substrate or product ($[\text{ADP}]_N$,
  $[\text{Pi}]_N$, or $[\text{ATP}]_N$) vanishes; positive aqueous $[\text{H}^+] > 0$ is guarded by
  the monomial positivity and $x \le 80$ domain checks.
- **Domain:** one-sided monomial domain $x \le 80$ with positive free concentrations; states
  outside it are refused, never clipped.
- **Step rules and closures:** declares both the charge slope and the population's own material
  rate, and declares base forms reading `cells.binding.rapid_binding@1`, so buffered proton and
  nucleotide rows stay exact in the shared [inventory](../../GLOSSARY.md#inventory).
- **Left out:** proton slip modes, organism-specific kinetic constants, and explicit rotor inertia.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** general reversible n_H-proton-coupled F1F0 ATP synthase stoichiometry in Frame B with local detailed balance and saturable synthetic kinetics
- **Place:** docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.1; local detailed balance as in Seifert (2012) §9.4.5
- **Licence of the numbers:** no biochemical number is taken: n_H, K_ADP_mM, K_Pi_mM, K_ATP_mM and capacity are declared by the population, and all standard potentials come from species_registry
- **Departures:** the saturable nucleotide, phosphate and symmetric PMF barrier prefactor is a synthetic detailed-balance form, not a measured single-enzyme kinetic scheme; tight coupling of n_H protons per ATP; uncoupled proton slip is another law's mode; reads free base-form concentrations directly, relying on cells.binding.rapid_binding@1 where speciation is declared
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

- **Frame-B stoichiometry and synthetic kinetics (`Der`):** derived in [the stoichiometric
  bioenergetic cycles design](../../../STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md) (§2.1) with no
  biochemical constants embedded in the law.
- **Local detailed balance (`relayed`):** Seifert (2012) §9.4.5, relayed from the rotary-step law's
  reading, establishing the exact ratio $J^+/J^- = e^{-x}$ while leaving the saturable kinetic
  prefactor $S$ as a population-parameterized synthetic form.

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_four_bioenergetic_cycle_laws_meet_thermodynamics_and_each_plant_misses`.

<!-- /generated -->

Checked against an independent 60-digit decimal reference (bypassing the form's evaluator) across
$n_H \in \{1, 3, 4, 8\}$ at forward synthesis ($x < 0$), exact stall ($x = 0$, $J = 0$), and
reverse hydrolysis ($x > 0$) states for fluxes, exact local detailed balance, charge moved,
dissipated heat, and voltage and concentration slopes. Planted errors verify refusal of
charge-unbalanced affine counts, non-integer affine parameters, out-of-range $n_H$, missing
registry potentials, and corrupted prefactors, alongside an end-to-end composed bioenergetic world
checking [ledger](../../GLOSSARY.md#ledger) closure and step-halving convergence.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Aggregate configurable Frame-B proton-coupled ATP synthase cycle law (FR-82, integer n_H in 1..8 H+/ATP, q = -n_H, synthetic saturable detailed-balance prefactor, stage_term and material_term) landed on CPU with 3-round independent non-builder review (60-digit Decimal audit, ledger closure, 0-diff D148 jaxprs) and full stack gate (D488); leaves out uncoupled proton slip, organism-specific kinetic constants, and rotor inertia; no pre-registered comparison protocol yet, and does NOT model an explicit multi-subunit F0F1 rotary or assembly machine.
- **Source:** [`docs/DECISIONS.md` (D488)](../../../DECISIONS.md#d488-fr-79-f8570d48e-fr-82-eaaa5be6e-and-fr-68-e730ade68-landed-via-3-head-lane-a-full-src-stack-gate)

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/proton_coupled_atp_synthase_stoichiometric.py`](../../../../src/cells/laws/cycles/proton_coupled_atp_synthase_stoichiometric.py) (`cells.laws.cycles.proton_coupled_atp_synthase_stoichiometric`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`.

<!-- /generated -->
