# Multi-ATP proton-coupled synthase (`cells.cycle.proton_coupled_multi_atp_synthase@1`)

**In one sentence:** Declared integer protons cross a membrane down their electrochemical gradient to synthesize declared integer ATP and water, reversing into proton-pumping hydrolysis when the gradient falls.

## In plain words

Rotary membrane ATP synthases couple a full turn of a multi-subunit proton ring to multiple
catalytic ATP synthesis events, producing irreducible integer ratios such as ten protons per three
ATP or fourteen protons per three ATP. This law lets each
[population](../../GLOSSARY.md#population) declare its integer proton count from one to
twenty-four, its integer ATP count from one to six, and its integer affinity share from one to
eight, while booking explicit stoichiometric water export across the
[patch](../../GLOSSARY.md#patch). Charge conservation, atom balance, and standard-state frame
invariance hold exactly, with every standard chemical potential taken from the species registry.
Its substrate-saturable reversible kinetics enforce exact local detailed balance with zero
hardcoded biochemical constants. It leaves out uncoupled proton slip, enzyme-specific Mg
speciation constants beyond a declared binding closure, and explicit rotor inertia.

## Seen from each field

- **Biology:** reversible multi-ATP proton-translocating rotary ATP synthase supporting arbitrary
  integer full-turn proton-to-ATP gear ratios and explicit water stoichiometry.
- **Chemistry:** base-form synthesis of n_ATP ATP4- and n_ATP H2O from n_ATP ADP3- and n_ATP
  HPO4 2- with n_H translocated protons and (n_H - n_ATP) released N-side protons, conserving
  charge and all atoms.
- **Physics:** an electrogenic reversible cycle moving charge minus n_H from N to P with
  parameterized Horiuti-Boreskov stoichiometric number m, obeying exact local detailed balance and
  non-negative dissipation.
- **Computing:** a declarative monomial `CycleForm` using an exact integer `Linear` count on `H@N`
  and a parameterized `MonomialRate.share`, run by the transporter kind without kernel changes.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.proton_coupled_multi_atp_synthase@1`; definitions write `cells.cycle.proton_coupled_multi_atp_synthase@1` |
| Runs in | `cells.kind.transporter@1`, its host, in `cells.model.resolved_pump_tissue@3`. Definitions of `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` can declare it |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Role | What | Unit | Which way is positive |
| --- | --- | --- | --- |
| Reads | `cells.binding.rapid_binding@1`, current at each inner stage | | |
| Changes | `ADP@N`: `-n_ATP` per cycle | | inward-positive, per forward cycle |
| Changes | `Pi@N`: `-n_ATP` per cycle | | inward-positive, per forward cycle |
| Changes | `ATP@N`: `n_ATP` per cycle | | inward-positive, per forward cycle |
| Changes | `H@N`: `n_H - n_ATP` per cycle | | inward-positive, per forward cycle |
| Changes | `H@P`: `-n_H` per cycle | | inward-positive, per forward cycle |
| Changes | `Water@P`: `n_ATP` per cycle | | inward-positive, per forward cycle |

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
base-form $\text{ADP}^{3-}$, $\text{HPO}_4^{2-}$, $\text{ATP}^{4-}$, $\text{H}^+$ and neutral
$\text{H}_2\text{O}$, and declares its capacity $k$ (fmol cycles/s), integer
[stoichiometry](../../GLOSSARY.md#stoichiometry) $n_H \in \{1, \dots, 24\}$ and
$n_{\text{ATP}} \in \{1, \dots, 6\}$, integer Horiuti–Boreskov affinity share
$m \in \{1, \dots, 8\}$, and half-saturation constants $K_{\text{ADP}}$ and $K_{\text{Pi}}$ (mM).
With [availability](../../GLOSSARY.md#availability) $v \in [0, 1]$, free concentrations in mM, and
dimensionless voltage $\psi = F(\phi_N - \phi_P)/RT$ (where $F$ is the Faraday constant in C/mol,
$R$ the gas constant in J/(mol·K), and $T$ temperature in K), one forward cycle moves $q = -n_H$
elementary charges from N to P:

$$n_{\text{ATP}}\,\text{ADP}^{3-}(N) + n_{\text{ATP}}\,\text{HPO}_4^{2-}(N) + n_H\,\text{H}^+(P) \rightleftharpoons n_{\text{ATP}}\,\text{ATP}^{4-}(N) + (n_H - n_{\text{ATP}})\,\text{H}^+(N) + n_{\text{ATP}}\,\text{H}_2\text{O}(P).$$

The [cycle free energy](../../GLOSSARY.md#cycle-free-energy) over $RT$ is computed solely from the
species registry's standard potentials ($g^\circ = \sum_s \Delta_s (\mu_s^\circ(c_0)/RT - \ln c_0)$
at declared standard concentration $c_0$):

$$x = g^\circ + n_{\text{ATP}}\ln\frac{[\text{ATP}^{4-}]_N\,[\text{H}_2\text{O}]_P}{[\text{ADP}^{3-}]_N\,[\text{HPO}_4^{2-}]_N} + (n_H - n_{\text{ATP}})\ln[\text{H}^+]_N - n_H\ln[\text{H}^+]_P + n_H\psi.$$

With standard state $c^\circ = 1$ mM, its reversible substrate-saturable Horiuti–Boreskov
affinity-share prefactor and fluxes (fmol cycles/s) are

$$S_0 = \left(1 + \frac{K_{\text{ADP}}}{[\text{ADP}]_N}\right)^{-1}
        \left(1 + \frac{K_{\text{Pi}}}{[\text{Pi}]_N}\right)^{-1},
  \qquad
  S = \frac{S_0}{\sum_{i=0}^{m-1} e^{i x / m}},$$

$$J^+ = k v S, \qquad J^- = J^+ e^x, \qquad J = J^+ - J^- = k v S_0\bigl(1 - e^{x / m}\bigr).$$

- **Detailed balance and dissipation:** $J^+/J^- = e^{-x}$ identically, $J = 0$ if and only if
  $x = 0$, and the booked [heat](../../GLOSSARY.md#heat) $-RT\,J\,x$ is never negative.
- **Standard-state invariance and explicit water:** shifting every species' standard potential by
  $\mu_s^\circ(c_0') = \mu_s^\circ(c_0) + RT\ln(c_0'/c_0)$ leaves $x$, $J^+$, $J^-$, $J$, and every
  [ledger](../../GLOSSARY.md#ledger) invariant; holding $\text{Water}@P$ at $c_{\text{Water}} = c_0$
  gives unit water activity while booking exact boundary chemical work, whereas finite unheld water
  books zero imposed reaction work.
- **Domain:** one-sided monomial domain $x \le 80$ with positive free concentrations; states
  outside it are refused, never clipped.
- **Step rules and closures:** declares both the charge slope and the population's own material
  rate, and declares base forms reading `cells.binding.rapid_binding@1`, so buffered proton and
  nucleotide rows stay exact in the shared [inventory](../../GLOSSARY.md#inventory).
- **Left out:** proton slip modes, enzyme-specific kinetic constants, and explicit rotor inertia.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** general reversible multi-ATP proton-coupled rotary synthase stoichiometry in Frame B with explicit water, local detailed balance, and Horiuti-Boreskov affinity-share kinetics
- **Place:** docs/MULTI_ATP_SYNTHASE_DESIGN.md §3; stoichiometric number in Horiuti (1957) pp. 339-342 and Boreskov (1945); local detailed balance as in Seifert (2012) §9.4.5
- **Licence of the numbers:** no biochemical number is taken: n_H, n_ATP, affinity_share, K_ADP_mM, K_Pi_mM and capacity are declared by the population, and all standard potentials come from species_registry
- **Departures:** the ADP and Pi Michaelis saturation prefactor with integer Horiuti-Boreskov stoichiometric number m is a general detailed-balance kinetic form, not a measured elementary sub-step scheme of a specific enzyme; tight integer coupling of n_H protons per n_ATP ATP; uncoupled proton slip is another law's mode; reads free base-form concentrations directly, relying on cells.binding.rapid_binding@1 where speciation is declared
- **Work:** Horiuti J (1957). A theorem on the relation between rate constants and equilibrium constant. doi:10.1016/S0360-0564(08)60183-2
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

- **Multi-ATP stoichiometry and parameterized affinity share (`Der`):** derived in
  [the multi-ATP synthase design](../../../MULTI_ATP_SYNTHASE_DESIGN.md) (§3) with no biochemical
  constants embedded in the law.
- **Stoichiometric number (`unread`):** Horiuti (1957) pp. 339–342 and Boreskov (1945), cited for
  the general stoichiometric number relation $1 - e^{x/m}$ linking affinity sharing to composite
  catalytic steps.
- **Local detailed balance (`relayed`):** Seifert (2012) §9.4.5, relayed from the rotary-step law's
  reading, establishing the exact ratio $J^+/J^- = e^{-x}$ while leaving substrate saturation and
  $m$ as population-declared kinetic parameters.

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_multi_atp_synthase_thermodynamics_invariance_and_plants`.

<!-- /generated -->

Checked against an independent analytical reference across multiple integer gears $(n_H, n_{\text{ATP}}, m)$
including $(10, 3, 6)$, $(8, 3, 3)$, $(14, 3, 6)$, $(3, 3, 1)$, and $(4, 1, 1)$ across varied
membrane voltage, proton gradient, and nucleotide/phosphate activities at synthesis ($x < 0$),
exact equilibrium ($x = 0 \implies J = 0$), and hydrolysis ($x > 0$), verifying $1\text{ M} \leftrightarrow 1\text{ mM}$
standard-state invariance, finite-difference parity of `stage_term` and `material_term`, planted
fault refusals, and a compiled `@3` end-to-end run with held unit-activity water and finite unheld
water checking [ledger](../../GLOSSARY.md#ledger) closure, `FR-50` one-way records, device row
checks, and checkpoint restart.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Aggregate configurable Frame-B multi-ATP proton-coupled synthase cycle law (FR-86, integer n_H in 1..24, n_ATP in 1..6, affinity_share in 1..8, explicit Water@P, exact 1 M <-> 1 mM standard-state invariance, stage_term and material_term) landed on CPU with independent non-builder review (code-blind 60-digit Decimal/FD audit across 6 gears, compiled @3 device checks, 0-diff D148 jaxprs) and full stack gate (D493); leaves out uncoupled proton slip, enzyme-specific kinetic constants, and rotor inertia; no pre-registered comparison protocol yet, and does NOT model an explicit multi-subunit F0F1 rotary or assembly machine.
- **Source:** [`docs/DECISIONS.md` (D493)](../../../DECISIONS.md#d493-fr-86-multi-atp-synthase-ed8c46b46-fr-68-exact-rational-joint-feasibility-certification-2fb72899c-fr-84-phase-1-hardening-d8d1a717b-and-lean-proofs-ffcb791ae-de9bfe8a6-landed)

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py`](../../../../src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py) (`cells.laws.cycles.proton_coupled_multi_atp_synthase`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.proton_coupled_multi_atp_synthase@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.proton_coupled_multi_atp_synthase@1`.

<!-- /generated -->
