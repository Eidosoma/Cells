# PEP-dependent sugar phosphotransferase (`cells.cycle.pep_sugar_phosphotransferase@1`)

**In one sentence:** One neutral sugar enters the cell and is phosphorylated using phosphoenolpyruvate to form sugar phosphate and pyruvate with zero net charge crossing the membrane.

## In plain words

Group-translocation phosphotransferase systems import neutral sugars across a membrane while
chemically phosphorylating them in the same cycle, using the high-energy phosphoryl group of
phosphoenolpyruvate rather than ATP or a proton gradient. Because phosphorylation traps the sugar
inside the cell and produces pyruvate in one coupled step, the uptake can run strongly forward
without moving any net electric charge across the [patch](../../GLOSSARY.md#patch). This law
represents the net reversible group-translocation cycle in base forms with zero scalar proton
imbalance, reading all standard potentials from the species registry and declaring Michaelis-Menten
half-saturation constants as population parameters. Because no charge crosses, the
[membrane voltage](../../GLOSSARY.md#membrane-voltage) has no effect. It leaves out explicit
phosphorelay protein intermediates and catabolite regulation.

## Seen from each field

- **Biology:** PEP-dependent phosphotransferase system (PTS) coupling neutral sugar uptake directly
  to phosphorylation.
- **Chemistry:** reversible phosphoryl transfer from PEP3- to a neutral sugar across the membrane,
  yielding SugarP2- and Pyruvate- with zero scalar protons.
- **Physics:** an electroneutral group-translocation cycle driven solely by chemical potential
  differences, obeying local detailed balance with zero voltage coupling.
- **Computing:** a data-only electroneutral monomial `CycleForm` with saturable sugar and PEP
  kinetics, run by the transporter kind.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.pep_sugar_phosphotransferase@1`; definitions write `cells.cycle.pep_sugar_phosphotransferase@1` |
| Runs in | `cells.kind.transporter@1`, its host, in `cells.model.resolved_pump_tissue@3`. Definitions of `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` can declare it |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Role | What | Unit | Which way is positive |
| --- | --- | --- | --- |
| Reads | `cells.binding.rapid_binding@1`, current at each inner stage | | |
| Changes | `Sugar@P`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `PEP@N`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `SugarP@N`: 1 per cycle | | inward-positive, per forward cycle |
| Changes | `Pyruvate@N`: 1 per cycle | | inward-positive, per forward cycle |

Energy role: not yet extracted; the law template has no energy role yet.

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

| Declared | Value | Unit |
| --- | --- | --- |
| Material term | `material_term` |  |
| Fuel kinds | none |  |

<!-- /generated -->

A [population](../../GLOSSARY.md#population) on a membrane [patch](../../GLOSSARY.md#patch) binds
neutral `Sugar` at P and base-form $\text{PEP}^{3-}$, $\text{SugarP}^{2-}$ and
$\text{Pyruvate}^-$ at N, and declares its capacity $k$ (fmol cycles/s) and half-saturation
constants $K_\text{Sugar}$ and $K_\text{PEP}$ (mM). With
[availability](../../GLOSSARY.md#availability) $v \in [0, 1]$ and free concentrations in mM, one
forward cycle moves zero net charge across the membrane ($q = 0$):

$$\text{Sugar}(P) + \text{PEP}^{3-}(N) \rightleftharpoons \text{SugarP}^{2-}(N) + \text{Pyruvate}^-(N).$$

The [cycle free energy](../../GLOSSARY.md#cycle-free-energy) over $RT$ (with $R$ in J/(mol·K) and
$T$ in K) comes solely from the species registry's standard potentials ($g^\circ$):

$$x = g^\circ + \ln\frac{[\text{SugarP}^{2-}]_N [\text{Pyruvate}^-]_N}{[\text{Sugar}]_P [\text{PEP}^{3-}]_N}.$$

With standard state $c^\circ = 1$ mM, its reversible saturable prefactor and fluxes (fmol cycles/s)
are

$$S = \left(1 + \frac{K_\text{Sugar}}{[\text{Sugar}]_P}\right)^{-1}
      \left(1 + \frac{K_\text{PEP}}{[\text{PEP}]_N}\right)^{-1}, \qquad
  J^+ = k v S, \qquad J^- = J^+ e^x, \qquad J = J^+ - J^- = J^+(1 - e^x).$$

- **Detailed balance and electroneutrality:** $J^+/J^- = e^{-x}$ identically, $J = 0 \iff x = 0$,
  $\partial J/\partial\psi \equiv 0$, and the booked [heat](../../GLOSSARY.md#heat) $-RT\,J\,x \ge 0$.
  Both $J^+$ and $J^-$ stay finite as any substrate or product vanishes.
- **Domain:** one-sided monomial domain $x \le 80$ with positive free concentrations.
- **Step rules and closures:** declares the population's own material rate and base forms reading
  `cells.binding.rapid_binding@1`, keeping sugar, phosphoryl, and $\text{C}_3$ moieties exact in
  the [inventory](../../GLOSSARY.md#inventory).
- **Left out:** explicit EI/HPr/EII phosphorelay pools, charged sugars, and regulatory feedback.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** general reversible PEP-dependent group-translocation sugar phosphotransferase stoichiometry in Frame B with local detailed balance and saturable substrate kinetics
- **Place:** docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.4; local detailed balance as in Seifert (2012) §9.4.5
- **Licence of the numbers:** no biochemical number is taken: K_Sugar_mM, K_PEP_mM and capacity are declared by the population, and all standard potentials come from species_registry
- **Departures:** lumps the PEP-to-sugar phosphorelay (EI/HPr/EII) into one reversible group-translocation cycle with a synthetic Michaelis-Menten prefactor; strictly electroneutral (q = 0); charged sugar substrates are separate laws
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

- **Frame-B stoichiometry and synthetic kinetics (`Der`):** derived in [the stoichiometric
  bioenergetic cycles design](../../../STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md) (§2.4) with no
  biochemical constants embedded in the law.
- **Local detailed balance (`relayed`):** Seifert (2012) §9.4.5, relayed from the rotary-step law's
  reading, setting $J^+/J^- = e^{-x}$ while lumping the phosphorelay into a synthetic two-substrate
  Michaelis-Menten prefactor.

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_four_bioenergetic_cycle_laws_meet_thermodynamics_and_each_plant_misses`.

<!-- /generated -->

Checked against an independent 60-digit decimal reference across forward import ($x < 0$), exact
thermodynamic equilibrium ($x = 0$, $J = 0$), and reverse export ($x > 0$) states for fluxes, local
detailed balance, zero voltage slope, concentration slopes, and dissipated heat. Planted errors
verify detection of corrupted prefactors and missing standard potentials, and a composed
bioenergetic world verifies carbon, sugar, phosphoryl, and [ledger](../../GLOSSARY.md#ledger)
closure plus step-halving convergence.

## Status

<!-- generated: status -->

Not stated: no record states a level for this piece.

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/pep_sugar_phosphotransferase.py`](../../../../src/cells/laws/cycles/pep_sugar_phosphotransferase.py) (`cells.laws.cycles.pep_sugar_phosphotransferase`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.pep_sugar_phosphotransferase@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.pep_sugar_phosphotransferase@1`.

<!-- /generated -->
