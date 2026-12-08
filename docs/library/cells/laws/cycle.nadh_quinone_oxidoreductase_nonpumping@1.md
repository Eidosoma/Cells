# Non-proton-pumping NADH:quinone oxidoreductase (`cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`)

**In one sentence:** An electroneutral membrane dehydrogenase oxidizes NADH using a quinone and one proton on the N side to form NAD and quinol without pumping charge across the membrane.

## In plain words

Type-II NADH:quinone oxidoreductases transfer two electrons from intracellular NADH to the membrane
quinone pool without translocating protons across the membrane. They supply reduced quinol to
downstream respiratory oxidases while dissipating the NADH-to-quinone redox drop as heat rather
than membrane charge separation. This law models that reversible reaction in base forms on the N
side of a [patch](../../GLOSSARY.md#patch), taking every standard potential from the species
registry so it applies to any quinone headgroup without hardcoded numbers. Because no charge crosses
the membrane, the [membrane voltage](../../GLOSSARY.md#membrane-voltage) does not affect its
equilibrium or rate. It leaves out detailed flavin ping-pong intermediates and proton-pumping
complexes, which are separate laws.

## Seen from each field

- **Biology:** non-electrogenic type-II NADH:quinone oxidoreductase (NDH-2) feeding electrons into
  the respiratory quinone pool.
- **Chemistry:** reversible two-electron reduction of quinone by NADH with one scalar proton on the
  N side, conserving charge, pyridine, and quinone moieties.
- **Physics:** a strictly electroneutral reversible chemical cycle obeying local detailed balance
  with zero voltage coupling and non-negative dissipation.
- **Computing:** a data-only electroneutral monomial `CycleForm` with saturable substrate kinetics,
  run on the transporter kind's population axis.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`; definitions write `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1` |
| Runs in | `cells.kind.transporter@1`, its host, in `cells.model.resolved_pump_tissue@3`. Definitions of `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` can declare it |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Role | What | Unit | Which way is positive |
| --- | --- | --- | --- |
| Reads | `cells.binding.rapid_binding@1`, current at each inner stage | | |
| Changes | `NADH@N`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `Q@N`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `NAD@N`: 1 per cycle | | inward-positive, per forward cycle |
| Changes | `QH2@N`: 1 per cycle | | inward-positive, per forward cycle |
| Changes | `H@N`: -1 per cycle | | inward-positive, per forward cycle |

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
base-form $\text{NADH}^{2-}$, $\text{Q}$, $\text{NAD}^-$, $\text{QH}_2$ and $\text{H}^+$ at its N
end, and declares its capacity $k$ (fmol cycles/s) and half-saturation constants $K_\text{NADH}$ and
$K_\text{Q}$ (mM). With [availability](../../GLOSSARY.md#availability) $v \in [0, 1]$ and free
concentrations in mM, one forward cycle converts species exclusively at N ($q = 0$):

$$\text{NADH}^{2-}(N) + \text{Q}(N) + \text{H}^+(N) \rightleftharpoons \text{NAD}^-(N) + \text{QH}_2(N).$$

The [cycle free energy](../../GLOSSARY.md#cycle-free-energy) over $RT$ (with $R$ in J/(mol·K) and
$T$ in K) comes solely from the species registry's standard potentials ($g^\circ$):

$$x = g^\circ + \ln\frac{[\text{NAD}^-]_N [\text{QH}_2]_N}{[\text{NADH}^{2-}]_N [\text{Q}]_N [\text{H}^+]_N}.$$

With standard state $c^\circ = 1$ mM, its reversible saturable prefactor and fluxes (fmol cycles/s)
are

$$S = \left(1 + \frac{K_\text{NADH}}{[\text{NADH}]_N}\right)^{-1}
      \left(1 + \frac{K_\text{Q}}{[\text{Q}]_N}\right)^{-1}, \qquad
  J^+ = k v S, \qquad J^- = J^+ e^x, \qquad J = J^+ - J^- = J^+(1 - e^x).$$

- **Detailed balance and electroneutrality:** $J^+/J^- = e^{-x}$ identically, $J = 0 \iff x = 0$,
  $\partial J/\partial\psi \equiv 0$, and the booked [heat](../../GLOSSARY.md#heat) $-RT\,J\,x \ge 0$.
  Both $J^+$ and $J^-$ stay finite as any non-proton substrate or product ($[\text{NADH}]_N$,
  $[\text{Q}]_N$, $[\text{NAD}]_N$, or $[\text{QH}_2]_N$) vanishes; positive aqueous
  $[\text{H}^+]_N > 0$ is guarded by the monomial positivity and $x \le 80$ domain checks.
- **Domain:** one-sided monomial domain $x \le 80$ with positive free concentrations, admitting
  strongly exergonic redox states ($x \ll -80$) without refusal.
- **Step rules and closures:** declares the population's own material rate and base forms reading
  `cells.binding.rapid_binding@1`, keeping buffered proton rows exact in the
  [inventory](../../GLOSSARY.md#inventory).
- **Left out:** proton-pumping electron transport and enzyme-specific ping-pong flavin kinetics.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** general reversible non-proton-pumping type-II NADH:quinone oxidoreductase stoichiometry in Frame B with local detailed balance and saturable substrate kinetics
- **Place:** docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.2; local detailed balance as in Seifert (2012) §9.4.5
- **Licence of the numbers:** no biochemical number is taken: K_NADH_mM, K_Q_mM and capacity are declared by the population, and all standard potentials come from species_registry
- **Departures:** the two-substrate Michaelis-Menten prefactor is a synthetic detailed-balance form, not a measured ping-pong kinetic mechanism; strictly non-electrogenic (q = 0); proton-pumping NADH dehydrogenases are separate laws
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

- **Frame-B stoichiometry and synthetic kinetics (`Der`):** derived in [the stoichiometric
  bioenergetic cycles design](../../../STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md) (§2.2) with no
  biochemical constants embedded in the law.
- **Local detailed balance (`relayed`):** Seifert (2012) §9.4.5, relayed from the rotary-step law's
  reading, setting $J^+/J^- = e^{-x}$ while leaving the two-substrate Michaelis-Menten prefactor
  as a synthetic form.

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_four_bioenergetic_cycle_laws_meet_thermodynamics_and_each_plant_misses`.

<!-- /generated -->

Checked against an independent 60-digit decimal reference across forward oxidation ($x < 0$), exact
thermodynamic equilibrium ($x = 0$, $J = 0$), and reverse reduction ($x > 0$) states for fluxes,
local detailed balance, zero voltage slope, concentration slopes, and dissipated heat. Planted
errors verify detection of corrupted prefactors and missing standard potentials, and a composed
bioenergetic world verifies [ledger](../../GLOSSARY.md#ledger) and moiety closure plus step-halving
convergence.

## Status

<!-- generated: status -->

Not stated: no record states a level for this piece.

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/nadh_quinone_oxidoreductase_nonpumping.py`](../../../../src/cells/laws/cycles/nadh_quinone_oxidoreductase_nonpumping.py) (`cells.laws.cycles.nadh_quinone_oxidoreductase_nonpumping`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`.

<!-- /generated -->
