<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A saturable passive reaction keeps its Haldane equilibrium and flux direction

With a positive rate prefactor, both denominators and positive allosteric factors preserve the zero at zero affinity and give forward flux at negative forward free energy. The complete one-way turnovers have ratio exp(−ΔG/RT), and instantaneous dissipation is nonnegative.

## Assumptions

- Use positive concentrations, saturation constants, effective catalyst and route multiplier, and one common concentration standard. Disabled routes have zero flux even away from equilibrium.
- The permitted positive integer share is 1 through 8. Each positive Hill factor has a basal fraction from zero up to one, exclusive. The denominator products are at least one.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.SaturableReaction.denominator_pos](../CellsProofs/Chemistry/SaturableReaction.lean#L21)
- [CellsProofs.Chemistry.SaturableReaction.saturation_product](../CellsProofs/Chemistry/SaturableReaction.lean#L27)
- [CellsProofs.Chemistry.SaturableReaction.basal_pos](../CellsProofs/Chemistry/SaturableReaction.lean#L32)
- [CellsProofs.Chemistry.SaturableReaction.haldane](../CellsProofs/Chemistry/SaturableReaction.lean#L36)
- [CellsProofs.Chemistry.SaturableReaction.direction](../CellsProofs/Chemistry/SaturableReaction.lean#L50)
- [CellsProofs.Chemistry.SaturableReaction.stall_quotient](../CellsProofs/Chemistry/SaturableReaction.lean#L56)
- [CellsProofs.Chemistry.SaturableReaction.dissipation](../CellsProofs/Chemistry/SaturableReaction.lean#L61)
- [CellsProofs.Chemistry.SaturableReaction.gross_fluxes](../CellsProofs/Chemistry/SaturableReaction.lean#L68)
- [CellsProofs.Chemistry.SaturableReaction.equilibrium_derivative](../CellsProofs/Chemistry/SaturableReaction.lean#L82)

Direct proof subject `cells.species_reaction.reversible_saturable_detailed_balance@1`, `cells.operator.local_species_reactions@1`

Proof sources [Imported Mathlib derivative of a real exponential](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Imported Cells finite geometric sum for complete turnovers](../CellsProofs/Chemistry/MitochondrialStall.lean) · [Modular rate laws in Liebermeister et al., mathematical context for the locally proved denominators](https://doi.org/10.1093/bioinformatics/btq141)

Uses [Passive equilibrium constants multiply to one around a closed reaction cycle](passive-reaction-cycles.md)

## Numerical comparison

**Checked.** After D499, all 768 active and 128 disabled observations passed. NumPy and compiled CPU JAX matched the signed and one-way rates at both capacities for B = 3.96, 4.00 and 4.04 mM. At 10³⁰⁸ mM/s the previous +∞, NaN and −∞ became finite forward flux, exact zero and finite reverse flux. The equilibrium derivative test passed for shares 1 through 8.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Signed net from the complete turnovers](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2867) · [Step-scaled spectral bound](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3031) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3324) · [Net rate and equilibrium derivative controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L816) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L1466) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Step-scaled rate over stock](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2963) · [Compiled stage admission](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3060) · [Signed extent and stage heat](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3144) · [One-way amounts](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3517) · [Composite runner](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/execution/runner.py#L469) · [Host overflow controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L1007) · [Compiled regression controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_composition.py#L1223) · [Reaction layout fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Equilibrium bound and signed extent](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Rate and layout helpers](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Rate cases](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction_range.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Compiled reversible rate and complete turnovers](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2724) · [Sparse equilibrium bound and stage admission](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2885) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L3110) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/tests/unit/test_species_reactions_halfstep.py#L1466) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr89-saturable-kinetics)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** Separately assayed equilibrium quotient compared with the quotient inferred from directional kinetics. A modifier experiment measures speed and the eventual plateau.

- [Rabbit-muscle phosphoglucose isomerase approaches the same equilibrium from either reaction direction at 30 °C.](../WET_LAB_EVIDENCE.md#pair-saturable-pgi-haldane-equilibrium) · Supported by both studies
- [Added phosphate increases two-hour conversion of sodium fumarate in the two tested preparations.](../WET_LAB_EVIDENCE.md#pair-fumarase-phosphate-two-hour-conversion) · Supported by both studies
- [Phosphate increases fumarase conversion while preserving the apparent equilibrium quotient under matched solution conditions.](../WET_LAB_EVIDENCE.md#pair-fumarase-phosphate-rate-and-equilibrium) · Comparison unresolved

Two independent studies measured rabbit-muscle phosphoglucose isomerase equilibrium from both directions. The kinetic Haldane estimates have different residuals. Two other laboratories observed greater two-hour fumarase conversion with added phosphate. One also measured the plateau under both phosphate conditions.

**Unit** dimensionless equilibrium quotient

### kahana1960_pgi_recovery

Rabbit-muscle phosphoglucose isomerase at 30 °C, pH 8. Table I for directional kinetics, Table II B for equilibrium and Fig. 3 for approaches from either side. [Kahana et al. (1960)](https://doi.org/10.1016/S0021-9258(18)64594-6)

- **Evidence role** held out from fitting
- **Fit** Separate forward and reverse initial-rate fits
- **Evaluation** Separately assayed equilibrium concentration ratio at 30 °C
- **Observed** 0.2976190476190476 dimensionless equilibrium quotient
- **Predicted** 0.4035502958579882 dimensionless equilibrium quotient

Kinetic and equilibrium assays used different additives. The tabulated quotient has no propagated uncertainty for this comparison.

The separately measured forward and reverse rate constants imply a larger equilibrium ratio than the direct assay. The plotted Fig. 3 curves use an assumed equilibrium and supply no additional observations. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-saturable-kinetics)

### dyson1968_pgi_equilibrium

Independently purified rabbit-muscle phosphoglucose isomerase at 30 °C, pH 8.5, ionic strength 0.12. Table I for the kinetic and equilibrium estimates, Fig. 13 for the endpoint measurements. [Dyson and Noltmann (1968)](https://doi.org/10.1016/S0021-9258(18)93559-3)

- **Evidence role** held out from fitting
- **Fit** Separate forward and reverse initial-rate fits
- **Evaluation** Separately assayed equilibrium concentration ratio at 30 °C
- **Observed** 0.3 dimensionless equilibrium quotient
- **Predicted** 0.3171804522972595 dimensionless equilibrium quotient

The paper gives uncertainties on the kinetic parameters. Their joint covariance and a matched error interval for the residual are unavailable.

The kinetic Haldane quotient is 0.317, close to the directly measured 0.300. The assay was independent of the fit. This retrospective comparison has no preregistered tolerance. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-saturable-kinetics)

### kitahara1960_phosphate_fumarase

Fumarase preparation at pH 5.8 and 30 °C. Fig. 3 and Table 3, sodium fumarate arms with 0 and 47.6 mM phosphate. [Kitahara, Fukui and Misawa (1960)](https://doi.org/10.2323/jgam.6.108)

- **Evidence role** descriptive

Graph readings have roughly ±3 percentage points of reading precision. Sample counts and endpoint error bars are unavailable.

At two hours about 40% versus 63% of fumarate had reacted. Both plateau malate/fumarate quotients were 4.4 to printed precision. The phosphate arm infers the product from residual fumarate. The rate and endpoint series had different starting substrate loads. This gives one experiment on a modifier and an equilibrium. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-saturable-kinetics)

### clutterbuck1928_muscle_phosphate

Muscle pulp supplied with sodium fumarate, pH 7.2 and 38 °C. Printed table on p. 1197, control and 0.052 M added phosphate. Fig. 1 ends at 90 min. [Clutterbuck (1928)](https://doi.org/10.1042/bj0221193)

- **Evidence role** descriptive

A representative experiment. The table gives no replicate count or error on these paired amounts.

Polarimetry gave 0.34 and 0.78 g malate after 15 min, and 2.02 and 2.94 g after two hours, at 0 and 52 mM added phosphate. Both arms still accumulated product at the last sample. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-fumarase-modifier)

### bock1953_fumarase_ionic_strength

Crystalline pig-heart fumarase, pH 7.3 and 25 °C. NaCl held ionic strength at 0.50 M in the matched endpoint series. Fig. 1 and Eqs. 2–4, phosphate series with and without NaCl adjustment. [Bock and Alberty (1953)](https://doi.org/10.1021/ja01104a043)

- **Evidence role** descriptive

The figure gives no per-point uncertainty or replicate count. Malate was calculated by material balance from UV-assayed terminal fumarate.

The apparent malate/fumarate quotient remained near 4.8 across phosphate levels at fixed ionic strength. It varied where ionic strength changed with phosphate. The fixed-strength endpoint series lacks a matched rate comparison. [Dataset manifest](../checks/data/saturable_reaction.json) · [Comparison verdict](../PROGRESS.md#fr89-fumarase-modifier)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
