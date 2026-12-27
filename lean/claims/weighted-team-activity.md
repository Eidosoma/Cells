<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Weighted activity of receptor teams

With positive team activities and a nonzero row of nonnegative weights, the shifted logarithmic reduction equals the log of the weighted activity. Active and inactive sums together recover the row weight.

## Assumptions

- The pivot can be any contributing channel’s log term. Taking the largest bounds every exponential by one. A zero weight contributes nothing.
- Only abundance rows normalized to one give complementary probabilities. Custom weights may have a different sum. The component activities may already include coupling.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.CollectiveActivity.pivot](../CellsProofs/Chemistry/CollectiveActivity.lean#L76)
- [CellsProofs.Chemistry.CollectiveActivity.weighted_log](../CellsProofs/Chemistry/CollectiveActivity.lean#L86)
- [CellsProofs.Chemistry.CollectiveActivity.complementary](../CellsProofs/Chemistry/CollectiveActivity.lean#L104)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Imported Mathlib Real.exp_log, specialized to positive weights and activities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Imported Mathlib Real.log_div for pivot cancellation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

## Numerical comparison

**Checked.** D575 repeated the 25 logarithm checks on NumPy and compiled CPU JAX. Maximum absolute error against the 80-digit reference was below 4.45 × 10⁻¹⁶ on each backend. A separate relative check resolved the positive 1.11 × 10⁻¹⁶ result. These are comparisons given the component inputs.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Checked pair](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6055) · [Weighted activity](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6494) · [Collective score](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6522) · [Reaction rates](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L7148) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-sensor)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Checked pair](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5370) · [Weighted activity](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5809) · [Collective score](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5837) · [Reaction rates](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L6463) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/PROGRESS.md#d569-quad-replay)

[Tested engine 5eb96b0bfe25](https://github.com/Eidosoma/Cells/commit/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de) · [Evidence checkpoint 3b247127a488](https://github.com/Eidosoma/Cells/commit/3b247127a48853843466abcd562b00827dbecbd2)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed two-word update](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5097) · [Scan or unrolled fold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5113) · [Weighted log activity](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5152) · [Team score](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5177) · [Complete reaction rates](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5637) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-modifiers)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

## Biological evidence

**Open.** Measure each component activity in the same mixture, its weight and the pooled kinase response.

- [An abundance-weighted sum of measured team activities predicts the pooled signal in a mixed receptor preparation.](../WET_LAB_EVIDENCE.md#pair-mixed-receptor-activity) · Comparison unresolved

The aspartate residual in mixed Tar/Tsr complexes was 0.15 ± 0.02, below the 0.333 expected from uncoupled switching by receptor fraction. The general weighted rule needs the component activities in the mixed preparation.

**Unit** fractional kinase activity or normalized FRET response

### li2014_tar_tsr_kinase@1

Nanodiscs with 66.7% Tar and 33.3% Tsr. A Hill fit to normalized kinase activity left 0.15 ± 0.02 at saturating aspartate. Fig. 3A and Table 1. [Li and Hazelbauer (2014)](https://doi.org/10.1073/pnas.1415184111)

- **Evidence role** descriptive

The reported spread belongs to the fitted residual. Most points represent three or four independent experiments. The highest ligand concentrations involved cross-receptor adjustments.

An uncoupled model in which the full Tsr contribution survives predicts 0.333. This narrower hypothesis is challenged. The fitted plateau cannot independently identify both contributions. [Dataset manifest](../checks/data/receptor_modification.json) · [Comparison verdict](../PROGRESS.md#d564-receptors)

### neumann2010_opposed_ligands@1

In intact cells, adding 50 nM galactose while removing 8 µM MeAsp gave nearly zero net FRET response. Fig. 6B and Results. [Neumann et al. (2010)](https://doi.org/10.1038/emboj.2010.224)

- **Evidence role** descriptive

Approximate cancellation reported at doses selected for similar response strengths. No quantitative zero bound was used.

A whole-cell response after adaptation cannot supply the separate activities in the mixed Nanodiscs. [Dataset manifest](../checks/data/receptor_modification.json) · [Comparison verdict](../PROGRESS.md#d564-receptors)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
