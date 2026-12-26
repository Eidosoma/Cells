<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Signed contributions to a receptor team score

Permuting exact contributions preserves the logistic response. For terms on a common binary grid, the engine’s two-word sum is exact if the absolute tick budget stays below 2¹⁰⁶.

## Assumptions

- Each formed term fits a 53-bit word shifted by a nonnegative power of two in common tick units. The budget counts the absolute initial score and the sum of absolute input ticks.
- Assume nearest rounding and error-free TwoSum with finite intermediates and preserved low words. Products, scaling, exponent range and final conversion to one word are separate.
- The permutation statement concerns contributions at the given state. The comparison changes the assignment to equal-concentration sensor slots and keeps the dictionary order fixed.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.CollectiveActivity.signed_add](../CellsProofs/Chemistry/CollectiveActivity.lean#L30)
- [CellsProofs.Chemistry.CollectiveActivity.signed_fold](../CellsProofs/Chemistry/CollectiveActivity.lean#L46)
- [CellsProofs.Chemistry.CollectiveActivity.relabel](../CellsProofs/Chemistry/CollectiveActivity.lean#L66)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Local signed extension of the imported GARD high-word bound](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/lean/CellsProofs/Chemistry/GardCache.lean#L56) · [Imported Mathlib List.Perm.sum_eq from the additive form of prod_eq](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242)

## Numerical comparison

**Failed.** All 120 orders passed at widths 5, 16 and 17 on both backends inside the bound. In the wider accepted stress case, 48 orders at each width lost the unit term. The parsed route gave 0.1000 instead of 0.14621172 fmol/s. Adjacent cancelling terms restored the rate. NumPy and compiled CPU JAX agreed on the failure.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed two-word update](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5097) · [Scan or unrolled fold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5113) · [Weighted log activity](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5152) · [Team score](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5177) · [Complete reaction rates](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5637) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-modifiers)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

## Biological evidence

**Open.** Measure the signed input contributions and the combined team response under compensating perturbations. The binary precision limit itself is numerical.

**Unit** fractional receptor activity

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
