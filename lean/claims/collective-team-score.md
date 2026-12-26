<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Signed contributions to a receptor team score

Permuting exact contributions preserves the logistic response. For terms on a common binary grid, the engine’s two-word sum is exact if the absolute tick budget stays below 2¹⁰⁶. The input products contribute their own rounding errors. A lost product residual can change the scaled score by a full unit before the sum starts. For a single team at positive scale, omitting a multiplicative contribution preserves its logistic response exactly when one factor is zero.

## Assumptions

- Each formed term fits a 53-bit word shifted by a nonnegative power of two in common tick units. The budget counts the absolute initial score and the sum of absolute input ticks.
- Assume nearest rounding and error-free TwoSum with finite intermediates and preserved low words. Products, scaling, exponent range and final conversion to one word are separate.
- The order check permutes weights among equal-concentration sensors. The separate product check holds the order fixed and uses unequal concentrations.
- The product example uses nearest rounding on a binary grid in units of 2⁻⁵⁴. The four-word bound adds the absolute product errors to the discarded magnitudes, assuming error-free residuals during summation.
- For the half-step reference, A and B start at 1 and 0.5 mM, each saturation scale is 1 mM and sensors stay fixed. The conserved concentration sum keeps the denominator at 2.5. The volume is 1 pL except in the paired 2 pL quotient controls.
- The masking identity uses gain × site × (d / scale) + offset in real arithmetic, with positive scale and d the weighted input less the setpoint in numerator units. The numerical inputs include both true zeros and subnormal values.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.CollectiveActivity.signed_add](../CellsProofs/Chemistry/CollectiveActivity.lean#L30)
- [CellsProofs.Chemistry.CollectiveActivity.signed_fold](../CellsProofs/Chemistry/CollectiveActivity.lean#L46)
- [CellsProofs.Chemistry.CollectiveActivity.relabel](../CellsProofs/Chemistry/CollectiveActivity.lean#L66)
- [CellsProofs.Chemistry.QuadFold.product_bound](../CellsProofs/Chemistry/QuadFold.lean#L173)
- [CellsProofs.Chemistry.QuadFold.product_gap](../CellsProofs/Chemistry/QuadFold.lean#L192)
- [CellsProofs.Chemistry.CollectiveActivity.mask_iff](../CellsProofs/Chemistry/CollectiveActivity.lean#L112)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Local signed extension of the imported GARD high-word bound](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/lean/CellsProofs/Chemistry/GardCache.lean#L56) · [Imported Mathlib List.Perm.sum_eq from the additive form of prod_eq](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Imported Mathlib bound Multiset.abs_sum_le_sum_abs](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Multiset.lean#L175) · [Local proof of product loss before summation](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/CellsProofs/Chemistry/QuadFold.lean#L173) · [Local linear_pair_extent applied to the constant denominator](https://github.com/Eidosoma/Cells/blob/756ca7465922b73c6da168c95484ec1a0430069e/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean#L131) · [Imported Mathlib Real.exp_eq_exp to distinguish responses](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L315) · [Local criterion for ignoring a single team contribution](https://github.com/Eidosoma/Cells/blob/2edab9fa8ed685e5c7881e0ee06945b0a707d820/lean/CellsProofs/Chemistry/CollectiveActivity.lean#L112)

## Numerical comparison

**Failed.** D566 returned 22 of 28 expected coefficient and sensor results. Compiled CPU JAX accepted three incorrect 5 ms transfers and marked three other rates valid before refusing the steps. NumPy matched all 14 cases. D566 reproduced all eight accepted product discrepancies from D565. The order test passed all 120 permutations per width inside the bound and lost the unit term in 48 outside it on both backends.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Site coefficient mask](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L5240) · [Team gain mask](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L5368) · [Amounts and concentrations](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L5396) · [Weighted sensor products](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L5228) · [Routed rates](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L5637) · [Stage validity](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L5987) · [Third-order extent](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L6172) · [Applied half-step](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/src/cells/operators/species_reactions.py#L6427) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/a2995a3aea7575b0cf4f46744542266241f97d3d/tests/unit/test_species_reactions_halfstep.py#L60) · [Single-team masking criterion](https://github.com/Eidosoma/Cells/blob/4e6278845772f141dd5dfbcaee302c18b6e31e92/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Symmetric pair extent](https://github.com/Eidosoma/Cells/blob/4e6278845772f141dd5dfbcaee302c18b6e31e92/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/4e6278845772f141dd5dfbcaee302c18b6e31e92/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4e6278845772f141dd5dfbcaee302c18b6e31e92/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4e6278845772f141dd5dfbcaee302c18b6e31e92/lean/PROGRESS.md#d566-coefficients)

[Tested engine a2995a3aea75](https://github.com/Eidosoma/Cells/commit/a2995a3aea7575b0cf4f46744542266241f97d3d) · [Evidence checkpoint 4e6278845772](https://github.com/Eidosoma/Cells/commit/4e6278845772f141dd5dfbcaee302c18b6e31e92)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Weighted sensor products](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L5228) · [Routed rates](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L5637) · [Stage validity](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L5987) · [Third-order extent](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L6172) · [Applied half-step](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L6427) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/tests/unit/test_species_reactions_halfstep.py#L60) · [Product loss and integer-grid example](https://github.com/Eidosoma/Cells/blob/3c3b8bb36649f16947625ae513206c5bb89ef53c/lean/CellsProofs/Chemistry/QuadFold.lean) · [Common binary grid](https://github.com/Eidosoma/Cells/blob/3c3b8bb36649f16947625ae513206c5bb89ef53c/lean/CellsProofs/Chemistry/GardCache.lean) · [Symmetric pair extent](https://github.com/Eidosoma/Cells/blob/3c3b8bb36649f16947625ae513206c5bb89ef53c/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/3c3b8bb36649f16947625ae513206c5bb89ef53c/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c3b8bb36649f16947625ae513206c5bb89ef53c/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c3b8bb36649f16947625ae513206c5bb89ef53c/lean/PROGRESS.md#d565-receptor-products)

[Tested engine 82d141693434](https://github.com/Eidosoma/Cells/commit/82d141693434a208be39273eb34a86a894e35097) · [Evidence checkpoint 3c3b8bb36649](https://github.com/Eidosoma/Cells/commit/3c3b8bb36649f16947625ae513206c5bb89ef53c)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed two-word update](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5097) · [Scan or unrolled fold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5113) · [Weighted log activity](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5152) · [Team score](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5177) · [Complete reaction rates](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5637) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-modifiers)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

## Biological evidence

**Open.** Measure the signed input contributions and the combined team response under compensating perturbations. The binary precision limit itself is numerical.

**Unit** fractional receptor activity

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
