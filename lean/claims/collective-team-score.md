<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Signed contributions to a receptor team score

Permuting exact contributions preserves the logistic response. For terms on a common binary grid, the engine’s two-word sum is exact if the absolute tick budget stays below 2¹⁰⁶. The input products contribute their own rounding errors. A lost product residual can change the scaled score by a full unit before the sum starts.

## Assumptions

- Each formed term fits a 53-bit word shifted by a nonnegative power of two in common tick units. The budget counts the absolute initial score and the sum of absolute input ticks.
- Assume nearest rounding and error-free TwoSum with finite intermediates and preserved low words. Products, scaling, exponent range and final conversion to one word are separate.
- The order check permutes weights among equal-concentration sensors. The separate product check holds the order fixed and uses unequal concentrations.
- The product example uses nearest rounding on a binary grid in units of 2⁻⁵⁴. The four-word bound adds the absolute product errors to the discarded magnitudes, assuming error-free residuals during summation.
- For the half-step reference, concentrations start at 1 and 0.5 mM, volume is 1 pL, each saturation scale is 1 mM and the sensors stay fixed. The conserved concentration sum keeps the denominator at 2.5.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.CollectiveActivity.signed_add](../CellsProofs/Chemistry/CollectiveActivity.lean#L30)
- [CellsProofs.Chemistry.CollectiveActivity.signed_fold](../CellsProofs/Chemistry/CollectiveActivity.lean#L46)
- [CellsProofs.Chemistry.CollectiveActivity.relabel](../CellsProofs/Chemistry/CollectiveActivity.lean#L66)
- [CellsProofs.Chemistry.QuadFold.product_bound](../CellsProofs/Chemistry/QuadFold.lean#L173)
- [CellsProofs.Chemistry.QuadFold.product_gap](../CellsProofs/Chemistry/QuadFold.lean#L192)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Local signed extension of the imported GARD high-word bound](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/lean/CellsProofs/Chemistry/GardCache.lean#L56) · [Imported Mathlib List.Perm.sum_eq from the additive form of prod_eq](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Imported Mathlib bound Multiset.abs_sum_le_sum_abs](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Multiset.lean#L175) · [Local proof of product loss before summation](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/CellsProofs/Chemistry/QuadFold.lean#L173) · [Local linear_pair_extent applied to the constant denominator](https://github.com/Eidosoma/Cells/blob/756ca7465922b73c6da168c95484ec1a0430069e/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean#L131)

## Numerical comparison

**Failed.** On D565, 8 of 18 sensor-product cases missed both the reference rate and the amount transferred in an accepted 5 ms step. Both CPU backends lost a unit logit in signed cancellation. Compiled JAX alone lost a subnormal product or weight. In the earlier D564 sum test, all 120 orders passed at widths 5, 16 and 17 within the bound. Outside it, 48 orders per width lost the unit term on each backend.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Weighted sensor products](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L5228) · [Routed rates](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L5637) · [Stage validity](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L5987) · [Third-order extent](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L6172) · [Applied half-step](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/operators/species_reactions.py#L6427) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/tests/unit/test_species_reactions_halfstep.py#L60) · [Product loss and integer-grid example](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/CellsProofs/Chemistry/QuadFold.lean) · [Common binary grid](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/CellsProofs/Chemistry/GardCache.lean) · [Symmetric pair extent](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/PROGRESS.md#d565-receptor-products)

[Tested engine 82d141693434](https://github.com/Eidosoma/Cells/commit/82d141693434a208be39273eb34a86a894e35097) · [Evidence checkpoint 5cb95e042d51](https://github.com/Eidosoma/Cells/commit/5cb95e042d513940c1e7fae924c402ff3847e3eb)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed two-word update](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5097) · [Scan or unrolled fold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5113) · [Weighted log activity](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5152) · [Team score](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5177) · [Complete reaction rates](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/operators/species_reactions.py#L5637) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ced1b14ec501818e0e8f072a952ba85b23cd340/lean/PROGRESS.md#d564-modifiers)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 4ced1b14ec50](https://github.com/Eidosoma/Cells/commit/4ced1b14ec501818e0e8f072a952ba85b23cd340)

## Biological evidence

**Open.** Measure the signed input contributions and the combined team response under compensating perturbations. The binary precision limit itself is numerical.

**Unit** fractional receptor activity

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
