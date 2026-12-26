<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Error after reducing a four-word receptor score

The four retained words differ from the exact sum by at most the total magnitude discarded in the fold. Two further rounding errors enter when the last three words are combined into one. A subsequent offset can reveal a lost unit even when the fold discarded nothing. An upper bound propagated through division and gain protects a logit cutoff if the final arithmetic is also covered. Rounding the bound to nearest can hide an excess smaller than half the local spacing.

## Assumptions

- Each addition returns a rounded high word and an exact residual. The proof assumes no overflow or loss of subnormal residuals. It starts from the already formed terms.
- The discarded magnitudes are accumulated exactly or rounded outward. A gain multiplies the error bound by its magnitude. Further arithmetic needs its own rounding budget.
- For the explicit lost-unit example, words are on a common binary grid with a nearest 53-bit significand.
- The scale is positive. For the two cutoff examples the local grid has spacing 2⁻⁹⁶ around the exact binary64 value of 10⁻¹³. The proof models nearest rounding on this grid, without assuming a tie rule.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.QuadFold.sweep_sum](../CellsProofs/Chemistry/QuadFold.lean#L27)
- [CellsProofs.Chemistry.QuadFold.sweep_length](../CellsProofs/Chemistry/QuadFold.lean#L34)
- [CellsProofs.Chemistry.QuadFold.compact_spec](../CellsProofs/Chemistry/QuadFold.lean#L49)
- [CellsProofs.Chemistry.QuadFold.renorm](../CellsProofs/Chemistry/QuadFold.lean#L77)
- [CellsProofs.Chemistry.QuadFold.fold_bound](../CellsProofs/Chemistry/QuadFold.lean#L94)
- [CellsProofs.Chemistry.QuadFold.pair_bound](../CellsProofs/Chemistry/QuadFold.lean#L115)
- [CellsProofs.Chemistry.QuadFold.propagate](../CellsProofs/Chemistry/QuadFold.lean#L123)
- [CellsProofs.Chemistry.QuadFold.budget_sound](../CellsProofs/Chemistry/QuadFold.lean#L130)
- [CellsProofs.Chemistry.QuadFold.nearest_hides_excess](../CellsProofs/Chemistry/QuadFold.lean#L143)
- [CellsProofs.Chemistry.QuadFold.budget_witnesses](../CellsProofs/Chemistry/QuadFold.lean#L162)
- [CellsProofs.Chemistry.QuadFold.lost_unit](../CellsProofs/Chemistry/QuadFold.lean#L175)

Proof sources [Imported Mathlib triangle inequality abs_add_le via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Group/Unbundled/Abs.lean#L119) · [Local nearest-word assumptions on an integer grid](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Chemistry/GardCache.lean#L27) · [Local four-word truncation and tail accounting](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Chemistry/QuadFold.lean#L93) · [Imported Mathlib absolute value of a quotient, abs_div](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Field/Basic.lean#L650) · [Local logit cutoff proof and exact rounding examples](https://github.com/Eidosoma/Cells/blob/173799b02f3388ee508ab690e5de9dea43b6b400/lean/CellsProofs/Chemistry/QuadFold.lean#L130)

Uses [Signed contributions to a receptor team score](collective-team-score.md)

## Numerical comparison

**Open.** Use checks/quad_fold.py with the four-word reducer. Its --offsets check requires the parsed reaction to return sigmoid(1)/5 fmol/s after cancellation, or explicitly reject an unsafe intermediate. The smaller control must return the rate. The --budget check uses exact fractions to judge gain 9 and divisor 7 at the cutoff and its neighbors. Exact power-of-two controls at and below the cutoff must be accepted.

## Biological evidence

**Open.** Numerical precision is an implementation property. Receptor abundance and response measurements can constrain the underlying model separately.

**Unit** dimensionless logit and fmol/s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
