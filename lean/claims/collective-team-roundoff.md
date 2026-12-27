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
- [CellsProofs.Chemistry.QuadFold.lost_unit](../CellsProofs/Chemistry/QuadFold.lean#L217)

Proof sources [Imported Mathlib triangle inequality abs_add_le via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Group/Unbundled/Abs.lean#L119) · [Local nearest-word assumptions on an integer grid](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Chemistry/GardCache.lean#L27) · [Local four-word truncation and tail accounting](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Chemistry/QuadFold.lean#L93) · [Imported Mathlib absolute value of a quotient, abs_div](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Field/Basic.lean#L650) · [Local logit cutoff proof and exact rounding examples](https://github.com/Eidosoma/Cells/blob/173799b02f3388ee508ab690e5de9dea43b6b400/lean/CellsProofs/Chemistry/QuadFold.lean#L130)

Uses [Signed contributions to a receptor team score](collective-team-score.md)

## Numerical comparison

**Checked.** On D575 both CPU paths matched bit for bit at widths 16 and 17, each returning 24 exact pairs and flagging 96 losses. All 24 offset rates and all 24 cutoff decisions passed, including 12 refusals in the cutoff tests. Both signed grids preserved the unit in all 120 orders per width and backend. This check begins with formed terms. The separate input comparison records four discrepancies in reconstructing node amounts.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Quad reduction](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L5980) · [Collapse to a pair](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6004) · [Validity of the pair](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6055) · [Product error](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6225) · [Outward sum](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6301) · [Gain](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6385) · [Divisor](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6436) · [Team evaluation](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6522) · [Weighted product](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6593) · [Routed rates](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L7148) · [Applied half-step](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L8317) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/tests/unit/test_species_reactions_halfstep.py#L60) · [Four-word bound](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/QuadFold.lean) · [Signed contributions](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Symmetric pair extent](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-sensor)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Checked pair](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6055) · [Weighted activity](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6494) · [Collective score](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L6522) · [Reaction rates](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L7148) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-sensor)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Quad reduction](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5295) · [Collapse to a pair](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5319) · [Validity of the pair](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5370) · [Product error](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5540) · [Outward sum](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5616) · [Gain](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5700) · [Divisor](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5751) · [Team evaluation](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5837) · [Weighted product](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5908) · [Routed rates](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L6463) · [Applied half-step](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L7253) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/tests/unit/test_species_reactions_halfstep.py#L60) · [Four-word bound](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/QuadFold.lean) · [Signed contributions](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Symmetric pair extent](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/PROGRESS.md#d569-quad-replay)

[Tested engine 5eb96b0bfe25](https://github.com/Eidosoma/Cells/commit/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de) · [Evidence checkpoint 3b247127a488](https://github.com/Eidosoma/Cells/commit/3b247127a48853843466abcd562b00827dbecbd2)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Checked pair](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5370) · [Weighted activity](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5809) · [Collective score](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L5837) · [Reaction rates](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L6463) · [Scan threshold](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/numerics/species_sums.py#L39) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/validation/tissue/species_reactions_fixtures.py#L123) · [Model binding](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/tests/unit/test_species_reactions_halfstep.py#L60) · [Signed and weighted reductions](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/CollectiveActivity.lean) · [Grid arithmetic](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/CellsProofs/Chemistry/GardCache.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/checks/collective_activity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3b247127a48853843466abcd562b00827dbecbd2/lean/PROGRESS.md#d569-quad-replay)

[Tested engine 5eb96b0bfe25](https://github.com/Eidosoma/Cells/commit/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de) · [Evidence checkpoint 3b247127a488](https://github.com/Eidosoma/Cells/commit/3b247127a48853843466abcd562b00827dbecbd2)

## Biological evidence

**Open.** Numerical precision is an implementation property. Receptor abundance and response measurements can constrain the underlying model separately.

**Unit** dimensionless logit and fmol/s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
