<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Positive factors can give a finite reverse rate after compensation

For positive rate and multiplier the reverse turnover is the exponential of their combined logs plus the reverse drive. A drive cancelling the two log factors gives unit turnover.

## Assumptions

- Unit volume, reference concentration and activities in the example. Rate and multiplier are expressed in fixed units. A deliberately disabled route is a separate control.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.IdealReactionLimits.combined_reverse](../CellsProofs/Chemistry/IdealReactionLimits.lean#L12)
- [CellsProofs.Chemistry.IdealReactionLimits.compensated_reverse](../CellsProofs/Chemistry/IdealReactionLimits.lean#L18)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Mathlib Real.exp_log imported for positive factors](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Mathlib Real.exp_add imported for the combined drive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L199)

Uses [Passive equilibrium constants multiply to one around a closed reaction cycle](passive-reaction-cycles.md)

## Numerical comparison

**Checked.** On D512 all six cases pass. Both backends give −1 fmol/s under compensating drive even though the two positive factors multiply to zero in float64. Explicit zeros still disable the route. D508 also disabled the positive case.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Test fixture](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/tests/unit/test_species_reactions_halfstep.py#L60) · [Ideal reaction inputs](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/validation/tissue/species_reactions_fixtures.py#L105) · [Guarded scale product](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1390) · [Explicit switch](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1614) · [Logarithmic fallback](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1515) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/PROGRESS.md#d512-replay)

[Tested engine 8bc40cf37d14](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff) · [Evidence checkpoint d6a07bf7e998](https://github.com/Eidosoma/Cells/commit/d6a07bf7e9980688cfb0db2647d152ee702efd49)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Test fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_species_reactions_halfstep.py#L60) · [Ideal reaction inputs](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/validation/tissue/species_reactions_fixtures.py#L105) · [Product forming the scale](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1416) · [Guard on the rounded scale](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1496) · [Signed flux](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/laws/reactions/mass_action.py#L8) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-ideal-positive-rate)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Forward and reverse turnover with independently measured activities and catalysis

**Unit** fmol/s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
