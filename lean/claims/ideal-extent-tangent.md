<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Equilibrium derivative of the ideal reaction extent

At fixed B, the derivative of the three-stage extent with respect to starting A is c(1 − c + 2c²/3), even at A = B.

## Assumptions

- A ⇌ B has equal first-order coefficients k and unit equilibrium ratio. The fixed dimensionless step is c = hk. The tested step uses c = 0.05.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.IdealReactionLimits.extent_slope](../CellsProofs/Chemistry/IdealReactionLimits.lean#L37)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Imported Cells signed extent identity](../CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Mathlib HasDerivAt.mul_const specialized to the step polynomial](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L230)

Uses [A sparse bound on passive reaction relaxation at equilibrium](reaction-equilibrium-spectral-bound.md)

## Numerical comparison

**Checked.** On D512 the compiled half-step extent has derivative 0.04758333333 at all three inputs, including equilibrium where D508 returned zero. The [standalone instantaneous rate check](ideal-flux-sensitivity.md) is separate.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Test fixture](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/tests/unit/test_species_reactions_halfstep.py#L60) · [Ideal reaction inputs](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/validation/tissue/species_reactions_fixtures.py#L105) · [Signed exponential difference](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1544) · [Three-stage extent](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1948) · [Reaction update](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L2772) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/PROGRESS.md#d512-replay)

[Tested engine 8bc40cf37d14](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff) · [Evidence checkpoint d6a07bf7e998](https://github.com/Eidosoma/Cells/commit/d6a07bf7e9980688cfb0db2647d152ee702efd49)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Test fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_species_reactions_halfstep.py#L60) · [Ideal reaction inputs](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/validation/tissue/species_reactions_fixtures.py#L105) · [Signed exponential difference](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/laws/reactions/mass_action.py#L8) · [Three-stage extent](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1798) · [Reaction update](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L2568) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-ideal-extent-tangent)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Sensitivity of net conversion to a small change in the initial reactant pool

**Unit** fmol/fmol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
