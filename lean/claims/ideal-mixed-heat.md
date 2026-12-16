<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Passive heat on a mixed node with ideal kinetics

For each enabled passive route, use the endpoint allocation only when the sampled signs agree and the allocation is nonnegative. Otherwise sum the three stage dissipations with SSPRK weights. Summing these guarded contributions over the node gives nonnegative heat. Equal changes in work and heat preserve the ledger residual.

## Assumptions

- Nonnegative temperature, step duration and stage dissipations. The node has both driven and passive reactions.
- The sign test concerns sampled states. It gives no guarantee about reversals between samples or the accuracy of the heat integral.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.IdealReactionLimits.sign_only_failure](../CellsProofs/Chemistry/IdealReactionLimits.lean#L50)
- [CellsProofs.Chemistry.IdealReactionLimits.mixed_node_heat](../CellsProofs/Chemistry/IdealReactionLimits.lean#L55)
- [CellsProofs.Chemistry.IdealReactionLimits.residual_blind](../CellsProofs/Chemistry/IdealReactionLimits.lean#L45)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Imported Cells stage and guarded allocation lemmas](../CellsProofs/Chemistry/SaturableReaction.lean) · [Mathlib finite sum of nonnegative terms, specialized locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L115)

Uses [FR-89 extended reactions use nonnegative stage heat for a negative endpoint share](mixed-reaction-stage-heat.md)

## Numerical comparison

**Checked.** On D512 the first mixed half-step books +1.60112 × 10⁻⁵ pJ on both backends. This is 8.14% of the independently integrated heat. At 256 substeps the shortfall is 0.00375%. D508 booked negative heat on the same coarse step.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`, `cells.operator.isopotential_partition@1`

[Four-species partition world](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/tests/partition_fixtures.py#L192) · [Guarded ideal allocation](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L2083) · [Extended allocation for comparison](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L3688) · [Native reaction half-step](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L2772) · [Full run](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/execution/runner.py#L487) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Mixed-node concentrations and rates](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/PROGRESS.md#d512-replay)

[Tested engine 8bc40cf37d14](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff) · [Evidence checkpoint d6a07bf7e998](https://github.com/Eidosoma/Cells/commit/d6a07bf7e9980688cfb0db2647d152ee702efd49)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`, `cells.operator.isopotential_partition@1`

[Four-species partition world](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/partition_fixtures.py#L192) · [Ideal allocation](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1900) · [Extended allocation for comparison](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L3479) · [Native reaction half-step](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L2568) · [Full run](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/execution/runner.py#L469) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Mixed-node concentrations and rates](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-ideal-mixed-heat)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Passive-route dissipation separated from work by other reactions on the same interval

**Unit** pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
