<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Instantaneous ideal flux slope at equilibrium

For a symmetric reaction with unit scale and positive activities, the derivative of the signed flux with respect to the first activity is one, including at equal activities.

## Assumptions

- The second activity is fixed. The standard bias is zero. The numerical comparison fixes the second activity at one and tests the instantaneous rate before integration.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.IdealReactionLimits.unit_flux_slope](../CellsProofs/Chemistry/IdealReactionLimits.lean#L24)

Direct proof subject `cells.species_reaction.ideal_detailed_balance_mass_action@1`

Proof sources [Mathlib exponential of a logarithm, specialized at positive activities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Mathlib derivative of the identity, specialized locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Basic.lean#L614)

## Numerical comparison

**Failed.** On D512 and D513 both standalone mass-action helpers give a compiled derivative of zero at equilibrium while the passive operator gives one. All values and both off-equilibrium slopes pass. Centered differences give one within 10⁻⁹ in all nine cases.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Standalone signed flux](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/laws/reactions/mass_action.py#L8) · [Dense activities](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/laws/reactions/mass_action.py#L19) · [Entry logs](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/laws/reactions/mass_action.py#L33) · [Operator comparison](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/species_reactions.py#L1544) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/PROGRESS.md#d513-numerical-recheck)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint 2dcceb1611d6](https://github.com/Eidosoma/Cells/commit/2dcceb1611d6a63b8a52aa9b208b2544ac542618)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Standalone signed flux](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/laws/reactions/mass_action.py#L8) · [Dense activities](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/laws/reactions/mass_action.py#L19) · [Entry logs](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/laws/reactions/mass_action.py#L33) · [Operator comparison](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1544) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/PROGRESS.md#d512-flux)

[Tested engine 8bc40cf37d14](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff) · [Evidence checkpoint d6a07bf7e998](https://github.com/Eidosoma/Cells/commit/d6a07bf7e9980688cfb0db2647d152ee702efd49)

## Biological evidence

**Open.** Rate response to a small activity change at fixed product activity

**Unit** unit-scale rate per unit activity

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
