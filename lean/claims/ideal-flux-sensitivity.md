<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Instantaneous ideal flux slope at equilibrium

For forward and reverse logs F and R with common scale s, the signed net rate and both branches equal s(exp F − exp R). At equilibrium its differential is s exp F (dF − dR). For unit stoichiometry and zero bias the slope in the first activity is the scale, including at equal activities.

## Assumptions

- Logs and reverse bias are dimensionless. The common scale is in fmol/s and positive for an active reaction. The real-valued inputs may vary along a differentiable path.
- For A ⇌ B, take positive activities a and b, F = log a and R = log b + δ. Vary δ independently of b. The unit-scale control holds b = 1 and δ = 0. The four-input comparison varies a, b, δ and s, using log activities where required by the function.
- The factor calculation assigns finite tangents separately to the sign and magnitude at zero. It does not assume either factor is differentiable there. The numerical comparison concerns the instantaneous rate before integration.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.IdealReactionLimits.unit_flux_slope](../CellsProofs/Chemistry/IdealReactionLimits.lean#L24)
- [CellsProofs.Chemistry.IdealFluxDerivative.forward_eq](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L26)
- [CellsProofs.Chemistry.IdealFluxDerivative.reverse_eq](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L33)
- [CellsProofs.Chemistry.IdealFluxDerivative.signed_eq](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L41)
- [CellsProofs.Chemistry.IdealFluxDerivative.signed_tangent](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L56)
- [CellsProofs.Chemistry.IdealFluxDerivative.tie_tangent](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L64)
- [CellsProofs.Chemistry.IdealFluxDerivative.factor_tangent_at_zero](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L77)
- [CellsProofs.Chemistry.IdealFluxDerivative.active_tie](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L83)
- [CellsProofs.Chemistry.IdealFluxDerivative.activity_tangent](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L89)
- [CellsProofs.Chemistry.IdealFluxDerivative.equilibrium_columns](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L103)
- [CellsProofs.Chemistry.IdealFluxDerivative.log_columns](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L112)
- [CellsProofs.Chemistry.IdealFluxDerivative.biased_control](../CellsProofs/Chemistry/IdealFluxDerivative.lean#L126)

Direct proof subject `cells.species_reaction.ideal_detailed_balance_mass_action@1`

Proof sources [Mathlib exponential of a logarithm, specialized at positive activities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Mathlib derivative of the identity, specialized locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Basic.lean#L614) · [Local proof of the signed rate identity and derivatives in both input conventions](https://github.com/Eidosoma/Cells/blob/45d8b82ff89f55eec065dfd6866f0a01ad9f27c4/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean#L41) · [Imported Mathlib Real.sign at and around zero](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Sign.lean#L31) · [Imported Mathlib HasDerivAt.exp for both log inputs](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Imported Mathlib HasDerivAt.mul for the varying scale](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L200)

## Numerical comparison

**Checked.** [D597](../PROGRESS.md#d597-mixed) passed the nine slope checks and 36 four-input derivative checks with the existing tolerances. The [mixed derivative comparison](ideal-flux-curvature.md#numerical-comparison) tests a separate second-order condition.

[D589](../PROGRESS.md#d589-derivatives) repeated all 9 unit-scale and 36 four-input checks. The largest absolute gradient error was 6.94 × 10⁻¹⁷ in either differentiation mode. The 144 centered differences agreed within 5.83 × 10⁻¹¹.

[D580, compiled CPU JAX](../PROGRESS.md#d580-flux) matched all nine unit-scale slopes and all 36 four-input cases. Both standalone functions and the passive operator reproduced the equilibrium derivative. Forward and reverse differentiation agreed with the analytic gradients within 7 × 10⁻¹⁷, and all 144 centered differences agreed within 5.83 × 10⁻¹¹.

[D577 CPU](../PROGRESS.md#d577-flux) matched 7/9 unit-scale slopes and 28/36 four-input rows. Forward and reverse differentiation of both standalone functions gave zero gradients at all four equilibria. The passive operator, all off-equilibrium rows and all 144 centered differences passed. On D512 and D513 both standalone mass-action helpers give a compiled derivative of zero at equilibrium while the passive operator gives one. All values and both off-equilibrium slopes pass. Centered differences give one within 10⁻⁹ in all nine cases.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L38-L118) · [Dense activities](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L135) · [Entry logs](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L149) · [Passive operator](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L4921) · [Three-stage half-step](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L5357) · [Species fixture](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/validation/tissue/species_reactions_fixtures.py#L50) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Derivative at reversal](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Half-step heat control](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d597-mixed)

[Tested engine 0e0912284c8d](https://github.com/Eidosoma/Cells/commit/0e0912284c8d66ecde5ae1b2961ffb2688779d7d) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L38-L102) · [Dense activities](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L118) · [Entry logs](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L132) · [Passive operator](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L4855) · [Three-stage half-step](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L5291) · [Species fixture](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/validation/tissue/species_reactions_fixtures.py#L50) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Derivative at reversal](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Half-step heat control](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/PROGRESS.md#d589-derivatives)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint d95b0226168a](https://github.com/Eidosoma/Cells/commit/d95b0226168aee78f73514e8b53a79ceb3c238ed)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/laws/reactions/mass_action.py#L38) · [Dense activities](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/laws/reactions/mass_action.py#L110) · [Entry logs](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/laws/reactions/mass_action.py#L124) · [Passive operator](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L4438) · [Three-stage half-step](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L4874) · [Species fixture](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/validation/tissue/species_reactions_fixtures.py#L50) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Derivative at reversal](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Half-step heat control](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/PROGRESS.md#d580-flux)

[Tested engine b0607255524d](https://github.com/Eidosoma/Cells/commit/b0607255524db8cc1eebab439e24ccd5964debba) · [Evidence checkpoint 6e9a8ae77313](https://github.com/Eidosoma/Cells/commit/6e9a8ae773136a6ec30895ac61d26ecbdb78e671)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Standalone signed flux](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/laws/reactions/mass_action.py#L8) · [Dense activities](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/laws/reactions/mass_action.py#L19) · [Entry logs](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/laws/reactions/mass_action.py#L33) · [Operator comparison](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/operators/species_reactions.py#L4438) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/a62e6e2011b94c953e62e0c1b81f6efb6e470b54/lean/CellsProofs/Chemistry/IdealReactionLimits.lean) · [Derivative at reversal](https://github.com/Eidosoma/Cells/blob/a62e6e2011b94c953e62e0c1b81f6efb6e470b54/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Half-step heat control](https://github.com/Eidosoma/Cells/blob/a62e6e2011b94c953e62e0c1b81f6efb6e470b54/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/a62e6e2011b94c953e62e0c1b81f6efb6e470b54/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/a62e6e2011b94c953e62e0c1b81f6efb6e470b54/lean/PROGRESS.md#d577-flux)

[Tested engine 27b06af1d3a1](https://github.com/Eidosoma/Cells/commit/27b06af1d3a1de72676627854c20a89ebbd14e42) · [Evidence checkpoint a62e6e2011b9](https://github.com/Eidosoma/Cells/commit/a62e6e2011b94c953e62e0c1b81f6efb6e470b54)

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
