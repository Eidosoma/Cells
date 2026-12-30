<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Curvature of a squared reversible rate at equilibrium

Let J = s(exp F − exp R). At fixed s, the mixed derivatives with respect to F and R are zero in either order for J and −2s² exp(F + R) for J². At F = R, the second derivative of J² along an affine perturbation is 2(s exp F)²(dF − dR)². It vanishes exactly for zero scale or equal log perturbations. A common shift of both logs multiplies J by the exponential of the shift. Its first and second derivatives at zero both equal J. In six near-cancellation examples even exact addition of the two separately stored log partials misses the common-shift derivative by more than 1%.

## Assumptions

- F and R are finite dimensionless log activities including fixed offsets. The common scale s is in fmol/s. The path coordinate is dimensionless.
- The directional formula uses affine changes of F, R and s. The product rule for the square at zero also applies to smooth nonlinear coordinates.
- J² has units (fmol/s)². This is a derivative check, with no heat or dissipation interpretation.
- For the resolution bound only, s = 3 fmol/s. The [three log pairs](../docs/EXAMPLES.md#common-shift-resolution) are used in both orders. Each stored magnitude is binary with at most 53 significant bits and within one local spacing of the real magnitude.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.FluxCurvature.factored_tangent](../CellsProofs/Chemistry/FluxCurvature.lean#L16)
- [CellsProofs.Chemistry.FluxCurvature.common_shift](../CellsProofs/Chemistry/FluxCurvature.lean#L30)
- [CellsProofs.Chemistry.FluxCurvature.common_shift_derivatives](../CellsProofs/Chemistry/FluxCurvature.lean#L36)
- [CellsProofs.Chemistry.FluxCurvature.flux_second](../CellsProofs/Chemistry/FluxCurvature.lean#L50)
- [CellsProofs.Chemistry.FluxCurvature.square_at_zero](../CellsProofs/Chemistry/FluxCurvature.lean#L73)
- [CellsProofs.Chemistry.FluxCurvature.equilibrium_square](../CellsProofs/Chemistry/FluxCurvature.lean#L87)
- [CellsProofs.Chemistry.FluxCurvature.square_null_iff](../CellsProofs/Chemistry/FluxCurvature.lean#L101)
- [CellsProofs.Chemistry.FluxCurvature.square_mixed](../CellsProofs/Chemistry/FluxCurvature.lean#L106)
- [CellsProofs.Chemistry.ShiftResolution.separate](../CellsProofs/Chemistry/ShiftResolution.lean#L32)
- [CellsProofs.Chemistry.ShiftResolution.on_grid](../CellsProofs/Chemistry/ShiftResolution.lean#L46)
- [CellsProofs.Chemistry.ShiftResolution.stored_difference](../CellsProofs/Chemistry/ShiftResolution.lean#L64)
- [CellsProofs.Chemistry.ShiftResolution.swap](../CellsProofs/Chemistry/ShiftResolution.lean#L73)
- [CellsProofs.Chemistry.ShiftResolution.near_zero](../CellsProofs/Chemistry/ShiftResolution.lean#L114)
- [CellsProofs.Chemistry.ShiftResolution.near_twenty](../CellsProofs/Chemistry/ShiftResolution.lean#L132)
- [CellsProofs.Chemistry.ShiftResolution.near_neg_twenty](../CellsProofs/Chemistry/ShiftResolution.lean#L150)
- [CellsProofs.Chemistry.ShiftResolution.separate_rounding](../CellsProofs/Chemistry/ShiftResolution.lean#L198)
- [CellsProofs.Chemistry.FluxCurvature.rate_log_mixed](../CellsProofs/Chemistry/FluxCurvature.lean#L120)
- [CellsProofs.Chemistry.FluxCurvature.square_log_mixed](../CellsProofs/Chemistry/FluxCurvature.lean#L131)

Direct proof subject `cells.species_reaction.ideal_detailed_balance_mass_action@1`

Proof sources [Mathlib derivative of a product, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L200) · [Mathlib constant times a differentiable function, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L282) · [Mathlib exponential derivative, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Mathlib real exponential at a point, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L248) · [Cells squared-rate and common-shift identities, proved locally](../CellsProofs/Chemistry/FluxCurvature.lean) · [Mathlib nearest integer inequality, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Round.lean#L138) · [Mathlib integer power monotonicity, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L942) · [Mathlib exponential remainder bound, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L549) · [Mathlib bounds on exp(1), imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L25-L36) · [Cells spacing and separate rounding bounds, proved locally](../CellsProofs/Chemistry/ShiftResolution.lean) · [Mathlib derivatives with one constant term, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Add.lean#L338-L370) · [Mathlib derivative of a constant, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Basic.lean#L704-L705) · [Cells mixed derivatives in both log orders, proved locally](../CellsProofs/Chemistry/FluxCurvature.lean#L110-L153)

Uses [Instantaneous ideal flux slope at equilibrium](ideal-flux-sensitivity.md)

## Numerical comparison

**Checked.** [D597](../PROGRESS.md#d597-mixed) passed 13/13 mixed derivative cases in all four modes, up from 5/13 on D596. The two mixed log derivatives of J were exactly zero on every D597 input. At (F, R, s) = (354, −355, 1) both mixed entries of J² were about −0.73576 despite a diagonal near 1.21 × 10³⁰⁸. The earlier 24 Hessian and nine forward shift cases passed again. Reverse sums met the diagnostic tolerance on 3/9.

[D589](../PROGRESS.md#d589-derivatives) passed 24/24 Hessian cases and 9/9 forward common shifts. At unit equilibrium the first diagonal of J² was 2. The separately reported reverse sums met the same tolerance in 3/9. In all six small shifts the sum was the closest multiple of the partials’ spacing, with over 1% relative error.

[D588 compiled CPU JAX](../PROGRESS.md#d588-resolution) repeated the [D583](../PROGRESS.md#d583-curvature) scores of 16/24 Hessian cases and 3/9 forward common shifts. Both interfaces missed the curvature of J² in all four balanced cases each. At unit equilibrium the first diagonal was 0 instead of 2. In six small shifts the separately computed log partials each rounded to nearest, but their exact sums all missed the target by more than 1%. Reverse sums are diagnostic.

**Engine** `cells.species_reaction.ideal_detailed_balance_mass_action@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L38-L118) · [Dense activities](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L135) · [Entry logs](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L149) · [Rate and squared-rate curvature](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/FluxCurvature.lean) · [First derivative](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Resolution of separately stored partials](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/ShiftResolution.lean) · [Mixed log Hessians](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/flux_curvature.py#L225) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/flux_curvature.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d597-mixed)

[Tested engine 0e0912284c8d](https://github.com/Eidosoma/Cells/commit/0e0912284c8d66ecde5ae1b2961ffb2688779d7d) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine** `cells.species_reaction.ideal_detailed_balance_mass_action@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/laws/reactions/mass_action.py#L38-L102) · [Entry logs](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/laws/reactions/mass_action.py#L132) · [Rate and squared-rate curvature](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/FluxCurvature.lean) · [First derivative](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Mixed log Hessians](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/flux_curvature.py#L225) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/flux_curvature.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d597-mixed)

[Tested engine cf1e3122a4c7](https://github.com/Eidosoma/Cells/commit/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine** `cells.species_reaction.ideal_detailed_balance_mass_action@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L38-L102) · [Dense activities](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L118) · [Entry logs](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/mass_action.py#L132) · [Rate and squared-rate curvature](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/FluxCurvature.lean) · [First derivative](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Resolution of separately stored partials](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/ShiftResolution.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/flux_curvature.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/PROGRESS.md#d589-derivatives)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint d95b0226168a](https://github.com/Eidosoma/Cells/commit/d95b0226168aee78f73514e8b53a79ceb3c238ed)

**Engine** `cells.species_reaction.ideal_detailed_balance_mass_action@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/laws/reactions/mass_action.py#L38) · [Dense activities](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/laws/reactions/mass_action.py#L110) · [Entry logs](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/laws/reactions/mass_action.py#L124) · [Rate and squared-rate curvature](https://github.com/Eidosoma/Cells/blob/fc00ed8b9b27b4324859d4d57120ce6a7a0d30ca/lean/CellsProofs/Chemistry/FluxCurvature.lean) · [First derivative](https://github.com/Eidosoma/Cells/blob/fc00ed8b9b27b4324859d4d57120ce6a7a0d30ca/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Resolution of separately stored partials](https://github.com/Eidosoma/Cells/blob/fc00ed8b9b27b4324859d4d57120ce6a7a0d30ca/lean/CellsProofs/Chemistry/ShiftResolution.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/fc00ed8b9b27b4324859d4d57120ce6a7a0d30ca/lean/checks/flux_curvature.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/fc00ed8b9b27b4324859d4d57120ce6a7a0d30ca/lean/PROGRESS.md#d588-resolution)

[Tested engine 2eeba261f991](https://github.com/Eidosoma/Cells/commit/2eeba261f99186a700566d57694b5276d7f62651) · [Evidence checkpoint fc00ed8b9b27](https://github.com/Eidosoma/Cells/commit/fc00ed8b9b27b4324859d4d57120ce6a7a0d30ca)

**Engine** `cells.species_reaction.ideal_detailed_balance_mass_action@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L38) · [Dense activities](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L110) · [Entry logs](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L124) · [Rate and squared-rate curvature](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/FluxCurvature.lean) · [First derivative](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/flux_curvature.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-curvature)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

## Biological evidence

**Open.** A rate measured on both sides of independently located equilibrium would constrain the local response. A squared experimental signal would also need correction for measurement noise.

**Unit** fmol/s for J and (fmol/s)² for the squared rate

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
