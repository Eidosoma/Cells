<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Curvature of a squared reversible rate at equilibrium

Let J = s(exp F − exp R). At F = R, the second derivative of J² along an affine perturbation is 2(s exp F)²(dF − dR)². It vanishes exactly for zero scale or equal log perturbations. A common shift of both logs multiplies J by the exponential of the shift. Its first and second derivatives at zero both equal J.

## Assumptions

- F and R are finite dimensionless log activities including fixed offsets. The common scale s is in fmol/s. The path coordinate is dimensionless.
- The directional formula uses affine changes of F, R and s. The product rule for the square at zero also applies to smooth nonlinear coordinates.
- J² has units (fmol/s)². This is a derivative check, with no heat or dissipation interpretation.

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

Direct proof subject `cells.species_reaction.ideal_detailed_balance_mass_action@1`

Proof sources [Mathlib derivative of a product, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L200) · [Mathlib constant times a differentiable function, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L282) · [Mathlib exponential derivative, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Cells squared-rate and common-shift identities, proved locally](../CellsProofs/Chemistry/FluxCurvature.lean)

Uses [Instantaneous ideal flux slope at equilibrium](ideal-flux-sensitivity.md)

## Numerical comparison

**Failed.** [D583 compiled CPU JAX](../PROGRESS.md#d583-curvature) passed 16/24 Hessian cases and 3/9 forward common shifts. Both APIs missed J² in all four balanced cases each. At unit equilibrium the first diagonal was 0 instead of 2. The largest absolute error on the Hessian of J alone was about 2.22 × 10⁻¹⁶. Reverse common-shift contractions were recorded separately.

**Engine** `cells.species_reaction.ideal_detailed_balance_mass_action@1`

[Signed rate](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L21) · [JAX differential](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L38) · [Dense activities](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L110) · [Entry logs](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/mass_action.py#L124) · [Rate and squared-rate curvature](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/FluxCurvature.lean) · [First derivative](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/flux_curvature.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-curvature)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

## Biological evidence

**Open.** A rate measured on both sides of independently located equilibrium would constrain the local response. A squared experimental signal would also need correction for measurement noise.

**Unit** fmol/s for J and (fmol/s)² for the squared rate

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
