<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# How a finite-step chemical potential changes with the starting amount

For fixed increment d, the mean chemical potential is the row’s free energy change divided by d. At d = 0 use the ordinary chemical potential. Its derivative in the starting amount n is RT ln(1 + d/n)/d, or RT/n at zero increment. This derivative is positive. The second derivative is −RT/[n(n+d)] in both cases. Scaling n, d and the volume by the same positive factor preserves the mean potential and divides the slope by that factor.

## Assumptions

- The row is an ideal solution with a constant standard potential. RT and the standard potential are in pJ/fmol. RT and volume are positive.
- The starting amount n and ending amount n+d are positive, in fmol. A withdrawal has d < 0. The capacity at 1 mM in fmol equals the numerical volume in pL.
- The derivative holds the increment, volume, standard potential and temperature fixed. It does not differentiate the rule that selected the increment.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.DividedPotential.energy_difference](../CellsProofs/Chemistry/DividedPotential.lean#L22)
- [CellsProofs.Chemistry.DividedPotential.energy_derivative](../CellsProofs/Chemistry/DividedPotential.lean#L30)
- [CellsProofs.Chemistry.DividedPotential.potential_derivative](../CellsProofs/Chemistry/DividedPotential.lean#L41)
- [CellsProofs.Chemistry.DividedPotential.log_increment](../CellsProofs/Chemistry/DividedPotential.lean#L66)
- [CellsProofs.Chemistry.DividedPotential.sensitivity_pos](../CellsProofs/Chemistry/DividedPotential.lean#L72)
- [CellsProofs.Chemistry.DividedPotential.sensitivity_derivative](../CellsProofs/Chemistry/DividedPotential.lean#L86)
- [CellsProofs.Chemistry.DividedPotential.potential_second](../CellsProofs/Chemistry/DividedPotential.lean#L108)
- [CellsProofs.Chemistry.DividedPotential.scale_potential](../CellsProofs/Chemistry/DividedPotential.lean#L117)
- [CellsProofs.Chemistry.DividedPotential.scale_sensitivity](../CellsProofs/Chemistry/DividedPotential.lean#L130)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Mathlib derivative of x ln x, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/NegMulLog.lean#L56) · [Mathlib logarithm of a differentiable function, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Deriv.lean#L106) · [Mathlib derivative of the reciprocal, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Inv.lean#L52) · [Mathlib derivative composition, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Comp.lean#L237) · [Mathlib derivative with a constant divisor, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L385) · [Cells ideal row energy and secant identity, imported](../CellsProofs/Chemistry/ReleaseEnergy.lean) · [Fixed-increment derivatives and scaling, proved locally](../CellsProofs/Chemistry/DividedPotential.lean)

## Numerical comparison

**Failed.** [D583 compiled CPU JAX](../PROGRESS.md#d583-divided-potential) matched 13/13 potentials and 13/13 first derivatives in each mode. All four second-derivative paths agreed with the reference in 5/10 scored cases. At n = 2⁻¹⁰⁰⁰ fmol and d = 1.5 × 2¹⁰²³ fmol, each returned 0 instead of about −2.0484 × 10⁻⁷ pJ/fmol³. Three curvatures below the normal range were left unscored. This calls the helper directly with subnormal handling enabled.

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L4821) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L4215) · [Custom JAX differential](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L4285) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L8908) · [Gas constant](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/PROGRESS.md#d583-divided-potential)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint c420b6791ec0](https://github.com/Eidosoma/Cells/commit/c420b6791ec091d19ae910b20ac6a0f0a367988c)

## Biological evidence

**Open.** Activity measurements at both endpoints could test the ideal concentration assumption. The numerical derivative check uses no experimental data.

**Unit** pJ/fmol for mean potential, pJ/fmol² for its slope and pJ/fmol³ for curvature

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
