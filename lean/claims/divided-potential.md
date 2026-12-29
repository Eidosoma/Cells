<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# How a finite-step chemical potential changes with the starting amount

For fixed increment d, the mean chemical potential is the row’s free energy change divided by d. At d = 0 use the ordinary chemical potential. Its derivative in the starting amount n is RT ln(1 + d/n)/d, or RT/n at zero increment. This derivative is positive. The second derivative is −RT/[n(n+d)] in both cases. Scaling n, d and the volume by the same positive factor preserves the mean potential and divides the slope by that factor.

At fixed initial n the derivatives in d are the segment means of RT t/(n+td) and −RT t²/(n+td)² for 0 ≤ t ≤ 1. The slope is positive and strictly decreasing in d. The curvature is negative and strictly increasing. At d = 0 their values are RT/(2n) and −RT/(3n²).

## Assumptions

- The row is an ideal solution with a constant standard potential. RT and the standard potential are in pJ/fmol. RT and volume are positive.
- The starting amount n and ending amount n+d are positive, in fmol. A withdrawal has d < 0. The capacity at 1 mM in fmol equals the numerical volume in pL.
- Each derivative varies one coordinate, either the starting amount n or the signed change d, holding the other, the volume, the standard potential and the temperature fixed. This excludes differentiation of the rule that selected the increment.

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
- [CellsProofs.Chemistry.IncrementSensitivity.potential_mean](../CellsProofs/Chemistry/IncrementSensitivity.lean#L85)
- [CellsProofs.Chemistry.IncrementSensitivity.increment_derivative](../CellsProofs/Chemistry/IncrementSensitivity.lean#L107)
- [CellsProofs.Chemistry.IncrementSensitivity.slope_derivative](../CellsProofs/Chemistry/IncrementSensitivity.lean#L126)
- [CellsProofs.Chemistry.IncrementSensitivity.increment_second](../CellsProofs/Chemistry/IncrementSensitivity.lean#L139)
- [CellsProofs.Chemistry.IncrementSensitivity.unchanged](../CellsProofs/Chemistry/IncrementSensitivity.lean#L146)
- [CellsProofs.Chemistry.IncrementSensitivity.slope_endpoint](../CellsProofs/Chemistry/IncrementSensitivity.lean#L156)
- [CellsProofs.Chemistry.IncrementSensitivity.curvature_endpoint](../CellsProofs/Chemistry/IncrementSensitivity.lean#L168)
- [CellsProofs.Chemistry.IncrementSensitivity.slope_order](../CellsProofs/Chemistry/IncrementSensitivity.lean#L183)
- [CellsProofs.Chemistry.IncrementSensitivity.curvature_order](../CellsProofs/Chemistry/IncrementSensitivity.lean#L194)
- [CellsProofs.Chemistry.IncrementSensitivity.increment_signs](../CellsProofs/Chemistry/IncrementSensitivity.lean#L209)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Mathlib derivative of x ln x, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/NegMulLog.lean#L56) · [Mathlib logarithm of a differentiable function, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Deriv.lean#L106) · [Mathlib derivative of the reciprocal, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Inv.lean#L52) · [Mathlib derivative composition, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Comp.lean#L237) · [Mathlib derivative with a constant divisor, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L385) · [Cells ideal row energy and secant identity, imported](../CellsProofs/Chemistry/ReleaseEnergy.lean) · [Fixed-increment derivatives and scaling, proved locally](../CellsProofs/Chemistry/DividedPotential.lean) · [Cells ideal row energy and its derivative, imported for the segment mean](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/lean/CellsProofs/Chemistry/DividedPotential.lean#L18-L34) · [Mathlib fundamental theorem of calculus, specialized to the amount segment](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Mathlib differentiation under a dominated integral, specialized to the two segment moments](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/ParametricIntegral.lean#L285) · [Mathlib strict integral comparison, specialized to signed increments](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1100) · [Mathlib power integral, imported for the unchanged endpoint](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Integrals.lean#L401)

## Numerical comparison

**Failed.** On [D586](../PROGRESS.md#d586-increment), varying d at fixed n = 1 fmol matched 15/23 slopes in both modes and 2/23 curvatures in all four modes. Eleven of 22 consecutive pairs preserved both strict orders. With no change, all modes returned zero curvature instead of −RT/(3n²). The separate fixed-d commands repeated the D583 scores.

[D583 compiled CPU JAX](../PROGRESS.md#d583-divided-potential) matched 13/13 potentials and 13/13 first derivatives in each mode. All four second-derivative paths agreed with the reference in 5/10 scored cases. At n = 2⁻¹⁰⁰⁰ fmol and d = 1.5 × 2¹⁰²³ fmol, each returned 0 instead of about −2.0484 × 10⁻⁷ pJ/fmol³. Three curvatures below the normal range were left unscored. This calls the helper directly with subnormal handling enabled.

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/species_reactions.py#L4821) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/species_reactions.py#L4215) · [Custom JAX differential](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/species_reactions.py#L4285-L4399) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/species_reactions.py#L8908) · [Gas constant](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Signed change at fixed initial amount](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Chemistry/IncrementSensitivity.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/PROGRESS.md#d586-increment)

[Tested engine 8a1c1eb217c6](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) · [Evidence checkpoint 9d25100236f2](https://github.com/Eidosoma/Cells/commit/9d25100236f2fce1a8d733637252485e7bbf9bf0)

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L4821) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L4215) · [Custom JAX differential](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L4285) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/operators/species_reactions.py#L8908) · [Gas constant](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c420b6791ec091d19ae910b20ac6a0f0a367988c/lean/PROGRESS.md#d583-divided-potential)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint c420b6791ec0](https://github.com/Eidosoma/Cells/commit/c420b6791ec091d19ae910b20ac6a0f0a367988c)

## Biological evidence

**Open.** Activity measurements at both endpoints could test the ideal concentration assumption. The numerical derivative check uses no experimental data.

**Unit** pJ/fmol for mean potential, pJ/fmol² for its slope and pJ/fmol³ for curvature

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
