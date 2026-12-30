<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# How the mean chemical potential depends on the initial amount and the signed change

For fixed increment d, the mean chemical potential is the row’s free energy change divided by d. At d = 0 use the ordinary chemical potential. Its derivative in the starting amount n is RT ln(1 + d/n)/d, or RT/n at zero increment. This derivative is positive. The second derivative is −RT/[n(n+d)] in both cases. Scaling n, d and the volume by the same positive factor preserves the mean potential and divides the slope by that factor.

At fixed initial n the derivatives in d are the segment means of RT t/(n+td) and −RT t²/(n+td)² for 0 ≤ t ≤ 1. The slope is positive and strictly decreasing in d. The curvature is negative and strictly increasing. At d = 0 their values are RT/(2n) and −RT/(3n²).

Both orders of mixed differentiation give the mean of −RT t/(n+td)², equal to −RT/(2n²) at zero change. For |d/n| < 1, both slopes, the mixed derivative and the curvature in d have convergent power series. On the smaller interval below, truncation after degree 18 costs less than 8 × 10⁻¹⁸ and the total Horner error is below 10⁻¹⁵ in normalized units. Exact normalized values separated by at least 2 × 10⁻¹⁵ retain their strict order.

For a joint perturbation (n,d) + s(u,w), the second derivative Q at s = 0 is the mean of −RT (u+tw)²/(n+td)². Write M = (u + w/2)² + w²/12. Then −Q lies between RT M/max(n,n+d)² and RT M/min(n,n+d)². The potential is strictly concave on the positive-endpoint domain. At d = 0 the bounds coincide, even when the direction moves both endpoints.

## Assumptions

- The row is an ideal solution with a constant standard potential. RT and the standard potential are in pJ/fmol. RT and volume are positive.
- The starting amount n and ending amount n+d are positive, in fmol. A withdrawal has d < 0. The capacity at 1 mM in fmol equals the numerical volume in pL.
- The partial derivatives hold the other coordinate fixed. The line derivative varies both coordinates with fixed rates u,w. Volume, temperature and standard potential stay fixed. We do not differentiate the rule that selected the increment.
- For the local error bound, the computed ratio z has |z| ≤ ⅛ and |z − d/n| ≤ 2⁻⁵⁵. Coefficient storage, products and sums each have absolute error at most 2⁻⁵² for arguments of magnitude at most two. Slopes are multiplied by n/RT and second derivatives by n²/RT. The bound ends before rescaling to physical units.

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
- [CellsProofs.Chemistry.IncrementSensitivity.potential_mean](../CellsProofs/Chemistry/IncrementSensitivity.lean#L84)
- [CellsProofs.Chemistry.IncrementSensitivity.increment_derivative](../CellsProofs/Chemistry/IncrementSensitivity.lean#L106)
- [CellsProofs.Chemistry.IncrementSensitivity.slope_derivative](../CellsProofs/Chemistry/IncrementSensitivity.lean#L125)
- [CellsProofs.Chemistry.IncrementSensitivity.increment_second](../CellsProofs/Chemistry/IncrementSensitivity.lean#L138)
- [CellsProofs.Chemistry.IncrementSensitivity.unchanged](../CellsProofs/Chemistry/IncrementSensitivity.lean#L145)
- [CellsProofs.Chemistry.IncrementSensitivity.slope_endpoint](../CellsProofs/Chemistry/IncrementSensitivity.lean#L155)
- [CellsProofs.Chemistry.IncrementSensitivity.curvature_endpoint](../CellsProofs/Chemistry/IncrementSensitivity.lean#L167)
- [CellsProofs.Chemistry.IncrementSensitivity.slope_order](../CellsProofs/Chemistry/IncrementSensitivity.lean#L182)
- [CellsProofs.Chemistry.IncrementSensitivity.curvature_order](../CellsProofs/Chemistry/IncrementSensitivity.lean#L193)
- [CellsProofs.Chemistry.IncrementSensitivity.increment_signs](../CellsProofs/Chemistry/IncrementSensitivity.lean#L208)
- [CellsProofs.Chemistry.IncrementSensitivity.initial_mean](../CellsProofs/Chemistry/IncrementSensitivity.lean#L227)
- [CellsProofs.Chemistry.IncrementSensitivity.initial_then_change](../CellsProofs/Chemistry/IncrementSensitivity.lean#L251)
- [CellsProofs.Chemistry.IncrementSensitivity.change_then_initial](../CellsProofs/Chemistry/IncrementSensitivity.lean#L269)
- [CellsProofs.Chemistry.IncrementSeries.initial_series](../CellsProofs/Chemistry/IncrementSeries.lean#L79)
- [CellsProofs.Chemistry.IncrementSeries.slope_series](../CellsProofs/Chemistry/IncrementSeries.lean#L94)
- [CellsProofs.Chemistry.IncrementSeries.mixed_series](../CellsProofs/Chemistry/IncrementSeries.lean#L111)
- [CellsProofs.Chemistry.IncrementSeries.curvature_series](../CellsProofs/Chemistry/IncrementSeries.lean#L130)
- [CellsProofs.Chemistry.IncrementSeries.truncation](../CellsProofs/Chemistry/IncrementSeries.lean#L171)
- [CellsProofs.Chemistry.IncrementSeries.horner_error](../CellsProofs/Chemistry/IncrementSeries.lean#L232)
- [CellsProofs.Chemistry.IncrementSeries.degree18](../CellsProofs/Chemistry/IncrementSeries.lean#L288)
- [CellsProofs.Chemistry.IncrementSeries.separated_order](../CellsProofs/Chemistry/IncrementSeries.lean#L302)
- [CellsProofs.Chemistry.IncrementSensitivity.along](../CellsProofs/Chemistry/IncrementSensitivity.lean#L20)
- [CellsProofs.Chemistry.IncrementSensitivity.mean_deriv](../CellsProofs/Chemistry/IncrementSensitivity.lean#L28)
- [CellsProofs.Chemistry.JointPotential.quadratic_mean](../CellsProofs/Chemistry/JointPotential.lean#L49)
- [CellsProofs.Chemistry.JointPotential.moment_integral](../CellsProofs/Chemistry/JointPotential.lean#L68)
- [CellsProofs.Chemistry.JointPotential.moment_pos](../CellsProofs/Chemistry/JointPotential.lean#L82)
- [CellsProofs.Chemistry.JointPotential.quadratic_bounds](../CellsProofs/Chemistry/JointPotential.lean#L89)
- [CellsProofs.Chemistry.JointPotential.quadratic_neg](../CellsProofs/Chemistry/JointPotential.lean#L114)
- [CellsProofs.Chemistry.JointPotential.quadratic_zero](../CellsProofs/Chemistry/JointPotential.lean#L120)
- [CellsProofs.Chemistry.JointPotential.opposite_shift](../CellsProofs/Chemistry/JointPotential.lean#L127)
- [CellsProofs.Chemistry.JointPotential.line_second](../CellsProofs/Chemistry/JointPotential.lean#L179)
- [CellsProofs.Chemistry.JointPotential.strict_concavity](../CellsProofs/Chemistry/JointPotential.lean#L206)
- [CellsProofs.Chemistry.JointPotential.certify](../CellsProofs/Chemistry/JointPotential.lean#L262)

Direct proof subject `cells.operator.local_species_reactions@1`

Proof sources [Mathlib derivative of x ln x, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/NegMulLog.lean#L56) · [Mathlib logarithm of a differentiable function, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Deriv.lean#L106) · [Mathlib derivative of the reciprocal, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Inv.lean#L52) · [Mathlib derivative composition, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Comp.lean#L237) · [Mathlib derivative with a constant divisor, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Mul.lean#L385) · [Cells ideal row energy and secant identity, imported](../CellsProofs/Chemistry/ReleaseEnergy.lean) · [Fixed-increment derivatives and scaling, proved locally](../CellsProofs/Chemistry/DividedPotential.lean) · [Cells ideal row energy and its derivative, imported for the segment mean](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/lean/CellsProofs/Chemistry/DividedPotential.lean#L18-L34) · [Mathlib fundamental theorem of calculus, specialized to the amount segment](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Mathlib differentiation under a dominated integral, specialized to the two segment moments](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/ParametricIntegral.lean#L285) · [Mathlib strict integral comparison, specialized to signed increments](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1100) · [Mathlib power integral, imported for the unchanged endpoint](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Integrals.lean#L401) · [Mathlib geometric series with binomial coefficients, specialized locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecificLimits/Normed.lean#L424) · [Mathlib dominated convergence on an interval, imported to integrate each series](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/DominatedConvergence.lean#L226) · [Mathlib norm bound for a sum, specialized in the local truncation proof](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Normed/Group/InfiniteSum.lean#L107) · [Mathlib interval integral comparison, imported for the endpoint bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1169) · [Mathlib strict concavity from negative second derivative, specialized to each line](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Convex/Deriv.lean#L314) · [Joint perturbation and two-by-two certificate, proved locally](../CellsProofs/Chemistry/JointPotential.lean)

## Numerical comparison

**Checked.** [D597](../PROGRESS.md#d597-mixed) passed 13/13 value and slope cases, 10/10 initial curvatures, 23/23 signed changes, 22/22 adjacent order checks, 52/52 joint derivative cases, 32/32 resolved intervals and 208/208 directional bounds. Three curvature references outside the normal range and 16 narrow intervals were unscored.

[D589](../PROGRESS.md#d589-derivatives) passed 13/13 potential and slope cases, 10/10 scored initial curvatures, 23/23 signed changes and 22/22 adjacent order checks. Joint derivatives passed 52/52 cases and 32/32 scored intervals. All 208 Hessians met both directional bounds. At zero change the normalized curvature along (1,−3) was −0.9999999999999998 against −1.

[D588](../PROGRESS.md#d588-curvature) passed both directional bounds for 192/208 CPU Hessians. At d = 0 all 16 matrices failed. The direction (1,−3) gave n²Q/RT ≈ +0.5 against −1.

On [D587](../PROGRESS.md#d587-splice), 48/52 joint inputs passed all modes and 28/32 separated intervals preserved order. At zero change the derivative in d of the initial-amount slope and the second derivative in d were both zero at four scales. The other mixed entry was correct. A separate host polynomial passed all 144 normalized checks.

On [D586](../PROGRESS.md#d586-increment), varying d at fixed n = 1 fmol matched 15/23 slopes in both modes and 2/23 curvatures in all four modes. Eleven of 22 consecutive pairs preserved both strict orders. With no change, all modes returned zero curvature instead of −RT/(3n²). The separate fixed-d commands repeated the D583 scores.

[D583 compiled CPU JAX](../PROGRESS.md#d583-divided-potential) matched 13/13 potentials and 13/13 first derivatives in each mode. All four second-derivative paths agreed with the reference in 5/10 scored cases. At n = 2⁻¹⁰⁰⁰ fmol and d = 1.5 × 2¹⁰²³ fmol, each returned 0 instead of about −2.0484 × 10⁻⁷ pJ/fmol³. Three curvatures below the normal range were left unscored. This calls the helper directly with subnormal handling enabled.

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L5304) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L4692) · [Normalized slopes and their JAX differential](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L4488-L4689) · [Potential and mean differential](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L4776-L4878) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/operators/species_reactions.py#L9391) · [Gas constant](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Signed change at fixed initial amount](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/IncrementSensitivity.lean) · [Four series and their local error bounds](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/IncrementSeries.lean) · [Line derivatives, moment bounds and determinant test](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/JointPotential.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d597-mixed)

[Tested engine 0e0912284c8d](https://github.com/Eidosoma/Cells/commit/0e0912284c8d66ecde5ae1b2961ffb2688779d7d) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L5238) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L4637) · [Normalized slopes and their JAX differential](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L4441-L4634) · [Potential and mean differential](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L4721-L4817) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/operators/species_reactions.py#L9325) · [Gas constant](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Signed change at fixed initial amount](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/IncrementSensitivity.lean) · [Four series and their local error bounds](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/IncrementSeries.lean) · [Line derivatives, moment bounds and determinant test](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/JointPotential.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/PROGRESS.md#d589-derivatives)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint d95b0226168a](https://github.com/Eidosoma/Cells/commit/d95b0226168aee78f73514e8b53a79ceb3c238ed)

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/operators/species_reactions.py#L4821) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/operators/species_reactions.py#L4215) · [Custom JAX differential](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/operators/species_reactions.py#L4285-L4399) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/operators/species_reactions.py#L8908) · [Gas constant](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Signed change at fixed initial amount](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/IncrementSensitivity.lean) · [Four series and their local error bounds](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/IncrementSeries.lean) · [Line derivatives, moment bounds and determinant test](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/JointPotential.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/PROGRESS.md#d588-curvature)

[Tested engine 2eeba261f991](https://github.com/Eidosoma/Cells/commit/2eeba261f99186a700566d57694b5276d7f62651) · [Evidence checkpoint acabd40feae8](https://github.com/Eidosoma/Cells/commit/acabd40feae87e6e1682ab7050dabde7c91e7f7c)

**Engine**

**Operators** `cells.operator.local_species_reactions@1`

[Operator helper](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/operators/species_reactions.py#L4821) · [Potential for extreme amounts](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/operators/species_reactions.py#L4215) · [Custom JAX differential](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/operators/species_reactions.py#L4285-L4399) · [Use in the reaction step](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/operators/species_reactions.py#L8908) · [Gas constant](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/laws/electrochemistry.py#L12) · [Potential, slope and curvature](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Chemistry/DividedPotential.lean) · [Ideal row energy and secant](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Chemistry/ReleaseEnergy.lean) · [Signed change at fixed initial amount](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Chemistry/IncrementSensitivity.lean) · [Four series and their local error bounds](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Chemistry/IncrementSeries.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/checks/divided_potential.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/PROGRESS.md#d587-splice)

[Tested engine ce90af69134c](https://github.com/Eidosoma/Cells/commit/ce90af69134c9de80bc114d75465702b1187961b) · [Evidence checkpoint 27114ec26f63](https://github.com/Eidosoma/Cells/commit/27114ec26f63737aa625fd270522d819b55b19cf)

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
