<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Frame rotation and helical displacement

In the plane normal to a fixed rotation axis, a turn preserves dot products. The mean heading coefficients for translation are sin θ/θ and (1−cos θ)/θ. The latter numerator also equals 2 sin²(θ/2).

## Assumptions

- Hold body-frame angular and forward velocity constant through the step. Resolve the axis and its perpendicular plane in an orthonormal basis.
- Use nonzero angles for the quotient identities. Zero angle is a straight step. The midpoint option samples the heading at half time and has a separate reference.
- The formal calculation covers exact rotation coefficients and the antiderivatives for travel. The numerical check also exercises the small-angle series and frame normalization.

## Lean proof

**Proved**

- [CellsProofs.Transport.StokesPivot.rotate_dot](../CellsProofs/Transport/StokesPivot.lean#L69)
- [CellsProofs.Transport.StokesPivot.rodrigues](../CellsProofs/Transport/StokesPivot.lean#L77)
- [CellsProofs.Transport.StokesPivot.mean_heading](../CellsProofs/Transport/StokesPivot.lean#L83)
- [CellsProofs.Transport.StokesPivot.displacement](../CellsProofs/Transport/StokesPivot.lean#L90)
- [CellsProofs.Transport.StokesPivot.half_angle](../CellsProofs/Transport/StokesPivot.lean#L98)

Proof sources [Imported Mathlib Real.sin_sq_add_cos_sq for rotation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L601) · [Imported Mathlib Real.cos_two_mul' for the half angle](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L634) · [Imported Mathlib Real.hasDerivAt_sin for travel](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Deriv.lean#L488) · [Imported Mathlib Real.hasDerivAt_cos for travel](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Deriv.lean#L508)

## Numerical comparison

**Checked.** 80 CPU poses matched matrix exponential references for the two travel rules. Maximum component errors were 1.04 × 10⁻¹⁴ in the frame and 4.14 × 10⁻¹³ µm in position. Four additional small turns passed the 10⁻¹⁰ µm bound. At 10⁻⁶ rad the transverse relative error reached 8.89 × 10⁻⁵ on a 1 µm path.

**Engine**

[Assembly and mask selection](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L1626) · [Stokes pivot solve](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L1760) · [Power check](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2149) · [Rotation coefficients](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2189) · [Frame and position update](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2257) · [Pivot identities and rigid motion](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/StokesPivot.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/stokes_pivot.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-pivot)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Assembly and mask selection](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L1625) · [Stokes pivot solve](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L1759) · [Power check](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2148) · [Rotation coefficients](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2188) · [Frame and position update](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L2256) · [Corresponding device source, read only](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/kernels/hydro_5x5.cuh#L225) · [Pivot identities and rigid motion](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/CellsProofs/Transport/StokesPivot.lean) · [Swimming observations](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/data/motor_switch_swimming.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/stokes_pivot.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/PROGRESS.md#d564-pivot)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 9693e68fb05d](https://github.com/Eidosoma/Cells/commit/9693e68fb05d36e4fd1a76568948b5e9fad9ad83)

## Biological evidence

**Open.** Measure the three-dimensional body frame and displacement of a single swimmer at independently measured constant angular and forward speed.

**Unit** radians and µm

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
