<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Reversible rate checks across the binary64 range

For positive rates the difference of logs gives the log ratio. Two such differences agree exactly when the cross products agree. Rounding a quotient of two thirds of the least positive binary64 quantum to that quantum adds ln(3/2) to its logarithm.

## Assumptions

- Both members of a rate pair are positive and expressed in the same units. Disabled and one-way channels need their own domain checks.
- These identities hold in real arithmetic. The quotient and cross products may overflow or underflow in binary64 even when the log difference is finite.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchRing.log_ratio](../CellsProofs/Transport/SwitchRing.lean#L70)
- [CellsProofs.Transport.SwitchRing.equal_ratios](../CellsProofs/Transport/SwitchRing.lean#L74)
- [CellsProofs.Transport.SwitchSquare.subnormal_nearest](../CellsProofs/Transport/SwitchSquare.lean#L97)
- [CellsProofs.Transport.SwitchSquare.subnormal_gap](../CellsProofs/Transport/SwitchSquare.lean#L110)

Proof sources [Imported Mathlib Real.log_div for positive rates](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

## Numerical comparison

**Checked.** On D575 the mark and jump verifiers returned all 56 expected decisions, including the 24 original controls. The inconsistent shift of ln(3/2) was rejected. The earlier D565 result was 31 of 56, with 12 false refusals, 12 domain errors and one wrong acceptance. D564 gave 14 of 24 on the smaller set.

**Engine**

[Protected log ratio](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L2655) · [Parent rate ratio](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L3271) · [Jump channel ratio](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L3309) · [Switch mark ratio](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5491) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_ring.py) · [Log ratio identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Protected log ratio](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2654) · [Parent rate ratio](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L3222) · [Jump channel ratio](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L3260) · [Switch mark ratio](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L5086) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/switch_ring.py) · [Log ratio identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-log-ratios)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Parent rate quotient](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/execution/cuda_fused/hooks.py#L3177) · [Discrete jump quotient](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/execution/cuda_fused/hooks.py#L3215) · [Switch mark quotient](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/execution/cuda_fused/hooks.py#L4883) · [Parent reaction](https://github.com/Eidosoma/Cells/blob/82d141693434a208be39273eb34a86a894e35097/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Rounded quotient and log gap](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Transport/SwitchSquare.lean) · [Host verifier fixtures](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/checks/switch_ring.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/PROGRESS.md#d565-switch-limits)

[Tested engine 82d141693434](https://github.com/Eidosoma/Cells/commit/82d141693434a208be39273eb34a86a894e35097) · [Evidence checkpoint 6ebfde09d1e5](https://github.com/Eidosoma/Cells/commit/6ebfde09d1e5cde925f4a9f893aa207958bc256a)

**Engine**

[Discrete jump parent ratio](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3177) · [Discrete pair ratio](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3215) · [Reversible mark ratios](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4883) · [Parent reaction specification](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Positive log ratios](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/PROGRESS.md#d564-logs)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 9693e68fb05d](https://github.com/Eidosoma/Cells/commit/9693e68fb05d36e4fd1a76568948b5e9fad9ad83)

## Biological evidence

**Open.** Compare independently measured rates in both directions with the corresponding dimensionless energy difference under fixed conditions.

**Unit** s⁻¹ and log rate ratio

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
