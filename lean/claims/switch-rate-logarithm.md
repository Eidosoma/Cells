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

**Failed.** On D565 the expanded host check gave 31 expected decisions in 56 cases. There were 12 false refusals and 12 math domain exceptions. One incorrect discrete jump potential was accepted after a subnormal quotient shifted the log ratio by ln(3/2). The D564 subset gave 14 expected outcomes in 24 cases.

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
