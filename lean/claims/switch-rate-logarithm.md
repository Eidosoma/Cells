<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Reversible rate checks across the binary64 range

For positive rates the log ratio equals the difference of logs. Two such differences agree exactly when the cross products agree.

## Assumptions

- Both members of a rate pair are positive and expressed in the same units. Disabled and one-way channels need their own domain checks.
- These identities hold in real arithmetic. The quotient and cross products may overflow or underflow in binary64 even when the log difference is finite.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchRing.log_ratio](../CellsProofs/Transport/SwitchRing.lean#L70)
- [CellsProofs.Transport.SwitchRing.equal_ratios](../CellsProofs/Transport/SwitchRing.lean#L74)

Proof sources [Imported Mathlib Real.log_div for positive rates](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

## Numerical comparison

**Failed.** On D564 the host verifiers returned the expected outcome in 14 of 24 controls. Extreme normal rates gave four false refusals and six math domain exceptions across switch marks and discrete jumps. Three exceptions involved valid inputs and three involved planted faults. No bad table was accepted.

**Engine**

[Discrete jump parent ratio](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3177) · [Discrete pair ratio](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3215) · [Reversible mark ratios](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4883) · [Parent reaction specification](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/graph_ir.py#L838) · [Positive log ratios](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/PROGRESS.md#d564-logs)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 9693e68fb05d](https://github.com/Eidosoma/Cells/commit/9693e68fb05d36e4fd1a76568948b5e9fad9ad83)

## Biological evidence

**Open.** Compare independently measured rates in both directions with the corresponding dimensionless energy difference under fixed conditions.

**Unit** s⁻¹ and log rate ratio

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
