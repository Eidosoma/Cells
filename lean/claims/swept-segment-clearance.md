<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Eight corner projections bound the separation of two moving segments

A common projection floor on the eight endpoint differences bounds every synchronous centerline distance for a direction of norm at most one. An attainable difference w certifies the exact minimum when every corner projects on w to at least its squared norm. A retry can take the larger of two lower bounds after accounting separately for both errors.

## Assumptions

- Each segment interpolates linearly between endpoints and between the two times. Segment positions are independent and time is common. All parameters are in [0,1]. Use one length unit throughout.
- The retry assumes additive bounds on overestimation for the centroid and separating plane, a bound on the error in replacing a curve by its chord, and the full clearance cost. The three-product lemma adds supplied error bounds. It does not assign machine-specific allowances.
- The CPU test uses one straight segment per wire with static or translating endpoints, zero curvature, acceleration and padding, and positive capsule and anchor margins. Exact rational arithmetic uses the supplied binary64 endpoints and diameters.

## Lean proof

**Proved**

- [CellsProofs.Transport.SweptClearance.face](../CellsProofs/Transport/SweptClearance.lean#L35)
- [CellsProofs.Transport.SweptClearance.projected](../CellsProofs/Transport/SweptClearance.lean#L45)
- [CellsProofs.Transport.SweptClearance.eight_corners](../CellsProofs/Transport/SweptClearance.lean#L55)
- [CellsProofs.Transport.SweptClearance.witness](../CellsProofs/Transport/SweptClearance.lean#L66)
- [CellsProofs.Transport.SweptClearance.retry](../CellsProofs/Transport/SweptClearance.lean#L82)
- [CellsProofs.Transport.SweptClearance.dot_error](../CellsProofs/Transport/SweptClearance.lean#L91)

Proof sources [Local interpolation, witness and retry proofs and three-product error bound](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Transport/SweptClearance.lean) · [Imported Mathlib real_inner_le_norm for the projection inequalities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/InnerProductSpace/Basic.lean#L436-L437)

## Numerical comparison

**Failed.** The [D607 CPU evaluator](../PROGRESS.md#d607-clearance) passed 5/9 cases. All upper bounds held and the separated controls were certified. Four overlaps received a positive lower clearance after retry. Two lost slack in subtraction, one had an excessive centroid bound before retry and one had positive support at a true intersection. Each [minimum](../docs/EXAMPLES.md#swept-segments) was certified before comparison. The replay covers the CPU evaluator only.

**Engine**

[Interpolation of the wire endpoints](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L486-L530) · [Support from the eight corners](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L556-L663) · [CPU segment evaluator](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L716-L790) · [Centroid candidate, clearance cost and retry](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L1020-L1098) · [Swept distance, corner witness and retry bound](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Transport/SweptClearance.lean) · [D607 commands and interpretation](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/docs/CPU_REPLAYS.md#d607) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/swept_clearance.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/PROGRESS.md#d607-clearance)

[Tested engine dd6ebaa24ae2](https://github.com/Eidosoma/Cells/commit/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) · [Evidence checkpoint cbf5594b521d](https://github.com/Eidosoma/Cells/commit/cbf5594b521ddb9821a19d00ad36101ca4740988)

## Biological evidence

**Open.** For an application to filaments, measure segment endpoints, local diameters and minimum gap at synchronized times with spatial and temporal uncertainty. Rounding at contact is checked against exact geometry.

**Unit** m and s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
