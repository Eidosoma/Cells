<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Eight corner projections bound the separation of two moving segments

A common projection floor on the eight endpoint differences bounds every synchronous centerline distance for a direction of norm at most one. An attainable difference w certifies the exact minimum when every corner projects on w to at least its squared norm. A retry can take the larger of two lower bounds after accounting separately for both errors. Enclosing the swept endpoints about the stored centers suffices to retain close pairs. Bounds on relative motion at the four endpoint pairs cover the two moving chords.

## Assumptions

- Each segment interpolates linearly between endpoints and between the two times. Segment positions are independent and time is common. All parameters are in [0,1]. Use one length unit throughout.
- The retry assumes additive bounds on overestimation for the centroid and separating plane, a bound on the error in replacing a curve by its chord, and the full clearance cost. The three-product lemma adds supplied error bounds. It does not assign machine-specific allowances.
- The CPU test uses one straight segment per wire with static or translating endpoints, zero curvature and acceleration, and positive capsule and anchor margins. Use the represented binary64 inputs as exact numbers. Charge diameter and twice the padding on the lower side, and diameter alone on the upper side.
- Each stored sphere must enclose all four endpoint positions of its cell. Each block interval must enclose the sphere on the chosen axis. Include any overestimate of the center or box gap in the cutoff.
- Motion is per unit time. Bound errors in both endpoint differences before bounding the norm. The selection tests use distinct wires inside the active layer.

## Lean proof

**Proved**

- [CellsProofs.Transport.SweptClearance.face](../CellsProofs/Transport/SweptClearance.lean#L36)
- [CellsProofs.Transport.SweptClearance.projected](../CellsProofs/Transport/SweptClearance.lean#L46)
- [CellsProofs.Transport.SweptClearance.eight_corners](../CellsProofs/Transport/SweptClearance.lean#L56)
- [CellsProofs.Transport.SweptClearance.witness](../CellsProofs/Transport/SweptClearance.lean#L67)
- [CellsProofs.Transport.SweptClearance.retry](../CellsProofs/Transport/SweptClearance.lean#L83)
- [CellsProofs.Transport.SweptClearance.dot_error](../CellsProofs/Transport/SweptClearance.lean#L92)
- [CellsProofs.Transport.SweptClearance.minimum_gap](../CellsProofs/Transport/SweptClearance.lean#L101)
- [CellsProofs.Transport.SweptClearance.bound_tests](../CellsProofs/Transport/SweptClearance.lean#L116)
- [CellsProofs.Transport.SweptClearance.corner_upper](../CellsProofs/Transport/SweptClearance.lean#L135)
- [CellsProofs.Transport.SweptClearance.sweep_ball](../CellsProofs/Transport/SweptClearance.lean#L157)
- [CellsProofs.Transport.SweptClearance.keep_pair](../CellsProofs/Transport/SweptClearance.lean#L168)
- [CellsProofs.Transport.SweptClearance.keep_axis](../CellsProofs/Transport/SweptClearance.lean#L179)
- [CellsProofs.Transport.SweptClearance.motion_allowance](../CellsProofs/Transport/SweptClearance.lean#L196)
- [CellsProofs.Transport.SweptClearance.relative_motion](../CellsProofs/Transport/SweptClearance.lean#L210)

Proof sources [Local interpolation, witness and retry proofs and three-product error bound](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Transport/SweptClearance.lean) · [Imported Mathlib real_inner_le_norm for the projection inequalities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/InnerProductSpace/Basic.lean#L436-L437) · [Local two-sided gap, pair selection and motion proofs](https://github.com/Eidosoma/Cells/blob/86575852445e17c4a80bf607cac96c88b68b31e1/lean/CellsProofs/Transport/SweptClearance.lean) · [Imported Mathlib sq_le_sq₀ for nonnegative radii](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L669-L670) · [Imported Mathlib convex_closedBall for segment and time interpolation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Normed/Module/Convex.lean#L58-L59) · [Imported Mathlib dist_triangle4_right for centers and endpoint errors](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/MetricSpace/Pseudo/Defs.lean#L207-L209)

## Numerical comparison

**Checked.** All [67 D614 CPU cases](../PROGRESS.md#d614-clearance) passed. The original nine, 36 bounds checks and 22 selection and motion checks use straight wires with zero acceleration. The CPU evaluated all four previously skipped overlaps and covered the six tiny relative speeds. These checks isolate the wires from capsule and anchor contact.

[D609 on CPU](../PROGRESS.md#d609-clearance) repeated the [D607 failures](../PROGRESS.md#d607-clearance) at 5/9. The separate bounds check passed 24/36. Twelve upper clearances were too low. The selection and motion check passed 12/22. Four overlapping pairs were skipped before projection and six relative speed ceilings were zero despite nonzero motion. The [rational witness](../docs/EXAMPLES.md#swept-segments) establishes the exact minimum for each input. These checks cover only the CPU evaluator.

**Engine**

[Wire endpoints and coordinates](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/swept_clearance.py#L504-L549) · [Endpoint differences and corner projections](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/swept_clearance.py#L779-L939) · [Swept radii, boxes and pair selection](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/swept_clearance.py#L1176-L1322) · [Corner distances, active speed and separating plane](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/execution/cuda_fused/swept_clearance.py#L1323-L1535) · [Swept distance, corner witness and retry bound](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/CellsProofs/Transport/SweptClearance.lean) · [D614 CPU commands and interpretation](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/docs/CPU_REPLAYS.md#d614) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/swept_clearance.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/PROGRESS.md#d614-clearance)

[Tested engine d040b9ea7e9e](https://github.com/Eidosoma/Cells/commit/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) · [Evidence checkpoint 1e874615736e](https://github.com/Eidosoma/Cells/commit/1e874615736eca076885d3bec18e0b8317ea86c3)

**Engine**

[Interpolation of the wire endpoints](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L486-L530) · [Support from the eight corners](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L556-L663) · [CPU segment evaluator](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L716-L790) · [Centroid candidate, clearance cost and retry](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/execution/cuda_fused/swept_clearance.py#L1020-L1098) · [Swept distance, corner witness and retry bound](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Transport/SweptClearance.lean) · [D607 commands and interpretation](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/docs/CPU_REPLAYS.md#d607) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/swept_clearance.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/PROGRESS.md#d607-clearance)

[Tested engine dd6ebaa24ae2](https://github.com/Eidosoma/Cells/commit/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) · [Evidence checkpoint cbf5594b521d](https://github.com/Eidosoma/Cells/commit/cbf5594b521ddb9821a19d00ad36101ca4740988)

**Engine**

[Interpolation of wire endpoints](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/execution/cuda_fused/swept_clearance.py#L486-L530) · [Support from eight corner differences](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/execution/cuda_fused/swept_clearance.py#L556-L663) · [Midpoints, bounding boxes and center distance](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/execution/cuda_fused/swept_clearance.py#L854-L966) · [Corner norms, relative motion, bounds and retry](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/execution/cuda_fused/swept_clearance.py#L969-L1098) · [Swept distance, corner witness and retry bound](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/CellsProofs/Transport/SweptClearance.lean) · [D609 commands and interpretation](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/docs/CPU_REPLAYS.md#d609) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/checks/swept_clearance.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/PROGRESS.md#d609-clearance)

[Tested engine aaadb9fa568e](https://github.com/Eidosoma/Cells/commit/aaadb9fa568e1e4b9940510782acf62ff94c61fd) · [Evidence checkpoint 9e63449a9e6d](https://github.com/Eidosoma/Cells/commit/9e63449a9e6dadfe28daf505746caedff3031f96)

## Biological evidence

**Open.** For an application to filaments, measure segment endpoints, local diameters and minimum gap at synchronized times with spatial and temporal uncertainty. Rounding at contact is checked against exact geometry.

**Unit** m and s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
