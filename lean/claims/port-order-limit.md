<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Reordering ports preserves the voxel volume limit

Reordering the ports together with their volume contributions and footprint weights preserves every voxel’s assigned volume and the decision at an inclusive cap.

## Assumptions

- Finite set of ports and nonempty finite grid of uniform positive voxel volume. The relabeling is a bijection and preserves each port’s cell and stencil. The proof uses real arithmetic.
- The numerical check uses three nearest ports on one 1 pL voxel. Exact rational sums of the supplied binary64 volumes determine the expected decision at the limit and its immediate neighbors.

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldObservations.reindex_shares](../CellsProofs/Tissue/FieldObservations.lean#L42)
- [CellsProofs.Tissue.FieldObservations.reindex_cap](../CellsProofs/Tissue/FieldObservations.lean#L49)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Imported Mathlib Equiv.sum_comp generated from Equiv.prod_comp](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L659) · [Imported Cells pointwise volume criterion](../CellsProofs/Tissue/VoxelVolumeFraction.lean)

Uses [The voxel volume limit follows the moving footprint](moving-voxel-limit.md)

## Numerical comparison

**Failed.** At initialization on D508 two of six port orders refused a fraction exactly at the 0.085 cap. Four of six accepted 0.0241 at the next lower cap. Both storage modes agreed. Moving the cells together at 10 ms bypassed the standalone limit in NumPy and compiled CPU JAX. Across initial and moving checks, 44 of 72 rows met every expectation.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Neutral field fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_species_exchange.py#L300) · [Standalone initialization](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L2064) · [Initial volume sum](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/cell_growth.py#L731) · [Total overlap event](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L3413) · [Increment overlap event](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L6783) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-port-order-limit)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Local volume occupied by the same cells under a change in record order

**Unit** volume fraction

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
