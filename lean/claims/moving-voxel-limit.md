<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# The voxel volume limit follows the moving footprint

The maximum local fraction respects the limit throughout a trajectory exactly when every assignment at every sampled footprint respects it. A fixed volume spread over eight voxels can exceed the cap when assigned to one.

## Assumptions

- Uniform positive voxel volume. The example uses one trilinear port moving from the junction of eight voxels to one voxel center. The configured limit is inclusive.

## Lean proof

**Proved**

- [CellsProofs.Tissue.FieldObservations.moving_cap](../CellsProofs/Tissue/FieldObservations.lean#L28)
- [CellsProofs.Tissue.FieldObservations.eight_to_one](../CellsProofs/Tissue/FieldObservations.lean#L34)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Imported Cells pointwise volume criterion](../CellsProofs/Tissue/VoxelVolumeFraction.lean) · [Mathlib division inequality specialized locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1072)

Uses [Maximum cell volume fraction on a uniform grid](growth-voxel-limit.md)

## Numerical comparison

**Checked.** All eight decisions on D512 and D513 match, including equality at the cap and refusal of a move from 2% to 16% under a 10% limit. D508 accepted that move when growth was absent.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`, `cells.operator.cell_growth@1`

[Moving cell fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_pump_composite_writers.py#L258) · [Initial limit](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/continuum_field_exchange.py#L2210) · [Total footprint](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/continuum_field_exchange.py#L2724) · [Increment footprint](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/continuum_field_exchange.py#L6369) · [Growth check](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L1617) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint bcf328e22e6b](https://github.com/Eidosoma/Cells/commit/bcf328e22e6b771d319aae0f879741d3790577c3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`, `cells.operator.cell_growth@1`

[Moving cell fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/unit/test_pump_composite_writers.py#L258) · [Initial limit](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L2056) · [Total footprint](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L2500) · [Increment footprint](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/continuum_field_exchange.py#L6028) · [Growth check](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/cell_growth.py#L1268) · [Lean specialization](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/CellsProofs/Tissue/FieldObservations.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/checks/field_observations.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ec8334dd5ea5b3701003e046f9d1153ebf7567fa/lean/PROGRESS.md#d508-moving-voxel-limit)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint ec8334dd5ea5](https://github.com/Eidosoma/Cells/commit/ec8334dd5ea5b3701003e046f9d1153ebf7567fa)

## Biological evidence

**Open.** Cell volume and position relative to the exterior sampling volume

**Unit** volume fraction

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
