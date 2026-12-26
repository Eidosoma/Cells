<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Maximum cell volume fraction on a uniform grid

With normalized shares, assigning cell volumes to voxels preserves their sum. Dividing the largest assigned volume by the common voxel volume gives the largest local fraction. This fraction is at most the limit exactly when each assigned volume is at most the limit times the voxel volume.

## Assumptions

- Use a nonempty finite grid with the same positive volume in pL at every voxel. Each active cell has nonnegative shares across its ports and their stencils that sum to one. Supply zero volume for inactive cells.
- Only equality of the voxel volumes and their positivity are needed to move the division. Equality with the cap is allowed. The proof uses real arithmetic.
- The replay uses one active cell, one nearest-voxel port and a 2 × 2 × 2 grid. The decision applies to one growth half-step. Physical displacement of exterior fluid and the accuracy of a chosen dilution limit are separate questions.
- The [moving footprint](moving-voxel-limit.md) and [port order](port-order-limit.md) have separate comparisons.

## Lean proof

**Proved**

- [CellsProofs.Tissue.VoxelVolumeFraction.assigned_total](../CellsProofs/Tissue/VoxelVolumeFraction.lean#L18)
- [CellsProofs.Tissue.VoxelVolumeFraction.peak_fraction](../CellsProofs/Tissue/VoxelVolumeFraction.lean#L27)
- [CellsProofs.Tissue.VoxelVolumeFraction.admit_iff](../CellsProofs/Tissue/VoxelVolumeFraction.lean#L33)

Direct proof subject `cells.operator.cell_growth@1`

Proof sources [Imported Mathlib Finset.sum_comm generated from prod_comm](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Sigma.lean#L117) · [Imported Mathlib Finset.sum_mul](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L48) · [Imported Mathlib division of a finite supremum by a positive constant](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Finset.lean#L52) · [Imported Mathlib upper bound on a finite supremum](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L721) · [Imported Mathlib positive-denominator inequality](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1072)

## Numerical comparison

**Checked.** D563 matched all 60 decisions and all 60 reported fractions. D512 and D513 repeated the 60/60 volume-limit decisions across NumPy and four compiled CPU JAX modes. On D505, `--voxel-cap` passed 60/60 decisions and 60/60 rounded fractions across NumPy and four compiled CPU JAX modes. Both storage modes admitted equality at 3/32 and refused one ULP above 0.10. Every refusal preserved the input state byte for byte. Without the barrier the scalar control still missed four decisions per fixed-denominator mode. [D503 failure](../PROGRESS.md#d503-voxel-limit)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.cell_growth@1`, `cells.operator.continuum_field_exchange@1`

[Compensated voxel volumes](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/cell_growth.py#L738) · [Acceptance test](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/cell_growth.py#L856) · [Maximum fraction readout](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/cell_growth.py#L931) · [Growth half step](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/cell_growth.py#L1496) · [Field operator](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/continuum_field_exchange.py#L3513) · [Grounded fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_pump_composite_writers.py#L258) · [Volume assignment and fraction limit](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Tissue/VoxelVolumeFraction.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/cell_growth_accounting.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.cell_growth@1`, `cells.operator.continuum_field_exchange@1`

[Cell shares across ports](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L640) · [Both grid storage modes](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L930) · [JAX denominator barrier](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L962) · [Largest assigned volume divided once](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L964) · [Initial fraction check](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L1053) · [Half-step cap](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L1618) · [Refusal and state selection](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L1638) · [Compensated cap test](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L855) · [Storage declaration](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/continuum_field_exchange.py#L909) · [Common voxel volume](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/continuum_field_exchange.py#L477) · [Grid fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_pump_composite_writers.py#L258) · [Volume assignment and fraction limit](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/CellsProofs/Tissue/VoxelVolumeFraction.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/checks/cell_growth_accounting.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint bcf328e22e6b](https://github.com/Eidosoma/Cells/commit/bcf328e22e6b771d319aae0f879741d3790577c3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.cell_growth@1`, `cells.operator.continuum_field_exchange@1`

[Cell shares across ports](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L637) · [Both grid storage modes](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L660) · [JAX denominator barrier](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L679) · [Largest assigned volume divided once](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L680) · [Initial fraction check](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L734) · [Half-step cap](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L1269) · [Refusal and state selection](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L1290) · [State validity](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/cell_growth.py#L1319) · [Storage declaration](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/continuum_field_exchange.py#L900) · [Common voxel volume](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/src/cells/operators/continuum_field_exchange.py#L473) · [Grid fixture](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/tests/unit/test_pump_composite_writers.py#L258) · [Volume assignment and fraction limit](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/VoxelVolumeFraction.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/cell_growth_accounting.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#d505-growth)

[Tested engine 6c43294ddd3b](https://github.com/Eidosoma/Cells/commit/6c43294ddd3bea7546c95227ff7fa4fbc21b6987) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Open.** A concentration field and cell volumes measured at known local packing fractions would help determine where ignoring fluid displacement changes the predicted concentrations.

**Unit** Cell volume per voxel volume, dimensionless

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
