<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Charge, voltage and work when a daughter slot activates

Each reference plus its increment recovers its assigned charge. Volume-proportional stocks plus weighted carrier corrections realize the area charge share. Each exterior plate cancels its paired charge. Daughter voltages equal the original voltage and their capacitor energies add to the original energy. The intracellular split preserves each species and has nonnegative ideal unmixing work.

## Assumptions

- One active mother, one inactive template, initially neutral pairs, fixed exterior potentials and positive capacitance proportional to area. Inactive template stocks contribute no living inventory.
- Volume and area fractions lie strictly between zero and one. Charged carrier weights sum to one. Species inventories used in logarithms stay positive.
- The ideal intracellular inequality excludes the signed exterior counter-ion work. The numerical check compares the combined work with independent endpoints.

## Lean proof

**Proved**

- [CellsProofs.Tissue.MovingSlotDivision.charge_anchors](../CellsProofs/Tissue/MovingSlotDivision.lean#L17)
- [CellsProofs.Tissue.MovingSlotDivision.cell_charges](../CellsProofs/Tissue/MovingSlotDivision.lean#L24)
- [CellsProofs.Tissue.MovingSlotDivision.exterior_plates](../CellsProofs/Tissue/MovingSlotDivision.lean#L34)
- [CellsProofs.Tissue.MovingSlotDivision.electrical_split](../CellsProofs/Tissue/MovingSlotDivision.lean#L43)
- [CellsProofs.Tissue.MovingSlotDivision.unmixing](../CellsProofs/Tissue/MovingSlotDivision.lean#L55)

Direct proof subject `cells.operator.moving_slot_division@1`

Proof sources [Imported Cells division identities for carrier charge, voltage and unmixing](../CellsProofs/Tissue/DivisionBridge.lean)

Uses [Charge carriers reconcile daughter volume and membrane shares at division](isopotential-division.md)

## Numerical comparison

**Checked.** D563 passed all 16 paired events after the change to the amount split. D512, D513 and D534 each passed all 16 events on NumPy and compiled CPU JAX. Each event checks both slots. On D534 the maximum voltage error was below 3.62 × 10⁻¹⁴ V. Total split work including exterior chloride agreed with 60-digit endpoint arithmetic within 8.50 × 10⁻²⁰ pJ.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Unmixing work](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/moving_slot_division.py#L2091) · [Split into two slots](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/moving_slot_division.py#L2127) · [Division and charge bookkeeping](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/moving_slot_division.py#L2142) · [Two-slot fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_pump_composite_writers.py#L1376) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Moving-slot event](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2096) · [Internal carriers](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2260) · [Exterior plate correction](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2289) · [Split work](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2347) · [Scheduled events](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2479) · [Grounded buffered fixture](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/tests/unit/test_pump_composite_writers.py#L1376) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-division)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Moving-slot event](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1088) · [Internal carriers](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1241) · [Exterior plate correction](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1270) · [Split work](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1328) · [Scheduled events](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1460) · [Grounded buffered fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_pump_composite_writers.py#L1376) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint 2dcceb1611d6](https://github.com/Eidosoma/Cells/commit/2dcceb1611d6a63b8a52aa9b208b2544ac542618)

## Biological evidence

**Open.** Paired intracellular and exterior charge, voltage and work across the same division

**Unit** C, V and pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
