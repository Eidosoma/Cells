<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Integer rotor shares at division

For N rotors and fraction r, allocate floor(r N) and the remainder. The counts sum to N and both are positive exactly when 1 ≤ r N < N. A shift across an integer cutoff changes the split while preserving the total. Under the rounding assumptions, subtract one from the rounded product’s floor exactly when the product rounds to an integer from below.

## Assumptions

- Integer mode with a nonnegative integer count and a supplied share in [0, 1]. The two positive-count requirement applies when nonmotile daughters are disallowed.
- The exact comparison treats the stored binary64 share as a real number. The product is exact for counts 2 and 4. Other counts can round across a cutoff.
- For the correction, the rounded quota lies in [0, N] and is at least as close to the exact quota as any integer in that interval. At integer products the remainder must determine whether the exact quota is smaller.

## Lean proof

**Proved**

- [CellsProofs.Tissue.MovingSlotDivision.rotor_allocation](../CellsProofs/Tissue/MovingSlotDivision.lean#L66)
- [CellsProofs.Tissue.MovingSlotDivision.shifted_quota](../CellsProofs/Tissue/MovingSlotDivision.lean#L81)
- [CellsProofs.Tissue.MovingSlotDivision.four_rotors](../CellsProofs/Tissue/MovingSlotDivision.lean#L92)
- [CellsProofs.Tissue.MovingSlotDivision.floor_from_product](../CellsProofs/Tissue/MovingSlotDivision.lean#L101)
- [CellsProofs.Tissue.MovingSlotDivision.three_rotors](../CellsProofs/Tissue/MovingSlotDivision.lean#L138)

Direct proof subject `cells.operator.moving_slot_division@1`

Proof sources [Mathlib natural floor bounds and characterization, imported and specialized](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Floor/Semiring.lean#L35) · [Mathlib real floor structure, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Archimedean.lean#L30) · [Mathlib Nat.floor_eq_iff and Nat.lt_floor_add_one, specialized locally to the product correction](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Floor/Semiring.lean#L47-L62)

## Numerical comparison

**Checked.** D563 passed the 48 rotor and 32 precision cases. Each of five modes matched 6,607 exact floors. Window and live replays remain at D534. D534 passed all 48 rotor cases, 32 precision cases, two compiled windows and six live sessions. Just below one half, the two-rotor division refused and the four-rotor division gave (1, 3). On D513 both were accepted as equal splits. The engine floor helper matched the exact floors of 6,607 rational products in each of five arithmetic modes. Flooring the rounded products alone missed 1,193 cases.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Product split](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/cell_growth.py#L671) · [Integer floor](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/moving_slot_division.py#L2120) · [Rotor assignment](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/moving_slot_division.py#L2480) · [Rotor fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_rotary_load_restart_part9.py#L14) · [Restart helper](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_rotary_load_restart.py) · [Two-slot fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_pump_composite_writers.py#L1376) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Declared integer rule](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/docs/library/cells/operators/operator.moving_slot_division%401.md#L115) · [Product remainder](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/cell_growth.py#L677) · [Floor correction](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2086) · [Integer quota and motility](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2433) · [Event callback](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2479) · [Compiled fixture](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/tests/unit/test_rotary_load_restart_part9.py#L14) · [Fixture dispatch](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/tests/unit/test_rotary_load_restart.py#L729) · [Live preflight](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/execution/live_session.py#L4899) · [Window driver](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/execution/windows.py#L308) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-division)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Declared integer rule](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/docs/library/cells/operators/operator.moving_slot_division%401.md#L115) · [Integer quota and motility](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1414) · [Event callback](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1460) · [Compiled fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_rotary_load_restart.py#L4914) · [Window driver](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/execution/windows.py) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint 2dcceb1611d6](https://github.com/Eidosoma/Cells/commit/2dcceb1611d6a63b8a52aa9b208b2544ac542618)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Declared integer rule](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/docs/library/cells/operators/operator.moving_slot_division%401.md#L115) · [Integer quota and motility](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1414) · [Event callback](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1460) · [Compiled fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_rotary_load_restart.py#L4914) · [Count cap](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/kinds/transporter.py#L2429) · [Product and signed remainder](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L677) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2dcceb1611d6a63b8a52aa9b208b2544ac542618/lean/PROGRESS.md#d513-rotor-products)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint 2dcceb1611d6](https://github.com/Eidosoma/Cells/commit/2dcceb1611d6a63b8a52aa9b208b2544ac542618)

## Biological evidence

**Open.** Number of assembled motors inherited by each daughter, given the predivision total

**Unit** rotors

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
