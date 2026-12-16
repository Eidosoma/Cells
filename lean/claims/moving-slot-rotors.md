<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Integer rotor shares at division

For N rotors and fraction r, allocate floor(r N) and the remainder. The counts sum to N and both are positive exactly when 1 ≤ r N < N. A shift across an integer cutoff changes the split while preserving the total.

## Assumptions

- Integer mode with a nonnegative integer count and a supplied share in [0, 1]. The two positive-count requirement applies when nonmotile daughters are disallowed.
- The proof is over real quotas. In the comparison, multiplication of the binary64 fractions by 2 or 4 is exact. The test gives no general guarantee for rounded products with other counts.

## Lean proof

**Proved**

- [CellsProofs.Tissue.MovingSlotDivision.rotor_allocation](../CellsProofs/Tissue/MovingSlotDivision.lean#L66)
- [CellsProofs.Tissue.MovingSlotDivision.shifted_quota](../CellsProofs/Tissue/MovingSlotDivision.lean#L81)
- [CellsProofs.Tissue.MovingSlotDivision.four_rotors](../CellsProofs/Tissue/MovingSlotDivision.lean#L92)

Direct proof subject `cells.operator.moving_slot_division@1`

Proof sources [Mathlib natural floor bounds and characterization, imported and specialized](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Floor/Semiring.lean#L35) · [Mathlib real floor structure, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Archimedean.lean#L30)

## Numerical comparison

**Failed.** On D512 and D513 the 10⁻¹² shift before flooring changes 16 of 48 kernel decisions or allocations. The D512 compiled runner and D513 live session accept both below-half witnesses. With two rotors it accepts (1, 1) where (0, 2) should trigger refusal. With four it assigns (2, 2) instead of (1, 3).

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.moving_slot_division@1`

[Declared integer rule](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/docs/library/cells/operators/operator.moving_slot_division%401.md#L115) · [Integer quota and motility](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1414) · [Event callback](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1460) · [Compiled fixture](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/tests/unit/test_rotary_load_restart.py#L4914) · [Window driver](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/execution/windows.py) · [Exact comparison](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/CellsProofs/Tissue/MovingSlotDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/checks/moving_slot_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/bcf328e22e6b771d319aae0f879741d3790577c3/lean/PROGRESS.md#d513-replay)

[Tested engine 80b91d5ee0bc](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) · [Evidence checkpoint bcf328e22e6b](https://github.com/Eidosoma/Cells/commit/bcf328e22e6b771d319aae0f879741d3790577c3)

## Biological evidence

**Open.** Number of assembled motors inherited by each daughter, given the predivision total

**Unit** rotors

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
