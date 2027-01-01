<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Flow reversal can cancel accumulated rounding errors in the final stock

Over a passive transport history, the stock change is the signed port total plus the sum of local settlement errors. The largest concentration error at each prefix is bounded by the initial maximum plus the sum of the local concentration defects. A debit and credit rounded to different grids can add one tick to the total at every step.

## Assumptions

- Use the same finite set of pools and liquid weights for the two concentration histories. A row may collect several inflows and the donor may change on each step. Endpoint volumes V are positive. Retained and transferred weights are nonnegative and sum to at most V in each row.
- At a step with old errors eᵢ, the local bound δ covers |V e′ − Σwᵢeᵢ|/V, including errors in inlet amounts, weights and division. If Σwᵢ ≤ rV, inherited error E contributes at most rE. A fixed E suffices when δ ≤ (1 − r)E. The replay measures these defects after each step.
- For the tick result the donor settles in integers and the receiver in even integers, both to nearest. The common packet lies strictly between an odd tick and the next half tick. The proof imposes these conditions explicitly.
- The host replay prescribes flows with no reactions. Amounts are in amol, volumes in pL and concentrations in µM. The debit cap limits gross withdrawal on one step. It supplies no global rounding tolerance.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeHistory.row_bound](../CellsProofs/Tissue/TubeHistory.lean#L21)
- [CellsProofs.Tissue.TubeHistory.prefix_bound](../CellsProofs/Tissue/TubeHistory.lean#L41)
- [CellsProofs.Tissue.TubeHistory.refresh_bound](../CellsProofs/Tissue/TubeHistory.lean#L66)
- [CellsProofs.Tissue.TubeHistory.ledger](../CellsProofs/Tissue/TubeHistory.lean#L76)
- [CellsProofs.Tissue.TubeHistory.unequal_grids](../CellsProofs/Tissue/TubeHistory.lean#L92)
- [CellsProofs.Tissue.TubeHistory.constant_drift](../CellsProofs/Tissue/TubeHistory.lean#L110)

Proof sources [Local proof of the prefix estimate, cancellation and unequal-grid drift](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Tissue/TubeHistory.lean) · [Imported Mathlib Finset.abs_sum_le_sum_abs for the inherited error](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234-L236) · [Imported Mathlib Finset.sum_range_sub, the additive version of prod_range_div, for stock differences](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L862-L865)

Uses [Transport in equal-volume core and rim layers](tube-layer-carriage.md)

## Numerical comparison

**Failed.** The [D607 replay](../PROGRESS.md#d607-history) passed all 16 junction steps and all round trips up to 2,048 steps per leg. With 4,096 per leg only 5,553/8,192 prefixes met the 2 × 10⁻¹³ relative test on ports, amounts and concentrations. The receiving concentration first missed at step 2,777. Peak relative error reached 2.91 × 10⁻¹³ despite a maximum debit below 1.07 × 10⁻⁵. Each forward step added one tick of 2⁻⁵³ amol. Reversal erased the full stock error. The [defect bound](../docs/EXAMPLES.md#tube-history) held at every prefix.

**Engine**

[Signed volume flow](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/models/tube_network.py#L194-L219) · [Product and gross withdrawals](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/models/tube_transport.py#L75-L161) · [Mixed pools, layer transfer and settlement](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/models/tube_transport.py#L172-L352) · [Prefix bounds, stock ledger and unequal amount spacings](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Tissue/TubeHistory.lean) · [Internal cancellation and single-step bound](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Tissue/TubeTransport.lean) · [Shared concentration and amount tolerance](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/tube_drain.py#L16-L18) · [D607 commands and interpretation](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/docs/CPU_REPLAYS.md#d607) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/tube_history.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/PROGRESS.md#d607-history)

[Tested engine dd6ebaa24ae2](https://github.com/Eidosoma/Cells/commit/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) · [Evidence checkpoint cbf5594b521d](https://github.com/Eidosoma/Cells/commit/cbf5594b521ddb9821a19d00ad36101ca4740988)

## Biological evidence

**Open.** Measure concentrations, volumes and transferred tracer amounts in the same two chambers through a reversal, including the point of maximum displacement. The tick drift is a numerical effect.

**Unit** µM, pL and amol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
