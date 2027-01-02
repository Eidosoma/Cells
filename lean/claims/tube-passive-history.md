<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Flow reversal can cancel accumulated rounding errors in the final stock

Over a passive transport history, the stock change is the signed port total plus the sum of local settlement errors. The largest concentration error at each prefix is bounded by the initial maximum plus the sum of the local concentration defects. A debit and credit rounded to different grids can add one tick to the total at every step. In the two-chamber example, settling each common packet exactly keeps both rounded concentrations constant through any admissible sequence of reversals.

## Assumptions

- Use the same finite set of pools and liquid weights for the two concentration histories. A row may collect several inflows and the donor may change on each step. Endpoint volumes V are positive. Retained and transferred weights are nonnegative and sum to at most V in each row.
- At a step with old errors eᵢ, the local bound δ covers |V e′ − Σwᵢeᵢ|/V, including errors in inlet amounts, weights and division. If Σwᵢ ≤ rV, inherited error E contributes at most rE. A fixed E suffices when δ ≤ (1 − r)E. The replay measures these defects after each step.
- For the tick result the donor settles in integers and the receiver in even integers, both to nearest. The common packet lies strictly between an odd tick and the next half tick. The proof imposes these conditions explicitly.
- The host replay prescribes flows with no reactions. Amounts are in amol, volumes in pL and concentrations in µM. The debit cap limits gross withdrawal on one step. It supplies no global rounding tolerance.
- For the exact packet result start each chamber at 1 amol in 3 pL. For each net transfer x to the right assume |x| < 2 pL and volumes 3 ± x. Let c = 6004799503160661/2⁵⁴ µM. Concentrations within 2⁻⁵⁵ µM of c round to c. When both read c, a signed liquid step d moves d/4 and dc/4 amol with exact stock updates.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeHistory.row_bound](../CellsProofs/Tissue/TubeHistory.lean#L21)
- [CellsProofs.Tissue.TubeHistory.prefix_bound](../CellsProofs/Tissue/TubeHistory.lean#L41)
- [CellsProofs.Tissue.TubeHistory.refresh_bound](../CellsProofs/Tissue/TubeHistory.lean#L66)
- [CellsProofs.Tissue.TubeHistory.ledger](../CellsProofs/Tissue/TubeHistory.lean#L76)
- [CellsProofs.Tissue.TubeHistory.unequal_grids](../CellsProofs/Tissue/TubeHistory.lean#L92)
- [CellsProofs.Tissue.TubeHistory.constant_drift](../CellsProofs/Tissue/TubeHistory.lean#L110)
- [CellsProofs.Tissue.TubeHistory.packet_interval](../CellsProofs/Tissue/TubeHistory.lean#L134)
- [CellsProofs.Tissue.TubeHistory.exact_history](../CellsProofs/Tissue/TubeHistory.lean#L144)

Proof sources [Local proof of the prefix estimate, cancellation and unequal-grid drift](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Tissue/TubeHistory.lean) · [Imported Mathlib Finset.abs_sum_le_sum_abs for the inherited error](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234-L236) · [Imported Mathlib Finset.sum_range_sub, the additive version of prod_range_div, for stock differences](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L862-L865) · [Local rounding interval and exact packet induction](https://github.com/Eidosoma/Cells/blob/86575852445e17c4a80bf607cac96c88b68b31e1/lean/CellsProofs/Tissue/TubeHistory.lean) · [Imported Mathlib lt_div_iff₀ and div_lt_iff₀ for positive chamber volumes](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1076-L1081)

Uses [Transport in equal-volume core and rim layers](tube-layer-carriage.md)

## Numerical comparison

**Failed.** Default settlement on [D610](../PROGRESS.md#d610-history) and [D614](../PROGRESS.md#d614-history) passed 11,715/14,354 steps. With exact packet settlement throughout, all 14,354 steps passed, including 462 reloads. The four round trips met the exact packet identities on all 14,338 steps. Both modes passed the 16-step junction.

The [D607](../PROGRESS.md#d607-history) and [D609](../PROGRESS.md#d609-history) default replays passed all 16 junction steps and all round trips up to 2,048 steps per leg. With 4,096 per leg only 5,553/8,192 prefixes met the 2 × 10⁻¹³ relative test on ports, amounts and concentrations. The receiving concentration first missed at step 2,777. Peak relative error reached 2.91 × 10⁻¹³ despite a maximum debit below 1.07 × 10⁻⁵. Each forward step added one tick of 2⁻⁵³ amol. Reversal erased the full stock error. The [defect bound](../docs/EXAMPLES.md#tube-history) held at every prefix.

**Engine**

[Signed volume rates](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L212-L223) · [Exact input ratios](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L43-L48) · [Rounded packets, concentration and gross reserves](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_transport.py#L77-L122) · [Settlement from the individual packets](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_transport.py#L165-L183) · [Endpoint volumes, layer packets and concentration readout](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_transport.py#L269-L373) · [Relative tolerance without an absolute floor](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_drain.py#L16-L18) · [Exact packet history and stock balance](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/CellsProofs/Tissue/TubeHistory.lean) · [Internal cancellation and single-step bound](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/CellsProofs/Tissue/TubeTransport.lean) · [D614 CPU commands and interpretation](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/docs/CPU_REPLAYS.md#d614) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_history.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/PROGRESS.md#d614-history)

[Tested engine d040b9ea7e9e](https://github.com/Eidosoma/Cells/commit/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) · [Evidence checkpoint 1e874615736e](https://github.com/Eidosoma/Cells/commit/1e874615736eca076885d3bec18e0b8317ea86c3)

**Engine**

[Signed volume rates](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_network.py#L212-L223) · [Exact input ratios](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_network.py#L43-L48) · [Rounded packets, concentration and gross reserves](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_transport.py#L77-L122) · [Settlement from the individual packets](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_transport.py#L165-L183) · [Endpoint volumes, layer packets and concentration readout](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_transport.py#L269-L373) · [D610 CPU commands and interpretation](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/docs/CPU_REPLAYS.md#d610) · [Relative tolerance without an absolute floor](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_drain.py#L16-L18) · [Exact packet history and stock balance](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/CellsProofs/Tissue/TubeHistory.lean) · [Internal cancellation and single-step bound](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/CellsProofs/Tissue/TubeTransport.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_history.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/PROGRESS.md#d610-history)

[Tested engine 97dbe70e050b](https://github.com/Eidosoma/Cells/commit/97dbe70e050bdad1c8cfe025395ed735f0c14312) · [Evidence checkpoint 4139f6ffea16](https://github.com/Eidosoma/Cells/commit/4139f6ffea1683b96ec6c9e338add0d4dbd973e1)

**Engine**

[Signed volume flow](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/models/tube_network.py#L194-L219) · [Product and gross withdrawals](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/models/tube_transport.py#L75-L161) · [Mixed pools, layer transfer and settlement](https://github.com/Eidosoma/Cells/blob/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073/src/cells/models/tube_transport.py#L172-L352) · [Prefix bounds, stock ledger and unequal amount spacings](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Tissue/TubeHistory.lean) · [Internal cancellation and single-step bound](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/CellsProofs/Tissue/TubeTransport.lean) · [Shared concentration and amount tolerance](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/tube_drain.py#L16-L18) · [D607 commands and interpretation](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/docs/CPU_REPLAYS.md#d607) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/checks/tube_history.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/cbf5594b521ddb9821a19d00ad36101ca4740988/lean/PROGRESS.md#d607-history)

[Tested engine dd6ebaa24ae2](https://github.com/Eidosoma/Cells/commit/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) · [Evidence checkpoint cbf5594b521d](https://github.com/Eidosoma/Cells/commit/cbf5594b521ddb9821a19d00ad36101ca4740988)

**Engine**

[Signed volume flow](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/models/tube_network.py#L194-L219) · [Product and gross withdrawals](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/models/tube_transport.py#L75-L161) · [Mixed pools, layer transfer and settlement](https://github.com/Eidosoma/Cells/blob/aaadb9fa568e1e4b9940510782acf62ff94c61fd/src/cells/models/tube_transport.py#L172-L352) · [Prefix bounds, stock ledger and unequal amount spacings](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/CellsProofs/Tissue/TubeHistory.lean) · [Internal cancellation and single-step bound](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/CellsProofs/Tissue/TubeTransport.lean) · [Shared concentration and amount tolerance](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/checks/tube_drain.py#L16-L18) · [D609 commands and interpretation](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/docs/CPU_REPLAYS.md#d609) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/checks/tube_history.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9e63449a9e6dadfe28daf505746caedff3031f96/lean/PROGRESS.md#d609-history)

[Tested engine aaadb9fa568e](https://github.com/Eidosoma/Cells/commit/aaadb9fa568e1e4b9940510782acf62ff94c61fd) · [Evidence checkpoint 9e63449a9e6d](https://github.com/Eidosoma/Cells/commit/9e63449a9e6dadfe28daf505746caedff3031f96)

## Biological evidence

**Open.** Measure concentrations, volumes and transferred tracer amounts in the same two chambers through a reversal, including the point of maximum displacement. The tick drift is a numerical effect.

**Unit** µM, pL and amol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
