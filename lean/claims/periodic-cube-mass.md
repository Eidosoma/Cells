<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Mean depletion in shared and focal periodic fields

The uniform mode records the initial mean deficit plus cumulative withdrawal divided by volume. The peer correction replaces local uptake by the matched total. After a zero-withdrawal step it can be folded into the uniform mode in real arithmetic. Rounding the history before adding the initial inventory can erase a representable residual. Even with an exact inventory, a single binary64 word can miss a 10⁻¹⁴ µM target in either the decoded spectrum or the reported mean. If the internal mean is within e of the exact mean, reporting a nearest word adds at most 2e to the minimum achievable absolute error. A single reading can correspond to two inventories more than twice the tolerance apart. At sufficiently large scales even two unscaled binary64 words cannot always encode the inventory to that tolerance. For the initial spectrum and a signed withdrawal history, an exact comparison of signed squares identifies which adjacent meter reading is closer.

## Assumptions

- The volume is positive, the uniform basis value is the reciprocal square root of volume, and its averaging and decay factors both equal one.
- Sum all bodies per interval in shared mode, or only the local body in focal mode. In matched mode the reference total and local withdrawal cover the same intervals.
- Resetting the short-lag history requires zero last withdrawal and zero last peer difference. Regrouping exact terms alone gives no bitwise restart guarantee.
- For either readout, coefficients or meter values in [256, 512) are integer multiples of 2⁻⁴⁴. Start with zero deficit and withdraw 300 zmol. At 1.25 µm³ even exact division of the stored coefficient by √V misses 240 µM by more than 10⁻¹⁴ µM. At 1.125 µm³ the meter alone misses 800/3 µM by at least 2⁻⁴⁴/3 µM.
- For the cancellation example, V = 1 µm³, initial deficit = 512 µM and withdrawals = [−512, x] zmol with 10⁻¹⁴ < x < 2⁻⁴⁵. The rounded subtotal is at least as close as −512 and lies on the 2⁻⁴⁴ lattice in [−512, −256).
- Compare the distance from the reported word to the internal estimate with the distance from the reference word to the same estimate. Either nearest choice is allowed at an exact tie. This gives a necessary bound on the readout and cannot certify the hidden accumulator.
- The unit cube starts with zero deficit. A nearest reading in [512, 1024) µM lies on the 2⁻⁴³ grid. The reconstruction has only that reading, without its history.
- For the history 2⁶², 256, 2⁻⁴⁵ zmol, assume every stored word of magnitude at least 256 is a multiple of 2⁻⁴⁴ and every word at least 2⁶² is a multiple of 1024. The bound allows either sign and either order.
- A 70-significant-digit decimal grid near 512 µM has step 10⁻⁶⁷. The reference limit concerns nearest rounding of the exact total to that grid. The final binary64 tie uses the even neighbor.
- V is positive, a is the initial uniform coefficient, q is the exact signed withdrawal sum and b is a comparison boundary. The signed-square test uses exact arithmetic and the positive square root of V. The driver checks that the two candidate words are adjacent and bracket the mean.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PeriodicContact.zero_sum](../CellsProofs/Tissue/PeriodicContact.lean#L98)
- [CellsProofs.Tissue.PeriodicContact.mean_balance](../CellsProofs/Tissue/PeriodicContact.lean#L111)
- [CellsProofs.Tissue.PeriodicContact.peer_sum](../CellsProofs/Tissue/PeriodicContact.lean#L121)
- [CellsProofs.Tissue.PeriodicContact.matched_mean](../CellsProofs/Tissue/PeriodicContact.lean#L131)
- [CellsProofs.Tissue.PeriodicContact.relax](../CellsProofs/Tissue/PeriodicContact.lean#L142)
- [CellsProofs.Tissue.PeriodicContact.fold_peer](../CellsProofs/Tissue/PeriodicContact.lean#L145)
- [CellsProofs.Tissue.PeriodicContact.export_error](../CellsProofs/Tissue/PeriodicContact.lean#L152)
- [CellsProofs.Tissue.PeriodicContact.export_spacing](../CellsProofs/Tissue/PeriodicContact.lean#L162)
- [CellsProofs.Tissue.PeriodicContact.initial_cancellation](../CellsProofs/Tissue/PeriodicContact.lean#L187)
- [CellsProofs.Tissue.PeriodicContact.meter_spacing](../CellsProofs/Tissue/PeriodicContact.lean#L209)
- [CellsProofs.Tissue.PeriodicContact.meter_rounding_bound](../CellsProofs/Tissue/PeriodicContact.lean#L227)
- [CellsProofs.Tissue.PeriodicContact.meter_midpoint](../CellsProofs/Tissue/PeriodicContact.lean#L242)
- [CellsProofs.Tissue.PeriodicContact.meter_alias](../CellsProofs/Tissue/PeriodicContact.lean#L258)
- [CellsProofs.Tissue.PeriodicContact.inventory_pair_floor](../CellsProofs/Tissue/PeriodicContact.lean#L290)
- [CellsProofs.Tissue.PeriodicContact.meter_decimal_limit](../CellsProofs/Tissue/PeriodicContact.lean#L320)
- [CellsProofs.Tissue.PeriodicContact.meter_cut](../CellsProofs/Tissue/PeriodicContact.lean#L345)
- [CellsProofs.Tissue.PeriodicContact.meter_neighbors](../CellsProofs/Tissue/PeriodicContact.lean#L372)

Proof sources [Imported Mathlib Real.exp_zero for the uniform mode](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L197) · [Local withdrawal sum and peer correction](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L98) · [Imported Mathlib sq_lt_sq₀ to compare the squared interval endpoints](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L666) · [Local coefficient error identity and spacing counterexample](https://github.com/Eidosoma/Cells/blob/318b18eed42999f4f68fcc5106a959c9363c5f85/lean/CellsProofs/Tissue/PeriodicContact.lean#L152) · [Local proof of cancellation after rounding the history subtotal](https://github.com/Eidosoma/Cells/blob/c20c4c8117efbba8db9dac537659d3d13bcbdcc8/lean/CellsProofs/Tissue/PeriodicContact.lean#L187) · [Local lower bound on single-word meter error](https://github.com/Eidosoma/Cells/blob/412f8c4cbd62dfc5a58855bceec19f018e723986/lean/CellsProofs/Tissue/PeriodicContact.lean#L209) · [Imported Mathlib dist_triangle for the two rounding comparisons](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/MetricSpace/Pseudo/Defs.lean#L188) · [Local bound for the reported mean and exact midpoint examples](https://github.com/Eidosoma/Cells/blob/2edab9fa8ed685e5c7881e0ee06945b0a707d820/lean/CellsProofs/Tissue/PeriodicContact.lean#L227) · [Local proof of ambiguity from a single meter reading](https://github.com/Eidosoma/Cells/blob/65a3f292ecd21f59afce9abdbda30dc524c364c2/lean/CellsProofs/Tissue/PeriodicContact.lean#L258) · [Local lower bound for an inventory stored in two words](https://github.com/Eidosoma/Cells/blob/65a3f292ecd21f59afce9abdbda30dc524c364c2/lean/CellsProofs/Tissue/PeriodicContact.lean#L290) · [Imported Mathlib StrictMono.le_iff_le for signed-square order](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Order/Monotone/Basic.lean#L384) · [Imported Mathlib sq_le_sq for the nearer of two readings](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Abs.lean#L104) · [Local proof of the decimal reference limit](https://github.com/Eidosoma/Cells/blob/e46240c4ab855431a65bef31e0538d17c9960f46/lean/CellsProofs/Tissue/PeriodicContact.lean#L320) · [Local comparison of the mean with a rational boundary](https://github.com/Eidosoma/Cells/blob/e46240c4ab855431a65bef31e0538d17c9960f46/lean/CellsProofs/Tissue/PeriodicContact.lean#L345) · [Local equivalence between the boundary test and nearest reading](https://github.com/Eidosoma/Cells/blob/e46240c4ab855431a65bef31e0538d17c9960f46/lean/CellsProofs/Tissue/PeriodicContact.lean#L372)

Uses [Symmetry and memory of periodic cube contacts](periodic-cube-response.md)

## Numerical comparison

**Failed.** On D567 all 40 ordinary cases passed, including 36 inventory, output and restart checks. Near a midpoint the meter and audit agreed with exact rounding in 30 of 42 cases. All 42 decoded inventories met the absolute tolerance. When supplied both neighboring readings separately, the audit selected the nearest one in 24 of 42 zero-initial tests and 42 of 54 signed initial-coefficient tests. Separately, 18 of 30 stored pairs met 10⁻¹⁴ µM in the extreme storage test. The engine checks reported words and accepted all 30. These CPU resolution tests leave the exact mass identity intact.

**Engine**

[Compensated addition](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L170) · [Withdrawal](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1092) · [Spectrum export](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1199) · [Initial spectrum](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1226) · [Stored amount words](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1254) · [Reported mean](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1326) · [Conservation check](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1356) · [Reference precision](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1462) · [Initial inventory](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1474) · [Meter rounding](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1480) · [Retained modes and inventory identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/periodic_cube.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-periodic-mass)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

## Biological evidence

**Open.** Record individual withdrawals and the independent chamber-wide inventory on the same time grid. Matched peer totals must be identified separately.

**Unit** zmol and µM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
