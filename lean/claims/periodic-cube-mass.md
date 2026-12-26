<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Mean depletion in shared and focal periodic fields

The uniform mode records the initial mean deficit plus cumulative withdrawal divided by volume. The peer correction replaces local uptake by the matched total. After a zero-withdrawal step it can be folded into the uniform mode in real arithmetic. Rounding the history before adding the initial inventory can erase a representable residual. Even with an exact inventory, a single binary64 word can miss a 10⁻¹⁴ µM target in either the decoded spectrum or the reported mean.

## Assumptions

- The volume is positive, the uniform basis value is the reciprocal square root of volume, and its averaging and decay factors both equal one.
- Sum all bodies per interval in shared mode, or only the local body in focal mode. In matched mode the reference total and local withdrawal cover the same intervals.
- Resetting the short-lag history requires zero last withdrawal and zero last peer difference. Regrouping exact terms alone gives no bitwise restart guarantee.
- For either readout, coefficients or meter values in [256, 512) are integer multiples of 2⁻⁴⁴. Start with zero deficit and withdraw 300 zmol. At 1.25 µm³ even exact division of the stored coefficient by √V misses 240 µM by more than 10⁻¹⁴ µM. At 1.125 µm³ the meter alone misses 800/3 µM by at least 2⁻⁴⁴/3 µM.
- For the cancellation example, V = 1 µm³, initial deficit = 512 µM and withdrawals = [−512, x] zmol with 10⁻¹⁴ < x < 2⁻⁴⁵. The rounded subtotal is at least as close as −512 and lies on the 2⁻⁴⁴ lattice in [−512, −256).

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

Proof sources [Imported Mathlib Real.exp_zero for the uniform mode](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L197) · [Local withdrawal sum and peer correction](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L98) · [Imported Mathlib sq_lt_sq₀ to compare the squared interval endpoints](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L666) · [Local coefficient error identity and spacing counterexample](https://github.com/Eidosoma/Cells/blob/318b18eed42999f4f68fcc5106a959c9363c5f85/lean/CellsProofs/Tissue/PeriodicContact.lean#L152) · [Local proof of cancellation after rounding the history subtotal](https://github.com/Eidosoma/Cells/blob/c20c4c8117efbba8db9dac537659d3d13bcbdcc8/lean/CellsProofs/Tissue/PeriodicContact.lean#L187) · [Local lower bound on single-word meter error](https://github.com/Eidosoma/Cells/blob/412f8c4cbd62dfc5a58855bceec19f018e723986/lean/CellsProofs/Tissue/PeriodicContact.lean#L209)

Uses [Symmetry and memory of periodic cube contacts](periodic-cube-response.md)

## Numerical comparison

**Open.** Run checks/periodic_cube.py with --mass, --restart, --export, --meter and --initial separately on a published periodic contact implementation. Compare signed withdrawal histories and spectrum-only restoration with full-state continuation. Test acceptance of the nearest coefficient and meter reading, rejection of planted errors and detection of a false zero after cancellation.

## Biological evidence

**Open.** Record individual withdrawals and the independent chamber-wide inventory on the same time grid. Matched peer totals must be identified separately.

**Unit** zmol and µM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
