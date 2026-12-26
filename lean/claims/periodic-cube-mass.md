<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Mean depletion in shared and focal periodic fields

The uniform mode records the initial mean deficit plus cumulative withdrawal divided by volume. For a focal field, adding each reference total minus the local withdrawal once recovers the reference mean. After a zero-withdrawal step the peer correction can be folded into the uniform mode in real arithmetic. The decoded mean error equals the coefficient error divided by √V. With V = 1.25 µm³ and 300 zmol withdrawn from a zero initial deficit, every single binary64 coefficient misses the mean of 240 µM by more than 10⁻¹⁴ µM under exact decoding. Separately, rounding the withdrawal history before adding the initial inventory can erase a representable final deficit larger than the audit tolerance.

## Assumptions

- The volume is positive, the uniform basis value is the reciprocal square root of volume, and its averaging and decay factors both equal one.
- Sum all bodies per interval in shared mode, or only the local body in focal mode. In matched mode the reference total and local withdrawal cover the same intervals.
- Resetting the short-lag history requires zero last withdrawal and zero last peer difference. Regrouping exact terms alone gives no bitwise restart guarantee.
- For the export bound, any coefficient in [256, 512) is an integer multiple of 2⁻⁴⁴. The decoder divides by the exact positive √V. Actual binary64 decoding adds a separate rounding step.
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

Proof sources [Imported Mathlib Real.exp_zero for the uniform mode](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L197) · [Local withdrawal sum and peer correction](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L98) · [Imported Mathlib sq_lt_sq₀ to compare the squared interval endpoints](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L666) · [Local coefficient error identity and spacing counterexample](https://github.com/Eidosoma/Cells/blob/318b18eed42999f4f68fcc5106a959c9363c5f85/lean/CellsProofs/Tissue/PeriodicContact.lean#L152) · [Local proof of cancellation after rounding the history subtotal](https://github.com/Eidosoma/Cells/blob/c20c4c8117efbba8db9dac537659d3d13bcbdcc8/lean/CellsProofs/Tissue/PeriodicContact.lean#L187)

Uses [Symmetry and memory of periodic cube contacts](periodic-cube-response.md)

## Numerical comparison

**Open.** Run checks/periodic_cube.py with --mass, --restart, --export and --initial separately on a published periodic contact implementation. Compare the signed withdrawal history, spectrum-only restoration and full-state continuation. Check whether the audit accepts the nearest coefficient and rejects separate errors in the coefficient and meter. With nonzero initial inventory, require the correct residual and rejection of a planted zero.

## Biological evidence

**Open.** Record individual withdrawals and the independent chamber-wide inventory on the same time grid. Matched peer totals must be identified separately.

**Unit** zmol and µM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
