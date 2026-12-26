<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Mean depletion in shared and focal periodic fields

The uniform mode records the initial mean deficit plus cumulative withdrawal divided by volume. For a focal field, adding each reference total minus the local withdrawal once recovers the reference mean. After a zero-withdrawal step the peer correction can be folded into the uniform mode in real arithmetic.

## Assumptions

- The volume is positive, the uniform basis value is the reciprocal square root of volume, and its averaging and decay factors both equal one.
- Sum all bodies per interval in shared mode, or only the local body in focal mode. In matched mode the reference total and local withdrawal cover the same intervals.
- Resetting the short-lag history requires zero last withdrawal and zero last peer difference. Regrouping exact terms alone gives no bitwise restart guarantee.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PeriodicContact.zero_sum](../CellsProofs/Tissue/PeriodicContact.lean#L98)
- [CellsProofs.Tissue.PeriodicContact.mean_balance](../CellsProofs/Tissue/PeriodicContact.lean#L111)
- [CellsProofs.Tissue.PeriodicContact.peer_sum](../CellsProofs/Tissue/PeriodicContact.lean#L121)
- [CellsProofs.Tissue.PeriodicContact.matched_mean](../CellsProofs/Tissue/PeriodicContact.lean#L131)
- [CellsProofs.Tissue.PeriodicContact.relax](../CellsProofs/Tissue/PeriodicContact.lean#L142)
- [CellsProofs.Tissue.PeriodicContact.fold_peer](../CellsProofs/Tissue/PeriodicContact.lean#L145)

Proof sources [Imported Mathlib Real.exp_zero for the uniform mode](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L197) · [Local withdrawal sum and peer correction](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L98)

Uses [Symmetry and memory of periodic cube contacts](periodic-cube-response.md)

## Numerical comparison

**Open.** Run checks/periodic_cube.py --mass and --restart separately on a published periodic contact implementation. The checks distinguish agreement with the signed withdrawal history, audit decisions, spectrum-only restoration and full-state continuation.

## Biological evidence

**Open.** Record individual withdrawals and the independent chamber-wide inventory on the same time grid. Matched peer totals must be identified separately.

**Unit** zmol and µM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
