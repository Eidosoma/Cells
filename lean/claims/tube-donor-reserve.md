<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Gross withdrawal limits before credits

In exact arithmetic, changing the order of withdrawal packets preserves the reserve decision. A donor that passes the check retains at least the specified fraction of its old stock after credits. Each paired local transfer cancels in the total across all counted pools.

## Assumptions

- The gross debit sums outward packets from the old state. Check liquid against old volume and each solute against its own old amount. Incoming credits are nonnegative.
- The cap is the maximum fraction that can leave, between zero and one. A cap of one permits exact depletion. Local transfers use the same molecular units on both sides.
- The order proof applies to an unchanged multiset of packet values. Binary64 additions may round before the test.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeTransport.reserve_order](../CellsProofs/Tissue/TubeTransport.lean#L95)
- [CellsProofs.Tissue.TubeTransport.reserve_floor](../CellsProofs/Tissue/TubeTransport.lean#L100)
- [CellsProofs.Tissue.TubeTransport.local_total](../CellsProofs/Tissue/TubeTransport.lean#L107)

Proof sources [Imported Mathlib List.Perm.sum_eq via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Cells finite transfer cancellation](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Accounting/Transfer.lean#L53) · [Local donor bound](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeTransport.lean#L95)

Uses [Only boundary transfers change a region’s inventory during transport](transfer-inventory.md)

## Numerical comparison

**Open.** The [debits section](../checks/tube_network.py) uses exact fractions of the binary64 inputs to score each permutation at and around the cap. The probes separate a reaction, axial exchange at zero concentration and a local partition. A published engine replay is pending.

## Biological evidence

**Open.** The numerical cap is a step safeguard. Physical transport would require simultaneous observations of old stock and gross outflow, with credits recorded separately.

**Unit** pL or amol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
