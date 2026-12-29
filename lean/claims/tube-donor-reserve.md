<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Gross withdrawal limits before credits

In exact arithmetic, changing the order of withdrawal packets preserves the reserve decision. A donor that passes the check retains at least the specified fraction of its old stock after credits. Each paired local transfer cancels in the total across all counted pools.

The product and ratio guards are equivalent in exact arithmetic. With the binary64 inputs called 2.7, 3 and 0.9, the debit exceeds the allowed product by 2⁻⁵³. With a common integer denominator, the guard and final stock can use unrounded integer numerators. If x − t, x and x + t round to x, that rounded debit alone cannot distinguish a legal remainder from exact depletion or an overdraft.

A reserve rule that sees only u − v cannot decide the gross debit for arbitrary opposing withdrawals. Restoring min(u,v) to each one-way part recovers both withdrawals.

## Assumptions

- The gross debit sums outward packets from the old state. Check liquid against old volume and each solute against its own old amount. Incoming credits are nonnegative.
- The cap is the maximum fraction that can leave, between zero and one. A cap of one permits exact depletion. Local transfers use the same molecular units on both sides.
- The order proof applies to an unchanged multiset of packet values. Binary64 additions may round before the test.
- The ratio form requires positive stock. The product witness uses the exact rational values of the three binary64 inputs.
- Use the same positive denominator for step, rates, cap and stock. Compare products before rounding. In the last-tick example x > 0, t = x/2⁵⁴, the cap is one and the credit is fixed. The collision result assumes equality of the rounded gross amounts. Each packet and each legal final balance is separately representable in the replay.
- For the indistinguishable net flows, fix positive stock and a nonnegative cap. Opposing packets may vary independently, even when their net is zero. The cap is applied before any incoming credit.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeTransport.reserve_order](../CellsProofs/Tissue/TubeTransport.lean#L95)
- [CellsProofs.Tissue.TubeTransport.reserve_floor](../CellsProofs/Tissue/TubeTransport.lean#L100)
- [CellsProofs.Tissue.TubeTransport.local_total](../CellsProofs/Tissue/TubeTransport.lean#L107)
- [CellsProofs.Tissue.TubeCycle.cap_forms](../CellsProofs/Tissue/TubeCycle.lean#L165)
- [CellsProofs.Tissue.TubeCycle.cap_witness](../CellsProofs/Tissue/TubeCycle.lean#L170)
- [CellsProofs.Tissue.TubeTransport.charge_scaled](../CellsProofs/Tissue/TubeTransport.lean#L220)
- [CellsProofs.Tissue.TubeTransport.charge_guard](../CellsProofs/Tissue/TubeTransport.lean#L229)
- [CellsProofs.Tissue.TubeTransport.charge_settle](../CellsProofs/Tissue/TubeTransport.lean#L239)
- [CellsProofs.Tissue.TubeTransport.charge_order](../CellsProofs/Tissue/TubeTransport.lean#L249)
- [CellsProofs.Tissue.TubeTransport.rounded_gross_collision](../CellsProofs/Tissue/TubeTransport.lean#L260)
- [CellsProofs.Tissue.TubeTransport.last_tick](../CellsProofs/Tissue/TubeTransport.lean#L276)
- [CellsProofs.Tissue.TubeTransport.gross_from_net](../CellsProofs/Tissue/TubeTransport.lean#L344)
- [CellsProofs.Tissue.TubeTransport.reserve_not_from_net](../CellsProofs/Tissue/TubeTransport.lean#L368)

Proof sources [Imported Mathlib List.Perm.sum_eq via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Cells finite transfer cancellation](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Accounting/Transfer.lean#L53) · [Local donor bound](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeTransport.lean#L95) · [Local proof of exact cap and a rounded product witness](https://github.com/Eidosoma/Cells/blob/3c465b0cffc4684d7f770d09139bd2ce213b094e/lean/CellsProofs/Tissue/TubeCycle.lean#L164) · [Imported Mathlib div_le_iff₀ for the positive stock ratio](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1072) · [Local proof of integer reserve and settlement rules](https://github.com/Eidosoma/Cells/blob/2cf9601ff2408368736532b7cdfd20a633a690e6/lean/CellsProofs/Tissue/TubeTransport.lean#L220) · [Local proof of indistinguishable rounded debits and a one-tick remainder](https://github.com/Eidosoma/Cells/blob/2cf9601ff2408368736532b7cdfd20a633a690e6/lean/CellsProofs/Tissue/TubeTransport.lean#L260) · [Imported Mathlib List.sum_map_mul_left and List.sum_map_mul_right for scaled packet sums](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/List.lean#L77) · [Imported Mathlib Int.cast_list_sum for exact conversion of the total](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L346) · [Local gross withdrawal reconstruction and impossibility of a test using only net flow](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Tissue/TubeTransport.lean#L295)

Uses [Only boundary transfers change a region’s inventory during transport](transfer-inventory.md)

## Numerical comparison

**Open.** The [debits section](../checks/tube_network.py) uses exact fractions of the binary64 inputs to score each permutation at and around the cap. The probes separate a reaction, axial exchange at zero concentration and a local partition. A published engine replay is pending. The [products check](../PROGRESS.md#fr67-cycle) tests both the reaction and axial paths on either side of the exact product. The [remainder check](../PROGRESS.md#tube-remainders) compares every pool after admission and requires refusal before credit for a one-tick overdraft. Development runs do not close the published comparison. The [counterflow check](../PROGRESS.md#fr67-counterflow) keeps net volume fixed on either side of the half-volume cap, including with zero tracer.

## Biological evidence

**Open.** The numerical cap is a step safeguard. Physical transport would require simultaneous observations of old stock and gross outflow, with credits recorded separately.

**Unit** pL or amol

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
