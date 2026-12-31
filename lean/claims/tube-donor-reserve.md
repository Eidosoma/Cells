<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Gross withdrawal limits before credits

In exact arithmetic, changing the order of withdrawal packets preserves the reserve decision. A donor that passes the check retains at least the specified fraction of its old stock after credits. Each paired local transfer cancels in the total across all counted pools.

The product and ratio guards are equivalent in exact arithmetic. With the binary64 inputs called 2.7, 3 and 0.9, the debit exceeds the allowed product by 2⁻⁵³. With a common integer denominator, the guard and final stock can use unrounded integer numerators. If x − t, x and x + t round to x, that rounded debit alone cannot distinguish a legal remainder from exact depletion or an overdraft.

A reserve rule that sees only u − v cannot decide the gross debit for arbitrary opposing withdrawals. Restoring min(u,v) to each one-way part recovers both withdrawals. If a phase net in [l, u] is observed with absolute whole-pipe net at most δ ≤ l, the common exchange can be any rate at least l−δ. For some compatible withdrawals to pass both caps the minimum required debits are h l and h(l−δ) respectively.

Summing the changes over a group of pools and subtracting the net port receipts leaves only transfers across the group boundary. Grouping by species cancels carriage and retains conversion. Grouping by node cancels local reactions and retains transport.

## Assumptions

- The gross debit sums outward packets from the old state. Check liquid against old volume and each solute against its own old amount. Incoming credits are nonnegative.
- The cap is the maximum fraction that can leave, between zero and one. A cap of one permits exact depletion. Local transfers use the same molecular units on both sides.
- The order proof applies to an unchanged multiset of packet values. Binary64 additions may round before the test.
- The ratio form requires positive stock. The product witness uses the exact rational values of the three binary64 inputs.
- Use the same positive denominator for step, rates, cap and stock. Compare products before rounding. In the last-tick example x > 0, t = x/2⁵⁴, the cap is one and the credit is fixed. The collision result assumes equality of the rounded gross amounts. Each packet and each legal final balance is separately representable in the replay.
- For the indistinguishable net flows, fix positive stock and a nonnegative cap. Opposing packets may vary independently, even when their net is zero. The cap is applied before any incoming credit.
- Orient the phase net downwards. Use four nonnegative one-way rates, two for each liquid group, at one section over the same interval. Assume 0 ≤ δ ≤ l ≤ u. No profile, phase purity, or bound on return flow is imposed. Passing the two minimum tests only establishes possibility.
- Each local transfer is a signed one-for-one exchange between two distinct pools on a single node. Carriage preserves species. Pool amounts and port receipts use the same units. Simultaneous opposing transfers are separate withdrawals.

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
- [CellsProofs.Tissue.TubeObserved.region](../CellsProofs/Tissue/TubeObserved.lean#L21)
- [CellsProofs.Tissue.TubeObserved.common_exchange](../CellsProofs/Tissue/TubeObserved.lean#L32)
- [CellsProofs.Tissue.TubeObserved.exchange_range](../CellsProofs/Tissue/TubeObserved.lean#L41)
- [CellsProofs.Tissue.TubeObserved.possible_reserve](../CellsProofs/Tissue/TubeObserved.lean#L55)
- [CellsProofs.Tissue.TubeObserved.unbounded](../CellsProofs/Tissue/TubeObserved.lean#L71)
- [CellsProofs.Tissue.TubeTransport.group_balance](../CellsProofs/Tissue/TubeTransport.lean#L384)
- [CellsProofs.Tissue.TubeTransport.hook_debit](../CellsProofs/Tissue/TubeTransport.lean#L403)

Proof sources [Imported Mathlib List.Perm.sum_eq via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Cells finite transfer cancellation](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Accounting/Transfer.lean#L53) · [Local donor bound](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeTransport.lean#L95) · [Local proof of exact cap and a rounded product witness](https://github.com/Eidosoma/Cells/blob/3c465b0cffc4684d7f770d09139bd2ce213b094e/lean/CellsProofs/Tissue/TubeCycle.lean#L164) · [Imported Mathlib div_le_iff₀ for the positive stock ratio](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1072) · [Local proof of integer reserve and settlement rules](https://github.com/Eidosoma/Cells/blob/2cf9601ff2408368736532b7cdfd20a633a690e6/lean/CellsProofs/Tissue/TubeTransport.lean#L220) · [Local proof of indistinguishable rounded debits and a one-tick remainder](https://github.com/Eidosoma/Cells/blob/2cf9601ff2408368736532b7cdfd20a633a690e6/lean/CellsProofs/Tissue/TubeTransport.lean#L260) · [Imported Mathlib List.sum_map_mul_left and List.sum_map_mul_right for scaled packet sums](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/List.lean#L77) · [Imported Mathlib Int.cast_list_sum for exact conversion of the total](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L346) · [Local gross withdrawal reconstruction and impossibility of a test using only net flow](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Tissue/TubeTransport.lean#L295) · [Local identification region, sharp exchange range and reserve conditions](https://github.com/Eidosoma/Cells/blob/fb470247080822db03ad8a0eac927acaad89e33e/lean/CellsProofs/Tissue/TubeObserved.lean#L21-L81) · [Mathlib mul_le_mul_of_nonneg_left, imported to turn rate bounds into debits for a nonnegative interval](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Defs.lean#L196) · [Cells Accounting.region_balance, imported for both transfer sets](https://github.com/Eidosoma/Cells/blob/627c376c463ae66c0f9e53db6dbb1374ec8ac1fd/lean/CellsProofs/Accounting/Transfer.lean#L42-L50) · [Mathlib Finset.sum_add_distrib, imported via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L267-L269) · [Local proof for port receipts, conversions and the stationary donor](https://github.com/Eidosoma/Cells/blob/ba41b57aff7fed6fe81bb7e399345b2888d49c74/lean/CellsProofs/Tissue/TubeTransport.lean#L384-L408)

Uses [Only boundary transfers change a region’s inventory during transport](transfer-inventory.md)

## Numerical comparison

**Checked.** The [v1 CPU replay](../PROGRESS.md#fr67-host) passed 384/384 debit, product, [remainder](../PROGRESS.md#tube-remainders) and [counterflow](../PROGRESS.md#fr67-counterflow) cases. At [three phase transfer scales](../PROGRESS.md#tube-observed) the 36 stock decisions include added return flow and zero tracer. In the [coupled check](../PROGRESS.md#fr67-coupled), 24 cases spent exactly 3/8 of the stationary stock and passed. At the next lower binary64 cap, all 24 steps refused the debit and left the input unchanged. Net spending was only 5/16.

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Pressure solvability](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubePressure.lean) · [Flow and wall laws](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeNetwork.lean) · [Volume certificate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Sealed component](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Cycle work and storage](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCycle.lean) · [Layers and donor reserves](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeTransport.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Published scales](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/data/tube_observations.json) · [Reference arithmetic](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py#L1218-L1336) · [Rate interval](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Static solution](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Decay rate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeDecay.lean) · [Opposing transfers](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeObserved.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_bench.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

## Biological evidence

**Open.** The numerical cap is a step safeguard. Physical transport would require simultaneous observations of old stock and gross outflow, with credits recorded separately.

One phase net bounds gross withdrawal from below. The tank records a separate outlet total. Neither measurement gives all pre-step stocks and gross packets at both ends.

**Unit** pL or amol for stock, m³/s for measured phase flow and L for collected outlet volume

### beckett2011_exchange@1

The upper reservoir lost dense liquid at a reported rate of 1.85 × 10⁻⁷ m³/s. Equal opposite phase flux follows from the zero net volume condition. The velocity profile shows some lighter fluid returning downward near the interface. Eq. 2.1 and the volume method on p. 658, Tables 2–3, Fig. 3a, experiment 20. [Beckett et al. (2011)](https://doi.org/10.1017/jfm.2011.264)

- **Evidence role** descriptive

Table 3 reports ±15% from volume and timing errors for this run. Using that range as an interval is a sensitivity calculation. The profile and reservoir measurement need not be simultaneous.

The dense phase net gives a lower limit on the gross discharge in either direction at zero total net. Return flow can raise both withdrawals. The experiment gives no upper limit from that net alone and no donor step or threshold. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#tube-observed)

### jamadarkhani2025_tank@1

While the inlet stayed open the outlet went from half to fully open. The outlet meter recorded 18.98 L over the experiment. The predefined and dynamic methods estimated 18.32 and 18.65 L respectively. §3.1, Figs. 4 and 5g–h, Table 2, experiment 3. [Jamadarkhani et al. (2025)](https://doi.org/10.3389/frwa.2025.1586916)

- **Evidence role** descriptive

There is one cumulative value for this run, without a reported interval in Table 2. Both estimates concern the same metered discharge.

The instrumented tank separates outflow from net level change. The table does not give the simultaneous inlet integral and starting stock for each step. A storage calculation using the outlet total must specify those inputs separately. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#tube-observed)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
