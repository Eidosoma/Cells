<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Transport in equal-volume core and rim layers

A parabolic axial velocity profile sends ¾ of the signed flow through the inner half of the area and ¼ through the outer half. At net inflow u, the unique signed core-to-rim rate compatible with equal storage is u/4. A passive step stays within the range of the old and incoming concentrations.

After m upwind steps of spacing d in each direction, a pulse returns to its original centroid with added variance 2mp(1 − p)d². Complementary donor fractions produce the same return profile. In the instantaneous parabola the center velocity and wall gradient vanish together. After a clear fill and equal drain of volume x, two layers export cx²/(4(V+x)) less tracer than a mixed chamber.

The instantaneous parabola cannot have opposite axial signs at two radii. For two mixed ends, opposing flows u and v carry the same signed tracer packet as upwind flow u − v plus symmetric exchange of min(u,v).

Bounds on velocity between consecutive samples give bounds on the area integral over each band. If the outer signed flow is at most −u and total flow is at least −δ with 0 ≤ δ < u, at least u − δ flows in each direction.

Let c be the exact final concentration. For reported amount x and positive volume w, the error before rounding division is |x − cw|/w. If fraction f caps the gross volume withdrawal from v, the concentration error is at most ρ + (ε + |c|δ)/((1 − f)v − δ). With a cap of one, an amount error t in volume 4t can leave a concentration error of ¼ even as t tends to zero.

With uniform concentration c, a common transfer p of solute and q of liquid conserves the two-chamber total. The donor concentration changes by (cq − p)/(v − q), where v is its initial volume. Preserving both concentrations in exact arithmetic requires p = cq.

For withdrawal from stock x in volume v, the exact debit for volume q is cq + (x − cv)q/v even if the stored concentration c differs from x/v. If the remaining amount and volume have relative error bounds α and β, the concentration error is at most ρ + C(α + β)/(1 − β) for true concentration C.

Suppose the initial total is 2 amol, the donor retains 2t pL and the receiver stores 2 − kt amol. If the two stored amounts sum to exactly 2 amol, the donor concentration is k/2 µM. To stay within ε < ⅙ µM of ⅓ µM, a signed balance outside the two stocks must have magnitude at least 2t(⅙ − ε) amol.

For one mixed donor and any finite number of receivers, the solution stays uniform exactly when each receiver gets c times its incoming volume in solute. At equal total volume Q withdrawn from V, an extra amount E sent lowers the donor concentration by E/(V − Q) before endpoint rounding. Signed endpoint remainders restore both totals when liquid and solute are accounted for separately.

At the default 90% cap the absolute donor error is at most 1.3 × 10⁻¹⁴ c under the specified error budgets, independently of the number of outlets.

For a passive mixed withdrawal let m be the proposed remaining stock in amol and w the stored final volume in pL. At relative tolerance τ the allowable range for the reading times w is [(1 − τ)cw, cw/(1 − τ)] for target c. If [m − E, m + E] is disjoint from that range, every reading within the error allowance E must fail. With nearest rounding, the adjacent grid midpoints and the tie rule decide the outcome even when the intervals overlap.

## Assumptions

- Area fraction is squared radial distance divided by squared tube radius. The speed profile is linear in this fraction and vanishes at the wall.
- Each layer occupies half the volume. A signed packet uses the upstream concentration. Diffusive withdrawals act in both directions on the same old state.
- The concentration bound requires nonnegative exchange conductances, gross outward volume at most the old volume, no reaction and a positive final volume. A common initial and inlet concentration then stays uniform.
- The pulse has constant spacing, fixed volumes and no physical diffusion, radial exchange or external source. Each step moves a fixed fraction p between 0 and 1 by one cell. The return takes equally many opposite steps. Moments use unwrapped coordinates.
- Both layers start at concentration c > 0 in a chamber of volume V > 0. Admissible strokes use x > 0, the old donor concentration, no chemistry or diffusion and no extra mixing between strokes.
- Compare axial signs at one time with a common orientation and nonnegative profile factors. In the separate packet identity u and v are nonnegative prescribed rates, with one old concentration at each end. The equivalent exchange coefficient is an algebraic representation of the opposing flows.
- For the band estimate use a continuous axisymmetric profile in enclosed area s = (r/R)². On each span require a specified velocity range widened by an allowance. Clipping a span at the half-area boundary preserves its original limits. The separate radius argument assumes the resulting bound is affine in 1/R² between successive crossings.
- The reserve estimate takes absolute bounds ε on the amount error, δ on the volume error and ρ on the final division error. The exact step must respect the stated gross debit limit, with nonnegative credits and δ < (1 − f)v. The real-arithmetic range theorem alone gives no floating-point error bound.
- The [split calculation](../docs/EXAMPLES.md#tube-split) assumes two mixed chambers with positive final volumes. In [½,1), representable binary64 values are integer multiples of 2⁻⁵³. The real correction uses both product remainders before any endpoint rounding.
- The [withdrawal](../docs/EXAMPLES.md#tube-drain) is passive and mixed, with no donor credits. The relative bound assumes positive remaining volume, C ≥ 0, β < 1 and final division error at most ρ. The grid argument takes t > 0 and integer k. For binary64 in [1,2] amol use t = 2⁻⁵² in the respective units.
- The [outlet calculation](../docs/EXAMPLES.md#tube-outlets) uses one passive step from a common concentration c ≥ 0, positive final volumes and a single destination for each packet. Write u = 2⁻⁵³. For every exact liquid share q ≥ 0, allow errors of 3uq in liquid and 5ucq in solute. The rounded liquid packets must meet the stored cap. Allow 2ucV for donor settlement, 5uV for the final volume and relative division error u. The spacing bound requires each receiver increment to lie on the same grid.
- For the [withdrawal decision](../docs/EXAMPLES.md#tube-guard), take one stage without donor credits or conversion, w > 0, nonnegative readings and target, and 0 ≤ τ < 1. Relative errors α and β on stock settlement and final division give E = (α + β + αβ)m. The midpoint test assumes adjacent words at both cuts, a nearest quotient and the tie choice. The reader uses the represented initial ratio, individual rounded packets and proposed volume. Liquid accuracy is checked separately.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeTransport.layer_discharge](../CellsProofs/Tissue/TubeTransport.lean#L55)
- [CellsProofs.Tissue.TubeTransport.packet_reverse](../CellsProofs/Tissue/TubeTransport.lean#L65)
- [CellsProofs.Tissue.TubeTransport.uniform_packet](../CellsProofs/Tissue/TubeTransport.lean#L68)
- [CellsProofs.Tissue.TubeTransport.cross_rate](../CellsProofs/Tissue/TubeTransport.lean#L77)
- [CellsProofs.Tissue.TubeTransport.uniform_layers](../CellsProofs/Tissue/TubeTransport.lean#L87)
- [CellsProofs.Tissue.TubeTransport.passive_split](../CellsProofs/Tissue/TubeTransport.lean#L115)
- [CellsProofs.Tissue.TubeTransport.passive_bounds](../CellsProofs/Tissue/TubeTransport.lean#L126)
- [CellsProofs.Tissue.TubeTransport.upwind_observable](../CellsProofs/Tissue/TubeTransport.lean#L155)
- [CellsProofs.Tissue.TubeTransport.stroke_moments](../CellsProofs/Tissue/TubeTransport.lean#L171)
- [CellsProofs.Tissue.TubeTransport.return_moments](../CellsProofs/Tissue/TubeTransport.lean#L185)
- [CellsProofs.Tissue.TubeTransport.return_complement](../CellsProofs/Tissue/TubeTransport.lean#L195)
- [CellsProofs.Tissue.TubeCycle.synchronous_profile](../CellsProofs/Tissue/TubeCycle.lean#L133)
- [CellsProofs.Tissue.TubeCycle.layer_wash](../CellsProofs/Tissue/TubeCycle.lean#L143)
- [CellsProofs.Tissue.TubeTransport.profile_sign](../CellsProofs/Tissue/TubeTransport.lean#L287)
- [CellsProofs.Tissue.TubeTransport.counterflow_packet](../CellsProofs/Tissue/TubeTransport.lean#L357)
- [CellsProofs.Tissue.TubeTransport.band_bounds](../CellsProofs/Tissue/TubeTransport.lean#L296)
- [CellsProofs.Tissue.TubeTransport.rim_and_total](../CellsProofs/Tissue/TubeTransport.lean#L327)
- [CellsProofs.Tissue.TubeTransport.radius_extremum](../CellsProofs/Tissue/TubeTransport.lean#L335)
- [CellsProofs.Tissue.TubeTransport.concentration_defect](../CellsProofs/Tissue/TubeTransport.lean#L411)
- [CellsProofs.Tissue.TubeTransport.reserve_readout](../CellsProofs/Tissue/TubeTransport.lean#L420)
- [CellsProofs.Tissue.TubeTransport.near_dry](../CellsProofs/Tissue/TubeTransport.lean#L443)
- [CellsProofs.Tissue.TubeTransport.core_ticks](../CellsProofs/Tissue/TubeTransport.lean#L454)
- [CellsProofs.Tissue.TubeTransport.mixed_split](../CellsProofs/Tissue/TubeTransport.lean#L466)
- [CellsProofs.Tissue.TubeTransport.split_correction](../CellsProofs/Tissue/TubeTransport.lean#L483)
- [CellsProofs.Tissue.TubeTransport.single_product_drain](../CellsProofs/Tissue/TubeTransport.lean#L490)
- [CellsProofs.Tissue.TubeDrain.drain_defect](../CellsProofs/Tissue/TubeDrain.lean#L14)
- [CellsProofs.Tissue.TubeDrain.share_correction](../CellsProofs/Tissue/TubeDrain.lean#L21)
- [CellsProofs.Tissue.TubeDrain.gross_shares](../CellsProofs/Tissue/TubeDrain.lean#L29)
- [CellsProofs.Tissue.TubeDrain.relative_readout](../CellsProofs/Tissue/TubeDrain.lean#L39)
- [CellsProofs.Tissue.TubeDrain.separate_roundings](../CellsProofs/Tissue/TubeDrain.lean#L56)
- [CellsProofs.Tissue.TubeDrain.endpoint_spacing](../CellsProofs/Tissue/TubeDrain.lean#L67)
- [CellsProofs.Tissue.TubeDrain.minimum_balance](../CellsProofs/Tissue/TubeDrain.lean#L83)
- [CellsProofs.Tissue.TubeOutlets.total_credit](../CellsProofs/Tissue/TubeOutlets.lean#L19)
- [CellsProofs.Tissue.TubeOutlets.rounded_balance](../CellsProofs/Tissue/TubeOutlets.lean#L25)
- [CellsProofs.Tissue.TubeOutlets.uniform_iff](../CellsProofs/Tissue/TubeOutlets.lean#L36)
- [CellsProofs.Tissue.TubeOutlets.proportional](../CellsProofs/Tissue/TubeOutlets.lean#L57)
- [CellsProofs.Tissue.TubeOutlets.partition_gap](../CellsProofs/Tissue/TubeOutlets.lean#L68)
- [CellsProofs.Tissue.TubeOutlets.packet_sum_bound](../CellsProofs/Tissue/TubeOutlets.lean#L80)
- [CellsProofs.Tissue.TubeOutlets.receiver_bound](../CellsProofs/Tissue/TubeOutlets.lean#L89)
- [CellsProofs.Tissue.TubeOutlets.packet_guard](../CellsProofs/Tissue/TubeOutlets.lean#L99)
- [CellsProofs.Tissue.TubeOutlets.reserve_bound](../CellsProofs/Tissue/TubeOutlets.lean#L115)
- [CellsProofs.Tissue.TubeOutlets.default_readout](../CellsProofs/Tissue/TubeOutlets.lean#L139)
- [CellsProofs.Tissue.TubeOutlets.grid_balance](../CellsProofs/Tissue/TubeOutlets.lean#L179)
- [CellsProofs.Tissue.TubeGuard.amount_iff](../CellsProofs/Tissue/TubeGuard.lean#L22)
- [CellsProofs.Tissue.TubeGuard.all_pass_iff](../CellsProofs/Tissue/TubeGuard.lean#L45)
- [CellsProofs.Tissue.TubeGuard.all_fail_iff](../CellsProofs/Tissue/TubeGuard.lean#L56)
- [CellsProofs.Tissue.TubeGuard.readout_enclosure](../CellsProofs/Tissue/TubeGuard.lean#L74)
- [CellsProofs.Tissue.TubeGuard.forced_debit_iff](../CellsProofs/Tissue/TubeGuard.lean#L85)
- [CellsProofs.Tissue.TubeGuard.midpoint_iff](../CellsProofs/Tissue/TubeGuard.lean#L112)
- [CellsProofs.Tissue.TubeGuard.guard_iff](../CellsProofs/Tissue/TubeGuard.lean#L132)
- [CellsProofs.Tissue.TubeGuard.lower_cut_examples](../CellsProofs/Tissue/TubeGuard.lean#L163)

Proof sources [Local core and rim integrals and transport](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeTransport.lean#L55) · [Local donor bounds and reversal of the pulse](https://github.com/Eidosoma/Cells/blob/b08b2cf27b968f6cafbe4038ab7b9250a353cda8/lean/CellsProofs/Tissue/TubeTransport.lean#L115) · [Imported Mathlib Finset.sum_le_sum via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L104) · [Imported Mathlib Fintype.sum_equiv via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L651) · [Imported Mathlib Function.iterate_succ_apply'](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Logic/Function/Iterate.lean#L163) · [Imported Mathlib Function.Commute.comp_iterate](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Logic/Function/Iterate.lean#L134) · [Imported Mathlib interval integral of a derivative](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Local proof of profile reversal and layer wash](https://github.com/Eidosoma/Cells/blob/3c465b0cffc4684d7f770d09139bd2ce213b094e/lean/CellsProofs/Tissue/TubeCycle.lean#L132) · [Local sign and two-way tracer identities](https://github.com/Eidosoma/Cells/blob/e20a60a42fe5e454fc6e455527e9cd1bad4af86c/lean/CellsProofs/Tissue/TubeTransport.lean#L287) · [Imported Mathlib sq_nonneg for the common velocity amplitude](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L685) · [Imported Mathlib mul_mul_mul_comm to collect the two amplitude factors](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Group/Basic.lean#L122) · [Mathlib integral over adjacent intervals, imported for the clipped area bands](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L922) · [Mathlib order of integrals, specialized to upper and lower velocity bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1169) · [Local residual, positive reserve bound and near-empty example](https://github.com/Eidosoma/Cells/blob/ba41b57aff7fed6fe81bb7e399345b2888d49c74/lean/CellsProofs/Tissue/TubeTransport.lean#L409-L449) · [Mathlib abs_div, imported for the amount defect divided by volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Field/Basic.lean#L650-L651) · [Mathlib div_le_div₀, imported for a lower bound on the denominator](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1212-L1214) · [Mathlib div_sub_div_same, related quotient identity. The mixed transfer and product correction are proved locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Field/Basic.lean#L93-L99) · [Local proof of residual shares, relative accuracy and the minimum signed balance](https://github.com/Eidosoma/Cells/blob/9a6f15fcef24dbb4f34a10ec8e05de877c480317/lean/CellsProofs/Tissue/TubeDrain.lean#L14-L92) · [Mathlib Finset.mul_sum, imported to combine proportional withdrawals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L51-L52) · [Mathlib mul_le_mul_iff_of_pos_left, imported to cancel the positive initial concentration](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Defs.lean#L246) · [Local proof for several outlets, a conditional 90% reserve bound and receiver spacing](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/CellsProofs/Tissue/TubeOutlets.lean#L16-L193) · [Mathlib Finset.sum_fiberwise, imported to collect every packet by its receiver](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L239-L242) · [Mathlib Finset.abs_sum_le_sum_abs, imported to bound total packet error](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234-L236) · [Local proofs of the withdrawal test and the two rounding examples](https://github.com/Eidosoma/Cells/blob/7431f7e22b39f1da8d71304e3eea0e50bd98279c/lean/CellsProofs/Tissue/TubeGuard.lean) · [Imported Mathlib abs_le for two-sided errors, via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Group/Abs.lean#L59-L60) · [Imported Mathlib abs_lt for strict distance comparisons, via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Group/Unbundled/Abs.lean#L253-L254) · [Imported Mathlib div_lt_iff₀ to turn a relative tolerance into an amount limit](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1080-L1081)

Uses [Pressure solvability, unique edge flows and liquid power](tube-pressure-flow.md)

## Numerical comparison

**Failed.** On [D610](../PROGRESS.md#d610-guard) and [D614](../PROGRESS.md#d614-guard), both settlement modes missed the concentration tolerance in the same 60 cases, all at cap 1. Across 178 original inputs, the host refused 51. Of the 127 admitted, 67 met tolerance, 46 were too high and 14 too low. A separate diagnostic predicted all 428 outcomes, including 24 rounding checks. It leaves the host unchanged.

The [D603 outlet comparison](../PROGRESS.md#fr67-outlets) passed 54/72 cases. With the same liquid gains at both receivers, changing the split of two parallel flows changed the nearly empty donor from 0.625 to 0.46875 µM. All 18 misses used cap 1. All 27 admitted default-cap cases met the budgets, and the 27 refusals followed the packet rule.

On [D603](../PROGRESS.md#fr67-drain), 18 ordinary withdrawals preserved uniform concentration. The default cap refused 18 near-empty withdrawals. Raising the cap to 1 admitted all 18 and all missed the concentration target. Nine also missed the remaining volume. A separate calculation kept both concentrations within tolerance for all 36 admitted cases by forming the small volume and retained amount directly.

In the [D602 mixed edge test](../PROGRESS.md#fr67-split), both settled amounts matched the rounded face packets on all 36 transfers. Only 14 preserved the uniform concentration. A separate control retaining both volume and solute product remainders passed 36/36 within tolerance.

In the [near-dry stress test](../PROGRESS.md#fr67-conditioning), two accepted steps returned **1.25 µM** instead of 1 µM. Both used a cap of 1, leaving 2⁻⁵² or 2⁻⁵³ pL. The default 0.90 cap refused those steps. All ten accepted stocks matched the rounded packet reference and the six expected refusals matched. The [signed input replay](../PROGRESS.md#fr67-signed) passed 48/48. The [v1 CPU replay](../PROGRESS.md#fr67-host) passed 36/36 uniform, gradient and [pulse reversal](../PROGRESS.md#fr67-pulse) cases, 160/160 [cycle steps](../PROGRESS.md#fr67-cycle) and 48/48 [counterflow checks](../PROGRESS.md#fr67-counterflow). With [two moving chambers](../PROGRESS.md#fr67-paired), the total went from 130 to 132.625 amol in all 48 layouts. The 3 amol supply and 0.375 amol removal account for this change. The [bench check](../docs/CPU_REPLAYS.md#tube-bench) uses an artificial uniform tracer. A measured peak speed alone leaves the two layer discharges undetermined.

**Engine**

[Signed volume rates](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L212-L223) · [Exact input ratios](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L43-L48) · [Rounded packets, concentration and gross reserves](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_transport.py#L77-L122) · [Settlement from the individual packets](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_transport.py#L165-L183) · [Endpoint volumes, layer packets and concentration readout](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_transport.py#L269-L373) · [Relative tolerance without an absolute floor](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_drain.py#L16-L18) · [Single donor and split layer fixtures](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_network.py#L1641-L1767) · [Mixed chamber with edge or outlet](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_drain.py) · [Parallel outlets and two receivers](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_outlets.py) · [Concentration bounds, rounding test and worked examples](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/CellsProofs/Tissue/TubeGuard.lean) · [D614 CPU commands and interpretation](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/docs/CPU_REPLAYS.md#d614) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/checks/tube_guard.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1e874615736eca076885d3bec18e0b8317ea86c3/lean/PROGRESS.md#d614-guard)

[Tested engine d040b9ea7e9e](https://github.com/Eidosoma/Cells/commit/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) · [Evidence checkpoint 1e874615736e](https://github.com/Eidosoma/Cells/commit/1e874615736eca076885d3bec18e0b8317ea86c3)

**Engine**

[Signed volume rates](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_network.py#L212-L223) · [Exact input ratios](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_network.py#L43-L48) · [Rounded packets, concentration and gross reserves](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_transport.py#L77-L122) · [Settlement from the individual packets](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_transport.py#L165-L183) · [Endpoint volumes, layer packets and concentration readout](https://github.com/Eidosoma/Cells/blob/97dbe70e050bdad1c8cfe025395ed735f0c14312/src/cells/models/tube_transport.py#L269-L373) · [D610 CPU commands and interpretation](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/docs/CPU_REPLAYS.md#d610) · [Relative tolerance without an absolute floor](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_drain.py#L16-L18) · [Single donor and split layer fixtures](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_network.py#L1641-L1767) · [Mixed chamber with edge or outlet](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_drain.py) · [Parallel outlets and two receivers](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_outlets.py) · [Concentration bounds, rounding test and worked examples](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/CellsProofs/Tissue/TubeGuard.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/checks/tube_guard.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4139f6ffea1683b96ec6c9e338add0d4dbd973e1/lean/PROGRESS.md#d610-guard)

[Tested engine 97dbe70e050b](https://github.com/Eidosoma/Cells/commit/97dbe70e050bdad1c8cfe025395ed735f0c14312) · [Evidence checkpoint 4139f6ffea16](https://github.com/Eidosoma/Cells/commit/4139f6ffea1683b96ec6c9e338add0d4dbd973e1)

**Engine**

[Signed volume flow](https://github.com/Eidosoma/Cells/blob/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9/src/cells/models/tube_network.py#L194-L219) · [Product and gross withdrawals](https://github.com/Eidosoma/Cells/blob/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9/src/cells/models/tube_transport.py#L75-L161) · [Mixed pools, layer transfer and settlement](https://github.com/Eidosoma/Cells/blob/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9/src/cells/models/tube_transport.py#L172-L352) · [Transfer, rounding and reserve proofs](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/CellsProofs/Tissue/TubeOutlets.lean#L16-L193) · [Initial stock and receiver spacing](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/CellsProofs/Tissue/TubeDrain.lean#L67-L92) · [Single-stage concentration bound](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/CellsProofs/Tissue/TubeTransport.lean#L409-L440) · [Shared relative tolerance](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/checks/tube_drain.py#L16-L18) · [Layouts, limits and controls](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/docs/CPU_REPLAYS.md#tube-outlets) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/checks/tube_outlets.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ad35897865ef250511e69e2b2111b1d11ac01eb/lean/PROGRESS.md#fr67-outlets)

[Tested engine 31c630f7b8b7](https://github.com/Eidosoma/Cells/commit/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9) · [Evidence checkpoint 6ad35897865e](https://github.com/Eidosoma/Cells/commit/6ad35897865ef250511e69e2b2111b1d11ac01eb)

**Engine**

[Signed volume flow](https://github.com/Eidosoma/Cells/blob/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9/src/cells/models/tube_network.py#L194-L219) · [Product and gross withdrawals](https://github.com/Eidosoma/Cells/blob/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9/src/cells/models/tube_transport.py#L75-L161) · [Mixed pools, layer transfer and settlement](https://github.com/Eidosoma/Cells/blob/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9/src/cells/models/tube_transport.py#L172-L352) · [Mixed donor and endpoint spacing](https://github.com/Eidosoma/Cells/blob/9a6f15fcef24dbb4f34a10ec8e05de877c480317/lean/CellsProofs/Tissue/TubeDrain.lean#L14-L92) · [Absolute concentration bound used by the relative estimate](https://github.com/Eidosoma/Cells/blob/9a6f15fcef24dbb4f34a10ec8e05de877c480317/lean/CellsProofs/Tissue/TubeTransport.lean#L409-L440) · [Replay command and tolerance](https://github.com/Eidosoma/Cells/blob/9a6f15fcef24dbb4f34a10ec8e05de877c480317/lean/docs/CPU_REPLAYS.md#tube-drain) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9a6f15fcef24dbb4f34a10ec8e05de877c480317/lean/checks/tube_drain.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9a6f15fcef24dbb4f34a10ec8e05de877c480317/lean/PROGRESS.md#fr67-drain)

[Tested engine 31c630f7b8b7](https://github.com/Eidosoma/Cells/commit/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9) · [Evidence checkpoint 9a6f15fcef24](https://github.com/Eidosoma/Cells/commit/9a6f15fcef24dbb4f34a10ec8e05de877c480317)

**Engine**

[Signed volume flow](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/models/tube_network.py#L194-L219) · [Product and gross withdrawals](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/models/tube_transport.py#L75-L161) · [Mixed pools, layer transfer and settlement](https://github.com/Eidosoma/Cells/blob/8071067f5faf2246cec7756137bc9e4458604e80/src/cells/models/tube_transport.py#L172-L352) · [Concentration and split transfer identities](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/CellsProofs/Tissue/TubeTransport.lean#L451-L497) · [Replay command and tolerance](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/docs/CPU_REPLAYS.md#tube-split) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/09c4edfd622424857ee93fb942042e921cabc311/lean/PROGRESS.md#fr67-split)

[Tested engine 8071067f5faf](https://github.com/Eidosoma/Cells/commit/8071067f5faf2246cec7756137bc9e4458604e80) · [Evidence checkpoint 09c4edfd6224](https://github.com/Eidosoma/Cells/commit/09c4edfd622424857ee93fb942042e921cabc311)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Pressure solvability](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubePressure.lean) · [Flow and wall laws](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeNetwork.lean) · [Volume certificate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Sealed component](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Cycle work and storage](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCycle.lean) · [Layers and donor reserves](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeTransport.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Published scales](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/data/tube_observations.json) · [Reference arithmetic](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py#L1218-L1336) · [Rate interval](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Static solution](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Decay rate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeDecay.lean) · [Opposing transfers](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeObserved.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_bench.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Passive bounds and packet balance](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeTransport.lean#L83-L148) · [Residual and reserve](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeTransport.lean#L409-L449) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-conditioning)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

## Biological evidence

**Open.** Axial velocity across a radius, separate core and rim discharges, layer amounts and volume changes in the same tube.

- [The central velocity profile in steady laminar round-tube flow is approximately parabolic.](../WET_LAB_EVIDENCE.md#pair-tube-central-profile) · Supported by both studies
- [One instantaneous parabolic axial profile describes the whole cross section through oscillatory or pulsatile reversal.](../WET_LAB_EVIDENCE.md#pair-tube-profile-reversal) · Challenged by both studies

Two steady central velocity profiles support the parabolic approximation under the reported optical conditions. In unsteady flow one team found a near-wall phase lead and another measured opposite simultaneous signs. Living network data give reversal timing and speed. The signed layer discharges and tracer inventories remain unresolved. An additional pulsatile profile has opposite local signs. Its outer half remains negative under the trial image bounds, while the inner mean can include zero. Both radial readings come from one image.

**Unit** mm/s for speed, pL/s for flow and amol for solute

### kloosterman2011_capillary@1

At 5 µL/min in a 148 µm capillary, the measured peak speed was 99% of the predicted 9.7 mm/s with 10× inverted optics. A separate one-hour collection checked pump throughput to within 1%. Figs. 8–11, especially Fig. 8 with 10× inverted optics. [Kloosterman et al. (2011)](https://doi.org/10.1007/s00348-010-1015-9)

- **Evidence role** descriptive

The 1% throughput check is separate from imaging error. Estimated peak speeds depend on depth of correlation and magnification.

The observed radial profile supports the parabolic approximation in this optical setup. Other optics in the paper underestimate the peak. The study did not collect two separate layer discharges. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-layers)

### park2018_circular_piv@1

At a pump setting of 0.75 mL/min the center-plane speed peaked at 14.15 mm/s. The central region followed the parabolic profile. Projected velocities were lower. §§2–3, Figs. 4–5, circular pipe. [Park et al. (2018)](https://doi.org/10.1107/S1600577517017398)

- **Evidence role** descriptive

The average uses 400 consecutive velocity fields. The authors report increasing near-wall error in the optical profile. The frames are temporally related.

The flow inferred from the peak reuses the profile assumption. No separate core and rim fluxes were measured. This comparison excludes the stenosis. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-layers)

### burgmann2009_oscillating@1

At Reynolds number 1,000 and Womersley number 5 the near-wall velocity leads the center velocity. The near-wall gradient leads by about 50° at small wall distances in Fig. 12b. Figs. 11 and 12a–b, pp. 877–878. [Burgmann et al. (2009)](https://doi.org/10.1007/s00348-009-0681-y)

- **Evidence role** descriptive

Approximate graph reading. Bars show RMS variation across about five independent sequences. The printed 49.3° is the reference solution.

An instantaneous parabolic profile predicts simultaneous reversals. This oscillatory measurement limits that assumption. Local velocities and a gradient do not directly give the two annular discharges. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-cycle-evidence)

### alim2013_reversals@1

Outer tube radii supplied the inputs to a flow reconstruction. Tracked beads confirmed the timing of reversals and pauses without reversal. The predicted speeds were about tenfold below observations. Fig. 2A, C, Fig. S2, Movie S1 and discussion on p. 13308. [Alim et al. (2013)](https://doi.org/10.1073/pnas.1305049110)

- **Evidence role** descriptive

The authors summarize the speed discrepancy as a factor of ten. They give no uncertainty on this factor in the text.

The lumen radius and exchange with the outer layer are unresolved. The timing comparison does not measure net cycle transport, hydraulic work or core and rim inventories. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-cycle-evidence)

### poelma2011_pulsatile@1

The measured axial velocities near the center and near both walls have opposite signs at the same phase. Reversing the probe orientation preserves this sign contrast. The dashed theoretical profiles do not enter the comparison. §4.3, Fig. 6, p. 782, measured markers at phase t/T = 0.76 in the straight tube. [Poelma et al. (2011)](https://doi.org/10.1007/s00348-009-0781-8)

- **Evidence role** descriptive

The authors combine eight frames and advance by four frames per estimate. The figure supplies no pointwise errors. The comparison uses only the direction of the plotted velocities.

An instantaneous parabola cannot give those signs. Local velocities alone do not establish the sign of either integrated annular flow. No paired solute inventories or transfer rates were reported for that profile. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-counterflow)

### avrahami2016_pulsatile@1

At three quarters of the cycle in run 10 the center travels forward while markers near both walls travel backward. The observations average 50 flow realizations at one phase and then average along the tube. Fig. 2, run 10, t/T = 0.75, purple round symbols. Fig. 4a uses the same velocity field. [Avrahami, Kersh and Liberzon (2016)](https://doi.org/10.1371/journal.pone.0166426)

- **Evidence role** descriptive

Wall reflections reduce resolution. Point errors and the inter-marker profile are unknown. The nominal half-frame radius, 200–215 pixel range and two-pixel vertical allowance are sensitivity choices on the image, without statistical calibration.

Point signs conflict with an instantaneous parabola in this pulsatile regime. Estimating half-area means also assumes axisymmetry, a stationary no-slip wall and a profile confined to neighboring readings within an allowance. The plotted total flow is derived from the profile. There is no separate layer collection. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#d586-tube-profile)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
