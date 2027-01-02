# Examples by physical question

[Proof index](../README.md#proof-index) · [All claims](../COVERAGE.md) · [Paired measurements](../WET_LAB_EVIDENCE.md) · [CPU commands](CPU_REPLAYS.md)

Use a claim page to see exactly what Lean proves. Each replay below concerns the revision in the linked record. Later engine changes can affect a result. Measurements can test one prediction while leaving other parts of the model open.

- [Fluid flow and periodic fields](#fluid-flow-and-periodic-fields)
- [Channels and membrane voltage](#channels-and-membrane-voltage)
- [Pumps and chemical energy](#pumps-and-chemical-energy)
- [Motors and motion](#motors-and-motion)
- [Membrane shape and rupture](#membrane-shape-and-rupture)
- [Cell growth and replacement](#cell-growth-and-replacement)
- [Reactions and assembly](#reactions-and-assembly)
- [Uptake and washing](#uptake-and-washing)
- [Earlier reviews and repairs](#earlier-reviews-and-repairs)

## Fluid flow and periodic fields

<a id="tube-history"></a>

**Can a round trip hide a concentration error?** Start two chambers at 1 amol in 3 pL each. Move ⅛ pL from left to right over one second, then reverse for one second. In exact arithmetic both stay at ⅓ µM. With 4,096 steps per leg, the amount on the left decreases in ticks of 2⁻⁵³ amol and the amount on the right increases in ticks twice that size.

Every forward packet lies between 91,625,968,981 and 91,625,968,981.5 small ticks. The nearest debit is 91,625,968,981 ticks. The nearest credit on the coarser grid is 91,625,968,982. The extra tick per step gives a total excess of 2⁻⁴¹ amol just before reversal. The [return leg](../PROGRESS.md#d607-history) removes it. A limit on the fraction withdrawn protects the donor from depletion but cannot bound this accumulated drift by itself.

For several feeders, let wᵢ be the pL contributions of old pools to one new pool of volume V, including what stayed in place. If wᵢ ≥ 0 and Σwᵢ ≤ rV, previous concentration errors bounded by E contribute at most rE. A local error δ raises the bound to rE + δ. Repeating with r = 1 gives the initial error plus the sum of local errors. With fresh replacement, δ ≤ (1 − r)E suffices to keep the bound at E.

The [reader](../checks/tube_history.py) applies the same rational row to the old reported concentrations and the exact concentrations. The difference between the first prediction and the new reading measures local error. Rounding its maximum up to the next multiple of 2⁻⁶⁴ µM gives a bound **after** the step. The [proof](../claims/tube-passive-history.md) allows donors and weights to change each step. It assumes these local bounds and positive endpoint volumes.

<a id="tube-packets"></a>

**What if both chambers settle the same packet exactly?** Let c = 6004799503160661/2⁵⁴ µM, the nearest binary64 value to ⅓. For the steps in this example the two reported transfers for a signed liquid change d pL are d/4 and dc/4 amol. Their sum differs slightly from d/3. Keeping both packets exactly gives a chamber that has gained x pL a stock of 1 + x(1+c)/4 amol in 3+x pL. The other chamber uses −x.

For |x| < 2 pL the two stocks sum to 2 amol. Both exact quotients lie strictly within 2⁻⁵⁵ µM of c, so each rounds back to c. This lets the [induction](../CellsProofs/Tissue/TubeHistory.lean) reuse the packet rule at the next step, including after a reversal. It assumes the stated packets and liquid volumes. It gives no such guarantee for a [nearly empty chamber](#tube-drain).

<a id="tube-guard"></a>

**When must a withdrawal be refused to preserve concentration?** A passive mixed donor with no inflow or reaction should keep its starting concentration. First check the liquid and solute reserves separately. For an admissible withdrawal use the proposed **stored** volume w > 0 in pL. Let c be the target in µM, r the eventual reading, τ the relative tolerance in [0,1) and k = 1 − τ. Both concentrations are nonnegative.

The [relative test](../CellsProofs/Tissue/TubeGuard.lean#L22) |r − c| ≤ τ max(r,c) is equivalent to **k c w ≤ r w ≤ c w / k**. Every term is in amol. For old stock A and sum P of the individual outward packets put m = A − P. If stock rounding has relative error at most α and division at most β, [Lean bounds](../CellsProofs/Tissue/TubeGuard.lean#L74) |r w − m| by E = (α + β + αβ)m. The CPU reader checks the premises with β = 2⁻⁵³ and α equal to β for default settlement or zero for exact settlement.

| Before accepting the step | What follows from the error bound |
| --- | --- |
| m + E < k c w | The reading must be too low. |
| k (m − E) > c w | The reading must be too high. |
| k c w ≤ m − E and k (m + E) ≤ c w | Every allowed reading passes. |
| Otherwise | The interval alone leaves the decision open. |

Equality at a tolerance edge counts as a pass. To [resolve a close case](../CellsProofs/Tissue/TubeGuard.lean#L132), take the first and last binary64 values in the allowed concentration range. At either edge let a < b be the adjacent words straddling the cut. With the proposed stock x after settlement, compare **2x** to **(a+b)w** using exact arithmetic. Above the midpoint the quotient rounds to b or higher. At equality the word with an even low bit wins. This test needs the spacing and nearest-rounding assumptions. The proof treats them as hypotheses.

In the [parallel-flow example](../CellsProofs/Tissue/TubeGuard.lean#L163), start with 1 amol in 1 pL. Over one second the two discharges withdraw 1 − w and a tiny second volume. The small rate rounds away when added to the large one, but the donor still sends both solute packets for that edge. At τ = 2 × 10⁻¹³, the lower edge lies between 1 − 1802 × 2⁻⁵³ and 1 − 1801 × 2⁻⁵³ µM.

| Stored w (pL) | Second volume (pL) | Default concentration | Exact settlement concentration |
| --- | --- | --- | --- |
| 3/2¹⁴ | 3603w/2⁵⁴ | Inside | Too low |
| 5/2¹⁵ | 3603w/2⁵⁴ − 2⁻⁷⁰ | Too low | Inside |

In the first row the exact stock puts the quotient on the midpoint. The lower word is even. In the second row the exact stock puts it just above the midpoint. Rounding the stock first changes the decision in each case. [Check the volume separately](../PROGRESS.md#d610-guard) even when the concentration passes. This diagnostic applies to one donor and one stage. It makes no claim about a changing concentration under inflow, diffusion or chemistry.

<a id="tube-bounds"></a>

**Which pressures bound a passive component?** Take the lowest and highest of its pressure ports and reduced wall loads. Include a fixed gauge if the component floats. Above the upper limit every edge leaving that set of nodes would carry flow outward, while every wall there would absorb liquid. With zero imposed injection this is impossible unless the set is closed and has no wall or pin. [Anchoring rules that out](../CellsProofs/Tissue/TubeBounds.lean#L87). Negating the pressures gives the lower limit. In the [CPU example](../PROGRESS.md#d614-wall), a second component has pins at 1 and 0 Pa and two unit conductances. Prescribing an injection of ±10 pL/s gives middle pressures of 5.5 or −4.5 Pa. Neither drive changes the bound on the first component.

**Can the rate pass while the volume fails?** Start at rest with 1 pL, compliance C = 10¹¹ pL/Pa and no wall drag. A port feeds the wall through conductance g = 0.1 pL/(Pa s). The port and exterior pressures cancel. For active pressure a and step h, the exact midpoint rate is u = −a/(1/g + h/(2C)). The [proof](../CellsProofs/Tissue/TubeBounds.lean#L170) uses the binary64 value of g. At h = 10¹² s and a = 2⁻⁴⁴ Pa, reporting zero misses by only 3.79 × 10⁻¹⁵ pL/s but leaves about 0.00379 pL too much liquid.

Given a [rate enclosure](#tube-certificate) [lo, hi] and reported rate r, let E = max(|lo − r|, |hi − r|). For h > 0, the positive lower volume V₀ + h lo certifies positivity throughout the interval. The volume error before storage is at most hE. Compare this to 10⁻¹⁰ max(V₀, V₀ + hr) and [account for final rounding separately](../CellsProofs/Tissue/TubeBounds.lean#L148).

<a id="tube-certificate"></a>

**Why can a sealed wall fail the rate test?** Consider a component whose prescribed pressures are exact. Recompute the residual of each free row at the reported pressures using the original wall loads. Let P and N be the sums of the positive and negative residual parts, both as magnitudes. Sum the error equations over the nodes with positive pressure error. Internal flows cancel and every cut flow is outward. The [total positive rate correction](../CellsProofs/Tissue/TubeCertificate.lean#L38) is at most P. Negating the errors gives the bound N. Thus each trial rate t encloses the exact rate in [t−N, t+P].

In a closed component with [only one wall and no pressure port](../CellsProofs/Tissue/TubeCertificate.lean#L103), the rate equals the sum of injections. In particular it is zero for an isolated wall without a source. With zero drag and pressure rounding error ε, the interval still extends 2C|ε|/h from zero at step size h. A shorter step makes this **rate** test harder even though the exact wall volume stays fixed. The [bench-scale example](../PROGRESS.md#tube-certificate) uses 1.35 mL/kPa compliance, or 1,350,000 pL/Pa.

**Can a discrete pressure decay be read as an exact exponential?** For a passive wall let τ = C(R + η) with hydraulic resistance R and wall drag η. Put x = h/(2τ) in (0, 1). The [midpoint multiplier](../CellsProofs/Tissue/TubeNetwork.lean#L169) is (1−x)/(1+x). For the remaining fraction f after n equal steps, [Cauchy’s mean value theorem gives](../CellsProofs/Tissue/TubeDecay.lean#L74)

```text
x²/3 < −τ log(f)/(n h) − 1 < x²/(3(1−x²)).
```

The fitted decay rate is high and the fitted time constant is low. These bounds apply to numerical steps, independently of the [experimental timing comparison](../PROGRESS.md#fr67-readouts).

**What if two cubes nearly touch?** Two 0.5 µm cubes sit 0.525 µm apart, center to center. With a background just below the independently calculated threshold, the [D583 CPU offer](../PROGRESS.md#d583-gap) came back positive. A translation check alone could miss that error. [D585](../PROGRESS.md#d585-gap) correctly refused this case and accepted the neighboring positive offer. [Replay both sides of the threshold](CPU_REPLAYS.md#replaying-the-d585-checks)

**Does crossing a periodic boundary change what a moving cell senses?** All 48 translated pairs agreed on three revisions. Both positions gave the wrong decision in 12 pairs on [D576](../PROGRESS.md#d576-moving-offers), three on [D577](../PROGRESS.md#d577-contact) and none on [D580](../PROGRESS.md#d580-contact). On D580 each of 51 error bounds also leaves enough room for the two neighboring decisions. [Repeat the calculation](CPU_REPLAYS.md#replaying-the-d580-checks)

**How much remains after a legal withdrawal?** From one unit, two exact packets of 1/2 and 1/2 − 2⁻⁵⁴ leave 2⁻⁵⁴. Rounding the sum first loses the entire remainder. The [tube check](../PROGRESS.md#tube-remainders) tests admission before credits and stock after credits separately.

**How much faster does a fine pattern fade?** [Periodic diffusion](../PROGRESS.md#d572-periodic-diffusion) predicts that halving the spacing divides the time to the same relative amplitude by four. [Two solution experiments](../PROGRESS.md#pattern-pitch) let us check that ratio without fitting a common diffusivity. In a [channel image with a missing edge](../PROGRESS.md#partial-channel-profiles), decay is easier to resolve than conservation of the mean. [Replay both calculations](CPU_REPLAYS.md#replaying-the-d572-checks)

<a id="tube-reserve-error"></a>

**Why does a reserve help concentration accuracy?** Suppose a passive mixture should end at concentration c. At reported amount x and positive volume w, the error before rounding the division is |x − cw|/w. If a withdrawal leaves 4t pL and the host reports 5t amol instead of 4t, the error stays at ¼ µM however small t gets. The [two simulated examples](../PROGRESS.md#fr67-conditioning) use t = 2⁻⁵⁴ or 2⁻⁵⁵.

For initial volume v, a gross withdrawal up to fraction f and a nonnegative credit leave at least (1 − f)v in exact arithmetic. Let ε bound the amount error in amol, δ the volume error in pL and ρ the final rounding in µM. If δ < (1 − f)v, [the error in the readout](../CellsProofs/Tissue/TubeTransport.lean#L420) is at most ρ + (ε + |c|δ)/((1 − f)v − δ). This bound needs supplied error limits. It gives no guarantee at f = 1.

<a id="tube-outlets"></a>

**Can splitting a withdrawal change the donor?** In a passive, well-mixed step, [each receiver](../CellsProofs/Tissue/TubeOutlets.lean#L36) must receive c times its liquid gain to retain the common concentration c. Sum all packets to that receiver first, including parallel edges. If every receiver gets the right amount, so does the donor. The converse fails when two errors cancel.

For two allocations with the same total withdrawal Q, let E₁ and E₂ be the amounts sent in excess of cQ. Before rounding the endpoints, the [difference in donor concentrations](../CellsProofs/Tissue/TubeOutlets.lean#L68) is (E₂ − E₁)/(V − Q). Withdrawing almost all of 3 pL in [the replay](../PROGRESS.md#fr67-outlets) turns a difference of 5 × 2⁻⁵⁶ amol into 5/32 µM. Adding more receivers does not remove the [spacing constraint](../CellsProofs/Tissue/TubeOutlets.lean#L179) when all their increments lie on the same grid.

**How much does the default reserve protect?** Write u = 2⁻⁵³ and f for the stored binary64 value of 0.90. For each exact liquid share q, assume the rounded withdrawal differs by at most 3uq and the solute packet differs from cq by at most 5ucq. The [liquid guard](../CellsProofs/Tissue/TubeOutlets.lean#L99) then implies Q ≤ fV/(1 − 3u). These bounds scale with the volume withdrawn, so summing them introduces no factor for the number of outlets.

Allow 2ucV for settling the donor amount, 5uV for its final volume including the rate sum, and u times the magnitude of the unrounded final quotient for division. Under these budgets, [Lean bounds](../CellsProofs/Tissue/TubeOutlets.lean#L139) the one-step error by **1.3 × 10⁻¹⁴ c**. The theorem takes the budgets as hypotheses. The reader checks them on the admitted default-cap cases and reconstructs the liquid shares from the specified products. Cap 1 has no such margin.

<a id="tube-split"></a>

**Can the face ledger balance while a mixed concentration changes?** Start both chambers at c µM. Move q pL and p amol from volume v to volume w. The [exact errors](../CellsProofs/Tissue/TubeTransport.lean) are (cq − p)/(v − q) at the donor and −(cq − p)/(w + q) at the receiver. The amount p cancels in the sum for every p, while uniformity requires p = cq. Rounding the endpoints can even change the sign of the smaller error.

For a near-unit withdrawal q = 1 − n × 2⁻⁵³, the exact core share 3q/4 fits the binary64 grid on [½,1) only when n is divisible by four. For each share s, let u be the rounded volume and x the rounded amount. The identity x + (cu − x) + c(sq − u) = csq separates the two missing terms. The [control](../PROGRESS.md#fr67-split) debits and credits the same expanded amount before rounding. It does not alter the withdrawal cap.

<a id="tube-drain"></a>

**Why can two accurately rounded stocks still need a balance?** Start two mixed chambers at 1 amol in 3 pL each. Leave 2t pL in the donor, with t = 2⁻⁵². A binary64 receiver amount in [1,2] amol has the form 2 − kt for an integer k. If the two stored amounts sum to 2, the donor has kt amol and its concentration is k/2 µM. That is at least ⅙ µM away from ⅓. To get within ε < ⅙ µM, [the balance outside these two numbers](../CellsProofs/Tissue/TubeDrain.lean#L67) must have magnitude at least 2t(⅙ − ε) amol.

**What has to survive the withdrawal?** Start with amount x and volume v. Let c be the stored concentration, q the intended liquid withdrawal, p the amount debited and w the reported remaining volume. Before rounding the final division, the departure from c is

```text
(x − p)/w − c = [(x − cv) + (cq − p) + c((v − q) − w)] / w.
```

Even when p = cq, [two errors can remain](../PROGRESS.md#fr67-drain). The exact debit includes (x − cv)q/v, the withdrawn share of the original division residual. The volume difference needs its own accuracy check. At positive stock, the gross cap on proportional solute withdrawals is equivalent to the liquid cap. At zero stock, check the liquid separately.

For true remaining volume t > 0 and true concentration C ≥ 0, suppose absolute errors in amount and volume are bounded by αCt and βt with β < 1. If rounding the final division contributes at most ρ, [the total concentration error](../CellsProofs/Tissue/TubeDrain.lean#L39) is at most ρ + C(α + β)/(1 − β). The bound depends on relative accuracy of the two remainders. It makes no assumption that the host supplies it.

<a id="tube-area-bounds"></a>

**Does a forward center imply a forward core?** The two [half-area bands](../claims/tube-layer-carriage.md) meet at s = ½ in enclosed area s = (r/R)². A band mean is twice the integral of axial velocity over that half of s. One velocity at the center cannot determine that integral.

For [run 10](../PROGRESS.md#d586-tube-profile), assume axial symmetry and a no-slip wall. On each span bound the profile by the lower and higher of its two readings, widened by a common allowance. If a span crosses ½, clip its width on each side while keeping the full range. The [integral bounds](../CellsProofs/Tissue/TubeTransport.lean#L296) then apply. At fixed marker positions the clipped widths are affine in 1/R² between crossings R² = 2r², so the reader evaluates all crossings and the interval ends.

The trial identifies negative rim flow under these assumptions. If a separate total flow measurement gave Q ≥ −δ and the rim contributed at most −u with u > δ ≥ 0 in the same units, the core would contribute at least u − δ. The published total uses the same velocity profile.

**Does returning the liquid put the tracer back?** In the [tube cycle](../PROGRESS.md#fr67-cycle), the wall returns to 8 pL while 31/36 amol of tracer reaches the ports. [Fixed conductance ratios](../claims/tube-pressure-flow.md) prevent net pumping under the stated boundary conditions. Changing those ratios can transfer liquid between ports. The [measured profiles](../claims/tube-layer-carriage.md) show when the assumed velocity shape is plausible.

**Can two pressure records predict a third?** At a shared nominal bore the 50 and 100 mm outlets predict a 7.6 s decay at 200 mm. The [graph reads about 7.7 s](../PROGRESS.md#fr67-cycle-evidence). The [wall calculation](../claims/tube-wall-work.md) explains which properties must stay fixed and how a midpoint step changes the observed volume ratio.

**How much timing uncertainty would cover a whole series?** In a [standpipe experiment](../PROGRESS.md#fr67-readouts) all six half-times increase with outlet length. Even after varying the lengths within their printed intervals, one straight line needs an extra 10.45 s on each side of the time intervals. Changing standpipe diameter tests a different assumption about storage.

**Does zero net flow guarantee a safe withdrawal?** Two mixed 8 pL chambers can each send 4 pL and stay within a half-volume cap. [One floating-point step more in both directions](../PROGRESS.md#fr67-counterflow) breaks that cap. In both cases the net liquid transfer is exactly zero.

For tube networks, also check [pressure solvability](../PROGRESS.md#fr67-pressure-existence), [the original wall load](../PROGRESS.md#fr67-wall-trial), [the outward tracer profile](../PROGRESS.md#fr67-pulse) and [gross withdrawal limits](../claims/tube-donor-reserve.md). The [bench arithmetic](CPU_REPLAYS.md#checking-tube-flow-and-storage) runs without Cells. Host comparisons await a published engine.

**Can a correctly rounded concentration give the wrong decision?** At 16 ms no single binary64 debit gives both required signs when subtracted exactly from two adjacent thresholds. Keeping the small remainder separately resolves both in the [independent calculation](../PROGRESS.md#d574-adjacent-offers). [Check the integral and the rounding separately](CPU_REPLAYS.md#replaying-the-d574-checks).

**Can all the offers be in order and still have the wrong sign?** On D573, all six [withdrawal series](../PROGRESS.md#d573-peer-order) were ordered. In the four cases closest to zero, the [independent integral](../PROGRESS.md#d573-short-lag) put the concentration above zero each time. The default CPU calculation refused all four. [Replay both checks](CPU_REPLAYS.md#replaying-the-d573-checks). [D575](../PROGRESS.md#d575-contact) preserved peer order and the signs implied by the stored inputs. It still accepted some nonpositive offers and refused some positive ones when checked against the integral.

[D571 periodic contact](../PROGRESS.md#d571-periodic-response) passed all 208 earlier CPU checks. The meter itself matched the nearest reading on all 96 audit histories. Near depletion, the CPU accepted four zero and four negative [exact offers](../claims/periodic-cube-response.md) as positive. After extreme signed returns, the meter retained the residual while the [uniform spectrum](../PROGRESS.md#d571-periodic-mass) lost it in 12 of 24 cases. [D575 preserved it in all 24](../PROGRESS.md#d575-contact) and matched all 18 peer-only signs. [Replay D571](CPU_REPLAYS.md#replaying-the-d571-checks).

[Field timing and port balances](../PROGRESS.md#d540-field-clock) agreed at every tick in 60 comparisons of split and unsplit steps with the same net transfers. Removing the saved corrections during contact left opposite errors of 2⁻⁵⁶ fmol on the two ports. A total alone would have missed them. [Lean proof](../claims/moving-port-inventory.md#lean-proof) · [CPU replay](CPU_REPLAYS.md#field-clock-replay)

[Box contacts on D552](../PROGRESS.md#d552-replay) passed all 16 field events and 80 allocation and return checks. Compiled CPU JAX now samples 1 and 2 mM in the two adjacent boxes that both read 2 mM on [D540](../PROGRESS.md#d540-box-contact). The [exact proof](../claims/overlapping-field-exchange.md#lean-proof) assumes correct voxel weights. Near-total depletion still exposes a separate rounding limit.

The two-reservoir solve now has a proof of invertibility from positive volumes and nonnegative conductances and timestep. Across the Item 5 CPU changes, all 616 saved arrays matched byte for byte in five release-window and restart worlds. Two independent fumarase experiments found greater conversion at two hours with added phosphate. Only one also measured the plateau in both arms. [Reservoir proof and direct solves](../PROGRESS.md#fr84-reservoir-solvability) · [Release histories](../PROGRESS.md#item5-release-history) · [Fumarase measurements](../PROGRESS.md#fr89-fumarase-modifier)

<a id="field-debit-spacing"></a>

**Can rounding the debit lose an entire positive stock?** Take a 1 fmol voxel and use ticks of 2⁻⁵⁵ fmol. Two equal shares end at one and two ticks. The first debit rounds up to half the stock. The second is exact. Together they are two ticks below the initial stock, a midpoint that rounds up to the full stock. Even rounding the **exact combined** debit gives a four-tick remainder. [No single debit word](../CellsProofs/Tissue/FieldDepletion.lean#L108) gives three ticks. If the initial shares and endpoints remain available, a [two-word sum](../CellsProofs/Tissue/FieldDepletion.lean#L147) recovers all three under the stated bit budget.

**Could the compiler change the answer when both debits are exact?** Let each share end at 2⁻⁵⁴ fmol instead. Each debit is ½ − 2⁻⁵⁴. Adding the debits to zero and subtracting once leaves 2⁻⁵³. Posting the first directly to the voxel puts the remainder halfway between ½ and the next number above it. Rounding to even leaves ½. Subtracting the second leaves 2⁻⁵⁴. Both port orders give the same answer within either method. [The D586 comparison](../PROGRESS.md#d586-field-returns) checks the value as well as the permutation.

<a id="one-word-return"></a>

**Can eight exact debits leave the wrong stock?** Split 1 fmol into eight equal shares. Each starts at 2⁵³ ticks of 2⁻⁵⁶ fmol. Return the endpoints in the table by adding signed changes to a zero buffer in increasing order of debit size. The last column adds the starting stock of the first k shares to that rounded sum. It excludes the untouched shares.

| k | Endpoint ticks | Exact cumulative ticks | Ticks retained after rounding |
|---:|---:|---:|---:|
| 1 | 11 | 11 | 11 |
| 2 | 5 | 16 | 16 |
| 3 | 5 | 21 | 20 |
| 4 | 5 | 26 | 24 |
| 5 | 3 | 29 | 24 |
| 6 | 1 | 30 | 24 |
| 7 | 1 | 31 | 24 |
| 8 | 1 | 32 | 24 |

Every individual change fits in binary64. So does the exact total change. [Lean proves](../CellsProofs/Tissue/RoundedReturns.lean#L162) that the sequential sum loses eight ticks regardless of the tie rule. This example separates three questions.

- **Can one net debit reach the target?** Let the initial stock be S and the target R, with S and S/2 representable and 0 < R < S/2. Any successful debit lies between S/2 and S. [Sterbenz subtraction](../CellsProofs/Tissue/RoundedReturns.lean#L23) is exact there. The [only possible debit](../CellsProofs/Tissue/RoundedReturns.lean#L45) is S − R. Near 1 fmol the spacing immediately below S is eight of these ticks. A target of 32 ticks is reachable. A target of nine is impossible.
- **Will sequential accumulation find it?** Count ticks on a shared binary grid. If positive postings total at most 2⁵³ ticks and the magnitude of negative postings is also at most 2⁵³, [every order](../CellsProofs/Tissue/RoundedReturns.lean#L118) is exact for a representable final stock. The table exceeds this sufficient budget.
- **What if we retain the low word?** Starting at S, apply each representable signed change with the existing two-word addition. If all withdrawals together can be funded and S plus all deposits is below 2¹⁰⁶ ticks, [all orders](../CellsProofs/Tissue/RoundedReturns.lean#L222) preserve the exact sum in two words. This needs finite operations and exact addition residuals. It cannot repair a change that lost information before entry. [CPU controls](../PROGRESS.md#d588-returns)

<a id="split-returns"></a>

**When is a second word needed?** Start each of four ports at 2⁵⁴ ticks and leave one tick at each port. Subtracting its starting stock from each endpoint gives −2⁵⁴ + 1. Nearest-even rounding yields −2⁵⁴. Even an exact sum of those four rounded debits leaves zero ticks. TwoSum also returns the omitted +1 for each port.

For a staged amount *a* and returned amount *b*, write *b − a = h + l* with *h* rounded and *l* the exact residual. Because −*a* and *b* both fit in a word, *h* lies between them. [Lean proves](../CellsProofs/Tissue/SplitReturns.lean#L25) that the withdrawals in the two words total at most *a*, and the credits at most *b*. This holds even when the error has the opposite sign to the change.

Post all nonpositive words to the two-word stock, then all positive words. A nonnegative unallocated reserve funds the updates together with the staged amounts. Every prefix stays between that reserve and the larger endpoint stock. With finite nearest arithmetic, exact TwoSum and both endpoint stocks below 2¹⁰⁶ ticks, [either pass can use any order](../CellsProofs/Tissue/SplitReturns.lean#L121). For [arbitrary interleaving](../CellsProofs/Tissue/SplitReturns.lean#L109), the initial stock plus all positive postings must fit the same sufficient budget. A temporary zero in this calculation is an arithmetic intermediate. The result says nothing about grid acceptance or heat.

[Results and a counterexample](../PROGRESS.md#d591-split-returns) · [CPU command](CPU_REPLAYS.md#d591-split-returns)

<a id="debit-pairing"></a>

**Can regrouping the additions fix the result?** Suppose each of the eight shares ends at three ticks. Summing the eight identical debits one at a time leaves 16 ticks instead of 24. Changing the order does nothing. Pairing equal values for three rounds doubles a binary number at each step. That leaves 24 ticks exactly.

A fixed balanced tree can fail on other inputs. Take endpoints of 8, 4, 4, 3, 2, 1, 1 and 1 ticks. Pair adjacent debits. Relative to the starting stock of each pair, the rounded sums leave 12, 8, 4 and 2 ticks. The next level leaves 20 and 8. At the last tie the result rounds to 32 instead of 24. Summing these debits one at a time in the given order leaves 24.

[Lean proves](../CellsProofs/Tissue/DebitPairing.lean#L130) that some grouping makes every addition exact whenever each **signed debit** and the total fit in one word. This includes simultaneous withdrawals and deposits.

Start with all the terms on a common binary grid. A zero can be added to any term. Otherwise remove the common factors of two. Two odd words add exactly because the sum has at most one extra bit and is even. If only one term is odd, leave it until last. The total is then odd too. Each of those two odd values fits in 53 bits, so their difference is even and fits after removing a factor of two. That difference is the total of the remaining terms. Group those first, then add the lone odd term.

For example, a one-tick debit vanishes if added to either +2⁵⁴ or −2⁵⁴ first. Combining those two large terms first leaves zero. Adding the one tick now works.

For a positive target below half the stock the [converse](../CellsProofs/Tissue/DebitPairing.lean#L184) holds too. The stock and its half must be representable, and every operation must have enough exponent range and use nearest rounding. No grouping can produce an unrepresentable net debit. The [CPU comparison](../PROGRESS.md#d589-pairing) separates the engine’s actual result from the alternative groupings.

<a id="many-port-returns"></a>

**Can a growing share spoil a sum whose endpoints both fit?** Count amounts in common binary ticks. Let r be the untouched stock, and sᵢ and fᵢ the staged and final shares. Remove sᵢ and credit fᵢ before moving on. Putting every growing share first gives the largest possible intermediate stock, **r + ∑ max(sᵢ, fᵢ)**. All paired orders stay below 2¹⁰⁶ ticks exactly when this maximum does. If every share shrinks, the initial stock suffices. Removing *all* shares before crediting any requires only the two endpoint bounds, even if the two passes visit ports in different orders.

The [two-word proof](../CellsProofs/Tissue/PortReturns.lean#L117) assumes nonnegative stocks, individually representable signed postings, nearest rounding and exact addition residuals. The budget suffices for exact recovery. Exceeding it alone does not imply loss. For a [concrete loss](../CellsProofs/Tissue/PortReturns.lean#L253), take r = 1, tick = 2⁻¹⁰⁵ fmol and two ports 1 → 2¹⁰⁵ + 2⁵³ and 2¹⁰⁵ → 1. Crediting the first before removing the second reaches 2¹⁰⁶ + 2⁵³ + 1. Two ties round down, first the high word and then its residual. The sum loses one tick. [Both CPU backends](../PROGRESS.md#d587-recovery) reproduce it.

**Can a positive endpoint arise during passive transport?** For N equal shares, let x be a staged concentration, y the corresponding receiver concentration, b the fixed bath concentration and a the dimensionless permeability step for both membranes. A forward Euler update U sends (x, y) to (x + Na(y − x), y + a(x + b − 2y)). With 0 ≤ Na ≤ 1 and 0 ≤ 2a ≤ 1 each result is a convex combination. For this affine system with fixed coefficients within a step, the [explicit ARS update](../CellsProofs/Tissue/FieldDepletion.lean#L189) averages the input and U applied twice. It preserves x,y ≥ b > 0 in exact arithmetic. A separate operation returns the slots to the voxel.

The finite-field exchange proof accounts for heat when a changed staging volume mixes back into a uniform field. Under extreme depletion the [earlier single-debit calculation](../PROGRESS.md#d502-total-depletion) reached three of nine endpoints. The [D606 replay](../PROGRESS.md#d606-field) reached all nine with zero mixing heat. Two experiments resolve local release. Two [dialysis controls](../PROGRESS.md#d586-dialysis) report a positive residual concentration. Complete donor-to-field recovery remains open. [Field proof and numerical finding](../claims/continuum-field-exchange.md) · [Paired measurements](../WET_LAB_EVIDENCE.md#pair-finite-donor-field-recovery)

In the original multi-port replay, two opposing transfers restored the shared 1 fmol voxel and released 0.337166 pJ at 310 K. All 32 ordinary and 12 trace-stock heat observations passed. All six three-port allocations matched across declaration orders. Both two-port orders originally refused and rolled back at the positive endpoint of 3 × 2⁻⁵⁵ fmol. [Both now recover that stock](../PROGRESS.md#d606-field), including in the buffered kernel. [Landed replay](../PROGRESS.md#fr84-landed-multiport) · [Allocation and conservation](../claims/overlapping-field-exchange.md) · [Heat balance](../claims/overlapping-field-heat.md) · [Experimental scope](../WET_LAB_EVIDENCE.md#pair-overlapping-donors-field-budget)

At a division boundary count the grid once. During an exchange subtract pending uptake from the cell and grid total. The published increment grid preserved a 2⁻⁴⁰ fmol transfer over a 55,000 fmol background and matched all 17 signed energy references in each backend. A combined run with division and changing active ports remains open. [Moving-port inventory](../claims/moving-port-inventory.md) · [Increment arithmetic and rounding](../claims/field-increment.md)

When mixing conserves total ligand and buffer, Lean proves that equilibration of the chemical forms can only lower or preserve their ideal free energy. Eight cases passed across 22 NumPy and compiled CPU observations. Two independent labs measured ionization enthalpy and equilibrium constants. A direct measurement of the free-energy loss for a complete mixing event remains open. [Proof and replay](../claims/buffered-field-mixing-heat.md) · [Paired experimental evidence](../WET_LAB_EVIDENCE.md#pair-buffered-field-mixing-energy)

## Channels and membrane voltage

[D571 active channels](../PROGRESS.md#d571-supply-read) read the same midpoint dose as 0.60 on the host and 0.50 in compiled CPU JAX near the normal threshold. Lean bounds the effect of dose error on availability. The [transport check](CPU_REPLAYS.md#replaying-the-d571-checks) compares potassium changes directly with a preloaded cell. [Both paths agreed on D575](../PROGRESS.md#d575-sensor), including the potassium changes.

With all outside voltages fixed and positive capacitance at every free cell, the diagonal capacitor solve gives the unique solution of the full charge equations. A test with a free outside node shows why that condition matters. Forcing the shortcut missed by 31.25 mV. Cells selected the full solve. [Proof and assumptions](../claims/grounded-capacitor.md) · [Voltage and charge checks](../PROGRESS.md#grounded-capacitor)

The Hill transfer factor has a simple experimental signature. If independent IP₃ and calcium factors explain channel opening, increasing IP₃ gives the same fold change at both calcium levels. Two independent preparations gave gain ratios of about 6.42 and 1.84 against the predicted 1. The quantitative discrepancy concerns the use of the factor for whole-channel opening. [Proof and compiled replay](../claims/hill-product-response.md) · [Both wet-lab comparisons](../WET_LAB_EVIDENCE.md#pair-ip3-calcium-separable-opening)

For two electroneutral symport laws, the product of free ion concentrations on each side determines transport direction. In duck red cells, net sodium entry changed sign between 50 and 100 mM external chloride. The 1:1:2 law predicts 64.47 mM from the initial concentrations. This single study tests direction. The exact reversal and absolute rate remain open. [Symport proofs and measurements](../claims/reversible-electroneutral-symport.md) · [Compiled checks and independent-source review](../PROGRESS.md#reversible-symport)

The registered FR-51 channel blocker has proofs for changing voltage and for changing ion concentration on either side of a membrane. The compiled engine passed all 6,546 endpoint concentration checks. Two independent nerve studies support the direction of voltage-dependent proton block. The separate Kir2.1 registration stopped under §3 when the 10 mM trace could not be identified. Both the 10 and 20 mM curves remain unread and unscored. [Blocker proof and evidence](../claims/fr51-weighted-channel-block.md) · [Concentration replay and fault controls](../PROGRESS.md#fr51-concentration-bounds) · [Panama registration stop](../PROGRESS.md#fr51-panama-holdouts)

Two independent groups obtained different sodium–calcium exchanger reversals in guinea-pig heart muscle. The 3:1 law gives −21.15 mV for early whole-cell currents measured at −22 ± 2 and −19 ± 4 mV (SEM). For an excised patch at 25 mM internal sodium, it gives −62.10 mV against a measured +5.0 mV. The predictions use the supplied ion concentrations. [Paired recordings](../WET_LAB_EVIDENCE.md#pair-ncx-ventricular-current-reversal) · [Proof, measurements and scope](../claims/sodium-calcium-exchanger-reversal.md)

Two independent Kir2.1 patch-clamp studies put the steep component of spermine block near five effective charges. In another pair, yeast and plant vacuoles both showed a positive pump-reversal shift when the lumen was acidified. The measured shifts were smaller than the fixed-fuel, tightly coupled prediction. The plant recordings leave the fuel activity quotient open. [Kir block](../WET_LAB_EVIDENCE.md#pair-kir-spermine-steep-valence) · [Vacuolar pump](../WET_LAB_EVIDENCE.md#pair-vacuolar-pump-lumen-gradient) · [Native replays, measurements and scope](../PROGRESS.md#preparation-evidence-review)

Two labs saw both fast and slow closure of wild-type Cx43 at the same −100 mV step. A single relaxation time misses a phase in both preparations. In squid axons, two studies agree that replacing external sodium with potassium depolarizes the membrane, while transferring the original permeability ratios overpredicts the shift in a perfused axon. [Cx43 timing](../WET_LAB_EVIDENCE.md#pair-cx43-single-exponential-clamp) · [Squid voltage](../WET_LAB_EVIDENCE.md#pair-squid-potassium-substitution) · [Measured values and native comparisons](../PROGRESS.md#paired-membrane-physiology)

Two labs measured half-activation of rat SK2 near 0.7 µM calcium. Its timing is harder to reproduce with one closing rate. At low calcium a third study reported an approximately 80 ms rise from 20% to 80%, above the 48.1 ms ceiling inferred from its mean washout at high calcium. A separate study recorded decay after 0.5 and 10 µM pulses into the same nominally calcium-free bath. Closing at two different final calcium levels remains open. [SK2 closing measurements](../PROGRESS.md#fr55-sk2-closing) [Dose comparison](../WET_LAB_EVIDENCE.md#pair-rsk2-calcium-midpoint) · [Timing proof, CPU replay and measurement limits](../PROGRESS.md#paired-transport-and-membrane-measurements)

Mobile carriers can move a ligand even at zero net binder flux. Rabbit heart cells show faster acid arrival with carbonic buffer, and myoglobin increased initial oxygen flux across a polymer film. The Cells comparison follows free and bound ligand separately to both ends of a face. [Measurements, proof and compiled tissue comparison](../claims/forms-face-carriage.md)

Thirteen mitochondrial recordings provide three measured proton-current reversal voltages. Cells reverses in the measured direction at all three gradients. Each predicted voltage falls within its group’s descriptive 95% interval for the mean. Absolute leak current requires a separate calibration. [Measured voltages, uncertainty and proof](../PROGRESS.md#mt1b-buffered-reversal)

At 0 mV, the published Kv1.5 activation curves predict 72.1% retained current at pH 6.8 if both pH conditions share a maximum conductance. A separate pulse in the same study gave 74.5 ± 1.9% (SEM). At +100 mV with the same 10 mM external potassium, acidification had little effect on current. Applying only the measured midpoint shift to the default Cells gate gives 40.5% at 0 mV. With the voltage-only gate, changing extracellular pH gave zero midpoint shift in replays of two protocols whose measured shifts were +11.7 and +17.3 mV. FR-63 subsequently calibrated a pH shift for each of three preparations from its two measured endpoints. A held-out comparison remains open. A second pair tests how potassium affects acid-induced current loss. [Kv1.5 pH comparison](../claims/kv15-ph-activation.md) · [FR-63 calibration and held-out candidates](../../docs/FR63_CALIBRATION_REPORT.md) · [Potassium and pH replays](../WET_LAB_EVIDENCE.md#pair-kv15-acid-potassium-interaction)

For Kv1.5 in HEK293 cells, a density-inhibition curve fitted to the two endpoints predicts a conducting fraction of 0.22 at 300 channels/µm². The same figure gives about 0.23 there, without a pointwise uncertainty. An independent channel count lets a fixed-gate current comparison distinguish changes in availability. [Density comparison](../claims/channel-density-availability.md) · [Clamp proof](../claims/clamped-channel-current.md)

The Cx43 polarity measurements bound the error of the registered single-gate law. The registered two-gate law satisfies the predicted amplitude relation on synthetic clamps and runs in the tissue host under its development flag. Resolving the mixed amplitude in a measured Cx43 trace remains open. [Measurements](../PROGRESS.md#cx43-series-gates) · [Compiled comparison and host replay](../PROGRESS.md#nov21-registered-series-and-withdrawal)

## Pumps and chemical energy

[Quinol oxidase](../claims/quinol-oxidase-stall.md) passed all 90 CPU cases on D563. Doubling the quinone-to-quinol ratio at stall drove the reaction in reverse. Quadrupling oxygen at the same time restored stall. The [oxygen pulse studies](../PROGRESS.md#d563-bd-pulses) support outward proton release. A direct measurement of the reversal remains open. [Proof and replay](../PROGRESS.md#d563-quinol) · [Commands](CPU_REPLAYS.md#replaying-the-d563-checks)

The [ATP synthase machine on D539](../PROGRESS.md#d539-atp-synthase) passed 30 configurations and 22 controls. The [six clamp theorems](../claims/atp-synthase-stall.md#lean-proof) relate voltage, pH and the water convention to zero net ATP production. The [wet-lab comparison](../claims/atp-synthase-stall.md#biological-evidence) remains mixed.

The [mitochondrial charge check](../claims/mitochondrial-combined-charge.md) now covers the low-phosphate anchor and the 10 mM start. Both share the matrix charge invariant. Reusing the combined inventory would miss by 1.385 mmol of charge equivalents per litre of mitochondria. [Initial states, time steps and limits](../PROGRESS.md#mt1b-g5-inventories)

The PEP-dependent sugar law consumes one PEP per sugar imported. Two independent labs support forward phosphate transfer. One measured 0.925 sugar per PEP against 1.00 in Cells. Across the respiratory laws, the nonpumping NADH cycle consumes a chemical proton at zero membrane current, and the quinol oxidase’s oxygen-dependent stall was replayed at every allowed proton count. Two labs measured 6.88–7.32 outward H⁺ per O₂ in the same wild-type oxidase, below the ideal eight-equivalent population. [Sugar transport and evidence](../claims/sugar-phosphotransfer.md) · [NADH oxidation](../claims/nonpumping-nadh-quinone.md) · [Quinol oxidase](../claims/quinol-oxygen-proton.md)

Both ATP-synthase laws now have proofs of the direction of ATP turnover and its stall as fuel load changes. Independent bacterial and yeast experiments both required more proton drive at higher load. At ten protons per three ATP, Cells predicts +26.71 mV inside the bacterial +20 to +30 mV bracket. In yeast it predicts +0.6695 pH, just below the corrected +0.68 to +0.80 endpoint-fit range. [Proof and 36 compiled checks](../claims/atp-synthase-stall.md) · [Two-lab comparison](../WET_LAB_EVIDENCE.md#pair-synthase-ten-proton-stall-shift)

The loaded-rotor proof bounds the error in a trial rate using the exact equation residual. The pump proof covers entry into an initially empty potassium pool. For vesicle pores, two experiments link a visible opening to dye escape. A quantitative cargo-loss comparison still needs the pore state, vesicle volume and calibrated cargo amount for the same event. [Rotor rate](../claims/loaded-rotor-rate.md) · [Empty-pool pump](../claims/empty-pool-pump-rates.md) · [Paired pore evidence](../WET_LAB_EVIDENCE.md#pair-vesicle-pore-dissolved-cargo)

A red-beet proton pump stopped producing measurable current near −147 mV. Using its reported fuel energy and one proton per ATP from a separate assay, Cells predicts −171.66 mV. The paper gives no uncertainty for that endpoint. [Charged and neutral cargo proof, replay and measurement](../claims/atp-cargo-stall.md)

In a measured nucleotide pool, upstream depletion and downstream product predicted 0.822 mM UTP at seven hours, compared with 0.955 ± 0.350 mM measured (SD). The FR-43 development replay checks how much each of two writers contributed and which volume each used. [Shared-pool proof, native runs and measurements](../claims/fr43-shared-writers.md)

Yeast mitochondrial ATP synthase switched from hydrolysis to synthesis as the proton gradient increased. Across the lowest and highest nucleotide loads, the measured stall shifted by 0.74 pH units. The [three-proton model](../claims/mitochondrial-stall-heat.md#biological-evidence) predicts about 0.74, with four intermediate points outside the combined interpolation limits. The [structural ratio of ten protons per three ATP](../PROGRESS.md#synthase-gear-stall) predicts 0.67, just below the endpoint range of 0.68–0.80.

The [voltage and pH proofs](../claims/atp-synthase-stall.md#lean-proof) identify when a change in water activity moves the stall point. The [four structural references](../PROGRESS.md#synthase-clamps) distinguish ideal proton counts from ratios inferred at zero ATP turnover.

In isolated rat liver mitochondria the intermembrane space was up to 0.5 pH units more acidic than the bath. The three-compartment control shows that substituting bath pH can reverse the predicted leak. The uncoupled mitochondrial gradient remains a separate measurement target. [Proton compartment and experimental scope](../PROGRESS.md#mt1b-local-proton-read)

## Motors and motion

<a id="two-site-mobility"></a>

**When does moving a pair dissipate power?** Resolve the forces along the line of centers and the two perpendicular axes. For radii a ≥ b > 0 at positive separation, the translational Rotne–Prager–Yamakawa coupling k in each mode satisfies 0 < k ≤ 1/a and k < 1/b after removing the common factor 1/(6πη). This includes overlap and one sphere inside the other. For scalar forces x and y the mode power, in the same normalization, is

`k(x + y)² + (1/a − k)x² + (1/b − k)y²`.

At least one term is positive unless both forces vanish. For a larger system the [projection proof](../claims/two-site-mobility.md) **assumes** a positive-definite mobility M. Generalized velocity v gives site velocity Jv. The power from JᵀM⁻¹J vanishes exactly when Jv = 0. The [CPU check](../PROGRESS.md#d607-mobility) inverts three scalar two-by-two systems independently, rotates them into the simulation frame and swaps the site order.

<a id="swept-segments"></a>

**How can a reported gap be positive at contact?** For two moving straight segments choose one point on each at the same time. Their difference w gives an attainable distance. Take all four endpoint differences at the start and again at the end. If every such corner c satisfies w · c ≥ w · w, interpolation preserves that inequality. Cauchy–Schwarz then gives a lower bound of ‖w‖ on every separation. This certifies the minimum, including w = 0.

The [reader](../checks/swept_clearance.py) checks the eight inequalities as rational numbers. For a lower clearance L, diameter D and padding p on each wire, set r = L + D + 2p. Require r ≤ 0 or r² ≤ w · w. For an upper clearance U, require U + D ≥ 0 **and** (U + D)² ≥ w · w. The sign check prevents a negative radius from passing after squaring. The upper test uses an attainable distance without padding.

In the [D607 intersection case](../PROGRESS.md#d607-clearance) the two points agree exactly, yet the computed support was 2⁻⁵². The [D614 replay](../PROGRESS.md#d614-clearance) returned zero. Shortening the projection direction cannot remove an additive dot-product error at zero. The [retry proof](../claims/swept-segment-clearance.md) allows separate errors on both candidates before taking their maximum.

<a id="swept-filters"></a>

**Can translating two wires together change which pairs get tested?** A bounding sphere must enclose the start and end points about the center actually stored. By convexity it then encloses the swept chord. For two points within distance h the center distance is at most the two radii plus h. Projecting onto a unit axis bounds the gap between enclosing boxes by h. Roundoff in either test needs its own allowance. When [rounding moves two midpoints apart](../PROGRESS.md#d609-clearance), the nominal half-length can be too small.

**Can both subtraction orders miss motion?** Over one time unit let the two z coordinates change from (2⁻⁵⁵, 1) to (1, 2). Both travels round to 1 and the two signed separations round to −1. Either order gives zero for a true relative speed of 2⁻⁵⁵. The [speed bound](../CellsProofs/Transport/SweptClearance.lean) includes errors in both differences as well as the norm. For linear motion the four endpoint pairs suffice to bound the entire pair of chords.

**Does returning to the same site counts mean the motor used no fuel?** Two [cooperative ring paths](../PROGRESS.md#d582-ring) restored all three counts. One kept the subunit and the other released and replaced it. Each used one ligand and one water. Cooperative heat was zero on both paths, while total heat was about 2.371 kBT. The [motor fluorescence studies](../PROGRESS.md#d582-ring-observations) provide occupancy estimates and leave the heat unmeasured.

[D567 CPU replays](../PROGRESS.md#d567-switch) passed all 112 four-state motor cycles, all 56 rate decisions and all six discrete copy checks. Checking integer totals in each connected group caught the two impossible records that passed the [D564 energy check](../PROGRESS.md#d564-copy-audit). [Run the checks](CPU_REPLAYS.md#replaying-the-d567-checks)

A zero loop sum can hide equal errors on two edges. [D573 redraws](../PROGRESS.md#d573-redraw) lost ln 2 from both log gaps, lowering both switch probabilities from ⅔ to ½. Similarly, a [one-copy move](../PROGRESS.md#d573-site) can preserve a connected group’s total while violating the fixed remainder at both sites. [Reproduce the counterexamples](CPU_REPLAYS.md#replaying-the-d573-checks). [D575](../PROGRESS.md#d575-switch) recovered the two probabilities and rejected all seven transfers that changed the fixed remainders.

[Two structural studies](../WET_LAB_EVIDENCE.md#pair-switch-ring-orientation) found a large change in FliG orientation. The [four-state proof](../claims/switch-cycle-balance.md) gives the condition for zero heat around the loop. [Live measurements](../WET_LAB_EVIDENCE.md#pair-switch-ring-joint-trace) leave that loop unresolved. [Motor bias](../WET_LAB_EVIDENCE.md#pair-motor-signal-bias) rises with active CheY signal, while [dwell distributions](../WET_LAB_EVIDENCE.md#pair-motor-dwell-shape) differ across recordings.

[Swimmer mechanics](../PROGRESS.md#d567-pivot) passed 256 CPU solves and 80 poses. The force-free check requires a consistent resistance matrix and body velocity map. The [swimming studies](../WET_LAB_EVIDENCE.md#pair-swimmer-body-bundle) leave mechanical power open.

The two-step rotor stalls when opposing work per step equals the energy supplied by one ion. At fixed drive, increasing viscous drag slows forward rotation. Six measured sodium-motor speeds follow that ordering. The high-load torque plateau and the absence of a stopped sodium motor leave its quantitative stall open. [Proof and compiled controls](../claims/serial-ion-rotor.md) · [Six measured loads](../PROGRESS.md#fr78-serial-rotor)

## Membrane shape and rupture

[Pressure changes on D556](../PROGRESS.md#d556-pressure) returned a closed membrane to zero applied pressure twice. Its volume changed during each pulse, leaving +0.0008144 pJ of cumulative work. A restart reproduced the row at the first return to zero and the three later rows exactly. [Pressure proof](../claims/coupled-membrane-pressure.md) · [CPU replay](CPU_REPLAYS.md#replaying-the-d556-checks)

When a [closed membrane expands uniformly](../claims/coupled-membrane-dilation.md) at fixed amounts, the enclosed volume scales with the cube of the length and the surface area with its square. Lean proves how those factors enter the chemical energy and force. All 32 CPU cases matched the prediction for energy and force on D552 and D556. In [reversible reactions](../claims/saturable-reaction-balance.md), the same positive multiplier on both directions preserves the equilibrium. Closing the gate stops both directions even under a chemical drive. [Proofs and CPU checks on D552](../PROGRESS.md#d552-replay) · [Replay commands](CPU_REPLAYS.md#replaying-the-d552-checks)

On [D534](../PROGRESS.md#d534-membrane), all 76 membrane cases pass. The two [power and heat failures on D530](../PROGRESS.md#fr69-limits) and the [integer rotor allocation failure on D513](../PROGRESS.md#d513-rotor-products) now have passing replays. The [division comparison](../PROGRESS.md#d534-division) checks both slots in 16 events and tests 6,607 products in each of five execution modes.

Five held-out DOPC rupture rates passed the registered two-sided temperature test. Cells also predicts how the opening and release share the heat. An independent temperature series measured local rotational viscosity, and a nanoscale fluctuation experiment estimated surface viscosity at one temperature. The heat split and the temperature dependence of friction at a critical pore remain open. [Rupture rates and experimental limits](../claims/vesicle-pore-rate.md#biological-evidence) · [Heat and viscosity evidence](../claims/vesicle-pore-heat.md#biological-evidence)

During mechanical division of a liposome, one daughter can rupture while its sibling survives. Cells now reconciles the returned material in both runners. The experiment measured sibling fluorescence and external dye spreading in separate analyses. A same-event measurement of where the ruptured daughter’s contents went remains open. [Rupture at birth](../claims/vesicle-birth-returns.md) · [Sibling fates, Fig. 1d](https://ceesdekkerlab.nl/wp-content/uploads/2019/08/Mechanical-division-of-cell-sized-liposomes.pdf#page=2)

The osmotic volume law has **mixed biological evidence**. Fujiwara and Yanagisawa’s liposomes shrank to about 25% of their starting volume, against 24.56% predicted without fitting. Viallat’s independent single-vesicle measurement gave 31.4% against 30.9%, with a decrease in apparent membrane area. Wolfisberg’s four later volumes were below prediction. In Bhatia’s vesicle, the outer-contour uncertainty spans the difference after accounting for the inward tube. [Paired deflation measurements](../WET_LAB_EVIDENCE.md#pair-vesicle-deflation-direction) · [Claim and primary sources](../claims/osmotic-vesicle-volume.md#biological-evidence)

Three measured rupture rates at each of two temperatures give FR-31 a disclosed comparison for first rupture. Evans and Smith describe an independent vesicle lifetime assay. Linking a particular constant-tension series to its vesicle sizes, exposure times and censoring remains open. A complete rupture returns each molecule to its destination in both assembly runners. [Rate measurements](../claims/vesicle-lysis-threshold.md#biological-evidence) · [Independent study search](../claims/incoming/vesicle-osmosis-evidence.md#independent-fixed-tension-series) · [Rupture receipts in Lean and Cells](../claims/vesicle-lysis-returns.md) · [Independent translation-timing data screened by Search](../claims/incoming/translation-release-evidence.md#fr-40-screening-for-independent-timing-data)

For a vesicle population at a common per-area hazard, survival at the mean area is a lower bound. The initial mean and actual area limits also give a sharp upper bound. In one synthetic mixture the bounds were 25% and 31.25%. Applying them to a preparation requires size data for the same starting cohort. [Vesicle survival bounds](../claims/vesicle-area-survival.md)

## Cell growth and replacement

Across symmetric divisions, sum stocks over living cells and count reaction history from every generation. Lean proves this for any finite split tree under common kinetics and time steps. All 16 two-generation cases on D508 matched the undivided cell’s live stocks exactly. [Lineage proof](../claims/reaction-division.md) · [Two-generation results](../PROGRESS.md#d508-lineage) · [Sibling measurements](../WET_LAB_EVIDENCE.md#pair-division-concentration-inheritance)

Both growth time grids recovered the same dilution work on D503 and D505. Rod heat and spherical electrical work matched fixed-charge predictions. Fixed radius fits steady elongation better than early widening. [Growth proof](../claims/cell-growth-accounting.md) · [Growth results](../PROGRESS.md#d503-growth) · [Rod widths](../WET_LAB_EVIDENCE.md#pair-rod-width-growth-phase)

On D505, NumPy and four compiled CPU JAX modes agreed on all 60 growth decisions and all 60 voxel volume fractions. Both storage modes accepted equality at 3/32 and refused one ULP above 10%. An optimization barrier preserved division when the compiler knew the voxel volume. [Proof](../claims/growth-voxel-limit.md) · [D505 replay](../PROGRESS.md#d505-growth) · [D503 failure and compiler controls](../PROGRESS.md#d503-voxel-limit)

In swollen hepatocytes ATP concentration fell while ATP amount rose slightly. Two rat liver studies found different proteolysis responses under different nutrient and preparation conditions. A quantitative comparison still needs a clearance rate matched to the preparation. [FR-65 proof and measurements](../claims/fr65-turnover-volume.md) · [Saved-run check](https://github.com/Eidosoma/Cells/blob/ae349721e16b3bb4bc056c27b90d4f4bf43ffd83/tests/unit/test_shared_inventory_volume.py#L359-L392) · [Two-lab proteolysis comparison](../WET_LAB_EVIDENCE.md#pair-liver-swelling-proteolysis)

FR-42’s neutral arrival-time labels now have a proof and a compiled comparison. With constant loss and arrivals, every positive final amount up to the available supply determines a unique loss exponent. The label amounts sum to the physical pool. Enabling labels preserved all 42 shared history fields and 76 shared observations bit for bit in the tested tissue. With quadratic loss, the new cohort held 0.24999987 fmol at one second, against the exact ¼ fmol. [Finite-step proof and checks](../claims/fr42-survival-exponent.md) · [Quadratic cohort and blank](../claims/fr42-cohort-shares.md)

FR-38 follows a producer’s RNA through cell replacement. In a [two-replacement replay](../PROGRESS.md#fr38-replacement-energy), the departing cell carried away its unfinished chains and attached RNA. Both machine-return policies preserved the energy balance with zero heat assigned to replacement.

Lean bounds the original producer’s RNA inside a replacement cell by the amount that returned. In registered v1, R1 failed and R2 was inconclusive. A follow-up traced R1 to a difference between gross and net loss. Registered v2 and v3 subsequently passed. In v3 the independent checker confirmed all nine runs, all three readout controls and detection of all 15 planted faults. [Producer balance and restart](../claims/producer-replacement-rna.md) · [v1 verdict](https://github.com/Eidosoma/Cells/blob/81a98ca025ee662a0846aa13868dfc93fa87ea22/docs/DECISIONS.md#L9867) · [v2 verdict](../../docs/history/DECISIONS_D001_D400.md#d381-fr-38s-second-registered-comparison-passes-and-its-independent-checker-agrees-the-pre-rename-stack-lands-fr-54-and-fr-57s-protocol-is-tagged) · [Independent v3 verdict](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/docs/DECISIONS.md#L1968)

Two independent labs measured net taurine loss from red cells recovering from swelling. In trout, the four measured solute changes predicted water loss in sodium and water gain in potassium. Omitting taurine made both estimates worse. The reconstructed concentrations depend on the baseline, and separate production and loss rates remain open. [Flounder and trout measurements](../WET_LAB_EVIDENCE.md#pair-fish-taurine-recovery) · [FR-65 turnover and water replay](../PROGRESS.md#d508-turnover)

How long does released RNA survive? A purified bacterial assay measured the fraction detached, a human ACTB time course gave a 3.35 min chromatin-association half-time, and yeast ASH1 counts declined with a reported half-life of 6.1 ± 2.8 min in 21 cells. Each measurement answers a different part of the question. The Cells chase fraction still needs a cohort marked at detachment and counted again after its marking window closes. [Three measurements, denominators and sources](../claims/release-window-survival.md#biological-evidence)

After delivery, placental lactogen RNA remained detectable in maternal plasma in 4 of 13 women at two hours. In a separate mouse-cell study, recipients unable to make the assayed RNA carried about 370 donor copies per cell at 24 hours. These results test persistence of a source-specific signal and donor attribution. Gross return rates remain open. [RNA measurements and limits](../claims/producer-replacement-rna.md#biological-evidence)

In two mock-treated mouse dendritic-cell replicates, heavy-labelled Actn1 accounted for 17.19% and 10.11% of the paired isotope signal at five hours. The two measurements show how to observe a cohort fraction. Amino-acid recycling limits how closely that fraction follows newly made protein. A common loss rate across cohorts remains open. [Measurements and source accessions](../claims/fr42-cohort-shares.md#biological-evidence)

At the same growth rate, measured fractions of mRNA-bound ribosomes in *E. coli* ranged from 31% to 65% across three nutrient limitations. In hamster cells, tracer measurements followed residues in unfinished and released protein separately. These experiments give observables for the two polymerisation balances. A quantitative Cells comparison still needs matched conditions and pool definitions. [Machine occupancy](../claims/polymerisation-machines.md) · [Residues in transit and released](../claims/polymerisation-residues.md)

In a purified *E. coli* experiment, polymerase remained on DNA after RNA release in 87 of 100 selected traces. Separate recordings also detected new RNA synthesis by retained polymerase. Both Cells options for returning polymerase conserve its pool. The experiment leaves open when that polymerase becomes available to other templates. [Measurement and both engine comparisons](../PROGRESS.md#fr38-terminal-inventories) · [Harden et al., Figures 1 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6978322/)

In a matched Cells control, a donor loses the same amount of labelled protein under transfer and degradation. A receiver gain or a clearance record distinguishes the mechanisms. Imaging of PSD-95 shows label spreading from one spine to two neighbors. The fate of the original label across the whole neuron over 48 hours remains open. Representing a neutral tracer by separate species rows can also change the heat attributed to mixing. [Matched donors](../claims/transfer-or-degradation.md) · [Whole-cell balance](../claims/regional-pulse-balance.md) · [Neutral label diffusion](../claims/neutral-label-diffusion.md) · [Effect on booked heat](../claims/label-mixing-power.md)

## Reactions and assembly

<a id="binding-tilt"></a>

**Does a positive binding response have the right size?** With two exclusive releases, a 1 mM binder and equal free concentrations x = exp(−40) in mM, set p = 1/(2 + x). In direction (1 + s, 1 − s) the exact quadratic response in mM is

`2x(1 + p²) + 2(x + p)s²`.

Rounding each matrix entry to its nearest binary64 value leaves ¼ on the diagonal and −¼ elsewhere. Even exact multiplication then gives just s². [Lean proves](../CellsProofs/Chemistry/BindingTilt.lean) that for |s| ≤ 2⁻³⁰ this retains less than one tenth of the response. At s = 2⁻³⁰ the [stored projection](../PROGRESS.md#d607-binding) is positive and retains about 7.55%. A scalar variance calculation avoids subtracting the large entries.

<a id="gard-grid"></a>

**Why can a catalyst change the sign of the heat error?** In a single balanced addition the stationary catalyst contributes b on each side. The arriving molecule adds its diagonal coefficient d to the cache. A reverse lookup subtracts d from the stored sum S. The resulting heat in units of kBT is `log(1 + b) − log(1 + S − d)`. It is positive for an underestimate of d + b and negative for an overestimate. [Sign proof](../CellsProofs/Chemistry/GardRounding.lean)

At d = 2⁵⁴ the upward spacing is 4. In one word, b = 1 or 2 leaves S = d, including the tie to even. For b = 3, S rounds up to d + 4. The three [v1 readings](../PROGRESS.md#d607-heat) are log 2, log 3 and log(4/5) to rounding precision. The ledger rejects all three. The [v2 cache](../claims/gard-cache-reversibility.md) preserves b on all three and gives zero heat.

<a id="potential-scaling"></a>

**Why change the volume and both amounts together?** Start with 1 fmol, add 48 fmol and keep the volume at 16 pL. Multiply all three inputs by a positive factor s. Both endpoint concentrations stay at 1/16 and 49/16 mM. The [mean chemical potential](../CellsProofs/Chemistry/DividedPotential.lean#L117) stays fixed too.

At each scale, vary the initial n alone, holding the increment d and volume fixed. The [slope](../CellsProofs/Chemistry/DividedPotential.lean#L130) scales as 1/s and the curvature as 1/s². At 310 K, n times the slope is about 0.2089813 pJ/fmol. [D583](../PROGRESS.md#d583-divided-potential) reproduced this for s = 2⁻⁵⁰⁰, 1 and 2¹⁰¹⁸. At the smallest scale all four second derivatives were zero instead of about −5.6363 × 10²⁹⁹ pJ/fmol³. At s = 1 all four passed. At the largest scale the curvature rounds to zero and was left unscored.

<a id="increment-sensitivity"></a>

**What changes if we vary d instead of n?** Hold the starting amount n and the capacity v fixed. Write Φ for the mean chemical potential along the segment n + td, with 0 ≤ t ≤ 1. The [two derivatives](../CellsProofs/Chemistry/IncrementSensitivity.lean) in d average RT t/(n + td) and −RT t²/(n + td)². At d = 0 the integrals are RT/(2n) and −RT/(3n²). Increasing d makes the first smaller and the second larger.

For nonzero d the [CPU reader](CPU_REPLAYS.md#d586-increment-replay) instead starts from the endpoint energy difference. If μ₁ is the final chemical potential, then d Φ′ = μ₁ − Φ and d Φ″ = RT/(n+d) − 2Φ′. It evaluates these identities in decimal arithmetic before rounding to binary64. This isolates the derivative with respect to the signed change from the rule that chose the change.

<a id="joint-curvature"></a>

**Can the mean chemical potential curve upward when both inputs change?** At fixed volume and temperature perturb (n,d) by s(u,w). At position t on the segment the amount moves by s(u + tw). The [second derivative in s](../CellsProofs/Chemistry/JointPotential.lean#L179) at zero is

$$
Q = -RT \int_0^1 \frac{(u+tw)^2}{(n+td)^2}\,dt.
$$

The mean squared displacement per unit s² is M = (u + w/2)² + w²/12. Unless the direction vanishes, M is positive. Thus Φ is [strictly concave](../CellsProofs/Chemistry/JointPotential.lean#L206) wherever n and n+d are positive. At d = 0 and (u,w) = (1,−3), the segment starts by moving up and ends by moving down twice as fast. The signed displacement changes sign at one third of the segment. M is still one, so n²Q/RT must be **−1**. [CPU result](../PROGRESS.md#d588-curvature)

For any d in the domain, −n²Q/RT lies between M times the two endpoint factors (n/max(n,n+d))² and (n/min(n,n+d))². The [CPU test](CPU_REPLAYS.md#d588-directions) checks both inequalities for all directions at each input by testing the two diagonal entries and determinant of each matrix difference. The [certificate](../CellsProofs/Chemistry/JointPotential.lean#L262) uses the symmetric part because Q cannot see an antisymmetric error. The [entrywise check](CPU_REPLAYS.md#d587-joint) still compares the two mixed entries separately.

<a id="increment-series"></a>

**How small is the error near zero change?** Write x = d/n. Differentiate the ideal potential averaged along n + td for 0 ≤ t ≤ 1. Either order of the [mixed derivative](../CellsProofs/Chemistry/IncrementSensitivity.lean#L248) gives the integral of −RT t/(n + td)². At d = 0 the answer is −RT/(2n²). The curvature in d instead integrates a numerator with t², giving −RT/(3n²).

For |x| < 1 the [normalized series](../CellsProofs/Chemistry/IncrementSeries.lean#L79) use powers (−x)ʲ. Multiply the first derivatives by n/RT and the second by n²/RT.

| Derivative | Coefficient of (−x)ʲ |
|---|---:|
| Initial amount | 1/(j + 1) |
| Signed change | 1/(j + 2) |
| Mixed | −(j + 1)/(j + 2) |
| Twice in the change | −(j + 1)/(j + 3) |

All four coefficient magnitudes are at most one. Suppose the computed ratio z satisfies |z| ≤ ⅛ and |z − x| ≤ 2⁻⁵⁵. With a = ⅛ + 2⁻⁵⁵ the discarded tail is at most a¹⁹/(1 − a) < 8 × 10⁻¹⁸. If storage of coefficients, products and sums incurs at most 2⁻⁵² absolute error on inputs of magnitude at most two, the [degree-18 calculation](../CellsProofs/Chemistry/IncrementSeries.lean#L288) has total normalized error below 10⁻¹⁵. A gap of at least 2 × 10⁻¹⁵ between exact normalized answers therefore preserves strict order. Final rescaling, the outer branch and ordering arbitrary adjacent inputs require separate checks. [D587 comparison](../PROGRESS.md#d587-splice)

<a id="binding-curvature"></a>

**How can four accurate entries give a negative response?** Suppose one binder can release either of two ligands. Its concentration is 1 mM. Raise both free log concentrations by the same amount. The base form has projected count zero, and the two releases both have projected count −1. If their probabilities sum to s and the free concentrations are x and y in mM, the [response along (1, 1)](../CellsProofs/Chemistry/BindingCurvature.lean#L64) is

```text
x + y + s(1 − s).
```

The normalized probabilities give 0 ≤ s ≤ 1, so this is strictly positive. When s is close to one, the positive terms can be much smaller than individual matrix entries. [On D589](../PROGRESS.md#d589-binding-curvature) the four entries were approximately ±0.197 mM. Each met the entry tolerance, yet their exact sum was negative.

One way the sign can change is through the probability sum. For any projected counts g and weights p, put m = Σ pᵢgᵢ. [Lean gives the exact correction](../CellsProofs/Chemistry/BindingCurvature.lean#L19)

```text
Σ pᵢgᵢ² − m² = Σ pᵢ(gᵢ − m)² + (1 − Σ pᵢ)m².
```

Even with exact arithmetic after storing the weights, [s > 1 + x + y](../CellsProofs/Chemistry/BindingCurvature.lean#L72) forces a negative result for these two releases. Rounding the matrix entries can cause further loss. A positive result on one direction checks a necessary condition. It leaves all other directions untested.

<a id="binding-anchor"></a>

#### Can we read a small positive response before storing the matrix?

At free logs (−40, −40), the closest four matrix entries are ±¼ mM. They add to zero along the common direction, even though the free concentrations alone contribute a positive response. Project each form's count on the direction first. Both release forms then have count −1 and the base has count 0. The projected variance depends on the tiny base weight, which the four rounded entries lose.

Let *pᵢ* be the stored weights, *S* their positive sum, *gᵢ* the projected counts and *m = Σ pᵢgᵢ / S*. Write *V = Σ pᵢ(gᵢ − m)²*. Subtract the anchor count *gⱼ* first and then the weighted sum of those differences. The resulting sum of weighted squares is

    W = V + S (S − 1)² (gⱼ − m)².

For a largest weight among *N* ≥ 2 forms, [Lean bounds W](../CellsProofs/Chemistry/BindingAnchor.lean#L92) between *V* and (1 + (*N* − 1)(*S* − 1)²) *V*. This compares two centers for the same stored weights. Scaling all weights, computing the probabilities and rounding the arithmetic can introduce other errors. With normalized exponential weights, [the projected derivative](../CellsProofs/Chemistry/BindingAnchor.lean#L142) is the free contribution plus binder total times *W*.

[Seven inputs](../PROGRESS.md#d591-binding-anchor) · [CPU command](CPU_REPLAYS.md#d591-binding-anchor)

<a id="binding-contrast"></a>

#### When does subtracting the largest log weight come too late?

Take a base form and three exclusive forms releasing 7 X, 9 Y or 11 Z from a 1 mM binder. Their log weights at a free concentration of 1 mM are all zero. At free log concentrations (−41, −62, z), the scores are 0, 287, 558 and −11z. With form probabilities pᵢ the [Y,Z entry](../CellsProofs/Chemistry/BindingContrast.lean#L30) is −99 p(Y) p(Z) mM. No form releases both ligands.

Set z to −50 − j × 2⁻⁴⁷ for j = 1 or 2. Near 550 the binary64 spacing is 2⁻⁴³. The two exact Z scores lie 11/16 and 22/16 of one spacing above 550. [Both round](../CellsProofs/Chemistry/BindingContrast.lean#L85) to 550 + 2⁻⁴³. Subtracting 558 now gives identical inputs. But subtracting it **first** gives distinct values near −8.

Lean bounds the increase in the Z weight and the resulting change in the squared partition sum. Even allowing 132 binary64 epsilons on each [response magnitude](../CellsProofs/Chemistry/BindingContrast.lean#L133), the intervals are disjoint. The [rounded-reference theorem](../CellsProofs/Chemistry/BindingContrast.lean#L167) covers the original 128-epsilon test with up to one epsilon of reference rounding. A method retaining more input information is outside this obstruction. [CPU result](../PROGRESS.md#d591-binding-contrast)

<a id="binding-resolution"></a>

**Would correctly rounding each entry fix the sign?** For two unit releases with weights 1, 1/x and 1/y, set D = x + y + xy. Here x and y are the free concentrations divided by 1 mM. The base probability is xy/D. Using this probability directly gives the [common response in mM](../CellsProofs/Chemistry/BindingResolution.lean#L22)

```text
Q = (x + y)(1 + xy/D²).
```

Because 4xy ≤ (x + y)², Q lies between x + y and 1.25(x + y). When both log concentrations are at most −40, [Q is less than 2⁻⁵⁶](../CellsProofs/Chemistry/BindingResolution.lean#L49). Every finite binary64 entry of magnitude above 1/8 is a multiple of 2⁻⁵⁵. So is the exact sum of four such entries. Zero loses the whole response, and [a positive sum exceeds 2Q](../CellsProofs/Chemistry/BindingResolution.lean#L95).

For [equal logs of −40](../CellsProofs/Chemistry/BindingResolution.lean#L224) the four nearest entries are ±1/4. For [−40 and −41](../CellsProofs/Chemistry/BindingResolution.lean#L232) their magnitudes are 7083691434263444/2⁵⁵. Both matrices have two positive diagonal entries and two negative cross entries, so both give zero. Evaluating the grouped expression for Q avoids this particular subtraction. [D589 results](../PROGRESS.md#d589-binding-resolution)

<a id="binding-common-mode"></a>

#### What can an inverse tell us when the stored response vanishes?

In the [two-release example](#binding-resolution), increase both **free logs** together. Let a and b be the row sums of the exact response H, and −c its cross entry. All three of a, b and c are positive. For x and y in mM, c = xy/(x + y + xy)², a = x + yc and b = y + xc. The total response Q is a + b. The sum S of the four entries of the exact inverse satisfies

```text
H = [[c + a, −c], [−c, c + b]]
S = (4c + Q)/(cQ + ab)
Q − 4/S = (a − b)²/(4c + Q).
```

[The last identity](../CellsProofs/Chemistry/BindingCommonMode.lean) explains both the usefulness and the bias of the reciprocal. It is exact for equal row sums. At logs (−2, −3) the estimate is about 2.34% low. If both logs are at most −40 and c > 1/8, the relative bias is at most 2⁻⁵⁵. With relative error ε < 1 in S, the relative error in the estimate is at most (ε + 2⁻⁵⁵)/(1 − ε).

The [CPU comparison](../PROGRESS.md#binding-common-mode) uses the engine’s separately computed inverse block at **1 pL**, where the numerical values per fmol match those per mM. It sums the stored binary64 entries exactly. The rounded H can be singular. Inverting it after storage would lose the information this test needs.

[Common response claim](../claims/binding-common-mode.md) · [Matrix entry limits](../claims/binding-ligand-response.md)

<a id="binding-free-pool"></a>

#### Do accurate totals imply accurate free concentrations?

A binder can be empty or carry one of several ligands. For ligand i let Tᵢ be its total and Kᵢ the association coefficient in mM⁻¹. Let B and b be total and empty binder in mM. Eliminating the occupied forms leaves a scalar balance.

```text
xᵢ(b) = Tᵢ/(1 + Kᵢ b)
r = B − Σ Tᵢ
F(b) = r + Σ xᵢ(b)
b = F(b).
```

The [proof](../CellsProofs/Chemistry/BindingFreePool.lean) starts from the log-weight ensemble. Because F decreases, a trial t and F(t) bracket b. To narrow that interval one can use the exact identity

```text
F(t) − t = (b − t) [1 + Σ Kᵢ xᵢ(t)/(1 + Kᵢ b)].
```

Bound the positive factor with the old endpoints, then divide the residual by those bounds. If the affinity lies between Kₗ and Kₕ component by component, the two checks l ≤ F(Kₕ, l) and F(Kₗ, h) ≤ h certify l ≤ b ≤ h. The free concentration is then between Tᵢ/(1 + Kₕᵢ h) and Tᵢ/(1 + Kₗᵢ l).

For very strong binding, set z = Σ Tᵢ/Kᵢ and bound every 1/Kᵢ between d and D. Then (b + d)(b − r) ≤ z ≤ (b + D)(b − r). The quadratic roots bound b directly. At r = 0 this gives √z − D/2 ≤ b ≤ √z. Keep the sign of r even when the rounded sum of the totals equals B. In the [two neighboring tests](../PROGRESS.md#binding-free-pool), the true free concentrations differ by a factor of about 344.

In the same mixture the bound-to-free ratio is Kᵢ b, so two such ratios divide to Kᵢ/Kⱼ. The [NMR measurements](../PROGRESS.md#competitive-ligand-preference) test which ligand binds more strongly. That ratio cancels the very quantity b whose accuracy matters near saturation.

[Free concentration claim](../claims/binding-free-pool.md) · [CPU commands](CPU_REPLAYS.md#binding-free-pool)

<a id="binding-residual"></a>

#### How can one trial certify the free concentrations?

At a positive trial t for the [empty binder](#binding-free-pool), compute the following dimensionless score.

```text
D(t) = 1 + Σ Kᵢ xᵢ(t)/(1 + Kᵢ t)
s = (F(t) − t)/(t D(t))
(b − t)/b ≤ s ≤ (b − t)/t.
```

The [slope bounds](../CellsProofs/Chemistry/BindingResidual.lean) hold on either side of the root. They give a lower bound t(1+s) and, for s < 1, an upper bound t/(1−s). Intersect with [0,B]. The untrimmed interval has width t s²/(1−s). The [reader](../checks/binding_residual.py) uses outward bounds on each exponential and each quotient, then bounds the free concentrations by monotonicity.

The lower expression n = t(1+s) is also a Newton step. In exact arithmetic 0 ≤ (b−n)/b ≤ ((b−t)/b)². Starting below b gives a positive step toward b. A large trial can give a nonpositive proposal, and the proof does not guarantee any fixed number of floating-point steps. The [CPU control](../PROGRESS.md#d602-binding-controls) checks the final readings independently.

<a id="binding-inverse"></a>

#### Can accurate inverse entries erase a response?

Consider a 1 mM binder with one empty form and two mutually exclusive bound forms. Their weights are 1, Kx and Ky, with free concentrations x and y expressed in mM. Set both ligand totals to 0.5 mM. The [unique positive solution](../CellsProofs/Chemistry/BindingInverse.lean#L41) has x = y = 1/(1 + √(1 + 4K)). Each bound amount per unit volume is p = 1/2 − x and the free binder concentration is b = 2x.

At fixed binder total, the derivative H of ligand totals with respect to free logs has diagonal 1/2 − p² and off-diagonal −p². This gives two independent responses.

| Free-log direction | Eigenvalue of H in mM | Eigenvalue of H⁻¹ in mM⁻¹ |
| --- | ---: | ---: |
| Both rise together (1, 1) | 2x(1 − x) | 1/[2x(1 − x)] |
| One rises and one falls (1, −1) | 1/2 | 2 |

In a 1 pL node the second row gives (2, −2) per fmol. In ordinary coordinates the [first inverse row](../CellsProofs/Chemistry/BindingInverse.lean#L68) is (z + 1, z − 1) for z = 1/[4x(1 − x)]. At K = exp(80), [Lean places z](../CellsProofs/Chemistry/BindingInverse.lean#L117) strictly between N − 7 and N − 6, with N = 117692633418510000. Both entries are within half a 16-unit step of N. Their stored difference is zero. [Even choosing different nearby words](../CellsProofs/Chemistry/BindingInverse.lean#L197) gives an absolute error of at least 2 in that difference.

[Inverse claim](../claims/binding-inverse-resolution.md) · [D597 results](../PROGRESS.md#d597-binding-inverse)

<a id="binding-lag"></a>

#### Why can zero drive give a singular lag calculation?

The lag calculation constrains changes in ligand and binder totals. Let M contain those three conservation rows. In the order free X, free Y, base, BX, BY, the concentrations are c = (x, x, b, p, p). The [matrix for the constraints](../CellsProofs/Chemistry/BindingInverse.lean#L222) is

```text
                 ⎛ x+p   0     p    ⎞
M diag(c) Mᵀ  =  ⎜  0   x+p    p    ⎟
                 ⎝  p    p    b+2p  ⎠
```

Its determinant is (x + p)(xb + bp + 2xp) > 0. At the same log weight of 80 the diagonal is exactly (1/2, 1/2, 1) and the four copies of p round to 1/2. [Rounding alone](../CellsProofs/Chemistry/BindingInverse.lean#L248) makes the third row the sum of the first two, even before a solver sees the right-hand side.

For a control, add the first two rows of **M** and subtract the third, then use that difference as row three. This gives (1, 1, −1, 0, 0). The new diagonal term 2x + b retains only free species. The [last pivot](../CellsProofs/Chemistry/BindingInverse.lean#L304) is b + 2xp/(x + p). The same change applied after the matrix loses those terms cannot recover them.

For opposite drives (t, −t), symmetry gives opposite free lags (y, −y), zero base lag and opposite bound lags (w, −w). Conservation gives xy + pw = 0. A one-way flux J > 0 gives J(y − w) = t − xt/(x + p). [Solving together](../CellsProofs/Chemistry/BindingInverse.lean#L283) yields y = t[p/(x + p)]²/J. This supplies a finite reference even when the stored constraints are singular.

[Lag claim](../claims/binding-lag-conservation.md) · [D597 controls](../PROGRESS.md#d597-binding-lag) · [CPU commands](CPU_REPLAYS.md#d597-binding)

<a id="binding-equal-drive"></a>

#### Can an accurate ligand total give the wrong lag decision?

Yes. In the [same three-form system](#binding-lag), raise both ligand totals at t mM/s while holding the binder total B fixed. Each ligand now competes for the same shrinking pool of empty binder b. Let x be either free concentration, p either bound concentration and J the one-way flux of either binding reaction. At the symmetric state B = b + 2p.

[Differentiate the binding equations](../CellsProofs/Chemistry/BindingEqualDrive.lean#L22) and the three balances. Each bound form gains f t, where f = pb/(xB + pb). Conservation makes the two bound log lags −xy/p and the base log lag 2xy/b when the two free log lags equal y. The [five equations](../CellsProofs/Chemistry/BindingEqualDrive.lean#L59) imply that equality and give

```text
J (y + 2xy/b + xy/p) = f t
y = f² t / J.
```

With 1 mM binder, 0.5 mM of each ligand and unit on-rates, b = 2x, J = 2x² and f = (½ − x)/(1 − x). The [opposite-drive formula](#binding-lag) instead uses p/(x + p). At strong binding this last fraction stays near one even when x and b are inaccurate. Equal drives remain sensitive to their ratio.

At log weight 80, take any trial free concentration a from 10⁻¹⁸ to 5 × 10⁻¹⁷ mM and compute its forms by mass action. With K = exp(80) in mM⁻¹ and d = 1 + 2Ka, the trial values are b = 1/d, p = Ka/d, f = K/(K + d²). The [total-error bound](../CellsProofs/Chemistry/BindingEqualDrive.lean#L180) holds across this entire interval. The [decision table](../PROGRESS.md#binding-equal-drive) compares the exact solution with two subintervals of these nearby states.

[Equal-drive claim](../claims/binding-equal-drive.md) · [CPU commands](CPU_REPLAYS.md#binding-equal-drive)

<a id="binding-pivot"></a>

**Which coordinate should we replace?** With release counts (7, 9, 11), moving the log concentrations along w = (99, 77, 63) changes each release log weight by the same amount per unit step, −693. To retain that shared response, choose a column j of the identity and replace it with w. Call the result B. For a positive definite response H, define D(H) as the determinant divided by the product of the diagonal entries.

```text
det(BᵀHB) = wⱼ² det(H)
D(BᵀHB) = D(H) wⱼ²Hⱼⱼ / (wᵀHw)
```

The [first identity](../CellsProofs/Chemistry/BindingPivot.lean#L31) explains why changing coordinates on an already indefinite matrix with negative determinant cannot repair it. The [second](../CellsProofs/Chemistry/BindingPivot.lean#L58) gives a way to choose coordinates before forming the matrix. For fixed nonzero w, [maximize wⱼ²Hⱼⱼ](../CellsProofs/Chemistry/BindingPivot.lean#L75) over valid columns. The [binding specialization](../CellsProofs/Chemistry/BindingPivot.lean#L84) uses positive free concentrations and nonnegative binder amounts. The score ranks normalized determinants only. It gives no general bound on a solver's condition number.

For the [three-ligand example](../PROGRESS.md#d589-binding-pivot), bound the diagonal entries below by dᵢ > 0 and the magnitudes of the off-diagonal entries above by eᵢⱼ. If 4eᵢⱼ² < dᵢdⱼ for every distinct pair, [every symmetric matrix in these bounds is positive definite](../CellsProofs/Chemistry/BindingPivot.lean#L115). The proof splits twice the quadratic form into three terms, one for each pair. This test is sufficient. Where it fails, an explicit negative determinant can still settle the question.

<a id="binding-scale"></a>

**Can we bound the error in every direction?** Yes, for one binder with a base and one release per ligand. Let xᵢ > 0 be free concentrations, T ≥ 0 the binder concentration, p₀ the base fraction and pᵢ the release fractions. Choose w so that every release count kᵢ satisfies kᵢwᵢ = M > 0. The common change shifts all the releases equally. Only the base differs, so [its contribution to the variance](../CellsProofs/Chemistry/BindingScale.lean#L362) uses just p₀.

```text
S = Σᵢ xᵢwᵢ²
wᵀHw = S + T M²p₀(1 − p₀)
```

When w replaces column j of the identity, call the resulting matrix B. For a coefficient vector z in this basis, put Q = zᵀBᵀHBz. Use a diagonal scale D with Dⱼ = S + T M²p₀ and Dᵢ = xᵢ + T kᵢ²pᵢ for i ≠ j. Write D(z) = Σᵢ Dᵢzᵢ². Two scalar tests suffice for any 0 < γ < 1.

1. The [release fraction](../CellsProofs/Chemistry/BindingScale.lean#L63) pⱼ must be at least γ.
2. The [free share](../CellsProofs/Chemistry/BindingScale.lean#L33) xⱼwⱼ²/S must be at least γ(2 − γ).

Then [γ D(z) ≤ Q ≤ (2 − γ) D(z)](../CellsProofs/Chemistry/BindingScale.lean#L258). The proof subtracts the common shift from each form, leaving the chosen release at zero. Its probability bounds how much smaller the variance can be than the second moment. Completing the square gives the free part of the bound.

If every entry error satisfies Eᵢₗ² ≤ ε² DᵢDₗ, the [relative error in Q](../CellsProofs/Chemistry/BindingScale.lean#L331) is at most nε/γ for n ligands and every nonzero z. At the [fixed three-ligand input](../PROGRESS.md#d589-binding-scale), column 3 allows γ = 0.94. These shares depend on the current concentrations, so other states need their own checks.

<a id="binding-demand"></a>

#### Choose the column from signed totals at equilibrium

The [two-share test](#binding-scale) needs the free concentrations. A different bound uses only the inputs to choose a column. Let T > 0 be the concentration of one binder with a base form and n mutually exclusive releases. Form i releases kᵢ ≥ 1 copies of ligand i. Suppose every signed total tᵢ ≤ 0 and a positive equilibrium exists. At that equilibrium,

```text
xᵢ − tᵢ = T kᵢ pᵢ
dᵢ = −tᵢ / (T kᵢ) ≤ pᵢ
```

Here dᵢ is the fraction of binder required just to cover the deficit. Choose j with the largest dⱼ. Replace column j of the identity by w, where kᵢwᵢ = M > 0 for every i. Write R = BᵀHB for the response in this basis B. With the diagonal scale D above, Lean gives

```text
(dⱼ / 4) D(z) ≤ zᵀRz ≤ 2 D(z).
```

The [proof](../CellsProofs/Chemistry/BindingDemand.lean#L121) uses the balance. Each xᵢ ≤ T kᵢ²pᵢ, so the release second moment covers the free contribution from the retained columns. Subtracting those columns from the full change bounds the free contribution along w. The variance bound then uses pⱼ ≥ dⱼ. Choosing the largest dⱼ [guarantees a lower factor of at least Σᵢdᵢ/(4n)](../CellsProofs/Chemistry/BindingDemand.lean#L164). This factor is useful when some total is strictly negative.

To allow absolute errors in tiny entries, take K = maxᵢ kᵢ and compute the spare binder r. The [balance](../CellsProofs/Chemistry/BindingDemand.lean#L215) gives [lower bounds on the scales](../CellsProofs/Chemistry/BindingDemand.lean#L232) in mM.

```text
r = T + Σᵢ tᵢ/kᵢ = T p₀ + Σᵢ xᵢ/kᵢ
Cⱼ = M² r/K ≤ Dⱼ
Cᵢ = −tᵢ kᵢ ≤ Dᵢ      for i ≠ j
```

Choose 0 ≤ ρ ≤ minᵢ Cᵢ and 0 < q ≤ dⱼ. Each [squared entry](../CellsProofs/Chemistry/BindingDemand.lean#L310) of R is bounded by the product of its two scales. Hence for ε ≥ 0, if a stored matrix A satisfies |Aᵢₗ − Rᵢₗ| ≤ ε max(ρ, |Rᵢₗ|) in every entry, [the relative error](../CellsProofs/Chemistry/BindingDemand.lean#L327) in every nonzero quadratic response is at most 4nε/q. The [five examples](../PROGRESS.md#d589-binding-demand) use q = 0.49, ρ = 10⁻¹³ mM and ε = 2⁻⁵¹. The bound uses equilibrium balance. The [next example](#binding-direction) handles a point before balance.

<a id="binding-direction"></a>

#### Can we certify the next step before equilibrium?

For a trial vector x, let eᵢ = xᵢ − T kᵢ pᵢ − tᵢ. This trial is in balance at totals t + e. For individual demands it suffices to bound eᵢ above by bᵢ, with tᵢ + bᵢ ≤ 0. For the common direction use the [projected identity](../CellsProofs/Chemistry/BindingTrial.lean#L32)

```text
T + Σ (tᵢ + eᵢ)/kᵢ = T p₀ + Σ xᵢ/kᵢ.
```

The right side sums positive terms. It can stay well resolved even if independent, symmetric errors on eᵢ make the lower bound on the left negative. In the [entry test](#binding-demand) replace each retained deficit by −(tᵢ + bᵢ) and use a lower bound on the right side for the common scale. Then θ = 4nε/q bounds the relative error in the trial quadratic form.

For a proposed step d = Bz and the stored response A, check the signed defect zᵀ(Az + Bᵀe) ≤ η zᵀAz. With θ, η < 1 and positive Q = dᵀHd, [the slope satisfies](../CellsProofs/Chemistry/BindingTrial.lean#L95)

```text
eᵀd ≤ −(1−η)(1−θ) Q < 0.
```

For each binder form f with signed counts nᶠ, its log weight changes at speed nᶠ⋅d. A common change cancels in the fractions. If both |h dᵢ| and the **range** of h nᶠ⋅d within every binder are at most one, the [objective increase](../CellsProofs/Chemistry/BindingArmijo.lean#L154) is at most h eᵀd + ¾ h² Q.

- **Full step.** With max |dᵢ| ≤ ¼, every form range ≤ 1 and Q ≤ −1.25 eᵀd, h = 1 satisfies the Armijo test at coefficient 10⁻⁴. The [65-form example](../PROGRESS.md#d591-binding-ladder) shows why checking only the ligand step is insufficient.
- **Tenth trial.** With a cap c in (0, 1], max |c dᵢ| ≤ 4 and at most 64 copies per form counting absolute multiplicities, the range at h = c/512 is at most one. A factor (1−η)(1−θ) ≥ ½ [suffices for decrease](../CellsProofs/Chemistry/BindingArmijo.lean#L246). This is an exact-arithmetic guarantee for a proposed step. Rounding the objective or taking another step can change the outcome.

<a id="binding-guard"></a>

#### Can the stored endpoint certify a full step?

Write u for the initial log concentrations, v for the stored trial and w = v − u for their exact difference. The nominal prediction s = h eᵀd is negative. The [form range](../CellsProofs/Chemistry/BindingGuard.lean#L29) is the largest nᶠ⋅w minus the smallest among present forms of each binder. Changing the reference form translates both endpoints equally. For counts 0 through 64 the range is 64 |w|, so a unit range permits [at most 1/64](../CellsProofs/Chemistry/BindingGuard.lean#L64) in log concentration.

Suppose every |wᵢ| and every form range is at most one, eᵀw ≤ s/2 and wᵀHw ≤ −5 eᵀw/4. The [increment bound](#binding-direction) gives

```text
Φ(v) − Φ(u) ≤ eᵀw + ¾ wᵀHw ≤ eᵀw/16 ≤ s/32 < s/10000.
```

This [sufficient test](../CellsProofs/Chemistry/BindingGuard.lean#L88) needs the descent and curvature bounds as well as the range. For the scalar 1 mM example one can independently check any requested change r, including s/10000. If B is the positive binder concentration in mM and Z the partition sum, [the equivalent test](../CellsProofs/Chemistry/BindingGuard.lean#L111) is

```text
Z(v)/Z(u) ≤ exp((r + v − u − (exp(v) − exp(u)))/B).
```

The [reader](../checks/binding_guard.py#L109) bounds both sides with rational intervals. It can resolve the sign even when rounding the two objectives separately hides the decrease. [CPU result](../PROGRESS.md#d591-binding-guard)

<a id="binding-start"></a>

#### A starting point for mutually exclusive releases

For the unit binder in the [signed examples](#weighted-release), all form constants are one in the mM frame. Set sᵢ = −tᵢ/kᵢ > 0 and compute the spare R = 1 − Σsᵢ > 0 before rounding. Use unnormalized weights b for the base and sᵢ for the release forms. In log concentration units take

```text
log b = min(log R, minᵢ [log sᵢ + kᵢ log(kᵢ R)])
uᵢ    = (log b − log sᵢ) / kᵢ.
```

This choice keeps each exp(uᵢ)/kᵢ and b at most R. One limit is attained, so [the projected spare](../CellsProofs/Chemistry/BindingStart.lean#L103) lies in [R, (n+1)R]. The [residual](../CellsProofs/Chemistry/BindingStart.lean#L144) obeys |eᵢ| ≤ kᵢ R. Using logarithms avoids forming a tiny power. It cannot make every final concentration representable. [Five trial results](../PROGRESS.md#d591-binding-trial)

<a id="binding-margin"></a>

**Can a sign check miss the wrong margin?** Yes. Consider a binder at concentration B > 0 with a base form and one alternative for each ligand. Alternative i releases kᵢ > 0 copies. Starting at a signed total tᵢ below a proposed level h, the amount of binder needed to reach that level is (h − tᵢ)/kᵢ. A ligand already at or above h needs none. In mM the [unique level](../CellsProofs/Chemistry/BindingMargin.lean#L156) that uses the whole inventory solves

```text
Σᵢ max(h − tᵢ, 0) / kᵢ = B.
```

Lean proves that h is the [minimum over all normalized directions](../CellsProofs/Chemistry/BindingMargin.lean#L149). Give weight 1/kᵢ to each ligand below h and zero to the rest, then divide by the sum of those weights. This [direction attains h](../CellsProofs/Chemistry/BindingMargin.lean#L119). A positive equilibrium exists [exactly when h > 0](../CellsProofs/Chemistry/BindingMargin.lean#L163). The level measures the room left by the constraints. Actual free concentrations also depend on the binding weights.

Take B = 1, all tᵢ = 1 and counts (7, 9, 11). For the integer direction (99, 77, 63), the projection is 239 + 693 = 932. Dividing by 239 gives [the minimum 932/239 mM](../CellsProofs/Chemistry/BindingMargin.lean#L183). Choosing the smallest **unnormalized** projection instead selects a unit vector with [value 8 mM](../CellsProofs/Chemistry/BindingMargin.lean#L229). Both values are positive. Each direction needs its own divisor before taking the minimum. [D589 control results](../PROGRESS.md#d589-binding-margin)

**Can one binder cover three ligand deficits?** When each molecule can release at most one ligand, the three deficits draw on [one pool](../claims/binding-shared-release.md). For totals of −1/16, −1/16 and −7/8 mM and 1 mM of binder, the deficits use the entire pool. There is no room for positive free concentrations. Moving the last total one floating-point step toward zero leaves 2⁻⁵³ mM. On [D583](../PROGRESS.md#d583-joint) NumPy accepted a free concentration larger than that.

<a id="binding-release-bounds"></a>

**Can we check the answer without another root solver?** For one binder with mutually exclusive releases, let C denote its base concentration. Work in mM and put M = B + Σ min(Hᵢ, 0). Write xᵢ for the excess of free ligand over max(Hᵢ, 0). For nonzero targets and positive release coefficients Kᵢ the [balance equations](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L112) give

- C + Σ xᵢ = M, so every xᵢ lies between 0 and M.
- xᵢ/C = Kᵢ/(|Hᵢ| + xᵢ). The ratio decreases as xᵢ increases.

Given lower and upper bounds on xᵢ, substitute the upper endpoint into the ratio to get a lower bound rᵢ and the lower endpoint to get an upper bound Rᵢ. Then

```text
M rᵢ / (1 + Σ Rⱼ)  ≤  xᵢ  ≤  M Rᵢ / (1 + Σ rⱼ).
```

[Two refinements](../PROGRESS.md#binding-root-interval) from [0, M] place the first free concentration in the example above strictly between the two rounding midpoints around 5.2027187764860886 × 10⁻¹⁷ mM. This precision is specific to the example.

<a id="projected-binding-balance"></a>

**Why check the sum if each ligand already passed?** An error small compared with each total can exceed the amount left when the totals nearly cancel. For any nonnegative weights v on the held ligands, let m be the target inventory in that direction after subtracting the minimum contribution of each binder. For each form, subtract its binder’s minimum from its weighted count. The result is nonnegative.

[Lean proves](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L211) that the weighted free inventory plus the sum of these nonnegative contributions, each multiplied by its form concentration, equals m plus the weighted residual. With m > 0 and residual magnitude at most εm, the weighted free inventory cannot exceed (1 + ε)m. This bound can rule out a trial. It cannot certify the individual concentrations.

In the [D583 example](../PROGRESS.md#d583-joint), set all three weights to one. Only the base form contributes above the minimum. The returned free concentrations alone total 28.29 times the remaining inventory, so no base concentration can close the balance.

<a id="binding-trial-check"></a>

**Can the reported concentrations certify themselves?** For one 1 mM binder, unit release coefficients and negative targets Hᵢ, put M = 1 + Σ Hᵢ. Use numerical concentrations in mM. A positive trial y gives one estimate of the base concentration from the remaining stock, M − Σ yᵢ, and another from each ligand, qᵢ = yᵢ(yᵢ − Hᵢ).

1. **Certify.** Let l and h be the smallest and largest of these estimates. The [exact base lies between them](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L255). If l > 0, the relative error of every yᵢ is [at most h/l − 1](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L287).
2. **Rule out.** For relative errors at most ε < 1, the [reconstructed inventory](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L355), Σ yᵢ + 1/(1 + Σ 1/yᵢ), must agree with M to the same relative tolerance. Also [each qᵢ](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L310) must lie between (1 − ε)² C and (1 + ε)² C for one common base C. Swapping two components preserves the inventory and can still break this second condition.
3. **Leave open.** When both necessary checks hold but the sufficient bound exceeds ε, use a tighter reference. For example, increasing each rounded reference concentration in the [positive neighbor](../PROGRESS.md#d585-binding-budget) by a factor of 1 + 10⁻¹² leaves the 10⁻¹¹ test unresolved.

The [saved-output check](CPU_REPLAYS.md#d585-binding-replay) treats refusal, accuracy and unresolved bounds separately. The original reader still tests the margin.

<a id="weighted-release"></a>

**What changes if one form releases several copies?** Measure concentrations numerically in mM. One 1 mM binder has a base form of concentration b and one alternative per ligand. Alternative i releases kᵢ copies, with kᵢ a positive integer. Set all log weights to zero at the standard concentration of 1 mM. Each target Tᵢ is negative in this reference. The free concentrations xᵢ are positive.

The concentration of form i is (xᵢ − Tᵢ)/kᵢ. Summing these concentrations and the base gives

```text
b + Σ xᵢ/kᵢ = R,       R = 1 + Σ Tᵢ/kᵢ.
b = gᵢ(xᵢ),            gᵢ(z) = (z − Tᵢ) z^kᵢ / kᵢ.
```

[Lean proves](../CellsProofs/Chemistry/BindingMultiplicity.lean#L89) that a unique positive root exists exactly when R > 0. Each form concentration is at most one and xᵢ ≤ kᵢ R. Hence [b ≤ B](../CellsProofs/Chemistry/BindingMultiplicity.lean#L121), where B is the smallest of the values (kᵢ R)^kᵢ.

For example, take counts (1, 18, 26) and targets (−1/4, −18/4, −13 + 2⁻⁴⁹). Now R = 2⁻⁴⁹/26, so the third form gives b ≤ 2⁻¹²⁷⁴. The first gives b = x₁(x₁ + 1/4) > x₁/4. Even though this mixture has a positive root, [x₁ rounds to zero](../CellsProofs/Chemistry/BindingMultiplicity.lean#L247) in binary64 at round-to-nearest.

**How can we check a returned vector?** Take a positive trial y, set Y = Σ yᵢ/kᵢ and suppose B < R. For a relative tolerance 0 ≤ ε < 1, the [necessary test](../CellsProofs/Chemistry/BindingMultiplicity.lean#L144) is (1 − ε)(R − B) ≤ Y ≤ (1 + ε)R. A trial outside that interval fails.

To certify a trial, [bracket the true base](../CellsProofs/Chemistry/BindingMultiplicity.lean#L183). Scale all yᵢ by (R − B)/Y. At least one scaled component is at most its true value, by the weighted sum. At scale R/Y at least one is at least its true value. Since each gᵢ increases, the smallest estimate at the first scale and the largest at the second enclose b. If that entire bracket lies inside every interval [gᵢ(yᵢ/(1 + ε)), gᵢ(yᵢ/(1 − ε))], [all components meet the tolerance](../CellsProofs/Chemistry/BindingMultiplicity.lean#L208). Otherwise the necessary test may still rule the trial out. A trial that passes neither decisive test stays unresolved.

[Five examples near the feasibility boundary](../PROGRESS.md#d589-weighted-release)

<a id="binding-projection"></a>

**Does a more accurate sum recover the boundary?** Consider [the same mixture](#weighted-release) with Tᵢ = −kᵢrᵢ, rᵢ > 0 and Σ rᵢ = 1. For a direction v, put H = maxᵢ kᵢvᵢ. The margin at the boundary is

```text
H + Σ vᵢ Tᵢ = Σ (H − kᵢvᵢ) rᵢ.
```

Every term on the right is nonnegative. [The margin is positive](../CellsProofs/Chemistry/BindingProjection.lean#L31) if even one product falls below H. The exact limiting direction makes all products equal. Rounding its normalized weights can break that tie before any summation. For counts (7, 9, 13), the integer weights (117, 91, 63) give three products of 819. Normalizing by 271 before storing the weights changes their ratios slightly.

**What if the form products are also rounded?** Let hᵢ be the supplied product and take H = maxᵢ hᵢ. For positive trial y, base c and form concentrations pᵢ, the projected stock becomes

```text
Σ vᵢyᵢ + Hc + Σ (H − hᵢ)pᵢ.
```

Keeping H fixed, the [change in stock](../CellsProofs/Chemistry/BindingProjection.lean#L65) is Σ (kᵢvᵢ − hᵢ)pᵢ. A small absolute change can matter when the margin is tiny. Require |yᵢ − kᵢpᵢ − Tᵢ| ≤ τ kᵢ and projected stock at most (1 + τ)(H + Σ vᵢTᵢ). The first inequality gives pᵢ ≥ −Tᵢ/kᵢ − τ. Inserting those floors in the second leaves [an upper bound](../CellsProofs/Chemistry/BindingProjection.lean#L74) on the weighted free sum. If it falls below the [necessary lower bound](../CellsProofs/Chemistry/BindingProjection.lean#L95) at the desired accuracy, at least one component must miss.

Take τ = 10⁻⁹ and the higher neighbors from [D589](../PROGRESS.md#d589-weighted-release). Use normalized binary64 directions and products rounded once to binary64. Lean uses the exact stored coefficients multiplied by common powers of two so the constants are integers. Under the two inequalities, a component error must exceed [5.7% for denominator 257](../CellsProofs/Chemistry/BindingProjection.lean#L113) and [40% for 271](../CellsProofs/Chemistry/BindingProjection.lean#L137). These are conditional bounds. Whether the solver returns a trial and whether it meets the hypotheses are [separate checks](CPU_REPLAYS.md#binding-products).

**Can a change of reference matter?** Writing the same two forms relative to the other form changes the numerical target. [Lean proves](../claims/binding-reference-shift.md) that a consistent translation preserves the residual, free equilibrium and descent decisions in exact arithmetic. Only [five of eleven examples](../PROGRESS.md#d583-binding) passed in both representations on both CPU backends.

**Can reordering identical binders change a verdict?** In the [signed H example](../PROGRESS.md#d582-release), a total of −1.7 mM and three binder totals of 0.5, 0.6 and 0.6 mM leave exactly zero. Changing their order flips the verdict on both CPU paths. The exact criterion is a strict sign test. Even an accepted solution with a positive margin can have a large relative concentration error near this floor.

<a id="four-relaxation-readings"></a>

**Can one rate explain four readings?** Take four equally spaced samples after a perturbation. With a fixed linear readout and a constant baseline, a single exponential makes the successive changes x, y and z obey **xz = y²**. This works even if a change is zero. The [proof](../CellsProofs/Chemistry/RelaxationReadout.lean) derives the condition for the continuous equilibrium linearization when all active reactions change species in the same proportions.

| Synthetic readings | Changes | xz − y² |
| --- | --- | ---: |
| 320, 256, 224, 208 | −64, −32, −16 | 0 |
| 384, 272, 228, 209 | −112, −44, −19 | 192 |

If each reading can be off by at most ε, one rate requires |xz − y²| ≤ 2ε(|x| + 2|y| + |z|) + 8ε², using the measured changes. At ε = ¼ the second row exceeds the bound of 110. At ε = ½ the bound is 221, so the test is inconclusive. The first row has a baseline of 192 and a component that halves each interval. The second adds a component that starts at 64 and quarters each interval.

An unresolved mode or an insensitive detector can also give zero. The [two binding experiments](../PROGRESS.md#d577-relaxation) report two time scales each. Neither was scored with this synthetic example's error allowance.

**Can the flux be zero and the slope nonzero?** For A ⇌ B with unit scale and no bias the flux is A − B. At A = B = 1, increasing A still has slope one. Both standalone helpers gave zero on [D577](../PROGRESS.md#d577-flux). On [D580](../PROGRESS.md#d580-flux) they give one in compiled CPU JAX, agreeing with the passive operator and centered differences to within 10⁻⁹. [Proof in both input conventions](../claims/ideal-flux-sensitivity.md) · [Check all four inputs](CPU_REPLAYS.md#replaying-the-d580-checks)

**What survives when a zero rate is squared?** Set B = 1 and A = 1 + t. Then J = t and J² = t². At t = 0 the squared rate and its first derivative both vanish, while its second derivative is 2. [D583](../PROGRESS.md#d583-curvature) returned 0 in the unit example. [D589](../PROGRESS.md#d589-derivatives) returned 2. [General curvature identity](../claims/ideal-flux-curvature.md) · [Replay the Hessians](CPU_REPLAYS.md#replaying-the-d583-checks)

<a id="common-shift-resolution"></a>

**How can a derivative vanish when the rate is nonzero?** Add the same number t to both log activities F and R. The rate J = s(exp F − exp R) becomes exp(t) J. At zero shift the first and second derivatives both equal J. The two separate partial derivatives are s exp F and −s exp R.

Take s = 3 fmol/s, F = 2⁻⁵⁵ and R = 0. Both partial magnitudes are near 3, where adjacent binary64 numbers are q = 2⁻⁵¹ fmol/s apart. The target derivative is about 0.1875 q. Subtracting two separately stored magnitudes from this range gives an integer multiple of q. Zero is the closest multiple.

| F | R | Spacing q in fmol/s | J/q, approximate | Closest integer to J/q |
| --- | --- | --- | ---: | ---: |
| 2⁻⁵⁵ | 0 | 2⁻⁵¹ | 0.1875 | 0 |
| 20 + 2⁻⁴⁸ | 20 | 2⁻²² | 21.689 | 22 |
| −20 − 2⁻⁴⁸ | −20 | 2⁻⁸⁰ | −26.558 | −27 |

Exchanging F and R reverses the signs. For all six cases [Lean proves](../CellsProofs/Chemistry/ShiftResolution.lean) that even exact subtraction misses by **more than 1%** if the separate magnitudes have at most 53 significant bits and each is within q of its true value. A direct common-shift calculation can preserve J before that information is lost. The [CPU comparison](../claims/ideal-flux-curvature.md#numerical-comparison) reports the reverse sum separately. Its value alone cannot identify the compiler’s evaluation order.

In the last row the exact partial magnitudes, in ticks of q, are about 7,475,345,497,074,559.79 and 7,475,345,497,074,586.35. Rounding each to the nearest integer and subtracting gives −26. Subtracting first gives about −26.56, which rounds to −27. [Lean verifies both roundings](../CellsProofs/Chemistry/ShiftResolution.lean#L198) using bounds on the real exponential. Neither result involves a tie. The reverse sum went from −26 on [D588](../PROGRESS.md#d588-resolution) to −27 on [D589](../PROGRESS.md#d589-derivatives), while one partial moved farther from its true value.

[D569 collective sensors](../PROGRESS.md#d569-quad-replay) passed the seven precision checks and the original 20 scheduled transfers. A [separate supply test](../PROGRESS.md#d569-source-boundary) found that a CPU JAX run booked zero supply in three cells near the normal threshold. The response agreed with the stored input in all 36 cases. [Four injected states](../PROGRESS.md#d569-sensor-input) exposed loss during addition. [D575](../PROGRESS.md#d575-sensor) preserved all three supplies and matched all 34 amount probes. [Lean transfer bounds](../claims/collective-team-score.md) · [Sensor studies](../PROGRESS.md#d564-receptors) · [Replay commands](CPU_REPLAYS.md#replaying-the-d569-checks)

Five independently located reaction-rate zeros closed two passive cycles. In the wash replay, release from occupied sites raised free ligand about 50-fold in 10 ms after complete liquid replacement. [Cycle results](../PROGRESS.md#passive-cycle-roots) · [Wash results](../PROGRESS.md#division-and-wash) · [Surface and intracellular label](../WET_LAB_EVIDENCE.md#pair-wash-transferrin-pools)

FR-89’s public saturable reaction law is declared inside the local species reaction operator. Its proof covers flux direction, equilibrium and dissipation across all eight affinity shares. After D499, both extreme-rate controls pass on CPU. The rate returns zero at equilibrium and the spectral check accepts the valid step. Independent rabbit-muscle measurements give equilibrium ratios of 0.298 and 0.300. The Wave 2 claims also cover finite-reservoir conservation and force-free motor power. [FR-89 proof and original failures](../PROGRESS.md#fr89-saturable-kinetics) · [Repair and replay](../PROGRESS.md#fr89-landed-replay) · [Paired equilibrium measurements](../WET_LAB_EVIDENCE.md#pair-saturable-pgi-haldane-equilibrium) · [Reservoir face balance](../claims/reservoir-face-balance.md) · [Force-free resistance](../claims/force-free-shaft-resistance.md)

The assembly cycle readout agrees with Mathlib’s finite graph theorem and an independent traversal on 3,963 connected examples. For CaV1.2, the compiled voltage gates agree with the reference equations. In a calcium-current experiment with 5 ms recovery, conditioning at −20 mV left about 75% of the peak measured after −40 mV conditioning. Cells retained about 99% across the experimental peak-voltage range. Two other studies leave recovery timing open. [Assembly proof](../claims/root-assembly-cycle.md) · [CaV1.2 proof and protocols](../claims/cav12-test-current.md) · [Paired calcium-current measurements](../WET_LAB_EVIDENCE.md#pair-cav12-calcium-conditioned-peak)

The thermodynamic audit now rejects incompatible reference intervals in either ordering. Five controls exercise incompatibility, a single touching point and positive-width overlap. [Interval proof and audit results](../claims/joint-reaction-reference-intervals.md)

The original reversible GARD v1 law can refuse an extreme catalyst ratio, and the stored binding response can lose a [small positive component](../PROGRESS.md#d606-binding) when rounded entries cancel. The repaired XC0 initial charge check on main admits all 15 balanced inputs, including the two midpoint cases, and rejects both deliberately mischarged inputs. The repaired FR-38 retention check detects an unresolved export interval. Its separate survival check now accepts the one-step rounding discrepancy and still rejects a changed loss rate. The public pore-clock cutoff and all four lossless RNA fate records also pass their earlier controls. [Current failures](../COVERAGE.md#failing-numerical-checks) · [XC0 rounding controls](../claims/xc0-charge-anchor.md) · [Retention repair](../PROGRESS.md#fr38-retention-window-repair) · [Survival repair](../PROGRESS.md#fr38-survival-rounding) · [Pore-clock retest](../PROGRESS.md#fr31-pore-endpoint-repair) · [Lossless RNA retest](../claims/release-fate-export.md)

In two independent albumin experiments, total calcium rose by at least as much as free calcium, as the equilibrium binding proof predicts with other free ligands fixed. The experiments leave free magnesium incompletely controlled. Two fluid POPC studies also found larger molecular areas on warming. A Cells vesicle reproduces that difference when supplied the footprint for each temperature. [Albumin measurements](../WET_LAB_EVIDENCE.md#pair-albumin-calcium-buffering) · [POPC measurements](../WET_LAB_EVIDENCE.md#pair-popc-temperature-footprint) · [Proofs and CPU results](../PROGRESS.md#paired-calibration-and-leaflet-packing)

Deterministic assembly reactions reverse direction across equilibrium and dissipate free energy. Two measured enzyme time courses show opposite net conversion from opposite starting sugars. In a separate rabbit-muscle preparation the kinetic inputs gave a Cells stall ratio of 0.32, compared with a measured F6P/G6P ratio of 0.30. [Reaction proof, compiled checks and measurement limits](../claims/rate-equation-flux.md)

The reaction integrator preserves closed material inventories through its stages and dense output in exact arithmetic. A partially purified enzyme assay recovered 100.2% of the initial G6P + F6P at 30 minutes. In one cell-extract course the measured pair fell by 22.29%, limiting which experiments can test the closed-pool assumption. [Conservation proof, native replay and both assays](../claims/rosenbrock-inventory.md)

## Uptake and washing

<a id="bath-fraction"></a>

**Can one pair of volumes explain a whole transfer record?** Suppose starting concentrations are fixed. Write d for the donor drop, a for the receiver rise and w for the donor fraction of total volume. With no other reservoir, fixed volumes require wd = (1 − w)a. If each change may move independently by ε in either direction while staying nonnegative, the [single-row condition](../CellsProofs/Transport/FiniteBathReadout.lean#L32) is |(d + a)w − a| ≤ ε.

For a finite nonempty record of positive changes, each row gives an interval for w. A common w exists exactly when every two intervals intersect. Thus the [least uniform allowance](../CellsProofs/Transport/FiniteBathReadout.lean#L85) is the largest value of |dᵢaⱼ − dⱼaᵢ|/(dᵢ + aᵢ + dⱼ + aⱼ). In the [insert example](../PROGRESS.md#d587-caffeine), the changes (1.1, 0.4) and (2.3, 1.3) mM require 0.51/5.1 = 0.10 mM. At w = ⅓ all four rows fit. This asks whether the concentration record could balance. It assumes synchronous, representative bulk values and does not test a rate law or bound a shared baseline error.

The site-uptake proof gives both the steady import rate and its error while occupancy changes. Two independent EGF studies measured bound and internalised ligand, but fitted rates still leave a held-out uptake comparison open. The rotor replay checks work and heat through reversal, and the division replay counts both daughters through growth and extinction. [Steady uptake](../claims/steady-site-uptake.md) · [Paired EGF measurements](../WET_LAB_EVIDENCE.md#pair-site-uptake-steady-occupancy) · [Rotor work and heat](../claims/rotor-trapezoid-work.md) · [Both-daughter inventory](../claims/both-daughter-inventory.md)

A serial dilution experiment follows free fluorescein through three successive exchanges, including the discrepancy at the third 80% wash. For uneven sampling, a separate experiment measured approximately 75% and 25% of stock dye concentration in two outlets carrying equal flow. Measuring the dye left in each region after a finite draw would test the Cells remainder prediction. [Measured dilution](../PROGRESS.md#nov21-wash) · [Two-region draws and dye measurements](../claims/two-region-sampling.md)

For partial pool withdrawal, one passive splitter collected a mean of 45.0% of each droplet’s beads in a nominal one-third branch. Another retained 28.2% of beads at a mean liquid fraction of about 27.2%. Those studies share investigators. An independent lab also observed beads in both daughter droplets. Testing count variance still requires bead counts and liquid volume measured on the same split. [Paired occupancy measurements](../WET_LAB_EVIDENCE.md#pair-withdrawal-both-daughters-occupied) · [Count proof, measured fractions and uncertainties](../claims/pool-withdrawal.md)

For finite-pool washes, tracer measurements distinguish what leaves the exterior, what survives inside a vesicle, and what can later enter another membrane. The deterministic shell also reproduces the predicted free-energy drop during refill. A direct experimental measurement of that drop remains open. [Washout and redistribution measurements](../claims/pool-replacement.md#biological-evidence) · [Post-wash tracer counts](../claims/fr47-shell-wash-recovery.md) · [Interval heat and experimental scope](../PROGRESS.md#fr47-shell-interval-heat)

Two independent groups recovered human serum albumin from uncoated expanded PTFE after washing. One group also measured albumin in successive rinses. Estimating a common release rate requires comparable wash times and starting amounts of bound albumin. [Paired surface measurements](../WET_LAB_EVIDENCE.md#pair-albumin-washed-eptfe) · [Wall retention proof and replay](../claims/wall-wash-retention.md)

## Earlier reviews and repairs

The [numerical register](../COVERAGE.md#failing-numerical-checks) identifies the tested revision for each outstanding failure. [Field returns](../PROGRESS.md#d606-field) and [binding](../PROGRESS.md#d606-binding) illustrate why the observable matters. Correct decisions at the binding lag threshold can coexist with a lost response in a stored matrix. The [wet-lab comparisons](../WET_LAB_EVIDENCE.md#cells-replay-results) use a separate count.

All [nine checks that failed on D508](../PROGRESS.md#d512-replay) pass on D512. The [D513 replay](../PROGRESS.md#d513-replay) confirms the field results.

The 20 November review examined yeast vacuolar pump reversal, vesicle rupture under steady tension, and fast and slow closure of Cx43 gap junctions. [20 November measurements and proposals](../PROGRESS.md#biological-model-review) · [Current Cells replay results](../WET_LAB_EVIDENCE.md#cells-replay-results)

## Further reading

The catalog gives each measurement, its primary source and the part of the law it tests. **Partial evidence** means the literature measures a relevant part of the claim and a full biological verdict remains open. **Not assessable** means a recorded comparison has too much uncertainty for a verdict. The studies and their figures are linked in each row. [Literature review](../claims/incoming/biological-evidence.md) · [Pump flux, charge and ATP measurements](../claims/incoming/pump-charge-evidence.md) · [PGI worksheet audit](../claims/incoming/pgi-evidence.md) · [Publisher’s PGI workbook and spectra](https://mdpi-res.com/metabolites/metabolites-02-00818/article_deploy/metabolites-02-00818-s001.zip)
