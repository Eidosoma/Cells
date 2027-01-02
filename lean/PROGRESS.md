# Cells proof comparisons

[Proof index](README.md#proof-index) · [Examples by topic](docs/EXAMPLES.md) · [CPU replay commands](docs/CPU_REPLAYS.md) · [Numerical failures](COVERAGE.md#failing-numerical-checks) · [Open checks](COVERAGE.md#open-numerical-checks)

## D614 · Wire clearance, two-site mobility and tube networks

[Engine and readers](https://github.com/Eidosoma/Cells/tree/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) · [CPU replay commands](docs/CPU_REPLAYS.md#d614)

<a id="d614-wall"></a>

**A small rate error over a long step.** A [new reader](https://github.com/Eidosoma/Cells/blob/4cfcebb1725a3b07f8867d71d8ebdae1246e4b3f/lean/checks/tube_network.py#L614-L687) passed 20/24 CPU cases on [D614](https://github.com/Eidosoma/Cells/tree/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa). All 12 disconnected networks met the [component pressure bounds](docs/EXAMPLES.md#tube-bounds) and the independent balance equations. All eight long-step controls with zero load difference or zero pressure offset passed.

The four misses use a 1 pL chamber, a 10¹² s step and a 1024 Pa common offset. The active pressure is ±2⁻⁴⁴ Pa. Each sign is tested in both edge orientations. The host returned 1 pL and zero energy residual throughout these four cases. The [exact midpoint volumes](docs/EXAMPLES.md#tube-bounds) are about 0.99621044 pL for positive active pressure and 1.00378956 pL for negative active pressure. All four reported rates meet the rate tolerance, while the volumes exceed their error budget. [Commands and refusal rule](docs/CPU_REPLAYS.md#d614-wall)

<a id="d614-clearance"></a>

**Wire clearance.** The [same rational tests](docs/EXAMPLES.md#swept-segments) that exposed the [D609 failures](#d609-clearance) passed on D614. The original nine cases, 36 bounds checks and 22 selection and motion checks all passed. The support at the exact intersection fell from 2⁻⁵² to zero. The CPU evaluated all four formerly skipped overlaps. In all six cases where subtraction had erased a relative speed of 2⁻⁵⁵, the computed ceiling now covers that speed.

These 67 cases use straight segments and zero acceleration. The reader requires positive capsule and anchor margins to isolate the wires. Curved paths, tight body margins and GPU execution are outside this comparison.

<a id="d614-mobility"></a>

**Two-site mobility.** All 36 [dense CPU cases](docs/EXAMPLES.md#two-site-mobility) passed again and the solver refused coincident centers. The largest matrix or force discrepancy was below 3.46 × 10⁻¹⁵ relative to the largest reference entry. The relative power difference was below 1.85 × 10⁻¹⁶. Both limits were 2 × 10⁻¹³. The cases cover nine geometries, two orientations and both site orders. They leave general many-site conditioning open.

<a id="d614-guard"></a>

**FR-67 withdrawals.** The [original 1,014 checks](#fr67-host) and [48 signed-input cases](#fr67-signed) passed. The [guard](#d610-guard) predicted all 428 outcomes, including the concentration errors. In each settlement mode the default 0.90 cap refused 51 withdrawals and all 47 it admitted met tolerance. At cap 1 the host admitted 80, of which 20 passed, 14 read low and 46 read high. Those counts cover the same 178 inputs in each mode.

<a id="d614-history"></a>

**FR-67 repeated transfers.** Default settlement passed 11,715 of 14,354 steps. The longest round trip first missed at step 2,777. Keeping `exact_settlement=True` throughout passed all 14,354 steps, including 462 reloads. The seven reports for [withdrawals and histories](docs/CPU_REPLAYS.md#d610) reproduced the D610 results byte for byte. Preserving a sequence of rounded packets cannot undo rounding within any one packet.

## D610 · What exact packet settlement fixes

[Host revision](https://github.com/Eidosoma/Cells/tree/97dbe70e050bdad1c8cfe025395ed735f0c14312) · [Frozen readers](https://github.com/Eidosoma/Cells/tree/7431f7e22b39f1da8d71304e3eea0e50bd98279c/lean/checks) · [CPU commands](docs/CPU_REPLAYS.md#d610)

<a id="d610-history"></a>

**Repeated transfers.** The [history reader](checks/tube_history.py) checked every step of four round trips and a separate 16-step junction. On the longest trip default settlement passed 5,553/8,192 steps, then finished with the correct total despite the [earlier drift](#d607-history). With `exact_settlement=True` throughout, all 14,338 round-trip steps passed the [packet identity](docs/EXAMPLES.md#tube-packets), including 462 reloads across the four trips. Both modes passed the 16 junction steps. In that test the exact sums of the accepted packets still differed from the independent transport table by up to 3.58 × 10⁻¹⁷ amol in total. The table uses the ideal transfers.

<a id="d610-guard"></a>

**Single withdrawals.** The [new reader](checks/tube_guard.py) predicts the donor result from the proposed individual packets and endpoint volume before calling the host. The counts below apply to **each** settlement mode. Each suite includes the original direction and ordering variants.

| Existing inputs | Reserve refused | Within tolerance | Too low | Too high |
| --- | ---: | ---: | ---: | ---: |
| [One port](#fr67-conditioning) | 6 | 8 | 0 | 2 |
| [One edge](#fr67-split) | 0 | 14 | 8 | 14 |
| [3 pL donor](#fr67-drain) | 18 | 18 | 6 | 12 |
| [Two receivers](#fr67-outlets) | 27 | 27 | 0 | 18 |
| **Total** | **51** | **67** | **14** | **46** |

All 60 concentration misses used an explicit cap of 1. With 2⁻⁵⁰ pL left from 1 pL, the same prescribed flow preserved 1 µM but gave 1.375 µM for an initial 1.5 µM. Exact settlement keeps every accepted packet, including its original rounding error. All six earlier JSON reports matched the unmodified D610 readers byte for byte.

**Decision accuracy.** The [interval test](docs/EXAMPLES.md#tube-guard) decided every admitted case above. Of 16 additional port inputs per mode, six needed the midpoint test. Three of those met tolerance and three exceeded it. Six two-edge inputs per mode also needed the midpoint test. In three of these six, rounding the stock before division changed the verdict. Two changes favored default settlement and one favored exact settlement. In the latter case the concentration passed while the stored volume missed its own tolerance.

The reader passed **428/428 predictions**. These count 178 existing inputs, 16 port inputs, six parallel-flow inputs and two controls in each of two modes, plus 24 rounding checks. The controls cover zero stock and a solute debit that exceeds its reserve while the liquid debit fits. The [concentration](claims/tube-layer-carriage.md#numerical-comparison) and [default history](claims/tube-passive-history.md#numerical-comparison) comparisons remain failed. These are synthetic CPU results.

## D609 · Clearance before and after pair selection

[Engine](https://github.com/Eidosoma/Cells/tree/aaadb9fa568e1e4b9940510782acf62ff94c61fd) · [Readers](https://github.com/Eidosoma/Cells/tree/bfc1d70e287cd84a00963cf6d7a24c2674de953e/lean/checks) · [CPU commands and expected exits](docs/CPU_REPLAYS.md#d609)

<a id="d609-clearance"></a>

The [wire replay](checks/swept_clearance.py) checks straight segments with positive capsule and anchor margins. At a common time the reader constructs a pair of points and proves its distance minimal by [eight rational inequalities](docs/EXAMPLES.md#swept-segments). The table counts test inputs, including opposite wire orders. All results are for the CPU.

| Series | Passing | Failures |
| --- | ---: | --- |
| Original | 5/9 | The same four [overlaps](#d607-clearance) pass through the evaluator with a positive lower clearance. |
| Bounds | 24/36 | Twelve upper clearances are too low. Six lose precision taking the norm and six also lose endpoint differences before the norm. |
| Selection and motion | 12/22 | Four overlapping pairs are skipped. Six active pairs have zero reported relative speed despite a displacement of 2⁻⁵⁵ over one time unit. |

For one skipped pair set e = 2⁻⁴⁶, a = 65+e and length s = 1+e. The collinear x intervals are [a−s, a] and [a+⅛, a+⅛+s]. The diameter is the next binary64 value above ⅛. Translating both wires by −e preserves their exact gap of −2⁻⁵⁵. Before translation, the rounded midpoints move apart, no distance is evaluated and the lower clearance is **+2⁻⁴⁸**. After translation, one pair is evaluated. In the larger-coordinate example the bounding boxes reject the pair even earlier, returning **+2⁻⁸** for a gap of −2⁻⁹. [Selection and speed assumptions](docs/EXAMPLES.md#swept-filters)

<a id="d609-history"></a>

**FR-67.** The [default history](checks/tube_history.py) repeated the [D607 results](#d607-history) on D609, including 5,553/8,192 passing prefixes in the longest round trip. [Exact settlement of the reported packets](docs/EXAMPLES.md#tube-packets) gives a conditional proof for both chambers. D609 rounds each new stock to binary64 and does not implement that option.

## D607 · Flow histories and contact bounds

[Engine](https://github.com/Eidosoma/Cells/tree/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) · [Readers and inputs](https://github.com/Eidosoma/Cells/tree/35df880bb7907dcc678a50fd0d227190ac1fc837/lean/checks) · [CPU commands and expected exits](docs/CPU_REPLAYS.md#d607)

On [published D608](https://github.com/Eidosoma/Cells/tree/487052e63df0832c2d074c4c77d927c1403db565) the same 13 commands produced byte-identical JSON and the same exit codes. Five passed and eight reported discrepancies. Several commands probe different aspects of the same claim.

<a id="d607-history"></a>

**FR-67.** The [passive history](checks/tube_history.py) check compares every reported amount, port transfer and concentration with a rational transport table. Volumes are exact in these cases. The four-pool junction passed 16/16 steps with simultaneous inflows, two layers, axial diffusion, radial exchange and reversals. The two-chamber round trips use the default 0.90 debit cap and the existing 2 × 10⁻¹³ relative tolerance with no absolute floor.

| Steps per leg | Prefixes passing | Peak relative concentration error | Net drift at reversal (amol) |
| ---: | ---: | ---: | ---: |
| 1 | 2/2 | 1.11 × 10⁻¹⁶ | +2⁻⁵³ |
| 1,024 | 2,048/2,048 | 7.27 × 10⁻¹⁴ | +2⁻⁴³ |
| 2,048 | 4,096/4,096 | 1.45 × 10⁻¹³ | −2⁻⁴² |
| 4,096 | 5,553/8,192 | 2.91 × 10⁻¹³ | +2⁻⁴¹ |

At step **2,777** the receiver reads 0.3333333333334 µM against ⅓ µM. Its amount still passes. At reversal the volumes are 2.875 and 3.125 pL and the amounts sum to 2 + 2⁻⁴¹ amol. Every reverse step removes one excess tick. The final state agrees exactly with the start. The [error bound](docs/EXAMPLES.md#tube-history) held at all 14,354 prefixes including the junction. A separate sum of the same face packets carrying a signed remainder kept |3c − 1| below 3.34 × 10⁻¹⁵ in the longest run, with c in µM. It never supplied concentrations to the engine. The earlier [withdrawal](#fr67-drain) and [outlet](#fr67-outlets) checks still pass 36/54 and 54/72.

<a id="d607-mobility"></a>

**D606 mobility on D607.** All 36 [two-site comparisons](checks/pair_mobility.py) passed for the CPU matrix, forces, projected resistance and power. Peak relative discrepancies were 3.46 × 10⁻¹⁵ or less. Coincident centers were refused. Halving the cross terms preserved positive definiteness but failed all 12 altered controls.

<a id="d607-clearance"></a>

**D606 swept clearance on D607.** The CPU passed **5/9** [straight-segment cases](checks/swept_clearance.py). Both separated controls certified and all nine upper bounds held. With zero padding four overlaps returned a positive lower bound after the plane retry. Each row isolates one wire pair with positive capsule and anchor margins.

| Input | Exact geometry | Reported lower clearance after retry |
| --- | --- | ---: |
| `slack` | Separation 0.001, diameter one binary64 step larger | +9.58 × 10⁻¹⁷ |
| `slack_dyadic` | Diameter exceeds separation by 2⁻⁵⁵ | +5.20 × 10⁻¹⁷ |
| `midpoint_8` | Squared separation 2, diameter above √2 | +4.44 × 10⁻¹⁶ |
| `intersection` | Common point, diameter 2⁻⁵⁴ | +2⁻⁵² |

The first two have conservative support values before slack subtraction. The third already fails with planes disabled. In the fourth the projection alone overstates distance. [Exact distance check](docs/EXAMPLES.md#swept-segments). These tests cover the CPU evaluator in the supplied length units. They do not measure GPU behavior or a trajectory change.

<a id="d607-binding"></a>

**Binding.** The original matrix sign check remains at 15/21 and the scalar control passes 21/21. For nine [tilts around the common direction](docs/EXAMPLES.md#binding-tilt), the three dense exports pass 24/27 signs and **6/27 magnitudes**. Direct scalar evaluation and differentiation pass 27/27 magnitudes. The [stored matrix](claims/binding-ligand-response.md) remains a failed comparison.

<a id="d607-heat"></a>

**GARD heat.** At both catalyst scales the [v1 cache](claims/gard-pair-heat.md) passes **4/10** cases in total. The ledger refuses all four positive and two negative heat errors. The [v2 cache](claims/gard-cache-reversibility.md) passes **10/10** with zero heat. The [rounding test](docs/EXAMPLES.md#gard-grid) supplements the earlier cancellation and range checks.

<a id="d606-field"></a>

## D605 returns the positive stock left in a voxel

[Published D606 engine](https://github.com/Eidosoma/Cells/tree/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [CPU commands](docs/CPU_REPLAYS.md#d606-field) · [Earlier arithmetic](#d596-field)

The CPU files for field exchange and binding are unchanged since [D605](https://github.com/Eidosoma/Cells/tree/aa2eff056da0ce0d0e23ccf9e3e067d8cc94b832). The [field reader](checks/field_depletion.py) sums the final port amounts as exact fractions and rounds once to binary64. With eight ports each returning three ticks of 2⁻⁵⁶ fmol, the voxel now holds **24 ticks**. Subtracting the old sorted debit sum would leave 16.

| CPU test | D606 result |
| --- | --- |
| [Two or four ports](claims/overlapping-field-exchange.md), both orders, total and increment storage | 64 exact returns and 16 correct refusals. In each refusal an individual endpoint had vanished when forming a debit. The stock was restored and no debit posted. |
| Eight ports | **80/80** exact returns and **24/24** grouping cases. The old one-word sum agrees in 32 and eight respectively. |
| [Moving contacts](claims/continuum-field-exchange.md) with one, two or four ports | **9/9** sums of observed endpoints recovered on NumPy, compiled CPU JAX and the window runner. The one-word sum disagrees in all nine. |
| Single nearest voxel | **9/9** positive endpoints, zero mixing heat and correct stage energy. Seven finite exchange controls passed. |
| Shared voxel | **6/6** order comparisons passed, including 3 × 2⁻⁵⁵ fmol. The three-port allocation was invariant under reordering. |
| [Buffered returns](claims/buffered-field-mixing-heat.md) | **8/8** endpoints, including the four smallest formerly refused. All 22 heat observations across eight cases passed. Maximum absolute energy residual was below 2 × 10⁻¹⁵ pJ. |

Eight original field commands exited 1. Seven required the previous debit arithmetic as part of their verdict and one expected a refusal for a recoverable buffered endpoint. The [revised readers](https://github.com/Eidosoma/Cells/tree/79d01c741655f5ebee4fbbc726e90187d5a5c3d5/lean/checks) retain the old arithmetic as a diagnostic. All comparable raw observations agreed across both runs. Perturbing each admitted amount by one binary64 step failed the endpoint test in all 186 backend observations. All 16 refusal controls detected a missing rollback.

<a id="d606-binding"></a>

## Free concentrations and lag decisions on D606

[CPU commands](docs/CPU_REPLAYS.md#d606-binding) · [Earlier D602 results](#d602-binding)

Both backends now return **2.12417712764579 × 10⁻¹⁸ mM** free ligand for each 0.5 mM input at log weight 80 with 1 mM binder. The [equal-drive replay](claims/binding-equal-drive.md) at 2⁻¹²⁴ fmol/s per ligand accepts 0.000565709 pX. Doubling the rate gives 0.001131419 pX and a refusal. The budget is 0.001 pX. All six previously wrong decisions are corrected.

- [Free concentrations](claims/binding-free-pool.md) passed **18/18** synthetic cases. The residual certificate covered **116/116** readings across 28 synthetic and mixture cases. A separate high-precision bisection put the largest relative error below 5.33 × 10⁻¹⁵ against a 10⁻¹³ limit.
- Equal and [opposite drives](claims/binding-lag-conservation.md) each passed **28/28** voxel layouts and **12/12** direct controls. The scalar correction control also passed 28 concentration and 28 decision cases.
- [Feasibility](claims/binding-equilibrium-feasibility.md) reproduced 216 permutation checks, 80 margin readings, 30 unequal-count signs, eight certified joint roots and 14 correct refusals. All four inverse entry cases and ten inverse sums passed.

The [stored response matrix](claims/binding-ligand-response.md) still loses six positive responses. Every entry met its tolerance, but only **15/21** projections were positive. Computing the projection from the individual forms gave **21/21**. The strict matrix command still exits 1.

<a id="fr67-outlets"></a>

## FR-67 · Two receivers and a nearly empty donor

[D603 engine](https://github.com/Eidosoma/Cells/tree/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9) · [CPU replay](docs/CPU_REPLAYS.md#tube-outlets) · [Proof and error budgets](docs/EXAMPLES.md#tube-outlets)

The [reader](checks/tube_outlets.py) passed **54/72** synthetic cases. All 18 ordinary withdrawals passed. The default cap refused all 18 near-empty withdrawals as expected. At cap 1, all 18 nearly empty donors missed ⅓ µM. Both receiving chambers passed in every admitted case. Reversing the edge directions and flow signs together or changing the edge order preserved every verdict.

In the near-empty parallel-edge pair, both allocations sent ⅜ pL to the first receiver and the same remaining flow to the second. Both receivers stored identical amounts and volumes across the pair. The second allocation sent **5 × 2⁻⁵⁶ amol more** in its rounded packets. With 2⁻⁵¹ pL left in the donor, its concentration fell from **0.625 to 0.46875 µM**. All 45 admitted cases settled the displayed packets correctly.

The separate 1 pL boundary check passed **18/18**, included in the 72. At exactly the stored 0.90 limit one partition exceeded the cap by 2⁻⁵⁵ pL in rounded liquid packets and the other met it. The engine correctly refused the first and admitted the second. One binary64 step below the limit, both passed. One step above it, both were refused. All 27 admitted default-cap rows met the conditional error budgets.

A separate calculation kept all three concentrations within tolerance in **45/45** admitted cases. In six ordinary controls the receivers had equal and opposite rounding balances. Checking the sum alone would miss either a swap or omission of both balances.

<a id="fr67-drain"></a>

## FR-67 withdrawal from a 3 pL chamber

[Engine D603](https://github.com/Eidosoma/Cells/tree/31c630f7b8b716f7976cfb0d3b91356fbe60a8c9) · [Replay](docs/CPU_REPLAYS.md#tube-drain) · [Proof and examples](docs/EXAMPLES.md#tube-drain) · [Earlier 1 pL check](#fr67-split)

A well-mixed chamber should keep its concentration as liquid leaves. The [host](../src/cells/models/tube_transport.py) passed **36/54** checks. Each row below covers both edge directions and one outlet, three initial amounts and two step lengths.

| Withdrawal | Cap | Result |
| --- | ---: | --- |
| ⅞ of the liquid | Default 0.90 | 18/18 preserved volume, amount and concentration within tolerance |
| Almost all | Default 0.90 | 18/18 refused on the liquid reserve with the inputs unchanged |
| Almost all | 1 | 0/18 preserved uniform concentration. Nine also missed the remaining volume. |

All 36 accepted cases agreed with their stored amount divided by current volume. All packet sizes and maximum debit fractions passed the relative check. Unused accounts stayed zero. The displayed transfers reconstructed **24/24** edge settlements and **6/12** outlet settlements after rounding. An outlet displays one aggregate removal for both layers.

Two separate controls locate errors that can remain even after recovering the [layer products](#fr67-split).

- **Starting ratio.** Start with 1 amol. Over 1 s withdraw 3 − 2⁻⁵¹ pL. The host returned **0.625 µM** instead of ⅓. With only the initial division rounded, exact products and subtraction would still give about **0.45833 µM**.
- **Elapsed time.** Start with 3 amol. Withdraw at 1 − 2⁻⁵³ pL/s for 3 s. The host returned **1.25 µM** instead of 1. The retained volume should be 3 × 2⁻⁵³ pL. Dividing the correct mass by the stored 4 × 2⁻⁵³ pL alone gives **0.75 µM**.

A separate calculation formed the small volume with one fused multiply-add and retained the same fraction of the initial amount. All 36 accepted cases then met the tolerance. Exact accounting required a separate nonzero rounding balance in **16/18** near-empty cases for amount and **15/18** for liquid. These are synthetic one-stage controls. The [host comparison](claims/tube-layer-carriage.md#numerical-comparison) stays failed at cap 1.

<a id="d602-binding"></a>

## D602 restores the lag for opposite drives

[Engine 8071067f5](https://github.com/Eidosoma/Cells/tree/8071067f5faf2246cec7756137bc9e4458604e80) · [CPU commands](docs/CPU_REPLAYS.md#d602-binding) · [D600 comparison](#binding-recheck)

With 0.5 fmol of each ligand and 1 fmol of binder in 1 pL, the [opposite-drive calculation](claims/binding-lag-conservation.md) passed **12/12** direct checks and **28/28** voxel checks. Both counts include zero drive. Equal drives still expose an error in the free concentrations.

| D602 test on NumPy and compiled CPU JAX | Result |
| --- | --- |
| [Free concentrations](claims/binding-free-pool.md) within 10⁻¹³ relative error | **10/18** synthetic cases. All 18 had relative errors below 3.45 × 10⁻¹⁵ in the reconstructed totals. |
| [Equal drives](claims/binding-equal-drive.md), original voxel | **16/28** matched both maximum lag and decision, **22/28** matched the decision alone. |
| Same direction, reference free logs supplied directly | **12/12** single rates, up from 6/12 on D600. |
| [Inverse at prescribed logs](claims/binding-inverse-resolution.md) | **4/4** stored matrices. At log weight 80, multiplying their rounded entries still loses the opposite response. |
| [Release forms](claims/binding-common-mode.md) | **10/10** inverse sums. The [stored derivative matrix](claims/binding-ligand-response.md) gives a positive response in **15/21** projections. |

At log weight 80 the lag budget is 0.001 pX. The table shows one rate from each backend. Each wrong decision occurs once alone and twice in ordered rate pairs. Six more cases missed the magnitude tolerance of 2⁻⁴⁵ without changing the decision.

| Backend | Rate per ligand (fmol/s) | Equilibrium lag (pX) | Voxel lag (pX) | Outcome |
| --- | ---: | ---: | ---: | --- |
| NumPy | 2⁻¹²⁴ | 0.000565709 | 0.001125893 | False refusal |
| Compiled CPU JAX | 2⁻¹²³ | 0.001131419 | 3.0392 × 10⁻⁸ | False acceptance |

<a id="d602-binding-controls"></a>

### How much of the discrepancy comes from the free concentrations?

A [single signed residual](docs/EXAMPLES.md#binding-residual) bounded the error of **116 readings** without another solve. There were nine synthetic mixtures and five mixtures from [two competition studies](#competitive-ligand-preference) per backend. Each ligand contributes two readings, the exponential of its log and its exported concentration. **84** met 10⁻¹³ and **32** missed it, with no ambiguous intervals. All agreed with the earlier independent concentration bounds. The numerical mixture check does not add any experimental replicates.

Putting the separately read free logs into the exact equal-drive expression predicted **28/28** recorded decisions, including all six errors. These logs came from a separate equilibrium call. This comparison assesses decisions only.

A [diagnostic correction](checks/binding_refinement.py) started at the returned empty binder, kept the signed difference between binder and summed ligand inventories, and took 16 scalar updates. All **116/116** refined readings met the concentration tolerance. At those logs the existing lag kernel passed **28/28** direct single and paired layouts, including both signed components. This is a restricted one-site control. The original engine verdicts above stand.

The [other binding checks](#binding-recheck) reproduced the D600 outcomes, including 216/216 permutation checks, 80/80 margin readings and the 22 shared-release cases (eight certified roots and 14 correct refusals).

<a id="fr67-host"></a>

## FR-67 v1 on the CPU

[Engine revision](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [CPU replay guide](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage) · [Scope and units](../docs/TUBE_NETWORK.md)

The [flow and storage](claims/tube-pressure-flow.md) solver and the [transport](claims/tube-layer-carriage.md) step passed **1,014/1,014** checks on the corrected host. A required refusal counts as a pass. Separately, [48 signed inputs](#fr67-signed) passed and [two concentration errors](#fr67-conditioning) remain near complete withdrawal. These direct Python and NumPy calls introduce no new registry IDs. The solver holds conductances fixed within a step. The transfer laws are synthetic.

| Check | Driver sections | Passed |
| --- | --- | ---: |
| Conductance in SI units, separate pressure references, two loops and work | `pressure solvability bridge pins` | 106/106 |
| [Wall motion](claims/tube-wall-work.md), depletion and relaxation | `walls endpoints loads` | 166/166 |
| Changing layer volumes, concentration gradients and pulse reversal | `carriage gradients pulse` | 36/36 |
| Work, liquid and solute over four steps | `cycle` | 160/160 |
| [Gross withdrawals](claims/tube-donor-reserve.md), tiny remainders and opposite flows | `debits products remainders counterflow` | 384/384 |
| Pressure, changing volume and a local reaction in the same step | [`coupled`](#fr67-coupled) | 48/48 |
| Two moving chambers, five edges and local conversions | [`paired`](#fr67-paired) | 48/48 |
| Bench-scale numerical controls | [`host`](docs/CPU_REPLAYS.md#tube-bench) | 54/54 |
| Sealed vessel and controls | [`sealed`](#fr67-sealed) | 12/12 |

The first five rows total **852**. The two combined checks add **96**. The two bench sections add **66**. The last two use physical scales from the [observation file](checks/data/tube_observations.json). Their targets come from the discrete equations. Measurements of resistance, static compliance or net transfer alone leave [dynamic wall work](claims/tube-wall-work.md#biological-evidence) and [gross withdrawals](claims/tube-donor-reserve.md#biological-evidence) unresolved.

<a id="fr67-sealed"></a>

### Why the sealed vessel now passes

The submitted version matched **8/12** sealed checks. It refused the 58.7 mL vessel at 1 s and at 9094.94701772928 s, both alone and with two rigid neighbors. At 1 s, rounding the static load of 320000/27 Pa widens the [residual bound](#tube-certificate) to 9.095 × 10⁻⁷ pL/s. The acceptance limit is 10⁻¹⁰ pL/s.

[Summing the node balances](CellsProofs/Tissue/TubeSealed.lean) fixes the only wall's volume rate at the sum of injections when the component has no pressure port. If each injection vanishes, the pressure power identity also forces every discharge to vanish. The solver then uses a zero-width rate interval only if all reported pressures equal the correctly rounded load and every reported volume rate is zero. A driven component elsewhere can still flow. The pressure-port, second-wall, nonzero-injection and dry-wall controls keep their original decisions. All **914** originally passing cases still pass. On the combined host, 913 retained the same numerical readings. Choosing the smaller pressure offset moved the two-wall rates from ±0.3333333333333335 to ±0.3333333333333332 pL/s, both within tolerance of ±⅓. The Lean result assumes exact arithmetic. The host comparison checks the rounding decision separately.

<a id="fr67-coupled"></a>

### A reaction beside a moving wall

A mixed chamber exchanges liquid with a 12 pL vessel for 0.5 s. Edge resistance 1/2 and midpoint wall resistance 1/4 in Pa s/pL give inflow q = −1, 0 or 1 pL/s at port pressure 1 + 3q/4 Pa. Each mobile layer ends with (12 + q/2)/2 pL. A stationary pool keeps its 2 pL reference volume. The [driver](checks/tube_network.py#L1339) reads the old concentrations. It varies the edge orientation, the sign convention for all three transfers and their order independently.

The stationary pool starts with 8 amol, sends two 1.5 amol packets and receives 0.5 amol. It ends with 5.5 amol. The [reserve proof](CellsProofs/Tissue/TubeTransport.lean#L403) gives **3/8** as the minimum cap. A check of the net change alone would give 5/16. All 24 cases at 3/8 passed, and all 24 at the immediately smaller binary64 cap refused the gross debit with the input unchanged.

For the accepted steps, **52 values per case** cover pressure, flow, work, heat, volumes, face and radial transfers, conversions from the initial amounts, port receipts, amounts and final concentrations. The comparison uses relative tolerance 2 × 10⁻¹³ and absolute tolerance 2 × 10⁻¹⁴ in each field's units, with exact checks on the cap and agreement of the two final vessel volumes. [Summing a group of pools](CellsProofs/Tissue/TubeTransport.lean#L384) cancels internal transfers. A species total can still change by conversion or through a port.

<a id="fr67-paired"></a>

### Two compliant chambers can move in opposite directions

Two paths connect 4 Pa and 1 Pa ports. A cross tube couples their interior pressures. In the [two-wall check](checks/tube_network.py#L1468), both rest volumes change over 0.5 s. The [wall equations](CellsProofs/Tissue/TubeNetwork.lean#L228) give the following results for the two chambers.

| Chamber | Pressure (Pa) | Storage rate (pL/s) | Initial → final volume (pL) | Stationary Y (amol) |
| --- | ---: | ---: | ---: | ---: |
| A | 3 | −0.5 | 16 → 15.75 | 4 → 5 |
| B | 2 | +1.75 | 12 → 12.875 | 12 → 11.5 |

The port work is 29/8 fJ. Liquid heat is 21/8 fJ and wall heat is 53/256 fJ. The check also scores active, exterior and rest-volume work separately. All **48** layouts matched **84 readings each** across 24 node labelings and two orientations of the five edges. Total X plus Y rose from 130 to 132.625 amol. The port supplied 3 amol and the outlet removed 0.375 amol. The local transfers change the two species totals and cancel in the combined amount.

<a id="fr67-signed"></a>

### Signed flow and energy at the limits of arithmetic

Transferring 1 pL in 1 s between two 4 pL nodes must leave 3 and 5 pL. Negating an unsigned 8-bit input before conversion once left **259 and 5**. Taking the magnitude of the most negative signed integer also reversed transfers. The [signed checks](checks/tube_network.py#L1579) cover both directions and a draining port. All **48** combinations of integer width, flow direction or port, and layer layout now match exact integer balances. Before the kernel converted integers to binary64, none passed with overflow treated as an error. This conversion now happens before negation or taking the magnitude.

An overflowing 2C could also erase ¼ fJ of initial wall energy and −¼ fJ of rest work together. The corrected host rejects that wall. The [host regression](../tests/unit/test_tube_network.py) checks a separate tiny displacement with representable energy ⅛ fJ, and an edge with heat rate 2⁻¹⁰⁰ fJ/s. In both cases the intermediate square rounds to zero before division. The kernel now computes the exceptional quotient with rational arithmetic.

<a id="fr67-conditioning"></a>

### A small amount error can dominate the final concentration

Start with 1 amol in 1 pL, withdraw liquid for one second, and leave 2⁻ᵏ pL. A passive, mixed chamber should stay at **1 µM**. The host forms the ¾ and ¼ withdrawals separately in binary64. On the last two rows their sum is slightly smaller than the liquid withdrawal at 1 µM.

| k | Default cap of 0.90 | Cap of 1 | Excess retained amount at cap 1 |
| --- | --- | ---: | ---: |
| 1, 3 | 1 µM | 1 µM | 0 |
| 4, 20, 40, 51 | Refused | 1 µM | 0 |
| 52 | Refused | 1.25 µM | 2⁻⁵⁴ amol |
| 53 | Refused | 1.25 µM | 2⁻⁵⁵ amol |

The [stress test](checks/tube_network.py#L1641) passes **14/16** decisions. All six expected refusals and all ten accepted packet balances match. Eight of the ten accepted concentrations meet the existing tolerance (relative 2 × 10⁻¹³, absolute 2 × 10⁻¹⁴ µM). The two misses at cap 1 remain in the [layer claim](claims/tube-layer-carriage.md#numerical-comparison). The default cap rejects both inputs. [Lean bounds the amplification](docs/EXAMPLES.md#tube-reserve-error) given separate amount, volume and final rounding errors.

<a id="fr67-split"></a>

### FR-67 concentration after an internal transfer

The [D602 split test](docs/CPU_REPLAYS.md#tube-split) sends liquid between two initially identical, mixed 1 pL chambers. Both directions and all 36 pairs of final amounts agree with the recorded face packets. Only **14/36** runs preserve the starting concentration in both chambers. Each readout also matches its own stored amount divided by the current volume. The error arises earlier in the transfer.

With 2⁻⁵³ pL left in the donor and 1.5 µM initially, the engine reports **2.5 µM** there. Rounding a single unsplit product gives **2 µM** and preserves the donor concentration in only 22/36 runs. Both mechanisms matter because the ¾ and ¼ volume shares and the solute products can each lose a remainder.

Accounting for [both remainders](docs/EXAMPLES.md#tube-split) on both sides before rounding the final amounts restores **36/36** within tolerance. Both concentrations are exact in 30 of those cases. The same transfer cancels before rounding. The two rounded endpoint amounts need not sum exactly to the initial inventory. This control uses a cap of 1 and tests no reaction or wall motion. The default cap of 0.90 excludes all near-empty cases in this series.

<details>
<summary>Replay the 1,014 host cases from lean/</summary>

Use the [CPU environment](docs/CPU_REPLAYS.md#environment) with the two FR-67 modules available. Each command prints the expected and actual readings or rejection. A failed comparison exits 1. A missing host exits 2.

```bash
(
  set -e
  for section in pressure solvability bridge pins walls endpoints loads \
      carriage gradients pulse cycle debits products remainders counterflow coupled paired
  do
    "$cells_python" -B checks/tube_network.py "$section"
  done
  "$cells_python" -B checks/tube_bench.py host
  "$cells_python" -B checks/tube_bench.py sealed
)
```

</details>

The [signed and near-dry commands](docs/CPU_REPLAYS.md#tube-limits) are separate so the concentration failure stays visible.

<a id="binding-free-pool"></a>

## Accurate ligand totals can hide large errors in free concentration

[D600 on CPU](docs/CPU_REPLAYS.md#binding-free-pool) accepted all 18 synthetic cases. At the returned free logs, recomputing the ligand totals gave relative errors below 3.45 × 10⁻¹⁵ for every case. Applying a separate relative limit of 10⁻¹³ to **each free concentration** gave **10/18**. The five ordinary mixtures passed on NumPy and compiled CPU JAX x64. Four strong-binding mixtures missed on both.

The table gives the free X concentration from the [scalar balance](docs/EXAMPLES.md#binding-free-pool) and the reported value divided by that reference. All four mixtures have 1 mM binder, with at most one X or one Y bound.

| X and Y totals (mM) | Log weights at 1 mM | Free X (mM) | NumPy / reference | JAX / reference |
| --- | --- | ---: | ---: | ---: |
| ½, ½ | 80, 80 | 2.12418 × 10⁻¹⁸ | 0.6463 | 19.6186 |
| ¼, ¾ | 79, 80 | 2.41464 × 10⁻¹⁸ | 12.5646 | 0.02805 |
| ½ − 2⁻⁵⁴, ½ | 80, 80 | 1.61625 × 10⁻¹⁹ | 2.8329 | 1.0851 |
| ½ + 2⁻⁵³, ½ | 80, 80 | 5.55923 × 10⁻¹⁷ | 1.1269 | 1.0973 |

In the last two rows the binary64 sum of X and Y rounds to 1 mM in both cases. The exact excesses have opposite signs, and the true free X concentrations differ by a factor of about 344. At the precision shown, exponentiating the returned log and reading the free concentration from speciation give the same ratios. The engine checks conservation. Its tolerance alone cannot certify free concentrations in this regime.

<a id="binding-equal-drive"></a>

## Two accurate totals can give the wrong lag decision

In a 1 pL voxel with log weights 80, drive **both** ligands at t fmol/s. The [exact equilibrium](docs/EXAMPLES.md#binding-equal-drive) has 2.12418 × 10⁻¹⁸ mM of each free ligand. Lean proves the two decisions at the 0.001 pX limit. It also proves that every trial concentration from 10⁻¹⁸ to 5 × 10⁻¹⁷ mM reproduces both ligand totals within 10⁻¹³ relative error when its bound forms are recomputed.

| t per ligand | Exact equilibrium lag, rounded | Free concentration at a nearby equilibrium | Lag there, proved bound |
| --- | ---: | --- | --- |
| 2⁻¹²⁴ | 0.000565709 pX, accept | [1.0, 1.4] × 10⁻¹⁸ mM | Above 0.001 pX, refuse |
| 2⁻¹²³ | 0.001131419 pX, refuse | [4.0, 5.0] × 10⁻¹⁷ mM | Below 10⁻⁷ pX, accept |

The [D600 free reads](#binding-free-pool) of 1.373 × 10⁻¹⁸ mM in NumPy and 4.167 × 10⁻¹⁷ mM in compiled CPU JAX fall in those two intervals. The last column describes exact arithmetic at the trial concentrations. The D600 lag solve failed before it could produce those finite values.

The [D600 voxel replay](docs/CPU_REPLAYS.md#binding-equal-drive) matched the maximum lag and decision on **14/28** checks. All 14 ordinary readings passed. At log weight 80, NumPy reported a singular matrix and compiled CPU JAX returned infinite maximum lag. Supplying the reference free logs directly to the lag kernel gave **6/12**, with the same six strong-binding cases still failing. The [opposite-drive readings](#binding-recheck) were unchanged byte for byte.

<a id="competitive-ligand-preference"></a>

## Which competitor binds more strongly?

For each study, Cells used affinities from a separate assay. Dividing the two simulated bound-to-free ratios gave the same preference as the competition spectrum in each study. The [paired comparison](WET_LAB_EVIDENCE.md#pair-competitive-ligand-preference) scores only this ordering.

| System | Inputs for Cells | NMR ratio | Cells |
| --- | --- | ---: | ---: |
| [CB7 with PXD and HMD](https://doi.org/10.1039/D1OB01304A), Fig. 4 | Table 1 fluorescence in water | 17.7 ± 1.4 | 16.39 |
| [Host 4 with guests 7 and 9](https://www.rsc.org/suppdata/d3/sc/d3sc01027a/d3sc01027a1.pdf#page=77), Fig. S108 b–e | Table S2 calorimetry in chloroform | 6.3 ± 0.7 | 5.93 |

The first spread is the SD of six peak combinations in one spectrum. The second accompanies one titration with four two-guest mixtures. Its caption leaves the statistic unspecified. The [input file](checks/data/competitive_binding.json) records the assay conditions and units. The free-concentration check passed on the five compositions on both backends. That numerical check compares the engine with the scalar balance. The experimental selectivity cancels the empty binder and gives no independent test of the absolute free pools.

<a id="binding-common-mode"></a>

## The inverse retains a weak response that the stored matrix loses

This comparison uses two **release** forms at prescribed free logs. For [seven prescribed cases](docs/CPU_REPLAYS.md#binding-free-pool), the three methods gave **21/21** positive responses when evaluated from form probabilities before matrix storage. Summing the stored entries with exact arithmetic gave **15/21** positive responses, although all 21 matrices met the entry tolerance. NumPy, compiled CPU JAX and the residual Jacobian each gave zero at (−40, −41) and (−40, −40) for unit releases and 1 mM binder. The true responses are 6.954 × 10⁻¹⁸ and 1.062 × 10⁻¹⁷ mM. This [matrix discrepancy](claims/binding-ligand-response.md) stays open.

The engine also computes an inverse block separately. At 1 pL the [sum S of its ligand entries](claims/binding-common-mode.md) agreed with an independent inverse sum within 1.09 × 10⁻¹⁵ relative error in **10/10** readings. At the four weak readings 4/S recovered the common response to within 4.5 × 10⁻¹⁶ relative error. At (−2, −3) it was 2.34% low, as expected from the [row-sum difference](docs/EXAMPLES.md#binding-common-mode). Only the four weak readings test 4/S as a substitute.

<a id="binding-recheck"></a>

## What changed after the D599 binding repairs?

| Check | Earlier record | D600 CPU result |
| --- | --- | --- |
| [Stored inverse entries](#d597-binding-inverse) at prescribed logs | D597 passed 2/4 | **4/4**. At log weight 80 the entries now round to the same number. The stored action gives (0, 0). The exact action is (2, −2) per fmol. |
| [Lag at accepted logs](#d597-binding-lag) | D597 passed 6/12 | **6/12**. Strong binding still gives a singular solve in NumPy and nonfinite lag in compiled CPU JAX. |
| One buffered voxel at 0.001 pX | Same binding inputs at smaller drives | **6/12** single-rate and **8/16** paired readings matched both maximum lag and decision. All strong-binding readings failed. |
| [All 65 forms present](#d591-binding-ladder) | D591 refused one input | **3/3** totals reached the reference root in both kernels and the tissue read. |
| [Adjacent log inputs](#d591-binding-contrast) | D591 lost the contrast | **18/18** mixed entries passed across three inputs, three methods and both orders. |
| [Reference changes](#d583-binding) | D583 passed 5/11 signed and 8/16 positive cases | **11/11** signed and **16/16** positive. All 80 downhill trials were accepted and all eight uphill trials rejected. |
| [Shared release](#d585-binding-budget) | One accepted result needed 29.15 times the available stock | **22/22** outcomes. The independent inventory test certified all eight returned roots and confirmed 14 refusals. |
| [Unequal release counts](#d589-weighted-release) | D589 passed 25/30 signs | **30/30** signs. Of ten positive margins, eight returned roots and two involved a free concentration below binary64 range. Both of those were refused. |

The 108 one-ligand permutations on each backend gave **216/216** correct signs and validity decisions. The separate margin test met its tolerance on **80/80** readings, including 78 nearest values. All results concern the stated inputs and readouts. [Replay commands and revision](docs/CPU_REPLAYS.md#binding-free-pool)

<a id="d597-binding-inverse"></a>

## D597 loses the response to opposite ligand changes

A node of volume 1 pL has 0.5 mM of each ligand and 1 mM of a binder that accepts either one. Both bound forms have the same log weight at 1 mM. The [exact derivative](docs/EXAMPLES.md#binding-inverse) of the free logs along (1, −1) is (2, −2) per fmol for either weight setting. NumPy and compiled CPU JAX x64 gave the same results at a prescribed free log.

| Log weight | Nearest exact inverse entries in row 1, per fmol | D597 row 1, per fmol | Stored action | Raw solve |
| --- | --- | --- | --- | --- |
| 0 | 2.17082, 0.17082 | 2.17082, 0.17082 | (2, −2) | ≈(2, −2) |
| 80 | N, N | 18014398509481956, 18014398509481952 | (4, 0) | (4, 0) |

N = 117692633418510000. The [entry check](docs/CPU_REPLAYS.md#d597-binding) passed **2/4** backend and weight combinations. At 80, two effects matter. D597 underestimated the entries. Even with each entry rounded to nearest, spacing 16 erases a difference of 2. The rounded Hessian has determinant zero. The raw solve assumes a positive definite input, so its output here serves only as a diagnostic.

<a id="d597-binding-lag"></a>

## D597 accepts the concentrations and loses the lag even at rest

The [lag check](docs/CPU_REPLAYS.md#d597-binding) uses the engine's accepted free logs. At each weight the two backends tested zero drive and both signs of an opposite drive. Both passed all three ordinary cases. At log weight 80, NumPy raised `LinAlgError: Singular matrix` at the conservation solve and compiled CPU JAX returned two NaNs in all three cases. The expected lag was zero at rest and ±(1.33385632, −1.33385632) for the two driven cases.

| Input to the lag calculation | Log weight 0 | Log weight 80 |
| --- | ---: | ---: |
| Accepted logs, native conservation rows | 6/6 | 0/6 |
| Prescribed logs, native rows | 6/6 | 0/6 |
| Accepted logs, [equivalent rows](docs/EXAMPLES.md#binding-lag) before multiplication | 6/6 | 6/6 |

Only the first row sets the numerical verdict. Prescribing the reference log leaves the failure in place. The last row isolates loss of the small free amounts when forming the conservation matrix.

At 80 the exact free concentration is about 2.12418 × 10⁻¹⁸ mM. NumPy and JAX returned 0.6463 and 19.6186 times this value. Recomputing the relative total residual at each accepted log gives 3.83 × 10⁻¹⁸ and 8.31 × 10⁻¹⁷, both below 10⁻¹³. [Even a twentyfold error](CellsProofs/Chemistry/BindingInverse.lean#L326) can meet that tolerance. The test uses synthetic inputs. Accuracy in biological preparations remains open.

<a id="d597-mixed"></a>

## D597 restores both mixed derivatives at large log differences

For J = s(exp F − exp R) at fixed scale s, changing R leaves the F slope of J unchanged. [Lean proves](CellsProofs/Chemistry/FluxCurvature.lean) that both mixed derivatives of J vanish and both mixed derivatives of J² equal −2s² exp(F + R). This gives a zero and a nonzero check with the same inputs.

The [compiled CPU JAX reader](docs/CPU_REPLAYS.md#replaying-the-d597-checks) compares both 2 × 2 log Hessians. Each of 13 inputs runs in four combinations of forward and reverse differentiation. A case passes only if all four agree with the reference within the stated tolerances.

| Check | D596 | D597 |
| --- | ---: | ---: |
| Both mixed entries of J exactly zero | 24/52 | 52/52 |
| All four entries for J² within tolerance | 36/52 | 52/52 |
| Both matrices pass in every mode | 5/13 | 13/13 |

At (F, R, s) = (350, 0, 1), D596 returned 1 and 0 for the two mixed entries of J in forward-over-forward mode. One mixed entry of J² vanished. [D597](https://github.com/Eidosoma/Cells/blob/0e0912284c8d66ecde5ae1b2961ffb2688779d7d/src/cells/laws/reactions/mass_action.py#L62-L118) gave two zeros for J and about −2.014 × 10¹⁵² for each mixed entry of J². The tests include both orders of the inputs immediately below, at and immediately above the switch at |F − R| = 1. The largest relative error among nonzero entries on D597 was below 5.6 × 10⁻¹⁶.

All nine [earlier derivative commands](docs/CPU_REPLAYS.md#d589-derivatives) also passed on D597. This includes 24 rate and squared-rate cases, 52 joint potential cases and all 208 directional bounds. The common-shift check still passed 9/9 in forward mode and only 3/9 for the diagnostic reverse sums. The six remaining sums were the nearest values on the grid of the stored partials. The three non-normal curvature references and 16 unresolved ordering intervals remain outside the score.

<a id="d596-field"></a>

## D596 agrees on the return order but still loses small amounts

The [D594 scatter change](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2513-L2564) keeps the sum of signed changes separate from the initial voxel stock. On [D596](docs/CPU_REPLAYS.md#replaying-the-d596-checks), NumPy and compiled CPU JAX followed the prescribed rounding order on all 184 kernel rows. The two eight-port checks still exit 1 because they also require the exact amount left in the voxel.

| One-voxel check | Matched rounded rule | Accepted | Accepted with exact stock |
| --- | ---: | ---: | ---: |
| Two or four ports | 80/80 | 56 | 56 |
| Eight exact debits | 80/80 | 80 | 32 |
| Eight-port grouping check | 24/24 | 24 | 8 |

A row compares one backend, storage convention, chemistry and port order on one input. The rounded rule sorts the debit magnitudes, adds them from zero with one rounding per addition, then subtracts the result from 1 fmol. Of the 24 refusals, 16 lost an individual endpoint in increment storage and eight rounded the voxel stock to zero. Each restored the original stock and cleared the debits. Exact stock uses the sum of the port endpoints before any debit rounding.

For example, with eight endpoints of three ticks each, every debit fits in one word. [D589](#d589-pairing) left 15 or 16 ticks. D596 consistently left **16 ticks instead of 24**. One tick here is 2⁻⁵⁶ fmol. The [separate subtraction control](#d591-split-returns) again recovered 22/22 final stocks in each of three CPU modes. The compensated addition control matched all 4,889 predicted orders per backend, including the case where forming the debit already discards the endpoint.

The [nine moving-contact runs](docs/CPU_REPLAYS.md#d586-field-replay) matched their final boundary checks for one, two and four ports. The one- and two-port runs each refused once and restored the boundary inputs. In the seven accepted runs the stored stock differed from the exact sum of the final port amounts. This comparison uses the engine's own post-transport endpoints so the difference arises in the return step.

<a id="d591-split-returns"></a>

## Keep the subtraction error when returning shares

For four quarter-shares of 1 fmol with one tick left at each port, rounding each change discards all four ticks. A [separate arithmetic control](https://github.com/Eidosoma/Cells/blob/27b26b0aec1513b4db1a3c1e822df9dc818a0b72/lean/checks/field_depletion.py#L748-L868) used D591's TwoSum at subtraction and posted each part to the two-word stock. One tick in this example is 2⁻⁵⁶ fmol.

| Order of posting | Exact final stocks per CPU mode |
| --- | ---: |
| Withdrawals first, both parts | 22/22 |
| Credits first, both parts | 21/22 |
| Withdrawals first, subtraction errors discarded | 17/22 |

NumPy and compiled CPU JAX with supplied and captured inputs gave the same results. Posting withdrawals first recovered all 352 intermediate sums per mode, including padding. Each sum was checked in integer ticks. [Lean proves](CellsProofs/Tissue/SplitReturns.lean#L121) recovery in this order from just the initial and final stock budgets when the endpoint shares are representable and the unassigned reserve is nonnegative.

The credit-first miss used two ports with no reserve and ticks of 2⁻¹⁰⁵ fmol. The staged shares were 1 and 2¹⁰⁵ ticks. The first port ended with 2¹⁰⁵ + 2⁵³ ticks and the second with one. Both stocks fit the budget, but the credit-first peak reached 2¹⁰⁶ + 2⁵³ + 2 ticks. The final stock was two ticks short. This checks posting arithmetic for one voxel. The [production scatter failure](#d589-pairing) stands.

[Example](docs/EXAMPLES.md#split-returns) · [CPU command](docs/CPU_REPLAYS.md#d591-split-returns) · [Claim](claims/overlapping-field-exchange.md)

<a id="d591-binding-anchor"></a>

## Project the binding counts before computing a variance

The [seven fixed inputs](#d589-binding-curvature) gave 13/21 positive responses from the stored matrices on D591. At (−40, −40) all three scalar calculations found about 1.06 × 10⁻¹⁷ mM. The closest matrix entries sum to zero.

The [scalar control](https://github.com/Eidosoma/Cells/blob/27b26b0aec1513b4db1a3c1e822df9dc818a0b72/lean/checks/binding_contrast.py#L153) used D591's form fractions in two variance calculations (NumPy and compiled CPU JAX) and one CPU JAX derivative of the projected balance. **All 21 responses were positive**, with relative error below 5 × 10⁻¹⁶ against rational enclosures from pairs of forms. The reader also checked the [anchor bound](docs/EXAMPLES.md#binding-anchor) on the exact stored probabilities. The [original matrix check](#d589-binding-curvature) and [mixed-entry check](#d591-binding-contrast) still fail. Neither control solves for an equilibrium.

[CPU command](docs/CPU_REPLAYS.md#d591-binding-anchor) · [Claim](claims/binding-ligand-response.md)

<a id="d591-binding-contrast"></a>

## Two inputs that one rounded binding score cannot distinguish

For a 1 mM binder with three exclusive release forms, keep the first two free log concentrations at −41 and −62. The two values below are adjacent binary64 numbers. On D591 each of the three methods returned the same Y,Z response for both inputs.

| Third log concentration | Reference (mM) | NumPy and compiled CPU JAX (mM) | Methods within tolerance |
| --- | ---: | ---: | ---: |
| −50 − 2⁻⁴⁷ | −0.03318852940489354 | −0.03318852940489647 | 0 of 3 |
| −50 − 2 × 2⁻⁴⁷ | −0.03318852940489613 | −0.03318852940489647 | 3 of 3 |

The third method differentiates the residual. Both matrix orders gave the same verdict. The [original three-ligand input](#d589-binding-curvature) passed this entry check on D591. The [new comparison](docs/CPU_REPLAYS.md#replaying-the-d591-checks) exits 1. The two allowed intervals are 7.09 × 10⁻¹⁶ mM apart. [Lean proves the separation](CellsProofs/Chemistry/BindingContrast.lean#L167) even with rounded references.

In a separate control we supplied the engine's form and moment functions with [differences of log weights](docs/EXAMPLES.md#binding-contrast). Subtracting **after** rounding the individual log weights passed 0 of 12 entry checks. Subtracting **before** rounding passed all 12, using at most 0.74% of the allowance. These are three inputs in two matrix orders on two backends. This control covers the mixed entry only. The [directional sign test](#d589-binding-curvature) still fails separately.

<a id="d591-binding-guard"></a>

## Which binding steps can we accept after rounding?

On the [three binder totals below](#d591-binding-ladder), a [separate reader](checks/binding_guard.py#L128) used D591's residuals, matrix solves and trial objectives. It kept the small-step shortcut only when the changes in form log weights spanned at most one unit. NumPy and compiled CPU JAX both reached tolerance in **4, 5 and 5 steps**. The middle case took fractions 1, ½, 1, 1, 1. For each backend rational bounds verified sufficient decrease at all 14 stored endpoints and rejection of all three skipped larger trials. The largest final relative residual was below 3.52 × 10⁻¹⁵. The production refusal stands.

With the shortcut removed entirely the same three starts needed 4, 5 and 8 steps. Among [186 additional starts](docs/CPU_REPLAYS.md#replaying-the-d591-checks), the full step met the real decrease test at every point. The rounded comparison rejected it 15 times in NumPy and 21 times in compiled JAX.

One [separately selected input](checks/binding_guard.py#L211) at 5/1024 mM makes the distinction decisive. At u = `-0x1.caa3af15208b0p-4` the residual was about 2.39 × 10⁻¹⁰ mM. All ten rounded objectives failed the test on both backends. All ten [partition comparisons](docs/EXAMPLES.md#binding-guard) passed. A full step reached tolerance. This is an injected scalar input from an exploratory search, with no evidence the parser visits it.

<a id="d591-binding-ladder"></a>

## D591 refuses a feasible 65-form binder

A 1 mM ligand binds in counts 0 through 64. All intermediates are present. The [three preparations](docs/CPU_REPLAYS.md#replaying-the-d591-checks) differ only in binder concentration. [Lean proves existence and uniqueness](CellsProofs/Chemistry/BindingArmijo.lean#L276) for the middle case. Independent rational enclosures around each root give the free concentration below.

| Binder (mM) | Free ligand (mM) | NumPy | Compiled CPU JAX | Tissue read |
| ---: | ---: | --- | --- | --- |
| 1/1024 | 0.9416347774252091 | Pass | Pass | Pass |
| 3/1024 | 0.9041023217286553 | Invalid at step 48 | Invalid at step 48 | Refused at parse |
| 5/1024 | 0.8940688374023945 | Pass | Pass | Pass |

At step two of the middle case the [D591 override](https://github.com/Eidosoma/Cells/blob/ade52d638607669530408355dfb4a07a3f0d5420/src/cells/laws/reactions/rapid_binding.py#L202-L219) takes the full step because the log change is only +0.1869. Across the forms the log weights change by as much as **11.96 relative to one another**. The full step increases the objective by 0.003681 mM. Half a step decreases it by 0.008708 mM and satisfies the decrease test.

Using 32 rational subintervals per range, the [reader](checks/binding_ladder.py#L78) verifies that undamped Newton sends [−0.001, 0.005] into [−0.185, −0.183] and back. The step stays below 0.19 and the absolute residual stays above 0.16 mM. [Lean proves the resulting alternation](CellsProofs/Chemistry/BindingArmijo.lean#L288) given those bounds. More iterations of the same real update cannot reach the root from zero. The observed engine refusal occurred at initialization, before any trajectory.

<a id="d591-binding-trial"></a>

## Checking a direction before equilibrium

We sampled eight iteration counts for each of the [five signed mixtures](#d589-weighted-release) on both backends. Each backend produced 30 finite log vectors out of 40, including invalid intermediate results. On each backend, **19 vectors** met the [reference hypotheses](docs/EXAMPLES.md#binding-direction). For all 38 the lower bound on spare binder was inconclusive when using separate absolute residuals. Projecting the balance first gave a positive lower bound.

For every eligible vector the independent calculation certified a downhill direction and sufficient decrease at the tenth trial. Reversing the direction failed the test. None of these 38 directions met the sufficient full-step conditions. In contrast, all five [constructed starts](docs/EXAMPLES.md#binding-start) met them. One reference step reduced the largest absolute log error across the five from 0.05665 to 0.001013. The (1, 18, 26) mixture still has a free concentration that rounds to zero in binary64. The [reader](checks/binding_trial.py#L153) uses a separate matrix and solve. These results leave the engine failures in place.

<a id="tube-certificate"></a>

## A sealed tube can have an exactly known rate and an unresolved pressure check

The [pressure bound](docs/EXAMPLES.md#tube-certificate) encloses each wall rate using the residuals of its component. With one wall and no pressure port the rate also equals the sum of injections. The [sealed check](checks/tube_bench.py#L243) uses this identity at a scale taken from the [latex volume labels](#fr67-wall). It tests a numerical decision with artificial sealed conditions.

| Inputs | Exact result | Development host |
| --- | --- | --- |
| 58.7 mL, one wall alone or with two rigid neighbors, 1 s | Zero rate | Both refused |
| Same, 9094.94701772928 s | Zero rate | Both refused |
| Same, next binary64 step size above | Zero rate | Both accepted |
| 58.9 mL control at 1 s | Zero rate | Both accepted |

The [pressure discrepancy](CellsProofs/Tissue/TubeCertificate.lean#L136) at 58.7 mL is only 5/27 of a binary64 spacing. Its implied rate interval at 1 s extends 9.095 × 10⁻⁷ pL/s from zero, beyond the 10⁻¹⁰ pL/s limit. This explains all four conservative refusals. The pressure port, second wall, injection and depletion controls passed. The [other 54 controls](docs/CPU_REPLAYS.md#tube-bench) also passed, including the [decay-rate bounds](CellsProofs/Tissue/TubeDecay.lean#L74). D591 lacked both host modules. The [v1 replay](#fr67-sealed) revisits all twelve decisions.

<a id="tube-observed"></a>

## What a measured phase transfer can tell us about withdrawals

[Beckett et al., Table 3](https://doi.org/10.1017/jfm.2011.264) give 0.185 mL/s for one phase in experiment 20 at zero net volume flow. Taking their ±15% as a range, **at least 0.15725 mL/s crosses in each direction**. [The same phase net permits larger gross rates](CellsProofs/Tissue/TubeObserved.lean#L41). A one-second step with a half-stock cap would require at least 0.3145 mL in each donor. These step and cap choices belong to the control. The experiment does not test admission.

[Jamadarkhani et al., Fig. 5g–h and Table 2](https://doi.org/10.3389/frwa.2025.1586916) measured 18.98 L leaving a tank while its inlet was open. The two outlet estimates fall short by 0.66 and 0.33 L. This is one independent example of measuring the outgoing volume separately from the level change. Neither study reports all the old stocks, gross withdrawals and receipts for the same discrete step. [Measurements and limits](claims/tube-donor-reserve.md#biological-evidence)

<a id="d589-binding-curvature"></a>

## D589 loses a positive direction in the binding response

[Increasing two free log concentrations together](docs/EXAMPLES.md#binding-curvature) exposed a failure that the standard entry checks missed. The [D589 engine](https://github.com/Eidosoma/Cells/tree/5be84c2a9b3f6055d79599f62f6f25fb72609867) and the derivative of its conservation residual still matched all 303 reference entries in the 80 existing S1–S7 states. The standard output, including the Mg comparison, was byte-identical before and after adding the new command.

The new command evaluates seven fixed inputs. Each nonzero test direction v must give vᵀHv > 0. We used exact fractions of the stored matrix entries to determine the sign. The table gives the common-direction response in mM. The first five rows use 1 mM of binder and two alternatives that each release one copy. The sixth removes the binder. The last row uses counts (7, 9, 11) and direction (0, 1/9, 1/11).

| Log concentrations relative to 1 mM | 80-digit reference | NumPy Hessian | CPU JAX Hessian | CPU JAX residual derivative |
|---|---:|---:|---:|---:|
| −2, −3 | 0.219 | 0.219 | 0.219 | 0.219 |
| −34, −35 | 2.81 × 10⁻¹⁵ | 3.89 × 10⁻¹⁶ | 3.89 × 10⁻¹⁶ | 2.80 × 10⁻¹⁵ |
| −36, −37 | 3.80 × 10⁻¹⁶ | −1.67 × 10⁻¹⁵ | −1.67 × 10⁻¹⁵ | 4.16 × 10⁻¹⁶ |
| −40, −41 | 6.95 × 10⁻¹⁸ | −1.97 × 10⁻¹⁵ | −1.97 × 10⁻¹⁵ | 0 |
| −40, −40 | 1.06 × 10⁻¹⁷ | 1.89 × 10⁻¹⁵ | 1.89 × 10⁻¹⁵ | 0 |
| −40, −41 without binder | 5.81 × 10⁻¹⁸ | 5.81 × 10⁻¹⁸ | 5.81 × 10⁻¹⁸ | 5.81 × 10⁻¹⁸ |
| [Three held ligands](https://github.com/Eidosoma/Cells/blob/fba08bd82c600d98e76e3a263b0b1d370fe30e0e/lean/checks/binding_response.py#L171-L186) | 4.06 × 10⁻¹⁶ | −2.17 × 10⁻¹⁴ | −2.18 × 10⁻¹⁴ | 4.43 × 10⁻¹⁶ |

**13 of 21** directional tests were positive. The two Hessians each gave three negative values. The differentiated residual gave two exact zeros. All 18 two-ligand matrices passed the existing entry tolerance, including six that failed the strict sign test. Each three-ligand matrix also missed the entry tolerance. A second calculation using 140-digit centered covariance confirmed all reference signs.

At (−36, −37) the [four entries sum to −15/2⁵³ mM](CellsProofs/Chemistry/BindingCurvature.lean#L79) on both Hessian paths. In separate form evaluations the two dominant probabilities alone exceeded one by 9/2⁵². This is large enough to reverse the sign in the [raw moment calculation](docs/EXAMPLES.md#binding-curvature). The sign test needs only the exported matrix. These are direct kernel inputs with fixed positive free concentrations. There is no Newton solve or tissue trajectory in this comparison.

<a id="d589-binding-resolution"></a>

**How much can rounding each entry explain?** For the five unit-binder pairs above, [rational bounds on the exact entries](docs/CPU_REPLAYS.md#binding-resolution) establish which binary64 value lies closest to each. At (−36, −37) those four nearest values sum to **+14/2⁵⁵ mM**, so storing each entry separately still permits a positive result.

At (−40, −40) and (−40, −41) the nearest values sum to **zero**. All six stored matrices at those inputs have entry magnitudes above 1/8 mM. Even with exact addition their sums differ from the true responses by at least 100%. This includes the two positive Hessian sums at (−40, −40). [Lean proves the storage limit](docs/EXAMPLES.md#binding-resolution) for any entries in that range. The original sign decisions above stand.

<a id="d589-binding-pivot"></a>

**Which coordinate should carry the common change?** At the [three-ligand input](https://github.com/Eidosoma/Cells/blob/fba08bd82c600d98e76e3a263b0b1d370fe30e0e/lean/checks/binding_response.py#L171-L186), the two stored Hessians have negative determinants, approximately −1.2143 × 10⁻³⁰ mM³ for NumPy and −1.2167 × 10⁻³⁰ mM³ for compiled CPU JAX. An exact change of basis preserves their signs. The residual derivative has positive determinant but lacks symmetry.

In a separate calculation we replaced one column of the identity by w = (99, 77, 63) **before rounding** the reference response. Each independent entry of the resulting symmetric matrix could take its nearest binary64 value or either adjacent value. We tested all 3⁶ possibilities with exact principal minors.

| Column replaced | Score wⱼ²Hⱼⱼ (mM) | Normalized determinant at nearest entries | Positive definite | [Whole interval certified](docs/EXAMPLES.md#binding-pivot) |
|---|---:|---:|---:|---|
| 1 | 1.39 × 10⁻¹⁴ | 2.11 × 10⁻¹⁷ | 405/729 | No |
| 2 | 1930.031653577920 | 0.99993046660639 | 729/729 | Yes |
| 3 | 1930.031653578114 | 0.99993046660649 | 729/729 | Yes |

With column 1, lowering diagonal 2 or 3 alone by one step reversed the determinant sign. Columns 2 and 3 stayed positive definite even between the tested values. A separate 190-digit centered calculation reproduced the nearest entries. These counts describe the [sensitivity of one reference matrix](docs/CPU_REPLAYS.md#binding-pivot). They give neither a failure probability nor a convergence result for the engine.

<a id="d589-binding-scale"></a>

**How accurate is the response in other directions?** For a binder with mutually exclusive releases, [two shares](docs/EXAMPLES.md#binding-scale) determine a sufficient bound. We checked the hypotheses at the same three-ligand input using rational intervals. The table covers the complete range from each nearest entry’s lower neighbor to its upper neighbor. Entries may vary independently.

| Replaced column | Release fraction | Share of free response along w | Chosen γ | Relative error bound in every direction |
|---|---:|---:|---:|---:|
| 1 | 3.65 × 10⁻²² | 0.0000704 | 3 × 10⁻²² | 4.45 × 10⁶, sign unresolved |
| 2 | 0.00404 | 0.00303 | 0.0015 | 8.89 × 10⁻¹³ |
| 3 | 0.996 | 0.99690 | 0.94 | 1.42 × 10⁻¹⁵ |

These are upper bounds on the error of a quadratic form when we change the exact reference coordinates **before** rounding. In column 3 the exact response divided by its [diagonal scale](CellsProofs/Chemistry/BindingScale.lean#L258) lies between 0.94 and 1.06. A separate 190-digit calculation checked the bounds at all 64 symmetric corners per column. The [reader](docs/CPU_REPLAYS.md#binding-scale) also rejects a bound that requires more than the available release or free share.

Using the stored D589 matrices instead, wᵀHw was −1.0434 × 10⁻⁸ mM for NumPy and −1.0455 × 10⁻⁸ mM for CPU JAX. The [reference along w](CellsProofs/Chemistry/BindingScale.lean#L362) is +1.94984 × 10⁻¹⁰ mM. The residual derivative gave +2.12588 × 10⁻¹⁰ mM, about 9% high. The earlier table uses a different direction, (0, 1/9, 1/11).

[Replay commands](docs/CPU_REPLAYS.md#binding-curvature) · [Response claim](claims/binding-ligand-response.md)

<a id="d589-binding-demand"></a>

## Choosing the binding coordinates from the totals

Can we choose a common direction before solving? For the five [positive neighbors](#d589-weighted-release), each ligand requires at least a fraction −tᵢ/(T kᵢ) of the binder. The third requires almost half, the others one quarter each. We replaced column 3 of the identity with the smallest positive integer vector proportional to (1/kᵢ). This [maximizes a lower bound](docs/EXAMPLES.md#binding-demand) on the response relative to its diagonal scale.

[Lean proves](CellsProofs/Chemistry/BindingDemand.lean#L402) that at each exact equilibrium, entry errors up to 2⁻⁵¹ times the larger of 10⁻¹³ mM and the absolute entry preserve positivity. The relative error in the quadratic response is then **at most 1.09 × 10⁻¹⁴** in every nonzero direction. We formed the reference in the new coordinates before rounding.

| Release counts | Column inserted | Approximate minimum of the scale bounds (mM) | Maximum share of entry allowance used, rounded up |
|---|---|---:|---:|
| 7, 9, 11 | 99, 77, 63 | 3.53 × 10⁻¹² | 43.54% |
| 7, 8, 13 | 104, 91, 56 | 2.79 × 10⁻¹² | 43.54% |
| 1, 18, 26 | 234, 13, 9 | 1.44 × 10⁻¹³ | 44.45% |
| 7, 10, 11 | 110, 77, 70 | 4.35 × 10⁻¹² | 56.47% |
| 7, 9, 13 | 117, 91, 63 | 3.53 × 10⁻¹² | 43.54% |

[Rational intervals](docs/CPU_REPLAYS.md#binding-demand) place the nearest binary64 value and both neighbors inside the allowance for all 45 entries. The bound covers independent variation between the neighbors, even without symmetry. Separately, all 3,645 symmetric combinations of the three choices passed the exact principal minor test.

D589 refused all ten positive inputs across the two CPU backends. This calculation uses their inputs alone. It leaves the [solver results](#d589-weighted-release) unchanged. For counts (1, 18, 26), the [first free concentration rounds to zero](CellsProofs/Chemistry/BindingMultiplicity.lean#L247) even though the transformed response retains its sign. The proof gives no convergence guarantee.

[Replay commands](docs/CPU_REPLAYS.md#binding-demand) · [Response claim](claims/binding-ligand-response.md)

<a id="d589-binding-margin"></a>

## D589 gives the right margin on eight controls per binder

For each of five binders we compared [the value of the margin](docs/EXAMPLES.md#binding-margin) with the exact inventory calculation. All **80/80** readings met the C4 bound across NumPy and compiled CPU JAX. The maximum absolute error was approximately 4.70 × 10⁻¹⁶ mM. All strict decisions agreed, including ten cases with exactly zero margin. Of the 80 values, 68 were nearest binary64.

A deliberately incorrect calculation chose the smallest integer projection before dividing by its scale. It preserved the strict decision in all 80 comparisons but missed the value in 50. With counts (7, 9, 11) and all four totals at 1 mM, that calculation gave 8 mM. Both D589 readings gave the nearest value to 932/239 mM. The [near-boundary discrepancies](#d589-weighted-release) below remain open. This check calls the margin function alone.

[Replay and controls](docs/CPU_REPLAYS.md#binding-margin) · [Feasibility claim](claims/binding-equilibrium-feasibility.md)

<a id="d589-weighted-release"></a>

## D589 and the smallest possible free concentration

If a form releases seven copies of a ligand, seven units of free ligand account for one unit of binder in the [weighted balance](docs/EXAMPLES.md#weighted-release). This gives three separate questions. Does a positive root exist? Can binary64 store positive concentrations to the requested accuracy? If the solver accepts a trial, does it satisfy the balance?

We tested five synthetic binders on [D589](https://github.com/Eidosoma/Cells/tree/5be84c2a9b3f6055d79599f62f6f25fb72609867). Each has a base form and three competing releases. For counts (a, c, d), hold the first two totals at −a/4 and −c/4 mM. Test −d/2 mM and the two adjacent binary64 values as the last total. The [exact remaining inventory](CellsProofs/Chemistry/BindingMultiplicity.lean#L236) is the last perturbation divided by d. Only the higher neighbor has a positive root.

| Release counts | Denominator of the limiting direction | Correct strict decisions out of six | Higher neighbor on NumPy and compiled CPU JAX |
|---|---:|---:|---|
| 7, 9, 11 | 239 | 4 | Both refused |
| 7, 8, 13 | 251 | 5 | Both refused |
| 1, 18, 26 | 256 | 5 | Both refused, below binary64 range |
| 7, 10, 11 | 257 | 6 | Both refused |
| 7, 9, 13 | 271 | 5 | Both refused |

The strict margin agreed with the exact test in **25/30** cases. The kernel reported zero for four positive margins. On the 271 boundary JAX reported a positive margin. The solver refused all 30, including all eight representable positive cases. For 256 the [first free concentration](CellsProofs/Chemistry/BindingMultiplicity.lean#L247) lies below half the smallest positive binary64 number. Refusal is appropriate there, and the margin must still be positive. Counting both conditions gives **20/30**, compared with 19/30 if all positive mathematical roots require a return. The diagnostic integer directions gave 22/30 correct strict decisions. Rescaling each direction separately need only preserve the exact sign test.

The [reference change](claims/binding-reference-shift.md#numerical-comparison) still passed 5/11 signed cases and 8/16 tissue controls. The [unit releases](claims/binding-shared-release.md#numerical-comparison) passed 14/22 complete cases. Their separate inventory check certified two returned vectors, ruled out one, and counted five refusals with a positive root and 14 correct refusals. The unequal counts exercise the signed kernel directly. No tissue with negative ligand amounts was run.

The [rounded direction diagnostic](docs/CPU_REPLAYS.md#binding-products) found that both the 257 and 271 normalized direction vectors would give a strictly positive margin at the boundary even with exact dot products. The [bounds on concentration error](docs/EXAMPLES.md#binding-projection) require an accepted trial. D589 refused both higher neighbors on each backend, so its four rows supply no such test.

[Commands and scoring](docs/CPU_REPLAYS.md#d589-weighted-release) · [Existence criterion](claims/binding-equilibrium-feasibility.md) · [Concentration bounds](docs/EXAMPLES.md#weighted-release)

<a id="d589-derivatives"></a>

## D589 restores the missing derivatives

On [D589](https://github.com/Eidosoma/Cells/tree/5be84c2a9b3f6055d79599f62f6f25fb72609867), the [mean chemical potential](claims/divided-potential.md#numerical-comparison) and [squared reaction rate](claims/ideal-flux-curvature.md#numerical-comparison) pass their numerical checks. All nine [CPU reports](docs/CPU_REPLAYS.md#d589-derivatives) matched the earlier trial byte for byte. The tolerances and the distinction between scored and diagnostic rows stayed the same.

| Compiled CPU JAX check | D588 | D589 |
|---|---:|---:|
| Potential and initial slope | 13/13 | 13/13 |
| Initial-amount curvature | 5/10 | 10/10 |
| Signed change at fixed initial amount | 2/23 | 23/23 |
| Ordering of adjacent changes | 11/22 | 22/22 |
| Joint derivatives in all four modes | 48/52 | 52/52 |
| Order on separated intervals | 28/32 | 32/32 |
| Bounds in every direction for each Hessian | 192/208 | 208/208 |
| Hessians of J and J² | 16/24 | 24/24 |
| First and second forward derivatives under a common shift | 3/9 | 9/9 |

At zero change the [direction (1, −3)](#d588-curvature) now gives −0.9999999999999998 against −1 at all four amounts and in all four modes. At unit equilibrium the first diagonal of the Hessian of J² is **2**, up from zero. All [nine slope checks and 36 four-input controls](claims/ideal-flux-sensitivity.md#numerical-comparison) also passed. Three curvature references outside the normal range and 16 narrow intervals remain unscored.

**Reverse sums remain diagnostic at 3/9.** For all six [small shifts](docs/EXAMPLES.md#common-shift-resolution) the reverse derivative now equals the nearest multiple of the partials’ spacing. For F = −20 − 2⁻⁴⁸ and R = −20 the sum moved from −26 to −27 spacings against −26.558. The partial at −20 moved one spacing, increasing its absolute error from 0.348 to 0.652 spacings. Swapping the logs gives the same tradeoff. Ten of twelve partials individually rounded to nearest, down from twelve. The direct forward derivatives resolve all six shifts.

<a id="d589-pairing"></a>

## Equal debits isolate the effect of grouping

For eight equal shares of 1 fmol, one tick is 2⁻⁵⁶ fmol. Even when every debit and the total fit, sorting cannot repair a left-to-right sum of eight identical numbers. The engine accepted all 24 [D589 returns](docs/CPU_REPLAYS.md#d589-pairing). Each row below covers neutral and buffered exchange in total and increment storage on NumPy and compiled CPU JAX.

| Final ticks per share | Exact stock | Sequential from zero | Fixed balanced tree | Stored on D589 |
|---|---:|---:|---:|---|
| 3 each | 24 | 16 | 24 | 16 in 5 cases, 15 in 3 |
| 5 each | 40 | 48 | 40 | 48 in 5 cases, 49 in 3 |
| 8, 4, 4, 3, 2, 1, 1, 1 | 24 | 24 | 32 | 24 in 5 cases, 17 in 3 |

NumPy matched the sequential calculation in all 12 cases. Compiled JAX matched in the three neutral increment cases. The other nine results agreed with subtracting from the initial stock one debit at a time. In total **15/24** matched the sequential calculation and **5/24** recovered the exact stock. These are arithmetic tests at extreme depletion.

The [pairing theorem](docs/EXAMPLES.md#debit-pairing) covers signed postings when the individual debits and their total are representable. Across these and the five [D588 inputs](#d588-returns), the reader verified seven sets of seven exact additions. No single net debit can reach the nine-tick target. The reader also checked two signed examples, one mixing withdrawals and deposits on eight ports and one isolating a single tick after cancellation. The alternative trees are integer calculations outside the engine.

The [original eight-port check](#d588-returns) again gave 56/80 sequential matches and 26/80 exact returns. The isolated two-word control repeated all 4,889 predictions per backend. The [two- and four-port check](#d586-field-returns) repeated 64/80 matches.

<a id="d588-resolution"></a>

## When two rounded derivatives lose a small rate

Increasing both log activities by the same amount gives a derivative equal to the net reaction rate. On [D588](https://github.com/Eidosoma/Cells/tree/2eeba261f99186a700566d57694b5276d7f62651), compiled CPU JAX returned zero for this derivative in reverse mode at F = 2⁻⁵⁵, R = 0 and scale 3 fmol/s. The target is about 8.33 × 10⁻¹⁷ fmol/s, only 0.1875 of the spacing between neighboring numbers near either partial derivative.

The [six cases](docs/EXAMPLES.md#common-shift-resolution) use three pairs of logs in both orders. All twelve partials individually rounded to the nearest binary64 value. The largest error was 0.348 of one local spacing. The reverse derivative agreed in every case with the exact sum of the separately computed partials. In four cases that sum was the nearest multiple of their spacing to the target. At F = −20 − 2⁻⁴⁸ and R = −20, the sum was **−26** spacings, while the nearest multiple was **−27**. Swapping the logs reversed both signs.

[Lean proves](CellsProofs/Chemistry/ShiftResolution.lean#L64) that even the closest such multiple misses by more than 1% in all six cases. This limit applies to adding separately stored partials. A calculation that retains the net rate can avoid the loss. Agreement between two compiled results does not establish their evaluation order.

The [D588 replay](docs/CPU_REPLAYS.md#d588-resolution) repeated the [D583 result](#d583-curvature) of 16/24 Hessian cases and 3/9 forward shifts. The reverse sums met the same tolerance in 3/9 as a separate diagnostic. The [numerical verdict](claims/ideal-flux-curvature.md#numerical-comparison) still depends on the Hessians and forward shifts.

<a id="d588-curvature"></a>

## A curvature sign test at zero change

For the ideal mean chemical potential, increasing the starting amount by s and changing the signed increment by −3s must give [negative curvature](docs/EXAMPLES.md#joint-curvature). With zero initial change, the normalized curvature n²Q/RT is exactly **−1**. On [D588](https://github.com/Eidosoma/Cells/tree/2eeba261f99186a700566d57694b5276d7f62651) compiled CPU JAX gave **+0.5** within rounding for every combination of four starting amounts and four differentiation orders. The [test for all directions](docs/CPU_REPLAYS.md#d588-directions) passed the other 192 of 208 matrices. This is a consequence of the [mixed and diagonal errors](#d587-splice) in the zero-change branch.

<a id="d588-returns"></a>

## Three ways to lose a positive remainder

On D588 the [eight-port controls](docs/CPU_REPLAYS.md#d588-debits) use exact input changes throughout. The 80 cases span five sets of endpoints, two orders, neutral and buffered exchange, total and increment storage, and two CPU backends. All were accepted. A tick is 2⁻⁵⁶ fmol. These deliberately extreme amounts test arithmetic.

| Endpoint set | Exact ticks | Sum debits from zero, subtract once | Subtract from stock one at a time |
|---|---:|---:|---:|
| Common eight-tick grid | 112 | 112 | 112 |
| Outside the sufficient budget, exact result | 32 | 32 | 25 |
| No representable net debit | 9 | 8 | 1 |
| Loss without a tie | 32 | 24 | 37 |
| Excess without a tie | 40 | 48 | 45 |

NumPy matched the zero-buffer calculation in 40/40 rows and compiled CPU JAX in 16/40. All 24 discrepancies matched the last column. Only 26/80 stored the exact target. [The 32 → 24 example](docs/EXAMPLES.md#one-word-return) shows how even a representable total can be lost while summing the changes.

In a separate control we applied the two-word addition primitive directly to the stock. In each backend **4,888/4,888** distinct orders recovered the exact target, including 3,360 with both signs. Every high and low word matched the integer prediction at each step. One additional four-port control per backend lost a tick per port before summation. Both words then finished at zero, as predicted. Retaining [separate endpoints](#d587-recovery) addresses that earlier loss.

<a id="d587-splice"></a>

## Where the two mixed derivatives disagree

On [D587](https://github.com/Eidosoma/Cells/tree/ce90af69134c9de80bc114d75465702b1187961b), the ideal mean chemical potential depends on the initial amount n and the signed change d. At **d = 0** the two orders of differentiation must give −RT/(2n²). At n = 1 fmol the compiled CPU calculation returned zero when the slope in n was differentiated in d. The opposite order gave the expected −1.2887417058 pJ/fmol³. The second derivative in d was also zero, against −0.8591611372 pJ/fmol³. The initial-amount curvature passed.

All four second-order transform combinations showed these two errors at each of four starting amounts. The [joint check](docs/CPU_REPLAYS.md#d587-joint) passed 48/52 rows, 1,008/1,040 scalar comparisons and 28/32 separated ordering intervals. All 48 nonzero changes passed. The 16 adjacent binary64 intervals are diagnostic because even the rounded references can tie. The [earlier fixed-amount comparison](#d586-increment) used different probes.

The [degree-18 bound](docs/EXAMPLES.md#increment-series) covers four normalized derivatives on the inner interval. On the 36 eligible inputs a **separate host calculation** passed 144/144 checks. The largest truncation was about 7.56 × 10⁻¹⁸ and the largest rounded error about 1.04 × 10⁻¹⁶. The host polynomial is a control for the [reader](https://github.com/Eidosoma/Cells/blob/7f1be4337f5706e8fcf4c9c38a6b305d1bd56e7a/lean/checks/divided_potential.py). Those numbers do not describe the engine’s derivative at zero.

<a id="d587-recovery"></a>

## Returning many shares without losing a tick

The [D586 failure](#d586-field-returns) raised two questions. What if we retain both words of the stock and return each endpoint separately? Does it matter when a port takes its share back? On D587 we tested the existing two-word addition primitive in isolation, with integer totals as the reference. The [budget proof](docs/EXAMPLES.md#many-port-returns) guarantees exact recovery below a strict limit. At and above that limit we tested both a success and a predicted loss.

| Schedule | Orders per CPU backend | Exact final sums | Predicted losses reproduced |
|---|---:|---:|---:|
| Remove one share and credit its endpoint immediately | 181 | 180 | 1 |
| Remove all shares, then credit all endpoints in an independent order | 15,601 | 15,601 | 0 |

Across eight cases with one to five ports, **15,782/15,782 predictions matched on each of NumPy and compiled CPU JAX**. The [reader](https://github.com/Eidosoma/Cells/blob/7f1be4337f5706e8fcf4c9c38a6b305d1bd56e7a/lean/checks/field_depletion.py) checked both words at every posting. Of the paired orders, 179 stayed in budget, one reached 2¹⁰⁶ ticks exactly, and one lost a tick despite representable starting and final stocks. In the last case the rising share went first. Reversing the ports restored exact recovery. The [control](docs/CPU_REPLAYS.md#d587-returns) uses retained endpoints. It cannot recover a difference already rounded to a single debit by a live exchange.

<a id="d587-caffeine"></a>

## Caffeine on both sides of a membrane

Two laboratories measured caffeine on both sides. The donor signal fell and the initially blank receiver signal rose. The [D587 neutral route](docs/CPU_REPLAYS.md#d587-bath) predicted inward transfer for both starting gradients, outward transfer on reversal and zero at equality. Only the first direction was observed in these records. A positive fixture permeability suffices for that comparison. The [earlier dialysis controls](#d586-dialysis) measured a different observable.

- **Droplets.** [Nisisako, Portonovo & Schmidt, Fig. 5](https://cbmsociety.org/conference/proceedings_archive.html) started at 10 and 0 mM in about 5.9 and 4.8 nL. At 394 s the donor read about 4.1 mM. Receiver readings bracketing it at about 379 and 417 s were both near 4.25 mM. [Thesis Fig. 6-9](https://escholarship.org/content/qt8sr1v0w3/qt8sr1v0w3.pdf#page=98) shows the same record. Fixed nominal volumes would give 5.51 mM at complete mixing. If both bulk concentrations were at most 4.5 mM at 394 s, at most 48.15 of the initial 59 pmol would be in those two volumes. The 10.85 pmol difference depends on an assumed ceiling and fixed volumes. The alternating local readings do not establish a loss.
- **Membrane insert.** [Frison et al., Fig. 5b–c](https://pmc.ncbi.nlm.nih.gov/articles/PMC13261619/) started at 10.7 and 0 mM. At roughly 6, 12, 18 and 24 h the donor markers read 9.6, 9.3, 8.9 and 8.4 mM, the receiver 0.4, 0.7, 1.0 and 1.3 mM. We use the graph despite the text placing 1 mM at 6 h. The receiver volume after filling is unspecified. Treating the rounded readings as simultaneous bulk values with fixed starts, **0.10 mM** is the [smallest common correction allowance](docs/EXAMPLES.md#bath-fraction) consistent with any fixed volume ratio. The 6 and 24 h rows force it. A donor fraction of ⅓ attains it. The allowance measures consistency of those numbers. The assay precision remains unknown. The NMR slices were interleaved and local.

The [figure readings and assumptions](checks/data/caffeine_transfer.json) leave mass closure and permeability open in both preparations. Separately, the five component checks had a maximum flux error of 7.11 × 10⁻¹⁵ fmol/s. The resolved pump tissue at 20 ms gave −0.0002160444 fmol inward against −0.0002161662 from the passive reference, with maximum final relative amount error 1.71 × 10⁻⁴.

<a id="d586-field-returns"></a>

## 29 December 2026 · A moving contact can change the CPU acceptance decision

On [D586](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd), four passive cells drew from one 1 fmol voxel. The public runner completed 2,047 steps without a checkpoint edit. It refused the final interval [7.99609375, 8] s. With identical inputs to the last return, **NumPy stored 2⁻⁵³ fmol and compiled CPU JAX refused and restored the full incoming state**. The four positive stage endpoints summed to 1.05818 × 10⁻¹⁶ fmol. This is less than one molecule. The result concerns arithmetic and the domain guard.

The [reader](https://github.com/Eidosoma/Cells/blob/c7ffebf257c617a26d3bef786fc75acf0eae1c3c/lean/checks/field_depletion.py) separates three quantities. The physical target sums the final port amounts. The arithmetic reference rounds each debit, adds the sorted debits to zero, then subtracts once from the stock. A diagnostic subtracts the same rounded words from the stock one at a time. The table scores the arithmetic reference.

| Prescribed returns | NumPy | Compiled CPU JAX |
| --- | ---: | ---: |
| Neutral total | 10/10 | 4/10 |
| Buffered total | 10/10 | 4/10 |
| Neutral increment | 10/10 | 10/10 |
| Buffered increment | 10/10 | 6/10 |

Five cases in forward and reversed declaration order give **64/80 matches**. Twelve differences concern the stored amount and four concern admission. Neither order changes the verdict. The compiled differences follow the sequential subtraction diagnostic. Increments here have zero baseline. If subtracting an individual debit leaves no positive slot amount, the increment check expects refusal before summing.

- Two equal shares ending at 2⁻⁵⁴ fmol each have representable debits and sum. The neutral total paths return 2⁻⁵³ (NumPy) and 2⁻⁵⁴ (compiled). With four equal shares ending at 2⁻⁵⁵ each, the returns are 2⁻⁵³ and 2⁻⁵⁵.
- Four equal shares ending at (1, 1, 2, 4) × 2⁻⁵⁶ fmol separate admission from refusal. Both total kernels accept on NumPy and refuse on compiled CPU. The [two addition orders](CellsProofs/Tissue/FieldDepletion.lean#L117) explain how this can occur.

**Public histories.** The [passive model](docs/CPU_REPLAYS.md#d586-field-replay) uses the resolved pump composite, neutral permeation, ARS(2,2,2) and continuum field exchange. Three histories per port count match the compiled decision on all nine last returns. For accepted runs, the voxel and endpoint amounts also match. Rollback was checked on the isolated return. An exception from the runner exposes no post-refusal state.

| Ports | Both backends match the arithmetic reference | Example |
| --- | ---: | --- |
| 1 | 3/3 | A positive 1.47451 × 10⁻¹⁷ fmol endpoint produces zero after the rounded debit. Both refuse. |
| 2 | 1/3 | For a 7.19910 × 10⁻¹⁷ fmol target, NumPy stores 2⁻⁵³ and compiled CPU stores 2⁻⁵⁴. |
| 4 | 0/3 | The case above changes admission. In the ordinary control both accept near 0.00097949 fmol and differ by 8.33 × 10⁻¹⁷ fmol. |

**A separate limit remains even in the prescribed order.** The [single-port replay](#d502-total-depletion) reproduced seven ordinary cases. All nine depletion controls followed the rounded calculation, yet only three attained the requested endpoint. Five refused and one doubled its target. Both backends again refused the shared 3 × 2⁻⁵⁵ fmol target in both orders. A [single debit word](docs/EXAMPLES.md#field-debit-spacing) cannot recover it. Keeping both words of a bounded sum can, provided the individual endpoints are still available. This is a proved alternative, with no change to the runtime.

<a id="d586-increment"></a>

## 29 December 2026 · Which argument of the chemical potential changes?

At fixed starting amount, increasing the signed change d **decreases the slope in d and increases the curvature in d**. For the [ideal row](docs/EXAMPLES.md#increment-sensitivity) this holds through d = 0. The [D586 CPU check](docs/CPU_REPLAYS.md#d586-increment-replay) uses 1 fmol, 1 pL, zero standard potential and 310 K.

| Variable | First derivative, both modes | Second derivative, all four modes |
| --- | ---: | ---: |
| Initial n, d held fixed | 13/13 | 5/10 scored, three non-normal references excluded |
| Change d, n held fixed | 15/23 | 2/23 |

For d = 0 all four second derivatives in d returned zero. The reference is −RT/(3n²) ≈ −0.859161 pJ/fmol³. From d = 10⁻⁶ to 1.000001 × 10⁻⁶ fmol the forward slope rose from 1.288740846375 to 1.288740846776 pJ/fmol². The reference fell by about 8.59 × 10⁻¹³. Across 22 neighboring pairs, both modes preserved slope order on 20, all four modes preserved curvature order on 12 and both tests passed on 11. The sample focuses on formula changes. It does not estimate failure prevalence. The [fixed-d comparison](#d583-divided-potential) remains distinct.

<a id="d586-tube-profile"></a>

## 29 December 2026 · From two velocity signs to a layer flow

[Avrahami, Kersh and Liberzon, Fig. 2](https://doi.org/10.1371/journal.pone.0166426.g002) show a forward center and reverse outer flow at t/T = 0.75 in run 10. The purple circles are measured particle velocities, averaged over 50 realizations per phase and along the tube. The dashed curves are model predictions. The two sides of the figure are views of one profile. [Fig. 4a](https://doi.org/10.1371/journal.pone.0166426.g004) integrates the same data.

We read 16 and 15 markers, sharing the center. With the [conditional bounds](docs/EXAMPLES.md#tube-area-bounds), the following are signed mean heights above the zero line in **plot pixels**, rounded outward to 0.01 pixel. Position and scale errors are not calibrated. The radius and ordinate trials illustrate sensitivity.

| Side | Half-area band | R = 213 px, no allowance | R = 200–215 px, ±2 px allowance |
| --- | --- | ---: | ---: |
| Left | Core | [0.20, 5.58] | [−2.11, 10.10] |
| Right | Core | [0.59, 8.98] | [−1.73, 13.86] |
| Left | Rim | [−15.44, −8.82] | [−18.61, −6.40] |
| Right | Rim | [−17.99, −9.44] | [−20.46, −7.03] |

The rim stays negative in this exercise. Either core interval admits zero after the perturbation. The local signs limit the instantaneous parabolic approximation through reversal. Neither layer discharge nor an exchanged tracer amount was measured independently. [Recompute from the figure readings](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage)

<a id="d586-dialysis"></a>

## 29 December 2026 · What remained in the donor?

In [Tian et al., Fig. 1A](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.838001/full#F1), copper sulfate inside a 50 mL bag fell from a nominal 100 mM to roughly 5 mM by 23 h. The 1 L bath was also near 5 mM. Complete mixing at unchanged volumes would give 100/21 mM. The plotted squares do not resolve equality. [Song et al., §3.5](https://doi.org/10.3390/foods15214004) found 1.93 ± 0.03 and 0.02 ± 0.01 mg/mL tannic acid inside a protein-free control bag before and after 24 h with three water changes (three preparations, mean ± SD).

Both independent teams report a positive residual concentration below the start. Neither series closes the donor and recipient inventories with measured final volumes and an established low-end quantitation limit. These readings cannot test a binary64 refusal, a shared release rate or the exchange heat. [Paired evidence](WET_LAB_EVIDENCE.md#pair-dialysis-residual) · [Observations](checks/data/continuum_field_release.json)

<a id="d585-binding-budget"></a>

## 29 December 2026 · Checking a binding result without solving for the root again

The [D585 engine](https://github.com/Eidosoma/Cells/commit/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8) returned the same 22 [three-ligand records](#d583-joint) as D583, byte for byte. The [additional reader](https://github.com/Eidosoma/Cells/blob/02b68b7915b70c7a444fd9aede0cdfa576cbbd22/lean/checks/binding_budget.py) uses the signed targets and the solver’s returned concentrations or refusal. It ignores the reported margin, the reference roots and the original scores.

Here M is the remaining inventory. The original reader requires a correct margin as well, so its 14/22 complete passes and the six problems below refer to different tests of the same rows.

| Direct CPU solver | Correct refusal, M ≤ 0 | Certified root | Contradicted root | Refusal with M > 0 |
| --- | ---: | ---: | ---: | ---: |
| NumPy | 7 | 1 | 1 | 2 |
| Compiled JAX | 7 | 1 | 0 | 3 |

For H = (−1/16, −1/16, −7/8 + 2⁻⁵³) mM the remaining inventory M is 2⁻⁵³ mM. NumPy’s three concentrations imply compatible estimates of the base form when examined individually. **Together with the base form they require 29.146 times M.** This rules out the requested 10⁻¹¹ relative accuracy. The two certified returns at H = (−¼, −¼, −¼) mM have relative error at most 1.09 × 10⁻¹⁴ per concentration.

As a control, substituting the rounded bisection roots certified all eight feasible rows across the two backends. Swapping the first and third free concentrations of the positive neighbor preserved the inventory exactly but failed the per-form test. The [bounds](docs/EXAMPLES.md#binding-trial-check) also allow an unresolved result. These signed targets go directly to the kernel. They bypass tissue initialization. [Replay both checks](docs/CPU_REPLAYS.md#d585-binding-replay)

<a id="d585-ring"></a>

## 29 December 2026 · The cooperative ring replay is unchanged

The [D585 CPU run](https://github.com/Eidosoma/Cells/commit/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8) matched the [D582 result](#d582-ring) byte for byte. The two cited engine files changed elsewhere. The ring functions and the five-shaft fixture used by [this reader](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/lean/checks/cooperative_ring.py) retained their definitions.

All 41,630 reversible pairs met the log-ratio tolerance. All 40 channels fired, and 15 exercised a rejected offer with no inventory change. Across 195 offers the largest heat error was 6.66 × 10⁻¹⁵ kBT. Both cycles returned the ring counts and left the chemical contribution to heat. The [same checks](docs/CPU_REPLAYS.md#replaying-the-d585-checks) cover the CPU reference. GPU execution and experimental heat remain separate questions.

<a id="fr67-readouts"></a>

## 29 December 2026 · How precisely does a tube predict a pressure drop?

Longer capillaries took longer to drain in [Beyer’s pressure records](#fr67-cycle-evidence) and [Francesio’s standpipe experiment](https://www.aifmantova.it/biblioteca/pubblicazioni/1993-4-Francesio-M-Svuotamento-serbatoio-acqua.pdf#page=7). Beyer marked a 63% drop. Francesio timed a 50% drop. Compare lengths **within** each apparatus.

For positive excess pressure satisfying p′ = −p/τ, [the mean value theorem applied to log pressure](CellsProofs/Tissue/TubeReadout.lean#L26) gives t = −log(f) τ(ξ) at some intermediate time ξ when pressure falls to fraction f. Extra nonnegative drag cannot shorten t below −log(f) RC at fixed R and C. If R equals a fixed resistance plus a term proportional to outlet length and C is constant, t is affine in length. At fixed R, standpipe storage proportional to cross-sectional area plus fixed storage instead gives an affine law in diameter squared.

Can one such line meet **all** the printed intervals in each of Francesio’s tables? Vary each dimension and time within its own interval, then widen each time interval by ε on both sides. Require a nonnegative slope and intercept. The [exact calculation](checks/tube_network.py#L1110) gives these minima.

| Variable | Rows setting the bound | Extra ε | Line meeting every widened interval, t in minutes |
| --- | --- | ---: | --- |
| Outlet length L, cm (Table 2) | 20, 80, 100 cm | 10.45125 s | t = (1233/8000)L + 67/160 |
| Standpipe diameter D, mm (Table 3) | 6.02, 13.50 mm | 5.81000 s | t = (70520/218941)D² |

The [length bound](CellsProofs/Tissue/TubeReadout.lean#L120) uses the largest permitted time at either end and the smallest permitted time in the middle. It holds for either sign of the intercept. The [diameter bound](CellsProofs/Tissue/TubeReadout.lean#L133) uses the fact that t/D² cannot increase when the intercept is nonnegative. For example, t = 0.3235D² − 0.15 meets all five printed diameter and time intervals, but requires a negative intercept. These are sensitivity estimates. The paper gives no joint uncertainty model. Both tables list 18.83 min at the common geometry.

In [Wietsma et al., Results table](https://api.mountainscholar.org/server/api/core/bitstreams/1693a7a8-18df-476f-8055-9bddbac133c6/content#page=7), the standpipe and sand column have equal area. For a fixed outlet reference, [RC then equals L/K](CellsProofs/Tissue/TubeReadout.lean#L85). The two mean conductivities, 16.1 and 12.9 cm/min, imply **74.5 s** by steady flow and **93.0 s** by falling head. These are reciprocals scaled from group means for a 20 cm packed column. The table gives no spread or pairing of individual runs. Whether a second smooth capillary with independent R and C predicts its own decay [remains open](WET_LAB_EVIDENCE.md#pair-tube-pressure-decay).

<a id="fr67-counterflow"></a>

## 29 December 2026 · Equal liquid flows can still transfer tracer

[Burgmann et al., Figs. 11–12](https://doi.org/10.1007/s00348-009-0681-y) observed a near-wall phase lead in oscillatory flow. [Poelma et al., Fig. 6](https://doi.org/10.1007/s00348-009-0781-8) measured opposite axial directions near the walls and center at phase 0.76. A single [instantaneous parabola](CellsProofs/Tissue/TubeTransport.lean#L287) cannot produce those signs. Neither observation measures the integrated flow in each layer or its tracer load.

For separate, prescribed liquid volumes u and v moving in opposite directions, old concentrations a and b give a signed tracer transfer ua − vb. With one concentration at each end this equals upwind transport of u − v plus symmetric exchange of min(u,v). [The proof](CellsProofs/Tissue/TubeTransport.lean#L295) also shows why net flow alone cannot decide whether a donor has enough stock.

The [development check](checks/tube_network.py#L1047) starts with two mixed 8 pL chambers and a half-volume withdrawal limit. At a = 1 and b = 4 amol/pL, sending 4 pL forward and 2 pL back moves **+2 pL and −4 amol**. Sending 4 pL each way moves **0 pL and −12 amol**. Increasing both 4 pL packets by one binary64 step leaves the net volume at zero but requires refusal even with no tracer present.

All 36 accepted and 12 refused cases agreed with the gross withdrawals. The earlier 804 cases were unchanged. This tests the transport arithmetic on prescribed flows. This development run preceded the [FR-67 v1 replay](#fr67-host). [Inputs and commands](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage)

<a id="d585-gap"></a>

## 29 December 2026 · The CPU now distinguishes both sides of the contact threshold

[On D585](https://github.com/Eidosoma/Cells/commit/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8), orders 40/12 and 80/24 both refused the negative offer that [D583](#d583-gap) admitted at order 40/12. The cubes are 0.5 µm wide, with a 0.025 µm gap. The [same reader](https://github.com/Eidosoma/Cells/blob/c10d14f3c073d74d645d4a816aa35d7515e09803/lean/checks/periodic_gap.py) perturbs the reference background of 0.03730536745679149 µM by ±7.31 × 10⁻⁹ µM.

| CPU check | D583 | D585 |
| --- | ---: | ---: |
| Short-lag coefficients | 32/66 | 66/66 |
| Offer decisions and positive values | 1/4 | 4/4 |
| Checkpoint compatibility | 5/21 | 21/21 |

On the positive side, the two orders returned 7.310111 and 7.310000 × 10⁻⁹ µM respectively. The largest relative coefficient error was 6.14 × 10⁻¹¹ at order 40/12 and lag zero, below the 10⁻¹⁰ limit. For the other settings the largest error was 1.36 × 10⁻¹³ against a 10⁻¹² limit. Two time integration rules shared the spatial reference. Their agreement to 1.39 × 10⁻¹⁴ relatively is a cross-check, with no certified integration error bound.

With unchanged precision, all three policies reproduced the next step and exported state byte for byte. Explicit changes preserved imported numerical state. Subsequent arithmetic can differ. Rejected packets left the destination unchanged. Nine of the D583 cases required an option that version lacked.

All [538 earlier contact cases](#d580-contact) also passed. The two-word calculation covered both neighboring decisions in 51/51 settings. Keeping only the leading words preserved both signs in 48/51. These results apply to the CPU path. [Replay commands and limits](docs/CPU_REPLAYS.md#replaying-the-d585-checks)

<a id="d583-divided-potential"></a>

## 29 December 2026 · A correct chemical potential and slope can hide the wrong curvature

On [D583](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6), the [compiled CPU check](https://github.com/Eidosoma/Cells/blob/9817865dc032c979aa77c5d31b605292b85bee56/lean/checks/divided_potential.py) matched all 13 ideal chemical potentials and all 13 starting-amount derivatives in both modes. The [curvature](CellsProofs/Chemistry/DividedPotential.lean#L108) matched in **5 of 10** scored cases across all four mode combinations.

At n = 2⁻¹⁰⁰⁰ fmol and d = 1.5 × 2¹⁰²³ fmol, the second derivative is −RT/[n(n+d)] ≈ −2.0484 × 10⁻⁷ pJ/fmol³. All four modes gave zero. At n = 1 fmol and d = 5 × 10³⁰⁷ fmol, two forward differentiations gave NaN and the other three combinations gave zero. The reference is −5.1550 × 10⁻³⁰⁸ pJ/fmol³. Three further curvatures round below the normal binary64 range and were left unscored.

These are direct calls to the operator’s `divided_potential` with `subnormal_safe=True`. No trajectory was run. [Worked example](docs/EXAMPLES.md#potential-scaling) · [Replay and tolerances](docs/CPU_REPLAYS.md#d583-potential-replay)

<a id="binding-root-interval"></a>

## 28 December 2026 · An exact interval for the shared binding example

For [the positive neighbor tested on D583](#d583-joint), take one 1 mM binder, all log weights zero and targets (−1/16, −1/16, −7/8 + 2⁻⁵³) mM. Lean proves [existence and uniqueness](CellsProofs/Chemistry/BindingReleaseBounds.lean#L156) and places the first free concentration strictly between **16883787724368049 / 2¹⁰⁸** and **16883787724368051 / 2¹⁰⁸** mM. The proof uses [two interval refinements](docs/EXAMPLES.md#binding-release-bounds) without numerical root finding.

At this scale binary64 spacing is 2⁻¹⁰⁷ mM. The nearest value is 8441893862184025 / 2¹⁰⁷ mM, or 5.2027187764860886 × 10⁻¹⁷ mM. That agrees with the [scalar bisection](checks/binding_reference.py#L229). The existing [CPU result](claims/binding-shared-release.md#numerical-comparison) remains failed. The proof concerns the exact solution. The accepted NumPy free concentrations sum to about 28.29 times the remaining inventory. The [projected balance](docs/EXAMPLES.md#projected-binding-balance) rules that result out without bisection.

<a id="d583-binding"></a>

## 28 December 2026 · The choice of binding reference changes the computed answer

Five [CPU replays](docs/CPU_REPLAYS.md#replaying-the-d583-checks) ran on [D583](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) with [these readers](https://github.com/Eidosoma/Cells/tree/9006d5dff7b603703e0309f628012cfec15bcb52/lean/checks). All five returned discrepancies. Repeating the runs gave byte-identical JSON. These are binary64 diagnostics. The [proofs](CellsProofs/Chemistry/BindingReference.lean) concern real arithmetic.

Reversing two forms and changing their relative weights from `[1, K/x]` to `[1, x/K]` adds the total binder concentration to the held H target. The fractions describe the same physical forms in reverse order. The residual, covariance and positive free root are unchanged. The potential shifts by a constant, so exact descent decisions agree. This identity does not require the implementation's stopping scale to be invariant.

[Eleven signed balances](checks/binding_reference.py) used a fixed binder order and the direct Newton path in both representations. All translated totals were exactly representable. A row needs the correct existence verdict and, when positive, the correct root.

| Representation | NumPy | Compiled CPU JAX |
| --- | ---: | ---: |
| Signed target | 5/11 | 6/11 |
| Shifted target | 7/11 | 7/11 |

Only **5/11** passed both ways on both backends. These signed cases bypass tissue initialization.

The positive S1 and S5 controls kept the original target or used 10⁻¹² mM, one or ten molecule equivalents, with fixed charge adjusted when the target changed. All eight passed the tissue read. All eight smaller targets in the range 2⁻⁵⁴ to 3 × 2⁻⁵³ mM failed at parsing. These trace targets represent less than 2 × 10⁻⁷ of a molecule each. Direct Newton passed 16/32 backend cases and the separate one-buffer solver passed 16/16. Starting at twice the independent free root in the trace cases, NumPy accepted only 2/80 downhill trials and rejected only 2/8 uphill controls. The [D582 last-iterate test](#d582-release) starts at a different point.

<a id="d583-joint"></a>

## 28 December 2026 · Three ligands share one release budget

With one 1 mM binder, a molecule can release at most one ligand. In the [three-ligand test](checks/binding_reference.py) all held totals Hᵢ are negative. The [exact criterion](CellsProofs/Chemistry/BindingDirections.lean) reduces to positive room M = 1 + Σ Hᵢ in mM. With all log weights zero, free concentrations xᵢ and base-form concentration C satisfy C + Σ xᵢ = M. We checked strict positivity against seven rational directions, then checked the solver's verdict and any valid positive root independently.

| CPU backend | Correct positive-margin test | Correct solver verdict | All checks |
| --- | ---: | ---: | ---: |
| NumPy | 8/11 | 9/11 | 6/11 |
| Compiled JAX | 9/11 | 8/11 | 8/11 |

For H₁ = H₂ = −3/8 mM and H₃ one binary64 step above −1/4 mM, the minimum margin is 2⁻⁵⁵/3 mM. Both backends returned zero and refused. Positive rescaling of each direction preserves the strict test in reals. Supplying integer directions gave 18/22 correct positivity decisions on D583. Rescaling need not preserve the reported minimum.

A correct sign can still accompany an inaccurate root. For H₁ = H₂ = −1/16 mM and H₃ one step above −7/8 mM, NumPy accepted x₁ ≈ 1.5164 × 10⁻¹⁵ mM. The independent solution gives 5.2027 × 10⁻¹⁷ mM. The returned x₁ alone exceeds the available 2⁻⁵³ mM. These are synthetic direct-kernel tests.

<a id="d583-curvature"></a>

## 28 December 2026 · Differentiating a squared flux at reversal

For J = s(exp F − exp R), the [directional second derivative of J²](CellsProofs/Chemistry/FluxCurvature.lean) at F = R is 2(s exp F)²(dF − dR)². It can be nonzero even though J and the first derivative of J² vanish.

The [compiled CPU JAX check](checks/flux_curvature.py) compared Hessians of J and J² across two input conventions and four compositions of forward and reverse differentiation. **16/24** cases passed. All eight balanced cases missed on J². At unit balance the substrate diagonal gave 0 instead of 2. The largest absolute error was 72 for J² and about 2.22 × 10⁻¹⁶ for J. The [first-order equilibrium test](claims/ideal-flux-sensitivity.md) remains a separate comparison.

Adding t to both logs multiplies J by exp(t). Only **3/9** cases recovered J as both forward derivatives at t = 0. With F = 0, R = 2⁻⁵⁵ and s = 3, both gave zero instead of about −8.33 × 10⁻¹⁷. Reverse contractions are recorded separately because their component derivatives may already have rounded before cancellation.

<a id="d583-gap"></a>

## 28 December 2026 · A small gap can change a periodic contact offer

The [CPU reader](checks/periodic_gap.py) tested 11 separations at two lags for each of three cube and quadrature settings. **32/66** coefficients and **1/4** near-zero offers passed. Two time integration rules using a shared spatial reference differed by at most 1.39 × 10⁻¹⁴ relatively. Their agreement is a diagnostic, with no certified quadrature error bound.

Two 0.5 µm cubes with centers 0.525 µm apart give a reference background threshold of 0.03730536745679149 µM. The order 40/12 calculation returned +7.309 × 10⁻⁹ µM when the reference offer was −7.31 × 10⁻⁹ µM and required refusal. At +7.31 × 10⁻⁹ µM it returned +2.193 × 10⁻⁸ µM. The lag-zero peer coefficient differed by about 1.34 × 10⁻⁶ relatively.

Only **5/21** checkpoint compatibility tests passed. D583 lacks the precision field and nine tests require a precision-change option unavailable there. For overrides, the stored identity could still reflect the original specification. Continuing the default precision case reproduced the next step and state byte for byte. The failures include unsupported operations and metadata checks. They give no count of damaged trajectories. The [previous cube comparison](claims/periodic-cube-response.md) covers other separations. No GPU was tested.

<a id="d582-ring"></a>

## 28 December 2026 · A closed ring can still consume fuel

The [cooperative ring replay](docs/CPU_REPLAYS.md#replaying-the-d582-checks) used the CPU reference on [D582](https://github.com/Eidosoma/Cells/commit/0815fdf1be98d3fd8181507137f39f4a3a282dde). The same engine source shipped in D580. Each of five shafts has 34 sites in the fixture. Of the 100,800 directed rate evaluations across all 630 site triples, two conformations and two directions, 17,540 were disabled. The remaining **41,630 reversible pairs** all satisfied local detailed balance within 8.89 × 10⁻¹⁶ in log units. The comparison uses the accepted forward rate and the reverse rate at the resulting state.

Starting with 10 vacancies, 14 unbound subunits and 10 bound subunits, both sequences ended with those same counts. Each consumed one local ligand and one water, returning one free product, one phosphate and one proton. The [inventory identity](CellsProofs/Transport/CooperativeRing.lean) allows this conversion even when every site count returns.

| Channels on shaft 0 | Cooperative heat / kBT | Total heat / kBT |
| --- | ---: | ---: |
| 2, 4 · Bind, hydrolyze and keep the subunit | 0 | 2.3711330991736927 |
| 2, 6, 0 · Bind, hydrolyze, release and reattach | 0 | 2.371133099173692 |

All 40 channels fired. A rejected offer on each of the 15 channels that use thinning advanced the proposal ordinal and refreshed its threshold while preserving the physical state. Across 195 offers the maximum heat error was about 6.66 × 10⁻¹⁵ kBT. The separate boundary controls covered fractional copies, depletion, zero acceptance and exceeded support limits on every shaft.

The [reader](checks/cooperative_ring.py) evaluates endpoint energies at 60 decimal digits from the stored tables, including an offset of 2⁴⁰. Its absolute tolerance is 2 × 10⁻¹² in log units or heat divided by kBT. Direct subtraction of rounded absolute potentials missed 41,545 edges. Using raw proposal rates missed 29,740. Taking the reverse proposal at the old state missed all 41,630. These are CPU event checks. They leave GPU execution, random waiting-time statistics and measurements of single-event heat open.

<a id="d582-ring-observations"></a>

**What do the experiments resolve?** The [optical records](checks/data/cooperative_ring.json) distinguish motor-local CheY from the number of FliM subunits. [Fukuoka](https://doi.org/10.1126/scisignal.2004963) and [Tao](https://doi.org/10.1128/mbio.00189-23) observed CheY at clockwise motors. Tao’s high-bias estimate of about 45 molecules is 11 above the example capacity under a one-reporter-per-site reading. Capacity is configurable. In separate locked groups, the ratio of average counterclockwise to clockwise FliM signal was 43.7/34 ≈ 1.285 in [Lele](https://doi.org/10.1073/pnas.1212327109) and 58/45 ≈ 1.289 in Tao. These within-study ratios cancel a common fluorescence scale. Neither experiment supplies paired single-event inventories and heat. Tao’s two panels count as one laboratory.

<a id="d582-release"></a>

## 28 December 2026 · The sign of the release margin depends on summation order in float64

The [D582 replay](docs/CPU_REPLAYS.md#replaying-the-d582-checks) preserved the [five earlier errors](#binding-equilibrium-feasibility). The default report was byte-identical before and after adding the permutation test. The 80 registered states, 236 nonempty projections and four planted cases still passed. At H = −1.7 mM the stored inputs H, 0.5, 0.6, 0.6 sum exactly to zero. Both CPU paths admitted this ordering. NumPy refused the order 0.6, 0.5, 0.6 and compiled CPU JAX refused 0.6, 0.6, 0.5. The tissue parser refuses nonpositive initial H. The examples use the direct kernel.

The [permutation check](checks/binding_feasibility.py) holds the one-column shape fixed. It uses two ordinary controls and three boundary cases at the original H and its two adjacent binary64 values. All distinct permutations give 108 trials per backend in 11 groups. Each float is expressed in integer ticks of a common binary unit and checked against an exact rational sum.

| CPU backend | False admits | False refusals | Groups with order-dependent verdicts |
| --- | ---: | ---: | ---: |
| NumPy | 10 | 11 | 3 |
| Compiled JAX | 2 | 14 | 2 |

**Free concentration near the floor**

Write B for the combined binder total, M = H + B, K for the release form’s standard weight in mM and x for free H in mM. For identical copies M = x + Bx/(x + K). At H ≤ 0 and M > 0, [Lean bounds x](CellsProofs/Chemistry/BindingFeasibility.lean#L399) between KM/(K+B) and KM/(K−H). The reference checks the positive quadratic root against both bounds at 70 decimal digits.

One step toward positive H from each boundary gave three small roots between 8.76 × 10⁻²³ and 1.86 × 10⁻²² mM. Across the 45 accepted trials at these inputs, reported free H was **about 11–42 times** the root. The residual tolerance scales with bulk amounts and can pass at this precision. This is a concentration diagnostic. The failed claim counts the feasibility disagreements once, preserving the previous comparison and its scope.

<a id="d580-contact"></a>

## 28 December 2026 · Six positive offers recovered after a half-period move

The [D580 CPU replay](docs/CPU_REPLAYS.md#replaying-the-d580-checks) passed **534/534** decisions and series at the default `double_double` precision. The tested engine is [b06072555](https://github.com/Eidosoma/Cells/commit/b0607255524db8cc1eebab439e24ccd5964debba). Its engine source is unchanged at D581.

| Moving contact | Correct decisions | Pairs agreeing across a periodic boundary |
| --- | ---: | ---: |
| [D576](#d576-moving-offers) | 72/96 | 48/48 |
| [D577](#d577-contact) | 90/96 | 48/48 |
| D580 | 96/96 | 48/48 |

All six corrections concern the [same 20 ms history](#d577-contact) at two placements and three resolutions. After a move of ½ µm, the independent integral leaves about **+7.98975 × 10⁻¹⁹ µM**. The CPU now returns +7.42748, +7.98975 and +7.98975 in units of 10⁻¹⁹ µM at 40/12, 80/24 and 160/48 nodes. Agreement across the boundary alone missed the old errors. The other 438 checks covered 414 stationary cases, 18 peer signs and six peer-order series.

**How close to the cutoff?** The [two-cutoff theorem](CellsProofs/Tissue/PeriodicQuadrature.lean#L209) checks whether the total absolute error bound B keeps the true debit in [L, H). For computed debit E, the required margins are E − L ≥ B and H − E > B. The lower cutoff may equal the debit because a zero offer is refused. The upper cutoff must leave a positive offer. The [interval calculation](checks/periodic_quadrature.py) adds the integration bound, a termwise bound on storage of the width and two weights, and the evaluation bound. It reads both words in every column.

All **51/51** budgets covered both adjacent decisions. The smallest clearance after deducting B was 2.93 × 10⁻¹⁹ µM for a stationary cube at 22 ms and 160/48 nodes. The largest storage bound was 4.7983 × 10⁻³² µM. Recomputing on the same panels with only leading table words preserved both signs in 48/51 cases. The 51 rows reuse 17 histories at three resolutions. The diagnostic executes the positive neighbor and bounds both signs. The decision replay above executes both neighbors. Lean proves the implication from the bounds. The numerical enclosures are computed separately.

**Which panel was exercised?** The 7/8 µm cube in the unit box uses the wide-cube rule. A separate two-body test uses ¼ µm cubes in a 1 × 1.25 × 1.5 µm box and exercises the quartic inner panel. All four configurations passed. Across 40 offers the maximum absolute difference from the independent calculation was 4.28 × 10⁻¹² µM, rounded to three significant figures. Translations gave identical values, restarted trajectories matched, and all four planted changes to the uniform mode were detected. These comparisons cover the default CPU path. GPU, `auto` and `fp64` require their own checks.

<a id="d580-flux"></a>

## 28 December 2026 · Sensitivity at zero net flux

The [D580 replay](docs/CPU_REPLAYS.md#replaying-the-d580-checks) recovered the [equilibrium derivative](claims/ideal-flux-sensitivity.md) in both standalone functions. For a = 2, b = 1, δ = log 2 and s = 3, the net rate s(a − b exp δ) is zero. In both forward and reverse CPU JAX differentiation, the gradient in (a, b, δ, s) was **(3, −6, −6, 0)**. In log activities the gradient was **(6, −6, −6, 0)**. Both helpers had returned zero vectors on [D577](#d577-flux).

All **9/9** unit-scale slopes and **36/36** four-input cases passed. Across 144 components, the maximum absolute error against the analytic derivative was below 7 × 10⁻¹⁷ in either differentiation mode and below 5.83 × 10⁻¹¹ for centered differences. The [coupled network](#d577-relaxation) passed 8/8 cases with all 512 derivative entries within 5.56 × 10⁻¹⁷ of the rational calculation. The network, half-step derivative (3/3), scale (6/6) and heat selection (2/2) outputs matched D577 byte for byte. The heat cases check the choice of formula. They give no new accuracy bound for integration.

<a id="d577-relaxation"></a>

## 28 December 2026 · How many relaxation rates can a reaction produce?

At equilibrium, both reactions can turn over while their net rates are zero. What changes after a small perturbation? In a 1 pL cell, let **2A ⇌ B** and **B + C ⇌ D** share B. Start with 2, 4, 0.5 and 2 fmol respectively, use a 1 mM standard concentration, zero standard potentials and forward coefficients of 0.5 s⁻¹. Each enabled reaction has equal forward and reverse rates.

| Enabled reactions | One-way rates (fmol/s) | Positive relaxation rates (s⁻¹) | Scaled bound at ⅛ s |
| --- | --- | --- | ---: |
| Both | 2, 1 | (29 ± √57)/8 ≈ 2.68127 and 4.56873 | 0.75 |
| 2A ⇌ B | 2, 0 | 4.5 | 0.5625 |
| B + C ⇌ D | 0, 1 | 2.75 | 0.34375 |
| Neither | 0, 0 | None | 0 |

The [D577 CPU check](docs/CPU_REPLAYS.md#coupled-reactions-at-equilibrium) passed **8/8** rows, four settings in each mode of compiled JAX differentiation. A + 2B + 2D and C + D stayed conserved within tolerance. All 512 derivative entries agreed with both the dense calculation and a rational reconstruction to within 5.56 × 10⁻¹⁷. The maximum centered difference error was below 9.71 × 10⁻¹². A preliminary reader confused the three stages with the two directions. The [corrected reader](checks/ideal_reaction_limits.py) checks both directions at every stage. The [standalone gradient failures on this revision](#d577-flux) were resolved on [D580](#d580-flux).

**Why the bound applies.** With fixed volume and positive equilibrium amounts n, write a small change as δn = n v componentwise. Let ν contain product minus reactant counts by reaction and j the one-way equilibrium rates. The linearized equation is dv/dt = −Lv with L = diag(n)⁻¹ νᵀ diag(j) ν. The [proof](CellsProofs/Chemistry/ReactionRelaxation.lean) differentiates the ideal three-stage step and bounds every perturbation, including mixtures of decaying and conserved directions.

Write M(v) = Σ nᵢvᵢ² and P(v) = Σ jᵣ(νᵣ·v)². For h > 0 with the scaled bound at most one, M drops by at least h[P(v) + P(y) + 4P(z)]/6, where y and z are the intermediate perturbations. It drops strictly when an active reaction's log activity ratio changes to first order. Otherwise the perturbation stays fixed.

The scaled bound is h times the smaller of the trace and maximum row estimates. The ideal operator checks gross consumption separately at each stage. The smallest eigenvalue of the loss matrix after subtracting the lower bound was about −4.32 × 10⁻¹⁷, within the 2 × 10⁻¹³ tolerance. All 60 principal minors across the four settings were nonnegative in exact arithmetic.

**What a trace can show.** If the enabled reactions change species in fixed proportions to one another, all nonzero relaxation rates equal the trace of L. [Four equally spaced readings](docs/EXAMPLES.md#four-relaxation-readings) can rule out that case for a fixed linear measurement plus a constant baseline. Passing the test can also mean a second mode is invisible.

Two teams observed fast and slow components after a temperature jump. [Ciatto et al., Fig. 4B](https://doi.org/10.1016/S0006-3495%2899%2977105-5) report 0.41 and 4.2 ms for proflavine with double-stranded poly(A). A 55° polarizer gave 0.38 and 4.6 ms. [Thomas et al., Fig. 3 and Table II](https://doi.org/10.1021/ic50204a045) report roughly 0.2 and 3 ms for nickel(II) with 3′-AMP across their series. These are [reported time scales](checks/data/reaction_relaxation.json) in different systems. Neither supplies the four readings with a uniform error bound, a verified linear observation model and independent microscopic rates needed to test all the predictions. We leave the absolute times and mechanism open.

<a id="d577-contact"></a>

## 28 December 2026 · Which part of a moving contact changes the sign?

The [D577 CPU replay](docs/CPU_REPLAYS.md#replaying-the-d577-checks) matched **90 of 96 moving decisions**, up from [72 on D576](#d576-moving-offers). All 48 translated pairs agreed. The six errors were refusals of the same positive offer after a half-period move at 20 ms, at three resolutions and two placements. All 48 wider controls passed. The stationary checks passed 18/18, 240/240 and 156/156, as did 18 peer signs and six ordering series.

**Reproduce the cutoff.** Use a 1 µm periodic box, a cube of side 7/8 µm, diffusivity 1 µm²/s, `focal_matched` and `k_max = 0`. Set the background to `0x1.0edcf7c397cfbp-1` µM. Withdraw 1/8 − 8 × 2⁻⁵⁶ zmol, then 1/4 zmol, with no extra peer uptake. Before the third offer move from 0 to ½ µm or from ⅞ to ⅜ µm. The available concentration before subtracting the short-lag debit is 29113400949467104 × 2⁻⁵⁶ µM. The bounded integral leaves **+7.98975 × 10⁻¹⁹ µM** to the precision shown.

The [calculation](checks/periodic_quadrature.py) compares the integral I, the Gauss sum Q with real nodes and weights on the CPU's panel boundaries, the real sum S on the stored binary64 table, and the exact sum E of the two CPU debit words. Positive errors increase the debit and reduce the offer. All entries below are in **10⁻¹⁸ µM**, rounded for display.

| Inner/outer nodes | Integration Q − I | Storage S − Q | Evaluation E − S | Cutoff − E |
| --- | ---: | ---: | ---: | ---: |
| 40/12 | +1.020537 | +1.595172 | −5.76 × 10⁻¹¹ | −1.816734 |
| 80/24 | −1.44 × 10⁻⁷ | +4.134844 | −2.78 × 10⁻¹⁰ | −3.335869 |
| 160/48 | [1.70, 4.30] × 10⁻¹⁵ | +1.586719 | −1.53 × 10⁻¹⁰ | −0.787744 |

At 40/12, either the integration error or the storage error alone exceeds the margin. At both finer resolutions the real rule preserves the sign and the stored table reverses it. All 96 decisions agree with exact subtraction using both CPU words. Discarding the low word changes 12 decisions.

**How far the diagnosis extends.** One positive cutoff from each of 13 stationary and four moving histories gives 51 rows across the three resolutions. These reuse the decisions above. All 6,188 node triples, counting repeats, matched their independently rounded widths and two weights. The largest absolute evaluation error was below 5.11 × 10⁻²⁸ µM. For a hypothetical table storing each column as a high word plus a rounded residual, the two adjacent signs agreed in 16/17, 17/17 and 17/17 histories. Adding one node on the panel ending at 0.3 gave 17/17 at the coarsest setting with panel counts 6, 18, 17, 12. Splitting only weights there introduced a new miss at 14 ms. Matching two signs does not establish accuracy throughout the integral enclosure.

[Lean bounds](CellsProofs/Tissue/PeriodicQuadrature.lean) separate changes in width and weight from the panel integration error. The panel bound assumes nonnegative weights of the correct total and exactness for a reference function. The [Gaussian proof](CellsProofs/Tissue/GaussianGap.lean) expresses each image by a second difference, encloses the excess moment between successive sums and bounds its tail. The [driver](checks/periodic_quadrature.py) brackets Legendre roots, checks polynomial moments and uses outward rounding. It supplies the numerical intervals assumed by `half_coarse` and `half_fine`. The proofs do not certify the Python implementation. The [CPU comparison](claims/periodic-cube-response.md) failed on D577 and passed on [D580](#d580-contact). GPU behavior is untested here.

<a id="d577-flux"></a>

## 28 December 2026 · Four slopes at zero net reaction rate

The [D577 reaction checks](docs/CPU_REPLAYS.md#replaying-the-d577-checks) again matched 7/9 [unit-scale slopes](#d512-flux). The expanded check matched **28 of 36** rows across four equilibria and their neighbors. Both standalone functions returned an all-zero gradient at all four equilibria in both modes of compiled CPU JAX differentiation. The passive operator matched all 12 rows. All 24 rows away from equilibrium passed across the three paths.

For positive activities a and b, reverse bias δ in RT units and scale s in fmol/s, the rate is s(a − b exp δ). At a = 2, b = 1, δ = log 2 and s = 3 the two input conventions give different slopes.

| Path | Inputs in order | Expected gradient | Observed at equilibrium |
| --- | --- | --- | --- |
| Dense helper | a, b, δ, s | (3, −6, −6, 0) | (0, 0, 0, 0) |
| Entry helper | log a, log b, δ, s | (6, −6, −6, 0) | (0, 0, 0, 0) |
| Passive operator | log a, log b, δ, s | (6, −6, −6, 0) | (6, −6, −6, 0) |

[Lean](CellsProofs/Chemistry/IdealFluxDerivative.lean) proves that the signed expression and both active branches equal s(exp F − exp R) for forward and reverse logs F and R. At equality the differential is s exp F (dF − dR). In the standalone expression the magnitude and the sign both vanish. Applying the product rule to the factors with any finite assigned tangents gives zero. The combined function is smooth.

The [driver](checks/ideal_reaction_limits.py) checks each derivative within 10⁻¹³. All rates, affinities and zero cross-row derivatives passed. All 144 centered differences at step 2⁻¹⁷ matched within 5.83 × 10⁻¹¹. The half-step extent derivative (3/3), extreme scales (6/6) and heat selection (2/2) passed separately. The selected heat was 8.14% of the independently integrated heat in that coarse step. The selection check concerns the formula and sign. The [standalone derivative comparison](claims/ideal-flux-sensitivity.md) failed on D577 and passed on [D580](#d580-flux).

<a id="d576-moving-offers"></a>

## 28 December 2026 · Moving a contact across the periodic boundary

The [D576 CPU replay](docs/CPU_REPLAYS.md#replaying-the-d576-checks) matched **72 of 96 decisions** against independent bounds on the concentration offered to one moving cube. Each history had a twin translated across the periodic boundary. All 48 pairs agreed on the returned value or the printed minimum on refusal. In 12 pairs both placements gave the wrong decision.

| Background | Decisions | Positive offers refused | Nonpositive offers accepted |
| --- | ---: | ---: | ---: |
| Two closest cutoffs | 24/48 | 22 | 2 |
| Controls shifted outward by 2⁻²⁰ µM | 48/48 | 0 | 0 |

These cases target the sign boundary. We used 16 and 20 ms, displacements of ¼ and ½ µm along one axis, and 40/12, 80/24 and 160/48 quadrature nodes. The [stationary comparisons](#d575-contact) repeated at 16/18, 122/240 and 117/156. All 18 peer-only decisions and six ordering series passed. The checks require a finite nonpositive minimum on refusal. A planted one-bit change in a returned positive concentration broke agreement, and nonfinite minima failed the check.

**Reproduce the false acceptance.** In a periodic box of side 1 µm, use a cube of side 7/8 µm, diffusivity 1 µm²/s, matched peers and only the mean for the older history. At 20 ms and 80/24 nodes set the background to `0x1.1097d8cf23613p-1` µM. One tick is 2⁻⁵⁶ zmol. Withdraw 1/8 zmol less eight ticks locally, then 1/4 zmol. Add three peer ticks to the first total only. Before the third offer move from 0 to ¼ µm, or from ⅞ to ⅛ µm. The CPU returned +1.249 × 10⁻¹⁶ µM. The bounded offer lies between −3.674 and −3.673 × 10⁻¹⁸ µM. With two peer ticks it is positive, about +1.020 × 10⁻¹⁷ µM.

**What the proof establishes.** Only the previous interval follows the old center. [Lean](CellsProofs/Tissue/PeriodicMotion.lean) bounds the magnitude of the omitted signed modes by the stationary tail. At early times the [one-axis proof](CellsProofs/Tissue/PeriodicOverlap.lean) reduces the unit-period overlap to 3/4 plus the overlap of two gaps of width 1/8 and computes the Gaussian tail moment. The numerical calculation supplies two enclosures of each debit. Given the 20 ms quarter-period enclosure, Lean proves both decisions above and rules out a single debit on the four-tick binary64 grid that would preserve them under exact subtraction.

Only the 16 ms quarter-period case admits one such word among the four step and displacement combinations. At 32, 64 and 128 subdivisions the [independent image calculation](checks/periodic_images.cpp) placed all four split debits inside both enclosures. Subtracting the high word first and comparing the low word last gave all 16 signs at each of those resolutions. At 16 subdivisions none of the four estimates lay in both enclosures. This is a convergence check. The [engine comparison](claims/periodic-cube-response.md) remains failed on CPU. No GPU result follows.

<a id="tube-remainders"></a>

## 28 December 2026 · What remains after a tube withdrawal?

The [development host](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage) matched **96 of 192** reserve and settlement cases. All inputs remained unchanged. The reaction and partition paths share the settlement code. With stock x, withdrawal cap one and t = x/2⁵⁴, the driver tests the following totals before applying a credit of zero or t from another pool.

| Gross withdrawal | Required outcome | Observed |
| --- | --- | --- |
| x − 2t | Keep 2t plus the credit | 48/48 correct |
| x − t | Keep t plus the credit | 48/48 lost t |
| x | Keep the credit | 48/48 correct |
| x + t | Refuse even if the credit would cover t | 48/48 accepted |

The last three totals round to x. Use packets x/2 and x/2 − t plus zero, t or 2t. For the first row use x/2 − 2t as the second packet and zero as the third. Each packet is exact at a step of 1/8 s. The two stocks are 1 and 2⁻¹⁰²⁰ amol, so the smaller tick is the least positive binary64 number. Each row covers all six orders, two stocks, two credit choices and both paths.

[Lean](CellsProofs/Tissue/TubeTransport.lean#L216) gives an exact comparison and settlement rule. With a common positive denominator d for all inputs, compare the step numerator times the sum of outgoing rate numerators with the cap numerator times the old stock numerator. Keep the unrounded numerator through settlement, then divide by d². The earlier single-product and permutation checks repeated at 46/48 and 71/96. See the later [gross withdrawal check](#fr67-host) for the v1 result.

<a id="d575-replay"></a>

## 27 December 2026 · Which CPU discrepancies did D575 resolve?

Of the 43 [CPU checks](docs/CPU_REPLAYS.md#replaying-the-d575-checks) on the [published D575 engine](https://github.com/Eidosoma/Cells/tree/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61), 40 passed. The three failures concern offers close to zero. These comparisons cover only CPU execution.

<a id="d575-contact"></a>

### How accurate must the contact debit be?

D575 preserved the exported mean in **24/24 signed returns**, including the 12 that failed on D571. All 208 earlier inventory and meter rows passed. All 96 unforced diffusion intervals preserved the mean, including both kinds of restart. The 18 peer-only sign checks and six ordered series also passed.

For the stationary cube, the engine agreed with exact subtraction of its own inputs on every row below. The separate [integral bounds](#d574-adjacent-offers) test the debit used in those subtractions.

| Sign comparison | D574 vs integral | D575 vs integral | D575 vs stored inputs |
| --- | ---: | ---: | ---: |
| Six original histories, three orders | 14/18 | 16/18 | 18/18 |
| 20 ms sweep | 117/240 | 122/240 | 240/240 |
| 12–24 ms neighboring offers and controls | 117/156 | 117/156 | 156/156 |

All 78 wider controls passed. Among the 78 deliberately selected neighbors, the engine accepted 10 nonpositive offers and refused 29 positive ones. One tick is 2⁻⁵⁶ zmol. At 16 ms with seven peer ticks and 80/24 nodes the engine returned +1.39 × 10⁻¹⁷ µM where the integral gives about −4.46 × 10⁻¹⁸ µM. The [engine check](claims/periodic-cube-response.md) still fails.

Only **14 and 20 ms** admit one binary64 debit that gives both neighboring decisions. At both step lengths all three quadrature orders missed one neighbor. At the other 11 step lengths even a correctly rounded single word cannot preserve both decisions. The [separate two-word comparison](#d574-adjacent-offers) resolved the neighbors at all 13 step lengths.

<a id="d575-sensor"></a>

### Does the second half see the full dose?

[The earlier transfer gap](#d571-supply-read) closed. At the smallest normal binary64 scale with multiplier 2, the same first-half state gave availability 0.599999999999999 in NumPy and 0.5999999999999991 in compiled CPU JAX. The values differ by one binary64 step. Each equals its own preloaded control.

With the dose supplied during the first half, the change in potassium matched that of a preloaded cell in all eight comparisons. At multiplier 2 and the smallest scale the two paths each gave −1.0393522 × 10⁻⁵ fmol for both cells. All 36 checks of source extent, midpoint dose and response passed, including the three positive extents that compiled CPU JAX had reduced to zero on D569.

The [collective sensor](claims/collective-team-score.md) reads the binary64 quotient of amount and volume. All 34 amount probes matched that contract, with 28 accepted steps and six permitted refusals. The 20 scheduled transfers agreed with the independent calculation at that quotient to within 2.85 × 10⁻¹⁶ relative. The [roundoff controls](claims/collective-team-roundoff.md) and [logarithm checks](claims/weighted-team-activity.md) also passed.

<a id="d575-switch"></a>

### Which switch checks catch a local error?

The coupled direction fixture uses off-diagonal log entries +¼ and −¼. The verifier rejects the previous +¼ and +½ pair only when the coupled redraw uses it. The [cycle check](claims/switch-cycle-balance.md) covered 112 ordinary cycles and 112 direction cycles. The verifier accepted residuals of ±10⁻¹⁰ and their nearest binary64 neighbors toward zero. It rejected both neighbors farther from zero. It also rejected a table whose pair sums were inside tolerance but whose loop residual exceeded it.

All [20 precision decisions](claims/switch-refresh.md) matched, up from 14 on D573. The 24 larger-ring checks included 12 expected refusals. All 128 unaltered jump paths conserved copies. The six group audit controls passed. The [site audit](claims/frozen-site-count.md) accepted seven unchanged controls and rejected all seven one-copy moves with fixed local concentrations. Group totals alone miss those moves.

<a id="d574-adjacent-offers"></a>

## 27 December 2026 · Can exact subtraction settle a near-zero offer?

**Only if the debit is accurate enough for that decision.** In the stationary unit cube the next offer is the available concentration minus the short-lag debit. Equality means refusal. At 11 of 13 timesteps, no single binary64 debit could preserve the two nearest decisions, even with exact subtraction.

The [D574 CPU check](https://github.com/Eidosoma/Cells/tree/dc9997be79be83daa9498752fe14c52b7769c393) uses the [stationary geometry](#d573-short-lag) with each integer step length from 12 to 24 ms. The [driver](checks/periodic_short_lag.py) sets the first withdrawal eight ticks below ⅛ zmol, where one tick is 2⁻⁵⁶ zmol. The second withdrawal is ¼ zmol. Adding zero through seven ticks to the first matched total realizes every tick of available concentration near the cutoff. The [independent integral](#d573-short-lag) determines the adjacent pair before the engine runs.

| Nodes | Near-zero signs correct | Accepted a nonpositive offer | Refused a positive offer | Controls at ±2⁻²⁰ µM |
| --- | ---: | ---: | ---: | ---: |
| 40 / 12 | 13/26 | 4 | 9 | 26/26 |
| 80 / 24 | 13/26 | 3 | 10 | 26/26 |
| 160 / 48 | 13/26 | 0 | 13 | 26/26 |

D574 matched exact subtraction of its own inputs in 150/156 cases. The table instead compares with the integral. The design deliberately concentrates cases around zero. These counts do not estimate the frequency of errors in ordinary runs.

**At 16 ms**, seven peer ticks leave approximately −4.46 × 10⁻¹⁸ µM and six leave +9.42 × 10⁻¹⁸ µM. D574 refused both at 80/24 nodes. Exact subtraction of the same rounded debit would accept both. The [proof](CellsProofs/Tissue/PeriodicOffer.lean) locates the required debit between adjacent tick cutoffs separated by one tick. Binary64 values here are four ticks apart. It also proves that retaining the separately rounded remainder of the independent estimate works at this step.

The [binary128 image calculation](checks/periodic_images.cpp) integrates the complement of the cube along each axis. At subdivisions 16, 32, 64 and 128, respectively 0, 13, 13 and 13 estimates fell inside both rational bounds. At the three finer resolutions, storing just one rounded value preserved both decisions at 2/13 timesteps. Keeping the remainder separately and comparing exactly gave 13/13. The coarsest rule gave 0/13 either way.

**Which subtraction works?** On this grid, first subtract the high debit word from the background. Then subtract the older local history, followed by the peer amount. Compare the result directly to the stored remainder. Equality still refuses. The [Lean argument](CellsProofs/Tissue/PeriodicOffer.lean#L305) uses a rounding map that preserves representable multiples of one and four ticks. The high word must be within 2³⁷ ticks of the cutoff. Correct decisions also require the two-word estimate to occupy the same tick interval as the true debit.

In the [standalone check](checks/periodic_short_lag.py), each of those three binary64 differences was exact on all 208 inputs. At 32, 64 and 128 subdivisions all 52 decisions per resolution agreed with the integral. At 16 only 39/52 agreed. All 13 misses were near zero. Removing the remainder from the 24 ms estimate at the finest resolution made the check fail. These results concern this input grid and the independent image estimate. The engine and GPU paths require their own replays.

<details>
<summary>Bounds, the 20 ms sweep and replay commands</summary>

The two splits use z = 1/(20m) and 1/(24m), with cutoffs 176 and 200 for a nominal step of m ms. Both use the binary64 timestep. The [time weight decreases with decay](CellsProofs/Tissue/PeriodicShortLag.lean), so evaluating the whole expression at each endpoint keeps both terms tied to the same decay constant. For this width the paired squared sinc weights sum to at most 2 per axis and 8 in three dimensions. Lean proves these bounds. The Gaussian image and Fourier representations are assumptions. The finite sums and their outward rounding are numerical calculations.

At 20 ms the separate `--margin` sweep keeps the original ⅛ − 2 ticks and tests 20 backgrounds with four peer amounts each. The first enclosure settled 58/80 signs. Its intersection with a tighter bound settled the remaining 22. Both higher-resolution checks agreed. For n downward background steps and k peer ticks the exact criterion is 8n + k ≤ 145, conditional on the reported bounds. All three engine orders refused positive offers at n = 18 and k = 0 or 1. D574 matched the integral in 117/240 cases and its stored inputs in 235/240. The [original six histories](#d573-short-lag) still matched the integral in 14/18 cases.

[CPU and independent commands](docs/CPU_REPLAYS.md#replaying-the-d574-checks) · [Claim and pinned inputs](claims/periodic-cube-response.md)

</details>

<a id="fr67-cycle"></a>

## 27 December 2026 · A tube can return its volume and lose tracer

A wall between two zero-pressure ports fills by 1 pL and drains by 1 pL. All volumes return. [The proof](CellsProofs/Tissue/TubeCycle.lean) shows zero net liquid flow on every edge when relative conductances stay fixed, storage returns at every node and the boundary conditions give no net drive. The [four-step check](checks/tube_network.py) also switches the left conductance share from ¾ to ¼. That moves ½ pL from left to right. Reversing the shares reverses the transfer.

The chamber starts at 8 pL with 8 amol of tracer. Clear liquid enters on filling. On draining, 31/36 amol reaches the ports with equal-area layers and 8/9 amol with complete mixing. The rest-volume drive supplies 1 fJ, split equally between liquid and wall dissipation. Changing conductance has no assigned energy cost. The [driver](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage) checks each step and the totals with both orientations of each edge.

**Predicting a third decay.** The `loads` section uses resistances of 0.5, 1 and 2 Pa·s/pL, one wall and a zero-pressure outlet. For step length h, let z be the final departure from equilibrium divided by the initial departure. Inverting the midpoint update gives τ = h(1 + z)/(2(1 − z)), even if the step crosses equilibrium. With unchanged compliance C and drag η, τ = C(R + η). The first two times therefore predict the third as 3τ₂ − 2τ₁.

The driver checks every volume against its exact prediction using the adjacent representable volumes. It maps those neighbors through the [monotone inverse](CellsProofs/Tissue/TubeCycle.lean#L219) using fractions and tests whether the predicted and observed intervals intersect. JSON endpoints round outward. It also keeps the original absolute screen of 2 × 10⁻¹⁴ s as a separate diagnostic. Subtracting two inferred times near z = 1 can exceed that screen through rounding of the observed volumes alone.

**A single withdrawal can challenge the reserve.** The binary64 value of 2.7 exceeds three times the binary64 value of 0.9 by 2⁻⁵³. Rounding the product or the ratio before comparing can hide this excess. The `products` section tests the two adjacent rates and the rounded product in both reaction and liquid paths. These FR-67 host comparisons await a published engine.

<a id="fr67-cycle-evidence"></a>

### Which parts have independent measurements?

**Why the pressure fraction works.** After a pulse, assume the excess pressure decays as a single exponential with time constant τ. Reaching 37% of the peak takes −ln(0.37) τ, regardless of the peak. The same factor applies to all three capillary lengths. If liquid escapes during filling, the injection alone overstates the volume stored. Dividing the injection by the elastic pressure rise then overestimates compliance by the escaped volume divided by that rise. [Both statements](CellsProofs/Tissue/TubeCycle.lean) are conditional. The pressure curves alone do not determine the escaped volume.

- [Beyer et al., Fig. 3](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/b0a8/4454122/6ce8789d706b/10.1177_1932296813516957-fig3.jpg) used water at 24.6 °C and capillaries of the same nominal bore. The 50 and 100 mm markers for a 63% pressure drop read about 1.9 and 3.8 s. At fixed compliance, wall drag and resistance per unit length, those two observations predict 7.6 s at 200 mm. The last marker reads about 7.7 s. A hypothetical ±0.2 s per marker allows ±1.2 s on the difference. Each curve is a median of three repeats. This retrospective check uses the [specified lengths](https://doi.org/10.1177/1932296813516957) and leaves the absolute resistance and wall drag unresolved.
- [Gong et al., Fig. 8](https://doi.org/10.1063/1.4762851) changed the number of parallel chambers at a common outlet. If identical branches share flow equally, total compliance scales with their count and local drag divides by it. The fitted 22 and 62 s for one and three pumps predict 122 s for six, compared with 121 s reported. The [simpler proportional comparison](#fr67-dynamic) assumes no local drag. The same observations underlie both calculations.
- [Kim et al., Table 2](https://doi.org/10.1039/B517054K) calibrated resistance under steady flow and used a different waveform to predict mean flow. The predictions differed from one-minute collections by +0.40%, +0.95% and −0.81%. Integrated flow gives a lower bound on dissipation in that resistor if the collected volume passed through it. The experiment did not measure heat.
- [Sherwood et al., Fig. 2](https://doi.org/10.3389/fbioe.2019.00276) obtained a compliance per unit length 2.83% lower from pressure fitting than from flow integration. The two estimates share the driven steps. The [free-decay comparison](#fr67-dynamic) still lacks a second independent measurement with separate calibration. At fixed positive compliance, nonnegative wall drag can only increase the inferred resistance τ/C.
- [Burgmann et al., Fig. 12](https://doi.org/10.1007/s00348-009-0681-y) found a near-wall lead of about 50° in oscillatory flow at Womersley number 5. The assumed instantaneous parabola makes both signals reverse together. [Alim et al., Fig. 2C and Fig. S2](https://doi.org/10.1073/pnas.1305049110) recovered reversal timing from living tube motion while underpredicting speed by roughly tenfold. Neither measured both layer discharges.

[Reported values and uncertainties](checks/data/tube_observations.json) · [Measurement arithmetic](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage)

<a id="d573-short-lag"></a>

## 27 December 2026 · Were the four refused offers positive?

**Yes, for the stationary contact and uniform older mode in this test.** On [D573](https://github.com/Eidosoma/Cells/tree/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) all four offers were positive by more than 1.96 × 10⁻¹⁵ µM in the independent calculation. The default CPU quadrature refused all four. This resolves a question the [order check](#d573-peer-order) alone cannot answer.

The [driver](checks/periodic_short_lag.py) uses one stationary body, explicit peer totals and the same four peer withdrawals. It adds two controls by shifting the background by ±2⁻²⁰ µM with zero peer withdrawal. Each case checks only the sign of the third offer. The table gives the number of matching signs.

| Inner / outer quadrature nodes | Four nominal offers | Two controls | Zero-peer offer from exact subtraction of the engine inputs |
| --- | ---: | ---: | ---: |
| 40 / 12 (default) | 0/4 | 2/2 | +2.78 × 10⁻¹⁷ µM |
| 80 / 24 | 4/4 | 2/2 | +1.97 × 10⁻¹⁵ µM |
| 160 / 48 | 4/4 | 2/2 | +8.05 × 10⁻¹⁶ µM |

The independent zero-peer result is about +2.01714 × 10⁻¹⁵ µM. At the default order the engine's short-lag debit is about 1.98938 × 10⁻¹⁵ µM too large. Exact subtraction of the resulting binary64 inputs would accept just two nominal cases. A fix to subtraction alone can therefore leave sign errors near depletion. Both refinements recovered the signs, although the larger rule gave a less accurate concentration here.

<details>
<summary>How the independent bounds were obtained</summary>

With the contact fixed, the two recent time weights add to 1 on [0,1] and 2 − t on [1,2], in units of one exchange interval. Multiply their combined spatial integral by the last withdrawal of ¼ zmol. The older local deficit is exactly the first withdrawal divided by the unit volume because `k_max=0` applies to the delayed part only.

- Up to time z use t = z u². For a Gaussian displacement Y of variance 2 D Δt t, the periodic overlap of an interval of width w = 7/8 equals w − |Y| for |Y| ≤ 1 − w. Elsewhere the correction lies between 0 and |Y|. Integrating the Gaussian tail bounds that correction along one axis. The three-axis calculation cubes the normalized overlap.
- From z onward group frequencies by r, the sum of three squared integer indices. For x = 4π² D Δt r > 0 the integrated time weight is exp(−xz)/x − exp(−x)(1 − exp(−x))/x². For the mean it is 3/2 − z. Each axis contributes squared sinc weights with total below 2. A cutoff at r = N² leaves at most 8 exp(−4π² D Δt N² z) in the integrated sum for these settings.
- The [Lean file](CellsProofs/Tissue/PeriodicShortLag.lean) proves the time integrals, the error bounds given the stated inputs and a sufficient margin for the four positive offers. The [numerical calculation](checks/periodic_short_lag.py) supplies the Gaussian and Fourier inputs separately. It uses the exact binary64 timestep, rational bounds for π, outward rounding and alternating exponential series. The two choices (z, N) = (1/512, 200) and (1/384, 176) both enclose the short-lag debit between 0.414074208424125354138381 and 0.414074208424125354139224 µM.

This result is specific to a stationary cube and this choice of retained older modes. It gives no general accuracy guarantee for the engine's time quadrature. [Replay commands](docs/CPU_REPLAYS.md#replaying-the-d573-checks)

</details>

<a id="d573-peer-order"></a>

## 27 December 2026 · Can a larger withdrawal rescue a refused offer?

**No, if the local history stays fixed.** Additional peer withdrawals a in earlier intervals and b in the last interval lower the next offer by (a + 3b/2)/V. The last interval enters the inventory once and the predictor adds half of it again. This [order test](CellsProofs/Tissue/PeriodicContact.lean) needs no absolute calibration of the local response.

The [CPU replay](checks/periodic_cube.py) uses a unit µm³ box, 0.875 µm contact side, diffusivity 1 µm²/s, 0.02 s steps and only the uniform delayed mode. The focal withdrawals are ⅛ − 2δ and ¼ zmol with δ = 2⁻⁵⁶. The earlier peer withdrawal takes values 0, δ, 2δ and 4δ. Its last withdrawal is zero. The first body stays at the origin. A second body at (0.375, 0.375, 0.375) µm supplies the same history as the explicit totals.

Each series tests that the third offer never increases with peer withdrawal and that refusal persists. The nominal background is `0x1.140188de98f12p-1` µM. At offsets of ±2⁻²⁰ µM the upper control must always accept and the lower one must always refuse. Every decision and returned value must repeat after a full restart.

[D573](https://github.com/Eidosoma/Cells/tree/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) passed 6/6 order series. It refused all four nominal offers in both representations. The [independent short-lag calculation](#d573-short-lag) checks their absolute signs separately. The [separate peer-only sign check](#d571-periodic-response) still matched just 10/18 exact decisions on D573. [Commands](docs/CPU_REPLAYS.md#replaying-the-d573-checks)

<a id="d573-redraw"></a>

## 27 December 2026 · What a closed switch cycle can miss

On [D573](https://github.com/Eidosoma/Cells/tree/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a), all 112 ordinary CPU cycles closed. Two additional [redraw checks](checks/switch_square.py) found cases where the individual transitions were wrong. These use the host verifier and CPU reference transitions. [Replay commands](docs/CPU_REPLAYS.md#replaying-the-d573-checks)

| Fixed input | D573 | What the check caught |
| --- | --- | --- |
| Five occupied sites, two bound, two table modes | 14/20 | Two direction tables exceeded the heat budget. Two conformational tables gave a cycle of magnitude ln 2. In two further cases both forward gaps lost ln 2 while the loop still closed. At a draw of 0.60 the CPU selected 0 instead of 1. |
| 57 occupied sites, 32 bound, capacities 64, 65 and 129 | 12/24 | All twelve unshifted controls passed. Both table modes lost the gap for either sign of the offset at all three capacities. |

The [direction proof](CellsProofs/Transport/DirectionSwitch.lean) uses L in row order (a,b,c,d) and the loop 00 → 10 → 11 → 01 → 00. In units of kBT the marks book −a and −d. The loop books (c+b) − 2(a+d). When a+d = 0, the four edges have a common potential exactly when c+b = 0. Testing both the loop and c+b to tolerance ε bounds the difference between the exact redraw probabilities by ε/4. A common gap error cancels around the loop. This is why the driver also checks the draw and forces a transition to read its heat.

For the larger rings choose B = ±2²³, slope s = ±2⁻³⁵ of the same sign and a compensating log difference −B. At k = 32, (B + ks) − B should be ±2⁻³⁰. Rounding the first sum to even leaves B. The draw ½ ± 2⁻³³ falls strictly between the exact and rounded thresholds for each sign. The proof bounds errors for all counts given bounds on each arithmetic term. Sampling endpoints alone supplies no such bound.

<a id="d573-site"></a>

### A fixed remainder constrains each copy count

The [six group checks and 128 jump paths](checks/discrete_jump.py) passed on D573. The additional frozen-site test matched **7/14**. In the minimal swimmer fixture, keep concentrations and extents fixed and change only the final counts at two connected sites from (300,300) to (299,301). The group total and the world energy residual stay unchanged. The audit accepted all seven altered records as well as the seven controls. These are constructed audit inputs.

With quantum q > 0 in µM per copy, a site with total x and count n has remainder x − nq. The [proof](CellsProofs/Chemistry/DiscreteJump.lean) shows that two final counts at the same concentration give remainders at least q apart. Requiring error strictly less than half a quantum therefore admits at most one count. With unchanged x, the original count is the only one that can pass a strict quarter-quantum test. The check varies stock size and volume to test whether this one-copy discrepancy survives reconstruction.

<a id="d572-periodic-diffusion"></a>

## 27 December 2026 · Decay of an unforced periodic field

**D572 passed all 96 CPU intervals.** Each of the three contact modes ran four starting spectra for eight steps. The largest relative coefficient error was 4.45 × 10⁻¹⁵. All uniform coefficients stayed bitwise constant. Restoring a full checkpoint reproduced every spectrum and offer bit for bit. [Engine](https://github.com/Eidosoma/Cells/blob/84f14f523832854e682a12e02c50e5a7229e5789/src/cells/execution/cuda_fused/periodic_contact.py#L931) · [Lean proof](CellsProofs/Tissue/PeriodicDiffusion.lean) · [Driver](checks/periodic_diffusion.py) · [Replay](docs/CPU_REPLAYS.md#replaying-the-d572-checks)

With no new withdrawals or outstanding peer shifts, add delayed and recent coefficients at the boundary. For frequency magnitude f in cycles/µm the heat equation gives u′ = −4π²Df²u. Lean shows that the recurrence samples the unique continuous solution on the simulated interval. Equal remaining fractions therefore require equal f²t within a preparation. At twice the frequency a pattern reaches the same fraction in a quarter of the time, regardless of its initial phase or amplitude.

The sum of squared nonuniform coefficients decreases at least as fast as the squared amplitude of the slowest retained nonuniform mode. This is a bound on spatial variation. It makes no claim about heat, discarded modes or pointwise concentrations.

| CPU input or check | What it distinguishes |
| --- | --- |
| Box 2 × 2.5 × 4 µm, cutoffs (3, 2, 1), D = 0.75 µm²/s and Δt = 1/32 s | The 105 real coefficients have distinct axis scales. A 65-digit decimal calculation evaluates each exponential at the elapsed time directly. |
| Constant and longest-wavelength profiles | Exact zeros and an attained decay bound. The uniform mode is excluded from the variation sum. |
| Signed mixed modes and one pulse before the quiet interval | Both sine and cosine partners, mixed axes and a nonzero recent term. The pulse projection itself belongs to the [earlier response check](#d571-periodic-response). |
| Shared, focal self and focal matched, with equal own and prescribed totals for the pulse | Tests the unforced evolution without a new peer shift. The earlier sign and inventory-return findings remain separate. |
| Relative tolerance 10⁻¹³ on nonzero coefficients and 3 × 10⁻¹³ on derived ratios and square bounds | The largest mismatch between normalized second-harmonic amplitude at step n and fundamental at 4n was 5.30 × 10⁻¹⁶ for n = 1 and 2. |

A spectrum-only import resets the lag buffers. It preserved the mean bit for bit in all 96 intervals and matched the independent calculation for the decaying modes. Use a full checkpoint to recover the first short-lag offer. GPU execution was outside this replay.

Each of five planted faults failed all eight affected intervals. The controls changed a harmonic factor, swapped two axial factors, dropped a recent term, shifted the mean during stepping or shifted it only on spectrum import. The last change moved the mean by one binary64 spacing, a relative error of 2.22 × 10⁻¹⁶. The exact mean check caught it even though the decay tolerance would have allowed it.

<a id="pattern-pitch"></a>

### Do shorter patterns fade faster?

Use one time from each preparation and multiply by the squared ratio of target to starting pitch. No pooled diffusion coefficient enters these calculations. These are retrospective figure comparisons. Graph-reading ranges describe resolution only. [Measurement provenance](checks/data/periodic_profiles.json) · [Arithmetic](checks/periodic_diffusion.py)

| Measurement and anchor | Prediction | Measurement at the second scale |
| --- | --- | --- |
| [Geiger et al., Fig. 3C](https://par.nsf.gov/servlets/purl/10209185#page=8), dextran in glycerol and water. Blue points reach half Fourier magnitude near 3.6–3.8 s at the fundamental. | 0.90–0.95 s at twice the spatial frequency | About 0.9–1.0 s. The simultaneous red fit imposes the quadratic law. Fig. 5 in hyaluronic acid shows nonexponential relaxation. |
| [Davoust et al., p. 1236](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/bbc3/553194/84de52988fb4/emboj00302-0089.png), albumin in glycerol and water. The 51 µm pitch has an e-fold time of 98.7 s. | 8.35, 25.8 and 63.4 s at pitch squares near 220, 680 and 1670 µm² | [Fig. 6](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/bbc3/553194/676d3ce09aed/emboj00302-0090.png) shows about 9, 25 and 64 s. Fig. 5 uses the second temporal harmonic of a detector at one spatial pitch. |
| [van Blaaderen et al., Fig. 4](https://web.science.uu.nl/SCM/Articles/1992/VanBlaaderen_JChemPhys_1992.pdf#page=8), concentrated silica colloids in cyclohexane. About 18–19 s at 21.7 µm. | 51–54 s at 36.6 µm | About 51 s. The visible bar spans about ±7 s, with an unspecified convention. This is a separate long-time self-diffusion comparison. |

The first two independent experiments support the within-solution scaling at the precision of the plots. Their readouts do not establish whole-sample mass conservation or a common diffusivity across preparations.

<a id="partial-channel-profiles"></a>

### Can a partially visible profile establish conservation?

[Hamada and de Anna, Fig. 4a](https://link.springer.com/article/10.1007/s11242-021-01704-0/figures/4) shows the transverse dye profile after flow stopped. The method uses stock and blank images. The authors describe wall-to-wall sampling, but the visible markers extend only to about 0.935 mm on a nominal 1 mm channel. We used the ten colored marker sets in order, excluding the solid fits and the dotted initial curve. The [adapted coordinates and attribution](checks/data/periodic_profiles.json) include the reading procedure. Each profile is integrated on the displayed window without rescaling its area.

Write x for position divided by nominal width and c for concentration divided by stock. The full mean is ∫ c dx over [0, 1]. The first reflecting-wall coefficient is 2∫ c cos(πx) dx. On the missing right strip the cosine is nonpositive. If 0 ≤ c ≤ 1 there, the missing contributions lie in [0, 0.065] and [−0.130, 0], respectively. [Proof of the bounds and possible means](CellsProofs/Tissue/PartialProfile.lean)

The visible mean contributions are 0.4955 and 0.4677 for the first and last colored profiles. All ten full-mean intervals overlap from 0.4955 to 0.5327. A fixed mean is compatible with the images. A changing mean fits them too.

The partial cosine projections fall from 0.3646 to 0.1585. Even with different bounded completions the full coefficient decreases by at least 0.076 at the central readings. The sign survives if the error on **each partial projection** is below 0.038. This is a sensitivity threshold. No measured error bound for those projections is available. The calculation uses a reflecting wall and a finite optical window, so it cannot qualify periodic boundary conditions or a whole-volume inventory.

#### How much does the result depend on interpolation?

The 50 plotted positions are about 19 µm apart. [Hamada and de Anna, §§2.5–2.7 and 3.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9849178/) averaged 300 pixels **along** the flow. This gives no error bound **across** the channel between consecutive markers.

Keep the plotted positions fixed. Between consecutive readings, assume a continuous concentration that stays within their range expanded by ε ≥ 0 on either side. The allowance, in fractions of stock concentration, must cover both measurement error and any excursion outside the range. Split the interval crossing x = ½ at that point. Both halves keep the original concentration range.

For each interval [l, r], let v be the average of the two readings and b half their absolute difference. The signed weight is w = 2(sin(πr) − sin(πl))/π. The contribution is within (b + ε)|w| of v w.

[Lean sums these bounds](CellsProofs/Tissue/PartialProfile.lean) and accounts for the unobserved edge once. At the displayed positions the resulting lower bound on the decline is approximately **0.06806 − 2.28828 ε**. For ε = 0.02 this leaves a minimum decline of about 0.0223. At 0.04 the bound leaves the sign unresolved. Integrating the cosine series separately with 80-digit arithmetic reproduced the bounds to within 5 × 10⁻¹⁶.

The paper's roughly 2% discrepancy summarizes residuals against a fitted model. It cannot establish a uniform allowance between markers. Both examples are sensitivity checks.

<a id="d571-supply-read"></a>

## 27 December 2026 · Which dose reaches an active channel?

[Published D571](https://github.com/Eidosoma/Cells/commit/3af0852879bfddae621f31d27abb507f07dfbea6) · [Reader](https://github.com/Eidosoma/Cells/blob/41a1f8f4bea462fef0c3ef5340e5058d99cc1b70/lean/checks/quad_fold.py#L785) · [Transport](https://github.com/Eidosoma/Cells/blob/41a1f8f4bea462fef0c3ef5340e5058d99cc1b70/lean/checks/quad_fold.py#L815) · [Commands](docs/CPU_REPLAYS.md#replaying-the-d571-checks)

**The same first-half state gave two different availability factors.** At the smallest normal binary64 scale the host read 0.60 and compiled CPU JAX read 0.50. A separate full run moved 16.52% less potassium than the matched preloaded cell. The earlier [scheduled source test](#d569-source-boundary) used idle transport.

Five independent 1 pL cells share the same initial ion amounts. A sensor starts at s mM and a constant source supplies 4ks fmol/s for 1/8 s. One cell is undosed. The others pair each fed cell (k = 2 or 8) with an undosed cell preloaded to its expected midpoint concentration. Each sensor controls one K leak by a Hill activation with half-saturation s, exponent one and zero basal fraction. The separate team reaction stays off.

After 1/16 s the dose is ks/4 fmol. [Lean proves](CellsProofs/Chemistry/SupplyRead.lean#L29) that the gate equals the preloaded value (4 + k)/(8 + k). Dropping the dose costs k/[2(8 + k)] in absolute availability. At k = 2 that is 0.10 at every positive scale. A [relative dose error](CellsProofs/Chemistry/SupplyRead.lean#L45) of at most 10⁻¹³ can change this exact gate by at most 5 × 10⁻¹⁴.

| D571 CPU comparison | At s = 2⁻¹⁰²² mM and k = 2 | Matched across both scales and doses |
|---|---|---|
| Direct read of the same NumPy midpoint | NumPy 0.60, CPU JIT 0.50, preload 0.60 on both | 7/8 |
| Final sensor increment | Zero on both paths, expected s fmol | 6/8 |
| K change against the preload | Host split agrees, compiled runner gives the undosed value | 7/8 |
| Both final quantities | Both paths miss at least one | 6/8 |

The direct read passes the intact state as a dynamic argument. The first-half increment was `0x0.7ffffffffffcbp-1022` fmol, within 2.36 × 10⁻¹⁴ relative of s/2. The increment is subnormal but the intended concentration 1.5s is normal. The [reader](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/operators/species_regulated_availability.py#L1367) adds reference and increment before taking the logarithm.

The transport check compares signed K changes without assuming they scale linearly with the gate. The compiled runner gave −8.67604 × 10⁻⁶ fmol in both the fed and undosed cells, against −1.03935 × 10⁻⁵ fmol in the preload. The host split uses NumPy for the surrounding steps and the engine's checked inner step. Both paths agreed with their controls at s = 1 mM and at the larger dose. All comparisons use symmetric relative tolerance 10⁻¹³ with no absolute floor. The two checks share a fixture. This extreme CPU example gives no estimate of a physiological effect or GPU behavior.

<a id="d571-periodic-response"></a>

## 27 December 2026 · D571 periodic contact on CPU

[Published engine](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/docs/DECISIONS.md#L4054) · [Frozen driver](https://github.com/Eidosoma/Cells/blob/6d0258e185057fd501e952e90e5eac1b35989593/lean/checks/periodic_cube.py) · [Commands](docs/CPU_REPLAYS.md#replaying-the-d571-checks)

**All 208 earlier rows passed.** Two additional checks expose a sign error near depletion and a loss in the [uniform mode after returns](#d571-periodic-mass). All 13 JSON reports matched the development build byte for byte. The same driver reproduced all ten original [D567](#d567-periodic-response) reports unchanged. These are CPU comparisons with 64-bit inputs.

The first 40 rows cover four moving histories and 36 mass, restart, export and meter controls. Across the 40 individual offers in those four histories the largest difference from the independent integral and harmonic sum was 1.85 × 10⁻¹³ µM. A common translation across periodic boundaries left the offers unchanged.

### When the sign determines acceptance

The [matched shift](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md#L122) gives the exact offer c − (I + p/2)/V. Here c is the concentration left by the local response, I the accumulated peer withdrawal and p its last increment. For positive V, the offer is positive exactly when 2I + p < 2cV. [The sign proof](CellsProofs/Tissue/PeriodicContact.lean#L394) uses real arithmetic.

The [sign check](checks/periodic_cube.py#L640) keeps one body still with zero local uptake. With two supplied totals a and b, the third offer uses I = a + b and p = b. Each input word enters the reference as an exact fraction. Tests use both k_max = 0 and 2.

| Box volume (µm³) | Inputs in µM and zmol | Exact third offer (µM) | Decisions |
| --- | --- | --- | --- |
| 1 | c = 3/4 + 2⁻⁵³, a = 3/8 − k·2⁻⁵⁴, b = 1/4 + 2⁻⁵³ | (k − 1)·2⁻⁵⁴ | k = 0 refused, 1 and 2 accepted |
| 3/2 | δ = 2⁻⁵⁵, c = 7505999378950827/2⁵⁴, a = 1/4 − kδ, b = 1/4 + 2δ | (2k − 4)δ/3 | k = −2 refused, 0, 1, 2, 3 and 8 accepted |

**10/18 decisions matched.** Six positive offers passed and four negative ones were refused. The CPU also accepted four negative and four zero offers. At V = 3/2, c is the binary64 value nearest 5/12. The [CPU shift](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L1406) produced +2δ for k = 0 through 3. At k = 2 the leading incoming word is already exact. At k = 0 and 3 the two midpoint ties round to the same 1/2, with the same p but opposite required decisions. [No predicate of those two words](CellsProofs/Tissue/PeriodicContact.lean#L418) can distinguish them under these rounding assumptions.

All 18 incoming sums were exact. Full restart reproduced every decision and returned value. All mass audits passed on the accepted history, including the prefix on refusal. The computed positive readings satisfy the implemented guard. The disagreement concerns the sign before rounding.

<a id="d571-periodic-mass"></a>

### Meter, stored amount and uniform spectrum

| Check | D567 | D571 |
| --- | ---: | ---: |
| Reported mean around a midpoint | 30/42 | 42/42 |
| Audit with each neighboring word, zero initial inventory | 24/42 | 42/42 |
| Audit with each neighboring word, signed initial grid | 42/54 | 54/54 |
| Exact decoding of stored uptake against the absolute limit | 18/30 | 30/30 |

These 168 rows plus the first 40 give 208. The [meter output check](checks/periodic_cube.py#L621) scores a second quantity on the same 96 audit histories. On D567 the emitted word was nearest in 6/42 and 42/54. In 18 cases the audit chose correctly while the emitted reading was wrong. On D571 the meter itself matched in 96/96. All 30 decoded uptake sums on D571 were exact.

**12/24 signed returns passed.** The [return check](checks/periodic_cube.py#L710) uses a unit cube, background 2⁶⁷ µM, three contact modes, two mode cutoffs and both signs. With H = 2⁶², M = 256 and d = 2⁻⁴⁵ zmol, compare the two orders and their sign reversals.

| Withdrawal history (zmol) | D571 meter (µM) | Exported uniform coefficient in the unit cube | Audit |
| --- | --- | --- | --- |
| H, M, d, 0, −H, −M, 0, 0 | d | 0 | 12/12 refused |
| H, M, 0, 0, −H, −M, d, 0 | d | d | 12/12 passed |

Signs reverse with the history. D571 retained the prefix, final inventory and meter in all 24 runs. After step four the recent uniform mode was zero. The delayed pair had lost the early d. Replacing just the exported coefficient with the correct signed value restored all 12 refused audits. On D567 the meter also lost the early term, so that replacement alone failed. Full-state restart after step four reproduced the remaining offers, final spectrum, inventory and meter in both versions.

The [return bound](CellsProofs/Tissue/PeriodicContact.lean#L441) applies when the positive prefix is represented solely by two unscaled words on the stated binary64 grids and the subsequent subtraction and export introduce at most 2⁻⁴⁷ µM of further error. The resulting u must miss d by more than 10⁻¹⁴ + 2⁻⁵¹ max(|d|, |u|) µM. This extreme signed test concerns the delayed spectrum. The three-word mass meter is separate.

<a id="d569-quad-replay"></a>

## 27 December 2026 · FR-89 from the stored amount to the booked transfer

[Published engine and input convention](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/docs/DECISIONS.md#L4033) · [Replay driver](https://github.com/Eidosoma/Cells/blob/85ffdb9ab9c7f182cc5c88dedd71eab23da9e28a/lean/checks/quad_fold.py#L261) · [Commands](docs/CPU_REPLAYS.md#replaying-the-d569-checks)

**All seven precision checks passed.** The original scheduled transfer also matched in all 20 cases when scored on the binary64 concentrations specified by D569. A [separate test of the source](#d569-source-boundary) found three missing doses near the binary64 normal threshold. Four injected states still expose a discrepancy in the preceding addition on compiled CPU JAX.

Both snapshots used the published engine, NumPy and CPU JAX with 64-bit arithmetic and the compilation cache disabled. The original driver and the revised driver produced byte-identical JSON for all seven pre-existing `quad_fold.py` commands, including both stored-pair comparisons. A passing guard row can be a safe refusal. Counts below distinguish returns from refusals.

| Check | D569 result |
| --- | --- |
| `collective_activity.py` and `--limits` | Both grids preserved the signed unit in all 120 permutations at each width (5, 16, 17) on both paths, including the wider grid that [lost it 48 times](#d564-modifiers). Each run also checked 25 log cases per path and four routed rates. |
| `quad_fold.py` | Widths 16 and 17 on both paths. Each of the four groups gave 24 exact answers and 96 flagged losses. Decisions and outputs matched bit for bit. |
| `--offsets` | All 24 rates returned sigmoid(1)/5 fmol/s within tolerance. |
| `--budget` | All 24 cutoff decisions passed against exact fractions. Twelve valid logits and twelve refusals. |
| `--products` | All 18 passed, eight accepted and ten refused. |
| `--coefficients` | All 28 passed, twelve accepted and sixteen refused. |

<a id="d569-source-boundary"></a>

### 27 December 2026 · Scheduled source loss before the FR-89 sensor

[Published D569](https://github.com/Eidosoma/Cells/commit/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de) · [Scheduled controls](https://github.com/Eidosoma/Cells/blob/484de9ce73bb1ed418060ef27958056b1d1253e5/lean/checks/quad_fold.py#L601) · [Replay commands](docs/CPU_REPLAYS.md#replaying-the-d569-checks)

**Three accepted CPU JAX cases lost the entire supply.** This test starts from a parsed world. The loss occurs before the sensor reads the accumulated amount. A separate [addition check](#d569-sensor-input) injects four problem states whose occurrence in scheduled runs remains unverified.

Each 1 pL cell starts with A = 1 and B = 0.5 fmol. Set the sensor amount to s fmol and its scale to s mM. For the first 1/8 s a constant source supplies 4ks fmol/s. For the next 1/8 s the source is off and the sensor controls A ⇌ B. Transport is idle. For each k a companion cell starts at the intended sensor endpoint with the source off throughout. A ninth cell starts at s with no supply. We repeat the nine cells at s = 1 and at the smallest normal binary64 value t = 2⁻¹⁰²². Every nonzero source rate and all intended sensor concentrations are normal binary64 values at both scales.

At s = t the compiled run gave these results. The last two columns are A→B transfer in fmol. The reference uses the prescribed dose and agrees with each preloaded control.

| k | Expected supply in units of t | Booked supply in units of t | Reference | CPU JAX |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 0 | 0.019626195 | 0.017624428 |
| 2 | 1 | 0 | 0.021078103 | 0.017624428 |
| 3 | 1.5 | 0 | 0.022068227 | 0.017624428 |
| 8 | 4 | ≈4 | 0.023639316 | 0.023639316 |

The [first-half diagnostic](https://github.com/Eidosoma/Cells/blob/484de9ce73bb1ed418060ef27958056b1d1253e5/lean/checks/quad_fold.py#L632) reads the three rates and stage amounts in a separate operator call. All 36 sets of rates and stages agreed with the constant-source calculation. In the three failures the [reported extent](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L6998) was zero despite a valid step. The exact weighted sum of the returned binary64 rates, (J₁ + J₂ + 4J₃)/96, gives a positive subnormal amount in each case. At k = 2 and 3 even the full nominal dose is normal.

The [scheduled run](https://github.com/Eidosoma/Cells/blob/484de9ce73bb1ed418060ef27958056b1d1253e5/lean/checks/quad_fold.py#L685) compares the amount increment, production ledger and source extent separately with the requested dose. All three read zero in the affected cells. The recorded source and inventory agreed with each other. The maximum reported mass residual was zero. The booked reaction extent, A loss and B gain agreed with the prescribed-dose reference in 33/36 cases and with the binary64 checkpoint input in 36/36. The largest relative difference between booked transfer and a 120-digit stage calculation from the checkpoint was 2.43 × 10⁻¹⁶. NumPy passed all 18 cases using four reaction halves. CPU JAX passed 15/18 using the complete runner. Both commands use a symmetric relative tolerance of 10⁻¹³ with no absolute floor. The three failures are the same cases in both commands.

[Lean proves](CellsProofs/Chemistry/SensorPrecision.lean#L214) the intermediate sensor amounts and the two-half supply for a constant source. At k = 2, losing both halves changes the next logit from 2 to 1. In exact arithmetic the [resulting transfer](CellsProofs/Chemistry/SensorPrecision.lean#L238) is strictly between 83% and 84% of the intended value. The measured loss was 16.39%. This is an extreme numerical control. It gives no estimate of a biological effect or GPU behavior.

<a id="d569-sensor-input"></a>

### Which concentration enters the score?

The driver rounds the exact rational sum of reference and increment to a binary64 amount, then rounds its quotient by the volume to a binary64 concentration. Products, signed cancellation and scale in the reference logit use exact fractions. The measured engine inputs, rates and transfers stay fixed when the reference changes.

| Input to the reference | Scheduled transfer | Injected input and half-step |
| --- | --- | --- |
| Exact stored pair divided by volume | 16/20 | 24/34 |
| D569 binary64 concentration | **20/20** | **30/34** |

The [scheduled case](#d566-sensor-trajectory) compares NumPy reaction halves and a compiled CPU run. The source adds 1/8 fmol in a 1 pL cell. At a scale of 2⁻⁵⁷ mM, the inputs one tick either side of 5/32 mM round to the same value. Across the two paths, all ten ordinary and all ten stress cases were accepted. The largest relative difference between booked transfer and a separate 120-digit evaluation of all stages at rounded input was 2.84 × 10⁻¹⁶ or less. The compiled runs reported zero mass and energy residuals. The [prior result](#d566-sensor-trajectory) remains a measure of the information lost before the weighted sum.

[Lean](CellsProofs/Chemistry/SensorPrecision.lean) adds signed contributions from every path sharing a sensor before bounding its input error. For sensitivity w, reference n, increment d, reconstructed amount a, concentration c and common positive volume V, that sensor contributes at most |w| (|n + d − a| + |a − Vc|) / V to the logit error. Later arithmetic and booking errors enter separately. With the stated nearest-grid assumption, every transfer rule using only the rounded concentration misses at least one of the two flanking **stored-pair** targets by more than a quarter of the larger absolute value. This lower bound applies to this symmetric two-half reaction and the stored-pair target.

**Four injected states remain unresolved.** The rounded reference resolves six disagreements involving thirds and tenths. NumPy matches 17/17. Compiled CPU JAX matches 13/17. In all four differences an independent call to [node_amounts](https://github.com/Eidosoma/Cells/blob/5eb96b0bfe25ad2eb4bf7ec51b72689570a9a6de/src/cells/operators/species_reactions.py#L2881) already disagrees before the weighted sum. Let t = 2⁻¹⁰²² fmol, with volume 1 pL and sensor scale 2⁻¹⁰²² mM.

| Reference + increment | Exact representable amount | Compiled amount | Half-step |
| --- | --- | --- | --- |
| 1.5t + 0 | 1.5t | 1.5t | Accepted 0.000816239 fmol |
| t + t/2 | 1.5t | t | Accepted 0.000729991 fmol |
| 2t − t/2 | 1.5t | 2t | Accepted 0.000879247 fmol |
| t/2 + t/2 | t | 0 | Internal rate marked valid, step refused |
| 1.5t − t | t/2 | 0 | Internal rate marked valid, step refused |

The first two splits of 1.5t change an accepted transfer even though the total is normal and exactly representable. These states were supplied directly to the operator. Their occurrence in a scheduled trajectory remains unestablished. The folded score can be accurate for the value it receives.

<a id="fr67-pressure-existence"></a>

## 27 December 2026 · When does a tube network admit a pressure solution?

**Each disconnected region needs its own balance.** For the midpoint wall law, [Lean proves](CellsProofs/Tissue/TubePressure.lean#L229) that a solution exists exactly when the signed injections sum to zero in each connected component that has neither a pressure port nor a compliant wall. An isolated rigid node therefore needs zero injection. Net balance over the whole network alone can conceal a deficit in one component and an equal surplus in another.

With compliance C, step h and wall drag η, the storage rate is k times the pressure above a fixed load, where k = 1/(η + h/(2C)). This k is positive for C, h > 0 and η ≥ 0. A rigid node has k = 0. For pressure changes that vanish at the ports, the [quadratic form](CellsProofs/Tissue/TubePressure.lean#L95) sums conductance times squared pressure drop on each edge and k times squared pressure change at each node. It is strictly positive on nonzero changes exactly when each component has an anchor.

A floating component admits a constant pressure shift. Lean fixes one reference at a time and [recovers the dropped balance](CellsProofs/Tissue/TubePressure.lean#L204) from the other equations. The [choice of reference](CellsProofs/Tissue/TubePressure.lean#L285) preserves every edge flow, wall rate and pressure-port exchange. The proof allows parallel edges. It concerns exact linear equations. A positive final volume and a resolved numerical solve still need separate checks.

**Development check.** The [solvability section](checks/tube_network.py#L86) combines a floating pair with parallel conductances 2 and 1, an isolated rigid node, a pair with one 7 Pa pressure port, a pair with one wall and an isolated wall. Both wall coefficients are 1 pL/(Pa s). At drive u = −1, 0 or 1 pL/s the four discharges in the original orientation are (2u, u, 4u, 2u), the port supplies 4u and the walls store 2u and −u. The expected liquid dissipation rate is 13u² in the stated units. The floating pair's reference retains its original injection.

Three node orders and two edge orientations gave 18/18 solved controls and 12/12 expected refusals for opposite nonzero imbalances split across the floating pair and the isolated node. The largest absolute pressure difference from the reference was below 1.78 × 10⁻¹⁵ Pa. The largest work residual was below 1.60 × 10⁻¹⁴ fJ. All nine previous reports reproduced byte for byte, including 55 unresolved stress cases out of 232. These results are from the host candidate. Published engine comparisons remain open.

**Which checks remain open?** All 94 earlier ordinary cases agreed. The 30 new controls add a separate check of the pressure equations. The following boundary comparisons ask whether numerical arithmetic can change a flow, an accepted volume or a reserve decision. They refer to the same development run and include repeated orientations and node orders.

| Section | Matched | Remaining differences |
| --- | ---: | --- |
| `pins` | 14/18 | Four cases lost the small pressure drop across the second tube. |
| `walls` | 48/54 | Two accepted steps had nonpositive exact trial volume. Four more returned a different positive volume. |
| `endpoints` | 44/64 | Twelve accepted steps had nonpositive exact trial volume. Eight more returned 8 pL in place of 7 or 9 pL. |
| `debits` | 71/96 | The host accepted 21 withdrawals above the exact cap and refused four at or below it. |

All 13 pressure declarations passed the axiom check. The pressure proof establishes existence over the reals. For example, a pressure solution with a dry endpoint still fails the [volume test](#fr67-wall-endpoints).

**Claim checks, 26 December 2026.** The [build check](scripts/CheckClaims.lean) rejected a direct placeholder and a theorem that used one through an imported proof. The earlier check accepted the latter. An isolated clean theorem passed, an explicit test axiom was reported and a missing theorem was refused. The test module was separate from the library.

<a id="fr67-tubes"></a>

## 26 December 2026 · Liquid networks and two-layer transport

[TubeNetwork](CellsProofs/Tissue/TubeNetwork.lean) applies the existing [face power identity](CellsProofs/Tissue/ReservoirFaceBalance.lean) to pressure and liquid flow. Two solutions with the same boundary conditions and monotone walls have identical discharges. Work on a changing rest volume uses the mean elastic pressure. [TubeTransport](CellsProofs/Tissue/TubeTransport.lean) integrates an assumed parabolic velocity profile over area and uses the old stocks to bound gross withdrawals. The 34 new theorems use only the standard Lean axioms.

The [driver](checks/tube_network.py) separates ordinary inputs from boundary cases. These development checks preceded the [FR-67 v1 replay](#fr67-host).

| Section | Independent expectation |
| --- | --- |
| `pressure` | Use diameter in the SI resistance formula. Set the port pressure to 1 + 3u/4 Pa for storage rates u = −1, 0, 1 pL/s. Test both orientations and check each work term and heat separately. |
| `solvability` | Check pressures and flows on five components under relabelling and edge reversal. Reject offsetting imbalances across two separate floating regions. |
| `bridge` | Eliminate the rigid junction of a two-loop network. Check both orientations, both sides of equilibrium, two wall drags and six step schedules against the exact midpoint formula. |
| `carriage` | Run both signs and zero flow with a mixed reservoir and a layered chamber at 0 and 3 µM. Check layer amounts, signed packets and the gross debit even in solute-free liquid. |
| `gradients` | Set mixed, core and rim concentrations to 2, 5 and 1 µM and supply 7 µM during inflow. Compare each packet, amount and final concentration to a hand calculation under both edge orientations. |
| `pulse` | Transport one pulse on a ring of 16, 32 or 64 cells. Compare every bin to exact binomial weights at the outward and return times, starting in each direction. |
| `pins` | Relabel all three nodes with imposed pressures (1024, b, 0) Pa and conductances (2⁻¹⁰, 1/abs(b)) pL/(Pa s). With b = ±2⁻⁴⁴ Pa, the second flow must be ±1 pL/s or the solve must refuse unresolved pressure. The 2⁻⁴⁰ control must resolve. |
| `walls` | Keep both end pressures fixed. Check the rate against the original wall load. At each of three load magnitudes, test both signs at ample volume and a positive load at low volume for all six node orders. |
| `endpoints` | Check a single pressure port and one wall against two exact forms of the volume test. Reverse the edge and exchange the node labels independently. Include exact depletion, common pressure offsets and cancellation in the elastic load. |
| `debits` | Permute three transfers while preserving recipients. Compare the exact sum of the binary64 inputs with the limit before incoming credits. From one unit, 0.3 + 0.4 + 0.2 equals the stored 0.90 cap exactly. Moving 0.2 by one representable step tests either side. Repeat with axial exchange alone, then use a cap of one for local partition. |

<a id="fr67-bridge"></a>

### A relaxing wall with steady flow through two loops

Take pressure ports A and D, a compliant B and a rigid C. Set conductances on AB, AC, CB, BD and CD to 2, 3, 1, 1 and 4 pL/(Pa s). In Pa, [eliminating C](CellsProofs/Tissue/TubeNetwork.lean#L160) gives c = (3a + b + 4d)/8. The storage rate at B is u = (31/8)((19a + 12d)/31 − b) pL/s. The [liquid heat rate](CellsProofs/Tissue/TubeNetwork.lean#L196) is (75/31)(a − d)² + (8/31)u² fJ/s. The first term persists at u = 0 when the port pressures differ.

Set a = 31/8 Pa and d = 0. With compliance 31/16 pL/Pa, rest volume 33/8 pL and constant load 3/8 Pa, equilibrium volume is 8 pL. The time constant τ is compliance times the sum of hydraulic resistance 8/31 and wall drag η, both in Pa s/pL. The driver uses η = 0 and ¼, giving τ = 0.5 and 0.984375 s. After n steps of duration h, the displacement from equilibrium equals its initial value times [(2τ − h)/(2τ + h)]ⁿ.

[The multiplier](CellsProofs/Tissue/TubeNetwork.lean#L169) contracts displacement but changes sign when h exceeds 2τ. Starting at 6 pL, one step of 4τ gives 8.667 pL while continuous relaxation gives 7.963 pL. Over one τ, using 4, 8 and 16 steps reduces the absolute difference from the exponential to 0.00386, 0.000960 and 0.000240 pL. The driver scores the discrete solution and reports the continuous value separately.

<a id="fr67-wall-trial"></a>

### A wall between two pressure ports

Let the port pressures be a and b, the conductances L and R, and the injection at the wall s. If the wall pressure is p = p₀ + zu, then the balance u = s + L(a − p) + R(b − p) gives

```text
u = (s + L(a − p₀) + R(b − p₀)) / (1 + (L + R)z).
```

For a 1 s step, set (a, b) = (1024, 0) Pa, (L, R) = (2⁻¹⁰, 2⁴⁵) pL/(Pa s), s = −1 pL/s, p₀ = 2⁻⁴⁴ Pa and z = 2⁻⁴⁵ Pa s/pL. Substitution gives u = −1 − 1/(2⁵⁶ + 1) pL/s. From 0.5 pL, [Lean proves that the trial volume is negative](CellsProofs/Tissue/TubeNetwork.lean#L150), so the solver must reject the step. Starting from 8 pL instead gives about 7 pL, or about 9 pL after reversing the load.

Subtracting 1024 Pa can erase the small load in binary64. Both imposed pressures can still be exact, and the resulting zero rate can balance the mechanical ledger. The driver checks the rate implied by the **original** load as well as the unshifted balance. It distinguishes an explicit refusal for unresolved pressure or node balance from an accepted wrong volume. The larger 2⁻⁴¹ Pa control must resolve.

<a id="fr67-wall-endpoints"></a>

### A single port and the dry endpoint

Let P be the port pressure, E the exterior pressure and A the active pressure. With conductance g, compliance C, drag η and rest volumes R₀ and R₁, [the exact sign test](CellsProofs/Tissue/TubeNetwork.lean#L208) multiplies the final volume by a strictly positive factor.

```text
(2C + g(2Cη + h)) V₁ = (2C + g(2Cη − h)) V₀ + hg(R₀ + R₁ + 2C(P − E − A)).
```

The driver evaluates the right side on the exact binary64 inputs and independently solves for the rate. A zero or negative trial must be refused. A small positive rounded result can hide an exactly empty wall. At h = g = C = V₀ = R₀ = 1 and P = E = 0, the exact emptying load A is 1.5 with fixed rest and zero drag. It is 2.5 with R₁ = 2 and η = 0.5. Loads 0.25 below these limits leave 1/6 and 1/8 pL respectively.

Two further controls isolate lost inputs. Setting P = E = 1024 Pa must give the same volume as P = E = 0. For g = 2⁴⁵, C = 2⁴⁴, h = 1, zero drag, V₀ = R₀ = R₁ = 0.5 and A = 2⁻⁴⁴, the trial is −0.5 pL. Rounding E + A first loses the load. Separately, for P = E = η = 0, g = 6, h = C = R₀ = R₁ = A = 1, the trial is −V₀/2. Forming V₀ − 1 first can lose V₀ at 2⁻⁵⁴ pL. An explicit refusal for insufficient resolution is safe on a nonpositive trial or a shifted nonzero load. The balanced controls require unchanged volume.

<a id="fr67-pulse"></a>

### Why measure before reversal

For a passive layer, subtracting all outward volumes leaves a nonnegative weight on its old concentration. Each incoming packet contributes its own donor concentration. Dividing by the **new** volume keeps the result [within the donor range](CellsProofs/Tissue/TubeTransport.lean#L126). This requires enough old liquid to pay every debit before credits. Reactions can change that range.

With fixed volume and no exchange or physical diffusion, a first-order upwind step transfers a fraction p to the next cell. On a unit ring with N cells the driver uses N/4 steps per stroke and spacing 1/N. The outward displacement has magnitude p/4. Reversing for the same number of steps restores the centroid and adds variance p(1 − p)/(2N) relative to the initial pulse. The chosen pulse stays clear of the seam.

Swapping p = ¾ and ¼ changes the outward centroid by ⅛ of a turn. [Lean proves](CellsProofs/Tissue/TubeTransport.lean#L195) that **every return bin is identical** for the two choices in exact arithmetic. The check scores the profiles against both assignments. The sum of absolute errors must be at most 2 × 10⁻¹³ amol for the correct assignment at both readings and for the swapped assignment only on return. This spreading comes from the numerical update.

<a id="fr67-rigid"></a>

### Pressure and flow in rigid tubes

Run `python3 -I -B checks/tube_network.py bench` from `lean/` for the calculations below and the [cycle comparisons](#fr67-cycle-evidence). The [measurement records](checks/data/tube_observations.json) keep observations separate from model-derived quantities.

* [Neuhaus et al., Figs. 4 and 6](https://doi.org/10.3390/app13105984) measured the glass bore by CT. The measured resistance divided by the prediction from that bore is (126.9/126.7)⁴ = 1.0063. Only the numerator diameter is independent of the pressure–flow fit.
* [Tang et al., Fig. 3](https://doi.org/10.1088/0960-1317/17/3/017) measured deionized water in four smooth glass tubes. Their laminar points approximately follow Darcy f × Re = 64. They report uncertainties for the two factors separately.
* [Brutin and Tadrist, Tables III–V](https://doi.org/10.1063/1.1538612) found values from 81.5 to 66.7 in tap water as silica bore increased from 52.81 to 539.69 µm. The implied excess resistance falls from 27.3% to 4.2%. Fluid and bore differences leave the mechanism unresolved.

<a id="fr67-wall"></a>

### Pressure and volume in compliant tubes

[Rubio et al., Fig. 5](https://doi.org/10.1038/s41598-026-57450-0) label three latex tube observations. The slopes between adjacent points are 1.14 and 1.83 mL/kPa. At 14 kPa the middle volume is 2.9 mL below the straight line through the endpoints. Varying all three pressure and volume labels independently by the reported 0.5 kPa and 1 mL gives a residual range of −6.25 to +0.45 mL. Fixing both initial coordinates gives −5.82 to −0.12 mL. These are sensitivity calculations. The initial volume comes from geometry and the experiment supplies no error covariance to choose between those scenarios.

[Kitawaki and Shimizu, Fig. 3](https://doi.org/10.1299/jbse.1.183) obtained positive local area slopes in a slow silicone tube sweep. [Overvelde et al., Fig. S3](https://doi.org/10.1073/pnas.1504947112) plot pressure against supplied water volume for three bare latex tubes. These studies constrain static response. They leave the dynamic drag coefficient and work balance open.

<a id="fr67-dynamic"></a>

### Can static measurements predict pressure decay?

The [two studies](WET_LAB_EVIDENCE.md#pair-tube-pressure-decay) give only one independent resistance check. For a single linear storage element with negligible wall drag, the predicted time is hydraulic resistance times compliance. An independent test needs both inputs measured separately from the decay.

* [Coughlin et al., journal Figs. 7 and 11](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347772/) used independent steady gravimetry and optical pressure transients. The ratio of mean calibration slopes gives 1.21/151 ≈ 0.0080 µL/Pa across 14 pumps. Use each pump’s own calibration for a paired prediction. From Fig. 11(b), optical resistance divided by steady resistance is about 3.3/3.9 ≈ 0.85 at 32 mm and 6.8/9.6 ≈ 0.71 for two capillaries in series at 64 mm. These are ratios of plotted means. At 64 mm the two SDs are about 2.2 and 1.6 × 10³ Pa s/µL (n = 5). The authors report closer agreement of the optical value with smooth-tube theory. The preprint repeats this experiment.
* [Gong et al., Methods and Fig. 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC3487897/) obtained 22, 62 and 121 s from collected water volumes with one, three and six pumps. At common resistance with identical pumps in parallel, scaling 22 s gives 66 and 132 s for the larger groups. The paper inferred resistance using the fitted time and membrane compliance. Reusing that resistance would make the absolute comparison circular.

Two further experiments help identify the missing measurement. [Kung and Taylor, Table 2 and Fig. 10](https://doi.org/10.1007/s13239-010-0030-6) measured steady resistance in their renal circuit but evaluated pulsatile flow. [Elgack and Abdelgawad, Fig. 7(b)](https://doi.org/10.1002/smtd.202401773) measured delays around twenty times the estimate using the literature liquid modulus. They inferred effective compressibility from the response. Neither supplies an independent prediction of the single discharge or measures wall drag and heat together.

<a id="fr67-layers"></a>

### Core and rim flow

[Kloosterman et al., Fig. 8](https://doi.org/10.1007/s00348-010-1015-9) measured 99% of the theoretical peak with the stated optics. At 5 µL/min through a 148 µm bore the parabolic prediction is 9.69 mm/s. [Park et al., Figs. 4–5](https://doi.org/10.1107/S1600577517017398) report greater optical errors near the wall in a separate circular tube. Both measured velocity profiles. The ¾ and ¼ flow fractions follow from integrating the ideal profile. Neither paper collected separate layer flows or measured radial solute exchange.

<a id="d567-switch"></a>

## 26 December 2026 · Stage 4 motor, copy and periodic contact checks

[Engine](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [D567](https://github.com/Eidosoma/Cells/commit/8329d73cdf9d4931df214dca857ee30d32348ba2) · [Frozen drivers](https://github.com/Eidosoma/Cells/tree/e46240c4ab855431a65bef31e0538d17c9960f46/lean/checks) · [Replay commands](docs/CPU_REPLAYS.md#replaying-the-d567-checks)

**The rate and copy checks now pass.** All 40 ordinary periodic cases passed too. Four additional checks distinguish the rounding of a reported mean, the accuracy of the reference and the amount retained in storage. All 19 commands used clean snapshots and CPU binary64 with the compilation cache off (40.9 s). The 18 pre-existing outputs reproduced byte for byte after adding the signed initial-inventory test. These comparisons exercise host checks and CPU reference functions. They leave device execution and experimental validation separate.

| CPU comparison | Result on D567 |
| --- | --- |
| [Four-state switch](checks/switch_square.py) | Across 56 occupancy and bound-count rows, 1,792 direction choices, 448 conditional redraws and 112 oriented cycles matched the reference. Maximum absolute cycle heat was zero. Both deliberately inconsistent tables were rejected. |
| Common shift and coupling | Four offset controls passed, including 2¹⁹ and 2⁵² shifts. All four coupling controls passed. The uncoupled table with unequal directional odds was rejected. Its predicted loop heat was ln(16) kBT. |
| [Ordinary marks and occupancy](checks/switch_ring.py) | All 96 mark and replay cases, 18 survival sums and 112 conditional choices passed. The 2,182 moves conserved sites and 134 refusals preserved the state. Maximum heat error was 1.65 × 10⁻¹⁹ pJ. |

<a id="d567-log-ratios"></a>

**Rate ratios.** The [host verifier](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L2654) returned all 56 expected decisions, including the 24 [earlier cases](#d564-logs). The [D565 result](#d565-switch-limits) was 31 of 56. The verifier now refuses the potential shifted by ln(3/2) and accepts the consistent pair when the quotient rounds to the least positive binary64 number.

<a id="d567-copies"></a>

**Discrete copies.** The [study audit](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/graph_ir.py#L4358) passed all six controls. It rejected the disconnected swap and single lost copy that [escaped the earlier check](#d564-copy-audit) at an energy residual of 5.42 × 10⁻²⁰ pJ each. A missing record was also refused. Across 128 actual CPU paths the maximum closure residual was 5.75 × 10⁻¹⁹ pJ or less.

<a id="d567-pivot"></a>

**Swimming mechanics.** All 256 solves, 80 poses and four small turns repeated the [D564 checks](#d564-pivot). Maximum absolute power error was 2.55 × 10⁻²¹ pJ/s or less and maximum position error was 4.14 × 10⁻¹³ µm or less. The independent reference uses the full resistance matrix and a matrix exponential.

<a id="d567-periodic-response"></a>

### Periodic contact and mass conservation

**Moving offers.** [Four runs](checks/periodic_cube.py#L104) covered shared, focal self and focal matched contact, the last with both implicit and explicit totals. Ten offers per run agreed with truncated normal moments and an explicit sum over the retained harmonics to within 1.85 × 10⁻¹³ µM. A common translation across the boundary left the offers unchanged. These tests give no truncation bound for the infinite expansion.

<a id="d567-periodic-mass"></a>

**Ordinary inventory checks.** The other 36 cases passed across 12 signed or positive histories, 12 cancellations against initial inventory, three restarts, three exported coefficients and six meter-spacing cases. The spectrum-only restart comparisons use a preceding step with zero withdrawal and zero peer difference. A full state preserves the lag history.

**Stress checks.** Each row below compares a different quantity. The [engine contract](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md#L137) compares the reported mean to a rounded reference with a 10⁻¹⁴ µM tolerance. The last row imposes that tolerance on the decoded pair itself as a separate diagnostic.

| Driver option | Matched | Observation |
| --- | ---: | --- |
| [`--midpoint`](checks/periodic_cube.py#L352) | 30/42 | The engine refused 12 readings one binary64 spacing from the nearest-even reference. All 42 stored pairs were within 10⁻¹⁴ µM. Replacing just the reading with the nearest word passed every audit. All planted errors were rejected. |
| [`--meter-reference`](checks/periodic_cube.py#L557) | 24/42 | For 18 histories the audit accepted the lower word and rejected the closer upper word. Both orders and all three modes showed the same boundary. |
| [`--initial-boundary`](checks/periodic_cube.py#L507) | 42/54 | With a nonzero initial coefficient and volume 5/4 µm³ the audit preferred the farther word in 12 of 24 tiny perturbations. All 24 larger controls and six exact ties passed. |
| [`--inventory`](checks/periodic_cube.py#L436) | 18/30 | The native readout audit accepted all 30. Decoding both saved words exactly exposed a 2⁻⁴⁵ µM loss in 12 extreme cases. The [representation bound](#what-the-stored-words-can-resolve) applies to every pair of unscaled binary64 words. |

At the [midpoint](#periodic-meter-midpoint) M = 512 + 2⁻⁴⁴ µM the nearest-even choice is 512. In the 9/8 µm³ box the meter returned the upper word at this exact tie. In the unit box it returned 512 for M + 2⁻⁹⁷. The audit refused both cases across two orders and three modes. The separation of the reported words is 2⁻⁴³ µM. The extra absolute error over the best reading is zero at the tie and only 2⁻⁹⁶ µM in the second case.

**Where the reference loses the distinction.** The [70-digit calculation](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1462) has spacing 10⁻⁶⁷ near M. [Lean proves](CellsProofs/Tissue/PeriodicContact.lean#L320) that a positive excess up to 2⁻²²⁴ disappears when rounded to this grid, although the upper binary64 word is closer. The test at 2⁻²²³ passed. Those at 2⁻²²⁴, 2⁻²²⁵ and 2⁻²⁵⁰ failed.

**An exact reference including initial inventory.** For volume V > 0, initial zero-mode coefficient a and signed withdrawal sum q, the mean is (a√V + q)/V. To compare it with a boundary b, form d = bV − q. [Lean proves](CellsProofs/Tissue/PeriodicContact.lean#L345) that comparing a|a|V with d|d| gives the same ordering. At the [midpoint of two neighbors](CellsProofs/Tissue/PeriodicContact.lean#L372) this selects the closer word using rational arithmetic. Equality requires a parity check. The [driver](checks/periodic_cube.py#L484) checks the bracket first, then supplies each neighbor to the audit with all other inputs fixed. For V = 5/4 it uses both signs of a, magnitudes 2⁻⁴⁴ and 2⁻²²⁴, and subtracts either a or 5a/4 from a history centered on the midpoint. These are numerical resolution tests. They give no frequency estimate for ordinary runs.

<a id="periodic-inventory-reader"></a>

### 27 December 2026 · Reading the complete periodic inventory

The [CPU reader](checks/periodic_cube.py#L413) now adds each exported uptake word as an exact fraction before dividing by volume. Two-word states supply `cum_uptake` and `cum_err`. A three-word state also supplies `cum_err2`. In the single-body fixtures with implicit totals, the incoming peer contribution must be zero in every word, including `incoming_err2`.

For example, the three withdrawals 2⁶², 256 and 2⁻⁴⁵ zmol in a 1 µm³ box can occupy three separate words. Omitting the last loses 2⁻⁴⁵ µM, above the unchanged 10⁻¹⁴ µM absolute tolerance. The rounded mean alone cannot distinguish this history from one ending in zero.

The revised reader reproduced all ten [D567](#d567-periodic-mass) reports byte for byte, including the 18/30 inventory result. On a three-word development build all 30 exact inventories agreed, with the final word carrying a nonzero amount in 12 cases. All 30 full-state reloads preserved all six uptake and incoming words bit for bit. The full set of ten CPU commands passed 208/208 cases on that build. The [published replay](#d571-periodic-mass) checks these results and the spectrum after signed returns. GPU execution is outside these checks.

<a id="d566-sensor-trajectory"></a>

## 26 December 2026 · A scheduled source exposes sensor rounding on D566

[Published engine](https://github.com/Eidosoma/Cells/commit/a2995a3aea7575b0cf4f46744542266241f97d3d) · [Inputs and checks](https://github.com/Eidosoma/Cells/blob/976f1f1ce3abbbb1861d918860bbbe82131e6644/lean/checks/quad_fold.py#L363) · [Independent stages](https://github.com/Eidosoma/Cells/blob/976f1f1ce3abbbb1861d918860bbbe82131e6644/lean/checks/quad_fold.py#L395) · [Replay](docs/CPU_REPLAYS.md#replaying-the-d566-checks)

**16 of 20 transfers matched the reference from stored amounts.** All ten controls at 1 mM matched. At the deliberately small scale δ = 2⁻⁵⁷ mM, each CPU path accepted two transfers outside tolerance. The compiled runner reported zero mass and energy residuals for both runs. This example tests numerical resolution. It gives no estimate of the error in an ordinary biological preparation.

Five 1 pL cells start with S00 = (1/32) mM + kδ and S01 = (5/32) mM. A source adds 1/8 fmol of S00 in 125 ms. Over the next 125 ms the source is off and the receptor controls A ⇌ B. Both amount words survive the first interval. [Rounding their sum](CellsProofs/Chemistry/QuadFold.lean#L279) to the nearest binary64 value at 5/32 erases the difference for k = ±1 because the spacing is 4δ. All nonzero inputs in this example are normal. The model starts from parsed initial conditions without injected increments or a restart.

| k | Expected B gain at scale δ (fmol) | Observed B gain on each CPU path (fmol) |
| ---: | ---: | ---: |
| −4 | 0.0004492511 | 0.0004492511 |
| −1 | 0.0066339294 | 0.0121926518 |
| 0 | 0.0121926518 | 0.0121926518 |
| +1 | 0.0176244282 | 0.0121926518 |
| +4 | 0.0233835286 | 0.0233835286 |

The reference first computes z = (S00 − S01) / scale from exact fractions. A and B start at 1 and 0.5 mM, with a fixed denominator of 5/2. For each 1/16 s reaction half set c = 1 / (40(1 + exp(−z))) and u = c(1 − c + 2c²/3). The [two halves](CellsProofs/Chemistry/ReactionSpectralBound.lean#L157) give a net transfer F(z) = u(1 − u) fmol with idle intervening transport. Lean proves that F [strictly increases with z](CellsProofs/Chemistry/ReactionSpectralBound.lean#L224).

The check compares A loss, B gain and booked extent separately at relative tolerance 10⁻¹³ and zero absolute tolerance. NumPy applies four operator halves. Compiled CPU JAX runs both intervals through the composite runner. The clean binary64 replay took 76.2 s with the compilation cache disabled. It reproduced all 20 [original results](https://github.com/Eidosoma/Cells/blob/d035677e3abf77d8320b459b31fbe9e4a2bf78cd/lean/PROGRESS.md#d566-sensor-trajectory) after the independent stage check was added. The discrepancy arises when the score is judged against the two stored words. A score defined on an already rounded concentration would have a different reference.

**How much input rounding matters.** For this reaction pair, [Lean bounds the error](CellsProofs/Chemistry/ReactionSpectralBound.lean#L230) on the same symmetric scale as the comparison.

$$|F(x)-F(y)| \le |x-y|\,\max(F(x),F(y)).$$

Here x is the logit from the stored pair and y uses the rounded amount. Their absolute difference is zero in 12 rows and 2⁻⁵⁷ in four ordinary controls. In those 16 rows the effect of input rounding alone is below 10⁻¹³ relative. The four remaining rows lose one full logit unit. The bound gives no assurance there. Evaluating all six reaction stages independently at 120 decimal digits agrees with the closed-form reference within 2.5 × 10⁻¹⁶ relative. Using y in those stages reproduces every booked extent within 2.84 × 10⁻¹⁶ relative. The theorem concerns exact transfers and leaves stage and output rounding to the numerical check.

<a id="d566-formation"></a>

## 26 December 2026 · From sensor amounts to receptor activity on D566

[Engine](https://github.com/Eidosoma/Cells/commit/a2995a3aea7575b0cf4f46744542266241f97d3d) · [Frozen cases](https://github.com/Eidosoma/Cells/blob/f8d965291c6294962a1f4400af44aa3ce82bca54/lean/checks/quad_fold.py#L252) · [Input error bound](CellsProofs/Chemistry/QuadFold.lean#L238) · [Replay](docs/CPU_REPLAYS.md#replaying-the-d566-checks)

**20 of 34 cases matched.** The 17 stress inputs ran on NumPy and compiled CPU JAX using clean snapshots, binary64 and a disabled compilation cache (26.7 s total). Eleven accepted transfers disagreed with the reference. The engine marked three other rates valid before refusing those steps. The coefficient and product checks reproduced their earlier D566 JSON byte for byte. These tests give no estimate of how often the discrepancies occur in a simulation.

| CPU backend | Matched | Wrong transfer accepted | Wrong rate followed by refusal |
| --- | ---: | ---: | ---: |
| NumPy | 12 | 5 | 0 |
| Compiled JAX | 8 | 6 | 3 |

The reference starts from **stored amounts**. It adds the reference and increment as exact fractions, divides by volume, then forms the signed products and logit. For reference n, increment d, reconstructed amount a, volume V, concentration c, weight w and product p, Lean bounds the input error by

$$\left|w\frac{n+d}{V}-p\right|\le\frac{|w|}{V}\bigl(|n+d-a|+|a-Vc|\bigr)+|wc-p|.$$

Each residual uses real arithmetic. Computing a residual with the same rounded operations can hide it. The 5 ms half-step uses the [symmetric reaction pair](#d565-receptor-products). Evaluating the three stages separately with 85 decimal digits agreed with the closed form to relative tolerance 10⁻¹⁵. The CPU checks allow 10⁻¹³ absolute error in the logit and 10⁻¹³ relative error in the rate and transfer. The operator may refuse sensitive cases. Every rate it marks valid must still meet the reference.

* **Division.** One fmol in 3 pL gives 1/3 mM. A second sensor at 1 mM contributes −q, where q = 6004799503160661 × 2⁻⁵⁴ is the nearest binary64 value to 1/3. At scale 2⁻⁵⁴ mM the exact logit is 1/3. Both backends used q for the first sensor too, gave logit zero and transferred 0.001498501 fmol against 0.001745676. Rescaling both weights and the scale by 2⁵⁴ gave the same discrepancy. At 10 pL the analogous 1/10 case gave zero against −1/5. These six differences arise before the concentration-only evaluator. Giving it q directly agrees with the zero result.
* **Stored increments.** Let t = 2⁻¹⁰²² fmol with volume 1 pL and scale 2⁻¹⁰²² mM. The reference/increment pairs (1.5t, 0), (t, +t/2) and (2t, −t/2) all represent 1.5t exactly. NumPy transferred 0.000816239 fmol in all three. Compiled JAX accepted 0.000816239, 0.000729991 and 0.000879247 fmol respectively. Two more splits gave incorrect rates followed by refusals. We injected these states into the operator. Their reachability in a trajectory remains open.
* **Lower normal boundary.** In the product and quotient cases the exact value lies halfway between the smallest positive normal and its predecessor. Subtracting the normal value and scaling should give −1. NumPy gave zero and accepted both steps. JAX gave −2⁵³, accepted the product step and refused the quotient step. The corresponding exact-normal controls passed. NumPy warned of overflow during the site multiplication in both quotient cases. In a separate diagnostic, copying the routed concentrations into the two unused columns removed those warnings and left the routed logits and validity flags unchanged.

<a id="d566-coefficients"></a>

## 26 December 2026 · Tiny receptor coefficients on D566

[Published engine](https://github.com/Eidosoma/Cells/commit/a2995a3aea7575b0cf4f46744542266241f97d3d) · [Frozen driver](https://github.com/Eidosoma/Cells/blob/2a97611fc11400b73cddb042b801da59d99210a9/lean/checks/quad_fold.py) · [Masking proof](CellsProofs/Chemistry/CollectiveActivity.lean#L112)

**Three 5 ms transfers were wrong and accepted.** Three other internal rates were wrong but the full steps refused. All six discrepancies occurred on compiled CPU JAX. The `--coefficients` replay used 14 inputs per backend (26.5 s total). NumPy matched all 14. JAX accepted six correct controls and safely refused two extreme cases. Each replay used clean snapshots, float64 and a disabled compilation cache. These are numerical stress tests. They do not estimate the errors' frequency in experiments.

For one team the exact logit is gain × site × (d / scale) + offset, with d the weighted sum minus the setpoint in numerator units. Lean proves that ignoring this contribution preserves the logistic response exactly when gain, site or d is zero. A subnormal coefficient can still give a unit contribution.

| Input | Expected rate (fmol/s) | Compiled rate (fmol/s) | Compiled half-step |
| --- | ---: | ---: | --- |
| Weight 2¹⁰²³, gain or site 2⁻¹⁰²³ (two cases) | 0.14621172 | 0.1 | Both accepted |
| Weight 2⁵⁰, scale 2⁻⁹⁷³ mM, gain 2⁻¹⁰²³ | 0.14621172 | 0.1 | Accepted |
| Sensor 2⁻¹⁰²³ fmol, weight 2¹⁰²³ | 0.14621172 | 0.1 | Refused |
| Sensor 2⁻¹⁰²³ fmol, scale 2⁻¹⁰²² mM | 0.12449187 | 0.1 | Refused |
| Sensor 2⁻¹⁰²² fmol, scale 2⁻¹⁰²² mM, volume 2 pL | 0.24898373 | 0.2 | Refused |

Unlisted factors are one, offsets and the second sensor weight are zero. Default sensor amount is 1 fmol and volume is 1 pL. All three accepted discrepancies returned 0.0004995003 fmol against 0.0007299907 fmol. In the last row every nonzero input is normal. Forming the concentration gives 2⁻¹⁰²³ mM. Doubling that sensor amount restores agreement. The three refused rows concern internal rate evaluations marked valid. They establish no incorrect committed transfer.

The reference divides the exact input amounts by volume before forming products. It starts A and B at 1 and 0.5 mM and scales the [symmetric pair calculation](#d565-receptor-products) by the cell volume. A sensitive case may be refused. Any rate marked valid must meet the reference even if the step refuses. The unit, zero, minimum normal and normal quotient controls require success. The original 18 product rows reproduced their D565 results byte for byte. In the [permutation test](#d564-modifiers) both backends again returned all 120 exact sums per width within the bound and 72 of 120 outside it.

<a id="d565-switch-limits"></a>

## 26 December 2026 · Four-state motor switching, reaction sums and periodic contacts

The three modules contain 45 public theorems. Those results and the [coefficient theorem](#d566-coefficients) built under Lean 4.19. The axiom audit found only propext, Classical.choice and Quot.sound. The switch comparison below uses [D565](https://github.com/Eidosoma/Cells/commit/82d141693434a208be39273eb34a86a894e35097) and the [frozen drivers](https://github.com/Eidosoma/Cells/tree/150fa56e0b99861783a3193d4884f65efac1bc06/lean/checks) from clean sources. The [replay commands](docs/CPU_REPLAYS.md#replaying-the-d565-checks) distinguish it from checks that need newer interfaces.

### A rounded quotient can admit an inconsistent potential

[The expanded host check](checks/switch_square.py) returned the expected decision in 31 of 56 controls on D565 (0.95 s). The first 24 repeat the [D564 diagnostic](#d564-logs). The 32 additions test two orders of four rate pairs, two verifiers and both consistent and perturbed potentials. The reference takes logs at 70 decimal digits.

| D565 host check | Expected decision returned | Valid input refused | Invalid input accepted | Math domain exception |
| --- | ---: | ---: | ---: | ---: |
| Switch marks | 14 | 6 | 0 | 8 |
| Discrete jumps | 17 | 6 | 1 | 4 |

For f = 2⁻⁵³⁷ and r = 3 × 2⁵³⁶, f/r equals two thirds of the least positive binary64 number. Rounding gives that least number, adding ln(3/2) to the log ratio. The discrete jump verifier accepted a potential shifted by ln(3/2) and refused the consistent input. Both rates are normal. Subtracting the two rate logs avoids the rounded quotient. The [proof](CellsProofs/Transport/SwitchSquare.lean) separates the real identity from nearest rounding. This test exercises the input verifiers only.

<a id="d565-switch-endpoints"></a>

### What the ring measurements resolve

At fixed occupancy let the two bits denote conformation and direction. In the loop 00 → 10 → 11 → 01 → 00, a common potential exists exactly when signed heat sums to zero. Including the direction term in each conditional redraw makes the four terms telescope. Omitting it leaves the log ratio of the two direction odds. Positive rates must then have equal odds for a passive loop. A common shift of both redraw weights cancels before the draw, including at the decision boundary.

[Johnson et al., Fig. 2e](https://doi.org/10.1038/s41564-024-01630-z) and [Tan et al., Figs. 5–6](https://doi.org/10.1038/s41422-024-01017-z) independently found a large change in FliG orientation. The deposited counterclockwise and clockwise pairs are [8UMD](https://www.rcsb.org/structure/8UMD) and [8UMX](https://www.rcsb.org/structure/8UMX), then [8XP0](https://www.rcsb.org/structure/8XP0) and [8XP1](https://www.rcsb.org/structure/8XP1). Different constructs, binding states and alignments limit the comparison to a structural change. The two endpoints alone cannot identify the transition rates around the square.

[Hosu and Berg, Table 1](https://doi.org/10.1016/j.bpj.2017.12.001) distinguish direction-locked groups by FliN anisotropy. [Tao et al., Fig. S3](https://doi.org/10.1128/mbio.00189-23) follow the same motor across adjacent frames but measure total FliM brightness. Neither tracks both direction and an independently resolved conformation across all four edges at fixed occupancy. The [measurement notes](checks/data/switch_conformations.json) preserve these differences. No biological rate or cycle heat was fitted.

<a id="d565-receptor-products"></a>

### Sensor multiplication changes an accepted transfer

On D565, [the product check](https://github.com/Eidosoma/Cells/blob/5cb95e042d513940c1e7fae924c402ff3847e3eb/lean/checks/quad_fold.py) tested nine inputs each on NumPy and compiled CPU JAX (29.1 s total) to see whether losing a product residual changes the accepted state. The engine accepted all 18. **Eight missed both the rate and the amount transferred.** This check starts with the two input weights and concentrations. The [earlier order test](#d564-modifiers) started with products already formed.

Let u = 2⁻²⁷. A single team has weights (1+u, −(1+2u)), concentrations (1+u, 1) mM, total scale u² mM, unit gain and zero offsets. The exact numerator is u². [Lean proves](claims/collective-team-score.md) that the first product rounds to 1+2u, so the two terms cancel exactly and the unit logit disappears. All nonzero inputs and both rounded products are normal binary64 numbers. Retaining more terms in the sum cannot recover a loss that occurred in multiplication.

| Case | Backend with a miss | Expected logit | Expected transfer (fmol) | Accepted transfer (fmol) |
| --- | --- | ---: | ---: | ---: |
| Cancellation above | Both | 1 | 0.0007299907 | 0.0004995003 |
| Same weights and scale multiplied by 2⁵⁴ | Both | 1 | 0.0007299907 | 0.0004995003 |
| Both weights negated | Both | −1 | 0.0002687968 | 0.0004995003 |
| Weight and scale 2⁻¹⁰²², concentration 0.5 mM | Compiled JAX | 0.5 | 0.0006216851 | 0.0004995003 |
| Weight 2⁻¹⁰²³, scale 2⁻¹⁰²², concentration 1 mM | Compiled JAX | 0.5 | 0.0006216851 | 0.0004995003 |

Every miss returned logit zero and a rate of 0.1 fmol/s. The first two should give 0.14621172 fmol/s. Both backends passed the unit, unamplified, exactly representable and minimum-normal product controls. NumPy also passed both subnormal cases. These deliberately sensitive inputs establish an error in a single half-step. They do not estimate its frequency in biological runs.

**Independent reference.** The driver forms each sensor product with exact fractions. For logit z the initial rate is sigmoid(z)/5 fmol/s. The sensors stay fixed, and A + B stays at 1.5 mM in 1 pL. The common denominator stays at 2.5. The first-order coefficient is sigmoid(z)/2.5 s⁻¹. With c equal to that coefficient times 0.005 s, the [symmetric pair formula](CellsProofs/Chemistry/ReactionSpectralBound.lean#L131) gives 0.5 c (1 − c + 2 c²/3) fmol. The driver checks the rate, both signed changes in the returned state and zero change in the other species. It requires acceptance of the four controls and permits an explicit refusal of an unsafe case. The absolute logit tolerance is 10⁻¹³. The relative tolerance for rates and transfers is 10⁻¹³ with no absolute floor.

<a id="d565-development"></a>

### Additional proofs and the questions posed on D565

| Check | Exact result | Numerical question |
| --- | --- | --- |
| [Switch square](checks/switch_square.py) | One consistent joint table balances both the direction marks and the conditional redraw. Two row errors bounded by ε contribute at most 2ε to the cycle at fixed inputs. | Do decisions and heat stay invariant under a common shift at every admissible bound count? Does the verifier exclude an unpowered cycle with unequal odds? |
| [Four-word sum](CellsProofs/Chemistry/QuadFold.lean) | With exact residuals, the sum of discarded magnitudes bounds the error of the retained four words. Converting to two words requires two more tail error terms. | [The check](checks/quad_fold.py) separates the fold from the parsed reaction rate. For 2¹¹⁰, 2⁵⁵ and 1, subtracting both large offsets must expose a unit logit. A collapsed tail can round 2⁵⁵ + 1 to 2⁵⁵. The driver reads validity from the reaction itself and evaluates the logit only on its routed cell. Including the unused bath can trigger an unrelated precision refusal. |
| [Periodic cube](CellsProofs/Tissue/PeriodicContact.lean) | Matched sine and cosine modes depend only on displacement. At lag m ≥ 2 the response is carry² × decay^(m−1). The uniform mode accumulates the net withdrawal divided by volume. | [The check](checks/periodic_cube.py) compares moving offers against truncated Gaussian moments and an explicit harmonic sum. It independently checks signed uptake, zero-mode export, the audit and the effect of restoring only the spectrum. |

The spectral identities concern the retained basis. They give no bound on omitted modes, quadrature error, binary64 summation or bitwise continuation. D567 supplied the [switch](#d567-switch) and [periodic](#d567-periodic-response) interfaces. The four-word reducer remains separate. No GPU execution is claimed.

<a id="fr89-budget"></a>

### A rounded error bound can hide an excess

In the [routed receptor check](checks/quad_fold.py), the four positive terms 2²²⁰, 2¹⁶⁵, 2¹¹⁰ and 2⁵⁵ are followed by a small term d and the negatives in reverse order. The large terms cancel. If the fold drops d, its retained logit is zero, and the absolute error is exactly d × gain / scale.

Let t be the **binary64** value of 10⁻¹³. The spacing at t is 2⁻⁹⁶. For each row, form d once in binary64 and evaluate the loss as a rational number.

| Gain | Scale (mM) | d | Exact loss minus t |
| ---: | ---: | --- | ---: |
| 9 | 1 | t / 9 | 3 / 2⁹⁹ |
| 1 | 7 | t × 7 | 1 / (7 × 2⁹⁵) |
| 8 | 1 | t / 8 | 0 |
| 1 | 8 | t × 8 | 0 |

[Lean proves](claims/collective-team-roundoff.md) that both positive excesses are less than half a spacing. Nearest rounding maps both losses back to t. Rounding the bound outward preserves the distinction. The proof also requires an allowance for any error in the final arithmetic.

Run `quad_fold.py --budget` with the four-word reducer. Each row includes the adjacent smaller and larger d on NumPy and compiled CPU JAX, giving 24 cases. Every accepted logit must meet the exact cutoff. The power-of-two cases at and below t must succeed, so refusing every input cannot pass. The comparison covers a single routed reaction.

<a id="periodic-export-spacing"></a>

### A limit on the precision of the exported mean

Start with zero deficit in a 1.25 µm³ box. Withdrawing 300 zmol gives a mean deficit of exactly 240 µM. The spectrum stores a coefficient that the reader divides by √1.25. [Lean proves](claims/periodic-cube-mass.md) that even an exact division cannot recover 240 µM within 10⁻¹⁴ µM from any single binary64 coefficient. The whole acceptable interval lies strictly between two adjacent multiples of 2⁻⁴⁴. Extra precision in the running sum alone cannot remove this final rounding error.

[The export check](checks/periodic_cube.py) brackets the coefficient with exact fractions and identifies the closer neighbor by squaring the midpoint. It checks the exported coefficient and the separate meter in all three modes. The audit should accept the nearest coefficient and reject a 10⁻⁶ perturbation to either quantity separately. This test leaves the internal mass budget unchanged.

The meter has its own output rounding. With a 1.125 µm³ box, the same 300 zmol withdrawal gives 800/3 µM. [The nearest binary64 reading](CellsProofs/Tissue/PeriodicContact.lean#L209) differs by at least 2⁻⁴⁴/3 µM, about 1.895 × 10⁻¹⁴ µM. The `--meter` check computes the rational mean, checks both neighbors and requires the audit to accept the nearest reading and reject a planted error. Checking internal accuracy at a finer resolution requires access to the compensation term.

<a id="periodic-meter-midpoint"></a>

### Two answers can straddle a rounding midpoint

A meter returning one binary64 value answers a different question from an audit of the internal sum. Let x be the exact mean, z the internal estimate, r the nearest reference word and m a nearest word to z. [Lean proves](CellsProofs/Tissue/PeriodicContact.lean#L227) that if |x − z| ≤ e then |x − m| − |x − r| ≤ 2e.

This bounds the extra absolute error of the report. It does not certify the internal error from the reported word. At 512 µM, consecutive words going upward differ by 2⁻⁴³ µM, more than the 10⁻¹⁴ µM audit tolerance. The [midpoint identity](CellsProofs/Tissue/PeriodicContact.lean#L242) gives two controls.

| Box volume (µm³) | Withdrawals (zmol) | Exact mean relative to 512 + 2⁻⁴⁴ µM | Nearest word, ties to even (µM) |
| ---: | --- | ---: | ---: |
| 9/8 | 544, 32 + 9 × 2⁻⁴⁷ | Exactly at midpoint | 512 |
| 1 | 512, 2⁻⁴⁴, 2⁻⁹⁷ | 2⁻⁹⁷ above midpoint | 512 + 2⁻⁴³ |

In the first case either word is equally close. In the second, losing the last withdrawal and rounding down costs just 2⁻⁹⁶ µM of extra absolute error. At exactly 512, moving up one word costs the entire 2⁻⁴³ µM. A uniform one-word allowance would hide the last error.

[`periodic_cube.py --midpoint`](checks/periodic_cube.py) checks seven histories in both orders and all three CPU modes. Each row compares the reported mean with the exact rational answer rounded once, repeats the audit with only the meter corrected, then plants a wrong reading. [D567 results](#d567-periodic-mass)

### What the stored words can resolve

The [single reading](CellsProofs/Tissue/PeriodicContact.lean#L258) 512 µM is nearest to both 512 and 512 + 2⁻⁴⁵ µM. Those two targets are more than twice 10⁻¹⁴ µM apart. No reconstruction from this reading alone can certify that tolerance in both cases.

Even [two unscaled binary64 words](CellsProofs/Tissue/PeriodicContact.lean#L290) have a limit. In a unit cube, the withdrawals 2⁶², 256 and 2⁻⁴⁵ zmol give an exact total at least 2⁻⁴⁵ µM from any such pair. The bound is attained by retaining the first two terms. It is independent of summation order. This is an extreme input, included to identify where an absolute tolerance requires a restricted range or more precision.

The `--inventory` check decodes both saved uptake words as exact fractions. The `--meter-reference` check gives the audit each neighboring word for histories just above a binary midpoint. [D567 results](#d567-periodic-mass) separate the two questions.

<a id="periodic-initial-balance"></a>

### Account for the initial inventory before rounding

A separate problem arises when an initial deficit cancels the withdrawal history. In a unit box, start at 512 µM and use signed withdrawals [−512, x] zmol. The final mean is x. If 10⁻¹⁴ < x < 2⁻⁴⁵, rounding the history subtotal to nearest binary64 yields −512. Adding 512 afterward gives zero. [The proof](CellsProofs/Tissue/PeriodicContact.lean#L187) needs no rule for ties.

The `--initial` check uses 2⁻⁴⁶, the tie at 2⁻⁴⁵ and one full spacing at 2⁻⁴⁴. It derives the reference with exact fractions including the initial inventory, then checks the solver and audit separately. The audit must accept the correct output and reject a fabricated zero in both readings. The explicit matched case puts both transfers on the peers. An export allowance cannot repair a reference that already lost the residual.

<a id="d564-switch"></a>

## 26 December 2026 · Motor switching and swimmer motion

[Engine D564](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) and the [drivers](https://github.com/Eidosoma/Cells/tree/d59f80c3babb78ec4aa75592962f26f585229cb4/lean/checks) came from clean snapshots. D565 retained those engine sources. All 28 new theorems built with the pinned Mathlib and used only standard Lean axioms. The [replay commands](docs/CPU_REPLAYS.md#replaying-the-d564-checks) exercise the CPU reference functions and host input checks. Device execution, random streams and quantitative fits to swimming experiments remain separate.

### Hook D at fixed ring inputs

[SwitchRing.lean](CellsProofs/Transport/SwitchRing.lean) treats the two marked exits, the conditional redraw and the site transfer separately. Let f and r be the rates into and out of state 1. At fixed occupancy the stationary fraction is f/(f+r). If both rates are reconstructed from a single trace's bias and reversal frequency, substituting them recovers the bias identically. That calculation supplies no independent evidence for microscopic equilibrium.

[The switch replay](checks/switch_ring.py) passed in 3.39 s.

| Check | Result |
| --- | --- |
| Mark decisions and imposed tokens | 96 cases agreed, including disabled rates and exact threshold draws. The imposed tokens check replay only. |
| Bias and heat | 48 midpoint proposals at an 8/s ceiling recovered fractions 0.2, 0.5 and 0.8 for (f,r) = (1,4), (2,2) and (4,1) per second. All three same-input cycles cancelled exactly. Entering at (1,4) and leaving at (4,1) gave −ln(16) kBT. Only the switch bit returned to its starting value. |
| Dwell survival | For one fixed exit rate r, independent marks on Poisson proposals give exp(−rt). All 18 sums using the measured acceptance fractions, 70-digit arithmetic and 0 to 127 proposals at 0.1, 0.5 and 1 s agreed within 10⁻⁶⁰. |
| Conditional redraw | 112 choices bracketed the Gibbs threshold by 10⁻¹² across seven bound counts, both initial states and both direction bits, with and without direction coupling. Heat is kBT times the change in log weight. |
| Occupancy step | All 2,182 accepted transfers between empty and occupied-unbound sites preserved 34 total copies and the bound count. All 134 refusals left the state unchanged. Both zero policies were tested at 0.125 µM per copy. |

The site test compares the empty-site complement to the sum of occupied-unbound and bound counts. For heat it evaluates the ideal endpoint energy directly at 70 digits, taking x(μ + ln x − 1) to be zero at x = 0. Maximum absolute heat error was 1.65 × 10⁻¹⁹ pJ. This step uses smooth concentrations, whereas Hook C's discrete sites include a factorial term.

<a id="d564-logs"></a>

### Finding for Main · Finite rates can have an unrepresentable quotient

The [Hook D verifier](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4883) and [Hook C verifier](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L3177) divide before taking logs. For (2⁻¹⁰²², 8) the reciprocal quotient overflows. For (2⁻⁵⁴⁰, 2⁵⁴⁰) the forward quotient rounds to zero. All inputs are normal positive binary64 numbers. The corresponding absolute log differences are about 710.476 and 748.599.

The `--limits` run exited 1 in 0.73 s. It checked each extreme pair in both orders, plus (1,1) and (4,1). It compared each valid table to a planted 0.25 error. The mark fault preserved cancellation on a round trip.

| Verifier | Expected decisions | Valid tables refused | Math domain errors |
| --- | ---: | ---: | ---: |
| Switch marks | 6/12 | 2 | 4 |
| Discrete jumps | 8/12 | 2 | 2 |

Of six exceptions, three involved valid inputs and three involved planted faults. No corrupted table was accepted. The failure occurred before simulation. On positive pairs, ln f − ln r avoids the quotient range limit. Keep the existing checks for zero rates. The [logarithm claim](claims/switch-rate-logarithm.md) retains a failed numerical check until a published fix passes these controls.

<a id="d564-pivot"></a>

### Hook B force balance, power and pose

[StokesPivot.lean](CellsProofs/Transport/StokesPivot.lean) splits shaft power into viscous loss and spring storage under the direct or mask-averaged pivot equations. The spring may release energy. The [CPU replay](checks/stokes_pivot.py) derived the body map and reduced axial resistance from one positive definite 7 × 7 matrix with two body and five shaft coordinates. It checked the unreduced force and torque, reconstructed loads, flux equation and power, including the change in stored energy. Supplying unrelated maps would remove the force-free guarantee.

All 256 solves passed across 32 active masks, two coupling modes, rigid and compliant hinges, and drives −2 and +6 at a 2 ms step. Maximum absolute residuals were 5.56 × 10⁻¹⁶ in the fixture's scaled body equations, 1.43 × 10⁻¹⁴ s⁻¹ for flux, 2.55 × 10⁻²¹ pJ/s for power and 5.17 × 10⁻²⁶ pJ for step energy.

For 80 poses on a 1 µm path, a homogeneous matrix exponential supplied the exact helical reference. The midpoint option used the half-time heading. Maximum frame entry error was 1.04 × 10⁻¹⁴ and maximum position component error was 4.14 × 10⁻¹³ µm. Four additional small-turn probes passed an absolute 10⁻¹⁰ µm bound. At 10⁻⁶ rad the transverse component was 5.0004445 × 10⁻⁷ µm against 5.0000000 × 10⁻⁷ µm from 2 sin²(θ/2)/θ. The 8.89 × 10⁻⁵ relative error applies only to that tiny component. The combined mechanics and travel run took 1.72 s.

<a id="d564-motor-data"></a>

### What the six experiments establish

The [measurement records](checks/data/motor_switch_swimming.json) give sample sizes, uncertainty and panel locators for [three pairs](WET_LAB_EVIDENCE.md#pair-motor-signal-bias). We interpret state 1 as clockwise for the direction comparison.

* **Direction agrees.** [Scharf et al., Figs. 2–3](https://doi.org/10.1073/pnas.95.1.201) found rising clockwise bias near 14 µM total active CheY variant. [Yamakoshi et al., Fig. 7B](https://doi.org/10.1126/sciadv.aea7305) fitted a midpoint of 2.6 ± 0.097 µM (SE) against a CheY-P estimate from FRET before serine. Sustained counterclockwise rotation helped justify the latter assay's zero anchor. The concentration scales differ.
* **Dwell shapes differ.** In the 0.45–0.55 clockwise bias group, [Korobkova et al., Fig. 1](https://doi.org/10.1103/PhysRevLett.96.058105) found peaked intervals. [Bai et al., Fig. 4B](https://doi.org/10.1126/science.1182105) found approximately exponential intervals between complete switches. The first preparation used a filament bead with about 0.1 s effective resolution. The second used a truncated filament and dual thresholds at about 1 ms resolution. No shared clamp on signal or load establishes a comparable single exit rate.
* **Mechanical power remains open.** [Darnton et al., Table 2](https://doi.org/10.1128/JB.01501-06) measured body and bundle rotation and speed in the same cells. Mean bundle rotation fell from 131 to 67 Hz with methylcellulose while mean speed went from 29 to 31 µm/s. Body direction relies on torque balance. [Lisevich et al., Fig. 2d–e](https://doi.org/10.1038/s41467-025-56980-x) used separate population movies for rotation and translation. Neither study independently measured the simultaneous shaft load, viscous loss and hinge storage.

<a id="d564-modifiers"></a>

## 26 December 2026 · Receptor activity and discrete site transfers

We replayed [D564](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) with [these two drivers](https://github.com/Eidosoma/Cells/tree/7ecae5ee54704d8d5bf0ea5bb59d7a3998e5b843/lean/checks). Both snapshots were clean. All 16 theorems built with the pinned Mathlib and only standard Lean axioms. [Reproduction commands](docs/CPU_REPLAYS.md#replaying-the-d564-checks) include both failing tests.

### FR-89 signed scores and weighted activities

[CollectiveActivity.lean](CellsProofs/Chemistry/CollectiveActivity.lean) extends the GARD grid argument to signed partial sums. On a common binary grid, start at zero and require the sum of absolute input ticks below 2¹⁰⁶. Each term must already fit a binary64 word. With finite nearest rounding and error-free TwoSum, the two words then represent the exact sum in every order. This bound is sufficient. Forming products, dividing by the scale and rounding the final response are separate operations.

[The driver](checks/collective_activity.py) used five terms in all 120 orders, with zero padding to 16 and 17 terms to exercise both the unrolled reduction and the JAX scan. Each layout also had two signed controls with nonzero low words. We compared the sum of both output words to a rational reference. NumPy and compiled CPU JAX gave identical bits for the pairs, including the misses.

| Terms in ticks | Exact orders at each width and on each backend | Net rate in the listed order |
| --- | ---: | ---: |
| 2¹⁰³, 2⁵², 1, −2⁵², −2¹⁰³ | 120/120 | 0.146211715726 fmol/s |
| 2¹¹⁰, 2⁵⁵, 1, −2⁵⁵, −2¹¹⁰ | 72/120 | 0.100000000000 fmol/s |

**Finding for Main.** Both rows have exact score 1. For the second row, the low word at the third addition rounds 2⁵⁵ + 1 to 2⁵⁵. The last two terms then leave zero. The parsed single-team route uses unit sensor concentrations, A = 1 and B = 0.5 mM, unit saturation scales and shared denominator 2.5. The activation goes from 0.73105858 to 0.5, and net flux is activation divided by five. Assigning cancelling terms to adjacent sensor slots restores the expected rate. This changes which equal-concentration sensor carries each coefficient. Dictionary insertion order was fixed. The stress case exceeds the proved bound and establishes a range limit for accepted inputs. An exact fallback for wide signed sums or a declared precision limit would address it.

The separate [weighted log check](checks/collective_activity.py#L79) passed all 25 entries on each backend against 80-digit arithmetic, with maximum absolute error 4.45 × 10⁻¹⁶ or less. It retained a positive log near 1.11022 × 10⁻¹⁶ under a dedicated relative check. Zero-weight channels were excluded. Active and inactive sums add to the total weight, which equals one for normalized abundance rows.

<a id="d564-jumps"></a>

### Hook C jump and continuous energy

[DiscreteJump.lean](CellsProofs/Chemistry/DiscreteJump.lean) separates integer copies z from a positive continuous remainder y = x − qz. Moving one copy at quantum q µM changes x by the same signed quantum. The continuous remainder stays fixed. The factorial term contributes ln(qz) at the old source count and ln(q(z + 1)) at the old destination count. Signed event heat and continuous secant heat add to the initial minus final site energy. Cofactor and bath contributions require their own entries.

[The CPU reference](checks/discrete_jump.py) passed **128/128** closed two-site paths. We crossed two quanta, four initial copy pairs, midpoint and RK3/Simpson integration, a fixed or evolving continuous pool and four hazard choices. There were 48 paths without jumps, 48 with one and 32 with two. The comparator replayed the event log and computed endpoint energies using exact integer factorials and 70-digit decimal logarithms. Maximum errors were 5.75 × 10⁻¹⁹ pJ for total closure and 8.39 × 10⁻²⁰ pJ for jump heat. The smooth reversible pair has an exponential solution. Maximum remainder errors were 1.40 × 10⁻⁸ µM for midpoint and 2.05 × 10⁻¹¹ µM for RK3/Simpson over 1/512 s. No CUDA device execution was performed.

<a id="d564-copy-audit"></a>

### Hook C study audit

**Finding for Main.** [Four of six controls](checks/discrete_jump.py#L164) gave the expected decision on the verified minimal swimmer with evolving remainders. In each test we held total concentrations, reaction extents, cycles and heat fixed at the no-change endpoint. We varied only the final copy record relative to its control.

| Planted record | Expected | Study audit | Maximum world residual |
| --- | --- | --- | ---: |
| Two unchanged controls | Accept | Accepted both | 0 pJ |
| Missing copy array | Refuse | Refused | 0 pJ |
| One lost copy away from the energy equality | Refuse | Refused | 2.50 × 10⁻⁹ pJ |
| Swap slots 0 and 4 across disconnected groups | Refuse | Accepted | 5.42 × 10⁻²⁰ pJ |
| Lose one copy at equal energy | Refuse | Accepted | 5.42 × 10⁻²⁰ pJ |

Every channel transfers one copy within its connected component. The swap changes component totals (1199, 1200) to (1200, 1199). Global count and energy cannot detect this swap at equal concentrations. In the loss case x = (1 + a)q, where (1 + a) ln(1 + a) − a ln a = 1 at a ≈ 0.54221142. Lean proves a positive root exists and the zero- and one-copy energies coincide there. Tightening the energy tolerance cannot fix either ambiguity.

Compare initial and final integer sums for each connected component of the undirected source/destination graph in study mode, including isolated slots. Use a wide accumulation type and reject out-of-range counts before summing. The test demonstrates a gap in endpoint validation. It supplies no evidence of a spontaneous copy error during device execution.

<a id="d564-receptors"></a>

### What the receptor measurements support

[Li and Hazelbauer](https://doi.org/10.1073/pnas.1415184111) found 0.15 ± 0.02 residual kinase activity in an aspartate saturation fit with 66.7% Tar. A simple rule leaving the Tsr fraction fully active predicts 0.333. [Neumann et al.](https://doi.org/10.1038/emboj.2010.224) measured near cancellation of opposite, approximately equipotent stimuli in intact cells. Both read pooled responses. The component activities within a mixed population remain unmeasured. The first result challenges independent receptor switching by abundance alone. FR-89 can couple team scores before averaging.

[Lai and Hazelbauer](https://doi.org/10.1128/JB.187.15.5115-5121.2005) and [Lan et al.](https://doi.org/10.1038/msb.2011.8) independently observed increased Tar methylation after attractant addition using different ligands and backgrounds. [Toews and Adler](https://doi.org/10.1016/S0021-9258(17)37715-3) paired receptor label loss with increased volatile product on withdrawal. Different denominators and normalized lanes leave absolute copy conservation and per-event free energy open. [Assay data and limits](checks/data/receptor_modification.json)

<a id="d563-quinol"></a>

## 25 December 2026 · Quinol oxidase at zero net turnover

On [D563](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b), the D561 machine passed **52 load settings and 90 vesicle cases**. Each vesicle was evaluated on NumPy and compiled CPU JAX in float64. The [eight proofs](CellsProofs/Chemistry/QuinolOxidaseMachine.lean) use the existing [four-electron law](CellsProofs/Chemistry/RespiratoryQuinone.lean) and only Lean’s standard axioms.

Let h be outward proton equivalents per O₂, r the free Q/QH₂ ratio and β = F/(RT). Voltage and ΔpH are N minus P. At positive capacity, zero turnover means

**b + 2 ln r + h (ln(10) ΔpH − β V) = 0**, where b = 2(μ°Q − μ°QH₂) − μ°O₂ + ln(c°/[O₂]) in RT units.

This equation fixes one positive r for every h, including zero. For h = 0 it either holds at every voltage and pH or fails at every voltage and pH. For positive h it can instead be solved for V or ΔpH. Changing c° requires the matching shift of every standard potential.

The [driver](https://github.com/Eidosoma/Cells/blob/edc4adcb83d1cfabbd72f64ebe2c5a92030542da/lean/checks/quinol_oxidase_machine.py) summed the five signed chemical rows at 60 decimal digits, with the engine’s declared standard potentials as inputs and RT/F from the elementary SI constants. It checked 13 proton counts at two voltage and pH settings and two references (1 and 1,000 mM). All 52 ratio results, 48 voltage results, 48 ΔpH results and eight expected refusals passed. Bounds were 2 × 10⁻¹³ relative for the ratio, 10⁻¹³ V and 10⁻¹² pH units.

At 310 K with 1.4 mM QH₂, 0.6 mM Q, 0.2 mM O₂ and free pH 7.4 / 7.0, the E. coli bo₃ and bd-I settings stalled at −355.447 and −735.498 mV respectively. The other two presets used **synthetic** standard potentials to keep both gross rates resolvable and avoid assigning ubiquinol thermodynamics to a menaquinol preparation. All four presets specify stoichiometry only.

| Change from the reference stall | Cases | Observed direction |
| --- | ---: | --- |
| None | 18 | Zero within tolerance |
| Halve Q | 18 | Forward |
| Double Q | 18 | Reverse |
| Double Q and quadruple O₂ | 18 | Zero within tolerance |
| Raise outside pH by one and lower V by 61.51064 mV | 18 | Zero within tolerance |

All cases used the machine builder, its initialized potential and the stage read of free protons. Each preparation used two reference concentrations with and without rapid binding. Alternative oxidase also used the separate rapid proton buffer. Each active pH control used the ΔpH helper to set the new outside pH. The neutral control explicitly set outside pH to 8. Checks covered the gross rate ratio, net rate, material and charge rows and nonnegative heat at a clamped state. The largest absolute error in ΔG/RT was below 7.81 × 10⁻¹². At stall, |J|/J⁺ stayed below 7.81 × 10⁻¹² against a 10⁻⁹ limit. The driver took 73.12 s including compilation. These comparisons do not test full trajectories or GPU execution.

<a id="d563-bd-pulses"></a>

### What the oxygen pulses establish

[Three primary records](checks/data/quinol_oxidase_machine.json) support outward proton release in the E. coli cytochrome d pathway. [Miller and Gennis](https://pubmed.ncbi.nlm.nih.gov/2414286/) report 0.6–1.2 H⁺ per oxygen atom in vesicles and 1.7 ± 0.2 after correcting for orientation, equivalent to 3.4 ± 0.4 per O₂. [Verkhovskaya et al.](https://doi.org/10.1016/S0021-9258(18)42076-5) report about one H⁺ per electron at acidic to neutral pH in Fig. 7A with the upstream proton-translocating enzyme inhibited. The two teams measured different samples. Gennis supplied the strains for the later study. The older cytochrome d designation limits isoform specificity.

[Borisov et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3198357/) isolated the bd-I contribution in Fig. 3A and obtained 1.00 ± 0.07 H⁺ per electron, equivalent to 4.00 ± 0.28 per O₂. There were 12 measurements across two preparations. This study shares authors with both earlier reports. The four-equivalent setting represents charge separation by chemistry on opposite sides. None of these experiments measured the voltage, ΔpH or Q/QH₂ ratio at a turnover reversal.

<a id="d563-replay"></a>

### D563 checks after the D557, D558 and D561 changes

The four [D556 comparisons](#d556-pressure) produced byte-identical JSON on D563 using the [same drivers](https://github.com/Eidosoma/Cells/tree/1c5f9562c5c5d853262281851e0407fe9914bb21/lean/checks). This includes the pressure restart, all 32 membrane expansions, 576 modifier cases and the saturation, spectrum and heat controls. The two focused engine tests for compensating weights and refusing invalid membrane states passed. The latter emitted two overflow warnings under deliberate extreme inputs, in the bulk energy and material magnitude calculations.

The [growth cap](checks/cell_growth_accounting.py) matched 60 decisions and 60 fractions. The [division driver](checks/moving_slot_division.py) passed 16 paired events, 48 rotor decisions and 32 precision cases. Five arithmetic modes each matched the exact floor on all 6,607 inputs. An ordinary rounded multiply followed by flooring missed 1,193. The longer window and live-session checks retain their [D534 results](#d534-division). All D563 runs used a clean CPU snapshot with float64 enabled and the compilation cache disabled.

<a id="d556-pressure"></a>

## 24 December 2026 · Pressure changes at an observation or checkpoint

On [D556](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5), a closed tetrahedral membrane completed two pressure pulses. **The final pressure was zero and the accumulated control work was +0.0008143852150313 pJ.** The volume changed between switches. All seven observations matched the pressure schedule, energy, volume, peak force and work references. Restarting at the first return to zero reproduced the four rows from that instant through the final switch exactly.

For pressure difference p and volume V the pressure energy is −pV. While p is held, the contribution from motion is −p ΔV. At a switch from p to q, the work is −(q − p)V at the volume just reached. A pulse returning from q to p therefore contributes (q − p)(V₂ − V₁). The [Lean proof](CellsProofs/Tissue/MembranePressure.lean) sums the two contributions over any finite sequence and shows why a repeated observation at the same pressure adds no work.

| Pulse (pJ/µm³) | Volume at onset (µm³) | Volume at release (µm³) | Net work (pJ) |
| --- | ---: | ---: | ---: |
| 0 → +0.25 → 0 | 2.66666667 | 2.66927253 | +0.000651466 |
| 0 → −0.125 → 0 | 2.66927253 | 2.66796917 | +0.000162919 |

The [CPU driver](https://github.com/Eidosoma/Cells/blob/5d7c316122ad71a1f10492c4e69a1f205c0e758b/lean/checks/membrane_pressure.py) uses the accepted positions and computes volume from a single tetrahedral determinant. Its four analytic volume gradients give the force magnitudes independently of the engine’s mesh geometry and differentiation. There was no solute or elastic energy. With a step of 1/1024 s, the switches occurred at steps 1, 3, 4 and 6. The restart began at step 3. Every deliberately repeated work increment exceeded the allowed error.

The maximum work error was 1.67 × 10⁻¹⁶ pJ or less. The tolerance was 256 binary64 epsilons times cumulative absolute jump work. The other three scalar comparisons used the same relative tolerance and zero absolute tolerance. Peak force errors were zero. The replay took 50.67 s including compilation and restart. This checks the accounting at the recorded positions. It leaves the time evolution of a physical membrane open.

### Other D556 checks

- The [32 expansion cases](checks/coupled_membrane.py), [576 reaction modifier cases](checks/reaction_modifiers.py) and [FR-89 rate, spectrum and mixed heat controls](checks/saturable_reaction.py) produced byte-identical JSON to the [D552 replay](#d552-replay) in 11.56, 6.16 and 16.32 s respectively. The separate five-mode range results remain pinned to D552.
- All nine selected engine tests passed in 144.14 s. Five [M2 tests](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_coupled_membrane_transport.py) include sorted snapshot reload, pressure changes, checkpoint tampering and seam duplication. The deliberate overflow and refusal test emitted two overflow warnings and an invalid subtraction warning. The four FR-89 tests cover [dictionary order and observation finiteness](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions.py#L2448), [modifier composition](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L2074) and [cycle closure](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_refusals.py#L3189).
- The [inventory](registry.json) still contains 75 laws and 40 operators. The continuum field and local species reaction operator source lines moved since the previous published Lean export. The two M2 claims are about a model, so both appear in the global catalog. All four pressure theorems use only Lean’s standard axioms.

The [replays](docs/CPU_REPLAYS.md#replaying-the-d556-checks) use CPU float64 with the compilation cache off. The GPU and hybrid execution paths have separate evidence in the engine project.

<a id="d552-replay"></a>

## 24 December 2026 · Membrane expansion, reaction gates and field sampling on D552

On the [published engine](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb), **all six incorrect box samples from D540 cleared**. Two existing extreme-depletion checks still miss exact endpoints. All comparisons below used the same clean engine snapshot with CPU float64 and the JAX compilation cache off. The [new drivers and proofs](https://github.com/Eidosoma/Cells/commit/c24f6d0ae5017b98949a9e7091f5d8cc81a6fc69) cover the M2 model and the FR-89 modifier path. [Replay commands](docs/CPU_REPLAYS.md#replaying-the-d552-checks)

### Expansion of a closed membrane

Hold the amounts fixed while scaling every length by r > 0. The bulk volume grows by r³ and we assume the area assigned to each active vertex grows by r². In the ideal chemical energy this gives

**ΔG = −RT (3B + 2S) ln r**, where B and S are the bulk and surface totals in fmol. With force equal to the negative position gradient, the sum of position dotted with chemical force over vertices is **RT (3B + 2S)** in pJ. The [five theorems](CellsProofs/Tissue/CoupledMembrane.lean) include the oriented volume scaling and the derivative along this path.

The [M2 driver](checks/coupled_membrane.py) used regular and stretched closed meshes, each with 12 active vertices and two padding slots. At 310 K it translated and scaled the meshes by factors ½, 1, 1⅛ and 2. Each geometry carried either no solute, 1 fmol in the bulk, 1.40625 fmol on the surface or both. The independent reference used only those amounts, the gas constant, temperature and the imposed length ratio. NumPy and compiled CPU JAX evaluated both the change in full chemical energy and the direct geometric change. Subtracting the empty-mesh force isolated the chemical contribution to the compiled gradient.

All 32 cases passed in 10.64 s. Maximum absolute errors were 3.56 × 10⁻¹⁵ pJ for energy and 7.11 × 10⁻¹⁵ pJ for the force moment. The largest net chemical force was 3.25 × 10⁻¹⁵ pJ/µm or less. The allowance was 512 binary64 epsilons times RT(B + S), with the net force multiplied by r µm. Omitting the surface term failed all 16 surface-bearing cases. This checks the position step at frozen amounts. Work measured during vesicle expansion and the full transport trajectory remain separate questions.

### Reversible reactions with a common multiplier

The [modifier proof](CellsProofs/Chemistry/ReactionModifiers.lean) shows that multiplying both turnovers by the same positive factor preserves their ratio. Any nonnegative factor preserves the sign constraint on dissipation. A zero factor stops both turnovers at any affinity, so flux alone cannot identify equilibrium.

The [driver](checks/reaction_modifiers.py) composed power binding, precursor renewal and the motor release gate. At a binding concentration E in mM the reference multiplier was (E/0.5)³ × (3/2)² times either 0 or ½. Each backend evaluated E = 0, 0.25 and 1 mM, product-to-substrate ratios q = ¼, 1 and 4, both gate states, both denominators and shares 1 through 8. All 576 cases passed in 6.17 s. Net flux, gross turnovers and signed affinity matched to relative tolerance 3 × 10⁻¹³ with zero absolute allowance. All 192 enabled cases recovered the ratio 1/q within 2 × 10⁻¹⁴ relative error. In 256 of 384 disabled cases the affinity was nonzero. All four new modifier theorems and the five membrane theorems use only Lean’s standard axioms.

The [original FR-89 replay](checks/saturable_reaction.py) passed 768 active and 128 disabled observations in 14.02 s. The Jacobian agreed with the dense calculation. Both backends used +2.13334 × 10⁻⁵ pJ of stage heat when the endpoint share was −1.56789 × 10⁻⁵ pJ. The [range checks](checks/saturable_reaction_range.py) passed in 366.83 s. All six rate probes remained finite. All seven admission and six transfer cases agreed in NumPy and four CPU JAX compilation modes. The optional full composite runs retain their earlier record.

### Repaired sampling and remaining precision limits

The [same two boxes as on D540](#d540-box-contact) gave 1 and 2 mM with both volume factors equal to one in all 16 [field events](checks/box_contact.py) (71.64 s). This covers NumPy and compiled CPU JAX, two mesh spacings, periodic and reflecting x boundaries, and total and increment storage. The separate 80 allocation and return checks used verified NumPy geometry on both backends (49.51 s). Maximum absolute balance error was below 6.08 × 10⁻¹⁸ fmol. All 60 [split and unsplit tick comparisons](#d540-field-clock) passed in 26.34 s and a separate control caught the planted opposing 2⁻⁵⁶ fmol errors.

| Prescribed depletion | D552 result |
| --- | --- |
| [Single port](checks/continuum_field_exchange.py) with `--fp64-boundary` | Exit 0 in 10.53 s. All nine cases matched the rounded debit, admission and energy reference. Three reached the exact target, five refused and one stored twice the target. |
| [Shared voxel](checks/overlapping_field_exchange.py) | Exit 1 in 18.63 s. The order and allocation checks passed. Both backends and both orders refused 3 × 2⁻⁵⁵ fmol and restored 1 fmol exactly. For mixed transfer CPU JAX returned one ULP above the rounded 0.95 fmol reference. |
| [Buffered return](checks/buffered_field_mixing.py) | Exit 0 in 24.08 s. Eight heat cases passed. The separate endpoint diagnostics showed the same four refusals at 3 × 2⁻⁵⁵ fmol and four successes at sixteen times that amount. |

The [ATP machine](checks/atp_synthase_machine.py) passed 30 configurations, 11 water checks and 11 limits in 29.27 s. A [separate engine test](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_atp_synthase_machine.py#L350) compared the default N-side pH with 7.4 explicitly. The stall pH differences agreed within 10⁻¹⁵. The resulting yeast vesicle had initial dimensionless affinity within 10⁻¹² of zero and absolute net flux at most 10⁻¹² times the forward turnover.

Seven existing engine tests passed in 183.97 s, covering that default, three physical box tests, two modifier tests and one membrane force and transport test. These are targeted CPU checks. GPU execution and recording are outside this replay.

<a id="d540-field-clock"></a>

## 23 December 2026 · Motor reversals and field accounting

**All 60 comparisons of split and unsplit ticks agreed.** Each comparison checks one field date for the same prescribed net transfers. The [driver](https://github.com/Eidosoma/Cells/blob/87d48d232f782a40693ff8502a09806664702c1d/lean/checks/field_clock.py#L87) ran on the [D542 engine](https://github.com/Eidosoma/Cells/commit/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42) with D540’s field clock. D543 left the engine and these tests unchanged. NumPy and compiled CPU JAX each ran three cases over ten ticks. Two ports shared a voxel twice and returned to their own voxels after each contact. Each voxel started with 2 fmol. The closed grid had no diffusion.

| Case | What the driver checked | Result on both backends |
| --- | --- | --- |
| Signed transfers, total storage | One step versus three steps of ¼, ¼ and ½ tick with signed transfers of 2, −3 and 2 times the net amount | Every port and voxel matched the exact balance |
| Same transfers, increment storage | Same inputs with the voxel changes stored separately | Identical field dates, transfers and balances |
| Trace transfers, increment storage | Opposite transfers of 2⁻⁵⁶ fmol before each contact | Each debit residual was zero. The largest retained correction was 2⁻⁵⁵ fmol |

The [reference](https://github.com/Eidosoma/Cells/blob/87d48d232f782a40693ff8502a09806664702c1d/lean/checks/field_clock.py#L72) uses exact fractions of the stored binary64 inputs. At each of 240 clean step completions it checks the two pending transfers, cumulative debits, cell amounts, voxel changes and the two words recording each port’s change when sampled again. Each tick lasts 10 ms. Exchange occurs every second tick. Splitting a tick preserves the schedule. A different kinetic trajectory can still give a different net transfer.

**Why check both ports individually?** In a separate control the driver erased the saved low words during the first contact. The two debit residuals were then +2⁻⁵⁶ and −2⁻⁵⁶ fmol through the final separation. Their sum was zero and the physical inventories were unchanged. This fault was introduced deliberately.

At the first tick the [scheduler](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/src/cells/execution/grid.py#L54) snapped the preceding binary64 value to 10 ms, refused a mark about 5 ps early and accepted one 20 ns early. Both storage modes on both backends consumed the remaining 20 ns before advancing the tick. All eight zero-duration and overshoot checks refused the step and preserved state.

The [ten Lean theorems](CellsProofs/Tissue/FieldClock.lean) cover accepted durations with interior sums outside the tick end tolerance, a final sum inside it and positive stride. Signed transfers telescope even when they change direction. On a common binary grid with finite, error-free TwoSum, the restaging error equals the sum of the rounding errors in the two low-word additions per update. It vanishes when those intermediate sums are representable. This is conditional arithmetic. The proofs do not guarantee that a device preserves subnormal values.

The [replay](docs/CPU_REPLAYS.md#field-clock-replay) exited 0 in 22.76 s with CPU float64 and the compilation cache off. Three existing engine tests passed in 158.61 s, covering [field variants](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/tests/unit/test_species_exchange.py#L7662), [repeated contacts and checkpoint controls](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/tests/unit/test_species_exchange.py#L7079) and [a compiled live motor reversal and disk restart](https://github.com/Eidosoma/Cells/blob/2b3d1fb7b14497d0dddf24c4d63466373ddd9d42/tests/unit/test_rotary_load_restart_part6.py#L882). The two-port driver prescribes the inner transfer. Biological rates and division remain outside this comparison.

<a id="d540-box-contact"></a>

## 22 December 2026 · Physical box contacts on D540

**Six of 16 field events accepted an incorrect sample.** On [D540](https://github.com/Eidosoma/Cells/commit/2f2c701acdf99239e70880a91f75c8ef619127bb), the [CPU driver](https://github.com/Eidosoma/Cells/blob/3da357690d672e4ad599ff17ef21bcea5adf5366/lean/checks/box_contact.py#L221) calls the field operator at time zero, with the state, controls and layout supplied at run time. Every NumPy case passed. Compiled CPU JAX passed two of eight. Total and increment storage gave the same verdicts. The three existing physical-contact tests in [the engine suite](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/tests/unit/test_species_exchange.py#L5961) passed in 29.18 s.

Two adjacent cubes of side 2 µm have centres at (1, 1, 1) and (3, 1, 1) µm in a 4 µm cube with zero origin. The cell-centred concentration in mM is 0.5 + 0.5 x with x in µm. The boxes touch without sharing volume. The expected samples are **1 and 2 mM**, both volume factors are one and the amounts are 0.008 and 0.016 fmol. The y and z walls reflect.

| Voxel side | x boundary | Compiled samples (mM) | Compiled volume factors | Voxels with positive weight per box |
| --- | --- | --- | --- | --- |
| 2 µm | Periodic | 2, 2 | 0.5, 0.5 | Both select voxel 1 |
| 2 µm | Reflecting | 1, 2 | 1, 1 | One each, correct |
| 1 µm | Periodic | 1.5, 2 | 0.125, 0.125 | 2 and 2 of 8 each |
| 1 µm | Reflecting | 0.75, 2 | 0.125, 0.25 | 1 and 2 of 8 each |

The [lower edge](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/numerics/continuum_grid.py#L1983) enters both the starting index and the overlap calculation. The [floor example](CellsProofs/Tissue/BoxContact.lean) illustrates a possible rounding mechanism. Multiplying the stored binary64 value of 10⁻⁶ by 500,000 rounds to 0.5. Subtracting 0.5 in a fused multiply-add instead leaves −3339/2⁶⁷. The floors are 0 and −1. This calculation alone cannot identify which operations a compiler fuses. The observed errors concern CPU field events. Effects on trajectories and other devices remain unmeasured.

**All 80 allocation and return cases passed with the NumPy geometry.** The [independent calculation](https://github.com/Eidosoma/Cells/blob/3da357690d672e4ad599ff17ef21bcea5adf5366/lean/checks/box_contact.py#L32) integrates exact rational intersections, including periodic images. It checks NumPy's geometric weights and supplies those slots to both NumPy and compiled CPU JAX. Five layouts × two grids × two backends × two declaration orders × two storage modes include a uniform field and a spatial gradient, with simultaneous uptake and secretion. Reversing the two ports preserved all scored values by port. The largest absolute material residual was 6.08 × 10⁻¹⁸ fmol or less. Component checks use 64 binary64 epsilons of relative tolerance and zero absolute tolerance. The balance allowance scales with gross transfer. Omitting the contact-to-voxel volume ratio in the coincident fine-grid control requests twice the available volume.

In the uniform 2 mM field, each adjacent 2 µm cube stages 0.016 fmol on either grid. The [proof](claims/overlapping-field-exchange.md#lean-proof) gives this result when the total demand fits in every voxel the box touches. In the unequal overlapping pair, the larger box instead gets 0.008 pL on the coarse mesh and about 0.00533 pL on the fine mesh. Resolving a more crowded voxel can change the allocation even with exact arithmetic.

[Replay commands](docs/CPU_REPLAYS.md#box-contact-replay) use CPU float64 with the compilation cache disabled. The allocation command exited 0 in 31.67 s. The event command exited 1 in 39.23 s. These are synthetic comparisons. The [paired donor measurement](WET_LAB_EVIDENCE.md#pair-overlapping-donors-field-budget) remains open.

<a id="d539-atp-synthase"></a>

## 22 December 2026 · ATP synthase machine on D539

On [D539](https://github.com/Eidosoma/Cells/commit/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328) the [machine replay](checks/atp_synthase_machine.py) passed 30 configurations, 11 boundary controls and 11 additional water checks in 22.86 s on CPU. The original review driver also passed its 30 configurations and 11 controls unchanged in 21.87 s. All nine discrepancies from the [earlier implementation](https://github.com/Eidosoma/Cells/blob/bf22408297195c9b54f425c1f7ac2b81450d9d38/src/cells/machines/atp_synthase.py) cleared. The [two engine tests](https://github.com/Eidosoma/Cells/blob/51a03e6bc1122f0f16cb0cb5eea5f3422fb9e328/tests/unit/test_atp_synthase_machine.py) passed in 44.06 s, including composite execution and restart.

The [machine declaration](../docs/library/cells/machines/machine.atp_synthase@1.md) selects existing cycle laws. We checked the species, sides, stoichiometry, held rows, charge and affinity share after building and parsing each tissue model. The four named preparations each ran with and without proton buffering under three settings spanning affinity shares 1, 3 and 8, two reference concentrations and held or finite water. Six additional cases compared the two water conventions at three protons per ATP.

The reference sums the signed chemical potentials at 60-digit precision using the engine’s standard potential table. We checked the initial membrane voltage and applied the engine’s free-proton read before evaluating the ATP row at the predicted stall and 1 mV on either side. All 180 evaluations across NumPy and compiled CPU JAX agreed on the root and direction within the stated tolerances. The largest absolute voltage-helper error was 2.78 × 10⁻¹⁷ V and the largest absolute affinity error was 1.08 × 10⁻¹¹ in RT units, below the 10⁻⁹ limit. These are initial-stage comparisons. The [biological stall shifts](#synthase-gear-stall) retain their separate results.

| Control | Result on D539 |
| --- | --- |
| Implicit water | The one-ATP builder now refuses 500 mM P-side water at a reference of 1000 mM. The explicit cycle stalls at −144.463 mV there. The implicit unit-water stall is −150.635 mV. |
| Balanced chemical loads | Both helpers returned zero at all three equal loads of ATP, ADP, phosphate and water, including 10⁻²⁰⁰ and 10²⁰⁰ mM, with unit proton activities and zero standard potentials. |
| Extreme proton ratios | Both voltage results were finite and within 10⁻¹² V of the signed-log prediction. These are arithmetic stress cases. |
| Capacity | The builder refused both unrepresentable products before emitting a population. |
| Water convention | At reference concentrations of 1 and 1000 mM, adding ln(2) to the standard water potential in RT units shifted explicit stall by −6.172 mV at fixed ΔpH or +0.10034 pH units at fixed voltage. Halving the water activity cancelled the shift. The implicit helpers ignored the extra potential. Five incompatible helper or builder inputs were refused. |

All four preparation records cite the [matching structures](#synthase-clamps). The shared description now distinguishes the central and peripheral stalks by lineage. Structural counts alone supply neither a measured coupling under load nor a turnover rate.

<a id="synthase-clamps"></a>

## 22 December 2026 · ATP synthase voltage, pH and structural references

The [clamp proofs](CellsProofs/Chemistry/ATPSynthaseMachine.lean) specialize the [active cycle](claims/atp-synthase-stall.md). Let C be the chemical cost of one ATP in RT units, including the scalar proton consumed on the N side. For h protons and a ATP per cycle, use V = V_N − V_P and ΔpH = pH_N − pH_P. At fixed free N-side proton concentration, either clamp locates the same stall.

- V = (RT/F) [ln(10) ΔpH − a C/h]
- ΔpH = [a C/h + FV/(RT)] / ln(10)

The proton gradient uses free concentrations. In a buffered compartment the stored amount includes bound protons. For positive concentrations in one unit, the log of the reaction quotient is ln ATP + ln Water − ln ADP − ln Pi − ln H_N + ln c₀. At unit water activity the two reference terms combine to give 2 ln c₀ in the implicit formula. Evaluating the sum avoids forming products of very small or large activities. This is an exact-real identity. Floating-point error still needs a separate check.

With the other chemical potentials fixed, implicit and explicit water give the same stall exactly when the extra water potential is zero. For zero standard water potential this requires unit activity. Holding water constant at another value still shifts the stall.

### What the four preparations establish

Counting c subunits gives an ideal H⁺/ATP ratio if every site carries one proton per turn and a turn makes three ATP. A fitted stall slope uses the change in driving force at zero net ATP rate. None of the following comparisons measures paired proton and ATP fluxes.

| Preparation | Structural count and ideal H⁺/ATP | Evidence from turnover |
| --- | --- | --- |
| Yeast mitochondria | [c₁₀](https://www.rcsb.org/structure/2XOK), 10/3 | [Petersen et al., Fig. 4](https://doi.org/10.1073/pnas.1202799109) fitted 2.9 ± 0.2 after correcting for uncoupled hydrolysis. |
| Bacillus PS3 | [c₁₀](https://www.rcsb.org/structure/6N2Y), 10/3 | [Soga et al., Fig. 3](https://doi.org/10.1073/pnas.1700801114) fitted 3.3 ± 0.1 using a recombinant enzyme with a truncated ε subunit. |
| Bovine heart mitochondria | [c₈](https://www.rcsb.org/structure/2XND), 8/3 | [Watt et al.](https://doi.org/10.1073/pnas.1011099107) resolved a ring. Effective coupling under load remains open. |
| Spinach chloroplasts | [c₁₄](https://www.rcsb.org/structure/2W5J), 14/3 | [Steigmiller et al., Fig. 3](https://doi.org/10.1073/pnas.0708356105) fitted 4.0 ± 0.2. [Petersen et al., Fig. 4](https://doi.org/10.1073/pnas.1202799109) reported 3.9 ± 0.3 in a separate series with overlapping authors. |

The common features are an α₃β₃ head, subunit a, a c ring, and central and peripheral stalks. In [PS3](https://doi.org/10.7554/eLife.43128) and [spinach](https://doi.org/10.1126/science.aat4318), γ and ε form the central shaft and δ belongs to the peripheral stalk. The b pair is b₂ in PS3 and bb′ in spinach. [Yeast](https://doi.org/10.1038/s41467-022-29893-2) and [bovine mitochondria](https://pmc.ncbi.nlm.nih.gov/articles/PMC2789756/) have a γδε shaft and a different peripheral stalk with one b. These structural assignments supply no kinetic constants.

The [two published load comparisons](#synthase-gear-stall) use the structural counts. The fitted ratios above are context only. The yeast and PS3 studies test different enzymes, and the original within-study scores stand.

<a id="d534-membrane"></a>

## 21 December 2026 · Membrane exchange and geometry on D534

All 76 cases passed on [D534](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3). The [original comparison driver](https://github.com/Eidosoma/Cells/blob/7ecad95d874fa0fc5b567392a36bd23dcb0b6fc9/lean/checks/membrane_surface.py) retained the D530 fixtures and tolerances. The [revised limits check](https://github.com/Eidosoma/Cells/blob/7653cfcf96017859a7a9660cab0374b55c2ef74b/lean/checks/membrane_surface.py) also scores the D532 rule for a positive flux into an empty receiver. Run the three sections with the [CPU settings](docs/CPU_REPLAYS.md#replaying-the-d534-checks).

| Section | Cases | Result |
| --- | ---: | --- |
| [Exchange](#fr69-exchange) | 40/40 in 15.72 s | Thirty half-steps accepted with nonnegative heat. All ten steps at the next float above the limit were refused with unchanged state. The total amount computed with `math.fsum` was unchanged. Maximum errors were 8.89 × 10⁻¹⁶ fmol and 8.89 × 10⁻¹⁵ pJ or less. |
| [Power and heat](#fr69-limits) | 12/12 in 23.11 s, repeated in 12.63 s | All eight positive-input host powers matched the log-difference reference. All four empty receivers gave positive infinity. All 24 NumPy and compiled CPU JAX half-steps had finite heat within 9.10 × 10⁻¹³ pJ of the reference. |
| [Closed geometry](#d526-geometry) | 24/24 in 6.76 s | The sphere, torus and two elongated meshes satisfied the same area, signed volume, angle deficit and bending bounds as on D530. The twofold stretch exercised 16 faces in the area blend. |

At y = 6 × 10⁻³⁰⁸ the two routes now report finite initial powers of 21,978.18 and 441,416.66 pJ/s for x = 24 and 480 respectively. At x = 480 the formerly refused binding and lateral steps release 1,205.996266 and 598.419867 pJ. At exactly zero, the infinite initial rate is compatible with finite heat over the interval. The [unit convention](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md#L18) now reads 1 fmol/µm³ = 1,000 mM.

As a negative control, the revised driver exited 1 on the frozen D530 engine. It reproduced all four positive-input power errors and four refused steps. It also detected all four incorrect empty-receiver readings that the original check left unscored. The original observations are [below](#fr69-limits).

The engine’s [membrane mechanics](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/tests/unit/test_triangulated_membrane_mechanics.py) and [exchange](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/tests/unit/test_volume_surface_exchange.py) suites also passed, five tests each in 30.35 and 49.38 s respectively. They cover folded normals, mixed-area bounds, pinched vertices and extreme scales. The Lean proofs cover the stated geometric and transport identities. General force accuracy and floating-point behaviour remain separate questions.

<a id="d534-division"></a>

## 21 December 2026 · Integer allocation and paired division on D534

The [published engine](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) passed the [D513 division cases](#d513-replay) and the [cutoff cases](#d513-rotor-products). The reference floors the rational product of the stored binary64 share and the integer count. A requested share of 0.3 stored as binary64 with ten rotors leaves two in the original slot.

| Section | Result | What the driver checks |
| --- | ---: | --- |
| `paired` | 16/16 in 9.66 s | Four charge and split settings × two storage modes × two backends. Each event checks both slots, for 32 slot outcomes. |
| `rotors` | 48/48 in 9.40 s | Event decisions and allocations with zero-rotor daughters allowed or forbidden. |
| `precision` | 32/32 in 9.33 s, repeated in 9.09 s | Eight cutoff inputs under both policies on NumPy and compiled CPU JAX. |
| `windows` | 2/2 in 151.48 s | At the float immediately below one half, the compiled runner refused division with two rotors on [4, 5] ms and split four into (1, 3). |
| `live` | 6/6 in about 8 min | The same two decisions held at 4 ms in fresh live sessions. With two rotors, shares of 0.25 and just below 0.5 both left the checkpoint object and event history unchanged on refusal. The four accepted allocations matched the exact counts at 6 ms, including (3, 1) just below a share of one. |

The [arithmetic sweep](https://github.com/Eidosoma/Cells/blob/7653cfcf96017859a7a9660cab0374b55c2ef74b/lean/checks/moving_slot_division.py) now calls the engine’s [floor helper](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/moving_slot_division.py#L2086) and scores the rounded product and correction sign separately. Across 6,607 inputs, flooring the rounded product alone missed 1,193 rational floors. The helper matched every floor in NumPy and in CPU JAX with neither input fixed, each fixed separately and both fixed. The revised sweep reproduced the original precision JSON byte for byte. The [proof](claims/moving-slot-rotors.md) assumes nearest rounding and a correct remainder sign at integer products. The sweep exercises those assumptions on sampled inputs up to 2⁵³ rotors.

In [paired division](#d512-moving-slot-charge), maximum absolute errors were below 2.78 × 10⁻¹⁷ fmol for intracellular stocks, 6.29 × 10⁻²⁷ C for slot charge and plate balance, 3.62 × 10⁻¹⁴ V for voltage, 1.19 × 10⁻¹⁶ pJ for capacitor energy and 8.50 × 10⁻²⁰ pJ for split work. Exterior stock changes agreed exactly. The [replay commands](docs/CPU_REPLAYS.md#replaying-the-d534-checks) use float64 on CPU.

<a id="fr69-limits"></a>

## 20 December 2026 · FR-69 instantaneous power and finite heat near an empty patch

The [limits replay](https://github.com/Eidosoma/Cells/blob/7ecad95d874fa0fc5b567392a36bd23dcb0b6fc9/lean/checks/membrane_surface.py) on [D530](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) exited 1 in 5.48 s. A fresh run of the [40 ordinary exchange cases](#fr69-exchange) and [24 geometry cases](#d526-geometry) with this driver reproduced both earlier JSON outputs byte for byte. The following stress cases exercise two different divisions in the code. Neither requires a subnormal initial amount.

The initial amounts in fmol are (bulk, patch A, patch B). Both routes use 310 K, the same 2 µm³ bulk, 1 and 3 µm² patches and a 0.25 s half-step. Binding uses (2x, y, 1) and scores patch A. The lateral-only case uses (1, x, 3y) and scores A to B. In both cases the selected flux is (x − y)/2 fmol/s. The stability products are 0.25 and 0.125 respectively, below the 0.5 maximum.

| x | y | Initial power per selected transfer, pJ/s | Reference heat over the step, binding / lateral-only in pJ | NumPy and compiled CPU JAX |
| ---: | ---: | --- | --- | --- |
| 24 | 6 × 10⁻³⁰⁶ | 21,835.74 | 54.093823 / 29.920993 | Both accept |
| 24 | 6 × 10⁻³⁰⁸ | 21,978.18 expected, host reports infinity | 54.093823 / 29.920993 | Both accept |
| 480 | 6 × 10⁻³⁰⁶ | 438,567.92 | 1,205.996266 / 598.419867 | Both accept |
| 480 | 6 × 10⁻³⁰⁸ | 441,416.66 expected, host reports infinity | 1,205.996266 / 598.419867 | Both refuse and restore every field |

**Power at the initial observation.** Four of eight positive-input comparisons passed. The [binding](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1634) and [lateral](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1651) readouts divide the one-way factors before taking a log. Their ratio overflows. The reference uses RT times flux times the difference of logs. When y is exactly zero, the four additional controls return zero power at nonzero incoming flux. Lean proves that the right-hand limit diverges. The original finite-power score excluded these boundary values. The [D534 replay](#d534-membrane) tests the subsequent reporting convention on both revisions.

**Heat and acceptance.** Twenty of 24 trials matched the independent rational amounts and 60-digit endpoint heat, including all eight trials starting at y = 0. The four failures all occurred in the last table row. The receiving increments were about 50.85 and 55.28 fmol. Dividing by the respective initial amounts 6 × 10⁻³⁰⁸ and 1.8 × 10⁻³⁰⁷ fmol overflows [before log1p](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L973). The NumPy trial heat was nonfinite. Both backends refused and restored the state byte for byte. The relative tolerance for finite rates, amounts and heat was 10⁻¹². Endpoint log differences avoid the extreme quotient. Small increments still benefit from log1p.

**Units.** One fmol/µm³ equals 1,000 mM. The [design note](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md#L18) and [module comment](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L15) reverse this unit equality. The numerical conversion from a concentration in mM to one in fmol/µm³ does multiply its value by 0.001, as used by the implementation.

<a id="fr69-exchange"></a>

## 20 December 2026 · FR-69 exchange on unequal patches

The [driver](https://github.com/Eidosoma/Cells/blob/7ecad95d874fa0fc5b567392a36bd23dcb0b6fc9/lean/checks/membrane_surface.py) ran against [D530](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) with NumPy and compiled CPU JAX in float64. Run `checks/membrane_surface.py exchange` with the [CPU settings](README.md#cpu-comparisons). All 40 half-steps matched the expected decision in 5.38 s.

One neutral species occupies 2 µm³ of bulk and two patches of 1 and 3 µm². The second patch scales both binding rates by one half. With equal numerical on and off constants, 4 fmol in the bulk corresponds to 2 fmol/µm³ or 2,000 mM. At equilibrium the patches hold 2 and 6 fmol. These are synthetic controls. The other cases exercise initially empty patches, net release, lateral spreading alone and stationary uniform surface density.

For each case the driver checks zero time, half the allowed duration, the limit and the next larger float. The limit is 0.5 s with binding and 1 s for lateral transport alone. All ten over-limit attempts refused and returned every state field byte-for-byte. Zero time and both equilibria also preserved the state. Every accepted amount retained at least half its initial value. Summing the three final amounts with `math.fsum` gave the initial total on every row.

The independent calculation applies the third-degree stability polynomial to the fixed linear generator using rational arithmetic. The largest amount error was 8.89 × 10⁻¹⁶ fmol or less against a 10⁻¹³ fmol limit. Booked heat was nonnegative and matched the 60-digit endpoint free-energy difference within 8.89 × 10⁻¹⁵ pJ against a 10⁻¹² pJ limit. This exercises the operator directly with the model’s initialized parameters. The proof assumes exact arithmetic and fixed geometry.

<a id="d526-geometry"></a>

## 20 December 2026 · Closed membrane geometry

The same [driver](https://github.com/Eidosoma/Cells/blob/7ecad95d874fa0fc5b567392a36bd23dcb0b6fc9/lean/checks/membrane_surface.py) with `geometry` passed 24 of 24 cases on [D530](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) in 6.21 s. Each backend evaluated a sphere, a torus and two elongated spheres at original size, after translation and after doubling all lengths plus translation. The first development set missed the transition between area rules. A twofold axial stretch added 16 faces inside that transition on every transform.

| Quantity in reduced units | Reference | Largest absolute error, rounded up |
| --- | --- | ---: |
| Area | Vertex sum against face sum and face sum against Heron areas scaled by length squared | 5.69 × 10⁻¹⁴ |
| Signed volume | Determinants about the origin scaled by length cubed | 1.14 × 10⁻¹³ |
| Total angle deficit | 4π for each spherical topology and zero for the torus | 6.13 × 10⁻¹⁴ |
| Bending energy | Same mesh before transformation, unit modulus and zero spontaneous curvature | 1.43 × 10⁻¹⁴ |

The absolute limit was 10⁻¹¹ for each comparison. Vertex areas and bending energies were positive. The checks cover the geometry and energy kernels. They leave force accuracy, dynamics and the continuum limit open.

<a id="mt1b-g5-inventories"></a>

## 16 December 2026 · Matrix and intermembrane charge at the two G5 initializations

The [combined charge comparison](claims/mitochondrial-combined-charge.md) passed on [D513](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465). The [driver](https://github.com/Eidosoma/Cells/blob/7a327ea4ced5b978a5b2a6ca85b3b37470cc9c28/lean/checks/mitochondrial_start.py) took 71 s on CPU. It solves the steady balances with Cells’ cycle laws and proton leak, then reads the saved R2 results for comparison. The [1 pM trace correction](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/validation/mitochondria/references_r2/README.md#L389-L392) matters. The original G5 check value 0.0851185587 used 1 nM traces.

The table gives charge equivalents in mol per litre of mitochondria. The matrix invariant includes the capacitor contribution with voltage measured from matrix to intermembrane space (IMS). The combined inventory adds the two compartments’ chemical row charges. The capacitor plates cancel. As in R2, the fixed buffer base contributes only a constant offset and is excluded.

| External phosphate | Matrix pH | Inner voltage (mV) | Matrix invariant | Combined inventory | Two compiled steps of |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 fM anchor | 7.141800 | 169.749562 | 0.08511897258 | 0.09597756760 | 10 ns |
| 10 mM start | 7.072757 | 194.705379 | 0.08511897258 | 0.09459266303 | 1 µs |

At 1 nM, 1 pM and 1 fM external phosphate the driver sets matrix pH to 7.1418. The last solve fixes the matrix invariant for the 10 mM start. Each initialization sets zero outer current and zero outer voltage separately. The largest inventory discrepancy across all four solves was 7.22 × 10⁻¹⁶ mol/L against a 10⁻¹² absolute limit. All 21 starting concentrations and the inner voltage agreed with R2 within 3.11 × 10⁻¹⁵ relative against a 10⁻¹⁰ limit. Reusing the anchor’s combined inventory at 10 mM misses by 0.001384905 mol/L.

Both CPU JAX runs used the public parser and normal binding guards, nine cycle populations, a proton leak, oxygen permeation and a conducting outer face with 11 mobile forms. The initial outer voltage magnitude was below 1.5 × 10⁻¹⁴ mV. Across six observations the largest combined charge change was 3.03 × 10⁻¹⁶ fmol of charge equivalents against a 3.11 × 10⁻¹⁵ allowance. Adding the outward transfers reconstructed by form name left at most 8.54 × 10⁻²² fmol. Omitting bound H and Mg from the receipts gave a spurious outward charge of 1.98 × 10⁻¹³ fmol at the final 10 mM observation.

The host rejected a 1 µs anchor step and restored every state field. Its initial material rate of 5.96 × 10⁷ s⁻¹ limits this step to about 16.8 ns. At the 10 mM start the declared kind bound of 100196.3 s⁻¹ rejects 10 µs before stepping. These checks cover initialization and two short steps per endpoint. The full ADP protocol, steady-state uniqueness and biological accuracy remain outside this result.

<a id="fr38-replacement-energy"></a>

## 16 December 2026 · Energy and residues at two producer replacements

The [replacement balance](claims/release-replacement-balances.md) now has a numerical check on [D513](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465). The [driver](https://github.com/Eidosoma/Cells/blob/60b66de44d31551504eb9f8ce3c6023eb3aff04c/lean/checks/release_replacement.py) ran in 58 s for both policies. It follows the one-cell R1 fixture for 180 s in compiled CPU JAX with 2 s steps. It repeats with machines returned at completion or held until detachment. The newcomer at 60 s has half the founder’s initiation rate. At 120 s the next newcomer restores that rate and brings 1.75 fmol of N instead of 2. The cell has fixed volume, neutral reacting rows and no external RNA transport.

A sample at the event time still shows the departing occupant. The next sample includes the new occupant’s first step. The driver therefore applies both operators’ event maps to the saved departure state, once in NumPy and once in compiled CPU JAX, and checks the removal, supply and generation counters against the next saved sample. Heat counters stay unchanged across the event itself. The two departed generations’ stage exits plus the last occupant’s exits recover the final counter exactly.

[Lean proves the reference conversion](CellsProofs/Chemistry/ReleaseEnergy.lean). The replacement operator prices mixing against 1 mM. For a gene row with standard potential μ°/RT at concentration c° expressed in mM, add RT (μ°/RT − ln c°) times the net incoming amount. Subtract the standard energy carried out in unfinished and attached residues. The driver also computes endpoint energies directly at 1 M using 65-digit decimal arithmetic.

| Maximum absolute difference | Returned at completion | Held until detachment |
| --- | ---: | ---: |
| Residue balance (fmol of residues) | 4.23 × 10⁻²⁰ | 1.17 × 10⁻¹⁹ |
| Event energy from incoming and outgoing rows (pJ) | 4.59 × 10⁻¹⁵ | 6.06 × 10⁻¹⁵ |
| Event energy from the converted mixing entry (pJ) | 6.29 × 10⁻¹⁵ | 6.60 × 10⁻¹⁵ |
| Cumulative standard energy outside the events (pJ) | 1.76 × 10⁻¹⁴ | 8.65 × 10⁻¹⁵ |
| Energy balance over the full trajectory (pJ) | 1.22 × 10⁻¹⁴ | 8.29 × 10⁻¹⁵ |

All eight event checks and 182 saved states passed. Entries above round up. Energy checks allow 2 × 10⁻¹⁰ times the sum of absolute terms. The material allowance is 64 × binary64 epsilon × 91 samples times that sum. Omitting either unfinished or held residues, or skipping the concentration conversion, failed at every event. The smallest planted energy error exceeded 4.66 × 10⁻⁵ pJ. This tests bookkeeping in the stated fixture. The partition of energy in a biological replacement remains unmeasured here.

<a id="d513-rotor-products"></a>

## 16 December 2026 · Rotor cutoffs after rounding

On [D513](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465), replaying `paired` (16/16) and `rotors` (32/48) with the [updated driver](https://github.com/Eidosoma/Cells/blob/8eec8e6a4c7cc9d4115dd5408700913e1a140cae/lean/checks/moving_slot_division.py) reproduced both [previous reports](#d513-replay) byte for byte. The shift by 10⁻¹² changes allocations even when multiplication is exact. Removing that shift leaves a separate choice about rounding.

Run the linked D513 version of `checks/moving_slot_division.py precision` with CPU JAX x64. For each row the [event kernel](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/moving_slot_division.py#L1414) runs on NumPy and compiled JAX, with zero-count daughters both allowed and forbidden. The table shows the retained count when allowed. Otherwise a zero count in either slot requires refusal. The exact column multiplies the stored binary64 share by the integer count using rational arithmetic.

| Count | Stored share from | Exact floor | Floor after binary64 multiply | D513 |
| ---: | --- | ---: | ---: | ---: |
| 2 | predecessor of 0.5 | 0 | 0 | 1 |
| 3 | 1/3 | 0 | 1 | 1 |
| 3 | successor of stored 1/3 | 1 | 1 | 1 |
| 3 | 2/3 | 1 | 2 | 2 |
| 10 | 0.1 | 1 | 1 | 1 |
| 10 | 0.3 | 2 | 3 | 3 |
| 100 | 0.58 | 57 | 57 | 58 |
| 4 | 0.5 | 2 | 2 | 2 |

D513 matches 12/32 under the exact stored-input convention and 24/32 under rounded multiplication. Eight cases miss under either convention. The remaining twelve differences depend on the chosen convention. For example, three times the stored approximation to one third is exactly 1 − 2⁻⁵⁴ and rounds to 1. A user intending the rational share 1/3 would expect one rotor. That intent cannot be recovered uniquely from a float.

For exact stored inputs let `p` be the rounded product, `e` the signed remainder (exact minus rounded) and `k = floor(p)`. [Lean proves](claims/moving-slot-rotors.md) that only `p == k` with `e < 0` requires decrementing `k`. The proof assumes that `p` stays within the count range and is at least as close to the exact product as any integer in that range, and that the remainder sign is reliable at integer products. The declared count cap is 2⁵³. Every integer up to that cap is representable in binary64.

The arithmetic section tests this rule with the existing [product and remainder helper](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/operators/cell_growth.py#L677) outside the event kernel. On 6,607 distinct count/share pairs near integer cutoffs, plain multiplication followed by flooring differed from the rational reference 1,193 times. The correction agreed on every pair in NumPy and four compiled CPU JAX modes (both inputs variable, either fixed, both fixed). These are deliberately concentrated edge cases. The test neither estimates their frequency in simulations nor certifies the helper on every input.

<a id="d513-numerical-recheck"></a>

### Rechecking the other five numerical flags on D513

Using the [same drivers](https://github.com/Eidosoma/Cells/tree/e8f7f02dca0246c5649f4ed64f526b980c1cdca1/lean/checks) and unchanged expectations, all five still reproduce.

| Comparison | Result and scope |
| --- | --- |
| [Flux slope](claims/ideal-flux-sensitivity.md) | `ideal_reaction_limits.py flux` passes 7/9. At equilibrium both standalone functions give derivative 0 while the operator and centered differences give 1 within 10⁻⁹. |
| [Binding feasibility](claims/binding-equilibrium-feasibility.md) | `binding_feasibility.py` agrees on 80 registered states. Five direct kernel classifications disagree at the release boundary. The tissue parser rejects the nonpositive initial H amounts tested. Reachability from a declared world remains open. |
| [GARD v1](claims/gard-pair-heat.md) | `gard_catalysis.py` still refuses two high-contrast cases. On the 2⁵⁴ case, [v2](claims/gard-cache-reversibility.md) returns forward and reverse factors of 2 and zero heat in `gard_cache.py`. |
| [Single-port depletion](claims/continuum-field-exchange.md) | `continuum_field_exchange.py` meets all nine rounded accounting and rollback expectations. Three recover the exact positive target, five refuse and one returns twice the target. |
| [Overlapping ports](claims/overlapping-field-exchange.md) | `overlapping_field_exchange.py` preserves port order invariance. Both orders lose a positive 3 × 2⁻⁵⁵ fmol remainder and roll back. The buffered control in `buffered_field_mixing.py` also rolls back and recovers the 16-fold larger endpoint on both backends. |

<a id="d513-replay"></a>

## 16 December 2026 · Live division and the D513 replay

[D513](https://github.com/Eidosoma/Cells/commit/80b91d5ee0bc65f462185403ebbfb09f0ee59465) added live division and changed the event operator and several test fixtures. The [D512 expectations and tolerances](#d512-replay) stayed fixed. Four JSON reports were byte-identical across the two engine revisions.

| Command under `checks/` | D513 | Comparison |
| --- | ---: | --- |
| `field_observations.py` | 98/98 | All six [field and replay checks](#d512-replay), including all 72 port orders and cap cases |
| `cell_growth_accounting.py --voxel-cap` | 60/60 | Five modes and both storage representations |
| `moving_slot_division.py paired` | 16/16 | [Charges, voltage, stocks and split work](#d512-moving-slot-charge) |
| `moving_slot_division.py rotors` | 32/48 | [The same 16 cutoff discrepancies](#d512-moving-slot-rotors) |

In a separate live check, the [division preflight](https://github.com/Eidosoma/Cells/blob/80b91d5ee0bc65f462185403ebbfb09f0ee59465/src/cells/execution/live_session.py#L4787) and the post-event state confirm both kinds of decision error. Start a fresh `LiveMotorSession` per case using `_msd_tier3_compiled_world(events=[], jit=False)` with the founder count set before parsing. Advance to 4 ms, call `divide_cell("cell_0", rotor_fraction=r)` with default area and volume shares and, on acceptance, advance to 6 ms. Read layout counts plus checkpoint count increments. A refusal must leave the event history empty.

| Initial count | r | Expected | Live result |
| ---: | --- | --- | --- |
| 2 | 0.25 | Refuse | Refused |
| 2 | next float below 0.5 | Refuse | Accepted (1, 1) |
| 2 | 0.5 | (1, 1) | (1, 1) |
| 4 | next float below 0.5 | (1, 3) | (2, 2) |
| 4 | 0.5 | (2, 2) | (2, 2) |
| 4 | next float below 1 | (3, 1) | Refused |

These are six checks of the same deterministic split in the host session. The two device-checked trajectories below used D512.

<a id="d512-replay"></a>

## 16 December 2026 · Published repairs and moving-slot division

On [D512](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff), all nine comparisons that failed on [D508](#d508-operator-checks) pass. The original failures remain linked from each claim. These are CPU checks with float64 arithmetic. The results say nothing about GPU rounding or new biological validation.

| Replayed property | Passing cases | Independent check |
| --- | ---: | --- |
| [Mixed passive heat](claims/ideal-mixed-heat.md) | 2/2 | NumPy and compiled JAX each book +1.60112 × 10⁻⁵ pJ on the first half-step. |
| [Active and disabled rate factors](claims/ideal-positive-rate.md) | 6/6 | Two positive factors of 10⁻²⁰⁰ yield −1 fmol/s with the compensating drive. An explicitly disabled route stays off. |
| [Half-step derivative](claims/ideal-extent-tangent.md) | 3/3 | The compiled derivative is 0.04758333333 at and on either side of the unit-activity equilibrium. |
| [Gaussian sampling](claims/gaussian-single-layer.md) | 4/4 | Moving along the one-layer axis preserves the 2 mM sample and all nine support voxels. |
| [Explicit baseline](claims/explicit-field-baseline.md) | 4/4 | 3 × 10⁻¹⁷ and 10⁻¹⁸ mM both survive initialization beside 1 mM. |
| [Two-voxel diffusion](claims/two-voxel-decay.md) | 8/8 | Neutral and equal-diffusivity buffered grids retain 4/9 of the antisymmetric mode. |
| [Moving footprint](claims/moving-voxel-limit.md) | 8/8 | Growth absent or idle gives the same boundary decisions under both storage modes. |
| [Saved concentration](claims/growth-replay-concentration.md) | 2/2 | The finalized package stores 2, 4/3 and 1 mM at constant 0.004 fmol through growth. The fixed-volume control stays at 2 mM. |
| [Order at a voxel cap](claims/port-order-limit.md) | 72/72 | All six orders agree with the exact fraction at initialization and after moving, including caps one representable value away. |

The heat test checks the allocation and its sign. It also quantifies a resolution limit. DOP853 and RK45 still locate two reversals inside the 500 µs step. The coarse quadrature captures only 8.14% of their 1.96633 × 10⁻⁴ pJ. At 256 equal substeps the relative shortfall is 0.00375%. The full-step balance alone cannot distinguish those results.

Three neighboring comparisons also passed. The [growth limit](claims/growth-voxel-limit.md) matched 60/60 decisions across five execution modes. The [lineage replay](claims/reaction-division.md) matched living stocks exactly in 16 cases with a maximum signed extent error of 2.17 × 10⁻¹⁸ fmol. The [changing-water replay](claims/fr65-turnover-volume.md) closed six concentration samples within 6.94 × 10⁻¹⁷ mM. It reuses the two previously recorded studies.

One remaining export issue concerns the description of the data. The growth package passes validation and its arrays use the current volume. Its [cell bioenergetics entry](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/records/continuum_replay.py#L5429) still declares constant volume when the cell grows from 0.002 to 0.004 pL.

<a id="d512-flux"></a>

### Two standalone flux functions lose the equilibrium derivative

For a symmetric reaction with unit scale, zero standard bias and fixed product activity 1, the net flux is `x − 1`. Run `checks/ideal_reaction_limits.py flux` on D512. All three functions give the correct value at 0.99, 1 and 1.01. Centered differences with step 10⁻⁶ give a slope within 10⁻⁹ of 1 in all nine cases.

| CPU JAX derivative | 0.99 | 1 | 1.01 |
| --- | ---: | ---: | ---: |
| Dense standalone flux | 1 | 0 | 1 |
| Entry-based standalone flux | 1 | 0 | 1 |
| Local passive operator | 1 | 1 | 1 |

The two [standalone helpers](claims/ideal-flux-sensitivity.md) take the sign times a magnitude at the zero. The local operator uses a signed exponential difference. This explains why the operator's repaired half-step derivative passes while the direct helper check exits 1. The check does not establish any change to integrated trajectories.

<a id="d512-moving-slot-charge"></a>

### Charge and work when an inactive slot becomes a daughter

[Moving-slot charge](claims/moving-slot-charge.md) uses the two live stocks after the event. The dormant template supplies reference values only. For volume share `f`, area share `a` and initial charge `Q`, the weighted potassium and chloride corrections move `(a − f) Q` onto the retained cell. Exterior chloride restores each capacitor's opposite plate. Only the intracellular unmixing term has a proved nonnegative sign. The exterior contribution can have either sign.

The `paired` section of `checks/moving_slot_division.py` applies the event to the declared stocks at a clean exchange boundary. Four combinations of voltage and volume/area shares (−60 mV at 0.5/0.5 and 0.4/0.6, +40 mV at 0.6/0.4, zero at 0.4/0.6) run in total and increment storage on NumPy and compiled CPU JAX. All 16 pass. The largest plate imbalance is 6.29 × 10⁻²⁷ C, voltage deviation 3.61 × 10⁻¹⁴ V and capacitor energy error 1.19 × 10⁻¹⁶ pJ. Split work agrees within 8.50 × 10⁻²⁰ pJ with an independent 60-digit evaluation of the ideal endpoints including the two fixed, equal exterior volumes.

<a id="d512-moving-slot-rotors"></a>

### Integer rotor allocation changes below a cutoff

The [integer rule](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/docs/library/cells/operators/operator.moving_slot_division@1.md#L115) assigns `floor(r N)` to the retained cell and the remainder to the new slot. Both counts are positive exactly when `1 ≤ r N < N`. The [implementation](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/moving_slot_division.py#L1414) adds 10⁻¹² before flooring. The [proof and comparison](claims/moving-slot-rotors.md) separate preservation of the sum from the split itself.

| Rotor share, both cells required to remain motile | N | Required | Observed |
| --- | ---: | --- | --- |
| 0.5 − 2⁻⁵⁴ | 2 | Refuse (0, 2) | Accepted (1, 1) |
| 0.5 − 2⁻⁵⁴ | 4 | Accept (1, 3) | Accepted (2, 2) |
| 0.5 | 2 or 4 | Accept equal counts | Equal counts |
| 1 − 2⁻⁵³ | 2 or 4 | Accept (N − 1, 1) | Refused |

The `rotors` section uses exact fractions of the supplied binary64 values. Multiplication by two or four is exact here. For each count it tests 0.25, both neighbors of 0.5, 0.5 itself, 0.75 and the predecessor of 1. Both permission settings and both backends are exercised. Exactly 32/48 agree. All 16 misses occur at the two lower neighbors in the table. With zero-count daughters permitted, both edge cases still give the wrong counts. The check also verifies unchanged state on kernel refusal.

The `windows` section runs both below-half witnesses through the compiled runner with two-step windows. At 4 ms in a 10 ms trajectory both splits go through with no device check failure. Volume and area shares are each exactly one half. The independent rotor fraction alone is varied. This is a deterministic allocation rule. It gives no evidence for how a real cell distributes motors.

<a id="d508-operator-checks"></a>

## 15 December 2026 · Reaction and field checks on D508

The [D508 engine](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) missed eight checks reconstructed from the review. These are eight numerical comparisons, including one recorder check. The proof count describes exact properties. Each comparison below tests whether the relevant code realizes that property in one particular setting. None adds a wet-lab verdict.

Both drivers use `cells.model.resolved_pump_composite@1`. A [frozen copy of the drivers](https://github.com/Eidosoma/Cells/commit/b5d673eceeb296ae4170c75d3cf367f1bfa65af5) ran against the unmodified engine on CPU with float64 and compilation caching disabled. [Run individual checks](docs/CPU_REPLAYS.md#replaying-the-d508-checks). Each command prints JSON and exits 1 for a missed expectation. The reaction checks took 88 seconds and the five field checks 219 seconds including compilation. The original reports remain tied to D508 when a later replay supersedes them.

| Review item and driver argument | Rows meeting expectations | What the comparison isolates |
| --- | ---: | --- |
| [4 · `heat`](#d508-ideal-mixed-heat) | 0/2 | Heat booked for the passive route and node |
| [11 · `scale`](#d508-ideal-positive-rate) | 4/6 | A positive prefactor versus an explicit switch-off |
| [12 · `tangent`](#d508-ideal-extent-tangent) | 2/3 | Derivative of extent through the implemented step |
| [2 · `gaussian`](#d508-gaussian-single-layer) | 0/4 | Normalization and support on an anisotropic grid |
| [9 · `trace`](#d508-explicit-field-baseline) | 2/4 | Initial trace concentration at a declared zero baseline |
| [10 · `diffusion`](#d508-two-voxel-decay) | 6/8 | Diffusion of a signed increment and the integrated face transfer |
| [5 · `cap`](#d508-moving-voxel-limit) | 6/8 | Volume-limit enforcement when the stencil changes |
| [6 · `concentration`](#d508-growth-replay-concentration) | 1/2 | Amount reconstructed from saved concentration and current volume |

The counts include controls and repeated observations of the same example. They are useful for locating a failing branch, with no statistical interpretation.

<a id="d508-ideal-mixed-heat"></a>

### Mixed-node heat before division

[Ideal reaction driver](checks/ideal_reaction_limits.py) · [Proofs](CellsProofs/Chemistry/IdealReactionLimits.lean)

In `cells.operator.local_species_reactions@1` the ideal path chose the endpoint share whenever the sampled signs agreed. [FR-89’s extended path](claims/mixed-reaction-stage-heat.md) also tests that share for nonnegativity. The example uses `cells.operator.isopotential_partition@1`, but the first 500 µs precede any split. Its result leaves the [FR-90 stock and extent tests](#d508-lineage) intact.

Use the [four-species concentrations and conversion matrix](checks/data/saturable_reaction.json) from `mixed_node` in the division fixture. Treat the four input numbers as mM at a standard concentration of 1 mM. Set the passive coefficient to 2/s and multiply the driven rates by 2,000 to keep the reference step times each coefficient fixed. At 310 K in 0.75052225 pL, NumPy and compiled CPU JAX both accepted a passive heat of **−1.17674 × 10⁻⁵ pJ**. The full first step had positive heat and the complete run’s maximum relative energy residual was 3.08 × 10⁻¹³. Adding the same change to booked work and heat leaves their difference unchanged.

For the reference ODE, j = 2(AB − exp(−3.15)CD) and the signed stoichiometric column is (−1, −1, 1, 1). Integrate the driven matrix action plus this column times j, accumulating RTV j ln(j₊/j₋) in pJ. DOP853 and RK45 use separate step limits of 50 and 2 µs. They agree on two zero crossings near 1.99424 and 326.50272 µs. All three discrete stage rates and the endpoint affinity were positive. The agreement of sampled signs therefore missed both reversals.

| First half-step calculation | Heat (pJ) |
| --- | ---: |
| Coarse stage quadrature | 0.0000160112 |
| Native operator, 2 equal substeps | 0.000174649 |
| Native operator, 8 equal substeps | 0.000193755 |
| Native operator, 64 equal substeps | 0.000196538 |
| Native operator, 256 equal substeps | 0.000196626 |
| Independent continuous integral | 0.000196633 |

The stage rule restores the sign at this coarse step and recovers only 8.14% of the reference heat. Check the guarded allocation within 10⁻¹⁴ pJ and separately require relative error below 5 × 10⁻⁵ at 256 substeps. The latter was 3.75 × 10⁻⁵. These are regression tolerances for this example.

<a id="d508-ideal-positive-rate"></a>

### Positive factors at extreme scales

For unit activities, unit volume and unit standard concentration, combine the input rate, multiplier and reverse exponential at 60 decimal digits. With two factors of 10⁻²⁰⁰ and reverse drive 400 ln 10, the signed reference is about −1 fmol/s. NumPy and compiled CPU JAX returned zero on an enabled route. Both agreed within 2 × 10⁻¹² relative error for factors of 10⁻¹⁰⁰ and drive 200 ln 10. An explicit zero multiplier correctly gave zero even at the larger drive.

<a id="d508-ideal-extent-tangent"></a>

### Derivative at equilibrium

For A ⇌ B with both rates 1/s, fixed B = 1 fmol and h = 0.05 s, the [three-stage extent](CellsProofs/Chemistry/ReactionSpectralBound.lean) gives slope h − h² + 2h³/3 = 0.04758333 in these units. Centered differences at spacing 10⁻⁵ fmol agreed within 10⁻¹⁰ at all three inputs. JAX reverse differentiation agreed within 10⁻¹² for A = 0.99 and 1.01 fmol. At A = 1 fmol it returned zero despite the correct zero extent.

<a id="d508-gaussian-single-layer"></a>

### Gaussian sampling in one layer

[Field and replay driver](checks/field_observations.py) · [Proofs](CellsProofs/Tissue/FieldObservations.lean)

With `cells.operator.continuum_field_exchange@1`, each row of a 3 × 3 × 1 grid was [1, 2, 3] mM. Spacings were 1, 1 and 50 µm, width 0.5 µm. With fixed x and y, eliminate the common z term before computing the nine reference weights. At z = 25 µm the sample was 2 mM. At z = 1 µm a common log factor of −1152 collapsed nine positive weights to one at voxel zero, giving 1 mM. Both CPU kernels and the two host trajectories with total and increment storage reproduced this. Require the nine-voxel support and errors below 10⁻¹² in weight and mM.

<a id="d508-explicit-field-baseline"></a>

### Trace concentrations on initialization

With one 1 mM neighbor, total storage preserved both positive trace concentrations within 10⁻¹⁴ relative error. Increment storage with an explicit zero baseline first subtracted the mean. It recovered 5.55112 × 10⁻¹⁷ instead of 3 × 10⁻¹⁷ mM and refused the 10⁻¹⁸ mM input. The test checks the initial stock before any transport.

<a id="d508-two-voxel-decay"></a>

### Diffusion amplitude and face transfer

For two equal reflecting voxels with equal diffusivities, the free and bound forms add to one linear total-binder equation. Two sweeps with r = 0.1 retain 4/9 of the initial difference. At increments ±5 × 10⁻¹⁷ fmol, the buffered path retained 0.694444 and transferred 1.52778 × 10⁻¹⁷ fmol across the interior face. The expected transfer is 2.77778 × 10⁻¹⁷ fmol. Both discrete balances closed exactly. The neutral control and both paths at ±5 × 10⁻⁴ fmol agreed on both CPU backends. Compare the gain, face transfer and residual at tolerance 10⁻¹¹ after scaling by the initial perturbation.

<a id="d508-moving-voxel-limit"></a>

### Motion under a fixed volume cap

A 0.02 pL cell moved from a junction of eight 0.125 pL voxels to one center. With a 10% cap the local fraction rose from 2% to 16%. The standalone field accepted this. Adding `cells.operator.cell_growth@1` at zero rate refused the interval from 2 to 3 ms. The 0.0125 pL control ended exactly at the cap and passed in all four combinations of storage and growth. The [D505 growth comparison](#d505-growth) checked fixed weights at a growth half-step.

<a id="d508-port-order-limit"></a>

### Port declaration order at the volume limit

A separate [follow-up check](checks/field_observations.py) on the [same D508 engine](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) used three cells with one nearest port each in a shared 1 pL voxel. Only the port declarations were permuted. Cell IDs, links to membranes and schedules were fixed. [The exact sum and the inclusive decision](CellsProofs/Tissue/FieldObservations.lean) are invariant under this permutation.

The reference sums the binary64 inputs as exact rationals. Each sum below equals its stated binary64 fraction exactly. Test all six orders at that limit and at its two immediate neighbors. The table gives **accepted orders at initialization** in each storage mode.

| Cell volumes in pL, in ID order | Fraction | Limit one float lower · expect 0 | Equal limit · expect 6 | Limit one float higher · expect 6 |
| --- | ---: | ---: | ---: | ---: |
| 0.008, 0.035, 0.042 | 0.085 | 0 | 4 | 6 |
| 0.0075, 0.0082, 0.0084 | 0.0241 | 4 | 6 | 6 |

For the first triple, adding ports 1 and 2 first gives 0.08500000000000002 and wrongly refuses equality. For the second triple the ascending order gives 0.024099999999999996 and accepts at that lower cap. A fixed order alone can preserve an incorrect decision. A tolerance large enough to accept the first example can also hide a genuine excess.

The motion control starts the same cells in separate voxels and brings them together at 10 ms. NumPy and compiled CPU JAX received identical pre-event states. The standalone D508 field accepted every move, including those above the configured limit. Across both triples and both storage modes, 44 of 72 rows matched all three expectations for initialization and the two event calls. Run `field_observations.py order` to check both sides of the limit.

<a id="d508-growth-replay-concentration"></a>

### Concentration read back from a finalized package

A constant 0.004 fmol of S occupied 0.002, 0.003 and 0.004 pL at 0, 1 and 2 ms. Both the static control and growing package passed the structure checker. The binary array at `cell-conc-S` held [2, 2, 2] mM in each package. Multiplying by current volume reconstructed twice the actual final stock in the growing cell. The acceptance threshold is eight machine epsilons of the stored type in relative amount. The [turnover observer](#d508-turnover) and the package recorder are separate readouts. This check scores S only.

<a id="d508-lineage"></a>

## 15 December 2026 · Reaction history across two generations

When each daughter starts with half the volume and half of every species, the [Lean proof](CellsProofs/Chemistry/ReactionDivision.lean) lets either daughter divide again at any step boundary. Every path has the same number of chemical half-steps. The local kinetics and step duration stay fixed. Summing stocks over the living cells and signed route extents over **all** cells gives the undivided cell’s totals, including any history before the first split. This holds for finite trees of arbitrary depth in exact arithmetic.

On [D508](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77), [`reaction_division.py`](checks/reaction_division.py) reproduced the [single split](#d505-division) byte for byte. With `--lineage` the founder divided at 2 ms. Its daughters divided together at 4 ms or separately at 4 and 6 ms. Each run used 16 reaction half-steps of 0.5 ms. Initial C at 0.1 or 0.8 mM gave opposite signs for A + B ⇌ C, alongside driven 2A → C.

NumPy and compiled CPU JAX each ran both schedules, both directions and both operator orders. The 16 cases passed at all 24 checks per case, after event processing and after each half-step. We compared the partition event and chemistry directly, with other exchanges held fixed. Pending slots had zero extent. Retired histories stayed frozen. The frozen CPU replay took about 84 seconds for the two-generation comparisons and 14 seconds for the single split.

| Quantity | Largest absolute difference (fmol) |
| --- | ---: |
| Summed live stock against the continued founder | 0 |
| Individual stock against the founder scaled by volume | 0 |
| Summed signed extent against the continued founder | 2.17 × 10⁻¹⁸ |
| Independent reconstruction from species changes | 1.67 × 10⁻¹⁶ |

The tolerance was 10⁻¹⁴ fmol. The loss of B determines the first route’s extent. The gain of C minus that extent determines the second. A supplies a third stock check. Counting only the live cells’ extents missed 0.00179 to 0.00331 fmol per route. [Sibling measurements](WET_LAB_EVIDENCE.md#pair-division-concentration-inheritance) still lack matched volumes and reaction rates.

<a id="d508-turnover"></a>

## 15 December 2026 · Solute loss and changing water volume

The [FR-65 driver](checks/turnover_volume.py) checks three distinct quantities on [D508](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77). The [Lean results](CellsProofs/Chemistry/TurnoverVolume.lean) separate solute loss from water movement and give the water change for two isosmotic endpoints in the same bath. The frozen CPU replay took about 39 seconds including compilation of the coupled trajectory.

**Compiled turnover.** In the synthetic 1 pL cell, production was 0.015 fmol/s and first-order clearance was 0.3/s. Six observations over 1 s matched the closed-form amount and both gross totals within 10⁻¹⁴ fmol. Starting from 1 fmol, the cell finished with 0.753777 fmol in 1.174468 pL, giving 0.641803 mM. The largest error in the concentration-change identity was 6.94 × 10⁻¹⁷ mM. Holding either amount or volume fixed missed every later observation by more than 0.01 mM.

**Fish concentration readouts.** The Cells observer read pairs of normalized amount and water states supplied from each experiment. These are ratios reconstructed from summary measurements. No independent concentration series or gross rate was supplied. The two baselines answer different questions.

| Study and endpoint | Relative to pre-shock control | Relative to early swelling | Water change alone, relative to pre-shock control |
| --- | ---: | ---: | ---: |
| [Flounder, Fig. 1](https://doi.org/10.1113/jphysiol.1986.sp016077), 240 min | ≈0.48 | ≈0.66 | ≈0.94 |
| [Trout, sodium bath, Fig. 1 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2269780/#tbl1), 60 min | ≈0.46 | ≈0.63 | ≈0.87 |

- Flounder graph means were about 67, 59 and 34 µmol taurine/g dry cells with water at 100%, 122% and 106% of control. The first hypotonic marker supplies the early baseline. The graph shows SD across three fish.
- Trout sodium values are conditional. We estimated pre-shock water as 2.36/1.36 g/g, used 52.9 mM before shock and assumed negligible taurine loss during initial swelling. With 1 g water per mL, the estimated pool fell from about 92 to 49 µmol/g. Water fell by 0.37 g/g from the swollen state. As a cross-check, chloride fell from 115 by 17.85 µmol/g, leaving its concentration ratio near 1.002.
- Trout in potassium lost 37.30 µmol taurine/g while gaining 0.06 g water/g. This fixes the direction of concentration change. A numeric ratio needs the starting pools. Different sampling times, preparations and missing covariances preclude a shared rate or a confidence interval for the ratios.

**Water predicted from solute changes.** We found the zero of the [Cells water flow](checks/osmometry.py) at 215 mOsm/kg water, zero pressure difference and zero elastic modulus. The four solute changes were inputs. Measured water changes were held out of the calculation. Starting with either 1 or 2 g water/g dry solids gave the same change to rounding, as expected under the isosmotic assumption.

| Trout bath | Sum of Na, K, Cl and taurine changes (µmol/g) | Cells water change (g/g) | Measured change ± SEM (g/g) | Omitting taurine (g/g) |
| --- | ---: | ---: | ---: | ---: |
| Sodium, 21 experiments | −81.07 | −0.377 | −0.37 ± 0.02 | −0.177 |
| Potassium, 3 experiments | +16.86 | +0.078 | +0.06 ± 0.02 | +0.252 |

The sodium sum differs from the paper’s reported aggregate of −80.69 µmol/g. We kept both values and used the sum for the calculation. The agreement tests an ideal endpoint balance. It leaves the transport mechanisms and kinetics open. [Trout data](checks/data/guizouarn2000_water_solutes.json) · [Flounder data](checks/data/fugelli1986_flounder_taurine.json) · [Baseline sources](checks/data/fish_volume_replay.json) · [Paired evidence](WET_LAB_EVIDENCE.md#pair-fish-taurine-recovery)

<a id="d505-growth"></a>

## 14 December 2026 · Growth at the voxel limit on D505

The [published engine](https://github.com/Eidosoma/Cells/commit/6c43294ddd3bea7546c95227ff7fa4fbc21b6987) takes the largest assigned volume first. On JAX an optimization barrier keeps the compiler from replacing division by a constant with multiplication by its rounded reciprocal. The [volume-limit replay](checks/cell_growth_accounting.py) with `--voxel-cap` passed all 60 decisions and all 60 reported fractions against the exact ratios of the stored inputs, rounded once for the fraction comparison. NumPy and each of the [four CPU JAX modes](#d503-voxel-limit) accepted six proposals and refused six. In both total and increment storage, equality at 3/32 passed and one ULP above 0.10 failed as required.

Every refusal restored every state field byte for byte. Both host and native checks accepted every returned state. The unprotected scalar control still misclassified four of twelve proposals in each of the three modes with a constant denominator. This resolves the [D503 failure](#d503-voxel-limit) for these operator half-steps. The [eight growth checks](#d503-growth) and [five buffered volumes](checks/volume_gauge.py) reproduced their D503 outputs byte for byte.

<a id="d505-division"></a>

## 14 December 2026 · Reactions across symmetric division on D505

The [FR-90 replay](checks/reaction_division.py) on [D505](https://github.com/Eidosoma/Cells/commit/6c43294ddd3bea7546c95227ff7fa4fbc21b6987) reproduced the [development comparison](#division-and-wash) byte for byte. After four reaction half-steps of 0.5 ms, a single equal-volume split preserved concentrations and passive affinity. On the next half-step the summed live daughter stocks and cumulative extents including the retired parent matched the continued parent exactly in NumPy and compiled CPU JAX. The summed passive rate matched the parent and the driven rate differed by one ULP. Doubling one daughter’s passive multiplier gave exactly 1.5 times the parent rate with unchanged affinity. The [proof](claims/reaction-division.md) states the assumptions behind this comparison. The [sibling measurements](WET_LAB_EVIDENCE.md#pair-division-concentration-inheritance) do not measure these reaction rates.

The [passive-cycle replay](checks/passive_cycles.py) reproduced the [earlier 30 roots and 12 products](#passive-cycle-roots) byte for byte after the D504 exponential guard and FR-90 activity masks. The largest product error was 3.33 × 10⁻¹⁶. The [D504 regression](https://github.com/Eidosoma/Cells/blob/6c43294ddd3bea7546c95227ff7fa4fbc21b6987/tests/unit/test_species_reactions.py#L1129) also passed for driven routes at ±1400 RT and disabled passive routes.

<a id="d503-growth"></a>

## 13 December 2026 · Published growth accounting

On [Cells D503](https://github.com/Eidosoma/Cells/commit/084d8e720b901e74f87246e7f79a8c4b8728bfbc), the [growth comparison](checks/cell_growth_accounting.py) passed all four cases in NumPy and all four in compiled CPU JAX. At 1 pL and 282 fmol the 32 × 1 s and 2 × 16 s grids both gained 2⁻⁴⁹ pL and booked −1.291770288687572 × 10⁻¹² pJ. Both matched the fixed-stock reference and the separately evaluated endpoint gauge. The NumPy composite energy residual was zero on both grids. The [original fine grid](#cell-growth-accounting) had booked zero work.

At fixed charge, rod expansion released 1.94995 × 10⁻⁵ pJ of heat and spherical expansion booked −0.00120322 pJ of electrical work. The largest absolute host composite residual across the four cases was 6.30 × 10⁻¹⁵ pJ. The [buffered water checks](checks/volume_gauge.py) reproduced the [five D502 volumes](#d502-replays) byte for byte. The [geometry and work proof](claims/cell-growth-accounting.md) uses exact arithmetic.

<a id="d503-voxel-limit"></a>

## 13 December 2026 · One rounding step changes growth admission

The [growth driver](checks/cell_growth_accounting.py) with `--voxel-cap` exits 1 on [D503](https://github.com/Eidosoma/Cells/commit/084d8e720b901e74f87246e7f79a8c4b8728bfbc). It binds one cell and a single nearest-voxel port in a 2 × 2 × 2 grid. The initial cell volume is the proposed volume below minus 2⁻²¹ pL. A 2⁻¹¹ s growth half-step adds that difference. Each test scores the exact ratio of the binary64 input volumes against the declared limit. The directly rounded quotient preserves the exact decision in all cases.

| Limit | Voxel spacing (m) | Proposed cell volume (pL) | Direct fraction and NumPy decision | Compiled CPU JAX fraction and decision |
| --- | --- | --- | --- | --- |
| 3/32 | 2⁻¹⁸ | 0.005204170427930421 | 0.09375, accept | 0.09375000000000001, refuse |
| 0.10 | 3.2 × 10⁻⁶ | 0.0032768000000000003 | 0.10000000000000002, refuse | 0.1, accept |

Total and increment storage gave the same two discrepancies. At the 0.10 limit the accepted JAX state passed the compiled growth validity check and failed that same check on the host. All refusals preserved the input field bytes. Halving the proposed gain or multiplying it by 1.5 gave the expected decisions throughout. Each of the four CPU JAX modes passed 8/12 admission checks. These are operator half-steps. Whether a complete run would publish an over-limit state remains open.

The compiled CPU program for `max_voxel_volume_fraction` in JAX 0.11.1 took the reciprocal of the common voxel volume, multiplied the eight entries, then took their maximum. [Lean proves that taking the maximum before division is equivalent](claims/growth-voxel-limit.md) for equal positive voxel volumes over the reals.

The driver scores the decision and the reported fraction separately. Each mode has 12 cases, from two storage modes, two limits and three step sizes. The reference divides the exact rational values of the stored binary64 volumes, then rounds once for the fraction comparison. The fraction, growth half-step and state checks compile separately. Combining them in one JIT call changed the old runtime decisions and masked the original failures.

| Inputs fixed during compilation | D503 decisions and state checks | D503 fractions matching direct division | Plain scalar division decisions |
| --- | ---: | ---: | ---: |
| NumPy reference execution | 12/12 | 12/12 | 12/12 |
| None | 8/12 | 2/12 | 12/12 |
| Parameters | 8/12 | 2/12 | 8/12 |
| All except state | 8/12 | 2/12 | 8/12 |
| All | 8/12 | 2/12 | 8/12 |

The plain scalar control takes the maximum first. When JAX knew the denominator at compile time, CPU instructions for the 3/32 case still multiplied by a reciprocal. This gave 0.09375000000000001. In a separate development check, placing an optimization barrier on the scalar denominator retained a division and gave 0.09375. The candidate matched all 60 decisions and reported fractions, and the eight ordinary growth results were unchanged. The [D505 replay](#d505-growth) confirmed the repair on the published engine.

<a id="grounded-capacitor"></a>

## 13 December 2026 · Grounded capacitor refresh

The [Lean proof](CellsProofs/Tissue/GroundedCapacitor.lean) starts with the patch incidence matrix. Every patch has a held outside endpoint, and every free cell has positive active capacitance. Then the largest absolute matrix entry equals the largest diagonal entry, even when a held node supplies that maximum. Removing the held nodes leaves a diagonal free block. Lean proves the square-root factorization and the unique voltage correction for the full system with prescribed boundary voltages.

The [driver](checks/grounded_capacitor.py) ran the field refresh and capacitor solve from [Cells f4996e40f](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) in NumPy and compiled CPU JAX with float64. It formed a separate incidence product, removed the fixed rows and columns and solved the unscaled charge equations directly. The four layouts had parallel patches with shared grounds, 33 grounded cells, the same 66 nodes with five cells deactivated, and a free outside node. Each layout also received a 62.5 mV shift at the linear solver boundary. The parsed gauge references were zero.

Across the eight zero-reference solves the maximum voltage discrepancy was below 1.39 × 10⁻¹⁷ V. The largest charge residual was below 1.01 × 10⁻²⁸ C. All eight shifted solves matched within 2.78 × 10⁻¹⁷ V. The voltage and charge thresholds were 128 times float64 epsilon times the respective maximum absolute reference value.

With a free outside node the forced diagonal approximation missed by 31.25 mV. Cells marked the shortcut ineligible and the dense solution passed. Both backends rejected an uncovered active cell and a negative patch whose parallel patch kept the total positive. These controls test the refreshed arrays and linear solve. The proof does not establish floating-point equality, dynamic admission for arbitrary topologies or the time cost of constructing the full matrix.

<a id="fish-taurine-loss"></a>

## 13 December 2026 · Net taurine loss during swelling

[Fugelli and Thoroed, Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC1182718/) followed flounder red cells after a 330 to 255 mOsm step. Taurine content fell by 33 µmol/g dry cells. At 240 min water was still about 106% of control. The plotted group means imply a concentration ratio of roughly (34/67)/1.06 ≈ 0.48, compared with 1/1.06 ≈ 0.94 for dilution alone. These are calculations from the same measurements. [Values and reading limits](checks/data/fugelli1986_flounder_taurine.json)

[Guizouarn et al., Fig. 1 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2269780/) found a 42.97 ± 1.87 µmol/g dry solids loss in the trout sodium bath during the first hour. This is the [existing trout series](checks/data/guizouarn2000_water_solutes.json). The two laboratories agree on net loss. Different species, starting points and observation windows preclude a common rate from these endpoints. Neither amount series identifies gross production and loss separately. [Turnover assumptions](#fr65-swelling-turnover)

<a id="d502-replays"></a>

## 13 December 2026 · Published grid, water and wash checks

All five drivers passed on [Cells f4996e40f](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) in NumPy and compiled CPU JAX with float64. The recorder check runs on the host. These are operator and arithmetic checks on prescribed inputs.

- [Grid increments](checks/field_increment_native.py) matched the 100-digit reference in 17 of 17 signed energy cases per backend within 10⁻¹³ relative error. All six moving-port steps retained the 2⁻⁴⁰ fmol transfer over a 55,000 fmol baseline and had zero energy residual. The recorder wrote the initial frame for both total and increment storage.
- [Arithmetic control](checks/field_increment.py) matched all seven references per backend with centering. Removing centering still reversed the two near-unit signs in the control. The published grid uses centering in this range. [Original discrepancy](#field-increment)
- [Total storage](checks/moving_port_inventory.py) reproduced the [six-step ledger](#moving-port-inventory) with a 0.25 fmol grid loss. Reversing the pending-uptake sign deliberately gave errors of +0.25 and −0.125 fmol.
- [Buffered work and pressure](checks/volume_gauge.py) matched independent 100-digit mixture calculations at five volumes from 0.5 to 2 pL. Maximum absolute errors were 8.89 × 10⁻¹⁶ pJ and 1.82 × 10⁻¹² Pa or less. The derivative of work agreed with negative osmotic pressure after conversion. Area factors of 1, 1.25 and 2 gave the same conductance factors. The [growth operator](#d503-growth) was published in D503.
- [Wash and uptake](checks/wash_uptake.py) reproduced the [three-event series](#division-and-wash) below. The largest difference from the independent stage calculation was 3.08 × 10⁻¹⁷ fmol. After full replacement, release from occupied sites raised free ligand about 50-fold in 10 ms.

<a id="d502-total-depletion"></a>

## 13 December 2026 · Total storage near depletion

The two strict endpoint comparisons still exit 1 on [Cells f4996e40f](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c). They prescribe endpoints on the total-storage path. The [increment checks](#d502-replays) exercise a separate representation. Whether unforced trajectories reach these prescribed endpoints remains open.

- [One port](checks/continuum_field_exchange.py) passed seven ordinary cases. In nine depletion cases the finite stage energy matched the 70-digit reference, and the admission decision and stored stock followed the float64 debit. Three recovered the exact target. Five refused and restored the input state byte for byte. Starting from 1 + 2⁻⁵² fmol with a target of 2⁻⁵³ fmol, rounding the debit left 2⁻⁵² fmol, twice the target. [Previous replay](#landed-field-depletion)
- [Shared voxel](checks/overlapping_field_exchange.py) reproduced the [December 9 result](#fr84-landed-multiport) byte for byte. Changing port order preserved the decision, grid and named debits within each backend. With 0.60 and 0.35 fmol endpoints, NumPy returned 0.95 fmol and compiled CPU JAX returned 0.9500000000000001 fmol, one ULP higher. At 3 × 2⁻⁵⁵ fmol exact remainder both orders in both backends refused and restored the state. All six three-port orders produced the expected rounded allocation.

<a id="passive-cycle-roots"></a>

## 13 December 2026 · Five computed flux zeros on two passive cycles

[Cells ab4b3e59a](https://github.com/Eidosoma/Cells/commit/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615) exposes forward and reverse reaction terms determined by shared species potentials. The [driver](checks/passive_cycles.py) binds a finite cell with no transport faces. It finds the product activity that zeros each route’s net rate separately, keeping reactant activities fixed. It never supplies a shared equilibrium state. The measured values here are computed rate zeros in a synthetic network.

In order, the routes are A ⇌ B, 2B ⇌ C, 2A ⇌ C, C ⇌ D and A + B ⇌ D. [Lean](checks/chemistry/PassiveCycle.lean) checks the signed traversals (2, 1, −1, 0, 0) and (−1, 0, 1, 1, −1) against all four species and rejects the first path with its third sign flipped. [The general result](claims/passive-reaction-cycles.md) applies to arbitrary shared potentials.

- Bisect each log activity quotient over [−8, 8] for 56 iterations. Require flux and affinity to change sign across the extracted root at offsets ±2⁻²⁰. Compare each root with the negative standard reaction energy divided by RT computed separately at 80-digit precision.
- For each route use a log tolerance of 64ε (1 + |ΔG°/RT|), with ε = 2⁻⁵². The sum weighted by absolute traversal counts bounds the signed log residual under those per-route assumptions. Test the direct product separately with the same numerical allowance. This is a float64 regression criterion.
- NumPy and compiled CPU JAX passed all 30 root checks and 12 products. Across standard concentrations of 0.125, 4 and 1 mM the largest log-root error was 2.23 × 10⁻¹⁶ or less. The largest product error from one was 3.33 × 10⁻¹⁶. Subtracting 1/16 from just the first extracted log quotient shifted the two products to 0.882497 and 1.064494. Both failed closure in every case.

The experiment tests the rate kernel. [Independent measurements of a complete cycle](WET_LAB_EVIDENCE.md#pair-atp-hydrolysis-route-closure) remain open.

The same published revision passed the [five reference interval checks](checks/thermodynamic_reference_intervals.py). Both orderings of the conflicting triplet and the two incompatible extremes alone were rejected. The touching point at 0 and the overlap [0.25, 1] RT were accepted. This repeats the [9 December controls](#landed-reference-intervals) after the shared proof module changed.

<a id="division-and-wash"></a>

## 13 December 2026 · Chemistry across division and repeated washes

The wash series passed on [published Cells](#d502-replays). The division results below came from a development branch and were reproduced on [published D505](#d505-division). Both comparisons use NumPy and compiled CPU JAX with float64.

**Symmetric division.** [The driver](checks/reaction_division.py) lets a mother react before splitting, then compares the same reaction half-step on the continued mother and the two daughters. With common controls the summed daughter rates for A + B ⇌ C and driven 2A → C were 0.606106 and 0.446697 fmol/s. In both backends the largest stock and cumulative extent differences were zero. This counts only live stocks while retaining past extents on retired slots. Doubling the second daughter’s passive multiplier raised the instantaneous total to 1.5 times the parent rate without changing affinity. [Lean](claims/reaction-division.md) separates this rate condition from equality of the later stocks.

[Sister-cell fluorescence measurements](WET_LAB_EVIDENCE.md#pair-division-concentration-inheritance) indicate why equal concentrations need to be an explicit assumption. One study normalizes by the two daughters’ totals, and the other finds a pole-age dependence. Neither measures simultaneous mother and daughter reaction rates at matched volumes.

**Surface binding and uptake.** [The driver](checks/wash_uptake.py) replaces 75%, 100% and 90% of a 100 pL well at 20, 50 and 80 ms. After each event and site half-step it compares the native pools with an independent evaluation of the same three-stage update. The [inventory proof](claims/wash-uptake.md) counts ligand in the well, on sites, inside the cell and removed, minus the supply. The largest absolute inventory residual was 2.60 × 10⁻¹⁷ fmol or less. Capacity closed exactly. Site fields and cell stocks stayed byte-identical through each event.

| Time | Free ligand immediately after wash (fmol) | Free ligand 10 ms later (fmol) |
| --- | ---: | ---: |
| 20 ms | 0.0498882 | 0.0502314 |
| 50 ms | 0.0000100 | 0.0005035 |
| 80 ms | 0.0001502 | 0.0005742 |

The full wash leaves about 0.02536 fmol bound. Net release raises free ligand roughly 50-fold from the immediate post-wash value in 10 ms. A later reading alone cannot establish incomplete replacement. [Two transferrin studies](WET_LAB_EVIDENCE.md#pair-wash-transferrin-pools) distinguish surface from intracellular label after washing. Their timing, surface treatments and recycling prevent a quantitative test of this immediate event. [Study values and uncertainty](checks/data/division_and_wash.json)

<a id="fr89-landed-replay"></a>

## 12 December 2026 · FR-89 float64 repair on published Cells

**Both [original failures](#fr89-saturable-kinetics) passed on [Cells 7813b80b9](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) after the [D499 repair](https://github.com/Eidosoma/Cells/commit/2fa76c45e309cc8a80e8f563645b4f9d896920c5).** The [original driver](checks/saturable_reaction.py) ran unchanged on a clean snapshot. NumPy and compiled CPU JAX matched the high-precision net and one-way rates at 5 × 10³⁰⁷ and 10³⁰⁸ mM/s. The public operator accepted the valid equilibrium step and preserved the stocks. Both backends reported `hρ = 0.199999999999998` against 0.2. All 768 active and 128 disabled observations, four equilibrium networks and the mixed-node heat check passed. The three engine regression tests also passed, including the equilibrium derivative for all eight affinity shares.

| Extreme control | Before the repair | Published replay |
| --- | --- | --- |
| A = 4 mM, share 2, capacity 10³⁰⁸ mM/s, B = 3.96, 4.00, 4.04 mM | +∞, NaN, −∞ | +1.003 × 10³⁰⁶, 0, −9.975 × 10³⁰⁵ fmol/s |
| A = B = 100 fmol, capacity 10³⁰⁶ mM/s, half-step 10⁻³⁰⁷ s | Nonfinite bound, step refused | Consumption number 0.1 and spectral number 0.2, step admitted |
| A = B = 10³⁰⁸ fmol, unit saturation constants, capacity 4 mM/s, half-step 10³⁰⁸ s | Compiled CPU JAX reported both numbers as zero and admitted the step | Consumption number ≈2 and spectral number ≈4, step refused |
| A = 1 fmol, B = 0.5 fmol, capacity 10³⁰⁰ mM/s, fixed half-step 10⁻³⁰⁷ s | Compiled CPU JAX accepted a zero transfer | Extent 4.9999995 × 10⁻⁸ fmol, equal and opposite stock changes |

The first two controls were recorded on `37c5629f4`. The last two came from isolated half-steps on [Cells e752c083c](https://github.com/Eidosoma/Cells/commit/e752c083c73e954a01b0f05b3a05add8c2d53e75). All four use a 1 pL compartment. For an equal-coefficient linear A ⇌ B pair, let `c` be the half-step times the coefficient. [Lean proves](CellsProofs/Chemistry/ReactionSpectralBound.lean#L131) that the integrated forward amount minus the reverse amount is `(A − B)c(1 − c + 2c²/3)`. This is positive for A > B and 0 < 2c ≤ 1.

The [range driver](checks/saturable_reaction_range.py) compares seven admission cases and six transfers in NumPy and four CPU JAX modes. JAX compiled with all inputs supplied at runtime, only the step fixed, the layout and step fixed, or all inputs fixed. All 65 comparisons passed. The 90-digit reference checks both signed and one-way amounts, stage heat and the admission decisions. The largest relative error was 5.87 × 10⁻¹⁴ or less for the bounds and 8.74 × 10⁻¹⁴ or less for transfers and heat, within the 5 × 10⁻¹² tolerance. Zero references required exact zeros. Even the smallest transfer remained positive at about 5 × 10⁻¹⁹ fmol.

With `--composite`, the complete runner passed an ordinary transfer, a tiny-step transfer, two deliberate refusals and one admissible small-stock control. These five controls also passed before the repair. They cover different execution paths from the isolated half-steps. The three CPU float64 result files matched the reviewed repair build byte for byte. The biological evidence is unchanged.

<a id="moving-port-inventory"></a>

## 11 December 2026 · Moving ports at a division boundary

A staging node holds a copy of stock still present on the grid. For one conserved species, add the cells, other finite non-port nodes and grid. Between exchange boundaries **subtract** the sum of `field_interval_uptake_fmol`. Its sign is positive for uptake, so the correction to exterior inventory is `live − sampled`. Returning the old footprints replaces that correction by the change in the grid. After diffusion, the only extra term is signed boundary supply. Lean then splits the mother’s stock with opposite carrier corrections and permits an entirely different set of freshly sampled ports. The proof assumes the stated diffusion balance. It also recovers cumulative signed debits from the restage ledger and the change of a persistent slot. [Inventory proof](CellsProofs/Tissue/MovingPortInventory.lean) · [Exchange design, Theorem 2](../docs/MOVING_FIELD_EXCHANGE_DESIGN.md)

On [published Cells 3e5d73939](https://github.com/Eidosoma/Cells/commit/3e5d73939b752fededc3cee89dc75f74eef877db), the neutral operator ran six steps on four sealed 1 pL voxels with diffusion off. Two ports moved from disjoint to shared footprints and back. We supplied balanced, exactly representable transfers between cells and slots. NumPy and compiled CPU JAX agreed exactly on all grid stocks, pending transfers, cumulative debits and restage balances. The two ports finished at +0.3125 and −0.0625 fmol cumulative uptake. The grid lost 0.25 fmol. Deliberately adding the pending uptake gave +0.25 and −0.125 fmol errors at the two midpoints with nonzero transfer.

In separate zero-transfer kernel calls, one port, two disjoint ports and two coincident ports each left two 2 fmol voxels intact. Including the copies would give 6, 8 and 6 fmol. These calls exercise the accounting on each side of an activation. An integrated division event with changing active ports and matched experimental measurements remain open. [Replay](checks/moving_port_inventory.py)

<a id="cell-growth-accounting"></a>

## 13 December 2026 · Stored volumes, growth and grid increments

The [growth proofs](claims/cell-growth-accounting.md) separate geometry, capacitor loss, osmotic pressure and work. At fixed stocks the energy differences telescope when adjacent steps use the same stored endpoint. With reactions, evaluate the volume correction at the current stocks. A bound ligand contributes to the energy but shares an osmotic particle with its site.

**Growth replay.** On the repaired development branch, both time grids booked −1.291770288687572 × 10⁻¹² pJ with zero host composite residual. The [published replay](#d503-growth) confirmed the repair. The [published checks](#d502-replays) cover the grid repairs, buffered water and area scaling.

**Original controls and failures**

- [Growth](checks/cell_growth_accounting.py) starts at 1 pL with 282 fmol ideal solute at 310.15 K and adds 2⁻⁵⁴ pL/s for 32 s. Two 16 s half-steps booked −1.292 × 10⁻¹² pJ. Thirty-two 1 s half-steps booked zero despite the same 2⁻⁴⁹ pL gain. A host composite run accepted the fine grid with a −1.292 × 10⁻¹² pJ residual. The gauge recovered the expected work on both grids using volumes reconstructed from cumulative increments. The rod and sphere controls also checked area and capacitor accounting.
- [Buffered volume](checks/volume_gauge.py) matched independent 100-digit mixture energies and pressures at five volumes from 0.5 to 2 pL. The derivative of work matched negative osmotic pressure after unit conversion. Hydraulic conductance scaled with area at factors 1, 1.25 and 2.
- [Increment storage](checks/field_increment_native.py) preserved a 2⁻⁴⁰ fmol transfer over six steps as ports shared and separated on a 55,000 fmol background. All measured operator energy residuals were zero. A separate host recorder check failed at the initial frame because it requested a total-stock field absent in increment mode. Total storage recorded normally.
- [Signed stage energy](claims/field-increment.md) passed the seven earlier controls. With a 1 pL voxel, a baseline of 173/256 fmol and an initial increment of 83/256 fmol, the next larger increment gave ΔF/RT of −1.54 × 10⁻³³ fmol against +1.54 × 10⁻³³. Each backend reversed four signs in ten selected near-unit cases. The wider centered log below matched all 17 references within 10⁻¹³ relative error per backend. The discrepancy was in the energy helper. No negative heat was observed.

**Rod geometry.** [Taheri-Araghi et al., Fig. S4A and the accompanying table](https://jun.ucsd.edu/files/publications/Sizecontrol_CurrBiol.pdf#page=14) report a fitted width change of −0.026 µm over a steady glucose cycle. [Shi et al., Fig. 1d](https://www.nature.com/articles/s41467-021-22092-5#Fig1) tracked 146 cells leaving stationary phase. From minute 1 to 15 mean width increased 10.3% while mean length increased 0.6%. Fixed radius is a useful approximation for steady elongation and misses early widening. Both studies measure dimensions. Inferring both area and volume from those outlines cannot independently test their relation. [Measurements and workbook rows](checks/data/rod_growth_geometry.json) · [Paired evidence](WET_LAB_EVIDENCE.md#pair-rod-width-growth-phase)

<a id="field-increment"></a>

## 11 December 2026 · Increment storage and a near-unit concentration control

On 13 December, all seven centered arithmetic controls passed again on published Cells `ab4b3e59a` in both backends. The original split formula still missed two signs per backend. The [published grid replay](#d502-replays) checks the repaired helper separately.

[Lean](CellsProofs/Tissue/FieldIncrement.lean) proves the exact relation between a sampled increment and a partitioned stock, both return formulas and the signed ideal free-energy difference at the effective volume. The logarithm uses the full positive stock when the baseline is zero or the increment exceeds half the baseline in magnitude. Mask both arguments in the unused split branch before evaluating it. With a baseline of 4 and increment of −3.5, replacing only the denominator with 1 causes an invalid `log1p` even when the correct branch is selected. Storing the target directly separates it from rounding of the booked difference. A previous increment of −27,500 fmol and target of 10⁻¹² fmol give a booked difference of 27,500 fmol in binary64. Adding it back gives zero. Lean proves the loss for nearest rounding at spacing 2⁻³⁸ fmol and bounds the error of a single booked difference by half a spacing.

[Seven arithmetic controls](checks/field_increment.py) use published Cells log and mixing helpers with proposed increment formulas. A 100-digit reference subtracts endpoint energies using the binary64 inputs. Zero baseline, half allocation, a large negative increment, a small increment and a 55,000 mM background agreed within 10⁻¹³ relative error in NumPy and compiled CPU JAX. Two controls begin exactly at the minimum of `n (ln(n/V) − 1)` with `V = 1 pL`. Each moves the increment by one representable step.

| Baseline and initial increment (fmol) | Direction | Reference ΔF/RT (fmol) | Two logs (fmol) | Centered log (fmol) |
| --- | --- | ---: | ---: | ---: |
| 15/16 and 1/16 | up | +9.63 × 10⁻³⁵ | −9.63 × 10⁻³⁵ | +9.63 × 10⁻³⁵ |
| 13/16 and 3/16 | down | +3.85 × 10⁻³⁴ | −3.85 × 10⁻³⁴ | +3.85 × 10⁻³⁴ |

Here the rounded terms in `log(B/V) + log1p(d/B)` leave a small residual. On the small-increment branch with `V/2 ≤ B ≤ 2V` and `|(B − V) + d| ≤ V/2`, we also tested the equivalent `log1p(((B − V) + d)/V)` in the same numerical units. It restored the positive sign in both backends. These results apply to a signed stage term in the proposed arithmetic. The [published operator check](#d502-replays) covers the signed stage energy and a six-step sealed grid.

<a id="fr84-reservoir-solvability"></a>

## 11 December 2026 · Invertibility of the two-reservoir diffusion solve

In concentration coordinates the backward-Euler matrix is `V + Bᵀ W B`. Here `V` is the positive diagonal volume matrix, `B` takes the concentration difference at each face, and `W` contains the nonnegative timestep times each conductance. Mathlib gives positive definiteness of this sum. Eliminating the voxel concentrations preserves positive definiteness, so the two-reservoir determinant is strictly positive and the two-face formula solves both equations for every right-hand side. This includes zero-conductance faces. [Lean proof](CellsProofs/Tissue/ReservoirFaceBalance.lean) · [Engine factorization](https://github.com/Eidosoma/Cells/blob/a028a1385a7ad81a146d6fe6b5976e0c64b42227/src/cells/numerics/continuum_grid.py#L489)

On published engine `a028a1385`, nine CPU factor comparisons covered one, two and five voxels per line, one, three and four parallel lines, unequal reservoirs, and three diffusivities including zero. Both columns of each native inverse agreed with a direct solve retaining all voxels and both reservoirs. The largest entry of the residual `S × native_inverse − I` was below 3.34 × 10⁻¹⁶ in absolute value. Reversing one coupling sign failed the identity control. This comparison checks ordinary float64 coefficients. [Comparison driver](checks/reservoir_faces.py)

<a id="item5-release-history"></a>

## 11 December 2026 · Release windows and disk restarts across the Item 5 host changes

The same three RNA release-window worlds and two unlabelled disk-restart worlds ran on the [pre-Item 5 Lean snapshot](https://github.com/Eidosoma/Cells/commit/ef0bc404b3bb20f8620fe8c10709c12dc10b5727) and the [published merge](https://github.com/Eidosoma/Cells/commit/a028a1385a7ad81a146d6fe6b5976e0c64b42227). All 616 arrays across ten archives matched in dtype, shape and bytes, including time and step arrays. The window comparison retained all 39 shared physical readouts and the separate and reused cohort observations. The unlabelled restart retained all 65 state fields at 4, 6, 8 and 10 seconds under both machine-return policies. These worlds have one occupant throughout. [Capture driver](checks/release_history_arrays.py) · [Window reference](checks/arrival_windows.py) · [Disk checkpoint](checks/release_restart.py)

<a id="fr89-fumarase-modifier"></a>

## 11 December 2026 · Fumarase conversion and equilibrium under added phosphate

Two laboratories recorded greater conversion at two hours with added phosphate. In Kitahara's preparation about 40% of sodium fumarate had reacted in the control and 63% with 47.6 mM added phosphate. In Clutterbuck's muscle preparation the paired polarimetric measurements gave 2.02 and 2.94 g malate at 0 and 52 mM added phosphate. Both muscle time courses were still rising at the last sample. [Kitahara et al., Fig. 3 and Table 3](https://doi.org/10.2323/jgam.6.108) · [Clutterbuck, printed p. 1197](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/327a/1252244/2dc70b818043/biochemj01136-0039.png)

Kitahara reported plateau malate/fumarate of 4.4 in both arms. With crystalline pig-heart enzyme, Bock and Alberty measured about 4.8 across phosphate concentrations at fixed pH 7.3, 25 °C and 0.50 M ionic strength. The apparent quotient changed when ionic strength varied with phosphate. Their fixed-strength endpoint series lacks matching rate measurements under those conditions. A second preparation measuring both the rate change and the plateau in matched arms remains open. [Bock and Alberty, Fig. 1](https://doi.org/10.1021/ja01104a043) · [Companion kinetic study](https://doi.org/10.1021/ja01638a053) · [Measurement records](checks/data/saturable_reaction.json)

<a id="fr89-saturable-kinetics"></a>

## 11 December 2026 · Reversible saturable reaction rates and heat

For an enabled reaction at positive concentrations and capacity, the sign of its flux is opposite to the sign of its forward free-energy change. Either saturation denominator, a positive basal-Hill factor and every allowed affinity share preserve the same Haldane equilibrium and nonnegative instantaneous dissipation. Lean also bounds the equilibrium relaxation rate by the smaller of the trace and the maximum species-row bound. On the permitted step interval the SSPRK gain is one for a neutral mode and strictly below one for a positive relaxation rate and positive step. The spectral proof applies at equilibrium. [Rate and heat proofs](CellsProofs/Chemistry/SaturableReaction.lean) · [Spectral bound](CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cells operator and public law](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/docs/library/cells/operators/operator.local_species_reactions@1.md#L127)

On published engine `37c5629f4`, NumPy and compiled CPU JAX passed 768 active observations and 128 disabled-route observations. The largest absolute difference from the 80-digit rate and affinity calculation was 2.23 × 10⁻¹⁶ or less. The five-route Jacobian at unit equilibrium matched the independent dense matrix entry by entry. Its largest relaxation rate was 2.47134 s⁻¹ against the sparse bound 3.58333 s⁻¹. In the four-species mixed-node example, the endpoint heat share was −1.56789 × 10⁻⁵ pJ. The engine booked the positive stage integral of 2.13334 × 10⁻⁵ pJ and closed the energy balance within 1.11 × 10⁻¹⁵ pJ. [CPU replay](checks/saturable_reaction.py) · [Cases and measurements](checks/data/saturable_reaction.json)

Two controls exposed distinct float64 failures on this engine. Both passed in the [12 December replay after D499](#fr89-landed-replay). Both use a 1 pL compartment, A ⇌ B, zero standard-potential difference, unit activity standard, and empty saturation and factor maps.

| Control | Exact or high-precision reference | NumPy and compiled CPU JAX |
| --- | --- | --- |
| A = 4 mM, B = 3.96, 4.00, 4.04 mM, capacity 10³⁰⁸ mM/s, share 2 | Net +1.003 × 10³⁰⁶, 0, −9.975 × 10³⁰⁵ fmol/s. Both complete one-way fluxes are finite. | Net +∞, NaN, −∞. The dominant exponential overflows before multiplication by the small difference. Halving capacity restores all three results. |
| A = B = 100 mM, capacity 10³⁰⁶ mM/s, share 1, half-step 10⁻³⁰⁷ s | Net zero, both one-way fluxes 10³⁰⁸ fmol/s, consumption number 0.1, spectral number 0.2. | Fluxes are finite. The spectral midpoint adds the two rates before halving. The stage returns a nonfinite bound and the public operator refuses the step. The row product can also overflow before division by stock. |

The table preserves the original observations on `37c5629f4`. [Net-rate expressions](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2823) · [Spectral arithmetic](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2885)

Two independent labs measured rabbit-muscle phosphoglucose isomerase equilibrium from both directions at 30 °C. Using only their published forward and reverse kinetic fits, the Haldane predictions for F6P/G6P are 0.404 and 0.317. The separately assayed ratios are 0.298 and 0.300. The first study used different additives in the kinetic and endpoint assays. Neither study establishes a common quantitative tolerance or chooses between the two Cells denominators. In a separate fumarase experiment, adding phosphate increased the fraction of sodium fumarate consumed by two hours from about 40% to 63%. The plateau malate/fumarate ratio was 4.4 in both arms to the printed precision. The phosphate-arm ratio was inferred from residual fumarate. [Kahana et al., Tables I–II](https://doi.org/10.1016/S0021-9258(18)64594-6) · [Dyson and Noltmann, Table I and Fig. 13](https://doi.org/10.1016/S0021-9258(18)93559-3) · [Kitahara et al., Fig. 3 and Table 3](https://doi.org/10.2323/jgam.6.108)

<a id="fr84-reservoir-faces"></a>

## 11 December 2026 · Face transfers and finite reservoirs

Lean sums the signed transfers at each voxel across all directional sweeps and port debits. For a closed neutral grid, explicit convex mixing and implicit diffusion both dissipate ideal free energy. The implicit identity follows from the local inventory equations, including the reservoir endpoints. The total energy drop equals the heat with zero outer-boundary work. The original two-face elimination assumed a nonzero Schur determinant. The [positive-volume proof](#fr84-reservoir-solvability) derives it from the physical inputs. [Face and reservoir proofs](CellsProofs/Tissue/ReservoirFaceBalance.lean) · [Native reservoir sweep](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/numerics/continuum_grid.py#L1030)

The composite operator’s three-dimensional neutral and buffered readouts closed each voxel balance within 6.53 × 10⁻¹⁶ fmol. The neutral case includes a prescribed 0.125 fmol port debit. Reversing the x-face orientation fails the balance on both grids. On a one-voxel neutral chamber between 4 and 7 pL reservoirs, NumPy and compiled CPU JAX gave 0.25774269 pJ of heat and exactly zero boundary work. An independent dense Crank–Nicolson solve agreed within 1.57 × 10⁻¹⁶ fmol, and a 90-digit energy inventory agreed within 2.78 × 10⁻¹⁶ pJ. With two 10¹² pL reservoirs, both signed increments survived even when adding them to the displayed total rounded back to the starting inventory. A simultaneous experimental measurement of reservoirs, voxel stocks and signed face transfers remains open. [Replay](checks/reservoir_faces.py)

<a id="fr88-force-free-resistance"></a>

## 11 December 2026 · Resistance and power of a force-free body

Given a symmetric positive-definite body-and-shaft resistance in consistent units, solving the body coordinates at zero applied load leaves a positive-definite shaft resistance. For every shaft speed the reduced dissipation equals the mechanical power of the full body and shafts. The proof specializes Mathlib’s Schur-complement identity. [Lean proof](CellsProofs/Transport/GrandResistance.lean) · [Mathlib identity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/SchurComplement.lean#L458)

The public CPU coupling recovered a prescribed Schur complement for one and two shafts, under ordinary scaling and with body diagonal scales differing by about 10¹⁴. Across ten directions and scale cases the largest relative difference between full and reduced power was 4.45 × 10⁻¹⁶ or less. The constructor refused each indefinite control with positive diagonal. Rodenborn et al. measured thrust and torque while translation was constrained and drag in a separate towing test. Measuring both the body and shaft power during the same freely translating run remains open. [CPU replay](checks/grand_resistance.py) · [Native solve](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/execution/live_session.py#L195) · [Rodenborn et al., Fig. 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC3562768/#fig07)

<a id="fr84-buffered-field-mixing"></a>

## 10 December 2026 · Mixing heat in a buffered field

When buffered parcels mix, their total ligand and total binder add. Their free ligand, free binder and bound complex can all change as they equilibrate. Lean proves that the isothermal ideal free-energy loss equals a volume-weighted sum of nonnegative divergences between each starting composition and the final equilibrium. For a parcel of positive volume at positive temperature, its contribution vanishes exactly when its species concentrations already match the destination. The theorem permits any finite set of forms with positive destination concentrations and a common concentration standard. The replay specializes it to one ligand and one monoprotic binder. [Proof](CellsProofs/Tissue/BufferedFieldMixing.lean) · [Mathlib positivity and equality](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145)

On Wave 2 revision `a890f2577`, all 22 observations across eight cases passed in NumPy and compiled CPU JAX. An independent 90-digit calculation equilibrates the three chemical forms and compares the grid free-energy change, each port’s staged energy and heat, and the amount returned to every voxel. The largest per-port heat difference was 3.56 × 10⁻¹⁵ pJ and the largest energy-balance residual was 2.00 × 10⁻¹⁵ pJ. For two initially identical voxels at 310 K, uptake and secretion of 0.25 fmol gave 0.444232 and 0.398302 pJ. A single-voxel return and a zero-transfer control each gave exactly zero. Assigning the debit in proportion to ligand stock in one heterogeneous field gave −0.629984 pJ, while the fractional-volume return gave +1.398837 pJ. Every tested two-port order preserved the final grid, debits and per-port heat bit for bit within each backend. The composite host also completed a zero-transfer boundary through its public operator. [Published engine](https://github.com/Eidosoma/Cells/commit/a890f25777e975331012a699cb2eb6eea0a8cdc1) · [Replay](checks/buffered_field_mixing.py) · [Input cases and primary sources](checks/data/buffered_field_mixing.json)

The separate endpoint control extends the earlier neutral-solute finding to the buffered return kernel. Two equal ports fully occupy a voxel initially containing 1 fmol each of ligand and binder. They return 2⁻⁵⁵ and 2⁻⁵⁴ fmol ligand and all the binder. The exact final ligand stock is 3 × 2⁻⁵⁵ fmol. In float64 the summed debit rounds to 1 fmol. Both backends and both orders refused, returned the original grid and zeroed all slot debits. Increasing both ligand returns sixteenfold gave the exact positive endpoint 3 × 2⁻⁵¹ fmol in all four observations. This diagnostic supplies positive endpoint amounts directly to the kernel. Reachability through inner transport in a biological preparation remains open. [Buffered scatter and positivity check](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L3516) · [Earlier neutral endpoint control](#fr84-landed-multiport)

Two independent labs measured ionization enthalpy by calorimetry and equilibrium constants by potentiometry. Fukada and Takahashi report opposite enthalpy signs for two buffers at 25 °C. Shoghi et al. report a sign change for benzoic acid between 25 and 35 °C. A direct comparison with the Cells quantity would require the initial and final free-energy inventories of the same mixing event at a common temperature. Both studies provide context for buffer chemistry. The wet-lab verdict on mixing loss remains open. [Fukada and Takahashi](https://pubmed.ncbi.nlm.nih.gov/9779785/) · [NIST Tables 7.30 and 7.36](https://srd.nist.gov/JPCRD/jpcrd615.pdf) · [Shoghi et al., Tables 2 and 5](https://doi.org/10.1016/j.jpba.2009.01.037)

<a id="fr84-landed-multiport"></a>

## 9 December 2026 · Shared-voxel exchange on the published engine

On published revision `f8d84c32e`, both NumPy and compiled CPU JAX passed all 32 ordinary heat observations and all 12 trace-stock observations. The largest ordinary energy residual was 8.33 × 10⁻¹⁷ pJ. The largest scaled trace-stock heat error was 1.03 × 10⁻¹⁵ against the 440-digit reference (tolerance 10⁻¹³). Both backends returned the same three-port allocation in all six orders. In a separate two-port test, both orders refused and rolled back. Exact arithmetic leaves 3 × 2⁻⁵⁵ fmol in the voxel, while the summed float64 debit rounds to the full initial stock. The order check passes and the exact-endpoint check fails. [Published engine](https://github.com/Eidosoma/Cells/commit/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a) · [Endpoint and order replay](checks/overlapping_field_exchange.py) · [Ordinary heat](checks/overlapping_field_heat.py) · [Trace-stock heat](checks/overlapping_field_trace_heat.py)

<a id="root-assembly-cycle"></a>

## 9 December 2026 · Cycles in a connected assembly

The pool stores occupied sites and active bonds in two 32-bit words. Lean maps marked bonds to distinct unordered pairs of occupied sites and specializes Mathlib’s tree theorem. For a connected graph without self-loops, the number of set bond bits is at least the number of set site bits exactly when the graph contains a cycle. NumPy and the compiled observable agreed with an independent union-find traversal on all 3,963 connected examples (3,856 acyclic, 107 cyclic). Changing the comparison from ≥ to > missed 105 examples. A pentagon plus an isolated site illustrates the connectivity assumption. It has a cycle with five edges and six vertices, and the pool rejects it. The proof covers the topology readout. A biological response to detecting a ring would need its own evidence. [Proof](CellsProofs/Assembly/RootCycle.lean) · [Mathlib tree theorem](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Combinatorics/SimpleGraph/Acyclic.lean#L225) · [Compiled comparison](checks/assembly_root_cycle.py)

<a id="cav12-test-current"></a>

## 9 December 2026 · CaV1.2 availability measured by peak current

The voltage-only law gives a rising activation target with half point −20 mV, a falling inactivation target with half point −70 mV, and an open fraction m²h for divalent calcium. Lean proves the two orders, gate-time bounds (5–25 and 20–70 ms), and preservation of the opening interval under gate advancement. On the tissue host, target and time-constant values at 181 clamps matched the independent 80-digit kinetics. The replay applied each conditioning and test sequence to both gates, sampled 4,001 times during the test and read the inward population current at its peak. Normalized peaks agreed with independently maximized continuous pulse solutions to a relative tolerance of 8 × 10⁻⁶ and absolute tolerance of 2 × 10⁻¹⁴. [Proof](CellsProofs/Transport/IonChannels.lean) · [Native clamp replay](checks/cav12_availability.py) · [Protocols and markers](checks/data/cav12_availability.json)

Each row compares the peak test current after conditioning at −20 mV with the peak after conditioning at −40 mV. This within-preparation ratio cancels the common current scale. The measured ratios use figure markers, independently of the published Boltzmann fits. Bath and cell concentrations are held during each computational pulse. The model carries calcium in every row, so the barium arms test the voltage response only.

| Preparation and carrier | Conditioning, recovery and test | Measured ratio (approx.) | Cells |
| --- | --- | ---: | ---: |
| Li et al., 10 mM calcium | 10 s, recovery unspecified, 0 mV for 50 ms | 0.41 / 0.65 = 0.63 | 0.055 with immediate test |
| Li et al., 10 mM barium | Same paired pulses | 0.18 / 0.46 = 0.39 | 0.055 with immediate test |
| Shin et al., 10 mM barium | 10 s, recovery unspecified, +10 mV for 100 ms | 0.72 / 0.98 = 0.73 | 0.053 with immediate test |
| Lacinová and Hofmann, 20 mM calcium | 5 s, then 5 ms at −80 mV, then a 40 ms test at the I–V peak | ≈0.705 / 0.94 = 0.75 | 0.993 at +20 mV, 0.992 at +30 mV |

Li et al. divided by a preceding test in the same sweep. Shin et al. normalized to the peak after −60 mV conditioning. In these two studies the default replay started at equilibrium at −100 mV and assumed immediate testing. Using −80 or −100 mV and a 5 or 20 ms recovery gave 1.018–1.046 for Li and 0.996–1.036 for Shin. Thus the model comparison is sensitive even to a short unreported interval. Lacinová and Hofmann reported the interval and used an I–V peak test. Their population I–V curve brackets that test near +20 to +30 mV, with individual test commands unavailable. The model retained nearly equal peak currents there, while the reported central markers fell about 25%. Marker covariance is unavailable. The calcium preparations differed in regulatory proteins and calcium handling. Absolute peak currents, carrier-specific changes and a common set of biological kinetics remain open. [Li et al., Fig. 5D](https://pmc.ncbi.nlm.nih.gov/articles/PMC3704197/#F5) · [Shin et al., Fig. 2B](https://pmc.ncbi.nlm.nih.gov/articles/PMC11421635/#Fig2) · [Lacinová and Hofmann, Figs. 1A and 5A](https://doi.org/10.1016/j.abb.2005.02.025)

<a id="fr82-sugar-phosphotransfer"></a>

## 9 December 2026 · PEP-dependent sugar transport

The four signed rates for a forward cycle are −1 external sugar, −1 internal PEP, +1 internal sugar phosphate and +1 internal pyruvate per unit extent. With the declared base-form charges, charge balances separately on each side. For positive activities and a positive forward prefactor, the external sugar at stall is exp(g₀) × sugar phosphate × pyruvate / PEP. Multiplying PEP by four divides this root by four. Multiplying pyruvate by four multiplies the root by four. The forward/reverse ratio is external sugar divided by its stall value. [Proof](CellsProofs/Chemistry/SugarPhosphotransfer.lean)

The compiled transporter on the resolved pump tissue model matched uptake, reversal and equilibrium across four chemical loads and three voltages. Its 36 states had zero charge and external work. The largest absolute rate error was 2.61 × 10⁻¹⁸ fmol/s. The external sugar row crossed zero at 0.5, 0.125, 1 and 2 mM, respectively, at −120, 0 and +60 mV under synthetic standards. Each root was within 10⁻¹² mM of its prediction. Changing voltage left the rates, material rows and heat bitwise identical within each chemical clamp. [Compiled replay](checks/sugar_phosphotransfer.py)

Two independent labs observed forward sugar uptake coupled to PEP phosphate. In whole cells, Thompson and Thomas measured first-minute tangents of 9.9 for sugar uptake and 10.7 for PEP depletion, both in µmol per gram dry cells per minute. Their ratio was 0.925 against the compiled 1.00. The paper provides no error for that ratio. In membrane vesicles, Kaback recovered donor label in sugar phosphate. Combined donor and product label approached the initial donor label, with a co-migrating phosphoglycerate contribution to the donor spot. The latter assay measures label recovery. A second absolute uptake/depletion ratio, paired pyruvate and a biochemical reversal series remain open. [Thompson and Thomas, Figs. 2 and 4](https://doi.org/10.1128/jb.130.2.583-595.1977) · [Kaback, Fig. 7 and Table III](https://doi.org/10.1016/S0021-9258(19)34196-1)

<a id="hill-product-response"></a>

## 9 December 2026 · Independent Hill reads and channel opening

For any finite set of reads at positive concentrations, Lean proves that the dimensionless product lies in (0, 1] and gives the signed derivative of its logarithm with respect to each log concentration. A padded read contributes one and has zero slope. At zero concentration an activating read with positive exponent sets the product to zero and an inhibiting read has unit factor. The optional grn-lean check specializes the two upstream dose-ordering proofs to a read with fixed background. Seven compiled mixed-read controls matched a 90-digit power-form reference to 1.12 × 10⁻¹⁶ absolute factor error. Three single-read zero controls returned 0, 1 and 1 for activation, inhibition and padding. [Proof](CellsProofs/Chemistry/HillProduct.lean) · [Optional upstream check](checks/hill/Response.lean) · [Compiled replay](checks/hill/product.py)

If steady channel open probability is a fixed scale times independent IP₃ and calcium factors, raising IP₃ must give the same fold change at either calcium level. Three corners of a positive concentration grid then determine the fourth. The compiled tissue host preserved this identity at the concentrations of both papers. The comparison below uses published mean markers retrospectively. It assumes a constant background within each preparation and uses no fitted Hill parameters.

| Preparation | Calcium levels (µM) | Measured IP₃ gain at low and high calcium | Fourth opening probability from three corners | Measured fourth |
| --- | ---: | ---: | ---: | ---: |
| Canine cerebellar channels, IP₃ 0.2 to 2 µM | 0.10, 0.30 | ≈1.69, 10.83 | ≈0.405% | ≈2.6% |
| Rat type-3 channels, IP₃ 3 to 10 µM | 2.0, ≈5.2 | ≈1.52, 2.81 | ≈39.6% | ≈73% |

The first series reports SEM for five experiments at each IP₃ level and corrects between-channel variation in maximum opening. A constant multiplier per IP₃ series cancels in the gain ratio. The second reports SEM and 44, 130, 7 and 17 analyzed current traces across the four points. The 130-trace SEM is obscured in the artwork. Neither grid supplies the covariance for uncertainty on the four-corner ratio. Both central-value comparisons challenge assigning the whole response to a separable factor. The preparations have different receptor contexts, and the host exposes a modifier of transfer. A full native channel replay and a matched-subtype replication remain open. [Kaftan et al., Figs. 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2229389/#F2) · [Vais et al., Fig. 1C](https://pmc.ncbi.nlm.nih.gov/articles/PMC3514735/#fig1)

<a id="fr84-trace-secretion"></a>

## 9 December 2026 · Heat of secretion into a trace-loaded voxel

The trace-stock check compares each port’s heat and stage energy, both final stocks and the normalized total energy residual with a 440-digit free-energy reference. A first voxel starts at 10⁻³⁰⁰ fmol. At stocks of 10¹⁰ and 10³⁰ fmol in the second voxel, the secreting port returns ten times its start. A third control at 10³⁰ fmol returns 1 + 10⁻¹⁰ times its start. The checks use the binary64 input values, both port orders and both NumPy and compiled CPU JAX. Each port is scored on its own scale. [Replay and tolerance](checks/overlapping_field_trace_heat.py)

The earlier candidate passed two of twelve observations and underbooked one port’s heat by as much as 19.94%. The revised candidate passed all twelve. The largest scaled per-port heat error was 1.03 × 10⁻¹⁵, and the largest normalized balance residual was 3.11 × 10⁻¹⁶, both below 10⁻¹³. All 32 ordinary backend/order observations still passed. These results concern numerical heat on the reviewed candidate. A separate port-order replay on the same candidate reproduced the rounded allocation in every order. Both orders refused and rolled back at the exact positive endpoint of 3 × 2⁻⁵⁵ fmol. Qualification on a published multi-port engine remains open. [Ordinary cases](#fr84-shared-heat) · [Endpoint and order control](#fr84-overlapping-partition)

<a id="fr84-shared-heat"></a>

## 9 December 2026 · Heat from simultaneous field returns

For a neutral solute, Lean proves that the change in staging free energy at the effective port volumes minus the grid free-energy change equals the heat released on sampling and return. Each term is nonnegative for proportional uptake and uniform secretion. Active ports divide the untouched portion’s return heat in proportion to their volume shares at that voxel. This includes the case where a port occupies its allocated volume but transfers no solute, leaving that volume in the untouched portion. [Proof and assumptions](CellsProofs/Tissue/OverlappingFieldHeat.lean)

At 310 K two ports each drew 0.5 fmol from the same 1 fmol voxel. Returning 0.25 and 0.75 fmol restored the voxel exactly. Their return heat was 0.197727 and 0.139439 pJ, totaling 0.337166 pJ. Returning 0.75 fmol from both produced zero mixing heat despite the net secretion. For a three-port partial overlap, the two active ports were assigned 0.346383 and 0.221637 pJ and the idle port received zero. Omitting the untouched parcel or splitting its heat equally misses the active ports’ separate readouts. [Inputs, independent energy ledger and replay](checks/overlapping_field_heat.py)

The reference uses rational voxel allocations and 72-digit decimal logarithms. Six controls cover 16 port orderings. On the Phase 2a candidate, NumPy and compiled CPU JAX matched every port’s heat and staging energy. The largest absolute energy residual was 8.33 × 10⁻¹⁷ pJ. At the published baseline the driver exposes the reference and reports that the multi-port kernel is unavailable. Its engine registration awaits a landed revision. The previously reviewed candidate also passed the port-order controls for allocation and rollback. At the deep-depletion boundary both orders refused the positive exact endpoint. Calorimetry paired with individual donor and field inventories remains open. [Port-order and endpoint criteria](#fr84-overlapping-partition)

<a id="fr82-respiratory-quinone"></a>

## 9 December 2026 · Charge, stall and heat in two respiratory laws

In the nonpumping NADH law a chemical proton is consumed on the N side and transmembrane charge is zero. In the quinol oxidase law, one O₂ accepts four electrons and the population declares 0–12 outward proton equivalents. At a positive count h, increasing oxygen activity by a factor f at fixed pH and quinone ratio shifts the stall voltage by −RT ln(f)/(F h), with voltage measured N minus P. At h = 0 the stall is entirely chemical. Lean proves these statements, the direction of both rates, their saturation bounds, detailed balance and nonnegative dissipation. [Respiratory proofs](CellsProofs/Chemistry/RespiratoryQuinone.lean)

On the resolved pump tissue model, the compiled transporter probe matched analytical rates, signed stoichiometric rows, charge, heat and forward/reverse ratios in 378 population states at 310.15 K. Across the 12 positive counts, all 24 O₂-row voltage zeros met the 10⁻⁸ mV tolerance. The largest error in the predicted fourfold oxygen shift was 2.54 × 10⁻¹² mV. At h = 8 the shift was −4.63138 mV. The nonpumping NADH law stalled at 1 mM NAD and the zero-charge oxidase at 0.125 mM O₂ across all three voltage clamps in these synthetic standards. [Compiled checks and inputs](checks/respiratory_quinone.py)

Two independent preparations of wild-type *E. coli* bo₃ released more than one outward proton equivalent per electron. The 1997 study measured 1.75 ± 0.08 (SD, 11 experiments). The 2019 study measured 1.72 ± 0.24 and 1.83 ± 0.04 (two reconstitutions per medium, spread unspecified). Both used calibrated bulk acidification after an oxygen pulse and share an orientation protocol. These central estimates correspond to 7.00, 6.88 and 7.32 outward H⁺ per O₂. Cells gives 8 for its ideal eight-proton population. One outward H⁺ per electron is supplied by quinol oxidation. Subtracting that contribution infers an additional 0.72–0.83 H⁺ per electron. Effective tight coupling at exactly 8 remains open. [Verkhovskaya et al., Fig. 1 and Table 1](https://doi.org/10.1073/pnas.94.19.10128) · [Graf et al., Fig. 4 and Table 1](https://doi.org/10.1038/s41598-019-40723-2)

For type-II NADH oxidation, bacterial vesicle controls distinguish respiratory turnover from gradient formation. Yeast Ndi1 reduces quinone in reconstituted membranes, and a separate cellular bypass restores oxygen consumption while membrane potential stays low. A paired measurement of isolated Ndi1 turnover and translocated protons with a quantitative detection limit is still missing. [Bacterial vesicles](https://doi.org/10.1021/bi00398a029) · [Ndi1 activity, Fig. 4A](https://doi.org/10.1074/jbc.M115.641498) · [Respiration and potential, Fig. 3E,G](https://doi.org/10.1016/j.molcel.2015.12.002) · [Measurement manifest](checks/data/respiratory_quinone.json)

<a id="fr84-overlapping-partition"></a>

## 9 December 2026 · Several ports drawing on one field voxel

For each port, divide its footprint weights by the largest total load among the voxels it touches, with a divisor of at least one. The sum allocated in each voxel is then at most one and at most its original load. Scaling the sampled amount and volume together preserves the concentration seen by the port. Lean proves that positive stocks stay positive, even at full allocation, and that the change across the grid equals the sum of the individual stage changes. Renaming the ports preserves the exact allocations and voxel return. These results cover simultaneous uptake and secretion of a neutral species at fixed footprints. [Lean theorems](CellsProofs/Tissue/OverlappingFieldExchange.lean)

Six controls use rational arithmetic on the input values and cover 16 declaration orderings. In the three-port partial-overlap case, an initial grid of (1, 2, 4) fmol ends at (0.85, 1.95, 4) fmol in all six orders. Two nearest ports that fully occupy one voxel must return the sum of their endpoints. Starting at 1 fmol, positive endpoints of 2⁻⁵⁵ and 2⁻⁵⁴ therefore leave exactly 3 × 2⁻⁵⁵ fmol. Rounding each debit to binary64, then their sum, then adding it to the initial stock gives zero in this case. Both results are reproducible without an engine run. [Exact inputs and reference calculation](checks/overlapping_field_exchange.py)

The CPU driver judges declaration order and endpoint recovery separately. It compares the grid, admission decision and slot debits aligned by port name on NumPy and compiled JAX. A refusal must restore the entire input state. In the initial Phase 2a candidate, the ordinary mixed-exchange endpoints 0.60 and 0.35 fmol differed by one ULP after port reversal. Under deep depletion one order accepted 2⁻⁵⁴ fmol and the other refused. A nearby control recovered both endpoints' sum in both orders. These inputs prescribe stage endpoints at the public operator boundary. Whether an unforced trajectory reaches the extreme case is open. A second control permutes three legal weight rows. At one voxel they contribute 1, 2⁻⁵³ and 2⁻⁵³. In the initial candidate four of six orders gave a load of 1, and two gave the exact 1 + 2⁻⁵² on both backends. This tests the allocation before any material is returned. [CPU replay](checks/overlapping_field_exchange.py)

Two experiments measure complementary parts of a shared-field exchange. Koop-Jakobsen et al. resolve overlapping oxygenated zones around roots in two low-marsh preparations. Their calibrated images give the oxygen distribution in a plane. Paul and Dhar track both droplets of an evaporating pair, using shape to estimate each one's loss. They infer the local vapor humidity from that loss. Measuring each donor's inventory change and the independently calibrated gain in the full shared field during the same interval remains open. [Root oxygen maps, Fig. 2](https://doi.org/10.3389/fpls.2021.669751) · [Paired droplet measurements](https://doi.org/10.1115/1.4055674) · [Measurement details](checks/data/overlapping_field_exchange.json)

<a id="synthase-gear-stall"></a>

## 9 December 2026 · ATP-synthase stall under a change in nucleotide load

Let h protons cross the membrane per cycle and a ATP be made. At positive capacity, the pump stalls when the proton-motive force per proton equals a/h times the chemical cost of making one ATP. The rate changes sign on either side. The one-ATP law includes water in its standard energy. The multi-ATP law books one neutral water per ATP on the P side. At fixed water activity and catalytic-side pH, changing ATP/(ADP·Pi) from Q₁ to Q₂ shifts stall by (a/h)(RT/F) ln(Q₂/Q₁). The standard energy cancels. The twelve synthase theorems specialize the existing ATP-cycle proof and its generalized geometric-sum identity. [Proof](CellsProofs/Chemistry/ATPSynthase.lean) · [Geometric-sum specialization](CellsProofs/Chemistry/MitochondrialStall.lean)

At engine revision `de9bfe8a6`, we solved for the zero of the compiled ATP production row in 12 configurations at baseline, with doubled ATP and with halved P-side water. All 36 roots were within 6.7 × 10⁻¹³ mV of their analytical values. The checks include zero and negative N-side proton coefficients, different affinity shares, signed charge, the ATP row per extent, and one-way flux ratios on each side of stall. Four existing thermodynamics and compiled-world tests also passed, including finite water and the energy ledgers. [Replay](checks/atp_synthase_stall.py) · [Engine revision](https://github.com/Eidosoma/Cells/commit/de9bfe8a617fc92bdc5b24fa39ef89bd3e8ac81c)

Two laboratories measured the proton gradient at zero net ATP production after changing nucleotide load. A tight gear of ten protons per three ATP comes from independent structures for each enzyme. We scored shifts within each preparation and used neither study's fitted H⁺/ATP ratio or standard energy as input. The assumed conversion treats the reported concentrations as proportional to free activities across the two conditions. [Yeast structure](https://doi.org/10.1074/jbc.M110.124529) · [Bacillus structure](https://doi.org/10.7554/eLife.43128) · [Conditions and measurement uncertainty](checks/data/atp_synthase_loads.json)

| Preparation and measured change | Observed stall shift | Cells, 10 H⁺ per 3 ATP | Cells, 3 H⁺ per ATP |
| --- | ---: | ---: | ---: |
| Bacillus PS3, 32-fold rise in Q at fixed pH difference, 25 °C | +25 mV interpolated, +20 to +30 mV from adjacent mean-rate signs | +26.71 mV | +29.68 mV |
| Yeast mitochondria, 170.5-fold rise in Q at nominal +60 mV, 23 °C | +0.74 pH after hydrolysis correction, +0.86 raw | +0.6695 pH | +0.7439 pH |

Both shifts have the predicted direction. The Bacillus sign bracket contains both gears. The yeast corrected endpoints carry ±0.03 pH each. Subtracting their limits gives +0.68 to +0.80 pH, so the ten-proton prediction is 0.0105 pH below the low end. The limits describe rate-curve interpolation. They give no joint confidence interval or allowance for free-activity uncertainty. The same two experiments appear under separate direction and magnitude questions in the register. Neither measured simultaneous proton and ATP flux. [Soga et al., Table S2 and Fig. S1A](https://pmc.ncbi.nlm.nih.gov/articles/PMC5441743/#t02) · [Petersen et al., Tables S2 and S4](https://www.atpase.uni-freiburg.de/dokumente/publikationen/2012_petersen_pnas.pdf#page=9)

<a id="landed-reference-intervals"></a>

## 9 December 2026 · Joint reaction-reference intervals on the landed engine

For repeated independent estimates of one scalar free energy, Lean proves that a common value exists exactly when every lower endpoint is at or below every upper endpoint. The proof chooses the greatest lower endpoint. At `de9bfe8a6` the public audit rejected both orderings of the three inconsistent bands and the two extremes alone. In the original ordering its joint certificate found a 3 RT residual against a 2 RT allowance plus rounding. The replay independently verifies the rejecting coefficients against the supplied stoichiometry and bands. The audit admitted both the touching point at 0 and the interval [0.25, 1] RT. This closes the earlier order-dependent finding for this control. The theorem covers repeated scalar estimates. The engine's general network solver has a broader domain. [Historical result](#fr68-reference-intervals) · [Proof](CellsProofs/Chemistry/ReactionCycles.lean) · [Five controls](checks/thermodynamic_reference_intervals.py)

<a id="landed-field-depletion"></a>

## 9 December 2026 · Near-depletion rounding and rollback on the landed engine

At `de9bfe8a6` the stage free-energy difference stayed finite and matched the 70-digit endpoint reference for all nine single-voxel controls. All seven ordinary exchange cases passed. For three adjacent starting stocks, the float64 debit left the requested endpoint at one full predecessor spacing. At half that spacing the two even starting significands refused and rolled back. The odd one admitted a remainder twice the requested endpoint. All three quarter-spacing cases refused. Every refused public state was preserved bit for bit, and all nine admission and stored-stock outcomes matched independent rounding of the exact rational debit. Only three of the nine reached the exact target with zero heat. The strict endpoint comparison stays failed, while the float64 boundary comparison passes. D493 documents both tie outcomes on main. [Initial failure](#fr84-finite-exchange) · [Replay](checks/continuum_field_exchange.py) · [Corrected design](https://github.com/Eidosoma/Cells/blob/d7788d4c49531ba38e75a44a677da11012ef2531/docs/MOVING_FIELD_EXCHANGE_DESIGN.md#L227)

<a id="fr78-serial-rotor"></a>

## 9 December 2026 · Load, speed and stall of the two-step ion-driven rotor

For an active two-step motor at fixed ionic drive and concentrations, the exact forward/reverse rate ratio is exp(−(x + w)). Stall occurs when the opposing work per step equals the available ionic energy. The derivative of net rate with respect to opposing work is strictly negative. On a single shaft with nonnegative viscous drag, any steady rate is unique, and increasing drag lowers a positive steady rate. Twelve Lean theorems cover these statements, the zero-capacity case and the energy lower bound on ions per turn. They specialize the existing ATP-cycle flux identity and Mathlib's exponential derivative and mean value theorem. The registered law sets the drive split to ½. [Proof](CellsProofs/Transport/SerialRotor.lean) · [Engine law](../src/cells/laws/cycles/ion_rotary_serial.py)

At engine revision `ffcb791ae`, the compiled CPU float64 scalar solver admitted all 60 combinations of intermediate energy, opposing work and drag, including stall, reversal and a load 2⁻²⁸ kBT below stall. Against a 70-digit two-step calculation, the largest absolute rate error was 5.72 × 10⁻¹⁶ cycles/s per rotor and the largest relative load-slope error was 5.48 × 10⁻¹⁶. The existing coupled-shaft and buffered-membrane tests also passed, including the energy ledgers and checkpoint restart. The strict drag-order theorem applies to one shaft. [Replay](checks/serial_rotor.py) · [Coupled-world controls](../tests/unit/test_cycle_kind.py#L4249) · [Restart control](../tests/unit/test_rotary_load_free_rotors.py#L220)

Lo et al. measured single-stator speed at nominal sodium-motive force −188 mV, pH 7.0 and 85 mM external sodium. The black markers in Fig. 3A give the following rounded readings. Estimated torque uses bead drag and the same speed measurement. The Table S1 drive comes from earlier cell measurements. [Marker readings, uncertainty and provenance](checks/data/lo2013_rotor_loads.json) · [Fig. 3A and Table S1](https://groups.physics.ox.ac.uk/molecularmotors/pdfs%20of%20papers/PNAS%20Lo%20Torque-speed-smf%20with%20SI%202013.pdf#page=3)

| Load, highest drag first | Speed (Hz) | Torque (pN·nm) |
| --- | ---: | ---: |
| 1.00 µm polystyrene | 9 | 182 |
| 0.75 µm polystyrene | 17 | 182 |
| 0.50 µm polystyrene | 41 | 186 |
| 0.35 µm polystyrene | 73 | 158 |
| 0.20 µm polystyrene | 111 | 125 |
| 0.10 µm gold, hook-mounted | 209 | 8 |

Speed rises at every reduction in prescribed load. This ordering uses no fitted Cells parameters. Of the 15 pairwise torque comparisons, 12 central readings have the predicted ordering, two run the other way and one ties. All three exceptions involve the high-load plateau, where the plotted torque bars overlap. The points summarize different motors. The five polystyrene conditions used 30–50 cells each. The gold probe used a different attachment. There is no per-point covariance for a statistical test of the plateau slope. [Measurement methods](https://doi.org/10.1073/pnas.1301664110)

At the largest central torque, 186 pN·nm, one turn costs 2π × 186 pN·nm. A monovalent ion at the nominal drive supplies 30.12 pN·nm, giving a conditional lower limit of 38.8 ions per turn during forward rotation. At those central values the compiled law runs backward with 38 steps per turn and forward with 39. This uses one ion per step. The measured spread in torque and uncertainty in drive preclude assigning an integer coupling from this point. All six points are at finite speed. Wang et al. directly stopped proton-driven motors with a magnetic load and inferred 249.7 ± 37.4 pN·nm per stator from 20 motors. A quantitative sodium-motor stall comparison still needs stall torque, ionic drive and independent coupling in the same preparation. [Lo et al., Fig. 4](https://doi.org/10.1073/pnas.1301664110) · [Wang et al., Figs. 2–3](https://doi.org/10.1128/mbio.00782-22)

<a id="fr84-finite-exchange"></a>

## 9 December 2026 · Finite material and heat exchange with a continuum field

For a single neutral species and one finite port, fourteen Lean theorems relate the change in the staging volume to the amounts debited or credited across its voxels. The same ideal free energy and voxel volume apply on both sides. The stage free-energy change minus the summed field change equals the heat of pre-mixing and return mixing. Both uptake and secretion have nonnegative heat. Mathlib supplies convexity of relative entropy and strict convexity of the ideal mixing energy. The axiom reports contain only `propext`, `Classical.choice` and `Quot.sound`. [Proof](CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Engine kernel](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/src/cells/numerics/continuum_grid.py#L850)

At `8cd57e352`, seven compiled CPU FP64 cases matched a 70-digit independent endpoint calculation. The largest material residual was 6.7 × 10⁻¹⁶ fmol and the largest heat difference was 3.6 × 10⁻¹⁵ pJ. The compiled composite-world test also passed through moving and stationary depletion, secretion and the shared-stock ledger. [Replay](checks/continuum_field_exchange.py) · [Composite-world controls](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/tests/unit/test_exchange_current_area_runs.py#L306)

**Correction to Theorem 3, item 3(ii).** With two equal weights, each voxel initially at 1 fmol in 1 pL at 310 K, reducing the stage from 1 to 0.5 fmol leaves 0.75 fmol per voxel and releases 0.218956 pJ. Raising it to 1.5 fmol leaves 1.25 fmol per voxel and releases 0.129747 pJ. In a uniform field the pre-mixing term vanishes. Mixing the returned fraction with the untouched stock gives strictly positive heat whenever the stage stock changes and any weight lies strictly between zero and one. Zero transfer and a single active voxel give zero heat in exact arithmetic. The compiled kernel agrees. [Design statement](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/docs/MOVING_FIELD_EXCHANGE_DESIGN.md#L224)

**Historical numerical finding at `8cd57e352`.** The [landed recheck](#landed-field-depletion) records finite endpoint energies and both float64 tie outcomes. At a one-voxel footprint starting at 1 fmol, a prescribed positive end stock of 2⁻⁵³ fmol was accepted. At 2⁻⁵⁴ fmol, float64 rounds the debit `1 − end` to 1. Subtracting it from the voxel produces zero, and the kernel's stage free-energy change becomes nonfinite. The public operator half-step refuses the exchange and retains the original voxel. The controls use the same parsed moving-port world, whose 0.25 fmol reference represents both prescribed endpoints exactly. They exercise the exchange boundary directly. Whether an unforced inner trajectory reaches the failing endpoint remains open. [Operator boundary](../src/cells/operators/continuum_field_exchange.py#L1438) · [Replay and controls](checks/continuum_field_exchange.py)

Chabanon et al. imaged a dye plume leaving a single vesicle. Kursula et al. calibrated the dissolved oxygen field around a shrinking bubble, with a detection limit near 3.5 mg/L. The measurements establish localized release. The paired donor loss, complete field gain and heat for one finite exchange remain open. [Vesicle, Fig. 4C–D](https://doi.org/10.1016/j.bpj.2017.03.018) · [Oxygen field, Figs. 5–8](https://doi.org/10.1007/s12650-026-01115-7) · [Oxygen images and calibration](https://doi.org/10.15480/882.15833)

<a id="fr68-reference-intervals"></a>

## 9 December 2026 · FR-68 audit of independent reaction references

At engine revision `8cd57e352`, three independent estimates of the same neutral reaction free energy were set to 0, +1.5 and −1.5 in units of RT, each with an admissible band of ±1. The high estimate requires a value of at least +0.5 and the low estimate requires at most −0.5. When the zero estimate had the first ID, `cells audit-thermodynamics` exited 0. Both selected cycle residuals had magnitude 1.5 against an allowance of 2 plus rounding. Exchanging only the IDs of the zero and high estimates gave exit 2. The newly selected high–low cycle had residual 3 against 2 plus rounding. The extreme pair alone also gave exit 2. A control with estimates 0, +1 and −1 admitted the common value 0 and gave exit 0. [Reproduce all four cases](checks/thermodynamic_reference_intervals.py) · [Audit specification, §3.3](../docs/THERMODYNAMIC_CONSISTENCY_DESIGN.md#33-unified-stoichiometric-network-and-exact-rational-nullspace-loop-closure)

At that revision the public audit checked a basis of cycles. With nonzero uncertainty bands, its verdict could depend on reference IDs and leave incompatible estimates undetected. A claim of joint consistency would require one set of species potentials satisfying all the bands simultaneously. The existing Lean closure theorem assumes a single set of exact species potentials. The [landed interval recheck](#landed-reference-intervals) records the joint-feasibility fix. [Exact closure theorem](CellsProofs/Chemistry/ReactionCycles.lean)

### New coverage and experimental leads

At that revision the four FR-82 cycles and the FR-84 continuum-field exchange operator had open entries in the catalog. CPU replays of ATP cargo stall, reversible symport, sodium–calcium exchange and the scalar loaded rotor reproduced their frozen outputs byte for byte. The continuum operator's finite exchange identity is a direct proof target. For coupled rotors, D492 identifies total viscous heat as the quantity invariant under shaft reordering. [Law coverage](COVERAGE.md#registered-laws) · [Operator coverage](COVERAGE.md#registered-operators) · [Finite field exchange](../docs/MOVING_FIELD_EXCHANGE_DESIGN.md) · [Coupled rotor heat](../docs/COUPLED_ROTARY_LOAD_DESIGN.md)

For FR-82 ATP synthase, independent laboratories estimated 2.9 ± 0.2 H⁺/ATP in yeast and 3.3 ± 0.1 in thermophilic Bacillus PS3. Both inferred coupling from the driving force at zero net ATP turnover. These values can anchor separate stall comparisons for the two enzymes. Direct, simultaneous H⁺ and ATP flux measurements remain open. [Petersen et al., Fig. 4](https://doi.org/10.1073/pnas.1202799109) · [Soga et al., Fig. 3](https://doi.org/10.1073/pnas.1700801114)

<a id="atp-cargo-stall"></a>

## 7 December 2026 · Held-fuel ATP transport of charged and neutral cargo

For `cells.cycle.atp_driven_transporter_mass_action_positive@2`, one forward cycle consumes one maintained ATP at N and moves n cargo molecules from N to P. Let g be the hydrolysis free energy in units of RT, z the cargo valence, and ψ = F(V_N − V_P)/(RT). The proved charged stall is ψ = (ln(c_P/c_N) + g/n)/z. A positive cycle flux requires z(ψ − ψ_stall) > 0. A neutral cargo stalls at g + n ln(c_P/c_N) = 0 at every voltage. These statements assume an active population, positive free concentrations and the law’s domain. Six Lean theorems specialize the cycle law and use only `propext`, `Classical.choice` and `Quot.sound`. [Lean proof](CellsProofs/Transport/ATPCargo.lean) · [Engine law](../src/cells/laws/pumps/atp_transporter_v2.py)

The compiled CPU replay covered n = 1 through 4 with valences −2, −1, 0, +1 and +2. It reversed the host orientation at n = 2 and doubled ADP in a second series. Across 32 current zeros the largest absolute error was 1.21 × 10⁻¹² mV. All 16 shifts from doubling ADP matched within 1.54 × 10⁻¹² mV. The eight neutral cases carried cargo at zero current and stalled when the chemical drive was balanced. All 120 comparisons of net and one-way rates agreed with the 60-digit reference within 4.31 × 10⁻¹⁵ of the sum of the one-way rates. The prior symport and sodium–calcium exchanger replays also returned byte-identical reports on the engine with FR-78. [CPU replay](checks/atp_cargo.py) · [Independent decimal rate](../tests/unit/test_cycle_kind.py#L2007)

Briskin and colleagues found current suppression around −147 mV (−149 mV in the abstract) in a red-beet plasma membrane pump. They held cis pH at 7.5 and trans pH at 5.0. At one proton per ATP, their estimated hydrolysis energy of −7.36 kcal/mol and their printed 59 mV per pH unit give a compiled stall at −171.66 mV, 24.66 mV more negative than the value in the Results. The replay represents the estimated total fuel drive once and uses the paper’s pH coefficient because the bilayer assay temperature was unreported. The earlier red-beet vesicle study supplied the coupling from proton influx and ATP hydrolysis. It shares the first author. In Figure 6 the voltage endpoint has no reported uncertainty or resolved negative-current branch. Free nucleotide activities and pump-associated leakage at stall remain open. The quantitative agreement is not assessable. [Current, Fig. 6 and Eqs. 2–3](https://doi.org/10.1104/pp.108.1.393) · [Vesicle coupling measurement](https://doi.org/10.1104/pp.95.1.242) · [Replay inputs](checks/data/briskin1995_pump_stall.json)

<a id="sodium-calcium-exchange"></a>

## 7 December 2026 · Sodium–calcium exchanger reversal in two preparations

With the cell as the N endpoint, each forward cycle imports three Na⁺, exports one Ca²⁺ and carries one elementary charge inward. Six Lean theorems specialize the cycle flux to the symmetric barrier, give its active reversal at 3 E_Na − 2 E_Ca and relate the direction of calcium transport to that voltage. Changing intracellular sodium by a factor f moves reversal by −3 (RT/F) ln(f) with the other concentrations held fixed. The axiom reports list `propext`, `Classical.choice` and `Quot.sound`. [Proof](CellsProofs/Transport/SodiumCalciumExchange.lean) · [Engine law](../src/cells/laws/cycles/sodium_calcium_exchange_symmetric_barrier.py)

The CPU replay located the zero of the compiled outward current for three choices of capacity and half-saturations at each of five ionic conditions. All 15 zeros were within 5 × 10⁻¹⁴ mV of the analytic reversal. Signed charge, the four ion rows, nonnegative heat and both one-way rates passed their numerical controls. The 4:1 alternative gave a resolved nonzero current in the registered 3:1 engine at all five conditions. This is a comparison of current reversal using supplied free concentrations. The rate constants were chosen for the numerical controls. [Replay driver](checks/sodium_calcium_exchange.py) · [Primary measurements and input assumptions](checks/data/ncx_current_reversals.json)

| Preparation and condition | Intracellular Na (mM) | Observed reversal (mV) | Cells 3:1 (mV) |
| --- | ---: | ---: | ---: |
| Hinata, whole cell, initial washout, −20 mV hold | 20 | −22 ± 2 | −21.15 |
| Hinata, whole cell, initial washout, −90 mV hold | 20 | −19 ± 4 | −21.15 |
| Fujioka, excised patch | 9 | +42.5 | +19.68 |
| Fujioka, excised patch | 15 | +15.0 | −21.21 |
| Fujioka, excised patch | 25 | +5.0 | −62.10 |
| Fujioka, excised patch | 40 | −29.5 | −99.73 |

Hinata’s early means both fall within one reported SEM of the prediction from the specified pipette and bath concentrations. For the −90 mV hold, Table 3 gives seven cells and the Results give five. At the later −20 mV-hold endpoint the two sources also give different SEMs. Figure 3’s intracellular calcium measurements used a different condition. [Hinata et al., Fig. 5 and Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290698/#tbl3)

Fujioka’s four numbers are fitted current zeros from illustrative traces, with no error bars for those zeros. At 25 mM intracellular sodium the same paper separately gives an apparent 4.1 ± 0.3 sodium ions per calcium (SD, seven patches), inferred from reversal and bulk concentrations. The replay uses 36.5 °C, the midpoint of the recorded solution-temperature range. The two groups had distinct authors and preparations. Their results differ on applying fixed 3:1 coupling to bulk concentrations. Membrane-face activities and calcium flux at the measured current zeros remain open. [Fujioka et al., Figs. 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2269815/)

<a id="reversible-symport"></a>

## 7 December 2026 · Reversal of the two electroneutral symport laws

For both cycle laws, let P and N be the products of free concentrations at the two endpoints, with each ion raised to its count per cycle. Net import from P to N is capacity × availability × (P − N)/(P + N). Seven Lean theorems relate this to the engine’s tanh form, derive each law’s log affinity and establish direction, stall, the capacity bound and nonnegative heat. The stall equivalence assumes positive available capacity. All seven use only `propext`, `Classical.choice` and `Quot.sound`. [Lean proof](CellsProofs/Transport/ReversibleSymport.lean) · [Two-ion law](../src/cells/laws/cycles/electroneutral_symport_reversible_tanh.py) · [1 Na, 1 K, 2 anion law](../src/cells/laws/cycles/na_k_2anion_symport_reversible_tanh.py)

The compiled CPU stage ran the three synthetic salts (1:1, 1:2 and 2:1) and the Na/K/two-anion cycle at eight concentration settings, three availabilities and two voltages. All 192 rates agreed with a separate 60-digit product calculation within the engine test’s allowance of 2 × 10⁻¹³ times the available capacity. At unit capacity the maximum absolute error across the replay was 1.78 × 10⁻¹⁵ fmol/s. Charge transport was zero and heat nonnegative throughout. A synthetic anion-count control gave −1/17 fmol/s for two anions. Substituting one anion predicts +1/7. [Frozen source revision](https://github.com/Eidosoma/Cells/commit/f2d45914c033d290fb61384aa0929add1c886c34) · [Compiled replay](checks/reversible_symport.py) · [Decimal reference](https://github.com/Eidosoma/Cells/blob/f2d45914c033d290fb61384aa0929add1c886c34/tests/unit/test_cycle_kind.py#L2025-L2036)

Haas, Schmidt and McManus measured net sodium change in duck red cells over ten minutes. Subtracting the furosemide series gives approximately −5.8, −0.4, +6.8 and +11.5 mmol/kg cell solids at 25, 50, 100 and 150 mM extracellular chloride. At the reported initial concentrations, the 1:1:2 model puts reversal at 64.47 mM, inside the sampled 50–100 mM sign bracket. The points nearly coincide at 50 mM, the drawn curves cross near 52 mM, and the figure gives no pointwise flux errors. The comparison supports the chloride-driven change in direction. Absolute rate, precise reversal and ion activities during those ten minutes remain open. [Haas et al., Fig. 7](https://doi.org/10.1085/jgp.80.1.125) · [Inputs and graph-reading limits](checks/data/haas1982_symport_reversal.json)

The independent-lab search found one-way tracer uptake in kidney cells and inhibitor-sensitive net uptake in Ehrlich cells. A matched chloride series with net cation movement measured on both sides of reversal could not be verified in those records. The duck-cell comparison therefore has one dataset. [McRoberts et al.](https://pubmed.ncbi.nlm.nih.gov/6277890/) · [Geck et al.](https://pubmed.ncbi.nlm.nih.gov/7407122/)

## 7 December 2026 · Steady uptake, rotor work and both-daughter division

Nine Lean 4.19 theorems cover the active uptake reduction, rotor energy at two endpoints and material in a dividing population. Their axiom reports list `propext`, `Classical.choice` and `Quot.sound`. The CPU float64 comparisons used the engine at [850707327](https://github.com/Eidosoma/Cells/commit/850707327ed7050ce68f3d2e9e920027523b2c6e).

<a id="steady-site-uptake"></a>

**Site uptake (D462).** For an active epoch let a be the association coefficient including its multiplier, i the internalisation rate, ℓ the sum of dissociation and internalisation rates, c the free ligand concentration, B the bound amount and S the capacity. Lean gives K_M = ℓ/a and proves that patch uptake agrees with iB at steady occupancy. At any occupancy the explicit-minus-reduced uptake is −i (dB/dt)/(a c + ℓ). This identifies the observable that diagnoses the reduction during a transient. Three engine checks passed, including the fully reduced and mixed compiled worlds. Three active epochs gave K_M of 0.003, 0.005 and 0.009 mM. The idle epoch gave zero maximum uptake. In the mixed world uptake exceeded 5% of the starting external pool, and free and internal amount differences each stayed within twice the declared epsilon cap on that pool’s scale. [Proof](CellsProofs/Chemistry/SingleSiteBinding.lean) · [Epoch map](../tests/unit/test_site_occupancy.py#L1746) · [Mixed patches](../tests/unit/test_static_lod_site_sink_mixed.py#L70) · [Full reduction and restart](../tests/unit/test_static_lod_site_sink_runs.py#L122)

Two independent groups measured surface-bound and internalised EGF in the same samples. Wiley and Cunningham observed approximately steady surface binding at 0.03 ng/mL over 15 min and estimated an internalisation rate of 0.166 min⁻¹. Felder et al. measured both pools after three doses in a different preparation. Their fitted rates decreased from 0.47 to 0.29 to 0.20 min⁻¹ as nominal EGF increased from 0.5 to 3 to 18 nM. Both groups used uptake measurements to estimate the rates. The reduced law still lacks a prediction against held-out uptake with independently determined rates and measured free ligand over time. [Wiley and Cunningham, Figs. 6–8](https://doi.org/10.1016/S0021-9258(18)34709-4) · [Felder et al., Fig. 3 and Table II](https://doi.org/10.1083/jcb.117.1.203) · [Conditions and uncertainty](checks/data/site_uptake_observations.json)

<a id="rotor-trapezoid-work"></a>

**Loaded rotor (FR-71/72).** With signed speed ω, applied torque and positive drag γ, the work delivered by the turning population plus external work equals Nγω² after unit conversion. Using the same trapezoid for all three quantities preserves that balance. From the nine compiled speed observations in an eight-step reversal, we reconstructed each booked increment. Speeds ranged from −749.47 to +98.37 rad/s. The smallest drag-heat increment was 4.21 × 10⁻¹¹ pJ. Maximum absolute differences were 9.31 × 10⁻²⁵ pJ for drag heat, 2.07 × 10⁻²⁵ pJ for external work and 6.86 × 10⁻²² pJ for population work (rounded up). Squaring the average speed missed a step by 3.29 × 10⁻¹¹ pJ. The FR-72 host control caught a missing companion work field, and the buffered composite test passed on the same engine. A simultaneous biological measurement of speed, torque and heat through reversal remains open. [Proof](CellsProofs/Transport/LoadedRotor.lean) · [Endpoint replay](checks/rotor_trapezoid.py) · [Independent FR-72 qualification and buffered composite](https://github.com/Eidosoma/Cells/blob/850707327ed7050ce68f3d2e9e920027523b2c6e/docs/DECISIONS.md#L2658)

<a id="both-daughter-inventory"></a>

**Both daughters (FR-73).** The proof follows one conserved count through a common finite bath, occupied slots, ranked splits and extinction. From one founder, each committed split adds two births to the life table. In the compiled growth fixture A and B interconvert, so the conserved count is A + B. Its final bath and membranes retained all 43 units after 160 events. Ten divisions produced 21 life records. In the loss fixture, 23 divisions produced 47 lives, including 24 extinct descendants. With one slot the engine returned `incomplete` after five events with one life and zero splits. All three saved ledgers closed. The test also checked each daughter’s species count at the split. A wet-lab comparison would need a common bath and both daughters followed over successive divisions. [Proof](CellsProofs/Chemistry/BranchingDivision.lean) · [Compiled fixtures and saved tables](../tests/unit/test_assembly_lineages_v2_size_division.py#L284)

## 2 December 2026 · Routing, loaded transport and vesicle mechanics

The CPU float64 replays used a clean snapshot of `2578756de`. Its engine and validation trees are those of main at `cb1a5c4d4`. The four groups of engine regression tests passed 22 cases in total. Lean 4.19 checked 20 new theorem declarations. Their axiom reports list `propext`, `Classical.choice` and `Quot.sound`.

<a id="routed-wash-replays"></a>

**Liquid routing.** The existing wash fixtures now enter the engine as paired draw and refill portions via the engine's takeover map. Four schedules agreed with independent tracer balances within 7.11 × 10⁻¹⁵ fmol. The 1/2 and 3/7 controls kept ion removal and supply identical at every saved row. Whole exchange retained the 2⁻⁵⁰ target and the host refused the unresolved 2⁻⁶⁰ target. In the wall fixture the half exchange drew 30 fmol of free ligand and left the bound wall stock at 10 fmol until binding resumed. The three regional samples collected 8, 5 and 6.5 fmol above background. Twelve node exchanges in four wells closed the label balances within 4.45 × 10⁻¹⁶ fmol. The paired physiology driver also ran through the new wall event. These comparisons exercise discrete draw and refill at equal volumes. [Takeover map](../validation/liquid_routing/takeover.py#L197) · [Inventory](checks/compartment_wash.py) · [Wall](checks/wall_wash.py) · [Regional draw](checks/regional_sampling.py) · [Labels](checks/label_wash.py) · [Paired endpoints](checks/paired_response_endpoints.py)

<a id="loaded-rotor-rate"></a>

**Loaded rotor (FR-61/62).** The exact-real rate exists between zero and the drag-free rate, is unique, and its absolute error is bounded by the absolute exact residual, both in cycles/s per rotor. Seven compiled stage cases covered forward and reverse rotation, stall and near-stall, zero drag, and load shares 0 and 1. Against an 80-digit calculation the largest observed rate error was 4.98 × 10⁻¹⁷ cycles/s (rounded up). Omitting drag missed both directional controls. Eight engine test cases also passed, including the turned-rotor composite and its restart. The registered v2 verdict remains FAIL under D459. D460 repaired the step-doubled energy check on its failing input. [Stage replay](checks/loaded_rotor.py) · [Compiled world](../tests/unit/test_rotary_load_runs.py#L96) · [Registered verdict and subsequent repair](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/docs/DECISIONS.md#L2382)

<a id="fr59-empty-pump"></a>

**Empty-pool sodium–potassium pump (FR-59).** Nine engine cases passed, including the decimal directional-rate comparisons, positive-interior equivalence and a compiled world in which reverse cycling filled an initially empty external potassium pool. Device and host checks agreed across restart cuts. The Lean results establish the rate law on nonnegative ion pools with positive saturation constants. Heat and fuel work have separate numerical checks in the compiled world. [Directional-rate controls](../tests/unit/test_kinetic_pump.py#L250) · [Empty-pool world and first-law checks](../tests/unit/test_initially_empty_rows.py#L140)

<a id="fr39-vesicle-mechanics"></a>

**Vesicle mechanics (FR-39).** Both the swelling world and the open-pore episode passed. The latter compares the compiled trajectory with an independent differential-equation solve and checks each cargo species against its convective and diffusive books. On a continuous interval with no cargo production, pure loss of well-mixed liquid cancels from the concentration derivative. Inward water flow and diffusive cargo loss still affect it. [Swelling world](../tests/unit/test_assembly_lineages_v2_permeating_lumen.py#L263) · [Pore and cargo comparison](../tests/unit/test_assembly_lineages_v2_pore_episode.py#L228)

Chabanon et al. show a dye plume during a visible osmotic opening in Fig. 4C–D and Movie S7. The normalized lumen trace in Fig. 4B comes from a different movie. Kirchhofer's Fig. 5.5 pairs one vesosome's membrane images with its own calcein trace. Its fluorescence fell before opening and continued after resealing, and the preparation was osmotically balanced. Both sources locate leakage in time. A quantitative comparison still needs synchronized pore geometry, volume and calibrated dissolved-cargo amount with uncertainty in the same osmotic episode. [Chabanon et al.](https://doi.org/10.1016/j.bpj.2017.03.018) · [Kirchhofer, Fig. 5.5](https://doi.org/10.25932/publishup-52842) · [Observation manifest](checks/data/vesicle_pore_cargo.json)

<a id="fr60-potential-work"></a>

**Scheduled potential work (FR-60).** At unchanged counts, summing each occupied site's change in external potential gives the change in free energy in kBT. Three engine checks passed, including work reconstructed from held counts, reversal of the schedule in frozen worlds, and deliberately incorrect bookings. [Work calculation](../src/cells/models/assembly_lineages_v2/potential_change.py#L191) · [Compiled controls](../tests/unit/test_assembly_lineages_v2_ledger.py#L286)

<a id="fr64-block-replays"></a>

## 27 November 2026 · FR-51 blocker replays after the FR-64 voltage-shift move

Both drivers now declare an ion reversal on the population’s `voltage_shift.block`. The Kir membrane-voltage control omits the shift. The concentration driver reads `reference` only from the tagged FR-51 case description. To rerun, use the drivers and engine from the same FR-64 checkout with its root and `src/` on `PYTHONPATH`, CPU JAX and float64 enabled. The concentration driver takes the tagged reference results directory as its argument. [Kir driver](checks/kir_spermine_potassium.py) · [Concentration driver](checks/block_concentration.py) · [Reference results](https://github.com/Eidosoma/Cells/tree/1360c925e13b72089a567b639caa22c2e26d9c53/validation/fr51/references/results)

On main `2274e9e4`, the Kir replay reproduced its 24 November JSON byte for byte, including the previously scored Panama 5.4 to 60 mM comparison. All 6,546 concentration endpoint checks passed. The reported results matched for all nine reversal cases, all nine membrane-voltage controls and both deliberate failures. [Kir comparison](#fr51-two-potassium) · [Concentration bounds and controls](#fr51-concentration-bounds)

The extra chloride control passed at all 37 voltages. Two values differed in its output. The reversal differed by one float64 ULP (7.1 × 10⁻¹⁵ mV) and the minimum outside bound-to-derivative ratio by two ULPs (2.2 × 10⁻¹⁶). The clean pre-FR-64 engine at `3e4635cb` reproduced the full 24 November concentration JSON byte for byte. The run archive is `lean-fr64-block-drivers-20261127`. [FR-64 migration and bitwise checks](https://github.com/Eidosoma/Cells/blob/ff5c5fdc8d6ca7c817b5c205903b19b626065f4d/docs/FR64_VOLTAGE_SHIFT_DESIGN.md#94-what-must-stay-bit-for-bit)

<a id="fr63-holdout-audit"></a>

## 26 November 2026 · Which Kv1.5 measurements remain available for FR-63

Longobardo’s drug-free tail-current decay is a candidate for a registered comparison **inside the existing pH window**. At pH 7.4 and 6.5 the experimenters fitted the fast and slow decay times and their amplitudes. They estimated the activation midpoints from the tail amplitudes immediately after the capacitive transient. Only those midpoints set the Cells pH coefficient. The decay components share the recording protocol and may share cells with the calibration. The Lean register and drivers contain no score for them. D399 keeps FR-63 as a calibration report while the lead considers this readout. [Longobardo et al., Fig. 1, Methods and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC1572951/#fig1) · [D399](https://github.com/Eidosoma/Cells/blob/378559e8ecfe6c485256af6cbb0d2eac843b335b/docs/DECISIONS.md#L13512-L13517)

| Preparation and midpoint calibration | Additional published measurement | Use by Cells |
| --- | --- | --- |
| Trapani and Korn, HEK293, 10 mM external K, pH 7.3 and 6.8 | WT Fig. 6A also labels pH 6.2, 8.0 and 8.5. The caption leaves external K unspecified. The Methods describe a zero-added-K control and the Results discuss using 10 mM K to isolate the shift. Fig. 6C normalizes the same midpoint series to a fit across pH. | All three extra levels are outside the window. Fig. 1B’s 75 ms step at 0 mV supplied no fit input. The 21 November replay already scored the acid/control current, 0.745 ± 0.019 (SEM, eight cells), against 0.72131 from Fig. 1F. [Figs. 1 and 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC1302603/#fig6) · [Recorded score](#kv15-ph-activation) |
| Longobardo et al., Ltk− cells, 4 mM external K, pH 7.4 and 6.5 | Fig. 1B reports an untreated midpoint at pH 10.0 (13 cells, CAPS buffer). Fig. 2 also shows a measured group near pH 5.5 (five cells) and uses pH 10 as its reference. Its 6.5 and 7.4 markers each have 21 observations, whereas the pooled Fig. 1 results give 27 and 38. The extra acidic group’s bath details and overlap are unspecified. | Both additional pH levels would test extrapolation. The +60 mV activation time constants at the two calibration pH values are already public in the Lean register as descriptive evidence. The paired replay reads the midpoints. [Fig. 1 and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC1572951/#fig1) · [Fig. 2 artwork](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/78e5/1572951/bace95444e74/134-0704251f2.jpg) · [Replay inputs](checks/paired_law_replays.py#L124-L139) |
| Kehl et al., HEK293, 3.5 mM external K, pH 7.4 and 6.4 | Figs. 3–4 measure relative maximal conductance. At 3.5 mM K, Fig. 4 covers only pH 6.4 relative to 7.4. The Fig. 10 Results mention an approximate ionic activation shift at pH 5.9 without a curve, explicit bath K, sample count or error. Fig. 9 has a 3.5 mM K saturated-tail recording at pH 5.9. | The Fig. 2 midpoints set the shift. The earlier replay already compared the 3.5 mM conductance endpoint from Fig. 2. The in-window conductance observations at intermediate pH in Figs. 3–4 use other K baths. [Kehl et al., Fig. 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290311/#fig02) · [Figs. 9–10](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290311/#fig09) · [Recorded comparison](#paired-law-replays) |

<a id="fr63-kehl-conductance"></a>

**Kehl’s pH levels for FR-63 row 6.** Figure 3 uses 0, 5 and 140 mM external K. Across those series the marker positions on the log proton-concentration axis correspond approximately to pH 5.5, 5.9, 6.4, 6.65, 6.8, 6.9, 7.4 and 8.4. The series use different subsets. The pH ≈6.8 marker belongs to the nominally K-free bath with N-methyl-D-glucamine. The Methods specify pH 7.4 as the normalization reference. [Fig. 3 artwork](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/189e/2290311/56287b6787a9/tjp0541-0009-f3.jpg) · [Methods and Fig. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290311/#fig03)

Figure 4 labels pH 5.9, 6.4 and 6.9. At 5.9 and 6.9 the K series uses 0, 5, 20 and 140 mM. At 6.4 it uses 0, 1, 3.5, 5, 10, 20, 80 and 140 mM. One caption sentence prints 5.4 for the lowest series. The figure labels and Results both give 5.9. Row 6 remains an indication for how available conductance varies with pH and K. Neither figure supplies a third activation midpoint in the calibration bath. [Fig. 4 artwork](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/189e/2290311/079427cadbee/tjp0541-0009-f4.jpg) · [Fig. 4 and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC2290311/#fig04) · [FR-63 candidate 6](https://github.com/Eidosoma/Cells/blob/03d96f54/docs/FR63_CALIBRATION_REPORT.md#4-held-out-quantities)

For the tail-decay candidate, the two protocols use a 250 ms depolarization and repolarize to **−40 mV at pH 7.4 and −30 mV at pH 6.5**. The fast and slow time constants have 38 and 24 recordings at those pH levels. The paper gives a prepulse family and describes the two-exponential fit. A registration would specify which trace to compare, the fitting interval, component ordering and criterion for a resolvable second component before scoring the simulated current. It would retain the native activation midpoint (−6.0 mV versus −14.2 mV in the control preparation). The published outcomes are visible to evidence reviewers. A new test would assess the channel with its declared shift and kinetics. [Study protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC1572951/#fig1) · [Native gate and voltage domain](https://github.com/Eidosoma/Cells/blob/ff15f0e766f8ad3e9a4c81df2c298459c9133d08/src/cells/laws/channels/kv1p5_mh.py#L20-L42)

<a id="fr55-sk2-closing"></a>

## 26 November 2026 · SK2 closing at two calcium levels

The search for FR-55 found two within-laboratory comparisons in recombinant rat SK2. One followed individual openings at three maintained calcium levels. The other recorded macroscopic current decay after two different calcium pulses ended in a common wash. Neither gives two macroscopic closing rates with different known calcium levels **during** closing. D390 keeps FR-55 closed pending that evidence. [D390 decision](https://github.com/Eidosoma/Cells/blob/9b6191bdf0800d70dcae81107378401ab3c8b474/docs/DECISIONS.md#L13251) · [Existing Cells rise-time comparison](#paired-transport-and-membrane-measurements)

In one excised rat SK2 patch at −80 mV, Hirschberg et al. held calcium at 0.4, 0.6 and 1.0 µM during entire recordings. At 0.4 and 1.0 µM the short open lifetime was 1.1 ms at both levels. The long lifetime was 13.5 and 11.9 ms, respectively. Long openings became more common, from 49% to 66%. Figure 4 gives no per-fit uncertainty. Across the five patches in Fig. 5 the authors found little change in either component lifetime over 0.4–30 µM. The separate macropatch experiment in Fig. 13A gave **57.3 ± 11.1 ms** after a 9.5 → 0 µM step (SD, six jumps in two patches). The 76 ms decay in Fig. 13B is a model prediction. [Hirschberg et al., Figs. 4, 5 and 13](https://pmc.ncbi.nlm.nih.gov/articles/PMC2217120/)

Pedarzani et al. recorded untreated SK2 currents after 0.5 and 10 µM calcium pulses. Both pulses ended in the same EGTA-buffered wash without added calcium. At 0.5 µM the illustrative trace took **about 40 ms** to fall to 1/e of its excursion. At 10 µM the corresponding trace gave **about 32 ms**, and the authors reported a mean of **39.4 ± 4.1 ms** (SD, seven experiments). The graph reads have about ±5 ms reading precision. The paper gives no absolute low-pulse group mean and leaves patch identity across the two panels unspecified. These examples show recovery on a similar timescale. They cannot establish a difference between pulse levels or a closing rate at either pulse concentration. Figure 2B reports the effect of EBIO. The approximately 80 ms low-dose result in Oliver et al. is a rise time. Pedarzani shares investigators with each earlier study. [Pedarzani et al., Fig. 2](https://doi.org/10.1074/jbc.M010001200) · [Published figure](https://web.archive.org/web/20180724072427id_/http://www.jbc.org/content/276/13/9762.full.pdf#page=3) · [Readings and scale](checks/data/fr55_sk2_closing.json) · [Oliver et al., Fig. 3](https://doi.org/10.1016/S0896-6273(00)81197-6)

For the Cells two-state law, a decay to a nonzero calcium level measures the relaxation time τ = 1/(a + b), where a is the opening rate and b the closing rate. An absolute steady open fraction at that level would allow b = (1 − P∞)/τ. The two pulse washouts constrain recovery in their common final bath. The stationary single-channel recordings constrain the component lifetimes and their weights. The earlier D351 indication about transferring one closing rate across preparations stands. [Cells proof and biological comparison](claims/regulated-state-response.md)

<a id="family-id-migration"></a>

## 26 November 2026 · Proof coverage and replays after the engine cleanup

The lane-A gate passed on `ca24625a`. Cells merged that tip unedited at `5d8a4fba`. [Merge on main](https://github.com/Eidosoma/Cells/commit/5d8a4fba8f17a44613f147df6a39e6f320ce460d)

At `805c48a4`, the declarations manifest lists 63 laws, 35 operators, six kinds and 14 models. All 55 laws and 35 operators in the previous catalog have current IDs. The existing weighted channel-block proof also matches a live declaration, bringing direct coverage to **56 of 63 laws and 35 of 35 operators**. The seven open laws are the assembly cycle observable, the CaV1.2 channel, ATP-driven transport version 2, two reversible symports, sodium–calcium exchange and the Hill product factor. The catalog places each in its scientific category. [Coverage](COVERAGE.md#registered-laws) · [Engine manifest](https://github.com/Eidosoma/Cells/blob/805c48a46cc21c54fb421391eae65278840b6325/src/cells/registry/declarations.py#L619)

The 195 recorded comparisons retain their original IDs, revisions and inputs. The coverage table uses the engine's rename map when matching them to current declarations. The checksum audit from the cleanup's first parent, `11d6b953`, to the landed checkout flagged at least one changed input for 191 comparisons across 132 claims. The 74 paired wet-lab assessments retain their measurements and verdicts. [Source-audit command](README.md#checking-whether-the-engine-code-changed) · [Translation for frozen inputs](../validation/id_table.py) · [Paired measurements](WET_LAB_EVIDENCE.md)

The migration covered 32 comparison drivers. All 109 top-level check modules imported. Of 35 CPU checks across the migrated drivers, 33 passed and two reproduced the existing numerical findings below. XC0 passed all 17 charge-admission and refusal cases. The ten Na/K channel declarations matched their Lean constructors, and the FR-38 reader recovered the producer balances from a pre-rename checkpoint. XC0, the paired law replays, the preparation controls and the FR-44 tracer wash reproduced their saved result files after translating ID metadata. Assembly mixing gave identical results before and after translation of the registered input. The Kir clamp used synthetic inputs for this check. The run bundle `lean-cleanup-parity-20261126` indexes the frozen sources and individual results in `verification.json`. [Charge admission](checks/charge_anchor.py) · [Channel declarations](checks/ion_channels.py) · [Checkpoint reader](checks/producer_replacement.py) · [Assembly mixing](checks/assembly_mixing.py)

- Rapid binding retained five backend-specific feasibility discrepancies at float64 boundaries. Both backends admitted an exact zero margin and refused a positive margin of 2⁻⁵⁴ mM. NumPy also admitted the negative-margin control. [Binding feasibility](claims/binding-equilibrium-feasibility.md#numerical-comparison)
- GARD pair catalysis version 1 again refused the two extreme-ratio steps. Their exact heat was zero and the computed residuals were 2.33 × 10⁻¹⁰ and 0.693147 kBT. Both ordinary controls passed. [Pair heat](claims/gard-pair-heat.md#numerical-comparison)

<a id="fr51-concentration-bounds"></a>

## 24 November 2026 · How concentration changes the flux of a blocked channel

FR-51 uses the K or other permeant ion’s reversal potential as one possible reference for its blocker. At fixed membrane voltage, changing that ion’s concentration changes both the free outward flux and the fraction that stays unblocked. With $b=RT/(zF)$ in volts, $V_{ref}=V-b(\ln c_o-\ln c_i)$ has derivatives $-b/c_o$ outside and $+b/c_i$ inside. Lean proves that each absolute flux derivative is bounded by the unblocked fraction times the direct constant-field coefficient, plus $|J_{free}|\,S\,|b|/c$ at the endpoint, where $S$ bounds the blocker's voltage slope. It reuses the earlier blocker and the actual positive Bernoulli evaluator. Voltage, gate state, blocker dose, temperature and the opposite endpoint are fixed. Each of the four public theorems reports only `propext`, `Classical.choice` and `Quot.sound`. [Lean proof](CellsProofs/Transport/BlockMaterialSlope.lean) · [Native terms](https://github.com/Eidosoma/Cells/blob/796f04fad35ce2bc80f256024dc01b44cc9b705b/src/cells/models/surface_pump_v3.py#L732-L792)

The CPU float64 replay ran `resolved_pump_tissue@3` and the `resolved_pump_composite@1` wrapper on frozen main `796f04fa`. The independent reference at `1360c925` supplies closed-form slopes checked by a second numerical route. All eight registered criterion E cases and the extra doubled-unit case passed at both ends. The nine cases span 3,273 distinct in-range case–voltage combinations, or 6,546 comparisons. The smallest bound divided by the reference magnitude was 0.9999999999999926, within the registered relative tolerance of 10⁻¹². Nine absolute-voltage cases gave zero for the additional material terms throughout 3,270 combinations. Their ordinary concentration dependence remains in the existing material rule. A separate chloride reversal control checked the sign (−47.86 mV) and both flux derivatives by automatic differentiation at 37 voltages. [Replay](checks/block_concentration.py) · [Tagged reference and method](https://github.com/Eidosoma/Cells/blob/1360c925e13b72089a567b639caa22c2e26d9c53/validation/fr51/references/README.md#L74-L101)

Both registered fault controls failed at both ends as intended. In B1 at +50 mV the outside derivative magnitude was 0.01066163 and the full bound was 0.01077281 fmol/s per mM. Omitting the change through reversal left 0.00005559, about 192 times too small. Reusing the 5.4 mM reversal in the 10.8 mM condition gave a bound as small as 47.2% of the outside derivative. These are synthetic fault controls. The registered biological comparison for the Panama potassium series is separate. [Registered criterion E](https://github.com/Eidosoma/Cells/blob/796f04fad35ce2bc80f256024dc01b44cc9b705b/validation/fr51/REGISTRATION.md#L182-L195) · [Fault controls](https://github.com/Eidosoma/Cells/blob/796f04fad35ce2bc80f256024dc01b44cc9b705b/validation/fr51/plants.py#L174-L197)

To reproduce the 24 November record, run `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -B checks/block_concentration.py "$REF_RESULTS"` from `lean/` at driver revision `dc07534d`, with engine `796f04fa` and its `src/` on `PYTHONPATH`. Set `REF_RESULTS` to the `validation/fr51/references/results` directory from the separate `fr51-references-2026-11-24` tag. [FR-64 replay](#fr64-block-replays)

<a id="fr65-swelling-turnover"></a>

## 24 November 2026 · What swelling experiments measure about turnover

For amount $N$ and positive water volume $V$, the endpoint change in concentration splits into net solute change per final volume and dilution of the starting pool. Its instantaneous slope is $(P-L)/V-(N/V)\dot V/V$ for gross production $P$ and loss $L$. The two Lean proofs establish these measurement identities. On `796f04fa` the definition test verified that turnover refused composition with osmotic water. The FR-65 landing on 26 November admits this combination and tests separate amount and volume readouts across restart. The preparation-matched biological replay remains open. [Readout proofs](CellsProofs/Chemistry/TurnoverVolume.lean) · [Earlier refusal test](https://github.com/Eidosoma/Cells/blob/796f04fad35ce2bc80f256024dc01b44cc9b705b/tests/unit/test_secreted_species.py#L171-L185) · [FR-65 landing](https://github.com/Eidosoma/Cells/blob/8d3f211a3d6a1588ff07d784fde65db9bfe8255c/docs/DECISIONS.md#L13466-L13477)

| Preparation and readout | Observed result | What it establishes |
| --- | --- | --- |
| Isolated rat hepatocytes, ATP amount and cell water | ATP amount rose slightly with swelling. Concentration calculated using the 45-minute water measurement fell by up to about 10% without added amino acids. | ATP dilution can coexist with a gain in ATP amount. The concentration is derived from the other measurements. [Meijer et al., Figs. 1 and 3E–F](https://doi.org/10.1111/j.1432-1033.1993.tb18053.x) |
| Trout red cells, taurine and cell water per g dry solids | During recovery from the initial swelling in the sodium bath, taurine fell by 42.97 ± 1.87 µmol/g and water by 0.37 ± 0.02 g/g (SEM, 21 experiments). At 60 min cell volume was still 116% of its pre-shock value. | Dry-mass normalization establishes a net loss of intracellular taurine. The water loss refers to recovery from the swollen state. Gross transport and degradation remain unidentified. [Guizouarn et al., Fig. 1 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2269780/) |
| Rat liver proteolysis under lower osmolarity | With no added amino acids, isolated hepatocytes accumulated 15.5 ± 1.2 and 15.5 ± 0.9 µmol valine/g dry cells at 90 min at 70 and 120 mM NaCl (SEM, 4 and 8 preparations). Adding the physiological amino-acid mixture inhibited breakdown by about 40% and 15% relative to the respective controls. Perfused livers from fed rats showed reduced release of labelled leucine with swelling. | The isolated cells came from fasted rats. The perfusion study measured water and label release in separate groups under matched protocols. A common quantitative clearance rate or a universal response to swelling remains open. [Meijer et al., Fig. 2B and Table 2](https://doi.org/10.1111/j.1432-1033.1993.tb18053.x) · [Häussinger et al., Fig. 1](https://pubmed.ncbi.nlm.nih.gov/1645299/) |

The trout record is the same dataset used for osmotic water. The ATP and proteolysis panels in the hepatocyte study are one publication, and ATP amount, protein breakdown and taurine loss are separate observables. The paired register keeps the conflicting proteolysis directions and the unresolved gross turnover comparison visible. [Liver data and assay definitions](checks/data/liver_swelling_turnover.json) · [Trout data](checks/data/guizouarn2000_water_solutes.json)

<a id="fr51-weighted-block"></a>

## 24 November 2026 · FR-51 equilibrium channel block

Lean proves the unblocked fraction lies in [0, 1] for any finite collection of modes with nonnegative weights of positive total, positive dissociation constants and a nonnegative blocker concentration. With zero blocker the fraction is one and its voltage slope is zero. Cells gives all modes the same blocker side and charge sign. Under that condition its fraction-slope bound equals the absolute derivative at every voltage. For blocked current the product rule gives the stage bound conditional on a valid conductance bound for the free current. These derivatives hold concentrations, temperature and availability fixed. The seven public theorems use the pinned Mathlib and the local single-site occupancy definition. Each reports only `propext`, `Classical.choice` and `Quot.sound`. [Lean proof](CellsProofs/Transport/OpenChannelBlock.lean) · [Native blocker](https://github.com/Eidosoma/Cells/blob/f8c6c32665c1ba8c0bcd8b687e4a7f961dc1cc5e/src/cells/laws/channels/open_channel_block.py#L69-L107)

On frozen main `f8c6c326`, the compiled CPU float64 clamp for `resolved_pump_tissue@3` and its `resolved_pump_composite@1` wrapper exercised all 18 synthetic blocker cases. Each used the 361 declared voltages from −120 to +60 mV plus the reversal and its two 0.5 mV neighbours wherever they add an in-range point. Across the 6,543 case–voltage combinations the largest relative errors were below 8 × 10⁻¹⁵ for the free fraction and 1.2 × 10⁻¹⁴ for the absolute blocker slope. The full-current derivative stayed within the stage bound. A separate four-mode automatic-differentiation control at 37 voltages agreed within 2 × 10⁻¹³, including a zero-steepness mode and a weight sum two ulps above one. Fifteen native controls passed, including compiled zero and strong block. Run `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -B checks/weighted_channel_block.py` in `lean/` with the pinned engine and its `src/` on `PYTHONPATH`. [Replay](checks/weighted_channel_block.py) · [Decimal reference](https://github.com/Eidosoma/Cells/blob/f8c6c32665c1ba8c0bcd8b687e4a7f961dc1cc5e/validation/fr51/closed_forms.py#L52-L105)

Two independent nodal sodium-channel studies found that extracellular protons blocked less at more positive voltages. Woodhull reported about 60% and 20% reductions in sodium permeability at +20 and +180 mV when bath pH fell from 7 to 5. The latter voltage exceeds the native clamp range. Mozhayeva and colleagues used instantaneous currents at pH 4.8–4.9. An independent ventricular single-channel study resolved no voltage dependence between −70 and −20 mV. The nodal pair supports the direction in that preparation. None of these measurements identifies a shared set of mode weights or tests the derivative bound quantitatively. [Woodhull, Fig. 4A](https://doi.org/10.1085/jgp.61.6.687) · [Mozhayeva et al.](https://pubmed.ncbi.nlm.nih.gov/6087908/) · [Zhang and Siegelbaum, Fig. 3B](https://doi.org/10.1085/jgp.98.6.1065) · [Measurement record](checks/data/nodal_proton_block.json)

<a id="fr51-panama-holdouts"></a>

### Panama external potassium · registration stopped under §3

**D391, 26 November 2026.** The lead stopped the comparison when the registered identification check could not distinguish the 10 mM trace. Panel E shows two strokes below the circled 10, and the legend describes the overlapping fit and measurement in panel D only. Neither reader started. The 10 and 20 mM curves remain unread and unscored. The drafted erratum was unused. The §2 engine check passed. The external-potassium composition keeps its development-only status, and the internal-potassium arm was exploratory. [D391 decision](https://github.com/Eidosoma/Cells/blob/9b6191bdf0800d70dcae81107378401ab3c8b474/docs/DECISIONS.md#L13254-L13266) · [Tagged registration, §3](https://github.com/Eidosoma/Cells/blob/28e8e73473e59a1b9cf96a3a773446057c8ba56c/validation/fr51_two_potassium/REGISTRATION.md#L46-L56) · [Figure and legend](https://pmc.ncbi.nlm.nih.gov/articles/PMC1796793/#fig03)

The registration used FR-51 engine `955765ef` with the potassium leak and internal spermine block. Its two models shared the 5.4 mM calibration, 145 mM internal potassium, 300 K and about 7 µM free blocker. Each used the same two modes, keeping their weights, midpoint offsets and effective valences fixed. Search had previously seen the published four-level fit and intermediate reversals. The earlier 5.4 to 60 mM comparison remains exploratory. [Pinned protocol and predictions](https://github.com/Eidosoma/Cells/blob/28e8e73473e59a1b9cf96a3a773446057c8ba56c/validation/fr51_two_potassium/REGISTRATION.md) · [Prior exposure, D356](https://github.com/Eidosoma/Cells/blob/f8c6c32665c1ba8c0bcd8b687e4a7f961dc1cc5e/docs/DECISIONS.md#L11607-L11616) · [Exploratory results](#fr51-two-potassium)

Two readers recorded relative currents of 0.76, 0.54, 0.33 and 0.21 at −80, −75, −70 and −65 mV in the 5.4 mM calibration trace. Linear interpolation gave a half-current voltage of **−74.05 mV** within **[−75, −70] mV**. At 10 and 20 mM the concentration-based model predicted shifts of **+15.93 and +33.85 mV**. The absolute-voltage model predicted zero. The scorer was exercised on synthetic curves only. [Frozen calibration](checks/data/panama2006_external_k_anchor.json) · [Scoring code](checks/panama_holdout_shift.py)

<a id="fr44-label-wash"></a>

## 24 November 2026 · Tracer collected and retained in a compartment wash

For a well-mixed pool of amount $n$, withdrawal $r$, supply $a$, and initial label share $s$, the label contributes $rs$ to the sample and keeps $(n-r)s$. Only the unlabelled base receives $a$. Lean proves the balance for each label and that the resulting shares sum to one. A whole wash with positive refill leaves only the base. If the pool is emptied without refill, its stored shares carry zero physical amount. For equal carrier concentrations in the old liquid and refill, an old label is diluted by the retained volume fraction. The six theorems use the pinned Mathlib and report only `propext`, `Classical.choice` and `Quot.sound`. [Wash proofs](CellsProofs/Tissue/CompartmentWash.lean) · [Engine exchange](https://github.com/Eidosoma/Cells/blob/3552e6cd19ddd1b3c12f709dd48df24b7a9aba6b/src/cells/numerics/label_shares.py#L159-L182)

On frozen main `3552e6cd`, `resolved_pump_composite@1` with `resolved_pump_tissue@3`, `neutral_arrival_labels@1` and `scheduled_compartment_wash@1` ran four isolated wells in one CPU float64 run. Each well started with 1 fmol of tagged carrier. Each refill supplied the same concentration of unlabelled carrier during an open tagging window. The largest discrepancy in either label’s inventory was about 4.44 × 10⁻¹⁶ fmol over twelve exchanges. The nine exchange controls and the compiled labelled/unlabelled twin test also passed. The twin tests cover complete exchange, cumulative samples and unchanged physical histories. [Compiled assay replay](checks/label_wash.py) · [Engine twin test](https://github.com/Eidosoma/Cells/blob/3552e6cd19ddd1b3c12f709dd48df24b7a9aba6b/tests/unit/test_neutral_labels_events.py#L163)

| Experimental readout | Observed | Cells |
| --- | --- | --- |
| Vloemans, diluted plug / undiluted diverted stock, at blank fractions 0.5, 0.8 and 0.9 of the final plug | 0.498, 0.193, 0.093 | 0.500, 0.200, 0.100 |
| Stubbington, fluorescence remaining in the same chamber after 1, 5 and 9 exchanges of 20% | ≈0.90, 0.21 and 0.05 | 0.800, 0.328 and 0.134 |

Vloemans assayed aliquots of both branches and reported wall adsorption. The metered part was diluted downstream, and no total recovery for the split was measured. Stubbington imaged one focal plane after equilibration, with SEM across three repeats. The withdrawal was unassayed. At wash five the plotted intensity is about 0.21 ± 0.06 SEM. Late signals fall below ideal dilution, and the author discusses possible fluorescence nonlinearity. Figure 3.6 has data markers through wash nine. The reference line reaches wash ten and follows the stated exchange fraction, while printed Eq. 3.7 would rise. Both experiments support the direction of dilution. The same-wash balance of measured withdrawn and remaining tracer stays open. [Vloemans, Fig. 4A](https://doi.org/10.1039/D4LC00195H) · [Stubbington, Fig. 3.6](https://etheses.durham.ac.uk/id/eprint/12771/1/ThesisLS_final.pdf#page=61)

Run `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -B checks/label_wash.py` from `lean/` with the tested engine and its `src/` on `PYTHONPATH`. It reports each measured signal, predicted concentration ratio, residual and maximum label-balance error. [Chip concentrations](checks/data/vloemans2024_dilution.json) · [Chamber readings](checks/data/stubbington2018_wash.json)

<a id="fr51-two-potassium"></a>

## 24 November 2026 · Does a Kir2.1 block curve transfer to a second potassium level?

In two independent laboratories, changing external K moved the voltage at half of the conductance reference by about 0.97–0.98 mV per mV of measured reversal shift. Each preparation supplied its own spermine concentration and calibration curve. The replay used FR-51's development engine at `7ca7c9c1` with `resolved_pump_tissue@3`, `kir2p1_mh2@1` and `open_channel_block_weighted_modes@1`. These are non-blind exploratory results for the later two-arm registration. [Decision D353](https://github.com/Eidosoma/Cells/blob/bc11ee34852c582b7c96d260eb8bc1f31a969f48/docs/DECISIONS.md#L11467)

| External K in mM, fit → evaluation | Observed half-conductance shift (mV) | Measured reversal shift (mV) | Cells concentration-based shift (mV) | RMS fraction error with measured shift | RMS with Cells shift | RMS with absolute voltage | Scored voltages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panama, 5.4 → 60 | +51.6 | +53.2 | +62.3 | 0.044 | 0.226 | 0.397 | 9 |
| Ishihara, 150 → 50 | −26.1 | −26.9 | −28.2 | 0.010 | 0.026 | 0.479 | 10 |
| Ishihara, 150 → 20 | −48.1 | −48.9 | −51.7 | 0.015 | 0.043 | 0.533 | 10 |

The shifts in column two come from interpolating the two graph readings on either side of **half the total normalized conductance**. They give an external slope of about 0.97 for Panama and 0.97 and 0.98 for Ishihara. The two Ishihara ratios share one calibration. Panama separately reports 0.98 ± 0.01 for a fitted **steep component** across four K levels in two patches. Individual patch curves and their covariance are unavailable. Panama's representative zero crossings and relative-current curves are in different panels with unspecified specimen linkage. Ishihara reports mean reversals and uses separate patches at each K, with five at 150 mM, six to eight at 50 mM and two at 20 mM. The last group lacks reported statistical errors. Representative reading precision is about 1 mV horizontally. The ten-millivolt brackets around some half crossings limit claims about the exact slope. [Panama and Lopatin, Fig. 3 and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC1796793/#fig03) · [Ishihara and Yan, Figs. 4–5](https://pubmed.ncbi.nlm.nih.gov/17640933/)

Each fit uses equally weighted normalized fractions from the first K level and two positive-slope blocking modes with effective valences within the engine's limit of eight. The two modes describe the training curve. Their fitted weights and valences lack independent identification. At the held-out K, the compiled clamp divides a blocked population's current by a matched free population's current on the same patch, with their Kir gates fixed equal. The absolute-voltage control uses the native membrane-voltage reference. To test the measured reversal shift, a diagnostic offsets the clamp command by the difference between the calculated and measured shifts. The two-mode parameters, declared dose and paired populations stay fixed throughout evaluation. Linear interpolation of the training curve gives similar errors. Each arm uses the same retained points, within the training support of both shifts and outside a 2 mV band around either reversal. The papers estimate the unblocked scale from negative-voltage current or a low-dose maximum. This comparison scores normalized conductance. Absolute current, blocker occupancy and a strict statistical equivalence margin remain open. [Graph readings and preparation details](checks/data/kir_spermine_potassium.json) · [Compiled comparison and all pointwise results](checks/kir_spermine_potassium.py)

**Internal potassium gives a different result.** With external K at 150 mM and internal spermine at 20 µM, raising internal K from 150 to 625 mM shifts the plotted half-block voltage from about −20 to −15 mV. The paper's plotted K reversal changes by about −36 mV. The corresponding FR-51 predictions are a −36.3 mV shift with a K reference and zero with an absolute-voltage reference. Both native controls reach a blocked/free current ratio of 0.5 at their predicted midpoint. The full experimental series has a fitted slope of −0.15. This is one laboratory, and the Fig. 3C group means have one to three patches per K level. Figs. 3A–B show a same-patch change. [Lopatin and Nichols, Fig. 3](https://doi.org/10.1085/jgp.108.2.105)

Lean establishes exact translation for any fixed block fraction depending on V − E when the unblocked current is nonzero in each solution. It uses Mathlib's cancellation lemmas, with `propext`, `Classical.choice` and `Quot.sound` in the real-number specialization. The paper comparison supplies the test of that fixed-fraction assumption. To reproduce the 24 November record, run `JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH="$ENGINE/src:$ENGINE" python -B checks/kir_spermine_potassium.py` from `lean/` at driver revision `369431f7`, with `ENGINE` pointing to `7ca7c9c1`. [Lean theorem](CellsProofs/Transport/IonChannels.lean#L333) · [FR-64 replay](#fr64-block-replays)

<a id="red-cell-chloride-ratio"></a>

## 24 November 2026 · Can the initial chloride ratio explain the red-cell current mismatch?

At the two mean voltages in Freedman and Novak's Fig. 6, a common constant-field permeability can fit both mean currents if intracellular chloride is **28.1 mM** with external chloride at 150 mM. The required ratio is **0.187**. Table I's initial ratio was **0.67 ± 0.02** (donor SD). Across ratios 0.65–0.69, the −103 mV calibration predicts −1.96 to −1.98 mA/g Hb at −59 mV, compared with −1.17 ± 0.13. Varying both graph voltages and currents over their digitization precision gives ratios 0.161–0.222. These ranges describe input sensitivity. The paper gives no paired intracellular chloride measurement at each voltage or donor-level covariance for these means. [Freedman and Novak, Table I and Figs. 5–6](https://pmc.ncbi.nlm.nih.gov/articles/PMC2220065/) · [Two-current inversion](checks/red_cell_chloride_ratio.py)

Fig. 5A and C reuse the same five series. Fig. 6 groups those observations by external K. Two series also appeared in the authors' 1994 paper. An independent human red-cell study measured net chloride efflux under valinomycin with tracer of matched specific activity. Its voltage series used 0.7 mM external chloride, a K-gradient estimate of voltage and the inhibitor DNDS. It supplies a distinct condition and cannot replicate the 150 mM DIDS residual-current curve. The single-permeability discrepancy stays a scope finding under D351. [Fröhlich, Leibson and Gunn, Fig. 6](https://doi.org/10.1085/jgp.81.1.127) · [Cells decision D351](https://github.com/Eidosoma/Cells/blob/8eb9bc8b032fbbabe446e073a65cbd9b32fe1729/docs/DECISIONS.md#L11377)

<a id="preparation-evidence-review"></a>

## 24 November 2026 · Which observations transfer between preparations?

| Observable | Result with the preparation’s own inputs | What the measurement resolves |
| --- | --- | --- |
| Open Kir conductance in low external K | For the Na-free Fig. 4 solutions, Ishihara’s Table 2 gives 21.3 and 48.4 mM total K against 149.1 mM. The native slope fractions are 0.378 and 0.570. The figure gives about 0.83 and 0.90. Matsuda’s independent 30/150 mM series gives 0.729 against 0.447. | This strengthens the existing comparison. The first series is cloned mouse Kir2.1. The ventricular channel in the second was untyped. Activity and whole-patch chord conductance are separate from the model’s concentration input and the unitary slope readout. [Ishihara](https://doi.org/10.1085/jgp.201711936) · [Matsuda](https://doi.org/10.1113/jphysiol.1991.sp018499) |
| Apparent valence of spermine block | Ishihara’s 4.8 mV per e-fold of high-affinity Kd corresponds to 5.33–5.37 elementary charges at 24–26 °C. Panama’s steep-component fit gives 5.0 ± 0.2 (SEM, seven patches), or 5.17 mV per e-fold at the authors’ 300 K. | A proposed blocker-only model with charge +4 and electrical distance at most one cannot reach either fitted central slope. The fits do not count displaced potassium ions. An internal-K series also shifts the block differently from an external-K series. FR-51 is still a proposed block law. [Ishihara, Fig. 3](https://doi.org/10.1113/jphysiol.2003.055434) · [Panama, Table 1](https://doi.org/10.1113/jphysiol.2005.097741) · [Lopatin, Figs. 2–3](https://doi.org/10.1085/jgp.108.2.105) |
| Proton tail reversal at the plasma membrane | Cherny’s slope is −52.4 mV per unit of bath minus pipette pH against −58.17 mV from the native proton law. Ramsey measured +53.3, +0.9 and −56.5 mV. Nominal roots over the recording temperatures are +58.56 to +58.96, zero and −58.96 to −58.56 mV. | These two datasets are whole-cell recordings. They resolve direction and approximate scale. Sasaki independently found a near-proton-equilibrium reversal. A three-lab, excised-patch slope with measured face pH and uncertainties remains open. The same-lab mitoplast comparison keeps its own verdict. [Cherny, Fig. 2](https://doi.org/10.1085/jgp.105.6.861) · [Ramsey, Fig. 1](https://doi.org/10.1038/nature04700) · [Sasaki](https://doi.org/10.1126/science.1122352) |
| Vacuolar pump current at fixed cytosolic pH | Lumen acidification shifted the yeast ATP-dependent current reversal by +13.0 mV against +112.4 mV for tight coupling. In the plant, the first measured reversal, −94.5 mV, fixes the energy offset. At lumen pH 6.5 and 5.5 Cells gives −36.3 to −35.3 and +21.8 to +23.8 mV at 20–25 °C. The measurements are −67.5 ± 10.6 and −49.6 ± 3.9 mV. | The plant offsets agree across all four tested fixed stoichiometries. The plant experiment lacks a measured nucleotide activity quotient for the ramps. The Arabidopsis data reinforce the FR-29 gradient finding. Yeast lumen pH 3.1 and actual proton/ATP counts remain separate targets. Davies’ beet data are original in the 1994 paper and replotted in Kettner Fig. 4. [Yeast, Table 2](https://doi.org/10.1016/S0006-3495(03)74789-4) · [Arabidopsis, Fig. 2](https://doi.org/10.1074/jbc.M111.310367) · [Red beet](https://doi.org/10.1073/pnas.91.18.8547) |
| Myoglobin oxygen occupancy | At 10 °C and an apparent human P50 of 0.3311 Torr from two points, three other readings gave RMSE 0.0422 with the native rapid-binding form weights. The equine fit at 37 °C and pH 7.0 gave 2.39 Torr. Cells gives half occupancy when supplied that fitted P50. | The independent observations support the approximate isotherm. A common affinity across species or temperatures and a second fit-free pointwise test remain open. Tyuma’s cited titration concerns hemoglobin. [Human myoglobin](https://doi.org/10.1016/0003-9861(58)90094-8) · [Equine myoglobin](https://doi.org/10.1152/jappl.1997.82.1.86) · [Tyuma](https://doi.org/10.1021/bi00732a004) |

Run `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -B checks/paired_preparation_controls.py` from `lean/` in the Cells environment. The Kir slope, proton reversal, tight-coupled pump and binding controls call native laws. For the existing tissue Kir2.1 population, halving prescribed availability gave a current ratio of exactly 0.5 at −20, −10, +10 and +20 mV with gates held fixed. This control establishes how the present input acts. The two spermine valences come from experimental fits. [Driver](checks/paired_preparation_controls.py) · [Measurement inputs and primary locators](checks/data/paired_preparation_controls.json) · [Paired verdicts](WET_LAB_EVIDENCE.md)

The two perfused squid series support depolarization with external K. Baker varied the internal salt and some external ions. Ohki supplied the better matched within-preparation substitution series. For K–Cl cotransport, Brugnara’s human cells show chloride driving uphill K efflux. That observation leaves the nominal concentration-product null in sheep open. In cardiac cells with Cs replacing K, both the calculated −24 mV pump reversal and the authors’ approximate −60 mV fell in a broad unresolved region. The squid and cardiac studies both support inward pump current under reverse-favouring conditions. The red-cell ghost studies measure phosphate label entering ATP. [Baker, Fig. 2](https://doi.org/10.1113/jphysiol.1962.sp007026) · [Ohki, Table 1](https://doi.org/10.2170/jjphysiol.29.373) · [Brugnara](https://doi.org/10.1152/ajpcell.1989.256.5.C994) · [Squid pump current](https://doi.org/10.1038/309450a0) · [Cardiac current, Fig. 5](https://doi.org/10.1113/jphysiol.1995.sp020690) · [Cardiac forward and reverse solutions](https://doi.org/10.1073/pnas.85.10.3412)

Lamin B1 half-lives of 4.4 and 8.40 days came from hippocampal and cortical rat cultures using different labels and readouts. In adult mouse cortex the source workbook gives 46.98 days in homogenate. For Bassoon, Dörrbaum Fig. 2C reuses tom Dieck’s images. Tsuriel’s independent local photoactivation resolves export to nearby boutons, while whole-neuron loss remains open. For RNA, Pendleton and Gasser measured continued precursor incorporation after an external label switch. Neither experiment measures survival of a cohort identified at template release. [Dörrbaum, Fig. 2](https://doi.org/10.7554/eLife.34202) · [Heo, Table 2](https://doi.org/10.1073/pnas.1720956115) · [Fornasiero, Supplementary Data 1](https://doi.org/10.1038/s41467-018-06519-0) · [tom Dieck](https://doi.org/10.1038/nmeth.3319) · [Tsuriel, Fig. 5](https://doi.org/10.1523/JNEUROSCI.4777-08.2009) · [Pendleton, Fig. 2](https://rnajournal.cshlp.org/content/24/6/778.full) · [Gasser, Fig. 5](https://doi.org/10.1002/anie.201916272)

Three proposed quantitative tests still lack a matched measurement. The ATP thermodynamic reconstructions use earlier reaction values and different Mg conventions. The full product of independently measured constants around one cycle remains open. Lagoy’s last bar is after **four** wash wells and a fill delay. Li’s fifth point is drained rinse liquid. A common fifth-rinse prediction for retained liquid would compare different quantities. Olbrich’s ramp lysis tensions at 21 °C supply neither a second temperature-resolved DOPC hold rate nor the time of first pore opening in the same vesicle. [ATP glutamine route](https://doi.org/10.1042/bj0710400) · [ATP acetyl route](https://pubmed.ncbi.nlm.nih.gov/4355193/) · [Lagoy, Fig. 1i](https://doi.org/10.1038/s41598-018-24504-x) · [Li, Fig. S-6A](https://doi.org/10.1039/C6LC01201A) · [Olbrich](https://doi.org/10.1016/S0006-3495(00)76294-1)

Mathieson’s neuronal isotope data provide a separate test of the ordering of two proteins. GM130 and Lamin B1 had fitted half-lives of 1.9 and 4.4 days in Dörrbaum’s rat neuronal culture. In Mathieson’s two mouse neuronal replicates, GM130 was 1.46 and 1.68 days, while Lamin B1 was 7.04 and 8.71 days. The much longer Lamin B1 estimates in the first columns of the same worksheet belong to B cells. Dörrbaum, Kochen, Langer and Schuman authored the rat study. The author lists are disjoint, and the verified mouse culture has its own raw mass-spectrometry accession. [Dörrbaum, Fig. 2B](https://doi.org/10.7554/eLife.34202) · [Mathieson, Supplementary Data 2 and exact cells](checks/data/mathieson2018_neuronal_turnover.json) · [Mouse neuron raw data](https://www.ebi.ac.uk/pride/archive/projects/PXD008514)

<a id="xc0-scale-aware-main"></a>

### Initial charge admission after the main repair

On Cells `82c26ddd`, the same 17 XC0 inputs admitted all 15 balanced definitions and rejected both deliberate offsets. Seven balanced definitions had been refused on `8760d5b3`. The midpoint residuals and the Lean allowance still hold. The preparation-specific membrane and binding replay also produced byte-identical JSON on the Lean candidate and the repaired engine. [XC0 driver](checks/charge_anchor.py) · [Repaired parser](https://github.com/Eidosoma/Cells/blob/82c26ddd3a7616130f8a5cbddcf2ba2b1492633b/src/cells/models/surface_tissue.py#L443) · [Numerical comparison history](claims/xc0-charge-anchor.md#numerical-comparison)

<a id="paired-law-replays"></a>

## 24 November 2026 · Which replicated observations does Cells reproduce?

All 46 previously paired observations have a Cells assessment. Seven additional comparisons bring the register to 53. This first pass flagged eight replay discrepancies for review, including Cx43, SK2, POPC and the deterministic vesicle rupture threshold. Each row names the observable, the two experiments and the scope of the replay. [Replay results and D351’s subsequent ruling](WET_LAB_EVIDENCE.md#cells-replay-results)

| Preparation and test | Cells result | Measurement and interpretation |
| --- | --- | --- |
| Red-cell chloride, calibrate at −103 mV and evaluate at −59 mV | −1.97 mA/g Hb, or −2.09 to −1.86 over the calibration and voltage figure-reading allowances | −1.17 ± 0.13 mA/g Hb (SD). The measured conductance-slope ratio is 3.67 against an upper bound of 1.49 for this constant-field preparation. The indirect current and voltage estimates lack donor-level covariance. The authors compared barrier and gating models. [Freedman and Novak](https://doi.org/10.1085/jgp.109.2.201) |
| Valinomycin bilayer K, calibrate at +110 mV and evaluate at −110 mV in the same light state | −3.84 nA, spanning −3.88 to −3.80 for 20–30 °C | About −13.5 nA, a figure reading without a replicate error. The local reversal is close. Matching the second current would require 3.52 times the fitted permeability, versus 0.59 times for red-cell chloride. Piasta’s independent bilayer points cover roughly 2 mV near reversal. A wide-range replication of the carrier shape remains open. [Pfeffermann, Fig. 2c](https://doi.org/10.1039/D5NR04234H) · [Piasta, Fig. B1](https://doi.org/10.1085/jgp.201110684) |
| Kv1.5 activation midpoint, independent acid/control baths with 10 and 4 mM K | Zero midpoint shift within 10⁻¹² mV in both normalized native tail series, including Longobardo’s different tail voltages | +11.7 and +17.3 mV. The registered gate reads voltage. A common scale within each curve cancels on normalization. Absolute activation curves depend on the pulse and tail measurement method. [Trapani and Korn](https://doi.org/10.1016/S0006-3495(03)74842-5) · [Longobardo et al.](https://doi.org/10.1038/sj.bjp.0704251) |
| Kv1.5 potassium–pH interaction, tested in the voltage domain | At +40 mV the low/4.5 mM K peak-current ratio approached 1.008 at both pH values. The fitted acid/control tail maxima at 3.5 and 140 mM K both gave 1.000 | Jäger measured near 1 and about 0.1 at nominal zero K, at pH 7.4 and 6.0. Kehl measured 0.56 ± 0.01 and 0.81 ± 0.12 for acid/control at fixed K. The second comparison uses Kehl’s complete −40 to +55 mV grid at 140 mM and the overlapping −30 to +45 mV grid at 3.5 mM. The +65 mV acidic endpoint and Trapani’s +100 mV command fall outside the law. [Jäger, Fig. 2](https://doi.org/10.1016/S0014-5793(00)02396-6) · [Kehl, Fig. 2](https://doi.org/10.1113/jphysiol.2001.014456) |
| Inward unitary conductance after lowering K without Na substitution | A high-K anchor gives 15.3 pS for 150→20 mM and 14.2 pS for 150→30 mM. At equal driving voltage the native square-root slope ratios do not depend on the common rectification parameters. | Mouse Kir2.1 gave about 35 pS and native guinea-pig ventricular channels gave 23.1 ± 1.2 pS (SD). With Na replacing K, Ishihara instead found about 18.5 pS at 20 mM K. These are slopes of nearly linear inward I–V segments. The ventricular subtype and an exact refit over each patch’s voltage window remain open. D340’s separate Kir4.1 series still differ. [Ishihara, Fig. 4](https://doi.org/10.1085/jgp.201711936) · [Matsuda, Figs. 1–2](https://doi.org/10.1113/jphysiol.1991.sp018499) |

The pH replays change the actual extracellular free-H stock while preserving compartment charge and leaving the declared channel availability fixed. The host requires positive concentrations. Jäger’s nominally zero-K condition is approached at 0.001 and 0.000001 mM. Cells uses its declared gate kinetics at 298.15 K. The pipette salt concentrations used for driving force exclude unreported KOH corrections. The paired protocol tests use normalized quantities. [Clamp driver](checks/paired_law_replays.py) · [Public-paper inputs and limitations](checks/data/paired_replay_measurements.json)

Two native surface populations with each study’s measured weights and lifetimes reproduce their fitted receptor survival curves. The seven-day totals are 0.602 and 0.541 relative to their respective fit origins. The volume replay for Viallat gives 0.309 against about 0.314 measured, alongside 0.246 against about 0.25 for Fujiwara. At the POPC temperatures tested by both groups, a single measured cold footprint gives warm/cold area 1.000. At constant tension the deterministic comparator cannot produce continuing loss. The alternative FR-31 mechanism covers tension holds. A common rate law across the DOPC ramp histograms remains open. [Receptor replays](checks/paired_law_replays.py) · [Volumetric and threshold controls](checks/paired_response_endpoints.py)

Two independent groups recovered albumin after washing expanded PTFE. The complete native draw retained all 10 fmol initially on a synthetic wall. A material-specific release curve still needs starting surface stock and timed wash fractions. In red-cell ghosts two groups found gradient-dependent, ouabain-sensitive phosphate labelling of ATP. Signed net pump turnover cannot be compared directly to the tracer signal because gross exchange contributes to labelling. Passive droplet split images from separate laboratories also show particles in both daughters. Fornell and Liu share investigators. Their quantitative estimates of liquid volume and bead count are unpaired. The field-off Sahore image establishes occupancy, while its reported 59% withdrawal volume belongs to the magnetic experiment. [Washed surfaces](WET_LAB_EVIDENCE.md#pair-albumin-washed-eptfe) · [Phosphate incorporation](WET_LAB_EVIDENCE.md#pair-ghost-gradient-atp-label) · [Droplet occupancy](WET_LAB_EVIDENCE.md#pair-withdrawal-both-daughters-occupied)

Run `python -B lean/checks/paired_law_replays.py` and `python -B lean/checks/paired_response_endpoints.py` in the Cells CPU environment with `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONPATH=src:.` from the checkout root. Both print the per-preparation results as JSON. The original Kv1.5 comparison produces byte-identical output with the optional hydrogen row omitted. [Replay inputs](checks/data/paired_replay_measurements.json)

<a id="paired-membrane-physiology"></a>

## 24 November 2026 · Reversal voltages, junction timing and receptor turnover

Hodgkin and Katz’s intact squid axons depolarized by 2 and 4 mV when bath potassium replaced sodium at 15 and 20 mM K, starting at 10 mM. In Ohki and Aono’s independent perfused axons, starting at 10 mM K gave +2.0 mV at 30 mM and +19.8 mV at 100 mM (six axons). Transferring the 1949 permeability ratios to the nominal 500 mM internal K perfusate gave +12.63 and +34.50 mV in the native constant-field flux calculation. That projection treats the nominal internal sodium and chloride as zero and omits fluoride, phosphate and calcium currents. A second comparison uses only the 1979 preparation. At fixed internal composition and fixed external chloride, exp(VF/RT) is linear in the amount of external K replacing Na. Anchoring at 10 and 350 mM, the errors at 30, 50, 100 and 200 mM were +3.76, +3.25, −0.42 and −0.83 mV. The table supplies no covariance between bath measurements. The ionic currents were unmeasured. [Squid studies](WET_LAB_EVIDENCE.md#pair-squid-potassium-substitution) · [Ohki and Aono, Table 1a](https://www.jstage.jst.go.jp/article/jjphysiol1950/29/4/29_4_373/_pdf/-char/ja#page=6)

Two independent laboratories measured proton-current reversal from tail currents. At bath pH 7.5, changing macrophage pipette pH from 6.8 to 6.0 moved the measured mean from −38.07 to −69.17 mV. The nominal native-law roots at 22 °C were −40.99 and −87.85 mV. In microglia at pipette pH 5.5, the measured reversal moved from about −31 to −86 mV across bath pH 6.3–7.8. The nominal roots at the midpoint recording temperature of 23 °C were −47.01 and −135.15 mV. The macrophage study separately measured intracellular alkalinization during long pulses. Tail-time intracellular pH remains unknown in the microglial series. Direct brown-fat and skeletal-muscle mitoplast measurements were closer to the expected one-pH-unit shift, and both came from the same laboratory. [Independent tail recordings](WET_LAB_EVIDENCE.md#pair-proton-gradient-tail-reversal) · [Mitoplast evidence and provenance](WET_LAB_EVIDENCE.md#pair-mitoplast-proton-reversal-independence)

At the same sustained −100 mV step, wild-type Cx43 currents decayed on two time scales in independent oocyte and N2a recordings. The time constants were 417 ms and 7.06 s in oocytes, and 70 ms and 931 ms in N2a pairs. We marked the single-state junction claim’s biological evidence **mixed**. It captures voltage-dependent relaxation, and both preparations resolve a second phase. A third laboratory measured 80 ± 3.8% fast and 20 ± 3.8% slow initial amplitudes at 110 mV in seven untagged Cx43 pairs. Two-component fits leave the two-gate law’s mixed amplitude unmeasured. [Single gate](WET_LAB_EVIDENCE.md#pair-cx43-single-exponential-clamp) · [Two-gate amplitude test](WET_LAB_EVIDENCE.md#pair-cx43-series-mixed-amplitude)

Two innervated mouse muscle studies found fast acetylcholine-receptor half-lives near one day and slow half-lives of 12–13 days. Independent low-occupancy labelling also followed the decline of a receptor cohort. In human adult muscle, an endplate preparation with 44.5% of the control binding-site count retained 46.3% of the control miniature current. Lizard site-density measurements support the same direction. Independent muscle and neuronal studies both detected previously exposed receptors returning to the surface. Neither measured the terminal internal receptor stock and returned area needed for a closed recycling balance. [Cohort loss](WET_LAB_EVIDENCE.md#pair-innervated-receptor-cohort-loss) · [Lifetime mixture](WET_LAB_EVIDENCE.md#pair-innervated-receptor-single-rate) · [Binding sites and current](WET_LAB_EVIDENCE.md#pair-receptor-sites-and-current) · [Recycling](WET_LAB_EVIDENCE.md#pair-receptor-return-to-surface)

Run `python -B lean/checks/paired_membrane_physiology.py` in the Cells CPU environment with the checkout root and `src` on `PYTHONPATH`. The check finds zeroes of the compiled ion fluxes and compares them with the analytical reversals. The arbitrary positive area and permeability scale cancel from the zero. These are flux-law checks. The data supply resting voltages and tail-current reversals without a calibration of absolute permeability. [Driver](checks/paired_membrane_physiology.py) · [Measurements, uncertainties and provenance](checks/data/membrane_physiology_pairs.json)

<a id="paired-calibration-and-leaflet-packing"></a>

## 24 November 2026 · Calcium buffering, membrane footprints and channel calibration

For the rapid-binding law, Lean proves that increasing free ligand from x to y at fixed binder totals and other free ligands requires a total-ligand increase of at least y − x. The proof uses Mathlib’s derivative criterion for monotonicity and the nonnegative variance of each binder’s ligand count. A compiled CPU check of the conservation residual gave total/free increment ratios of 1 with no binder. With 2 mM of a synthetic single-site buffer and Kd = 1 mM, all four ratios agreed with the analytical values, from 2.067 down to 1.133. Two independent albumin experiments measured both total and ionized calcium. The endpoint ratios were 1.98 and 1.37, and all four adjacent steps of the first series satisfied the bound. The experiments differ in albumin, solution and Mg control. An ATP-specific proton response still needs a different measurement. [Proof](CellsProofs/Chemistry/BindingResponse.lean) · [Compiled check and measured increments](checks/binding_buffer_capacity.py) · [Albumin pair](WET_LAB_EVIDENCE.md#pair-albumin-calcium-buffering)

For two spherical headgroup surfaces, Lean shows that equality of molecular footprints is equivalent to equality between the measured inner lipid fraction and the inner surface-area fraction. Finer measured 28% inner lipid versus 26.47% from geometry. Huang and Mason inferred 32.26% versus 28.17%. Both residuals have the same sign. The authors’ interpretations differ and the geometric inputs share a source lineage. In fluid POPC, two independent methods found that the area per molecule increases with temperature. A closed 64-lipid Cells vesicle gave 20.576 nm² at both 30 and 50 °C with the 30 °C footprint. Using the 50 °C footprint at 50 °C gave 21.536 nm². These are compiled geometry outputs with experimentally supplied inputs. An independent whole-vesicle area and lipid count remain open. [Proof](CellsProofs/Chemistry/Vesicle.lean) · [Native replay](checks/leaflet_packing.py) · [Leaflet experiments](WET_LAB_EVIDENCE.md#pair-egg-pc-leaflet-packing) · [Temperature series](WET_LAB_EVIDENCE.md#pair-popc-temperature-footprint)

Acidification shifted human Kv1.5 activation by +11.7 and +17.3 mV in two labs. Strong-depolarization measurements also showed that external potassium protects the available current. For Kir4.1, Tada reported an inward-conductance exponent of 0.51, while Edvinsson’s series reached approximately 19 pS at 40 mM against 13.9 pS from a square root anchored at 110 mM. These are inward slopes. The current at a fixed driving voltage has its own comparison. A separate retinal-glia recording supports the direction of the K-dependent reversal shift. [Kv1.5 voltage](WET_LAB_EVIDENCE.md#pair-kv15-acid-activation-shift) · [Kv1.5 current](WET_LAB_EVIDENCE.md#pair-kv15-potassium-protection) · [Kir4.1 conductance](WET_LAB_EVIDENCE.md#pair-kir41-slope-scaling) · [Reversal](WET_LAB_EVIDENCE.md#pair-kir-potassium-reversal)

Two Mg–ATP measurements at pH 7.2 and 37 °C gave apparent dissociation constants of 87.4 and 27.7 µM in different media. Two vesicle-insertion studies leave the radius-versus-area scaling unresolved because neither supplies absolute molecule flux across known sizes under matched supply. [Mg–ATP](WET_LAB_EVIDENCE.md#pair-mgatp-apparent-affinity) · [Vesicle insertion](WET_LAB_EVIDENCE.md#pair-vesicle-insertion-size-exponent)

Run `lake build` from `lean/`. Both new declarations report only `propext`, `Classical.choice` and `Quot.sound` under `#print axioms`. For the CPU replays, run `python -B lean/checks/binding_buffer_capacity.py` and `python -B lean/checks/leaflet_packing.py` with the Cells CPU environment and the checkout’s root and `src` on `PYTHONPATH`. Inputs, methods, units and uncertainties are recorded alongside the checks. [Channel and calcium measurements](checks/data/paired_calibration_measurements.json) · [Lipid measurements](checks/data/leaflet_packing.json)

<a id="paired-transport-and-membrane-measurements"></a>

## 24 November 2026 · Channel timing, membrane transport and rupture

For the held-input gate, the time taken to rise from 20% to 80% of its excursion equals ln(4)/(a + b), where a and b are the opening and closing rates. It is bounded by ln(4) times the zero-input washout time constant whenever b is positive and shared. The Lean proof follows the actual state trajectory and uses the pinned Mathlib exponential and logarithm. The axiom audit reported `propext`, `Classical.choice` and `Quot.sound`. In a compiled held-dose world with a = b = 16/s and initial state 0.125, both versions of `species_regulated_availability` bracketed the interval at 42.97–43.95 ms on a 0.488 ms grid. The exact value is 43.32 ms. [Lean proof](CellsProofs/Transport/RegulatedAvailability.lean) · [Reproducible CPU comparison](checks/paired_transport.py) · [Measured inputs](checks/data/paired_transport_responses.json)

Syme’s independent untreated rat SK2 dose response gives half-activation at 0.700 µM calcium. The Hirschberg-calibrated Cells curve gives 0.728 µM and reaches 47.45% of its own ceiling at 0.700 µM. For kinetics, Hirschberg’s single-channel plateau and macropatch washout predict a 10.63 ms activation time constant against 4.1 ± 0.6 ms measured. Oliver’s separate recombinant SK2 experiments report a 34.7 ± 6.5 ms mean washout and a 6.18 ± 1.91 ms 20–80% rise at 10 µM. Reusing that washout at 0.5 µM gives a 48.10 ms ceiling against a reported rise of about 80 ms. The low-dose result lacks an error bar and a paired washout. [Steady response](WET_LAB_EVIDENCE.md#pair-rsk2-calcium-midpoint) · [Closing-rate comparison](WET_LAB_EVIDENCE.md#pair-rsk2-single-closing-rate)

Two epithelial chloride preparations agree on the sign of the reversal shift. Constant-field current magnitudes show larger discrepancies in red cells and a planar potassium bilayer when voltage changes. Separate DOPC hold and ramp experiments also show that rupture depends on time spent under tension. These comparisons concern the preparations in the linked records. The rupture observations constrain the fixed-threshold law; a separate Cells model already has a time-dependent pore hazard. [Chloride reversal](WET_LAB_EVIDENCE.md#pair-epithelial-chloride-gradient) · [Current magnitudes](WET_LAB_EVIDENCE.md#pair-single-permeability-current-voltage) · [Rupture timing](WET_LAB_EVIDENCE.md#pair-dopc-rupture-time-history) · [Kinetic pore model](claims/vesicle-pore-rate.md)

Independent wet-lab data also support near-1:1 red-cell K–Cl coupling and preferential cholesterol partition into SOPC over DOPC. The neuronal K–Cl reversal is inferred from voltage. The two sheep red-cell null measurements came from the same laboratory under different volume and pH protocols. The cholesterol crystal measurements used feed composition and different preparation methods. [K–Cl stoichiometry](WET_LAB_EVIDENCE.md#pair-erythrocyte-kcl-stoichiometry) · [Sheep flux nulls](WET_LAB_EVIDENCE.md#pair-kcl-null-across-sheep-protocols) · [Equilibrium cholesterol partition](WET_LAB_EVIDENCE.md#pair-cholesterol-host-lipid-affinity) · [Crystal onset](WET_LAB_EVIDENCE.md#pair-dopc-crystal-onset-portability) · [Measurements](checks/data/paired_wet_lab_measurements.json)

<a id="paired-wet-lab-evidence"></a>

## 24 November 2026 · Independent wet-lab comparisons

The first paired review covers transport, enzyme kinetics, mitochondrial coupling, vesicle osmosis and initial charge balance. Each entry identifies the assumption, experimental conditions, outcome and independence of the two datasets. The register lists claims with one dataset and claims with several datasets awaiting a paired review. [Paired wet-lab evidence](WET_LAB_EVIDENCE.md) · [Additional primary measurements](checks/data/paired_wet_lab_measurements.json)

For protein-free POPC membranes, optical urea efflux gave 0.0129 µm/s and an independent influx assay gave 0.013 ± 0.001 µm/s. For human SMCT1, the propionate dose responses independently support saturation, while estimates of Na⁺ per propionate differ. The earlier human charge/uptake ratio implies 3.7 ± 0.2 under complete coupling. A later zero-current shift experiment yielded 2.3 ± 0.3. These results motivate checking which observed currents enter a coupling estimate. [Urea comparison](WET_LAB_EVIDENCE.md#pair-popc-urea-permeability) · [Propionate dose response](WET_LAB_EVIDENCE.md#pair-smct-propionate-saturation) · [Stoichiometry discrepancy](WET_LAB_EVIDENCE.md#pair-smct-propionate-stoichiometry)

Independent cold red-cell assays put the half-saturation concentration for 3-O-methylglucose influx at 1.3 and 1.4 mM. A third study at 15 °C found 5.0 and 6.1 mM in two blood specimens. For mitochondrial ATP synthase, the bovine and ovine structures both contain eight c-subunits. Search traced the sheep reconstruction’s starting model back to the bovine structure. The ideal 8/3 H⁺ per ATP is a structural inference with shared model ancestry. [Cold uptake](WET_LAB_EVIDENCE.md#pair-cold-red-cell-sugar-affinity) · [15 °C uptake](WET_LAB_EVIDENCE.md#pair-red-cell-sugar-saturation) · [Rotor evidence](WET_LAB_EVIDENCE.md#pair-mammalian-rotor-coupling)

For initial charge balance, the two native oocyte studies cover different portions of the mobile inventory. Fixed charge, capacitance and voltage would be needed on the same cell. Search also checked a human erythrocyte study. Its Fig. 4 measures ion content and water, while Table III’s hemoglobin charge and absolute voltage are simulation values. [Oocyte comparison](WET_LAB_EVIDENCE.md#pair-xc0-native-oocyte-charge) · [Bisognano et al., Fig. 4 and Table III](https://doi.org/10.1085/jgp.102.1.99)

<a id="xc0-charge-anchor"></a>

## 24 November 2026 · Resolution of the initial charge check

For `resolved_pump_tissue@3`, the XC0 builder stores a fixed background in fmol so that mobile ions plus that background give the declared charge. The definition check reads the same valence-weighted amounts and converts their sum back to coulombs. Lean bounds the difference between the reported residual and a deliberately introduced charge error. Multiply the four rounding allowances in fmol (division by the conversion factor, ionic sum, stored background and reconstructed sum) by the charge per fmol, then add the two allowances in C (multiplication and final subtraction). Call the result E. A threshold T ≥ E admits a balanced input. A true discrepancy exceeding T + E in magnitude is always detected. Mathlib supplies the nearest-grid distance bound for either choice at a tie. The per-operation hypotheses are explicit, including both sums. [Proof](CellsProofs/Tissue/ChargeAnchor.lean) · [XC0 builder](https://github.com/Eidosoma/Cells/blob/cd3b7b09d8252f445a976f0506767f1aaf38c53d/validation/xenopus_bioelectric/xc0_worlds.py#L164) · [Engine check](https://github.com/Eidosoma/Cells/blob/cd3b7b09d8252f445a976f0506767f1aaf38c53d/src/cells/models/surface_tissue.py#L421)

On frozen engine `cd3b7b09`, the public parser refused seven of 15 balanced development inputs. At 38 mM Na the first refusal in the sweep occurred with 1.5 × 2²⁰ fmol of B. At 21 mM Na it occurred with 1.5 × 2²¹ fmol. In a separate exact midpoint control, either sign left a residual of 1.123237099 × 10⁻²⁰ C, above the fixed 10⁻²⁰ C cutoff. The same midpoint one power of two lower was admitted. At 38 mM Na, moving the stored background by four binary64 spacings in either direction (±9.313225746 × 10⁻¹⁰ fmol) produced residual magnitudes of 7.94 × 10⁻²⁰ and 1.00 × 10⁻¹⁹ C. Both exceeded the 2.25 × 10⁻²⁰ C scale-aware threshold for those inputs. An exact rational check verified all six half-spacing allowances on all 17 inputs. Using T = max(10⁻²⁰ C, E) classified all 17 correctly. The driver prints the per-case JSON and exits 1 while the native decisions disagree. Run `lean-xc0-charge-resolution-20261124` records the output as `charge-anchor.json`. D333 assigns the engine repair after FR-17. The registered XC0 v1 verdict stands. [Replay](checks/charge_anchor.py) · [Diagnosis and decision](https://github.com/Eidosoma/Cells/blob/23bf52341b6a096dc19d69d7dac509d4f46eeb00/docs/DECISIONS.md#L10511)

After FR-17 stage 1 landed on main at `8760d5b3`, a fresh run on that frozen revision produced byte-identical JSON across all 17 cases. The charge check still uses the absolute floor. To repeat from `lean/` in the Cells environment, run `python -B checks/charge_anchor.py`. [Parser after FR-17](https://github.com/Eidosoma/Cells/blob/8760d5b338a1f7e9a930a8492c434efaa50815e7/src/cells/models/surface_tissue.py#L440)

Search checked what physiology can contribute. Guizouarn et al. measured Na, K, Cl and membrane voltage in control *Xenopus* oocytes with different sample counts. Their approximately 500 nL of intracellular water per oocyte came from five pooled oocytes, corrected for trapped extracellular water. A physical comparison would also need fixed charge and the corresponding capacitance and voltage for the same cell. The numerical allowance here comes from the resolution of the declared inputs. [Guizouarn et al., Table I and methods](https://doi.org/10.1074/jbc.M311920200)

<a id="fr47-shell-interval-heat"></a>

## 24 November 2026 · Free energy as tracer refills an empty pool

For `cells.rate_equations@1` and `cells.shell_permeation@1`, Lean proves that the ideal free energy of the two mean counts is nonincreasing between washes. The proof uses the fixed shell rates and each compartment’s reference capacity in molecules. Mathlib gives continuity of n ln n at zero. On the interior the flux and its log ratio give the sign of the derivative. This covers an empty pool, an empty lumen and zero total tracer. A sealed shell releases zero. The registered P9 substitution changes an empty starting place’s contribution by exactly (μ° − ln X − 1) kBT when the ending counts are positive (μ° in RT units). With unit reference counts and zero standard potentials, two retained tracers reach means (½, 1½) at t = (ln 2)/2 for unit rates. The correct heat is 4 ln 2 − (3/2) ln 3 kBT. Lean checks that subtracting one kBT still leaves it positive. [Proof](CellsProofs/Chemistry/ShellIntervalHeat.lean) · [Exact controls and axiom audit](checks/chemistry/ShellIntervalHeat.lean) · [Registered C9](https://github.com/Eidosoma/Cells/blob/231aae399bd9f8d5db35bc31fe95207ec664ab7b/validation/assembly_lineages_v2/fr47_spec/CRITERIA.md#L50) · [Definition of P9](https://github.com/Eidosoma/Cells/blob/231aae399bd9f8d5db35bc31fe95207ec664ab7b/validation/assembly_lineages_v2/fr47_spec/AMENDMENT-2026-11-24.md)

On frozen FR-47 build `43763a36`, a made-up CPU float64 world began with 240 exterior tracers. The shell took up tracer before a full wash at 0.625 s. The wash retained 18.47743757 molecules in the lumen on average. A quarter withdrawal followed at 1.75 s. All three continuous ledger amounts passed the preselected comparison rule of 10⁻⁵ times the largest predicted interval heat (0.00038347 kBT here). The largest absolute difference was 6.59 × 10⁻⁸ kBT. The instantaneous wash bookings are excluded from these intervals. The native run closed its material and dissipation checks. These are development inputs for a separate comparison from FR-47’s registered worlds. The input parameters, count reads, wash records and interval amounts are in `shell-interval-heat.json` in run `lean-fr47-interval-heat-20261124`. [Reproducible comparison](checks/shell_interval_heat.py) · [Engine interval reader](https://github.com/Eidosoma/Cells/blob/43763a36f27d4dcf8381770649d6a59e4747ddf5/validation/assembly_lineages_v2/fr47_judge.py#L195)

| Interval (s) | Place empty at start | Booked (kBT) | Predicted (kBT) | P9 (kBT) |
| --- | --- | ---: | ---: | ---: |
| 0–0.625 | Lumen | 27.89470516 | 27.89470515 | 15.90123990 |
| 0.625–1.75 | Exterior | 38.34719503 | 38.34719500 | 24.33882673 |
| 1.75–2.5 | Neither | 1.69962899 | 1.69962893 | 1.69962893 |

The evidence Search agent found no matched measurement of this free-energy drop. The existing tracer experiments measure release and redistribution. Westh derived the equilibrium free energy for transferring DMPC vesicles from water into glycerol solution and measured that transfer’s enthalpy by calorimetry. A direct test of the shell ledger could use reversible work or a chemical-potential difference measured over tracer transfer between the two compartments. [Tracer observations](claims/fr47-shell-wash-recovery.md#biological-evidence) · [Westh, Figures 3 and 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC1302615/)

<a id="fr47-shell-wash-recovery"></a>

## 23 November 2026 · How much tracer returns after a pool wash

**Qualification update.** The six FR-47 worlds passed their registered checks and caught all nine planted faults. The schedule supplement passed separately. D373 lifted FR-47’s development-only label. For OL6 Protocol D v2, D368 recorded a pass in all seven worlds on the first seed set. D393 lifted that protocol’s development label. Each decision applies to its registered runs. [FR-47 verdict and scope](https://github.com/Eidosoma/Cells/blob/9b6191bdf0800d70dcae81107378401ab3c8b474/docs/DECISIONS.md#L12337-L12362) · [Protocol D v2 verdict](https://github.com/Eidosoma/Cells/blob/9b6191bdf0800d70dcae81107378401ab3c8b474/docs/DECISIONS.md#L12117-L12134) · [D393 status](https://github.com/Eidosoma/Cells/blob/9b6191bdf0800d70dcae81107378401ab3c8b474/docs/DECISIONS.md#L13297-L13299)

For `cells.shell_permeation@1`, `cells.pool_replacement@1` and `cells.pool_withdrawal@1` on a prescribed shell, Lean derives the exterior mean flux from the two-state forward equation of each tracer. A full tracer-free replacement empties the exterior while preserving the mean lumen count L. Between washes the pool recovers as L k_out (1 − exp(−s t))/s, with s = k_in + k_out > 0. Its initial right derivative is k_out L. Mathlib’s ODE uniqueness theorem identifies this curve on the whole interval. At a later withdrawal of a fraction f on the sampler’s word grid, the expected removal is f times the recovered exterior mean. [Proof](CellsProofs/Chemistry/ShellWashRecovery.lean) · [Exact controls and axiom audit](checks/chemistry/ShellWashRecovery.lean)

On frozen engine candidate `cf5ddcff`, a synthetic one-shell example started at replacement with five exterior and seven lumen molecules. The native pool reset removed all five. Using the engine’s rates over the eight possible counts, the exterior means were 1.3607043414 at 0.75 s and 2.8910229384 at 2 s. The half-withdrawal at 2 s removed 1.4455114692 on average across all possible draw outcomes. Both reads agreed with the recovery formula within 10⁻¹² molecules. Omitting return from the exterior into the lumen gave 3.1583185473 at 2 s. The driver propagates the host rates with a matrix exponential and enumerates the threshold outcomes of the native withdrawal. The subsequent deterministic shell check used independently chosen counts and compared the continuous heat as well. [Host comparison driver](checks/shell_wash_recovery.py) · [Deterministic interval comparison](#fr47-shell-interval-heat)

Two measurements cover different parts of the prediction. After external dye removal, carboxyfluorescein release from single-bilayer DPPC vesicles had a half-time above 20 h at 37 °C. In paired finite droplets, LC–MS measured rhodamine 6G on both sides of a DOPC bilayer. The full-series apparent permeability was (6.28 ± 0.68) × 10⁻⁶ cm/s. It was fitted to those same observations. A held-out post-wash time course with known retained tracer, volumes and an independently measured permeability remains open. [Boyer and Zasadzinski, Fig. 2](https://doi.org/10.1021/nn7002025) · [Bachler et al., Fig. 5](https://doi.org/10.1021/acs.analchem.0c04939) · [Measurements and limits](checks/data/shell_tracer_recovery.json)

To reproduce, build the Lean library and run `lake env lean -DwarningAsError=true checks/chemistry/ShellWashRecovery.lean` from `lean/`. Run `python -B lean/checks/shell_wash_recovery.py` with the Cells CPU environment and the tested checkout’s `src` and root on `PYTHONPATH`. Inputs, outputs and verification logs are in the Lean run directory `lean-fr47-wash-recovery-20261123`.

<a id="fr46-shell-ligand-faces"></a>

## 23 November 2026 · A second ligand can carry bound X across a shell

For `cells.stochastic_mass_action@1` on `cells.prescribed_shell@1`, Lean proves that an initially empty lumen stays empty for any finite sequence of admitted events when each event balances X, every possible transfer of X stays on one face, and all inner-accessible places initially contain zero copies of X. The places include bound ligand. An initially occupied inner site can release X into an empty free lumen. The exact controls include a same-face isomerization and a release from a preloaded site. [Theorem](CellsProofs/Chemistry/ShellLigandFaces.lean) · [Exact controls](checks/chemistry/ShellLigandFaces.lean)

The development parser at `61d823be` admitted a two-ligand route. Start with one X outside, one Y inside and one empty wall site R. The events are X_out + R → A, Y_in + A → C, C → D, then D → B + X_in. The Y-binding step carries the X already on A. Every event balances X, Y and the scaffold. The engine’s host kernel gave rates of 0.00166054, 0.0166054, 1 and 1 per second at the four successive states. Following the enabled events left zero X outside and one X inside. Removing Y binding gave a sealed control that the parser admitted. This is a finite path with positive rates. The host check follows those events directly. [Tested parser](https://github.com/Eidosoma/Cells/blob/61d823be7e3913f44a4dd497507a8e8256151584/src/cells/models/assembly_lineages_v2/spec.py#L451-L505) · [Comparison driver](checks/shell_ligand_faces.py)

To repeat, set `PYTHONPATH` to the engine checkout’s `src` and root directories, in that order, and run `python -B lean/checks/shell_ligand_faces.py` with the Cells CPU environment. Its exit code is one when a row disagrees. The frozen engine, per-case JSON and logs are in the Lean run directory `lean-fr48-fr46-shell-laws-20261123`.

<a id="fr46-shell-ligand-faces-replay"></a>

The face rule at `2fbf2975` includes ligand already bound to the membrane reactant of a binding event. The unchanged Lean-lane reproducer passed on frozen revisions `d19b10c2` and `cf5ddcff`. Both refused the carrier by identifying X through wall forms A, C and D, and both admitted the sealed control. The owner’s regression and FR-48 equilibrium test also passed on `cf5ddcff`. The earlier failed result remains recorded above. The new run directory `lean-fr47-wash-recovery-20261123` contains both machine-readable replays. [Corrected face rule](https://github.com/Eidosoma/Cells/blob/cf5ddcff0054eac89a02f34c6cfe740ed5d833ce/src/cells/models/assembly_lineages_v2/spec.py#L456-L509) · [Owner’s regression](https://github.com/Eidosoma/Cells/blob/cf5ddcff0054eac89a02f34c6cfe740ed5d833ce/tests/unit/test_assembly_lineages_v2_shell_interior.py#L354-L363)

<a id="fr48-shell-equilibrium"></a>

## 23 November 2026 · Tracer equilibrium in a prescribed shell

For `cells.shell_permeation@1` on `cells.prescribed_shell@1`, Lean checked the normalized count distribution for every fixed total, detailed balance across each entry/exit pair, and zero net probability flow for every count observable in continuous time. At equal volumes a lumen cost of ln 2 in units of RT gives a one-third fraction inside and a one-half ratio of mean concentrations. [Claim, assumptions and engine status](claims/fr48-shell-equilibrium.md)

With two tracers the exact probabilities at zero, one and two inside are 4/9, 4/9 and 1/9. With no tracer the only state has mass one. Setting the solution potential to ln 2 and the absolute lumen potential to ln 4 distinguishes the correct fraction (1/3) from using the lumen value as an offset (1/5) or reversing the gap (2/3). After the build, run `lake env lean -DwarningAsError=true checks/chemistry/ShellEquilibrium.lean` from `lean/` to repeat the controls and print the proof axioms. [Exact checks](checks/chemistry/ShellEquilibrium.lean)

On the frozen FR-48/FR-46 development stack at `61d823be`, the CPU test passed for 12 tracers. The stationary probabilities from the kernel rates agreed with the binomial reference within 10⁻¹² for a lumen cost of ln 2, equal potentials and the undeclared default. The test used a nonzero solution potential, detected an intentionally incorrect offset and closed the ledger from initially all-outside and all-inside populations. To repeat in that checkout, run `python -B -m pytest -q tests/unit/test_assembly_lineages_v2_geometry.py::test_a_lumen_potential_sets_the_equilibrium_ratio_and_keeps_detailed_balance`. [Engine comparison](https://github.com/Eidosoma/Cells/blob/61d823be7e3913f44a4dd497507a8e8256151584/tests/unit/test_assembly_lineages_v2_geometry.py#L806-L866)

<a id="passive-reaction-cycles"></a>

## 23 November 2026 · Equilibrium around a closed reaction cycle

For the passive routes of `local_species_reactions@1`, Lean checked the sign of the equilibrium activity quotient, the zero standard-energy sum for real extents, the unit product for signed integer traversals, and the residual from changing one route’s energy. All four proofs use only Mathlib’s usual axioms (`propext`, `Classical.choice`, `Quot.sound`). The claim records the engine formula and the separate work needed to compare a compiled loop or measured equilibrium constants. [Proof and source register](claims/passive-reaction-cycles.md)

As a sign check, take the columns A → B, B → C and A → C in that order. Lean checked that traversals (2, 2, −2) return every species to its start and have product one for arbitrary species potentials. Adding an energy offset δ to the third route gives a residual of −2δ. Traversals (2, 2, 2) leave the cycle open. Run `lake env lean -DwarningAsError=true checks/chemistry/PassiveCycle.lean` from `lean/` after the build. [Exact example and axiom check](checks/chemistry/PassiveCycle.lean)

<a id="fr43-integer-segregation"></a>

## 23 November 2026 · Integer counts at membrane-patch division

For `cells.integer_unit_population@1`, Lean partitions each state's occupied indices using the strict draw threshold. The mask over a wide enough draw block gives the same set. The complementary count equals the engine's subtraction, including empty states and tied draws. Each state's two credits balance the retired parent's debit. Multiplying by the declared subunit weights and summing preserves every parent's total. This result holds for any realized draws. Two further results use independent trials to calculate the expected absolute difference between sister counts for two and four units. [Proofs](CellsProofs/Tissue/IntegerSegregation.lean) · [Operator contract](https://github.com/Eidosoma/Cells/blob/2e7bb39ba16b5a298193f8de71038c2ccc5318af/docs/library/cells/operators/integer_unit_population@1.md#L103)

On development engine `9663f28f`, the native composite ran the integer population beside membrane entity state and isopotential partition. Four sites on one patch started with 7, 6, 4 and 0 subunits. The first daughter's volume share was 0.5. Its contact-patch area share was 0.7525343617082912, exactly equal in binary64 to an occupied unit's partition draw. An independent Threefry reader and per-unit counts reproduced every parent, daughter and signed division entry at all six saved times. The 0.02 s row precedes division and the 0.03 s row contains the daughters. Their weighted counts were (4, 3), (6, 0), (3, 1) and (0, 0). Using volume share, sending a tie to the first daughter, or reversing state order changed 3, 1 and 2 first-daughter entries respectively. All three alternative allocations still conserved each state's total. Six targeted tests passed in the engine's 64-bit CPU mode. The proof and native records are in run `lean-fr43-integer-division-20261123`. [Native comparison](checks/integer_segregation.py) · [Independent draw reader](https://github.com/Eidosoma/Cells/blob/9663f28f36bc9d1595a5bafd08495a805b8dc650/validation/fr43_part3/references/stream_draws.py#L94)

The Cells biological evidence Search thread identified Coelho et al.'s fission-yeast images. In Movie S3, the upper-left parent has one visible Hsp104 focus at 120 min. At 130 min the daughters have one and zero. In Figure 2E, the two-focus group has mean absolute sister-count difference about 0.97 (33 divisions), close to 1 for independent equal allocation. The four-focus group gives about 1.0 (32 divisions). The SEM is about 0.18 in each group, read from the plot. The independent four-unit expectation is at least 1.5 for **any** common daughter probability, including unequal area shares. The observed four-focus mean is lower. These cytoplasmic aggregates fuse and their movement is spatially constrained. The experiment lacks matched membrane-area fractions. It gives a count comparison and a limit on applying the independent rule to aggregates. [Movie S3](https://doi.org/10.1371/journal.pbio.1001886.s007) · [Figure 2E](https://doi.org/10.1371/journal.pbio.1001886.g002) · [Measurements and scope](checks/data/coelho_2014_focus_segregation.json)

<a id="nov24-main-audit"></a>

## 24 November 2026 · Current-volume reads, washes and labelled compartments on main

On frozen main `b06158e8` and again on `cd3b7b09` after FR-49 landed, the gene unit and local reactions both read the current cell volume. In four CPU float64 replays the fixed-volume restart reproduced all 78 state fields. In the swelling case the volume rose from 1 to 1.466909 pL. Both writers’ rate estimates at 2 and 3 s matched their current-volume formulas within 2.54 × 10⁻⁶ relative error. Giving only one writer the initial volume identified that writer at both times. All four result JSONs were byte-identical across the two engine revisions. The registered FR-43 part 2 trajectory comparisons also passed. D328 leaves co-writing a moved row with the integer population open. [Shared-pool proof](CellsProofs/Chemistry/SharedWriter.lean) · [Native replay driver](checks/shared_writers.py) · [FR-43 landing and remaining scope](https://github.com/Eidosoma/Cells/blob/b06158e8a8b2044d92183e8da8d646bf56c4a12b/docs/DECISIONS.md#L10414)

All 35 tissue wash tests and 12 assembly shell tests passed on both revisions. A tissue wash refuses each named gene export or outside degradation at its node. The same export world admits a wash at a separate node. This enforces the wash formula’s accounting boundary. In the complementary assembly-host replay on `b06158e8`, the repaired FR-46 carrier was refused and the single-face control was admitted. The FR-47 host recovery check again gave 2.8910229384 exterior tracers at 2 s and 1.4455114692 removed by the next half withdrawal. The deterministic FR-47 interval-heat replay used its separate candidate build. [Wash admission controls](https://github.com/Eidosoma/Cells/blob/b06158e8a8b2044d92183e8da8d646bf56c4a12b/tests/unit/test_wash_schedule.py#L167) · [Shell tests](https://github.com/Eidosoma/Cells/blob/b06158e8a8b2044d92183e8da8d646bf56c4a12b/tests/unit/test_assembly_lineages_v2_shell_interior.py)

FR-49 parts H and L landed at `7d021548`. World L passed L1–L7 in the registered run. On `cd3b7b09` all four development tests passed through 1,260 s. They check the labelled and unlabelled physical fields, tracer arrival in a cell-owned compartment, exclusion of expression there and a bitwise restart at 900 s. The existing Lean cohort-sum theorem covers pooling a population’s labels. A transfer theorem for the paired owner and compartment would extend that result. World B and the remaining combinations have their own qualification. [Scheduled label proof](CellsProofs/Chemistry/ArrivalCohort.lean) · [World L judgement D331](https://github.com/Eidosoma/Cells/blob/cd3b7b09d8252f445a976f0506767f1aaf38c53d/docs/DECISIONS.md#L10490)

The evidence Search agent identified a biological reason to keep amount and concentration distinct. In isolated rat hepatocytes, reducing medium osmolarity slightly increased the ATP amount. With no added amino acids the concentration fell by up to 10%. Figure 3F divides the ATP amount in Figure 3E by cell-water volume from Figure 1. The paired observations illustrate dilution. Separate ATP production and consumption rates remain unresolved. [Meijer et al., Figures 1 and 3E–F](https://doi.org/10.1111/j.1432-1033.1993.tb18053.x)

From `872dc2d2` through `cd3b7b09`, the file-level audit flagged inputs for 38 of the 173 numerical comparisons then on main, spanning 31 of 125 claims. Before FR-49 landed the counts were 37 and 30. The new replay records cover the paths described above. Run `lean-overnight-main-audit-20261124` contains the clean engine snapshot, `overnight-source-drift.json`, the four `shared-writers-*.json` results, the shell controls, `wash-shell-tests.log` and `fr49-label-restart.log`. The first pass has its own `b06158e8/` results. [Source audit command](README.md#checking-whether-the-engine-code-changed)

XC0 supplies a further proof target. Its C6 diagnostic traced refusals at large test inventories to the initial charge check, before the root solver ran. One binary64 spacing in the fixed-background amount corresponds to about 5.62 × 10⁻²¹ C at 2¹⁸ fmol and 1.12 × 10⁻²⁰ C at 2¹⁹ fmol. The parser’s fixed tolerance is 10⁻²⁰ C. A Lean bound for the two roundings in constructing the background, together with a deliberately unbalanced control, would distinguish a valid near-cancellation from a real charge discrepancy. D333 queues a scale-aware definition check for the engine after FR-17. The XC0 v2 rerun uses its original frozen engine, and the v1 failure stays on record. [Engine decision and rerun scope](https://github.com/Eidosoma/Cells/blob/23bf52341b6a096dc19d69d7dac509d4f46eeb00/docs/DECISIONS.md#L10542) · [Registered verdict and post-verdict diagnosis D332](https://github.com/Eidosoma/Cells/blob/cd3b7b09d8252f445a976f0506767f1aaf38c53d/docs/DECISIONS.md#L10511) · [Initial charge check](https://github.com/Eidosoma/Cells/blob/b06158e8a8b2044d92183e8da8d646bf56c4a12b/src/cells/models/surface_tissue.py#L429)

<a id="fr43-two-writers"></a>

## 23 November 2026 · One finite pool, two writers, and a changing volume

On the FR-43 part 2B development revision `211a9c17`, the native composite runs the gene unit and local reactions on the same N inventory. Lean proves that their signed bookings telescope over any saved interval, including a restart with nonzero counters. A reserve used by only one writer identifies that writer's contribution when opposite booking errors would cancel. Both writers share the stock's standard potential. Additional exact identities give the volume dependence of the two diagnostic rates and the per-species error in an ideal reaction free-energy change evaluated at the old volume. [Proofs](CellsProofs/Chemistry/SharedWriter.lean) · [D315 and the two writers](https://github.com/Eidosoma/Cells/blob/61b418fc5f116c1e92d1ac50d5ae7b551cee05c9/docs/DECISIONS.md#L9954)

In the fixed-volume X → N case, the network supplied 0.004997500833 fmol and the gene unit spent a net 0.000664664035 fmol in 10 s. The saved N gain was 0.004332836799 fmol. X independently accounted for the network's share. Assigning 1% of that share to the gene unit kept the total correct but missed the X record by 0.0000499750 fmol. Across the 21 saved rows and the 11-row tail after the 5 s disk checkpoint, the largest discrepancy for either writer was 8.71 × 10⁻¹⁶ fmol. All 78 state fields reproduced bit for bit after restart. [Saved-row and restart check](checks/shared_writers.py) · [Engine fixtures](https://github.com/Eidosoma/Cells/blob/211a9c17441ae6c17b00d3d239b5baa05a261d9f/validation/tissue/shared_inventory_fixtures.py#L104)

With both writers active in a swelling cell, volume rose from 1.000 to 1.466909 pL in 4 s. For the N + X → W reaction and for initiation, two centered estimates from cumulative recorded events matched their respective current-volume rate formulas at 2 and 3 s within 2.54 × 10⁻⁶ relative error. The initial-volume formulas missed by at least 21.48%. In two additional runs the driver supplied the initial volume to one writer at a time. Both runs still balanced material. The rate check identified the affected writer at both times, while the other writer matched its current-volume formula. The native whole-run energy check passed on the unmodified run with maximum relative residual 1.21 × 10⁻⁷. These saved-state rate probes cover a subset of C2.8. The coupled trajectory comparison remains with the FR-43 qualification. Run `lean-fr43-shared-writers-20261123` contains the model bundles, per-case JSON, pinned inputs and proof audit. [Native replay](checks/shared_writers.py) · [D152 volume read](https://github.com/Eidosoma/Cells/blob/211a9c17441ae6c17b00d3d239b5baa05a261d9f/src/cells/operators/species_reactions.py#L1767) · [Gene-unit rate definitions](https://github.com/Eidosoma/Cells/blob/211a9c17441ae6c17b00d3d239b5baa05a261d9f/src/cells/operators/templated_polymerisation.py#L2193)

The Cells biological evidence Search thread located a fixed-volume experiment with five measured uridine-bearing pools. Holding out every UTP measurement after time zero, upstream depletion at 7 h implies 38.101943 mM of net supply and product accumulation implies 37.279854 mM of net spending. This predicts 0.822089 mM UTP against 0.954545 ± 0.350096 mM measured (reported SD). Across all nine post-start time points the prediction minus measurement ranged from −0.284381 to +0.276418 mM. These balances assume a common volume and no unmeasured uridine sinks or sources. The authors did not report paired covariance for the residual or separate gross forward and reverse rates. A changing-volume study reports conflicting feed concentrations, leaving the absolute amount comparison open. [Huber et al., Fig. 8](https://doi.org/10.1016/j.mec.2026.e00287) · [Concentrations and SDs](checks/data/fr43_uridine_pool.json) · [Independent reconstruction](checks/shared_uridine_pool.py) · [Skok et al., Figs. 3–4](https://doi.org/10.1002/cite.202200133) · [Source files, worksheet rows and comparison limits](claims/incoming/fr43-part2-shared-pool-evidence.md)

<a id="fr29-low-ph-current"></a>

### Low-pH reversal of the yeast vacuolar proton pump

At cytosolic pH 7.5 and lumen pH 3.1 the journal trace shows an inward ATP-dependent difference current over −80 to +40 mV. Table 2 gives a reversal above +40 mV (three vacuoles). An earlier workshop report by the same group lists +50 ± 8 mV (SE) without a replicate count. Its low-pH figure is a time trace at 0 mV, and its voltage ramp lasted 2.5 s compared with 5 s in the journal report. The search located neither a corresponding low-pH voltage sweep resolving that crossing nor an independent matched recording. The journal bound remains the comparator for FR-29. [Kettner et al., Fig. 2B and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC1303676/) · [Workshop, Fig. 7B and Table 1](https://www.beilstein-institut.de/download/736/kettner_1.pdf#page=14) · [Measurement record](checks/data/kettner_low_ph_reversal.json) · [Project decision](https://github.com/Eidosoma/Cells/blob/61b418fc5f116c1e92d1ac50d5ae7b551cee05c9/docs/DECISIONS.md#L8598)

<a id="fr38-survival-rounding"></a>

## 23 November 2026 · RNA survival after the ratio-rounding repair

On Cells `4944314d` the independent reader reproduced the public verdict and bound for all six synthetic controls and all eight development readouts from the saved R1/R2 exports. The constant-turnover ratio 0.25000000000000006 is one binary64 step above 0.25. Its coarse and fine counts coincide. For 60 release intervals the new ratio allowance is 7.105427357601002 × 10⁻¹⁵. The valid turnover now passes and the changed-rate control at 0.5 still fails. The sparse and empty controls retain their distinct statuses. The reader records the count contribution and ratio rounding separately. The Lean count-error identity uses exact real arithmetic. The coefficient in the floating-point allowance was checked by replay. [Reader](checks/release_survival.py) · [Cells repair and bound](https://github.com/Eidosoma/Cells/blob/4944314d4d8b77c6a42ce1441503ac3e51de9dcb/validation/gene_regulation/release_check.py#L449) · [Native regression](https://github.com/Eidosoma/Cells/blob/4944314d4d8b77c6a42ce1441503ac3e51de9dcb/tests/unit/test_gene_regulation_compare.py#L395)

The old reader on the repaired engine matched only the sparse and empty controls and none of the eight recorded bounds, even though all six engine control verdicts were correct. The new reader on the earlier engine still detects the false refusal. The run `lean-rosenbrock-inventory-20261123` retains both crossed-version outputs and the corrected replay in `release-survival.json`. The registered FR-38 outcome remains R1 failed and R2 inconclusive. [Original numerical finding](#fr38-survival-gross-net) · [Registered comparison](#fr38-extracellular-producer)

<a id="rosenbrock-reaction-inventory"></a>

## 23 November 2026 · Material conservation through an accepted reaction step

For `cells.rate_equations@1`, a linear inventory that balances every reaction also gives zero when applied to the Jacobian of the reaction field in any direction. Projecting each Rosenbrock stage solve onto it leaves zero change. The endpoint and the dense polynomial used to locate crossings therefore preserve the initial amount in exact arithmetic. This argument assumes differentiability, balanced reactions throughout the step, a nonzero shift and exact stage solves. Material crossing the modeled boundary or changing at an event needs its own accounting. The proof imports Mathlib’s chain rule and uniqueness of derivatives. [Five Lean declarations](CellsProofs/Chemistry/RosenbrockInventory.lean) · [Compiled stage and dense formulas](https://github.com/Eidosoma/Cells/blob/4944314d4d8b77c6a42ce1441503ac3e51de9dcb/src/cells/numerics/rosenbrock_dense.py#L123)

In a native CPU float64 run of A + B ⇌ C, the initial inventories were 11,000 A units and 3,000 B units. The first accepted step matched the first saved observation bit for bit. Its six stages had a maximum inventory residual of 6.25 × 10⁻¹⁷ molecule units and its dense polynomial drifted by at most 1.82 × 10⁻¹² at five sampled fractions. Across four saved observation times and 64 accepted steps, the largest relative drift was 9.10 × 10⁻¹⁶, below the native 10⁻¹² tolerance. Counting each molecule once instead changed the total by 653.29. The run `lean-rosenbrock-inventory-20261123` stores `rosenbrock-inventory.json`, both native bundles, the frozen source and the targeted tests. [Reproducible driver](checks/rosenbrock_inventory.py) · [Engine material accounts](https://github.com/Eidosoma/Cells/blob/4944314d4d8b77c6a42ce1441503ac3e51de9dcb/src/cells/models/assembly_lineages_v2/rate_equations.py#L1866)

In a partially purified rabbit-muscle phosphoglucose isomerase assay, reported G6P + F6P was 2.500, 2.500 and 2.505 mM at 0, 15 and 30 minutes. The native closed-pair run started from the first measurement with both sugars present, at 15 minutes, and predicted 2.500 mM at 30 minutes. The measured excess was 0.005 mM (0.2%). The paper gives no replicate uncertainty for the sum. In two *E. coli* extract time courses the same two measured sugars went from 6.8872 to 5.3523 mM (−22.29%) and from 9.5845 to 9.6838 mM (+1.04%). The workbook gives no pointwise uncertainty or covariance. The first extract course limits treating these two measured species as a closed pool. Both experiments inform the physical assumption. Neither measures solver error. [Kahana et al., Table II, experiment B](https://doi.org/10.1016/S0021-9258(18)64594-6) · [Eicher et al., Fig. 5](https://doi.org/10.3390/metabo2040818) · [PGI worksheet](https://mdpi-res.com/metabolites/metabolites-02-00818/article_deploy/metabolites-02-00818-s001.zip)

<a id="fr38-survival-gross-net"></a>

## 23 November 2026 · Gross RNA survival and the net-counter check

FR-38 erratum F evaluates survival at the declared one-way loss rate. The checker uses the gross survivor counts for the ratio bound and separately compares gross and net counts at window close and at chase. The earlier Lean reader compared the reported bound to the net estimate alone. Its frozen result is retained. The updated reader reproduced all six public control verdicts and all eight readouts from the saved development exports on `275b508f`. The registered R1 failure and inconclusive R2 verdict still stand. [Current reader](checks/release_survival.py) · [Public survival test](https://github.com/Eidosoma/Cells/blob/275b508f30ae32552bfcf154ca8849765c23672b/validation/gene_regulation/release_check.py#L413) · [Registered verdict](#fr38-extracellular-producer)

Five synthetic controls met their mathematical expectations. One valid constant-turnover control was refused. The 75-digit calculation of the one-hour survival ratio from the declared binary64 rate rounds to 0.25. The quotient of the two computed counts is 0.25000000000000006, one binary64 step higher. Coarsening the grid changes neither computed count, so the reported ratio allowance is zero. Gross and net counts agree at both endpoints. A separate control halves the declared rate and correctly refuses the resulting ratio of 0.5. The run `lean-reconcile-division-20261123` preserves both the superseded reader output and the current six-control comparison. [Count and ratio identities](CellsProofs/Chemistry/ArrivalWindow.lean) · [Native bound](https://github.com/Eidosoma/Cells/blob/275b508f30ae32552bfcf154ca8849765c23672b/validation/gene_regulation/release_check.py#L448)

<a id="fr38-retention-window-repair"></a>

### Sampling during the founder’s lifetime

The earlier retention-grid failure is repaired on `275b508f`. With outputs at 0, 3000 and 4800 s, adding only 3300 and 3600 s still leaves the pre-replacement export unresolved. Both the matching 1.707738-copy reading and the deliberately wrong 100-copy reading now receive `insufficient resolution` and a null bound. Adding 1500 s inside the export interval distinguishes agreement from disagreement. The three grids exercised six readouts. In the two ordinary disk-restart controls all 65 current state fields matched byte for byte at four subsequent times under each return policy. The earlier replay recorded 40 fields. [Three-grid replay](checks/producer_replacement.py) · [Disk restart](checks/release_restart.py) · [Cells repair](https://github.com/Eidosoma/Cells/commit/275b508f30ae32552bfcf154ca8849765c23672b)

<a id="size-threshold-division"></a>

## 23 November 2026 · The two daughter records at a size-triggered division

In `cells.assembly_lineages@2`, a single-molecule join reaching the declared threshold triggers `cells.size_threshold_division@1`. Given the engine's integer quota and the realized rank of each occupied membrane place, Lean proves both daughter sizes, that both are positive and below the threshold, and that their counts add to the parent for every membrane species. The proof reuses the ranked partition and complementary inventory from the earlier fission law. [Lean proof](CellsProofs/Chemistry/LineageFission.lean) · [Engine contract](../validation/assembly_lineages_v2/FORMAT_SIZE_DIVISION.md)

The exact-event fixture ran 300 events with threshold 15 and fraction 0.4. All 30 splits retained 6 molecules and discarded 9. Reconstructing the parent's three species from the event trace and sorting the recorded uniforms reproduced both daughters, every followed-daughter row and all 89 per-species transfers to the sink. Two separate controls exercised ties at the quota boundary. The frozen evidence run `lean-reconcile-division-20261123` holds the machine-readable result and the engine bundle. [Replay](checks/size_threshold_division.py)

For 152 mechanically divided liposome pairs, Deshpande et al. report a smaller-to-larger daughter diameter ratio of 0.97 ± 0.03 (mean ± SD). Figure 4a in the same study measures lumen dye recovery. These observations give geometric and optical context. The growth threshold and per-species membrane molecule counts remain open experimental observables. [Deshpande et al., Figs. 3a and 4a](https://doi.org/10.1021/acsnano.7b08411) · [Measurement record](checks/data/vesicle_population_measurements.json)

<a id="rate-equation-flux"></a>

## 23 November 2026 · Reaction direction and dissipation in the deterministic representation

For `cells.rate_equations@1`, the driving free energy is the stoichiometric change in chemical potential minus reservoir work, in units of k_BT. An enabled reaction with positive forward factor runs forward when this quantity is negative, reverses when it is positive and stalls at zero. A disabled reaction or a zero forward factor gives zero flux at every force. Lean proves nonnegative instantaneous dissipation for each reaction and for any finite sum of them. The proof reuses the ATP-cycle direction lemmas and Mathlib’s finite sum of nonnegative terms. Time integration and floating-point accuracy have their own comparisons. [Lean proof](CellsProofs/Chemistry/RateEquations.lean) · [Engine flux](https://github.com/Eidosoma/Cells/blob/ddcf32c1050c6bda14e476b0ec22b7defa010db3/src/cells/models/assembly_lineages_v2/rate_equations.py#L614)

In a compiled CPU float64 `cells.assembly_lineages@2` world, the two reactions A ⇌ B ⇌ C matched independent linear rates at five states within 1.10 × 10⁻¹¹ reaction events/s. Both stalled at equal counts, reversed across relative concentration changes of 10⁻⁹ and dissipated positive energy on both sides. Two unused slots returned zero. With A held at 2 mM and B at 4 mM, the engine gave ΔF = +0.69315 k_BT. Omitting the reservoir work gives −5.52146 k_BT and predicts the opposite direction. At equal 2 mM concentrations the residual force was −8.88 × 10⁻¹⁶ k_BT. [Compiled comparison](checks/rate_equation_flux.py)

Eicher’s two extract courses started at F6P/G6P ratios of 5.168 and 0.0464. F6P fell by 3.787 mM in the first tube and rose by 1.172 mM in the second. The initial Cells flux had the corresponding sign in both cases when the ideal pair used the authors’ fitted equilibrium ratio of 0.286. This is an in-sample comparison of direction. The readings give changes over intervals, with no per-point uncertainty or calorimetry. [Eicher et al., Fig. 5](https://www.mdpi.com/2218-1989/2/4/818) · [Worksheet cells and measurements](checks/data/pgi_flux_direction.json)

In a separate rabbit-muscle preparation at 30 °C and pH 8.5, kinetic parameters gave F6P/G6P = 0.32. With that as its input, the compiled reaction changed direction at 0.320. The independently measured equilibrium ratio in the same preparation was 0.30. The difference is +0.020. Table I gives no uncertainty for that endpoint, so the magnitude has no quantitative agreement verdict. The comparison uses each preparation’s own parameters. [Dyson and Noltmann, Table I and Fig. 13](https://doi.org/10.1016/S0021-9258(18)93559-3) · [Measurement record](checks/data/pgi_flux_direction.json)

The run `lean-rate-equation-flux-20261123` records the frozen source, `rate-equation-flux.json`, `measurement-audit.json`, `axioms.log` and the verification results. Regenerate the numerical report with `python -B checks/rate_equation_flux.py` in the Cells CPU environment from the Lean README.

<a id="forms-face-carriage"></a>

## 23 November 2026 · A moving binder carries its ligands

For each stored species, the face sums each mover’s signed transfer multiplied by the number of that species it carries. A binder form counts once toward the binder and contributes its ligand counts relative to the reference form. Lean proves that this projection conserves every row across the closed network and recovers the charge of the movers. It also proves that at zero voltage two forms with opposing concentration gradients can exchange at the same diffusivity with zero net binder flux and positive occupied-form flux. This uses the existing log-mean law, including its small-gradient branch. [Formal results](CellsProofs/Transport/FormsFace.lean) · [Mover table](https://github.com/Eidosoma/Cells/blob/7ece26559d7b459928d6a7a7b819fb613b51a984/src/cells/laws/routes/logmean_electrodiffusion_forms.py#L141)

On Cells `7ece2655`, a three-node kernel control moved 8 and −4 fmol/s of ligand on two adjoining faces at zero net binder transfer. The mobile form carried two ligands relative to the base. A second control used a count of −1 and gave −4 and 2 fmol/s. Omitting the ligand from the row booking preserved both global totals but missed the middle node by 12 and 6 fmol/s respectively. Immobilizing the binder stopped transport in these controls, which had no direct free-ligand route. [Replay driver](checks/forms_face.py) · [Stored-row projection](https://github.com/Eidosoma/Cells/blob/7ece26559d7b459928d6a7a7b819fb613b51a984/src/cells/numerics/surface_transport.py#L131)

A separate CPU float64 run through `resolved_pump_tissue@3` used the declared two-lumen binding fixture and four 1 ms IMEX steps. By 4 ms the face had transferred 0.0439183230 fmol of binder. Bound protons accounted for 0.00446872212 fmol and free protons for 0.0000000721629 fmol. The largest difference between an independently reconstructed binder or proton transfer and either node’s recorded inventory change was 6.94 × 10⁻¹⁸ fmol across the five saved times. The run directory `lean-forms-face-balance-20261123` contains `forms-face.json`, `native-tests.log`, the axiom audit and a frozen copy of the driver. [Tissue fixture](https://github.com/Eidosoma/Cells/blob/7ece26559d7b459928d6a7a7b819fb613b51a984/tests/unit/test_rapid_binding_world.py#L685) · [Model ledger](https://github.com/Eidosoma/Cells/blob/7ece26559d7b459928d6a7a7b819fb613b51a984/src/cells/models/surface_pump_v3.py#L3695)

Two published experiments support carrier-assisted transport at different scales. In rabbit ventricular myocytes, a 20 nM rise in free H⁺ took 25.1 ± 5.1 s to travel between regions about 40 µm apart in HEPES and 5.93 ± 2.96 s with carbonic buffer. With carbonic anhydrase inhibited the delay was 15.53 ± 2.65 s (means ± SEM, 10, 7 and 8 cells respectively). In a dialysis experiment, adding uncrosslinked myoglobin to a polymer film raised initial oxygen flux to about three times the carrier-free value of 3 × 10⁻⁷ kg m⁻² h⁻¹. The protein subsequently leached, and crosslinking also impaired oxygen unloading. A quantitative test of the Cells face would require form-resolved transfer and both endpoint inventories under matched conditions. [Spitzer et al., Figs. 1–2](https://doi.org/10.1113/jphysiol.2001.013268) · [Figueiredo et al., Figs. 6–7](https://doi.org/10.1590/0104-6632.20140313s00002307) · [Measurement records](checks/data/mobile_buffer_transport.json)

<a id="fr38-extracellular-producer"></a>

## 23 November 2026 · A producer’s RNA inside and outside after replacement

The development fixture below passed 14 checks. The independent registered FR-38 comparison subsequently **failed R1**, including the blank and labelled route-1 readouts, and found **R2 inconclusive** on the observed convergence order. The subsequent non-blind diagnosis traced route 1 to the engine’s gross cohort loss and the reference’s net loss after blank subtraction. The engine reproduced the reference’s separate gross closed form to 2 × 10⁻¹⁴. The registered verdict stands. [Published verdict D313](https://github.com/Eidosoma/Cells/blob/81a98ca025ee662a0846aa13868dfc93fa87ea22/docs/DECISIONS.md#L9867) · [Route-1 diagnosis D316](https://github.com/Eidosoma/Cells/blob/a8f9810c791986a25a38f8ecb718cbfdf7479fec/docs/DECISIONS.md#L9972)

For one producer label, each gross export carries the cell’s source share and each return carries the outside source share. Lean proves that adding the two balances cancels both transfers. Degradation on either side and material removed with the departing cell remain in the account. A second proof bounds the original producer’s RNA in the new cell by cumulative gross return after replacement, provided the new cell starts with zero of that label and has no other input of it. This holds for any number of steps. [Formal balances](CellsProofs/Chemistry/ProducerReplacement.lean)

On public Cells `fd2bb88c`, the FR-38 fixture ran `resolved_pump_composite@1` and `resolved_pump_tissue@3` with templated polymerisation, scheduled replacement and neutral labels. The producer left at 3,000 s. All 14 native checks passed, including disk restart at 3,600 s. The independent reader recovered all 15 removed label amounts and nine counter offsets from the checkpoint. The combined durable RNA balance closed within 6.01 × 10⁻²³ fmol. The new cell contained 1.0534 × 10⁻²⁶ fmol of founder RNA after 1.1173 × 10⁻²⁶ fmol had returned. Swapping two extracellular labels moved 8.114 × 10⁻⁹ fmol to the wrong producer and preserved total RNA. The comparison detected it. [Checkpoint reader](checks/producer_replacement.py) · [Native fixture and its labelled outputs](https://github.com/Eidosoma/Cells/blob/fd2bb88ce444b48344236024a2a18844f59041a4/validation/gene_regulation/replace_restart.py)

At 4,800 s the labelled stock gave 11.02171 founder copy-equivalents outside. The reconstruction from export and outside degradation gave 11.00904, within the 0.02739-copy bound. All three post-replacement outputs had finite bounds. At the deliberately sparse output times 0, 3,000 and 4,800 s, the earlier reader accepted 100 against 1.7077 with an infinite bound. The fixed reader reports insufficient resolution and a null bound. An additional observation at 1,500 s exposes the disagreement. The earlier nine-verdict intracellular fixture also passed the updated Lean-side reader. The evidence run `lean-export-retention-leak-20261123` contains the public engine snapshot, native checkpoint and output in `restart/`, and the independent results in `producer.json` and `producer-legacy.json`. [Regression cases](https://github.com/Eidosoma/Cells/blob/fd2bb88ce444b48344236024a2a18844f59041a4/tests/unit/test_fr38_replace_restart.py)

Alexander et al. measured about 370 donor miR-146a copies per recipient cell in lysates at 24 h. The recipient mouse dendritic cells lacked the assayed RNA gene, the donor cells were absent during exposure, and the study included a donor-null control. The count includes surface-associated RNA. A recipient reporter supported intracellular access for some RNA. This provides a source attribution and a single endpoint. Estimating gross return or post-wash persistence requires a time course measuring both compartments. [Figure 3](https://www.nature.com/articles/ncomms8321/figures/3) · [Figure 4i](https://www.nature.com/articles/ncomms8321/figures/4) · [Measurement record](checks/data/alexander2015_donor_rna.json)

The checkpoint records extracellular degradation as a physical total. Individual producer amounts are checked using the saved shares and the retention reconstruction. The reader rejected four altered copies of the report. They contained a label swap at fixed total, an infinite bound, a missing bound or an insufficient-resolution status attached to a nominal pass. These control outcomes are in `reader-controls.json`. [Public fixture](https://github.com/Eidosoma/Cells/blob/fd2bb88ce444b48344236024a2a18844f59041a4/validation/gene_regulation/replace_restart.py)

<a id="fr38-pre-replacement-resolution"></a>

### Output times used to estimate the export-grid error

Two positive equal-size pulses can give the same cumulative export at both ends of an unsampled interval. With positive first-order degradation the earlier pulse leaves strictly less RNA at observation, as Lean proves. Cells estimates the grid error by dropping alternate output times. The known-rate integration ends at replacement, but its resolution check looks for a removed sample all the way to the later observation. On `fd2bb88c` using output times 0, 3,000 and 4,800 s correctly yielded insufficient resolution. Adding only 3,300 and 3,600 s gave an estimate of zero grid error at 4,800 s and accepted a matching 1.707738-copy readout with a 4.85 × 10⁻¹⁴-copy bound. Both grids sampled exactly the same two points during the founder’s lifetime. Adding a sample at 1,500 s instead gave a usable comparison and rejected the deliberately wrong 100-copy readout. The standard 600 s fixture samples the export interval. The independent reader requires an interior observation there. [Native estimator](https://github.com/Eidosoma/Cells/blob/fd2bb88ce444b48344236024a2a18844f59041a4/validation/gene_regulation/cohort.py#L187-L199) · [Three-grid control, run with `--resolution`](checks/producer_replacement.py)

<a id="mt1b-buffered-reversal"></a>

## 23 November 2026 · Mitochondrial proton-current reversal at three pH gradients

The version-2 leak reads free protons on each side of the membrane from the general binding closure. Lean specializes the held-ligand uniqueness proof to the proton at an endpoint, then the constant-field reversal proof to the two free log concentrations. At zero voltage and on the regular Bernoulli branch the inside-minus-outside reversal voltage is (RT/F)(log h_out − log h_in). The earlier series result gives the reversal ratio on the small nonzero polynomial branch. [Buffered proof](CellsProofs/Transport/BufferedProtonLeak.lean) · [Bernoulli result](CellsProofs/Transport/ProtonLeak.lean)

The `resolved_pump_tissue@3` comparison on `fd2bb88c` prepared two buffered compartments at each published pH pair. It changed outside buffer capacity between 1 and 100 mM at fixed free pH, kept the initial charge anchors balanced and found the root of the actual clamped flux. All six reversals agreed with the independent Nernst calculation within 10⁻⁶ mV. Current changed direction on opposite sides of every root. Substituting stored proton equivalents gave a nonzero current there. [Driver](checks/ims_proton_leak.py) · [Version-2 route](https://github.com/Eidosoma/Cells/blob/fd2bb88ce444b48344236024a2a18844f59041a4/src/cells/laws/transport/proton_leak_v2.py)

| Matrix / bath pH | Mitoplasts | Measured reversal, mean ± SEM (mV) | Cells (mV) | Cells minus mean (mV) |
| --- | ---: | ---: | ---: | ---: |
| 6 / 7 | 6 | −62.23 ± 1.92 | −58.96 | +3.27 |
| 6 / 7.5 | 3 | −91.13 ± 1.82 | −88.44 | +2.69 |
| 6.5 / 6 | 4 | +28.82 ± 6.70 | +29.48 | +0.66 |

Bertholet et al. measured fatty-acid-activated currents in mouse skeletal-muscle mitoplasts. The worksheet supplies all 13 individual voltages. The driver calculates SEM from the sample SD and uses the figure’s 24 °C Nernst reference. Each prediction falls inside its group’s descriptive two-sided 95% Student t interval for the mean. The comparison was retrospective and used no fitted parameter. A separate measured bath temperature and an absolute permeability calibration remain unresolved. Full numerical outputs and both capacity controls are in `lean-export-retention-leak-20261123/proton.json`. [Extended Data Fig. 3d](https://www.nature.com/articles/s41586-019-1400-3/figures/8) · [Source workbook and cell ranges](checks/data/bertholet2019_proton_reversal.json)

In voltage-clamped rat alveolar epithelial cells, reducing external buffer from 100 to 1 mM preserved the measured reversal potential and typically lowered current by 10–30%. The Cells clamp fixes local free pH and gives the same zero-voltage flux at both buffer capacities within its numerical tolerance. This study constrains the interpretation of current magnitude in a different preparation. Cortese et al. independently measured differences between mitochondrial intermembrane-space and external-medium pH. [DeCoursey and Cherny](https://pubmed.ncbi.nlm.nih.gov/8804602/) · [Cortese measurements and compartment definitions](checks/data/cortese1992_ims_ph.json)

<a id="fr38-producer-replacement"></a>

## 22 November 2026 · RNA by producer across replacement and restart

The observations below document the earlier intracellular fixture. [Public extracellular replay and repaired resolution check](#fr38-extracellular-producer)

For a producer identified by cell, generation and chain, Lean combines the hold balance with the balance of each fate. At replacement, RNA still attached and RNA still in either fate enter the departing occupant’s removal records. RNA degraded during that lifetime is a separate term. Each newcomer’s cumulative counter starts at zero relative to its birth value. Mathlib’s telescoping sum proves that any number of completed lifetimes plus the current one recover the whole counter increment. For each label the disjoint row and hold reports add. Normalized shares recover the physical amount, and a newcomer with zero pre-event share receives zero of the outgoing RNA. The calculation assumes one producer per fate row and no other flow. [Lean proof](CellsProofs/Chemistry/ProducerReplacement.lean) · [Published replacement balance, §9.16](https://github.com/Eidosoma/Cells/blob/0a1c1b0dc8145c9c313c02a4ed57cfe5433b2efe/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1483-L1515) · [Per-label event records, §9.18](https://github.com/Eidosoma/Cells/blob/0a1c1b0dc8145c9c313c02a4ed57cfe5433b2efe/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1773-L1786)

Public Cells `0a1c1b0d` refused templated polymerisation beside scheduled cell replacement at definition time. The same admission test passed again on public `1e72a71b` (`public-1e72a71b-refusal.log`). The gene-regulation owner’s development revision `3f9893fd6b73c2138c0a931fbe99556a042d1bf8` admits the composition. The owner’s fixture runs `resolved_pump_composite@1` and `resolved_pump_tissue@3` with templated polymerisation, scheduled replacement v1 and neutral arrival labels. It replaces the producer at 3,000 s, saves to disk at 3,600 s, and runs to 4,800 s. All nine returned verdicts passed. Every resumed history field compared bit for bit with the uninterrupted run and all three resumed readouts agreed. Of the founder’s window-marked RNA, 38.0177 equivalent copies were alive at window close (1,200 s) and 31.6306 at the chase measurement (2,400 s), a fraction of 0.831997. At replacement 29.0435 equivalent copies from that window left the cell. [Public admission guard](https://github.com/Eidosoma/Cells/blob/0a1c1b0dc8145c9c313c02a4ed57cfe5433b2efe/src/cells/operators/templated_polymerisation.py#L969-L979) · [Independent checkpoint comparison](checks/producer_replacement.py)

The independent comparison read the saved pre-event fate amounts and the first resumed checkpoint. All eight fate amounts by label matched the departing records exactly. Four hold entries also matched, including the base label holding 8.23718256401 × 10⁻⁷ fmol. Seven cumulative counters had matching founder totals and newcomer birth offsets. Across both generations the largest hold or fate balance residual was 1.02 × 10⁻²¹ fmol. In a control, swapping the founder’s window label with the newcomer’s label on the durable fate preserved its physical total exactly. The per-label comparison detected the 4.11026306315 × 10⁻⁸ fmol assigned to the wrong producer. [Checkpoint reader and switched-label control](checks/producer_replacement.py)

**Development report writer repaired.** On the first revision the native command wrote the checkpoint and then raised `TypeError` while encoding four NumPy booleans. The owner’s acceptance test passed because it read the verdicts in memory. At the repaired development revision `4099775c8e931c38d276a2fe8c6f3121baed60ed`, the same command wrote `replace_restart.json`, returned success and reported all nine verdicts true. The before-and-after JSON differed only in the revision and snapshot path. All 217 checkpoint arrays matched in dtype, shape and bytes, and the independent reader recovered the same balances. In the frozen run `lean-fr38-producer-replacement-20261122`, `owner-replay.log` retains the original failure. The repaired source is in `candidate-4099775c`, the native JSON and checkpoint in `native-fixed`, and the independent result in `producer-fixed.json`. [First replay](https://github.com/Eidosoma/Cells/blob/45e9668f3416cc8ac43e4e6c0f191ae162c43451/lean/PROGRESS.md#fr38-producer-replacement) · [Reader of the native result](checks/producer_replacement.py)

Cells Evidence located a human example of RNA persisting outside its source. Ng et al. detected placental lactogen mRNA in maternal plasma two hours after delivery in 4 of 13 women. The separate 24-hour group had 0 of 8 detectable. These denominators count women. The signal could include RNA released near delivery. An extracellular producer label and the fate of individual molecules remain open, and the Cells replacement fixture contains no extracellular RNA export. [Primary study, Figure 4](https://doi.org/10.1073/pnas.0637450100) · [Counts, timing and units](checks/data/ng2003_postpartum_rna.json)

<a id="fr31-pore-endpoint-repair"></a>

## 22 November 2026 · Pore-clock repair on public main

On public Cells `0a1c1b0d`, the original FR-31 reproducer passed at all three adjacent binary64 cutoffs in both the single-lineage and population runners of `cells.assembly_lineages@2`. At the middle cutoff, 1.4042194113471334 s, the founder still had 2.42287768366 × 10⁻¹⁷ s to go. Both runners kept it alive there and at the preceding cutoff, then recorded rupture at the following cutoff. The independent control with exactly sufficient exposure still ruptured at equality. Every tested ledger closed. The repaired clock decides whether exposure is sufficient from the exact binary inputs and records the event time in binary64. [Public repair](https://github.com/Eidosoma/Cells/blob/0a1c1b0dc8145c9c313c02a4ed57cfe5433b2efe/src/cells/models/assembly_lineages_v2/pore_clock.py#L82-L105) · [Original failed run and exact inequality](https://github.com/Eidosoma/Cells/blob/870c9353c92b7e614f25a768f2dabecf7b81d49c/lean/PROGRESS.md#fr31-pore-endpoint)

The rate and temperature calculations, threshold controls, host heat and population survival outputs exactly matched the earlier run. The three native endpoint tests also passed. The frozen run `lean-fr38-marked-fates-20261122` stores the public source in `base-0a1c1b0d`, the full replay in `pore.json` and the native test result in `pore-tests.log`. [Unchanged reproducer](checks/vesicle_pore.py) · [Rate, heat and survival comparisons](#fr31-pore-rate-heat)

<a id="fr38-marked-fates"></a>

## 22 November 2026 · Marked RNA at detachment and after label reuse

Lean proves that the durable and short-lived subsets of a finite set of marked detachments account for every event exactly once. In Cells’ continuous-amount model, a step sends fractions `p` and `1 − p` of gross release to the two fates. Lean proves that they sum to the marked gross amount over any half-open window, including when `p` changes between steps. Applying a separate survival fraction in [0, 1] to each fate leaves a combined surviving amount between zero and the original marked amount. [Lean proof](CellsProofs/Chemistry/MarkedRelease.lean) · [Mathlib finite partition](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L117-L124)

On public engine `947ff262`, three compiled `resolved_pump_composite@1` worlds used `cells.templated_polymerisation@1` on the `resolved_pump_tissue@3` host. Two also used `cells.neutral_arrival_labels@1`. The hold started with 80 copies and there were zero new completions. Marking applied at release during [2, 4) and [6, 8) s. The durable fraction changed from 0.75 to 0.25 at 6 s. The two fates received 1.02212491320 × 10⁻¹⁰ fmol in the marked intervals, within 2.54 × 10⁻²³ fmol of the independently measured decrease in the hold. The unlabelled, reused-label and separate-label runs matched bit for bit across all 39 physical readouts at all 21 observations. Their diagnostics agreed. At 8 s the reused label held 5.10964032529 × 10⁻¹¹ fmol in the durable fate and 5.10570681890 × 10⁻¹¹ fmol in the short-lived fate. The maximum discrepancy from adding the two separately marked cohorts over all observations was 1.30 × 10⁻²⁶ fmol or less. [Comparison driver](checks/arrival_windows.py) · [Engine release and cohort definitions](https://github.com/Eidosoma/Cells/blob/947ff262c7fba53b53b32a7c44394e84be3fa897/docs/TEMPLATED_POLYMERISATION_LAWS.md#914-erratum-c-route-1-on-shares)

An independent counter-based reconstruction exposed a time-resolution limit. On a two-second output grid the short-lived cohort differed from the analytical integral by 4.80 × 10⁻⁸ relative at the last sample, above the 3 × 10⁻⁸ direct comparison tolerance. On the same run sampled every 0.5 s the maximum relative error fell to 2.94 × 10⁻⁹ or less. Both fates passed the direct comparison and the engine’s grid-error check. The run saves the errors on both grids. The synthetic point and interval controls also retained their earlier results, including a chase fraction of 6/8. [Grid estimate](../validation/gene_regulation/cohort.py#L179) · [Analytical reference](../validation/gene_regulation/release_check.py#L112)

Marking at completion was checked separately under both machine-return policies. Across 62 saved observations, the largest machine-pool error was 1.55 × 10⁻²⁰ fmol and the largest residue error was 1.19 × 10⁻¹⁹ fmol. The marked hold drained after its window closed, with material reaching both fates. In two lossless worlds the public reader recovered all four fate records, including the formerly missing short-lived RNA counter. The marked amount stayed equal to gross release inside [2, 8) s, reaching 7.66593665955 × 10⁻¹¹ fmol per fate. The ten-second total gain was 1.27765623623 × 10⁻¹⁰ fmol per fate. [Inventory and lossless replay](checks/terminal_release.py) · [Original failure](https://github.com/Eidosoma/Cells/blob/f11bfae57c7d3db1ac632b313cdb05dd863063de/lean/PROGRESS.md#fr38-lossless-fate) · [Public exporter repair](https://github.com/Eidosoma/Cells/commit/36225a79)

Ntini et al. measured RNA in chromatin and nucleoplasmic fractions after a synthesis pulse. The authors’ ACTB row gives a 3.35 min chromatin-association half-time in human MCF-7 cells. Tutucci et al. counted ASH1 RNA spots per cell through mitosis in 21 yeast cells and reported 6.1 ± 2.8 min for the decline. The type of uncertainty is unspecified. These experiments give separate timescales for chromatin dissociation and RNA abundance. A direct test of the Cells chase fraction requires the amount marked at detachment and a later measurement of that same cohort. [Ntini et al., Figure 1](https://doi.org/10.1016/j.cels.2023.09.005) · [ACTB result table](https://github.com/evgnt/chrTT-seq/blob/a86a76de0245fca5d52def6bd630904a4847497e/data/mRNA_allfeatures) · [Tutucci et al., Figure 6](https://doi.org/10.1038/nmeth.4502) · [Measurement definitions](checks/data/rna_chase_observables.json)

The frozen run `lean-fr38-marked-fates-20261122` contains the source in `record` and the numerical outputs in `windows.json`, `inventories.json` and `lossless.json`.

<a id="fr42-neutral-survival"></a>

## 22 November 2026 · Neutral labels in the compiled tissue model

For one step with constant arrivals and a common constant per-molecule loss rate, Lean proves that every positive final amount up to the starting amount plus gross arrivals determines exactly one nonnegative loss exponent. The upper endpoint gives zero loss. Each label ends with a nonnegative amount, all labels sum to the physical endpoint, and their normalized shares sum to one. A label with zero initial share and zero inflow stays empty. Without arrivals the shares of an occupied pool stay fixed. An empty pool supplies no information about a loss rate. The proof uses Mathlib’s exponential secant slopes, continuity at zero and intermediate value theorem. [Finite-step proof](CellsProofs/Chemistry/ArrivalSurvival.lean) · [Cells share update](../src/cells/numerics/label_shares.py)

On Cells `73afa19b`, the `resolved_pump_composite@1` model with the `resolved_pump_tissue@3` host ran for one second with and without `cells.neutral_arrival_labels@1`. The two runs matched bit for bit across all 42 shared history fields and 76 shared observations, including the energy records. The diagnostics also agreed. All five quadratic-loss pools kept their shares bit for bit. The three-unit pool ended at 0.7499996134802815 fmol, including 0.24999987116009384 fmol in the new cohort, against the exact 3/4 and 1/4 fmol. The analytic two-unit blank ends at 2/3 fmol, giving 1/12 fmol by subtraction. [Compiled comparison](checks/arrival_survival.py) · [Fixture and tolerances](../tests/unit/test_neutral_arrival_labels.py#L465)

The arrival window opened at 0.25 s and closed at 0.5 s. When the label was reused at 0.75 s, 0.08295689561 fmol of its earlier material remained in the cell. Old survivors plus new arrivals reached 0.16721168136 fmol at 1 s. Across seven observation times, the largest absolute difference from the independent constant-rate integrals was 2.78 × 10⁻¹⁷ fmol in the cell and 1.37 × 10⁻¹¹ fmol at the outside node. The largest relative discrepancy in the reporters’ physical balances was below 1.11 × 10⁻¹⁶. Separately, eight constructed steps covered zero starting stock, zero arrivals, zero loss, near-zero loss and rapid clearance on NumPy and CPU JAX. The maximum absolute share error was 1.11 × 10⁻¹⁶. The empty-row control preserved its stored shares. The frozen run `lean-fr42-neutral-survival-20261122` keeps the source in `record` and the results in `arrival-survival.json`. [Driver and analytical controls](checks/arrival_survival.py) · [Engine reference for the finite step](../src/cells/numerics/label_shares.py#L64)

Jovanovic et al. recorded separate medium and heavy Actn1 signals five hours after switching isotope medium in mock-treated mouse dendritic cells. The heavy fractions of the paired signals were 17.19% and 10.11% (mean 13.65%, sample SD 5.01 percentage points, two replicates). The denominator in each replicate is the sum of its two isotope channels. The study’s normalization cancels in that ratio. Recycled medium amino acids can enter newly synthesized protein. The measurements illustrate how to observe a labelled fraction. Testing the model’s common loss rate would require an independent measure of cohort turnover. [Primary study, Figure 1](https://doi.org/10.1126/science.1259038) · [GEO series GSE59792](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE59792) · [Four sample accessions and signal values](checks/data/jovanovic2015_actn1.json)

<a id="fr38-survival-readout"></a>

## 22 November 2026 · Comparing the two RNA survivor counts

For a cohort alive at the close of a release window, let `r` be the product of its subsequent survival factors. Lean proves that the absolute difference between the measured later count and `r × measured count at close` is at most `later error + r × close error`, given actual absolute bounds on both counts. A positive measured count at close makes this test equivalent to the ratio test. At zero the ratio is undefined. Cells estimates its numerical errors by comparing two observation grids. Whether those estimates bound the actual errors is a separate assumption. [Proof](CellsProofs/Chemistry/ArrivalWindow.lean) · [Reader and grid estimates](https://github.com/Eidosoma/Cells/blob/57c3cb909db5ebe9a24b90f3d78d7c6a182fd72b/validation/gene_regulation/cohort.py#L182-L218)

On `ce0ce9b2` the public checker accepted a synthetic short-lived RNA ratio of 1 against ¼ with only three observations. It assigned an infinite tolerance. A resolved empty cohort raised a division-by-zero exception. After the repair merged at `32c2f84d`, the same four controls reported insufficient resolution, a resolved mismatch, an empty cohort, and a passing calibrated turnover control. All eight saved R1 and R2 ratios passed on both revisions when reread from the original unlabelled engine exports at `da21173d`. Across both fates and both polymerase return policies, the largest absolute discrepancy in the ratio was 2.91 × 10⁻⁶. The largest discrepancy used 22.1% of its estimated allowance. The frozen run `lean-survival-rupture-mito-20261122` holds `rna-before.json` and `rna.json`. [Replay](checks/release_survival.py) · [Cells repair](https://github.com/Eidosoma/Cells/commit/32c2f84d) · [Public checker](https://github.com/Eidosoma/Cells/blob/57c3cb909db5ebe9a24b90f3d78d7c6a182fd72b/validation/gene_regulation/release_check.py#L329-L357)

These eight development-export readouts precede the registered blind comparison. Its R1 failed and R2 was inconclusive. [Registered verdict and route-1 diagnosis](#fr38-extracellular-producer)

<a id="fr31-osmotic-rupture"></a>

## 22 November 2026 · Vesicle tension, area and time to first rupture

The registered D298 comparison passed five two-sided temperature checks and five one-sided osmotic checks. The osmotic rows constrain a lower bound on the rupture rate at the external tension. The neutral-DOPC fit also retains its reported 14–28% overprediction at the in-sample 7.5 mN/m setting. Interpreting the score assumes that first rupture records first pore opening and, in the osmotic comparison, comparable vesicle sizes across studies. [Registered verdict and scope](https://github.com/Eidosoma/Cells/blob/a6acbc27/docs/DECISIONS.md#d298-the-vesicle-rupture-blind-test-passes-set-1-five-of-five-set-2-five-of-five-one-sided-weak)

Cells Evidence found that Shibly et al.’s Figure 4A follows swelling and rupture **on the same neutral DOPC vesicles**. At a 3 mM osmotic difference and 4 mN/m of applied tension, the reported plateau radius increase was 0.86% (17 vesicles). The corresponding spherical area ratio is 1.01727. The paper reports 4.1 ± 0.1 mN/m of osmotic tension and 8.1 mN/m total. Its equation 6 with the printed mean modulus of 218 mN/m gives 3.7496 mN/m. The modulus itself has a 26 mN/m SD. Figure 4A displays selected relative-radius traces. The full cohort’s linked absolute areas and rupture or censoring times remain unavailable. Most Figure 4B vesicles ruptured before reaching a plateau. [Primary study, Figures 2 and 4](https://doi.org/10.1016/j.bpj.2016.09.043) · [Measured inputs](checks/data/shibly2016_swelling.json)

In Saha et al.’s charged 40:60 DOPG/DOPC vesicles at 25 °C, increasing the applied tension from 3.5 to 4.5 mN/m raised the mean rupture rate from 0.0046 to 0.030 s⁻¹, a factor of 6.52. The rupture assay used a 12 mOsm/L difference. A separate swelling cohort at 13 ± 5 mOsm/L yielded an independent geometry-based tension estimate of 3.0 ± 0.1 mN/m. The 2.6 ± 0.2 mN/m estimate in the rupture table comes from matching rates. These data support a cross-cohort comparison of held tension and rupture kinetics. Testing the area-distribution theorem still requires absolute initial sizes and survival from one cohort. The frozen calculation is `vesicle.json`. [Primary study, Tables 1 and 3](https://doi.org/10.1021/acs.jpcb.0c03681) · [Measurements](checks/data/saha2020_osmotic_rupture.json) · [Calculation](checks/vesicle_area.py)

<a id="mt1b-outer-admission"></a>

## 22 November 2026 · Combined charge with a conducting outer face

Two development worlds connected the seven-cycle matrix and finite intermembrane space (IMS) to a held bath through a potassium-only face. Their sole capacitor spanned matrix and IMS. Both completed two 1 ms steps. With matched potassium the initial IMS-minus-bath voltage was 0 mV. With 140 mM in the IMS and 5 mM in the bath it was −85.61293 mV, as required by potassium equilibrium at the fixture temperature. The maximum change in combined row charge was 1.27 × 10⁻¹⁸ fmol of charge equivalents. Omitting the IMS gave a change of 4.64 × 10⁻⁸ fmol in the same control. [Coupled development replay](checks/mitochondrial_outer_face.py) · [G5 initialization rule](https://github.com/Eidosoma/Cells/blob/57c3cb909db5ebe9a24b90f3d78d7c6a182fd72b/docs/MITOCHONDRIA_DESIGN.md#g5-the-outer-membranes-potential)

Lean also proves that summing charge over moving forms gives the base row’s charge plus the charge of the bound ligand receipts. Signed controls at the registered ADP, ATP and phosphate forms reproduce this identity. The public parser on `57c3cb90` admits K and AMP individually on this fixture and refuses H, Mg, ADP, ATP and Pi. The joint declaration stops at ADP because the face lacks a rule for its forms. That comparison used the original face. The later forms-aware law has its own [charge and carrier comparison](#forms-face-carriage). The full MT-1b anchor and start are separate tests. The frozen result is `mito.json`. [Form-flux proof](CellsProofs/Chemistry/MitochondrialCharge.lean) · [Registry admission](https://github.com/Eidosoma/Cells/blob/57c3cb909db5ebe9a24b90f3d78d7c6a182fd72b/src/cells/registry/species_registry.py#L1620-L1652) · [Per-form face design](https://github.com/Eidosoma/Cells/blob/57c3cb909db5ebe9a24b90f3d78d7c6a182fd72b/docs/MITOCHONDRIA_DESIGN.md#mt-1bs-outer-membrane-a-face-that-reads-the-ims-closure-design-22-november-2026)

<a id="fr38-lossless-fate-repair"></a>

## 22 November 2026 · Both lossless RNA fates now report their survivors

The exporter repair merged at `36225a79` includes local release fates in the existing zero-loss rule. On engine `fe6d25e9`, the original compiled reproducer recovered all four fate records, up from three. In both ten-second worlds the reader returned 1.2776562362330652 × 10⁻¹⁰ fmol surviving for each fate, equal to its measured gain and cumulative detachment. The recorded amounts and physical releases matched the old run. The direct-product and release-fate regression rows also passed. The current frozen replay in `lean-release-energy-charge-20261122` records `repaired-lossless.json`. [Repair and regression](https://github.com/Eidosoma/Cells/commit/36225a79) · [Original failure and matched control](#fr38-lossless-fate)

The heat comparisons below use two physical RNA fates and one unlabelled class. Erratum C assigns neutral cohort labels to shares of their physical pools. The separate FR-42 share-based comparison remains open. [Release-law erratum C](https://github.com/Eidosoma/Cells/blob/fe6d25e9eee7a7d0422568fd356a57e67ef03301/docs/TEMPLATED_POLYMERISATION_LAWS.md#914-erratum-c-route-1-on-shares)

<a id="fr38-release-energy"></a>

## 22 November 2026 · Heat booked at RNA detachment

FR-38 gives the held RNA and each physical fate the same standard energy per molecule at 1 M. Only the receiving row has a concentration-dependent energy. Writing `cap = volume × 1 M`, its concentration term is `RT n (ln(n/cap) − 1)`. Lean proves that its finite-step slope is nonpositive when both endpoint amounts are positive and at most `cap`, including a step with the same amount at both ends. Multiplying the opposite slope by each nonnegative detachment gives nonnegative heat for every split fraction. An inactive fate books zero release heat even while degradation changes its concentration. The conservation proof sums synthesis, detachment and degradation over any finite family of fate rows and counts the hold’s standard energy once. [Lean proof](CellsProofs/Chemistry/ReleaseEnergy.lean) · [Cells release law, §9.5–9.7](https://github.com/Eidosoma/Cells/blob/36b77006425c858c26727fa73181e7011d049a7c/docs/TEMPLATED_POLYMERISATION_LAWS.md#95-free-energy-and-heat)

Three compiled R1 controls released RNA from the initial hold with new synthesis and degradation off. At fractions 0, ½ and 1, the largest discrepancy against a 65-digit endpoint calculation was 4.36 × 10⁻²² pJ over 18 saved states. A fourth compiled world had synthesis and both degradation routes active. Its durable fraction switched from 0 to ½ to 1. The comparison reconstructed the intermediate operator state of each compiled step to price the two half-steps separately. Over 60 half-steps, the largest discrepancy for release heat was 1.30 × 10⁻²² pJ. For the entire state-function balance it was 3.83 × 10⁻¹⁹ pJ. There were 40 fate half-steps in which the amount fell and its release booked exactly zero. Booking detachment a second time would add 1.17 × 10⁻⁷ pJ over the run. In a separate component check, equal release and loss of 10⁻¹³ fmol left the fate amount unchanged and still booked 8.91 × 10⁻¹² pJ of release heat. [Replay](checks/release_energy.py) · [Engine route booking](https://github.com/Eidosoma/Cells/blob/36b77006425c858c26727fa73181e7011d049a7c/src/cells/operators/templated_polymerisation.py#L1355-L1400)

Bellecourt et al.’s wild-type RNA curve measures released terminator-length RNA divided by all terminator-length RNA. Its clock starts when elongation resumes upstream of the terminator. The plotted curve can constrain the combined arrival and release time course. Separate timing of completion is needed to isolate the dwell. It also supplies no measurement of release heat. [Primary study, Figure 6B](https://pmc.ncbi.nlm.nih.gov/articles/PMC6402830/#F6)

<a id="mt1b-combined-charge"></a>

## 22 November 2026 · The mitochondrial matrix and intermembrane-space charge

At fixed water volumes, the inventory is the sum of each species’ valence times its amount in the matrix and intermembrane space (IMS). Lean proves that its change equals the net signed charge imported across the outer boundary when internal chemistry conserves charge. It specializes the existing proof for all seven inner-membrane cycles to arbitrary signed extents. On a conducting passive face, zero total current determines one voltage. This voltage can be nonzero while individual ions move. Fixing the matrix charge alone leaves the initial total undetermined. The MT-1b declaration imposes zero outer voltage at the anchor and start states. Conservation carries the initialized total through the subsequent trajectory. [Lean proof](CellsProofs/Chemistry/MitochondrialCharge.lean) · [G4 and G5 anchor rule](https://github.com/Eidosoma/Cells/blob/36b77006425c858c26727fa73181e7011d049a7c/docs/MITOCHONDRIA_DESIGN.md#g5-the-outer-membranes-potential)

Two steps of the compiled seven-cycle world gave equal and opposite matrix and IMS charge changes within 6.31 × 10⁻²⁴ fmol of charge equivalents. A separate check exercised the generic compiled passive face with two mobile ions. Matched concentrations gave zero current. In the symmetric salt gradient the ions moved with total unsigned flux 0.002 fmol of charge equivalents per second and zero net charge flux. An unequal gradient required −8.19039 mV (IMS minus bath) for zero current to rounding. Forcing 0 mV in that control leaves an outward 0.001 fmol of charge equivalents per second. These are component results. The per-form outer-membrane closure and its coupling to the full MT-1b start state still need an integrated replay. [Comparison](checks/mitochondrial_charge.py) · [Component coverage](https://github.com/Eidosoma/Cells/blob/36b77006425c858c26727fa73181e7011d049a7c/validation/mitochondria/component_comparison.py#L35-L41)

Cells Evidence found a preparation-specific measurement by Abrantes et al. In intact cells from a human cell line, bulk IMS and cytosolic pH gave an inferred IMS-minus-cytosol potential of +33 ± 11 mV under proton equilibrium. This leaves the isolated-mitochondrion bath anchor unmeasured. [Primary study, Figure 1E and equation 1](https://doi.org/10.1016/j.mito.2026.102218) · [Measurements and scope](checks/data/abrantes2026_outer_voltage.json)

The frozen run `lean-release-energy-charge-20261122` records the compiled checks in `energy.json` and `charge.json` and their source revisions in `verification.json`.

<a id="fr38-terminal-inventories"></a>

## 22 November 2026 · Polymerase and RNA inventories at terminal release

In FR-38, a completed RNA enters a hold before it detaches into one of two fates. A chain with the `returned` policy frees its polymerase at completion. A chain with the `held` policy frees it at detachment. Lean proves conservation of the shared machine pool for any finite collection of chains with either policy. It also proves the residue balance through detachment. With initially empty stages and counters, residues supplied at stage exits plus residues already in the initial hold equal residues in unfinished chains, completed RNA still held, and all RNA detached so far. The two fates sum to total detachment at each update, even when their fractions change. [Lean proof](CellsProofs/Chemistry/TerminalRelease.lean) · [Engine ledgers](https://github.com/Eidosoma/Cells/blob/fc07c545836b155928aeca3e9ba74528d6e3b66d/src/cells/operators/templated_polymerisation.py#L1992-L2012)

The compiled R1S development worlds started with 80 held RNAs. They switched completion class at 20 s and durable fraction from 0.75 to 0.25 at 40 s. Across 31 saved times per policy, the largest absolute residuals were 1.55 × 10⁻²⁰ fmol of machines and 8.94 × 10⁻²⁰ fmol of residues. Independently reconstructed terminal-hold and fate-row balances also closed. Counting the initial hold under the opposite machine policy produced an 80-machine error with either policy. The frozen run `lean-release-inventories-20261122` records the inputs in `evidence` and the observed maxima in `inventories.json`. [Compiled replay](checks/terminal_release.py)

Harden et al. observed purified *E. coli* polymerase remaining on DNA more than four seconds after RNA departure in 87 of 100 selected traces. A separate set of recordings detected a second, antisense RNA in 78 of 114 traces with reverse polymerase motion and 5 of 257 without it. These observations distinguish RNA departure, DNA retention and productive reuse. They leave the return time to the Cells free pool unresolved. [Primary study, Figures 1 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6978322/) · [Counts and denominators](checks/data/harden2020_polymerase_retention.json)

<a id="mt1b-local-proton-read"></a>

## 22 November 2026 · Which compartment supplies the proton leak

Cortese, Voglino and Hackenbrock measured pH with soluble FITC-dextran in the intermembrane space (IMS) of intact isolated rat liver mitochondria. Relative to the external medium, IMS pH was 0.4–0.5 lower in the condensed configuration and 0–0.2 lower in the orthodox configuration. The reported bulk pH range was 6.0–8.5. These offsets imply IMS-to-medium proton activity ratios of 2.51–3.16 and 1.00–1.58 respectively. They are ranges across conditions. The abstract leaves the respiratory states and replicate uncertainties unresolved. The R2 reference reports IMS pH 0.009–0.019 **above** the bath at its uncoupled plateaus. Testing that sign and magnitude requires pH in both compartments under comparable uncoupling conditions. The paper supports distinguishing the compartments and supplies no leak-flux or reversal-voltage measurement. [Cortese et al. (1992), abstract](https://pubmed.ncbi.nlm.nih.gov/1610874/) · [Data and scope](checks/data/cortese1992_ims_ph.json) · [MT-1b declaration, erratum 2](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/docs/MITOCHONDRIA_DESIGN.md#L2232)

Four three-compartment FR-4 controls exercised the bounding patch in `resolved_pump_composite@1` with the `rapid_proton_buffer@1` read. The synthetic inside pH was 7.0. We independently set lumen pH to 6.65 or 7.115 and bath pH to 7.10 or 7.60. At both 0 and +15 mV, changing bath pH alone left inward flux identical. All eight clamps agreed with the 70-digit local-endpoint reference within 1.27 × 10⁻¹⁵ fmol/s. At 0 mV with lumen pH 6.65 and bath pH 7.10, Cells returned +5.8373 × 10⁻⁵ fmol/s. Substituting bath pH predicted −9.6921 × 10⁻⁶ fmol/s. In all four worlds the clamp at the step’s voltage reproduced its own flux exactly. Lean proves the change in flux at fixed voltage for any change in free outside concentration and strict increase for an open route. [Control and data conversion](checks/ims_proton_leak.py) · [Exact dependence](CellsProofs/Transport/ProtonLeak.lean)

At `5ef76150`, both the seven-cycle world and a control with general binding on the outside node alone parsed before adding the leak. Adding `proton_constant_field_leak@1` triggered the missing `rapid_binding@1` read at the matrix and at the isolated lumen endpoint respectively. The version-1 result is specific to that read. The [version-2 comparison](#mt1b-buffered-reversal) subsequently exercised buffered endpoints and measured reversal voltages. The evidence run `lean-ims-ph-replacement-20261122` records the eight readouts and both parser decisions in `ims-ph.json`. [Closure admission](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/src/cells/registry/species_registry.py#L1809)

<a id="fr38-replacement-restart"></a>

## 22 November 2026 · RNA inventory at occupant replacement and disk restart

Lean extends the FR-38 step balance to the event in the tagged §9.16 amendment that sends all unfinished residues and attached RNA out with a departing occupant and gives the newcomer empty stages and hold. Under that rule, booking the departing residues preserves the full residue account. The corresponding energy identity includes the incoming and outgoing rows’ standard and mixing energies and the standard energy of the unfinished and held residues. The endpoint balance closes with zero heat assigned to the exchange. For a cumulative counter, summing end minus start over recorded generations and partial intervals recovers the change over the whole run. The proof specializes Mathlib’s finite telescoping sum. Each generation’s endpoint readings must be available to recover its separate total. [Event identities](CellsProofs/Chemistry/TerminalRelease.lean) · [FR-38 §9.16, amendment S](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/docs/TEMPLATED_POLYMERISATION_LAWS.md#L1447) · [Cells lifecycle decision D301](https://github.com/Eidosoma/Cells/blob/deca47345d59eea7a2a291f555435996cc44df8a/docs/DECISIONS.md#L9416)

Two unlabelled `templated_polymerisation@1` worlds exercised disk restart on public Cells `5ef76150`. A checkpoint at 4 s contained attached RNA and eight occupied stages under each machine-return policy. After writing and loading it, all 40 state fields, including their dtypes and bytes, matched the uninterrupted run at 4, 6, 8 and 10 s. These were ordinary runs with a single occupant. Cell replacement, its removal counters, and producer identity across a replacement still need an engine replay when the event is implemented. The same evidence run records the checkpoint comparison in `restart.json`. [Restart control](checks/release_restart.py) · [Cells snapshot format](https://github.com/Eidosoma/Cells/blob/5ef761505f2dbd48c35e36a2caee391e1f7d9394/src/cells/records/io.py#L86)

The later [producer-labelled replacement replay](#fr38-producer-replacement) checks the departing material and producer identity through a checkpoint. An independent numerical reconstruction of the full residue and event-energy accounts remains open.

<a id="fr38-lossless-fate"></a>

## 22 November 2026 · Original missing zero-loss counter for a release fate

This section records the failure on `fc07c545`. The later labelled replay recovered all four fate records. [Public repair and replay](#fr38-marked-fates)

Two compiled R1 worlds split RNA equally between `R` and `R_s`. Each world omitted one degradation route and set the other route’s rate to zero. New synthesis was off. The initial hold supplied both fates. Over ten seconds each fate gained exactly the reported detachment of 1.2776562362330652 × 10⁻¹⁰ fmol in both worlds. All six saved times per world closed the amount balance within 3.44 × 10⁻²⁷ fmol.

When `deg_R` was omitted, the cohort reader recovered both surviving amounts. When `deg_R_s` was omitted, the exporter still wrote the amount and detachment of `R_s` but omitted `int_D_R_s`. The reader refused that fate. The exporter constructs its lossless set from each chain’s primary product, while the reader resolves each physical release fate as a producer. Extending the exporter’s existing local zero-loss rule to eligible release fate rows would supply the evidence the reader requires. This is a host reporting failure. The physical inventories passed in both worlds. The same frozen run records both controls and the refusal in `lossless.json`. The replay command `checks/terminal_release.py --lossless` exits with status 1 while a fate is unreadable. [Exporter](https://github.com/Eidosoma/Cells/blob/fc07c545836b155928aeca3e9ba74528d6e3b66d/validation/gene_regulation/engine_run.py#L266-L274) · [Cohort reader](https://github.com/Eidosoma/Cells/blob/fc07c545836b155928aeca3e9ba74528d6e3b66d/validation/gene_regulation/cohort.py#L274-L306) · [Reproducer](checks/terminal_release.py)

<a id="fr31-pore-rate-heat"></a>

## 22 November 2026 · Pore rates, survival and heat under a tension hold

The replay runs `cells.assembly_lineages@2` in single-lineage and shared-pool population mode with `cells.pore_nucleation@1` and `cells.tension_hold@1` at engine revision `f51a3b07d302`. Lean derives the temperature derivative of the implemented log rate. For one fixed area and tension, the parser’s limit σ ≤ σβ/4 implies T ∂log k/∂T > 5/2. At 300 K the three scaled slopes were 33.7982, 21.5614 and 13.3245, the last at the upper tension. Independent one-sided differences stayed within 10⁻⁷ relative error. Doubling the area gave a rate ratio of 2.0000000000000036. For the two equally weighted founders, the one-second survival probabilities calculated from their rates averaged 0.357733. Survival at their mean area was 0.356163, and the endpoint mixture reproduced 0.357733. This compares probabilities implied by the engine rates, independently of the two sampled fates. [Lean proof](CellsProofs/Chemistry/VesiclePore.lean) · [Compiled runners and controls](checks/vesicle_pore.py)

The opening heat in units of k_BT equals log(k/P), with P the reverse collapse rate. The open-pore free energy cancels on release, including signed reservoir work. With tenfold reference viscosity, the single-vesicle rupture remained at 0.40421941134713335 s and the hold paid 12.23684452696 k_BT in both runs. Opening heat rose and release heat fell by 2.30258509299405 k_BT. The final recorded heat difference was zero. These fixtures have finite pools. The reservoir-work term is proved algebraically. [Event pair and declared viscosity](../docs/VESICLE_PORES_LAWS.md#7-the-event-pair-d287-opening-is-a-pair-no-second-exemption)

The published D298 verdict stands. Its five scored first-rupture rates from the Karal–Yamazaki temperature series passed two-sided. Shibly’s five osmotic rows passed a weaker one-sided test. The six fit rows had χ² = 98.6 on four degrees of freedom. These experiments use complete aspiration as the endpoint. Pore closure after an electrical pulse in free DOPC vesicles and a viscosity fit to thickness fluctuations at 25 °C constrain different quantities. Opening and release heat, and a temperature series of friction at a critical pore, remain unmeasured in these sources. [Registered verdict and premises](../docs/history/DECISIONS_D001_D400.md#d298-the-vesicle-rupture-blind-test-passes-set-1-five-of-five-set-2-five-of-five-one-sided-weak) · [Primary sources and measured quantities](checks/data/dopc_pore_observables.json)

<a id="fr31-pore-endpoint"></a>

### A rounded cutoff changes a founder’s fate

This section records the failure on `f51a3b07`. The same reproducer passed on public main after the clock repair. [Public retest](#fr31-pore-endpoint-repair)

The normal founder draw gives E = 0.3793660256513666 at k = 0.9385151108578917 s⁻¹. A hold beginning at 1 s and ending at 1.4042194113471334 s falls short of the exact crossing by 2.4228776836614065 × 10⁻¹⁷ s using those binary64 inputs. Both runners recorded the founder’s rupture at the cutoff, and both ledgers closed. At the immediately preceding binary64 cutoff both kept the founder alive. At the immediately following cutoff both recorded rupture, as the exact comparison predicts. A separate control with exactly sufficient exposure also ruptures at equality. The cutoff in the failing case was deliberately chosen next to the crossing. Its frequency in ordinary simulations is unknown. [Clock implementation](../src/cells/models/assembly_lineages_v2/pore_clock.py#L69) · [Exact inequality for the recorded inputs](CellsProofs/Chemistry/VesiclePore.lean)

The clock compares the rounded time `start + E/k` to the cutoff. Even `k * (end - start)` rounded to binary64 equals E in the failing case. The operator owner can preserve the inclusive rule by resolving ambiguous comparisons with the exact binary inputs before assigning the fate. Run `checks/vesicle_pore.py` in the Cells CPU environment to reproduce the JSON, including the exact rational exposure deficit at each cutoff. The script exits with status 1 when an observed fate differs from the exact reference. The frozen run `lean-pore-hold-20261122` keeps the source and machine-readable `pore.json`. [Endpoint comparison](checks/vesicle_pore.py)

<a id="fr31-area-bounds"></a>

## 22 November 2026 · FR-31 survival across vesicle sizes

At a common exposure `q` (per-area rupture rate integrated over the hold), a vesicle of fixed area `A` survives with probability `exp(−qA)`. For the initial population, let `m` be the weighted mean area. Lean proves the lower bound `exp(−qm)` by Mathlib’s finite Jensen inequality. At positive exposure the inequality is strict when two positive-weight areas differ. If each area lies between `L` and `U` with `L < U`, the upper bound is

`((U − m) exp(−qL) + (m − L) exp(−qU)) / (U − L)`.

A population at the two endpoints with those weights attains the upper bound. When the range has zero width, the single-area survival is exact. For spherical vesicles, the mean area is 4π times the mean of squared radii. Applying the bound to an experiment requires the initial cohort’s mean area and actual area limits. The bounds concern survival at a common exposure. Comparing fitted rupture rates or estimating an experimental discrepancy would require further data. [Tagged laws sheet, §5](https://github.com/Eidosoma/Cells/blob/c79e8ca4/docs/VESICLE_PORES_LAWS.md#5-the-area-and-the-clock) · [Lean proof](CellsProofs/Chemistry/VesicleArea.lean)

Four synthetic cases used a 60-digit exponential calculation against exact fractions. With equal counts at scaled areas 1 and 3 and exposure ln 2, survival is 5/16 against 1/4 from the mean area, and reaches the upper bound. Counts 1, 2, 1 at areas 1, 2, 3 give 9/32 between the same bounds. Equal areas and a zero-exposure control give equality. The experimental series and scoring rule remain those in D287. [Synthetic inputs and checks](checks/vesicle_area.py) · [Area and lifetime data search](claims/incoming/vesicle-osmosis-evidence.md#independent-fixed-tension-series)

<a id="fr42-release-windows"></a>

## 22 November 2026 · Release windows, chase survival and reuse of a label

For a timestamped release, the left edge of a window counts and the right edge belongs to the next window. Each physical population assigns the same interval survival factor to its older material and to releases at the interval’s start. Lean proves that the contents of a reused label are the sum of the surviving histories. During a chase the original cohort is multiplied by the successive survival factors. Its denominator is the amount alive at window close, and a zero denominator gives an undefined fraction. [Lean proof](CellsProofs/Chemistry/ArrivalWindow.lean) · [Requester’s release and survival definitions](https://github.com/Eidosoma/Cells/blob/57cf9a4e/docs/FEATURE_REQUESTS.md#fr-38--rna-release-from-its-template-into-two-pools-with-different-lifetimes)

In the point-release example, 4 units finish synthesis in the first window and 10 detach in it. Of those 10, 8 survive to close and 6 to the chase sample, giving 6/8. At the end of the second use of the label, 3 old and 1 new unit remain. A separate host comparison has continuous production and uniform loss. Its interval totals give 5 surviving at close and 2.5 one interval later, with 6.25 across the reused label at the last sample. With the same total production, moving all arrivals to the interval’s start gives about 3.466 at close, while moving them arbitrarily close to the end approaches 6.931. The host calculation explicitly spreads production within each saved interval. [Reference calculations and compiled replay](checks/arrival_windows.py) · [Cells host counter reconstruction](https://github.com/Eidosoma/Cells/blob/57cf9a4e/validation/gene_regulation/cohort.py#L123)

The five-step compiled `resolved_pump_composite@1` fixture runs `cells.templated_polymerisation@1` in the `resolved_pump_tissue@3` host. At step starts 0, 2, 4, 6 and 8 s, the selected FR-38 release classes were 1, 2, 1, 2 and 1. Every newly detached molecule entered the selected class in both fates. The initial template hold supplied the releases and new chain completions stayed at zero. The host read the exported release counters. First-window survival from 4 to 6 s was 0.9998075 for the durable fate and 0.9992301 for the short-lived fate. In both, the two reconstructed surviving amounts summed to one integration across the gap within 2 × 10⁻¹⁴ relative tolerance. These are development class rows. The later FR-42 tissue comparison checked physical and energy neutrality on the share-based engine. Following an FR-38 producer across replacement and restart remains open. [Compiled neutral labels](#fr42-neutral-survival) [Compiled operator](https://github.com/Eidosoma/Cells/blob/57cf9a4e/src/cells/operators/templated_polymerisation.py#L1209) · [FR-42 design and acceptance](https://github.com/Eidosoma/Cells/blob/57cf9a4e/docs/NEUTRAL_LABELS_DESIGN.md#6-the-requesters-acceptance-checks-and-how-each-would-be-built)

Bellecourt et al. counted released terminator-length RNA separately from RNA still associated with the template. Their reported wild-type release plateau in reducing conditions was 94 ± 2%. The denominator was all terminator-length RNA at sampling. This supplies an observable for detachment. It gives neither paired single-molecule completion and release times nor the fraction of the released cohort alive later. [Primary study, Figure 5A](https://pmc.ncbi.nlm.nih.gov/articles/PMC6402830/#F5) · [Measurement and denominator](checks/data/bellecourt2019_rna_release.json)

The evidence run `lean-area-windows-20261122` records `area.json` and `windows.json` from the frozen source. Both drivers write their results as JSON.

<a id="gard-v2-range-repair"></a>

## 22 November 2026 · GARD v2 range repair

The corrected range comparison exercises `cells.assembly_lineages@1` with the version 2 pair-consistent catalysis law named explicitly. On the engine containing `228a5ef9`, all nine cases passed. At fission size eight the coefficient 2¹⁰¹⁶ produced one event, finite cache words and a closed ledger. Its exact reference propensity rounds to 196,608. The parser refused 2¹⁰¹⁷ at the strict upper boundary and also refused the former 2¹⁰²² control and the original 2¹⁰²³ overflow witness. The compiled cache preserved the smallest normal tick, 2⁻¹⁰²². The parser refused both 2⁻¹⁰⁷⁴ and the next float above 2⁻¹⁰²², whose lowest set bit is subnormal. Explicit capacities 4,096 and 4,097 both resolved to the value requested. [Range driver](checks/gard_cache.py) · [Engine repair](https://github.com/Eidosoma/Cells/commit/228a5ef9)

On the pre-repair engine the same nine expectations produced six differences, including admission of the two formerly finite high-power cases. The original overflow witness again stopped with zero events and NaN cache words. The within-range cache and reverse-event report on the repaired engine matched the original passing report byte for byte. The original failing range comparison remains pinned to its own driver and engine. [Original failure](#gard-v2-range) · [Within-range checks](#gard-v2-cache)

Lean proves that every nonzero integer multiple of a positive grid tick has magnitude at least that tick. It also proves that the parser’s strict upper bound leaves space below the largest finite binary64 value for any exact intermediate bounded by six times the row maximum. The six-times bound is an assumption of this lemma. The compiled checks cover the named boundary cases. [Range lemmas](CellsProofs/Chemistry/GardRange.lean)

<a id="fr42-cohort-shares"></a>

## 22 November 2026 · FR-42 arrival-time cohorts under a common loss rate

For a well-mixed physical population of size `N`, a cohort of size `n` receives the share `J(N)·n/N` of the population’s loss. The empty population has zero loss. Lean proves that the shares sum to the physical loss and that one shared loss step preserves the pooled total for any number of labels, including an unlabelled remainder. Any readout evaluated solely from the physical totals before and after the step therefore also agrees. Energy and heat must use those pooled inputs for this result to apply. [Lean proof](CellsProofs/Chemistry/ArrivalCohort.lean) · [FR-42 design target](../docs/FEATURE_REQUESTS.md#fr-42--neutral-arrival-time-labels-that-leave-the-dynamics-unchanged)

For quadratic loss, Lean verifies the derivative and initial value of the survivor curve `b / (1 + a·t)` for a cohort starting at `b` in a pool starting at `a`. With two old units and one new unit, the total at time one is 3/4 and the new cohort holds 1/4. The separate two-unit blank ends at 2/3, giving a difference of 1/12. Computing the initial loss separately for the two labels would give 5 against the physical value of 9. This was the design reference for the subsequent compiled FR-42 comparison, including window boundaries, label reuse and integration tolerances. [Compiled replay](#fr42-neutral-survival) [FR-38 erratum B](../docs/TEMPLATED_POLYMERISATION_LAWS.md#913-erratum-b-the-label-rows-are-not-neutral-labels)

<a id="vesicle-birth-returns"></a>

## 22 November 2026 · Reconstructing rupture at birth from the shear records

A single-lineage shear records the pool before its followed daughter empties. A population shear records the pool after all daughters that ruptured at that stop have emptied. Lean reuses the R9 release proof to sum the receipts of the selected daughters at each destination. The finite receipt is bounded by the final count, so subtracting it recovers the earlier pool. Adding the held receipt to the final signed reservoir supply recovers the earlier supply. A daughter sent to the single-lineage sink contributes no receipt. The proof assumes each daughter and source place is listed once and the release flags identify the retained daughters that ruptured. [Lean proof](CellsProofs/Chemistry/VesicleBirth.lean) · [R10 record definition](../validation/assembly_lineages_v2/FORMAT_OL2.md#L570)

Six compiled `cells.assembly_lineages@2` runs on `b99d6315` closed their energy accounts. The reader matched daughter keys, counts, row times, heat and reservoir work in the saved bundles. [Comparison driver](checks/vesicle_birth.py)

| Case | Saved result |
| --- | --- |
| The followed daughter ruptures, with a finite or held tracer pool | The shear row has 20 pool lipids. The end row has 26. The five returned tracers raise the finite pool from 0 to 5 or reduce held supply by 5. |
| Only the unfollowed daughter ruptures | The retained daughter stays in slot 0. The sister leaves with six lipids and six tracers. The finite lipid pool stays at 20 and the finite tracer pool at 0. |
| Two parents split at the same stop, with a finite or held tracer pool | Two distinct daughters occupy slot 2 in succession. Their receipts contain six and five tracers. The final lipid pool of 32 recovers the starting 20 after subtracting both receipts. |
| Two daughters of one three-way split rupture | Each returns six lipids. The two held tracer receipts of five and six reduce supply by 11. The split attributes the two release work terms and the lysis rows book them once. |

The same reader checked both shears in the archived `ol3_shear_probe_run` on `e6571f88`. At 0.01 s no daughter ruptured. At 0.02 s, seven ruptures raised the finite lipid pool from 270 to 2,359 and the solute pool from 0 to 55,631. The held lipid pool kept its count and its signed supply fell by 356. The first individual return contained 293 finite lipids and 7,975 solute molecules. The reader reconciled every intervening split and release row. [Registered probe runner](../validation/assembly_lineages_v2/probes2.py) · [Engine revision](https://github.com/Eidosoma/Cells/commit/e6571f88ead17ef235bd4fb2c1f26f387f7c1967)

Six planted errors were rejected, including swapped keys in the reused slot, a credit for the unfollowed sister, a reversed held-supply sign, doubled release work, and reading either runner’s shear pool at the wrong point. Reordering the lookup entries with the keys intact preserved the result.

**Biological scope.** Deshpande et al. imaged a DOPC-based liposome splitting at a Y-junction. One daughter remained intact while the other ruptured. Figure 3b pairs the two retained daughters’ tracer signals in successful divisions. Figure 4 reports external dye spreading averaged across events. A calibrated measurement of the parent, both daughters and the surrounding liquid in the same asymmetric rupture remains open. [Sibling fates, Fig. 1d](https://ceesdekkerlab.nl/wp-content/uploads/2019/08/Mechanical-division-of-cell-sized-liposomes.pdf#page=2) · [Paired daughter signals, Fig. 3b](https://ceesdekkerlab.nl/wp-content/uploads/2019/08/Mechanical-division-of-cell-sized-liposomes.pdf#page=5) · [External fluorescence, Fig. 4](https://ceesdekkerlab.nl/wp-content/uploads/2019/08/Mechanical-division-of-cell-sized-liposomes.pdf#page=6)

<a id="vesicle-lysis-returns"></a>

## 22 November 2026 · Molecules returned by a terminal rupture

The assembly record gives two states at a rupturing step. The diagnostic event gives the pool after the triggering step. The end row for a single lineage, or the matching lysis row in a population, gives the pool after the vesicle empties. Lean proves that applying the individual returns to the first state increases each finite pool by its total receipt. A held pool keeps its count and its signed reservoir supply decreases by that receipt. Summing receipts over the destinations recovers the entire cargo. [Lean proof](CellsProofs/Chemistry/VesicleRelease.lean) · [R9 record definition](../validation/assembly_lineages_v2/FORMAT_OL2.md#L545)

On engine `87e81f56`, all four compiled `cells.assembly_lineages@2` runs closed their energy accounts and their serialized records reconciled by place name. In both modes, one lipid had already detached into the pool. Four membrane lipids and two lumen lipids returned to that same place, giving **1 + 6 = 7**. Counting the receipt a second time would give 13. The two impermeant tracer molecules increased a finite pool by two. With a held destination they reduced signed supply by two and booked **9.210340371976182 kT** of reservoir work. The other population slot survived. These controls cover event-triggered lysis. [Run and check the four bundles](checks/vesicle_release.py) · [Lineage release](https://github.com/Eidosoma/Cells/blob/87e81f56366b5d06bd2abd45ebd2bb45a70f8b25/src/cells/models/assembly_lineages_v2/runner.py#L492) · [Population release](https://github.com/Eidosoma/Cells/blob/87e81f56366b5d06bd2abd45ebd2bb45a70f8b25/src/cells/models/assembly_lineages_v2/population.py#L700)

<a id="intact-vesicle-deflation"></a>

### Which vesicle measurements agree with the equilibrium volume?

| Preparation and measured quantity | Experimental result | Cells comparison |
| --- | --- | --- |
| Fujiwara and Yanagisawa, five DOPE/DOPC liposomes. Final volume relative to starting volume, 70 to 285 mOsm/L. | About 0.25, from the reported fourfold inverse-volume plateau. Paired measurements on an individual liposome support GFP retention. | **0.2456** with the prepared osmolarities and fixed osmoles, without fitting. Compatible at the reported precision. [Study](https://doi.org/10.1021/sb4001917) · [Tracer and volume, Fig. S3](https://doi.org/10.1021/sb4001917.s001) |
| Wolfisberg et al., one weakly adhered POPC vesicle. Volume relative to the spherical capacity at the measured area. | **0.30** at 58 mOsm/L. All four later measurements lay below the respective predictions. | **0.4393** at that point after calibrating to the first observation. [Figure 2B and inputs](checks/data/wolfisberg2025_vesicle.json) |
| Bhatia et al., one trapped vesicle with an inward tube. Final lumen relative to the measured start, 66 to 72 mM. | At most **0.756** using the central outer contour. Subtracting a straight cylindrical tube gives an estimated **0.705**. | **0.917** assuming retained osmoles. The reported ±1,000 µm³ outer-volume uncertainty spans the roughly 950 µm³ difference. [Geometry and uncertainties](#bhatia-vesicle-deflation) |

The new compiled endpoint replay gave an initial-to-final ratio of **4.071428571428582**. The five-volume plateau and the paired GFP plot have different observations. The reported linear fit in the latter has R² = 0.9987. The error of an individual retention estimate and the retention of smaller osmoles remain open. [Replay inputs and prior result](checks/data/fujiwara2014_vesicle.json) · [Deflation driver](checks/vesicle_events.py) · [Biological evidence and scope](claims/incoming/vesicle-osmosis-evidence.md)

<a id="ol5-event-energy"></a>

## 22 November 2026 · Osmotic energy booked by a single vesicle event

The fixed-area law uses the smaller of the equilibrium osmotic volume and the spherical volume allowed by the membrane. Lean proves that the incremental energy equals the final free energy minus the initial free energy for any two positive counts and footprints. The proof covers both sides of the volume limit, both directions across it and an exactly full vesicle. At a branch switch the correction is proportional to `x − 1 − log x`, where `x` is spherical volume divided by free osmotic volume at the start. This is nonnegative and vanishes at the boundary. Pricing an event and then reversing it sums to zero in exact arithmetic. The empty lumen and the infinite energy of solute without membrane have separate engine checks. [Event proof](CellsProofs/Chemistry/VesicleEvent.lean) · [Underlying energy](CellsProofs/Chemistry/Vesicle.lean) · [Incremental engine formula](https://github.com/Eidosoma/Cells/blob/329e9e395ac117998657a21eb827192d34314107/src/cells/models/assembly_lineages_v2/lumen.py#L193-L242)

On `cells.assembly_lineages@2`, the comparison prices 169 distinct directed state pairs. These include 13 crossings in each direction, the saved transitions of a 96-event public run and 18 four-event cycles. The reference uses 70-digit physical volumes and subtracts the absolute energies before rounding the result. The old compiled calculation had a maximum error of **1.70 × 10⁻¹⁰ kT**. On OL5 candidate `329e9e39` it was **1.07 × 10⁻¹⁴ kT**. The maximum reverse-pair residual and the maximum closed-cycle residual were both **5.33 × 10⁻¹⁵ kT**. The synthetic controls exactly on the branch boundary agreed to the displayed float64 precision. [CPU comparison, energy case](checks/vesicle_events.py) · [Engine fixture](https://github.com/Eidosoma/Cells/blob/329e9e395ac117998657a21eb827192d34314107/tests/unit/test_assembly_lineages_v2_lumen.py#L141-L231)

<a id="ol5-short-draws"></a>

### Ordered draws in a reaction rate

The engine sums at most three logarithms to price draws without replacement. Lean connects the masked sum to Mathlib’s descending factorial for every feasible count, including a zero-arity side and an exactly exhausted side. On 46 feasible inputs through 2²⁰ molecules, both the mass-action and phase-exchange directions were within **3.55 × 10⁻¹⁵** of the logarithm of the exact integer product. Both backends masked all six impossible draws. The previous table-difference calculation had a maximum absolute log error of **1.20 × 10⁻⁹** on the same synthetic inputs. These cases isolate the rate factors. The registered OL5 verdict has its own runner and tolerances. [Rate proof](CellsProofs/Chemistry/AssemblyKinetics.lean) · [Engine log products](https://github.com/Eidosoma/Cells/blob/329e9e395ac117998657a21eb827192d34314107/src/cells/models/assembly_lineages_v2/mass_action.py#L76-L90) · [OL5 decision](https://github.com/Eidosoma/Cells/blob/329e9e395ac117998657a21eb827192d34314107/docs/DECISIONS.md#L8945)

<a id="ol5-six-replays"></a>

### Six existing drivers before and after the OL5 change

All six full drivers exited successfully on both frozen revisions. The earlier checkout was `40c3185e`. Its engine source matches the parent of the numerical change. Candidate `329e9e39` includes the declared probe renewal. Ten previous comparison records across eight claims cite the three changed engine files. The table counts differing scalar output fields across the current driver reports. Each row keeps its earlier comparison and biological evidence.

| Driver | Fields compared | Fields changed | Example of what moved |
| --- | ---: | ---: | --- |
| Assembly kinetics | 73 | 4 | A two-molecule leave rate went from 0.9999999999999997 to 1 per second. Three clock-probe energy residuals changed in the last digits. |
| Confined binding | 18 | 3 | The predicted three-partner occupancy changed from 0.5250000000000004 to 0.5249999999999995 in the bulk-loading comparison. |
| Pool replacement | 72 | 0 | Byte-identical pulse, wash and capacity report. |
| Shared pool | 33 | 2 | Only the two reported closure residuals changed. |
| Vesicle | 149 | 0 | Byte-identical trajectory, measurement and rupture report. |
| Vesicle exchange | 84 | 15 | The largest reported balance residual across the eight edge sets rose from 1.42 × 10⁻¹⁴ to 2.04 × 10⁻¹⁴ kT. |

The frozen run `lean-ol5-event-energy-20261122` contains `six-replays.json` (both statuses per driver), `six-differences.json` (every changed field and its before/after values), `before-events.json` and `candidate-events.json`. The earlier engine exits 1 on the new precision checks and the candidate exits 0. [Rate and energy driver](checks/vesicle_events.py) · [Declared changes](https://github.com/Eidosoma/Cells/blob/329e9e395ac117998657a21eb827192d34314107/src/cells/models/assembly_lineages_v2/exchange.py#L39-L61)

<a id="bhatia-vesicle-deflation"></a>

### What the outer contour measures after osmotic deflation

Bhatia et al. imaged one giant vesicle before and after transfer from 66 to 72 mM. Figure 2 gives about 1,300 µm² and 4,500 µm³ initially. After deflation the outer contour enclosed 3,400.9 ± 1,000 µm³, including bath-origin liquid in an inward tube. The central measurements put the final lumen at **at most 0.756 of the starting volume**, independent of tube shape. A straight cylinder 18 µm long and 4 µm in diameter gives about 226 µm² of membrane and displaces about 226 µm³. Including it gives an estimated final area of 1,330 µm² and a lumen fraction of **0.705**. The tube dimensions have no independent uncertainty estimate. [Figure 2, p. 7363](https://doi.org/10.1039/D0SM00155D) · [Movie S1 identifies the bath](https://www.rsc.org/suppdata/d0/sm/d0sm00155d/d0sm00155d1.pdf#page=2)

Assuming initial osmotic balance, conserved internal solute and fixed membrane area, the compiled comparison predicts **4,125 µm³**, or **0.917** of the measured starting volume. The cylinder estimate is about 950 µm³ lower, within the quoted ±1,000 µm³ on the outer volume alone. Even the starting central measurements give a reduced volume of 1.021 against a spherical maximum of 1. The authors estimate about 25% uncertainty in reconstructed area and 33% in volume. This specimen leaves the quantitative model comparison unresolved. Figure 4 used a separate 92 to 117 mM exchange. Its internal concentration was inferred from volume under a conserved-solute assumption. [Measurements and assumptions](checks/data/bhatia2020_vesicle_deflation.json) · [Figures 2 and 4](https://www.mpikg.mpg.de/th/people/dimova/publications/Bhatia%2020%20SoftMater.pdf#page=5)

<a id="gard-v2-cache"></a>

## 22 November 2026 · GARD v2 preserves the smaller catalyst

For `cells.gard_catalysis_pair_consistent@2`, measure each row sum in units of its lowest set bit. Lean proves that the parser’s 106-bit precision bound puts every legal composition on a grid where the two compensation terms add exactly. The proof covers a signed update, successive updates, founder/daughter folds and recovery of the reverse numerator. It uses the published error-free TwoSum contract and nearest rounding. A finite exponent range and preservation of low words are additional device requirements. The proof allows either choice at a tie and constructs a model satisfying its arithmetic assumptions. [Lean proof](CellsProofs/Chemistry/GardCache.lean) · [Engine arithmetic](https://github.com/Eidosoma/Cells/blob/6b28ec55368011de79dce85e6172b5844b77a287/src/cells/models/assembly_lineages/gard.py#L291-L357) · [TwoSum, Theorem 3.4](https://doi.org/10.1137/030601818)

On the original stress case (diagonal 2⁵⁴, other catalyst 1), the compiled host returned join and reverse factors **2 and 2** and exactly **0 kT** of heat. Version 1’s recorded false refusal remains in its own claim. Across 22 signed updates, each cache matched a fresh fold byte for byte and its two words summed to the rational reference. All adjacent factor pairs matched bit for bit, including the empty-parent boundary. A 106-bit row was admitted and a 107-bit row refused. The 2²⁰ count case exercised the compiled cache directly. At the larger counts a multiplier differed by one float64 spacing from a scalar evaluation that rounds the division separately. [Compiled comparison](checks/gard_cache.py) · [Version 1 record](claims/gard-pair-heat.md)

<a id="gard-v2-range"></a>

### Two exponent limits and an explicit-capacity refusal

| Input | Expected | Compiled Cells result |
| --- | --- | --- |
| Two molecules with coefficient 2¹⁰²², capacity 8 | Finite cache and positive event rate | One event, with a finite cache |
| Same composition with coefficient 2¹⁰²³ | A valid event with finite rates or a domain refusal | Parser admitted a four-bit row. Both cache words became NaN. The run returned `stalled`, zero events and a passing empty heat ledger |
| Single coefficient 2⁻¹⁰⁷⁴ and one molecule | Preserve one tick or refuse the value | NumPy preserved it and the compiled CPU cache returned zero. Both factors round to one at this scale |
| Two types and an explicit molecule capacity equal to fission size | 4,096 and 4,097 are both within the declared 2²⁰ limit | 4,096 parsed. At 4,097 the default type-bucket lookup raised a configuration error despite the explicit capacity |

The independent rational propensity sum in the overflow case rounds to **25,165,824** in the model’s nominal inverse-time units. The half-sized control gives 12,582,912. The row-bit guard measures the width of the significand. This example also needs a bound on its physical exponent. The capacity finding arises earlier, when Python evaluates the default argument to the execution dictionary lookup. Run `checks/gard_cache.py --range` for all three findings. A nonzero exit preserves them in the numerical-failures table. [Precision guard](https://github.com/Eidosoma/Cells/blob/6b28ec55368011de79dce85e6172b5844b77a287/src/cells/models/assembly_lineages/gard.py#L359-L396) · [Execution parser](https://github.com/Eidosoma/Cells/blob/6b28ec55368011de79dce85e6172b5844b77a287/src/cells/models/assembly_lineages/spec.py#L358-L371) · [Reproducer](checks/gard_cache.py)

<a id="polymerisation-balances"></a>

## 22 November 2026 · Free machines, unfinished chains and released products

One machine moves into the first stage at initiation and returns to its pool on the last exit. For any finite set of chains sharing a pool, Lean proves that internal stage transfers cancel. It also proves that the residues added at stage exits equal those still in unfinished chains plus those in released products, relative to the starting ledger. Stage j, counted from zero, carries j times the residues per stage. Both identities hold for arbitrary stage extents, including the SSPRK half-step used by the operator. [Proofs](CellsProofs/Chemistry/Polymerisation.lean) · [Engine update](https://github.com/Eidosoma/Cells/blob/6b28ec55368011de79dce85e6172b5844b77a287/src/cells/operators/templated_polymerisation.py#L862-L889) · [Native balances](https://github.com/Eidosoma/Cells/blob/6b28ec55368011de79dce85e6172b5844b77a287/src/cells/operators/templated_polymerisation.py#L1378-L1387)

Three 30 s CPU worlds on `resolved_pump_composite@1` exercised the two-route A1 model, competing chains and a one-stage chain beside an eight-stage chain. Across 183 saved rows the largest machine residual was **5.80 × 10⁻¹⁹ fmol** and the largest residue residual **3.39 × 10⁻²⁰ fmol of residues**. In the two-gene control, leaving one chain out of the shared machine pool produced a 4.88 × 10⁻⁸ fmol error. The one-stage chain retained zero residues in transit and released 6.55 × 10⁻⁵ fmol of residues. Source and run records for both new comparisons are in `lean-gard-poly-balances-20261122`. [Compiled comparisons](checks/polymerisation_balances.py)

Li et al. measured 31 ± 3%, 51 ± 3% and 65 ± 4% of ribosomes bound to mRNA at the same measured growth rate under carbon, nitrogen and phosphorus limitation respectively (mean ± SEM, three biological replicates). Bound and unbound shares have a common denominator. These data constrain how engagement changes with the preparation. Stanners separately measured label in nascent and completed proteins in hamster cells. The signals crossed at 34, 32, 40 and 32.5 s. A quantitative test of that time course would need the experimental tracer normalization. Neither dataset was used to fit these synthetic worlds. [Li et al., Fig. 1e and Table 1](https://doi.org/10.1038/s41564-018-0199-2) · [Stanners, Fig. 4 and Table II](https://doi.org/10.1016/S0006-3495(68)86487-2) · [Measurement records](checks/data/polymerisation_pool_measurements.json)

<a id="fr33-label-energy"></a>

## 21 November 2026 · FR-33, heat booked when neutral labels mix

Two neutral labels can cross a face in opposite directions while the total tracer stays still. For any finite collection of strictly positive label fractions with common diffusivity, Lean proves that resolving labels adds a nonnegative term to the ideal face power. The term is zero exactly when every label has the same fraction on both sides. The reduction from the Cells neutral face uses its logarithmic quotient or equal-concentration branch for every active row and the parent. An optional check identifies the term with Mathlib’s relative-entropy function. [Proof](CellsProofs/Transport/LabelMixingPower.lean) · [Mathlib equivalence](checks/mixing/KLFun.lean)

The accepted step books heat from applied fluxes and predicted weights. With positive weights this booking is zero exactly when every applied flux is zero. Combining two rows with their summed weights removes a nonnegative square. An independently simulated parent predicts its own weight. We therefore ran both representations through the public two-node world. The table gives cumulative face heat after 1 s at a 10 ms step. Label amounts summed to the parent at both nodes throughout, within 3 × 10⁻¹⁴ fmol. [Accepted-step booking](https://github.com/Eidosoma/Cells/blob/ee0b8106406eb26e57ab1b0c34e16ed6c3f83a2b/src/cells/models/surface_pump_v3.py#L2119-L2134) · [Comparison](checks/label_mixing_power.py)

| Gradients | Parent (pJ) | Separate labels (pJ) |
| --- | ---: | ---: |
| Opposing 90:10 fractions, equal totals | 0 | 1.47315444 |
| Same fractions, twofold total gradient | 0.33000851 | 0.33000851 |
| Different fractions and different totals | 0.11645669 | 0.51387347 |

Across 800 accepted CPU float64 steps the largest difference between a recorded heat increment and its independent reconstruction was 3.68 × 10⁻¹⁶ pJ. In the opposing case a 5 ms step gave 1.47318357 pJ against the analytic continuous free-energy loss of 1.47319327 pJ. D1 users who split one chemical species into separate rows for tracking should keep this change in calculated heat explicit. Its interpretation as measurable heat from a label alone remains open. The frozen numerical record is `lean-label-energy-wall-20261121/label-energy.json`. [Parent and label transport](#fr33-label-diffusion)

<a id="fr28-wall-wash"></a>

## 21 November 2026 · FR-28, bound tracer at a wash and at the next reading

A draw removes a fraction of the free tracer. Applying that fraction to the whole inventory overestimates the sample by the same fraction of the bound stock. Lean proves retention at the event, inventory closure during later exchange, and the sign of the first binding rate after dilution at an initially equilibrated surface. [Proof](CellsProofs/Tissue/WallWash.lean) · [Compiled comparison](checks/wall_wash.py)

The operator candidate `9917e3d9` started with 60 fmol free, 10 on the wall and 30 on the specimen. A half wash collected **30 fmol** and the refill supplied 0.0000005 fmol. All eight site-state fields were byte-identical across the event. The post-wash wall rate was −2.99999995 fmol/s. At the next recorded step, 10 ms later, the wall held **9.97015402 fmol** and the specimen held 29.99100988 fmol. Their releases raised the liquid to 30.03883660 fmol. Node ownership and an inert stand-in yielded identical traces. A concentration-matched refill gave zero wall rate. A whole draw collected 60 fmol and left 40 fmol bound at the instant of exchange. The frozen numerical record is `lean-label-energy-wall-20261121/wall-wash.json`. [Wash and counters](https://github.com/Eidosoma/Cells/blob/9917e3d9567993e1019c8caafa89f8653ee6ea9b/src/cells/operators/wash_schedule.py#L438-L501) · [Candidate well](https://github.com/Eidosoma/Cells/blob/9917e3d9567993e1019c8caafa89f8653ee6ea9b/validation/tissue/wash_schedule_fixtures.py#L56-L81)

Robinson et al. separately counted labelled albumin in removed urine, six water rinses and the final disk. A separate five-hour experiment on the same plastic at pH 5 and 87 mg/L yielded **8.759 µg** in pooled liquid and **22.96 ng/cm²** on the disk (0.22%, four replicates). That pool included the original sample, rinses and pipette tip. These measurements support separate liquid and surface accounting. Testing the simulated release rate requires known rinse times and a way to distinguish desorption from liquid carried over between rinses. [Rinse series, Fig. S3](https://stacks.cdc.gov/view/cdc/50419/cdc_50419_DS2.pdf#page=4) · [Surface data, Table S2](https://stacks.cdc.gov/view/cdc/50419/cdc_50419_DS2.pdf#page=7) · [Liquid data, Table S4](https://stacks.cdc.gov/view/cdc/50419/cdc_50419_DS2.pdf#page=9) · [Measurement record](checks/data/robinson2014_wall_wash.json)

<a id="fr28-main-stand-in"></a>

The existing wall stand-in on main at `587ba787` reproduced every reported half-wash value from the FR-28 candidate. The independent run returned 30 fmol collected, 10 fmol on the wall at exchange, 9.97015402 fmol there 10 ms later and a zero maximum inventory residual. Run `checks/wall_wash.py --stand-in-only` for this case. The separate node-ownership comparison above uses `9917e3d9`. [Main well definition](https://github.com/Eidosoma/Cells/blob/587ba7873ac7c3112c00639687d7d86ee186c6fd/validation/tissue/wash_schedule_fixtures.py#L55-L83)

<a id="fr33-label-diffusion"></a>

## 21 November 2026 · FR-33 D1, diffusion of a label and its complement

For a neutral tracer with a common Fick coefficient, summing the fluxes of any finite set of labels recovers the parent flux. Opposing gradients can move labels even when the parent is stationary. Lean proves this for ideal Fick transport, neutral constant-field permeation and the Cells neutral face when every row and the parent use the logarithmic quotient or have equal end concentrations. The small nonzero-gradient polynomial branch has a numerical check. [Proof](CellsProofs/Transport/LabelDiffusion.lean) · [Compiled comparison](checks/label_diffusion.py)

In the two-node world at `1295a7d7`, total tracer on the right stayed at 1 fmol. Right-hand labelled tracer rose from 0.1 to 0.299998884 fmol at 1 s, against 0.3 analytically. The sum of both labels equalled the parent at both nodes on all 101 rows. On a separate face with valence +1, +10 mV from left to right and opposing 90:10 label fractions, the row sum was 2.72590648 × 10⁻⁵ fmol/s versus 3.74339294 × 10⁻⁵ fmol/s for the parent. Lean gives their ratio exactly as (8/5)/ln(9), about **0.7281913813**. Independent charged faces therefore change the total flux in this case. Gray et al. observed labelled PSD-95 leaving a spine and appearing in two neighboring spines. The measurement supports redistribution and leaves the equal-mobility assumption untested. [Engine face](https://github.com/Eidosoma/Cells/blob/1295a7d794feb508bdf565ca2244aff3380b27d6/src/cells/numerics/surface_transport.py#L280-L301) · [Gray et al., Fig. 4A](https://doi.org/10.1371/journal.pbio.0040370.g004)

<a id="fr37-regional-sampling"></a>

## 21 November 2026 · FR-37, when a dye draw represents the chamber

For two internally well-mixed regions and a nonempty draw, Lean proves that sample and chamber concentrations agree exactly when the two concentrations agree or the same fraction of each region is withdrawn. A larger draw fraction from the richer region enriches the sample. Each region’s final amount plus its collected amount equals its initial amount plus its refill. The local draw volumes are inputs. [Proof](CellsProofs/Tissue/RegionalSampling.lean) · [Compiled comparison](checks/regional_sampling.py) · [Cells example at the tested revision](https://github.com/Eidosoma/Cells/blob/ee0b8106406eb26e57ab1b0c34e16ed6c3f83a2b/validation/sampling/uneven_draw.py)

| Starting excess A / B (fmol) | Draw A / B (pL) | Collected excess (fmol) | Excess left A / B (fmol) | Sample excess (mM) |
| --- | --- | ---: | --- | ---: |
| 8 / 2 | 100 / 0 | 8 | 0 / 2 | 0.080 |
| 5 / 5, initially mixed | 50 / 50 | 5 | 2.5 / 2.5 | 0.050 |
| 8 / 2 | 75 / 25 | 6.5 | 2 / 1.5 | 0.065 |

Each region held 100 pL. All three compiled runs closed the gross local inventory at every recorded time. The refill supplied 10⁻¹⁰ fmol of background dye per draw. The rounded zero in the first row was 8.27 × 10⁻¹⁸ fmol above background. Cells took the regional draw volumes as declared. Johnson et al. measured enrichment independently in a physical flow experiment. Equal outlet flow gave approximately 75% and 25% of stock dye concentration in the two branches, with 50% expected under complete mixing. The experiment measured two flowing outlets. An independent measurement of the dye remaining in each region after a finite draw is still open. [Johnson et al., Fig. 5a and paragraph 33](https://doi.org/10.1029/2005JB004087) · [Measurement record](checks/data/johnson2006_branch_dye.json)

Run the two comparison scripts with the Cells CPU environment and the tested checkout’s `src` and root on `PYTHONPATH`. The sampling script uses the FR-37 example from `ee0b8106`, which has the same engine source as `1295a7d7`. Frozen run directory `lean-label-diffusion-sampling-20261121` contains the JSON results and test logs.

<a id="fr33-regional-tracer"></a>

## 21 November 2026 · Where the original protein label goes after a pulse

The FR-33 tracer splits a node’s outflow according to the cohort’s share across the start and end of each accepted step. Lean starts from the tracer’s linear equations. It proves that the cohort’s change in any fixed region plus its local clearance equals labelled transfer across its boundary. For a closed cell after the pulse ends, **label inside + label in the rest of the cell + clearance since the pulse = label present at the pulse endpoint**. New synthesis can continue under a different label. Each route must record one-way movement. A two-way net flux alone can hide exchange of labels in opposite directions. [Lean proof](CellsProofs/Tissue/RegionalTracer.lean#L47-L108) · [Solver and bookings](https://github.com/Eidosoma/Cells/blob/d48d40dd1ce03c1093a1c27e775cd2e8239ccf34/validation/regions/readouts.py#L534-L548)

On engine `d48d40dd`, the compiled `resolved_pump_composite@1` example on `resolved_pump_tissue@3` exercised compartment ownership, one-way exchange and first-order turnover. Across 501 rows the donor cohort’s largest whole-cell balance residual was **5.20 × 10⁻¹⁸ fmol** for 0.001 fmol initially labelled. The tracer’s donor transfer matched the sampled engine counter at every output. For the cohort made during the pulse, 5.327 × 10⁻⁵ fmol had already cleared by the 0.25 s switch. Using only subsequent clearance closed its balance to **2.71 × 10⁻¹⁹ fmol** across the remaining 251 rows, while the cell continued to synthesize protein. These are accounting residuals against the computed trace. The route split at a mixing node is a time discretization. [Comparison](checks/regional_tracer.py) · [Pulse and chase fixture](https://github.com/Eidosoma/Cells/blob/d48d40dd1ce03c1093a1c27e775cd2e8239ccf34/validation/regions/example.py#L49-L73)

<a id="fr33-matched-donors"></a>

### What distinguishes transfer from degradation

Lean proves that one-way transfer and pure clearance give the same entire donor trace for the same starting amount and rate. For positive time, rate and starting amount, the receiver gain in the transfer arm equals the clearance in the degradation arm. In the compiled control the donors agreed exactly at all 11 outputs. Both started at 0.001 fmol and held 0.000606531 fmol at 0.5 s. [Two-control proof](CellsProofs/Tissue/RegionalTracer.lean#L119-L146) · [Maintained Cells control](../validation/compartment_transfer/README.md)

| Control at 0.5 s | Receiver gain (fmol) | Cumulative loss (fmol) |
| --- | ---: | ---: |
| Internal transfer | 0.000393469 | 0 |
| Local degradation | 0 | 0.000393469 |

<a id="fr33-evidence"></a>

Gray et al. photoactivated PSD-95 in one dendritic spine and observed fluorescence fall there and rise in two neighboring spines. Their green/red ratios measure redistribution in those spines. Uchigashima et al. mapped pre-existing and nascent PSD-95 at 3,239–4,402 synaptic regions per neuron in three neurons after a two-hour interval. Neither observation measures the old label in the source, its full complement and the whole neuron across a 48-hour chase. The protein in the Cells study request is unnamed. PSD-95 provides a comparison for the mechanism, and its imaging data supply no fitted Cells rate. [Gray et al., Fig. 4A](https://doi.org/10.1371/journal.pbio.0040370.g004) · [Uchigashima et al., Fig. 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC12606364/#Fig6) · [Measurement records](checks/data/regional_tracer_measurements.json)

Run `checks/regional_tracer.py` with the Cells CPU environment and the checkout’s `src` and root on `PYTHONPATH`. Run `tests/unit/test_region_readouts.py` and `tests/unit/test_compartment_transfer_example.py` for the ten engine regressions. The frozen run is recorded under `lean-fr33-cohorts-20261121`. [Reproducible comparison](checks/regional_tracer.py) · [Regional regression cases](../tests/unit/test_region_readouts.py) · [Matched-donor control](../tests/unit/test_compartment_transfer_example.py)

<a id="matched-buffer-heat"></a>

## 21 November 2026 · Finite-pool heat when the buffer matches the starting concentration

Let a pool place hold `n` molecules, and let the buffer supply exactly `b = nf` molecules in the withdrawn volume fraction `0 < f < 1`. For every realized withdrawal, the heat booked by FR-35 lies between zero and that outcome’s physical split score. Lean proves this by comparing adjacent binomial masses. When the word sampler’s withdrawal probability equals `f`, averaging gives **0 < E[H] ≤ entropy of the withdrawn count ≤ ln(n+1)** for a nonempty place. Along any growing sequence of exactly matched pools, E[H]/n tends to zero. The sign and the per-outcome comparison also hold after summing over matched places. The mean bound uses independent uniform words and natural logarithms. An independent experimental energy budget for this exchange remains open. [Lean proof](CellsProofs/Chemistry/MatchedBuffer.lean) · [Discrete energy convention and sampler](#fr35-withdrawal-energy) · [Cells design](https://github.com/Eidosoma/Cells/blob/2ae9ce8e5c6b56ecab091b6167d034eb97a5520f/docs/ASSEMBLY_WITHDRAWAL_DESIGN.md#L169-L191)

| Initial count | Buffer at ¼ volume | Mean heat (k_BT) | Mean per initial molecule (k_BT) | ln(n+1)/n |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 0.891032 | 0.222758 | 0.402359 |
| 20 | 5 | 1.628482 | 0.081424 | 0.152226 |
| 100 | 25 | 2.419274 | 0.024193 | 0.046151 |
| 400 | 100 | 3.109805 | 0.007775 | 0.014985 |

At engine `2ae9ce8e`, 575 guarded bookings across seven pools matched an independent 88-digit calculation within 1.13 × 10⁻¹² k_BT per heat. Pool volume scaled with the starting tracer count. Exact integer comparisons covered all 42,875 combinations of a matched buffer and withdrawal for 2–50 starting molecules. A complete three-species population wash booked 4.535007 k_BT of heat against a split score of 5.164075. For a mismatched half wash with four tracers, two withdrawn and none supplied, heat exceeds the split score by ln(3/2) k_BT. [Reproducible comparison](checks/matched_buffer.py) · [Engine booking](https://github.com/Eidosoma/Cells/blob/2ae9ce8e5c6b56ecab091b6167d034eb97a5520f/src/cells/models/assembly_lineages_v2/withdrawal.py#L173-L198)

<a id="d272-wash-clamp-retests"></a>

## 21 November 2026 · D272 wash-counter and composite-clamp retests

Both Lean-lane drivers passed on `0aa7f955` and reproduced their numerical JSON byte for byte on `2ae9ce8e`. Three half washes and three 3/7 washes of a 1 µL well completed through the public runner. Na, K and Cl kept their inventories, and cumulative collection and supply matched exactly at every saved row. At `68ab12e7`, three 3/7 washes left a chloride difference of −2.9802322387695312 × 10⁻⁸ fmol and the host refused the step. [Wash replay](checks/compartment_wash.py) · [Repaired counter update](https://github.com/Eidosoma/Cells/blob/2ae9ce8e5c6b56ecab091b6167d034eb97a5520f/src/cells/operators/wash_schedule.py#L478-L491) · [Earlier failed replay](#main-review-d264-d266)

The public composite clamp reproduced the ordinary Kir current of 0.658534 pA at the patch’s own voltage. At −50 mV, its availability of 0.5 gave 0.296208 pA, compared with 0.592416 pA from the raw schedule. The passing engine regressions also covered an independently routed channel factor and a passive route at its own voltage. Six existing tests passed across the wash, clamp and FR-35 checks. [Composite replay](checks/clamped_channel_current.py) · [Composite clamp inputs](https://github.com/Eidosoma/Cells/blob/2ae9ce8e5c6b56ecab091b6167d034eb97a5520f/src/cells/models/pump_composite.py#L1774-L1815) · [Cells lead’s D272](https://github.com/Eidosoma/Cells/blob/2ae9ce8e5c6b56ecab091b6167d034eb97a5520f/docs/DECISIONS.md#L8707-L8716)

<a id="fr35-withdrawal-energy"></a>

## 21 November 2026 · Energy in a partial pool withdrawal

For any finite ideal pool, any integer split and any fixed buffer at a volume fraction `0 < f < 1`, Lean proves **ΔF = buffer work − pool loss − mixing heat**. The pool loss equals the free energy of the withdrawn sample minus its split score. At each place the score is the negative log binomial probability of the withdrawn count at the physical fraction `f`. The mixing heat has the same formula with the supplied count in place of the withdrawn count, so both are nonnegative in exact arithmetic. The proof uses Mathlib’s normalized binomial distribution and the existing Cells discrete free energy. All energies below are in k_BT. [Lean proof](CellsProofs/Chemistry/PoolWithdrawalEnergy.lean) · [Mathlib binomial mass](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Probability/ProbabilityMassFunction/Binomial.lean#L25-L44)

With zero supplied tracer, each retained tracer contributes `−ln(1−f)` to the booked heat. For `n` tracers sampled with independent uniform midpoint words, the exact mean is `−n(1−q) ln(1−f)`, where `q` is the fraction of words that trigger withdrawal. For grid fractions such as 1/4 and 1/2, `q=f`. At the largest admissible float, `f=1−2⁻⁵³`, one word in 2⁵² retains the tracer. Its recorded split score is 36.73680057 against a sampler score of 36.04365339, a difference of exactly ln 2. For one tracer, weighting both booked outcomes gives 8.1572 × 10⁻¹⁵ k_BT, exactly twice the continuum mean of 4.0786 × 10⁻¹⁵ k_BT in the model. The finite-word qualification affects interpreting the split score and the design’s mean-heat identity. The per-outcome energy equation holds in both cases. [Finite grid](CellsProofs/Chemistry/PoolWithdrawal.lean) · [Energy booking](https://github.com/Eidosoma/Cells/blob/695f8cdd974e130f25b021df8efeabe4cac8a515/src/cells/models/assembly_lineages_v2/withdrawal.py#L163-L188) · [Design’s mean heat](../docs/ASSEMBLY_WITHDRAWAL_DESIGN.md#L164-L175)

On engine `695f8cdd`, an 88-digit calculation independently checked the five receipt fields in three complete `cells.assembly_lineages@2` worlds and the changes in their saved energy, sink, heat and schedule-work columns. The maximum error there was 1.96 × 10⁻¹⁴ k_BT. Across 1,080 combinations of original, withdrawn and supplied counts and eight fractions, the largest balance error was 6.21 × 10⁻¹⁴ k_BT, within the existing 10⁻¹⁰ k_BT tolerance. All booked heats were nonnegative. In 126 cases a positive reference heat of at most 8.89 × 10⁻¹⁶ k_BT rounded to zero. Four supplied raw words checked which side of a midpoint is taken. Substituting the sample energy for the sink in an eight-molecule control broke closure by ln 32 k_BT. Both existing FR-35 energy tests passed. [Independent comparison](checks/pool_withdrawal_energy.py) · [Host energy columns](https://github.com/Eidosoma/Cells/blob/695f8cdd974e130f25b021df8efeabe4cac8a515/src/cells/models/assembly_lineages_v2/population.py#L785-L825)

The biological comparison still needs the parent count, daughter count and measured daughter volume fraction **for the same split**. Fornell reports 180 passive count pairs at a nominal volume fraction. Liu measured bead retention over 20 splits and volume over 50 droplets without a published pairing. Deshpande’s daughter-size and fluorescence panels cover 152 and 151 pairs respectively. Their single-vesicle movie shows both daughters, but saturated dye intensities prevent calibrated molecule counting. The count studies do not measure the withdrawal’s energy budget. [Count evidence](#fr35-withdrawal) · [Fornell Fig. 2](https://doi.org/10.1063/1.4984131) · [Liu Fig. 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC6897560/) · [Deshpande Fig. 3](https://ceesdekkerlab.nl/wp-content/uploads/2019/08/Mechanical-division-of-cell-sized-liposomes.pdf#page=5) · [Deshpande Movie S2](https://pmc-oa-opendata.s3.amazonaws.com/PMC5876618.1/nn7b08411_si_003.avi)

<a id="fr35-withdrawal"></a>

## 21 November 2026 · What a partial withdrawal conserves and samples

For every assignment of molecules to the withdrawn sample, the final count plus the withdrawn count equals the initial count plus the fixed buffer. If the pre-draw capacity check passes, every possible final count fits. Under independent sampling with single-molecule probability `q`, the withdrawn count has mean `nq` and variance `nq(1−q)`. The remaining pool after adding `b` molecules has mean `n(1−q)+b` and the same variance. Lean reduces averaging over independent finite words to the Bernoulli recursion already used for lineage fission. [Withdrawal proofs](CellsProofs/Chemistry/PoolWithdrawal.lean) · [Shared moment theorem](CellsProofs/Chemistry/LineageFission.lean#L112)

Cells uses uniform midpoints on a grid with `M = 2^52` bins and withdraws when `u < f`. If the word indices are equiprobable, `q = ceil(M f − 1/2) / M`. The absolute probability error is at most `2^-53`, with equality possible. Fractions `k/M` are exact. At `f = 2^-53` even word zero stays, so no molecules can be withdrawn from any place. The next larger float admits word zero. This sharpens the design’s bound and qualifies the operator docstring’s exact-distribution wording. Independence of keyed Threefry draws is an assumption of the probability calculation. [Accepted words and bound](CellsProofs/Chemistry/PoolWithdrawal.lean#L28) · [Stream conversion](https://github.com/Eidosoma/Cells/blob/4532479c017977c67449995684657066225501d5/src/cells/models/assembly_lineages/streams.py#L120-L128) · [FR-35 design](../docs/ASSEMBLY_WITHDRAWAL_DESIGN.md#L42-L52)

On engine `4532479c`, three checked `cells.assembly_lineages@2` worlds conserved counts at every finite place and kept the slot counts and keys across each wash. Fractions 1/4, 1/2 and 1/3 were tested on the same 4,000 seed addresses with eight molecules per place. The respective observed means were 1.993, 3.991 and 2.6405, and sample variances were 1.479, 1.997 and 1.738. Their predictions were 2, 4 and 2.667 for the means and 1.5, 2 and 1.778 for the variances. Nine boundary cases exercised production masking and thresholding of supplied raw words. Three existing FR-35 tests passed, including the independent booking reference. [Comparison and replays](checks/pool_withdrawal.py) · [Host withdrawal](https://github.com/Eidosoma/Cells/blob/4532479c017977c67449995684657066225501d5/src/cells/models/assembly_lineages_v2/population.py#L785-L825)

Search and the comparison driver independently recovered all 180 passive-control droplets in Fornell et al. from the vector markers. Assigning the center daughter the nominal volume fraction 1/3 predicts a mean bead fraction of 0.333. The observed mean of the individual fractions was **0.4501**. Pooling beads across droplets gives a different quantity, **2010/4269 = 0.4708**. At fixed parent counts of 7, 9 and 12, the sample variances were **0.95, 2.18 and 4.48 beads²** in groups of 7, 12 and 7 splits. The predictions were **1.56, 2.00 and 2.67 beads²**. Individual daughter volumes were unreported, and fluid motion could bias particle collection. This comparison tests the nominal-volume assumption for 10 µm beads. [Fornell et al., Fig. 2c](https://doi.org/10.1063/1.4984131) · [Vector PDF, p. 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC5446280.1/PMC5446280.1.pdf#page=3) · [Digitized counts](checks/data/pool_withdrawal_measurements.json)

Liu et al. measured passive retention after withdrawing liquid through side channels at 4.5 µL/min. The retained center volume of 12.8 ± 1.1 nL divided by the approximately 47 nL parent at the same flow gives **27.2%** predicted bead retention. They observed **28.2% ± 4.4 percentage points SD** over 20 splits. Volumes used 50 droplets. This geometry supplies a comparison of means. Counts and volumes paired within each split would test whether each particle has the measured liquid withdrawal probability. [Liu et al., Fig. 4b–c](https://doi.org/10.1063/1.5129256) · [Inputs and uncertainty](checks/data/pool_withdrawal_measurements.json)

<a id="nov21-biological-disagreements"></a>

## 21 November 2026 · Biological disagreements for the Cells lead

| Owner and question | Observed and predicted | What the comparison supports |
| --- | --- | --- |
| FR-35 · Does an aliquot sample like its nominal liquid volume? | Passive beads occupied a nominal one-third branch at 45.0% per droplet. A second chip retained 28.2% at a measured volume fraction of about 27.2%. | Measure paired liquid and bead fractions before changing the well-mixed sampling law. [Two assays and extraction](#fr35-withdrawal) |
| Vesicle lysis · Does rupture continue under a held load? | At 8.0 mN/m and 12 °C, the intact DOPC fraction fell from about 0.50 at 92 s to 0.125 at 268 s. A separate held-load cohort had 8/19 survivors at 40 s and 2/19 at 110 s. | A fixed threshold per vesicle cannot generate delayed ruptures at constant tension. FR-31 needs rupture rates across tensions and its OL6 dependency. [Lysis comparison](claims/vesicle-lysis-threshold.md) |
| Proton pumps · Can the yeast vacuolar pump reproduce the pH response of reversal? | Changing lumen pH from 4.1 to 6.0 at fixed cytosolic pH shifted measured ATP-dependent reversal by −13.0 mV. Fixed tight coupling at unchanged fuel drive predicts −112.5 mV. | D268 closed FR-29’s tested return mode. Its reopening measurement is an ATP-dependent difference current at vacuolar pH 3.1–3.5 under the Fig. 3 protocol. [Reversal comparison](claims/atp-cycle.md) · [FR-29 decision](https://github.com/Eidosoma/Cells/blob/90eec2619d4b8b0cf0beebed15bed64a0aff759e/docs/FEATURE_REQUESTS.md#fr-29--an-optional-proton-return-mode-for-atp-driven-proton-pumps) |
| FR-30 · Does the two-gate junction fit both Cx43 decay times? | At −100 mV, the reference single gate gives 50 ms. Cx43 in seven N2a pairs gave 70 ± 5 and 931 ± 54 ms (SEM). | FR-30 has landed for development. Test its kinetics on a held-out homotypic voltage series, with Lin et al. first in the lead’s queue. The mixed amplitude is unmeasured. [Cx43 evidence](claims/junction-gate.md) · [FR-30 amplitudes](claims/junction-series-amplitudes.md) |
| Vesicle volume · Can the membrane expand beyond its calibrated area reserve? | A DOPC dilution gave 2.6 ± 0.1% swelling versus the fitted fixed-area cap of 1.7%. A separate tissue compliance calculation gives 2.57%. | FR-32 already routes the DOPC comparison to the next water-operator landing. The fixed-area claim is marked Disagrees. [Swelling and deflation](claims/osmotic-vesicle-volume.md) |
| Shear fission · Is the lower optical recovery a material loss? | The summed daughter-versus-parent fluorescence slope was 0.87 ± 0.01 against 1 for a conservative split under common linear calibration. | Test optical recovery and bath tracer before assigning physical leakage. This claim is marked Disagrees. [Fission signal](claims/vesicle-shear-fission.md) |
| Membrane currents · Does matching reversal recover the current–voltage curve? | Human red-cell chloride at −59 mV gave −1.17 ± 0.13 versus −1.97 mA/g Hb. Kir4.1 at 15 mM external K gave about −0.59 versus −0.385 pA at matched driving voltage, despite closely matched reversal shifts. | Compare current away from reversal and conductance across concentrations. Both catalog records are marked Mixed. [Constant-field transport](claims/charged-permeation.md) · [Inward rectifier](claims/inward-rectifier.md) |
| Kv1.5 · Which baseline predicts the acidic pulse? | Measured retention at pH 6.8 was 74.5 ± 1.9% (SEM). Voltage alone gives 100%, the measured pH shift on the default gate gives 40.5%, and using both measured midpoints gives 69.5%. | Match the control midpoint and pulse protocol before interpreting the residual. [Kv1.5 pH comparison](claims/kv15-ph-activation.md) |
| Mitochondrial ATP synthase · What explains the intermediate stalls? | The three-proton endpoint shift was 0.745 pH unit versus 0.74 observed. Four intermediate values were 0.068–0.078 pH unit below prediction. | Check free activities and interpolation errors before changing stoichiometry. The measured coupling was 2.9 ± 0.2 H⁺/ATP. [Stall comparison](claims/mitochondrial-stall-heat.md) |

<a id="vesicle-and-translation-evidence"></a>

### 22 November 2026 · Same-temperature rupture rates, retained tracer and translation timing

Karal and Yamazaki's Figure 2a supplies FR-31's missing rupture-rate measurements at three tensions in pure DOPC. In a separate experiment, encapsulated GFP followed inverse volume as liposomes shrank. At engine `f1783c55`, the existing 64-osmole compiled fixture gave an inverse volume ratio of **4.0714**, against about **4** in the experiment. From `lean/` in the Cells CPU environment, reproduce the ratio with `from checks.vesicle import bath_world` and `bath_world(70, 70)[0] / bath_world(70, 285)[0]`. Both runs passed the fixture's closure and reference checks. [Rupture series and uncertainty](checks/data/karal2015_rupture_rates.json) · [Replay inputs and outputs](checks/data/fujiwara2014_vesicle.json) · [Experimental comparisons](claims/incoming/vesicle-osmosis-evidence.md)

Search identified a measured **406 s** from first detectable nascent protein to release in 44 single-ribosome events. A separate runoff histogram in the paper sets a lower bound on the mean longer than the mean implied by its published speed. Translation timing remains unscored pending a reconciled rate and a Cells comparison with the same detection window. [Measurements, bin counts and calculation](claims/incoming/translation-release-evidence.md)

<a id="binding-margin-vertices"></a>

## 21 November 2026 · Finite vertex tests for binding equilibria

For one held ligand, the only normalized weight is 1. For two, write the weights as `(t, 1 − t)`. Each form’s signed ligand count then projects to a line. Between consecutive crossings, the same form stays lowest for each binder and the joint margin is affine. Its minimum is attained at an endpoint or a rational same-binder crossing in the unit interval. Lean proves that checking these finitely many directions is necessary and sufficient for a positive equilibrium, including with signed counts, tied forms and zero binder totals. [Vertex theorems](CellsProofs/Chemistry/BindingVertices.lean) · [Equilibrium condition](claims/binding-equilibrium-feasibility.md) · [Production enumeration](https://github.com/Eidosoma/Cells/blob/e22fc9afc2ca68ea2e6a2950b70f3a423cadc61b/src/cells/laws/reactions/rapid_binding.py#L279-L324)

In any number of held ligands, the simplex corners suffice when **each binder has one form that attains that binder’s lowest count in every held coordinate**. Subtract that form’s contribution from each ligand total. The margin is the weighted sum of those remainders and its minimum is their smallest value. The one- and two-ligand theorem covers S1–S5 and S7, comprising 69 registered states. In the three-ligand S6 chemistry, both binders have zero-count base forms and only nonnegative counts. Its three corners therefore suffice for every set of totals, including all 11 registered S6 states. The production enumeration returned 17 directions for S6. [Common-floor proof](CellsProofs/Chemistry/BindingVertices.lean#L219) · [Registered form counts](https://github.com/Eidosoma/Cells/blob/e22fc9afc2ca68ea2e6a2950b70f3a423cadc61b/validation/core_seams/references/reference_inputs.json)

On engines `e22fc9af` and `b521a11c`, all 80 registered inventories matched their frozen rational minimum and recorded minimizing direction. On all 236 nonempty held-ligand projections, NumPy and compiled JAX CPU returned the rounded exact margin. The driver independently intersects the count lines for two ligands and uses rational plane intersections for three. Its `--emit-lean` option writes 31 fixture checks, binding the listed directions and common-floor hypotheses to the original form counts. Lean checked them all. Ten existing engine tests passed, including the C4 challenges and the caps on enumeration. [Comparison driver and fixture generator](checks/binding_vertices.py) · [Frozen reference values](https://github.com/Eidosoma/Cells/blob/e22fc9afc2ca68ea2e6a2950b70f3a423cadc61b/validation/core_seams/references/designs/core_seams_reference_values.json)

Two controls show why the hypotheses matter. Of the candidate vertices in the two-ligand fixture, only (1/3, 2/3) gives a negative margin, −1/24 mM for 1 mM binder. Omitting it gives +5/8 mM. In a three-ligand fixture that can release any one of three ligands, the minimum is −1/24 mM at (1/3, 1/3, 1/3). The next smallest listed value is +1/8 mM and every corner gives +5/8 mM. Both CPU backends identified both negative margins. General completeness of the three-ligand vertex enumeration with incomparable forms remains open. Float64 sign decisions close to zero retain their earlier failure record. [Omitted-vertex controls](checks/binding_vertices.py#L131) · [Signed-total failures](claims/binding-equilibrium-feasibility.md#numerical-comparison)

<a id="nov21-registered-series-and-withdrawal"></a>

## 21 November 2026 · Two gates in the tissue host and partial pool withdrawal

At engine `4532479c`, FR-30 registers `junction_series_gates@1` for development runs in `resolved_pump_tissue@3`. The existing Lean expansion and amplitude identity apply to the product of the two gates at fixed voltage. Across four gate-kind pairings, five voltages and six times, the largest absolute difference between the compiled kernel and the independent calculation was 2.23 × 10⁻¹⁶ or less. All 11 engine tests passed, including a two-cell ionic run and the bitwise comparison to one gate when the second gate stays open. The measured Cx43 mixed amplitude remains open. [Lean and clamp comparison](claims/junction-series-amplitudes.md) · [Registered host tests](https://github.com/Eidosoma/Cells/blob/4532479c017977c67449995684657066225501d5/tests/unit/test_junction_series_gates.py#L244-L400)

On the same revision, the rapid-binding uniqueness, feasibility and vertex drivers reproduced their earlier reports byte for byte. This includes all five previously recorded float64 misclassifications across three signed-total examples. [Vertex results](#binding-margin-vertices) · [Signed-total cases](#binding-equilibrium-feasibility)

FR-35 registered `cells.pool_withdrawal@1` as an operator in this registry update. The later proof and vector-figure audit recovered all seven observations from parents containing seven beads, including a center count of two. [Withdrawal proof and corrected measurements](#fr35-withdrawal)

<a id="binding-equilibrium-feasibility"></a>

## 21 November 2026 · Which totals admit a binding equilibrium?

A finite binding ensemble with nonnegative binder totals has exactly one positive equilibrium if and only if every normalized nonnegative weighting of the held ligands leaves a positive inventory above the binders’ lowest projected counts. An available solution leaves at least the smallest free concentration in every weighting. Conversely, a positive minimum margin bounds the low-energy states of the binding potential in a finite box. At its minimum every held inventory residual vanishes. Fixed unheld activities enter only in the form weights. When every binder has a zero-count base form, positive held totals guarantee feasibility. Finite vertex enumeration and the fixed Newton iteration budget remain numerical obligations. [Five Lean theorems](CellsProofs/Chemistry/BindingFeasibility.lean) · [Uniqueness](CellsProofs/Chemistry/BindingEquilibrium.lean) · [Engine equations](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/laws/reactions/rapid_binding.py#L12-L39)

The comparison allocates nonnegative concentrations to each present form from the original species registry, conserves every binder total, and uses a linear program to maximize the common free remainder. NumPy and compiled JAX CPU matched its margin on all 236 nonempty held-coordinate projections of the 80 registered S1–S7 states. All 80 empty projections returned positive infinity. The four C4 challenges gave the correct margins and solver verdicts. Fifteen existing engine tests passed. [Comparison and independent allocation](checks/binding_feasibility.py) · [C4 reference states](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/tests/unit/test_rapid_binding_kernel.py#L189-L265)

### Signed proton totals at float64 resolution

For copies of the registry’s `rel1` binder, the two forms hold zero or minus one proton equivalent. The exact margin is the signed H total plus the sum of binder totals. All entries below are in mM. The reference uses exact fractions of the supplied binary64 values. The admissions shown are the actual `free_ligands` verdicts with its residual check and margin enabled. [Reproducer](checks/binding_feasibility.py) · [Margin calculation and strict comparison](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/laws/reactions/rapid_binding.py#L244-L277)

| H total | Binder totals | Exact margin | NumPy margin and verdict | Compiled JAX CPU margin and verdict |
| ---: | --- | ---: | --- | --- |
| −1.7 | 0.5, 0.6, 0.6 | 0 | +2.22 × 10⁻¹⁶, admitted | +2.22 × 10⁻¹⁶, admitted |
| −0.8999999999999999 | 0.3, 0.3, 0.3 | +2⁻⁵⁴ | 0, refused | 0, refused |
| −3.8000000000000003 | 0.3, 0.3, 1.0, 1.1, 1.1 | −2⁻⁵³ | +4.44 × 10⁻¹⁶, admitted | 0, refused |

The residual-only check passed all three examples on both backends. A fixed absolute cutoff would also discard genuinely positive margins. The relevant lead decision is how to resolve the sign when its rounding interval includes zero before admitting signed held totals. The `resolved_pump_tissue@3` parser accepted its ordinary S7 control and rejected zero and −1.7 mM initial H rows. The kernel finding concerns that prospective signed-total domain. The comparison exits with status 1 while the classifications disagree with the exact reference. [Tissue host domain](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/kinds/proton_buffer.py#L83-L88) · [Boundary and parser checks](checks/binding_feasibility.py)

Cortes et al. observed an absorbance plateau near 0.39 at 705 nm as Fe(II) added to 40 µM Par increased from about 20 to 32 µM at pH 7.1. The trace illustrates a finite binding capacity. The authors also used the 1:2 Fe-to-ligand breakpoint to calibrate the ligand stock. Residual free Fe, endpoint errors and replicate counts are unavailable for this panel, so the strict mathematical boundary has no independent experimental test here. [Supporting Fig. S3b](https://s3-eu-west-1.amazonaws.com/pstorage-acs-6854636/8172722/ic7b00372_si_001.pdf#page=14) · [Calibration method](https://s3-eu-west-1.amazonaws.com/pstorage-acs-6854636/8172722/ic7b00372_si_001.pdf#page=4) · [Measurement conditions](checks/data/binding_feasibility_measurements.json)

<a id="binding-equilibrium-unique"></a>

## 21 November 2026 · One binding equilibrium for prescribed totals

At fixed temperature, standard potentials and nonnegative binder totals, the ligand inventories determine at most one positive free concentration vector. The proof follows a line on which several free log concentrations change together. Its derivative is the full response matrix applied to that change. Positive definiteness makes the projected inventory increase strictly along every nonconstant line. The result also covers fixed unheld ligands, signed counts, empty binders and any measured group of forms. Existence of a solution for a proposed set of totals and convergence within a fixed Newton budget are separate questions. [Lean proof](CellsProofs/Chemistry/BindingEquilibrium.lean) · [Engine equations](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/laws/reactions/rapid_binding.py#L100-L142)

On public engine `0310d9f0`, NumPy and compiled JAX CPU gave a positive projected change for all 423 pairs of the 80 S1–S7 reference states, holding each binder inventory fixed across each pair. In 163 pairs, different free ligands moved in opposite directions. An independent partition calculation used the original standard potentials and the symmetrized relative entropy of each binder’s form fractions. Dropping the bound contribution was detectable in all 423 pairs. The public B4 and Newton paths each ran on their registered chemistries and recovered all 423 independently constructed target states per backend. The largest error was 2.99 × 10⁻¹³ in log concentration. Ten existing engine tests passed, including the two-ligand tissue run. [Comparison driver](checks/binding_equilibrium.py) · [Reference inputs](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/validation/core_seams/references/reference_inputs.json)

Fixing selected coordinates gave 284 distinct pairs and 139 identical endpoints. Of the distinct pairs, 283 were separated on both backends. For S4 states 10 and 12 with H fixed, free Mg changed from 0.49999999999999994 to 0.5000000000000001 mM. Both paths returned 5.881688425907021 mM total Mg at both ends. An 80-digit evaluation at the stored log inputs gave a positive projection of 1.79 × 10⁻³¹ mM. The nearest binary64 reference totals differ by one unit in the last place. The comparison retains this tie and the independent error bound for every pair. [Rounded-pair calculation](checks/binding_equilibrium.py)

Cortes et al. prepared the same totals of 30.8 µM Fe(II), 72 µM Tar and 220 µM EGTA at pH 7.2, starting with iron bound to either Tar or EGTA. The measured Fe–Tar complex started near 31 or 0 µM and reached about 22.5 µM in both preparations by 15–20 min, with traces close through 90 min. Uniqueness predicts a zero equilibrium difference without an affinity fit. The figure resolves a difference only to about ±1 µM across the two readings and supplies no endpoint sampling error. The absorbance pools Fe–Tar protonation states. Free iron and individual microscopic forms would require separate measurements. [Cortes et al., Fig. S4a, p. S-15](https://s3-eu-west-1.amazonaws.com/pstorage-acs-6854636/8172722/ic7b00372_si_001.pdf#page=15) · [Measurement conditions](checks/data/binding_equilibrium_measurements.json)

<a id="binding-proton-release-observation"></a>

For the earlier H–Mg response claim, Spicer observed a fall in pH on adding magnesium salt to 2.5 mM ATP. This supports acidification in that preparation. Quantifying proton release at fixed pH would require measured free Mg and proton equivalents. [Spicer, Fig. 2, p. 304](https://doi.org/10.1016/S0021-9258(18)44837-5) · [Conditions and measurement limits](checks/data/binding_equilibrium_measurements.json)

<a id="binding-ligand-response"></a>

## 21 November 2026 · How total ligand responds to free concentration

For `rapid_binding@1`, increasing one free ligand at fixed binder totals and other free concentrations strictly increases that ligand’s total. The derivative with respect to its log concentration is its free concentration plus a sum of variances weighted by binder totals. Counts may be signed, so the result includes forms that release a proton on binding Mg. Every cross-derivative is a corresponding covariance. The full matrix is positive definite, including the engine’s identity on unheld coordinates. The proof imports Mathlib’s results on positive diagonal matrices, weighted matrix products and derivatives. [Lean proof](CellsProofs/Chemistry/BindingResponse.lean) · [Engine residual and response matrix](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/src/cells/laws/reactions/rapid_binding.py#L122-L142)

At engine `68ab12e7`, 303 entries across 80 S1–S7 states were compared with an 80-digit calculation from the original standard potentials. NumPy, compiled JAX CPU and automatic differentiation of the conservation residual agreed within 3.49 × 10⁻¹⁵ of each entry’s uncentered absolute terms (maximum absolute discrepancy 2.45 × 10⁻¹⁴ mM). All 80 matrices were positive definite on each path. All nine S7 states had a negative H–Mg entry and a positive Mg diagonal. The tests also exercised unheld coordinates and empty binders. Removing binder covariance was detected in every system. Nine existing engine tests passed, including central differences of the inverse sensitivity and an H/Mg tissue run with `resolved_pump_tissue@3`. [Comparison driver](checks/binding_response.py) · [Engine sensitivity test](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/tests/unit/test_rapid_binding_kernel.py#L476) · [Two-ligand tissue test](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/tests/unit/test_rapid_binding_world_two_ligands.py#L31)

In a 3 mM ATP solution at pH 7.2 and 37 °C, two points from Ward et al. show Mg-bound ATP rising from about 80.8% to 89.7% as measured free Mg rose from about 130 to 230 µM. Using Zhang et al.’s independently measured apparent affinity, Cells predicts 59.8% to 72.5%. The measurements support the direction. Transferring the affinity between preparations overpredicts the increase by 3.7 percentage points and underpredicts both individual occupancies. The figure gives neither point-specific sampling errors nor total Mg for the two markers. The quantitative total-Mg slope and the H–Mg cross-response remain open experimentally. [Marker readings and conditions](checks/data/ward1998_mgatp_titration.json) · [Ward et al., Fig. 1](https://cds.ismrm.org/ismrm-1998/PDF6/p1693.pdf) · [Zhang et al.](https://doi.org/10.1006/abio.1997.2238)

<a id="main-review-d264-d266"></a>

## 21 November 2026 · Main review of wash counters, pulse timing and exported observations

GitHub main was `68ab12e7`. The three commits since the previous tested engine, `d0104950`, changed the decisions and feature-request documents. All 3,695 files in the two engine snapshots matched byte for byte. The registered inventory still has 49 laws and 29 operators. The new decisions change which observables can be used for scoring. [Published change range](https://github.com/Eidosoma/Cells/compare/d0104950c40b92860a211c9e2555709d0fd61aed...68ab12e7f57552fa551b103df1393a1e095cd001)

| Retest on main | Result and scope |
| --- | --- |
| [Regulated pulse on the composite](checks/regulated_availability.py) | The old replay missed the recorded reporter factor on 28 of 32 coarse steps, by as much as 0.053925. Sampling the analytic ligand at one-quarter and three-quarters of the full step recovered both turnover half-step midpoints. All six pulse worlds passed. Across the three version-2 grids the recorded second-factor error was at most 4.45 × 10⁻¹⁶, the inferred first-factor error was at most 2.29 × 10⁻¹⁴, and cumulative reporter gain agreed within 6.08 × 10⁻¹⁸ fmol. The four-grid ramp retained second-order convergence. The channel gate still uses the ligand at the two outer endpoints. |
| [Compartment wash, D266](checks/compartment_wash.py) | Three half washes completed with identical cumulative supply and collection. Three 3/7 washes of the same 1 µL well kept Na, K and Cl inventories fixed. Chloride collected minus supplied was −2.9802322387695312 × 10⁻⁸ fmol. The normal compiled runner refused the run at its outside-material ledger. The reported counters come from the same production scan before that refusal. The original four tracer schedules and whole-wash resolution controls reproduced their previous results. [Exact ion identity](CellsProofs/Tissue/CompartmentWash.lean) · [Lead decision](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/docs/DECISIONS.md#L8556) |
| [Channel clamp, D265](checks/clamped_channel_current.py) | The tissue host still matched its independent reference within 1.30 × 10⁻²⁶ A. In a separate composite, an operator held Kir availability at 0.5. At −50 mV the raw scheduled control gave 0.592416 pA and the effective control gave 0.296208 pA. Only the effective view reproduced the ordinary observation at its own voltage (0.658534 pA). Main lacks a public composite clamp entry point. Composite clamp scoring stays on hold. [Lead decision](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/docs/DECISIONS.md#L8515) |
| Routed rates and replacement rows, D264 | With empty receptors, 40% occupancy and coupling disabled, cumulative product gave approximately 0, 0.000080 and 0.000200 fmol/s. All three exported rates were 0.000200 fmol/s. At replacement the exported rate was 0.00048009 fmol/s. The departing rate at the row’s substrate was 0.00192035 fmol/s and the incoming rate was 0.00050000 fmol/s. The existing controls for site-sourced rates, channel factors, newcomer occupancy and bound-cargo balance passed. Routed rate exports and the mixed event row remain held. [Decision and reproducer conditions](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/docs/DECISIONS.md#L8489) · [Site replacement fixture](../tests/unit/test_site_replacement_runs.py#L101) |

The finite-binding replay reproduced the previous numerical JSON byte for byte, including all 536 form fractions and the cross-preparation Mg–ATP estimate. GARD version 1 reproduced the two previously recorded passive-ledger refusals. FR-25’s gene-expression readers and FR-33’s regional tracer and region export remain held under D264–D265. The registered regional balance and scheduled-turnover comparisons use the engine inventories and their own cohort calculation. [Binding comparison](checks/binding_ensemble.py) · [GARD counterexample](checks/gard_catalysis.py) · [Regional balance](checks/regional_balance.py) · [Turnover comparison](checks/species_turnover.py)

<a id="binding-form-ensemble"></a>

## 21 November 2026 · Finite binding forms at fixed ligand activities

Physlib’s finite counting ensemble gives each `rapid_binding@1` form probability when its Boltzmann exponent equals the Cells log weight up to a common offset. The shared Cells source proves the change from standard concentration to mM, max-shifted normalization, and how to combine equal-count isomers at any fixed ligand chemical potentials. Equal-energy multiplicity enters once. Seven local theorems compile on Lean 4.19.0. The optional Lean 4.22.0 check uses the same source and the existing Physlib pin. Its two theorems use the standard Lean axioms and Physlib’s positive Boltzmann-constant axiom. [Cells proofs](CellsProofs/Chemistry/BindingEnsemble.lean) · [Physlib comparison](checks/physlib/BindingEnsemble.lean) · [Reproduction](README.md#reusing-a-proof)

On engine `d0104950`, NumPy and JIT-compiled CPU float64 each evaluated 536 present form fractions across 80 manufactured states in S1–S7. The largest absolute difference from the 80-digit partition calculated from the original standard potentials was 7.78 × 10⁻¹⁶ or less. All 52 padded entries were zero on each backend. From the initialized two-ligand `resolved_pump_tissue@3` stage read, all six S3 form concentrations agreed with the existing reference within 8.8% of each form’s numerical tolerance. In a synthetic example with one free state and two equal-weight bound isomers, the occupied fraction was 2/3. Omitting one isomer gave 1/2 and counting the pair twice gave 4/5. The registry refused two separate declarations with identical ligand counts. [Comparison](checks/binding_ensemble.py) · [Registry convention](https://github.com/Eidosoma/Cells/blob/d0104950c40b92860a211c9e2555709d0fd61aed/src/cells/registry/species_registry.py#L399-L405)

For Mg–ATP at pH 7.2 and 37 °C, Zhang et al. measured an apparent Kd of 87.4 ± 4.9 µM (SD, four measurements). Using that value at 230 µM free Mg gives a bound fraction of 0.725 in the two-form Cells projection. Ward et al.’s independent MOPS/KCl preparation gives about 0.897 at that concentration from the endpoint of their Figure 1. The difference is 0.172 in fractional occupancy. The preparations and measurement methods differ. The measurements constrain aggregate Mg-bound ATP and leave the individual H/Mg forms and their multiplicities open. [Zhang et al.](https://doi.org/10.1006/abio.1997.2238) · [Ward et al., Fig. 1](https://cds.ismrm.org/ismrm-1998/PDF6/p1693.pdf) · [Measurement inputs and uncertainty](checks/data/mgatp_binding.json)

<a id="chemistry-imports-nov21"></a>

## 21 November 2026 · Imported chemistry proofs and the closed enzyme fixture

Four optional theorems connecting Cells to crnt-lean, VeriBiota and Pythia passed on Lean 4.19.0 with the three standard axioms. The run took 35 seconds with upstream source and Mathlib cached. In the `resolved_pump_composite@1` enzyme fixture, the imported network matches every directed reaction coefficient. On engine `d0104950`, a 0.0125 s CPU float64 half-step gave residuals of 6.78 × 10⁻²¹ fmol for enzyme and −1.12 × 10⁻²⁰ fmol for substrate, within the 6.94 × 10⁻¹⁸ fmol tolerance. Removing the returned enzyme from the catalytic reaction caused the expected admission refusal. [Imported theorems](checks/chemistry/Reuse.lean) · [Reproduction](checks/chemistry/check.sh) · [Numerical comparison](checks/closed_enzyme.py) · [Chemistry library survey](ENGINE_LAW_VERIFICATION.md#chemistry-imports-for-cells)

<a id="kv15-ph-activation"></a>

## 21 November 2026 · Kv1.5 activation and the current retained at pH 6.8

Trapani and Korn measured wild-type human Kv1.5 in HEK293 cells with 100 mM internal and 10 mM external potassium. At 0 mV, Figure 1F gives peak tail conductances of about 0.915 at pH 7.3 and 0.66 at pH 6.8. Each curve uses its own maximum. If both maxima are equal and the peak openings transfer between protocols, their ratio predicts **72.1%** retained step current. Figure 1B, reserved for evaluation, reports **74.5 ± 1.9%** (SEM, eight cells) in a 75 ms pulse from −80 to 0 mV. The prediction is 2.37 percentage points below the measurement. Reading each marker within ±0.01 gives 70.3–74.0% from the graph. A statistical comparison would also need uncertainty in both curve readings, their covariance and the ratio of absolute maxima. [Original Figure 1B and 1F](https://pmc.ncbi.nlm.nih.gov/articles/PMC1302603/#fig1) · [Measurements, protocols and graph coordinates](checks/data/trapani2003_kv15_ph.json)

The registered Kv1.5 activation midpoint is −6.0 mV. The paper gives −15.3 mV in control and −3.6 mV in acid. Applying the measured +11.7 mV shift to the registered gate gives **40.5%** retained peak current. Supplying both measured midpoints with the registered slope and clocks gives **69.5%**. The voltage-only law run under both pH labels gives 100%. These comparisons keep inactivation kinetics, channel count, permeability and ionic drive fixed. Lean proves how the ratio of fully open currents enters the prediction, and that a right shift of a rising Boltzmann curve of fixed width gives a strictly increasing treated/control activation ratio with voltage. The paper does not give panel-specific slopes. A comparison of absolute maximal conductance and the control activation curve in this preparation would distinguish the remaining explanations. [Lean theorems](CellsProofs/Transport/IonChannels.lean#L298) · [Engine comparison](checks/kv15_ph.py)

<a id="channel-source-replays-nov21"></a>

## 21 November 2026 · Channel and pump comparisons after the availability readout landed

The four drivers below exercise `resolved_pump_tissue@3` on the frozen engine `d0104950`, after FR-34 added the effective-availability record for routed channels. The host test also recovered the held availability times its routed factor. The junction driver covers both the analytic clamp and the published Cx43 polarity comparison. [Tested Cells revision](https://github.com/Eidosoma/Cells/commit/d0104950c40b92860a211c9e2555709d0fd61aed) · [Routed-availability test](https://github.com/Eidosoma/Cells/blob/d0104950c40b92860a211c9e2555709d0fd61aed/tests/unit/test_surface_pump_v3_populations.py#L205) · [Cx43 fit parameters](checks/data/revilla1999_cx43.json) · [Polarity interpretation](#cx43-series-gates)

| Comparison | Result |
| --- | --- |
| [Na⁺/K⁺ channel gates and transfer](checks/ion_channels.py) | Eight gated channels and two leaks at 25 voltages. The maximum error over 72 exponential-stage cases was 2.23 × 10⁻¹⁶ or less, and the tissue transfer error was below 2.38 × 10⁻¹³ fmol. |
| [Chloride channel charge](checks/chloride_channel.py) | Both directions of chloride transfer and the shift in reversal were recovered. The maximum tissue transfer error was below 1.59 × 10⁻¹² fmol. |
| [Electrogenic pump charge](checks/electrogenic_pumps.py) | At five voltages spanning the two pump stalls, the largest cycle-rate error was 3.51 × 10⁻¹⁶ fmol/s or less. The maximum current error was 3.80 × 10⁻²⁶ A or less. |
| [Junction gating and Cx43 polarity](checks/junction_gate.py) | At 45 clamp samples the maximum gate error was 1.12 × 10⁻¹⁶ or less. The tissue tracer transfer error was below 8.68 × 10⁻¹⁸ fmol. The registered single gate gives the same target at ±80 mV. Any symmetric prediction misses at least one of the published polarity fits by 0.05287 in normalized conductance. |

<a id="kv15-channel-density"></a>

## 21 November 2026 · Kv1.5 availability at an intermediate density

In tagged Kv1.5 expressed in HEK293 cells, the conducting fraction read from Figure 8C is about 0.34, 0.23 and 0.18 at 115, 300 and 425 voltage-sensing channels/µm². The two endpoints determine a one-site inhibition curve `A K / (K + density)` with a maximum of 0.507 and a half-saturation density of 234 channels/µm². The middle point was excluded from calibration. The curve predicts 0.222 there. Holding the low-density fraction constant predicts 0.34. The middle fraction is a three-cell moving average from the same figure. The authors give no pointwise errors, and gating count enters the two axes in opposite directions. At comparable densities, two Kv1.4 markers give about 0.64 and 0.73. These measurements leave the mechanism and its transfer to other channels open. [Published figure, p. 766](https://ars.els-cdn.com/content/image/1-s2.0-S0006349522000716-mmc3.pdf#page=12) · [Measurements and reading convention](checks/data/maverick2022_kv_density.json)

The existing composite reproduced 0.222 on a separate reporter through its population-density route, with Hill exponent one, basal zero and the fitted schedule. The parser enforces D218 when the source and target are the same channel population. For Kv1.5 itself, three synthetic patches of 100, 160 and 240 µm² ran through the FR-34 clamp at −120 and +60 mV. After division by channel count, fixed availability gave ratios of one. Supplying the three measured fractions gave ratios of 1, 0.6765 and 0.5294 on NumPy and compiled JAX CPU. Lean proves this cancellation for unequal patch areas given shared gates, permeability, concentrations, voltage and reference density, with a nonzero reference current. The optional grn-lean check gives the affine reciprocal used for the intermediate prediction. [Count-normalized current](CellsProofs/Transport/IonChannels.lean#L266) · [Upstream Hill specialization](checks/hill/Response.lean#L60) · [Comparison driver](checks/channel_density.py) · [D218 self-source rule](https://github.com/Eidosoma/Cells/blob/1b8017d13755bed2ee9be09375c998e364a4ca62/src/cells/operators/species_regulated_availability.py#L598-L607)

<a id="fr34-clamped-current"></a>

## 21 November 2026 · What an instantaneous channel current identifies

For `resolved_pump_tissue@3`, a declared voltage changes the driving force while the saved gate values stay fixed. Summing the outward species fluxes with their signed charges gives the population current. At a fixed area and reference density, abundance is proportional to the number of channels. Lean proves that any measured voltage set containing a nonzero open-channel response identifies the product of abundance and availability when the gates and drive are known. Two preparations with the same product give the same curve. The proof uses Mathlib’s finite-sum theorem. The optional ATOMS Lab check gives amperes for a molar flux times a Faraday conversion. [Current proof](CellsProofs/Transport/IonChannels.lean#L226) · [Dimensional proof](checks/units/FacePower.lean#L31)

On the frozen engine `1b8017d1`, NumPy and compiled JAX CPU evaluated 11 channel populations on two patches at six voltage pairs. The largest current difference from the 70-digit constant-field reference was 1.30 × 10⁻²⁶ A or less on each backend. Halving either the declared abundance or the held availability halved every flux and current exactly in these fixtures. Full block and the padded population gave zero. On the chloride patch the outward-positive current was −17.6623 pA at −120 mV and +6.7983 pA at +40 mV. The existing host test also passed for routed availability at a declared voltage. [Engine readout](https://github.com/Eidosoma/Cells/blob/1b8017d13755bed2ee9be09375c998e364a4ca62/src/cells/models/surface_pump_v3.py#L405-L448) · [Comparison](checks/clamped_channel_current.py) · [Host test](https://github.com/Eidosoma/Cells/blob/1b8017d13755bed2ee9be09375c998e364a4ca62/tests/unit/test_surface_pump_v3_populations.py#L165)

Maverick and Tamkun estimated the conducting fraction independently of simply counting channels at the membrane. In HEK293 cells the mean fractions were 0.96 ± 0.05 for Kv1.4 and 0.26 ± 0.01 for Kv1.5 (SEM). For Kv1.5, the three-cell moving average fell from about 0.34 at 115 to 0.18 at 425 voltage-sensing channels/µm². Holding availability at the low-density value would predict 0.34 at the high-density endpoint. The plotted points come from different cells and carry no pointwise error bars. This is a target for a density-dependent availability model. Absolute current at a specified voltage requires a matched measurement. [Figure 8B–C, p. 766](https://ars.els-cdn.com/content/image/1-s2.0-S0006349522000716-mmc3.pdf#page=12) · [Primary paper](https://doi.org/10.1016/j.bpj.2022.01.021) · [Data and interpretation](checks/data/maverick2022_kv_density.json)

## 21 November 2026 · Reusing public physics proofs

The cleft and the scheduled compartment wash use the same ideal mixing term. The wash proof now reuses the cleft’s Mathlib-based sign bound for each exchanged neutral species and proves zero mixing heat at complete replacement. On Lean 4.19.0 the optional comparison with Mathlib’s `klFun` also proves that the term vanishes exactly at a concentration ratio of one. Adding that import to the default library would have raised its transitive Mathlib source-module count from 1,725 to 2,079. The optional ATOMS Lab check on the same toolchain verifies the units of charge × voltage for electrode work. [Wash heat](claims/compartment-wash.md) · [Relative entropy](checks/mixing/KLFun.lean) · [Electrode units](checks/units/FacePower.lean)

With Physlib v4.22.0, Lean recovered the single gate’s open probability `1 / (1 + exp u)` from the two-state partition function under the identification `u = β E`. Physlib postulates a positive Boltzmann constant in the chosen units. The completed specialization uses that postulate and Lean’s `propext`, `Classical.choice` and `Quot.sound`. The experiment leaves the fitted voltage slope, kinetic rates and Cx43 measurements as separate questions. [Upstream theorem](https://github.com/leanprover-community/physlib/blob/559b0e14bd87896d4ee536a536a8fb65e83b77cc/PhysLean/StatisticalMechanics/CanonicalEnsemble/TwoState.lean#L33-L37) · [Boltzmann constant](https://github.com/leanprover-community/physlib/blob/559b0e14bd87896d4ee536a536a8fb65e83b77cc/PhysLean/StatisticalMechanics/BoltzmannConstant.lean#L22-L30) · [Cells specialization](checks/physlib/JunctionEquilibrium.lean)

Seven existing CPU tests passed on the engine in `8ace24ee`. They cover the 50-digit wash-heat comparisons and whole replacement, the gate’s detailed-balance and open-fraction check, and electrode work for both polarities. [Wash tests](https://github.com/Eidosoma/Cells/blob/8ace24ee34829ee3b6cb7767a5171d76dfacd649/tests/unit/test_wash_schedule.py#L439) · [Gate test](https://github.com/Eidosoma/Cells/blob/8ace24ee34829ee3b6cb7767a5171d76dfacd649/tests/unit/test_junction_series_gates.py#L43) · [Electrode test](https://github.com/Eidosoma/Cells/blob/8ace24ee34829ee3b6cb7767a5171d76dfacd649/tests/unit/test_current_injection.py#L34) · [Reproduction commands](README.md#build)

<a id="nov21-engine-review"></a>

## 21 November 2026 · Five repairs and the new registered mechanisms

The review used clean CPU snapshots of Cells at `d74f519d` and `a6235d7b`. The second includes the midpoint repair. Comparing the cited files of the previous 74 claims with `a69f38ab` flagged 61 of 87 comparison records across 54 claims. Sixty records referenced a changed engine source file. This pass rechecked the reported failures affected by fixes and the newly available mechanisms. Other records retain their tested revisions. The project evidence run is `lean-review-20261121`. Its `base/SNAPSHOT.json`, `midpoint/SNAPSHOT.json`, `source-drift.json`, per-driver results and exit codes identify the inputs and outcomes. [Automatic source comparison](scripts/generate_claims.py)

| Earlier failure | Result on the repaired engine |
| --- | --- |
| Fresh finite pool | Replacement and serial transfer both rejected 33 molecules at a capacity of 32. Both admitted 32 at 32 and 33 at 64 with the reference work. The 856-row pulse and wash retained its tracer inventory with a largest energy discrepancy of 2.85 × 10⁻¹⁴ kBT. [Comparison](checks/pool_replacement.py) |
| Membrane insertion | Both versions completed the original one-patch rollout at ΔC/C = 1.7 × 10¹⁶. Both booked 0.051603097344170144 pJ against the 80-digit calculation rounded to 0.05160309734417014 pJ. The driver's separate image-charge diagnostic calls the shared field helper. This verdict covers booked heat and completion of the one-patch rollout. [Comparison](checks/membrane_insertion.py) |
| Restricted cleft | Both versions completed both orientations of 1 versus 2⁻⁶⁰ mM, with positive first-fill heat. The largest cumulative discrepancy over the four traces was 3.47 × 10⁻¹⁸ pJ. [Comparison](checks/restricted_lumen.py) |
| Empty membrane population | All six prepared NumPy and JAX cases gave exactly zero abundance and K flux. The original retrieval trajectory finished at 4 ms with zero count, abundance and flux at all four checked observations. [Prepared states](checks/population_units.py) · [Retrieval](checks/compartment_trafficking.py) |
| Self-regulated turnover | Before the repair the orders were 1.0062, 1.0031, 1.0016. On `a6235d7b` they were 1.99973, 1.99993, 1.99998 at 8, 16, 32 and 64 steps. The booked gains agreed with an independent midpoint sum within 2.23 × 10⁻¹⁶ fmol. Lean proves the cubic change under midpoint refinement for this Hill ramp. [Driver with `--ramp-only`](checks/regulated_availability.py) · [Proof](CellsProofs/Transport/RegulatedAvailability.lean) |

The GARD pair-heat failure remains on version 1. Its production module is unchanged since the last recorded reproduction. The previous failure and the lead's versioning decision remain linked in the claim. [GARD claim](claims/gard-pair-heat.md)

The source comparison flagged the composite host used by the prepared empty-surface check once more after the midpoint fix. The six cases were repeated on `a6235d7b` and their complete machine-readable result matched the preceding run byte for byte. The run manifest `lean-review-20261121/review.json` lists the arguments, engine revisions, outputs and exit codes for the comparisons, including the first-order run before the repair.

<a id="nov21-features"></a>

### Registered laws, operators and the two-gate junction

- **FR-21 prescribed shell.** Lean proves that equal permeability × prescribed area gives equal entry and exit rates at fixed activities. It also proves that counts outside the declared gate forms leave the factor unchanged. Two existing Cells tests passed, including comparison with the closed-form propensity, variation of wall/site counts, and single-lineage and population run records. [Proof](CellsProofs/Chemistry/PrescribedShell.lean) · [Engine comparisons](../tests/unit/test_assembly_lineages_v2_geometry.py#L538)
- **FR-26 replacement of occupied sites and FR-24 site readouts.** Lean accounts for departing bound ligand and the incoming template occupancy times capacity. In the compiled replacement world the ligand and product balances stayed within 10⁻¹⁵ fmol. Omitting the departing ligand produced the expected deficit. Four targeted operator tests passed for site quantities, the post-replacement read, channel control and midpoint evaluation. [Proof](CellsProofs/Tissue/CellReplacement.lean) · [Replacement comparison](../tests/unit/test_site_replacement_runs.py#L101) · [Site readouts](../tests/unit/test_species_regulated_availability.py)
- **FR-30 Cx43 series gates.** The compiled functions matched the independent four-term conductance expansion, the ion route and a zero-residual tracer route to within 2.23 × 10⁻¹⁶ absolute error across 120 clamp samples and all four gate-kind pairings. At this revision the functions are executable and await host registration. The mixed amplitude still needs a measurement in a single biological trace. [Driver](checks/junction_series_gates.py) · [Amplitude claim](claims/junction-series-amplitudes.md)
- **FR-35 stochastic partial withdrawal.** Decision D261 specifies a separate assembly event with per-place draws. Its design is available. A registry entry and executable event are still pending at the reviewed head. [Withdrawal design](../docs/ASSEMBLY_WITHDRAWAL_DESIGN.md)

<a id="nov21-wash"></a>

### FR-27 finite-compartment wash and experimental dilution

Four Lean theorems cover inventory, positive free amount, whole replacement and repeated dilution toward a fixed buffer. The compiled event with 60 fmol of free tracer retained both site populations and all ions through four test schedules. The largest discrepancy in free amount, collected amount, supplied amount or balance was 7.11 × 10⁻¹⁵ fmol. Whole-wash tissue runs starting with 64 fmol reached 32 fmol and 64 × 2⁻⁵⁰ fmol exactly. The run targeting 64 × 2⁻⁶⁰ fmol refused its first wash in keeping with the documented resolution of the host's amount representation. [Proof](CellsProofs/Tissue/CompartmentWash.lean) · [Driver](checks/compartment_wash.py) · [Engine representation limit](https://github.com/Eidosoma/Cells/blob/d74f519d40b9a9f7488b94b489c6dc4dd865504c/src/cells/operators/wash_schedule.py#L43)

Vloemans et al. measured free fluorescein in successive 10 µL plugs. Their one-step retained fractions were 0.498, 0.193 and 0.093 for expected fractions of 0.50, 0.20 and 0.10. Starting the three 80% exchanges at the measured 1.712 µg/mL gives ideal values of 0.3424, 0.06848 and 0.013696 µg/mL. The printed means were 0.332, 0.067 and 0.020 µg/mL. The last mean is 46% above the ideal value. These data address freely dissolved dye. The study reports graphical SDs, possible wall adsorption and a limited instrument range. Bound-site retention and mixing heat in a biological well remain open. [Figure 4](https://doi.org/10.1039/D4LC00195H) · [Measured values](checks/data/vloemans2024_dilution.json) · [Comparison](checks/compartment_wash.py)

<a id="pool-replacement"></a>

## 20 November 2026 · Tracer and energy at a finite-pool wash

At an isolated `cells.pool_replacement@1` stop, the fresh pool enters, the spent pool leaves and each living assembly retains its contents. Lean proves the per-species inventory, the inventory of a conserved tracer through subsequent exchanges, and the free-energy change when the finite bath and retained assemblies have additive energies. Work and the sink entry can each be signed. [Proofs](CellsProofs/Chemistry/VesiclePopulation.lean#L127) · [Registered operator](../src/cells/models/assembly_lineages_v2/replacement.py#L98)

The CPU `cells.assembly_lineages@2` comparison at engine `a69f38ab` ran two vesicles. The pulse supplied 12 tracer molecules at 1 s. At 2 s the wash removed the six in the bath, keeping six in the vesicles, including three in bound complexes. The first release into the fresh bath occurred at 2.000848 s and the first subsequent uptake at 2.001470 s. Each slot and key matched immediately across both stops, and the tracer inventory closed in integer counts at all 856 saved rows. The reread relations bundle carried all six nonzero material edges at the two stops. Both independent bath energies, their schedule entries and the change in total free energy agreed within 2.85 × 10⁻¹⁴ kBT. [CPU comparison](checks/pool_replacement.py) · [Finite-pool record](../src/cells/models/assembly_lineages_v2/records.py#L511)

Zhao et al. washed trapped giant vesicles with inflow free of fluorescent dextran. After 40 min at 1 µL/min, about ten chamber volumes, exterior signal was approximately 0.1 fluorescence units. Surviving vesicles retained fluorescent contents, and some vesicles were lost. This supports the spatial separation of a wash endpoint. Its duration and the fraction of cargo retained matter when comparing an actual wash with the instantaneous model. Sumi et al. measured redistribution of a fluorescent lipid between donor and acceptor liposomes. With twice as much acceptor material, the signal reached about 48% of total fluorescence at 3.8 min. The Cells fixture uses synthetic tracer kinetics. These experiments give neither its return time nor the identity of the recaptured molecules. [Zhao et al., Fig. S3a–c](https://www.mpikg.mpg.de/th/people/dimova/publications/Zhao%20AdvMat%2021.pdf#page=17) · [Sumi et al., Fig. 7A](https://pmc.ncbi.nlm.nih.gov/articles/PMC5460167/#Fig7) · [Measurements and uncertainty](checks/data/pool_replacement_measurements.json)

<a id="pool-replacement-capacity"></a>

**An accepted fresh pool can have incorrect work.** With `molecule_capacity=32`, a fresh bath containing 33 molecules of one finite species passed admission. Both pool replacement and serial transfer completed, saved all 33 molecules, and passed their internal energy check. Each booked **−53.676961 kBT**. The discrete ideal-mixture energy is **−50.180454 kBT**. Changing only capacity to 64 recovered the reference; 32 molecules at capacity 32 also passed. The accepted bath was below the osmotic limit. [Capacity cases](checks/pool_replacement.py) · [Ideal bath energy](../src/cells/models/assembly_lineages_v2/ideal_mixing.py#L64)

The energy calculation clipped the log-factorial index to 32 while its linear term used 33 molecules. Lean proves that the first count beyond capacity misses exactly **ln(capacity + 1)**, here **3.496508 kBT**. The ledger used the same clipped energy on both sides and could still close. The assembly owner can check each declared fresh count against the execution capacity for both schedule kinds before applying a stop. A count equal to capacity is valid. The owner can also align the operator's published trigger text with the implemented refusal of simultaneous schedules. [Gap theorem](CellsProofs/Chemistry/VesiclePopulation.lean#L153) · [Clipped table lookup](../src/cells/models/assembly_lineages_v2/mass_action.py#L66) · [Published trigger](../src/cells/models/assembly_lineages_v2/replacement.py#L88) · [Schedule admission](../src/cells/models/assembly_lineages_v2/division.py#L165)

<a id="mitochondrial-kinase-supply"></a>

## 20 November 2026 · Adenylate kinase and the held reductant supply

**Adenylate kinase.** One signed extent of 2 ADP ⇌ ATP + AMP preserves adenylates, phosphate groups and base-form charge. Lean proves that the rate evaluated on Mg-free nucleotides equals the rate written on total nucleotides when ATP and ADP each bind one Mg and AMP stays free. For Mg dissociation constants of 0.024 mM (ATP) and 0.347 mM (ADP), the apparent equilibrium constant on totals peaks at **1.5104 at 0.299 mM free Mg**. The proof gives the exact drop from that maximum at any other nonnegative free Mg. The declared buffer match gives 0.4331 at 3.80855 mM. Omitting the Mg prefactor preserves the zero-flux point but slows the test flux by a factor of **159.69** there. [Engine declaration](../src/cells/laws/cycles/adenylate_kinase.py) · [Proof](CellsProofs/Chemistry/MitochondrialReactions.lean#L17) · [Buffer match](../docs/MITOCHONDRIA_LAWS_APPENDIX.md#L416)

Two enzyme assays compare the same total-nucleotide quotient. At pH 7.0 and 38 °C Lawson and Veech reported **0.391 and 1.05** at 0 and 1 mM free Mg. Cells gives **0.3890 and 1.1013** with its 25 °C parameters. Zero Mg is the formula's limit. In purified maize-leaf enzyme at 1.8–1.9 mM free Mg, the reported quotient was **0.76 ± 0.10**, and Cells gives **0.744–0.772**. The assays support the dependence on Mg. Cardiac intermembrane-space calibration and the predicted peak position remain open. [Lawson and Veech](https://pubmed.ncbi.nlm.nih.gov/36398/) · [Kleczkowski and Randall](https://doi.org/10.1093/jxb/42.4.537) · [Values and uncertainty](checks/data/mitochondrial_reaction_measurements.json)

**Held reductant supply.** At stall the free matrix NADH/NAD ratio times free proton concentration equals the held reduced-to-oxidized donor ratio times its reference proton concentration. With the declared donor ratio, this gives **4.5807 at pH 7.1** and **9.1397 at pH 7.4**, at either phosphate concentration tested. Lean also proves that the work supplied by the held pair equals heat plus chemical work delivered to NAD, NADH and H⁺. Reversing the flux changed the sign of supplied work while heat stayed positive. The energy balance closed in both directions to a relative tolerance of 2 × 10⁻¹². [Engine declaration](../src/cells/laws/cycles/held_reductant_supply.py) · [Stall and work proofs](CellsProofs/Chemistry/MitochondrialReactions.lean#L73)

Williamson, Lund and Krebs measured a real donor pair, β-hydroxybutyrate and acetoacetate. At 38 °C the equilibrium quotient including one proton was **(4.94 ± 0.086) × 10⁻⁹ M** (SEM, 25 determinations over pH 6.84–7.16). This supplies evidence for the proton dependence. Its equilibrium constant belongs to that named pair. Cells assigns the standard free energy of its own donor, and its absolute stall ratio and heat remain experimentally open. [Williamson et al., Table 3](https://doi.org/10.1042/bj1030514) · [Recorded assay](checks/data/mitochondrial_reaction_measurements.json)

**Engine replay.** The registered rate evaluator at `a69f38ab` passed 21 kinase cases and 24 supply cases spanning both directions and stall. Maximum absolute flux errors divided by the forward rate were **7.03 × 10⁻¹⁵** and **1.22 × 10⁻¹⁴**, respectively. In a separate two-step CPU `resolved_pump_tissue@3` run, stored ATP, ADP, AMP, NAD and NADH changes matched the signed extents. The held rows stayed fixed and their supply records carried opposite signs. The earlier seven-cycle comparisons now select their seven populations explicitly because the shared fixture defaults to nine. The two-step material check and the NumPy and compiled JAX stall checks passed again on that selection. [Two-reaction driver](checks/mitochondrial_reactions.py) · [Seven-cycle material check](checks/mitochondrial_cycles.py) · [Seven-cycle stall check](checks/mitochondrial_stall.py)

<a id="cx43-series-gates"></a>

## 20 November 2026 · What a Cx43 junction must predict at opposite voltages

The current `junction_voltage_relaxation@1` on `resolved_pump_tissue@3` uses voltage magnitude. At −80 and +80 mV its compiled intrinsic steady conductance was **0.1003927063 at both voltages** with the reference parameters. Its tissue run also gave identical gate values at both polarities after 31.25 ms. Lean proves that a shared prediction must miss at least one of two targets by half their separation. [Engine rates](../src/cells/laws/junctions/junction_voltage_relaxation.py#L41) · [Proof](CellsProofs/Transport/JunctionGate.lean#L103) · [Comparison driver](checks/junction_gate.py)

Revilla, Castro and Barrio measured wild-type rat Cx43 in paired Xenopus oocytes. Their two published Boltzmann fits give **0.487445 at −80 mV** and **0.381711 at +80 mV**, on the same prepulse-normalized scale. Any polarity-symmetric gate therefore misses at least one fitted curve by about **0.05287** at 80 mV, even after refitting its parameters. This bound concerns the rounded central fits. Table 1 gives no parameter uncertainties or covariance for a significance test. Figure 3C reports measured means and SEM. [Table 1 and Fig. 3](https://doi.org/10.1016/S0006-3495(99)76986-9) · [Fit parameters and units](checks/data/revilla1999_cx43.json)

**A separate prediction for FR-30.** Its proposed gate multiplies independent fast and slow factors. At a fixed voltage the product has a plateau and three transient terms. The third decays at the sum of the two rates. Lean proves that the plateau times this third amplitude equals the fast amplitude times the slow amplitude. A common multiplicative normalization preserves the equality. If the two fitted times of 70 and 931 ms from the N2a study are used as gate times, the third time is **65.1 ms**. Distinguishing that from 70 ms requires the waveform and enough precision to resolve the two terms. [Design](../docs/JUNCTION_TWO_RELAXATION_DESIGN.md#L174) · [Amplitude proof](CellsProofs/Transport/JunctionGate.lean#L112) · [N2a clamp, Table 2 and Fig. S2](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0060506)

Search located representative wild-type recordings at multiple voltages in Revilla's Fig. 3A and the time constants and steady conductance across six pairs in Figs. 3B–C. At −100 mV the fast-to-slow amplitude ratio was 3. The published two-component fit leaves the third amplitude open. Their recovery trace in Fig. 1A returns to +20 mV. A separate study of wild-type and tagged Cx43 reported that the state of one gate affects the other, giving a biological reason to test the independence assumption. [Revilla et al., Figs. 1 and 3](https://doi.org/10.1016/S0006-3495(99)76986-9) · [Bukauskas et al. (2001)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1301499/)

The CPU comparison at engine `a69f38ab` covered 45 clamped samples and three tissue cell pairs. Maximum absolute errors against the independent reference were **1.11 × 10⁻¹⁶** in clamped gate fraction and **8.67 × 10⁻¹⁸ fmol** in final tracer transfer. Lean 4.19 checked the three new theorems. Six catalog tests, nine registry tests and 82 repository guard tests passed. The proposed two-gate law awaits implementation and its own numerical comparison. [Reproduce the run](README.md#cpu-comparisons) · [Claim for the registered gate](claims/junction-gate.md)

<a id="claim-source-review"></a>

## 20 November 2026 · Changes to the code cited by the claims

At engine revision `8f9bc050`, the 69 claims cited 76 numerical comparisons. Comparing the named source files and drivers with each comparison's original Git pins found changes in 46 comparisons, referenced by 44 claims. This count includes earlier failures kept for provenance. Against the preceding catalogue checkpoint `973d41a8`, ten claims cited a changed file. Seven shared a change to passive routes or species exchange. The other three cited site occupancy or scheduled turnover. The source check reads the working files and the original Git objects and can also compare against a single review revision. The README gives the command and exit codes. [Source check](README.md#checking-whether-the-engine-code-changed) · [Frozen-run SHA-256 verification](../validation/source_snapshot.py#L155) · [Earlier study of proof and source identity](docs/LEAN_TEST_OPTIMIZATION_STUDY.md)

We reran all nine claims recorded as numerical failures. Four repairs passed their original checks on the engine source at `dd085e36`. The tissue cases exercise `resolved_pump_composite@1` or `resolved_pump_tissue@3`. The shared-pool and transition-state cases exercise `cells.assembly_lineages@2`.

| Repaired comparison | What the replay established |
| --- | --- |
| [Scheduled species turnover](checks/species_turnover.py) | Both extreme production/clearance schedules finished at the reference **2 fmol** and booked **0.9956673078 pJ**. The earlier engine stored 1 fmol and zero work. All 144 scalar cases on each backend passed. |
| [Replacement volume at the water bound](checks/cell_replacement.py#L176) | V2 admitted the first interior input, **0.18763056296676509 pL**, and continued to refuse the exact lower bound. The engine's binding regression also checks the actual stored volume. |
| [Shared-pool vesicle records](checks/shared_pool.py#L137) | The one-event population returned its declared **10⁻²² L** lumen records. Two 96-event osmotic controls conserved one lipid and one solute at every recorded row. |
| [Transition-state catalysis](checks/assembly_kinetics.py#L113) | The opposed-contact case recovered **2.0611536224 s⁻¹** in both directions. The first event occurred at the reference **0.3459699807 s**. All four seeded clocks and 1,925 ordinary reversible edges passed. |

Site occupancy retained the finite-pool error reduction of **8.26** on halving the time step, and continued to refuse the combined 0.600 loss load. On `8f9bc050`, the inward-rectifier control passed all 360 states and the minimum normal potassium reference. The new parser test refused a subnormal potassium reference. The species-exchange driver reproduced its documented resolution limit near depletion. The mixed-ion, neutral permeation, charged permeation, proton leak and conditioned-voltage drivers also passed. These replays use the existing experimental inputs. [Site occupancy](checks/site_occupancy.py) · [Rectifier](checks/inward_rectifier.py) · [Parser test](../tests/unit/test_inward_rectifier_route.py#L135) · [Species exchange](checks/species_exchange.py)

The 46 historical comparisons with changed files use 33 distinct drivers. All 33 were replayed on CPU float64. Thirty passed. GARD, membrane insertion and regulated turnover reproduced the known failures. The strict empty-surface and cleft checks were rerun separately. The engine inputs for the later replays remained identical from `8f9bc050` through `5ed13ff2`. An independent Git tree diff agreed on all 76 original comparison records. The eight repository guards, targeted engine tests and replacement binding regression passed **164 tests** in total. The six catalogue tests also passed. The historical comparison records retain their original revisions and outcomes. [Comparison register](claims.json) · [Replacement binding regression](../tests/unit/test_cell_replacement_v2.py#L357)

<a id="remaining-numerical-findings"></a>

### Five numerical findings on main, 20 November 2026

At `0d32ef8d`, the engine source on main matched `8f9bc050`. The register had 64 checked numerical claims and five failures. Three development branches were also available for independent replay. Each used the Lean lane's comparison code at `7528c6aa`, CPU float64, and clean engine and fixture files at the branch revision below. [Current failure list](COVERAGE.md#failing-numerical-checks)

| Finding | Effect on main | Repair or decision |
| --- | --- | --- |
| Regulated turnover | A run completes at ordinary rates when turnover changes its own regulator. In eight steps the reporter gained 0.58928135 fmol against an exact 0.59453489 fmol. Halving the step roughly halves the error. | The design promises second order for this route. The decision is whether to narrow that promise for this configuration or evaluate the changing regulator at the midpoint and demonstrate second order on the four existing refinements. [Measured errors and proof](#regulated-turnover-routing) · [Design claim](../docs/INVENTORY_COUPLING_DESIGN.md#L690) |
| Empty surface channels | At 4 ms the engine stored zero Kir channels, calculated a tiny potassium flux and refused the observation. | On `empty-surface-zero` at `6b0faf38`, all six prepared empty states had exactly zero abundance and flux. The unmodified 4 ms retrieval run completed with a valid zero-flux observation. [Prepared states](checks/population_units.py) · [Retrieval](checks/compartment_trafficking.py#L145) |
| Restricted-cleft mixing heat | A fill between positive concentrations of 1 and 2⁻⁶⁰ mM produced nonfinite heat and stopped the run. | On `cleft-mixing-ratio` at `28c4e7ff`, both operator versions completed both concentration orientations. The greatest cumulative heat error in these runs was 3.47 × 10⁻¹⁸ pJ. All five ordinary controls passed. [Cleft comparison](checks/restricted_lumen.py#L201) |
| Membrane-insertion heat | Both versions refused a valid one-patch insertion at an extreme capacitance ratio. They computed −0.043037 pJ against +0.051603 pJ. | The operators owner has the accepted repair. The single-patch diagnostic completed when both the heat and the held-node image charge were evaluated without cancellation. The recorded-world bitwise check determines when it can land. [Reproducer, diagnostic and owner's response](#19-november-2026--membrane-insertion-heat) |
| GARD pair-consistent catalysis | Version 1 refused two valid transfers at extreme catalyst ratios. The larger case booked 0.693147 kBT for an exact zero. | An in-place repair changed recorded results and was reverted. On `ol-gard-v2` at `3d31a606`, the separate `@2` law gave equal forward and reverse factors, zero heat and closed ledgers in both stress cases and both controls. On the same branch, `@1` still refused the two stress cases. D255 pauses further GARD work until 21 November and allows passing gates to land. Version 2 needs its own comparison on main after landing. [Version decision](https://github.com/Eidosoma/Cells/blob/3f84b42d1c2cca9308bc48fa6895c2b14c633a4c/docs/DECISIONS.md#L8017) · [Scheduling decision](https://github.com/Eidosoma/Cells/blob/3f84b42d1c2cca9308bc48fa6895c2b14c633a4c/docs/DECISIONS.md#L8251) · [Exact comparison](checks/gard_catalysis.py#L107) |

To reproduce the branch checks, use each branch's engine and tests with `population_units.py --require-empty`, `compartment_trafficking.py --require-trajectory` or `restricted_lumen.py`. For GARD, call `check_reverse_subtraction` with each full law ID and the same four pairs from the driver, (2, 1), (2⁵⁴, 0), (2²¹, 2⁻³²) and (2⁵⁴, 1). The main finding refers to `cells.gard_catalysis_pair_consistent@1`. [GARD inputs](checks/gard_catalysis.py#L145)

<a id="biological-model-review"></a>

## 20 November 2026 · Engine changes suggested by biological measurements

This pass screened 69 catalog claims. Sixty have a biological measurement or literature finding. The three proposals below link a specific simulation output to an experiment that can distinguish the proposed change. The engine checks used revision `6318b7d4`. [Catalog by law category](COVERAGE.md)

**1. Give the yeast vacuolar proton pump an optional proton-return path.** Kettner et al. held cytosolic pH at 7.5 and used the same ATP, ADP and phosphate concentrations. Moving vacuolar pH from 4.1 to 6.0 moved the ATP-dependent current reversal from −25.6 ± 1 mV (four trials) to −38.6 ± 9 mV (three trials), a **−13.0 mV** shift. Errors are SE. Under those conditions the paper gives a **−112.5 mV** shift in the proton equilibrium voltage. Lean proves that the two shifts must coincide for any fixed tightly coupled pump with the same fuel drive, even if its forward kinetic prefactor changes. The production law at 25 °C gave **−112.40 mV** for every supported setting from one to four protons per ATP. The driver checks all eight Table 2 conditions, keeps the three reported bounds as bounds, and brackets both signs at each of 32 model roots. The hydrolysis energies come from the experiment's calculated inputs. [Table 2 and current subtraction](https://doi.org/10.1016/S0006-3495(03)74789-4) · [Stall-shift proof](CellsProofs/Transport/ATPCycle.lean#L71) · [Engine comparison](checks/atp_cycle.py#L152) · [Measurement inputs](checks/data/kettner2003_vacuole.json)

For a yeast V-ATPase variant, the transporter owner can test two modes in the existing cycle kind. One would move protons using ATP. A second would allow protons to return down their gradient, with its activity linked to the pump's energized condition. Each mode would book its own proton movement and free-energy dissipation. An unchanged background leak cancels in the ATP-on minus ATP-free current used by the experiment. Fit the current–voltage curves at two lumen pHs and predict the third under the same subtraction. Independent ATP consumption or proton-flux data would distinguish this proposed shunt from other forms of variable coupling. [Pump stoichiometry](../src/cells/laws/pumps/proton_pump.py#L223) · [Per-mode rates](../src/cells/kinds/transporter.py#L1869)

**2. Let vesicles rupture during a steady tension hold.** The assembly model tests tension at a state change. At constant subthreshold tension it supplies no waiting time to rupture. In a DOPC vesicle cohort, 8 of 19 survived 40 s and 2 of 19 survived 110 s under held aspiration after an osmotic preload. A constant rupture rate fitted only to the first count predicts **1.76 survivors at 110 s**. The two counts share a cohort. Separately, at a fixed 8 mN/m, fitted rupture rates were **0.0073 s⁻¹ at 12 °C** and **0.024 s⁻¹ at 32 °C**. The assembly owner can test an optional rupture event that competes in physical time even when chemical rates are zero, using the existing material-release and energy accounting. A survival curve at an unused tension and temperature would test transfer. The prior float64 threshold repair now passes all eight decisions in the two equivalent area representations. That repair addresses a separate numerical issue. [Hold comparison](checks/vesicle.py#L223) · [Current rupture test](../src/cells/models/assembly_lineages_v2/kernel.py#L340) · [Shibly et al., Fig. 1B](https://doi.org/10.1016/j.bpj.2016.09.043) · [Karal and Yamazaki, Fig. 1](https://doi.org/10.1063/1.4930108)

There is a smaller change for swelling studies. The tissue water operator already has a pressure–volume compliance. An effective modulus fitted to 1.7% DOPC swelling in the first dilution predicted **2.57%** in the second, against **2.6 ± 0.1%** measured. A fixed-area vesicle calibrated to 1.7% maximum swelling stops there. A tissue-world fixture can represent this preparation with the existing compliance. The fitted modulus is specific to this transfer. For an assembly vesicle that also divides or ruptures, a deformable membrane would need a consistent area, tension and stored energy. The fitted tissue modulus alone supplies a volume response. [Compliance comparison](checks/osmometry.py#L44) · [Assembly volume cap](../src/cells/models/assembly_lineages_v2/lumen.py#L120) · [Shibly et al., Fig. 2B](https://doi.org/10.1016/j.bpj.2016.09.043)

**3. Give homotypic Cx43 junctions two relaxation times.** Cells' generic junction gave one **50.0 ms** relaxation at −100 mV. Sahu and Bera measured **70 ± 5 ms and 931 ± 54 ms in the same decay**, with seven N2a cell pairs (SEM). A second study found **0.25 ± 0.04 s and 3.18 ± 0.12 s** at 60 mV in wild-type Cx43 N2a pairs. This supplies a benchmark for the Cx43 variant already in the protein catalog plan. Fit the fast and slow amplitudes and residual conductance to the first preparation, then score the early and late current in the second. For signaling simulations, test tracer transfer separately. Paired recordings and dye loading showed residual electrical coupling while Alexa Fluor transfer was strongly restricted. The decay times alone cannot determine a tracer permeability. [Current clamp](checks/junction_gate.py#L27) · [Existing Cx43 plan](../docs/PROTEIN_CATALOGUE_PLAN.md#L145) · [Sahu and Bera, Table 2](https://doi.org/10.1371/journal.pone.0060506) · [Moreno et al., Fig. 5A and Table 2](https://doi.org/10.1161/hh0402.105667) · [Bukauskas et al., Fig. 7](https://doi.org/10.1085/jgp.119.2.171)

Two other signals would be easy to overfit. The **0.87 ± 0.01** combined daughter fluorescence slope during shear division warrants a tracer-recovery comparison with the bath before assigning a fraction of molecules to leakage. For Kir4.1, the held-out current magnitudes at a common driving voltage miss, while the paper's separate fit to inward slope conductance gives an exponent of **0.51**, close to the model's 0.5. A full current–voltage series at each external potassium concentration can distinguish changes in rectification from changes in channel conductance. [Shear-division measurement](https://doi.org/10.1021/acsnano.7b08411) · [Tada et al., Fig. 4B–D](https://doi.org/10.2170/jjphysiol.48.71)

For cardiac mitochondria, the existing design already allows a bovine eight-subunit rotor to be represented as eight protons per three ATP per full rotation. The yeast reversal experiment gave 2.9 ± 0.2 H⁺/ATP. These results support preparation-specific coupling when an organelle is specified. [Rotor design](../docs/MITOCHONDRIA_DESIGN.md#L654) · [Bovine rotor structure](https://doi.org/10.1073/pnas.1011099107) · [Yeast coupling measurement](https://doi.org/10.1073/pnas.1202799109)

<a id="mitochondrial-stall-heat"></a>

## 20 November 2026 · Mitochondrial stall, reversal and heat

For all seven mitochondrial cycles, Lean proves that an enabled cycle runs forward when its full-turn free energy ΔG is negative, stalls at zero and runs in reverse when ΔG is positive. For positive RT, the engine's instantaneous dissipated power is positive in either direction and zero at stall or when the population is off. The proof reuses the reversible ATP-cycle flux and Mathlib's geometric sum to show why the half-turn exponent of complex III and the quarter-turn exponent of complex IV preserve the full-turn stall. [Direction and affinity shares](CellsProofs/Chemistry/MitochondrialStall.lean#L37) · [Dissipated power](CellsProofs/Chemistry/MitochondrialStall.lean#L89)

At fixed free activities, five cycles stall when the dimensionless N-minus-P voltage equals the chemical part of ΔG/(RT) divided by the signed charge per turnover. The two neutral carriers stall at an activity ratio. Phosphate requires `Pi_P/Pi_N = (H_N/H_P)²` and K⁺/H⁺ exchange requires `K_P/K_N = H_P/H_N`. The following thresholds apply to the 298.15 K matrix/lumen fixture. Its phosphate row is free HPO₄²⁻. [Stall conditions](CellsProofs/Chemistry/MitochondrialStall.lean#L60) · [Fixture](../tests/unit/test_mito_cycle_laws.py#L64)

| Cycle | Independently calculated stall setting |
| --- | ---: |
| Complex I | −186.33 mV, matrix minus lumen |
| Complex III, with phosphate control | −201.35 mV |
| Complex IV | −283.51 mV |
| ATP synthase | −184.50 mV |
| ATP/ADP exchange | 0.00 mV |
| Phosphate uptake | 8.34976 mM free lumen phosphate |
| K⁺/H⁺ exchange | 94.22882 mM free lumen K⁺ |

At engine revision `e4b9588f`, NumPy and compiled CPU JAX each checked seven settings per law at ΔG/(RT) targets of 0, ±2⁻⁴⁰, ±2⁻²⁴ and ±1. The driver clamps the voltage or one free lumen substrate after the binding closure, then calls both the production rate hook and the probe. All 98 backend/setting pairs passed against the independent 50-digit component equations. The largest flux error was 3.91 × 10⁻¹⁴ of the reference forward rate. The largest power error was 6.53 × 10⁻¹⁴ in units of RT times that rate converted to pJ/s. The two paths agreed on the instantaneous heat and the derivative entered in the heat ledger. This comparison covers these clamped states. [Engine comparison](checks/mitochondrial_stall.py#L47) · [Independent equations](../validation/mitochondria/appendix_check.py#L86)

Rounding a physical stall setting left at most 2.85 × 10⁻¹⁴ in ΔG/(RT). With exactly supplied drives of zero and ±2⁻⁶⁰, the production flux kernel returned zero and both expected signs at every population's rate scale. Zero availability stopped every cycle at an otherwise nonzero drive. Shifting the voltage by 100 mV left both neutral carriers' flux and heat unchanged at the tested substrate clamp. The separate registered comparison passed all 534 component rows in eight settings, including both complex III formulations. [Float64 and off controls](checks/mitochondrial_stall.py#L129) · [Registered comparisons](../validation/mitochondria/component_comparison.py#L606)

**Biological evidence is partial.** Petersen et al. measured ATP synthesis and hydrolysis in reconstituted yeast mitochondrial ATP synthase. At 60 mV and an ATP/(ADP·Pi) quotient of 5.79, fitted initial ATP turnover was −0.04 s⁻¹ at ΔpH 1.49 and +0.11 s⁻¹ at 1.68. The interpolated stall was 1.57 ± 0.04 pH units, or 1.53 ± 0.04 after correction for uncoupled hydrolysis. Their overall estimate of 2.9 ± 0.2 H⁺/ATP is consistent with the model's three. The experiment measured ATP turnover. [Petersen et al., Figs. 1–4 and Table S4](https://doi.org/10.1073/pnas.1202799109)

At fixed voltage and catalytic-side pH, the three-proton law predicts a stall shift of one third of the change in log₁₀ of the free ATP/(ADP·Pi) quotient. Treating the assay's concentration quotient as proportional to that free quotient, the model predicts a shift of 0.745 pH units between the lowest and highest loads, against 0.74 observed. Using the corrected stall at 5.79 to set the absolute offset, five of the other nine Table S4 rows fall within the sum of the two reported interpolation limits. Four fall outside, at quotients of 0.718, 1.87 (two measurements) and 3.06. Those limits describe the interpolation only. The experimental stall can constrain the model's load dependence without establishing its absolute voltage or turnover rate. [Lean load-shift identity](CellsProofs/Chemistry/MitochondrialStall.lean#L81) · [All ten measurements](checks/data/mitochondrial_stall.json) · [Comparison](checks/mitochondrial_stall.py#L183)

Nakamura and Matsuoka measured a bulk heat pulse in rat liver mitochondria after oxygen exhaustion and estimated an apparent enthalpy of −29 ± 7 kJ per mole of previously added ADP. They attributed it to hydrolysis of ATP made earlier in the preparation. This integrated measurement leaves the individual cycles' instantaneous dissipated power at a known drive open. [Nakamura and Matsuoka, Figs. 5b and 6](https://doi.org/10.1093/oxfordjournals.jbchem.a132117)

## 20 November 2026 · Mitochondrial cycles, voltage prediction and numerical retests

<a id="mitochondrial-cycle-accounting"></a>

**Seven mitochondrial laws in one membrane.** Lean gives the charge on each side of every registered cycle in the engine's base ionic forms. N is the matrix and P the intermembrane space. Oxidizing or reducing cytochrome c on P changes its charge, so counting only explicit protons would give the wrong electrical current for complexes III and IV. [Stoichiometry and valences](CellsProofs/Chemistry/MitochondrialCycles.lean#L25) · [Engine conventions](../src/cells/laws/cycles/mitochondria_source.py)

| Forward cycle, normalized as declared | Free H⁺ added on P | Net charge added on P (elementary-charge equivalents) |
| --- | ---: | ---: |
| Complex I per NADH | +4 | +4 |
| Complex III per QH₂ | +4 | +2 |
| Complex IV per O₂ | +4 | +8 |
| ATP synthase per matrix ATP | −3 | −3 |
| ATP/ADP exchange per ATP exported | 0 | −1 |
| Phosphate import per HPO₄²⁻ | −2 | 0 |
| K⁺/H⁺ exchange per K⁺ imported | +1 | 0 |

Restoring the quinone and cytochrome c pools fixes turnover of complexes I, III and IV in the ratio **2:2:1**. The chain consumes two NADH and one O₂, removes 22 free protons from N and adds 20 on P. Synthesis and delivery of one ATP, including nucleotide exchange and phosphate import, returns four net charge equivalents. In this seven-path model with a three-proton synthase, balanced carrier pools and zero net charge transfer imply five delivered ATP per O₂. This is a conditional charge balance. Actual fluxes and yields depend on the operating state and other currents. [Respiratory chain](CellsProofs/Chemistry/MitochondrialCycles.lean#L72) · [ATP delivery and charge balance](CellsProofs/Chemistry/MitochondrialCycles.lean#L95)

In two checked 1 ms steps of `resolved_pump_tissue@3`, all seven populations moved. Their compiled stoichiometric columns matched the independent material calculation for each individual cycle. The combined material ledger matched at both observation times. The largest discrepancy in the ten separately checked redox, adenine and phosphate species across both compartments was 8.28 × 10⁻²⁵ fmol. The global charge discrepancy was below 1.0 × 10⁻³³ C. The extents in this transient were unequal. The engine's separate component comparison passed 534 registered reference rows across eight settings of the seven laws, including both complex III formulations. [Checked world and material balances](checks/mitochondrial_cycles.py#L43) · [Registered component references](../validation/mitochondria/component_comparison.py)

In bovine heart preparations, Galkin et al. reported **4.00 ± 0.05 pumped protons per NADH** for complex I after subtracting one proton consumed by quinone reduction. Jones et al. obtained 4.21 ± 0.15, 4.10 ± 0.17 and 4.02 ± 0.19 protons per two electrons from three comparisons on four preparations. These measurements test the complex I count. For ATP synthase, the resolved bovine rotor has eight c-subunits. Tight coupling would give 8/3 protons per matrix ATP and 11/3 proton equivalents per delivered ATP. Cells explicitly fixes three and four respectively in this version. The structure measures the ring count. Testing the combined yield under load would require a flux experiment. [Galkin et al., Fig. 2 and Eq. 3](https://doi.org/10.1016/S0014-5793%2899%2900575-X) · [Jones et al., Table 3](https://doi.org/10.1074/jbc.M116.771899) · [Watt et al., Fig. 1](https://doi.org/10.1073/pnas.1011099107) · [Measurement records](checks/data/mitochondrial_stoichiometry.json)

<a id="conditioned-voltage-bounds"></a>

**What the two kidney-cell voltage readings determine.** At zero total passive current, with external Na + K and external Cl fixed, the exponentiated voltage is an affine function of external K. Two distinct doses determine its two coefficients. At C3 the extrapolation weight is exactly two. Lean proves which two corners of the C1/C2 figure-reading box bound every predicted voltage and its change from the same C1 baseline. It also bounds the signed error against any C3 reading in its assigned interval. The proof bounds the exact expressions. The decimal values below are rounded. [Model reduction](CellsProofs/Transport/ConditionedVoltage.lean#L27) · [C3 bounds](CellsProofs/Transport/ConditionedVoltage.lean#L93)

The frozen protocol predicted **−14.59 mV** against a figure reading near **−18 mV**. With each source reading allowed to vary by ±2 mV, the predicted C3 voltage spans −18.32 to −11.20 mV, the predicted change from C1 spans +18.68 to +29.80 mV, and the signed error spans −2.32 to +8.80 mV. All 81 numerical reading pairs lay inside the bounds. The 12 original 60-digit arithmetic checks agreed within 7.11 × 10⁻¹⁵ mV. The ±2 mV describes figure reading. The biological verdict remains **not assessable** because experiment-level uncertainty and the recording boundary remain unresolved. [Frozen endpoint calculation](../reports/BIO002_CONDITIONED_VOLTAGE.md) · [Bonzanni et al., Fig. 3C](https://doi.org/10.1242/bio.048553) · [Curation closeout](../reports/BIO003_PILOT_CLOSEOUT.md)

We tested the reduction independently on three synthetic Na/K/Cl membranes with rising, flat and falling voltage responses. For each, the currents at 10 and 40 mM external K supplied the fit and 70 mM supplied the third dose. Predicted reversal voltages were −19.188, −5.567 and +4.065 mV, each within 2.05 × 10⁻¹⁴ mV of the independently located engine zero. Checked runs at those voltages carried opposing individual ion currents. Their net magnitude was at most 5.43 × 10⁻¹⁶ of the sum of the individual magnitudes. [Engine and reference comparison](checks/conditioned_voltage.py#L16)

<a id="sodium-anion-capacity-repair"></a>

**Sodium–anion diagnostic repair confirmed.** At capacity 10⁻³⁰² fmol/s, the edge and cycle both gave 7.09691 × 10⁻³⁰⁵ fmol/s and the two reverse readouts gave 2.67423 × 10⁻³⁰⁷ fmol/s. The earlier 100-fold error is gone. All four capacities including zero passed on NumPy and compiled CPU, together with 60 master-equation cases, 18 dose points and the two-step tissue run. [Reproducer](checks/sodium_anion_diagram.py#L227) · [Repaired carrier normalization](../src/cells/kinds/transporter.py#L2385) · [Original failed comparison](#six-numerical-retests)

<a id="vesicle-threshold-hold"></a>

**Vesicle rupture during a steady hold.** Lean proves that a vesicle which survives a threshold check cannot cross the same threshold at a later check while its tension stays at or below its original value. This applies even if each vesicle has its own fixed threshold. Any constant surviving fraction must miss at least one of two readings by half their observed fall. [Threshold proof and error bound](CellsProofs/Chemistry/Vesicle.lean#L178) · [Engine decision](../src/cells/models/assembly_lineages_v2/kernel.py#L340)

At fixed 8.0 mN/m aspiration tension, the intact fraction of pure DOPC vesicles at 12 °C fell from about 0.50 at 92 s to 0.125 at 268 s. At 32 °C it fell from about 0.50 at 33 s to 0.111 at 125 s. A time-independent predicted fraction would miss at least one endpoint by about 19 percentage points at either temperature. The plotted fractions have no pointwise error bars. In a separate osmotically preloaded cohort under a 4.3 mN/m applied hold, 8 of 19 were intact at 40 s and 2 of 19 at 110 s. Six of the eight surviving vesicles ruptured during the next 70 s. These measurements limit a fixed threshold as a model of rupture timing. They leave the numerical area-unit comparison to the engine reproducer. [Karal and Yamazaki, Fig. 1a](https://doi.org/10.1063/1.4930108) · [Shibly et al., Fig. 1B](https://doi.org/10.1016/j.bpj.2016.09.043) · [Times, counts and uncertainties](checks/data/vesicle_rupture_holds.json)

The compiled lysis reproducer still gave opposite material outcomes for two equivalent area units at both close thresholds. Both representations agreed with the reference for thresholds 1% away. The shared-pool reporting failure also persists. The two 96-event osmotic populations conserved inventory, but the one-slot fixed-volume case (10⁻²² L) raised a TypeError while assembling the output. [Lysis cases](checks/vesicle.py#L244) · [Shared-pool reproducer](checks/shared_pool.py) · [Earlier fixed-volume finding](#shared-pool-declared-volume)

The engine comparisons used CPU float64 at `2ae89b5e2cd19fdcd4727eb16a4d33cc20339007`. The three numerical retests cover the earlier failures whose referenced engine files had changed at the start of this pass. Lean 4.19.0 checked the 16 new public theorems with standard axioms. The seven relevant engine and reference test files plus eight repository guards passed 194 tests. The five catalog tests also passed. [Mitochondrial comparison](checks/mitochondrial_cycles.py) · [Voltage comparison](checks/conditioned_voltage.py) · [Vesicle comparison](checks/vesicle.py)

## 20 November 2026 · Cell compartments, membrane trafficking and division

<a id="owned-compartment-inventory"></a>

**Which cell owns the material and voltage.** Lean proves that summing cytosol and owned compartments over all cells counts each compartment once. For a lumen bounded by a single capacitor, its potential relative to its owner is its free charge divided by that capacitance. In a two-cell world, each cytosol and its lumen balanced each species against its own bath to within 4.34 × 10⁻¹⁹ fmol. During retrieval the first lumen reached +29.83 mV relative to its owner. The second cell had no trafficking and its lumen stayed at the owner potential. The largest error against the charge calculation was 1.39 × 10⁻¹⁷ V. [Proofs](CellsProofs/Tissue/MembraneTrafficking.lean#L18) · [Owner and storage map](../src/cells/operators/compartments.py#L605) · [Checked world](checks/compartment_trafficking.py#L22)

Search located a resting lysosomal voltage of **+56 ± 7 mV** (lumen minus cytosol, mean ± SD) in intact HEK293 cells, or −56 mV in the engine's owner-minus-lumen convention. The study pooled 106 lysosome regions over seven experiments and inferred zero voltage from optical calibration. The Cells fixture lacks the native lysosomal transport needed to predict this resting value. [Matamala et al., Fig. 4i](https://doi.org/10.1038/s42003-021-01916-6)

<a id="membrane-retrieval-recycling"></a>

**Membrane area returns before all its cargo does.** A transfer of area carries the source's specific capacitance. For a population with enrichment `e`, the source retains its starting count times the remaining area fraction raised to `e`. Lean proves the composition of successive withdrawals and the stock left inside after a round trip with uniform mixing. In the checked world, 30% of the plasma area went to a pool seeded with 25% of that area, then exactly the retrieved area came back. **444.72 of the initial 3,261.27 Kir units stayed inside** (13.64%). The pool started with twice the plasma's capacitance per area, so the plasma gained 2.224 pF over the cycle. The largest error in the checked population comparisons was 3.42 × 10⁻¹³ units. [Round-trip identity](CellsProofs/Tissue/MembraneTrafficking.lean#L68) · [Engine transfer](../src/cells/operators/membrane_trafficking.py#L627) · [Two-population comparison](checks/compartment_trafficking.py#L22)

In resting cultured hippocampal neurons, Ojima et al. found 90.4 ± 0.6% of labelled AMPA receptors at the surface and 10.3 ± 1.7% inside. A separate 15-minute chase found resurfacing equal to 12.5 ± 2.8% of the reference **surface** signal (each mean ± SEM, three biological replicates). The chase lacks an ending intracellular stock. At the calyx of Held, 60 s after stimulation the excess capacitance fell to 0.33 ± 0.06 of its peak and the synaptotagmin-2 signal to 0.47 ± 0.07 of its own peak (SEM). These measurements distinguish net membrane retrieval from cargo recovery. The fluorescence also depends on vesicle re-acidification. Neither assay determines the Cells enrichment parameter. [Ojima et al., Fig. 5c–e](https://doi.org/10.1038/s41467-021-21082-x) · [Okamoto et al., Fig. 1C–E](https://doi.org/10.7554/eLife.14643) · [Measurement records](checks/data/trafficking_division_measurements.json)

<a id="trafficking-empty-surface"></a>

**Engine finding for the membrane-state owner.** Scheduled retrieval can reach the zero-count readout previously seen in prepared states. Starting from exactly 3,072 Kir units, this stress case removed 30% of patch area over four 1 ms steps with a declared enrichment of 1,024. At 4 ms the retention formula predicts about 7.38 × 10⁻¹⁵⁶ units. The compiled step accepted the state with a stored count of zero. The two-term abundance readout gave **−2.22045 × 10⁻¹⁶** and a potassium flux of **−5.58157 × 10⁻¹⁹ fmol/s**. The host readout was invalid and the unmodified runner refused the observation. The same schedule at enrichment 1 finished. A process-local diagnostic returning exactly zero abundance for empty active populations also let the high-enrichment run finish. This establishes a rounding-induced refusal for this trajectory. Physiological relevance of that enrichment remains open. [Original controlled states](#empty-surface-flow) · [Count and abundance](../src/cells/operators/membrane_state.py#L151) · [Observation check](../src/cells/models/surface_pump_v3.py#L2870) · [Reproducer and diagnostic control](checks/compartment_trafficking.py#L145)

<a id="isopotential-division"></a>

**Charge and work at division.** If a daughter receives a different share of membrane area and cytosol volume, the patch charges determine how much extra charge its carriers must take. The Lean identities preserve each species and each patch voltage and give nonnegative ideal unmixing work for positive daughter amounts. In a checked run the first daughter took 75% of the volume and 60% of the membrane. At the division event, the K and counterion offsets were +0.001008 and −0.001008 fmol. The daughter species sums matched the parent exactly in float64 and the largest voltage discrepancy was 1.39 × 10⁻¹⁷ V. The engine booked 1.37419902277 × 10⁻⁶ pJ of work, within 1.69 × 10⁻¹⁷ pJ of a separate 65-digit calculation. [Division proofs](CellsProofs/Tissue/DivisionBridge.lean#L12) · [Implemented event](../src/cells/operators/partition.py#L879) · [Event from the solver's pre-division state](checks/division_bridge.py#L44)

Eleven imaged mouse epidermal divisions give mean parent volume 770 µm³ and mean combined daughter volume 677 µm³ in the **next image 12 h later**. The pairs constrain volume change across that interval. An instantaneous split, carrier allocation and daughter voltage require other measurements. [Xie and Skotheim, Fig. S2L](https://doi.org/10.1016/j.cub.2019.12.062) · [Paired measurements](checks/data/cell_replacement_measurements.json)

<a id="daughter-bridge-closure"></a>

**Bridge aperture and transport after division.** Lean proves that successive closure intervals compose. Linear closure reaches zero at the declared deadline. Exponential closure remains positive for any finite time from a positive initial aperture. The fraction of open aperture scales each species' permeability–area product to `2 a D`. Both laws ran for eight steps through the checked division. At the 3 ms closure time, the linear bridge carried zero flux and the exponential bridge retained 36.79% of its initial aperture. Each measured species flux matched the predicted fraction of its fully open, same-state flux within 5.09 × 10⁻²¹ fmol/s. [Closure proofs](CellsProofs/Tissue/DivisionBridge.lean#L52) · [Engine aperture](../src/cells/operators/bridge_closure.py#L246) · [Flux comparison](checks/division_bridge.py#L99)

Fitting only the first two points of one zebrafish microtubule-stalk trace gives the following diameter predictions at later times. Both constant-rate models miss the measured plateau. Stalk diameter is a proxy for membrane aperture. The plotted bridge has no pointwise error bars, and membrane continuity can outlast the visible stalk. A separate C. elegans assay found that normalized 10 kDa dextran exchange between daughters fell from about 0.0108/s at 30 s after furrow ingression to a value consistent with zero at 260 s. The tracer measures connectivity and leaves ionic conductance open. [Adar-Levor et al., Fig. 1D–E](https://doi.org/10.1073/pnas.2021210118) · [Green et al., Fig. 4D–E](https://doi.org/10.1083/jcb.201306036) · [All readings and uncertainties](checks/data/trafficking_division_measurements.json)

| Time from first image (min) | Measured stalk diameter (µm) | Linear (µm) | Exponential (µm) |
| ---: | ---: | ---: | ---: |
| 10 | 1.60 | 0.70 | 1.02 |
| 15 | 1.60 | 0.00 | 0.66 |
| 20 | 1.00 | 0.00 | 0.42 |
| 23 | 0.55 | 0.00 | 0.32 |
| 24 | 0.25 | 0.00 | 0.29 |

Search also found direct electrical measurements on 15 sister-cell pairs from a human cell line with visible midbody bridges. The reported mean conductance was **32 ± 6 nS**, ranging from below 1 to 70 nS. The authors report original recordings in section 5 of their review and leave the error statistic unspecified. The recording times follow the voltage ramp. In a starfish embryo, electrodes left in place across the first cleavage detected coupling during partial cleavage and lost it after completion. Search found no verified series pairing radius and electrical conductance over time in the same normally dividing bridge. [Antanavičiūtė et al., Fig. 2A–D](https://pmc.ncbi.nlm.nih.gov/articles/PMC6174351/#medicina-54-00053-f002) · [Tupper et al., Figs. 2–3](https://doi.org/10.1083/jcb.46.1.187)

The comparisons used `resolved_pump_composite@1` with `resolved_pump_tissue@3` on CPU float64 at engine revision `b30e3298523e49bd6c33bba01aa11561f8fba449`. Lean 4.19.0 checked all 20 new theorems with the three standard axioms. The five relevant engine test files and eight repository guards passed 372 tests. The strict trafficking reproducer exits 1 on the recorded engine. [Compartment and trafficking driver](checks/compartment_trafficking.py) · [Division and bridge driver](checks/division_bridge.py)

## 20 November 2026 · Surface channel populations

<a id="surface-population-turnover"></a>

**From precursor to surface.** Lean proves that routes on the same precursor share its first-order consumption, including when they need different numbers of molecules to make one unit. For any number of maturation pools, every unit assembled or initially in transit ends up in a pool, on the membrane or in the removal ledger. An initially filled pair of identical sequential pools has cumulative arrival `U [1 − (1 + kt) exp(−kt)]`. Its initial arrival rate is zero and some units have arrived at any positive time. [Chain balance](CellsProofs/Chemistry/PopulationUnits.lean#L34) · [Pulse solution](CellsProofs/Chemistry/PopulationUnits.lean#L76) · [Engine half-step](../src/cells/operators/population_unit_turnover.py#L636)

In an eight-step checked `resolved_pump_composite@1` world, one route inserted units directly at two molecules per unit and another used three maturation pools at seven molecules per unit. They consumed **3.11278 × 10⁻⁶** and **5.18797 × 10⁻⁶ fmol** in the scheduled 12:20 rate ratio. At every observed step the largest discrepancy from the independent 50-digit matrix exponential was 4.55 × 10⁻¹³ units (tolerance 2 × 10⁻¹⁰). The largest weighted chain imbalance was 9.10 × 10⁻¹³ molecules. The model represents functional units continuously. In a separate pulse, **10.82448 of 120 units** reached the membrane in 12.5 ms with two 40/s stages and no new precursor consumption. [Checked world and pulse](checks/population_units.py#L34) · [Matrix-exponential reference](../tests/unit/test_population_unit_turnover.py#L60)

Search found a slow acetylcholine-receptor cohort in ten innervated mouse hindlimbs. Fitting first-order loss to the day-7 baseline and the reading seven days later gave **0.05721/day**. With assembly off, the compiled loss operator gave the following predictions at times excluded from the fit. The last reading lies above the predicted retention. The mice and normalization are shared, and the caption and methods disagree over whether the bars denote SD or SEM. [Strack et al., Fig. 3D](https://doi.org/10.1371/journal.pone.0020524.g003) · [Measurements and fit](checks/data/surface_population_measurements.json) · [Compiled cohort](checks/population_units.py#L198)

| Days after baseline | Measured retention (% of baseline) | Plotted bar (%) | Predicted retention (%) |
| ---: | ---: | ---: | ---: |
| 14 | 48 | 43–52 | 44.89 |
| 16 | 43 | 37–49 | 40.04 |
| 18 | 42 | 39–46 | 35.71 |

In cultured chick muscle, few labelled receptors appeared at the surface during the first three hours. By 3.5 hours nearly all receptors entering the membrane carried the label. This supports a maturation delay. Pool count, individual transit times and precursor stoichiometry remain open. [Devreotes et al., p. 365](https://doi.org/10.1016/0092-8674(77)90023-X)

<a id="membrane-population-flow"></a>

**What an active membrane population contributes.** At fixed gating, voltage, concentrations and reference density, Lean proves that whole-patch flow is proportional to the surface unit count. Area changes affect density. In a one-patch model with 3,072 and 1,536 declared units, changing area to 1.4 or 1.8 times its initial value preserved each populated channel's potassium flow. Halving each count halved its flow. NumPy and compiled CPU readouts agreed with those predictions to 4.45 × 10⁻¹⁶ relative. The comparison held capacitance fixed to isolate the abundance readout. [Abundance proof](CellsProofs/Chemistry/PopulationUnits.lean#L126) · [Cells membrane state](../src/cells/operators/membrane_state.py#L151) · [Channel flux comparison](checks/population_units.py#L145)

At lizard muscle endplates, the control had 18,000 available receptor sites/µm² and a 7.5 nA mean miniature current. Scaling the control current by available site density predicted **3.42 and 2.88 nA** in two other conditions. The measured amplitudes were **4.0 ± 0.7 and 2.5 ± 0.5 nA**. These comparisons assume comparable effective area and drive. The study reports binding-site density and a synaptic peak current, so it cannot establish a functional unit count or the response to changing area at fixed count. [Land et al., Table 1](https://people.ece.cornell.edu/land/Papers/PNAS1980.pdf#page=2) · [Measurements and uncertainties](checks/data/surface_population_measurements.json)

<a id="empty-surface-flow"></a>

**Engine finding for the membrane-state owner.** Withdrawing exactly all 3,072 units leaves a count of exactly zero on both backends. The abundance calculation adds two separately rounded terms. In a domain-admissible state with area scaled by 1.4 it returned **−1.11022 × 10⁻¹⁶** and a potassium flux of **−2.19124 × 10⁻¹⁸ fmol/s** through the empty channel population. At 1.8 times the area the residual changed sign, giving +2.81730 × 10⁻¹⁸ fmol/s. At the reference area both quantities were zero. The full composite rate readout accepted all three states. This is a rounding-level residual measured in controlled states. The [subsequent scheduled uptake comparison](#trafficking-empty-surface) reached a zero-count state and isolated its effect on observation. The exact-zero reproducer returns status 1 on this revision. [Exact zero](CellsProofs/Chemistry/PopulationUnits.lean#L143) · [Two-term abundance](../src/cells/operators/membrane_state.py#L158) · [Reproducer](checks/population_units.py#L145)

The comparisons ran on CPU float64 with clean engine and test sources at `5fa7a8b88de7a3cc65ef3b975e7bc3c1a374da93`. Lean 4.19.0 checked the eleven new theorems with the standard axioms. The four relevant engine test files and eight repository guards passed **199 tests**. An existing invalid-input potassium test emitted one divide-by-zero warning. [Comparison driver](checks/population_units.py) · [Engine tests](../tests/unit/test_population_unit_turnover.py)

<a id="bath-order-repair"></a>

**Bath recipe finding closed on the tested cases.** The original six checked worlds all delivered the intended doses. Two entry orders both booked 0.00048828125 fmol with large opposing contributions. At a trace concentration both booked 1.7763568394002505 × 10⁻¹⁵ fmol even with opposing contributions of ±24 mM. The engine's regression also checks all six permutations of the trace recipe. The earlier failed record remains pinned to its engine revision. [Original reproducer](checks/bath_schedule.py#L118) · [Accurate per-species sum](../src/cells/operators/bath_schedule.py#L230) · [Six-order regression](../tests/unit/test_bath_schedule.py#L404) · [Original failure](#bath-recipe-order)

<a id="potassium-affinity-repair"></a>

**Potassium–anion overflow finding closed on the tested cases.** At an outside concentration of 2⁻⁵¹⁰ mM for each ion, the compiled route returned finite affinity and heat agreeing with independent references of **1,836,599.47 J/mol** and **4,701.69 pJ/s**. Both extreme ratios and all 27 ordinary component controls passed. The checked closed-volume world still refused the original 10 ms wrong-direction step at its declared bound of 3.761. Dividing the interval into 32 then 64 steps reduced the extent error by a factor of 4.17. The moving-water comparison also refused the coarse step and passed both refinements. [Moving-water reference](checks/osmotic_water.py#L129) · [Overflow-safe affinity](../src/cells/laws/routes/k_anion_symport.py#L75) · [Reference and compiled cases](checks/potassium_anion_symport.py#L44) · [Earlier retest](#six-numerical-retests)

## 20 November 2026 · Scheduled cell replacement

<a id="scheduled-cell-replacement"></a>

**Material, charge and electrical work.** Both operator versions replace the contents of a fixed tissue site from a template or a donor. Lean proves that the tissue's change in each species equals gross supply minus gross removal, and that valence-weighting gives the signed charge. All donors are read before any replacement at that time. The field-energy change less electrode work is shared among the due sites and enters the total exactly once. [Proofs](CellsProofs/Tissue/CellReplacement.lean#L29) · [Engine event and electrical booking](../src/cells/operators/cell_replacement.py#L245)

In a seven-cell sheet, A copied B while B received a template at the same timestamp. The compiled events supplied A with B's old amounts, removed each site's own amounts, and left every replacement ledger unchanged on replay. A held bath at 0.01 V and two small ionic charge changes made both electrical terms measurable. The field changed by −0.00154843 pJ and the largest individual electrode work was 0.000289456 pJ in magnitude. Across the two due sites and five undisturbed sites, v1's largest energy discrepancy from a calculation using physical amounts and capacitor charges was 2.21 × 10⁻¹³ pJ (rounded up). The tolerance was 2 × 10⁻¹¹ pJ. [Comparison and fixture](checks/cell_replacement.py#L24)

Search located a time-resolved example of ordinary epithelial turnover. In two mouse epidermal fields, 524 divisions and 529 differentiations gave a fitted time scale of **1.8 days** for coordination of neighboring fates. Cells supplies its replacement times as inputs. The measurement constrains interpreting an instantaneous exchange as a whole tissue-turnover event. The paper does not identify an incoming carrier's species inventory at the same site. [Mesa et al., Fig. 3C](https://doi.org/10.1016/j.stem.2018.09.005) · [Measurement records](checks/data/cell_replacement_measurements.json)

<a id="cell-replacement-water"></a>

**Water volume and free energy.** Version 2 books the old and arriving volumes. Lean proves that copying a donor's volume increment recovers its physical volume exactly when both sites have the same volume reference. The change in water free energy contains a composition term as well as the volume and elastic terms. In the compiled example A stayed at **0.788048 pL** and gained **1.1003 fmol** of tracked osmoles. Its water booking was **−0.138369 pJ**. At B, the template changed both volume and composition. The largest v2 discrepancy for the combined chemical, water and electrical booking was 4.32 × 10⁻¹³ pJ against 2 × 10⁻¹¹ pJ. [Endpoint and jump proofs](CellsProofs/Tissue/CellReplacement.lean#L83) · [Engine water booking](../src/cells/operators/cell_replacement_v2.py#L99) · [Independent energy calculation](checks/cell_replacement.py#L41)

Two measurements describe parts of the volume change. In living mouse epidermis, 11 measured mitotic parents averaged **770 µm³** and their two daughters together averaged **677 µm³** in the next image, 12 hours later. The paired change was **−94 ± 100 µm³** (sample SD), with decreases in 9 of 11 divisions. Search recovered the paired coordinates and the comparison reproduces the statistics from the supplement. In a separate MDCKII assay under 20% hypertonic shock, cells later extruded lost **20 ± 3%** of their baseline volume and cells that stayed lost **11 ± 2.5%** (SEM, figure caption n = 5). Neither study measured immediate one-for-one incoming volume, species transfer or replacement work. The biological comparison for v2 remains open. [Xie and Skotheim, Fig. S2L](https://doi.org/10.1016/j.cub.2019.12.062) · [Mitchell et al., Fig. 1l](https://doi.org/10.1038/s41586-025-09514-w) · [Figure readings and extraction method](checks/data/cell_replacement_measurements.json)

Both versions also passed three steps of the normal checked solver on `resolved_pump_composite@1`. Its histories recorded a single generation change per due site and the expected gross supplies and removals. The targeted engine tests and eight repository guards passed **94 tests**. Lean 4.19.0 checked the ten theorems using only standard axioms. The CPU float64 comparison used engine `4638694ac13bedae5f93aa56d77cf8820e687ec1`. [Driver](checks/cell_replacement.py) · [Existing water and rollback tests](../tests/unit/test_cell_replacement_v2_runs.py)

<a id="cell-replacement-volume-boundary"></a>

**Engine finding for the operators owner.** A v2 template strictly inside its declared water-volume interval can be refused during definition checking. At a reference volume of 0.7505222518670602 pL, storing `target − reference` and adding the reference back rounds the first admissible target down to the excluded lower bound. With water flow disabled and all other inputs fixed, the following controls isolate the refusal. [Exact-volume identity](CellsProofs/Tissue/CellReplacement.lean#L64) · [Template admission](../src/cells/operators/cell_replacement_v2.py#L186) · [Offset storage](../src/cells/operators/cell_replacement_v2.py#L107) · [Strict water domain](../src/cells/numerics/osmotic_water.py#L96)

| Declared lower bound (pL) | Declared target (pL) | Reconstructed volume (pL) | Definition admission |
| ---: | ---: | ---: | --- |
| 0.18763056296676506 | 0.18763056296676506 | 0.18763056296676506 | Refused at the declared bound |
| 0.18763056296676506 | 0.18763056296676509 | 0.18763056296676506 | **Refused inside the interval** |
| 0.18763056296676506 | 0.18763056296676510 | 0.18763056296676517 | Admitted |
| 0.18763056296676503 | 0.18763056296676509 | 0.18763056296676506 | Admitted |

The one-step interior target is 2.78 × 10⁻¹⁷ pL above the limit. This is a refusal before simulation. The driver prints all four outcomes. With `--boundary-only --require-interior` it exits with status 1 on the tested revision. [Four-case reproducer](checks/cell_replacement.py#L176)

## 20 November 2026 · Size-triggered fission and daughter continuation

<a id="size-threshold-fission"></a>

**Partition at the size threshold.** In `cells.assembly_lineages@1`, each growth event moves one molecule and a split assigns each occupied place to one daughter. Lean proves that such a history stays within the threshold and that each species balances across the two daughters. With an exact quota of `k`, precisely the first `k` occupied ranks go to the first daughter. With independent assignment probability `p`, a named daughter receives none of `r` marked molecules with probability `(1 − p)ʳ`. At fixed `r`, its mean marked count is `rp` and its variance is `rp(1 − p)`. [Threshold and count proofs](CellsProofs/Chemistry/LineageFission.lean#L23) · [Independent assignment proofs](CellsProofs/Chemistry/LineageFission.lean#L78) · [Engine partition](../src/cells/models/assembly_lineages/fission.py#L120)

For a four-molecule parent with two marked molecules, a fixed half split leaves the first daughter without a marker in **4 of 24** possible rank orders. Independent fair assignment gives **4 of 16** possible assignments. The compiled partition matched each case, including the engine’s rules for padding, tied ranks and draws exactly at the probability boundary. The quota uses the floored float64 product. At size ten, `0.3` gives three molecules and its immediate float64 predecessor gives two. [Exhaustive controls](checks/lineage_fission.py#L28)

**Measured bead partition.** Fornell et al. counted 10 µm polystyrene beads after water droplets split into three approximately equal-volume daughters with ultrasound off. We used the 180 plotted splits and compared the center against both sides pooled. The nominal volumes give `p = 1/3` without fitting to the counts. In the three bins below the engine’s enumerated assignment variances equal the Lean formula. The measurements show variation at fixed total count. The small bins and possible volume and flow differences leave the independent-assignment assumption open. [Fornell et al., Fig. 2c](https://doi.org/10.1063/1.4984131) · [Figure readings and extraction method](checks/data/fornell2017_partition.json) · [Variance calculation](checks/lineage_fission.py#L83)

| Reconstructed total beads | Plotted splits | Measured center variance (beads²) | Independent assignment (beads²) |
| ---: | ---: | ---: | ---: |
| 7 | 7 | 0.95 | 1.56 |
| 9 | 12 | 2.18 | 2.00 |
| 12 | 7 | 4.48 | 2.67 |

Across the observed totals of 7–60 beads, the model expects 1.33 empty centers. Under independent splits the probability of seeing none is 0.258. The figure shows none. A bead-free droplet still contains liquid, and the two pooled sides hide any individual empty side. This assay does not measure lineage extinction or a decision to follow a sibling. [Primary figure, printed page 031101-3](https://uu.diva-portal.org/smash/get/diva2:1109652/FULLTEXT01.pdf#page=4) · [Denominators and readings](checks/data/fornell2017_partition.json)

<a id="lineage-daughter-continuation"></a>

**Empty daughters and immediate division.** For a positive parent, switching an empty initial pick to its sibling always retains a nonempty daughter. This changes the sampled lineage. Across all 16 fair assignments of four molecules and both initial picks, retaining the original pick averaged **2.00** molecules at birth and gave two empty picks out of 32. Switching to the sibling averaged **2.25** molecules and gave zero empty picks. Lean proves the mean difference for each realized partition. [Selection proof](CellsProofs/Chemistry/LineageFission.lean#L125) · [Engine selection](../src/cells/models/assembly_lineages/continuation.py#L98)

The same edge case occurs with a fixed fraction. At threshold four and fraction one eighth, the first daughter always has zero molecules. Selecting that daughter under `extinct` ended the lineage on its first split. Switching to the full sibling or selecting it from the start gave six fissions at one timestamp, reaching the declared limit with five immediate re-splits and no intervening chemistry. Recording every descendant through four generations gave four empty births and four full births at one timestamp, even when the initially selected branch ended. A separate binomial lineage had six immediate re-splits in twelve divisions. Across the six CPU worlds on engine `ea073ff872ec64b34346fb01fdc40bb38c8f2861`, the largest ledger residual was 3.55 × 10⁻¹⁵ k_BT. The four engine test files and eight repository guards passed 111 tests. [Single-lineage replay](checks/lineage_fission.py#L164) · [Every-descendant check](checks/lineage_fission.py#L251)

<a id="lineage-fission-sink-sign"></a>

**Documentation finding for the assembly owner.** Line 38 of the version-1 ledger docstring gives the sink the wrong sign. With split work `W = Φ(parent) − Φ(kept) − Φ(sibling)` and outgoing free energy `S = −Φ(sibling)`, the followed daughter’s log-weight change is **−W + S**. In the one-species control at unit activity, four molecules split two and two. The exact work is zero and both the sink and the log-weight change are **+ln 2**. The compiled booking and the closure equation on line 34 both agree with Lean. Only the derivation on line 38 needs correcting. [Ledger derivation](../src/cells/models/assembly_lineages/ledger.py#L38) · [Sign proof](CellsProofs/Chemistry/LineageFission.lean#L148) · [Reproducer](checks/lineage_fission.py#L279)

## 20 November 2026 · Serial transfer and shear fission

<a id="vesicle-serial-transfer"></a>

**Serial transfer.** A wash replaces the finite bath and keeps the contents of each sampled vesicle. For every species, the old inventory plus the fresh bath equals the new inventory plus the spent bath and removed vesicles. Lean proves this for any realized sample. For two consecutive transfers, a slot keeps its original cargo exactly when it survives both. The corresponding signed free-energy change equals fresh-bath work minus the outgoing free energy. [Proofs](CellsProofs/Chemistry/VesiclePopulation.lean#L27) · [Sampling rule](../src/cells/models/assembly_lineages_v2/transfer.py#L81) · [Transfer booking](../src/cells/models/assembly_lineages_v2/population.py#L588)

Three scheduled transfers in a compiled `cells.assembly_lineages@2` population preserved the integer balance for lipid, permeant solute and impermeant tracer. The first two transfers shared a time and ran in schedule-index order. The driver checked the selected slots against the recorded draws, their keys and contents against the pre-transfer row, and every work and sink entry against independent closed-form energies. The largest energy difference was 1.42 × 10⁻¹⁴ k_BT. Both operator comparisons used engine `5011ed3d6bb64721abc5acfb9f3c834fa12c97ce` on CPU with 64-bit arithmetic. [Runnable comparison](checks/vesicle_population.py#L42)

| Time (s) | Vesicles kept | Tracer in spent bath | Tracer in fresh bath | Tracer in retained vesicles | Tracer exported in bath and removed vesicles |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 of 3 | 5 | 0 | 6 | 5 |
| 1 | 1 of 3 | 0 | 4 | 3 | 3 |
| 2 | 1 of 1 | 4 | 0 | 3 | 4 |

Fayolle et al. washed calcein-loaded DOPC/DOPA vesicles three times. The lumen-to-exterior fluorescence ratios were 39, 89 and 137 (reported uncertainty ±20%). The retained samples contained 40%, 26% and 16% of the starting lipid. The later exterior signals reached the microscope’s detection floor. These measurements support exterior clearance with appreciable material loss. Exact tracer closure would require independent amounts in the retained and discarded fractions. Lipid recovery alone does not determine how many vesicles survived. [Fayolle et al., Table 1 and Fig. 3](https://doi.org/10.1371/journal.pone.0192975) · [Measurement inputs](checks/data/vesicle_population_measurements.json)

<a id="vesicle-shear-fission"></a>

**Shear fission.** Assigning every membrane and lumen molecule to one daughter preserves each species count and the total membrane footprint. A parent with less membrane than the combined daughter minima must fail the floor test for every possible partition. Lean also proves the spherical volume gate and the free-energy identities for retaining all daughters or following one and booking its siblings as a sink. [Partition and floor proofs](CellsProofs/Chemistry/VesiclePopulation.lean#L57) · [Energy and volume proofs](CellsProofs/Chemistry/VesiclePopulation.lean#L99) · [Engine attempt](../src/cells/models/assembly_lineages_v2/division.py#L380)

The compiled single lineage divided three times. Later parents with six and four lipids were each refused intact because two viable daughters required at least eight lipids. A separate population kept both daughters from each of two divisions and stopped before another draw when its slots filled. All five accepted divisions conserved the three species, kept the common bath unchanged and matched the independent work and sibling-sink calculations within 7.11 × 10⁻¹⁵ k_BT. Controls also exercised pre-draw stress and volume refusals and 48 heterogeneous partitions into two, three or four daughters. Across all three compiled worlds the largest ledger residual was 3.91 × 10⁻¹⁴ k_BT. The two engine test files and eight repository guards passed all 105 tests. [Compiled comparisons](checks/vesicle_population.py#L124) · [Partition and admission controls](checks/vesicle_population.py#L216)

Deshpande et al. measured a slope of **0.87 ± 0.01** (reported SD, R² = 0.94) for combined daughter fluorescence against parent fluorescence in 78 successful mechanical divisions of giant liposomes. With the same linear calibration and zero background, a conservative split predicts **1.00**. The five Cells splits gave 1.00 for impermeant tracer counts. The authors estimated about 13% leakage at division. The optical assay did not independently recover that amount in the exterior, and the engine does not model the splitter optics. The discrepancy applies to the ideal signal prediction in this assay. [Deshpande et al., Fig. 4a](https://doi.org/10.1021/acsnano.7b08411) · [Signal proof](CellsProofs/Chemistry/VesiclePopulation.lean#L93) · [Measurement inputs](checks/data/vesicle_population_measurements.json)

## 20 November 2026 · Exchange between vesicles and their bath

<a id="vesicle-phase-exchange"></a>

**Insertion and capture.** In `cells.assembly_lineages@2`, a lipid moves from the solution to the membrane. At fixed external number density, insertion velocity times area gives the area-limited rate coefficient. For diffusion-limited capture the coefficient is diffusivity times `4πR`. Doubling the area-equivalent radius therefore multiplies entry by **4** or **2**, respectively. For the reverse event the membrane footprint excludes the lipid about to leave. Lean proves that exchanging the two endpoints gives the same footprint. On an enabled pair the common geometry cancels, giving the forward-to-reverse rate ratio `exp(−ΔF + w)` with free energy and reservoir work in units of k_BT. [Size and common-footprint proofs](CellsProofs/Chemistry/VesicleExchange.lean#L23) · [Detailed balance](CellsProofs/Chemistry/VesicleExchange.lean#L60) · [Engine encounter calculation](../src/cells/models/assembly_lineages_v2/kernel.py#L327)

On engine `3d3d9641932a52852727df7e4722e15ded245766`, eight compiled CPU configurations combined both encounter laws, both membrane counting conventions and either a finite or a held bath. We checked both directions against independent count, area and volume formulas. The largest relative rate error was 1.07 × 10⁻¹⁴. All 40 disabled directions had zero rate. Permeation could still fire below the membrane floor, where membrane-changing steps were blocked. Across 64 active forward/reverse pairs, the largest difference from the independently calculated free-energy change and reservoir work was 1.43 × 10⁻¹⁴ k_BT. Two 48-event finite trajectories exercised all four directions and conserved the lipid and solute counts at every saved row. [Compiled comparisons and reference formulas](checks/vesicle_exchange.py#L70)

For PAzePC supplied as soluble monomers to POPC vesicles, Jin and Baumgart estimated an association constant of **0.0027 ± 0.0005 µM⁻¹ s⁻¹**, a release rate of **0.02 ± 0.01 s⁻¹**, and a leaflet-crossing rate of **0.0017 ± 0.0004 s⁻¹** (mean ± SEM, 11 vesicles). These are fractional membrane kinetics pooled across vesicles. Hentrich and Szostak measured faster filament elongation in larger oleate vesicles under the same micellar flow. Filament width affects how many lipids each micrometre of growth requires, and the data permit both linear and quadratic diameter dependence. Selecting an encounter law needs molecular uptake rates by radius at matched free-monomer concentration. [Jin and Baumgart, Table 1](https://doi.org/10.1039/D1SM00652E) · [Hentrich and Szostak, Fig. 2A](https://doi.org/10.1021/la503933x)

<a id="vesicle-permeation"></a>

**Neutral solute entry and washout.** Permeation into the lumen uses membrane area under either lipid-encounter convention. With a fixed ideal lumen and equal solution standard potentials, the exit rate per molecule is `P × area / volume`. A sphere using the same radius for area and volume gives `3P/r`. The associated well-mixed washout equation has an exponential solution. These fixed-volume assumptions matter for interpreting washout in a vesicle whose volume can change. [Drift and washout proofs](CellsProofs/Chemistry/VesicleExchange.lean#L80) · [Permeation law](../src/cells/models/assembly_lineages_v2/permeation.py#L8)

Brändén et al. measured glycerol washout from tethered POPC liposomes at 22 °C. At 71 nm outer diameter the rate **1.75 ± 0.02 s⁻¹** fixes `P = 1.8375 × 10⁻⁸ m/s` using the authors' 4 nm bilayer thickness and 31.5 nm inner radius. Applying that permeability to the 93 nm liposomes (42.5 nm inner radius) predicts **1.297 s⁻¹** against **1.46 s⁻¹** measured. The compiled exit propensity per molecule gave the same result at lumen counts 1, 7 and 14 with an initially empty finite bath. This compares the predicted first-order coefficient. The larger preparation has no published uncertainty or trace. [Brändén et al., Fig. 3 and passive-diffusion results](https://doi.org/10.1016/j.bpj.2010.03.059) · [Calibration and held-out calculation](checks/vesicle_exchange.py#L227)

Peterlin et al. measured radii of individual POPC vesicles in a 0.1 M urea bath. We digitized three pre-rupture traces from 20 to 80 seconds after each radius minimum. Multiplying the spherical volume gain per second by bath concentration estimates net urea entry if water equilibrates rapidly and trapped sucrose stays inside. The Cells column gives the forward-area prediction for equal exterior density, normalized to the smallest vesicle. Compiled controls used a common 1:1,000 length scale, which cancels in the ratios. The reading ranges move each endpoint by ±0.10 µm in opposite directions and are distinct from experimental confidence intervals. The bath temperature and per-trace uncertainty were unreported. [Peterlin et al., Fig. 2a](https://doi.org/10.1039/C1SM06670F) · [Digitized endpoints and assay conditions](checks/data/vesicle_exchange_measurements.json) · [Volume and rate calculation](checks/vesicle_exchange.py#L253)

| Radius at minimum (µm) | Inferred uptake (fmol/s) | Figure-reading range (fmol/s) | Uptake ratio | Cells area ratio |
| ---: | ---: | ---: | ---: | ---: |
| 31.80 | 15.1 | 10.7–19.5 | 1.00 | 1.00 |
| 43.66 | 24.0 | 15.9–32.1 | 1.59 | 1.89 |
| 50.44 | 36.4 | 25.6–47.3 | 2.41 | 2.52 |

<a id="shared-pool-inventory"></a>

**Finite shared pool.** For any number of vesicles, Lean proves that a transfer between one vesicle and the common bath preserves the integer inventory of that species. The result extends to every finite sequence of transfers. When one vesicle takes the last available molecule, the other vesicles' uptake rates for that species fall to zero. Relabelling the slots preserves the exact sum of the rates with the pool-only reactions counted once. A fixed seed can select different individual events after a relabelling. [Count and rate proofs](CellsProofs/Chemistry/SharedPool.lean#L24) · [Population rates and count updates](../src/cells/models/assembly_lineages_v2/population.py#L187)

Two compiled 96-event populations on the same engine revision each started with one exchangeable lipid and one permeant solute in a single bath, two vesicles and one empty slot. Before uptake the vesicles' lipid entry rates were 0.24 and 0.96 s⁻¹. Both fell to zero when the first vesicle took the lipid. All six slot permutations preserved the individual rates under relabelling and the 0.20 s⁻¹ pool-only reaction. We independently tracked both molecules through the signed event records. Both visited both vesicles, the unused slot stayed empty, and every row had exactly one copy of each molecule across the whole world. The largest energy closure residual was 1.07 × 10⁻¹⁴ k_BT. [Rate controls and trace reconstruction](checks/shared_pool.py#L49)

Chen, Roberts and Szostak mixed equal amounts of lipid in osmotically swollen and isotonic oleate vesicles. Parallel runs with opposite fluorescent labels gave approximately **25% area gain** in the swollen population and **25% loss** in the isotonic population. With equal starting lipid inventories, a common area per lipid and zero net change of free lipid in solution, the donor loss predicts a 25% recipient gain. The experiment leaves the free lipid inventory unmeasured and gives no endpoint uncertainty. This is evidence of redistribution. Exact molecule closure is checked in Cells against its event counts. [Chen et al., Figs. 1B and 1D](https://doi.org/10.1126/science.1100757) · [Two-population balance](CellsProofs/Chemistry/SharedPool.lean#L58)

<a id="shared-pool-declared-volume"></a>

**Engine finding for the assembly owner.** A single shared-pool vesicle with a declared lumen of 10⁻²² L, one solute molecule in the bath, four structural lipids and a one-event limit passes parsing. Its sole possible first event is solute entry. When the population runner assembles the output rows it calls the osmotic volume and tension routines for each live slot unconditionally. The volume routine requests an external osmolarity and raises a `TypeError` because this fixed-volume world has none. The caller receives no records. The same fixed-volume permeation mode returns records in the single-lineage controls above. The isolated reproducer is `checks/shared_pool.py --declared-only` and exits with status 1 on the tested revision. [Reproducer](checks/shared_pool.py#L137) · [Population recorder](../src/cells/models/assembly_lineages_v2/population.py#L717) · [Osmotic constants](../src/cells/models/assembly_lineages_v2/lumen.py#L86)

All 14 new theorems built with the standard Lean axioms. The 125 selected engine geometry, lumen, population and repository guard tests passed. The two drivers emit JSON. The shared-pool driver runs the ordinary controls with `--controls-only` and includes the fixed-volume failure by default.

## 20 November 2026 · Bilayer area and osmotic vesicle volume

<a id="bilayer-footprint"></a>

`cells.bilayer_geometry@1` adds the area occupied by every lipid molecule and divides by two for the two leaflets. Lean proves that changing the size of the area unit while preserving each lipid’s footprint preserves the membrane area. It also bounds the area error from uncertain molecular footprints. For example, Kučerka et al. inferred **0.643 ± 0.013 nm² per POPC molecule at 30 °C** from neutron and X-ray scattering. With that measurement as input, a compiled 64-lipid control recorded 41,152 area quanta of 0.001 nm². The resulting bilayer area was 20.576 nm², with 0.416 nm² propagated uncertainty if all lipids share the reported footprint error. Its empty lumen had zero volume and tension. This calibrates the molecular input. [Area proofs](CellsProofs/Chemistry/Vesicle.lean#L25) · [Compiled calibration](checks/vesicle.py#L141) · [Kučerka et al., Table 1](https://doi.org/10.1016/j.bbamem.2011.07.022)

<a id="osmotic-vesicle-volume"></a>

For `cells.osmotic_lumen@1`, the volume is the smaller of the ideal osmotic volume and the volume of a sphere with the available membrane area. Lean proves this is the unique free-energy minimum for positive trapped solute and positive feasible volumes. Membrane tension is zero while surplus area is available. Once the vesicle reaches the cap, a further reduction of bath osmolarity keeps volume fixed and increases tension according to Laplace’s law. The proof reuses the existing ideal water-flow equilibrium. [Volume and tension proofs](CellsProofs/Chemistry/Vesicle.lean#L95) · [Engine volume and energy](../src/cells/models/assembly_lineages_v2/lumen.py#L114)

On engine `9d03bd2bd907a3c48bb43679b8e05c392df9adac`, two compiled `cells.assembly_lineages@2` runs followed the same two-lipid vesicle for 96 events with one encoding using 32 times as many quanta. The molecule counts matched at all 98 stored rows in each run. Each trajectory visited six footprints, with 34 rows below the volume cap and 64 under tension. The largest relative volume error against a 70-digit radius-based calculation was 1.07 × 10⁻¹⁴. The largest tension error was 2.24 × 10⁻¹⁷ N/m and the largest osmotic free-energy error was 2.54 × 10⁻¹⁴ k_BT. [Full-world comparison and reference](checks/vesicle.py#L22)

**Volume in measured vesicles.** Wolfisberg et al. labelled five successive observations of the same POPC vesicle during osmotic deflation. Reduced volume is the enclosed volume divided by the spherical volume at the measured area. We ran small fixed-count worlds at the corresponding solute densities, using the prepared 25 mM sucrose and, separately, using only the first observation to set the effective trapped solute. Under this model the reduced volumes transfer between sizes. [Figure 2B, printed labels](https://doi.org/10.1021/jacs.5c13925) · [Measurements and precision](checks/data/wolfisberg2025_vesicle.json) · [Compiled bath comparisons](checks/vesicle.py#L117)

| Bath (mOsm/L) | Measured reduced volume | Cells from prepared sucrose | Cells calibrated at 26 mOsm/L |
| ---: | ---: | ---: | ---: |
| 26 | 0.98 | 0.962 | 0.980 (calibration) |
| 32 | 0.69 | 0.781 | 0.796 |
| 46 | 0.42 | 0.543 | 0.554 |
| 58 | 0.30 | 0.431 | 0.439 |
| 83 | 0.21 | 0.301 | 0.307 |

The model predicts the direction of deflation and overestimates the volume at all four later steps, even after the initial calibration. The osmometer precision was ±2 mOsm/L. Figure 2B gives no reconstruction uncertainty for each point. The vesicle adhered weakly to a supported bilayer in 0.4% PEG. These five measurements describe a single vesicle in the study’s 21-vesicle analysis. [Wolfisberg et al., Figs. 2–3](https://doi.org/10.1021/jacs.5c13925)

For swelling, Shibly et al. transferred aspirated DOPC vesicles from 98 mM into 96 and 95 mM glucose. A vesicle starting at its fixed-area cap predicts zero swelling. Using the first group’s measured 1.7% swelling to set a common volume reserve predicts **1.7%** in the second group, which swelled **2.6 ± 0.1%** (17 vesicles). This tests the assumption of a common reserve across groups. A separate rupture-rate experiment estimated **2.6 ± 0.1 mN/m** osmotic tension at an initial 1.9 mM difference. For an initially spherical inextensible membrane, the compiled calculation scaled to the reported 13.4 µm radius gives **31.56 mN/m**. Stretch and the aspirated geometry matter when applying the spherical cap to these experiments. The existing compliant-water comparison uses its own measured stiffness calibration. [Shibly et al., Fig. 2B and Table 1](https://doi.org/10.1016/j.bpj.2016.09.043) · [Experimental inputs](checks/data/shibly2016_swelling.json) · [Compliant-water result](claims/osmotic-water.md)

<a id="vesicle-lysis-threshold"></a>

**Engine finding for the assembly owner.** The choice of area unit can change whether a vesicle ruptures. The two worlds use the same lipid area, temperature, osmolarity, initial counts, seed, physical floor and lysis threshold. One uses 60 quanta of 10⁻¹⁹ m² per lipid. The other uses 1,920 quanta of 10⁻¹⁹/32 m² per lipid. The only possible first event removes one membrane lipid, leaving four membrane lipids and four trapped osmoles immediately before the rupture check. The 70-digit reference tension is **0.0008412963098275772 N/m**. Lean proves that both encodings give the same strict threshold decision. [Unit-invariance proof](CellsProofs/Chemistry/Vesicle.lean#L165) · [Log-space tension calculation](../src/cells/models/assembly_lineages_v2/lumen.py#L164) · [Compiled decision](../src/cells/models/assembly_lineages_v2/kernel.py#L340)

| Threshold (N/m) | Reference | Engine, 60 quanta/lipid | Engine, 1,920 quanta/lipid |
| ---: | --- | --- | --- |
| 0.0008412963098275742 | Rupture | Ruptured | **Remained intact** |
| 0.0008412963098275802 | Remain intact | **Ruptured** | Remained intact |

The engine forms the spherical volume from separate logarithms of the quantum size and footprint. Its reported tensions differ by 1.45 × 10⁻¹⁷ N/m. The strict comparison turns that rounding difference into a different material outcome. Rupture releases the four lipids and four osmoles to the pool. Both encodings decided correctly with thresholds 1% above and below the reference. Computing physical area first and using the radius to obtain spherical volume gave the reference decision at both close thresholds in float64. The full driver exits with status 1 when a compiled outcome disagrees. With `--controls-only` it runs the trajectories, biological comparisons and the wider thresholds. [Reproducer](checks/vesicle.py#L222)

All 16 new theorem declarations built with the standard axioms. The 121 selected geometry, lumen, registration and repository guard tests passed. [Lean module](CellsProofs/Chemistry/Vesicle.lean)

## 20 November 2026 · Filling a restricted cleft from a held bath

<a id="cleft-bath-fill"></a>

When a membrane grows into a cleft of fixed width, both versions of `cells.restricted_cleft_lumen` fill the extra space with fluid from a held bath. Lean proves that the new concentration is between the two starting concentrations. The difference from bath concentration shrinks by exactly the fraction of original fluid in the final volume. Two successive fills from the same bath give the same concentration as one combined fill. In version 2, redistributing a parent patch and its original area between two daughters preserves the volume when both use the same split fraction. [Lean proofs](CellsProofs/Tissue/RestrictedLumen.lean#L18) · [Single-patch target](../src/cells/operators/restricted_lumen.py#L229) · [Sum over live patches](../src/cells/operators/restricted_lumen_v2.py#L201)

Five compiled CPU controls on engine `d16976560e255eba8ff600068a326a0946e22f62` ran `resolved_pump_composite@1` around `resolved_pump_tissue@3`. Each used an isolated neutral tracer, a 2 µm gap and seven observations. With 4 mM tracer in the cleft and 1 mM in the bath, doubling the observed volume from 0.010 to 0.020 pL brought the tracer to **2.5 mM**. Version 1, version 2 and version 2 with a 60:40 patch split at 3 ms agreed. At 6 ms the observer includes the final half-step of growth. The material and energy accounts cover the 0.009 pL already filled. The driver checks both volumes and the amount supplied by the bath at every saved row. It also checks enrichment from a 4 mM bath and an equal-composition control. Over all controls, the largest concentration difference was 4.45 × 10⁻¹⁶ mM and the largest cumulative heat difference from the 75-digit reference was 1.05 × 10⁻¹⁷ pJ. [Fixtures and comparisons](checks/restricted_lumen.py#L31) · [Independent endpoint energy](checks/restricted_lumen.py#L70)

**What tissue measurements constrain.** Spring and Hope reconstructed live mudpuppy gallbladder epithelium and assigned about 2,080 µm³ of shared intercellular space per cell. Combining this with the optically resolved lateral area of 3,540 ± 150 µm² per cell gives an effective full gap width of **1.18 µm** under the same half-volume convention as Cells. Dividing the reported 41.1 µm³/µm of interspace per border length by the mean epithelial height of 34.6 µm gives 1.19 µm. Both estimates use the same optical data and calibrate a resting width. [Spring and Hope, Tables I and III](https://doi.org/10.1085/jgp.73.3.287) · [Measurements and preparation](checks/data/cleft_measurements.json)

In live CT26 spheroids, Dolega et al. measured a 0.9 ± 0.1 µm intercellular layer across 132 profiles. Tracers of 4.4 and 5.8 nm radius entered it, while tracers above 14.8 nm were largely excluded. In gallbladder, Ikonomov et al. detected no reliable differences between local ion concentrations and the bath under their measurement conditions. Neither study pairs changing cleft volume with a tracer dilution time series. The mixing time in a growing cleft and the heat released per fill remain open biological measurements. [Dolega et al., Appendix 1, Figs. 3–4](https://doi.org/10.7554/eLife.63258) · [Ikonomov et al., direct ion measurements](https://doi.org/10.1007/BF00583604)

<a id="cleft-mixing-heat"></a>

**Engine finding for the restricted-cleft owner.** Both versions refuse a valid first fill with a positive trace concentration. Lean proves that ideal mixing heat is strictly positive for unequal positive concentrations and equals chemical supply work plus pressure work minus the cleft's free-energy change. The engine evaluates a term using the fractional deviation from the mixed concentration. At extreme dilution the deviation rounds to exactly −1, so evaluating `(1 + e) * log1p(e)` produces NaN. The finite-heat guard then refuses the step at 1–2 ms. [Heat identity and sign](CellsProofs/Tissue/RestrictedLumen.lean#L90) · [Shared heat evaluator](../src/cells/operators/restricted_lumen.py#L242) · [Version 1 guard](../src/cells/operators/restricted_lumen.py#L329) · [Version 2 guard](../src/cells/operators/restricted_lumen_v2.py#L261)

| Initial cleft tracer (mM) | Bath tracer (mM) | Small positive concentration ratio in the first fill | Reference heat in the first 0.001 pL fill (pJ) | Production result |
| ---: | ---: | ---: | ---: | --- |
| 1 | 2⁻⁶⁰ | 9.54 × 10⁻¹⁹ | 0.0024566041 | Both versions refused |
| 2⁻⁶⁰ | 1 | 9.54 × 10⁻¹⁸ | 0.0061805353 | Both versions refused |

For diagnosis, the driver reruns the same four definitions and substitutes heat only where production returned a nonfinite value. Computing the entropy term from the small positive concentration ratio let all four runs finish with their normal guards. Cumulative heat agreed with the independent reference to within 2.09 × 10⁻¹⁷ pJ. The concentrations are synthetic stress inputs. The full driver exits with status 1 while these refusals reproduce. Passing `--controls-only` runs the five ordinary cases. All 13 registered theorem declarations passed the axiom check. The 160 selected engine, reference and repository guard tests passed. [Reproducer and diagnostic](checks/restricted_lumen.py#L152)

## 20 November 2026 · Changing the composition of a held bath

<a id="scheduled-bath-exchange"></a>

**A dose to the bath and a supply to the tissue measure different transfers.** In `cells.scheduled_bath_composition@1` each recipe sets a target relative to the original bath. Lean reuses the integer stoichiometry proof to show that any signed mixture of neutral formula units preserves the bath’s charge. For an equal KCl-for-NaCl swap it also proves that chloride and total ideal particle concentration stay fixed. For a sequence of events, the cumulative dose and the bath’s free-energy change each telescope to the difference between the final and initial states. Work delivered to tissue depends on *when* solute crosses. Lean proves that updating the work record at each change of bath potential gives the same result as summing signed supply at each interval’s own potential. [Lean proofs](CellsProofs/Tissue/BathSchedule.lean) · [Engine event map](../src/cells/operators/bath_schedule.py#L456) · [Reservoir work correction](../src/cells/operators/bath_schedule.py#L498)

On engine `94327ec434ee49f543d2b2e046c6ddb2eaa5e902`, two compiled `resolved_pump_composite@1` worlds around `resolved_pump_tissue@3` connected a 1 pL held bath to a 1 pL finite pool. A neutral solute began at 0.9765625 µM in the bath and at 75% of that in the pool. Every 15.625 ms the bath switched to 2, 0.5, 1.5 and finally 1 times its starting concentration. Flow reversed during the schedule. At the end the net dose added to the bath was exactly zero. Its recorded energy change was within 5.21 × 10⁻¹⁸ pJ of zero. The tissue had received **1.3955 × 10⁻⁴ fmol**, and the reservoir work correction was **2.5987 × 10⁻⁴ pJ**. Omitting that work when the original bath returns would lose the contribution from supply at the intermediate concentrations. [Pulse and independent comparisons](checks/bath_schedule.py#L24)

| Solver and step | Maximum finite-pool error (fmol) | Maximum work-correction error using the engine’s supply (pJ) | Maximum work-correction error using continuous reference supply (pJ) |
| --- | ---: | ---: | ---: |
| ARS(2,2,2), 0.977 ms | 4.46 × 10⁻¹⁰ | 1.70 × 10⁻²¹ | 1.03 × 10⁻⁹ |
| RK4, 0.0610 ms | 2.17 × 10⁻¹⁹ | 5.43 × 10⁻²⁰ | 1.36 × 10⁻¹⁹ |

The comparisons use 14 observations per solver, including the boundary and the first accepted row after each switch. The independent face solution predicts how much solute reaches the finite pool. A separate 50-digit calculation evaluates the dose energy and sums work by interval. [Face solution](../validation/fr10/references/faces.py#L150) · [Independent event records and work](../validation/fr10/references/records.py#L140)

**A measured response to a potassium bath change.** Search verified the reversal voltages of the cromakalim-induced current in adult guinea-pig ventricular myocytes. Randle et al. replaced NaCl with an equal amount of KCl and measured reversal at four bath concentrations. A compiled Cells schedule reached all four concentrations. At each one we found the voltage giving zero flux through the engine’s K-selective membrane law at fixed intracellular K. The reported 33–35 °C range fixes the temperature scale. Using its midpoint, 34 °C, requires no fitted voltages. [Measured means and Fig. 3a](https://doi.org/10.1111/j.1476-5381.1991.tb09865.x) · [Experimental inputs and group sizes](checks/data/randle1991_potassium.json) · [Engine voltage scan](checks/bath_schedule.py#L148)

| Extracellular K⁺ change (mM) | Observed reversal means (mV, ± SEM) | Difference of group means (mV) | Predicted shift (mV) |
| --- | --- | ---: | ---: |
| 1 → 2.5 | −131.5 ± 1.8 → −104.6 ± 6.9 | +26.9 | +24.25 |
| 2.5 → 5.4 | −104.6 ± 6.9 → −87.2 ± 1.9 | +17.4 | +20.38 |
| 5.4 → 12 | −87.2 ± 1.9 → −65.8 ± 2.2 | +21.4 | +21.14 |

The four means include 4/9, 9/18, 12/14 and 7/9 recorded cells with clear reversal. These are differences between group means. For the 5.4 → 12 mM swap the prediction spans +21.07 to +21.20 mV across the reported temperature range. This tests the steady voltage response to the prepared solution. The experiment supplies no local bath exchange time or reservoir-work measurement. In a separate apparatus, Koh et al. measured about 30 ms between 10% and 90% of the local concentration change with a tracer electrode 200 µm from the manifold. The Cells boundary changes at the scheduled time. [Randle et al., methods and results](https://pmc.ncbi.nlm.nih.gov/articles/PMC1907795/) · [Koh et al., Fig. 5](https://doi.org/10.1016/j.jneumeth.2011.04.023)

<a id="bath-recipe-order"></a>

**Engine finding for the bath-schedule owner.** The order of entries in one `formula_units_mM` object can change a valid dose from its requested amount to zero. The host adds each unit’s per-species contribution to a float64 running total. If a small positive term falls between a large positive term and its exact negative, it can round away before the target is built. Both orders pass the definition checks and run to completion. The compiled event then faithfully applies the rounded target. Lean proves order independence for arbitrary permutations over the reals. [Target construction](../src/cells/operators/bath_schedule.py#L229) · [Order and residual proofs](CellsProofs/Tissue/BathSchedule.lean#L42) · [Full-world reproducer](checks/bath_schedule.py#L118)

Each test uses three neutral formula units containing one, two or three copies of the same solute. In a 1 pL bath their contributions are `+A`, `+d` and `−A` in mM. Each input and product is exactly representable in float64. The expected dose is `d` fmol in either order.

| Starting bath (mM) | Opposing terms ±A (mM) | Intended dose d (fmol) | Booked as +A, −A, +d (fmol) | Booked as +A, +d, −A (fmol) |
| ---: | ---: | ---: | ---: | ---: |
| 0.0009765625 | 24 | 0.00048828125 | 0.00048828125 | 0.00048828125 |
| 0.0009765625 | 13,194,139,533,312 | 0.00048828125 | 0.00048828125 | **0** |
| 2⁻⁴⁹ | 24 | 2⁻⁴⁹ | 2⁻⁴⁹ | **0** |

The second row uses extreme cancelling inputs for an ordinary net dose. The third uses ±24 mM contributions to double a trace concentration. The exact rational sum and `math.fsum` both recover the intended result for these three-product examples. The full driver exits with status 1 on the ordering discrepancy. With `--controls-only` it checks the ordinary recipe, the four-switch bath and the K⁺ voltage shifts. All 12 new Lean theorem declarations built with the standard axioms. The 217 selected bath, reference and repository guard tests passed. [Reproducer](checks/bath_schedule.py)

## 20 November 2026 · Regulated channel availability and turnover rates

<a id="regulated-state-response"></a>

**A channel under a ligand pulse.** Both versions of `cells.species_regulated_availability` use the same regulatory state. At a held input, the state opens at rate `a = k_on × input` and closes at rate `b = k_off`. Lean proves that it stays in [0, 1], approaches its plateau without overshoot, and gives the same endpoint when a constant dose is subdivided. After complete washout it decays exponentially. With a positive closing rate, the rise time constant at any held dose equals the washout time constant times one minus the plateau. The optional Hill check uses the upstream activation and inhibition monotonicity theorems to show that adding basal availability preserves both response directions. [State and timing proofs](CellsProofs/Transport/RegulatedAvailability.lean#L25) · [Optional upstream check](checks/hill/Response.lean#L46) · [Engine state update](../src/cells/operators/species_regulated_availability.py#L1121)

Six compiled CPU runs on engine `e297e05feab76f1ef8295c83996b70de2ea09fa1` exercised `resolved_pump_composite@1` around `resolved_pump_tissue@3`. A neutral ligand started at 1 µM in a 1 pL cell, rose to 6.438 µM and washed down to 0.871 µM. Its regulatory state controlled a conducting K⁺ channel. At full step sizes of 1/512, 1/1024 and 1/2048 s, both versions followed the specified split update within 4.45 × 10⁻¹⁶ in state fraction. Against an independent continuous solution the maximum errors were 7.41 × 10⁻⁴, 1.83 × 10⁻⁴ and 4.55 × 10⁻⁵. Each halving cut the gate error about fourfold. The two versions also agreed on the final K⁺ transfer. In version 2 the recorded channel factor matched the state used for the inner step, and the public observation matched the refreshed state at the end. [Pulse, schedules and checks](checks/regulated_availability.py#L55) · [Independent integration](../validation/coupling/state_reference.py#L427)

**Calcium-dependent opening of rat SK2.** Hirschberg et al. measured absolute open probability at four calcium doses in one excised patch from a Xenopus oocyte. Search checked the figure readings. A Hill curve fitted to 0.6, 0.8 and 5 µM gave a ceiling of 0.816, apparent half-saturation of 0.728 µM and exponent 2.58. At the held-out 1 µM dose it predicted **0.566** against a measured **0.526**. Moving each of the three training readings by ±0.01 gave 0.543–0.589 across the eight corner fits. This range describes sensitivity to reading the figure. The 5 µM solution also shifted the recording voltage by about 11 mV. [Hirschberg et al., Fig. 1B](https://pmc.ncbi.nlm.nih.gov/articles/PMC2217120/#F1) · [Digitized values and calibration](checks/data/hirschberg1998_sk2.json)

In separate macropatches from the same expression system, six calcium jumps in two patches gave a washout time of **57.3 ± 11.1 ms** and a rise time of **4.1 ± 0.6 ms** (mean ± SD). We used the washout mean to fix the closing rate and held out the rise at 9.5 µM. If regulatory state equals absolute open probability and the patches share rates, the fitted plateau at that dose (0.815) requires a **10.63 ms** rise. The eight corner fits gave 9.76–11.34 ms at the same washout mean. Two Ca²⁺-buffered engine cells reproduced the calculated rise and washout to rounding, with a positive trace calcium concentration for the washout limit. The held-out rise is faster than this one-state prediction. Matched dose and timing measurements from the same patch would test the assumption that the parameters transfer. [Hirschberg et al., Fig. 13A](https://pmc.ncbi.nlm.nih.gov/articles/PMC2217120/#F13) · [Engine clamps and held-out predictions](checks/regulated_availability.py#L283)

<a id="regulated-turnover-routing"></a>

**Engine finding for the coupling and turnover owners.** Version 2 reads a routed production factor at the start of each target half-step. In the pulse run the second factor was recorded directly and both could be recovered from the reporter’s gross production. Reusing the first factor for the whole step missed up to 1.46 × 10⁻⁵ fmol at 1/512 s. Reading twice still gives first-order total production when the same turnover operator changes the regulator during each half-step. Both design notes describe these rate routes as second order. [How the composite supplies the rate](../src/cells/models/pump_composite.py#L1499) · [Turnover booking](../src/cells/operators/species_turnover.py#L246) · [Coupling design](../docs/INVENTORY_COUPLING_DESIGN.md#L690) · [Abundance design](../docs/ABUNDANCE_TO_FUNCTION_DESIGN.md#L254)

The counterexample uses ordinary rates. A 1 pL cell starts at 1 mM regulator and produces it at 1 fmol/s for one second. The same operator produces a second species at a scheduled 1 fmol/s, multiplied by the activating Hill factor with exponent 1, half-saturation 1 mM and zero basal activity. The instantaneous reporter rate is `(1 + t)/(2 + t)` fmol/s with time in seconds. Its exact one-second gain is `1 − log(3/2) = 0.5945348919` fmol. All four runs were accepted. Each stored gain agreed with its gross booking and matched the sum of the two left-endpoint samples per step within 1.12 × 10⁻¹⁶ fmol. [Exact reference and refinement proof](CellsProofs/Transport/RegulatedAvailability.lean#L138) · [Four compiled worlds](checks/regulated_availability.py#L215)

| Full step (s) | Reporter gain (fmol) | Absolute error (fmol) | Order from previous step size |
| ---: | ---: | ---: | ---: |
| 1/8 | 0.58928135 | 0.00525354 | — |
| 1/16 | 0.59191942 | 0.00261547 | 1.006 |
| 1/32 | 0.59322998 | 0.00130491 | 1.003 |
| 1/64 | 0.59388314 | 0.00065175 | 1.002 |

For target half-step width `h` over this one-second interval, Lean proves that halving every half-step increases the accumulated gain by **at least `h/36`** in the example’s units. That bound on successive grids rules out global second-order accuracy for this route. The design claim needs a qualification for sources changed by the target itself, or a centered evaluation for that case. The full driver emits the four gains and exits with status 1 on this revision. Its `--controls-only` run passes the pulse, factor timing and SK2 calculation. All 15 new core theorem declarations and the optional upstream check built on Lean 4.19. The 202 selected engine and guard tests passed. [Refinement bound](CellsProofs/Transport/RegulatedAvailability.lean#L160) · [Reproduce both comparisons](checks/regulated_availability.py)

## 20 November 2026 · Production and first-order clearance

<a id="scheduled-species-turnover"></a>

`cells.scheduled_species_turnover@1` admits constant production `P` (fmol/s) in a cell and first-order clearance `k` (s⁻¹) in a cell or finite outside pool. Lean proves that the step solves `dn/dt = P − kn`, preserves a positive pool, and books nonnegative production and clearance. At steady state, the pool stays fixed while both gross totals increase by `P × time`. Subdividing an interval with unchanged rates gives the same final amount and total clearance in exact arithmetic. [Lean theorems](CellsProofs/Chemistry/SpeciesTurnover.lean) · [Engine bookings](../src/cells/operators/species_turnover.py#L246)

**Ordinary rates.** On engine `54cb31957d48f488bddefcce7399ca4739dfbcea`, 144 cases on each of NumPy and compiled CPU agreed with a 60-digit calculation within 2.23 × 10⁻¹⁶ of the larger of the starting pool and gross production. Two `resolved_pump_composite@1` runs around `resolved_pump_tissue@3` used a 1 fmol cell and a 0.5 fmol finite outside pool. The cell spent half a second each at steady turnover, production alone, clearance alone and mixed rates. Two simultaneous cell clearances added. At the first switch the cell still held 1 fmol and had both produced and cleared 0.1875 fmol. Across all 26 stored rows at step sizes of 0.25 and 0.125 s, the largest error in any amount or gross booking was 1.12 × 10⁻¹⁶ fmol. Signed turnover work agreed with the change in ideal chemical free energy within 2.14 × 10⁻¹⁶ pJ. [Schedules and independent reference](checks/species_turnover.py#L62)

**Engine finding for the turnover owner.** A one-second run began at 1 fmol with a target of 2 fmol and two half-steps. At `k = 2⁵³ s⁻¹` and `P = 2k` in the corresponding fmol/s units, the runner accepted 2 fmol and booked 0.995667 pJ. Doubling both rates left the target unchanged. The runner then accepted **1 fmol and zero work**. The exact endpoint is `2 − exp(−k × 1 s)` fmol, which rounds to 2 in both cases. At the higher rate, each half-step's rounded gross production and clearance are equal and the engine uses their difference to move the pool. The net identity `(P/k − n) × (1 − exp(−kh))` recovers the 1 fmol change in the same float64 format. The stress case uses extreme turnover rates and a well-resolved pool. The full comparison exits with status 1 on this discrepancy. The ordinary controls pass with `--controls-only`. [State update](../src/cells/operators/species_turnover.py#L256) · [Net-change proof](CellsProofs/Chemistry/SpeciesTurnover.lean#L63) · [Reproducer](checks/species_turnover.py#L150)

**Measured protein clearance.** Dörrbaum et al. followed pulse-labeled GM130 and Lamin B1 in primary rat hippocampal neurons. We fitted each protein's day 0 and day 1 mean puncta count and held out the later dates from the same experiment. During the chase new labeled input is zero. The signal is a proxy for the surviving labeled cohort. These measurements leave total protein production and absolute pool size open. [Figure 2B and source workbook](https://elifesciences.org/articles/34202/figures#fig2) · [Per-group counts and provenance](checks/data/dorrbaum2018_protein_chase.json)

| Protein and chase day | Observed puncta per neuron, mean ± cell SD | Predicted from days 0 and 1 | With measured background |
| --- | ---: | ---: | ---: |
| GM130, day 2 | 4.00 ± 1.47 | 4.99 | 5.04 |
| GM130, day 3 | 3.31 ± 1.42 | 3.85 | 3.99 |
| Lamin B1, day 3 | 18.20 ± 6.36 | 16.58 | 16.84 |
| Lamin B1, day 7 | 11.62 ± 3.22 | 5.07 | 5.97 |

The raw early fits give `k = 0.2593 day⁻¹` for GM130 and `0.2964 day⁻¹` for Lamin B1. Fixing the background to the methionine-only control and refitting the same two days still underpredicts late Lamin B1. The SDs describe the spread across individual cells at each time. The comparison uses a proportional readout for the labeled cohort and supplies no calibration from puncta to fmol. [Reproduce the two fits](checks/species_turnover.py#L192)

**Independent physical check with positive input.** Riveros Lizana et al. metered CO₂ into four empty 980 L chambers for 60 minutes, then followed washout. The stated 20 L/min exhaust fixes `k = 20/980 min⁻¹`. The injected mixture and incoming air supply 0.33475 L CO₂/min during injection and 0.010 L/min afterward. These parameters and the 0.05 vol% baseline determine the predicted curve without fitting the outlet measurements. At the four actual sampling times nearest 30, 60, 90 and 120 minutes, the predicted mean outlet percentages were 0.793, 1.194, 0.672 and 0.387. The measured means were 0.826, 1.143, 0.644 and 0.318 vol%, with between-chamber SDs of 0.022, 0.033, 0.061 and 0.034. The calculation assumes that outlet concentration represents the well-mixed chamber. This calibration tests positive input and washout with known flow. The neuronal assay supplies the biological comparison. [Paper, Table 1 and Fig. 4](https://doi.org/10.3390/ani13162675) · [Measured outlet values and workbook locator](checks/data/lizana2023_chamber_recovery.json) · [Calculation at each chamber’s sampling time](checks/species_turnover.py#L222)

## 20 November 2026 · Saturable uptake from a finite extracellular pool

<a id="saturable-species-exchange"></a>

The import route of `cells.scheduled_species_exchange@1` moves neutral solute from a finite extracellular pool into its receiving cell. For starting amount `n`, remaining amount `q`, saturation amount `b = K_M × volume` and dose `d = area × V_max × time`, the integrated equation is `b log(n/q) + n − q = d`. Lean proves it has one positive solution for positive `n` and `b` and nonnegative dose. The cell gains exactly what the pool loses. The engine’s Newton initializer and every real-arithmetic iterate stay on the same side of the root. The absolute equation residual in fmol bounds the error in the remaining amount. [Lean proofs](CellsProofs/Transport/SpeciesExchange.lean) · [Engine solver](../src/cells/operators/species_exchange.py#L305)

On engine `b09b53f8583524a7c0b5526f3cd11ad4c33695ad`, 48 component cases on each of NumPy and compiled CPU covered three pool sizes, four saturation amounts per pool and four doses, including zero. The largest remaining-amount error against the 50-digit reference was 1.12 × 10⁻¹⁶ of the starting pool. In a separate near-depletion example with `b/n = 10⁻⁵` and `d/n = 0.9999`, the single eight-iteration solve refused. Dividing the same dose into 32 steps satisfied the guard and left 9.29514 × 10⁻⁸ fmol, within 2.75 × 10⁻¹⁷ fmol of the reference. [Reproduce all comparisons](checks/species_exchange.py) · [Independent Wright omega and high-precision reference](../validation/fr1/references/forms.py#L107)

**Two cells drawing on one pool.** With the same `K_M`, the exact continuous model allocates uptake in proportion to the two route capacities. Each successive exact route also depletes the shared pool by its own dose. The engine’s symmetric route ordering introduces a finite-step error in how much goes to each cell. Six `resolved_pump_composite@1` runs around `resolved_pump_tissue@3` used a 1 fmol initial pool and a 1:3 capacity ratio. After 0.5 s the exact pool was 0.16153054 fmol and cell 0’s exact gain was 0.20961737 fmol. Both route orders reproduced the pool within 1.39 × 10⁻¹⁶ fmol across all stored rows. Summed route work agreed with the endpoint chemical energy change to 1.06 × 10⁻¹⁵ pJ. [Ranked route stages](../src/cells/operators/species_exchange.py#L399)

| Steps over 0.5 s | Cell 0 gain error when its route runs first (fmol) | Cell 0 gain error when its route runs second (fmol) |
| ---: | ---: | ---: |
| 2 | −3.47 × 10⁻⁴ | +2.49 × 10⁻⁴ |
| 4 | −8.59 × 10⁻⁵ | +6.14 × 10⁻⁵ |
| 8 | −2.14 × 10⁻⁵ | +1.53 × 10⁻⁵ |

**Float64 at extreme depletion.** A one-step closed-pair test started with 1 fmol outside and progressively increased the dose. At a target of 6.3051 × 10⁻¹⁶ fmol remaining, the accepted world stored 6.6613 × 10⁻¹⁶ fmol. That is 5.65% high relative to the remainder and 3.56 × 10⁻¹⁷ fmol high in absolute terms. At a target of 3.1391 × 10⁻¹⁷ fmol both scalar half-step solves converged. The stored trial rounded to zero and the runner refused it. Near exhaustion, adjacent representable changes to this 1 fmol anchor are 1.1102 × 10⁻¹⁶ fmol apart. The scalar solver checks its logarithmic residual and the operator separately checks positivity after booking. [Stored amount and guard](../src/cells/operators/species_exchange.py#L363)

**Measured initial uptake.** Search located the zero-trans 3-O-methylglucose series in initially sugar-depleted human red cells. Using the 0.4 and 5 mM points for calibration gave `K_M = 1.19 mM` and a maximum rate of 151.0 µmol/L/min. The paper’s all-dose estimates were 1.4 ± 0.2 mM and 161 ± 10 µmol/L/min. The predictions below are the zero-duration rate of the actual Cells uptake kernel. The experiment used 30 s uptake on ice. [Sage and Carruthers, Fig. 2A](https://doi.org/10.1152/ajpcell.00044.2014) · [Primary figure](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/e148/4024712/0ccab68c1842/zh00091474890002.jpg) · [Digitized inputs](checks/data/sage2014_zero_trans.json)

| Held-out concentration (mM) | Measured rate ± SE (µmol/L/min) | Predicted rate (µmol/L/min) |
| ---: | ---: | ---: |
| 0.1 | 11, error bar unresolved | 11.7 |
| 0.8 | 60 ± 4 | 60.7 |
| 1.0 | 60 ± 8 | 69.0 |
| 3.0 | 117 ± 5 | 108.1 |

The four points were held out of this two-point fit within one study. The error bars are from three independent experiments performed in triplicate. Figure-reading precision is about ±1 µmol/L/min and ±0.02 mM. At 3 mM, varying both calibration rates by one plotted SE gives predictions from 100.8 to 115.5 µmol/L/min. This is a calibration sensitivity range. The volume underlying the published rate unit is unspecified. The series tests initial concentration dependence. Later red-cell equilibration, reverse transport and a measured finite-bath depletion trajectory remain outside this comparison.

All 12 new theorem declarations build with the standard Lean axioms. The 106 exchange and repository guard tests passed. Test collection returned the same 20,556 IDs and the same five errors from unavailable archived inputs before and after this change.

## 20 November 2026 · Site occupancy, electrode pulses and mixed-ion reversal

The comparisons below ran on CPU in float64 with Cells main at `b9d6452dff1cd0a1d5d3664e0a81b00ce988bfbc`. The two operators ran in `resolved_pump_composite@1` around `resolved_pump_tissue@3`. The mixed-ion membrane ran in `resolved_pump_tissue@3`.

<a id="site-occupancy-stages"></a>

**Two populations sharing a finite ligand pool.** Each site is free or bound. Binding consumes free ligand, release returns it, and internalisation delivers cargo to the cell and frees the site. Lean proves that an admitted SSPRK(3,3) half-step preserves each population’s capacity and keeps both counts nonnegative. The stage limit is ½ on the total fractional loss from each site or pool. In exact arithmetic a pool starting at `y > 0` retains at least `29y/48` at the end of the half-step. The proof allows gains to depend on the other pools and sites. [Lean proof](CellsProofs/Chemistry/SiteOccupancy.lean) · [Engine stages and guard](../src/cells/operators/site_occupancy.py#L812) · [Reproduce](checks/site_occupancy.py)

In a 40 ms `resolved_pump_composite@1` run, both populations gained bound ligand while the first also delivered cargo into the cell. Free plus bound matched capacity on every stored row, and the largest discrepancy in total ligand across the outside pool, sites and cell was 2.17 × 10⁻¹⁹ fmol. Halving the step from 5 to 2.5 ms reduced maximum final error against an independent DOP853 solution from 5.59 × 10⁻⁹ to 6.77 × 10⁻¹⁰ fmol, a factor of 8.26. In a separate competition case, each population alone passed with a load of 0.300. Together they reached 0.600 and the operator refused that half-step.

<a id="electrode-pulse-ledgers"></a>

**Electrode charge and work.** An electrode delivers charge `Ih × Σf`, where the carrier fractions are `f`. Lean proves equality to `Ih` at exact normalization and bounds the relative discrepancy by the fraction-sum tolerance for either polarity. In a one-cell, one-patch world held against a +25 mV bath, the test applies +1 pA for 2 ms followed by −1 pA for 2 ms, with passive current and pumps closed. It checks each supplied and removed species, the opposite image charge on the clamp, and the source and clamp work against a 60-digit ideal-solution and capacitor calculation. For the nominal 0.4912/0.5088 mixture, the booked charge was +2 fC on the first pulse, clamp work was −5.0000 × 10⁻⁵ pJ and source work was −3.34077 × 10⁻⁵ pJ. The reverse pulse undid the signed work and charge. The half-and-half control also passed. [Lean proof](CellsProofs/Tissue/CurrentInjection.lean) · [Engine booking](../src/cells/operators/current_injection.py#L168) · [Reproduce](checks/current_injection.py)

**Engine contract detail for review.** The parser admits a fraction sum within 10⁻⁹ of one and uses the declared values directly. With 0.4912 and 0.5088000005 the runner accepted the pulse and booked 2.000000001 fC for the nominal 2 fC. The ion and work ledgers agreed with the actual delivery. The exact-charge wording in the module would be accurate with an explicit normalization condition. [Definition check](../src/cells/operators/current_injection.py#L107)

<a id="mixed-membrane-reversal"></a>

**One Na⁺/K⁺/Cl⁻ membrane.** For fixed concentrations and permeabilities, Lean factors the sum of the three signed currents and proves that its unique analytic zero is the GHK voltage. Chloride contributes its inside concentration to the numerator and its outside concentration to the denominator. The existing single-ion proof supplies the Bernoulli identity. The engine’s real-arithmetic evaluator agrees at zero and outside its near-zero polynomial interval. The table includes a numerical test inside that interval. Outward electrical current is positive. [Lean proof](CellsProofs/Transport/MixedMembrane.lean) · [Cells membrane-current sum](../src/cells/models/surface_pump_v3.py#L874) · [Driver and independent current calculation](checks/mixed_membrane.py)

| Relative permeabilities Na/K/Cl | Analytic reversal (mV) | Outward Na (pA) | Outward K (pA) | Outward Cl (pA) |
| --- | ---: | ---: | ---: | ---: |
| 0.1 / 1 / 0.4 | −47.168248 | −0.557437 | +0.491856 | +0.065581 |
| 4 / 1 / 0.5 | +20.168659 | −5.327922 | +3.505212 | +1.822710 |
| 2 / 1 / 1 | 0 | −4.672666 | +2.336333 | +2.336333 |
| 2.00002 / 1 / 1 | +0.000210 | −4.672690 | +2.336344 | +2.336346 |

The roots of the actual `resolved_pump_tissue@3` current agreed with the formula within 2 × 10⁻¹⁵ V. The maximum absolute total at the four analytic roots was 1.68 × 10⁻²⁷ A. All three currents were also checked at ±5 mV around each root. In the first case their signed material transfers through two compiled steps agreed with the initial directions and magnitudes.

Search verified resting squid-axon measurements against the original scan of Hodgkin and Katz. For two potassium-enriched artificial seawater solutions (B and C) and a diluted seawater solution (E), the Cells reversals shifted by **+2.10, +4.03 and −1.58 mV**. The observed mean shifts were **+2, +4 and −2 mV**, converted to inside-minus-outside. We used the authors’ resting permeability ratios and a temperature of 21 °C from their Table 3. Table 7 gives rounded mean shifts without row-specific temperatures or uncertainties. The authors selected those ratios using their observations. This reconstructs a measured voltage response and leaves the three separate biological currents open. [Original Table 7](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/5941/1392331/376be7ea1f34/jphysiol01475-0080.png) · [Hodgkin and Katz](https://doi.org/10.1113/jphysiol.1949.sp004310) · [Inputs and sign convention](checks/data/hodgkin_katz1949_rest.json)

<a id="smct1-independent-propionate"></a>

**Independent human SMCT1 dose response.** Search found a second propionate-current series at −50 mV. Using the same two nominal calibration doses (100 and 1,000 µM) on Paroder’s own current scale gives an amplitude of 38.20 nA and half-saturation of 140.2 µM. At the nearest measured dose to 250 µM, nominally 200 µM, the prediction was **22.45 nA** and the symbol read **22.6 nA**. Varying the two calibration readings by ±0.6 nA gave 21.77–23.13 nA at fixed nominal doses. The horizontal reading uncertainty at low doses is about ±15 µM. The figure caption gives n = 3 for the kinetic analysis. How the symbols aggregate the recordings and the pointwise uncertainty are unspecified. Paroder reports half-saturation of 162 ± 26 µM. Separately, Coady reports 128 ± 4 µM (SEM, n = 9) at −50 mV. These measurements support saturation on a similar concentration scale. A direct replication of Miyauchi’s 17.8 nA residual requires a measured 250 µM point with biological uncertainty. [Paroder et al., Fig. 3C](https://doi.org/10.1073/pnas.0602365103) · [Digitized symbols](checks/data/paroder2006_propionate.json) · [Coady et al., Fig. 3A](https://doi.org/10.1113/jphysiol.2004.063859) · [Miyauchi et al., Fig. 2A](https://doi.org/10.1074/jbc.C400059200)

<a id="six-numerical-retests"></a>

**Retest of the six recorded numerical failures on main.** The original inputs and earlier results remain in their pinned claim records. Each row below includes the ordinary controls and the original stress case.

| Claim | Controls | Stress case on main |
| --- | --- | --- |
| [Inward rectifier](checks/inward_rectifier.py) | 360 current and derivative comparisons passed | **Passed.** All three equivalent normalizations delivered 0.5520533 pA and the same one-step transfer and heat after the [owner’s fix](https://github.com/Eidosoma/Cells/commit/21592c3b). NumPy emitted an overflow warning when testing which evaluation branch to use. |
| [Membrane insertion, both versions](checks/membrane_insertion.py) | Six ordinary capacitance ratios passed per version | At ΔC/C = 1.7 × 10¹⁶ both refused. The expected heat was +0.0516031 pJ and the booking gave −0.0430370 pJ. Substituting heat alone still failed the electrode ledger. Substituting heat and image charge passed. |
| [GARD pair heat](checks/gard_catalysis.py) | Ordinary rate and replay controls passed | Both high-contrast self-catalysis cases still refused. The larger reported 0.693147 kT for an exact zero heat. |
| [Assembly transition state](checks/assembly_kinetics.py) | Both ordinary clocks passed | Opposed contacts still gave zero events at an expected rate of 2.06115 s⁻¹. The other stress case kept four events with a relative rate error of 2.00 × 10⁻⁸. |
| [Potassium–anion symport](checks/potassium_anion_symport.py) | Ordinary refinement and finite-product controls passed | The earlier wrong-direction step remained guarded. At the 2⁻⁵¹⁰ outside scale, affinity and heat still overflowed. |
| [Eight-state sodium–anion transporter](checks/sodium_anion_diagram.py) | The stationary solve, dose and tissue checks passed | At 10⁻³⁰² fmol/s capacity, edge and reverse diagnostics remained 100 times their reference values in NumPy and compiled CPU. The material rate agreed. |

The 12 new public theorems build with warnings as errors. The operator, passive-route and repository guard tests passed (165 tests). Collection on the shared checkout rose from 20,555 to 20,556 tests when the engine lane landed its cytochrome-c test. Both collections reported the same five missing archived inputs.

## 20 November 2026 · Eight-state sodium–anion cotransport

**Engine finding for the transporter owner.** On revision `b9da010327ce52327feb86e07e76d823e2202d96`, the diagnostic probe overreported both edge turnover and reverse cycle flux by a factor of 100 at a positive capacity of 10⁻³⁰² fmol/s and full availability. The mode rate and the anion row agreed with the independent 50-digit master equation. The probe floors capacity × availability at 10⁻³⁰⁰ when counting carriers for these two diagnostic fields. The mode evaluator takes the logs of both positive factors separately. The discrepancy reproduced in NumPy and compiled CPU float64, with all four reported rates above the smallest normal float64 value. This affected the readout at an extreme capacity. [Probe normalization](../src/cells/kinds/transporter.py#L2288) · [Mode normalization](../src/cells/kinds/transporter.py#L1776) · [Reproducer](checks/sodium_anion_diagram.py#L227)

| Declared capacity (fmol/s) | Material cycle flux (fmol/s) | First edge flux in probe (fmol/s) | Probe consistency |
| ---: | ---: | ---: | --- |
| 10⁻²⁹⁹ | 7.09691 × 10⁻³⁰² | 7.09691 × 10⁻³⁰² | Passed |
| 10⁻³⁰⁰ | 7.09691 × 10⁻³⁰³ | 7.09691 × 10⁻³⁰³ | Passed |
| 10⁻³⁰² | 7.09691 × 10⁻³⁰⁵ | 7.09691 × 10⁻³⁰³ | Failed |
| 0 | 0 | 0 | Passed |

**Lean proofs.** On a ring, deleting any one transition leaves a tree directed towards a chosen carrier state. Normalizing the sums of tree weights gives positive state occupancies that sum to one. Every edge carries the same net flux. With exact detailed balance, the eight-state flux equals the host’s thermodynamic cycle rate and has the same stall voltage as the two-sodium factored carrier. The proof also gives the residual when declared rates satisfy detailed balance only to a tolerance. At stall the slope of net flux with respect to dimensionless voltage is minus the forward one-way flux. The 12 new theorems use the standard Lean axioms. [Proofs](CellsProofs/Transport/SodiumAnionDiagram.lean) · [Eight ordered transitions](../src/cells/laws/cycles/na2_anion_symport_diagram.py#L67) · [Earlier two-sodium result](claims/sodium-anion-symport.md)

**Engine comparison.** Sixty compiled CPU cases covered two allocations of the electrical work, both membrane orientations, five voltages around stall and three route availabilities. Against a 50-digit stationary master equation, the maximum absolute occupancy error was 1.22 × 10⁻¹⁵ and the maximum relative stall-slope error was 3.33 × 10⁻¹⁵. Eighteen further dose cases at −50 and −150 mV spanned both sides of half-saturation and matched the proven response within 6.3 × 10⁻¹⁵ relative. A two-step `resolved_pump_tissue@3` run imported 7.38045 × 10⁻¹⁰ fmol of sodium and 3.69022 × 10⁻¹⁰ fmol of anion, booked 4.29798 × 10⁻⁹ pJ of heat, and reported zero global charge residual. [Driver and inputs](checks/sodium_anion_diagram.py) · [Independent master-equation solve](../tests/unit/test_cycle_forms.py#L314)

**Biological dose response from Search.** Only one forward transition binds external anion. For the detailed-balanced cycle at fixed voltage, sodium and internal substrate, subtracting the zero-substrate limiting current gives exactly `A x / (K + x)` for positive external substrate concentration x. In a representative human SMCT1 oocyte recording, we used the 100 and 1,000 µM propionate points at −50 mV to fit A = 395.5 nA and K = 129.9 µM. The paper reports 127 ± 14 µM. These are effective parameters of a concentration curve. The microscopic rate constants remain undetermined. [Miyauchi et al., Fig. 2A](https://doi.org/10.1074/jbc.C400059200) · [Original figure](https://ars.els-cdn.com/content/image/1-s2.0-S0021925819639839-gr2.jpg) · [Digitized inputs](checks/data/miyauchi2004_propionate.json)

| Held-out propionate (µM) | Observed inward magnitude (nA) | Predicted (nA) | Prediction range from reading the two calibration points to ±5 nA |
| ---: | ---: | ---: | ---: |
| 50 | 97 | 109.9 | 105.1–114.9 |
| 250 | 278 | 260.2 | 254.6–265.9 |
| 500 | 324 | 313.9 | 308.5–319.3 |
| 2,500 | 371 | 375.9 | 368.3–383.8 |

At 250 µM the 17.8 nA discrepancy exceeded the estimated reading precision even after varying both calibration points. The series represents one oocyte with no pointwise biological uncertainties. A separate lactate experiment gave about −0.68 and −1.40 µA at −50 and −150 mV after subtraction of the substrate-free trace. Its 2.06-fold change is a reference for voltage kinetics. The internal activities and transition parameters needed for a preparation-specific prediction remain open. [Coady et al., Fig. 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC1965447/#fig5) · [Voltage inputs](checks/data/coady2007_lactate_voltage.json)

The full comparison took 19 seconds on four CPU cores and exits with status 1 for the diagnostic discrepancy. Its ordinary controls passed separately. The 35 diagram, cycle-form and law-registry tests and the 82 repository guard tests passed. Before and after collection returned the same 20,555 test IDs and the same five errors from unavailable archived inputs.

## 20 November 2026 · Charged constant-field permeation

**Lean and engine.** Nine theorems cover the signed-valence Nernst reversal and nonnegative heat for the analytic flux, the exact change in flux when either compartment gains material at fixed voltage, and the voltage response of the engine’s two-branch evaluator. With equal concentrations its electrical current is linear in voltage. With unequal concentrations its slope lies between the lower and higher concentrations times the common factor APm(zF)²/(RT). The derivative proof excludes the two branch-switch voltages. The finite-interval bound applies when the interval stays within one branch. All nine theorems use the standard Lean axioms. [Proofs](CellsProofs/Transport/ChargedPermeation.lean) · [Engine law](../src/cells/laws/routes/constant_field_permeation.py#L56) · [Earlier near-reversal analysis](claims/proton-leak.md)

At engine revision `239ab8cd23ecd41048fb89404bd5ba17e89c35c4`, 360 CPU float64 component evaluations covered valences −2, −1, +1 and +2, closed and partly open routes, both sides of reversal and both sides of the Bernoulli switch. Against 60-digit flux, heat and derivatives, maximum absolute errors were 1.14 × 10⁻¹³ fmol/s, 3.64 × 10⁻¹² pJ/s and 3.02 × 10⁻¹⁸ S in differential conductance. The engine’s maximum-concentration conductance and its two fixed-voltage material coefficients also matched the reference. [Driver and inputs](checks/charged_permeation.py) · [Host stage terms](../src/cells/kinds/passive_routes.py#L780)

**Tissue comparison.** A single permeable contact joined a finite cell and outside compartment in `resolved_pump_tissue@3`. One signed transfer changes both amounts and the capacitor voltage. DOP853 and Radau integrated this independent two-variable system for transfer and heat. In an initial 32-step anion run the heat error was 0.0543% against a 0.05% comparison tolerance. At 64 and 128 steps the original tolerance passed for both valences. Halving the step reduced the errors in transfer, heat and final voltage by factors of 4.03–4.05. Both amount ledgers matched the signed transfer, and the largest reported global charge residual was 4.34 × 10⁻³¹ C. The four-run comparison took 26 seconds on four CPU cores. [Finite-pair fixture](../tests/unit/test_passive_routes_kind.py#L294) · [Reference and ledger checks](checks/charged_permeation.py)

| Ion valence | Inward transfer at 8 ms, engine / reference (fmol) | Heat, engine / reference (pJ) | Final voltage, engine / reference (mV) |
| --- | ---: | ---: | ---: |
| −1 | −9.43689 × 10⁻⁶ / −9.43696 × 10⁻⁶ | 4.23061 × 10⁻⁵ / 4.23075 × 10⁻⁵ | −40.87419 / −40.87412 |
| +2 | 6.43988 × 10⁻⁶ / 6.43997 × 10⁻⁶ | 3.33351 × 10⁻⁵ / 3.33371 × 10⁻⁵ | −37.55232 / −37.55215 |

**Biological measurements from Search.** We fitted one permeability per preparation at one voltage, then evaluated the same law at a second voltage. These are retrospective checks within each experiment.

| Preparation | Calibration | Held-out observation | Cells prediction |
| --- | --- | --- | --- |
| DIDS-treated human red cells, chloride, 23 °C | −3.60 ± 0.37 mA/g Hb at −103 ± 6 mV. The fitted rate was 4.38 × 10⁻⁵ s⁻¹ per unit cell-water volume. | −1.17 ± 0.13 mA/g Hb at −59 ± 8 mV (mean ± plotted SD, five donor series) | −1.97 mA/g Hb. Varying the digitized input means by their reading precision gave −2.09 to −1.86 mA/g Hb. [Freedman and Novak, Figs. 5–6 and Table I](https://doi.org/10.1085/jgp.109.2.201) · [Inputs](checks/data/freedman1997_chloride.json) |
| Voltage-clamped planar bilayer, potassium, 150/15 mM KCl, same light state | +44.5 nA at +110 mV | Approximately −13.5 nA at −110 mV. Interpolated reversal −59.8 mV. | −3.84 nA and −59.16 mV at an assumed 25 °C. At 20–30 °C the predicted current spans −3.88 to −3.80 nA. [Pfeffermann et al., Fig. 2c](https://doi.org/10.1039/D5NR04234H) · [Inputs](checks/data/pfeffermann2026_potassium.json) |

The red-cell current was inferred from shrinkage and the voltage from a parallel pH assay. The concentration ratio 150/101 limits the constant-permeability local slope ratio to 1.49 in the smooth branches. The ratio of the authors’ reported mean slope conductances was 3.67. Donor-level covariance is unavailable. The bilayer used commanded voltages and recorded currents directly. We estimate a figure-reading precision of about 1 nA. The measurement temperature and point uncertainties are unspecified. The potassium reversal agrees closely, while both held-out current magnitudes differ from the fixed-permeability predictions. Neither study measures the route heat. [Chloride study](https://doi.org/10.1085/jgp.109.2.201) · [Potassium study](https://doi.org/10.1039/D5NR04234H)

All 26 passive-route and law-registry tests and 82 repository guard tests passed. Before and after collection returned the same 20,555 test IDs and the same five errors from unavailable archived inputs.

## 20 November 2026 · Osmotic water and potassium–anion transport

**The earlier wrong-direction step is now refused.** On engine revision `93fc8c2cd217dbac9c2f6381d201f5acdb020265`, the original 10 ms fixed-volume reproducer gave a potassium–anion step bound of 3.761 against the limit of 1. The same step with water enabled was also refused by the cotransporter. The earlier bound was 0.221. The 32- and 64-step controls completed in both worlds. The separate component check still produced infinite affinity and heat at the extreme 2⁻⁵¹⁰ mM input, with finite 60-digit reference values. [Original comparison](#19-november-2026--potassium-and-anion-cotransport) · [Current finite-outside bound and its scope](../src/cells/operators/k_anion_symport.py#L173) · [Fixed-volume reproducer](checks/potassium_anion_symport.py)

**Water proofs.** At fixed solute amounts, differentiating the mixing and elastic free energy in pJ with respect to volume in pL gives the water potential in Pa divided by 1,000. Its pressure slope is K/Vref + RT N/V². The outward flow dissipates nonnegative heat, and for a held bath the remaining energy rate equals its supplied-water work. For one finite membrane, the Lean proof gives the exact Heun transfer using the pressure changes between the starting and predictor volumes. If the initial volume at each end is at most four times its positive predictor volume, the engine's 0.05 relaxation bound preserves the initial flow direction over that half-step. The default 0.5–2 Vref window satisfies this condition. The proof also gives the osmometric equilibrium and the effect of one outward 1:1 cotransport cycle on the two osmotic pressures. These 15 theorems use the standard Lean axioms. [Proofs](CellsProofs/Transport/OsmoticWater.lean) · [Water step](../src/cells/operators/osmotic_water.py#L211) · [Endpoint ledgers](../src/cells/operators/osmotic_water.py#L255)

**Changing-volume comparison.** The CPU float64 runner for `resolved_pump_composite@1` used its `resolved_pump_tissue@3` inner model, one finite cell, one finite outside compartment, and the water and K–anion operators. An independent ODE advances two signed transfers. Each outward cycle removes two cell osmoles and adds two outside. Water changes both concentrations and the carrier's activation. DOP853 and Radau agreed to 5 × 10⁻¹⁰ relative plus 5 × 10⁻¹⁵ absolute for the two transfers and two heats. Halving the engine step reduced the errors in all four quantities by factors of 4.00–4.11. [Driver and inputs](checks/osmotic_water.py) · [Water rate](../src/cells/operators/osmotic_water.py#L148) · [Carrier rate](../src/cells/laws/routes/k_anion_symport.py#L66)

| Case | Steps and elapsed time | Engine / reference outward water (pL) | Engine / reference outward K–anion cycles (fmol) |
| --- | --- | ---: | ---: |
| Ordinary pair | 32 over 200 ms | −0.006454647 / −0.006454635 | 0.7260321 / 0.7260354 |
| Near carrier stall | 64 over 10 ms | 0.0002123253952 / 0.0002123253953 | 0.00007233328 / 0.00007235229 |
| Water alone | 32 over 200 ms | −0.006870671 / −0.006870672 | 0 / 0 |

All five accepted runs preserved the two ion inventories and charge to the reported global precision. The largest global water residual was 2.17 × 10⁻¹⁹ pL. A separate water-only input gave dt × water rate = 0.0870 and was refused against the 0.05 limit. The coupled check took 32 s on four CPU cores. The 56 water tests, 10 cotransport tests and 82 repository guard tests passed. Before and after test discovery recorded identical sets of 20,555 test IDs and the same five collection errors from unavailable archived run inputs. [Water component tests](../tests/unit/test_osmotic_water.py) · [Held-bath osmometer and ledger tests](../tests/unit/test_surface_pump_water.py#L199)

**Biological measurements from Search.** These are retrospective comparisons. Each row below uses its own calibration. The two equilibrium studies probe the water potential, while a pressure clamp probes the initial flow. [Reproduce the comparisons](checks/osmometry.py)

| Preparation and calibration | Measurement held out from calibration | Cells prediction |
| --- | --- | --- |
| DOPC vesicles, 25 ± 1 °C. The 1.7% swelling at 96 mM external glucose sets an effective K of 52.8 kPa. | 2.6 ± 0.1% swelling at 95 mM (17 vesicles) | 2.568%. Zero stiffness gives 3.158%. The paper leaves the statistic for ±0.1 unspecified. [Shibly et al., Fig. 2B](https://doi.org/10.1016/j.bpj.2016.09.043) · [Inputs](checks/data/shibly2016_swelling.json) |
| Resealed human red-cell ghosts, 37 °C. The 126 mOsm/L measurement and 1.5 fL inactive volume set 20.223 fmol of trapped osmoles. | 109.0 ± 1.0 fL at 184 mOsm/L and 95.2 ± 0.9 fL at 211 mOsm/L (SD) | 111.41 and 97.34 fL. The ideal law overpredicted each of the five held-out means by 0.70–2.41 fL. [Kwant and Seeman, Table II](https://doi.org/10.1085/jgp.55.2.208) · [Inputs](checks/data/kwant1970_osmometry.json) |
| Intact human red cells, 33 fL inactive volume and a separate 333 mOsm/L calibration. | 111.5 ± 1.2 fL at 184 mOsm/L (SD) | 122.58 fL. The zero-stiffness ideal-water model overpredicted swelling here by 11.08 fL. [Kwant and Seeman, Table I](https://doi.org/10.1085/jgp.55.2.208) |
| One *Chara* internode, 23 ± 2 °C. A −0.370 bar step and +5.1 nL/s inward flow set the conductance. | −5.3 nL/s inward after a +0.350 bar step | −4.82 nL/s. The second baseline was 0.060 bar lower. The individual slope uncertainties are unavailable. [Wendler and Zimmermann, Fig. 2A](https://doi.org/10.1104/pp.69.5.998) · [Inputs](checks/data/wendler1982_pressure.json) |

The vesicle fit applies to small strains over this concentration interval. The intact-cell volume discrepancy leaves room for mechanics, nonideal solutes and uncertainty in inactive volume.

**Paired water and solute measurements.** Search also identified trout red cells with measured water, K, Cl, Na and taurine content from the initial swelling to 60 min in a 215 mOsm/kg bath. Dividing the reported change in total osmoles by the bath osmolality reproduces the authors' conditional ideal-water calculation. The sodium bath gives −0.375 g water per g dry cell solids, against −0.37 ± 0.02 measured (21 experiments, SEM). Replacing external sodium with potassium gives +0.078 against +0.06 ± 0.02 (three experiments). The printed sodium-bath species means sum to −81.07 µmol/g and the table's reported total is −80.69 µmol/g. Either gives −0.38 g/g to the paper's precision. The ion and taurine measurements constrain the total osmolyte change. Isolating K–anion cotransporter kinetics requires a pathway-specific measurement. [Guizouarn et al., Fig. 1 and Table 1](https://doi.org/10.1111/j.1469-7793.2000.t01-1-00147.x) · [Measured inputs](checks/data/guizouarn2000_water_solutes.json) · [Calculation](checks/osmometry.py)

For a time-course comparison, a separate trout study measured water, K, Na and Cl at matched times through 90 min. It inferred taurine from the osmotic balance. Its ion and water traces can therefore test the timing of a future model fit, while the earlier study supplies an independently assayed taurine endpoint. [Maxime, Fig. 1 and Table 1](https://doi.org/10.33594/000000440)

## 19 November 2026 · Potassium and anion cotransport

**Engine finding for the operators owner.** The `k_anion_symport_mass_action@1` step-size check can admit a step that transports both ions in the wrong direction. The normal CPU float64 runner for `resolved_pump_composite@1` completed a 10 ms step with 2.141 × 10⁻⁶ fmol **inward**. The exact trajectory gives 0.867 × 10⁻⁶ fmol **outward**. The reported global material and charge errors were both zero. [Reproducer](checks/potassium_anion_symport.py) · [Operator step check](../src/cells/operators/k_anion_symport.py#L252) · [Proof](CellsProofs/Transport/PotassiumAnionSymport.lean)

The fixture has one cell and one finite outside compartment, each 1 pL, with water and other membrane transfers disabled. One cycle moves one K⁺ and one monovalent anion. The inside concentrations were 4 and 4 mM. The outside concentrations were 128 and 0.125 − 2⁻²⁰ mM. The capacity was 2.5 fmol/(s mM²), availability was one, and the cell was at its set volume. These inputs test the integration near equilibrium. [World definition](checks/potassium_anion_symport.py#L65)

For equal fixed volumes, let D be the initial inside product minus the outside product, S the sum of **all four** starting concentrations, V the common volume and k the active rate scale. The outward extent is V(D/S)(1 − exp(−λt)), with λ = kS/V. The engine bounds the rate using the inside concentration sum and the largest allowed volume factor. In this example it obtained h × bound = 0.221, below the limit of 1, while hλ = 3.403. On this linear problem the explicit ARS(2,2,2) stages give hJ₀(1 − hλ/2), which reverses sign when hλ exceeds 2. The correction belongs in the step-size bound for finite outside compartments. The proof also gives the dependence on each volume when the two volumes differ. [Rate used in the bound](../src/cells/operators/k_anion_symport.py#L152) · [Tableau](../src/cells/numerics/surface_imex.py#L52) · [Applied transfer and heat](../src/cells/models/surface_pump_v3.py#L1436)

| Steps over the same 10 ms | Booked outward transfer (fmol) | Exact outward transfer (fmol) |
| ---: | ---: | ---: |
| 1 | −2.1409988 × 10⁻⁶ | +8.6691746 × 10⁻⁷ |
| 32 | +8.6670944 × 10⁻⁷ | +8.6691746 × 10⁻⁷ |
| 64 | +8.6686762 × 10⁻⁷ | +8.6691746 × 10⁻⁷ |

The 32- and 64-step runs converged with an error reduction of 4.17. An ordinary 20-step world agreed with the independent tableau calculation, and 27 component cases agreed with the 60-digit rate, affinity, activation and heat calculations. A separate **component-only** check found overflow in the concentration-product quotient. With 16 mM for both inside ions and 2⁻⁵¹⁰ mM for both outside ions, both products are normal float64 numbers. The domain check accepts them, but the kernel returns infinite affinity and heat. The reference gives 1.83660 × 10⁶ J/mol and 4701.69 pJ/s. The scale of this second case is far outside physiological concentrations. [Range check](checks/potassium_anion_symport.py#L44) · [Kernel](../src/cells/laws/routes/k_anion_symport.py#L79)

**Biological measurements.** Search checked the original erythrocyte studies. In rabbit red cells the measured outward K:Cl flux ratio was 1.12 ± 0.26 (SD, five preparations), consistent with the 1:1 booking. In sheep red cells with pH and volume clamped, normalized reversal versus chloride ratio had fitted slopes of 1.12 and 1.08 at normal and low internal magnesium. Cells predicts 1. The study used Rb for inward flux and reported no uncertainty for the slopes. Earlier swollen sheep cells gave apparent reversal near 24 mM external Rb at 37 °C, against about 12 mM from equal products. That assay used chloride medium without a chloride-minus-nitrate subtraction, leaving the contribution of other K fluxes unresolved. Human red-cell swelling measurements used one-way K influx and leave the instantaneous exponential law for net flux open. [Jennings and Adame, Fig. 5](https://pubmed.ncbi.nlm.nih.gov/11502559/) · [Lauf and Adragna, Fig. 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC2229324/) · [Reversal data](checks/data/lauf1996_kcc_reversal.json) · [Delpire and Lauf, Fig. 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC2216477/) · [Kaji, Fig. 1 and Table I](https://pmc.ncbi.nlm.nih.gov/articles/PMC2228857/)

```json
{
  "engine_revision": "d6532edeb1bb06127ddf398adb23ab41b2f396c7",
  "model": "resolved_pump_composite@1", "operator": "k_anion_symport_mass_action@1",
  "backend": "cpu", "dtype": "float64", "component_cases": 27,
  "near_stall_steps": [1, 32, 64], "duration_s": 0.01,
  "reference_outward_fmol": 8.669174564376788e-7,
  "booked_outward_fmol": [-2.140998803980456e-6, 8.667094436883358e-7, 8.668676212784617e-7],
  "full_exit": 1, "controls_only_exit": 0
}
```

## 19 November 2026 · Law and evidence review

We rebuilt all 22 Cells Lean modules from source into an empty output directory using the pinned Lean 4.19.0 compiler and compiled Mathlib dependencies. All 153 distinct theorems named in the register resolved in their declared modules. Lean reported only `propext`, `Classical.choice` and `Quot.sound` as transitive axioms. The optional `grn-lean` Hill proofs and ATOMS Lab dimensional check also compiled. The live inventory contains 30 laws and 24 operators. Direct claims cover all 30 laws and three operators. Each claim gives the property and assumptions that were proved. [Claim register](claims.json) · [Registry coverage](COVERAGE.md) · [Theorem check](scripts/CheckClaims.lean)

The 20 registered engine comparisons ran on CPU float64 with `resolved_pump_tissue@3`, `resolved_pump_composite@1` and both versions of `cells.assembly_lineages` (1 and 2). Sixteen passed. All four recorded failures reproduced, with the following outcomes.

| Comparison | Result on this engine revision |
| --- | --- |
| [Membrane insertion](checks/membrane_insertion.py) | Both versions rejected a valid step with expected heat 0.0516031 pJ. Substituting the one-patch heat alone still failed. Substituting both heat and image charge completed the step. |
| [GARD catalysis](checks/gard_catalysis.py) | Two extreme catalyst ratios broke forward/reverse agreement. The ledger refused both steps. |
| [Transition-state catalysis](checks/assembly_kinetics.py) | The two correct rates were 2.06115 s⁻¹. Both computed rates were zero, and the world reported inert with zero events. |
| [Inward rectification](checks/inward_rectifier.py) | An equivalent conductance normalization produced a finite reference current of 0.552053 pA. The engine refused it at initialization. |

The separate BIO-002 reference calculation reproduced the +3.41 mV held-out C3 error and its not-assessable biological verdict. All 170 comparison links resolved to files and, where specified, lines or headings at their recorded revisions. [BIO-002 reference](../reports/BIO002_CONDITIONED_VOLTAGE.md) · [Comparison drivers and pinned records](claims.json)

Search independently checked all six measurement files in `checks/data/`, the priority channel comparisons and the PGI worksheet, and spot-checked the pump and RPTEC results. The evidence corrections below preserve the existing biological verdicts.

- Coady used sodium steps of 96 to 48 and 48 to 24 mM, each paired with a substrate change from 1 to 0.5 mM. The revised driver gives an isolated shift ratio of 2 for each pair. The whole-oocyte means were 2.2 ± 0.2 for lactate and 2.3 ± 0.3 for propionate. In the separate Gopal series, observed charge exceeded the prediction for all four human points by about 65–85 pmol. [Coady, Fig. 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC1965447/) · [Gopal, Fig. 9A](https://ars.els-cdn.com/content/image/1-s2.0-S0021925819709016-gr9.jpg) · [Revised comparison](checks/sodium_anion_symport.py#L105)
- The Shaw fits reproduced across 23 distinct printed compositions. The Parker crystal onset lies 20.4 percentage points above Shaw’s highest composition. Parker gives 23 °C for equilibration before fluorescence measurements. The temperature for the microscopy endpoint is unspecified. [Shaw, Table S1](https://ars.els-cdn.com/content/image/1-s2.0-S0006349523001017-mmc1.pdf) · [Parker, Methods and Fig. 3](https://www.phys.ttu.edu/~huang24/Amanda.pdf)
- The Kir4.1 inward-conductance fit and matched-drive currents come from the same patch series. The Shon two- and three-partner classes were withheld from our one-partner fit within one experiment. The PGI worksheet reports soluble-pool concentrations in mM, while the proof concerns amounts. [Kir4.1 comparison](claims/inward-rectifier.md) · [Confined-binding comparison](claims/assembly-stochastic-encounter.md) · [PGI worksheet audit](claims/incoming/pgi-evidence.md)

```json
{
  "engine_revision": "e01fa24bb315b641bb17b43fdd82d9a5086039c4",
  "registered_engine_drivers": 20, "passed": 16,
  "failed": ["membrane-insertion", "gard-catalysis", "assembly-kinetics", "inward-rectifier"],
  "reference_drivers_passed": 1, "registered_theorems": 153,
  "smct1_sodium_pairs_mM": [[96, 48], [48, 24]],
  "smct1_isolated_shift_ratios": [1.9999999999999956, 1.999999999999998]
}
```

## 19 November 2026 · Inward rectification and sodium-anion symport

Both comparisons run `resolved_pump_tissue@3`. The inward rectifier reverses at the monovalent Nernst potential. With driving voltage u = V − E and positive conductance, the current has the sign of u and releases heat Iu ≥ 0. The host bounds the **magnitude** of the current’s voltage derivative when choosing a step. Lean derives that derivative and proves the host’s voltage-free bound for every voltage. Writing w = (u − V½)/s, the logistic fraction q satisfies |w| q(1 − q) ≤ ¼. This yields the bound G(5/4 + |V½|/(4s)), where G includes area and opening. [Rectifier proofs](CellsProofs/Transport/InwardRectifier.lean) · [Engine current and stage bound](../src/cells/laws/routes/inward_rectifier_linear_driving_force.py#L75)

**Engine finding for the lead.** A change of reference concentration can make a valid potassium route fail the initial domain check. Multiplying its reference conductance by b and its reference concentration by b² preserves the entire current–voltage curve. The same tissue patch had 140 mM potassium inside and 5 mM outside in all three cases below. At 0 mV, the 60-digit calculation gave the same outward current, **0.5520533 pA**, each time. The last declaration uses extreme, finite reference coefficients. The engine forms 5/Kref before taking its square root, so that intermediate overflows. With these inputs, taking the two square roots before division gives the finite effective conductance. [Proof of reference invariance](CellsProofs/Transport/InwardRectifier.lean) · [Reproducer](checks/inward_rectifier.py#L79) · [Engine evaluation](../src/cells/laws/routes/inward_rectifier_linear_driving_force.py#L71) · [Initial domain check](../src/cells/models/surface_pump_v3.py#L1558)

| Reference conductance (S/m²) | Reference K (mM) | Compiled 1 ms tissue run |
| ---: | ---: | --- |
| 1 | 4 | Outward transfer 5.682053 × 10⁻⁶ fmol, heat 4.728381 × 10⁻⁵ pJ |
| 2⁻⁸ | 4 × 2⁻¹⁶ | Same transfer and heat, bit for bit |
| 2⁻⁵¹² | 2⁻¹⁰²² | Refused during definition validation |

The compiled CPU law agreed with a 60-digit reference for current, inward flux, heat and the slope magnitude over 360 ordinary states. The reference obtained the derivative with dual numbers. The largest error divided by the respective unrectified physical scale was 6.47 × 10⁻¹⁶ or less. The voltage-free bound covered all 360 states, including 64 with negative differential conductance. [Comparison and scales](checks/inward_rectifier.py#L20) · [Independent derivative arithmetic](../validation/core_seams/references/exact.py#L88)

**Kir4.1 measurements.** For cloned rat Kir4.1 channels in HEK293T cells at about 25 °C, lowering external potassium from 153 to 15 mM shifted reversal by approximately −60 mV. Cells predicted −59.67 mV. The authors fitted a 0.51 concentration exponent to the *inward slope conductance*. To test current at the *same driving voltage*, we read each reversal from Fig. 4C, moved 60 mV below it, and interpolated the current in Fig. 4B(b). Only the 153 mM current set the scale. At fixed drive, every choice of the same logistic parameters and availability predicts the square-root ratio. Cells underestimated the inward current magnitude at all four lower concentrations. The figure gives means of three patches with no numerical uncertainties for these points. [Tada et al., Fig. 4B–D](https://www.jstage.jst.go.jp/article/jjphysiol/48/1/48_1_71/_pdf/-char/ja#page=6) · [Figure readings and assumptions](checks/data/tada1998_kir41.json)

| External K (mM) | Current read from figure (pA) | Cells at V − E = −60 mV (pA) |
| ---: | ---: | ---: |
| 15 | −0.59 | −0.385 |
| 21 | −0.80 | −0.456 |
| 35 | −1.04 | −0.588 |
| 63 | −1.16 | −0.789 |
| 153 | −1.23 | −1.230 (calibration) |

**Sodium–anion symport.** Each forward cycle carries n sodium ions and one monovalent anion from P to N. This moves n − 1 positive charges and n + 1 particles. With n = 1 the rate is independent of voltage. With n > 1 an enabled carrier imports below its unique stall voltage and exports above it. Capacity and the two source-side Hill factors set the rate scale. The proof reuses the factored transporter rate and gives a direct experimental observable. Halving external sodium shifts the carrier’s stall voltage n times as far as halving the substrate at fixed internal concentrations. A common nonzero conductance weighting cancels from the ratio. [Symport proofs](CellsProofs/Transport/SodiumAnionSymport.lean) · [Cycle declaration](../src/cells/laws/cycles/na_anion_symport_factored.py#L42) · [Host rate evaluation](../src/cells/kinds/transporter.py#L1407)

The host comparison covered all four admitted sodium counts, both orientations, three availabilities and five voltages. Against independent 60-digit calculations, all 120 stages agreed on free energy, saturation, one-way and net rates, and heat. Twelve active cases were at their predicted stall. The maximum error was 0.220 of one estimated roundoff floor, with an acceptance limit of 64 floors. A compiled two-step run transported 8.621772 × 10⁻⁵ fmol lactate, equal to its cycle total, with zero reported global charge error. [Host comparison](checks/sodium_anion_symport.py) · [Rate tolerance](../validation/core_seams/references/design.py#L39)

**SMCT1 measurements.** The Cells declaration cites Coady et al. for n = 2 in human SMCT1. In that study the measured net charge per lactate was 1.04 ± 0.07, compared with 1 from the host’s transported rows. Independent volume/current measurements gave 3.1 ± 0.1 osmolytes per charge, compared with 3. The ratios of zero-current shifts after sodium and substrate halving were 2.2 ± 0.2 for lactate and 2.3 ± 0.3 for propionate (means ± SE, 11 and 7 oocytes). The model predicted 2. Its **isolated** voltage shifts at 24 °C were −35.50 and −17.75 mV. The measured whole-oocyte shifts also depend on other conductances, including an anion leak. The absolute stall, Hill constants and turnover rates remain open experimentally. [Coady et al., Figs. 1, 2 and 4–5](https://pmc.ncbi.nlm.nih.gov/articles/PMC1965447/) · [Observables and protocol](checks/data/coady2007_smct1.json) · [Computed shifts](checks/sodium_anion_symport.py#L105)

Gopal et al. provide a separate laboratory’s charge and lactate measurements. For the four human SMCT1 points in Fig. 9A, uptake was approximately 225, 285, 300 and 370 pmol. With n = 2 those numbers also give the predicted pmol of net positive charge. The measured charges were about 290, 360, 385 and 450 pmol. These retrospective figure readings are rounded to 5 pmol. Individual errors are unavailable. [Gopal et al., Fig. 9A](https://ars.els-cdn.com/content/image/1-s2.0-S0021925819709016-gr9.jpg) · [Paired readings](checks/data/gopal2004_lactate.json)

```json
{
  "engine_revision": "ced58d2a1edc59e25d8f6e62bd79cc51b2f5d984",
  "model": "resolved_pump_tissue@3", "backend": "cpu", "dtype": "float64",
  "rectifier": {"states": 360, "negative_slopes": 64, "max_scaled_error": 6.462348535570529e-16,
    "scale_exponents": [0, -8, -512], "admitted": [true, true, false],
    "reference_current_A": 5.52053308618338e-13},
  "symport": {"states": 120, "active_stalls": 12, "max_error_in_roundoff_floors": 0.21907374518353304,
    "isolated_shift_mV": [-35.49801595309584, -17.749007976547958],
    "cycles_fmol": 8.621772032950217e-05, "global_charge_error_C": 0}
}
```

All 22 public theorems compiled with only `propext`, `Classical.choice` and `Quot.sound`. The full rectifier comparison reproduced the refusal in 21.97 s and returned status 1. Its controls passed in 33.58 s. The symport comparison passed in 18.66 s. Each used two CPU cores. The nine existing tests for these two laws and the 82 repository guards passed. [Rectifier host tests](../tests/unit/test_inward_rectifier_route.py) · [Symport host tests](../tests/unit/test_na_anion_symport_factored.py)

The live registry now has direct proofs and recorded numerical comparisons for all 30 laws. The rectifier comparison is recorded as failed. Full test discovery returned the same 20,308 IDs and the same five missing-fixture errors before and after the proof checkpoint. All five documentation-generator tests passed. [Coverage register](COVERAGE.md) · [Proof and evidence checkpoint](https://github.com/Eidosoma/Cells/commit/40dfe4de2a04559196bddef7e32c01cffc056e7b)

## 19 November 2026 · Stochastic encounters and transition-state catalysis

In `cells.assembly_lineages@2`, drawing two copies of one molecule with count n gives n(n − 1) ordered choices. For a general reaction the finite-place draws are falling factorials. Lean proves that their log, including the membrane normalization and dilute concentration scales, equals the change of ideal energy less the reactants’ standard potentials. On regular, finite two-way edges, log(forward rate / reverse rate) is the initial free energy minus the final free energy plus held-reservoir work. The proof also covers the cancelled membrane denominator for full consumption under the offset-one measure. If a membrane participant survives on both sides at the singular boundary, the numerator is positive and the denominator is zero. [Lean proofs](CellsProofs/Chemistry/AssemblyKinetics.lean) · [Encounter law](../src/cells/models/assembly_lineages_v2/mass_action.py#L74) · [Mathlib factorial identity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Nat/Factorial/Basic.lean#L368)

For catalysis, the common state is the componentwise minimum of the two endpoint counts. A nonempty common membrane has a factor equal to its count-weighted mean of exp(ΔΔG‡), which is strictly positive even for inhibition. An empty common membrane has factor 1. On a positive two-way edge the original rate ratio survives exactly when both directions receive the same multiplier. The same equilibrium weights then satisfy detailed balance. These results allow shared reactants and products. [Factor and rate-ratio proofs](CellsProofs/Chemistry/AssemblyKinetics.lean#L96) · [Engine factor](../src/cells/models/assembly_lineages_v2/transition_state.py#L130)

**Engine finding for the lead.** A valid two-molecule world stops as `inert` with both directions of an enabled reaction at zero. A ⇌ B has equal standard potentials, a base rate of 10⁹ s⁻¹, and one stationary C molecule. A and B have contact energies +20 kBT, C has −20 kBT, all within the declared range. In either direction C is the only common molecule. The exact rate is therefore 10⁹ exp(−20) = **2.0611536224 s⁻¹**. C contributes −1 + exp(−20) to the cached sum. Adding this to the large moving-molecule contribution rounds away exp(−20). Subtracting that moving term gives −1 on the common state, and adding 1 gives zero. The world passes its own balance probe (107 pairs, maximum residual 1.07 × 10⁻¹⁴ kBT). A zero forward rate is skipped by that probe. The 60 s compiled run records zero events and a passing ledger. [Two-state input and clock check](checks/assembly_kinetics.py#L90) · [Cached subtraction](../src/cells/models/assembly_lineages_v2/transition_state.py#L130) · [Balance probe](../src/cells/models/assembly_lineages_v2/balance.py#L87) · [Inert status](../src/cells/models/assembly_lineages_v2/kernel.py#L459)

Absorbing the exact constant factor into the rate gives the identical two-state process on the reachable compositions. This control fires four alternating events, reaching the chosen event limit, with its first at **0.3459699807 s** on the same random draw. Moderate contacts of ±2 kBT also pass. At zero contact energy for the movers, retaining C at −20 kBT restores four events but the rate is still low by 2.00 × 10⁻⁸ relative. The remaining subtraction is in 1 + expm1(−20). A numerical reference for the operator owner is to form the positive weighted mean directly on the remaining integer counts, with weight 1 for unspecified species. [Exact common-state mean](CellsProofs/Chemistry/AssemblyKinetics.lean#L112) · [Reference-rate tolerance](../validation/ool/references/detailed_balance.py#L191)

The ordinary comparison used the 592 registered OL1 states and two additional states with a single remaining inhibitor. Catalysed and bare rates matched the independent reference for both measures, including the zero and singular patterns. Across 1,925 two-way edges, the forward and reverse multipliers agreed with the reference common-state factor within 6.11 × 10⁻¹⁶ in log units. The six-state boundary world checked both orientations of a last leave and a two-copy leave under three token combinations. With extinction enabled those three rates were 0.125, 0.25 and 1 s⁻¹. The kept rule suppressed all three. The full driver exits with status 1 on the two clock discrepancies. [CPU driver](checks/assembly_kinetics.py) · [Independent rates](../validation/ool/references/laws.py#L222) · [Boundary world](../validation/ool/references/designs/ol1_boundary.world.json)

**Biological measurements.** Shon and Cohen measured the probability that one labelled molecule binds a partner in a sealed chamber containing exactly one, two or three partners. We read the experimental bars in Fig. 4f for the 250 nm radius and used the one-partner measurement to set the equilibrium odds. Cells’ pool reaction R + G ⇌ D predicted the other two probabilities from their counts. The Lean result eliminates the unknown chamber volume from this comparison. [Shon and Cohen, Fig. 4f and Table 1](https://cohenweb.rc.fas.harvard.edu/Publications/Shon_Cohen_Dimples_JACS.pdf) · [Measurements and uncertainties](checks/data/shon2012_confined_binding.json) · [Engine comparison](checks/confined_binding.py)

| Available partners | Observed bound probability (figure reading) | From one-partner odds | From bulk Kd, geometry volume | From bulk Kd, loading volume |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.48 | 0.48 (calibration) | 0.432 | 0.269 |
| 2 | 0.64 | 0.649 | 0.603 | 0.424 |
| 3 | 0.67 | 0.735 | 0.695 | 0.525 |

For the last two columns we used the independently measured bulk Kd of 57 ± 12 nM. A cylinder with the reported radius and the midpoint of the measured depth range gives 38.29 aL. A separate loading experiment implies 79.07 aL from its mean occupancy at the nominal bath concentration. The assay’s effective volume remains uncertain. The comparison uses the measured association constant to set the time unit. It cancels from the equilibrium predictions. Numerical uncertainties for the individual bars are unavailable. These are two distinct reactants. Live-cell measurements of receptor homodimer kinetics report a 91 ± 16 ms lifetime, with surface densities in place of fixed small integer counts. The repeated-reactant count law remains open experimentally. [Shon and Cohen, Figs. 2c and 4f](https://doi.org/10.1021/ja3062425) · [Kasai et al., Figs. 4–6](https://doi.org/10.1083/jcb.201009128)

For the catalyst claim, Leventis and Silvius measured cholesterol exchange between vesicles at 37 °C. The relaxation half-time fell from 195 ± 13 minutes to about 3.4 minutes with 1 mM β-cyclodextrin, approximately a 57-fold speedup. A separate equilibrium series at 0.5 mM gave a partition coefficient of 0.91 ± 0.06 for the same lipid pair. Matched forward and reverse rates with and without the catalyst remain open. These data concern a soluble transfer catalyst. The engine evaluates contact fractions on the membrane. [Leventis and Silvius, Figs. 1–2 and Table 1](https://doi.org/10.1016/S0006-3495(01)75873-0)

```json
{
  "engine_revision": "e584c79bfe74ef14085479e7d55b8a3975970656",
  "model": "cells.assembly_lineages@2", "backend": "cpu", "dtype": "float64", "seed": 1,
  "laws": ["cells.stochastic_mass_action@1", "cells.transition_state_factor@1"],
  "states_per_measure": 594, "reversible_edges": [963, 962], "singular_rates": [0, 2],
  "factor_range": [0.5, 2.5], "max_log_factor_error": 6.106226635438361e-16,
  "opposed_contacts": {"expected_rate_per_s": 2.061153622438558, "rates_per_s": [0, 0],
    "horizon_s": 60, "events": 0, "status": "inert", "ledger_holds": true},
  "same_draw_control": {"first_event_s": 0.3459699806783901, "events": 4},
  "neutral_movers_relative_rate_error": 2.0033979697409166e-8,
  "measured_bound_probabilities_approx": [0.48, 0.64, 0.67],
  "held_out_bound_probabilities": [0.648648648648649, 0.7346938775510207]
}
```

The 18 public theorems compiled with only `propext`, `Classical.choice` and `Quot.sound`. The full comparison took 31.21 s on two CPU cores, the controls-only comparison passed in 33.06 s, and the confined-binding comparison took 2.31 s. The nine existing assembly kernel tests and the 82 repository guards passed. [Existing kernel tests](../tests/unit/test_assembly_lineages_v2_kernel.py) · [Confined-binding driver](checks/confined_binding.py)

Test discovery returned the same 20,308 test IDs and the same five missing-fixture errors before and after the proof checkpoint. The live registry resolved both new claims, and all five documentation-generator tests passed. [Proof and evidence checkpoint](https://github.com/Eidosoma/Cells/commit/cb4194144bdccd3c4ce4fc24c28979d91a3943a8)

## 19 November 2026 · Ideal and regular assembly mixing

For the two mixing laws in `cells.assembly_lineages@2`, adding one molecule of species A costs an ideal mixing energy whose exponential, relative to the membrane standard state, is (a + 1)/(N + 1 − c). Here a is the count of A, N is the total membrane count, and c is 0 or 1 for the two registered measures. The formula holds for N ≥ c. Lean also checks the empty membrane, the first molecule’s energy and the cost of transferring one molecule from a finite dilute pool. At positive N the two membrane free energies differ by ln N. Event admission at extinction follows the world's boundary rule. [Lean derivation](CellsProofs/Chemistry/AssemblyMixing.lean) · [Ideal energy and increment](../src/cells/models/assembly_lineages_v2/ideal_mixing.py#L64)

For regular mixing, symmetry of the interaction matrix makes the engine’s incremental update equal to recomputing the quadratic energy from all counts. In a binary membrane with b molecules of B and one unlike-pair energy χ, the excess cost of adding A is χb²/[N(N + 1)]. Its bulk chemical potential is χ(b/N)². For χ = 1 and equal amounts of A and B, the engine gave 0.214286 kBT at N = 6 and 0.245902 at N = 60, approaching 0.25. The default proof reuses matrix and derivative results from the pinned Mathlib. All twelve named theorems checked with only `propext`, `Classical.choice` and `Quot.sound`. [Regular energy and update](../src/cells/models/assembly_lineages_v2/regular_mixing.py#L95) · [Mathlib matrix identities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Matrix/Mul.lean#L662)

The CPU comparison used the seven-step OL1 probe world, with its declared interactions and again with only ideal mixing. For each measure and variant, the host kernel and ledger were compared with the exact-factorial reference on the same 592 compositions. The check includes zero and singular rate patterns, reversible edge heats and closed cycles. On four compiled 80-event trajectories the independent reference replayed the counts and rebooked heat and reservoir work at every saved row. The largest state-energy error was 2.14 × 10⁻¹⁴ kBT. [CPU comparison](checks/assembly_mixing.py) · [World](../validation/ool/references/designs/ol1_wa.world.json) · [Reference and edge tolerances](../validation/ool/references/detailed_balance.py#L155) · [Trajectory tolerance](../validation/ool/references/ledger.py#L85)

**Biological evidence.** Shaw et al. measured equilibrium cholesterol activity in protein-free DOPC vesicles across 5.4–45.6 mol% cholesterol. Unit activity refers to crystalline cholesterol. For cholesterol mole fraction x we fitted A = s x for ideal mixing and A = s x exp[χ(1 − x)²] for regular mixing. Each model fitted its own reference-state scale s. We used all 25 readings, fitting ln(A/x) with each of the 23 distinct composition values printed in Table S1 held out in turn. Readings with the same printed value stayed together. The table gives activity errors on these withheld readings. The parameter estimates use all rows. [Shaw et al., Fig. 2A](https://pmc.ncbi.nlm.nih.gov/articles/PMC10111267/) · [Table S1, printed p. 13](https://ars.els-cdn.com/content/image/1-s2.0-S0006349523001017-mmc1.pdf) · [Transcribed numbers and reference state](checks/data/shaw2023_dopc.json) · [Fit and engine comparison](checks/cholesterol_activity.py)

| Model | Scale s | χ (kBT) | Held-out activity RMSE | Predicted activity at 45.6 mol% |
| --- | ---: | ---: | ---: | ---: |
| Ideal | 1.695 | 0 | 0.0953 | 0.791 |
| Regular | 1.117 | 0.753 | 0.0782 | 0.677 |

At 45.6 ± 1.5 mol% the observed activity was 0.45 ± 0.02. Adding the interaction term reduced average error, and both curves overpredicted this endpoint. Reweighting the fits using both reported 68% half-widths gave errors of 0.0997 and 0.0772, respectively, and shifted χ to 1.017 kBT. This sensitivity calculation assumes zero covariance. The two coordinates come from the same fit, activity shares a calibration across samples, and the reported intervals describe the extracted values. These within-study predictions leave the value of χ and its transfer to other preparations open. The experimental observable is bulk activity. At each measured composition we also evaluated the engine’s insertion energy at a chosen N = 1,000, which represents every tabulated percentage exactly. For the primary fits its activity differed from the bulk prediction by at most 0.0021. Molecular event rates and finite vesicle counts were unmeasured. [Experimental method and confidence intervals](https://pmc.ncbi.nlm.nih.gov/articles/PMC10111267/) · [Calibration, Fig. S7](https://ars.els-cdn.com/content/image/1-s2.0-S0006349523001017-mmc1.pdf)

**Independent saturation check.** Parker et al. located the onset of cholesterol crystals at a DOPC membrane mole fraction of 0.66 ± 0.02 across three sample series. We extrapolated the two Shaw fits to this endpoint with the fitted scales fixed. At x = 0.66 the ideal curve gives 1.119 and the regular curve 0.804. Over x = 0.64–0.68 the predictions span 1.085–1.153 and 0.788–0.820. If the two preparations equilibrated with the same solid phase, activity at onset is 1. The ideal curve is closer at saturation, although regular mixing fitted the lower compositions better. Parker identified the solid as monohydrate. Shaw’s reference crystal polymorph is unspecified, as is the confidence level of Parker’s reported ±0.02. Independent activity measurements in the 35–50 mol% range remain open. [Parker et al., Fig. 3](https://doi.org/10.1016/S0006-3495(04)74221-6) · [Endpoint and preparation](checks/data/parker2004_dopc_saturation.json)

```json
{
  "engine_revision": "1e77a8876cc28e23e9ffed443e62c465b6f8fe3c",
  "model": "cells.assembly_lineages@2", "backend": "cpu", "dtype": "float64", "seed": 1,
  "laws": ["cells.ideal_mixing@1", "cells.regular_mixing@1"],
  "states_per_variant": 592, "variants": 4, "reversible_edge_comparisons": 3842,
  "cycle_comparisons": 1930, "trajectory_events": 320, "saved_rows": 48,
  "max_state_energy_error_kT": 2.1316282072803006e-14, "state_atol_kT": 1e-10,
  "max_edge_error_kT": 1.9984014443252818e-14, "max_independent_closure_kT": 1.4210854715202004e-14,
  "activity_rows": 25, "composition_folds": 23, "activity_rmse_ideal": 0.09532314049809815,
  "activity_rmse_regular": 0.07819454423476385, "regular_chi_kT": 0.7526736601694367,
  "max_abs_finite_N1000_minus_bulk_activity": [0.0015963759088614832, 0.0020792557562164526],
  "external_crystal_onset_mole_fraction": 0.66,
  "extrapolated_activity_at_onset": {"ideal": 1.118971866, "regular": 0.804292464}
}
```

The complete comparison, including both datasets, took 41.73 s on two CPU cores. The nine existing kernel tests passed in 69.71 s, the six ledger tests in 36.29 s and the 82 repository guards in 89.68 s. [Model kernel tests](../tests/unit/test_assembly_lineages_v2_kernel.py) · [Ledger tests](../tests/unit/test_assembly_lineages_v2_ledger.py)

Full test discovery before and after the proof checkpoint returned identical lists of 20,308 test IDs. Both collections reported the same five missing-fixture errors in the finite extracellular, kinetic finite and physical ionic graph modules. The claim generator’s five tests, its live-registry check and the Lean declaration check passed. [Proof checkpoint](https://github.com/Eidosoma/Cells/commit/2c18459cbac3a33f58551194340afe2b2c565b5a)

## 19 November 2026 · GARD catalysis on reversible transfers

The two GARD comparison laws in `cells.assembly_lineages@1` multiply the base reservoir-exchange rates. For a transfer of species i from composition n to n + eᵢ, the pair-consistent form evaluates both multipliers on n. Lean proves that the multiplier cancels and the heat equals the change in the base log weight Φ on every nonempty reversible edge. The single-event form instead adds ln bᵢ(n) − ln bᵢ(n + eᵢ) to that heat. When the last molecule leaves, the pair-consistent exit factor is 1 and the single-event factor is 1 + βᵢᵢ. [Lean proofs](CellsProofs/Chemistry/GardCatalysis.lean) · [Registered factors](../src/cells/models/assembly_lineages/gard.py#L137) · [Base exchange heat](claims/assembly-exchange-heat.md)

**Float64 refusal for the engine lead.** Start with one molecule of type B. When A enters, B is the only catalyst on both sides of the reversible edge. If β_AA = 2⁵⁴ and β_AB = 1, the exact multiplier is 2 in both directions and the exact heat is zero. On CPU, forming the row sum at (1, 1) rounds 2⁵⁴ + 1 to 2⁵⁴. Subtracting β_AA then gives a reverse multiplier of 1. The engine books **ln 2 kBT** and refuses the first event at its passive ledger check. A smaller case also crosses the rounding bound. Keeping the same random draw and reducing the diagonal, or setting β_AB to zero, gives the expected zero heat. Computing the reverse sum on the counts with the departing molecule removed gives a reference that avoids the subtraction. [One-event reproducer](checks/gard_catalysis.py#L107) · [Reverse multiplier](../src/cells/models/assembly_lineages/gard.py#L143) · [Ledger refusal](../src/cells/models/assembly_lineages/runner.py#L894)

| β_AA | β_AB | Exact multiplier | CPU reverse multiplier | CPU heat (kBT) | Outcome after one event |
| ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1 | 2 | 2 | 0 | Reached stop |
| 2⁵⁴ | 0 | 1 | 1 | 0 | Reached stop |
| 2²¹ | 2⁻³² | 1 + 2⁻³² | 1 | 2.3283064363 × 10⁻¹⁰ | Refused, bound 10⁻¹⁰ |
| 2⁵⁴ | 1 | 2 | 1 | 0.6931471806 | Refused, bound 10⁻¹⁰ |

**Rank-one condition at the tested revision.** The single-event exception in the design and law description used rank one of β. The sufficient condition proved here is rank one of the matrix formed by adding one to **every entry** of β. If 1 + βᵢⱼ = uᵢvⱼ with positive factors, the extra heat is a difference of state values and cancels around any closed path of nonempty compositions. The corrected log weight is Φ(n) − ln(Σⱼ vⱼ nⱼ / N). For a direct counterexample to the wording, set β_AA = 1 and all other entries to zero. This β has rank one. At counts (1, 1), the product of the four rates around +A, +B, −A, −B divided by the reverse product is **81/80**, which excludes detailed balance on that square. The exact finite-reservoir reference already uses the entrywise shift. The CPU comparison below uses the registered held reservoir. [Exact square](CellsProofs/Chemistry/GardCatalysis.lean#L117) · [Design §2.5](../docs/GARD_DESIGN.md#25-the-independent-check-and-its-scope-16-november-2026) · [Finite-reservoir reference](../validation/gard/references/closed_world.py#L202)

For each of three matrices and both laws, the CPU driver checked 45 compositions through size eight, 70 reversible edges and 27 four-step cycles against an independent exact-rational reference. The largest edge error on that grid was 5.00 × 10⁻¹⁶ kBT. On the shifted rank-one example the single-event log weight correction agreed within 4.45 × 10⁻¹⁶ kBT, even though the difference from the base heat reached 0.4055 kBT. Each law also ran a two-fission lineage and agreed with scalar replay on all 14 event choices and times. The full driver took 13.15 s on two CPU cores and exited with status 1 on the two refusals. Its controls-only run passed. All 17 existing assembly kernel, balance and ledger tests and the 82 repository guards passed. [CPU comparison and inputs](checks/gard_catalysis.py) · [Exact reference propensities](../validation/gard/references/kernels.py#L279) · [Exact cycle reference](../validation/gard/references/detailed_balance.py#L132)

```json
{
  "engine_revision": "f7767ad79edf2f972b78999e64b40f0c294bcf88",
  "model": "cells.assembly_lineages@1", "backend": "cpu", "dtype": "float64", "seed": 1,
  "laws": ["cells.gard_catalysis_pair_consistent@1", "cells.gard_catalysis_single_event@1"],
  "matrices": [[[1,0],[0,0]], [[0,1],[1,3]], [[2,5],[0.5,1]]],
  "edge_comparisons": 420, "square_comparisons": 162,
  "single_event_square_at_1_1": ["81/80", "1", "99/98"],
  "max_ordinary_edge_error_kT": 4.996003610813204e-16, "edge_atol_kT": 1e-9,
  "pair_lineage_max_residual_kT": 4.440892098500626e-15,
  "driven_lineage_reported_max_residual_kT": 0.25071844353711015,
  "one_event_exact_heat_kT": 0, "refused_heat_kT": [2.3283064362676457e-10, 0.6931471805599453]
}
```

Full test discovery at the tested engine revision and the proof checkpoint returned the same 20,300 test IDs. Both collections reported the same five missing-fixture errors in the finite extracellular, kinetic finite and physical ionic graph tests.

**Biological measurements.** Sampaio, Moreno and Vaz compared the same fluorescent lysophospholipid (NBD-lysoMPE) in protein-free vesicles at 308 K. From pure POPC to 1:1 POPC/cholesterol, the insertion constant fell from (3.4 ± 0.3) × 10¹⁰ to (1.7 ± 0.1) × 10¹⁰ M⁻¹ s⁻¹ per molar vesicles. The corresponding exit estimates were 25 ± 2 and 27 ± 2 s⁻¹. Independent equilibrium titrations gave association constants of 1.3 × 10⁹ and 6.1 × 10⁸ M⁻¹. The kinetic fit used the measured equilibrium constant and assumed slow lipid exchange between leaflets. Changing a shared rate multiplier at fixed affinity cannot account for that composition change. Testing GARD’s specific multiplier or a four-transfer cycle would require event rates at known neighboring molecular counts. [Sampaio et al., Figs. 1–3 and Table 1](https://doi.org/10.1529/biophysj.104.054007)

**Lead decision, 19 November.** The lead accepted the two false refusals at extreme coefficient ratios. The builder plans to recompute the lost catalyst sum after its current test run, preserving existing results bit for bit. If that changes recorded results, the proposed alternative is a new law version. The design correction for the entrywise rank-one condition landed at `0b564f2d`. At `1e77a887`, the numerical repair and matching code wording were still pending. [Corrected design](https://github.com/Eidosoma/Cells/blob/0b564f2d99f70995c741456d7f55a515d049dd4d/docs/GARD_DESIGN.md#L320) · [Law at the reviewed revision](https://github.com/Eidosoma/Cells/blob/1e77a8876cc28e23e9ffed443e62c465b6f8fe3c/src/cells/models/assembly_lineages/gard.py#L143)

## 19 November 2026 · Assembly reservoir exchange

In `cells.assembly_lineages@1`, the uncatalyzed `cells.reservoir_exchange@1` law admits one molecule at a time. For species *i*, write θᵢ = Kᵢρᵢ, where Kᵢ is its transfer constant and ρᵢ is its held activity. In an assembly of size N, the entry rate is kᵢθᵢN and the exit rate is kᵢnᵢ. Lean proves entry is linear in activity and size, each additional molecule raises that species’ exit rate by kᵢ, and a nonempty state with all net rates zero requires Σθᵢ = 1. Time is nominal. [Engine rates](../src/cells/models/assembly_lineages/exchange.py#L108) · [Parameter binding](../src/cells/models/assembly_lineages/model.py#L47) · [Lean proofs](CellsProofs/Chemistry/ReservoirExchange.lean)

For a join between nonempty states, the forward rate at departure and the reverse rate at arrival determine the booked heat. Lean proves that the log of their ratio equals the change in the engine’s full log weight, including the `(N−1)!` factor. The reverse leave books its negative. The final leave into the empty state has no reverse join. With log weight zero at extinction its booking is −ln θᵢ. [Event implementation](../src/cells/models/assembly_lineages/kernel.py#L299) · [State function](../src/cells/models/assembly_lineages/ledger.py#L83)

The CPU driver checked every three-species composition through size eight against exact rational propensities. For each reversible join with both states on that grid, an independent calculation used integer factorials, rational state weights and a 65-digit logarithm. Doubling one species’ held activity doubled its entry at every state and preserved all exit rates. A second check replayed the same random draws through the host reference. One lineage underwent three fissions over 40 exchange events, and another ended with its founder’s only molecule leaving. Species inventories, event choices, times, fission partitions and the saved heat, work and discarded free energy matched the references. The driver took 5.61 s on two CPU cores. Eleven assembly kernel, balance and ledger tests and the 82 always-run guards passed. [Driver and worlds](checks/reservoir_exchange.py) · [Compiled rate probe](../validation/assembly_lineages/probes.py#L210) · [Scalar event replay](../src/cells/models/assembly_lineages/reference.py#L46)

```json
{
  "engine_revision": "6c648d846fa5c92644986fd967dd403757234b26",
  "model": "cells.assembly_lineages@1", "law": "cells.reservoir_exchange@1",
  "backend": "cpu", "dtype": "float64", "seed": 1, "rate_factor": null,
  "states": 165, "reversible_pairs": 357,
  "max_rate_error_per_nominal_time": 1.7763568394002505e-15, "rate_rtol": 8.881784197001252e-16,
  "max_heat_error_kT": 4.527628272299467e-16, "edge_atol_kT": 1e-9,
  "growth": {"events": 40, "fissions": 3, "saved_rows": 8, "final_heat_kT": 12.71204244621217},
  "extinction": {"events": 1, "fissions": 0, "saved_rows": 2, "final_heat_kT": 10.257445766024022},
  "max_booking_error_kT": 1.7763568394002505e-15, "booking_atol_kT": 1e-10
}
```

**Finding for the engine lead.** The exchange docstring describes relaxation to xᵢ = θᵢ. The design also describes a composition proportional to θᵢ. These statements need different conditions. Zero net rates require the θᵢ to sum to one. For a growing assembly with a common leave constant k, the fraction changes at k(θᵢ − xᵢΣθⱼ), so its stationary proportion is θᵢ/Σθⱼ. Cells also accepts unequal leave constants. With counts (1, 1), θ = (1, 1) and leave constants (1, 2), the compiled net count rates are (1, 2). The first fraction starts at ½ and its mean-field derivative is **−¼ per nominal time unit**. Changing both leave constants to one gives derivative zero in the same state. The registered rates produce the expected values in both cases. The documentation can distinguish zero net exchange from constant proportions during growth. [Exchange docstring](../src/cells/models/assembly_lineages/exchange.py#L11) · [Design §2.1](../docs/GARD_DESIGN.md#21-the-rate-law-mean-field) · [Exact counterexample](CellsProofs/Chemistry/ReservoirExchange.lean#L79)

**Biological measurements.** In 310 protein-free POPC/POPG vesicles, accessible 14:0–6:0 NBD-PC washed out at 0.0108 ± 0.0045 s⁻¹ (24 °C, 500 µL/min flow, mean ± SD). The retained fraction was 49.5 ± 8.5%. Separate albumin capture gave about 0.07 s⁻¹ across 11 measurements in three preparations. A flow sink and two leaflets affect the washout observable. Cells requires positive held activity and counts a single well-mixed assembly. [Veit et al., Fig. 2 and Extended Data Fig. 2](https://doi.org/10.1038/s41594-026-01821-8)

Estronca et al. added 100 nm POPC/cholesterol vesicles to dehydroergosterol pre-equilibrated with albumin. The measured transfer rate increased with vesicle concentration at 25 °C. At 35 °C the fitted insertion constant was (6.4 ± 0.6) × 10⁷ M⁻¹ s⁻¹ (SD, per molar vesicles). Adding equal-sized vesicles changes total available membrane. The experiment leaves the effects of free monomer activity and individual vesicle size unresolved. The fluorescence fit assumes rapid albumin equilibration and sterol exchange between leaflets. Calibration of the Cells clock and a measurement of the event free-energy difference both remain open. [Estronca et al., Fig. 2, Eq. 6 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2098731/)

## 19 November 2026 · Chloride leak

The newly registered `clleak_always_open@1` adds a monovalent anion to the channel populations of `resolved_pump_tissue@3`. Lean proves that outward Cl⁻ movement gives negative outward current. For positive permeability, availability and concentrations, the reversal voltage on the regular branch is `(RT/F) × (ln inside − ln outside)`. The identity also holds at zero voltage. The finite near-zero polynomial keeps its own Bernoulli ratio. The proof reuses the existing constant-field reversal theorem with the concentrations exchanged. [Channel and reversal proofs](CellsProofs/Transport/IonChannels.lean) · [Registered chloride declaration](../src/cells/laws/channels/clleak_always_open.py#L20) · [Current in the tissue host](../src/cells/models/surface_pump_v3.py#L872)

Two one-cell runs started at −21.52 mV with 62.56 mM internal Cl⁻. With 147 mM in the held bath, chloride moved into the cell and the initial electrode current was **+0.573 pA**. With 70 mM outside, chloride left the cell and the current was **−5.733 pA**. The independent calculation integrated signed material transfer with a 70-digit constant-field rate and updated the capacitor voltage at each evaluation. The driver checked the cell and reservoir inventories, signed electrode charge, voltage, all other ions and a padding slot. It took 13.95 s on four CPU cores. [Two tissue worlds and comparison](checks/chloride_channel.py) · [Independent scalar flux](../validation/betse/junction_transport/check.py#L10)

```json
{
  "engine_revision": "d4f1eaf723ee1bdd1e54d9be086cb81d67356bfa",
  "model": "resolved_pump_tissue@3", "law": "clleak_always_open@1", "backend": "cpu", "dtype": "float64",
  "solver": "imex_ars222_face_electromigration@1", "independent_solver": "DOP853",
  "dt_s": 0.000030517578125, "end_s": 0.00048828125, "temperature_K": 310.0,
  "bath_mM": [147, 70], "initial_voltage_V": -0.02151770525721294,
  "initial_outward_flux_fmol_s": [-0.005942329617988368, 0.05942329617988358],
  "initial_electrode_current_A": [5.733476467777896e-13, -5.733476467777887e-12],
  "final_outward_transfer_fmol": [-2.8824350858087033e-6, 2.88820012833921e-5],
  "max_transfer_error_fmol": 1.5791679555264733e-12, "material_atol_fmol": 1e-10,
  "max_electrode_current_error_A": 2.875735404806082e-21, "current_rtol": 2e-6,
  "paper_conditions": {"outside_mM": [145, 15], "temperature_K": 310.15, "model_reversal_shift_mV": 60.63433164318693}
}
```

At 37 °C in rabbit collecting-tubule principal cells, lowering nominal pipette chloride from 145 to 15 mM shifted the single-channel reversal about **+45 mV**. For those concentrations the Cells chloride-only pathway gives **+60.6 mV** at fixed intracellular chloride. The cell-attached voltage is relative to rest, and the paper gives no uncertainty on the shift. The result supports the direction of the response. Absolute permeability and intrinsic opening remain open. [Ling et al., Fig. 1B](https://doi.org/10.1172/JCI117037) · [Preparation and selectivity](claims/incoming/channel-gating-evidence.md#chloride-leak)

The ten-channel Na⁺/K⁺ comparison reproduced the errors below on the checkout containing the new chloride law. Across the two checkpoints, all ten targeted engine tests and the 82 always-run guards passed. Test collection at the chloride revision gained exactly the three new chloride cases and retained all 20,206 previous test IDs. Five existing missing-fixture collection errors persisted. [Chloride engine tests](../tests/unit/test_chloride_leak_law.py) · [Na⁺/K⁺ comparison](checks/ion_channels.py)

## 19 November 2026 · Ten ion-channel laws

For the eight voltage-dependent channel laws in `resolved_pump_tissue@3`, Lean proves that both gate targets lie in [0, 1] and both time constants are positive over the declared −120 to +60 mV domain. The exponential stage keeps the opening in [0, 1] for any nonnegative duration and any pair of admissible endpoint voltages. The proof covers the polynomial branch at small steps and the regularized NaV1.2 rates. The two gate-free leak laws have intrinsic opening one. On the permeant ion, opening times external availability scales the signed constant-field flux. The channel debits the cell and credits its exterior by that same flux. All other species receive zero. These theorems use the Cells constant-field and transfer proofs and Mathlib’s exponential inequalities. The 14 new theorems use only the standard Lean axioms. [Stage proof](CellsProofs/Transport/ChannelStep.lean) · [Channel laws and booking](CellsProofs/Transport/IonChannels.lean) · [Tissue stage](../src/cells/models/surface_pump_v3.py#L1257)

The CPU driver checks each law’s declared ion and opening powers against Lean and the compiled tissue dispatcher. For the five Kv1 laws with coefficient tables it also checks the Lean targets and time constants against the engine’s table entries symbolically. Scalar references in mV and ms cover all eight gated laws at 25 voltages, including NaV1.2’s removable singularities. In 72 additional stage cases the driver checked every combination of gate and endpoint targets at zero or one, including the floats immediately below and above the series switch. [Driver and synthetic world](checks/ion_channels.py) · [Kv1 reference](../validation/tissue/kv1_reference.py) · [Kir2.1 reference](../validation/tissue/kir_reference.py) · [NaV1.2 reference](../validation/tissue/sodium_reference.py)

One cell with a held bath carried all ten channels on one membrane. An external block lasted 0.24414 ms. All eight gate pairs moved during the block while every transfer stayed zero. After release the potassium routes carried outward flux and both sodium routes carried inward flux. Each channel’s flux and cumulative transfer, the cell and reservoir inventories, and the membrane voltage were checked against a separate adaptive integration of the capacitor and material balances with Decimal rates. Every off-ion and padding transfer was zero. The test used the ARS(2,2,2) integrator in float64. The driver took 29.62 s on four CPU cores. [Outward flux in the host](../src/cells/models/surface_pump_v3.py#L358) · [Independent constant-field calculation](../validation/betse/junction_transport/check.py#L10)

```json
{
  "engine_revision": "ec46f7a4e940b86c6fc110230b2bd851081dee50",
  "model": "resolved_pump_tissue@3", "backend": "cpu", "dtype": "float64",
  "solver": "imex_ars222_face_electromigration@1", "independent_solver": "DOP853",
  "dt_s": 0.0000019073486328125, "release_s": 0.000244140625, "end_s": 0.0009765625,
  "voltages": 25, "gate_pairs": 6, "stage_cases": 72, "max_stage_error": 2.220446049250313e-16,
  "max_target_error": 2.220446049250313e-16, "max_tau_error_s": 1.7763568394002505e-15,
  "max_opening_error": 2.7755575615628914e-17, "max_tissue_gate_error": 4.3100384372607436e-11,
  "max_flux_error_over_channel_peak": 3.8995113287681594e-10, "max_transfer_error_fmol": 2.3651329705171267e-13,
  "final_voltage_V": -0.039793205071044134, "gate_atol": 2e-6, "flux_atol_over_channel_peak": 2e-6, "material_atol_fmol": 1e-10
}
```

**Biological comparison.** Rat Kv1.1 whole-cell currents in CHO cells at 25 °C had a fitted decay time of 313 ± 82 ms (SD) at −20 mV. Under an assumed equilibrated −80 mV hold the same fit on the Cells current gave about 8.0 s, beyond the 1.5 s pulse. The model retained 88.3% of its peak current at pulse end. For adult human NaV1.2 at room temperature, the model current's 10–90% rise was 0.296 ms versus 0.38 ± 0.05 ms measured (SEM). Its inactivation midpoint was −54.9 mV versus −63.53 ± 0.79 mV. These are descriptive whole-current comparisons for the specified preparations. The evidence note also records the limitations for the other isoforms and the generic leak laws. [Search agent’s evidence and protocols](claims/incoming/channel-gating-evidence.md) · [Reproduce both model traces](checks/channel_clamp_evidence.py) · [Ranjan et al., Fig. 2C](https://doi.org/10.3389/fncel.2019.00358) · [Begemann et al., Table 2](https://doi.org/10.1186/s10020-019-0073-6)

For rat Kv1.4 a 3.2 s depolarization from −80 to 0 mV left **less than 2%** of peak oocyte patch current. Cells retained **0.57%**. Four published voltage-dependence parameters coincide with the engine’s, which limits the independence of this comparison. In a separate 30 °C HEK293 preparation, a +40 mV pulse elicited two fitted decay components. The Cells law has a single inactivation gate and retained 21.0% of its peak at 200 ms under that pulse. [Stühmer et al., Table I and Fig. 6](https://doi.org/10.1002/j.1460-2075.1989.tb08483.x) · [Roeper et al., Fig. 1](https://doi.org/10.1523/JNEUROSCI.17-10-03379.1997) · [Pulse calculations and definitions](checks/channel_clamp_evidence.py)

## 19 November 2026 · Hill activation and inhibition

The optional `grn-lean` check recompiled the original scalar monotonicity proofs and both Cells specializations on Lean 4.19.0. The axiom reports contain only `propext`, `Classical.choice` and `Quot.sound`. On the engine's 6 × 5 × 9 grid of half-saturations, exponents and concentrations, the compiled CPU factors were compared with the upstream formula evaluated at 65-digit precision using the exact binary inputs. All three engine Hill tests also passed, including the reaction-rate comparison in `resolved_pump_composite@1`. [Proof and upstream pin](checks/hill/check.sh) · [Numerical driver](checks/hill/compare.py) · [Reaction operator comparison](../tests/unit/test_hill_factors.py) · [Chemistry library assessment](ENGINE_LAW_VERIFICATION.md#chemistry-libraries-tested-against-cells)

```json
{
  "engine_revision": "6d74998581eab13d45327bc4801b463d0fb7a6f7",
  "grn_revision": "070ba8da6a09bdc4b0550396c61611668768bc0b",
  "backend": "cpu", "dtype": "float64", "cases": 540, "atol": 8.881784197001252e-16,
  "max_abs_error": {"hill_activation": 4.440892098500626e-16, "hill_inhibition": 4.718447854656915e-16}
}
```

## 19 November 2026 · Voltage-gated junction conductance

At a fixed junction voltage the law has one equilibrium conductance and one relaxation time. Lean proves that increasing voltage magnitude lowers the equilibrium when the residual fraction is below one. Starting anywhere in the allowed interval preserves its bounds. Reversing voltage polarity preserves the clamped trajectory, and splitting a constant-voltage interval preserves its final conductance. For three equally spaced samples of the deviation from equilibrium, the middle sample squared equals the product of its neighbors. Two exponential decays with positive amplitudes and distinct rates give a strict inequality instead. [Proof](CellsProofs/Transport/JunctionGate.lean) · [Rate equation and clamp update](../src/cells/laws/junctions/junction_voltage_relaxation.py#L41)

The compiled clamp update matched the reference at 45 voltage–time combinations. In a separate 62.5 ms run of `resolved_pump_tissue@3`, three cell pairs carried only a neutral tracer so their voltage differences stayed fixed at −80, 0 and +80 mV. External availability was zero for 31.25 ms. Tracer flux remained zero during the block while the intrinsic gates moved from 0.9 to **0.528734, 0.908373 and 0.528734**. On release the flux immediately reflected those three values. Both cell inventories and the junction transfers matched the integrated neutral-tracer solution. The reference evaluates the two voltage rates with 65-digit decimal arithmetic. The driver took 23.99 s on four CPU cores. Nineteen existing rate, clamp and host tests passed. [Driver and input world](checks/junction_gate.py) · [Scalar reference](../validation/betse/junction_gate/reference.py#L9) · [Clamp protocol](../validation/betse/junction_gate/protocol.json) · [Transport availability](../src/cells/models/surface_pump_v3.py#L733) · [Intrinsic gate derivative](../src/cells/models/surface_pump_v3.py#L779)

In seven wild-type Cx43 cell pairs, voltage-clamp fits gave residual normalized conductances of **0.35 ± 0.01** on the positive branch and **0.33 ± 0.01** on the negative branch (SEM). At −100 mV the same preparation showed a fast **70 ± 5 ms** decay and a slow **931 ± 54 ms** decay. The Cells reference parameters give **one 50.001 ms** time constant at that voltage. The two measured components limit the model's use for the full Cx43 trace. The voltage series leaves exact transient polarity symmetry and the external availability factor open. [Evidence note and normalization](claims/incoming/junction-gate-evidence.md) · [Sahu and Bera, Table 2 and Figure S2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3607587/)

```json
{
  "engine_revision": "6d74998581eab13d45327bc4801b463d0fb7a6f7",
  "model": "resolved_pump_tissue@3", "law": "junction_voltage_relaxation@1",
  "backend": "cpu", "dtype": "float64", "jax": "0.11.1", "jaxlib": "0.11.1",
  "threshold_V": 0.015, "residual_fraction": 0.1, "initial_gate": 0.9,
  "clamp_samples": 45, "max_clamp_error": 1.1102230246251565e-16,
  "max_three_sample_residual": 5.551115123125783e-17, "tau_at_minus_100_mV_ms": 50.000551675513144,
  "solver": "rk4", "dt_s": 0.00006103515625, "release_s": 0.03125, "duration_s": 0.0625,
  "junction_voltages_V": [-0.08, 0, 0.08], "gate_at_release": [0.5287339724666028, 0.908373067432633, 0.5287339724666028],
  "release_flux_fmol_s": [0.10574679449332056, 0.18167461348652658, 0.10574679449332056],
  "final_transfer_fmol": [0.002614271383999489, 0.0056791335747008315, 0.002614271383999489],
  "max_tissue_gate_error": 5.9396931817445875e-15, "max_transfer_error_fmol": 8.673617379884035e-18,
  "gate_atol": 5e-12, "flux_atol_fmol_s": 3e-12, "material_atol_fmol": 1e-10
}
```

## 19 November 2026 · Sodium-potassium and calcium pump charge

A forward Na⁺/K⁺-ATPase cycle exports three Na⁺ and imports two K⁺. The Cells plasma-membrane calcium pump exports one Ca²⁺ per forward cycle. Their outward charge flux in elementary-charge equivalents is therefore `J_NaK + 2 J_Ca`. Lean connects that count to the voltage term in the free energy of both pumps and proves each pump’s stall voltage and forward direction. Each pump runs forward above its own stall voltage when voltage is measured inside relative to outside. The seven theorems use the standard Lean axioms. [Proof](CellsProofs/Transport/ElectrogenicPumps.lean) · [Na⁺/K⁺ rate](../src/cells/laws/pumps/nak_atp_mass_action_positive.py#L63) · [Calcium rate](../src/cells/laws/pumps/ca_atp_mass_action_positive.py#L88) · [Ion flux and electrode current](../src/cells/models/surface_pump_v3.py#L783)

We initialized five independent cells in `resolved_pump_tissue@3` at each predicted stall, at the midpoint and 10 mV beyond each end of the interval. Each cell had its own held bath, the same maintained fuel concentrations and only the two pumps carrying current. Two independent 80-digit scalar calculations supplied the initial reference rates. The compiled tissue rates and energies matched at all five voltages, with stalls at **−99.365 mV for Na⁺/K⁺** and **−104.104 mV for Ca²⁺**. At the midpoint, we chose the calcium capacity so the two initial currents would cancel. Each contributed about 0.349 pA in opposite directions. The compiled electrode current was 2.04 × 10⁻²⁶ A. The 1 ms run accounted for Na⁺, K⁺ and Ca²⁺ in both the cells and the reservoirs and booked positive heat for each midpoint pump. The cancellation is an initial condition. The driver took 29.32 s on four CPU cores. Nine existing pump and declaration tests passed. [Driver and inputs](checks/electrogenic_pumps.py) · [Na⁺/K⁺ reference](../validation/betse/pump_contact/pump_reference.py#L83) · [Calcium reference](../validation/chemistry/finite_calcium_pump_reference.py#L19) · [Calcium tolerances](../validation/chemistry/finite_calcium_pump_protocol.json)

The experimental comparisons constrain the ion counts. Squid axon measurements pair sodium flux with electrical current, while red-cell ghosts pair sodium loss with ATP hydrolysis. In purified pig-brain calcium pumps, the measured Ca²⁺ and ATP rates give 1.02 Ca²⁺ per ATP. Including the measured inward H⁺ flux gives about +1.4 net charges per ATP in that preparation. The Cells law books +2 because calcium is its only transported ion. Applying its current to this preparation would require accounting for the protons. Experimental validation of the two calculated stall voltages remains open. [Measurements, conditions and uncertainties](claims/incoming/pump-charge-evidence.md) · [Squid axons, Table I](https://doi.org/10.1085/jgp.93.5.903) · [Red-cell ghosts](https://doi.org/10.1113/jphysiol.1967.sp008297) · [Calcium and proton flux, Table I](https://doi.org/10.1074/jbc.273.29.18230)

```json
{
  "engine_revision": "a06ee308a8348a5392e4645ccc368ccf8a086604",
  "model": "resolved_pump_tissue@3",
  "laws": ["nak_atp_mass_action_positive@1", "ca_atp_mass_action_positive@1"],
  "backend": "cpu", "dtype": "float64", "jax": "0.11.1", "jaxlib": "0.11.1",
  "solver": "rk4", "dt_s": 0.00005, "duration_s": 0.001, "temperature_K": 298.15,
  "concentrations_mM": {"inside": {"Na": 12, "K": 140, "Ca": 0.0001}, "bath": {"Na": 145, "K": 5, "Ca": 2}, "maintained": {"ATP": 1.5, "ADP": 1, "Pi": 5}},
  "delta_g0_1M_J_mol": -30500, "nak_capacity_fmol_s": 0.1, "calcium_capacity_fmol_s": 0.1574830840232326,
  "initial_voltages_V": [-0.11410448475867015, -0.10410448475867015, -0.10173467077150977, -0.09936485678434939, -0.0893648567843494],
  "nak_stall_V": -0.09936485678434939, "calcium_stall_V": -0.10410448475867015,
  "max_cycle_error_fmol_s": 3.5041414214731503e-16, "max_current_error_A": 3.7966297646476856e-26,
  "midpoint_cycles_fmol_s": [-0.00361764979679795, 0.001808824898399081],
  "midpoint_electrode_current_A": 2.0419795228050456e-26,
  "midpoint_heat_pJ": [8.268047906450134e-7, 7.244105791341412e-7],
  "cycle_atol_fmol_s": 2e-12, "current_atol_A": 2e-22, "integrated_inventory_atol_fmol": 1e-15
}
```

## 19 November 2026 · ATP-driven transport

An enabled ATP cycle runs forward when its total free-energy change is negative, reverses when it is positive, and stalls at zero. Positive flux moves cargo from N to P and consumes ATP on side N. Lean proves these statements for the two branches of the engine’s rate formula and proves nonnegative heat in either direction. For a proton pump moving `n` protons per ATP, the stall voltage is `V_N − V_P = (RT/F) ln(a_P/a_N) + ΔG_fuel/(nF)`. For a neutral cargo, voltage drops out of the rate at fixed activities and capacity. All eight theorems use the standard Lean axioms. [Proof](CellsProofs/Transport/ATPCycle.lean) · [Proton cycle](../src/cells/laws/pumps/proton_pump.py#L223) · [Neutral cycle](../src/cells/laws/pumps/atp_transporter.py#L135) · [Shared rate formula](../src/cells/laws/cycles/forms.py#L893)

The compiled `resolved_pump_tissue@3` transporter matched the independent reference values at 92 states. Each of the four panels had 18 forward cases, four reverse cases and one nominal stall within the reference roundoff band. Heat was nonnegative at all 92 states. Disabling availability or setting capacity to zero gave exactly zero cycles, heat and work in all eight controls. At fixed chemistry, shifting the proton pump’s voltage by −10 or +10 mV about stall gave **−0.023228** and **+0.010986 fmol/s** respectively. The same offsets left all three flowing neutral controls unchanged. The driver took 4.52 s on four CPU cores. Six existing tests passed in 49.20 s, including two 4 ms tissue trajectories checking the material, charge and energy accounts. [Compiled comparison](checks/atp_cycle.py) · [Reference inputs](../validation/core_seams/references/reference_inputs.json) · [Frozen values](../validation/core_seams/references/designs/core_seams_reference_values.json) · [Reference tolerances](../tests/unit/test_cycle_kind_references.py#L296) · [Neutral run](../tests/unit/test_transporter_kind.py#L197) · [Proton run](../tests/unit/test_transporter_kind.py#L329)

```json
{
  "engine_revision": "a6f4c7d9b8e84cbd7c23264215510ba93fb8e3d3",
  "model": "resolved_pump_tissue@3", "kind": "cells.transporter@1",
  "laws": ["proton_atp_mass_action_positive@1", "atp_driven_transporter_mass_action_positive@1"],
  "backend": "cpu", "dtype": "float64", "jax": "0.11.1",
  "states_by_panel": {"v1_proton_n2": 23, "v1_neutral_n1": 23, "v1_neutral_n2": 23, "ff_neutral_n1": 23},
  "forward": 72, "reverse": 16, "within_stall_band": 4, "off_controls": 8,
  "max_abs_error": {"dG_RT": 6.466044960882567e-15, "cycles_fmol_s": 7.494005416219807e-16,
                    "heat_pJ_s": 3.9968028886505635e-15, "work_pJ_s": 3.907985046680551e-14},
  "max_error_in_reference_floors": 0.441238400426874, "allowed_floors": 16
}
```

**Biological comparison.** Kettner et al. measured ATP-dependent current in isolated yeast vacuoles. At cytosolic pH 8.5 and vacuolar pH 5.0, Table 2 gives a mean reversal of **−17.5 ± 5 mV** (standard error, six trials). Using the paper’s estimated hydrolysis voltage and proton gradient, the proved stall relation gives `−587.5/2 + 207.2 = −86.55 mV` for two tightly coupled protons per ATP. The paper tabulates −86.5 mV, **69.0 mV below the observed mean**. Both use cytosol-minus-vacuole voltage. This comparison uses the authors’ fuel estimate and assumed coupling. They attribute the shifted current reversal to a parallel proton shunt. The neutral case has a separate experimental lead. Van Herwaarden et al. measured ATP-dependent riboflavin uptake into inside-out vesicles in Fig. 3E. A test of voltage independence needs matched gradients and multiple imposed voltages. [Kettner et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC1303676/) · [Van Herwaarden et al., Fig. 3E](https://pmc.ncbi.nlm.nih.gov/articles/PMC1800714/)

## 19 November 2026 · Membrane insertion heat

Both versions of `scheduled_membrane_insertion` add uncharged membrane at fixed free-node charges and held bath potentials. They call `fixed_charge_change` and require every booked patch heat to be finite and at least zero. Lean shows that the exact field equations give the network heat in pJ as `(10¹²/2) Σ [C(ΔV)² + ΔC(V + ΔV)²]`. Here `V` is the old patch voltage and `ΔV` its change. Each term is nonnegative for nonnegative capacitances and additions. In one patch against a held bath, the heat is `(10¹²/2) C V² ΔC/(C + ΔC)` and the bath’s image charge change is exactly zero. All seven public theorems use the standard Lean axioms. [Proof](CellsProofs/Tissue/MembraneInsertion.lean) · [Shared field calculation](../src/cells/models/pump_composite_adapter.py#L959) · [Version 1 guard](../src/cells/operators/membrane_insertion.py#L424) · [Version 2 guard](../src/cells/operators/membrane_insertion_v2.py#L244)

**Engine finding, confirmed by the Cells lead.** Both operators refuse a 1 ms step on an admitted one-patch input with `ΔC/C = 1.7 × 10¹⁶` per initial half-step. The compiled CPU half-step computes **−0.043037 pJ**. An 80-digit calculation at the same initial charge gives **+0.051603 pJ**. The first energy term alone is about 8.77 × 10¹⁴ pJ, with float64 spacing of 0.125 pJ. The implementation adds a nearly equal correction of opposite sign. This stress input doubles the area on the first half-step using an extreme inserted specific capacitance of 8.5 × 10¹⁴ F/m². All 12 ordinary control half-steps passed at the existing relative tolerance of 10⁻⁹, and both 1 ms control runs completed. Four existing tests also passed, including two clamps and a finite cleft. [Reproducer](checks/membrane_insertion.py) · [One-patch fixture and tolerance](../tests/unit/test_membrane_insertion.py#L145) · [Two-version comparison](../tests/unit/test_membrane_insertion_v2.py#L203)

The same field solve gives **+0.051603 pJ** with the sum of squares. Substituting that heat alone in a separate diagnostic run exposed an electrode accounting failure. The unmodified field calculation gives **−3.638 × 10⁻¹² C** of bath image charge for this single patch. With the sum-of-squares heat and the known single-patch image charge of zero substituted, both runs completed. Multi-patch worlds can have real image charge at individual baths. The single-patch control isolates the two calculations involved in this refusal. [Image charge and heat](../src/cells/models/pump_composite_adapter.py#L985) · [Diagnostic controls](checks/membrane_insertion.py)

The lead assigned the robustness fix to the operators owner. The proposed change uses sum-of-squares heat and a cancellation-free image charge exact for one patch. A bitwise comparison of recorded worlds determines whether it lands with the declared numerical freeze batch. The failed comparison above records the original engine behavior. [Existing heat calculation for charge-following transfer](../src/cells/models/pump_composite_adapter.py#L1095)

```json
{
  "engine_revision": "06e25525a39f3a2995bd5aa26a7e38bd67b211c3",
  "model": "resolved_pump_composite@1", "inner": "resolved_pump_tissue@3",
  "operators": ["scheduled_membrane_insertion@1", "scheduled_membrane_insertion@2"],
  "backend": "cpu", "dtype": "float64", "jax": "0.11.1", "jaxlib": "0.11.1",
  "half_step_s": 0.0005, "end_s": 0.001,
  "control_ratios": [0, 0.000001, 0.5, 1, 5, 1000], "control_cases_passed": 12,
  "max_control_relative_heat_error": 1.857494947841975e-14, "heat_rtol": 1e-9,
  "stress_ratio": 1.7e16, "stress_specific_capacitance_F_per_m2": 8.5e14,
  "initial_capacitance_F": 1.6306360828084532e-11, "initial_charge_C": -1.2972730823853619e-12,
  "computed_heat_pJ": -0.04303697682917118, "reference_heat_pJ": 0.05160309734417014,
  "sum_of_squares_pJ": 0.05160309734417019,
  "computed_image_C": -3.637978807091713e-12, "reference_image_C": 0,
  "stress_runs": {"original": "both refused the first step", "heat_only": "both failed electrode accounting",
                  "heat_and_single_patch_image": "both completed"}
}
```

## 19 November 2026 · Passive proton leak

For `proton_constant_field_leak@1`, an open route carries free H⁺ inward when the outside concentration exceeds the reversal concentration. With `x = F V/(RT)`, inside-minus-outside voltage and evaluator `B`, Lean gives that concentration as `hIn × B(−x)/B(x)` on both engine branches. The analytic constant-field law reverses at `V = (RT/F) × (ln hOut − ln hIn)` and releases nonnegative instantaneous heat. Those results also apply to the engine’s real-arithmetic formula at zero and for `|x| ≥ 10⁻⁴`. All seven public theorems use the standard Lean axioms. [Proof](CellsProofs/Transport/ProtonLeak.lean) · [Engine flux and heat](../src/cells/laws/transport/proton_leak.py#L28) · [Bernoulli evaluator](../src/cells/laws/electrochemistry.py#L17) · [Goldman’s constant-field model](https://doi.org/10.1085/jgp.27.1.37)

Inside the small-voltage branch the polynomial shifts the reversal ratio. At `x = 0.00009`, an 80-digit calculation found `B(−x)/B(x) − exp(x) ≈ 1.582 × 10⁻³³`, below float64 spacing near 1. Halfway between the thresholds the polynomial gives outward flux with a positive inward electrochemical drive. This limits the engine docstring’s unconditional instantaneous-heat sign claim. [Reversal calculation](checks/proton_leak.py) · [Engine heat contract](../src/cells/laws/transport/proton_leak.py#L35)

**Lead decision.** A numerical tolerance is sufficient. The instantaneous proton heat feeds the step booking. The charged leak uses the solver’s tableau, and the 16 ε negative-share floor applies to routes eligible for exact booking. The lead will clarify the heat docstring. Exact nonnegativity applies to the analytic law, with the polynomial and float64 covered to numerical tolerance. [Route selection](../src/cells/kinds/passive_routes.py#L246) · [Step booking](../src/cells/kinds/passive_routes.py#L500) · [Exact-share floor](../src/cells/kinds/passive_routes.py#L458)

Twelve compiled CPU float64 cases covered opposing drives, the Nernst crossing, blocking, partial opening and both sides of the two branch boundaries. The flux reference uses 70-digit Decimal arithmetic. In a 4 ms `resolved_pump_tissue@3` run, the buffered cell initially took up **3.310 × 10⁻⁶ fmol/s**. Using total intracellular proton equivalents in the reference gave **−3.183 fmol/s**. Two four-core runs took 13–16 s, and three existing law and tissue tests passed. [Driver](checks/proton_leak.py) · [Flux reference](../validation/betse/junction_transport/check.py#L10) · [Independent buffer closure](../validation/compartment_ph/ph_reference.py#L167) · [Tissue fixture](../tests/unit/test_proton_buffer_kind.py#L258)

```json
{
  "engine_revision": "1dee280f681af373071079c5f9b5921725dc7ed3",
  "model": "resolved_pump_tissue@3", "law": "proton_constant_field_leak@1",
  "backend": "cpu", "dtype": "float64", "component_cases": 12,
  "max_flux_error_fmol_s": 1.543812817544248e-20, "flux_atol_fmol_s": 4.7124e-17,
  "max_heat_error_pJ_s": 2.0328790734103208e-19, "heat_atol_pJ_s": 1.214613282895345e-16,
  "opposed_flux_fmol_s": -1.9698929665489864e-5, "nernst_residual_fmol_s": 4.3159515760814405e-21,
  "small_voltage_x": 0.00009, "outside_inside_ratio_shift": 1.581812000278e-33,
  "end_s": 0.004, "initial_voltage_V": -0.02151770525721294,
  "free_inside_mM": 6.309573444801929e-5, "total_inside_mM": 25.000063095734447,
  "free_outside_mM": 3.981071705534969e-5,
  "initial_inward_fmol_s": 3.3097843238305726e-6, "reference_inward_fmol_s": 3.309784324017176e-6,
  "using_total_inward_fmol_s": -3.183387556995154, "booked_heat_pJ": 1.1771717405987001e-8
}
```

**Biological evidence.** Schilling et al. measured reversal of an activated proton current in Jurkat T cells at 20–23 °C. Figure 2E gives a fitted slope of **−47 mV per unit of outside-minus-inside pH** across six gradients, alongside an ideal Nernst slope of **−58 mV per pH unit**. The observed shift has the predicted direction and is 11 mV per pH unit shallower. The figure reports group means and standard errors. Uncertainty in the fitted slope and the relation between pipette pH and intracellular pH matter for a quantitative comparison. The current amplitude also depends on channel opening. Biological validation of the Cells leak remains open. [Schilling et al., Fig. 2E and Methods](https://doi.org/10.1113/jphysiol.2002.028878)

## 19 November 2026 · Passive neutral permeation

For `passive_neutral_permeation@1`, the zero-valence specialization of the existing constant-field theorem gives inward flux `J = scale × (cOut − cIn)` at any voltage. In a closed pair of fixed positive volumes, the outside-minus-inside concentration difference changes at rate `−k × (cOut − cIn)`, with `k = scale × (1/vIn + 1/vOut)`. The three Lean theorems use the standard axioms `propext`, `Classical.choice` and `Quot.sound`. [Neutral proof](CellsProofs/Transport/NeutralPermeation.lean) · [Engine law](../src/cells/laws/routes/passive_permeation.py#L43) · [Tissue rate bound at full opening](../src/cells/kinds/passive_routes.py#L553)

Five compiled CPU float64 cases exercised both directions, equilibrium, a blocked route and partial opening. With 1 fmol inside 0.5 pL and 2 fmol outside in 2 pL, the solute flowed outward at 50 fmol/s. Following the amount difference would reverse that result. In a separate 20 ms `resolved_pump_tissue@3` run, both final compartment amounts agreed with the independent closed-form solution within the existing relative tolerance. The driver took 9.94 s on four cores and three existing tests passed in 12.21 s. Figure 3 of Lande et al. supplies urea-flux time courses for three liposome compositions. A quantitative comparison needs the gradients, area and permeability of a matched preparation. [Lande et al., Fig. 3](https://doi.org/10.1085/jgp.106.1.67) [Driver](checks/neutral_permeation.py) · [Analytic reference](../validation/passive/passive_reference.py#L66) · [Tissue fixture and tolerance](../tests/unit/test_passive_routes_kind.py#L64)

```json
{
  "engine_revision": "f130a109ad8861ce114f0f6fea3ece524465e80f",
  "model": "resolved_pump_tissue@3", "law": "passive_neutral_permeation@1",
  "backend": "cpu", "dtype": "float64", "component_cases": 5,
  "max_flux_error_fmol_s": 7.105427357601002e-15,
  "unequal_volume_inward_flux_fmol_s": -49.999999999999986,
  "end_s": 0.02, "reference_rate_per_s": 99.99999999999999,
  "inward_transfer_fmol": -0.0002160443856244789, "reference_transfer_fmol": -0.00021616617919084682,
  "max_final_amount_error_fmol": 1.2179356636795365e-7,
  "max_final_amount_relative_error": 0.0001700632756849268, "final_amount_rtol": 5e-4
}
```

## 19 November 2026 · Biological evidence review

The first literature handoff covered 11 of the 12 claims registered at review time. The reaction time courses below give a direct comparison of two measured pools. At this checkpoint, 11 biological claims were open and the retrospective RPTEC comparison was not assessable. [Claim index](README.md#proof-index) · [RPTEC closeout](../reports/BIO003_PILOT_CLOSEOUT.md)

**Reaction inventory.** Eicher et al. measured glucose-6-phosphate and fructose-6-phosphate separately by ³¹P NMR. In their supplementary workbook `supp_data.ods`, the upper block of sheet `PGI` contains five time courses of peak integrals expressed in mM. For dataset 1, summing cells B4 and C4 gives 8.395747 mM at 1.33 min. B30 and C30 give 7.782390 mM at 35.91 min. The measured soluble pool changed by **−0.613357 mM (−7.31%)**. Three of the five courses decreased between their own first and last readings and two increased. Figure 4A reports a nominal starting condition and rounded endpoints with 60° pulses. Figure 5 uses 90° pulses. To interpret the drift, quantify the shared calibration uncertainty and any unobserved pools. Only the first listed acquisition has raw data in the supplement. Its metadata give 0.950 mL and 1.40 min per acquisition. The standard assay gives 1.00 mL and the workbook uses 1.33 min. Per-course volumes and timing remain unresolved. [Reaction claim](claims/reaction-inventory.md) · [Eicher et al., Figs. 4–5 and §3.3](https://www.mdpi.com/2218-1989/2/4/818) · [Publisher’s workbook and spectra](https://mdpi-res.com/metabolites/metabolites-02-00818/article_deploy/metabolites-02-00818-s001.zip)

| Claims | What the published evidence can test |
| --- | --- |
| Junction gradient, reversal, blocking and transfer orientation | Figure 2B of Palacios-Prado and Bukauskas tracks a charged tracer moving between two cells near zero junction voltage. The flux trace is normalized. Zonta et al. estimated **226 ± 75 calcein molecules/s per open Cx26 channel** at a 125 μM gradient. Only the donor was voltage-clamped during that transfer interval. Figure 1 of Wang and Veenstra shows paired electrical currents. The bovine block and washout traces are **Wang et al. (2010), Fig. 2E–F**. A species-specific rate needs ion or tracer calibration, and a quantitative blocking test needs a residual detection limit. [Tracer](https://pmc.ncbi.nlm.nih.gov/articles/PMC2736430/) · [Calibrated calcein flux, Fig. 1A–C](https://doi.org/10.1186/1478-811X-11-15) · [Paired currents](https://pubmed.ncbi.nlm.nih.gov/9101407/) · [Block study and byline](https://pubmed.ncbi.nlm.nih.gov/20089928/) |
| Extracellular face direction and dissipation | Weber et al. (Fig. 6) measured net current reversal across a claudin pore. Galvez et al. (Fig. 3 and Tables 1–2) measured sodium tracer fluxes in epithelia with active uptake. Passive-face power needs signed net flux, activities and voltage across the same passive path. [Claudin recordings](https://elifesciences.org/articles/09906) · [Sodium flux measurements](https://www.zoology.ubc.ca/~woodcm/Woodblog/wp-content/uploads/2016/07/Galvez-et-al.-2008-In-Vitro-Cell.pdf) |
| Regional transfer and reaction–transport inventories | Kuki et al. (Figs. 3–4) compared myocardial K⁺ depletion and coronary effluent loss in separate preparations. Fausto (Fig. 1) tracked carbon-6 label across tissue, perfusate, bile and CO₂. A closure residual needs amounts on a common boundary and time interval, with sampling and omitted pools accounted for. [Heart potassium](https://doi.org/10.1161/01.RES.67.2.401) · [Liver tracer](https://doi.org/10.1042/bj1290811) |
| Enzyme and substrate inventories | The isomerase NMR study resolves bound ligand states. The chymotrypsin mass spectra resolve an enzyme intermediate. Testing both inventories needs calibrated amounts of free enzyme, substrate, complex and product in the same preparation. [Bound states, Figs. 3–5](https://pmc.ncbi.nlm.nih.gov/articles/PMC1794347/) · [Enzyme intermediate, Figs. 1–3](https://www.derekwilsonlab.ca/userfiles/files/TRMS_Applied_to_Enzymes.pdf) |
| RPTEC C3 voltage | Bonzanni et al. (Fig. 3C) reported 20 cells across three experiments. The ±2 mV in the Cells record is figure-reading uncertainty. Experiment-level uncertainty for the +3.41 mV prediction residual is unresolved. [Primary study](https://doi.org/10.1242/bio.048553) · [Existing comparison](claims/rptec-voltage-c3.md) |

**Single-site binding** was the missing claim. A primary lead is the human myoglobin oxygen-equilibrium study by Rossi-Fanelli and Antonini. Look for observed site occupancy across known free ligand values, record temperature and solution conditions, and identify which observations set the affinity and which test it. For oxygen pressure, report the solubility used to convert to dissolved concentration or compare the dimensionless pressure ratio at the same temperature. A myoglobin comparison would test the one-site curve in that preparation. [Cells binding claim](claims/single-site-binding.md) · [Human myoglobin study](https://pubmed.ncbi.nlm.nih.gov/13584010/)

**Research follow-up.** I reproduced the proposed within-figure comparison for human myoglobin at 10 °C. Of the first five published digitized points, fitting the first and fourth gave a half-saturation pressure of 0.3311 Torr. The other three had a root-mean-square occupancy residual of 0.0422. This retrospective split shares a preparation and a figure, with unknown pointwise uncertainty. The PGI workbook gave first-to-last changes in measured G6P + F6P of −0.613357, −1.534898, +0.099302, +0.391083 and −0.207509 mM for datasets 1–5 respectively. Both biological assessments remain open. [Myoglobin experiment](https://pubmed.ncbi.nlm.nih.gov/13584010/) · [Caltech’s Fig. 2 digitization](https://bi1.caltech.edu/2017/code/t05_nonlinear_regression.html) · [PGI workbook](https://mdpi-res.com/metabolites/metabolites-02-00818/article_deploy/metabolites-02-00818-s001.zip)

## 19 November 2026 · Single-site binding and face-power units

For `rapid_binding@1`, Lean derives the bound fraction from equal forward and reverse rates and recovers the same fraction from the two form weights used by Cells. The local proof specializes the Langmuir argument to a free ligand concentration and a dissociation constant, both in mM. The comparison ran the compiled law on all thirteen manufactured S1 states and the stage read on the first state in `resolved_pump_tissue@3`. Reference tolerances are twice the recorded floor on the log of each concentration. A common binder total cancels when taking the ratio of two bound fractions. The driver took 5.79 s on four CPU cores. Three existing kernel and tissue checks passed in 6.59 s. Experimental binding data remain open. [Binding proof](CellsProofs/Chemistry/SingleSiteBinding.lean) · [Upstream theorem](https://github.com/ATOMSLab/LeanChemicalTheories/blob/00841fedb86c0af282f515eda7e83a525a42e048/src/adsorption/langmuir_kinetics.lean) · [Driver](checks/single_site_binding.py) · [Independent reference design](../validation/core_seams/references/README.md#L101) · [Tolerance calculation](../tests/unit/test_rapid_binding_kernel.py#L127)

```json
{
  "engine_revision": "9a5bc6b8211847888cbb83c41ad88941bac19213",
  "model": "resolved_pump_tissue@3", "law": "rapid_binding@1",
  "backend": "cpu", "dtype": "float64", "reference": "S1", "states": 13,
  "kd_mM": 9.999999999999994e-5, "fraction_range": [0.038286503882254776, 0.999000999000999],
  "max_fraction_error_vs_reference": 3.3306690738754696e-16,
  "max_fraction_error_vs_formula": 1.1102230246251565e-16,
  "total_ligand_control_failures": 13, "tissue_state_0_fraction": 0.5812579461704979
}
```

For `logmean_electrodiffusion@1`, the default proof checks the exact scale from fmol/s × J/mol to pJ/s. An optional import checks the physical dimensions using ATOMS Lab's amount, time and energy. A first build of upstream revision `de263eed` on Lean 4.19 failed on the newer Mathlib matrix-rank module name. Changing that one import in the build copy let both upstream modules compile. Omitting the molar denominator in a negative control left an uncancelled amount dimension and Lean rejected the equation. The dimension proof uses `propext` and `Quot.sound`. The two binding theorems and scalar conversion also use `Classical.choice`. With compiled Mathlib available, the optional check took 10.09 s including the first source download. Warm default builds measured 4.01 s before the additions and 3.75 s afterward on this checkout. [Units check](checks/units/FacePower.lean) · [Reproduction script](checks/units/check.sh) · [Engine multiplier](../src/cells/numerics/surface_transport.py#L312) · [Pinned package](https://github.com/ATOMSLab/LeanDimensionalAnalysis/tree/de263eed945693058ef2b8a1fa56c2ec5642ea7a) · [SI prefixes](https://www.bipm.org/en/measurement-units/si-prefixes)

## 19 November 2026 · Extracellular face electrodiffusion

Eight Lean theorems check the two log-ratio branches, positivity and symmetry of the implemented mean (including its small-gradient polynomial), flux reversal, equilibrium, direction and instantaneous dissipation per species and per face. They use the standard axioms `propext`, `Classical.choice` and `Quot.sound`. The force is sender minus receiver electrochemical potential. The direction equivalence requires a positive face coefficient. [Face proofs](CellsProofs/Transport/LogMeanFace.lean) · [Mean](../src/cells/numerics/extracellular_field.py#L48) · [Flux and power](../src/cells/numerics/surface_transport.py#L292)

The development comparison ran eleven CPU float64 cases and one closed `resolved_pump_tissue@3` world with `logmean_electrodiffusion@1`. For each active species and face at each observation time, the independent scalar mean and the declared geometry gave a reference flux. The driver took 17.46 s on four cores. Sixteen existing surface and scalar-reference tests passed in 8.91 s. [Inputs and JSON results driver](checks/logmean_face.py) · [Independent reference](../validation/tissue/surface_reference.py#L13) · [Tolerances](../validation/tissue/surface_protocol.json#L27)

At zero voltage, concentrations of 100.00000000000001 and 100 mM gave a positive reference flux and zero computed flux. The engine subtracts the two rounded logs in its driving force. The difference falls within the protocol's absolute flux tolerance. At a resolved gradient, deliberately reversing the flux and both endpoint bookings conserved total material but produced negative power and failed the direction check. These are development checks under supplied or simulated endpoint conditions. Biological face-flux measurements remain open.

```json
{
  "engine_revision": "c9549dfc553ce2e9cce5d05160c24b1879e3077b",
  "backend": "cpu", "dtype": "float64", "component_cases": 11,
  "flux_atol_fmol_s": 3e-12, "physical_rtol": 3e-10,
  "opposed_flux_fmol_s": -0.0004999999999999968,
  "reversed_flux_fmol_s": 0.0004999999999999968,
  "balanced_flux_fmol_s": 3.361730104660899e-18,
  "adjacent_float64": {"flux_fmol_s": 0, "reference_fmol_s": 1.4210854715202002e-18},
  "reversed_flux_control": {"total_rate_fmol_s": 0, "power_pJ_s": -4.522364735283246e-5},
  "tissue": {
    "model": "resolved_pump_tissue@3", "law": "logmean_electrodiffusion@1",
    "solver": "imex_ars222_face_electromigration@1", "samples_species_faces": [3, 4, 5],
    "max_flux_error_fmol_s": 1.496198998029996e-17, "max_abs_transferred_fmol": 9.758954574665261e-6
  }
}
```

## 19 November 2026 · Regional reaction and transport balance

Lean checked the regional balance for a reaction–transport–reaction step and its whole-graph corollary. The proof uses the earlier chemistry theorem separately on each reaction half-step. The transfer theorem cancels every internal edge. Only the reactions inside the chosen region need to balance its inventory. Both results use the standard Lean axioms `propext`, `Classical.choice` and `Quot.sound`. [Regional proof](CellsProofs/Tissue/ReactionTransport.lean) · [Engine split order](../src/cells/models/pump_composite.py#L1308)

The development comparison ran one 50 ms step of `resolved_pump_composite@1` with `local_species_reactions@1` and the `resolved_pump_tissue@3` face solver. Four of the twelve finite extracellular compartments formed the region. A and B interconverted there, while one boundary face brought material in and the other carried it out. Both the individual species balances and the A + B inventory passed. Reversing the larger boundary face in the recorded transfers failed the regional check and passed the whole-chain check. The driver took 17.99 s on four CPU cores. The existing 200-step passive-chain test against the independent reference passed in 19.76 s. [Inputs and driver](checks/regional_balance.py) · [Closed pair](../validation/morphogenesis/mg0c_turing.py#L180) · [Reference test](../tests/unit/test_species_reactions_composition.py#L84) · [Tolerance rule](../tests/unit/test_species_reactions_composition.py#L321)

```json
{
  "engine_revision": "030bd02a5f4bb74d15ef8bde4fdf1db03f69b801",
  "backend": "cpu", "dtype": "float64", "step_s": 0.05,
  "region": ["node_2", "node_3", "node_4", "node_5"],
  "region_balance": {
    "inventory_change_fmol": 1.2526038874940276e-6,
    "boundary_inflow_fmol": 1.2526038874941343e-6,
    "crossing_faces_fmol": {"face_1": 3.5748138477117313e-6, "face_5": -2.322209960217597e-6},
    "reaction_extent_fmol": 1.7563691429785305e-5,
    "max_species_residual_fmol": 9.147955830346444e-20,
    "residual_fmol": -1.0672615135404184e-19, "tolerance_fmol": 5.578917767468619e-17
  },
  "whole_chain": {"residual_fmol": -1.6263032587282567e-19, "tolerance_fmol": 1.7053025658242405e-16},
  "reversed_face": {
    "id": "face_1", "region_residual_fmol": 7.149627695423356e-6,
    "whole_chain_residual_fmol": -1.6263032587282567e-19
  }
}
```

## 19 November 2026 · Closed enzyme reactions

Lean 4.19.0 checked the general conservation theorem, the two enzyme-fixture inventories and the missing-enzyme counterexample. All four use only the standard Lean axioms `propext`, `Classical.choice` and `Quot.sound`. Four additional equalities matched the fixture’s integer columns and weights to the Lean definitions. Replacing the catalytic products with P alone made the column equality fail in Lean. [General theorem](CellsProofs/Chemistry/Stoichiometry.lean) · [Fixture proofs](CellsProofs/Chemistry/Enzyme.lean) · [Declaration](../validation/tissue/species_reactions_fixtures.py#L248)

The development comparison ran one JIT-compiled half-step of `local_species_reactions@1` on `resolved_pump_composite@1` from `enzyme_recipe(1e-12)`. At `cell_0`, X counts substrate (S + C + P) and Y counts enzyme (E + C). The driver took 11.51 s on four CPU cores, including Lean’s declaration check. The two existing tests for stored amounts and refusal of an unbalanced reaction passed in 3.05 s. [Driver and JSON output format](checks/closed_enzyme.py) · [Amount and inventory tolerances](../tests/unit/test_species_reactions_halfstep.py#L275) · [Refusal case](../tests/unit/test_species_reactions_refusals.py#L119)

```json
{
  "engine_revision": "a124c937041353d395732a936a3d2b1001c2b63a",
  "backend": "cpu",
  "dtype": "float64",
  "half_step_s": 0.0125,
  "extent_fmol": {"binding": 1.2338087167211897e-6, "catalysis": 7.711641577505311e-9},
  "max_species_residual_fmol": 1.122318655111948e-20,
  "inventory_residual_fmol": {"X": -1.1206642938868419e-20, "Y": 6.776263578034403e-21},
  "inventory_tolerance_fmol": 6.938893903907228e-18,
  "missing_enzyme": {"inventory_change_per_catalytic_event": {"X": 0, "Y": -1}, "engine_admission": "refused"}
}
```

The conservation theorem applies to any signed reaction extents in exact arithmetic. The CPU result measures the implementation on this fixture. Reaction-rate accuracy and tissue-level composition are separate claims.

## 19 November 2026 · Junction transport

Eight Lean theorems cover the constant-field flux and finite-graph transfer accounting. The development comparison used engine revision `109a7355ed85`, CPU float64 and four CPU cores. The driver took 18.79 s, including the integrated `resolved_pump_tissue@3` world. The 11 component tests passed in 9.46 s. The largest per-cell rate difference from the reference was 1.36 × 10⁻²⁰ fmol/s against a tolerance of 3 × 10⁻¹⁴ fmol/s. Swapping the owners gave a 2.40 × 10⁻⁴ fmol/s discrepancy. The tissue’s potassium transfer reached 2.18 × 10⁻⁶ fmol and its maximum global material residual was 3.25 × 10⁻¹⁹ fmol. The pilot source was checkpointed in `627c376c`. [Comparison](checks/constant_field.py) · [Flux proof](CellsProofs/Transport/ConstantField.lean) · [Accounting proof](CellsProofs/Accounting/Transfer.lean)
