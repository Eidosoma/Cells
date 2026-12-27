# Cells proofs

Browse the [law and operator catalog](COVERAGE.md) by topic. Each claim lists its assumptions, Lean proofs, numerical checks and available biological evidence.

[Failing numerical checks](COVERAGE.md#failing-numerical-checks) · [Latest comparisons](PROGRESS.md) · [Paired wet-lab evidence](WET_LAB_EVIDENCE.md) · [Build](#build) · [CPU replays](#cpu-comparisons) · [Maintain the register](#maintaining-the-claims)

## Proof index

<!-- generated: claims-index -->

Direct Lean claims cover [75 of 75 laws](COVERAGE.md#registered-laws) and [40 of 40 operators](COVERAGE.md#registered-operators).

| Category | Registered laws with proof | Claims with proof | Numerical checks | Claims with biological evidence |
| --- | ---: | ---: | --- | ---: |
| [Membrane transport and osmosis](COVERAGE.md#category-membrane-transport) | 7 of 7 | 12 of 12 | 12 checked | 11 |
| [Ion channels and junctions](COVERAGE.md#category-channels-and-junctions) | 17 of 17 | 18 of 18 | 17 checked · 1 failed | 16 |
| [Pumps and cotransport](COVERAGE.md#category-pumps-and-cotransport) | 24 of 24 | 25 of 25 | 25 checked | 23 |
| [Reactions and binding](COVERAGE.md#category-reactions-and-binding) | 6 of 6 | 36 of 36 | 33 checked · 3 failed | 23 |
| [Molecular assembly and catalysis](COVERAGE.md#category-molecular-assembly) | 19 of 19 | 51 of 51 | 50 checked · 1 failed | 31 |
| [Tissue transport and conservation](COVERAGE.md#category-tissue-and-conservation) | 2 of 2 | 65 of 65 | 57 checked · 4 failed · 4 open | 36 |
| [Cell physiology](COVERAGE.md#category-cell-physiology) | — | 5 of 5 | 5 checked | 4 |
| **All topics** | 75 of 75 | 212 of 212 | 199 checked · 9 failed · 4 open | 144 |

[Paired wet-lab evidence](WET_LAB_EVIDENCE.md) covers 76 of 212 claims. Across 110 comparisons, two independent studies support the stated assumption in 58 and challenge it in 11. [Cells replay results](WET_LAB_EVIDENCE.md#cells-replay-results) flag 8 discrepancies. Of the original eight, D351 confirmed three findings and classified five as indications. It found no errors within the laws’ stated domains. [D351 ruling](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/docs/history/DECISIONS_D001_D400.md#d351-the-wet-lab-gap-diagnosis-three-rows-confirmed-none-wrong-inside-its-claimed-domain-fr-55-goes-to-normal-the-user)

<!-- /generated -->

[Tube networks](PROGRESS.md#fr67-tubes) have proofs of [when pressures exist](PROGRESS.md#fr67-pressure-existence), [unique edge flows](claims/tube-pressure-flow.md), [wall work](claims/tube-wall-work.md), [core and rim transport](claims/tube-layer-carriage.md) and [gross withdrawal limits](claims/tube-donor-reserve.md). A [two-loop example](PROGRESS.md#fr67-bridge) separates steady flow from wall relaxation. Check the [original wall load](PROGRESS.md#fr67-wall-trial) and [the tracer profile before reversal](PROGRESS.md#fr67-pulse). The [pressure-decay studies](PROGRESS.md#fr67-dynamic) leave the absolute time constant unresolved across labs. The FR-67 host comparisons await a published engine revision.

[D567 CPU replays](PROGRESS.md#d567-switch) passed all 112 four-state motor cycles, all 56 rate decisions and all six discrete copy checks. Checking integer totals in each connected group caught the two impossible records that passed the [D564 energy check](PROGRESS.md#d564-copy-audit). [Run the checks](#replaying-the-d567-checks)

[D571 periodic contact](PROGRESS.md#d571-periodic-response) passed all 208 earlier CPU checks. The meter itself matched the nearest reading on all 96 audit histories. Near depletion, the CPU accepted four zero and four negative [exact offers](claims/periodic-cube-response.md) as positive. After extreme signed returns, the meter retained the residual while the [uniform spectrum](PROGRESS.md#d571-periodic-mass) lost it in 12 of 24 cases. [Replay commands](#replaying-the-d571-checks)

[Two structural studies](WET_LAB_EVIDENCE.md#pair-switch-ring-orientation) found a large change in FliG orientation. The [four-state proof](claims/switch-cycle-balance.md) gives the condition for zero heat around the loop. [Live measurements](WET_LAB_EVIDENCE.md#pair-switch-ring-joint-trace) leave that loop unresolved. [Motor bias](WET_LAB_EVIDENCE.md#pair-motor-signal-bias) rises with active CheY signal, while [dwell distributions](WET_LAB_EVIDENCE.md#pair-motor-dwell-shape) differ across recordings.

[Swimmer mechanics](PROGRESS.md#d567-pivot) passed 256 CPU solves and 80 poses. The force-free check requires a consistent resistance matrix and body velocity map. The [swimming studies](WET_LAB_EVIDENCE.md#pair-swimmer-body-bundle) leave mechanical power open.

[D571 active channels](PROGRESS.md#d571-supply-read) read the same midpoint dose as 0.60 on the host and 0.50 in compiled CPU JAX near the normal threshold. Lean bounds the effect of dose error on availability. The [transport check](#replaying-the-d571-checks) compares potassium changes directly with a preloaded cell.

[D569 collective sensors](PROGRESS.md#d569-quad-replay) passed the seven precision checks and the original 20 scheduled transfers. A [separate supply test](PROGRESS.md#d569-source-boundary) found that a CPU JAX run booked zero supply in three cells near the normal threshold. The response agreed with the stored input in all 36 cases. [Four injected states](PROGRESS.md#d569-sensor-input) separately expose loss during addition. [Lean transfer bounds](claims/collective-team-score.md) · [Sensor studies](PROGRESS.md#d564-receptors) · [Replay commands](#replaying-the-d569-checks)

[Quinol oxidase](claims/quinol-oxidase-stall.md) passed all 90 CPU cases on D563. Doubling the quinone-to-quinol ratio at stall drove the reaction in reverse. Quadrupling oxygen at the same time restored stall. The [oxygen pulse studies](PROGRESS.md#d563-bd-pulses) support outward proton release. A direct measurement of the reversal remains open. [Proof and replay](PROGRESS.md#d563-quinol) · [Commands](#replaying-the-d563-checks)

[Pressure changes on D556](PROGRESS.md#d556-pressure) returned a closed membrane to zero applied pressure twice. Its volume changed during each pulse, leaving +0.0008144 pJ of cumulative work. A restart reproduced the row at the first return to zero and the three later rows exactly. [Pressure proof](claims/coupled-membrane-pressure.md) · [CPU replay](#replaying-the-d556-checks)

When a [closed membrane expands uniformly](claims/coupled-membrane-dilation.md) at fixed amounts, the enclosed volume scales with the cube of the length and the surface area with its square. Lean proves how those factors enter the chemical energy and force. All 32 CPU cases matched the prediction for energy and force on D552 and D556. In [reversible reactions](claims/saturable-reaction-balance.md), the same positive multiplier on both directions preserves the equilibrium. Closing the gate stops both directions even under a chemical drive. [Proofs and CPU checks on D552](PROGRESS.md#d552-replay) · [Replay commands](#replaying-the-d552-checks)

[Field timing and port balances](PROGRESS.md#d540-field-clock) agreed at every tick in 60 comparisons of split and unsplit steps with the same net transfers. Removing the saved corrections during contact left opposite errors of 2⁻⁵⁶ fmol on the two ports. A total alone would have missed them. [Lean proof](claims/moving-port-inventory.md#lean-proof) · [CPU replay](#field-clock-replay)

[Box contacts on D552](PROGRESS.md#d552-replay) passed all 16 field events and 80 allocation and return checks. Compiled CPU JAX now samples 1 and 2 mM in the two adjacent boxes that both read 2 mM on [D540](PROGRESS.md#d540-box-contact). The [exact proof](claims/overlapping-field-exchange.md#lean-proof) assumes correct voxel weights. Near-total depletion still exposes a separate rounding limit.

Each category opens its detailed claim table on GitHub. The [registry export](registry.json) identifies the engine revision used for the law and operator counts. A covered law or operator has at least one directly proved property, with its assumptions listed on the claim page. The last column includes partial biological evidence. Numerical results span several engine revisions. Each applies to the cases and revision in its linked record. [All registered laws](COVERAGE.md#registered-laws) · [Check the index against the live registry](#maintaining-the-claims) · [Design notes](ENGINE_LAW_VERIFICATION.md) · [Voltage pilot closeout](../reports/BIO003_PILOT_CLOSEOUT.md)

The [ATP synthase machine on D539](PROGRESS.md#d539-atp-synthase) passed 30 configurations and 22 controls. The [six clamp theorems](claims/atp-synthase-stall.md#lean-proof) relate voltage, pH and the water convention to zero net ATP production. The [wet-lab comparison](claims/atp-synthase-stall.md#biological-evidence) remains mixed.

On [D534](PROGRESS.md#d534-membrane), all 76 membrane cases pass. The two [power and heat failures on D530](PROGRESS.md#fr69-limits) and the [integer rotor allocation failure on D513](PROGRESS.md#d513-rotor-products) now have passing replays. The [division comparison](PROGRESS.md#d534-division) checks both slots in 16 events and tests 6,607 products in each of five execution modes.

The [failed numerical checks](COVERAGE.md#failing-numerical-checks) also include the earlier single-port and shared-voxel misses under extreme depletion on D552, binding feasibility, GARD v1 and the equilibrium derivative of the standalone reaction helpers.

All [nine checks that failed on D508](PROGRESS.md#d512-replay) pass on D512. The [D513 replay](PROGRESS.md#d513-replay) confirms the field results.

The [mitochondrial charge check](claims/mitochondrial-combined-charge.md) now covers the low-phosphate anchor and the 10 mM start. Both share the matrix charge invariant. Reusing the combined inventory would miss by 1.385 mmol of charge equivalents per litre of mitochondria. [Initial states, time steps and limits](PROGRESS.md#mt1b-g5-inventories)

With all outside voltages fixed and positive capacitance at every free cell, the diagonal capacitor solve gives the unique solution of the full charge equations. A test with a free outside node shows why that condition matters. Forcing the shortcut missed by 31.25 mV. Cells selected the full solve. [Proof and assumptions](claims/grounded-capacitor.md) · [Voltage and charge checks](PROGRESS.md#grounded-capacitor)

Across symmetric divisions, sum stocks over living cells and count reaction history from every generation. Lean proves this for any finite split tree under common kinetics and time steps. All 16 two-generation cases on D508 matched the undivided cell’s live stocks exactly. [Lineage proof](claims/reaction-division.md) · [Two-generation results](PROGRESS.md#d508-lineage) · [Sibling measurements](WET_LAB_EVIDENCE.md#pair-division-concentration-inheritance)

Five independently located reaction-rate zeros closed two passive cycles. In the wash replay, release from occupied sites raised free ligand about 50-fold in 10 ms after complete liquid replacement. [Cycle results](PROGRESS.md#passive-cycle-roots) · [Wash results](PROGRESS.md#division-and-wash) · [Surface and intracellular label](WET_LAB_EVIDENCE.md#pair-wash-transferrin-pools)

FR-89’s public saturable reaction law is declared inside the local species reaction operator. Its proof covers flux direction, equilibrium and dissipation across all eight affinity shares. After D499, both extreme-rate controls pass on CPU. The rate returns zero at equilibrium and the spectral check accepts the valid step. Independent rabbit-muscle measurements give equilibrium ratios of 0.298 and 0.300. The Wave 2 claims also cover finite-reservoir conservation and force-free motor power. [FR-89 proof and original failures](PROGRESS.md#fr89-saturable-kinetics) · [Repair and replay](PROGRESS.md#fr89-landed-replay) · [Paired equilibrium measurements](WET_LAB_EVIDENCE.md#pair-saturable-pgi-haldane-equilibrium) · [Reservoir face balance](claims/reservoir-face-balance.md) · [Force-free resistance](claims/force-free-shaft-resistance.md)

The two-reservoir solve now has a proof of invertibility from positive volumes and nonnegative conductances and timestep. Across the Item 5 CPU changes, all 616 saved arrays matched byte for byte in five release-window and restart worlds. Two independent fumarase experiments found greater conversion at two hours with added phosphate. Only one also measured the plateau in both arms. [Reservoir proof and direct solves](PROGRESS.md#fr84-reservoir-solvability) · [Release histories](PROGRESS.md#item5-release-history) · [Fumarase measurements](PROGRESS.md#fr89-fumarase-modifier)

The assembly cycle readout agrees with Mathlib’s finite graph theorem and an independent traversal on 3,963 connected examples. For CaV1.2, the compiled voltage gates agree with the reference equations. In a calcium-current experiment with 5 ms recovery, conditioning at −20 mV left about 75% of the peak measured after −40 mV conditioning. Cells retained about 99% across the experimental peak-voltage range. Two other studies leave recovery timing open. [Assembly proof](claims/root-assembly-cycle.md) · [CaV1.2 proof and protocols](claims/cav12-test-current.md) · [Paired calcium-current measurements](WET_LAB_EVIDENCE.md#pair-cav12-calcium-conditioned-peak)

The PEP-dependent sugar law consumes one PEP per sugar imported. Two independent labs support forward phosphate transfer. One measured 0.925 sugar per PEP against 1.00 in Cells. Across the respiratory laws, the nonpumping NADH cycle consumes a chemical proton at zero membrane current, and the quinol oxidase’s oxygen-dependent stall was replayed at every allowed proton count. Two labs measured 6.88–7.32 outward H⁺ per O₂ in the same wild-type oxidase, below the ideal eight-equivalent population. [Sugar transport and evidence](claims/sugar-phosphotransfer.md) · [NADH oxidation](claims/nonpumping-nadh-quinone.md) · [Quinol oxidase](claims/quinol-oxygen-proton.md)

The Hill transfer factor has a simple experimental signature. If independent IP₃ and calcium factors explain channel opening, increasing IP₃ gives the same fold change at both calcium levels. Two independent preparations gave gain ratios of about 6.42 and 1.84 against the predicted 1. The quantitative discrepancy concerns the use of the factor for whole-channel opening. [Proof and compiled replay](claims/hill-product-response.md) · [Both wet-lab comparisons](WET_LAB_EVIDENCE.md#pair-ip3-calcium-separable-opening)

Both ATP-synthase laws now have proofs of the direction of ATP turnover and its stall as fuel load changes. Independent bacterial and yeast experiments both required more proton drive at higher load. At ten protons per three ATP, Cells predicts +26.71 mV inside the bacterial +20 to +30 mV bracket. In yeast it predicts +0.6695 pH, just below the corrected +0.68 to +0.80 endpoint-fit range. [Proof and 36 compiled checks](claims/atp-synthase-stall.md) · [Two-lab comparison](WET_LAB_EVIDENCE.md#pair-synthase-ten-proton-stall-shift)

The two-step rotor stalls when opposing work per step equals the energy supplied by one ion. At fixed drive, increasing viscous drag slows forward rotation. Six measured sodium-motor speeds follow that ordering. The high-load torque plateau and the absence of a stopped sodium motor leave its quantitative stall open. [Proof and compiled controls](claims/serial-ion-rotor.md) · [Six measured loads](PROGRESS.md#fr78-serial-rotor)

The finite-field exchange proof accounts for heat when a changed staging volume mixes back into a uniform field. At extreme single-voxel depletion, all nine cases follow float64 rounding and rollback. Only three reach the requested endpoint exactly. Two experiments resolve local release, with complete donor-to-field recovery still open. [Field proof and numerical finding](claims/continuum-field-exchange.md) · [Paired measurements](WET_LAB_EVIDENCE.md#pair-finite-donor-field-recovery)

On the published multi-port engine, two opposing transfers restored the shared 1 fmol voxel and released 0.337166 pJ at 310 K. All 32 ordinary and 12 trace-stock heat observations passed. All six three-port allocations matched across declaration orders. At the exact positive endpoint of 3 × 2⁻⁵⁵ fmol, both two-port orders refused and rolled back. [Landed replay](PROGRESS.md#fr84-landed-multiport) · [Allocation and conservation](claims/overlapping-field-exchange.md) · [Heat balance](claims/overlapping-field-heat.md) · [Experimental scope](WET_LAB_EVIDENCE.md#pair-overlapping-donors-field-budget)

At a division boundary count the grid once. During an exchange subtract pending uptake from the cell and grid total. The published increment grid preserved a 2⁻⁴⁰ fmol transfer over a 55,000 fmol background and matched all 17 signed energy references in each backend. A combined run with division and changing active ports remains open. [Moving-port inventory](claims/moving-port-inventory.md) · [Increment arithmetic and rounding](claims/field-increment.md)

Both growth time grids recovered the same dilution work on D503 and D505. Rod heat and spherical electrical work matched fixed-charge predictions. Fixed radius fits steady elongation better than early widening. [Growth proof](claims/cell-growth-accounting.md) · [Growth results](PROGRESS.md#d503-growth) · [Rod widths](WET_LAB_EVIDENCE.md#pair-rod-width-growth-phase)

On D505, NumPy and four compiled CPU JAX modes agreed on all 60 growth decisions and all 60 voxel volume fractions. Both storage modes accepted equality at 3/32 and refused one ULP above 10%. An optimization barrier preserved division when the compiler knew the voxel volume. [Proof](claims/growth-voxel-limit.md) · [D505 replay](PROGRESS.md#d505-growth) · [D503 failure and compiler controls](PROGRESS.md#d503-voxel-limit)

When mixing conserves total ligand and buffer, Lean proves that equilibration of the chemical forms can only lower or preserve their ideal free energy. Eight cases passed across 22 NumPy and compiled CPU observations. Two independent labs measured ionization enthalpy and equilibrium constants. A direct measurement of the free-energy loss for a complete mixing event remains open. [Proof and replay](claims/buffered-field-mixing-heat.md) · [Paired experimental evidence](WET_LAB_EVIDENCE.md#pair-buffered-field-mixing-energy)

The thermodynamic audit now rejects incompatible reference intervals in either ordering. Five controls exercise incompatibility, a single touching point and positive-width overlap. [Interval proof and audit results](claims/joint-reaction-reference-intervals.md)

For two electroneutral symport laws, the product of free ion concentrations on each side determines transport direction. In duck red cells, net sodium entry changed sign between 50 and 100 mM external chloride. The 1:1:2 law predicts 64.47 mM from the initial concentrations. This single study tests direction. The exact reversal and absolute rate remain open. [Symport proofs and measurements](claims/reversible-electroneutral-symport.md) · [Compiled checks and independent-source review](PROGRESS.md#reversible-symport)

The site-uptake proof gives both the steady import rate and its error while occupancy changes. Two independent EGF studies measured bound and internalised ligand, but fitted rates still leave a held-out uptake comparison open. The rotor replay checks work and heat through reversal, and the division replay counts both daughters through growth and extinction. [Steady uptake](claims/steady-site-uptake.md) · [Paired EGF measurements](WET_LAB_EVIDENCE.md#pair-site-uptake-steady-occupancy) · [Rotor work and heat](claims/rotor-trapezoid-work.md) · [Both-daughter inventory](claims/both-daughter-inventory.md)

The loaded-rotor proof bounds the error in a trial rate using the exact equation residual. The pump proof covers entry into an initially empty potassium pool. For vesicle pores, two experiments link a visible opening to dye escape. A quantitative cargo-loss comparison still needs the pore state, vesicle volume and calibrated cargo amount for the same event. [Rotor rate](claims/loaded-rotor-rate.md) · [Empty-pool pump](claims/empty-pool-pump-rates.md) · [Paired pore evidence](WET_LAB_EVIDENCE.md#pair-vesicle-pore-dissolved-cargo)

The registered FR-51 channel blocker has proofs for changing voltage and for changing ion concentration on either side of a membrane. The compiled engine passed all 6,546 endpoint concentration checks. Two independent nerve studies support the direction of voltage-dependent proton block. The separate Kir2.1 registration stopped under §3 when the 10 mM trace could not be identified. Both the 10 and 20 mM curves remain unread and unscored. [Blocker proof and evidence](claims/fr51-weighted-channel-block.md) · [Concentration replay and fault controls](PROGRESS.md#fr51-concentration-bounds) · [Panama registration stop](PROGRESS.md#fr51-panama-holdouts)

In swollen hepatocytes ATP concentration fell while ATP amount rose slightly. Two rat liver studies found different proteolysis responses under different nutrient and preparation conditions. A quantitative comparison still needs a clearance rate matched to the preparation. [FR-65 proof and measurements](claims/fr65-turnover-volume.md) · [Saved-run check](https://github.com/Eidosoma/Cells/blob/ae349721e16b3bb4bc056c27b90d4f4bf43ffd83/tests/unit/test_shared_inventory_volume.py#L359-L392) · [Two-lab proteolysis comparison](WET_LAB_EVIDENCE.md#pair-liver-swelling-proteolysis)

The original reversible GARD v1 law can refuse an extreme catalyst ratio, and the rapid-binding solver can misclassify a ligand inventory at the limit of binary64 precision. The repaired XC0 initial charge check on main admits all 15 balanced inputs, including the two midpoint cases, and rejects both deliberately mischarged inputs. The repaired FR-38 retention check detects an unresolved export interval. Its separate survival check now accepts the one-step rounding discrepancy and still rejects a changed loss rate. The public pore-clock cutoff and all four lossless RNA fate records also pass their earlier controls. [Current failures](COVERAGE.md#failing-numerical-checks) · [XC0 rounding controls](claims/xc0-charge-anchor.md) · [Retention repair](PROGRESS.md#fr38-retention-window-repair) · [Survival repair](PROGRESS.md#fr38-survival-rounding) · [Pore-clock retest](PROGRESS.md#fr31-pore-endpoint-repair) · [Lossless RNA retest](claims/release-fate-export.md)

FR-42’s neutral arrival-time labels now have a proof and a compiled comparison. With constant loss and arrivals, every positive final amount up to the available supply determines a unique loss exponent. The label amounts sum to the physical pool. Enabling labels preserved all 42 shared history fields and 76 shared observations bit for bit in the tested tissue. With quadratic loss, the new cohort held 0.24999987 fmol at one second, against the exact ¼ fmol. [Finite-step proof and checks](claims/fr42-survival-exponent.md) · [Quadratic cohort and blank](claims/fr42-cohort-shares.md)

FR-38 follows a producer’s RNA through cell replacement. In a [two-replacement replay](PROGRESS.md#fr38-replacement-energy), the departing cell carried away its unfinished chains and attached RNA. Both machine-return policies preserved the energy balance with zero heat assigned to replacement.

Lean bounds the original producer’s RNA inside a replacement cell by the amount that returned. In registered v1, R1 failed and R2 was inconclusive. A follow-up traced R1 to a difference between gross and net loss. Registered v2 and v3 subsequently passed. In v3 the independent checker confirmed all nine runs, all three readout controls and detection of all 15 planted faults. [Producer balance and restart](claims/producer-replacement-rna.md) · [v1 verdict](https://github.com/Eidosoma/Cells/blob/81a98ca025ee662a0846aa13868dfc93fa87ea22/docs/DECISIONS.md#L9867) · [v2 verdict](../docs/history/DECISIONS_D001_D400.md#d381-fr-38s-second-registered-comparison-passes-and-its-independent-checker-agrees-the-pre-rename-stack-lands-fr-54-and-fr-57s-protocol-is-tagged) · [Independent v3 verdict](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/docs/DECISIONS.md#L1968)

## Biological evidence

Each row in the paired wet-lab register names the assumption, what each study measured and whether the groups collected independent data. The Cells replay column records what the law predicts for the shared observable, including fitted or missing inputs. The work lists show which claims have measurements ready to pair and which still need a second dataset. [Paired evidence](WET_LAB_EVIDENCE.md) · [Cells replay results](WET_LAB_EVIDENCE.md#cells-replay-results) · [Claims awaiting paired review](WET_LAB_EVIDENCE.md#awaiting-paired-review)

Two independent labs measured net taurine loss from red cells recovering from swelling. In trout, the four measured solute changes predicted water loss in sodium and water gain in potassium. Omitting taurine made both estimates worse. The reconstructed concentrations depend on the baseline, and separate production and loss rates remain open. [Flounder and trout measurements](WET_LAB_EVIDENCE.md#pair-fish-taurine-recovery) · [FR-65 turnover and water replay](PROGRESS.md#d508-turnover)

A red-beet proton pump stopped producing measurable current near −147 mV. Using its reported fuel energy and one proton per ATP from a separate assay, Cells predicts −171.66 mV. The paper gives no uncertainty for that endpoint. [Charged and neutral cargo proof, replay and measurement](claims/atp-cargo-stall.md)

Two independent groups obtained different sodium–calcium exchanger reversals in guinea-pig heart muscle. The 3:1 law gives −21.15 mV for early whole-cell currents measured at −22 ± 2 and −19 ± 4 mV (SEM). For an excised patch at 25 mM internal sodium, it gives −62.10 mV against a measured +5.0 mV. The predictions use the supplied ion concentrations. [Paired recordings](WET_LAB_EVIDENCE.md#pair-ncx-ventricular-current-reversal) · [Proof, measurements and scope](claims/sodium-calcium-exchanger-reversal.md)

Two independent Kir2.1 patch-clamp studies put the steep component of spermine block near five effective charges. In another pair, yeast and plant vacuoles both showed a positive pump-reversal shift when the lumen was acidified. The measured shifts were smaller than the fixed-fuel, tightly coupled prediction. The plant recordings leave the fuel activity quotient open. [Kir block](WET_LAB_EVIDENCE.md#pair-kir-spermine-steep-valence) · [Vacuolar pump](WET_LAB_EVIDENCE.md#pair-vacuolar-pump-lumen-gradient) · [Native replays, measurements and scope](PROGRESS.md#preparation-evidence-review)

Two labs saw both fast and slow closure of wild-type Cx43 at the same −100 mV step. A single relaxation time misses a phase in both preparations. In squid axons, two studies agree that replacing external sodium with potassium depolarizes the membrane, while transferring the original permeability ratios overpredicts the shift in a perfused axon. [Cx43 timing](WET_LAB_EVIDENCE.md#pair-cx43-single-exponential-clamp) · [Squid voltage](WET_LAB_EVIDENCE.md#pair-squid-potassium-substitution) · [Measured values and native comparisons](PROGRESS.md#paired-membrane-physiology)

In two independent albumin experiments, total calcium rose by at least as much as free calcium, as the equilibrium binding proof predicts with other free ligands fixed. The experiments leave free magnesium incompletely controlled. Two fluid POPC studies also found larger molecular areas on warming. A Cells vesicle reproduces that difference when supplied the footprint for each temperature. [Albumin measurements](WET_LAB_EVIDENCE.md#pair-albumin-calcium-buffering) · [POPC measurements](WET_LAB_EVIDENCE.md#pair-popc-temperature-footprint) · [Proofs and CPU results](PROGRESS.md#paired-calibration-and-leaflet-packing)

Two labs measured half-activation of rat SK2 near 0.7 µM calcium. Its timing is harder to reproduce with one closing rate. At low calcium a third study reported an approximately 80 ms rise from 20% to 80%, above the 48.1 ms ceiling inferred from its mean washout at high calcium. A separate study recorded decay after 0.5 and 10 µM pulses into the same nominally calcium-free bath. Closing at two different final calcium levels remains open. [SK2 closing measurements](PROGRESS.md#fr55-sk2-closing) [Dose comparison](WET_LAB_EVIDENCE.md#pair-rsk2-calcium-midpoint) · [Timing proof, CPU replay and measurement limits](PROGRESS.md#paired-transport-and-membrane-measurements)

In a measured nucleotide pool, upstream depletion and downstream product predicted 0.822 mM UTP at seven hours, compared with 0.955 ± 0.350 mM measured (SD). The FR-43 development replay checks how much each of two writers contributed and which volume each used. [Shared-pool proof, native runs and measurements](claims/fr43-shared-writers.md)

Deterministic assembly reactions reverse direction across equilibrium and dissipate free energy. Two measured enzyme time courses show opposite net conversion from opposite starting sugars. In a separate rabbit-muscle preparation the kinetic inputs gave a Cells stall ratio of 0.32, compared with a measured F6P/G6P ratio of 0.30. [Reaction proof, compiled checks and measurement limits](claims/rate-equation-flux.md)

The reaction integrator preserves closed material inventories through its stages and dense output in exact arithmetic. A partially purified enzyme assay recovered 100.2% of the initial G6P + F6P at 30 minutes. In one cell-extract course the measured pair fell by 22.29%, limiting which experiments can test the closed-pool assumption. [Conservation proof, native replay and both assays](claims/rosenbrock-inventory.md)

Mobile carriers can move a ligand even at zero net binder flux. Rabbit heart cells show faster acid arrival with carbonic buffer, and myoglobin increased initial oxygen flux across a polymer film. The Cells comparison follows free and bound ligand separately to both ends of a face. [Measurements, proof and compiled tissue comparison](claims/forms-face-carriage.md)

How long does released RNA survive? A purified bacterial assay measured the fraction detached, a human ACTB time course gave a 3.35 min chromatin-association half-time, and yeast ASH1 counts declined with a reported half-life of 6.1 ± 2.8 min in 21 cells. Each measurement answers a different part of the question. The Cells chase fraction still needs a cohort marked at detachment and counted again after its marking window closes. [Three measurements, denominators and sources](claims/release-window-survival.md#biological-evidence)

After delivery, placental lactogen RNA remained detectable in maternal plasma in 4 of 13 women at two hours. In a separate mouse-cell study, recipients unable to make the assayed RNA carried about 370 donor copies per cell at 24 hours. These results test persistence of a source-specific signal and donor attribution. Gross return rates remain open. [RNA measurements and limits](claims/producer-replacement-rna.md#biological-evidence)

Thirteen mitochondrial recordings provide three measured proton-current reversal voltages. Cells reverses in the measured direction at all three gradients. Each predicted voltage falls within its group’s descriptive 95% interval for the mean. Absolute leak current requires a separate calibration. [Measured voltages, uncertainty and proof](PROGRESS.md#mt1b-buffered-reversal)

In two mock-treated mouse dendritic-cell replicates, heavy-labelled Actn1 accounted for 17.19% and 10.11% of the paired isotope signal at five hours. The two measurements show how to observe a cohort fraction. Amino-acid recycling limits how closely that fraction follows newly made protein. A common loss rate across cohorts remains open. [Measurements and source accessions](claims/fr42-cohort-shares.md#biological-evidence)

Five held-out DOPC rupture rates passed the registered two-sided temperature test. Cells also predicts how the opening and release share the heat. An independent temperature series measured local rotational viscosity, and a nanoscale fluctuation experiment estimated surface viscosity at one temperature. The heat split and the temperature dependence of friction at a critical pore remain open. [Rupture rates and experimental limits](claims/vesicle-pore-rate.md#biological-evidence) · [Heat and viscosity evidence](claims/vesicle-pore-heat.md#biological-evidence)

During mechanical division of a liposome, one daughter can rupture while its sibling survives. Cells now reconciles the returned material in both runners. The experiment measured sibling fluorescence and external dye spreading in separate analyses. A same-event measurement of where the ruptured daughter’s contents went remains open. [Rupture at birth](claims/vesicle-birth-returns.md) · [Sibling fates, Fig. 1d](https://ceesdekkerlab.nl/wp-content/uploads/2019/08/Mechanical-division-of-cell-sized-liposomes.pdf#page=2)

The osmotic volume law has **mixed biological evidence**. Fujiwara and Yanagisawa’s liposomes shrank to about 25% of their starting volume, against 24.56% predicted without fitting. Viallat’s independent single-vesicle measurement gave 31.4% against 30.9%, with a decrease in apparent membrane area. Wolfisberg’s four later volumes were below prediction. In Bhatia’s vesicle, the outer-contour uncertainty spans the difference after accounting for the inward tube. [Paired deflation measurements](WET_LAB_EVIDENCE.md#pair-vesicle-deflation-direction) · [Claim and primary sources](claims/osmotic-vesicle-volume.md#biological-evidence)

At the same growth rate, measured fractions of mRNA-bound ribosomes in *E. coli* ranged from 31% to 65% across three nutrient limitations. In hamster cells, tracer measurements followed residues in unfinished and released protein separately. These experiments give observables for the two polymerisation balances. A quantitative Cells comparison still needs matched conditions and pool definitions. [Machine occupancy](claims/polymerisation-machines.md) · [Residues in transit and released](claims/polymerisation-residues.md)

In a purified *E. coli* experiment, polymerase remained on DNA after RNA release in 87 of 100 selected traces. Separate recordings also detected new RNA synthesis by retained polymerase. Both Cells options for returning polymerase conserve its pool. The experiment leaves open when that polymerase becomes available to other templates. [Measurement and both engine comparisons](PROGRESS.md#fr38-terminal-inventories) · [Harden et al., Figures 1 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6978322/)

In a matched Cells control, a donor loses the same amount of labelled protein under transfer and degradation. A receiver gain or a clearance record distinguishes the mechanisms. Imaging of PSD-95 shows label spreading from one spine to two neighbors. The fate of the original label across the whole neuron over 48 hours remains open. Representing a neutral tracer by separate species rows can also change the heat attributed to mixing. [Matched donors](claims/transfer-or-degradation.md) · [Whole-cell balance](claims/regional-pulse-balance.md) · [Neutral label diffusion](claims/neutral-label-diffusion.md) · [Effect on booked heat](claims/label-mixing-power.md)

At 0 mV, the published Kv1.5 activation curves predict 72.1% retained current at pH 6.8 if both pH conditions share a maximum conductance. A separate pulse in the same study gave 74.5 ± 1.9% (SEM). At +100 mV with the same 10 mM external potassium, acidification had little effect on current. Applying only the measured midpoint shift to the default Cells gate gives 40.5% at 0 mV. With the voltage-only gate, changing extracellular pH gave zero midpoint shift in replays of two protocols whose measured shifts were +11.7 and +17.3 mV. FR-63 subsequently calibrated a pH shift for each of three preparations from its two measured endpoints. A held-out comparison remains open. A second pair tests how potassium affects acid-induced current loss. [Kv1.5 pH comparison](claims/kv15-ph-activation.md) · [FR-63 calibration and held-out candidates](../docs/FR63_CALIBRATION_REPORT.md) · [Potassium and pH replays](WET_LAB_EVIDENCE.md#pair-kv15-acid-potassium-interaction)

For Kv1.5 in HEK293 cells, a density-inhibition curve fitted to the two endpoints predicts a conducting fraction of 0.22 at 300 channels/µm². The same figure gives about 0.23 there, without a pointwise uncertainty. An independent channel count lets a fixed-gate current comparison distinguish changes in availability. [Density comparison](claims/channel-density-availability.md) · [Clamp proof](claims/clamped-channel-current.md)

The 20 November review examined yeast vacuolar pump reversal, vesicle rupture under steady tension, and fast and slow closure of Cx43 gap junctions. [20 November measurements and proposals](PROGRESS.md#biological-model-review) · [Current Cells replay results](WET_LAB_EVIDENCE.md#cells-replay-results)

The Cx43 polarity measurements bound the error of the registered single-gate law. The registered two-gate law satisfies the predicted amplitude relation on synthetic clamps and runs in the tissue host under its development flag. Resolving the mixed amplitude in a measured Cx43 trace remains open. [Measurements](PROGRESS.md#cx43-series-gates) · [Compiled comparison and host replay](PROGRESS.md#nov21-registered-series-and-withdrawal)

A serial dilution experiment follows free fluorescein through three successive exchanges, including the discrepancy at the third 80% wash. For uneven sampling, a separate experiment measured approximately 75% and 25% of stock dye concentration in two outlets carrying equal flow. Measuring the dye left in each region after a finite draw would test the Cells remainder prediction. [Measured dilution](PROGRESS.md#nov21-wash) · [Two-region draws and dye measurements](claims/two-region-sampling.md)

For partial pool withdrawal, one passive splitter collected a mean of 45.0% of each droplet’s beads in a nominal one-third branch. Another retained 28.2% of beads at a mean liquid fraction of about 27.2%. Those studies share investigators. An independent lab also observed beads in both daughter droplets. Testing count variance still requires bead counts and liquid volume measured on the same split. [Paired occupancy measurements](WET_LAB_EVIDENCE.md#pair-withdrawal-both-daughters-occupied) · [Count proof, measured fractions and uncertainties](claims/pool-withdrawal.md)

For finite-pool washes, tracer measurements distinguish what leaves the exterior, what survives inside a vesicle, and what can later enter another membrane. The deterministic shell also reproduces the predicted free-energy drop during refill. A direct experimental measurement of that drop remains open. [Washout and redistribution measurements](claims/pool-replacement.md#biological-evidence) · [Post-wash tracer counts](claims/fr47-shell-wash-recovery.md) · [Interval heat and experimental scope](PROGRESS.md#fr47-shell-interval-heat)

Two independent groups recovered human serum albumin from uncoated expanded PTFE after washing. One group also measured albumin in successive rinses. Estimating a common release rate requires comparable wash times and starting amounts of bound albumin. [Paired surface measurements](WET_LAB_EVIDENCE.md#pair-albumin-washed-eptfe) · [Wall retention proof and replay](claims/wall-wash-retention.md)

Yeast mitochondrial ATP synthase switched from hydrolysis to synthesis as the proton gradient increased. Across the lowest and highest nucleotide loads, the measured stall shifted by 0.74 pH units. The [three-proton model](claims/mitochondrial-stall-heat.md#biological-evidence) predicts about 0.74, with four intermediate points outside the combined interpolation limits. The [structural ratio of ten protons per three ATP](PROGRESS.md#synthase-gear-stall) predicts 0.67, just below the endpoint range of 0.68–0.80.

The [voltage and pH proofs](claims/atp-synthase-stall.md#lean-proof) identify when a change in water activity moves the stall point. The [four structural references](PROGRESS.md#synthase-clamps) distinguish ideal proton counts from ratios inferred at zero ATP turnover.

In isolated rat liver mitochondria the intermembrane space was up to 0.5 pH units more acidic than the bath. The three-compartment control shows that substituting bath pH can reverse the predicted leak. The uncoupled mitochondrial gradient remains a separate measurement target. [Proton compartment and experimental scope](PROGRESS.md#mt1b-local-proton-read)

The catalog gives each measurement, its primary source and the part of the law it tests. **Partial evidence** means the literature measures a relevant part of the claim and a full biological verdict remains open. **Not assessable** means a recorded comparison has too much uncertainty for a verdict. The studies and their figures are linked in each row. [Literature review](claims/incoming/biological-evidence.md) · [Pump flux, charge and ATP measurements](claims/incoming/pump-charge-evidence.md) · [PGI worksheet audit](claims/incoming/pgi-evidence.md) · [Publisher’s PGI workbook and spectra](https://mdpi-res.com/metabolites/metabolites-02-00818/article_deploy/metabolites-02-00818-s001.zip)

Three measured rupture rates at each of two temperatures give FR-31 a disclosed comparison for first rupture. Evans and Smith describe an independent vesicle lifetime assay. Linking a particular constant-tension series to its vesicle sizes, exposure times and censoring remains open. A complete rupture returns each molecule to its destination in both assembly runners. [Rate measurements](claims/vesicle-lysis-threshold.md#biological-evidence) · [Independent study search](claims/incoming/vesicle-osmosis-evidence.md#independent-fixed-tension-series) · [Rupture receipts in Lean and Cells](claims/vesicle-lysis-returns.md) · [Independent translation-timing data screened by Search](claims/incoming/translation-release-evidence.md#fr-40-screening-for-independent-timing-data)

For a vesicle population at a common per-area hazard, survival at the mean area is a lower bound. The initial mean and actual area limits also give a sharp upper bound. In one synthetic mixture the bounds were 25% and 31.25%. Applying them to a preparation requires size data for the same starting cohort. [Vesicle survival bounds](claims/vesicle-area-survival.md)

## Maintaining the claims

Edit the claims register. A stable `id` gives each claim its note under `claims/`. Set `category` to a key from the register’s `categories` map. The key keeps the section link stable when its display title changes. In `formal.theorems`, map fully qualified Lean names to their source files. Use `uses` to link claims that build on earlier proofs. [Editable register](claims.json) · [JSON Schema](claims.schema.json)

Laws inherit the topic of their direct proofs. Use `law_categories` to put a law awaiting its first proof in the right section, or to choose its primary topic when proofs span several categories. Newly registered laws awaiting classification appear together in the overview.

In `formal.about`, list the canonical registry IDs whose law or operator property the theorem establishes. General composition and accounting theorems can leave this empty. In `numerical.comparisons`, list the comparison IDs for the claim. Each comparison names the models, laws and operators it exercised. For engine runs, `engine_revision` identifies the code that ran. The `record_revision` pins the comparison driver, the published result and any measured data files listed in `record_inputs`. The source audit also detects changes to those inputs. For a reference calculation this revision also pins the implementation. File paths in the register start at the checkout root. Commit the result with its driver, or pin the first commit containing the result after checking that its driver and inputs are unchanged. Give the result a stable HTML anchor in the report.

For a global index, read every entry in [claims.json](claims.json) at the revision being displayed. For a piece, match its full ID in `formal.about`. Count distinct claim IDs across pieces and show `formal.status`, `numerical.status` and `biology.status` separately. Some claims concern embedded laws, such as the [ideal flux slope](claims/ideal-flux-sensitivity.md), and have no standalone piece. A comparison can exercise several pieces without identifying which one caused a failure.

In `biology.observable` and `unit`, name the quantity the claim needs. Use `biology.finding` for a brief published measurement, its scope and its primary citation. The generator puts that finding in the detailed catalog and the claim page. Formal experimental comparisons go in `biology.evidence`. The catalog reads their observed and predicted values, assessment and citation directly from those records. A claim awaiting measurements displays its requested observable.

The Search agent collects primary biological references in `claims/incoming/`, with the preparation, protocol, measured quantity, uncertainty and figure or table. The Lean lane checks the corresponding engine observable and records the comparison in the register. Enter a biological verdict when a comparison has a documented outcome. [Reviewed measurements and follow-up](PROGRESS.md#19-november-2026--biological-evidence-review) · [Channel voltage-clamp sources](claims/incoming/channel-gating-evidence.md)

To review two experiments together, add a `biology.pairs` entry to the claim and reference its two `biology.evidence` dataset IDs. State the shared assumption, outcome, data origins and comparison at the measured conditions. Use `not_independent` when reused data or a shared model underlying the observable prevent confirmation of an independent result. Use `inconclusive` when the observables or conditions cannot settle the question. A pair that supports one assumption can coexist with an open or mixed whole-claim verdict.

When a pair has been assessed against Cells, record the result in `replay.status` and explain it in `replay.assessment`. Name the shared observable, which inputs came from fitting and which measurements a replay still needs. Pairs awaiting assessment appear as “Awaiting replay”. [Replay verdicts and examples](WET_LAB_EVIDENCE.md#cells-replay-results)

A normal `lake build` checks that each named theorem exists in its declared module. The [claim checker](scripts/CheckClaims.lean) uses [Lean’s axiom collector](https://github.com/leanprover/lean4/blob/6caaee842e9495688c1567e78c0e68dbb96942aa/src/Lean/Util/CollectAxioms.lean#L21) once across the register, sharing already visited dependencies. The build rejects a proof that depends on a placeholder (`sorryAx`), including through an import. It reports any axioms beyond `propext`, `Classical.choice` and `Quot.sound` for review. Use `#print axioms` on individual theorems to locate any additional physical postulates and record them with the claim.

The build then regenerates the topic overview, claim notes, coverage catalog and paired wet-lab register. With `CELLS_PYTHON` set to the Cells Python interpreter, the build also refreshes the registry inventory from the active checkout. A build using standard-library Python reads the last exported inventory and the checkout’s ID translation table. Commit the generated files alongside edits to the register. The documentation commands below run from `lean/`.

```bash
python3 scripts/generate_claims.py
python3 scripts/generate_claims.py --check
```

After an engine landing, check the inventory from a clean checkout or clean source snapshot in the Cells environment. Omit `--check` to refresh the inventory and pages when the maps change.

```bash
python -B scripts/generate_claims.py --live-registry --check
```

[registry.json](registry.json) records the `revision` and `dirty: false` of the clean `cells.declarations@3` export. The check compares the `law` and `operator` maps, including source paths and line numbers. A Lean-only commit leaves the export revision in place. A refresh preserves every comparison's tested revision and verdict. The engine's rename table connects historical spellings to current IDs. [Registry manifest source](../src/cells/registry/declarations.py) · [ID translation for frozen inputs](../validation/id_table.py)

### Checking whether the engine code changed

The source check compares the working files with the Git blobs already pinned by each comparison. It reads the engine or reference sources, any tests and fixtures listed alongside them, and the comparison driver at its own evidence revision. It prints JSON naming every affected comparison, claim and path. Run it from `lean/` in a checkout containing the recorded history.

```bash
python3 -B scripts/generate_claims.py --check-sources
python3 -B scripts/generate_claims.py --check-sources --since 8f9bc050
```

The first command also verifies that every result file and section link exists at its evidence revision. A report section added in a later commit cannot repair a link to an earlier revision. The second command checks for input changes since the reviewed commit and skips the historical report lookup. Use the previous landing as the baseline in automation, or `HEAD` for uncommitted edits. Exit 0 means all selected files match, 1 means at least one changed, and 2 means the comparison could not be completed. A changed file identifies a driver to review or rerun. Imports and data omitted from a comparison's citations can also affect its result. A replay establishes the current numerical outcome. [Source review and retests](PROGRESS.md#claim-source-review)

These queries list claims with held-out measurements and claims whose recorded comparisons exercised a law under any of its registered spellings.

```bash
jq -r '.claims[] | select(any(.biology.evidence[]; .role == "held_out_from_fitting")) | .id' claims.json
jq -r --arg law 'cells.route.logmean_electrodiffusion@1' --slurpfile moves ../scripts/moves/id-rename-map.json '
  ([$law] + [$moves[0].rows[] | select(.new == $law) | .old[]]) as $ids |
  .comparisons as $checks | .claims[]
  | select(any(.numerical.comparisons[] | $checks[.].laws[]?; . as $id | $ids | index($id))) | .id' claims.json
```

### Reusing a proof

For new physics claims, look first for a compatible public theorem with matching assumptions and units. The charter gives the criteria for choosing a source, recording a direct import or optional comparison, and keeping a short proof local. [Cells Lean charter](AGENTS.md)

The single-site binding proof derives the Langmuir formula locally. For several forms and ligands, Physlib’s finite canonical ensemble gives each Cells form fraction at fixed free ligand activities. The binding claim also records how a magnesium–ATP affinity measured in one preparation performed in another. The face-power check imports the ATOMS Lab dimensional algebra. [One-site binding](claims/single-site-binding.md) · [Finite binding and ATP measurements](claims/binding-form-ensemble.md) · [Face-power example](claims/extracellular-face-dissipation.md)

The [volume–surface exchange proof](claims/volume-surface-step.md) uses convexity of Mathlib’s relative-entropy function `klFun` to bound the free energy of a redistribution. The cleft-fill and wash proofs use logarithm bounds on the same ideal mixing term. An optional check identifies their formula with `klFun`. A second optional check imports Physlib’s two-state ensemble and recovers the equilibrium open probability of a junction gate when the fitted gate coordinate equals the dimensionless energy gap. [Cleft heat](claims/cleft-mixing-heat.md) · [Wash heat](claims/compartment-wash.md) · [Gate specialization](checks/physlib/JunctionEquilibrium.lean)

Two monotonicity proofs from `grn-lean` also apply directly to the scalar Hill factors in Cells. The optional check compiles the pinned definition and both upstream proofs, verifies the equivalence with our log-space evaluation, and shows that basal channel availability preserves the activating and inhibiting dose responses. The chemistry review records which reaction-network results apply to the closed enzyme fixture. [Hill specialization](checks/hill/Response.lean) · [Regulated channel proof](claims/regulated-state-response.md) · [Chemistry libraries tested against Cells](ENGINE_LAW_VERIFICATION.md#chemistry-libraries-tested-against-cells)

Three optional chemistry imports cover the closed enzyme reaction, conservation of a molecule exchanged with a finite pool, and the effect of lowering one activation barrier. Run `bash checks/chemistry/check.sh` from `lean/` with the pinned Lean on your path. The first run fetches the selected modules and their licenses. [Tested imports and future chemistry options](ENGINE_LAW_VERIFICATION.md#chemistry-imports-for-cells) · [Cells proofs](checks/chemistry/Reuse.lean)

## Build

Run these commands from `lean/`. Lean and Mathlib are pinned to 4.19.0. Lake reads the dependency revisions from the lockfile. The Linux x86-64 setup below reuses the lane’s installed compiler, or fetches it on a fresh checkout. [Lean release](https://github.com/leanprover/lean4/releases/tag/v4.19.0) · [Mathlib release](https://github.com/leanprover-community/mathlib4/releases/tag/v4.19.0)

```bash
mkdir -p .lake/bootstrap .lake/tmp .lake/cache
export TMPDIR="$PWD/.lake/tmp" XDG_CACHE_HOME="$PWD/.lake/cache"
if [ ! -x .lake/bootstrap/lean-4.19.0-linux/bin/lake ]; then
  curl -fL --retry 2 -o .lake/bootstrap/lean-4.19.0-linux.tar.zst \
    https://github.com/leanprover/lean4/releases/download/v4.19.0/lean-4.19.0-linux.tar.zst &&
    tar --zstd -xf .lake/bootstrap/lean-4.19.0-linux.tar.zst -C .lake/bootstrap
fi
export PATH="$PWD/.lake/bootstrap/lean-4.19.0-linux/bin:$PATH"
```

On the first build, collect the Mathlib modules imported by the default proofs. The cache command also fetches their dependencies. Run this again after adding imports. For edits using the same dependencies, run `lake build`.

```bash
(
  set -eo pipefail
  find CellsProofs.lean CellsProofs -name '*.lean' -exec \
    awk '$1 == "import" && $2 ~ /^Mathlib\./ {print $2}' {} + |
    sort -u | xargs -r lake exe cache get
  lake build
)
```

To check the ATOMS Lab dimensional algebra on the Cells toolchain, run the following from `lean/`. The first run downloads two source modules and their license from a pinned revision and fetches the compiled matrix-rank dependency if needed. Later runs can use the local cache. The check covers face power, electrode work and the Faraday conversion from molar flux to current. [Optional proofs](checks/units/FacePower.lean) · [Pinned source and compatibility edit](checks/units/check.sh)

```bash
bash checks/units/check.sh
```

After building the default proofs, check that the cleft and wash mixing term is nonnegative and vanishes exactly at a concentration ratio of one. [Optional proof](checks/mixing/KLFun.lean)

```bash
lake env lean -DwarningAsError=true checks/mixing/KLFun.lean
```

For the Hill proofs, the first run fetches two pinned source files, their MIT license and any missing compiled real-power dependencies. The command works from the cache on subsequent runs. [Hill proof runner](checks/hill/check.sh)

```bash
bash checks/hill/check.sh
```

<details>
<summary>Optional Physlib checks for a junction gate and finite binding</summary>

Physlib v4.22.0 uses the module name `PhysLean` and its own Lean 4.22.0 toolchain. Its extra axiom `Constants.kBAx` supplies a positive Boltzmann constant in the chosen units. From `lean/`, clone the tagged source once into `.lake/`. Run the commands inside that clone with Lean and Lake 4.22.0 on your path. [Upstream two-state ensemble](https://github.com/leanprover-community/physlib/blob/559b0e14bd87896d4ee536a536a8fb65e83b77cc/PhysLean/StatisticalMechanics/CanonicalEnsemble/TwoState.lean#L26-L37) · [Boltzmann constant axiom](https://github.com/leanprover-community/physlib/blob/559b0e14bd87896d4ee536a536a8fb65e83b77cc/PhysLean/StatisticalMechanics/BoltzmannConstant.lean#L20-L30) · [Gate specialization](checks/physlib/JunctionEquilibrium.lean)

```bash
gate_proof="$PWD/checks/physlib/JunctionEquilibrium.lean"
git clone --depth 1 --branch v4.22.0 https://github.com/leanprover-community/physlib .lake/physlib-v4.22.0
(
  set -e
  cd .lake/physlib-v4.22.0
  test "$(git rev-parse HEAD)" = 559b0e14bd87896d4ee536a536a8fb65e83b77cc
  lake env lean --version
  lake exe cache get Mathlib.Analysis.Calculus.ParametricIntegral \
    Mathlib.Analysis.SpecialFunctions.Log.Summable Mathlib.MeasureTheory.Integral.Prod \
    Mathlib.MeasureTheory.Measure.ProbabilityMeasure Mathlib.Analysis.InnerProductSpace.Basic \
    Mathlib.Analysis.Calculus.Deriv.Inv Mathlib.Data.NNReal.Defs Mathlib.Lean.Expr.Basic \
    Mathlib.Tactic.FieldSimp Mathlib.Tactic.Ring Mathlib.Algebra.BigOperators.Field \
    Mathlib.Algebra.BigOperators.Group.Finset.Sigma
  lake build PhysLean.StatisticalMechanics.CanonicalEnsemble.TwoState
  lake env lean -DwarningAsError=true "$gate_proof"
)
bash checks/physlib/binding.sh
```

</details>

## CPU comparisons

Run these from `lean/` with the pinned Lake executable on your path. Use the Cells CPU Python environment, or set `CELLS_PYTHON` to its interpreter. Each driver prints its numerical results as JSON. See the [development results](PROGRESS.md).

```bash
mkdir -p .lake/tmp .lake/cache
export TMPDIR="$PWD/.lake/tmp" XDG_CACHE_HOME="$PWD/.lake/cache"
export PYTHONPATH="../src:.." PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cells_python=${CELLS_PYTHON:-python}
```

### Replaying the D571 checks

Use the [D571 engine](https://github.com/Eidosoma/Cells/tree/3af0852879bfddae621f31d27abb507f07dfbea6) with this Lean driver. The first ten commands cover the 208 earlier rows. The last command checks the emitted meter word on the same histories used to test the audit. All exit 0 on D571.

```bash
"$cells_python" -B checks/periodic_cube.py
for check in mass initial restart export meter midpoint meter-reference initial-boundary inventory meter-output; do
  "$cells_python" -B checks/periodic_cube.py "--$check" || break
done
```

Run each additional check separately. All four report discrepancies and exit 1 on D571. The last two share a fixture. The reader check needs no transport run.

| Command after `"$cells_python" -B` | Compared with | Matched |
| --- | --- | ---: |
| `checks/periodic_cube.py --peer-sign` | [Exact sign of the third offer](PROGRESS.md#d571-periodic-response) | 10/18 |
| `checks/periodic_cube.py --inventory-return` | [Inventory, meter and zero mode after signed returns](PROGRESS.md#d571-periodic-mass) | 12/24 |
| `checks/quad_fold.py --source-reader` | [Midpoint Hill factor on the same state](PROGRESS.md#d571-supply-read) | 7/8 |
| `checks/quad_fold.py --source-channel` | [Final sensor dose and matched K change](PROGRESS.md#d571-supply-read) | 6/8 |

### Replaying the D569 checks

Run the [seven precision checks](PROGRESS.md#d569-quad-replay) and the scheduled transfer on D569. Each exits 0. The cutoff and cancellation checks include expected refusals.

```bash
"$cells_python" -B checks/collective_activity.py
"$cells_python" -B checks/collective_activity.py --limits
"$cells_python" -B checks/quad_fold.py
"$cells_python" -B checks/quad_fold.py --offsets
"$cells_python" -B checks/quad_fold.py --budget
"$cells_python" -B checks/quad_fold.py --products
"$cells_python" -B checks/quad_fold.py --coefficients
"$cells_python" -B checks/quad_fold.py --trajectory --binary64
```

The [source checks](PROGRESS.md#d569-source-boundary) each match 33/36 cases and exit 1 on D569. The first compares the extent with the three rates from the first reaction half. The second runs the full schedule and compares preloaded and supplied cells. Both flag the same three cases.

```bash
"$cells_python" -B checks/quad_fold.py --source-stages
"$cells_python" -B checks/quad_fold.py --source-boundary
```

Run the [injected input check](PROGRESS.md#d569-sensor-input) separately. It exits 1 on D569 and identifies the four disagreements in `node_amounts` by hexadecimal value.

```bash
"$cells_python" -B checks/quad_fold.py --formation --binary64
```

For both `--trajectory` and `--formation`, omit `--binary64` to recover the historical stored-pair target. Those commands exit 1 on D569 with 16/20 and 24/34 respectively.

### Checking tube flow and storage

Run `python3 -I -B checks/tube_network.py bench` to reproduce the [measurement arithmetic](PROGRESS.md#fr67-rigid) from the [published values](checks/data/tube_observations.json). It uses only the Python standard library.

Use `"$cells_python" -B checks/tube_network.py solvability` to check the five disconnected regions. The [30 cases](PROGRESS.md#fr67-pressure-existence) include 12 that must be refused even though injection sums to zero over the whole graph.

The host sections require the FR-67 modules `cells.models.tube_network` and `cells.models.tube_transport`. With those modules available, run `"$cells_python" -B checks/tube_network.py SECTION` for the other sections `pressure`, `bridge`, `carriage`, `gradients`, `pulse`, `pins`, `walls`, `endpoints` and `debits`. The [one-port check](PROGRESS.md#fr67-wall-endpoints) tests whether the original loads leave strictly positive liquid volume. Each section prints JSON and exits 1 for any failed comparison. Missing host modules give exit 2. [Inputs and decision rules](PROGRESS.md#fr67-tubes)

### Replaying the D567 checks

Run the [Stage 4 host checks](PROGRESS.md#d567-switch) from the environment above. These commands exercise the CPU reference paths and input verifiers. They do not launch CUDA kernels.

```bash
"$cells_python" -B checks/switch_square.py
"$cells_python" -B checks/switch_square.py --offsets
"$cells_python" -B checks/switch_square.py --uncoupled
"$cells_python" -B checks/switch_square.py --limits
"$cells_python" -B checks/switch_ring.py
"$cells_python" -B checks/switch_ring.py --limits
"$cells_python" -B checks/discrete_jump.py
"$cells_python" -B checks/discrete_jump.py --audit
"$cells_python" -B checks/stokes_pivot.py
"$cells_python" -B checks/periodic_cube.py
for check in mass initial restart export meter; do
  "$cells_python" -B checks/periodic_cube.py "--$check" || break
done
```

The [periodic inventory reader](PROGRESS.md#periodic-inventory-reader) sums two or three saved uptake words exactly. The tolerance is unchanged at 10⁻¹⁴ µM.

All 15 commands above exit 0 on D567. Run the following [precision checks](PROGRESS.md#d567-periodic-mass) individually. Each prints JSON and exits 1 on the stated engine revision.

| Command after `"$cells_python" -B` | What it tests | Matched |
| --- | --- | ---: |
| `checks/periodic_cube.py --midpoint` | Reported mean at and around a binary64 tie | 30/42 |
| `checks/periodic_cube.py --meter-reference` | Audit of both neighboring readings with zero initial deficit | 24/42 |
| `checks/periodic_cube.py --initial-boundary` | Same comparison with signed initial coefficients in a 5/4 µm³ box | 42/54 |
| `checks/periodic_cube.py --inventory` | Stronger absolute bound on the two stored words | 18/30 |

### Replaying the D566 checks

Run each check separately. Each reports discrepancies in JSON and exits 1 on D566. For the scheduled case, the driver repeats the six integration stages at 120 decimal digits with both stored and rounded inputs. It scores against the stored inputs.

| Check | Measured against | Matched on D566 |
| --- | --- | ---: |
| [Scheduled transfer](PROGRESS.md#d566-sensor-trajectory) | A loss, B gain and booked extent after a source interval in a parsed model | 16 of 20 |
| [Sensor input](PROGRESS.md#d566-formation) | The exact sum of both stored words divided by volume, including injected states | 20 of 34 |
| [Coefficients](PROGRESS.md#d566-coefficients) | The response with the declared gain, site factor and sensor amount | 22 of 28 |

```bash
"$cells_python" -B checks/quad_fold.py --trajectory
"$cells_python" -B checks/quad_fold.py --formation
"$cells_python" -B checks/quad_fold.py --coefficients
```

### Replaying the D565 checks

The [expanded switch check](PROGRESS.md#d565-switch-limits) includes the earlier 24 controls. The [sensor-product check](PROGRESS.md#d565-receptor-products) compares logit, rate and the accepted half-step state. Run them separately. Both exit 1 on D565 and report the discrepancies in JSON.

```bash
"$cells_python" -B checks/switch_square.py --limits
"$cells_python" -B checks/quad_fold.py --products
```

D567 supplies the switch and periodic contact interfaces. The [four-word receptor check](PROGRESS.md#d565-development) now has a [published replay on D569](#replaying-the-d569-checks).

### Replaying the D564 checks

The first four commands check [weighted activities](PROGRESS.md#d564-modifiers), [discrete transfers](PROGRESS.md#d564-jumps), [motor switching](PROGRESS.md#d564-switch) and [swimming](PROGRESS.md#d564-pivot). Hooks B, C and D use the CPU reference paths. These replays do not qualify the CUDA kernels.

```bash
"$cells_python" -B checks/collective_activity.py
"$cells_python" -B checks/discrete_jump.py
"$cells_python" -B checks/switch_ring.py
"$cells_python" -B checks/stokes_pivot.py
```

Run these diagnostics individually. Each exits 1 on D564, reproducing the wide signed sum error, [two missed count errors](PROGRESS.md#d564-copy-audit) and [rate quotient failures](PROGRESS.md#d564-logs), respectively.

```bash
"$cells_python" -B checks/collective_activity.py --limits
"$cells_python" -B checks/discrete_jump.py --audit
"$cells_python" -B checks/switch_ring.py --limits
```

### Replaying the D563 checks

Use the [quinol oxidase comparison](PROGRESS.md#d563-quinol) to check all three stall calculations and the four machine presets. The [growth and division controls](PROGRESS.md#d563-replay) check volume limits and both daughter allocations.

```bash
"$cells_python" -B checks/quinol_oxidase_machine.py
"$cells_python" -B checks/cell_growth_accounting.py --voxel-cap
"$cells_python" -B checks/moving_slot_division.py paired
"$cells_python" -B checks/moving_slot_division.py rotors
"$cells_python" -B checks/moving_slot_division.py precision
```

### Replaying the D556 checks

Check pressure work and force at each switch, including a restart. Then repeat the membrane expansion and reversible reaction checks. [Results and limits](PROGRESS.md#d556-pressure)

```bash
"$cells_python" -B checks/membrane_pressure.py
"$cells_python" -B checks/coupled_membrane.py
"$cells_python" -B checks/reaction_modifiers.py
"$cells_python" -B checks/saturable_reaction.py
```

### Replaying the D552 checks

The last three commands above also run on D552. The [box-contact](#box-contact-replay) and [field-timing](#field-clock-replay) checks cover the field operator. The [D552 record](PROGRESS.md#d552-replay) distinguishes the repaired sampling from the separate depletion controls.

### Replaying the D534 checks

The [membrane checks](PROGRESS.md#d534-membrane) cover unequal patches, nearly empty and empty receivers, and closed mesh geometry. The [division checks](PROGRESS.md#d534-division) cover split charges and work, rotor quotas and the same cutoff decisions in compiled windows and live sessions. The `windows` and `live` sections each take several minutes. The command stops at the first failed section and returns its exit status. For the earlier D513 arithmetic experiment use its [original driver](https://github.com/Eidosoma/Cells/blob/8eec8e6a4c7cc9d4115dd5408700913e1a140cae/lean/checks/moving_slot_division.py). The current `precision` command calls the floor helper introduced in D534.

```bash
(
  set -e
  for section in exchange limits geometry; do
    "$cells_python" -B checks/membrane_surface.py "$section"
  done
  for section in paired rotors precision windows live; do
    "$cells_python" -B checks/moving_slot_division.py "$section"
  done
)
```

### Replaying the D508 checks

The [original comparisons](PROGRESS.md#d508-operator-checks) and [D512 replay](PROGRESS.md#d512-replay) use the same nine expectations. For the reaction operator select `heat`, `scale` or `tangent`. The field driver runs all six checks by default or accepts `gaussian`, `trace`, `diffusion`, `cap`, `concentration` or `order`. Each command prints JSON and exits 1 on a miss.

```bash
"$cells_python" -B checks/ideal_reaction_limits.py heat
"$cells_python" -B checks/ideal_reaction_limits.py scale
"$cells_python" -B checks/ideal_reaction_limits.py tangent
"$cells_python" -B checks/field_observations.py
```

The reaction driver's [`flux` section](PROGRESS.md#d512-flux) also runs when no section is selected. It exits 1 on D512 and D513 because both standalone helpers return a zero derivative at equilibrium.

```bash
"$cells_python" -B checks/ideal_reaction_limits.py flux
```

<details>
<summary>Commands for individual comparisons</summary>

Replay the reaction kinetics, symmetric division, signed grid and reservoir transfers, grounded capacitor voltages or force-free resistance reduction.

```bash
"$cells_python" -B checks/passive_cycles.py
"$cells_python" -B checks/reaction_division.py
"$cells_python" -B checks/reaction_division.py --lineage
"$cells_python" -B checks/saturable_reaction.py
"$cells_python" -B checks/saturable_reaction_range.py
"$cells_python" -B checks/saturable_reaction_range.py --composite
"$cells_python" -B checks/reservoir_faces.py
"$cells_python" -B checks/grounded_capacitor.py
"$cells_python" -B checks/grand_resistance.py
```

Run the connected-assembly traversal or replay CaV1.2 peak currents through each study’s conditioning and test pulses. [Topology cases](PROGRESS.md#root-assembly-cycle) · [Pulse timing and measured ratios](PROGRESS.md#cav12-test-current)

```bash
"$cells_python" -B checks/assembly_root_cycle.py
"$cells_python" -B checks/cav12_availability.py
```

Replay the seven finite-field exchange cases and nine nearest-voxel depletion controls. The default exact-endpoint check exits 1. The float64 admission and rollback check exits 0 on the landed engine. [Endpoint details](PROGRESS.md#d502-total-depletion)

```bash
"$cells_python" -B checks/continuum_field_exchange.py
"$cells_python" -B checks/continuum_field_exchange.py --fp64-boundary
```

The shared-voxel driver runs six exact reference cases. On the published Phase 2a engine, `--port-order` checks the public admission decision, grid, named debits and three-port allocation and exits 0. The default also scores exact endpoint recovery and exits 1. Both orders refuse the deep-depletion control. The mixed-exchange result differs by one ULP across backends. [Total-storage results](PROGRESS.md#d502-total-depletion) Both engine modes exit 2 on revisions predating multi-port exchange.

```bash
"$cells_python" -B checks/overlapping_field_exchange.py --reference-only
"$cells_python" -B checks/overlapping_field_exchange.py --port-order
"$cells_python" -B checks/overlapping_field_exchange.py
```

<a id="field-clock-replay"></a>

The [field clock driver](PROGRESS.md#d540-field-clock) compares one step with three signed substeps, tests the scheduler near a tick boundary and checks each port against exact fractions through two contacts and separations. It also tests what happens when the saved compensation is erased.

```bash
"$cells_python" -B checks/field_clock.py
```

<a id="box-contact-replay"></a>

The [physical box driver](PROGRESS.md#d540-box-contact) checks NumPy geometry against exact intersections and runs the partition and return on both CPU backends. Use `--events` to check the full field event, including compiled voxel selection. Both commands pass on [D552](PROGRESS.md#d552-replay). The second exited 1 on D540.

```bash
"$cells_python" -B checks/box_contact.py
"$cells_python" -B checks/box_contact.py --events
```

The growth driver checks geometry, electrical energy and dilution work. The separate volume-limit check runs NumPy and four CPU JAX variants with different inputs held fixed during compilation. It exits 0 on D505 and reproduces the [failure on D503](PROGRESS.md#d503-voxel-limit). [Growth and volume-limit replay](PROGRESS.md#d505-growth)

```bash
"$cells_python" -B checks/cell_growth_accounting.py
"$cells_python" -B checks/cell_growth_accounting.py --voxel-cap
```

Replay the [published grid, buffered water and wash checks](PROGRESS.md#d502-replays). The second command keeps the original split-log sign failures as controls. The third checks the repaired grid and the initial frame in each storage mode.

```bash
"$cells_python" -B checks/moving_port_inventory.py
"$cells_python" -B checks/field_increment.py
"$cells_python" -B checks/field_increment_native.py
"$cells_python" -B checks/volume_gauge.py
"$cells_python" -B checks/wash_uptake.py
```

The heat replay compares six controls with an independent free-energy ledger. The respiratory replay checks both compiled laws and converts the oxidase measurements to outward equivalents per O₂. [Heat results](PROGRESS.md#fr84-shared-heat) · [Respiratory results](PROGRESS.md#fr82-respiratory-quinone)

```bash
"$cells_python" -B checks/overlapping_field_heat.py --reference-only
"$cells_python" -B checks/overlapping_field_heat.py
"$cells_python" -B checks/overlapping_field_trace_heat.py
"$cells_python" -B checks/buffered_field_mixing.py
"$cells_python" -B checks/respiratory_quinone.py
```

Replay the four sugar-stall loads and compare the two measured calcium/IP₃ grids with the Hill product. [Sugar uptake and phosphate transfer](PROGRESS.md#fr82-sugar-phosphotransfer) · [Open probability and separability](PROGRESS.md#hill-product-response)

```bash
"$cells_python" -B checks/sugar_phosphotransfer.py
"$cells_python" -B checks/hill/product.py
```

These commands locate the compiled ATP-row zeros under both experimental load changes, check the [machine and water conventions on D539](PROGRESS.md#d539-atp-synthase) and run the five reference-interval controls. [Stall measurements](PROGRESS.md#synthase-gear-stall) · [Interval results](PROGRESS.md#landed-reference-intervals)

```bash
"$cells_python" -B checks/atp_synthase_stall.py
"$cells_python" -B checks/atp_synthase_machine.py --limits
"$cells_python" -B checks/thermodynamic_reference_intervals.py
```

Replay the electroneutral symports against the duck-cell measurements, the sodium–calcium exchanger against two ventricular preparations and ATP-driven cargo transport against the red-beet pump measurement.

```bash
"$cells_python" -B checks/reversible_symport.py
"$cells_python" -B checks/sodium_calcium_exchange.py
"$cells_python" -B checks/atp_cargo.py
```

For the two-step ion-driven motor, replay the CPU rate, its derivative and the steady rate under drag against the decimal reference. The same command scores the six measured load conditions at a fixed nominal sodium drive. [Measurements and units](PROGRESS.md#fr78-serial-rotor)

```bash
"$cells_python" -B checks/serial_rotor.py
```

For the uptake reduction, rotor reversal and both-daughter population, these commands reproduce the three comparisons against the engine. [Inputs, results and biological scope](PROGRESS.md#steady-site-uptake)

```bash
"$cells_python" -B -m pytest -q \
  ../tests/unit/test_site_occupancy.py::test_static_lod_qss_parameter_map_and_breakpoint_union \
  ../tests/unit/test_static_lod_site_sink_mixed.py::test_fine_vs_coarse_agreement_mixed_detail_and_dual_writer_refusal \
  ../tests/unit/test_static_lod_site_sink_runs.py::test_full_reduction_zero_site_leaves_stiff_relief_and_snapshot_restart
"$cells_python" -B checks/rotor_trapezoid.py
"$cells_python" -B -m pytest -q \
  ../tests/unit/test_assembly_lineages_v2_size_division.py::test_both_daughters_shared_pool_extinction_incomplete_and_refusals
```

Run the OL5 comparison for single-event osmotic energies, short reaction products and measured vesicle deflation. Select one calculation with `--case energy`, `--case draws`, `--case deflation` (Bhatia) or `--case intact-deflation` (Fujiwara and Yanagisawa). The release check reads the saved diagnostic events and the matching final or lysis rows in four runs. Pass `--output DIRECTORY` to retain its bundles. [Energy proof](claims/vesicle-event-energy.md) · [Release proof](claims/vesicle-lysis-returns.md) · [OL5 replay differences](PROGRESS.md#ol5-six-replays)

```bash
"$cells_python" -B checks/vesicle_events.py
"$cells_python" -B checks/vesicle_release.py
```

For rupture at birth, the six-run comparison covers the followed daughter, its unfollowed sister and population slot reuse. Use `--population-record DIRECTORY` to check the shear and lysis rows in an existing population bundle. [R10 proof and archived OL5 result](PROGRESS.md#vesicle-birth-returns)

```bash
"$cells_python" -B checks/vesicle_birth.py
```

For mitochondrial respiration and ATP delivery, check the seven reaction columns, charge on each side and the material booked in a world with a finite matrix and intermembrane space. The results link complex I proton measurements and a bovine ATP synthase structure to the counts the model assumes. [Mitochondrial balance and measurements](PROGRESS.md#mitochondrial-cycle-accounting)

```bash
"$cells_python" -B checks/mitochondrial_cycles.py
```

To reconstruct both mitochondrial initial states with Cells’ rate laws and check the [outer charge ledger](PROGRESS.md#mt1b-g5-inventories) in compiled CPU JAX, run `"$cells_python" -B checks/mitochondrial_start.py`. The driver solves all four roots before reading the independent reference.

Check the stall conditions of all seven cycles, compare instantaneous heat and flux with the independent component equations on both CPU backends, and reproduce the yeast synthase load comparison. [Thresholds, measurements and limits](PROGRESS.md#mitochondrial-stall-heat)

```bash
"$cells_python" -B checks/mitochondrial_stall.py
```

Check how free magnesium shifts the adenylate kinase equilibrium, how pH shifts the held reductant supply's stall, and how the tissue books material, work and heat. The comparison includes two kinase assays and a measured redox equilibrium. [Predictions and biological evidence](PROGRESS.md#mitochondrial-kinase-supply)

```bash
"$cells_python" -B checks/mitochondrial_reactions.py
```

For the conditioned kidney-cell voltage, check the two-dose extrapolation on three synthetic Na/K/Cl membranes and reproduce the fixed C3 prediction and its figure-reading bounds. [C3 results](PROGRESS.md#conditioned-voltage-bounds)

```bash
"$cells_python" -B checks/conditioned_voltage.py
```

For cell compartments and membrane recycling, follow each owner's species and lumen voltage, then compare how much membrane area and channel cargo return. The strict command checks whether an engine run can observe a nearly depleted channel population. It exits 1 on the recorded engine revision. [Compartment and recycling results](PROGRESS.md#owned-compartment-inventory) · [Reachable zero-count refusal](PROGRESS.md#trafficking-empty-surface)

```bash
"$cells_python" -B checks/compartment_trafficking.py
"$cells_python" -B checks/compartment_trafficking.py --require-trajectory
```

For division, compare the daughter amounts, voltage and booked work to the event equations. The same driver follows linear and exponential bridge closure, checks the resulting species fluxes, and compares both aperture curves with held-out points from a zebrafish bridge. [Division event](PROGRESS.md#isopotential-division) · [Bridge closure and measured diameters](PROGRESS.md#daughter-bridge-closure)

```bash
"$cells_python" -B checks/division_bridge.py
```

For membrane populations, follow precursor into maturing, active and removed units, then read the potassium flow at several patch areas. The driver also evaluates published receptor retention and endplate currents. The second command isolates the recorded rounding residual at exactly zero units. [Turnover and maturation](PROGRESS.md#surface-population-turnover) · [Current and surface count](PROGRESS.md#membrane-population-flow) · [Empty-population finding](PROGRESS.md#empty-surface-flow)

```bash
"$cells_python" -B checks/population_units.py
"$cells_python" -B checks/population_units.py --require-empty
```

For scheduled cell replacement, compare simultaneous donor and template arrivals, including a volume-preserving copy with nonzero water free energy. The second command checks that v2 admits the first representable template volume strictly inside the water bound and refuses the bound itself. [Material and charge](PROGRESS.md#scheduled-cell-replacement) · [Water and measured cell volumes](PROGRESS.md#cell-replacement-water) · [Boundary reproducer](PROGRESS.md#cell-replacement-volume-boundary) · [Repair and retest](PROGRESS.md#claim-source-review)

```bash
"$cells_python" -B checks/cell_replacement.py
"$cells_python" -B checks/cell_replacement.py --boundary-only --require-interior
```

For size-triggered fission and daughter continuation, compare fixed-quota and independent partitions, then follow empty and full daughters through the engine. The driver also compares measured bead-count variance with the probability model. To verify the figure readings, run `pdftocairo -f 3 -l 3 -svg article.pdf figure.svg` on the four-page PDF listed as `vector_pdf` and pass `--figure-svg figure.svg` to the driver. [Partition results and measurements](PROGRESS.md#size-threshold-fission) · [Daughter selection](PROGRESS.md#lineage-daughter-continuation) · [Ledger documentation finding](PROGRESS.md#lineage-fission-sink-sign) · [Figure source](checks/data/fornell2017_partition.json)

```bash
"$cells_python" -B checks/lineage_fission.py
```

For serial transfer and shear fission, follow an impermeant tracer through successive washes and from each parent to its daughters. The driver also checks discarded material, signed free energy and refused splits. The biological records include measured wash recovery and paired parent–daughter fluorescence. [Transfer results](PROGRESS.md#vesicle-serial-transfer) · [Division results](PROGRESS.md#vesicle-shear-fission)

```bash
"$cells_python" -B checks/vesicle_population.py
```

For the finite-compartment wash, the dilution checks cover neutral tracer, retained sites and the whole-wash resolution limit. The ion check compares three half washes with three 3/7 washes. It reports the public runner’s verdict and exits with status 1 when unchanged ions have unequal counters or the run is refused. For the two-gate junction, compare all gate-kind pairings with the constant-voltage expansion. [Wash counters](claims/wash-ion-counters.md) · [Tracer dilution](claims/compartment-wash.md) · [Series gates](PROGRESS.md#nov21-features)

```bash
"$cells_python" -B checks/compartment_wash.py
"$cells_python" -B checks/compartment_wash.py --case dilution
"$cells_python" -B checks/compartment_wash.py --case ion-counters
"$cells_python" -B checks/junction_series_gates.py
```

For scheduled pool replacement, replay both sides of the pulse and wash, including species receipts and saved relations. The capacity comparison exits 1 when either schedule accepts an oversized bath. [Tracer and energy results](PROGRESS.md#pool-replacement) · [Capacity finding](PROGRESS.md#pool-replacement-capacity)

```bash
"$cells_python" -B checks/pool_replacement.py --case pulse
"$cells_python" -B checks/pool_replacement.py --case capacity
```

For partial withdrawal, replay the host balance, finite-word edge cases, sample moments and measured bead fractions. To verify all 180 plotted counts, export page 3 of the cited vector PDF with `pdftocairo -svg -f 3 -l 3 paper.pdf fig2.svg` and add `--figure-svg fig2.svg`. The energy check compares all five fields and the saved ledger, including rare midpoint draws. The matched-buffer proof bounds the mean heat per starting molecule by ln(n+1)/n on the exact sampling grid. [Matched-buffer result](PROGRESS.md#matched-buffer-heat) · [Energy results](PROGRESS.md#fr35-withdrawal-energy) · [Count data and source](checks/data/pool_withdrawal_measurements.json)

```bash
"$cells_python" -B checks/pool_withdrawal.py
"$cells_python" -B checks/pool_withdrawal_energy.py
"$cells_python" -B checks/matched_buffer.py
```

For vesicle exchange, compare lipid insertion and neutral solute permeation against their rate equations and measured washout and swelling. The shared-pool controls follow one lipid and one solute between two vesicles. The one-event fixed-volume case now returns the declared-lumen records. [Measurements and engine results](PROGRESS.md#vesicle-permeation) · [Shared-pool counts](PROGRESS.md#shared-pool-inventory) · [Earlier reporting failure](PROGRESS.md#shared-pool-declared-volume) · [Repair and retest](PROGRESS.md#claim-source-review)

```bash
"$cells_python" -B checks/vesicle_exchange.py
"$cells_python" -B checks/shared_pool.py --controls-only
"$cells_python" -B checks/shared_pool.py --declared-only
```

For bilayer vesicles, the driver compares two molecular area units, the osmotic volume and membrane tension with a 70-digit reference. The repaired engine agrees on all eight threshold decisions. The driver also compares measured deflation, swelling and survival during fixed-tension holds. [Physical results](PROGRESS.md#bilayer-footprint) · [Earlier threshold finding](PROGRESS.md#vesicle-threshold-hold) · [Repair and measured rupture timing](PROGRESS.md#biological-model-review)

```bash
"$cells_python" -B checks/vesicle.py --controls-only
"$cells_python" -B checks/vesicle.py
```

For a restricted cleft, the controls follow tracer dilution and mixing heat through membrane growth and a 60:40 patch split. The full comparison also tests a positive trace concentration on each side. It exits with status 1 when the engine refuses a valid fill. [Geometry, tracer measurements and heat finding](PROGRESS.md#cleft-bath-fill)

```bash
"$cells_python" -B checks/restricted_lumen.py --controls-only
"$cells_python" -B checks/restricted_lumen.py
```

For the held bath, follow the controller’s dose and the tissue’s supply through four solution changes, then compare potassium reversal shifts with measured cardiac currents. The full comparison verifies that both entry orders preserve an intended trace dose. The second command runs the ordinary controls. [Bath accounting and biological evidence](claims/scheduled-bath-exchange.md) · [Recipe-order repair and retest](PROGRESS.md#bath-order-repair)

```bash
"$cells_python" -B checks/bath_schedule.py
"$cells_python" -B checks/bath_schedule.py --controls-only
```

For regulated availability, pulse and wash out a ligand in both operator versions and compare the channel response with rat SK2 dose and timing measurements. The full driver also checks the order of reporter production when turnover changes its own regulator. The midpoint repair restored second-order convergence on the four tested grids. The controls-only run checks the pulse, both rate samples and the SK2 calculation. [Channel proof and biological measurements](claims/regulated-state-response.md) · [Turnover finding and reproducer](claims/regulated-turnover-routing.md)

```bash
"$cells_python" -B checks/regulated_availability.py
"$cells_python" -B checks/regulated_availability.py --controls-only
"$cells_python" -B checks/regulated_availability.py --ramp-only
```

For changing water volume, check a synthetic turnover run and replay [two red-cell datasets](PROGRESS.md#d508-turnover). The experimental concentrations are reconstructed from the reported amounts and water. The trout water calculation uses the four measured solute changes as inputs.

```bash
"$cells_python" -B checks/turnover_volume.py
```

For scheduled turnover, the driver checks production, clearance and chemical work, then compares a neuronal protein chase and a chamber with independently metered flow. The full run also checks that both extreme-rate worlds retain the 1 fmol net change and its chemical work. The second command runs the ordinary controls. [Proof, measurements and engine finding](claims/scheduled-species-turnover.md)

```bash
"$cells_python" -B checks/species_turnover.py
"$cells_python" -B checks/species_turnover.py --controls-only
```

For saturable uptake, compare the finite extracellular pool and both recipient cells against an independent solution, then test the concentration response against human red-cell measurements. [Proof and measured rates](claims/saturable-species-exchange.md)

```bash
"$cells_python" -B checks/species_exchange.py
```

The site driver follows two binding populations and their shared free ligand. The electrode driver compares both pulse polarities with independent charge and work calculations. The mixed-ion driver resolves the three currents at zero total current and reconstructs three measured squid-axon voltage shifts. [Site occupancy](claims/site-occupancy-stages.md) · [Electrode pulses](claims/electrode-pulses.md) · [Mixed membrane](claims/mixed-ion-reversal.md)

```bash
"$cells_python" -B checks/site_occupancy.py
"$cells_python" -B checks/current_injection.py
"$cells_python" -B checks/mixed_membrane.py
```

For membrane insertion, compare both operators with a one-patch fixed-charge solution. The first command reports the engine result and exits with status 1 if any case fails. The two optional controls rerun the stress case with known single-patch heat and image-charge values substituted in memory. Both repaired operators now complete the original stress rollout. [Driver](checks/membrane_insertion.py) · [Original result](PROGRESS.md#19-november-2026--membrane-insertion-heat) · [Repair](PROGRESS.md#nov21-engine-review)

```bash
"$cells_python" -B checks/membrane_insertion.py
"$cells_python" -B checks/membrane_insertion.py --one-patch-control heat
"$cells_python" -B checks/membrane_insertion.py --one-patch-control heat-and-charge
```

For single-site binding, compare the compiled law against the independent S1 states and read the occupied fraction in a tissue cell. The input substitution checks whether the comparison distinguishes free and total ligand. [Binding driver](checks/single_site_binding.py)

```bash
"$cells_python" -B checks/single_site_binding.py
```

For finite binding, compare the fractions of every form in S1–S7 at fixed free ligand concentrations, then check a two-ligand tissue read, isomer multiplicity and the cross-study Mg–ATP prediction. [Ensemble comparison](checks/binding_ensemble.py) · [Measurement inputs](checks/data/mgatp_binding.json)

```bash
"$cells_python" -B checks/binding_ensemble.py
```

For the inverse binding problem, the first command checks uniqueness, the second checks the finite directions that decide feasibility for the registered chemistries, and the third reproduces the float64 sign failures near zero. The third command exits with status 1 while those failures remain. [Equilibrium and measured endpoints](claims/binding-equilibrium-unique.md) · [Finite direction tests](claims/binding-margin-vertices.md) · [Signed-total cases](claims/binding-equilibrium-feasibility.md)

```bash
"$cells_python" -B checks/binding_equilibrium.py
"$cells_python" -B checks/binding_vertices.py
"$cells_python" -B checks/binding_feasibility.py
```

For Hill activation and inhibition, compare the compiled Cells factors with a 65-digit evaluation of the upstream formula on the engine's reaction test grid. [Hill comparison](checks/hill/compare.py)

```bash
"$cells_python" -B checks/hill/compare.py
```

For junction transport, the driver compares fluxes with an independent scalar reference and runs the per-cell potassium ledger on one closed tissue world. Reversing the endpoint bookings tests the sensitivity of the per-cell comparison. [Junction driver](checks/constant_field.py) · [Independent reference](../validation/tissue/surface_reference.py#L71)

```bash
"$cells_python" -B checks/constant_field.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  ../tests/unit/test_surface_transport.py::test_independent_surface_laws_and_accounting \
  ../tests/unit/test_surface_transport.py::test_patch_subdivision_route_reversal_and_padding \
  ../tests/unit/test_surface_transport.py::test_equilibrium_and_transport_blocking
```

For voltage-dependent junction gating, compare the clamped trajectory at both polarities, then follow tracer transfer in three tissue cell pairs through a block and release. [Gate comparison](checks/junction_gate.py) · [Cx43 clamp measurements](claims/incoming/junction-gate-evidence.md)

```bash
"$cells_python" -B checks/junction_gate.py
```

The Na⁺/K⁺ driver checks the eight gated channels and both leaks together on one tissue membrane. The chloride driver checks the sign of material transfer, electrode current and the shift in reversal voltage. A third calculation applies published voltage-clamp protocols to Kv1.1, Kv1.4 and NaV1.2. [Na⁺/K⁺ comparison](checks/ion_channels.py) · [Chloride comparison](checks/chloride_channel.py) · [Experimental conditions and measured currents](claims/incoming/channel-gating-evidence.md)

```bash
"$cells_python" -B checks/ion_channels.py
"$cells_python" -B checks/chloride_channel.py
"$cells_python" -B checks/channel_clamp_evidence.py
```

The direct tissue clamp is checked against the independent current formula. The separate composite check compares the scheduled and effective controls, then tests the public clamp against the ordinary observed current and a second voltage. It exits with status 1 while that public comparison is unavailable or disagrees. [Tissue current and measured conducting fractions](claims/clamped-channel-current.md) · [Composite clamp retest](PROGRESS.md#d272-wash-clamp-retests)

```bash
"$cells_python" -B checks/clamped_channel_current.py
"$cells_python" -B checks/clamped_channel_current.py --composite
"$cells_python" -B checks/channel_density.py
"$cells_python" -B checks/kv15_ph.py
```

For neutral permeation, compare the compiled inward flux and the final amounts in a closed tissue pair with the analytic solution. The unequal-volume case distinguishes amount from concentration. [Neutral driver](checks/neutral_permeation.py) · [Closed-pair reference](../validation/passive/passive_reference.py#L66)

```bash
"$cells_python" -B checks/neutral_permeation.py
```

For charged permeation, compare the CPU flux, heat and slopes with 60-digit arithmetic, follow charge through a finite tissue pair, and reproduce the two experimental current–voltage comparisons. [Charged-route driver](checks/charged_permeation.py)

```bash
"$cells_python" -B checks/charged_permeation.py
```

For proton leak, check the reversal voltage, instantaneous heat, the small-voltage branch and the free H⁺ read in a buffered tissue cell. The driver also resolves the polynomial’s reversal ratio at 80-digit precision. [Proton driver](checks/proton_leak.py) · [Flux reference](../validation/betse/junction_transport/check.py#L10)

```bash
"$cells_python" -B checks/proton_leak.py
"$cells_python" -B checks/ims_proton_leak.py
```

For ATP-driven transport, compare compiled tissue rates against the four frozen proton and neutral cargo panels. The driver reports free energy, cycle flux, heat and work errors, then checks the voltage response and both off switches. It also finds the proton pump's stall voltage for each of the eight yeast vacuole assay conditions at all four supported couplings. [ATP driver](checks/atp_cycle.py) · [Tissue results](PROGRESS.md#19-november-2026--atp-driven-transport) · [Vacuole results](PROGRESS.md#biological-model-review)

```bash
"$cells_python" -B checks/atp_cycle.py
```

For the Na⁺/K⁺ and calcium pumps, compare both stall voltages and the outward current against independent scalar calculations. One of the five cells starts with cancelling pump currents. The 1 ms tissue run checks all three ion transfers and the heat booked by each pump. [Driver](checks/electrogenic_pumps.py) · [Results](PROGRESS.md#19-november-2026--sodium-potassium-and-calcium-pump-charge)

```bash
"$cells_python" -B checks/electrogenic_pumps.py
```

For extracellular faces, run the direction and power cases and the closed tissue model. The driver checks the engine's two mean thresholds, opposing drives, an adjacent-float pair and an intentionally reversed flux. The reference test checks the scalar mean against Decimal. [Face driver](checks/logmean_face.py) · [Scalar reference](../validation/tissue/surface_reference.py#L13)

```bash
"$cells_python" -B checks/logmean_face.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  ../tests/unit/test_surface_reference.py::test_reference_logarithmic_mean_against_decimal
```

For closed reactions, the driver reads the declaration, checks its correspondence to Lean and runs the registered operator with the fixture’s time-zero controls. It compares all four stored species changes with the booked extents, then measures both inventory residuals at the existing tolerances for stored amounts. [Enzyme driver](checks/closed_enzyme.py) · [Amount and inventory tolerances at the tested revision](https://github.com/Eidosoma/Cells/blob/a124c937041353d395732a936a3d2b1001c2b63a/tests/unit/test_species_reactions_halfstep.py#L277-L294)

```bash
"$cells_python" -B checks/closed_enzyme.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  ../tests/unit/test_species_reactions_halfstep.py::test_the_bookings_are_exact_on_random_states \
  '../tests/unit/test_species_reactions_refusals.py::test_definition_refusals[unbalanced]'
```

For assembly exchange, compare entry and exit rates at every three-species composition through eight molecules. Two seeded lineages check the heat and material booked through growth, division and loss of the last molecule. The driver also compares the first species’ share during growth with equal and unequal leave constants. [Assembly driver](checks/reservoir_exchange.py) · [Results and lipid measurements](PROGRESS.md#19-november-2026--assembly-reservoir-exchange)

```bash
"$cells_python" -B checks/reservoir_exchange.py
```

For the original GARD laws, compare both directions of each transfer and each four-event cycle against exact rational rates. The full run also exercises two cases where subtracting a large diagonal coefficient loses the remaining catalyst. It exits with status 1 when the passive law refuses a valid event. The controls-only command runs the ordinary comparisons and two passing one-event controls. [Driver](checks/gard_catalysis.py) · [Findings and membrane measurements](PROGRESS.md#19-november-2026--gard-catalysis-on-reversible-transfers)

```bash
"$cells_python" -B checks/gard_catalysis.py
"$cells_python" -B checks/gard_catalysis.py --controls-only
```

For FR-31, run the four synthetic cohort-size checks. The FR-38 commands compare point releases and interval counters, then run three compiled RNA worlds with marks in [2, 4) and [6, 8) s. The replay saves half-second observations and compares reconstruction on half-second and two-second grids. The last command checks FR-42 in the labelled and unlabelled tissue, tests its finite-step math on NumPy and CPU JAX, and recalculates the paired Actn1 fractions. [Area bounds](PROGRESS.md#fr31-area-bounds) · [Marked RNA windows](PROGRESS.md#fr38-marked-fates) · [Neutral tissue labels](PROGRESS.md#fr42-neutral-survival)

```bash
"$cells_python" -B checks/vesicle_area.py
"$cells_python" -B checks/vesicle_area.py --osmotic-evidence
"$cells_python" -B checks/arrival_windows.py --reference-only
"$cells_python" -B checks/arrival_windows.py
JAX_PLATFORMS=cpu "$cells_python" -B checks/arrival_survival.py
```

To compare release histories across revisions, set `before_snapshot` and `after_snapshot` to frozen Cells checkouts containing `SNAPSHOT.json` and `release_output` to a run directory. Each capture writes ten fresh archives. The comparison checks each array’s shape, dtype and bytes. [Item 5 results](PROGRESS.md#item5-release-history)

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 "$cells_python" -B checks/release_history_arrays.py "$before_snapshot" "$release_output/before"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 "$cells_python" -B checks/release_history_arrays.py "$after_snapshot" "$release_output/after"
PYTHONPATH="$after_snapshot/src:$after_snapshot" "$cells_python" -B -m validation.tissue.composite_crossrev compare "$release_output/before" "$release_output/after"
```

For the GARD v2 two-word cache, replay the reversible event, signed updates and precision guard. The separate range command checks an admitted finite-rate event, upper and lower exponent boundaries, and explicit capacity on both sides of 4,096. It exits with status 1 if any of its nine expectations fails. For templated polymerisation, check the two balances across every saved row of three compiled worlds, including two chains competing for one machine pool. [Cache precision](PROGRESS.md#gard-v2-cache) · [Repaired and historical range checks](PROGRESS.md#gard-v2-range-repair) · [Polymerisation balances and measurements](PROGRESS.md#polymerisation-balances)

```bash
"$cells_python" -B checks/gard_cache.py
"$cells_python" -B checks/gard_cache.py --range
"$cells_python" -B checks/polymerisation_balances.py
```

For a chain with a terminal RNA hold, check both machine-return policies as the completion-marking window closes and the durable fraction changes. The second command asks the public reader for both physical and marked RNA in two lossless controls. [Machine and residue balances](claims/polymerisation-machines.md) · [Four fate records](claims/release-fate-export.md)

```bash
"$cells_python" -B checks/terminal_release.py
"$cells_python" -B checks/terminal_release.py --lossless
```

For [residue and energy accounting across replacements](claims/release-replacement-balances.md), run `"$cells_python" -B checks/release_replacement.py`. It checks the events at 60 and 120 s separately from the next step and tests whether missing material or a wrong energy reference would be detected.

On a Cells revision with the replacement fixture, run `python -m validation.gene_regulation.replace_restart --out NEW_DIRECTORY`. In the same Cells environment, `python checks/producer_replacement.py NEW_DIRECTORY/replace_restart.json` checks the saved counters and labels. Keep the JSON beside the run’s `checkpoint/` directory. [Results and public admission status](PROGRESS.md#fr38-producer-replacement)

For ideal and regular assembly mixing, one command checks the 592 registered probe states under both count measures and rebooks four compiled trajectories. It compares the activity curves with Shaw’s 25 DOPC measurements and Parker’s independent crystal-onset endpoint. [Driver](checks/assembly_mixing.py) · [Fit, assumptions and results](PROGRESS.md#19-november-2026--ideal-and-regular-assembly-mixing)

```bash
"$cells_python" -B checks/assembly_mixing.py
```

For stochastic encounters and transition-state catalysis, compare the two directional rates with and without the catalyst, then replay a two-state clock on the same random draws. The full run returns status 1 when an expected rate or clock fails. The controls-only run checks the ordinary pairs, boundary cases and two equivalent or well-conditioned clocks. The last command evaluates the confined-binding measurements using the engine’s pool reaction. [Clock reproducer](checks/assembly_kinetics.py) · [Measured occupancies](PROGRESS.md#19-november-2026--stochastic-encounters-and-transition-state-catalysis) · [Opposed-contact clock retest](PROGRESS.md#claim-source-review)

```bash
"$cells_python" -B checks/assembly_kinetics.py
"$cells_python" -B checks/assembly_kinetics.py --controls-only
"$cells_python" -B checks/confined_binding.py
```

The inward-rectifier driver checks the current–voltage slope, equivalent concentration normalizations and Kir4.1 currents at matched driving voltage. All three normalizations now produce the same current, transfer and heat. The symport driver checks all four sodium counts and compares the two-sodium carrier with measured charge, particle flux and voltage shifts. [Original experimental comparisons](PROGRESS.md#19-november-2026--inward-rectification-and-sodium-anion-symport) · [Retest of all six numerical findings](PROGRESS.md#six-numerical-retests)

```bash
"$cells_python" -B checks/inward_rectifier.py
"$cells_python" -B checks/inward_rectifier.py --controls-only
"$cells_python" -B checks/sodium_anion_symport.py
```

For the eight-state two-sodium carrier, compare each edge with an independent stationary master equation and test the predicted dose response against measured propionate currents. The full run also checks whether the diagnostic flux agrees with the material flux down to 10⁻³⁰² fmol/s capacity and at zero. The original extreme-capacity case passes on the repaired engine. [Proof and biological comparison](claims/sodium-anion-diagram.md) · [Repair verification](PROGRESS.md#sodium-anion-capacity-repair)

```bash
"$cells_python" -B checks/sodium_anion_diagram.py
"$cells_python" -B checks/sodium_anion_diagram.py --controls-only
```

For the potassium–anion operator, compare a closed two-compartment run with the exact concentration trajectory. The full comparison checks admission of the coarse step and finite chemical affinity and heat at extreme concentration ratios. The second command runs the smaller-step controls. [Original result](PROGRESS.md#19-november-2026--potassium-and-anion-cotransport) · [Overflow repair and retest](PROGRESS.md#potassium-affinity-repair)

```bash
"$cells_python" -B checks/potassium_anion_symport.py
"$cells_python" -B checks/potassium_anion_symport.py --controls-only
```

For water and potassium–anion transport in changing volumes, compare the CPU engine with two independent numerical integrators. The second command checks vesicle swelling, red-cell volumes, pressure-driven flow and the water change accompanying measured solute transfer in trout red cells. [Proof, experiments and numerical results](claims/osmotic-water.md)

```bash
"$cells_python" -B checks/osmotic_water.py
"$cells_python" -B checks/osmometry.py
```

For the tissue balance, the driver follows A and B through one 50 ms composite step on twelve finite extracellular compartments. It compares the change in their stored amounts at nodes 2 through 5 with the signed transfers on the two boundary faces. Each species also has to account for its share of the local conversion. The same comparison runs on the full chain and with the largest boundary face reversed in the recorded transfers. The existing passive-chain test checks the trajectory against the independent split-step reference. [Regional driver](checks/regional_balance.py) · [Reference comparison](../tests/unit/test_species_reactions_composition.py#L84)

```bash
"$cells_python" -B checks/regional_balance.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  '../tests/unit/test_species_reactions_composition.py::test_guard_2_linear_networks_on_the_chain_run_the_engine_orders_map[passive]'
```

</details>
