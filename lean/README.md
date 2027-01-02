# Cells proofs

A Lean theorem states what follows from a law under explicit assumptions. A numerical replay checks what a particular engine revision computed. A wet-lab comparison asks whether an experiment measured the same quantity.

| I want to | Start here |
| --- | --- |
| Find a proof by mechanism or engine ID | [Topics](#proof-index) · [Laws](COVERAGE.md#registered-laws) · [Operators](COVERAGE.md#registered-operators) |
| Investigate a discrepancy | [Failing numerical checks](COVERAGE.md#failing-numerical-checks) · [Open checks](COVERAGE.md#open-numerical-checks) · [Results by date](PROGRESS.md) |
| Understand a measurement | [Paired wet-lab evidence](WET_LAB_EVIDENCE.md) · [Examples by physical question](docs/EXAMPLES.md) |
| Run or extend the checks | [Build](#build) · [CPU comparisons](#cpu-comparisons) · [Maintain the register](#maintaining-the-claims) · [Reuse a proof](#reusing-a-proof) |

## Proof index

A law or operator is covered when at least one proved claim names it directly. The table counts each claim once, including results that span several pieces. **Checked**, **failed** and **open** describe the recorded numerical comparison. The last column includes partial measurements. The [numerical failures](COVERAGE.md#failing-numerical-checks) and [wet-lab discrepancies](WET_LAB_EVIDENCE.md#cells-replay-results) are separate lists.

<!-- generated: claims-index -->

Direct Lean claims cover [75 of 75 laws](COVERAGE.md#registered-laws) and [40 of 40 operators](COVERAGE.md#registered-operators).

| Category | Registered laws with proof | Claims with proof | Numerical checks | Claims with biological evidence |
| --- | ---: | ---: | --- | ---: |
| [Membrane transport and osmosis](COVERAGE.md#category-membrane-transport) | 7 of 7 | 12 of 12 | 12 checked | 11 |
| [Ion channels and junctions](COVERAGE.md#category-channels-and-junctions) | 17 of 17 | 18 of 18 | 18 checked | 16 |
| [Pumps and cotransport](COVERAGE.md#category-pumps-and-cotransport) | 24 of 24 | 27 of 27 | 27 checked | 24 |
| [Reactions and binding](COVERAGE.md#category-reactions-and-binding) | 6 of 6 | 46 of 46 | 45 checked · 1 failed | 25 |
| [Molecular assembly and catalysis](COVERAGE.md#category-molecular-assembly) | 19 of 19 | 51 of 51 | 50 checked · 1 failed | 31 |
| [Tissue transport and conservation](COVERAGE.md#category-tissue-and-conservation) | 2 of 2 | 70 of 70 | 67 checked · 3 failed | 39 |
| [Cell physiology](COVERAGE.md#category-cell-physiology) | — | 5 of 5 | 5 checked | 4 |
| **All topics** | 75 of 75 | 229 of 229 | 224 checked · 5 failed | 150 |

[Paired wet-lab evidence](WET_LAB_EVIDENCE.md) covers 81 of 229 claims. Across 119 comparisons, two independent studies support the stated assumption in 66 and challenge it in 12. [Cells replay results](WET_LAB_EVIDENCE.md#cells-replay-results) flag 8 discrepancies. Of the original eight, D351 confirmed three findings and classified five as indications. It found no errors within the laws’ stated domains. [D351 ruling](https://github.com/Eidosoma/Cells/blob/cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8/docs/history/DECISIONS_D001_D400.md#d351-the-wet-lab-gap-diagnosis-three-rows-confirmed-none-wrong-inside-its-claimed-domain-fr-55-goes-to-normal-the-user)

<!-- /generated -->

### Reading a result

The [midpoint channel claim](claims/midpoint-sensor-availability.md) illustrates the distinction. At the tested dose, Lean gives a channel availability of 0.60. Near the smallest normal binary64 value, [compiled CPU JAX read 0.50 on D571](PROGRESS.md#d571-supply-read). [On D575](PROGRESS.md#d575-sensor), both CPU readings round to 0.60 and differ by one binary64 step. Each path matched the potassium transfer in its preloaded control. This closes the numerical comparison. The biological question remains open.

#### How a small free pool can change a decision

On [D602](PROGRESS.md#d602-binding), all 18 reconstructed ligand totals met the tolerance, but eight cases missed it for free concentrations. This led to six wrong decisions when both ligands rose together. The [D605 repair replayed on D606](PROGRESS.md#d606-binding) passed all 18 cases and all 28 [equal-drive decisions](claims/binding-equal-drive.md). A [single residual](docs/EXAMPLES.md#binding-residual) confirmed 116/116 free readings. The separate [stored response matrix](claims/binding-ligand-response.md) still loses six small positive projections.

The [nearby directions](docs/EXAMPLES.md#binding-tilt) show why checking only the sign can miss the problem. All three stored matrices have individually nearest entries. Their projections are positive in 24 of 27 readings, yet only six meet the magnitude tolerance. Evaluating the scalar response from the binding forms passes 27 of 27.

#### Pressure, volume and transport over time

The [pressure bounds](docs/EXAMPLES.md#tube-bounds) apply separately to each passive component. On [D614](PROGRESS.md#d614-wall), all 12 pressure cases passed. Four long steps missed the final volume by **0.00379 pL** even though the reported rate met its tolerance. Multiplying the rate error by the step length exposes the discrepancy.

The [FR-67 CPU replay](PROGRESS.md#fr67-host) covers **1,014 checks** from a single tube to a [two-loop network with two moving walls](PROGRESS.md#fr67-paired). A [sealed vessel](PROGRESS.md#fr67-sealed) with one wall and no injections must keep its volume even when the static pressure rounds. In [48 coupled cases](PROGRESS.md#fr67-coupled), a stationary pool sends 3 amol and receives 0.5 amol. Its withdrawal limit depends on the full 3 amol. The [flow](claims/tube-pressure-flow.md), [wall](claims/tube-wall-work.md), [layer](claims/tube-layer-carriage.md) and [reserve](claims/tube-donor-reserve.md) claims separate these numerical checks from experimental evidence.

The [48 signed-input checks](PROGRESS.md#fr67-signed) passed. The separate [near-dry test](PROGRESS.md#fr67-conditioning) exposed two concentration errors. Withdrawing nearly all the liquid at a cap of 1 left **1.25 µM** from a uniform 1 µM solution. The default cap of 0.90 refused both steps.

A [two-chamber check](PROGRESS.md#fr67-split) separates the face balance from concentration accuracy. All 36 pairs of amounts agree with the face transfers. Only 14 preserve a uniform concentration. In a [3 pL chamber](PROGRESS.md#fr67-drain), rounding the starting concentration or the liquid withdrawal can independently change the result. [Lean shows when the two stored amounts cannot sum exactly](docs/EXAMPLES.md#tube-drain) while keeping the donor concentration accurate.

The [two-receiver check](PROGRESS.md#fr67-outlets) holds both receivers’ liquid gains fixed. With the default reserve, [the donor error bound](docs/EXAMPLES.md#tube-outlets) is independent of the number of outlets under stated rounding assumptions. With cap 1 and only 2⁻⁵¹ pL left, changing the allocation across two parallel edges changed the donor reading by **0.15625 µM**.

The [reversal test](PROGRESS.md#d610-history) starts two chambers at the same concentration. Each withdrawal uses less than 0.002% of the donor in the longest run. Default settlement first misses at step 2,777. Reversing the flow hides the drift by the end. On D610, keeping `exact_settlement=True` at every step preserves the [packet sums](docs/EXAMPLES.md#tube-packets) through all 8,192 steps and 264 reloads of this run.

**Can a proposed withdrawal keep the donor concentration accurate?** The [decision rule](docs/EXAMPLES.md#tube-guard) checks stock and volume together. At the same tiny remaining volume, one solution stayed at 1 µM and another fell from 1.5 to 1.375 µM. On [D614](PROGRESS.md#d614-guard) all 47 withdrawals admitted at the default 0.90 cap met tolerance. At cap 1, 60 of 80 missed in both settlement modes. [Exact settlement](PROGRESS.md#d614-history) preserved all 14,354 steps of the separate history test.

#### Motion and contact

The [D614 CPU replay](PROGRESS.md#d614-clearance) passed all 67 straight-wire clearance cases and all 36 [two-site mobility checks](claims/two-site-mobility.md). On [D609](PROGRESS.md#d609-clearance) the solver reported four overlaps as separated and skipped four others. The [exact test](docs/EXAMPLES.md#swept-segments) checks both bounds and [how pairs are selected](docs/EXAMPLES.md#swept-filters). The clearance inputs have zero acceleration.

<details>
<summary>Other comparisons against independent references</summary>

- [Reversible assembly](docs/EXAMPLES.md#gard-grid) should produce zero heat on a balanced edge. At two catalyst scales, the original cache gives errors of both signs. The ledger refuses all six affected runs. Version 2 recovers zero on all ten tests.

- [Mixed reaction derivatives](PROGRESS.md#d597-mixed) reveal a cancellation error. The two log inputs contribute separately to the rate J. Squaring J couples them. At a log difference of 350, D596 lost one of the two mixed derivatives of J². D597 recovered both across all 13 inputs and four differentiation modes.
- [Eight exact debits](docs/EXAMPLES.md#one-word-return) can leave 24 ticks when 32 should remain. On [D596](PROGRESS.md#d596-field), all 80 eight-port cases in the debit check followed the specified rounding order. Only 32 recovered the exact amount. With [withdrawals first and two-word arithmetic](docs/EXAMPLES.md#split-returns), the [D606 replay](PROGRESS.md#d606-field) recovered 80/80 amounts and all nine moving histories.
- [Moving contacts](PROGRESS.md#d580-contact) agreed across a periodic boundary on three revisions. Against the independent integral, correct decisions rose from 72/96 to 90/96 to 96/96. [D583](PROGRESS.md#d583-gap) exposed a different problem. At a 0.025 µm gap the CPU admitted a negative reference offer. [D585](PROGRESS.md#d585-gap) refused it and accepted the positive neighbor at both quadrature orders.
- [At equilibrium](PROGRESS.md#d580-flux), a reaction can have zero net flux and a nonzero slope. D580 recovered that slope in both standalone functions while preserving the [coupled operator’s two relaxation rates](PROGRESS.md#d577-relaxation). [D583](PROGRESS.md#d583-curvature) missed the curvature of the squared flux at equilibrium. For the [mean chemical potential](docs/EXAMPLES.md#joint-curvature), varying two amounts together exposed a sign reversal. In one direction at zero change, [D588](PROGRESS.md#d588-curvature) gave +0.5 where the normalized curvature must be −1. [D589](PROGRESS.md#d589-derivatives) recovered both curvatures.
- [Two reaction derivatives](docs/EXAMPLES.md#common-shift-resolution) can each round to the nearest binary64 value and still cancel to zero. [On D588](PROGRESS.md#d588-resolution) this happened for a nonzero rate. [D589](PROGRESS.md#d589-derivatives) resolves all six small shifts in forward mode. Even exact addition of the separately stored partials loses more than 1% in each case.
- [Two competing ligands](docs/EXAMPLES.md#binding-inverse) give a free-log response of (2, −2) per fmol to opposite changes in their totals. At log weight 80, rounding each exact inverse entry first gives (0, 0). In the [lag calculation](PROGRESS.md#d597-binding-lag), D597 failed even at rest. Writing the same conservation constraints in [different coordinates](docs/EXAMPLES.md#binding-lag) recovered all 12 controls.
- [A 65-form binder](PROGRESS.md#d591-binding-ladder) has a unique equilibrium, yet D591 refused it. [Checking how far the form weights move relative to each other](docs/EXAMPLES.md#binding-guard) lets a separate reader reach the root in five steps. Comparing rounded objectives alone can reject all ten downhill trials.
- [Two adjacent inputs](PROGRESS.md#d591-binding-contrast) give the same rounded log weight for one form. Their acceptable responses are disjoint. [The proof](docs/EXAMPLES.md#binding-contrast) shows why keeping the difference between log weights matters even before computing the probabilities.
- A [small positive response](docs/EXAMPLES.md#binding-anchor) can disappear in a stored matrix. On seven inputs the [scalar control](PROGRESS.md#d591-binding-anchor) recovered all 21 positive readings. D591's matrices gave 13.
- [Binding response](PROGRESS.md#d589-binding-curvature) can pass every entry check and still have the wrong sign along a joint concentration change. With two competing releases, both CPU implementations returned a negative response where [the proof requires a positive one](docs/EXAMPLES.md#binding-curvature). At lower concentrations even [rounding the exact entries to nearest](docs/EXAMPLES.md#binding-resolution) loses the entire response. For five signed equilibria, [the totals tell us which column to replace](docs/EXAMPLES.md#binding-demand) before rounding. That choice kept the [reference response positive in every direction](PROGRESS.md#d589-binding-demand), even where one free concentration is too small to store in binary64.
- [Three ligands sharing one binder](PROGRESS.md#d583-joint) illustrate why the feasibility test and the computed concentrations need separate checks. On D585 one accepted result [required 29.15 times the available inventory](PROGRESS.md#d585-binding-budget). [Two interval refinements](docs/EXAMPLES.md#binding-release-bounds) identify the rounded reference. [A separate test](docs/EXAMPLES.md#binding-trial-check) can certify the returned values without solving again. For unequal releases, [weight the inventory by copy count](docs/EXAMPLES.md#weighted-release) and [normalize every direction](docs/EXAMPLES.md#binding-margin) before comparing margins. A sign check alone can miss 8 mM in place of 3.90 mM.

</details>

For a worked example, [four readings](docs/EXAMPLES.md#four-relaxation-readings) show when a single relaxation rate can be ruled out. For a comparison with experiments, see [which features of a tube cycle have independent measurements](PROGRESS.md#fr67-cycle-evidence). The [withdrawal check](PROGRESS.md#tube-remainders) tests the arithmetic of the remaining stock separately.

A claim page links to its assumptions, theorem names, tested engine and evidence checkpoint. Numerical results span multiple revisions. The [inventory](registry.json) records where the law and operator names came from. To see what has changed, [compare the pinned sources](#checking-whether-the-engine-code-changed).

## Biological evidence

Each row in the paired wet-lab register names the assumption, what each study measured and whether the groups collected independent data. The Cells replay column records what the law predicts for the shared observable, including fitted or missing inputs. For example, [two caffeine studies](PROGRESS.md#d587-caffeine) measured transfer in the predicted direction. A [volume calculation](docs/EXAMPLES.md#bath-fraction) shows what it would take for the readings to balance. The work lists show which claims have measurements ready to pair and which still need a second dataset. [Paired evidence](WET_LAB_EVIDENCE.md) · [Cells replay results](WET_LAB_EVIDENCE.md#cells-replay-results) · [Claims awaiting paired review](WET_LAB_EVIDENCE.md#awaiting-paired-review)

[Claims seeking a second dataset](WET_LAB_EVIDENCE.md#seeking-a-second-dataset) · [Experimental examples](docs/EXAMPLES.md) · [Voltage pilot closeout](../reports/BIO003_PILOT_CLOSEOUT.md)

## Build

Run commands from `lean/`. With Lean 4.19.0 and the pinned dependencies available, check the generated pages **before** building. The default build compiles the library, checks the named theorems and their axioms, and regenerates the pages.

```bash
python3 -B scripts/generate_claims.py --check
lake build
```

<details>
<summary>First build on Linux x86-64</summary>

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

</details>

<details>
<summary>Optional unit, mixing and Hill checks</summary>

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

</details>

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

The [CPU replay guide](docs/CPU_REPLAYS.md) groups commands by engine revision and physical question. Start with the [CPU environment](docs/CPU_REPLAYS.md#environment) in the [Cells checkout](../README.md#get-started). The driver records are separate from `lake build`.

With just Python’s standard library, recompute the [tube measurements](PROGRESS.md#fr67-rigid), [timing bounds](PROGRESS.md#fr67-readouts) and [profile bounds](PROGRESS.md#d586-tube-profile). Look under `pulsatile_bands` to see which velocity signs survive a change in the assumed radius. The second command gives a [lower bound on gross withdrawals](PROGRESS.md#tube-observed) from phase exchange. Running the [sealed-wall check](PROGRESS.md#tube-certificate) or other network calculations requires the FR-67 host modules.

```bash
python3 -I -B checks/tube_network.py bench
python3 -B checks/tube_bench.py reference
```

<details>
<summary>Replay shortcuts by revision</summary>

- [D614 wire clearance, two-site mobility and FR-67](docs/CPU_REPLAYS.md#d614)
- [D610 withdrawal decisions and exact packet settlement](docs/CPU_REPLAYS.md#d610)
- [D609 clearance, motion and transport history](docs/CPU_REPLAYS.md#d609)
- [D607 tube histories, mobility, clearance, binding and heat](docs/CPU_REPLAYS.md#d607)
- [D606 field returns](docs/CPU_REPLAYS.md#d606-field) · [Binding and lag](docs/CPU_REPLAYS.md#d606-binding)
- [D603 two receivers](docs/CPU_REPLAYS.md#tube-outlets) · [Withdrawal from a 3 pL chamber](docs/CPU_REPLAYS.md#tube-drain)
- [D602 binding, error bounds and diagnostic correction](docs/CPU_REPLAYS.md#d602-binding) · [FR-67 mixed edge](docs/CPU_REPLAYS.md#tube-split)
- [D600 free concentrations, inverse sums, lag and earlier binding controls](docs/CPU_REPLAYS.md#binding-free-pool)
- [D597 reaction derivatives and the D596 comparison](docs/CPU_REPLAYS.md#replaying-the-d597-checks)
- [D596 field returns and moving histories](docs/CPU_REPLAYS.md#replaying-the-d596-checks)
- [D591 binding steps, projected responses and two-word port returns](docs/CPU_REPLAYS.md#replaying-the-d591-checks)
- [D589 binding response, unequal releases, derivative repairs and field grouping](docs/CPU_REPLAYS.md#replaying-the-d589-checks)
- [D588 joint curvature, exact field debits and two-word controls](docs/CPU_REPLAYS.md#replaying-the-d588-checks)
- [D587 joint derivatives, two-word returns and caffeine transfer](docs/CPU_REPLAYS.md#replaying-the-d587-checks)
- [D586 passive field returns and signed-increment derivatives](docs/CPU_REPLAYS.md#replaying-the-d586-checks)
- [D585 periodic gaps, offer signs and checkpoint precision](docs/CPU_REPLAYS.md#replaying-the-d585-checks)
- [D583 binding coordinates, joint margins, flux curvature and periodic gaps](docs/CPU_REPLAYS.md#replaying-the-d583-checks)
- [D582 cooperative ring jumps and signed binding margins](docs/CPU_REPLAYS.md#replaying-the-d582-checks)
- [D580 moving contacts, cutoff bounds and equilibrium derivatives](docs/CPU_REPLAYS.md#replaying-the-d580-checks)
- [D577 coupled reaction rates](docs/CPU_REPLAYS.md#coupled-reactions-at-equilibrium) · [Moving contacts and ideal reaction derivatives](docs/CPU_REPLAYS.md#replaying-the-d577-checks)
- [D576 moving contacts and the two-word debit calculation](docs/CPU_REPLAYS.md#replaying-the-d576-checks)
- [D575 midpoint doses, switch cycles and contact decisions](docs/CPU_REPLAYS.md#replaying-the-d575-checks)
- [D574 neighboring contact thresholds and independent image calculation](docs/CPU_REPLAYS.md#replaying-the-d574-checks)
- [D573 near-zero offers, peer order, switch redraws and copy counts](docs/CPU_REPLAYS.md#replaying-the-d573-checks)
- [D572 unforced diffusion and measured profiles](docs/CPU_REPLAYS.md#replaying-the-d572-checks)
- <a id="replaying-the-d571-checks"></a>[D571 periodic contact and channel readout](docs/CPU_REPLAYS.md#replaying-the-d571-checks)
- <a id="replaying-the-d569-checks"></a>[D569 sensor precision](docs/CPU_REPLAYS.md#replaying-the-d569-checks)
- <a id="checking-tube-flow-and-storage"></a>[Tube flow and storage](docs/CPU_REPLAYS.md#checking-tube-flow-and-storage)
- <a id="replaying-the-d567-checks"></a>[D567 motor switching and periodic fields](docs/CPU_REPLAYS.md#replaying-the-d567-checks)
- <a id="replaying-the-d566-checks"></a>[D566 sensor trajectories](docs/CPU_REPLAYS.md#replaying-the-d566-checks)
- <a id="replaying-the-d565-checks"></a>[D565 reaction products and switch limits](docs/CPU_REPLAYS.md#replaying-the-d565-checks)
- <a id="replaying-the-d564-checks"></a>[D564 switching, motion and receptor controls](docs/CPU_REPLAYS.md#replaying-the-d564-checks)
- <a id="replaying-the-d563-checks"></a>[D563 quinol oxidation](docs/CPU_REPLAYS.md#replaying-the-d563-checks)
- <a id="replaying-the-d556-checks"></a>[D556 pressure and chemistry](docs/CPU_REPLAYS.md#replaying-the-d556-checks)
- <a id="replaying-the-d552-checks"></a>[D552 field sampling](docs/CPU_REPLAYS.md#replaying-the-d552-checks)
- <a id="replaying-the-d534-checks"></a>[D534 membrane surface and division](docs/CPU_REPLAYS.md#replaying-the-d534-checks)
- <a id="replaying-the-d508-checks"></a>[D508 reaction and field checks](docs/CPU_REPLAYS.md#replaying-the-d508-checks)
- <a id="field-clock-replay"></a>[Field clock](docs/CPU_REPLAYS.md#field-clock-replay)
- <a id="box-contact-replay"></a>[Physical box contacts](docs/CPU_REPLAYS.md#box-contact-replay)

</details>

## Maintaining the claims

Edit [claims.json](claims.json) and regenerate the pages. The files under `claims/` with a generated header are outputs. A stable `id` gives each claim its note under `claims/`. Set `category` to a key from the register’s `categories` map. The key keeps the section link stable when its display title changes. In `formal.theorems`, map fully qualified Lean names to their source files. Use `uses` to link claims that build on earlier proofs. [Editable register](claims.json) · [JSON Schema](claims.schema.json)

Laws inherit the topic of their direct proofs. Use `law_categories` to put a law awaiting its first proof in the right section, or to choose its primary topic when proofs span several categories. Newly registered laws awaiting classification appear together in the overview.

In `formal.about`, list the canonical registry IDs whose law or operator property the theorem establishes. General composition and accounting theorems can leave this empty. In `numerical.comparisons`, list the comparison IDs for the claim. Each comparison names the models, laws and operators it exercised. For engine runs, `engine_revision` identifies the code that ran. The `record_revision` pins the comparison driver, the published result and any measured data files listed in `record_inputs`. The source audit also detects changes to those inputs. For a reference calculation this revision also pins the implementation. File paths in the register start at the checkout root. Commit the result with its driver, or pin the first commit containing the result after checking that its driver and inputs are unchanged. Give the result a stable HTML anchor in the report.

For a global index, read every entry in [claims.json](claims.json) at the revision being displayed. For a piece, match its full ID in `formal.about`. Count distinct claim IDs across pieces and show `formal.status`, `numerical.status` and `biology.status` separately. The [ideal flux slope](claims/ideal-flux-sensitivity.md) names an embedded law without a separate registry entry. The [periodic contact claim](claims/periodic-cube-response.md) has no `formal.about` field. Both belong in the global count. A comparison can exercise several pieces without identifying which one caused a failure.

In `biology.observable` and `unit`, name the quantity the claim needs. Use `biology.finding` for a brief published measurement, its scope and its primary citation. The generator puts that finding in the detailed catalog and the claim page. Formal experimental comparisons go in `biology.evidence`. The catalog reads their observed and predicted values, assessment and citation directly from those records. A claim awaiting measurements displays its requested observable.

The Search agent collects primary biological references in `claims/incoming/`, with the preparation, protocol, measured quantity, uncertainty and figure or table. The Lean lane checks the corresponding engine observable and records the comparison in the register. Enter a biological verdict when a comparison has a documented outcome. [Reviewed measurements and follow-up](PROGRESS.md#19-november-2026--biological-evidence-review) · [Channel voltage-clamp sources](claims/incoming/channel-gating-evidence.md)

To review two experiments together, add a `biology.pairs` entry to the claim and reference its two `biology.evidence` dataset IDs. State the shared assumption, outcome, data origins and comparison at the measured conditions. Use `not_independent` when reused data or a shared model underlying the observable prevent confirmation of an independent result. Use `inconclusive` when the observables or conditions cannot settle the question. A pair that supports one assumption can coexist with an open or mixed whole-claim verdict.

When a pair has been assessed against Cells, record the result in `replay.status` and explain it in `replay.assessment`. Name the shared observable, which inputs came from fitting and which measurements a replay still needs. Pairs awaiting assessment appear as “Awaiting replay”. [Replay verdicts and examples](WET_LAB_EVIDENCE.md#cells-replay-results)

The default `lake build` checks that each named theorem exists in its declared module. The [claim checker](scripts/CheckClaims.lean) uses [Lean’s axiom collector](https://github.com/leanprover/lean4/blob/6caaee842e9495688c1567e78c0e68dbb96942aa/src/Lean/Util/CollectAxioms.lean#L21) once across the register, sharing already visited dependencies. The build rejects a proof that depends on a placeholder (`sorryAx`), including through an import. It reports any axioms beyond `propext`, `Classical.choice` and `Quot.sound` for review. Use `#print axioms` on individual theorems to locate any additional physical postulates and record them with the claim.

The build then regenerates the topic overview, claim notes, coverage catalog and paired wet-lab register. With `CELLS_PYTHON` set to the Cells Python interpreter, the build also refreshes the registry inventory from the active checkout. A build using standard-library Python reads the last exported inventory and the checkout’s ID translation table. Commit the generated files alongside edits to the register. The documentation commands below run from `lean/`.

```bash
python3 scripts/generate_claims.py
python3 scripts/generate_claims.py --check
```

After an engine landing, check the inventory from a clean checkout or clean source snapshot in the Cells environment. Omit `--check` to refresh the inventory and pages when the maps change.

```bash
"${CELLS_PYTHON:-python3}" -B scripts/generate_claims.py --live-registry --check
```

[registry.json](registry.json) records the `revision` and `dirty: false` of the clean `cells.declarations@3` export. The check compares the `law` and `operator` maps, including source paths and line numbers. A Lean-only commit leaves the export revision in place. A refresh preserves every comparison's tested revision and verdict. The engine's rename table connects historical spellings to current IDs. [Registry manifest source](../src/cells/registry/declarations.py) · [ID translation for frozen inputs](../validation/id_table.py)

### Checking whether the engine code changed

Use `--live-registry --check` for the current inventory. Use `--check-sources` for historical drift. An exit of 1 from the latter identifies changed files. Inspect those changes before repeating or reclassifying a comparison. A new driver option or an added decision in a cited document can trigger the same signal as an engine change.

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

[Proof sources and design review](ENGINE_LAW_VERIFICATION.md) · [Test cost study](docs/LEAN_TEST_OPTIMIZATION_STUDY.md)

For new physics claims, look first for a compatible public theorem with matching assumptions and units. The charter gives the criteria for choosing a source, recording a direct import or optional comparison, and keeping a short proof local. [Cells Lean charter](AGENTS.md)

The single-site binding proof derives the Langmuir formula locally. For several forms and ligands, Physlib’s finite canonical ensemble gives each Cells form fraction at fixed free ligand activities. The binding claim also records how a magnesium–ATP affinity measured in one preparation performed in another. The face-power check imports the ATOMS Lab dimensional algebra. [One-site binding](claims/single-site-binding.md) · [Finite binding and ATP measurements](claims/binding-form-ensemble.md) · [Face-power example](claims/extracellular-face-dissipation.md)

The [volume–surface exchange proof](claims/volume-surface-step.md) uses convexity of Mathlib’s relative-entropy function `klFun` to bound the free energy of a redistribution. The cleft-fill and wash proofs use logarithm bounds on the same ideal mixing term. An optional check identifies their formula with `klFun`. A second optional check imports Physlib’s two-state ensemble and recovers the equilibrium open probability of a junction gate when the fitted gate coordinate equals the dimensionless energy gap. [Cleft heat](claims/cleft-mixing-heat.md) · [Wash heat](claims/compartment-wash.md) · [Gate specialization](checks/physlib/JunctionEquilibrium.lean)

Two monotonicity proofs from `grn-lean` also apply directly to the scalar Hill factors in Cells. The optional check compiles the pinned definition and both upstream proofs, verifies the equivalence with our log-space evaluation, and shows that basal channel availability preserves the activating and inhibiting dose responses. The chemistry review records which reaction-network results apply to the closed enzyme fixture. [Hill specialization](checks/hill/Response.lean) · [Regulated channel proof](claims/regulated-state-response.md) · [Chemistry libraries tested against Cells](ENGINE_LAW_VERIFICATION.md#chemistry-libraries-tested-against-cells)

Three optional chemistry imports cover the closed enzyme reaction, conservation of a molecule exchanged with a finite pool, and the effect of lowering one activation barrier. Run `bash checks/chemistry/check.sh` from `lean/` with the pinned Lean on your path. The first run fetches the selected modules and their licenses. [Tested imports and future chemistry options](ENGINE_LAW_VERIFICATION.md#chemistry-imports-for-cells) · [Cells proofs](checks/chemistry/Reuse.lean)
