# CPU replay guide

[Proof index](../README.md#proof-index) · [Results](../PROGRESS.md) · [Failing checks](../COVERAGE.md#failing-numerical-checks) · [Open checks](../COVERAGE.md#open-numerical-checks)

Run commands from `lean/`, including the ones on this page. Start with [the environment](#environment) and choose one comparison. For a historical result, use the **engine revision** and **evidence checkpoint** on the claim page. The checkpoint identifies the driver and inputs. If you point the same driver at a newer engine, record that as a new comparison.

## Find a replay

[D614 wire clearance, two-site mobility and FR-67](#d614)

[D610 withdrawal decisions and exact packet settlement](#d610)

[D609 wire selection, relative motion and transport history](#d609)

[D607 tube histories, mobility and clearance, binding sensitivity and catalyst heat](#d607)

[D606 field returns](#d606-field) · [D606 binding](#d606-binding) · [D603 outlets](#tube-outlets) · [D603 withdrawal](#tube-drain) · [D602 binding](#d602-binding) · [FR-67 mixed edge](#tube-split) · [D600 binding](#binding-free-pool) · [D597](#replaying-the-d597-checks) · [D596](#replaying-the-d596-checks) · [D591](#replaying-the-d591-checks) · [D589](#replaying-the-d589-checks) · [D588](#replaying-the-d588-checks) · [D587](#replaying-the-d587-checks) · [D586](#replaying-the-d586-checks) · [D585](#replaying-the-d585-checks) · [D583](#replaying-the-d583-checks) · [D582](#replaying-the-d582-checks) · [D580](#replaying-the-d580-checks) · [D577](#replaying-the-d577-checks) · [D576](#replaying-the-d576-checks) · [D575](#replaying-the-d575-checks) · [D574](#replaying-the-d574-checks) · [D573](#replaying-the-d573-checks) · [D572](#replaying-the-d572-checks) · [D571](#replaying-the-d571-checks) · [D569](#replaying-the-d569-checks) · [Tube networks](#checking-tube-flow-and-storage) · [D567](#replaying-the-d567-checks) · [D566](#replaying-the-d566-checks) · [D565](#replaying-the-d565-checks) · [D564](#replaying-the-d564-checks) · [D563](#replaying-the-d563-checks) · [D556](#replaying-the-d556-checks) · [D552](#replaying-the-d552-checks) · [D534](#replaying-the-d534-checks) · [D508](#replaying-the-d508-checks)

- [Reactions and mechanical constraints](#reactions-and-mechanical-constraints)
- [Finite fields and moving contacts](#finite-fields-and-moving-contacts)
- [Transport kinetics and motors](#transport-kinetics-and-motors)
- [Vesicle events and mitochondrial energy](#vesicle-events-and-mitochondrial-energy)
- [Cell replacement and division](#cell-replacement-and-division)
- [Wash and withdrawal](#wash-and-withdrawal)
- [Vesicles and membrane populations](#vesicles-and-membrane-populations)
- [Regulation and binding](#regulation-and-binding)
- [Junctions and membrane currents](#junctions-and-membrane-currents)
- [Pumps and cellular reactions](#pumps-and-cellular-reactions)
- [Assembly and lineage history](#assembly-and-lineage-history)
- [Carriers and tissue transport](#carriers-and-tissue-transport)

## Environment

Use the Cells CPU environment, or set `CELLS_PYTHON` to its interpreter. The Lean build and the CPU replays are separate commands. A driver normally prints JSON and exits 1 when the comparison fails. A missing fixture, wrong revision or unsupported option can instead prevent the comparison from running. Check the diagnostic and the linked result before interpreting the exit code.

```bash
mkdir -p .lake/tmp .lake/cache
export TMPDIR="$PWD/.lake/tmp" XDG_CACHE_HOME="$PWD/.lake/cache"
export PYTHONPATH="../src:.." PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_ENABLE_COMPILATION_CACHE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cells_python=${CELLS_PYTHON:-python}
```

For an engine in a different clean checkout or frozen snapshot, point `PYTHONPATH` at that tree's `src` directory and root in that order. Keep the driver and its data together. Use absolute paths if changing directories.

## By engine revision

<a id="d614"></a>

### D614 clearance, two-site mobility and tube transport

Use the [CPU environment](#environment) and the [D614 engine and readers](https://github.com/Eidosoma/Cells/tree/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa). Each command below should exit 0. The [clearance checks](#d609) use unchanged rational bounds and the [mobility check](#d607) keeps the same relative tolerance.

```bash
"$cells_python" -B checks/swept_clearance.py             # 9/9
"$cells_python" -B checks/swept_clearance.py --bounds    # 36/36
"$cells_python" -B checks/swept_clearance.py --filters   # 22/22
"$cells_python" -B checks/pair_mobility.py               # 36/36 and coincident centers refused
for section in pressure solvability bridge carriage gradients pulse pins walls endpoints \
    debits cycle loads products remainders counterflow coupled paired signed
do
    "$cells_python" -B checks/tube_network.py "$section" || exit 1
done
"$cells_python" -B checks/tube_bench.py host
"$cells_python" -B checks/tube_bench.py sealed
```

For the [1,062 tube checks](../PROGRESS.md#d614-guard), sum `passed` and `total` across the 18 network and two bench reports. Then run the [seven D610 commands](#d610) separately on D614. Keep the five reports that exit 1. The [guard](../PROGRESS.md#d614-guard) predicts whether the donor concentration passes. A correct prediction of a miss still leaves the concentration check failed. Compare [default and exact settlement](../PROGRESS.md#d614-history) over every prefix.

<a id="d614-wall"></a>

#### D614 pressure limits and long-step wall volume

Use the [later reader](https://github.com/Eidosoma/Cells/tree/4cfcebb1725a3b07f8867d71d8ebdae1246e4b3f/lean/checks) and the [D614 engine](https://github.com/Eidosoma/Cells/tree/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) with the [CPU environment](#environment). The 24 inputs are separate from the 1,062 earlier checks.

```bash
"$cells_python" -B checks/tube_network.py wall-bounds    # D614 passed 20/24, exit 1
```

Require all 12 component cases to return the expected pressures, rate and volume. On the long step, compare the accepted rate and the corresponding volume increment separately against the [rational reference](EXAMPLES.md#tube-bounds). Allow the final volume to round once or after the product. Only the four cases in which a nonzero load disappears at the common offset may instead return `unresolved wall pressure balance`. The other eight controls must return values. On [D614](../PROGRESS.md#d614-wall), only `checks.volume` failed.

<a id="d610"></a>

### D610 withdrawals and repeated transfers

Use the [environment](#environment), [D610 host](https://github.com/Eidosoma/Cells/tree/97dbe70e050bdad1c8cfe025395ed735f0c14312) and [readers](https://github.com/Eidosoma/Cells/tree/7431f7e22b39f1da8d71304e3eea0e50bd98279c/lean/checks). Run the commands individually. Five deliberately return 1 to expose the [remaining failures](../PROGRESS.md#d610-guard).

```bash
"$cells_python" -B checks/tube_guard.py                     # 428/428 predictions, exit 0
"$cells_python" -B checks/tube_history.py --exact-settlement # 14,354/14,354 steps, exit 0
"$cells_python" -B checks/tube_history.py                   # 11,715/14,354 steps, exit 1
"$cells_python" -B checks/tube_network.py conditioning      # 14/16, exit 1
"$cells_python" -B checks/tube_network.py split             # 14/36, exit 1
"$cells_python" -B checks/tube_drain.py                     # 36/54, exit 1
"$cells_python" -B checks/tube_outlets.py                   # 54/72, exit 1
```

In `tube_guard.py`, match `existing` by suite and zero-based index to each original report. The [reader](../checks/tube_guard.py#L118) forecasts both modes before running either. `reserve` checks the host refusal and input preservation. On admission, `inside`, `low` and `high` describe donor concentration. `enclosure: unresolved` requires the [midpoint calculation](EXAMPLES.md#tube-guard). Each prediction is scored against the observed word, even if the concentration itself fails. `volume_close` compares liquid independently. The reference is the binary64 starting ratio with relative tolerance 2 × 10⁻¹³ and zero absolute tolerance. The older conditioning and split cases have targets ≥ 1 µM, so their 2 × 10⁻¹⁴ µM absolute floor cannot change a verdict.

For [exact history](../PROGRESS.md#d610-history), keep the flag on throughout and carry the returned fractions forward. Each round trip reloads numerator and denominator pairs and hexadecimal volumes every 31 steps. Check `certified_turn_steps == steps` per trip. The junction uses a separate transport table.

<a id="d609"></a>

### D609 selection, clearance and transport

Use the [environment](#environment), [D609 engine](https://github.com/Eidosoma/Cells/tree/aaadb9fa568e1e4b9940510782acf62ff94c61fd) and [readers](https://github.com/Eidosoma/Cells/tree/bfc1d70e287cd84a00963cf6d7a24c2674de953e/lean/checks). Each command on D609 prints a complete JSON report and exits 1 on the documented discrepancy. Run separately and keep the failing reports for comparison.

```bash
"$cells_python" -B checks/swept_clearance.py             # 5/9
"$cells_python" -B checks/swept_clearance.py --bounds    # 24/36
"$cells_python" -B checks/swept_clearance.py --filters   # 12/22
"$cells_python" -B checks/tube_history.py                # 5,553/8,192 at 4,096 steps per leg
```

- [Bounds](../PROGRESS.md#d609-clearance) include both wire orders at three scales, contact, motion, padding and well-separated controls. The lower test charges diameter and twice the padding. The upper test charges diameter only. All comparisons use exact squares of the represented inputs.
- [Filters](EXAMPLES.md#swept-filters) use pairs strictly inside the active layer. Expect one evaluated box with and without planes and one retry when planes are enabled. A skipped pair has no finite upper witness (`upper` is null). Inspect `leaf_pairs`, `evaluated_boxes` and `checks.speed`. The squared speed ceiling must cover the largest exact relative endpoint displacement squared over the unit interval.
- [Transport](../PROGRESS.md#d609-history) uses the default settlement rule. The [opt-in comparison](#d610) starts at D610.

<a id="d607"></a>

### D607 flow, mechanics, binding and heat

Use the [environment](#environment), [D607 engine and fixtures](https://github.com/Eidosoma/Cells/tree/dd6ebaa24ae28c88436a3d2f6ae1d05387d3c073) and [readers](https://github.com/Eidosoma/Cells/tree/35df880bb7907dcc678a50fd0d227190ac1fc837/lean/checks). Run each line separately. The comments give the observed exit status on this revision. An exit of 1 with a complete report means a failed comparison. Keep the report when retesting a fix.

```bash
"$cells_python" -B checks/tube_history.py          # 1
"$cells_python" -B checks/pair_mobility.py         # 0
"$cells_python" -B checks/swept_clearance.py       # 1
"$cells_python" -B checks/binding_tilt.py          # 1
"$cells_python" -B checks/gard_pair_grid.py --version 1  # 1
"$cells_python" -B checks/gard_pair_grid.py --version 2  # 0
```

| Check | What to inspect in the JSON |
| --- | --- |
| [Passive history](../PROGRESS.md#d607-history) | Each key gives steps per leg or the layered junction. Compare `passed` with `steps` and inspect `first_miss`. In `turns`, each `step_ticks` list contains the distinct signed stock changes in units of 2⁻⁵³ amol over that leg. The separate two-word sum is diagnostic. |
| [Mobility](../PROGRESS.md#d607-mobility) | Compare the maximum absolute entry discrepancy divided by the maximum absolute reference entry with 2 × 10⁻¹³ for each matrix. The power check compares site and generalized power. Also require positive power, positive eigenvalues and the coincident-center refusal. |
| [Clearance](../PROGRESS.md#d607-clearance) | Inspect `checks` for each bound. `support` measures centerline distance. The other bounds include diameter. Require every lower bound to be conservative even when negative, and a positive retry on the two separated controls. |
| [Binding](../PROGRESS.md#d607-binding) | Each tilt reports `dense` and `scalar` separately. `positive` checks sign. The magnitude test requires relative error at most 2⁻⁴⁵ against both ends of the rational enclosure, scaled by its lower endpoint. |
| [Heat](../PROGRESS.md#d607-heat) | `quarter` counts quarters of the upward spacing at the diagonal. Require the correct reverse factor, a completed event with a closed ledger and exactly zero heat. The one-word prediction is diagnostic on both versions. |

For the preceding controls run `tube_drain.py`, `tube_outlets.py`, `binding_response.py --curvature`, `binding_contrast.py --directions`, `gard_catalysis.py` and `gard_cache.py` from the same `checks/` directory. The respective exits were 1, 1, 1, 0, 1 and 0. The [rational matrix check](#compare-with-individually-nearest-entries) uses the curvature JSON and exits 0.

<a id="d606-field"></a>

### D605 field returns on published D606

Use the [CPU environment](#environment) with [D606](https://github.com/Eidosoma/Cells/tree/1e8646121953a2eb1f7d1b7c62b48598cec0b284) and the [revised field readers and fixtures](https://github.com/Eidosoma/Cells/tree/79d01c741655f5ebee4fbbc726e90187d5a5c3d5/lean/checks). Keep each reader with its data. Run the [eight field commands](#replaying-the-d596-checks) with these revisions, followed by the three default checks below. All eleven current comparisons exit 0.

```bash
"$cells_python" -B checks/continuum_field_exchange.py
"$cells_python" -B checks/overlapping_field_exchange.py
"$cells_python" -B checks/buffered_field_mixing.py
```

[Results](../PROGRESS.md#d606-field) · In the default and moving tests, `matched` counts correct endpoints and required rollbacks. For the two eight-port checks use `exact_matches`. In these reports `rounded_matches` counts agreement with the previous sorted one-word sum. The explicit `--fp64-boundary` option tests the previous single-port arithmetic and exits 1 on D606. In the buffered controls the expected stock follows directly from the supplied positive amounts. For an earlier verdict use the linked reader at its original revision.

<a id="d606-binding"></a>

### D605 binding on published D606

Use the [D606 binding readers](https://github.com/Eidosoma/Cells/tree/1e8646121953a2eb1f7d1b7c62b48598cec0b284/lean/checks) and that same engine. Follow the [D602 sequence](#d602-binding) with two new output directories. The free and equal-drive commands now exit 0. Run the residual and scalar correction commands on the new reports. Repeat the [D600 controls](#binding-free-pool) including the stored matrix and direction tests. Of the 24 distinct commands, only `binding_response.py --curvature` exits 1. Its JSON is input to the resolution check. [Results](../PROGRESS.md#d606-binding)

<a id="d602-binding"></a>

### D602 binding and lag

Use [D602](https://github.com/Eidosoma/Cells/tree/8071067f5faf2246cec7756137bc9e4458604e80) with the [CPU environment](#environment) and the current readers. Set `out` to a new run directory. The free and equal-drive commands return 1 on this engine. Keep their JSON for the two controls.

```bash
mkdir "${out:?choose a new output directory}"
"$cells_python" -B checks/binding_free_pool.py > "$out/free.json" || test "$?" -eq 1
"$cells_python" -B checks/binding_free_pool.py --mixtures > "$out/mixtures.json"
"$cells_python" -B checks/binding_voxel_lag.py --equal > "$out/equal.json" || test "$?" -eq 1
"$cells_python" -SB checks/binding_residual.py "$out/free.json" "$out/mixtures.json"
"$cells_python" -B checks/binding_refinement.py "$out/free.json" "$out/mixtures.json" "$out/equal.json"
```

For the remaining comparisons repeat the [D600 commands](#binding-free-pool) with the D602 engine and a separate new output directory. The opposite-drive lag commands now exit 0. The stored-matrix curvature test still exits 1. See [results by observable](../PROGRESS.md#d602-binding).

**Single-residual test.** The standard-library reader checks both free concentrations for each ligand against a [certificate](EXAMPLES.md#binding-residual). Its exit status tests whether the two methods agree on the classifications. A confirmed miss counts as agreement.

**Correction control.** The candidate takes the supplied empty concentration, binder total, individual totals and log weights. Accumulate the signed excess with `_exact_sum_axis0`. For each Newton proposal outside (0, B], halve the trial. After 16 iterations, require both free readings to meet 10⁻¹³ relative error against the final residual enclosure. The input reports supply neither a target concentration nor a fitted rate to this update.

For the [equal-drive layouts](#binding-equal-drive), evaluate `lag_first_order` at the refined logs. Check the signed pX lag of **each** component and each rate to 2⁻⁴⁵ relative error, exact zero at rest, and the decision from the maximum magnitude. Bound ln 10 by checking exponentials at both endpoints. Separately compare the decisions implied by the original free logs to the saved voxel decisions. The [voxel replay](../PROGRESS.md#d602-binding) remains the end-to-end test.

<a id="binding-free-pool"></a>

### Replaying the D600 binding checks

Use the [CPU environment](#environment), engine [D600](https://github.com/Eidosoma/Cells/tree/747b7e3832dc03a47a08859cd6e25f32776fa56d) and [these readers](https://github.com/Eidosoma/Cells/tree/6cdca42204907b1b25bb4d5b4ae3fe8e0d11293d/lean/checks). Capture the JSON even on exit 1. Each report contains its inputs and individual verdicts. A failed comparison preserves its output for inspection.

```bash
"$cells_python" -B checks/binding_free_pool.py
"$cells_python" -B checks/binding_free_pool.py --mixtures
"$cells_python" -B checks/binding_common_mode.py
"$cells_python" -B checks/binding_inverse.py
"$cells_python" -B checks/binding_inverse.py --lag
"$cells_python" -B checks/binding_voxel_lag.py
"$cells_python" -B checks/binding_voxel_lag.py --equal
```

**Free concentrations.** Use `free_ligands` and `speciation` at the stored binary64 totals. The [reader](../checks/binding_free_pool.py) builds rational bounds for the association coefficients at the supplied log weights. For strong binding use the quadratic bounds when sufficiently narrow. Otherwise use the returned empty binder to get a bracket and apply one [secant refinement](EXAMPLES.md#binding-free-pool). Both endpoint signs must hold independently. The optional bisection count was zero throughout. The reader rejects unresolved intervals.

A passing case requires relative error at most 10⁻¹³ for every free species, both for the exponential of the accepted log and for the free concentration returned by speciation. The separate inventory diagnostic recomputes each total from those logs and divides the error by the input total. On D600 the free-species command exits 1. For `--mixtures`, convert the [separate affinity estimates](../checks/data/competitive_binding.json) from M⁻¹ to mM⁻¹ by dividing by 1000 before taking logs. Require the numerical free-species check and compare only the within-study ordering of the two bound-to-free ratios with NMR.

**Common response of two release forms.** The [inverse reader](../checks/binding_common_mode.py) prescribes five free-log pairs at 1 pL and 1 mM binder. It sums the ligand entries of `free_log_sensitivity_block` as exact binary rationals. Compare S with the independent positive-term formula at 2⁻⁴⁵ relative tolerance. Test 4/S only for (−40, −41) and (−40, −40) with the [propagated bound](EXAMPLES.md#binding-common-mode). The earlier [inverse and lag protocol](#d597-binding) uses **binding** forms instead. On D600 the inverse entry command exits 0 and both lag commands exit 1.

**Single buffered voxel.** In a 1 pL voxel use ligand totals of 0.5 fmol each, binder total 1 fmol and rates (t, −t, 0) in fmol/s. At log weight 0 take t = 2⁻⁹, and at 80 take t = 2⁻¹²⁶. Compare the maximum absolute natural-log lag divided by ln 10 with the independent equilibrium gain times |t|/ln 10. Require relative error at most 2⁻⁴⁵, exact zero at rest and the correct decision at 0.001 pX. Test 0, t and 2t separately, then both orders of (0, t) and (t, −2t) on the same state. Each pair uses the larger absolute rate. This invokes the voxel check directly without a time integration.

<a id="binding-equal-drive"></a>

**Equal drives.** Add `--equal` to the voxel command for rates (t, t, 0). Use t = 2⁻⁸ at log weight 0 and 2⁻¹²⁴ at 80. The same single and paired multipliers now bracket the budget using the [equal-drive gain](EXAMPLES.md#binding-equal-drive). The single-rate control supplies the reference free logs directly to `lag_first_order` and checks both components. Its result appears under `prescribed_logs` and does not replace a failed voxel reading. On D600 both voxel commands exit 1.

**Earlier controls.** Keep the raw curvature and release reports for the three readers that take a file argument. Set `out` to a new directory path before starting. The curvature command exits 1 on D600 because it requires a strictly positive response in every prescribed direction, including after matrix storage. Run its reader on that saved report.

```bash
: "${out:?Set out to a new run directory}"
mkdir "$out"
"$cells_python" -B checks/binding_response.py
"$cells_python" -B checks/binding_response.py --curvature > "$out/curvature.json"
"$cells_python" -IB checks/binding_resolution.py "$out/curvature.json"
"$cells_python" -B checks/binding_contrast.py
"$cells_python" -B checks/binding_contrast.py --directions
"$cells_python" -B checks/binding_ladder.py
"$cells_python" -B checks/binding_guard.py
"$cells_python" -B checks/binding_feasibility.py
"$cells_python" -B checks/binding_feasibility.py --orders
"$cells_python" -B checks/binding_margin.py
"$cells_python" -B checks/binding_reference.py
"$cells_python" -B checks/binding_reference.py --rays > "$out/rays.json"
"$cells_python" -IB checks/binding_projection.py "$out/rays.json"
"$cells_python" -B checks/binding_reference.py --joint > "$out/joint.json"
"$cells_python" -IB checks/binding_budget.py "$out/joint.json"
```

Compare the [new readings](../PROGRESS.md#binding-recheck) with the original [D591 tests](#replaying-the-d591-checks) and [D589 tests](#replaying-the-d589-checks). The direction reader uses form fractions before dense storage. Its positive results leave the dense discrepancy visible.

### Replaying the D597 checks

Use the [mixed derivative reader](https://github.com/Eidosoma/Cells/blob/7db49297e7dca9a1915f959865dfcd4acd0ea8c1/lean/checks/flux_curvature.py#L225) with the [CPU environment](#environment). Run the same reader first against [D596](https://github.com/Eidosoma/Cells/tree/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a) and then against [D597](https://github.com/Eidosoma/Cells/tree/0e0912284c8d66ecde5ae1b2961ffb2688779d7d), selecting each engine with `PYTHONPATH`.

```bash
"$cells_python" -B checks/flux_curvature.py --mixed
```

The input triples are (forward log F, reverse log R, scale s in fmol/s). Use zero bias and hold s fixed while differentiating the entry-based rate. Test (0, 0, 1) and both log orders of (x, 0, 3) for x = 1 and its immediate binary64 neighbors, (2, 1, 3), (350, 0, 1) and (354, −355, 1). All tested derivatives fit in binary64.

The reader compares each entry of the log Hessians of J and J² with an 80-digit decimal calculation rounded to binary64. Allow relative error 2 × 10⁻¹³ on nonzero entries. For the two zero entries of J, allow absolute error 2 × 10⁻¹² fmol/s when |F − R| < 1 and require exact zeros elsewhere. The four modes use forward or reverse differentiation at each level. Expect [5/13 cases on D596 and 13/13 on D597](../PROGRESS.md#d597-mixed), exits 1 and 0 respectively.

On D597 also run all [nine earlier commands](#d589-derivatives) with the unchanged readers from [D596](https://github.com/Eidosoma/Cells/tree/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/lean/checks). All nine exit 0. The new rate reader gives byte-identical output for the default and `--resolution` commands on D597. The reverse common-shift sums remain diagnostic.

<a id="d597-binding"></a>

**Two ligands competing for one binder.** Use [this reader](https://github.com/Eidosoma/Cells/blob/3a8e33f55da8421ee8953a7153540505342fe185/lean/checks/binding_inverse.py) with [D597](https://github.com/Eidosoma/Cells/tree/0e0912284c8d66ecde5ae1b2961ffb2688779d7d) and the [CPU environment](#environment).

```bash
"$cells_python" -B checks/binding_inverse.py
"$cells_python" -B checks/binding_inverse.py --lag
```

Both commands print JSON and exit 1 on D597. Each tests NumPy and compiled CPU JAX x64 at log weights 0 and 80. The node volume is 1 pL. Binder total is 1 mM and each ligand total is 0.5 mM. Require relative error at most 128 × 2⁻⁵² per entry or lag component and exact zero at rest.

- The [inverse comparison](../PROGRESS.md#d597-binding-inverse) prescribes the log of the nearest free concentration. It uses rational exponential bounds at that binary log and the supplied free base to check the four ligand entries of `free_log_sensitivity_block`. Read `stored_action` and `raw_solve` separately. The latter passes the original Hessian and opposite drive directly to `_spd_solve`. Neither sets the entry verdict.
- The [lag comparison](../PROGRESS.md#d597-binding-lag) passes the native Newton read with margin vertices to `lag_first_order`. Both on-rates are 1/(mM s). Drives are zero and ±(t, −t) mM/s with t = 1 at log weight 0 and 2⁻¹¹⁶ at 80. The [scalar reference](EXAMPLES.md#binding-lag) uses J = xb in mM/s. The `prescribed_log` and `changed_rows` controls each change one input. Only `native` counts. The host reconstruction in `resolution` uses the returned concentrations to illustrate loss of the free pools. It does not inspect a compiled intermediate.

### Replaying the D596 checks

Use the [published D596 checkout](https://github.com/Eidosoma/Cells/tree/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a) for both the engine and the [field reader](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/lean/checks/field_depletion.py). Set the [CPU environment](#environment) and run each command separately. The two eight-port commands exit 1 because their acceptance tests include exact stock recovery.

```bash
"$cells_python" -B checks/field_depletion.py
"$cells_python" -B checks/field_depletion.py --debits
"$cells_python" -B checks/field_depletion.py --pairing
"$cells_python" -B checks/field_depletion.py --trajectory 1
"$cells_python" -B checks/field_depletion.py --trajectory 2
"$cells_python" -B checks/field_depletion.py --trajectory 4
"$cells_python" -B checks/field_depletion.py --compensated
"$cells_python" -B checks/field_depletion.py --split
```

For [the D596 results](../PROGRESS.md#d596-field), compare `rounded_matches` with `exact_matches` in the two eight-port reports. For the [moving contacts](#d586-field-replay), compare `matches_zero_buffer` with the sum of the final port amounts in `exact_sum_fmol`. A refusal can match the rounded calculation if the kernel restores its inputs. The last two commands exercise the [two-word arithmetic](#d591-split-returns) separately.

### Replaying the D591 checks

Use the [D591 engine](https://github.com/Eidosoma/Cells/tree/ade52d638607669530408355dfb4a07a3f0d5420) with the [CPU environment](#environment). Run the commands separately.

```bash
"$cells_python" -B checks/binding_ladder.py
"$cells_python" -B checks/binding_trial.py
"$cells_python" -B checks/binding_guard.py
"$cells_python" -B checks/binding_contrast.py
"$cells_python" -B checks/binding_contrast.py --directions
"$cells_python" -B checks/field_depletion.py --split
```

- **Ladder.** [This reader](https://github.com/Eidosoma/Cells/blob/9d2eade3ad49c0be90ef7d88f8a71af1370b64aa/lean/checks/binding_ladder.py) sets log weights at 1 mM to 0 for the base, −8 for counts 1 through 63 and 6.5 for count 64. The root must be valid and match within 10⁻¹¹ relative error, or 10⁻⁹ after tissue reconstruction. Exit 1 on D591 reproduces [the middle refusal](../PROGRESS.md#d591-binding-ladder). The rational signs and bounds use the mathematical objective. The negative trial tests the comparison in the uphill direction.
- **Trial.** [This reader](https://github.com/Eidosoma/Cells/blob/303108cd18ea98bf387d22dc0ab8a9e5b5a21aec/lean/checks/binding_trial.py) uses the feasible neighbor in each signed triple at iteration counts 0, 1, 8, 16, 24, 32, 40 and 48. Read `finite`, `engine_valid` and `eligible` separately. Only eligible vectors undergo the reference solve, with q = 0.49, ρ = 10⁻¹³ mM, ε = 2⁻⁵¹ and η = ⅛. It encloses transformed matrix entries before rounding, checks adjacent values and bounds the signed solve defect by rational arithmetic. A separate 100-digit evaluation compares the tenth trial with the opposite step. Exit 0 verifies these checks and the [five reference starts](../PROGRESS.md#d591-binding-trial). It gives no success verdict for a production solve.
- **Stored endpoints.** The [guard reader](https://github.com/Eidosoma/Cells/blob/3c1525d8d1ed94488b6385a2483c9909f1e4bdc4/lean/checks/binding_guard.py) selects among ten trials outside the engine. It stops on the first residual within 10⁻¹³ of the scale and checks the free root within 10⁻¹¹ relative error. The perturbations are ±2⁻ᵏ for k = 12…42 added to the log of each rounded reference root. The separate scalar witness came from exploring ±j × 2⁻³⁷ for j = 1…128 around those three roots. Replay uses its exact hexadecimal value. Exit 0 verifies [the certificates and guarded paths](../PROGRESS.md#d591-binding-guard). It does not change the ladder verdict.
- **Mixed entry.** The [contrast reader](https://github.com/Eidosoma/Cells/blob/b153a1939f1aefa02e0edc894afb14e13dcb549b/lean/checks/binding_contrast.py) tests Y,Z and Z,Y on the original (7,9,11) input and two adjacent log inputs. It requires both Hessians and the differentiated residual to agree with the rounded reference within 2⁻⁴⁵ times its magnitude. The interval relative to the unrounded target is separate. The two controls feed the same counts and externally shifted scores to the form and moment helpers at zero log activity. Exit 1 on D591 reproduces [the entry failure](../PROGRESS.md#d591-binding-contrast). The separate `binding_response.py --curvature` verdict uses the strict sign of each directional response.

<a id="d591-binding-anchor"></a>

**Projected response.** The [direction reader](https://github.com/Eidosoma/Cells/blob/27b26b0aec1513b4db1a3c1e822df9dc818a0b72/lean/checks/binding_contrast.py#L153) repeats all seven inputs from `binding_response.py --curvature`. It clears the denominators in the direction, projects the form counts, then divides the response by the square of the multiplier. It uses the engine's form fractions and reads a scalar variance in NumPy and compiled JAX. JAX also differentiates the scalar balance along the same direction. For this control, require positivity and relative error at most 2⁻⁴⁵ against independent bounds. Expect [exit 0](../PROGRESS.md#d591-binding-anchor). The original strict sign test on the stored matrices still exits 1.

<a id="d591-split-returns"></a>

**Port return.** The [subtraction reader](https://github.com/Eidosoma/Cells/blob/27b26b0aec1513b4db1a3c1e822df9dc818a0b72/lean/checks/field_depletion.py#L748) calls the existing TwoSum and pair addition functions on 22 distinct sets of endpoint shares for one voxel. It checks every withdrawal-first prefix against an integer sum and repeats the experiment with the low parts discarded and with credits first. NumPy and compiled CPU JAX run the same data, with JAX inputs passed as arguments and then captured at compilation. Expect [exit 0](../PROGRESS.md#d591-split-returns). The negative control must expose a lost return. Credit-first losses above the budget are reported without requiring a specific failure. No field scatter or time integration runs here.

### Replaying the D589 checks

Use the [D589 engine](https://github.com/Eidosoma/Cells/tree/5be84c2a9b3f6055d79599f62f6f25fb72609867) and the readers pinned on the claim pages. Run each command separately.

<a id="d589-derivatives"></a>

#### Potential and reaction derivatives

```bash
"$cells_python" -B checks/divided_potential.py
"$cells_python" -B checks/divided_potential.py --curvature
"$cells_python" -B checks/divided_potential.py --increment
"$cells_python" -B checks/divided_potential.py --splice
"$cells_python" -B checks/divided_potential.py --directions
"$cells_python" -B checks/flux_curvature.py
"$cells_python" -B checks/flux_curvature.py --resolution
"$cells_python" -B checks/ideal_reaction_limits.py flux
"$cells_python" -B checks/ideal_reaction_limits.py columns
```

Expect exit 0 from all nine. The [comparison with D588](../PROGRESS.md#d589-derivatives) separates the joint derivative tests from the 208 [directional bounds](#d588-directions). For `--resolution`, all six rows have `within_one_tick`, `reverse_matches_sum` and `reverse_nearest` true. None meets the [reverse tolerance](#d588-resolution). The default rate score uses the Hessians and forward derivatives.

<a id="d589-pairing"></a>

#### Returning eight shares to one voxel

```bash
"$cells_python" -B checks/field_depletion.py --pairing
"$cells_python" -B checks/field_depletion.py --debits
"$cells_python" -B checks/field_depletion.py --compensated
"$cells_python" -B checks/field_depletion.py
```

On [D589](../PROGRESS.md#d589-pairing) expect exits 1, 1, 0 and 1. The first two commands require both sequential agreement and exact recovery. The third tests a separate two-word primitive. The last checks the sequential rule for two and four ports.

`--pairing` runs three eight-port inputs in one declaration order on two backends, two storage modes and two chemistries. It also gives integer controls for these and the [five earlier inputs](#d588-debits). In `references`, `remaining_prefix_ticks` tracks the sequential calculation. `balanced_ticks` pairs neighboring debits in sorted order and repeats on adjacent subtotals. `exact_pairs_ticks` lists a different set of binary additions with exact subtotals, or null if the net debit cannot fit. Each pair uses decimal strings to preserve all tick counts. The two `signed_controls` exercise the same grouping rule on the mixed case from `--compensated` and on one tick alongside two opposite large terms. Only `stored_ticks` in the 24 rows comes from reading back the voxel.

<a id="d589-weighted-release"></a>

#### One binder with competing release forms

Use the [binding reader](https://github.com/Eidosoma/Cells/blob/5cf09cec69df43a3e78a5e9c40d771565c95162a/lean/checks/binding_reference.py) and its sibling checks. Set `joint` to a fresh file path. The third command writes the unit-release rows for the fourth. All four commands should exit 1 on D589.

```bash
"$cells_python" -B checks/binding_reference.py --rays
"$cells_python" -B checks/binding_reference.py
(set -C && "$cells_python" -B checks/binding_reference.py --joint > "${joint:?set an unused output path}")
"$cells_python" -B checks/binding_budget.py "$joint"
```

The [unequal-count test](../PROGRESS.md#d589-weighted-release) compares seven exact vertices per binder with the host enumeration. The limiting direction is proportional to the three reciprocal counts. Reduce it to primitive integers and divide by their sum to obtain the normalized direction. Only `native` scores production. `integer_control` rescales the directions and tests signs and balances separately.

Read `margin_ok` for the strict sign and `native.valid` for the solver decision. This check evaluates the returned log concentrations as binary64 concentrations in mM. On a positive return, the [fractional bounds](EXAMPLES.md#weighted-release) must certify every component at relative tolerance 10⁻¹¹. The `real_valued_pass` field requires a return for every positive mathematical root. The `passed` field requires refusal when `below_binary64` proves a component rounds to zero. Both fields require the correct strict margin.

<a id="binding-products"></a>

#### Check the projected balance on saved trials

Set `rays` to a fresh path. The second command uses only the standard library and reads the first command’s JSON, even when the first command exits 1.

```bash
(set -C && "$cells_python" -B checks/binding_reference.py --rays > "${rays:?set an unused output path}")
python3 -IB checks/binding_projection.py "$rays"
```

The [diagnostic](https://github.com/Eidosoma/Cells/blob/b73412ada16c8de2a90bb0a997ad7575c2a68bde/lean/checks/binding_projection.py) selects the 257 and 271 higher neighbors on both backends. It reconstructs the base and form concentrations as exact rational numbers from the saved free concentrations. It then evaluates the [two inequalities](EXAMPLES.md#binding-projection) using independently rounded directions and products. Exit 1 means at least one trial meets both hypotheses and therefore misses the accuracy bound. Exit 0 means no contradiction was established. On D589 all four trials were refused. Neither a refusal nor a return outside these hypotheses certifies an accurate solution.

<a id="binding-curvature"></a>

#### Positive response along a joint change

With the [D589 response reader](https://github.com/Eidosoma/Cells/blob/fba08bd82c600d98e76e3a263b0b1d370fe30e0e/lean/checks/binding_response.py), run the standard cases and the fixed directions separately.

```bash
"$cells_python" -B checks/binding_response.py
"$cells_python" -B checks/binding_response.py --curvature
```

[D589](../PROGRESS.md#d589-binding-curvature) gives exits 0 and 1. The second command requires every `quadratic_mM` to be strictly positive. This field is the exact rational value of vᵀHv from the stored entries. The reference uses 80-digit arithmetic and computes the probability outside the two selected forms directly. The derivative column comes from JAX forward differentiation of the conservation residual.

`entries_within_tolerance` uses the original 128 machine epsilons times the uncentered term scale per entry. `separate_form_excess` reports the last two probabilities’ sum minus one from a separate form call on each Hessian backend. Neither diagnostic enters the strict sign decision.

<a id="binding-resolution"></a>

#### Compare with individually nearest entries

Set `curvature` to an unused path. Run the commands separately. The first writes JSON even on the expected D589 exit 1.

```bash
(set -C && "$cells_python" -B checks/binding_response.py --curvature > "${curvature:?set an unused output path}")
python3 -IB checks/binding_resolution.py "$curvature"
```

The [reader](https://github.com/Eidosoma/Cells/blob/67c58ddeffbc39f01d8d32da3ffc7ae882f991ff/lean/checks/binding_resolution.py) uses the [Mathlib bound on exp(1)](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L25-L30) to enclose each entry between adjacent rounding midpoints. It checks the five two-ligand pairs with 1 mM binder on all three paths. Compare `nearest_sum_mM` with each stored `exact_sum_mM`. When `resolution_limited` is true, the [spacing bound](EXAMPLES.md#binding-resolution) excludes relative errors below 100% for the exact sum. Exit 0 means the diagnostic completed. The original sign test retains its own verdict.

<a id="binding-pivot"></a>

#### Compare the three coordinate choices

Reuse the saved `--curvature` JSON above, including when its sign check exits 1. Run from `lean/` with the [reader](https://github.com/Eidosoma/Cells/blob/8f742ff59a807ead359c0e3733928a37f1cc69eb/lean/checks/binding_pivot.py) beside `binding_resolution.py`.

```bash
python3 -B checks/binding_pivot.py "$curvature"
```

`stored` reports symmetry and determinants calculated from the three original matrices. `reference_before_rounding` uses the same fixed input with 1 mM binder, unit base weight and mutually exclusive releases of 7, 9 or 11 copies. To bound exp(u), the reader uses the degree 39 and 40 alternating sums at u/64, rounds outward and raises the bounds to the 64th power. It changes the reference coordinates using integer entries, then checks that both bounds select the same nearest binary64 value.

Compare `positive_definite_of_729` with `symmetric_interval_certified`. The first counts discrete combinations. The second checks the [sufficient inequalities](EXAMPLES.md#binding-pivot) on the whole interval between neighbors, preserving symmetry. Column and diagonal numbers start at 1. Exit 0 means the diagnostic completed. It leaves the [original sign verdict](../PROGRESS.md#d589-binding-pivot) unchanged.

<a id="binding-scale"></a>

#### Bound the error in every direction

Use the same `curvature` file as above. The [reader](https://github.com/Eidosoma/Cells/blob/b6b6d4cd49c99b3bd6873b3cb43cd4b360684195/lean/checks/binding_scale.py) imports both earlier readers from the same directory.

```bash
python3 -B checks/binding_scale.py "$curvature"
```

`stored` gives the exact response along (99, 77, 63) for each stored matrix and a lower bound on its relative error. `reference_mM` encloses that direction using the base fraction. To tighten the bounds the reader evaluates exp(u/2) and squares the interval. It checks that the result for the common direction lies inside the enclosure from individual entries.

`before_rounding` checks the [release and free shares](EXAMPLES.md#binding-scale), then bounds the squared entry errors in diagonal units with ε = 2⁻⁵¹. The three values of γ are sufficient choices for this input. The field `relative_error_upper` gives 3ε/γ. A bound ≥ 1 leaves the sign unresolved. Exit 0 confirms the [reference bounds](../PROGRESS.md#d589-binding-scale) and leaves the engine verdict unchanged.

<a id="binding-demand"></a>

#### Bound the response at five positive equilibria

Reuse the saved `--rays` output from [the projected balance check](#binding-products) or set `rays` to an unused file and run both commands. Use the [reader and sibling checks](https://github.com/Eidosoma/Cells/blob/a79752a37f44eb2d47f91e32b84916289651fb1c/lean/checks/binding_demand.py) from `lean/`. On D589 the first command exits 1 and the second exits 0.

```bash
(set -C && "$cells_python" -B checks/binding_reference.py --rays > "${rays:?set an unused output path}")
python3 -B checks/binding_demand.py "$rays"
```

For each count triple the reader checks the totals, directions and exact margins on NumPy and compiled CPU JAX at the first binary64 value above the boundary. With unit weights and T = 1 mM, write concentrations as numbers in mM. The base concentration b satisfies `b = x_i^(k_i) * (x_i − t_i) / k_i` for each ligand and b + Σᵢ xᵢ/kᵢ = r. Decimal arithmetic proposes endpoints. Exact fractions check both polynomial inequalities per coordinate and bracket the spare inventory r. Each polynomial increases for xᵢ > 0, so the brackets enclose the equilibrium.

Read `free_mM` as rational endpoint pairs. The reader bounds the response directly in [the chosen basis](EXAMPLES.md#binding-demand) and checks that both ends of each entry interval round to the same value. `fraction_of_allowance_upper` bounds the share of the error allowance used anywhere between the two neighbors of that value. It must be at most one. `positive_definite_of_729` counts the symmetric grid separately. [These checks](../PROGRESS.md#d589-binding-demand) do not read any returned solver concentrations.

<a id="binding-margin"></a>

#### Value of the normalized binding margin

Run the [margin reader](https://github.com/Eidosoma/Cells/blob/dc3bd8ecb6ed8d066c12a6ecd6daed8697bfe7bc/lean/checks/binding_margin.py) with its sibling checks against [D589](https://github.com/Eidosoma/Cells/tree/5be84c2a9b3f6055d79599f62f6f25fb72609867).

```bash
"$cells_python" -B checks/binding_margin.py
```

The reader uses the five count triples from `binding_reference.py --rays`. Its eight inputs per triple cover one, two or three active ligands, an exact tie, negative and zero margins and binder totals of 0.5 and 2 mM alongside 1 mM. It solves the [inventory equation](EXAMPLES.md#binding-margin) by sorting the targets and cross-checks the minimum and a minimizing direction against rational plane intersections. NumPy and compiled CPU JAX each receive the network’s own directions.

The [C4 bound](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_rapid_binding_kernel.py#L175-L179) applies in mM. The positive decision must also agree when the exact magnitude exceeds that bound. `positive_matches` reports every decision, including zero. `nearest` records rounding separately. `late_scaling_control_mM` lists every possible result of the deliberately reversed order, including ties. Only `observed_mM` comes from the engine. Expect [exit 0 on D589](../PROGRESS.md#d589-binding-margin).

### Replaying the D588 checks

Use [D588](https://github.com/Eidosoma/Cells/tree/2eeba261f99186a700566d57694b5276d7f62651) for the engine and test fixtures and the readers linked from the [rate](../claims/ideal-flux-curvature.md#numerical-comparison), [potential](../claims/divided-potential.md#numerical-comparison) and [overlap](../claims/overlapping-field-exchange.md#numerical-comparison) claims for the D588 comparisons. Include the engine root on `PYTHONPATH` alongside `src`. Run each command separately.

<a id="d588-resolution"></a>

#### Recovering a derivative from two partials

```bash
"$cells_python" -B checks/flux_curvature.py
"$cells_python" -B checks/flux_curvature.py --resolution
```

The default command checks the Hessians and forward shifts. On [D588](../PROGRESS.md#d588-resolution) expect 16/24 and 3/9 respectively, exit 1. Reverse sums are diagnostic.

`--resolution` takes six of the nine shifts, computes the two log partials in a separate compilation and compares their integer sum in [local spacings](EXAMPLES.md#common-shift-resolution) with the reverse derivative of one common offset. For each pair the driver checks the closest multiple against an 80-digit reference. On D588 expect all six rows to have `within_one_tick` and `reverse_matches_sum` true, four with `reverse_nearest` true and none with `reverse_close` true. The relative tolerance is 2 × 10⁻¹³ with no absolute slack. Exit 0 requires valid reference checks, partials on the expected grids and finite reverse sums. Read the error and agreement fields separately.

<a id="d588-directions"></a>

#### Bounding every direction of a Hessian

```bash
"$cells_python" -B checks/divided_potential.py --directions
```

The [52 inputs](#d587-joint) give 208 matrices from four combinations of forward and reverse differentiation. For each one take A = −n²(H + Hᵀ)/(2RT). The [moment matrix](EXAMPLES.md#joint-curvature) G has diagonal entries 1 and ⅓ and off-diagonal ½. Let lo and hi be the smaller and larger of 1 and (n/(n+d))², widened outward by 10⁻¹² each. Both A − lo G and hi G − A must have nonnegative diagonals and determinant. We also require A to be positive definite. Signs and determinants use exact fractions of the binary64 inputs and outputs. A missing cross term can preserve the sign while breaking the bounds. An oversized one can reverse it. The reader checks both planted errors.

On D588 expect [192/208 matrices](../PROGRESS.md#d588-curvature) and exit 1. The four entries under `hessian_hex` are nn, nd, dn and dd in pJ/fmol³. The separate `--splice` command checks the entries against endpoint derivatives.

<a id="d588-debits"></a>

#### Eight shares, two distinct checks

```bash
"$cells_python" -B checks/field_depletion.py --debits
"$cells_python" -B checks/field_depletion.py --compensated
```

- `--debits` runs four live return kernels on one voxel, with no binder change and zero baseline in increment mode. It compares the stored amount both to the rounded zero-buffer rule and to the [integer endpoint sum](EXAMPLES.md#one-word-return). Both checks are required for exit 0. On D588 expect [56/80 rounded and 26/80 exact](../PROGRESS.md#d588-returns), exit 1.
- `--compensated` applies `pair_add` directly to the initial stock and one signed change per port. It enumerates distinct posting orders and checks both words after every addition, including a mixed uptake and secretion case. It expects full recovery when inputs are exact and a specific loss when four one-tick endpoints vanish on forming the debits. On D588 expect 4,889/4,889 predictions on each backend and exit 0. [The earlier control](#d587-returns) supplies staged and final shares separately.

### Replaying the D587 checks

Use the [D587 engine](https://github.com/Eidosoma/Cells/tree/ce90af69134c9de80bc114d75465702b1187961b) and its test fixtures with the later readers linked below. Run each command separately. The first reproduces a failure and exits 1. The other three exit 0.

<a id="d587-joint"></a>

#### Joint derivatives at zero and near one eighth

```bash
"$cells_python" -B checks/divided_potential.py --splice
```

The [joint reader](https://github.com/Eidosoma/Cells/blob/7f1be4337f5706e8fcf4c9c38a6b305d1bd56e7a/lean/checks/divided_potential.py) uses n = 2⁻²⁰⁰, 0.7, 1 and 2²⁰⁰ fmol. For each n test zero, both signs of n/16 and n/8, the two immediate neighbors of each signed n/8 and shifts of ±n 2⁻³⁶ about each boundary. Volume is 1 pL, standard potential zero and temperature 310 K. Forward and reverse mode give the two slopes. All four nested transform combinations give the four Hessian entries. Compare with a 120-digit endpoint calculation and the analytic limits at zero, using relative tolerances 10⁻¹³ and 10⁻¹² respectively for first and second derivatives and zero absolute tolerance.

Read the [D587 results](../PROGRESS.md#d587-splice) alongside `intervals`. For separated inputs all slopes must fall and all Hessian entries rise as d increases. Adjacent inputs only report signed spacings. The polynomial control uses independent direct powers and host Horner evaluation on |d/n| ≤ ⅛.

<a id="d587-returns"></a>

#### Many shares in one two-word stock

```bash
"$cells_python" -B checks/field_depletion.py --recovery
```

The [return reader](https://github.com/Eidosoma/Cells/blob/7f1be4337f5706e8fcf4c9c38a6b305d1bd56e7a/lean/checks/field_depletion.py) runs `compensated_sum.pair_add` on CPU with NumPy and compiled JAX. It checks high and low words after every posting, ignoring the sign of zero. Look for `predicted_one_tick_losses` in the paired crossing case. The [expected loss](../PROGRESS.md#d587-recovery) is part of the test. Use the [D586 commands](#d586-field-replay) to exercise the production field return.

<a id="d587-bath"></a>

#### Neutral transport and two-sided measurements

```bash
"$cells_python" -B checks/neutral_permeation.py --caffeine
"$cells_python" -B checks/neutral_permeation.py
```

Keep the [driver](https://github.com/Eidosoma/Cells/blob/96e9ef881d001d062072ef7b492176d54548f07a/lean/checks/neutral_permeation.py) beside its [data directory](https://github.com/Eidosoma/Cells/blob/96e9ef881d001d062072ef7b492176d54548f07a/lean/checks/data/caffeine_transfer.json). The first command checks the initial gradient with the receiver inside. It also reverses the gradient and sets it to zero. The separate volume calculation uses exact fractions of the recorded decimals and checks both a consistent synthetic record and a one-point perturbation. The second command runs the component and resolved pump tissue controls. [Results and limitations](../PROGRESS.md#d587-caffeine)

### Replaying the D586 checks

Use [D586](https://github.com/Eidosoma/Cells/tree/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) for `src`, the repository root and the species-exchange fixture. The signed-increment and trajectory readers were added later. Run the commands separately. A comparison that reproduces an unresolved discrepancy exits 1 after printing JSON.

<a id="d586-field-replay"></a>

#### Positive slots and the grid return

Use the [field reader](https://github.com/Eidosoma/Cells/blob/c7ffebf257c617a26d3bef786fc75acf0eae1c3c/lean/checks/field_depletion.py). The default runs the four kernels in two orders and on two CPU backends. The other commands use actual moving contacts. Run all three sizes to compare a single port with partitioned overlap.

```bash
"$cells_python" -B checks/field_depletion.py
"$cells_python" -B checks/field_depletion.py --trajectory 1
"$cells_python" -B checks/field_depletion.py --trajectory 2
"$cells_python" -B checks/field_depletion.py --trajectory 4
```

[D586 results](../PROGRESS.md#d586-field-returns) in command order are 64/80, 3/3, 1/3 and 0/3, with exit codes 1, 0, 1 and 1. A match compares the decision and returned stock to a sorted sum of debit words starting at zero. Refusals must restore the kernel input. Inspect `exact_sum_fmol` separately. An accepted amount can match the rounded reference while missing the physical endpoint. The earlier [prescribed controls](#finite-fields-and-moving-contacts) remain available.

There are two 4 s intervals with step size 2⁻⁸ s, nearest-voxel sampling, zero diffusion and initial 1 pL cell volumes. Gates stay closed while the contacts move. At 4 s all sample the same 1 pL, 1 mM voxel. Each receiver also communicates with a fixed bath. Both availabilities rise from 1/128 to 1 over 128 steps. Each cell starts at 2⁻⁸ mM. The maximum dimensionless step size is `rate_dt` = permeability × area × step / cell volume.

The ordinary control uses 1/64 and a 2⁻¹⁰ mM bath. Single and paired stress runs use 0.105 and 0.068 respectively at 2⁻⁵⁴ and 2⁻⁶⁴ mM. Both four-port stress runs use 2⁻⁶⁴ mM, first with (0.05, 0.05, 0.048, 0.0475) and then four equal 0.048 rates. These are selected numerical probes. The independent [affine reference](EXAMPLES.md#field-debit-spacing) supplies `reference_port_fmol`. The scored debit uses the actual endpoint from the final transport step.

<a id="d586-increment-replay"></a>

#### Varying the change of amount

Use the [signed-increment reader](https://github.com/Eidosoma/Cells/blob/94f84a5101b85fef0694a5358982a66945627544/lean/checks/divided_potential.py) for the three commands below.

```bash
"$cells_python" -B checks/divided_potential.py
"$cells_python" -B checks/divided_potential.py --curvature
"$cells_python" -B checks/divided_potential.py --increment
```

The first two repeat the [fixed-increment test](#d583-potential-replay) and exit 0 and 1. The third holds n fixed and exits 1. It samples d = 0, ±0.5 and both signs near |d/n| = 10⁻⁶ and 0.01. The first derivative tolerance is 10⁻¹³ relative, the second 10⁻¹² relative, with no absolute floor. The separate ordering test requires a strictly decreasing slope and strictly increasing curvature in every mode. Even the rounded references are distinct at these spacings. [Results and counts](../PROGRESS.md#d586-increment) · [Equations](EXAMPLES.md#increment-sensitivity)

### Replaying the D585 checks

The [published D585 checkout](https://github.com/Eidosoma/Cells/tree/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8) contains the D584 engine and the same [contact readers](https://github.com/Eidosoma/Cells/tree/c10d14f3c073d74d645d4a816aa35d7515e09803/lean/checks) used for this replay. Use the [environment above](#environment) with assertions enabled. Both contact commands should exit 0.

```bash
"$cells_python" -B checks/periodic_gap.py
"$cells_python" -B checks/periodic_gap.py --restart
```

The [gap check](../PROGRESS.md#d585-gap) keeps the [D583 tolerances](#replaying-the-d583-checks). Look for 66 coefficients followed by four offer rows. At each order the negative offset should give a refusal (`offers_uM` is null) and the positive offset should return two values within 10⁻¹² µM of the offset.

The checkpoint check covers seven cases for each of `double_double`, `auto` and `fp64`. Check exact continuation at fixed precision, preservation on import across an explicit policy change, and an unchanged destination after refusal. To repeat the 538 earlier cases and the 51 two-word bounds, run the [D580 contact commands](#replaying-the-d580-checks) against D585, including the separate assertions for `--series`.

For the [cooperative ring](../PROGRESS.md#d585-ring), run `"$cells_python" -B checks/cooperative_ring.py` on the same checkout. Apply the [D582 checks](#replaying-the-d582-checks) to this JSON. The 17,540 disabled proposals plus twice the 41,630 reversible pairs account for all 100,800 proposals.

<a id="d585-binding-replay"></a>

#### Checking saved free concentrations

Use the D585 engine with [these two readers](https://github.com/Eidosoma/Cells/tree/02b68b7915b70c7a444fd9aede0cdfa576cbbd22/lean/checks). From the reader’s `lean/` directory, set `joint` to a new JSON path in the run directory. Run the lines separately. Each prints JSON and exits 1 on D585. The second command needs only the Python standard library.

```bash
(set -C && "$cells_python" -B checks/binding_reference.py --joint > "${joint:?set an unused output path}")
python3 -I -B checks/binding_budget.py "$joint"
```

The first reader checks the margin, solver verdict and root against bisection. The second requires all 11 inputs on each backend and evaluates [independent inequalities](EXAMPLES.md#binding-trial-check) with exact fractions of the saved binary64 values. It exits 0 only when every feasible row is certified and every infeasible row refused. A wide certificate alone gives `unresolved`. Incomplete or inconsistent input gives exit 2.

On [D585](../PROGRESS.md#d585-binding-budget), expect 14 correct refusals, two certified roots, one contradicted root and five positive-inventory refusals. For the control, use `reference_free_mM` in place of `returned_free_mM` in a separate copy and set `valid` according to whether that field is non-null. This should yield eight certified roots and 14 correct refusals. Keep the original output unchanged.

### Replaying the D583 checks

Use the [D583 engine and fixtures](https://github.com/Eidosoma/Cells/tree/97eba0c05b73d5310ef1cc21900c5250c90bead6) with [these readers](https://github.com/Eidosoma/Cells/tree/9006d5dff7b603703e0309f628012cfec15bcb52/lean/checks). Include the root of the engine checkout on `PYTHONPATH` and keep `validation/core_seams/references/` available. Run each line separately. **All five print JSON and exit 1 on D583.** A traceback or missing input is a different outcome.

```bash
"$cells_python" -B checks/binding_reference.py
"$cells_python" -B checks/binding_reference.py --joint
"$cells_python" -B checks/flux_curvature.py
"$cells_python" -B checks/periodic_gap.py
"$cells_python" -B checks/periodic_gap.py --restart
```

- [Change of binding reference](../PROGRESS.md#d583-binding) compares signed balances to a scalar root and positive H inputs to 80-digit bisection. Direct free roots use 10⁻¹¹ relative tolerance and tissue reads use 10⁻⁹. The line search compares the same trial positions to high-precision changes and checks the tiny log partition separately.
- [Shared release](../PROGRESS.md#d583-joint) uses exact rational directions. For positive room M, bisect C + Σ xᵢ = M with xᵢ = 2C/(√(Hᵢ² + 4C) − Hᵢ) in numerical mM units. The reference checks both balances to 10⁻⁵⁸ relative before rounding. Score the sign, validity and roots separately. The integer directions are a diagnostic.
- [Flux derivatives](../PROGRESS.md#d583-curvature) compare both 4 × 4 Hessians to an 80-digit reference in each API's own coordinates. Every entry must be within 2 × 10⁻¹² absolutely in every mode. Forward common shifts use 2 × 10⁻¹³ relative tolerance with no absolute floor.
- [Periodic gaps](../PROGRESS.md#d583-gap) use a 40 × 40 × 25 µm box, D = 915 µm²/s and dt = 1/80 s. The two 0.5 µm runs use 40/12 and 80/24 nodes, the 0.01 µm run uses 80/24. The relative limit is 10⁻¹⁰ for lag zero at 40/12 and 10⁻¹² elsewhere. At the second offer the predictor repeats both unit withdrawals. Negative offers must be refused and positive ones must agree within 10⁻¹² µM.
- [Contact restarts](../PROGRESS.md#d583-gap) compare effective precision, exact continuation, legacy packets, explicit policy changes and refusal before mutation. The restart fixture uses harmonic cutoff 1 on each axis. The gap fixture uses only the zero mode for the long history.

<a id="d583-potential-replay"></a>

#### Potential and derivatives at a fixed change of amount

Use the same D583 engine with [the later derivative reader](https://github.com/Eidosoma/Cells/blob/9817865dc032c979aa77c5d31b605292b85bee56/lean/checks/divided_potential.py). Run the two commands separately.

```bash
"$cells_python" -B checks/divided_potential.py
"$cells_python" -B checks/divided_potential.py --curvature
```

The first command exits 0 on D583. It computes differences between endpoint free energies and between endpoint chemical potentials using 800-digit arithmetic on the binary64 inputs. At zero increment it uses the limiting expressions. The potential tolerance is 2 × 10⁻¹² pJ/fmol. Both first derivatives must agree to 10⁻¹³ relative error, with no absolute floor.

The second command exits 1 on D583. For each [scored curvature](../PROGRESS.md#d583-divided-potential), compare all four derivatives to −RT/[n(n+d)] with a relative tolerance of 10⁻¹² and no absolute floor. The outer transform comes first in `ff`, `fr`, `rf` and `rr`. The `nonfinite` field names any NaN or infinity. The three cases in `unscored_non_normal_reference` have a subnormal or zero rounded reference. Their first derivatives still count.

### Replaying the D582 checks

Use the [D582 engine and test fixtures](https://github.com/Eidosoma/Cells/tree/0815fdf1be98d3fd8181507137f39f4a3a282dde) with [these drivers and data](https://github.com/Eidosoma/Cells/tree/90fc6069b0bc66cb7d4f97cccb73d726467201c9/lean/checks). Include the checkout root on `PYTHONPATH` so the scripts can read the original test fixtures. Keep the registry data under `validation/core_seams/references/`.

```bash
"$cells_python" -B checks/cooperative_ring.py
"$cells_python" -B checks/binding_feasibility.py
"$cells_python" -B checks/binding_feasibility.py --orders
```

Run the commands separately. The [ring check](../PROGRESS.md#d582-ring) exits 0 on D582. For the rate comparison, `disabled + 2 × reversible_edges` must equal `proposals`. The three `planted_misses` counts show how often the deliberately wrong computations leave tolerance. Compare `cooperative_kBT` and `total_kBT` separately in both loops. The optical counts are descriptive and do not enter the pass flag.

The [binding checks](../PROGRESS.md#d582-release) both exit 1 on D582. The first reports five entries in `classification_failures`. The second checks all orderings at fixed batch width. Read `ticks / denominator` as an exact margin in mM. A positive margin admits a positive equilibrium in real arithmetic. The output gives `free_H_over_root` only for accepted, feasible rows. A low residual alone gives no relative error bound on free H.

### Replaying the D580 checks

Use [the D580 engine](https://github.com/Eidosoma/Cells/tree/b0607255524db8cc1eebab439e24ccd5964debba). For the [contact checks](../PROGRESS.md#d580-contact), use the [three drivers at 70b52ddbc](https://github.com/Eidosoma/Cells/tree/70b52ddbc6d27e28d9400bfabbb9d087a0ad893c/lean/checks). The [D581 checkout](https://github.com/Eidosoma/Cells/tree/2c2b3e7225975316845f6a1527ff29740e592f74) has the same engine source but still needs this two-word table reader. Use the [environment above](#environment) with assertions enabled.

```bash
"$cells_python" -B checks/periodic_short_lag.py --moving
"$cells_python" -B checks/periodic_short_lag.py
"$cells_python" -B checks/periodic_short_lag.py --margin
"$cells_python" -B checks/periodic_short_lag.py --thresholds
"$cells_python" -B checks/periodic_cube.py --peer-sign
"$cells_python" -B checks/periodic_cube.py --peer-order
"$cells_python" -B checks/periodic_cube.py
"$cells_python" -B checks/periodic_quadrature.py
```

The first six commands should pass 96, 18, 240, 156, 18 and 6 rows respectively. The seventh checks four two-body configurations on the quartic panel. The eighth reads three resolutions for the half-period move. All should exit 0 on the default CPU path.

For all 17 histories, verify the [two-word margins](#reading-a-two-word-node-table) separately. The driver's exit status checks the executed offer. The assertions below also require two words per column, a matching panel schedule and enough clearance for the other neighbor. The three rows above are included.

```bash
"$cells_python" -B checks/periodic_quadrature.py --series | "$cells_python" -c '
import json, sys
rows = json.load(sys.stdin)["rows"]
assert len(rows) == 51
for row in rows:
    assert row["passed"] and row["words_per_column"] == 2
    assert sum(row["panel_counts"]) == sum(row["nodes"])
    assert row["table_word_mismatches"] == [0, 0, 0]
    budget = row["margin_budget"]
    assert budget["both"] and budget["lower_clearance"] >= 0 and budget["upper_clearance"] > 0
print("Both cutoffs covered in all 51 cases")
'
```

For [reaction gradients](../PROGRESS.md#d580-flux), keep the [D581 reaction driver and fixtures](https://github.com/Eidosoma/Cells/tree/24423b08b5eaf6052fed9b78500f49e0e58e42fb/lean/checks) together. All six commands should exit 0 with 36, 9, 8, 3, 6 and 2 rows in that order. Read `columns` in the indicated activity or log-activity coordinates. See [the network output order](#coupled-reactions-at-equilibrium) for the eight coupled cases.

```bash
(
for section in columns flux network tangent scale heat
do
    "$cells_python" -B checks/ideal_reaction_limits.py "$section" || exit 1
done
)
```

### Coupled reactions at equilibrium

Use the [D577 engine](https://github.com/Eidosoma/Cells/tree/27b06af1d3a1de72676627854c20a89ebbd14e42) and [coupled reaction driver](https://github.com/Eidosoma/Cells/blob/8249c3196e7e17ebe14a82ac614a582d8d70565c/lean/checks/ideal_reaction_limits.py). Run this separately from the older standalone checks below.

```bash
"$cells_python" -B checks/ideal_reaction_limits.py network
```

Expect exit 0 and [eight rows](../PROGRESS.md#d577-relaxation) in `network.rows`. Each `enabled` pair switches 2A ⇌ B and B + C ⇌ D on or off. `mode` names forward or reverse differentiation. The gross rates in `one_way_fmol_s` are indexed by stage, direction and reaction. Columns of `observed` are relative input changes in A, B, C and D. The 16 rows follow `network.output_order` and use fmol/s, fmol and relative stock changes.

Compare `linearized_rates_per_s` with the analytic rates, including zeros. The test allows 2 × 10⁻¹³ absolute error for derivatives and spectra. It also checks the lower bound on the loss of squared norm to the same tolerance. A centered difference with relative step 2⁻¹⁷ checks the same columns to 10⁻⁹. The two differentiation modes share that reference.

### Replaying the D577 checks

Use the [D577 engine](https://github.com/Eidosoma/Cells/tree/27b06af1d3a1de72676627854c20a89ebbd14e42) and the [three contact drivers](https://github.com/Eidosoma/Cells/tree/e6aea0ff06804ea716454a10d50f82fd6393fd4e/lean/checks) together. Run the commands individually with assertions enabled. On this revision the first five commands exit 0. The last three exit 1 and print the [remaining moving-contact discrepancies](../PROGRESS.md#d577-contact).

```bash
"$cells_python" -B checks/periodic_cube.py --peer-sign
"$cells_python" -B checks/periodic_cube.py --peer-order
"$cells_python" -B checks/periodic_short_lag.py
"$cells_python" -B checks/periodic_short_lag.py --margin
"$cells_python" -B checks/periodic_short_lag.py --thresholds
"$cells_python" -B checks/periodic_short_lag.py --moving
"$cells_python" -B checks/periodic_quadrature.py
"$cells_python" -B checks/periodic_quadrature.py --series
```

Start with `periodic_quadrature.py` for the 20 ms half-period move at three resolutions. It reads the CPU's width and two weights at each node. In `scaled_uM`, keep endpoints as integers until subtraction is complete. One unit is 10⁻³⁶ µM. Compare `cut_minus_I` with the sum of `Q_minus_I`, `S_minus_Q` and `E_minus_S`. The offer stays positive only when the debit error is smaller than the positive margin. Check `D577_lemma_premises` before applying the [two numerical lemmas](../CellsProofs/Tissue/PeriodicQuadrature.lean).

`--series` includes those three rows. It takes one positive cutoff from each of 17 histories at each resolution. In `adjacent_signs`, a true entry places that estimate between the two neighboring decision thresholds. The `width_only`, `weights_only`, `all` and `extra_node_all` entries describe hypothetical ways to store or refine the rule. Use `--moving` for actual decisions at both thresholds, their wider controls and translations.

For the [ideal reaction slopes](../PROGRESS.md#d577-flux), use the [reaction driver and its data](https://github.com/Eidosoma/Cells/tree/45d8b82ff89f55eec065dfd6866f0a01ad9f27c4/lean/checks) with the same engine. The first two commands exit 1. The other three exit 0.

```bash
"$cells_python" -B checks/ideal_reaction_limits.py flux
"$cells_python" -B checks/ideal_reaction_limits.py columns
"$cells_python" -B checks/ideal_reaction_limits.py tangent
"$cells_python" -B checks/ideal_reaction_limits.py scale
"$cells_python" -B checks/ideal_reaction_limits.py heat
```

In `columns.rows`, read `coordinates` before comparing `forward`, `reverse` and `centered` with `expected`. Forward and reverse refer to the two modes of differentiation of the same net rate. The last three commands check a half-step extent derivative, extreme scales and the choice of heat formula. The heat check uses `checks/data/saturable_reaction.json`.

#### Reading a two-word node table

The [current driver](../checks/periodic_quadrature.py) also recognizes the two-word schedule for the same 17 histories. With this schedule, the public node array holds only the leading words. The driver reads the CPU's low array as well. It stops if the engine advertises a two-word builder and the low array is missing.

For rows with `words_per_column = 2`, S uses both words of all three columns. The width-only and weights-only alternatives keep just those corrections, and `high_only` drops both. All use the same `panel_counts`. The older hypothetical D577 tables are defined above.

In `margin_budget`, `table_upper` bounds the storage error by summing the absolute effects of each width and weight before cancellation. It uses the [table bound](../CellsProofs/Tissue/PeriodicQuadrature.lean#L127) with mean absolute displacement 1/√π ≤ 1 in kernel widths. `error_upper` adds integration and evaluation bounds. All amounts here use 10⁻³⁶ µM units.

The [two-cutoff theorem](../CellsProofs/Tissue/PeriodicQuadrature.lean#L209) permits `lower_clearance` ≥ 0 and requires `upper_clearance` > 0. These are the distances of the computed debit to the neighboring thresholds after subtracting `error_upper`. If either condition fails, the magnitude bounds alone cannot establish both decisions. The signed intervals may still decide them. Only the positive neighbor is executed in this diagnostic. Use the companion history replay to exercise both.

### Replaying the D576 checks

Use the [D576 engine](https://github.com/Eidosoma/Cells/tree/307bfbb3b20d9d197c8bb84a16c65ed4c5a3d5b4) and [contact drivers](https://github.com/Eidosoma/Cells/tree/c053b6f83e77dc7453be132ace6fd56d9b514518/lean/checks). Keep both Python files together. The peer checks exit 0. The four integral checks exit 1 on this engine. Run each independently to retain all the results.

```bash
"$cells_python" -B checks/periodic_cube.py --peer-sign
"$cells_python" -B checks/periodic_cube.py --peer-order
"$cells_python" -B checks/periodic_short_lag.py --moving
"$cells_python" -B checks/periodic_short_lag.py
"$cells_python" -B checks/periodic_short_lag.py --margin
"$cells_python" -B checks/periodic_short_lag.py --thresholds
```

For [moving contacts](../PROGRESS.md#d576-moving-offers), compare `returned_uM` to the sign of `reference_uM`. A refused offer has a null return and a finite, nonpositive `refused_minimum_uM` from the diagnostic. The minimum is printed to seven significant digits. The row passes only if `sign_ok` and `same_across_wrap` both hold. The two translations of each case appear next to one another. The [stationary checks](#replaying-the-d574-checks) use the same refusal guard.

When replaying a later CPU kernel with two debit words, use the current driver. It adds `engine_short_low_uM_hex` to `engine_short_uM_hex` as exact fractions before testing `same_sign_on_engine_inputs`. The field `same_sign_on_high_only` shows whether discarding the low word would give the same decision. The threshold report preserves fractional tick offsets as rational strings. These diagnostics never set the independent sign bound.

To repeat the independent calculation without Cells, use GNU C++17 with libquadmath. The Python driver checks the image estimates against both enclosures. It reports four resolutions and tests the finest for its exit code.

```bash
mkdir -p .lake/tmp
g++ -std=gnu++17 -O2 -Wall -Wextra -Werror checks/periodic_images.cpp -lquadmath -o .lake/tmp/periodic-images
.lake/tmp/periodic-images --moving > .lake/tmp/moving-images.csv
python3 -I -B checks/periodic_short_lag.py --moving-images .lake/tmp/moving-images.csv
```

### Replaying the D575 checks

Use the [D575 engine](https://github.com/Eidosoma/Cells/tree/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) with the [drivers for all 43 commands](https://github.com/Eidosoma/Cells/tree/ed33e8640ce2cd20dd0cb3a3833bd008dac38f9b/lean/checks). The updated direction fixture is required. The first 40 commands should exit 0, including those that check expected refusals.

[Midpoint sensors and collective rates](../PROGRESS.md#d575-sensor), 13 commands

For measured availability use `fed` and `preloaded` from `--source-reader`. In `--source-channel`, `midpoint_gate` is the analytical target. Use `fed_K_fmol` and `preloaded_K_fmol` for the actual potassium changes.

```bash
"$cells_python" -B checks/quad_fold.py --source-reader
"$cells_python" -B checks/quad_fold.py --source-channel
"$cells_python" -B checks/quad_fold.py --source-boundary
"$cells_python" -B checks/quad_fold.py --source-stages
"$cells_python" -B checks/quad_fold.py --formation --binary64
"$cells_python" -B checks/quad_fold.py --trajectory --binary64
"$cells_python" -B checks/quad_fold.py
"$cells_python" -B checks/quad_fold.py --offsets
"$cells_python" -B checks/quad_fold.py --budget
"$cells_python" -B checks/quad_fold.py --products
"$cells_python" -B checks/quad_fold.py --coefficients
"$cells_python" -B checks/collective_activity.py
"$cells_python" -B checks/collective_activity.py --limits
```

[Switch cycles and copy audits](../PROGRESS.md#d575-switch), 12 commands

```bash
"$cells_python" -B checks/switch_square.py --large-rings
"$cells_python" -B checks/discrete_jump.py --frozen-sites
"$cells_python" -B checks/switch_square.py
"$cells_python" -B checks/switch_square.py --uncoupled
"$cells_python" -B checks/switch_square.py --offsets
"$cells_python" -B checks/switch_square.py --limits
"$cells_python" -B checks/switch_square.py --redraw-precision
"$cells_python" -B checks/discrete_jump.py
"$cells_python" -B checks/discrete_jump.py --audit
"$cells_python" -B checks/switch_ring.py --limits
"$cells_python" -B checks/switch_ring.py
"$cells_python" -B checks/switch_square.py --direction
```

[Periodic modes and contact accounting](../PROGRESS.md#d575-contact), 15 commands

```bash
"$cells_python" -B checks/periodic_cube.py --peer-order
"$cells_python" -B checks/periodic_cube.py --peer-sign
"$cells_python" -B checks/periodic_cube.py --inventory-return
"$cells_python" -B checks/periodic_diffusion.py
"$cells_python" -B checks/periodic_cube.py
"$cells_python" -B checks/periodic_cube.py --mass
"$cells_python" -B checks/periodic_cube.py --initial
"$cells_python" -B checks/periodic_cube.py --restart
"$cells_python" -B checks/periodic_cube.py --export
"$cells_python" -B checks/periodic_cube.py --meter
"$cells_python" -B checks/periodic_cube.py --midpoint
"$cells_python" -B checks/periodic_cube.py --meter-reference
"$cells_python" -B checks/periodic_cube.py --initial-boundary
"$cells_python" -B checks/periodic_cube.py --inventory
"$cells_python" -B checks/periodic_cube.py --meter-output
```

Three [contact sign comparisons](../claims/periodic-cube-response.md) still fail against the integral. Run each separately. All three should print their records and exit 1 on this revision.

```bash
"$cells_python" -B checks/periodic_short_lag.py
"$cells_python" -B checks/periodic_short_lag.py --margin
"$cells_python" -B checks/periodic_short_lag.py --thresholds
```

The [separate image calculation](#replaying-the-d574-checks) checks the precision needed by the sign decision. It runs independently of the engine.

### Replaying the D574 checks

Use the [D574 engine](https://github.com/Eidosoma/Cells/tree/dc9997be79be83daa9498752fe14c52b7769c393) and the [drivers containing the boundary checks](https://github.com/Eidosoma/Cells/tree/7195abd3ba02d569e2b6a18bb7ec3aa120426d71/lean/checks). Run each command separately. All three exit 1 on D574. The [results](../PROGRESS.md#d574-adjacent-offers) distinguish the short-lag integral from exact subtraction of the engine inputs.

```bash
"$cells_python" -B checks/periodic_short_lag.py
"$cells_python" -B checks/periodic_short_lag.py --margin
"$cells_python" -B checks/periodic_short_lag.py --thresholds
```

- The first replays six histories at each of three quadrature orders.
- `--margin` changes the background and peer withdrawal at 20 ms. It reports which signs the first enclosure could decide.
- `--thresholds` places the two closest cutoffs around each independently bounded debit at steps from 12 to 24 ms. The two controls per step displace the background by ±2⁻²⁰ µM. In each row `passed` tests the integral. `same_sign_on_engine_inputs` tests the subtraction.

**Optional independent calculation.** From the same driver revision, use GNU C++17 with libquadmath and Python’s standard library. This path needs no engine. It integrates Gaussian images in binary128, splits the estimate into a binary64 value and a remainder, and checks both representations against the Fourier bounds. Each row gives the two adjacent sign checks and their two wider controls in lower, lower control, upper, upper control order. The result lists every resolution. The exit status tests the finest one.

```bash
mkdir -p .lake/tmp
g++ -std=gnu++17 -O2 -Wall -Wextra -Werror checks/periodic_images.cpp -lquadmath -o .lake/tmp/periodic-images
.lake/tmp/periodic-images > .lake/tmp/periodic-images.csv
python3 -I -B checks/periodic_short_lag.py --images .lake/tmp/periodic-images.csv
```

### Replaying the D573 checks

Use [engine D573](https://github.com/Eidosoma/Cells/tree/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) with the [Lean drivers for these checks](https://github.com/Eidosoma/Cells/tree/22fd340ac5c263e296209585603ba99d4a6d7e5d/lean/checks). The two switch files belong together. Run the three commands separately. Each prints the individual cases and exits 1 on this revision.

```bash
"$cells_python" -B checks/switch_square.py --redraw-precision
"$cells_python" -B checks/switch_square.py --large-rings
"$cells_python" -B checks/discrete_jump.py --frozen-sites
```

[Switch results](../PROGRESS.md#d573-redraw) count safe refusals separately. Ordinary controls must execute. The [copy audit](../PROGRESS.md#d573-site) holds total concentrations fixed and varies only the submitted counts within each pair. To run the older controls, use `switch_square.py` and `discrete_jump.py` without flags and `discrete_jump.py --audit`. These are host checks.

Run the [peer order test](../PROGRESS.md#d573-peer-order) with [the driver that adds it](https://github.com/Eidosoma/Cells/tree/a61129dca7b4f6a14b5bc0d358942bc1a0e984f4/lean/checks). The first command checks six series with nonzero local withdrawals and exits 0 on D573. The second compares the signs of peer-only offers with exact arithmetic and exits 1.

```bash
"$cells_python" -B checks/periodic_cube.py --peer-order
"$cells_python" -B checks/periodic_cube.py --peer-sign
```

The [short-lag sign check](../PROGRESS.md#d573-short-lag) uses a [separate driver](https://github.com/Eidosoma/Cells/blob/8a1e471af51b9157bebad567b7d9e8f77aeb25d5/lean/checks/periodic_short_lag.py). On D573 it exits 1 with 14/18 signs matching. The four discrepancies occur at the default quadrature order. The JSON includes separate signs computed from the engine's already rounded local terms.

```bash
"$cells_python" -B checks/periodic_short_lag.py
```

### Replaying the D572 checks

Use the [D572 engine](https://github.com/Eidosoma/Cells/tree/84f14f523832854e682a12e02c50e5a7229e5789) for the CPU run. The second command needs only Python and NumPy with `trapezoid`. It reads the [published observations](../checks/data/periodic_profiles.json) and reports the arithmetic separately.

```bash
"$cells_python" -B checks/periodic_diffusion.py
"$cells_python" -I -B checks/periodic_diffusion.py --observations
```

The CPU result counts 96 quiet intervals. The mean must stay bitwise constant in the uninterrupted run and after either restart. A full checkpoint must also recover the entire spectrum and offer bit for bit. A spectrum-only restart loses short-lag history. The measurement output contains graph readings, predictions from individual anchors and two sensitivity checks. The first varies the unseen edge. The second also varies the concentration between plotted points. See [the interpolation bounds](../PROGRESS.md#how-much-does-the-result-depend-on-interpolation). [Results and scope](../PROGRESS.md#d572-periodic-diffusion) · [What the profile can establish](../PROGRESS.md#partial-channel-profiles)

### Replaying the D571 checks

Use the [D571 engine](https://github.com/Eidosoma/Cells/tree/3af0852879bfddae621f31d27abb507f07dfbea6) with this Lean driver. The first ten commands cover the 208 earlier rows. The last command checks the emitted meter word on the same histories used to test the audit. All exit 0 on D571.

```bash
(
  set -e
  "$cells_python" -B checks/periodic_cube.py
  for check in mass initial restart export meter midpoint meter-reference initial-boundary inventory meter-output; do
    "$cells_python" -B checks/periodic_cube.py "--$check"
  done
)
```

Run each additional check separately. All four report discrepancies and exit 1 on D571. The last two share a fixture. The reader check needs no transport run.

| Command after `"$cells_python" -B` | Compared with | Matched |
| --- | --- | ---: |
| `checks/periodic_cube.py --peer-sign` | [Exact sign of the third offer](../PROGRESS.md#d571-periodic-response) | 10/18 |
| `checks/periodic_cube.py --inventory-return` | [Inventory, meter and zero mode after signed returns](../PROGRESS.md#d571-periodic-mass) | 12/24 |
| `checks/quad_fold.py --source-reader` | [Midpoint Hill factor on the same state](../PROGRESS.md#d571-supply-read) | 7/8 |
| `checks/quad_fold.py --source-channel` | [Final sensor dose and matched K change](../PROGRESS.md#d571-supply-read) | 6/8 |

### Replaying the D569 checks

Run the [seven precision checks](../PROGRESS.md#d569-quad-replay) and the scheduled transfer on D569. Each exits 0. The cutoff and cancellation checks include expected refusals.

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

The [source checks](../PROGRESS.md#d569-source-boundary) each match 33/36 cases and exit 1 on D569. The first compares the extent with the three rates from the first reaction half. The second runs the full schedule and compares preloaded and supplied cells. Both flag the same three cases.

```bash
"$cells_python" -B checks/quad_fold.py --source-stages
"$cells_python" -B checks/quad_fold.py --source-boundary
```

Run the [injected input check](../PROGRESS.md#d569-sensor-input) separately. It exits 1 on D569 and identifies the four disagreements in `node_amounts` by hexadecimal value.

```bash
"$cells_python" -B checks/quad_fold.py --formation --binary64
```

For both `--trajectory` and `--formation`, omit `--binary64` to recover the historical stored-pair target. Those commands exit 1 on D569 with 16/20 and 24/34 respectively.

### Checking tube flow and storage

For the complete [FR-67 v1 comparison](../PROGRESS.md#fr67-host), the replay block lists the original 852 cases, 96 combined cases and 66 bench controls. The host runs directly on CPU. Use `coupled` for a reaction beside a moving wall and `paired` for two moving chambers in a five-edge network.

<a id="tube-limits"></a>

#### Signed inputs and concentration after withdrawal

```bash
"$cells_python" -B checks/tube_network.py signed
"$cells_python" -B checks/tube_network.py conditioning
```

The [signed cases](../PROGRESS.md#fr67-signed) use integer widths 8, 16, 32 and 64, each with the four combinations of mixed and layered nodes. Check the signed face amounts, volumes, port totals and each pool separately. The [concentration stress test](../PROGRESS.md#fr67-conditioning) deliberately includes an override of the normal withdrawal cap. Its two misses give exit 1 on v1. For each admitted row, `packet_balance` compares with the exactly summed rounded packets, while `uniform` checks the concentration against the passive reference.

<a id="tube-split"></a>

#### Concentration on both sides of a mixed edge

```bash
"$cells_python" -B checks/tube_network.py split
```

On [D602](../PROGRESS.md#fr67-split) this comparison exits 1. Use two mixed 1 pL chambers at 1, 1.5 or 2.5 µM. Over one second transfer enough liquid to leave 1/8 pL or n × 2⁻⁵³ pL for n = 8, 4, 3, 2 or 1. Reverse the edge flow for a second set of cases. Set the cap to 1. Compare both readouts to their own amount/volume quotient and both quotients to the initial concentration within 2 × 10⁻¹³ relative or 2 × 10⁻¹⁴ µM absolute error.

`matches_faces` separately checks both settled amounts against the signed binary64 face transfers. The controls compare one rounded product with a [paired correction](EXAMPLES.md#tube-split). The latter uses fused multiply-add for each product remainder, verifies the expansion with exact rationals and rounds the two balances only after settlement.

<a id="tube-drain"></a>

#### Mixed withdrawal with a rounded initial concentration or elapsed volume

```bash
"$cells_python" -B checks/tube_drain.py
```

The [D603 comparison](../PROGRESS.md#fr67-drain) returns 1. Each chamber starts with 1, 3 or 5 amol in 3 pL. Use a single edge in each direction or a single outlet. For h = 1 and 3 s withdraw at 2.625/h pL/s with the default cap. Then try the float immediately below 3/h pL/s with the default cap and again with cap 1. The guard test requires refusal on liquid reserve and unchanged amounts.

The reference treats the input floats as exact fractions. At withdrawn volume Q = h|q|, the donor keeps (3 − Q)/3 of its amount. Check the receiver or external debit by difference. Check volume, amount, concentration, packets and maximum debit with relative tolerance 2 × 10⁻¹³ and zero absolute floor. The reported concentration must equal the stored amount divided by the stored volume. Require zero supply, conversion and unrelated removal.

Two diagnostics ask different questions. `matches_displayed` settles the displayed face amounts or the aggregate outlet removal with exact sums and rounds each endpoint once. `packets_nearest` compares the display with the separately rounded ideal transfers. Neither is a pass requirement for concentration accuracy. Low parts can be lost on display.

`quotient_only_uM` rounds only the starting concentration before computing the debit. `volume_only_uM` uses the correct amount with the host volume. Each control rounds its result for display. The separate `control_*` fields use one fused multiply-add for 3 − h|q| and compute retained amount from this volume. The amount and volume pairs list the donor first, followed by the receiver or the removed packet. For an outlet, the host reports the remaining liquid volume only. Every signed balance is the initial total minus the reported pair. Check both rounded endpoints against exact fractions, then add the signed rounding balance to recover the initial total exactly. The [grid calculation](EXAMPLES.md#tube-drain) explains why this balance can be necessary.

<a id="tube-outlets"></a>

#### A mixed donor with two receivers

```bash
"$cells_python" -B checks/tube_outlets.py
```

The [D603 result](../PROGRESS.md#fr67-outlets) exits 1. Three chambers start with 1 amol each. Prescribe discharges over 1 s with no other transfers. For 3 pL chambers use Q = 2.625 pL and the binary64 predecessor of 3 pL. Try one active edge, equal halves, 1 pL and Q − 1 in both orders, and two allocations with ⅜ pL to the first receiver and two parallel edges to the second. Those edges carry b and Q − ⅜ − b, with b = ⅜ or ⅝ pL. Repeat the larger Q at cap 1. Each layout runs as declared, with reversed orientations and negated flows, and with reversed declaration order. Compare the results numerically after restoring path order and direction.

For 1 pL chambers repeat the parallel layouts at the stored default cap and its two adjacent binary64 values, with b = ⅛ or ¼ pL. The [cap](../../docs/TUBE_NETWORK.md) applies to the exact sum of individually rounded liquid and solute withdrawals. `unsplit_allowed` compares the input volume directly with the liquid limit. The two tests can differ at the boundary.

Use the [single-withdrawal tolerance](#tube-drain) for physical amounts, volumes, concentrations, face transfers and peak debit. Check every accepted stock against the once-rounded settlement of its displayed packets and each readout against the current stock and volume. Check for changed inputs, nonzero unused accounts and incorrect refusals. `matches_packet_rounding` is a separate diagnostic. `default_bound` checks the [rounding budgets](EXAMPLES.md#tube-outlets) where the default liquid reserve holds.

The host's `amount_tail_amol` subtracts each stored amount from the exact settlement of the displayed packets. In `control`, the target instead uses the exact physical share. Form the donor amount from the retained volume. At each receiver add the incoming share with its division remainder. Verify the nearest values and the signed liquid and solute remainders for each chamber with rational arithmetic. This control assumes exactly representable net discharges and one uniform step.

<a id="tube-bench"></a>

#### Bench measurements and host controls

```bash
python3 -B checks/tube_bench.py reference
"$cells_python" -B checks/tube_bench.py host
"$cells_python" -B checks/tube_bench.py sealed
```

The first command needs only Python’s standard library. Read [the physical observations](../checks/data/tube_observations.json) separately from the artificial step, reserve and pressure controls. The last two commands require the FR-67 host on `PYTHONPATH`. They exit 2 when the modules are absent.

- `host` checks seven reduced resistances, one static wall, eight discharges, two layer transfers and 36 stock decisions. The discharges use two capillary resistances and a pooled compliance to set the time scales. The numerical references use exact midpoint factors for 1, 2, 8 and 32 steps per time constant. The comparisons include normalized heat and bounds on the apparent decay rate. The [phase test](../PROGRESS.md#tube-observed) uses a separate old stock on each side, testing the cap and both adjacent stocks. A further return flow keeps the same measured phase net and makes the withdrawals larger.
- `sealed` requires zero rate and unchanged volume in both sealed layouts. The [historical interval calculation](../PROGRESS.md#tube-certificate) predicts the refusal boundary independently. The driver compares the solver against balance, so resolving an unnecessary refusal can pass. It also checks a pressure port, two walls, a supplied wall and exact depletion.

#### Other tube replays

Run `python3 -I -B checks/tube_network.py bench` to reproduce the [measurement arithmetic](../PROGRESS.md#fr67-rigid) from the [published values](../checks/data/tube_observations.json). It uses only the Python standard library. For [the pulsatile profile](../PROGRESS.md#d586-tube-profile), inspect `pulsatile_bands`. The input is the recorded marker coordinates, so no plot, network access or image library is needed. The signed pixel bounds are conditional on the [range assumptions](EXAMPLES.md#tube-area-bounds).

For the [standpipe results](../PROGRESS.md#fr67-readouts), check `length_cm_timing` and `diameter_mm_timing`. Each reports an exact extra half-width in minutes, the rows setting it and a line that meets every widened interval. The reader squares the two endpoints of each diameter interval separately. `column_equivalent_tau_s` uses the two mean conductivities in the packed column.

With the FR-67 host, run `"$cells_python" -B checks/tube_network.py counterflow` using the [reader with both directions](https://github.com/Eidosoma/Cells/blob/e20a60a42fe5e454fc6e455527e9cd1bad4af86c/lean/checks/tube_network.py#L1047). The [48 cases](../PROGRESS.md#fr67-counterflow) supply net discharge and symmetric exchange for one second. For the 36 accepted rows compare the signed packet, both stocks, both volumes and the largest debit fraction against separate outward withdrawals. The other 12 require the reserve refusal. Check that the initial amounts are unchanged in every row. On D585 the host is absent and this command exits 2.

For [the donor remainder check](../PROGRESS.md#tube-remainders), use the [updated driver](https://github.com/Eidosoma/Cells/blob/7fb7c816ac90d1bf247296652f9052584880fe36/lean/checks/tube_network.py) with an FR-67 host. Run `"$cells_python" -B checks/tube_network.py remainders`. First check `guard_ok` against gross withdrawals. For an admitted case also check `all_pools_exact` after the credit. The hexadecimal fields preserve the smallest remainder. D576 lacks the host modules, so this command exits 2 there.

For an engine with the FR-67 host modules, use `"$cells_python" -B checks/tube_network.py solvability` to check the five disconnected regions. The [30 cases](../PROGRESS.md#fr67-pressure-existence) include 12 that must be refused even though injection sums to zero over the whole graph.

The [four-step cycle](../PROGRESS.md#fr67-cycle) checks liquid, heat and tracer at every step. The `loads` check recovers three decay times from chamber volume, predicts the last from the first two and tests their rounding intervals. The `products` check isolates reserve decisions for single reaction and liquid rates. Use the [same driver revision](https://github.com/Eidosoma/Cells/tree/7195abd3ba02d569e2b6a18bb7ec3aa120426d71/lean/checks) for all three.

```bash
"$cells_python" -B checks/tube_network.py cycle
"$cells_python" -B checks/tube_network.py loads
"$cells_python" -B checks/tube_network.py products
```

The host sections require the FR-67 modules `cells.models.tube_network` and `cells.models.tube_transport`. With those modules available, run `"$cells_python" -B checks/tube_network.py SECTION` for the other sections `pressure`, `bridge`, `carriage`, `gradients`, `pulse`, `pins`, `walls`, `endpoints` and `debits`. The [one-port check](../PROGRESS.md#fr67-wall-endpoints) tests whether the original loads leave strictly positive liquid volume. Each section prints JSON and exits 1 for any failed comparison. Missing host modules give exit 2. [Inputs and decision rules](../PROGRESS.md#fr67-tubes)

### Replaying the D567 checks

Run the [Stage 4 host checks](../PROGRESS.md#d567-switch) from the environment above. These commands exercise the CPU reference paths and input verifiers. They do not launch CUDA kernels.

```bash
(
  set -e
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
    "$cells_python" -B checks/periodic_cube.py "--$check"
  done
)
```

The [periodic inventory reader](../PROGRESS.md#periodic-inventory-reader) sums two or three saved uptake words exactly. The tolerance is unchanged at 10⁻¹⁴ µM.

All 15 commands above exit 0 on D567. Run the following [precision checks](../PROGRESS.md#d567-periodic-mass) individually. Each prints JSON and exits 1 on the stated engine revision.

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
| [Scheduled transfer](../PROGRESS.md#d566-sensor-trajectory) | A loss, B gain and booked extent after a source interval in a parsed model | 16 of 20 |
| [Sensor input](../PROGRESS.md#d566-formation) | The exact sum of both stored words divided by volume, including injected states | 20 of 34 |
| [Coefficients](../PROGRESS.md#d566-coefficients) | The response with the declared gain, site factor and sensor amount | 22 of 28 |

```bash
"$cells_python" -B checks/quad_fold.py --trajectory
"$cells_python" -B checks/quad_fold.py --formation
"$cells_python" -B checks/quad_fold.py --coefficients
```

### Replaying the D565 checks

The [expanded switch check](../PROGRESS.md#d565-switch-limits) includes the earlier 24 controls. The [sensor-product check](../PROGRESS.md#d565-receptor-products) compares logit, rate and the accepted half-step state. Run them separately. Both exit 1 on D565 and report the discrepancies in JSON.

```bash
"$cells_python" -B checks/switch_square.py --limits
"$cells_python" -B checks/quad_fold.py --products
```

D567 supplies the switch and periodic contact interfaces. The [four-word receptor check](../PROGRESS.md#d565-development) now has a [published replay on D569](#replaying-the-d569-checks).

### Replaying the D564 checks

The first four commands check [weighted activities](../PROGRESS.md#d564-modifiers), [discrete transfers](../PROGRESS.md#d564-jumps), [motor switching](../PROGRESS.md#d564-switch) and [swimming](../PROGRESS.md#d564-pivot). Hooks B, C and D use the CPU reference paths. These replays do not qualify the CUDA kernels.

```bash
"$cells_python" -B checks/collective_activity.py
"$cells_python" -B checks/discrete_jump.py
"$cells_python" -B checks/switch_ring.py
"$cells_python" -B checks/stokes_pivot.py
```

Run these diagnostics individually. Each exits 1 on D564, reproducing the wide signed sum error, [two missed count errors](../PROGRESS.md#d564-copy-audit) and [rate quotient failures](../PROGRESS.md#d564-logs), respectively.

```bash
"$cells_python" -B checks/collective_activity.py --limits
"$cells_python" -B checks/discrete_jump.py --audit
"$cells_python" -B checks/switch_ring.py --limits
```

### Replaying the D563 checks

Use the [quinol oxidase comparison](../PROGRESS.md#d563-quinol) to check all three stall calculations and the four machine presets. The [growth and division controls](../PROGRESS.md#d563-replay) check volume limits and both daughter allocations.

```bash
"$cells_python" -B checks/quinol_oxidase_machine.py
"$cells_python" -B checks/cell_growth_accounting.py --voxel-cap
"$cells_python" -B checks/moving_slot_division.py paired
"$cells_python" -B checks/moving_slot_division.py rotors
"$cells_python" -B checks/moving_slot_division.py precision
```

### Replaying the D556 checks

Check pressure work and force at each switch, including a restart. Then repeat the membrane expansion and reversible reaction checks. [Results and limits](../PROGRESS.md#d556-pressure)

```bash
"$cells_python" -B checks/membrane_pressure.py
"$cells_python" -B checks/coupled_membrane.py
"$cells_python" -B checks/reaction_modifiers.py
"$cells_python" -B checks/saturable_reaction.py
```

### Replaying the D552 checks

The last three commands above also run on D552. The [box-contact](#box-contact-replay) and [field-timing](#field-clock-replay) checks cover the field operator. The [D552 record](../PROGRESS.md#d552-replay) distinguishes the repaired sampling from the separate depletion controls.

### Replaying the D534 checks

The [membrane checks](../PROGRESS.md#d534-membrane) cover unequal patches, nearly empty and empty receivers, and closed mesh geometry. The [division checks](../PROGRESS.md#d534-division) cover split charges and work, rotor quotas and the same cutoff decisions in compiled windows and live sessions. The `windows` and `live` sections each take several minutes. The command stops at the first failed section and returns its exit status. For the earlier D513 arithmetic experiment use its [original driver](https://github.com/Eidosoma/Cells/blob/8eec8e6a4c7cc9d4115dd5408700913e1a140cae/lean/checks/moving_slot_division.py). The current `precision` command calls the floor helper introduced in D534.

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

The [original comparisons](../PROGRESS.md#d508-operator-checks) and [D512 replay](../PROGRESS.md#d512-replay) use the same nine expectations. For the reaction operator select `heat`, `scale` or `tangent`. The field driver runs all six checks by default or accepts `gaussian`, `trace`, `diffusion`, `cap`, `concentration` or `order`. Each command prints JSON and exits 1 on a miss.

```bash
"$cells_python" -B checks/ideal_reaction_limits.py heat
"$cells_python" -B checks/ideal_reaction_limits.py scale
"$cells_python" -B checks/ideal_reaction_limits.py tangent
"$cells_python" -B checks/field_observations.py
```

The reaction driver's [`flux` section](../PROGRESS.md#d512-flux) also runs when no section is selected. It exits 1 on D512 and D513 because both standalone helpers return a zero derivative at equilibrium.

```bash
"$cells_python" -B checks/ideal_reaction_limits.py flux
```

## Reactions and mechanical constraints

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

Run the connected-assembly traversal or replay CaV1.2 peak currents through each study’s conditioning and test pulses. [Topology cases](../PROGRESS.md#root-assembly-cycle) · [Pulse timing and measured ratios](../PROGRESS.md#cav12-test-current)

```bash
"$cells_python" -B checks/assembly_root_cycle.py
"$cells_python" -B checks/cav12_availability.py
```

## Finite fields and moving contacts

Replay seven finite-field exchanges and nine nearest-voxel depletion controls. On [D606](#d606-field), the default checks positive endpoints and energy and exits 0. The optional historical comparison exits 1. On D502 the two verdicts were reversed. [Endpoint details](../PROGRESS.md#d502-total-depletion)

```bash
"$cells_python" -B checks/continuum_field_exchange.py
"$cells_python" -B checks/continuum_field_exchange.py --fp64-boundary
```

The shared-voxel driver runs six exact reference cases. All three commands below pass on [D606](#d606-field). On the original Phase 2a engine, `--port-order` checked the public admission decision, grid, named debits and three-port allocation and exited 0. The default also scored exact endpoint recovery and exited 1. Both orders refused the deep-depletion control. The mixed-exchange result differed by one ULP across backends. [Total-storage results](../PROGRESS.md#d502-total-depletion) Both engine modes exit 2 on revisions predating multi-port exchange.

```bash
"$cells_python" -B checks/overlapping_field_exchange.py --reference-only
"$cells_python" -B checks/overlapping_field_exchange.py --port-order
"$cells_python" -B checks/overlapping_field_exchange.py
```

<a id="field-clock-replay"></a>

The [field clock driver](../PROGRESS.md#d540-field-clock) compares one step with three signed substeps, tests the scheduler near a tick boundary and checks each port against exact fractions through two contacts and separations. It also tests what happens when the saved compensation is erased.

```bash
"$cells_python" -B checks/field_clock.py
```

<a id="box-contact-replay"></a>

The [physical box driver](../PROGRESS.md#d540-box-contact) checks NumPy geometry against exact intersections and runs the partition and return on both CPU backends. Use `--events` to check the full field event, including compiled voxel selection. Both commands pass on [D552](../PROGRESS.md#d552-replay). The second exited 1 on D540.

```bash
"$cells_python" -B checks/box_contact.py
"$cells_python" -B checks/box_contact.py --events
```

The growth driver checks geometry, electrical energy and dilution work. The separate volume-limit check runs NumPy and four CPU JAX variants with different inputs held fixed during compilation. It exits 0 on D505 and reproduces the [failure on D503](../PROGRESS.md#d503-voxel-limit). [Growth and volume-limit replay](../PROGRESS.md#d505-growth)

```bash
"$cells_python" -B checks/cell_growth_accounting.py
"$cells_python" -B checks/cell_growth_accounting.py --voxel-cap
```

Replay the [published grid, buffered water and wash checks](../PROGRESS.md#d502-replays). The second command keeps the original split-log sign failures as controls. The third checks the repaired grid and the initial frame in each storage mode.

```bash
"$cells_python" -B checks/moving_port_inventory.py
"$cells_python" -B checks/field_increment.py
"$cells_python" -B checks/field_increment_native.py
"$cells_python" -B checks/volume_gauge.py
"$cells_python" -B checks/wash_uptake.py
```

The heat replay compares six controls with an independent free-energy ledger. The respiratory replay checks both compiled laws and converts the oxidase measurements to outward equivalents per O₂. [Heat results](../PROGRESS.md#fr84-shared-heat) · [Respiratory results](../PROGRESS.md#fr82-respiratory-quinone)

```bash
"$cells_python" -B checks/overlapping_field_heat.py --reference-only
"$cells_python" -B checks/overlapping_field_heat.py
"$cells_python" -B checks/overlapping_field_trace_heat.py
"$cells_python" -B checks/buffered_field_mixing.py
"$cells_python" -B checks/respiratory_quinone.py
```

## Transport kinetics and motors

Replay the four sugar-stall loads and compare the two measured calcium/IP₃ grids with the Hill product. [Sugar uptake and phosphate transfer](../PROGRESS.md#fr82-sugar-phosphotransfer) · [Open probability and separability](../PROGRESS.md#hill-product-response)

```bash
"$cells_python" -B checks/sugar_phosphotransfer.py
"$cells_python" -B checks/hill/product.py
```

These commands locate the compiled ATP-row zeros under both experimental load changes, check the [machine and water conventions on D539](../PROGRESS.md#d539-atp-synthase) and run the five reference-interval controls. [Stall measurements](../PROGRESS.md#synthase-gear-stall) · [Interval results](../PROGRESS.md#landed-reference-intervals)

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

For the two-step ion-driven motor, replay the CPU rate, its derivative and the steady rate under drag against the decimal reference. The same command scores the six measured load conditions at a fixed nominal sodium drive. [Measurements and units](../PROGRESS.md#fr78-serial-rotor)

```bash
"$cells_python" -B checks/serial_rotor.py
```

For the uptake reduction, rotor reversal and both-daughter population, these commands reproduce the three comparisons against the engine. [Inputs, results and biological scope](../PROGRESS.md#steady-site-uptake)

```bash
"$cells_python" -B -m pytest -q \
  ../tests/unit/test_site_occupancy.py::test_static_lod_qss_parameter_map_and_breakpoint_union \
  ../tests/unit/test_static_lod_site_sink_mixed.py::test_fine_vs_coarse_agreement_mixed_detail_and_dual_writer_refusal \
  ../tests/unit/test_static_lod_site_sink_runs.py::test_full_reduction_zero_site_leaves_stiff_relief_and_snapshot_restart
"$cells_python" -B checks/rotor_trapezoid.py
"$cells_python" -B -m pytest -q \
  ../tests/unit/test_assembly_lineages_v2_size_division.py::test_both_daughters_shared_pool_extinction_incomplete_and_refusals
```

## Vesicle events and mitochondrial energy

Run the OL5 comparison for single-event osmotic energies, short reaction products and measured vesicle deflation. Select one calculation with `--case energy`, `--case draws`, `--case deflation` (Bhatia) or `--case intact-deflation` (Fujiwara and Yanagisawa). The release check reads the saved diagnostic events and the matching final or lysis rows in four runs. Pass `--output DIRECTORY` to retain its bundles. [Energy proof](../claims/vesicle-event-energy.md) · [Release proof](../claims/vesicle-lysis-returns.md) · [OL5 replay differences](../PROGRESS.md#ol5-six-replays)

```bash
"$cells_python" -B checks/vesicle_events.py
"$cells_python" -B checks/vesicle_release.py
```

For rupture at birth, the six-run comparison covers the followed daughter, its unfollowed sister and population slot reuse. Use `--population-record DIRECTORY` to check the shear and lysis rows in an existing population bundle. [R10 proof and archived OL5 result](../PROGRESS.md#vesicle-birth-returns)

```bash
"$cells_python" -B checks/vesicle_birth.py
```

For mitochondrial respiration and ATP delivery, check the seven reaction columns, charge on each side and the material booked in a world with a finite matrix and intermembrane space. The results link complex I proton measurements and a bovine ATP synthase structure to the counts the model assumes. [Mitochondrial balance and measurements](../PROGRESS.md#mitochondrial-cycle-accounting)

```bash
"$cells_python" -B checks/mitochondrial_cycles.py
```

To reconstruct both mitochondrial initial states with Cells’ rate laws and check the [outer charge ledger](../PROGRESS.md#mt1b-g5-inventories) in compiled CPU JAX, run `"$cells_python" -B checks/mitochondrial_start.py`. The driver solves all four roots before reading the independent reference.

Check the stall conditions of all seven cycles, compare instantaneous heat and flux with the independent component equations on both CPU backends, and reproduce the yeast synthase load comparison. [Thresholds, measurements and limits](../PROGRESS.md#mitochondrial-stall-heat)

```bash
"$cells_python" -B checks/mitochondrial_stall.py
```

Check how free magnesium shifts the adenylate kinase equilibrium, how pH shifts the held reductant supply's stall, and how the tissue books material, work and heat. The comparison includes two kinase assays and a measured redox equilibrium. [Predictions and biological evidence](../PROGRESS.md#mitochondrial-kinase-supply)

```bash
"$cells_python" -B checks/mitochondrial_reactions.py
```

## Cell replacement and division

For the conditioned kidney-cell voltage, check the two-dose extrapolation on three synthetic Na/K/Cl membranes and reproduce the fixed C3 prediction and its figure-reading bounds. [C3 results](../PROGRESS.md#conditioned-voltage-bounds)

```bash
"$cells_python" -B checks/conditioned_voltage.py
```

For cell compartments and membrane recycling, follow each owner's species and lumen voltage, then compare how much membrane area and channel cargo return. The strict command checks whether an engine run can observe a nearly depleted channel population. It exits 1 on the recorded engine revision. [Compartment and recycling results](../PROGRESS.md#owned-compartment-inventory) · [Reachable zero-count refusal](../PROGRESS.md#trafficking-empty-surface)

```bash
"$cells_python" -B checks/compartment_trafficking.py
"$cells_python" -B checks/compartment_trafficking.py --require-trajectory
```

For division, compare the daughter amounts, voltage and booked work to the event equations. The same driver follows linear and exponential bridge closure, checks the resulting species fluxes, and compares both aperture curves with held-out points from a zebrafish bridge. [Division event](../PROGRESS.md#isopotential-division) · [Bridge closure and measured diameters](../PROGRESS.md#daughter-bridge-closure)

```bash
"$cells_python" -B checks/division_bridge.py
```

For membrane populations, follow precursor into maturing, active and removed units, then read the potassium flow at several patch areas. The driver also evaluates published receptor retention and endplate currents. The second command isolates the recorded rounding residual at exactly zero units. [Turnover and maturation](../PROGRESS.md#surface-population-turnover) · [Current and surface count](../PROGRESS.md#membrane-population-flow) · [Empty-population finding](../PROGRESS.md#empty-surface-flow)

```bash
"$cells_python" -B checks/population_units.py
"$cells_python" -B checks/population_units.py --require-empty
```

For scheduled cell replacement, compare simultaneous donor and template arrivals, including a volume-preserving copy with nonzero water free energy. The second command checks that v2 admits the first representable template volume strictly inside the water bound and refuses the bound itself. [Material and charge](../PROGRESS.md#scheduled-cell-replacement) · [Water and measured cell volumes](../PROGRESS.md#cell-replacement-water) · [Boundary reproducer](../PROGRESS.md#cell-replacement-volume-boundary) · [Repair and retest](../PROGRESS.md#claim-source-review)

```bash
"$cells_python" -B checks/cell_replacement.py
"$cells_python" -B checks/cell_replacement.py --boundary-only --require-interior
```

For size-triggered fission and daughter continuation, compare fixed-quota and independent partitions, then follow empty and full daughters through the engine. The driver also compares measured bead-count variance with the probability model. To verify the figure readings, run `pdftocairo -f 3 -l 3 -svg article.pdf figure.svg` on the four-page PDF listed as `vector_pdf` and pass `--figure-svg figure.svg` to the driver. [Partition results and measurements](../PROGRESS.md#size-threshold-fission) · [Daughter selection](../PROGRESS.md#lineage-daughter-continuation) · [Ledger documentation finding](../PROGRESS.md#lineage-fission-sink-sign) · [Figure source](../checks/data/fornell2017_partition.json)

```bash
"$cells_python" -B checks/lineage_fission.py
```

For serial transfer and shear fission, follow an impermeant tracer through successive washes and from each parent to its daughters. The driver also checks discarded material, signed free energy and refused splits. The biological records include measured wash recovery and paired parent–daughter fluorescence. [Transfer results](../PROGRESS.md#vesicle-serial-transfer) · [Division results](../PROGRESS.md#vesicle-shear-fission)

```bash
"$cells_python" -B checks/vesicle_population.py
```

## Wash and withdrawal

For the finite-compartment wash, the dilution checks cover neutral tracer, retained sites and the whole-wash resolution limit. The ion check compares three half washes with three 3/7 washes. It reports the public runner’s verdict and exits with status 1 when unchanged ions have unequal counters or the run is refused. For the two-gate junction, compare all gate-kind pairings with the constant-voltage expansion. [Wash counters](../claims/wash-ion-counters.md) · [Tracer dilution](../claims/compartment-wash.md) · [Series gates](../PROGRESS.md#nov21-features)

```bash
"$cells_python" -B checks/compartment_wash.py
"$cells_python" -B checks/compartment_wash.py --case dilution
"$cells_python" -B checks/compartment_wash.py --case ion-counters
"$cells_python" -B checks/junction_series_gates.py
```

For scheduled pool replacement, replay both sides of the pulse and wash, including species receipts and saved relations. The capacity comparison exits 1 when either schedule accepts an oversized bath. [Tracer and energy results](../PROGRESS.md#pool-replacement) · [Capacity finding](../PROGRESS.md#pool-replacement-capacity)

```bash
"$cells_python" -B checks/pool_replacement.py --case pulse
"$cells_python" -B checks/pool_replacement.py --case capacity
```

For partial withdrawal, replay the host balance, finite-word edge cases, sample moments and measured bead fractions. To verify all 180 plotted counts, export page 3 of the cited vector PDF with `pdftocairo -svg -f 3 -l 3 paper.pdf fig2.svg` and add `--figure-svg fig2.svg`. The energy check compares all five fields and the saved ledger, including rare midpoint draws. The matched-buffer proof bounds the mean heat per starting molecule by ln(n+1)/n on the exact sampling grid. [Matched-buffer result](../PROGRESS.md#matched-buffer-heat) · [Energy results](../PROGRESS.md#fr35-withdrawal-energy) · [Count data and source](../checks/data/pool_withdrawal_measurements.json)

```bash
"$cells_python" -B checks/pool_withdrawal.py
"$cells_python" -B checks/pool_withdrawal_energy.py
"$cells_python" -B checks/matched_buffer.py
```

## Vesicles and membrane populations

For vesicle exchange, compare lipid insertion and neutral solute permeation against their rate equations and measured washout and swelling. The shared-pool controls follow one lipid and one solute between two vesicles. The one-event fixed-volume case now returns the declared-lumen records. [Measurements and engine results](../PROGRESS.md#vesicle-permeation) · [Shared-pool counts](../PROGRESS.md#shared-pool-inventory) · [Earlier reporting failure](../PROGRESS.md#shared-pool-declared-volume) · [Repair and retest](../PROGRESS.md#claim-source-review)

```bash
"$cells_python" -B checks/vesicle_exchange.py
"$cells_python" -B checks/shared_pool.py --controls-only
"$cells_python" -B checks/shared_pool.py --declared-only
```

For bilayer vesicles, the driver compares two molecular area units, the osmotic volume and membrane tension with a 70-digit reference. The repaired engine agrees on all eight threshold decisions. The driver also compares measured deflation, swelling and survival during fixed-tension holds. [Physical results](../PROGRESS.md#bilayer-footprint) · [Earlier threshold finding](../PROGRESS.md#vesicle-threshold-hold) · [Repair and measured rupture timing](../PROGRESS.md#biological-model-review)

```bash
"$cells_python" -B checks/vesicle.py --controls-only
"$cells_python" -B checks/vesicle.py
```

For a restricted cleft, the controls follow tracer dilution and mixing heat through membrane growth and a 60:40 patch split. The full comparison also tests a positive trace concentration on each side. It exits with status 1 when the engine refuses a valid fill. [Geometry, tracer measurements and heat finding](../PROGRESS.md#cleft-bath-fill)

```bash
"$cells_python" -B checks/restricted_lumen.py --controls-only
"$cells_python" -B checks/restricted_lumen.py
```

For the held bath, follow the controller’s dose and the tissue’s supply through four solution changes, then compare potassium reversal shifts with measured cardiac currents. The full comparison verifies that both entry orders preserve an intended trace dose. The second command runs the ordinary controls. [Bath accounting and biological evidence](../claims/scheduled-bath-exchange.md) · [Recipe-order repair and retest](../PROGRESS.md#bath-order-repair)

```bash
"$cells_python" -B checks/bath_schedule.py
"$cells_python" -B checks/bath_schedule.py --controls-only
```

## Regulation and binding

For two competing ligands, [check the inverse entries and the lag at rest](#d597-binding).

For regulated availability, pulse and wash out a ligand in both operator versions and compare the channel response with rat SK2 dose and timing measurements. The full driver also checks the order of reporter production when turnover changes its own regulator. The midpoint repair restored second-order convergence on the four tested grids. The controls-only run checks the pulse, both rate samples and the SK2 calculation. [Channel proof and biological measurements](../claims/regulated-state-response.md) · [Turnover finding and reproducer](../claims/regulated-turnover-routing.md)

```bash
"$cells_python" -B checks/regulated_availability.py
"$cells_python" -B checks/regulated_availability.py --controls-only
"$cells_python" -B checks/regulated_availability.py --ramp-only
```

For changing water volume, check a synthetic turnover run and replay [two red-cell datasets](../PROGRESS.md#d508-turnover). The experimental concentrations are reconstructed from the reported amounts and water. The trout water calculation uses the four measured solute changes as inputs.

```bash
"$cells_python" -B checks/turnover_volume.py
```

For scheduled turnover, the driver checks production, clearance and chemical work, then compares a neuronal protein chase and a chamber with independently metered flow. The full run also checks that both extreme-rate worlds retain the 1 fmol net change and its chemical work. The second command runs the ordinary controls. [Proof, measurements and engine finding](../claims/scheduled-species-turnover.md)

```bash
"$cells_python" -B checks/species_turnover.py
"$cells_python" -B checks/species_turnover.py --controls-only
```

For saturable uptake, compare the finite extracellular pool and both recipient cells against an independent solution, then test the concentration response against human red-cell measurements. [Proof and measured rates](../claims/saturable-species-exchange.md)

```bash
"$cells_python" -B checks/species_exchange.py
```

The site driver follows two binding populations and their shared free ligand. The electrode driver compares both pulse polarities with independent charge and work calculations. The mixed-ion driver resolves the three currents at zero total current and reconstructs three measured squid-axon voltage shifts. [Site occupancy](../claims/site-occupancy-stages.md) · [Electrode pulses](../claims/electrode-pulses.md) · [Mixed membrane](../claims/mixed-ion-reversal.md)

```bash
"$cells_python" -B checks/site_occupancy.py
"$cells_python" -B checks/current_injection.py
"$cells_python" -B checks/mixed_membrane.py
```

For membrane insertion, compare both operators with a one-patch fixed-charge solution. The first command reports the engine result and exits with status 1 if any case fails. The two optional controls rerun the stress case with known single-patch heat and image-charge values substituted in memory. Both repaired operators now complete the original stress rollout. [Driver](../checks/membrane_insertion.py) · [Original result](../PROGRESS.md#19-november-2026--membrane-insertion-heat) · [Repair](../PROGRESS.md#nov21-engine-review)

```bash
"$cells_python" -B checks/membrane_insertion.py
"$cells_python" -B checks/membrane_insertion.py --one-patch-control heat
"$cells_python" -B checks/membrane_insertion.py --one-patch-control heat-and-charge
```

For single-site binding, compare the compiled law against the independent S1 states and read the occupied fraction in a tissue cell. The input substitution checks whether the comparison distinguishes free and total ligand. [Binding driver](../checks/single_site_binding.py)

```bash
"$cells_python" -B checks/single_site_binding.py
```

For finite binding, compare the fractions of every form in S1–S7 at fixed free ligand concentrations, then check a two-ligand tissue read, isomer multiplicity and the cross-study Mg–ATP prediction. [Ensemble comparison](../checks/binding_ensemble.py) · [Measurement inputs](../checks/data/mgatp_binding.json)

```bash
"$cells_python" -B checks/binding_ensemble.py
```

For the [signed release margin and binder permutations](#replaying-the-d582-checks), use the D582 checks above. For the inverse binding problem, the first command checks uniqueness, the second checks the finite directions that decide feasibility for the registered chemistries, and the third reproduces the float64 sign failures near zero. The third command exits with status 1 while those failures remain. [Equilibrium and measured endpoints](../claims/binding-equilibrium-unique.md) · [Finite direction tests](../claims/binding-margin-vertices.md) · [Signed-total cases](../claims/binding-equilibrium-feasibility.md)

```bash
"$cells_python" -B checks/binding_equilibrium.py
"$cells_python" -B checks/binding_vertices.py
"$cells_python" -B checks/binding_feasibility.py
```

For Hill activation and inhibition, compare the compiled Cells factors with a 65-digit evaluation of the upstream formula on the engine's reaction test grid. [Hill comparison](../checks/hill/compare.py)

```bash
"$cells_python" -B checks/hill/compare.py
```

## Junctions and membrane currents

For junction transport, the driver compares fluxes with an independent scalar reference and runs the per-cell potassium ledger on one closed tissue world. Reversing the endpoint bookings tests the sensitivity of the per-cell comparison. [Junction driver](../checks/constant_field.py) · [Independent reference](../../validation/tissue/surface_reference.py#L71)

```bash
"$cells_python" -B checks/constant_field.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  ../tests/unit/test_surface_transport.py::test_independent_surface_laws_and_accounting \
  ../tests/unit/test_surface_transport.py::test_patch_subdivision_route_reversal_and_padding \
  ../tests/unit/test_surface_transport.py::test_equilibrium_and_transport_blocking
```

For voltage-dependent junction gating, compare the clamped trajectory at both polarities, then follow tracer transfer in three tissue cell pairs through a block and release. [Gate comparison](../checks/junction_gate.py) · [Cx43 clamp measurements](../claims/incoming/junction-gate-evidence.md)

```bash
"$cells_python" -B checks/junction_gate.py
```

The Na⁺/K⁺ driver checks the eight gated channels and both leaks together on one tissue membrane. The chloride driver checks the sign of material transfer, electrode current and the shift in reversal voltage. A third calculation applies published voltage-clamp protocols to Kv1.1, Kv1.4 and NaV1.2. [Na⁺/K⁺ comparison](../checks/ion_channels.py) · [Chloride comparison](../checks/chloride_channel.py) · [Experimental conditions and measured currents](../claims/incoming/channel-gating-evidence.md)

```bash
"$cells_python" -B checks/ion_channels.py
"$cells_python" -B checks/chloride_channel.py
"$cells_python" -B checks/channel_clamp_evidence.py
```

The direct tissue clamp is checked against the independent current formula. The separate composite check compares the scheduled and effective controls, then tests the public clamp against the ordinary observed current and a second voltage. It exits with status 1 while that public comparison is unavailable or disagrees. [Tissue current and measured conducting fractions](../claims/clamped-channel-current.md) · [Composite clamp retest](../PROGRESS.md#d272-wash-clamp-retests)

```bash
"$cells_python" -B checks/clamped_channel_current.py
"$cells_python" -B checks/clamped_channel_current.py --composite
"$cells_python" -B checks/channel_density.py
"$cells_python" -B checks/kv15_ph.py
```

For neutral permeation, compare the compiled inward flux and the final amounts in a closed tissue pair with the analytic solution. The unequal-volume case distinguishes amount from concentration. [Neutral driver](../checks/neutral_permeation.py) · [Closed-pair reference](../../validation/passive/passive_reference.py#L66)

```bash
"$cells_python" -B checks/neutral_permeation.py
```

For charged permeation, compare the CPU flux, heat and slopes with 60-digit arithmetic, follow charge through a finite tissue pair, and reproduce the two experimental current–voltage comparisons. [Charged-route driver](../checks/charged_permeation.py)

```bash
"$cells_python" -B checks/charged_permeation.py
```

For proton leak, check the reversal voltage, instantaneous heat, the small-voltage branch and the free H⁺ read in a buffered tissue cell. The driver also resolves the polynomial’s reversal ratio at 80-digit precision. [Proton driver](../checks/proton_leak.py) · [Flux reference](../../validation/betse/junction_transport/check.py#L10)

```bash
"$cells_python" -B checks/proton_leak.py
"$cells_python" -B checks/ims_proton_leak.py
```

## Pumps and cellular reactions

For ATP-driven transport, compare compiled tissue rates against the four frozen proton and neutral cargo panels. The driver reports free energy, cycle flux, heat and work errors, then checks the voltage response and both off switches. It also finds the proton pump's stall voltage for each of the eight yeast vacuole assay conditions at all four supported couplings. [ATP driver](../checks/atp_cycle.py) · [Tissue results](../PROGRESS.md#19-november-2026--atp-driven-transport) · [Vacuole results](../PROGRESS.md#biological-model-review)

```bash
"$cells_python" -B checks/atp_cycle.py
```

For the Na⁺/K⁺ and calcium pumps, compare both stall voltages and the outward current against independent scalar calculations. One of the five cells starts with cancelling pump currents. The 1 ms tissue run checks all three ion transfers and the heat booked by each pump. [Driver](../checks/electrogenic_pumps.py) · [Results](../PROGRESS.md#19-november-2026--sodium-potassium-and-calcium-pump-charge)

```bash
"$cells_python" -B checks/electrogenic_pumps.py
```

For extracellular faces, run the direction and power cases and the closed tissue model. The driver checks the engine's two mean thresholds, opposing drives, an adjacent-float pair and an intentionally reversed flux. The reference test checks the scalar mean against Decimal. [Face driver](../checks/logmean_face.py) · [Scalar reference](../../validation/tissue/surface_reference.py#L13)

```bash
"$cells_python" -B checks/logmean_face.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  ../tests/unit/test_surface_reference.py::test_reference_logarithmic_mean_against_decimal
```

For closed reactions, the driver reads the declaration, checks its correspondence to Lean and runs the registered operator with the fixture’s time-zero controls. It compares all four stored species changes with the booked extents, then measures both inventory residuals at the existing tolerances for stored amounts. [Enzyme driver](../checks/closed_enzyme.py) · [Amount and inventory tolerances at the tested revision](https://github.com/Eidosoma/Cells/blob/a124c937041353d395732a936a3d2b1001c2b63a/tests/unit/test_species_reactions_halfstep.py#L277-L294)

```bash
"$cells_python" -B checks/closed_enzyme.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  ../tests/unit/test_species_reactions_halfstep.py::test_the_bookings_are_exact_on_random_states \
  '../tests/unit/test_species_reactions_refusals.py::test_definition_refusals[unbalanced]'
```

## Assembly and lineage history

For assembly exchange, compare entry and exit rates at every three-species composition through eight molecules. Two seeded lineages check the heat and material booked through growth, division and loss of the last molecule. The driver also compares the first species’ share during growth with equal and unequal leave constants. [Assembly driver](../checks/reservoir_exchange.py) · [Results and lipid measurements](../PROGRESS.md#19-november-2026--assembly-reservoir-exchange)

```bash
"$cells_python" -B checks/reservoir_exchange.py
```

For the original GARD laws, compare both directions of each transfer and each four-event cycle against exact rational rates. The full run also exercises two cases where subtracting a large diagonal coefficient loses the remaining catalyst. It exits with status 1 when the passive law refuses a valid event. The controls-only command runs the ordinary comparisons and two passing one-event controls. [Driver](../checks/gard_catalysis.py) · [Findings and membrane measurements](../PROGRESS.md#19-november-2026--gard-catalysis-on-reversible-transfers)

```bash
"$cells_python" -B checks/gard_catalysis.py
"$cells_python" -B checks/gard_catalysis.py --controls-only
```

For FR-31, run the four synthetic cohort-size checks. The FR-38 commands compare point releases and interval counters, then run three compiled RNA worlds with marks in [2, 4) and [6, 8) s. The replay saves half-second observations and compares reconstruction on half-second and two-second grids. The last command checks FR-42 in the labelled and unlabelled tissue, tests its finite-step math on NumPy and CPU JAX, and recalculates the paired Actn1 fractions. [Area bounds](../PROGRESS.md#fr31-area-bounds) · [Marked RNA windows](../PROGRESS.md#fr38-marked-fates) · [Neutral tissue labels](../PROGRESS.md#fr42-neutral-survival)

```bash
"$cells_python" -B checks/vesicle_area.py
"$cells_python" -B checks/vesicle_area.py --osmotic-evidence
"$cells_python" -B checks/arrival_windows.py --reference-only
"$cells_python" -B checks/arrival_windows.py
JAX_PLATFORMS=cpu "$cells_python" -B checks/arrival_survival.py
```

To compare release histories across revisions, set `before_snapshot` and `after_snapshot` to frozen Cells checkouts containing `SNAPSHOT.json` and `release_output` to a run directory. Each capture writes ten fresh archives. The comparison checks each array’s shape, dtype and bytes. [Item 5 results](../PROGRESS.md#item5-release-history)

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 "$cells_python" -B checks/release_history_arrays.py "$before_snapshot" "$release_output/before"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 "$cells_python" -B checks/release_history_arrays.py "$after_snapshot" "$release_output/after"
PYTHONPATH="$after_snapshot/src:$after_snapshot" "$cells_python" -B -m validation.tissue.composite_crossrev compare "$release_output/before" "$release_output/after"
```

For the GARD v2 two-word cache, replay the reversible event, signed updates and precision guard. The separate range command checks an admitted finite-rate event, upper and lower exponent boundaries, and explicit capacity on both sides of 4,096. It exits with status 1 if any of its nine expectations fails. For templated polymerisation, check the two balances across every saved row of three compiled worlds, including two chains competing for one machine pool. [Cache precision](../PROGRESS.md#gard-v2-cache) · [Repaired and historical range checks](../PROGRESS.md#gard-v2-range-repair) · [Polymerisation balances and measurements](../PROGRESS.md#polymerisation-balances)

```bash
"$cells_python" -B checks/gard_cache.py
"$cells_python" -B checks/gard_cache.py --range
"$cells_python" -B checks/polymerisation_balances.py
```

For a chain with a terminal RNA hold, check both machine-return policies as the completion-marking window closes and the durable fraction changes. The second command asks the public reader for both physical and marked RNA in two lossless controls. [Machine and residue balances](../claims/polymerisation-machines.md) · [Four fate records](../claims/release-fate-export.md)

```bash
"$cells_python" -B checks/terminal_release.py
"$cells_python" -B checks/terminal_release.py --lossless
```

For [residue and energy accounting across replacements](../claims/release-replacement-balances.md), run `"$cells_python" -B checks/release_replacement.py`. It checks the events at 60 and 120 s separately from the next step and tests whether missing material or a wrong energy reference would be detected.

On a Cells revision with the replacement fixture, run `python -m validation.gene_regulation.replace_restart --out NEW_DIRECTORY`. In the same Cells environment, `python checks/producer_replacement.py NEW_DIRECTORY/replace_restart.json` checks the saved counters and labels. Keep the JSON beside the run’s `checkpoint/` directory. [Results and public admission status](../PROGRESS.md#fr38-producer-replacement)

For ideal and regular assembly mixing, one command checks the 592 registered probe states under both count measures and rebooks four compiled trajectories. It compares the activity curves with Shaw’s 25 DOPC measurements and Parker’s independent crystal-onset endpoint. [Driver](../checks/assembly_mixing.py) · [Fit, assumptions and results](../PROGRESS.md#19-november-2026--ideal-and-regular-assembly-mixing)

```bash
"$cells_python" -B checks/assembly_mixing.py
```

For stochastic encounters and transition-state catalysis, compare the two directional rates with and without the catalyst, then replay a two-state clock on the same random draws. The full run returns status 1 when an expected rate or clock fails. The controls-only run checks the ordinary pairs, boundary cases and two equivalent or well-conditioned clocks. The last command evaluates the confined-binding measurements using the engine’s pool reaction. [Clock reproducer](../checks/assembly_kinetics.py) · [Measured occupancies](../PROGRESS.md#19-november-2026--stochastic-encounters-and-transition-state-catalysis) · [Opposed-contact clock retest](../PROGRESS.md#claim-source-review)

```bash
"$cells_python" -B checks/assembly_kinetics.py
"$cells_python" -B checks/assembly_kinetics.py --controls-only
"$cells_python" -B checks/confined_binding.py
```

## Carriers and tissue transport

The inward-rectifier driver checks the current–voltage slope, equivalent concentration normalizations and Kir4.1 currents at matched driving voltage. All three normalizations now produce the same current, transfer and heat. The symport driver checks all four sodium counts and compares the two-sodium carrier with measured charge, particle flux and voltage shifts. [Original experimental comparisons](../PROGRESS.md#19-november-2026--inward-rectification-and-sodium-anion-symport) · [Retest of all six numerical findings](../PROGRESS.md#six-numerical-retests)

```bash
"$cells_python" -B checks/inward_rectifier.py
"$cells_python" -B checks/inward_rectifier.py --controls-only
"$cells_python" -B checks/sodium_anion_symport.py
```

For the eight-state two-sodium carrier, compare each edge with an independent stationary master equation and test the predicted dose response against measured propionate currents. The full run also checks whether the diagnostic flux agrees with the material flux down to 10⁻³⁰² fmol/s capacity and at zero. The original extreme-capacity case passes on the repaired engine. [Proof and biological comparison](../claims/sodium-anion-diagram.md) · [Repair verification](../PROGRESS.md#sodium-anion-capacity-repair)

```bash
"$cells_python" -B checks/sodium_anion_diagram.py
"$cells_python" -B checks/sodium_anion_diagram.py --controls-only
```

For the potassium–anion operator, compare a closed two-compartment run with the exact concentration trajectory. The full comparison checks admission of the coarse step and finite chemical affinity and heat at extreme concentration ratios. The second command runs the smaller-step controls. [Original result](../PROGRESS.md#19-november-2026--potassium-and-anion-cotransport) · [Overflow repair and retest](../PROGRESS.md#potassium-affinity-repair)

```bash
"$cells_python" -B checks/potassium_anion_symport.py
"$cells_python" -B checks/potassium_anion_symport.py --controls-only
```

For water and potassium–anion transport in changing volumes, compare the CPU engine with two independent numerical integrators. The second command checks vesicle swelling, red-cell volumes, pressure-driven flow and the water change accompanying measured solute transfer in trout red cells. [Proof, experiments and numerical results](../claims/osmotic-water.md)

```bash
"$cells_python" -B checks/osmotic_water.py
"$cells_python" -B checks/osmometry.py
```

For the tissue balance, the driver follows A and B through one 50 ms composite step on twelve finite extracellular compartments. It compares the change in their stored amounts at nodes 2 through 5 with the signed transfers on the two boundary faces. Each species also has to account for its share of the local conversion. The same comparison runs on the full chain and with the largest boundary face reversed in the recorded transfers. The existing passive-chain test checks the trajectory against the independent split-step reference. [Regional driver](../checks/regional_balance.py) · [Reference comparison](../../tests/unit/test_species_reactions_composition.py#L84)

```bash
"$cells_python" -B checks/regional_balance.py
"$cells_python" -B -m pytest -q -p no:cacheprovider \
  '../tests/unit/test_species_reactions_composition.py::test_guard_2_linear_networks_on_the_chain_run_the_engine_orders_map[passive]'
```
