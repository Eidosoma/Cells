# FR-38's third registered comparison: producers replaced, the export's return, and the loss controls (registration)

**Status: written 29 November 2026 for the lead's tags, before any reference, judge or build** (D354, D381;
the lead's rulings of 29 November on the plan's Q3 to Q8 and Q10). Docs and validation only, with no `src/`
change. Its author writes no reference, builds nothing, judges nothing and checks nothing, and takes no
other role. Branch `fr38-v3-protocol`, from main 93df6f05.

**What it registers.**
- This document.
- **The sheet's erratum J** (`docs/TEMPLATED_POLYMERISATION_LAWS.md` §9.23), committed first, for its own
  tag before the criteria (proposed `gr1-sheet-fr38-erratum-j-2026-11-29`).
- **The spec folder,** `validation/gene_regulation/fr38_v3/spec/`: `README.md`, `SPEC.md`, `LAWS.md`,
  `READOUTS.md`, `CRITERIA.md`, `TABLE.md` (the engine export contract) and `inputs.json`, which governs every
  number. With this document it fixes the worlds, criteria, bands and plants before any reference exists
  (proposed tag `fr38-v3-criteria-2026-11-2x`, after the spec audit).
- **At the registration tag** (`fr38-v3-registered-2026-11-2x`), before any registered run: the references,
  written afresh by a code-blind agent; the builder's worlds, exporter extensions, plants' data and patches;
  the engine constants' dated note; the format sample's dated note; and the judge's reader, with its first
  read of the invented files.

## 1. Why a third comparison

- **FR-38's second comparison passed as registered** (D381), with its independent checker agreeing.
- **Its amendment 3 found three readout controls it did not cover,** and the user sent them to a later
  registration with its own verdict (D354):
  - **(a)** a producer identified by cell and generation, two producers reordered, one replaced;
  - **(c)** an exchange in which the same molecule leaves and comes back: the export across a patch, with
    erratum H's two one-way parts;
  - **(d)** zero loss, two simultaneous loss routes on one row, and a constant-stock control.
- The fourth, (b), survival by detachment, is covered and judged in v2. The resolution limit, covered there
  in host form, is restated here as a refusal rule (CRITERIA.md §3.2).
- **This comparison is recorded beside D381's verdict,** never in its place.

## 2. The claim

**What a pass shows.** `cells.operator.templated_polymerisation@1`, with its release, its replacement event
and its exports, beside `cells.operator.neutral_arrival_labels@1`'s derived producers and
`cells.operator.scheduled_cell_replacement@1`, gives each of these within CRITERIA.md's tolerances against
code-blind references, or bit for bit where stated:
- **(a)** each generation's RNA by its derived label, in its own cell, at the shared node, and after
  returning into the other cell; the departing generation's material removed and recorded by label, apart
  from loss; the newcomer's counters from zero at its birth; the same physics, bit for bit, with the cells
  declared in the reverse order, and labels to a derived rounding bound; and a restart after the
  replacement that reproduces the uninterrupted run bit for bit;
- **(c)** membership across the export's two one-way parts: a member released in the window, exported
  and returned is still a member, the node's own re-synthesis joins no producer's class, and route 2
  through the export carries the return;
- **(d)** a row with no loss route exactly idle, in both its declared forms; two loss routes on one row
  with each route's own counter, the members leaving at the summed gross rate, and each route's
  re-synthesis at its own affinity; and a window cohort that decays at that gross rate while the stock
  barely moves.

**What it does not claim:**
- any biology: the rates, dwell, fractions, drives and the synthetic potentials of families C and D are
  declared (§9.11);
- the machine options as validated biology, a routed p (B1′), the observation layer, or a passive export;
- any energy readout: heats, G and the energy identities are reported, not judged (the lead's ruling Q6);
- more than one replacement per slot, or a newcomer's scheduled p (version 1's limits: state holds only the
  latest departed generation's totals, and a replaced slot's routes take constant template values);
- the excess over a blank (v2's), the request's first-order limit, or the stage complexes, which are
  reported;
- a strongly driven export's return: at the NTP drive it is scaled by e^(x_E), about e^(−20) or less, so
  family A shows it only as present, not as judged at power. Family C judges the return.

**Its standing.** It is the first registration of these three controls. Its author had read D381's verdict,
the plan, and the builder's development probes on made-up worlds (§11), so it is not blind to the engine's
behaviour on neighbouring shapes. No engine has run a registered world.

## 3. The engine models it runs

| Model | Where |
| --- | --- |
| `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3`, which moves no ion here (patches at zero permeability, `cells.route.constant_field@1`) | Every world |
| `cells.operator.templated_polymerisation@1`: §9's release; amendment S's event part and `templates`; amendment T's exports, with an NTP and a weak coupling, and outside degradations, with erratum H's two one-way parts; several loss routes on one row; a row with no route; a route at rate 0 | Every world |
| `cells.operator.neutral_arrival_labels@1`, with amendment G's derived producers (D307) | Every labelled run |
| `cells.operator.scheduled_cell_replacement@1`, with its required `cells.junction_formation.delayed_first_order_junction_formation@1` (no junction exists) | Family A |
| `cells.solver.imex_ars222_face_electromigration@1` (ARS(2,2,2)), `cells.solver.capacitive_reduction_gauged_damped_newton@2`, `cells.field_closure.resolved_capacitor_components_current_continuity@1` | Every world |
| `cells.execution.step_doubled_energy@1` (X2), at the cap 2 × 10⁻³ | Every honest run (§7) |
| The restart, through the records' snapshot files, in a second process | `A restart` |

## 4. The worlds, and the design choices

**All inputs are in `inputs.json`; SPEC.md §1 to §4 state them in words and tables.** Every value is fresh
(the lead's ruling Q3 (a)): none is v2's, and each world differs from the builder's made-up probe worlds by a
factor of at least 2 in a dimensionless group (CRITERIA.md §9). Every ID is written in today's spelling.

**Family A, control (a).** Two cells, each with its own producer (`tx_a` in cell_0, `tx_b` in cell_1),
both exporting R into one shared finite node (the lead's ruling Q5 (a)). `A reordered` declares the cells,
patches, pools, chains, degradations, exports and outside degradations in reverse order, and keeps the
nodes, species, the label owner's entries and the experiment's controls in theirs: the lists the builder's
reorder probe reversed and kept. cell_0's occupant is replaced at
6000 s, midway through the chase of window w1's cohort, and the run restarts at 9600 s, w2's end, after the
replacement. Two windows, so that the founder has a judged cohort before the event and the newcomer one
after it. The newcomer's template carries rates that differ from the founder's, so that a newcomer running
on the founder's rates would show.
- **The engine fact this choice answers** (the lead's fact 7): a weakly driven export on a replaced cell
  stops at the event, because the newcomer starts at its trace beside a filled node.
- **The choice: the replaced producer's export is NTP-driven,** with x_E ≤ −28 over the horizon, the
  founder's and the newcomer's alike (LAWS.md §10). Its reasons, against the three constraints:
  - **The newcomer still exports,** at its template's k_E, so both of cell_0's generations' RNA coexist at
    the node beside cell_1's, which is Q5 (a)'s reason. A newcomer k_E of 0 would leave its node labels
    exactly zero, and a raised start would bring a large supplied amount that no producer made.
  - **No plant can push x_E past −1.** The plants on birth values, labels and the switch change no physics
    (each has a bit-for-bit negative control), and the NTP drive leaves about 27 RT of margin.
  - **It is the composition the builder's premise probes ran:** cell_0 NTP-driven and replaced, cell_1
    weakly driven, one shared node. The restart was bit for bit, X2 completed, the energy ledger held, and
    the reorder was bit for bit on 300 keys.
- **cell_1's export is moderately driven,** a = −10 RT, with x_E ≤ −3.2 by an analytic bound that drops
  every return and every completion (LAWS.md §10). Its return is small but present, so cell_0's
  generations' RNA reaches cell_1 by it and must be read there by its labels. The return's judgement at
  power is family C's.
- **The machine options:** cell_0 is `held`, so the event empties a hold that holds machines and frees
  every machine of its pool; cell_1, C and D are `returned`. v2 covered both options without an event; the
  plan's recommendation of `returned` alone would leave the event's `held` case untested.

**Family C, control (c).** One cell, one producer, a weakly driven export (a = −1.2 RT) into a finite node
half the cell's volume, with the node's own loss, in a declared synthetic-potential world (μ°_res = −10.9).
- **Its discrimination** (the plan's §10, item 2): the export's backward part must be material. By the
  declared rates, e^(x_E) at the node's quasi-steady state is β / (β + k_o (1 − e^(y_o))) ≈ 0.095, a desk
  value from the inputs, not a trajectory.
- **Its analytic bound,** the registration's own: a differential inequality on the node-to-cell ratio with
  every release dropped gives x_E ≤ −1.51 over the whole horizon (LAWS.md §10). The builder's made-up
  world left the domain at a drive of −1 RT and read the return only to about 4 RT; this world differs from
  it by a factor of 5 in V_o / V_c and 2.5 in k_E / k_f.
- **The node's own re-synthesis is material** too (e^(y_o) about 0.08 at the start), so a re-synthesis
  entered at a producer's label is caught.

**Family D, control (d).** One family (the lead's ruling Q7 (a)): R at a near-steady stock with two loss
routes returning different monomers (M and M2), R_s with no loss route, and a run `D rate0` with R_s's route
declared at rate 0. A synthetic-potential world (μ°_res = −11.4), so that **two-route re-synthesis is
material** (the plan's §10, item 2, settled on the strict side): the two routes re-synthesise at affinities
near 0.14 and 0.05 at the start, a desk value from the inputs, so that a second route run at the first's
affinity is caught.

**No blanks.** No readout here needs the excess over a blank (§6 of the plan), so none is run.

**What a miss means** in C and D is stated before any run (CRITERIA.md §5): a fail there fails FR-38 v3 as
registered.

## 5. The roles

Each role is a different agent, and its work goes through the lead (the plan's §5).

| Role | Writes | Reads | Barred from |
| --- | --- | --- | --- |
| Author (this document's) | This document, erratum J, the spec folder, its dated amendments and notes | The plan, v2's protocol and spec folder, the sheet, D354 and later decisions, the lead's relayed engine facts | Every other role; engine source, tests, references, the judge's and builder's code, any run output of a registered world |
| Spec auditor | Findings only, which the author folds in before the criteria tag, or as dated amendments after it | The spec folder alone, and the sheet sections `LAWS.md` names | Everything else |
| References | `validation/gene_regulation/fr38_v3/references/`, afresh, with the three invented files, regenerated byte for byte under two other hash seeds | The spec folder and the sheet sections `LAWS.md` names | This document, `src/`, `tests/`, other `validation/` Python, FR-38's earlier references and judges (Q10), any run output |
| Judge | Its rules from the spec, committed before any engine-side code; then its reader, C0, the mapping, plant scoring, its self-tests (CRITERIA.md §8); tagged before any result (D308) | This document, the spec folder, the references from C0 on, the invented files, the tables, the format sample | Engine source, tests, the builder's code before its tag, v2's judge (Q10) |
| Builder | The worlds, the exporter's extensions (replacement records, two-cell and node records, generations' series, G's event terms), the restart, the plants' world data and patches, the engine constants' derivation, the step and plant smokes, the format sample, the rehearsal's runs, parse checks | The spec folder, its own code, and the references' invented files alone of their folder | Any registered world before the registration tag; the judge's code; the references but the invented files |
| Non-builder reviewer | Findings, and addenda if needed (FR-45's N1, N2 and B4) | The plants' patches and world data against `src/`, the engine constants against `src/`, the driver, the judge's literals against the job files | Building or judging |
| Checker | Its own recomputation of C0, every criterion, every plant and the regeneration | The registered text, the hashed tables, the references, the judge's record, and the records it recomputes from | The judge's code until its own is written; every other role |
| Lead | Tags, rulings, the C0 dry run (names and pass or fail only), job files built in the checkout and hashed, the launch note, the runs, the tables' hashes before the judge runs, the decision entry | Everything | Building, judging, or reading reference values before the judge runs |

## 6. The order of work and the tags

1. **Preconditions on main,** each landed with its own gate before the registration tag:
   - the engine fix that counts an export's coupling rows and an outside degradation's rows as used (branch
     `fr38-unused-rows` at 743de404, in its gate; the lead's ruling Q4 (a)). Without it, family C's and
     family A's weak coupling rows are refused at parse;
   - the exporter's extensions, as tooling, before the tag, so that the registration tag freezes no live
     helper (the plan's §1.6 and §3.3).
2. **Erratum J** is tagged (`gr1-sheet-fr38-erratum-j-2026-11-29`) once the builder has answered B2, B4 and
   B9 (§11) from the code: its item 5 and part of item 3 state those engine readings as sheet text. An
   answer that differs becomes a dated change to the erratum before its tag.
3. **The spec audit** reads the spec folder alone. The author folds its findings in, dated and disclosed.
4. **The criteria tag** `fr38-v3-criteria-2026-11-2x`: this document and the spec folder. The bands, counts
   and classes are fixed from here, with one dated route for the engine constants (CRITERIA.md §7).
5. **The references,** with the three invented files, the regeneration check and the plant sizing. A plant
   below its 10× is enlarged or replaced by a dated amendment now (CRITERIA.md §6.4). Tag
   `fr38-v3-references-2026-11-2x`.
6. **The judge's rules,** written from the spec, before any engine-side code (D308).
7. **The builder:** the worlds and the exporter from `TABLE.md`, by parse only; the engine constants'
   derivation from its code; the step smoke at every registered step with X2 on; the plant smoke of every
   plant run; and the format sample, all on invented worlds (CRITERIA.md §9).
8. **The engine constants' dated note,** filed by the author from the builder's derivation
   (`spec/ENGINE-CONSTANTS-<date>.json`), and **the format sample's dated note,** with its hashes, by the
   lead. Both before the judge's tag.
9. **The judge's reader:** its first read of the invented files; C0 on the references; the format sample
   parsed structure-only; its self-tests. Tag `fr38-v3-judge-2026-11-2x`.
10. **The non-builder review** of the patches, world data, engine constants and the judge's literals.
11. **The rehearsal:** the builder runs the invented worlds through the exporter, and the judge scores them
    end to end against the invented references (CRITERIA.md §9).
12. **The registration tag** `fr38-v3-registered-2026-11-2x`, at the head that merges main, the spec, the
    references, the build and the judge, before any registered run. At that head the lead re-runs the
    builder's checks, the judge's tests and C0, regenerates the format sample and compares it, and makes a
    trial merge. A difference returns to this author for a dated amendment before the tag, never after.
13. **The runs,** from a clean frozen snapshot of the registration tag
    (`scripts/gates/freeze_snapshot.py --scope full --require-clean`): detached (`scripts/run_detached.sh`),
    cold (no compilation cache), one thread each, on CPUs the lead allots on one machine, stated in the
    record. The plants run in their own processes, `A restart`'s two parts in two.
14. **The tables,** built from the run records alone and hashed by the lead before any reference value is
    read.
15. **The judge,** from a clean frozen snapshot of its tag; then the one retry, if any run is owed it, with
    its tables hashed the same way.
16. **The checker.** Then the record, and a decision entry beside D381.

## 7. X2 (D412, D417)

- **No energy readout is judged** (the lead's ruling Q6), so D412 does not require X2. It is still
  **selected on every honest run,** at the cap 2 × 10⁻³ (FR-8's, D414's), since the builder's probe shows it
  completes beside a replacement event.
- **The plant rule** (D417): plant runs carry no energy check, so that each plant is caught by its named
  check; no plant here is aimed at X2. `energy_check` is the one allowed difference between a plant's
  execution and its honest run's, and the judge checks both sides.
- **An honest run that X2 stops** (its per-row cap or its whole-run conditions) **fails,** as every engine
  check's stop of an honest run does (CRITERIA.md §3.7). X2's refusal of a step at admission is a domain
  refusal: refused, not failed, and the step smoke exists to prevent it.
- **A departing execution** (an honest run without X2, or with another cap) is refused, with its readouts
  judged and a fail standing.

## 8. What the comparison cannot show

- **An error at the finest step alone.** At p = 2 the tolerance is at least the step difference itself, so
  C2 cannot fail it, and C3 sees it only where the orders are resolved (D381's checker). Unresolved orders
  are reported, not judged, and their coverage may be thin.
- **A strongly driven export's return at power:** in family A it sits far below every band (§2).
- **A defect below route 2's grid error,** or below any stated tolerance.
- **A label's departure under reordering smaller than ρ_R** (CRITERIA.md §3.5), which rounding is allowed.
- **Energy:** heats, G and the account across the event are reported only.
- **Two replacements of one slot, a newcomer's scheduled p, or a passive export** (§2).
- **The stage complexes and the residues in transit,** which are reported.
- **That a restart was a restart, and the checkpoint's identity:** the checker confirms them from the
  records.
- **What a refused plant would have shown:** a plant the engine refuses is unscorable, never caught by the
  refusal (CRITERIA.md §6.3).

## 9. What it costs

| Work | Who | Agent-days |
| --- | --- | --- |
| This document, erratum J and the spec folder | Author | done |
| The spec audit, and the author's fold-in | Auditor, author | 0.5–0.75 |
| The references: two-cell worlds with an event, the classes at every place, the export and its return, two routes, zero loss, the stock, a second method, plant sizing, three invented files, regeneration | References | 3–4 |
| The judge: rules before code, the reader, C0, route 2's form, plant scoring, self-tests | Judge | 1.5–2 |
| The builder: worlds, exporter extensions, the restart, plants, engine constants, smokes, format sample, rehearsal | Builder | 2.5–3.5 |
| The non-builder review | Reviewer | 0.5–0.75 |
| Amendments and notes | Author | 0.5–1 |
| The checker | Checker | 0.75–1 |
| **Total, from here** | | **about 9.25–13** |

**CPU,** one thread per run:
- **35 registered runs** in 36 processes: family A 10 (three triples and the restart's two parts), C 6, D 9,
  and 10 plant runs at h.
- Scaling v2's cost per step and cell (D414's X2-off arm, about 228 s per run at h over 28,800 steps), with
  X2 adding about half on honest runs and 30–45 s of compilation per process: **about 3 CPU-hours** for the
  runs.
- The retry adds up to about 2 CPU-hours, and the references with their regenerations about 2 to 4.
- **In all about 5–9 CPU-hours,** or about 3–4 hours of wall time on two CPUs.

## 10. The plan's §10 questions, settled on the strict side

| # | Question | Settled |
| --- | --- | --- |
| 1 | Every input, fresh | `inputs.json` and SPEC.md §1 to §4: fresh volumes, pools, chains (L 1080, 45 nt/s), releases, fates and rates, windows, samples, horizons and grids; the replacement at 6000 s from template `T_a` with its own rates; the restart's join at w2's end, 9600 s; the node volumes; both couplings and every rate; every potential (μ°_N 23.8; μ°_res 7.6, −10.9, −11.4; Zp −10.0 and −1.2; M2 −0.8). Each differs from v2's and from the builder's probes (CRITERIA.md §9) |
| 2 | The discrimination worlds and their bounds | C: a weak drive with the return material and x_E ≤ −1.51 by an analytic bound; D: two-route re-synthesis made material (strict side) in a synthetic world; A: x_E ≤ −3.2 and −28. Every bound in LAWS.md §10. A miss there fails the comparison (CRITERIA.md §5) |
| 3 | The classes and their laws; an erratum J? | **Yes:** erratum J (sheet §9.23) states them first, for its own tag. LAWS.md §4 quotes the laws at every place. Per generation through derived labels: two windows in A (w1 for the founder and cell_1, w2 for the newcomer and cell_1), one in C and D. Across the replacement: removal recorded by label, supplied rows at the species' label, the emptied hold at the base. At the node: both one-way parts and the node's own re-synthesis |
| 4 | Judged, reported, not compared | READOUTS.md §5. Judged: every published row, book and counter, each loss route's own counter, the summed losses, the exports' one-way counters, every label at every place (the node's included), the replacement's records, the generations' counters, survival and route 2. Reported: the stage complexes and every energy readout. Not compared: rows no route moves |
| 5 | The `constant` entries by structure | SPEC.md §8's thirteen rules: every class but `pool0` and every counter at t = 0; a generation's classes and counters before its birth; the two classes that never receive a release; window classes before their window; a never-exported row's other producer's labels, and its classes at the replaced cell after the event; a zero-loss row's re-synthesised class and losses, and the rate-0 route's series; the removal records and counters before the event, and after it where their class was zero; and the cohorts' zero counts. The rules are closed: an enumeration of every published entry of `inputs.json` by reachability gives exactly them (§12) |
| 6 | The engine-only equalities | CRITERIA.md §3.5: E1 twins and E2 the restart bit for bit, each with `checks`; E3 the reorder bit for bit for every physical series and within ρ_R for labels (the lead's fact 5), without `checks`; E4 the zero-loss forms bit for bit. The plants' negative controls compare series only, since a plant run carries no X2 |
| 7 | The tolerances | CRITERIA.md §3: v2's C2 form, with its rounding from engine constants filed by a dated route with ceilings (the lead's first lesson); p = 3 for amounts and counters at every place, 2 for labels, by rule for the one-way counters; D271's window [p − 0.5, 3.5]; one retry at 1, 0.5 and 0.25 s |
| 8 | Route 2's host forms | One general form (LAWS.md §9): the summed gross rate, k = 0, the export with its return, removal at a replacement, and per generation from its own counter; its grid error by the even-index outputs; and route 2's own step estimate from the rungs |
| 9 | The plants | CRITERIA.md §6: fifteen, each with its mechanism, kind, must-catch run and named check; the 10× sizing at stated expectations and at the constants' ceilings; bit-for-bit negative controls for the label-only patches; a plant smoke on invented worlds (the lead's third lesson); a plant the engine refuses is unscorable |
| 10 | The verdict | One verdict that passes only when (a), (c) and (d) pass, each reported, and (d)'s three sub-controls judged and reported apart (the lead's rulings Q7 (a), Q8 (a)) |
| 11 | X2 | §7: on every honest run at 2 × 10⁻³, none on plants (D417), checked on both sides; an honest run X2 stops fails |
| 12 | TABLE | `TABLE.md`: run names from `inputs.json`, one entry shape, `inputs` read back from the parsed definition, the refusal kinds, and the format sample registered by hash in a dated note before the judge's tag |
| 13 | The references' rules | The spec's README: code-blind, value-silent, regenerated byte for byte under two other hash seeds, three invented files covering every series kind, and none of FR-38's earlier references or judges read (Q10). Their accuracy is measured as the comparison reads each entry (the lead's second lesson; SPEC.md §7) |
| 14 | The roles and disclosures | §5 and §12 |
| 15 | What it does not claim | §2 |
| 16 | The machine options, and blanks | `held` on the replaced cell, `returned` elsewhere (§4); no blank |
| 17 | The rungs | 2, 1 and 0.5 s, judged at 0.5 s; the retry 1, 0.5 and 0.25 s; the restart at 9600 s, its identity (`time_s`, `step_index`, `through`) recorded and confirmed by the checker |
| 18 | The run count, CPU and lane | §9: 35 runs, about 3 CPU-hours for them; CPUs the lead allots on one machine, queued behind other registered runs at the lead's call |

## 11. The engine facts it rests on, and those it still needs

**From the builder's development probes on made-up worlds,** relayed by the lead
(`/mnt/workspaces/Cells/fr38-unused-rows-20261129/`, `round.json` and the probe outputs):
1. A weak export's return is readable up to a drive of about 4 RT, and invisible at the NTP drive.
2. The restart after a replacement is bit for bit.
3. X2 completes beside the replacement event.
4. The shared node's energy ledger closes with two exporting cells.
5. Reordering is bit for bit by cell ID for physical values, but label shares can differ by tens of ulps
   where two cells' backward parts mix the node's labels.
6. The weak drive's domain bound holds by arithmetic.
7. A weakly driven export on a replaced cell stops at the event (§4 answers it).

**Still needed, as questions for the builder through the lead,** each answered from the code before the
judge's tag; an answer that changes a world, a class or a band becomes a dated amendment:
- **B1.** The engine fix of 743de404 lands on main before the registration tag (§6, item 1).
- **B2.** A record's row at an event's time is the state before the event, which acts at the start of the
  step leaving it (LAWS.md §5; erratum J, item 5).
- **B3.** A `held` machine on a replaced slot is admitted, and the event frees every machine of its pool.
- **B4.** The species' label in force is one per species, from its own arrival schedule, at every place,
  the node included: the node's re-synthesis and a newcomer's supplied rows enter it.
- **B5.** Initial shares are declarable at the finite node.
- **B6.** `Pa1`'s world data parses: a hand-written source schedule over derived-style label names, for a
  chain not declared `producer`, beside another chain of the same species that is.
- **B7.** Which cumulative counters the operator holds birth values and departed totals for (at least the
  chain's three, the release's two, each degradation's and the export's net), so that the generations'
  series of TABLE.md §4 can be formed from them.
- **B8.** The exports' one-way counters exist, cumulative from t = 0, and the scheme that books them (for
  their declared order, CRITERIA.md §7).
- **B9.** The label owner's removal records by label, for rows and for holds, with the hold carrying its
  product row's labels; replacement@1's removed and supplied records; and the operator's removal counters:
  each available at every output.
- **B10.** The derived labels' names for two windows and two generations, every generation carrying every
  window's label, within MAX_LABELS (eleven per row here).
- **B11.** The engine constants of CRITERIA.md §7, derived from the code.
- **B12.** The layout: cells whose only patches lead to one finite node (A, C) parse with what the field's
  closure requires (a declared gauge, or a held bath through a second patch at zero permeability). The
  builder adds that, states it, and it is recorded, not echoed.
- **B13.** X2 completes on C's one-cell weak world and on D's worlds (the step smoke).
- **B14.** D's compositions compile and run: a labelled zero-loss row, two routes on one row returning
  different monomers at material e^y, and the near-steady start (the step smoke). The plan's parse probes
  are the only evidence so far.
- **B15.** A loss route at rate 0 is bit for bit the same as no route, in every series (E4), and books
  +0.0 in its counter and heat.
- **B16.** Every ID this registration names parses in today's spelling.
- **B17.** Version 1's limits hold as this registration reads them: no schedule change of a replaced slot's
  route after the founder's death (A's controls are constant), and one departed generation in state (A has
  one event).
- **B18.** The checkpoint carries X2's run-level record, so that part 2's `checks` at the end equal `A`'s
  (E2). The builder's restart probe does not record whether X2 was on.

**What rests on an answer still owed:**
- **Erratum J's item 5 and item 3's node inflow** state B2, B4 and B9 as sheet text: its tag waits for them
  (§6, item 2).
- **E4's bit-for-bit claim** rests on B15, **family A's `held` cell_0** on B3, and **E2's `checks`** on B18.
- **Every engine-constant band** rests on B11's note; until it is filed, every entry is formed at the
  ceilings (CRITERIA.md §7).
- An answer that differs is settled by a dated amendment before the judge's tag, never after a run.

## 12. Disclosures: what this registration's author has seen

**Read, by the brief:**
- The plan, `/mnt/workspaces/Cells/fr38-v3-plan-20261128/PLAN.md`, all of it, and its own probe script
  `probe/v3_compositions_probe.py`, for the shapes of the declarations it parsed. No value of it is an input
  here.
- FR-38 v2's protocol and every file of its spec folder, amendments 1 to 6, at
  `fr38-v2-registered-2026-11-25`, by `git show`.
- The sheet's §0 to §4.8 and all of §9.
- DECISIONS D306, D307, D354, D381, D412, D414, D417 and D433 to D435, and the headings from D350 on.
  FR-38's entry in `docs/FEATURE_REQUESTS.md`.
- The builder's `round.json` and probe outputs, with their figures: the drive sweep's ratios of effect to
  error and its bounds, the restart's and reorder's bit-for-bit results and the share differences (21 and 9
  ulps), X2's completion and record, the ledger's residuals, and the domain stops at the event.

**Read beyond the brief, for the pattern of a strict registration:**
- `docs/LIQUID_ROUTING_PROTOCOL.md` in full; that folder's `TABLE.md`, and the start of its `SPEC.md` and
  `inputs.json`.
- The rotary-load protocol on branch `fr61-62-protocol`: about two hundred lines of its spec's dated
  changes, and its sections on X2, the first-run rule, the smokes and the engine constants.
- FR-39's laws amendment 5 (22dce07f), the start of its diff, for the rounding lesson.
- The headers of `scripts/id_moves.py` and `validation/gene_regulation/sheet_check.py`; the lines of
  `src/cells/registry/renamed_ids.py` that hold this registration's IDs; the privacy scan's script.

**Not opened:** any `references/` folder; any judge or builder code of v2 or v3; the builder's probe
scripts; any engine source beyond the ID table's lines; any engine record of a registered world.

**Computed, on CPU 29 in a 4 GB scope** (the author's folder,
`/mnt/workspaces/Cells/fr38-v3-protocol-20261129/scratch/`):
- `design.py`: the registered inputs, and from them alone the analytic bounds of LAWS.md §10, the
  steady starts of LAWS.md §8, the start affinities (C about 0.14 and 0.08; D about 0.14 and 0.05) and C's
  quasi-steady e^(x_E) of about 0.095, each by formula from the inputs. No trajectory of any quantity was
  computed, and no engine was imported.
- `inputs_gen.py`: writes `inputs.json` from the same declarations.
- `classes_check.py`: enumerates every published (run, series, output) of `inputs.json` and classes it by
  structure alone, by reachability over the one-way parts and the events and, independently, by SPEC.md
  §8's rules. They agree on every entry (A 5270 constant label entries and 12 constant removal records after
  the event; C 189; D 486). Its first run found that §8 lacked several rules, which this text now states.
- `spec_tables_check.py`: checks every number SPEC.md's tables state against `inputs.json`, and the grid
  rule; no fault.
- **sha256:**
  - `design.py` 3b07e96b59577d5ab98a88e5ba1728e48b19594b05b4253d14824aee06f5d9b7;
  - `inputs_gen.py` 922efabbf18d5fbae806d092beaa98459edbf949a3fb351db825b0fcbca1c484;
  - `classes_check.py` 1dda55ff37805287b93923e66c818aef4aafd9e98cafa9fa1e6dfb8dd5b6782b;
  - `spec_tables_check.py` 19916c45793c18a0d7ebd687b02ccd981c4ce7a001fae00130d0ed9b1102c3c1;
  - `inputs.json` as committed: 38e7d8bc7a8ef3e686415069a04471cfd6d536a74e3b2fee303b380fa1753574, which
    `inputs_gen.py` regenerates byte for byte.
- The sheet's own check, `sheet_check.py`, before and after erratum J: it passes unchanged.
- A few JSON reads and arithmetic one-liners ran unpinned, outside the scope.

**The advisor** was consulted before the text was written and before handback.

## 13. Decisions

D354, D381, D412, D414 and D417; the lead's rulings of 29 November 2026 on the plan's Q3 to Q8 and Q10. The
pair rule for constants is FR-47's (D323).
